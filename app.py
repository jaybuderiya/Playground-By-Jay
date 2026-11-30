"""Playground by Jay - local backend. Run:  python app.py   then open http://127.0.0.1:5173"""
import os, re, uuid, time, shutil, threading, zipfile, tempfile, subprocess, atexit, webbrowser
from concurrent.futures import ThreadPoolExecutor
from flask import Flask, request, jsonify, send_file, send_from_directory, abort, session
from engine import probe, detect_logo, default_region, process_video, Cancelled, _sample_frames, has_c2pa, EDIT_NOTE

BASE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(BASE, 'workspace')
MAX_VIDEOS = 20
# Cap a single upload on the small hosted instance; tune upward on larger plans.
MAX_UPLOAD_BYTES = int(os.environ.get('MAX_UPLOAD_MB', '300')) * 1024 * 1024
ALLOWED = {'.mp4', '.mov', '.webm', '.m4v', '.mkv', '.avi', '.mpg', '.mpeg', '.3gp', '.ogv'}
CONF_OK = 0.55   # detection confidence needed to process automatically

app = Flask(__name__, static_folder='static', static_url_path='/static')
# Set SECRET_KEY in Render environment variables for stable signed visitor sessions.
app.secret_key = os.environ.get('SECRET_KEY') or os.urandom(32)
app.config.update(SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax', SESSION_COOKIE_SECURE=bool(os.environ.get('RENDER_EXTERNAL_URL')))
app.config['MAX_CONTENT_LENGTH'] = None          # large files are streamed to disk by werkzeug, not held in RAM
jobs, lock = {}, threading.Lock()
settings = {'crf': 14, 'parallel': 2}
# One active transcode per small cloud instance to avoid memory/CPU exhaustion.
pool = ThreadPoolExecutor(max_workers=1)
settings['parallel'] = 1
sem = threading.Semaphore(1)

shutil.rmtree(WORK, ignore_errors=True); os.makedirs(WORK, exist_ok=True)
atexit.register(lambda: shutil.rmtree(WORK, ignore_errors=True))

def owner_id():
    # Each browser gets a signed, HttpOnly session cookie. Jobs are visible only to that browser session.
    if 'owner_id' not in session:
        session['owner_id'] = uuid.uuid4().hex
    return session['owner_id']

def owns(j):
    return bool(j) and j.get('_owner') == owner_id()

def public(j):
    return {k: v for k, v in j.items() if not k.startswith('_')}

def jdir(i): return os.path.join(WORK, i)

def safe_stem(name):
    stem = os.path.splitext(os.path.basename(name))[0]
    return re.sub(r'[^\w\-. ]+', '_', stem).strip() or 'video'

def find(i):
    j = jobs.get(i)
    # Return 404 for another visitor's IDs, so existence is not disclosed.
    if not owns(j): abort(404)
    return j

@app.route('/')
def index(): return send_from_directory('static', 'index.html')

@app.route('/api/jobs')
def list_jobs():
    with lock: return jsonify(jobs=[public(j) for j in jobs.values() if owns(j)], settings=settings, max=MAX_VIDEOS)

@app.route('/api/upload', methods=['POST'])
def upload():
    f = request.files.get('file')
    if not f or not f.filename: return jsonify(error='No file received'), 400
    if request.content_length and request.content_length > MAX_UPLOAD_BYTES + (2 * 1024 * 1024):
        return jsonify(error=f'File is too large for this server. Maximum upload is {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.'), 413
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in ALLOWED: return jsonify(error=f'Unsupported format "{ext or "unknown"}". Use MP4, MOV, WebM, MKV…'), 415
    with lock:
        if sum(1 for j in jobs.values() if owns(j)) >= MAX_VIDEOS: return jsonify(error=f'Your batch is full ({MAX_VIDEOS} videos max)'), 409
        i = uuid.uuid4().hex[:10]; jobs[i] = {'id': i, 'name': f.filename, 'status': 'uploading', 'progress': 0, 'cid': request.headers.get('X-Cid'), '_owner': owner_id()}
    os.makedirs(jdir(i), exist_ok=True)
    src = os.path.join(jdir(i), 'input' + ext)
    f.save(src)
    try:
        info = probe(src)
        det = detect_logo(src, info['width'], info['height'])
        # thumbnail
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', str(min(1.0, info['duration'] / 3)), '-i', src, '-frames:v', '1',
                        '-vf', 'scale=480:-2', '-q:v', '4', os.path.join(jdir(i), 'thumb.jpg')], timeout=60)
    except Exception as e:
        shutil.rmtree(jdir(i), ignore_errors=True)
        with lock: jobs.pop(i, None)
        return jsonify(error=f'"{f.filename}" could not be read: {e}'), 422
    # use calibrated default position unless detection found it clearly elsewhere
    reg = default_region(info['width'], info['height']); s = min(info['width'], info['height']) / 720
    if abs(det['cx'] - reg['cx']) > 1.6 * s or abs(det['cy'] - reg['cy']) > 1.6 * s: reg = dict(cx=det['cx'], cy=det['cy'], r=det['r'])
    conf = det['confidence']
    j = jobs[i]
    j.update(status='ready' if conf >= CONF_OK else 'needs_region', progress=0, width=info['width'], height=info['height'],
             fps=round(info['fps'], 2), duration=round(info['duration'], 2), size=os.path.getsize(src), has_audio=info['has_audio'],
             confidence=round(conf, 2), c2pa=has_c2pa(src), region=reg, manual=False, error=None, thumb=True,
             message=None if conf >= CONF_OK else 'Gemini logo not found automatically. Adjust the region, or process anyway.',
             _src=src, _cancel=False, _procs=[])
    return jsonify(public(j))

def run_job(i):
    j = jobs.get(i)
    if not j: return
    with sem:
        if j.get('_cancel') or i not in jobs: j['status'] = 'cancelled' if i in jobs else j['status']; return
        j.update(status='processing', progress=0, error=None, message=None)
        out = os.path.join(jdir(i), 'output.mp4'); tmp = out + '.part.mp4'
        try:
            r = process_video(j['_src'], tmp, j['region'], quality_crf=settings['crf'],
                              progress=lambda p: j.update(progress=round(p, 3)), cancelled=lambda: j.get('_cancel') or i not in jobs,
                              proc_holder=j['_procs'])
            os.replace(tmp, out)
            j.update(status='done', progress=1.0, output=True, processed_at=time.time(), alpha=round(r['alpha'], 3), message=None)
            j['size_out'] = os.path.getsize(out); j['v'] = j.get('v', 0) + 1
        except Cancelled:
            j.update(status='cancelled', progress=0, message='Cancelled')
        except Exception as e:
            if j.get('_cancel') or i not in jobs:      # killing ffmpeg breaks the pipe first - that is a cancel, not a failure
                j.update(status='cancelled', progress=0, message='Cancelled', error=None)
            else:
                j.update(status='failed', progress=0, error=str(e)[:400])
        finally:
            j['_procs'] = []
            if os.path.exists(tmp): os.remove(tmp)

@app.route('/api/process', methods=['POST'])
def process():
    d = request.get_json(force=True); ids = d.get('ids') or []; force = d.get('force', False); started = []
    for i in ids:
        j = jobs.get(i)
        if not owns(j) or j['status'] in ('processing', 'queued', 'uploading'): continue
        if j['status'] == 'needs_region' and not force: continue
        j.update(status='queued', progress=0, _cancel=False, error=None, message=None)
        pool.submit(run_job, i); started.append(i)
    return jsonify(started=started)

@app.route('/api/cancel', methods=['POST'])
def cancel():
    ids = (request.get_json(force=True) or {}).get('ids') or [i for i, j in jobs.items() if owns(j)]
    for i in ids:
        j = jobs.get(i)
        if owns(j) and j['status'] in ('queued', 'processing'):
            j['_cancel'] = True
            for p in list(j.get('_procs', [])):
                try: p.kill()
                except Exception: pass
            if j['status'] == 'queued': j.update(status='cancelled', message='Cancelled')
    return jsonify(ok=True)

@app.route('/api/jobs/<i>/region', methods=['POST'])
def set_region(i):
    j = find(i); d = request.get_json(force=True)
    cx, cy, r = float(d['cx']), float(d['cy']), float(d['r'])
    w, h = j['width'], j['height']
    if not (0 <= cx <= w and 0 <= cy <= h and 4 <= r <= min(w, h) / 3): return jsonify(error='Region is outside the frame'), 400
    j.update(region=dict(cx=cx, cy=cy, r=r), manual=True, confidence=1.0)
    if j['status'] in ('needs_region', 'failed', 'cancelled', 'ready', 'done'):
        j.update(status='ready', message=None, error=None, progress=0)
    return jsonify(public(j))

@app.route('/api/jobs/<i>/auto', methods=['POST'])
def reset_region(i):
    j = find(i); reg = default_region(j['width'], j['height'])
    j.update(region=reg, manual=False); return jsonify(public(j))

@app.route('/api/jobs/<i>', methods=['DELETE'])
def delete(i):
    j = jobs.get(i)
    if not owns(j): return jsonify(ok=True)
    j['_cancel'] = True
    for p in list(j.get('_procs', [])):
        try: p.kill()
        except Exception: pass
    with lock: jobs.pop(i, None)
    threading.Timer(1.0, lambda: shutil.rmtree(jdir(i), ignore_errors=True)).start()
    return jsonify(ok=True)

@app.route('/media/<i>/<kind>')
def media(i, kind):
    j = find(i)
    p = {'original': j.get('_src'), 'processed': os.path.join(jdir(i), 'output.mp4'), 'thumb': os.path.join(jdir(i), 'thumb.jpg')}.get(kind)
    if not p or not os.path.exists(p): abort(404)
    r = send_file(p, conditional=True, max_age=0); r.headers['Cache-Control'] = 'no-store'; return r

def out_name(j): return safe_stem(j['name']) + '_clean.mp4'

@app.route('/api/jobs/<i>/download')
def download(i):
    j = find(i); p = os.path.join(jdir(i), 'output.mp4')
    if not os.path.exists(p): abort(404)
    return send_file(p, as_attachment=True, download_name=out_name(j), mimetype='video/mp4')

@app.route('/api/zip')
def zip_all():
    ids = [x for x in (request.args.get('ids') or '').split(',') if x] or [i for i, j in jobs.items() if owns(j)]
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix='.zip', dir=WORK); tmp.close(); used = set(); n = 0
    with zipfile.ZipFile(tmp.name, 'w', zipfile.ZIP_STORED) as z:      # mp4 is already compressed
        for i in ids:
            j = jobs.get(i); p = os.path.join(jdir(i), 'output.mp4')
            if not owns(j) or j['status'] != 'done' or not os.path.exists(p): continue
            nm = out_name(j); k = 2
            while nm in used: nm = f"{safe_stem(j['name'])}_clean_{k}.mp4"; k += 1
            used.add(nm); z.write(p, nm); n += 1
    if n:
        with zipfile.ZipFile(tmp.name, 'a', zipfile.ZIP_DEFLATED) as z:
            z.writestr('ABOUT_THESE_FILES.txt', EDIT_NOTE + '\n\nKeep your original files if you need the original provenance information.\n'
                       'Only the visible logo is edited; invisible watermarks (e.g. SynthID) are not targeted or verified by this tool.\n')
    if not n: os.remove(tmp.name); return jsonify(error='No processed videos to download yet'), 404
    resp = send_file(tmp.name, as_attachment=True, download_name='playground-by-jay-videos.zip', mimetype='application/zip')
    resp.call_on_close(lambda: os.path.exists(tmp.name) and os.remove(tmp.name))
    return resp

@app.route('/api/settings', methods=['POST'])
def set_settings():
    d = request.get_json(force=True)
    if d.get('crf') in (10, 14, 18): settings['crf'] = d['crf']
    return jsonify(settings)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5173))
    if not shutil.which('ffmpeg') or not shutil.which('ffprobe'):
        raise SystemExit('FFmpeg not found. Install it with:  brew install ffmpeg')
    print(f'\n  Playground by Jay  ->  http://127.0.0.1:{port}\n')
    if os.environ.get('NO_BROWSER') != '1': threading.Timer(1.0, lambda: webbrowser.open(f'http://127.0.0.1:{port}')).start()
    app.run(host=os.environ.get('HOST', '127.0.0.1'), port=port, threaded=True)
