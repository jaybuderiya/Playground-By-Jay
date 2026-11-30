"""Playground by Jay - Gemini logo removal engine.

Method (classical, no ML model):
  1. The Gemini logo is a static, semi-transparent white 4-point star composited on every frame:
         observed = (1 - a*M) * background + a*M*WHITE
     M is the star's anti-aliased shape mask, `a` is its opacity (estimated per video).
  2. We invert that equation per pixel to recover the background underneath.
  3. A thin band around the star edge (where codec blur makes M inexact) is inpainted
     with OpenCV's Telea method and feathered into the result.
This is NOT generative AI inpainting. It works well because the logo is semi-transparent
(the real background is still in the pixels). If the logo is opaque/large, quality will drop.
"""
import cv2, numpy as np, subprocess, json, os

# Keep OpenCV from spawning many worker threads on small cloud instances.
cv2.setNumThreads(1)

STAR_P = 0.62          # superellipse exponent fitted from reference videos
STAR_R = 28.0          # half-diagonal (px) at 720px short side
OFFSET = 120.0         # distance from right/bottom edge to star centre at 720px short side
CAL_DX, CAL_DY = -0.6, -0.6   # sub-pixel centre correction (px at 720p), fitted

def default_region(w, h):
    s = min(w, h) / 720.0
    return dict(cx=w - OFFSET * s + CAL_DX * s, cy=h - OFFSET * s + CAL_DY * s, r=STAR_R * s)

def star_mask(shape, cx, cy, r, ss=4):
    h, w = shape
    ys = (np.arange(h * ss) + .5) / ss; xs = (np.arange(w * ss) + .5) / ss
    X, Y = np.meshgrid(xs, ys)
    v = (np.abs(X - cx) / r) ** STAR_P + (np.abs(Y - cy) / r) ** STAR_P <= 1
    return v.reshape(h, ss, w, ss).mean((1, 3)).astype(np.float32)

class Remover:
    def __init__(self, w, h, region=None):
        reg = region or default_region(w, h)
        self.w, self.h = w, h
        pad = int(reg['r'] * 1.6) + 6
        self.x0 = max(0, int(reg['cx']) - pad); self.x1 = min(w, int(reg['cx']) + pad)
        self.y0 = max(0, int(reg['cy']) - pad); self.y1 = min(h, int(reg['cy']) + pad)
        rh, rw = self.y1 - self.y0, self.x1 - self.x0
        self.M = star_mask((rh, rw), reg['cx'] - self.x0, reg['cy'] - self.y0, reg['r'])
        hard = (self.M > 0.02).astype(np.uint8)
        k = max(2, int(round(reg['r'] / 9)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
        core = cv2.erode((self.M > 0.98).astype(np.uint8), ker)
        self.hard = hard
        self.band = (cv2.dilate(hard, ker) & (1 - core)).astype(np.uint8)
        self.band_soft = cv2.GaussianBlur(self.band.astype(np.float32), (0, 0), max(0.8, k / 2))
        self.ring = (cv2.dilate(hard, ker * 3 if False else cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (4 * k + 1, 4 * k + 1))) & (1 - cv2.dilate(hard, ker))).astype(bool)
        self.alpha = 0.35
        self.rad = max(2, int(round(reg['r'] / 9)))

    def roi(self, frame): return frame[self.y0:self.y1, self.x0:self.x1]

    def estimate_alpha(self, roi_frames):
        """Fit logo opacity from sample frames: compare star interior with inpainted background."""
        vals = []
        inner = (self.M > 0.98)
        for f in roi_frames:
            bg = cv2.inpaint(f, cv2.dilate(self.hard, np.ones((3, 3), np.uint8)), self.rad + 2, cv2.INPAINT_TELEA).astype(np.float32)
            obs = f.astype(np.float32)
            d = (255.0 - bg)
            ok = inner[..., None] & (d > 60)
            if ok.sum() < 30: continue
            vals.append(np.median(((obs - bg)[ok.repeat(1, -1) if False else ok]) / d[ok]))
        if vals:
            self.alpha = float(np.clip(np.median(vals), 0.08, 0.7))
        return self.alpha

    def clean_roi(self, roi):
        a = self.alpha; M = self.M[..., None]
        obs = roi.astype(np.float32)
        rev = (obs - a * 255.0 * M) / np.maximum(1.0 - a * M, 0.2)
        rev = np.clip(rev, 0, 255).astype(np.uint8)
        inp = cv2.inpaint(rev, self.band, self.rad, cv2.INPAINT_TELEA)
        w = self.band_soft[..., None]
        out = rev.astype(np.float32) * (1 - w) + inp.astype(np.float32) * w
        return np.clip(out + 0.5, 0, 255).astype(np.uint8)

    def clean_frame(self, frame):
        out = frame.copy()
        out[self.y0:self.y1, self.x0:self.x1] = self.clean_roi(self.roi(frame))
        return out

def probe(path):
    r = subprocess.run(['ffprobe', '-v', 'error', '-print_format', 'json', '-show_streams', '-show_format', path],
                       capture_output=True, text=True)
    if r.returncode: raise RuntimeError('Unsupported or corrupt video file')
    j = json.loads(r.stdout)
    v = next((s for s in j['streams'] if s['codec_type'] == 'video'), None)
    if not v: raise RuntimeError('No video stream found')
    n, d = (v.get('r_frame_rate', '24/1').split('/') + ['1'])[:2]
    fps = float(n) / float(d or 1) if float(d or 1) else 24.0
    dur = float(j['format'].get('duration') or v.get('duration') or 0)
    rot = 0
    for sd in v.get('side_data_list', []) or []:
        if 'rotation' in sd: rot = int(sd['rotation'])
    return dict(encoder=(j['format'].get('tags') or {}).get('encoder', ''), color_space=v.get('color_space', 'unknown'), color_transfer=v.get('color_transfer', 'unknown'),
                pix_fmt=v.get('pix_fmt', ''), width=int(v['width']), height=int(v['height']), fps=fps, duration=dur,
                has_audio=any(s['codec_type'] == 'audio' for s in j['streams']),
                size=int(j['format'].get('size', 0)), rotation=rot, codec=v.get('codec_name'))


def has_c2pa(path, chunk=8 << 20):
    """True if the file contains a C2PA / Content Credentials manifest (scans the file in chunks)."""
    tail = b''
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b: return False
            if b'c2pa' in tail + b[:8] or b'c2pa' in b: return True
            tail = b[-8:]

EDIT_NOTE = ('Edited copy: the visible Gemini logo was removed with Playground by Jay. This is not the original file; '
             'the original Content Credentials (C2PA) manifest cannot carry over to an edited video.')

# ---------------------------------------------------------------- detection
def _sample_frames(path, n=12, w=None, h=None):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames = []
    idx = np.linspace(0, max(total - 1, 0), n).astype(int) if total > 0 else range(0, n * 5, 5)
    for i in idx:
        if total > 0: cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, f = cap.read()
        if ok: frames.append(f)
    cap.release()
    return frames

def detect_logo(path, w, h, frames=None):
    """Search near the default position for the star, retaining only small ROI crops.

    The previous implementation held 12 full-resolution frames in RAM. On 4K footage
    that alone can exceed 250 MB. This version reads each sample, crops the search area,
    and discards the full frame immediately.
    """
    reg = default_region(w, h)
    s = min(w, h) / 720.0
    m = int(30 * s + reg['r'] * 1.3)
    x0, x1 = max(0, int(reg['cx']) - m), min(w, int(reg['cx']) + m)
    y0, y1 = max(0, int(reg['cy']) - m), min(h, int(reg['cy']) + m)

    if frames is not None:
        crops = [cv2.cvtColor(f[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY) for f in frames]
    else:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        idx = np.linspace(0, max(total - 1, 0), 12).astype(int) if total > 0 else range(0, 60, 5)
        crops = []
        for frame_idx in idx:
            if total > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_idx))
            ok, frame = cap.read()
            if ok:
                crop = frame[y0:y1, x0:x1]
                if crop.size:
                    crops.append(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY))
            del frame
        cap.release()
    if len(crops) < 3: return dict(reg, confidence=0.0)
    stack = np.stack(crops).astype(np.float32)
    del crops
    med = np.median(stack, 0)
    # score on the temporal median so the (static) logo stays and moving content washes out
    tsz = int(reg['r'] * 2 + 3)
    tpl = star_mask((tsz, tsz), tsz / 2, tsz / 2, reg['r'])
    res = cv2.matchTemplate(med, tpl, cv2.TM_CCOEFF_NORMED)
    _, mx, _, loc = cv2.minMaxLoc(res)
    cx = x0 + loc[0] + tsz / 2 + CAL_DX * s * 0  # template centre
    cy = y0 + loc[1] + tsz / 2
    # contrast check: star interior must be brighter than its surroundings in the median
    M = star_mask(med.shape, cx - x0, cy - y0, reg['r'])
    inner = M > .98
    ring = (cv2.dilate((M > .02).astype(np.uint8), np.ones((9, 9), np.uint8)) & (1 - cv2.dilate((M > .02).astype(np.uint8), np.ones((3, 3), np.uint8)))).astype(bool)
    contrast = float(med[inner].mean() - med[ring].mean()) if inner.any() and ring.any() else 0.0
    # static check: star pixels vary less over time than their surroundings
    tstd_in = float(stack[:, inner].std(0).mean()); tstd_out = float(stack[:, ring].std(0).mean())
    conf = float(mx) if (contrast > 4 and tstd_in <= tstd_out * 1.5 + 3) else float(mx) * 0.3
    return dict(cx=float(cx), cy=float(cy), r=reg['r'], confidence=conf, contrast=contrast)

# ---------------------------------------------------------------- processing
class Cancelled(Exception): pass

_MATRIX = {'bt709': 'bt709', 'smpte170m': 'smpte170m', 'bt470bg': 'bt470bg'}

def pick_matrix(info, h):
    cs = info.get('color_space', 'unknown')
    if cs in _MATRIX: return _MATRIX[cs]
    return 'bt709' if h >= 720 else 'smpte170m'     # same guess players make for untagged video


def _sample_roi_frames(path, remover, n=10):
    """Sample only the logo ROI, not complete frames, for opacity estimation."""
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    idx = np.linspace(0, max(total - 1, 0), n).astype(int) if total > 0 else range(0, n * 5, 5)
    rois = []
    for i in idx:
        if total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            roi = remover.roi(frame)
            if roi.shape[:2] == remover.M.shape:
                rois.append(roi.copy())
        del frame
    cap.release()
    return rois


def process_video(src, dst, region, quality_crf=14, progress=lambda p: None, cancelled=lambda: False, proc_holder=None):
    info = probe(src)
    w, h = info['width'], info['height']
    if abs(info['rotation']) in (90, 270): w, h = h, w
    fps = info['fps'] or 24.0
    if info['color_transfer'] in ('smpte2084', 'arib-std-b67') or info['color_space'].startswith('bt2020'):
        raise RuntimeError('HDR / BT.2020 video is not supported (it would be tone-shifted). Please use an SDR file.')
    mx = pick_matrix(info, h)
    preset = os.environ.get('FFMPEG_PRESET', 'medium')
    rm = Remover(w, h, region)
    roi_frames = _sample_roi_frames(src, rm, 10)
    rm.estimate_alpha(roi_frames)
    del roi_frames
    total = max(1, int(round(info['duration'] * fps)))
    rd = subprocess.Popen(['ffmpeg', '-v', 'error', '-i', src, '-an', '-sn', '-vf', f'scale=in_color_matrix={mx}:in_range=tv',
                           '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    audio = ['-map', '1:a?', '-c:a', 'copy'] if True else []
    if info['has_audio']:
        ac = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'a:0', '-show_entries', 'stream=codec_name', '-of', 'csv=p=0', src],
                            capture_output=True, text=True).stdout.strip()
        audio = ['-map', '1:a:0', '-c:a', 'copy'] if ac in ('aac', 'mp3') else ['-map', '1:a:0', '-c:a', 'aac', '-b:a', '256k']
    else:
        audio = []
    wr = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{w}x{h}', '-framerate', repr(fps),
                           '-i', '-', '-i', src, '-map', '0:v:0', *audio, '-map_metadata', '1',
                           '-vf', f'scale=out_color_matrix={mx}:out_range=tv,format=yuv420p',
                           '-c:v', 'libx264', '-preset', preset, '-threads', '1', '-crf', str(quality_crf), '-colorspace', mx, '-color_range', 'tv',
                           '-movflags', '+faststart+use_metadata_tags',
                           '-metadata', 'comment=' + EDIT_NOTE, '-metadata', 'edited_by=Playground by Jay',
                           *(['-metadata', 'original_encoder=' + info['encoder']] if info.get('encoder') else []), dst], stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc_holder is not None: proc_holder.extend([rd, wr])
    fsize = w * h * 3; n = 0
    try:
        while True:
            if cancelled(): raise Cancelled()
            buf = rd.stdout.read(fsize)
            if len(buf) < fsize: break
            fr = np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
            wr.stdin.write(rm.clean_frame(fr).tobytes())
            n += 1
            if n % 6 == 0: progress(min(0.99, n / total))
        wr.stdin.close()
        wr.wait(); rd.wait()
        if wr.returncode != 0:
            raise RuntimeError('Encoding failed: ' + wr.stderr.read().decode(errors='ignore')[-300:])
        if n == 0:
            raise RuntimeError('Could not decode any frames from this file')
    except BaseException:
        for p in (rd, wr):
            try: p.kill()
            except Exception: pass
        if os.path.exists(dst): os.remove(dst)
        raise
    progress(1.0)
    return dict(alpha=rm.alpha, frames=n)
