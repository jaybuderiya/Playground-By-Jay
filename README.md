# Playground by Jay — AI Video Cleanup Playground

A local web app that removes the visible Gemini logo (the semi‑transparent four‑point star) from videos **you generated or have permission to edit**. Nothing leaves your Mac; no paid APIs.

## Install & run (macOS)

```bash
cd playground-by-jay
chmod +x run.sh "Start Playground.command"   # first time only
./run.sh
```
`run.sh` installs FFmpeg with Homebrew if missing, creates a `.venv`, installs the three Python packages in `requirements.txt`, starts the server and opens http://127.0.0.1:5173. Afterwards you can also just double‑click **Start Playground.command**. Stop with Ctrl+C.

Manual route: `brew install ffmpeg python` → `python3 -m venv .venv && source .venv/bin/activate` → `pip install -r requirements.txt` → `python app.py`.

## How to use
1. Drop up to 20 videos (MP4, MOV, WebM, MKV…). Each card shows thumbnail, duration, resolution, fps, size and status.
2. The logo is detected automatically (confidence shown). If it isn't found, the card says so and **won't be processed automatically** — use **Adjust area** (drag the outline, zoom, resize) then **Save & remove logo**.
3. **Remove Gemini Logo** processes the whole batch (2 videos in parallel); per‑video and overall progress are live; **Cancel** works at any time; failed/cancelled videos can be retried individually.
4. Check results with **Compare** (draggable before/after wipe, synced playback), then **Download** one video or **Download All** (one ZIP of everything that succeeded).
Settings (⚙): output quality — Balanced / High (default) / Maximum.

## How removal works (and what it is NOT)
This is **not generative/AI inpainting**. The Gemini logo is a static, semi‑transparent white overlay (opacity ≈ 0.29 in your samples), so the real background is still in the pixels. The engine:
1. builds an anti‑aliased star mask at the detected position/size,
2. estimates the logo opacity per video,
3. mathematically inverts the overlay (`background = (observed − α·white) / (1 − α)`),
4. inpaints only a thin edge band (OpenCV Telea) to hide codec‑blur residue.

Because it is deterministic and the logo is static, it can't flicker. No ML model is used, so nothing needs downloading. If a future logo version is opaque or much larger, this method will degrade and a learned video‑inpainting model (e.g. ProPainter/LaMa) would be needed — that's not included.

## What was verified (on the 4 sample videos you uploaded)
- All 4 (two 720×1280, two 1280×720, 8 s, 24 fps): logo detected at 0.97 confidence, removed with no visible halo at 5× zoom; no flicker (frame‑to‑frame change in the logo area equals the original's); a video *without* the logo scores 0.07 and is refused.
- Output keeps resolution, fps, frame count and duration; AAC audio is a **bit‑exact copy** (verified with `cmp`).
- Also tested: 32 s video (768 frames), 1080p/30 fps file derived from a sample, batch of 4, ZIP, cancel/retry, bad files, UI in headless Chromium with no console errors.

## Limitations — please read
- **Only 720p Gemini samples were real.** 1080p was tested by upscaling a sample, which checks the code path, not what Gemini actually renders at 1080p. The logo is assumed to be ~48 px wide, centred 120 px from the right/bottom edge at 720 px short side, scaling with resolution. If detection confidence is low, use the manual tool.
- **Re‑encoding:** the whole video is re‑encoded (H.264, CRF 14 by default), so it is one generation lossy (≈ 40.8 dB luma PSNR vs the original in our test; chroma ≈ 52 dB) and files can be larger than the input (a 2.2 MB sample became 6.6 MB). Pick **Balanced** for smaller files.
- **Provenance:** your files carry a signed C2PA/Content Credentials manifest. An edited video cannot keep a valid one, so it is **not carried over**; outputs are labelled as edited copies in their metadata (`comment`, `edited_by`, `original_encoder`) and the ZIP includes `ABOUT_THESE_FILES.txt`. Keep your originals. This tool does not target or verify invisible watermarks (e.g. SynthID).
- Not supported: HDR/BT.2020 sources (refused with a clear message). 10‑bit input is converted to 8‑bit; variable‑frame‑rate input is written at its nominal rate.
- Speed ≈ 0.8× real time per 720p video per worker, so a 3‑minute clip takes a few minutes.
- Install steps were scripted but could not be run on a Mac in my environment; the app itself was tested on Linux with FFmpeg + OpenCV.
- Files live in `workspace/` while the app runs and are deleted on removal and on exit.
