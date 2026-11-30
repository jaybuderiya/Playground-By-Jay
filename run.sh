#!/bin/bash
# Playground by Jay - one-command launcher for macOS
cd "$(dirname "$0")" || exit 1
if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then echo "Installing FFmpeg via Homebrew…"; brew install ffmpeg
  else echo "FFmpeg is required. Install Homebrew (https://brew.sh) then run:  brew install ffmpeg"; exit 1; fi
fi
command -v python3 >/dev/null 2>&1 || { echo "Python 3 is required:  brew install python"; exit 1; }
[ -d .venv ] || python3 -m venv .venv || exit 1
source .venv/bin/activate
pip install -q --disable-pip-version-check -r requirements.txt || exit 1
exec python app.py
