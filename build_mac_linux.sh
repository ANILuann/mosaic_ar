#!/bin/sh
# Builds MosaicView and MosaicAR for the OS you run it on (macOS or Linux). Result in dist/.
set -e
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip pyinstaller numpy opencv-python mss imageio-ffmpeg
python -m PyInstaller --clean --onefile --name MosaicView mosaic_view.py
python -m PyInstaller --onefile --name MosaicAR --collect-all imageio_ffmpeg mosaic_ar.py
echo "Done: dist/MosaicView and dist/MosaicAR"
