@echo off
rem Builds MosaicView.exe (for clients) and MosaicAR.exe (full version). Needs Python 3.9+; the result in dist\ runs without Python.
py -m venv .venv || goto :err
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip pyinstaller numpy opencv-python mss dxcam imageio-ffmpeg || goto :err
python -m PyInstaller --clean --onefile --name MosaicView --collect-all dxcam --collect-all comtypes mosaic_view.py || goto :err
python -m PyInstaller --onefile --name MosaicAR --collect-all dxcam --collect-all comtypes --collect-all imageio_ffmpeg mosaic_ar.py || goto :err
echo.
echo Done: dist\MosaicView.exe and dist\MosaicAR.exe
pause
exit /b 0
:err
echo Build failed.
pause
exit /b 1
