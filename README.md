<img width="606" height="1080" alt="image" src="https://github.com/user-attachments/assets/2d3ef908-8c10-46c9-b0a6-fe4f3fc5bb98" />


Mosaic AR — мозаичное шифрование видео и расшифровка в реальном времени.

Запуск:  python mosaic_ar.py     (всё управление через меню; нужен mosaic_core.py рядом)

Шифрование: кадр режется на плитки, плитки перемешиваются, каждая случайно поворачивается/зеркалится
(8 вариантов). По углам стоят крупные метки ArUco: по ним декодер находит экран, выпрямляет
перспективу и читает размер плитки, так что при расшифровке ничего настраивать не нужно.

Нужны: 
Python 3.9+, numpy, opencv-python (>=4.7), imageio-ffmpeg (встроенный ffmpeg),
mss и dxcam (Windows, по желанию) — для режима «экран»:
pip install numpy opencv-python imageio-ffmpeg mss dxcam
