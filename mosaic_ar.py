#!/usr/bin/env python3

import queue
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np

from mosaic_core import (ID_BASE, MARK, TILES, TILE_LIST, ask_path, build_map, choose, decode_items, frame_size, layout,
                         load_cfg, make_key, marker_image, marker_origin, run_menu, save_cfg)


def letterbox(src, gw, gh):
    sh, sw = src.shape[:2]
    s = min(gw / sw, gh / sh)
    nw, nh = max(2, min(gw, round(sw * s))), max(2, min(gh, round(sh * s)))
    small = cv2.resize(src, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    g = np.zeros((gh, gw, 3), np.uint8)
    y, x = (gh - nh) // 2, (gw - nw) // 2
    g[y:y + nh, x:x + nw] = small
    return g



class Encoder:
    def __init__(self, tile, key, vertical):
        self.L = L = layout(tile, vertical)
        perm, orient, _ = make_key(L["cols"], L["rows"], key)
        self.m1, self.m2 = build_map(L["cols"], L["rows"], tile, perm, orient, decode=False)
        self.base = np.full((frame_size(vertical)[1], frame_size(vertical)[0], 3), 255, np.uint8)
        for c in range(4):
            x, y = marker_origin(vertical, c)
            mid = ID_BASE[vertical] + 4 * TILE_LIST.index(tile) + c
            self.base[y:y + MARK, x:x + MARK] = marker_image(mid)[..., None]

    def encode(self, src):
        L = self.L
        frame = self.base.copy()
        g = letterbox(src, L["gw"], L["gh"])
        frame[L["gy"]:L["gy"] + L["gh"], L["gx"]:L["gx"] + L["gw"]] = cv2.remap(g, self.m1, self.m2, cv2.INTER_NEAREST)
        return frame


def encode_video(src, dst, tile, key):
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        print(f"Не удалось открыть: {src}")
        return False
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sw, sh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vertical = sh > sw
    enc = Encoder(tile, key, vertical)
    fw, fh = frame_size(vertical)
    print(f"{sw}x{sh}, {fps:.2f} fps, {total} кадров -> {fw}x{fh}, плиток {enc.L['cols']}x{enc.L['rows']} по {tile} px")
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{fw}x{fh}",
           "-framerate", f"{fps:.6f}", "-i", "-", "-an",
           "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
           "-c:v", "libx264", "-preset", "faster", "-crf", "14",
           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv",
           "-movflags", "+faststart", dst]
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    frames = queue.Queue(maxsize=8)

    def reader():                       
        while True:
            ok, fr = cap.read()
            frames.put(fr if ok else None)
            if not ok:
                return

    threading.Thread(target=reader, daemon=True).start()
    done, t0 = 0, time.time()
    try:
        while (fr := frames.get()) is not None:
            ff.stdin.write(enc.encode(fr).tobytes())
            done += 1
            if done % 15 == 0:
                sp = done / (time.time() - t0)
                print(f"\r{done}/{total} ({100 * done // max(total, 1)}%), {sp:.1f} кадр/с, ~{(total - done) / sp:.0f} с   ", end="", flush=True)
    except BrokenPipeError:
        pass
    finally:
        try:
            ff.stdin.close()
        except Exception:
            pass
    cap.release()
    err = ff.stderr.read().decode("utf-8", "replace").strip()
    if ff.wait() != 0:
        print("\nffmpeg завершился с ошибкой:\n" + err)
        return False
    print(f"\nГотово: {dst}")
    return True


def ffmpeg_exe():
    """ffmpeg, встроенный в пакет imageio-ffmpeg (ставить отдельно не нужно); иначе ffmpeg из PATH."""
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return shutil.which("ffmpeg")


def menu_encode(cfg):
    if not ffmpeg_exe():
        print("ffmpeg не найден: pip install imageio-ffmpeg")
        return
    p = ask_path("Путь к видео или папке (можно перетащить в окно)")
    if not p or not p.exists():
        print("Не найдено.")
        return
    exts = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
    files = sorted(f for f in p.iterdir() if f.suffix.lower() in exts and not f.stem.endswith("_mosaic")) if p.is_dir() else [p]
    print(f"Плитка {cfg['tile']} px, звук убирается.")
    for i, f in enumerate(files, 1):
        dst = f.with_name(f.stem + "_mosaic.mp4")
        print(f"\n[{i}/{len(files)}] {f.name}")
        if dst.exists() and input("Файл уже есть, перезаписать? (y/N): ").strip().lower() != "y":
            continue
        encode_video(str(f), str(dst), cfg["tile"], cfg["key"])
    print("\nНа YouTube смотрите в 1080p: качество выберите вручную, не «Авто».")


def menu_settings(cfg):
    while True:
        c = choose("Настройки (влияют на шифрование; расшифровка читает размер плитки с меток сама)",
                   [f"Размер плитки: {cfg['tile']} px", f"Ключ: {cfg['key']}"])
        if c == 0:
            return
        if c == 1:
            t = choose("Размер плитки", [f"{k} px — {v}" for k, v in TILES.items()])
            if t:
                cfg["tile"] = TILE_LIST[t - 1]
        else:
            k = input("Новый ключ (без пробелов, пусто = не менять; тот же ключ нужен и при расшифровке): ").strip()
            if k and not any(ch.isspace() for ch in k):
                cfg["key"] = k
        save_cfg(cfg)


def main():
    cfg = load_cfg()
    run_menu("MOSAIC AR", [("Зашифровать видео", lambda: menu_encode(cfg))] + decode_items(cfg)
             + [("Настройки", lambda: menu_settings(cfg))])


if __name__ == "__main__":
    main()
