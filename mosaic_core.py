#!/usr/bin/env python3

import hashlib
import json
import os
import random
import sys
import threading
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

CFG_FILE = Path(os.environ.get("APPDATA") or Path.home() / ".config") / "MosaicAR" / "mosaic.json"
FONT = cv2.FONT_HERSHEY_SIMPLEX

if sys.platform == "win32":     
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        pass


MARK, QZ = 150, 21                                  
GRID_LONG, GRID_SHORT = 1536, 864
TILES = {12: "максимально мелко, только для чистого 1080p и экрана",
         16: "очень мелко", 20: "мелко", 24: "рекомендуется", 32: "крупнее, лучше переживает сжатие"}
TILE_LIST = list(TILES)
ID_BASE = {False: 0, True: 100}                     


def frame_size(vertical):
    return (1080, 1920) if vertical else (1920, 1080)


def grid_area(vertical):
    fw, fh = frame_size(vertical)
    aw, ah = (GRID_SHORT, GRID_LONG) if vertical else (GRID_LONG, GRID_SHORT)
    return (fw - aw) // 2, (fh - ah) // 2, aw, ah


def layout(tile, vertical):
    x0, y0, aw, ah = grid_area(vertical)
    cols, rows = aw // tile, ah // tile
    gw, gh = cols * tile, rows * tile
    return dict(tile=tile, cols=cols, rows=rows, gw=gw, gh=gh,
                gx=x0 + ((aw - gw) // 4) * 2, gy=y0 + ((ah - gh) // 4) * 2)


def grid_quad(L):
    gx, gy, gw, gh = L["gx"], L["gy"], L["gw"], L["gh"]
    return np.float32([[gx, gy], [gx + gw, gy], [gx + gw, gy + gh], [gx, gy + gh]])


def marker_origin(vertical, c):
    fw, fh = frame_size(vertical)
    return [(QZ, QZ), (fw - QZ - MARK, QZ), (fw - QZ - MARK, fh - QZ - MARK), (QZ, fh - QZ - MARK)][c]


def marker_corners(vertical, c):
    x, y = marker_origin(vertical, c)
    return [(x, y), (x + MARK, y), (x + MARK, y + MARK), (x, y + MARK)]



def _aruco():
    if not hasattr(cv2, "aruco"):
        sys.exit("В OpenCV нет cv2.aruco. Выполните: pip install -U opencv-python")
    return cv2.aruco


class MarkerDetector:
    def __init__(self):
        a = _aruco()
        self.d = a.getPredefinedDictionary(a.DICT_4X4_250)
        self.new = hasattr(a, "ArucoDetector")
        p = a.DetectorParameters() if self.new else a.DetectorParameters_create()
        p.adaptiveThreshWinSizeMin, p.adaptiveThreshWinSizeMax, p.adaptiveThreshWinSizeStep = 7, 43, 18
        p.minMarkerPerimeterRate = 0.015
        p.polygonalApproxAccuracyRate = 0.05          
        self.p = p
        self.det = a.ArucoDetector(self.d, p) if self.new else None

    def detect(self, gray):
        a = _aruco()
        corners, ids, _ = self.det.detectMarkers(gray) if self.new else a.detectMarkers(gray, self.d, parameters=self.p)
        if ids is None:
            return []
        return [(int(i), c.reshape(4, 2).astype(np.float32)) for i, c in zip(ids.flatten(), corners)]


@lru_cache(maxsize=64)
def marker_image(mid):
    a = _aruco()
    d = a.getPredefinedDictionary(a.DICT_4X4_250)
    return a.generateImageMarker(d, mid, MARK) if hasattr(a, "generateImageMarker") else a.drawMarker(d, mid, MARK)



@lru_cache(maxsize=16)
def make_key(cols, rows, key):
    """perm[i] — какая плитка лежит на позиции i; orient[i] — её поворот/зеркало (0..7); inv — обратная."""
    seed = int.from_bytes(hashlib.sha256(f"mosaic-ar4|{key}|{cols}x{rows}".encode()).digest()[:8], "big")
    rng = random.Random(seed)
    n = cols * rows
    perm = list(range(n))
    for i in range(n - 1, 0, -1):
        j = int(rng.random() * (i + 1))
        perm[i], perm[j] = perm[j], perm[i]
    orient = np.array([int(rng.random() * 8) for _ in range(n)], np.int32)   
    perm = np.array(perm, np.int32)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(n, dtype=np.int32)
    return perm, orient, inv


def build_map(cols, rows, t, src, orient, decode, inset=0):
    """Карта для cv2.remap: плитка позиции d берётся из плитки src[d] с поворотом orient[d].
    decode=False — точное копирование (кодер); decode=True — билинейная выборка из внутренней части
    плитки (inset px по краю выбрасываются: там сжатие подмешивает цвета соседей)."""
    h, w = rows * t, cols * t
    ys, xs = np.mgrid[0:h, 0:w]
    k = (ys // t) * cols + xs // t
    x = (xs % t + 0.5).astype(np.float32)
    y = (ys % t + 0.5).astype(np.float32)
    o = orient[k]
    fx, fy, tr = (o & 1) > 0, (o & 2) > 0, (o & 4) > 0

    def flip(x, y):
        return np.where(fx, t - x, x), np.where(fy, t - y, y)

    def transpose(x, y):
        return np.where(tr, y, x), np.where(tr, x, y)

    x, y = (transpose(*flip(x, y)) if decode else flip(*transpose(x, y)))   
    if inset:
        scale = (t - 2 * inset) / t
        x, y = inset + x * scale, inset + y * scale
    s = src[k]
    mx = ((s % cols) * t + x - 0.5).astype(np.float32)
    my = ((s // cols) * t + y - 0.5).astype(np.float32)
    return cv2.convertMaps(mx, my, cv2.CV_16SC2, nninterpolation=not decode)



def seam_ratio(img, t):
    """Скачок яркости на границах плиток / внутри плиток: ~1 — швов нет, много больше 1 — перемешано."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)[::2, ::2].astype(np.int16)
    t2 = max(2, t // 2)
    dx, dy = np.abs(np.diff(g, axis=1)).mean(axis=0), np.abs(np.diff(g, axis=0)).mean(axis=1)
    ix, iy = np.arange(g.shape[1] - 1) + 1, np.arange(g.shape[0] - 1) + 1
    b = np.concatenate([dx[ix % t2 == 0], dy[iy % t2 == 0]])
    m = np.concatenate([dx[ix % t2 == t2 // 2], dy[iy % t2 == t2 // 2]])
    return float((b.mean() + 1.0) / (m.mean() + 1.0)) if len(b) and len(m) else 1.0



MODES = {   
    "file":   dict(detect_every=90, wb=False, out_w=1536, smooth=1.0, fallback=True,  det_w=640),
    "screen": dict(detect_every=15, wb=False, out_w=1536, smooth=1.0, fallback=False, det_w=640),
    "camera": dict(detect_every=1,  wb=True,  out_w=1152, smooth=0.6, fallback=False, det_w=960),
}


class Decoder:
    def __init__(self, key, default_tile, mode, min_markers=3, hold=8):
        self.key, self.default_tile, self.m = key, default_tile, mode
        self.min_markers, self.hold = min_markers, hold
        self.det, self.fast = MarkerDetector(), MarkerDetector()  
        self._lock, self.H = threading.Lock(), None
        self.ctx, self.levels_pts = {}, {}
        self.dets, self._res, self._thr = [], None, None
        self.pts, self.vertical, self.tile, self.lost = None, False, None, 0
        self.n_markers, self.err, self.status = 0, None, "searching"
        self.levels, self.lut, self.raw = None, None, None
        self.seam = (None, None, "-")
        self.vel, self.last_c, self._next = np.zeros(2, np.float32), None, 0.0


    def _ctx(self, vertical, tile):
        k = (vertical, tile)
        if k not in self.ctx:
            L = layout(tile, vertical)
            td = max(8, round(self.m["out_w"] * (0.5625 if vertical else 1.0) / L["cols"]))
            _, orient, inv = make_key(L["cols"], L["rows"], self.key)
            inset = 0 if td < 12 else (1 if td <= 26 else 2)
            m1, m2 = build_map(L["cols"], L["rows"], td, inv, orient[inv], True, inset)
            if len(self.ctx) >= 4:
                self.ctx.pop(next(iter(self.ctx)))
            self.ctx[k] = dict(L=L, td=td, m1=m1, m2=m2)
        return self.ctx[k]

    def _level_points(self, vertical):
        """Белые поля рамки и чёрная кайма меток — опорные точки для баланса белого камеры."""
        if vertical not in self.levels_pts:
            fw, fh = frame_size(vertical)
            x0, y0, _, _ = grid_area(vertical)
            ax, ay = np.linspace(200, fw - 200, 30), np.linspace(200, fh - 200, 30)
            wp, bp, cell = [], [], MARK / 6
            for f in (0.3, 0.5, 0.7):
                wp += [(x, y0 * f) for x in ax] + [(x, fh - y0 * f) for x in ax]
                wp += [(x0 * f, y) for y in ay] + [(fw - x0 * f, y) for y in ay]
            for c in range(4):
                ox, oy = marker_origin(vertical, c)
                for j in range(6):
                    bp += [(ox + cell * (j + .5), oy + cell * .5), (ox + cell * (j + .5), oy + MARK - cell * .5),
                           (ox + cell * .5, oy + cell * (j + .5)), (ox + MARK - cell * .5, oy + cell * (j + .5))]
            self.levels_pts[vertical] = (np.float32(wp).reshape(-1, 1, 2), np.float32(bp).reshape(-1, 1, 2))
        return self.levels_pts[vertical]


    @staticmethod
    def _refine(gray, quads):
        """Субпиксельное уточнение углов меток."""
        if not quads:
            return quads
        c0 = np.float32(quads).reshape(-1, 1, 2)
        c1 = c0.copy()
        try:
            cv2.cornerSubPix(gray, c1, (4, 4), (-1, -1), (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01))
            ok = np.linalg.norm((c1 - c0).reshape(-1, 2), axis=1) < 3.0
            c0[ok] = c1[ok]
        except cv2.error:
            pass
        return list(c0.reshape(-1, 4, 2))

    @staticmethod
    def _pose(corner, vertical):
        """Гомография «кадр видео -> картинка камеры/экрана» по найденным меткам и её ошибка в px."""
        obj = np.float32([q for c in corner for q in marker_corners(vertical, c)])
        img = np.float32([q for p in corner.values() for q in p])
        H, _ = cv2.findHomography(obj, img, cv2.RANSAC if len(obj) >= 12 else 0, 4.0)
        if H is None:
            return None, None
        proj = cv2.perspectiveTransform(obj.reshape(-1, 1, 2), H).reshape(-1, 2)
        return H, float(np.mean(np.linalg.norm(proj - img, axis=1)))

    def _locate(self, cam):
        """Полный поиск меток по всему кадру: медленнее, зато находит их где угодно (идёт в фоне и не трогает состояние)."""
        h, w = cam.shape[:2]
        full = cv2.cvtColor(cam, cv2.COLOR_BGR2GRAY)
        s = min(1.0, self.m["det_w"] / max(h, w))
        gray = cv2.resize(full, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else full
        with self._lock:
            found = self.det.detect(gray)
            if s < 1 and len(found) < self.min_markers:     
                s, found = 1.0, self.det.detect(full)
        dets = [(i, p / s) for i, p in found]
        if dets:  
            dets = [(i, q) for (i, _), q in zip(dets, self._refine(full, [p for _, p in dets]))]
        n_ids = 4 * len(TILE_LIST)
        land = {i: p for i, p in dets if 0 <= i < n_ids}
        port = {i: p for i, p in dets if 100 <= i < 100 + n_ids}
        vertical = len(port) > len(land)
        ids = port if vertical else land
        corner = {(i - ID_BASE[vertical]) % 4: p for i, p in ids.items()}
        votes = [(i - ID_BASE[vertical]) // 4 for i in ids]
        res = dict(dets=dets, n=len(corner), err=None, cam=cam, found=None)
        if len(corner) < self.min_markers:
            return res
        H, err = self._pose(corner, vertical)
        if H is None:
            return res
        res["err"] = err
        res["found"] = (vertical, TILE_LIST[max(set(votes), key=votes.count)], H)
        return res

    def _track(self, cam):
        """Быстрое слежение: метки ищутся только в окнах вокруг того места, где они будут (прошлая поза + скорость).
        Не нашлись в узких окнах (быстрое движение) — сразу пробуем широкие, не дожидаясь полного поиска.
        Выполняется в каждом кадре синхронно, поэтому поза всегда соответствует тому кадру, который расшифровывается."""
        h, w = cam.shape[:2]
        vertical, tile = self.vertical, self.tile
        res = dict(dets=[], n=0, err=None, cam=cam, found=None)
        for mf in (0.6, 2.5):
            corner, dets, sizes = {}, [], []
            for c in range(4):
                q = cv2.perspectiveTransform(np.float32(marker_corners(vertical, c)).reshape(-1, 1, 2), self.H).reshape(-1, 2) + self.vel
                s = float(max(np.ptp(q[:, 0]), np.ptp(q[:, 1])))
                if s < 12:
                    continue
                m = mf * s
                x0, y0 = int(max(0, q[:, 0].min() - m)), int(max(0, q[:, 1].min() - m))
                x1, y1 = int(min(w, q[:, 0].max() + m)), int(min(h, q[:, 1].max() + m))
                if x1 - x0 < 16 or y1 - y0 < 16:
                    continue
                crop = cv2.cvtColor(cam[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
                k = min(1.0, 90.0 / s)                         
                small = cv2.resize(crop, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else crop
                want = ID_BASE[vertical] + 4 * TILE_LIST.index(tile) + c
                for i, p in self.fast.detect(small):
                    if i == want:                               
                        p = self._refine(crop, [p / k])[0] + np.float32([x0, y0])
                        corner[c] = p
                        dets.append((i, p))
                        sizes.append(s)
                        break
            res = dict(dets=dets, n=len(corner), err=None, cam=cam, found=None)
            if len(corner) < self.min_markers:
                continue
            H, err = self._pose(corner, vertical)
            res["err"] = err
            if H is not None and err <= max(4.0, 0.03 * float(np.mean(sizes))):
                res["found"] = (vertical, tile, H)
                break
        return res

    def _update_levels(self, vertical, H, cam):
        h, w = cam.shape[:2]
        wp, bp = self._level_points(vertical)

        def sample(pts, pct):
            p = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
            xi, yi = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
            ok = (xi >= 1) & (xi < w - 1) & (yi >= 1) & (yi < h - 1)
            return np.percentile(cam[yi[ok], xi[ok]].astype(np.float32), pct, axis=0) if ok.sum() >= len(pts) // 3 else None

        white, black = sample(wp, 60), sample(bp, 40)
        if white is None:
            return
        black = np.minimum(black if black is not None else np.zeros(3, np.float32), white - 30)
        new = np.stack([white, black])
        self.levels = new if self.levels is None else 0.7 * self.levels + 0.3 * new
        white, black = self.levels
        v = np.arange(256, dtype=np.float32)[:, None]
        self.lut = np.clip((v - black) * 255.0 / np.maximum(white - black, 30), 0, 255).astype(np.uint8).reshape(256, 1, 3)

    def _apply(self, res, track=False):
        self.dets, self.n_markers, self.err = res["dets"], res["n"], res["err"]
        if res["found"]:
            vertical, tile, H = res["found"]
            new = cv2.perspectiveTransform(grid_quad(layout(tile, vertical)).reshape(-1, 1, 2), H).reshape(-1, 2)
            if (vertical, tile) != (self.vertical, self.tile) or self.pts is None or self.m["smooth"] >= 1.0:
                self.pts = new
            else:    
                a = 1.0 if np.mean(np.linalg.norm(new - self.pts, axis=1)) > 0.04 * np.linalg.norm(new[2] - new[0]) else self.m["smooth"]
                self.pts = a * new + (1 - a) * self.pts
            c = new.mean(axis=0)
            self.vel = np.clip(0.5 * self.vel + 0.5 * (c - self.last_c), -150, 150) if (track and self.last_c is not None) else np.zeros(2, np.float32)
            self.last_c = c
            self.vertical, self.tile, self.lost, self.status, self.H = vertical, tile, 0, "tracking", H
            if self.m["wb"]:
                self._update_levels(vertical, H, res["cam"])
            return
        self.lost += 1
        self.vel, self.last_c = np.zeros(2, np.float32), None
        if self.pts is not None and self.lost <= self.hold:
            self.status = "hold"
        elif self.m["fallback"]:    
            h, w = res["cam"].shape[:2]
            self.vertical, self.tile = h > w, self.tile or self.default_tile
            self.pts = grid_quad(layout(self.tile, self.vertical)) * (w / frame_size(self.vertical)[0])
            self.status, self.H = "assumed", None
        else:
            self.pts, self.status, self.H = None, "searching", None

    def _bg(self, cam):
        r = self._locate(cam)
        self._res = r
        if r["found"] is None:
            self._next = time.time() + 0.08                 

    def close(self):
        if self._thr is not None:
            self._thr.join(2.0)

    def _rectify(self, cam, W, H):
        """Вырезает сетку из кадра камеры/экрана в картинку W x H."""
        pts, src = self.pts.astype(np.float32), cam
        r = np.linalg.norm(pts[1] - pts[0]) / W
        if r > 1.25:       
            src = cv2.resize(cam, None, fx=1 / r, fy=1 / r, interpolation=cv2.INTER_AREA)
            pts = (pts + 0.5) / r - 0.5
        x0, y0 = int(round(pts[0, 0] + 0.5)), int(round(pts[0, 1] + 0.5))
        aligned = (abs(pts[1, 0] - pts[0, 0] - W) < 0.6 and abs(pts[3, 1] - pts[0, 1] - H) < 0.6
                   and abs(pts[1, 1] - pts[0, 1]) < 0.6 and abs(pts[3, 0] - pts[0, 0]) < 0.6)
        if r <= 1.25 and aligned and x0 >= 0 and y0 >= 0 and x0 + W <= src.shape[1] and y0 + H <= src.shape[0]:
            return np.ascontiguousarray(src[y0:y0 + H, x0:x0 + W])      
        M = cv2.getPerspectiveTransform(pts, np.float32([[-.5, -.5], [W - .5, -.5], [W - .5, H - .5], [-.5, H - .5]]))
        return cv2.warpPerspective(src, M, (W, H), flags=cv2.INTER_LINEAR)

    def process(self, cam, detect=True, check=False):
        """Расшифрованный кадр или None, если экран не найден.
        Поза обновляется в каждом кадре быстрым слежением (_track); полный поиск (_locate) запускается,
        только когда метки потеряны: сразу, в фоне, пока держится последняя поза. detect — как часто
        перепроверять кадр без читаемых меток (режим assumed)."""
        bg, self._res = self._res, None
        ok = r = None
        live = not self.m["fallback"]
        if self.H is not None:
            r = self._track(cam)
            ok = r["found"] is not None
        if ok:
            self._apply(r, True)
        elif bg is not None:
            self._apply(bg)
        elif r is not None:
            self._apply(r)
        elif self.pts is None and not live:             
            self._apply(self._locate(cam))
        if (not ok and time.time() >= self._next and (self._thr is None or not self._thr.is_alive())
                and (live or (self.pts is not None and (self.H is not None or detect)))):
            self._thr = threading.Thread(target=self._bg, args=(cam,), daemon=True)
            self._thr.start()
        if self.pts is None:
            return None
        ctx = self._ctx(self.vertical, self.tile)
        td, L = ctx["td"], ctx["L"]
        raw = self._rectify(cam, L["cols"] * td, L["rows"] * td)
        if self.m["wb"] and self.lut is not None:
            raw = cv2.LUT(raw, self.lut)
        dec = cv2.remap(raw, ctx["m1"], ctx["m2"], cv2.INTER_LINEAR)
        self.raw = raw
        if check:
            sd, sr = seam_ratio(dec, td), seam_ratio(raw, td)
            self.seam = (sd, sr, "flat" if sr < 1.2 else ("ok" if sd <= 0.7 * sr else "bad"))
        return dec




class FileSource:
    """mp4 с воспроизведением в реальном времени."""
    def __init__(self, path):
        self.cap = cv2.VideoCapture(path)
        if not self.cap.isOpened():
            raise RuntimeError(f"Не удалось открыть {path}")
        self.fps, self.t0, self.n = self.cap.get(cv2.CAP_PROP_FPS) or 30.0, None, 0

    def read(self):
        ok, fr = self.cap.read()
        if not ok:
            return None
        self.t0 = self.t0 or time.time()
        time.sleep(max(0.0, self.t0 + self.n / self.fps - time.time()))
        self.n += 1
        return fr

    def close(self):
        self.cap.release()


class LiveSource:
    """Фоновый поток, который всегда держит самый свежий кадр (камера или экран)."""
    def __init__(self, factory):
        self.factory, self.frame, self.seq, self.last, self.stop, self.error = factory, None, 0, 0, False, None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            grab, close = self.factory()
            while not self.stop:
                fr = grab()
                if fr is None:
                    time.sleep(0.005)
                    continue
                self.frame, self.seq = fr, self.seq + 1
            close()
        except Exception as e:
            self.error = e

    def read(self):
        t = time.time()
        while self.seq == self.last and time.time() - t < 2.0 and not self.error:
            time.sleep(0.001)
        if self.error:
            raise self.error
        if self.frame is None:
            raise RuntimeError("Источник не отдаёт кадры (камера занята другой программой или выбран не тот источник)")
        self.last = self.seq
        return self.frame

    def close(self):
        self.stop = True


def camera_factory(spec):
    def make():
        idx = int(spec) if str(spec).isdigit() else spec
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW) if (isinstance(idx, int) and sys.platform == "win32") else cv2.VideoCapture(idx)
        if isinstance(idx, int):
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not cap.isOpened():
            raise RuntimeError(f"Не удалось открыть камеру/поток: {spec}")
        return (lambda: cap.read()[1]), cap.release
    return make


_DXCAMS = {}      


def _dxgi_grabber(mon, idx):
    """(grab, close) на DXGI Desktop Duplication (dxcam) или None, если dxcam нет или кадр не совпал с монитором."""
    try:
        import dxcam
        cam = _DXCAMS.get(idx) or _DXCAMS.setdefault(idx, dxcam.create(output_idx=idx, output_color="BGR"))
        first = None
        for _ in range(50):                         
            if (first := cam.grab()) is not None:
                break
            time.sleep(0.02)
        if first is None or first.shape[:2] != (mon["height"], mon["width"]):
            return None
    except Exception:
        return None
    last = [first]

    def grab():
        frame = cam.grab()                         
        if frame is None:
            time.sleep(0.015)
            return last[0]
        last[0] = frame
        return frame
    return grab, (lambda: None)


def screen_factory(monitor):
    """Захват монитора: DXGI (быстрее, надёжнее в играх), при любой проблеме — mss."""
    def make():
        import mss
        sct = (getattr(mss, "MSS", None) or mss.mss)()
        mon = sct.monitors[monitor]
        dxgi = _dxgi_grabber(mon, monitor - 1) if sys.platform == "win32" else None
        print("Захват:", "DXGI" if dxgi else "mss")
        if dxgi:
            return dxgi[0], sct.close
        return (lambda: cv2.cvtColor(np.asarray(sct.grab(mon)), cv2.COLOR_BGRA2BGR)), sct.close
    return make



def put_text(img, lines, color):
    for i, t in enumerate(lines):
        pos = (10, 22 + 22 * i)
        cv2.putText(img, t, pos, FONT, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, t, pos, FONT, 0.55, color, 1, cv2.LINE_AA)


def overlay(cam, dec):
    img, th = cam.copy(), max(1, cam.shape[1] // 500)
    for i, p in dec.dets:
        q = p.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [q], True, (0, 255, 255), th)
        cv2.putText(img, str(i), tuple(int(v) for v in q[0, 0]), FONT, 0.5 * th + 0.3, (0, 0, 255), th)
    if dec.pts is not None:
        cv2.polylines(img, [dec.pts.astype(np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), th)
    return img


def set_capture_hidden(win, hide):
    """Windows 10 2004+: окно видно человеку, но не попадает в захват экрана (mss, запись, демонстрация экрана)."""
    if sys.platform != "win32":
        return False
    try:
        import ctypes
        u = ctypes.windll.user32
        hwnd = win if isinstance(win, int) else u.FindWindowW(None, win)
        if not hwnd:
            return False
        u.SetWindowDisplayAffinity.argtypes = [ctypes.c_void_p, ctypes.c_uint]
        return bool(u.SetWindowDisplayAffinity(hwnd, 0x11 if hide else 0))   # 0x11 = WDA_EXCLUDEFROMCAPTURE
    except Exception:
        return False


def run_decoder(source, cfg, mode, title):
    m = MODES[mode]
    dec = Decoder(cfg["key"], cfg["tile"], m)
    win = f"Mosaic AR - {mode} [{os.getpid()}]"    
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    print("q — меню, h — подписи, d — диагностика, s — сохранить, m — зеркало, f — во весь экран, x — скрыть окно от захвата")
    mirror = full = debug = False
    hud_on = True
    hide, applied, tries = mode == "screen" and sys.platform == "win32", False, 0  
    n, frames, t_fps, fps, ms, last_log = 0, 0, time.time(), 0.0, 0.0, 0.0
    try:
        while (cam := source.read()) is not None:
            if mirror:
                cam = cv2.flip(cam, 1)
            t0 = time.time()
            out = dec.process(cam, n % m["detect_every"] == 0, n % 20 == 0)
            ms = 0.9 * ms + 0.1 * (time.time() - t0) * 1000
            n, frames = n + 1, frames + 1
            if time.time() - t_fps >= 1:
                fps, frames, t_fps = frames / (time.time() - t_fps), 0, time.time()

            err = f"{dec.err:.2f}px" if dec.err is not None else "-"
            sd, sr, verdict = dec.seam
            lines = [f"{dec.status}  markers {dec.n_markers}/4  tile {dec.tile}  reproj {err}  {ms:.0f} ms  {fps:.0f} fps"]
            color = {"tracking": (0, 255, 0), "assumed": (0, 255, 0), "hold": (0, 200, 255)}.get(dec.status, (0, 0, 255))
            if out is None:
                scale = min(1.0, 1280 / cam.shape[1])
                view = cv2.resize(cam, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else cam.copy()
                lines.append("ищу метки: покажите экран целиком, меньше бликов; если картинка зеркальная — m")
            else:
                view = out
                if verdict == "bad":
                    lines.append("кадр собран, но швы видны: другой ключ или слишком мутное изображение")
                    color = (0, 0, 255)
            if hud_on:
                put_text(view, lines, color)
            cv2.imshow(win, view)
            if hide and not applied and tries < 30:
                applied, tries = set_capture_hidden(win, True), tries + 1
                if applied:
                    print("Окно скрыто от захвата (x — выключить).")
                elif tries == 30:
                    print("Скрыть окно от захвата не удалось, используйте наложение.")
            if debug:
                parts = [overlay(cam, dec)] + ([dec.raw] if out is not None else [])
                cv2.imshow("Diagnostics", np.hstack([cv2.resize(x, (int(x.shape[1] * 360 / x.shape[0]), 360)) for x in parts]))
            if time.time() - last_log > 2:
                last_log = time.time()
                print(f"[{dec.status:8}] markers={dec.n_markers}/4 tile={dec.tile} reproj={err} "
                      f"seams={sd and round(sd, 2)}/{sr and round(sr, 2)} {verdict} {ms:.0f}мс {fps:.0f}fps")

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
                break
            if k == ord("d"):
                debug = not debug
                if not debug:
                    cv2.destroyWindow("Diagnostics")
            elif k == ord("x"):
                if sys.platform != "win32":
                    print("Только Windows.")
                else:
                    hide = not hide
                    if hide:
                        applied, tries = False, 0
                    else:
                        set_capture_hidden(win, False)
                        applied = False
                        print("Окно видно для захвата.")
            elif k == ord("h"):
                hud_on = not hud_on
            elif k == ord("m"):
                mirror = not mirror
            elif k == ord("f"):
                full = not full
                cv2.setWindowProperty(win, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN if full else cv2.WINDOW_NORMAL)
            elif k == ord("s"):
                d, stamp = Path("mosaic_debug"), time.strftime("%H%M%S")
                d.mkdir(exist_ok=True)
                cv2.imwrite(str(d / f"{stamp}_cam.png"), cam)
                cv2.imwrite(str(d / f"{stamp}_overlay.png"), overlay(cam, dec))
                if out is not None:
                    cv2.imwrite(str(d / f"{stamp}_rectified.png"), dec.raw)
                    cv2.imwrite(str(d / f"{stamp}_decoded.png"), out)
                print(f"Сохранено в {d}/{stamp}_*.png")
        else:
            print("Видео закончилось.")
    finally:
        dec.close()
        source.close()
        cv2.destroyAllWindows()


@lru_cache(maxsize=1)
def _win32():
    """Win32 с точными типами (HWND не обрезается), ошибки — через ctypes.get_last_error()."""
    import ctypes
    from ctypes import wintypes as wt
    from types import SimpleNamespace as NS
    u, g = (ctypes.WinDLL(n, use_last_error=True) for n in ("user32", "gdi32"))
    V, I, U, P = ctypes.c_void_p, ctypes.c_int, wt.UINT, ctypes.POINTER

    def sig(f, res, *args):
        f.restype, f.argtypes = res, list(args)
    sig(u.CreateWindowExW, V, wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD, I, I, I, I, V, V, V, V)
    sig(u.SetWindowPos, wt.BOOL, V, V, I, I, I, I, U)
    sig(u.ShowWindow, wt.BOOL, V, I)
    sig(u.DestroyWindow, wt.BOOL, V)
    sig(u.GetDC, V, V)
    sig(u.ReleaseDC, I, V, V)
    sig(u.GetAsyncKeyState, ctypes.c_short, I)
    sig(u.PeekMessageW, wt.BOOL, P(wt.MSG), V, U, U, U)
    sig(u.TranslateMessage, wt.BOOL, P(wt.MSG))
    sig(u.DispatchMessageW, V, P(wt.MSG))
    sig(u.UpdateLayeredWindow, wt.BOOL, V, V, V, V, V, V, wt.DWORD, V, wt.DWORD)
    sig(u.SetWindowDisplayAffinity, wt.BOOL, V, wt.DWORD)
    sig(u.GetWindowLongW, ctypes.c_long, V, I)
    sig(u.SetWindowLongW, ctypes.c_long, V, I, ctypes.c_long)
    sig(g.CreateCompatibleDC, V, V)
    sig(g.CreateDIBSection, V, V, V, U, P(V), V, wt.DWORD)
    sig(g.SelectObject, V, V, V)
    sig(g.DeleteObject, wt.BOOL, V)
    sig(g.DeleteDC, wt.BOOL, V)

    class BMI(ctypes.Structure):
        _fields_ = [("sz", wt.DWORD), ("w", wt.LONG), ("h", wt.LONG), ("pl", wt.WORD), ("bpp", wt.WORD), ("comp", wt.DWORD),
                    ("img", wt.DWORD), ("xp", wt.LONG), ("yp", wt.LONG), ("cu", wt.DWORD), ("ci", wt.DWORD)]

    class BF(ctypes.Structure):
        _fields_ = [("op", ctypes.c_ubyte), ("fl", ctypes.c_ubyte), ("a", ctypes.c_ubyte), ("fmt", ctypes.c_ubyte)]
    return NS(u=u, g=g, BMI=BMI, BF=BF, ct=ctypes, wt=wt, V=V)


class Dib:
    """BGRA-буфер, общий с GDI."""
    def __init__(self):
        self.w = _win32()
        self.dc0 = self.w.u.GetDC(None)
        self.dc = self.w.g.CreateCompatibleDC(self.dc0)
        self.bmp, self.bits, self.size = None, self.w.V(), None

    def ensure(self, w, h):
        if self.size == (w, h):
            return
        ct, g = self.w.ct, self.w.g
        bmi = self.w.BMI(ct.sizeof(self.w.BMI), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)
        new = g.CreateDIBSection(self.dc0, ct.byref(bmi), 0, ct.byref(self.bits), None, 0)
        if not new:
            raise RuntimeError("Не удалось создать буфер изображения (CreateDIBSection)")
        g.SelectObject(self.dc, new)
        if self.bmp:
            g.DeleteObject(self.bmp)
        self.bmp, self.size = new, (w, h)

    def array(self):
        ct = self.w.ct
        w, h = self.size
        return np.frombuffer((ct.c_ubyte * (w * h * 4)).from_address(self.bits.value), np.uint8).reshape(h, w, 4)

    def close(self):
        if self.bmp:
            self.w.g.DeleteObject(self.bmp)
        self.w.g.DeleteDC(self.dc)
        self.w.u.ReleaseDC(None, self.dc0)
        self.bmp = None


def _make_overlay_window(w32):
    """Прозрачное окно без рамки и фокуса, пропускает клики. (hwnd, скрыто_от_захвата, ошибки)."""
    u, ct = w32.u, w32.ct
    base = 0x08000000 | 0x80 | 0x20 | 0x8              # NOACTIVATE | TOOLWINDOW | TRANSPARENT | TOPMOST
    errs = []
    for layered_first in (True, False):                
        hwnd = u.CreateWindowExW(base | (0x80000 if layered_first else 0), "Static", "Mosaic AR overlay", 0x80000000, 0, 0, 1, 1, None, None, None, None)
        if not hwnd:
            errs.append(f"CreateWindowEx: код {ct.get_last_error()}")
            continue
        ok = u.SetWindowDisplayAffinity(hwnd, 0x11)     # WDA_EXCLUDEFROMCAPTURE
        if not ok:
            errs.append(f"SetWindowDisplayAffinity ({'layered' if layered_first else 'plain'}): код {ct.get_last_error()}")
        if not ok and layered_first:
            u.DestroyWindow(hwnd)
            continue
        if not layered_first:
            u.SetWindowLongW(hwnd, -20, u.GetWindowLongW(hwnd, -20) | 0x80000)
        return hwnd, bool(ok), "; ".join(errs)
    return None, False, "; ".join(errs)


def run_overlay(cfg, idx, mon):
    """Только Windows: расшифровка поверх видео с учётом перспективы. Окно прозрачное, пропускает клики, скрыто от захвата."""
    w32 = _win32()
    u, ct, wt = w32.u, w32.ct, w32.wt
    hwnd, hidden, info = _make_overlay_window(w32)
    if not hidden:
        print("Скрыть окно от захвата не удалось:", info)
        if hwnd:
            u.DestroyWindow(hwnd)
        return
    source = LiveSource(screen_factory(idx))
    dec = Decoder(cfg["key"], cfg["tile"], MODES["screen"])
    dib = Dib()
    bf, msg, top = w32.BF(0, 0, 255, 1), wt.MSG(), w32.V(-1)
    shown, n, t_top, t_log = False, 0, 0.0, 0.0
    print("Наложение включено, F8 — выход.")
    try:
        while not (u.GetAsyncKeyState(0x77) & 0x8000):
            while u.PeekMessageW(ct.byref(msg), None, 0, 0, 1):
                u.TranslateMessage(ct.byref(msg))
                u.DispatchMessageW(ct.byref(msg))
            cam = source.read()
            out = dec.process(cam, n % 6 == 0)
            n += 1
            p, drawn = dec.pts, False
            if out is not None and p is not None:
                ch, cw = cam.shape[:2]
                x0, y0 = max(0, int(np.floor(p[:, 0].min()))), max(0, int(np.floor(p[:, 1].min())))
                x1, y1 = min(cw, int(np.ceil(p[:, 0].max()))), min(ch, int(np.ceil(p[:, 1].max())))
                w, h = x1 - x0, y1 - y0
                if 48 <= w <= 8192 and 48 <= h <= 8192:
                    dib.ensure(w, h)
                    Hd, Wd = out.shape[:2]
                    dst = (p - np.float32([x0, y0])).astype(np.float32)
                    M = cv2.getPerspectiveTransform(np.float32([[-.5, -.5], [Wd - .5, -.5], [Wd - .5, Hd - .5], [-.5, Hd - .5]]), dst)
                    mask = np.zeros((h, w), np.uint8)
                    cv2.fillConvexPoly(mask, np.round(dst).astype(np.int32), 255)
                    img = cv2.bitwise_and(cv2.warpPerspective(out, M, (w, h), flags=cv2.INTER_LINEAR), cv2.merge([mask, mask, mask]))
                    buf = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
                    buf[..., 3] = mask                           
                    dib.array()[:] = buf
                    pt, sz, zero = wt.POINT(x0 + mon["left"], y0 + mon["top"]), wt.SIZE(w, h), wt.POINT(0, 0)
                    u.UpdateLayeredWindow(hwnd, dib.dc0, ct.byref(pt), ct.byref(sz), dib.dc, ct.byref(zero), 0, ct.byref(bf), 2)
                    if not shown or time.time() - t_top > 1.0:  
                        u.SetWindowPos(hwnd, top, 0, 0, 0, 0, 0x1 | 0x2 | 0x10 | 0x40)
                        t_top = time.time()
                    shown, drawn = True, True
            if not drawn:
                if shown:
                    u.ShowWindow(hwnd, 0)
                    shown = False
                elif time.time() - t_log > 3.0:
                    t_log = time.time()
                    print(f"[ищу метки] {dec.n_markers}/4")
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print("Ошибка:", e)
    finally:
        dec.close()
        source.close()
        u.DestroyWindow(hwnd)
        dib.close()



def load_cfg():
    cfg = {"tile": 24, "key": "mosaic"}
    try:
        cfg.update(json.loads(CFG_FILE.read_text("utf-8")))
    except Exception:
        pass
    if cfg["tile"] not in TILES:
        cfg["tile"] = 24
    return cfg


def save_cfg(cfg):
    try:
        CFG_FILE.parent.mkdir(parents=True, exist_ok=True)
        CFG_FILE.write_text(json.dumps(cfg, ensure_ascii=False), "utf-8")
    except Exception:
        pass


def choose(title, items, back="Назад"):
    print(f"\n=== {title} ===")
    for i, t in enumerate(items, 1):
        print(f"  {i}. {t}")
    print(f"  0. {back}")
    while True:
        s = input("> ").strip()
        if s.isdigit() and 0 <= int(s) <= len(items):
            return int(s)
        print("Введите номер из списка.")


def ask_path(text):
    s = input(f"{text}: ").strip().strip("\"'")
    return Path(s) if s else None


def menu_camera(cfg):
    c = choose("Камера", ["Вебкамера 0", "Вебкамера 1", "Телефон/IP-поток по URL"])
    if c:
        spec = {1: "0", 2: "1"}.get(c) or input("URL потока (например http://192.168.1.50:8080/video): ").strip()
        run_decoder(LiveSource(camera_factory(spec)), cfg, "camera", "камера")


def menu_screen(cfg):
    try:
        import mss
    except ImportError:
        print("Для режима экрана нужен модуль mss:  pip install mss")
        return
    with (getattr(mss, "MSS", None) or mss.mss)() as sct:
        mons = sct.monitors[1:]
    c = choose("Какой монитор захватывать", [f"Монитор {i + 1}: {m['width']}x{m['height']}" for i, m in enumerate(mons)])
    if c:
        o = choose("Как показывать", ["Окном", "Наложением поверх видео"]) if sys.platform == "win32" else 1
        if o == 2:
            run_overlay(cfg, c, mons[c - 1])
        elif o == 1:
            run_decoder(LiveSource(screen_factory(c)), cfg, "screen", "экран")


def menu_file(cfg):
    p = ask_path("Путь к зашифрованному mp4")
    if p and p.is_file():
        run_decoder(FileSource(str(p)), cfg, "file", p.name)
    else:
        print("Файл не найден.")


def decode_items(cfg):
    """Пункты меню расшифровки, общие для обоих приложений."""
    return [("Расшифровать mp4-файл", lambda: menu_file(cfg)),
            ("Расшифровать через камеру", lambda: menu_camera(cfg)),
            ("Расшифровать экран (демонстрация экрана)", lambda: menu_screen(cfg))]


def run_menu(title, items):
    """Главное меню: items — список (подпись, действие), 0 — выход."""
    while True:
        c = choose(title, [name for name, _ in items], back="Выход")
        if c == 0:
            return
        try:
            items[c - 1][1]()
        except KeyboardInterrupt:
            print()
        except Exception as e:
            print(f"Ошибка: {e}")
