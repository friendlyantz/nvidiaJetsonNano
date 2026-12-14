"""The search model on the Jetson's GPU: suggests kite spots anywhere on the
water, for the live detector's crop model to judge (finder.LiveDetector's
search=). The rules only offer dots that stand out or are new; this finds
the rest, such as white kites against the far shore.

The net (trained on the laptop) gives one kite score per 54x54 window,
windows 8 px apart, over the water band webcam/app.py records. Its input is
the band minus its 63 px local mean, /64, and that minus the same about a
minute earlier (what moved). It runs as a TensorRT FP16 engine built on the
Jetson with trtexec from the laptop's ONNX: ~50 ms per check for the whole
band. CUDA memory goes through ctypes, since pycuda isn't installed.

Without TensorRT or the engine file (the laptop, or before the engine is
copied over), Search() raises, and the detector runs on the rules alone."""
import collections
import ctypes
import os

import cv2
import numpy as np

ENGINE_PATH = os.environ.get("KITECAM_SEARCH_ENGINE", "/srv/kitecam/models/search.trt")
HALF, STEP, BG_K = 27, 8, 63   # window centre offset, window spacing, local-mean box
BAR = 0.5         # kite score a spot needs
TOP = 10          # spots per check, best first
APART_PX = 16     # spots closer than this are one spot
BEFORE_S = 60     # "a minute earlier"
HISTORY_EVERY_S = 3   # keep a picture for "a minute earlier" this often (~4 MB each)
EVERY_S = 0.5     # search at most this often; checks in between get no spots


def prep(img):
    """HxWx3 uint8 -> float32: minus the local box mean, /64."""
    f = img.astype(np.float32)
    return (f - cv2.blur(f, (BG_K, BG_K))) / 64.0


def prep_into(img, out):
    """prep() into out (3xHxW float32, the net's channel order), faster on
    the Jetson: the mean is taken in uint8 (at most 0.008 off) and no
    full-size temporaries are made. 54 ms -> ~25 ms there."""
    for c, plane in enumerate(cv2.split(img)):
        np.subtract(plane, cv2.blur(plane, (BG_K, BG_K)), out=out[c], dtype=np.float32)
    out *= 1.0 / 64


class Engine:
    """A TensorRT engine with one input and one output, float32."""

    def __init__(self, path):
        import tensorrt as trt
        self.cuda = ctypes.CDLL("libcudart.so")
        with open(path, "rb") as f:
            self.engine = trt.Runtime(trt.Logger(trt.Logger.WARNING)).deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError("can't load the search engine %s" % path)
        self.context = self.engine.create_execution_context()
        self.in_shape = tuple(self.engine.get_binding_shape(0))
        self.out = np.empty(tuple(self.engine.get_binding_shape(1)), np.float32)
        self.d_in, self.d_out = ctypes.c_void_p(), ctypes.c_void_p()
        for ptr, n in ((self.d_in, int(np.prod(self.in_shape)) * 4), (self.d_out, self.out.nbytes)):
            if self.cuda.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(n)) != 0:
                raise RuntimeError("cudaMalloc failed")

    def __call__(self, x):
        x = np.ascontiguousarray(x, np.float32)
        self.cuda.cudaMemcpy(self.d_in, x.ctypes.data_as(ctypes.c_void_p), ctypes.c_size_t(x.nbytes), 1)
        self.context.execute_v2([self.d_in.value, self.d_out.value])
        self.cuda.cudaMemcpy(self.out.ctypes.data_as(ctypes.c_void_p), self.d_out, ctypes.c_size_t(self.out.nbytes), 2)
        return self.out


class Search:
    """Kite spots in full-sensor frames: [(cx, cy, score)], best first.
    origin: the band's top-left corner in the frame (finder.band); its size
    comes from the engine. scale: how many frame pixels make one of the
    net's. The net learned the wide lens; the narrower lens since 13 Dec
    2026 shows everything finder.VIEW_SCALE times bigger, so its band is
    shrunk by that much first (3264x868 -> 1395x371, inside the engine's
    1872x528; the rest is the band's edge repeated, outside the water)."""

    def __init__(self, origin, engine_path=ENGINE_PATH, bar=BAR, top=TOP, before_s=BEFORE_S, every_s=EVERY_S,
                 scale=1.0, engine=None):
        self.engine = engine or Engine(engine_path)
        _, _, self.h, self.w = self.engine.in_shape
        self.x0, self.y0 = origin
        self.scale = scale
        self.fit = None   # (net width, net height, x scale, y scale) of the shrunk band, from the first frame
        self.bar, self.top, self.before_s, self.every_s = bar, top, before_s, every_s
        self.past = collections.deque()   # (time, prepped band, 3xHxW float16), every HISTORY_EVERY_S
        self.before_t, self.before = None, None   # the one in use, as float32
        self.x = np.empty(self.engine.in_shape, np.float32)   # the net's input, filled in place
        self.ran = -1e9
        self.water, self.grid = None, None
        self.last = None   # (time, spots) of the latest search that ran

    def _grid(self, water):
        """Window centres inside the water, as full-frame x and y."""
        if water is not self.water:
            inside = np.zeros((water.y1, water.x1), bool)
            inside[water.y0:water.y1, water.x0:water.x1] = water.inside
            gh, gw = self.engine.out.shape[-2:]
            _, _, sx, sy = self.fit
            gy, gx = np.mgrid[HALF:HALF + STEP * gh:STEP, HALF:HALF + STEP * gw:STEP].astype(np.float32)
            gy = np.round(self.y0 + gy * sy).astype(int)
            gx = np.round(self.x0 + gx * sx).astype(int)
            ok = (gy < inside.shape[0]) & (gx < inside.shape[1])
            keep = np.zeros(gy.shape, bool)
            keep[ok] = inside[gy[ok], gx[ok]]
            self.water, self.grid = water, (keep, gx, gy)
        return self.grid

    def _band(self, frame):
        """The net's picture: the band, shrunk by scale and edge-padded to
        the engine's size, or None if the frame doesn't fit."""
        band = frame[self.y0:self.y0 + int(round(self.h * self.scale)),
                     self.x0:self.x0 + int(round(self.w * self.scale))]
        if self.scale == 1.0:
            if self.fit is None:
                self.fit = (self.w, self.h, 1.0, 1.0)
            return band if band.shape[:2] == (self.h, self.w) else None
        bh, bw = band.shape[:2]
        if self.fit is None:
            sw, sh = min(self.w, int(round(bw / self.scale))), min(self.h, int(round(bh / self.scale)))
            self.fit = (sw, sh, bw / float(sw), bh / float(sh))
        sw, sh = self.fit[:2]
        small = cv2.resize(band, (sw, sh), interpolation=cv2.INTER_AREA)
        return cv2.copyMakeBorder(small, 0, self.h - sh, 0, self.w - sw, cv2.BORDER_REPLICATE)

    def spots(self, frame, now, water):
        if now - self.ran < self.every_s - 0.05:
            return []
        band = self._band(frame)
        if band is None:
            return []
        self.ran = now
        p = self.x[0, :3]
        prep_into(band, p)
        if not self.past or now - self.past[-1][0] >= HISTORY_EVERY_S:
            self.past.append((now, p.astype(np.float16)))
        while len(self.past) >= 2 and self.past[1][0] <= now - self.before_s:
            self.past.popleft()
        if self.past[0][0] > now - self.before_s:
            return []
        if self.past[0][0] != self.before_t:
            self.before_t, self.before = self.past[0][0], self.past[0][1].astype(np.float32)
        np.subtract(p, self.before, out=self.x[0, 3:])
        logits = self.engine(self.x)[0, 0]
        keep, gx, gy = self._grid(water)
        score = 1.0 / (1.0 + np.exp(-np.clip(logits, -30, 30)))
        score[~keep] = 0
        out = []
        for k in np.argsort(-score, axis=None):
            i, j = divmod(int(k), score.shape[1])
            if score[i, j] < self.bar or len(out) >= self.top:
                break
            cx, cy = int(gx[i, j]), int(gy[i, j])
            if all(abs(cx - a) > APART_PX * self.scale or abs(cy - b) > APART_PX * self.scale for a, b, _ in out):
                out.append((cx, cy, float(score[i, j])))
        self.last = (now, out)
        return out
