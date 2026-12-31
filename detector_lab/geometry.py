"""Letterbox geometry and a NumPy reference for contiguous RGB8 or BGR8 input."""

import math
import struct
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Geometry:
    ih: int
    iw: int
    oh: int
    ow: int
    rh: int
    rw: int
    top: int
    left: int
    bgr: bool
    pad: float = 114.0
    scale: float = 1.0 / 255.0

    @classmethod
    def make(cls, height, width, out_height, out_width, bgr=True):
        dims = (height, width, out_height, out_width)
        if any(type(n) is not int or n < 1 or n > 16384 for n in dims):
            raise ValueError("Dimensions must be integers in [1, 16384]")
        if height * width * 3 > 2**31 - 1 or out_height * out_width * 3 > 2**31 - 1:
            raise ValueError("Image exceeds the signed 32 bit indexing limit")
        ratio = min(out_width / width, out_height / height)
        rw = min(out_width, max(1, math.floor(width * ratio + 0.5)))
        rh = min(out_height, max(1, math.floor(height * ratio + 0.5)))
        return cls(
            height,
            width,
            out_height,
            out_width,
            rh,
            rw,
            (out_height - rh) // 2,
            (out_width - rw) // 2,
            bgr,
        )

    def packed(self):
        sy, sx = self.ih // self.rh, self.iw // self.rw
        if not (self.aligned or self.even):
            sx = sy = 0
        return struct.pack(
            "<9i2f2i",
            self.ih,
            self.iw,
            self.oh,
            self.ow,
            self.rh,
            self.rw,
            self.top,
            self.left,
            int(self.bgr),
            self.pad,
            self.scale,
            sx,
            sy,
        )

    @property
    def aligned(self):
        return (
            self.ih % self.rh == 0
            and self.iw % self.rw == 0
            and (self.ih // self.rh) % 2 == 1
            and (self.iw // self.rw) % 2 == 1
        )

    @property
    def even(self):
        return (
            self.ih % self.rh == 0
            and self.iw % self.rw == 0
            and (self.ih // self.rh) % 2 == 0
            and (self.iw // self.rw) % 2 == 0
        )

    def supports(self, variant):
        return (
            self.aligned
            if variant.startswith("aligned")
            else self.even
            if variant.startswith("even")
            else True
        )


AXIS = np.dtype([("base", "<i4"), ("weight", "<f4")])


def axis(input_size, resized_size):
    positions = np.maximum(
        (np.arange(resized_size, dtype=np.float64) + 0.5) * input_size / resized_size
        - 0.5,
        0,
    )
    result = np.empty(resized_size, dtype=AXIS)
    result["base"] = positions.astype(np.int32)
    result["weight"] = positions - result["base"]
    return result


def reference(frame, geometry, dtype="float16"):
    g = geometry
    if frame.dtype != np.uint8 or frame.shape != (g.ih, g.iw, 3):
        raise ValueError("Expected uint8 HWC input matching geometry")
    if dtype not in ("float16", "float32"):
        raise ValueError("Expected float16 or float32")
    xs, ys = axis(g.iw, g.rw), axis(g.ih, g.rh)
    x, y = xs["base"], ys["base"]
    x1, y1 = np.minimum(x + 1, g.iw - 1), np.minimum(y + 1, g.ih - 1)
    wx, wy = xs["weight"][None, :, None], ys["weight"][:, None, None]
    src = frame[..., ::-1] if g.bgr else frame
    a = src[y[:, None], x[None, :]].astype(np.float32)
    b = src[y[:, None], x1[None, :]].astype(np.float32)
    c = src[y1[:, None], x[None, :]].astype(np.float32)
    d = src[y1[:, None], x1[None, :]].astype(np.float32)
    upper, lower = a * (1 - wx) + b * wx, c * (1 - wx) + d * wx
    resized = (upper * (1 - wy) + lower * wy) * np.float32(g.scale)
    canvas = np.full(
        (g.oh, g.ow, 3), np.float32(g.pad) * np.float32(g.scale), np.float32
    )
    canvas[g.top : g.top + g.rh, g.left : g.left + g.rw] = resized
    return np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=dtype)
