#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G5 局部裁切重绘回贴：plan_crop / prepare_crop / paste_back。

约束：纯 numpy + Pillow，不依赖 scipy / skimage / cv2，不 import server.py。
约定：base_size = (W, H)，box = (x0, y0, x1, y1)，mask 为 2D uint8（0/96/255）。

scale 的语义：把「选区长边」放大到 target_side 的倍数。裁剪框带上下文，
因此裁剪图放大后的长边会略大于 target_side；回贴时按同一个 scale 缩回
原框尺寸。prepare_crop 与 plan_crop 用同一规则从 mask 选区长边推导 scale，
paste_back 再按 out 实际尺寸缩回，保证 round-trip 精准。
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

import mask_ops  # G2：merge_hard，只读使用

_LANCZOS = getattr(getattr(Image, "Resampling", Image), "LANCZOS", 3)
_NEAREST = getattr(getattr(Image, "Resampling", Image), "NEAREST", 0)


# ---------------------------------------------------------------- 内部工具
def _mask_u8(mask) -> np.ndarray:
    """PIL / ndarray → 2D uint8 数组。"""
    if isinstance(mask, Image.Image):
        a = np.asarray(mask.convert("L"))
    else:
        a = np.asarray(mask)
    if a.ndim == 3:
        a = a.max(axis=-1)
    return np.ascontiguousarray(a.astype(np.uint8, copy=False))


def _bbox(m: np.ndarray) -> tuple[int, int, int, int] | None:
    """非零像素外接框 (x0,y0,x1,y1)，右/下开区间。"""
    ys, xs = np.nonzero(m > 0)
    if len(xs) == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def _clamp_box(box, size) -> tuple[int, int, int, int]:
    w, h = int(size[0]), int(size[1])
    x0, y0, x1, y1 = (int(v) for v in box)
    x0, x1 = max(0, min(x0, w)), max(0, min(x1, w))
    y0, y1 = max(0, min(y0, h)), max(0, min(y1, h))
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return (x0, y0, x1, y1)


# ---------------------------------------------------------------- 接口实现
def plan_crop(mask: np.ndarray, base_size: tuple[int, int], margin: float = 0.18,
              target_side: int = 2048, min_side: int = 900,
              min_period: int | None = None, force: bool = False) -> dict | None:
    """是否需要裁切放大重绘；不需要时返回 None，否则给 box / scale。"""
    m = _mask_u8(mask)
    b = _bbox(m)
    if b is None:
        return None
    w, h = int(base_size[0]), int(base_size[1])
    if w <= 0 or h <= 0:
        return None
    bx0, by0, bx1, by1 = _clamp_box(b, (w, h))
    bw, bh = bx1 - bx0, by1 - by0
    if bw <= 0 or bh <= 0:
        return None
    long_side = max(bw, bh)

    if not force and long_side >= int(min_side):
        return None

    eff_margin = max(float(margin), 0.28) if force else float(margin)
    eff_margin = max(0.0, eff_margin)

    # 画幅跟随选区宽高比，不写死 1:1。
    cw, ch = bw * (1.0 + 2.0 * eff_margin), bh * (1.0 + 2.0 * eff_margin)
    if min_period is not None:
        need = int(float(min_period) * 1.25)
        cur = max(cw, ch)
        if need > cur > 0:
            k = need / cur
            cw, ch = cw * k, ch * k
    cw = max(1, min(int(math.ceil(cw)), w))
    ch = max(1, min(int(math.ceil(ch)), h))

    cx, cy = (bx0 + bx1) / 2.0, (by0 + by1) / 2.0
    x0 = max(0, min(int(round(cx - cw / 2.0)), w - cw))
    y0 = max(0, min(int(round(cy - ch / 2.0)), h - ch))
    box = (x0, y0, x0 + cw, y0 + ch)

    scale = float(target_side) / float(long_side)
    return {
        "box": box,
        "scale": scale,
        "mask_box": (bx0, by0, bx1, by1),
        "crop_size": (cw, ch),
        "margin": eff_margin,
        "force": bool(force),
    }


def prepare_crop(base: Image.Image, mask: Image.Image,
                 box: tuple[int, int, int, int],
                 target_side: int = 2048) -> tuple[Image.Image, Image.Image]:
    """按 box 裁出带上下文的 base / mask，并放大到 2K 量级。"""
    x0, y0, x1, y1 = _clamp_box(box, base.size)
    bw, bh = x1 - x0, y1 - y0
    base_crop = base.crop((x0, y0, x1, y1))

    if isinstance(mask, Image.Image):
        mask_crop = (mask if mask.mode == "L" else mask.convert("L")).crop((x0, y0, x1, y1))
    else:
        arr = _mask_u8(mask)
        mask_crop = Image.fromarray(arr[y0:y1, x0:x1], mode="L")

    bb = _bbox(np.asarray(mask_crop))
    mlong = max(bb[2] - bb[0], bb[3] - bb[1]) if bb else max(bw, bh)
    zoom = float(target_side) / max(1, mlong)
    nw = max(1, int(round(bw * zoom)))
    nh = max(1, int(round(bh * zoom)))

    # base 平滑放大；mask 必须最近邻，否则 {0,96,255} 会被插值污染。
    return (base_crop.resize((nw, nh), _LANCZOS),
            mask_crop.resize((nw, nh), _NEAREST))


def paste_back(out: Image.Image, base: Image.Image, mask_full: np.ndarray,
               box: tuple[int, int, int, int], scale: float,
               edge_aware: bool = True) -> Image.Image:
    """把重绘结果缩回原框，用 G2 merge_hard 精准回贴；mask 外逐像素等于 base。"""
    x0, y0, x1, y1 = _clamp_box(box, base.size)
    bw, bh = x1 - x0, y1 - y0
    w, h = base.size

    # scale 是 plan_crop 给出的名义放大倍数（out 长边 ≈ box 长边 × scale）。
    # 以 out 实际尺寸为准缩回，避免调用方二次 resize 后错位。
    if out.width <= 0 or out.height <= 0 or bw <= 0 or bh <= 0:
        nw = max(1, int(round(bw * float(scale))))
        nh = max(1, int(round(bh * float(scale))))
        out_crop = out.resize((nw, nh), _LANCZOS).resize((bw, bh), _LANCZOS)
    else:
        out_crop = out if out.size == (bw, bh) else out.resize((bw, bh), _LANCZOS)

    out_full = base.copy()
    out_full.paste(out_crop.convert(base.mode), (x0, y0))

    m = _mask_u8(mask_full)
    if m.shape != (h, w):
        fit = np.zeros((h, w), dtype=np.uint8)
        hh, ww = min(h, m.shape[0]), min(w, m.shape[1])
        fit[:hh, :ww] = m[:hh, :ww]
        m = fit
    mask_full_crop = np.zeros((h, w), dtype=np.uint8)
    mask_full_crop[y0:y1, x0:x1] = m[y0:y1, x0:x1]

    return mask_ops.merge_hard(out_full, base, mask_full_crop,
                               feather=3, base_edge_guide=bool(edge_aware))
