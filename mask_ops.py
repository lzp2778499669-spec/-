#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G2 掩膜工具：双层掩膜 / 保护区挖洞 / 多选区切缝 / 边缘自适应羽化 / 手绘局部吸附。

约束：纯 numpy + Pillow，不依赖 scipy / skimage / cv2，也不依赖 server.py。
所有返回给调用方的掩膜一律是 uint8（0/96/255 或 0/255），alpha 一律是
float32，取值 0..1。
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

_U8 = np.uint8


# ---------------------------------------------------------------- 基础工具
def _as_u8(mask) -> np.ndarray:
    """PIL / ndarray / 0..1 浮点掩膜 → uint8 2D 数组。"""
    if isinstance(mask, Image.Image):
        return np.asarray(mask.convert("L"), dtype=_U8)
    arr = np.asarray(mask)
    if arr.dtype.kind == "f" and arr.size and float(arr.max()) <= 1.5:
        arr = arr * 255.0
    if arr.ndim == 3:
        arr = arr.max(axis=-1)
    return np.ascontiguousarray(arr.astype(_U8, copy=False))


def _fit_shape(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """尺寸不一致时裁剪/补零到 (H, W)，避免形状不一致直接报错。"""
    h, w = shape
    if arr.shape[:2] == (h, w):
        return arr
    tail = arr.shape[2:]
    out = np.zeros((h, w) + tail, dtype=arr.dtype)
    hh, ww = min(h, arr.shape[0]), min(w, arr.shape[1])
    out[:hh, :ww] = arr[:hh, :ww]
    return out


def _dilate(binary: np.ndarray, r: int) -> np.ndarray:
    """方形结构元素（Chebyshev）膨胀 r 步，边界按 edge 扩展。"""
    r = int(r)
    if r <= 0:
        return binary.copy()
    h, w = binary.shape
    pad = np.pad(binary, ((r, r), (r, r)), mode="edge")
    out = np.zeros_like(binary)
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= pad[r + dy:r + dy + h, r + dx:r + dx + w]
    return out


def _dilate3(binary: np.ndarray) -> np.ndarray:
    """8 邻域膨胀一圈（含自身）。"""
    h, w = binary.shape
    p = np.pad(binary, 1, mode="edge")
    out = p[1:1 + h, 1:1 + w].copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            out |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


def _erode3(binary: np.ndarray) -> np.ndarray:
    """8 邻域腐蚀一圈。"""
    h, w = binary.shape
    p = np.pad(binary, 1, mode="edge")
    out = p[1:1 + h, 1:1 + w].copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            out &= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


def _srgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """纯 numpy 的 sRGB → CIE Lab (D65)，输出 float32 HxWx3。"""
    a = np.asarray(rgb, dtype=np.float32)
    if a.ndim == 2:
        a = a[:, :, None]
    c = np.clip(a[..., :3], 0.0, 255.0) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = lin[..., 0], lin[..., 1], lin[..., 2]
    x = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b
    y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b
    z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0

    def f(t):
        return np.where(t > eps, np.cbrt(t), (kappa * t + 16.0) / 116.0)

    fx, fy, fz = f(x / 0.95047), f(y / 1.0), f(z / 1.08883)
    lab = np.stack((116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz)), axis=-1)
    return lab.astype(np.float32)


def _lab_dist2(lab: np.ndarray, proto: np.ndarray) -> np.ndarray:
    """逐像素到某个 Lab 原型的平方欧氏距离。"""
    d = lab - proto[None, None, :].astype(np.float32)
    return d[..., 0] ** 2 + d[..., 1] ** 2 + d[..., 2] ** 2


def _cheb_distance_to_bg(fg: np.ndarray, max_d: int) -> np.ndarray:
    """到背景的 Chebyshev 距离；边界内第一圈为 1。外围补背景，故全图 mask 也安全。"""
    h, w = fg.shape
    pad = int(max_d) + 2
    pfg = np.pad(fg, pad, mode="constant", constant_values=False)
    ph, pw = pfg.shape
    front = ~pfg
    remaining = pfg.copy()
    dist = np.zeros((ph, pw), dtype=np.int32)
    for step in range(1, max_d + 3):
        new = _dilate3(front) & remaining
        if not new.any():
            break
        dist[new] = step
        remaining &= ~new
        front |= new
    if remaining.any():
        dist[remaining] = max_d + 3
    return dist[pad:pad + h, pad:pad + w]


def _feather_alpha(m: np.ndarray, eff_r_field: np.ndarray) -> np.ndarray:
    """共享羽化核心：alpha = 1 - dist/eff_r + 余弦平滑，最外沿严格 0。"""
    fg = m > 0
    alpha = np.zeros(m.shape, dtype=np.float32)
    if not fg.any():
        return alpha
    eff = np.maximum(np.asarray(eff_r_field, dtype=np.float32), 1e-3)
    if eff.shape != m.shape:
        eff = np.broadcast_to(eff, m.shape).astype(np.float32)
    max_d = int(math.ceil(float(eff.max()))) + 2
    d = _cheb_distance_to_bg(fg, max_d)
    # dist = 到"完全不透明核心"的剩余半径；等价于 (d-1)/eff_r。
    # d=1（最外沿）→ dist=eff_r → alpha=0；d>=eff_r+1 → alpha=1。
    raw = np.clip((d.astype(np.float32) - 1.0) / eff, 0.0, 1.0)
    smooth = 0.5 - 0.5 * np.cos(np.pi * raw)
    alpha = np.where(fg, smooth, 0.0).astype(np.float32)
    alpha[d <= 1] = 0.0  # 最外沿严格 0
    return alpha


# ---------------------------------------------------------------- 接口实现
def ring_width_for(size: tuple[int, int], mode: str = "color") -> int:
    """按图幅推荐环宽：color 0.3%（4..8），fabric 0.15%（2..3）。"""
    w, h = int(size[0]), int(size[1])
    short = min(w, h)
    if mode == "fabric":
        return int(np.clip(round(short * 0.0015), 2, 3))
    return int(np.clip(round(short * 0.003), 4, 8))


def two_tier_mask(mask, ring_px: int | None = None) -> Image.Image:
    """内核 >127 严格 255，外侧膨胀 ring_px 形成 96 环，其余 0。"""
    m = _as_u8(mask)
    if ring_px is None:
        ring_px = ring_width_for((m.shape[1], m.shape[0]), "color")
    kernel = m > 127
    ring = _dilate(kernel, int(ring_px)) & ~kernel
    out = np.where(kernel, 255, np.where(ring, 96, 0)).astype(_U8)
    return Image.fromarray(out, mode="L")


def carve_protected(mask, protect, grow: int = 2) -> Image.Image:
    """保护区膨胀 grow 步后从 mask 减除，保护带严格置 0。"""
    m = _as_u8(mask)
    p = _as_u8(protect)
    if p.shape != m.shape:
        p = _fit_shape(p, m.shape)
    grown = _dilate(p > 0, int(grow))
    out = np.where(grown, 0, m).astype(_U8)
    return Image.fromarray(out, mode="L")


def partition_adjacent_masks(masks: list[np.ndarray], base_rgb: np.ndarray | None = None,
                             expand_px: int = 6) -> list[np.ndarray]:
    """同步逐像素向外扩张；同轮多组触达时按 Lab 距离（或索引）仲裁，输出两两不交。"""
    if not masks:
        return []
    kernels = [(_as_u8(m) > 127) for m in masks]
    h, w = kernels[0].shape
    kernels = [_fit_shape(k, (h, w)) for k in kernels]
    n = len(kernels)

    lab = None
    proto = None
    if base_rgb is not None:
        rgb = np.asarray(base_rgb, dtype=np.float32)
        if rgb.ndim == 2:
            rgb = rgb[:, :, None]
        lab = _srgb_to_lab(_fit_shape(rgb[..., :3], (h, w)))
        proto = []
        for k in kernels:
            vals = lab[k]
            proto.append(np.median(vals, axis=0) if len(vals) else np.array([50., 0., 0.], np.float32))
        proto = np.asarray(proto, dtype=np.float32)

    owner = np.full((h, w), -1, dtype=np.int32)

    def concede(target: np.ndarray, i: int, j: int) -> np.ndarray:
        """target 中原本属于 j 的像素，若 i 的 Lab 距离更近则改判给 i（仅在有 base_rgb 时调用）。"""
        di = _lab_dist2(lab, proto[i])
        dj = _lab_dist2(lab, proto[j])
        return target & (owner == j) & (di < dj)

    # 初始内核：非冲突部分直接保留，冲突部分按同一规则裁决。
    for i, k in enumerate(kernels):
        take = k & (owner < 0)
        for j in range(i):
            if lab is not None:
                take |= concede(k & (owner == j), i, j)
        owner[take] = i

    # 同步扩张：每轮所有组一起长一圈，触达同一像素时仲裁。
    frontiers = [kernels[i] & (owner == i) for i in range(n)]
    for _ in range(max(0, int(expand_px))):
        cand = [_dilate3(frontiers[i]) & (owner < 0) for i in range(n)]
        if not any(c.any() for c in cand):
            break
        for i in range(n):
            take = cand[i].copy()
            for j in range(n):
                if j == i:
                    continue
                if lab is not None:
                    di, dj = _lab_dist2(lab, proto[i]), _lab_dist2(lab, proto[j])
                    lose = cand[j] & (dj < di)  # 距离更近者优先
                    if j < i:
                        lose = lose | (cand[j] & (dj == di))  # 平局给索引小者
                else:
                    lose = cand[j] if j < i else np.zeros_like(take)
                take &= ~lose
            owner[take] = i
            frontiers[i] |= take

    return [np.where(owner == i, 255, 0).astype(_U8) for i in range(n)]


def edge_aware_feather(mask: np.ndarray, base_rgb: np.ndarray, ring_px: int = 6,
                       min_feather: float = 1.5) -> np.ndarray:
    """Sobel 边缘越强，羽化半径越接近 min_feather；返回 0..1 的 alpha 数组。"""
    m = _as_u8(mask)
    if not m.any():
        return np.zeros(m.shape, dtype=np.float32)
    rgb = np.asarray(base_rgb, dtype=np.float32)
    if rgb.ndim == 2:
        rgb = rgb[:, :, None]
    rgb = _fit_shape(rgb[..., :3], m.shape)
    gray = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    p = np.pad(gray.astype(np.float32), 1, mode="edge")
    h, w = gray.shape
    gx = ((p[2:, 2:] + 2.0 * p[1:-1, 2:] + p[:-2, 2:])
          - (p[2:, :-2] + 2.0 * p[1:-1, :-2] + p[:-2, :-2]))
    gy = ((p[2:, 2:] + 2.0 * p[2:, 1:-1] + p[2:, :-2])
          - (p[:-2, 2:] + 2.0 * p[:-2, 1:-1] + p[:-2, :-2]))
    grad = np.sqrt(gx * gx + gy * gy)
    p90 = float(np.percentile(grad, 90)) if grad.size else 0.0
    e = np.clip(grad / max(p90, 1e-6), 0.0, 1.0).astype(np.float32)
    lo, hi = float(min_feather), float(ring_px)
    eff = lo + (hi - lo) * (1.0 - e)
    return _feather_alpha(m, eff)


def _component_max_overlap(binary: np.ndarray, ref: np.ndarray) -> np.ndarray | None:
    """ROI 内纯 numpy BFS 连通域，取与 ref 重叠最大的一个。"""
    h, w = binary.shape
    visited = np.zeros((h, w), dtype=bool)
    best_pts = None
    best_score = -1
    ys, xs = np.nonzero(binary)
    for sy, sx in zip(ys, xs):
        if visited[sy, sx]:
            continue
        visited[sy, sx] = True
        stack = [(int(sy), int(sx))]
        pts = []
        score = 0
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            if ref[y, x]:
                score += 1
            y0, y1 = max(0, y - 1), min(h, y + 2)
            x0, x1 = max(0, x - 1), min(w, x + 2)
            for ny in range(y0, y1):
                for nx in range(x0, x1):
                    if (ny != y or nx != x) and binary[ny, nx] and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
        if score > best_score:
            best_score, best_pts = score, pts
    if not best_pts:
        return None
    out = np.zeros((h, w), dtype=bool)
    py, px = zip(*best_pts)
    out[np.asarray(py), np.asarray(px)] = True
    return out


def local_edge_snap(mask: np.ndarray, base_rgb: np.ndarray, pad_px: int = 20,
                    color_sigma: float = 18.0) -> np.ndarray:
    """手绘区域在 ROI 内按 Lab 原型概率图吸附到真实边缘；护栏失效则原样回退。"""
    m = _as_u8(mask)
    h, w = m.shape
    fg = m > 0
    if not fg.any():
        return m.copy()
    ys, xs = np.nonzero(fg)
    pad = max(0, int(pad_px))
    y0, y1 = max(0, int(ys.min()) - pad), min(h, int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(w, int(xs.max()) + pad + 1)

    rgb = np.asarray(base_rgb)
    if rgb.dtype.kind == "f" and rgb.size and float(rgb.max()) <= 1.5:
        rgb = rgb * 255.0
    if rgb.ndim == 2:
        rgb = rgb[:, :, None]
    rgb = _fit_shape(rgb[..., :3], (h, w)).astype(np.uint8)
    lab = _srgb_to_lab(rgb[y0:y1, x0:x1])
    fg_roi = fg[y0:y1, x0:x1]
    if not fg_roi.any() or fg_roi.all():
        return m.copy()

    p_fg = np.median(lab[fg_roi], axis=0)
    p_bg = np.median(lab[~fg_roi], axis=0)
    d_fg = np.linalg.norm(lab - p_fg[None, None, :], axis=-1)
    d_bg = np.linalg.norm(lab - p_bg[None, None, :], axis=-1)
    z = np.clip((d_bg - d_fg) / max(float(color_sigma), 1e-3), -50.0, 50.0)
    prob = 1.0 / (1.0 + np.exp(-z))
    cand = prob > 0.5
    comp = _component_max_overlap(cand, fg_roi)
    if comp is None:
        return m.copy()
    comp = _erode3(_dilate3(comp))  # 一次 3x3 闭运算

    snap = np.zeros((h, w), dtype=bool)
    snap[y0:y1, x0:x1] = comp
    area0, area1 = int(fg.sum()), int(snap.sum())
    ratio = area1 / max(area0, 1)
    inter = int(np.logical_and(snap, fg).sum())
    union = int(np.logical_or(snap, fg).sum())
    iou = inter / max(union, 1)
    if not (0.75 <= ratio <= 1.35) or iou < 0.55:
        return m.copy()
    return np.where(snap, 255, 0).astype(_U8)


def merge_hard(out: Image.Image, base: Image.Image, mask,
               feather: int = 2, base_edge_guide: bool = False) -> Image.Image:
    """把 out 按 mask 合成到 base；alpha==0 处逐像素等于 base，全空 mask 返回 base 副本。"""
    m = _as_u8(mask)
    if not m.any():
        return base.copy()

    if out.mode == base.mode and out.mode in ("L", "RGB", "RGBA"):
        mode = out.mode
    else:
        mode = "RGBA" if out.mode == "RGBA" or base.mode == "RGBA" else "RGB"
    a = np.asarray(out.convert(mode), dtype=_U8)
    b = np.asarray(base.convert(mode), dtype=_U8)
    if a.shape[:2] != m.shape or b.shape[:2] != m.shape:
        a, b = _fit_shape(a, m.shape), _fit_shape(b, m.shape)

    if base_edge_guide:
        alpha = edge_aware_feather(m, np.asarray(base.convert("RGB"), dtype=_U8),
                                   ring_px=max(2, int(feather)))
    else:
        f = max(0.0, float(feather))
        if f <= 0:
            alpha = (m > 0).astype(np.float32)
        else:
            alpha = _feather_alpha(m, np.full(m.shape, f, dtype=np.float32))

    al = alpha[..., None].astype(np.float32)
    res = np.rint(a.astype(np.float32) * al + b.astype(np.float32) * (1.0 - al)).astype(_U8)
    res[alpha == 0] = b[alpha == 0]  # alpha==0 严格逐像素等于 base
    return Image.fromarray(res, mode=mode)
