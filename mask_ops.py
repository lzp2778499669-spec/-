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
from PIL import Image, ImageFilter

_U8 = np.uint8


# ---------------------------------------------------------------- 基础工具
def _as_u8(mask) -> np.ndarray:
    """PIL / ndarray / 0..1 浮点掩膜 → uint8 2D 数组。"""
    if isinstance(mask, Image.Image):
        return np.asarray(mask.convert("L"), dtype=_U8)
    arr = np.asarray(mask)
    if arr.dtype.kind == "b":
        # bool 掩膜统一放大到 0/255：下游多用 `> 127` 判定，0/1 会被误判成空掩膜。
        arr = arr.astype(_U8) * 255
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


def dilate_bool(binary: np.ndarray, r: int) -> np.ndarray:
    """方形结构元素膨胀 r 像素（可分离：先横后纵，纯 numpy，比 PIL 大核快得多）。

    与逐像素 MaxFilter(2r+1) 结果等价，但代价从 O(k²) 降到 O(2k)：
    外扩 48~60px 时 MaxFilter 要几十秒，这里 1024² 只要几十毫秒。
    """
    r = int(r)
    b = np.asarray(binary, dtype=bool)
    if r <= 0:
        return b
    h, w = b.shape
    # 横向：沿 x 取 (2r+1) 窗口的最大值
    p = np.pad(b, ((0, 0), (r, r)), mode="constant", constant_values=False)
    win = np.lib.stride_tricks.sliding_window_view(p, 2 * r + 1, axis=1)
    b = win.any(axis=-1)
    # 纵向
    p = np.pad(b, ((r, r), (0, 0)), mode="constant", constant_values=False)
    win = np.lib.stride_tricks.sliding_window_view(p, 2 * r + 1, axis=0)
    b = win.any(axis=-1)
    return b[:h, :w]


def feather_alpha_inside(mask, px: int = 2) -> np.ndarray:
    """选区边界「内侧」px 像素的余弦柔化 alpha（边界 0 → 向内 px 处 1）。

    用于「区域外必须逐像素等于原图、但边界不能硬切」的收口场景：
    alpha 在 mask 内单调上升，mask 外恒 0，因此合成后区域外仍然一像素不动。
    """
    m = _as_u8(mask)
    if not m.any():
        return np.zeros(m.shape, dtype=np.float32)
    px = max(0, int(px))
    if px <= 0:
        return (m > 0).astype(np.float32)
    return _feather_alpha(m, np.full(m.shape, float(px), dtype=np.float32))


def expand_soft_mask(mask, expand_px: int = 6,
                     feather_px: int | None = None) -> np.ndarray:
    """「生成范围外扩一圈 + 边缘柔和羽化」的标准 alpha（0..1）。

    生成范围 = 原始选区 + expand_px 平台 + feather_px 余弦过渡带：
      1.0  —— 平台（原始选区与向外扩的一圈，必须被生成；fur/knit 的毛丝就从这里长出）
      1→0  —— 最外 feather_px 的余弦过渡（消除硬切边/贴纸感）
      0.0  —— 过渡带之外（调用方保证严格回贴原图）

    只依赖 numpy + Pillow（与 merge_hard 同一套羽化核），不引入 scipy。
    """
    m = _as_u8(mask)
    core = m > 0
    if not core.any():
        return np.zeros(m.shape, dtype=np.float32)
    exp = max(0, int(expand_px))
    fea = max(0, int(exp if feather_px is None else feather_px))
    if exp + fea <= 0:
        return core.astype(np.float32)
    ext = dilate_bool(core, exp + fea)
    if fea <= 0:
        alpha = ext.astype(np.float32)
    else:
        alpha = _feather_alpha((ext.astype(np.uint8) * 255), np.float32(fea))
    alpha[core] = 1.0        # 用户圈定的核心像素永远是满覆盖
    return alpha.astype(np.float32)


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


def transition_tier_mask(masks: list[np.ndarray],
                         ring_px: int | list[int] | None = None
                         ) -> list[Image.Image]:
    """多选区三层掩膜：解决「两组 mask 硬切 → AI 照抄出割裂缝」和
    「fur/pile 选区边界硬切 → 没有飞毛」两个问题。

    对每组独立出一张图（与 two_tier_mask 一样逐组一张），但在「本组外扩 R_i 像素
    与邻组外扩 R_j 像素的接壤区」打上 128 过渡带，让模型在这一圈里自由决定边界
    位置（而不是被迫在硬切线上画）。

    优先级（高→低，同像素多值取高）：
      255 — kernel（本组原始 mask 核心区，必须换）
      128 — transition（邻组接壤过渡带，让模型自由融合 / 长出飞毛）
      96  — outer（本组独有的外扩区，倾向换但可与邻组自然衔接）
      0   — frozen（冻结不动）

    ring_px 可以是单个 int（所有组同宽），也可以是 list[int]（每组独立宽）。
    后者用于 fur 边界延伸：fur 组 R=14~16px，邻组仍 R=2~3px → 只让毛绒长出
    边界，不把硬切也拉宽。

    单组场景自动退化：没有邻组 → 不产生 128 带，只剩 255 + 96，与 two_tier_mask
    输出一致，零副作用。
    """
    if not masks:
        return []
    h, w = _as_u8(masks[0]).shape
    n = len(masks)

    # 统一 ring_px 成 list[int]
    if ring_px is None:
        _default = ring_width_for((w, h), "fabric")
        rings = [_default] * n
    elif isinstance(ring_px, (list, tuple)):
        rings = [int(x) for x in ring_px]
        # 补全（list 比 masks 短时后面用默认）
        _def = ring_width_for((w, h), "fabric")
        while len(rings) < n:
            rings.append(_def)
    else:
        rings = [int(ring_px)] * n

    # 2026-12-08 边界修复：统一修正负值——调用方传了 -5 之类的异常值时，
    # cv2.dilate/MaxFilter 对负数半径行为不确定，统一 max(0, r) 兜底。
    rings = [max(0, r) for r in rings]

    kernels = [_as_u8(m) > 0 for m in masks]  # >0 兼容 bool(0/1) 和 uint8(0/255)
    kernels = [_fit_shape(k, (h, w)) for k in kernels]

    # 每组按自己的 R 外扩 —— fur 组 R 大、邻组 R 小 → 过渡带自然偏向 fur 侧
    dilated = [_dilate(k, rings[i]) for i, k in enumerate(kernels)]

    results = []
    for i in range(n):
        R_i = rings[i]
        if R_i <= 0:
            out = np.zeros((h, w), dtype=_U8)
            out[kernels[i]] = 255
            results.append(Image.fromarray(out, mode="L"))
            continue
        kernel_i = kernels[i]
        dil_i = dilated[i]
        # 邻组过渡带：本组外扩 ∩ 任一邻组外扩（不含本组自身）
        # 邻组可能是小 R 的皮革/网布，但它外扩的边缘就是 fur 该伸出的地方
        adj_transition = np.zeros((h, w), dtype=bool)
        for j in range(n):
            if j == i:
                continue
            adj_transition |= dil_i & dilated[j]
        # 本组独外环：外扩 - kernel - 过渡带
        outer_only = dil_i & ~kernel_i & ~adj_transition

        out = np.zeros((h, w), dtype=_U8)
        out[kernel_i] = 255
        out[adj_transition] = 128
        out[outer_only] = 96
        results.append(Image.fromarray(out, mode="L"))
    return results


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
    kernels = [_as_u8(m) > 0 for m in masks]  # >0 兼容 bool(0/1) 和 uint8(0/255)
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
               feather: int = 2, base_edge_guide: bool = False,
               alpha_override: np.ndarray | None = None) -> Image.Image:
    """把 out 按 mask 合成到 base；alpha==0 处逐像素等于 base，全空 mask 返回 base 副本。

    alpha_override：直接给 0..1（或 0..255）的 float alpha，跳过内部羽化。
    用于「mask 本身已经是 expand_soft_mask 的柔和渐变」的场景 —— 再叠一层
    羽化会把平台边缘二次冲淡，选区外扩出去的那一圈就白扩了。
    """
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

    if alpha_override is not None:
        alpha = np.asarray(alpha_override, dtype=np.float32)
        if alpha.ndim == 3:
            alpha = alpha.max(axis=-1)
        if alpha.size and float(alpha.max()) > 1.5:
            alpha = alpha / 255.0
        alpha = np.clip(_fit_shape(alpha, m.shape), 0.0, 1.0)
    elif base_edge_guide:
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


def heal_bright_seam(img: Image.Image, mask, band_px: int = 5,
                     outer_px: int = 2, bright_thr: float = 14.0,
                     sat_max: float = 0.32, strength: float = 0.85,
                     min_lum: float = 205.0
                     ) -> tuple[Image.Image, int]:
    """沿选区边界清除「细亮线」——白/米白描边、未羽化的硬缝合线。

    2026-12-09 新增（用户成品 13:40 实测）：条纹毛与长毛交界处有一条 1~3px 的
    米白亮线，看起来像贴片没融进去。成因有两个，且都在边界窄带里：
      ① 模型把选区轮廓当成描边画了出来（引导图只画了轮廓线）；
      ② 边缘 alpha 归零时露出下层浅色（原鞋米白鞋面 / 邻组未覆盖区）。
    这里只处理「边界窄带 + 明显比局部均值亮 + 低饱和」的像素，用邻近真实颜色
    向内扩散覆盖；面料本体的高光（毛尖、皮革高光）不在这条窄带里，不会被抹掉。

    返回 (新图, 命中像素数)；命中为 0 时原图原样返回。
    """
    m = _as_u8(mask) > 0
    if not m.any():
        return img, 0
    h, w = m.shape
    band_px = max(1, int(band_px))
    # 腐蚀 band_px 得到「内侧」，边界带 = 外扩 outer_px − 内侧
    inner = ~dilate_bool(~m, band_px)
    band = dilate_bool(m, max(1, int(outer_px))) & ~inner
    if not band.any():
        return img, 0

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    if arr.shape[:2] != (h, w):
        img2 = img.convert("RGB").resize((w, h), Image.LANCZOS)
        arr = np.asarray(img2, dtype=np.float32)
    lum = arr.mean(axis=2)
    # 局部参考亮度：大半径高斯模糊（细线的亮度会被平均掉，线本身仍显著偏高）
    ref = np.asarray(
        Image.fromarray(np.clip(lum, 0, 255).astype(_U8), mode="L")
        .filter(ImageFilter.GaussianBlur(max(4, band_px * 3))),
        dtype=np.float32)
    mx = arr.max(axis=2)
    mn = arr.min(axis=2)
    sat = (mx - mn) / np.maximum(mx, 1.0)
    hit = band & (lum > ref + float(bright_thr)) & (sat < float(sat_max)) \
        & (lum >= float(min_lum))
    n_hit = int(hit.sum())
    if n_hit == 0:
        return img, 0

    # 向内扩散填充：只替换 hit 像素，值取「非 hit 邻居」的均值，迭代 band_px 轮。
    out = arr.copy()
    known = ~hit
    need = hit.copy()
    for _ in range(band_px + 1):
        if not need.any():
            break
        acc = np.zeros_like(out)
        cnt = np.zeros((h, w), dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            ys = slice(max(0, dy), h + min(0, dy))
            xs = slice(max(0, dx), w + min(0, dx))
            ys2 = slice(max(0, -dy), h - max(0, dy))
            xs2 = slice(max(0, -dx), w - max(0, dx))
            k = known[ys, xs]
            acc[ys2, xs2] += out[ys, xs] * k[..., None]
            cnt[ys2, xs2] += k
        ok = need & (cnt > 0)
        if not ok.any():
            break
        out[ok] = acc[ok] / cnt[ok][..., None]
        known = known | ok
        need = need & ~ok

    blended = arr * (1.0 - float(strength)) + out * float(strength)
    res = np.where(hit[..., None], blended, arr)
    res = np.rint(np.clip(res, 0, 255)).astype(_U8)
    if res.shape[:2] != np.asarray(img).shape[:2]:
        return Image.fromarray(res, mode="RGB").resize(img.size, Image.LANCZOS), n_hit
    return Image.fromarray(res, mode="RGB"), n_hit
