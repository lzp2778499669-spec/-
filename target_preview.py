#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G4 目标预览增强：渐变场 / 织物浮雕 / 缝线锁定 + 两个默认关闭的实验工具。

约束：纯 numpy + Pillow（禁 scipy / skimage / cv2），不 import server.py / Flask。

色系替换继续走 ``color_render.recolor`` + ``c1_grade``；本模块不再提供
``tint_only_preview``（已废弃）。``curvature_guide`` / ``stamp_anchor`` 是实验开关，
仅供离线评估，主流程默认不调用。
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

_U8 = np.uint8
_SQRT2 = math.sqrt(2.0)

# sRGB(D65) -> XYZ 矩阵，与 recompose.py / mask_ops.py 同一套常量
_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], np.float64)
_M_XYZ2RGB = np.linalg.inv(_M_RGB2XYZ)
_WHITE = np.array([0.95047, 1.0, 1.08883], np.float64)
_EPS = 216.0 / 24389.0
_KAPPA = 24389.0 / 27.0


# ---------------------------------------------------------------- 基础工具
def _fit(arr: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """裁剪 / 补零到 (H, W)，避免形状不一致直接报错。"""
    h, w = shape
    arr = np.asarray(arr)
    if arr.shape[:2] == (h, w):
        return arr
    tail = arr.shape[2:]
    out = np.zeros((h, w) + tail, dtype=arr.dtype)
    hh, ww = min(h, arr.shape[0]), min(w, arr.shape[1])
    out[:hh, :ww] = arr[:hh, :ww]
    return out


def _as_mask(mask, shape: tuple[int, int]) -> np.ndarray:
    """PIL / ndarray / float 掩膜 -> bool 2D（阈值 127）。

    bool 数组必须直通：曾按 `> 127` 处理，而 True==1 永远不大于 127，
    于是整块掩膜被静默判成空，调用方（如 bake_fabric_relief）直接原图返回、
    什么也没做 —— 看起来"没有异常"，实际整个烘焙被跳过。
    """
    if isinstance(mask, Image.Image):
        a = np.asarray(mask.convert("L"))
    else:
        a = np.asarray(mask)
        if a.ndim == 3:
            a = a[..., 0]
        if a.dtype == bool:
            if a.shape[:2] == tuple(shape):
                return a
            return np.asarray(
                Image.fromarray(a.astype(np.uint8) * 255).resize(
                    (shape[1], shape[0]), Image.NEAREST)) > 127
        if a.dtype.kind == "f" and a.size and float(np.nanmax(a)) <= 1.5:
            a = a * 255.0
    a = _fit(a, shape)
    return np.asarray(a) > 127


def _as_rgb(img: Image.Image | np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    if isinstance(img, Image.Image):
        a = np.asarray(img.convert("RGB"))
    else:
        a = np.asarray(img)[..., :3]
    a = _fit(a, shape)
    return np.ascontiguousarray(a.astype(_U8, copy=False))


def _box_blur(a: np.ndarray, radius: int) -> np.ndarray:
    """可分离方盒模糊（积分法），纯 numpy，输出同形状 float64。"""
    x = np.asarray(a, np.float64)
    r = max(1, int(radius))
    win = 2 * r + 1
    p = np.pad(x, ((r, r + 1), (0, 0)), mode="edge")
    c = np.cumsum(p, axis=0)
    y = (c[win:, :] - c[:-win, :]) / win
    p = np.pad(y, ((0, 0), (r, r + 1)), mode="edge")
    c = np.cumsum(p, axis=1)
    return (c[:, win:] - c[:, :-win]) / win


def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB(0..255) -> CIE L*a*b* (D65)，L∈[0,100]，a/b∈约[-128,127]。"""
    x = np.clip(np.asarray(rgb, np.float64), 0.0, 255.0) / 255.0
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    xyz = lin @ _M_RGB2XYZ.T / _WHITE
    # 线性段必须用 (κ·t + 16)/116（κ/116 ≈ 7.787）。曾误写成 t/κ + 16/116，
    # 暗部（f³ < ε）会差约 7000 倍：Lab(18.8, 8.9, 19.2) 的深棕会被反算成 (0,255,255) 纯青。
    # 肉桂色/棕色面料 b 通道大、暗部多，必然踩中。此处与 recompose.rgb_to_lab 保持同一口径。
    f = np.where(xyz > _EPS, np.cbrt(xyz), (_KAPPA * xyz + 16.0) / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0,
                     500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    """CIE L*a*b* -> sRGB uint8，与 _rgb_to_lab 互逆。"""
    lab = np.asarray(lab, np.float64)
    fy = (lab[..., 0] + 16.0) / 116.0
    fx = fy + lab[..., 1] / 500.0
    fz = fy - lab[..., 2] / 200.0

    def inv(f):
        f3 = f ** 3
        # 同样是线性段：t = (116·f − 16)/κ，与上面的正向变换严格互逆。
        return np.where(f3 > _EPS, f3, (116.0 * f - 16.0) / _KAPPA)

    xyz = np.stack([inv(fx), inv(fy), inv(fz)], axis=-1) * _WHITE
    lin = xyz @ _M_XYZ2RGB.T
    srgb = np.where(lin > 0.0031308,
                    1.055 * np.power(np.clip(lin, 0.0, None), 1.0 / 2.4) - 0.055,
                    12.92 * lin)
    return np.clip(np.rint(srgb * 255.0), 0, 255).astype(_U8)


def _dilate(binary: np.ndarray, r: int) -> np.ndarray:
    """4 邻域（Chebyshev 方形）膨胀 r 步。"""
    out = np.array(binary, dtype=bool, copy=True)
    for _ in range(max(0, int(r))):
        src = out.copy()
        out[1:, :] |= src[:-1, :]
        out[:-1, :] |= src[1:, :]
        out[:, 1:] |= src[:, :-1]
        out[:, :-1] |= src[:, 1:]
    return out


def _erode(binary: np.ndarray, r: int) -> np.ndarray:
    """4 邻域腐蚀 r 步。"""
    out = np.array(binary, dtype=bool, copy=True)
    for _ in range(max(0, int(r))):
        src = out.copy()
        out[1:, :] &= src[:-1, :]
        out[:-1, :] &= src[1:, :]
        out[:, 1:] &= src[:, :-1]
        out[:, :-1] &= src[:, 1:]
    return out


def _write_lab_l(dst: np.ndarray, lab: np.ndarray, sel: np.ndarray, new_l: np.ndarray) -> None:
    """只改 Lab 的 L 通道，再把 sel 内的 RGB 写回 dst（a/b 全程不动）。"""
    if not bool(np.any(sel)):
        return
    lab = lab.copy()
    lab[..., 0] = np.where(sel, new_l, lab[..., 0])
    dst[sel] = _lab_to_rgb(lab)[sel]


# ---------------------------------------------------------------- 1. 渐变场
def gradient_field(mask: np.ndarray, mode: str = "linear",
                   angle_deg: float = 0.0) -> np.ndarray:
    """mask 内的归一化渐变场（float32），mask 外严格为 0。

    linear: mask 坐标 PCA 主轴（再按 angle_deg 旋转），投影后按 [p2,p98] 归一到 [0,1]。
    radial: 到边界的倒角距离场，边界 0、中心 1。
    """
    if isinstance(mask, Image.Image):
        raw = np.asarray(mask.convert("L"))
    else:
        raw = np.asarray(mask)
        if raw.ndim == 3:
            raw = raw[..., 0]
        if raw.dtype.kind == "f" and raw.size and float(np.nanmax(raw)) <= 1.5:
            raw = raw * 255.0
    h, w = raw.shape
    m = np.asarray(raw) > 127
    out = np.zeros((h, w), np.float32)
    ys, xs = np.nonzero(m)
    if ys.size < 2:
        return out

    if mode == "radial":
        big = float(h + w + 4)
        d = np.where(m, big, 0.0)
        xs = np.arange(w, dtype=np.float64)

        def _cascade(row):
            """行内 4 邻域级联：左→右与右→左各一遍（累积最小值，O(W)）。"""
            row[:] = np.minimum.accumulate(row - xs) + xs
            row[:] = np.minimum.accumulate((row + xs)[::-1])[::-1] - xs

        for y in range(h):              # 前向：从左上到右下
            row = d[y]
            if y > 0:
                nb = d[y - 1]
                np.minimum(row, nb + 1.0, out=row)
                row[1:] = np.minimum(row[1:], nb[:-1] + _SQRT2)
                row[:-1] = np.minimum(row[:-1], nb[1:] + _SQRT2)
            _cascade(row)
        for y in range(h - 1, -1, -1):  # 后向：从右下到左上
            row = d[y]
            if y < h - 1:
                nb = d[y + 1]
                np.minimum(row, nb + 1.0, out=row)
                row[1:] = np.minimum(row[1:], nb[:-1] + _SQRT2)
                row[:-1] = np.minimum(row[:-1], nb[1:] + _SQRT2)
            _cascade(row)
        v = np.clip(d[m] - 1.0, 0.0, None)  # 贴边像素归一到 0
        peak = float(v.max()) if v.size else 0.0
        if peak > 1e-6:
            out[m] = (v / peak).astype(np.float32)
        return out

    if mode != "linear":
        raise ValueError("mode must be 'linear' or 'radial'")

    pts = np.column_stack([xs, ys]).astype(np.float64)
    center = pts.mean(axis=0)
    cov = np.cov(pts - center, rowvar=False)
    if np.ndim(cov) < 2:
        return out
    _, vecs = np.linalg.eigh(cov)
    axis = vecs[:, -1]
    th = math.radians(float(angle_deg))
    axis = np.array([math.cos(th) * axis[0] - math.sin(th) * axis[1],
                     math.sin(th) * axis[0] + math.cos(th) * axis[1]])
    p = (pts - center) @ axis
    lo, hi = np.percentile(p, [2.0, 98.0])
    if hi - lo < 1e-6:
        lo, hi = float(p.min()), float(p.max())
    if hi - lo < 1e-6:
        return out
    out[m] = np.clip((p - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)
    return out


# ---------------------------------------------------------------- 2. 织物浮雕
def bake_fabric_relief(target_rgb: Image.Image, mask: np.ndarray,
                       height_map: np.ndarray | None = None,
                       ao_map: np.ndarray | None = None,
                       relief_amp: float = 16.0, ao_gain: float = 0.45,
                       ao_normalize: bool = True,
                       light_dir: tuple[float, float, float] = (-0.42, -0.55, 0.72)
                       ) -> Image.Image:
    """把 height/ao 烘进 Lab 的 L 通道；只在 mask>127 内写，其余逐像素等于输入。

    ao_normalize: 先把 AO 在 mask 内归一化到均值 1，再按 (1 - ao_gain*(1-ao)) 乘 L。
        不归一化时这一乘**不是局部遮蔽，而是整块区域按均值整体压暗**：
        AO 均值通常 0.23~0.37（织纹/网眼越深越低），于是 L 被乘上
        1 - ao_gain*(1-mean_ao) = 0.62~0.74 —— 实测 f01/f03/f06/f08 分别
        41.9→30.6、77.1→56.3、41.5→30.5、57.1→39.4，与理论倍数逐组吻合，
        白网布尤其被压成灰布（生产 ao_gain=0.60 时 ×0.62）。
        这与 render_local 里"明暗比值归一化到均值 1"是同一个道理：
        要的是局部起伏，不是整体变暗。
        ao_normalize=False 可回到历史行为（仅用于复现旧数据）。
    """
    if isinstance(target_rgb, Image.Image):
        src = np.asarray(target_rgb.convert("RGB")).copy()
    else:
        src = np.asarray(target_rgb)[..., :3].copy()
    src = np.ascontiguousarray(src.astype(_U8, copy=False))
    dst = src.copy()
    shape = src.shape[:2]
    core = _as_mask(mask, shape)
    if height_map is None and ao_map is None:
        return Image.fromarray(dst, "RGB")
    if not bool(core.any()):
        return Image.fromarray(dst, "RGB")

    lab = _rgb_to_lab(src)
    delta = np.zeros(shape, np.float64)
    if height_map is not None:
        h = np.asarray(height_map, np.float64)
        if h.ndim == 3:
            h = h[..., 0]
        h = _fit(h, shape)
        h_fine = h - _box_blur(h, 5)
        p = np.pad(h_fine, 1, mode="edge")
        gx = (p[1:-1, 2:] - p[1:-1, :-2]) * 0.5
        gy = (p[2:, 1:-1] - p[:-2, 1:-1]) * 0.5
        nx, ny, nz = -2.0 * gx, -2.0 * gy, np.ones_like(h_fine)
        inv_n = 1.0 / np.sqrt(nx * nx + ny * ny + 1.0)
        light = np.asarray(light_dir, np.float64).reshape(-1)
        if light.size != 3:
            raise ValueError("light_dir must have 3 components")
        light = light / np.linalg.norm(light)
        ndl = (nx * light[0] + ny * light[1] + light[2]) * inv_n
        delta = (ndl - light[2]) * float(relief_amp)

    new_l = lab[..., 0] + delta
    if ao_map is not None:
        ao = np.asarray(ao_map, np.float64)
        if ao.ndim == 3:
            ao = ao[..., 0]
        ao = np.clip(_fit(ao, shape), 0.0, 1.0)
        # 归一化到 mask 内均值 1：AO 只调制局部，不整体压暗（见 docstring）
        if ao_normalize and bool(core.any()):
            mu = float(ao[core].mean())
            if mu > 1e-6:
                ao = np.clip(ao / mu, 0.0, 4.0)
        new_l = new_l * (1.0 - float(ao_gain) * (1.0 - ao))
    new_l = np.clip(new_l, 0.0, 100.0)
    _write_lab_l(dst, lab, core, new_l)
    return Image.fromarray(dst, "RGB")


# ---------------------------------------------------------------- 3. 缝线锁定
def seam_lock_overlay(out_rgb: Image.Image, base_rgb: Image.Image,
                      boundary_mask: np.ndarray, band_px: int = 4,
                      strength: float = 0.65) -> Image.Image:
    """在交界带回填 base 的暗缝高频；严格只改 L，a/b 与输入一致。"""
    if isinstance(out_rgb, Image.Image):
        src = np.asarray(out_rgb.convert("RGB")).copy()
    else:
        src = np.asarray(out_rgb)[..., :3].copy()
    src = np.ascontiguousarray(src.astype(_U8, copy=False))
    dst = src.copy()
    shape = src.shape[:2]
    boundary = _as_mask(boundary_mask, shape)
    band = _dilate(boundary, band_px)
    if not bool(band.any()):
        return Image.fromarray(dst, "RGB")

    # 2px 羽化：最外圈权重 0.5，向内 1.0，带外 0
    w = np.zeros(shape, np.float64)
    cur = band.copy()
    for i in (1, 2):
        cur = _erode(cur, 1)
        if not bool(cur.any()):
            break
        w[cur] = i / 2.0
    sel = w > 0.0
    if not bool(sel.any()):
        w[band] = 1.0
        sel = band

    base = _as_rgb(base_rgb, shape)
    lab_base = _rgb_to_lab(base)
    lab_out = _rgb_to_lab(src)
    base_hf = lab_base[..., 0] - _box_blur(lab_base[..., 0], 2)
    new_l = np.clip(lab_out[..., 0] + w * float(strength) * base_hf, 0.0, 100.0)
    _write_lab_l(dst, lab_out, sel, new_l)
    return Image.fromarray(dst, "RGB")


# ------------------------------------------------- 4/5. 实验工具（默认关闭）
def curvature_guide(pfield: dict, mask: np.ndarray) -> Image.Image:
    """实验：把压力场拉普拉斯曲率画成灰度图；mask 外严格 0。"""
    if isinstance(mask, Image.Image):
        raw = np.asarray(mask.convert("L"))
    else:
        raw = np.asarray(mask)
        if raw.ndim == 3:
            raw = raw[..., 0]
    h, w = raw.shape
    m = np.asarray(raw) > 127
    out = np.zeros((h, w), _U8)
    if not bool(m.any()) or not isinstance(pfield, dict):
        return Image.fromarray(out, "L")
    field = None
    for key in ("height", "h", "field", "p", "pressure"):
        if key in pfield and pfield[key] is not None:
            field = pfield[key]
            break
    if field is None:
        return Image.fromarray(out, "L")
    f = np.asarray(field, np.float64)
    if f.ndim == 3:
        f = f[..., 0]
    f = _fit(f, (h, w))
    p = np.pad(f, 1, mode="edge")
    lap = np.abs(p[1:-1, 2:] + p[1:-1, :-2] + p[2:, 1:-1] + p[:-2, 1:-1] - 4.0 * f)
    vals = lap[m]
    peak = float(np.percentile(vals, 99)) if vals.size else 0.0
    if peak > 1e-9:
        out[m] = np.clip(np.rint(lap[m] / peak * 255.0), 0, 255).astype(_U8)
    return Image.fromarray(out, "L")


def stamp_anchor(img: Image.Image, mask: np.ndarray, size: int = 14) -> Image.Image:
    """实验：在 mask 外画绿色十字定位标；找不到空位则原样返回。"""
    if isinstance(img, Image.Image):
        src = np.asarray(img.convert("RGB")).copy()
    else:
        src = np.asarray(img)[..., :3].copy()
    src = np.ascontiguousarray(src.astype(_U8, copy=False))
    dst = src.copy()
    h, w = src.shape[:2]
    m = _as_mask(mask, (h, w))
    s = max(3, int(size))
    half = s // 2
    if h < s + 2 or w < s + 2:
        return Image.fromarray(dst, "RGB")

    def free(cy, cx):
        if cy - half < 0 or cy + half >= h or cx - half < 0 or cx + half >= w:
            return False
        return (not bool(m[cy, cx - half:cx + half + 1].any())
                and not bool(m[cy - half:cy + half + 1, cx].any()))

    cy0, cx0 = h // 2, w // 2
    step = max(1, s // 4)
    cands = []
    for cy in range(half, h - half, step):
        for cx in range(half, w - half, step):
            cands.append(((cy - cy0) ** 2 + (cx - cx0) ** 2, cy, cx))
    cands.sort()
    for _, cy, cx in cands:
        if free(cy, cx):
            dst[cy, cx - half:cx + half + 1] = (0, 255, 0)
            dst[cy - half:cy + half + 1, cx] = (0, 255, 0)
            break
    return Image.fromarray(dst, "RGB")
