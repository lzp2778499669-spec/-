#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""quality_metrics.py -- G1 统一判据库（纯 numpy + Pillow）。

红线
----
- 不 import Flask / server.py / scipy / skimage / cv2；
- 任何数值返回必须是有限实数，不允许静默 NaN / inf；
- core = mask >= 200，双层掩膜的 96 过渡环不进主指标；core 为空抛 ValueError("empty mask")；
- 已证伪的旧 residual 口径只保留在 residual_legacy()，主判据一律用 ΔE(out,target)>10。

依赖：numpy、Pillow。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

# 噪声底（reports/G0-report.md §3）：σ(residual)=0.030 / σ(dE_p90)=2.39 / σ(dL)=1.68
SIGMA_RESIDUAL = 0.030
SIGMA_DE_P90 = 2.39
SIGMA_DL = 1.68

# 绝对门槛（无 baseline 时的退化口径）
ABS_RESIDUAL = 0.10
ABS_DE_P90 = 10.0
MAX_ABS_DL = 6.0
MIN_DETAIL = 0.60
MAX_BOUNDARY_STEP = 1.8
SCALE_TOL = (0.80, 1.25)

_EPS = 1e-9
_CAP = 1e6


# ---------------------------------------------------------------- 数值卫生

def _finite(value, neutral=0.0):
    """永远返回有限 float；非有限值退回 neutral，绝不静默传播 NaN/inf。"""
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(neutral)
    return v if np.isfinite(v) else float(neutral)


def _safe_ratio(num, den, neutral=1.0):
    n, d = _finite(num, neutral), _finite(den, neutral)
    if d > _EPS:
        r = n / d
    elif n > _EPS:
        r = _CAP
    elif n < -_EPS:
        r = -_CAP
    else:
        return float(neutral)
    return float(np.clip(r, -_CAP, _CAP))


# ---------------------------------------------------------------- 输入归一

def _rgb_array(img):
    """PIL.Image(RGB) / 可转数组 -> float64 (H,W,3)，不改数值标定(0..1 或 0..255)。"""
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("RGB"), dtype=np.float64)
    a = np.asarray(img)
    if a.ndim == 2:
        a = np.stack([a, a, a], axis=-1)
    elif a.ndim == 3 and a.shape[-1] == 4:
        a = a[..., :3]
    elif a.ndim == 3 and a.shape[-1] == 1:
        a = np.repeat(a, 3, axis=-1)
    if a.ndim != 3 or a.shape[-1] != 3:
        raise ValueError("expected RGB image, got shape %r" % (a.shape,))
    return a.astype(np.float64, copy=False)


def _gray(img):
    """PIL.Image / 数组 -> float64 (H,W) 灰度（与 PIL 'L' 同权重）。"""
    if isinstance(img, Image.Image):
        return np.asarray(img.convert("L"), dtype=np.float64)
    a = _rgb_array(img)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _gray_pil(img):
    if isinstance(img, Image.Image):
        return img.convert("L")
    return Image.fromarray(np.clip(_gray(img), 0, 255).astype(np.uint8), "L")


def _align_shape(a, b):
    """把 b 的灰度对齐到 a 的形状（尺寸不一致时双线性缩放）。"""
    if a.shape == b.shape:
        return b
    im = Image.fromarray(np.clip(b, 0, 255).astype(np.uint8), "L")
    im = im.resize((a.shape[1], a.shape[0]), Image.BILINEAR)
    return np.asarray(im, dtype=np.float64)


def _core(mask, shape):
    """core = mask >= 200；bool mask 直接采信。空 core 抛 ValueError。"""
    m = np.asarray(mask)
    if m.ndim == 3:
        m = m[..., 0]
    if m.shape != tuple(shape):
        src = (m.astype(np.uint8) * 255) if m.dtype == bool else np.clip(m, 0, 255).astype(np.uint8)
        m = np.asarray(Image.fromarray(src, "L").resize((shape[1], shape[0]), Image.NEAREST))
    if m.dtype == bool:
        core = m
    else:
        core = np.asarray(m) >= 200
    if not bool(core.any()):
        raise ValueError("empty mask")
    return core


def _target_lab(target_rgb):
    if isinstance(target_rgb, str):
        h = target_rgb.strip().lstrip("#")
        if len(h) != 6:
            raise ValueError("target_rgb must be '#RRGGBB'")
        rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], np.float64)
    else:
        rgb = np.asarray(target_rgb, np.float64).reshape(-1)
        if rgb.size != 3:
            raise ValueError("target_rgb must have 3 channels")
    return rgb_to_lab(rgb)


# ---------------------------------------------------------------- 色彩空间

def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    """sRGB(0..255 或 0..1) -> CIE L*a*b* (D65)，支持 (...,3)。"""
    c = np.asarray(rgb, np.float64)
    if c.size == 0:
        return np.empty(c.shape, np.float64)
    if np.nanmax(c) > 1.5:
        c = c / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], np.float64)
    xyz = c @ M.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883], np.float64)
    d = 6.0 / 29.0
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def delta_e_2000(lab1: np.ndarray, lab2: np.ndarray) -> np.ndarray:
    """CIEDE2000 (Sharma 2005)，逐像素；lab1/lab2 可广播，末维为 L,a,b。"""
    x = np.asarray(lab1, np.float64)
    y = np.asarray(lab2, np.float64)
    L1, a1, b1 = x[..., 0], x[..., 1], x[..., 2]
    L2, a2, b2 = y[..., 0], y[..., 1], y[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cb = (C1 + C2) / 2.0
    G = 0.5 * (1.0 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1.0 + G) * a1, (1.0 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360.0
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360.0
    h1p = np.where(C1p < 1e-6, 0.0, h1p)
    h2p = np.where(C2p < 1e-6, 0.0, h2p)
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = np.where(np.abs(dh) <= 180.0, dh, np.where(dh > 180.0, dh - 360.0, dh + 360.0))
    dh = np.where(C1p * C2p < 1e-6, 0.0, dh)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh) / 2.0)
    Lb = (L1 + L2) / 2.0
    Cbp = (C1p + C2p) / 2.0
    hb = np.where(C1p * C2p < 1e-6, h1p + h2p,
                  np.where(np.abs(h1p - h2p) <= 180.0, (h1p + h2p) / 2.0,
                           np.where(h1p + h2p < 360.0, (h1p + h2p + 360.0) / 2.0,
                                    (h1p + h2p - 360.0) / 2.0)))
    T = (1.0 - 0.17 * np.cos(np.radians(hb - 30.0)) + 0.24 * np.cos(np.radians(2.0 * hb))
         + 0.32 * np.cos(np.radians(3.0 * hb + 6.0)) - 0.20 * np.cos(np.radians(4.0 * hb - 63.0)))
    dTh = 30.0 * np.exp(-(((hb - 275.0) / 25.0) ** 2))
    Rc = 2.0 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1.0 + 0.015 * (Lb - 50.0) ** 2 / np.sqrt(20.0 + (Lb - 50.0) ** 2)
    Sc = 1.0 + 0.045 * Cbp
    Sh = 1.0 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2.0 * dTh)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                   + Rt * (dCp / Sc) * (dHp / Sh))


# Sharma (2005) 30 组 + 任务书补充的第 31~34 组；全部误差 < 1e-4
_DELTA_E_VECTORS = [
    ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
    ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
    ((50, 2.8361, -74.0200), (50, 0, -82.7485), 3.4412),
    ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0000),
    ((50, -1.1848, -84.8006), (50, 0, -82.7485), 1.0000),
    ((50, -0.9009, -85.5211), (50, 0, -82.7485), 1.0000),
    ((50, 0, 0), (50, -1, 2), 2.3669),
    ((50, -1, 2), (50, 0, 0), 2.3669),
    ((50, 2.49, -0.001), (50, -2.49, 0.0009), 7.1792),
    ((50, 2.49, -0.001), (50, -2.49, 0.0011), 7.2195),
    ((50, 2.49, -0.001), (50, -2.49, 0.0012), 7.2195),
    ((50, -0.001, 2.49), (50, 0.0009, -2.49), 4.8045),
    ((50, 2.5, 0), (73, 25, -18), 27.1492),
    ((50, 2.5, 0), (61, -5, 29), 22.8977),
    ((50, 2.5, 0), (56, -27, -3), 31.9030),
    ((50, 2.5, 0), (58, 24, 15), 19.4535),
    ((50, 2.5, 0), (50, 3.1736, 0.5854), 1.0000),
    ((50, 2.5, 0), (50, 3.2972, 0), 1.0000),
    ((50, 2.5, 0), (50, 1.8634, 0.5757), 1.0000),
    ((50, 2.5, 0), (50, 3.2592, 0.3350), 1.0000),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
    ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
    ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
    ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
    ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
    ((50, 2.49, -0.001), (50, -2.49, 0.0010), 7.1792),
    ((50, -0.001, 2.49), (50, 0.0010, -2.49), 4.8045),
    ((50, -0.001, 2.49), (50, 0.0011, -2.49), 4.7461),
    ((50, 2.5, 0), (50, 0, -2.5), 4.3065),
]


def delta_e_selftest():
    """返回 (通过数, 总数, 最大误差)；34 组权威向量误差必须 < 1e-4。"""
    passed, max_err = 0, 0.0
    for a, b, exp in _DELTA_E_VECTORS:
        got = _finite(delta_e_2000(np.array(a, np.float64), np.array(b, np.float64)))
        err = abs(got - exp)
        max_err = max(max_err, err)
        if np.isfinite(got) and err < 1e-4:
            passed += 1
    return passed, len(_DELTA_E_VECTORS), max_err


# ---------------------------------------------------------------- 形态学小工具（纯 numpy）

def _erode(mask, radius):
    out = np.array(mask, dtype=bool, copy=True)
    for _ in range(max(0, int(radius))):
        src = out.copy()
        out[1:, :] &= src[:-1, :]
        out[:-1, :] &= src[1:, :]
        out[:, 1:] &= src[:, :-1]
        out[:, :-1] &= src[:, 1:]
    return out


def _dilate(mask, radius):
    out = np.array(mask, dtype=bool, copy=True)
    for _ in range(max(0, int(radius))):
        src = out.copy()
        out[1:, :] |= src[:-1, :]
        out[:-1, :] |= src[1:, :]
        out[:, 1:] |= src[:, :-1]
        out[:, :-1] |= src[:, 1:]
    return out


def _box_blur(a, radius):
    """可分离方盒模糊（积分法），只用于估计掩膜法向，避免大核 MinFilter。"""
    r = max(1, int(radius))
    w = 2 * r + 1
    # 每侧补 r，末尾再补 1：cumsum 长度 n+w，使滑窗输出仍为 n（否则少 1 像素）
    p = np.pad(a, ((r, r + 1), (0, 0)), mode="edge")
    c = np.cumsum(p, axis=0)
    a1 = (c[w:, :] - c[:-w, :]) / w
    p = np.pad(a1, ((0, 0), (r, r + 1)), mode="edge")
    c = np.cumsum(p, axis=1)
    return (c[:, w:] - c[:, :-w]) / w


# ---------------------------------------------------------------- 色系指标

def residual_rate(out, base, mask, target_rgb) -> float:
    """core 内 ΔE(out, target) > 10.0 的面积占比（主口径）。"""
    arr = _rgb_array(out)
    core = _core(mask, arr.shape[:2])
    de = delta_e_2000(rgb_to_lab(arr), _target_lab(target_rgb))
    return _finite(np.count_nonzero(de[core] > 10.0) / core.sum(), 0.0)


def residual_legacy(out, base, mask, target_rgb) -> float:
    """已证伪的旧口径：dE(out,base) < dE(out,target) 即判残余。仅供历史对照。"""
    arr = _rgb_array(out)
    core = _core(mask, arr.shape[:2])
    lab_o = rgb_to_lab(arr)
    lab_b = rgb_to_lab(_rgb_array(base))
    de_b = delta_e_2000(lab_o, lab_b)
    de_t = delta_e_2000(lab_o, _target_lab(target_rgb))
    return _finite(np.count_nonzero(de_b[core] < de_t[core]) / core.sum(), 0.0)


def de_p90(out, mask, target_rgb) -> float:
    arr = _rgb_array(out)
    core = _core(mask, arr.shape[:2])
    de = delta_e_2000(rgb_to_lab(arr), _target_lab(target_rgb))
    return _finite(np.percentile(de[core], 90), 0.0)


def delta_l(out, mask, target_rgb) -> float:
    arr = _rgb_array(out)
    core = _core(mask, arr.shape[:2])
    lab_t = _target_lab(target_rgb)
    return _finite(np.median(rgb_to_lab(arr)[..., 0][core] - lab_t[0]), 0.0)


# ---------------------------------------------------------------- 纹理 / 边界指标

def detail_ratio(out, base, mask) -> float:
    """FIND_EDGES 后 mean(edge_out[core]) / max(mean(edge_base[core]), 1e-4)。"""
    go = _gray(out)
    core = _core(mask, go.shape)
    gb = _align_shape(go, _gray(base))
    eo = np.asarray(_gray_pil(out).filter(ImageFilter.FIND_EDGES), np.float64)
    eb_im = _gray_pil(base)
    if eb_im.size != (go.shape[1], go.shape[0]):
        eb_im = eb_im.resize((go.shape[1], go.shape[0]), Image.BILINEAR)
    eb = np.asarray(eb_im.filter(ImageFilter.FIND_EDGES), np.float64)
    den = max(_finite(eb[core].mean(), 0.0), 1e-4)
    return _safe_ratio(_finite(eo[core].mean(), 0.0), den, 0.0)


def seam_continuity(out, mask, band_px: int = 12) -> float:
    """core 边界内外各 band_px 的 16-bin 梯度方向直方图 Pearson 相关，[-1,1]。

    直方图无方差（或任一侧为空）返回 0.0。
    """
    g = _gray(out)
    core = _core(mask, g.shape)
    k = max(1, int(band_px))
    inner = core & ~_erode(core, k)
    outer = _dilate(core, k) & ~core
    if not inner.any() or not outer.any():
        return 0.0
    gy, gx = np.gradient(g)
    mag = np.hypot(gx, gy)
    # 梯度方向按 π 取模：180° 等价
    ang = (np.arctan2(gy, gx) + np.pi) % np.pi
    idx = np.minimum((ang / np.pi * 16.0).astype(np.int64), 15)
    hi = np.bincount(idx[inner], weights=mag[inner], minlength=16).astype(np.float64)
    ho = np.bincount(idx[outer], weights=mag[outer], minlength=16).astype(np.float64)
    if hi.std() < 1e-12 or ho.std() < 1e-12:
        return 0.0
    corr = _finite(np.corrcoef(hi, ho)[0, 1], 0.0)
    return float(np.clip(corr, -1.0, 1.0))


def seam_continuity_lp(out, mask, band_px: int = 12, sigma_px: float = 2.0) -> float:
    """高斯低通后的 seam_continuity，面料页的**验收口径**。

    为什么不能直接用 raw 口径：W2 的 PBR 凹凸（法线 + AOO）会在接缝内外同时注入
    高频，梯度方向直方图被纹理重排，band=12 的 raw 相关系数会系统性下降
    （V1 实测 9 组里 8 组下降，符号检验 p=0.039），但低通后几乎回到基线。
    也就是说 raw 口径量到的是「纹理变多」，不是「边界断层」。

    验收判据：本口径（σ=2px 低通 + band=12），或 band<=8 的 raw 口径；
    raw band>=12 只作诊断，不参与通过/回退判定。
    """
    g = _gray_pil(out).filter(ImageFilter.GaussianBlur(float(sigma_px)))
    return seam_continuity(g, mask, band_px)


def detail_scales(out, base, mask, coarse_factor: int = 4):
    """双尺度细节：(fine, coarse)。

    为什么单一 detail 不够：现有 `detail` 是「像素级高频能量比」，它对皮纹颗粒
    很敏感，对缝线/裁片轮廓/标记这类**大尺度结构**几乎无感。W2 的 PBR 凹凸会让
    fine 明显上升，但同时把结构边缘抹糊——单看 detail 会把「拿结构换颗粒」
    误读成「细节更好」（V1 的 f06-g1 就是典型：fine 2.36→4.58，而缝线和标签糊掉）。

    口径：
      fine   = 高斯大模糊残差的能量比（与 ab_bench.metrics_fabric 的 detail 同源）；
      coarse = 两图都按 coarse_factor 降采后再算同一比值 → 只剩大边缘/结构。

    判读：两尺度同涨才算「细节更好」；fine↑ 而 coarse↓ = 结构被纹理吃掉。
    """
    go = _gray_pil(out)
    gb = _gray_pil(base)
    if gb.size != go.size:
        gb = gb.resize(go.size, Image.BILINEAR)
    m = np.asarray(mask)
    m = m if m.dtype == bool else (m >= 200)
    if m.shape != (go.size[1], go.size[0]):
        m = np.asarray(Image.fromarray((m * 255).astype(np.uint8), "L")
                       .resize(go.size, Image.NEAREST)) > 127

    def _hf(im):
        a = np.asarray(im, np.float64)
        lo = np.asarray(im.filter(ImageFilter.GaussianBlur(2)), np.float64)
        return np.abs(a - lo)

    def _ratio(im_o, im_b, mm):
        ho, hb = _hf(im_o), _hf(im_b)
        den = _finite(hb[mm].mean(), 0.0)
        if den <= 1e-6:
            return 0.0
        return float(_finite(ho[mm].mean(), 0.0) / den)

    fine = _ratio(go, gb, m)
    k = max(1, int(coarse_factor))
    size_c = (max(1, go.size[0] // k), max(1, go.size[1] // k))
    oc = go.resize(size_c, Image.LANCZOS)
    bc = gb.resize(size_c, Image.LANCZOS)
    mc = np.asarray(Image.fromarray((m * 255).astype(np.uint8), "L")
                    .resize(size_c, Image.NEAREST)) > 127
    coarse = _ratio(oc, bc, mc) if mc.any() else 0.0
    return fine, coarse


def pick_relief_gain(raw, candidates, base, mask, coarse_tol: float = 0.05,
                     min_fine_gain: float = 0.10) -> float:
    """为单组挑凹凸注入档位：结构优先，颗粒其次。

    背景（2026-12-04 实测，9 组面料）：把 `final-raw` 按 gain 缩放后逐档量双尺度，
    注入对结构的影响**方向因样本而异**——网眼/绗缝满注入反而抬高 coarse，
    皮革/织纹则一路下滑（f06 的缝线与标签直接糊掉）。所以：
      - 全局降档会同时废掉前一类样本的收益；
      - 正确做法是逐组选档，并用「结构不许明显变差」当硬约束。

    规则：在候选档位里取**最大的**那个，满足
      coarse >= coarse(raw) - coarse_tol   且   fine - fine(raw) >= min_fine_gain
    都不满足则返回 0.0（不注入，保留 AI 原片）。

    candidates: {gain: PIL.Image}，必须包含 raw 之外的候选；返回 0.0 表示不注入。
    """
    f0, c0 = detail_scales(raw, base, mask)
    lim = c0 - float(coarse_tol)
    best = 0.0
    for g in sorted(candidates):
        if float(g) <= 0.0:
            continue
        f, c = detail_scales(candidates[g], base, mask)
        if c >= lim and (f - f0) >= float(min_fine_gain):
            best = float(g)
    return best


def boundary_step_score(out, base, mask, band_px: int = 6) -> float:
    """沿 core 外缘 ±band_px 的「法向一阶梯度均值」比（成片 / 底图）。

    ≈1.0 贴合，>1.8 判硬边。法向由掩膜的模糊场梯度估计。
    """
    go = _gray(out)
    core = _core(mask, go.shape)
    k = max(1, int(band_px))
    band = _dilate(core, k) & ~_erode(core, k)
    if not band.any():
        return 1.0
    sm = _box_blur(core.astype(np.float64), max(2, k))
    my, mx = np.gradient(sm)
    nrm = np.hypot(mx, my)
    valid = band & (nrm > 1e-3)
    if not valid.any():
        valid = band
        nrm = np.where(nrm > 1e-12, nrm, 1.0)
    nx = np.divide(mx, nrm, out=np.zeros_like(mx), where=np.abs(nrm) > 1e-12)
    ny = np.divide(my, nrm, out=np.zeros_like(my), where=np.abs(nrm) > 1e-12)

    gy_o, gx_o = np.gradient(go)
    gb = _align_shape(go, _gray(base))
    gy_b, gx_b = np.gradient(gb)
    do = np.abs(gx_o[valid] * nx[valid] + gy_o[valid] * ny[valid])
    db = np.abs(gx_b[valid] * nx[valid] + gy_b[valid] * ny[valid])
    if do.size == 0:
        return 1.0
    return _safe_ratio(do.mean(), db.mean(), 1.0)


def _largest_inscribed_square(core):
    """积分图找最大全 True 正方形，返回 (y, x, s)，s<64 返回 (None, None, 0)。"""
    ys, xs = np.where(core)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    sub = core[y0:y1, x0:x1]
    h, w = sub.shape
    z = (~sub).astype(np.int64)
    integ = np.zeros((h + 1, w + 1), np.int64)
    integ[1:, 1:] = z.cumsum(axis=0).cumsum(axis=1)
    for s in range(min(h, w), 63, -1):
        sums = (integ[s:, s:] - integ[:-s, s:] - integ[s:, :-s] + integ[:-s, :-s])
        yy, xx = np.where(sums == 0)
        if yy.size:
            return y0 + int(yy[0]), x0 + int(xx[0]), s
    return None, None, 0


def _dominant_period(gray_square):
    """2D FFT 径向功率谱主峰 -> 周期(px)；无主峰返回 None。"""
    a = np.asarray(gray_square, np.float64)
    h, w = a.shape
    n = min(h, w)
    if n < 64:
        return None
    a = a[(h - n) // 2:(h - n) // 2 + n, (w - n) // 2:(w - n) // 2 + n]
    a = a - a.mean()
    if not np.any(np.abs(a) > 1e-9):
        return None
    win = np.hanning(n)
    spec = np.abs(np.fft.fftshift(np.fft.fft2(a * win[:, None] * win[None, :]))) ** 2
    yy, xx = np.indices((n, n))
    rad = np.rint(np.hypot(yy - n / 2.0, xx - n / 2.0)).astype(np.int64)
    profile = np.bincount(rad.ravel(), weights=spec.ravel(), minlength=n)
    profile[:2] = 0.0                       # DC 与最低频（光照/大尺度渐变）不算主峰
    peak = float(profile.max())
    if peak <= _EPS:
        return None
    k = int(np.argmax(profile))
    rest = np.delete(profile, [i for i in (0, 1, k) if i < profile.size])
    med = float(np.median(rest)) if rest.size else 0.0
    if peak < max(4.0 * med, 1e-9 * float(spec.sum())):
        return None
    return n / float(k)


def scale_ratio(out, swatch, mask, expect_scale: float = 1.0) -> float:
    """core 内最大内接方形 vs swatch 的 FFT 主峰周期比 / expect_scale；无主峰返回 1.0。"""
    go = _gray(out)
    core = _core(mask, go.shape)
    y, x, s = _largest_inscribed_square(core)
    if y is None or s < 64:
        return 1.0
    p_out = _dominant_period(go[y:y + s, x:x + s])
    p_sw = _dominant_period(_gray(swatch))
    if p_out is None or p_sw is None:
        return 1.0
    try:
        es = float(expect_scale)
    except (TypeError, ValueError):
        raise ValueError("expect_scale must be a positive finite number")
    if not np.isfinite(es) or es <= 0:
        raise ValueError("expect_scale must be a positive finite number")
    return _safe_ratio(p_out / p_sw, es, 1.0)


# ---------------------------------------------------------------- 判定入口

def _baseline_value(baseline, key, default):
    if not isinstance(baseline, dict):
        return default
    return _finite(baseline.get(key, default), default)


def judge_color(out, base, mask, target_rgb, baseline: dict | None = None) -> dict:
    """色系页判定：相对基线（2σ）或绝对门槛。"""
    res = residual_rate(out, base, mask, target_rgb)
    p90 = de_p90(out, mask, target_rgb)
    dl = delta_l(out, mask, target_rgb)
    det = detail_ratio(out, base, mask)
    bs = boundary_step_score(out, base, mask)
    if isinstance(baseline, dict):
        br = _baseline_value(baseline, "residual", ABS_RESIDUAL)
        bp = _baseline_value(baseline, "dE_p90", ABS_DE_P90)
        improved = ((res <= br - 2.0 * SIGMA_RESIDUAL)
                    or (p90 <= bp - 2.0 * SIGMA_DE_P90))
        mode = "relative"
    else:
        improved = (res <= ABS_RESIDUAL) or (p90 <= ABS_DE_P90)
        mode = "absolute"
    ok = bool(improved and abs(dl) <= MAX_ABS_DL and det >= MIN_DETAIL)
    return {"residual": res, "dE_p90": p90, "dL": dl, "detail": det,
            "boundary_step": bs, "ok": ok, "mode": mode}


def judge_fabric(out, base, swatch, mask, expect_scale: float = 1.0,
                 baseline: dict | None = None) -> dict:
    """面料页判定：图案/接缝/尺度/硬边。"""
    det = detail_ratio(out, base, mask)
    seam = seam_continuity(out, mask)
    sr = scale_ratio(out, swatch, mask, expect_scale)
    bs = boundary_step_score(out, base, mask)
    if isinstance(baseline, dict):
        bd = _baseline_value(baseline, "detail", MIN_DETAIL)
        bc = _baseline_value(baseline, "seam_continuity", 0.30)
        improved = ((det >= bd - 2.0 * SIGMA_RESIDUAL)
                    or (seam >= bc + 2.0 * SIGMA_RESIDUAL))
        mode = "relative"
    else:
        improved = det >= MIN_DETAIL and seam >= 0.30
        mode = "absolute"
    ok = bool(improved and SCALE_TOL[0] <= sr <= SCALE_TOL[1]
              and bs <= MAX_BOUNDARY_STEP)
    return {"detail": det, "seam_continuity": seam, "scale_ratio": sr,
            "boundary_step": bs, "ok": ok, "mode": mode}


__all__ = [
    "SIGMA_RESIDUAL", "SIGMA_DE_P90", "SIGMA_DL",
    "rgb_to_lab", "delta_e_2000", "delta_e_selftest",
    "residual_rate", "residual_legacy", "de_p90", "delta_l",
    "detail_ratio", "seam_continuity", "boundary_step_score", "scale_ratio",
    "judge_color", "judge_fabric",
]
