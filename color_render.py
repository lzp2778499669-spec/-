#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
色系替换 · 物理换色引擎（decompose → dye → recompose）

为什么旧的 LAB 换色看起来像「糊上去」
------------------------------------
旧做法是：`L_new = L_色卡 + (L_原图 - 均值)`，也就是在 Lab 里做**加法**偏移。
对白鞋这种底子（原图 L≈230，纹理起伏只有两三个灰阶）来说，加法偏移把原本就
几乎没有的明暗细节原样搬过去 —— 换完之后色相对了，但**光影对比一点没变强**，
于是整块鞋面就是一片均匀色，正是用户说的「像把颜色糊了上去」。

物理上正确的做法是**乘法**：照片 ≈ 反照率(albedo) × 光照(shading) + 镜面(specular)。

  * 反照率换成色卡颜色（这是「颜色正确」的来源）；
  * 光照沿用原图/成片（这是「光影和立体感」的来源）；
  * 镜面高光是光源的反射，**不吃染料** —— 必须作为白色单独加回去。
    暗色皮革之所以还看得出亮脊和厚度，全靠这一项；少了它就是死黑一片。

乘法还顺带解决「同一色号在深色上对比更强」这件事：光照比不变，颜色越深，
换算到 Lab 后相对对比越大，和真实染色一致。

本模块只依赖 numpy + PIL，被三处调用：
  1) 效果图预览 / 送 AI 的 TARGET 锚点（光照源 = 原图）
  2) AI 成片的色感校准（光照源 = AI 成片，纹理源 = 原图）
  3) 平涂判定 guard（判断 AI 有没有把材质画平）
"""
from __future__ import annotations

import math

import numpy as np
from PIL import Image

__all__ = [
    "to_linear", "to_srgb_like", "recolor", "correct", "card_deviation",
    "surface_stats", "flatness", "shade_and_spec", "dye_ratio",
]

_M_RGB2XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
_M_RGB2XYZ_INV = np.linalg.inv(_M_RGB2XYZ)


# ---------------------------------------------------------------------------
# 色彩空间
# ---------------------------------------------------------------------------
def to_linear(u8: np.ndarray) -> np.ndarray:
    """sRGB(0..255) → 线性光(0..1)。所有物理运算必须在线性空间做。"""
    x = np.clip(u8, 0, 255).astype(np.float32) / 255.0
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def to_srgb_like(lin: np.ndarray) -> np.ndarray:
    """线性光(0..1) → sRGB(0..255)。"""
    x = np.clip(lin, 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.clip(s * 255.0, 0, 255).astype(np.float32)


def _lum(lin: np.ndarray) -> np.ndarray:
    return (0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2])


def rgb2lab(rgb01: np.ndarray) -> np.ndarray:
    xyz = rgb01 @ _M_RGB2XYZ.T / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([116.0 * f[..., 1] - 16.0,
                     500.0 * (f[..., 0] - f[..., 1]),
                     200.0 * (f[..., 1] - f[..., 2])], axis=-1).astype(np.float32)


def lab2rgb(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx, fz = fy + a / 500.0, fy - b / 200.0

    def inv(f):
        return np.where(f ** 3 > 0.008856, f ** 3, (f - 16.0 / 116.0) / 7.787)

    xyz = np.stack([inv(fx), inv(fy), inv(fz)], -1) * _WHITE
    return np.clip(xyz @ _M_RGB2XYZ_INV.T, 0.0, None)


# ---------------------------------------------------------------------------
# 快速高斯（三次 box 近似，纯 numpy，比 PIL 的 uint8 模糊精度高得多）
# ---------------------------------------------------------------------------
def _box1d(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """沿 axis 做一次 (2r+1) 均值滤波（用前缀和，O(n)，边界按 edge 延展）。"""
    if r < 1:
        return a
    n = a.shape[axis]
    r = int(min(r, max(1, n // 2 - 1)))
    if r < 1:
        return a
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r, r)
    p = np.pad(a, pad, mode="edge")
    c = np.cumsum(p, axis=axis, dtype=np.float32)
    zero_shape = list(c.shape)
    zero_shape[axis] = 1
    c = np.concatenate([np.zeros(zero_shape, np.float32), c], axis=axis)
    hi = [slice(None)] * a.ndim
    lo = [slice(None)] * a.ndim
    hi[axis] = slice(2 * r + 1, None)
    lo[axis] = slice(0, -(2 * r + 1))
    return (c[tuple(hi)] - c[tuple(lo)]) / float(2 * r + 1)


def _gauss(a: np.ndarray, sigma: float) -> np.ndarray:
    """近似高斯模糊（3 次 box），sigma<=0.3 时原样返回。"""
    if sigma is None or sigma <= 0.3:
        return a
    r = max(1, int(round(float(sigma) * 0.95)))
    out = a
    for _ in range(3):
        out = _box1d(out, r, 0)
        out = _box1d(out, r, 1)
    return out


# ---------------------------------------------------------------------------
# 表面分解：shading / specular
# ---------------------------------------------------------------------------
def shade_and_spec(lin: np.ndarray, mask: np.ndarray, spec_tight: float,
                   macro: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """把一块区域拆成 (shading, specular, macro_shading)。

    shading   = L / 中位数L            —— 相对光照，中调 = 1，乘法调制颜色
    specular  = 比「同尺度模糊」还亮出来的那部分 —— 镜面高光（不吃染料）
    macro     = 超大尺度光照          —— 曲率级别的明暗，用于宽反光 / 判断立体
    """
    L = _lum(lin)
    vals = L[mask]
    p50 = float(np.median(vals)) if vals.size else 0.5
    p50 = max(p50, 1e-3)
    shade = np.clip(L / p50, 0.02, 3.0)
    macro_s = np.clip(_gauss(L, macro) / p50, 0.02, 3.0)

    # 镜面：比局部模糊亮出来的尖峰。用相对量（除以中位数）保证深色图也能检到。
    blur = _gauss(L, max(1.0, spec_tight))
    k = 0.10 * p50 + 0.004
    spec = np.clip((L - blur) / k, 0.0, 1.0)
    spec = np.clip(_gauss(spec, 0.8) * 1.15, 0.0, 1.0)
    # 边缘抑制：拼缝、沟槽、部件轮廓处「一边亮一边暗」也会被上面的高频检成镜面，
    # 直接加白就会把每条缝都描成一道白线（画面像线稿）。真正的镜面出现在**光滑
    # 连续的凸面**上，梯度大说明是结构边，按梯度把它掐掉。
    gm = np.abs(np.diff(_gauss(L, 1.2), axis=1, append=L[:, -1:])) \
        + np.abs(np.diff(_gauss(L, 1.2), axis=0, append=L[-1:, :]))
    gm = np.clip(gm / (0.055 * p50 + 0.002), 0.0, 1.0)
    spec = spec * np.clip(1.0 - gm, 0.0, 1.0) ** 1.2
    spec[~mask] = 0.0
    return shade.astype(np.float32), spec.astype(np.float32), macro_s.astype(np.float32)


def _normals(L: np.ndarray, strength: float) -> np.ndarray:
    """由亮度梯度造法线（Sobel）。亮度≈高度，用来给微浮雕重新打光。"""
    Lb = _gauss(L, 1.0)
    gx = np.zeros_like(Lb)
    gy = np.zeros_like(Lb)
    gx[:, 1:-1] = (Lb[:, 2:] - Lb[:, :-2]) * 0.5
    gy[1:-1, :] = (Lb[2:, :] - Lb[:-2, :]) * 0.5
    s = float(strength) * 90.0
    nz = np.ones_like(Lb)
    n = np.stack([-gx * s, -gy * s, nz], axis=-1)
    n /= (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6)
    return n


# 固定棚拍光向：左上前方（与鞋类主图常用布光一致）
_LIGHT = np.array([-0.42, -0.55, 0.72], dtype=np.float32)
_LIGHT /= np.linalg.norm(_LIGHT)


def _inner_level(mask: np.ndarray, r: int) -> np.ndarray:
    """mask 内每像素到边界的距离（封顶 r），用于内缘接触阴影。"""
    lev = np.zeros(mask.shape, np.float32)
    cur = mask.copy()
    for i in range(1, int(r) + 1):
        nxt = cur & ~_dilate(~cur, 1)
        if not nxt.any():
            break
        lev[nxt] = float(i)
        cur = nxt
    return lev


def _dilate(mask: np.ndarray, r: int = 1) -> np.ndarray:
    out = mask.copy()
    for d in range(1, int(r) + 1):
        out[d:, :] |= mask[:-d, :]
        out[:-d, :] |= mask[d:, :]
        out[:, d:] |= mask[:, :-d]
        out[:, :-d] |= mask[:, d:]
    return out


def _feather(mask: np.ndarray, r: int) -> np.ndarray:
    """柔和 alpha：外扩 r/2 再模糊，过渡带约 2r 宽。"""
    if r <= 0:
        return mask.astype(np.float32)
    d = _dilate(mask, max(1, int(r // 2)))
    a = _gauss(d.astype(np.float32), max(0.8, r * 0.5))
    return np.clip(a, 0.0, 1.0)


# ---------------------------------------------------------------------------
# 主渲染
# ---------------------------------------------------------------------------
def dye_ratio(card_lin: np.ndarray, shade: np.ndarray, preset: dict,
              macro: np.ndarray, spec: np.ndarray, L: np.ndarray,
              strand: np.ndarray | None = None,
              detail: np.ndarray | None = None) -> np.ndarray:
    """把色卡颜色「染」到这块表面上，返回线性光 RGB（H,W,3）。

    out = 反照率 × (光照^gamma + 环境) + 白色镜面 + 宽反光(染色) + 微浮雕重打光
    """
    g = float(preset.get("gamma", 1.0))
    shade_g = np.power(np.clip(shade, 0.02, 3.0), g)
    # 环境光：暗部不能掉到纯黑，否则暗色皮革看着像破洞
    amb = 0.05

    out = card_lin * (shade_g + amb)[..., None]

    # 镜面高光：白色 + 一点点本体色（橡胶这类高光会被本体染色）
    tint = float(np.clip(preset.get("spec_tint", 0.0), 0.0, 1.0))
    spec_amt = spec * float(preset.get("spec_keep", 0.0)) * float(preset.get("spec_gain", 1.0))
    white = np.ones(3, np.float32)
    spec_col = white * (1.0 - tint) + card_lin * tint
    out = out + spec_col * spec_amt[..., None]

    # 宽反光：曲面级别的柔和反射。深色下「看得出是立体的」主要靠它。
    sheen = float(preset.get("sheen", 0.0))
    if sheen > 0:
        s = np.clip((macro - 1.02) / 0.55, 0.0, 1.0) ** 1.6
        out = out + (white * (1.0 - tint * 0.5) + card_lin * tint * 0.5) * (s * sheen * 0.35)[..., None]

    # 微浮雕：用亮度梯度当法线，按固定光向重打光（皮革粒面/线圈/毛丝都吃这一项）
    relief = float(preset.get("relief", 0.0))
    if relief > 0:
        n = _normals(L, 1.0)
        ndl = (n[..., 0] * _LIGHT[0] + n[..., 1] * _LIGHT[1] + n[..., 2] * _LIGHT[2])
        # tanh 压缩：强结构边（拼缝）不再被放大成一条亮/暗刻线，弱纹理照样能被抬起来
        d = np.tanh(np.clip(ndl - 0.72, -0.6, 0.6) * 2.2) * 0.45
        out = out * (1.0 + relief * 0.60 * d)[..., None]

    # 绒毛：丝状噪声（方向不一、成簇），只在毛皮类开启
    if strand is not None:
        amp = float(preset.get("strand", 0.0))
        if amp > 0:
            out = out * (1.0 + amp * 0.30 * strand)[..., None]

    # 细节捐赠：AI 把纹理画糊了时，用原图的高频细节补回来
    if detail is not None:
        out = out * (1.0 + detail)[..., None]

    return np.clip(out, 0.0, 4.0).astype(np.float32)


def _chroma_shape(lab: np.ndarray, shade: np.ndarray, preset: dict,
                  mask: np.ndarray) -> np.ndarray:
    """按光照分层调彩度：暗部积色更艳，亮部被冲淡，阴影偏冷/偏暖。"""
    a, b = lab[..., 1], lab[..., 2]
    t = np.clip(shade, 0.15, 1.8)
    shadow = np.clip(1.0 - t, 0.0, 1.0)
    high = np.clip(t - 1.0, 0.0, 0.8)
    c = (1.0 + float(preset.get("shadow_sat", 0.0)) * shadow
         - float(preset.get("high_sat", 0.0)) * high)
    lab[..., 1] = a * c
    lab[..., 2] = b * c + float(preset.get("warm", 0.0)) * shadow
    return lab


def _match_light(lab: np.ndarray, card_lab: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """曝光对齐：只平移 L，不动对比。

    乘法换色之后，镜面 + 宽反光会整体抬亮，深色卡出来比色卡本身亮一档
    （视觉上就是「发灰、发粉、塑料感」）。这里把区域平均明度拉回色卡，
    对比关系（亮脊 / 暗缝 / 高光层次）原样保留。
    """
    if not mask.any():
        return lab
    lm = float(lab[..., 0][mask].mean())
    lc = float(card_lab[..., 0][mask].mean())
    lab[..., 0] = np.clip(lab[..., 0] + float(np.clip(lc - lm, -12.0, 12.0)), 2.0, 99.0)
    return lab


def _match_chroma(lab: np.ndarray, card_lab: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """把区域平均彩度对齐到色卡。只动 a/b，不动 L —— 光影是物理算出来的，不能被拉平。"""
    if not mask.any():
        return lab
    a, b = lab[..., 1], lab[..., 2]
    ca, cb = card_lab[..., 1], card_lab[..., 2]
    cm = float(np.hypot(a[mask], b[mask]).mean())
    cc = float(np.hypot(ca[mask], cb[mask]).mean())
    if cm < 1e-3 or cc < 1e-3:
        return lab
    k = float(np.clip(cc / cm, 0.60, 1.55))
    lab[..., 1] = a * k
    lab[..., 2] = b * k
    return lab


def _strand_noise(h: int, w: int, seed: int) -> np.ndarray:
    """各向异性丝状噪声（-1~1）：不同方向拉长的两组噪声按低频场混合。"""
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)

    def _up(rows: float, cols: float) -> np.ndarray:
        r, c = max(2, int(rows)), max(2, int(cols))
        a = rng.standard_normal((r, c)).astype(np.float32)
        a = np.clip(128 + a * 26.0, 0, 255).astype(np.uint8)
        return np.asarray(Image.fromarray(a).resize((w, h), Image.BICUBIC),
                          dtype=np.float32)

    v = _up(h / 9.0, w / 1.6)
    hz = _up(h / 1.6, w / 9.0)
    sel = _up(h / 14.0, w / 14.0)
    sel = (sel - sel.min()) / (float(np.ptp(sel)) + 1e-6)
    out = v * sel + hz * (1.0 - sel)
    return ((out - out.mean()) / (float(out.std()) + 1e-6)).astype(np.float32)


def recolor(shading_src: Image.Image, items: list[dict],
            detail_src: Image.Image | None = None,
            tex: float = 1.0) -> tuple[Image.Image, dict]:
    """逐组物理换色。

    items 每项：
      mask     bool ndarray (H,W)   该组选区
      card     PIL.Image RGB        色卡（会缩放到该组 bbox 铺满）
      preset   dict                 color_material.preset_for() 的结果
      seed     int                  绒毛噪声种子（可选）
      shade_mix float               0~1，光照取自原图的比例（成片校准用）
      detail_mix float              0~1，高频细节取自原图的强度（成片校准用）

    返回 (成片, meta)
    """
    W, H = shading_src.size
    src = np.asarray(shading_src.convert("RGB"))
    src_lin = to_linear(src)
    out_lin = src_lin.copy()
    det_lin = None
    if detail_src is not None:
        if detail_src.size != (W, H):
            detail_src = detail_src.resize((W, H), Image.LANCZOS)
        det_lin = to_linear(np.asarray(detail_src.convert("RGB")))

    meta = {"groups": [], "size": [W, H]}
    for it in items:
        mask = it.get("mask")
        if mask is None or not np.any(mask):
            continue
        mask = mask.astype(bool)
        card = it.get("card")
        if card is None:
            continue
        preset = it.get("preset") or {}
        ys, xs = np.where(mask)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        if bw < 2 or bh < 2:
            continue
        scale = max(1.0, min(W, H) / 2048.0)
        feather = int(max(2, min(12, round(min(W, H) * 0.004))))
        pad = feather + 4
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(W, x1 + pad), min(H, y1 + pad)

        sub = mask[cy0:cy1, cx0:cx1]
        lin = src_lin[cy0:cy1, cx0:cx1]
        card_rgb = card.convert("RGB").resize((bw, bh), Image.LANCZOS)
        card_arr = np.pad(np.asarray(card_rgb, dtype=np.float32),
                          ((y0 - cy0, cy1 - y1), (x0 - cx0, cx1 - x1), (0, 0)),
                          mode="edge")
        card_lin = to_linear(card_arr)

        # 光照 / 镜面：默认全部来自 shading_src；成片校准时可混入原图
        macro_sig = float(np.clip(min(W, H) * 0.012, 6.0, 44.0)) * max(1.0, scale * 0.7)
        shade, spec, macro = shade_and_spec(
            lin, sub, float(preset.get("spec_tight", 2.0)) * scale, macro_sig)
        mix = float(np.clip(it.get("shade_mix", 0.0), 0.0, 1.0))
        if mix > 0 and det_lin is not None:
            dsub = det_lin[cy0:cy1, cx0:cx1]
            shade_o, spec_o, macro_o = shade_and_spec(
                dsub, sub, float(preset.get("spec_tight", 2.0)) * scale, macro_sig)
            shade = shade * (1.0 - mix) + shade_o * mix
            spec = spec * (1.0 - mix) + spec_o * mix
            macro = macro * (1.0 - mix) + macro_o * mix

        detail = None
        dmix = float(np.clip(it.get("detail_mix", 0.0), 0.0, 1.0)) * float(tex)
        if dmix > 0 and det_lin is not None:
            Ld = _lum(det_lin[cy0:cy1, cx0:cx1])
            p50d = float(np.median(Ld[sub])) if sub.any() else 0.5
            detail = np.clip((Ld - _gauss(Ld, 1.4)) / max(p50d, 1e-3), -0.6, 0.6) * dmix

        strand = None
        if float(preset.get("strand", 0.0)) > 0:
            strand = _strand_noise(sub.shape[0], sub.shape[1], int(it.get("seed", 1)))

        L = _lum(lin)
        rgb_lin = dye_ratio(card_lin, shade, preset, macro, spec, L,
                            strand=strand, detail=detail)

        # 内缘接触阴影：部件是有厚度的，边界内侧一圈必然更暗
        ao_r = int(round(float(preset.get("edge_ao", 0)) * scale))
        if ao_r > 0:
            lev = _inner_level(sub, ao_r) / float(ao_r)
            rgb_lin = rgb_lin * (1.0 - 0.34 * lev[..., None])

        # Lab 层：彩度分层 + 色度散射 + 对齐色卡彩度
        lab = rgb2lab(np.clip(rgb_lin, 0, 1))
        lab = _chroma_shape(lab, shade, preset, sub)
        scat = float(preset.get("chroma_scat", 0.0)) * scale
        if scat > 0.2:
            lab[..., 1] = _gauss(lab[..., 1], scat)
            lab[..., 2] = _gauss(lab[..., 2], scat)
        lab = _match_chroma(lab, rgb2lab(np.clip(card_lin, 0, 1)), sub)
        lab = _match_light(lab, rgb2lab(np.clip(card_lin, 0, 1)), sub)

        rgb_lin = lab2rgb(lab)

        # 过渡带 alpha：外扩再模糊，约 2*feather 宽；strength 让「轻微修正」可以只上
        # 一部分强度（AI 本来就画得好时不该被整块重算掉）
        alpha = _feather(sub, feather)[..., None] * float(
            np.clip(it.get("strength", 1.0), 0.0, 1.0))
        if not np.any(alpha):
            continue
        cur = out_lin[cy0:cy1, cx0:cx1]
        out_lin[cy0:cy1, cx0:cx1] = cur * (1.0 - alpha) + rgb_lin * alpha

        meta["groups"].append({
            "class": preset.get("class"),
            "class_cn": preset.get("class_cn"),
            "bbox": [x0, y0, x1, y1],
            "px": int(mask.sum()),
            "spec_mean": round(float(spec[sub].mean()), 3) if sub.any() else 0.0,
            "shade_p10": round(float(np.percentile(shade[sub], 10)), 3) if sub.any() else 1.0,
        })

    out = to_srgb_like(np.clip(out_lin, 0, 1))
    return Image.fromarray(np.uint8(out)), meta


# ---------------------------------------------------------------------------
# 平涂检测（给 AI 成片做保险丝）
# ---------------------------------------------------------------------------
def correct(img: Image.Image, base: Image.Image, items: list[dict]) -> tuple[Image.Image, dict]:
    """在 AI 成片上做「只修该修的」校正，不动它的结构与光影。

    和 recolor() 的分工：
      recolor()  —— 不给 AI 时（效果图预览 / 送 AI 的 TARGET 锚点）的完整物理换色；
      correct()  —— AI 已经出了成片时，只补它做坏的那部分。

    为什么不能对 AI 成片直接 recolor：AI 自己会判断「这块是白色包边/网眼/鞋舌，
    不该跟着染」，而整块重染会把它们一起染掉 —— 实测整鞋面会蒙上一层蓝色薄雾，
    白网眼变蓝、缝线糊掉。所以这里只做两件事：

      1) 色度归位：把该组的平均 a*/b* 平移到色卡的 a*/b*，逐像素的偏差按比例
         缩放（保留 AI 自己的明暗/高光和色相变化），L* 一律不动；
      2) 细节回注：AI 把材质画糊了，就把原图的高频细节按强度加回 L*。

    每组带 strength_color / strength_detail（0~1），为 0 就完全不动。
    """
    W, H = img.size
    if base.size != (W, H):
        base = base.resize((W, H), Image.LANCZOS)
    src_lin = to_linear(np.asarray(img.convert("RGB")))
    lab = rgb2lab(src_lin)
    out = lab.copy()
    base_lab = rgb2lab(to_linear(np.asarray(base.convert("RGB"))))
    base_L = base_lab[..., 0]
    detail_full = base_L - _gauss(base_L, 1.4)
    meta = {"groups": []}
    # 选区会重叠（整鞋面的 mask 天然包含网布/品牌标/鞋带那几块）。为了让「小块」
    # 不被「大块」的统计带偏，按面积从大到小处理，且每组算统计量时排除被其他组
    # 覆盖的像素 —— 否则整鞋面的彩度会污染网布、品牌标各自的目标值。
    areas = [int(np.sum(m)) if m is not None else 0 for m in (it.get("mask") for it in items)]
    order = sorted(range(len(items)), key=lambda i: -areas[i])
    all_masks = [it.get("mask") for it in items]

    for oi in order:
        it = items[oi]
        mask = it.get("mask")
        if mask is None or not np.any(mask):
            continue
        mask = mask.astype(bool)
        card = it.get("card")
        if card is None:
            continue
        wc = float(np.clip(it.get("strength_color", 0.0), 0.0, 1.0))
        wd = float(np.clip(it.get("strength_detail", 0.0), 0.0, 1.0))
        wl = float(np.clip(it.get("strength_light", 0.0), 0.0, 1.0))
        if wc <= 0.01 and wd <= 0.01 and wl <= 0.01:
            continue
        ys, xs = np.where(mask)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        if bw < 2 or bh < 2:
            continue
        feather = int(max(2, min(12, round(min(W, H) * 0.004))))
        pad = feather + 4
        cx0, cy0 = max(0, x0 - pad), max(0, y0 - pad)
        cx1, cy1 = min(W, x1 + pad), min(H, y1 + pad)
        sub = mask[cy0:cy1, cx0:cx1]
        # 统计用：排除「比本组更大」的其他组像素。整鞋面的 mask 天然包含网布/
        # 品牌标那几块，不排除就会用整鞋面的颜色去判网布「该不该修正」；反过来
        # 小块的统计必须用自己的全部像素，所以只排除更大的组。
        others = np.zeros_like(mask)
        for j, om in enumerate(all_masks):
            if j == oi or om is None or areas[j] <= areas[oi]:
                continue
            others |= om.astype(bool)
        stat = sub & ~others[cy0:cy1, cx0:cx1]
        if not stat.any():
            stat = sub

        card_img = card.convert("RGB").resize((bw, bh), Image.LANCZOS)
        card_lab = rgb2lab(to_linear(np.asarray(
            np.pad(np.asarray(card_img, np.float32),
                   ((y0 - cy0, cy1 - y1), (x0 - cx0, cx1 - x1), (0, 0)), mode="edge"))))

        alpha = _feather(sub, feather)[..., None]
        region = out[cy0:cy1, cx0:cx1]

        if wc > 0:
            a, b = region[..., 1], region[..., 2]
            ca, cb = card_lab[..., 1], card_lab[..., 2]
            c_ai = float(np.hypot(a[stat], b[stat]).mean())
            c_cd = float(np.hypot(ca[stat], cb[stat]).mean())
            c_cap = float(np.percentile(np.hypot(ca[stat], cb[stat]), 95)) * 1.15 + 1.0
            # G6 补丁（reports/chroma-diagnosis.md §5）：彩度归位空转的根因是
            # 只按彩度比值缩放 a/b、完全不旋转色相。旧行为（c_cd<=0.8 强制 k=1、
            # 不旋转）由 color_chroma_fix=False 保留，供 A/B。
            chroma_fix = bool(it.get("color_chroma_fix", False))
            if chroma_fix:
                k = float(np.clip(c_cd / max(c_ai, 1.5), 0.35, 2.6))
            else:
                k = float(np.clip(c_cd / max(c_ai, 1.5), 0.75, 2.6)) if c_cd > 0.8 else 1.0
            C = np.hypot(a, b)
            scale = np.where(C > 1e-3, np.minimum(C * k, c_cap) / np.maximum(C, 1e-3), 1.0)
            mix = alpha[..., 0] * wc

            rotated = False
            if chroma_fix and c_ai >= 2.0 and c_cd >= 2.0:
                # 保彩度色相旋转：整组旋同一角度，渐变两端相对色相结构不塌。
                ma, mb = float(a[stat].mean()), float(b[stat].mean())
                mca, mcb = float(ca[stat].mean()), float(cb[stat].mean())
                dth = float((np.arctan2(mcb, mca) - np.arctan2(mb, ma) + np.pi)
                            % (2 * np.pi) - np.pi)
                dth = float(np.clip(dth, -np.pi / 2, np.pi / 2))
                if abs(dth) > np.radians(10.0):
                    th = dth * mix
                    cs, sn = np.cos(th), np.sin(th)
                    ra, rb = a * cs - b * sn, a * sn + b * cs
                    C2 = np.hypot(ra, rb)
                    sc2 = np.where(C2 > 1e-3,
                                   np.minimum(C2 * k, c_cap) / np.maximum(C2, 1e-3), 1.0)
                    region[..., 1] = ra * (1.0 + (sc2 - 1.0) * mix)
                    region[..., 2] = rb * (1.0 + (sc2 - 1.0) * mix)
                    rotated = True
            if not rotated:
                region[..., 1] = a * (1.0 + (scale - 1.0) * mix)
                region[..., 2] = b * (1.0 + (scale - 1.0) * mix)

        # 明度整体归位：色卡比成片亮/暗一大截时（网布被染成深蓝、深色被提亮成
        # 粉彩）只靠彩度救不回来。这里做 L* 的**平移**而不是乘法 —— 平移不改
        # 对比关系，不会像整块重染那样糊上一层雾。
        wl = float(np.clip(it.get("strength_light", 0.0), 0.0, 1.0))
        if wl > 0:
            dL = float(card_lab[..., 0][stat].mean() - region[..., 0][stat].mean())
            dL = float(np.clip(dL, -30.0, 30.0)) * wl
            region[..., 0] = np.clip(region[..., 0] + dL * alpha[..., 0], 1.0, 99.5)

        if wd > 0:
            d = detail_full[cy0:cy1, cx0:cx1] * wd
            region[..., 0] = np.clip(region[..., 0] + d * alpha[..., 0], 1.0, 99.5)

        out[cy0:cy1, cx0:cx1] = region
        meta["groups"].append({"bbox": [x0, y0, x1, y1],
                               "wc": round(wc, 2), "wl": round(wl, 2), "wd": round(wd, 2)})

    rgb = to_srgb_like(np.clip(lab2rgb(out), 0, 1))
    return Image.fromarray(np.uint8(rgb)), meta


def surface_stats(img: Image.Image, mask: np.ndarray) -> dict:
    """量一块表面「有多少细节 / 多少镜面 / 多少明暗幅度」。

    全部在 **L*（感知明度）** 上量，不用线性光：线性光会低估深色的细节
    （同一套明暗，反照率越低线性差越小），拿它比较 AI 与原图会把正常的深色
    成片误判成「被画平了」。只看选区内部，并把边界内缩几像素，避免部件轮廓
    的强边把统计拉高。
    """
    a = np.asarray(img.convert("RGB"))
    L = rgb2lab(to_linear(a))[..., 0] / 100.0
    m = mask.astype(bool)
    if m.sum() < 64:
        return {"grad": 0.0, "spec": 0.0, "rel": 0.0}
    inner = m & ~_dilate(~m, 3)
    if inner.sum() < 32:
        inner = m
    Lb = _gauss(L, 1.2)
    gx = np.abs(np.diff(Lb, axis=1, append=Lb[:, -1:]))
    gy = np.abs(np.diff(Lb, axis=0, append=Lb[-1:, :]))
    grad = float((gx + gy)[inner].mean())
    blur = _gauss(L, 2.0)
    spec = float(np.clip((L - blur) / (0.10 * float(np.median(L[inner])) + 0.01), 0, 1)[inner].mean())
    v = L[inner]
    rel = float(v.std() / (v.mean() + 1e-6))
    return {"grad": grad, "spec": spec, "rel": rel}


def card_stats(ai: Image.Image, card: Image.Image, mask: np.ndarray) -> dict:
    """AI 成片在该组 vs 色卡：ΔE76 / 明度差 dL / 彩度差 dC。

    三个量各管一种毛病：
      dE —— 整体染歪了多少（色相漂移、明暗全跑偏）
      dL —— 明暗整体跑偏多少（浅色被染成深色、深色被提亮成粉彩）
      dC —— 彩度差（被冲淡成粉彩 / 被染过艳）
    偏差小就完全不动 AI 成片（它自己的光影更好）。
    """
    m = mask.astype(bool)
    if m.sum() < 64:
        return {"dE": 0.0, "dL": 0.0, "dC": 0.0, "L_ai": 0.0, "L_card": 0.0}
    ys, xs = np.where(m)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    sub = m[y0:y1, x0:x1]
    try:
        c = card.convert("RGB").resize((x1 - x0, y1 - y0), Image.LANCZOS)
        lc = rgb2lab(to_linear(np.asarray(c, np.float32))[sub])
        la = rgb2lab(to_linear(np.asarray(ai.convert("RGB"))[m].astype(np.float32)))
        mc, ma = lc.mean(0), la.mean(0)
        d = mc - ma
        return {"dE": round(float(np.sqrt(float((d ** 2).sum()))), 1),
                "dL": round(float(d[0]), 1),
                "dC": round(float(np.hypot(mc[1], mc[2]) - np.hypot(ma[1], ma[2])), 1),
                "L_ai": round(float(ma[0]), 1), "L_card": round(float(mc[0]), 1)}
    except Exception:                                          # noqa: BLE001
        return {"dE": 0.0, "dL": 0.0, "dC": 0.0, "L_ai": 0.0, "L_card": 0.0}


def card_deviation(ai: Image.Image, card: Image.Image, mask: np.ndarray) -> float:
    """只要 ΔE 的简版接口。"""
    return float(card_stats(ai, card, mask)["dE"])


def flatness(ai: Image.Image, base: Image.Image, mask: np.ndarray,
             preset: dict) -> dict:
    """AI 成片 vs 原图：这一组被画平了吗？

    返回 {"flat": bool, "grad_ratio", "spec_ratio", "rel_ratio", "mix"}
      mix = 建议从原图借回多少光照/细节（0 = AI 很好，1 = 完全平涂）
    """
    sa = surface_stats(ai, mask)
    sb = surface_stats(base, mask)
    gr = sa["grad"] / (sb["grad"] + 1e-6)
    sr = sa["spec"] / (sb["spec"] + 1e-6)
    rr = sa["rel"] / (sb["rel"] + 1e-6)
    need_g = float(np.clip(preset.get("flat_grad", 0.55), 0.1, 2.0))
    need_s = float(np.clip(preset.get("flat_spec", 0.45), 0.05, 2.0))
    worst = min(gr / need_g, sr / need_s, rr * 1.6)
    mix = float(np.clip((0.85 - worst) / 0.55, 0.0, 1.0))
    return {"flat": bool(mix >= 0.35), "grad_ratio": round(gr, 2),
            "spec_ratio": round(sr, 2), "rel_ratio": round(rr, 2),
            "mix": round(mix, 2)}
