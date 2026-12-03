#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
结构保持合成 —— 把「模型重打光结果」和「代码物理结构」合并成最终成片。

为什么必须有这一层：
    NARWHAL / nano-banana 是整图重绘，2K 输出会把 1~2px 的孔洞、织纹抹平。
    不管前面结构渲染多正确，只要让模型直接出成片，结构就丢了。
    所以最终图必须是受控合成：

        硬结构（孔洞、内衬、缝线）→ alpha 像素级接管，模型无权修改
        软结构（织纹、粒面、绒毛）→ 频带回注，抵消模型的涂抹
        颜色                      → LAB 对齐到代码渲染，锁死材质身份
        边界                      → 羽化回贴原图，禁止模型改轮廓

只依赖 numpy + PIL。
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageFilter

import render_local as _rl


# ---------------------------------------------------------------------------
# 基础
# ---------------------------------------------------------------------------
def _lum(a: np.ndarray) -> np.ndarray:
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    sigma = float(max(0.1, sigma))
    if a.ndim == 2:
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        return np.asarray(im.filter(ImageFilter.GaussianBlur(sigma))).astype(np.float32)
    return np.stack([_blur(a[..., i], sigma) for i in range(a.shape[2])], axis=-1)


def _resize(a: np.ndarray, w: int, h: int) -> np.ndarray:
    if a.ndim == 2:
        return np.asarray(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
                          .resize((w, h), Image.LANCZOS)).astype(np.float32)
    return np.stack([np.asarray(Image.fromarray(np.clip(a[..., i], 0, 255).astype(np.uint8))
                                .resize((w, h), Image.LANCZOS)).astype(np.float32)
                     for i in range(a.shape[2])], axis=-1)


def _erode01(m: np.ndarray, r: int) -> np.ndarray:
    im = Image.fromarray((m > 0.5).astype(np.uint8) * 255)
    return np.asarray(im.filter(ImageFilter.MinFilter(max(3, 2 * r + 1)))) > 127


def _dilate01(m: np.ndarray, r: int) -> np.ndarray:
    im = Image.fromarray((m > 0.5).astype(np.uint8) * 255)
    return np.asarray(im.filter(ImageFilter.MaxFilter(max(3, 2 * r + 1)))) > 127


def _feather_mask(m: np.ndarray, border_px: float = 2.2) -> np.ndarray:
    """
    构造羽化 alpha：mask 内部 = 1，外部 = 0，边界 border_px 内线性渐变。

    为什么不直接 blur(mask, sigma)：
        当 mask 只是 bbox 的一小部分（如中底是 164×865 矩形里的弧形窄带），
        sigma 不管多小，bbox 外的 0 都会大面积渗入 mask 内部（实测 alpha mean=0.47），
        把深色面料的孔心染亮。
    用"多次膨胀的距离"做渐变，保证 mask 内部强制 alpha=1.0。
    """
    m0 = m > 0.5
    if not m0.any():
        return np.zeros(m.shape, dtype=np.float32)
    if m0.all():
        return np.ones(m.shape, dtype=np.float32)

    # 离边界最近距离（以像素计）：对每一层 r 膨胀，记录新冒出来的像素
    h, w = m0.shape
    dist = np.full((h, w), 999.0, dtype=np.float32)
    dist[m0] = 0.0
    max_r = int(np.ceil(border_px)) + 2
    prev = m0
    for r in range(1, max_r + 1):
        cur = _dilate01(m0, r)
        newly = cur & (~prev)
        dist[newly] = r
        prev = cur

    # 向外也做（边界外的像素也赋值距离）
    # 内边界（mask 外、膨胀内）的距离用 r，做线性衰减
    # 0~border_px → 1.0~0.0
    a = np.clip(1.0 - dist / border_px, 0.0, 1.0)
    a = a.astype(np.float32)
    return a


def _hole_core(hole: np.ndarray, w: int, h: int, alpha: float = 0.55) -> np.ndarray:
    """
    取「孔心」掩码，缩到目标分辨率。

    必须在孔洞的**原始分辨率**上腐蚀：成片里孔只有 2~5px，先缩再腐蚀会把孔
    全部吃掉，指标就退化成 0（这是之前 hole_alive 只有 0.5 的真正原因）。
    自适应腐蚀到面积剩 ~40% 就停，保住孔心、去掉受光亮边。
    """
    hb = hole > float(alpha)
    area = float(hb.sum())
    if area < 8:
        return np.zeros((h, w), dtype=bool)
    core = hb
    for _ in range(3):
        er = _erode01(core.astype(np.float32), 1)
        if float(er.sum()) < area * 0.35:
            break
        core = er
    if core.shape != (h, w):
        im = Image.fromarray((core.astype(np.uint8) * 255))
        core = np.asarray(im.resize((w, h), Image.BILINEAR)).astype(np.float32) > 100
    return core


# ---------------------------------------------------------------------------
# LAB（颜色锁定用；不引入 skimage）
# ---------------------------------------------------------------------------
_M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                       [0.2126729, 0.7151522, 0.0721750],
                       [0.0193339, 0.1191920, 0.9503041]], dtype=np.float32)
_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)


def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb, 0, 255).astype(np.float32) / 255.0
    x = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    xyz = x @ _M_RGB2XYZ.T
    xyz = xyz / _WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    def inv(f):
        return np.where(f ** 3 > 0.008856, f ** 3, (f - 16.0 / 116.0) / 7.787)

    xyz = np.stack([inv(fx), inv(fy), inv(fz)], -1) * _WHITE
    rgb = xyz @ np.linalg.inv(_M_RGB2XYZ).T
    rgb = np.where(rgb > 0.0031308, 1.055 * np.power(np.clip(rgb, 0, None), 1 / 2.4) - 0.055,
                   rgb * 12.92)
    return np.clip(rgb * 255.0, 0, 255).astype(np.float32)


def _lab_match(src: np.ndarray, dst: np.ndarray, sel: np.ndarray) -> np.ndarray:
    """把 dst 在 sel 内的 LAB 均值/方差对齐到 src（Reinhard）。"""
    if not sel.any():
        return dst
    s = src[sel]
    d = dst[sel]
    s_mu, s_sd = s.mean(0), s.std(0) + 1e-6
    d_mu, d_sd = d.mean(0), d.std(0) + 1e-6
    out = (dst - d_mu) / d_sd * s_sd + s_mu
    return out


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def merge(
    model_out: Image.Image,
    struct_img: Image.Image,
    base: Image.Image,
    polygons: Iterable[Sequence[Sequence[float]]],
    info: dict,
    swatch: Image.Image | None = None,
    hf_mix: float = 0.85,
    hard_holes: bool = True,
    color_lock: bool = True,
) -> tuple[Image.Image, dict]:
    """
    model_out : 模型重打光后的整图（可能 2K，会被缩回原尺寸）
    struct_img: pbr_render 输出的结构图
    info      : pbr_render 返回的 info（用 info["_ctx"] 取 mask/hole）
    hf_mix    : 高频回注比例。1=完全用代码结构，0=完全用模型。网布建议 0.85~1.0
    """
    base = base.convert("RGB")
    W, H = base.size
    mask = _rl._rasterize(polygons, W, H)
    if not mask.any():
        return base, {"ok": False, "reason": "mask_empty"}
    x0, y0, x1, y1 = _rl._bbox_of(mask)
    bw, bh = x1 - x0, y1 - y0

    M = _resize(np.asarray(model_out.convert("RGB")).astype(np.float32), W, H)
    R = _resize(np.asarray(struct_img.convert("RGB")).astype(np.float32), W, H)
    B = np.asarray(base).astype(np.float32)

    mr = mask[y0:y1, x0:x1]
    Mr = M[y0:y1, x0:x1]
    Rr = R[y0:y1, x0:x1]

    # 孔洞 alpha：ctx 是渲染分辨率，缩到 base 的 bbox
    ctx = info.get("_ctx") or {}
    hole = ctx.get("hole")
    if hole is not None:
        hole = _resize(np.clip(hole, 0, 1) * 255.0, bw, bh) / 255.0
        hole = np.clip(hole, 0, 1)
    else:
        hole = np.zeros((bh, bw), dtype=np.float32)

    # ---- 软结构：频带回注 ----
    short = max(8, min(bw, bh))
    sigma = max(2.0, short / 90.0)
    lowM = _blur(Mr, sigma)
    lowR = _blur(Rr, sigma)
    highM = Mr - lowM
    highR = Rr - lowR
    w = float(np.clip(hf_mix, 0.0, 1.0))
    merged = lowM + (1.0 - w) * highM + w * highR

    # ---- 硬结构：孔洞像素完全由代码决定（软过渡，消除接缝） ----
    # 旧版硬切 hole>0.55 → 孔缘有 1px 断层。
    # 改为：hole 0.40~0.75 之间渐变（模型→代码），孔心完全用代码。
    if hard_holes and hole.max() > 0.01:
        w_h = np.clip((hole - 0.40) / 0.35, 0.0, 1.0)  # hole<0.4→0(模型), hole>0.75→1(代码)
        w3 = w_h[..., None]
        merged = merged * (1.0 - w3) + Rr * w3

    # ---- 颜色硬接管：模型只负责明暗/光影，颜色 (A/B) 全用代码渲染 ----
    # 为什么：nano-banana 会把网布这种深色材质"柔化"到鞋面整体色调
    # （实测暗蓝灰 → 浅米白，亮度漂移 +89）。LAB 对齐只能拉均值/方差，
    # 颜色通道硬接管是最稳的：模型的 L 保留（褶皱/光影都是模型重绘的亮点），
    # 但 A/B（色相对）强制来自 pbr_render 的渲染结果（纯色块、网布、皮革都锁死）。
    if color_lock:
        labM = rgb_to_lab(merged)
        labR = rgb_to_lab(Rr)
        # 代码 LAB 的 L 也做一次均值/方差对齐到模型的 L（保留模型明暗层次）
        # 但 A/B 完全用代码的（锁材质身份）
        panel = mr & (hole < 0.35)
        if int(panel.sum()) > 200:
            # L 通道：模型的 L，但缩放到代码 L 的均值/方差范围（避免模型把网布画太亮）
            lM, lR = labM[..., 0], labR[..., 0]
            muM, sdM = lM[panel].mean(), lM[panel].std() + 1e-6
            muR, sdR = lR[panel].mean(), lR[panel].std() + 1e-6
            lM_scaled = (lM - muM) / sdM * sdR + muR
            lM = 0.35 * lM + 0.65 * lM_scaled   # 35% 模型原始明暗 + 65% 代码均值约束
        # A/B 通道：强制用代码渲染的颜色
        labM[..., 1] = labR[..., 1]
        labM[..., 2] = labR[..., 2]
        merged = lab_to_rgb(labM)

    # ---- 回贴：只替换 mask 内，边界自适应羽化 ----
    # 旧版 border_px=2.2 对大图（1024+）几乎无过渡，边界生硬如贴纸。
    # 改为按 bbox 短边自适应：短边 3%，最小 5px。颜色差异大时过渡带更宽。
    out = B.copy()
    short_side = min(bw, bh)
    border_px = max(5.0, short_side * 0.035)
    a = _feather_mask(mr, border_px=border_px)
    # alpha 边缘再做 1px 高斯柔化，消除膨胀步进的锯齿
    a = np.asarray(Image.fromarray((a * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(1.0))).astype(np.float32) / 255.0
    a = np.clip(a, 0, 1)[..., None]
    reg = out[y0:y1, x0:x1]
    reg = reg * (1 - a) + np.clip(merged, 0, 255) * a
    out[y0:y1, x0:x1] = reg

    final = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    met = metrics(final, struct_img, base, polygons, hole, swatch,
                  hole_native=ctx.get("hole"))
    return final, met


# ---------------------------------------------------------------------------
# 质检指标
# ---------------------------------------------------------------------------
def metrics(final: Image.Image, struct_img: Image.Image, base: Image.Image,
            polygons, hole: np.ndarray, swatch: Image.Image | None = None,
            hole_native: np.ndarray | None = None) -> dict:
    """
    关键指标：
      hole_alive    孔心里是不是真的暗下去（模型抹平后这个值会掉）
      hole_contrast 孔心 vs 布面平均亮度差（越大越像真孔）
      hf_ratio      结构高频保留率（<0.7 = 被模型糊了）
      lab_dist      与代码渲染的 LAB 距离（材质身份/场景光是否漂移）
      swatch_chroma 只比色度的 swatch 距离（排除明暗影响）

    hole        : 已缩到成片 bbox 的孔洞 alpha
    hole_native : 渲染分辨率的孔洞 alpha（有就优先用它取孔心）
    """
    W, H = base.size
    mask = _rl._rasterize(polygons, W, H)
    x0, y0, x1, y1 = _rl._bbox_of(mask)
    bw, bh = x1 - x0, y1 - y0
    mr = mask[y0:y1, x0:x1]
    F = np.asarray(final.convert("RGB")).astype(np.float32)[y0:y1, x0:x1]
    R = np.asarray(struct_img.convert("RGB")).astype(np.float32)[y0:y1, x0:x1]
    L = _lum(F)

    out = {"ok": True}
    if hole is not None and hole.max() > 0.05:
        # 孔心：优先在渲染分辨率上取，再缩下来；必须和 mr 取交集——
        # hole（孔洞 alpha）在 bbox 内到处有（平铺出来的），_paste 只替换 mask 内像素，
        # mask 外保持原图，不相交的孔心会被原图亮度污染（7601 black 实测 core 有一半在 mask 外）。
        src = hole_native if hole_native is not None else hole
        core = _hole_core(src, bw, bh) & mr
        panel = mr & (hole < 0.25)
        if int(core.sum()) > 20 and int(panel.sum()) > 100:
            # 布面基准用整片均值而不是局部均值：
            # 孔距只有 11px 时，局部核必然把孔本身算进背景，差值会被吃掉。
            base_L = float(L[panel].mean())
            d = base_L - L[core]
            out["hole_alive"] = round(float((d > 5.0).mean()), 3)
            out["hole_contrast"] = round(float(d.mean()), 2)
            out["hole_core_px"] = int(core.sum())
        else:
            out["hole_alive"] = 0.0
            out["hole_contrast"] = 0.0
            out["hole_core_px"] = int(core.sum())

    # 高频保留：1.2px 高通
    def hp(a):
        return a - _blur(a, 1.2)

    sel = mr & (hole < 0.4) if hole is not None else mr
    if int(sel.sum()) > 100:
        hf_f = float(np.asarray(hp(_lum(F)))[sel].std())
        hf_r = float(np.asarray(hp(_lum(R)))[sel].std())
        out["hf_ratio"] = round(hf_f / (hf_r + 1e-6), 3)

    # 材质身份：与代码渲染比（同一套光，比 swatch 公平）；
    # 另给一个只比色度的 swatch 距离，排除明暗影响。
    if int(sel.sum()) > 100:
        lab_f = rgb_to_lab(F[sel]).mean(0)
        lab_r = rgb_to_lab(R[sel]).mean(0)
        out["lab_dist"] = round(float(np.linalg.norm(lab_f - lab_r)), 2)
        if swatch is not None:
            sw = np.asarray(swatch.convert("RGB").resize((32, 32), Image.LANCZOS)).astype(np.float32)
            lab_sw = rgb_to_lab(sw).reshape(-1, 3).mean(0)
            out["swatch_chroma"] = round(
                float(np.linalg.norm(lab_f[1:] - lab_sw[1:])), 2)

    return out
