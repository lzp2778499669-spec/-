#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
物理结构渲染 —— 把「材质包」按鞋面几何渲染成图2（而不是平铺贴图）。

设计前提（实测结论）：
    通用图像模型（NARWHAL / nano-banana）没有透射、厚度、BRDF 的概念，
    它画不出「物理穿透的孔」，只会画「像孔的图案」。所以结构必须由代码生成：
        孔洞   = alpha 切割 + 内衬层 + 视差 + 孔缘厚度
        织纹   = height 扰动法线
        光影   = 法线 × 估计光向 + 原图褶皱（几何，不是材质）
    模型只负责把这张「物理正确的图2」重打光、融合成照片。

核心区别于 render_local（旧路径）：
    旧：平铺面料 × 原图亮度比  → 贴图
    新：albedo × (N·L) + spec + 孔洞透射  → 换材质
    旧路径把「贴图扭曲」当曲面，新路径**不扭曲贴图**，曲面交给法线 ——
    图案几何天然不变形，同时又能包住鞋面。

只依赖 numpy + PIL。
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageFilter

import render_local as _rl

# 默认目标孔距（输出像素）。孔距太小（<6px）在 2K 重绘里必被抹平，
# 太大又不像网布。9~12px 是实测比较稳的区间。
TARGET_PITCH_PX = 11.0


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


def _blur01(m: np.ndarray, sigma: float) -> np.ndarray:
    return _blur(m.astype(np.float32) * 255.0, sigma) / 255.0


def _resize_arr(a: np.ndarray, w: int, h: int) -> np.ndarray:
    """对 HxW 或 HxWxC float 数组做双线性缩放。"""
    w, h = max(1, int(w)), max(1, int(h))
    if a.ndim == 2:
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        return np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)
    ch = [np.asarray(Image.fromarray(np.clip(a[..., i], 0, 255).astype(np.uint8))
                     .resize((w, h), Image.LANCZOS)).astype(np.float32)
          for i in range(a.shape[2])]
    return np.stack(ch, axis=-1)


def _bilerp(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    h, w = arr.shape[:2]
    xs = np.clip(xs, 0, w - 1.001)
    ys = np.clip(ys, 0, h - 1.001)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (xs - x0)[..., None]
    fy = (ys - y0)[..., None]
    top = arr[y0, x0] * (1 - fx) + arr[y0, x1] * fx
    bot = arr[y1, x0] * (1 - fx) + arr[y1, x1] * fx
    return top * (1 - fy) + bot * fy


# ---------------------------------------------------------------------------
# 平铺（支持镜像；孔洞无方向性，镜像可无缝）
# ---------------------------------------------------------------------------
def _tile2d(arr: np.ndarray, fw: int, fh: int, ox: float, oy: float,
            x0: int, y0: int, x1: int, y1: int, mirror: bool = True) -> np.ndarray:
    fw, fh = max(1, int(round(fw))), max(1, int(round(fh)))
    tile = _resize_arr(arr, fw, fh)
    if tile.ndim == 2:
        tile = tile[..., None]
    w, h = x1 - x0, y1 - y0
    canvas = np.zeros((max(1, h), max(1, w), tile.shape[2]), dtype=np.float32)

    sx = ox + np.floor((x0 - ox) / fw) * fw
    sy = oy + np.floor((y0 - oy) / fh) * fh
    iy = 0
    y = sy
    while y < y1:
        ix = 0
        x = sx
        while x < x1:
            t = tile
            if mirror:
                if iy % 2:
                    t = t[::-1]
                if ix % 2:
                    t = t[:, ::-1]
            dx0 = int(round(x - x0))
            dy0 = int(round(y - y0))
            sxx = max(0, -dx0)
            syy = max(0, -dy0)
            dx0 = max(0, dx0)
            dy0 = max(0, dy0)
            ww = min(t.shape[1] - sxx, canvas.shape[1] - dx0)
            hh = min(t.shape[0] - syy, canvas.shape[0] - dy0)
            if ww > 0 and hh > 0:
                canvas[dy0:dy0 + hh, dx0:dx0 + ww] = t[syy:syy + hh, sxx:sxx + ww]
            x += fw
            ix += 1
        y += fh
        iy += 1
    return canvas[..., 0] if canvas.shape[2] == 1 else canvas


def _tile_rot(arr: np.ndarray, fw: int, fh: int, ox: float, oy: float,
              x0: int, y0: int, x1: int, y1: int, rot: float,
              mirror: bool = True) -> np.ndarray:
    """旋转平铺：铺一块带余量的画布，绕 (ox,oy) 旋转后裁回 bbox。"""
    if abs(rot) < 0.5:
        return _tile2d(arr, fw, fh, ox, oy, x0, y0, x1, y1, mirror)
    pad = int(np.hypot(x1 - x0, y1 - y0)) + max(fw, fh) + 8
    big = _tile2d(arr, fw, fh, ox, oy, x0 - pad, y0 - pad, x1 + pad, y1 + pad, mirror)
    if big.ndim == 2:
        im = Image.fromarray(np.clip(big, 0, 255).astype(np.uint8))
        im = im.rotate(-rot, center=(ox - (x0 - pad), oy - (y0 - pad)),
                       resample=Image.BICUBIC)
        return np.asarray(im.crop((pad, pad, pad + (x1 - x0), pad + (y1 - y0)))).astype(np.float32)
    ch = []
    for i in range(big.shape[2]):
        im = Image.fromarray(np.clip(big[..., i], 0, 255).astype(np.uint8))
        im = im.rotate(-rot, center=(ox - (x0 - pad), oy - (y0 - pad)),
                       resample=Image.BICUBIC)
        ch.append(np.asarray(im.crop((pad, pad, pad + (x1 - x0), pad + (y1 - y0)))).astype(np.float32))
    return np.stack(ch, axis=-1)


# ---------------------------------------------------------------------------
# 几何：伪法线 + 光照估计
# ---------------------------------------------------------------------------
def _pseudo_normal(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    从轮廓 + 低频明暗估伪法线（纯 numpy，无需深度模型）。

    n_z ∝ sqrt(blur(mask))：区域内部接近正对镜头，靠近轮廓处向外倾斜
    （这就是「布包住圆弧」的观感）；再叠一点低频明暗当作起伏。
    拿得到单目深度/法线模型时，这里直接换成真实法线即可，接口不变。
    """
    h, w = mask.shape
    short = max(8, min(h, w))
    m = mask.astype(np.float32)
    hgt = _blur01(m, max(3.0, short / 9.0))
    hgt = hgt / max(1e-6, float(hgt.max()))

    L = _lum(crop)
    Lb = _blur(L, max(4.0, short / 14.0))
    bump = (L - Lb) / (float((L - Lb).std()) + 1e-6)
    hgt = np.clip(hgt + 0.16 * np.clip(bump, -1.5, 1.5), 0.0, 1.0)

    gy, gx = np.gradient(hgt)
    nz = np.power(np.clip(hgt, 0, 1), 0.85) + 0.12
    n = np.stack([-gx * 3.2, -gy * 3.2, nz], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
    return n.astype(np.float32)


def _estimate_light(crop: np.ndarray, mask: np.ndarray, n: np.ndarray) -> np.ndarray:
    """
    用区域内「低频亮度 ≈ N·L」最小二乘解光向 L。
    不猜光向：新材质的高光方向必须和原图一致，否则一眼假。
    """
    m = mask
    if int(m.sum()) < 50:
        return np.array([-0.25, -0.35, 0.90], dtype=np.float32)
    L = _lum(crop)
    Lb = _blur(L, max(6.0, min(m.shape) / 10.0))
    y = Lb[m]
    y = (y - y.mean()) / (y.std() + 1e-6)
    A = n[m]
    try:
        l, *_ = np.linalg.lstsq(A, y, rcond=None)
    except Exception:
        l = np.array([-0.25, -0.35, 0.9], dtype=np.float32)
    l = l.astype(np.float32)
    nrm = float(np.linalg.norm(l)) + 1e-6
    l = l / nrm
    if l[2] < 0:
        l = -l
    # 与「前上方光」先验混合：纯最小二乘在低对比区域容易解出贴脸的掠射光，
    # 那会把整片材质压成死黑。混合后再把 lz 抬到合理区间。
    prior = np.array([-0.15, -0.35, 0.92], dtype=np.float32)
    l = 0.55 * l + 0.45 * prior
    l /= float(np.linalg.norm(l)) + 1e-6
    if l[2] < 0.45:
        l[2] = 0.45
        l /= float(np.linalg.norm(l)) + 1e-6
    return l


def _fold_map(crop: np.ndarray, mask: np.ndarray, amount: float = 0.85,
              keep_seams: bool = True) -> np.ndarray:
    """
    原图褶皱/起伏（几何）→ 归一化光照比，只留「被照成什么样」。

    keep_seams=True（结构管道用）：中值去旧材质细纹但**保拼缝硬边**，鞋面挡板的
        转折要看得出来。
    keep_seams=False（面料填充用）：**必须去掉缝线**。缝线、车线、logo、印花字
        都在最细的那一层，压进面料就等于把原鞋"透"出来 —— 用户看到的就是一块
        半透明印花布蒙在鞋上（实测面料区高频与原图高频相关系数 0.32 → 0.07）。
        做法是先降到 ~384px（缝线在缩略图上直接消失），算完再升回来。
    """
    L = _lum(crop)
    short = max(8, min(mask.shape))
    if not keep_seams:
        h, w = L.shape
        f = 384.0 / float(max(h, w))
        if f < 1.0:
            sw, sh = max(8, int(round(w * f))), max(8, int(round(h * f)))
            Ls = np.asarray(Image.fromarray(np.clip(L, 0, 255).astype(np.uint8))
                            .resize((sw, sh), Image.LANCZOS), np.float32)
            small = True
        else:
            Ls, small = L, False
        k = int(np.clip(round(min(Ls.shape) / 40.0), 5, 15)) | 1
        Ltex = np.asarray(Image.fromarray(np.clip(Ls, 0, 255).astype(np.uint8))
                          .filter(ImageFilter.MedianFilter(k))
                          .filter(ImageFilter.GaussianBlur(1.0)), np.float32)
        Lsh = _blur(Ltex, max(6.0, min(Ls.shape) / 12.0))
        r = (Ltex + 12.0) / (Lsh + 12.0)
        if mask.any():
            if small:
                mm = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255)
                                .resize((Ls.shape[1], Ls.shape[0]), Image.NEAREST)) > 127
            else:
                mm = mask
            if mm.any():
                mu = float(r[mm].mean())
                if mu > 1e-6:
                    r = r / mu
        r = 1.0 + (r - 1.0) * float(amount)
        r = np.clip(r, 0.35, 2.6).astype(np.float32)
        if small:
            r = np.asarray(Image.fromarray(r, mode="F").resize((w, h), Image.BILINEAR),
                           np.float32)
        return r

    k = int(np.clip(round(min(crop.shape[:2]) / 150.0), 5, 9)) | 1
    Li = Image.fromarray(np.clip(L, 0, 255).astype(np.uint8))
    Ltex = np.asarray(Li.filter(ImageFilter.MedianFilter(k))
                      .filter(ImageFilter.GaussianBlur(1.0))).astype(np.float32)
    Lsh = _blur(Ltex, max(8.0, short / 12.0))
    r = (Ltex + 12.0) / (Lsh + 12.0)
    if mask.any():
        mu = float(r[mask].mean())
        if mu > 1e-6:
            r = r / mu
    r = 1.0 + (r - 1.0) * float(amount)
    return np.clip(r, 0.35, 2.6).astype(np.float32)


# ---------------------------------------------------------------------------
# 主入口
# ---------------------------------------------------------------------------
def render_structure(
    base: Image.Image,
    asset: dict,
    polygons: Iterable[Sequence[Sequence[float]]],
    scale: float | None = None,
    ox: float | None = None,
    oy: float | None = None,
    rot: float = 0.0,
    strength: float = 1.0,
    render_scale: float = 2.0,
    target_pitch: float | None = None,
    min_hole_px: float | None = None,
    micro: float = 1.4,
    spec_k: float = 0.16,
    roughness: float = 0.85,
    hole_depth: float = 0.9,
    debug: bool = False,
) -> tuple[Image.Image, dict]:
    """
    返回 (带孔洞的结构图, info)。info["_ctx"] 里带合成需要的数组：

        panel   实心面（无孔，就是「送模型重打光」的那张）
        hole    孔洞 alpha（bbox 内）
        mask    区域掩码（bbox 内）
        bbox    区域框
        scale/ox/oy  最终采用的平铺参数
    """
    base = base.convert("RGB")
    W, H = base.size
    mask0 = _rl._rasterize(polygons, W, H)
    if not mask0.any():
        return base, {"ok": False, "reason": "mask_empty"}
    x0, y0, x1, y1 = _rl._bbox_of(mask0)

    S = float(max(1.0, render_scale))
    RS = (max(1, int(round(W * S))), max(1, int(round(H * S))))
    if S != 1.0:
        base_rs = base.resize(RS, Image.LANCZOS)
        polys_rs = [[(float(p[0]) * S, float(p[1]) * S) for p in poly if len(p) >= 2]
                    for poly in polygons]
        mask_rs = _rl._rasterize(polys_rs, RS[0], RS[1])
    else:
        base_rs, mask_rs = base, mask0
    bx0, by0, bx1, by1 = _rl._bbox_of(mask_rs)
    crop = np.asarray(base_rs.crop((bx0, by0, bx1, by1))).astype(np.float32)
    m = mask_rs[by0:by1, bx0:bx1]
    bw, bh = bx1 - bx0, by1 - by0
    short = max(8, min(bw, bh))

    # ---- 平铺参数：优先保持面料原始孔特征，太细（模型抹平）才放大 ----
    a_pitch = float(asset.get("pitch") or 10.0)
    a_radius = float(asset.get("radius") or 2.0)
    # tiered 双层网眼（如 6017 blue：大方格 + 内部密集小孔）→ 用 outer_pitch
    # 决定外层网格的间距（保持大方格视觉），内层密集小孔在 synth_holes 里处理。
    tiered = bool(asset.get("tiered", False))
    outer_pitch = float(asset.get("outer_pitch") or 0.0)
    if tiered and outer_pitch > a_pitch * 1.2:
        visual_pitch = outer_pitch
    else:
        visual_pitch = a_pitch

    # 自适应目标：按 visual_pitch（双层网眼用外层方格间距）分类决定最小可接受尺寸
    #   大孔 (pitch>=18)  → 目标 pitch≈16, r>=3.0  → 保持"大孔稀疏"视觉
    #   中孔 (8-18)       → 目标 pitch≈11, r>=2.2  → 标准网布
    #   小孔 (<8)         → 目标 pitch≈8,  r>=1.5  → 密织网，避免消失
    if visual_pitch >= 18:
        T_PITCH, T_RAD = 16.0, 3.0
    elif visual_pitch >= 8:
        T_PITCH, T_RAD = 11.0, 2.2
    else:
        T_PITCH, T_RAD = 8.0, 1.5
    # 用户显式传 target_pitch / min_hole_px 时覆盖
    if target_pitch is not None and target_pitch > 0:
        T_PITCH = target_pitch
    if min_hole_px is not None and min_hole_px > 0:
        T_RAD = min_hole_px

    if scale is None or scale <= 0:
        # 先算按"保持原始孔特征"的 scale：target_pitch / visual_pitch
        # 再确保孔径 ≥ T_RAD（否则模型抹成噪点）
        s_pitch = T_PITCH / max(4.0, visual_pitch)    # >1 放大，<1 缩小（保持原始比例）
        s_rad = T_RAD / max(0.8, a_radius)
        scale = float(np.clip(max(s_pitch, s_rad), 0.03, 6.0))
    fw = max(2, int(round(asset["solid"].width * scale)))
    fh = max(2, int(round(asset["solid"].height * scale)))
    fw_s, fh_s = max(2, int(round(fw * S))), max(2, int(round(fh * S)))
    # bbox 是渲染分辨率坐标，平铺参数也必须在同一坐标系里算，
    # 否则图案中心会偏（实测会偏几十像素）。
    if ox is None or oy is None:
        ox_s = bx0 + bw / 2.0 - fw_s / 2.0
        oy_s = by0 + bh / 2.0 - fh_s / 2.0
    else:
        ox_s, oy_s = float(ox) * S, float(oy) * S
    ox, oy = ox_s / S, oy_s / S

    # ---- 几何 ----
    n = _pseudo_normal(crop, m)
    light = _estimate_light(crop, m, n)
    diff = np.clip((n * light).sum(-1), 0.0, 1.0)
    fold = _fold_map(crop, m, amount=0.9)

    # 区域边缘 AO：贴着轮廓的一圈压暗，材质才"坐"在鞋上
    edge = np.clip(1.0 - _blur01(m, 1.6), 0, 1)
    ao = 1.0 - 0.28 * edge * m

    illum = (0.30 + 0.85 * diff) * fold * ao
    if m.any():
        mu = float(illum[m].mean())
        if mu > 1e-6:
            illum = illum * (0.96 / mu)      # 归一化亮度，避免整体发灰/发暗

    # ---- 材质：实心版 albedo + 微起伏法线 ----
    albedo = _tile_rot(np.asarray(asset["solid"]).astype(np.float32),
                       fw_s, fh_s, ox_s, oy_s, bx0, by0, bx1, by1, rot, mirror=True)
    if albedo.ndim == 2:
        albedo = np.stack([albedo] * 3, -1)

    hgt = _tile2d(np.asarray(asset.get("height", np.zeros_like(asset["hole"]))).astype(np.float32),
                  fw_s, fh_s, ox_s, oy_s, bx0, by0, bx1, by1, mirror=True)
    if hgt.ndim == 3:
        hgt = hgt[..., 0]
    gy, gx = np.gradient(hgt)
    nm = n + np.stack([-gx, -gy, np.zeros_like(gx)], -1) * float(micro)
    nm /= np.linalg.norm(nm, axis=-1, keepdims=True) + 1e-6

    panel = albedo * illum[..., None]

    # ---- 镜面：由法线算，材质才有"表面完成度" ----
    V = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    Hv = light + V
    Hv /= float(np.linalg.norm(Hv)) + 1e-6
    nh = np.clip((nm * Hv).sum(-1), 0.0, 1.0)
    expo = 8.0 + 110.0 * (1.0 - float(roughness)) ** 2
    spec = np.power(nh, expo) * float(spec_k) * m
    panel = np.clip(panel + spec[..., None] * 255.0, 0, 255)

    # ---- 孔洞：alpha 切割 + 内衬 + 视差 + 孔内 AO ----
    hole = _tile2d(np.asarray(asset["hole"]).astype(np.float32),
                   fw_s, fh_s, ox_s, oy_s, bx0, by0, bx1, by1, mirror=True)
    if hole.ndim == 3:
        hole = hole[..., 0]
    hole = np.clip(hole, 0, 1)
    hole = np.clip(_blur01(hole, 0.7) * 1.15, 0, 1)

    mean_rgb_arr = np.array(asset.get("mean_rgb") or (110, 110, 110), dtype=np.float32)
    # 内衬基底：固定的暗度（模拟鞋的内衬/鞋底空腔），
    # 再混一点面料主色让孔洞不是死黑，同时**强制比布面暗 ≥ 40%**——
    # 7601 black 实测：mean_rgb=(29,33,40)，旧公式 liner≈(23,26,32) 跟布面几乎一样亮，
    # 结果孔心比布面还亮（孔缘加亮 + 视差采到亮区）。
    lining_base = np.array([14.0, 16.0, 20.0], dtype=np.float32)
    lining = 0.85 * lining_base + 0.15 * mean_rgb_arr
    max_lining = mean_rgb_arr * 0.58                       # 硬保护：内衬上限 ≤ 布面 58%
    lining = np.minimum(lining, max_lining)
    lining = np.maximum(lining, lining_base * 0.8)         # 硬保护：内衬下限 ≥ 基底 80%（避免死黑）

    # 孔内光照：孔里的光比布面弱（AO + 掠射光），
    # 但用 diff 调制保留受光面/背光面的整体光感，不是一片平暗。
    hole_illum = (0.40 + 0.35 * diff) * (1.0 - 0.25 * (1.0 - np.clip(n[..., 2], 0, 1)))
    behind = lining[None, None, :] * hole_illum[..., None]

    # 视差：从 panel 采样偏移（不是 behind，behind 是 uniform 采了白采）。
    # 孔有深度 → 视线方向偏移后能看到孔壁上的布面纹理，模拟"真的挖进去了"。
    depth_px = max(1.0, float(asset.get("radius") or 2.0) * scale * S * float(hole_depth))
    yy, xx = np.mgrid[0:bh, 0:bw].astype(np.float32)
    panel_shifted = _bilerp(panel,
                            xx + n[..., 0] * depth_px,
                            yy + n[..., 1] * depth_px)
    behind = 0.65 * behind + 0.35 * panel_shifted

    # 孔内 AO：孔心最暗，孔沿渐亮（模拟孔口收光）。
    # 用 1.4px 模糊孔 alpha 做形状，0.45 深度衰减。
    hole_ao = 1.0 - 0.45 * _blur01(hole, 1.4)
    behind *= hole_ao[..., None]

    a = hole[..., None]
    out = panel * (1.0 - a) + behind * a

    # ---- 贴回整图 ----
    def _paste(arr_crop: np.ndarray) -> Image.Image:
        full = np.asarray(base_rs).astype(np.float32).copy()
        reg = full[by0:by1, bx0:bx1]
        reg[m] = arr_crop[m]
        full[by0:by1, bx0:bx1] = reg
        im = Image.fromarray(np.clip(full, 0, 255).astype(np.uint8))
        if S != 1.0:
            im = im.resize((W, H), Image.LANCZOS)
        return im

    final = _paste(out)

    # ---- solid_image（送模型的图2）：加弱孔洞提示 ----
    # 纯实心 panel 会让模型在孔洞位置也画满纹理/褶皱，硬接管时孔洞和模型布面之间有接缝。
    # 解决：在孔洞位置（hole 0.3~0.7 渐变到 0.35x 压暗）做弱提示，
    # 让模型理解"这里是凹洞，别画纹理"。提示要弱（不能全黑），保留布面颜色让模型知道材质色。
    hint = np.clip((hole - 0.30) / 0.40, 0.0, 1.0)   # hole<0.3 → 0, hole>0.7 → 1
    panel_hint = panel * (1.0 - 0.35 * hint[..., None])
    solid_panel = _paste(panel_hint)

    info = {
        "ok": True,
        "bbox": [x0, y0, x1, y1],
        "scale": round(float(scale), 4),
        "pitch_px": round(float(a_pitch * scale), 2),
        "hole_radius_px": round(float((asset.get("radius") or 2.0) * scale), 2),
        "light": [round(float(v), 3) for v in light],
        "coverage_pct": round(float(mask0.mean() * 100), 2),
        "render_scale": S,
        "roughness": round(float(roughness), 2),
        "spec_k": round(float(spec_k), 2),
    }
    info["_ctx"] = {
        "mask": m,
        "hole": hole,
        "bbox": [bx0, by0, bx1, by1],
        "panel": panel,
        "normal": n,
        "scale": scale,
        "ox": ox,
        "oy": oy,
    }
    info["solid_image"] = solid_panel      # 送模型重打光的「实心版」整图
    if debug:
        info["_debug"] = {
            "normal": Image.fromarray(
                np.clip((n * 0.5 + 0.5) * 255, 0, 255).astype(np.uint8)),
            "hole": Image.fromarray((hole * 255).astype(np.uint8)),
        }
    return final, info
