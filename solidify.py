#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
面料「材质包」生成 —— 把一张面料照片拆成可渲染的物理资产。

为什么需要这一步（对应「模型理解不了网布=物理穿透」）：
    通用图像模型（NARWHAL / nano-banana）没有透射、没有厚度、没有 BRDF，
    它看到网布只会画「像洞的图案」。所以结构不能交给模型，必须由代码生成。
    代码要生成结构，前提是先把面料拆成：
        solid      实心版（填掉孔洞，只留纱线质感）—— 送模型重打光用
        hole       孔洞 alpha（1=透空）—— 合成阶段用来真正挖孔
        pitch      孔距（像素，分析分辨率下）
        radius     孔径（像素）
        hole_frac  开孔率

    顺带做两件对渲染很关键的事：
        1) 去光照（除以大核低频）—— 面料照片自带的高光/渐晕不是材质本身，
           不剥掉的话会被当成「材质高光」画进成片。
        2) 无缝化（取中心 72% 再放大）—— 平铺不再需要镜像，图案不会反字。

只依赖 numpy + PIL，与项目其余模块一致。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter

ANALYSIS_MAX = 512          # 分析分辨率上限（孔距/开孔率在这个尺度上测）
SOLID_CROP = 0.72           # 实心版取中心比例，用来消平铺接缝


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def _lum(a: np.ndarray) -> np.ndarray:
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _blur(a: np.ndarray, sigma: float) -> np.ndarray:
    """对 HxW 或 HxWxC 的 float 数组做高斯模糊（借 PIL，精度足够）。"""
    sigma = float(max(0.1, sigma))
    if a.ndim == 2:
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
        return np.asarray(im.filter(ImageFilter.GaussianBlur(sigma))).astype(np.float32)
    return np.stack([_blur(a[..., i], sigma) for i in range(a.shape[2])], axis=-1)


def _blur01(mask: np.ndarray, sigma: float) -> np.ndarray:
    """0/1 掩码的模糊，返回 0~1。"""
    return _blur(mask.astype(np.float32) * 255.0, sigma) / 255.0


def _median(a: np.ndarray, k: int) -> np.ndarray:
    k = int(k) | 1
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    return np.asarray(im.filter(ImageFilter.MedianFilter(max(3, k)))).astype(np.float32)


def _first_peak(profile: np.ndarray, min_lag: int = 4) -> float | None:
    """
    一维自相关找第一个峰（= 周期）。用于估计孔距。

    比直接取 FFT 最大峰稳：FFT 容易被二次谐波骗到，自相关的第一峰就是基频。
    """
    p = profile.astype(np.float32)
    p = p - p.mean()
    if float(np.abs(p).sum()) < 1e-6:
        return None
    ac = np.correlate(p, p, mode="full")[len(p) - 1:]
    if ac[0] <= 0:
        return None
    ac = ac / ac[0]
    # 先过零，再找第一个局部极大
    i = min_lag
    n = len(ac)
    while i < n - 1:
        if ac[i] > 0.05 and ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1]:
            # 抛物线插值，亚像素
            denom = (ac[i - 1] - 2 * ac[i] + ac[i + 1])
            off = 0.5 * (ac[i - 1] - ac[i + 1]) / denom if abs(denom) > 1e-6 else 0.0
            return float(i + float(np.clip(off, -0.5, 0.5)))
        i += 1
    return None


def _estimate_pitch(hole: np.ndarray) -> float:
    """用行/列投影的自相关估孔距；失败退回短边/40。"""
    h, w = hole.shape
    px = _first_peak(hole.mean(axis=0))
    py = _first_peak(hole.mean(axis=1))
    cands = [v for v in (px, py) if v and 4 <= v <= min(h, w) * 0.5]
    if not cands:
        return max(6.0, min(h, w) / 40.0)
    return float(np.median(cands))


def _erode(mask: np.ndarray, r: int) -> np.ndarray:
    """二值腐蚀（PIL MinFilter，核 = 2r+1）。"""
    k = int(2 * max(0, r) + 1)
    im = Image.fromarray((mask > 0.5).astype(np.uint8) * 255)
    return np.asarray(im.filter(ImageFilter.MinFilter(max(3, k)))) > 127


def _hole_radius(hole: np.ndarray) -> float:
    """
    用「腐蚀到快消失」估孔径（最大内切半径），比用开孔率反推稳：
    网布孔洞常被纱线阴影撑大，开孔率会把孔径算大。
    """
    area = float((hole > 0.5).sum())
    if area < 4:
        return 1.0
    last = 0
    for r in range(1, 10):
        er = _erode(hole, r)
        if float(er.sum()) < area * 0.02:
            break
        last = r
    return float(max(1, last))


# ---------------------------------------------------------------------------
# 孔洞检测
# ---------------------------------------------------------------------------
def detect_holes(im: Image.Image) -> tuple[np.ndarray, dict]:
    """
    检测网布孔洞，返回 (hole 0/1 float32, stats)。

    多尺度检测（支持双层网眼如 6017 blue：大方格 + 内部密集小孔）：
      1) 大核 (short/55) → 抓大孔外壳/格子
      2) 小核 (~3px) → 抓内部密集小孔
      3) 两者都有且尺寸差 > 2.5x → tiered=True（双层）
    """
    a = np.asarray(im.convert("RGB")).astype(np.float32)
    L = _lum(a)
    short = min(im.size)

    # ---- 1) 大核背景 → 主孔 ----
    base_big = _blur(L, max(3.0, short / 55.0))
    resid_big = L - base_big
    sd_big = float(resid_big.std()) + 1e-6
    thr_big = -max(4.0, 1.15 * sd_big)
    hole_big = (resid_big < thr_big)
    hole_big = _median(hole_big.astype(np.float32) * 255.0, 3) > 127
    frac_big = float(hole_big.mean())
    # 兜底
    if frac_big < 0.03:
        thr_big = -max(3.0, 0.8 * sd_big)
        hole_big = _median(((resid_big < thr_big).astype(np.float32)) * 255.0, 3) > 127
        frac_big = float(hole_big.mean())

    # ---- 2) 小核背景 → 内部密集小孔 ----
    # 小孔的"暗"不是绝对值大，而是相对局部（3px 范围）的纱线暗，
    # 所以用更小 sd 倍率抓完整密集小孔，而不是只抓"最深的几个像素"。
    base_small = _blur(L, 3.0)
    resid_small = L - base_small
    sd_small = float(resid_small.std()) + 1e-6
    thr_small = -max(2.0, 0.7 * sd_small)
    hole_small = (resid_small < thr_small)
    # 中值滤波去噪点，但别把小孔抹没
    hole_small = _median(hole_small.astype(np.float32) * 255.0, 2) > 127
    # 形态学闭运算：3×3 Max→Min，把断开的小孔连成完整区域
    if hole_small.sum() > 0:
        im_tmp = Image.fromarray(hole_small.astype(np.uint8) * 255)
        hole_small = np.asarray(im_tmp.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))) > 127
    frac_small = float(hole_small.mean())

    # ---- 3) 判断是否双层 ----
    # 大孔外壳稀疏（frac 0.03~0.35）+ 小孔密集（frac 0.15~0.6）+ 小孔远多于大孔
    tiered = False
    inner_small_pitch = None
    outer_big_pitch = None
    if (0.03 < frac_big < 0.35 and frac_small > frac_big * 1.5
            and frac_small > 0.15 and frac_small < 0.65):
        # 小孔密度是大孔的倍数（每个大孔里有 N 个小孔）
        n_small_per_big = frac_small / max(frac_big, 1e-6)
        if 3.0 < n_small_per_big < 40.0:
            tiered = True
            outer_big_pitch = _estimate_pitch(hole_big)
            # inner_pitch 不能直接 _estimate_pitch(hole_small) ——
            # hole_small 的自相关峰被外层方格间距主导（24 vs 26），
            # 所以用"每个大孔面积 ÷ 小孔数"反推内层孔距：
            # 每个外层 cell 面积 ≈ outer_pitch^2，里面有 n_small_per_big 个小孔，
            # 内层孔距 ≈ outer_pitch / sqrt(n_small_per_big / k)，k 是排布常数。
            if n_small_per_big > 1 and outer_big_pitch > 0:
                inner_small_pitch = float(outer_big_pitch / np.sqrt(n_small_per_big / 1.15))
                inner_small_pitch = max(3.5, min(inner_small_pitch, outer_big_pitch * 0.7))
            # 确保 inner_pitch 真的比 outer 小（双层定义）
            if inner_small_pitch is not None and inner_small_pitch >= outer_big_pitch * 0.6:
                # 还是没拉开，退回单层
                tiered = False
                inner_small_pitch = None
                outer_big_pitch = None

    # 用哪种 hole 做主孔（给 pitch/radius 估计）
    if tiered:
        # 双层：用密集小孔的 pitch（更接近实际孔距），hole alpha 也用小孔图
        hole = hole_small
        frac = frac_small
        pitch = inner_small_pitch if inner_small_pitch else _estimate_pitch(hole)
    else:
        hole = hole_big
        frac = frac_big
        pitch = _estimate_pitch(hole)

    radius = _hole_radius(hole)
    r_frac = float(np.sqrt(max(1e-6, frac) * pitch * pitch / np.pi))
    radius = float(np.clip(max(radius, r_frac), 0.8, pitch * 0.45))

    stats = {
        "hole_frac": round(frac, 4),
        "pitch": round(pitch, 2),
        "radius": round(radius, 2),
        "resid_sd": round(sd_big, 2),
        "tiered": tiered,
    }
    if tiered:
        stats.update({
            "outer_pitch": round(outer_big_pitch or 0, 2),
            "inner_pitch": round(inner_small_pitch or 0, 2),
            "outer_frac": round(frac_big, 4),
            "inner_frac": round(frac_small, 4),
        })

    return hole.astype(np.float32), stats


# ---------------------------------------------------------------------------
# 实心版：填孔 + 去光照 + 无缝
# ---------------------------------------------------------------------------
def fill_holes(a: np.ndarray, hole: np.ndarray, iters: int = 8) -> np.ndarray:
    """
    归一化卷积填孔：只用「非孔像素」做加权平均，逐轮把孔从边缘向内填满。

    比中值/模糊好：不会把孔边的深色晕开成一片脏斑，也不会糊掉纱线质感。
    """
    img = a.astype(np.float32).copy()
    known = (~hole.astype(bool)).astype(np.float32)
    for _ in range(max(1, iters)):
        num = _blur(img * known[..., None], 2.0)
        den = _blur01(known, 2.0)[..., None]
        fill = num / np.maximum(den, 1e-4)
        newly = (known < 0.5) & (den[..., 0] > 0.02)
        img[newly] = fill[newly]
        known[newly] = 1.0
        if known.min() > 0.999:
            break
    return img


def flatten_illumination(a: np.ndarray, strength: float = 0.85) -> np.ndarray:
    """
    去光照：除以大核低频，只留材质本色与纹理。

    面料照片的渐晕、单侧高光会被模型当成材质属性照抄，必须在这里剥掉。
    strength=1 完全拉平（可能显得太平），0.85 保留一点自然起伏。
    """
    L = _lum(a)
    short = min(a.shape[:2])
    bg = _blur(L, max(12.0, short / 6.0))
    bg = np.maximum(bg, 1.0)
    ratio = (L / bg) ** float(strength)
    ratio = ratio / max(1e-6, float(ratio.mean()))
    return np.clip(a * ratio[..., None], 0, 255)


def make_seamless(a: np.ndarray, crop: float = SOLID_CROP) -> np.ndarray:
    """
    取中心 crop 再放大回原尺寸 —— 实心版近似均匀，放大不会露馅，
    但平铺接缝消失了。图案类不走这条路（会缩图案），由渲染侧单独处理。
    """
    h, w = a.shape[:2]
    ch, cw = max(8, int(h * crop)), max(8, int(w * crop))
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    im = Image.fromarray(np.clip(a[y0:y0 + ch, x0:x0 + cw], 0, 255).astype(np.uint8))
    return np.asarray(im.resize((w, h), Image.LANCZOS)).astype(np.float32)


def swatch(a: np.ndarray, size: int = 256) -> Image.Image:
    """中性「材质身份证」：中心裁一块、均匀光，用来给模型锁颜色。"""
    h, w = a.shape[:2]
    s = max(8, int(min(h, w) * 0.6))
    y0, x0 = (h - s) // 2, (w - s) // 2
    im = Image.fromarray(np.clip(a[y0:y0 + s, x0:x0 + s], 0, 255).astype(np.uint8))
    return im.resize((size, size), Image.LANCZOS)


def synth_holes(shape: tuple[int, int], pitch: float, radius: float,
                aspect: float = 1.0,
                tiered: bool = False,
                outer_pitch: float = 0.0,
                outer_frac: float = 0.0,
                inner_frac: float = 0.0) -> np.ndarray:
    """
    按测得的孔距/孔径合成一张干净的孔洞 alpha。

    tiered=True（双层结构如 6017 blue）时：
      1) 先铺「大孔外壳」——方形/六边形网格区域
      2) 再在网格内部密集铺小孔，网格区域之外不铺小孔
      效果：大孔轮廓保留，内部真实密集小孔，不是一个大洞

    非 tiered：标准六方孔排布（保持原有行为）。
    """
    h, w = int(shape[0]), int(shape[1])
    pitch = float(max(3.0, pitch))
    radius = float(np.clip(radius, 0.8, pitch * 0.48))

    if tiered and outer_pitch > pitch * 1.3 and outer_frac > 0:
        # ---- 双层合成 ----
        # 外层：纱线网格（6017 blue 是方格，也可能是六边形）
        # detect_holes 的大核分支检测到的 outer_frac 极小（0.03~0.12），
        # 实际是纱线交叉点的深阴影，不是大圆孔。所以 synth 里应该把 outer_pitch
        # 当成"网格间距"，生成一个"纱线框"区域（outer_pitch 正方形中心区域），
        # 而不是圆形孔。
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        outer_mask = np.zeros((h, w), dtype=bool)
        # 纱线框宽度：outer_frac 小 → 框细（密集格子）；outer_frac 大 → 框粗
        # frame_width 占 outer_pitch 的比例：outer_frac → 纱线密度
        # 简单模型：纱线框宽度 ≈ outer_pitch * (0.22 - outer_frac * 0.5)
        frame_w = outer_pitch * max(0.15, min(0.35, 0.22 - outer_frac * 0.5))
        # 方格中心区域（排除纱线框）：每个 cell 中心有一个内部区域
        jx = np.arange(-outer_pitch, w + outer_pitch, outer_pitch)
        jy = np.arange(-outer_pitch, h + outer_pitch, outer_pitch)
        for yc in jy:
            for xc in jx:
                # 正方形区域：从 center - (pitch-frame)/2 到 center + (pitch-frame)/2
                half = (outer_pitch - frame_w) / 2.0
                cell = (np.abs(xx - xc) <= half) & (np.abs(yy - yc) <= half)
                outer_mask |= cell

        # 内层：密集小孔，六方排布
        inner_mask = np.zeros((h, w), dtype=bool)
        dy = pitch * 0.8660254
        row = 0
        y = -pitch
        while y < h + pitch:
            off = (pitch * 0.5) if (row % 2) else 0.0
            x = -pitch + off
            while x < w + pitch:
                d2 = ((xx - x) / radius) ** 2 + ((yy - y) / (radius * aspect)) ** 2
                inner_mask |= d2 <= 1.0
                x += pitch
            y += dy
            row += 1

        # 合成：只在 outer_mask（方格内部）铺密集小孔
        hole = inner_mask & outer_mask
        return hole.astype(np.float32)

    # ---- 单层：标准六方孔 ----
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    m = np.zeros((h, w), dtype=bool)
    dy = pitch * 0.8660254
    row = 0
    y = 0.0
    while y < h + pitch:
        off = (pitch * 0.5) if (row % 2) else 0.0
        x = off
        while x < w + pitch:
            d = ((xx - x) / radius) ** 2 + ((yy - y) / (radius * aspect)) ** 2
            m |= d <= 1.0
            x += pitch
        y += dy
        row += 1
    return m.astype(np.float32)


# ---------------------------------------------------------------------------
# 对外：一块面料 → 材质包
# ---------------------------------------------------------------------------
def analyze(fabric: Image.Image, name: str = "") -> dict:
    """
    输入面料照片，返回材质包：

        solid     PIL.Image  实心版（填孔 + 大核中值去织构 + 去光照 + 无缝），送模型用
        hole      np.float32 HxW 孔洞 alpha（分析分辨率，0~1）
        height    np.float32 HxW 微起伏（-1~1，织纹/蜂窝/粒面），渲染侧做微法线
        pitch     孔距（像素，分析分辨率）
        radius    孔径（像素）
        hole_frac 开孔率
        mean_rgb  实心版平均色
        size      分析尺寸
        stats     诊断信息
    """
    im = fabric.convert("RGB")
    # 分析分辨率：长边压到 ANALYSIS_MAX，孔距测量才稳定、也快
    scale = min(1.0, ANALYSIS_MAX / max(im.size))
    if scale < 1.0:
        im = im.resize((max(8, int(im.width * scale)), max(8, int(im.height * scale))),
                       Image.LANCZOS)

    a = np.asarray(im).astype(np.float32)
    hole_det, stats = detect_holes(im)
    pitch = stats["pitch"]
    radius = stats["radius"]
    # 孔洞用几何合成（见 synth_holes 注释）；原始检测保留在 hole_detected 里备查。
    # tiered=True（双层结构）时 synth_holes 会合成"大孔外壳 + 内部密集小孔"。
    hole = synth_holes(
        hole_det.shape, pitch, radius,
        tiered=stats.get("tiered", False),
        outer_pitch=stats.get("outer_pitch", 0.0),
        outer_frac=stats.get("outer_frac", 0.0),
        inner_frac=stats.get("inner_frac", 0.0),
    )

    # 微起伏（织纹/蜂窝/粒面）：带通亮度，归一化到 -1~1。
    # 渲染时用它扰法线，材质才有"微观结构"，而不是一张平色。
    L = _lum(a)
    relief = L - _blur(L, max(3.0, pitch * 0.55))
    relief = relief / (float(relief.std()) + 1e-6)
    height = np.clip(relief / 3.0, -1.0, 1.0).astype(np.float32)

    # 实心版：先按孔洞 alpha 归一化卷积填掉孔，再用大核中值去掉织构/蜂窝。
    # 只填孔不做中值，YB911 那种大孔面料会留下一圈深色孔痕；
    # 只做中值不填孔，孔会被"抹"成灰斑而不是被真正填平。
    filled = fill_holes(a, hole, iters=10)
    # 中值核要 ≥ 蜂窝/网眼周期，否则大网眼的六边形会留在"实心版"里，
    # 模型就会把它当成材质纹理画进成片。
    k = int(np.clip(round(pitch * 1.15), 11, 41)) | 1
    solid_a = np.stack([_median(filled[..., i], k) for i in range(3)], axis=-1)
    solid_a = flatten_illumination(solid_a, strength=0.85)
    solid_a = make_seamless(solid_a, SOLID_CROP)
    # 加一点点极细的纱线噪声，避免模型看到一张"塑料平色"就画成塑料
    rng = np.random.default_rng(7)
    grain = rng.normal(0.0, 2.2, solid_a.shape[:2]).astype(np.float32)
    solid_a = np.clip(solid_a + grain[..., None], 0, 255)

    solid_im = Image.fromarray(np.clip(solid_a, 0, 255).astype(np.uint8))

    return {
        "name": name,
        "solid": solid_im,
        "hole": hole,
        "hole_detected": hole_det,
        "height": height,
        "pitch": pitch,
        "radius": radius,
        "hole_frac": round(float(hole.mean()), 4),
        "mean_rgb": tuple(int(v) for v in np.asarray(solid_im).reshape(-1, 3).mean(0)),
        "size": im.size,
        # 双层网眼标记：检测到 tiered=True 时，下面几个字段有值，渲染侧用它们
        "tiered": stats.get("tiered", False),
        "outer_pitch": stats.get("outer_pitch", 0.0),
        "inner_pitch": stats.get("inner_pitch", 0.0),
        "stats": dict(stats, median_k=k, hole_frac_detected=stats["hole_frac"]),
    }


if __name__ == "__main__":
    import os
    import sys

    if len(sys.argv) < 2:
        print("用法: python solidify.py <面料图> [输出目录]")
        raise SystemExit(2)
    src = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "."
    os.makedirs(out_dir, exist_ok=True)
    asset = analyze(Image.open(src), os.path.basename(src))
    base = os.path.splitext(os.path.basename(src))[0]
    asset["solid"].save(os.path.join(out_dir, base + "_solid.png"))
    swatch(np.asarray(asset["solid"]).astype(np.float32)).save(
        os.path.join(out_dir, base + "_swatch.png"))
    h = Image.fromarray((asset["hole"] * 255).astype(np.uint8))
    h.save(os.path.join(out_dir, base + "_hole.png"))
    print({k: v for k, v in asset.items() if k not in ("solid", "hole", "stats")})
