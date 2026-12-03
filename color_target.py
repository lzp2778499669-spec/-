#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""color_target.py — C1：TARGET 锚点的亮度过度校正（色系页专用）

问题
----
物理换色（color_render.recolor）出来的锚点，亮度是**按原图光照算准的**：
目标色 L*=6 就真的算出 L*≈6。但模型不会照抄锚点，它按 Figure 1（原图）的
光照重新渲染，于是成片被拉向原图的中间调。

实测 29 条样本、19 个有区分力的色系点（2026-12-03）：

    成片L* ≈ 0.84 × 目标L* + 3.7        (R²=0.46)

也就是「朝中间调回归 16%」。方向是双向的：

    目标 L* < 25（深色）  成片偏亮 +3.4   ← 模型不肯画到底
    目标 L* 25~70（中色） 成片偏暗 -5.2
    目标 L* > 70（浅色）  成片偏暗 -8.2

做法
----
既然成片会回归 16%，锚点就**故意超调**这 16%：

    锚点L* = 目标L* - 回归量 = 目标L* - (3.69 - 0.161×目标L*)

然后对锚点的 L 做**乘法**缩放（不是平移），让明暗对比跟着一起缩：
暗色材质本身反光弱、对比低，乘法比加法更接近真实；加法会把亮部顶到
100 截断，对比反而被压平。

已知边界
--------
浅色端物理不可达：L*=95 的目标需要锚点到 106，只能截到 100，成片仍差 7 左右。
这不是本模块能解决的（模型不会把鞋面画得比棚拍背景还亮），要靠局部重绘或
接受。深/中色端有效。

用法
----
    from color_target import c1_grade
    lit2 = c1_grade(lit, base, mask_bool, L_target, strength=1.0)

    strength 0 = 关闭（等价于现状），1 = 按拟合全量校正，>1 可再推。
"""
import numpy as np
from PIL import Image

from color_render import lab2rgb, rgb2lab

# 拟合系数：dL = DL_A + DL_B × L目标（dL = 成片 - 目标，正=成片偏亮）
DL_A = 3.69
DL_B = -0.161

# 乘法增益的安全边界：超出这个范围说明 mask 内的 lit 已经异常（全黑/全白）
# 下限要够低：目标 L*=6 而锚点 L*=62 时 k=0.06，卡在 0.2 会让深色目标压不下去。
K_MIN, K_MAX = 0.05, 3.00


def pending_shift(L_target: float) -> float:
    """预测「成片 - 目标」的明度偏差。C1 要补的就是取反。"""
    return DL_A + DL_B * float(L_target)


def target_anchor_L(L_target: float, strength: float = 1.0) -> float:
    """锚点应该做到多少明度：目标 + 反向超调，钳在 [2, 100]。"""
    want = float(L_target) - strength * pending_shift(L_target)
    return float(np.clip(want, 2.0, 100.0))


def c1_grade(lit: Image.Image, base: Image.Image, mask: np.ndarray,
             L_target: float, strength: float = 1.0) -> Image.Image:
    """把锚点的整体明度推到「目标 + 反向超调」，色相/彩度/对比关系不动。

    lit    物理换色结果（color_render.recolor 的输出）
    base   原图（mask 外原样保留）
    mask   bool ndarray，该组选区
    L_target  目标色的平均明度（渐变时取色卡均值）
    """
    if strength <= 0 or not mask.any():
        return lit
    arr = np.asarray(lit.convert("RGB"), np.float32) / 255.0
    bse = np.asarray(base.convert("RGB"), np.float32) / 255.0
    lab = rgb2lab(arr)
    L = lab[..., 0].copy()

    mean_l = float(L[mask].mean())
    if mean_l < 1e-3:
        return lit  # 全黑锚点，缩放没意义

    want = target_anchor_L(L_target, strength)
    k = float(np.clip(want / mean_l, K_MIN, K_MAX))
    L = np.clip(L * k, 0.0, 100.0)

    out = lab2rgb(np.stack([L, lab[..., 1], lab[..., 2]], axis=-1)) * 255.0
    out = np.where(mask[..., None], out, bse * 255.0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _selftest():
    """造两块纯色，验证均值被推到锚点、mask 外不动。"""
    ok = True
    for L_t, lit_rgb, name in (
            (6.3, (150, 150, 150), "深色目标"),   # lit 明显偏亮，应被压暗
            (55.0, (90, 90, 90), "中色目标"),     # 应被提亮
            (95.0, (200, 200, 200), "浅色目标"),  # 应提到 100 封顶
    ):
        lit = Image.new("RGB", (64, 64), lit_rgb)
        bse = Image.new("RGB", (64, 64), (10, 200, 10))
        mask = np.ones((64, 64), bool)
        out = c1_grade(lit, bse, mask, L_t, 1.0)
        L_out = float(rgb2lab(np.asarray(out, np.float32) / 255.0)[..., 0].mean())
        want = target_anchor_L(L_t, 1.0)
        good = abs(L_out - want) < 1.5
        ok &= good
        print("  %s L目标=%.1f 锚点期望=%.1f 实得=%.1f %s"
              % (name, L_t, want, L_out, "OK" if good else "FAIL"))
    # mask 外必须原样
    lit = Image.new("RGB", (64, 64), (128, 128, 128))
    bse = Image.new("RGB", (64, 64), (10, 200, 10))
    mask = np.zeros((64, 64), bool)
    mask[:32] = True
    out = np.asarray(c1_grade(lit, bse, mask, 20, 1.0))
    frozen_ok = np.array_equal(out[40:], np.asarray(bse)[40:])
    ok &= frozen_ok
    print("  mask 外冻结 %s" % ("OK" if frozen_ok else "FAIL"))
    return ok


if __name__ == "__main__":
    import sys
    print("C1 自测：")
    sys.exit(0 if _selftest() else 1)
