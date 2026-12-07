#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G0 标尺自测：验证 ab_bench.py 的指标口径本身没算错。

跑法：
    python tests/test_g0_bench.py

为什么需要它：ab_bench 是后续所有验收的标尺。标尺本身若偏了，
后面每个"改善了/退化了"的判断都不可信。所以先用合成图做真值验证。
"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ab_bench as B  # noqa: E402
import color_target as CT  # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (("  " + detail) if detail else ""))
    if not cond:
        FAIL.append(name)


def test_delta_e_sharma():
    """ΔE2000 必须过 Sharma 等 30 组标准向量，误差 < 1e-4。"""
    print("\n[1] ΔE2000 标准向量")
    ok = B.selftest()
    check("Sharma 30 组全过", ok)


def test_delta_e_identity():
    """同色 ΔE=0；极端亮度差应接近 100。"""
    print("\n[2] ΔE2000 基本性质")
    lab = np.array([50.0, 30.0, -40.0], np.float32)
    check("同色 ΔE=0", abs(float(B.delta_e_2000(lab, lab))) < 1e-9)

    # 黑白：L* 0 vs 100，ΔE 应接近 100
    black = B.srgb_to_lab(np.array([0, 0, 0], np.float32))
    white = B.srgb_to_lab(np.array([255, 255, 255], np.float32))
    de = float(B.delta_e_2000(black, white))
    check("黑白 ΔE 接近 100", 95 < de < 105, "got %.1f" % de)


def _solid(size, rgb):
    return Image.new("RGB", size, tuple(rgb))


def test_residual_threshold():
    """residual = ΔE>10 的面积占比，用可控合成图验证。

    注意：底色必须与目标色差异足够大，否则"没染"与"染对"在数值上无法区分
    （实测 c02 就踩过这个坑：原鞋驼红、目标砖红，两者本就接近）。
    """
    print("\n[3] residual 口径")
    size = (96, 96)
    base = _solid(size, (0x1B, 0x3A, 0x5C))       # 深蓝底，与米色目标差异大
    mask = np.zeros(size[::-1], bool)
    mask[24:72, 24:72] = True                     # 中间一块

    # 完美命中：#D8C5B4
    perfect = _solid(size, (0xD8, 0xC5, 0xB4))
    m = B.metrics_color(base, perfect, mask, "#D8C5B4")
    check("完美染色 residual ≈ 0", m["residual"] < 0.01, "got %.3f" % m["residual"])
    check("完美染色 dE_p90 ≈ 0", m["dE_p90"] < 1.0, "got %.2f" % m["dE_p90"])

    # 完全没染：成片仍是深蓝底
    m2 = B.metrics_color(base, base, mask, "#D8C5B4")
    check("完全没染 residual ≈ 1", m2["residual"] > 0.95, "got %.3f" % m2["residual"])

    # 只染了一半：左半命中、右半没染
    half = Image.new("RGB", size)
    half.paste(perfect.crop((0, 0, 48, 96)), (0, 0))
    half.paste(base.crop((48, 0, 96, 96)), (48, 0))
    m3 = B.metrics_color(base, half, mask, "#D8C5B4")
    check("染一半 residual ≈ 0.5", 0.35 < m3["residual"] < 0.65, "got %.3f" % m3["residual"])


def test_dl_sign():
    """dL 是「与目标色的亮度偏差」：成片偏亮则 dL>0。"""
    print("\n[4] dL 方向")
    size = (64, 64)
    mask = np.ones(size[::-1], bool)
    target = "#808080"
    darker = _solid(size, (60, 60, 60))
    lighter = _solid(size, (200, 200, 200))
    md = B.metrics_color(darker, darker, mask, target)
    ml = B.metrics_color(lighter, lighter, mask, target)
    check("成片偏暗 dL < 0", md["dL"] < -5, "got %.2f" % md["dL"])
    check("成片偏亮 dL > 0", ml["dL"] > 5, "got %.2f" % ml["dL"])


def test_detail_ratio():
    """detail = 高频能量比：抹平应 <1，保持原纹理应 ≈1。"""
    print("\n[5] detail 口径")
    size = (128, 128)
    rng = np.random.default_rng(0)
    noise = rng.integers(80, 175, size=(128, 128, 1)).repeat(3, axis=2).astype(np.uint8)
    base = Image.fromarray(noise)
    mask = np.ones(size[::-1], bool)

    # 成片 = 底图 → 比值应 ≈1
    m = B.metrics_color(base, base, mask, "#D8C5B4")
    check("纹理不变 detail ≈ 1", abs(m["detail"] - 1.0) < 0.05, "got %.3f" % m["detail"])

    # 成片 = 底图高斯模糊 → 比值应 <1
    blurred = base.filter(__import__("PIL.ImageFilter", fromlist=["ImageFilter"]).GaussianBlur(3))
    m2 = B.metrics_color(base, blurred, mask, "#D8C5B4")
    check("被抹平 detail < 0.7", m2["detail"] < 0.7, "got %.3f" % m2["detail"])


def test_csv_contract():
    """CSV 列名与顺序是契约，不能被改动。"""
    print("\n[6] CSV 契约")
    want = ["sample_id", "page", "residual", "improve", "dE_p90", "de_base_p90",
            "dL", "detail", "seam_continuity", "scale_ratio", "wall_clock_s",
            "n_calls", "prompt_chars", "n_images"]
    check("14 列且顺序一致", B.COLS == want, str(B.COLS))


def test_target_anchor_strength():
    """锁定 color_target.target_anchor_L 的 strength 语义（C1 已证伪，实现冻结）。

    strength=0 → clip(L_target, 2, 100)
    strength=1 → clip(L_target - pending_shift(L_target), 2, 100)
    strength=0.5 → 严格落在两者之间（只在未触发 clip 的区间断言）。
    """
    print("\n[7] target_anchor_L strength 语义（实现只读）")
    for L_t in (6.3, 20.0, 55.0, 80.0):
        s0 = CT.target_anchor_L(L_t, 0.0)
        s1 = CT.target_anchor_L(L_t, 1.0)
        want0 = float(np.clip(L_t, 2.0, 100.0))
        want1 = float(np.clip(L_t - CT.pending_shift(L_t), 2.0, 100.0))
        check("L*=%.1f strength=0 == clip(L_target)" % L_t,
              abs(s0 - want0) < 1e-9, "got %.6f want %.6f" % (s0, want0))
        check("L*=%.1f strength=1 == clip(L_target - pending_shift)" % L_t,
              abs(s1 - want1) < 1e-9, "got %.6f want %.6f" % (s1, want1))
        s05 = CT.target_anchor_L(L_t, 0.5)
        lo, hi = min(s0, s1), max(s0, s1)
        check("L*=%.1f strength=0.5 严格居中" % L_t,
              lo < s05 < hi, "got %.6f in (%.6f, %.6f)" % (s05, lo, hi))
    # 饱和边界：浅色端推到 100 封顶；strength=0 时下限 2
    check("浅色端 strength=1 封顶 100",
          abs(CT.target_anchor_L(95.0, 1.0) - 100.0) < 1e-9)
    check("极暗端 strength=0 下限 2",
          abs(CT.target_anchor_L(1.0, 0.0) - 2.0) < 1e-9)


def main():
    test_delta_e_sharma()
    test_delta_e_identity()
    test_residual_threshold()
    test_dl_sign()
    test_detail_ratio()
    test_csv_contract()
    test_target_anchor_strength()
    print("\n" + ("全部通过" if not FAIL else "失败 %d 项: %s" % (len(FAIL), FAIL)))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
