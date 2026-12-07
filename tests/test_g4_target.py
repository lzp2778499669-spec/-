#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G4 目标预览自测：python tests/test_g4_target.py

只用 numpy + Pillow 造合成图，不依赖样本、网络或服务。
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import target_preview as T  # noqa: E402

PASS = []
FAIL = []


def check(name, cond, detail=""):
    line = ("  ✓ " if cond else "  ✗ ") + name + (("  " + detail) if detail else "")
    print(line)
    (PASS if cond else FAIL).append(name)


# ---------------------------------------------------------------- [1] 渐变场
def test_gradient():
    print("\n[1] gradient_field 线性主轴 / 径向距离场")

    n = 128
    corners = [(22, 60), (106, 88), (98, 108), (14, 80)]  # 斜长矩形
    m = Image.new("L", (n, n), 0)
    ImageDraw.Draw(m).polygon(corners, fill=255)
    ma = np.asarray(m)
    f = T.gradient_field(ma, "linear")
    ys, xs = np.nonzero(ma > 127)
    pts = np.column_stack([xs, ys]).astype(np.float64)
    c = pts.mean(0)
    _, vecs = np.linalg.eigh(np.cov(pts - c, rowvar=False))
    axis = vecs[:, -1]
    proj = (pts - c) @ axis
    lo, hi = np.percentile(proj, [2, 98])
    i0 = int(np.argmin(np.abs(proj - (lo + 0.10 * (hi - lo)))))
    i1 = int(np.argmin(np.abs(proj - (lo + 0.90 * (hi - lo)))))
    v0, v1 = float(f[ys[i0], xs[i0]]), float(f[ys[i1], xs[i1]])
    check("斜长矩形沿长轴 0→1", v0 < 0.20 and v1 > 0.80 and v1 > v0 + 0.5,
          "low=%.3f high=%.3f" % (v0, v1))
    check("linear mask 外严格 0", bool(np.all(f[ma <= 127] == 0.0)))

    s = 64
    sq = np.zeros((s, s), np.uint8)
    sq[8:56, 8:56] = 255
    rad = T.gradient_field(sq, "radial")
    center = float(rad[s // 2, s // 2])
    edge = float(rad[9, 32])          # 掩码上边界内 1px
    check("radial 中心≈1 边界≈0", center > 0.95 and edge < 0.08,
          "center=%.3f edge=%.3f" % (center, edge))
    check("radial mask 外严格 0", bool(np.all(rad[sq <= 127] == 0.0)))


# ---------------------------------------------------------------- [2] 织物浮雕
def test_relief():
    print("\n[2] bake_fabric_relief 高频能量 / mask 外守恒")

    h = w = 128
    yy, xx = np.mgrid[0:h, 0:w]
    rng = np.random.default_rng(11)
    base = np.clip(130 + rng.integers(-1, 2, (h, w)), 0, 255).astype(np.uint8)
    base_rgb = np.repeat(base[..., None], 3, axis=2)
    hmap = 30.0 + 1.2 * np.sin(2 * np.pi * xx / 10.0) + 1.2 * np.sin(2 * np.pi * yy / 10.0)
    mask = np.zeros((h, w), np.uint8)
    mask[24:104, 24:104] = 255
    core = mask > 127

    out = T.bake_fabric_relief(Image.fromarray(base_rgb, "RGB"), mask, hmap,
                               relief_amp=48.0)
    arr = np.asarray(out)

    def hf(a):
        lum = a[..., 0].astype(np.float64)
        return np.abs(lum - T._box_blur(lum, 2))

    e0, e1 = float(hf(base_rgb)[core].mean()), float(hf(arr)[core].mean())
    check("mask 内高频能量显著升高", e1 > e0 * 3.0 + 1.0,
          "before=%.2f after=%.2f" % (e0, e1))
    check("mask 外逐像素不变", np.array_equal(arr[~core], base_rgb[~core]))
    both_none = T.bake_fabric_relief(Image.fromarray(base_rgb, "RGB"), mask)
    check("height/ao 皆 None 返回副本",
          np.array_equal(np.asarray(both_none), base_rgb))

    # AO 归一化：AO 图整体偏暗（均值 0.235，实测 suede_quilt 就是这个量级）
    # 时，不应该把整块区域乘暗 30%
    ao_dark = np.full((h, w), 0.235)
    base_im = Image.fromarray(base_rgb, "RGB")
    out_norm = np.asarray(T.bake_fabric_relief(base_im, mask, ao_map=ao_dark, ao_gain=0.40))
    out_raw = np.asarray(T.bake_fabric_relief(base_im, mask, ao_map=ao_dark, ao_gain=0.40,
                                              ao_normalize=False))
    m0 = float(base_rgb[core][:, 0].mean())
    m1 = float(out_norm[core][:, 0].mean())
    m2 = float(out_raw[core][:, 0].mean())
    check("AO 只调局部、不整体压暗", abs(m1 - m0) / m0 < 0.03,
          "before=%.1f after=%.1f" % (m0, m1))
    check("ao_normalize=False 复现旧的整体压暗", m2 / m0 < 0.80,
          "ratio=%.3f" % (m2 / m0))


# ---------------------------------------------------------------- [3] 缝线锁定
def test_seam():
    print("\n[3] seam_lock_overlay 暗缝回填 / a-b 守恒")

    h = w = 96
    base = np.full((h, w, 3), 150, np.uint8)
    base[:, 44:46] = 60                     # 原图暗缝线
    out = base.copy()
    out[:, 44:46] = 150                     # 成片把缝线抹平了
    boundary = np.zeros((h, w), np.uint8)
    boundary[:, 44:46] = 255

    res = np.asarray(T.seam_lock_overlay(Image.fromarray(out, "RGB"),
                                         Image.fromarray(base, "RGB"), boundary,
                                         band_px=4, strength=0.65))
    check("交界带保留原图暗缝线", int(res[48, 45, 0]) < int(out[48, 45, 0]) - 20,
          "out=%d res=%d" % (out[48, 45, 0], res[48, 45, 0]))
    lab_out = T._rgb_to_lab(out)
    lab_res = T._rgb_to_lab(res)
    ab_err = float(np.abs(lab_res[..., 1:] - lab_out[..., 1:]).max())
    check("a/b 与输入误差 < 0.5", ab_err < 0.5, "max_ab_err=%.4f" % ab_err)
    check("交界带外逐像素不变", np.array_equal(res[:, 20:38], out[:, 20:38]))


# ------------------------------------------------- [4] 两个默认关闭的实验工具
def test_experiments():
    print("\n[4] curvature_guide / stamp_anchor 实验开关")

    h = w = 80
    yy, xx = np.mgrid[0:h, 0:w]
    mask = np.zeros((h, w), np.uint8)
    mask[16:64, 16:64] = 255
    field = np.sin(2 * np.pi * xx / 12.0) + np.sin(2 * np.pi * yy / 12.0)
    guide = np.asarray(T.curvature_guide({"height": field}, mask))
    check("curvature_guide mask 外全 0",
          guide.shape == (h, w) and bool(np.all(guide[mask <= 127] == 0)))

    img = Image.new("RGB", (w, h), (120, 120, 120))
    stamped = np.asarray(T.stamp_anchor(img, mask, size=14))
    changed = np.any(stamped != np.asarray(img), axis=-1)
    check("stamp_anchor 画出绿十字", bool(changed.any()),
          "changed=%d" % int(changed.sum()))
    check("十字不落入 mask>127", bool(np.all(mask[changed] <= 127)))


def main():
    test_gradient()
    test_relief()
    test_seam()
    test_experiments()
    print("\n通过 %d 条" % len(PASS))
    if FAIL:
        print("失败 %d 条: %s" % (len(FAIL), FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
