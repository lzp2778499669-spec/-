#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G6 · 彩度归位空转诊断（只读，零生图额度）

两种运行模式：

1. 默认模式 —— 验证「当前根因」的三条证据，应当 exit 0：
   `python tests/test_g6_chroma.py`
2. 修复验收模式 —— W1 按补丁规格落地后运行，断言三档 strength_color
   输出确实不同、色相误差单调下降：
   `G6_EXPECT_FIXED=1 python tests/test_g6_chroma.py`

本测试不修改任何生产代码，全部离线重放。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import color_render as CR  # noqa: E402

S = 128
FAIL = []
EXPECT_FIXED = os.environ.get("G6_EXPECT_FIXED", "") == "1"


def check(name: str, ok: bool, detail: str = "") -> None:
    print(("  [OK]   " if ok else "  [FAIL] ") + name + ("  " + detail if detail else ""))
    if not ok:
        FAIL.append(name)


def solid_lab(lab3) -> Image.Image:
    a = np.zeros((S, S, 3), np.float32)
    a[...] = lab3
    return Image.fromarray(np.uint8(CR.to_srgb_like(CR.lab2rgb(a))))


def center_mask() -> np.ndarray:
    m = np.zeros((S, S), bool)
    m[32:96, 32:96] = True
    return m


def correct_at(ai_lab, card_lab, wc: float) -> np.ndarray:
    """只开彩度权重，明度/细节权重为 0，隔离出 strength_color 的效果。"""
    out, _ = CR.correct(solid_lab(ai_lab), solid_lab((50, 0, 0)),
                        [{"mask": center_mask(), "card": solid_lab(card_lab),
                          "strength_color": wc, "strength_light": 0.0,
                          "strength_detail": 0.0}])
    return CR.rgb2lab(CR.to_linear(np.asarray(out)))[center_mask()]


def hue_error(lab: np.ndarray, target_lab) -> float:
    a, b = float(lab[:, 1].mean()), float(lab[:, 2].mean())
    h1 = np.arctan2(b, a)
    h2 = np.arctan2(target_lab[2], target_lab[1])
    return float(abs(np.degrees((h1 - h2 + np.pi) % (2 * np.pi) - np.pi)))


def delta_e76(lab: np.ndarray, target_lab) -> float:
    d = lab.mean(axis=0) - np.asarray(target_lab, np.float32)
    return float(np.sqrt((d * d).sum()))


def test_same_chroma_diff_hue():
    """证据 A：彩度接近、色相差 180° —— 最常见的「藏青染成紫」。"""
    print("\n[1] 同彩度异色相（目标藏青 a=-8,b=-12；成片 a=+8,b=+12）")
    tgt = np.array((50, -8, -12), np.float32)
    out = {wc: correct_at((50, 8, 12), tgt, wc) for wc in (0.0, 0.5, 1.0)}
    he = {wc: hue_error(v, tgt) for wc, v in out.items()}
    ab = {wc: (float(v[:, 1].mean()), float(v[:, 2].mean())) for wc, v in out.items()}
    print("    hueErr: " + "  ".join(f"wc={w}:{he[w]:.2f}°" for w in he))
    print("    a/b   : " + "  ".join(f"wc={w}:({ab[w][0]:+.3f},{ab[w][1]:+.3f})" for w in ab))
    if EXPECT_FIXED:
        check("修复后：wc=1 色相误差 < 10°", he[1.0] < 10.0, f"{he[1.0]:.2f}°")
        check("修复后：色相误差随 wc 单调下降", he[0.0] > he[0.5] > he[1.0])
    else:
        # k = c_cd/c_ai ≈ 1 → scale ≈ 1 → 权重乘在恒为 1 的量上
        check("当前：wc 0.5→1 色相误差改善 < 2°", he[0.5] - he[1.0] < 2.0,
              f"{he[0.5] - he[1.0]:.3f}°")


def test_diff_chroma_same_hue():
    """对照 B：彩度不同、色相相同 —— 证明 correct() 的写回通路本身是活的。"""
    print("\n[2] 异彩度同色相（目标 C≈14；成片 C≈7）")
    tgt = np.array((50, -8, -12), np.float32)
    out = {wc: correct_at((50, 4, 6), tgt, wc) for wc in (0.0, 0.5, 1.0)}
    c = {wc: float(np.hypot(v[:, 1], v[:, 2]).mean()) for wc, v in out.items()}
    print("    C: " + "  ".join(f"wc={w}:{c[w]:.3f}" for w in c))
    check("通路存活：三档彩度显著不同", c[0.0] < c[0.5] < c[1.0],
          f"{c[0.0]:.2f} < {c[0.5]:.2f} < {c[1.0]:.2f}")


def test_gray_final():
    """证据 C：灰成片 C_ai<1.5 → scale 恒为 1 → 完全空转。"""
    print("\n[3] 灰成片（a=b=0，目标有色）")
    tgt = np.array((50, -8, -12), np.float32)
    out = {wc: correct_at((50, 0, 0), tgt, wc) for wc in (0.0, 0.5, 1.0)}
    c = {wc: float(np.hypot(v[:, 1], v[:, 2]).mean()) for wc, v in out.items()}
    print("    C: " + "  ".join(f"wc={w}:{c[w]:.4f}" for w in c))
    if EXPECT_FIXED:
        check("修复后：wc=1 灰成片能向目标彩度移动", c[1.0] > c[0.0] + 1.0)
    else:
        check("当前：三档彩度完全相同（空转）",
              max(c.values()) - min(c.values()) < 0.05)


def test_real_hue_wrong_samples():
    """证据 D：真实色相染错样本，三档 dE76 变化远小于 2σ(=4.78)。"""
    print("\n[4] 真实样本离线重放（缩到 320，只开 wc）")
    man = json.load(open(os.path.join(ROOT, "reports", "samples.json"), encoding="utf-8"))
    by = {s["id"]: s for s in man["samples"]}
    targets = ("c14-g2", "c16-g1", "c05", "c12-g2")
    gains = []
    for sid in targets:
        s = by.get(sid)
        if s is None:
            continue
        base = Image.open(os.path.join(ROOT, "reports", s["base"])).convert("RGB")
        fin = Image.open(os.path.join(ROOT, "reports", s["final"])).convert("RGB")
        if fin.size != base.size:
            fin = fin.resize(base.size, Image.LANCZOS)
        scale = min(320, max(base.size)) / max(base.size)
        sz = (max(1, int(base.width * scale)), max(1, int(base.height * scale)))
        base = base.resize(sz, Image.LANCZOS)
        fin = fin.resize(sz, Image.LANCZOS)
        m = np.asarray(Image.open(os.path.join(ROOT, "reports", s["mask"]))
                       .convert("L").resize(sz, Image.NEAREST)) > 127
        if not m.any():
            continue
        h = s["target_hex"].lstrip("#")
        rgb = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
        card = Image.new("RGB", (48, 48), rgb)
        tgt = CR.rgb2lab(CR.to_linear(np.asarray(card)))[0, 0]
        des = []
        for wc in (0.0, 1.0):
            out, _ = CR.correct(fin, base,
                                [{"mask": m, "card": card, "strength_color": wc,
                                  "strength_light": 0.0, "strength_detail": 0.0}])
            lab = CR.rgb2lab(CR.to_linear(np.asarray(out)))[m]
            des.append(delta_e76(lab, tgt))
        gain = des[0] - des[1]
        gains.append(gain)
        print(f"    {sid:9s} dE76 {des[0]:6.2f} → {des[1]:6.2f}  (Δ={gain:+.3f})")
    if EXPECT_FIXED:
        check("修复后：至少 2 条染错样本 dE76 改善 > 3",
              sum(1 for g in gains if g > 3) >= 2)
    else:
        check("当前：全部染错样本 dE76 改善 < 2σ(=4.78)",
              all(g < 4.78 for g in gains))


def main() -> int:
    print("G6 彩度归位诊断 —— " + ("修复验收模式" if EXPECT_FIXED else "当前根因复现模式"))
    test_same_chroma_diff_hue()
    test_diff_chroma_same_hue()
    test_gray_final()
    test_real_hue_wrong_samples()
    print("\n结果：%d 条断言失败（共 %d 项）" % (len(FAIL), len(FAIL)))
    if FAIL:
        for f in FAIL:
            print("  - " + f)
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
