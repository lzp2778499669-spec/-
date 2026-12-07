#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G5 裁切回贴自测：python tests/test_g5_crop.py"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import crop_regen as G5  # noqa: E402
import mask_ops as M  # noqa: E402

FAIL = []
PASS = 0


def check(name, cond, detail=""):
    global PASS
    ok = bool(cond)
    print(("  ✓ " if ok else "  ✗ ") + name + (("  " + detail) if detail else ""))
    if ok:
        PASS += 1
    else:
        FAIL.append(name)


def rect(h, w, y0, y1, x0, x1, value=255):
    a = np.zeros((h, w), dtype=np.uint8)
    a[y0:y1, x0:x1] = value
    return a


def test_small():
    """[1] 小 mask(400px) 触发裁剪，scale ≈ 5.1。"""
    print("\n[1] plan_crop 小选区")
    m = rect(1024, 1024, 312, 712, 312, 712)
    plan = G5.plan_crop(m, (1024, 1024), target_side=2048)
    check("非 None", plan is not None)
    if plan:
        check("scale ≈ 5.1", abs(plan["scale"] - 5.12) < 0.05,
              "scale=%.3f" % plan["scale"])
        x0, y0, x1, y1 = plan["box"]
        check("带 18% 上下文",
              abs((312 - x0) - 72) <= 1 and abs((x1 - 712) - 72) <= 1,
              str(plan["box"]))
    # 画幅按宽高比，不写死 1:1
    m2 = rect(1024, 1024, 412, 612, 312, 712)  # 400x200
    p2 = G5.plan_crop(m2, (1024, 1024))
    ratio = (p2["box"][2] - p2["box"][0]) / max(1, p2["box"][3] - p2["box"][1])
    check("按宽高比选画幅", p2 is not None and abs(ratio - 2.0) < 0.02,
          "ratio=%.3f" % ratio)


def test_large():
    """[2] 大 mask(1500px) 未强制 → None。"""
    print("\n[2] plan_crop 大选区跳过")
    m = rect(2048, 2048, 274, 1774, 274, 1774)
    check("force=False → None", G5.plan_crop(m, (2048, 2048)) is None)


def test_force():
    """[3] force=True 强制裁剪，四边边距 ≥ 28%。"""
    print("\n[3] plan_crop 强制裁剪")
    m = rect(2400, 2400, 450, 1950, 450, 1950)
    p = G5.plan_crop(m, (2400, 2400), margin=0.05, force=True)
    check("非 None", p is not None)
    if p:
        x0, y0, x1, y1 = p["box"]
        pads = (450 - x0, x1 - 1950, 450 - y0, y1 - 1950)
        check("四边边距 ≥ 28%", min(pads) >= 0.28 * 1500 - 1,
              "pads=%s" % (pads,))
        check("margin 提升到 0.28", abs(p["margin"] - 0.28) < 1e-9,
              "margin=%s" % p["margin"])


def test_min_period():
    """[4] 传 min_period 时裁剪边长 ≥ min_period*1.25。"""
    print("\n[4] plan_crop 面料周期")
    m = rect(1200, 1200, 450, 750, 450, 750)  # 300px
    p = G5.plan_crop(m, (1200, 1200), min_period=640)
    side = max(p["box"][2] - p["box"][0], p["box"][3] - p["box"][1])
    check("裁剪边长 ≥ 800", p is not None and side >= int(640 * 1.25),
          "side=%d" % side)


def test_prepare():
    """[5] prepare_crop：mask NEAREST 保 {0,96,255}。"""
    print("\n[5] prepare_crop 双层掩膜")
    h = w = 120
    core = rect(h, w, 30, 70, 20, 80)
    mask_img = M.two_tier_mask(Image.fromarray(core, "L"), ring_px=4)
    base = Image.fromarray(np.random.default_rng(1).integers(
        0, 256, (h, w, 3), dtype=np.uint8), "RGB")
    bc, mc = G5.prepare_crop(base, mask_img, (10, 10, 90, 80), target_side=2048)
    vals = set(np.unique(np.asarray(mc)).tolist())
    check("mask 值域严格 {0,96,255}", vals == {0, 96, 255}, str(vals))
    check("base/mask 同尺寸", bc.size == mc.size, str((bc.size, mc.size)))
    check("裁剪图被放大", bc.size[0] > 80 and bc.size[1] > 70, str(bc.size))


def test_paste():
    """[6] paste_back：mask 外（含 feather 外）逐像素等于 base。"""
    print("\n[6] paste_back 精准回贴")
    h = w = 80
    base_arr = np.random.default_rng(3).integers(0, 256, (h, w, 3), dtype=np.uint8)
    base = Image.fromarray(base_arr, "RGB")
    mask = rect(h, w, 20, 60, 20, 60)
    plan = G5.plan_crop(mask, (w, h))
    box = plan["box"]
    bc, _ = G5.prepare_crop(base, Image.fromarray(mask, "L"), box, target_side=2048)
    out = Image.fromarray(np.full((bc.height, bc.width, 3), 210, np.uint8), "RGB")

    outside = ~(mask > 0)
    res = None
    for guided in (False, True):
        res = G5.paste_back(out, base, mask, box, plan["scale"], edge_aware=guided)
        ra = np.asarray(res)
        check("edge_aware=%s：mask 外逐像素相等" % guided,
              np.array_equal(ra[outside], base_arr[outside]))
    check("结果尺寸 = base", res is not None and res.size == base.size)
    check("mask 内核被重绘结果替换",
          not np.array_equal(np.asarray(res)[25:55, 25:55], base_arr[25:55, 25:55]))


def main():
    test_small()
    test_large()
    test_force()
    test_min_period()
    test_prepare()
    test_paste()
    print("\n通过 %d 项" % PASS)
    print("全部通过" if not FAIL else "失败 %d 项: %s" % (len(FAIL), FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
