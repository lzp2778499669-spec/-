#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G2 掩膜自测：python tests/test_g2_mask.py"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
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


def test_two_tier():
    """[1] 值域严格 {0,96,255}，内核不被侵蚀，环宽只在外侧。"""
    print("\n[1] two_tier_mask 双层值域")
    m = rect(101, 97, 20, 60, 20, 70)
    out = np.asarray(M.two_tier_mask(Image.fromarray(m, "L"), ring_px=4))
    check("值域严格 {0,96,255}", set(np.unique(out).tolist()) == {0, 96, 255},
          str(np.unique(out).tolist()))
    check("内核严格 255", np.array_equal(out[20:60, 20:70], m[20:60, 20:70]))
    check("外 1px 是 96 环", out[16, 30] == 96 and out[19, 30] == 96)
    check("外 5px 归零", out[15, 30] == 0)
    check("ring_width_for color/fabric",
          M.ring_width_for((1000, 1000)) == 4
          and M.ring_width_for((1000, 1000), "fabric") == 2
          and M.ring_width_for((3000, 3000), "fabric") == 3,
          "%d/%d/%d" % (M.ring_width_for((1000, 1000)),
                        M.ring_width_for((1000, 1000), "fabric"),
                        M.ring_width_for((3000, 3000), "fabric")))


def test_carve():
    """[2] 保护区膨胀后严格置 0。"""
    print("\n[2] carve_protected 保护区挖洞")
    mask = rect(100, 100, 10, 90, 10, 90)
    prot = rect(100, 100, 40, 60, 40, 60)
    out = np.asarray(M.carve_protected(Image.fromarray(mask, "L"),
                                       Image.fromarray(prot, "L"), grow=2))
    check("保护带严格 0", np.array_equal(out[38:62, 38:62], np.zeros((24, 24), np.uint8)))
    check("带外保持 255", out[20, 20] == 255 and out[37, 50] == 255 and out[70, 70] == 255)


def test_partition():
    """[3] 相邻/重叠多选区交集严格为 0。"""
    print("\n[3] partition_adjacent_masks 切缝")
    h = w = 80
    m1 = rect(h, w, 20, 60, 10, 50)
    m2 = rect(h, w, 20, 60, 40, 70)
    for name, rgb in (("按索引", None),
                      ("按 Lab", np.full((h, w, 3), 128, np.uint8))):
        outs = M.partition_adjacent_masks([m1, m2], base_rgb=rgb, expand_px=6)
        inter = int(np.count_nonzero((outs[0] > 0) & (outs[1] > 0)))
        check(name + "：交集面积 0", inter == 0, "inter=%d" % inter)
        check(name + "：各自内核保留", outs[0][25, 15] == 255 and outs[1][25, 65] == 255)
        check(name + "：并集覆盖扩张区",
              outs[0][25, 45] > 0 or outs[1][25, 45] > 0)


def _transition_width(alpha):
    return int(np.count_nonzero((alpha > 0.0) & (alpha < 0.99)))


def test_edge_feather():
    """[4] 强边缘羽化带更窄，最外沿严格 0。"""
    print("\n[4] edge_aware_feather 边缘自适应")
    h = w = 128
    mask = rect(h, w, 32, 96, 16, 64)
    striped = np.zeros((h, w, 3), np.uint8)
    striped[:, ::8] = 255  # 竖条纹：mask 左边界 x=16 正好落在强梯度上
    flat = np.full((h, w, 3), 128, np.uint8)
    a_strong = M.edge_aware_feather(mask, striped, ring_px=6, min_feather=1.5)
    a_flat = M.edge_aware_feather(mask, flat, ring_px=6, min_feather=1.5)
    ws, wf = _transition_width(a_strong), _transition_width(a_flat)
    check("强边缘衰减快于平滑处", ws < wf, "strong=%d flat=%d" % (ws, wf))
    check("最外沿 alpha == 0.0",
          a_strong[32, 16] == 0.0 and a_strong[50, 16] == 0.0)
    check("mask 外 alpha == 0.0", a_strong[50, 15] == 0.0 and a_strong[10, 40] == 0.0)
    check("alpha 值域 [0,1]", a_strong.min() >= 0.0 and a_strong.max() <= 1.0)


def _iou(a, b):
    aa, bb = a > 0, b > 0
    return float(np.logical_and(aa, bb).sum()) / max(int(np.logical_or(aa, bb).sum()), 1)


def test_local_snap():
    """[5] 手绘偏出 5px 可吸附；纯噪点安全回退。"""
    print("\n[5] local_edge_snap 局部吸附")
    h = w = 120
    base = np.zeros((h, w, 3), np.uint8)
    base[:] = (30, 60, 90)
    base[30:80, 30:80] = (200, 180, 120)
    # 左右各偏出 5px（面积比 0.83，落在护栏 [0.75,1.35] 内）
    hand = rect(h, w, 30, 80, 25, 85)
    truth = rect(h, w, 30, 80, 30, 80)
    snap = M.local_edge_snap(hand, base, pad_px=20)
    iou = _iou(snap, truth)
    check("偏出 5px 吸附回边界", iou > 0.85, "IoU=%.3f" % iou)
    check("面积大致守恒", 0.75 <= float(snap.sum()) / float(hand.sum()) <= 1.35)

    rng = np.random.default_rng(7)
    noise = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    m2 = rect(h, w, 40, 70, 40, 70)
    back = M.local_edge_snap(m2, noise, pad_px=20)
    check("纯噪点安全回退原 mask", np.array_equal(back, m2))


def test_merge_hard():
    """[6] merge_hard 羽化带之外与 base 逐像素相等。"""
    print("\n[6] merge_hard 合成边界")
    h = w = 64
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([xx * 4, yy * 4, 128 + xx], axis=-1).astype(np.uint8)
    out = np.stack([255 - xx * 4, 255 - yy * 4,
                    np.full_like(xx, 60)], axis=-1).astype(np.uint8)
    bi, oi = Image.fromarray(base, "RGB"), Image.fromarray(out, "RGB")
    mask = rect(h, w, 16, 48, 16, 48)
    outside = ~(mask > 0)
    for guide in (False, True):
        res = np.asarray(M.merge_hard(oi, bi, mask, feather=3, base_edge_guide=guide))
        check("guide=%s：mask 外逐像素相等" % guide,
              np.array_equal(res[outside], base[outside]))
    empty = np.zeros((h, w), np.uint8)
    check("全空 mask 返回 base 副本",
          np.array_equal(np.asarray(M.merge_hard(oi, bi, empty)), np.asarray(bi)))


def main():
    test_two_tier()
    test_carve()
    test_partition()
    test_edge_feather()
    test_local_snap()
    test_merge_hard()
    print("\n通过 %d 项" % PASS)
    print("全部通过" if not FAIL else "失败 %d 项: %s" % (len(FAIL), FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
