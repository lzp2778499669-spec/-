#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""两个修复的自测：
  A) 用户手改过的选区，实心化不许把抠掉的块补回来（user_edited）
  B) 色系「区域补全」：模型漏染的部分，用同一支色卡按原图光影补上
"""
import io
import json

import numpy as np
from PIL import Image, ImageDraw

import server as S

BASE = Image.open("_last_preview_in.png").convert("RGB")
W, H = BASE.size
CARD = Image.new("RGB", (256, 256), (0x2F, 0x4F, 0x7A))     # 深蓝
B64 = "data:image/png;base64," + __import__("base64").b64encode(
    (lambda b: (CARD.save(b, "PNG"), b.getvalue())[1])(io.BytesIO())).decode()


def ring_mask():
    """模拟「选区里把鞋面那块抠掉了」：大块实心 + 中间挖一个大方洞。"""
    m = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(m)
    d.rectangle([200, 1100, 1600, 1900], fill=255)
    d.rectangle([700, 1350, 1150, 1700], fill=0)      # 抠掉的「鞋面」
    return np.asarray(m) > 127


def hole_only(m):
    """只看洞内部（避开边界 6px）。"""
    inner = np.zeros(m.shape, bool)
    inner[1360:1690, 710:1140] = True
    return inner


def colourcase(user_edited):
    g = {"fabric": B64, "mask": ring_mask(), "polys": [],
         "name": "鞋面·色系", "mat_name": "鞋面",
         "user_edited": user_edited,
         "color_spec": {"mode": "solid", "stops": [{"px": "#2F4F7A", "l": 0}]}}
    out = S.colorize_regions(BASE, [g], texture=0.9, cap=26, material_aware=True)
    o = np.asarray(out, np.float32)
    b = np.asarray(BASE, np.float32)
    hole = hole_only(ring_mask())
    moved = (np.abs(o - b).max(axis=2) > 8)[hole]
    return out, float(moved.mean())


if __name__ == "__main__":
    print("A) 实心化 vs 用户手改：")
    _, r0 = colourcase(False)
    _, r1 = colourcase(True)
    print("   user_edited=false → 洞内被染比例 %.1f%%（应为 100%%，分割孔洞照补）" % (r0 * 100))
    print("   user_edited=true  → 洞内被染比例 %.1f%%（应为 0%%，用户抠掉的保持原样）" % (r1 * 100))
    ok_a = r1 < 0.02 and r0 > 0.9
    print("   结论:", "通过" if ok_a else "未通过")

    print("\nB) 区域补全（模拟模型只染了下半段）：")
    g = {"fabric": B64, "mask": ring_mask(), "polys": [], "name": "鞋面·色系",
         "mat_name": "鞋面", "user_edited": True,
         "color_spec": {"mode": "solid", "stops": [{"px": "#2F4F7A", "l": 0}]}}
    full = S.colorize_regions(BASE, [g], texture=0.9, cap=26, material_aware=True)
    # 造一个「AI 只染了上半段」的成片：下半段回填原图
    a = np.asarray(full, np.float32).copy()
    b = np.asarray(BASE, np.float32)
    a[1600:, :, :] = b[1600:, :, :]
    partial = Image.fromarray(np.uint8(np.clip(a, 0, 255)))
    fixed, meta = S._color_fill_uncovered(partial, BASE, [g], {})
    print("   meta:", json.dumps(meta, ensure_ascii=False))
    f = np.asarray(fixed, np.float32)
    low = (np.arange(H) >= 1620)[:, None] & ring_mask()
    moved_before = (np.abs(a - b).max(axis=2) > 8)[low].mean()
    moved_after = (np.abs(f - b).max(axis=2) > 8)[low].mean()
    print("   下半段被染比例：补全前 %.1f%% → 补全后 %.1f%%" % (moved_before * 100, moved_after * 100))
    print("   结论:", "通过" if moved_after > 0.9 * moved_before + 0.3 else "未通过")

    # 对照图
    cmp = Image.new("RGB", (W // 4 * 3 + 16, H // 4 + 24), "white")
    dr = ImageDraw.Draw(cmp)
    for i, (tag, im) in enumerate([("原图", BASE), ("只染一半(模拟AI)", partial), ("补全后", fixed)]):
        im2 = im.resize((W // 4, H // 4), Image.LANCZOS)
        dr.text((i * (W // 4 + 8) + 4, 6), tag, fill="black")
        cmp.paste(im2, (i * (W // 4 + 8), 24))
    cmp.save("_test_fill.png")
    print("\nsaved _test_fill.png")
