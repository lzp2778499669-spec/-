#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端：选区故意「没画到边界」，看生成的成片有没有把那圈补齐。

做法：真实底图 + 真实 mask，把「皮革·鞋面」那块内缩 30px（模拟用户没涂到边），
跑 /api/generate(color_mode)，然后量「内缩掉的那圈」在成片里有没有被染色。
"""
import base64
import io
import json

import numpy as np
from PIL import Image, ImageFilter

import _e2e_color as E

BASE = Image.open("_last_preview_in.png").convert("RGB")


def shrink(mask, px):
    m = Image.fromarray((mask * 255).astype(np.uint8))
    for _ in range(max(1, px // 2)):
        m = m.filter(ImageFilter.MinFilter(3))
    return np.asarray(m) > 127


def durl(im):
    b = io.BytesIO()
    Image.fromarray((im * 255).astype(np.uint8)).save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    info = json.load(open("_last_preview.json"))
    groups = E.build_groups()
    # 找到「皮革」那组，把它的位图 mask 内缩
    target = None
    for g, spec in zip(groups, E.SPECS):
        if spec["name"] == "皮革":
            target = (g, spec)
            break
    mi = [x["i"] for x in info["groups"] if x["name"] == "皮革·色系"]
    gi = mi[0] if mi else 1
    full = np.asarray(Image.open(f"_last_mask_{gi}.png").convert("L")) > 127
    small = shrink(full, 30)
    gap = full & ~small
    target[0]["masks"] = [{"name": "皮革", "mask": durl(small)}]
    print("皮革组：原 %dpx → 内缩后 %dpx（漏在外面的边 %dpx）"
          % (full.sum(), small.sum(), gap.sum()))

    d = E.post("/api/generate", {
        "module": "color", "base": E.b64png(BASE), "groups": groups,
        "quality": "2k", "weight_direct": True, "texture_lock": True,
        "color_mode": True, "pbr_local": False,
    }, timeout=900)
    print("generate ok=%s" % d.get("ok"))
    if not d.get("ok"):
        print(d.get("msg"))
        return
    E.save_dataurl(d["image"], "_e2e_shrunk_final.png")
    tl = d.get("texture_lock") or {}
    print("mask_refine:", json.dumps(tl.get("mask_refine"), ensure_ascii=False))
    print("color_fill :", json.dumps(tl.get("color_fill"), ensure_ascii=False))

    out = np.asarray(Image.open("_e2e_shrunk_final.png").convert("RGB"), np.float32)
    b = np.asarray(BASE, np.float32)
    moved = (np.abs(out - b).max(axis=2) > 12)
    print("\n那一圈「没画到」的边上：被换色 %.1f%%（补全前应为 0%%，AI 只看白区）"
          % (100.0 * moved[gap].mean()))
    print("原选区内部：被换色 %.1f%%（本来应有）" % (100.0 * moved[small].mean()))

    # 边界羽化：user mask 内 / 外扩圈 内 / 圈外，三档的改动强度应该是 强 → 弱 → 0
    def band(mask, k):
        a = mask
        for _ in range(k):
            a = np.asarray(Image.fromarray((a * 255).astype(np.uint8))
                           .filter(ImageFilter.MaxFilter(3))) > 127
        return a
    d = np.abs(out - b).mean(axis=2)
    inner = shrink(small, 6)
    ring = band(small, 28) & ~small
    far = band(small, 44) & ~band(small, 28)
    print("\n边界三档的平均改动量（0-255）：")
    print("  选区内(内缩6px)  %.2f" % d[inner].mean())
    print("  外扩圈(0~28px)   %.2f  ← 应有值、且介于两者之间" % d[ring].mean())
    print("  圈外(28~44px)    %.2f  ← 应≈0（羽化到 0 后就是原图）" % d[far].mean())

    # 对照图：原图 / 成片
    y0, y1 = 1100, 2000
    x0, x1 = 120, 1780
    a = Image.fromarray(b.astype(np.uint8)).crop((x0, y0, x1, y1))
    c = Image.open("_e2e_shrunk_final.png").convert("RGB").crop((x0, y0, x1, y1))
    from PIL import ImageDraw
    w = 780
    a = a.resize((w, int(w * a.size[1] / a.size[0])), Image.LANCZOS)
    c = c.resize(a.size, Image.LANCZOS)
    cv = Image.new("RGB", (w * 2 + 8, a.size[1] + 26), "white")
    dr = ImageDraw.Draw(cv)
    dr.text((6, 7), "原图", fill="black")
    dr.text((w + 14, 7), "成片（选区故意内缩 30px）", fill="black")
    cv.paste(a, (0, 26)); cv.paste(c, (w + 8, 26))
    cv.save("_e2e_shrunk_cmp.png")
    print("saved _e2e_shrunk_cmp.png")


if __name__ == "__main__":
    main()
