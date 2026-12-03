#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""材质色感（mat_class）透传自测：同一张图、同一支色号，只改材质类，
输出应当明显不同 —— 证明「同一支色号在不同面料上不是同一种颜色」真的生效。"""
import base64
import io
import json

import numpy as np
from PIL import Image

import _e2e_color as E

BASE = Image.open("_last_preview_in.png").convert("RGB")


def run(matcls):
    groups = E.build_groups()
    for g in groups:
        g["mat_class"] = matcls
    t0 = E.time.time()
    pv = E.post("/api/color_preview", {"base": E.b64png(BASE), "groups": groups,
                                       "material_aware": True})
    if not pv.get("ok"):
        print("  preview 失败", matcls, pv.get("msg"))
        return None
    im = Image.open(io.BytesIO(base64.b64decode(pv["image"].split(",", 1)[-1]))).convert("RGB")
    print("  %-18s %.2fs" % (matcls or "(auto)", E.time.time() - t0))
    return im


if __name__ == "__main__":
    outs = {}
    for m in ("", "textile", "rubber", "natural_leather"):
        outs[m] = run(m)

    ref = outs[""]
    print("\n与自动判定相比，逐类平均绝对差（0-255）:")
    for k, im in outs.items():
        if not k or im is None:
            continue
        a = np.asarray(ref, np.float32)
        b = np.asarray(im, np.float32)
        d = np.abs(a - b)
        # 只统计真的变了的地方，避免被大片未改区域拉低
        changed = d.mean(axis=2) > 1.5
        print("  %-18s 全图 %.2f · 变化区 %.2f · 变化占比 %.1f%%"
              % (k, d.mean(), d[changed].mean() if changed.any() else 0,
                 100.0 * changed.mean()))

    # 拼一张对比图（截中底+鞋面那段）
    tiles = [(k or "自动", im) for k, im in outs.items() if im is not None]
    box = (0, 1080, BASE.size[0], 2150)
    cw = 640
    cs = []
    for tag, im in tiles:
        c = im.crop(box)
        cs.append((tag, c.resize((cw, int(cw * c.size[1] / c.size[0])), Image.LANCZOS)))
    from PIL import ImageDraw
    H = max(c.size[1] for _, c in cs) + 26
    cv = Image.new("RGB", (cw * len(cs) + 8 * (len(cs) - 1), H), "white")
    dr = ImageDraw.Draw(cv)
    x = 0
    for tag, c in cs:
        dr.text((x + 6, 7), "mat_class=" + tag, fill="black")
        cv.paste(c, (x, 26))
        x += cw + 8
    cv.save("_test_matclass.png")
    print("\nsaved _test_matclass.png")
