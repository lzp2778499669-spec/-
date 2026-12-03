#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""1:1 放大看材质差异：同一支色号，四种材质色感下的皮革/中底局部。"""
import base64
import io

import numpy as np
from PIL import Image, ImageDraw

import _e2e_color as E

BASE = Image.open("_last_preview_in.png").convert("RGB")
BOXES = {"皮革区": (300, 1250, 900, 1700), "中底区": (400, 1750, 1000, 2050)}


def run(matcls):
    groups = E.build_groups()
    for g in groups:
        g["mat_class"] = matcls
    pv = E.post("/api/color_preview", {"base": E.b64png(BASE), "groups": groups,
                                       "material_aware": True})
    im = Image.open(io.BytesIO(base64.b64decode(pv["image"].split(",", 1)[-1]))).convert("RGB")
    im.save("_mc_%s.png" % (matcls or "auto"))
    return im


def stats(im, matcls):
    """在皮革组 mask 内量：L* 标准差（立体感）、高光占比（>92 分位）、梯度能量。"""
    m = np.asarray(Image.open("_last_mask_1.png").convert("L"), np.float32) > 127
    a = np.asarray(im, np.float32) / 255.0
    L = (0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2])
    L = np.where(L <= 0.04045, L / 12.92, ((L + 0.055) / 1.055) ** 2.4) ** (1 / 3) * 116 - 16
    v = L[m]
    gg = np.abs(np.diff(L, axis=0)) * m[1:, :]
    print("  %-16s L* 均值 %5.1f · L* 标准差 %5.2f · 高光像素占比 %4.1f%% · 梯度能量 %.3f"
          % (matcls or "自动", v.mean(), v.std(), 100.0 * (v > 82).mean(), gg[m[1:, :]].mean()))


if __name__ == "__main__":
    outs = {}
    for mc in ("", "natural_leather", "textile", "rubber"):
        outs[mc] = run(mc)
    print("皮革组统计（同一支深蓝色号）:")
    for mc, im in outs.items():
        stats(im, mc)

    for tag, box in BOXES.items():
        tiles = [(mc or "自动", im.crop(box)) for mc, im in outs.items()]
        w, h = tiles[0][1].size
        cv = Image.new("RGB", (w * len(tiles) + 6 * (len(tiles) - 1), h + 24), "white")
        dr = ImageDraw.Draw(cv)
        x = 0
        for name, t in tiles:
            dr.text((x + 6, 6), "%s · %s" % (tag, name), fill="black")
            cv.paste(t, (x, 24))
            x += w + 6
        cv.save("_mc_zoom_%s.png" % ("vamp" if tag == "皮革区" else "sole"))
        print("saved _mc_zoom_%s.png" % ("vamp" if tag == "皮革区" else "sole"))
