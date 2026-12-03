#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""色系替换 · 新物理渲染 vs 旧 LAB 换色 的对比自测（一次性脚本）。

用最近一次预览的底图 + mask + 色卡，跑三种渲染：
  A 旧算法（server.colorize_regions）
  B 新物理引擎（color_render.recolor，光照源=原图）
  C 新引擎 + 成片校准（模拟 AI 成片被画平后，用原图借光照）
输出 _cmp_color_engine.png
"""
import json
import numpy as np
from PIL import Image, ImageDraw

import server
import color_render
import color_material


def card_from_spec(spec, bw, bh):
    """按 color_spec 生成一张竖向/横向渐变色卡（和前端 gradSwatchDataURL 等价）。"""
    stops = spec.get("stops") or [{"px": "#888888", "l": 0}]
    stops = sorted(stops, key=lambda s: s.get("l", 0))
    n = 256
    arr = np.zeros((n, n, 3), np.float32)
    if len(stops) == 1 or (spec.get("mode") == "solid"):
        c = stops[0]["px"].lstrip("#")
        arr[:] = [int(c[i:i + 2], 16) for i in (0, 2, 4)]
    else:
        import math
        ang = math.radians(float(spec.get("angle") or 0))
        yy, xx = np.mgrid[0:n, 0:n] / (n - 1)
        if (spec.get("type") or "linear") == "radial":
            t = np.clip(np.hypot(xx - .5, yy - .5) / 0.707, 0, 1)
        else:
            t = np.clip((xx - .5) * math.cos(ang) + (yy - .5) * math.sin(ang) + .5, 0, 1)
        for i in range(len(stops) - 1):
            a, b = stops[i], stops[i + 1]
            la, lb = a.get("l", 0) / 100.0, b.get("l", 0) / 100.0
            if lb <= la:
                continue
            m = (t >= la) & (t <= lb)
            ca = np.array([int(a["px"].lstrip("#")[j:j + 2], 16) for j in (0, 2, 4)], np.float32)
            cb = np.array([int(b["px"].lstrip("#")[j:j + 2], 16) for j in (0, 2, 4)], np.float32)
            w = ((t[m] - la) / (lb - la))[:, None]
            arr[m] = ca * (1 - w) + cb * w
    return Image.fromarray(np.uint8(np.clip(arr, 0, 255))).resize((bw, bh), Image.BILINEAR)


def main():
    base = Image.open("_last_preview_in.png").convert("RGB")
    W, H = base.size
    info = json.load(open("_last_preview.json"))
    scale = min(W, H) / 2048.0

    items, old_groups = [], []
    for g in info["groups"]:
        i = g["i"]
        m = np.asarray(Image.open(f"_last_mask_{i}.png").convert("L")) > 127
        if m.sum() < 64:
            continue
        spec = {"mode": "gradient", "type": "linear", "angle": 0,
                "stops": [{"px": x, "l": k * 100 // max(1, 1)} for k, x in
                          enumerate([s.strip().split()[-1] for s in g["color"].split("→")])]}
        # 上面只是为了拿到两个颜色，角度按渐变方向给 0（不影响物理对比）
        bw, bh = g["bbox"][2] - g["bbox"][0], g["bbox"][3] - g["bbox"][1]
        card = card_from_spec(spec, bw, bh)
        cls, sub, src = color_material.classify_patch(
            np.asarray(base)[m], g["name"])
        preset = color_material.preset_for(sub or None, cls, scale)
        print(f"g{i} {g['name']}: class={cls}({preset['class_cn']}) sub={sub} src={src}")
        items.append({"mask": m, "card": card, "preset": preset,
                      "seed": color_material.type_from_region(g["name"]) and 7 or 11,
                      "name": g["name"]})

    # A 旧算法
    old_groups = []
    for it in items:
        import io, base64
        b = io.BytesIO(); it["card"].save(b, "PNG")
        old_groups.append({"name": it["name"], "mask": it["mask"],
                           "fabric": "data:image/png;base64," + base64.b64encode(b.getvalue()).decode(),
                           "color_spec": {"mode": "solid", "stops": [{"px": "#888888"}]},
                           "bright": 1.0})
    old = server.colorize_regions(base, old_groups)
    old.save("_cmp_color_old.png")

    # B 新引擎
    from PIL import Image as _I
    new, meta = color_render.recolor(base, items)
    new.save("_cmp_color_new.png")
    print("meta", json.dumps(meta, ensure_ascii=False)[:600])

    for it in items:
        print(it["name"], color_render.flatness(new, base, it["mask"], it["preset"]),
              "| old:", color_render.flatness(old, base, it["mask"], it["preset"]),
              "| stats_old", {k: round(v, 4) for k, v in color_render.surface_stats(old, it["mask"]).items()},
              "stats_new", {k: round(v, 4) for k, v in color_render.surface_stats(new, it["mask"]).items()},
              "stats_base", {k: round(v, 4) for k, v in color_render.surface_stats(base, it["mask"]).items()})

    # 拼对比图
    crops = []
    x0, y0, x1, y1 = 0, 1100, W, 2150
    for im, tag in ((base, "原图"), (old, "旧: 加法 LAB"), (new, "新: 物理染色")):
        c = im.crop((x0, y0, x1, y1)).resize((900, int(900 * (y1 - y0) / (x1 - x0))), Image.LANCZOS)
        crops.append((c, tag))
    w = 900
    hh = sum(c.size[1] + 26 for c, _ in crops)
    canvas = Image.new("RGB", (w, hh), "white")
    d = ImageDraw.Draw(canvas)
    y = 0
    for c, tag in crops:
        d.text((8, y + 6), tag, fill="black")
        canvas.paste(c, (0, y + 26))
        y += c.size[1] + 26
    canvas.save("_cmp_color_engine.png")
    print("saved _cmp_color_engine.png")


if __name__ == "__main__":
    main()
