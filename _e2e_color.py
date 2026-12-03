#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""色系替换端到端自测（一次性脚本）：走真实 HTTP 接口，含 AI 生成。

用法：
  python _e2e_color.py preview     # 只跑本地预览（毫秒级）
  python _e2e_color.py full        # 预览 + AI 生成（1~2 分钟）

输入用最近一次真实请求留下的底图 / mask / 色系（_last_preview_in.png / _last_mask_*.png）。
"""
import base64
import io
import json
import sys
import time
import urllib.request
from PIL import Image, ImageDraw

BASE = "http://127.0.0.1:8770"

# 复刻真实用例：中底渐变（紫→金）、鞋面深蓝、网布浅薄荷、品牌标浅紫
SPECS = [
    {"name": "中底", "mode": "gradient", "type": "linear", "angle": 0,
     "stops": [{"px": "#5B2C6F", "l": 0}, {"px": "#C8B23F", "l": 100}]},
    {"name": "皮革", "mode": "solid", "stops": [{"px": "#2F4F7A", "l": 0}]},
    {"name": "网布", "mode": "solid", "stops": [{"px": "#D9EDE4", "l": 0}]},
    {"name": "品牌标", "mode": "solid", "stops": [{"px": "#A691B8", "l": 0}]},
]


def card_png(spec, bw, bh):
    stops = sorted(spec["stops"], key=lambda s: s["l"])
    if len(stops) == 1 or spec.get("mode") == "solid":
        c = [int(stops[0]["px"][i:i + 2], 16) for i in (1, 3, 5)]
        im = Image.new("RGB", (bw, bh), tuple(c))
    else:
        import math
        n = 512
        arr = Image.new("RGB", (n, n))
        px = arr.load()
        ang = math.radians(float(spec.get("angle") or 0))
        for y in range(n):
            for x in range(n):
                t = (x / (n - 1) - .5) * math.cos(ang) + (y / (n - 1) - .5) * math.sin(ang) + .5
                t = min(1.0, max(0.0, t))
                # 找所在区间
                for i in range(len(stops) - 1):
                    la, lb = stops[i]["l"] / 100, stops[i + 1]["l"] / 100
                    if la <= t <= lb:
                        w = (t - la) / max(1e-6, lb - la)
                        ca = [int(stops[i]["px"][k:k + 2], 16) for k in (1, 3, 5)]
                        cb = [int(stops[i + 1]["px"][k:k + 2], 16) for k in (1, 3, 5)]
                        px[x, y] = tuple(int(ca[j] * (1 - w) + cb[j] * w) for j in range(3))
                        break
        im = arr.resize((bw, bh), Image.BILINEAR)
    b = io.BytesIO()
    im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def build_groups():
    info = json.load(open("_last_preview.json"))
    groups = []
    for gi, spec in zip(info["groups"], SPECS):
        m = Image.open(f"_last_mask_{gi['i']}.png").convert("L")
        b = io.BytesIO()
        Image.open(f"_last_mask_{gi['i']}.png").save(b, "PNG")
        murl = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
        bw = gi["bbox"][2] - gi["bbox"][0]
        bh = gi["bbox"][3] - gi["bbox"][1]
        groups.append({
            "name": spec["name"] + "·色系",
            "fabric": card_png(spec, bw, bh),
            "color_spec": dict(spec, label=spec["stops"][0]["px"]),
            "mat_name": spec["name"],
            "scale": 1, "ox": 0, "oy": 0, "rot": 0, "opacity": 1, "bright": 1,
            "mode": "repeat",
            "masks": [{"name": spec["name"], "mask": murl}],
        })
    return groups


def post(path, payload, timeout=600):
    req = urllib.request.Request(
        BASE + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def b64png(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def save_dataurl(url, path):
    Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[-1]))).save(path)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "preview"
    base = Image.open("_last_preview_in.png").convert("RGB")
    groups = build_groups()

    t0 = time.time()
    pv = post("/api/color_preview", {"base": b64png(base), "groups": groups,
                                     "material_aware": True})
    print("preview ok=%s %.2fs" % (pv.get("ok"), time.time() - t0))
    if pv.get("ok"):
        save_dataurl(pv["image"], "_e2e_preview.png")

    if mode != "full":
        return

    t0 = time.time()
    d = post("/api/generate", {
        "module": "color", "base": b64png(base), "groups": groups,
        "quality": "2k", "weight_direct": True, "texture_lock": True,
        "color_mode": True, "pbr_local": False,
    }, timeout=900)
    print("generate ok=%s %.1fs" % (d.get("ok"), time.time() - t0))
    if not d.get("ok"):
        print(d.get("msg"))
        return
    save_dataurl(d["image"], "_e2e_final.png")
    if d.get("image_raw"):
        save_dataurl(d["image_raw"], "_e2e_ai_raw.png")
    open("_e2e_prompt.txt", "w", encoding="utf-8").write(d.get("prompt") or "")
    print("prompt chars", len(d.get("prompt") or ""))
    print("color_render", json.dumps((d.get("texture_lock") or {}).get("color_render"),
                                     ensure_ascii=False))

    # 三联对比：原图 / 本地预览 / AI 成片
    ims = [("原图", base), ("本地预览(物理换色)", Image.open("_e2e_preview.png")),
           ("AI 成片(新提示词+校准)", Image.open("_e2e_final.png"))]
    box = (0, 1080, base.size[0], 2150)
    cw = 760
    tiles = []
    for tag, im in ims:
        c = im.crop(box)
        c = c.resize((cw, int(cw * c.size[1] / c.size[0])), Image.LANCZOS)
        tiles.append((tag, c))
    H = max(c.size[1] for _, c in tiles) + 26
    canvas = Image.new("RGB", (cw * len(tiles) + 8 * (len(tiles) - 1), H), "white")
    dr = ImageDraw.Draw(canvas)
    x = 0
    for tag, c in tiles:
        dr.text((x + 6, 7), tag, fill="black")
        canvas.paste(c, (x, 26))
        x += cw + 8
    canvas.save("_e2e_compare.png")
    print("saved _e2e_compare.png")


if __name__ == "__main__":
    main()
