#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""NUOSMIQ 德训鞋 + 银灰长毛：意图写法 grain vs pile A/B。

按用户 2026-12-07 报告的语义切分：
  Figure 1 = 图1 鞋（geometry / identity authority）
  Figure 2 = 图2 毛（material / colour authority）
两臂都走完整 server 管线，intent_prompt=true、跳过后处理，只差模板这一处变量。
"""
import argparse
import base64
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "nuosmiq_fur_ab"
API = "http://127.0.0.1:8770"
BASE = ROOT / "reports" / "_nuosmiq_base.png"
SWATCH = ROOT / "web" / "fabrics" / "fur_silver_long.jpg"


def b64png(im):
    b = io.BytesIO()
    im.convert("RGB").save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def save_dataurl(url, path):
    Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[-1]))).convert("RGB").save(path)


def post(path, payload, timeout=1200):
    rq = urllib.request.Request(
        API + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="grain,pile")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    base = Image.open(BASE).convert("RGB")
    W, H = base.size

    # 1) 调分割接口，光栅化 leather 裁片
    b = io.BytesIO()
    base.save(b, "JPEG", quality=92)
    seg = post("/api/seg", {"base64_string": base64.b64encode(b.getvalue()).decode()}, timeout=400)
    (OUT / "seg.json").write_text(json.dumps(seg, ensure_ascii=False, indent=1), encoding="utf-8")
    if seg.get("code") != 0:
        print("seg fail:", str(seg.get("msg"))[:200])
        return 1
    print("seg parts:", [(m["nameE"], round(m["score"], 2)) for m in seg["masks"]])

    masks = {}
    for m in seg["masks"]:
        mi = Image.new("L", (W, H), 0)
        dr = ImageDraw.Draw(mi)
        pts = [(float(q[0]), float(q[1])) for q in m["maskCoords"]]
        if len(pts) >= 3:
            dr.polygon(pts, fill=255)
        masks[m["nameE"]] = mi
        mi.save(OUT / f"mask_{m['nameE']}.png")

    leather = masks.get("leather")
    if leather is None:
        print("no leather mask; available:", list(masks))
        return 1
    leather.save(OUT / "mask_leather.png")

    groups = [{
        "name": "银灰长毛皮草",
        "mat_name": "银灰长毛皮草",
        "mat_category": "毛皮皮毛一体",
        "fabric": b64png(Image.open(SWATCH).convert("RGB")),
        "scale": 1.0, "ox": 0, "oy": 0, "rot": 0.0, "opacity": 1.0, "bright": 1.0,
        "mode": "repeat",
        "masks": [{"name": "皮革裁片", "mask": b64png(leather)}],
    }]

    rows = []
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        payload = {
            "module": "fabric", "base": b64png(base), "groups": groups,
            "quality": "2k", "weight_direct": True, "pbr_local": False,
            "intent_prompt": True,
            "intent_fur_tpl": (arm != "grain"),
        }
        t0 = time.time()
        try:
            d = post("/api/generate", payload)
        except Exception as e:
            print(f"[{arm}] ERR {type(e).__name__}: {str(e)[:160]}")
            continue
        wall = round(time.time() - t0, 1)
        if not d.get("ok"):
            print(f"[{arm}] fail: {str(d.get('msg'))[:160]}")
            continue
        save_dataurl(d["image"], OUT / f"final_{arm}.png")
        if d.get("image_raw"):
            save_dataurl(d["image_raw"], OUT / f"raw_{arm}.png")
        prompt = d.get("prompt") or ""
        (OUT / f"prompt_{arm}.txt").write_text(prompt, encoding="utf-8")
        low = prompt.lower()
        row = dict(arm=arm, wall=wall, prompt_chars=len(prompt),
                   grain=low.count("grain"), pile=low.count("pile"),
                   hair=low.count("hair"), strand=low.count("strand"))
        rows.append(row)
        print(f"[{arm}] ok {wall}s chars={row['prompt_chars']} "
              f"grain={row['grain']} pile={row['pile']} hair={row['hair']}")

    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    ims = [("base", base)]
    for r in rows:
        p = OUT / f"final_{r['arm']}.png"
        if p.exists():
            ims.append((f"fur_tpl={r['arm']}", Image.open(p).convert("RGB")))
    if len(ims) >= 2:
        h = 800
        th = [(t, im.resize((int(im.width * h / im.height), h), Image.LANCZOS)) for t, im in ims]
        Wc = sum(i.width for _, i in th) + 16 * (len(th) - 1)
        c = Image.new("RGB", (Wc, h + 34), "white")
        dr = ImageDraw.Draw(c)
        x = 0
        for t, im in th:
            c.paste(im, (x, 34))
            dr.text((x + 8, 12), t, fill=(0, 0, 0))
            x += im.width + 16
        c.save(OUT / "compare.png")
        print("saved", OUT / "compare.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
