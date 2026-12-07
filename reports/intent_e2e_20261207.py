#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""intent_e2e — 走完整 server 管线，验证 intent_prompt 开关在真实链路里的效果。

用 Via Marte 基准鞋 + 皮革选区 + web/fabrics/leather_lychee_orange.jpg。
默认跑两臂：intent_prompt=false（旧模板）与 true（Lovart 意图模板）。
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
OUT = ROOT / "reports" / "intent_e2e"
API = "http://127.0.0.1:8770"


def b64png(im):
    b = io.BytesIO()
    im.convert("RGB").save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def save_dataurl(url, path):
    Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[-1]))).convert("RGB").save(path)


def post(path, payload, timeout=1200):
    rq = urllib.request.Request(
        API + path, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="off,on")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    base = Image.open(ROOT / "reports" / "_viamarte_base.png").convert("RGB")
    mask = Image.open(ROOT / "reports" / "_viamarte_mask_leather.png").convert("L")
    W, H = base.size

    groups = [{
        "name": "橙红荔枝纹皮革",
        "mat_name": "橙红荔枝纹皮革",
        "mat_category": "leather",
        "fabric": b64png(Image.open(ROOT / "web" / "fabrics" / "leather_lychee_orange.jpg").convert("RGB")),
        "scale": 1.0, "ox": 0, "oy": 0, "rot": 0.0, "opacity": 1.0, "bright": 1.0,
        "mode": "repeat",
        "masks": [{"name": "皮革裁片", "mask": b64png(mask)}],
    }]

    rows = []
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        intent = (arm == "on")
        payload = {
            "module": "fabric", "base": b64png(base), "groups": groups,
            "quality": "2k", "weight_direct": True, "pbr_local": False,
            "intent_prompt": intent,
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
        (OUT / f"prompt_{arm}.txt").write_text(d.get("prompt") or "", encoding="utf-8")
        met = d.get("meta") or {}
        row = dict(arm=arm, intent=intent, wall=wall,
                   prompt_chars=len(d.get("prompt") or ""),
                   n_images=d.get("n_images") or met.get("n_images"))
        rows.append(row)
        print(f"[{arm}] ok {wall}s chars={row['prompt_chars']} images={row['n_images']}")

    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    ims = [("base", base)]
    for r in rows:
        p = OUT / f"final_{r['arm']}.png"
        if p.exists():
            ims.append((f"intent={r['arm']}", Image.open(p).convert("RGB")))
    if len(ims) >= 2:
        h = 700
        th = [(t, im.resize((int(im.width * h / im.height), h), Image.LANCZOS)) for t, im in ims]
        W2 = sum(i.width for _, i in th) + 16 * (len(th) - 1)
        c = Image.new("RGB", (W2, h + 34), "white")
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
