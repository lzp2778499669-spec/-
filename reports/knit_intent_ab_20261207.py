#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Kate Spade 滑板鞋 + 米白立体针织：意图模式 2 图链路 vs 4 图 mask 链路 A/B。

依据用户 2026-12-07 Lovart 报告（Kate Spade + textile_knit_cream）：
  - 图1 = 被编辑源（geometry / identity authority）
  - 图2 = 材质参考（material / colour authority）
两臂同参，只差 intent_two_image 开关：
  - 2img_on  : intent_two_image 默认开 → 2 图 + INTENT_TWO_IMAGE_KNIT_PROMPT
  - 4img_off : intent_two_image=false → 原 4 图 weight_direct 链路（对照）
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
OUT = ROOT / "reports" / "knit_intent_ab"
API = "http://127.0.0.1:8770"
BASE = ROOT / "reports" / "_katespade_base.png"
SWATCH = ROOT / "web" / "fabrics" / "textile_knit_cream.jpg"
TARGET = ROOT / "reports" / "_katespade_target.png"
MASK = ROOT / "reports" / "_ks_mask_leather.png"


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
    ap.add_argument("--arms", default="2img_on,2img_dense,4img_off")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    base = Image.open(BASE).convert("RGB")
    fab = Image.open(SWATCH).convert("RGB")
    mask = Image.open(MASK).convert("L")

    groups = [{
        "name": "米白立体肌理针织", "mat_name": "米白立体肌理针织",
        "mat_category": "纺织",
        "fabric": b64png(fab), "scale": 1.0, "ox": 0, "oy": 0, "rot": 0.0,
        "opacity": 1.0, "bright": 1.0, "mode": "repeat",
        "masks": [{"name": "皮革裁片", "mask": b64png(mask)}],
    }]

    rows = []
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        payload = {
            "module": "fabric", "base": b64png(base), "groups": groups,
            "quality": "2k", "weight_direct": True, "pbr_local": False,
            "intent_prompt": True,
            "intent_two_image": (arm != "4img_off"),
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
        row = dict(arm=arm, wall=wall, pipeline=d.get("pipeline"),
                   mat_type=d.get("mat_type"), prompt_chars=len(prompt),
                   rib_count=("5-8 dark rib columns" in prompt or "18-24 dark rib columns" in prompt),
                   dense="18-24 dark rib columns" in prompt,
                   low_pile="LOW-PILE GROUND" in prompt,
                   pile_not_knit="it is PILE, not knit" in prompt)
        rows.append(row)
        print(f"[{arm}] ok {wall}s pipeline={row['pipeline']} mat={row['mat_type']} "
              f"chars={row['prompt_chars']} rib={row['rib_count']} "
              f"lowpile={row['low_pile']}")

    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    ims = [("原鞋", base), ("Lovart目标", Image.open(TARGET).convert("RGB"))]
    for r in rows:
        p = OUT / f"final_{r['arm']}.png"
        if p.exists():
            ims.append((r["arm"], Image.open(p).convert("RGB")))
    if len(ims) >= 2:
        h = 760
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
