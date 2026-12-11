#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""毛绒意图模板 A/B：同一双鞋 + 同一块银灰长毛，只差 intent_fur_tpl。

arm=grain : intent_fur_tpl=false —— 旧意图模板（通篇 grain/nodule，把毛绒画成平面贴图）
arm=pile  : intent_fur_tpl=true  —— 新毛绒模板（立体毛丝/暗缝/飞毛）

两臂都走完整 server 管线，intent_prompt=true、跳过后处理，保证只差模板这一处变量。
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
OUT = ROOT / "reports" / "fur_intent_ab"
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
    ap.add_argument("--arms", default="grain,pile")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    base = Image.open(ROOT / "reports" / "_viamarte_base.png").convert("RGB")
    mask = Image.open(ROOT / "reports" / "_viamarte_mask_leather.png").convert("L")

    groups = [{
        "name": "银灰长毛皮草",
        "mat_name": "银灰长毛皮草",
        "mat_category": "毛皮皮毛一体",
        "fabric": b64png(Image.open(ROOT / "web" / "fabrics" / "fur_silver_long.jpg").convert("RGB")),
        "scale": 1.0, "ox": 0, "oy": 0, "rot": 0.0, "opacity": 1.0, "bright": 1.0,
        "mode": "repeat",
        "masks": [{"name": "皮革裁片", "mask": b64png(mask)}],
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
        # 判据：新模板应无 grain/nodule，且含 pile/strand/hair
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
        h = 700
        th = [(t, im.resize((int(im.width * h / im.height), h), Image.LANCZOS)) for t, im in ims]
        W = sum(i.width for _, i in th) + 16 * (len(th) - 1)
        c = Image.new("RGB", (W, h + 34), "white")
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
