#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""intent_v3 Phase 1 第一步验证：加「半透明高亮选区图」当第 3 图，会不会退化成平面贴图。

同一双 NUOSMIQ 德训鞋 + 同一块银灰长毛 + 同一选区，只换链路：
  arm two_img  : intent_prompt=true（原鞋 + Swatch，2 图，已证立体）
  arm v3       : intent_v3=true（原鞋 + Swatch + 高亮选区图，3 图）

通过标准：v3 的毛丝立体感不低于 2 图，且无「高亮色被吸收」的品红残影。
"""
import base64
import io
import json
import sys
import time
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import intent_fabric  # noqa: E402

OUT = ROOT / "reports" / "intent_v3_probe"
API = "http://127.0.0.1:8770"
BASE = ROOT / "reports" / "_nuosmiq_base.png"
MASK = ROOT / "reports" / "nuosmiq_fur_ab" / "mask_leather.png"
SWATCH = ROOT / "web" / "fabrics" / "fur_silver_long.jpg"


def b64png(im):
    b = io.BytesIO()
    im.convert("RGB").save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def save(url, path):
    Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[-1]))).convert("RGB").save(path)


def post(path, payload, timeout=900):
    rq = urllib.request.Request(
        API + path,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="two_img,v3")
    ap.add_argument("--alpha", type=float, default=0.28)
    ap.add_argument("--fly", type=int, default=18,
                    help="剪影外飞毛的额外放行半径（px），0 表示不放行")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    base = Image.open(BASE).convert("RGB")
    mask = Image.open(MASK).convert("L")
    fab = Image.open(SWATCH).convert("RGB")

    # 本地先出一份高亮图存档（与链路内部同算法），便于目视检查高亮是否清晰
    overlay, legend = intent_fabric.build_highlight_overlay(
        base, [mask], [intent_fabric.mean_swatch_rgb(fab)], alpha=a.alpha)
    overlay.save(OUT / "fig3_overlay.png")
    print("legend:", legend, "overlay:", OUT / "fig3_overlay.png")

    groups = [{
        "name": "银灰长毛皮草", "mat_name": "银灰长毛皮草",
        "mat_category": "毛皮皮毛一体",
        "fabric": b64png(fab), "scale": 1.0, "ox": 0, "oy": 0,
        "rot": 0.0, "opacity": 1.0, "bright": 1.0, "mode": "repeat",
        "masks": [{"name": "皮革裁片", "mask": b64png(mask)}],
    }]
    common = {"module": "fabric", "base": b64png(base), "groups": groups,
              "quality": "2k", "weight_direct": True}

    arms = {
        "two_img": {"intent_prompt": True},
        "v3": {"intent_v3": True, "intent_highlight_alpha": a.alpha},
        # 剪影外飞毛：pad + flyaway 同时给，冻结边界跟随扩后掩膜
        "v3_fly": {"intent_v3": True, "intent_highlight_alpha": a.alpha,
                   "intent_v3_pad": 10, "intent_v3_flyaway": a.fly},
    }
    rows = []
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        payload = dict(common)
        payload.update(arms[arm])
        t0 = time.time()
        try:
            d = post("/api/generate", payload)
        except Exception as e:  # noqa: BLE001
            print(f"[{arm}] HTTP FAIL {type(e).__name__}: {str(e)[:200]}")
            rows.append(dict(arm=arm, ok=False, error=str(e)[:200]))
            continue
        wall = round(time.time() - t0, 1)
        if not d.get("ok"):
            print(f"[{arm}] APP FAIL {str(d.get('msg'))[:200]}")
            rows.append(dict(arm=arm, ok=False, error=str(d.get("msg"))[:200]))
            continue
        save(d["image"], OUT / f"final_{arm}.png")
        if d.get("image_raw"):
            save(d["image_raw"], OUT / f"raw_{arm}.png")
        (OUT / f"prompt_{arm}.txt").write_text(d.get("prompt") or "", encoding="utf-8")
        rows.append(dict(arm=arm, ok=True, wall=wall,
                         pipeline=d.get("pipeline"),
                         prompt_chars=len(d.get("prompt") or ""),
                         n_calls=d.get("gen", {}).get("n_calls") or d.get("n_calls")))
        print(f"[{arm}] ok {wall}s pipeline={d.get('pipeline')} "
              f"chars={len(d.get('prompt') or '')}")

    (OUT / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    ims = [("original", base), ("Figure 3 (highlight)", overlay)]
    ims += [(f"{r['arm']}", Image.open(OUT / f"final_{r['arm']}.png").convert("RGB"))
            for r in rows if r.get("ok")]
    if len(ims) >= 2:
        h = 720
        th = [(t, im.resize((int(im.width * h / im.height), h), Image.LANCZOS))
              for t, im in ims]
        W = sum(i.width for _, i in th) + 14 * (len(th) - 1)
        c = Image.new("RGB", (W, h + 36), "white")
        dr = ImageDraw.Draw(c)
        x = 0
        for t, im in th:
            c.paste(im, (x, 36))
            dr.text((x + 8, 14), t, fill=(0, 0, 0))
            x += im.width + 14
        c.save(OUT / "compare.png")
        print("saved", OUT / "compare.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
