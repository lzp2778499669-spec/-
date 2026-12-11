#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端到端验证：走 /api/generate（网页真实路径），确认毛绒走 2 图链路出立体毛丝。"""
import base64
import io
import json
import time
import urllib.request
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports" / "intent_two_image_e2e"
API = "http://127.0.0.1:8770"


def b64png(im):
    b = io.BytesIO()
    im.convert("RGB").save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def save(url, path):
    Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[-1]))).convert("RGB").save(path)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    base = Image.open(ROOT / "reports" / "_nuosmiq_base.png").convert("RGB")
    mask = Image.open(ROOT / "reports" / "nuosmiq_fur_ab" / "mask_leather.png").convert("L")
    fab = Image.open(ROOT / "web" / "fabrics" / "fur_silver_long.jpg").convert("RGB")
    groups = [{
        "name": "银灰长毛皮草", "mat_name": "银灰长毛皮草",
        "mat_category": "毛皮皮毛一体",
        "fabric": b64png(fab), "scale": 1.0, "ox": 0, "oy": 0,
        "rot": 0.0, "opacity": 1.0, "bright": 1.0, "mode": "repeat",
        "masks": [{"name": "皮革裁片", "mask": b64png(mask)}],
    }]
    payload = {
        "module": "fabric", "base": b64png(base), "groups": groups,
        "quality": "2k", "weight_direct": True,
        "intent_prompt": True,   # 网页勾选框状态
    }
    rq = urllib.request.Request(
        API + "/api/generate",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(rq, timeout=600) as r:
        d = json.loads(r.read().decode("utf-8"))
    print("wall", round(time.time() - t0, 1), "ok", d.get("ok"),
          "pipeline", d.get("pipeline"), "msg", str(d.get("msg"))[:120])
    if not d.get("ok"):
        return
    save(d["image"], OUT / "final.png")
    save(d["image_raw"], OUT / "raw.png")
    (OUT / "prompt.txt").write_text(d.get("prompt") or "", encoding="utf-8")
    print("prompt chars", len(d.get("prompt") or ""))
    print("saved", OUT)


if __name__ == "__main__":
    main()
