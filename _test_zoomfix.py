# -*- coding: utf-8 -*-
"""验证 fabric_swatch_zoom=true 端到端生效（页面同款参数）。"""
import base64
import io
import json
import os
import time
import urllib.request

from PIL import Image, ImageDraw

HOST = "http://127.0.0.1:8770"
OUT = "_diag"


def post(p, o, t=600):
    r = urllib.request.Request(HOST + p, data=json.dumps(o).encode(),
                               headers={"Content-Type": "application/json"})
    ts = time.time()
    with urllib.request.urlopen(r, timeout=t) as f:
        return json.loads(f.read()), time.time() - ts


def b64(im, q=92):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


base = Image.open("web/demo.jpg").convert("RGB")
d, _ = post("/api/seg", {"module": "fabric", "base64_string": b64(base).split(",", 1)[1]}, 120)
iid = d.get("image_id")
print("seg", iid)

# 纯皮革区域，避开背景与网眼
rect = [(300, 555), (440, 555), (440, 640), (300, 640)]
fab = Image.open("web/fabrics/leather_lychee_orange.jpg").convert("RGB")
g = {
    "name": "鞋面", "mat_name": "橙红荔枝纹皮革", "mat_category": "皮革",
    "pbr_pack": "leather_lychee_orange", "fabric": b64(fab),
    "scale": 1.0, "ox": 0, "oy": 0, "rot": 0, "opacity": 1, "bright": 1,
    "mode": "repeat", "masks": [{"points": [[float(x), float(y)] for x, y in rect]}],
}
req = {
    "module": "fabric", "image_id": iid, "base": None, "groups": [g],
    "quality": "2k", "pbr_local": False, "weight_direct": True,
    "texture_lock": False, "retry_on_uncovered": False, "quality_guard": False,
    "fabric_pbr_swatch": True, "fabric_swatch_zoom": True, "send_ao_relief": False,
    "pbr_texture": False, "texture_fidelity": False,
    "intent_prompt": True, "intent_postprocess": True,
}
print("生成中…")
r, dt = post("/api/generate", req)
print("ok", r.get("ok"), "%.0fs" % dt, r.get("msg") or "")
if r.get("ok"):
    im = Image.open(io.BytesIO(base64.b64decode(r["image"].split(",", 1)[1]))).convert("RGB")
    im.save(os.path.join(OUT, "zoomfix_result.png"))
    c = im.crop((280, 530, 470, 660))
    c = c.resize((c.width * 4, c.height * 4), Image.LANCZOS)
    c.save(os.path.join(OUT, "zoomfix_crop.png"))
    print("saved", im.size)
    print("pipeline", r.get("pipeline"), "images", (r.get("w2") or {}).get("images_sent"))
