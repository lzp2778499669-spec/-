# -*- coding: utf-8 -*-
"""验证「纹理落地」开关走真实接口：后跟单组，pbr_texture=true + 安全档 0.55。"""
import base64
import io
import json
import time
import urllib.request
import urllib.error

from PIL import Image

HOST = "http://127.0.0.1:8770"


def post(p, o, t=700):
    r = urllib.request.Request(HOST + p, data=json.dumps(o).encode(),
                               headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(r, timeout=t) as f:
            return json.loads(f.read()), time.time() - t0
    except urllib.error.HTTPError as e:
        b = e.read()
        try:
            return json.loads(b), time.time() - t0
        except Exception:
            return {"ok": False, "msg": b[:300].decode("utf8", "replace")}, time.time() - t0


def b64(im, q=92):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def dec(u):
    return Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB")


base = Image.open("web/demo.jpg").convert("RGB")
HEEL = [(772, 452), (806, 432), (852, 428), (878, 444), (888, 478), (886, 532),
        (876, 566), (852, 592), (812, 598), (782, 580), (770, 540), (766, 494)]
d, _ = post("/api/seg", {"module": "fabric", "base64_string": b64(base).split(",", 1)[1]}, 180)
iid = d.get("image_id")
print("image_id", iid)
fab = Image.open("web/fabrics/leather_lychee_orange.jpg").convert("RGB")
grp = {"name": "后跟", "mat_name": "橙红荔枝纹皮革", "mat_category": "皮革",
       "pbr_pack": "leather_lychee_orange", "fabric": b64(fab),
       "scale": 0.106, "ox": 0, "oy": 0, "rot": 0, "opacity": 1, "bright": 1,
       "mode": "repeat",
       "masks": [{"points": [[float(x), float(y)] for x, y in HEEL]}]}
d, _ = post("/api/render", {"module": "fabric", "image_id": iid, "groups": [grp],
                            "pbr_local": False})
anchor = d.get("image")

common = dict(module="fabric", image_id=iid, base=None, groups=[grp], quality="2k",
              pbr_local=False, weight_direct=True, texture_lock=False,
              retry_on_uncovered=False, quality_guard=False, send_ao_relief=False,
              intent_prompt=True, intent_postprocess=True, preview=anchor,
              fabric_pbr_swatch=True, fabric_swatch_zoom=True,
              pbr_texture=True, fabric_pbr_safe_gain=0.55,
              fabric_pbr_autoscale=True, fabric_pbr_normal=True)
d, t = post("/api/generate", common)
print("ok=%s %.1fs" % (d.get("ok"), t), d.get("msg") or "")
if d.get("image"):
    dec(d["image"]).save("_diag/landing_on.png")
    print("saved _diag/landing_on.png")
