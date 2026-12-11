# -*- coding: utf-8 -*-
"""后跟曲面「贴图感」诊断：按前端 v2 参数生成一次，再离线试几档光影继承。"""
import base64, io, json, time, urllib.request, urllib.error
import numpy as np
from PIL import Image
import render_local as rl

HOST = "http://127.0.0.1:8770"


def post(path, obj, timeout=700):
    req = urllib.request.Request(HOST + path, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()), time.time() - t
    except urllib.error.HTTPError as e:
        b = e.read()
        try:
            return json.loads(b), time.time() - t
        except Exception:
            return {"ok": False, "msg": b[:300].decode("utf8", "replace")}, time.time() - t


def b64(im, q=92):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def dec(url):
    return Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")


base = Image.open("web/demo.jpg").convert("RGB")
W, H = base.size
HEEL = [(772, 452), (806, 432), (852, 428), (878, 444), (888, 478), (886, 532),
        (876, 566), (852, 592), (812, 598), (782, 580), (770, 540), (766, 494)]

# 1) 分割
raw = b64(base).split(",", 1)[1]
d, _ = post("/api/seg", {"module": "fabric", "base64_string": raw}, 180)
iid = d.get("image_id")
print("seg:", d.get("msg"), iid)

fab = Image.open("web/fabrics/leather_lychee_orange.jpg").convert("RGB")
group = {
    "name": "后跟", "mat_name": "橙红荔枝纹皮革", "mat_category": "皮革",
    "pbr_pack": "leather_lychee_orange", "fabric": b64(fab),
    "scale": 1.0, "ox": 0, "oy": 0, "rot": 0, "opacity": 1, "bright": 1, "mode": "repeat",
    "masks": [{"points": [[float(x), float(y)] for x, y in HEEL]}],
}

# 2) 本地预览当锚点（与页面一致）
d, t = post("/api/render", {"module": "fabric", "image_id": iid, "groups": [group],
                            "pbr_local": False}, 300)
anchor = None
if d.get("ok"):
    for k in ("image", "preview", "result"):
        if isinstance(d.get(k), str) and d[k].startswith("data:"):
            anchor = d[k]; break
print("anchor:", bool(anchor), "%.1fs" % t)

# 3) 生成（前端 v2 参数）
payload = {
    "module": "fabric", "image_id": iid, "base": None, "groups": [group],
    "quality": "2k", "pbr_local": False,
    "weight_direct": True,
    "texture_lock": False, "retry_on_uncovered": False, "quality_guard": False,
    "fabric_pbr_swatch": True, "fabric_swatch_zoom": True, "send_ao_relief": False,
    "pbr_texture": False, "texture_fidelity": False,
    "intent_prompt": True, "intent_postprocess": True,
    "preview": anchor,
}
d, t = post("/api/generate", payload, 700)
print("gen ok=%s %.1fs %s" % (d.get("ok"), t, d.get("msg") or ""))
if not d.get("ok"):
    raise SystemExit("generate failed")
out = dec(d["image"])
out.save("_diag/heel_final2.png")
print("saved _diag/heel_final2.png", out.size)
for k in ("texture_lock", "w2"):
    if k in d:
        print(" ", k, json.dumps(d[k], ensure_ascii=False)[:260])
