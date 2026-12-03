# -*- coding: utf-8 -*-
"""端到端验证：整鞋面圈选 + 米白短毛，检查「选区对位」与「漏画补齐」。"""
import base64, io, json, sys, time
import numpy as np
import urllib.request
from PIL import Image
import server as S

BASE = "_ab_原图.png"
FAB = "web/fabrics/fur_cream.jpg"


def durl(im, fmt="JPEG", **kw):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format=fmt, **kw)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


base = Image.open(BASE).convert("RGB")
fab = Image.open(FAB).convert("RGB")
W, H = base.size
fg = S._shoe_foreground_mask(base).astype(np.uint8) * 255
mask_im = Image.fromarray(fg)
print("base", base.size, "mask px", int((fg > 0).sum()))

req = {
    "base": durl(base, quality=95, subsampling=0),
    "groups": [{
        "fabric": durl(fab, quality=95),
        "masks": [{"mask": "data:image/png;base64," + base64.b64encode(
            (lambda b: (mask_im.save(b, format="PNG"), b.getvalue())[1])(io.BytesIO())
        ).decode()}],
        "name": "整鞋面·短毛", "mat_name": "米白短毛", "mat_category": "纺织",
        "pbr_pack": "fur_cream", "scale": 1.0,
    }],
    "quality": "2k", "weight_direct": True, "texture_lock": True,
}
body = json.dumps(req).encode()
t0 = time.time()
r = urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:8770/api/generate", data=body,
    headers={"Content-Type": "application/json"}), timeout=900)
d = json.loads(r.read().decode())
print("elapsed %.1fs ok=%s" % (time.time() - t0, d.get("ok")))
if not d.get("ok"):
    print(d); sys.exit(1)
tl = d["texture_lock"]
for k in ("mask_refine", "coverage", "texture_fidelity", "quality_guard", "acutance"):
    print(f"  {k}: {json.dumps(tl.get(k), ensure_ascii=False)[:260]}")


def dec(s):
    return Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[-1]))).convert("RGB")


fin, raw = dec(d["image"]), dec(d["image_raw"])
fin.save("_cov_final.png"); raw.save("_cov_raw.png")
m = np.asarray(mask_im) > 127


def covered(im):
    a = np.asarray(im.resize(base.size, Image.LANCZOS).convert("RGB"), np.float32)
    b = np.asarray(base, np.float32)
    return 100.0 * ((np.abs(a - b).max(2) > 10) & m).sum() / m.sum()


print("选区内已换料占比： AI原图 %.1f%% → 成片 %.1f%%" % (covered(raw), covered(fin)))
