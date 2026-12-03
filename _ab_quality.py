# -*- coding: utf-8 -*-
"""端到端归因：一次生成，分别量 原图 / AI原图 / 最终成片 的细节能量。"""
import base64, io, json, sys, time
import numpy as np
import urllib.request
from PIL import Image, ImageFilter
import server as S

BASE = "_last_preview_in.png"
FAB = "web/fabrics/textile_linen_lightblue.jpg"


def durl(im, fmt="JPEG", **kw):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format=fmt, **kw)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def png_url(im):
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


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
        "masks": [{"mask": png_url(mask_im)}],
        "name": "测试·亚麻",
        "mat_name": "浅蓝亚麻布纹",
        "mat_category": "纺织",
        "pbr_pack": "textile_linen_lightblue",
        "scale": 1.0,
    }],
    "quality": "2k",
    "weight_direct": True,
    "texture_lock": True,
}
body = json.dumps(req).encode()
print("body MB %.2f" % (len(body) / 1048576))
t0 = time.time()
r = urllib.request.urlopen(urllib.request.Request(
    "http://127.0.0.1:8770/api/generate", data=body,
    headers={"Content-Type": "application/json"}), timeout=600)
d = json.loads(r.read().decode())
print("elapsed %.1fs ok=%s" % (time.time() - t0, d.get("ok")))
if not d.get("ok"):
    print(d); sys.exit(1)
print("meta", json.dumps({k: d[k] for k in ("gen", "texture_lock", "regions")},
                         ensure_ascii=False)[:900])


def dec(s):
    return Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[-1]))).convert("RGB")


fin, raw = dec(d["image"]), dec(d["image_raw"])
for nm, im in (("原图", base), ("AI原图", raw), ("最终成片", fin)):
    im.save(f"_ab_{nm}.png")


def stats(im, m):
    im = im.resize(base.size, Image.LANCZOS) if im.size != base.size else im
    g = np.asarray(im.convert("L"), np.float32)
    lo = np.asarray(im.filter(ImageFilter.GaussianBlur(2)).convert("L"), np.float32)
    a = np.zeros_like(g)
    a[:, :-1] += np.abs(np.diff(g, axis=1)); a[:-1, :] += np.abs(np.diff(g, axis=0))
    return round(float((g - lo)[m].std()), 2), round(float(a[m].mean()), 2)


m = np.asarray(mask_im) > 127
for nm, im in (("原图", base), ("AI原图", raw), ("最终成片", fin)):
    h, a = stats(im, m)
    print(f"{nm:6s} hf_std={h:6.2f}  acu={a:6.2f}")
