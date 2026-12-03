# -*- coding: utf-8 -*-
"""端到端：指定面料 + 材质名跑一次生成，用于验收五大类材质的真实感。

用法： python _ab_mat.py 面料文件 材质名 分类 标签
"""
import base64
import io
import json
import sys
import time
import urllib.request
from PIL import Image
import server as S

BASE = "_ab_原图.png"
fab_file, mat_name, mat_cat, tag = (sys.argv[1:5] + ["", "", "", "x"])[:4]


def durl(im, fmt="JPEG", **kw):
    buf = io.BytesIO()
    im.convert("RGB").save(buf, format=fmt, **kw)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


base = Image.open(BASE).convert("RGB")
fab = Image.open(fab_file).convert("RGB")
fg = S._shoe_foreground_mask(base).astype("uint8") * 255
mask_im = Image.fromarray(fg)
m = fg > 0

req = {
    "base": durl(base, quality=95, subsampling=0),
    "groups": [{
        "fabric": durl(fab, quality=95),
        "masks": [{"mask": "data:image/png;base64," + base64.b64encode(
            (lambda b: (mask_im.save(b, format="PNG"), b.getvalue())[1])(io.BytesIO())
        ).decode()}],
        "name": f"整鞋面·{mat_name}", "mat_name": mat_name, "mat_category": mat_cat,
        "scale": 1.0,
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
    print(d)
    sys.exit(1)
tl = d["texture_lock"]
for k in ("material_physics", "fur_spill", "coverage", "quality_guard"):
    print(f"  {k}: {json.dumps(tl.get(k), ensure_ascii=False)[:300]}")


def dec(s):
    return Image.open(io.BytesIO(base64.b64decode(s.split(",", 1)[-1]))).convert("RGB")


dec(d["image"]).save(f"_m_{tag}_final.png")
dec(d["image_raw"]).save(f"_m_{tag}_raw.png")
open(f"_m_{tag}_prompt.txt", "w", encoding="utf-8").write(d.get("prompt") or "")
print("saved _m_%s_final.png / _m_%s_raw.png" % (tag, tag))
