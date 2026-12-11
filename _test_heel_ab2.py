# -*- coding: utf-8 -*-
"""后跟贴图感 A/B：小样放大 vs 真尺度 + 是否补本地 PBR 高频。"""
import base64, io, json, time, urllib.request, urllib.error
from PIL import Image, ImageDraw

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
            return {"ok": False, "msg": b[:200].decode("utf8", "replace")}, time.time() - t0


def b64(im, q=92):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def dec(u):
    return Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB")


base = Image.open("web/demo.jpg").convert("RGB")
HEEL = [(772, 452), (806, 432), (852, 428), (878, 444), (888, 478), (886, 532),
        (876, 566), (852, 592), (812, 598), (782, 580), (770, 540), (766, 494)]
raw = b64(base).split(",", 1)[1]
d, _ = post("/api/seg", {"module": "fabric", "base64_string": raw}, 180)
iid = d.get("image_id")
fab = Image.open("web/fabrics/leather_lychee_orange.jpg").convert("RGB")
grp = {"name": "后跟", "mat_name": "橙红荔枝纹皮革", "mat_category": "皮革",
       "pbr_pack": "leather_lychee_orange", "fabric": b64(fab),
       "scale": 1.0, "ox": 0, "oy": 0, "rot": 0, "opacity": 1, "bright": 1, "mode": "repeat",
       "masks": [{"points": [[float(x), float(y)] for x, y in HEEL]}]}
d, _ = post("/api/render", {"module": "fabric", "image_id": iid, "groups": [grp], "pbr_local": False})
anchor = d.get("image")

common = dict(module="fabric", image_id=iid, base=None, groups=[grp], quality="2k",
              pbr_local=False, weight_direct=True, texture_lock=False,
              retry_on_uncovered=False, quality_guard=False, send_ao_relief=False,
              intent_prompt=True, intent_postprocess=True, preview=anchor)

cases = [
    ("C_zoom1b", dict(fabric_pbr_swatch=True, fabric_swatch_zoom=1, pbr_texture=False)),
    ("D_zoom2", dict(fabric_pbr_swatch=True, fabric_swatch_zoom=2, pbr_texture=False)),
]
outs = {}
for name, extra in cases:
    p = dict(common); p.update(extra)
    d, t = post("/api/generate", p)
    print(name, "ok=%s %.1fs" % (d.get("ok"), t), d.get("msg") or "")
    if d.get("ok"):
        im = dec(d["image"]); im.save(f"_diag/heel_{name}.png"); outs[name] = im
        print("   w2", json.dumps(d.get("w2") or {}, ensure_ascii=False)[:160])

# 拼图
tiles = [("zoom3 原", Image.open("_diag/heel_raw.png").convert("RGB")), ("zoom1 a", Image.open("_diag/heel_A_zoom1.png").convert("RGB"))]
for k, v in outs.items():
    tiles.append((k, v))
tiles.append(("原图", base))
box = (752, 412, 900, 610); s = 3
w, h = box[2] - box[0], box[3] - box[1]
comp = Image.new("RGB", (w * s * len(tiles) + 10 * (len(tiles) + 1), h * s + 34), (16, 16, 16))
dr = ImageDraw.Draw(comp)
for i, (lab, im) in enumerate(tiles):
    x = 10 + i * (w * s + 10)
    comp.paste(im.crop(box).resize((w * s, h * s), Image.LANCZOS), (x, 30))
    dr.text((x + 4, 10), lab, fill=(240, 240, 240))
comp.save("_diag/heel_ab3.png")
print("saved", comp.size)
