# -*- coding: utf-8 -*-
"""A/B 归因：把三道后处理拆开单独跑，定位是谁把成片改坏的。不改业务代码。"""
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw

HOST = "http://127.0.0.1:8770"
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "_ab_postproc")
os.makedirs(OUT, exist_ok=True)


def post(path, obj, timeout=600):
    req = urllib.request.Request(HOST + path, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read()), time.time() - t
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            d = json.loads(body)
        except Exception:
            d = {"ok": False, "msg": body[:300].decode("utf-8", "replace")}
        return d, time.time() - t


def b64(im, q=92):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def decode(u):
    return Image.open(io.BytesIO(base64.b64decode(u.split(",", 1)[1]))).convert("RGB")


def main():
    base = Image.open(os.path.join(ROOT, "web", "demo.jpg")).convert("RGB")
    d, _ = post("/api/seg", {"module": "fabric", "base64_string": b64(base).split(",", 1)[1]}, 120)
    iid = d.get("image_id")
    print("seg", d.get("msg"), iid, flush=True)
    if not iid:
        return 1

    fab = Image.open(os.path.join(ROOT, "web", "fabrics", "leather_lychee_orange.jpg")).convert("RGB")
    furl = b64(fab)
    pts = [
        (108, 604), (92, 626), (150, 560), (238, 492), (318, 452), (392, 424),
        (470, 404), (556, 394), (642, 404), (724, 424), (796, 436), (856, 448),
        (882, 472), (884, 512), (872, 562), (846, 606), (812, 638), (712, 648),
        (600, 652), (488, 652), (376, 646), (268, 638), (176, 628), (124, 620),
    ]
    g = {"name": "鞋面", "mat_name": "橙红荔枝纹皮革", "mat_category": "皮革",
         "pbr_pack": "leather_lychee_orange", "fabric": furl,
         "scale": 1.0, "ox": 0, "oy": 0, "rot": 0, "opacity": 1, "bright": 1,
         "mode": "repeat", "masks": [{"points": [[float(x), float(y)] for x, y in pts]}]}

    def run(tag, **extra):
        req = {"module": "fabric", "image_id": iid, "base": None, "groups": [g],
               "quality": "2k", "pbr_local": False, "weight_direct": True,
               "texture_lock": True, "intent_prompt": True}
        req.update(extra)
        print("\n>>>", tag, extra, flush=True)
        d, t = post("/api/generate", req, 600)
        if not d.get("ok"):
            print("FAIL", tag, d.get("msg"), flush=True)
            return None
        img = decode(d["image"])
        img.save(os.path.join(OUT, f"{tag}.png"))
        tl = d.get("texture_lock") or {}
        hits = {k: v for k, v in tl.items()
                if isinstance(v, dict) and v.get("enabled")}
        print("OK", tag, "%.0fs" % t, "enabled:", list(hits), flush=True)
        for k, v in hits.items():
            print("   +", k, json.dumps(v, ensure_ascii=False)[:200], flush=True)
        with open(os.path.join(OUT, f"{tag}.json"), "w", encoding="utf-8") as f:
            json.dump({"tag": tag, "wall_s": round(t, 1), "gen": d.get("gen"),
                       "texture_lock": tl, "w2": d.get("w2")}, f,
                      ensure_ascii=False, indent=2)
        return img

    # 三道各自单独开，其余全关
    imgs = {}
    imgs["C_structure"] = run("C_structure", intent_postprocess=True,
                              coverage_fill=False, pbr_texture=False,
                              texture_fidelity=False)
    imgs["D_coverage"] = run("D_coverage", intent_postprocess=True,
                             structure_relation=False, pbr_texture=False,
                             texture_fidelity=False)
    imgs["E_pbr"] = run("E_pbr", intent_postprocess=True,
                        structure_relation=False, coverage_fill=False,
                        texture_fidelity=False)

    # 拼 2x3：基准B / 结构 / 漏画   |   PBR / 全开A / 空
    order = [("B_baseline", "B  intent only (baseline)"),
             ("C_structure", "C  + structure_relation"),
             ("D_coverage", "D  + coverage_fill"),
             ("E_pbr", "E  + pbr_texture"),
             ("A_all", "A  + all three")]
    tiles = []
    for fn, label in order:
        p = os.path.join(OUT, f"{fn}.png")
        if os.path.isfile(p):
            tiles.append((Image.open(p).convert("RGB"), label))
    if not tiles:
        print("no tiles")
        return 1
    w, h = tiles[0][0].size
    cols, rows = 3, 2
    pad, lab = 12, 34
    canvas = Image.new("RGB", (cols * w + pad * (cols + 1),
                               rows * h + (lab + pad) * rows + pad), (22, 22, 22))
    dr = ImageDraw.Draw(canvas)
    for i, (im, label) in enumerate(tiles):
        r, c = divmod(i, cols)
        x = pad + c * (w + pad)
        y = pad + r * (h + lab + pad)
        canvas.paste(im, (x, y + lab))
        dr.text((x, y + 10), label, fill=(210, 210, 210))
    out = os.path.join(OUT, "AB_attrib.png")
    canvas.save(out)
    print("\nATTR ->", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
