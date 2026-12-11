# -*- coding: utf-8 -*-
"""按页面真实路径（带目标锚点）跑：意图 + 三道后处理 vs 意图纯出图。
配置：intent_prompt=true, intent_postprocess=true,
     structure_relation=on, coverage_fill=on, pbr_texture=true,
     其余（织纹保真）不加。
不改业务代码。
"""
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

    # 目标锚点：与页面一致，用本地平铺预览当「已铺好」的视觉锚
    r, rt = post("/api/render", {"module": "fabric", "image_id": iid, "groups": [g],
                                 "pbr_local": False}, 180)
    anchor = r.get("image") if r.get("ok") else None
    print("anchor", r.get("ok"), r.get("pipeline"), "%.1fs" % rt, flush=True)
    if anchor:
        decode(anchor).save(os.path.join(OUT, "anchor_preview.png"))

    def run(tag, **extra):
        req = {"module": "fabric", "image_id": iid, "base": None, "groups": [g],
               "quality": "2k", "pbr_local": False, "weight_direct": True,
               "texture_lock": True, "intent_prompt": True,
               "preview": anchor}
        req.update(extra)
        print("\n>>>", tag, extra, flush=True)
        d, t = post("/api/generate", req, 600)
        if not d.get("ok"):
            print("FAIL", tag, d.get("msg"), flush=True)
            return None
        img = decode(d["image"])
        img.save(os.path.join(OUT, f"{tag}.png"))
        tl = d.get("texture_lock") or {}
        hits = {k: v for k, v in tl.items() if isinstance(v, dict) and v.get("enabled")}
        print("OK", tag, "%.0fs" % t, "anchor", d.get("anchor_source"),
              "prompt_chars", (d.get("w2") or {}).get("prompt_chars"), flush=True)
        for k, v in hits.items():
            print("   +", k, json.dumps(v, ensure_ascii=False)[:220], flush=True)
        with open(os.path.join(OUT, f"{tag}.json"), "w", encoding="utf-8") as f:
            json.dump({"tag": tag, "wall_s": round(t, 1), "gen": d.get("gen"),
                       "anchor_source": d.get("anchor_source"),
                       "texture_lock": tl, "w2": d.get("w2")}, f,
                      ensure_ascii=False, indent=2)
        return img

    g_img = run("G_intent_anchor_off", intent_postprocess=False)
    f_img = run("F_intent_three_anchor", intent_postprocess=True,
                texture_fidelity=False, pbr_texture=True)

    if f_img and g_img:
        w, h = f_img.size
        pad, lab = 14, 40
        canvas = Image.new("RGB", (w * 2 + pad * 3, h + lab + pad * 2), (22, 22, 22))
        canvas.paste(f_img, (pad, lab + pad))
        canvas.paste(g_img, (pad * 2 + w, lab + pad))
        dr = ImageDraw.Draw(canvas)
        dr.text((pad, 14), "F  intent + structure/coverage/PBR (anchor)", fill=(120, 230, 140))
        dr.text((pad * 2 + w, 14), "G  intent only (anchor)", fill=(230, 200, 120))
        out = os.path.join(OUT, "AB_anchor_compare.png")
        canvas.save(out)
        print("\nAB ->", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
