# -*- coding: utf-8 -*-
"""A/B: 新写法(意图模式) 下 后处理 开 vs 关 的成片对比。
只做请求，不改任何业务代码。
"""
import base64
import io
import json
import os
import sys
import time
import urllib.error
import urllib.request

from PIL import Image

HOST = "http://127.0.0.1:8770"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_ab_postproc")
os.makedirs(OUT, exist_ok=True)


def post(path, obj, timeout=600):
    req = urllib.request.Request(
        HOST + path,
        data=json.dumps(obj).encode(),
        headers={"Content-Type": "application/json"},
    )
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            d = json.loads(r.read())
    except urllib.error.HTTPError as e:
        body = e.read()
        try:
            d = json.loads(body)
        except Exception:
            d = {"ok": False, "msg": body[:400].decode("utf-8", "replace")}
    return d, time.time() - t


def b64(im, fmt="JPEG", q=92):
    b = io.BytesIO()
    im.save(b, fmt, quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def decode(data_url):
    raw = base64.b64decode(data_url.split(",", 1)[1])
    return Image.open(io.BytesIO(raw)).convert("RGB")


def main():
    base = Image.open(os.path.join(os.path.dirname(__file__), "web", "demo.jpg")).convert("RGB")
    W, H = base.size
    print("base", base.size, flush=True)

    d, t = post("/api/seg", {"module": "fabric", "base64_string": b64(base).split(",", 1)[1]}, 120)
    iid = d.get("image_id")
    print("seg ok", d.get("ok"), d.get("code"), d.get("msg"), "image_id", iid, "%.1fs" % t, flush=True)
    if not iid:
        print("SEG FAILED", json.dumps(d, ensure_ascii=False)[:500])
        return 1

    fab = Image.open(os.path.join(os.path.dirname(__file__), "web", "fabrics",
                                  "leather_lychee_orange.jpg")).convert("RGB")
    furl = b64(fab)

    # 鞋面大多边形（含鞋头到后跟、鞋带、拼条，故意跨多个部件）
    pts = [
        (108, 604), (92, 626), (150, 560), (238, 492), (318, 452), (392, 424),
        (470, 404), (556, 394), (642, 404), (724, 424), (796, 436), (856, 448),
        (882, 472), (884, 512), (872, 562), (846, 606), (812, 638), (712, 648),
        (600, 652), (488, 652), (376, 646), (268, 638), (176, 628), (124, 620),
    ]
    poly = [[float(x), float(y)] for x, y in pts]

    g = {
        "name": "鞋面",
        "mat_name": "橙红荔枝纹皮革",
        "mat_category": "皮革",
        "pbr_pack": "leather_lychee_orange",
        "fabric": furl,
        "scale": 1.0, "ox": 0, "oy": 0, "rot": 0,
        "opacity": 1, "bright": 1, "mode": "repeat",
        "masks": [{"points": poly}],
    }

    def run(tag, **extra):
        req = {
            "module": "fabric",
            "image_id": iid,
            "base": None,
            "groups": [g],
            "quality": "2k",
            "pbr_local": False,
            "weight_direct": True,
            "texture_lock": True,
            "intent_prompt": True,
        }
        req.update(extra)
        print("\n>>> RUN", tag, {k: v for k, v in extra.items()}, flush=True)
        d, t = post("/api/generate", req, 600)
        if not d.get("ok"):
            print("FAIL", tag, d.get("msg"), flush=True)
            return None, d, t
        img = decode(d["image"])
        p = os.path.join(OUT, f"{tag}.png")
        img.save(p)
        meta = {
            "tag": tag,
            "wall_s": round(t, 1),
            "ms": d.get("ms"),
            "gen": d.get("gen"),
            "w2": d.get("w2"),
            "pipeline": d.get("pipeline"),
            "anchor_source": d.get("anchor_source"),
            "texture_lock": d.get("texture_lock"),
            "expand": d.get("expand"),
        }
        with open(os.path.join(OUT, f"{tag}.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)
        print("OK", tag, "wall %.1fs" % t, "size", img.size, flush=True)
        tl = d.get("texture_lock") or {}
        for k in ("structure_relation", "coverage", "pbr_texture", "texture_fidelity",
                  "material_physics", "acutance", "quality_guard"):
            v = tl.get(k)
            if isinstance(v, dict) and v.get("enabled"):
                print("   +", k, json.dumps(v, ensure_ascii=False)[:220], flush=True)
        return img, d, t

    # B 组先跑（对照组：后处理关）
    img_b, _, _ = run(
        "B_post_off",
        intent_postprocess=False,
    )
    # A 组：后处理开，仅三道（织纹保真显式关掉）
    img_a, _, _ = run(
        "A_post_on",
        intent_postprocess=True,
        texture_fidelity=False,
        pbr_texture=True,
    )

    if img_a and img_b:
        # 拼接对照：上排 A / 下排 B，左图右标注
        w, h = img_a.size
        pad, lab = 16, 46
        canvas = Image.new("RGB", (w * 2 + pad * 3, h + lab + pad * 2), (24, 24, 24))
        canvas.paste(img_a, (pad, lab + pad))
        canvas.paste(img_b, (pad * 2 + w, lab + pad))
        from PIL import ImageDraw
        dr = ImageDraw.Draw(canvas)
        dr.text((pad, 16), "A  post-process ON  (structure + coverage + PBR)", fill=(120, 230, 140))
        dr.text((pad * 2 + w, 16), "B  post-process OFF  (intent only)", fill=(230, 200, 120))
        out = os.path.join(OUT, "AB_compare.png")
        canvas.save(out)
        print("\nAB ->", out, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
