# -*- coding: utf-8 -*-
"""v2 链路实测：原图/预览/小样(含PBR)/蒙版 四图，保留漏画补齐+结构关系，
去掉质检与区域回贴。参数与前端 GEN_V2=true 完全一致。"""
import base64
import io
import json
import os
import sys
import urllib.error
import urllib.request

from PIL import Image

HOST = "http://127.0.0.1:8770"
ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "_ab_postproc")
os.makedirs(OUT, exist_ok=True)


def post(path, obj, timeout=600):
    req = urllib.request.Request(HOST + path, data=json.dumps(obj).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        b = e.read()
        try:
            return json.loads(b)
        except Exception:
            return {"ok": False, "msg": b[:300].decode("utf-8", "replace")}


def b64(im, q=92):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()


def main():
    base = Image.open(os.path.join(ROOT, "web", "demo.jpg")).convert("RGB")
    d = post("/api/seg", {"module": "fabric", "base64_string": b64(base).split(",", 1)[1]}, 120)
    iid = d.get("image_id")
    print("seg", d.get("msg"), iid)
    if not iid:
        return 1

    fab = Image.open(os.path.join(ROOT, "web", "fabrics", "leather_lychee_orange.jpg")).convert("RGB")
    pts = [
        (108, 604), (92, 626), (150, 560), (238, 492), (318, 452), (392, 424),
        (470, 404), (556, 394), (642, 404), (724, 424), (796, 436), (856, 448),
        (882, 472), (884, 512), (872, 562), (846, 606), (812, 638), (712, 648),
        (600, 652), (488, 652), (376, 646), (268, 638), (176, 628), (124, 620),
    ]
    g = {"name": "鞋面", "mat_name": "橙红荔枝纹皮革", "mat_category": "皮革",
         "pbr_pack": "leather_lychee_orange", "fabric": b64(fab),
         "scale": 1.0, "ox": 0, "oy": 0, "rot": 0, "opacity": 1, "bright": 1,
         "mode": "repeat", "masks": [{"points": [[float(x), float(y)] for x, y in pts]}]}

    r = post("/api/render", {"module": "fabric", "image_id": iid, "groups": [g],
                             "pbr_local": False}, 180)
    anchor = r.get("image") if r.get("ok") else None
    print("anchor", r.get("ok"), r.get("pipeline"))

    req = {
        "module": "fabric", "image_id": iid, "base": None, "groups": [g],
        "quality": "2k", "pbr_local": False, "weight_direct": True,
        "intent_prompt": True, "preview": anchor,
        "intent_postprocess": True,
        # v2
        "texture_lock": False,
        "retry_on_uncovered": False,
        "quality_guard": False,
        "fabric_pbr_swatch": True,
        "send_ao_relief": False,
        "pbr_texture": False,
        "texture_fidelity": False,
    }
    d = post("/api/generate", req, 600)
    print("ok", d.get("ok"), d.get("msg"))
    if not d.get("ok"):
        return 1
    tl = d.get("texture_lock") or {}
    print("images_sent", (d.get("w2") or {}).get("n_images"),
          "prompt_chars", (d.get("w2") or {}).get("prompt_chars"))
    print("texture_lock.enabled", tl.get("enabled"))
    for k in ("structure_relation", "coverage", "pbr_texture", "texture_fidelity",
              "quality_guard", "material_physics", "acutance"):
        v = tl.get(k)
        if isinstance(v, dict):
            print(f"  {k}: enabled={v.get('enabled')} {json.dumps(v, ensure_ascii=False)[:140]}")
    im = Image.open(io.BytesIO(base64.b64decode(d["image"].split(",", 1)[1]))).convert("RGB")
    im.save(os.path.join(OUT, "V2_result.png"))
    print("saved", im.size)
    with open(os.path.join(OUT, "V2_result.json"), "w", encoding="utf-8") as f:
        json.dump({"gen": d.get("gen"), "texture_lock": tl, "w2": d.get("w2"),
                   "expand": d.get("expand")}, f, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
