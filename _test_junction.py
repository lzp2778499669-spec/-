import base64, io, json, time, urllib.request, urllib.error
from PIL import Image, ImageDraw
import render_local as rl

HOST = "http://127.0.0.1:8770"
def post(p, o, t=600):
    r = urllib.request.Request(HOST + p, data=json.dumps(o, ensure_ascii=False).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=t) as f:
            return json.loads(f.read())
    except urllib.error.HTTPError as e:
        b = e.read()
        try: return json.loads(b)
        except Exception: return {"ok": False, "msg": b[:300].decode("utf8", "replace")}

def b64(im, q=92):
    b = io.BytesIO(); im.save(b, "JPEG", quality=q)
    return "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()

base = Image.open("web/demo.jpg").convert("RGB")
W, H = base.size
d = post("/api/seg", {"module": "fabric", "base64_string": b64(base).split(",", 1)[1]}, 120)
iid = d.get("image_id")
print("seg", iid)

fabL = Image.open("web/fabrics/leather_lychee_orange.jpg").convert("RGB")
fabM = Image.open("web/fabrics/mesh_black.jpg").convert("RGB")

# 两个选区：皮革在左、黑网眼在右，边界 x=520 处相交（有 8px 重叠带）
A = [[(100, 420), (528, 420), (528, 620), (100, 620)]]
B = [[(512, 420), (900, 420), (900, 620), (512, 620)]]

def mk(name, mat_cat, mat_name, pack, fab, pts):
    return {"name": name, "mat_name": mat_name, "mat_category": mat_cat,
            "pbr_pack": pack, "fabric": b64(fab), "scale": 1.0,
            "ox": 0, "oy": 0, "rot": 0, "opacity": 1, "bright": 1,
            "mode": "repeat", "masks": [{"points": [[float(x), float(y)] for x, y in pts[0]]}]}

gs = [mk("皮革", "皮革", "橙红荔枝纹皮革", "leather_lychee_orange", fabL, A),
      mk("网眼", "网布", "黑色网眼", "mesh_black", fabM, B)]

t = time.time()
d = post("/api/generate", {"module": "fabric", "image_id": iid, "base": None,
    "groups": gs, "quality": "2k", "weight_direct": True, "texture_lock": False,
    "intent_prompt": True, "intent_postprocess": True, "texture_fidelity": False,
    "pbr_texture": False, "q": "0.82"}, 900)
print("gen ok", d.get("ok"), "wall %.1fs" % (time.time() - t), d.get("msg") or "")
if d.get("ok"):
    im = Image.open(io.BytesIO(base64.b64decode(d["image"].split(",", 1)[1]))).convert("RGB")
    im.save("_diag/junction_after.png")
    # 交界带放大
    c = im.crop((440, 430, 600, 610)).resize((640, 720), Image.LANCZOS)
    c.save("_diag/junction_final_crop.png")
    print("saved", im.size)
PYEOF