#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""capture_sample.py — 从一次真实生成里抓一个基准样本（G0 工具）

用途：G0 需要「底图 + 选区 + 目标色 + AI 成片」的完整配对，而磁盘上没有。
本工具按历史会话参数重放一次生成，把四件套落到 reports/samples/<id>/，
并在 reports/samples.json 里登记一条。

用法
----
    python reports/capture_sample.py --from <会话目录> --id c01
    python reports/capture_sample.py --from _last --id c01 --preview-only   # 不调 AI，只验本地预览

<会话目录> 需包含：_last_preview_in.png（底图）、_last_mask_<i>.png（各组选区）、
_last_preview.json（目标色与 bbox）。归档里可直接取：
    ../_cleanup_archive_20261203/root/

产出
----
    reports/samples/<id>/{base.png, mask.png, final.png, raw.png, meta.json}
    reports/samples.json（追加/更新该条）
"""
import argparse
import base64
import io
import json
import os
import shutil
import sys
import time
import urllib.request

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
API = "http://127.0.0.1:8770"


def b64png(im):
    b = io.BytesIO()
    im.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def save_dataurl(url, path):
    Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[-1]))).save(path)


def solid_card(hex_color, w, h):
    c = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return Image.new("RGB", (max(1, w), max(1, h)), c)


def grad_card(stops, angle, w, h):
    """沿屏幕方向铺渐变（与前端一致）。"""
    import math
    n = 256
    arr = Image.new("RGB", (n, n))
    px = arr.load()
    ss = sorted(stops, key=lambda s: s["l"])
    ang = math.radians(float(angle or 0))
    for y in range(n):
        for x in range(n):
            t = (x / (n - 1) - .5) * math.cos(ang) + (y / (n - 1) - .5) * math.sin(ang) + .5
            t = min(1.0, max(0.0, t))
            for i in range(len(ss) - 1):
                la, lb = ss[i]["l"] / 100, ss[i + 1]["l"] / 100
                if la <= t <= lb:
                    wgt = (t - la) / max(1e-6, lb - la)
                    ca = [int(ss[i]["px"][k:k + 2], 16) for k in (1, 3, 5)]
                    cb = [int(ss[i + 1]["px"][k:k + 2], 16) for k in (1, 3, 5)]
                    px[x, y] = tuple(int(ca[j] * (1 - wgt) + cb[j] * wgt) for j in range(3))
                    break
    return arr.resize((max(1, w), max(1, h)), Image.BILINEAR)


def post(path, payload, timeout=900):
    req = urllib.request.Request(
        API + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", required=True, help="会话目录")
    ap.add_argument("--id", required=True, help="样本 id，如 c01")
    ap.add_argument("--preview-only", action="store_true", help="不调 AI，只跑本地预览")
    ap.add_argument("--color", default=None,
                    help="覆盖目标色（#RRGGBB）。用于同一底图跑不同颜色的对照样本")
    a = ap.parse_args()

    outdir = os.path.join(HERE, "samples", a.id)
    os.makedirs(outdir, exist_ok=True)

    base_p = os.path.join(a.src, "_last_preview_in.png")
    info_p = os.path.join(a.src, "_last_preview.json")
    for p in (base_p, info_p):
        if not os.path.exists(p):
            raise SystemExit("缺文件: %s" % p)

    info = json.load(open(info_p, encoding="utf-8"))
    base = Image.open(base_p).convert("RGB")
    base.save(os.path.join(outdir, "base.png"))

    groups, targets = [], []
    for g in info["groups"]:
        gi = g["i"]
        mp = os.path.join(a.src, "_last_mask_%d.png" % gi)
        if not os.path.exists(mp):
            print("  跳过 group %d：缺 %s" % (gi, mp))
            continue
        m = Image.open(mp).convert("L")
        m.save(os.path.join(outdir, "mask.png" if not groups else "mask_%d.png" % gi))
        bw = g["bbox"][2] - g["bbox"][0]
        bh = g["bbox"][3] - g["bbox"][1]
        col = a.color or g["color"]
        spec = {"mode": "single", "stops": [{"px": col, "l": 0}], "label": col}
        card = solid_card(col, bw, bh)
        groups.append({
            "name": g["name"],
            "fabric": b64png(card),
            "color_spec": spec,
            "mat_name": g["name"].split("·")[0],
            "scale": 1, "ox": 0, "oy": 0, "rot": 0, "opacity": 1, "bright": 1,
            "mode": "repeat",
            "masks": [{"name": g["name"], "mask": b64png(m)}],
        })
        targets.append({"i": gi, "color": col, "bbox": g["bbox"],
                        "coverage": g.get("coverage"), "mode": g["mode"]})

    if not groups:
        raise SystemExit("没有可用的 mask")

    print("底图 %s | %d 组 | 目标色 %s" % (base.size, len(groups),
                                          ", ".join(t["color"] for t in targets)))

    t0 = time.time()
    pv = post("/api/color_preview", {"base": b64png(base), "groups": groups,
                                     "material_aware": True}, timeout=300)
    print("preview ok=%s %.2fs" % (pv.get("ok"), time.time() - t0))
    if pv.get("ok"):
        save_dataurl(pv["image"], os.path.join(outdir, "preview.png"))

    meta = {"id": a.id, "page": "color", "groups": targets,
            "base_size": list(base.size), "captured_at": time.strftime("%Y-%m-%d %H:%M:%S")}

    if not a.preview_only:
        t0 = time.time()
        d = post("/api/generate", {
            "module": "color", "base": b64png(base), "groups": groups,
            "quality": "2k", "weight_direct": True, "texture_lock": True,
            "color_mode": True, "pbr_local": False,
        }, timeout=1200)
        el = time.time() - t0
        print("generate ok=%s %.1fs" % (d.get("ok"), el))
        if not d.get("ok"):
            print("  msg:", d.get("msg"))
            json.dump(meta, open(os.path.join(outdir, "meta.json"), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
            return 1
        save_dataurl(d["image"], os.path.join(outdir, "final.png"))
        if d.get("image_raw"):
            save_dataurl(d["image_raw"], os.path.join(outdir, "raw.png"))
        prompt = d.get("prompt") or ""
        meta.update({"wall_clock_s": round(el, 1), "n_calls": 1,
                     "prompt_chars": len(prompt), "n_images": prompt.count("Figure")})
        open(os.path.join(outdir, "prompt.txt"), "w", encoding="utf-8").write(prompt)

    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # 登记到 samples.json（按页面对应单色；渐变样本的 dE 口径不同，先只收单色组）
    if not os.path.exists(os.path.join(outdir, "final.png")):
        print("无成片，不登记（--preview-only 或生成失败）")
        return 0

    man_p = os.path.join(HERE, "samples.json")
    doc = json.load(open(man_p, encoding="utf-8")) if os.path.exists(man_p) else {"samples": []}
    doc["samples"] = [s for s in doc["samples"] if s["id"] != a.id]
    first = targets[0]
    if first["mode"] == "single":
        entry = {"id": a.id, "page": "color",
                 "base": "samples/%s/base.png" % a.id,
                 "final": "samples/%s/final.png" % a.id,
                 "mask": "samples/%s/mask.png" % a.id,
                 "target_hex": first["color"]}
        for k in ("wall_clock_s", "n_calls", "prompt_chars", "n_images"):
            if k in meta:
                entry[k] = meta[k]
        doc["samples"].append(entry)
        json.dump(doc, open(man_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print("已登记 %s 到 samples.json" % a.id)
    else:
        print("  首组是 %s 模式，未登记（dE 口径待定）" % first["mode"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
