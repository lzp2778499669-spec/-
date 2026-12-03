#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ab_c1.py — C1（锚点亮度过度校正）的 A/B

做法：把已采样本原样重放一遍，唯一变量是请求里的 c1_strength。
  C1=0 的成片就是基线（reports/samples/<id>/final.png，已算进 baseline_v1.csv）
  C1=1 的成片存成 final_c1.png，不覆盖基线

用法
----
    python reports/ab_c1.py --only c01 c03 c04 c05 c06
    python reports/ab_c1.py --strength 1.3 --only c06

产出
----
    reports/samples/<id>/final_c1.png
    reports/ab_c1.csv       逐样本 A/B 对照
"""
import argparse
import csv
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import ab_bench as AB              # noqa: E402
import sample_matrix as SM         # noqa: E402


def rebuild_groups(sid):
    """按已落盘的 mask 重建请求体，保证与基线用的是同一块选区。

    底图直接读 samples/<id>/base.png，不按 base_key 去加载：早期样本（c01~c05）
    是 2048 的放大版，与 A 底图（1024）尺寸不同，按 key 加载会让 mask 对不上。
    """
    d = os.path.join(SM.SAMP_DIR, sid)
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    base = Image.open(os.path.join(d, "base.png")).convert("RGB")
    masks = {}
    parts = []
    for g in meta["groups"]:
        part = g.get("part") or ("region%d" % (g["i"] + 1))
        parts.append((part, g))
        mp = os.path.join(d, "mask_%d.png" % (g["i"] + 1))
        if not os.path.exists(mp):        # 早期样本（c01~c05）单组叫 mask.png
            mp = os.path.join(d, "mask.png")
        masks[part] = Image.open(mp).convert("L")
    item = {"id": sid, "page": meta["page"], "groups": [
        dict(part=p, color=g.get("color"), pack=g.get("pack")) for p, g in parts]}
    gs, tg, _ = SM.build_groups(item, masks, base.size, for_preview=False)
    return base, gs, tg, meta


def run_one(sid, strength):
    base, gs, tg, meta = rebuild_groups(sid)
    body = {
        "module": meta["page"], "base": SM.b64url(base), "groups": gs, "quality": "2k",
        "weight_direct": True, "texture_lock": True, "pbr_local": False,
        "color_mode": (meta["page"] == "color"),
        "c1_strength": strength,
    }
    d = SM.post("/api/generate", body, timeout=1500)
    if not d.get("ok"):
        raise RuntimeError(d.get("msg"))
    p = os.path.join(SM.SAMP_DIR, sid, "final_c1.png")
    SM.save_url(d["image"], p)
    c1 = d.get("c1") or {}
    print("      ok c1=%s" % c1)
    return p, tg


def score(base_p, final_p, mask_p, page, target_hex):
    base = Image.open(base_p).convert("RGB")
    final = Image.open(final_p).convert("RGB")
    mask = np.asarray(Image.open(mask_p).convert("L").resize(base.size)) > 127
    if page == "color":
        return AB.metrics_color(base, final, mask, target_hex)
    return AB.metrics_fabric(base, final, mask)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", required=True)
    ap.add_argument("--strength", type=float, default=1.0)
    a = ap.parse_args()

    base_rows = {r["sample_id"]: r for r in
                 csv.DictReader(open(os.path.join(HERE, "baseline_v1.csv"), encoding="utf-8"))}
    man = {s["id"]: s for s in
           json.load(open(os.path.join(HERE, "samples.json"), encoding="utf-8"))["samples"]}
    rows = []
    for sid in a.only:
        if sid not in man:
            print("跳过 %s：清单里没有" % sid)
            continue
        s = man[sid]
        # 清单里的 id 是「样本-组」（c06-g1），磁盘目录只按样本（c06）
        sid_dir = sid.split("-g")[0]
        print("[%s] %s %s → %s" % (sid, s["page"], s.get("part"),
                                   s.get("target_hex") or s.get("pack")))
        try:
            fp, tg = run_one(sid_dir, a.strength)
        except Exception as e:                                  # noqa: BLE001
            print("      失败：%s" % e)
            continue
        args = (os.path.join(HERE, s["base"]), os.path.join(HERE, s["final"]),
                os.path.join(HERE, s["mask"]))
        try:
            off = score(*args, s["page"], s.get("target_hex"))
            on = score(os.path.join(HERE, s["base"]), fp,
                       os.path.join(HERE, s["mask"]), s["page"], s.get("target_hex"))
        except Exception as e:                                  # noqa: BLE001
            print("      打分失败：%s" % e)
            continue
        r = {"sample_id": sid, "page": s["page"],
             "L_target": round(float(AB.hex_to_lab(s["target_hex"])[0]), 1)
             if s.get("target_hex") else ""}
        for k in ("residual", "improve", "dE_p90", "dL", "detail", "seam_continuity"):
            r[k + "_off"] = "" if off.get(k) is None else round(off[k], 4)
            r[k + "_on"] = "" if on.get(k) is None else round(on[k], 4)
        rows.append(r)
        print("      dL %+.1f → %+.1f ｜ resid %.3f → %.3f ｜ improve %.3f → %.3f"
              % (off.get("dL") or 0, on.get("dL") or 0,
                 off.get("residual") or 0, on.get("residual") or 0,
                 off.get("improve") or 0, on.get("improve") or 0))

    if not rows:
        print("没有成功的样本")
        return 1
    out = os.path.join(HERE, "ab_c1.csv")
    # 合并已有结果：A/B 会分几批跑，覆盖写会丢掉前几批
    old = []
    if os.path.exists(out):
        old = [r for r in csv.DictReader(open(out, encoding="utf-8"))
               if r["sample_id"] not in {x["sample_id"] for x in rows}]
    merged = old + [{k: str(v) for k, v in r.items()} for r in rows]
    keys = list(rows[0].keys())
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in merged:
            w.writerow({k: r.get(k, "") for k in keys})
    print("\n已写入 %s（本次 %d 条，累计 %d 条）" % (out, len(rows), len(merged)))

    def med(k):
        return np.median([float(r[k]) for r in merged if r.get(k) not in ("", None)])
    print("\n%-14s %8s %8s %8s" % ("指标", "C1=0", "C1=%.1f" % a.strength, "变化"))
    for k in ("residual", "improve", "dE_p90", "dL", "detail"):
        if any(r.get(k + "_off") not in ("", None) for r in merged):
            m0, m1 = med(k + "_off"), med(k + "_on")
            print("%-14s %8.3f %8.3f %+8.3f" % (k, m0, m1, m1 - m0))
    return 0


if __name__ == "__main__":
    sys.exit(main())
