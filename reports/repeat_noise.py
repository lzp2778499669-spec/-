#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""repeat_noise.py — 测「同一条样本重复跑」的噪声底

为什么要测
----------
生图端点只收 contents + generationConfig，**没有 seed**。同一条请求连跑两次，
成片不会一样。C1 的 A/B 里 dL 的变化是 ±1 还是 ±10，如果 ±10 全在噪声范围内，
那 A/B 就什么都没证明。

所以先量噪声：同一样本、同参数连跑 N 次，看 dL / residual / dE_p90 的
标准差。之后任何通道的效果必须大于这个 σ 才算数。

用法
----
    python reports/repeat_noise.py --only c06-g1 c13-g1 c07-g1 --reps 3
    python reports/repeat_noise.py --only c06-g1 --reps 3 --strength 1.0

产出
----
    reports/samples/<样本>/final_rep<k>.png
    reports/repeat_noise.csv
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ab_c1 as A1                  # noqa: E402  复用请求重建与打分口径
import sample_matrix as SM          # noqa: E402
import json                         # noqa: E402

KEYS = ("residual", "improve", "dE_p90", "dL", "detail")


def run_once(sid_dir, sid_full, strength, k, tag="rep"):
    base, gs, tg, meta = A1.rebuild_groups(sid_dir)
    body = {
        "module": meta["page"], "base": SM.b64url(base), "groups": gs, "quality": "2k",
        "weight_direct": True, "texture_lock": True, "pbr_local": False,
        "color_mode": (meta["page"] == "color"),
        "c1_strength": strength,
    }
    d = SM.post("/api/generate", body, timeout=1500)
    if not d.get("ok"):
        raise RuntimeError(d.get("msg"))
    p = os.path.join(SM.SAMP_DIR, sid_dir, "final_%s%d.png" % (tag, k))
    SM.save_url(d["image"], p)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", required=True)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--strength", type=float, default=0.0)
    ap.add_argument("--tag", default="rep",
                    help="成片文件名前缀：final_<tag><k>.png，换代码版本对比时用不同 tag")
    a = ap.parse_args()

    man = {s["id"]: s for s in json.load(
        open(os.path.join(HERE, "samples.json"), encoding="utf-8"))["samples"]}
    rows = []
    for sid in a.only:
        s = man.get(sid)
        if not s:
            print("跳过 %s：清单里没有" % sid)
            continue
        sid_dir = sid.split("-g")[0]
        print("[%s] C1=%.1f 重复 %d 次" % (sid, a.strength, a.reps))
        for k in range(1, a.reps + 1):
            try:
                fp = run_once(sid_dir, sid, a.strength, k, a.tag)
            except Exception as e:                              # noqa: BLE001
                print("      rep%d 失败：%s" % (k, e))
                continue
            m = A1.score(os.path.join(HERE, s["base"]), fp,
                         os.path.join(HERE, s["mask"]), s["page"], s.get("target_hex"))
            r = {"sample_id": sid, "rep": k, "strength": a.strength}
            for key in KEYS:
                r[key] = "" if m.get(key) is None else round(float(m[key]), 4)
            rows.append(r)
            print("      rep%d  dL %+6.2f ｜ resid %.3f ｜ dE_p90 %5.1f ｜ detail %.2f"
                  % (k, m.get("dL") or 0, m.get("residual") or 0,
                     m.get("dE_p90") or 0, m.get("detail") or 0))

    if not rows:
        print("没有成功样本")
        return 1

    out = os.path.join(HERE, "repeat_noise.csv")
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["sample_id", "rep", "strength"] + list(KEYS))
        w.writeheader()
        w.writerows(rows)

    print("\n## 重复噪声（同参数、同选区，只换一次运行）")
    print("%-9s %5s %-28s %-26s" % ("id", "n", "dL  mean±sd", "residual mean±sd"))
    pooled = {k: [] for k in KEYS}
    for sid in a.only:
        rs = [r for r in rows if r["sample_id"] == sid]
        if len(rs) < 2:
            continue
        line = "%-9s %5d" % (sid, len(rs))
        for key, fmt in (("dL", "%+7.2f±%4.2f"), ("residual", "%9.3f±%5.3f")):
            v = np.array([float(r[key]) for r in rs if r[key] != ""])
            line += "  " + (fmt % (v.mean(), v.std(ddof=1)) if len(v) > 1 else "   -")
        print(line)
        for key in KEYS:
            v = [float(r[key]) for r in rs if r[key] != ""]
            if len(v) > 1:
                pooled[key].append(np.std(v, ddof=1))
    print("\n## 合并噪声底（各样本样本内标准差的均值）")
    for key in KEYS:
        if pooled[key]:
            print("  %-10s σ = %.3f" % (key, float(np.mean(pooled[key]))))
    print("\n判据：任何通道带来的 |变化| 必须 > 2σ 才算有效果，否则是运气。")
    print("已写入 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
