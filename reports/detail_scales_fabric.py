#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""detail_scales_fabric.py — 面料 9 组的双尺度细节复算（零生图额度）

回答一个问题：W2 的 detail 上涨，是「颗粒更真」还是「拿结构换颗粒」？
  fine   = 像素级高频比（≈ 现有 detail 口径，对皮纹颗粒敏感）
  coarse = ÷4 降采后的高频比（缝线/裁片轮廓/标记等大尺度结构）

判读：两尺度同涨才算细节更好；fine↑ + coarse↓ = 结构被纹理吃掉。

产出：reports/detail-scales-fabric.md / .csv
"""
import csv
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import quality_metrics as QM                 # noqa: E402
import paired_stats as PS                    # noqa: E402

BK = os.path.join(HERE, "_v1_backup_20261203_171153", "samples")
NOW = os.path.join(HERE, "samples")
ITEMS = [("f%02d-g1" % i, "f%02d" % i, "mask_1.png") for i in range(1, 9)]
ITEMS.insert(4, ("f04-g2", "f04", "mask_2.png"))


def main():
    rows = []
    for sid_full, sid, mfn in ITEMS:
        po = os.path.join(BK, sid, "final.png")
        pn = os.path.join(NOW, sid, "final.png")
        mp = os.path.join(NOW, sid, mfn)
        if not (os.path.isfile(po) and os.path.isfile(pn) and os.path.isfile(mp)):
            continue
        mask = np.asarray(Image.open(mp).convert("L")) > 127
        base = Image.open(os.path.join(NOW, sid, "base.png")).convert("RGB")
        o = Image.open(po).convert("RGB")
        n = Image.open(pn).convert("RGB")
        fo, co = QM.detail_scales(o, base, mask, 4)
        fn, cn = QM.detail_scales(n, base, mask, 4)
        rows.append({"id": sid_full, "fine_old": fo, "fine_new": fn, "fine_d": fn - fo,
                     "coarse_old": co, "coarse_new": cn, "coarse_d": cn - co})

    fine = [r["fine_d"] for r in rows]
    coarse = [r["coarse_d"] for r in rows]
    L = ["# 面料双尺度细节复算（9 组）\n",
         "日期：2026-12-04　零生图额度　口径见 `quality_metrics.detail_scales()`\n",
         "\n| id | fine 旧 | fine 新 | fine Δ | coarse 旧 | coarse 新 | coarse Δ |",
         "|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append("| %s | %.3f | %.3f | %+.3f | %.3f | %.3f | %+.3f |" % (
            r["id"], r["fine_old"], r["fine_new"], r["fine_d"],
            r["coarse_old"], r["coarse_new"], r["coarse_d"]))
    L.append("")
    for name, v in (("fine（颗粒）", fine), ("coarse（结构）", coarse)):
        lo, hi = PS.boot_ci(v)
        p, k, n = PS.sign_test(v)
        L.append("- **%s**：中位 Δ %+.3f，95%%CI [%+.3f, %+.3f]，上升 %d/%d，符号检验 p=%.4f"
                 % (name, float(np.median(v)), lo, hi, k, n, p))
    both_up = sum(1 for r in rows if r["fine_d"] > 0 and r["coarse_d"] > 0)
    trade = sum(1 for r in rows if r["fine_d"] > 0 and r["coarse_d"] < 0)
    L.append("\n- 两尺度同涨：**%d/%d**；颗粒涨但结构跌：**%d/%d**" % (both_up, len(rows), trade, len(rows)))
    L.append("\n> 判读：fine 涨而 coarse 跌的组，属于「结构换颗粒」，不能记为细节改善。\n")

    md = os.path.join(HERE, "detail-scales-fabric.md")
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    csvp = os.path.join(HERE, "detail_scales_fabric.csv")
    with open(csvp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
    print("\n".join(L[3:]))
    print("已写入", md, "与", csvp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
