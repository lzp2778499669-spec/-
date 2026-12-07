#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""baseline_clean_20261204.py — 干净基线复算（零生图，读刚跑出来的 8 样本）

回答三个问题：
  1) 这条链路自己有没有把结构吃掉：final vs raw（同一次生成，唯一变量=后处理）
  2) 相对 12-03 那版基线有没有退化：new final vs v1 备份 final
  3) 端点这次到底画了多少：漏画率（mask 内 |out-base|<10 的占比）

产出：reports/baseline-clean-20261204.md / .csv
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

SAMPLES = os.path.join(HERE, "samples")
BK = os.path.join(HERE, "_v1_backup_20261203_171153", "samples")

ITEMS = [("f%02d-g1" % i, "f%02d" % i, "mask_1.png") for i in range(1, 9)]
ITEMS.insert(4, ("f04-g2", "f04", "mask_2.png"))


def miss_rate(raw, base, mask):
    """AI 原片在 mask 内与底图几乎没差异的像素占比 = 漏画率。"""
    r = np.asarray(raw.convert("RGB"), np.float32)
    b = np.asarray(base.convert("RGB"), np.float32)
    d = np.abs(r - b).max(axis=2)
    return float((d[mask] < 10).mean())


def main():
    rows = []
    for sid_full, sid, mfn in ITEMS:
        d = os.path.join(SAMPLES, sid)
        if not os.path.isdir(d):
            continue
        mask = np.asarray(Image.open(os.path.join(d, mfn)).convert("L")) > 127
        base = Image.open(os.path.join(d, "base.png")).convert("RGB")
        fin = Image.open(os.path.join(d, "final.png")).convert("RGB")
        raw_p = os.path.join(d, "raw.png")
        raw = Image.open(raw_p).convert("RGB") if os.path.exists(raw_p) else None

        fr_f, fc_f = QM.detail_scales(fin, base, mask, 4)
        seam_f = QM.seam_continuity_lp(fin, mask, 12, 2.0)
        r = dict(id=sid_full, sid=sid,
                 fine=round(fr_f, 4), coarse=round(fc_f, 4),
                 seam_lp=round(seam_f, 4),
                 miss=None, fine_raw=None, coarse_raw=None,
                 d_fine=None, d_coarse=None,
                 bk_fine=None, bk_coarse=None, d_fine_bk=None, d_coarse_bk=None)

        if raw is not None:
            fr_r, fc_r = QM.detail_scales(raw, base, mask, 4)
            r["miss"] = round(miss_rate(raw, base, mask), 4)
            r["fine_raw"] = round(fr_r, 4)
            r["coarse_raw"] = round(fc_r, 4)
            r["d_fine"] = round(fr_f - fr_r, 4)
            r["d_coarse"] = round(fc_f - fc_r, 4)

        # 污染分级：漏画率决定这一组的成片有多少是「平铺补齐」而不是 AI 画的。
        # <10% 可用；10~25% 轻微；>25% 由补齐主导，指标不能当基线。
        if r["miss"] is None:
            r["state"] = "无 raw"
        elif r["miss"] < 0.10:
            r["state"] = "可用"
        elif r["miss"] < 0.25:
            r["state"] = "轻微"
        else:
            r["state"] = "**污染**"

        bp = os.path.join(BK, sid, "final.png")
        if os.path.exists(bp):
            bf = Image.open(bp).convert("RGB")
            if bf.size != fin.size:
                bf = bf.resize(fin.size)
            bk_fr, bk_fc = QM.detail_scales(bf, base, mask, 4)
            r["bk_fine"] = round(bk_fr, 4)
            r["bk_coarse"] = round(bk_fc, 4)
            r["d_fine_bk"] = round(fr_f - bk_fr, 4)
            r["d_coarse_bk"] = round(fc_f - bk_fc, 4)
        rows.append(r)

    L = ["# 干净基线复算（面料 8 样本 / 9 组，2026-12-04 10:45–10:54）\n",
         "链路：新 PBR 叠加式（默认开）+ `coverage_fill_neutral` + `coverage_fill_align`。\n",
         "\n> **本批次不是干净基线。** 8 次请求里只有 2 组漏画 <10%，其余 7 组 AI 大面积没画，",
         "> 成片由「平铺补齐」主导。分级见下表 state 列：可用 / 轻微 / 污染。",
         "> 因此 §2 的两组汇总必须分开读：**只有「可用」子集能证明后处理效果**，全量汇总反映的是补齐能力。\n",
         "\n## 1. 逐组\n",
         "| id | 漏画率 | 状态 | fine raw→final | coarse raw→final | seam_lp | vs 12-03 fine | vs 12-03 coarse |",
         "|---|---:|---|---|---|---:|---|---|"]
    for r in rows:
        L.append("| %s | %s | %s | %s → %s (%s) | %s → %s (%s) | %.3f | %s | %s |" % (
            r["id"],
            "—" if r["miss"] is None else "%.1f%%" % (100 * r["miss"]),
            r["state"],
            "—" if r["fine_raw"] is None else "%.3f" % r["fine_raw"], "%.3f" % r["fine"],
            "—" if r["d_fine"] is None else "%+.3f" % r["d_fine"],
            "—" if r["coarse_raw"] is None else "%.3f" % r["coarse_raw"], "%.3f" % r["coarse"],
            "—" if r["d_coarse"] is None else "%+.3f" % r["d_coarse"],
            r["seam_lp"],
            "—" if r["d_fine_bk"] is None else "%+.3f" % r["d_fine_bk"],
            "—" if r["d_coarse_bk"] is None else "%+.3f" % r["d_coarse_bk"]))

    def summarize(title, vals, note):
        vals = [v for v in vals if v is not None]
        if len(vals) < 3:
            L.append("\n- **%s**：样本不足" % title)
            return
        lo, hi = PS.boot_ci(vals)
        p, k, n = PS.sign_test(vals)
        up = sum(1 for v in vals if v > 0)
        L.append("- **%s**（%s）：中位 %+.3f，95%%CI [%+.3f, %+.3f]，上升 %d/%d，p=%.4f"
                 % (title, note, float(np.median(vals)), lo, hi, up, n, p))

    L.append("\n## 2. 汇总（配对 bootstrap 20000 次 + 精确符号检验）\n")
    summarize("后处理净增 fine（final−raw）", [r["d_fine"] for r in rows], "同一次生成内，全 9 组")
    summarize("后处理净增 coarse（final−raw）", [r["d_coarse"] for r in rows], "同一次生成内，全 9 组")
    summarize("相对 12-03 基线 fine", [r["d_fine_bk"] for r in rows], "跨版本，全 9 组")
    summarize("相对 12-03 基线 coarse", [r["d_coarse_bk"] for r in rows], "跨版本，全 9 组")

    clean = [r for r in rows if r["state"] == "可用"]
    L.append("\n### 2.1 只看「可用」子集（AI 真画了的那几组）\n")
    if len(clean) >= 2:
        for r in clean:
            L.append("- %s：miss %.1f%%，fine %+.3f，coarse %+.3f，seam_lp %.3f"
                     % (r["id"], 100 * r["miss"], r["d_fine"], r["d_coarse"], r["seam_lp"]))
        summarize("可用子集 fine（final−raw）", [r["d_fine"] for r in clean], "n=%d" % len(clean))
        summarize("可用子集 coarse（final−raw）", [r["d_coarse"] for r in clean], "n=%d" % len(clean))
        L.append("\n> n=%d 时符号检验最小可达 p=%.4f，**只作方向证据，不足以宣称显著**。"
                 % (len(clean), 2.0 ** -len(clean)))
    else:
        L.append("- 可用组不足 2 组，无法汇总。")

    L.append("\n### 2.2 端点状态\n")

    miss = [r["miss"] for r in rows if r["miss"] is not None]
    if miss:
        L.append("- **端点漏画率**：中位 %.1f%%，最大 %.1f%%（阈值 20%%），"
                 "可用 %d/%d 组" % (100 * float(np.median(miss)), 100 * max(miss),
                                    len([m for m in miss if m < 0.10]), len(miss)))
    both_up = sum(1 for r in rows if (r["d_fine"] or 0) > 0 and (r["d_coarse"] or 0) > 0)
    trade = sum(1 for r in rows if (r["d_fine"] or 0) > 0 and (r["d_coarse"] or 0) < 0)
    L.append("- **双尺度同涨 %d/%d**；颗粒涨但结构跌 %d/%d（旧替换式时为 5/9）"
             % (both_up, len(rows), trade, len(rows)))
    L.append("\n> 判读：同涨才算细节真改善；fine↑ + coarse↓ = 拿结构换颗粒。\n")

    md = os.path.join(HERE, "baseline-clean-20261204.md")
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    with open(os.path.join(HERE, "baseline_clean_20261204.csv"), "w",
              encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(L[3:]))


if __name__ == "__main__":
    main()
