#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""repeat_sigma_color.py — 用已有重复成片测「色系页」的真实测量噪声 σ

背景
----
总纲 §0.5 的 SIGMA 里 detail=0.03 显然偏小（f01 重复实测 0.15 级），
dE_p90=2.39 / dL=1.68 也只有一个来源。M2 的判定（dE_p90 −2.93、|dL| −3.13
"在噪声内"）完全取决于这两个 σ，所以必须先把 σ 量准。

零生图额度：直接复用 2026-12-03 已经跑出来的同配置重复成片
  c06  final_rep1..3      （1 组 × 3 次）
  c07  final_rep1..3      （1 组 × 3 次）
  c13  final_rep1, rep3   （3 组 × 2 次）

口径说明（重要）
----------------
residual / dE_p90 / dL 只依赖「成片 + mask + 目标色」，与底图无关，跨版本可比。
detail / improve 依赖底图，而 c06/c07/c13 的 base.png 在 17:12–17:24 被重渲染过，
早于重复成片的 14:47–14:59，两者的底图不一定同源 → detail 只作参考、不进 σ。

用法
----
    python reports/repeat_sigma_color.py
产出
----
    reports/repeat_sigma_color.csv   逐组逐次测量值
    reports/repeat-sigma-color.md    汇总 + 与现有 SIGMA 对比
"""
import csv
import json
import math
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ab_bench as AB                      # noqa: E402

SAMP = os.path.join(HERE, "samples")
# 只用「同一次运行内连拍」的重复成片
REPS = {
    "c06": ["final_rep1.png", "final_rep2.png", "final_rep3.png"],
    "c07": ["final_rep1.png", "final_rep2.png", "final_rep3.png"],
    "c13": ["final_rep1.png", "final_rep3.png"],
}
# 只与底图无关的指标进 σ
STABLE = ("residual", "dE_p90", "dL")
REF = ("detail",)


def load_rgb(p):
    return Image.open(p).convert("RGB")


def masks_of(sid, meta):
    out = []
    for gi in range(len(meta["groups"])):
        p = os.path.join(SAMP, sid, "mask_%d.png" % (gi + 1))
        out.append(p if os.path.isfile(p) else None)
    return out


def aligned_residual(base, final, mask, hexv, shifts):
    """在 mask 平移 ±px 下算 residual，用于验证旧成片与当前 mask 是否对位。

    若 mask 对位正确，residual 应在 (0,0) 取最小值；若在其它偏移处更小，
    说明 mask 与成片错位，σ 不可信。
    """
    res = {}
    for dx, dy in shifts:
        # mask 可能是 bool 或 uint8，统一先按 bool 处理再平移，避免二次阈值化把 True 抹成 False
        m0 = np.asarray(mask) > 127 if np.asarray(mask).dtype != bool else np.asarray(mask)
        m = np.roll(np.roll(m0, dy, axis=0), dx, axis=1)
        r = AB.metrics_color(base, final, m, hexv)["residual"]
        res[(dx, dy)] = r
    return res


def main():
    rows = []
    per_group = {}
    for sid, files in REPS.items():
        d = os.path.join(SAMP, sid)
        meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
        base = load_rgb(os.path.join(d, "base.png"))
        mps = masks_of(sid, meta)
        for gi, g in enumerate(meta["groups"]):
            if not mps[gi]:
                print("跳过 %s g%d：缺 mask" % (sid, gi + 1))
                continue
            mask = np.asarray(Image.open(mps[gi]).convert("L")) > 127
            key = "%s-g%d" % (sid, gi + 1)
            for fn in files:
                p = os.path.join(d, fn)
                if not os.path.isfile(p):
                    continue
                m = AB.metrics_color(base, load_rgb(p), mask, g["color"])
                row = {"group": key, "rep": fn, "coverage_pct": round(100 * mask.mean(), 2)}
                for k in STABLE + REF:
                    v = m.get(k)
                    row[k] = "" if v is None else round(float(v), 4)
                rows.append(row)
                per_group.setdefault(key, []).append(m)

    # ---- 对位诊断（c06 g1，两轴各 ±20px）----
    diag = {}
    d = os.path.join(SAMP, "c06")
    meta = json.load(open(os.path.join(d, "meta.json"), encoding="utf-8"))
    base = load_rgb(os.path.join(d, "base.png"))
    mask = np.asarray(Image.open(os.path.join(d, "mask_1.png")).convert("L")) > 127
    fin = load_rgb(os.path.join(d, "final_rep1.png"))
    shifts = [(0, 0), (-20, 0), (20, 0), (0, -20), (0, 20), (-40, 0), (40, 0)]
    diag = aligned_residual(base, fin, mask, meta["groups"][0]["color"], shifts)

    # ---- 合并组内 σ（pooled，ddof=1）----
    pooled = {}
    detail_lines = []
    for k in STABLE:
        num, den = 0.0, 0.0
        parts = []
        for key, ms in per_group.items():
            vals = [float(m[k]) for m in ms if m.get(k) is not None]
            if len(vals) < 2:
                parts.append("%s n=%d 不参与" % (key, len(vals)))
                continue
            s = float(np.std(vals, ddof=1))
            df = len(vals) - 1
            num += df * s * s
            den += df
            parts.append("%s n=%d σ=%.3f" % (key, len(vals), s))
        pooled[k] = math.sqrt(num / den) if den else None
        detail_lines.append((k, parts, den))
    # 单组 σ 仅用于参考
    per_group_sigma = {}
    for key, ms in per_group.items():
        for k in STABLE + REF:
            vals = [float(m[k]) for m in ms if m.get(k) is not None]
            if len(vals) >= 2:
                per_group_sigma.setdefault(k, {})[key] = float(np.std(vals, ddof=1))

    csv_p = os.path.join(HERE, "repeat_sigma_color.csv")
    with open(csv_p, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "rep", "coverage_pct"] + list(STABLE + REF))
        w.writeheader()
        w.writerows(rows)

    OLD = {"residual": 0.030, "dE_p90": 2.39, "dL": 1.68, "detail": 0.03}
    L = []
    L.append("# 色系页测量噪声底（重复成片离线复算）\n")
    L.append("日期：2026-12-04　零生图额度　样本：c06(1组×3)、c07(1组×3)、c13(3组×2)\n")
    L.append("\n## 1. 对位诊断（c06-g1，mask 平移后 residual）\n")
    L.append("| 偏移 | residual |")
    L.append("|---|---:|")
    for (dx, dy), v in diag.items():
        L.append("| (%+d,%+d) | %s |" % (dx, dy, "%.4f" % v if v is not None else "-"))
    best = min((v, k) for k, v in diag.items() if v is not None)
    L.append("\n最小 residual 出现在 %s（%.4f）；(0,0) 为 %.4f。"
             % (best[1], best[0], diag[(0, 0)]))
    if best[1] == (0, 0):
        L.append("→ mask 与重复成片对位正确，σ 可用。\n")
    else:
        L.append("→ **对位可疑**，σ 需谨慎解读。\n")

    L.append("\n## 2. 组内 σ（pooled，ddof=1）\n")
    L.append("| 指标 | pooled σ | 自由度 | 现有 SIGMA | 比值 | 单组明细 |")
    L.append("|---|---:|---:|---:|---:|---|")
    for k, parts, df in detail_lines:
        p = pooled[k]
        old = OLD.get(k)
        L.append("| %s | %s | %d | %.3f | %s | %s |" % (
            k, "%.4f" % p if p is not None else "-", df, old,
            "%.2fx" % (p / old) if (p and old) else "-", "；".join(parts)))
    L.append("\n注：`detail` 依赖底图，而底图在重复成片之后被重渲染过，**仅作参考、不用于判定**。\n")

    L.append("\n## 3. 逐组逐次测量值\n")
    L.append("| group | rep | coverage% | " + " | ".join(STABLE + REF) + " |")
    L.append("|---|---|---:|" + "|".join(["---:"] * len(STABLE + REF)) + "|")
    for r in rows:
        L.append("| %s | %s | %s | %s |" % (
            r["group"], r["rep"].replace("final_", "").replace(".png", ""), r["coverage_pct"],
            " | ".join(str(r[k]) for k in STABLE + REF)))
    L.append("")

    md = os.path.join(HERE, "repeat-sigma-color.md")
    open(md, "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("已写入", csv_p, "与", md)
    for k, parts, df in detail_lines:
        print("%-9s pooled σ=%s df=%d old=%.3f | %s" % (
            k, "%.4f" % pooled[k] if pooled[k] is not None else "-", df, OLD.get(k, 0),
            "；".join(parts)))
    print("diag", {k: (round(v, 4) if v is not None else None) for k, v in diag.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
