#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""relief_gain_sweep.py — 凹凸注入强度扫描（零生图额度，精确口径）

思路
----
PBR 凹凸注入是**纯本地后处理**：`raw.png`（AI 原片）→ `final.png`（注入后）。
所以生产实际注入的向量就是 `delta = final - raw`。

不去复刻算法（复刻会有 0.83 倍幅度偏差），直接把这个实测向量按 gain 缩放：

    out_g = final·(1-α) + (raw + g·delta)·α      α = 羽化掩膜

- g=0 → 纯 AI 原片（只保留选区外的其他 pass 结果）
- g=1 → **按定义精确等于现有 final.png**
- 0<g<1 → 生产注入量的等比缩减

于是「凹凸是不是压过头」变成一个可精确控制的连续实验，不烧任何生图额度。

产出：reports/relief-gain-sweep.md / .csv
"""
import csv
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import quality_metrics as QM                 # noqa: E402
import recompose                             # noqa: E402

SAMP = os.path.join(HERE, "samples")
GAINS = (0.0, 0.25, 0.5, 0.65, 0.8, 1.0)


def main():
    rows, val = [], []
    dirs = sorted(d for d in os.listdir(SAMP) if d.startswith("f"))
    for sid in dirs:
        mp0 = os.path.join(SAMP, sid, "meta.json")
        raw_p = os.path.join(SAMP, sid, "raw.png")
        fin_p = os.path.join(SAMP, sid, "final.png")
        base_p = os.path.join(SAMP, sid, "base.png")
        if not all(os.path.isfile(p) for p in (mp0, raw_p, fin_p, base_p)):
            continue
        meta = json.load(open(mp0, encoding="utf-8"))
        raw = Image.open(raw_p).convert("RGB")
        fin = Image.open(fin_p).convert("RGB")
        base = Image.open(base_p).convert("RGB")
        if raw.size != fin.size:
            fin = fin.resize(raw.size, Image.LANCZOS)
        r = np.asarray(raw, dtype=np.float32)
        f = np.asarray(fin, dtype=np.float32)
        delta = f - r

        for gi, g in enumerate(meta["groups"]):
            mp = os.path.join(SAMP, sid, "mask_%d.png" % (gi + 1))
            if not os.path.isfile(mp):
                continue
            mask = np.asarray(Image.open(mp).convert("L")) > 127
            alpha = np.clip(recompose._feather_mask(mask.astype(np.float32), border_px=2.0), 0, 1)[..., None]
            inside = float(np.abs(delta[mask]).mean())
            outside = float(np.abs(delta[~mask]).mean())
            val.append({"id": "%s-g%d" % (sid, gi + 1), "delta_in": inside, "delta_out": outside})

            for gain in GAINS:
                img = np.clip(f * (1 - alpha) + (r + delta * gain) * alpha, 0, 255).astype(np.uint8)
                im = Image.fromarray(img)
                fine, coarse = QM.detail_scales(im, base, mask, 4)
                rows.append({"id": "%s-g%d" % (sid, gi + 1), "gain": gain,
                             "fine": round(fine, 4), "coarse": round(coarse, 4),
                             "seam_lp": round(QM.seam_continuity_lp(im, mask, 12, 2.0), 4),
                             "bstep": round(QM.boundary_step_score(im, base, mask), 4)})

    ids = sorted({r["id"] for r in rows})
    md = ["# 凹凸注入强度扫描（零生图额度，精确口径）\n",
          "日期：2026-12-04　样本：%s\n" % "、".join(ids),
          "\n> 口径：`out_g = final·(1-α) + (raw + g·(final-raw))·α`。"
          "g=1 按定义等于现有 final，g=0 等于纯 AI 原片。不依赖算法复刻。\n",
          "\n## 0. 注入量自检（选区内外的实测变化）\n",
          "| id | 选区内 MAE | 选区外 MAE | 判读 |", "|---|---:|---:|---|"]
    for v in val:
        ok = v["delta_in"] > 8 and v["delta_out"] < v["delta_in"] / 2
        md.append("| %s | %.2f | %.2f | %s |" % (v["id"], v["delta_in"], v["delta_out"],
                                                 "注入集中在选区内" if ok else "**选区外也有明显改动**"))

    md += ["\n## 1. 相对纯 AI 原片（g=0）的增量 · 中位数\n",
           "| gain | Δfine | Δcoarse | Δseam_lp | 达标组数(fine↑且coarse持平) |",
           "|---:|---:|---:|---:|---:|"]
    base0 = {r["id"]: r for r in rows if r["gain"] == 0.0}
    for gain in GAINS:
        sub = {r["id"]: r for r in rows if r["gain"] == gain}
        df = [sub[k]["fine"] - base0[k]["fine"] for k in sub if k in base0]
        dc = [sub[k]["coarse"] - base0[k]["coarse"] for k in sub if k in base0]
        ds = [sub[k]["seam_lp"] - base0[k]["seam_lp"] for k in sub if k in base0]
        good = sum(1 for k in sub if k in base0
                   and sub[k]["fine"] - base0[k]["fine"] > 0.10
                   and sub[k]["coarse"] - base0[k]["coarse"] > -0.05)
        md.append("| %.2f | %+.3f | %+.3f | %+.3f | %d/%d |"
                  % (gain, float(np.median(df)), float(np.median(dc)),
                     float(np.median(ds)), good, len(df)))

    md.append("\n## 2. 逐组逐档\n")
    md.append("| id | gain | fine | coarse | seam_lp | bstep |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        md.append("| %s | %.2f | %.3f | %.3f | %+.3f | %.3f |"
                  % (r["id"], r["gain"], r["fine"], r["coarse"], r["seam_lp"], r["bstep"]))

    md.append("\n## 3. 自适应选档模拟（规则同 `quality_metrics.pick_relief_gain`）\n")
    md.append("规则：取满足 `coarse >= coarse(g0) - 0.05` 且 `fine - fine(g0) >= 0.10` 的最大档；"
              "都不满足则 0（不注入）。\n")
    md.append("| id | 当前(g=1) Δfine | 当前 Δcoarse | 选档 | 选档后 Δfine | 选档后 Δcoarse |")
    md.append("|---|---:|---:|---:|---:|---:|")

    per_sample = {}
    for sid in sorted({r["id"] for r in rows}):
        per_sample[sid] = {r["gain"]: r for r in rows if r["id"] == sid}

    cur_f, cur_c, picked_f, picked_c, kept = [], [], [], [], 0
    for sid, per in per_sample.items():
        f0, c0 = per[0.0]["fine"], per[0.0]["coarse"]
        pick = 0.0
        for g in GAINS:
            if g <= 0:
                continue
            if per[g]["coarse"] >= c0 - 0.05 and per[g]["fine"] - f0 >= 0.10:
                pick = g
        if pick > 0:
            kept += 1
        cur_f.append(per[1.0]["fine"] - f0)
        cur_c.append(per[1.0]["coarse"] - c0)
        picked_f.append(per[pick]["fine"] - f0)
        picked_c.append(per[pick]["coarse"] - c0)
        md.append("| %s | %+.3f | %+.3f | %.2f | %+.3f | %+.3f |"
                  % (sid, per[1.0]["fine"] - f0, per[1.0]["coarse"] - c0, pick,
                     per[pick]["fine"] - f0, per[pick]["coarse"] - c0))
    md.append("\n- 当前全局 g=1：中位 Δfine **%+.3f**、Δcoarse **%+.3f**"
              % (float(np.median(cur_f)), float(np.median(cur_c))))
    md.append("- 自适应选档：中位 Δfine **%+.3f**、Δcoarse **%+.3f**"
              % (float(np.median(picked_f)), float(np.median(picked_c))))
    md.append("- 仍保留注入的组：**%d/%d**（其余回落到纯 AI 原片）"
              % (kept, len(per_sample)))

    out_md = os.path.join(HERE, "relief-gain-sweep.md")
    open(out_md, "w", encoding="utf-8").write("\n".join(md) + "\n")
    csvp = os.path.join(HERE, "relief_gain_sweep.csv")
    with open(csvp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\n".join(md[:22]))
    print("...\n已写入", out_md, "与", csvp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
