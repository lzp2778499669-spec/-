#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""baseline_paint_20261204.py — 按「铺料口径」重算基线与分级（零生图）

为什么要重写 `baseline_clean_20261204.py`
----------------------------------------
旧脚本的 state 列用 `miss_rate`（选区内 |raw−base|<10 的占比）分级。
`paint-gate-20261204.md` 已证明这个口径把两件相反的事混成一个数：
  · AI 真没画（f06 探活原片：miss 78.7% / 铺料 0.0%）
  · AI 画了主面板、但按「保留结构线」没碰包边（f01：miss 39.7% / 铺料 15.2%）
导致 f01/f03/f04/f05 被误判成「污染」，而那批 detail 其实主要是补齐灌的水。

本脚本改成三层口径，生成一张表回答三个不同的问题：
  1. 端点画没画   → `painted_fraction`（铺料比例）+ `sep`（判断口径是否适用）
  2. 后处理加了多少 → final − raw（同一次生成内，唯一变量=后处理）
  3. 跨版本有没有退化 → final vs 12-03 备份 final

分级（`grade` 列）按铺料，不再按 miss：
  sep < 4        → 「同色换料」  颜色判据天然失效（白→白、黑→黑）
  pf ≥ 0.70      → 「全铺」      AI 主导，detail 可比
  pf ≥ 0.40      → 「部分」
  pf ≥ 0.05      → 「保留结构」  AI 铺了但留下包边/走线
  pf <  0.05     → 「真漏画」    该补，且这组的 detail 不能算 AI 的功劳

`miss` 列保留，降级为诊断（diff 口径），不再参与分级。

用法
----
    python reports/baseline_paint_20261204.py                  # 默认读 samples/
    python reports/baseline_paint_20261204.py --tag v2         # 换输出后缀

产出
----
    reports/baseline-paint-<tag>.md / baseline_paint_<tag>.csv
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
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
import ab_c1                                 # noqa: E402

SAMPLES = os.path.join(HERE, "samples")
BK = os.path.join(HERE, "_v1_backup_20261203_171153", "samples")

ITEMS = [("f%02d-g1" % i, "f%02d" % i, "mask_1.png") for i in range(1, 9)]
ITEMS.insert(4, ("f04-g2", "f04", "mask_2.png"))

# 分级阈值。取自 paint-gate §4.1 的实测分离度：
#   真没画 0.0% ｜ 保留结构 11.2–26.5% ｜ 部分 38.1–54.2% ｜ 正常出片 85.9–92.5%
PF_FULL = 0.70
PF_PART = 0.40
PF_KEEP = 0.05
SEP_MIN = 4.0


def load_srv():
    spec = importlib.util.spec_from_file_location("srv", os.path.join(ROOT, "server.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv"] = m
    spec.loader.exec_module(m)
    return m


def miss_rate(raw, base, mask):
    """诊断口径：选区内与底图几乎无差异的像素占比。**不参与分级。**"""
    r = np.asarray(raw.convert("RGB"), np.float32)
    b = np.asarray(base.convert("RGB"), np.float32)
    d = np.abs(r - b).max(axis=2)
    return float((d[mask] < 10).mean())


def grade(pf, sep):
    if sep < SEP_MIN:
        return "同色换料"
    if pf >= PF_FULL:
        return "全铺"
    if pf >= PF_PART:
        return "部分"
    if pf >= PF_KEEP:
        return "保留结构"
    return "**真漏画**"


def group_targets(srv, sid, base, gs):
    """每个分组的 (mask, target_rgb)，按 mask 逐组配对 meta 里的 groups。"""
    out = []
    groups = srv.Handler._groups({"groups": gs}, base.size)
    for g in groups:
        m, _a, _bb = srv._group_mask(base, g)
        if m is None:
            continue
        tgt = None
        try:
            sw = srv.Handler._decode_image(g.get("fabric") or "")
            if sw is not None:
                tgt = srv._median_rgb(sw)
        except Exception:                                      # noqa: BLE001
            pass
        out.append((np.asarray(m, bool), tgt))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="20261204", help="输出文件后缀")
    a = ap.parse_args()

    srv = load_srv()
    rows = []
    for sid_full, sid, mfn in ITEMS:
        d = os.path.join(SAMPLES, sid)
        mp = os.path.join(d, mfn)
        if not os.path.isdir(d) or not os.path.exists(mp):
            print("  跳过 %s（缺 %s）" % (sid_full, mfn))
            continue
        mask = np.asarray(Image.open(mp).convert("L")) > 127
        base = Image.open(os.path.join(d, "base.png")).convert("RGB")
        fin = Image.open(os.path.join(d, "final.png")).convert("RGB")
        raw_p = os.path.join(d, "raw.png")
        raw = Image.open(raw_p).convert("RGB") if os.path.exists(raw_p) else None

        r = dict(id=sid_full, sid=sid, mask_file=mfn,
                 fine=round(QM.detail_scales(fin, base, mask, 4)[0], 4),
                 coarse=round(QM.detail_scales(fin, base, mask, 4)[1], 4),
                 seam_lp=round(QM.seam_continuity_lp(fin, mask, 12, 2.0), 4),
                 paint=None, sep=None, miss=None, state="无 raw",
                 fine_raw=None, coarse_raw=None, d_fine=None, d_coarse=None,
                 bk_fine=None, bk_coarse=None, d_fine_bk=None, d_coarse_bk=None)

        # ---- 铺料口径（主判据）
        try:
            _b, gs, _tg, _meta = ab_c1.rebuild_groups(sid)
            pairs = group_targets(srv, sid, base, gs)
            idx = int(mfn.split("_")[1].split(".")[0]) - 1
            m_i, tgt = pairs[idx] if idx < len(pairs) else (mask, None)
            if raw is not None:
                pf, sep = srv.painted_fraction(raw, base, m_i, tgt)
                r["paint"], r["sep"] = round(pf, 4), round(sep, 2)
        except Exception as e:                                 # noqa: BLE001
            print("  铺料口径失败 %s：%s" % (sid_full, e))

        if raw is not None:
            fr_r, fc_r = QM.detail_scales(raw, base, mask, 4)
            r["miss"] = round(miss_rate(raw, base, mask), 4)
            r["fine_raw"] = round(fr_r, 4)
            r["coarse_raw"] = round(fc_r, 4)
            r["d_fine"] = round(r["fine"] - fr_r, 4)
            r["d_coarse"] = round(r["coarse"] - fc_r, 4)
            if r["paint"] is not None:
                r["state"] = grade(r["paint"], r["sep"])

        bp = os.path.join(BK, sid, "final.png")
        if os.path.exists(bp):
            bf = Image.open(bp).convert("RGB")
            if bf.size != fin.size:
                bf = bf.resize(fin.size)
            bk_fr, bk_fc = QM.detail_scales(bf, base, mask, 4)
            r["bk_fine"] = round(bk_fr, 4)
            r["bk_coarse"] = round(bk_fc, 4)
            r["d_fine_bk"] = round(r["fine"] - bk_fr, 4)
            r["d_coarse_bk"] = round(r["coarse"] - bk_fc, 4)
        rows.append(r)

    if not rows:
        print("没有可算的样本。")
        return 1

    L = ["# 按铺料口径重算的基线（面料 9 组）\n",
         "> **分级已换口径。** `state` 看的是 `paint`（铺料比例），不是 `miss`。",
         "> `miss`（`|raw−base|<10` 的占比）保留为诊断列，不参与任何判定 ——",
         "> 它把「AI 真没画」和「AI 画了但按指令保留包边」算成同一个数，见 `paint-gate-20261204.md`。\n",
         "\n链路：`coverage_fill_neutral`（铺料<5% 才补）+ `coverage_fill_align` + PBR 叠加式 + 漏画重试（铺料口径门控）。\n",
         "\n## 1. 逐组\n",
         "| id | 铺料 | 间距 | 分级 | miss(诊断) | fine raw→final | coarse raw→final | seam_lp | vs 12-03 fine | vs 12-03 coarse |",
         "|---|---:|---:|---|---:|---|---|---:|---|---|"]
    for r in rows:
        L.append("| %s | %s | %s | %s | %s | %s → %s (%s) | %s → %s (%s) | %.3f | %s | %s |" % (
            r["id"],
            "—" if r["paint"] is None else "%.1f%%" % (100 * r["paint"]),
            "—" if r["sep"] is None else "%.1f" % r["sep"],
            r["state"],
            "—" if r["miss"] is None else "%.1f%%" % (100 * r["miss"]),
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
            L.append("- **%s**：n=%d，样本不足（符号检验最小 p=%.3f），只列不判"
                     % (title, len(vals), 2.0 ** -max(len(vals), 1)))
            if vals:
                L.append("  - 逐值：%s" % "、".join("%+.3f" % v for v in vals))
            return
        lo, hi = PS.boot_ci(vals)
        p, _k, n = PS.sign_test(vals)
        up = sum(1 for v in vals if v > 0)
        L.append("- **%s**（%s）：中位 %+.3f，95%%CI [%+.3f, %+.3f]，上升 %d/%d，p=%.4f"
                 % (title, note, float(np.median(vals)), lo, hi, up, n, p))

    L.append("\n## 2. 全量汇总（9 组）\n")
    summarize("后处理净增 fine（final−raw）", [r["d_fine"] for r in rows], "同一次生成内")
    summarize("后处理净增 coarse（final−raw）", [r["d_coarse"] for r in rows], "同一次生成内")
    summarize("相对 12-03 基线 fine", [r["d_fine_bk"] for r in rows], "跨版本")
    summarize("相对 12-03 基线 coarse", [r["d_coarse_bk"] for r in rows], "跨版本")
    L.append("\n> **全量汇总不是效果指标。** 只要还有组落在「保留结构 / 真漏画」，"
             "detail 里就混着平铺补齐的纹理。要看真实效果请看 §3。\n")

    # ---- 按铺料子集分层
    tiers = [("AI 主导（铺料 ≥70%）", PF_FULL),
             ("AI 有铺料（铺料 ≥40%）", PF_PART)]
    L.append("## 3. 分层：只统计 AI 真铺了料的组\n")
    for name, thr in tiers:
        sub = [r for r in rows if r["paint"] is not None and r["paint"] >= thr
               and r["sep"] is not None and r["sep"] >= SEP_MIN]
        L.append("### %s　n=%d\n" % (name, len(sub)))
        if not sub:
            L.append("- 无满足条件的组。\n")
            continue
        for r in sub:
            L.append("- %s：铺料 %.1f%%，fine %+.3f，coarse %+.3f，seam_lp %.3f"
                     % (r["id"], 100 * r["paint"], r["d_fine"], r["d_coarse"], r["seam_lp"]))
        summarize("fine（final−raw）", [r["d_fine"] for r in sub], "同一次生成内")
        summarize("coarse（final−raw）", [r["d_coarse"] for r in sub], "同一次生成内")
        both = sum(1 for r in sub if r["d_fine"] > 0 and r["d_coarse"] > 0)
        trade = sum(1 for r in sub if r["d_fine"] > 0 and r["d_coarse"] < 0)
        L.append("- 双尺度同涨 **%d/%d**；fine↑ 但 coarse↓ **%d/%d**\n" % (both, len(sub), trade, len(sub)))

    L.append("## 4. 判读\n")
    pfs = [r["paint"] for r in rows if r["paint"] is not None]
    seps = [r["sep"] for r in rows if r["sep"] is not None]
    if pfs:
        L.append("- **铺料分布**：中位 %.1f%%，区间 %.1f%%–%.1f%%；无一为 0"
                 % (100 * float(np.median(pfs)), 100 * min(pfs), 100 * max(pfs)))
    if seps:
        L.append("- **色度间距**：<%.0f 的有 %d 组（%s），这些组的铺料数不可用作判据"
                 % (SEP_MIN, sum(1 for s in seps if s < SEP_MIN),
                    "、".join(r["id"] for r in rows
                               if r["sep"] is not None and r["sep"] < SEP_MIN) or "无"))
    n_full = sum(1 for r in rows if r["state"] == "全铺")
    n_keep = sum(1 for r in rows if r["state"] == "保留结构")
    n_miss = sum(1 for r in rows if r["state"] == "**真漏画**")
    L.append("- **分级**：全铺 %d、部分 %d、保留结构 %d、真漏画 %d、同色换料 %d"
             % (n_full,
                sum(1 for r in rows if r["state"] == "部分"),
                n_keep, n_miss,
                sum(1 for r in rows if r["state"] == "同色换料")))
    L.append("\n> 判读规则：同涨才算细节真改善；fine↑ + coarse↓ = 拿结构换颗粒。"
             "「保留结构」与「真漏画」组的 detail 不作为链路效果证据。\n")

    md = os.path.join(HERE, "baseline-paint-%s.md" % a.tag)
    with open(md, "w", encoding="utf-8") as fh:
        fh.write("\n".join(L) + "\n")
    cs = os.path.join(HERE, "baseline_paint_%s.csv" % a.tag)
    with open(cs, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    print("\n".join(L[3:]))
    print("\n→ %s\n→ %s" % (md, cs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
