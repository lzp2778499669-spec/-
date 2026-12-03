#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sweep_correct.py — 离线扫「成片后明度配平」的权重

背景
----
C1（改锚点）失败后，服务器日志里的 `[色系校准] ... 明度0.46` 指出了一个更直接
的着力点：成片已经出来了，`color_render.correct()` 会把选区内 L* 朝色卡平移，
但明度权重 wl 现在只有 0.18~0.46，偏暗 dL 中位 -10 说明**没配够**。

这一步完全离线：拿已落盘的成片，套不同的 (wc, wl) 重新 correct，再按同一套
指标打分。不花一次生图额度、不受生图随机性影响，结论可复现。

用法
----
    python reports/sweep_correct.py                # 默认网格
    python reports/sweep_correct.py --page color

产出
----
    reports/sweep_correct.csv    每个 (样本 × 配置) 一行
    终端打印各配置的中位数与最优解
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
import color_render as CR          # noqa: E402

# 待扫的配置：(标签, wc, wl, wd, 遍数)。wl="auto" 表示按样本当前 dL 自适应。
CFGS = [
    ("不动（基准）",        0.00, 0.00, 0.00, 1),
    ("现状 wl=0.18",       0.71, 0.18, 0.31, 1),
    ("现状上限 wl=0.46",    0.71, 0.46, 0.31, 1),
    ("wl=0.70",            0.71, 0.70, 0.31, 1),
    ("wl=1.00",            0.71, 1.00, 0.31, 1),
    ("wl=1.00 无细节回注",  0.71, 1.00, 0.00, 1),
    ("wc=1.00 wl=0.70",    1.00, 0.70, 0.31, 1),
    ("wl=1.00 ×2 遍",      0.71, 1.00, 0.31, 2),
    ("wl=1.00 ×3 遍",      0.71, 1.00, 0.31, 3),
    ("wl=1.50（会被钳）",   0.71, 1.50, 0.31, 1),
    ("wc=0.40 wl=1.00",    0.40, 1.00, 0.31, 1),
    ("自适应 wl",          0.71, "auto", 0.31, 1),
]


def load_items():
    man = json.load(open(os.path.join(HERE, "samples.json"), encoding="utf-8"))["samples"]
    out = []
    for s in man:
        if not s.get("target_hex"):
            continue
        p = {k: os.path.join(HERE, s[k]) for k in ("base", "final", "mask")}
        if not all(os.path.exists(v) for v in p.values()):
            continue
        out.append((s, p))
    return out


def score(base, final, mask, hex_t):
    return AB.metrics_color(base, final, mask, hex_t)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--page", default="color")
    ap.add_argument("--max-side", type=int, default=1024,
                    help="把底图/成片缩到长边不超过这个值再算，省内存也更快"
                         "（指标是比例的、与分辨率无关）")
    a = ap.parse_args()

    items_all = load_items()
    print("可用样本 %d 条（带目标色的）" % len(items_all))

    # wc：彩度权重（现状 0.7 左右）；wl：明度权重（现状 0.18~0.46）；wd：细节回注
    # 第 4 项 = 同一配置连续套几遍（模拟「迭代到收敛」，每遍都朝色卡再平移一次）
    grid = [(0.0, 0.0, 0.0, 1), (0.71, 0.18, 0.31, 1), (0.71, 0.46, 0.31, 1),
            (0.71, 0.70, 0.31, 1), (0.71, 1.00, 0.31, 1),
            (0.71, 0.70, 0.00, 1), (1.00, 0.70, 0.31, 1),
            (0.71, 1.00, 0.31, 2), (0.71, 1.00, 0.31, 3),
            (0.71, 1.50, 0.31, 1), (0.40, 1.00, 0.31, 1)]
    rows = []
    for s, p in items_all:
        base = Image.open(p["base"]).convert("RGB")
        final = Image.open(p["final"]).convert("RGB")
        if final.size != base.size:
            final = final.resize(base.size, Image.LANCZOS)
        # 2048² 的图跑 7 套配置太吃内存（rgb2lab 每步都是 float64 全图），
        # 缩到长边 1024 再算：校正与指标都是局部比例运算，结论不变。
        if max(base.size) > a.max_side:
            r = a.max_side / float(max(base.size))
            sz = (max(1, int(round(base.size[0] * r))),
                  max(1, int(round(base.size[1] * r))))
            base = base.resize(sz, Image.LANCZOS)
            final = final.resize(sz, Image.LANCZOS)
        mask = np.asarray(Image.open(p["mask"]).convert("L")
                          .resize(base.size, Image.NEAREST)) > 127
        if not mask.any():
            continue
        card = Image.new("RGB", (48, 48), s["target_hex"])
        m0 = score(base, final, mask, s["target_hex"])
        dL0 = m0["dL"] or 0.0
        # 自适应档：本来就准的样本（|dL|<3）只补一点，别推过头；偏得越多补得越狠。
        # 纯 wl=1.0 的问题正是「已经准的样本被推过零点」（c08 -1.4 → +4.2）。
        wl_auto = 0.30 if abs(dL0) < 3 else (0.65 if abs(dL0) < 6 else 1.00)
        for label, wc, wl_spec, wd, passes in CFGS:
            wl = wl_auto if wl_spec == "auto" else wl_spec
            it = [{"mask": mask, "card": card, "strength_color": wc,
                   "strength_light": wl, "strength_detail": wd}]
            img = final
            for _ in range(passes):
                img, _meta = CR.correct(img, base, it)
            m = score(base, img, mask, s["target_hex"])
            rows.append({"sample_id": s["id"], "cfg": label,
                         "wc": wc, "wl": round(wl, 2), "wd": wd, "passes": passes,
                         "residual": round(m["residual"], 4) if m["residual"] is not None else "",
                         "dE_p90": round(m["dE_p90"], 2) if m["dE_p90"] is not None else "",
                         "dL": round(m["dL"], 2) if m["dL"] is not None else "",
                         "detail": round(m["detail"], 3) if m["detail"] is not None else ""})
        bh = Image.open(os.path.join(HERE, s["base"]))
        print("  %-9s %s 目标 %s" % (s["id"], "%dx%d" % bh.size, s["target_hex"]),
              flush=True)

    if not rows:
        print("没有可用样本")
        return 1

    out = os.path.join(HERE, "sweep_correct.csv")
    with open(out, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n## 各配置的中位数（%d 个样本点）" % len(items_all))
    print("%-20s %9s %9s %9s %8s" % ("配置", "residual", "dE_p90", "dL", "detail"))
    for label, _wc, _wl, _wd, _p in CFGS:
        rs = [r for r in rows if r["cfg"] == label]
        if not rs:
            continue
        def med(k):
            v = [float(r[k]) for r in rs if r[k] != ""]
            return float(np.median(v)) if v else float("nan")
        print("%-20s %9.3f %9.2f %+9.2f %8.3f"
              % (label, med("residual"), med("dE_p90"), med("dL"), med("detail")))

    # 最优配置是否「对每个样本都更好」——只看中位数会被少数极端值带偏
    for base_label, best_label in (("现状 wl=0.18", "wl=1.00"),
                                   ("现状 wl=0.18", "自适应 wl")):
        b0 = {r["sample_id"]: r for r in rows if r["cfg"] == base_label}
        b1 = {r["sample_id"]: r for r in rows if r["cfg"] == best_label}
        print("\n## 逐样本：residual / dL（%s → %s）" % (base_label, best_label))
        print("%-9s %8s %8s %9s %9s" % ("id", "resid现", "resid新", "dL现", "dL新"))
        worse = []
        for sid in b0:
            if sid not in b1:
                continue
            r0, r1 = b0[sid], b1[sid]
            if r1["residual"] == "" or r0["residual"] == "":
                continue
            d = float(r1["residual"]) - float(r0["residual"])
            if d > 0.02:
                worse.append(sid)
            print("%-9s %8s %8s %9s %9s %s"
                  % (sid, r0["residual"], r1["residual"], r0["dL"], r1["dL"],
                     "←变差" if d > 0.02 else ""))
        print("变差样本（residual 上升 >0.02）：%d 个 %s"
              % (len(worse), " ".join(worse)))
    print("\n已写入 %s" % out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
