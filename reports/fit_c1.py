#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fit_c1.py — 重新拟合 C1 的偏差模型

C1 v1 假设「成片偏差只由目标明度决定」：dL = a + b×L目标。
A/B 结果（7 条）显示这个假设解释力不足，偏差更像由「底图与目标的明度差」驱动。

本脚本在**全部**色系样本点上比较三个模型，用留一交叉验证（LOOCV）判优劣：

    M1  dL = a + b×L_t                  （v1 用的）
    M2  dL = a + b×(L_base - L_t)       （光照泄漏模型）
    M3  dL = a + b×(L_base - L_t) + c×L_t

判据：LOOCV 的 MAE（预测偏差的绝对值误差）。偏差预测准了，C1 的
超调量才准；预测不准就等于瞎推锚点。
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

import ab_bench as AB              # noqa: E402

SAMP = os.path.join(HERE, "samples")


def load_points():
    """返回 [(sid, L_base, L_t, dL, A_only)]，只取色系页且有目标色的点。"""
    man = {s["id"]: s for s in json.load(
        open(os.path.join(HERE, "samples.json"), encoding="utf-8"))["samples"]}
    rows = list(csv.DictReader(open(os.path.join(HERE, "baseline_v1.csv"),
                                    encoding="utf-8")))
    pts = []
    for r in rows:
        sid = r["sample_id"]
        if r["page"] != "color" or r["dL"] in ("", None):
            continue
        s = man.get(sid)
        if not s or not s.get("target_hex"):
            continue
        key = sid.split("-g")[0]
        idx = int(sid.split("-g")[1]) - 1 if "-g" in sid else 0
        d = os.path.join(SAMP, key)
        mp = os.path.join(d, "mask_%d.png" % (idx + 1))
        if not os.path.exists(mp):
            mp = os.path.join(d, "mask.png")
        base = np.asarray(Image.open(os.path.join(d, "base.png")).convert("RGB"),
                          np.float32)
        m = np.asarray(Image.open(mp).convert("L"), np.uint8) > 127
        if m.shape != base.shape[:2]:
            m = np.asarray(Image.open(mp).convert("L")
                           .resize((base.shape[1], base.shape[0]), Image.NEAREST)) > 127
        lb = AB.srgb_to_lab(base)
        L_base = float(np.median(lb[..., 0][m]))
        L_t = float(AB.hex_to_lab(s["target_hex"])[0])
        # 底图覆盖率过低（选区几乎没落在鞋上）的点不参与拟合，噪声太大
        area = float(m.mean())
        pts.append({"sid": sid, "L_base": L_base, "L_t": L_t,
                    "dL": float(r["dL"]), "area": area,
                    "improve": float(r["improve"] or 0)})
    return pts


def design(pts, which):
    if which == "M1":
        return np.array([[1.0, p["L_t"]] for p in pts])
    if which == "M2":
        return np.array([[1.0, p["L_base"] - p["L_t"]] for p in pts])
    return np.array([[1.0, p["L_base"] - p["L_t"], p["L_t"]] for p in pts])


def loocv(pts, which):
    """留一交叉验证的 MAE 与全量 R²。"""
    y = np.array([p["dL"] for p in pts])
    X = design(pts, which)
    n = len(pts)
    err = []
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        w, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
        err.append(abs(float(X[i] @ w) - y[i]))
    w, *_ = np.linalg.lstsq(X, y, rcond=None)
    pred = X @ w
    ss = 1 - ((y - pred) ** 2).sum() / max(1e-9, ((y - y.mean()) ** 2).sum())
    return float(np.mean(err)), float(ss), w


def main():
    pts = load_points()
    # 低信息点：几乎没染上（improve 很低）或选区面积极小，它们的 dL 不代表模型的
    # 亮度行为，只是「没画」，混进拟合会污染系数
    good = [p for p in pts if p["improve"] >= 0.15 and p["area"] >= 0.01]
    print("色系点 %d，其中可用于拟合 %d（剔除 improve<0.15 或选区<1%% 的低信息点 %d）"
          % (len(pts), len(good), len(pts) - len(good)))
    print()
    print("%-4s %-34s %8s %8s" % ("模型", "形式", "LOOCV-MAE", "R²"))
    best = None
    for which, form in (("M1", "dL = a + b·L目标"),
                        ("M2", "dL = a + b·(L底图 - L目标)"),
                        ("M3", "dL = a + b·(L底图-L目标) + c·L目标")):
        mae, r2, w = loocv(good, which)
        print("%-4s %-34s %8.2f %8.2f" % (which, form, mae, r2))
        if best is None or mae < best[0]:
            best = (mae, which, w, r2)

    print()
    mae, which, w, r2 = best
    print("最优：%s（LOOCV-MAE %.2f，R² %.2f）" % (which, mae, r2))
    print("系数：%s" % " ".join("%+.4f" % v for v in w))
    print()
    print("逐点对照（dL 实际 vs 各模型预测）：")
    preds = {k: design(good, k) @ loocv(good, k)[2] for k in ("M1", "M2", "M3")}
    print("%-9s %7s %7s %7s %8s %8s %8s" %
          ("id", "L底图", "L目标", "dL实际", "M1", "M2", "M3"))
    for i, p in enumerate(good):
        print("%-9s %7.1f %7.1f %+8.2f %+8.2f %+8.2f %+8.2f"
              % (p["sid"], p["L_base"], p["L_t"], p["dL"],
                 preds["M1"][i], preds["M2"][i], preds["M3"][i]))

    with open(os.path.join(HERE, "fit_c1.json"), "w", encoding="utf-8") as fh:
        json.dump({"best": which, "coef": [float(v) for v in w],
                   "loocv_mae": mae, "r2": r2, "n": len(good)},
                  fh, ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    sys.exit(main())
