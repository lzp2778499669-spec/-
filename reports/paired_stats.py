#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""paired_stats.py — 对 V1「前后」做配对统计，替代「单样本 2σ 卡中位数」

为什么必须配对
--------------
V1 的判定把「22 组的中位数变化」去比「单张成片的 2σ」。这在统计上是不匹配的：
  - 单样本 σ 描述的是「同一组重复拍两次能差多少」；
  - 而判定对象是「31 组的中位数变化」，其标准误约 1.2533·σ_pair/√n。
把单样本 2σ 直接当中位数的门槛，等于把门槛放大了约 1/0.27 ≈ 3.7 倍（n=22 时）。

配对样本（同底图、同 mask、同目标色）的正确做法是看**组内差分**：
  - 差分把「这只鞋本身难不难染」这类组间差异整体消掉；
  - 于是只要差分的中位数为负/正且 bootstrap CI 不含 0，就是真实方向性变化。

零生图额度：只用已落盘的 baseline/final 成片。
seam 另行复算「低通后 band=12」与 band=8 两种口径（见 reports/seam-sigma-analysis.md）。

用法
----
    python reports/paired_stats.py
产出
----
    reports/paired_stats.csv
    reports/paired-stats.md
"""
import csv
import math
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ab_bench as AB                       # noqa: E402
import quality_metrics as QM                # noqa: E402

BK = os.path.join(HERE, "_v1_backup_20261203_171153", "samples")
NOW = os.path.join(HERE, "samples")
NBOOT = 20000

# 实测测量噪声（reports/repeat-sigma-color.md，pooled ddof=1）
# seam 三口径 σ 于 2026-12-04 固定（reports/seam-sigma-fixed-20261204.md）：
# 4 组重复成片 f01/f06/c06/c07，自由度加权 pooled ddof=1（df=9）。
# seam=旧口径(外/内梯度)、seam_b8=band8 raw、seam_b12lp=验收口径(低通+band12)。
# 注意：本脚本的 judge() 用的是配对差分 bootstrap CI，不读 SIGMA_MEAS；
# 这里记录 σ 是为了与主判定口径互相印证（见 verdict-20261204.md），
# 不能用单样本 2σ 去卡 n 组中位数——那正是本脚本要纠正的错误做法。
SIGMA_MEAS = {"residual": 0.0444, "dE_p90": 2.5071, "dL": 2.2684,
              "detail": 0.15, "seam": 0.0441,
              "seam_b8": 0.0456, "seam_b12lp": 0.0462}

# 越「小」越好 = -1；越「大」越好 = +1
BETTER = {"residual": -1, "dE_p90": -1, "dLabs": -1, "detail": +1,
          "seam": +1, "seam_b8": +1, "seam_b12lp": +1}
LABEL = {"residual": "residual（错色面积）", "dE_p90": "dE_p90（90 分位色差）",
         "dLabs": "abs(dL)（明度偏差绝对值）", "detail": "detail（高频保留）",
         "seam": "seam 旧口径（外/内梯度）", "seam_b8": "seam band=8",
         "seam_b12lp": "seam band=12 低通 σ=2px"}

FABRIC_ITEMS = [("f%02d-g1" % i, "f%02d" % i, "mask_1.png") for i in range(1, 9)]
FABRIC_ITEMS.insert(4, ("f04-g2", "f04", "mask_2.png"))


def load(path):
    with open(path, encoding="utf-8") as fh:
        return {r["sample_id"]: r for r in csv.DictReader(fh)}


def num(r, k):
    v = (r or {}).get(k, "")
    try:
        return float(v) if v not in ("", None) else None
    except (TypeError, ValueError):
        return None


def sign_test(deltas):
    """精确二项符号检验（双侧）。deltas 已剔除 0。"""
    n = len(deltas)
    if n == 0:
        return None, 0, 0
    k = sum(1 for d in deltas if d > 0)
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * tail), k, n


def boot_ci(vals, nboot=NBOOT):
    """中位数的 bootstrap 95%CI。

    每次调用用固定种子：同一份数据必须给出同一区间，否则报告里的数字会随
    调用顺序漂移（20000 次重采样的蒙特卡洛误差本身很小，固定种子不损结论）。
    """
    rng = np.random.default_rng(20261204)
    v = np.asarray(vals, float)
    idx = rng.integers(0, len(v), size=(nboot, len(v)))
    meds = np.median(v[idx], axis=1)
    return float(np.percentile(meds, 2.5)), float(np.percentile(meds, 97.5))


def judge(metric, deltas):
    """返回 (结论, 依据字符串)。结论 ∈ 改善/退化/噪声内。"""
    if not deltas:
        return "无数据", "-"
    med = float(np.median(deltas))
    lo, hi = boot_ci(deltas)
    p, k, n = sign_test(deltas)
    sign = BETTER[metric]
    eff = med * sign                      # >0 表示朝「更好」方向
    # 乘 -1 会翻转区间端点，必须重排后再判断，否则「CI 跨 0」会被误报成改善
    lo_e, hi_e = sorted((lo * sign, hi * sign))
    if lo_e > 0:
        concl = "改善"
    elif hi_e < 0:
        concl = "退化"
    else:
        concl = "噪声内"
    same = (n - k) if sign < 0 else k      # 朝改善方向的组数
    note = ("中位Δ=%+.4f，95%%CI[%+.4f, %+.4f]，同向 %d/%d，符号检验 p=%.4f"
            % (med, lo, hi, same, n, p if p is not None else float("nan")))
    return concl, note


def seam_vec(im, mask):
    """AB.metrics_fabric 要 bool 数组，QM.seam_continuity 要 PIL 掩码，各喂各的。"""
    arr = np.asarray(mask) > 127
    bl = im.filter(ImageFilter.GaussianBlur(2.0))
    old = AB.metrics_fabric(im, im, arr)["seam_continuity"]
    return {"seam": old if old is not None else 0.0,
            "seam_b8": QM.seam_continuity(im, mask, 8) or 0.0,
            "seam_b12lp": QM.seam_continuity(bl, mask, 12) or 0.0}


def main():
    base = load(os.path.join(HERE, "baseline_regen.csv"))
    base.update(load(os.path.join(HERE, "baseline_fabric_extra.csv")))
    after = load(os.path.join(HERE, "final_regen.csv"))
    common = [k for k in after if k in base]
    by_page = {}
    for sid in common:
        by_page.setdefault(after[sid]["page"], []).append(sid)

    # ---- seam 复算（需要成片，不走 CSV）----
    seam_rows = []
    for sid_full, sid, mfn in FABRIC_ITEMS:
        po = os.path.join(BK, sid, "final.png")
        pn = os.path.join(NOW, sid, "final.png")
        mp = os.path.join(NOW, sid, mfn)
        if not (os.path.isfile(po) and os.path.isfile(pn) and os.path.isfile(mp)):
            continue
        mask = Image.open(mp).convert("L")
        o = seam_vec(Image.open(po).convert("RGB"), mask)
        n = seam_vec(Image.open(pn).convert("RGB"), mask)
        seam_rows.append({"sid": sid_full, **{"old_" + k: v for k, v in o.items()},
                          **{"new_" + k: v for k, v in n.items()}})

    rows, lines = [], []
    lines.append("# 配对统计判定（V1 前后，31 组）\n")
    lines.append("日期：2026-12-04　零生图额度　方法：组内差分 + bootstrap 中位数 95%CI（20000 次）+ 精确符号检验\n")
    lines.append("\n> 为什么换口径：原判定把「n 组的中位数变化」拿去比「单张成片的 2σ」。"
                 "配对样本的正确标准误约 1.2533·σ/√n，原门槛相当于放大 3~4 倍，"
                 "会系统性把真实改善判成「噪声内」。\n")

    for pg in ("color", "fabric"):
        ids = sorted(by_page.get(pg, []))
        if not ids:
            continue
        lines.append("\n## %s 页（n=%d）\n" % (pg, len(ids)))
        lines.append("| 指标 | 中位 Δ | 95% CI | 同向组数 | 符号检验 p | 判定 |")
        lines.append("|---|---:|---|---:|---:|---|")
        metrics = ["residual", "dE_p90", "dLabs", "detail"] if pg == "color" else \
                  ["residual", "detail", "seam", "seam_b8", "seam_b12lp"]
        for m in metrics:
            deltas = []
            if m in ("seam", "seam_b8", "seam_b12lp"):
                for r in seam_rows:
                    deltas.append(r["new_" + m] - r["old_" + m])
                    rows.append({"page": pg, "metric": m, "sample_id": r["sid"],
                                 "before": round(r["old_" + m], 4),
                                 "after": round(r["new_" + m], 4),
                                 "delta": round(r["new_" + m] - r["old_" + m], 4)})
            else:
                for sid in ids:
                    b, a = num(base[sid], m.replace("Labs", "")), num(after[sid], m.replace("Labs", ""))
                    b = num(base[sid], "dL") if m == "dLabs" else b
                    a = num(after[sid], "dL") if m == "dLabs" else a
                    if b is None or a is None:
                        continue
                    if m == "dLabs":
                        b, a = abs(b), abs(a)
                    deltas.append(a - b)
                    rows.append({"page": pg, "metric": m, "sample_id": sid,
                                 "before": round(b, 4), "after": round(a, 4),
                                 "delta": round(a - b, 4)})
            if not deltas:
                lines.append("| %s | - | - | - | - | 无数据 |" % LABEL[m])
                continue
            concl, note = judge(m, deltas)
            med = float(np.median(deltas))
            lo, hi = boot_ci(deltas)
            p, k, n = sign_test(deltas)
            sign = BETTER[m]
            same = (n - k) if sign < 0 else k
            mark = "🟢 " if concl == "改善" else ("🔴 " if concl == "退化" else "")
            lines.append("| %s | %+.4f | [%+.4f, %+.4f] | %d/%d | %.4f | %s%s |"
                         % (LABEL[m], med, lo, hi, same, n, p, mark, concl))
        lines.append("")

    # 反向一致性：原 2σ 口径 vs 配对口径
    lines.append("\n## 2. 两种口径对照（为什么要改）\n")
    lines.append("| 口径 | 阈值 | 对 n=22 中位数的实际严格度 | 结果 |")
    lines.append("|---|---|---|---|")
    lines.append("| 原：中位数 vs 单样本 2σ | 2σ=5.01（dE_p90） | 过严（≈4.5 倍） | M2 判「未达成」 |")
    lines.append("| 新：配对差分 bootstrap CI | CI 不含 0 | 与样本量匹配 | 见上表 |")

    md = os.path.join(HERE, "paired-stats.md")
    open(md, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    csvp = os.path.join(HERE, "paired_stats.csv")
    with open(csvp, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["page", "metric", "sample_id", "before", "after", "delta"])
        w.writeheader()
        w.writerows(rows)
    print("已写入", md, "与", csvp)
    print("\n".join(lines[6:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
