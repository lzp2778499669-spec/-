#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 c01–c05 并入 M2 主判定表并重判（2026-12-04 续做）

为什么需要这一步（交接报告 §12.1 第 8/10 条）：
  M2 色系主判定用的是 `baseline_regen.csv` / `final_regen.csv`（n=31），
  其中**不含 c01–c05**——因为这两张表里的 c01–c05 行曾经逐字节相同
  （baseline 与 final 是同一张旧成片，delta 恒为 0），计入会稀释效应。

  c01–c05 已用当前链路重生成（`reports/color_c01c05_regen_20261204.py`），
  于是它们变成了真正的「旧链路成片 vs 新链路成片」配对：
    - baseline 取 `baseline.csv` 对应行（旧成片 12-03 的实测值，与 baseline_regen
      对同 id 的取值口径一致：都是旧成片实测）；
    - final 取重算后的 `final.csv` 对应行。

  本脚本把 5 组补进两张 _regen 表，然后**同时**给出 n=22（历史口径，用于验算）
  与 n=27（新增口径）的 M2 判定，避免只看新数字无法与历史对照。

σ 口径与 `reports/regression.md` §1.2 完全一致（`v1_compare.SIGMA` ×2），
这样新旧两张表可以直接并排读。

注意：本脚本只生成报告的 §1–§3（验算 / 重判 / 逐条）。§4 起是人工判读
（口径对照、Lab 定位、结论风险、回滚），重跑脚本会覆盖 md 但保留人工章节在
文件末尾之外——**如需重跑，先备份 md 再把 §4 之后贴回**。
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import v1_compare as V1                      # noqa: E402

BASE_CSV = os.path.join(HERE, "baseline.csv")
FINAL_CSV = os.path.join(HERE, "final.csv")
BASE_REG = os.path.join(HERE, "baseline_regen.csv")
FINAL_REG = os.path.join(HERE, "final_regen.csv")
OUT_MD = os.path.join(HERE, "m2-color-regrade-20261204.md")
OUT_CSV = os.path.join(HERE, "m2_color_regrade_20261204.csv")

NEW_IDS = ["c01", "c02", "c03", "c04", "c05"]
METRICS = [("residual", "residual", "min"),
           ("dE_p90", "dE_p90", "min"),
           ("dL_abs", "dL", "min"),
           ("detail", "detail", None)]

# regression.md §1.2 的历史数字，用于验算 n=22 能否复现
HIST = {"residual": (0.4155, 0.4286, 0.0600),
        "dE_p90": (24.9622, 22.0299, 4.7800),
        "dL_abs": (4.9466, 1.8162, 3.3600),
        "detail": (0.9230, 0.9425, 0.0600)}


def read(path):
    with open(path, encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        return list(rd), list(rd.fieldnames)


def write(path, rows, fields):
    with open(path, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def merge_new_ids():
    """把 c01–c05 补进 baseline_regen.csv / final_regen.csv（幂等）。"""
    b_rows, b_fields = read(BASE_REG)
    f_rows, f_fields = read(FINAL_REG)
    base_src, _ = read(BASE_CSV)
    final_src, _ = read(FINAL_CSV)
    b_src = {r["sample_id"]: r for r in base_src}
    f_src = {r["sample_id"]: r for r in final_src}

    have_b = {r["sample_id"] for r in b_rows}
    have_f = {r["sample_id"] for r in f_rows}
    for sid in NEW_IDS:
        if sid not in have_b:
            b_rows.append({k: b_src[sid].get(k, "") for k in b_fields})
        if sid not in have_f:
            f_rows.append({k: f_src[sid].get(k, "") for k in f_fields})
    write(BASE_REG, b_rows, b_fields)
    write(FINAL_REG, f_rows, f_fields)
    return len(b_rows), len(f_rows)


def val(row, key):
    """取原始有符号值。|dL| 的口径是「先取中位再取绝对值」（同 regression.md），
    不能先对每行取绝对值——那样中位数含义就变了。"""
    v = row.get(key)
    if v in (None, ""):
        return None
    try:
        return float(v)
    except ValueError:
        return None


def stats(b_rows, f_rows, ids, key):
    b = [val(r, key) for r in b_rows if r["sample_id"] in ids]
    f = [val(r, key) for r in f_rows if r["sample_id"] in ids]
    b = [x for x in b if x is not None]
    f = [x for x in f if x is not None]
    if not b or not f or len(b) != len(f):
        return None
    b_med, f_med = float(np.median(b)), float(np.median(f))
    if key == "dL":
        # 先中位、再取绝对值；Δ = |基线| − |本次|，正 = 明度偏差收窄
        delta = abs(b_med) - abs(f_med)
        b_med, f_med = abs(b_med), abs(f_med)
    elif key == "detail":
        # detail 越大越好，Δ 统一成「正 = 改善」（同 regression.md 的 +0.0194 口径）
        delta = f_med - b_med
    else:
        delta = b_med - f_med
    # 配对符号（改善方向：residual/dE_p90/|dL| 越小越好，detail 越大越好）
    return {"n": len(b), "base": b_med, "fin": f_med, "delta": delta,
            "pairs_b": b, "pairs_f": f}


def judge_one(key, s, sigma2):
    """Δ 已统一为「正 = 改善」，所以直接比 2σ 即可。"""
    d = s["delta"]
    if sigma2 is None:
        return "无 σ 口径"
    if abs(d) < sigma2:
        return "噪声内"
    return "改善（超 2σ）" if d > 0 else "退化（超 2σ）"


def main():
    nb, nf = merge_new_ids()
    print("baseline_regen %d 行 / final_regen %d 行" % (nb, nf), flush=True)

    b_rows, _ = read(BASE_REG)
    f_rows, _ = read(FINAL_REG)
    all_color = [r["sample_id"] for r in b_rows if r.get("page") == "color"]
    old_ids = [i for i in all_color if i not in NEW_IDS]
    new_ids = [i for i in all_color if i in NEW_IDS]
    print("color: 历史 %d + 新增 %d = %d" % (len(old_ids), len(new_ids), len(all_color)),
          flush=True)

    sigma2 = {"residual": 2 * V1.SIGMA["residual"],
              "dE_p90": 2 * V1.SIGMA["dE_p90"],
              "dL_abs": 2 * V1.SIGMA["dL"],
              "detail": 2 * V1.SIGMA["detail"]}

    lines = ["# M2 色系重判：c01–c05 重新纳入（2026-12-04）", "",
             "> 用当前链路重生成 c01–c05，使这 5 组从「baseline 与 final 同一张旧成片」",
             "> 变成真正的配对样本，M2 的色系可比样本由 **n=22 → n=27**。",
             "> σ 口径与 `reports/regression.md` §1.2 一致（2σ = residual 0.060 /",
             "> dE_p90 4.780 / |dL| 3.360 / detail 0.060）。", "",
             "## 1. 验算：能否复现历史 n=22 的表", ""]

    rows_csv = ["scope,metric,n,base_med,final_med,delta,2sigma,verdict,hist_match"]
    lines += ["| 指标 | 基线中位 | 本次中位 | Δ | 2σ | 历史值 Δ | 复现 |",
              "|---|---:|---:|---:|---:|---:|---|"]
    ok_all = True
    for key, src, _ in METRICS:
        s = stats(b_rows, f_rows, old_ids, src)
        if s is None:
            lines.append("| %s | - | - | - | - | - | 数据缺失 |" % key)
            ok_all = False
            continue
        hv = HIST[key]
        # 历史表里 detail 的 Δ 是「本次−基线」，其余是「基线−本次」，统一成正=改善
        hv_delta = (hv[1] - hv[0]) if key == "detail" else (hv[0] - hv[1])
        match = (abs(s["base"] - hv[0]) < 0.02 and abs(s["fin"] - hv[1]) < 0.02
                 and abs(s["delta"] - hv_delta) < 0.02)
        ok_all = ok_all and match
        lines.append("| %s | %.4f | %.4f | %+.4f | %.4f | %+.4f | %s |"
                     % (key, s["base"], s["fin"], s["delta"], sigma2[key],
                        hv_delta, "✅" if match else "❌"))
        rows_csv.append("n=%d,%s,%d,%.4f,%.4f,%.4f,%.4f,,%s"
                        % (len(old_ids), key, s["n"], s["base"], s["fin"],
                           s["delta"], sigma2[key], "match" if match else "diff"))
    lines += ["", "复现结论：**%s**（阈值 0.02，含中位数舍入）" % ("全部一致" if ok_all else "有偏差，需先查口径"),
              "", "## 2. 重判：n=27（c01–c05 已重新纳入）", "",
              "| 指标 | 基线中位 | 本次中位 | Δ | 2σ | 判定 |",
              "|---|---:|---:|---:|---:|---|"]
    for key, src, _ in METRICS:
        s = stats(b_rows, f_rows, all_color, src)
        if s is None:
            continue
        v = judge_one(key, s, sigma2[key])
        lines.append("| %s | %.4f | %.4f | %+.4f | %.4f | %s |"
                     % (key, s["base"], s["fin"], s["delta"], sigma2[key], v))
        rows_csv.append("n=%d,%s,%d,%.4f,%.4f,%.4f,%.4f,%s,"
                        % (len(all_color), key, s["n"], s["base"], s["fin"],
                           s["delta"], sigma2[key], v))

    lines += ["", "## 3. 新增 5 组的逐条表现", "",
              "| id | 目标色 | dE_p90 旧→新 | Δ | \\|dL\\| 旧→新 | improve 旧→新 |",
              "|---|---|---|---:|---|---|"]
    for sid in new_ids:
        b = next((r for r in b_rows if r["sample_id"] == sid), {})
        f = next((r for r in f_rows if r["sample_id"] == sid), {})
        bde, fde = val(b, "dE_p90"), val(f, "dE_p90")
        bdl, fdl = val(b, "dL"), val(f, "dL")
        bimp, fimp = val(b, "improve"), val(f, "improve")
        hexc = next((r.get("target_hex", "-") for r in [b] if r.get("target_hex")), "-")
        lines.append("| %s | %s | %s → %s | %s | %s → %s | %s → %s |"
                     % (sid, hexc,
                        "-" if bde is None else "%.2f" % bde,
                        "-" if fde is None else "%.2f" % fde,
                        "-" if (bde is None or fde is None) else "%+.2f" % (fde - bde),
                        "-" if bdl is None else "%.2f" % bdl,
                        "-" if fdl is None else "%.2f" % fdl,
                        "-" if bimp is None else "%.3f" % bimp,
                        "-" if fimp is None else "%.3f" % fimp))

    with open(OUT_MD, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(OUT_CSV, "w", encoding="utf-8") as fh:
        fh.write("\n".join(rows_csv) + "\n")
    print("\n".join(lines))
    print("\n写入 %s / %s" % (OUT_MD, OUT_CSV), flush=True)
    return 0 if ok_all else 2


if __name__ == "__main__":
    raise SystemExit(main())
