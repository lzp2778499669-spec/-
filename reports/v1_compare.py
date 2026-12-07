"""V1 全量回归 2σ 判定（M4 主门槛）。

对应任务卡 V1 步骤 1 与总纲 §0.5：
  - 逐组 baseline/after/delta 对比（14 列契约不动）；
  - 按 page 分组比较**中位数**，样本数 >= 5 才可判定；
  - 变化量 < 2σ 一律记「噪声内不可判定」，不得写成改善/退化；
  - 核心指标退化 >= 2σ 标红（退化方向：residual/dE_p90 越大越差，
    detail/seam_continuity 越小越差；dL 取绝对值越接近 0 越好）。

用法：
    python reports/v1_compare.py --baseline reports/baseline.csv \
        --after reports/final.csv --out reports/regression.md

⚠ 口径提醒（2026-12-04 复核）：本脚本把「n 组中位数变化」直接与「单样本 2σ」
比较，严格度对 n=22 约虚高 3.7 倍。它是**逐组诊断**工具，不再是主判定口径。
主判定请用配对检验：`python reports/paired_stats.py`（bootstrap CI + 符号检验）。
原因与数据见 `reports/verdict-20261204.md`；面料 seam 验收用
`quality_metrics.seam_continuity_lp()`，raw band>=12 仅作诊断。
"""
import argparse
import csv
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

# 总纲 §0.5 实测噪声底
# seam_continuity 的 σ 于 2026-12-04 固定（reports/seam-sigma-fixed-20261204.md）：
# 4 组重复成片（f01 n=4 / f06 n=3 / c06 n=3 / c07 n=3），按自由度加权的
# pooled ddof=1，df=9 → σ=0.0441、2σ=0.0882。
# ⚠ 口径匹配：CSV 的 seam_continuity 列由 ab_bench.metrics_fabric 算，是
#   「外环梯度/内环梯度」的**旧口径**，因此这里配的是旧口径 σ。
#   验收口径是 quality_metrics.seam_continuity_lp（σ=2px 低通 + band=12），
#   其 σ=0.0462 记在 paired_stats.SIGMA_MEAS['seam_b12lp']；两者不可互换。
SIGMA = {
    "residual": 0.030,
    "dE_p90": 2.39,
    "dL": 1.68,
    "detail": 0.03,
    "seam_continuity": 0.0441,
}
# 指标方向：+ 越大越好，- 越小越好，abs 越接近 0 越好
DIRECTION = {
    "residual": "-", "dE_p90": "-", "dL": "abs",
    "detail": "+", "seam_continuity": "+",
}
CORE = ("residual", "dE_p90", "dL", "detail", "seam_continuity")


def load(path):
    with open(path, encoding="utf-8") as fh:
        return {r["sample_id"]: r for r in csv.DictReader(fh)}


def num(r, k):
    v = (r or {}).get(k, "")
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None


def med(vals):
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None


def verdict(key, base_med, after_med):
    """返回 (状态, 说明)。按总纲 §0.5 的 2σ 门槛判定。

    dL 是「有符号的整体明度偏移」，越接近 0 越好，因此必须比较
    |dL| 的变化（after_abs - base_abs），而不能用 abs(after-base)：
    后者会把「从 -5 改善到 -1」误判成退化。
    """
    if base_med is None or after_med is None:
        return "无数据", "-"
    delta = after_med - base_med
    s2 = 2 * SIGMA.get(key, 0.0)
    if s2 == 0:
        return "无σ口径", f"Δ={delta:+.4f}"
    d = DIRECTION.get(key, "-")
    if d == "abs":
        worse = abs(after_med) - abs(base_med)   # |dL| 增大 = 退化
        shown = "|dL| %+.4f" % worse
    elif d == "-":
        worse = delta                             # residual/dE 增大 = 退化
        shown = "Δ=%+.4f" % delta
    else:                                         # detail 增大 = 改善
        worse = -delta
        shown = "Δ=%+.4f" % delta
    if worse > s2:
        return "退化", f"{shown} 超 2σ={s2:.4f}"
    if worse < -s2:
        return "改善", f"{shown} 超 2σ={s2:.4f}（有利方向）"
    return "噪声内", f"{shown}，2σ={s2:.4f}"


def _paired_table(base, after, ids, page):
    """配对口径的表（复用 paired_stats 的判定函数，避免两套逻辑漂移）。

    只覆盖 CSV 里有的 4 个指标；seam 需要成片复算，请跑 reports/paired_stats.py。
    """
    import paired_stats as PS          # 延迟导入：只有 --paired 时才依赖
    metrics = ["residual", "dE_p90", "dLabs", "detail"]
    out = ["| 指标 | 中位 Δ | 95% CI | 同向 | 符号检验 p | 判定 |",
           "|---|---:|---|---:|---:|---|"]
    for m in metrics:
        deltas = []
        for sid in ids:
            b, aa = num(base[sid], "dL" if m == "dLabs" else m), \
                    num(after[sid], "dL" if m == "dLabs" else m)
            if b is None or aa is None:
                continue
            if m == "dLabs":
                b, aa = abs(b), abs(aa)
            deltas.append(aa - b)
        if not deltas:
            out.append("| %s | - | - | - | - | 无数据 |" % PS.LABEL[m])
            continue
        concl, _ = PS.judge(m, deltas)
        med = float(np.median(deltas))
        lo, hi = PS.boot_ci(deltas)
        p, k, n = PS.sign_test(deltas)
        same = (n - k) if PS.BETTER[m] < 0 else k
        mark = "🟢 " if concl == "改善" else ("🔴 " if concl == "退化" else "")
        out.append("| %s | %+.4f | [%+.4f, %+.4f] | %d/%d | %.4f | %s%s |"
                   % (PS.LABEL[m], med, lo, hi, same, n, p, mark, concl))
    out.append("")
    out.append("> 配对口径：组内差分 + bootstrap 95%CI + 精确符号检验；"
               "以 n 组中位数为对象时它才是匹配的门槛（见 reports/verdict-20261204.md）。")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default=os.path.join(HERE, "baseline.csv"))
    ap.add_argument("--after", default=os.path.join(HERE, "final.csv"))
    ap.add_argument("--out", default=os.path.join(HERE, "regression.md"))
    ap.add_argument("--paired", action="store_true",
                    help="用配对差分 + bootstrap CI + 符号检验（推荐口径，默认关闭以保留历史结论）")
    a = ap.parse_args()

    base = load(a.baseline)
    after = load(a.after)
    common = [k for k in after if k in base]
    print("基线 %d 组 / 本次 %d 组 / 可比 %d 组" % (len(base), len(after), len(common)))
    only_after = [k for k in after if k not in base]
    only_base = [k for k in base if k not in after]
    print("仅本次有:", only_after)
    print("仅基线有（未重生成）:", only_base)

    by_page = {}
    for sid in common:
        pg = after[sid].get("page") or "?"
        by_page.setdefault(pg, []).append(sid)

    lines = []
    lines.append("# V1 全量回归判定（2σ）\n")
    lines.append("判定口径：总纲 §0.5，比较**中位数**，样本数 ≥5 才可判定；"
                 "变化量 < 2σ 记「噪声内不可判定」。\n")
    lines.append("- 可比样本 %d 组；仅本次有 %s；仅基线有（未重生成）%s\n" %
                 (len(common), only_after or "无", only_base or "无"))

    for pg, ids in sorted(by_page.items()):
        lines.append("\n## %s 页（n=%d）\n" % (pg, len(ids)))
        if len(ids) < 5:
            lines.append("样本数 <5，**不作统计判定**，仅列单组参考。\n")
        if a.paired:
            lines.append(_paired_table(base, after, ids, pg))
            lines.append("")
            continue
        lines.append("| 指标 | 基线中位 | 本次中位 | Δ | 2σ | 判定 |")
        lines.append("|---|---:|---:|---:|---:|---|")
        for k in CORE:
            bm = med([num(base[i], k) for i in ids])
            am = med([num(after[i], k) for i in ids])
            delta = (am - bm) if (bm is not None and am is not None) else None
            st, note = verdict(k, bm, am)
            s2 = 2 * SIGMA.get(k, 0)
            mark = " 🔴" if st == "退化" else (" 🟢" if st == "改善" else "")
            lines.append("| %s | %s | %s | %s | %.4f | %s %s%s |" % (
                k, "%.4f" % bm if bm is not None else "-",
                "%.4f" % am if am is not None else "-",
                "%+.4f" % delta if delta is not None else "-",
                s2, st, note, mark))
        lines.append("")

    # 逐组明细（14 列）
    lines.append("\n## 逐组明细（delta = after − baseline）\n")
    lines.append("| id | page | " + " | ".join(CORE) + " |")
    lines.append("|---|---|" + "|".join(["---:"] * len(CORE)) + "|")
    for sid in common:
        cells = []
        for k in CORE:
            b, aa = num(base[sid], k), num(after[sid], k)
            cells.append("%+.3f" % (aa - b) if (b is not None and aa is not None) else "-")
        lines.append("| %s | %s | %s |" % (
            sid, after[sid].get("page", "?"), " | ".join(cells)))

    out = a.out
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("已写入", out)
    # 控制台摘要
    if a.paired:
        import paired_stats as PS
        for pg in sorted(by_page):
            ids = by_page[pg]
            print("\n%s 页 n=%d（配对口径）" % (pg, len(ids)))
            for m in ("residual", "dE_p90", "dLabs", "detail"):
                deltas = []
                for sid in ids:
                    b, aa = num(base[sid], "dL" if m == "dLabs" else m), \
                            num(after[sid], "dL" if m == "dLabs" else m)
                    if b is None or aa is None:
                        continue
                    if m == "dLabs":
                        b, aa = abs(b), abs(aa)
                    deltas.append(aa - b)
                if not deltas:
                    continue
                st, note = PS.judge(m, deltas)
                print("  %-10s %s %s" % (m, st, note))
        return 0
    for pg in sorted(by_page):
        print("\n%s 页 n=%d" % (pg, len(by_page[pg])))
        for k in CORE:
            bm = med([num(base[i], k) for i in by_page[pg]])
            am = med([num(after[i], k) for i in by_page[pg]])
            st, note = verdict(k, bm, am)
            print("  %-16s %s %s" % (k, st, note))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
