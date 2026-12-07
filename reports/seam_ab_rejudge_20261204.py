#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seam A/B 重判（2026-12-04，零额度）

为什么要重判
------------
`reports/seam_ab.csv` 是 5 个 W2 配置 × 4 个面料样本的单张成片对照。
当时的结论停在「seam 降幅最大」的描述上，没有门槛可比 —— 因为 seam 长期无 σ。
2026-12-04 已固定 σ（seam-sigma-fixed-20261204.md），现在可以问一个具体问题：

    相对 default，关掉某个开关后 seam 的变化是否超噪声？
    代价（detail 掉了多少）是否可接受？

判读口径
--------
- **主口径 seam_b12lp（低通+band12，验收口径），σ=0.0462、2σ=0.0925**；
  raw b12 与 b8 只作诊断（见 quality_metrics.seam_continuity_lp 文档）。
- **配对差分**：以 default 为基准，逐样本算 Δ，再看 4 个 Δ 的中位与符号。
  单张成片无法做 bootstrap 稳健 CI（n=4），因此同时给出：
    · 中位 Δ 与 2σ 的比较（单样本口径，仅作量级参考，不能当显著性）；
    · 符号一致性（4 个样本里几个朝同方向）—— n=4 时全同向才 p=0.125，
      达不到 0.05，所以「4/4 同向」也只能算**方向性证据**，不是统计显著。
- **detail 代价**：关开关通常是为了换 seam，但要盯 detail 别掉。detail 的
  2σ 门槛用 SIGMA 的 0.06（v1_compare 口径）作参考。

产出：reports/seam-ab-rejudge-20261204.md / .csv
"""
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

SRC = os.path.join(HERE, "seam_ab.csv")
SIGMA_JSON = os.path.join(HERE, "seam_sigma_pooled_20261204.json")
OUT_MD = os.path.join(HERE, "seam-ab-rejudge-20261204.md")
OUT_CSV = os.path.join(HERE, "seam_ab_rejudge_20261204.csv")


def _sigma_from_json(key):
    """从固定的 σ 数据文件读精确值，避免硬编码漂移。"""
    with open(SIGMA_JSON, encoding="utf-8") as fh:
        return float(json.load(fh)[key]["pooled_sigma"])


# 2026-12-04 固定值（seam-sigma-fixed-20261204.md），此处读精确 pooled σ
SIGMA_LP12 = _sigma_from_json("lp12")
SIGMA_B8 = _sigma_from_json("b8")
SIGMA_OLD = _sigma_from_json("old")
SIGMA_DETAIL = 0.06

METRICS = [
    ("old_seam", "旧口径（外/内梯度）", SIGMA_OLD, +1),
    ("new_seam_b8", "band=8 raw", SIGMA_B8, +1),
    ("new_seam_b12_blur", "低通+band12（验收）", SIGMA_LP12, +1),
]
CONFIG_LABEL = {
    "bake_off": "关 fabric_bake_relief",
    "ring_off": "关 fabric_tight_ring + smooth_boundary",
    "texture_off": "关 fabric_texture_relief",
    "pbr_off": "关 fabric_pbr_auto_relief",
}


def load():
    with open(SRC, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k in ("old_seam", "new_seam_b8", "new_seam_b12_blur", "detail"):
            r[k] = float(r[k])
    return rows


def sign_p(n_pos, n):
    """精确双侧符号检验 p（二项 n,0.5）。n 小时全同向也 >0.05。"""
    import math
    if n == 0:
        return 1.0
    k = max(n_pos, n - n_pos)
    tail = sum(math.comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def main():
    rows = load()
    by_sid = {}
    for r in rows:
        by_sid.setdefault(r["sample_id"], {})[r["config"]] = r
    sids = sorted(by_sid)
    cfgs = [c for c in CONFIG_LABEL if all(c in by_sid[s] for s in sids)]

    print("样本 %s / 配置对照 %s" % (sids, cfgs))

    detail_rows = []
    lines = []
    lines.append("# seam A/B 重判（2026-12-04，零额度）\n")
    lines.append("> 数据 `reports/seam_ab.csv`（4 样本 × 5 配置，各 1 张成片）。"
                 "σ 来自 `reports/seam-sigma-fixed-20261204.md`。\n")
    lines.append("\n**口径**：主判定用验收口径 `seam_b12lp`（σ=0.0462，2σ=0.0925）；"
                 "旧口径与 band8 只作诊断。基准 = `default`（全开）。"
                 "n=4 的符号检验最小 p=0.125，**4/4 同向也只能算方向性证据**。\n")

    summary = []
    for mkey, mlabel, sig, better in METRICS:
        s2 = 2 * sig
        lines.append("\n## %s（σ=%.4f，2σ=%.4f）\n" % (mlabel, sig, s2))
        lines.append("| 配置 | 逐样本 Δ(vs default) | 中位 Δ | 超 2σ? | 同向 | 符号p |")
        lines.append("|---|---|---:|---|---:|---:|")
        for cfg in cfgs:
            deltas = []
            for s in sids:
                d = by_sid[s][cfg][mkey] - by_sid[s]["default"][mkey]
                deltas.append(d)
            med = float(np.median(deltas))
            n_pos = sum(1 for d in deltas if d > 0)
            p = sign_p(n_pos, len(deltas))
            over = "是" if abs(med) > s2 else "否"
            cells = " / ".join("%+.3f" % d for d in deltas)
            lines.append("| %s | %s | %+.4f | %s | %d/%d | %.3f |"
                         % (CONFIG_LABEL.get(cfg, cfg), cells, med, over,
                            max(n_pos, len(deltas) - n_pos), len(deltas), p))
            if mkey == "new_seam_b12_blur":
                summary.append((cfg, med, max(n_pos, len(deltas) - n_pos), len(deltas), p))
                detail_rows.append({"metric": "seam_b12lp", "config": cfg,
                                    "median_delta": round(med, 4),
                                    "over_2sigma": over,
                                    "sign_same": max(n_pos, len(deltas) - n_pos),
                                    "n": len(deltas), "sign_p": round(p, 4)})

    # detail 代价
    lines.append("\n## detail 代价（关开关后高频保留变化，Δ vs default）\n")
    lines.append("| 配置 | 逐样本 Δ detail | 中位 Δ | 掉超 2σ(=%.2f)? |" % (2 * SIGMA_DETAIL))
    lines.append("|---|---|---:|---|")
    detail_cost = {}
    for cfg in cfgs:
        ds = [by_sid[s][cfg]["detail"] - by_sid[s]["default"]["detail"] for s in sids]
        med = float(np.median(ds))
        detail_cost[cfg] = med
        lines.append("| %s | %s | %+.3f | %s |"
                     % (CONFIG_LABEL.get(cfg, cfg),
                        " / ".join("%+.3f" % d for d in ds), med,
                        "是" if med < -2 * SIGMA_DETAIL else "否"))
        detail_rows.append({"metric": "detail", "config": cfg,
                            "median_delta": round(med, 4),
                            "over_2sigma": "是" if med < -2 * SIGMA_DETAIL else "否",
                            "sign_same": "", "n": len(ds), "sign_p": ""})

    # 跨口径一致性：同配置在不同口径下的中位 Δ 方向是否矛盾
    lines.append("\n## 跨口径一致性（同一配置三种口径的中位 Δ）\n")
    lines.append("| 配置 | 旧口径 | band8 | 低通+band12(验收) | 方向矛盾? |")
    lines.append("|---|---:|---:|---:|---|")
    med_by_metric = {}
    for mkey, mlabel, sig, better in METRICS:
        for cfg in cfgs:
            ds = [by_sid[s][cfg][mkey] - by_sid[s]["default"][mkey] for s in sids]
            med_by_metric.setdefault(cfg, {})[mkey] = float(np.median(ds))
    conflict = []
    for cfg in cfgs:
        m = med_by_metric[cfg]
        vals = [m["old_seam"], m["new_seam_b8"], m["new_seam_b12_blur"]]
        # 至少 0.05 的正负分裂才算「方向矛盾」，避免 0 附近的噪声被误报
        pos = any(v > 0.05 for v in vals)
        neg = any(v < -0.05 for v in vals)
        bad = pos and neg
        if bad:
            conflict.append(cfg)
        lines.append("| %s | %+.4f | %+.4f | %+.4f | %s |"
                     % (CONFIG_LABEL.get(cfg, cfg), m["old_seam"], m["new_seam_b8"],
                        m["new_seam_b12_blur"], "**是**" if bad else "否"))

    # 结论
    lines.append("\n## 结论\n")
    best = sorted(summary, key=lambda x: -x[1])
    lines.append("按验收口径 seam_b12lp 的中位 Δ 排序（正 = 比 default 更连续）：\n")
    lines.append("| 排名 | 配置 | 中位 Δ seam | 同向 | 符号p | detail 中位 Δ |")
    lines.append("|---:|---|---:|---:|---:|---:|")
    for i, (cfg, med, same, n, p) in enumerate(best, 1):
        lines.append("| %d | %s | %+.4f | %d/%d | %.3f | %+.3f |"
                     % (i, CONFIG_LABEL.get(cfg, cfg), med, same, n, p,
                        detail_cost.get(cfg, float("nan"))))
    lines.append("")
    lines.append("判读要点：")
    lines.append("1. **按验收口径，没有任何配置的中位 Δ 超 2σ=%.4f**，"
                 "n=4 符号检验 p 全部 ≥0.125。现有数据**不能证明关掉任一 W2 开关"
                 "能改善 seam**。" % (2 * SIGMA_LP12))
    lines.append("2. **口径矛盾是本轮最重要的发现**：%s。"
                 % ("、".join(CONFIG_LABEL.get(c, c) for c in conflict) if conflict
                    else "无"))
    if "ring_off" in conflict:
        r = med_by_metric["ring_off"]
        lines.append("   其中 ring_off 旧口径 %+.4f（4/4 同向）判「更平滑」，"
                     "而 band8 %+.4f、验收口径 %+.4f 都判「更差」——**同一份成片、"
                     "同一批样本，方向完全相反**。这正是 quality_metrics 文档说的"
                     "「旧口径量到的是纹理变多、不是边界断层」：旧口径是外/内梯度比，"
                     "外环梯度一涨就显得更平滑，被 W2 高频污染。"
                     % (r["old_seam"], r["new_seam_b8"], r["new_seam_b12_blur"]))
    lines.append("3. **pbr_off 是另一个口径敏感样本**：旧口径 %+.4f、band8 %+.4f 都"
                 "超 2σ 改善（band8 4/4 同向），但验收口径只有 %+.4f（噪声内），"
                 "且 detail 中位 **%+.3f（超 2σ 代价）**。说明关 pbr 换来的"
                 "「seam 改善」几乎全在高频纹理层，低通后消失，同时把 detail 掉光——"
                 "**不值得**。"
                 % (med_by_metric["pbr_off"]["old_seam"],
                    med_by_metric["pbr_off"]["new_seam_b8"],
                    med_by_metric["pbr_off"]["new_seam_b12_blur"],
                    detail_cost["pbr_off"]))
    lines.append("4. 因此本轮**维持所有 W2 开关默认值不变**：验收口径下无显著改善，"
                 "唯一 detail 代价超 2σ 的 pbr_off 反而不可取。")
    lines.append("5. 方法学限制：本轮 A/B 每格只有 **1 张**成片，单张噪声与配置效应"
                 "混在一起；真实回答「哪个开关影响 seam」需要**每配置 ≥3 张重复**"
                 "并做配对 bootstrap。当前结论只能当方向性排查，不能作为调参依据。")

    open(OUT_MD, "w", encoding="utf-8").write("\n".join(lines) + "\n")
    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["metric", "config", "median_delta",
                                           "over_2sigma", "sign_same", "n", "sign_p"])
        w.writeheader()
        w.writerows(detail_rows)
    print("已写入", OUT_MD, "与", OUT_CSV)
    print("\n".join(lines[-18:]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
