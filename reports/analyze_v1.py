#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""analyze_v1.py — 把 24 组样本按覆盖面切成可解释的切片，并给 C1 定标

输出的每个数字都对应一个决策：
  · 按底图 / 页 / 组数 / 目标明度分桶  → 问题到底出在哪一类，不是笼统的"平均"
  · dL ~ 目标明度 的回归              → C1 要过度校正多少
  · residual 与选区面积的关系          → 小面积部件是不是压根没执行
  · raw 与 final 的差异               → 上游出了什么、本地又改了什么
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
from ab_bench import hex_to_lab  # noqa: E402


def load():
    man = json.load(open(os.path.join(HERE, "samples.json"), encoding="utf-8"))
    by_id = {s["id"]: s for s in man["samples"]}
    rows = []
    for r in csv.DictReader(open(os.path.join(HERE, "baseline_v1.csv"), encoding="utf-8")):
        s = by_id.get(r["sample_id"])
        if not s:
            continue
        e = dict(r)
        for k in ("residual", "improve", "dE_p90", "de_base_p90", "dL", "detail",
                  "seam_continuity"):
            e[k] = float(r[k]) if r.get(k) not in (None, "") else None
        e["prompt_chars"] = int(r["prompt_chars"]) if r.get("prompt_chars") else 0
        e["n_images"] = int(r["n_images"]) if r.get("n_images") else 0
        # 低信息样本：底图本来就离目标色很近（ΔE p90 < 25），任何算法都没有
        # 改善空间。样本里保留它们，但统计与定标时必须排除，否则会稀释结论。
        e["low_info"] = (e.get("de_base_p90") is not None and e["de_base_p90"] < 25)
        e["no_dye"] = (e.get("improve") is not None and e["improve"] < 0.10)
        e["base_key"] = s.get("base_key") or ("A" if s["id"].startswith("c0") else "?")
        e["part"] = s.get("part") or ""
        e["n_groups"] = sum(1 for x in man["samples"]
                            if x["base"] == s["base"] and x["final"] == s["final"])
        if s.get("target_hex"):
            e["L_t"] = float(hex_to_lab(s["target_hex"])[0])
        # 选区面积占比
        try:
            m = np.asarray(Image.open(os.path.join(HERE, s["mask"])).convert("L")) > 127
            e["area_pct"] = round(100.0 * m.sum() / m.size, 2)
        except Exception:
            e["area_pct"] = None
        rows.append(e)
    return rows


def med(vs):
    vs = [v for v in vs if v is not None]
    return round(float(np.median(vs)), 3) if vs else None


def bucket(rows, key, fn):
    out = {}
    for r in rows:
        k = fn(r)
        out.setdefault(k, []).append(r)
    return out


def show(title, groups, keys=("residual", "improve", "dE_p90", "dL", "detail",
                              "seam_continuity")):
    print("\n## " + title)
    hdr = "%-22s %4s " % ("分组", "n") + " ".join("%9s" % k for k in keys)
    print(hdr)
    for name in sorted(groups, key=lambda x: str(x)):
        rs = groups[name]
        print("%-22s %4d " % (name, len(rs))
              + " ".join("%9s" % ("-" if med([r[k] for r in rs]) is None
                                  else "%.3f" % med([r[k] for r in rs])) for k in keys))


def main():
    rows = load()
    fab = [r for r in rows if r["page"] == "fabric"]
    all_color = [r for r in rows if r["page"] == "color"]
    low = [r for r in all_color if r["low_info"]]
    color = [r for r in all_color if not r["low_info"]]
    print("样本点 %d（色系 %d / 面料 %d），来自 %d 条样本"
          % (len(rows), len(all_color), len(fab),
             len({r["sample_id"].split("-g")[0] for r in rows})))
    if low:
        print("剔除低信息样本 %d 个（底图本来就离目标色 ΔE p90 < 25，没有改善空间）：%s"
              % (len(low), " ".join(r["sample_id"] for r in low)))
        print("  其中 %s 的 ΔE 已经 <10，目标是「别动」，不该进染色统计"
              % " ".join(r["sample_id"] for r in low if (r["de_base_p90"] or 99) < 10))

    show("按板块", {"color": color, "fabric": fab})
    show("按底图 × 板块", bucket(rows, None,
                              lambda r: "%s/%s" % (r["base_key"], r["page"])))
    show("按组数（色系）", bucket(color, None,
                             lambda r: "%d 组" % r["n_groups"]))
    show("按目标明度（色系）", bucket(color, None,
                               lambda r: "深 L<25" if r["L_t"] < 25
                               else ("浅 L>70" if r["L_t"] > 70 else "中 25~70")))
    show("按选区面积（色系）", bucket(color, None,
                              lambda r: "<2%" if (r["area_pct"] or 0) < 2
                              else ("2~15%" if (r["area_pct"] or 0) < 15 else ">=15%")))
    show("按部件（色系）", bucket(color, None, lambda r: r["part"] or "-"))

    # ---- 白染：选区变了，但错的像素没少 ----
    nd = [r for r in color if r["no_dye"]]
    print("\n## 白染（improve < 0.10 = 染了等于没染）%d/%d" % (len(nd), len(color)))
    for r in sorted(nd, key=lambda r: r["improve"]):
        print("  %-8s %-8s 面积%5.2f%% improve=%+.3f resid=%.3f dL=%+.1f"
              % (r["sample_id"], r["part"], r["area_pct"] or 0, r["improve"],
                 r["residual"], r["dL"] or 0))

    # ---- C1 定标：dL 与目标明度的关系（只用有区分力的样本）----
    print("\n## C1 定标：dL = 成片L* - 目标L*（正=成片偏亮）")
    pts = [(r["L_t"], r["dL"]) for r in color
           if r["dL"] is not None and not r["no_dye"]]
    pts.sort()
    for lt, dl in pts:
        print("  L目标=%5.1f  dL=%+6.2f  %s" % (lt, dl,
              "偏亮" if dl > 2 else ("偏暗" if dl < -2 else "准")))
    if len(pts) >= 5:
        x = np.array([p[0] for p in pts])
        y = np.array([p[1] for p in pts])
        b, a = np.polyfit(x, y, 1)
        pred = a + b * x
        ss = 1 - ((y - pred) ** 2).sum() / max(1e-9, ((y - y.mean()) ** 2).sum())
        print("\n  拟合 dL = %.2f %+.3f × L目标   (R²=%.2f, n=%d)" % (a, b, ss, len(pts)))
        print("  解读：成片明度 ≈ %.2f × 目标明度 %+.1f → 朝中间调回归 %.0f%%"
              % (1 + b, a, -b * 100))
        print("  C1 过度校正量 = -dL_pred：L目标=5 → %+.1f，L目标=55 → %+.1f，L目标=95 → %+.1f"
              % (-(a + b * 5), -(a + b * 55), -(a + b * 95)))
        for lo, hi, nm in ((0, 25, "深"), (25, 70, "中"), (70, 101, "浅")):
            v = [p[1] for p in pts if lo <= p[0] < hi]
            if v:
                print("  分段：%s色 L∈[%d,%d)  dL 中位 %+.2f（n=%d）"
                      % (nm, lo, hi, float(np.median(v)), len(v)))

    # ---- 外底/小面积是否根本没执行 ----
    print("\n## residual 高的样本（>0.6）——是真没染，还是染错色")
    for r in sorted(rows, key=lambda r: -(r["residual"] or 0))[:8]:
        print("  %-8s %-6s %-10s resid=%.3f 面积=%s%% dE90=%s dL=%s"
              % (r["sample_id"], r["page"], r["part"], r["residual"],
                 r["area_pct"], r["dE_p90"], r["dL"]))

    # ---- 提示词长度 ----
    print("\n## 提示词长度（C0 的依据）")
    for page in ("color", "fabric"):
        vs = [r["prompt_chars"] for r in rows if r["page"] == page and r["prompt_chars"]]
        ns = [r["n_images"] for r in rows if r["page"] == page and r["n_images"]]
        if vs:
            print("  %-6s 字符 %d~%d（中位 %d）｜图片 %d~%d"
                  % (page, min(vs), max(vs), int(np.median(vs)), min(ns), max(ns)))

    out = {
        "n_points": len(rows), "n_samples": len({r["sample_id"].split("-g")[0] for r in rows}),
        "n_low_info": len(low), "n_no_dye": len(nd),
        "color": {k: med([r[k] for r in color])
                  for k in ("residual", "improve", "dE_p90", "dL", "detail")},
        "fabric": {k: med([r[k] for r in fab])
                   for k in ("residual", "detail", "seam_continuity")},
        "low_info_ids": [r["sample_id"] for r in low],
        "no_dye_ids": [r["sample_id"] for r in nd],
    }
    if len(pts) >= 5:
        out["c1_fit"] = {"a": round(a, 3), "b": round(b, 4), "r2": round(ss, 3)}
    json.dump(out, open(os.path.join(HERE, "summary_v1.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已写入 reports/summary_v1.json")


if __name__ == "__main__":
    main()
