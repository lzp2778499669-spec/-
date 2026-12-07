#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""漏画补齐的亮度级别校正：离线 A/B（零额度）。

问题（本脚本 §1 复现）：`render_replace(strength=1.0)` 用底图明暗给面料上色。
f06 的底材是白中底（选区内 L 中位 89），面料是棕褐皮革（L 41）。AI 又漏画 54%，
于是成片主要靠「平铺补齐」决定 —— 补丁整片继承白中底的亮度，面积补上了、颜色没补上。
颜色对齐（Coverage_fill_align）本该纠正，但它判定「ok 区与底图几乎无差异」后主动
跳过，两个机制同时失效。

修法：跳过对齐时，把补丁明度中位拉到面料小样自己的明度，只保留底图的相对起伏
（gain 压缩）。开关 `coverage_fill_level`（auto/off）+ `coverage_fill_level_gain`。

用法：python reports/coverage_level_probe.py
输出：reports/coverage-level-probe.md / .csv / reports/review_coverage_level.png
"""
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

import ab_c1                                # noqa: E402

SID = "f06"
RAW = "probe_raw_replace.png"               # 12-04 的 AI 原片（漏画 54%）
OUT_MD = os.path.join(HERE, "coverage-level-probe.md")
OUT_CSV = os.path.join(HERE, "coverage_level_probe.csv")
OUT_PNG = os.path.join(HERE, "review_coverage_level.png")

CFG = [("off", {"coverage_fill_level": "off"}),
       ("auto_g08", {"coverage_fill_level": "auto", "coverage_fill_level_gain": 0.8}),
       ("auto_g10", {"coverage_fill_level": "auto", "coverage_fill_level_gain": 1.0}),
       ("auto_g06", {"coverage_fill_level": "auto", "coverage_fill_level_gain": 0.6})]


def load_server():
    spec = importlib.util.spec_from_file_location("srv", os.path.join(ROOT, "server.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv"] = m
    spec.loader.exec_module(m)
    return m


def main():
    srv = load_server()
    base, gs, _tg, _meta = ab_c1.rebuild_groups(SID)
    gs = srv.Handler._groups({"groups": gs}, base.size)
    gm, area, bbox = srv._group_mask(base, gs[0])
    sdir = os.path.join(HERE, "samples", SID)
    raw = Image.open(os.path.join(sdir, RAW)).convert("RGB")
    if raw.size != base.size:
        raw = raw.resize(base.size, Image.LANCZOS)

    fab = srv.Handler._decode_image(gs[0].get("fabric") or "")
    lab_fab = srv.recompose.rgb_to_lab(
        np.asarray(fab.convert("RGB"), dtype=np.float32).reshape(-1, 3))
    fl = lab_fab[:, 0]
    mid = (fl > np.percentile(fl, 5)) & (fl < np.percentile(fl, 95))
    l_fab = float(np.median(fl[mid]))
    ref = np.median(lab_fab[mid], axis=0)

    b = np.asarray(base.convert("RGB"), dtype=np.float32)
    l_base = srv.recompose.rgb_to_lab(b)[..., 0]
    print("底材明度 L: 选区中位 %.1f | 面料 L: %.1f | 差 %.1f"
          % (np.median(l_base[gm]), l_fab, np.median(l_base[gm]) - l_fab))

    rows = []
    vers = {}
    for tag, extra in [("raw", None)] + CFG:
        if extra is None:
            im = raw
        else:
            req = {"coverage_fill": True}
            req.update(extra)
            im, meta = srv._fill_uncovered(raw, base, gs, req, None)
            print("[%s] fill meta: %s" % (tag, (meta.get("groups") or [{}])[0]))
        lab = srv.recompose.rgb_to_lab(np.asarray(im.convert("RGB"), dtype=np.float32))
        dch = np.sqrt((lab[..., 1] - ref[1]) ** 2 + (lab[..., 2] - ref[2]) ** 2)
        rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        row = dict(
            config=tag,
            rgb_mean="%d,%d,%d" % tuple(rgb[gm].mean(axis=0).round().astype(int)),
            L_med=round(float(np.median(lab[..., 0][gm])), 1),
            chroma_med=round(float(np.median(np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)[gm])), 1),
            white_20=round(float((dch[gm] > 20).mean()), 4),
            white_16=round(float((dch[gm] > 16).mean()), 4),
            bright_70=round(float((lab[..., 0][gm] > 70).mean()), 4),
        )
        rows.append(row)
        vers[tag] = im
        print("   %s" % row)

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 目检条
    x0, y0, x1, y1 = bbox
    pad = 16
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(base.size[0], x1 + pad), min(base.size[1], y1 + pad)
    order = ["raw", "off", "auto_g08", "auto_g10"]
    panels = []
    for tag in order:
        c = vers[tag].crop((x0, y0, x1, y1))
        wpx = 640
        panels.append(c.resize((wpx, int(round(c.size[1] * wpx / c.size[0]))), Image.LANCZOS))
    canvas = Image.new("RGB", (panels[0].size[0], sum(p.size[1] for p in panels)
                               + 6 * (len(panels) - 1)), (24, 24, 24))
    y = 0
    for p in panels:
        canvas.paste(p, (0, y))
        y += p.size[1] + 6
    canvas.save(OUT_PNG)

    L = ["# 漏画补齐：亮度级别校正 A/B（零额度离线）", "",
         "日期：2026-12-04　样本：`%s`（白中底贴棕褐荔枝纹皮革）" % SID,
         "输入：`%s`（12-04 AI 原片，漏画 54%%）" % RAW, "",
         "选区内底材明度中位 **%.1f**，面料小样明度 **%.1f**，差 **%.1f L**。"
         % (np.median(l_base[gm]), l_fab, np.median(l_base[gm]) - l_fab), "",
         "| 配置 | 选区 RGB 均值 | L 中位 | 彩度中位 | 白斑(dch>20) | 白斑(dch>16) | 亮像素(L>70) |",
         "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append("| %s | %s | %.1f | %.1f | %.1f%% | %.1f%% | %.1f%% |"
                 % (r["config"], r["rgb_mean"], r["L_med"], r["chroma_med"],
                    100 * r["white_20"], 100 * r["white_16"], 100 * r["bright_70"]))
    L += ["", "参照：历史好成片 138,100,78（白斑 dch>20 为 10.1%，L>70 为皮革高光）", "",
          "目检：`reports/review_coverage_level.png`（raw → off → auto gain0.8 → auto gain1.0）", ""]
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L))
    print("写入", OUT_MD, OUT_CSV, OUT_PNG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
