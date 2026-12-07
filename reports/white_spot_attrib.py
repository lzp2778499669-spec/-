#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""白斑归因：逐个 pass 量「与面料色度不符」的占比，定位是谁把白色加回来的。

已有事实（reports/e2e-relief-20261204.md）：
  修复 coverage_fill_align 后，成片选区内「色度不符」13.4%，历史好成片 11.8%。
  补齐阶段本身是好的（141,101,73）。

本脚本不烧额度：拿 12-04 的 AI 原片喂 补齐 → PBR → 材质物理，逐段测量，
看白斑是在哪一段长出来的。PBR 同时跑 replace / additive 两档。

用法：python reports/white_spot_attrib.py
输出：reports/white-spot-attrib.md / .csv / reports/review_white_spot.png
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
import quality_metrics as QM                # noqa: E402

SID = "f06"
RAW = "probe_raw_replace.png"
OUT_MD = os.path.join(HERE, "white-spot-attrib.md")
OUT_CSV = os.path.join(HERE, "white_spot_attrib.csv")
OUT_PNG = os.path.join(HERE, "review_white_spot.png")
REQ = {"coverage_fill": True, "pbr_local": False, "texture_lock": True}


def load_server():
    spec = importlib.util.spec_from_file_location("srv", os.path.join(ROOT, "server.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv"] = m
    spec.loader.exec_module(m)
    return m


def stats(srv, im, gm, ref, l_ref, base=None):
    lab = srv.recompose.rgb_to_lab(np.asarray(im.convert("RGB"), dtype=np.float32))
    dch = np.sqrt((lab[..., 1] - ref[1]) ** 2 + (lab[..., 2] - ref[2]) ** 2)
    rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
    L = lab[..., 0]
    out = dict(
        rgb_mean="%d,%d,%d" % tuple(rgb[gm].mean(axis=0).round().astype(int)),
        L_med=round(float(np.median(L[gm])), 1),
        L_p95=round(float(np.percentile(L[gm], 95)), 1),
        white20=round(float((dch[gm] > 20).mean()), 4),
        white16=round(float((dch[gm] > 16).mean()), 4),
        bright70=round(float((L[gm] > 70).mean()), 4),
        bright_fab=round(float((L[gm] > l_ref + 25).mean()), 4),
    )
    if base is not None:
        f, c = QM.detail_scales(im, base, gm, 4)
        lp = QM.seam_continuity_lp(im, gm)
        out.update(fine=round(f, 3), coarse=round(c, 3),
                   seam_lp=None if lp is None else round(lp, 3))
    return out


def main():
    srv = load_server()
    base, gs, _tg, _meta = ab_c1.rebuild_groups(SID)
    req_gs = srv.Handler._groups({"groups": gs}, base.size)
    gm, area, bbox = srv._group_mask(base, req_gs[0])
    sdir = os.path.join(HERE, "samples", SID)
    raw = Image.open(os.path.join(sdir, RAW)).convert("RGB")
    if raw.size != base.size:
        raw = raw.resize(base.size, Image.LANCZOS)

    fab = srv.Handler._decode_image(req_gs[0].get("fabric") or "")
    lab_fab = srv.recompose.rgb_to_lab(
        np.asarray(fab.convert("RGB"), dtype=np.float32).reshape(-1, 3))
    fl = lab_fab[:, 0]
    mid = (fl > np.percentile(fl, 5)) & (fl < np.percentile(fl, 95))
    l_ref = float(np.median(fl[mid]))
    ref = np.median(lab_fab[mid], axis=0)

    steps = [("raw", raw)]
    im = raw
    im, m1 = srv._fill_uncovered(im, base, req_gs, dict(REQ))
    steps.append(("fill", im))
    print("fill:", (m1.get("groups") or [{}])[0])

    for tag, extra in (("replace", {}), ("additive", {"fabric_relief_additive": True})):
        r2 = dict(REQ)
        r2.update(extra)
        try:
            pbr_im, m2 = srv._pbr_texture_pass(im, base, req_gs, r2)
            g2 = (m2.get("groups") or [{}])[0]
            print("pbr/%s: enabled=%s mode=%s gain=%s" % (tag, m2.get("enabled"),
                                                          g2.get("albedo_mode"), g2.get("auto_gain")))
        except Exception as e:                               # noqa: BLE001
            print("pbr/%s 失败: %s: %s" % (tag, type(e).__name__, e))
            continue
        steps.append(("pbr_" + tag, pbr_im))
        try:
            ph_im, m3 = srv._material_physics_pass(pbr_im, base, req_gs, r2, None)
            print("physics/%s: enabled=%s %s" % (tag, m3.get("enabled"),
                                                 [g.get("class_cn") for g in m3.get("groups") or []]))
            steps.append(("phys_" + tag, ph_im))
        except Exception as e:                               # noqa: BLE001
            print("physics/%s 失败: %s: %s" % (tag, type(e).__name__, e))

    rows = []
    for tag, im in steps:
        r = stats(srv, im, gm, ref, l_ref, base)
        r["step"] = tag
        rows.append(r)
        print("  %-14s %s" % (tag, r))

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # 目检条
    x0, y0, x1, y1 = bbox
    pad = 16
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(base.size[0], x1 + pad), min(base.size[1], y1 + pad)
    keep = [t for t in ("raw", "fill", "pbr_replace", "phys_replace",
                        "pbr_additive", "phys_additive") if t in dict(steps)]
    panels = []
    for tag in keep:
        c = dict(steps)[tag].crop((x0, y0, x1, y1))
        wpx = 620
        panels.append(c.resize((wpx, int(round(c.size[1] * wpx / c.size[0]))), Image.LANCZOS))
    canvas = Image.new("RGB", (panels[0].size[0], sum(p.size[1] for p in panels)
                               + 6 * (len(panels) - 1)), (24, 24, 24))
    y = 0
    for p in panels:
        canvas.paste(p, (0, y))
        y += p.size[1] + 6
    canvas.save(OUT_PNG)

    L = ["# 白斑归因：哪一段把白色加回来了（零额度）", "",
         "日期：2026-12-04　样本：`%s`　输入：`%s`（AI 漏画 54%%）" % (SID, RAW),
         "面料 L=%.1f，中位 LAB=(%.1f,%.1f,%.1f)" % (l_ref, *ref), "",
         "| 步骤 | 选区 RGB | L 中位 | L p95 | 色度不符>20 | >16 | fine | coarse | seam_lp |",
         "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append("| %s | %s | %.1f | %.1f | %.1f%% | %.1f%% | %s | %s | %s |"
                 % (r["step"], r["rgb_mean"], r["L_med"], r["L_p95"],
                    100 * r["white20"], 100 * r["white16"],
                    r.get("fine", "—"), r.get("coarse", "—"), r.get("seam_lp", "—")))
    L += ["", "参照：历史好成片 138,100,78（色度不符>20 为 10.1%）", "",
          "目检：`reports/review_white_spot.png`（raw → fill → pbr → physics，replace 与 additive 各一条）", ""]
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L))
    print("写入", OUT_MD, OUT_CSV, OUT_PNG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
