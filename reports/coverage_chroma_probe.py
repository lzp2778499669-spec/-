#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""P1 探针：漏画判定从「与底图绝对差」改成「与 swatch 的 LAB 色度距离」可行吗？

背景（reports/e2e-relief-20261204.md §4.1）：
  修复 coverage_fill_align 后成片仍有小片白斑，"与 swatch 色度不符"占 13.4%，
  历史好成片 11.8%。原因：漏画判定用 diff=|out-base|，AI 在皮革上画的白高光
  与底图差 >10，被判成「AI 已生成」，于是跳过补齐、白斑留下。

本脚本零额度（纯离线），只回答三件事：
  1) 13.4% / 11.8% 这两个数在什么阈值下复现 → 口径对齐；
  2) 候选规则（色度远 + 比面料亮 + 形态学开运算去小斑点）在「已知好成片」
     final.png 上会误选多少 —— 这是假阳性率，必须接近 0，否则会抹掉真高光；
  3) 在坏成片上能捞回多少 → 规则是否只打白斑、不动缝线/标签。

用法：python reports/coverage_chroma_probe.py
输出：reports/coverage-chroma-probe.md / .csv / reports/review_chroma_rule.png
"""
import csv
import importlib.util
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ab_c1                                # noqa: E402

SID = "f06"
OUT_MD = os.path.join(HERE, "coverage-chroma-probe.md")
OUT_CSV = os.path.join(HERE, "coverage_chroma_probe.csv")
OUT_PNG = os.path.join(HERE, "review_chroma_rule.png")

THRS = [12.0, 16.0, 20.0, 25.0, 30.0]
BRIGHTS = [0.0, 8.0, 12.0, 18.0]
KERNELS = [5, 9, 13, 17]


def load_server():
    spec = importlib.util.spec_from_file_location("srv", os.path.join(ROOT, "server.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv"] = m
    spec.loader.exec_module(m)
    return m


def open_k(mask, k):
    """形态学开运算：抹掉比 k 细的斑点（PIL 的 Min/MaxFilter 是 C 实现）。"""
    if k <= 1:
        return mask
    im = Image.fromarray((mask * 255).astype(np.uint8))
    im = im.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
    return np.asarray(im) > 127


def crop_to(mask):
    """只保留 mask 的 bbox+pad 区域，形态学在 0.7M 像素上做，别整图 4.3M。"""
    ys, xs = np.where(mask)
    if not ys.size:
        return mask, (slice(0, 0), slice(0, 0))
    pad = 32
    y0, y1 = max(0, ys.min() - pad), min(mask.shape[0], ys.max() + 1 + pad)
    x0, x1 = max(0, xs.min() - pad), min(mask.shape[1], xs.max() + 1 + pad)
    sl = (slice(y0, y1), slice(x0, x1))
    return mask[sl], sl


def main():
    srv = load_server()
    base, gs, _tg, _meta = ab_c1.rebuild_groups(SID)
    # 生产链路里 groups 会先过 Handler._groups 归一化（masks 列表 → mask 位图数组），
    # 探针必须走同一条路，否则 _group_mask 拿不到选区、静默跳过。
    gs = srv.Handler._groups({"groups": gs}, base.size)
    sdir = os.path.join(HERE, "samples", SID)

    g = gs[0]
    gm, area, bbox = srv._group_mask(base, g)
    print("选区面积 %d px (%.1f%%) bbox=%s" % (area, 100.0 * area / gm.size, bbox))

    # 面料色度基准：直接解 swatch，取中位 LAB（去掉最暗/最亮各 5%，避开小样上的
    # 阴影与白边，这两个不是面料本身的色度）
    fab = srv.Handler._decode_image(g.get("fabric") or "")
    fl = np.asarray(fab.convert("RGB"), dtype=np.float32).reshape(-1, 3)
    flab = srv.recompose.rgb_to_lab(fl)
    lum = flab[:, 0]
    keep = (lum > np.percentile(lum, 5)) & (lum < np.percentile(lum, 95))
    ref = np.median(flab[keep], axis=0)
    print("swatch 中位 LAB = (%.1f, %.1f, %.1f)" % tuple(ref))

    cases = [("bad_raw", "probe_raw_replace.png", "AI 原片（漏画 54%）"),
             ("bad_final", "final_ab_additive.png", "修复后成片（有白斑）"),
             ("good_final", "final.png", "历史好成片（参照）")]
    rows = []
    maps = {}
    for tag, fn, desc in cases:
        p = os.path.join(sdir, fn)
        if not os.path.exists(p):
            print("缺文件，跳过：", p)
            continue
        im = Image.open(p).convert("RGB")
        if im.size != base.size:
            im = im.resize(base.size, Image.LANCZOS)
        lab = srv.recompose.rgb_to_lab(np.asarray(im, dtype=np.float32))
        dch = np.sqrt((lab[..., 1] - ref[1]) ** 2 + (lab[..., 2] - ref[2]) ** 2)
        dl = lab[..., 0] - ref[0]
        maps[tag] = (im, dch, dl)
        for thr in THRS:
            sel = gm & (dch > thr)
            rows.append(dict(case=tag, desc=desc, thr=thr, bright="", k=0,
                             sel_px=int(sel.sum()),
                             sel_ratio=round(float(sel.sum()) / area, 4)))
        gmc, sl = crop_to(gm)
        dchc = dch[sl]
        dlc = dl[sl]
        for thr in (16.0, 20.0, 25.0):
            for br in BRIGHTS:
                base_sel = gmc & (dchc > thr) & (dlc > br)
                for k in KERNELS:
                    sel = open_k(base_sel, k)
                    rows.append(dict(case=tag, desc=desc, thr=thr, bright=br, k=k,
                                     sel_px=int(sel.sum()),
                                     sel_ratio=round(float(sel.sum()) / area, 4)))

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["case", "desc", "thr", "bright", "k",
                                           "sel_px", "sel_ratio"])
        w.writeheader()
        w.writerows(rows)

    def get(case, thr, bright, k):
        for r in rows:
            if (r["case"] == case and r["thr"] == thr
                    and str(r["bright"]) == str(bright) and r["k"] == k):
                return r
        return None

    # ---- 报告 ----
    L = ["# P1 探针：色度距离判定漏画（零额度离线）", "",
         "日期：2026-12-04　样本：`%s`（棕褐荔枝纹皮革 / midsole）" % SID,
         "选区 %d px，占全图 %.1f%%；swatch 中位 LAB = (%.1f, %.1f, %.1f)"
         % (area, 100.0 * area / gm.size, ref[0], ref[1], ref[2]), "",
         "## 1. 口径对齐：不同色度阈值下「不符」占比", "",
         "| 阈值 dch> | AI 原片 | 修复后成片 | 历史好成片 |", "|---:|---:|---:|---:|"]
    for thr in THRS:
        vals = []
        for tag in ("bad_raw", "bad_final", "good_final"):
            r = get(tag, thr, "", 0)
            vals.append("—" if r is None else "%.1f%%" % (100 * r["sel_ratio"]))
        L.append("| %.0f | %s | %s | %s |" % (thr, vals[0], vals[1], vals[2]))
    L.append("")
    L.append("> 13.4% / 11.8% 两个数在新口径下应对得上某一行，否则说明旧口径不同。")
    L.append("")

    # 候选规则表：以「好成片误选率」为假阳性、以「坏成片选中率」为召回
    L += ["## 2. 候选规则：色度远 + 比面料亮 + 开运算去小斑", "",
          "`sel = gm & (dch>thr) & (L-Lfab>bright)`，再按 k 做形态学开运算。",
          "判据：**好成片上误选必须接近 0**（否则会抹掉真高光/自阴影），",
          "同时坏成片上选中要覆盖白斑。", "",
          "| dch> | 亮度余量 | k | 坏成片选中 | 好成片误选 | 差（可捞回） |",
          "|---:|---:|---:|---:|---:|---:|"]
    best = []
    for thr in (16.0, 20.0, 25.0):
        for br in BRIGHTS:
            for k in KERNELS:
                b = get("bad_final", thr, br, k)
                gd = get("good_final", thr, br, k)
                if not b or not gd:
                    continue
                diff = b["sel_ratio"] - gd["sel_ratio"]
                L.append("| %.0f | %.0f | %d | %.2f%% | %.2f%% | %+.2f%% |"
                         % (thr, br, k, 100 * b["sel_ratio"],
                            100 * gd["sel_ratio"], 100 * diff))
                best.append((thr, br, k, b["sel_ratio"], gd["sel_ratio"], diff))
    L.append("")
    ok = [t for t in best if t[4] <= 0.02 and t[5] > 0.005]
    if ok:
        ok.sort(key=lambda t: -t[5])
        t = ok[0]
        L.append("**推荐档：dch>%.0f, 亮度余量 %.0f, k=%d** —— 好成片误选 %.2f%%（安全），"
                 "坏成片多选出 %.2f 个百分点。"
                 % (t[0], t[1], t[2], 100 * t[4], 100 * t[5]))
    else:
        L.append("**没有一档同时满足「误选 ≤2% 且多选 >0.5%」** —— 见下节结论。")
    L.append("")

    # 目检图
    x0, y0, x1, y1 = bbox
    pad = 24
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(base.size[0], x1 + pad), min(base.size[1], y1 + pad)
    panels = []
    rec = ok[0] if ok else (20.0, 12.0, 13, 0, 0, 0)
    for tag in ("bad_final", "good_final"):
        if tag not in maps:
            continue
        im, dch, dl = maps[tag]
        sel = open_k(gm & (dch > rec[0]) & (dl > rec[1]), rec[2])
        overlay = np.asarray(im, dtype=np.float32).copy()
        overlay[sel] = overlay[sel] * 0.25 + np.array([255, 0, 0]) * 0.75
        panels.append((tag, im.crop((x0, y0, x1, y1)),
                       Image.fromarray(overlay.astype(np.uint8)).crop((x0, y0, x1, y1))))
    if panels:
        wpx = 620
        strips = []
        for tag, raw_c, ov_c in panels:
            h = int(round(raw_c.size[1] * wpx / raw_c.size[0]))
            pair = Image.new("RGB", (wpx * 2 + 8, h), (24, 24, 24))
            pair.paste(raw_c.resize((wpx, h), Image.LANCZOS), (0, 0))
            pair.paste(ov_c.resize((wpx, h), Image.LANCZOS), (wpx + 8, 0))
            strips.append(pair)
        W = max(s.size[0] for s in strips)
        H = sum(s.size[1] for s in strips) + 8 * (len(strips) - 1)
        canvas = Image.new("RGB", (W, H), (24, 24, 24))
        y = 0
        for s in strips:
            canvas.paste(s, (0, y))
            y += s.size[1] + 8
        canvas.save(OUT_PNG)
        L += ["## 3. 目检图", "",
              "`reports/review_chroma_rule.png`：上=修复后成片，下=历史好成片，"
              "左原图、右红色=该规则会补的像素（用推荐档）。", ""]

    L += ["## 4. 产物", "", "- `reports/coverage_chroma_probe.csv`（全档扫描）",
          "- `reports/review_chroma_rule.png`", ""]
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L))
    print("写入", OUT_MD)
    print("写入", OUT_CSV)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
