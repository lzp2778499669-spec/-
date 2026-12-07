#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""彩度第二判据（coverage_fill_neutral）离线验证：零额度。

判据：diff=|out-base| 认不出「AI 把白底压平后又重画一遍白」；改用彩度（发泡/橡胶
C≈3，面料 C≈25~30），并用 ok 区自检「AI 到底上没上色」来避免抹掉真高光。

两张图一起测，缺一不可：
  raw.png             AI 正常出片（彩度高，白像素是真高光）→ 必须**不动**
  probe_raw_replace   AI 完全没画（彩度 2.7，白像素是残留）→ 必须**补上**

用法：python reports/coverage_neutral_probe.py
输出：reports/coverage-neutral-probe.md / .csv / reports/review_coverage_neutral.png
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
OUT_MD = os.path.join(HERE, "coverage-neutral-probe.md")
OUT_CSV = os.path.join(HERE, "coverage_neutral_probe.csv")
OUT_PNG = os.path.join(HERE, "review_coverage_neutral.png")
IMGS = [("raw", "raw.png", "AI 正常出片（应不动）"),
        ("blank", "probe_raw_replace.png", "AI 完全没画（应补齐）")]
CFG = [("off", {"coverage_fill_neutral": "off"}),
       ("auto", {"coverage_fill_neutral": "auto"})]


def load_server():
    spec = importlib.util.spec_from_file_location("srv", os.path.join(ROOT, "server.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv"] = m
    spec.loader.exec_module(m)
    return m


def main():
    srv = load_server()
    base, gs, _tg, _meta = ab_c1.rebuild_groups(SID)
    req_gs = srv.Handler._groups({"groups": gs}, base.size)
    gm, area, bbox = srv._group_mask(base, req_gs[0])
    sdir = os.path.join(HERE, "samples", SID)

    fab = srv.Handler._decode_image(req_gs[0].get("fabric") or "")
    lab_fab = srv.recompose.rgb_to_lab(
        np.asarray(fab.convert("RGB"), dtype=np.float32).reshape(-1, 3))
    fl = lab_fab[:, 0]
    mid = (fl > np.percentile(fl, 5)) & (fl < np.percentile(fl, 95))
    ref = np.median(lab_fab[mid], axis=0)

    rows = []
    vers = {}
    for itag, fn, desc in IMGS:
        raw = Image.open(os.path.join(sdir, fn)).convert("RGB")
        if raw.size != base.size:
            raw = raw.resize(base.size, Image.LANCZOS)
        for ctag, extra in CFG:
            req = {"coverage_fill": True}
            req.update(extra)
            im, meta = srv._fill_uncovered(raw, base, req_gs, req, None)
            lab = srv.recompose.rgb_to_lab(np.asarray(im.convert("RGB"), dtype=np.float32))
            C = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
            L = lab[..., 0]
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
            g0 = (meta.get("groups") or [{}])[0]
            rows.append(dict(
                img=itag, desc=desc, config=ctag,
                filled_ratio=g0.get("ratio"),
                rgb_mean="%d,%d,%d" % tuple(rgb[gm].mean(axis=0).round().astype(int)),
                chroma_med=round(float(np.median(C[gm])), 1),
                white8=round(float((C[gm] < 8).mean()), 4),
                white8_br=round(float(((C[gm] < 8) & (L[gm] > 60)).mean()), 4),
            ))
            vers[(itag, ctag)] = im
            print("[%s/%s] %s" % (itag, ctag, rows[-1]))

    with open(OUT_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    x0, y0, x1, y1 = bbox
    pad = 16
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(base.size[0], x1 + pad), min(base.size[1], y1 + pad)
    panels = []
    for itag in ("blank", "raw"):
        for ctag in ("off", "auto"):
            c = vers[(itag, ctag)].crop((x0, y0, x1, y1))
            wpx = 620
            panels.append(c.resize((wpx, int(round(c.size[1] * wpx / c.size[0]))), Image.LANCZOS))
    canvas = Image.new("RGB", (panels[0].size[0], sum(p.size[1] for p in panels)
                               + 6 * (len(panels) - 1)), (24, 24, 24))
    y = 0
    for p in panels:
        canvas.paste(p, (0, y))
        y += p.size[1] + 6
    canvas.save(OUT_PNG)

    L = ["# 彩度第二判据：离线验证（零额度）", "",
         "日期：2026-12-04　样本：`%s`　面料 LAB=(%.1f,%.1f,%.1f)" % (SID, *ref), "",
         "| 输入 | 说明 | 配置 | 补齐占比 | 选区 RGB | 彩度中位 | C<8 | C<8 且 L>60 |",
         "|---|---|---|---:|---|---:|---:|---:|"]
    for r in rows:
        L.append("| %s | %s | %s | %s | %s | %.1f | %.1f%% | %.1f%% |"
                 % (r["img"], r["desc"], r["config"],
                    "—" if r["filled_ratio"] is None else "%.0f%%" % (100 * r["filled_ratio"]),
                    r["rgb_mean"], r["chroma_med"],
                    100 * r["white8"], 100 * r["white8_br"]))
    L += ["", "判据：`blank` 行 C<8 应大幅下降且补齐占比升高；`raw` 行两档必须**完全一致**",
          "（说明 AI 正常出片时判据不触发）。", "",
          "目检：`reports/review_coverage_neutral.png`（blank off → blank auto → raw off → raw auto）", ""]
    open(OUT_MD, "w", encoding="utf-8").write("\n".join(L))
    print("写入", OUT_MD, OUT_CSV, OUT_PNG)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
