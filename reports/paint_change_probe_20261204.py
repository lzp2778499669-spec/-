#!/usr/bin/env python3
"""零额度验证「画了但画错色」第二判据（2026-12-04）。

背景：painted_fraction 只比较输出像素离目标色还是离底图色更近，
f03（AI 画了深色网眼）与 f08（AI 一笔未画）都被判成铺料 <5%，
于是补齐在同一类里叠白，f03 成片比不补更差。

本脚本**不比对目标色**，只量 raw 相对 base 在选区内的变化量：
  changed_frac  max(|raw-base|) > 10 的像素占比
  dE00_med      CIEDE2000(raw, base) 中位
  dL_med        |L_raw - L_base| 中位
  hf_change     |(L_raw-blur2)-(L_base-blur2)| 均值（细结构变化）
  lf_change     |blur4(L_raw)-blur4(L_base)| 均值（明暗层次变化）
  hf_ratio      mean|hf_raw| / mean|hf_base|（纹理被改动幅度）

用法：
    python reports/paint_change_probe_20261204.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import quality_metrics as QM  # noqa: E402

OUT = HERE / "paint-change-probe"


def _blur(arr: np.ndarray, radius: float) -> np.ndarray:
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(radius)), dtype=np.float32)


def main() -> int:
    OUT.mkdir(exist_ok=True)
    rows = []
    paint_csv = HERE / "baseline_paint_v2.csv"
    painted = {}
    if paint_csv.is_file():
        with paint_csv.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                painted[(r["sid"], r["mask_file"])] = (float(r["paint"]), r["state"])

    for sid in ("f01", "f02", "f03", "f04", "f05", "f06", "f07", "f08"):
        sd = HERE / "samples" / sid
        meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
        for idx, grp in enumerate(meta.get("groups") or [], start=1):
            mp = sd / f"mask_{idx}.png"
            if not mp.is_file():
                continue
            base_im = Image.open(sd / "base.png").convert("RGB")
            raw_im = Image.open(sd / "raw.png").convert("RGB")
            if raw_im.size != base_im.size:
                raw_im = raw_im.resize(base_im.size, Image.LANCZOS)
            mask = np.asarray(Image.open(mp).convert("L"), dtype=np.uint8)
            core = mask >= 200
            b = np.asarray(base_im, dtype=np.float32)
            r = np.asarray(raw_im, dtype=np.float32)

            lb = QM.rgb_to_lab(b)
            lr = QM.rgb_to_lab(r)
            de = QM.delta_e_2000(lb[core], lr[core])

            changed = float(np.mean(np.max(np.abs(r - b), axis=-1)[core] > 10))
            Lb, Lr = lb[..., 0], lr[..., 0]
            hfb = Lb - _blur(Lb, 2.0)
            hfr = Lr - _blur(Lr, 2.0)
            hf_change = float(np.mean(np.abs(hfr - hfb)[core]))
            lf_change = float(np.mean(np.abs(_blur(Lr, 4.0) - _blur(Lb, 4.0))[core]))
            hf_base = float(np.mean(np.abs(hfb)[core])) + 1e-6

            paint, state = painted.get((sid, mp.name), (float("nan"), ""))
            row = {
                "id": f"{sid}-g{idx}",
                "sid": sid,
                "mask": mp.name,
                "pack": grp.get("pack", ""),
                "paint": round(paint, 4),
                "state": state,
                "changed_frac": round(changed, 4),
                "dE00_med": round(float(np.median(de)), 2),
                "dE00_p90": round(float(np.percentile(de, 90)), 2),
                "dL_med": round(float(np.median(np.abs(Lr - Lb)[core])), 2),
                "hf_change": round(hf_change, 3),
                "lf_change": round(lf_change, 3),
                "hf_ratio": round(hf_change / hf_base, 3),
                "is_wrong_color": int(paint < 0.05 and changed > 0.50 and float(np.percentile(de, 90)) >= 12.0),
            }
            rows.append(row)
            print(
                f"[{row['id']:<7}] paint={paint:6.1%} {state:<10} "
                f"changed={changed:6.1%} dE00med={row['dE00_med']:>6} "
                f"hf={hf_change:5.2f} lf={lf_change:5.2f} hf_ratio={row['hf_ratio']:5.2f}"
            )

    fields = list(rows[0].keys())
    with (OUT / "change.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    md = [
        "# raw 相对 base 的变化量（「没画」vs「画错色」，零额度）",
        "",
        "目标色不参与本判据。各指标均在 mask 内核（>=200）统计。",
        "",
        "| 组 | 铺料(paint_ab) | 原分级 | changed_frac | dE00_med | |ΔL|_med | hf_change | lf_change | hf_ratio |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['id']} | {r['paint']:.1%} | {r['state']} | {r['changed_frac']:.1%} | "
            f"{r['dE00_med']} | {r['dL_med']} | {r['hf_change']} | {r['lf_change']} | {r['hf_ratio']} |"
        )
    md += [
        "",
        "判据建议（初值，只有 f03/f08 一对正负例，需更多样本确认）：",
        "",
        "- 铺料 < 5% 且 `changed_frac < 0.45` 且 `dE00_p90 < 10` → **真没画**（f08：37.0% / 6.12），",
        "  允许平铺补齐；",
        "- 铺料 < 5% 且 `changed_frac > 0.50` 且 `dE00_p90 >= 12` → **画了但画错色**（f03：54.7% / 17.28），",
        "  禁止在 raw 上直接叠平铺补丁；应重发或改用本地预合成（方案 A）；",
        "- 两者之间为灰区，保留人工目检。",
        "",
        "注意： median(RGB) 在本对样本上几乎等于 base（128,127,109 vs 127,129,110；",
        "217,206,193 vs 214,206,190），**必须用逐像素 p90 / 变化面积，不能只比中位色**。",
    ]
    (OUT / "change.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n写出 {OUT / 'change.csv'} 与 {OUT / 'change.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
