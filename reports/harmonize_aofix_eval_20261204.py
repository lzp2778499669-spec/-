#!/usr/bin/env python3
"""AO 修复后融合结果复评（零额度，2026-12-04）。

读取 reports/harmonize_ab_aofix_run/ 的产物，按 paint_lab20（含 L 的铺料口径）、
dE_p90、双尺度 fine/coarse、seam_lp 复评，并与现网 old_final 对照。

用法：python reports/harmonize_aofix_eval_20261204.py
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import quality_metrics as QM  # noqa: E402
from paint_judge_lab_20261204 import _resolve_swatch, judge  # noqa: E402

RUN = HERE / "harmonize_ab_aofix_run"
OUT = HERE / "harmonize-aofix-eval"


def main() -> int:
    OUT.mkdir(exist_ok=True)
    rows = []
    for sid in ("f01", "f03", "f06", "f08"):
        sd = HERE / "samples" / sid
        meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
        pack = (meta.get("groups") or [{}])[0].get("pack")
        sw = _resolve_swatch(sd, pack)
        if sw is None:
            print(f"[{sid}] 无 swatch，跳过")
            continue
        target = np.median(np.asarray(Image.open(sw).convert("RGB"), dtype=np.float32).reshape(-1, 3), axis=0)
        base_path = sd / "base.png"
        mask_path = sd / "mask_1.png"
        if not mask_path.is_file():
            mask_path = sd / "mask.png"
        mask_arr = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        mask_bool = mask_arr > 127
        base = Image.open(base_path).convert("RGB")

        versions = [
            ("old_final", sd / "final.png"),
            ("precomp", RUN / f"{sid}_precomp.png"),
            ("harm_raw", RUN / f"{sid}_harm_raw.png"),
            ("v2_lcap0", RUN / f"{sid}_harm_v2.png"),
            ("v2_lcap8", RUN / "_post_lcap8" / f"{sid}_harm_v2.png"),
        ]
        for label, p in versions:
            if not p.is_file():
                continue
            m = judge(p, base_path, mask_arr, target)
            im = Image.open(p).convert("RGB")
            f, c = QM.detail_scales(im, base, mask_bool, 4)
            s = QM.seam_continuity_lp(im, mask_bool)
            row = {
                "tag": sid, "version": label, "pack": pack or "",
                "paint_ab": m["paint_ab"], "paint_lab20": m["paint_lab20"],
                "dE_p90": m["dE_p90"], "dE_med": m["dE_med"],
                "L_med": m["L_med"], "pink": m["pink"], "dark_gray": m["dark_gray"],
                "fine": round(f, 4), "coarse": round(c, 4),
                "seam_lp": None if s is None else round(s, 4),
            }
            rows.append(row)
            print(
                f"[{sid:<4}] {label:<10} lab20={m['paint_lab20']:6.1%} dE90={m['dE_p90']:>6} "
                f"L={m['L_med']:>5} pink={m['pink']:5.1%} f/c={f:.3f}/{c:.3f}"
            )

    if not rows:
        print("无可评产物")
        return 1

    fields = list(rows[0].keys())
    with (OUT / "eval.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    md = [
        "# AO 修复后融合结果复评（零额度）",
        "",
        "`paint_lab20` = 既离开原色又 dE00<20（含 L 的主判据）；`pink` = 色度到位但偏亮；",
        "`dark_gray` = 亮度到位但色度跑偏。fine/coarse 用 detail_scales(4)。",
        "",
        "| 样本 | 版本 | paint_ab | paint_lab20 | dE_p90 | L_med | pink | dark_gray | fine | coarse | seam_lp |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        md.append(
            f"| {r['tag']} | {r['version']} | {r['paint_ab']:.1%} | {r['paint_lab20']:.1%} | "
            f"{r['dE_p90']} | {r['L_med']} | {r['pink']:.1%} | {r['dark_gray']:.1%} | "
            f"{r['fine']} | {r['coarse']} | {r['seam_lp']} |"
        )
    (OUT / "eval.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"\n写出 {OUT / 'eval.csv'} 与 {OUT / 'eval.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
