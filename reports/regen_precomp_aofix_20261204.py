#!/usr/bin/env python3
"""
用修好的 AO 归一化重新生成 4 组预合成图（零额度）。

目的：确认 precomp 的 L 回到 albedo 水平后，
  ① 各组 dE_med / hit20 改善多少；
  ② 后处理里 l_cap 的"参照亮度"是否本身就是错的 —— 若是，
     那 l_cap 一直在把 AI 修回的正确亮度再压回去。

用法：python reports/regen_precomp_aofix_20261204.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "reports" else SCRIPT_DIR
for p in (str(PROJECT_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from paint_judge_lab_20261204 import _load_lab, judge, rgb_to_lab  # noqa: E402
from verify_harmonize_ab import build_precomp, load_sample_spec  # noqa: E402

OUT = SCRIPT_DIR / "harmonize_ab_aofix"


def main() -> int:
    ids = sys.argv[1:] or ["f01", "f03", "f06", "f08"]
    OUT.mkdir(exist_ok=True)
    rows = []
    for tag in ids:
        sid = f"{tag}-g1"
        spec = load_sample_spec(sid, SCRIPT_DIR / "samples.json")
        base = Image.open(spec["base_path"]).convert("RGB")
        mask_im = Image.open(spec["mask_path"]).convert("L")
        swatch = Image.open(spec["swatch_path"]).convert("RGB")
        height = Image.open(spec["height_path"]) if spec["height_path"] else None
        ao = Image.open(spec["ao_path"]) if spec["ao_path"] else None

        new, eff = build_precomp(base, swatch, mask_im, scale=spec["scale"], rot=spec["rot"],
                                 ox=spec["ox"], oy=spec["oy"], height_img=height, ao_img=ao,
                                 groove_strength=0.60)
        new.save(OUT / f"{tag}_precomp_aofix.png")

        old_p = SCRIPT_DIR / "harmonize_ab_softcap" / f"{tag}_precomp.png"
        old = Image.open(old_p).convert("RGB") if old_p.is_file() else None

        mask_arr = np.asarray(mask_im, dtype=np.uint8)
        sw_arr = np.asarray(swatch, dtype=np.float32)
        target_rgb = np.median(sw_arr.reshape(-1, 3), axis=0)

        row = {"tag": tag, "pack": spec["pack"], "scale": round(eff, 3)}
        for label, im in (("old", old), ("new", new)):
            if im is None:
                continue
            m = judge(OUT / f"{tag}_precomp_aofix.png" if label == "new" else old_p,
                      spec["base_path"], mask_arr, target_rgb)
            row[f"{label}_L"] = m["L_med"]
            row[f"{label}_dEmed"] = m["dE_med"]
            row[f"{label}_dEp90"] = m["dE_p90"]
            row[f"{label}_hit20"] = m["hit15"]  # hit15 已含 L，作严格档参考
            row[f"{label}_lab20"] = m["paint_lab20"]
        rows.append(row)
        print(f"[{tag}] L {row.get('old_L')} → {row.get('new_L')} (target?) | "
              f"dE_med {row.get('old_dEmed')} → {row.get('new_dEmed')} | "
              f"lab20 {row.get('old_lab20')} → {row.get('new_lab20')}")

        if old is not None:
            W, H = base.size
            canvas = Image.new("RGB", (W * 3, H))
            for i, (t, im) in enumerate((("Base", base), ("Precomp(old)", old), ("Precomp(AO fix)", new))):
                canvas.paste(im.resize((W, H)), (i * W, 0))
                d = ImageDraw.Draw(canvas)
                d.rectangle([i * W, 0, i * W + 190, 22], fill=(0, 0, 0))
                d.text((i * W + 6, 6), t, fill=(255, 255, 255))
            canvas.save(OUT / f"_cmp_{tag}_precomp.png")

    fields = ["tag", "pack", "scale"] + [f"{p}_{k}" for p in ("old", "new")
                                         for k in ("L", "dEmed", "dEp90", "hit20", "lab20")]
    with (OUT / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\n写出 {OUT / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
