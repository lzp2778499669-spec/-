#!/usr/bin/env python3
"""
预合成变暗溯源：AO 乘算是否把整块材质压暗（零额度，2026-12-04 下午）

背景：补 L 维度复评后发现 f03（白网布）precomp 的 L 中位只有 56.3，
但 mesh_white 的 albedo 中位是 84.5 —— 不是"资产偏灰"，是**链路把白布压成了灰布**。

target_preview.bake_fabric_relief 里这一行是可疑点：

    new_l = new_l * (1.0 - ao_gain * (1.0 - ao))     # ao ∈ [0,1]

AO 图整体均值 < 1（网眼、织纹越深 mean 越小），所以这一乘**不是局部遮蔽，
而是把整块区域的亮度按 (1 - ao_gain*(1-mean_ao)) 整体压一遍**。
对照 render_local 里同性质的光照明暗比值是做过 `mu = mean(r); r /= mu` 归一化的，
AO 这一路没有。

本脚本对 4 组做同样流程的分阶段测量，不做任何网络调用：
  s0  render_replace 原始
  s1  + bake（现状，ao_gain=0.40）
  s2  + bake（AO 先按 mask 内均值归一化到 1）
  s3  s2 + 暗槽透传（与正式 precomp 同参数）
并顺带量出各组 AO 在选区内的均值（= 理论压暗倍数）。

用法：python reports/precomp_ao_norm_20261204.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "reports" else SCRIPT_DIR
for p in (str(PROJECT_ROOT), str(SCRIPT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import quality_metrics  # noqa: E402
import render_local  # noqa: E402
import target_preview  # noqa: E402
from paint_judge_lab_20261204 import rgb_to_lab  # noqa: E402
from verify_harmonize_ab import preserve_structural_grooves  # noqa: E402


def _tile_to(img: Image.Image | None, size: tuple[int, int], scale: float | None) -> np.ndarray | None:
    if img is None:
        return None
    from verify_harmonize_ab import _tile_map_to_size

    return _tile_map_to_size(img, size, scale)


def _stats(im: Image.Image, mask: np.ndarray, target_rgb: np.ndarray) -> dict:
    lab = rgb_to_lab(np.asarray(im.convert("RGB"), dtype=np.float32))
    f = lab[mask]
    tgt = rgb_to_lab(target_rgb.reshape(1, 1, 3).astype(np.float32))[0, 0]
    de_t = quality_metrics.delta_e_2000(f, tgt[None, :])
    C = np.hypot(f[:, 1], f[:, 2])
    return {
        "L_med": round(float(np.median(f[:, 0])), 1),
        "C_med": round(float(np.median(C)), 1),
        "dE_p90": round(float(np.percentile(de_t, 90)), 2),
        "dE_med": round(float(np.median(de_t)), 2),
        "hit20": round(float(np.mean(de_t < 20.0)), 4),
    }


def main() -> int:
    ids = sys.argv[1:] or ["f01", "f03", "f06", "f08"]
    rows: list[dict] = []
    for tag in ids:
        sd = PROJECT_ROOT / "reports" / "samples" / tag
        meta = json.loads((sd / "meta.json").read_text(encoding="utf-8"))
        g0 = (meta.get("groups") or [{}])[0]
        pack = g0.get("pack")
        pdir = PROJECT_ROOT / "material_kb" / "pbr" / pack
        albedo = Image.open(pdir / "albedo.png").convert("RGB")
        height = Image.open(pdir / "height.png") if (pdir / "height.png").is_file() else None
        ao = Image.open(pdir / "ao.png") if (pdir / "ao.png").is_file() else None

        base = Image.open(sd / "base.png").convert("RGB")
        mask_arr = np.asarray(Image.open(sd / "mask_1.png").convert("L"), dtype=np.uint8)
        mask = mask_arr >= 200
        sw_arr = np.asarray(albedo, dtype=np.float32)
        target_rgb = np.median(sw_arr.reshape(-1, 3), axis=0)

        s0 = render_local.render_replace(base, albedo, [], mask=mask, shade_from=base, strength=1.0)
        s0, diag = s0 if isinstance(s0, tuple) else (s0, {})
        eff = float(diag.get("scale") or 0.5)

        h_t = _tile_to(height, base.size, eff)
        ao_t = _tile_to(ao, base.size, eff)
        ao_mean = float(np.clip(ao_t[mask], 0, 1).mean()) if ao_t is not None else float("nan")

        # 现状
        s1 = target_preview.bake_fabric_relief(s0, mask_arr, height_map=h_t, ao_map=ao_t,
                                               relief_amp=14.0, ao_gain=0.40)
        # AO 归一化到均值 1（只保留相对遮蔽，不整体压暗）
        s2 = None
        if ao_t is not None and ao_mean > 1e-6:
            ao_n = np.clip(ao_t.astype(np.float64) / ao_mean, 0.0, 4.0)
            s2 = target_preview.bake_fabric_relief(s0, mask_arr, height_map=h_t, ao_map=ao_n,
                                                   relief_amp=14.0, ao_gain=0.40)
        s3 = preserve_structural_grooves(s2 if s2 is not None else s1, base, mask_arr, strength=0.60)

        for name, im in (("s0_replace", s0), ("s1_bake_asis", s1), ("s2_ao_norm", s2), ("s3_norm+groove", s3)):
            if im is None:
                continue
            st = _stats(im, mask, target_rgb)
            st.update({"tag": tag, "pack": pack, "stage": name, "ao_mean": round(ao_mean, 3),
                       "theo_darken": round(1.0 - 0.40 * (1.0 - ao_mean), 3)})
            rows.append(st)
            print(f"[{tag}] {name:<15} L={st['L_med']:>5} C={st['C_med']:>5} dE_p90={st['dE_p90']:>6} "
                  f"dE_med={st['dE_med']:>5} hit20={st['hit20']:.1%} (ao_mean={ao_mean:.2f} 理论×{st['theo_darken']})")

    out = SCRIPT_DIR / "precomp_ao_norm"
    out.mkdir(exist_ok=True)
    fields = ["tag", "pack", "stage", "L_med", "C_med", "dE_p90", "dE_med", "hit20", "ao_mean", "theo_darken"]
    with (out / "stages.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\n写出 {out / 'stages.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
