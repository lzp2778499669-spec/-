#!/usr/bin/env python3
"""
铺料判据补 L 维度：零额度复评脚本（2026-12-04 下午）

背景：现有 `painted_fraction` 只在 a/b 两维判断「这个像素是不是被换成了目标色」，
对亮度完全失明。f01 那轮「只锁色度」把亮块染成粉橘，铺料从 49.1% 涨到 88.3%，
但 dE 只从 31.85 降到 26.57 —— 提升的大头是粉化，不是真的铺上了棕色。

本脚本对同一批已有产物做多口径复评，不改管线、不调端点：

  paint_ab      现有口径（仅 a/b，与线上一致，留作对照）
  paint_lab     全 Lab 口径：CIEDE2000(像素, 目标) < CIEDE2000(底图, 目标)
  hit15/hit25   绝对口径：CIEDE2000 < 15 / < 25（15 ≈ 同色可接受，25 ≈ 明显不同）
  pink          粉化率：色度已接近目标(|ΔC| < 10)但亮度偏高(ΔL > +12)的像素占比
  dE_p90        与 quality_metrics.de_p90 同定义，便于和既有报表对齐

用法：
    python reports/paint_judge_lab_20261204.py
    python reports/paint_judge_lab_20261204.py --ids f01 f08 --out reports/_judge
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "reports" else SCRIPT_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import quality_metrics  # noqa: E402


# ── Lab 转换（与 verify_harmonize_ab.py 一致的修正版）────────────────────────
def rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    X = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    Y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    Z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    X /= 0.95047
    Z /= 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    f = lambda t: np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kap * t + 16.0) / 116.0)
    fx, fy, fz = f(X), f(Y), f(Z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def _load_lab(path: Path, shape: tuple[int, int]) -> np.ndarray:
    im = Image.open(path).convert("RGB")
    if im.size != (shape[1], shape[0]):
        im = im.resize((shape[1], shape[0]), Image.BILINEAR)
    return rgb_to_lab(np.asarray(im, dtype=np.float32))


def _resolve_swatch(sample_dir: Path, pack: str | None) -> Path | None:
    for nm in ("swatch.png", "swatch.jpg", "swatch_1.png", "albedo.png"):
        p = sample_dir / nm
        if p.is_file():
            return p
    if pack:
        for root in (
            PROJECT_ROOT / "material_kb" / "pbr" / pack,
            PROJECT_ROOT / "material_kb" / "fabrics" / pack,
        ):
            for nm in ("albedo.png", "albedo.jpg", "swatch.png"):
                p = root / nm
                if p.is_file():
                    return p
    return None


def _core(mask_arr: np.ndarray) -> np.ndarray:
    core = mask_arr >= 200
    if not core.any():
        core = mask_arr > 127
    return core


def judge(out_path: Path, base_path: Path, mask_arr: np.ndarray, target_rgb: np.ndarray) -> dict[str, Any]:
    shape = mask_arr.shape
    core = _core(mask_arr)

    lab_o = _load_lab(out_path, shape)
    lab_b = _load_lab(base_path, shape)
    tgt = rgb_to_lab(target_rgb.reshape(1, 1, 3).astype(np.float32))[0, 0]

    o = lab_o[core]
    b = lab_b[core]
    t = tgt[None, :]

    # 1) 现有口径（与 verify_harmonize_ab._painted_fraction_ab 逐位一致）：
    #    「输出像素离目标 a/b 比离它自己原来的 a/b 更近」即算铺上
    t_ab = tgt[1:3]
    d_ab_t = np.linalg.norm(o[:, 1:3] - t_ab[None, :], axis=-1)
    d_ab_b = np.linalg.norm(o[:, 1:3] - b[:, 1:3], axis=-1)
    paint_ab = float(np.mean(d_ab_t < d_ab_b))

    # 2) 同一判据规则，只把度量换成全 Lab 的 CIEDE2000（这就是"补 L 维度"）
    de_t = quality_metrics.delta_e_2000(o, t)
    de_ob = quality_metrics.delta_e_2000(o, b)
    paint_lab = float(np.mean(de_t < de_ob))
    hit15 = float(np.mean(de_t < 15.0))
    hit25 = float(np.mean(de_t < 25.0))
    # 3) 推荐口径：既"离开了原色"又"真的像目标色"（双条件，dE00 < 20 视为肉眼同色档）
    paint_lab20 = float(np.mean(de_t < np.minimum(de_ob, 20.0)))

    # 3) 粉化率：色度基本到位（|ΔC|<10）但亮度高出目标 12 以上
    C_o = np.hypot(o[:, 1], o[:, 2])
    C_t = float(np.hypot(tgt[1], tgt[2]))
    dC = np.abs(C_o - C_t)
    dL = o[:, 0] - tgt[0]
    pink = float(np.mean((dC < 10.0) & (dL > 12.0)))
    # 反向：亮度到位但色度跑偏（把深色刷成灰）
    dark_gray = float(np.mean((np.abs(dL) < 12.0) & (dC > 25.0)))

    return {
        "paint_ab": round(paint_ab, 4),
        "paint_lab": round(paint_lab, 4),
        "hit15": round(hit15, 4),
        "hit25": round(hit25, 4),
        "paint_lab20": round(paint_lab20, 4),
        "pink": round(pink, 4),
        "dark_gray": round(dark_gray, 4),
        "dE_p90": round(float(np.percentile(de_t, 90)), 2),
        "dE_med": round(float(np.median(de_t)), 2),
        "L_med": round(float(np.median(o[:, 0])), 1),
        "C_med": round(float(np.median(C_o)), 1),
        "target_L": round(float(tgt[0]), 1),
        "target_C": round(C_t, 1),
        "base_L_med": round(float(np.median(b[:, 0])), 1),
        "base_dE_med": round(float(np.median(quality_metrics.delta_e_2000(b, t))), 2),
    }


# ── 版本清单：(标签, 目录, 文件名模板) ──────────────────────────────────────
VERSIONS: list[tuple[str, str, str]] = [
    ("old_final", "samples/{tag}", "final.png"),
    ("precomp", "harmonize_ab_softcap", "{tag}_precomp.png"),
    ("harm_raw", "harmonize_ab_softcap", "{tag}_harm_raw.png"),
    ("v2_soft", "harmonize_ab_softcap", "{tag}_harm_v2.png"),
    ("v2_hard", "harmonize_ab", "{tag}_harm_v2.png"),
    ("chromalock", "harmonize_ab/_post_chromalock", "{tag}_harm_v2_chromalock.png"),
    ("groove_precomp", "harmonize_ab_groove", "{tag}_precomp.png"),
    ("groove_v2", "harmonize_ab_groove", "{tag}_harm_v2.png"),
]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", default=["f01", "f03", "f06", "f08"])
    ap.add_argument("--out", default=str(SCRIPT_DIR / "paint_judge_lab"))
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for tag in args.ids:
        sample_dir = PROJECT_ROOT / "reports" / "samples" / tag
        meta = json.loads((sample_dir / "meta.json").read_text(encoding="utf-8")) if (sample_dir / "meta.json").is_file() else {}
        groups = meta.get("groups") or [{}]
        pack = groups[0].get("pack")
        sw_path = _resolve_swatch(sample_dir, pack)
        if sw_path is None:
            print(f"[{tag}] 找不到 swatch，跳过")
            continue
        base_path = sample_dir / "base.png"
        mask_path = sample_dir / "mask_1.png"
        if not mask_path.is_file():
            mask_path = sample_dir / "mask.png"
        mask_arr = np.asarray(Image.open(mask_path).convert("L"), dtype=np.uint8)
        sw_arr = np.asarray(Image.open(sw_path).convert("RGB"), dtype=np.float32)
        target_rgb = np.median(sw_arr.reshape(-1, 3), axis=0)

        for label, sub, pat in VERSIONS:
            p = SCRIPT_DIR / sub.format(tag=tag) / pat.format(tag=tag)
            if not p.is_file():
                continue
            m = judge(p, base_path, mask_arr, target_rgb)
            m.update({"tag": tag, "version": label, "pack": pack or "", "file": str(p.relative_to(SCRIPT_DIR))})
            rows.append(m)
            print(
                f"[{tag}] {label:<15} paint_ab={m['paint_ab']:.1%} paint_lab={m['paint_lab']:.1%} "
                f"hit15={m['hit15']:.1%} pink={m['pink']:.1%} dE_p90={m['dE_p90']:>6} L={m['L_med']:>5}"
            )

    if not rows:
        print("没有可评产物")
        return 1

    fields = ["tag", "version", "pack", "paint_ab", "paint_lab", "paint_lab20", "hit15", "hit25", "pink", "dark_gray",
              "dE_p90", "dE_med", "L_med", "C_med", "target_L", "target_C", "base_L_med", "base_dE_med", "file"]
    csv_path = out_dir / "judge.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    # markdown
    order = {k: i for i, (k, _, _) in enumerate(VERSIONS)}
    lines = [
        "# 铺料判据补 L 维度：多口径复评（零额度）",
        "",
        "`paint_ab` = 现有口径（仅 a/b）；`paint_lab` = 全 Lab（CIEDE2000 更近目标）；",
        "`paint_lab20` = 推荐口径（既离开原色、又 dE00 < 20）；`hit15` = 绝对 dE00 < 15；",
        "`pink` = 色度到位但亮度过高（|dC|<10 且 dL>+12）；`dark_gray` = 亮度到位但色度跑偏。",
        "",
        "| 样本 | 版本 | paint_ab | paint_lab | paint_lab20 | hit15 | hit25 | pink | dark_gray | dE_p90 | L_med | C_med |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for tag in args.ids:
        for r in sorted([x for x in rows if x["tag"] == tag], key=lambda x: order.get(x["version"], 99)):
            lines.append(
                f"| {tag} | {r['version']} | {r['paint_ab']:.1%} | {r['paint_lab']:.1%} | {r['paint_lab20']:.1%} | {r['hit15']:.1%} | "
                f"{r['hit25']:.1%} | {r['pink']:.1%} | {r['dark_gray']:.1%} | {r['dE_p90']} | {r['L_med']} | {r['C_med']} |"
            )
    md_path = out_dir / "judge.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n写出 {csv_path}")
    print(f"写出 {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
