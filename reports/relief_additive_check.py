#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""relief_additive_check.py — 替换式 vs 叠加式凹凸注入（零生图额度）

病因
----
生产公式是**替换**：
    new = blur(raw) + (A - blur(A)) * w_hf        # A = 面料 albedo 层
它把选区内的**全部高频**（含 AI 画的缝线、裁片边界、logo）换成面料包里那层纹
理高频。所以 gain 再小也救不回结构——0.25 档时 coarse 已经掉、fine 还没涨
（`final-raw` 扫描里 0.25 档中位 Δfine = −0.097）。

对照
----
叠加式只往上加 PBR 高频，保留 AI 自己的高频：
    new = raw + (A - blur(A)) * w_hf + 高度光影
理论上可同时保住缝线（coarse）并加上皮纹（fine）。

本脚本对同一张 raw 同时生成两种结果并量双尺度，供目检。
产出：reports/relief-additive-check.md、reports/review_relief_{replace,additive}.png
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import quality_metrics as QM                 # noqa: E402
import pbr_texture                           # noqa: E402
import recompose                             # noqa: E402
import render_local as RL                    # noqa: E402

SAMP = os.path.join(HERE, "samples")
TARGETS = ("f06", "f01")          # 结构损失最严重的两组
GAIN = 1.0


def _find(d, sub, fn):
    for p in (os.path.join(d, sub, fn), os.path.join(d, fn)):
        if os.path.isfile(p):
            return p
    return None


def params(txt):
    t = (txt or "").lower()
    if any(k in t for k in ("荔枝", "lychee", "pebble", "裂纹")):
        return 9.0, 0.88, 16.0, 0.25
    if any(k in t for k in ("mesh", "网眼", "网布", "knit", "飞织")):
        return 5.0, 0.85, 14.0, 0.60
    return 7.0, 0.78, 12.0, 0.25


def hf_parts(raw, base, pack, scale=1.0):
    """返回 (albedo 高频项, 高度光影项)，均为 float32 (H,W,3)。"""
    W, H = base.size
    o = np.asarray(raw.convert("RGB"), dtype=np.float32)
    d = pbr_texture.pack_dir(pack)
    sub = getattr(pbr_texture, "SEAM_SUBDIR", "_seamless")
    ap, hp = _find(d, sub, "albedo.png"), _find(d, sub, "height.png")
    sig, w_hf, amp, ao_gain = params(pack)

    alb = np.zeros_like(o)
    if ap:
        a_src = Image.open(ap).convert("RGB")
        a_layer, _ = RL._pattern_layer(a_src, scale, 0, 0, 0, 0, 0, W, H,
                                       mode="repeat", mirror=True)
        A = np.asarray(a_layer.convert("RGB"), dtype=np.float32)
        alb = (A - recompose._blur(A, sig)) * w_hf

    shd = np.zeros_like(o)
    if hp:
        h_src = Image.open(hp).convert("L")
        h_layer, _ = RL._pattern_layer(h_src, scale, 0, 0, 0, 0, 0, W, H,
                                       mode="repeat", mirror=True)
        Hh = np.asarray(h_layer.convert("L"), dtype=np.float32)
        hfine = Hh - recompose._blur(Hh, max(1.5, sig * 0.25))
        gx = np.zeros_like(hfine)
        gy = np.zeros_like(hfine)
        gx[:, 1:] = hfine[:, 1:] - hfine[:, :-1]
        gy[1:, :] = hfine[1:, :] - hfine[:-1, :]
        sd = float(np.abs(gx).std()) + 1e-3
        nx, ny = -gx / sd, -gy / sd
        lx, ly, lz = -0.42, -0.55, 0.72
        den = np.sqrt(nx * nx + ny * ny + 1.0)
        shade = (nx * lx + ny * ly + lz) / den
        shade -= float(shade.mean())
        s = shade[..., None] * amp
        valley = np.clip(recompose._blur(Hh, max(2.0, sig * 0.5)) - Hh, 0, None)
        vstd = float(valley.std()) + 1e-3
        s = s - np.clip(valley / vstd, 0, 2)[..., None] * (ao_gain * 8.0)
        shd = s.repeat(3, axis=2) if s.shape[2] == 1 else s
    return alb, shd


def main():
    md = ["# 替换式 vs 叠加式凹凸注入（零生图额度）\n",
          "日期：2026-12-04　样本：%s　gain=%.1f\n" % ("、".join(TARGETS), GAIN),
          "\n| id | 方案 | fine | coarse | seam_lp | 相对 raw 的 Δfine / Δcoarse |",
          "|---|---|---:|---:|---:|---|"]
    for sid in TARGETS:
        mp = os.path.join(SAMP, sid, "meta.json")
        if not os.path.isfile(mp):
            continue
        meta = json.load(open(mp, encoding="utf-8"))
        g = meta["groups"][0]
        base = Image.open(os.path.join(SAMP, sid, "base.png")).convert("RGB")
        raw = Image.open(os.path.join(SAMP, sid, "raw.png")).convert("RGB")
        mask = np.asarray(Image.open(os.path.join(SAMP, sid, "mask_1.png")).convert("L")) > 127
        alpha = np.clip(recompose._feather_mask(mask.astype(np.float32), 2.0), 0, 1)[..., None]
        o = np.asarray(raw, dtype=np.float32)
        alb, shd = hf_parts(raw, base, g["pack"])

        f0, c0 = QM.detail_scales(raw, base, mask, 4)
        # 替换式（生产公式）
        lo_ai = recompose._blur(o, params(g["pack"])[0])
        rep = np.clip(o * (1 - alpha) + (lo_ai + alb + shd) * alpha, 0, 255).astype(np.uint8)
        # 叠加式（保留 AI 高频）
        add = np.clip(o + (alb + shd) * alpha * GAIN, 0, 255).astype(np.uint8)

        for name, arr in (("raw（纯 AI）", o.astype(np.uint8)), ("替换式（现行）", rep), ("叠加式（提案）", add)):
            im = Image.fromarray(arr)
            f, c = QM.detail_scales(im, base, mask, 4)
            s = QM.seam_continuity_lp(im, mask, 12, 2.0)
            md.append("| %s | %s | %.3f | %.3f | %+.3f | %+.3f / %+.3f |"
                      % (sid, name, f, c, s, f - f0, c - c0))
            if name != "raw（纯 AI）":
                tag = "replace" if "替换" in name else "additive"
                im.save(os.path.join(HERE, "review_relief_%s_%s.png" % (tag, sid)))
        md.append("")
    md.append("> 判读：叠加式若 coarse 接近 raw 且 fine 高于 raw，说明「保结构加颗粒」可行，"
              "替换式是结构损失的直接原因，而不是 gain 太大。\n")
    out = os.path.join(HERE, "relief-additive-check.md")
    open(out, "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
