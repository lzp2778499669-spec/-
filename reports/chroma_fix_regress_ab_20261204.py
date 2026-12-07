"""色系替换：color_chroma_fix 开/关的离线 A/B（2026-12-04 回退验证）。

只动色度通道（wc=1, wl=0, wd=0），把 chroma_fix 的贡献单独隔离出来：
  · off = 旧行为：只按彩度比值缩放 a/b，不旋转色相（k 下限 0.75，c_cd<=0.8 时 k=1）
  · on  = 新行为：整组旋转色相（±90° 内）+ k 下限 0.35

输出：mask 内 a/b 均值、色相角、彩度，以及与目标色板的 dE00 / 色相角误差。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

import color_render as cr  # noqa: E402


def _lab_stats(lab, mask):
    a = lab[..., 1][mask]
    b = lab[..., 2][mask]
    L = lab[..., 0][mask]
    ca, cb = float(a.mean()), float(b.mean())
    return {
        "L": round(float(L.mean()), 2),
        "a": round(ca, 2),
        "b": round(cb, 2),
        "C": round(float(np.hypot(ca, cb)), 2),
        "h": round(float(np.degrees(np.arctan2(cb, ca))), 1),
    }


def _hue_err(h1, h2):
    d = abs(h1 - h2) % 360.0
    return round(min(d, 360.0 - d), 1)


def _de00(lab1, lab2):
    try:
        from skimage.color import deltaE_ciede2000
        return float(deltaE_ciede2000(lab1.reshape(1, 1, 3), lab2.reshape(1, 1, 3))[0, 0])
    except Exception:                                          # noqa: BLE001
        return float("nan")


def run(sid: str) -> dict | None:
    d = os.path.join(HERE, "samples", sid)
    meta_p = os.path.join(d, "meta.json")
    if not os.path.exists(meta_p):
        return None
    meta = json.load(open(meta_p, encoding="utf-8"))
    groups = meta.get("groups") or []
    if not groups:
        return None
    hexc = groups[0].get("color")
    if not hexc:
        return None
    try:
        raw = Image.open(os.path.join(d, "raw.png")).convert("RGB")
        base = Image.open(os.path.join(d, "base.png")).convert("RGB")
        mask = np.asarray(Image.open(os.path.join(d, "mask.png")).convert("L")) > 127
    except FileNotFoundError:
        return None
    if mask.shape != (raw.size[1], raw.size[0]):
        mask = np.asarray(Image.open(os.path.join(d, "mask.png")).convert("L")
                          .resize(raw.size)) > 127

    rgb = tuple(int(hexc.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    card = Image.new("RGB", raw.size, rgb)

    tgt_lab = cr.rgb2lab(cr.to_linear(np.asarray(card, np.float32)))[mask]
    tgt = {"L": round(float(tgt_lab[:, 0].mean()), 2),
           "a": round(float(tgt_lab[:, 1].mean()), 2),
           "b": round(float(tgt_lab[:, 2].mean()), 2)}
    tgt["C"] = round(float(np.hypot(tgt["a"], tgt["b"])), 2)
    tgt["h"] = round(float(np.degrees(np.arctan2(tgt["b"], tgt["a"]))), 1)

    src = {"color_chroma_fix": False}
    res = {}
    for tag, flag in (("off", False), ("on", True)):
        item = {"mask": mask, "card": card, "strength_color": 1.0,
                "strength_light": 0.0, "strength_detail": 0.0,
                "color_chroma_fix": flag}
        out, _ = cr.correct(raw, base, [item])
        lab = cr.rgb2lab(cr.to_linear(np.asarray(out.convert("RGB"), np.float32)))
        st = _lab_stats(lab, mask)
        st["hue_err"] = _hue_err(st["h"], tgt["h"])
        st["dE"] = round(_de00(np.asarray([st["L"], st["a"], st["b"]], np.float32),
                               np.asarray([tgt["L"], tgt["a"], tgt["b"]], np.float32)), 2)
        res[tag] = st
        out.save(os.path.join(HERE, f"chroma_ab_{sid}_{tag}.png"))
    _ = src
    return {"id": sid, "target_hex": hexc, "target_lab": tgt, "off": res["off"], "on": res["on"]}


def main() -> int:
    ids = [f"c{i:02d}" for i in range(1, 18)]
    rows = [r for r in (run(s) for s in ids) if r]
    if not rows:
        print("没有可用样本（缺 raw/base/mask）")
        return 1
    print(f"{'样本':<5}{'目标色':<9}{'hue_err off':>12}{'hue_err on':>12}"
          f"{'C off':>8}{'C on':>8}{'dE off':>8}{'dE on':>8}{'判定':>8}")
    worse = better = same = 0
    for r in rows:
        o, n = r["off"], r["on"]
        dd = n["dE"] - o["dE"]
        if dd > 0.5:
            verdict, worse = "变差", worse + 1
        elif dd < -0.5:
            verdict, better = "变好", better + 1
        else:
            verdict, same = "持平", same + 1
        print(f"{r['id']:<5}{r['target_hex']:<9}{o['hue_err']:>12.1f}{n['hue_err']:>12.1f}"
              f"{o['C']:>8.1f}{n['C']:>8.1f}{o['dE']:>8.2f}{n['dE']:>8.2f}{verdict:>8}")
    print(f"\n合计 {len(rows)} 组：变差 {worse} / 变好 {better} / 持平 {same}")
    print("判据：mask 内均值相对目标色板的 dE00 变化，>+0.5 记变差，<-0.5 记变好")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
