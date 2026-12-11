"""剪影外飞毛的 alpha 渐变合成试验（离线，不重新生图）。

二值掩膜硬拼会把 RAW 里「毛尖贴白底」的浅色像素整块贴进来，再被方形形态学
算子切成台阶边 —— 表现就是轮廓外一圈白色块状晕。这里改成按「离白底的距离」
算浮点 alpha，让毛尖自然淡出到背景，同时用高斯平滑消掉台阶。

用法：
  py -3.11 reports/fly_alpha_test_20261207.py
产出：reports/fly_alpha_test/v*.png
"""
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BASE = os.path.join(ROOT, "reports", "_nuosmiq_base.png")
RAW = os.path.join(ROOT, "reports", "intent_v3_probe", "raw_v3_fly.png")
MASK = os.path.join(ROOT, "reports", "nuosmiq_fur_ab", "mask_leather.png")
OUT = os.path.join(ROOT, "reports", "fly_alpha_test")


def sq(mask_bool, r):
    """方形核膨胀（与链路内 MaxFilter 同口径）。"""
    k = 2 * r + 1
    im = Image.fromarray((mask_bool.astype(np.uint8) * 255)).filter(
        ImageFilter.MaxFilter(k))
    return np.asarray(im) > 127


def build(base_np, raw_np, sel, pad=10, fly=18, thr=60.0, soft=1.0,
          gate_dark=244):
    """返回 float alpha（H,W）。"""
    base_min = base_np.min(axis=2).astype(np.float32)
    raw_min = raw_np.min(axis=2).astype(np.float32)
    raw_rgb = raw_np.astype(np.float32)
    base_rgb = base_np.astype(np.float32)

    sil = base_min < 245                      # 鞋体剪影
    inner = sq(sel, pad) & sil                # 剪影内允许长毛
    # 剪影外一圈：只允许落在原图白底上
    band = sq(sel, pad + fly) & ~sq(sel, pad) & (base_min >= 245)
    # 该像素「比白底暗多少」= 毛的浓度；浅色毛尖 alpha 自然趋 0
    dark = np.clip((250.0 - raw_min) / thr, 0.0, 1.0)
    diff = np.abs(raw_rgb - base_rgb).max(axis=2)
    band &= (diff > 6) & (raw_min < gate_dark)

    alpha = np.zeros(sel.shape, dtype=np.float32)
    alpha[inner] = 1.0
    alpha[band] = dark[band] * 0.95
    # 高斯软化：消方形算子台阶，毛尖过渡自然
    if soft > 0:
        a = Image.fromarray((alpha * 255).astype(np.uint8)).filter(
            ImageFilter.GaussianBlur(soft))
        alpha = np.asarray(a, dtype=np.float32) / 255.0
    alpha[inner] = 1.0                        # 剪影内保持完全不透明
    return alpha


def main():
    os.makedirs(OUT, exist_ok=True)
    base = Image.open(BASE).convert("RGB")
    W, H = base.size
    raw = Image.open(RAW).convert("RGB")
    if raw.size != (W, H):
        raw = raw.resize((W, H), Image.LANCZOS)
    sel = np.asarray(Image.open(MASK).convert("L")) > 127
    b = np.asarray(base)
    r = np.asarray(raw)

    variants = [
        ("v1_thr60_s1", dict(thr=60, soft=1.0)),
        ("v2_thr90_s1", dict(thr=90, soft=1.0)),
        ("v3_thr120_s1", dict(thr=120, soft=1.0)),
        ("v4_thr90_s2", dict(thr=90, soft=2.0)),
        ("v5_thr90_s1_g240", dict(thr=90, soft=1.0, gate_dark=240)),
    ]
    outs = []
    for name, kw in variants:
        a = build(b, r, sel, **kw)[..., None]
        comp = (r.astype(np.float32) * a + b.astype(np.float32) * (1 - a))
        im = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))
        im.save(os.path.join(OUT, name + ".png"))
        outs.append((name, im))
        zone = np.asarray(sel)
        print(f"{name}: 选区内均值={r[zone].mean(axis=0).round(1)}")

    # 并排对比：原鞋 / 当前二值版 / v2 / v3
    cur = Image.open(os.path.join(ROOT, "reports", "intent_v3_probe",
                                  "final_v3_fly.png")).convert("RGB")
    if cur.size != (W, H):
        cur = cur.resize((W, H), Image.LANCZOS)
    tiles = [("original", base), ("binary(fail)", cur)] + outs[1:3]
    th = 620
    tiles = [(t, im.resize((int(im.width * th / im.height), th), Image.LANCZOS))
             for t, im in tiles]
    from PIL import ImageDraw
    gap = 12
    cw = sum(i.width for _, i in tiles) + gap * (len(tiles) - 1)
    canvas = Image.new("RGB", (cw, th + 34), "white")
    d = ImageDraw.Draw(canvas)
    x = 0
    for t, im in tiles:
        canvas.paste(im, (x, 34))
        d.text((x + 6, 12), t, fill=(0, 0, 0))
        x += im.width + gap
    canvas.save(os.path.join(OUT, "compare.png"))
    print("saved", OUT)


if __name__ == "__main__":
    main()
