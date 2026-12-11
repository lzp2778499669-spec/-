"""背景还原 + 保留自然飞毛（2026-12-07）。

用户判定：RAW 原图本身是对的（毛和飞毛都自然），错的只是「背景被铺成了毛」。
所以不再程序化画毛丝，也不再用二值掩膜硬切，而是：
  以「到鞋帮剪影的距离」+「毛丝纹理」联合算软 alpha，
  近鞋处保留 RAW（含飞出的毛丝），远处平滑还原成原白底。
关键三点（对应之前两次翻车）：
  1. 不用方形核硬切 → 用逐圈膨胀得到的距离场做连续衰减，无台阶；
  2. 不用近白像素 → alpha 里乘一个「离白底多远」的因子，避免白晕；
  3. 透视感 → 用局部对比度区分「毛丝」和「毛毯」，毛毯处 alpha 低。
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
OUT = os.path.join(ROOT, "reports", "bg_restore_test")


def dilate1(m):
    """3x3 膨胀一步（四邻域 + 对角，避免方形核的块状边）。"""
    p = np.pad(m, 1, mode="constant", constant_values=False)
    out = m.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            out |= p[1 + dy:1 + dy + m.shape[0], 1 + dx:1 + dx + m.shape[1]]
    return out


def distance_outside(seed, max_d):
    """返回每个像素到 seed 的距离（seed 内为 0，外部逐圈 +1，最多 max_d）。"""
    d = np.full(seed.shape, 255, dtype=np.uint8)
    cur = seed.copy()
    d[cur] = 0
    for k in range(1, max_d + 1):
        cur = dilate1(cur)
        new = cur & (d == 255)
        d[new] = k
    return d.astype(np.float32)


def build_alpha(base_np, raw_np, inner, *, max_d=14, power=1.5,
                tex_lo=0.45, tex_gain=14.0, white_k=26.0, soft=0.6):
    dist = distance_outside(inner, max_d)
    base_min = base_np.min(axis=2).astype(np.float32)
    raw_min = raw_np.min(axis=2).astype(np.float32)

    # 距离衰减：内侧 1，外侧按 (1 - d/max_d)^power
    a = np.clip(1.0 - np.clip(dist - 1.0, 0, None) / max_d, 0.0, 1.0) ** power
    a[inner] = 1.0
    # 只允许落在原图白底上（鞋底/鞋带等非白区一律不沾）
    a = np.where(base_min >= 245, a, np.where(inner, 1.0, 0.0))
    # 毛丝纹理：局部对比度高（细毛）→ 保留；低（整片毛毯）→ 压低
    blur = np.asarray(Image.fromarray(np.clip(raw_min, 0, 255).astype(np.uint8))
                      .filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float32)
    contrast = np.clip((blur - raw_min) / tex_gain + 0.5, 0.0, 1.0)
    f_tex = tex_lo + (1.0 - tex_lo) * contrast
    # 离白底越近 → 越可能是背景残留，压掉（防白晕）
    nw = np.clip((250.0 - raw_min) / white_k, 0.0, 1.0)
    a = np.where(inner, 1.0, a * f_tex * nw)
    if soft > 0:
        a = np.asarray(Image.fromarray((a * 255).astype(np.uint8))
                       .filter(ImageFilter.GaussianBlur(soft)),
                       dtype=np.float32) / 255.0
        a[inner] = 1.0
    return a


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
    sil = b.min(axis=2) < 245
    # 毛长到这里为止：选区膨胀 10px ∩ 鞋体
    from PIL import ImageFilter as IF
    inner = (np.asarray(Image.fromarray((sel.astype(np.uint8) * 255))
                        .filter(IF.MaxFilter(21))) > 127) & sil

    variants = [
        ("a_d14_p15", dict(max_d=14, power=1.5)),
        ("b_d20_p13", dict(max_d=20, power=1.3)),
        ("c_d10_p20", dict(max_d=10, power=2.0)),
        ("d_d20_p13_texoff", dict(max_d=20, power=1.3, tex_lo=1.0)),
    ]
    outs = []
    for name, kw in variants:
        a = build_alpha(b, r, inner, **kw)[..., None]
        comp = r.astype(np.float32) * a + b.astype(np.float32) * (1.0 - a)
        im = Image.fromarray(np.clip(comp, 0, 255).astype(np.uint8))
        im.save(os.path.join(OUT, name + ".png"))
        outs.append((name, im))
        print(f"{name} ok")

    from PIL import ImageDraw as _D
    tiles = [("raw(all fur bg)", Image.fromarray(r)),
             ("original", base)] + outs[:3]
    crop = (0.04, 0.30, 0.34, 0.61)
    tiles = [(t, im.crop((int(W * crop[0]), int(H * crop[1]),
                          int(W * crop[2]), int(H * crop[3])))
              .resize((420, 420), Image.LANCZOS)) for t, im in tiles]
    gap = 9
    cv = Image.new("RGB", (420 * len(tiles) + gap * (len(tiles) - 1), 450), "white")
    d = _D.Draw(cv)
    x = 0
    for t, c in tiles:
        cv.paste(c, (x, 30))
        d.text((x + 5, 10), t, fill=(0, 0, 0))
        x += 420 + gap
    cv.save(os.path.join(OUT, "zoom_compare.png"))
    print("saved", OUT)


if __name__ == "__main__":
    main()
