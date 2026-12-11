"""剪影外飞毛 v2：去掉“刷子感”。

v1 的问题（用户判定：毛丝像刷子/太硬）：
  - 每根都沿外法线垂直射出，方向同一；
  - 长度、粗细集中在窄区间，端点 alpha 线性衰减，末端是硬截断；
  - 没有成簇，密度均匀。

v2 的六处改动：
  1. 方向：外法线 ±32° 随机，再叠一个全局垂坠分量，避免整齐放射；
  2. 成簇：2~4 根共用同一基准角（真实毛绒是毛丛，不是单根阵列）；
  3. 长度：对数正态，多数 3~9px，5% 挑出 18~24px 长毛；
  4. 粗细：0.9~1.7px 随机，越细的越淡；
  5. 末端：alpha 按 t^2 衰减 + 颜色略提亮，尖端溶解而非切断；
  6. 毛丝层单独高斯软化 0.6px，再与成片合成。
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

BASE = os.path.join(ROOT, "reports", "_nuosmiq_base.png")
RAW = os.path.join(ROOT, "reports", "intent_v3_probe", "raw_v3_fly.png")
MASK = os.path.join(ROOT, "reports", "nuosmiq_fur_ab", "mask_leather.png")
OUT = os.path.join(ROOT, "reports", "fly_strands_v2")


def sq(m, r):
    return np.asarray(Image.fromarray((m.astype(np.uint8) * 255))
                      .filter(ImageFilter.MaxFilter(2 * r + 1))) > 127


def erode(m, r):
    return np.asarray(Image.fromarray((m.astype(np.uint8) * 255))
                      .filter(ImageFilter.MinFilter(2 * r + 1))) > 127


def compose_fur(base_np, raw_np, sel, pad=10):
    sil = base_np.min(axis=2) < 245
    inner = sq(sel, pad) & sil
    a = inner[..., None].astype(np.float32)
    comp = raw_np.astype(np.float32) * a + base_np.astype(np.float32) * (1 - a)
    return np.clip(comp, 0, 255).astype(np.uint8), inner


def outward_normals(inner, sigma=6.0):
    blur = np.asarray(Image.fromarray((inner.astype(np.uint8) * 255))
                      .filter(ImageFilter.GaussianBlur(sigma)),
                      dtype=np.float32) / 255.0
    gy, gx = np.gradient(blur)
    n = np.sqrt(gx ** 2 + gy ** 2) + 1e-6
    return -gx / n, -gy / n


def draw_strands_v2(comp, inner, raw_np, *, stride=3, len_lo=3.0, len_hi=9.0,
                    width_lo=0.9, width_hi=1.7, alpha_core=0.80,
                    spread_deg=32.0, cluster=(2, 5), droop=0.25,
                    lighten=16.0, seed=11, ss=4, blur=0.6):
    rng = np.random.default_rng(seed)
    H, W = comp.shape[:2]
    ring = inner & ~erode(inner, 1)
    ys, xs = np.nonzero(ring)
    nx, ny = outward_normals(inner)

    canvas = Image.fromarray(comp).convert("RGBA").resize((W * ss, H * ss),
                                                          Image.BICUBIC)
    draw = ImageDraw.Draw(canvas)
    raw_i = raw_np.astype(np.int16)
    n_strands = 0

    # 沿环每个点都能作为毛丛的根，步进控制毛丛密度
    cluster_centers = np.arange(0, len(ys), max(1, int(stride)))
    for ci in cluster_centers:
        x0, y0 = float(xs[ci]), float(ys[ci])
        xi, yi = int(x0), int(y0)
        gx = nx[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2].mean()
        gy = ny[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2].mean()
        n = (gx ** 2 + gy ** 2) ** 0.5
        if n < 1e-4:
            continue
        gx, gy = gx / n, gy / n
        base_ang = np.arctan2(gy, gx)
        # 全局垂坠：毛发整体微微下垂，削掉“放射状”
        base_ang = base_ang + droop * np.sign(1 if gy > 0 else -1) \
            if False else base_ang
        base_ang += droop * 0.35 * np.sign(gy if abs(gy) > 1e-3 else 1)

        k = rng.integers(cluster[0], cluster[1] + 1)
        for _ in range(k):
            ang = base_ang + np.deg2rad(rng.normal(0, spread_deg))
            dx, dy = np.cos(ang), np.sin(ang)
            # 颜色取自边界内侧真实毛像素
            sx = int(np.clip(x0 - gx * 3.0, 0, W - 1))
            sy = int(np.clip(y0 - gy * 3.0, 0, H - 1))
            c = raw_i[max(0, sy - 1):sy + 2,
                      max(0, sx - 1):sx + 2].reshape(-1, 3).mean(axis=0)
            c = np.clip(c * (1 + rng.normal(0, 0.07)), 0, 255)

            L = float(np.clip(rng.lognormal(np.log((len_lo + len_hi) / 4),
                                            0.42), len_lo, len_hi))
            if rng.random() < 0.05:
                L *= rng.uniform(2.0, 2.8)
            w0 = rng.uniform(width_lo, width_hi)
            a0 = alpha_core * (0.65 + 0.35 * (1.0 - (w0 - width_lo) /
                                              max(1e-6, width_hi - width_lo)))

            steps = 5
            px, py = x0, y0
            cur_dx, cur_dy = dx, dy
            bend_acc = 0.0
            for s in range(steps):
                bend_acc += rng.normal(0, 0.30)          # 逐段累积弯曲
                ca, sa = np.cos(bend_acc), np.sin(bend_acc)
                ndx = cur_dx * ca - cur_dy * sa
                ndy = cur_dx * sa + cur_dy * ca
                nx2 = px + ndx * (L / steps)
                ny2 = py + ndy * (L / steps)
                t1 = (s + 1) / steps
                w = max(0.45, w0 * (1.0 - 0.85 * t1))
                a_tip = a0 * (1.0 - t1) ** 2.0            # 尖端溶解
                cc = np.clip(c + lighten * t1, 0, 255).astype(int)
                draw.line([(px * ss, py * ss), (nx2 * ss, ny2 * ss)],
                          fill=(int(cc[0]), int(cc[1]), int(cc[2]),
                                int(255 * max(0.0, a_tip))),
                          width=max(1, int(round(w * ss))))
                px, py = nx2, ny2
            n_strands += 1

    out = canvas.resize((W, H), Image.LANCZOS)
    if blur > 0:
        a = out.split()[3].filter(ImageFilter.GaussianBlur(blur))
        out.putalpha(a)
    return out, n_strands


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
    comp, inner = compose_fur(b, r, sel)

    variants = [
        ("a_default", dict()),
        ("b_dense_short", dict(stride=2, len_lo=2.5, len_hi=7.0,
                               cluster=(2, 4))),
        ("c_soft", dict(alpha_core=0.68, width_lo=0.7, width_hi=1.3,
                        blur=0.9, spread_deg=40)),
        ("d_long_sparse", dict(stride=4, len_lo=4, len_hi=13,
                               cluster=(1, 3), alpha_core=0.85)),
    ]
    outs = []
    for name, kw in variants:
        layer, n = draw_strands_v2(comp, inner, r, **kw)
        merged = Image.alpha_composite(
            Image.fromarray(comp).convert("RGBA"), layer).convert("RGB")
        merged.save(os.path.join(OUT, name + ".png"))
        outs.append((name, merged))
        print(f"{name}: {n} 根")

    from PIL import ImageDraw as _D
    tiles = [("no_strands", Image.fromarray(comp))] + outs
    crop = (0.05, 0.32, 0.32, 0.59)
    tiles = [(t, im.crop((int(W * crop[0]), int(H * crop[1]),
                          int(W * crop[2]), int(H * crop[3])))
              .resize((430, 430), Image.LANCZOS)) for t, im in tiles]
    gap = 10
    cv = Image.new("RGB", (430 * len(tiles) + gap * (len(tiles) - 1), 460), "white")
    d = _D.Draw(cv)
    x = 0
    for t, c in tiles:
        cv.paste(c, (x, 30))
        d.text((x + 6, 10), t, fill=(0, 0, 0))
        x += 430 + gap
    cv.save(os.path.join(OUT, "zoom_compare.png"))
    print("saved", OUT)


if __name__ == "__main__":
    main()
