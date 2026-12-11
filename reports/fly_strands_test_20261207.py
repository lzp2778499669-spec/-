"""剪影外飞毛：程序化毛丝合成试验（离线，不重新生图）。

背景（为什么不用搬运 RAW 边缘）：
  实测 band 内 26,617px 的 RAW 亮度中位数 = 243（近乎纯白背景），真毛丝只有约
  4,000px。把 RAW 边缘整块按 alpha 贴回来，近白像素会糊出一圈淡灰绒晕；收严门控
  又会把毛丝一起削掉。两者无法分离，所以放弃「搬运 RAW 像素」。

做法：
  从「已合成好的鞋面毛」边界出发，沿外法线程序化生成细毛丝：
  颜色取自边界内侧的真实毛像素（所以必然同色、不会泛白），
  路径带轻微弯曲，末端变细变淡，3x 超采样后降采样得到抗锯齿边缘。
  毛丝只落在原图白底上，天然不会盖住鞋带/鞋底。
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
OUT = os.path.join(ROOT, "reports", "fly_strands_test")


def sq(mask_bool, r):
    return np.asarray(
        Image.fromarray((mask_bool.astype(np.uint8) * 255))
        .filter(ImageFilter.MaxFilter(2 * r + 1))) > 127


def erode(mask_bool, r):
    return np.asarray(
        Image.fromarray((mask_bool.astype(np.uint8) * 255))
        .filter(ImageFilter.MinFilter(2 * r + 1))) > 127


def compose_fur(base_np, raw_np, sel, pad=10):
    """剪影内长毛（与链路内一致：pad 内膨胀 ∩ 鞋体剪影）。"""
    sil = base_np.min(axis=2) < 245
    inner = sq(sel, pad) & sil
    a = inner[..., None].astype(np.float32)
    comp = raw_np.astype(np.float32) * a + base_np.astype(np.float32) * (1 - a)
    return np.clip(comp, 0, 255).astype(np.uint8), inner


def boundary_points(inner, stride=4, rng=None):
    """inner 的外边界像素（外轮廓那一圈）。"""
    ring = inner & ~erode(inner, 1)
    ys, xs = np.nonzero(ring)
    if len(ys) == 0:
        return np.zeros((0, 2), dtype=np.float32)
    # 沿环按栅格顺序等距抽样，控制毛丝密度
    idx = np.arange(0, len(ys), max(1, stride))
    return np.stack([xs[idx], ys[idx]], axis=1).astype(np.float32)


def outward_normals(inner, sigma=6.0):
    """用高斯模糊掩膜的梯度当外法线（指向外侧）。"""
    blur = np.asarray(
        Image.fromarray((inner.astype(np.uint8) * 255))
        .filter(ImageFilter.GaussianBlur(sigma)), dtype=np.float32) / 255.0
    gy, gx = np.gradient(blur)
    norm = np.sqrt(gx ** 2 + gy ** 2) + 1e-6
    return -gx / norm, -gy / norm          # 指向掩膜外侧


def draw_strands(comp, inner, raw_np, *, density=4, len_min=4.0, len_max=16.0,
                 width=1.6, alpha_core=0.92, seed=7, ss=3):
    """在 comp 上画飞毛，返回新图。"""
    rng = np.random.default_rng(seed)
    H, W = comp.shape[:2]
    pts = boundary_points(inner, stride=max(1, density), rng=rng)
    nx, ny = outward_normals(inner)
    canvas = Image.fromarray(comp).convert("RGBA").resize(
        (W * ss, H * ss), Image.BICUBIC)
    draw = ImageDraw.Draw(canvas)
    raw_i = raw_np.astype(np.int16)
    n_drawn = 0

    for (x0, y0) in pts:
        xi, yi = int(x0), int(y0)
        # 外法线取 3x3 邻域均值，避免梯度噪声导致方向抖动
        n_x = nx[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2].mean()
        n_y = ny[max(0, yi - 1):yi + 2, max(0, xi - 1):xi + 2].mean()
        norm = (n_x ** 2 + n_y ** 2) ** 0.5
        if norm < 1e-4:
            continue
        n_x, n_y = n_x / norm, n_y / norm

        # 颜色取自边界内侧 3px 处的真实毛像素（同色、不会泛白）
        sx = int(np.clip(xi - n_x * 3.0, 0, W - 1))
        sy = int(np.clip(yi - n_y * 3.0, 0, H - 1))
        c = raw_i[max(0, sy - 1):sy + 2, max(0, sx - 1):sx + 2].reshape(-1, 3).mean(axis=0)
        # 少量杂色：把一部分毛丝做深（guard hair）或提亮（受光毛尖）
        j = rng.normal(0, 0.06)
        c = np.clip(c * (1 + j), 0, 255)

        L = rng.uniform(len_min, len_max)
        # 5% 长毛：真实长毛绒总有几根特别长的挑出来
        if rng.random() < 0.05:
            L *= 1.7
        # 轻微弯曲：每段方向加一点随机偏转
        steps = 4
        px, py = x0, y0
        dir_x, dir_y = n_x, n_y
        for k in range(steps):
            bend = rng.normal(0, 0.22)
            ca, sa = np.cos(bend), np.sin(bend)
            dir_x, dir_y = dir_x * ca - dir_y * sa, dir_x * sa + dir_y * ca
            nx2 = px + dir_x * (L / steps)
            ny2 = py + dir_y * (L / steps)
            t0, t1 = k / steps, (k + 1) / steps
            w = max(0.5, width * (1.0 - 0.75 * t1))         # 末端变细
            a_tip = alpha_core * (1.0 - t0) ** 1.3          # 末端变淡
            # 受光毛尖略提亮，避免整体发暗
            cc = np.clip(c + 14 * t1, 0, 255).astype(int)
            draw.line([(px * ss, py * ss), (nx2 * ss, ny2 * ss)],
                      fill=(int(cc[0]), int(cc[1]), int(cc[2]),
                            int(255 * a_tip)),
                      width=max(1, int(round(w * ss))))
            px, py = nx2, ny2
        n_drawn += 1

    out = canvas.resize((W, H), Image.LANCZOS)
    return out, n_drawn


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
    Image.fromarray(comp).save(os.path.join(OUT, "step1_fur_only.png"))

    variants = [
        ("s1_d4_l4_16", dict(density=4, len_min=4, len_max=16)),
        ("s2_d3_l5_20", dict(density=3, len_min=5, len_max=20)),
        ("s3_d6_l3_11", dict(density=6, len_min=3, len_max=11)),
        ("s4_d4_l4_16_al98", dict(density=4, len_min=4, len_max=16,
                                  alpha_core=0.98)),
    ]
    outs = []
    for name, kw in variants:
        layer, n = draw_strands(comp, inner, r, **kw)
        merged = Image.alpha_composite(
            Image.fromarray(comp).convert("RGBA"), layer).convert("RGB")
        merged.save(os.path.join(OUT, name + ".png"))
        outs.append((name, merged))
        print(f"{name}: 毛丝 {n} 根")

    # 放大对比：无飞毛（对照）/ 各版本
    from PIL import ImageDraw as _D
    tiles = [("no_strands", Image.fromarray(comp))] + outs[:3]
    crop = (0.05, 0.33, 0.30, 0.58)
    tiles = [(t, im.crop((int(W * crop[0]), int(H * crop[1]),
                          int(W * crop[2]), int(H * crop[3])))
              .resize((460, 460), Image.LANCZOS)) for t, im in tiles]
    gap = 10
    cv = Image.new("RGB", (460 * len(tiles) + gap * (len(tiles) - 1), 490), "white")
    d = _D.Draw(cv)
    x = 0
    for t, c in tiles:
        cv.paste(c, (x, 30))
        d.text((x + 6, 10), t, fill=(0, 0, 0))
        x += 460 + gap
    cv.save(os.path.join(OUT, "zoom_compare.png"))
    print("saved", OUT)


if __name__ == "__main__":
    main()
