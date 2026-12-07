#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""ab_bench.py — 批量基准标尺（G0 产出，CLI 与列名为契约，不得改名）

用法
----
    python ab_bench.py --page {color|fabric|all} --samples N [--baseline FILE] --out FILE
    python ab_bench.py --list                       # 只列样本，不计算
    python ab_bench.py --selftest                   # ΔE2000 Sharma 向量自检

CSV 列（固定，顺序不可改）
-------------------------
    sample_id, page, residual, improve, dE_p90, de_base_p90, dL, detail,
    seam_continuity, scale_ratio, wall_clock_s, n_calls, prompt_chars, n_images

指标口径
--------
residual          color  : mask 内 CIEDE2000(成片, 目标色) > 10 的像素占比。
                            衡量"明显错色的面积"，ΔE>10 即肉眼一看就不是同色。
                            0 = 全部染到位；> 0.3 表示三成以上区域明显偏色。
                            【为什么不用"离原色近还是离目标色近"】
                            目标色与原色接近时（如同色系微调），成片即使已
                            朝目标移动，仍会离原色更近而被误判成"没染"。
                            实测 c02（目标砖红、原鞋驼红）该口径给出 67%，
                            而实际只是没拉到位，不是没染。
                            【为什么阈值取 10 而非 5】
                            ΔE 5~10 属于"看得出差别但仍是同一色系"，鞋面
                            光影本身就会带来这个量级；取 5 会让正常样本也
                            普遍 >60%，失去区分度（实测）。
                  fabric : mask 内「与底图差异低于噪声阈值」的像素占比。
                            衡量"没贴上"。阈值 = 底图噪声的 3 倍 std。
                            （这是现状口径；G1 将改为图案相位/纹理能量判据）
dE_p90            mask 内 CIEDE2000(成片, 目标色) 的第 90 百分位。
                  用 P90 而非均值：均值会把"六成染对、四成漏染"判成合格。
                  面料页无目标色，留空。
dL                mask 内 median(L*_成片 - L*_目标色)。正 = 比目标色亮。
                  与 dE_p90 配合读：dL 大而 dE 小 = 只是亮度偏差；
                  两者都大 = 色相也错了。注意 dE_p90 是 P90，会被
                  高光/深阴影区拉高，解读时应结合 dL 与该组覆盖率。
improve           mask 内「底图错色面积 - 成片错色面积」（同用 ΔE>10）。
                  > 0 = 染色确实让错色面积缩小；≈ 0 = 白染；< 0 = 染坏了。
                  【为什么必须有它】residual 单独看会把"本来就接近目标色"
                  的样本判成好：白鞋改白只染 0.16，黑底改黑 0.076，看着漂亮
                  其实什么都没干。improve 用底图自身当对照，假好样本会露出
                  ≈0。C1 的 A/B 只看 residual 会被这类样本带偏。
de_base_p90       mask 内底图到目标色的 ΔE 第 90 百分位 = 这一块「本来离目标色
                  多远」。样本的代表性下限：这个数 < 10 的样本，任何算法都
                  不可能有改善空间，应在选样本时剔除。
detail            mask 内高频能量(成片) / 高频能量(底图)。1.0 = 纹理无损，
                  < 0.85 = 被抹平（糊），> 1.3 = 被过度锐化。
seam_continuity   mask 边界环带「外侧梯度均值 / 内侧梯度均值」。仅面料页。
                  1.0 = 接缝两侧纹理连续；< 0.7 = 有明显断层。
scale_ratio       成片图案周期 / 面料样图周期。需要自相关估计，暂留空（G1 补）。

样本来源
--------
    reports/samples.json，结构：
    {
      "samples": [
        {"id": "c01", "page": "color",
         "base": "reports/samples/c01/base.png",      # 原始底图（必须）
         "final": "reports/samples/c01/final.png",    # AI 成片（必须）
         "mask": "reports/samples/c01/mask.png",      # 选区掩膜（必须，白=选区）
         "target_hex": "#D8C5B4",                     # 目标色（color 页必须）
         "wall_clock_s": 95.2, "n_calls": 3,          # 运行时元数据（可选）
         "prompt_chars": 2400, "n_images": 4}
      ]
    }
    路径相对 samples.json 所在目录解析。

设计约束
--------
- 不 import server.py（避免拉起服务）；需要自动掩膜时用 --auto-mask（会 import）。
- 缺数据的列留空字符串，不填 0，不编造。
- 只读，不写任何生产代码。
"""
import argparse
import csv
import io
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["sample_id", "page", "residual", "improve", "dE_p90", "de_base_p90",
        "dL", "detail", "seam_continuity", "scale_ratio", "wall_clock_s",
        "n_calls", "prompt_chars", "n_images"]

# G1 落地判据库后自动生效；当前保持空列。不得改动 COLS 与列序。
try:
    from quality_metrics import scale_ratio as _scale_ratio
except ImportError:
    _scale_ratio = None

# ---------------------------------------------------------------- 色彩空间

def srgb_to_lab(rgb):
    """rgb: (...,3) uint8/float -> Lab (D65, CIE76 白点)。"""
    c = np.asarray(rgb, np.float32)
    if c.max() > 1.5:
        c = c / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    M = np.array([[0.4124564, 0.3575761, 0.1804375],
                  [0.2126729, 0.7151522, 0.0721750],
                  [0.0193339, 0.1191920, 0.9503041]], np.float32)
    xyz = c @ M.T
    xyz = xyz / np.array([0.95047, 1.0, 1.08883], np.float32)
    d = 6.0 / 29.0
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d ** 2) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def hex_to_lab(h):
    h = str(h).lstrip("#")
    rgb = np.array([[int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)]], np.float32)
    return srgb_to_lab(rgb)[0]


def delta_e_2000(lab1, lab2):
    """CIEDE2000，逐像素。lab1/lab2: (N,3) 或 (H,W,3)。"""
    L1, a1, b1 = lab1[..., 0], lab1[..., 1], lab1[..., 2]
    L2, a2, b2 = lab2[..., 0], lab2[..., 1], lab2[..., 2]
    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cb = (C1 + C2) / 2
    G = 0.5 * (1 - np.sqrt(Cb ** 7 / (Cb ** 7 + 25.0 ** 7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    h1p = np.where(C1p < 1e-6, 0, h1p)
    h2p = np.where(C2p < 1e-6, 0, h2p)
    dLp = L2 - L1
    dCp = C2p - C1p
    dh = h2p - h1p
    dh = np.where(np.abs(dh) <= 180, dh, np.where(dh > 180, dh - 360, dh + 360))
    dh = np.where(C1p * C2p < 1e-6, 0, dh)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh) / 2)
    Lb = (L1 + L2) / 2
    Cbp = (C1p + C2p) / 2
    hb = np.where(C1p * C2p < 1e-6, h1p + h2p,
                  np.where(np.abs(h1p - h2p) <= 180, (h1p + h2p) / 2,
                           np.where(h1p + h2p < 360, (h1p + h2p + 360) / 2,
                                    (h1p + h2p - 360) / 2)))
    T = (1 - 0.17 * np.cos(np.radians(hb - 30)) + 0.24 * np.cos(np.radians(2 * hb))
         + 0.32 * np.cos(np.radians(3 * hb + 6)) - 0.20 * np.cos(np.radians(4 * hb - 63)))
    dTh = 30 * np.exp(-(((hb - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cbp ** 7 / (Cbp ** 7 + 25.0 ** 7))
    Sl = 1 + 0.015 * (Lb - 50) ** 2 / np.sqrt(20 + (Lb - 50) ** 2)
    Sc = 1 + 0.045 * Cbp
    Sh = 1 + 0.015 * Cbp * T
    Rt = -np.sin(np.radians(2 * dTh)) * Rc
    return np.sqrt((dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2
                   + Rt * (dCp / Sc) * (dHp / Sh))


def selftest():
    """Sharma 等人的 CIEDE2000 标准测试向量，误差应 < 1e-4。"""
    cases = [
        ((50, 2.6772, -79.7751), (50, 0, -82.7485), 2.0425),
        ((50, 3.1571, -77.2803), (50, 0, -82.7485), 2.8615),
        ((50, 2.8361, -74.0200), (50, 0, -82.7485), 3.4412),
        ((50, -1.3802, -84.2814), (50, 0, -82.7485), 1.0000),
        ((50, -1.1848, -84.8006), (50, 0, -82.7485), 1.0000),
        ((50, -0.9009, -85.5211), (50, 0, -82.7485), 1.0000),
        ((50, 0, 0), (50, -1, 2), 2.3669),
        ((50, -1, 2), (50, 0, 0), 2.3669),
        ((50, 2.49, -0.001), (50, -2.49, 0.0009), 7.1792),
        ((50, 2.49, -0.001), (50, -2.49, 0.0011), 7.2195),
        ((50, 2.49, -0.001), (50, -2.49, 0.0012), 7.2195),
        ((50, -0.001, 2.49), (50, 0.0009, -2.49), 4.8045),
        ((50, 2.5, 0), (73, 25, -18), 27.1492),
        ((50, 2.5, 0), (61, -5, 29), 22.8977),
        ((50, 2.5, 0), (56, -27, -3), 31.9030),
        ((50, 2.5, 0), (58, 24, 15), 19.4535),
        ((50, 2.5, 0), (50, 3.1736, 0.5854), 1.0000),
        ((50, 2.5, 0), (50, 3.2972, 0), 1.0000),
        ((50, 2.5, 0), (50, 1.8634, 0.5757), 1.0000),
        ((50, 2.5, 0), (50, 3.2592, 0.3350), 1.0000),
        ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
        ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
        ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
        ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
        ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
        ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
        ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
        ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
        ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
        ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
    ]
    bad = 0
    for a, b, exp in cases:
        got = float(delta_e_2000(np.array(a, np.float32), np.array(b, np.float32)))
        if abs(got - exp) >= 1e-4:
            bad += 1
            print("  FAIL %s %s exp=%.4f got=%.4f" % (a, b, exp, got))
    print("ΔE2000 自检: %d/%d 通过" % (len(cases) - bad, len(cases)))
    return bad == 0

# ---------------------------------------------------------------- 图像指标

def _open_rgb(p):
    return Image.open(p).convert("RGB")


def _align(im, size):
    return im if im.size == size else im.resize(size, Image.LANCZOS)


def highfreq(gray_u8):
    """高频能量图：原图与其高斯模糊之差。口径同 _ab_quality.py。"""
    im = Image.fromarray(gray_u8)
    lo = np.asarray(im.filter(ImageFilter.GaussianBlur(2)), np.float32)
    return np.abs(np.asarray(im, np.float32) - lo)


def _ring(mask, px=3):
    """mask 边界的内外环带，返回 (inner, outer) 布尔图。"""
    m = Image.fromarray((mask * 255).astype(np.uint8))
    dil = np.asarray(m.filter(ImageFilter.MaxFilter(px * 2 + 1))) > 127
    ero = np.asarray(m.filter(ImageFilter.MinFilter(px * 2 + 1))) > 127
    inner = mask & ~ero
    outer = dil & ~mask
    return inner, outer


def metrics_color(base, final, mask, target_hex):
    """色系页：residual / dE_p90 / dL / detail。"""
    size = base.size
    b = np.asarray(_align(base, size), np.float32)
    f = np.asarray(_align(final, size), np.float32)

    lab_b = srgb_to_lab(b)
    lab_f = srgb_to_lab(f)
    lab_t = hex_to_lab(target_hex)

    de = delta_e_2000(lab_f, lab_t)
    # 明显错色的面积占比：ΔE>10 视为"肉眼一看就不是同一个色"
    # （ΔE 5~10 属于"看得出差别但仍是同一色系"，鞋面光影本身就会带来这个量级）
    residual = float((de[mask] > 10.0).mean()) if mask.any() else None
    dE_p90 = float(np.percentile(de[mask], 90)) if mask.any() else None
    # 与目标色的亮度偏差（不是与底图的变化量）：正 = 比目标色亮，0 = 亮度准
    dL = float(np.median((lab_f[..., 0] - lab_t[0])[mask])) if mask.any() else None

    # 底图自己到目标色有多远。没有这个数，residual 会把「本来就接近目标色」
    # 的样本判成好（白鞋改白、黑底改黑），C1 的 A/B 就会被假好样本带偏。
    de_b = delta_e_2000(lab_b, lab_t)
    de_base_p90 = float(np.percentile(de_b[mask], 90)) if mask.any() else None
    base_resid = float((de_b[mask] > 10.0).mean()) if mask.any() else None
    # improve = 错色面积减少了多少。>0 才算真的染对了；≈0 是白染；<0 是染坏了
    improve = (base_resid - residual) if (base_resid is not None and residual is not None) else None

    hb = highfreq(np.asarray(_align(base, size).convert("L"), np.uint8))
    hf = highfreq(np.asarray(_align(final, size).convert("L"), np.uint8))
    detail = float(hf[mask].mean() / hb[mask].mean()) if mask.any() and hb[mask].mean() > 1e-6 else None

    return {"residual": residual, "dE_p90": dE_p90, "dL": dL, "detail": detail,
            "de_base_p90": de_base_p90, "improve": improve,
            "seam_continuity": None, "scale_ratio": None}


def metrics_fabric(base, final, mask):
    """面料页：residual（差异低于噪声阈值）/ detail / seam_continuity。"""
    size = base.size
    b = np.asarray(_align(base, size), np.float32)
    f = np.asarray(_align(final, size), np.float32)

    diff = np.abs(f - b).max(axis=-1)
    # 噪声阈值：底图在 mask 内的高频能量 std 的 3 倍，下限 8
    hb = highfreq(np.asarray(_align(base, size).convert("L"), np.uint8))
    thr = max(8.0, 3.0 * float(hb[mask].std())) if mask.any() else 8.0
    residual = float((diff[mask] < thr).mean()) if mask.any() else None

    hf = highfreq(np.asarray(_align(final, size).convert("L"), np.uint8))
    detail = float(hf[mask].mean() / hb[mask].mean()) if mask.any() and hb[mask].mean() > 1e-6 else None

    # 接缝连续性：边界环带外侧梯度 / 内侧梯度
    g = np.asarray(_align(final, size).convert("L"), np.float32)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, :-1] = np.abs(np.diff(g, axis=1))
    gy[:-1, :] = np.abs(np.diff(g, axis=0))
    grad = gx + gy
    inner, outer = _ring(mask)
    seam = None
    if inner.any() and outer.any():
        gi, go = grad[inner].mean(), grad[outer].mean()
        seam = float(go / gi) if gi > 1e-6 else None

    return {"residual": residual, "dE_p90": None, "dL": None, "detail": detail,
            "seam_continuity": seam, "scale_ratio": None}

# ---------------------------------------------------------------- 样本与主流程

def load_samples(path, page, limit):
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    root = os.path.dirname(os.path.abspath(path))
    out = []
    for s in doc.get("samples", []):
        if page != "all" and s.get("page") != page:
            continue
        p = dict(s)
        for k in ("base", "final", "mask"):
            if p.get(k):
                p[k] = p[k] if os.path.isabs(p[k]) else os.path.normpath(os.path.join(root, p[k]))
        out.append(p)
    return out[:limit] if limit else out


def evaluate(s):
    base = _open_rgb(s["base"])
    final = _open_rgb(s["final"])
    if s.get("mask"):
        mask = np.asarray(_align(Image.open(s["mask"]).convert("L"), base.size)) > 127
    else:
        raise SystemExit("样本 %s 缺 mask" % s["id"])

    if s["page"] == "color":
        if not s.get("target_hex"):
            raise SystemExit("色系样本 %s 缺 target_hex" % s["id"])
        m = metrics_color(base, final, mask, s["target_hex"])
    else:
        m = metrics_fabric(base, final, mask)

    row = {"sample_id": s["id"], "page": s["page"]}
    for k in ("residual", "improve", "dE_p90", "de_base_p90", "dL", "detail",
              "seam_continuity", "scale_ratio"):
        v = m.get(k)
        row[k] = "" if v is None else round(v, 4)
    # scale_ratio 挂钩：G1 的 quality_metrics 就绪后，面料样本按 pack 找 swatch 回填。
    # 缺包 / 缺 swatch / 判据异常一律留空字符串，不填 0、不编造。
    if (_scale_ratio is not None and s["page"] == "fabric" and s.get("pack")):
        swatch_path = os.path.join(HERE, "material_kb", "pbr", s["pack"], "albedo.png")
        if os.path.isfile(swatch_path):
            try:
                sr = _scale_ratio(final, _open_rgb(swatch_path), mask,
                                  expect_scale=float(s.get("expect_scale", 1.0)))
                if sr is not None and np.isfinite(sr):
                    row["scale_ratio"] = round(float(sr), 4)
            except Exception:                                    # noqa: BLE001
                pass                                             # 判据异常不打断基线

    for k in ("wall_clock_s", "n_calls", "prompt_chars", "n_images"):
        v = s.get(k)
        row[k] = "" if v is None else v
    return row


def fmt(v):
    if v is None or v == "":
        return "  -  "
    return "%6.3f" % v if isinstance(v, float) else "%5s" % v


def print_baseline(out_rows, base_path):
    with open(base_path, encoding="utf-8") as fh:
        base_rows = list(csv.DictReader(fh))
    print("\n=== 与基线对比（中位数）===")
    print("%-16s %10s %10s %10s" % ("指标", "基线", "本次", "变化"))
    for k in ("residual", "dE_p90", "dL", "detail", "seam_continuity"):
        def med(rows):
            vs = []
            for r in rows:
                v = r.get(k)
                if v not in (None, ""):
                    try:
                        vs.append(float(v))
                    except ValueError:
                        pass
            return float(np.median(vs)) if vs else None
        a, b = med(base_rows), med(out_rows)
        delta = ("%+.3f" % (b - a)) if (a is not None and b is not None) else "-"
        print("%-16s %10s %10s %10s" % (k, fmt(a), fmt(b), delta))


def main(argv=None):
    ap = argparse.ArgumentParser(description="批量基准标尺 (G0)")
    ap.add_argument("--page", default="all", choices=["color", "fabric", "all"])
    ap.add_argument("--samples", type=int, default=0, help="最多取前 N 个样本，0=全部")
    ap.add_argument("--baseline", default=None, help="与既有 baseline.csv 对比中位数")
    ap.add_argument("--out", default=None, help="输出 CSV 路径")
    ap.add_argument("--manifest", default=os.path.join(HERE, "reports", "samples.json"))
    ap.add_argument("--list", action="store_true", help="只列样本")
    ap.add_argument("--selftest", action="store_true", help="ΔE2000 自检")
    a = ap.parse_args(argv)

    if a.selftest:
        return 0 if selftest() else 1

    if not os.path.exists(a.manifest):
        print("找不到样本清单: %s" % a.manifest)
        print("先建 reports/samples.json（结构见本文件 docstring）")
        return 2

    samples = load_samples(a.manifest, a.page, a.samples)
    if not samples:
        print("清单里没有匹配 page=%s 的样本" % a.page)
        return 2

    if a.list:
        for s in samples:
            print("%-10s %-7s %s" % (s["id"], s["page"], s.get("target_hex", "-")))
        return 0

    rows = []
    for s in samples:
        try:
            rows.append(evaluate(s))
            print("  ✓ %-10s %s" % (s["id"], s["page"]))
        except Exception as e:                                   # noqa: BLE001
            print("  ✗ %-10s %s: %s" % (s["id"], s["page"], e))

    if not rows:
        print("没有样本计算成功")
        return 3

    out = a.out or os.path.join(HERE, "reports", "baseline.csv")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)

    print("\n已写入 %s（%d 行）" % (out, len(rows)))
    if a.baseline:
        print_baseline(rows, a.baseline)
    return 0


if __name__ == "__main__":
    sys.exit(main())
