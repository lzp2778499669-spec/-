#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G1 判据库自测：quality_metrics.py。

跑法：
    /c/Users/LINZHANPENG/AppData/Local/Programs/Python/Python311/python tests/test_g1_metrics.py

只用 numpy + Pillow 造合成图，不依赖任何样本、网络或服务。
"""
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import quality_metrics as Q  # noqa: E402

PASS = []
FAIL = []


def check(name, cond, detail=""):
    line = ("  ✓ " if cond else "  ✗ ") + name + (("  " + detail) if detail else "")
    print(line)
    (PASS if cond else FAIL).append(name)


def finite(x):
    return bool(np.isfinite(float(x)))


def solid(size, rgb):
    return Image.new("RGB", size, tuple(int(v) for v in rgb))


def stripe(n, period):
    row = ((np.arange(n) // (period // 2)) % 2 * 200 + 30).astype(np.uint8)
    return Image.fromarray(np.stack([np.tile(row, (n, 1))] * 3, -1), "RGB")


# ---------------------------------------------------------------- [1] ΔE2000

def test_delta_e():
    print("\n[1] ΔE2000 34 组权威向量")
    n_ok, n_all, max_err = Q.delta_e_selftest()
    print("%d/%d deltaE2000 passed" % (n_ok, n_all))
    check("34 组全过，最大误差 < 1e-4",
          n_ok == 34 and n_all == 34 and max_err < 1e-4, "max_err=%.2e" % max_err)

    rgb = np.array([120, 80, 60], np.float64)
    lab = Q.rgb_to_lab(rgb)
    check("全同色标量 dE=0", abs(float(Q.delta_e_2000(lab, lab))) < 1e-12)
    grid = np.tile(rgb, (8, 8, 1))
    de = Q.delta_e_2000(Q.rgb_to_lab(grid), Q.rgb_to_lab(grid))
    check("全同色图像 dE=0", bool(np.all(de < 1e-12)))


# ---------------------------------------------------------------- [2] 掩膜边界

def test_mask_edges():
    print("\n[2] 空 mask / 单像素 mask / 96 过渡环")
    im = solid((32, 32), (100, 110, 120))
    empty = np.zeros((32, 32), np.uint8)
    raised = False
    try:
        Q.residual_rate(im, im, empty, "#808080")
    except ValueError as e:
        raised = str(e) == "empty mask"
    check("空 mask 抛 ValueError('empty mask')", raised)
    raised = False
    try:
        Q.scale_ratio(im, im, empty, 1.0)
    except ValueError as e:
        raised = str(e) == "empty mask"
    check("scale_ratio 空 mask 同样抛错", raised)

    one = np.zeros((32, 32), np.uint8)
    one[10, 10] = 255
    vals = {
        "residual": Q.residual_rate(im, im, one, (100, 110, 120)),
        "legacy": Q.residual_legacy(im, im, one, "#646E78"),
        "dE_p90": Q.de_p90(im, one, "#646E78"),
        "dL": Q.delta_l(im, one, "#646E78"),
        "detail": Q.detail_ratio(im, im, one),
        "seam": Q.seam_continuity(im, one),
        "boundary": Q.boundary_step_score(im, im, one),
        "scale": Q.scale_ratio(im, im, one, 1.0),
    }
    check("单像素 mask 八项指标不崩且均有限", all(finite(v) for v in vals.values()),
          "scale=%.3f" % vals["scale"])

    # 双层掩膜：中心 255，外围 96 宽过渡环取值 100（<200）
    size = 256
    mask = np.zeros((size, size), np.uint8)
    mask[80:176, 80:176] = 255
    mask[8:248, 8:248] = np.where(mask[8:248, 8:248] == 0, 100, mask[8:248, 8:248])
    out = solid((size, size), (128, 128, 128))
    base = solid((size, size), (20, 30, 40))
    r = Q.residual_rate(out, base, mask, "#808080")
    check("96 过渡环不计入主指标", r < 0.01, "residual=%.4f" % r)
    ring_only = np.where(mask == 100, 100, 0).astype(np.uint8)
    raised = False
    try:
        Q.de_p90(out, ring_only, "#808080")
    except ValueError:
        raised = True
    check("只有过渡环时 core 为空", raised)


# ---------------------------------------------------------------- [3] 硬边

def test_boundary_step():
    print("\n[3] 硬切边 vs 平滑边")
    n = 128
    g = np.linspace(10, 190, n)[:, None].repeat(n, 1)
    base = Image.fromarray(np.repeat(np.clip(g, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2))
    mask = np.zeros((n, n), np.uint8)
    mask[32:96, 32:96] = 255
    core = mask >= 200
    hard = Image.fromarray(np.repeat(np.clip(g + 50 * core, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2))
    w = Q._box_blur(core.astype(float), 20)          # 41px 平滑过渡
    soft = Image.fromarray(np.repeat(np.clip(g + 50 * w, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2))
    sh = Q.boundary_step_score(hard, base, mask, 6)
    ss = Q.boundary_step_score(soft, base, mask, 6)
    print("  hard=%.3f  soft=%.3f" % (sh, ss))
    check("硬切边 boundary_step > 平滑边", sh > ss, "%.3f > %.3f" % (sh, ss))
    check("硬切边 > 1.8 判硬边", sh > 1.8, "%.3f" % sh)
    check("平滑边 <= 1.8", ss <= 1.8, "%.3f" % ss)


# ---------------------------------------------------------------- [4] 尺度

def test_scale():
    print("\n[4] 合成条纹 scale_ratio")
    swatch = stripe(128, 16)                         # 周期 16px
    out = stripe(256, 32)                            # 放大 2x -> 周期 32px
    mask = np.full((256, 256), 255, np.uint8)
    got = Q.scale_ratio(out, swatch, mask, expect_scale=1.0)
    want = 2.0
    print("  scale_ratio=%.4f want=%.4f" % (got, want))
    check("合成条纹 scale_ratio 误差 < 0.1", abs(got - want) < 0.1, "got=%.4f" % got)
    check("expect_scale=2 时归一到 1", abs(Q.scale_ratio(out, swatch, mask, 2.0) - 1.0) < 0.1)
    flat = solid((256, 256), (128, 128, 128))
    check("无主峰返回 1.0", abs(Q.scale_ratio(flat, swatch, mask, 1.0) - 1.0) < 1e-9)


# ---------------------------------------------------------------- [5] 两种残余口径

def test_residual_definitions():
    print("\n[5] residual_rate vs residual_legacy")
    mask = np.full((64, 64), 255, np.uint8)

    # c02 型：底图与原色接近，成片只部分朝目标移动（移动 35%）
    base02 = np.array([156, 112, 96], np.float64)
    tgt02 = np.array([156, 82, 70], np.float64)
    out02 = solid((64, 64), base02 + 0.35 * (tgt02 - base02))
    r02 = Q.residual_rate(out02, solid((64, 64), base02), mask, tgt02)
    l02 = Q.residual_legacy(out02, solid((64, 64), base02), mask, tgt02)
    print("  c02: residual_rate=%.3f  residual_legacy=%.3f" % (r02, l02))
    check("c02 新口径判定已染色、旧口径误判残余", r02 < 0.05 and l02 > 0.95)

    # c12 型：底图本就接近目标色，成片未改
    base12 = np.array([150, 150, 150], np.float64)
    tgt12 = "#8E8E8E"
    out12 = solid((64, 64), base12)
    r12 = Q.residual_rate(out12, out12, mask, tgt12)
    l12 = Q.residual_legacy(out12, out12, mask, tgt12)
    print("  c12: residual_rate=%.3f  residual_legacy=%.3f" % (r12, l12))
    check("c12 新口径判定命中、旧口径误判残余", r12 < 0.05 and l12 > 0.95)

    dark = solid((64, 64), (10, 20, 30))
    r_bad = Q.residual_rate(dark, out12, mask, tgt12)
    check("真错色 residual_rate 高", r_bad > 0.95, "%.3f" % r_bad)
    check("residual 两口径确实不同", r02 != l02 and r12 != l12)


# ---------------------------------------------------------------- [6] 判定入口

def test_judges():
    print("\n[6] judge_color / judge_fabric")
    rng = np.random.default_rng(7)
    noise = rng.integers(110, 145, (64, 64, 1)).repeat(3, axis=2).astype(np.uint8)
    tex = Image.fromarray(noise)
    mask = np.full((64, 64), 255, np.uint8)

    a = Q.judge_color(tex, tex, mask, "#808080")
    b = Q.judge_color(tex, tex, mask, "#808080",
                      baseline={"residual": 0.5, "dE_p90": 40.0})
    print("  absolute mode=%s ok=%s ; relative mode=%s ok=%s"
          % (a["mode"], a["ok"], b["mode"], b["ok"]))
    check("judge_color 无 baseline 标 absolute", a["mode"] == "absolute")
    check("judge_color 有 baseline 标 relative", b["mode"] == "relative")
    check("judge_color 阈值内 ok=True", a["ok"] and b["ok"])
    want_keys = {"residual", "dE_p90", "dL", "detail", "boundary_step", "ok", "mode"}
    check("judge_color 返回体字段固定", set(a) == want_keys, str(sorted(a)))

    fabric = stripe(128, 16)
    fmask = np.zeros((128, 128), np.uint8)
    fmask[16:112, 16:112] = 255
    f = Q.judge_fabric(fabric, fabric, stripe(128, 16), fmask, 1.0)
    print("  fabric detail=%.3f seam=%.3f scale=%.3f step=%.3f ok=%s"
          % (f["detail"], f["seam_continuity"], f["scale_ratio"], f["boundary_step"], f["ok"]))
    check("同纹面料 ok=True", f["ok"] is True)
    check("judge_fabric 返回体字段固定",
          set(f) == {"detail", "seam_continuity", "scale_ratio", "boundary_step", "ok", "mode"})
    fr = Q.judge_fabric(fabric, fabric, stripe(128, 16), fmask, 2.0,
                        baseline={"detail": 1.0, "seam_continuity": 0.5})
    check("judge_fabric baseline 标 relative", fr["mode"] == "relative")
    check("尺度不符 ok=False", fr["ok"] is False)
    check("所有数值指标有限",
          all(finite(v) for d in (a, b, f, fr) for k, v in d.items() if k not in ("mode", "ok")))


def test_seam_lp():
    """seam 验收口径：raw band=12 会被纹理高频拉低，低通口径应基本免疫。"""
    import numpy as _np
    rng = _np.random.default_rng(7)
    mask = _np.zeros((160, 160), _np.uint8)
    mask[40:120, 40:120] = 255

    # 干净的斜条纹（内外方向分布一致）
    yy, xx = _np.mgrid[0:160, 0:160]
    base = ((_np.sin((xx + yy) / 4.0) * 0.5 + 0.5) * 200 + 20).astype(_np.uint8)
    rgb = _np.stack([base] * 3, -1)

    # 同名纹理但叠加凹凸高频（模拟 W2 的 PBR 注入）
    noise = rng.normal(0, 26, base.shape)
    relief = _np.clip(base.astype(_np.float64) + noise, 0, 255).astype(_np.uint8)
    rgb_r = _np.stack([relief] * 3, -1)

    raw0 = Q.seam_continuity(rgb, mask, 12)
    raw1 = Q.seam_continuity(rgb_r, mask, 12)
    lp0 = Q.seam_continuity_lp(rgb, mask, 12, 2.0)
    lp1 = Q.seam_continuity_lp(rgb_r, mask, 12, 2.0)
    print("  raw %.3f -> %.3f (Δ%+.3f) ; lp %.3f -> %.3f (Δ%+.3f)"
          % (raw0, raw1, raw1 - raw0, lp0, lp1, lp1 - lp0))
    check("seam_continuity_lp 数值有界", -1.0 <= lp1 <= 1.0, "%.3f" % lp1)
    check("低通口径对凹凸高频更稳健", abs(lp1 - lp0) < abs(raw1 - raw0),
          "lp Δ%.3f vs raw Δ%.3f" % (abs(lp1 - lp0), abs(raw1 - raw0)))
    check("低通口径接受 PIL 掩码",
          finite(Q.seam_continuity_lp(Image.fromarray(rgb), Image.fromarray(mask), 8, 2.0)))


def test_detail_scales():
    """双尺度：加颗粒 → fine 涨；抹结构 → coarse 掉。防「尺度盲」回归。

    结构用 2px 细缝线模拟（真实缝线/裁片轮廓的量级），不用长周期正弦——
    长周期在 ÷4 之后会被模糊吃掉，测不出结构损失。
    """
    import numpy as _np
    rng = _np.random.default_rng(11)
    mask = _np.full((200, 300), 255, _np.uint8)

    grain = rng.normal(0, 8, (200, 300))
    flat = np.clip(120 + grain, 0, 255)
    with_lines = flat.copy()
    for x in (60, 120, 180, 240):          # 2px 缝线
        with_lines[:, x:x + 2] = 210
    for y in (50, 150):                    # 横向裁片边
        with_lines[y:y + 2, :] = 210

    def rgb(a):
        return _np.stack([a.astype(_np.uint8)] * 3, -1)

    base, no_lines, more_grain = rgb(with_lines), rgb(flat), rgb(np.clip(with_lines + rng.normal(0, 12, with_lines.shape), 0, 255))

    f_g, c_g = Q.detail_scales(more_grain, base, mask, 4)   # 只加颗粒
    f_l, c_l = Q.detail_scales(no_lines, base, mask, 4)     # 只抹结构

    print("  加颗粒 fine=%.3f coarse=%.3f ; 抹结构 fine=%.3f coarse=%.3f"
          % (f_g, c_g, f_l, c_l))
    check("同图 ratio≈1", abs(Q.detail_scales(base, base, mask, 4)[0] - 1.0) < 0.02)
    check("加细颗粒 fine 明显上升", f_g > 1.15, "fine=%.3f" % f_g)
    check("抹掉细缝线 coarse 明显下降", c_l < 0.8, "coarse=%.3f" % c_l)
    check("抹结构时 coarse 掉得比 fine 狠", c_l < f_l, "coarse=%.3f fine=%.3f" % (c_l, f_l))
    check("双尺度返回值有限", finite(f_g) and finite(c_g) and finite(f_l) and finite(c_l))


def test_pick_relief_gain():
    """选档规则：结构掉超容差就不注入；颗粒涨且结构守住才放行。"""
    import numpy as _np
    rng = _np.random.default_rng(23)
    mask = _np.full((180, 240), 255, _np.uint8)

    grain = rng.normal(0, 6, (180, 240))
    raw = np.clip(120 + grain, 0, 255)
    for x in (50, 100, 150):                     # 缝线（结构）
        raw[:, x:x + 2] = 205

    def rgb(a):
        return _np.stack([a.astype(_np.uint8)] * 3, -1)

    raw_im = Image.fromarray(rgb(raw))
    base_im = raw_im

    # 好候选：加颗粒、缝线保留（结构不降）
    good = np.clip(raw + rng.normal(0, 10, raw.shape), 0, 255)
    for x in (50, 100, 150):
        good[:, x:x + 2] = 205
    # 坏候选：缝线被抹平、只留颗粒（fine 会上涨，但 coarse 该垮）
    bad = _np.clip(120 + rng.normal(0, 12, raw.shape), 0, 255).astype(_np.uint8)

    g1 = Q.pick_relief_gain(raw_im, {1.0: Image.fromarray(rgb(good))}, base_im, mask)
    g2 = Q.pick_relief_gain(raw_im, {1.0: Image.fromarray(bad)}, base_im, mask)
    g3 = Q.pick_relief_gain(raw_im, {0.0: raw_im}, base_im, mask)
    g4 = Q.pick_relief_gain(raw_im, {0.5: Image.fromarray(bad),
                                     1.0: Image.fromarray(rgb(good))}, base_im, mask)
    print("  好候选=%.2f 坏候选=%.2f 只有0档=%.2f 混合=%.2f" % (g1, g2, g3, g4))
    check("颗粒涨且结构守住 → 放行", g1 > 0.0, "gain=%.2f" % g1)
    check("结构被抹平 → 拒绝注入", g2 == 0.0, "gain=%.2f" % g2)
    check("无候选可用 → 0", g3 == 0.0)
    check("混合候选取合格的最大档", g4 in (0.5, 1.0), "gain=%.2f" % g4)


def main():
    test_delta_e()
    test_mask_edges()
    test_boundary_step()
    test_scale()
    test_residual_definitions()
    test_judges()
    test_seam_lp()
    test_detail_scales()
    test_pick_relief_gain()
    print("\n通过 %d 条" % len(PASS))
    if FAIL:
        print("失败 %d 条: %s" % (len(FAIL), FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
