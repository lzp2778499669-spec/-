"""tests/test_pattern_phase1.py — 图案替换一期改造回归测试（T1–T5）

对应《图案替换改造报告-2026-12-07》第五节验收口径：
- T1 单图落点：透明 PNG 的 motif 质心与期望偏差 < 4px
- T2 motif 外不变：选区外像素差 = 0；选区内 motif 外像素差 < 2/255
- T3 透明度：opacity=0.4 成片混合误差 < 1.5/255
- T4 满底 JPG 不回退：mode 仍 repeat，施工单含 TILING 不含 DECAL
- T5 白底不铺满：送图 swatch 背景为中灰(128) 而非 255

T1–T3 直接调 render_pattern_regions / pattern_post_recompose，不起服务。
"""

from __future__ import annotations

import io
import os
import sys

import numpy as np
from PIL import Image

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_PROJ, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import pattern_render as pr
import pattern_bridge  # noqa: F401
import gen_api


# --------------------------------------------------------------------------
# 测试夹具
# --------------------------------------------------------------------------
def _gray_shoe(w: int = 1200, h: int = 1200) -> Image.Image:
    """灰底鞋面模拟图：均匀中灰，便于量 motif 落点。"""
    return Image.fromarray(np.full((h, w, 3), 128, dtype=np.uint8), "RGB")


def _ellipse_mask(w: int, h: int, box, solid: float = 1.0) -> Image.Image:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    rx, ry = (x1 - x0) / 2.0, (y1 - y0) / 2.0
    yy, xx = np.mgrid[0:h, 0:w]
    inside = (((xx - cx) / max(1, rx)) ** 2 + ((yy - cy) / max(1, ry)) ** 2) <= 1.0
    return Image.fromarray((inside * 255 * solid).astype(np.uint8), "L")


def _transparent_disc(size: int = 400, color=(240, 30, 30)) -> Image.Image:
    """中心实心圆、四周透明的 PNG（透明像素 64% > 8%，应判 single）。"""
    yy, xx = np.mgrid[0:size, 0:size]
    disc = ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) < (size * 0.4) ** 2
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0] = np.where(disc, color[0], 0)
    arr[..., 1] = np.where(disc, color[1], 0)
    arr[..., 2] = np.where(disc, color[2], 0)
    arr[..., 3] = np.where(disc, 255, 0)
    return Image.fromarray(arr, "RGBA")


def _group(mask, pattern, spec, mat_class="natural_leather"):
    return {
        "mask": mask, "pattern": pattern, "pattern_spec": spec,
        "mat_class": mat_class, "sub_type": "",
    }


# --------------------------------------------------------------------------
# T1 单图落点：motif 质心与锚点偏差 < 4px
# --------------------------------------------------------------------------
def test_t1_single_motif_centroid():
    base = _gray_shoe(600, 600)
    mask = _ellipse_mask(600, 600, (150, 100, 450, 500))
    pat = _transparent_disc(200)
    # 图案绘制宽 = 200*scale = 180px，中心对齐 bbox 中心 (300,300)
    spec = {"cx_norm": 0.0, "cy_norm": 0.0, "scale": 0.9, "rot": 0.0,
            "tile_mode": "single", "opacity": 1.0}
    g = _group(mask, pat, spec)
    out, masks = pr.render_pattern_regions(base, [g], return_masks=True)

    mm = np.asarray(masks[0], dtype=np.float32)
    ys, xs = np.nonzero(mm > 0.5)
    assert len(xs) > 100, "motif mask 不应为空"
    cx, cy = float(xs.mean()), float(ys.mean())
    # 期望：bbox 中心 (300, 300)
    assert abs(cx - 300) < 4, f"motif 质心 x 偏差 {abs(cx-300):.1f}px"
    assert abs(cy - 300) < 4, f"motif 质心 y 偏差 {abs(cy-300):.1f}px"


# --------------------------------------------------------------------------
# T2 motif 外不变：选区外差 = 0；选区内 motif 外 < 2/255
# --------------------------------------------------------------------------
def test_t2_outside_motif_unchanged():
    base = _gray_shoe(600, 600)
    mask = _ellipse_mask(600, 600, (150, 100, 450, 500))
    pat = _transparent_disc(200)
    spec = {"cx_norm": 0.0, "cy_norm": 0.0, "scale": 0.9, "rot": 0.0,
            "tile_mode": "single", "opacity": 1.0}
    out, masks = pr.render_pattern_regions(base, [_group(mask, pat, spec)], return_masks=True)

    a = np.asarray(out, dtype=np.float32)
    b = np.asarray(base, dtype=np.float32)
    mm = np.asarray(masks[0], dtype=np.float32) / 255.0
    gm = np.asarray(mask, dtype=np.float32) / 255.0

    # 选区外：必须完全一致
    outside = gm < 0.01
    diff_out = float(np.abs(a - b)[outside].max()) if outside.any() else 0.0
    assert diff_out == 0.0, f"选区外被改动，最大差 {diff_out}"

    # 选区内、motif 外（有效权重 < 0.01）
    inner_nonmotif = (gm > 0.5) & (mm < 0.01)
    if inner_nonmotif.any():
        diff_in = float(np.abs(a - b)[inner_nonmotif].mean())
        assert diff_in < 2.0, f"motif 外像素差 {diff_in:.2f}/255"


# --------------------------------------------------------------------------
# T3 透明度：opacity=0.4 的线性混合误差 < 1.5/255
# --------------------------------------------------------------------------
def test_t3_opacity_linear_blend():
    base = Image.fromarray(np.full((256, 256, 3), 100, dtype=np.uint8), "RGB")
    union = Image.fromarray(np.full((256, 256), 255, dtype=np.uint8), "L")
    motif = Image.fromarray(np.full((256, 256), 255, dtype=np.uint8), "L")
    ai = Image.fromarray(np.full((256, 256, 3), 200, dtype=np.uint8), "RGB")

    out = pr.pattern_post_recompose(base, base, ai, union,
                                    motif_mask=motif, opacity=0.4,
                                    detail_reinject=0.0)
    o = np.asarray(out, dtype=np.float32)
    # 期望：线性空间下 100 (sRGB) 与 200 (sRGB) 按 0.4 混合
    b_lin = pr._srgb01_to_linear(np.asarray(base, dtype=np.float32) / 255.0)
    a_lin = pr._srgb01_to_linear(np.asarray(ai, dtype=np.float32) / 255.0)
    exp = pr._linear_to_srgb01(b_lin * 0.6 + a_lin * 0.4) * 255.0
    err = float(np.abs(o - exp).mean())
    assert err < 1.5, f"opacity 混合误差 {err:.2f}/255"


# --------------------------------------------------------------------------
# T4 满底 JPG 不回退：施工单写 TILING、不写 DECAL
# --------------------------------------------------------------------------
def test_t4_opaque_jpg_stays_repeat():
    import server

    base = _gray_shoe(600, 600)
    mask = _ellipse_mask(600, 600, (150, 150, 450, 450))
    opaque = Image.fromarray(np.full((100, 100, 3), 180, dtype=np.uint8), "RGB")
    buf = io.BytesIO()
    opaque.save(buf, format="JPEG", quality=92)
    b64 = "data:image/jpeg;base64," + __import__("base64").b64encode(buf.getvalue()).decode()

    g = {
        "name": "满底图案", "fabric": b64, "polys": [],
        "mask": np.asarray(mask, dtype=np.float32) / 255.0,
        "scale": 2.0, "ox": 250.0, "oy": 250.0, "rot": 0.0,
        "opacity": 1.0, "bright": 1.0, "mode": "repeat",
        "has_alpha": False, "pattern_wh": [100, 100],
    }
    order = server._pattern_build_order(base, [g], [2], mask_map=[3], anchor_map=[4])
    assert "TILING" in order, "满底 JPG 施工单应含 TILING"
    assert "DECAL" not in order, "满底 JPG 施工单不应出现 DECAL"
    assert "TRANSPARENT artwork" not in order


# --------------------------------------------------------------------------
# T5 白底不铺满：透明 PNG 经 _inline_part 合成到中灰(128)
# --------------------------------------------------------------------------
def test_t5_alpha_bg_neutral_gray():
    pat = _transparent_disc(120)
    part = gen_api._inline_part(pat, keep_alpha_bg=gen_api.PATTERN_ALPHA_BG)
    import base64 as _b64
    raw = _b64.b64decode(part["inlineData"]["data"])
    im = Image.open(io.BytesIO(raw)).convert("RGB")
    corner = np.asarray(im)[0, 0]
    # 角落透明区应被压成中灰，而非纯白/纯黑
    assert all(abs(int(c) - 128) <= 4 for c in corner), \
        f"透明区底色 {corner.tolist()}，期望中灰(128)"
    center = np.asarray(im)[im.height // 2, im.width // 2]
    assert int(center[0]) > 200, "中心红色 motif 应保留"

    # 默认 None 时（面料/色系）仍走 convert('RGB')，透明区被压成黑，行为不变
    part0 = gen_api._inline_part(pat)
    im0 = Image.open(io.BytesIO(_b64.b64decode(part0["inlineData"]["data"]))).convert("RGB")
    assert all(int(c) < 8 for c in np.asarray(im0)[0, 0]), "默认路径应保持原行为"
