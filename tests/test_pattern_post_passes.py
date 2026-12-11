"""tests/test_pattern_post_passes.py — 图案页后处理隔离回归

对应 2026-12-08 反馈「图案替换生成后结构不清晰、图案形变、鞋头变密」：
- P1 图案页漏画补齐必须用图案引擎渲染源（fill_src），不能再跑面料
       render_local 的第二套平铺语义；
- P2 贴花（透明图元）组不参与漏画补齐，否则图元间隙会被填满；
- P3 图案页默认跳过面料材质物理 / PBR 纹理，避免把印花当织物二次重打光。
"""

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_PROJ, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import server  # noqa: E402


def _solid(size, rgb):
    return Image.fromarray(
        np.full((size, size, 3), rgb, dtype=np.uint8), "RGB")


def _group(mask_arr):
    return {
        "name": "pattern-region",
        "mask": mask_arr.astype(bool),
        "polys": [],
        "scale": 1.0, "ox": 0.0, "oy": 0.0, "rot": 0.0,
        "opacity": 1.0, "bright": 1.0, "mode": "repeat",
        "has_alpha": False, "pattern_wh": [128, 128],
    }


def test_p1_coverage_fill_uses_pattern_source():
    n = 160
    base = _solid(n, (120, 120, 120))
    # 成片：上半已换（红），下半仍是原图（=漏画）
    out_arr = np.full((n, n, 3), 120, dtype=np.uint8)
    out_arr[: n // 2] = (200, 40, 40)
    out = Image.fromarray(out_arr, "RGB")
    mask = np.ones((n, n), dtype=np.float32)
    # 图案引擎渲染源：整张绿色（如果走 render_local 语义就拿到别的结果）
    fill_src = _solid(n, (20, 180, 20))

    res, meta = server._fill_uncovered(
        out, base, [_group(mask)], {"coverage_fill_align": False},
        fill_src=fill_src)

    assert meta.get("enabled"), "应触发漏画补齐"
    a = np.asarray(res).astype(np.int16)[int(n * 0.7):, :]
    # 下半应来自 fill_src：绿色通道明显高于红/蓝
    assert a[..., 1].mean() > a[..., 0].mean() + 30
    assert a[..., 1].mean() > a[..., 2].mean() + 30


def test_p2_decal_group_skips_coverage_fill():
    n = 120
    base = _solid(n, (120, 120, 120))
    out = base.copy()
    g = _group(np.ones((n, n), dtype=np.float32))
    g["_pat_single"] = True
    res, meta = server._fill_uncovered(
        out, base, [g], {"coverage_fill_align": False},
        fill_src=_solid(n, (20, 180, 20)))
    assert not meta.get("enabled"), "贴花组不应被漏画补齐"
    assert np.asarray(res).tolist() == np.asarray(base).tolist()


def test_p3_pattern_skips_fabric_physics_by_default():
    d = server._PATTERN_SWITCH_DEFAULTS
    assert d.get("pattern_skip_material_physics") is True
    assert d.get("pattern_skip_pbr") is True
    assert d.get("pattern_coverage_fill_src") is True


def test_p4_layout_draft_has_no_shoe_and_no_bleed():
    """布局草案只能是「图案 + 中性灰」，绝不能带鞋面像素。

    用户 2026-12-08 口径：图案页不送「已铺好的参考答案」，只送原图 + 选区
    调整后的图案 + 数值 + 小样 + 蒙版。布局草案就是这份「调整后的图案」，
    它一旦混进鞋面颜色/光影，模型又会照抄成平面贴纸。
    """
    n = 240
    base = _solid(n, (200, 30, 30))          # 红鞋：任何红像素泄漏都说明带了原图
    mask = np.zeros((n, n), dtype=np.float32)
    mask[60:180, 60:180] = 1.0
    g = _group(mask)
    g["pattern"] = Image.fromarray(
        np.full((64, 64, 3), (20, 40, 220), dtype=np.uint8), "RGB")
    g["mode"] = "repeat"

    lay = server._pattern_layout_image(base, g, mask)
    assert lay is not None, "布局草案应能生成"
    a = np.asarray(lay.convert("RGB")).astype(np.int16)

    # 选区外 = 中性灰 128（不是原鞋的红，也不是白/黑）
    assert abs(int(a[5, 5].mean()) - 128) <= 2, f"角落应为中性灰，实际 {a[5, 5]}"
    # 全图不得出现原鞋的红通道高位（红=原图泄漏）
    assert int(a[..., 0].max()) < 150, "布局草案泄漏了原鞋像素"
    # 选区内应有图案的蓝，而不是灰
    inner = a[100:140, 100:140].reshape(-1, 3).mean(axis=0)
    assert inner[2] > inner[0] + 60, f"选区内应为图案色，实际 {inner}"
