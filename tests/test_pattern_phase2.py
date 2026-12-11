"""tests/test_pattern_phase2.py — 图案替换二期改造单元测试

对应《图案替换改造报告-2026-12-07》第六节：
- 线性空间着色（spec["linear"]）
- asin 圆柱包裹（spec["cyl_wrap"]）
- 旧印花压平（flatten_existing_print）
- 开关默认关，行为与改造前一致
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

import pattern_render as pr
import pattern_bridge


def _base(w: int = 400, h: int = 400) -> Image.Image:
    return Image.fromarray(np.full((h, w, 3), 128, dtype=np.uint8), "RGB")


def _pat(size: int = 100) -> Image.Image:
    yy, xx = np.mgrid[0:size, 0:size]
    disc = ((xx - size / 2) ** 2 + (yy - size / 2) ** 2) < (size * 0.4) ** 2
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    arr[..., 0] = np.where(disc, 220, 0)
    arr[..., 1] = np.where(disc, 40, 0)
    arr[..., 2] = np.where(disc, 40, 0)
    arr[..., 3] = np.where(disc, 255, 0)
    return Image.fromarray(arr, "RGBA")


def _group(spec):
    mask = Image.fromarray(np.full((400, 400), 255, dtype=np.uint8), "L")
    return {"mask": mask, "pattern": _pat(), "pattern_spec": spec,
            "mat_class": "natural_leather", "sub_type": ""}


def test_linear_mode_runs_and_differs():
    spec = {"cx_norm": 0.0, "cy_norm": 0.0, "scale": 0.6, "rot": 0.0,
            "tile_mode": "single", "opacity": 1.0}
    out0 = pr.render_pattern_regions(_base(), [_group(dict(spec, linear=False))],
                                     use_cache=False)
    out1 = pr.render_pattern_regions(_base(), [_group(dict(spec, linear=True))],
                                     use_cache=False)
    assert out0.size == out1.size == (400, 400)
    d = float(np.abs(np.asarray(out0, dtype=np.float32) -
                     np.asarray(out1, dtype=np.float32)).mean())
    assert d > 0.03, f"线性模式应产生可见差异，实测 {d:.3f}"


def test_cyl_wrap_changes_geometry():
    spec = {"cx_norm": 0.0, "cy_norm": 0.0, "scale": 0.6, "rot": 0.0,
            "tile_mode": "single", "opacity": 1.0}
    out0 = pr.render_pattern_regions(_base(), [_group(dict(spec))], use_cache=False)
    out1 = pr.render_pattern_regions(
        _base(), [_group(dict(spec, cyl_wrap=True, cyl_wrap_k=0.8))], use_cache=False)
    d = float(np.abs(np.asarray(out0, dtype=np.float32) -
                     np.asarray(out1, dtype=np.float32)).mean())
    assert d > 0.5, f"圆柱包裹应改变采样几何，实测 {d:.3f}"


def test_flatten_existing_print():
    # 模拟带条纹旧印花的选区：高频明暗反差应被压平
    h = w = 200
    yy, xx = np.mgrid[0:h, 0:w]
    stripes = 0.3 * np.sin(xx * 0.2)  # 高频条纹
    base = np.clip(0.5 + stripes, 0, 1)
    roi = np.stack([base, base, base], axis=-1).astype(np.float32)
    m = np.ones((h, w), dtype=np.float32)

    flat = pr.flatten_existing_print(roi, m, radius_px=18, strength=0.85)
    # 压平后条纹振幅应显著下降
    amp_before = float(roi[..., 0].std())
    amp_after = float(flat[..., 0].std())
    assert amp_after < amp_before * 0.5, \
        f"旧印花未压平：{amp_before:.3f} → {amp_after:.3f}"


def test_spec_from_frontend_carries_p2_flags():
    g = {"fabric": _pat(), "mode": "single", "scale": 1.0,
         "linear": True, "cyl_wrap": True, "cyl_wrap_k": 0.7,
         "erase_old_print": True}
    spec = pattern_bridge.spec_from_frontend(g, (0, 0, 400, 400), (400, 400))
    assert spec.get("linear") is True
    assert spec.get("cyl_wrap") is True
    assert abs(spec.get("cyl_wrap_k", 0) - 0.7) < 1e-6
    assert spec.get("erase_old_print") is True
    assert spec["tile_mode"] == "single"


def test_switch_defaults_off():
    import server
    assert server._pat_sw({}, "pattern_linear") is False
    assert server._pat_sw({}, "pattern_cyl_wrap") is False
    assert server._pat_sw({}, "pattern_erase_old") is False
    assert server._pat_sw({}, "pattern_single_mode") is True
    assert server._pat_sw({"pattern_linear": True}, "pattern_linear") is True
