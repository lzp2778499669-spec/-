"""tests/test_region_soft_seam.py — 选区外扩羽化 + 缝线结构回注

覆盖 2026-12-09 两条需求：
  ① 生成范围统一外扩一圈 + 边缘柔和羽化（mask_ops.expand_soft_mask /
     feather_alpha_inside / merge_hard alpha_override / _hard_freeze_outside）
  ② 面料替换后缝线、结构不被抹平（server._seam_structure_guard）

纯 numpy + Pillow，跑法：
    python tests/test_region_soft_seam.py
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

import mask_ops as M


def _rect(h, w, x0, y0, x1, y1, val=255):
    m = np.zeros((h, w), np.uint8)
    m[y0:y1, x0:x1] = val
    return m


def test_expand_soft_mask_profile():
    h = w = 96
    core = _rect(h, w, 30, 30, 66, 66) > 0
    alpha = M.expand_soft_mask(core, expand_px=6, feather_px=8)
    assert alpha.shape == (h, w)
    assert float(alpha.min()) >= 0.0 and float(alpha.max()) <= 1.0
    # 核心满覆盖
    assert np.allclose(alpha[core], 1.0)
    # 平台：外扩 6px 内仍满覆盖
    assert alpha[30, 30 - 5] > 0.999 and alpha[30 - 5, 30] > 0.999
    # 过渡带：外扩 6px 之外、6+8=14px 之内必须是 0<alpha<1
    ramp = alpha[30, 30 - 11]
    assert 0.0 < ramp < 1.0, f"ramp={ramp}"
    # 单调：越靠外越小
    assert alpha[30, 30 - 10] > alpha[30, 30 - 12] > alpha[30, 30 - 13]
    # 外扩 14px 之外严格 0（调用方据此保证选区外回贴原图）
    assert alpha[30, 30 - 15] == 0.0
    assert alpha[0, 0] == 0.0
    # 退化输入：空 mask 全 0、全 0 参数等价二值
    assert not M.expand_soft_mask(np.zeros((8, 8), np.uint8), 4, 4).any()
    b = M.expand_soft_mask(core, 0, 0)
    assert np.array_equal(b > 0, core)


def test_feather_alpha_inside_and_freeze():
    import server as S
    h = w = 64
    mask = _rect(h, w, 20, 20, 44, 44) > 0
    a = M.feather_alpha_inside(mask.astype(np.uint8) * 255, 6)
    assert a[20, 32] == 0.0          # 边界像素 alpha=0（无硬切起点）
    assert a[26, 32] > 0.99          # 内侧 6px 恢复满覆盖
    assert not a[~mask].any()        # mask 外恒 0

    base = Image.new("RGB", (w, h), (100, 100, 100))
    out = Image.new("RGB", (w, h), (200, 200, 200))
    res = np.asarray(S._hard_freeze_outside(out, base, [{"mask": mask}], feather=6))
    # 选区外一像素不动
    assert np.array_equal(res[~mask], np.asarray(base)[~mask])
    # 过渡带里出现中间值 —— 证明是羽化而不是硬切
    mids = [int(res[20 + k, 32][0]) for k in range(1, 7)]
    assert any(100 < v < 200 for v in mids), mids
    assert res[32, 32][0] == 200     # 内部仍是 AI
    # 单调递增（越往里越接近 AI）
    assert mids == sorted(mids), mids


def test_merge_hard_alpha_override():
    h = w = 64
    base = np.zeros((h, w, 3), np.uint8)
    out = np.full((h, w, 3), 200, np.uint8)
    mask = _rect(h, w, 16, 16, 48, 48)
    alpha = M.expand_soft_mask(mask > 0, 4, 6)
    res = np.asarray(M.merge_hard(Image.fromarray(out), Image.fromarray(base),
                                  mask, alpha_override=alpha))
    assert np.array_equal(res[alpha == 0], base[alpha == 0])
    assert np.array_equal(res[alpha >= 0.999], out[alpha >= 0.999])
    mid = (alpha > 0.2) & (alpha < 0.8)
    assert mid.any() and res[mid].min() > 0 and res[mid].max() < 200


def test_seam_structure_guard():
    import server as S
    h = w = 96
    base = np.full((h, w, 3), 150, np.uint8)
    base[:, 47:49] = (110, 110, 110)          # 一条竖向缝线（暗沟）
    img = np.full((h, w, 3), (200, 40, 40), np.uint8)   # 新面料（红色系）
    res = np.asarray(S._seam_structure_guard(
        Image.fromarray(img), Image.fromarray(base), np.ones((h, w), bool),
        strength=0.8))
    seam = int(res[40, 48, 0])
    far = int(res[40, 20, 0])
    assert seam < far - 10, f"seam={seam} far={far}"
    assert far == 200, far                    # 远离缝线处一点不改
    # 只传明暗不传颜色：红远大于绿蓝，色相保住（比值为乘性，不引入原图灰色）
    px = res[40, 48]
    assert int(px[0]) > int(px[1]) * 3 and int(px[0]) > int(px[2]) * 3, px
    # region_mask 之外不动
    scope = np.zeros((h, w), bool)
    scope[10:30, 10:30] = True
    base2 = np.full((h, w, 3), 150, np.uint8)
    base2[:, 47:49] = (110, 110, 110)
    res2 = np.asarray(S._seam_structure_guard(
        Image.fromarray(img), Image.fromarray(base2), scope, strength=0.8))
    assert np.array_equal(res2[40], img[40])


def main():
    fails = []
    for fn in (test_expand_soft_mask_profile, test_feather_alpha_inside_and_freeze,
               test_merge_hard_alpha_override, test_seam_structure_guard):
        try:
            fn()
            print(f"  PASS {fn.__name__}")
        except AssertionError as e:
            fails.append((fn.__name__, str(e)))
            print(f"  FAIL {fn.__name__}: {e}")
    print("\n全部通过" if not fails else f"\n失败 {len(fails)} 项")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
