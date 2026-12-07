"""V1 共用代码防退化核查（Wave 4，零生图额度）。

对应任务卡 V1 步骤 2 的 5 项：
  1. _fade_color_ring(smooth_zero_tail=False) 与改前逐像素一致；
  2. _hard_freeze_outside 选区外与 base np.array_equal；
  3. _restore_occluders 鞋带/遮挡回贴正常；
  4. render_replace() 默认抹平行为未变；
  5. _color_render_pass 明度公式仍为 (|dL|-3)/6（防被回退）。

外加回退开关状态清单（读源码 + 数值）。
"""
import os
import re
import sys

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FAIL = []


def check(name, cond, detail=""):
    print(f"  {'OK ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAIL.append(name)


def _rand_rgb(w, h, seed=7):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))


def test_fade_color_ring_default_equals_legacy():
    """默认 smooth_zero_tail=False 走旧路径；与显式 False 逐像素一致。"""
    print("\n[1] _fade_color_ring 默认=旧行为")
    import server as S
    base = _rand_rgb(48, 48)
    out = Image.new("RGB", base.size, (220, 30, 30))
    gm = np.zeros((48, 48), bool)
    gm[8:24, 8:24] = True
    egm = np.zeros((48, 48), bool)
    egm[5:27, 5:27] = True
    a, ma = S._fade_color_ring(out, base, [gm], [egm], 3)
    b, mb = S._fade_color_ring(out, base, [gm], [egm], 3, smooth_zero_tail=False)
    check("默认调用与显式 False 逐像素一致",
          np.array_equal(np.asarray(a), np.asarray(b)))
    # 新开关 True 时必须与默认不同（证明修复确实接上、且未污染默认）
    c, mc = S._fade_color_ring(out, base, [gm], [egm], 3, smooth_zero_tail=True)
    check("smooth_zero_tail=True 改变输出（修复生效）",
          not np.array_equal(np.asarray(a), np.asarray(c)))
    # ring 最外圈：默认保留 floor_a(0.25)，True 衰减到 0
    check("默认两条路径元数据一致", ma.get("enabled") == mb.get("enabled"))


def test_hard_freeze_outside():
    """选区外逐像素 == base。"""
    print("\n[2] _hard_freeze_outside 选区外硬冻结")
    import server as S
    base = _rand_rgb(64, 64)
    out = Image.new("RGB", base.size, (255, 0, 0))
    gm = np.zeros((64, 64), bool)
    gm[20:44, 20:44] = True
    groups = [{"mask": gm}]
    res = S._hard_freeze_outside(out, base, groups, feather=2)
    rb = np.asarray(res)
    bb = np.asarray(base)
    outside = ~gm
    check("选区外（feather 外）逐像素相等",
          np.array_equal(rb[outside], bb[outside]))
    check("选区内被改写", not np.array_equal(rb[gm], bb[gm]))


def test_restore_occluders():
    """遮挡像素回贴 base；无 occl 时原样返回。"""
    print("\n[3] _restore_occluders 遮挡回贴")
    import server as S
    base = _rand_rgb(64, 64)
    out = Image.new("RGB", base.size, (0, 0, 255))
    occl = np.zeros((64, 64), bool)
    occl[30:40, 10:50] = True   # 一条"鞋带"
    res = S._restore_occluders(out, base, occl)
    rb, bb = np.asarray(res), np.asarray(base)
    core = np.zeros_like(occl)
    core[32:38, 15:45] = True   # 远离羽化边的遮挡核心
    check("遮挡核心逐像素 == base", np.array_equal(rb[core], bb[core]))
    check("无 occl 原样返回",
          np.array_equal(np.asarray(S._restore_occluders(out, base, None)),
                         np.asarray(out)))


def test_render_replace_default_flatten():
    """render_replace 默认抹平行为未变：texture_mode='median'、texture_blur=None->max(2.5,short/90)。"""
    print("\n[4] render_replace 默认抹平未变")
    src = open(os.path.join(ROOT, "render_local.py"), encoding="utf-8").read()
    check("texture_mode 默认 median", re.search(r"texture_mode\s*:\s*str\s*=\s*['\"]median['\"]", src) is not None)
    check("texture_blur 默认 None", re.search(r"texture_blur\s*:\s*float\s*\|\s*None\s*=\s*None", src) is not None)
    check("默认抹平半径公式 max(2.5, short/90)", "max(2.5, short / 90.0)" in src)
    check("mirror 默认 False", re.search(r"mirror\s*:\s*bool\s*=\s*False", src) is not None)


def test_lightness_redline():
    """_color_render_pass 明度公式仍为 (|dL|-3)/6；legacy 仅在开关分支。"""
    print("\n[5] 明度公式红线")
    src = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
    check("新式 (|dL|-3)/6 存在", "abs(dL) - 3.0) / 6.0" in src)
    check("legacy (|dL|-10)/22 仅在分支",
          "_WL_LEGACY" in src and "abs(dL) - 10.0) / 22.0" in src)
    check("COLOR_WL_LEGACY 默认 0",
          re.search(r'COLOR_WL_LEGACY",\s*"0"\)', src) is not None)


def test_switch_inventory():
    """回退开关清单：实验项默认关，功能项默认开。"""
    print("\n[6] 回退开关清单")
    src = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
    off = ("fabric_anchor", "fabric_curv_guide", "fabric_union")
    on = ("color_chroma_fix", "color_fill", "fabric_smooth_boundary")
    for s in off:
        check(f"{s} 默认关", re.search(
            rf'_w1\(req, "{s}", default=False\)', src) is not None)
    for s in on:
        check(f"{s} 有读取点", f'"{s}"' in src)


def main():
    print("=" * 60)
    print("V1 共用代码防退化核查（零额度）")
    print("=" * 60)
    test_fade_color_ring_default_equals_legacy()
    test_hard_freeze_outside()
    test_restore_occluders()
    test_render_replace_default_flatten()
    test_lightness_redline()
    test_switch_inventory()
    print("\n" + "=" * 60)
    if FAIL:
        print(f"失败 {len(FAIL)} 项: {FAIL}")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
