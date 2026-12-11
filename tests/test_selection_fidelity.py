"""tests/test_selection_fidelity.py — 选区准确性回归测试（2026-12-09）

锁住三件事（用户实测反馈：后跟长到鞋舌 / 鞋头颜色错 / 范围超选区）：
  1. 部件语义名从 group.name / part_names 正确解析并归一化，
     prompt 明确「后跟的料不得长到鞋舌」；
  2. swatch 主色用「主色簇」而非全局均值（白边/纹理不污染主色）；
  3. correct_region_color 只改选区内色度、保留明度、选区外逐像素不变；
  4. paste mask（用户核心 + 小 pad）严格小于 AI 引导用的大膨胀 mask。
"""
from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import intent_fabric as inf
import mask_ops

FAIL = []


def check(name, cond, detail=""):
    print(f"  {'OK ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAIL.append(name)


def test_part_name_resolution():
    print("\n[1] 部件语义名解析")
    # 前端 nameGroups 形如「面料名·部件名#序号」
    g1 = {"name": "银灰长毛皮草·后跟#2", "mat_name": "银灰长毛皮草"}
    names = inf.resolve_group_part_names(g1)
    check("从 name 解析出 heel counter", "heel counter" in names, str(names))
    check("面料名不当成部件", "银灰长毛皮草" not in names)

    g2 = {"name": "structure", "part_names": ["鞋头", "前帮"]}
    names2 = inf.resolve_group_part_names(g2)
    check("显式 part_names 归一化", "toe cap" in names2 and "vamp" in names2, str(names2))

    g3 = {"part_name": "tongue", "name": "米白毛·鞋舌#1"}
    names3 = inf.resolve_group_part_names(g3)
    check("去重", names3.count("tongue") == 1, str(names3))


def test_prompt_has_part_anchor():
    print("\n[2] prompt 部件锚点（防后跟长到鞋舌）")
    base = Image.new("RGB", (200, 200), (230, 230, 230))
    m = np.zeros((200, 200), np.uint8)
    m[40:160, 30:170] = 255
    _, legend = inf.build_highlight_overlay(base, [m], [(200, 200, 200)])
    zones = inf.extract_scene_zones(
        [{"part_name": "heel counter"}],
        seg_parts=[{"name": "鞋舌", "selected": False}],
    )
    check("replace_parts 含 heel counter", "heel counter" in zones["replace_parts"])
    prompt = inf.build_intent_prompt_v3(
        [{"part_name": "heel counter", "name": "heel counter"}],
        legend, zones, ["fur_long"], char_budget=4000)
    check("prompt 有 PART IDENTITY", "PART IDENTITY" in prompt)
    check("prompt 明令 heel 不在 tongue",
          "heel material NOT on tongue" in prompt)
    check("prompt 有 SEAM-CUT RULE", "SEAM-CUT RULE" in prompt)


def test_swatch_dominant_color():
    print("\n[3] swatch 主色（白边不污染）")
    # 64x64 粉色主体 + 20px 白边：均值会被拉向白，主色簇应保持粉
    arr = np.zeros((64, 64, 4), np.uint8)
    arr[:, :, :3] = [245, 160, 160]
    arr[:12, :, :3] = 255                      # 白边
    arr[..., 3] = 255                          # 全部不透明
    sw = Image.fromarray(arr, "RGBA")
    r, g, b = inf.mean_swatch_rgb(sw)
    check("主色偏粉非白", r - b > 40 and g < 230, f"RGB=({r},{g},{b})")


def test_correct_region_color():
    print("\n[4] 选区颜色校正")
    base = Image.new("RGB", (128, 128), (200, 200, 200))
    # 生成图：选区内是偏灰的错色，带明暗纹理
    gen = np.full((128, 128, 3), 190, np.uint8)
    gen[20:100, 20:100] = [150, 150, 150]
    gen[40:60, 40:60] = [170, 170, 170]        # 内部明暗（纹理/光影）
    gimg = Image.fromarray(gen, "RGB")
    mask = np.zeros((128, 128), bool)
    mask[20:100, 20:100] = True
    out = inf.correct_region_color(gimg, base, mask, (230, 120, 130), strength=0.9)
    a_before = np.asarray(gimg).astype(int)
    a_after = np.asarray(out).astype(int)

    outside = ~mask
    check("选区外逐像素不变", np.array_equal(a_before[outside], a_after[outside]))

    # 选区内色度被拉向粉色：R-G 差应显著增大
    d_before = float((a_before[mask, 0] - a_before[mask, 1]).mean())
    d_after = float((a_after[mask, 0] - a_after[mask, 1]).mean())
    check("选区内色度拉向 swatch", d_after > d_before + 40,
          f"R-G {d_before:.1f} -> {d_after:.1f}")

    # 内部明暗结构保留：40:60 块仍比周围亮
    lum = a_after[..., :3].mean(axis=2)
    check("纹理/光影保留", lum[45:55, 45:55].mean() > lum[70:80, 45:55].mean() + 10)


def test_paste_mask_strict():
    print("\n[5] strict 可选模式：回贴 mask 严格小于引导膨胀 mask")
    print("    （默认已是 expand；strict 仅作为手动切回的旧行为校验）")
    core = np.zeros((200, 200), bool)
    core[80:120, 80:120] = True
    ai_guide = mask_ops.dilate_bool(core, 48)      # AI 引导：大膨胀
    paste = mask_ops.expand_soft_mask(core, expand_px=3, feather_px=4) > 0
    check("回贴面积小于引导面积", paste.sum() < ai_guide.sum(),
          f"paste={paste.sum()} guide={ai_guide.sum()}")
    check("核心完全包含", bool((paste & core).sum() == core.sum()))
    check("溢出受控 <= 8px 左右", paste.shape == core.shape and
          int(np.where(paste)[1].max() - np.where(core)[1].max()) <= 8)


if __name__ == "__main__":
    test_part_name_resolution()
    test_prompt_has_part_anchor()
    test_swatch_dominant_color()
    test_correct_region_color()
    test_paste_mask_strict()
    if FAIL:
        print(f"\nFAILED: {FAIL}")
        sys.exit(1)
    print("\nALL selection fidelity tests PASSED")
