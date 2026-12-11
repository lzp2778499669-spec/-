"""tests/test_intent_v3.py — intent_fabric.py 独立单元测试（零 server/Flask 依赖）"""

from __future__ import annotations

import os
import sys

import numpy as np
from PIL import Image

# 允许直接从 output 目录或项目根目录运行（本文件在 tests/ 下，需回到项目根）
_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_PROJ, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import intent_fabric as inf


def _make_dummy_shoe(w: int = 256, h: int = 256) -> Image.Image:
    arr = np.full((h, w, 3), 230, dtype=np.uint8)
    arr[60:200, 40:210] = [180, 175, 168]
    return Image.fromarray(arr, mode="RGB")


def _make_rect_mask(w: int, h: int, box: tuple[int, int, int, int]) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    x0, y0, x1, y1 = box
    m[y0:y1, x0:x1] = 255
    return m


def test_contrast_highlight_color():
    # 白/米色 Swatch 应选品红或青色等高对比色
    idx1, name1, _, _ = inf.pick_contrast_highlight_color((242, 238, 230))
    assert "magenta" in name1 or "cyan" in name1

    # 粉色/品红 Swatch 应避开品红，改选青色或亮绿
    idx2, name2, _, _ = inf.pick_contrast_highlight_color((240, 40, 160))
    assert "magenta" not in name2

    # 多组不可重复色号
    idx3, _, _, _ = inf.pick_contrast_highlight_color((242, 238, 230), used_indices={idx1})
    assert idx3 != idx1


def test_highlight_overlay_single_and_dual():
    base = _make_dummy_shoe(200, 200)
    m1 = _make_rect_mask(200, 200, (30, 40, 100, 140))
    m2 = _make_rect_mask(200, 200, (110, 40, 180, 140))

    overlay, legend = inf.build_highlight_overlay(
        base, [m1, m2], [(235, 230, 220), (20, 180, 60)], alpha=0.28
    )
    assert overlay.size == base.size
    assert len(legend) == 2
    assert legend[0]["hex"] != legend[1]["hex"]

    # 选区外像素必须与原图逐像素一致
    base_arr = np.asarray(base)
    ov_arr = np.asarray(overlay)
    outside = (m1 == 0) & (m2 == 0)
    assert np.array_equal(base_arr[outside], ov_arr[outside])

    # 选区内像素必须发生可见变化
    assert not np.array_equal(base_arr[m1 > 0], ov_arr[m1 > 0])


def test_dynamic_scene_zones_no_single_shoe_leakage():
    seg_parts = [
        {"name": "鞋头", "selected": True},
        {"name": "鞋带", "selected": False},
        {"name": "魔术贴", "selected": False},
        {"name": "鞋底", "selected": False},
    ]
    zones = inf.extract_scene_zones([{"name": "鞋头"}], seg_parts=seg_parts)
    assert "toe cap" in zones["replace_parts"]
    assert any("laces" in x for x in zones["locked_parts"])
    assert any("velcro" in x for x in zones["locked_parts"])
    assert zones["has_embroidery"] is False

    # 含刺绣时才打开 has_embroidery
    seg_with_emb = seg_parts + [{"name": "刺绣", "selected": False}]
    zones_emb = inf.extract_scene_zones([{"name": "鞋头"}], seg_parts=seg_with_emb)
    assert zones_emb["has_embroidery"] is True


def test_material_key_resolution():
    assert inf.resolve_material_key("银灰长毛绒") == "fur_long"
    assert inf.resolve_material_key("米白羊羔绒") == "fur_short"
    assert inf.resolve_material_key("双色罗纹针织") == "knit_rib"
    assert inf.resolve_material_key("黑色荔枝纹牛皮") == "leather_pebbled"
    assert inf.resolve_material_key("光面小牛皮") == "leather_smooth"
    assert inf.resolve_material_key("驼色反毛皮") == "suede"
    assert inf.resolve_material_key("透气飞织网布") == "mesh_flyknit"


def test_prompt_assembly_budget_and_rules():
    base = _make_dummy_shoe(200, 200)
    m1 = _make_rect_mask(200, 200, (30, 40, 160, 150))
    _, legend = inf.build_highlight_overlay(base, [m1], [(220, 215, 205)])
    seg_parts = [
        {"name": "鞋面", "selected": True},
        {"name": "魔术贴", "selected": False},
        {"name": "鞋底", "selected": False},
    ]
    zones = inf.extract_scene_zones([{"name": "鞋面"}], seg_parts=seg_parts)
    # 2026-12-10 10:25：线上 char_budget 已是 9600（见 intent_prompt_budget 锁定项），
    # 这里必须用同一口径，否则新增的「膨胀带义务 / 图2=选区中的样子」会被裁掉，
    # 测试反而在锁一个线上不用的配置。长度上限随之放到 9600。
    prompt = inf.build_intent_prompt_v3([{"name": "鞋面"}], legend, zones, ["knit_rib"],
                                        char_budget=9600)

    # 1. 体量在合理甜点区间（保留完整物理语义，且不超过线上预算）
    assert 1500 <= len(prompt) <= 9600, f"Unexpected prompt length: {len(prompt)}"
    # 2. 核心语义断言
    assert "PROPERTIES ONLY" in prompt
    # 高亮图只能当定位，不能当场景/第二张照片（实测缺这句会生成毛绒地面）
    assert "never copy its tint" in prompt
    assert "NOT a separate scene" in prompt or "never read it as a scene" in prompt
    # 缝线必须被当作物理缝合线：面料在缝线处断开、线在上面
    assert "SEAM-CUT RULE" in prompt
    assert "physically CUTS the material" in prompt
    assert "Thread stays visible ON TOP" in prompt
    assert "FABRIC FIDELITY" in prompt
    # 3. 锁定部件三次点名（1st 列全量，2nd/3rd 只列关键词省预算）
    assert "1st lock" in prompt and "2nd lock" in prompt and "3rd lock" in prompt
    assert prompt.count("velcro strap") >= 1
    # 背景/投影必须进锁定清单：缺它模型会把面料铺到地上
    assert "background" in prompt.lower()
    # 4. 无单鞋硬编码泄漏、无刺绣鞋款不出现刺绣规则、无引擎数值参数
    assert "EMBROIDERY / LOGO LAYER" not in prompt
    assert "pink" not in prompt.lower()
    assert "20-25" not in prompt
    assert "ox=" not in prompt and "scale=" not in prompt


def test_uncovered_ratio():
    base = _make_dummy_shoe(128, 128)
    m = _make_rect_mask(128, 128, (20, 20, 100, 100))
    # 原图对比自身：100% 漏画
    assert abs(inf.detect_uncovered_ratio(base, base, m) - 1.0) < 1e-6
    # 全部改色：0% 漏画
    changed = Image.fromarray(np.full((128, 128, 3), 50, dtype=np.uint8), mode="RGB")
    assert abs(inf.detect_uncovered_ratio(changed, base, m) - 0.0) < 1e-6


if __name__ == "__main__":
    tests = [
        test_contrast_highlight_color,
        test_highlight_overlay_single_and_dual,
        test_dynamic_scene_zones_no_single_shoe_leakage,
        test_material_key_resolution,
        test_prompt_assembly_budget_and_rules,
        test_uncovered_ratio,
    ]
    for fn in tests:
        fn()
    print(f"{len(tests)}/{len(tests)} intent_v3 tests PASSED")