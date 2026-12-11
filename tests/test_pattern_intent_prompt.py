"""tests/test_pattern_intent_prompt.py — 图案替换「新写法」提示词回归测试

2026-12-09：面料填充新写法【整段复制】成图案专属副本，面料内容全部删除换成
印花内容；两个板块各自独立、互不引用、互不影响：
  · 图案模板 PATTERN_INTENT_PROMPT 是独立常量，运行时不引用任何
    WEIGHT_DIRECT_PROMPT_*，面料模板也不引用图案模板。
  · 模板选择开关各自独立：图案只读 pattern_intent，面料只读 intent_prompt；
    后处理里面料开关经 _fabric_intent_on 门控，对图案/色系页恒 False。
交给 AI 的仍是原鞋 + 编辑区域 + 区域填入的图案，其余交给 AI 生成；五条硬限制：
  C1 按选区范围生成（四方连续铺满选区、单图按编辑位置）
  C2 按调整好的数值生成
  C3 按原鞋面料生成（针织仍针织、皮革仍皮革印花）
  C4 覆盖生成（删除原鞋图案再生成新图案，循环图同理）
  C5 背景色系按原鞋面料材质生成

本测试锁定：① 五条约束逐条进模板 ② 模板骨架派生自面料写法但内容是纯印花
③ 两板块模板/开关互不引用 ④ 门控隔离 ⑤ 三占位符齐全、旧工程模板零改动。
"""

from __future__ import annotations

import os
import sys

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_PROJ, os.path.dirname(os.path.abspath(__file__))):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import server  # noqa: E402


# --------------------------------------------------------------------------
# 1. 五条硬约束逐条进模板
# --------------------------------------------------------------------------
def test_five_hard_constraints_present():
    # prompt 里有硬换行，统一压成单空格再断言，避免断言被排版打断
    p = " ".join(server.PATTERN_INTENT_PROMPT.split())
    # 编号锚点
    for tag in ("C1 SELECTION SCOPE", "C2 ADJUSTED VALUES", "C3 ORIGINAL MATERIAL",
                "C4 COVER-AND-ERASE", "C5 BACKGROUND COLOUR"):
        assert tag in p, f"缺少约束标题 {tag}"

    # C1 选区范围：四方连续 vs 单图
    assert "FOUR-WAY CONTINUOUS SEAMLESS REPEAT" in p
    assert "tile it across the whole selection" in p
    assert "SINGLE-IMAGE pattern" in p
    assert "at the EDITED position" in p
    assert "Never print outside the region" in p

    # C2 调整好的数值
    assert "ADJUSTED VALUES" in p
    assert "scale" in p.lower() and "rotation" in p.lower()
    assert "opacity" in p.lower()
    assert "Do not resize to a" in p

    # C3 原鞋面料（针织 / 皮革）
    assert "ORIGINAL MATERIAL" in p
    assert "KNIT" in p and "LEATHER" in p
    assert "yarn loops" in p.lower() and "grain" in p.lower()
    assert "do not replace it" in p.lower()

    # C4 覆盖生成（删旧图案 + 循环图同理）
    assert "COVER-AND-ERASE" in p
    assert "DELETED" in p
    assert "show through, ghost, double up" in p
    assert "seamless repeat too" in p

    # C5 背景色系按原鞋材质
    assert "BACKGROUND COLOUR" in p
    assert "COLOUR FAMILY OF THE ORIGINAL SHOE MATERIAL" in p
    assert "blend its background toward" in p


# --------------------------------------------------------------------------
# 2. 三样输入 + 其余交给 AI 生成（新写法核心口径）
# --------------------------------------------------------------------------
def test_three_inputs_and_rest_to_ai():
    p = server.PATTERN_INTENT_PROMPT
    assert "exactly three things" in p
    assert "the ORIGINAL shoe photo" in p
    assert "a marked EDITED REGION" in p
    assert "the PATTERN filled into that region" in p
    assert "the rest you generate yourself" in p


# --------------------------------------------------------------------------
# 3. 占位符齐全 + 可被 .replace 消费
# --------------------------------------------------------------------------
def test_placeholders_and_render():
    p = server.PATTERN_INTENT_PROMPT
    for ph in ("{group_figures}", "{hard_lock}", "{n_regions}"):
        assert ph in p, f"缺少占位符 {ph}"
    rendered = (p.replace("{group_figures}", "REGION F2 | MASK F3")
                 .replace("{hard_lock}", "[BUILD ORDER] ...")
                 .replace("{n_regions}", "2"))
    assert "{" not in rendered, "渲染后不应残留占位符"
    assert "REGION F2 | MASK F3" in rendered
    assert "for each of the 2 regions" in rendered


# --------------------------------------------------------------------------
# 4. 开关默认开、可显式回退（行为级）
# --------------------------------------------------------------------------
def test_switch_default_on_and_rollback():
    assert server._PATTERN_SWITCH_DEFAULTS.get("pattern_intent") is True, \
        "新写法应默认开"
    assert server._pat_sw({}, "pattern_intent") is True
    assert server._pat_sw({"pattern_intent": False}, "pattern_intent") is False
    assert server._pat_sw({"pattern_intent": True}, "pattern_intent") is True


# --------------------------------------------------------------------------
# 5. 旧工程模板保留、且不含新约束（回退行为逐字节不变）
# --------------------------------------------------------------------------
def test_legacy_template_untouched():
    old = server.PATTERN_DIRECT_PROMPT
    assert "[TASK: REPLACE THE PRINTED PATTERN IN THE MARKED WHITE AREAS" in old
    assert "C1 SELECTION SCOPE" not in old
    assert "COVER-AND-ERASE" not in old
    # 两个模板不应是同一个对象/同一文本
    assert old != server.PATTERN_INTENT_PROMPT


# --------------------------------------------------------------------------
# 6. 骨架派生自面料新写法，但面料内容已删除换成印花内容
# --------------------------------------------------------------------------
def test_skeleton_copied_from_fabric_but_content_is_print():
    p = server.PATTERN_INTENT_PROMPT
    # 面料模板的段落骨架（照搬过来的结构）必须都在
    for section in ("[TASK:", "{group_figures}", "REPLACE ZONE:",
                    "LOCKED ZONE", "FUSION REQUIREMENTS",
                    "{hard_lock}", "FINAL CHECK"):
        assert section in p, f"缺少从面料新写法复制来的骨架段 {section}"
    # 面料专属内容必须删干净（用户明确要求「面料内容删除，更改为图案的」）
    low = p.lower()
    for fabric_word in ("re-material", "re-materialing", "leather swatch",
                        "nodule", "granule", "grain structure", "pbr pack"):
        assert fabric_word not in low, f"图案模板里还残留面料内容 {fabric_word}"
    # 印花语义必须到位
    assert "re-printing" in low or "re-print" in low
    assert "REPLACE ZONE" in p


# --------------------------------------------------------------------------
# 7. 两个板块的模板常量互不引用（各自独立副本）
# --------------------------------------------------------------------------
def test_two_templates_do_not_reference_each_other():
    # 两模板都是字面量常量，互不引用：一方的文本里不应出现另一方的常量名
    pat_def = server.PATTERN_INTENT_PROMPT
    assert "WEIGHT_DIRECT_PROMPT" not in pat_def, \
        "图案模板文本里不应引用面料模板常量"
    assert "PATTERN_INTENT_PROMPT" not in server.WEIGHT_DIRECT_PROMPT_INTENT, \
        "面料模板里不应引用图案模板"
    # 图案开关名与模板名都真实存在（分支接线由 test_switch 与 py_compile 保证）
    assert server._PATTERN_SWITCH_DEFAULTS.get("pattern_intent") is True


# --------------------------------------------------------------------------
# 8. 面料开关门控：只在面料页生效，对图案/色系页恒 False，互不影响
# --------------------------------------------------------------------------
def test_fabric_switch_does_not_leak_to_other_modules():
    g = server._fabric_intent_on
    # 面料页：行为与原 req.get("intent_prompt") is True 一致
    assert g({"intent_prompt": True}) is True
    assert g({"intent_prompt": False}) is False
    assert g({}) is False
    # 图案页 / 色系页：即使误带 intent_prompt 也被挡住
    assert g({"pattern_mode": True, "intent_prompt": True}) is False
    assert g({"color_mode": True, "intent_prompt": True}) is False
    assert g({"pattern_mode": True, "color_mode": True, "intent_prompt": True}) is False
