"""W2 接线静态验收：prompt 瘦身 + 双红线 + 三条 W1 红线守恒。

零生图额度：只调纯函数 / 读源码常量 / 用 mock groups 拼 prompt。
"""
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FAIL = []


def check(name, cond, detail=""):
    print(f"  {'OK ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAIL.append(name)


def test_prompt_budget():
    """2026-12-04 回退后：默认用完整模板，compact 版仅在 prompt_style=compact 时启用。"""
    print("\n[1] 面料 prompt 契约（完整版为默认）")
    import server as S
    tmpl = S.WEIGHT_DIRECT_PROMPT
    compact = S.WEIGHT_DIRECT_PROMPT_COMPACT
    check("完整模板 >=5000 字符", len(tmpl) >= 5000, f"{len(tmpl)} 字符")
    check("compact 模板更短", len(compact) < len(tmpl),
          f"{len(compact)} vs {len(tmpl)}")
    # 铺满到 mask 边缘是面料覆盖不全的第一号成因，必须留在默认模板里
    check("完整模板含 B2 铺满约束", "COVER THE WHOLE WHITE AREA" in tmpl)
    check("完整模板含过渡环说明", "grey feather pixels" in tmpl.lower())
    check("完整模板含结构守卫", "KEEP THE SHOE'S CONSTRUCTION" in tmpl)
    check("compact 保留 GREY mask 说明", "GREY mask pixels" in compact)
    # 两个模板的占位符必须一致，否则调用处 .replace 后会残留花括号
    for ph in ("{group_figures}", "{hard_lock}", "{n_regions}"):
        check(f"两版模板均含 {ph}", ph in tmpl and ph in compact)

    # 预算默认 9000：硬套 2500 会把材质物理段整段置空
    src = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
    check("面料预算默认 9000", re.search(
        r'fabric_prompt_budget",\s*9000', src) is not None)
    check("色系预算默认 0（不裁剪）", re.search(
        r'color_prompt_budget",\s*0', src) is not None)

    # 用 2 组估算：完整模板 + fig_lines + 施工单上界，应落在 9000 以内
    groups = ["橙红荔枝纹皮革", "黑色网眼"]
    figlines = [
        f'REGION {i+1}/{len(groups)} "{n}": TARGET F{2+i*4} | '
        f'SWATCH F{3+i*4} | MASK F{4+i*4} (white=fabric) AO F{5+i*4} RELIEF F{6+i*4}'
        for i, n in enumerate(groups)]
    hard_lock_upper = "[BUILD ORDER]\n" + "\n".join(
        f'  Region "{n}" MOTIFS ~30.0 across × 10.0 down (match TARGET).'
        for n in groups)
    p = tmpl.replace("{group_figures}", "\n".join(figlines)).replace(
        "{hard_lock}", hard_lock_upper).replace("{n_regions}", str(len(groups)))
    check("2组 prompt 在 9000 预算内", len(p) <= 9000, f"{len(p)} 字符")


def test_color_prompt_budget():
    """色系 3 组超长 prompt（c13 2608 字符）只删冗余、不引入否定句。"""
    print("\n[2b] 色系 prompt 预算")
    import server as S
    p = os.path.join(ROOT, "reports", "samples", "c13", "prompt.txt")
    if not os.path.exists(p):
        check("c13 prompt 样本存在", False)
        return
    src = open(p, encoding="utf-8").read()
    trimmed = S._w1_trim_color_prompt(src, 2500)
    check("超长 prompt 压到 <=2500", len(trimmed) <= 2500,
          f"{len(src)} → {len(trimmed)}")
    check("R1~R7 保留", all(("R%d " % i) in trimmed for i in range(1, 8)))
    check("逐组颜色保留", trimmed.count("COLOUR = SOLID") == 3)
    check("未新增否定句",
          not any(w in trimmed.lower() for w in ("avoid", "do not", "don't", "never")))
    short = src[:2000]
    check("未超预算时原样返回", S._w1_trim_color_prompt(short, 2500) == short)
    check("预算放大后不裁剪", S._w1_trim_color_prompt(src, 3000) == src)


def test_no_negative_prompt():
    """compact 版靠正面措辞；完整版保留了 [THINGS TO AVOID]，实测出图正常。

    2026-12-04：旧版完整模板含大量 Avoid/Do NOT，但 c02 实测色相、明度、材质表现
    均优于无否定句的 compact 版 —— 「端点对否定句响应差」在本链路上不成立，
    因此这条不再作为默认模板的硬约束，只保证 compact 版仍然是无否定句写法。
    """
    print("\n[2] 否定句策略")
    import server as S
    ct = S.WEIGHT_DIRECT_PROMPT_COMPACT.lower()
    hits = [w for w in ("avoid", "do not", "don't", "never") if w in ct]
    check("compact 模板无否定句", not hits, str(hits))
    check("完整模板保留 AVOID 段（可选策略，非缺陷）",
          "THINGS TO AVOID" in S.WEIGHT_DIRECT_PROMPT)


def test_w1_redlines():
    """W1 三条红线守恒：c1_strength=0、明度 (|dL|-3)/6、_min_area。"""
    print("\n[3] W1 红线守恒")
    src = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
    check("c1_strength 默认 0", re.search(r'C1_DEFAULT\s*=\s*0\.0', src) is not None)
    check("明度新式 (|dL|-3)/6 存在", "(|dL| - 3.0) / 6.0" in src or
          "abs(dL) - 3" in src or "(|dL|-3)/6" in src)
    check("_min_area 未被移除", "_min_area" in src)


def test_w2_switches():
    """W2 七个开关在代码里有读取点，实验项默认关。"""
    print("\n[4] W2 开关挂接")
    src = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
    switches = ["fabric_bake_relief", "fabric_pbr_auto_relief", "fabric_batch",
                "fabric_smooth_boundary", "fabric_crop_regen", "fabric_tight_ring",
                "fabric_texture_relief", "fabric_relief_additive", "fabric_relief_auto_gain"]
    for s in switches:
        check(f"{s} 有读取点", f'"{s}"' in src)
    # 实验项默认关
    for s in ("fabric_anchor", "fabric_curv_guide", "fabric_union",
              "fabric_relief_auto_gain", "fabric_relief_additive"):
        check(f"{s} 默认关", re.search(
            rf'_w1\(req, "{s}", default=False\)', src) is not None)
    # 2026-12-04 回退：叠加式保留 AI 原布纹，面料感被稀释、白斑残留明显，
    # 默认改回替换式；需要保缝线时显式传 fabric_relief_additive=true。
    check("fabric_relief_additive 默认关（回退为替换式）", re.search(
        r'_w1\(req, "fabric_relief_additive", default=False\)', src) is not None)


def test_no_hardcoded_nan():
    """新模块不引入 NaN/inf 静默返回。"""
    print("\n[5] 数值安全")
    for m in ("quality_metrics", "mask_ops", "batch_planner", "target_preview", "crop_regen"):
        p = os.path.join(ROOT, m + ".py")
        src = open(p, encoding="utf-8").read()
        check(f"{m} 无裸 return float('nan')",
              "return float('nan')" not in src and "return np.nan" not in src)


def main():
    print("=" * 60)
    print("W2 接线静态验收")
    print("=" * 60)
    test_prompt_budget()
    test_color_prompt_budget()
    test_no_negative_prompt()
    test_w1_redlines()
    test_w2_switches()
    test_no_hardcoded_nan()
    print("\n" + "=" * 60)
    if FAIL:
        print(f"失败 {len(FAIL)} 项: {FAIL}")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
