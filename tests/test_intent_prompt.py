#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_intent_prompt — 锁住 2026-12-07 意图写法的接线约定。"""
import ast
import io
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

ok = 0
bad = 0


def check(name, cond, detail=""):
    global ok, bad
    if cond:
        ok += 1
        print(f"  PASS {name}")
    else:
        bad += 1
        print(f"  FAIL {name} {detail}")


def main():
    src = io.open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
    import server as S

    print("\n[1] 意图模板存在且占位符完整")
    tpl = S.WEIGHT_DIRECT_PROMPT_INTENT
    check("模板非空且比精简版长", len(tpl) > 2000, f"{len(tpl)}")
    for ph in ("{group_figures}", "{hard_lock}"):
        check(f"占位符 {ph}", ph in tpl)

    print("\n[2] Lovart 六项写法都在模板里")
    checks = {
        "两图职责分离": "geometry and identity authority" in tpl and "colour authority" in tpl,
        "材质交给像素": "nothing else" in tpl and "Figure 2's pixels" in tpl,
        # 2026-12-07 修正：旧写法「anchored to the STITCH LINE」在德训鞋上把内部缝线
        # 误读成区域边界（鞋头留原色）。新写法改为 mask 白区整体覆盖 + 内部缝线两侧都换，
        # 缝线只作为要保留的细节，不再作为「改/不改」的分界。
        "缝线锚定→白区全覆盖": "entire white mask area" in tpl
                          and "BOTH sides of every internal stitch" in tpl,
        "颗粒曲率函数": "compresses, stretches and foreshortens" in tpl,
        "禁平铺网格": "never tiled" in tpl and "regular lattice or honeycomb" in tpl,
        "主动空间关系": "sit ON TOP" in tpl and "contact shadow" in tpl,
        "锁定区三次点名": "named three times" in tpl,
        "锁定区篇幅配平": len(re.findall(r"LOCKED ZONE", tpl)) >= 1,
    }
    for k, v in checks.items():
        check(k, v)

    print("\n[3] 新写法默认开、可显式回退旧写法")
    check("旧模板回退分支保留", "_fabric_tpl = (WEIGHT_DIRECT_PROMPT_COMPACT" in src
          and "else WEIGHT_DIRECT_PROMPT)" in src)
    check("毛绒模板存在且按类型选中", "WEIGHT_DIRECT_PROMPT_INTENT_FUR" in src
          and "_fur_group" in src)
    check("默认开 / 显式 true 开", S._intent_enabled({}) is True
          and S._intent_enabled({"intent_prompt": True}) is True)
    check("显式 false / engineer / compact 回退，intent 仍可开",
          S._intent_enabled({"intent_prompt": False}) is False
          and S._intent_enabled({"prompt_style": "engineer"}) is False
          and S._intent_enabled({"prompt_style": "compact"}) is False
          and S._intent_enabled({"prompt_style": "intent"}) is True)
    check("施工单 intent_mode 接线", "intent_mode=_intent" in src)

    print("\n[4] 意图模式默认跳过破坏性后处理")
    check("跳过开关存在", "intent_postprocess" in src)
    check("跳过条件接线", src.count("not _intent_skip_post") >= 4,
          str(src.count("not _intent_skip_post")))
    check("显式开启后处理可找回", 'req.get("intent_postprocess") is not True' in src)

    print("\n[5] 意图模式施工单不写颗粒数字")
    fn = ast.parse(src)
    target = None
    for node in ast.walk(fn):
        if isinstance(node, ast.FunctionDef) and node.name == "_weight_direct_lock_block":
            target = node
            break
    check("函数带 intent_mode 参数", target is not None and any(
        a.arg == "intent_mode" for a in target.args.args))
    check("数字生成被 intent_mode 拦住", "not intent_mode" in src)
    check("MOTIFS 仍保留给旧模式", "MOTIFS ≈" in src and "if no_period:" in src)

    print("\n[6] 针织 2 图 prompt：面料款式一致性优先")
    knit = getattr(S, "INTENT_TWO_IMAGE_KNIT_PROMPT", "")
    check("针织 prompt 存在", bool(knit))
    # 2026-12-09 17:28：模板改为「属性只从图 2 读」——旧版把某块小样的配色写死
    # （dark charcoal columns / cream loop bands），蓝色华夫格也被要求画成米白针织，
    # 鞋后跟整块生成失败。锁住"不许凭记忆换成别的针织"这条。
    check("属性只从图2读/不得换成记忆里的针织",
          "Read EVERY property off" in knit
          and 'never substitute "a knit" from memory' in knit)
    check("配色/对比必须保留", "same contrast between them" in knit
          and "never washed out to pale grey" in knit)
    check("网孔/线圈形态不可改", "REAL OPENINGS" in knit and "never a flat bitmap" in knit)
    check("单元数只由图2比例决定", "same count per" in knit
          and "invent extra rows or denser ribs" in knit)
    check("已废弃数值校准逻辑", 'req.get("intent_knit_dense")' not in src
          and "18-24 dark rib columns" not in knit)
    check("macro swatch 不照搬像素", "shrink the WHOLE motif uniformly" in knit)
    # 选区可以是领口/内衬（旧模板写死 "smooth leather upper panels" 且把 lining
    # 列进 LOCKED ZONE，导致用户选鞋领时模型被明令不许画 → 整块失败）
    check("选区可为任意部位（含领口/内衬）", "ANY panel" in knit and "collar lining" in knit)
    check("刺绣必须在面料之上存活",
          "MUST SURVIVE INTACT" in knit
          and "parting slightly along each stitch line" in knit)
    check("语义近邻 pile not knit", "it is PILE, not knit" in knit)
    check("不再写死某块小样的配色", "charcoal" not in knit and "cream loop" not in knit)
    check("哑光改造", "light-absorbing and matte" in knit
          and "Remove the original panel's sheen" in knit)
    check("失败模式封死", "no paint-bucket recolour" in knit and "no oversized graphic blocks" in knit)
    check("针织分支接入 2 图链路", '"knit"):' in src and "mat_type == \"knit\"" in src
          and "_2img_type" in src)

    print(f"\n结果: PASS={ok} FAIL={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
