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
        "缝线锚定": "anchored to the STITCH LINE" in tpl and "not to colour similarity" in tpl,
        "颗粒曲率函数": "compresses, stretches and foreshortens" in tpl,
        "禁平铺网格": "never tiled" in tpl and "regular lattice or honeycomb" in tpl,
        "主动空间关系": "sit ON TOP" in tpl and "contact shadow" in tpl,
        "锁定区三次点名": "named three times" in tpl,
        "锁定区篇幅配平": len(re.findall(r"LOCKED ZONE", tpl)) >= 1,
    }
    for k, v in checks.items():
        check(k, v)

    print("\n[3] 开关默认关、可开启")
    check("默认模板不变", "WEIGHT_DIRECT_PROMPT_INTENT if _intent else" in src)
    check("intent_prompt 显式开启", 'req.get("intent_prompt") is True' in src)
    check("prompt_style=intent 也可开启", '== "intent"' in src)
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

    print(f"\n结果: PASS={ok} FAIL={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
