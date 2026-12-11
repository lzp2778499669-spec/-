#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_category_prompts — 锁住「每类预埋提示词 + 多组用多组提示词」的接线约定。"""
import os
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
    import fabric_prompts as FP
    import fabric_gen_policy as P
    import server as S

    CATS = ["default", "leather", "suede", "patent", "pu", "rubber",
            "mesh", "canvas", "denim", "fur", "knit"]

    print("\n[1] 11 类 4 图模板齐全、占位符完整")
    check("11 类齐全", all(k in FP.FOUR_IMAGE for k in CATS))
    for k in CATS:
        t = FP.FOUR_IMAGE.get(k, "")
        check(f"{k} 占位符+长度", "{group_figures}" in t and "{hard_lock}" in t
              and len(t) > 3000 and "{label}" not in t, str(len(t)))

    print("\n[2] 已验证模板逐字一致（零回归）")
    check("leather == WEIGHT_DIRECT_PROMPT_INTENT",
          FP.FOUR_IMAGE["leather"] == S.WEIGHT_DIRECT_PROMPT_INTENT)
    check("fur == WEIGHT_DIRECT_PROMPT_INTENT_FUR",
          FP.FOUR_IMAGE["fur"] == S.WEIGHT_DIRECT_PROMPT_INTENT_FUR)
    check("2图 fur 一致", FP.TWO_IMAGE["fur"] == S.INTENT_TWO_IMAGE_FUR_PROMPT)
    check("2图 knit 一致", FP.TWO_IMAGE["knit"] == S.INTENT_TWO_IMAGE_KNIT_PROMPT)

    print("\n[3] 材质专属写法真的不同")
    check("各模板互不相同", len(set(FP.FOUR_IMAGE[k] for k in CATS)) >= 10)
    check("麂皮强调短绒无镜面", "short, velvety nap" in FP.FOUR_IMAGE["suede"]
          and "no mirror highlight" in FP.FOUR_IMAGE["suede"].lower()
          or "no mirror highlight" in FP.FOUR_IMAGE["suede"])
    check("漆皮强调镜面高光", "high-gloss" in FP.FOUR_IMAGE["patent"]
          and "mirror" in FP.FOUR_IMAGE["patent"])
    check("网布强调开孔", "PORES" in FP.FOUR_IMAGE["mesh"]
          and "pores open" in FP.FOUR_IMAGE["mesh"])
    check("帆布强调平纹织纹", "plain or twill weave" in FP.FOUR_IMAGE["canvas"])
    check("牛仔强调斜纹", "diagonal rib" in FP.FOUR_IMAGE["denim"])
    check("毛绒强调单根毛丝", "individual hairs" in FP.FOUR_IMAGE["fur"])
    check("针织强调同一块布/刺绣", "SAME piece of cloth" in FP.FOUR_IMAGE["knit"]
          and "LOW-PILE GROUND" in FP.FOUR_IMAGE["knit"])

    print("\n[4] 配置回填与取用")
    cfg = P.load()
    for k in CATS:
        pol = cfg["categories"].get(k) or {}
        check(f"{k} 配置含模板全文", len(pol.get("prompt_template") or "") > 3000)
    check("validate 通过", P.validate(cfg) == [])
    check("prompt_for 按类取", P.prompt_for("suede") == FP.FOUR_IMAGE["suede"]
          and P.prompt_for("mesh") == FP.FOUR_IMAGE["mesh"])
    check("override 优先", FP.prompt_for("suede", "CUSTOM") == "CUSTOM")
    check("2图按类取", P.two_image_prompt_for("knit") == FP.TWO_IMAGE["knit"])

    print("\n[5] 多组用多组提示词")
    g1 = {"mat_name": "橙红荔枝纹皮革", "mat_category": "皮革"}
    g2 = {"mat_name": "黑色网布", "mat_category": "网布"}
    g3 = {"mat_name": "银灰长毛皮草", "mat_category": "毛皮"}
    check("group 分类识别", P.category_of_group(g1) == "leather"
          and P.category_of_group(g2) == "mesh"
          and P.category_of_group(g3) == "fur")
    one = P.prompt_for_groups([g1])
    check("单组=该类模板", one == FP.FOUR_IMAGE["leather"])
    same = P.prompt_for_groups([g1, dict(g1)])
    check("同类=该类模板", same == FP.FOUR_IMAGE["leather"])
    multi = P.prompt_for_groups([g1, g2, g3])
    check("多类=拼接模板", multi.count("REGION ") >= 3 and len(multi) > 6000,
          f"count={multi.count('REGION ')} len={len(multi)}")
    check("多类各段都在", "pebbled" in multi and "pores open" in multi
          and "individual hairs" in multi)

    print("\n[6] 服务端链路接线")
    src = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
    check("4图按组取模板接线", "fabric_gen_policy.prompt_for_groups(" in src
          and "[分类提示词] 4图组分类=" in src)
    check("2图按类取模板接线", "_custom2 = str(_pol.get(\"two_image_prompt\")" in src)
    check("显式回退开关", 'req.get("category_prompt") is not False' in src)
    check("测试锁定字符串仍在", "_fur_group" in src
          and "_fabric_tpl = (WEIGHT_DIRECT_PROMPT_COMPACT" in src)

    print(f"\n结果: PASS={ok} FAIL={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
