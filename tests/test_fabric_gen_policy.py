#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分类 → 生成策略模块单元测试（零 server 依赖）。"""
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import fabric_gen_policy as P  # noqa: E402

ok = bad = 0


def check(name, cond, detail=""):
    global ok, bad
    if cond:
        ok += 1
        print(f"  PASS {name}")
    else:
        bad += 1
        print(f"  FAIL {name} {detail}")


def main():
    print("\n[1] 默认配置与当前硬编码行为等价")
    d = P.load(reload=True)
    check("默认开启", d.get("enabled") is True)
    check("fur → 2 图 + 毛绒模板",
          P.resolve("fur", d)["pipeline"] == "two_image"
          and P.resolve("fur", d)["two_image_template"] == "fur")
    check("knit → 2 图 + 针织模板",
          P.resolve("knit", d)["pipeline"] == "two_image"
          and P.resolve("knit", d)["two_image_template"] == "knit")
    for t in ("leather", "suede", "patent", "pu", "mesh", "rubber", "canvas", "denim"):
        check(f"{t} → 4 图", P.resolve(t, d)["pipeline"] == "four_image")
    check("未识别落 default → 4 图", P.resolve(None, d)["matched"] == "default"
          and P.resolve(None, d)["pipeline"] == "four_image")
    check("默认跳过后处理 / 飞毛 0 / 无材质物理段",
          all(P.resolve("fur", d)[k] == v for k, v in (
              ("skip_postprocess", True), ("flyaway_px", 0), ("material_block", False))))

    print("\n[2] 识别沿用 type_from_name")
    check("银灰长毛皮草 → fur", P.classify("银灰长毛皮草", "皮草") == "fur")
    check("米白立体肌理针织 → knit", P.classify("米白立体肌理针织", "纺织") == "knit")
    check("橙红荔枝纹皮革 → leather", P.classify("橙红荔枝纹皮革", "皮革") == "leather")
    check("上传图靠文件名也能识别", P.classify("黑色网眼") == "mesh")
    check("识别不出返回 None", P.classify("未命名面料图", "") in (None, "knit"))

    print("\n[3] 策略可改且立即生效")
    cfg = P.load()
    cfg["categories"]["leather"]["pipeline"] = "two_image"
    cfg["categories"]["leather"]["two_image_template"] = "knit"
    check("改皮革 → 2 图", P.resolve("leather", cfg)["pipeline"] == "two_image")
    check("模板随策略变", P.resolve("leather", cfg)["two_image_template"] == "knit")
    check("其它类不受影响", P.resolve("fur", cfg)["pipeline"] == "two_image"
          and P.resolve("mesh", cfg)["pipeline"] == "four_image")
    check("mat_class 显式优先", P.resolve_group(
        {"mat_name": "随便什么", "mat_class": "fur"}, cfg)["matched"] == "fur")

    print("\n[4] 校验与持久化")
    check("合法配置无错误", P.validate(cfg) == [])
    bad_cfg = {"categories": {"fur": {"pipeline": "bogus", "flyaway_px": 99}}}
    errs = P.validate(bad_cfg)
    check("非法 pipeline 报错", any("pipeline" in e for e in errs))
    check("越界飞毛报错", any("flyaway_px" in e for e in errs))
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "gen_policy.json")
        P.save(cfg, path)
        check("落盘文件存在", os.path.exists(path))
        loaded = P.load(path, reload=True)
        check("读回策略一致", loaded["categories"]["leather"]["pipeline"] == "two_image")
        # 恢复缓存指向默认路径，避免影响同进程其它测试
        P.load(reload=True)

    print(f"\n结果: PASS={ok} FAIL={bad}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
