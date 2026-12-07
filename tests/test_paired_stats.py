#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""配对判定逻辑自测：reports/paired_stats.py 的纯函数。

跑法：
    /c/Users/LINZHANPENG/AppData/Local/Programs/Python/Python311/python tests/test_paired_stats.py

只测统计口径（方向、阈值、符号检验），不读样本、不调端点。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "reports"))

import paired_stats as PS  # noqa: E402

PASS, FAIL = [], []


def check(name, cond, detail=""):
    print(("  ✓ " if cond else "  ✗ ") + name + (("  " + detail) if detail else ""))
    (PASS if cond else FAIL).append(name)


def test_sign_test():
    # 8 降 1 升，双侧精确二项 ≈ 2*C(9,0..1)/2^9 = 2*10/512 = 0.0391
    p, k, n = PS.sign_test([-1.0] * 8 + [1.0])
    check("符号检验 8:1 p≈0.0391", abs(p - 0.0391) < 1e-4, "p=%.4f k=%d n=%d" % (p, k, n))
    p2, _, _ = PS.sign_test([1.0, 1.0, -1.0, -1.0])
    check("符号检验 2:2 p=1.0", abs(p2 - 1.0) < 1e-9, "p=%.4f" % p2)
    p3, _, n3 = PS.sign_test([])
    check("空样本不崩", p3 is None and n3 == 0)


def test_judge_direction():
    # 越小越好：全负 → 改善
    c, note = PS.judge("dLabs", [-3.0, -2.0, -1.5, -2.5, -4.0, -2.2])
    check("越低越好 + 全负 = 改善", c == "改善", note)
    # 越大越好：全负 → 退化
    c, note = PS.judge("seam", [-0.3, -0.2, -0.4, -0.1, -0.35, -0.25])
    check("越高越好 + 全负 = 退化", c == "退化", note)
    # CI 跨 0 → 噪声内（防止「乘 -1 后没重排端点」的回归）
    c, note = PS.judge("dE_p90", [-9.0, -8.0, 7.0, 8.0, 9.0, -1.0, 1.0])
    check("CI 跨 0 = 噪声内", c == "噪声内", note)
    # 全零
    c, _ = PS.judge("detail", [0.0, 0.0, 0.0])
    check("全零差分 = 噪声内", c == "噪声内")


def test_boot_ci():
    v = [1.0, 2.0, 3.0, 4.0, 100.0]
    lo, hi = PS.boot_ci(v, nboot=4000)
    m = float(np.median(v))
    check("bootstrap CI 有序", lo <= hi, "[%.2f, %.2f]" % (lo, hi))
    check("bootstrap CI 覆盖中位数", lo <= m <= hi, "m=%.2f" % m)
    # 单点样本不加宽、不崩
    lo1, hi1 = PS.boot_ci([5.0], nboot=500)
    check("单样本 CI 退化到点", abs(lo1 - 5.0) < 1e-9 and abs(hi1 - 5.0) < 1e-9)


def main():
    print("test_paired_stats")
    test_sign_test()
    test_judge_direction()
    test_boot_ci()
    print("\n通过 %d 条" % len(PASS))
    if FAIL:
        print("失败 %d 条: %s" % (len(FAIL), FAIL))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
