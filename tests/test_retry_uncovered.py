"""漏画重试（retry_on_uncovered）验收：纯函数度量 + 接线默认值。

零生图额度：合成图 + 读源码常量。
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


def _img(arr):
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")


def test_uncovered_rate():
    print("\n[1] uncovered_rate 度量")
    import server as S

    W = H = 60
    base = np.full((H, W, 3), 120, np.float32)
    mask = np.zeros((H, W), bool)
    mask[10:50, 10:50] = True

    same = S.uncovered_rate(_img(base.copy()), _img(base.copy()), mask)
    check("整片没动 → 1.0", abs(same - 1.0) < 1e-6, f"{same:.4f}")

    diff = base.copy()
    diff[mask] = [30, 30, 30]
    changed = S.uncovered_rate(_img(diff), _img(base), mask)
    check("整片都改 → 0.0", changed < 1e-6, f"{changed:.4f}")

    half = base.copy()
    half[10:30, 10:50] = [30, 30, 30]
    r = S.uncovered_rate(_img(half), _img(base), mask)
    check("改一半 → ≈0.5", abs(r - 0.5) < 0.03, f"{r:.4f}")

    # 只差 5（<10）算没动；差 20 算动了
    tiny = base.copy()
    tiny[mask] = 125
    check("差 5 仍算没动", S.uncovered_rate(_img(tiny), _img(base), mask) > 0.99)
    big = base.copy()
    big[mask] = 140
    check("差 20 算改动", S.uncovered_rate(_img(big), _img(base), mask) < 1e-6)

    check("空 mask → 0.0", S.uncovered_rate(_img(base), _img(base),
                                            np.zeros((H, W), bool)) == 0.0)
    small = _img(np.zeros((10, 10, 3), np.float32))
    check("尺寸不一致 → 0.0（不炸）",
          S.uncovered_rate(small, _img(base), mask) == 0.0)

    # 掩码外的不动不影响结果
    out = base.copy()
    out[:, :] = [30, 30, 30]
    out[10:50, 10:50] = base[10:50, 10:50]
    check("只看选区内", S.uncovered_rate(_img(out), _img(base), mask) > 0.99)


def test_expects_color_change():
    print("\n[2] expects_color_change：区分「漏画」和「本来就该不变」")
    import server as S

    mask = np.zeros((40, 40), bool)
    mask[5:35, 5:35] = True
    white = _img(np.full((40, 40, 3), 246, np.float32))

    # c18 白→白：不该重试
    d_same = S.expects_color_change(white, mask, np.array([255, 255, 255], np.float32))
    check("白→白 < 常量 12（不重试）", d_same < S.UNCOVERED_EXPECT_MIN, f"{d_same:.1f}")

    # 白→深红：该重试
    d_big = S.expects_color_change(white, mask, np.array([139, 26, 26], np.float32))
    check("白→深红 > 常量 12（重试）", d_big > S.UNCOVERED_EXPECT_MIN, f"{d_big:.1f}")

    # 目标未知：宁可重试（999），不能让端点漏画悄悄过关
    check("目标未知 → 999", S.expects_color_change(white, mask, None) >= 900)

    # 只取选区内的中位色，不被选区外带偏
    im = np.full((40, 40, 3), 20, np.float32)
    im[5:35, 5:35] = 240
    d = S.expects_color_change(_img(im), mask, np.array([240, 240, 240], np.float32))
    check("选区外暗区不影响判定", d < 3.0, f"{d:.1f}")


def test_retry_decision():
    print("\n[3] retry_decision：间歇型重发、确定型收手")
    import server as S

    d = S.retry_decision
    check("首次 → 发", d([], 0.20, 2)[0] is True)
    check("达标 → 停", d([0.05], 0.20, 2) == (False, "达标"))
    check("超标首轮 → 重发", d([0.40], 0.20, 2)[0] is True)

    # f01 实测：40.0 / 40.5 / 42.1 —— 相邻差 <3pp，认作确定型
    go, why = d([0.4001, 0.4046], 0.20, 2)
    check("两次几乎一样 → 停（确定型）", go is False and "确定" in why, why)

    # f06 实测：54% → 4.2% —— 差异大，值得再发
    go, _ = d([0.54, 0.042], 0.20, 2)
    check("两次差别大 → 但已达标所以停", go is False)
    go, _ = d([0.54, 0.31], 0.20, 2)
    check("两次差别大且都超标 → 继续发", go is True)

    check("次数用尽 → 停", d([0.40, 0.60], 0.20, 1)[0] is False)
    check("max=0 → 不重发", d([0.40], 0.20, 0)[1] == "次数用尽")


def test_wiring():
    print("\n[4] 接线与默认值")
    src = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()

    check("有 retry_on_uncovered 开关",
          'req.get("retry_on_uncovered", True)' in src)
    check("默认漏画阈值 0.20", 'req.get("retry_uncovered_thr", 0.20)' in src)
    check("默认最多重发 2 次", 'req.get("retry_uncovered_max", 2)' in src)
    check("有时间预算", 'req.get("retry_uncovered_budget"' in src)
    check("阈值常量 10px 差异", re.search(r"UNCOVERED_DIFF_THR = 10\.0", src) is not None)
    check("常量 12 为「该变」下限",
          re.search(r"UNCOVERED_EXPECT_MIN = 12\.0", src) is not None)
    check("重发时打日志", "[漏画重试]" in src)
    check("确定型收手有日志", "确定性漏画" in src)
    check("info 里回传漏画率", '"uncovered_rate"' in src)
    # 重试必须夹在「拿原片」和「区域锁」之间，绝不能发生在 raw_out 之后的重绘里
    i_gen = src.find("for _attempt in range(_retry_max + 1):")
    i_raw = src.find("raw_out = out.copy()")
    check("重试在取 raw 之前", 0 < i_gen < i_raw, f"gen={i_gen} raw={i_raw}")


def main():
    test_uncovered_rate()
    test_expects_color_change()
    test_retry_decision()
    test_wiring()
    print()
    if FAIL:
        print(f"失败 {len(FAIL)} 项：{FAIL}")
        return 1
    print("全部通过")
    return 0


if __name__ == "__main__":
    sys.exit(main())
