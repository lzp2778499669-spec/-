"""「AI 到底铺没铺料」判据（painted_fraction）回归测试。

背景（2026-12-04，零额度排查 + 高倍目检）：
  旧的 `uncovered_rate`（|raw−base|<10）把两类完全不同的事算成同一个数 ——
    ① AI 真的没画：f06 探活原片 miss 78.7% / 铺料 0.0%；
    ② AI 画了主面板，但按「保留结构线」的指令没动包边/缝线：f01 大三角面板已是
       棕色荔枝纹，包边仍是原样，miss 39.7% / 铺料 15.2%。
  两者 miss 都在 40% 上下。误判成①的后果不是白等一次重发，而是整片平铺补齐
  把 AI 保留下来的包边和走线一起抹掉 —— 成片比 AI 原片更差（已目检确认）。

本测试锁住三件事：
  1. 「真没画」与「部分铺」在铺料口径上分得开，在差异口径上分不开；
  2. 目标色与底图色度太近（白→白）时返回小 sep，调用方能据此回退；
  3. 重试与补齐两处都接线到这个判据，且新阈值有默认值。
"""
import os
import re
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PIL import Image, ImageDraw                             # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  {'OK ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAIL.append(name)


def load_srv():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "srv_paint", os.path.join(ROOT, "server.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv_paint"] = m
    spec.loader.exec_module(m)
    return m


# 底材橄榄绿（模拟 f01 的皮革区原色），目标色棕褐
BASE_RGB = (120, 128, 96)
TRIM_RGB = (120, 128, 96)          # 包边：AI 按指令保留，与底图同色
TARGET_RGB = (150, 105, 62)        # 面料目标色，色度明显不同
WHITE = (250, 250, 250)


def make_case(mode):
    """造一张 200x200 图：中间 120x120 是「面板」，外面一圈是「包边」。

    mode:
      none      —— raw 与 base 完全相同（AI 一点没画）
      panel     —— 只把面板刷成目标色，包边保留（f01 的真实情形）
      full      —— 面板和包边都刷成目标色
    """
    base = Image.new("RGB", (200, 200), BASE_RGB)
    raw = base.copy()
    mask = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(mask).rectangle([40, 40, 159, 159], fill=255)   # 含包边的整个部件
    panel = [60, 60, 139, 139]                                     # 内部面板
    if mode in ("panel", "full"):
        ImageDraw.Draw(raw).rectangle(panel, fill=TARGET_RGB)
    if mode == "full":
        ImageDraw.Draw(raw).rectangle([40, 40, 159, 159], fill=TARGET_RGB)
    return base, raw, np.asarray(mask) > 127


def main():
    srv = load_srv()
    print("\n[1] 三种情形：差异口径 vs 铺料口径")
    res = {}
    for mode in ("none", "panel", "full"):
        base, raw, mask = make_case(mode)
        miss = srv.uncovered_rate(raw, base, mask)
        painted, sep = srv.painted_fraction(raw, base, mask, TARGET_RGB)
        res[mode] = (miss, painted, sep)
        print(f"  {mode:6s} 差异口径 miss {100 * miss:5.1f}%  "
              f"铺料 {100 * painted:5.1f}%  sep {sep:.1f}")

    check("真没画 → 铺料≈0", res["none"][1] < 0.02, f"{100 * res['none'][1]:.1f}%")
    check("真没画 → 差异口径也很高", res["none"][0] > 0.9,
          f"{100 * res['none'][0]:.1f}%")
    check("全铺 → 铺料≈100%", res["full"][1] > 0.95, f"{100 * res['full'][1]:.1f}%")
    check("全铺 → 差异口径≈0", res["full"][0] < 0.05, f"{100 * res['full'][0]:.1f}%")
    # 关键：面板铺了、包边保留 —— 差异口径把它和「真没画」看成同一档，
    # 铺料口径能把两者分开。
    check("部分铺 → 差异口径仍偏高（旧判据会误判）", res["panel"][0] > 0.4,
          f"{100 * res['panel'][0]:.1f}%")
    check("部分铺 → 铺料明显大于 0（新判据认得出画了）", res["panel"][1] > 0.1,
          f"{100 * res['panel'][1]:.1f}%")
    check("部分铺与真没画在铺料口径上分得开",
          res["panel"][1] - res["none"][1] > 0.1,
          f"{100 * res['panel'][1]:.1f}% vs {100 * res['none'][1]:.1f}%")
    check("三种情形 sep 一致且足够大", all(r[2] > 8 for r in res.values()),
          f"{[round(r[2], 1) for r in res.values()]}")

    print("\n[2] 边界：目标色与底图太接近（白→白）")
    base = Image.new("RGB", (200, 200), WHITE)
    raw = base.copy()
    ImageDraw.Draw(raw).rectangle([40, 40, 159, 159], fill=(244, 244, 243))
    mask = np.zeros((200, 200), bool)
    mask[40:160, 40:160] = True
    pf, sep = srv.painted_fraction(raw, base, mask, (250, 250, 246))
    check("白→白 的 sep 小于阈值", sep < srv.UNCOVERED_SEP_MIN, f"sep {sep:.1f}")
    check("sep 小时调用方应回退（函数本身仍返回 0–1）", 0.0 <= pf <= 1.0,
          f"{100 * pf:.1f}%")

    print("\n[3] 边界：入参异常不抛")
    base, raw, mask = make_case("panel")
    check("target 为 None → (0,0)", srv.painted_fraction(raw, base, mask, None) == (0.0, 0.0))
    check("掩码全空 → (0,0)",
          srv.painted_fraction(raw, base, np.zeros_like(mask), TARGET_RGB) == (0.0, 0.0))
    check("尺寸不一致 → (0,0)",
          srv.painted_fraction(Image.new("RGB", (50, 50)), base, mask, TARGET_RGB)
          == (0.0, 0.0))

    print("\n[4] 接线与默认值")
    src = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
    check("重试循环用了 painted_fraction",
          re.search(r"_painted, _psep = painted_fraction\(", src) is not None)
    check("补齐门控用了 painted_fraction",
          re.search(r"_pf, _psep = painted_fraction\(o, base, gm, _tgt_rgb\)", src) is not None)
    check("补齐门控不再只看彩度中位",
          "or float(np.median(c_o[ok0])) < c_thr * 1.5\n" not in src.split("_pf, _psep")[1][:2000]
          or "_ai_blank = (ok0.sum()" in src)
    check("重试阈值默认 UNPAINTED_THR",
          'req.get("retry_unpainted_thr", UNPAINTED_THR)' in src)
    check("补齐铺料下限默认 0.05",
          'req.get("coverage_fill_min_painted", 0.05)' in src)
    check("UNPAINTED_THR 默认 0.95", abs(srv.UNPAINTED_THR - 0.95) < 1e-9)
    check("UNCOVERED_SEP_MIN 默认 4.0", abs(srv.UNCOVERED_SEP_MIN - 4.0) < 1e-9)
    check("差异口径仍保留作诊断（info 里回传）",
          'info["uncovered_rate"]' in src and 'info["unpainted_rate"]' in src)

    print(f"\n{'全部通过' if not FAIL else '失败 %d 项: %s' % (len(FAIL), FAIL)}")
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
