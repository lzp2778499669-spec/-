"""「画了但画错色」第二判据：纯函数 + 补齐门控接线验收（零生图额度）。

2026-12-04：painted_fraction 把 f03（AI 画了深灰网眼，非目标白）判成真漏画，
补齐叠白后灰白交错成鳞片状。本测试锁住三件事：
  1. changed_frac / dE_p90 能把「画错色」与「真没画」分开；
  2. 判据必须在补齐前用 AI 原片 —— 补齐后两组的指标都会失真；
  3. `_fill_uncovered` 已接线，命中时整组跳过补齐，开关可回退。
"""
import importlib.util
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FAIL = []


def check(name, cond, detail=""):
    print(f"  {'OK ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAIL.append(name)


def load_srv():
    spec = importlib.util.spec_from_file_location("srv_wrong", os.path.join(ROOT, "server.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv_wrong"] = m
    spec.loader.exec_module(m)
    return m


def make_cases():
    """200×200：底图灰白，中间 120×120 选区。
    none   = 真没画（raw=base）
    wrong  = 画了但画错色（选区改成深灰、结构打碎）
    right  = 正常铺料（选区改成棕褐）
    """
    base = Image.new("RGB", (200, 200), (200, 200, 200))
    mask = Image.new("L", (200, 200), 0)
    ImageDraw.Draw(mask).rectangle([40, 40, 159, 159], fill=255)
    m = np.asarray(mask) > 127
    cases = {}
    raw = base.copy()
    cases["none"] = raw
    raw = base.copy()
    a = np.asarray(raw).copy()
    rng = np.random.default_rng(7)
    noise = rng.integers(-28, 28, size=a[m].shape).astype(np.int16)
    a[m] = np.clip(a[m].astype(np.int16) + noise + np.array([-95, -95, -95]), 0, 255)
    cases["wrong"] = Image.fromarray(a.astype(np.uint8), "RGB")
    raw = base.copy()
    a = np.asarray(raw).copy()
    a[m] = np.array([150, 105, 62], np.uint8)
    cases["right"] = Image.fromarray(a, "RGB")
    return base, m, cases


def main():
    S = load_srv()
    base, mask, cases = make_cases()

    print("\n[1] 纯函数：三类样本")
    # 注意：本判据**不比对目标色**，只看变化量；「正常铺料」也会命中。
    # 生产里靠前置门控 `_ai_blank`（铺料 <5%）挡住 —— 见 [2] 的接线验证。
    for k, raw in cases.items():
        bad, info = S.painted_wrong_color(raw, base, mask)
        print(f"  {k:<6} changed={info['changed']:.3f} dE90={info['de_p90']:.1f} → {bad}")
        check(f"{k} 判据", bad == (k in ("wrong", "right")))

    print("\n[2] 阈值、门控与开关常量")
    check("changed 阈值 0.50", abs(S.WRONG_COLOR_CHANGED_MIN - 0.50) < 1e-9)
    check("dE90 阈值 12.0", abs(S.WRONG_COLOR_DE_P90_MIN - 12.0) < 1e-9)
    check("铺料检查上限 0.15", abs(S.WRONG_COLOR_PAINT_MAX - 0.15) < 1e-9)
    bad, _ = S.painted_wrong_color(cases["wrong"], base, mask, changed_min=1.01)
    check("阈值可调（提高后不命中）", not bad)
    bad, _ = S.painted_wrong_color(None, base, mask)
    check("异常输入返回 False", not bad)
    # 正常铺料的样本铺料率高，前置门控不会让判据执行
    pf, sep = S.painted_fraction(cases["right"], base, mask, (150, 105, 62))
    print(f"  right 铺料率={pf:.1%} sep={sep:.1f}")
    check("正常铺料 → 前置门控不触发", pf >= 0.05 and sep >= S.UNCOVERED_SEP_MIN)

    print("\n[3] 真实样本：f03（画错色）vs f08（真没画）")
    for sid, expect in (("f03", True), ("f08", False)):
        d = os.path.join(ROOT, "reports", "samples", sid)
        bp = os.path.join(d, "base.png")
        rp = os.path.join(d, "raw.png")
        mp = os.path.join(d, "mask_1.png")
        if not (os.path.exists(bp) and os.path.exists(rp) and os.path.exists(mp)):
            print(f"  {sid} 样本缺失，跳过")
            continue
        b = Image.open(bp).convert("RGB")
        r = Image.open(rp).convert("RGB").resize(b.size, Image.LANCZOS)
        mm = np.asarray(Image.open(mp).convert("L").resize(b.size)) > 127
        bad, info = S.painted_wrong_color(r, b, mm)
        print(f"  {sid} changed={info['changed']:.3f} dE90={info['de_p90']:.1f} → {bad}")
        check(f"{sid} 真实样本", bad == expect)

    print("\n[4] 接线：`_fill_uncovered` 命中时跳过补齐")
    src = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
    check("判据接到 add 之前", src.find("painted_wrong_color(") < src.find("add = gm & (c_o < c_thr)"))
    check("命中后 continue", '"skipped_wrong_color": True' in src and "跳过补齐，保留 AI 原片" in src)
    check("开关名存在", 'coverage_fill_wrong_color_guard' in src)
    check("铺料门控用 WRONG_COLOR_PAINT_MAX（非 _ai_blank）",
          "_pf < WRONG_COLOR_PAINT_MAX" in src and "if (_ai_blank and _psep" not in src)

    print("\n[5] 真实新样本：f03 新生成一片（铺料 5.74% 越过旧的 5% 门控）")
    d = os.path.join(ROOT, "reports", "f03_gate_e2e")
    # raw_1.png 在 15:52 的 --n 1 补跑中被覆盖成 3.45% 的新片；
    # 5.74% 边界样本已备份为 raw_1_v1.png。优先读备份，缺失时回退。
    rp = os.path.join(d, "raw_1_v1.png")
    if not os.path.exists(rp):
        rp = os.path.join(d, "raw_1.png")
    mp = os.path.join(ROOT, "reports", "samples", "f03", "mask_1.png")
    if os.path.exists(rp) and os.path.exists(mp):
        sys.path.insert(0, os.path.join(ROOT, "reports"))
        import sample_matrix as SM
        item = next(m for m in SM.M if m["id"] == "f03")
        b = SM.load_base(item["base"])
        masks = SM.part_masks(item["base"])
        gs, _, used = SM.build_groups(item, masks, b.size, False)
        mm = np.asarray(used[0], dtype=bool)
        tgt = S._median_rgb(S.Handler._decode_image(gs[0]["fabric"]))
        r = Image.open(rp).convert("RGB").resize(b.size, Image.LANCZOS)
        bad, info = S.painted_wrong_color(r, b, mm)
        pf, sep = S.painted_fraction(r, b, mm, tgt)
        print(f"  新片 paint={pf:.2%} sep={sep:.1f} changed={info['changed']:.1%} "
              f"dE90={info['de_p90']:.1f} → wrong={bad}")
        check("判据本体命中", bad)
        check("铺料越过旧 5% 门控", pf >= 0.05)
        check("落入新 15% 检查范围", pf < S.WRONG_COLOR_PAINT_MAX)

    if FAIL:
        print(f"\nFAIL {len(FAIL)}: " + "、".join(FAIL))
        return 1
    print("\n全部通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
