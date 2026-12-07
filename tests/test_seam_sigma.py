"""seam 噪声底 σ 固定验收（2026-12-04）。

零生图额度：只读源码常量 + 复算 4 组重复成片的 σ，验证与固定值一致。

背景：seam 曾因「无 σ 口径」无法判定是否强制回退（regression.md）。
本测试锁住三件事：
  1. 三口径 σ 已写回 v1_compare.SIGMA / paired_stats.SIGMA_MEAS，值来自
     4 组重复成片的 pooled ddof=1；
  2. 口径归属正确：CSV 的旧口径配旧 σ，验收口径 lp12 配 lp12 σ，不互换；
  3. 配对判定 judge() 不读 SIGMA_MEAS —— 防止有人把单样本 2σ 拿去卡
     n 组中位数（那正是 paired_stats.py 要纠正的错误口径）。
"""
import json
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "reports"))

FAIL = []


def check(name, cond, detail=""):
    print(f"  {'OK ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAIL.append(name)


def test_sigma_values():
    print("\n[1] σ 已写回且值正确")
    import v1_compare as VC
    import paired_stats as PS

    # v1_compare 的 seam_continuity 是 CSV 旧口径
    check("v1_compare 旧口径 σ=0.0441", abs(VC.SIGMA["seam_continuity"] - 0.0441) < 1e-9,
          f"实际 {VC.SIGMA['seam_continuity']}")
    check("paired_stats 旧口径 σ=0.0441", abs(PS.SIGMA_MEAS["seam"] - 0.0441) < 1e-9)
    check("paired_stats b8 σ=0.0456", abs(PS.SIGMA_MEAS["seam_b8"] - 0.0456) < 1e-9)
    check("paired_stats lp12 σ=0.0462", abs(PS.SIGMA_MEAS["seam_b12lp"] - 0.0462) < 1e-9)
    check("不再是 None/无σ", VC.SIGMA["seam_continuity"] > 0 and PS.SIGMA_MEAS["seam"] > 0)


def test_sigma_from_repeats():
    print("\n[2] σ 可由 4 组重复成片复算得到（口径与来源绑定）")
    import quality_metrics as QM
    import ab_bench as AB

    cached = os.path.join(ROOT, "reports", "seam_sigma_pooled_20261204.json")
    with open(cached, encoding="utf-8") as fh:
        data = json.load(fh)
    for k in ("old", "b8", "lp12"):
        check(f"{k} 缓存有 4 组", len(data[k]["per_group"]) == 4)
        check(f"{k} df=9", data[k]["df"] == 9)

    # 独立复算 f01 一组的 lp12 σ，确认口径函数没被改坏
    d = os.path.join(ROOT, "reports", "samples", "f01")
    mask = Image.open(os.path.join(d, "mask_1.png")).convert("L")
    vals = []
    for s in ("", "_rep1", "_rep2", "_rep3"):
        im = Image.open(os.path.join(d, "final%s.png" % s)).convert("RGB")
        bl = im.filter(ImageFilter.GaussianBlur(2.0))
        vals.append(QM.seam_continuity(bl, mask, 12) or 0.0)
    sig = float(np.std(vals, ddof=1))
    cached_f01 = data["lp12"]["per_group"]["f01"]["sigma"]
    check("f01 lp12 σ 复算一致", abs(sig - cached_f01) < 1e-3,
          f"复算 {sig:.4f} vs 缓存 {cached_f01:.4f}")
    # 三口径 σ 不相等 —— 若相等说明口径串了
    sigs = [data[k]["pooled_sigma"] for k in ("old", "b8", "lp12")]
    check("三口径 σ 未串线", len(set(round(s, 4) for s in sigs)) == 3)


def test_no_single_sample_sigma_in_judge():
    print("\n[3] 配对判定口径守恒")
    import paired_stats as PS
    src = open(os.path.join(ROOT, "reports", "paired_stats.py"), encoding="utf-8").read()
    # judge() 函数体内不得出现 SIGMA_MEAS（单样本 σ 不能卡 n 组中位数）
    body = src[src.index("def judge("):src.index("def seam_vec(")]
    check("judge() 不读 SIGMA_MEAS", "SIGMA_MEAS" not in body)
    check("SIGMA_MEAS 注释声明不参与判定", "不读 SIGMA_MEAS" in src)
    # 验收口径在 quality_metrics 里写明
    qm = open(os.path.join(ROOT, "quality_metrics.py"), encoding="utf-8").read()
    check("seam_continuity_lp 是验收口径", "面料页的**验收口径**" in qm)


def test_ab_rejudge_consistency():
    print("\n[4] seam A/B 重判：口径矛盾被正确检出")
    import csv as _csv
    p = os.path.join(ROOT, "reports", "seam_ab_rejudge_20261204.csv")
    check("重判 CSV 存在", os.path.isfile(p))
    if not os.path.isfile(p):
        return
    with open(p, encoding="utf-8") as fh:
        rows = list(_csv.DictReader(fh))
    seam = {r["config"]: float(r["median_delta"]) for r in rows
            if r["metric"] == "seam_b12lp"}
    detail = {r["config"]: float(r["median_delta"]) for r in rows
              if r["metric"] == "detail"}
    # 核心结论：验收口径下无配置超 2σ
    check("验收口径无配置超 2σ", all(abs(v) <= 2 * 0.0462 + 1e-9 for v in seam.values()),
          f"max |Δ|={max(abs(v) for v in seam.values()):.4f}")
    # pbr_off 的 detail 代价超 2σ，是「不值得」的证据
    check("pbr_off detail 代价超 2σ", detail.get("pbr_off", 0) < -0.12,
          f"{detail.get('pbr_off')}")
    # ring_off 在验收口径下不利
    check("ring_off 验收口径为负", seam.get("ring_off", 1) < 0, f"{seam.get('ring_off')}")


if __name__ == "__main__":
    test_sigma_values()
    test_sigma_from_repeats()
    test_no_single_sample_sigma_in_judge()
    test_ab_rejudge_consistency()
    print("\n" + ("FAIL: " + ", ".join(FAIL) if FAIL else "ALL PASS"))
    raise SystemExit(1 if FAIL else 0)
