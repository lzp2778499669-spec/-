"""离线 A/B：新判据下「整片平铺补齐」还会不会被误触发（0 次生图）。

对照三种输入：
  1. f01 本轮原片（AI 铺了大面板、保留包边，铺料 15.2%）
  2. f06 探活原片（AI 真的一点没画，铺料 0.0%）
  3. f06 本轮原片（正常出片，铺料 85.9%）

期望：① 不触发（旧代码会平涂并抹掉包边）；② 触发（应该补）；
③ 不触发。

同时用 `coverage_fill_neutral` 的旧门控（只看 ok 区彩度中位）算一遍作对照，
把「改前 / 改后」的差异摆出来。
"""
from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import ab_c1                                   # noqa: E402


def load_srv():
    spec = importlib.util.spec_from_file_location("srv", os.path.join(ROOT, "server.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv"] = m
    spec.loader.exec_module(m)
    return m


CASES = [
    ("f01", "raw.png", "f01 本轮原片（面板铺了、包边保留）", "partial"),
    ("f06", "probe_raw_replace.png", "f06 探活原片（AI 真没画）", "none"),
    ("f06", "raw.png", "f06 本轮原片（正常出片）", "full"),
]


def main():
    srv = load_srv()
    L = ["# 补齐门控离线 A/B（0 次生图）\n",
         "用磁盘上已有的 AI 原片重跑 `_fill_uncovered`，看门控改动的实际作用范围。\n",
         "\n| 输入 | 铺料比例 | 旧门控（ok 区彩度） | 新门控（铺料<5%） | 实际补齐占比 |",
         "|---|---:|---|---|---:|"]
    for sid, fn, desc, mode in CASES:
        base, gs, _tg, _meta = ab_c1.rebuild_groups(sid)
        p = os.path.join(HERE, "samples", sid, fn)
        if not os.path.exists(p):
            L.append(f"| {desc} | — | 缺文件 {fn} | — | — |")
            continue
        out = Image.open(p).convert("RGB")
        if out.size != base.size:
            out = out.resize(base.size, Image.LANCZOS)
        groups = srv.Handler._groups({"groups": gs}, base.size)

        # 新门控：直接调生产函数
        filled, meta = srv._fill_uncovered(out, base, groups, {})
        ratio = 0.0
        for g in (meta.get("groups") or []):
            ratio += float(g.get("ratio") or 0.0)

        # 铺料比例 + 旧门控复算
        gm = np.zeros((base.size[1], base.size[0]), bool)
        pfs, olds = [], []
        for g in groups:
            m, _a, _bb = srv._group_mask(base, g)
            if m is None:
                continue
            m = np.asarray(m, bool)
            gm |= m
            tgt = None
            try:
                sw = srv.Handler._decode_image(g.get("fabric") or "")
                if sw is not None:
                    tgt = srv._median_rgb(sw)
            except Exception:                      # noqa: BLE001
                pass
            pf, sep = srv.painted_fraction(out, base, m, tgt)
            pfs.append(pf)
            lab_o = srv.recompose.rgb_to_lab(np.asarray(out, np.float32))
            c_o = np.hypot(lab_o[..., 1], lab_o[..., 2])
            b = np.asarray(base, np.float32)
            ok = m & (np.abs(np.asarray(out, np.float32) - b).max(axis=2) >= 10)
            olds.append(float(np.median(c_o[ok])) if ok.sum() > 200 else 0.0)
        pf_all = float(np.mean(pfs)) if pfs else 0.0
        old_trig = any(o < 12.0 for o in olds)          # 旧：ok 区彩度 < 8*1.5
        new_trig = pf_all < 0.05
        L.append("| %s | %.1f%% | %s | %s | %.1f%% |" % (
            desc, 100 * pf_all,
            "触发" if old_trig else "不触发",
            "触发" if new_trig else "不触发",
            100 * ratio))
        # 判定只针对两件已经确定的事：
        #   ① 真没画时必须补（否则整片露原色）；
        #   ② 正常出片时只允许极小面积修补（残差级），不能大面积平涂。
        if mode == "none":
            ok = ratio > 0.5
            why = "真没画 ⇒ 必须补"
        elif mode == "full":
            ok = ratio < 0.05
            why = "正常出片 ⇒ 只允许残差级修补"
        else:
            ok = 0.0 < ratio < 0.35
            why = "部分铺 ⇒ 仍会补包边（diff 口径无条件补），但不是整片重铺"
        print(f"  {'OK ' if ok else 'FAIL'} {desc}: 铺料 {100 * pf_all:.1f}%  "
              f"旧门控 {old_trig}  新门控 {new_trig}  实际补齐 {100 * ratio:.1f}%  ({why})")

    L.append("\n> 旧门控列 = 「着色后 ok 区彩度中位 < 12」就判 AI 没上色（改前逻辑）。")
    L.append("> f01 的 ok 区正好落在保留的橄榄绿包边上（C≈10），改前会被判成没画。")
    L.append("\n**必须说清的边界**：门控只决定「要不要把中性像素并入待补集合」。")
    L.append("`untouched = (diff<thr) & gm` 那部分（f01 的包边正落在里面）是**无条件补**的，")
    L.append("所以 f01 改后仍补 17.6%。补齐本身是符合用户意图的（选区内该 100% 铺料），")
    L.append("但它是**平铺**，细长结构和走线补出来偏平 —— 这是独立的画质问题，门控改不动。")

    with open(os.path.join(HERE, "coverage-gate-ab.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
