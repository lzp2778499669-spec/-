"""确定型漏画排查（只读，0 次生图）。

问题：12-04 基线里 9 组只有 2 组干净，重试也只救回间歇型。要先分清
「确定型」（同输入反复漏，重发无用）和「间歇型」（同输入时好时坏）。

做法：不重新生成，直接拿磁盘上已有的 AI 原片（raw.png / final_rep*.png /
12-03 备份的 raw.png）复算 uncovered_rate，得到同一样本的多轮观测。

同时算一组可能解释漏画的静态特征（mask 面积/连通块/prompt 段落/swatch 与底图
的色差与纹理差），看能否把「干净」和「污染」分开。

用法：python reports/det_miss_probe.py
输出：reports/det-miss-probe.md / .csv
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

import sample_matrix as SM                     # noqa: E402

BK = os.path.join(HERE, "_v1_backup_20261203_171153", "samples")
SAMP = os.path.join(HERE, "samples")


def load_srv():
    spec = importlib.util.spec_from_file_location("srv", os.path.join(ROOT, "server.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv"] = m
    spec.loader.exec_module(m)
    return m


def read_rgb(path, size):
    im = Image.open(path).convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im, dtype=np.float32)


def lab_of(srv, arr):
    return srv.recompose.rgb_to_lab(np.asarray(arr, dtype=np.float32))


def comps(mask):
    """连通块数量（4 邻域，简单洪水，图不大）。"""
    h, w = mask.shape
    seen = np.zeros_like(mask, bool)
    n = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        n += 1
        st = [(y0, x0)]
        seen[y0, x0] = True
        while st:
            y, x = st.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    st.append((ny, nx))
    return n


def grad_energy(arr, mask):
    """灰度梯度均值：纹理强弱（面料越细碎越高）。"""
    g = np.asarray(Image.fromarray(arr.astype(np.uint8)).convert("L"), np.float32)
    gx = np.abs(np.diff(g, axis=1))[:-1, :]
    gy = np.abs(np.diff(g, axis=0))[:, :-1]
    e = np.zeros_like(g)
    e[:-1, :-1] = gx + gy
    return float(e[mask].mean())


def main():
    srv = load_srv()
    items = {it["id"]: it for it in SM.ITEMS} if hasattr(SM, "ITEMS") else {}
    if not items:                                       # 兼容不同命名
        for name in dir(SM):
            v = getattr(SM, name)
            if isinstance(v, list) and v and isinstance(v[0], dict) and "id" in v[0]:
                items = {it["id"]: it for it in v}
                break

    rows, obs_rows = [], []
    for sid in [f"f{i:02d}" for i in range(1, 9)]:
        d = os.path.join(SAMP, sid)
        if not os.path.isdir(d):
            continue
        base_p = os.path.join(d, "base.png")
        base = Image.open(base_p).convert("RGB")
        size = base.size
        b = np.asarray(base, np.float32)
        lab_b = lab_of(srv, b)

        # 用与生成时相同的方式重建组（含 mask 膨胀），保证 mask 与线上一致
        item = items.get(sid)
        try:
            masks = SM.load_masks(item, size) if hasattr(SM, "load_masks") else None
        except Exception:                                # noqa: BLE001
            masks = None

        # 退化路径：直接用磁盘上的 mask_k.png（与请求里那份同源）
        mask_files = sorted(glob.glob(os.path.join(d, "mask_*.png")))
        for gi, mf in enumerate(mask_files, start=1):
            gm = np.asarray(Image.open(mf).convert("L")) > 127
            if gm.shape != b.shape[:2]:
                gm = np.asarray(Image.open(mf).convert("L").resize(size)) > 127
            area = float(gm.sum())
            if area < 100:
                continue
            bb = np.nonzero(gm)
            bh = bb[0].max() - bb[0].min() + 1
            bw = bb[1].max() - bb[1].min() + 1

            # 静态特征
            l_b = float(np.median(lab_b[..., 0][gm]))
            c_b = float(np.median(np.hypot(lab_b[..., 1], lab_b[..., 2])[gm]))
            e_b = grad_energy(b, gm)

            # swatch：来自样本定义
            pack = "?"
            if item:
                gs = item.get("groups") or [item]
                if gi - 1 < len(gs):
                    pack = gs[gi - 1].get("pack", "?")
            l_f = c_f = e_f = float("nan")
            try:
                alb = SM.pack_albedo(pack)
                fa = np.asarray(alb.convert("RGB"), np.float32)
                lab_f = lab_of(srv, fa)
                l_f = float(np.median(lab_f[..., 0]))
                c_f = float(np.median(np.hypot(lab_f[..., 1], lab_f[..., 2])))
                e_f = grad_energy(fa, np.ones(fa.shape[:2], bool))
            except Exception:                            # noqa: BLE001
                pass

            # 观测：所有可得的 AI 原片
            cands = [("12-04 本轮", os.path.join(d, "raw.png"))]
            for k in (1, 2, 3):
                cands.append((f"历史 rep{k}", os.path.join(d, f"final_rep{k}.png")))
            cands.append(("12-03 备份", os.path.join(BK, sid, "raw.png")))
            for tag, p in cands:
                if not os.path.exists(p):
                    continue
                raw = read_rgb(p, size)
                miss = srv.uncovered_rate(raw, base, gm)
                # 同时给一个「只看彩度」的旁证：raw 在选区内彩度中位
                lab_r = lab_of(srv, raw)
                c_r = float(np.median(np.hypot(lab_r[..., 1], lab_r[..., 2])[gm]))
                obs_rows.append(dict(sid=sid, gi=gi, src=tag, miss=round(float(miss), 4),
                                     chroma_raw=round(c_r, 1)))

            rows.append(dict(
                sid=sid, gi=gi, pack=pack,
                area_px=int(area), area_ratio=round(area / float(gm.size), 4),
                bbox="%dx%d" % (bw, bh), comps=comps(gm),
                L_base=round(l_b, 1), C_base=round(c_b, 1), E_base=round(e_b, 2),
                L_fab=round(l_f, 1) if l_f == l_f else None,
                C_fab=round(c_f, 1) if c_f == c_f else None,
                E_fab=round(e_f, 2) if e_f == e_f else None,
                dL=round(abs(l_b - l_f), 1) if l_f == l_f else None,
                dC=round(abs(c_b - c_f), 1) if c_f == c_f else None,
            ))

    # 汇总每个样本的观测
    by = {}
    for o in obs_rows:
        by.setdefault((o["sid"], o["gi"]), []).append(o)

    L = ["# 确定型漏画排查（只读，0 次生图）\n",
         "口径：`uncovered_rate` = 选区内 `|raw−base|<10` 的像素占比（与生成时同一函数）。",
         "样本来自磁盘上已有的 AI 原片，不重新生成。\n",
         "\n## 1. 同一样本的多轮观测\n",
         "| 组 | 各轮漏画率 | 极差 | 判定 |",
         "|---|---|---:|---|"]
    for (sid, gi), os_ in sorted(by.items()):
        vals = [o["miss"] for o in os_]
        srcs = " / ".join("%s %.1f%%" % (o["src"].replace("12-04 本轮", "本轮")
                                         .replace("12-03 备份", "12-03"), 100 * o["miss"])
                          for o in os_)
        rng = max(vals) - min(vals)
        if len(vals) < 2:
            vd = "单次观测"
        elif rng < 0.10:
            vd = "**确定型**" if min(vals) > 0.15 else "**确定型（干净）**"
        else:
            vd = "间歇型"
        L.append("| %s-g%d | %s | %.1f pp | %s |" % (sid, gi, srcs, 100 * rng, vd))

    L.append("\n## 2. 静态特征（能否解释漏画）\n")
    L.append("| 组 | 面料包 | 选区占比 | 连通块 | L 底→料 | C 底→料 | 纹理 底→料 |")
    L.append("|---|---|---:|---:|---|---|---|")
    for r in rows:
        L.append("| %s-g%d | %s | %.1f%% | %d | %.1f→%s | %.1f→%s | %.2f→%s |" % (
            r["sid"], r["gi"], r["pack"], 100 * r["area_ratio"], r["comps"],
            r["L_base"], r["L_fab"], r["C_base"], r["C_fab"],
            r["E_base"], r["E_fab"]))

    with open(os.path.join(HERE, "det-miss-probe.csv"), "w", encoding="utf-8") as f:
        f.write("sid,gi,pack,area_ratio,comps,L_base,C_base,E_base,L_fab,C_fab,E_fab,dL,dC\n")
        for r in rows:
            f.write(",".join(str(r[k]) for k in
                             ("sid", "gi", "pack", "area_ratio", "comps", "L_base",
                              "C_base", "E_base", "L_fab", "C_fab", "E_fab",
                              "dL", "dC")) + "\n")

    with open(os.path.join(HERE, "det-miss-probe.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
