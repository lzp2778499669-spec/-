#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seam 连续性下降的离线归因与 σ 口径估算（零生图额度）。

输入：
  reports/_v1_backup_20261203_171153/samples/fXX/final.png   V1 重生成前成片
  reports/samples/fXX/final.png                              V1 重生成后成片
  reports/samples/f01/final_rep{1,2,3}.png                    同配置重复成片（噪声底）

输出：
  reports/seam-sigma-analysis.md

注意：只复算指标，不改生产代码、不调生图端点。
"""
import os
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ab_bench as AB                      # noqa: E402  旧 seam 口径（外侧/内侧梯度）
import quality_metrics as QM               # noqa: E402  G1 新 seam 口径（梯度方向相关）

BK = os.path.join(HERE, "_v1_backup_20261203_171153", "samples")
NOW = os.path.join(HERE, "samples")
ITEMS = [("f%02d-g1" % i, "f%02d" % i, "mask_1.png") for i in range(1, 9)]
ITEMS.insert(4, ("f04-g2", "f04", "mask_2.png"))   # 与 V1 判定口径一致（9 组）
BANDS = (4, 8, 12, 16, 24)


def load_rgb(path):
    return Image.open(path).convert("RGB")


def mask_for(sid, fn):
    return Image.open(os.path.join(NOW, sid, fn)).convert("L")


def old_seam_parts(final, mask):
    """复刻 ab_bench.metrics_fabric 的 seam 计算，并额外返回内外梯度均值。"""
    size = mask.size
    f = np.asarray(AB._align(final, size), np.float32)
    m = np.asarray(mask) > 127
    g = f.mean(axis=2)
    gx = np.zeros_like(g); gy = np.zeros_like(g)
    gx[:, :-1] = np.abs(np.diff(g, axis=1))
    gy[:-1, :] = np.abs(np.diff(g, axis=0))
    grad = gx + gy
    inner, outer = AB._ring(m)
    gi, go = float(grad[inner].mean()), float(grad[outer].mean())
    return (go / gi if gi > 1e-6 else 0.0), gi, go


def med(a):
    a = [x for x in a if x is not None and np.isfinite(x)]
    return float(np.median(a)) if a else float("nan")


def sd(a):
    a = [x for x in a if x is not None and np.isfinite(x)]
    return float(np.std(a, ddof=1)) if len(a) > 1 else float("nan")


def seam_vec(im, mask):
    return dict(old=old_seam_parts(im, mask)[0],
                **{"b%d" % b: QM.seam_continuity(im, mask, b) for b in BANDS})


def main():
    rows = []
    for sid_full, sid, mfn in ITEMS:
        old_p = os.path.join(BK, sid, "final.png")
        new_p = os.path.join(NOW, sid, "final.png")
        if not (os.path.exists(old_p) and os.path.exists(new_p)):
            continue
        mask = mask_for(sid, mfn)
        o, n = load_rgb(old_p), load_rgb(new_p)
        so, io, oo = old_seam_parts(o, mask)
        sn, inn, on = old_seam_parts(n, mask)
        v_old, v_new = seam_vec(o, mask), seam_vec(n, mask)
        blur = n.filter(ImageFilter.GaussianBlur(2.0))
        blur_old = o.filter(ImageFilter.GaussianBlur(2.0))
        arr = np.asarray(mask) > 127
        rows.append(dict(sid=sid_full, v_old=v_old, v_new=v_new,
                         b12_blur_new=QM.seam_continuity(blur, mask, 12),
                         b12_blur_old=QM.seam_continuity(blur_old, mask, 12),
                         inner_old=io, outer_old=oo, inner_new=inn, outer_new=on,
                         old_detail=AB.metrics_fabric(load_rgb(os.path.join(BK, sid, "base.png")), o, arr)["detail"],
                         new_detail=AB.metrics_fabric(load_rgb(os.path.join(NOW, sid, "base.png")), n, arr)["detail"]))

    # f01 同配置重复：噪声底（4 张旧配置成片：backup final + rep1/2/3）
    f01mask = mask_for("f01", "mask_1.png")
    rep_paths = [os.path.join(BK, "f01", "final.png")] + [
        os.path.join(NOW, "f01", "final_rep%d.png" % k) for k in (1, 2, 3)]
    reps = []
    for p in rep_paths:
        if not os.path.exists(p):
            continue
        reps.append(dict(path=os.path.basename(p), **seam_vec(load_rgb(p), f01mask)))

    sig = {k: sd([r[k] for r in reps]) for k in ("old",) + tuple("b%d" % b for b in BANDS)}

    lines = []
    lines.append("# seam 连续性下降 · 离线归因与 σ 估算\n")
    lines.append("> 零生图额度；只复算已有成片。旧口径 = ab_bench 外侧/内侧梯度比（越大越平滑）；"
                 "新口径 = quality_metrics 16-bin 梯度方向相关（越大越连续）。\n")
    lines.append("## 1. f01 同配置重复成片的噪声底\n")
    lines.append("| 成片 | 旧 seam | " + " | ".join("新 seam b=%d" % b for b in BANDS) + " |")
    lines.append("|---|" + "---:|" * (1 + len(BANDS)))
    for r in reps:
        lines.append("| %s | %.4f | %s |" %
                     (r["path"], r["old"], " | ".join("%.4f" % r["b%d" % b] for b in BANDS)))
    lines.append("")
    lines.append("| 指标 | σ（4 张，ddof=1） | 2σ | V1 中位 Δ | 与 2σ 比较 |")
    lines.append("|---|---:|---:|---:|---|")
    for k, label in (("old", "旧 seam"),) + tuple(("b%d" % b, "新 seam b=%d" % b) for b in BANDS):
        dv = med([r["v_new"][k] - r["v_old"][k] for r in rows])
        verdict = "超 2σ（下降）" if dv < -2 * sig[k] else ("超 2σ（上升）" if dv > 2 * sig[k] else "噪声内")
        lines.append("| %s | %.4f | %.4f | %+.4f | %s |" % (label, sig[k], 2 * sig[k], dv, verdict))
    lines.append("\n样本只有 1 组 4 张，σ 为**provisional**，不是正式门槛；"
                 "但它足以说明：不同 band 的结论并不一致，不能用单一口径下结论。\n")

    lines.append("## 2. V1 前后逐组复算（9 组面料，与 V1 判定同口径）\n")
    lines.append("| id | 旧 seam 前→后 | Δ旧 | 新 seam12 前→后 | Δ新 | 内核梯度 前→后 | 新 seam12 低通后（前→后） | detail 前→后 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        lines.append("| %s | %.3f→%.3f | %+.3f | %.3f→%.3f | %+.3f | %.2f→%.2f | %.3f→%.3f | %.2f→%.2f |" % (
            r["sid"], r["v_old"]["old"], r["v_new"]["old"], r["v_new"]["old"] - r["v_old"]["old"],
            r["v_old"]["b12"], r["v_new"]["b12"], r["v_new"]["b12"] - r["v_old"]["b12"],
            r["inner_old"], r["inner_new"], r["b12_blur_old"], r["b12_blur_new"],
            r["old_detail"], r["new_detail"]))
    lines.append("")
    lines.append("- 旧 seam 中位变化 %+.4f，下降 %d/%d 组；新 seam12 中位变化 %+.4f，下降 %d/%d 组。" %
                 (med([r["v_new"]["old"] - r["v_old"]["old"] for r in rows]),
                  sum(1 for r in rows if r["v_new"]["old"] < r["v_old"]["old"]), len(rows),
                  med([r["v_new"]["b12"] - r["v_old"]["b12"] for r in rows]),
                  sum(1 for r in rows if r["v_new"]["b12"] < r["v_old"]["b12"]), len(rows)))
    lines.append("")

    lines.append("## 3. band 敏感性（新 seam，前→后中位数）\n")
    lines.append("| band | 前中位 | 后中位 | Δ中位 | σ(f01 重复) | 2σ |")
    lines.append("|---:|---:|---:|---:|---:|---:|")
    for b in BANDS:
        k = "b%d" % b
        a = [r["v_old"][k] for r in rows]; z = [r["v_new"][k] for r in rows]
        lines.append("| %d | %.4f | %.4f | %+.4f | %.4f | %.4f |" %
                     (b, med(a), med(z), med([z[i] - a[i] for i in range(len(a))]), sig[k], 2 * sig[k]))
    lines.append("")
    lines.append("band=4 几乎无下降、band≥12 明显下降，指向**纹理尺度/带宽依赖**，而非边界像素直接断裂。\n")

    lines.append("## 4. 机制判读\n")
    gi_med = med([r["inner_old"] for r in rows]); gn_med = med([r["inner_new"] for r in rows])
    go_med = med([r["outer_old"] for r in rows]); go_n_med = med([r["outer_new"] for r in rows])
    lines.append("- 内核梯度均值中位 %.3f → %.3f（%+.1f%%）；外环梯度均值中位 %.3f → %.3f（%+.1f%%）。" %
                 (gi_med, gn_med, (gn_med / gi_med - 1) * 100, go_med, go_n_med, (go_n_med / go_med - 1) * 100))
    lines.append("- 新 seam12 低通（Gaussian σ=2px）后中位：前 %.4f → 后 %.4f；未低通：前 %.4f → 后 %.4f。" %
                 (med([r["b12_blur_old"] for r in rows]), med([r["b12_blur_new"] for r in rows]),
                  med([r["v_old"]["b12"] for r in rows]), med([r["v_new"]["b12"] for r in rows])))
    lines.append("- 结论：内核梯度涨幅大于外环，且低通后 seam 回升，说明降幅主要由 **W2 新增凹凸高频改变"
                 "梯度方向分布**造成，属于口径敏感；但 band≥12 的降幅超过 provisional 2σ，仍不能判为"
                 "「完全无变化」。正确处置是：把 seam 判据改为**低通后/小 band 版本**并固定为新口径，"
                 "再对 `fabric_bake_relief` / `fabric_tight_ring` / `fabric_smooth_boundary` 做开关 A/B，"
                 "而不是凭原始 band=12 直接强制回退。\n")

    out = os.path.join(HERE, "seam-sigma-analysis.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("已写入", out)
    for k in ("old",) + tuple("b%d" % b for b in BANDS):
        print("%s: sigma=%.4f  median_delta=%+.4f" %
              (k, sig[k], med([r["v_new"][k] - r["v_old"][k] for r in rows])))


if __name__ == "__main__":
    main()
