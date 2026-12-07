"""漏画位置稳定性：两次独立生成「没变」的像素是不是同一批（只读，0 次生图）。

如果两次独立生成的漏画区高度重叠（IoU 高）→ 漏画由**固定的几何位置**决定，
重发不可能改善；如果重叠很低 → 逐次随机，重发有效。

同时对每个「稳定漏画区」查它到底是什么：被别的部件压住？在 mask 边界？
还是本来就和底图同色（低对比目标，指标本身测不出变化）。
"""
from __future__ import annotations

import glob
import importlib.util
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, ROOT)

BK = os.path.join(HERE, "_v1_backup_20261203_171153", "samples")
SAMP = os.path.join(HERE, "samples")


def load_srv():
    spec = importlib.util.spec_from_file_location("srv", os.path.join(ROOT, "server.py"))
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv"] = m
    spec.loader.exec_module(m)
    return m


def read(path, size):
    im = Image.open(path).convert("RGB")
    if im.size != size:
        im = im.resize(size, Image.LANCZOS)
    return np.asarray(im, np.float32)


def main():
    srv = load_srv()
    L = ["# 漏画位置稳定性（只读，0 次生图）\n",
         "对每个样本比较**两次独立生成**（今天 vs 12-03 备份）中「选区没变」的像素集合。",
         "IoU 高 = 位置固定，重发无解；IoU 低 = 逐次随机，重发有效。\n",
         "\n| 组 | 今日漏画 | 12-03 漏画 | 交集 | 并集 | IoU | 只今日 | 判定 |",
         "|---|---:|---:|---:|---:|---:|---:|---|"]
    rows = []
    for sid in [f"f{i:02d}" for i in range(1, 9)]:
        d = os.path.join(SAMP, sid)
        bp, rp = os.path.join(d, "base.png"), os.path.join(d, "raw.png")
        kp = os.path.join(BK, sid, "raw.png")
        if not (os.path.exists(bp) and os.path.exists(rp) and os.path.exists(kp)):
            continue
        base = Image.open(bp).convert("RGB")
        size = base.size
        b = read(bp, size)
        r1 = read(rp, size)
        r2 = read(kp, size)
        for mf in sorted(glob.glob(os.path.join(d, "mask_*.png"))):
            gm = np.asarray(Image.open(mf).convert("L")) > 127
            if gm.shape != b.shape[:2]:
                gm = np.asarray(Image.open(mf).convert("L").resize(size)) > 127
            if gm.sum() < 100:
                continue
            d1 = np.abs(r1 - b).max(axis=2) < 10
            d2 = np.abs(r2 - b).max(axis=2) < 10
            a, c = d1 & gm, d2 & gm
            inter = int((a & c).sum())
            union = int((a | c).sum())
            iou = inter / union if union else 0.0
            only1 = int((a & ~c).sum())
            left1 = float((c & ~a).sum()) / max(1, gm.sum())
            if iou > 0.6:
                vd = "**位置固定**"
            elif iou > 0.35:
                vd = "部分固定"
            else:
                vd = "逐次随机"
            L.append("| %s | %.1f%% | %.1f%% | %.1f%% | %.1f%% | %.2f | %.1f%% | %s |" % (
                os.path.basename(mf).replace("mask_", sid + "-g").replace(".png", ""),
                100 * a.sum() / gm.sum(), 100 * c.sum() / gm.sum(),
                100 * inter / gm.sum(), 100 * union / gm.sum(), iou,
                100 * only1 / gm.sum(), vd))
            rows.append((sid, mf, gm, b, r1, r2, a, c, inter, union, iou))

    # 把「两次都漏」的区域画出来看位置
    try:
        import numpy as _np  # noqa: F401
        tiles = []
        for sid, mf, gm, b, r1, r2, a, c, inter, union, iou in rows:
            both = a & c
            ys, xs = _np.nonzero(gm)
            y0, y1 = max(0, ys.min() - 12), min(gm.shape[0], ys.max() + 12)
            x0, x1 = max(0, xs.min() - 12), min(gm.shape[1], xs.max() + 12)
            crop = b[y0:y1, x0:x1].astype(_np.uint8).copy()
            m = both[y0:y1, x0:x1]
            crop[m] = (crop[m] * 0.35 + _np.array([255, 0, 0]) * 0.65).astype(_np.uint8)
            band = _np.zeros((6, crop.shape[1], 3), _np.uint8)
            tiles.append(_np.vstack([crop, band]))
        if tiles:
            W = max(t.shape[1] for t in tiles)
            out = _np.concatenate(
                [_np.pad(t, ((0, 0), (0, W - t.shape[1]), (0, 0))) for t in tiles], axis=0)
            Image.fromarray(out).save(os.path.join(HERE, "review_det_miss.png"))
            L.append("\n位置图：`reports/review_det_miss.png`（红色 = 两次独立生成都没动的像素）")
    except Exception as e:                                # noqa: BLE001
        L.append(f"\n位置图生成失败：{type(e).__name__}: {e}")

    with open(os.path.join(HERE, "det-miss-loc.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
