#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""tag_samples.py — G0：给既有样本打 4 类痛点 tag，并合成 2 类缺失样本。

幂等：重复运行不会重复追加合成样本；原有字段一律保留，只新增 tag / synthetic / source / note。

4 类 tag
--------
fabric_relief      编织/飞织/网眼/荔枝纹/压纹皮革（按 pack 前缀判定）
color_multi_seam   相邻 2 组以上同时换色（c12/c13/c14/c15/c20）
uncovered_edge     局部漏画或边界生硬（合成：mask 故意偏出真实边界）
unrecognized_manual 分割认不出、用户手绘硬上（合成：只圈住部件一小块）

合成样本复用真实 base/final，只重造 mask 并写到 samples/_synthetic/，
在 manifest 里标 synthetic=true，仅供 M4 目检，不参与 M0 基线。
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "samples.json")
SYN_DIR = os.path.join(HERE, "samples", "_synthetic")

MULTI_SEAM_IDS = {"c12", "c13", "c14", "c15", "c20"}
RELIEF_PREFIXES = (
    "leather_lychee", "leather_emboss", "leather_tile", "leather_basket",
    "mesh", "textile_",
)

# (新 id, 源样本 id, tag, 类型, 强度px, 说明)
SYNTHETIC = [
    ("syn-ue-01", "c07-g1", "uncovered_edge", "dilate", 8,
     "mask 外扩 8px：真实边界外的像素没被模型画到，露出底图"),
    ("syn-ue-02", "c16-g1", "uncovered_edge", "dilate", 10,
     "白底灰白鞋改近黑，mask 外扩 10px：浅底上的漏画最刺眼"),
    ("syn-ue-03", "c19-g1", "uncovered_edge", "dilate", 12,
     "白中底改黑长条区域，mask 外扩 12px：齿纹阴影处边界生硬"),
    ("syn-ue-04", "f01-g1", "uncovered_edge", "dilate", 6,
     "面料荔枝纹，mask 外扩 6px：贴边处露出原皮革"),
    ("syn-um-01", "c01", "unrecognized_manual", "patch", 0,
     "用户手绘只圈住鞋面一小块：分割模型不会给出这种孤立小选区"),
    ("syn-um-02", "c17-g1", "unrecognized_manual", "patch", 0,
     "白底深红鞋面手绘小块：小面积硬上，需强制裁剪重绘"),
    ("syn-um-03", "f05-g1", "unrecognized_manual", "patch", 0,
     "人字纹布鞋面手绘小块：面料侧未识别选区"),
    ("syn-um-04", "f07-g1", "unrecognized_manual", "patch", 0,
     "白网布区手绘小块：同色不同纹，分割最易漏"),
]


def relief_tag(s):
    if s.get("page") != "fabric":
        return False
    pack = str(s.get("pack", ""))
    return pack.startswith(RELIEF_PREFIXES)


def multi_seam_tag(s):
    return str(s.get("id", "")).split("-g")[0] in MULTI_SEAM_IDS


def _mask_path(s, root):
    p = s["mask"]
    return p if os.path.isabs(p) else os.path.join(root, p)


def make_dilated_mask(src, px, dst):
    """把源 mask 向外膨胀 px 像素，值域仍严格 {0,255}。"""
    im = Image.open(src).convert("L")
    arr = np.asarray(im)
    big = np.asarray(im.filter(ImageFilter.MaxFilter(px * 2 + 1)))
    out = np.where(big > 127, 255, 0).astype(np.uint8)
    # 安全护栏：不得缩小原内核
    assert np.all(out[arr > 127] == 255), "膨胀不得侵蚀原内核"
    Image.fromarray(out).save(dst)


def erode_square(binary, r):
    """方形腐蚀 r 像素（numpy 位移最小值，避免大核 MinFilter 在大图上极慢）。"""
    out = binary.copy()
    for _ in range(r):
        out = np.minimum(out, np.roll(out, 1, axis=0))
        out = np.minimum(out, np.roll(out, -1, axis=0))
        out = np.minimum(out, np.roll(out, 1, axis=1))
        out = np.minimum(out, np.roll(out, -1, axis=1))
    return out


def make_patch_mask(src, dst, seed):
    """在源 mask 的内核里造一个不规则手绘小块（只圈住部件的一小块）。

    先用 MinFilter 做腐蚀，取"深度足够"的内核像素作中心（bbox 几何中心对
    网布/内衬这类细长或环形选区常常落在空洞里，会导致手绘块为空）。
    """
    arr = np.asarray(Image.open(src).convert("L"))
    ys, xs = np.where(arr > 127)
    if len(xs) == 0:
        raise ValueError("empty source mask")
    cx, cy = (int(xs.min()) + int(xs.max())) // 2, (int(ys.min()) + int(ys.max())) // 2
    binary = (arr > 127)
    core, r = None, 0
    for trial in (24, 16, 10, 6, 3):
        eroded = erode_square(binary, trial)
        if eroded.any():
            core, r = eroded, trial
            break
    if core is None:
        core, r = binary, 2
    ys2, xs2 = np.where(core)
    i = int(np.argmin((xs2 - cx) ** 2 + (ys2 - cy) ** 2))
    cx, cy = int(xs2[i]), int(ys2[i])

    rng = np.random.default_rng(seed)
    pts = []
    for k in range(8):
        ang = 2 * np.pi * k / 8
        rx = r * (0.5 + 0.25 * float(rng.random()))
        ry = r * (0.5 + 0.25 * float(rng.random()))
        pts.append((cx + rx * np.cos(ang), cy + ry * np.sin(ang)))
    canvas = Image.fromarray(np.zeros_like(arr))
    ImageDraw.Draw(canvas).polygon(pts, fill=255)
    out = np.asarray(canvas).copy()
    # 手绘块必须落在真实内核内（否则就不是"只圈住一小块"而是越界）
    out[arr <= 127] = 0
    assert np.any(out > 0), "手绘小块为空"
    Image.fromarray(out.astype(np.uint8)).save(dst)


def main():
    doc = json.load(open(MANIFEST, encoding="utf-8"))
    samples = doc["samples"]
    root = HERE
    by_id = {s["id"]: s for s in samples}

    # 1) 样本打 tag（保留原字段）；合成样本的痛点 tag 由 id 前缀派生，保证幂等
    for s in samples:
        sid = str(s.get("id", ""))
        tags = []
        if sid.startswith("syn-ue-"):
            tags.append("uncovered_edge")
        elif sid.startswith("syn-um-"):
            tags.append("unrecognized_manual")
        if relief_tag(s):
            tags.append("fabric_relief")
        if multi_seam_tag(s):
            tags.append("color_multi_seam")
        s["tag"] = list(dict.fromkeys(tags))

    # 2) 合成 2 类缺失样本（幂等）
    os.makedirs(SYN_DIR, exist_ok=True)
    existing = {s["id"] for s in samples}
    for idx, (new_id, src_id, tag, kind, px, note) in enumerate(SYNTHETIC):
        if new_id in existing:
            continue
        src = by_id[src_id]
        mask_path = os.path.join(SYN_DIR, new_id + "_mask.png")
        source_mask = _mask_path(src, root)
        if kind == "dilate":
            make_dilated_mask(source_mask, px, mask_path)
        else:
            make_patch_mask(source_mask, mask_path, seed=100 + idx)
        item = {
            "id": new_id,
            "page": src["page"],
            "base": src["base"],
            "final": src["final"],
            "mask": os.path.relpath(mask_path, root).replace("\\", "/"),
            "tag": [tag],
            "synthetic": True,
            "source": src_id,
            "note": note,
        }
        for k in ("target_hex", "pack", "base_key", "part", "expect_scale"):
            if k in src:
                item[k] = src[k]
        samples.append(item)
        existing.add(new_id)
        print("  + %s (%s, from %s)" % (new_id, tag, src_id))

    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
        fh.write("\n")

    # 3) 统计
    counts = {}
    for s in samples:
        for t in s.get("tag", []):
            counts[t] = counts.get(t, 0) + 1
    print("样本总数 %d" % len(samples))
    for t in ("fabric_relief", "color_multi_seam", "uncovered_edge",
              "unrecognized_manual"):
        print("  %-22s %d 组" % (t, counts.get(t, 0)))


if __name__ == "__main__":
    main()
