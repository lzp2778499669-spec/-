#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把「新建文件夹 (25)」里的 7 套新面料（底图 + 7 通道）追加进面料库。

和 import_pbr_v2.py 的区别：那个靠「底图像素指纹」去匹配已有面料（适合整体替换），
这批是**全新款**，库里没有对应图，指纹匹配必然失败 —— 所以按文件夹写死计划表。

每款做四件事：
  1) 底图 → web/fabrics/<pack>.jpg（512 封顶）
  2) 底图 + 7 通道 → material_kb/pbr/<pack>/（复用 import_pbr_v2.build_one）
  3) 生成 _seam/<pack>.jpg（已有就直接用；缺则边缘窄带兜底）
  4) index.json 追加 {name, file, category, pack, tile}

用法：
    python _add_batch25.py --dry-run
    python _add_batch25.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

SRC = r"C:\Users\LINZHANPENG\Desktop\新建文件夹 (4)\新建文件夹\新建文件夹 (25)"
FAB = os.path.join(HERE, "web", "fabrics")
IDX = os.path.join(FAB, "index.json")
MAX = 512

# 子目录 → (分类, pack, 中文名)
# 分类沿用库里已有的五类：皮革 / 麂皮 / 网布 / 皮草 / 纺织
PLAN = {
    "新建文件夹":        ("皮草", "fur_silver_long",   "银灰长毛皮草"),
    "新建文件夹 (2)":    ("纺织", "textile_rope_beige", "米色纸绳编织"),
    "新建文件夹 (3)":    ("皮革", "leather_basket_burgundy", "酒红斜纹编织皮革"),
    "新建文件夹 (4)":    ("皮草", "fur_sherpa_cream",  "米白羊羔抓绒"),
    "新建文件夹 (5)":    ("皮草", "fur_curly_brown",   "深棕羊羔卷毛"),
    "新建文件夹 (6)":    ("皮草", "fur_curly_blush",   "浅粉米羊羔卷毛"),
    "新建文件夹 (7)":    ("皮草", "fur_gray_long",     "深灰长毛皮草"),
}


def find_base(d: str) -> str | None:
    for f in sorted(os.listdir(d)):
        low = f.lower()
        if low.endswith((".png", ".jpg", ".jpeg")) and "-map" not in low:
            return os.path.join(d, f)
    return None


def to_rgb(p: str, side: int = MAX) -> Image.Image:
    """读图铺白底（RGBA 透明处不留黑边），超尺寸等比缩到 side。"""
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    w, h = im.size
    if max(w, h) > side:
        k = side / max(w, h)
        im = im.resize((max(1, int(w * k)), max(1, int(h * k))), Image.LANCZOS)
    return im


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=SRC)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    import fabric_seamless
    import import_pbr_v2 as pbr

    items = json.load(open(IDX, encoding="utf-8"))
    by_pack = {it["pack"]: it for it in items}
    known_files = {it["file"] for it in items}

    jobs, bad = [], []
    for sub, (cat, pack, name) in PLAN.items():
        d = os.path.join(a.src, sub)
        if not os.path.isdir(d):
            bad.append((sub, "目录不存在"))
            continue
        base = find_base(d)
        if base is None:
            bad.append((sub, "没有底图"))
            continue
        if "normal" not in pbr.find_source_maps(d):
            bad.append((sub, "缺 normal-map"))
            continue
        if f"{pack}.jpg" in known_files or pack in by_pack:
            bad.append((sub, f"{pack} 已在面料库里，跳过"))
            continue
        jobs.append((sub, d, base, cat, pack, name))

    print(f"源目录：{a.src}")
    print(f"待新增 {len(jobs)} 款\n")
    print(f"{'子目录':16s} {'pack':26s} {'分类':6s} {'名称':14s} 尺寸")
    for sub, d, base, cat, pack, name in jobs:
        w, h = Image.open(base).size
        print(f"{sub:16s} {pack:26s} {cat:6s} {name:14s} {w}x{h}")
    if bad:
        print(f"\n[!] 有问题：{bad}")

    if a.dry_run:
        print("\n--dry-run：未写盘")
        return 0
    if not jobs:
        return 0

    for sub, d, base, cat, pack, name in jobs:
        # 1) 面料库底图
        jpg = f"{pack}.jpg"
        rgb = to_rgb(base)
        rgb.save(os.path.join(FAB, jpg), quality=88, optimize=True)

        # 2) PBR 包（7 通道 → albedo/normal/roughness/height/ao + reflection/curvature 留档）
        row = pbr.build_one(d, pack, name, cat, {})

        # 3) 四方连续图
        tile_rel = fabric_seamless._tile_rel(jpg)
        fabric_seamless.make_tile(jpg, fab_dir=FAB, report=True)

        # 4) 索引
        entry = {"name": name, "file": jpg, "category": cat,
                 "pack": pack, "tile": tile_rel}
        items.append(entry)
        by_pack[pack] = entry
        known_files.add(jpg)
        print(f"[OK] {sub} → {pack} · {name} · {cat} · "
              + ", ".join(f"{k}={v}" for k, v in row["written"].items()))

    json.dump(items, open(IDX, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n完成：新增 {len(jobs)} 款，库内共 {len(items)} 款")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
