#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量导入面料到面料库（web/fabrics/）

用法：
    python import_fabrics.py "D:/Kontext 训练素材/面料上身测试/面料"
    python import_fabrics.py "D:/新一批面料" --append        # 只追加，不清掉库里现有的
    python import_fabrics.py "D:/新一批面料" --clear         # 先清空旧库
    python import_fabrics.py "D:/新一批面料" --max 640 --quality 90

做的事：
    1. 读文件夹里的 jpg/png/webp
    2. 长边超过 --max 的等比缩小（默认 512，避免首屏加载几十兆）
    3. 统一转成 jpg（q=--quality）存到 web/fabrics/
    4. 生成 / 更新 web/fabrics/index.json
    5. **自动生成循环模式用的四方连续版**（web/fabrics/_seam/），
       并写回每条记录的 tile 字段 —— 少了这步，循环模式出图就是单图硬拼、接缝可见

注意：
    文件名会成为面料名（去掉扩展名），建议用有辨识度的名字；
    同名文件会被覆盖；默认按当前文件夹重建 index.json（--append 则只追加）。
    重建时会按文件名沿用旧记录里的 category / pack，
    所以重复导入不会把已经配好的 PBR 材质包弄丢。
"""
from __future__ import annotations

import argparse
import os
import sys

from PIL import Image

import fabric_seamless

ROOT = os.path.dirname(os.path.abspath(__file__))
DST = os.path.join(ROOT, "web", "fabrics")
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")


def _read_one(p: str, max_side: int) -> Image.Image:
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    else:
        im = im.convert("RGB")
    w, h = im.size
    if max(w, h) > max_side:
        k = max_side / max(w, h)
        im = im.resize((max(1, int(w * k)), max(1, int(h * k))), Image.LANCZOS)
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", help="面料文件夹")
    ap.add_argument("--max", type=int, default=512, help="长边上限，默认 512")
    ap.add_argument("--quality", type=int, default=86)
    ap.add_argument("--clear", action="store_true", help="导入前清空面料库")
    ap.add_argument("--append", action="store_true",
                    help="追加到现有面料库（默认按当前文件夹重建索引）")
    ap.add_argument("--no-tile", action="store_true",
                    help="不生成四方连续版（不建议：循环模式会有接缝）")
    a = ap.parse_args()

    src = a.src
    if not os.path.isdir(src):
        print(f"[!] 文件夹不存在: {src}")
        return 2

    if a.clear:
        if os.path.isdir(DST):
            for f in os.listdir(DST):
                fp = os.path.join(DST, f)
                if os.path.isfile(fp) and f.lower().endswith(EXTS + (".json",)):
                    os.remove(fp)
            sdir = os.path.join(DST, fabric_seamless.SEAM_DIRNAME)
            if os.path.isdir(sdir):
                for f in os.listdir(sdir):
                    fp = os.path.join(sdir, f)
                    if os.path.isfile(fp):
                        os.remove(fp)
        print("[i] 已清空面料库（含无缝版）")
    os.makedirs(DST, exist_ok=True)

    # 按文件名沿用旧记录的 category / pack：重复导入不会丢掉已配好的材质包
    old = {it["file"]: it for it in fabric_seamless.load_index(DST)}
    base_items = fabric_seamless.load_index(DST) if a.append else []
    by_file = {it["file"]: it for it in base_items}

    added, updated, skipped = [], [], []
    for fn in sorted(os.listdir(src)):
        p = os.path.join(src, fn)
        if not os.path.isfile(p):
            continue
        if os.path.splitext(fn)[1].lower() not in EXTS:
            skipped.append(fn)
            continue
        try:
            im = _read_one(p, a.max)
        except Exception as e:
            skipped.append(f"{fn} ({e})")
            continue
        base = os.path.splitext(os.path.basename(fn))[0]
        out = f"{base}.jpg"
        im.save(os.path.join(DST, out), quality=a.quality, optimize=True)
        e = {"name": base, "file": out}
        prev = old.get(out)
        if prev:                     # 沿用手工配过的字段
            for k in ("category", "pack"):
                if prev.get(k):
                    e[k] = prev[k]
            if prev.get("tile"):
                e["tile"] = prev["tile"]
        if out in by_file:
            by_file[out].update(e)   # 追加模式：同名覆盖条目
            updated.append(out)
        else:
            by_file[out] = e
            added.append(out)

    items = list(by_file.values())
    if not items:
        print("[!] 没有导入任何图片")
        return 1
    fabric_seamless.save_index(items, DST)

    total = sum(os.path.getsize(os.path.join(DST, i["file"])) for i in items)
    print(f"[OK] 新增 {len(added)} / 更新 {len(updated)} 块面料，库内共 {len(items)} 块，"
          f"本地图共 {total / 1024 / 1024:.1f} MB")
    if skipped:
        print(f"[i] 跳过 {len(skipped)} 个文件：" + ", ".join(skipped[:6]) +
              ("…" if len(skipped) > 6 else ""))

    if a.no_tile:
        print("[!] 已跳过四方连续处理 —— 循环模式出图会有接缝")
    else:
        print("[…] 生成循环模式用的四方连续贴图（web/fabrics/_seam/）…")
        r = fabric_seamless.ensure_fabric_index(DST, report=True)
        if r["pending"]:
            fabric_seamless.ensure_fabric_tiles(r["pending"], DST, report=True)
        print(f"[OK] 无缝贴图就绪：新收录 {len(r['added'])}，本次补 {len(r['tiled'])} 张")
    print("     刷新页面即可看到新面料库。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
