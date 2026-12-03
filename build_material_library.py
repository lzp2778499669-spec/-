# -*- coding: utf-8 -*-
"""
把一组「7 通道 PBR 贴图包」导入成本工程的材质库，并同步生成前端面料库索引。

为什么要一个脚本而不是手拷文件：
    · 源包是 albedo/normal/roughness/ao/height/metallic/ORM 七张，命名带材质前后缀
      （`Leather__Jpg_albedo.png`），目录名还是「新建文件夹 (2)」这种，不能直接当 id
    · 源图不是正方形（736×1308 / 630×916），而 pbr_texture 的平铺是按 t×t 缩放的，
      不裁方会把织纹压扁 → 统一中心裁正方形
    · 前端 `web/fabrics/index.json` 要和材质包一一对应（缩略图 = albedo，标签 = 用户分类），
      两边分开维护必然对不上

用法：
    python build_material_library.py --src "C:/Users/LINZHANPENG/Desktop/新建文件夹 (4)"
    python build_material_library.py --src ... --wipe      # 先清空旧面料库（移到备份目录）

产物：
    material_kb/pbr/<id>/{albedo,normal,roughness,ao,height}.png + pack.json
    web/fabrics/<id>.jpg（512 缩略图，前端格子用）
    web/fabrics/index.json（[{name,file,category,pack}]）
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PACK_ROOT = os.path.join(HERE, "material_kb", "pbr")
WEB_FABRICS = os.path.join(HERE, "web", "fabrics")
DEFAULT_SRC = os.path.expanduser("~/Desktop/新建文件夹 (4)")

# 源目录 → (pack id, 前端显示名, 用户分类标签, 平铺周期)
# 「新建文件夹 (N)」这种名字没法当 id，所以显式列出来；重复的源靠 albedo 的 md5 自动跳过。
CATALOG = [
    # 皮革：棕色压花（细密凹凸）、棕鳄纹方格
    ("皮革/新建文件夹",     "leather_emboss",  "棕色压花皮革", "皮革", 320),
    ("皮革/新建文件夹 (2)", "leather_tile",    "棕鳄纹方格皮革", "皮革", 360),
    ("皮革/新建文件夹 (3)", None,              None,           None,   None),   # 与 (2) 同一份，跳过
    # 麂皮：素面焦糖、方形绗缝
    ("麂皮/新建文件夹",     "suede_plain",     "焦糖麂皮（素面）", "麂皮", 300),
    ("麂皮/新建文件夹 (2)", "suede_quilt",     "焦糖麂皮（方形绗缝）", "麂皮", 420),
    # 网布：黑、白、蓝华夫格（前端标签统一叫「网布」，旧称「网眼」）
    ("网眼/新建文件夹",     "mesh_black",      "黑色网眼", "网布", 300),
    ("网眼/新建文件夹 (2)", "mesh_white",      "白色网眼", "网布", 300),
    ("网眼/job_20261124061435_2afd02_result", "mesh_blue_waffle", "蓝色华夫格", "网布", 340),
    # 皮草：米白短毛、棕白横条
    ("皮草/新建文件夹",     "fur_cream",       "米白短毛", "皮草", 380),
    ("皮草/新建文件夹 (2)", "fur_stripe",      "棕白横条毛", "皮草", 380),
]

# 源包里的通道名 → 本工程通道名
SRC_CH = {"albedo": "albedo", "normal": "normal", "roughness": "roughness",
          "ao": "ao", "height": "height"}


def _find_channel(files: dict, ch: str) -> str | None:
    """`*_ao.png` 这种命名里，ao 是最后一个下划线段。"""
    for k, p in files.items():
        if k.lower() == ch.lower():
            return p
    return None


def _scan_pack_dir(d: str) -> dict:
    out = {}
    for f in os.listdir(d):
        if not f.lower().endswith(".png"):
            continue
        stem = os.path.splitext(f)[0]
        ch = stem.split("_")[-1].lower()
        out.setdefault(ch, os.path.join(d, f))
    return out


def _square(im: Image.Image, max_side: int = 2048) -> Image.Image:
    """中心裁成正方形（不裁会把非方贴图压扁），超过 max_side 的再等比缩下来。"""
    w, h = im.size
    s = min(w, h)
    if (w, h) != (s, s):
        x0, y0 = (w - s) // 2, (h - s) // 2
        im = im.crop((x0, y0, x0 + s, y0 + s))
    if s > max_side:
        im = im.resize((max_side, max_side), Image.LANCZOS)
    return im


def import_one(src_dir: str, pack_id: str, label: str, category: str, tile: int,
               reimpose: float = 0.55, nmix: float = 0.8,
               bright_match: bool = False) -> dict:
    files = _scan_pack_dir(src_dir)
    miss = [c for c in SRC_CH if c not in files]
    if miss:
        raise FileNotFoundError(f"{src_dir} 缺通道：{miss}")

    out_dir = os.path.join(PACK_ROOT, pack_id)
    os.makedirs(out_dir, exist_ok=True)
    for ch, src_ch in SRC_CH.items():
        im = Image.open(files[src_ch])
        im = _square(im.convert("RGB" if ch in ("albedo", "normal") else "L"))
        im.save(os.path.join(out_dir, f"{ch}.png"), optimize=True)

    meta = {
        "name": pack_id,
        "label": label,
        "category": category,
        "note": f"来自 {os.path.basename(os.path.dirname(src_dir))}/{os.path.basename(src_dir)}"
                f"（AITextured 七通道包，已中心裁方）",
        "default_tile": tile,
        "normal_space": "opengl",
        "render": {"reimpose": reimpose, "nmix": nmix, "bright_match": bright_match},
        "source": src_dir,
    }
    json.dump(meta, open(os.path.join(out_dir, "pack.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    # 前端缩略图 = albedo（用户要求：每个文件夹用第一张）
    os.makedirs(WEB_FABRICS, exist_ok=True)
    thumb = Image.open(os.path.join(out_dir, "albedo.png")).convert("RGB")
    thumb.thumbnail((512, 512), Image.LANCZOS)
    thumb.save(os.path.join(WEB_FABRICS, f"{pack_id}.jpg"), quality=88, optimize=True)

    alb = Image.open(os.path.join(out_dir, "albedo.png"))
    return {"name": label, "file": f"{pack_id}.jpg", "category": category, "pack": pack_id,
            "_size": alb.size}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--wipe", action="store_true", help="先清空 web/fabrics（移到备份目录）")
    ap.add_argument("--backup-dir", default=os.path.join(HERE, "_fabrics_backup"))
    a = ap.parse_args(argv)

    if not os.path.isdir(a.src):
        raise SystemExit(f"源目录不存在：{a.src}")

    if a.wipe and os.path.isdir(WEB_FABRICS):
        stamp = "20261124"
        bak = f"{a.backup_dir}_{stamp}"
        os.makedirs(bak, exist_ok=True)
        moved = 0
        for f in os.listdir(WEB_FABRICS):
            p = os.path.join(WEB_FABRICS, f)
            if os.path.isfile(p):
                shutil.move(p, os.path.join(bak, f))
                moved += 1
        print(f"已清空面料库：{moved} 个文件 → {bak}")

    entries, seen, skipped = [], {}, []
    for rel, pack_id, label, category, tile in CATALOG:
        d = os.path.join(a.src, rel.replace("/", os.sep))
        if not os.path.isdir(d):
            print(f"  ! 跳过（目录不存在）{rel}")
            continue
        if pack_id is None:
            skipped.append(f"{rel}（目录清单里标为重复）")
            continue
        files = _scan_pack_dir(d)
        if "albedo" not in files:
            skipped.append(f"{rel}（无 albedo）")
            continue
        md5 = hashlib.md5(open(files["albedo"], "rb").read()).hexdigest()
        if md5 in seen:
            skipped.append(f"{rel}（与 {seen[md5]} 同一张 albedo）")
            continue
        seen[md5] = pack_id
        e = import_one(d, pack_id, label, category, tile)
        entries.append(e)
        print(f"  + {category}/{label:18s} -> material_kb/pbr/{pack_id}  albedo {e['_size'][0]}×{e['_size'][1]}")

    order = ["皮革", "麂皮", "网布", "皮草"]
    entries.sort(key=lambda e: (order.index(e["category"]) if e["category"] in order else 99,))
    for e in entries:
        e.pop("_size", None)

    os.makedirs(WEB_FABRICS, exist_ok=True)
    json.dump(entries, open(os.path.join(WEB_FABRICS, "index.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    # 循环模式的画布预览要四方连续：给每块面料再生成一张无缝图，并写回 index.json 的 tile
    # 这里只处理「本次入库的这几条」，不走 make_fabric_tiles（那个会把目录里的散图也收录进来，
    # 破坏本脚本"索引 = 材质包清单"的语义）
    try:
        import fabric_seamless
        tiled = fabric_seamless.ensure_fabric_tiles(None, force=True)
        print(f"  已生成无缝预览图 {len(tiled)} 张 → web/fabrics/_seam/（循环模式用）")
    except Exception as e:
        print(f"  ! 无缝预览图生成失败（循环模式预览会有接缝）：{type(e).__name__}: {e}")

    print(f"\n入库 {len(entries)} 套材质包，前端索引 {len(entries)} 条 → web/fabrics/index.json")
    for c in order:
        n = sum(1 for e in entries if e["category"] == c)
        if n:
            print(f"  {c}: {n}")
    if skipped:
        print("跳过：")
        for s in skipped:
            print("  - " + s)


if __name__ == "__main__":
    main()
