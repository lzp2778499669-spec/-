# -*- coding: utf-8 -*-
"""
把 demo 包里的五通道材质（T_*_albedo/normal/roughness/ao/height.png）
整理成 pbr_texture 认的目录布局：

    material_kb/pbr/<pack>/{albedo,normal,roughness,ao,height}.png  (+ 可选 alpha.png)
    material_kb/pbr/<pack>/pack.json

源目录用环境变量 PBR_SRC 指定，默认指向本轮 demo 包：
    C:\\Users\\LINZHANPENG\\Desktop\\新建文件夹 (2)\\packs

用法：
    python import_pbr_packs.py            # 导入默认两套
    python import_pbr_packs.py --list     # 只看能导入什么
"""
import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DST_ROOT = os.path.join(HERE, "material_kb", "pbr")
SRC_ROOT = os.environ.get("PBR_SRC") or os.path.join(
    os.path.expanduser("~"), "Desktop", "新建文件夹 (2)", "packs")

CHANNELS = ("albedo", "normal", "roughness", "ao", "height")

# 目标 pack 名 -> 源文件命名模板（{c} = 通道名）+ 展示信息
#
# 2026-12-01：材质库整体换成用户自己出的新图后，knit_gray_2k / boucle_2k 两套旧包
# 已从 material_kb/pbr/ 删除。这两项一并停用 —— 保留成注释，是为了说明来源；
# 一旦取消注释重跑本脚本，就会把刚删掉的旧包又导回来。
# 要导入新包，按下面的格式加条目即可（pattern 里的 {c} 会被通道名替换）。
PACKS: dict[str, dict] = {}
# PACKS = {
#     "knit_gray_2k": {
#         "pattern": "T_fabric_{c}_2K_dense.png",
#         "label": "灰白针织（2K_dense）",
#         "note": "build_pbr.py 自制，源图裁切 CROP 180/500/760 后无缝化；织纹最密，适合整片鞋面近景",
#         "default_tile": 320,
#     },
#     "boucle_2k": {
#         "pattern": "T_boucle_2K_{c}.png",
#         "label": "泡泡纱 / 圈圈纱（Poliigon BoucleFabricBubbly 2K）",
#         "note": "商用扫描包，织纹颗粒大；Poliigon 法线为 OpenGL 约定（绿通道朝上）",
#         "default_tile": 448,
#     },
# }

# albedo/normal 必须彩色；roughness/ao/height 是单通道数据
MODE = {"albedo": "RGB", "normal": "RGB", "roughness": "L", "ao": "L", "height": "L"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--force", action="store_true", help="目标已存在也重写")
    a = ap.parse_args()

    if not os.path.isdir(SRC_ROOT):
        sys.stderr.write(f"源目录不存在：{SRC_ROOT}\n用 PBR_SRC 指定\n")
        return 2

    print(f"源目录 {SRC_ROOT}")
    print(f"目标   {DST_ROOT}")
    for name, cfg in PACKS.items():
        pat = cfg["pattern"]
        found = {c: os.path.join(SRC_ROOT, pat.format(c=c)) for c in CHANNELS}
        miss = [c for c, p in found.items() if not os.path.exists(p)]
        if a.list:
            print(f"  {name:14s} <- {pat}  {'缺 ' + ','.join(miss) if miss else '五通道齐全'}")
            continue
        if miss:
            sys.stderr.write(f"跳过 {name}：缺通道 {miss}\n")
            continue

        dst = os.path.join(DST_ROOT, name)
        os.makedirs(dst, exist_ok=True)
        for c in CHANNELS:
            src_p, dst_p = found[c], os.path.join(dst, f"{c}.png")
            if os.path.exists(dst_p) and not a.force:
                continue
            im = Image.open(src_p)
            want = MODE[c]
            if im.mode == want:
                shutil.copyfile(src_p, dst_p)   # 原样拷，避免二次编码
            else:
                im.convert(want).save(dst_p)
            s = Image.open(dst_p)
            arr = np.asarray(s).astype(np.float32)
            print(f"  {name:14s} {c:10s} {str(s.size):12s} {s.mode:4s} "
                  f"mean={arr.mean():6.1f} std={arr.std():5.1f} "
                  f"{(os.path.getsize(dst_p) / 1024):.0f}KB")

        meta_p = os.path.join(dst, "pack.json")
        if a.force or not os.path.exists(meta_p):
            json.dump({
                "name": name,
                "label": cfg["label"],
                "note": cfg["note"],
                "default_tile": cfg["default_tile"],
                "normal_space": "opengl",
                "has_alpha": os.path.exists(os.path.join(dst, "alpha.png")),
                "source_pattern": pat,
            }, open(meta_p, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
