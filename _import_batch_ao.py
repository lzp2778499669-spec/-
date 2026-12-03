#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""一次性脚本：把「新建文件夹 (6)」的 16 款面料（原图+AO）入库。

每款做三件事：
  1) 原图 → web/fabrics/<id>.jpg（缩到 512）+ _seam/<id>.jpg（已有则用，缺则边缘兜底）
  2) 原图+AO → material_kb/pbr/<id>/{albedo,ao}.png + pack.json
     （_seamless/ 不再自动生成，由用户提供；见第 3 步注释）
  3) index.json 追加条目（name/category/pack/tile）

分类规则（用户确认）：按面料分，不按纹理分。
  皮革=6 款、麂皮=1 款、纺织=9 款
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import sys

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
SRC = r"C:\Users\LINZHANPENG\Desktop\新建文件夹 (6)"
FAB = os.path.join(HERE, "web", "fabrics")
PACK_ROOT = os.path.join(HERE, "material_kb", "pbr")
IDX = os.path.join(FAB, "index.json")
MAX = 512

# 序号 → (分类, 材质包名)。材质包名用英文 id，稳定且无中文路径问题。
PLAN = {
    1:  ("皮革", "leather_denim_weave"),
    2:  ("皮革", "leather_lychee_orange"),
    3:  ("皮革", "leather_patent_wrinkle"),
    4:  ("皮革", "leather_grain_caramel"),
    5:  ("麂皮", "suede_matte_brown"),
    6:  ("纺织", "textile_herringbone_cream"),
    7:  ("纺织", "textile_denim_blue"),
    8:  ("纺织", "textile_linen_beige"),
    9:  ("纺织", "textile_straw_wicker"),
    10: ("纺织", "textile_herringbone_brown"),
    11: ("皮革", "leather_scratch_orange"),
    12: ("皮革", "leather_lychee_brown"),
    13: ("纺织", "textile_knit_cream"),
    14: ("纺织", "textile_linen_lightblue"),
    15: ("纺织", "textile_linen_white"),
    16: ("纺织", "textile_canvas_natural"),
}


def pick_src(no: int, suffix: str) -> str | None:
    for fn in os.listdir(SRC):
        if fn.startswith(f"{no:02d}_") and suffix in fn:
            return os.path.join(SRC, fn)
    return None


def to_rgb_max(im: Image.Image, side: int = MAX) -> Image.Image:
    im = im.convert("RGB")
    w, h = im.size
    if max(w, h) > side:
        k = side / max(w, h)
        im = im.resize((max(1, int(w * k)), max(1, int(h * k))), Image.LANCZOS)
    return im


def main() -> int:
    import fabric_seamless
    import seamless

    items = json.load(open(IDX, encoding="utf-8"))
    existing_ids = {it.get("pack") for it in items}
    made = 0
    for no, (cat, pack) in sorted(PLAN.items()):
        src_img = pick_src(no, "原图")
        src_ao = pick_src(no, "AO")
        if not src_img or not src_ao:
            print(f"[跳过] {no:02d} 缺原图或 AO")
            continue

        base_name = os.path.splitext(os.path.basename(src_img))[0]
        # 名字去掉 "01_" 前缀和 "_原图" 后缀 → "深蓝牛仔皮革编织纹"
        name = re.sub(r"^\d+_", "", base_name)
        name = re.sub(r"_原图$", "", name)
        jpg = f"{pack}.jpg"

        # 1) 原图 → 面料库（缩 512，转 jpg）
        rgb = to_rgb_max(Image.open(src_img))
        rgb.save(os.path.join(FAB, jpg), quality=88, optimize=True)

        # 2) 材质包：albedo.png + ao.png + pack.json
        pd = os.path.join(PACK_ROOT, pack)
        os.makedirs(pd, exist_ok=True)
        rgb.save(os.path.join(pd, "albedo.png"))
        ao = Image.open(src_ao).convert("L")
        w, h = ao.size
        if max(w, h) > MAX:
            k = MAX / max(w, h)
            ao = ao.resize((max(1, int(w * k)), max(1, int(h * k))), Image.LANCZOS)
        ao.save(os.path.join(pd, "ao.png"))
        meta = {
            "name": pack,
            "label": name,
            "category": cat,
            "note": "用户提供的原图+AO 通道（新入库），无 normal/roughness/height；AO 供 AI 直出参考",
            "default_tile": 300,
            "normal_space": "opengl",
            "source": SRC,
        }
        with io.open(os.path.join(pd, "pack.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

        # 3) 四方连续版：**不再自动生成**（2026-12-01 起）
        #    ensure_pack() 会按周期裁切再缩放回原尺寸，图案整体错位（实测
        #    albedo MAE 17.8 / ao MAE 28.7），用户明确要求四方连续图由他自己提供。
        #    这里只提示落脚位置，不产图：material_kb/pbr/<pack>/_seamless/<通道>.png
        print(f"[提示] {pack} 未生成四方连续通道；需要的话请放入 "
              f"{os.path.join(pd, '_seamless')}/<通道>.png（须与原通道同尺寸）")

        # 4) 面料库：tile 优先用已有的 _seam/<name>.jpg（用户提供的），缺图才边缘兜底。
        #    原来传 force=True 会把用户放好的图覆盖掉，改成 False。
        tile_rel = fabric_seamless._tile_rel(jpg)
        try:
            fabric_seamless.make_tile(jpg, fab_dir=FAB)
        except Exception as e:
            print(f"[警告] {jpg} 面料库四方连续失败: {type(e).__name__}: {e}")

        # 5) index.json 条目
        entry = {
            "name": name,
            "file": jpg,
            "category": cat,
            "pack": pack,
            "tile": tile_rel,
        }
        if pack in existing_ids:
            # 同名包已存在 → 更新
            for it in items:
                if it.get("pack") == pack:
                    it.update(entry)
        else:
            items.append(entry)
            existing_ids.add(pack)
        made += 1
        print(f"[OK] {no:02d} {name} · {cat} · pack={pack}")

    json.dump(items, open(IDX, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n完成：新增/更新 {made} 款，库内共 {len(items)} 款")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
