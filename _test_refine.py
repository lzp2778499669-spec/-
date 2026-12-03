#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""「选区没编辑到位 → 补到真实面板边界」自测。

做法：拿真实底图与真实选区 mask，把选区**人为内缩**一圈（模拟「没画到边界」），
再跑 _structure_align(gaps)，看它是否沿同一材质面板把缺口长回来、且不越界。
"""
import io

import numpy as np
from PIL import Image

import server as S

BASE = Image.open("_last_preview_in.png").convert("RGB")
W, H = BASE.size


def shrink(mask, px):
    """内缩 px（用腐蚀近似：反复 MinFilter）。"""
    m = Image.fromarray((mask * 255).astype(np.uint8))
    for _ in range(max(1, px // 2)):
        m = m.filter(__import__("PIL.ImageFilter", fromlist=["x"]).MinFilter(3))
    return np.asarray(m) > 127


def run(tag, mask, user_edited=False):
    g = {"mask": mask, "polys": [], "name": tag, "mat_name": tag,
         "user_edited": user_edited}
    groups, meta = S._structure_align(
        S.Handler._image_bytes(BASE), BASE, [dict(g)],
        mode="gaps", radius_px=int(max(10, min(110, round(min(W, H) * 0.045)))),
        skip_edited=True)
    grow = int(groups[0]["mask"].sum()) - int(mask.sum())
    return groups[0]["mask"], meta, grow


if __name__ == "__main__":
    import json
    m1 = np.asarray(Image.open("_last_mask_1.png").convert("L")) > 127   # 皮革/鞋面
    m0 = np.asarray(Image.open("_last_mask_0.png").convert("L")) > 127   # 中底
    for tag, m in (("皮革", m1), ("中底", m0)):
        small = shrink(m, 30)
        lost = int(m.sum()) - int(small.sum())
        print(f"\n{tag}：原选区 {int(m.sum())}px → 内缩 30px 后 {int(small.sum())}px"
              f"（少了 {lost}px）")
        got, meta, grow = run(tag, small)
        print("  meta:", json.dumps({k: v for k, v in meta.items() if k != "kinds"},
                                     ensure_ascii=False))
        # 补回来的部分有多少落在「原本该有」的区域里
        lost_mask = m & ~small
        back = int((got & lost_mask).sum())
        print(f"  补回 {grow}px，其中落在原选区缺口内 {back}px"
              f"（缺口共 {int(lost_mask.sum())}px，覆盖率 "
              f"{100.0 * back / max(1, int(lost_mask.sum())):.0f}%）")
        # 越界：补出来的跑到原 mask 外面的量
        out = int((got & ~m).sum())
        print(f"  长到原选区之外 {out}px（不超过面板的量级就是正常）")

    # 手改选区必须整组跳过
    print("\n手改选区（user_edited=true）：")
    got, meta, grow = run("皮革", shrink(m1, 30), user_edited=True)
    print("  meta:", json.dumps({k: v for k, v in meta.items() if k != "kinds"},
                                ensure_ascii=False))
    print("  长出:", grow, "px（应为 0）→", "通过" if grow == 0 else "未通过")
