# -*- coding: utf-8 -*-
"""
pattern_bridge.py — 前端 group 语义 ↔ 图案渲染引擎语义 的桥接层

存在的唯一理由：前端 `web/app.js` 与 `pattern_render.py` 对同一批参数的定义不同，
直接互喂会**静默错位**（不报错、图看着像成功了，位置偏几百像素）。

两套语义的差异（实测，见 `_probe_patch_smoke.py`）：

    前端 app.js:drawTiled
        tw = 图案像素宽 × scale        （绝对像素宽度）
        网格原点 (ox, oy)              （画布绝对像素）
        绕 (ox, oy) 旋转

    pattern_render._warp_pattern_to_roi
        target_w = bbox 宽 × scale     （相对选区宽度）
        cx_norm / cy_norm               （相对 bbox 中心的比例偏移）
        绕图案中心旋转

引擎还有一层危险兜底：spec 为空时把 ox 直接当 cx_norm（像素当比例），
偏 300 倍也照样出图。所以必须显式换算，不能依赖引擎自己的猜测。

实测落点误差（坐标编码图案逐像素反解）：
    本模块换算     rot=0 → 2.07px   rot=18° → 2.71px
    原样直传       rot=0 → 185.01px
    漏掉旋转枢轴   rot=18° → 108.25px
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from pattern_render import _decode_pattern_rgba

try:                                  # 引擎默认材质类，取不到就退回天然皮革
    from pattern_render import DEFAULT_CLASS
except Exception:                     # noqa: BLE001
    DEFAULT_CLASS = "natural_leather"


# ===========================================================================
# 1. 材质回退：前端 groupPayload 不发 mat_class，只发 mat_name / mat_category
# ===========================================================================
# 对齐前端 SYS_TAGS（app.js）与五大材质类别
CATEGORY_TO_MATERIAL: Dict[str, Tuple[str, str]] = {
    "天然皮革": ("natural_leather", ""),
    "皮革": ("natural_leather", ""),
    "麂皮": ("natural_leather", "suede"),
    "油蜡皮": ("natural_leather", ""),
    "花皮": ("natural_leather", ""),
    "人造革": ("synthetic_leather", ""),
    "PU": ("synthetic_leather", ""),
    "PVC": ("synthetic_leather", ""),
    "纺织/织物": ("textile", ""),
    "纺织": ("textile", ""),
    "织物": ("textile", ""),
    "帆布": ("textile", "canvas"),
    "网布": ("textile", "mesh"),
    "针织": ("textile", "knit"),
    "牛仔": ("textile", "denim"),
    "毛皮/皮毛一体": ("fur", ""),
    "毛皮": ("fur", ""),
    "皮草": ("fur", ""),
    "橡胶": ("rubber", ""),
    "EVA": ("rubber", ""),
}

# 名字兜底（mat_category 为空时用 mat_name 猜）。顺序有意义：先具体后笼统。
NAME_HINTS: List[Tuple[Tuple[str, ...], Tuple[str, str]]] = [
    (("网布", "mesh", "flyknit", "透气"), ("textile", "mesh")),
    (("麂皮", "绒面", "suede", "翻毛"), ("natural_leather", "suede")),
    (("漆皮", "patent"), ("natural_leather", "patent")),
    (("帆布", "canvas"), ("textile", "canvas")),
    (("针织", "knit"), ("textile", "knit")),
    (("牛仔", "denim"), ("textile", "denim")),
    (("毛皮", "皮草", "fur", "毛绒"), ("fur", "")),
    (("橡胶", "rubber", "eva", "大底", "中底"), ("rubber", "")),
    (("人造革", "pu", "pvc", "合成"), ("synthetic_leather", "")),
    (("皮革", "leather", "牛皮", "羊皮", "头层"), ("natural_leather", "")),
]


def resolve_group_material(g: Dict[str, Any]) -> Tuple[str, str]:
    """按 mat_class → mat_category → mat_name 三级回退，返回 (mat_class, sub_type)。

    不这么做的话，引擎的 `resolve_material_params("")` 永远落到 DEFAULT_CLASS，
    网布留孔、绒面无硬边这些工艺分支全部不触发（等于写了没生效）。
    """
    mc = str(g.get("mat_class") or "").strip()
    st = str(g.get("sub_type") or g.get("mat_type") or "").strip()
    if mc:
        return mc, st

    cat = str(g.get("mat_category") or "").strip()

    def _sub_from_name(cls: str) -> str:
        """分类只给出大类时，再从名字里捞子型号（漆皮/麂皮/网布…）。"""
        nm = f"{g.get('mat_name') or ''} {g.get('name') or ''}".lower()
        for keys, (kmc, kst) in NAME_HINTS:
            if kst and kmc == cls and any(k in nm for k in keys):
                return kst
        return ""

    if cat in CATEGORY_TO_MATERIAL:
        cmc, cst = CATEGORY_TO_MATERIAL[cat]
        return cmc, (st or cst or _sub_from_name(cmc))

    # 分类词表常见写法是"天然皮革/纺织织物/毛皮/橡胶"，允许包含匹配
    for key, (cmc, cst) in CATEGORY_TO_MATERIAL.items():
        if cat and (key in cat or cat in key):
            return cmc, (st or cst or _sub_from_name(cmc))

    name = f"{g.get('mat_name') or ''} {g.get('name') or ''}".lower()
    for keys, pair in NAME_HINTS:
        if any(k in name for k in keys):
            return pair[0], (st or pair[1])

    return DEFAULT_CLASS, st


# ===========================================================================
# 2. 选区 → 引擎可用的 mask
# ===========================================================================
def rasterize_polys(polys: List[List[Any]], size: Tuple[int, int]) -> Optional[np.ndarray]:
    """只有轮廓没有位图时自己栅格化。

    引擎在 groups 里既无 mask 也无 polys 时是 `continue`——整条链路"成功返回原图"，
    这是最坏的一种失败（不报错、看着像没生效）。
    """
    if not polys or not size:
        return None
    W, H = size
    canvas = Image.new("L", (W, H), 0)
    d = ImageDraw.Draw(canvas)
    for pts in polys:
        try:
            xy = [(float(p[0]), float(p[1])) for p in pts
                  if isinstance(p, (list, tuple)) and len(p) >= 2]
        except Exception:                                       # noqa: BLE001
            continue
        if len(xy) >= 3:
            d.polygon(xy, fill=255)
    arr = np.asarray(canvas, dtype=np.uint8)
    return arr if arr.any() else None


def mask_bbox(mask: Any) -> Optional[Tuple[int, int, int, int]]:
    if isinstance(mask, Image.Image):
        return mask.convert("L").point(lambda v: 255 if v > 127 else 0).getbbox()
    m = np.asarray(mask)
    if m.ndim != 2:
        return None
    th = 1.5 if float(m.max()) > 1.5 else 0.5
    ys, xs = np.nonzero(m > th)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _pattern_size(pat_src: Any) -> Optional[Tuple[int, int]]:
    try:
        im, _ = _decode_pattern_rgba(pat_src)
        return im.size
    except Exception:                                           # noqa: BLE001
        return None


# ===========================================================================
# 3. 位姿换算（核心：不做这一步，落点偏 185px）
# ===========================================================================
def spec_from_frontend(g: Dict[str, Any], bbox: Tuple[int, int, int, int],
                       size: Optional[Tuple[int, int]] = None) -> Dict[str, Any]:
    """前端 (scale, ox, oy, rot, mode) → 引擎 (cx_norm, cy_norm, scale, rot, tile_mode)。

    换算：tw = 图案宽 × s_fe；engine.scale = tw / bbox_w；
          图案中心 = (ox, oy) + R(rot)·(tw/2, th/2)；再换成 bbox 比例偏移。
    旋转枢轴差异必须补进中心位移，否则一开旋转就偏 108px（rot=18° 实测）。
    """
    bx0, by0, bx1, by1 = bbox
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)

    ps = _pattern_size(g.get("pattern") or g.get("fabric")) or (512, 512)
    pw, ph = ps
    s_fe = float(g.get("scale") if g.get("scale") is not None else 1.0)
    tw = max(4.0, pw * s_fe)
    th = max(4.0, tw * ph / max(1.0, float(pw)))

    ox = float(g.get("ox") if g.get("ox") is not None
               else (bx0 + bx1) * 0.5 - tw * 0.5)
    oy = float(g.get("oy") if g.get("oy") is not None
               else (by0 + by1) * 0.5 - th * 0.5)
    rot = float(g.get("rot") or 0.0)

    rad = math.radians(rot)
    co, si = math.cos(rad), math.sin(rad)
    hx, hy = tw * 0.5, th * 0.5
    # 屏幕坐标 y 向下：(hx,hy) 顺时针转 rot 后的落点
    cx = ox + hx * co - hy * si
    cy = oy + hx * si + hy * co

    bcx, bcy = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
    out: Dict[str, Any] = {
        "cx_norm": (cx - bcx) / bw,
        "cy_norm": (cy - bcy) / bh,
        "scale": tw / bw,
        "rot": rot,
        "tile_mode": "repeat" if str(g.get("mode") or "repeat").lower() == "repeat" else "single",
        "opacity": float(g.get("opacity") if g.get("opacity") is not None else 1.0),
    }
    # 二期灰度开关：线性着色 / 圆柱包裹 / 旧印花擦除（默认关）
    for k in ("linear", "cyl_wrap", "cyl_wrap_k", "erase_old_print"):
        if k in g:
            out[k] = g[k]
    return out


def engine_groups_from_request(groups: List[Dict[str, Any]],
                               size: Optional[Tuple[int, int]] = None,
                               occluder_mask: Any = None) -> List[Dict[str, Any]]:
    """`Handler._groups()` 的输出 → `render_pattern_regions()` 能吃的输入。"""
    out: List[Dict[str, Any]] = []
    for src_idx, g in enumerate(groups):
        src = g.get("pattern") or g.get("pattern_image") or g.get("fabric")
        if not src:
            continue

        mask = g.get("mask")
        if mask is None and g.get("polys"):
            mask = rasterize_polys(g.get("polys"), size or (0, 0))
        if mask is None:
            continue

        bbox = mask_bbox(mask)
        if bbox is None:
            continue

        spec = dict(g.get("pattern_spec") or {})
        if not spec:
            spec = spec_from_frontend(g, bbox, size)

        mc, st = resolve_group_material(g)
        # 透明底快速近似标记要落在 spec 里，pattern_render.blend_pattern 才能读到
        if g.get("translucent"):
            spec["translucent"] = True
        eg: Dict[str, Any] = {
            "mask": mask,
            "pattern": src,
            "pattern_spec": spec,
            "mat_class": mc,
            "sub_type": st,
            "_src_idx": src_idx,   # 回写 eff_mask / opacity 用，勿参与渲染
        }
        if occluder_mask is not None:
            eg["occluder_mask"] = occluder_mask
        out.append(eg)
    return out


# ===========================================================================
# 4. 请求 → 引擎输入（含 _groups 白名单丢字段的补回）
# ===========================================================================
MERGE_KEYS = ("pattern", "pattern_image", "pattern_spec", "mat_class", "sub_type",
              "mat_type", "part_name", "has_alpha", "pattern_wh", "erase_old_print",
              "linear", "cyl_wrap", "cyl_wrap_k", "part_names", "translucent")


def merge_raw_group_fields(groups: List[Dict[str, Any]],
                           raw_groups: List[Any]) -> List[Dict[str, Any]]:
    """把 `_groups()` 白名单丢掉的图案字段按组下标补回来。

    注意不能用 `k not in g` 判断：`_groups` 给 mat_class / mat_name 默认空串，
    空串也算"存在"，会把前端真值挡掉。
    返回的是浅拷贝，不动 handler 手里的 groups（后续链路还要用）。
    """
    out: List[Dict[str, Any]] = []
    for i, g in enumerate(groups):
        g = dict(g)
        rg = raw_groups[i] if (i < len(raw_groups) and isinstance(raw_groups[i], dict)) else {}
        for k in MERGE_KEYS:
            if rg.get(k) and not g.get(k):
                g[k] = rg[k]
        if not g.get("mat_class"):
            mc, st = resolve_group_material(g)
            g["mat_class"] = mc
            g["sub_type"] = st or g.get("sub_type") or ""
        out.append(g)
    return out
