# -*- coding: utf-8 -*-
"""
pattern_patch_fixed.py — 修正版 server_pattern_patch

对照原始补丁（Downloads/server_pattern_patch (1).py），逐条列出改动与依据。

--- 崩溃类（直接 500 / AttributeError）------------------------------------------
F1  self._json(400, {...})           → self._json({...}, 400)
    真签名是 _json(self, obj, code=200)（server.py:5167），原写法把 dict 当 code。

F2  base = self._base_image(req)     → base, _iid = self._base_image(req)
    它返回 (im, iid) 元组（server.py:5370），原写法下一行 base.size 就炸。

F3  self._color_material_reference() → 模块级函数（server.py:1949），不能挂在 self 上。
    改为可注入 matref_fn，默认从 globals() 取（补丁并入 server.py 后即可用）。

F4  _decode_pattern_rgba 未导入       → 补进 import（它在 pattern_render.py:297）。

F5  groups 只有 polys 没有 mask 时，引擎 for 循环直接 continue，
    整条链路"成功返回原图"——最坏的一种失败（不报错、看着像没生效）。
    补 polys 栅格化兜底。

F6  把前端 group 直接喂引擎会整体错位，因为两套坐标语义不同：
      前端 app.js:drawTiled  tw = 图案像素宽 × scale，网格原点 (ox,oy) 是像素，旋转绕 (ox,oy)
      引擎 _warp_pattern_to_roi  target_w = bbox宽 × scale，中心是 bbox 比例偏移，旋转绕中心
    引擎还有一层危险兜底：spec 为空时拿 ox 直接当 cx_norm（像素→比例），
    偏 300 倍也照样出图。新增 engine_groups_from_request() 做显式换算，
    并把旋转枢轴差异补到中心位移里（这就是上一轮实测 110~325px 漂移的来源）。

--- 静默失效（不报错，但等于没写）---------------------------------------------
S1  前端 groupPayload（app.js:1619）根本不发 mat_class，只发 mat_name/mat_category/pbr_pack。
    于是 resolve_material_params("") 永远落到 DEFAULT_CLASS，
    MATERIAL_CRAFT_HINTS 里 8 条工艺词实际只有 natural_leather 可能被命中
    —— 这套补丁的核心卖点（网布留孔、绒面无硬边）生效 0%。
    修：resolve_group_material() 按 mat_class → mat_category → mat_name 三级回退，
    分类词表对齐前端 SYS_TAGS（app.js:3433）。

S2  原补丁只给 groups[0] 写 _pattern_has_alpha，而 prompt 是逐组读的
    → 多面板时所有面板按第 0 组的覆盖规则走（透明底母题会被当成满幅矩形印）。
    修：逐组 decode、逐组标记。

--- 顺手修（否则会卡在上游，与"能不能跑"同级）----------------------------------
B1  四张 2048 PNG base64 后约 25~30MB，多数网关 20MB 直接打回。
    → 非 alpha 图（Image 1/2/4）转 JPEG q92，只有 Image 3 保 PNG（要 alpha）。

--- 未在本文件里改、仍属策略层的三件事（见评估文档 §八/§九）--------------------
P-1 layout_guide 用 0.78 不透明度 = 给模型一张"已经平贴好的成片近似"，
    这是照抄惯性最强的锚，不是草图。建议降到 0.35~0.45，或只给定位框 + 稀疏网格。
    本文件保留 0.78 为默认值（不擅自改设计），但把它提成参数 guide_opacity。
P-2 遮挡物必须在 guide 阶段就挖掉（occluder_mask 直通引擎），
    不能靠 prompt 里那句 "stop strictly behind occluders" —— 模型照图走，不照字走。
P-3 detail_reinject=0.35 仍回注原图高频（旧印花边缘会跟着回来）。
    推荐走 warp_field_extract：模型只供形变场，像素全部来自确定性渲染。
"""

from __future__ import annotations

import base64
import io
import json
import math
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

from pattern_render import (          # F4：补 _decode_pattern_rgba
    _decode_pattern_rgba,
    pattern_post_recompose,
    render_pattern_regions,
    resolve_material_params,
)

try:                                  # 引擎默认材质类，取不到就退回天然皮革
    from pattern_render import DEFAULT_CLASS
except Exception:                     # noqa: BLE001
    DEFAULT_CLASS = "natural_leather"

JPEG_QUALITY = 92                     # B1


# ===========================================================================
# 1. 词典
# ===========================================================================
PART_3D_GEOMETRY_HINTS: Dict[str, str] = {
    "toe": "dome-shaped 3D toe box curving sharply downward and inward toward the sole edge; apply strong spherical curvature and foreshortening near the front and perimeter.",
    "vamp": "curved 3D vamp arch with natural flex creases; bend pattern lines along the instep curvature and compress/darken them inside flex folds.",
    "quarter": "wrap-around lateral midfoot panel; gently curve the pattern along the arch contour and tuck ink cleanly into overlapping stitch seams.",
    "heel": "tightly wrapped cylindrical heel counter; curve and foreshorten the pattern strongly as it wraps backward around the heel edges.",
    "tongue": "arched padded tongue partially recessed behind shoelaces; follow the convex puffiness and cast realistic lace shadows across the print.",
    "collar": "padded curved ankle collar; wrap pattern softly around the rounded rim.",
    "default": "3D contoured footwear panel; bend and foreshorten the pattern organically along the real surface curvature, creases, and seam borders of Image 1.",
}

MATERIAL_CRAFT_HINTS: Dict[str, str] = {
    "natural_leather": (
        "UV flatbed direct-printed onto natural pebbled/smooth leather: "
        "ink conforms tightly to every leather grain bump and micro-crease, "
        "preserving continuous glossy leather specular highlights ON TOP of the printed ink."
    ),
    "patent": (
        "printed beneath a glossy patent leather clear coat: "
        "crisp vibrant pattern with sharp mirror-like specular reflections and soft environment sheen floating above the artwork."
    ),
    "suede": (
        "dyed/printed into soft brushed suede nap: "
        "slightly muted ink absorption with softly feathered micro-fuzzy edges (NO sharp plastic decal borders), completely matte with zero specular glare."
    ),
    "synthetic_leather": (
        "direct-printed onto smooth PU/PVC synthetic leather: "
        "clean high-contrast ink adhering smoothly to the coated surface with sleek directional specular highlights."
    ),
    "textile": (
        "DTG ink absorbed into woven canvas/twill textile fibers: "
        "slightly matte ink absorption where the woven warp-and-weft texture runs visibly through the entire pattern."
    ),
    "mesh": (
        "sublimation printed EXCLUSIVELY onto the raised knit/mesh yarns: "
        "every open mesh perforation/hole from Image 1 MUST remain hollow, dark, and unprinted, naturally breaking up the pattern."
    ),
    "fur": (
        "dyed softly into plush fur/shearling pile: "
        "pattern follows the directional hair strands with gentle chroma diffusion, soft depth shadows, and zero flat edges."
    ),
    "rubber": (
        "pad-printed onto moulded rubber/EVA foam: "
        "clean matte-satin ink following moulded ridges with soft broad sheen."
    ),
}

# S1：材质回退词表与换算层已抽到 pattern_bridge（正式模块），此处只做转出，
# 保证这份评审补丁与线上链路共用同一份实现，不会各改各的。
from pattern_bridge import (          # noqa: E402
    CATEGORY_TO_MATERIAL,
    NAME_HINTS,
    engine_groups_from_request,
    merge_raw_group_fields,
    resolve_group_material,
    spec_from_frontend,
)


def _match_part_hint(part_name: str) -> str:
    p = (part_name or "").lower()
    if any(k in p for k in ("toe", "鞋头", "前掌")):
        return PART_3D_GEOMETRY_HINTS["toe"]
    if any(k in p for k in ("vamp", "鞋面", "前帮")):
        return PART_3D_GEOMETRY_HINTS["vamp"]
    if any(k in p for k in ("quarter", "side", "鞋腰", "侧", "帮面")):
        return PART_3D_GEOMETRY_HINTS["quarter"]
    if any(k in p for k in ("heel", "后跟", "后帮")):
        return PART_3D_GEOMETRY_HINTS["heel"]
    if any(k in p for k in ("tongue", "鞋舌")):
        return PART_3D_GEOMETRY_HINTS["tongue"]
    if any(k in p for k in ("collar", "鞋口", "领口")):
        return PART_3D_GEOMETRY_HINTS["collar"]
    return PART_3D_GEOMETRY_HINTS["default"]


# ===========================================================================
# 2. Prompt
# ===========================================================================
def build_nanobanana_pattern_prompt(groups: List[Dict[str, Any]], has_matref: bool = True) -> str:
    """构造针对 nano-banana-pro 的 3D 曲面印花指令。"""
    order_lines: List[str] = []
    for idx, g in enumerate(groups, 1):
        mc, st = resolve_group_material(g)                     # S1
        params = resolve_material_params(mat_class=mc, sub_type=st)
        mkey = params["sub_type"] if params["sub_type"] in MATERIAL_CRAFT_HINTS else params["mat_class"]
        craft = MATERIAL_CRAFT_HINTS.get(mkey, MATERIAL_CRAFT_HINTS["natural_leather"])

        part_name = g.get("part_name") or g.get("mat_name") or g.get("name") or f"Panel #{idx}"
        # 部位几何：先看显式 part_name，再看 name 里是否带"鞋头/后跟"等字样
        part_3d = _match_part_hint(f"{g.get('part_name') or ''} {g.get('name') or ''}")
        spec = g.get("pattern_spec") or {}

        is_repeat = str(spec.get("tile_mode", "single")).lower() == "repeat"
        has_alpha = bool(g.get("_pattern_has_alpha", False))    # S2：逐组的标记

        if has_alpha:
            coverage = (
                "TRANSPARENT-BACKGROUND PNG ARTWORK: print ONLY the opaque motif from Image 3 onto Image 1; "
                "all transparent areas around the motif MUST keep Image 1's exact original shoe color, grain, and lighting."
            )
        elif is_repeat:
            coverage = (
                "FULL-COVERAGE ALL-OVER PRINT: tile and print Image 3 across the entire selected panel, "
                "replacing the panel's base color while 100% preserving Image 1's 3D shape, creases, stitches, and material texture."
            )
        else:
            coverage = (
                "FULL-RECTANGLE PRINT: print Image 3 (including its background) cleanly within the placed region shown in Image 2, "
                "while 100% preserving Image 1's 3D shape, creases, stitches, and material texture."
            )

        order_lines.append(
            f"Panel {idx} ({part_name}) [{mc}{('/' + st) if st else ''}]:\n"
            f"  - Coverage Rule: {coverage}\n"
            f"  - 3D Geometry & Curvature: {part_3d}\n"
            f"  - Printing Craft & Material Physics: {craft}"
        )

    matref_line = (
        "- Image 4 (MATERIAL_CLOSEUP): Authentic high-resolution crop of the original shoe material from Image 1. "
        "Match this exact surface grain, pore/weave scale, and specular response on the printed area.\n"
        if has_matref
        else ""
    )

    return (
        "You are an expert commercial footwear photographer and physical print-rendering artist.\n\n"
        "IMAGE ROLES (READ CAREFULLY):\n"
        "- Image 1 (BASE_SHOE): The master studio photograph. Keep its camera angle, silhouette, lighting direction, "
        "background, sole, shoelaces, stitching, and ALL unedited regions 100% pixel-identical.\n"
        "- Image 2 (LAYOUT_GUIDE — FLAT 2D PLACEMENT DRAFT ONLY): Shows ONLY where the pattern sits, its approximate size, "
        "rotation angle, and panel boundary/occlusion clipping. Image 2 is intentionally flat and semi-translucent—DO NOT copy "
        "Image 2's flat 2D sticker appearance.\n"
        "- Image 3 (SOURCE_PATTERN): The clean, sharp original pattern artwork. Use Image 3 as the authoritative source for "
        "artwork details, brushstrokes, watercolor gradients, linework, and colors.\n"
        f"{matref_line}\n"
        "MANDATORY 3D SURFACE-MAPPING & REALISM RULES:\n"
        "1. Lock Placement, Unlock 3D Curvature: Keep the pattern's center position, scale, and rotation anchored to Image 2, "
        "but RE-PROJECT and WARP the artwork from Image 3 onto the real 3D geometry of Image 1 so it curves, bends, and "
        "foreshortens naturally over the shoe's 3D surface—never looking like a flat 2D sticker pasted on top.\n"
        "2. Structural Integration: Where the pattern crosses flex creases, folds, stitch lines, piping, or overlapping panels "
        "in Image 1, the printed artwork must physically compress into the creases, tuck cleanly under stitching, and stop "
        "strictly behind occluders (shoelaces, eyelets, buckles).\n"
        "3. Lighting & Specular Continuity: Inherit Image 1's exact directional lighting, ambient occlusion near the sole/seams, "
        "and real material specular highlights ON TOP of the ink.\n\n"
        "PER-PANEL EXECUTION SPEC:\n"
        + "\n".join(order_lines)
        + "\n\nOutput a single photorealistic commercial product photograph of the finished shoe."
    )


# ===========================================================================
# 3. 换算层 —— 已移至 pattern_bridge.py（本文件顶部 import 转出）
#    线上链路（server.py）直接 import pattern_bridge，不再依赖这份评审补丁。
# ===========================================================================


# ===========================================================================
# 4. 请求体瘦身（B1）
# ===========================================================================
def _img_data_url(im: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    if fmt.upper() == "JPEG":
        rgb = im.convert("RGB")
        # 透明区先铺白，否则 JPEG 会变黑（这一步不做，半透明引导图会出黑框）
        if im.mode in ("RGBA", "LA", "P"):
            rgba = im.convert("RGBA")
            bg = Image.new("RGB", rgba.size, (255, 255, 255))
            bg.paste(rgba, mask=rgba.getchannel("A"))
            rgb = bg
        rgb.save(buf, format="JPEG", quality=JPEG_QUALITY, optimize=True, subsampling=1)
        mime = "image/jpeg"
    else:
        im.save(buf, format="PNG", compress_level=3)
        mime = "image/png"
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_nanobanana_messages(
    base_im: Image.Image,
    layout_guide_im: Image.Image,
    raw_pattern_im: Image.Image,
    prompt_text: str,
    matref_im: Optional[Image.Image] = None,
) -> List[Dict[str, Any]]:
    """图文交替 content。Image 1/2/4 走 JPEG（无 alpha 需求），Image 3 保 PNG。"""
    content: List[Dict[str, Any]] = [
        {"type": "text", "text": "[Image 1: BASE_SHOE — Original studio shoe photo (3D structure & lighting master)]"},
        {"type": "image_url", "image_url": {"url": _img_data_url(base_im, "JPEG")}},
        {"type": "text", "text": "[Image 2: LAYOUT_GUIDE — Flat 2D placement draft ONLY (shows position/scale/rotation; re-warp in 3D)]"},
        {"type": "image_url", "image_url": {"url": _img_data_url(layout_guide_im, "JPEG")}},
        {"type": "text", "text": "[Image 3: SOURCE_PATTERN — Clean high-res original pattern artwork]"},
        {"type": "image_url", "image_url": {"url": _img_data_url(raw_pattern_im.convert("RGBA"), "PNG")}},
    ]
    if matref_im is not None:
        content.extend([
            {"type": "text", "text": "[Image 4: MATERIAL_CLOSEUP — Real shoe surface material close-up from Image 1]"},
            {"type": "image_url", "image_url": {"url": _img_data_url(matref_im, "JPEG")}},
        ])
    content.append({"type": "text", "text": prompt_text})
    return [{"role": "user", "content": content}]


# ===========================================================================
# 5. 预览路由（F1/F2/F5/F6 都在这条路上）
# ===========================================================================
def api_pattern_preview(handler: Any, raw: bytes) -> None:
    """POST /api/pattern_preview → {"ok":true,"image":"<base64 PNG>","width":..,"height":..,"ms":..}"""
    t0 = time.perf_counter()
    try:
        req = json.loads(raw.decode("utf-8"))
    except Exception as e:                                     # noqa: BLE001
        return handler._json({"ok": False, "msg": f"JSON 解析失败: {e}"}, 400)   # F1

    base, _iid = handler._base_image(req)                       # F2
    if base is None:
        return handler._json({"ok": False, "msg": "缺少底图 (image_id / base)"}, 400)

    groups = handler._groups(req, base.size)
    if not groups:
        return handler._json({"ok": False, "msg": "缺少有效选区 (groups / masks)"}, 400)

    # _groups 只保留白名单字段，图案/材质相关的要在这一层补回来。
    # 注意不能写 "k not in g"：_groups 里 mat_class / mat_name 有默认空串，
    # 空串也算"存在"，会把前端真值挡掉（原补丁就是这么静默丢字段的）。
    raw_groups = req.get("groups") or []
    for i, g in enumerate(groups):
        if i >= len(raw_groups):
            break
        rg = raw_groups[i] if isinstance(raw_groups[i], dict) else {}
        for k in ("pattern", "pattern_image", "pattern_spec", "mat_class", "sub_type",
                  "mat_type", "part_name"):
            if rg.get(k) and not g.get(k):
                g[k] = rg[k]
        if not g.get("mat_class"):                              # S1
            mc, st = resolve_group_material(g)
            g["mat_class"], g["sub_type"] = mc, st or g.get("sub_type") or ""

    eg = engine_groups_from_request(groups, base.size)
    if not eg:
        return handler._json({"ok": False, "msg": "选区无法栅格化 (mask / polys 均为空)"}, 400)

    max_side = int(req.get("preview_max_side", 960))
    try:
        im = render_pattern_regions(base_img=base, groups=eg, max_side=max_side, use_cache=True)
    except Exception as e:                                      # noqa: BLE001
        return handler._json({"ok": False, "msg": f"图案预览失败: {type(e).__name__}: {e}"}, 500)

    b64 = _img_data_url(im, "PNG").split(",", 1)[1]
    return handler._json({
        "ok": True,
        "image": b64,
        "width": im.width,
        "height": im.height,
        "ms": int(round((time.perf_counter() - t0) * 1000)),
    })


# ===========================================================================
# 6. 成片链路的三步准备（替换原补丁的【步骤 A】）
# ===========================================================================
def build_layout_guide(base: Image.Image,
                       groups: List[Dict[str, Any]],
                       guide_opacity: float = 0.78,
                       occluder_mask: Any = None,
                       max_side: Optional[int] = None) -> Optional[Image.Image]:
    """Image 2。occluder_mask 传进来时，鞋带/内衬在 guide 阶段就被挖掉（P-2）。"""
    eg = engine_groups_from_request(groups, base.size, occluder_mask=occluder_mask)
    if not eg:
        return None
    for g in eg:
        sp = dict(g.get("pattern_spec") or {})
        sp["opacity"] = min(float(guide_opacity), float(sp.get("opacity", 1.0)))
        g["pattern_spec"] = sp
    return render_pattern_regions(base_img=base, groups=eg, max_side=max_side, use_cache=False)


def decode_patterns_per_group(groups: List[Dict[str, Any]]) -> Dict[str, Any]:
    """S2：逐组解出原始图案与 alpha 标记，返回 (第一张图案, 逐组 has_alpha)。"""
    first_im: Optional[Image.Image] = None
    alpha_map: Dict[int, bool] = {}
    for i, g in enumerate(groups):
        src = g.get("pattern") or g.get("fabric")
        if not src:
            continue
        try:
            im, has_alpha = _decode_pattern_rgba(src)
        except Exception:                                       # noqa: BLE001
            continue
        g["_pattern_has_alpha"] = has_alpha                 # 逐组，不是只有第 0 组
        alpha_map[i] = has_alpha
        if first_im is None:
            first_im = im
    return {"first_pattern": first_im, "has_alpha": alpha_map}


def get_material_reference(base: Image.Image, mask: Any,
                           matref_fn: Optional[Any] = None) -> Optional[Image.Image]:
    """F3：_color_material_reference 是 server.py 的模块级函数，不能挂在 self 上。"""
    fn = matref_fn or globals().get("_color_material_reference")
    if fn is None:
        return None
    try:
        return fn(base, mask)
    except Exception:                                           # noqa: BLE001
        return None
