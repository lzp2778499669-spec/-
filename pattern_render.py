# -*- coding: utf-8 -*-
"""
pattern_render.py — 图案替换物理渲染引擎（零 PBR 贴图依赖，纯 numpy + PIL）

核心设计原则：
1. 不做自动去底：
   - 透明底 PNG（Alpha 通道存在有效透明像素）→ 直接使用自带 Alpha，透明区 100% 保留原鞋底色与纹理。
   - 带底图片（JPG / 不透明 PNG）→ 整张图覆盖选区 Albedo，支持可选 blend_mode="multiply"（适合白底水彩）。
2. 零 PBR 贴图实现多材质真实感：
   - 直接复用 color_material.py 的 5 大材质分类（natural_leather / synthetic_leather / textile / fur / rubber 及 patent / suede / mesh 子类）。
   - 从原鞋图现场分解：宏观光影 (L_macro) + 微观凹凸 (L_micro) + 高光反射 (Specular) + 孔洞镂空 (Holes) + 内缘接触阴影 (Edge AO)。
3. 极速效果预览（50~150ms）：
   - 预览模式自动降采样至 max_side=960，并对原鞋选区物理分解层做内存 LRU 缓存。
   - 拖动/缩放/旋转图案后再次点击预览，只重算图案仿射变换 + 矩阵融合。
4. 预览与最终生成 100% 位置一致：
   - 统一使用「选区外接矩形 (Mask BBox) 归一化坐标」：(cx_norm, cy_norm, scale, rot)。
   - /api/pattern_preview 与 /api/generate 共用同一套几何映射与物理渲染函数。
"""

from __future__ import annotations

import base64
import hashlib
import io
import math
import time
from collections import OrderedDict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageFilter

# 优先复用仓库内的 color_material.py；独立运行时回退到内置镜像预设
try:
    from color_material import COLOR_CLASSES, DEFAULT_CLASS  # type: ignore
except Exception:
    DEFAULT_CLASS = "natural_leather"
    COLOR_CLASSES = {
        "natural_leather": {
            "label_cn": "天然皮革",
            "en": "natural hide leather",
            "types": ("leather", "suede", "patent"),
            "preset": {
                "gamma": 1.10, "spec_keep": 0.85, "spec_tight": 1.6, "spec_gain": 0.62,
                "spec_tint": 0.10, "sheen": 0.35, "shadow_sat": 0.55, "high_sat": 0.45,
                "warm": -1.2, "relief": 0.55, "edge_ao": 6, "chroma_scat": 1.5,
                "strand": 0.0, "flat_grad": 0.55, "flat_spec": 0.45,
            },
            "sub": {
                "patent": {
                    "spec_keep": 1.25, "spec_tight": 1.0, "spec_gain": 0.76,
                    "sheen": 0.55, "gamma": 1.18, "shadow_sat": 0.35, "relief": 0.20,
                },
                "suede": {
                    "spec_keep": 0.05, "spec_gain": 0.06, "sheen": 0.02,
                    "relief": 0.95, "gamma": 0.92, "shadow_sat": 0.70, "chroma_scat": 2.4,
                },
            },
        },
        "synthetic_leather": {
            "label_cn": "人造革",
            "en": "PU/PVC synthetic leather",
            "types": ("pu",),
            "preset": {
                "gamma": 1.06, "spec_keep": 1.00, "spec_tight": 1.1, "spec_gain": 0.70,
                "spec_tint": 0.06, "sheen": 0.50, "shadow_sat": 0.35, "high_sat": 0.55,
                "warm": -0.8, "relief": 0.40, "edge_ao": 4, "chroma_scat": 0.8,
                "strand": 0.0, "flat_grad": 0.55, "flat_spec": 0.55,
            },
            "sub": {},
        },
        "textile": {
            "label_cn": "纺织/织物",
            "en": "textile / woven fabric",
            "types": ("knit", "mesh", "canvas", "denim"),
            "preset": {
                "gamma": 0.96, "spec_keep": 0.22, "spec_tight": 2.6, "spec_gain": 0.22,
                "spec_tint": 0.30, "sheen": 0.05, "shadow_sat": 0.70, "high_sat": 0.20,
                "warm": -0.5, "relief": 0.85, "edge_ao": 8, "chroma_scat": 1.2,
                "strand": 0.0, "flat_grad": 0.50, "flat_spec": 0.25,
            },
            "sub": {},
        },
        "fur": {
            "label_cn": "毛皮/皮毛一体",
            "en": "fur / shearling pile",
            "types": ("fur",),
            "preset": {
                "gamma": 0.90, "spec_keep": 0.10, "spec_tight": 4.0, "spec_gain": 0.12,
                "spec_tint": 0.35, "sheen": 0.00, "shadow_sat": 0.45, "high_sat": 0.10,
                "warm": 0.6, "relief": 0.50, "edge_ao": 10, "chroma_scat": 2.2,
                "strand": 0.55, "flat_grad": 0.45, "flat_spec": 0.20,
            },
            "sub": {},
        },
        "rubber": {
            "label_cn": "橡胶/发泡",
            "en": "moulded rubber / EVA foam",
            "types": ("rubber",),
            "preset": {
                "gamma": 1.02, "spec_keep": 0.55, "spec_tight": 3.2, "spec_gain": 0.38,
                "spec_tint": 0.45, "sheen": 0.55, "shadow_sat": 0.30, "high_sat": 0.30,
                "warm": -1.5, "relief": 0.15, "edge_ao": 5, "chroma_scat": 1.6,
                "strand": 0.0, "flat_grad": 0.55, "flat_spec": 0.40,
            },
            "sub": {},
        },
    }


# ---------------------------------------------------------------------------
# 印花专属材质物理扩展参数（补充 color_material.py 中未覆盖的印花特性）
# ---------------------------------------------------------------------------
PATTERN_MATERIAL_EXT: Dict[str, Dict[str, Any]] = {
    # 天然皮革（光面/荔枝纹）：油墨附着表层，高锐度，强高光，明显颗粒凹凸微位移
    "natural_leather": {
        "ink_absorb": 0.06,        # 纤维吃色度（0=油墨浮于表面，越大越吃色发灰）
        "sat_scale": 0.98,         # 图案饱和度保持系数
        "edge_soften": 0.0,        # 图案微柔化半径 px（0=保持锐利）
        "bump_strength": 1.05,     # 高频凹凸叠加强度
        "micro_disp": 1.2,         # 颗粒/褶皱微位移幅度 px
        "hole_cut": False,         # 是否扣除暗孔（网布专用）
        "ink_emboss": 0.12,        # 透明 PNG 边缘微油墨厚度感
    },
    # 漆皮/镜面革：极高反光，表面平整
    "patent": {
        "ink_absorb": 0.02,
        "sat_scale": 1.02,
        "edge_soften": 0.0,
        "bump_strength": 0.35,
        "micro_disp": 0.4,
        "hole_cut": False,
        "ink_emboss": 0.08,
    },
    # 麂皮/翻毛皮：强烈吃色、边缘微绒化、无镜面高光
    "suede": {
        "ink_absorb": 0.24,
        "sat_scale": 0.80,
        "edge_soften": 0.8,
        "bump_strength": 1.35,
        "micro_disp": 1.4,
        "hole_cut": False,
        "ink_emboss": 0.0,
    },
    # 人造革 PU/PVC：涂层感强，清晰度高，强高光
    "synthetic_leather": {
        "ink_absorb": 0.04,
        "sat_scale": 1.00,
        "edge_soften": 0.0,
        "bump_strength": 0.80,
        "micro_disp": 0.8,
        "hole_cut": False,
        "ink_emboss": 0.15,
    },
    # 帆布/斜纹织物/针织：明显纤维吸墨，强经纬凹凸，哑光
    "textile": {
        "ink_absorb": 0.16,
        "sat_scale": 0.88,
        "edge_soften": 0.4,
        "bump_strength": 1.30,
        "micro_disp": 1.3,
        "hole_cut": False,
        "ink_emboss": 0.0,
    },
    # 网布/飞织：强制扣除镂空网眼孔洞，网丝强立体感
    "mesh": {
        "ink_absorb": 0.14,
        "sat_scale": 0.90,
        "edge_soften": 0.3,
        "bump_strength": 1.40,
        "micro_disp": 1.5,
        "hole_cut": True,
        "ink_emboss": 0.0,
    },
    # 毛皮/皮毛一体：柔和毛绒吃色、边缘柔化
    "fur": {
        "ink_absorb": 0.28,
        "sat_scale": 0.76,
        "edge_soften": 1.3,
        "bump_strength": 1.15,
        "micro_disp": 2.0,
        "hole_cut": False,
        "ink_emboss": 0.0,
    },
    # 橡胶/发泡：平整、微宽反光
    "rubber": {
        "ink_absorb": 0.08,
        "sat_scale": 0.94,
        "edge_soften": 0.2,
        "bump_strength": 0.45,
        "micro_disp": 0.4,
        "hole_cut": False,
        "ink_emboss": 0.10,
    },
}


def resolve_material_params(mat_class: str = "", sub_type: str = "") -> Dict[str, Any]:
    """合并 color_material.py 的基础物理预设与印花专属扩展参数。"""
    mc = (mat_class or DEFAULT_CLASS).strip().lower()
    st = (sub_type or "").strip().lower()

    # 兼容前端直接把 patent / suede / mesh / canvas 传进 mat_class 的情况
    alias_to_pair = {
        "patent": ("natural_leather", "patent"),
        "suede": ("natural_leather", "suede"),
        "leather": ("natural_leather", ""),
        "pu": ("synthetic_leather", ""),
        "pvc": ("synthetic_leather", ""),
        "mesh": ("textile", "mesh"),
        "knit": ("textile", "knit"),
        "canvas": ("textile", "canvas"),
        "denim": ("textile", "denim"),
    }
    if mc in alias_to_pair and not st:
        mc, st = alias_to_pair[mc]
    if mc not in COLOR_CLASSES:
        mc = DEFAULT_CLASS

    cls_cfg = COLOR_CLASSES[mc]
    params = dict(cls_cfg["preset"])
    sub_map = cls_cfg.get("sub") or {}
    if st in sub_map:
        params.update(sub_map[st])

    ext_key = st if st in PATTERN_MATERIAL_EXT else mc
    params.update(PATTERN_MATERIAL_EXT.get(ext_key, PATTERN_MATERIAL_EXT[DEFAULT_CLASS]))
    params["mat_class"] = mc
    params["sub_type"] = st
    params["label_cn"] = cls_cfg.get("label_cn", mc)
    params["en"] = cls_cfg.get("en", mc)
    return params


# ---------------------------------------------------------------------------
# 内存 LRU 缓存：缓存原鞋选区物理分解层，使重复预览耗时降至 50~150ms
# ---------------------------------------------------------------------------
class _PhysicalLayerCache:
    def __init__(self, max_items: int = 24):
        self._max = max_items
        self._store: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        val = self._store.get(key)
        if val is not None:
            self._store.move_to_end(key)
        return val

    def set(self, key: str, val: Dict[str, Any]) -> None:
        self._store[key] = val
        self._store.move_to_end(key)
        while len(self._store) > self._max:
            self._store.popitem(last=False)


_LAYER_CACHE = _PhysicalLayerCache(max_items=24)


def set_layer_cache_max(n: int) -> None:
    """调整物理层缓存条数（就地裁剪，保留已有条目）。

    实测单条 ROI 层约 36MB（2048² 图、466k px 选区），默认 24 条最坏 0.9GB。
    线上同时只服务「当前一张底图 + 一两个材质类」，6 条足够（约 215MB），
    由 server.py 启动时下调，避免长时间运行时内存缓慢爬升。
    """
    _LAYER_CACHE._max = max(1, int(n))
    while len(_LAYER_CACHE._store) > _LAYER_CACHE._max:
        _LAYER_CACHE._store.popitem(last=False)


def _fast_hash(arr: np.ndarray) -> str:
    """对大数组做极速抽样哈希，避免每帧全量 md5 耗时。"""
    h = hashlib.blake2b(digest_size=12)
    h.update(str(arr.shape).encode("ascii"))
    h.update(arr[::8, ::8].tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------------
# 基础图像工具（纯 numpy + PIL）
# ---------------------------------------------------------------------------
def _blur_f32(arr: np.ndarray, radius: float) -> np.ndarray:
    """用 PIL GaussianBlur 对 float32 单通道图做高速高斯模糊。"""
    if radius <= 0.1:
        return arr.copy()
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return arr.copy()
    u8 = np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
    blurred = Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=radius))
    out = np.asarray(blurred, dtype=np.float32) / 255.0
    return out * (hi - lo) + lo


def _rgb_to_luma(rgb01: np.ndarray) -> np.ndarray:
    return (
        0.299 * rgb01[..., 0]
        + 0.587 * rgb01[..., 1]
        + 0.114 * rgb01[..., 2]
    ).astype(np.float32)


def _rgb_to_sat(rgb01: np.ndarray) -> np.ndarray:
    mx = np.max(rgb01, axis=-1)
    mn = np.min(rgb01, axis=-1)
    return np.where(mx > 1e-5, (mx - mn) / np.maximum(mx, 1e-5), 0.0).astype(np.float32)


def _decode_pattern_rgba(pattern_input: Any) -> Tuple[Image.Image, bool]:
    """
    读取图案为 RGBA，并检测是否自带有效透明通道（不做任何自动去底）。
    返回: (rgba_pil_image, has_alpha)
    """
    if isinstance(pattern_input, Image.Image):
        im = pattern_input.convert("RGBA")
    elif isinstance(pattern_input, (bytes, bytearray)):
        im = Image.open(io.BytesIO(pattern_input)).convert("RGBA")
    elif isinstance(pattern_input, str):
        s = pattern_input.strip()
        if s.startswith("data:"):
            s = s.split(",", 1)[1]
        if len(s) > 256 and ("/" in s or "+" in s or "=" in s):
            im = Image.open(io.BytesIO(base64.b64decode(s))).convert("RGBA")
        else:
            im = Image.open(s).convert("RGBA")
    else:
        raise ValueError(f"不支持的图案输入类型: {type(pattern_input)}")

    alpha_arr = np.asarray(im.getchannel("A"), dtype=np.uint8)
    # 只有当存在明显透明像素时，才判定为「已抠好透明底 PNG」
    has_alpha = bool(np.any(alpha_arr < 250))
    return im, has_alpha


def _mask_bbox(mask_f: np.ndarray, thresh: float = 0.05) -> Optional[Tuple[int, int, int, int]]:
    ys, xs = np.where(mask_f > thresh)
    if xs.size == 0 or ys.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


# ---------------------------------------------------------------------------
# 核心 1：从原鞋图单图提取物理层（无需任何 PBR 贴图）
# ---------------------------------------------------------------------------
def decompose_shoe_region(
    base_rgb01: np.ndarray,
    mask_f: np.ndarray,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """
    仅从原鞋图选区 ROI 内提取物理层：
      - shading: 宏观立体光影比值（含 gamma 材质对比度）
      - micro_bump: 微观高频凹凸（荔枝纹/织纹/车缝线）
      - disp_x, disp_y: 基于高频亮度梯度的局部微位移场（模拟油墨随颗粒起伏）
      - spec_rgb: 剥离出的镜面高光层（永远叠在图案最上层）
      - holes: 网布暗孔掩码（1=孔洞镂空区，0=实体网丝）
      - edge_ao: 选区内缘微接触阴影
    """
    bbox = _mask_bbox(mask_f)
    if bbox is None:
        return {"empty": True}

    x0, y0, x1, y1 = bbox
    H, W = base_rgb01.shape[:2]
    pad = 12
    rx0, ry0 = max(0, x0 - pad), max(0, y0 - pad)
    rx1, ry1 = min(W, x1 + pad), min(H, y1 + pad)

    roi_rgb = base_rgb01[ry0:ry1, rx0:rx1]
    roi_m = mask_f[ry0:ry1, rx0:rx1]
    rh, rw = roi_m.shape
    short_side = max(16, min(rh, rw))

    luma = _rgb_to_luma(roi_rgb)
    sat = _rgb_to_sat(roi_rgb)

    # 1. 宏观光影与微观凹凸分离
    #    低频半径随选区尺寸自适应，避免在不同分辨率下光影尺度不一致
    macro_r = max(3.0, min(18.0, short_side * 0.045))
    micro_r = max(1.2, min(4.0, short_side * 0.008))

    l_macro = _blur_f32(luma, macro_r)
    l_mid = _blur_f32(luma, micro_r)
    l_micro = luma - l_mid  # 高频凹凸细节（荔枝纹、经纬线、车缝针孔）

    # 以选区内亮度中位数作为 1.0 基准（防止白鞋/黑鞋底色本身把图案压黑或过曝）
    valid = roi_m > 0.3
    if np.any(valid):
        l_ref = float(np.percentile(l_macro[valid], 62))
    else:
        l_ref = 0.55
    l_ref = max(0.18, min(0.88, l_ref))

    shading_raw = np.clip(l_macro / l_ref, 0.22, 1.45)
    gamma = float(params.get("gamma", 1.0))
    shading = np.power(shading_raw, gamma).astype(np.float32)

    # 2. 镜面高光剥离（高亮度 + 低饱和度 + 高于局部均值的峰值）
    spec_tight = float(params.get("spec_tight", 1.6))
    spec_keep = float(params.get("spec_keep", 0.5))
    spec_gain = float(params.get("spec_gain", 0.4))

    l_spec_base = _blur_f32(luma, max(2.0, spec_tight * 3.0))
    peak = np.clip((luma - l_spec_base) * 3.2, 0.0, 1.0)
    bright_gate = np.clip((luma - 0.58) / 0.35, 0.0, 1.0)
    desat_gate = np.clip(1.0 - sat * 1.35, 0.15, 1.0)
    spec_mask = peak * bright_gate * desat_gate
    # 叠加宽泛曲面反光（sheen）
    sheen = float(params.get("sheen", 0.0))
    if sheen > 0.01:
        sheen_mask = np.clip((l_macro - l_ref * 1.06) / 0.32, 0.0, 1.0) * desat_gate
        spec_mask = np.clip(spec_mask + sheen_mask * sheen * 0.45, 0.0, 1.0)

    spec_strength = float(np.clip(spec_keep * spec_gain, 0.0, 1.15))
    spec_layer = (spec_mask * spec_strength)[..., None].astype(np.float32)

    # 3. 高频微位移场（模拟油墨顺着荔枝纹/织纹起伏）
    gx = np.zeros_like(l_micro)
    gy = np.zeros_like(l_micro)
    gx[:, 1:-1] = (l_micro[:, 2:] - l_micro[:, :-2]) * 0.5
    gy[1:-1, :] = (l_micro[2:, :] - l_micro[:-2, :]) * 0.5

    # 4. 网布暗孔检测（仅当 hole_cut=True 时生效）
    holes = np.zeros((rh, rw), dtype=np.float32)
    if params.get("hole_cut"):
        # 孔洞特征：明显暗于局部背景，且处于选区内部
        local_bg = _blur_f32(luma, max(2.5, short_side * 0.02))
        hole_diff = local_bg - luma
        holes = np.clip((hole_diff - 0.06) / 0.12, 0.0, 1.0)
        holes = np.where(luma < 0.35, holes, holes * 0.25).astype(np.float32)

    # 5. 内缘接触阴影（Edge AO：让选区贴边自然压暗，避免浮在鞋面上）
    ao_px = float(params.get("edge_ao", 5))
    if ao_px > 0.5:
        ao_blur = _blur_f32(roi_m, ao_px * 0.8)
        edge_ao = np.clip(0.88 + 0.12 * np.clip(ao_blur / np.maximum(roi_m, 1e-4), 0.0, 1.0), 0.85, 1.0)
    else:
        edge_ao = np.ones((rh, rw), dtype=np.float32)

    return {
        "empty": False,
        "bbox": bbox,                  # 选区精确外接矩形 (x0, y0, x1, y1)
        "roi": (rx0, ry0, rx1, ry1),   # 带 padding 的计算窗口
        "roi_rgb": roi_rgb,
        "roi_m": roi_m,
        "shading": shading,
        "l_micro": l_micro,
        "gx": gx,
        "gy": gy,
        "spec_layer": spec_layer,
        "holes": holes,
        "edge_ao": edge_ao,
    }


def _get_cached_layers(
    base_rgb01: np.ndarray,
    mask_f: np.ndarray,
    params: Dict[str, Any],
    use_cache: bool = True,
) -> Dict[str, Any]:
    if not use_cache:
        return decompose_shoe_region(base_rgb01, mask_f, params)
    key = (
        f"{_fast_hash(base_rgb01)}:{_fast_hash(mask_f)}:"
        f"{params['mat_class']}:{params['sub_type']}"
    )
    hit = _LAYER_CACHE.get(key)
    if hit is not None:
        return hit
    layers = decompose_shoe_region(base_rgb01, mask_f, params)
    _LAYER_CACHE.set(key, layers)
    return layers


# ---------------------------------------------------------------------------
# 核心 2：归一化坐标几何映射（保证预览与最终生成 100% 位置一致）
# ---------------------------------------------------------------------------
def _warp_pattern_to_roi(
    pat_rgba: Image.Image,
    has_alpha: bool,
    bbox: Tuple[int, int, int, int],
    roi: Tuple[int, int, int, int],
    spec: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    将图案按归一化 BBox 坐标映射到 ROI 像素网格。
    spec 字段：
      - cx_norm: float (默认 0.0) 图案中心相对选区 BBox 中心的 X 偏移比例
      - cy_norm: float (默认 0.0) 图案中心相对选区 BBox 中心的 Y 偏移比例
      - scale:   float (默认 0.8) 图案宽度相对选区 BBox 宽度的比例
      - rot:     float (默认 0.0) 顺时针旋转角度（度）
      - tile_mode: "single" | "repeat" (默认 "single")
    """
    bx0, by0, bx1, by1 = bbox
    rx0, ry0, rx1, ry1 = roi
    bw, bh = max(1, bx1 - bx0), max(1, by1 - by0)
    rw, rh = rx1 - rx0, ry1 - ry0

    cx_norm = float(spec.get("cx_norm", spec.get("ox", 0.0)))
    cy_norm = float(spec.get("cy_norm", spec.get("oy", 0.0)))
    scale = max(0.05, min(6.0, float(spec.get("scale", 0.8))))
    rot_deg = float(spec.get("rot", 0.0))
    tile_mode = str(spec.get("tile_mode", "single")).strip().lower()

    # 图案中心在 ROI 内的绝对像素坐标
    cx = (bx0 + bx1) * 0.5 - rx0 + cx_norm * bw
    cy = (by0 + by1) * 0.5 - ry0 + cy_norm * bh

    pw, ph = pat_rgba.size
    target_w = max(4.0, bw * scale)
    target_h = max(4.0, target_w * (ph / max(1.0, float(pw))))

    # 构造 ROI 像素坐标到图案局部坐标 (u, v) 的逆映射
    # 与前端 Canvas: translate(cx, cy) -> rotate(rot_deg) -> scale 严格一致
    rad = math.radians(rot_deg)
    cos_a = math.cos(rad)
    sin_a = math.sin(rad)

    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    dx = xx - cx
    dy = yy - cy

    # 逆旋转（屏幕坐标 Y 向下，顺时针旋转 rot_deg 的逆变换）
    lx = dx * cos_a + dy * sin_a
    ly = -dx * sin_a + dy * cos_a

    # 映射到图案像素坐标 [0, pw) x [0, ph)
    u = (lx / target_w + 0.5) * pw
    v = (ly / target_h + 0.5) * ph

    pat_arr = np.asarray(pat_rgba, dtype=np.float32) / 255.0

    if tile_mode == "repeat":
        u_s = np.mod(u, pw)
        v_s = np.mod(v, ph)
        in_bounds = np.ones((rh, rw), dtype=np.float32)
    else:
        in_bounds = ((u >= 0.0) & (u <= pw - 1.0) & (v >= 0.0) & (v <= ph - 1.0)).astype(np.float32)
        u_s = np.clip(u, 0.0, pw - 1.001)
        v_s = np.clip(v, 0.0, ph - 1.001)

    # 双线性采样（纯 numpy，高速且无锯齿）
    u0 = np.floor(u_s).astype(np.int32)
    v0 = np.floor(v_s).astype(np.int32)
    u1 = np.minimum(u0 + 1, pw - 1)
    v1 = np.minimum(v0 + 1, ph - 1)
    du = (u_s - u0)[..., None]
    dv = (v_s - v0)[..., None]

    c00 = pat_arr[v0, u0]
    c10 = pat_arr[v0, u1]
    c01 = pat_arr[v1, u0]
    c11 = pat_arr[v1, u1]
    sampled = (
        c00 * (1.0 - du) * (1.0 - dv)
        + c10 * du * (1.0 - dv)
        + c01 * (1.0 - du) * dv
        + c11 * du * dv
    )

    pat_rgb = sampled[..., :3]
    if has_alpha:
        pat_a = sampled[..., 3] * in_bounds
    else:
        pat_a = in_bounds

    return pat_rgb.astype(np.float32), pat_a.astype(np.float32)


def _apply_micro_displacement(
    pat_rgb: np.ndarray,
    pat_a: np.ndarray,
    gx: np.ndarray,
    gy: np.ndarray,
    strength: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """根据原鞋高频亮度梯度做 1~2px 微位移，模拟油墨顺着荔枝纹/织纹起伏。"""
    if strength <= 0.05:
        return pat_rgb, pat_a
    rh, rw = pat_a.shape
    yy, xx = np.mgrid[0:rh, 0:rw].astype(np.float32)
    sx = np.clip(xx + gx * strength * 12.0, 0.0, rw - 1.001)
    sy = np.clip(yy + gy * strength * 12.0, 0.0, rh - 1.001)
    x0 = np.floor(sx).astype(np.int32)
    y0 = np.floor(sy).astype(np.int32)
    x1 = np.minimum(x0 + 1, rw - 1)
    y1 = np.minimum(y0 + 1, rh - 1)
    dx = (sx - x0)[..., None]
    dy = (sy - y0)[..., None]

    rgb_out = (
        pat_rgb[y0, x0] * (1.0 - dx) * (1.0 - dy)
        + pat_rgb[y0, x1] * dx * (1.0 - dy)
        + pat_rgb[y1, x0] * (1.0 - dx) * dy
        + pat_rgb[y1, x1] * dx * dy
    )
    a_out = (
        pat_a[y0, x0] * (1.0 - dx[..., 0]) * (1.0 - dy[..., 0])
        + pat_a[y0, x1] * dx[..., 0] * (1.0 - dy[..., 0])
        + pat_a[y1, x0] * (1.0 - dx[..., 0]) * dy[..., 0]
        + pat_a[y1, x1] * dx[..., 0] * dy[..., 0]
    )
    return rgb_out.astype(np.float32), a_out.astype(np.float32)


# ---------------------------------------------------------------------------
# 核心 3：单组图案的材质物理融合
# ---------------------------------------------------------------------------
def _apply_material_physics_to_pattern(
    layers: Dict[str, Any],
    pat_rgb: np.ndarray,
    pat_a: np.ndarray,
    params: Dict[str, Any],
    spec: Dict[str, Any],
) -> np.ndarray:
    """将几何对齐后的图案按材质物理特性融进原鞋 ROI。"""
    roi_rgb = layers["roi_rgb"]
    roi_m = layers["roi_m"]
    shading = layers["shading"]
    l_micro = layers["l_micro"]
    spec_layer = layers["spec_layer"]
    holes = layers["holes"]
    edge_ao = layers["edge_ao"]

    # 1. 材质微位移（荔枝纹/织纹随颗粒起伏）
    pat_rgb, pat_a = _apply_micro_displacement(
        pat_rgb, pat_a, layers["gx"], layers["gy"], float(params.get("micro_disp", 0.0))
    )

    # 2. 绒面/毛皮边缘微柔化（消除生硬数码锐边）
    soften_r = float(params.get("edge_soften", 0.0))
    if soften_r > 0.15:
        for c in range(3):
            pat_rgb[..., c] = _blur_f32(pat_rgb[..., c], soften_r)
        pat_a = _blur_f32(pat_a, soften_r * 0.7)

    # 3. 吃色与饱和度响应（帆布/绒面吸墨，漆皮/人造革鲜艳）
    sat_scale = float(params.get("sat_scale", 1.0))
    ink_absorb = float(params.get("ink_absorb", 0.05))
    pat_luma = _rgb_to_luma(pat_rgb)[..., None]
    pat_styled = pat_luma + (pat_rgb - pat_luma) * sat_scale
    if ink_absorb > 0.0:
        # 纤维吸墨：轻微压缩极端纯白/纯黑，模拟墨水渗入材质
        pat_styled = pat_styled * (1.0 - ink_absorb * 0.45) + 0.12 * ink_absorb

    # 4. 混合模式（默认 normal 覆盖；可选 multiply 适合白底水彩）
    blend_mode = str(spec.get("blend_mode", "normal")).strip().lower()
    if blend_mode == "multiply":
        # 将原图反照率估算为 roi_rgb / shading 后做正片叠底
        orig_albedo = np.clip(roi_rgb / np.maximum(shading[..., None], 0.25), 0.0, 1.0)
        pat_styled = orig_albedo * pat_styled

    # 5. 施加宏观立体光影 + 微观凹凸起伏 + 内缘 AO
    bump_k = float(params.get("bump_strength", 1.0)) * float(params.get("relief", 0.55)) * 2.2
    bump_factor = np.clip(1.0 + l_micro * bump_k, 0.55, 1.45)
    lit_pattern = pat_styled * (shading * bump_factor * edge_ao)[..., None]

    # 6. 暗部略加饱和、亮部略去饱和（与 color_material 物理一致）
    shadow_w = np.clip(1.0 - shading, 0.0, 0.6) * float(params.get("shadow_sat", 0.4)) * 0.35
    high_w = np.clip(shading - 1.0, 0.0, 0.5) * float(params.get("high_sat", 0.3)) * 0.35
    lit_luma = _rgb_to_luma(lit_pattern)[..., None]
    lit_pattern = lit_luma + (lit_pattern - lit_luma) * (1.0 + shadow_w[..., None] - high_w[..., None])

    # 7. 叠加原鞋镜面高光层（永远盖在图案最上方）
    spec_tint = float(params.get("spec_tint", 0.15))
    spec_color = (1.0 - spec_tint) * 1.0 + spec_tint * pat_styled
    lit_pattern = lit_pattern + spec_layer * spec_color

    # 8. 透明 PNG 边缘微油墨厚度感（丝网印/胶印可选）
    emboss_k = float(params.get("ink_emboss", 0.0))
    if emboss_k > 0.01 and float(pat_a.min()) < 0.95:
        agx = np.zeros_like(pat_a)
        agy = np.zeros_like(pat_a)
        agx[:, 1:-1] = pat_a[:, 2:] - pat_a[:, :-2]
        agy[1:-1, :] = pat_a[2:, :] - pat_a[:-2, :]
        edge_hi = np.clip(-(agx + agy) * 0.5, -0.5, 0.5) * emboss_k
        lit_pattern = lit_pattern + edge_hi[..., None]

    # 9. 计算最终有效融合权重：选区掩码 × 图案透明通道 × 透明度 × 扣除网布孔洞
    opacity = float(np.clip(spec.get("opacity", 1.0), 0.0, 1.0))
    eff_alpha = roi_m * pat_a * opacity * (1.0 - holes)
    eff_alpha3 = np.clip(eff_alpha, 0.0, 1.0)[..., None]

    out_roi = roi_rgb * (1.0 - eff_alpha3) + np.clip(lit_pattern, 0.0, 1.0) * eff_alpha3
    return np.clip(out_roi, 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 对外统一入口：/api/pattern_preview 与 /api/generate 共用
# ---------------------------------------------------------------------------
def render_pattern_regions(
    base_img: Image.Image,
    groups: List[Dict[str, Any]],
    max_side: Optional[int] = None,
    use_cache: bool = True,
) -> Image.Image:
    """
    渲染所有图案选区，返回与 base_img 同比例（或按 max_side 缩放）的 RGB 图像。

    参数说明：
      - base_img: 原鞋 PIL.Image
      - groups: 每组字典需包含：
          * "mask": PIL.Image("L") 或 np.ndarray (H, W)（0~255 或 0~1）
          * "pattern": base64 字符串 / 文件路径 / bytes / PIL.Image
          * "pattern_spec": {cx_norm, cy_norm, scale, rot, tile_mode, blend_mode, opacity}
          * "mat_class": "natural_leather" | "synthetic_leather" | "textile" | "fur" | "rubber"
          * "sub_type": "" | "patent" | "suede" | "mesh" | "canvas" ...
          * "occluder_mask" (可选): 鞋带/扣件等遮挡掩码（1=遮挡物，自动扣除）
      - max_side: 预览传 960 实现 50~150ms 极速出图；最终生成传 None 保持原图全分辨率
      - use_cache: 是否启用原鞋物理层 LRU 缓存
    """
    base_rgb = base_img.convert("RGB")
    orig_w, orig_h = base_rgb.size

    scale_ratio = 1.0
    if max_side and max(orig_w, orig_h) > max_side:
        scale_ratio = max_side / float(max(orig_w, orig_h))
        work_w = max(16, int(round(orig_w * scale_ratio)))
        work_h = max(16, int(round(orig_h * scale_ratio)))
        work_img = base_rgb.resize((work_w, work_h), Image.Resampling.BILINEAR)
    else:
        work_w, work_h = orig_w, orig_h
        work_img = base_rgb

    base_arr = np.asarray(work_img, dtype=np.float32) / 255.0
    canvas = base_arr.copy()

    for g in groups:
        pat_src = g.get("pattern") or g.get("pattern_image") or g.get("fabric")
        if not pat_src:
            continue

        raw_mask = g.get("mask")
        if raw_mask is None:
            continue
        if isinstance(raw_mask, Image.Image):
            m_im = raw_mask.convert("L")
            if m_im.size != (work_w, work_h):
                m_im = m_im.resize((work_w, work_h), Image.Resampling.BILINEAR)
            mask_f = np.asarray(m_im, dtype=np.float32) / 255.0
        else:
            m_arr = np.asarray(raw_mask, dtype=np.float32)
            if m_arr.max() > 1.5:
                m_arr = m_arr / 255.0
            if m_arr.shape[:2] != (work_h, work_w):
                m_im = Image.fromarray(np.clip(m_arr * 255.0, 0, 255).astype(np.uint8), "L")
                m_im = m_im.resize((work_w, work_h), Image.Resampling.BILINEAR)
                mask_f = np.asarray(m_im, dtype=np.float32) / 255.0
            else:
                mask_f = m_arr

        # 扣除鞋带/扣件遮挡（复用 structure_expand.py 产出的 occluder_mask）
        occ = g.get("occluder_mask")
        if occ is not None:
            if isinstance(occ, Image.Image):
                o_im = occ.convert("L").resize((work_w, work_h), Image.Resampling.BILINEAR)
                occ_f = np.asarray(o_im, dtype=np.float32) / 255.0
            else:
                o_arr = np.asarray(occ, dtype=np.float32)
                if o_arr.max() > 1.5:
                    o_arr = o_arr / 255.0
                if o_arr.shape[:2] != (work_h, work_w):
                    o_im = Image.fromarray(np.clip(o_arr * 255.0, 0, 255).astype(np.uint8), "L")
                    o_im = o_im.resize((work_w, work_h), Image.Resampling.BILINEAR)
                    occ_f = np.asarray(o_im, dtype=np.float32) / 255.0
                else:
                    occ_f = o_arr
            mask_f = np.clip(mask_f * (1.0 - occ_f), 0.0, 1.0)

        spec = g.get("pattern_spec") or {}
        # 兼容前端把变换参数平铺在 group 顶层的情况
        if not spec:
            spec = {
                "cx_norm": g.get("cx_norm", g.get("ox", 0.0)),
                "cy_norm": g.get("cy_norm", g.get("oy", 0.0)),
                "scale": g.get("scale", 0.8),
                "rot": g.get("rot", 0.0),
                "tile_mode": g.get("tile_mode", "single"),
                "blend_mode": g.get("blend_mode", "normal"),
                "opacity": g.get("opacity", 1.0),
            }

        params = resolve_material_params(
            mat_class=g.get("mat_class", ""),
            sub_type=g.get("sub_type", g.get("mat_type", "")),
        )

        # 1. 提取或命中原鞋选区物理层缓存
        layers = _get_cached_layers(base_arr, mask_f, params, use_cache=use_cache)
        if layers.get("empty"):
            continue

        # 2. 按原图 RGBA 读取（不做自动去底）并做归一化坐标映射
        pat_rgba, has_alpha = _decode_pattern_rgba(pat_src)
        pat_rgb, pat_a = _warp_pattern_to_roi(
            pat_rgba, has_alpha, layers["bbox"], layers["roi"], spec
        )

        # 3. 施加材质物理表现并写回画布
        out_roi = _apply_material_physics_to_pattern(layers, pat_rgb, pat_a, params, spec)
        rx0, ry0, rx1, ry1 = layers["roi"]
        canvas[ry0:ry1, rx0:rx1] = out_roi

    out_u8 = np.clip(canvas * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out_u8, mode="RGB")


# ---------------------------------------------------------------------------
# 核心 4：AI 成片后处理保险丝（防涂平、锁硬结构、锁选区外）
# ---------------------------------------------------------------------------
def pattern_post_recompose(
    orig_img: Image.Image,
    anchor_img: Image.Image,
    ai_img: Image.Image,
    union_mask: Image.Image,
    mat_class: str = DEFAULT_CLASS,
    sub_type: str = "",
    detail_reinject: float = 0.55,
) -> Image.Image:
    """
    AI 精修完成后调用：
    1. 检测 AI 是否把原鞋高频纹理（荔枝纹/帆布纹）画平，按材质权重回注高频细节。
    2. 严格锁定选区外像素为原鞋图，杜绝选区外串色/模糊。
    """
    w, h = orig_img.size
    orig = np.asarray(orig_img.convert("RGB"), dtype=np.float32) / 255.0
    ai = np.asarray(ai_img.convert("RGB").resize((w, h), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    m = np.asarray(union_mask.convert("L").resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0

    params = resolve_material_params(mat_class, sub_type)

    # 提取原图高频凹凸与 AI 图高频凹凸，计算是否发生“涂平”
    orig_l = _rgb_to_luma(orig)
    ai_l = _rgb_to_luma(ai)
    r_micro = max(1.5, min(3.5, min(w, h) * 0.002))
    orig_hi = orig_l - _blur_f32(orig_l, r_micro)
    ai_hi = ai_l - _blur_f32(ai_l, r_micro)

    valid = m > 0.3
    if np.any(valid):
        e_orig = float(np.mean(np.abs(orig_hi[valid]))) + 1e-6
        e_ai = float(np.mean(np.abs(ai_hi[valid])))
        ratio = e_ai / e_orig
        flat_floor = float(params.get("flat_grad", 0.50))
        # AI 画得越平，回注权重越高
        boost = detail_reinject * (1.35 if ratio < flat_floor else 0.65)
        reinject = np.clip((orig_hi - ai_hi * 0.5) * boost * float(params.get("relief", 0.6)), -0.18, 0.18)
        ai = np.clip(ai + reinject[..., None], 0.0, 1.0)

    # 选区边缘 2px 羽化回贴，选区外 100% 硬冻结为原图
    m_soft = np.clip(_blur_f32(m, 1.2), 0.0, 1.0)[..., None]
    out = orig * (1.0 - m_soft) + ai * m_soft
    return Image.fromarray(np.clip(out * 255.0, 0, 255).astype(np.uint8), mode="RGB")


# ---------------------------------------------------------------------------
# 自测与性能基准（验证 2K 原图下预览延迟与全分辨率一致性）
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    W, H = 1600, 1600
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    # 模拟带 3D 明暗弧度 + 细颗粒纹理 + 高光的鞋面
    shading = 0.55 + 0.30 * np.cos((xx - W * 0.45) / (W * 0.35)) * np.cos((yy - H * 0.5) / (H * 0.35))
    grain = 0.04 * np.sin(xx * 0.8) * np.sin(yy * 0.8)
    spec = 0.28 * np.exp(-((xx - W * 0.42) ** 2 + (yy - H * 0.38) ** 2) / (2.0 * 90.0 ** 2))
    shoe_arr = np.clip((shading + grain + spec)[..., None] * np.array([0.85, 0.82, 0.78]), 0, 1)
    shoe_img = Image.fromarray((shoe_arr * 255).astype(np.uint8), "RGB")

    # 模拟选区 mask
    mask_arr = (((xx - W * 0.5) / 420.0) ** 2 + ((yy - H * 0.5) / 260.0) ** 2 < 1.0).astype(np.uint8) * 255
    mask_img = Image.fromarray(mask_arr, "L")

    # 模拟透明底 PNG 图案（红蓝渐变星形块）
    pw, ph = 400, 400
    py, px = np.mgrid[0:ph, 0:pw].astype(np.float32)
    pat = np.zeros((ph, pw, 4), dtype=np.uint8)
    circle = ((px - 200) ** 2 + (py - 200) ** 2) < 160 ** 2
    pat[..., 0] = np.where(circle, 220, 0)
    pat[..., 1] = np.where(circle, (px / pw * 180).astype(np.uint8), 0)
    pat[..., 2] = np.where(circle, (py / ph * 220).astype(np.uint8), 0)
    pat[..., 3] = np.where(circle, 255, 0)
    pat_img = Image.fromarray(pat, "RGBA")

    groups = [{
        "mask": mask_img,
        "pattern": pat_img,
        "mat_class": "natural_leather",
        "sub_type": "",
        "pattern_spec": {"cx_norm": 0.05, "cy_norm": -0.02, "scale": 0.45, "rot": 18.0, "tile_mode": "single"},
    }]

    t0 = time.perf_counter()
    prev1 = render_pattern_regions(shoe_img, groups, max_side=960, use_cache=True)
    t1 = time.perf_counter()
    # 模拟用户拖动旋转后再次点击预览（命中物理层缓存）
    groups[0]["pattern_spec"]["rot"] = 35.0
    prev2 = render_pattern_regions(shoe_img, groups, max_side=960, use_cache=True)
    t2 = time.perf_counter()
    full_anchor = render_pattern_regions(shoe_img, groups, max_side=None, use_cache=False)
    t3 = time.perf_counter()

    print(
        f"[OK] preview(cold): {(t1-t0)*1000:.1f}ms ({prev1.size}) | "
        f"preview(cached): {(t2-t1)*1000:.1f}ms | "
        f"full_anchor(1600x1600): {(t3-t2)*1000:.1f}ms ({full_anchor.size})"
    )