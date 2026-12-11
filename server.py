#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
面料材质填充 · 本地服务
    python server.py [--port 8770] [--upstream http://192.168.2.21:18087]

作用：
  1) 托管 web/ 下的前端页面
  2) POST /api/seg  把 {"base64_string": ...} 转发到内网分割接口

为什么需要这层代理：内网接口没有 CORS 头（OPTIONS 直接 405），
浏览器带 application/json 的 POST 会先发 preflight，一定被拒。
代理跑在 127.0.0.1 上，前端同源请求，跨域问题消失。
"""
import argparse
import base64
import math
import hashlib
import io
import json
import os
import queue
import re
import socket
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter

import gen_api
import render_local
import fabric_material
import structure_expand   # 结构补全：贴边小补，解决分割欠选斜面问题
import mask_ops           # 选区运算：保护带挖洞 / 边缘引导硬回贴
import intent_fabric      # 2026-12-07 intent_v3：高亮选区图 + 4 段式动态 prompt（零耦合）
import fabric_gen_policy  # 2026-12-07 分类 → 生成策略（2图/4图·模板·后处理·飞毛·preset）

# ===== 图案替换：确定性图案渲染引擎 =====
# pattern_render 把图案当「反照率」乘回原图的 shading / edge_ao —— 缝线暗沟、
# 叠压边的接触阴影、皮革粒纹因此天然保留（实测构造带细节相关 0.58、幅度 1.21），
# 而不是贴一张平面贴纸。pattern_bridge 负责前端 group 语义 → 引擎语义的换算：
# 前端 ox/oy 是绝对像素、旋转绕图案左上角；引擎是 bbox 比例、旋转绕中心。
# 不换算直接互喂会静默错位（实测 rot=0 偏 185px，rot=18° 偏 108px）。
# 引擎缺失时整条链路退回「前端预览图当锚点」的老路，服务不受影响。
try:
    import pattern_render
    import pattern_bridge
    _PATTERN_ENGINE = True
    # 单条物理层缓存约 36MB（2048² 实测），默认 24 条最坏 0.9GB；线上只服务
    # 「当前一张底图 + 一两个材质类」，6 条足够（约 215MB）。
    pattern_render.set_layer_cache_max(6)
except Exception as _pat_err:                                  # noqa: BLE001
    pattern_render = None
    pattern_bridge = None
    _PATTERN_ENGINE = False
    sys.stderr.write(
        f"  [图案引擎] 不可用，图案锚点将退回前端预览："
        f"{type(_pat_err).__name__}: {_pat_err}\n")

# ===== 色系替换：材质色感预设 + 物理换色引擎 =====
# color_material 定义「同一色号在五类材质上的表现」（提示词/约束/渲染预设同源），
# color_render 用 albedo×光照+镜面 的物理模型做换色（详见两模块头部注释）。
try:
    import color_material
    import color_render
    _COLOR_ENGINE = True
except Exception:                                              # noqa: BLE001
    color_material = None
    color_render = None
    _COLOR_ENGINE = False

# ===== 色系替换 C1：TARGET 锚点亮度过度校正 =====
# 模型按原图光照重渲染，成片会朝中间调回归 16%（拟合见 color_target.py 头部）。
# 锚点故意朝反方向超调，让模型回归后落在目标色上。
try:
    import color_target
    _C1_OK = True
except Exception:                                              # noqa: BLE001
    color_target = None
    _C1_OK = False

# 默认强度：0 = 关闭。
#
# 2026-12-03 首轮 A/B（7 条样本，reports/ab_c1.csv）结论：锚点超调不成立。
#   c19 白中底改黑：residual 0.046 → 0.419，improve 0.953 → 0.580（大幅变差）
#   c17 / c13：变差；c01 / c04：几乎零变化；c03 / c05：微好
# 两个原因：
#   ① 下游 _color_render_pass 会用色卡重新混合明度（明度权重 0.18~0.46），
#      锚点上的改动被吃掉 —— c01/c04 变化 < 0.3 个 ΔE 就是证据；
#   ② 锚点偏离原图越远，模型越不信任它，转而按 Figure 1 重画
#      （c19 把锚点压到 L*16.6，成片反而到 +11.7）。
# 真正的修法在成片后的明度配平，不在锚点。保留本开关供复现实验。
try:
    C1_DEFAULT = float(os.environ.get("COLOR_C1_STRENGTH", "0.0"))
except Exception:                                              # noqa: BLE001
    C1_DEFAULT = 0.0

# 色系成片校准里「明度配平权重」的旧公式开关。
# 1 = 退回 (|dL|-10)/22（死区 10、上限 0.85）；0 = 用新式 (|dL|-3)/6（上限 1.0）。
# 依据：reports/sweep_correct.csv — 旧式在典型偏差 |dL|=10 处给 0，等于放弃了修正。
_WL_LEGACY = os.environ.get("COLOR_WL_LEGACY", "0").strip() in ("1", "true", "True")

# ===== W1：G1~G5 纯函数模块 + 回退开关 =====
# 全部默认按任务卡 v2.1 的表开启；任一开关置 False 即回到接线前行为，便于 A/B 定位。
try:
    import mask_ops
    import batch_planner
    import target_preview
    import crop_regen
    import quality_metrics
    _W1_MODULES_OK = True
except Exception as e:                                         # noqa: BLE001
    mask_ops = batch_planner = target_preview = crop_regen = quality_metrics = None
    _W1_MODULES_OK = False
    sys.stderr.write(f"  [W1] 纯函数模块不可用，色系链路走原路径: {e}\n")


def _w1(req: dict, key: str, default: bool = True) -> bool:
    """W1 开关读取：显式 False 关闭，缺省按默认（任务卡默认开）。"""
    if not _W1_MODULES_OK:
        return False
    v = req.get(key, default)
    return v is not False


def _intent_enabled(req: dict) -> bool:
    """新写法（意图模板）默认开；显式回退：intent_prompt=false 或
    prompt_style∈{engineer, engineering, legacy, old, compact}。
    2026-12-07 报告三面料 A/B 验证后转默认，旧写法保留为对照开关。"""
    if req.get("intent_prompt") is True:
        return True
    if req.get("intent_prompt") is False:
        return False
    style = str(req.get("prompt_style") or "").lower()
    if style == "intent":
        return True
    if style in ("engineer", "engineering", "legacy", "old", "compact"):
        return False
    return True


def _fabric_intent_on(req: dict) -> bool:
    """面料新写法开关专用门控：只在【面料页】（非色系、非图案）才认
    req['intent_prompt']。图案页/色系页即使误带该字段也一律返回 False，
    确保面料板块的开关不会外溢影响其它板块的后处理。面料页 req 不带
    pattern_mode/color_mode，返回值与原 `req.get('intent_prompt') is True`
    逐字节一致，面料行为零变化。"""
    if req.get("pattern_mode") or req.get("color_mode"):
        return False
    return req.get("intent_prompt") is True


# 图案替换板块改造开关（2026-12-07 报告）：与 W1 色系开关彻底解耦，
# 任一开关置 False 即回到改造前的线上逻辑，不需要回滚代码。
_PATTERN_SWITCH_DEFAULTS = {
    "pattern_single_mode": True,     # 按 alpha 自动判 single / repeat
    "pattern_intent": True,          # 图案替换「新写法」（意图驱动 + 五条硬约束），默认开；false 回退工程写法
    "pattern_motif_lock": True,      # motif mask 精确合成（步骤 1-9）
    "pattern_skip_texfid": True,     # 图案跳过织纹保真（步骤 1-8）
    "pattern_skip_material_physics": True,  # 图案是印花层：跳过面料类重打光
    "pattern_skip_pbr": True,        # 图案不铺面料 PBR 纹理（会盖住印花）
    "pattern_coverage_fill_src": True,      # 漏画补齐改用图案引擎渲染源
    "pattern_edge_contact": False,   # 印花是油墨层，不加 3D 压边接触阴影（防割裂感）
    "pattern_linear": False,         # 二期：线性空间着色
    "pattern_material_ref": False,   # 图案页不送「材质特写」：用户口径只送原图/布局/小样/蒙版
    "pattern_erase_old": False,      # 二期：旧印花算法压平
    "pattern_erase_ai_pass0": False, # 二期：AI 素面净化 Pass 0
    "pattern_cyl_wrap": False,       # 二期：asin 圆柱包裹
    "pattern_occluder": False,       # 三期：遮挡物回贴
    "pattern_part_guard": True,      # 三期：非覆盖部件禁入（成本低、默认开）
}


def _pat_sw(req: dict, key: str) -> bool:
    """图案开关：显式 False 关闭；缺省按 _PATTERN_SWITCH_DEFAULTS。"""
    return bool(req.get(key, _PATTERN_SWITCH_DEFAULTS.get(key, False)))


try:
    import partmodel      # 部件模型：一个选区跨多个结构件时按件拆分、各自贴合
except Exception:                                              # noqa: BLE001
    partmodel = None

# ===== 新管线：物理材质结构 =====
try:
    import solidify
    import pbr_render
    import recompose
    _NEW_PBR_OK = True
except Exception:
    _NEW_PBR_OK = False

# ===== 本地 PBR 贴面（材质包 + 确定性合成，不调 AI）=====
try:
    import pbr_texture
    _PBR_TEXTURE_OK = True
except Exception:
    _PBR_TEXTURE_OK = False

COMFY = "http://127.0.0.1:8188"
GEN_CFG_PATH = None      # --gen-config 传入
GEN_MODEL = "nano-banana-pro"      # 基础模型名（不带分辨率后缀）
GEN_QUALITY = "2k"               # 默认输出档位：1k / 2k / 4k

# 本地 PBR 贴面开关：所有有材质包的面料类型都能走，环境变量或请求参数都能关
PBR_LOCAL_ON = os.environ.get("FABRIC_PBR_LOCAL", "1") != "0"
# 适合走材质包合成的面料类型（材质库里每类都有对应 pack，见 pack.json 的 category）
PBR_LOCAL_KINDS = ("mesh", "knit", "leather", "suede", "fur", "patent")
# 判定出的材质类型 → 材质库里的分类标签（用户自己拖图进来、没带分类时用它挑包）
# knit 不映射：库里没有针织分类，留空即用默认针织包
TYPE_TO_CATEGORY = {"mesh": "网布", "leather": "皮革", "suede": "麂皮",
                    "fur": "皮草", "patent": "皮革"}
PBR_LOCAL_OUT = int(os.environ.get("FABRIC_PBR_OUT", "2048"))   # 输出长边（2K）
# 最近几张底图缓存在内存里：/api/render 只需传 image_id，不用每次重传整张图
IMG_CACHE: "OrderedDict[str, Image.Image]" = OrderedDict()
IMG_CACHE_MAX = 4


def module_tag(req) -> str:
    """板块标记：面料填充 fabric / 色系替换 color / 图案替换 pattern。

    三个板块在前端完全隔离，后端也不能共用同一份底图缓存 —— 相同的鞋图在
    不同页面各自上传时，image_id 必须不同，否则缓存被另一个板块顶掉/串用。
    """
    try:
        m = str((req or {}).get("module") or "").strip().lower()
    except Exception:
        m = ""
    return m if m in ("fabric", "color", "pattern") else "fabric"


# ===== 色系替换预览：LAB 保纹理换色 =====
# 面料平铺管线（render_replace）会先抹平原纹理再贴新色，纯色卡看起来就是
# 「贴纸」。预览要的是「只换色、不换结构」：a/b（色相饱和度）取自色卡，
# L（明度）沿用原图起伏 → 网眼、压纹、缝线、褶皱全部保留。
_C_M_RGB2XYZ = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float32)
_C_WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)


def _c_rgb2lab(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb, 0, 255).astype(np.float32) / 255.0
    x = np.where(x > 0.04045, ((x + 0.055) / 1.055) ** 2.4, x / 12.92)
    xyz = x @ _C_M_RGB2XYZ.T / _C_WHITE
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.stack([
        116.0 * f[..., 1] - 16.0,
        500.0 * (f[..., 0] - f[..., 1]),
        200.0 * (f[..., 1] - f[..., 2]),
    ], axis=-1).astype(np.float32)


def _c_lab2rgb(lab: np.ndarray) -> np.ndarray:
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0

    def inv(f):
        return np.where(f ** 3 > 0.008856, f ** 3, (f - 16.0 / 116.0) / 7.787)

    xyz = np.stack([inv(fx), inv(fy), inv(fz)], -1) * _C_WHITE
    rgb = xyz @ np.linalg.inv(_C_M_RGB2XYZ).T
    rgb = np.where(rgb > 0.0031308,
                   1.055 * np.power(np.clip(rgb, 0, None), 1 / 2.4) - 0.055,
                   rgb * 12.92)
    return np.clip(rgb * 255.0, 0, 255).astype(np.float32)


def _c_decode_image(b64: str):
    if not b64:
        return None
    if b64.startswith("data:"):
        b64 = b64.split(",", 1)[-1]
    try:
        return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
    except Exception:
        return None


def _fill_mask_holes(mask: np.ndarray) -> np.ndarray:
    """把选区 mask 的内部孔洞填实。

    选区是「用户选中的部件」，必须整片参与换色：分割常把 logo、网眼、内衬
    从同一块鞋面上挖掉，留下零星孔洞 —— 不补实就会在效果图里留下一块块原色。
    做法：在 bbox 内给 mask 加一圈空白边框，从角落洪水填充「外部」，剩下的
    空白即为内部孔洞 → 填成 True。纯 PIL，无 scipy 依赖。
    """
    if mask is None or not mask.any():
        return mask
    from PIL import ImageDraw
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    sub = mask[y0:y1, x0:x1]
    im = Image.fromarray(np.where(sub, 255, 0).astype(np.uint8), "L")
    pad = Image.new("L", (im.width + 2, im.height + 2), 0)
    pad.paste(im, (1, 1))
    try:
        ImageDraw.floodfill(pad, (0, 0), 128, thresh=0)
    except Exception:
        return mask
    a = np.asarray(pad)[1:-1, 1:-1]
    out = mask.copy()
    out[y0:y1, x0:x1] = np.where(a == 0, True, sub)
    return out


def _dilate_square(mask: np.ndarray, r: int) -> np.ndarray:
    """方形膨胀（纯 numpy 平移实现，比 PIL 秩滤波快一个量级）。"""
    if r <= 0 or mask is None:
        return mask
    out = mask.copy()
    for d in range(1, int(r) + 1):
        out[d:, :] |= mask[:-d, :]
        out[:-d, :] |= mask[d:, :]
        out[:, d:] |= mask[:, :-d]
        out[:, :-d] |= mask[:, d:]
    return out


def _solid_mask(mask: np.ndarray, max_side: int = 720,
                user_edited: bool = False) -> np.ndarray:
    """选区实心化 —— 只认外轮廓，轮廓内部一律填满。

    分割会把同一块鞋面拆得很碎：logo、网眼、内衬被挖成孔洞，甚至变成互相独立的
    小块。只按原 mask 上色，效果图就只染到残留的环/条，看着正是「只填了一半」。
    这里把每个连通块的外轮廓抽出来实心重绘，再用原 mask 兜底：
    选区内 100% 上色，同时轮廓上的凹口（鞋口开口、包头缺口）不会被抹平。

    ⚠️ user_edited=True 时**一根边都不补**，直接返回原 mask。
    因为「孔洞」有两种来源，长得一模一样但意图相反：
      · 分割把 logo/网眼/内衬挖成了孔 → 应该补（上面的理由）；
      · 用户手改选区，把鞋面/鞋带那块特意抠掉了 → 补回去就是「我删了它还在」。
    判据不能靠面积猜（一大块网眼窗和一块被抠掉的鞋面，面积分不开），只能用
    前端那个「这块选区被用户手改过」的标记（= 完成时不再补洞的同一个标记）。
    """
    if mask is None or not mask.any():
        return mask
    if user_edited:
        return mask
    H, W = mask.shape
    try:
        import structure_expand as _se
        small, f = mask, 1.0
        long_side = max(H, W)
        if long_side > max_side:
            f = max_side / float(long_side)
            sw, sh = max(1, int(round(W * f))), max(1, int(round(H * f)))
            small = np.asarray(
                Image.fromarray((mask * 255).astype(np.uint8)).resize((sw, sh), Image.BILINEAR)
            ) > 127
        polys = _se._mask_to_polys(small, 1.0 / f, min_area=8)
        if polys:
            solid = render_local._rasterize(polys, W, H)
            if solid is not None and solid.any():
                return solid | mask
    except Exception as e:
        sys.stderr.write(f"  [实心化] 退回原 mask: {type(e).__name__}: {e}\n")
    return _fill_mask_holes(mask)


def _edge_alpha(mask_crop: np.ndarray, r: int) -> np.ndarray:
    """柔和边缘 alpha：先外扩 r/2 再高斯，得到约 2r 宽的过渡带。

    以前只羽化 1px，等于硬切边 —— 换色区域像贴纸贴上去，边界处一条生硬的直线。
    真实染色在部件边缘是逐渐淡出的（绒毛、缝线阴影、受光变化），用宽斜坡模拟。
    """
    from PIL import ImageFilter
    if r <= 0:
        return mask_crop.astype(np.float32)
    d = _dilate_square(mask_crop, max(1, r // 2))
    sigma = max(0.8, r * 0.5)
    im = Image.fromarray((d * 255).astype(np.uint8), "L").filter(ImageFilter.GaussianBlur(sigma))
    return np.clip(np.asarray(im).astype(np.float32) / 255.0, 0.0, 1.0)


def _colorize_regions_lab(base: Image.Image, groups: list,
                          texture: float = 0.9, cap: float = 26.0,
                          material_aware: bool = True) -> Image.Image:
    """【旧算法 · 保留作对照/兜底】各选区按色卡换色，保留原图明度纹理。

    已知缺陷（2026-12-01 定位）：在 Lab 里做**加法**明度偏移，
    `L_new = L_色卡 + (L_原 - 均值)`。白鞋这类高调底图的纹理起伏只有两三个
    灰阶，加法搬过去对比不变 —— 色相对了，但整块面一刀平，就是用户说的
    「像把颜色糊了上去」。新算法见 color_render.recolor（乘法 + 镜面分离）。

    三条铁律（用户口径：强制绑定选区 / 选几个出几个 / 选区必须填满）：
      1. 只染 mask 内像素，选区外一个像素都不动；
      2. 每个选区先实心化（外轮廓填满），不留孔洞和碎块；
      3. 边缘用 2r 宽斜坡淡出，不出现硬切边。

    texture: 纹理起伏保留比例；cap: 明度偏移上限，防止过曝荧光。
    material_aware: 材质感知调制（高光冲淡染料 / 暗部积色 / 沟槽更深）。
    """
    W, H = base.size
    src = np.asarray(base.convert("RGB")).astype(np.float32)
    gray_full = np.asarray(base.convert("L")).astype(np.float32)
    labs = _c_rgb2lab(src)
    out = labs.copy()
    # 过渡带宽度：按图幅自适应，2048 图约 8px，缩略图也不小于 2px
    feather = int(max(2, min(10, round(min(W, H) * 0.004))))

    # 同色合并：几块选区选了同一张纯色卡时先并成一块，中间不留接缝。
    # 只有单色（纯色）才能并 —— 渐变的色卡是按各自 bbox 铺的，并了就错位。
    entries, by_key = [], {}
    for g in groups:
        fab_b64 = g.get("fabric") or ""
        if not fab_b64:
            continue
        mask = g.get("mask")
        if mask is None or not np.any(mask):
            polys = g.get("polys") or []
            if not polys:
                continue
            try:
                mask = render_local._rasterize(polys, W, H)
            except Exception:
                continue
        if not np.any(mask):
            continue
        mask = _solid_mask(mask, user_edited=bool(g.get("user_edited")))
        spec = g.get("color_spec") or {}
        stops = spec.get("stops") or []
        key = None
        if len(stops) == 1:
            key = (spec.get("label") or "", str(stops[0].get("px") or ""),
                   round(float(g.get("bright") or 1), 3))
        if key is not None and key in by_key:
            by_key[key][0] = by_key[key][0] | mask
            continue
        item = [mask, fab_b64]
        if key is not None:
            by_key[key] = item
        entries.append(item)

    # 绘制顺序：大块先、小块后。分割出来的选区会互相重叠，小部件（网布/鞋带/
    # 内衬/logo）本该压在大件（鞋面/中底）上面；按面积倒序画，边界才落在
    # 真实的部件轮廓上，而不是被后面的大块盖掉半边。
    entries.sort(key=lambda e: -int(e[0].sum()))

    for mask, fab_b64 in entries:
        fab = _c_decode_image(fab_b64)
        if fab is None:
            continue
        ys, xs = np.where(mask)
        if not len(xs):
            continue
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        bw, bh = x1 - x0, y1 - y0
        if fab.size != (bw, bh):
            fab = fab.resize((bw, bh), Image.LANCZOS)
        lf = _c_rgb2lab(np.asarray(fab).astype(np.float32))
        # 取景框按过渡带外扩：否则羽化出去的半透明边会被 bbox 一刀切回硬线
        px = feather + 3
        cx0, cy0 = max(0, x0 - px), max(0, y0 - px)
        cx1, cy1 = min(W, x1 + px), min(H, y1 + px)
        sub = mask[cy0:cy1, cx0:cx1]
        lt = labs[cy0:cy1, cx0:cx1, :]
        Ls = lt[..., 0]
        mu_s = float(labs[y0:y1, x0:x1, 0][mask[y0:y1, x0:x1]].mean())
        # 色卡按 bbox 铺满，bbox 外用边缘延展补到取景框，避免出现色卡自身的边框
        lf_p = np.pad(lf, ((y0 - cy0, cy1 - y1), (x0 - cx0, cx1 - x1), (0, 0)), mode="edge")
        d = np.clip((Ls - mu_s) * float(texture), -float(cap), float(cap))
        Lnew = np.clip(lf_p[..., 0] + d, 6, 98)
        a_t = lf_p[..., 1]
        b_t = lf_p[..., 2]
        if material_aware:
            # 局部明度偏差：受光面染料被冲淡（去饱和），背光/褶皱处染料积深（加饱和）
            dev = np.clip((Ls - mu_s) / 28.0, -1.0, 1.0)
            sat = np.clip(1.0 - 0.16 * dev, 0.78, 1.20)
            # 纹理/结构梯度：经线、网眼孔、压纹沟槽、缝线处颜色略深，模拟染料积存
            gry = gray_full[cy0:cy1, cx0:cx1]      # 注意：不能叫 g，会覆盖外层 for 的组对象
            gx = np.abs(np.diff(gry, axis=1, append=gry[:, -1:]))
            gy = np.abs(np.diff(gry, axis=0, append=gry[-1:, :]))
            gmag = np.clip((gx + gy) / 46.0, 0.0, 1.0)
            sat = sat * (1.0 - 0.14 * gmag)
            # Lab 的 a/b 是绝对色度（0 = 中性），不是 128 为中心的 8bit 编码。
            # 以前写成 128+(a-128)*sat，等于把中性色（a≈0）强行推到 a≈12/b≈22，
            # 所有米白、灰、黑的色卡都会被染成橙棕色 —— 色卡颜色对不上的元凶。
            a_t = a_t * sat
            b_t = b_t * sat
            Lnew = np.clip(Lnew - 3.2 * gmag, 6, 98)
        tgt = np.stack([Lnew, a_t, b_t], axis=-1)
        alpha = _edge_alpha(sub, feather)[..., None]
        # 叠到当前结果上（不是原图）：相邻两块选区的过渡带里，后画的颜色要压在
        # 前一块的颜色上，否则过渡带会露出原图的旧色，边界又变成一条亮线。
        cur = out[cy0:cy1, cx0:cx1, :]
        out[cy0:cy1, cx0:cx1, :] = cur * (1 - alpha) + tgt * alpha
    return Image.fromarray(np.uint8(np.clip(_c_lab2rgb(out), 0, 255)))


def _color_class_of_group(g: dict, base: Image.Image | None = None):
    """这一组「原鞋表面」属于哪类材质 → (class, sub_type, source, preset)。

    色系替换拿到的不是面料小样，而是鞋上原本那块：没有面料库标签，只有部件名
    （中底/皮革/网布…）。部件名是最强信号，退化时才用原图该块的物理量兜底。
    """
    if not _COLOR_ENGINE:
        return None, "", "", {}
    name = " ".join(str(g.get(k) or "") for k in ("mat_name", "mat_category", "name"))
    # 前端/接口可显式指定五大类（mat_class），优先级高于自动判定：
    # 自动判定只靠部件名 + 原图像素，遇到「鞋面是织物但名字叫鞋面」这种情况会退化。
    force = str(g.get("mat_class") or "").strip().lower()
    patch = None
    if base is not None:
        m = g.get("mask")
        try:
            if m is not None and hasattr(m, "any") and m.any():
                ys, xs = np.where(m)
                arr = np.asarray(base.convert("RGB"))
                x0, x1 = int(xs.min()), int(xs.max()) + 1
                y0, y1 = int(ys.min()), int(ys.max()) + 1
                # 用 bbox 矩形裁片（不是散点）：物理量要的是空间纹理，散点没有梯度
                patch = arr[y0:y1, x0:x1]
        except Exception:                                      # noqa: BLE001
            patch = None
    cls, sub, src = color_material.classify_patch(patch, name)
    # 2026-12-02：材质色感不再由按钮/部件名说了算。这里只给本地预览与
    # 物理锚点一个「保守初值」；真正送给生图模型的是按用户选区裁出的原材质
    # 参考图（见 _color_material_reference），由模型自己判读。旧的 mat_class
    # 参数一律忽略，避免历史工作区里残留的强制值继续生效。
    if force:
        sys.stderr.write(
            "  [材质色感] 已忽略请求里的 mat_class（材质改由选区交 AI 自动识别）\n")
    scale = 1.0 if base is None else max(1.0, min(base.size) / 2048.0)
    return cls, sub, src, color_material.preset_for(sub or None, cls, scale)


def colorize_regions(base: Image.Image, groups: list,
                     texture: float = 0.9, cap: float = 26.0,
                     material_aware: bool = True, engine: str = "physics",
                     ) -> Image.Image:
    """色系替换渲染入口：默认走物理换色，engine="legacy" 回旧 LAB 加法换色。

    物理换色的核心（见 color_render）：颜色取自色卡（保证颜色对），明暗/高光/
    纹理取自原图（保证光影和立体感），并按该块原材质的色感预设分别处理
    —— 同一支色号在皮革/织物/毛皮/橡胶上本来就不是同一种颜色。
    """
    if engine == "legacy" or not _COLOR_ENGINE:
        return _colorize_regions_lab(base, groups, texture, cap, material_aware)

    W, H = base.size
    items = []
    for g in groups:
        fab_b64 = g.get("fabric") or ""
        if not fab_b64:
            continue
        mask = g.get("mask")
        if mask is None or not hasattr(mask, "any") or not mask.any():
            polys = g.get("polys") or []
            if not polys:
                continue
            try:
                mask = render_local._rasterize(polys, W, H)
            except Exception:                                  # noqa: BLE001
                continue
        if mask is None or not np.any(mask):
            continue
        mask = _solid_mask(mask, user_edited=bool(g.get("user_edited")))
        card = _c_decode_image(fab_b64)
        if card is None:
            continue
        cls, sub, src, preset = _color_class_of_group(g, base)
        items.append({
            "mask": mask, "card": card, "preset": preset,
            "seed": _stable_seed(g.get("name") or "", 3),
            "name": g.get("name") or "",
            "mat": f"{cls}/{sub}" if sub else str(cls),
            "mat_src": src,
        })
    if not items:
        return base.copy()
    # 大块先、小块后：小部件（网布/鞋带/logo）压在大件上面，边界才落在真实部件轮廓
    items.sort(key=lambda it: -int(it["mask"].sum()))
    out, meta = color_render.recolor(base, items, tex=texture)
    try:
        sys.stderr.write(
            "  [物理换色] "
            + "、".join(f"{it['name']}·{it['preset'].get('class_cn')}"
                        f"({it['mat']}/{it['mat_src']})" for it in items) + "\n")
    except Exception:                                          # noqa: BLE001
        pass
    return out


# 鞋类版提示词：沿用原工作流「图1=材质 / 图2=带红区的实物」的约束体系，
# 把服装（garment/print placement）的措辞换成鞋（shoe/material replacement）。
SHOE_PROMPT = """[OUTPUT GOAL]
Deliverable: a RETOUCHED E-COMMERCE PRODUCT PHOTO of a premium shoe — one clean studio light, crisp
focus, rich material detail, believable thickness, clean colour grade, no smudge, no retouch seams.
Figure 1 = ORIGINAL PHOTO (a guide for geometry). Figure 2 = MATERIAL SPEC (the same shoe with the new fabric
composited in; it supplies the fabric and the area). Aim for a manufactured shoe rather than a patch-up look.

[ONE SHOE, ONE MAKER]
One shoe, one workshop, one light: keep the light direction, highlights, AO and shadow depth consistent;
keep the grain scale and finish consistent. A region boundary is best read as a construction seam rather
than an inlaid patch. Try to avoid tonal/gloss steps, colour shifts and join lines. Use Figure 2 as the
reference for material — colour, grain and motif spacing.

[SHAPE — KEEP THE SHOE'S CONSTRUCTION]
Keep the shoe's complete construction as the guide; the change is meant for the surface, not the geometry.
G1. Keep the same camera and viewpoint; avoid rotating, tilting or "improving" the perspective.
G2. Keep the same silhouette and proportions (toe height/length, vamp slope, collar, heel counter, sole
    thickness). Sole treads, lugs, grooves, embossed logos, stitch rows, seams, eyelets, panel edges,
    darts, thickness and relief are best kept as drawn — this applies even when the replaced region is
    the sole. Prefer not to carve, smooth, add, remove, swell, flatten or relocate structural details. A
    woven, layered, pebbled or braided fabric is best expressed through TEXTURE, LIGHTING and SURFACE
    RELIEF — let the panel keep its shape, seams and edges.
G3. Keep parts in the same places — straps, buckles, velcro, tabs, laces, eyelets, logos; avoid lifting,
    straightening, thickening or re-draping them.
G4. Trace every outline from Figure 1 where possible; avoid inventing new geometry.

[COVERAGE]
Regions: {regions}
{color_block}
C1. Please cover every listed region, right up to its outermost edge — no strip of the original
    blue/green panel should remain along the boundary, and a coloured panel inside a region takes
    the new fabric on its surface while keeping its outline.
C2. No need to judge whether a material suits a part — if Figure 2 shows fabric on the sole, place it there.
C3. Match Figure 2's footprint panel by panel, using Figure 1's existing seams. Avoid creeping onto laces,
    eyelets, collar lining, outsole or background; avoid leftover original material inside a region.
C4. Outside those regions, keep Figure 1 as it is.

[MATERIAL]
M0. Tile seams are usually an artifact — please smooth them out. Figure 2 is a preview where the fabric was
    repeated; it can carry an OVERSIZED GRID: banded squares or straight band lines clearly LARGER than the
    material's own pattern. That grid is not the material. The real material is ONE CONTINUOUS piece off a
    roll: remove oversized grid lines, bands, repeated edges, tile boundaries and tiling creases. Keep only
    the material's own weave/print and its colour.
M1. Keep the same material family as Figure 2 — knit knitted, suede fuzzy, mesh porous, patent glossy.
M2. Keep the true scale and colour; avoid tinting toward Figure 1's colour.
M3. NATIVE fineness: weave, twill, pile and print grain should stay as fine as Figure 2. Avoid posterising,
    coarsening a fine check into blocks, or faking texture with a blur.
M3b. PRESERVE MOTIF GEOMETRY. Use Figure 2's motif size, spacing, density and ORIENTATION as the reference:
    avoid scaling, rotating, mirroring or flipping — a reversed logo or mirrored monogram reads as a mistake.
    Keep each motif readable, unmerged and uncrowded.
M4. Treat a print as CONTENT: reproduce its elements, deformed only by S1–S3.
M5. RELIEF: weave, jacquard emboss, layered overlaps, lychee/pebbled cells, braided cords and pile
    can read as REAL micro relief ON the unchanged panel — crowns catch the studio light and valleys
    keep their own shadow. Prefer not to print bumps onto a flat panel, and let the panel shape stay as it is.
    Highlights are SMALL and BROKEN, one per grain / yarn crown. A broad smooth glow patch, a soft
    white blob or a tinted halo on the panel is best avoided as a highlight.
M6. FINISH: render the finish declared above (matte / satin / glossy, fine vs coarse). Keep the material
    identity — smooth leather need not become suede, nubuck or felt; avoid adding fuzz, nap or lint.
M7. UNTOUCHED SURFACES KEEP THEIR MATERIAL — smooth leather stays smooth, mesh keeps its holes, patent
    keeps its gloss. Avoid "unifying" the shoe.
M8. FRESH MATERIAL: new and clean, fresh off the roll — avoid mottling, wear, patina, dirt or tonal cast
    from Figure 1's old material. Only folds and curvature carry over.

[FORM ON THE SURFACE]
S1. FORESHORTENING. Motifs narrow and pack closer where the surface turns away from camera (toe tip,
    heel back, quarter top edge, sole waist); grid lines converge there rather than staying evenly spaced.
S2. OCCLUSION. The print bends over the toe box and collar rim and disappears BEHIND buckles, straps,
    tabs, laces and eyelets — avoid running across them.
S3. SURFACE-ONLY. Motifs, weave, grain and pile compress in creases and at panel joins and follow
    every existing curve — while the geometry under them stays as it is. Fabric relief is a change of
    texture, highlight shape, self-shadow and perceived depth ON the same fixed structure.

[SEAMS]
E1. The change happens ON a real construction line (panel seam, stitch row, welt, collar rim, sole edge),
    rather than a free-floating contour.
E2. Keep crossing stitch rows continuous, thread on top of both materials.
E3. A real seam rather than a drawn line: hairline thickness step, soft contact shadow in the groove, lower panel
    slightly occluded. Avoid outlines, dark borders, bevels or drop shadows.
E4. Aim for a 1–2 px transition; let lighting flow ACROSS the boundary. Avoid bright rims, dark halos or staircases.

[PLEASE AVOID]
- Collage look: inlaid patches, visible joins, tonal or gloss steps; skipping a region.
- Inverted motif/base colours; any colour absent from Figure 2.
- Mirrored, flipped, rotated or rescaled motifs; motifs merged into each other.
- Flat print (same size toe to heel); pattern over buckle/strap/laces instead of occluded.
- Coarsened blocks; faked weave; any visible tiling seam, tile boundary or oversized grid.
- Changed material identity or finish (leather→suede, satin→matte); fuzz/nap added.
- Re-posing, re-proportioning or changing the camera; changed sole, laces, background or outline;
  swollen / rolled / stepped panel edges, shifted seams or any added, removed or moved structure.
- Cut-out boundary, outline, halo, bevel, drop shadow, staircase edge; flat colour fill.
- Two shoes, a duplicate, a reflection or a shadow shoe; a cropped detail instead of the full frame.

FINAL CHECK (silently): one premium shoe in one studio? shoe construction COMPLETE and consistent with
Figure 1 — every sole tread, seam, stitch, eyelet and outline as drawn? all regions replaced?
material one-to-one and foreshortened, motifs intact and unmirrored, weave/pebble/braid reading as
real surface relief in texture and light rather than changed shape? no join lines or tiling grid?
one shoe only?"""


# ===== 两阶段生成（v2026.11.23d）=====
# 链路：阶段一「选区局部精修」→ 阶段二「整体升清 2K/4K」。
# 核心变化：不再把原图当几何母版整图重绘，而是以「编辑好的贴图」为唯一母版，
# 配一张黑白 mask（白=可改、黑=冻结），模型只处理白区，光影直接沿用贴图。
# 提示词必须精简：实测 >8000 字符会让 nano-banana 画出两只鞋 / 纹理糊掉。
LOCAL_REFINE_PROMPT = """[TASK: RE-UPHOLSTER ONE PANEL OF AN EXISTING 3D SHOE]
Figure 1 = MATERIAL SPEC: the target fabric, already placed onto the shoe as a PREVIEW. Its placement, colour, print, motif size and orientation are a useful guide — but its flat silhouette and flat lighting are ARTIFACTS, not the intended result.
Figure 2 = EDIT MASK: WHITE = the panel whose material is being replaced. BLACK = keep as is.
{region_fabric}

[STEP 1 — READ THE WHOLE SHOE BEFORE YOU PAINT]
Look at Figure 1 as a real 3D object first and identify what each part is: the panel inside WHITE is the one you are re-upholstering; on top of it and around it sit OTHER structures — laces, lace loops, eyelets, the tongue, the heel pull tab, printed brand panels, edge binding/piping, the midsole, the outsole, and the second shoe behind. Those are best left alone. Focus on the white panel and try to leave the other structures as they are.

[STEP 2 — PAINT THE FABRIC AS A SURFACE, NOT AS A PICTURE]
1. Keep the fabric within the WHITE area and stop at its real contour — the panel's own seams, bound edges and curvature. Figure 1's straight cut lines, rectangular block edges and any spill onto neighbouring parts are preview defects: treat them as guides only. Avoid copying a rectangle from Figure 1.
2. The shoe is curved: the panel faces the camera in the middle and turns away near the silhouette. Let the fabric foreshorten — the weave gets visually narrower and denser where the surface turns away, and the motif deforms with the surface instead of staying axis-aligned and equally spaced.
3. Where a lace, loop, tab, brand plate or binding crosses the panel, the fabric can go BEHIND it and be hidden by it. Avoid painting fabric over them or bridging across a gap that is actually a lace on top.
4. The panel lines are part of the shoe: keep every seam, stitch row, edge fold, crease and outline in place — the fabric does not change the panel's shape. A woven, layered, pebbled or braided fabric shows its character in texture, highlight shape, self-shadow and perceived depth running along those SAME lines: raised thread crowns over a fixed seam, dark fissures in the pebble grain, contact shadow along a lap line drawn in the original image. Build that surface relief rather than printing it flat, and leave the shoe's construction as it is.
5. Keep the shoe's own light: highlights, contact shadows, ambient occlusion, fold shading and the soft vertical gradient of the panel as a guide. Avoid relighting, adding a new light, or flattening the shading.

[GUIDANCE]
1. Focus the change inside WHITE. Keep background, laces, loops, eyelets, tongue, pull tab, brand panel, binding, midsole, outsole, the other shoe and the silhouette close to Figure 1.
2. Use Figure 1's fabric colour, print, motif, motif size and orientation as the reference (avoid recolour, invert, mirror, simplify, re-tile or flatten into a solid colour).
3. Avoid a hard fabric border: no new outline, halo, drop shadow, bevel or "sticker" edge. Let the fabric end inside the panel's own seam or hidden behind the structure that covers it.
4. Keep the same single shoe, camera, scale and construction. Every structural line inside WHITE
   stays as drawn — the fabric changes only texture, light/shadow detail and surface relief ON that
   structure. Avoid re-posing, reshaping, unrelated new parts, a duplicate shoe or a reflection.
5. Aim for a clean realistic product photo: crisp focus across the panel, no noise, no smudge, no collage look, no visible tiling seam.

FINAL CHECK (silently): did I repaint mainly the white panel? are laces/tabs/brand/sole roughly untouched? do all seams and outlines still read as before, with only the fabric's texture, highlight and self-shadow relief changed on top? does the weave narrow where the panel turns away? any rectangular or sticker-like edge left?"""

UPSCALE_PROMPT = """[TASK: FAITHFUL UPSCALE — RESOLUTION ONLY]
Figure 1 is the final approved image. Reproduce it at higher resolution. Content, layout, colours, fabric pattern, lighting, shadows and every detail must stay EXACTLY the same. Only increase sharpness and detail fidelity. No new elements, no re-composition, no relighting, no style change, no crop, no second shoe."""

# 权重直传：后端不合成、不精炼、不冻结、不回贴，只把「原图 + 原始面料 + 选区 mask
# + 编辑器数值」原封不动送给模型。所有控制都写在提示词里，图像部分零改动。
WEIGHT_DIRECT_PROMPT = """[TASK: REPLACE FABRIC IN THE MARKED WHITE AREAS — ONE PASS, IMAGE EDIT]
Figure 1 = ORIGINAL SHOE PHOTO. Use it as the guide for geometry, sole tread, stitching, logos, laces, camera, background and lighting. Figure 1 does not yet contain the target fabric — please place it there.
For EVERY region below, THREE figures belong together, in this order: a TARGET image, a fabric SWATCH, and a MASK. Some regions additionally have an AO grey relief map and/or a RELIEF figure (height + normal maps side by side), listed immediately after that region's mask. The group_figures block labels each figure explicitly; trust those labels. Figures are listed one region after another. Please keep figures from different regions separate.
{group_figures}

[THINGS TO AVOID]
A. The mask figures are WORK INSTRUCTIONS, not image content. Their white/black shapes say WHERE to work, not WHAT to paint. Output a clean product photo with no annotations of any kind. AO and RELIEF figures are SHADING / SURFACE GUIDANCE: AO gives self-shadow depth, RELIEF (height + normal) gives which way the bumps face. Avoid copying their grey tones into the fabric's colour or treating them as masks.
B. Aim for opaque replacement. Avoid transparency, ghosting, double texture or half-blended original showing through; let the white pixels show the assigned swatch.
B2. COVER THE WHOLE WHITE AREA, including the outermost ring right up to the mask edge. Let every white pixel carry the assigned fabric — no leftover strip of the original blue/green/white panel showing along the boundary. If a coloured panel sits inside WHITE, the fabric goes over it too (its shape and outline stay, its surface becomes the new fabric).
B3. Keep boundaries free of dark outlines. A contact shadow at a seam should read as soft shading from the fabric pressing in, not a drawn black line; avoid an inked border around the panel or between two fabrics.
C. MULTI-REGION ISOLATION. There are {n_regions} regions in this request. Each region has its OWN target figure, its OWN swatch figure and its OWN mask figure, listed together as a triple. Work on ONE triple at a time: the white area of mask N is for swatch N. Avoid copying another region's fabric into this one, averaging the swatches, swapping them, or letting one region's pattern spill across its boundary into the next. If two regions touch, both sides can still show their own distinct fabric.
D. KEEP THE SHOE'S CONSTRUCTION AS A GUIDE. Every sole tread, lug, groove, embossed logo, stitch row, seam, eyelet, panel edge, thickness, bump and relief in Figure 1 is best kept as drawn — this also applies when the replaced region is the sole. Avoid carving, smoothing, adding, removing, swelling, flattening or relocating structural details; let the panel keep its edges and seams. The fabric changes mainly the surface: its texture, its highlight and shadow detail, and its perceived depth. A woven / jacquard, two fabrics laid over each other, pebbled lychee grain, braids or a deep pile can read as real relief — crowns catching the light, dark fissures and valleys, small cast shadows, texture compressed over the EXISTING curvature — while the shape stays as it is. Highlights follow the individual grains / weave cells and stay SMALL and BROKEN; a broad smooth glow patch, a soft white blob or a tinted halo on the panel is best avoided as a highlight. A lychee / pebbled hide reads as a field of individual rounded cells separated by dark fissures rather than a diagonal stripe or uniform fine print; an open mesh keeps its pores open; fur reads as a mass of fine strands rather than a fuzzy sticker. A visibly flat thin fabric need not be given fake bulk. Keep the same single shoe, camera, pose and outside-of-mask pixels (Figure 1); avoid inventing unrelated parts.
E. Avoid relighting or re-rendering the whole shoe. Use Figure 1's own highlights, contact shadows, folds and ambient occlusion as the guide. Brightness changes apply to the fabric only.
F. Same shoe, same camera, same pose. Avoid a second shoe, collage, new parts or a sticker-like edge.

[HOW TO EXECUTE]
1. For each region: find its WHITE mask pixels; place that region's SWATCH into them using the scale / rotation / brightness / opacity from the build order below as guidance. Take the TARGET figure's motif count, angle and density as a reference, then render its surface relief: interlacing yarns, an overlapping second layer, lychee cells with dark fissures, or braided cords can show real height in their highlights and self-shadows — bright crowns, dark valleys, small cast shadows — and compress where the existing surface turns away. Where AO / RELIEF figures exist, use them for depth and bump direction. All of this happens ON the unchanged panel: keep every seam, stitch row, outline and tread from Figure 1 in place. Avoid flattening the fabric into a printed image or reshaping the shoe to fit the fabric.
2. Render the transition band at EVERY boundary: (a) region to untouched shoe, (b) region to adjacent region, (c) material to different material. Carry each fabric up to the line with a natural seam / contact shadow. Avoid bare rims, raw cuts, halos, gaps, leftover original strips or sticker outlines. Grey feather pixels at the mask edge still belong to that region.
3. Keep every BLACK pixel close to Figure 1.

{hard_lock}

FINAL CHECK (silently, item by item): did ALL {n_regions} regions receive their OWN swatch, with no swap, blend or spill? original fabric hidden in every white area? right motif count, angle and brightness? does each fabric's weave / pebble / braid read as real surface texture in the light and shadow while EVERY sole tread, stitch, seam, eyelet and outline stays close to Figure 1 — and everything outside the mask is unchanged? all three boundary types rendered with no sticker edge?"""

# 2026-12-02 精简版（约 1/3 长度）：信息覆盖面接近，但缺少 B2「铺满到 mask 边缘、
# 不留原色条」等强约束，实测面料覆盖不全、白斑残留明显。保留供 A/B，默认不用。
WEIGHT_DIRECT_PROMPT_COMPACT = """[REPLACE FABRIC IN MARKED WHITE AREAS — ONE PASS]
Figure 1 = original shoe: geometry, sole tread, stitching, laces, camera, lighting, before the fabric change. Each region has TARGET + SWATCH + MASK (+ AO / RELIEF where labelled). Trust the labels.
{group_figures}

[RULE] Figure 1 is the light and geometry reference. Place each region's SWATCH at its own scale/rotation into its own WHITE mask at full opacity, right up to the mask edge; GREY mask pixels are the soft transition ring — fade the fabric out there; BLACK stays pixel-identical. There are {n_regions} regions — each region's swatch belongs only inside its own mask. Build the fabric's REAL relief from its swatch: weave cells, lychee fissures, mesh pores, braid cords, pile — small broken highlights on crowns, dark valleys, contact shadows, compressed where the panel turns away. AO / RELIEF figures guide shading and bump direction; their grey stays out of the colour. Carry every boundary (shoe / adjacent region / other material) to a natural seam shadow with a soft fabric edge. Keep every sole tread, stitch, seam, eyelet and outline as Figure 1; same shoe, camera, pose; outside the mask identical to Figure 1.

{hard_lock}"""


# 2026-12-07 意图写法（Lovart / GPT Image 2.6 基准）：已转默认；req["intent_prompt"]=false 回退旧写法。
# 与工程模板的根本差别：工程模板喂「图号 + MOTIFS 数字 + mask 白/灰/黑 + 被动别碰清单」，
# 本模板喂「部件名锚缝线 + 两图职责分离 + 颗粒曲率函数 + 主动空间关系 + 锁定区篇幅配平」。
# Via Marte 米白鞋 A/B 实测（reports/lovart_intent_ab/）：工程写法把鞋底/鞋带/内衬全改黑、
# 网布消失；意图写法只改皮革裁片，其余保护部件完好。占位符与工程模板一致，可直接替换。
WEIGHT_DIRECT_PROMPT_INTENT = """[TASK: RE-MATERIAL ONLY THE NAMED PANELS — ONE PASS, IMAGE EDIT]
Edit Figure 1 by re-materialing ONLY its leather upper panels, using the leather swatch in
Figure 2. Figure 1 = geometry and identity authority. Figure 2 = material and colour authority:
identical hue, chroma, surface sheen and grain structure to that swatch, nothing else — the
colour words are only a semantic label, the real fidelity comes from Figure 2's pixels.

{group_figures}

REPLACE ZONE: the entire white mask area of the target figure, including EVERY stitched
sub-panel inside it — the toe box, the side quarters, the heel, and any panel divided by an
internal seam. An internal stitch line is a DETAIL TO KEEP, NOT a border that splits the
region: re-material the panels on BOTH sides of every internal stitch. Only the mask's outer
edge and the named locked parts (mesh, laces, sole, eyelets, logo) define where the leather
stops. Do not leave any part of the white area in its original colour because a seam runs
through it. The region's outer boundary follows the sewn construction edge, not colour
similarity — a pale leather panel and a cream mesh panel can have close values, so never
group them by colour.

LOCKED ZONE (must remain unchanged, pixel-faithful to Figure 1): the shoe's silhouette,
proportion, perspective, camera angle and framing; the sole with its embossing, grooves and
tread; every non-leather panel (mesh, knit, textile); the laces and their exact tying pattern;
all metal eyelets; any logo or decorative emblem; every existing stitch line, seam and
needle-sewn detail; the background, the cast shadow, and the original lighting direction and
intensity. Each of these is named again below in the fusion rules: a detail named three times
(locked / fusion / avoid) is a stable boundary; a detail named once tends to dissolve.

MATERIAL FUSION REQUIREMENTS: the grain must wrap the true 3D curvature of each panel — nodule
scale reads larger and clearer on flat areas, and compresses, stretches and foreshortens
naturally across curves, heel radii and side bulges. Keep the grain at a realistic scale for
this viewing distance: clearly legible but never oversized, never tiled, never repeating as a
flat pattern. There is NO motif grid — grain size follows the swatch, spacing stays irregular,
varied granule size, wandering rows, never aligned into a regular lattice or honeycomb. At every
panel junction add a natural pressed-edge shadow and a slight rolled thickness so the new
leather meets the mesh, the laces, the sole and the stitching convincingly — a seam is two
edges with thickness, not a soft gradient. Any logo or eyelet must sit ON TOP of the new leather
with correct contact shadow and unchanged metal sparkle — give it an explicit layer position
so it is not dissolved as a colour patch. Every stitch line is a reference: the grain runs
around it, never over it.

Absolutely no texture-tiling seams, no sticker-like flat overlay, no paint-bucket recolour, and
no colour bleed onto the mesh, the laces, the sole, the background or the logo. Render as
photorealistic commercial product photography, with the same sharpness, micro-contrast and
detail level as the source image.

{hard_lock}

FINAL CHECK (silently): is the WHOLE white area covered, including the toe box and both sides
of every internal seam — no original-colour panel left because a stitch divides it? every
locked part — sole, laces, eyelets, logo, mesh, stitching, background — still as Figure 1?
grain natural and irregular, not tiled or lattice-shaped? boundaries read as real seams with
thickness?"""

# 2026-12-07 毛绒专用意图模板：上面那版通篇 grain/nodule/granule（粒面），是给皮革写的。
# 毛绒的物理是「一丛丛立体毛丝 + 毛丛间的深暗缝 + 边缘飞毛」，不是铺满的颗粒。
# 用它去画毛绒，模型会退化成平面绒布贴图（用户实测反馈）。这里只改写与材质形态有关的
# 段落，分区/锁定/融合/权重结构保持不变 —— 那部分已被 Via Marte 基准实测验证有效。
WEIGHT_DIRECT_PROMPT_INTENT_FUR = """[TASK: RE-MATERIAL ONLY THE NAMED PANELS — ONE PASS, IMAGE EDIT]
Edit Figure 1 by re-materialing ONLY its upper panels, using the fur swatch in Figure 2.
Figure 1 = geometry and identity authority. Figure 2 = material authority, but ONLY for
material PROPERTIES: the fur's colour, pile length, fibre thickness and density. Figure 2 is
a FLAT swatch photographed from above — it is a reference sample, NOT a picture to paste,
project or tile onto the shoe. Do NOT copy Figure 2's flat pixels onto the panels: that
produces a printed fur image. Instead GROW the same fur fresh as real three-dimensional
strands standing out of Figure 1's surfaces, following each panel's true curvature and the
studio light, exactly as a real fur-upper shoe would be photographed.

{group_figures}

REPLACE ZONE: the entire white mask area of the target figure, including EVERY stitched
sub-panel inside it — the toe box, the side quarters, the heel, and any panel divided by an
internal seam. An internal stitch line is a DETAIL TO KEEP, NOT a border that splits the
region: re-material the panels on BOTH sides of every internal stitch. Only the mask's outer
edge and the named locked parts (mesh, laces, sole, eyelets, logo) define where the pile stops.
Do not leave any part of the white area in its original colour because a seam runs through it.
The region's outer boundary follows the sewn construction edge, not colour similarity — a pale
fur panel and a cream mesh panel can have close values, so never group them by colour.

LOCKED ZONE (must remain unchanged, pixel-faithful to Figure 1): the shoe's silhouette,
proportion, perspective, camera angle and framing; the sole with its embossing, grooves and
tread; every non-fur panel (mesh, knit, textile); the laces and their exact tying pattern;
all metal eyelets; any logo or decorative emblem; every existing stitch line, seam and
needle-sewn detail — but a stitch running INSIDE the region stays visible while BOTH of its
neighbouring panels still receive the fur; the background, the cast shadow, and the original
lighting direction and intensity. Each of these is named again below in the fusion rules: a
detail named three times (locked / fusion / avoid) is a stable boundary; a detail named once
tends to dissolve.

FUR FUSION REQUIREMENTS (this is a real three-dimensional pile, NOT a flat fuzzy picture):
The single most important test: individual hairs must be VISIBLE as separate strands with
their own tips — especially along the panel's silhouette and edges, where hairs break the
outline against the background and catch the light one by one. If the surface reads as a
smooth fuzzy photograph with no resolvable strands or no flyaway edge, the result has FAILED.
Build a dense mass of individual fine hairs standing proud of the panel, with real volume and
weight. Length and direction vary between clumps — never one even, combed-flat nap. The gaps
between clumps stay dark, and the pile casts tiny self-shadows so the surface reads as depth,
not as printed fuzz. Light breaks into scattered glints along individual strands; there is no
broad smooth mirror highlight. Pile compresses and follows the true 3D curvature of each panel —
denser and shorter where the panel turns away, fuller on the flat face — and the nap direction
flows with the panel, never a uniform top-to-bottom brush. At the panel boundary a few stray
hairs cross onto the neighbouring panel, so the edge is soft and irregular rather than a clean
stamped outline; still keep the neighbouring parts, the stitching and the seam position intact.
Any logo or eyelet must sit ON TOP of the pile with correct contact shadow and unchanged metal
sparkle — give it an explicit layer position so it is not buried in the fur. Stitch lines keep
their exact POSITION as an underneath guide, but long pile grows over and buries them: the
stitching is mostly hidden under the fur, not crisp thread lying on top; the pile stays
continuous across internal seams rather than parted around them.

Absolutely no flat plush print, no velvet texture pasted on the panel, no paint-bucket recolour,
no repeating tile seams, and no colour bleed onto the mesh, the laces, the sole, the background
or the logo. Render as photorealistic commercial product photography, with the same sharpness,
micro-contrast and detail level as the source image.

{hard_lock}

FINAL CHECK (silently): is the WHOLE white area covered, including the toe box and both sides
of every internal seam — no original-colour panel left because a stitch divides it? every
locked part — sole, laces, eyelets, logo, mesh, stitching, background — still as Figure 1?
does the pile read as individual hairs with dark clump gaps and stray edge hairs, not a flat
fuzzy print? boundaries soft but seams still in place?"""

# 2026-12-07 毛绒 2 图直连 prompt（intent_two_image 链路专用）。
# 与 WEIGHT_DIRECT_PROMPT_INTENT_FUR 的区别：这里**完全不引用 Figure 编号 / mask**，
# 因为只送 2 张图（图1 原鞋、图2 swatch）。实测 reports/model_diff_probe/：
# 这段 prompt + 2 图在 NARWHAL 上能画出单根毛丝/暗缝/边缘飞毛；
# 同样的模型走 4 图 + mask 链路则退化成平面贴图。
INTENT_TWO_IMAGE_FUR_PROMPT = """Edit image 1 — the sneaker in the studio product photo — by
covering ONLY the marked region with the long-pile fur shown in image 2.
The marked region can be ANY part the client selected — the side upper, the toe cap, the quarter,
the heel counter, the padded collar or the collar lining. Cover exactly that region: do not move
the fur to a "more natural" panel, and do not leave part of the marked region in its original
material.

Image 1 = geometry and identity authority: keep the exact shoe silhouette, perspective, camera
angle, every stitch and seam, the outsole and midsole with their tread and grooves, all laces,
straps, eyelets, logos and hardware, the cast shadow and the studio background, all pixel-faithful.

Image 3 (when present) = the SAME frame as image 1 with a thin coloured outline marking WHERE the
region to be re-covered is. Use it only to locate that region; the fur itself comes from
image 2's material properties, drawn fresh on image 1's geometry.

One shoe only, same frame, same camera and crop — no props, no floor, no platform, no second
surface, no added background scene.

Image 2 = material authority for PROPERTIES ONLY: colour, pile length, fibre thickness and
density. If a NUMBERS block specifies SCALE or ROTATION, those values override image 2 for size
and direction; image 2 supplies colour and fibre properties only. Image 2 is a FLAT swatch photographed from above — it is a reference sample, NOT a
picture to paste, project or tile onto the shoe. Do NOT copy its flat pixels. Instead GROW the
same fur fresh as real three-dimensional strands standing out of the panels, following their
curvature and the studio light.

Draw visible individual hairs — separate thin strands with their own tips, standing upright
along the INSIDE of every panel edge and the shoe's upper outline, so the boundary reads as a
fine irregular fur fringe rather than a clean stamped line. Keep all hairs WITHIN the marked
region (plus the deliberate strays noted above); where that region ends at the shoe's own edges
— the collar rim, the heel-tab seam, the sole edge — TERMINATE the pile there with an irregular
fringe. Do not draw hairs over the background, the sole, the laces or the straps — they keep
their appearance exactly as in image 1. Hairs overlap
and cast tiny shadows on each other; dark gaps sit between clumps; a few loose hairs lie across
the seam edges. Length and direction vary
between clumps — never one even combed nap, never a repeating pattern. Pile compresses where the
panel turns away and is fuller on flat faces. Any lace, strap, eyelet or logo stays ON TOP of the
fur with a correct contact shadow. Long pile GROWS OVER the upper's stitch rows and panel seams:
strands drape across them and bury the stitching, which is mostly hidden under the fur, only
faintly suggested as shallow depressions — NOT crisp thread lines lying on top. The pile stays
continuous across internal seams as one unbroken coat (never pressed apart into separate
pieces). Stitch positions stay unchanged, only covered by hair.

Absolutely no flat grey fuzzy picture, no printed fur texture, no velvet pasted on, no tiling,
no paint-bucket recolour, no colour bleed onto the sole, laces, straps, logos or background.
Render as photorealistic commercial product photography with the same sharpness as image 1."""

# 2026-12-09 条纹/横条毛专属 2 图模板（fur_stripe 专用）。
# 根因：棕白横条毛此前被识别为 fur_long，套用上面的纯色毛模板——那句
# "never a repeating pattern" 让模型无法生成条纹，只能把 swatch 的横条像素
# 原样平贴成硬边方块。本模板反向明确：条纹必须由 3D 毛发本身长出，绝不许平贴。
# 2026-12-09 数值口径统一（用户："数值为定死的，必须按调整的数值生成"）：
# 送 AI 的数值、烘进参考小样的数值、前端预览的数值必须是**同一套口径**。
# 之前三处各自一夹：prompt 0.1~5.0、烘焙 0.35~3.0、前端 0.004~40 ——
# 用户调 x8 时 prompt 写 x5.00、参考图只放大 3 倍，成品自然"不按数值走"。
GEO_SCALE_MIN, GEO_SCALE_MAX = 0.05, 12.0


def clamp_geo_scale(v, default: float = 1.0) -> float:
    """把任意输入夹到统一口径 [GEO_SCALE_MIN, GEO_SCALE_MAX]，非法值退回 default。

    NaN / <=0 / 非数字一律当 default，避免脏数据把烘焙算成 0 像素图。
    """
    try:
        s = float(v)
    except (TypeError, ValueError):
        return float(default)
    if s != s or s <= 0:                      # NaN 或非正数
        return float(default)
    return max(GEO_SCALE_MIN, min(GEO_SCALE_MAX, s))


def norm_rot_deg(v) -> float:
    """角度归一到 (-180, 180]：用户转 -35° 就报 -35°，不再写成 "+325.0° 顺时针"。"""
    try:
        r = float(v)
    except (TypeError, ValueError):
        return 0.0
    if r != r:
        return 0.0
    r = math.fmod(r, 360.0)
    if r <= -180.0:
        r += 360.0
    elif r > 180.0:
        r -= 360.0
    return r


def _sharpen_shrunk_unit(src: Image.Image, unit: Image.Image) -> Image.Image:
    """把「缩小后的小样单元」按对比度损失补锐化。

    2026-12-09 15:10（用户「调节图案后失去质感和原本的颜色」+「数值没生效」）：
    这两条是同一个矛盾 —— 想保住质感就得少缩，想守住数值就必须照缩。
    实测：1645px 条纹小样缩到 x0.09 后灰度 std 仍是原图 99%（条纹不怕缩），
    512px 长毛缩到 x0.09 只剩 43%、缩到 x0.05 只剩 34%（毛丝被平均成灰雾）。
    所以不再用"放大参考图"来救质感，改成按实测损失补锐化：
      gain = 原图 std / 单元 std，只在 gain>1.08 时出手，
      UnsharpMask percent = (gain-1)*150，上限 140，radius 1.5。
    锐化只作用于参考图（image 2），不改成品像素；也不会把条纹那种本来就没损失
    的小样过度锐化（gain≈1 时不动）。
    """
    try:
        a = np.asarray(src.convert("L"), dtype=np.float32)
        b = np.asarray(unit.convert("L"), dtype=np.float32)
        s0, s1 = float(a.std()), float(b.std())
        if s0 < 1.0 or s1 < 1.0:
            return unit
        gain = s0 / s1
        if gain <= 1.08:
            return unit
        pct = int(max(30, min(140, round((gain - 1.0) * 150))))
        return unit.filter(ImageFilter.UnsharpMask(
            radius=1.5, percent=pct, threshold=2))
    except Exception:      # noqa: BLE001  参考图锐化失败不影响主链路
        return unit


def _bake_swatch_geo(fab: Image.Image, scale: float, rot: float,
                     min_scale: float | None = None,
                     min_tile_px: int = 48) -> Image.Image:
    """把用户的 SCALE / ROTATION 烘焙进参考小样（image 2）。

    2026-12-09 新增（用户问题②："鞋头条形面料还是没有按照调整数值生成"）。
    根因：数值块写在 prompt 里，但 image 2 是原始小样 —— 两条指令互相矛盾，
    模型几乎总是信图不信字，于是旋转/缩放"怎么调都不生效"。
    这里让参考图本身就等于目标尺度/角度，图文一致后数值才真正起作用。
    口径与前端 canvas / render_local._pattern_layer 完全一致：
      · 平铺单元边长 = 小样像素 × scale（scale=2.00 → 纹理看起来大 2 倍）；
      · scale > 1 = 取小样中心 1/s 区域放大回原画布（先裁后放大，内存恒定）；
      · scale < 1 = 缩小后平铺，纹理变密；
      · rot > 0 = 顺时针（canvas rotate 同向），PIL 用 rotate(-rot)；
      · 旋转前先 3x3 平铺到对角线画布，四角不出现纯黑（旧版黑角会被临摹）。
    只作用于非编织材质。
    """
    if fab is None:
        return fab
    _s_user = clamp_geo_scale(scale)
    # 2026-12-09 15:10 缩放下限改成「可辨识下限」，不再写死 0.25。
    # 用户 15:08 再次投诉「鞋头面料没有跟随调整数值生成」：他设 x0.09，
    # 上一版的下限 0.25 把参考图强行放大 2.7 倍（1645px 小样：148px → 411px），
    # 模型信图不信字，成品条纹周期就是 x0.09 的 2.7 倍 —— 数值等于没生效。
    # 现在下限只保证「平铺单元 ≥ min_tile_px 像素」（默认 72px，低于这个像素量
    # 单元本身已经糊成一团，模型读不出纹理），能按真值就一律按真值：
    #   1645px 小样：下限 0.044 → 用户 x0.09 原样烘焙；
    #    512px 小样：下限 0.141 → 用户 x0.09 被抬到 0.141（仍是原值的 1.6 倍）。
    # 质感不靠放大保住，而靠下面的「降采样后自适应锐化」把对比度补回来。
    if min_scale is not None:          # 显式传入（旧调用/单测）时以它为准
        _floor = float(min_scale)
    else:
        _floor = min(1.0, float(max(8, int(min_tile_px))) / float(max(1, min(fab.size))))
    s = max(_s_user, _floor)
    if s > _s_user + 1e-6:
        sys.stderr.write(
            f"  [几何烘焙] 可辨识下限：用户 x{_s_user:.2f} → 参考图按 x{s:.2f} 烘焙"
            f"（单元仅 {min(fab.size) * s:.0f}px 会糊成平色块；prompt 数值仍为 "
            f"x{_s_user:.2f}）\n")
    r = norm_rot_deg(rot)
    if abs(s - 1.0) < 0.02 and abs(r) < 0.5:
        return fab
    fab = fab.convert("RGB")
    w, h = fab.size
    if w < 32 or h < 32:
        return fab
    if s >= 1.0:
        # 放大 = 取中心 1/s 区域再拉回原尺寸（与「放大后裁中心」等价，内存恒定）
        cw = max(8, int(round(w / s)))
        ch = max(8, int(round(h / s)))
        x0 = max(0, (w - cw) // 2)
        y0 = max(0, (h - ch) // 2)
        im = fab.crop((x0, y0, x0 + cw, y0 + ch)).resize((w, h), Image.LANCZOS)
    else:
        t = fab.resize((max(8, int(round(w * s))), max(8, int(round(h * s)))),
                       Image.LANCZOS)
        t = _sharpen_shrunk_unit(fab, t)     # 降采样会吃掉对比度，按损失补回
        im = Image.new("RGB", (w, h))
        for yy in range(0, h, t.height):
            for xx in range(0, w, t.width):
                im.paste(t, (xx, yy))
    if abs(r) > 0.5:
        # 打一块对角线大小的底再转：否则 PIL 默认 fillcolor=0 会在四角留黑三角，
        # 模型会把黑角当"黑色面料"临摹（实测参考图带黑楔 → 成品边缘发黑）。
        # 关键：平铺起点要对齐到 (ox, oy)，让**中间那一份**正好居中，
        # 否则绕 (D/2,D/2) 旋转等于绕偏移点转，裁回来会位移（旧写法就错在这）。
        D = int(math.ceil(math.hypot(w, h))) + 2
        ox = (D - w) // 2
        oy = (D - h) // 2
        sx = ox
        while sx > 0:
            sx -= w
        sy = oy
        while sy > 0:
            sy -= h
        big = Image.new("RGB", (D, D))
        for yy in range(sy, D, h):
            for xx in range(sx, D, w):
                big.paste(im, (xx, yy))
        big = big.rotate(-r, resample=Image.BICUBIC,
                         center=(D / 2.0, D / 2.0), expand=False)
        im = big.crop((ox, oy, ox + w, oy + h))
    return im


def _band_cycle(gray: np.ndarray) -> tuple[float, str] | None:
    """量**条纹类**面料的条带周期与重复方向 → (周期px, 'y'|'x')。

    2026-12-09 18:0x 新增（用户问题③：「选区没有根据数值调整生成」）。
    根因不在数值块本身，而在「图能否读出这个数值」：
    x0.10 时 1645px 小样的条带周期只剩 ~15px，小样送进模型后还会被内部降采样，
    条纹糊成一片，模型只能自己猜一个「像样」的周期 —— 实测猜成 4~6 条大宽带，
    等于把 x0.10 当 x1 用。既然模型读不出周期，就把**条数**直接算给它：
    选区跨度 ÷ 周期 = 该画多少条，模型对「数量」远比「px」敏感
    （针织模板里 "5-8 rib columns" 一直是有效的写法）。

    只在「沿某一轴的均值剖面有稳定振荡」时返回；纯色/长毛（无条带）返回 None。
    """
    a = np.asarray(gray, dtype=np.float32)
    h, w = a.shape
    if min(h, w) < 48:
        return None

    def _profile_period(prof: np.ndarray) -> float | None:
        n = len(prof)
        if n < 48:
            return None
        p = prof - float(prof.mean())
        sd = float(p.std())
        if sd < 3.0:                      # 起伏太小 = 没有条带
            return None
        F = np.fft.rfft(p)
        ac = np.fft.irfft(F * np.conj(F), n)
        if ac[0] <= 1e-6:
            return None
        ac = ac / ac[0]
        lo, hi = max(6, n // 40), n // 2
        if hi <= lo + 2:
            return None
        best, bestv = None, 0.35          # 相关峰门槛：太弱的周期不算条纹
        for i in range(lo + 1, hi - 1):
            if ac[i] >= ac[i - 1] and ac[i] >= ac[i + 1] and ac[i] > bestv:
                best, bestv = float(i), float(ac[i])
        return best

    py = _profile_period(a.mean(axis=1))   # 行均值 → 条带沿 y 重复（横条）
    px = _profile_period(a.mean(axis=0))   # 列均值 → 条带沿 x 重复（竖条）
    cand = [(v, "y") for v in ([py] if py else [])] + \
           [(v, "x") for v in ([px] if px else [])]
    if not cand:
        return None
    # 取周期更短（条更细）的那一轴：条纹面料只有真正的重复方向会出现峰，
    # 另一轴通常是缓慢的明暗渐变（周期接近画幅一半），不能当选。
    cand.sort()
    return cand[0]


def build_geom_lines(groups: list, geo_specs: list,
                     baked_flags: list[bool] | None = None,
                     region_px: list[tuple[int, int]] | None = None,
                     swatches: list | None = None) -> list[str]:
    """拼每组的 HARD NUMBERS 行（SCALE / PLACEMENT / ROTATION / BRIGHT / OPACITY）。

    2026-12-09 从 _generate_intent_v3 内联块抽出，理由有两个：
      ① 数值是用户口中的「定死项」，必须能被单测直接验证口径（不再靠源码字符串断言）；
      ② 旋转方向词要跟符号走 —— 旧版把 -35° 归一成 325 后写成 "+325.0° clockwise"，
         字面 325° 顺时针与用户实际意图差 320°，模型照字面执行就会转错。
    """
    lines = []
    for gi, g in enumerate(groups):
        spec = geo_specs[gi] if gi < len(geo_specs) else {}
        # 2026-12-09 15:23 修复（用户：改了 scale/rot 成品没变 / 变了却去色去质感）
        # 根因：_bake_swatch_geo 已经把 scale/rot 烘进 image 2，但这里的旧文案
        # 「motif size MUST be exactly x0.09 of swatch Figure 2's own pixel size」
        # 让模型在**已经烘焙过的小样上再乘一次 0.09**（= x0.0081），两个指令打架 →
        # 模型要么放弃数值（没变），要么把纹理压成平色（去质感/去色）。
        # 烘焙过的组改成「1:1 复刻 Figure N、不要再缩放/旋转」，数值仍按定死口径
        # 原样写进 prompt（首尾各一次不变），只是语义从「再乘一次」变成「图已等于该值」。
        # 编织组同样按真实烘焙状态走 1:1 文案（2026-12-09 15:55 修复二次缩放）。
        _baked = bool(baked_flags[gi]) if (baked_flags and gi < len(baked_flags)) else False
        fig = 2 + gi                      # swatch Figure 编号：Figure 2, 3, 4...
        scale = spec.get("scale", 1.0)
        rot = norm_rot_deg(spec.get("rot", 0.0))
        tile_mode = str(spec.get("tile_mode", "repeat")).strip().lower()
        # 毛/绒类：决定 PLACEMENT 文案走「连续毛被」而不是「平铺 tiled」
        _nm_g = str(g.get("mat_name") or "")
        _cat_g = " ".join(str(g.get(k) or "") for k in
                          ("mat_category", "mat_type", "mat_class"))
        _is_pile_g = (("fur" in _cat_g) or ("fleece" in _cat_g)
                      or ("毛" in _nm_g) or ("绒" in _nm_g))
        # 条纹/横条/斑马这类「有明确条带周期」的毛料：条数必须算给模型，
        # 不能只靠「按图 1:1」——小样缩小到 x0.10 后模型根本读不出周期（见 _band_cycle）。
        _cyc = None
        _sw = (swatches[gi] if (swatches and gi < len(swatches)) else None)
        if _sw is not None:
            try:
                _cyc = _band_cycle(np.asarray(_sw.convert("L")))
            except Exception:                      # noqa: BLE001
                _cyc = None
        _banded = bool(_cyc) and (_is_pile_g or ("条" in _nm_g) or ("格" in _nm_g))

        rline = f"Region {gi + 1} (swatch Figure {fig}):"
        # SCALE 一律给数值（single 也要给：canvas 里单图同样是 img.w*scale，
        # 旧版在 single 下写 "keep natural size" 等于把用户的数值吞掉）。
        if _baked:
            # 2026-12-10 16:0x 用户：不要用“LOCKED/hard requirement”把模型绑死，
            # 只把它当尺寸参考；具体条带节奏/颜色/包覆交给模型自由发挥。
            rline += (f" SCALE = x{scale:.2f} — the client's size reference. Figure {fig} "
                      f"is already pre-scaled to this value, so its motif/strip size is the "
                      f"size to aim for. Use it as a guide, then let the material sit "
                      f"naturally on the 3D shoe — never paste Figure {fig} as a flat patch.")
        else:
            rline += (f" SCALE = x{scale:.2f} — the client's size reference for the "
                      f"motif/strip size. Use it as a guide, then let the material sit "
                      f"naturally on the 3D shoe; never paste the swatch as a flat patch.")
        # 2026-12-10 13:4x（用户：放大面料 = 毛变大变长，缩小 = 毛一起缩小）：
        # 旧 HARD NUMBERS 只写图案/孔的尺寸，没写毛长 —— 模型会把 x0.11 的细条纹
        # 仍然画成一把长毛（成品边界自然就"膨胀"）。毛长必须跟同一个 scale 走。
        if _is_pile_g:
            rline += (f" PILE LENGTH = x{scale:.2f} of the swatch's own hair length — a "
                      f"small scale means SHORT dense pile, a large scale means long pile; "
                      f"never keep the swatch's macro pile length at a small scale.")
        if tile_mode == "single":
            rline += (" PLACEMENT = single — one motif at the pattern anchor, "
                      "do NOT tile or repeat it.")
        elif _banded:
            # 2026-12-09 18:0x：条纹毛料的 PLACEMENT 不能写 "must never be repeated"。
            # 条纹面料的花型**就是**条带的重复节奏；17:42 的「连续毛被，绝不重复」
            # 让模型把条纹当"一坨整体毛"处理 → 只画出 4~6 条大宽带、像贴了块小样。
            # 正确说法：毛被是连续的，但**条带节奏必须持续重复**。
            rline += (" PLACEMENT = continuous pile — one unbroken three-dimensional coat; "
                      "the band rhythm emerges naturally from the material and the swatch. "
                      "Never paste the swatch as a picture: each band is grown from hairs, "
                      "not printed.")
        elif _is_pile_g:
            # 2026-12-09 17:42 措辞纠偏：毛类旧文案也写 "PLACEMENT = repeated tile —
            # the fabric continues seamlessly"，与毛模板里的 "never a repeating pattern /
            # no tiling" 直接对撞，模型于是把毛按 tile 铺 → 平贴小样感。
            rline += (" PLACEMENT = continuous pile — one unbroken three-dimensional coat "
                      "across the whole marked region; the swatch supplies colour and fibre "
                      "properties ONLY, it is NOT a tile and must never be repeated, tiled or "
                      "pasted as a picture.")
        else:
            rline += (" PLACEMENT = repeated tile — the fabric continues "
                      "seamlessly across the whole region.")
        # 2026-12-10 16:0x 用户：不要再把“该画几条/周期多少”算给模型，
        # 这会把它绑死。SCALE 数值 + 小样已经是尺寸参考，条带节奏交给模型。

        if abs(rot) > 0.5:
            # 2026-12-10 17:2x 用户：图3 不再画黑色箭头，也不许 prompt 里引用箭头。
            # 方向只作为软参考（orientation reference），颜色/单元尺寸才是锁定的。
            _dir = "counter-clockwise" if rot < 0 else "clockwise"
            _baked_note = (" Figure 2 is already shown at this angle."
                           if _baked else "")
            rline += (f" FABRIC DIRECTION = {abs(rot):.1f}° {_dir} in SCREEN SPACE "
                      f"(0°=horizontal, 90°=vertical) — a SOFT orientation reference only: "
                      f"start the fabric's main grain near this angle, then let it wrap, "
                      f"foreshorten and deform naturally over the shoe's 3D form. Do not force "
                      f"every thread/strand perfectly axis-aligned to this angle."
                      f"{_baked_note}")
        else:
            rline += (" FABRIC DIRECTION = 0° — a SOFT screen-space horizontal reference only: "
                      "start the fabric's main grain near this angle, then let it wrap, "
                      "foreshorten and deform naturally over the shoe's 3D form. Do not force "
                      "every thread/strand perfectly horizontal.")
        lines.append(rline)
    return lines


INTENT_TWO_IMAGE_STRIPE_FUR_PROMPT = """Edit image 1 — the sneaker in the studio product photo — by
covering ONLY the marked region with the BANDED STRIPED fur shown in image 2.
The marked region can be ANY part the client selected — side upper, toe cap, quarter, heel
counter, padded collar or its lining. Cover exactly that region: do not move the fur to a
different panel and do not leave part of it in its original material.

[COVERAGE — NO UNTOUCHED ISLANDS]
Every pixel inside the outline must be the new striped fur — including the large smooth
quarter panel around the logo. No original smooth leather may remain visible inside the
outline. The gold logo is the only thing on top; the fur closes right up to its edge (no wide
untouched margin). The fur is fully opaque — no translucent tint of the original leather.
Outside the outline the white mesh toe cap, tongue, laces and midsole stay exactly as image 1.

[READ FIRST — three ways to fail this task]
1) A FLAT PANEL. If the striped area looks like a piece of striped fabric laid on the shoe, with a
clean border and printed bands, the result is WRONG. The stripes MUST be grown out of real 3D fur
strands, exactly like the surrounding pile, so the area reads as the SAME coat dyed in bands.
2) A CLEAN OUTLINE. Do not draw any thin white, cream, light or coloured line along the boundary of
the striped area, and do not leave a hard seam where it meets the neighbouring fur. The boundary
must be a broken fringe of individual hairs that intermingle with the neighbouring pile.
3) A PINSTRIPE HATCH. When the scale is small the bands get thin — they must STILL be bands of
whole hairs, not printed parallel lines. Never render the striped area as fine ruled hatching, a
woven-pinstripe sheet, or any area where the bands are thinner than a hair: if a band would be
narrower than about three hairs, give it three hairs' width of that colour instead of drawing a
line. Every band must show individual strands with tips, clump gaps and shading.
The NUMBERS block (SCALE / ROTATION) fixes the fabric's size and gives a soft orientation
reference; use them even if image 2 was shot at a different angle or scale. The angle is a
reference only — let the bands follow the shoe's curvature naturally.
Do NOT size the bands by eye against the NEIGHBOURING pile: when the rest of the shoe is already
covered in long fur, it is wrong to copy its clump size. The band cycle comes from the NUMBERS
only, and a band may be far narrower than one neighbouring clump — that is correct, not a mistake.

Image 1 = geometry and identity authority: keep the exact shoe silhouette, perspective, camera
angle, every stitch and seam, the outsole and midsole with their tread and grooves, all laces,
straps, eyelets, logos and hardware, the cast shadow and the studio background, all pixel-faithful.

Image 3 (when present) = the SAME frame as image 1 with a thin outline marking WHERE the panels
to be re-covered are. Use it only to locate those panels; the fur and its stripes are drawn fresh
from image 2's material properties onto image 1's geometry.

Image 2 = material authority for the STRIPE PATTERN and fur properties: the exact band colours
(fixed — never recolour), band width and spacing (fixed by SCALE), band order, plus pile length,
fibre thickness and tuft density. Its visible grain direction is a SOFT reference only — start
near that angle, then let the bands wrap, foreshorten and break over the shoe's 3D form; do not
force every band perfectly axis-aligned. If the NUMBERS block gives a ROTATION angle, treat that
as the orientation reference instead. Image 2 is a FLAT swatch photographed from above — it is a
reference sample, NOT a picture to paste. THE SINGLE MOST IMPORTANT RULE: never copy, paste,
project or tile image 2's flat pixels onto the shoe. Do NOT produce a hard-edged zebra rectangle
or a sticker-like colour block.

Instead, GROW the striped fur fresh as real three-dimensional strands. The stripes are made BY THE
HAIR: each band is a band of strands of one colour, grown in place, and where two bands meet the
boundary is a soft irregular line of intermingling hairs — NOT a razor-straight printed edge. The
Use the orientation reference above as a starting direction, then let the bands wrap,
compress, stretch and break naturally — just do not turn it into a flat decal.
Draw visible individual hairs with tapered tips, dark gaps between tufts, and a fine
irregular fur fringe along the panel edge. Strand thickness and pile character follow image 2;
the SCALE number is the size reference; build them on the shoe's 3D form, not as a copy. THE PILE MUST BREAK THE OUTLINE: along the marked
region's edge, individual hairs spill a few pixels past the outline into the neighbouring fur, seam
or sole edge exactly like real pile — a clean cut that stops dead on the outline is WRONG. Spill
onto the shoe only: no fibres on the laces, straps, logos or the far background.
Any lace, strap, eyelet or logo stays ON TOP with a correct contact shadow;
where the pile is long enough, it grows over and buries the stitch rows and panel seams: the stitching is mostly hidden
under the fur, only faintly suggested as shallow depressions, not crisp thread lying on top.
The striped pile stays continuous across internal seams as one unbroken coat (bands are NOT
broken or pressed apart at a seam); stitch positions stay unchanged, only covered by hair.

Absolutely no flat pasted swatch, no printed stripe texture, no tiled zebra, no paint-bucket fill,
no colour bleed. Judge success by one test: the stripes must READ AS FUR built from hairs, with
soft hairy band boundaries — never flat colour blocks with clean straight edges. Render as
photorealistic commercial product photography with the same sharpness as image 1."""

# 2026-12-07 针织提花 2 图直连 prompt（intent_two_image 链路，knit 分支专用）。
# 依据用户 Lovart 报告（Kate Spade 滑板鞋 + 米白立体肌理针织）的三类独有难点：
#   ① 宏观样布→鞋面尺度：图2 是微距特写，必须大幅缩小；给毫米数值 + 计数验证
#      （"5-8 rib columns across the side panel"）——模型对 mm 模糊，对计数敏感。
#   ② 同色系刺绣存活：白色角色 vs 米白针织同色，头号翻车点。主动空间层次
#      （ON TOP + 绣线 piercing + 低绒底 low-pile ground），不写被动「别碰」清单。
#   ③ 语义近邻锁定：粉色毛绒鞋带与针织在特征空间是近邻，必须正向说「它是 pile 不是 knit」。
# 同样完全不引用 Figure 编号 / mask，只送 2 张图。写通用规则，不写死具体鞋的角色名；
# 特定鞋的细节由 prompt_extra 补充。
INTENT_TWO_IMAGE_KNIT_PROMPT = """Edit image 1 — the sneaker in the studio product photo — by re-covering ONLY the marked region
shown in image 3 with the knitted textile in image 2.
The marked region can be ANY panel the client selected: the side upper, the toe cap, the quarter,
the heel counter, the padded collar or the collar lining. Wherever it is, that is the area to
cover — do not move the fabric to a "more natural" panel, and do not leave part of the marked
region in its original material.

[NUMBER PRIORITY] If a NUMBERS block specifies SCALE, that value is the FIXED authority for
motif size and OVERRIDES any "follow image 2 / unchanged / ONLY from image 2" wording below.
A ROTATION value is only a SOFT orientation reference — start near that direction, then let
the knit wrap and deform naturally over the shoe's 3D form; do not force every loop axis-aligned.
Image 2 supplies the FIXED colours, stitch type and proportions only.

Image 1 = geometry and identity authority: keep the exact shoe silhouette, proportion, camera
angle, every panel geometry and stitch line, the sole/cupsole with its embossing and grooves, all
laces, logos and hardware, the cast shadow and the studio background, all pixel-faithful —
everything except the marked region, which is the only area that changes.

Image 3 (when present) = the SAME frame as image 1 with a translucent tint over the region to be
re-covered — a LOCATION MARKER only: never copy its tint, never treat it as a second photo or a
finished result, and never extend the knit outside the marked region.

Image 2 = material authority for PROPERTIES ONLY: colour palette, motif and stitch geometry, loop
or cell size, wall and yarn thickness, density, relief depth and sheen. Read EVERY property off
image 2 and paint exactly that fabric — never substitute "a knit" from memory. If image 2 is a
single-colour mesh, the result is single-colour; if it carries two tones or stripes, both must
appear at the same ratio as image 2. Image 2 is a macro close-up: shrink the WHOLE motif uniformly
to real shoe size (the NUMBERS block gives that size) but never change its kind.

CRITICAL — FABRIC FIDELITY (do not redesign the fabric):
• the same motif as image 2 — same stitch or cell shape, same column/row rhythm, same count per
  unit, same wall thickness between openings;
• the same colours and the same contrast between them — never washed out to pale grey, never
  shifted to a colour that is not in image 2, never flattened into one solid tone;
• the same internal proportions (opening : wall, motif : gap) as image 2;
• if image 2 is an open-cell waffle / mesh / eyelet knit, the cells must read as REAL OPENINGS,
  with the dark interior or the lining visible through them and a lit rim on every cell wall —
  never a printed dot grid, never a flat bitmap;
• if image 2 is a rib or loop knit, the loops must be raised and pillowy with a soft recessed
  shadow between them.
Do NOT redraw the motif coarser, do NOT reduce it to a few bold stripes or a coarse grid, do NOT
invent extra rows or denser ribs than image 2 would give at this scale, do NOT tile it as a
repeating bitmap, and do NOT let it read as a pasted flat swatch.

KNIT / MESH STRUCTURE (this is real fabric, not a print):
The motif sits on the real 3D form: it follows the panel's curvature, foreshortens where the
surface turns away, compresses at the heel radius and the toe curve — it may compress, it may
never change its kind. Its direction follows the (soft) orientation reference but wraps and
deforms naturally over the shoe; do not force every row, rib and wale perfectly axis-aligned.
Openings sink and walls catch the light; keep the shadow inside every cell.
Where the fabric meets the boundary of the marked region, terminate it with a real cut fabric
edge — a slight rolled thickness and a thin contact shadow — following the original seam or panel
edge, never a clean stamped outline. Add only a thin layer: keep the exact silhouette, do not
inflate or round off the shape.

SURFACE OPTICS:
Remove the original panel's sheen and its mirror reflections. Knit is light-absorbing and matte —
broad soft tonal falloff, fine shadow in every opening, only a faint rim light on the raised yarn.
Keep the original lighting direction, quality and intensity unchanged.

EMBROIDERY / DECALS INSIDE THE MARKED REGION — MUST SURVIVE INTACT:
Any logo, embroidered patch or printed decal already inside the marked region keeps its exact
position, size, angle, colour saturation and count. Re-render it sitting ON TOP of the new fabric,
the fabric parting slightly along each stitch line — no fuzzy halo over its outlines, no melted
edges, no lost or warped shapes.

LOCKED ZONE — everything OUTSIDE the marked region stays pixel-faithful to image 1: the
sole/cupsole and its embossed lettering, the midsole grooves, every lace and its threading path,
eyelets and hardware, any padding outside the marked region, the background and the contact
shadow. If a lace, strap or trim is itself fuzzy pile, it is PILE, not knit: keep its pile and
never convert it into the knit.

Absolutely no fabric outside the marked region; no knit on the sole, the laces or the background;
no sticker-like flat overlay; no paint-bucket recolour; no oversized graphic blocks; no tiling
seams; no part of the marked region left in its original smooth material. Render as photorealistic
commercial product photography at the same sharpness and micro-contrast as image 1."""

# 图案替换专用：与「换布料」不同 —— 保留原鞋面的材质/织纹/光影，只把选区内的
# 印花/图案换掉。图案是平铺的平面印刷（不是一块新面料），不能把鞋面重做成另一种材质。
PATTERN_DIRECT_PROMPT = """[TASK: REPLACE THE PRINTED PATTERN IN THE MARKED WHITE AREAS — ONE PASS, IMAGE EDIT]
Figure 1 = ORIGINAL SHOE PHOTO. Use it as the guide for geometry, sole tread, stitching,
logos, laces, camera, background, lighting, AND for the ORIGINAL MATERIAL of each panel.
Figure 1 shows the panel as it is now; inside every white mask, replace whatever print or
colour is currently there with the target pattern — print it onto the existing surface.
Every region has a LAYOUT draft (flat pattern on neutral grey, showing only where/size/angle),
a PATTERN swatch (the clean artwork), and a MASK. The group_figures block labels each figure
explicitly; trust those labels. There is NO finished "reference answer" to copy.
{group_figures}

[WHAT "PATTERN" MEANS HERE]
The swatch is a FLAT decorative print — dots, stripes, checks, florals, geometric or
illustrative artwork. It is NOT a replacement material. Keep the shoe panel's existing
material exactly as Figure 1 shows it: the same leather grain / woven cells / mesh pores /
suede nap / rubber texture, the same seams, stitches, embossing, wrinkles, folds and
thickness. The new pattern sits ON that surface like a printed / coated graphic, following
the panel's curvature and its existing light and shadow.
Avoid turning the panel into a different fabric, adding pile/weave relief that is not in
Figure 1, or flattening the material into a plain colour block.

[TRANSPARENT ARTWORK RULE — applies when the swatch has no background]
If the swatch's background is transparent, the artwork is a DECAL, not a coating.
Print only the visible motif. Leave the area between and around motifs as the original
panel: no white fill, no grey fill, no tint, no outline, no drop shadow.
A filled rectangle or a coloured backdrop behind the motif is a failure.

[PRINT FIDELITY — the artwork must not collapse]
P1. Keep the artwork ITSELF intact: same motifs, same shapes, same count, same colours.
    Do NOT redraw, simplify, merge, smear, melt or invent motifs, and do not let the print
    collapse into noise, a flat colour field, or a machine grid that is not in the artwork.
P2. A print is thin ink on a 3D shoe, so geometric deformation is REQUIRED: the artwork
    bends, foreshortens and compresses with the panel's curvature, folds and seams. What is
    forbidden is changing the artwork's own design or adding extra, denser repeats in any
    sub-area; perspective foreshortening is allowed, a second tighter tiling is not.
P3. You are free to decide how the print wraps around the shoe. Follow Figure 1's real
    surface; do not copy the flat LAYOUT's lighting, grey background or sticker edge.

[EDGES — no cut, no gap, complete the print]
E1. Cover the WHOLE white mask, including its final 1–2 pixels. Do not leave a bare rim,
    a strip of original colour, uncovered patches, a white halo, a dark outline, a drop
    shadow or a sticker cut line.
E2. At the mask border, let the print continue/fade into the panel's own seam and contact
    shadow naturally. The transition must read as ink printed on the same panel, not as a
    pasted patch.
E3. Where two selected regions touch, continue the print across their shared boundary with
    no seam, step, gap, double line or colour jump. Both sides must look printed in one pass.

[HOW TO EXECUTE]
1. For each region, fill ONLY its WHITE mask pixels with that region's PATTERN swatch.
   Use its LAYOUT draft and the numeric placement order for motif count, size, phase and
   rotation, then map that flat draft onto Figure 1's real 3D surface. Keep BLACK pixels
   identical to Figure 1.
1b. The LAYOUT's motif count/size is the target; do NOT rescale to a "typical print" and
    do NOT copy the LAYOUT's flat sticker look. The 3D wrap and foreshortening are yours.
1c. KEEP ONE PRINT SCALE across the whole panel. A printed sheet bends with the surface,
    but each motif keeps the same pixel size from the toe box to the heel. Do NOT shrink,
    crowd, densify or start an extra mini-repeat near the toe, the panel edges or inside
    any sub-area; the only allowed change is gentle perspective foreshortening from the
    shoe's own curvature — never a second, tighter tiling anywhere.
2. Keep the panel's original material visible THROUGH the print: pores, grain, weave,
   stitching and embossing stay readable; the print darkens in creases and recesses and
   lightens where the studio light hits, exactly like Figure 1's surface.
2b. STRUCTURE STAYS CRISP. The print is thin ink ON TOP of the panel: panel seams, stitch
   rows, piping, topstitch, eyelets, embossing, folds and panel edges must stay as sharp
   and readable as in Figure 1. Do not blur, soften, merge, redraw or bury them under the
   artwork; where a seam crosses a motif, the seam line remains visible on top of the ink.
3. Preserve every highlight and shadow from Figure 1. The pattern takes the panel's light;
   do not relight, do not add a broad white sheen, do not paint a coloured halo.
4. Render the boundary naturally and completely: carry the pattern right up to the mask
   edge and into the panel's own seam / contact shadow. Avoid bare rims, uncovered strips,
   sticker outlines, halos or gaps. If the LAYOUT stops short of the mask edge, EXTEND the
   artwork to cover the remaining white area rather than leaving original colour exposed.
5. Multi-region isolation: each region uses ONLY its own pattern swatch; never copy one
   region's pattern into another, never average or swap them.
6. Same shoe, same camera, same pose. No second shoe, no collage, no new parts.

{hard_lock}

FINAL CHECK (silently): did every one of the {n_regions} regions receive its own pattern
inside the white mask, at the layout's motif count/size/rotation, while the artwork itself
stayed intact and the original material, stitching, seams and lighting stayed as Figure 1 —
with the whole mask covered, no bare rim or gap at any boundary, and every pixel outside the
mask unchanged?"""

# 2026-12-09 图案替换「新写法」（意图驱动）：沿用面料填充新写法的思路——
# 交给 AI 三样东西（原鞋 / 编辑区域 / 编辑区域填入的图案），其余交给 AI 生成，
# 并把五条硬限制写进提示词：① 按选区范围生成（四方连续铺满选区、单图按编辑位置）
# ② 按调整好的数值生成 ③ 按原鞋面料生成（针织仍针织、皮革仍皮革印花）
# ④ 覆盖生成（删掉原图案再生成新图案，循环图同理）⑤ 背景色系按原鞋面料材质生成。
# pattern_intent=false 可回退到上面的工程写法。
# 图案替换「新写法」= 从面料新写法 WEIGHT_DIRECT_PROMPT_INTENT 复制来的独立副本，
# 段落骨架照搬（TASK / REPLACE ZONE / LOCKED ZONE / FUSION / 绝对禁止 / 施工单 / FINAL CHECK），
# 但面料内容已全部删除换成印花内容；用户的五条硬约束嵌在对应段落里。
# 这是【图案专属】常量：运行时不引用任何 WEIGHT_DIRECT_PROMPT_*，与面料板块零耦合，
# 改这里不影响面料，改面料也不影响这里。
PATTERN_INTENT_PROMPT = """[TASK: RE-PRINT ONLY THE EDITED REGIONS — ONE PASS, 3D PHOTO EDIT]
Edit Figure 1 by RE-PRINTING only the regions shown to you. You are given exactly three things,
and the rest you generate yourself:
  (1) Figure 1 = the ORIGINAL shoe photo: strict authority for geometry, pose, camera, lighting,
      stitching, seams, every untouched part, AND the real material of each panel.
  (2) a marked EDITED REGION on the shoe (a mask / outline): WHERE to print, and nothing more.
  (3) the PATTERN filled into that region: WHAT to print — the artwork and its exact placement.
Everything else — how the ink bends over the surface, catches the light and fuses into the
material — is yours to render as one photoreal product photo. Never paste, project or tile any
flat reference image onto the shoe.

{group_figures}

REPLACE ZONE: the entire white mask area of the target figure, including EVERY stitched
sub-panel inside it — the toe box, the side quarters, the heel, and any panel divided by an
internal seam. An internal stitch line is a DETAIL TO KEEP, NOT a border that splits the
region: print on BOTH sides of every internal stitch. Only the mask's outer edge and the named
locked parts (mesh, laces, sole, eyelets, logo) define where the print stops. Do not leave any
part of the white area unprinted because a seam runs through it. The print's outer boundary
follows the sewn construction edge, not colour similarity.

[FIVE HARD CONSTRAINTS — obey all five for every region]

C1 SELECTION SCOPE. Generate the print STRICTLY within the marked region and cover its entire
   area. For a FOUR-WAY CONTINUOUS SEAMLESS REPEAT, tile it across the whole selection so the
   repeat fits the selection area: no gap, no bald patch, no extra partial tile spilling out.
   For a SINGLE-IMAGE pattern, generate it at the EDITED position shown in the layout — one
   motif, placed where the user placed it, not scattered and not tiled. Never print outside
   the region; every pixel outside stays identical to Figure 1.

C2 ADJUSTED VALUES. Reproduce the artwork at the EXACT values the user dialled in — scale,
   rotation, position and opacity from the placement order below and the layout figure. Do not
   resize to a "typical" print, do not straighten a rotation, do not recentre a shifted motif,
   do not change the opacity. The motif count, size and angle are the numbers given, not what
   you think looks better.

C3 ORIGINAL MATERIAL. Print ON the shoe's existing material as Figure 1 shows it — keep that
   material, do not replace it. If the edited region is a KNIT upper, the pattern is printed
   into real knitted fabric: yarn loops and ribs stay visible through the ink. If it is
   LEATHER, the pattern is printed into leather: grain, pores, wrinkles and sheen stay visible.
   Same for mesh, suede, canvas or rubber — the print is ink absorbed into that surface, not a
   new material and not a smooth plastic film. Never turn the panel into a different fabric and
   never add pile or weave that Figure 1 does not have.

C4 COVER-AND-ERASE. The chosen pattern must COVER the original print at that position: treat
   the shoe's old pattern there as DELETED — it must not show through, ghost, double up or tint
   the new artwork. Generate the fresh new pattern in its place, fully covering the old one.
   This applies to a seamless repeat too: the old print is gone under the new tiles, and the
   new repeat is the only pattern visible. No bare rim, halo, cut line or uncovered strip.

C5 BACKGROUND COLOUR. The pattern's background / negative space must be generated in the
   COLOUR FAMILY OF THE ORIGINAL SHOE MATERIAL — the base colour of that panel in Figure 1 —
   so the print reads as printed onto the material, not as a foreign-coloured sticker. For an
   opaque full-background repeat, blend its background toward that panel's own material colour.
   For a transparent artwork, leave the material itself visible between motifs: no added white,
   grey or tinted fill.

LOCKED ZONE (must remain unchanged, pixel-faithful to Figure 1): the shoe's silhouette,
proportion, perspective, camera angle and framing; the sole with its embossing, grooves and
tread; every part outside the white mask; the laces and their exact tying pattern; all metal
eyelets; any logo or decorative emblem; every existing stitch line, seam and needle-sewn
detail; the background, the cast shadow, and the original lighting direction and intensity.
Each of these is named again below in the fusion rules: a detail named three times
(locked / fusion / avoid) is a stable boundary; a detail named once tends to dissolve.

PRINT FUSION REQUIREMENTS: the ink must wrap the true 3D curvature of each panel — motif scale
reads larger and clearer on flat areas, and compresses, stretches and foreshortens naturally
across curves, heel radii and side bulges. Keep the motif at the exact scale, angle, position
and opacity from the layout and the placement order; never resize to a "typical" print and never
tile a single image. For a seamless repeat, respect the edited phase and scale — never snap the
grid into a regular lattice of your own. At every panel junction the stitch stays ON TOP of the
print and cuts it where it crosses — a seam is two edges with thickness, not a soft gradient.
Any logo or eyelet must sit ON TOP of the new print with correct contact shadow and unchanged
metal sparkle — give it an explicit layer position so it is not dissolved as a colour patch.
The print is ink absorbed into the panel's real surface, carrying that surface's grain/weave and
lighting — never a flat sticker or a smooth plastic film.

Absolutely no texture-tiling seams, no sticker-like flat overlay, no paint-bucket recolour, no
colour bleed onto the mesh, the laces, the sole, the background or the logo, no ghost of the old
print, no foreign-coloured background patch. Render as photorealistic commercial product
photography, with the same sharpness, micro-contrast and detail level as the source image.

{hard_lock}

FINAL CHECK (silently): for each of the {n_regions} regions — is the WHOLE white area printed,
including both sides of every internal seam (C1), at the exact edited values (C2), on the
ORIGINAL material with that material still visible through the ink (C3), with the old print
erased and fully covered (C4), and a background in the material's own colour (C5)? Are every
locked part — sole, laces, eyelets, logo, mesh, stitching, background — still as Figure 1?"""

# 色系替换专用：与面料替换「换布料」不同，这里只改颜色/渐变，材质纹理与结构必须原样保留。
# 逐组三图（TARGET 锚点 + COLOR CARD 色卡 + MASK）与权重直传一致，只换提示语义。
#
# 2026-12-01 重写：旧版只说「保留原有光影」，模型执行成了「把色卡平铺上去再轻轻压一层
# 明暗」，成片颜色对、但整块面一刀平。新版把换色拆成可执行的物理步骤：
#   照片 = 反照率 × 光照 + 镜面   —— 只换反照率，光照与镜面必须独立保留。
# 并按「五类材质」给出各自的染料表现（大类由施工单逐组指定，见 _color_build_order）。
COLOR_DIRECT_PROMPT = """[TASK: RECOLOUR THE MARKED WHITE AREAS — ONE PASS, IMAGE EDIT]
Figure 1 = ORIGINAL SHOE PHOTO. Use it as the guide for geometry, sole tread, stitching,
logos, laces, camera, background, AND for the existing light. Aim to replace the DIFFUSE COLOUR only.
Every region has THREE figures: a TARGET, a COLOUR CARD and a MASK. A flat colour patch pasted on
top, or a colour that ignores the panel's real light, is best avoided.
{group_figures}

[THE PHYSICS — a photo is albedo x light + specular]
P1. REPLACE ONE TERM. Swap the panel's diffuse albedo for the card colour; keep the light term
    and the specular term. Let the same light remain visible through the new colour: the
    side that faced the studio light stays the brightest surface in the frame, the side turning away
    stays darker, and creases, folds, seams, embossing and contact shadows keep their shading.
P2. SPECULAR IS NOT DYE. A highlight reflects the light source, so it need not take the dye: it
    stays near-white, keeps its shape, and has the sharpness appropriate to the material you judge
    below. Avoid tinting a highlight with the body colour (coloured specular reads as plastic) or
    painting a white haze over the panel.
P3. DYE CONCENTRATION. Dye is deeper and MORE saturated where it pools — creases, stitch grooves,
    perforations, mesh openings, seams, every recess — and lighter, less saturated where light hits.
    Let the new colour vary with the surface rather than one uniform value.
P4. DEPTH SURVIVES THE COLOUR. Every pore, grain, weave, emboss, perforation, stitch row and panel
    edge stays readable after recolouring, on light AND dark colours. A dark region can still read
    as a lit surface rather than a silhouette-shaped hole.
P5. SAME LIGHT, SAME SHOOT. Aim for a shoe manufactured in the requested colour
    and photographed in the SAME studio: same light direction, shadow depth and highlight positions.
    Avoid relighting, re-rendering or composing a new photo.

[MATERIAL — JUDGE FROM THE SELECTION, NOT FROM A LABEL]
No material name is given on purpose. For each region, read its MATERIAL REFERENCE figure: the
ORIGINAL UNCOLOURED pixels of THIS selected area, zoomed, outside dimmed grey. The region name is
not evidence. Decide the surface from what you see, then apply its response:
Leather grain: white tight highlight, dye deeper/saturated in creases.
PU film: hard bright even highlight, sharp creases, dead-even body.
Textile: no white highlight; dye in yarn valleys, thread crowns lighter.
Fur: broken glints only, dark clumps, light tips.
Rubber/EVA: broad soft tinted highlight, even matte body.
Use this judgement together with the exact colour.

[THINGS TO AVOID]
A. MASK FIGURES ARE INSTRUCTIONS, not content. White = where to recolour, black = keep as is.
   Output a clean product photo with no annotations, no border, no tinted frame.
B. NO FLAT OVERLAY. An even colour field that ignores the panel's own light and shadow, a colour
   that fills a stencil, a body colour that desaturates into pastel/grey, or a highlight that
   disappears — all best avoided.
C. MULTI-REGION ISOLATION. There are {n_regions} regions. Each has its OWN target,
   its OWN colour card and its OWN mask, listed as a triple. Work ONE triple at a time: the white
   area of mask N is for colour card N. Avoid averaging, swapping or bleeding cards between regions.
D. GEOMETRY AS A GUIDE. Every sole tread, lug, groove, embossed logo, stitch row, seam, eyelet, panel
   edge, thickness, bump and relief is best kept as drawn — this also applies when the recoloured region
   is the sole. Avoid new geometry, smoothing or re-carving.
E. Avoid relighting the shoe or re-rendering it. Use Figure 1's highlights, contact shadows,
   folds and ambient occlusion as the guide; the new colour sits ON that light.
F. Same shoe, same camera, same pose. Avoid a second shoe, collage, new parts or a sticker edge.

[HOW TO EXECUTE]
1. For each region, FIRST judge its surface from the MATERIAL REFERENCE figure; that decides the
   highlight, dye pooling and roughness for this region only. Then find its WHITE mask pixels (the
   white includes an extra ring outside your
   original selection — use that ring to blend the new colour into the neighbouring surfaces so no
   old-colour line survives; BLACK = keep as is). The TARGET figure shows WHICH colour (and which
   gradient direction / stop positions) belongs where, with a softened ring at its edge — it is a
   placement intent, not a pixel source; if it looks flat, treat that as something to fix rather
   than to copy. Recompute every recoloured pixel from the card's HUE/CHROMA modulated by Figure 1's own
   surface luminance at that exact pixel (P1 + P3), then add the specular back per that material.
2. SOLID card = one dye colour. LINEAR gradient card = the colour shifts along the card's direction
   and stops. RADIAL card = the colour radiates from centre to edge. In all three cases the surface
   light, shade and curvature stay visible through the new colour, and the gradient follows the
   panel's real form instead of lying flat across it.
3. Render the transition band at EVERY boundary: (a) region to untouched shoe, (b) region to
   adjacent region. Carry the new colour up to the line with a natural shading
   transition. Avoid bare rims, raw cuts, halos, gaps, leftover original colour strips or sticker outlines.
   Grey feather pixels at the mask edge still belong to the region.
4. Keep every BLACK pixel close to Figure 1.

{hard_lock}

FINAL CHECK: all {n_regions} regions use their OWN colour? material matches its REFERENCE, not its
name? original texture, stitches, logo and sole tread intact? highlights white, dye deeper in
creases, no flat fill, clean boundaries?"""

# 2026-12-01 精简版（约 1/3 长度）：R1~R7 覆盖了物理规则，但缺少 [THINGS TO AVOID]
# 的重复强调与 [HOW TO EXECUTE] 分步，实测色系替换发暗、凹处压得过狠显斑驳。
# 保留供 A/B，默认不用。
COLOR_DIRECT_PROMPT_COMPACT = """[TASK: RECOLOUR MARKED AREAS — ONE PASS]
Figure 1 = original shoe: geometry, sole tread, stitching, logos, laces, camera and studio light.
Change diffuse colour; keep Figure 1's lighting, shading and texture.
{group_figures}

[RULES]
R1 Swap the panel's albedo for its colour card; the same light stays visible: lit faces stay lit,
   folds, seams and contact shadows keep their shading. Specular stays near-white and keeps shape.
R2 Dye pools deeper in creases, stitch grooves, mesh openings and recesses; lit crowns are lighter.
   Pores, grain, weave, emboss and stitch rows stay readable on light and dark colours.
R3 Same shoe, camera, light direction, shadow depth and highlight positions as Figure 1.
R4 Each of the {n_regions} regions has its own target, card and mask. Work one triple at a time.
   White mask pixels = recolour (includes a blend ring outside the selection); black = keep.
R5 Colour card modes: SOLID = one dye colour; LINEAR = colour shifts along the card's direction
   and stops; RADIAL = colour radiates centre to edge. The gradient follows the panel's form.
R6 Judge each region's material from its MATERIAL REFERENCE figure: leather (tight white highlight,
   dye in creases), PU film (hard even highlight), textile (yarn valleys dyed, crowns lighter),
   fur (broken glints), rubber/EVA (broad soft highlight).
R7 At every boundary — region to shoe and region to region — carry the colour to the line with a
   natural shading transition. Grey feather pixels at the mask edge belong to the region.

{hard_lock}

OUTPUT: clean product photo. All {n_regions} regions use their own colour; material matches its
REFERENCE; original texture, stitches, logo and sole tread intact; highlights white, dye deeper
in creases, clean boundaries."""


ROOT = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(ROOT, "web")
# 上游分割接口：本地默认走内网直连；云端部署时用 UPSTREAM 环境变量覆盖为公网隧道地址。
# 例：export UPSTREAM="https://xxx.trycloudflare.com/api/shoes_material_seg_mask"
UPSTREAM = os.environ.get("UPSTREAM") or "http://192.168.2.21:18087/api/shoes_material_seg_mask"
# 公网隧道（trycloudflare 等）对大 POST body 不稳定（实测 >~200KB 返回 HTTP 554）。
# 走隧道时把送上游的 JPEG 压到该字节数以内（只降质量、不改尺寸，保证 mask 坐标 1:1）。
TUNNEL_BODY_LIMIT = 90 * 1024


def _is_tunnel_upstream():
    """是否经由公网隧道访问上游（本地内网直连时无需压缩画质）。"""
    return not UPSTREAM.startswith("http://192.168.") and not UPSTREAM.startswith("http://10.")


MAX_BODY = 64 * 1024 * 1024

# 生图失败日志：浏览器只能看到一句「生成失败」，真正的原因必须落盘才能复盘。
# 只写异常类型/消息/堆栈与请求元信息，绝不把 base64 图片写进日志。
GEN_ERROR_LOG = os.environ.get("FABRIC_GEN_LOG") or os.path.join(ROOT, "gen_errors.log")
# 单次生图的总时间预算（秒）：避免三端口×重试×300s 把浏览器挂死半小时。
GEN_BUDGET = float(os.environ.get("FABRIC_GEN_BUDGET") or 480)


# ---------------------------------------------------------------- 漏画度量
# 2026-12-04 实测：内网端点会「整块不画」——同一 prompt、同一张图，8 次请求里
# 6 次漏画 20%–57%，且逐次随机（f06 两次 4.2%、一次 54%），与端口、上游路径、
# prompt 长度都无关。漏掉的部分只能由 `_fill_uncovered` 平铺补齐，铺出来是死板
# 色块：**生成"成功"了，但画质不是 AI 给的**。所以生成侧要能量、能重发。
UNCOVERED_DIFF_THR = 10.0     # 与底图逐像素最大通道差 <10 视为「这块没动」（仅作诊断）
UNCOVERED_EXPECT_MIN = 12.0   # 目标色与底图差 <12 视为「本来就该保持原样」，不重试
UNCOVERED_SEP_MIN = 4.0       # 底图与目标的色度间距 <4（白→白这类）时，铺料口径不适用
UNPAINTED_THR = 0.95          # 「未铺率」>95%（即铺料 <5%）才认定 AI 真没画


def uncovered_rate(raw, base, mask, diff_thr: float = UNCOVERED_DIFF_THR) -> float:
    """选区内「AI 没动过」的像素占比。raw/base 必须同尺寸（调用方已归一）。

    判据是「与底图几乎无差异」，不是「彩度低」——2026-12-04 用 f06 验证过：
    好图上低彩像素占 8.4%、坏图 8.3%，彩度口径分不开两者；而差异口径下
    干净出片 <1%、漏画出片 40%+。
    """
    try:
        r = np.asarray(raw.convert("RGB") if hasattr(raw, "convert") else raw,
                       dtype=np.float32)
        b = np.asarray(base.convert("RGB") if hasattr(base, "convert") else base,
                       dtype=np.float32)
        if r.shape != b.shape or mask is None or not np.asarray(mask).any():
            return 0.0
        d = np.abs(r - b).max(axis=2)
        return float((d[np.asarray(mask, dtype=bool)] < diff_thr).mean())
    except Exception:                                          # noqa: BLE001
        return 0.0


def _median_rgb(im, mask=None) -> np.ndarray | None:
    try:
        a = np.asarray(im.convert("RGB"), dtype=np.float32)
        px = a[np.asarray(mask, dtype=bool)] if mask is not None and np.asarray(mask).any() \
            else a.reshape(-1, 3)
        return np.median(px, axis=0)
    except Exception:                                          # noqa: BLE001
        return None


def expects_color_change(base, mask, target_rgb) -> float:
    """目标色与底图的中心差（0–441）。用来区分「漏画」和「本来就该不变」。

    c18（白→白）、f07（白网布贴白网布）这类样本，整片不变化是**正确结果**，
    拿漏画率去卡它们只会白发请求。
    """
    if target_rgb is None:
        return 999.0
    b = _median_rgb(base, mask)
    if b is None:
        return 0.0
    return float(np.abs(np.asarray(target_rgb, np.float32) - b).mean())


def painted_fraction(raw, base, mask, target_rgb,
                     sep_min: float = UNCOVERED_SEP_MIN) -> tuple[float, float]:
    """选区内「颜色已被推向目标色」的像素占比（0–1）与底图↔目标的色度间距。

    返回 `(铺料比例, 色度间距)`。间距 < sep_min 说明目标色和底图本来就接近
    （白→白、黑→黑），这个口径不适用，调用方应回退。

    **为什么不能只靠 `uncovered_rate`**（2026-12-04 高倍目检 + 数值对测）：
    `|raw−base|<10` 把两件完全不同的事混成一件 ——
      ① AI 真的没画（f06 探活原片：miss 78.7% / 本函数 0.0%）；
      ② AI 画了主面板，但按 R1/R3/R6「保留结构线」的指令没动包边/缝线/装饰条
         （f01：大三角面板已是棕色荔枝纹，包边仍是原样，miss 39.7% / 本函数 15.2%）。
    两者 miss 都在 40% 上下，但性质完全相反。误判成①的后果不只是白等一次重发：
    整片平铺补齐会把 AI 保留下来的包边和走线一起抹掉，成片比原片更差。
    同一张 f06 正常出片是 85.8%，与「真没画」的 0.0% 之间没有重叠区。

    只比色度（a/b）、不比明度，是为了绕开已知的「AI 出片偏亮」
    （成片 167,120,89 vs swatch 138,100,78，明度差会把比较结果带偏）。
    """
    try:
        r = np.asarray(raw.convert("RGB") if hasattr(raw, "convert") else raw,
                       dtype=np.float32)
        b = np.asarray(base.convert("RGB") if hasattr(base, "convert") else base,
                       dtype=np.float32)
        m = np.asarray(mask, dtype=bool)
        if target_rgb is None or r.shape != b.shape or not m.any():
            return 0.0, 0.0
        t = np.asarray(target_rgb, dtype=np.float32).reshape(1, 1, 3)
        lab_r, lab_b = recompose.rgb_to_lab(r), recompose.rgb_to_lab(b)
        lab_t = recompose.rgb_to_lab(t)[0, 0]
        ab_b, ab_t = lab_b[..., 1:], lab_t[1:]
        d_b = np.linalg.norm(lab_r[..., 1:] - ab_b, axis=2)
        d_t = np.linalg.norm(lab_r[..., 1:] - ab_t, axis=2)
        sep = float(np.median(np.linalg.norm(ab_b[m] - ab_t, axis=1)))
        movable = np.linalg.norm(ab_b - ab_t, axis=2) > sep_min
        den = int((m & movable).sum())
        if den < 64:
            return 0.0, sep
        return float(((d_t < d_b) & m & movable).sum()) / den, sep
    except Exception:                                          # noqa: BLE001
        return 0.0, 0.0


# ---------------------------------------------------------------- 画错色判据
# 第二盲区：painted_fraction 只比「像不像目标色」，分不清「AI 没画」与
# 「AI 画了但画错色」。f03（白网布贴皮革区，AI 画成深灰网眼）被判铺料 1.0%，
# 补齐在这块叠白 → 灰网眼与白补丁交错成鳞片状，比不补更差（已目检）。
# 不比对目标色，只看 raw 相对 base 在选区内动了多少：
#   changed_frac > 50% 且 dE00_p90 >= 12 → 画错色，禁止平铺补齐。
# 全 9 组离线验证：只 f03 命中；f08（真没画 37.0%/6.12）不误伤。
# 阈值来源 reports/paint-change-probe/change.md（正负例各一，需增采样复核）。
WRONG_COLOR_CHANGED_MIN = 0.50
WRONG_COLOR_DE_P90_MIN = 12.0
# 判据检查的铺料上限：早期只在 _ai_blank（铺料<5%）时检查，但 2026-12-04
# 真实生图 f03 新样本 paint=5.74% / changed=96% / dE90=41.4 —— 明确画错色，
# 却被 5% 门控漏掉。放宽到 15% 做检查（不改主判据的补齐触发阈值）：
# 全 9 组核对无误伤 —— f01/f04 铺料 25–31% 不进检查；f05 铺料 10.9% 但
# changed 仅 41% 不命中；f08 真没画 changed 37% 不命中。
WRONG_COLOR_PAINT_MAX = 0.15


def painted_wrong_color(raw, base, mask,
                        changed_min: float = WRONG_COLOR_CHANGED_MIN,
                        de_p90_min: float = WRONG_COLOR_DE_P90_MIN
                        ) -> tuple[bool, dict]:
    """判「AI 画了但画错色」：raw 相对 base 大面积变化但颜色不在目标上。

    与 `painted_fraction` 分工：后者判「像不像目标」（决定是否补），本函数判
    「动没动过」（决定能不能补）。**必须在补齐前对 AI 原片调用** —— 补齐后
    的成片两组都变成高变化，判据会失效（f03 36.65 / f08 38.57）。

    返回 `(是否画错色, 诊断指标)`；任何异常一律返回 False，宁可走旧路径。
    """
    info = {"changed": 0.0, "de_p90": 0.0}
    try:
        if quality_metrics is None:
            return False, info
        r = np.asarray(raw.convert("RGB") if hasattr(raw, "convert") else raw,
                       dtype=np.float32)
        b = np.asarray(base.convert("RGB") if hasattr(base, "convert") else base,
                       dtype=np.float32)
        m = np.asarray(mask, dtype=bool)
        if r.shape != b.shape or not m.any() or r.shape[:2] != m.shape:
            return False, info
        changed = float((np.max(np.abs(r - b), axis=-1)[m] > 10).mean())
        de = quality_metrics.delta_e_2000(
            quality_metrics.rgb_to_lab(r)[m], quality_metrics.rgb_to_lab(b)[m])
        p90 = float(np.percentile(de, 90))
        info = {"changed": round(changed, 4), "de_p90": round(p90, 2)}
        return (changed >= changed_min and p90 >= de_p90_min), info
    except Exception:                                          # noqa: BLE001
        return False, info


def retry_decision(log, thr: float, max_tries: int,
                   stable_pp: float = 0.03) -> tuple[bool, str]:
    """要不要再发一次。返回 (继续?, 原因)。

    2026-12-04 实测两种漏画，必须分开对待：
      - **间歇型**：同一张 f06 这次 54%、下次 4.2% → 重发有效，值得等；
      - **确定型**：f01 连发 3 次都是 40.0%/40.5%/42.1% → 重发无效，
        只会让单组从 51 秒变成 178 秒。
    判据是「相邻两次漏画率几乎不变」：差 <3 个百分点就认作确定型，提前收手。
    """
    if not log:
        return True, "首次"
    if log[-1] <= thr:
        return False, "达标"
    if len(log) - 1 >= max_tries:
        return False, "次数用尽"
    if len(log) >= 2 and abs(log[-1] - log[-2]) < stable_pp:
        return False, "漏画稳定（确定型，重发无效）"
    return True, "重发"


def aspect_for_size(size) -> str:
    """按上传图的长宽比选生图画幅：细节特写（竖幅）不能再强制 1:1。"""
    try:
        return gen_api.pick_aspect_ratio(int(size[0]), int(size[1]))
    except Exception:                                          # noqa: BLE001
        return "1:1"


def fit_output_to_aspect(img: Image.Image, base_size) -> Image.Image:
    """把上游成片居中裁到与上传图相同的长宽比（不拉伸）。

    上游只支持标准画幅（如 9:16），细节图可能是 735:1240 这类任意比例；
    直接把 base 拉到输出尺寸会让选区整体变形，对比滑块里看起来「选区错了」。
    """
    ow, oh = img.size
    bw, bh = base_size
    if not ow or not oh or not bw or not bh:
        return img
    target, cur = bw / bh, ow / oh
    if abs(cur - target) < 0.004:
        return img
    if cur < target:                 # 成品偏瘦高：上下各裁掉一点
        nh = max(1, int(round(ow / target)))
        if nh >= oh:
            return img
        y = (oh - nh) // 2
        return img.crop((0, y, ow, y + nh))
    nw = max(1, int(round(oh * target)))   # 成品偏扁宽：左右各裁掉一点
    if nw >= ow:
        return img
    x = (ow - nw) // 2
    return img.crop((x, 0, x + nw, oh))


GEN_REQUEST_LOG = os.environ.get("FABRIC_REQUEST_LOG") or os.path.join(ROOT, "gen_requests.log")


def log_gen_request(result: str, t0: float, meta: dict | None = None):
    """
    每次 /api/generate 都记一行：结果 / 耗时 / 关键参数。
    包括「网络不可达」「缺底图」「客户端断连」这类不走异常、以前完全没痕迹的分支。
    有界：超过 2MB 只留最后 1000 行。
    """
    try:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        safe = {k: v for k, v in (meta or {}).items()
                if k not in ("base", "preview", "image", "fabric", "image_raw")}
        line = (f"{stamp}  {result:12s} {round(time.time() - t0, 1):7.1f}s  "
                + json.dumps(safe, ensure_ascii=False, default=str)[:800] + "\n")
        with open(GEN_REQUEST_LOG, "a", encoding="utf-8") as fp:
            fp.write(line)
        if os.path.getsize(GEN_REQUEST_LOG) > 2 * 1024 * 1024:
            with open(GEN_REQUEST_LOG, "r", encoding="utf-8", errors="replace") as fp:
                tail = fp.readlines()[-1000:]
            with open(GEN_REQUEST_LOG, "w", encoding="utf-8") as fp:
                fp.writelines(tail)
    except Exception:                                          # noqa: BLE001
        pass


def log_gen_error(stage: str, exc: BaseException, meta: dict | None = None):
    """把一次失败追加到日志文件（有界，最多 2000 行，防止无限增长）。"""
    try:
        stamp = time.strftime("%Y-%m-%d %H:%M:%S")
        bits = [f"\n===== {stamp}  {stage} =====",
                f"{type(exc).__name__}: {exc}"]
        if meta:
            safe = {k: v for k, v in meta.items()
                    if k not in ("base", "preview", "image", "fabric")}
            bits.append("meta: " + json.dumps(safe, ensure_ascii=False)[:1200])
        bits.append(traceback.format_exc()[-4000:])
        text = "\n".join(bits)
        with open(GEN_ERROR_LOG, "a", encoding="utf-8") as fp:
            fp.write(text)
        # 简易轮转：超过 4MB 时把旧内容截掉，只留最后 2000 行
        if os.path.getsize(GEN_ERROR_LOG) > 4 * 1024 * 1024:
            with open(GEN_ERROR_LOG, "r", encoding="utf-8", errors="replace") as fp:
                tail = fp.readlines()[-2000:]
            with open(GEN_ERROR_LOG, "w", encoding="utf-8") as fp:
                fp.writelines(tail)
    except Exception:                                          # noqa: BLE001
        pass


# 内网地址永远直连：开了 VPN / 系统代理时，urllib 默认会把 192.168.x.x 也塞进代理，
# 代理对内网 IP 一律回 403 Forbidden —— 这是「浏览器报 403、curl 却正常」的真因。
OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

MIME = {
    ".html": "text/html; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
}



def _resolve_model(base: str, quality: str | None) -> str:
    """
    把「基础模型 + 档位」拼成网关上的实际模型名。
    网关的 2K/4K 是独立的模型条目（nano-banana-pro → nano-banana-pro-2k），
    没有后缀的那个就是 1K。
    """
    b = re.sub(r"-(1k|2k|4k)$", "", (base or "nano-banana-pro").strip(), flags=re.I)
    q = (quality or GEN_QUALITY or "2k").lower().replace("K", "k")
    if q in ("1k", "1K", "", "none"):
        return b
    return f"{b}-{q}"


# ===== 新管线：mesh 材质 asset 缓存 =====
_MESH_ASSET_CACHE: dict = {}
_MESH_ASSET_MAX = 16


def _get_mesh_asset(fab: Image.Image, name: str = "", category: str = "") -> dict | None:
    """
    solidify.analyze 结果缓存：mesh group 多次命中时，重复分析会很耗时。
    非 mesh 或 solidify 不可用时返回 None（调用方退回旧路径）。
    """
    if not _NEW_PBR_OK:
        return None
    mt = fabric_material.resolve_material(fab, name=name, category=category)
    if mt["type"] != "mesh":
        return None
    try:
        h = hashlib.md5(fab.tobytes()[:2048] + (name + category).encode()).hexdigest()
        if h in _MESH_ASSET_CACHE:
            return _MESH_ASSET_CACHE[h]
        asset = solidify.analyze(fab, name)
        # 删掉不可 hash 的大数组（asset 里 hole/height 是大 ndarray，但 analyze 返回后
        # 我们马上把它存成缓存，这些数组会被 pickle 到内存——保留就好，别复制）
        _MESH_ASSET_CACHE[h] = asset
        # 简单 LRU：超上限删最旧
        if len(_MESH_ASSET_CACHE) > _MESH_ASSET_MAX:
            oldest = next(iter(_MESH_ASSET_CACHE))
            del _MESH_ASSET_CACHE[oldest]
        return asset
    except Exception as e:
        sys.stderr.write(f"  solidify 失败(回退): {e}\n")
        return None


def _render_mesh_struct(base: Image.Image, asset: dict, polys,
                       scale=None, ox=None, oy=None, rot=0.0):
    """
    pbr_render.render_structure 的薄封装。返回 (struct_img, info, solid_image)
    或 None（失败回退）。

    孔尺寸自适应：不再硬编码 target_pitch=11 / min_hole_px=2.2，
    交给 pbr_render 内部按 asset.pitch 分类决定（大孔/中孔/小孔），
    保持面料自身视觉特征。
    """
    if not _NEW_PBR_OK:
        return None
    try:
        struct_img, info = pbr_render.render_structure(
            base, asset, polys,
            scale=scale, ox=ox, oy=oy, rot=rot,
            render_scale=2.0,
            hole_depth=0.9,
        )
        if not info.get("ok"):
            return None
        return struct_img, info, info.get("solid_image")
    except Exception as e:
        sys.stderr.write(f"  pbr_render 失败(回退): {e}\n")
        return None


# ============================================================
#  区域硬约束：五步法第 1 步选的区域，在第 5 步生图时必须严格遵守
#  —— 区域外 100% 保持原图，区域内才是面料替换结果
# ============================================================

def _collect_all_polys(groups: list) -> list:
    """收集所有 group 的多边形（前端选的区域）。"""
    polys = []
    for g in groups:
        for p in (g.get("polys") or []):
            if isinstance(p, (list, tuple)) and len(p) >= 3:
                polys.append(p)
    return polys


def _total_region_mask(groups: list, W: int, H: int) -> np.ndarray:
    """
    把所有 group 的选区合成一张总 mask（区域内=1，区域外=0）。

    优先级：group 带像素掩膜（结构精炼产出的 `mask`）就用掩膜，**不再叠加它的 polys**。
    因为 polys 只保留外轮廓，凹口（鞋带区）和孔洞在光栅化时会被填平 ——
    两者一起取并集等于把多边形的误差重新灌回来，面料就会画到选区外面。
    """
    m = np.zeros((H, W), dtype=bool)
    for g in groups:
        mk = g.get("mask")
        if mk is not None:
            mk = np.asarray(mk)
            if mk.shape != (H, W):
                mk = np.asarray(Image.fromarray((mk.astype(np.uint8) * 255))
                                .resize((W, H), Image.NEAREST)) > 127
            m |= mk.astype(bool)
            continue
        polys = [p for p in (g.get("polys") or [])
                 if isinstance(p, (list, tuple)) and len(p) >= 3]
        if polys:
            m |= render_local._rasterize(polys, W, H)
    return m


def _period_on_shoe(rgb: np.ndarray, mask: np.ndarray) -> float | None:
    """
    量「鞋面上这块面料」的实际织物周期（像素），用于自动对花。

    与小样周期不同：鞋面上的织物被透视与曲面压过，周期和 1:1 平铺的小样
    往往差 1.5~3 倍。差得越多，回注出来的织纹越像「贴了一块比鞋面粗的布」，
    这就是用户说的「平铺贴图感」。这里只量选区 bbox，且把选区外像素填成
    选区内均值，避免轮廓/拼缝的低频结构把自相关峰带偏。
    """
    try:
        m = np.asarray(mask, dtype=bool)
        if not m.any():
            return None
        ys, xs = np.nonzero(m)
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        if (y1 - y0) < 48 or (x1 - x0) < 48:
            return None
        crop = np.asarray(rgb, dtype=np.float32)[y0:y1, x0:x1]
        sub = m[y0:y1, x0:x1]
        if crop.ndim == 3:
            gray = crop.mean(axis=2)
        else:
            gray = crop
        if sub.sum() < 400:
            return None
        fill = float(gray[sub].mean())
        gray = np.where(sub, gray, fill)
        # 只留选区内接缝，避免外圈硬边：向内收 2px 不必要，自相关对单条边不敏感
        return _motif_period(gray)
    except Exception:                                    # noqa: BLE001
        return None


def _apply_bright(fab: Image.Image, k) -> Image.Image:
    """
    网页「明暗」：只改面料自身的亮度（不透明度恒为 100% 覆盖）。

    语义（用户口径）：明暗 = 选中的那块面料自己变亮 / 变暗，不是让原鞋面透出来。
    k 为亮度系数，1.0 = 原色、<1 压暗、>1 提亮；只作用在面料像素上，
    alpha（网眼孔洞）原样保留，所以孔里看到的东西不会被一起提亮。
    """
    try:
        k = float(k)
    except (TypeError, ValueError):
        return fab
    if k != k or abs(k - 1.0) < 0.003:      # NaN / 默认值：原图直出
        return fab
    k = max(0.0, min(3.0, k))
    try:
        return ImageEnhance.Brightness(fab).enhance(k)
    except Exception:
        return fab


def _freeze_outside_region(img: Image.Image, base: Image.Image,
                           groups: list) -> Image.Image:
    """
    把 img 区域外的像素强制设为 base（原图）。
    用途：送给模型的图2（composite）在区域外必须和图1（base）100% 一致，
    这样模型对比两张图时能清楚看到「只有这个区域变了」，不会在区域外乱改。
    """
    if not groups:
        return img
    W, H = base.size
    if img.size != (W, H):
        img = img.resize((W, H), Image.LANCZOS)
    mask = _total_region_mask(groups, W, H)
    if not mask.any():
        return img
    a = np.asarray(img).astype(np.float32)
    b = np.asarray(base.convert("RGB")).astype(np.float32)
    # 区域内边缘 1px 柔化，避免硬切
    from PIL import ImageFilter
    m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8))
                   .filter(ImageFilter.GaussianBlur(0.8))).astype(np.float32) / 255.0
    m = np.clip(m, 0, 1)[..., None]
    out = b * (1 - m) + a * m
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _reimpose_structure(img: Image.Image, base: Image.Image, groups: list,
                        amount: float = 0.55, sigma: float = 3.0,
                        keep_pct: float = 88.0,
                        fur_amount_scale: float = 0.12,
                        chroma_guard: bool = True) -> Image.Image:
    """
    把**原图的结构性明暗**（拼缝 / 缝线 / 包边转折 / 褶皱 / 曲面明暗）重新压回选区内。

    为什么需要：模型重绘会把选区内的一切压平成一整块图案 —— 原鞋的缝线、拼缝、
    曲面转折全被盖掉，看着就是"一张图贴上去"。但结构线正是 3D 感与真实感的来源。

    做法：只取原图**强边缘**处的局部明暗差（detail = luma − blur(luma)），
    按 amount 乘回结果的亮度。细纹理（网眼、织纹）达不到阈值，不会被带回来，
    所以面料的花型/颜色仍是新的；回来的只是这双鞋本身的结构起伏。

    2026-12-02：绒毛/短毛组必须大幅降权（默认 0.12，前版 0.25 仍留黑纹，
    用户明确要「柔化压淡」）。毛绒表面会被原图的强边缘（蓝色 logo 面板描边、
    包边黑线）乘回一圈黑纹 —— 用户看到的「绒毛内部黑纹」。绒毛本身靠毛簇明暗
    表现体积，不该继承底鞋的硬结构线。逐组用自己的 mask 与 amount，皮革/网眼组
    仍用原 amount。请求可用 fur_reimpose_scale 覆盖。
    """
    if not groups or amount <= 0:
        return img
    # 逐组判定绒毛：命中则对该组用降权后的 amount，逐组独立回压。
    try:
        from PIL import ImageFilter as _IF

        def _is_fur(g: dict) -> bool:
            name = (g.get("mat_name") or g.get("name") or "").lower()
            cat = (g.get("mat_category") or "").lower()
            blob = name + " " + cat
            keys = ("fur", "毛", "绒", "plush", "sherpa", "shearling",
                    "pile", "fleece", "羊毛", "长毛", "短毛")
            return any(k in blob for k in keys)

        any_fur = (fur_amount_scale > 0 and any(_is_fur(g) for g in groups))
        if any_fur:
            # 逐组处理：绒毛组降权，其余组保持原 amount。
            work = img
            for g in groups:
                ga = amount * fur_amount_scale if _is_fur(g) else amount
                if ga <= 0:
                    continue
                work = _reimpose_structure(
                    work, base, [g], amount=ga, sigma=sigma,
                    keep_pct=keep_pct, fur_amount_scale=0.0,  # 防递归
                    chroma_guard=chroma_guard)
            return work
    except Exception:                                    # noqa: BLE001
        pass  # 判定失败退回原来的整体回压
    W, H = base.size
    OW, OH = img.size
    b = base.convert("RGB")
    if (OW, OH) != (W, H):
        b = b.resize((OW, OH), Image.LANCZOS)
        sx, sy = OW / W, OH / H
        groups = [dict(g, polys=[[(x * sx, y * sy) for (x, y) in p]
                                 for p in (g.get("polys") or [])]) for g in groups]
    mask = _total_region_mask(groups, OW, OH)
    if not mask.any():
        return img

    gray = np.asarray(b.convert("L")).astype(np.float32)
    from PIL import ImageFilter as _IF
    smooth = np.asarray(Image.fromarray(gray.astype(np.uint8))
                        .filter(_IF.GaussianBlur(max(0.8, sigma)))).astype(np.float32)
    detail = gray - smooth                    # 正=凸起高光，负=凹缝/阴影
    absd = np.abs(detail)
    inside = absd[mask]
    if inside.size == 0:
        return img
    thr = float(np.percentile(inside, float(keep_pct)))
    thr = max(3.0, thr)                       # 太弱的不算结构，避免带回织纹
    # 软阈值：thr 以上线性增强到 1，以下渐隐
    w = np.clip((absd - thr * 0.6) / max(1e-3, thr * 0.9), 0, 1)

    # 2026-12-02：色块边界门控 —— 只回压「同色结构线」（缝线/褶皱/拼缝），
    # 不回压原图的高对比**色块边界**（蓝色 logo 描边、白 K 字边）。这些色块
    # 边界在 LAB 的 a/b 通道有明显跳变，而真正的缝线/褶皱几乎只动 L。
    # 绒毛盖过去后，若把 logo 描边也乘回来，就是用户看到的「绒毛内部黑纹」。
    # 开关 reimpose_chroma_guard=False 可退回旧行为（连色块边界一起回压）。
    try:
        if chroma_guard:
            lab_b = recompose.rgb_to_lab(np.asarray(b).astype(np.float32))
            # a/b 通道的局部梯度幅值 = 色度边缘强度
            ga_y, ga_x = np.gradient(lab_b[..., 1])
            gb_y, gb_x = np.gradient(lab_b[..., 2])
            chroma_edge = np.hypot(ga_x + gb_x, ga_y + gb_y)
            cs = np.asarray(Image.fromarray(
                np.clip(chroma_edge, 0, 255).astype(np.uint8))
                .filter(_IF.GaussianBlur(1.2))).astype(np.float32)
            cthr = float(np.percentile(cs[mask], 85)) if mask.any() else 0.0
            cthr = max(2.0, cthr)
            # 色度边缘越强，回压权重越低（1→0）
            chroma_gate = 1.0 - np.clip((cs - cthr * 0.5) / max(1e-3, cthr), 0, 1)
            w = w * chroma_gate
    except Exception:                          # noqa: BLE001
        pass

    # 亮度比值（相对局部均值）→ 乘回结果，保持色相不变
    ratio = np.clip(1.0 + float(amount) * w * (detail / np.maximum(smooth, 1.0)),
                    0.55, 1.8)
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    out = a * ratio[..., None]

    # 只在选区内生效，边缘 1px 羽化
    m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8))
                   .filter(_IF.GaussianBlur(0.9))).astype(np.float32) / 255.0
    m = np.clip(m, 0, 1)[..., None]
    out = a * (1 - m) + out * m
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _verify_region_lock(img: Image.Image, base: Image.Image,
                        groups: list, tol: float = 3.0,
                        mask_override: np.ndarray | None = None) -> dict:
    """
    验证区域外像素是否 = 原图（容差 tol 灰度值）。
    返回 {outside_changed_px, outside_max_diff, outside_mean_diff}。
    同时把区域外强制回贴原图（零容差硬约束），返回修正后的图。

    mask_override：外扩场景下传入扩后的总 mask（原图尺寸）。验证与回贴的
    「区域外」必须与送 AI 的外扩 mask 一致，否则缓冲圈里的过渡会被贴掉。
    """
    out_W, out_H = img.size
    W, H = base.size
    # 2K/4K：保持 img 高分辨率，把 base 升采样 + polys 缩放后再比对
    if (out_W, out_H) != (W, H):
        sx, sy = out_W / W, out_H / H
        base = base.resize((out_W, out_H), Image.LANCZOS)
        groups_hd = [dict(g, polys=[[(x * sx, y * sy) for (x, y) in p]
                                    for p in (g.get("polys") or [])])
                     for g in groups]
        W, H = out_W, out_H
    else:
        groups_hd = groups
    if mask_override is not None:
        # 扩后 mask 是原图尺寸；输出更大时同步放大（最近邻，不引入灰边）。
        if mask_override.shape != (H, W):
            mask = np.asarray(Image.fromarray(
                (mask_override.astype(np.uint8) * 255))
                .resize((W, H), Image.NEAREST)) > 127
        else:
            mask = mask_override.astype(bool)
    else:
        mask = _total_region_mask(groups_hd, W, H)
    outside = ~mask
    if not outside.any():
        return {"img": img, "outside_changed_px": 0, "outside_max_diff": 0.0,
                "outside_mean_diff": 0.0}
    a = np.asarray(img).astype(np.float32)
    b = np.asarray(base.convert("RGB")).astype(np.float32)
    diff = np.abs(a - b).max(axis=2)
    changed = diff[outside] > tol
    stats = {
        "outside_changed_px": int(changed.sum()),
        "outside_max_diff": float(diff[outside].max()) if outside.any() else 0.0,
        "outside_mean_diff": float(diff[outside].mean()) if outside.any() else 0.0,
    }
    # 区域外强制回贴原图（1px 羽化过渡，避免硬切）
    if stats["outside_changed_px"] > 0:
        from PIL import ImageFilter
        m = np.asarray(Image.fromarray((mask * 255).astype(np.uint8))
                       .filter(ImageFilter.GaussianBlur(1.0))).astype(np.float32) / 255.0
        m = np.clip(m, 0, 1)[..., None]
        a = b * (1 - m) + a * m
        img = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    stats["img"] = img
    return stats


def _hard_freeze_outside(img: Image.Image, base: Image.Image,
                         groups: list, feather: int = 2,
                         mask_override: np.ndarray | None = None) -> Image.Image:
    """区域外严格回贴原图，只在选区边界内侧 feather 像素内羽化。

    _verify_region_lock 用 blur(mask) 当权重，mask 外侧 m 衰减不为 0，
    会残留少量 AI 像素（实测 4800+px 在边界 3px 外）。直传纹理锁定要求
    「区域外一像素不改」，所以这里再收一道：选区外一律 = 原图，只有边界
   内侧 feather 像素保留混合，视觉上仍无硬切。

    mask_override：外扩场景下传入扩后的总 mask，让冻结边界与送 AI 的
    外扩 mask 一致；否则 AI 在缓冲圈里做的过渡会被原图盖掉。
    """
    W, H = base.size
    if img.size != (W, H):
        # 曾经这里直接 return img —— 上游给 2K 而原图是 735×1240 时尺寸不等，
        # 区域锁就被静默跳过，整张图交给 AI 重绘（表现出「没按选区生成 /
        # 丢掉真实照片锐度 / 像平铺图」）。统一降到原图坐标系再冻结：
        # 降采样是无损保真方向（超采样），而原图像素保持一像素不改。
        try:
            img = img.resize((W, H), Image.LANCZOS)
        except Exception:                                # noqa: BLE001
            return img
    mask = (mask_override if mask_override is not None
            else _total_region_mask(groups, W, H))
    if not mask.any():
        return base.copy()
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    b = np.asarray(base.convert("RGB")).astype(np.float32)
    # 2026-12-09 修复：旧实现是「先把边界 feather 像素整条换成原图，再在带内
    # 混 50% 原图」—— 而那里 a 已经等于 b，混合等于没混，实际效果是**硬切**在
    # 选区边界内 feather 像素处，用户看到的就是"边缘没有柔和羽化/像贴纸"。
    # 现在改成真正的余弦羽化：alpha 在边界为 0、向内 feather 像素升到 1，
    # 区域内是 AI、区域外严格等于原图，过渡带连续无台阶。
    feather = max(0, int(feather))
    alpha = mask_ops.feather_alpha_inside((mask.astype(np.uint8) * 255), feather)
    al = alpha[..., None]
    res = a * al + b * (1.0 - al)
    keep = alpha <= 0.0
    if keep.any():
        res[keep] = b[keep]                  # 区域外一像素不动
    return Image.fromarray(np.clip(res, 0, 255).astype(np.uint8))


def _edit_mask_image(W: int, H: int, groups: list,
                     occl: np.ndarray | None = None) -> Image.Image:
    """
    黑白 mask：白=选区（允许精修），黑=冻结。0.8px 羽化让边界自然。

    occl（遮挡结构：鞋带/扣件/织带/内衬）会从白区里挖掉 —— 让模型明确知道
    「这些像素不属于你要换的面料」，不要往鞋带上刷布料。
    """
    mask = _total_region_mask(groups, W, H)
    if occl is not None and occl.shape == mask.shape:
        mask = mask & ~occl
    a = np.where(mask, 255, 0).astype(np.uint8)
    im = Image.fromarray(a, mode="L")
    try:
        from PIL import ImageFilter as _IF
        im = im.filter(_IF.GaussianBlur(0.8))
    except Exception:
        pass
    return im.convert("RGB")


def _region_id_image(base: Image.Image, groups: list) -> tuple[Image.Image, list[str]] | None:
    """分区色块图：每个选区一个纯色，用来告诉模型「哪里是 A 区、哪里是 B 区」。

    黑白 mask 把所有组并成一片白，模型看不出相邻选区之间的分界线；而用户要求
    相邻选区交界处、不同材质交界处也要渲染。这张图让每块选区有唯一颜色，
    提示词再把颜色→面料一一绑定，模型才知道边界在哪、两边各该是什么材质。

    只有 ≥2 组且各自 mask 有效时才有意义；否则返回 None（不多送图）。
    """
    if len(groups) < 2:
        return None
    W, H = base.size
    palette = [(255, 0, 0), (0, 220, 0), (0, 80, 255), (255, 200, 0),
               (220, 0, 220), (0, 220, 220), (255, 128, 0), (128, 0, 255)]
    # 超过 8 组时不能用 % 循环 —— 第 9 组会和红区同色，模型必然串味。
    # 用黄金角在色环上取色，保证每组颜色唯一且互相区分。
    if len(groups) > len(palette):
        import colorsys
        for i in range(len(palette), len(groups)):
            h = (((i - 8) * 0.61803398875) + 0.05) % 1.0
            r, g, b = colorsys.hsv_to_rgb(h, 0.82, 0.95)
            palette.append((int(r * 255), int(g * 255), int(b * 255)))
    arr = np.zeros((H, W, 3), dtype=np.uint8)
    colored = []
    for i, g in enumerate(groups):
        gm, area, _ = _group_mask(base, g)
        # 一组选区失效不能再把整张分区图作废（那样多组颜色绑定全丢）。
        # 跳过它，剩下的组照常有唯一颜色；colored 里保留原组下标避免错位。
        if gm is None or area < 8:
            sys.stderr.write(
                f"  [分区图] 第 {i + 1} 组 {g.get('name') or 'material'} 选区无效，跳过着色\n")
            continue
        color = palette[i]
        arr[gm] = color
        colored.append((g.get("name") or f"region {i + 1}",
                        f"RGB{color}", i))
    if len(colored) < 2:
        return None
    return Image.fromarray(arr, mode="RGB"), colored


def _per_group_anchor(base: Image.Image, preview: Image.Image | None,
                      gm: np.ndarray, egm: np.ndarray | None = None,
                      ring_px: int = 0) -> Image.Image:
    """逐组视觉锚点：这一组 mask 内换成前端预览（已按真实 scale 铺好），圈外原图。

    多组时整体预览会把几款面料混在一张图里，模型无法判断哪块归哪组。
    这里拆成「一组一张」，和该组的小样、独立 mask 紧挨着送，配对 unambiguous。

    2026-12-02：新增扩圈渐隐。旧版只在原始 gm 内贴预览、边界一刀切，模型照抄
    锚点就在边上留下硬线；现在圈内把预览按距离渐隐回原图，模型看到的就是
    「面料延伸到缝线里、自然淡出」的过渡，成片不再有贴纸边。前端预览本身是
    按用户 scale/rot/offset 渲染的，所以照抄锚点 = scale 严格执行。
    """
    from PIL import ImageFilter as _IF
    base_arr = np.asarray(base.convert("RGB")).astype(np.float32)
    out = base_arr.copy()
    if preview is None or gm is None or not gm.any():
        return Image.fromarray(np.uint8(np.clip(out, 0, 255)), mode="RGB")
    p = preview.convert("RGB")
    if p.size != base.size:
        p = p.resize(base.size, Image.LANCZOS)
    pv = np.asarray(p).astype(np.float32)
    out[gm] = pv[gm]
    ring = (egm & ~gm) if (egm is not None and ring_px > 0) else None
    if ring is not None and ring.any():
        m = Image.fromarray((gm.astype(np.uint8) * 255)).filter(
            _IF.GaussianBlur(max(1.0, float(ring_px) * 0.65)))
        a = np.asarray(m).astype(np.float32) / 255.0
        w = np.clip((a - 0.01) / 0.99, 0, 1) ** 0.7 * 0.95
        w[~ring] = 0.0
        out[ring] = pv[ring] * w[ring, None] + base_arr[ring] * (1 - w[ring, None])
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)), mode="RGB")


def _pattern_anchor_image(base: Image.Image, groups: list, req: dict):
    """图案替换：用确定性渲染生成「渲染源」，替代前端 canvas 平铺图。

    2026-12-08 起它不再作为「参考答案 / TARGET」送给 AI（用户口径：让 AI
    自己往鞋面上印），只用于两件事：漏画补齐的 fill_src、motif 精确合成。

    为什么不让前端给：
      ① 语义不同。前端 drawTiled 的 ox/oy 是绝对像素、缩放是「图案宽×倍数」、
         旋转绕图案左上角；引擎是 bbox 比例、旋转绕中心。直传会静默错位
         （实测 rot=0 偏 185px，rot=18° 偏 108px）。
      ② 体积。一张 2048² PNG base64 让请求体多 8.2MB。
      ③ 质感。前端预览是平面贴图；引擎把图案当反照率乘回原图的 shading /
         edge_ao，缝线、叠压边的接触阴影、皮革粒纹全部保留（构造带细节
         与原图相关 0.58、幅度 1.21 倍），锚点自带的立体感更接近成片。

    groups 必须是「已经过选区对位/扩边」的最终版本，否则 bbox 变了，
    图案落点会跟着漂几像素。

    返回 None 表示引擎不可用或渲染无变化。2026-12-08 起图案页不再把它当
    「参考答案」送模型，它只服务两件事：漏画补齐的 fill_src、motif 精确合成。
    """
    if not _PATTERN_ENGINE or pattern_render is None or pattern_bridge is None:
        return None
    t0 = time.perf_counter()
    try:
        raw_groups = req.get("groups") or []
        gs = pattern_bridge.merge_raw_group_fields(groups, raw_groups)
        eg = pattern_bridge.engine_groups_from_request(gs, base.size)
        if not eg:
            sys.stderr.write("  [图案锚点] 没有可渲染的选区（mask/polys 均空），按无锚点处理\n")
            return None
        # 锚点必须全分辨率：送模型的是「照抄基准」，降采样后再放大等于先糊一遍。
        # return_masks=True：同时拿到 motif 级 eff_mask，回写到原始 groups 供成片精确合成。
        im, eff_masks = pattern_render.render_pattern_regions(
            base_img=base, groups=eg, max_side=None, use_cache=True,
            return_masks=True)
        for _eg, _m in zip(eg, eff_masks):
            _si = _eg.get("_src_idx")
            if isinstance(_si, int) and 0 <= _si < len(groups):
                groups[_si]["_eff_mask"] = _m
        # 无变化保护：选区为空或图案与底色同色时，别把「等于原图」的图当补齐源，
        # 否则补丁等于没补，还会让日志误报「已补齐」。
        a = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32)
        b = np.asarray(base.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32)
        if float(np.abs(a - b).mean()) < 0.8:
            sys.stderr.write("  [图案锚点] 渲染结果与原图几乎一致，按无锚点处理（跳过补齐）\n")
            return None
        sys.stderr.write(
            f"  [图案锚点] 服务端确定性渲染 {len(eg)} 组，{im.width}×{im.height}，"
            f"{int(round((time.perf_counter() - t0) * 1000))}ms\n")
        return im
    except Exception as e:                                     # noqa: BLE001
        sys.stderr.write(f"  [图案锚点] 渲染失败，按无锚点处理：{type(e).__name__}: {e}\n")
        return None


def _pattern_layout_image(base: Image.Image, group: dict, gm: np.ndarray):
    """图案页「平面布局草案」：只画图案，不画鞋。

    与旧的 TARGET 锚点的区别（这是用户 2026-12-08 的明确口径）：
      - 旧锚点 = 图案已经印在原鞋上的成片近似。模型会照抄这张平面成品，
        把原鞋的拼缝/走线/材质一起画糊，还会把平面贴纸感带进成片。
      - 新布局 = 中性灰底 + 图案按用户 scale/rot/位置排好，只给「印多大、
        什么角度、落在哪」，不给鞋面光影和最终质感。AI 自己往 3D 鞋面上映射。

    gm 用用户原始选区（不是外扩圈）：布局图只表达「印在哪」，边界融合交给
    mask 与成片后处理，避免布局图自己长出一圈过渡带被模型照抄。

    返回 None 表示引擎不可用/图案解码失败，调用方按「无布局图」继续。
    """
    if not _PATTERN_ENGINE or pattern_render is None or pattern_bridge is None:
        return None
    try:
        H, W = base.size[1], base.size[0]
        bbox = pattern_bridge.mask_bbox(gm)
        if bbox is None:
            return None
        src = (group.get("pattern") or group.get("pattern_image")
               or group.get("fabric"))
        if not src:
            return None
        spec = dict(group.get("pattern_spec") or {})
        if not spec:
            spec = pattern_bridge.spec_from_frontend(group, bbox, base.size)
        # 透明图元强制 single：只画不透明母题，不把透明区铺成底色。
        if group.get("_pat_single"):
            spec["tile_mode"] = "single"
        pat_rgba, has_alpha = pattern_render._decode_pattern_rgba(src)
        # 计算窗口直接用 bbox：布局图只需要 bbox 内的图案，不需要鞋面 padding。
        pat_rgb, pat_a = pattern_render._warp_pattern_to_roi(
            pat_rgba, has_alpha, bbox, bbox, spec)
        x0, y0, x1, y1 = bbox
        m = np.asarray(gm, dtype=np.float32)
        if m.max() > 1.5:
            m = m / 255.0
        m = np.clip(m[y0:y1, x0:x1], 0.0, 1.0)
        a = np.clip(pat_a * m, 0.0, 1.0)[..., None]
        # 底色：不用 128 中灰（AI 容易把灰带进边界产生脏污感）。
        # 改成选区内部原图平均色 —— 颜色突变从"灰→图案"变成"鞋自身色→图案"，
        # 模型更容易理解边界在哪里，也不会把"灰色区域"当成"要铺的图案"。
        base_rgb = np.asarray(base.convert("RGB"), dtype=np.float32) / 255.0
        _mm_full = np.asarray(gm, dtype=np.float32)
        if _mm_full.max() > 1.5:
            _mm_full = _mm_full / 255.0
        _mv = _mm_full > 0.5
        if _mv.any():
            _panel_color = base_rgb[_mv].mean(axis=0)
        else:
            _panel_color = np.array([0.5, 0.5, 0.5], dtype=np.float32)
        # 中性灰底会让 AI 把边界灰度带进选区产生脏污感。
        # 改用选区内部原图平均色：颜色突变从"灰→图案"变成"鞋自身色→图案"，
        # 模型更容易理解边界在哪，也不会把灰色区域当成要铺的图案。
        canvas = np.full((H, W, 3), _panel_color, dtype=np.float32)
        roi = canvas[y0:y1, x0:x1]
        canvas[y0:y1, x0:x1] = roi * (1.0 - a) + np.clip(pat_rgb, 0.0, 1.0) * a
        return Image.fromarray(
            np.uint8(np.clip(canvas * 255.0, 0, 255)), mode="RGB")
    except Exception as e:                                     # noqa: BLE001
        sys.stderr.write(f"  [图案布局] 生成失败：{type(e).__name__}: {e}\n")
        return None


def _w2_bake_anchor(anchor: Image.Image, gm: np.ndarray, pack: str,
                    name: str, category: str, mat_type: str) -> Image.Image:
    """W2 fabric_bake_relief：把面料 AO / height 预烘焙进 TARGET 锚点的 L 通道。

    只在锚点 gm 内写；锚点是「模型照抄的已铺好纹理预览」，把真实凹凸烤进去，
    模型看到的織纹就有 crowns/valleys，比只送灰度参考图更直接。
    荔枝纹 amp=16/ao=0.25、网眼飞织 amp=14/ao=0.60（沿用 _texture_fidelity_pass 分档）。
    没有 height/ao 贴图（临时面料）时原样返回，零副作用。
    """
    if target_preview is None or anchor is None or not pack:
        return anchor
    try:
        ao_im = _pack_ao_image(pack, size=512)
        rl_im = _pack_relief_image(pack, size=512)
        if ao_im is None and rl_im is None:
            return anchor
        # RELIEF 图左半 = height（右半是 normal，烘焙只用 height）
        h_map = None
        if rl_im is not None:
            arr = np.asarray(rl_im.convert("L"))
            h_map = arr[:, :arr.shape[1] // 2]
        ao_map = np.asarray(ao_im.convert("L")) if ao_im is not None else None
        txt = f"{name or ''} {category or ''}".lower()
        if any(k in txt for k in ("荔枝", "lychee", "pebble", "pebbled", "压纹", "embossed")):
            amp, ao_gain = 16.0, 0.25
        elif any(k in txt for k in ("网眼", "网布", "mesh", "飞织", "flyknit", "knit", "编织")) \
                or mat_type in ("mesh", "knit"):
            amp, ao_gain = 14.0, 0.60
        else:
            amp, ao_gain = 12.0, 0.35
        return target_preview.bake_fabric_relief(
            anchor, gm, height_map=h_map, ao_map=ao_map,
            relief_amp=amp, ao_gain=ao_gain)
    except Exception as e:                                    # noqa: BLE001
        sys.stderr.write(f"  [W2烘焙] 锚点凹凸预烘焙失败，用原锚点: {type(e).__name__}: {e}\n")
        return anchor


def _w2_crop_regen(out: Image.Image, base: Image.Image, groups: list,
                   req: dict, cfg: dict, model: str, timeout: int) -> tuple[Image.Image, dict]:
    """W2 fabric_crop_regen：未识别区域 / 漏画率 >0.15 / judge_fabric 不达标 → 局部重绘回贴。

    触发严格按任务卡：① 组带 _unrecognized_region（force）；② core 内与 base 近似的
    漏画率 > 0.15；③ judge_fabric(ok=False)（baseline 用 G0 面料中位）。
    面料传 min_period=motif_period，让裁剪边长至少容纳一个完整母题周期。
    """
    meta = {"enabled": False, "groups": []}
    if crop_regen is None or quality_metrics is None:
        return out, meta
    if not _w1(req, "fabric_crop_regen"):
        return out, meta
    base_rgb = np.asarray(base.convert("RGB"))
    out_rgb = np.asarray(out.convert("RGB"))
    baseline = {"detail": 1.218, "seam_continuity": 0.544}
    for gi, g in enumerate(groups):
        gm, area, _ = _group_mask(base, g)
        if gm is None or not gm.any():
            continue
        core = gm >= 200
        if not core.any():
            core = gm
        forced = bool(g.get("_unrecognized_region"))
        need = forced
        if not need:
            try:
                swatch = Handler._decode_image(g.get("fabric") or "")
                if swatch is None:
                    continue
                judged = quality_metrics.judge_fabric(out, base, swatch, gm,
                                                     baseline=baseline)
                ghost = float(np.mean(
                    np.max(np.abs(out_rgb.astype(np.float32) - base_rgb.astype(np.float32)),
                           axis=2)[core] < 4.0))
                need = (not judged.get("ok")) and ghost > 0.15
            except Exception as e:                            # noqa: BLE001
                sys.stderr.write(f"  [面料裁剪重绘] 判定失败，跳过: {type(e).__name__}: {e}\n")
                continue
        if not need:
            continue
        # 面料母题周期：让裁剪至少容纳一个完整花纹
        min_period = None
        try:
            swatch = Handler._decode_image(g.get("fabric") or "")
            if swatch is not None:
                per = _motif_period(np.asarray(swatch.convert("L"), dtype=np.float32))
                if per:
                    min_period = int(per * max(0.1, _numv(g, "scale", 1.0)))
        except Exception:
            min_period = None
        plan = crop_regen.plan_crop(gm, base.size, force=forced, min_period=min_period)
        if plan is None:
            continue
        try:
            crop_base, crop_mask = crop_regen.prepare_crop(
                base, Image.fromarray((gm * 255).astype(np.uint8)),
                plan["box"], target_side=2048)
            swatch = Handler._decode_image(g.get("fabric") or "")
            if swatch is None:
                continue
            local_prompt = (
                "Replace the marked WHITE area with the fabric shown in the swatch. "
                "Match the swatch's motif, weave, scale and colour exactly. "
                "Keep the original shading, seams and stitching. "
                "Black area stays pixel-identical to the reference photo.")
            patched, _pinfo = gen_api.generate(
                [crop_base, swatch], local_prompt, cfg, model=model,
                timeout=timeout, image_size="2K", total_timeout=GEN_BUDGET,
                aspect_ratio=None)
            if patched.size != crop_base.size:
                patched = patched.resize(crop_base.size, Image.LANCZOS)
            out = crop_regen.paste_back(
                patched, base, gm, plan["box"], float(plan["scale"]), edge_aware=True)
            meta["groups"].append({
                "group": gi, "forced": forced, "box": plan["box"],
                "scale": round(float(plan["scale"]), 2),
                "min_period": min_period, "patched": True})
        except Exception as e:                                # noqa: BLE001
            sys.stderr.write(f"  [面料裁剪重绘] 第 {gi + 1} 组失败，保留原片: {type(e).__name__}: {e}\n")
            meta["groups"].append({"group": gi, "error": f"{type(e).__name__}: {e}"})
    if meta["groups"]:
        meta["enabled"] = True
    return out, meta


def _c1_card_L(swatch: Image.Image) -> float:
    """色卡的平均明度。渐变卡取整张均值 —— C1 只需要「这块布整体有多亮」。"""
    arr = np.asarray(swatch.convert("RGB"), np.float32) / 255.0
    return float(color_render.rgb2lab(arr)[..., 0].mean())


def _c1_grade_anchor(lit: Image.Image, base: Image.Image, gm: np.ndarray,
                     swatch: Image.Image | None, strength: float) -> Image.Image:
    """C1：把锚点的整体明度朝「目标 + 反向超调」推。

    只在锚点上做。色卡的色相/彩度、原图的光照结构都不动，所以这一步不会
    改变「染成什么色」，只改变「模型看到的这块有多亮」。
    """
    if not _C1_OK or strength <= 0 or swatch is None or gm is None or not gm.any():
        return lit
    try:
        L_t = _c1_card_L(swatch)
        out = color_target.c1_grade(lit, base, gm, L_t, strength)
        sys.stderr.write(
            f"  [C1] 锚点明度校正 ×{strength:.2f}：目标 L*={L_t:.1f} → "
            f"锚点 L*={color_target.target_anchor_L(L_t, strength):.1f}\n")
        return out
    except Exception as e:                                     # noqa: BLE001
        sys.stderr.write(f"  [C1] 亮度校正失败（用原锚点）: {type(e).__name__}: {e}\n")
        return lit


def _normalize_raw_background(raw: Image.Image, base: Image.Image,
                              tol: int = 10) -> Image.Image:
    """把模型「重画过的背景」整块换回原图 —— 确定性兜底，不做阈值猜测。

    2026-12-09 17:52 用户：「反反复复，肯定是哪里错误了或者带偏了生图模型」。
    实测就是这句话：本轮 NARWHAL 返回的原图，背景是**均匀灰 146**（四角一致，
    std 0.6），而原图棚拍白底是 240 —— 模型每次都把背景整块重画一遍。
    只要合成时 alpha>0（膨胀带 / 飞毛带 / 选区边缘），这层灰就被带进来：
    成品鞋轮廓外那圈阶梯灰边 = 28631px（落在原图 200~238 的边缘带上），
    也就是用户反复说的「边界灰雾 / 透明模糊 / 脏边」。

    这不是任何 alpha/阈值参数能修好的（平滑的是灰，不是毛），必须把
    **模型重画的背景整块丢弃**。做法：以画面四边的背景中位色为准，取
    「局部平（6px 模糊后仍等于背景色）」的像素，从四角做连通域泛洪 ——
    只有与画面边缘连通的平色块才算背景，鞋面内部的平色区域不会连通、不会被误换。
    背景没被动过（模型背景色 ≈ 原图背景色）时直接返回，原样不动。
    """
    W, H = base.size
    b = np.asarray(base.convert("RGB"), dtype=np.int16)
    r = np.asarray(raw.convert("RGB"), dtype=np.int16)
    if r.shape[:2] != (H, W):
        return raw
    k = max(2, min(6, min(H, W) // 60))

    def _border_min(a):
        br = np.concatenate([a[:k].reshape(-1, 3), a[-k:].reshape(-1, 3),
                             a[:, :k].reshape(-1, 3), a[:, -k:].reshape(-1, 3)])
        return float(np.median(br, axis=0).min())

    mb = _border_min(b)
    mr = _border_min(r)
    if abs(mr - mb) <= 10.0:
        return raw                     # 背景没被改过 → 不动
    rm = r.min(axis=2).astype(np.float32)
    big = np.asarray(
        Image.fromarray(rm.astype(np.uint8)).filter(ImageFilter.GaussianBlur(6)),
        dtype=np.float32)
    flat = (np.abs(big - mr) <= tol) & (np.abs(rm - mr) <= tol + 4)
    if not flat.any():
        return raw
    # 注意：`Image.fromarray` 出来的图是只读 buffer，ImageDraw.floodfill 会**静默不生效**
    # （实测 n128=0）。必须 `.copy()` 拿到可写副本再泛洪。
    m = Image.fromarray((flat.astype(np.uint8) * 255), mode="L").copy()
    from PIL import ImageDraw as _ID
    for xy in ((0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)):
        if m.getpixel(xy) >= 128:
            _ID.floodfill(m, xy, 128, thresh=0)
    comp = np.asarray(m) == 128
    if not comp.any():
        return raw
    out = r.copy()
    out[comp] = b[comp]
    sys.stderr.write(
        f"  [背景归位] 模型背景 {mr:.0f} ≠ 原图 {mb:.0f}：连通平色背景 "
        f"{int(comp.sum())}px 已换回原图（灰边/灰雾的机械来源）\n")
    return Image.fromarray(out.astype(np.uint8), mode="RGB")


def _intent_local_regen(out: Image.Image, group: dict, core_bool: np.ndarray,
                        swatch: Image.Image | None, cfg: dict, model: str,
                        timeout: int = 240) -> Image.Image | None:
    """2026-12-09 17:00：**漏画局部重绘**（多选区链路的缺口）。

    背景：16:54 那一单，鞋后跟（蓝色华夫格）AI 整块没画 —— 日志
    `漏画保险丝触发：逐组补色+纹理 17356px`。保险丝只能用 swatch 主色 + 高频残差
    去"补色"，补出来的就是一块**平色蜂窝贴片**，用户看到的就是
    「鞋后跟面料生成完全失败」+「膨胀边界出现面料小样」。

    正确做法不是补色，是**只把这一块裁出来放大重画**：整图生成时这个小选区只占
    几千像素，模型直接忽略；放大到 1.6K 长边后它就是画面的主体，必画。
    复用 crop_regen 的 plan_crop / prepare_crop / paste_back（W1 已在用），
    此处只换成"换面料"的提示词，并把选区内涂白当引导。

    成功 → 返回新图；失败（模块缺失 / 生图报错 / box 规划不出）→ None，
    调用方继续走原来的补色兜底。
    """
    if crop_regen is None or swatch is None:
        return None
    try:
        plan = crop_regen.plan_crop(
            (core_bool.astype(np.uint8) * 255), out.size, force=True)
        if plan is None:
            return None
        crop_base, crop_mask = crop_regen.prepare_crop(
            out, Image.fromarray((core_bool.astype(np.uint8) * 255)),
            plan["box"], target_side=1600)
        ca = np.asarray(crop_base.convert("RGB"), dtype=np.float32)
        ma = np.asarray(crop_mask) > 100
        if not ma.any():
            return None
        # 选区内涂白（保留 15% 原图）：给模型"这块要换掉"的明确引导，
        # 又不至于把鞋面光影线索抹成一张白纸。
        ca[ma] = ca[ma] * 0.15 + 255.0 * 0.85
        fig1 = Image.fromarray(np.clip(ca, 0.0, 255.0).astype(np.uint8))
        try:
            _sc = float(group.get("scale", 1.0) or 1.0)
        except (TypeError, ValueError):
            _sc = 1.0
        try:
            _rot = float(group.get("rot", 0.0) or 0.0)
        except (TypeError, ValueError):
            _rot = 0.0
        _dir = "counter-clockwise" if _rot < 0 else "clockwise"
        _name = group.get("mat_name") or group.get("name") or "the fabric"
        local_prompt = (
            "Figure 1 = the shoe, cropped close around one panel. Figure 2 = the target "
            f"fabric ({_name}).\n"
            "TASK: replace ONLY the WHITE-marked area with Figure 2's material, painted as "
            "if the shoe had always been made of it.\n"
            f"HARD NUMBERS: the material's motif / pore / grain / strip size must be exactly "
            f"x{_sc:.2f} of what Figure 2 shows, and its direction must be "
            f"{abs(_rot):.1f}° {_dir}. These numbers override any 'natural' or 'typical' "
            "size or angle you would otherwise pick.\n"
            "The white-marked area must be FULLY covered by the new material — no patch of "
            "the original colour may remain inside it.\n"
            "Follow the shoe: keep its curvature, foreshortening, seams, stitch rows, panel "
            "edges, ambient occlusion and specular highlights. Let pile / mesh threads / "
            "weave break the edge irregularly.\n"
            "FORBIDDEN: pasting Figure 2 as a flat patch; a lit rim or dark outline along the "
            "region border; keeping the white marking visible; changing anything outside the "
            "white area (that stays pixel-identical to Figure 1)."
        )
        patched, _pinfo = gen_api.generate(
            [fig1, swatch.convert("RGB")], local_prompt, cfg, model=model,
            timeout=timeout, image_size="2K", total_timeout=GEN_BUDGET,
            aspect_ratio=None)
        if patched.size != fig1.size:
            patched = patched.resize(fig1.size, Image.LANCZOS)
        merged = crop_regen.paste_back(
            patched, out, core_bool.astype(np.uint8), plan["box"],
            float(plan["scale"]), edge_aware=True)
        sys.stderr.write(
            f"  [intent_v3] 漏画局部重绘成功 box={plan['box']} "
            f"scale=x{float(plan['scale']):.2f} crop={fig1.size}\n")
        return merged
    except Exception as e:                       # noqa: BLE001
        sys.stderr.write(f"  [intent_v3] 漏画局部重绘失败: {type(e).__name__}: {e}\n")
        return None


def _w1_crop_regen(out: Image.Image, base: Image.Image, groups: list,
                   req: dict, baseline: dict | None, cfg: dict, model: str,
                   timeout: int) -> tuple[Image.Image, dict]:
    """W1 color_crop_regen：失败回退式重试 / 强制裁剪重绘（只补局部，不动整图）。

    触发条件严格按任务卡：① 组带 _unrecognized_region（force=True）；
    ② judge_color(ok=False) 且漏画率 > 0.15 且 plan_crop 非 None。
    judge_color 必须传 baseline（否则绝对门槛让每个请求都重试）。
    补绘用逐组单张色卡 + 底图就地重生成，再走 G5 paste_back 精准回贴。
    """
    meta = {"enabled": False, "groups": []}
    if crop_regen is None or quality_metrics is None:
        return out, meta
    if not _w1(req, "color_crop_regen"):
        return out, meta
    base_rgb = np.asarray(base.convert("RGB"))
    out_rgb = np.asarray(out.convert("RGB"))
    for gi, g in enumerate(groups):
        gm, area, _ = _group_mask(base, g)
        if gm is None or not gm.any():
            continue
        core = gm >= 200
        if not core.any():
            core = gm
        forced = bool(g.get("_unrecognized_region"))
        need = forced
        if not need and baseline is not None:
            try:
                card = _c_decode_image(g.get("fabric") or "")
                if card is None:
                    continue
                trgb = np.asarray(card.convert("RGB")).reshape(-1, 3).mean(axis=0)
                judged = quality_metrics.judge_color(out, base, gm, trgb,
                                                     baseline=baseline)
                # 漏画率：core 内与 base 几乎一致的像素占比
                ghost = float(np.mean(
                    np.max(np.abs(out_rgb.astype(np.float32) - base_rgb.astype(np.float32)),
                           axis=2)[core] < 4.0))
                need = (not judged.get("ok")) and ghost > 0.15
            except Exception as e:                            # noqa: BLE001
                sys.stderr.write(f"  [裁剪重绘] 判定失败，跳过: {type(e).__name__}: {e}\n")
                continue
        if not need:
            continue
        plan = crop_regen.plan_crop(gm, base.size, force=forced)
        if plan is None:
            continue
        # 补绘只在小图上跑：裁出上下文 + 色卡，局部重生成，再 paste_back 精准回贴。
        try:
            card = _c_decode_image(g.get("fabric") or "")
            if card is None:
                continue
            crop_base, crop_mask = crop_regen.prepare_crop(
                base, Image.fromarray((gm * 255).astype(np.uint8)),
                plan["box"], target_side=2048)
            local_prompt = (
                "RECOLOUR the marked WHITE area to match the colour card exactly. "
                "Keep the original lighting, texture, seams and stitching. "
                "Black area stays pixel-identical to the reference photo."
            )
            patched, _pinfo = gen_api.generate(
                [crop_base, card], local_prompt, cfg, model=model,
                timeout=timeout, image_size="2K", total_timeout=GEN_BUDGET,
                aspect_ratio=None)
            if patched.size != crop_base.size:
                patched = patched.resize(crop_base.size, Image.LANCZOS)
            out = crop_regen.paste_back(
                patched, base, gm, plan["box"], float(plan["scale"]), edge_aware=True)
            out_rgb = np.asarray(out.convert("RGB"))
            meta["groups"].append({
                "group": gi, "forced": forced, "box": plan["box"],
                "scale": round(float(plan["scale"]), 2),
                "crop_size": crop_base.size, "patched": True})
        except Exception as e:                                # noqa: BLE001
            sys.stderr.write(f"  [裁剪重绘] 第 {gi + 1} 组补绘失败，保留原片: {type(e).__name__}: {e}\n")
            meta["groups"].append({"group": gi, "error": f"{type(e).__name__}: {e}"})
    if meta["groups"]:
        meta["enabled"] = True
        sys.stderr.write(f"  [裁剪重绘] {len(meta['groups'])} 组待补（计划已生成，回贴需端到端）\n")
    return out, meta


def _w1_batch_plan(group_masks: list, images: list, prompt: str,
                   matref_map: list, ao_map: list, relief_map: list,
                   enabled: bool) -> dict:
    """W1 color_batch：G3 分批计划 + 12 张 / 2500 字双红线守门。

    真并行重排 Figure 编号属高风险重构，留给端到端阶段；这里保证：
      · 用 plan_batches 算出空间不相交的分批（写入 meta，供 W1 端到端校验）；
      · 超 12 张时按深度顺序淘汰可省略的参考图（材质参考/AO/凹凸），
        绝不丢 target/card/mask 三件套；
      · prompt 超 2500 时不再追加材质块。
    返回裁剪后的 images 与诊断信息。
    """
    info = {"enabled": False, "batches": [], "n_images_in": len(images),
            "prompt_chars": len(prompt), "trimmed": 0}
    if not enabled:
        return info
    info["enabled"] = True
    try:
        if group_masks:
            info["batches"] = batch_planner.plan_batches(
                group_masks, gap_px=8, max_per_batch=2)
            info["depth_order"] = batch_planner.sorted_by_depth(
                [{"mask": m} for m in group_masks])
    except Exception as e:                                   # noqa: BLE001
        info["batch_error"] = f"{type(e).__name__}: {e}"
    # 12 张红线：可省略图按「图号从大到小」淘汰（它们是末尾追加的参考图）
    drop = set()
    if len(images) > 12:
        optional = []
        for mp in (matref_map, ao_map, relief_map):
            optional.extend(int(x) for x in mp if x and int(x) > 0)
        for fig in sorted(set(optional), reverse=True):
            if len(images) - len(drop) <= 12:
                break
            drop.add(fig)
        info["trimmed"] = len(drop)
    info["keep_figures"] = [i for i in range(len(images)) if i not in drop]
    return info


def _w1_gradient_card(gm: np.ndarray, swatch: Image.Image,
                      spec: dict | None, enabled: bool) -> Image.Image:
    """W1 color_pca_gradient：按选区 PCA 主轴重铺渐变卡（保留 recolor 主路径）。

    原色卡是前端按屏幕 XY 铺的渐变，跟选区真实朝向无关；这里用 G4 的
    gradient_field 沿选区主轴生成 0~1 场，再把色卡 stops 按位置插值上去。
    非渐变 / 端点不足 / 异常一律原样返回，默认关闭时零副作用。
    """
    if not enabled or not spec or swatch is None or gm is None or not gm.any():
        return swatch
    ctype = str(spec.get("type") or "linear").lower()
    stops = spec.get("stops") or []
    if ctype not in ("linear", "radial") or len(stops) < 2:
        return swatch
    try:
        field = target_preview.gradient_field(
            gm, mode=ctype, angle_deg=float(spec.get("angle") or 0))
        pts = []
        for s in stops:
            hx = str(s.get("px") or "#000000").lstrip("#")
            if len(hx) != 6:
                continue
            col = tuple(int(hx[i:i + 2], 16) for i in (0, 2, 4))
            pts.append((float(s.get("l", 0)) / 100.0, col))
        if len(pts) < 2:
            return swatch
        pts.sort(key=lambda x: x[0])
        ps = np.asarray([p[0] for p in pts], np.float32)
        cs = np.asarray([p[1] for p in pts], np.float32)
        ch, cw = gm.shape[:2]
        out = np.zeros((ch, cw, 3), np.float32)
        for c in range(3):
            out[..., c] = np.interp(field, ps, cs[:, c]).reshape(ch, cw)
        return Image.fromarray(np.uint8(np.clip(out, 0, 255)))
    except Exception as e:                                   # noqa: BLE001
        sys.stderr.write(f"  [色系渐变] PCA 渐变卡生成失败，用原色卡: {type(e).__name__}: {e}\n")
        return swatch


def _color_anchor_with_ring(base: Image.Image, preview: Image.Image | None,
                            gm: np.ndarray, egm: np.ndarray | None,
                            swatch: Image.Image | None, ring_px: int = 12,
                            preset: dict | None = None, name: str = "",
                            c1: float = 0.0, color_spec: dict | None = None,
                            color_pca_gradient: bool = False) -> Image.Image:
    """色系模式专用 TARGET 锚点。

    两种做法（2026-12-01 换代）：
      旧：选区内贴「前端预览」（纯色/渐变直接铺上去，没有光影）+ 缓冲圈渐隐。
          模型会照抄这张锚点 —— 锚点是平的，成片就是平的。这是「糊上去」的
          第二大来源（第一大是提示词只说「保留纹理」没说清怎么算光照）。
      新：选区内贴**物理换色结果**（色卡 × 原图光照 + 白色镜面），缓冲圈再柔和
          回落到原图。锚点本身就带正确光影，模型照抄也不会平。

    preset/name 为空时自动按原图这一块的材质判定（见 _color_class_of_group）。
    """
    if swatch is not None and gm is not None and gm.any() and _COLOR_ENGINE:
        try:
            if preset is None:
                cls, sub, _src, preset = _color_class_of_group({"mask": gm, "name": name}, base)
            swatch = _w1_gradient_card(gm, swatch, color_spec, color_pca_gradient)
            lit, _meta = color_render.recolor(base, [{
                "mask": gm, "card": swatch, "preset": preset,
                "seed": _stable_seed(name or "color", 5)}])
            # C1：在物理换色之上做亮度超调。必须放在这里 —— 后面的缓冲圈
            # 混合、选区外回填都要以校正后的锚点为准，否则边界会露出两套明度。
            lit = _c1_grade_anchor(lit, base, gm, swatch, c1)
            lit_arr = np.asarray(lit).astype(np.float32)
            base_arr = np.asarray(base.convert("RGB")).astype(np.float32)
            out = lit_arr.copy()
            ring = (egm & ~gm) if (egm is not None and gm is not None) else None
            if ring is not None and ring.any():
                from PIL import ImageFilter as _IF
                m = Image.fromarray((gm.astype(np.uint8) * 255)).filter(
                    _IF.GaussianBlur(max(1.0, float(ring_px) * 0.65)))
                a = np.asarray(m).astype(np.float32) / 255.0
                w = np.clip((a - 0.01) / 0.99, 0, 1) ** 0.7 * 0.92
                w[~ring] = 0.0
                out[ring] = lit_arr[ring] * w[ring, None] + base_arr[ring] * (1 - w[ring, None])
            # 选区外一律原图（锚点只表达这一组，别让模型以为别的块也变了）
            keep = gm | (ring if ring is not None else np.zeros_like(gm))
            out[~keep] = base_arr[~keep]
            return Image.fromarray(np.uint8(np.clip(out, 0, 255)))
        except Exception as e:                                 # noqa: BLE001
            sys.stderr.write(f"  [色系锚点] 物理换色失败，退回预览锚点: {type(e).__name__}: {e}\n")

    out = np.asarray(base.convert("RGB")).astype(np.float32).copy()
    pv = None
    if preview is not None:
        p = preview.convert("RGB")
        if p.size != base.size:
            p = p.resize(base.size, Image.LANCZOS)
        pv = np.asarray(p).astype(np.float32)
    ring = None
    if egm is not None and gm is not None:
        ring = egm & ~gm
    if swatch is None or gm is None or not gm.any():
        if pv is not None:
            out[gm] = pv[gm]
        return Image.fromarray(np.uint8(np.clip(out, 0, 255)))

    col = np.asarray(swatch.convert("RGB")).astype(np.float32).reshape(-1, 3).mean(axis=0)
    if pv is not None:
        out[gm] = pv[gm]
    if ring is not None and ring.any():
        # 用高斯模糊的选区 mask 当权重：inside≈1，向外平滑衰减到 0
        from PIL import ImageFilter as _IF
        m = Image.fromarray((gm.astype(np.uint8) * 255)).filter(
            _IF.GaussianBlur(max(1.0, float(ring_px) * 0.65)))
        a = np.asarray(m).astype(np.float32) / 255.0
        # 开根提升内侧权重：高斯会让 mask 边界 alpha 掉得很快，直接线性用会让
        # 缓冲圈几乎看不见新色，AI 又退回「照抄原图旧色」。
        w = np.clip((a - 0.01) / 0.99, 0, 1) ** 0.7 * 0.92
        w[~ring] = 0.0
        out[ring] = out[ring] * (1 - w[ring, None]) + col * w[ring, None]
    return Image.fromarray(np.uint8(np.clip(out, 0, 255)))


def _single_group_mask(W: int, H: int, gm: np.ndarray) -> Image.Image:
    """该组独立的黑白 mask：白=只有这一组可换，黑=冻结。"""
    a = np.where(gm, 255, 0).astype(np.uint8)
    im = Image.fromarray(a, mode="L")
    try:
        from PIL import ImageFilter as _IF
        im = im.filter(_IF.GaussianBlur(0.8))
    except Exception:
        pass
    return im.convert("RGB")


def _color_material_reference(base: Image.Image, gm: np.ndarray,
                              out_side: int = 512) -> Image.Image:
    """色系替换：把「用户编辑过的选区」原像素做成一张材质参考图。

    这张图只做一件事：让生图模型看清这块地方原本是什么表面（皮粒 / PU 膜 /
    纱线网眼 / 毛簇 / 发泡），然后自己决定染上目标色后该有什么色感。
    因此：
      * 不贴色卡、不贴物理锚点、不做任何换色 —— 颜色信息会干扰材质判读；
      * 选区外一律中性灰，只留少量上下文轮廓，避免模型把相邻材质算进来；
      * 从用户当前 mask 取，用户改了选区，下一次生成的判读就跟着变。
    """
    arr = np.asarray(base.convert("RGB"))
    mask = np.asarray(gm).astype(bool)
    H, W = mask.shape
    if not mask.any():
        return base.copy()
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    pad = max(3, int(round(0.08 * max(x1 - x0, y1 - y0))))
    cx0, cx1 = max(0, x0 - pad), min(W, x1 + pad)
    cy0, cy1 = max(0, y0 - pad), min(H, y1 + pad)
    crop = arr[cy0:cy1, cx0:cx1]
    cmask = mask[cy0:cy1, cx0:cx1]
    # 选区外压成暗灰（保留 35% 原亮度）：细窄选区也能借周围结构判断是什么部件，
    # 但不会把相邻材质当成这块选区的材质。
    out = np.clip(crop.astype(np.float32) * 0.35 + 128.0 * 0.65, 0, 255).astype(np.uint8)
    out[cmask] = crop[cmask]
    im = Image.fromarray(out, mode="RGB")
    long_side = max(im.size)
    if out_side > 0 and long_side > 0:
        k = out_side / float(long_side)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))),
                       Image.LANCZOS)
    return im


def _pack_ao_image(pack: str | None, size: int | None = 512) -> Image.Image | None:
    """
    按材质包 id 取该面料的 AO 通道图（环境光遮蔽，灰度），优先四方连续版。

    AI 直出时把这张图作为「该面料真实凹凸 / 自遮蔽」的视觉参考一起送进去，
    让模型按真实织纹深浅做立体光影，而不是只靠数字凭空脑补 AO。
    临时面料没有 pack（pbr_pack 为空）→ 返回 None，调用方跳过 AO。
    读图失败一律回 None，绝不让一张缺图把整单生成搞挂。

    size: AO 原图有 2048px，直接转 base64 单张就 ~7MB，多组会挤爆请求体。
          默认压到 512px（和面料小样同尺寸），只做灰度凹凸参考足够；传 None 保留原始尺寸。
    """
    pk = (pack or "").strip()
    if not pk:
        return None
    try:
        d = pbr_texture.pack_dir(pk)
    except Exception:
        return None
    seam = getattr(pbr_texture, "SEAM_SUBDIR", "_seamless")
    # 四方连续版优先：和送进去的小样同源，避免 AO 与小样图案周期错位。
    for p in (os.path.join(d, seam, "ao.png"), os.path.join(d, "ao.png")):
        if os.path.isfile(p):
            try:
                im = Image.open(p).convert("L")
                if size and max(im.size) > size:
                    im = im.resize((size, size), Image.LANCZOS)
                return im.convert("RGB")
            except Exception:
                continue
    return None


def _pack_relief_image(pack: str | None, size: int = 512) -> Image.Image | None:
    """面料包的高度 + 法线 → 一张 RELIEF 参考图（左 height / 右 normal）。

    用途：AI 直出时只给 AO 只能判断「哪里暗」，给高度 + 法线才能判断
    「哪里凸、朝哪个方向」。这正是织纹叠层、荔枝纹裂纹、编织绳结需要的
    真实凹凸依据。缺任一通道就退回已有通道，全缺返回 None。
    """
    pk = (pack or "").strip()
    if not pk:
        return None
    try:
        d = pbr_texture.pack_dir(pk)
    except Exception:
        return None
    seam = getattr(pbr_texture, "SEAM_SUBDIR", "_seamless")

    def _find(fn: str):
        for p in (os.path.join(d, seam, fn), os.path.join(d, fn)):
            if os.path.isfile(p):
                return p
        return None

    hp, np_ = _find("height.png"), _find("normal.png")
    if not hp and not np_:
        return None
    half = max(64, int(size) // 2)
    canvas = Image.new("RGB", (half * 2, half), (48, 48, 48))
    if hp:
        try:
            h = Image.open(hp).convert("L").resize((half, half), Image.LANCZOS)
            canvas.paste(h.convert("RGB"), (0, 0))
        except Exception:
            pass
    if np_:
        try:
            n = Image.open(np_).convert("RGB").resize((half, half), Image.LANCZOS)
            canvas.paste(n, (half, 0))
        except Exception:
            pass
    # 中缝：一根极细的中性分隔线，避免模型把两半当成一张连续贴图
    from PIL import ImageDraw as _ID
    _ID.Draw(canvas).line([(half, 0), (half, half - 1)], fill=(96, 96, 96), width=1)
    return canvas


def _flat_border_background(img: Image.Image, flat_tol: float = 2.5,
                            bright_min: float = 176.0,
                            min_frac: float = 0.04) -> np.ndarray | None:
    """量出「真正的白底背景」→ bool 蒙版（与画框四边连通 + 局部平坦），量不到返回 None。

    为什么必须量、不能用固定阈值（2026-12-10 事故）：
      `_white_ok` 一直写 `_c_l < 244`（亮度小于 244 就算"不够白、可以贴"）。
      这双鞋的棚拍白底**实测正好 240**，于是白底被判成"不够白"→ 43px 膨胀带把
      条纹毛/毛丝整片糊到白底上，成品在鞋子轮廓外多出一坨面料（用户 09:17
      截图圈出的鞋头/后跟两处）。前一天 `base_min >= 245` 也是同一类错：
      把某个固定数字当成"白"，而实际底图是 239/240。

    做法：局部平坦（与 21px 均值差 ≤2 的像素）+ 亮度接近画框四边中位数 +
    从画框角点 floodfill 取连通块。只有"连着画框、又平又白"的才算背景，
    所以**白鞋面不会被误判**（它有粒面/缝线，不平坦；且不连画框）。
    """
    try:
        from PIL import ImageFilter as _IF
        W, H = img.size
        small = img.convert("RGB")
        L = np.asarray(small.convert("L"), dtype=np.float32)
        Lb = np.asarray(small.convert("L").filter(_IF.GaussianBlur(21)),
                        dtype=np.float32)
        ring = max(4, min(H, W) // 80)
        border = np.concatenate([L[:ring].ravel(), L[-ring:].ravel(),
                                 L[:, :ring].ravel(), L[:, -ring:].ravel()])
        lvl = float(np.median(border))
        if lvl < float(bright_min):
            return None                      # 深底/场景图：不做"白底"判断
        cand = (np.abs(L - Lb) <= float(flat_tol)) & (np.abs(L - lvl) <= 12.0)
        if cand.mean() < float(min_frac):
            return None
        # 连通到画框：把候选区画成 255/0 的 L 图，从四角 floodfill（必须 copy，
        # fromarray 的 L 图是只读的，floodfill 会静默失效 —— 12-09 踩过）。
        can = Image.fromarray((cand * 255).astype(np.uint8), "L").copy()
        from PIL import ImageDraw as _ID
        _dr = _ID.Draw(can)
        for seed in ((0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1),
                     (W // 2, 0), (W // 2, H - 1)):
            if can.getpixel(seed) == 255:
                _ID.floodfill(can, seed, 128, thresh=0)
        conn = np.asarray(can, dtype=np.uint8) == 128
        if conn.mean() < float(min_frac):
            return None
        return conn
    except Exception as _e:                              # noqa: BLE001
        sys.stderr.write(f"  [背景量测] 跳过: {type(_e).__name__}: {_e}\n")
        return None


def _pbr_swatch_image(pack: str | None, fallback: Image.Image | None = None,
                      size: int = 512, zoom: float = 1.0) -> Image.Image | None:
    """面料小样 + PBR 凹凸 → 一张「看得出立体」的方形小样。

    2026-12-07 zoom：模型看不清细颗粒时只会保留底材编织结构、把小样当均匀色块
    上色（荔枝纹被画成橙色编织布）。从中心裁 1/zoom 再放大，让颗粒周期从 ~25 个
    降到 ~6 个，模型就能读出形态。zoom=1 保持旧行为。

    2026-12-07：不再单独送 AO / 高度 / 法线三张黑白图（模型会把它们当图案照抄，
    把荔枝纹画成规则网格）。改为把 albedo 与 height 合成一张：
      · 颜色、纹理形态来自 albedo（或原小样）
      · 立体感来自 height 的斜向光照（左上一束，强度温和 ±12）
    模型从同一张图就能同时读到「什么颜色、什么纹理、凸还是平」，
    图数不变（仍占 swatch 那一位），提示词里的图号也完全不用改。

    height 缺失时直接返回 albedo；albedo 也缺时返回 fallback（原小样）。
    """
    def _crop_zoom(src):
        """中心裁切 1/zoom；zoom<=1 原样返回。

        2026-12-07 修正：裁完**不再放大**。面料库小样只有 512²，zoom=3 等于把
        170² 的裁片拉成 512² —— 3 倍模糊。模型照着这张糊图重画，出来的就是
        一层糊掉的贴图（后跟曲面最明显，还带一圈青色描边）。实测同一张图
        zoom=3 与 zoom=1 的小样梯度是 7.4 vs 14.4，成片清晰度差别肉眼可见。
        现在 zoom 只对「比 size 还大的源图」生效（裁完再缩小，仍然是清晰的），
        源图不够大时自动退回 1.0 —— 绝不把裁片放大。
        """
        if src is None or zoom <= 1.01:
            return src
        w, h = src.size
        zmax = min(w, h) / float(size)
        z = min(float(zoom), max(1.0, zmax))
        if z <= 1.01:
            return src
        cw, ch = max(1, int(w / z)), max(1, int(h / z))
        x0, y0 = (w - cw) // 2, (h - ch) // 2
        return src.crop((x0, y0, x0 + cw, y0 + ch))

    def _fit(src):
        """把（可能被裁小的）小样铺到 size×size。只缩小，不放大。"""
        if src is None:
            return None
        w, h = src.size
        if w <= size and h <= size:
            return src                      # 已经是目标尺寸或更小：原样用，不插值
        return src.resize((size, size), Image.LANCZOS)

    def _zoomed_fallback():
        if zoom > 1.01 and fallback is not None:
            return _fit(_crop_zoom(fallback.convert("RGB")))
        return fallback

    pk = (pack or "").strip()
    if not pk:
        return _zoomed_fallback()
    try:
        d = pbr_texture.pack_dir(pk)
    except Exception:
        return _zoomed_fallback()
    seam = getattr(pbr_texture, "SEAM_SUBDIR", "_seamless")

    def _find(fn: str):
        for p in (os.path.join(d, seam, fn), os.path.join(d, fn)):
            if os.path.isfile(p):
                return p
        return None

    ap, hp = _find("albedo.png"), _find("height.png")
    if not ap and not hp:
        return _zoomed_fallback()
    try:
        if ap:
            col = _fit(_crop_zoom(Image.open(ap).convert("RGB")))
        elif fallback is not None:
            col = _fit(_crop_zoom(fallback.convert("RGB")))
        else:
            return None
        if not hp:
            return col
        h = _fit(_crop_zoom(Image.open(hp).convert("L")))
        ha = np.asarray(h, dtype=np.float32) / 255.0
        # 斜向光照：左上打光，凸起朝光、凹陷背光。用 Sobel 求梯度当法线，
        # 光照幅度压到 ±12（0-255 空间），只做「能看出凹凸」，不做高对比浮雕。
        gx = np.zeros_like(ha)
        gy = np.zeros_like(ha)
        gx[:, 1:-1] = (ha[:, 2:] - ha[:, :-2]) * 0.5
        gy[1:-1, :] = (ha[2:, :] - ha[:-2, :]) * 0.5
        sd = float(np.abs(gx).std() + np.abs(gy).std()) + 1e-6
        gx, gy = gx / sd, gy / sd
        lx, ly, lz = -0.45, -0.60, 0.66
        den = np.sqrt(gx * gx + gy * gy + 1.0)
        shade = (gx * lx + gy * ly + lz) / den
        shade = shade - float(shade.mean())
        shade = np.clip(shade, -2.5, 2.5) * 12.0
        arr = np.asarray(col, dtype=np.float32) + shade[..., None]
        # 凹陷处轻微压暗，让孔洞/裂纹的深度看得见（AO 的温和版）
        from PIL import ImageFilter as _IF
        _h8 = Image.fromarray((np.clip(ha, 0, 1) * 255).astype(np.uint8))
        _hblur = np.asarray(_h8.filter(_IF.GaussianBlur(2.0)), dtype=np.float32) / 255.0
        valley = np.clip(_hblur - ha, 0, None)
        vstd = float(valley.std()) + 1e-6
        arr -= np.clip(valley / vstd, 0, 2)[..., None] * 4.0
        return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")
    except Exception:                                   # noqa: BLE001
        return _zoomed_fallback()


# 2026-12-10 15:1x A 方案总开关（可撤回）：
# True  = 中性方形小样 + 皮草/条纹不送 PBR albedo 面板 + 不再要求复刻条数；
# False = 恢复旧行为（选区形状小样 + PBR 面板 + BAND RHYTHM 硬约束）。
NATURAL_FABRIC_GEN = True
# 2026-12-10 16:3x 用户三条定稿（均可撤回）：
# ① 选区取消亮度/不透明度：生成时不再读取 bright/opacity，按原色、100% 不透明处理。
# ② 多选区/多面料：提示词最高优先级强调“选区必须生成完整”，压缩时也不删。
# ③ 去除选区“外扩一圈 + 羽化”的生成范围：送 AI 的 mask 就是核心选区，不再向外扩。
# 2026-12-10 17:5x 用户撤回③：毛丝断断续续、像被裁一刀后又漏一点。放开送 AI 膨胀，
# 让模型有空间把毛画连续（白底保护/结构门控独立保留，不在本开关内）。
FABRIC_NO_BRIGHT_OPACITY = True
FABRIC_NO_EXPAND = False


_COVERAGE_PRIORITY_PROMPT = (
    "\n\n[COVERAGE COMPLETENESS — HIGHEST PRIORITY]\n"
    "Every selected region must be re-materialed completely. Do not leave any selected pixel "
    "unpainted: no original fabric, no bare leather, no holes, gaps or untouched islands inside "
    "the selection. This applies to EVERY region and EVERY fabric group. If the prompt is long "
    "or anything must be shortened, this rule stays.\n"
)


def _neutral_square_swatch(sw: Image.Image, side: int = 512) -> Image.Image:
    """A 方案：只送「材质本身」，不送「铺在选区里的样子」。

    小样已经烘焙过 scale/rot，这里只居中裁成正方形，保留面料朝向；
    不再按选区宽高比拉伸，避免模型把选区形状的平贴布直接照抄。
    """
    if sw is None:
        return sw
    im = sw.convert("RGB")
    s = min(im.width, im.height)
    x0 = (im.width - s) // 2
    y0 = (im.height - s) // 2
    im = im.crop((x0, y0, x0 + s, y0 + s))
    if im.width != side:
        im = im.resize((side, side), Image.LANCZOS)
    return im


def _draw_direction_guide(im: Image.Image, mask, angle_deg: float = 0.0,
                          color=(0, 0, 0), width: int = 4,
                          length: int = 200) -> Image.Image:
    """在选区外的空白处画一个黑色双向箭头，只表示屏幕空间角度。

    黑色是面料已有的深色，不会被模型当成新的强调色；
    洋红/灰色会污染配色（紫条带 / 整只灰毛）。条带大小/颜色仍由小样 + SCALE 决定。
    """
    if im is None or mask is None:
        return im
    try:
        from PIL import ImageDraw
        import math as _m
        mm = np.asarray(mask)
        if mm.ndim > 2:
            mm = mm[..., 0]
        if mm.dtype != bool and float(mm.max()) > 1.0:
            mm = mm > 127
        else:
            mm = mm.astype(bool)
        if not mm.any():
            return im
        ys, xs = np.nonzero(mm)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        W, H = im.size
        cx = (x0 + x1) / 2.0
        # 优先放在选区下方/上方的空白处，避免箭头压到面料上
        if H - y1 >= 95:
            cy = y1 + 58.0
        elif y0 >= 95:
            cy = y0 - 58.0
        else:
            cy = min(H - 30.0, max(30.0, y1 + 50.0))
        L = float(max(80, min(length, max(80, (x1 - x0) * 0.7))))
        cx = min(W - L / 2.0 - 8, max(L / 2.0 + 8, cx))
        cy = min(H - 12.0, max(12.0, cy))
        th = _m.radians(float(angle_deg))
        dx, dy = _m.cos(th), _m.sin(th)
        layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(layer)
        ax, ay = cx - dx * L / 2.0, cy - dy * L / 2.0
        bx, by = cx + dx * L / 2.0, cy + dy * L / 2.0
        d.line([(ax, ay), (bx, by)], fill=color + (235,), width=width)
        head = max(14.0, min(26.0, L * 0.16))
        base_ang = _m.atan2(dy, dx)
        for s in (-1, 1):
            tip = (cx + s * dx * L / 2.0, cy + s * dy * L / 2.0)
            a0 = base_ang if s > 0 else base_ang + _m.pi
            for da in (_m.radians(152), _m.radians(-152)):
                hx = tip[0] + _m.cos(a0 + da) * head
                hy = tip[1] + _m.sin(a0 + da) * head
                d.line([tip, (hx, hy)], fill=color + (235,), width=width)
        out = Image.alpha_composite(im.convert("RGBA"), layer)
        return out.convert("RGB")
    except Exception:
        return im


def _region_shaped_swatch(sw: Image.Image, mask: np.ndarray | None,
                          long_side: int = 512) -> Image.Image:
    """把已按 scale/rot 烘焙好的小样，铺成**选区自身的宽高比**再送模型。

    2026-12-10 10:25 用户指令②：「需要交给生图模型选区中面料小样的旋转和放大的
    具体数值，和旋转放大完后面料在选区中的样子和颜色。让生图模型在选区中按规定
    数值和选区中面料已经调整好的样子参考生成」。

    原来的图 2 是一张 512² 方图：模型看到的是「一块布的样子」，但要自己换算
    「这块布在 320×180 的鞋头上、按 x0.18 铺开是什么样」。换算这一步模型经常
    做错（把方图整块压进选区、或忽略 scale 重画周期）。这里直接把烘焙后的布
    按选区 bbox 的宽高比平铺、裁出中心，模型看到的图 2 就等于「它在这个选区里
    该有的样子、密度和颜色」，只需 1:1 复刻，不需要再换算。

    注意：sw 必须**已经**是 _bake_swatch_geo 的输出（scale/rot 已烘进像素），
    这里只做 1.0 平铺 + 改宽高比，绝不再乘一次 scale。
    """
    if sw is None:
        return sw
    try:
        w0, h0 = sw.size
        ar = 1.0
        if mask is not None:
            # 2026-12-10 10:30 修正：mask 可能是 PIL Image 或 0/255 数组，
            # `np.asarray(...).astype(bool)` 会把 0 和 255 都当成 True →
            # bbox 变成整张画布 → 宽高比恒为 1，等于没做（首跑三组一张都没变）。
            mm = np.asarray(mask)
            if mm.ndim > 2:
                mm = mm[..., 0]
            if mm.dtype != bool and float(mm.max()) > 1.0:
                mm = mm > 127
            else:
                mm = mm.astype(bool)
            if mm.any():
                ys, xs = np.nonzero(mm)
                bw = int(xs.max() - xs.min() + 1)
                bh = int(ys.max() - ys.min() + 1)
                if bw > 8 and bh > 8:
                    ar = float(bw) / float(bh)
        ar = max(0.25, min(4.0, ar))
        if ar >= 1.0:
            W = int(long_side)
            H = max(64, int(round(long_side / ar)))
        else:
            H = int(long_side)
            W = max(64, int(round(long_side * ar)))
        import render_local as _rl
        lay, _alpha = _rl._pattern_layer(
            sw.convert("RGB"), 1.0, 0.0, 0.0, 0.0, 0, 0, W, H,
            mode="repeat", mirror=True)
        out = lay.convert("RGB")
        if out.size != (w0, h0) and min(out.size) < 64:
            out = out.resize((max(64, W), max(64, H)), Image.LANCZOS)
        return out
    except Exception:                                   # noqa: BLE001
        return sw


def _restore_occluders(img: Image.Image, base: Image.Image,
                       occl: np.ndarray | None) -> Image.Image:
    """
    把遮挡结构（鞋带/扣件/织带/内衬）的像素强制还原成原图。

    合成、AI 重绘、升清这三步都可能把布料糊到鞋带上；这一步是最后一道闸门：
    只要像素属于遮挡结构，就一定回贴原图，面料永远压不到它们身上。
    """
    if occl is None or not occl.any():
        return img
    W, H = base.size
    b = base.convert("RGB")
    if img.size != (W, H):
        b = b.resize(img.size, Image.LANCZOS)
        occl = np.asarray(Image.fromarray((occl * 255).astype(np.uint8))
                          .resize(img.size, Image.NEAREST)) > 127
    if occl.shape != (img.size[1], img.size[0]):
        return img
    from PIL import ImageFilter as _IF
    m = np.asarray(Image.fromarray((occl * 255).astype(np.uint8))
                   .filter(_IF.GaussianBlur(0.8))).astype(np.float32) / 255.0
    m = np.clip(m, 0, 1)[..., None]
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    bb = np.asarray(b).astype(np.float32)
    out = a * (1 - m) + bb * m
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _seam_profile(mat_keys, base_strength: float = 0.8) -> tuple[float, float]:
    """按材质决定「缝线回注」的强度与深度门槛 → (strength, min_depth)。

    物理依据（用户 2026-12-09 反馈"皮毛没有覆盖虚线缝线"）：
      · 长毛 / 横条毛：毛丝 1~2cm 长，细虚线针脚会被整根埋进毛里，本来就不该
        看得见 —— 只保留拼片之间那道深沟（凹陷 20% 以上）的明暗；
      · 短毛 / 羊羔卷 / 抓绒：浅针脚基本被吃掉，只留中等以上的沟槽；
      · 针织 / 网眼：针脚在料面之上，保留细线，但不压那么重；
      · 皮革 / 麂皮 / 漆皮：缝线就是结构本身，按用户设定强度全量回注。
    """
    keys = {str(k or "") for k in (mat_keys or [])}
    if keys & {"fur_long", "fur_stripe"}:
        return 0.45, 0.22
    if keys & {"fur_short", "fleece"}:
        return 0.60, 0.12
    if keys & {"knit_rib", "knit_flat", "mesh_flyknit"}:
        return 0.70, 0.06
    return max(0.0, float(base_strength)), 0.0


def _seam_structure_guard(img: Image.Image, base: Image.Image,
                          region_mask: np.ndarray | None = None,
                          strength: float = 0.8,
                          min_ratio: float = 0.62,
                          max_ratio: float = 1.45,
                          min_depth: float = 0.0) -> Image.Image:
    """把原鞋缝线/沟槽的明暗「比值回注」到新面料上（只传光影，不传颜色）。

    背景（用户 2026-12-09 反馈）：面料替换后，新料会把原鞋面的走线、拼缝、
    压边阴影一起抹平，或者印花无视缝线一路铺过去 —— 视觉上面料和鞋结构
    "打架"，像一张贴纸盖住了结构，物理上不成立。真鞋的每条缝线都是两块料
    的缝合处：图案必须在缝线处断开，缝线压在新料之上且有压痕阴影。

    做法（纯 numpy + Pillow，不引入 scipy）：
      1. 原图亮度 L 与其局部均值 Lb 求差，只取「细线状」的局部极值点，得到
         缝线/沟槽/压边的高频带（大面积的明暗渐变不算，避免糊成脏污）；
      2. 相对亮度比 rel = L / Lb（暗沟 <1、亮车线 >1），钳到 [min,max]；
      3. 只在被改写的区域（region_mask）内按权重把 rel 乘到成片上 ——
         面料自身的颜色、纹理、图案完全保留，缝线的位置/走向/压痕回来。

    幂等性：只在该像素「已被改写」时才回注，原图未动的缝线不会被二次压暗。
    """
    if region_mask is None:
        return img
    try:
        from PIL import ImageFilter as _IF
        if img.size != base.size:
            img = img.resize(base.size, Image.LANCZOS)
        W, H = base.size
        scope = np.asarray(region_mask, dtype=bool)
        if scope.shape != (H, W):
            scope = np.asarray(
                Image.fromarray((scope.astype(np.uint8) * 255))
                .resize((W, H), Image.NEAREST)) > 127
        if not scope.any():
            return img
        b = np.asarray(base.convert("RGB"), dtype=np.float32)
        L = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
        L8 = Image.fromarray(np.clip(L, 0, 255).astype(np.uint8), "L")
        Lb = np.asarray(L8.filter(_IF.GaussianBlur(2.2)), dtype=np.float32)
        amp = np.abs(L - Lb)
        # 阈值随画面亮度自适应：白鞋/米白鞋的缝线反差本来就小，固定阈值会漏。
        thr = float(np.clip(0.045 * float(np.median(L[scope])), 5.0, 14.0))
        # 细线判据：5x5 邻域内的响应极值（缝线 1~3px 宽，大块阴影不是线）
        amp_q = Image.fromarray(
            np.clip(amp * 2.0, 0, 255).astype(np.uint8), "L")
        mx = np.asarray(amp_q.filter(_IF.MaxFilter(5)), dtype=np.float32) / 2.0
        line = (amp >= (mx - 1.0)) & (amp > thr)
        w = np.clip((amp - thr) / max(thr * 1.2, 1e-3), 0.0, 1.0) * line
        w = np.where(scope, w, 0.0).astype(np.float32)
        if int((w > 0).sum()) < 40:           # 找不到成形的缝线，不动成片
            return img
        w = np.asarray(Image.fromarray((np.clip(w, 0, 1) * 255).astype(np.uint8), "L")
                       .filter(_IF.GaussianBlur(0.7)), dtype=np.float32) / 255.0
        rel = np.clip(L / np.maximum(Lb, 8.0), min_ratio, max_ratio)
        # 深度门控（材质相关）：长毛会把细针脚整根埋掉，只有拼片之间的深沟还会
        # 压出凹陷。min_depth 就是这个门槛 —— 浅的虚线针脚直接不回注。
        if min_depth > 0.0:
            _depth = np.abs(1.0 - rel)
            w = w * np.clip((_depth - float(min_depth)) / 0.12, 0.0, 1.0)
        if int((w > 0.02).sum()) < 40:
            return img
        a = np.asarray(img.convert("RGB"), dtype=np.float32)
        gain = 1.0 + (rel - 1.0) * (w * float(strength))
        out = a * gain[..., None]
        sys.stderr.write(
            f"  [缝线回注] 结构明暗回注 {int((w > 0.02).sum())}px "
            f"strength={float(strength):.2f} thr={thr:.1f}\n")
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    except Exception as e:                                   # noqa: BLE001
        sys.stderr.write(f"  [缝线回注] 跳过: {type(e).__name__}: {e}\n")
        return img


def _pbr_will_hit(groups: list, req: dict) -> bool:
    """预检：这一单会不会走本地 PBR。

    用途：PBR 自带 partmodel.split_panels 按鞋子真实结构精确拆选区，
    不需要（也不应该）再被 structure_expand.refine_groups 粗暴扩大——
    两代结构约束叠加会把选区推过网布/皮革边界，产生"选区外残留面料"
    和锯齿毛刺。这里提前判定，让 _prepare_groups 在 PBR 单里跳过精炼。

    判定条件与 _pbr_local_final / _try_pbr 完全一致，只是不做重活：
    - 开关 FABRIC_PBR_LOCAL 未关、请求未传 pbr_local=false、非 direct
    - 每组面料都能解析出白名单内的材质类型
    """
    if not (PBR_LOCAL_ON and req.get("pbr_local") is not False and not req.get("direct")):
        return False
    if not groups or not _PBR_TEXTURE_OK:
        return False
    try:
        for g in groups:
            fab_b64 = g.get("fabric") or ""
            fab = Handler._decode_image(fab_b64)
            if fab is None:
                return False
            mt = fabric_material.resolve_material(
                fab, name=g.get("mat_name") or "", category=g.get("mat_category") or "")
            if mt.get("type") not in PBR_LOCAL_KINDS:
                return False
    except Exception:
        return False
    return True


def _pbr_local_final(base: Image.Image, groups: list, occl,
                     fabrics: list, req: dict, base_bytes: bytes | None = None):
    """
    本地 PBR 贴面：材质包 + 确定性合成，**不调 AI**。

    只在「所有组都是 mesh / knit」时生效 —— 混合选区（比如一片网布 + 一片皮革）
    会退化成半张图两套质感，宁可交回 AI 链路统一处理。

    流程：材质包合成（区域外原图）→ 遮挡结构回贴 → 区域硬约束校验。
    返回 (Image, meta)；不适用或不可用时 (None, None)。
    """
    if not _PBR_TEXTURE_OK or not groups or len(fabrics) != len(groups):
        return None, None
    want = req.get("pbr_pack") or None
    if want and want not in pbr_texture.list_packs():
        # 包名写错不该拖垮整单：记日志、回落默认包，别白跑一遍 AI
        sys.stderr.write(
            f"  [本地PBR] 材质包不存在：{want}（可选 {pbr_texture.list_packs()}），改用默认包\n")
        want = None
    # 鞋子原本的结构（mesh / leather / trim / lining …）。refine 阶段已经算过
    # 这次调用走缓存，不会多发请求；拿不到就按单块处理。
    mats = {}
    if partmodel is not None and base_bytes:
        try:
            mats = structure_expand.fetch_material_masks(base_bytes, base.size) or {}
        except Exception as e:                              # noqa: BLE001
            sys.stderr.write(f"  [部件] 结构 mask 不可用: {type(e).__name__}: {e}\n")
            mats = {}

    W0, H0 = base.size
    shoe = None
    if mats:
        shoe = np.zeros((H0, W0), bool)
        for _m in mats.values():
            shoe |= _m
        if not shoe.any():
            shoe = None
    gs = []
    for g, fab in zip(groups, fabrics):
        if fab is None:
            return None, None
        name, cat = g.get("mat_name") or "", g.get("mat_category") or ""
        try:
            mt = fabric_material.resolve_material(fab, name=name, category=cat)
        except Exception:
            return None, None
        if mt.get("type") not in PBR_LOCAL_KINDS:
            sys.stderr.write(
                f"  [本地PBR] 组「{g.get('name')}」材质={mt.get('type')}（不在本地合成白名单）→ 走 AI 链路\n")
            return None, None
        # 前端点哪块面料就带哪套包（pbr_pack），没带才按分类/名字猜；
        # 连分类都没带（用户自己拖进来的图片）时，用判定出的材质类型兜底选同类包
        cat_hint = cat or TYPE_TO_CATEGORY.get(mt.get("type") or "", "")
        # 前端「图案调整」的数值原样带进本地合成（和 render_local 同一套语义）：
        #   缩放 → 平铺周期 = 面料短边 × scale；锚点 → 相位；旋转 → 图案旋转；
        #   透明度 → 与原图混合比例。不传就会一直按材质包固定 tile 出图，
        #   网页里怎么调都不生效 —— 这正是本次要修的。
        sc = g.get("scale")
        _mk = g.get("mask")
        polys = g.get("polys")
        pack_name = pbr_texture.resolve_pack(fab, name, cat_hint,
                                             pack=g.get("pbr_pack") or want)
        # 只有带孔洞（alpha）的包才做「按部件改孔径/密度」——印花面料的图案
        # 换块件就缩放会变成"两件不同的布"，那是另一回事。
        # 判定"带孔洞的织物"：有 alpha 透明贴图，或材质本身就是网眼/针织/皮草
        # （这些包的孔洞是烤进 albedo 的，没有 alpha 通道）。只有它们才按部件
        # 改孔径/密度 —— 印花面料换块件就缩放，会变成"两件不同的布"。
        _hay = f"{pack_name} {cat} {name}".lower()
        _POROUS = ("mesh", "knit", "fur", "boucle", "网眼", "网布", "针织", "皮草", "圈圈")
        has_holes = any(t in _hay for t in _POROUS)
        if not has_holes:
            try:
                has_holes = pbr_texture.load_maps(pack_name).get("alpha") is not None
            except Exception:                               # noqa: BLE001
                has_holes = False
        user_rot = float(g.get("rot") or 0.0)
        base_entry = {
            "name": g.get("name"),
            "pack": pack_name,
            "scale": float(sc) if sc else None,
            "fab_short": int(min(fab.size)),
            "ox": g.get("ox"), "oy": g.get("oy"),
            "opacity": float(1.0 if g.get("opacity") is None else g.get("opacity")),
            # 明暗：这一组面料的亮度系数（1=原色）。PBR 里乘在 albedo 上，
            # 面料变亮/变暗，孔洞与褶皱结构不变 —— 和网页滑杆同一个意思
            "bright": float(1.0 if g.get("bright") is None else g.get("bright")),
            # 循环 / 单图：循环模式走四方连续贴图，单图模式只贴一张
            "mode": g.get("mode") or "repeat",
        }

        # ---- 按鞋子原本的结构切开 ----
        # 用户原话：「选区选中了网面和鞋头，替换的面料要根据鞋子原本的款式结构
        # 更改不同的角度和 3d 效果」。所以一个选区要拆成几块，每块拿到自己的
        # 主轴角度、曲率各向异性和边缘关系，而不是整片一套参数。
        gm = _mk
        if gm is None and polys:
            try:
                gm = render_local._rasterize(polys, W0, H0, smooth=0)
            except Exception:
                gm = None
        panels = None
        if partmodel is not None and gm is not None and gm.any():
            try:
                panels = partmodel.split_panels(gm, mats)
            except Exception as e:                          # noqa: BLE001
                sys.stderr.write(f"  [部件] 拆分失败（按整片渲染）: {type(e).__name__}: {e}\n")
                panels = None
        if not panels:
            panels = [(None, None)]

        if len(panels) > 1:
            # 每块的角度 = 用户设定的旋转 + 本件主轴与整个选区主轴的夹角。
            # 图案/孔洞于是顺着**这块裁片**的方向走，而不是全鞋一套网格。
            g_ax = 0.0
            try:
                g_ax = float(partmodel._pca_axis(gm)[0])
            except Exception:
                g_ax = 0.0
            info = []
            for pm, part in panels:
                rot_g = user_rot
                if part:
                    try:
                        d = math.degrees(float(part.get("axis") or 0.0) - g_ax)
                    except Exception:
                        d = 0.0
                    # 接近正方的件主轴没有意义，别拿噪声转图案
                    # 只有"够细长、够大"的件才按自己的主轴转：小碎块的主轴
                    # 全是噪声，转了就是打补丁；40° 也太猛，压到 25°。
                    if (float(part.get("ratio") or 1.0) > 1.5
                            and pm is not None
                            and int(pm.sum()) > 0.15 * float(gm.sum())):
                        d = max(-25.0, min(25.0, d))
                        rot_g = user_rot + d
                e = dict(base_entry, rot=rot_g, part=part,
                         mask=pm, polys=None if pm is not None else polys)
                if partmodel is not None and pm is not None:
                    try:
                        e["pfield"] = partmodel.field(pm, shoe)
                    except Exception:                       # noqa: BLE001
                        pass
                # 孔径/密度按部件走（参考图：鞋头孔小而密、鞋身孔大而开、后跟实心）
                if part and has_holes:
                    _sc0 = base_entry.get("scale")
                    if _sc0:
                        e["scale"] = float(_sc0) * float(part.get("tile") or 1.0)
                    e["hole_gain"] = float(part.get("open") or 1.0)
                gs.append(e)
                info.append(f"{part.get('label') if part else '整片'}"
                            f"(rot{rot_g:+.0f}° 曲率{part.get('curv_u') if part else '-'}/"
                            f"{part.get('curv_v') if part else '-'})")
            sys.stderr.write(f"  [部件] 「{g.get('name')}」跨 {len(panels)} 块结构 → "
                             + " / ".join(info) + "\n")
        else:
            pm, part = panels[0]
            single = dict(base_entry, rot=user_rot, part=part,
                          # 有像素掩膜就只按掩膜渲染：polys 会把凹口/孔洞填平
                          mask=(pm if pm is not None else _mk),
                          polys=None if (pm is not None or _mk is not None) else polys)
            # 位置场：同一片布从鞋头铺到鞋腰，wrap/曲率/孔径沿位置连续变化
            if partmodel is not None and gm is not None and gm.any():
                try:
                    single["pfield"] = partmodel.field(gm, shoe)
                except Exception as e:                      # noqa: BLE001
                    sys.stderr.write(f"  [部件] 位置场失败: {type(e).__name__}: {e}\n")
            if part and has_holes and single.get("pfield") is None:
                # 有位置场时孔径由场逐像素给，这里不再整体乘一遍
                _sc0 = base_entry.get("scale")
                if _sc0:
                    single["scale"] = float(_sc0) * float(part.get("tile") or 1.0)
                single["hole_gain"] = float(part.get("open") or 1.0)
            gs.append(single)

    t0 = time.time()
    # 「清晰度」下拉全局生效：本地 PBR 以前写死 2048，选 4K 也只出 2K。
    # 仍遵守「只放大不缩小原图」，避免把用户上传的大图降采样。
    _q_px = {"1k": 1024, "2k": 2048, "4k": 4096}.get(str(req.get("quality") or "").lower())
    out_px = max(int(_q_px or PBR_LOCAL_OUT), max(base.size))
    out, meta = pbr_texture.render_groups(
        base, gs, out_size=out_px, occl=occl, return_meta=True)
    # 遮挡结构（鞋带/扣件/内衬）像素级回贴：面料永远压不到它们身上
    out = _restore_occluders(out, base, occl)
    # 区域硬约束：区域外强制回贴原图（2K 下用原图升采样比对 + 回贴）
    vl = _verify_region_lock(out, base, groups)
    out = vl["img"]

    meta["ms_render"] = round((time.time() - t0) * 1000)
    meta["outside_changed_px"] = vl["outside_changed_px"]
    sys.stderr.write(
        f"  [本地PBR] pack={[m['pack'] for m in meta['groups']]} "
        f"tile={[m['tile'] for m in meta['groups']]} "
        f"rot={[m.get('rot') for m in meta['groups']]} "
        f"明暗={[m.get('bright') for m in meta['groups']]} "
        f"out={out.size} "
        f"区域={meta['groups'][0]['bbox'] if meta['groups'] else '-'} "
        f"耗时={meta['ms_render']}ms 区域外改动={vl['outside_changed_px']}px\n")
    return out, meta


def _fabric_block_from_composite(composite: Image.Image, groups: list) -> str:
    """
    以「编辑好的贴图」为唯一依据识别面料（用户要求「以贴图为准」）：
    直接统计选区像素的主色，生成简短说明塞进阶段一提示词。
    """
    W, H = composite.size
    mask = _total_region_mask(groups, W, H)
    arr = np.asarray(composite.convert("RGB"))
    lines = []
    for g in groups:
        polys = g.get("polys") or []
        gm = np.zeros((H, W), dtype=bool)
        for p in polys:
            if isinstance(p, (list, tuple)) and len(p) >= 3:
                gm |= render_local._rasterize([p], W, H)
        gm &= mask
        if not gm.any():
            continue
        pix = arr[gm]
        if pix.shape[0] > 20000:
            pix = pix[np.linspace(0, pix.shape[0] - 1, 20000).astype(int)]
        q = (pix // 32 * 32).astype(np.uint8)
        uniq, cnt = np.unique(q.reshape(-1, 3), axis=0, return_counts=True)
        order = np.argsort(-cnt)[:4]
        cols = []
        for i in order:
            r, gg, b = (int(x) for x in uniq[i])
            cols.append("#%02X%02X%02X (%d%%)" % (r, gg, b, round(100 * cnt[i] / len(pix))))
        lines.append("Region %s: fabric colours measured from Figure 1: %s. Reproduce exactly."
                     % (g.get("name") or "area", ", ".join(cols)))
    return ("[FABRIC SPEC — MEASURED FROM FIGURE 1, THE EDITED IMAGE]\n" + "\n".join(lines)) if lines else ""


def _gauss_rgb(a: np.ndarray, sigma: float) -> np.ndarray:
    """对 HxWx3 浮点数组做高斯模糊（PIL，避免依赖 scipy）。"""
    from PIL import ImageFilter as _IF
    a8 = np.clip(a, 0, 255).astype(np.uint8)
    return np.asarray(
        Image.fromarray(a8).filter(_IF.GaussianBlur(max(0.5, float(sigma))))
    ).astype(np.float32)


def _reflow_modelhigh(model_out: Image.Image, ref: Image.Image, keep_outside: Image.Image,
                      groups: list, src_wh: tuple, out_wh: tuple | None = None,
                      hf: float = 1.0, sigma_ratio: float = 90.0,
                      feather_px: float = 1.4,
                      shape_from_model: bool = False) -> Image.Image:
    """
    选区内：低频（光影 / 色调 / 图案布局）来自 ref，高频（纹理细节 / 真实感）来自 model_out。
    选区外：完全来自 keep_outside，AI 一律不许越界。

    阶段一：ref=贴图(composite)，sigma_ratio 小(≈25) → 只锁大块光影，中高频交给模型消除贴纸感。
    阶段二：ref=阶段一结果，sigma_ratio 大(≈90) → 锁到图案中频，只取升清高频细节。

    shape_from_model=True（阶段一）：选区内直接用模型的输出，只做很轻的色调锚定。
    旧的 lowR 来自贴图、覆盖整个选区，会把模型重建的鞋面轮廓重新拉回矩形贴片；
    开启后形状完全由模型按 mask 决定，才真正「按选区生成」。区域外仍严格冻结。
    """
    from PIL import ImageFilter as _IF
    W, H = src_wh
    Wo, Ho = out_wh or model_out.size
    sx, sy = Wo / W, Ho / H
    polys = []
    for g in groups:
        for p in (g.get("polys") or []):
            if isinstance(p, (list, tuple)) and len(p) >= 3:
                polys.append([(x * sx, y * sy) for (x, y) in p])
    if not polys:
        return model_out.convert("RGB").resize((Wo, Ho), Image.LANCZOS)
    mask = render_local._rasterize(polys, Wo, Ho)
    if not mask.any():
        return keep_outside.convert("RGB").resize((Wo, Ho), Image.LANCZOS)

    def _rs(im):
        return np.asarray(im.convert("RGB").resize((Wo, Ho), Image.LANCZOS)).astype(np.float32)

    M, R, K = _rs(model_out), _rs(ref), _rs(keep_outside)
    ys, xs = np.where(mask)
    short = int(max(8, min(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1)))
    sigma = float(max(2.0, short / max(4.0, float(sigma_ratio))))
    if shape_from_model:
        # 形状由模型定：只把模型输出的平均色 lightly 拉向贴图（防整体跑色），
        # 不引入贴图的低频空间分布 —— 那会把矩形边界重新灌回来。
        model_mean = M[mask].mean(axis=0)
        ref_mean = R[mask].mean(axis=0)
        drift = np.clip(ref_mean - model_mean, -12.0, 12.0) * 0.35
        mixed = M + drift[None, None, :]
    else:
        lowR = _gauss_rgb(R, sigma)
        lowM = _gauss_rgb(M, sigma)
        mixed = lowR + float(hf) * (M - lowM)

    ma = Image.fromarray((mask * 255).astype(np.uint8)).filter(_IF.GaussianBlur(max(0.5, feather_px)))
    a = np.asarray(ma).astype(np.float32) / 255.0
    # 区域外强制 alpha=0（羽化只向内作用，不许 AI 越界发光）
    a[~mask] = 0.0
    a = a[..., None]
    out = K * (1 - a) + mixed * a
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))


def _compose_mesh_final(model_out: Image.Image, base: Image.Image,
                        group_infos: list) -> Image.Image:
    """
    模型重绘后，对每个 mesh group 跑 recompose.merge：
      - 硬孔洞接管（hole 位置完全用代码结构，模型不能改）
      - 高频回注（抵消模型涂抹织纹）
      - LAB 颜色锁定
    """
    if not _NEW_PBR_OK or not group_infos:
        return model_out
    final = model_out
    out_W, out_H = final.size
    for ctx in group_infos:
        try:
            struct_img = ctx["struct_img"]
            polys = ctx["polys"]
            # 2K/4K：struct_img 是在 base 尺寸上渲染的，升采样到模型输出分辨率
            if struct_img.size != (out_W, out_H):
                sx, sy = out_W / struct_img.size[0], out_H / struct_img.size[1]
                struct_img = struct_img.resize((out_W, out_H), Image.LANCZOS)
                polys = [[(x * sx, y * sy) for (x, y) in p] for p in polys]
            final, _met = recompose.merge(
                final, struct_img, final, polys, ctx["info"],
                hf_mix=0.85, hard_holes=True, color_lock=True,
            )
        except Exception as e:
            sys.stderr.write(f"  recompose 失败(跳过该组): {e}\n")
    return final


def _transform_lock_block(groups: list[dict]) -> str:
    """把「图案调整」的数值写进提示词，明确要求模型按图2 的缩放/旋转/透明度重绘。"""
    lines = []
    for g in groups:
        try:
            sc = float(g.get("scale") or 0)
            rot = float(g.get("rot") or 0)
            op = g.get("opacity")
            op = 1.0 if op is None else float(op)
            br = g.get("bright")
            br = 1.0 if br is None else float(br)
        except Exception:
            continue
        if sc <= 0:
            continue
        line = (
            f'  {g.get("name") or "material"}: pattern scale ×{sc:.3f}, '
            f'rotation {rot:+.1f}° clockwise, opacity {op * 100:.0f}%'
        )
        if abs(br - 1.0) >= 0.01:
            line += f', brightness ×{br:.2f} (fabric only — do not relight the shoe)'
        lines.append(line + '.')
    if not lines:
        return ""
    return (
        "[PATTERN TRANSFORM LOCK — measured from the editor and already baked into Figure 2]\n"
        + "\n".join(lines) +
        "\n  The motif in Figure 2 already reflects these exact values. Reproduce that size,\n"
        "  angle and opacity one-to-one; never re-tile at another scale, rotate, mirror, or\n"
        "  strengthen/weaken the pattern."
    )


def _b64_to_image(s: str) -> Image.Image | None:
    """dataURL / 纯 base64 → PIL RGB。解析失败返回 None（不抛）。"""
    if not s:
        return None
    try:
        if s.startswith("data:"):
            s = s.split(",", 1)[-1]
        return Image.open(io.BytesIO(base64.b64decode(s))).convert("RGB")
    except Exception:
        return None


def _motif_period(gray: np.ndarray, lo_frac: float = 0.02) -> float | None:
    """
    用自相关估计**面料小样**的主周期（像素）。纯色 / 无周期返回 None。

    为什么只在小样上量、不在 composite 上量：composite 里有鞋体明暗、拼缝、
    鞋带和印刷文字，低频结构会把自相关压成一条单调下降的曲线 —— 实测点阵
    面料在 composite 上完全测不出峰（值 0.10 且不构成局部极大）。小样是干净
    的周期纹理，峰值稳定（实测 waffle 网布 49px）。

    返回的是「小样像素周期」，调用方再乘 scale 换算到鞋面实际周期。
    """
    a = np.asarray(gray, dtype=np.float32)
    h, w = a.shape
    if min(h, w) < 32:
        return None
    a = a - float(a.mean())
    F = np.fft.rfft2(a)
    ac = np.fft.irfft2(F * np.conj(F), s=(h, w))
    ac0 = float(ac[0, 0])
    if not np.isfinite(ac0) or ac0 <= 1e-6:
        return None
    acn = ac / ac0
    acn[0, 0] = 0.0
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(yy, xx)
    maxr = min(h, w) // 2
    ri = np.round(r).astype(int)
    ok = ri <= maxr
    s = np.bincount(ri[ok], weights=acn[ok], minlength=maxr + 1)
    c = np.bincount(ri[ok], minlength=maxr + 1)
    p = s / np.maximum(c, 1)
    p = np.convolve(p, np.ones(3) / 3.0, mode="same")
    lo = max(4, int(min(h, w) * lo_frac))
    hi = maxr
    if hi <= lo + 2:
        return None
    top = float(p[lo:hi].max())
    if top < 0.05:
        return None
    th = max(0.05, 0.45 * top)
    for i in range(lo + 1, hi - 1):
        if p[i] >= p[i - 1] and p[i] >= p[i + 1] and p[i] >= th:
            return float(i)
    return None


def _weave_struct_from_ao(ao_gray: np.ndarray, swatch_min_side: int = 512) -> np.ndarray:
    """
    从面料 AO 通道提取「经纬上下层」结构信号（供织纹保真回注）。

    编织面料的结构不是平涂色块，而是纱线相互压叠：人字纹/帆布的交叠处、
    针织线圈的套穿处都是凹下去、被遮蔽的 —— AO 图上就是暗处。albedo 只带
    颜色明暗，模型会把交织画成平面花纹；AO 的残差才带真实的「谁压着谁」。

    返回零均值浮点残差（正=纱线凸出、负=交叠凹陷），单位和像素亮度一致。
    先轻度模糊去 AO 噪点，再减掉大尺度基底，只留纱线级结构。
    """
    a = np.asarray(ao_gray, dtype=np.float32)
    if a.ndim == 3:
        a = a.mean(axis=-1)
    a = recompose._blur(a, 1.2)
    base_sigma = max(12.0, min(64.0, float(swatch_min_side) / 8.0))
    st = a - recompose._blur(a, base_sigma)
    # 各面料 AO 对比度差异极大（实测 std 41~68），不归一化会有的过冲、
    # 有的没感觉。统一到 LAB 亮度尺度，让 ao_gain 成为直观的强度旋钮。
    sd = float(st.std())
    if sd > 1e-3:
        st = st / sd * 18.0
    return np.clip(st, -60.0, 60.0)


def _weave_material(pack: str, mat_name: str, mat_category: str) -> bool:
    """是否走「上下层结构」回注：真编织/针织/网布走，皮革压花/麂皮/毛绒不走。"""
    cat = (mat_category or "").strip()
    if cat in ("皮革", "麂皮", "皮草"):
        return False
    if not pack:
        return False
    kw = ("编织", "针织", "人字", "亚麻", "牛仔", "帆布", "草编", "藤织",
          "织纹", "网眼", "华夫格", "织带", "牛津")
    return cat in ("纺织", "网布") or any(k in (mat_name or "") for k in kw)


def _structure_driven_warp(hf: np.ndarray, guide_lum: np.ndarray,
                           mask: np.ndarray, sigma: float = 26.0,
                           amp: float = 1.0,
                           scale_var: float = 0.0) -> np.ndarray:
    """
    让回注的织纹「顺着鞋面光影」而不是均匀平铺（消除贴图感）。

    只调织纹**高频**的对比，不动 AI 的低频光影（褶皱/受光本身在低频里）。
    真实面料贴在三维曲面上：迎光面织纹清晰、背光/凹陷处织纹对比被压低
    （暗部细节被人眼和镜头一起吞掉）。若全图高频等强，就像把花纹平贴上去。
    这里用 AI 成片的低频明度做逐像素增益：亮处≈1、暗处压到 1-amp，得到
    与结构起伏一致的变化，且不会像几何位移那样在强边缘把织纹拉花。

    hf        : HxW 织纹高频（lab_ref.L - blur(lab_ref.L)）
    guide_lum : HxW 引导明度（AI 成片低频，光影/结构都在里面）
    mask      : HxW 本组选区
    sigma     : 引导低频尺度（褶皱尺度，非织纹尺度）
    amp       : 对比调制强度（0 = 不调制，1 = 暗处织纹对比减半）
    scale_var : 曲率换形强度（0 = 不换形；0.15 = 亮暗处织纹尺度差 ±15%）
    """
    if amp <= 0 and scale_var <= 0:
        return hf
    try:
        g = recompose._blur(np.asarray(guide_lum, dtype=np.float32), sigma)
    except Exception:                                    # noqa: BLE001
        return hf
    # 归一化到 0..1：以选区内 P5~P95 拉伸，避免绝对亮度影响
    lo = float(np.percentile(g[mask > 0.5], 5)) if (mask > 0.5).any() else float(g.min())
    hi = float(np.percentile(g[mask > 0.5], 95)) if (mask > 0.5).any() else float(g.max())
    t = np.clip((g - lo) / max(1.0, hi - lo), 0.0, 1.0)
    a = np.clip(recompose._feather_mask(mask.astype(np.float32), border_px=4.0), 0, 1)

    out = hf
    # ---- 曲率换形：真实面料贴曲面时迎光面织纹被拉大、侧掠/背光处被压密 ----
    # 用「缓慢变化的缩放」重采样，而不是位移场：位移场在拼缝的强明暗跳变处
    # 会把织纹拉成水波（历史 bug），缩放场对相位不敏感，只改变密度，安全。
    if scale_var > 0:
        try:
            ys, xs = np.nonzero(mask > 0.5)
            if xs.size:
                cx, cy = float(xs.mean()), float(ys.mean())
                # t=1(亮) -> 1+var（放大）；t=0(暗) -> 1-var（压密）
                s = 1.0 + float(scale_var) * (t - 0.5) * 2.0
                s = 1.0 + (s - 1.0) * a              # 边界外 s=1，不碰相邻组
                h, w = out.shape[:2]
                yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
                uu = (xx - cx) / s + cx
                vv = (yy - cy) / s + cy
                out = render_local._bilerp(
                    np.asarray(out, dtype=np.float32)[..., None], uu, vv)[..., 0]
        except Exception as e:                           # noqa: BLE001
            sys.stderr.write(f"  [织纹保真] 曲率换形失败，保留原织纹: "
                             f"{type(e).__name__}: {e}\n")
            out = hf

    if amp <= 0:
        return out
    # 亮处 1.0、暗处 (1-amp*0.9)；用 sqrt 让中高光不塌
    gain = (1.0 - amp * 0.9) + amp * 0.9 * np.sqrt(t)
    gain = 1.0 + (gain - 1.0) * a                        # 边界外=1，不影响相邻组
    return out * gain


def _contact_edge_shade_lab(lab: np.ndarray, mask: np.ndarray,
                            guide_lum: np.ndarray, strength: float = 1.0,
                            border_px: float = 7.0) -> np.ndarray:
    """
    面料与原有结构交界处的接触阴影 / 压边高光（厚度感），直接改 LAB.L。

    面料「压进」鞋面时，边界内侧会有一圈沿光照方向的暗边（面料搭在结构上
    的自遮蔽）。用 mask 边界距离带 + 引导明度梯度方向合成，只在边界内侧
    border_px 内生效，选区中心完全不动 —— 面料不再是一张平贴纸。
    """
    if strength <= 0:
        return lab
    # 边界内侧带：mask 减去腐蚀后的内核。_feather_mask 内部强制 alpha=1，
    # 不能直接用 mask-feather（恒为 0）；这里用 PIL MinFilter 做腐蚀。
    try:
        from PIL import ImageFilter as _IF
        m0 = np.asarray(mask) > 0.5
        k = max(3, int(round(border_px * 2 + 1)))
        if k % 2 == 0:
            k += 1
        eroded = np.asarray(
            Image.fromarray((m0 * 255).astype(np.uint8)).filter(_IF.MinFilter(k))
        ) > 127
        # 距离衰减：用多次腐蚀做 1→0 的梯度（越靠里越弱）
        band = np.asarray(m0, dtype=np.float32)
        acc = np.zeros_like(band)
        cur = m0.copy()
        for _ in range(max(1, int(np.ceil(border_px)))):
            cur = np.asarray(
                Image.fromarray((cur * 255).astype(np.uint8)).filter(_IF.MinFilter(3))
            ) > 127
            acc += cur.astype(np.float32)
        band = band - acc / max(1, int(np.ceil(border_px)))
        band = np.clip(band, 0, 1) * m0
    except Exception:                                    # noqa: BLE001
        return lab
    if not band.any():
        return lab
    g = recompose._blur(np.asarray(guide_lum, dtype=np.float32), 14.0)
    gy, gx = np.gradient(g)
    my, mx = np.gradient(mask.astype(np.float32))
    nl = np.hypot(my, mx) + 1e-6
    nx, ny = mx / nl, my / nl                             # 边界法线（指向外）
    gl = np.hypot(gx, gy) + 1e-6
    lx, ly = gx / gl, gy / gl                             # 光从明度降向射来
    facing = nx * lx + ny * ly
    # 接触阴影：整圈压暗（面料厚度搭在相邻结构上），背光侧更深；
    # 迎光侧给一道极窄亮边（布边受光），共同构成「嵌进去」的立体落差。
    shade = (0.45 + 0.55 * np.clip(-facing, 0, 1)) * band * float(strength) * 12.0
    rim = np.clip(facing, 0, 1) * band * float(strength) * 4.0
    out = lab.copy()
    out[..., 0] = out[..., 0] - shade + rim
    return out


def _match_region_acutance(img: Image.Image, base: Image.Image, groups: list,
                           max_amount: float = 0.45) -> tuple[Image.Image, dict]:
    """
    让选区内（AI 生成 + 回注织纹）的锐度对齐周围真实照片。

    痛点：选区外是原照片（真实镜头锐度 + 传感器颗粒），选区内是模型出图，
    天生偏软。两块并排时，选区就像「糊了一块贴纸」。这里量出选区内部与
    紧邻外圈的梯度能量（acutance）差距，只对缺口部分做 unsharp，做到
    「带内和带外一样收紧」，不会过锐出白边（只看缺口，不无脑加锐）。

    仅动选区内；色相/饱和不受影响；任一环节失败原样返回。
    """
    meta = {"enabled": False, "groups": 0, "amount": 0.0}
    try:
        from PIL import ImageFilter
        W, H = base.size
        if img.size != (W, H):
            img = img.resize((W, H), Image.LANCZOS)
        gray = np.asarray(img.convert("L"), dtype=np.float32)
        acu = np.zeros_like(gray)
        acu[:, :-1] += np.abs(np.diff(gray, axis=1))
        acu[:-1, :] += np.abs(np.diff(gray, axis=0))
        # 锐度基准必须取「原照片」，不能取当前成片：多选区把整只鞋铺满时，
        # 选区外圈已经是另一块 AI 选区（同样偏软）或者纯白背景，拿它当基准
        # 只会得出「已经很锐」的结论 —— 实测 a_out/a_in=0.35 直接跳过，
        # 这个 pass 在最需要它的时候从来没生效过。
        gbase = np.asarray(base.convert("L"), dtype=np.float32)
        acu_b = np.zeros_like(gbase)
        acu_b[:, :-1] += np.abs(np.diff(gbase, axis=1))
        acu_b[:-1, :] += np.abs(np.diff(gbase, axis=0))
        body_b = gbase < 240                 # 原照片的非背景区，作最后一级退路
        total = _total_region_mask(groups, W, H)
        if not total.any():
            return img, meta

        work = np.asarray(img.convert("RGB")).astype(np.float32)
        applied, peak = 0, 0.0
        for g in groups:
            gm, area, _ = _group_mask(base, g)
            if gm is None or area < 64:
                continue
            # 选区内部（腐蚀掉边界带，避免把接缝算进锐度）
            inner = np.asarray(
                Image.fromarray((gm * 255).astype(np.uint8))
                .filter(ImageFilter.MinFilter(7))) > 127
            # 紧邻外圈（膨胀 - 自身）：同材质/同光照的真实照片锐度基准
            ring = (np.asarray(
                Image.fromarray((gm * 255).astype(np.uint8))
                .filter(ImageFilter.MaxFilter(15))) > 127) & ~gm
            if inner.sum() < 64 or ring.sum() < 64:
                continue
            a_in = float(acu[inner].mean())
            a_out = float(acu_b[ring].mean())
            if a_out <= 1e-3:
                # 外圈落在白背景上（整鞋都被选区的常见情形）：
                # 退到「原照片整只鞋的锐度」当基准
                a_out = float(acu_b[body_b].mean()) if body_b.any() else 0.0
            if a_out <= 1e-3:
                continue
            ratio = a_out / max(a_in, 1e-3)
            if ratio <= 1.06:
                continue                      # 已经不软，不无谓加锐
            # 单次 unsharp 常常补不满（回注后高频能量比原照片低不少），
            # 最多两轮：每轮重新量剩余缺口，只补缺的部分，避免一刀过锐出白边。
            w = np.clip(recompose._feather_mask(gm, border_px=2.0), 0, 1)[..., None]
            used = 0.0
            for _round in range(2):
                cur_img = Image.fromarray(np.clip(work, 0, 255).astype(np.uint8))
                g2 = np.asarray(cur_img.convert("L"), dtype=np.float32)
                ac2 = np.zeros_like(g2)
                ac2[:, :-1] += np.abs(np.diff(g2, axis=1))
                ac2[:-1, :] += np.abs(np.diff(g2, axis=0))
                gap = a_out / max(float(ac2[inner].mean()), 1e-3)
                if gap <= 1.05:
                    break
                step = min(max_amount, (gap - 1.0) * 1.2)
                if step <= 0.02:
                    break
                sharp = np.asarray(
                    cur_img.filter(ImageFilter.UnsharpMask(
                        radius=1.1, percent=int(round(step * 160)),
                        threshold=2)).convert("RGB")).astype(np.float32)
                work = work * (1.0 - w) + sharp * w
                used = max(used, step)
            if used > 0.02:
                applied += 1
                peak = max(peak, used)
        if not applied:
            return img, meta
        meta = {"enabled": True, "groups": applied, "amount": round(peak, 2)}
        return Image.fromarray(np.clip(work, 0, 255).astype(np.uint8)), meta
    except Exception as e:                                   # noqa: BLE001
        sys.stderr.write(f"  [锐度对齐] 失败，保留原样: {type(e).__name__}: {e}\n")
        return img, meta


def _aniso_noise(h: int, w: int, seed: int = 0) -> np.ndarray:
    """各向异性噪声（-1~1，已标准化）。

    绒毛不是均匀颗粒：它是一簇一簇、方向不一的丝。所以不能用白噪声或各向同性
    高斯噪声（那就是"磨砂感"，不是"毛"）。做法是分别在纵向、横向拉长两组噪声，
    再用一张更低的频场决定每个位置主要由哪一个方向主导 —— 方向就变得不规律。
    """
    rng = np.random.default_rng(int(seed) & 0x7FFFFFFF)

    def _up(rows: int, cols: int) -> np.ndarray:
        rows, cols = max(2, int(rows)), max(2, int(cols))
        a = rng.standard_normal((rows, cols)).astype(np.float32)
        a = np.clip(128 + a * 26.0, 0, 255).astype(np.uint8)
        return np.asarray(Image.fromarray(a).resize((w, h), Image.BICUBIC),
                          dtype=np.float32)

    v = _up(h / 9.0, w / 1.6)      # 竖向拉长 → 立起来的毛丝
    hz = _up(h / 1.6, w / 9.0)     # 横向拉长 → 倒伏的毛丝
    sel = _up(h / 14.0, w / 14.0)  # 方向选择场（更低频）
    sel = (sel - sel.min()) / (float(np.ptp(sel)) + 1e-6)
    out = v * sel + hz * (1.0 - sel)
    return (out - out.mean()) / (float(out.std()) + 1e-6)


def _inner_level(mask: np.ndarray, r: int) -> np.ndarray:
    """mask 内每个像素到边界的距离（封顶 r）——用来在选区内缘做厚度阴影。"""
    lev = np.zeros(mask.shape, np.float32)
    cur = mask.copy()
    for i in range(1, int(r) + 1):
        cur = cur & ~_dilate_square(~cur, 1)
        if not cur.any():
            break
        lev[cur] = float(i)
    return lev


def _mat_type_of(g: dict) -> str:
    """该组的材质类型：名字/分类语义优先，其次解码面料走识别器。"""
    name = g.get("mat_name") or ""
    cat = g.get("mat_category") or ""
    t = fabric_material.type_from_name(name, cat)
    if t:
        return t
    fab = Handler._decode_image(g.get("fabric") or "")
    if fab is None:
        return "unknown"
    try:
        return fabric_material.resolve_material(fab, name=name, category=cat)["type"]
    except Exception:                                        # noqa: BLE001
        return "unknown"


def _stable_seed(text: str, salt: int = 0) -> int:
    """稳定种子：不能用 hash()（每个进程随机化），否则同参数两次出图不一样。"""
    h = 2166136261 ^ (int(salt) & 0xFFFF)
    for ch in (text or ""):
        h = ((h ^ ord(ch)) * 16777619) & 0x7FFFFFFF
    return h


def _relight(o: np.ndarray, L: np.ndarray, L2: np.ndarray,
             alpha: np.ndarray) -> np.ndarray:
    """按亮度比改光、保留 AI 的色相/彩度（只动明暗，不重新上色）。"""
    ratio = (L2 + 0.5) / (L + 0.5)
    ratio = np.clip(ratio, 0.55, 1.85)          # 极暗处别把噪点放大成亮点
    ratio = 1.0 + (ratio - 1.0) * alpha
    return np.clip(o * ratio[..., None], 0, 255)


def _material_physics_pass(out: Image.Image, base: Image.Image, groups: list,
                           req: dict, base_bytes: bytes | None = None
                           ) -> tuple[Image.Image, dict]:
    """按「五大材质类别」重打光，把平涂色块拉回真实材质。

    类别与做法（数值一律取自 fabric_material.MATERIAL_CLASSES[*]["preset"]）：

      毛皮/皮毛一体   反光弱 / 厚重 / 绒毛不规律
        ① 高光压制：以大尺度低频为基准，把亮斑按像素随机比例压掉
           （不是整片均匀压暗 —— 那样只会变"脏"）。毛丝把镜面打散，
           所以每个像素残留的高光都不一样。
        ② 厚度：沿选区内缘压一圈阴影（毛根处起绒更密、有体积），
           再把细尺度暗部压深（毛丛之间的缝）。
        ③ 不规律：各向异性噪声（不同方向拉长的丝）叠加到亮度上。
      天然皮革 / 人造革 / 橡胶   反光强 / 质感光影 / 硬挺
        ① 镜面增强：取"抹掉颗粒后的中尺度亮脊"（颗粒不是曲率，直接当基准会
           满屏碎钻），减掉基底后限幅，只让真正的亮脊提亮；高光等量加到
           RGB 三通道 —— 皮革高光是白的，染色高光就是塑料。
           人造革的高光上限更高更硬，橡胶的更宽更柔。
        ② 硬挺：细尺度 unsharp；凹处按中尺度基准再压深。
        ③ 麂皮是这个大类里的例外：全哑光，走毛绒那条压制分支。
      纺织/织物   凹凸质感 / 立体肌理
        ① 用真实面料贴图的亮度建法线（Sobel），按固定光向重打光，
           峰顶亮、谷底暗 → 表面真的凸起来。
        ② 谷底再压一层微 AO，让线圈/孔洞之间的深度看得见。

    开关 req["material_physics"]=False；逐组可用 material_physics=False 跳过。
    """
    meta = {"enabled": False, "groups": []}
    if req.get("material_physics") is False:
        return out, meta
    try:
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        o = np.asarray(out.convert("RGB"), dtype=np.float32)
        L = 0.299 * o[..., 0] + 0.587 * o[..., 1] + 0.114 * o[..., 2]
        touched = False
        # 鞋底（大底/中底）不该长出毛丝/织纹浮雕 —— 除非用户明确选的就是橡胶类。
        # 只在这块占比很小（<45%）时排除：整只鞋选满时用户就是要整只鞋，不硬拦。
        sole = None
        if base_bytes and structure_expand is not None:
            try:
                _mats = structure_expand.fetch_material_masks(base_bytes, (W, H)) or {}
                parts = [_mats.get("outsole"), _mats.get("midsole")]
                parts = [p for p in parts if p is not None]
                if parts:
                    sole = parts[0].copy()
                    for p in parts[1:]:
                        sole |= p
            except Exception:                                # noqa: BLE001
                sole = None

        for g in groups:
            if g.get("material_physics") is False:
                continue
            gm, area, bbox = _group_mask(base, g)
            if gm is None or area < 900:
                continue
            mtype = _mat_type_of(g)
            clss = fabric_material.class_of(mtype)
            if clss is None:
                continue
            pr = fabric_material.preset_for(mtype)
            # 选区羽化 1.5px 作为混合权重，避免边界出现硬台阶
            alpha = recompose._feather_mask(gm.astype(np.float32), border_px=1.5)
            alpha = np.clip(alpha, 0.0, 1.0).astype(np.float32)
            if sole is not None and clss != "rubber":
                inter = int((gm & sole).sum())
                if inter and inter < 0.45 * float(area):
                    alpha[sole] = 0.0       # 鞋底保持原样：不长毛、不上织纹浮雕
            L2 = L.copy()
            info = {"name": g.get("name") or "", "type": mtype, "class": clss,
                    "class_cn": fabric_material.MATERIAL_CLASSES[clss]["label_cn"]}

            if clss == "fur" or mtype == "suede":
                # 麂皮属于天然皮革大类，但物理上是**全哑光绒面**：不能走皮革高光那条。
                short = (mtype == "suede") or fabric_material.is_short_pile(
                    g.get("mat_name") or "", g.get("mat_category") or "")
                kill_base = pr.get("spec_kill", 0.80)
                edge_base = pr.get("edge_ao", 10.0)
                strand_base = pr.get("strand", 5.0)
                if mtype == "suede":
                    kill_base = max(kill_base, 0.88)
                # ① 高光压制：低频为基准，逐像素随机残留。
                # 2026-12-02：旧版短绒额外 +0.14 且封顶 0.92，把 PBR 铺进来的细丝
                # 高光几乎全灭 → 成片是平滑麂皮。短绒不再额外加码，封顶降到 0.88，
                # 保留细丝的碎散反光（仍是碎光，不会连成大光斑）。留开关可回退。
                short_extra = float(req.get("fur_kill_extra", 0.0))
                kill_cap = float(req.get("fur_kill_cap", 0.88 if short else 0.92))
                n_spec = _aniso_noise(H, W, seed=_stable_seed(g.get("name") or "", 11))
                n01 = np.clip(0.5 + 0.5 * n_spec / 2.2, 0.0, 1.0)
                broad = recompose._blur(L, 8.0)
                spec = np.clip(L - broad, 0, None)
                kill = min(kill_cap, kill_base + (short_extra if short else 0.0)) * (0.45 + 0.55 * n01)
                L2 = L2 - spec * kill
                # ② 厚度：选区内缘的接触阴影 + 细尺度暗部加深（毛丛缝隙）
                r = int(max(2, min(9, round(min(W, H) * 0.006))))
                lev = _inner_level(gm, r)
                edge_ao = np.clip(1.0 - lev / max(1.0, r), 0.0, 1.0)
                L2 = L2 - edge_ao * (edge_base * (0.62 if short else 1.0))
                fine = L - recompose._blur(L, 1.8)
                L2 = L2 + np.minimum(fine, 0) * (0.18 if short else 0.30)
                # ③ 绒毛不规律：各向异性丝状噪声（短毛更细更短，长毛更明显）。
                # 2026-12-02：短毛振幅从 0.5 提到 0.9，配合 PBR 纤维让绒毛立起来。
                n_str = _aniso_noise(H, W, seed=_stable_seed(g.get("name") or "", 23))
                short_amp_scale = float(req.get("fur_strand_scale", 0.9))
                amp = strand_base * (short_amp_scale if short else 1.0)
                L2 = L2 + n_str * amp
                # 哑光收尾：高光端再压一次，保证成片没有成片镜面
                L2 = L2 - np.clip(L2 - broad, 0, None) * (0.35 if short else 0.25)
                info.update({"pile": "short" if short else "long",
                             "spec_cut": round(float(kill.mean()), 2),
                             "strand_amp": round(amp, 1)})
            elif clss in ("natural_leather", "synthetic_leather", "rubber"):
                gloss = pr["gloss"]
                cap = pr["spec"]
                if mtype == "patent":            # 漆皮：皮类里最亮的
                    gloss, cap = max(gloss, 1.3), max(cap, 60.0)
                # 2026-12-02：旧版用 16–60px 中带通取「亮脊」再往 RGB 叠白，
                # 成片就是几十上百像素的大块光斑（实测），跟皮纹颗粒毫无关系。
                # 新版只从「颗粒尺度」建法线光影：凸起受光的那一侧亮、背光侧暗，
                # 与 AI 已经画好的荔枝纹/压纹逐颗粒对齐；大尺度亮度起伏（面板
                # 曲率、原有高光）一律不碰，绝不再叠一层白雾。
                coarse = recompose._blur(L, 8.0)          # 只留 <8px 的颗粒，滤掉大斑
                grain = recompose._blur(L - coarse, 0.8)  # 去单像素噪点
                sd = float(np.std(grain[gm])) + 1e-3
                if sd > 1.0:
                    gx = np.zeros_like(grain)
                    gy = np.zeros_like(grain)
                    gx[:, 1:] = grain[:, 1:] - grain[:, :-1]
                    gy[1:, :] = grain[1:, :] - grain[:-1, :]
                    nx, ny = -gx / sd, -gy / sd
                    den = np.sqrt(nx * nx + ny * ny + 1.0)
                    lx, ly, lz = -0.42, -0.55, 0.72       # 与商品图一致的左上前方主光
                    shade = (nx * lx + ny * ly + lz) / den
                    shade -= float(shade.mean())
                else:
                    shade = np.zeros_like(L)
                # 只调明暗、不往 RGB 叠白：色相和彩度保持 AI 成片原样，
                # 高光跟着颗粒走，不会连成一片白斑。
                amp = min(1.0, cap / 60.0) * (14.0 + 10.0 * gloss)
                L2 = L + shade * amp
                # 硬挺：细尺度微对比（皮纹要立得住，橡胶几乎不做）
                fine = L - recompose._blur(L, 1.2)
                L2 = L2 + fine * pr["fine"]
                # 沟槽压深：基准也降到颗粒尺度，避免重新描出大斑的暗边
                L2 = L2 - np.clip(coarse - L, 0, None) * pr["shadow"] * 0.6
                info.update({"gloss": gloss, "spec_cap": cap,
                             "relief_amp": round(float(amp), 2),
                             "grain_sd": round(sd, 2)})
            else:  # textile
                fab = Handler._decode_image(g.get("fabric") or "")
                pattern = None
                if fab is not None:
                    try:
                        import render_local as _rl
                        pattern, _mk = _rl._pattern_layer(
                            _apply_bright(fab, g.get("bright")),
                            float(_numv(g, "scale", 1.0)), float(_numv(g, "ox", 0.0)),
                            float(_numv(g, "oy", 0.0)), float(_numv(g, "rot", 0.0)),
                            0, 0, W, H, mode=g.get("mode") or "repeat",
                            mirror=bool(g.get("mirror", True)))
                        pattern = np.asarray(pattern.convert("L"), dtype=np.float32)
                        if float(pattern.std()) < 3.0:
                            pattern = None
                    except Exception:                        # noqa: BLE001
                        pattern = None
                if pattern is None:
                    # 没有可用贴图：退回丝状噪声做浮雕（至少不是平涂）
                    pattern = 128.0 + _aniso_noise(H, W, seed=_stable_seed(
                        g.get("name") or "", 51)) * 26.0
                F = pattern
                Fh = F - recompose._blur(F, 2.2)
                gx = np.zeros_like(Fh)
                gy = np.zeros_like(Fh)
                gx[:, 1:] = Fh[:, 1:] - Fh[:, :-1]
                gy[1:, :] = Fh[1:, :] - Fh[:-1, :]
                s = float(np.abs(gx).std()) + 1e-3
                nx, ny = -gx / s, -gy / s
                # 光向：左上前方（与商品图惯用布光一致）
                lx, ly, lz = -0.42, -0.55, 0.72
                den = np.sqrt(nx * nx + ny * ny + 1.0)
                shade = (nx * lx + ny * ly + lz) / den
                shade = shade - float(shade.mean())
                amp = pr["relief"]
                L2 = L2 + shade * amp
                L2 = L2 + np.minimum(Fh, 0) * pr["ao"]     # 谷底微 AO
                info.update({"relief_amp": amp,
                             "pattern": "fabric" if fab is not None else "noise"})

            o = _relight(o, L, L2, alpha)
            L = 0.299 * o[..., 0] + 0.587 * o[..., 1] + 0.114 * o[..., 2]
            meta["groups"].append(info)
            touched = True

        if not touched:
            return out, meta
        meta["enabled"] = True
        return Image.fromarray(np.clip(o, 0, 255).astype(np.uint8)), meta
    except Exception as e:                                   # noqa: BLE001
        sys.stderr.write(f"  [材质物理] 失败，保留原样: {type(e).__name__}: {e}\n")
        return out, {"enabled": False, "error": str(e)}


def _curvature_shade_pass(out: Image.Image, base: Image.Image, groups: list,
                          req: dict) -> tuple[Image.Image, dict]:
    """把原图的低频光影（曲率 / 受光方向）搬到新面料上，修「像贴图」。

    问题：模型手上有两张平的东西 —— 平铺的面料小样、平铺的预览锚点，
    所以它常把布料画成「均匀受光的一层膜」，在大曲面上最明显：后跟、
    鞋头这种圆润部位，颗粒画对了、明暗却是一整片，看上去像贴纸
    （2026-12-07 用户反馈，后跟最典型）。

    原图那一带的低频明暗正好编码了曲面朝向：顶部朝光、侧面转暗、底缘
    落影。把它的**相对分布**搬过来，材质就贴在曲面上，而不是盖在上面。

    做法（只换低频，不碰高频纹理与色相）：
        ratio = (low_base / mean_base) / (low_ai / mean_ai)
        rgb  *= clamp(ratio ** gain, 0.55, 1.9)
    用除法而不是相加：模型自己已经画对的那部分光影会被抵消，不会叠加成
    双倍阴影；没画的才补上。

    开关 req["fabric_curvature_shade"]：0 关闭；默认意图模式下 0.6。
    """
    meta = {"enabled": False, "groups": []}
    try:
        g0 = req.get("fabric_curvature_shade", None)
        if g0 is False:
            return out, meta
        if g0 is None:
            gain = 0.6 if _fabric_intent_on(req) else 0.0
        else:
            gain = float(g0)
        gain = max(0.0, min(1.5, gain))
        if gain <= 0.01 or not groups:
            return out, meta
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        o = np.asarray(out.convert("RGB"), dtype=np.float32)
        b = np.asarray(base.convert("RGB"), dtype=np.float32)
        Lo = 0.299 * o[..., 0] + 0.587 * o[..., 1] + 0.114 * o[..., 2]
        Lb = 0.299 * b[..., 0] + 0.587 * b[..., 1] + 0.114 * b[..., 2]
        touched = False
        for gi, g in enumerate(groups):
            gm, area, bbox = _group_mask(base, g)
            if gm is None or area < 512:
                continue
            x0, y0, x1, y1 = bbox
            short = max(8, min(x1 - x0 + 1, y1 - y0 + 1))
            # sigma 取选区短边的 1/4：只留「曲率/受光」这个尺度，
            # 拼缝、网眼孔、颗粒这些中高频结构一概不进低频。
            sigma = float(max(6.0, short / 4.0))
            low_b = recompose._blur(Lb, sigma)
            low_o = recompose._blur(Lo, sigma)
            mb = float(low_b[gm].mean()) + 1e-3
            mo = float(low_o[gm].mean()) + 1e-3
            ratio = (low_b / mb) / (low_o / mo)
            f = np.clip(ratio ** gain, 0.55, 1.9)
            res = o * f[..., None]
            a = recompose._feather_mask(gm.astype(np.float32), border_px=2.0)[..., None]
            o = o * (1 - a) + res * a
            touched = True
            meta["groups"].append({"name": g.get("name"), "gain": round(gain, 2),
                                   "sigma": round(sigma, 1)})
        if not touched:
            return out, meta
        meta["enabled"] = True
        return Image.fromarray(np.clip(o, 0, 255).astype(np.uint8)), meta
    except Exception as e:                                   # noqa: BLE001
        sys.stderr.write(f"  [曲面光影] 失败，保留原样: {type(e).__name__}: {e}\n")
        return out, {"enabled": False, "error": str(e)}


def _far_outside_guard(out: Image.Image, base: Image.Image, groups: list,
                       req: dict) -> tuple[Image.Image, dict]:
    """离选区很远的「跑题改动」还原成原图。

    区域回贴（texture_lock）已按用户要求去掉，模型在选区边界附近做的过渡、
    投影都保留。但实测它有时会顺手把整只鞋都换成同一块料：只圈了后跟，
    成片整面上色。那不是补边界，是跑题。

    这里只动「离任何选区都超过 R 像素」且改色明显的像素，边界圈内一律不碰，
    所以不影响模型自己的融合。开关 req["fabric_far_guard"]（默认开）。
    """
    meta = {"enabled": False, "restored_px": 0}
    try:
        if req.get("fabric_far_guard") is False or not groups:
            return out, meta
        R = int(req.get("fabric_far_guard_px", 24))
        thr = float(req.get("fabric_far_guard_thr", 16.0))
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        u = np.zeros((H, W), dtype=bool)
        for g in groups:
            gm, area, _ = _group_mask(base, g)
            if gm is not None:
                u |= gm
        if not u.any():
            return out, meta
        from PIL import ImageFilter as _IF
        near = np.asarray(
            Image.fromarray((u * 255).astype(np.uint8))
            .filter(_IF.MaxFilter(2 * R + 1))) > 127
        o = np.asarray(out.convert("RGB"), dtype=np.float32)
        b = np.asarray(base.convert("RGB"), dtype=np.float32)
        d = np.abs(o - b).max(axis=2)
        far = (~near) & (d > thr)
        if far.sum() < 256:
            return out, meta
        # 羽化一下，避免还原区自己留一条硬边
        a = np.asarray(
            Image.fromarray((far * 255).astype(np.uint8))
            .filter(_IF.GaussianBlur(2.0))).astype(np.float32) / 255.0
        a = a[..., None]
        res = o * (1 - a) + b * a
        meta["enabled"] = True
        meta["restored_px"] = int(far.sum())
        return Image.fromarray(np.clip(res, 0, 255).astype(np.uint8)), meta
    except Exception as e:                                   # noqa: BLE001
        sys.stderr.write(f"  [远处还原] 失败，保留原样: {type(e).__name__}: {e}\n")
        return out, {"enabled": False, "error": str(e)}


def _pbr_texture_pass(out: Image.Image, base: Image.Image, groups: list,
                      req: dict) -> tuple[Image.Image, dict]:
    """把面料 PBR 的真实纹理铺进 AI 成片的选区里。

    为什么需要：AI 经常只学到「橙红色」而没学到「一粒粒荔枝裂纹」，画成细斜纹；
    提示词再怎么写也压不住模型自己的纹理先验。面料包里本来就有 albedo，
    这里按用户设定的 scale / 偏移 / 旋转对齐后，只把 albedo 的高频花色替换进选区，
    高频细节替换的同时保留 AI 的大尺度光影、鞋面曲面、结构和选区外像素。

    2026-12-08 按用户口径收敛：**只铺花色，不做本地光影/凹凸/几何扭曲**。
    曲面的明暗、高光、起伏全部交给 AI 生成（本地按亮度估的假法线只会把纹理
    压死、发脏）；本 pass 只负责「AI 画错纹理」这一件事。

    默认策略（2026-12-02 三轮实测后定）：
    - 绒毛/短毛/长毛（fur）：**默认开启**。内网生图端点画不出细密绒毛纤维，
      只画成平滑麂皮；这块面料的真实纤维是质感唯一可靠来源，必须把 albedo 高频
      铺进选区，才对得上用户上传的面料图。只注入高频细节，不铺大色块，
      保留 AI 的大尺度光影与鞋子结构；显式 pbr_texture=False 可关。
    - 其它材质（皮革/网眼/织纹）：仍默认关闭，显式 pbr_texture=true 才硬铺。
      这些类别模型通常能画对，无需本地覆盖。
    """
    meta = {"enabled": False, "groups": []}
    pbr_req = req.get("pbr_texture", "auto")
    # 2026-12-09 16:45 用户指令「严格执行面料 PBR 纹理」：
    # 前端 material 页固定发 pbr_texture=false（pbrLandingEnabled() 未开），
    # 旧逻辑一句 `if pbr_req is False: return` 就把**整条 PBR pass 全关**——
    # 面料包里的真实 albedo 高频（毛丝/网孔/华夫格凹凸）从来没进过成品，
    # 全靠模型自己画。这是「鞋跟蓝网眼糊成平贴块」和「PBR 纹理没执行」的共同根因。
    # 现在 false 只表示「其它材质不用本地硬铺」，毛类仍然注入；
    # 真要整条关掉请显式传 "off"。
    _pbr_hard_off = str(pbr_req).strip().lower() in ("off", "0", "none", "disable")
    if _pbr_hard_off:
        return out, meta
    auto_fur = (pbr_req is None or pbr_req == "auto" or pbr_req is False)
    # W2 fabric_pbr_auto_relief：auto 从「仅 fur」扩到带 height/ao 的
    # 编织/网眼/飞织/荔枝纹/压纹皮革（这些靠真实凹凸图才有质感）。
    auto_relief = auto_fur and _w1(req, "fabric_pbr_auto_relief")
    try:
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        o = np.asarray(out.convert("RGB"), dtype=np.float32)
        import render_local as _rl
        seam = getattr(pbr_texture, "SEAM_SUBDIR", "_seamless")
        touched = False
        for g in groups:
            pk = (g.get("pbr_pack") or "").strip()
            if not pk:
                continue
            # auto 模式：只对绒毛组注入。外网模型画得对的材质不本地硬铺。
            _gtype = _mat_type_of(g)
            _gtxt = f"{g.get('mat_name') or ''} {g.get('mat_category') or ''} {pk}".lower()
            _is_fur_group = (_gtype == "fur" or any(
                k in _gtxt for k in ("fur", "毛", "pile", "sherpa", "绒", "fleece")))
            _is_relief_group = (_gtype in ("mesh", "knit", "leather") or any(
                k in _gtxt for k in ("荔枝", "lychee", "pebble", "压纹", "embossed",
                                     "网眼", "mesh", "飞织", "flyknit", "编织", "knit", "织纹")))
            _needs_relief = bool(auto_fur and not _is_fur_group)
            if _needs_relief and not (auto_relief and _is_relief_group):
                continue
            gm, area, _ = _group_mask(base, g)
            if gm is None or area < 900:
                continue
            try:
                d = pbr_texture.pack_dir(pk)
            except Exception:                                # noqa: BLE001
                continue

            def _find(fn: str):
                for p in (os.path.join(d, seam, fn), os.path.join(d, fn)):
                    if os.path.isfile(p):
                        return p
                return None

            # 只铺 albedo 花色；height / normal 不再参与（曲面光影交给 AI）
            ap = _find("albedo.png")
            if not ap:
                continue
            # 2026-12-10 09:55（改动③）：用户 scale 是「像素倍数」（x2 = 纹理放大
            # 2 倍）。下面 autoscale 会用 pack 的 default_tile 直接覆盖 sc，
            # 把用户数值彻底丢掉 —— 用户设 x0.18 的蓝网眼仍按 default_tile 340px
            # 铺进 100px 领口（孔距 ~45px vs AI 画的 7~10px）= 两套晶格 = 重影。
            # 先把用户值存下来，覆盖时乘回去（数值定死）。
            _usc = float(_numv(g, "scale", 1.0))
            _usc = max(0.05, min(12.0, _usc))
            _txtp = f"{g.get('mat_name') or ''} {g.get('mat_category') or ''} {pk}".lower()
            # 周期性结构面料名单提前算：它同时决定「整套替换」和「clamp 放宽」。
            _periodic_grp = any(k in _txtp for k in (
                "mesh", "网眼", "网布", "knit", "飞织", "华夫", "waffle",
                "编织", "braid", "woven", "牛仔", "denim", "帆布", "布纹",
                "灯芯绒", "斜纹", "牛津"))
            sc = _usc
            ox = float(_numv(g, "ox", 0.0))
            oy = float(_numv(g, "oy", 0.0))
            rot = float(_numv(g, "rot", 0.0))
            mode = g.get("mode") or "repeat"
            mirror = bool(g.get("mirror", True))

            # ── 尺度自校准（2026-12-07）──────────────────────────────────
            # 前端给的 scale 是「画布预览尺度」：fillGroup 默认
            # (选区短边×0.45)/小样短边，后跟这种 120px 选区只有 0.106，
            # 平铺周期 54px、颗粒周期 1.3px —— 512² 小样被硬压 10 倍，
            # _pattern_layer 的 LANCZOS 直接糊成一层均匀色，高频注入变成空转
            # （实测选区内梯度 25.4→5.5）。反过来手填 scale=1.0 时颗粒 12px，
            # 后跟只铺得下十粒，像一块压花塑料板，而且 height 高通的「低频残渣」
            # 被 amp=16 放大成大块明暗 → 这就是之前那个「巨大白色圆斑」。
            # 所以这里不再信预览尺度，改用 pack.json 的 default_tile
            # （作者按真实照片调过的平铺周期）换算成 tile 像素。
            # 关闭：req["fabric_pbr_autoscale"]=false，或组上写 scale_auto=False。
            _autoscale = (req.get("fabric_pbr_autoscale", True) is not False
                          and g.get("scale_auto", True) is not False)
            _sw = 0
            if ap:
                try:
                    _sw = Image.open(ap).width
                except Exception:                            # noqa: BLE001
                    _sw = 0
            if _autoscale and _sw > 0:
                try:
                    _tile0 = float(pbr_texture.pack_meta(pk).get("default_tile") or 0)
                except Exception:                            # noqa: BLE001
                    _tile0 = 0.0
                if _tile0 > 0:
                    # tile 像素 = default_tile × 用户 scale（用户口径「像素倍数」）
                    sc = _tile0 * _usc / float(_sw)
            # 兜底钳制：tile 落在 96–420px。低于 96 颗粒会碎成噪点，
            # 高于 420 一颗颗粒就占掉选区一大块，两种都「不像布」。
            # 周期性结构面料不受这条固定档限制（它会把用户 x0.18 / x3 拉回默认，
            # 等于没听数值）；只保留一个防炸档 48–2400px。
            if _autoscale and _sw > 0:
                if _periodic_grp:
                    sc = max(48.0 / _sw, min(2400.0 / _sw, sc))
                else:
                    sc = max(96.0 / _sw, min(420.0 / _sw, sc))
            # 下面那组 sig（高频带宽度）是按 tile≈300px 调的；tile 变了，
            # 颗粒周期跟着变，sig 不跟着缩放就会「把颗粒一起当低频滤掉」
            # （tile 120px 时颗粒 3px，sig 9 等于全滤没，注进去是空的）。
            _sref = 1.0
            if _sw > 0:
                _sref = max(0.35, min(1.6, (_sw * sc) / 300.0))

            try:
                a_src = Image.open(ap).convert("RGB")
                a_layer, _ = _rl._pattern_layer(
                    a_src, sc, ox, oy, rot, 0, 0, W, H, mode=mode, mirror=mirror)
                A = np.asarray(a_layer.convert("RGB"), dtype=np.float32)
            except Exception:                                # noqa: BLE001
                A = None
            if A is None:
                continue

            mtype = _mat_type_of(g)
            txt = f"{g.get('mat_name') or ''} {g.get('mat_category') or ''} {pk}".lower()
            info = {"name": g.get("name") or "", "type": mtype, "pack": pk}
            if any(k in txt for k in ("荔枝", "lychee", "pebble", "裂纹")):
                sig, w_hf = 9.0, 0.88
            elif any(k in txt for k in ("mesh", "网眼", "网布", "knit", "飞织")):
                sig, w_hf = 5.0, 0.85
            elif any(k in txt for k in ("fur", "毛", "pile", "sherpa", "绒", "fleece")):
                # 短绒纤维极细：sig 必须小（保留纤维而不是抹成大斑），高频权重拉高。
                sig = float(req.get("fur_fiber_sigma", 1.6))
                w_hf = float(req.get("fur_fiber_hf", 0.92))
            else:
                sig, w_hf = 7.0, 0.78
            sig = max(1.2, sig * _sref)

            new = o.copy()
            # 2026-12-07 安全档（默认开；显式 fabric_post_safe=false 完全回退旧行为）：
            # 意图模式下模型自己能画对材质，本地只该「轻微增强」，不该「换皮」。
            # 旧 replace 档把选区内高频整层换成面料纹理（lo_ai + (A-lo_pbr)*0.88），
            # 实测会把鞋带、鞋眼、logo、拼条一起盖成一张橙色网
            # （_ab_postproc/AB_compare.png，coverage 又补掉 20%）。
            # 只在意图模式下默认启用安全档：旧写法（intent_prompt=false）保持
            # 原有 replace 换皮行为不变，避免对照实验失去基准。
            # 2026-12-08 重影修复：叠加式（o + 面料高频*g）会把「AI 自己画的颗粒」
            # 和「面料颗粒」两层都留在图上，两层相位不同 → 视觉上头就是发虚/重影。
            # 改成按频率替换：AI 高频保留 (1-g)，面料高频占 g，总高频量不变，
            # 但只剩一套颗粒，不再互相打架。
            _safe = (req.get("fabric_post_safe") is not False
                     and (_fabric_intent_on(req)
                          or req.get("fabric_post_safe") is True))
            if _safe:
                try:
                    safe_gain = float(req.get("fabric_pbr_safe_gain", 0.40))
                except (TypeError, ValueError):
                    safe_gain = 0.40
                safe_gain = max(0.0, min(1.0, safe_gain))
            else:
                safe_gain = 1.0
            # 2026-12-10 「蓝色网眼重影」根因：安全档的 0.40 是**混档** ——
            #   new = lo_ai + 0.6*(AI 自己的高频) + 0.34*(面料高频)
            # AI 画的网眼周期 ~10px，注进来的 albedo 又按 default_tile
            # (网眼包 340px) 变成了 ~19px 的第二套蜂窝，两套晶格周期不同、
            # 相位不同，叠在一起就是用户说的「重影」。周期性结构面料
            # （网眼/针织/华夫/飞织/编织/牛仔/布纹）只要混档就必出双影：
            # 同一块布不可能同时有 10px 和 19px 两种孔距。
            # 口径：这类面料改成**整套替换**（safe_gain=1.0，AI 高频整层换成
            # 面料高频），成品里只剩一套晶格。毛类不在此列 —— 纤维尺度上
            # 两层纤维叠加读起来是"更厚的毛"，不是重影。
            # （_periodic_grp 已在上面 sc 计算处算好，这里复用，不再重复赋值：
            #  同一份名单同时决定「clamp 放宽」与「整套替换」，避免两处写岔。）
            # 2026-12-10 「重影」根治的最后一步：**这块料本来就在底图上**时不再铺。
            # 蓝网眼那单的底图本身已经是同一块蓝色华夫格的鞋（领口原有 19px 蜂窝），
            # 模型又照着重画了一遍（10px），再叠 albedo（19~28px）—— 三套晶格。
            # 既然底图已经是这块料，本地再铺一遍只可能多出一套相位不同的晶格。
            # 判据：底图选区中位色 ≈ 小样主色（ΔRGB < 14）且底图选区本身有纹理
            #       （局部对比度 > 2），说明「料已在，纹理也在」→ 交给 AI 的版本。
            # 只对周期性结构面料生效；毛类不走这条（纤维尺度上叠加=更厚的毛）。
            if _periodic_grp and A is not None and _w1(req, "fabric_pbr_skip_if_present", True):
                try:
                    _base_med = np.median(
                        np.asarray(base.convert("RGB"), dtype=np.float32)[gm], axis=0)
                    _sw_med = np.asarray(intent_fabric.mean_swatch_rgb(a_src),
                                         dtype=np.float32)
                    _dcol = float(np.abs(_base_med - _sw_med).mean())
                    _bl = np.asarray(base.convert("L"), dtype=np.float32)
                    _blb = recompose._blur(_bl, 4.0)
                    _bdet = float(np.abs(_bl - _blb)[gm].mean())
                    if _dcol < 14.0 and _bdet > 2.0:
                        info["skipped_same_fabric"] = round(_dcol, 1)
                        sys.stderr.write(
                            f"  [PBR注入] 底图已是同一块料（ΔRGB={_dcol:.1f}，"
                            f"原有纹理 {_bdet:.1f}）→ 不重复铺，避免双晶格重影\n")
                        continue
                except Exception as _sfe:                    # noqa: BLE001
                    pass
            if _periodic_grp and safe_gain < 1.0:
                safe_gain = 1.0
                info["periodic_replace"] = True
            if A is not None:
                lo_pbr = recompose._blur(A, sig)
                # fabric_relief_additive（2026-12-04 回退为默认关）：默认走替换式
                # `lo_ai + (A-lo_pbr)*w_hf`——把选区内 AI 的高频整层换成面料纹理，
                # 视觉上才是「真换了一块布」。叠加式 `o + (A-lo_pbr)*w_hf` 保留 AI 原
                # 布纹，面料感被原纹理稀释，实跑主观明显偏弱（用户 2026-12-04 反馈），
                # 故只保留为可选开关。离线结构指标支持叠加式（f06 fine +3.31 vs +2.70），
                # 但那是「保住缝线」的收益，需要时显式传 fabric_relief_additive=True。
                if _w1(req, "fabric_relief_additive", default=False):
                    new = o + (A - lo_pbr) * w_hf
                    info["albedo_mode"] = "additive"
                elif _safe:
                    lo_ai = recompose._blur(o, sig)
                    new = (lo_ai + (1.0 - safe_gain) * (o - lo_ai)
                           + (A - lo_pbr) * (w_hf * safe_gain))
                    info["albedo_mode"] = "replace_safe"
                else:
                    lo_ai = recompose._blur(o, sig)
                    new = lo_ai + (A - lo_pbr) * w_hf
                    info["albedo_mode"] = "replace"
                info["albedo_hf"] = round(w_hf * safe_gain, 2)

            alpha = recompose._feather_mask(gm.astype(np.float32), border_px=2.0)
            alpha = np.clip(alpha, 0.0, 1.0)
            gate = np.ones((H, W), dtype=np.float32)
            # 颜色门（2026-12-07）：只在「AI 真的把这里画成这块面料」的地方铺纹理。
            # 选区多边形是用户手画的，经常把旁边的白色网布、内衬、缝线一起圈进来；
            # 那些地方 AI 画对了（白就是白），硬铺面料高频会变成「白布上浮一层橙色
            # 颗粒」——实测后跟上沿的白织领就中了这个。
            # 用**彩度占比**而不是 RGB/彩度差值：面料包 albedo 通常比渲染成片鲜艳
            # 一大截（实测 AI 彩度 70 vs 小样 143），直接做差会把整组判成「不像」
            # （gate_keep 只剩 0.01）。改成「这一点的彩度有没有达到面料彩度的一半」：
            # 后跟皮面 70/71≈1.0 放行，白织领 16/71≈0.22 压掉，分得很干净。
            if _w1(req, "fabric_pbr_color_gate", default=True) and A is not None:
                try:
                    lo_ai_c = recompose._blur(o, max(2.0, sig))
                    ca = lo_ai_c.max(axis=2) - lo_ai_c.min(axis=2)
                    cp = lo_pbr.max(axis=2) - lo_pbr.min(axis=2)
                    cp_med = float(np.median(cp[gm])) if gm.any() else 0.0
                    ref = max(10.0, cp_med * float(req.get("fabric_pbr_gate_ratio", 0.5)))
                    gate = np.clip(ca / ref, 0.0, 1.0) ** 1.2
                    alpha = alpha * gate
                    info["gate_keep"] = round(float((gate > 0.5).mean()), 3)
                except Exception:                            # noqa: BLE001
                    pass
            # fabric_relief_auto_gain（默认关）：逐组按「结构守卫」选注入档位。
            # 依据 2026-12-04 实测（reports/relief-gain-sweep.md）：满注入在 6/9 组上
            # 是「用缝线/裁片边界换皮纹」（f06 的缝线与标签直接糊掉），
            # 而网眼/绗缝等 3/9 组满注入反倒抬高结构。全局降档会同时废掉后者的收益，
            # 因此只能逐组选：coarse 不许明显变差，且 fine 要真的涨，否则不注入。
            if _w1(req, "fabric_relief_auto_gain", default=False):
                try:
                    from quality_metrics import pick_relief_gain as _pick_gain
                    cand = {}
                    for _g in (0.25, 0.5, 0.75, 1.0):
                        cand[_g] = Image.fromarray(
                            np.clip(o + (new - o) * _g, 0, 255).astype(np.uint8))
                    gain = float(_pick_gain(out, cand, base, gm))
                    info["auto_gain"] = round(gain, 2)
                    if gain < 1.0:
                        new = o + (new - o) * gain
                except Exception as _e:                  # noqa: BLE001
                    sys.stderr.write("  [PBR auto_gain] 退回 1.0: %s: %s\n"
                                     % (type(_e).__name__, _e))
            o = o * (1.0 - alpha[..., None]) + new * alpha[..., None]
            touched = True
            meta["groups"].append(info)
        if not touched:
            return out, meta
        meta["enabled"] = True
        return Image.fromarray(np.clip(o, 0, 255).astype(np.uint8)), meta
    except Exception as e:                                   # noqa: BLE001
        sys.stderr.write(f"  [PBR纹理落地] 失败，保留 AI 原片: {type(e).__name__}: {e}\n")
        return out, {"enabled": False, "error": str(e)}


def _color_render_pass(out: Image.Image, base: Image.Image, groups: list,
                       req: dict) -> tuple[Image.Image, dict]:
    """色系成片校准：颜色 = 色卡，光照 = AI 成片，纹理细节 = AI 或原图。

    为什么需要（用户口径：「颜色是对的，但像把颜色糊了上去，没有光影、不同材质
    色感也一样」）：
      提示词只能「要求」模型按物理规律渲染，模型经常做到 80%：色相对了，但整块
      面的明暗对比被压平（尤其深色 —— 模型怕出黑，干脆提亮成粉彩），高光被抹掉，
      织纹/粒面糊成一片。这些都是**局部统计量**，可以量出来，也可以确定性修回来。

    做法（与提示词同源，都是「照片 = 反照率 × 光照 + 镜面」）：
      1. 逐组量两个指标：
           flatness —— AI 的细节梯度 / 镜面能量相对原图掉了多少（材质画平了吗）
           ΔE       —— AI 的平均色相对色卡偏了多少（颜色染歪了吗）
      2. 两个指标都合格 → **完全不动**这一组（AI 自己的光影比任何后处理都好）；
      3. 不合格 → 只做「色度归位 + 缺失细节回注」（color_render.correct）：
         平均色度平移到色卡、逐像素偏差按比例缩放，L* 只在被画平时补回原图高频。
         绝不对 AI 成片整块重染 —— 那会把 AI 有意留白的包边/网眼一起染蓝，
         整块鞋面蒙上一层薄雾（实测就是这个翻车）。

    开关：req["color_physics"]=False；逐组可用 color_physics=False 跳过。
    """
    meta = {"enabled": False, "groups": []}
    if req.get("color_physics") is False or not _COLOR_ENGINE:
        return out, meta
    try:
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        items, info = [], []
        # 面积极小的选区不参与校准：几十~几千像素的统计量本身不稳（实测 c21 的
        # 网布条只占 0.3%，同一块区域两种量法能差 18 个 L*），照它给的权重去平移
        # 会把区域推得更偏。小于 0.2% 画面就不碰，交给 AI 原样。
        _min_area = max(512, int(W * H * 0.002))
        for g in groups:
            if g.get("color_physics") is False:
                continue
            gm = g.get("_color_gm")
            if gm is None:
                gm, area, _ = _group_mask(base, g)
                if gm is None or area < _min_area:
                    continue
            elif int(np.count_nonzero(gm)) < _min_area:
                continue
            card = Handler._decode_image(g.get("fabric") or "")
            if card is None:
                continue
            _c = g.get("_color_cls")
            if _c:
                preset = _c[3]
            else:
                _cls, _sub, _src, preset = _color_class_of_group(dict(g, mask=gm), base)
            flat = color_render.flatness(out, base, gm, preset)
            st = color_render.card_stats(out, card, gm)
            de, dL = float(st["dE"]), float(st["dL"])
            # 色偏多少算「要修」：ΔE 6 以内是正常渲染差异，26 以上基本是染错色
            wc = float(np.clip((de - 6.0) / 20.0, 0.0, 1.0))
            # 明暗整体跑偏（浅色被染深 / 深色被提亮成粉彩）：只看「整体」偏移，
            # 局部明暗是 AI 的本事，不能碰。
            #
            # 2026-12-03 改：旧式 (|dL|-10)/22 的死区太大 —— 29 条样本实测成片
            # dL 中位恰好 -10，旧式在那里给 0，等于把「系统性偏暗」判成「不用修」。
            # 离线扫描（reports/sweep_correct.csv，27 个色系点，同一批成片重放）：
            #   死区10/斜率22 → residual 0.417  dE_p90 21.6  dL -5.3
            #   死区 3/斜率 6 → residual 0.309  dE_p90 18.5  dL -1.1  （detail 1.03）
            # 只做平移不改对比关系，所以纹理没有被抹平；扫描也确认再补第二遍会
            # 过冲（residual 回升到 0.39），一遍到底即可。
            # 想退回旧行为：COLOR_WL_LEGACY=1。
            if _WL_LEGACY:
                wl = float(np.clip((abs(dL) - 10.0) / 22.0, 0.0, 0.85))
            else:
                wl = float(np.clip((abs(dL) - 3.0) / 6.0, 0.0, 1.0))
            # 细节补到原图的 75% 就够，补满会显得「过锐」
            wd = float(np.clip((0.75 - float(flat["grad_ratio"])) / 0.45, 0.0, 0.85))
            info.append({"name": g.get("name"), "class": preset.get("class"),
                         "class_cn": preset.get("class_cn"), "dE": round(de, 1),
                         "dL": round(dL, 1), "w_color": round(wc, 2),
                         "w_light": round(wl, 2), "w_detail": round(wd, 2), **flat})
            if wc < 0.10 and wd < 0.10 and wl < 0.10:
                continue                     # AI 这一组已经合格，不碰它
            items.append({"mask": gm, "card": card, "preset": preset,
                          "strength_color": wc, "strength_light": wl,
                          "strength_detail": wd,
                          # color_chroma_fix 默认关（2026-12-04 回退）：该开关会整组
                          # 旋转色相（±90° 内）并把彩度下限压到 0.35，实跑表现为「选了
                          # 砖红出橙、选中性色发灰」，且与 color_render.py 里
                          # `it.get("color_chroma_fix", False)` 的注释「默认关，供 A/B」
                          # 一致。需要试新逻辑时显式传 color_chroma_fix=True。
                          "color_chroma_fix": _w1(req, "color_chroma_fix", default=False)})
        if not items:
            return out, {"enabled": False, "groups": info, "skipped": True}
        res, _rmeta = color_render.correct(out, base, items)
        meta = {"enabled": True, "groups": info}
        return res, meta
    except Exception as e:                                   # noqa: BLE001
        sys.stderr.write(f"  [色系校准] 失败，保留 AI 原片: {type(e).__name__}: {e}\n")
        return out, {"enabled": False, "error": str(e)}


def _fade_color_ring(out: Image.Image, base: Image.Image, masks: list,
                     expanded_masks: list, ring_px: int,
                     ring_min_alpha: float = 0.25,
                     smooth_zero_tail: bool = False) -> tuple[Image.Image, dict]:
    """把「选区外扩的那一圈」按距离羽化掉，让换色的边自然落下去。

    为什么需要：送 AI 的 mask 比用户选区大一圈（缓冲圈），让它有延伸和过渡的
    余量；但 AI 在圈里是真的会上色，如果直接按圈硬切，就会在选区外多出一圈
    颜色（看着「没严格按选区」）；如果按用户那条线硬切，圈里的过渡又全被原图
    盖掉（看着「边界一刀切、没有延伸」）。
    两条都不对，正确做法是**圈里按距离渐隐**：贴用户选区的边 alpha=1（完整保留
    AI 结果），到圈的最外沿 alpha=0（完全是原图），中间线性过渡。

    masks / expanded_masks：同一批次的两套 mask（用户选区 / 扩后），逐组配对。
    多组时 alpha 取 max，避免相邻两组的圈互相把对方擦掉。
    """
    meta = {"enabled": False, "faded_px": 0, "ring_px": int(ring_px)}
    try:
        if not masks or not expanded_masks or ring_px <= 0:
            return out, meta
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        o = np.asarray(out.convert("RGB"), np.float32)
        b = np.asarray(base.convert("RGB"), np.float32)
        alpha_all = np.zeros((H, W), np.float32)
        touched = np.zeros((H, W), bool)
        for gm, egm in zip(masks, expanded_masks):
            if gm is None or egm is None or not gm.any():
                continue
            ring = egm & ~gm
            if not ring.any():
                continue
            # 一圈一圈往外长，每圈给一个按半径线性衰减的 alpha。
            # 2026-12-02：圈外沿保留一个 alpha 下限（默认 0.25）——旧版到最外沿
            # alpha=0，等于把 AI 在圈里铺的面料全部褪回原图，选区边缘就露出
            # 原鞋面的蓝色/绿色。保留下限让边缘至少留住一部分新面料色；
            # 圈外的真正「一像素不动」仍由后续 _hard_freeze_outside 严格保证。
            # 开关 ring_min_alpha=0 可退回旧行为。
            try:
                floor_a = float(ring_min_alpha)
            except (TypeError, ValueError):
                floor_a = 0.25
            floor_a = max(0.0, min(0.5, floor_a))
            prev = gm
            # W1 smooth_zero_tail：最外 min(3,max(2,ring_px//3)) 圈从 floor_a 余弦
            # 衰减到 0，消除「圈外沿还留 25% 新色 → 圈外一像素归零」的断崖。
            tail = min(3, max(2, int(ring_px) // 3)) if smooth_zero_tail else 0
            for k in range(1, int(ring_px) + 1):
                cur = _dilate_square(prev, 1)
                band = cur & ~prev
                if band.any():
                    a = floor_a + (1.0 - floor_a) * max(0.0, 1.0 - (k / float(ring_px)))
                    if tail and k > int(ring_px) - tail:
                        t = (k - (int(ring_px) - tail)) / float(tail)
                        a *= 0.5 * (1.0 + np.cos(np.pi * min(1.0, t)))
                    alpha_all[band] = np.maximum(alpha_all[band], a)
                prev = cur
            touched |= ring
        if not touched.any():
            return out, meta
        a = alpha_all[touched][:, None]
        o[touched] = o[touched] * a + b[touched] * (1.0 - a)
        meta["enabled"] = True
        meta["faded_px"] = int(touched.sum())
        return Image.fromarray(np.clip(o, 0, 255).astype(np.uint8)), meta
    except Exception as e:                                   # noqa: BLE001
        meta["error"] = f"{type(e).__name__}: {e}"
        return out, meta


def _color_fill_uncovered(out: Image.Image, base: Image.Image, groups: list,
                          req: dict) -> tuple[Image.Image, dict]:
    """色系版「区域补全」：选区内还是原图的地方，用同一支色卡的物理换色补上。

    痛点（面料页早就有这一步，色系页一直没有）：模型面对一整块选区时，常常只把
    它认得出「该是这个颜色」的那几块染了 —— 皮革拼条、眼片、包边、被阴影压住的
    下摆原样留着。用户看到的就是「我选了整块鞋面，结果只换了一半」。

    与面料版的区别只有「补什么」：
      · 面料版：拿面料按 scale/rot 平铺补；
      · 色系版：拿**同一支色卡 + 这块原图的光照**算一遍物理换色来补
        （color_render.recolor），补丁天然带原图的光影，不会是一块平色。

    做法：逐组把 AI 成片与原图逐像素比，找出几乎没动过的连通块（≥该组面积的
    min_ratio），只在这些块上贴物理换色结果，颜色/明暗/高频能量对齐到周围
    AI 已生成区域，羽化 6px 融合。开关 req["color_fill"]=False。
    """
    meta = {"enabled": False, "groups": []}
    if req.get("color_fill") is False or not _COLOR_ENGINE:
        return out, meta
    try:
        from PIL import ImageFilter
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        o = np.asarray(out.convert("RGB"), dtype=np.float32)
        b = np.asarray(base.convert("RGB"), dtype=np.float32)
        diff = np.abs(o - b).max(axis=2)
        try:
            thr = float(req.get("color_fill_thr", 9.0))
        except (TypeError, ValueError):
            thr = 9.0
        try:
            min_ratio = float(req.get("color_fill_min", 0.005))
        except (TypeError, ValueError):
            min_ratio = 0.005
        touched = False
        for gi, g in enumerate(groups):
            gm, area, _ = _group_mask(base, g)
            if gm is None or area < 256:
                continue
            card = _c_decode_image(g.get("fabric") or "")
            if card is None:
                continue
            untouched = (diff < thr) & gm
            # W1：半透明残影也计入漏画 —— 只比像素差会把「AI 薄薄盖了一层、
            # 视觉上仍是原色」判成已画。ΔE(out,base) < ΔE(out,target) 说明成片
            # 离原色更近，同样是没染到位。开关 color_ghost_fill。
            if _w1(req, "color_ghost_fill") and _COLOR_ENGINE:
                try:
                    hex_t = "#%02x%02x%02x" % tuple(
                        int(np.asarray(card.convert("RGB")).reshape(-1, 3).mean(axis=0)[c])
                        for c in range(3))
                    lab_b = color_render.rgb2lab(color_render.to_linear(b.astype(np.uint8)))
                    lab_o = color_render.rgb2lab(color_render.to_linear(o.astype(np.uint8)))
                    trgb = np.array([[int(hex_t[i:i + 2], 16)
                                      for i in (1, 3, 5)]], np.uint8)
                    lab_t = color_render.rgb2lab(color_render.to_linear(trgb))[0]
                    de_b = np.sqrt(((lab_o - lab_b) ** 2).sum(axis=2))
                    de_t = np.sqrt(((lab_o - lab_t) ** 2).sum(axis=2))
                    untouched |= ((de_b < de_t) & gm)
                except Exception:                             # noqa: BLE001
                    pass
            if untouched.sum() < max(256.0, area * min_ratio):
                continue
            # 开运算去散点：白鞋换米白时「巧合相似」都是细碎噪点，
            # 真正的漏画是一整块面板（与面料版同一套形态学清理）。
            k = int(max(3, min(15, round(min(W, H) * 0.006))))
            if k % 2 == 0:
                k += 1
            m8 = Image.fromarray((untouched * 255).astype(np.uint8))
            m8 = m8.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
            untouched = np.asarray(m8) > 127
            if untouched.sum() < max(200.0, area * min_ratio):
                continue
            # 补的是什么：这块原图 × 这支色卡 × 它自己的材质色感
            cls, sub, src, preset = (g.get("_color_cls")
                                     or _color_class_of_group(dict(g, mask=gm), base))
            try:
                lit, _rm = color_render.recolor(base, [{
                    "mask": gm, "card": card, "preset": preset,
                    "seed": _stable_seed(g.get("name") or "", 3)}])
            except Exception as e:                               # noqa: BLE001
                sys.stderr.write(
                    f"  [区域补全] 第 {gi + 1} 组物理换色失败，跳过: "
                    f"{type(e).__name__}: {e}\n")
                continue
            fill = np.asarray(lit.convert("RGB"), dtype=np.float32)
            if fill.shape != o.shape:
                fill = np.asarray(Image.fromarray(fill.astype(np.uint8)).resize(
                    (W, H), Image.LANCZOS), dtype=np.float32)
            # 对齐到周围「AI 已染好」的区域，否则补丁会比周围亮一档，像贴上去的
            ok = gm & ~untouched
            if ok.sum() > 200:
                try:
                    lab_o = recompose.rgb_to_lab(o)
                    lab_f = recompose.rgb_to_lab(fill)
                    d = lab_o[ok].mean(axis=0) - lab_f[untouched].mean(axis=0)
                    lab_f = lab_f + d.reshape(1, 1, 3)
                    # 高频能量对齐：补丁的微对比拉到周围 AI 的水平才揉得进去
                    lf = recompose._blur(lab_f[..., 0], 2.0)
                    hf_f = lab_f[..., 0] - lf
                    lo_ = recompose._blur(lab_o[..., 0], 2.0)
                    hf_o = lab_o[..., 0] - lo_
                    s_f = float(hf_f[untouched].std())
                    s_o = float(hf_o[ok].std())
                    if s_f > 1e-3 and s_o > 1e-3:
                        lab_f[..., 0] = lf + hf_f * min(3.0, s_o / s_f)
                    fill = np.clip(recompose.lab_to_rgb(lab_f), 0, 255)
                except Exception:                                # noqa: BLE001
                    pass
            # 比「没动过」外扩 2px，盖住 AI 留下的过渡边
            ud = _dilate_square(untouched, 2) & gm
            al = np.clip(recompose._feather_mask(ud.astype(np.float32), border_px=6.0),
                         0, 1)[..., None]
            o = o * (1.0 - al) + fill * al
            touched = True
            meta["groups"].append({
                "group": gi + 1, "name": g.get("name"),
                "class_cn": preset.get("class_cn") if isinstance(preset, dict) else "",
                "filled_px": int(untouched.sum()),
                "ratio": round(float(untouched.sum()) / max(1, area), 3)})
        if not touched:
            return out, meta
        meta["enabled"] = True
        return Image.fromarray(np.clip(o, 0, 255).astype(np.uint8)), meta
    except Exception as e:                                   # noqa: BLE001
        meta["error"] = f"{type(e).__name__}: {e}"
        return out, meta


def _fur_spill(out: Image.Image, base: Image.Image, groups: list,
               req: dict, base_bytes: bytes | None = None) -> tuple[Image.Image, dict]:
    """让绒毛伸出选区边界（飞毛 + 相邻材质上的绒丝过渡）。

    毛绒的边界从来不是一条硬线：总有几缕毛越过面板边缘。旧版只在**背景**上
    画，鞋身内部（绒毛紧挨皮革/网布）那条边就一点都不处理 —— 用户看到的就是
    "贴图剪出来的硬边"。现在：
      · 背景侧：照旧飞毛，强度最高；
      · 相邻鞋面材质侧：也做一圈短绒过渡，但强度压低、半径收窄，不糊成脏边；
      · 中底/大底/五金：一律不长毛（橡胶和金属上长毛是穿帮）。
    默认关闭：边界飞毛交回模型自己按参考图生成，本地不再硬画（旧版放开后飞毛
    从 502px 暴涨到 13657px，糊到相邻鞋面，是成品退步的高概率元凶）。
    仅当请求显式传 fur_spill=true 才启用。若启用，仍在收口冻结之后跑。
    """
    meta = {"enabled": False, "spilled_px": 0}
    if req.get("fur_spill") is not True:
        return out, meta
    try:
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        o = np.asarray(out.convert("RGB"), dtype=np.float32)
        bg = None
        total = 0
        R = 0
        # 中底/大底：绝不让绒毛糊上去
        forbidden = None
        if base_bytes and structure_expand is not None:
            try:
                _mats = structure_expand.fetch_material_masks(base_bytes, (W, H)) or {}
                parts = [p for p in (_mats.get("outsole"), _mats.get("midsole"),
                                     _mats.get("hardware")) if p is not None]
                if parts:
                    forbidden = parts[0].copy()
                    for p in parts[1:]:
                        forbidden |= p
            except Exception:                                # noqa: BLE001
                forbidden = None
        for g in groups:
            if _mat_type_of(g) != "fur":
                continue
            short = fabric_material.is_short_pile(g.get("mat_name") or "",
                                                  g.get("mat_category") or "")
            gm, area, _bb = _group_mask(base, g)
            if gm is None or area < 1500:
                continue
            if bg is None:
                bg = render_local._bg_mask(base, tol=30)
            # 短毛也至少 6px，否则边缘过渡肉眼看不见
            R = int(max(6, min(12 if short else 16,
                               round(min(W, H) * (0.0032 if short else 0.006)))))
            band = _dilate_square(gm, R) & ~gm
            if forbidden is not None:
                band &= ~forbidden
            if band.sum() < 60:
                continue
            # 到选区的像素距离（逐环膨胀，R 很小，最多 R 次）
            lev = np.zeros((H, W), np.float32)
            cur = gm.copy()
            for i in range(1, R + 1):
                nxt = _dilate_square(cur, 1)
                lev[nxt & ~cur] = float(i)
                cur = nxt
            fall = np.clip(1.0 - lev / float(R + 1), 0.0, 1.0) ** 1.5
            n = _aniso_noise(H, W, seed=_stable_seed(g.get("name") or "", 37))
            n01 = np.clip(0.5 + 0.42 * n, 0.0, 1.0)
            a = band * fall * n01 * (0.60 if short else 0.82)
            # 相邻鞋面材质上只做一半强度，避免"毛糊到隔壁"的脏边
            if bg is not None:
                a = a * np.where(bg, 1.0, 0.48)
            if a.max() <= 0.02:
                continue
            # 毛色：选区内侧按掩膜归一化模糊，避免边缘吃到背景白
            wsum = recompose._blur(gm.astype(np.float32), float(R) * 1.6) + 1e-3
            for c in range(3):
                cs = recompose._blur(o[..., c] * gm.astype(np.float32), float(R) * 1.6)
                o[..., c] = o[..., c] * (1.0 - a) + (cs / wsum) * a
            total += int((a > 0.05).sum())
        if total <= 0:
            return out, meta
        meta.update(enabled=True, spilled_px=total, radius_px=R)
        return Image.fromarray(np.clip(o, 0, 255).astype(np.uint8)), meta
    except Exception as e:                                   # noqa: BLE001
        sys.stderr.write(f"  [绒毛外溢] 失败，保留原样: {type(e).__name__}: {e}\n")
        return out, {"enabled": False, "error": str(e)}


def _quality_guard(out: Image.Image, raw_out: Image.Image, base: Image.Image,
                   groups: list, min_ratio: float = 0.90) -> tuple[Image.Image, dict]:
    """成片保险丝：任何后处理只要让某组选区的细节比「AI 原图」更差，就退回 AI。

    为什么要有：织纹回注/压边/锐化都是本地滤波，参数一错就会把模型辛苦生成的
    质感抹掉（实测一次把锐度从 45.6 压到 8.5）。这里做终局体检 —— 逐组量梯度
    能量，低于 AI 原图的 90% 就把该组整块回退。宁可不修，也不能越修越糊。
    """
    meta = {"enabled": False, "reverted": []}
    try:
        from PIL import ImageFilter
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        if raw_out.size != (W, H):
            raw_out = raw_out.resize((W, H), Image.LANCZOS)

        def _acu(im):
            g = np.asarray(im.convert("L"), dtype=np.float32)
            a = np.zeros_like(g)
            a[:, :-1] += np.abs(np.diff(g, axis=1))
            a[:-1, :] += np.abs(np.diff(g, axis=0))
            return a

        a_out, a_raw = _acu(out), _acu(raw_out)
        o = np.asarray(out.convert("RGB"), dtype=np.float32)
        r = np.asarray(raw_out.convert("RGB"), dtype=np.float32)
        touched = False
        for g in groups:
            gm, area, _ = _group_mask(base, g)
            if gm is None or area < 64:
                continue
            inner = np.asarray(
                Image.fromarray((gm * 255).astype(np.uint8))
                .filter(ImageFilter.MinFilter(5))) > 127
            if inner.sum() < 64:
                inner = gm
            ref = float(a_raw[inner].mean())
            cur = float(a_out[inner].mean())
            if ref <= 1e-3 or cur >= ref * min_ratio:
                continue
            al = np.clip(recompose._feather_mask(gm.astype(np.float32), border_px=2.0),
                         0, 1)[..., None]
            o = o * (1.0 - al) + r * al
            touched = True
            meta["reverted"].append({
                "name": g.get("name"), "ai_acu": round(ref, 1),
                "out_acu": round(cur, 1), "ratio": round(cur / ref, 2)})
        if not touched:
            return out, meta
        meta["enabled"] = True
        return Image.fromarray(np.clip(o, 0, 255).astype(np.uint8)), meta
    except Exception as e:                                   # noqa: BLE001
        meta["error"] = f"{type(e).__name__}: {e}"
        return out, meta


def _structure_align(base_bytes: bytes, base: Image.Image, groups: list,
                     mode: str = "gaps", radius_px: int = 0,
                     skip_edited: bool = True,
                     snap_unrecognized: bool = False) -> tuple[list, dict]:
    """把「手画的选区」对齐到原图真实结构上。

    两种模式：
      gaps（默认）—— 只补不裁。沿面板边界把漏选的窄条补回来（画选区时手一抖
          少涂几像素，换完就留一条原色毛边），但绝不删除用户已经选中的部分。
          整只鞋面圈选时不会被裁成只剩皮革一类。
      full —— 补全 + 裁剪。把越过面板边界、糊到中底/鞋带上的部分剔掉。
          适合选区明显画歪、需要"严格按结构"的场合。

    radius_px：生长半径。0 = 按图幅自适应 0.006（面料页口径）。色系页要传更大的
    半径（0.045 左右）—— 它要解决的是「选区没画到面板边界，整条漏在外面」，
    不是「手抖漏了 3px」，半径太小等于没补。
    skip_edited：`user_edited` 的组整组跳过。用户手改过形状（橡皮把某块特意抠掉），
    再往外长就等于把他删的东西加回来了 —— 这正是「我删了它还在」。

    返回 (new_groups, meta)。补出来的像素直接并进该组位图 mask，
    因为下游 `_group_mask` 优先读位图，光加 polys 是不生效的。
    """
    meta = {"enabled": False, "mode": mode, "gaps": 0, "gap_px": 0,
            "clipped_px": 0, "kinds": [], "skipped_edited": 0}
    if not groups or structure_expand is None:
        return groups, meta
    W, H = base.size
    try:
        if mode == "full":
            groups, rmeta = structure_expand.refine_groups(base_bytes, groups, (W, H))
            meta.update({
                "enabled": bool(rmeta.get("enabled")),
                "gaps": len(rmeta.get("gaps") or []),
                "gap_px": sum(int(x.get("px") or 0) for x in (rmeta.get("gaps") or [])),
                "clipped_px": sum(int(x.get("removed_px") or 0)
                                  for x in (rmeta.get("clipped") or [])),
                "kinds": rmeta.get("kinds") or [],
            })
            return groups, meta

        # ---- 只补不裁：沿同一材质面板的边界，把漏选的窄条补回来 ----
        # 为什么不用 structure_expand.find_gaps：它只认 polys、忽略位图 mask，
        # 而且贴边判定只有 2~3px，手一抖漏 8px 就完全补不到。
        # 这里改成「选区膨胀 R 像素，但只能落在同一材质类别里」：
        #   · 膨胀半径 R 保证只补贴边窄条，不会把没选的整片区域吞进来
        #   · 限制在同一材质类别（皮革/网布/包边…）→ 补到真实面板边界就停
        #   · 排除其他组已选区域，多组互不侵占
        try:
            mats = structure_expand.fetch_material_masks(base_bytes, (W, H)) or {}
        except Exception:                                    # noqa: BLE001
            mats = {}
        if not mats or not any(m.any() for m in mats.values() if m is not None):
            try:
                mats = structure_expand.fetch_structure_masks(base_bytes, (W, H)) or {}
            except Exception:                                # noqa: BLE001
                mats = {}
        mats = {k: v for k, v in mats.items() if v is not None and v.any()}
        if not mats:
            return groups, meta

        R = int(radius_px) if radius_px and radius_px > 0 else int(
            max(4, min(12, round(min(W, H) * 0.006))))
        all_sel = np.zeros((H, W), dtype=bool)
        cur_masks = []
        for g in groups:
            gm, _a, _b = _group_mask(base, g)
            cur_masks.append(gm)
            if gm is not None:
                all_sel |= gm

        for gi, gm in enumerate(cur_masks):
            if gm is None or not gm.any():
                continue
            if skip_edited and groups[gi].get("user_edited"):
                # 用户手改过形状：这块以他的手为准，一根边都不往外长
                meta["skipped_edited"] += 1
                continue
            # 归属类别：与该组重叠最多的材质
            kind = max(((k, int((gm & m).sum())) for k, m in mats.items()),
                       key=lambda x: x[1])[0]
            cls = mats[kind]
            if int((gm & cls).sum()) < max(100, int(gm.sum()) * 0.05):
                # W1 snap_unrecognized：手绘小块几乎不在任何材质内（ratio<0.05），
                # 默认跳过；开启时用 G2 局部吸附把它吸到最近真实颜色边界并打标。
                if snap_unrecognized and mask_ops is not None:
                    try:
                        snapped = mask_ops.local_edge_snap(gm, base)
                        if snapped is not None and snapped.any():
                            groups[gi]["mask"] = snapped
                            groups[gi]["_unrecognized_region"] = True
                            meta["snapped"] = meta.get("snapped", 0) + 1
                            meta["enabled"] = True
                            sys.stderr.write(
                                f"  [未识别吸附] 第 {gi + 1} 组手绘区已吸附到真实边界\n")
                    except Exception as e:                    # noqa: BLE001
                        sys.stderr.write(
                            f"  [未识别吸附] 失败，沿用原选区: {type(e).__name__}: {e}\n")
                continue
            band = _dilate_square(gm, R) & cls & ~all_sel
            if not band.any():
                continue
            add = int(band.sum())
            if add < 40:
                continue
            groups[gi]["mask"] = gm | band
            groups[gi]["polys"] = list(groups[gi].get("polys") or [])
            all_sel |= groups[gi]["mask"]
            meta["gaps"] += 1
            meta["gap_px"] += add
            if kind not in meta["kinds"]:
                meta["kinds"].append(kind)
            sys.stderr.write(
                f"  [选区对位] 第 {gi + 1} 组({kind}) 沿面板边界补回 {add}px 漏选\n")
        meta["enabled"] = meta["gaps"] > 0
        meta["radius"] = R
        return groups, meta
    except Exception as e:                                   # noqa: BLE001
        meta["error"] = f"{type(e).__name__}: {e}"
        return groups, meta


def _fill_uncovered(out: Image.Image, base: Image.Image, groups: list,
                    req: dict, base_bytes: bytes | None = None,
                    fill_src: Image.Image | None = None
                    ) -> tuple[Image.Image, dict]:
    """AI 漏画补齐：选区内「还是原图」的地方，用同参数面料按原图光影补上。

    fill_src（图案页专用）：已经按图案引擎语义渲染好的整图（_pattern_anchor_image
    的返回值）。图案页必须用它补齐，不能走 render_local.render_replace ——
    后者吃的是前端 scale/ox/oy 语义（图案宽×倍数、绕左上角），与图案引擎的
    bbox 比例/绕中心不同。用错语义补出来的那几块会变成「另一套平铺」：
    落点对不上、母题更小更密（鞋头漏画区最明显），并且是平面贴图，
    把原图的拼缝/缝线结构一并盖掉。fill_src 与锚点同源，图案相位天然连续。

    痛点：用户把整个鞋面圈进去，模型却只换它认得出是「布」的那几块，
    皮革拼条、眼片、包边原样留着 —— 看起来就是「选了整鞋面却没生成整鞋面」。
    模型没有「必须铺满」的硬约束，只能由我们在出图后校验。

    做法：逐组把成片与原图逐像素比对，找出几乎没动过的连通区域（≥该组面积的
    min_ratio），用该组面料按同一 scale/rot/明暗平铺补齐，再把补丁的 LAB 对齐
    到周围已经生成好的区域，羽化融合。开关 req["coverage_fill"]=False。

    材质守卫：只补「模型在同一组里确实换过的那些材质类别」。整鞋圈选时模型
    常故意不换橡胶大底/鞋带（那是它判断对了），无差别硬补会把大底也铺成布，
    反而更假。所以先看该组「已换像素」落在哪些材质类别上，只在那些类别里补。
    """
    meta = {"enabled": False, "groups": []}
    if req.get("coverage_fill") is False:
        return out, meta
    try:
        from PIL import ImageFilter
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        o = np.asarray(out.convert("RGB"), dtype=np.float32)
        b = np.asarray(base.convert("RGB"), dtype=np.float32)
        diff = np.abs(o - b).max(axis=2)
        try:
            thr = float(req.get("coverage_fill_thr", 10.0))
        except (TypeError, ValueError):
            thr = 10.0
        try:
            # 0.5%：模型常只漏一小条拼片/眼片，旧的 2% 会把这种漏画判成噪点跳过。
            # 2026-12-07 安全档：意图模式下模型漏画极少（实测 2.9%），0.5% 的阈值
            # 会把「模型刻意保留的鞋带/走线/鞋眼」也判成漏画，用平铺面料硬补
            # （实测补掉 20% 选区，缝线全糊成硬边色块）。安全档把阈值提到 5%，
            # 并默认打开材质守卫，只补模型「确实换过料」的那几类部件。
            _safe = (req.get("fabric_post_safe") is not False
                     and (_fabric_intent_on(req)
                          or req.get("fabric_post_safe") is True))
            _intent_fill = _safe and _fabric_intent_on(req)
            _def_min = 0.05 if _intent_fill else 0.005
            min_ratio = float(req.get("coverage_fill_min", _def_min))
        except (TypeError, ValueError):
            min_ratio = 0.05 if (req.get("fabric_post_safe") is not False
                                 and _fabric_intent_on(req)) else 0.005
        # 材质类别（可选）：没有就退化为「全选区可补」
        mats = {}
        if base_bytes and structure_expand is not None:
            try:
                mats = structure_expand.fetch_material_masks(base_bytes, (W, H)) or {}
                mats = {k: v for k, v in mats.items() if v is not None and v.any()}
            except Exception:                            # noqa: BLE001
                mats = {}
        touched = False
        for gi, g in enumerate(groups):
            gm, area, _ = _group_mask(base, g)
            if gm is None or area < 256:
                continue
            # 贴花（透明图元）模式：图元之间本来就是原鞋面，diff<thr 是正确结果，
            # 不是「漏画」。拿平铺/图案去补会把透明间隙填满，直接毁掉 decal。
            if fill_src is not None and g.get("_pat_single"):
                continue
            untouched = (diff < thr) & gm
            # 目标色参照：面料取 swatch 中位色，色系取单色。下面「AI 到底铺没铺料」
            # 的自检要用它。取不到就置 None，自检退回旧的彩度口径。
            _tgt_rgb = None
            try:
                _hex0 = g.get("color") or ""
                if not _hex0 and isinstance(g.get("color_spec"), dict):
                    _st0 = g["color_spec"].get("stops") or []
                    _hex0 = (_st0[0].get("px") or "") if _st0 else ""
                if _hex0:
                    _tgt_rgb = np.array(
                        [int(str(_hex0).lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)],
                        dtype=np.float32)
                elif g.get("fabric"):
                    _sw0 = Handler._decode_image(g.get("fabric") or "")
                    if _sw0 is not None:
                        _tgt_rgb = _median_rgb(_sw0)
            except Exception:                            # noqa: BLE001
                _tgt_rgb = None
            # 2026-12-02 修正：旧版只用「整个选区重叠最多的那一类材质」当守卫，
            # 用户勾的选区常跨多个部件（网眼+皮革拼条+包边），主类别之外的漏画
            # 被整块裁掉 —— 表现就是「选区只生成了一部分」。改为：按未动区域
            # 自己落在哪些材质上逐块判定，只在「模型确实换过该类材质的像素旁」
            # 补；拿不到材质分割时不裁，绝不静默跳过。
            #
            # 2026-12-02 三次修正（选区没铺满 / 范围与选区不一致）：
            # 用户手画的选区是精确的，线内就该 100% 铺满面料。旧版「材质守卫」
            # 只补模型已换过的材质类别 —— 一个选区横跨皮革+麂皮斜纹+鞋头拼片时，
            # 模型只换了皮革，斜纹那几块被守卫整块裁掉 → 露原色，表现就是
            # 「选区没铺满 / 生成范围和选的区不一致」。改为默认**不做材质守卫**，
            # 选区内所有未动像素一律补齐。仅当请求显式 coverage_fill_material_guard=true
            # 才回退到旧的按材质类别裁剪（那种场景是整鞋圈选、模型故意不换大底）。
            use_mat_guard = req.get("coverage_fill_material_guard") is True
            # 2026-12-07 安全档：意图模式默认开材质守卫 —— 模型没换的部件
            # （鞋带/鞋眼/包边）是它判断对了，不该被平铺面料无差别补掉。
            if (req.get("coverage_fill_material_guard") is None
                    and req.get("fabric_post_safe") is not False
                    and _fabric_intent_on(req)):
                use_mat_guard = True
            if not use_mat_guard:
                # 全补：什么都不裁。下面的形态学清理与 min_ratio 仍生效。
                pass
            else:
                edge_band = None
                try:
                    from PIL import ImageFilter as _IF
                    er = np.asarray(
                        Image.fromarray((gm * 255).astype(np.uint8))
                        .filter(_IF.MinFilter(11))) > 127
                    edge_band = gm & ~er                    # 选区内边缘 ~5px
                except Exception:                          # noqa: BLE001
                    edge_band = None
                guard = None
                if mats and untouched.any():
                    try:
                        changed = (diff >= thr) & gm
                        changed_kinds = {k for k, m in mats.items()
                                         if (changed & m).sum() >= 64}
                        if changed.sum() >= max(256, area * 0.02) and changed_kinds:
                            guard = np.logical_or.reduce(
                                [mats[k] for k in changed_kinds if k in mats])
                            if (edge_band is not None
                                    and req.get("coverage_fill_edge_guard") is not False):
                                untouched = (untouched & edge_band) | (untouched & ~edge_band & guard)
                            else:
                                untouched = untouched & guard
                    except Exception:                      # noqa: BLE001
                        pass
            # 第二判据：彩度（coverage_fill_neutral，默认 auto）。
            # diff=|out-base| 只能认出「没动过的原图」。AI 若把白中底压平后又重画一遍
            # 白（f06 实测：选区内彩度中位 2.7，与原图白底几乎同色），diff 立刻 >10，
            # 被判成「AI 已生成」跳过 —— 面积只补到 60%，剩下大片白斑。实测那 21%
            # 被漏掉的像素全是中性色（发泡/橡胶 C≈3），而面料 C≈25~30，彩度分得开。
            # 为免把 AI 正常渲染出的皮革高光（亮而低彩，实测占 6.5%）也当残留抹掉，
            # 先用 ok 区自检：ok 区本身是中性色 → AI 根本没上色 → 中性像素一律算残留；
            # ok 区是面料色 → 那些低彩像素是高光，保持旧行为。
            _neu = str(req.get("coverage_fill_neutral", "auto"))
            _ai_blank = False
            if _neu != "off":
                try:
                    lab_chk = recompose.rgb_to_lab(o)
                    c_o = np.sqrt(lab_chk[..., 1] ** 2 + lab_chk[..., 2] ** 2)
                    l_o = lab_chk[..., 0]
                    ok0 = gm & ~untouched
                    c_thr = float(req.get("coverage_fill_neutral_chroma", 8.0))
                    l_thr = float(req.get("coverage_fill_neutral_min_l", 60.0))
                    # 自检「AI 到底有没有铺料」：优先用铺料口径（色度是否转向目标色），
                    # 只有目标色与底图本来就接近时才退回彩度口径。
                    # 旧实现只看着色后 ok 区的彩度中位，f01 那种「大面板铺了、包边留着」
                    # 会被判成没铺（ok 区正好是橄榄绿包边，C≈10），然后整片平涂，
                    # 把包边和走线一起抹掉 —— 成片比原片更差。
                    _pf, _psep = painted_fraction(o, base, gm, _tgt_rgb)
                    if _psep >= UNCOVERED_SEP_MIN:
                        _pmin = float(req.get("coverage_fill_min_painted", 0.05))
                        _ai_blank = _pf < _pmin
                    else:
                        _ai_blank = (ok0.sum() < max(256.0, area * 0.02)
                                     or float(np.median(c_o[ok0])) < c_thr * 1.5)
                    # 2026-12-04 第二判据：铺料低 ≠ AI 没画。f03 画了深灰网眼
                    # （非目标白）铺料仅 1.0%，旧逻辑补白后灰/白网眼交错成鳞片状，
                    # 比不补更差。raw 相对 base 的大面积变化可与真没画分开：
                    # f03 changed 54.7% / dE90 17.28，f08 真没画 37.0% / 6.12。
                    # 命中就整组跳过补齐（保留 AI 原片），且必须在上面的 add
                    # 之前判断 —— 一旦叠白再算就分不开了。
                    # 2026-12-04 二次修正：真实生图 f03 新样本铺料 5.74% 越过
                    # _ai_blank 的 5% 门控，但 changed=96%/dE90=41 明显画错色。
                    # 检查条件放宽到铺料 <15%（WRONG_COLOR_PAINT_MAX），
                    # 主判据的补齐触发阈值不变；全 9 组核对无误伤（见常量注释）。
                    # 只对铺料口径适用的组（sep 足够）启用，避免误伤同色换料。
                    # 开关 coverage_fill_wrong_color_guard=False 回到旧行为。
                    if (_psep >= UNCOVERED_SEP_MIN and _pf < WRONG_COLOR_PAINT_MAX
                            and req.get("coverage_fill_wrong_color_guard", True) is not False):
                        _wrong, _wi = painted_wrong_color(
                            Image.fromarray(np.clip(o, 0, 255).astype(np.uint8)), base, gm)
                        if _wrong:
                            meta["groups"].append({
                                "group": gi + 1, "name": g.get("name"),
                                # 保留 filled_px/ratio=0，避免 cov_meta 日志遍历
                                # 时 KeyError（同批一组跳过、一组补齐的情形）
                                "filled_px": 0, "ratio": 0.0,
                                "skipped_wrong_color": True,
                                "changed": _wi["changed"], "de_p90": _wi["de_p90"]})
                            sys.stderr.write(
                                f"  [漏画补齐] 第 {gi + 1} 组 AI 画了但画错色"
                                f"（变化 {_wi['changed']:.1%} / dE90 {_wi['de_p90']:.1f}），"
                                f"跳过补齐，保留 AI 原片\n")
                            continue
                    if _neu == "always" or _ai_blank:
                        add = gm & (c_o < c_thr) & (l_o > l_thr)
                        if add.sum() >= max(256.0, area * 0.01):
                            untouched = untouched | add
                            sys.stderr.write(
                                f"  [漏画补齐] 第 {gi + 1} 组 AI 未上色（铺料 "
                                f"{100 * _pf:.1f}%，ok 区彩度中位 "
                                f"{float(np.median(c_o[ok0])) if ok0.any() else 0:.1f}），"
                                f"补中性残留 {int(add.sum())}px"
                                f"（占该组 {100.0 * add.sum() / area:.0f}%）\n")
                    # 同一份自检结果留给下面的颜色对齐用（_ai_blank 在同一轮循环
                    # 作用域内）：AI 没上色时 ok 区是白底，拿它当对齐基准会把补丁
                    # 又拉回白色（实测 136,132,126）。
                except Exception:                      # noqa: BLE001
                    pass
            if untouched.sum() < max(256.0, area * min_ratio):
                continue
            # 形态学清理：只抹散点噪点，不再用大核开运算把细长拼条整条磨掉。
            # 旧版 k=min(W,H)*0.006（2048 图约 12px）会把 10px 宽的皮革拼条
            # 全部判成「巧合相似」而丢掉，正是漏画补不全的直接原因。
            k = int(max(3, min(7, round(min(W, H) * 0.0025))))
            if k % 2 == 0:
                k += 1
            m8 = Image.fromarray((untouched * 255).astype(np.uint8))
            m8 = m8.filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
            untouched = np.asarray(m8) > 127
            if untouched.sum() < max(200.0, area * min_ratio):
                continue
            if fill_src is not None:
                # 图案页：直接用确定性图案渲染结果做补丁源。
                # 它已经是「图案反照率 × 原图 shading / 缝线 / 边 AO」的物理合成，
                # 所以补出来的块和周围是同一套平铺相位、同一套结构光影，
                # 不会出现鞋头突然变密/变形或拼缝被抹平。
                fill_im = fill_src.convert("RGB")
                if fill_im.size != (W, H):
                    fill_im = fill_im.resize((W, H), Image.LANCZOS)
            else:
                fab = Handler._decode_image(g.get("fabric") or "")
                if fab is None:
                    continue
                fab = _apply_bright(fab, g.get("bright"))
                try:
                    fill_im, _info = render_local.render_replace(
                        base.convert("RGB"), fab, g.get("polys") or [],
                        scale=_numv(g, "scale", 1.0), ox=_numv(g, "ox", 0.0),
                        oy=_numv(g, "oy", 0.0), rot=_numv(g, "rot", 0.0),
                        opacity=_numv(g, "opacity", 1.0),
                        mode=g.get("mode") or "repeat",
                        texture_mode=g.get("texture_mode") or "median",
                        # strength=1：面料按底图明暗上色（和编辑器里看到的预览一致）。
                        # 用 0.55 会把原图的拼缝/压花/结构线一起抹平，补出来是一块
                        # 平板布，比不补还假。
                        strength=1.0,
                        mask=g.get("mask"))
                except Exception as e:                           # noqa: BLE001
                    sys.stderr.write(
                        f"  [漏画补齐] 第 {gi + 1} 组平铺失败，跳过: "
                        f"{type(e).__name__}: {e}\n")
                    continue
                if fill_im.size != (W, H):
                    fill_im = fill_im.resize((W, H), Image.LANCZOS)
            fill = np.asarray(fill_im.convert("RGB"), dtype=np.float32)
            # 颜色/明暗对齐：把补丁拉到周围「AI 已生成」区域的色度与亮度上，
            # 否则补出来会比周围亮一档，像打了补丁。
            # coverage_fill_align（默认 auto）：该对齐假定 ok 区真是 AI 生成好的结果；
            # 但 AI 大范围漏画时（实测 f06 漏画 61%）ok 区自己也是原图白色，棕色补丁
            # 会被整体拉白 —— 面积补上了、颜色一点没补上。auto 下若 ok 区与底图几乎
            # 一致（=同样是没动过的原图），判定基准不可信，跳过颜色对齐，保留 swatch
            # 本色 + 底图明暗。false 强制跳过，true 恢复旧行为。
            ok = gm & ~untouched
            _align_req = req.get("coverage_fill_align", "auto")
            _align = _align_req is not False
            if _align and _align_req == "auto" and _ai_blank:
                # AI 没上色 ⇒ ok 区是白底，不能当基准。这条比下面的 |ΔL| 判据更早、
                # 也更准：ok 区只有 2% 时 ΔL 可能照样很大（AI 白 vs 底图灰白），
                # 判据会放行，补丁被整体拉白。
                _align = False
                sys.stderr.write(
                    f"  [漏画补齐] 第 {gi + 1} 组 AI 未上色，跳过颜色对齐\n")
            if _align and _align_req == "auto" and ok.sum() > 200:
                try:
                    _db = float(abs(recompose.rgb_to_lab(o)[..., 0][ok].mean()
                                    - recompose.rgb_to_lab(b)[..., 0][ok].mean()))
                    if _db < float(req.get("coverage_fill_align_min_dl", 3.0)):
                        _align = False
                        sys.stderr.write(
                            f"  [漏画补齐] 第 {gi + 1} 组 ok 区与底图仅差 {_db:.1f} L"
                            f"（AI 未真正改色），跳过颜色对齐，避免补丁被拉白\n")
                except Exception:                            # noqa: BLE001
                    pass
            if _align and ok.sum() > 200:
                try:
                    lab_o = recompose.rgb_to_lab(o)
                    lab_f = recompose.rgb_to_lab(fill)
                    d = lab_o[ok].mean(axis=0) - lab_f[untouched].mean(axis=0)
                    lab_f = lab_f + (d * np.array([1.0, 1.0, 1.0], np.float32)).reshape(1, 1, 3)
                    # 高频能量对齐：平铺面料是「平」的，直接贴上去就是一块没质感的
                    # 补丁。把补丁的微对比拉到周围 AI 已生成区域的水平，才揉得进去。
                    lf = recompose._blur(lab_f[..., 0], 2.0)
                    hf_f = lab_f[..., 0] - lf
                    lo_ = recompose._blur(lab_o[..., 0], 2.0)
                    hf_o = lab_o[..., 0] - lo_
                    s_f = float(hf_f[untouched].std())
                    s_o = float(hf_o[ok].std())
                    if s_f > 1e-3 and s_o > 1e-3:
                        hf_f = hf_f * min(3.0, s_o / s_f)
                        lab_f[..., 0] = lf + hf_f
                    fill = np.clip(recompose.lab_to_rgb(lab_f), 0, 255)
                except Exception:                            # noqa: BLE001
                    pass
            # 覆盖范围比「没动过」略外扩，盖住 AI 留下的过渡边。
            # 扩 3px + 羽化 6px：补丁要延伸到选区边缘那圈「AI 没渲染到位」的
            # 像素，但不能越过 gm —— 选区外仍由后面的收口冻结严格回贴原图。
            ud = _dilate_square(untouched, 3) & gm
            al = np.clip(recompose._feather_mask(ud.astype(np.float32), border_px=6.0),
                         0, 1)[..., None]
            o = o * (1.0 - al) + fill * al
            touched = True
            meta["groups"].append({
                "group": gi + 1, "name": g.get("name"),
                "filled_px": int(untouched.sum()),
                "ratio": round(float(untouched.sum()) / max(1, area), 3)})
        if not touched:
            return out, meta
        meta["enabled"] = True
        return Image.fromarray(np.clip(o, 0, 255).astype(np.uint8)), meta
    except Exception as e:                                   # noqa: BLE001
        meta["error"] = f"{type(e).__name__}: {e}"
        return out, meta


def _group_mask(base: Image.Image, g: dict) -> tuple[np.ndarray | None, int, tuple]:
    """取某组的布尔选区，并返回 (mask, 面积px, bbox(x0,y0,x1,y1))。

    优先用前端发来的像素 mask，退回多边形栅格化。两阶段控制锁和权重直传
    施工单共用，避免两条链路算出来的面积/母题个数不一致。
    """
    W, H = base.size
    gm = None
    mk = g.get("mask")
    if mk is not None:
        try:
            a = np.asarray(mk)
            if a.shape != (H, W):
                a = np.asarray(Image.fromarray((a.astype(np.uint8) * 255))
                               .resize((W, H), Image.NEAREST)) > 127
            gm = a.astype(bool)
        except Exception:
            gm = None
    if gm is None:
        polys = [p for p in (g.get("polys") or [])
                 if isinstance(p, (list, tuple)) and len(p) >= 3]
        if polys:
            try:
                gm = render_local._rasterize(polys, W, H)
            except Exception:
                gm = None
    if gm is None or not gm.any():
        return gm, 0, (0, 0, 0, 0)
    ys, xs = np.where(gm)
    return gm, int(gm.sum()), (int(xs.min()), int(ys.min()),
                              int(xs.max()) + 1, int(ys.max()) + 1)


# ── 绘制层级（越小越先画，越大越靠上层）────────────────────────────────
# 2026-12-09 17:40 用户定（**编织除外**）：
#   「常规面料遇到多选区多面料时，以平面的麂皮、布纹、牛仔优先生成，
#     然后到网格，皮革、羊羔绒，最后到带毛的。」
# 物理理由：越薄越贴合的料越先铺，铺完再往上叠厚料，最后叠毛（毛丝是
# 最高频、最上层的东西，最后画才能把毛尖压到已有接缝/相邻面料之上）。
# 编织仍是最先（LAYER_BRAID=0），其规则与本表无关。
LAYER_BRAID = 0                 # 编织（唯一位于常规之前的层级）
LAYER_FLAT = 1                  # 平面薄料：麂皮/绒面、布纹/帆布/牛仔、针织
LAYER_MESH = 2                  # 网格：网布/网眼/飞织
LAYER_LEATHER_SHEARLING = 3     # 皮革（光面/压花）、羊羔绒（卷毛/摇粒绒）
LAYER_FUR = 4                   # 带毛的：长毛/短毛/横条毛/皮草（物理最上层）

# 羊羔绒虽是绒毛，但用户明确把它和皮革同层（在"带毛的"之前），
# 所以必须先于通用「毛」判定，否则会被认成 fur_short 排到最后。
_SHEARLING_WORDS = (
    "羊羔", "卷毛", "剪毛", "羔羊", "摇粒", "毛圈绒",
    "shearling", "fleece", "teddy", "lambswool", "sherpa", "polar fleece",
)
# 平面薄料：先判麂皮类（"反毛/翻毛"含"毛"字，必须先于下面的毛类判定）
_FLAT_WORDS = (
    "麂皮", "绒面", "反毛", "翻毛", "磨砂", "磨绒", "磨面",
    "suede", "nubuck",
    "布纹", "帆布", "牛仔", "亚麻", "牛津", "人字", "斜纹", "平纹", "机织",
    "梭织", "灯芯绒", "woven cloth", "woven fabric",
    "canvas", "denim", "linen", "oxford", "herringbone", "twill",
    "cordura", "jersey", "ripstop", "corduroy", "chambray",
    "针织", "罗纹", "华夫", "威化", "毛线",
    "knit", "rib", "waffle", "sweater",
)
_MESH_WORDS = (
    "网布", "网眼", "网孔", "飞织", "大网", "三明治网",
    "mesh", "flyknit", "airmesh", "engineered mesh",
)
_FUR_WORDS = (
    "长毛", "短毛", "毛绒", "皮草", "横条", "条纹", "斑马",
    "毛草", "仿毛", "人造毛", "兔毛", "狐狸毛", "貂毛", "貉子毛",
    "fur", "pile", "plush", "stripe", "striped", "zebra", "mohair",
)
_LEATHER_WORDS = (
    "皮革", "牛皮", "羊皮", "猪皮", "漆皮", "超纤", "荔枝", "摔纹",
    "鳄鱼", "蛇纹", "压花", "皮",
    "leather", "calf", "nappa", "patent", "pebble", "emboss", "grain", "pu",
)


def material_layer_rank(g: dict) -> int:
    """多组串行时的绘制层级（越小越先画，越大越靠上层）。

    2026-12-09 15:05 统一到一处：之前只有 intent_v3 内联算过顺序，
    而多组请求实际走的是 `_generate_serial`（user 顺序 for 循环），
    于是 v3 里改的顺序对多选区完全无效 —— 长毛仍然先画、被后画的横条毛切边。

    2026-12-09 17:40 用户重定层级（**编织除外**）：
      编织 → 平面薄料(麂皮/布纹/牛仔/针织) → 网格 → 皮革/羊羔绒 → 带毛的
    判定基于**名字/分类文本**而不是 resolve_material_key 的键值，因为：
      · 牛仔/帆布/布纹在原 key 表里没有入口，会一路落到 leather_pebbled 兜底
        → 被排到"皮革"层，与用户要求相反；
      · 羊羔绒与短毛共用 fur_short 键，但用户要求前者跟皮革同层、后者最后。
    key 只作最后兜底。
    """
    try:
        if intent_fabric.group_is_braid(g):
            return LAYER_BRAID
    except Exception:                                            # noqa: BLE001
        pass
    text = " ".join(str(g.get(k) or "") for k in
                    ("mat_name", "name", "mat_category", "mat_class")).lower()

    def _has(words) -> bool:
        return any(w in text for w in words)

    if _has(_SHEARLING_WORDS):
        return LAYER_LEATHER_SHEARLING
    if _has(_FLAT_WORDS):
        return LAYER_FLAT
    if _has(_FUR_WORDS):
        return LAYER_FUR
    if _has(_MESH_WORDS):
        return LAYER_MESH
    if _has(_LEATHER_WORDS):
        return LAYER_LEATHER_SHEARLING
    # 文本没线索 → 退回材质键兜底
    try:
        key = intent_fabric.resolve_material_key(
            " ".join(str(g.get(k) or "") for k in ("mat_name", "name")),
            " ".join(str(g.get(k) or "") for k in ("mat_category", "mat_class")))
    except Exception:                                            # noqa: BLE001
        key = ""
    if key in ("fur_long", "fur_short", "fur_stripe"):
        return LAYER_FUR
    if key == "mesh_flyknit":
        return LAYER_MESH
    if key == "woven":
        return LAYER_FLAT
    if key in ("suede", "knit_rib"):
        return LAYER_FLAT
    return LAYER_LEATHER_SHEARLING


def _fabric_label(g: dict) -> str:
    """组的面料标签（归一化文本），用于判断两个选区是否填的同一种面料。"""
    return " ".join(str(g.get(k) or "") for k in
                    ("mat_name", "name")).strip().lower()


def multi_once_enabled(req: dict, groups: list) -> bool:
    """多选区是否走「一次同步出图」。

    auto（默认）：**只有全部选区用同一种面料标签时才同步**。
    2026-12-10 14:0x 实测教训（3 组不同面料一次同出）：条纹毛组 bbox 覆盖整个
    侧身，膨胀后有效贴回 186814px，把另外两组淹掉 —— 麂皮覆盖率只剩 26%，
    兜底「补色不补纹」填出一块没有纹理的平涂棕块（用户圈出的"鞋舌不明选区"），
    鞋面选区也等于没生成。不同材质的模型注意力会互相挤占，必须分开渲染。
    显式 intent_multi_once=1/0 可强制开/关。
    """
    raw = req.get("intent_multi_once", "auto")
    txt = str(raw).strip().lower()
    if txt in ("", "auto", "none"):
        try:
            labels = {_fabric_label(g) for g in groups}
        except Exception:                                        # noqa: BLE001
            return False
        # 2026-12-10 14:1x：自动模式**最多 2 组**同步。
        # 实测 3 组同出时 prompt 从 14846 被预算裁到 9598（上限 9600），
        # 砍掉的正是"画满选区/按数值复现/PBR 凹凸"这些判决段 ——
        # 与 2026-12-09 预算压到 4000 时漏画 54% 的事故同源。
        # 2 组是长期验证过的「4 图双组」形态；3 组及以上交给串行，
        # 每组独占一份完整预算。
        return len(labels) == 1 and len(groups) == 2
    try:
        return bool(int(raw))
    except (TypeError, ValueError):
        return True


def serial_batch_order(groups: list, base: Image.Image,
                       same_label_small_first: bool = True) -> list[int]:
    """多组串行的绘制顺序：先按层级（编织 → 平面薄料 → 网格 → 皮革/羊羔绒
    → 带毛的，见 LAYER_* 常量），同层按面积降序。

    2026-12-09 15:37 用户定：**只有一个选区且填了编织面料时不走层级排序**，
    直接单次生成；层级顺序只在出现两个及以上选区时才生效。

    2026-12-10 13:4x 用户定：**同一面料标签的多个选区，改为小选区先画**
    （其余顺序一律不变）。同一标签必然落在同一层级、在结果里连续，所以只在
    每一段同标签内部把面积序翻成升序，段与段之间的位置不动。
    开关：serial_same_fabric_small_first=0 → 回到同层面积降序。
    """
    if len(groups) == 1:
        try:
            if intent_fabric.group_is_braid(groups[0]):
                return [0]
        except Exception:                                        # noqa: BLE001
            pass
    areas = []
    for _g in groups:
        try:
            _m, _a, _b = _group_mask(base, _g)
        except Exception:                                        # noqa: BLE001
            _a = 0
        areas.append(int(_a or 0))
    order = sorted(range(len(groups)),
                   key=lambda i: (material_layer_rank(groups[i]), -areas[i]))
    if same_label_small_first and len(order) > 1:
        labels = [_fabric_label(groups[i]) for i in range(len(groups))]
        _i = 0
        while _i < len(order):
            _j = _i + 1
            while _j < len(order) and labels[order[_j]] == labels[order[_i]]:
                _j += 1
            if _j - _i > 1:
                order[_i:_j] = sorted(order[_i:_j], key=lambda k: areas[k])
            _i = _j
    return order


def _shoe_foreground_mask(base: Image.Image,
                          image_bytes: bytes | None = None) -> np.ndarray | None:
    """整鞋剪影（鞋面 + 鞋底），防止 AI 在鞋外背景上生成悬浮布片。

    权重直传的 mask 来自用户在画布上画的选区。选区多边形偶尔会越过鞋的轮廓
    吃到一点背景（尤其鞋舌/鞋口上方的浅色区），外扩缓冲圈又把这块一起送进
    AI —— 模型就按「白色区域 = 贴面料」在背景上生成一小片悬空的布。

    这里用结构分割接口的 upper + outsole 并集当整鞋剪影，把送 AI 的选区裁进
    剪影内。接口不可用时退化为「从图像四角洪水填充近白背景」的土办法。
    返回 None 表示完全拿不到剪影（此时不裁剪，保持旧行为）。
    """
    W, H = base.size
    fg = None
    try:
        import structure_expand as _se
        if image_bytes is None:
            buf = io.BytesIO()
            base.convert("RGB").save(buf, format="JPEG", quality=90)
            image_bytes = buf.getvalue()
        sm = _se.fetch_structure_masks(image_bytes, (W, H))
        upper, outsole = sm.get("upper"), sm.get("outsole")
        if upper is not None and outsole is not None:
            fg = upper | outsole
            # 剪影 sanity check：整鞋通常占画面 5%~60%。面积离谱时宁可不裁，
            # 也别把 legitimate 选区切没（白鞋白底时分割接口偶尔会翻车）。
            ratio = float(fg.mean()) if fg is not None else 0.0
            if fg is not None and fg.any() and 0.02 <= ratio <= 0.80:
                # 留 2px 容差，允许 AI 在轮廓边缘做过渡，别把鞋边上的布裁掉。
                from PIL import ImageFilter as _IF
                fg = np.asarray(Image.fromarray((fg * 255).astype(np.uint8))
                                .filter(_IF.MaxFilter(5))) > 127
                sys.stderr.write(
                    f"  [背景护栏] 结构剪影就绪，覆盖 {int(fg.sum())} px\n")
                return fg
            sys.stderr.write(
                f"  [背景护栏] 结构剪影面积异常（{ratio:.1%}），本次不裁剪\n")
            fg = None
    except Exception as e:                                       # noqa: BLE001
        sys.stderr.write(f"  [背景护栏] 结构剪影失败: {type(e).__name__}: {e}\n")
    # 退化方案：近白背景 + 从四角连通，剩下的算前景。2048 图先缩到 512 再算，够用。
    try:
        from PIL import ImageDraw
        scale = min(1.0, 512.0 / max(W, H))
        small = base.convert("RGB").resize(
            (max(1, int(W * scale)), max(1, int(H * scale))))
        a = np.asarray(small).astype(np.int16)
        light = (a.min(axis=2) > 222) & ((a.max(axis=2) - a.min(axis=2)) < 16)
        im = Image.fromarray((light * 255).astype(np.uint8), "L")  # 浅色=可走
        w, h = im.size
        for xy in ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)):
            if light[xy[1], xy[0]]:
                try:
                    ImageDraw.floodfill(im, xy, 128, thresh=0)
                except Exception:
                    pass
        back = np.asarray(im) == 128
        fg_small = ~back
        ratio = float(fg_small.mean())
        # 退化剪影只在「四角都接近白 = 确实是白底」时才可信。白鞋白底时鞋面会被
        # 一起按浅色 floodfill 吞掉，覆盖率离谱地低 —— 这时若照用，用户画的选区
        # 会被整块裁没，直接报「没有有效选区」。宁可返回 None 不裁剪。
        corners_light = bool(all(light[yy, xx] for yy, xx in
                                 ((0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1))))
        if fg_small.any() and corners_light and 0.02 <= ratio <= 0.85:
            fg = np.asarray(Image.fromarray((fg_small * 255).astype(np.uint8))
                            .resize((W, H), Image.BILINEAR)) > 127
            sys.stderr.write(
                f"  [背景护栏] 退化剪影（近白背景），覆盖 {int(fg.sum())} px"
                f"（{ratio:.1%}）\n")
        else:
            sys.stderr.write(
                f"  [背景护栏] 退化剪影不可信（四角浅色={corners_light}，"
                f"覆盖率 {ratio:.1%}），本次不裁剪\n")
    except Exception as e:                                       # noqa: BLE001
        sys.stderr.write(f"  [背景护栏] 退化剪影也失败: {type(e).__name__}: {e}\n")
    return fg


# 生成时选区外扩：贴着选区边缘再吃进一圈，给 AI 留出过渡缓冲，
# 消除「新面料 vs 原鞋面」的硬切边和残留原面料细条。
# 半径按图片短边 1% 自适应，钳制 6–12px（1024 鞋图约 10px）。
REGION_EXPAND_RATIO = 0.01
REGION_EXPAND_MIN = 6
REGION_EXPAND_MAX = 12
# 色系替换的过渡圈要比面料替换更宽：换色需要在边界外留出足够的重绘缓冲，
# 才能顺着鞋面结构把颜色「收」进接缝，而不是留一圈旧色硬边。
COLOR_EXPAND_RATIO = 0.018
COLOR_EXPAND_MIN = 12
COLOR_EXPAND_MAX = 28


def _expand_group_masks_numpy(masks: list, radius: int):
    """纯 numpy 外扩：多源 BFS 生长，每个新像素归属最近的原始选区。

    只处理所有选区的包围盒（外扩 radius+2），2400² 的图也只算局部，
    不依赖 scipy（缺 scipy 时 scipy 版的距离变换会整体失败，导致外扩从未生效）。
    距离口径与 scipy 的 binary_dilation(iterations=radius) 一致（四邻域曼哈顿），
    恰好落在中垂线上的像素归组号小的那组，结果稳定可复现。
    """
    H, W = next(m for m in masks if m is not None).shape[:2]
    valid = [(i, m) for i, m in enumerate(masks) if m is not None]
    if not valid:
        return [None] * len(masks), None, 0
    union = np.zeros((H, W), dtype=bool)
    for _, m in valid:
        union |= m
    if not union.any():
        return [None] * len(masks), None, 0
    ys, xs = np.where(union)
    pad = radius + 2
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(H, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(W, int(xs.max()) + pad + 1)
    owner = np.full((y1 - y0, x1 - x0), -1, dtype=np.int16)
    for k, (_, m) in enumerate(valid):
        sub = m[y0:y1, x0:x1]
        owner[(owner < 0) & sub] = k
    if radius > 0:
        for _ in range(radius):
            cand = np.full(owner.shape, 30000, dtype=np.int16)
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                sh = np.full(owner.shape, -1, dtype=np.int16)
                sy = slice(max(0, dy), owner.shape[0] + min(0, dy))
                dy_ = slice(max(0, -dy), owner.shape[0] + min(0, -dy))
                sx = slice(max(0, dx), owner.shape[1] + min(0, dx))
                dx_ = slice(max(0, -dx), owner.shape[1] + min(0, -dx))
                sh[dy_, dx_] = owner[sy, sx]
                cand = np.minimum(cand, np.where(sh >= 0, sh, 30000))
            grow = (owner < 0) & (cand < 30000)
            if not grow.any():
                break
            owner[grow] = cand[grow]
    out = [None] * len(masks)
    for k, (i, _m) in enumerate(valid):
        a = np.zeros((H, W), dtype=bool)
        a[y0:y1, x0:x1] = (owner == k)
        out[i] = a
    total = np.zeros((H, W), dtype=bool)
    total[y0:y1, x0:x1] = owner >= 0
    return out, total, radius


def _expand_group_masks(masks: list, radius: int):
    """把每组选区向外扩一圈；相邻组扩出的部分互斥，归离得最近的原选区。

    返回 (expanded_masks, total_expanded, radius)。
    - expanded_masks 与原 masks 等长、一一对应（失效组为 None）
    - total_expanded 是并集，供区域贴回使用（贴回边界必须同步外扩，
      否则 AI 在缓冲圈里做的过渡会被原图盖掉，等于白扩）
    - 相邻组互斥用距离变换归属：每个扩出的像素只给最近的原选区，
      多组选区不会在同一像素都变白，避免串色。
    """
    pairs = [(i, m) for i, m in enumerate(masks)
             if m is not None and getattr(m, "any", lambda: False)()]
    if not pairs:
        return [], None, 0
    if radius <= 0:
        out = [None] * len(masks)
        for i, m in pairs:
            out[i] = m
        return out, np.logical_or.reduce([m for _, m in pairs]), 0
    try:
        from scipy import ndimage as _ndi
        dil = [_ndi.binary_dilation(m, iterations=radius) for _, m in pairs]
        dists = [_ndi.distance_transform_edt(~m).astype(np.float32)
                 for _, m in pairs]
        nearest = np.argmin(np.stack(dists, axis=0), axis=0)
        out = [None] * len(masks)
        for k, (i, _m) in enumerate(pairs):
            out[i] = dil[k] & (nearest == k)
        total = np.logical_or.reduce([out[i] for i, _ in pairs])
        return out, total, radius
    except ImportError:
        # 生产环境没有 scipy 是常态：用 numpy 版，外扩必须生效
        return _expand_group_masks_numpy(masks, radius)
    except Exception as e:                                   # noqa: BLE001
        sys.stderr.write(f"  [选区外扩] 失败，沿用原选区: {type(e).__name__}: {e}\n")
        out = [None] * len(masks)
        for i, m in pairs:
            out[i] = m
        return out, np.logical_or.reduce([m for _, m in pairs]), 0


def _numv(g: dict, key: str, default: float) -> float:
    try:
        v = g.get(key)
        return default if v is None or v == "" else float(v)
    except (TypeError, ValueError):
        return default


def _control_lock_block(base: Image.Image, groups: list[dict]) -> str:
    """
    把编辑器里的数值控制复述成一段紧凑的 CONTROL LOCK（两阶段链路专用）。

    背景：两阶段链路把这些数值全部烧进了 Figure 1（贴图），提示词里却一个字
    都没有 —— 模型看不到「放大多少、转多少度、亮多少」，就会按自己的密度重排
    图案、重新打光。这段只做「复述 + 锁定」，不新增任何几何约束：几何仍以
    Figure 1 为准。

    只写模型看不出来的量：缩放 / 旋转 / 透明度 / 明暗 / 区域占比 / 材质名，
    以及由「小样周期 × scale」换算出的**鞋面母题周期**（绝对锚点，模型可以
    直接照着数）。没有可写数值时返回空串，调用方原样跳过（行为与改造前一致）。
    """
    W, H = base.size
    total = max(1, W * H)
    lines = []
    for g in groups:
        sc = _numv(g, "scale", 0.0)
        rot = _numv(g, "rot", 0.0)
        op = _numv(g, "opacity", 1.0)
        br = _numv(g, "bright", 1.0)

        # 组内 mask：优先像素掩膜（结构精炼后更准），退回多边形光栅化。
        gm, area, _ = _group_mask(base, g)

        bits = []
        if sc > 0:
            bits.append(f"pattern scale ×{sc:.3f}")
        if abs(rot) >= 0.05:
            bits.append(f"rotation {rot:+.1f}° clockwise")
        if abs(op - 1.0) >= 0.01:
            bits.append(f"opacity {op * 100:.0f}%")
        if abs(br - 1.0) >= 0.01:
            bits.append(f"brightness ×{br:.2f}")
        if area > 0:
            bits.append(f"area {100.0 * area / total:.1f}% of frame")
            # 绝对锚点：小样周期 × scale = 鞋面上的真实周期 → 区域内重复几次。
            # 相对倍率（×1.25）模型无法换算成个数；「重复 13 次」它能照着数。
            per_s = None
            if gm is not None and sc > 0:
                try:
                    fab = _b64_to_image(g.get("fabric") or "")
                    if fab is not None:
                        per_s = _motif_period(np.asarray(fab.convert("L"),
                                                         dtype=np.float32))
                except Exception:
                    per_s = None
            if per_s:
                period = per_s * sc
                ys, xs = np.where(gm)
                bw = int(xs.max() - xs.min() + 1)
                bh = int(ys.max() - ys.min() + 1)
                bits.append(
                    f"motif period ≈ {period:.0f}px on the shoe "
                    f"(≈{bw / period:.1f} motifs across × ≈{bh / period:.1f} down)")
        mat = (g.get("mat_name") or "").strip()
        if mat:
            mtype = fabric_material.type_from_name(mat, g.get("mat_category") or "")
            bits.append(f"material {mat}" + (f" ({mtype})" if mtype else ""))
        if not bits:
            continue
        lines.append(f'  {g.get("name") or "material"}: ' + ", ".join(bits) + ".")

    if not lines:
        return ""
    return (
        "[CONTROL LOCK — editor values, already baked into Figure 1]\n"
        + "\n".join(lines) +
        "\n  These are measurements, not suggestions: reproduce them one-to-one. Figure 1 already\n"
        "  carries the correct scale, angle and brightness — do NOT re-tile, re-scale, rotate,\n"
        "  mirror or re-light the fabric. Brightness belongs to the fabric only; it must not\n"
        "  change the shoe's own lighting, shadows or the area's boundary.\n"
        "  Absolute anchor: COUNT the motifs visible inside the area in Figure 1 and keep the\n"
        "  SAME count and spacing in your result — do not add, remove or enlarge them."
    )


def _build_preset_prompt(text: str, afig: int, sfig: int, mfig: int) -> str:
    """材质库预埋提示词 → 本管线可执行提示词。

    库里写的文案通常是「双图编辑器」口径（image 1 = 鞋照、image 2 = 材质参考），
    而这套管线送的是多图（Figure 1 原图 + 每组 锚点/小样/遮罩）。这里做两件事：
      1) 把 image 1 / image 2 改写成真实的 Figure 编号；
      2) 末尾补一段 FIGURE MAP + 硬边界，明确「只在遮罩白区执行、黑区逐像素冻结」。
    """
    mapping = {1: 1, 2: sfig}

    def _sub(mo):
        n = int(mo.group(1))
        # 纯文字模式（sfig=0）没有小样可指：原文里若还残留「image 2」之类的引用，
        # 一律改指向文字规格，绝不能让它指到遮罩图上去。
        # 注意保留词形：原文多是「image 2's lace quality」，替换成
        # 「the written material specification」后接 's 读起来仍然通顺。
        if not sfig and n != 1:
            return "the written material specification"
        return f"Figure {mapping.get(n, n)}"

    body = re.sub(r"\bimages?\s*#?\s*(\d+)\b", _sub, text, flags=re.IGNORECASE)
    map_lines = [
        "\n\n[FIGURE MAP — THIS PIPELINE]",
        # 「图 1 是原始未编辑照片」必须写死：库里文案多是双图编辑器口径，模型
        # 很容易把选区当成「已经填好材质的成品预览」去延续它，于是把参考件的
        # 纹理/线条当作既有内容接着画。
        'Figure 1 = "image 1" = the UNEDITED original photo of the WHOLE shoe, exactly as '
        "shot. Nothing has been pre-filled, pre-composited or previewed anywhere in Figure 1. "
        "Use Figure 1 as the master of the entire shoe: read its real light direction, shadow "
        "shapes, camera perspective, the target part's true curvature and the neighbouring "
        "materials, so the edited area blends into this exact shoe instead of reading as an "
        "isolated patch. Only the surface material inside the mask changes; all light, "
        "geometry and context come from Figure 1.",
    ]
    if sfig:
        map_lines.append(
            f'Figure {sfig} = "image 2" = the material reference swatch (quality/optics only).')
    else:
        # 纯文字材质：只送了原图 + 遮罩。必须说清楚「没有参考图」，
        # 否则模型会拿原鞋自己的材质当参考，等于没换。
        map_lines.append(
            "NO separate material reference image is attached. The material is fully specified "
            "by the text above — build every optical and surface property from that description. "
            "Do not copy the shoe's own existing surface material as the new one. Figure 1 is "
            "still the master for lighting, geometry and context: obey its light direction and "
            "shadows, and make the new surface belong to this shoe. If the text does not name a "
            "colour, use the plain natural colour of that material family and keep it in harmony "
            "with the shoe's existing palette; never invent a colour that clashes with the photo.")
    if afig and afig != 1 and afig not in (sfig, mfig):
        map_lines.append(
            f"Figure {afig} = the same shoe with the target area marked; use it only to see "
            "WHERE the change goes, not what it should look like.")
    map_lines.append(
        f"Figure {mfig} = MASK: WHITE = the only pixels you may re-render as described above; "
        "BLACK = freeze pixel-for-pixel to Figure 1. The WHITE area only marks WHERE to work — "
        "it is a mask, not a picture of the result. Do not continue, extend, trace or copy "
        "anything you believe is drawn inside it; there is no pre-existing artwork there, only "
        "the original surface of Figure 1.")
    bridge = "\n".join(map_lines) + (
        "\n\n[HARD BOUNDARY]\n"
        f"Execute the instruction ONLY inside the WHITE area of Figure {mfig}. Outside it, nothing "
        "changes — no relighting, no recolour, no new parts, no added reflections, no extra "
        "shadows beyond what the original photo already shows. One shoe, same camera, same "
        "framing, same background. If the instruction above conflicts with Figure 1 on anything "
        "outside the white area, Figure 1 wins."
    )
    if not sfig:
        # 材质页专用（只有纯文字链路会走到这里）：把「不许形变」说到边界级别。
        # 实测模型最容易犯的两件事：(1) 把选区边界当成新接缝/台阶去画厚度；
        # (2) 顺手把部件轮廓描一遍，位置和粗细跟着偏 —— 看起来就是「形变」。
        bridge += (
            "\n\n[EDGE DISCIPLINE — ZERO DEFORMATION]\n"
            "The boundary of the WHITE area is the user's selection, not a design line: never "
            "turn it into a new seam, step, bevel, thickness edge or shadow line. The part keeps "
            "exactly the silhouette, position, size, taper, curvature and footprint it already "
            "has in Figure 1 — only its surface material changes. Do not move, rotate, widen, "
            "narrow, lengthen, straighten or sculpt anything; do not add or remove any "
            "structural feature. Any existing moulding, ribbing, groove, stitch, step, part "
            "line and fixing stays exactly where it is, at its original depth, under the new "
            "material. The result must overlay Figure 1 with no offset."
        )
    return body + bridge


def _extract_material_spec(prompt: str) -> str:
    """从材质库完整提示词里只抽出「该材质的专属描述」段。

    库里每条完整提示词 = 公共约束（GEOMETRY LOCK / STRUCTURE LOCK / SURFACE UNITY /
    PHYSICAL LIGHTING / LOCKED ZONE / NEGATIVE …，每组都重复）+ 一段带
    「(only change)」标记的专属材质描述。多组时公共约束由外层框架统一提供一份，
    这里只取专属段，避免 N 组把同一套约束拼 N 遍撑爆 prompt（>8000 字模型会画两只鞋）。

    安全降级：识别不到标记（自定义材质/格式变化）时原样返回，绝不丢信息。
    """
    text = (prompt or "").strip()
    if not text:
        return text
    lines = text.split("\n")
    mark = None
    for i, ln in enumerate(lines):
        if "(only change)" in ln.lower():
            mark = i
            break
    if mark is None:
        return text                      # 无标记 → 原样，交给外层
    # 专属段到下一个「全大写段落标题」或 NEGATIVE 为止
    end = len(lines)
    for j in range(mark + 1, len(lines)):
        s = lines[j].strip()
        if re.match(r"^[A-Z][A-Z \-\u2014]{3,}:", s) or s.startswith("NEGATIVE:"):
            end = j
            break
    seg = "\n".join(lines[mark:end]).strip()
    return seg or text                   # 万一抽空了也原样返回


def _build_material_multi_prompt(groups: list[dict], mat_prompts: list[str],
                                 mask_map: list[int]) -> str:
    """材质替换页·多选区：整鞋一次渲染，每个选区按【各自的】材质文字规格改，
    不送任何参考图/小样/锚点。单组走 _build_preset_prompt（措辞已单独调校）。

    用户口径（2026-12-08）：材质图只是「提示词的载体」，填入选区=告诉 AI 这个
    区域用哪段文字规格，不是让 AI 临摹那张图。交给 AI 的只有原图 + 各区 mask。

    长度护栏（2026-12-08）：每组只取材质专属描述段（_extract_material_spec），
    公共约束在本函数外层只写一份 —— N 组不再重复 N 套约束，避免 prompt 爆炸。
    """
    def _rewrite(text: str) -> str:
        # 纯文字链路没有小样：库文案里若残留 image 2（材质小样口径）一律改成
        # 「文字规格」，绝不能指到 mask 图上去。image 1 → Figure 1（原图）。
        def _sub(mo):
            n = int(mo.group(1))
            return "Figure 1" if n == 1 else "the written material specification"
        return re.sub(r"\bimages?\s*#?\s*(\d+)\b", _sub, text, flags=re.IGNORECASE)

    blocks = []
    for i, g in enumerate(groups):
        nm = g.get("name") or f"region {i + 1}"
        mfig = mask_map[i] if i < len(mask_map) else (2 + i)
        full = mat_prompts[i] if i < len(mat_prompts) else ""
        spec = _rewrite(_extract_material_spec(full))
        blocks.append(
            f'REGION {i + 1}/{len(groups)} "{nm}" — Figure {mfig} = MASK for THIS region:\n'
            f"  WHITE = the only pixels you may re-render; BLACK = freeze pixel-for-pixel to Figure 1.\n"
            f"  Material specification for THIS region ONLY (no reference image is attached):\n"
            f"  {spec}"
        )
    head = (
        "[TASK: CHANGE ONLY THE SURFACE MATERIAL INSIDE EACH WHITE MASK — ONE PASS, ONE SHOE]\n"
        "Figure 1 = the UNEDITED original photo of the WHOLE shoe, exactly as shot. Nothing has "
        "been pre-filled, pre-composited or previewed anywhere. Figure 1 is the master of the "
        "ENTIRE shoe: its real light direction, shadow shapes, camera perspective, each target "
        "part's true curvature and the neighbouring materials. Only the surface material inside "
        "the masks changes; all light, geometry and context come from Figure 1.\n"
        "NO material reference image is attached for ANY region. Each region's material is fully "
        "specified by its own text block below — build every optical and surface property from "
        "that text alone. Do not copy the shoe's own existing surface as the new material."
    )
    exec_ = (
        "\n\n[HOW TO EXECUTE]\n"
        "1. For every region, re-render ONLY the WHITE pixels of that region's MASK using that "
        "region's own material specification. NEVER use another region's specification here; "
        "do not average, swap or mix the regions.\n"
        "2. Keep every BLACK pixel outside ALL masks pixel-identical to Figure 1: no relighting, "
        "no recolour, no new parts, no added reflections or shadows, no blur.\n"
        "3. ONE shoe, same camera, same pose, same background. No second shoe, no collage.\n"
        "4. Make all edited regions belong to the SAME shoe: one consistent light direction and "
        "shadow logic taken from Figure 1, materials in harmony with its existing palette."
    )
    boundary = (
        "\n\n[HARD BOUNDARY]\n"
        "Execute each instruction ONLY inside the WHITE area of that region's MASK. Outside every "
        "white area nothing changes. If a specification conflicts with Figure 1 outside the mask, "
        "Figure 1 wins."
    )
    edge = (
        "\n\n[EDGE DISCIPLINE — ZERO DEFORMATION]\n"
        "A mask boundary is the user's selection, not a design line: never turn it into a new seam, "
        "step, bevel, thickness edge or shadow line. Each part keeps exactly the silhouette, "
        "position, size, taper, curvature and footprint it has in Figure 1 — only its surface "
        "material changes. Do not move, rotate, widen, narrow, lengthen, straighten or sculpt "
        "anything; do not add or remove structural features. Moulding, ribbing, grooves, stitches, "
        "step lines, part lines and fixings stay exactly where they are, at their original depth, "
        "under the new material. The result must overlay Figure 1 with no offset."
    )
    return head + "\n\n" + "\n\n".join(blocks) + exec_ + boundary + edge


def _pattern_build_order(base: Image.Image, groups: list[dict],
                         fig_map: list[int],
                         mask_map: list[int] | None = None,
                         anchor_map: list[int] | None = None) -> str:
    """图案替换施工单：逐组写死图案 Figure 编号 + 平铺数值。

    与面料施工单的区别：这里不描述「目标材质」，只要求把图案平铺到原材质表面。
    数值直接来自编辑器滑块（scale / rot / bright / mode）。
    2026-12-08：不再引用「已铺好的 TARGET 成片」，只引用平面布局草案 LAYOUT。
    """
    W, H = base.size
    total = max(1, W * H)
    lines = ["PATTERN PLACEMENT ORDER (apply exactly, one region at a time):"]
    for i, g in enumerate(groups):
        fig = fig_map[i] if i < len(fig_map) else 2 + i
        name = g.get("name") or f"region {i + 1}"
        gm, area, (x0, y0, x1, y1) = _group_mask(base, g)
        sc = _numv(g, "scale", 1.0)
        rot = _numv(g, "rot", 0.0)
        br = _numv(g, "bright", 1.0)
        op = _numv(g, "opacity", 1.0)
        mode = (g.get("mode") or "repeat").strip().lower()
        # 透明 PNG → single（贴花）：只画不透明图元，透明区不是颜料，不铺底不补边。
        # 满底 JPG → repeat（无缝平铺）。施工单按二选一分支，绝不叠加两套指令。
        tile_mode = "single" if (mode == "single" or g.get("_pat_single")) else "repeat"
        bw_px = max(1, x1 - x0)
        bh_px = max(1, y1 - y0)
        # 图案实际绘制宽 = 原图像素宽 × scale；ratio_pct 让 AI 数出「选区里几个母题」。
        pwh = g.get("pattern_wh") or []
        try:
            motif_w = float(pwh[0]) * sc if pwh and pwh[0] else 0.0
            motif_h = float(pwh[1]) * sc if len(pwh) > 1 and pwh[1] else 0.0
        except Exception:                                       # noqa: BLE001
            motif_w = motif_h = 0.0
        ratio_pct = 100.0 * motif_w / bw_px if motif_w else 100.0 * sc
        # 图元中心在选区里的百分比位置（用 ox/oy + 半宽半高，旋转前）
        ox = _numv(g, "ox", float(x0))
        oy = _numv(g, "oy", float(y0))
        cx_pct = 100.0 * (ox + motif_w / 2.0 - x0) / bw_px if motif_w else 50.0
        cy_pct = 100.0 * (oy + motif_h / 2.0 - y0) / bh_px if motif_h else 50.0
        cx_pct = max(0.0, min(100.0, cx_pct))
        cy_pct = max(0.0, min(100.0, cy_pct))

        lain = anchor_map[i] if anchor_map and i < len(anchor_map) and anchor_map[i] else 0
        head = f'  Region "{name}"'
        if lain:
            head += f" [LAYOUT Figure {lain}]"
        head += f" <- pattern Figure {fig}"
        if mask_map and i < len(mask_map) and mask_map[i]:
            head += f", mask Figure {mask_map[i]}"
        if area:
            head += (f" (white mask x {100*x0/W:.0f}-{100*x1/W:.0f}%, "
                     f"y {100*y0/H:.0f}-{100*y1/H:.0f}%, {100*area/total:.1f}% of frame)")
        lines.append(head + ":")
        # 布局图编号可能为 0（图案解不出来 / 引擎不可用）：这时不能写
        # "LAYOUT Figure 0"，退回纯数值描述，模型才不会去找一张不存在的图。
        _lay_ref = f"LAYOUT Figure {lain}" if lain else "the numeric placement below"
        if tile_mode == "single":
            lines.append(
                f"    PATTERN = Figure {fig} is a TRANSPARENT artwork (a decal). Place ONLY "
                f"its opaque motif at the position, scale and angle shown by {_lay_ref}. "
                f"The transparent area is NOT paint: do NOT fill it, do NOT add a "
                f"background, do NOT extend the motif, do NOT tile it. Outside the motif the "
                f"panel stays exactly as Figure 1.")
            lines.append(
                f"    SIZE = the motif occupies about {ratio_pct:.0f}% of the white region's "
                f"width and is centred at ({cx_pct:.0f}%, {cy_pct:.0f}%) of that region — "
                f"match {_lay_ref}'s motif count/size, do not rescale to a 'typical' "
                f"print size. The layout is a flat draft only; wrap it onto Figure 1's 3D surface.")
        else:
            lines.append(
                f"    TILING = Figure {fig} is a seamless repeat. Tile it across the whole "
                f"white mask at the phase, scale and angle shown by {_lay_ref}; "
                f"motif width ≈ {ratio_pct:.0f}% of the region width. Use its colours and "
                f"motifs exactly, never a similar pattern. The layout is a flat draft only — map "
                f"it onto the shoe's 3D surface.")
            lines.append(
                f"    SCALE = x{sc:.3f} relative to Figure {fig}'s own pixels — match the "
                f"layout's motif size and density, and keep that ONE motif size across the "
                f"whole region (no denser mini-repeat near the toe or edges).")
        lines.append(
            f"    ROTATION = {rot:+.1f} degrees clockwise from Figure {fig}'s orientation.")
        lines.append(
            f"    BRIGHTNESS = x{br:.2f} applied to the print only; Figure 1's own light, "
            f"highlights and shadows stay exactly as photographed.")
        lines.append(
            ("    OPACITY = 100% — the pattern fully covers the original print inside the mask."
             if abs(op - 1.0) < 0.01 else
             f"    OPACITY = {op*100:.0f}% — blend the pattern over the original surface at "
             f"this strength."))
        lines.append(
            "    EDGE = cover the whole white mask to its final pixel; blend the print into "
            "the panel's own seam / contact shadow and into any touching region with no cut "
            "line, halo, gap or uncovered strip. If LAYOUT stops short of the mask edge, "
            "EXTEND the artwork to cover the remaining white area.")
        lines.append(
            "    MATERIAL = keep Figure 1's original surface: same grain / weave / pores / "
            "seams / stitching / embossing. The pattern is a flat print on top, not a new "
            "material, and must not add pile or weave that Figure 1 does not show.")
    return "\n".join(lines)


def _weight_direct_lock_block(base: Image.Image, groups: list[dict],
                              fig_map: list[int],
                              color_map: list[str] | None = None,
                              mask_map: list[int] | None = None,
                              anchor_map: list[int] | None = None,
                              ao_map: list[int] | None = None,
                              relief_map: list[int] | None = None,
                              intent_mode: bool = False,
                              fur_tpl: bool = True) -> str:
    """权重直传专用「施工单」：把每块选区的面料 Figure 编号 + 全部滑块数值写成必做项。

    与两阶段的 _control_lock_block 有本质区别：直传时 Figure 1 是**没换面料的
    原图**，数值一个都没有烤进去。所以这里不能说 "already baked into Figure 1"
    （那会让模型以为什么都不用做），必须逐条写「你必须施加的量」，并给出模型
    能直接执行的绝对锚点（鞋面上的母题周期 px / 区域内应数出几个母题）。
    """
    W, H = base.size
    total = max(1, W * H)
    lines = []
    for i, g in enumerate(groups):
        fig = fig_map[i] if i < len(fig_map) else 2 + i
        name = g.get("name") or "material"
        gm, area, (x0, y0, x1, y1) = _group_mask(base, g)
        mat = (g.get("mat_name") or "").strip()
        matcat = g.get("mat_category") or ""
        mtype = fabric_material.type_from_name(mat, matcat) if mat else ""
        # 短毛不能被写成泛化的 fur（模型会脑补长毛皮草），施工单里明确短绒。
        short_pile = mtype == "fur" and fabric_material.is_short_pile(mat, matcat)

        sc = _numv(g, "scale", 1.0)
        rot = _numv(g, "rot", 0.0)
        op = _numv(g, "opacity", 1.0)
        br = _numv(g, "bright", 1.0)
        mode = g.get("mode") or "repeat"

        head = f'  Region "{name}"'
        if anchor_map and i < len(anchor_map) and anchor_map[i]:
            head += f" [TARGET Figure {anchor_map[i]}]"
        head += f" ← swatch Figure {fig}"
        if mask_map and i < len(mask_map) and mask_map[i]:
            head += f", mask Figure {mask_map[i]}"
        if ao_map and i < len(ao_map) and ao_map[i]:
            head += f", AO Figure {ao_map[i]}"
        if relief_map and i < len(relief_map) and relief_map[i]:
            head += f", RELIEF Figure {relief_map[i]}"
        if color_map and i < len(color_map) and color_map[i]:
            head += f" [REGION ID MAP {color_map[i]}]"
        if area:
            head += (f" (white mask x {100*x0/W:.0f}–{100*x1/W:.0f}%, "
                     f"y {100*y0/H:.0f}–{100*y1/H:.0f}%, {100*area/total:.1f}% of frame)")
        lines.append(head + ":")

        if mat:
            mtype_txt = "very short pile" if short_pile else mtype
            lines.append(f"    MATERIAL = {mat}" + (f" ({mtype_txt})" if mtype_txt else ""))
        else:
            lines.append(f"    MATERIAL = swatch Figure {fig}.")

        # 2026-12-08 补回 SCALE / ROTATION 数值：之前注释"已烤进 TARGET 锚点"
        # 就删掉了文字版，但模型不会严格照抄锚点——它把锚点当参考而不是约束。
        # 实测效果：scale 调大→AI 还是画小、rot=15°→AI 不旋转、ox/oy 偏移→
        # AI 仍按默认中心对齐。所以这里必须写死数值指令，和 pattern_build_order
        # 对齐（它本来就写了 SCALE / ROTATION）。
        #
        # 只对 repeat 平铺模式写 SCALE：single 贴花/材质原样替换不需要"x 倍缩放"。
        if str(mode).strip().lower() != "single":
            lines.append(
                f"    SCALE = x{sc:.3f} relative to swatch Figure {fig}'s own pixels — "
                f"match the TARGET figure's motif size and density EXACTLY; do NOT "
                f"rescale to a 'typical' fabric scale you prefer.")
        else:
            lines.append(
                f"    SCALE = keep the swatch Figure {fig}'s motif at its natural size "
                f"relative to the panel (do not blow up the print to cover the panel).")
        # rot 必须是绝对数值——之前没写，AI 永远按 0° 画
        if abs(rot) > 0.1:
            lines.append(
                f"    ROTATION = {rot:+.1f} degrees clockwise from swatch Figure {fig}'s "
                f"orientation — MATCH TARGET figure's angle EXACTLY; do NOT straighten it.")
        else:
            lines.append("    ROTATION = 0° — keep the swatch upright, do not tilt it.")
        # 偏移量只在用户真的改了默认位置时写（默认值和"bbox 中心 - 半宽"差不多）
        if abs(br - 1.0) > 0.02:
            lines.append(f"    BRIGHTNESS = x{br:.2f} applied to the new fabric only.")
        if abs(op - 1.0) > 0.01:
            lines.append(
                f"    OPACITY = {op*100:.0f}% — blend the new fabric at this strength over "
                f"the existing surface inside the mask.")

        # 下面继续：尺寸锚点 + 形态约束（对 no_period 类材质，如荔枝纹/毛丝/麂皮）
        # 只写「随机、不规则」而不给大小，模型会自己把颗粒画小画密，退化成规则蜂窝
        # （f04 实测：橙红荔枝纹被画成一遍遍重复的网格，换任何后处理都救不回来）。
        # 所以这类材质拆成两句：① 尺寸锚点（颗粒多少 px、横跨选区几颗）
        # ② 形态约束（不规则、不对齐成行列）。
        no_period = mtype in ("leather", "pu", "suede", "fur", "patent", "rubber")
        per = None
        fab_w = None
        if sc > 0:
            try:
                fab = _b64_to_image(g.get("fabric") or "")
                if fab is not None:
                    per = _motif_period(np.asarray(fab.convert("L"), dtype=np.float32))
                    fab_w = fab.width
            except Exception:
                per = None
        # 2026-12-07 意图模式：颗粒形态由主模板的「曲率函数 + 禁平铺」负责，
        # 施工单不再写任何颗粒数字。A/B 实测（reports/lovart_intent_ab/）中，
        # 带 MOTIFS 数字的工程写法把鞋底/鞋带/内衬全改黑，意图写法不带数字则
        # 保护部件全守住。数字是「工程指令」，会盖过主模板的视觉意图。
        if sc > 0 and per and not intent_mode:
            # 尺度换算：小样的像素周期不能直接当鞋面的像素周期。
            # swatch 512px 铺到 828px 宽的选区，颗粒要放大 828/512≈1.6 倍；
            # 漏掉这步会把颗粒算小一半以上，模型照着画就变成 60 多颗的密网格
            # （f04 实测：per=13px 直接当鞋面周期 → 61 颗横跨，视觉上就是蜂窝）。
            tile = max(1.0, (x1 - x0) / max(1, fab_w or (x1 - x0))) * sc
            target = per * tile
            across = (x1 - x0) / target if target > 0 else 0
            down = (y1 - y0) / target if target > 0 else 0
            if no_period:
                lines.append(
                    f"    SURFACE = random {mtype or 'grain'} taken from the swatch, "
                    f"with NO repeating grid. Grain size anchor: ≈{target:.0f}px per "
                    f"granule at Figure 1 scale, i.e. about {across:.0f} granules across "
                    f"× {down:.0f} down this panel — match that SIZE. Spacing stays "
                    f"irregular (varied granule size, wandering rows); never align the "
                    f"granules into a regular lattice, honeycomb or tile repeat.")
            else:
                lines.append(
                    f"    MOTIFS ≈{across:.1f} across × {down:.1f} down (match TARGET).")
        elif sc > 0 and no_period:
            if mtype == "fur" and fur_tpl:
                # 毛绒在意图模式下不能沿用 grain 措辞（会把立体毛丝画成平面绒布贴图）。
                _pile = "very short, dense, evenly cropped" if short_pile else "long, layered"
                lines.append(
                    f"    SURFACE = {_pile} individual hairs from the swatch, standing proud "
                    "with dark gaps between clumps and a few stray hairs at the boundary. "
                    "NOT a flat fuzzy print, NOT an even combed nap, NOT a tiled texture.")
            else:
                lines.append(
                    "    SURFACE = random grain/pile taken from the swatch. NO repeating "
                    "motif grid, NO tile rows, NO honeycomb: keep the swatch's own grain "
                    "size, spacing irregular, never aligned into a lattice.")
        # short_pile / AO / RELIEF 都由主模板 [RULE] 统一覆盖，不再逐组重复。

    if not lines:
        return ""
    color_rule = ""
    if any(color_map or []):
        color_rule = "  REGION ID MAP authoritative: match the Region line with that exact RGB.\n"
    return ("[BUILD ORDER]\n" + "\n".join(lines) + "\n" + color_rule)


def _color_build_order(base: Image.Image, groups: list[dict],
                       fig_map: list[int],
                       mask_map: list[int] | None = None,
                       anchor_map: list[int] | None = None,
                       cls_map: dict | None = None,
                       matref_map: list[int] | None = None) -> str:
    """色系替换专用施工单：逐组写「颜色数值 + 从选区判读材质的指令」。

    面料的 scale / rotation / motif / weave / AO 在这里全部不适用 —— 色卡是纯色或
    渐变，模型要照抄的是颜色、方向，以及**这块原材质染上该色之后应该长什么样**。

    2026-12-02 起不再把材质大类写成标签（旧版由部件名/像素启发式给出）。
    每组多送一张 MATERIAL REFERENCE：用户选区内的原图像素，模型看图自己判材质。
    cls_map / g["_color_cls"] 只用于本地预览与物理锚点，不写进 AI 施工单。
    """
    lines = []
    for i, g in enumerate(groups):
        spec = g.get("color_spec") or {}
        name = g.get("name") or f"region {i + 1}"
        fig = fig_map[i] if i < len(fig_map) else 2 + i
        head = f'  Region "{name}"'
        if anchor_map and i < len(anchor_map) and anchor_map[i]:
            head += f" [TARGET Figure {anchor_map[i]}]"
        head += f" ← COLOUR CARD Figure {fig}"
        if mask_map and i < len(mask_map) and mask_map[i]:
            head += f", mask Figure {mask_map[i]}"
        lines.append(head + ":")

        # 材质由选区图判读，不给标签、不给关键词暗示。
        if matref_map and i < len(matref_map) and matref_map[i]:
            lines.append(f"    MATERIAL REFERENCE F{matref_map[i]} = this region's original pixels.")
        mode = spec.get("mode") or "gradient"
        ctype = spec.get("type") or "linear"
        stops = spec.get("stops") or []
        stop_txt = "; ".join(
            f"{s.get('px', '#000000')}"
            + (f" ({s['pc'] if str(s.get('pc', '')).upper().startswith('PANTONE') else 'PANTONE ' + str(s['pc'])})" if s.get("pc") else "")
            + f" at {s.get('l', 0)}%"
            + (f" with {float(s.get('a', 1)) * 100:.0f}% opacity" if float(s.get("a", 1)) < 1 else "")
            for s in stops
        ) or "the colours shown in the colour card"
        if mode == "solid" or len(stops) == 1:
            lines.append(f"    COLOUR = SOLID {stop_txt}.")
        elif ctype == "radial":
            lines.append(f"    COLOUR = RADIAL: {stop_txt} — centre to edge.")
        else:
            angle = float(spec.get("angle") or 0)
            lines.append(f"    COLOUR = LINEAR {angle:.0f}°: {stop_txt}.")

    if not lines:
        return ""
    # W1：删去与主提示词 R1~R7 重复的物理/几何长段，只留逐组颜色数值。
    return "[BUILD ORDER]\nFigure 1 shows the original light; apply these colours to it.\n" + "\n".join(lines)


def _w1_trim_color_prompt(prompt: str, budget: int = 2500) -> str:
    """W1 color_prompt_budget：仅在超预算时删冗余句，保证 <=2500 字符。

    只用 R1~R7 / 顶部 REGION 行已经表达过的信息：
      1) BUILD ORDER 的引导句与 R1/R3 重复；
      2) MATERIAL REFERENCE Fxx 的释义与顶部 "MATERIAL Fxx" 及 R6 重复。
    prompt 未超预算时原样返回，绝不影响既有样本。
    """
    try:
        limit = int(budget)
    except (TypeError, ValueError):
        limit = 2500
    if len(prompt) <= limit:
        return prompt
    out = prompt.replace(
        "Figure 1 shows the original light; apply these colours to it.\n", "", 1)
    if len(out) > limit:
        out = out.replace(" = this region's original pixels.", " = original.")
    return out


def _enforce_region_and_transform(model_out: Image.Image, base: Image.Image,
                                  composite: Image.Image, groups: list[dict],
                                  hf_mix: float = 0.9) -> Image.Image:
    """
    生图硬约束（不依赖模型自觉）：
      1) 只采用「结构分割/已填面料」区域内的生成结果，区域外 100% 回贴原图；
      2) 区域内把本地合成图 composite 的纹理高频与色度回注 —— composite 是按
         前端 scale / rotation / opacity 精确渲染的，因此图案大小、旋转、透明度
         不会被模型改掉。
    """
    polys = []
    for g in groups:
        for p in (g.get("polys") or []):
            if isinstance(p, (list, tuple)) and len(p) >= 3:
                polys.append(p)
    if not polys:
        return model_out
    W, H = base.size
    out_W, out_H = model_out.size
    # 2K/4K 整图渲染：保持模型输出的高分辨率，把 base / composite 升采样、
    # polys 坐标按比例缩放。旧逻辑是反过来把模型输出缩小到 base 尺寸，
    # 会丢掉 2K/4K 清晰度（2048→1061），区域外回贴后整张图掉回低清。
    if (out_W, out_H) != (W, H):
        sx, sy = out_W / W, out_H / H
        base = base.resize((out_W, out_H), Image.LANCZOS)
        composite = composite.resize((out_W, out_H), Image.LANCZOS)
        polys = [[(x * sx, y * sy) for (x, y) in p] for p in polys]
        W, H = out_W, out_H
    if _NEW_PBR_OK:
        try:
            final, _met = recompose.merge(
                model_out, composite, base, polys, {},
                hf_mix=float(hf_mix), hard_holes=False, color_lock=True,
            )
            return final
        except Exception as e:
            sys.stderr.write(f"  区域约束合成失败(回退硬蒙版): {e}\n")
    # 兜底：硬蒙版，区域外严格保持原图
    mask = render_local._rasterize(polys, W, H)
    out = np.asarray(base.convert("RGB")).copy()
    M = np.asarray(model_out.convert("RGB"))
    out[mask] = M[mask]
    return Image.fromarray(out)


def _fabric_profile(im: Image.Image, k: int = 5) -> dict:
    """
    面料画像：判断"近纯色"还是"图案"，并把颜色拆成**底色**和**母题色**两个角色。

    为什么要拆角色：模型在"浅底深花"上很容易反过来画（白底黑点 → 黑底白点）。
    只给一串色值不够，必须明确"哪个是底、哪个是花"。

    纯色判据（不是单看主簇占比，细斜纹的纯色布也会被量化成好几簇）：
      主簇 ≥75%，或占比 ≥10% 的各簇之间最大 RGB 距离 <24。
    """
    try:
        small = im.convert("RGB").resize((64, 64), Image.LANCZOS)
        q = small.quantize(colors=max(2, k), method=Image.MEDIANCUT)
        pal = q.getpalette() or []
        counts = sorted(q.getcolors() or [], reverse=True)
        total = sum(c for c, _ in counts) or 1
        cols = []
        for cnt, idx in counts:
            r, g, b = pal[idx * 3: idx * 3 + 3]
            cols.append({"hex": f"#{r:02X}{g:02X}{b:02X}", "rgb": (r, g, b),
                         "share": cnt / total, "lum": 0.299 * r + 0.587 * g + 0.114 * b})
        top = cols[0]["share"] if cols else 1.0
        major = [c for c in cols if c["share"] >= 0.10]
        spread = 0
        for i in range(len(major)):
            for j in range(i + 1, len(major)):
                a, b2 = major[i]["rgb"], major[j]["rgb"]
                spread = max(spread, max(abs(a[0] - b2[0]), abs(a[1] - b2[1]), abs(a[2] - b2[2])))

        # 表面完成度：高光占比 + 纹理颗粒度
        L = small.convert("L")
        la = np.asarray(L).astype(np.float32)
        mu, sd = float(la.mean()), float(la.std()) + 1e-6
        spec = float((la > mu + 1.8 * sd).mean())            # 高光像素占比
        gx = np.abs(np.diff(la, axis=1)).mean()
        gy = np.abs(np.diff(la, axis=0)).mean()
        grain = float((gx + gy) / 2)
        if spec > 0.045:
            finish = "glossy — visible specular highlights"
        elif spec > 0.015:
            finish = "satin sheen — soft highlights, not matte"
        else:
            finish = "matte — no specular highlights"
        if grain > 8:
            grain_s = "coarse, pronounced surface grain"
        elif grain > 3.5:
            grain_s = "fine visible weave/grain"
        else:
            grain_s = "very smooth surface"
        finish_full = f"{finish}; {grain_s}"

        if top >= 0.75 or spread < 24:
            return {"kind": "solid", "finish": finish_full,
                    "colors": ", ".join(f'{c["hex"]} ({round(c["share"] * 100)}%)' for c in cols[:3]),
                    "spread": spread, "base": cols[0]["hex"] if cols else "n/a", "motif": None}

        # 图案：最大簇=底色；与其亮度差最大的那簇=母题色（花/点/线条）
        base = cols[0]
        rest = [c for c in cols[1:] if c["share"] >= 0.06]
        motif = max(rest, key=lambda c: abs(c["lum"] - base["lum"])) if rest else None
        return {
            "kind": "pattern", "finish": finish_full,
            "colors": ", ".join(f'{c["hex"]} ({round(c["share"] * 100)}%)' for c in cols[:3]),
            "spread": spread,
            "base": base["hex"],
            "motif": motif["hex"] if motif else None,
            "motif_darker": bool(motif and motif["lum"] < base["lum"]) if motif else None,
        }
    except Exception:
        return {"kind": "pattern", "colors": "n/a", "spread": 0,
                "base": "n/a", "motif": None, "motif_darker": None}


def _crop_region(base: Image.Image, polygons) -> Image.Image | None:
    """把原图里被替换区域裁出来（用于识别鞋上原材质）。空/失败返回 None。"""
    try:
        import render_local as _rl
        mask = _rl._rasterize(polygons, base.width, base.height)
        if not mask.any():
            return None
        ys, xs = np.where(mask)
        x0, y0, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        sub = base.crop((x0, y0, x1, y1))
        return sub
    except Exception:
        return None


def _mesh_command(groups: list[dict]) -> str:
    """
    当目标面料是网布时，生成一段**极度直白、命令式、前置**的指令。

    为什么单独做：前几轮实测证明，把"镂空"写成一大段规范描述混在 prompt 里，
    模型(内网 NARWHAL)会把它当成普通织纹/印花，画成实心格纹布。
    这里改用最直白、最强调的语气，放在 prompt 最前面，正面命令"画穿透的洞"，
    打破模型"鞋面 = 表面覆盖物"的惯性。
    """
    try:
        has_mesh = False
        for g in groups:
            fab = Handler._decode_image(g.get("fabric") or "")
            if fab is None:
                continue
            mt = fabric_material.resolve_material(
                fab, name=g.get("mat_name") or "",
                category=g.get("mat_category") or "",
                user_type=g.get("mat_type") or None)
            if mt["type"] == "mesh":
                has_mesh = True
                break
        if not has_mesh:
            return ""
        return (
            "MOST IMPORTANT INSTRUCTION — READ THIS FIRST AND OBEY IT:\n"
            "The new material is a MESH with real HOLES in it. This is not a print, "
            "not a pattern, not a texture, not woven lines. It is a physical net: "
            "many small dark openings that go ALL THE WAY THROUGH the fabric, and "
            "through each hole you can clearly SEE the darker lining or the empty "
            "space behind. Draw these holes as actual gaps — dark, deep, see-through — "
            "across the ENTIRE blue panel, from toe to heel. If you render a solid "
            "fabric with only a grid pattern printed on it, you have FAILED. The holes "
            "must be visible, must be dark, and must read as see-through openings, not "
            "dots on a surface.\n"
            "NOTE: the regular dark grid in Figure 2 is NOT a tiling artifact to remove. "
            "Those dark openings ARE the mesh holes — keep every one of them, do not "
            "smooth them away or fill them in."
        )
    except Exception:
        return ""


_KB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "material_kb")


def _mesh_references() -> list[Image.Image]:
    """
    读取材质知识库里"网布透空"的真实鞋图参照（material_kb/mesh/*.jpg）。

    这些图作为**额外输入图**喂给模型，让模型"看到"网布透空孔洞长什么样，
    弥补它"只靠文字描述画不出物理镂空"的短板。

    找不到库 / 读取失败时返回空列表，行为退回与改动前一致（安全增量）。
    """
    try:
        kb_path = os.path.join(_KB_DIR, "kb.json")
        if not os.path.isfile(kb_path):
            return []
        kb = json.load(open(kb_path, encoding="utf-8"))
        refs = (kb.get("materials") or {}).get("mesh", {}).get("references", [])
        imgs = []
        for r in refs:
            f = r.get("file") or ""
            if not f:
                continue
            p = os.path.join(_KB_DIR, f.replace("/", os.sep))
            if os.path.isfile(p):
                try:
                    im = Image.open(p).convert("RGB")
                    # 缩放：参照图只用于让模型"看"材质，长边压到 1024 足够，
                    # 避免高清大图撑爆请求体、拖慢生成或超时。
                    if max(im.size) > 1024:
                        r = 1024.0 / max(im.size)
                        im = im.resize((int(im.width * r), int(im.height * r)),
                                       Image.LANCZOS)
                    imgs.append(im)
                except Exception:
                    continue
        return imgs
    except Exception:
        return []


def _mesh_reference_prompt(n_refs: int) -> str:
    """
    生成引用参照图的提示词段。参照图在 images 列表里排在 图1/图2 之后，
    编号为 Figure 3、Figure 4 ...（共 n_refs 张）。
    """
    if n_refs <= 0:
        return ""
    labels = ", ".join(f"Figure {i}" for i in range(3, 3 + n_refs))
    return (
        f"\n\n[MATERIAL VISUAL REFERENCE]\n"
        f"{labels} are real photos of OTHER shoes whose upper is the same target "
        f"material (an open breathable mesh). They are shown ONLY so you can learn what "
        f"the material looks like: the regular see-through perforations, the fine knit "
        f"texture, the soft diffused light. Extract the COMMON visual essence of the "
        f"mesh from these photos, and apply that essence to the shoe in Figure 1.\n"
        f"FORBIDDEN: do NOT copy any reference shoe's silhouette, colourway, brand logo, "
        f"lace pattern, sole, or overall design. The shoe shape, colour and style must "
        f"come 100% from Figure 1. Only the mesh perforation / see-through structure is "
        f"borrowed from these references."
    )


def _overlay_mesh_holes(final_im: Image.Image, base: Image.Image,
                        groups: list[dict], hole_strength: float = 0.85,
                        hole_dark: float = 0.28) -> Image.Image:
    """
    生成后叠孔：模型已把鞋面画成"实心蓝布 + 正确褶皱光影"，但画不出物理透空。
    这里在成品图的鞋面区域内，用**程序生成的规则蜂窝网眼孔**叠加、压暗，模拟
    "透出内衬"，从而得到有透空孔洞的网布。

    为什么用程序生成而非面料图提取：面料图是平铺近景，孔洞本身只有几个像素，
    叠到鞋面后被缩得很小、透空感弱。程序生成蜂窝孔则孔距/孔径/深度完全可控，
    能做出真正明显的透空。

    关键点：
      - final_im 可能是 2K，先缩放到 base 尺寸，让 polys 坐标对齐。
      - 蜂窝孔 = 六边形错位排列的圆孔点阵，孔距/孔径按鞋面短边自适应。
      - 只在 polys mask 内生效，绝不污染鞋面以外的区域。
      - 任一 group 不是网布、或任一步失败 → 该组跳过，返回原图（安全增量）。

    hole_strength: 孔洞压暗的强度（0~1，越大孔越明显）。
    hole_dark    : 孔洞目标亮度系数（相对周围，越小孔越深）。
    """
    try:
        import render_local as _rl
        import numpy as _np
        from PIL import ImageFilter as _IF
        if not groups:
            return final_im
        out_W, out_H = final_im.size
        if (out_W, out_H) != base.size:
            # 2K/4K 整图渲染：保持模型输出的高分辨率，升采样 base 并把 polys
            # 坐标按比例缩放（旧逻辑把 final_im 缩小到 base，会丢掉 2K/4K 清晰度）。
            bx, by = base.size
            sx, sy = out_W / bx, out_H / by
            base = base.resize((out_W, out_H), Image.LANCZOS)
            groups = [dict(g, polys=[[(x * sx, y * sy) for (x, y) in p]
                                     for p in (g.get("polys") or [])])
                      for g in groups]
        out = final_im.convert("RGB").copy()
        W, H = out_W, out_H
        arr = _np.asarray(out).astype(_np.float32)

        for g in groups:
            try:
                fab = Handler._decode_image(g.get("fabric") or "")
                if fab is None:
                    continue
                mt = fabric_material.resolve_material(
                    fab, name=g.get("mat_name") or "",
                    category=g.get("mat_category") or "",
                    user_type=g.get("mat_type") or None)
                if mt["type"] != "mesh":
                    continue
                polys = g.get("polys") or []
                mask = _rl._rasterize(polys, W, H)
                if not mask.any():
                    continue
                x0, y0, x1, y1 = _rl._bbox_of(mask)
                bw, bh = x1 - x0, y1 - y0
                short = min(bw, bh)
                if short < 16:
                    continue

                # 蜂窝孔参数：孔径约鞋面短边的 1/38，孔距约短边 1/16（六边形蜂窝）
                radius = max(2.0, short / 38.0)
                pitch = max(radius * 2.2, short / 16.0)
                dx = pitch
                dy = pitch * 0.8660254          # √3/2，蜂窝行距

                sub = arr[y0:y1, x0:x1]
                mreg = mask[y0:y1, x0:x1]

                # ---- 鞋面明暗图：用成品图局部亮度调制孔深（凹处更暗→孔更深）----
                subL = 0.299 * sub[..., 0] + 0.587 * sub[..., 1] + 0.114 * sub[..., 2]
                subLb = _np.asarray(
                    Image.fromarray(subL.astype(_np.uint8)).filter(
                        _IF.GaussianBlur(max(3.0, short / 30.0)))
                ).astype(_np.float32)
                # 明暗因子：暗处(凹) → 孔更深；亮处(凸) → 孔更浅
                shade = _np.clip(subLb / (subLb.mean() + 1e-6), 0.55, 1.6)

                # ---- mask 距离场：鞋面边缘的孔逐渐淡化，不硬截断 ----
                edge = _np.asarray(
                    Image.fromarray((mreg * 255).astype(_np.uint8)).filter(
                        _IF.GaussianBlur(max(2.0, radius * 1.2)))
                ).astype(_np.float32) / 255.0

                # ---- 生成蜂窝点阵，孔径/孔深随明暗与边缘调制 ----
                hole_map = _np.zeros((bh, bw), dtype=_np.float32)
                row = 0
                yy = 0.0
                while yy < bh + dy:
                    offset = (pitch * 0.5) if (row % 2) else 0.0
                    xx = offset
                    while xx < bw + dx:
                        cx, cy = int(round(xx)), int(round(yy))
                        if 0 <= cx < bw and 0 <= cy < bh:
                            r0 = max(1, int(radius) + 2)
                            ys = _np.arange(max(0, cy - r0), min(bh, cy + r0 + 1))
                            xs = _np.arange(max(0, cx - r0), min(bw, cx + r0 + 1))
                            gy, gx = _np.meshgrid(ys, xs, indexing="ij")
                            dist = _np.sqrt((gx - cx) ** 2 + (gy - cy) ** 2)
                            fall = _np.clip(1.0 - dist / radius, 0.0, 1.0)
                            fall = _np.clip(fall * 1.5, 0.0, 1.0)
                            sl = (ys.min(), ys.max() + 1, xs.min(), xs.max() + 1)
                            # 该孔中心的明暗因子（凹处孔更深）
                            s_local = shade[cy, cx]
                            hole_map[sl[0]:sl[1], sl[2]:sl[3]] = _np.maximum(
                                hole_map[sl[0]:sl[1], sl[2]:sl[3]], fall * s_local)
                        xx += dx
                    yy += dy
                    row += 1

                # 深色内衬：带一点面料主色调，避免死黑
                fab_a = _np.asarray(fab.resize((1, 1), Image.LANCZOS)).astype(_np.float32)[0, 0]
                tint = fab_a * 0.22 + _np.array([8.0, 10.0, 16.0])
                alpha = (hole_map * float(hole_strength))[..., None] * edge[..., None]
                sub_dark = sub * (1.0 - alpha) + tint * alpha
                arr[y0:y1, x0:x1] = _np.where(mreg[..., None], sub_dark, sub)
            except Exception:
                continue
        return Image.fromarray(_np.clip(arr, 0, 255).astype(_np.uint8))
    except Exception:
        return final_im


def _fabric_relief_note(name: str, category: str, dst_type: str) -> str:
    """按面料名/类型补一条「面料 → 表面纹理/光影/凹凸」执行句（结构保持原样）。"""
    txt = f"{name or ''} {category or ''}".lower()
    if any(k in txt for k in ("荔枝", "lychee", "pebble", "pebbled")):
        return ("Lychee / pebbled grain: render each cell as a small raised dome with dark "
                "recessed fissures between cells; domes catch a tight highlight, fissures "
                "hold deeper colour. The panel stays exactly its original shape — read the "
                "suppleness in the grain and the light, not in a thicker silhouette.")
    if any(k in txt for k in ("编织", "braid", "braided", "绳编", "woven cord")):
        return ("Braided construction: every cord overlaps and passes under the next with "
                "real height in the shading — each crown catches the light and drops a small "
                "shadow on the cord below. Render this on the EXISTING panel outline; do not "
                "thicken or roughen the panel edge.")
    if any(k in txt for k in ("叠层", "双层", "layered", "覆层", "复合")):
        return ("Two-layer construction: the upper layer laps over the lower one with a "
                "visible thickness step in the texture and a soft contact shadow along the "
                "lap line. Keep the original seam and edge exactly where they are — the lap "
                "is shown by light and shade, not by moving the structure.")
    if any(k in txt for k in ("网眼", "网布", "透空", "mesh")) or dst_type == "mesh":
        return ("OPEN MESH: this is a see-through knit — every pore must stay OPEN with a dark "
                "interior and a raised yarn rim catching the light. It is NOT a printed fine "
                "stripe or a solid sheet with a woven picture on it. Pores compress toward the "
                "silhouette but never close up; the dark inside belongs to the hole, not to a "
                "shadow painted on a flat panel.")
    if any(k in txt for k in ("织纹", "提花", "jacquard", "woven", "knit", "针织", "梭织")) \
            or dst_type == "knit":
        return ("Woven relief: interlacing yarns stand proud of their valleys and cast tiny "
                "self-shadows; the relief follows the panel curve and compresses where it "
                "turns away. Never render it as a flat printed pattern.")
    if any(k in txt for k in ("毛", "fur", "pile", "sherpa", "绒")) or dst_type == "fur":
        return ("FUR / PILE: build a dense mass of individual fine strands, not a flat fuzzy "
                "photo — strands catch broken glints and the gaps between clumps stay dark. "
                "At the boundary let a few strands cross over onto the neighbouring panel so "
                "the edge is soft and irregular, never a clean stamped outline. Keep the "
                "panel's own outline and the neighbouring parts intact.")
    if dst_type in ("leather", "suede", "patent", "pu"):
        return "Fine grain and creases must catch the light; keep the hide's own subtle unevenness."
    return ""


# 鞋子部件 → AI 施工单里的真实构造说明（面料必须按该部位的工艺贴合）。
# 只描述「本来就该长什么样」，不改变几何 —— 与「保留鞋子构造」的参考原则一致。
_SHOE_PART_NOTES = {
    "mesh": ("This is a MESH / open-knit panel: yarn loops and pores must stay open and "
             "readable; the fabric is stretched taut over the panel, pores compress toward "
             "the silhouette. Never fill the holes into a solid sheet."),
    "leather": ("This is a LEATHER upper panel: the fabric follows the hide's natural creases "
                "and the panel's stitched outline; keep the tight grain and the clean edge fold."),
    "upperalt": ("This is an UPPER panel / side overlay: the fabric runs under the seams and "
                 "lace hardware, following the panel's own curvature and stitch rows."),
    "trim": ("This is a TRIM / binding strip: a narrow strip that wraps an edge — the fabric "
             "runs along the strip's direction and turns with the edge, not across it."),
    "lace": ("This is the LACE / lace area: the fabric is a woven cord; keep the braid and the "
             "way it passes over the eyelets."),
    "lining": ("This is the LINING / collar inside: a soft thin textile that follows the inner "
               "curve of the collar with gentle folds."),
    "midsole": ("This is the MIDSOLE: a moulded foam shell — the fabric must wrap the rounded "
                "sidewall and compress along the flex grooves, with one broad soft highlight; "
                "no weave, no grain, no fabric folds."),
    "outsole": ("This is the OUTSOLE: a rubber tread — keep every lug and groove exactly; the "
                "material reads as dense moulded rubber with a semi-matte sheen, never as cloth."),
}


def _part_of_group(base: Image.Image, g: dict,
                   mats: dict | None) -> str:
    """按选区与结构分割 mask 的重叠判定这个选区属于鞋的哪个部件。"""
    if not mats:
        return ""
    gm, area, _ = _group_mask(base, g)
    if gm is None or area < 64:
        return ""
    best, best_n = "", 0
    for k, m in mats.items():
        if m is None or not hasattr(m, "shape") or m.shape != gm.shape:
            continue
        n = int((gm & m).sum())
        if n > best_n:
            best, best_n = k, n
    # 重叠太小（<选区 8%）说明分割没命中，不硬猜部位
    return best if best_n >= max(64, area * 0.08) else ""


def _material_block(base: Image.Image, groups: list[dict],
                    base_bytes: bytes | None = None) -> str:
    """
    生成「材质物理描述」提示词段（新增，不改变原有生图链路）。

    对每组：
      1) 目标面料：识别材质（走 fabric_material 三源融合），产出材质描述
      2) 鞋上原材质：从原图被替换区域裁剪识别（source）
      3) 生成「原材质 → 目标材质」的换材要点（皮质→网布等）
    识别失败 / 未知时返回空串或仅物理描述，行为安全可回退。
    """
    try:
        parts = []
        # 结构分割：判定每组落在鞋的哪个部件，好让面料按该部位的真实工艺贴合。
        mats = {}
        if base_bytes and structure_expand is not None:
            try:
                mats = structure_expand.fetch_material_masks(base_bytes, base.size) or {}
            except Exception:                                # noqa: BLE001
                mats = {}
        for g in groups:
            fab = Handler._decode_image(g.get("fabric") or "")
            if fab is None:
                continue
            name = g.get("mat_name") or ""
            category = g.get("mat_category") or ""
            user_type = g.get("mat_type") or None
            # 目标面料
            d = fabric_material.describe_material(fab, "target", name=name,
                                                  category=category, user_type=user_type)
            dst_type = d["type"]
            # 鞋上原材质：从原图被替换区域裁剪识别
            src_type = "unknown"
            polys = g.get("polys") or []
            sub = _crop_region(base, polys) if polys else None
            if sub is not None:
                sd = fabric_material.classify_material(sub)
                src_type = sd["type"]

            line = d["text"]
            # 换材要点：只在两个类型都明确时才追加
            note = fabric_material.transfer_notes(src_type, dst_type)
            if note:
                line += " " + note
            relief_note = _fabric_relief_note(name, category, dst_type)
            if relief_note:
                line += " SURFACE RELIEF ON FIXED STRUCTURE: " + relief_note
            # 鞋子款式 / 部位：这块布贴在鞋的哪个构造上，就按那个工艺长。
            part = _part_of_group(base, g, mats)
            if part and part in _SHOE_PART_NOTES:
                line += " SHOE PART (" + part + "): " + _SHOE_PART_NOTES[part]
            # PBR 真实性：有 AO + 高度/法线图的面料，明确要求照图做微表面光影。
            pack = (g.get("pbr_pack") or "").strip()
            if pack:
                line += (" PBR SURFACE: use the swatch's AO / height / normal figures as the "
                         "authoritative micro-surface — raised pixels catch the studio light, "
                         "recessed ones hold contact shadow; keep the measured bump scale, "
                         "never invent a smoother or chunkier texture than the reference.")
            parts.append(line)
        if not parts:
            return ""
        return ("Material physics + surface relief (measured from Figure 2 target and "
                "Figure 1 source region; texture / light / perceived depth follow the fabric, "
                "the shoe's construction stays EXACTLY as drawn):\n"
                + "\n".join(f"- {p}" for p in parts))
    except Exception:
        return ""


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        if "/api/" in (self.path or ""):
            ts = time.strftime("%H:%M:%S")
            sys.stderr.write("  [%s] %s\n" % (ts, fmt % args))
            sys.stderr.flush()

    # ---------- 工具 ----------
    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            # 客户端在回传阶段断开（超时 / 刷新 / 关页面 / 中间设备掐断）。
            # 服务端其实已经把图生成好了，这不是「生图失败」，
            # 不该冒泡到 do_POST 被记成失败日志、也不该污染用户提示。
            pass

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False))

    def _read_body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return b""
        if n > MAX_BODY:
            raise ValueError(f"body 过大: {n}")
        chunks = []
        left = n
        while left > 0:
            b = self.rfile.read(min(left, 1 << 20))
            if not b:
                break
            chunks.append(b)
            left -= len(b)
        return b"".join(chunks)

    # ---------- 路由 ----------
    def do_GET(self):
        path = self.path.split("?")[0]
        # URL 解码：面料库允许中文/空格文件名（新加进来的图常常直接是中文名），
        # 浏览器请求时会做百分号编码，不 unquote 就会 404、缩略图变成破图。
        try:
            from urllib.parse import unquote
            path = unquote(path)
        except Exception:                                        # noqa: BLE001
            pass
        if path == "/":
            path = "/index.html"
        # 面料库索引：先把「后加进来的图」收录并补上四方连续贴图，再返回。
        # 这样不管是脚本导入、直接拷文件，还是手工改 index.json，循环模式都不会退化成单图拼接。
        if path == "/fabrics/index.json":
            return self.fabrics_index()
        if path == "/api/health":
            return self._json({"ok": True, "upstream": UPSTREAM})
        if path == "/api/diag":
            return self.diag()
        if path == "/api/gen/health":
            try:
                cfg = gen_api.load_config(GEN_CFG_PATH)
                info = {
                    "ok": True, "config": cfg["name"], "upstream": cfg["api_base"],
                    "quality": GEN_QUALITY, "provider": cfg["provider"],
                    "source": cfg.get("source"),
                    # 本地 PBR 不依赖内网：前端探活失败时据此决定是否继续
                    "local_pbr_ok": bool(PBR_LOCAL_ON),
                }
                if cfg.get("provider") == "narwhal":
                    st = gen_api.narwhal_status()
                    info.update({
                        "ok": st["ok"], "model": "NARWHAL",
                        "ports": st["ports"], "endpoints": st["endpoints"],
                    })
                    if not st["ok"]:
                        info["error"] = st["error"]
                else:
                    info["model"] = _resolve_model(GEN_MODEL, GEN_QUALITY)
                return self._json(info)
            except Exception as e:
                return self._json({"ok": False, "error": f"{type(e).__name__}: {e}"})
        if path == "/api/gen/config":
            # 暴露生图链路的运行时参数，便于确认新代码已生效、失败时能自查
            return self._json({
                "ok": True,
                "ref_max_side": gen_api.NARWHAL_REF_MAX_SIDE,
                "jpeg_quality": gen_api.NARWHAL_JPEG_QUALITY,
                "budget_s": GEN_BUDGET,
                "aspects": list(gen_api.NARWHAL_ASPECTS),
                "error_log": GEN_ERROR_LOG,
                "provider": gen_api.load_config(GEN_CFG_PATH).get("provider"),
            })
        if path == "/api/gen_policy":
            # 面料分类 → 生成策略：前端「分类配置」面板读取当前配置
            return self._json({"ok": True, "config": fabric_gen_policy.load()})
        if path == "/api/comfy/health":
            try:
                req = urllib.request.Request(COMFY.rstrip("/") + "/system_stats")
                with OPENER.open(req, timeout=2) as r:
                    j = json.loads(r.read())
                return self._json({"ok": True, "comfy": COMFY, "stats": j})
            except Exception as e:
                return self._json({
                    "ok": False, "comfy": COMFY,
                    "error": f"{type(e).__name__}: {e}",
                    "hint": "ComfyUI 未运行。启动后可用 /api/export 导出的两张图直接跑原工作流。",
                })
        fp = os.path.normpath(os.path.join(WEB, path.lstrip("/")))
        if not fp.startswith(WEB) or not os.path.isfile(fp):
            return self._send(404, "not found", "text/plain; charset=utf-8")
        ext = os.path.splitext(fp)[1].lower()
        with open(fp, "rb") as f:
            self._send(200, f.read(), MIME.get(ext, "application/octet-stream"))

    def diag(self):
        """内网接口体检：TCP 可达 + openapi 是否读得到，5 秒内给结论"""
        from urllib.parse import urlparse
        u = urlparse(UPSTREAM)
        host, port = u.hostname, (u.port or 80)
        t0 = time.time()
        out = {"upstream": UPSTREAM, "host": host, "port": port,
               "forced_direct": True, "system_proxy": urllib.request.getproxies() or None}
        try:
            sock = socket.create_connection((host, port), timeout=5)
            sock.close()
            out["tcp"] = True
            base = f"{u.scheme}://{u.netloc}"
            req = urllib.request.Request(base + "/openapi.json", headers={"User-Agent": "fabric-fill/1.0"})
            with OPENER.open(req, timeout=8) as r:
                j = json.loads(r.read())
            info = j.get("info", {})
            out.update({
                "ok": True,
                "service": info.get("title"),
                "version": info.get("version"),
                "paths": list(j.get("paths", {}).keys()),
                "latency_ms": round((time.time() - t0) * 1000),
            })
        except Exception as e:
            out.update({
                "ok": False,
                "tcp": out.get("tcp", False),
                "error": f"{type(e).__name__}: {e}",
                "latency_ms": round((time.time() - t0) * 1000),
            })
        # 顺手把「生图端点」也体检一遍：失败弹窗里的「诊断内网接口」两个都要看
        try:
            gcfg = gen_api.load_config(GEN_CFG_PATH)
            if gcfg.get("provider") == "narwhal":
                out["gen"] = gen_api.narwhal_status(timeout=1.2)
            else:
                out["gen"] = {
                    "ok": True, "provider": gcfg.get("provider"),
                    "upstream": gcfg.get("api_base"), "source": gcfg.get("source"),
                }
        except Exception as e:                             # noqa: BLE001
            out["gen"] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        self._json(out)

    # ---------------- 路由 ----------------
    def do_POST(self):
        path = self.path.split("?")[0]
        try:
            raw = self._read_body()
        except ValueError as e:
            return self._json({"code": 9002, "msg": str(e)}, 413)
        try:
            if path == "/api/seg":
                return self.api_seg(raw)
            if path == "/api/render":
                return self.api_render(raw)
            if path == "/api/color_preview":
                return self.api_color_preview(raw)
            if path == "/api/pattern_preview":
                return self.api_pattern_preview(raw)
            if path == "/api/tile":
                return self.api_tile(raw)
            if path == "/api/fabrics/tile":
                return self.api_fabrics_tile(raw)
            if path == "/api/export":
                return self.api_export(raw)
            if path == "/api/generate":
                return self.api_generate(raw)
            if path == "/api/gen_policy":
                # 保存分类生成策略；校验通过后原子落盘，下次生成立即生效（无需重启）
                try:
                    body = json.loads(raw.decode("utf-8"))
                except Exception as e:                       # noqa: BLE001
                    return self._json({"ok": False, "msg": f"JSON 解析失败: {e}"}, 400)
                cfg = body.get("config") if isinstance(body, dict) else None
                if isinstance(body, dict) and body.get("reset") is True:
                    cfg = fabric_gen_policy.DEFAULT_CONFIG
                errs = fabric_gen_policy.validate(cfg)
                if errs:
                    return self._json({"ok": False, "msg": "；".join(errs), "errors": errs}, 400)
                saved = fabric_gen_policy.save(cfg)
                return self._json({"ok": True, "config": saved})
            return self._send(404, "not found", "text/plain; charset=utf-8")
        except Exception as e:                                   # noqa: BLE001
            # 兜底：未捕获异常以前会让 socketserver 直接断连，浏览器只看到
            # "Failed to fetch"，用户完全无法判断是哪里失败。现在统一回 JSON，
            # 同时把堆栈写到 gen_errors.log，便于事后定位。
            log_gen_error(f"POST {path}", e, {"body_bytes": len(raw)})
            sys.stderr.write(f"  [接口异常] {path}: {type(e).__name__}: {e}\n")
            try:
                return self._json({
                    "ok": False, "code": 9003,
                    "msg": f"服务端处理失败：{type(e).__name__}: {e}",
                }, 500)
            except Exception:                                    # noqa: BLE001
                return None

    # ---------------- 工具 ----------------
    @staticmethod
    def _decode_image(b64: str):
        if not b64:
            return None
        if b64.startswith("data:"):
            b64 = b64.split(",", 1)[-1]
        try:
            return Image.open(io.BytesIO(base64.b64decode(b64))).convert("RGB")
        except Exception:
            return None

    @staticmethod
    def _decode_image_rgba(b64: str):
        """图案专用解码：保留透明通道。返回 (PIL.Image, has_alpha)。

        原 _decode_image 无条件 convert('RGB')，透明 PNG 的白/黑底会被当成真实像素
        送进模型，成为「满选区铺底」的根因之一。面料/色系链路不要调这个。
        """
        if not b64:
            return None, False
        if b64.startswith("data:"):
            b64 = b64.split(",", 1)[-1]
        try:
            im = Image.open(io.BytesIO(base64.b64decode(b64)))
            im.load()
        except Exception:
            return None, False
        if im.mode in ("RGBA", "LA", "P"):
            im = im.convert("RGBA")
            a = np.asarray(im.getchannel("A"))
            has_alpha = bool(np.any(a < 250))
            return im, has_alpha
        return im.convert("RGB"), False

    @staticmethod
    def _b64png(im: Image.Image) -> str:
        """
        生成结果回传编码：用 JPEG q92，不用 PNG。

        历史坑：权重直传一次要回 image + image_raw 两张 2048² 图，PNG 编码后
        每张 base64 ≈5.3MB，JSON 响应体 ≈10.6MB。浏览器等了 1~8 分钟后，
        这么大的响应在回传阶段极易被中间设备/客户端掐断（WinError 10053），
        服务端其实已经生成成功，前端却显示「生成失败」。改成 JPEG q92 后
        单张 ≈1.1MB、响应体 ≈2.2MB（4.8× 缩小），断连概率大幅下降。
        图片只用于预览/对比滑块，不需要无损。
        """
        buf = io.BytesIO()
        rgb = im.convert("RGB") if im.mode != "RGB" else im
        rgb.save(buf, format="JPEG", quality=92, subsampling=0)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    def _base_image(self, req: dict):
        """优先用 image_id 命中缓存；没有就要求前端直接带 base。"""
        iid = req.get("image_id")
        if iid and iid in IMG_CACHE:
            IMG_CACHE.move_to_end(iid)
            return IMG_CACHE[iid], iid
        raw = req.get("base") or ""
        im = self._decode_image(raw)
        if im is None:
            return None, None
        # 哈希必须和 /api/seg 一致（板块前缀 + f"{im.size}" + 纯 base64 全文），
        # 否则同一张图在 seg / render / generate 会算出两个 id，缓存永远命不中；
        # 板块前缀保证面料填充与色系替换的底图缓存互不覆盖。
        b64 = raw.split(",", 1)[-1] if isinstance(raw, str) and raw.startswith("data:") else raw
        iid = hashlib.sha1(
            f"{module_tag(req)}|{im.size}".encode() + b64.encode()
        ).hexdigest()[:16]
        return im, iid

    @staticmethod
    def _image_bytes(im: Image.Image) -> bytes:
        """PIL 图 → JPEG 字节（送上游结构分割接口用；结构 mask 不苛求画质）。"""
        buf = io.BytesIO()
        im.convert("RGB").save(buf, format="JPEG", quality=90)
        return buf.getvalue()

    def _cache_put(self, key: str, im: Image.Image):
        IMG_CACHE[key] = im
        IMG_CACHE.move_to_end(key)
        while len(IMG_CACHE) > IMG_CACHE_MAX:
            IMG_CACHE.popitem(last=False)

    @staticmethod
    def _mask_url_to_array(url: str, size=None):
        """选区位图 dataURL（白=选区）→ bool 数组，尺寸对齐底图。

        位图是像素级真相：多边形只描外环，孔洞/凹口会被 _rasterize 取并集填平。
        后端所有选区判定都优先读这个 mask（_total_region_mask / occluder_mask /
        _pbr_local_final / render_replace）。
        """
        if not url:
            return None
        try:
            im = Handler._decode_image(url)
            if im is None:
                return None
            im = im.convert("L")
            if size and im.size != tuple(size):
                im = im.resize(tuple(size), Image.BILINEAR)
            a = np.asarray(im) > 127
            return a if a.any() else None
        except Exception as e:
            sys.stderr.write(f"  [mask解码] 失败: {type(e).__name__}: {e}\n")
            return None

    @staticmethod
    def _mask_url_to_polys(url: str):
        """mask dataURL（白=选区）→ 轮廓多边形。前端轮廓提取失败时的像素级兜底。

        用 structure_expand 的连通域逐行边界法：对镂空/多段 mask 也比
        Moore 追踪稳，且不会像 bbox 那样退化成矩形。
        """
        try:
            im = Handler._decode_image(url)
            if im is None:
                return []
            a = np.asarray(im.convert("L")) > 127
            if not a.any():
                return []
            import structure_expand as _se
            return _se._mask_to_polys(a, scale=1.0, min_area=8)
        except Exception as e:
            sys.stderr.write(f"  [mask兜底] 解码失败: {type(e).__name__}: {e}\n")
            return []

    @staticmethod
    def _groups(req: dict, size=None):
        """把请求归一成 [{fabric_b64, polys, mask, scale, ox, oy, name}]，兼容旧的单组写法。"""
        gs = req.get("groups")
        if not gs:
            gs = [{
                "fabric": req.get("fabric"),
                "masks": req.get("masks"),
                "scale": req.get("scale"), "ox": req.get("ox"), "oy": req.get("oy"),
                "name": req.get("name") or "material",
            }]
        out = []
        for g in gs:
            polys = []
            mask_arr = None
            for m in (g.get("masks") or []):
                murl = None
                if isinstance(m, dict):
                    murl = m.get("mask") or m.get("mask_image")
                    # 前端现在「轮廓 + 位图」一起发：位图必须单独收下来，
                    # 以前白名单把它丢掉，PBR / occluder 里的 mask 分支全是死代码。
                    if murl:
                        # 2026-12-09「选区必须强制生成」：同一面料填进多个选区时，
                        # 前端 buildGroups 会把它们合并成一条 group（groupKey 相同），
                        # masks 里就有多个 mask。旧代码只取第一个（mask_arr is None 才收），
                        # 后续选区的 mask 被静默丢弃 → 那些选区在成品里永远是原图。
                        # 现在改为逐条取并集，一个都不丢。
                        _ma = Handler._mask_url_to_array(murl, size)
                        if _ma is not None:
                            mask_arr = _ma if mask_arr is None else (mask_arr | _ma)
                pts = m.get("points") or m
                if isinstance(pts, list) and len(pts) >= 3:
                    polys.append(pts)
                elif murl:
                    # 像素级 mask 兜底：绝不再静默退回 bbox 矩形
                    polys.extend(Handler._mask_url_to_polys(murl))
            if polys or mask_arr is not None:
                out.append({"fabric": g.get("fabric"), "polys": polys, "mask": mask_arr,
                            "scale": g.get("scale"), "ox": g.get("ox"), "oy": g.get("oy"),
                            "rot": g.get("rot"), "opacity": g.get("opacity"),
                            # 明暗按组走：每块选区一个亮度系数（1=原色）
                            "bright": g.get("bright"),
                            "mode": g.get("mode") or "repeat",
                            # 图案替换：透明标记 / 图案原始尺寸 / 旧印花擦除意图
                            # （白名单式收集，新增字段必须在这里登记，否则静默丢弃）
                            "has_alpha": bool(g.get("has_alpha")),
                            "pattern_wh": g.get("pattern_wh") or None,
                            "erase_old_print": bool(g.get("erase_old_print")),
                            "part_names": g.get("part_names") or [],
                            # 2026-12-09 修复（选区串位）：part_name 必须透传。
                            # 旧代码只带 name（"后跟#2"），intent_v3 却只读
                            # part_name → prompt 里没有任何部件语义锚点，
                            # 模型把后跟的毛长到鞋舌上。这里补齐字段。
                            "part_name": g.get("part_name") or "",
                            "texture_mode": g.get("texture_mode"),
                            "name": g.get("name") or "material",
                            "mat_name": g.get("mat_name") or "",
                            "mat_category": g.get("mat_category") or "",
                            # 材质库预埋提示词：库条目自带专用指令，权重直传的图案链路
                            # 会用它的全文替代默认文案（单组生效）
                            "mat_prompt": str(g.get("mat_prompt") or ""),
                            # 纯文字材质：库条目的文字规格已经完整、不依赖参考小样时置 true。
                            # 材质页据此只送「原图 + 选区 mask + 这段文字」，小样与铺图
                            # 锚点都不送（送小样会被照着临摹，把参照件外形一起搬过来）。
                            "mat_text_only": bool(g.get("mat_text_only")),
                            # 透明底快速近似：有提示词的透明底走本地半透明渲染，不跑 AI
                            "translucent": bool(g.get("translucent")),
                            # 前端选的 PBR 材质包 id：归一化时必须带过去，
                            # 否则会被「按分类取第一个包」顶替，点 A 出 B
                            "pbr_pack": g.get("pbr_pack") or "",
                            # 色系替换：颜色语义（纯色/渐变类型、角度、潘通色标）随组透传，
                            # 权重直传的颜色专用施工单据此写进提示词
                            "color_spec": g.get("color_spec") or None,
                            # 色系渲染预设：显式指定五大材质类 / 逐组关掉成片校准
                            "mat_class": g.get("mat_class") or "",
                            "color_physics": g.get("color_physics"),
                            # 用户手改过这块选区（橡皮/钢笔/反选）：形状以用户为准，
                            # 实心化不许把用户抠掉的那块当孔洞补回来
                            "user_edited": bool(g.get("user_edited"))})
        # 分区自检：同一组里既有色卡语义（color_spec）又有面料 PBR 包，说明调用方
        # 把两个板块的组数据混在一起了。只记日志、不静默改数据，问题才藏不住。
        mixed = [g["name"] for g in out if g.get("color_spec") and g.get("pbr_pack")]
        if mixed:
            sys.stderr.write(
                f"  [分区自检] 组里同时带 color_spec 与 pbr_pack（色系/面料串台）：{mixed}\n")
        return out


    @staticmethod
    def _render_opts(fab: Image.Image, name: str = "", category: str = "") -> dict:
        """
        按面料类型决定渲染参数：
          - 图案/logo 类：**不扭曲、不镜像**。母题一旦被 asin 扭曲或翻转，
            会变成反字、揉成一团（GG → GGG），这是"图案会变形"的直接原因。
          - 纯色类：允许结构扭曲 + 镜像拼接（没有母题可破坏，镜像还能消掉平铺接缝）。
          - 网布/镂空类：开启 keep_holes + hole_boost，让图2 直接呈现孔洞镂空
            （否则网布孔洞被明暗归一化抹平，模型画成实心蓝布）。
        """
        try:
            pr = _fabric_profile(fab)
            is_pat = pr.get("kind") == "pattern"
        except Exception:
            is_pat = True
        # 网布判定：优先名字/分类语义，其次识别器（三源融合里的 name + vision）
        opts = {}
        pr = {}
        try:
            mt = fabric_material.resolve_material(fab, name=name, category=category)
            pr = fabric_material.preset_for(mt["type"])
            # 2026-12-07 分类策略：preset_override 按细分类覆盖本地渲染参数
            # （warp/mirror/spec/gloss/relief/ao/strand/edge_ao 等）。
            if fabric_gen_policy.load().get("enabled"):
                _pol_pr = fabric_gen_policy.resolve(mt["type"])
                _ovr = _pol_pr.get("preset_override") or {}
                if isinstance(_ovr, dict) and _ovr:
                    pr = dict(pr)
                    pr.update(_ovr)
            if mt["type"] == "mesh":
                opts.update(keep_holes=True, hole_boost=0.6, hole_see_through=0.9,
                            mirror=False, tile_feather=0.0)
        except Exception:
            pass
        if is_pat:
            opts.update(warp_x=0.0, warp_y=0.0, warp_gain=0.0, mirror=False, tile_feather=0.0)
            return opts
        # 扭曲/镜像按材质大类走：皮/橡胶要"硬"，几乎不许扭曲；毛绒镜像会把毛向
        # 翻出明显对称接缝，所以不镜像；织物才吃结构扭曲。
        wx, wy, wg = pr.get("warp", (0.32, 0.14, 0.20))
        opts.update(warp_x=wx, warp_y=wy, warp_gain=wg,
                    mirror=bool(pr.get("mirror", True)), tile_feather=0.0)
        if opts.get("keep_holes"):      # 网布：孔洞参数不能被上面的默认值冲掉
            opts.update(mirror=False)
        return opts

    # ---------------- 面料库：索引 + 无缝贴图 ----------------
    def fabrics_index(self):
        """
        返回 web/fabrics/index.json。返回前做一次「收录 + 补无缝」：

        面料库会一直往后加图（脚本导入 / 直接拷文件 / 手工改 json），
        只要有一条缺 tile，循环模式拿到的就是单张原图，平铺出来接缝一眼就看见。
        这里给它 6 秒预算，做不完的转后台线程继续，不拖慢首屏。
        """
        fp = os.path.join(WEB, "fabrics", "index.json")
        try:
            import fabric_seamless as fs
            r = fs.ensure_fabric_index(budget=6.0)
            if r["added"] or r["tiled"]:
                sys.stderr.write(
                    f"  [fabrics] 新收录 {len(r['added'])} 张，补无缝 {len(r['tiled'])} 张"
                    + (f"，{len(r['pending'])} 张转后台" if r["pending"] else "") + "\n")
                sys.stderr.flush()
        except Exception as e:                                   # noqa: BLE001
            sys.stderr.write(f"  [fabrics] 自动补无缝失败: {type(e).__name__}: {e}\n")
        if not os.path.isfile(fp):
            return self._json([])
        with open(fp, encoding="utf-8") as f:
            return self._send(200, f.read())

    def api_fabrics_tile(self, raw: bytes):
        """
        给面料库里的**文件**补四方连续版（传文件名，不传图，比 /api/tile 省流量）。
        body: {"files": ["a.jpg", ...]}；不传 files 则把缺的全补上。
        """
        try:
            req = json.loads(raw.decode("utf-8") or "{}")
        except Exception:
            return self._json({"ok": False, "msg": "请求体不是合法 JSON"}, 400)
        files = req.get("files")
        if isinstance(files, str):
            files = [files]
        t0 = time.time()
        try:
            import fabric_seamless as fs
            tiled = fs.sync_files(files) if files else fs.ensure_fabric_tiles(None)
        except Exception as e:                                   # noqa: BLE001
            sys.stderr.write(f"  [fabrics/tile] 失败: {type(e).__name__}: {e}\n")
            return self._json({"ok": False, "msg": f"{type(e).__name__}: {e}"}, 500)
        return self._json({"ok": True, "tiles": tiled, "count": len(tiled),
                           "ms": int((time.time() - t0) * 1000)})

    # ---------------- 四方连续 ----------------
    def api_tile(self, raw: bytes):
        """
        把一张面料图变成「四方连续」版，返回 dataURL。

        循环模式的画布预览必须用无缝图，否则一张张单图硬拼、接缝处能看到断线；
        面料库里的现成文件直接用 web/fabrics/_seam/ 的版本（用户自己提供），
        用户自己拖进来的图走这里做兜底处理。
        """
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._json({"ok": False, "msg": "请求体不是合法 JSON"}, 400)
        im = self._decode_image(req.get("image") or "")
        if im is None:
            return self._json({"ok": False, "msg": "缺图片 image(dataURL 或 base64)"}, 400)
        t0 = time.time()
        try:
            import seamless
            out = seamless.seamless_image(im)
        except Exception as e:
            sys.stderr.write(f"  [tile] 失败: {type(e).__name__}: {e}\n")
            return self._json({"ok": False, "msg": f"处理失败: {type(e).__name__}: {e}"}, 500)
        d = self._b64png(out)
        return self._json({"ok": True, "tile": d, "size": list(out.size),
                           "ms": int((time.time() - t0) * 1000)})

    # ---------------- 分割 ----------------
    def api_seg(self, raw: bytes):
        # 前端可能直接给 base64，也可能给 {"base64_string": ...}；统一成接口要的形状
        try:
            payload = json.loads(raw.decode("utf-8"))
            if isinstance(payload, str):
                payload = {"base64_string": payload}
            if "base64_string" not in payload:
                payload = {"base64_string": payload.get("image") or payload.get("b64") or ""}
        except Exception:
            payload = {"base64_string": raw.decode("utf-8", "replace")}

        # 板块标记只给本地缓存用，不往上游发
        _mod = module_tag(payload)
        # 上游只认纯 base64，不接受 data: 前缀；前端 canvas.toDataURL() 必带前缀，转发前先剥掉
        upstream_payload = dict(payload)
        upstream_payload.pop("module", None)
        _b64 = upstream_payload.get("base64_string") or ""
        if isinstance(_b64, str) and _b64.startswith("data:"):
            upstream_payload["base64_string"] = _b64.split(",", 1)[-1]

        # 尺寸必须保持不变（上游回显的 mask 坐标是像素坐标，一缩放前端就对不上）。
        # 但当走公网隧道时，大 POST body 会被网关拒（HTTP 554）。这里只降 JPEG 质量
        # 把体积压到阈值内——尺寸不变、坐标仍然 1:1，只是牺牲一点点画质。
        if _is_tunnel_upstream():
            _b64 = upstream_payload.get("base64_string") or ""
            try:
                _im = Image.open(io.BytesIO(base64.b64decode(_b64))).convert("RGB")
                _buf = io.BytesIO()
                _q = 85
                while True:
                    _buf.seek(0); _buf.truncate()
                    _im.save(_buf, format="JPEG", quality=_q, optimize=True)
                    if _buf.tell() <= TUNNEL_BODY_LIMIT or _q <= 35:
                        break
                    _q -= 10
                upstream_payload["base64_string"] = base64.b64encode(_buf.getvalue()).decode()
            except Exception:
                pass  # 压缩失败就用原图，交给上游/重试逻辑处理

        data = json.dumps(upstream_payload).encode("utf-8")
        # 上游偶发 403 / 连接被掐断，重试两次往往就好了
        for attempt in range(3):
            req = urllib.request.Request(
                UPSTREAM, data=data, headers={"Content-Type": "application/json"}, method="POST"
            )
            try:
                with OPENER.open(req, timeout=400) as r:
                    out = r.read()
                # 上游有时会返回 HTML 错误页：不能 200 原样透传，
                # 否则前端 res.json() 抛 Unexpected token，用户看不到真实错误。
                try:
                    j = json.loads(out)
                except Exception:
                    self._json({
                        "code": 9005,
                        "msg": "上游返回的不是 JSON",
                        "upstream_body": out[:500].decode("utf-8", "replace"),
                    }, 502)
                    return
                # 缓存底图，顺便把 image_id 塞进返回里，后续 /api/render 不用重传
                try:
                    im = self._decode_image(payload.get("base64_string") or "")
                    if im is not None and j.get("code") == 0:
                        iid = hashlib.sha1(
                            f"{_mod}|{im.size}".encode() + (payload.get("base64_string") or "").encode()
                        ).hexdigest()[:16]
                        self._cache_put(iid, im)
                        j["image_id"] = iid
                        out = json.dumps(j, ensure_ascii=False).encode("utf-8")
                except Exception:
                    pass
                self._send(200, out)
                return
            except urllib.error.HTTPError as e:
                body = b""
                try:
                    body = e.read()[:800]
                except Exception:
                    pass
                sys.stderr.write(f"  upstream HTTP {e.code} body={body[:300]!r} (try {attempt + 1})\n")
                if e.code in (403, 429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                self._json({
                    "code": 9003,
                    "msg": f"上游 HTTP {e.code}",
                    "upstream_status": e.code,
                    "upstream_body": body.decode("utf-8", "replace"),
                }, 502)
                return
            except Exception as e:
                reason = getattr(e, "reason", None) or e
                sys.stderr.write(f"  upstream 断连 {type(e).__name__}: {reason} (try {attempt + 1})\n")
                if attempt < 2:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                self._json({
                    "code": 9004,
                    "msg": f"上游不可达：{type(reason).__name__}: {reason}",
                }, 502)
                return

    # ---------------- 三出口共用的合成管线 ----------------
    def _prepare_groups(self, base: Image.Image, groups: list, req: dict):
        """结构精炼 + 遮挡 mask：预览 / 导出 / 成片共用同一套输入。

        以前只有 /api/generate 做结构精炼，预览和导出是「另一个 renderer」，
        mesh/knit 单子里三者不是一张图。
        """
        expand_meta = {"enabled": False, "gaps": 0, "clipped": 0}
        occl = None
        base_bytes = None
        # v2026.11.25e：本地 PBR 单跳过结构精炼。
        # PBR 自带 partmodel.split_panels 按鞋子真实结构拆选区，已经足够精确；
        # 若再叠一层 refine_groups（"补全漏选/裁剪杂结构"），会把用户选区推过
        # 网布/皮革边界，导致"选区外残留面料 + 锯齿毛刺"（麂皮换料实测复现）。
        # 遮挡 mask 仍要算：它防止面料压到鞋带/扣件。
        pbr_hit = _pbr_will_hit(groups, req)
        if pbr_hit:
            sys.stderr.write("  [结构判定] 命中本地 PBR → 跳过结构精炼（PBR 自带结构拆分），保留遮挡 mask\n")
        do_refine = (not pbr_hit and not req.get("direct")
                     and req.get("auto_expand", True) and structure_expand)
        if not req.get("direct") and req.get("auto_expand", True) and structure_expand:
            W0, H0 = base.size
            base_bytes = self._image_bytes(base)
        if do_refine:
            W0, H0 = base.size
            try:
                groups, smeta = structure_expand.refine_groups(base_bytes, groups, (W0, H0))
                expand_meta = {
                    "enabled": bool(smeta.get("enabled")),
                    "material": bool(smeta.get("material")),
                    "gaps": len(smeta.get("gaps", [])),
                    "gap_px": sum(g["px"] for g in smeta.get("gaps", [])),
                    "clipped": len(smeta.get("clipped", [])),
                    "clipped_px": sum(c["removed_px"] for c in smeta.get("clipped", [])),
                    "kinds": smeta.get("kinds") or sorted({g["kind"] for g in smeta.get("gaps", [])}),
                    "excluded": smeta.get("excluded", []),
                    "excluded_px": sum(e["px"] for e in (smeta.get("excluded") or [])),
                    "trim_added": int(smeta.get("trim_added") or 0),
                }
                _ex = {}
                for e in (smeta.get("excluded") or []):
                    _ex[e["kind"]] = _ex.get(e["kind"], 0) + e["px"]
                sys.stderr.write(
                    f"  [结构判定] 目标结构={expand_meta['kinds'] or ['-']}"
                    f"{'（多类别）' if expand_meta['material'] else '（两分类降级）'}，"
                    f"扣除遮挡={_ex or '无'}，并入包边={expand_meta['trim_added']}px，"
                    f"补全={expand_meta['gap_px']}px，裁剪={expand_meta['clipped_px']}px\n")
            except Exception as e:
                sys.stderr.write(f"  [结构精炼] 失败（按原选区继续）: {type(e).__name__}: {e}\n")
                import traceback; traceback.print_exc()
        # 遮挡 mask 独立于是否精炼：PBR 单跳过精炼，但仍需挖掉鞋带/扣件，
        # 否则面料会压到这些结构上。base_bytes 上面已算好。
        if base_bytes is not None:
            W0, H0 = base.size
            try:
                occl = structure_expand.occluder_mask(base_bytes, groups, (W0, H0))
                if occl is not None:
                    expand_meta["occluder_px"] = int(occl.sum())
                    sys.stderr.write(f"  [遮挡结构] {int(occl.sum())}px 已从可覆盖区挖除\n")
            except Exception as e:
                sys.stderr.write(f"  [遮挡结构] 计算失败（跳过）: {type(e).__name__}: {e}\n")
                occl = None
        return groups, occl, expand_meta, base_bytes

    def _try_pbr(self, base: Image.Image, groups: list, occl, req: dict,
                 base_bytes: bytes | None = None):
        """本地 PBR 命中就直接出成品；不命中（材质不在白名单 / 异常）回退平铺链路。"""
        if not (PBR_LOCAL_ON and req.get("pbr_local") is not False and not req.get("direct")):
            return None, None
        try:
            fabrics = [self._decode_image(g.get("fabric") or "") for g in groups]
            return _pbr_local_final(base, groups, occl, fabrics, req, base_bytes=base_bytes)
        except Exception as e:
            sys.stderr.write(f"  [本地PBR] 失败（回退 AI 链路）: {type(e).__name__}: {e}\n")
            import traceback
            traceback.print_exc()
            return None, None

    def _plain_composite(self, base: Image.Image, groups: list, req: dict, occl):
        """平铺合成（含 mesh 新管线），与成片原链路逐行一致。缺面料时抛 ValueError。"""
        composite = base.convert("RGB")
        strength = float(req.get("strength", 1.0))
        mesh_infos, infos = [], []
        for g in groups:
            fab = self._decode_image(g.get("fabric") or "")
            if fab is None:
                raise ValueError(f"组 {g['name']} 缺少面料图")
            opts = self._render_opts(fab, g.get("mat_name") or "", g.get("mat_category") or "")
            fab = _apply_bright(fab, g.get("bright"))
            asset = _get_mesh_asset(fab, g.get("mat_name") or "", g.get("mat_category") or "")
            new_ctx = None
            if asset is not None:
                res = _render_mesh_struct(
                    composite, asset, g["polys"],
                    scale=g["scale"], ox=g["ox"], oy=g["oy"],
                    rot=float(g.get("rot") or 0),
                )
                if res is not None:
                    struct_img, info, solid_img = res
                    if solid_img is not None:
                        composite = solid_img
                        mesh_infos.append({"struct_img": struct_img, "info": info,
                                           "polys": g["polys"], "name": g["name"]})
                        new_ctx = ("new", asset)
            if new_ctx is None:
                composite, info = render_local.render_replace(
                    composite, fab, g["polys"],
                    scale=g["scale"], ox=g["ox"], oy=g["oy"],
                    rot=float(g.get("rot") or 0), opacity=float(g.get("opacity") or 1),
                    mode=g.get("mode") or "repeat",
                    texture_mode=g.get("texture_mode") or "median",
                    strength=strength, shade_from=base,
                    mask=g.get("mask"), **opts,
                )
                infos.append(info)
        composite = _freeze_outside_region(composite, base, groups)
        composite = _restore_occluders(composite, base, occl)
        return composite, mesh_infos, infos

    def _composite(self, base: Image.Image, groups: list, req: dict) -> dict:
        """统一入口：先结构精炼 → 试本地 PBR → 回退平铺。三个出口都走这里。"""
        groups, occl, expand_meta, base_bytes = self._prepare_groups(base, groups, req)
        pbr_im, pbr_meta = self._try_pbr(base, groups, occl, req, base_bytes)
        if pbr_im is not None:
            return {"image": pbr_im, "pipeline": "pbr_local", "pbr": pbr_meta,
                    "mesh_infos": [], "infos": [], "expand": expand_meta, "occl": occl}
        img, mesh_infos, infos = self._plain_composite(base, groups, req, occl)
        return {"image": img, "pipeline": "plain", "pbr": None,
                "mesh_infos": mesh_infos, "infos": infos, "expand": expand_meta,
                "occl": occl}

    def _texture_fidelity_pass(self, out: Image.Image, base: Image.Image,
                               groups: list, req: dict) -> tuple[Image.Image, dict]:
        """
        织纹保真（面料填充专用）：把真实面料的高频织纹回注进 AI 成片。

        为什么需要：模型只学到「蓝色网布 / 米白针织」这类概念，颜色对、拓扑错 ——
        实测圆形华夫格孔洞被画成菱形网格。老版「整图 92% 高频覆盖」会跨组串味，
        这里改成逐组独立、逐组 mask 隔离：

          1) 每组单独渲染一张参考图（本地 PBR / 平铺，严格按 scale/rot/opacity/明暗）
          2) LAB 明度频带分离：低频取 AI（保住光影、褶皱、鞋面结构），
             高频取参考图（保住织纹、孔洞、绒毛）；色度 A/B 完全保留 AI
          3) 只在本组 mask 内合成，边界羽化，绝不碰相邻组
          4) 任一组参考图失败 -> 该组跳过；全部失败 -> 原样返回 AI 图

        开关：req["texture_fidelity"]=False 可关；强度 req["texture_fidelity_mix"] (0,1]。
        """
        meta = {"enabled": False, "groups": [], "mix": 0.0, "error": None}
        if req.get("color_mode") or req.get("texture_fidelity") is False:
            return out, meta
        try:
            mix = float(req.get("texture_fidelity_mix", 0.35))
        except (TypeError, ValueError):
            mix = 0.35
        if not (0.0 < mix <= 1.0):
            return out, meta
        try:
            sigma_cap = float(req.get("texture_fidelity_sigma", 48.0))
        except (TypeError, ValueError):
            sigma_cap = 48.0
        sigma_cap = max(2.0, min(96.0, sigma_cap))

        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        try:
            result = np.asarray(out.convert("RGB")).astype(np.float32)
        except Exception as e:                                   # noqa: BLE001
            meta["error"] = f"{type(e).__name__}: {e}"
            return out, meta

        changed = []
        for gi, g in enumerate(groups):
            gm, area, _bbox = _group_mask(base, g)
            if gm is None or area < 8:
                continue

            # 只对「有周期织纹」的材质回注。皮革/麂皮/漆皮表面是无周期的粒面，
            # 高频里全是随机噪点，回注只会把噪点盖到 AI 光影上，越修越脏。
            mat = (g.get("mat_name") or "").strip()
            mcat = g.get("mat_category") or ""
            mtype = fabric_material.type_from_name(mat, mcat) if mat else ""
            # 黑名单：这些材质表面是无周期粒面/绒面，高频是随机噪点，回注反而变脏。
            # 未识别（mtype=""）的按「有织纹」处理——人字纹/亚麻等很多中文名识别不出类型。
            # W2：荔枝纹/压纹皮革有清晰的颗粒周期，从黑名单里放出来，用 sig=4.5/mix=0.30
            # 回注微凹凸（光面漆皮 patent / 光滑平纹皮仍跳过）。
            _pebble = bool(mtype in ("leather", "pu") and any(
                k in f"{mat} {mcat}".lower() for k in
                ("荔枝", "lychee", "pebble", "压纹", "embossed")))
            if _w1(req, "fabric_texture_relief") and _pebble:
                gi_pebble = True
            else:
                gi_pebble = False
            _skip = ("suede", "fur", "patent") if _w1(req, "fabric_texture_relief") \
                else ("leather", "suede", "fur", "patent")
            if mtype in _skip and not gi_pebble:
                sys.stderr.write(
                    f"  [织纹保真] 第 {gi + 1} 组材质={mtype}（无周期织纹），跳过\n")
                continue

            # ---- 1) 该组专属参考图：只用原始 swatch 平铺，杜绝串味 ----
            # 不走本地 PBR：PBR 会把小样放大到 tile=1024，织纹周期被拉大，
            # 回注后孔洞比原图大一圈；这里直接按前端 scale/rot 平铺原图，
            # 织纹尺度和用户看到的小样严格一致。
            try:
                fab_ref = self._decode_image(g.get("fabric") or "")
                if fab_ref is None:
                    continue
                fab_ref = _apply_bright(fab_ref, g.get("bright"))

                # ---- 自动对花：把铺贴尺度校准到鞋面上实际的织物周期 ----
                # 1:1 平铺小样最典型的假感就是「网格比鞋面粗一倍」。这里量出
                # 鞋面该区域的真实周期，按比例校准铺贴尺度；用户的手动缩放
                # 仍然作为相对倍率叠加在上，不剥夺他的调节权。
                per_sw = None
                try:
                    per_sw = _motif_period(
                        np.asarray(fab_ref.convert("L"), dtype=np.float32))
                except Exception:                            # noqa: BLE001
                    per_sw = None
                if per_sw is None:
                    pack = g.get("pbr_pack") or ""
                    cands = []
                    if pack:
                        cands.append(os.path.join(WEB, "fabrics", pack + ".jpg"))
                        cands.append(os.path.join(WEB, "fabrics", pack + ".png"))
                        cands.append(os.path.join(ROOT, "material_kb", "pbr",
                                                  pack, "albedo.png"))
                        cands.append(os.path.join(ROOT, "material_kb", "pbr",
                                                  pack, "albedo.jpg"))
                    for c in cands:
                        if not os.path.exists(c):
                            continue
                        try:
                            src = Image.open(c)
                            per_sw = _motif_period(
                                np.asarray(src.convert("L"), dtype=np.float32))
                            if per_sw:
                                break
                        except Exception:                    # noqa: BLE001
                            continue
                sc_user = _numv(g, "scale", 1.0)
                sc = sc_user
                auto_fit = 1.0
                if per_sw and req.get("texture_auto_fit", True) is not False:
                    per_shoe = _period_on_shoe(result, gm)
                    if per_shoe:
                        ratio = float(per_shoe) / float(per_sw)
                        # 只在明显不匹配时校准，避免把 AI 自身的轻微偏差也放大
                        if 0.2 <= ratio <= 4.0 and (ratio > 1.35 or ratio < 0.74):
                            auto_fit = max(0.5, min(2.0, ratio))
                            sc = max(0.05, min(8.0, sc_user * auto_fit))
                            sys.stderr.write(
                                f"  [织纹保真] 第 {gi + 1} 组自动对花：小样周期 "
                                f"{per_sw:.0f}px / 鞋面实测 {per_shoe:.0f}px → "
                                f"铺贴 ×{auto_fit:.2f}\n")

                # albedo 与 AO 必须走完全相同的变换，结构才和织纹对齐。
                tile_args = dict(
                    scale=sc,
                    ox=_numv(g, "ox", 0.0), oy=_numv(g, "oy", 0.0),
                    rot=_numv(g, "rot", 0.0),
                    opacity=_numv(g, "opacity", 1.0),
                    mode=g.get("mode") or "repeat",
                    texture_mode=g.get("texture_mode") or "median",
                    # strength=0：纯平铺，不采底图的明暗起伏。我们要的只有面料
                    # 自身的织纹拓扑；带进鞋面光影会和 AI 的光影叠成条纹。
                    strength=0.0,
                    mask=g.get("mask"),
                )
                ref, _info = render_local.render_replace(
                    base.convert("RGB"), fab_ref, g.get("polys") or [], **tile_args)
                if ref.size != (W, H):
                    ref = ref.resize((W, H), Image.LANCZOS)
                ref_arr = np.asarray(ref.convert("RGB")).astype(np.float32)
            except Exception as e:                               # noqa: BLE001
                sys.stderr.write(
                    f"  [织纹保真] 第 {gi + 1} 组参考图失败，跳过该组: "
                    f"{type(e).__name__}: {e}\n")
                continue

            # ---- 1b) 编织面料：同源 AO 提取经纬上下层（压叠）结构 ----
            # 人字纹/帆布/针织的「谁压着谁」在 AO 上是明暗，不在 albedo 的色相里。
            # 只用 albedo 回注会把交织画成平面花纹，立体穿插关系依然丢失。
            ao_struct = None
            if _weave_material(g.get("pbr_pack") or "", mat, mcat):
                try:
                    ao_img = _pack_ao_image(g.get("pbr_pack"), size=None)
                    if ao_img is not None:
                        # AO 与小样同源同尺寸；保险起见按小样尺寸对齐后再平铺。
                        if ao_img.size != fab_ref.size:
                            ao_img = ao_img.resize(fab_ref.size, Image.LANCZOS)
                        ref_ao, _ = render_local.render_replace(
                            base.convert("RGB"), ao_img.convert("RGB"),
                            g.get("polys") or [], **tile_args)
                        if ref_ao.size != (W, H):
                            ref_ao = ref_ao.resize((W, H), Image.LANCZOS)
                        ao_struct = _weave_struct_from_ao(
                            np.asarray(ref_ao.convert("L"), dtype=np.float32),
                            swatch_min_side=min(fab_ref.size))
                except Exception as e:                            # noqa: BLE001
                    sys.stderr.write(
                        f"  [织纹保真] 第 {gi + 1} 组 AO 结构读取失败，仅回注 albedo: "
                        f"{type(e).__name__}: {e}\n")

            # ---- 2) sigma：按该组面料母题周期换算，让孔洞落在高频、光影留在低频 ----
            # per / sc 已在「自动对花」阶段量好（含面料库原图兜底：前端送的是
            # _seam 无缝图，接缝混合会把自相关峰抹平，实测华夫格原图 49px、
            # 无缝图测不出），这里不再重复解码小样。
            per = per_sw
            if per is None and ao_struct is None:
                # 测不出周期、又没有 AO 结构 = 真无织纹（纯色/渐变），回注只会加噪点。
                if req.get("texture_fidelity_force") is not True:
                    sys.stderr.write(
                        f"  [织纹保真] 第 {gi + 1} 组小样无周期织纹，跳过\n")
                    continue
                per = 24.0
            if per is None:
                # 人字纹/草编这类斜向交织，径向自相关把方向抹平 → 测不出峰，
                # 但 AO 里有清晰结构。用小样纱线尺度兜底，别再整组跳过。
                per = max(8.0, min(24.0, float(min(fab_ref.size)) / 32.0))
            period = max(8.0, float(per) * max(0.1, sc))
            # sigma 要覆盖到「母题周期」这个量级，织纹本身才会落进高频被回注；
            # 取周期量级而非 1/3 周期（后者只回注噪点，孔洞拓扑仍留在 AI 低频里）。
            sigma = float(max(6.0, min(sigma_cap, period * 1.05)))
            # W2：荔枝纹/压纹皮革用细尺度微纹理参数回注（sig=4.5, mix=0.30），
            # 只作用于本组，不改全局 mix / 其他组。
            mix_g = mix
            if gi_pebble:
                sigma = 4.5
                mix_g = 0.30

            # ---- 3) LAB 明度频带分离：低频 AI + 高频参考，色度不动 ----
            try:
                lab_a = recompose.rgb_to_lab(result)
                lab_r = recompose.rgb_to_lab(ref_arr)
                low_a = recompose._blur(lab_a[..., 0], sigma)
                low_r = recompose._blur(lab_r[..., 0], sigma)
                # 结构调制：织纹高频按 AI 低频光影做对比增益 —— 迎光处织纹
                # 清晰、背光/凹陷处对比压低，和鞋面起伏一致，消除均匀平铺的
                # 贴图感。低频 AI 光影一律不动；不做几何位移（会在拼缝把织纹
                # 拉花）。req["structure_warp_amp"] 取 0..1，默认 0.55。
                try:
                    warp_amp = float(req.get("structure_warp_amp", 0.4))
                except (TypeError, ValueError):
                    warp_amp = 0.4
                warp_amp = max(0.0, min(1.0, warp_amp))
                # 曲率换形：让平铺织纹在曲面上有密度变化（消除「平铺贴图」观感）
                try:
                    scale_var = float(req.get("texture_scale_var", 0.10))
                except (TypeError, ValueError):
                    scale_var = 0.10
                scale_var = max(0.0, min(0.4, scale_var))
                tex_hf = lab_r[..., 0] - low_r
                if warp_amp > 0 or scale_var > 0:
                    tex_hf = _structure_driven_warp(
                        tex_hf, low_a, gm, amp=warp_amp, scale_var=scale_var)
                # ---- 能量守恒混频（默认）----
                # 旧做法直接把 AI 的高频整段丢掉、换成 mix*alb_lum 倍的小样高频，
                # 实测把细节能量砍到 AI 原图的 24%（hf_std 26.9→6.5），
                # 拼缝/缝线/鞋眼这些「藏在高频里的结构」一并被抹平 —— 越修越糊。
                # 新做法：先把小样高频的能量标定到与 AI 同级，再按 mix 混频，
                # 最后整体归一到 AI 原能量。图案换成了真面料的，细节量一点不丢。
                hf_ai = lab_a[..., 0] - low_a
                tf_mode = str(req.get("texture_fidelity_mode") or "energy").lower()
                if tf_mode != "replace":
                    s_ai = float(hf_ai[gm].std())
                    s_rf = float(tex_hf[gm].std())
                    if s_ai > 1e-3 and s_rf > 1e-3:
                        tex_tgt = tex_hf * (s_ai / s_rf)
                        blended = (1.0 - mix_g) * hf_ai + mix_g * tex_tgt
                        if ao_struct is not None:
                            blended = blended + ao_struct * mix_g * float(
                                req.get("texture_fidelity_ao", 0.20))
                        b_std = float(blended[gm].std())
                        if b_std > 1e-3:
                            # 只许增不许减：归一后至少保住 AI 原来的对比量
                            blended = blended * (max(s_ai, b_std) / b_std)
                        lab_a[..., 0] = low_a + blended
                        tex_hf = None
                    else:
                        tf_mode = "replace"      # 量不出能量差，退回旧逻辑
                if tex_hf is None:
                    pass
                elif ao_struct is not None:
                    try:
                        ao_gain = float(req.get("texture_fidelity_ao", 0.35))
                    except (TypeError, ValueError):
                        ao_gain = 0.55
                    ao_gain = max(0.0, min(1.5, ao_gain))
                    # albedo 带颜色与平面明暗，AO 带「谁压着谁」的凹凸。
                    # 编织小样（尤其针织/人字纹）albedo 本身是高对比黑白，
                    # 全量回注会把线圈画成硬边黑白块 —— 有 AO 时 albedo 明度
                    # 减半、交给 AO 主导结构；色度 A/B 仍完全取 AI，不改颜色。
                    try:
                        alb_lum = float(req.get("texture_fidelity_albedo_lum", 0.65))
                    except (TypeError, ValueError):
                        alb_lum = 0.5
                    alb_lum = max(0.0, min(1.0, alb_lum))
                    lum = tex_hf * mix_g * alb_lum
                    lab_a[..., 0] = low_a + lum + ao_struct * mix_g * ao_gain
                else:
                    lab_a[..., 0] = low_a + tex_hf * mix_g
                # 交界压边由独立的 _structure_relation_pass 统一处理（覆盖所有面料）
                cand = recompose.lab_to_rgb(lab_a)
            except Exception as e:                               # noqa: BLE001
                sys.stderr.write(
                    f"  [织纹保真] 第 {gi + 1} 组频带合成失败，跳过: "
                    f"{type(e).__name__}: {e}\n")
                continue

            # ---- 4) 只在本组 mask 内替换，边界羽化 ----
            try:
                a = np.clip(recompose._feather_mask(gm, border_px=3.0), 0, 1)[..., None]
                result = result * (1.0 - a) + np.clip(cand, 0, 255) * a
                changed.append({"group": gi + 1, "name": g.get("name"),
                                "sigma": round(sigma, 1),
                                "ao_struct": ao_struct is not None,
                                "structure_mod": round(warp_amp, 2),
                                "pipeline": "swatch_tile+ao_struct"
                                            if ao_struct is not None else "swatch_tile"})
            except Exception as e:                               # noqa: BLE001
                sys.stderr.write(
                    f"  [织纹保真] 第 {gi + 1} 组回贴失败，跳过: "
                    f"{type(e).__name__}: {e}\n")
                continue

        if not changed:
            return out, meta
        meta = {"enabled": True, "groups": changed, "mix": mix}
        return Image.fromarray(np.clip(result, 0, 255).astype(np.uint8)), meta

    def _structure_relation_pass(self, out: Image.Image, base: Image.Image,
                                 groups: list, req: dict) -> tuple[Image.Image, dict]:
        """
        所有面料与鞋面结构的空间关系（不依赖织纹回注，皮革/麂皮/毛绒同样生效）。

        两件事：
          1) 交界压边：每组选区边界内侧生成接触阴影 + 迎光亮边，让面料
             「压进」相邻拼缝/皮革，而不是一张平贴纸。
          2) 结构一致性：用 AI 成片自身的低频光影，对选区内的中频明暗做
             轻微对齐强化 —— 面料的高光/凹陷跟着原鞋面的起伏走。

        只动明度 L，色度 A/B 完全不碰；严格按组 mask 隔离；任一步失败降级。
        开关：req["structure_relation"]=False；强度 req["edge_contact_gain"]。
        """
        meta = {"enabled": False, "groups": 0, "edge_gain": 0.0, "error": None}
        # W1：色系默认仍不走（保持面料零副作用）；仅当 color_seam_fit 显式开启且
        # _allow_color=True 时才放行。面料默认路径（req 无 color_mode）完全不变。
        if req.get("structure_relation") is False:
            return out, meta
        if req.get("color_mode") and not req.get("_allow_color_seam"):
            return out, meta
        # 2026-12-02：默认 0.7 → 0.35。0.7 在绒毛/皮革/中底交界会叠出一圈
        # 明显黑线（用户反馈「边缘黑描边」）；0.35 仍保留厚度感但不脏边。
        # 显式 req["edge_contact_gain"] 可覆盖。
        try:
            edge_gain = float(req.get("edge_contact_gain", 0.35))
        except (TypeError, ValueError):
            edge_gain = 0.35
        edge_gain = max(0.0, min(2.0, edge_gain))
        if edge_gain <= 0:
            return out, meta
        W, H = base.size
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)
        try:
            lab = recompose.rgb_to_lab(np.asarray(out.convert("RGB")).astype(np.float32))
            guide = recompose._blur(lab[..., 0], 18.0)
            applied = 0
            for g in groups:
                gm, area, _ = _group_mask(base, g)
                if gm is None or area < 8:
                    continue
                lab = _contact_edge_shade_lab(lab, gm, guide, strength=edge_gain)
                applied += 1
            if applied == 0:
                return out, meta
            meta = {"enabled": True, "groups": applied,
                    "edge_gain": round(edge_gain, 2), "error": None}
            return Image.fromarray(np.clip(recompose.lab_to_rgb(lab), 0, 255).astype(np.uint8)), meta
        except Exception as e:                            # noqa: BLE001
            meta["error"] = f"{type(e).__name__}: {e}"
            return out, meta

    def api_color_preview(self, raw: bytes):
        """色系替换「效果图预览」：物理换色（色卡定颜色 / 原图定光影），纯本地、不调 AI。

        与面料填充完全分开：这里只走 colorize_regions（color_render 物理引擎），
        绝不碰 PBR 贴面 / 结构精炼 / 面料后处理。
        """
        t0 = time.time()
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._json({"ok": False, "msg": "请求体不是合法 JSON"}, 400)
        base, _ = self._base_image(req)
        if base is None:
            return self._json({"ok": False, "msg": "缺少底图：先调 /api/seg 拿 image_id，或直接传 base(base64)"}, 400)
        groups = self._groups(req, base.size)
        if not groups:
            return self._json({"ok": False, "msg": "masks 为空：至少给一组多边形 points"}, 400)

        # 诊断：记录底图尺寸 + 每组 mask 的真实覆盖范围，定位「只覆盖一半鞋面」类问题
        try:
            diag_lines = [f"[color_preview] base={base.size} groups={len(groups)}"]
            for gi, gg in enumerate(groups):
                m = gg.get("mask")
                if m is not None and hasattr(m, "any") and m.any():
                    ys0, xs0 = np.where(m)
                    mb = (int(xs0.min()), int(ys0.min()), int(xs0.max()) + 1, int(ys0.max()) + 1)
                    cov = round(float(m.mean()) * 100, 2)
                    diag_lines.append(f"  g{gi} {gg.get('name')} mask_bbox={mb} coverage={cov}%")
                else:
                    ps = gg.get("polys") or []
                    diag_lines.append(f"  g{gi} {gg.get('name')} mask=None polys={len(ps)}")
            sys.stderr.write("\n".join(diag_lines) + "\n")
        except Exception:
            pass
        try:
            out = colorize_regions(
                base, groups,
                texture=float(req.get("texture", 0.9)),
                cap=float(req.get("texture_cap", 26)),
                material_aware=(req.get("material_aware", True) is not False),
            )
        except Exception as e:
            sys.stderr.write(f"  color_preview 失败: {type(e).__name__}: {e}\n")
            return self._json({"ok": False, "msg": f"预览失败: {type(e).__name__}: {e}"}, 500)
        # 诊断落盘：保留最近一次预览的输入/输出 + 每个选区的颜色与覆盖范围，
        # 出问题时直接看文件，不用来回猜。
        try:
            base.save("_last_preview_in.png")
            out.save("_last_preview.png")
            info = {"size": list(out.size), "groups": []}
            for gi, gg in enumerate(groups):
                m = gg.get("mask")
                item = {"i": gi, "name": gg.get("name"),
                        "color": (gg.get("color_spec") or {}).get("label"),
                        "mode": gg.get("mode")}
                if m is not None and hasattr(m, "any") and m.any():
                    ys, xs = np.where(m)
                    item.update(bbox=[int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1],
                                coverage=round(float(m.mean()) * 100, 2),
                                pixels=int(m.sum()))
                    try:
                        Image.fromarray((m * 255).astype(np.uint8), "L").save(f"_last_mask_{gi}.png")
                        _sm = _solid_mask(m)
                        Image.fromarray((_sm * 255).astype(np.uint8), "L").save(f"_last_solid_{gi}.png")
                        item["solid_pixels"] = int(_sm.sum())
                    except Exception:
                        pass
                else:
                    item.update(polys=len(gg.get("polys") or []))
                info["groups"].append(item)
            with open("_last_preview.json", "w", encoding="utf-8") as f:
                json.dump(info, f, ensure_ascii=False, indent=1)
        except Exception:
            pass
        return self._json({
            "ok": True,
            "image": self._b64png(out),
            "width": out.width, "height": out.height,
            "ms": round((time.time() - t0) * 1000),
        })

    # ---------------- 图案替换：本地效果图预览 ----------------
    def api_pattern_preview(self, raw: bytes):
        """图案替换「效果图预览」：确定性物理渲染，纯本地、不调 AI。

        与 /api/color_preview 同构，只是把换色引擎换成图案引擎：
        图案作为反照率乘回原图的 shading / edge_ao，所以皮革粒纹、缝线暗沟、
        叠压边的接触阴影都会透出来，而不是贴一张平面贴纸。

        请求体（与 /api/generate 的 pattern 分支同构）：
            {"image_id"|"base", "groups":[{masks, pattern|fabric, scale, ox, oy, rot, mode,
                                          mat_name, mat_category}], "preview_max_side": 960}
        返回：{"ok":true,"image":"data:image/jpeg;base64,...","width","height","ms"}
        """
        t0 = time.time()
        if not _PATTERN_ENGINE or pattern_render is None or pattern_bridge is None:
            return self._json({
                "ok": False,
                "msg": "图案渲染引擎未加载（pattern_render / pattern_bridge 导入失败），"
                       "请查看服务端启动日志",
            }, 503)
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._json({"ok": False, "msg": "请求体不是合法 JSON"}, 400)
        base, _ = self._base_image(req)
        if base is None:
            return self._json({
                "ok": False,
                "msg": "缺少底图：先调 /api/seg 拿 image_id，或直接传 base(base64)"}, 400)
        groups = self._groups(req, base.size)
        if not groups:
            return self._json({"ok": False, "msg": "masks 为空：至少给一组选区"}, 400)

        # _groups 的白名单不含 pattern/pattern_spec，按组下标补回（含材质回退）
        gs = pattern_bridge.merge_raw_group_fields(groups, req.get("groups") or [])
        eg = pattern_bridge.engine_groups_from_request(gs, base.size)
        if not eg:
            return self._json({
                "ok": False,
                "msg": "选区无法栅格化：mask 与 polys 均为空，或缺少图案"}, 400)

        try:
            max_side = int(req.get("preview_max_side") or 960)
        except Exception:                                      # noqa: BLE001
            max_side = 960
        try:
            out = pattern_render.render_pattern_regions(
                base_img=base, groups=eg, max_side=max_side, use_cache=True)
        except Exception as e:                                 # noqa: BLE001
            sys.stderr.write(f"  pattern_preview 失败: {type(e).__name__}: {e}\n")
            return self._json({"ok": False,
                               "msg": f"图案预览失败: {type(e).__name__}: {e}"}, 500)

        ms = int(round((time.time() - t0) * 1000))
        sys.stderr.write(
            f"  [图案预览] {len(eg)} 组，{out.width}×{out.height}，{ms}ms\n")
        return self._json({
            "ok": True,
            "image": self._b64png(out),
            "width": out.width, "height": out.height,
            "groups": len(eg), "ms": ms,
        })

    # ---------------- 本地材质渲染 ----------------
    def api_render(self, raw: bytes):
        t0 = time.time()
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._json({"ok": False, "msg": "请求体不是合法 JSON"}, 400)

        base, _ = self._base_image(req)
        if base is None:
            return self._json({"ok": False, "msg": "缺少底图：先调 /api/seg 拿 image_id，或直接传 base(base64)"}, 400)

        groups = self._groups(req, base.size)
        if not groups:
            return self._json({"ok": False, "msg": "masks 为空：至少给一组多边形 points"}, 400)

        # 和「生成成片」用同一条管线：PBR 命中时预览的就是真成片，
        # 不再是「预览平面平铺、成片 PBR 质感」两张不同的图。
        try:
            c = self._composite(base, groups, req)
        except ValueError as e:
            return self._json({"ok": False, "msg": str(e)}, 400)
        except Exception as e:
            sys.stderr.write(f"  render 失败: {type(e).__name__}: {e}\n")
            return self._json({"ok": False, "msg": f"渲染失败: {type(e).__name__}: {e}"}, 500)
        out = c["image"]
        if c["pipeline"] == "pbr_local":
            infos = [{"name": m.get("name"), "pack": m.get("pack"),
                      "tile": m.get("tile"), "bbox": m.get("bbox")}
                     for m in ((c["pbr"] or {}).get("groups") or [])]
        else:
            infos = c["infos"]
        self._json({
            "ok": True,
            "image": self._b64png(out),
            "width": out.width, "height": out.height,
            "ms": round((time.time() - t0) * 1000),
            "groups": infos,
            "pipeline": c["pipeline"], "pbr": c["pbr"],
        })

    # ---------------- 真正调用生图接口 ----------------
    def api_generate(self, raw: bytes):
        """
        图1 = 原图，图2 = 面料填入后的合并图（贴图），一起送进图像生成模型，
        由模型重绘出符合目标的结果图。**这一步才是"成片"，本地渲染只是输入预览。**
        """
        t0 = time.time()
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            log_gen_request("BAD_JSON", t0, {"body_bytes": len(raw)})
            return self._json({"ok": False, "msg": "请求体不是合法 JSON"}, 400)

        base, _ = self._base_image(req)
        if base is None:
            log_gen_request("NO_BASE", t0, {"body_bytes": len(raw)})
            return self._json({"ok": False, "msg": "缺少底图（先 /api/seg 拿 image_id，或传 base）"}, 400)
        # 请求快照（单份覆盖、非调试残留）：出问题时能原样重放本次请求，
        # 否则「哪块选区没生成」只能靠肉眼猜。NO_REQ_SNAPSHOT=1 可关。
        if not os.environ.get("NO_REQ_SNAPSHOT") and len(raw) < 40 * 1024 * 1024:
            try:
                _snap = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "logs", "last_request.json")
                os.makedirs(os.path.dirname(_snap), exist_ok=True)
                with open(_snap, "wb") as _f:
                    _f.write(raw)
            except Exception:                           # noqa: BLE001
                pass
        groups = self._groups(req, base.size)
        if not groups:
            log_gen_request("NO_FABRIC", t0, {"size": list(base.size)})
            return self._json({"ok": False, "msg": "还没有填充面料或图案"}, 400)

        sys.stderr.write(
            f"  [api_generate] groups={len(groups)} "
            f"intent_v3={req.get('intent_v3')} "
            f"weight_direct={req.get('weight_direct')} "
            f"color_mode={req.get('color_mode')} "
            f"pattern_mode={req.get('pattern_mode')} "
            f"mat_types={[g.get('mat_name','?') for g in groups]}\n")
        sys.stderr.flush()

        log_gen_request("START", t0, {
            "module": module_tag(req), "size": list(base.size), "groups": len(groups),
            "quality": req.get("quality"), "weight_direct": bool(req.get("weight_direct")),
            "color_mode": bool(req.get("color_mode")), "pattern_mode": bool(req.get("pattern_mode")),
            "fabrics": [g.get("mat_name") or g.get("name") for g in groups],
            "body_bytes": len(raw),
        })

        # 权重直传：用户明确要求「后端不要更改任何东西」时，完全绕开合成/PBR/
        # 结构精炼/区域回贴/两阶段后处理，只把原图 + 原始面料 + 选区 mask +
        # 编辑器数值打包给模型，模型出什么就返回什么。
        # 严格分区：色系替换在结构上只有「权重直传 + 颜色专用提示词」这一条链路。
        # 调用方若漏了 weight_direct，绝不能掉进面料那条（_composite 会把色卡当
        # 面料平铺，两阶段还会跑 _material_physics_pass 按面料材质重打光）。
        if (req.get("color_mode") or req.get("pattern_mode")) and not req.get("weight_direct"):
            sys.stderr.write(
                "  [严格分区] color/pattern_mode 请求未带 weight_direct，强制走直传链路"
                "（面料合成/PBR/两阶段一律不参与）\n")
            req["weight_direct"] = True

        # ── 2026-12-08 全局默认：勾选"新写法"(intent_prompt=true) 自动启用 intent_v3 ──
        # 之前 intent_v3 需要显式 intent_v3=true 才进，但前端 weight_direct 默认 true
        # 导致 intent_v3 路由永远跳过（条件 "not weight_direct" 不满足）！
        # 现在：新写法优先级最高——只要 intent_prompt != false 且不是 legacy 风格，
        # 就强制覆盖 weight_direct=False + intent_v3=True。
        _style = str(req.get("prompt_style") or "").lower()
        _is_legacy = (
            req.get("intent_prompt") is False
            or _style in ("engineer", "engineering", "legacy", "old", "compact"))
        _color_or_pattern = req.get("color_mode") or req.get("pattern_mode")
        if not _is_legacy and not _color_or_pattern:
            # 新写法 → 强制覆盖旧链路开关
            if req.get("weight_direct"):
                sys.stderr.write(
                    "  [优先级] 新写法(intent_prompt) 覆盖 weight_direct=True → 设为 False\n")
                req["weight_direct"] = False
            if "intent_v3" not in req or req.get("intent_v3") is None:
                req["intent_v3"] = True
                sys.stderr.write(
                    "  [默认启用] 新写法自动开启 intent_v3\n")

        # 2026-12-07 intent_v3（默认关，intent_v3=true 启用）：用「原鞋 + Swatch +
        # 半透明高亮选区图」替代二维 TARGET 铺图预览，配额后处理精简为 3 道边界工序。
        # ── 2026-12-08 修正：intent_v3 **仅单组**时走 3 图高亮链路（多组强制拆成 serial）。
        # 关键修复：_serial_sub=True 的子调用（serial 拆出来的单组）也允许走 intent_v3——
        # 否则 serial 子调用会跳过 intent_v3 落到 _composite 本地平铺，后面的组不走 AI！
        # 2026-12-10 16:3x 用户①：选区取消亮度/不透明度。
        # 后端统一按原色、100% 不透明处理，前端滑杆即使还在也不会再影响生成。
        if FABRIC_NO_BRIGHT_OPACITY and not req.get("pattern_mode") and not req.get("color_mode"):
            for _gl in (req.get("groups") or [], groups):
                for _g in _gl:
                    try:
                        _g["bright"] = 1.0
                        _g["opacity"] = 1.0
                        _ps = _g.get("pattern_spec")
                        if isinstance(_ps, dict):
                            _ps["bright"] = 1.0
                            _ps["opacity"] = 1.0
                    except Exception:              # noqa: BLE001
                        pass
        # 2026-12-10 13:5x 多选区同步出图；14:0x 收敛为「同标签才同步」，
        # 不同面料标签仍逐组串行（一次同出会互相挤占，实测麂皮只剩 26%）。
        _multi_once = multi_once_enabled(req, groups)
        if (req.get("intent_v3") and not req.get("color_mode")
                and not req.get("pattern_mode")
                and (len(groups) == 1 or _multi_once)):
            return self._generate_intent_v3(base, groups, req, t0)

        # 多组串行（2026-12-04）：一次把多组不同材质塞给模型会串味。
        # f04 实测（2 组 2 材质：橙红荔枝纹皮革 + 黑色网布），同一份完整提示词下：
        #   一次两组 → 皮革组铺料 81.6%、网布组 40.8%，两组都命中「画错色」，
        #              皮革纹理退化成规则蜂窝、网布深色渗进皮革；
        #   拆成单组 → 同素材 f06 单组铺料 96.8%，纹理自然、边界干净。
        # 差别只在「一次喂几组」，所以按组拆开、串行生成，前一组结果作为后一组底图。
        # 每组只保留自己选区内（含过渡环）的像素，其余回贴原始底图，
        # 避免上一轮模型对选区外的改动累积到下一轮。serial_groups=false 回到一次多组。
        if (len(groups) > 1 and not req.get("_serial_sub")
                and req.get("serial_groups", True) is not False):
            raw_groups = req.get("groups") or []
            if len(raw_groups) == len(groups):
                return self._generate_serial(base, req, raw_groups, groups, t0)
            sys.stderr.write(
                f"  [分组串行] 原始组数 {len(raw_groups)} 与有效组数 {len(groups)} 不一致，"
                f"退回一次多组\n")

        # 2026-12-07 立体质感专用：意图模式 + 毛绒/针织 + 单组 → 严格 2 图链路。
        # 实测 4 图（含锚点/mask）把长毛画成平面贴图；2 图能画出单根毛丝。
        # 针织同样有「宏观样布→鞋面尺度 + 同色系刺绣存活」难点，也走 2 图链路，
        # 用 INTENT_TWO_IMAGE_KNIT_PROMPT。皮革/色系/图案/多组仍走原 weight_direct，
        # 行为逐字节不变。intent_two_image=false 可显式关闭回退到原链路。
        # 新写法默认开（报告验证后转默认）；intent_prompt=false / prompt_style=engineer 回退旧写法。
        _intent_on = _intent_enabled(req)
        _2img_type = None
        if _intent_on and len(groups) == 1:
            _g = groups[0]
            _nm = (_g.get("mat_name") or "").strip()
            if _nm:
                _gt = fabric_material.type_from_name(_nm, _g.get("mat_category") or "")
                # 2026-12-07 分类策略：pipeline 可以是 auto/two_image/four_image。
                # 优先级：req 显式 intent_two_image > 分类策略 > 内置默认(fur/knit 走 2 图)。
                _pol = fabric_gen_policy.resolve(_gt) if fabric_gen_policy.load().get("enabled") else {}
                _pipe = _pol.get("pipeline", "auto")
                _by_policy = _pipe == "two_image" or (
                    _pipe == "auto" and _gt in ("fur", "knit"))
                if _by_policy:
                    _2img_type = _gt
        _pat = bool(req.get("pattern_mode"))
        _col = bool(req.get("color_mode")) and not _pat
        # req 显式 intent_two_image=true 时，若策略没判出 2 图，用识别类型兜底
        if (req.get("intent_two_image") is True and _2img_type is None
                and _intent_on and len(groups) == 1):
            _g = groups[0]
            _2img_type = fabric_material.type_from_name(
                (_g.get("mat_name") or "").strip(), _g.get("mat_category") or "") or "fur"
        # 2026-12-09 17:48 统一收口（用户：「牛仔/布纹/帆布需要与皮革隔离」）：
        # 2 图直连只有 fur / knit 两份模板，平整机织物进去就会被针织模板要求
        # 「线圈/网孔」。凡是 resolve_material_key 判成 woven 的，一律不走 2 图，
        # 回到 4 图 / intent_v3，由 MATERIAL_PLUGINS['woven'] 提供机织物理段。
        # 放在这里而不是上面，是为了同时挡住「策略判的」和「req 显式 intent_two_image」
        # 两条入口 —— 只堵一条等于没堵。
        if _2img_type is not None and len(groups) == 1:
            _g0 = groups[0]
            try:
                _k0 = intent_fabric.resolve_material_key(
                    (_g0.get("mat_name") or "").strip(),
                    _g0.get("mat_category") or "")
            except Exception:                                # noqa: BLE001
                _k0 = ""
            if _k0 == "woven":
                sys.stderr.write(
                    "  [材质隔离] 平整机织物 → 不走2图针织链路，改用4图/意图链路"
                    f"（{_g0.get('mat_name') or ''}）\n")
                _2img_type = None
        # req 显式 false 强制回退；策略判 two_image 但没显式关时走 2 图
        if (_2img_type and len(groups) == 1
                and not _col and not _pat
                and req.get("intent_two_image") is not False):
            return self._generate_intent_two_image(base, groups, req, t0, _2img_type)

        if req.get("weight_direct") and not req.get("direct"):
            return self._generate_weight_direct(base, groups, req, t0)

        # 预览/导出/成片共用一条管线（结构精炼 → 本地 PBR → 平铺回退）。
        try:
            c = self._composite(base, groups, req)
        except ValueError as e:
            return self._json({"ok": False, "msg": str(e)}, 400)
        composite, mesh_group_infos = c["image"], c["mesh_infos"]
        expand_meta, occl = c["expand"], c["occl"]

        if c["pipeline"] == "pbr_local":
            b = self._b64png(composite)
            return self._json({
                "ok": True, "image": b, "image_raw": b, "composite": b,
                "prompt": "",
                "regions": "、".join(g["name"] for g in groups) or "标记区域",
                "ms": round((time.time() - t0) * 1000),
                "gen": {"provider": "local", "model": "本地 PBR 贴面（无 AI）",
                        "size": list(composite.size)},
                "pipeline": "pbr_local", "expand": expand_meta, "pbr": c["pbr"],
            })

        # composite 已由 _composite() 算好（含区域外冻结 + 遮挡回贴），
        # 与 /api/render、/api/export 逐像素一致。

        # ============================================================
        # 原样直出模式（direct=true）：编辑好的贴图就是成品，零更改
        #   · 不调上游结构精炼（所见即所得，完全按用户编辑的选区）
        #   · 不探活、不调 AI、不做任何重绘/升清/光影渲染
        #   · 直接把 composite（选区铺好面料 + 区域外原图）原尺寸返回
        # ============================================================
        if req.get("direct"):
            sys.stderr.write(
                f"  [原样直出] 贴图原样返回 {composite.size}，未调 AI、未做任何重绘/升清\n")
            return self._json({
                "ok": True,
                "image": self._b64png(composite),
                "image_raw": self._b64png(composite),
                "composite": self._b64png(composite),
                "prompt": "",
                "regions": "、".join(g["name"] for g in groups) or "标记区域",
                "ms": round((time.time() - t0) * 1000),
                "gen": {
                    "provider": "direct", "model": "无（原样直出）",
                    "size": list(composite.size),
                },
                "pipeline": "direct",
                "expand": {"enabled": False},
            })

        regions = "、".join(g["name"] for g in groups) or "标记区域"
        extra = (req.get("prompt_extra") or "").strip()
        quality = str(req.get("quality") or GEN_QUALITY).lower()
        W, H = base.size

        try:
            cfg = gen_api.load_config(GEN_CFG_PATH)
            if cfg.get("provider") in ("narwhal", "local"):
                # 快速 TCP 探活：没连内网时立即报错，避免 3 端口 × 重试 × 300s 超时假死
                st = gen_api.narwhal_status(timeout=1.2)
                if not st.get("ok"):
                    sys.stderr.write("  生图跳过：内网端点不可达\n")
                    return self._json({
                        "ok": False,
                        "net_error": True,
                        "msg": "未连接内网或生图服务不可达，请先连接公司内网再生成",
                    })
                model = "NARWHAL"
            else:
                model = req.get("model") or _resolve_model(GEN_MODEL, quality)
            timeout = int(req.get("timeout", 300))
        except Exception as e:
            sys.stderr.write(f"  生图配置失败: {e}\n")
            return self._json({"ok": False, "msg": str(e)}, 502)

        # ============================================================
        # 两阶段生成（默认）。single_stage=true 可回退旧的整图重绘链路。
        #   阶段一：贴图 + 黑白 mask → 选区局部精修（原分辨率，不整体 2K/4K）
        #   阶段二：阶段一结果 → 整体升清到 2K/4K，选区内容像素级锁定
        # ============================================================
        if not req.get("single_stage"):
            two = self._generate_two_stage(
                base, composite, groups, cfg, model, quality, timeout,
                mesh_group_infos, extra, t0, expand_meta, occl=occl, opts=req,
            )
            if isinstance(two, dict) and two.get("error"):
                log_gen_error("两阶段生图", RuntimeError(two["error"]), {
                    "module": module_tag(req), "size": list(base.size),
                    "groups": len(groups), "quality": quality,
                    "timeout": timeout, "body_bytes": len(raw),
                })
                return self._json({"ok": False, "msg": two["error"]}, 502)
            return self._json(two)

        # ---------------- 旧链路（单阶段整图重绘，回退用）----------------
        blocks = []
        for g in groups:
            fab = self._decode_image(g["fabric"] or "")
            if fab is None:
                continue
            pr = _fabric_profile(fab)
            if pr["kind"] == "solid":
                blocks.append(
                    f'{g["name"]}: near-solid colour — {pr["colors"]}.\n'
                    "  Keep this exact colour. Do NOT invent a new colourway, and do not shift it\n"
                    "  toward black, grey, navy or purple. Keep the weave/grain of Figure 2.\n"
                    "  Applies inside the listed region only — never on the background or the sole."
                )
            else:
                role = ""
                if pr.get("base") and pr.get("motif"):
                    hi_lo = "DARKER than the ground" if pr.get("motif_darker") else "LIGHTER than the ground"
                    role = (f'  COLOUR ROLES — ground/base: {pr["base"]}; motif/print: {pr["motif"]} '
                            f'({hi_lo}).\n'
                            "  Keep this assignment exactly. Never invert it: a dark motif on a light "
                            "ground must stay dark on light, and vice versa. Never swap base and motif "
                            "colours, never recolour individual elements.\n")
                blocks.append(
                    f'{g["name"]}: PRINTED / PATTERNED material — key colours {pr["colors"]}.\n'
                    f'  Surface finish: {pr.get("finish", "n/a")}.\n'
                    + role +
                    "  The motif is CONTENT, not texture: reproduce every element, its size, spacing,\n"
                    "  orientation, density and colour exactly as Figure 2 shows. Do not simplify or\n"
                    "  redraw it, do not invent elements, and NEVER flatten it into a solid colour.\n"
                    "  Where a seam crosses the print, the print continues across it like a real print.\n"
                    "  The print exists ONLY inside the listed region — it must never spread onto the\n"
                    "  background, the floor, the laces or any part of the shoe outside that region."
                )
        color_block = "Fabric specification (measured from Figure 2):\n" + ("\n".join(blocks) or "n/a")
        material_block = _material_block(
            base, groups, self._image_bytes(base) if hasattr(self, "_image_bytes") else None)
        mesh_cmd = _mesh_command(groups)
        prompt = (SHOE_PROMPT
                  .replace("{regions}", regions)
                  .replace("{color_block}", color_block))
        if mesh_cmd:
            prompt = mesh_cmd + "\n\n" + prompt
        if material_block:
            prompt = prompt + "\n\n" + material_block
        transform_block = _transform_lock_block(groups)
        if transform_block:
            prompt = prompt + "\n\n" + transform_block
        ref_imgs = _mesh_references() if mesh_cmd else []
        if ref_imgs:
            prompt = prompt + _mesh_reference_prompt(len(ref_imgs))
        if extra:
            prompt = prompt + "\n\n[EXTRA USER INTENT]\n" + extra

        try:
            if cfg.get("provider") in ("narwhal", "local"):
                image_size = {"1k": "1K", "2k": "2K", "4k": "4K"}.get(quality, "2K")
            else:
                image_size = None
            im, info = gen_api.generate(
                [base.convert("RGB"), composite] + ref_imgs, prompt, cfg,
                model=model, timeout=timeout, image_size=image_size,
                total_timeout=GEN_BUDGET,
                aspect_ratio=aspect_for_size(base.size),
            )
            im = fit_output_to_aspect(im, base.size)
        except Exception as e:                                   # noqa: BLE001
            sys.stderr.write(f"  生图失败: {e}\n")
            log_gen_error("单阶段生图", e, {
                "module": module_tag(req), "size": list(base.size),
                "groups": len(groups), "quality": quality,
                "timeout": timeout, "body_bytes": len(raw),
            })
            return self._json({"ok": False, "msg": str(e)}, 502)

        raw_im = im
        im = _enforce_region_and_transform(im, base, composite, groups)
        if mesh_group_infos:
            im = _compose_mesh_final(im, base, mesh_group_infos)
        elif mesh_cmd:
            try:
                im = _overlay_mesh_holes(im, base, groups)
            except Exception as e:
                sys.stderr.write(f"  叠孔失败(已回退原图): {e}\n")
                im = raw_im
        # 细节回归：结构线（拼缝/缝线/褶皱）压回去；遮挡结构回贴原图
        im = _reimpose_structure(im, base, groups, amount=0.45,
                                 fur_amount_scale=float(req.get("fur_reimpose_scale", 0.12)),
                                 chroma_guard=req.get("reimpose_chroma_guard", True) is not False)
        im = _restore_occluders(im, base, occl)
        vl = _verify_region_lock(im, base, groups)
        if vl["outside_changed_px"] > 0:
            sys.stderr.write(
                f"  [区域约束] 区域外不一致像素={vl['outside_changed_px']} "
                f"(max_diff={vl['outside_max_diff']:.1f}, mean={vl['outside_mean_diff']:.2f})，已强制回贴原图\n")
        im = vl["img"]

        self._json({
            "ok": True, "image": self._b64png(im), "image_raw": self._b64png(raw_im),
            "composite": self._b64png(composite), "prompt": prompt, "regions": regions,
            "ms": round((time.time() - t0) * 1000), "gen": info, "pipeline": "single",
            "expand": expand_meta,
        })

    @staticmethod
    def _img_dataurl(im: Image.Image, quality: int = 95) -> str:
        """PIL → dataURL（JPEG，避免 PNG 的 5MB 级 base64 在回环调用里反复搬运）。"""
        buf = io.BytesIO()
        im.convert("RGB").save(buf, "JPEG", quality=quality)
        return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()

    @staticmethod
    def _keep_outside(new: Image.Image, base: Image.Image, mask) -> Image.Image:
        """只保留 mask 内的结果，mask 外回贴 base —— 串行时拦住误差累积。"""
        if mask is None:
            return new
        if new.size != base.size:
            new = new.resize(base.size, Image.LANCZOS)
        m = np.asarray(mask).astype(bool)
        if m.shape != (base.size[1], base.size[0]):
            # 以前这里直接 return new —— 尺寸对不上就把**整张模型输出**原样返回，
            # 区域锁等于失效：选区内外的差异全部保留，用户看到的就是
            # 「面料超出选区、还长到别的部件上」。现在统一缩放到原图坐标系。
            try:
                m = np.asarray(
                    Image.fromarray((m.astype(np.uint8) * 255), mode="L")
                    .resize(base.size, Image.NEAREST)) > 127
            except Exception:                              # noqa: BLE001
                return base.copy()
            if not m.any():
                return base.copy()
        a = np.asarray(new.convert("RGB")).copy()
        b = np.asarray(base.convert("RGB"))
        a[~m] = b[~m]
        return Image.fromarray(a)

    def _generate_serial(self, base: Image.Image, req: dict, raw_groups: list,
                         groups: list, t0: float):
        """按组串行生成：每组单独一次请求，前一组结果作后一组底图。

        走本机 HTTP 自调用（服务是 ThreadingHTTPServer，不会死锁），
        这样每组都完整复用现成的直传链路：单组提示词、单组施工单、单组兜底判定。
        """
        port = self.server.server_address[1]
        url = f"http://127.0.0.1:{port}/api/generate"
        cur = base
        steps = []
        missing = []          # 两次尝试后仍未生成的组名，如实回传前端
        last_ok = None
        fails = 0
        # 2026-12-09 15:05 真正的多组顺序在这里（不是 intent_v3！）：
        # 多组请求全都走本函数，之前用 raw_groups 原序 = 用户勾选顺序，
        # 长毛常在第 1 位 → 后画的横条毛把长毛边界切成直线（"边界裁切"）。
        # 现在与 material_layer_rank 统一：编织 → 平面薄料 → 网格 → 皮革/羊羔绒 → 带毛的。
        # 2026-12-10 13:4x 新增设置：同一面料标签的多个选区按面积**升序**
        # （小选区先画）；其余顺序完全不变。serial_same_fabric_small_first=0 关闭。
        _same_label_small = True
        try:
            _same_label_small = bool(
                int(req.get("serial_same_fabric_small_first", 1)))
        except (TypeError, ValueError):
            _same_label_small = True
        _order = serial_batch_order(groups, base,
                                    same_label_small_first=_same_label_small)
        if _order != list(range(len(raw_groups))):
            sys.stderr.write(
                "  [分组串行] 绘制顺序调整 → "
                + " ".join(f"第{n + 1}位=选区#{_order[n] + 1}"
                           for n in range(len(_order)))
                + ("（编织先、带毛的最后；同标签小选区先）"
                   if _same_label_small else "（编织先、带毛的最后）")
                + "\n")
        for i in _order:
            rg = raw_groups[i]
            name = rg.get("name") or f"group{i + 1}"
            sub = {k: v for k, v in req.items()
                   if k not in ("base", "image_id", "groups", "masks", "fabric",
                                "_sibling_masks")}
            sub["groups"] = [rg]
            # 2026-12-10 14:2x 用户：「多选区多面料一直不稳定」。
            # 旧写法把**上一组的成品**当本组底图（cur）→ 误差逐组累积：
            # 前一组糊到边界外的毛/网布会被后一组当成"原鞋"继续推理，
            # 任何一组画偏都传染给后面所有组，同参数两次结果差很多。
            # 新口径：每组都拿**原始底图**独立渲染，只把自己的改动
            # （region_mask ∪ 真实飞毛外溢带）合回累积画布（见下方 _keep_outside）。
            # 各组互不可见 → 无累积污染；某组失败只影响自己。
            # serial_independent_base=0 可回到旧的"接力"行为做 A/B。
            _indep_base = req.get("serial_independent_base", True) is not False
            sub["base"] = self._img_dataurl(base if _indep_base else cur)
            sub["_serial_sub"] = True
            sub["serial_groups"] = False
            # 组间互斥：把「其他组」的核心选区编码成 dataurl 传给子调用，
            # 让子调用的膨胀屏障能避开别组核心区（否则各组独立请求互不可见，
            # 面积大的皮毛先生成时会把另外两组的核心选区盖掉）。
            if len(raw_groups) > 1:
                def _mask_url(_m):
                    if _m is None or not np.any(_m):
                        return ""
                    _buf = io.BytesIO()
                    Image.fromarray((_m.astype(np.uint8) * 255), mode="L").save(
                        _buf, format="PNG")
                    return "data:image/png;base64," + base64.b64encode(
                        _buf.getvalue()).decode()
                # ⚠ 必须用**归一化后**的 groups（含位图 mask），不能用 raw_groups：
                # raw 里只有 masks[] 列表，_group_mask 读不到 mask/polys → 恒返回
                # None → 组间互斥屏障全是空串 → 等于没有互斥，先跑的大面积皮毛
                # 直接把后面几组的核心选区盖掉（"后跟根本没生成"就是这个）。
                #
                # 2026-12-09 15:12 第三个根因（用户「边界还是被裁切」）：
                # 屏障恒等于「别组核心」，于是本组的膨胀/毛丝**精确停在那条选区边**，
                # 交界就是一条笔直线（截图里条纹块四周的直边）。
                # 按物理层次修正：**后画的组在上层，允许压住下层的边缘**。
                # 只有「上层且是带毛类（LAYER_FUR）」才把别组核心向内收 _sib_soft px，
                # 于是毛丝能自然垂到条纹毛/网布上 sib_soft 像素；常规组之间维持
                # 原样（避免互相啃掉对方边缘）。侵蚀过度（面积掉一半）时回退原屏障。
                # 开关：intent_v3_sib_soft_px=0 → 回到硬屏障。
                _sib_soft = req.get("intent_v3_sib_soft_px", 12)
                try:
                    _sib_soft = max(0, min(28, int(_sib_soft)))
                except (TypeError, ValueError):
                    _sib_soft = 12
                _my_pos = _order.index(i)
                _this_rank = material_layer_rank(groups[i])
                _sib_masks = []
                for _j in range(len(raw_groups)):
                    if _j == i:
                        continue
                    _mj = _group_mask(base, groups[_j])[0]
                    if (_mj is not None and _sib_soft > 0
                            and _this_rank >= LAYER_FUR
                            and _my_pos > _order.index(_j)):
                        # 2026-12-09 15:23 修复（用户："边界还是被裁切"）：
                        # 旧实现只试 _sib_soft 一档，薄带状选区（横条毛/鞋头窄条）
                        # 腐蚀 12px 会掉一半以上面积 → 直接**整档放弃**，屏障退回
                        # 未腐蚀的核心 → 本组膨胀精确停在别组边界 → 一条直线。
                        # 日志里从来没有「上层压边」一行就是这个原因。
                        # 现在从大到小逐档试，取第一个保住 ≥50% 面积的腐蚀量，
                        # 最小退到 2px（仍有自然交叠，不再是像素级直线）。
                        # 2026-12-09 16:08 回退：逐档压边（8~12px 让上层毛吞掉别组
                        # 边界）配合坏 mask 会造成鞋头脏边/毛料错位，先停用。
                        # 交界外溢改由 v3 内部 flyaway + surface_d 自然完成。
                        _soft_used = 0
                    _sib_masks.append(_mask_url(_mj))
                sub["_sibling_masks"] = _sib_masks
            else:
                sub["_sibling_masks"] = []
            sys.stderr.write(
                f"  [分组串行] 第 {_order.index(i) + 1}/{len(raw_groups)} 组"
                f"（选区#{i + 1}）：{name}\n")
            t1 = time.time()
            # 2026-12-09「选区必须强制生成」：单组失败绝不静默丢弃。
            # 以前只要 HTTP 异常或 ok=false 就 continue，该组选区在成品里
            # 永远是原图，用户却只看到"生成成功"（三组只出两组就是这么来的）。
            # 现在每组最多尝试 2 次，仍失败则记入 missing，并如实回传前端。
            # 2026-12-09「选区账本」：覆盖率一律以**整单原始底图**为基准。
            # 旧实现拿串行中间底图（cur）当基准 —— 前一组面料已经糊到本组核心区时，
            # 本组无论画得对不对，相对中间底图的差异都可能接近 0，于是被判成
            # 「没生成」；反过来模型画到别处（鞋舌）也会因为被裁掉而看不出来。
            _origin_arr = np.asarray(base.convert("RGB"), dtype=np.float32)
            _core = groups[i].get("mask") if i < len(groups) else None
            if _core is not None:
                _core = np.asarray(_core).astype(bool)
                if _core.shape != (base.size[1], base.size[0]):
                    _core = np.asarray(
                        Image.fromarray((_core.astype(np.uint8) * 255), mode="L")
                        .resize(base.size, Image.NEAREST)) > 127
                if not _core.any():
                    _core = None

            def _core_cov(_img):
                if _core is None:
                    return 1.0
                _dd = np.mean(np.abs(
                    np.asarray(_img.convert("RGB"), dtype=np.float32) - _origin_arr),
                    axis=2)
                return float(np.sum((_dd >= 6.0) & _core)) / float(_core.sum())

            d = None
            _err = None
            best = None                      # (cov, im, d, gm)
            # 每组最多 2 次：HTTP/解码失败会重试；「成功了但选区基本没被改」
            # 也会重跑一次（重新采样），取覆盖率更高的那次 —— 以前这种
            # 「看起来没生成」的结果会被直接接受。
            for _attempt in range(2):
                d = None
                try:
                    rq = urllib.request.Request(
                        url, data=json.dumps(sub, ensure_ascii=False).encode("utf-8"),
                        headers={"Content-Type": "application/json"})
                    with urllib.request.urlopen(rq, timeout=GEN_BUDGET + 240) as r:
                        d = json.loads(r.read().decode("utf-8"))
                    if not d.get("ok"):
                        _err = str(d.get("msg") or "ok=false")
                        d = None
                except Exception as e:                     # noqa: BLE001
                    _err = f"{type(e).__name__}: {e}"
                    d = None
                if d is None:
                    sys.stderr.write(
                        f"  [分组串行] 第 {i + 1} 组第 {_attempt + 1} 次请求失败：{_err}\n")
                    continue
                _im = self._decode_image(d.get("image") or "")
                if _im is None:
                    _err = "返回图解码失败"
                    continue
                _gm = (self._decode_image(d.get("region_mask") or "")
                       if d.get("region_mask") else None)
                if _gm is not None:
                    _gm = np.asarray(_gm.convert("L")) > 127
                # 2026-12-09 16:26 修复（用户：「边界膨胀被裁」）：
                # 合并范围优先用 v3 回传的 merge_mask = region_last ∪ 真实飞毛外溢带。
                # 它和 region_mask 的差别只有「43px 飞毛真正合成过的那圈像素」，
                # 所以在保留毛丝外溢的同时，不会像 16:08 的 union 版那样把未合成的
                # 底图盖回前一组毛料。merge_mask 缺失（老版本/非毛类）时退回
                # region_mask，行为与 16:08 回退版完全一致。
                _merge_gm = (self._decode_image(d.get("merge_mask") or "")
                             if d.get("merge_mask") else None)
                if _merge_gm is not None:
                    _merge_gm = np.asarray(_merge_gm.convert("L")) > 127
                    if _merge_gm.shape != (base.size[1], base.size[0]):
                        _merge_gm = np.asarray(
                            Image.fromarray((_merge_gm.astype(np.uint8) * 255), mode="L")
                            .resize(base.size, Image.NEAREST)) > 127
                    if _merge_gm.any():
                        _gm = _merge_gm
                if _gm is None and i < len(groups):
                    _gm = groups[i].get("mask")
                if _gm is None:
                    # 拿不到选区：用「本次输出 vs 参照底图」的差异区当回贴范围。
                    # 独立底图模式下参照原图（输出本来就基于原图），否则参照累积图。
                    try:
                        from PIL import ImageFilter as _IFF
                        _a = np.asarray(_im.convert("RGB"), dtype=np.float32)
                        _ref_im = base if _indep_base else cur
                        _b = np.asarray(_ref_im.convert("RGB"), dtype=np.float32)
                        _dlt = np.mean(np.abs(_a - _b), axis=2) >= 6.0
                        if _dlt.any():
                            _gm = np.asarray(
                                Image.fromarray((_dlt.astype(np.uint8) * 255), mode="L")
                                .filter(_IFF.MaxFilter(5))) > 127
                    except Exception:                      # noqa: BLE001
                        _gm = None
                _cov = _core_cov(_im)
                if best is None or _cov > best[0]:
                    best = (_cov, _im, d, _gm)
                if _cov >= 0.35 or _attempt == 1:
                    break
                sys.stderr.write(
                    f"  [分组串行] 第 {i + 1} 组选区覆盖率仅 {_cov:.0%}（看起来没画），"
                    f"重跑一次\n")
            if best is None:
                fails += 1
                missing.append(name)
                sys.stderr.write(
                    f"  [分组串行] 第 {i + 1} 组两次均失败：{_err}\n")
                steps.append({"group": i, "name": name, "ok": False,
                              "error": str(_err)})
                continue
            _cov, im, d, gm = best
            if gm is None:
                # 连差异区都推不出来：宁可整张回贴累积底图，也不拿模型整图覆盖。
                sys.stderr.write(
                    f"  [分组串行] 第 {i + 1} 组无 mask 且无法推断差异区，沿用累积底图\n")
                steps.append({"group": i, "name": name, "ok": False,
                              "error": "无选区且无差异", "cov": round(_cov, 3)})
                continue
            cur = self._keep_outside(im, cur, gm)
            # 2026-12-09 颜色校正（鞋头颜色错误）：串行每组回贴后，把本组
            # 核心选区内的色度拉向该组 swatch 主色，保留纹理/光影，不越界。
            if req.get("intent_color_lock", True) is not False:
                try:
                    _sw_i = self._decode_image(rg.get("fabric") or "")
                    if _sw_i is not None and groups[i].get("mask") is not None:
                        cur = intent_fabric.correct_region_color(
                            cur, base, groups[i]["mask"],
                            intent_fabric.mean_swatch_rgb(_sw_i),
                            strength=float(req.get("intent_color_lock_strength", 0.85)))
                except Exception:                       # noqa: BLE001
                    pass
            last_ok = d
            step = {"group": i, "name": name, "ok": True,
                    "cov": round(_cov, 3),
                    "wall_s": round(time.time() - t1, 1),
                    "uncovered_rate": (d.get("gen") or {}).get("uncovered_rate"),
                    "uncovered_tries": (d.get("gen") or {}).get("uncovered_tries")}
            steps.append(step)
            sys.stderr.write(
                f"  [分组串行] 第 {i + 1} 组完成 {step['wall_s']}s"
                f"（选区覆盖率 {_cov:.0%}，漏画 {step['uncovered_rate']}）\n")

        # ── 选区账本兜底（2026-12-09）──────────────────────────────────────
        # 逐组核对「成品相对整单原始底图」的变化率。任何一组整块没被改过，
        # 说明这轮模型没吃下这个选区 —— 能确定这块料的主色时按主色补足，
        # 确定不了（材质页只送文字规格、没有面料像素）就如实报缺，绝不拿
        # 一个猜出来的灰色/粉色方块糊上去（那是"颜色不对"的直接来源）。
        _ledger = []
        _floor_s = float(req.get("intent_force_min_cov", 0.85))
        _force_s = req.get("intent_force_region", True) is not False
        for i, rg in enumerate(raw_groups):
            _lm, _la, _ = _group_mask(base, groups[i]) if i < len(groups) else (None, 0, ())
            _lname = rg.get("name") or f"group{i + 1}"
            if _lm is None or not _la:
                _ledger.append({"group": i, "name": _lname, "area": 0,
                                "cov": 0.0, "state": "空选区"})
                continue
            _lcur = np.asarray(cur.convert("RGB"), dtype=np.float32)
            _ldd = np.mean(np.abs(_lcur - _origin_arr), axis=2)
            _lcv = float(np.sum((_ldd >= 6.0) & _lm)) / float(_la)
            _state = "ok"
            if _lcv < _floor_s and _force_s:
                _lsw = None
                try:
                    _lsi = self._decode_image(rg.get("fabric") or "")
                    if _lsi is not None:
                        _lsw = intent_fabric.mean_swatch_rgb(_lsi)
                except Exception:                          # noqa: BLE001
                    _lsw = None
                if _lsw is None:
                    _state = "缺料(无小样可补)"
                    if _lcv < 0.5:
                        missing.append(_lname)
                else:
                    _lneed = (_ldd < 6.0) & _lm
                    cur = intent_fabric.fill_uncovered_color(
                        cur, base, _lneed, _lsw,
                        strength=float(req.get("intent_force_strength", 0.95)),
                        smooth_lum=5.0)
                    _lcur2 = np.asarray(cur.convert("RGB"), dtype=np.float32)
                    _ldd2 = np.mean(np.abs(_lcur2 - _origin_arr), axis=2)
                    _lcv2 = float(np.sum((_ldd2 >= 6.0) & _lm)) / float(_la)
                    _state = f"补足 {_lcv:.0%}→{_lcv2:.0%}"
                    _lcv = _lcv2
                    if _lcv2 < 0.5:
                        missing.append(_lname)
            _ledger.append({"group": i, "name": _lname, "area": int(_la),
                            "cov": round(_lcv, 3), "state": _state})

        ok_n = sum(1 for s in steps if s.get("ok"))
        log_gen_request("SERIAL_DONE", t0, {
            "groups": len(raw_groups), "ok": ok_n, "fails": fails,
            "wall_s": round(time.time() - t0, 1),
            "ledger": [f"{d['name']}={d['cov']:.0%}/{d['state']}" for d in _ledger]})
        if last_ok is None:
            return self._json({
                "ok": False, "code": 9010,
                "msg": f"分组串行全部失败（{fails}/{len(raw_groups)} 组）",
                "serial": steps,
            }, 502)
        out = dict(last_ok)
        # 成品必须是「各组累积合成」的 cur，不能回传最后一组的原始响应——
        # 那只是「最后一组 + 原始底图」，会把前面各组的结果丢掉。
        out["image"] = self._b64png(cur)
        # 串行没有「单一的 AI 原图」，image_raw 也回传累积结果，
        # 否则前端拿到的对比图会缺掉前面各组。
        out["image_raw"] = self._b64png(cur)
        out["ms"] = round((time.time() - t0) * 1000)
        out["serial"] = steps
        out["region_ledger"] = _ledger
        out["serial_mode"] = True
        out["groups_total"] = len(raw_groups)
        out["groups_ok"] = ok_n
        # 如实告知哪几个选区没生成 —— 前端据此提示用户，不再"静默成功"。
        out["missing_groups"] = missing
        if fails:
            out["serial_warning"] = (
                f"{fails} 组未生成（{'、'.join(missing)}），成品只含成功的 {ok_n} 组")
        return self._json(out)

    def _generate_intent_two_image(self, base: Image.Image, groups: list,
                                   req: dict, t0: float, mat_type: str = "fur"):
        """2026-12-07 立体质感专用链路：严格 2 图（图1 原鞋 + 图2 swatch）。
        mat_type: "fur" 用毛绒 pile prompt；"knit" 用针织提花 prompt（尺度纪律/刺绣存活）。

        实测依据（reports/model_diff_probe/）：同一张 NUOSMIQ 德训鞋 + 同一块银灰长毛，
        NARWHAL 直连 2 图时能画出单根毛丝/暗缝/边缘飞毛；走 weight_direct 的 4 图
        （原鞋 + 锚点 + swatch + mask）时退化成平面贴图。差别只在参考图数量——
        锚点图和 mask 是二维平面图，模型会把它们当作「照着铺的图案」。
        这与用户 Lovart 报告的接口形态一致（reference_image_urls 有序 2 项）。

        因此本链路：送模型只有 2 张图；区域靠 prompt 里的部件名 + 通用锁定清单约束；
        出片后按原选区 _hard_freeze_outside 回贴，保住鞋带/鞋底/背景等选区外像素。
        只服务「意图模式 + 毛绒 + 单组」；其余场景仍走原 weight_direct，行为不变。
        """
        import numpy as np

        W, H = base.size
        cfg = gen_api.load_config(req.get("gen_config"))
        quality = str(req.get("quality") or GEN_QUALITY).lower()
        is_native = cfg.get("provider") in ("narwhal", "local")
        if is_native:
            model = "NARWHAL"
        else:
            model = req.get("model") or _resolve_model(GEN_MODEL, quality)
        size_is_native = {"1k": "1K", "2k": "2K", "4k": "4K"}

        fab = self._decode_image(groups[0].get("fabric") or "")
        if fab is None:
            return self._json({"ok": False, "msg": "缺少面料图"}, 400)

        # 2026-12-07 分类策略：two_image_template 可指定 fur/knit；auto 沿用识别类型。
        # 这样新增一类（如 suede 改成 2 图）也能选模板，不必改代码。
        _pol = fabric_gen_policy.resolve(
            mat_type, fabric_gen_policy.load()) if fabric_gen_policy.load().get("enabled") else {}
        _tpl_choice = str(_pol.get("two_image_template") or "auto").lower()
        if _tpl_choice not in ("auto", "fur", "knit"):
            _tpl_choice = "auto"
        _tpl_type = mat_type if _tpl_choice == "auto" else _tpl_choice
        if mat_type == "knit" and _tpl_choice == "auto":
            _tpl_type = "knit"
        # 2026-12-07 分类预埋提示词：优先用「该类配置的 two_image_prompt 全文」，
        # 没配置才回退到按 fur/knit 二选一的内置模板（下方两行务必保留：
        # test_intent_prompt.py 锁定了这两行的接线）。
        _cat_prompt_on = req.get("category_prompt") is not False
        _custom2 = str(_pol.get("two_image_prompt") or "").strip() if _cat_prompt_on else ""
        if _custom2:
            prompt = _custom2
            sys.stderr.write(f"  [分类提示词] 2图分类={mat_type} 模板长度={len(prompt)}\n")
        elif _tpl_type == "knit":
            prompt = INTENT_TWO_IMAGE_KNIT_PROMPT
        else:
            prompt = INTENT_TWO_IMAGE_FUR_PROMPT
        # 2026-12-10 16:3x 用户②：2 图链路也把“选区必须生成完整”放在最前面。
        prompt = _COVERAGE_PRIORITY_PROMPT + prompt
        # 2026-12-07 针织方向修正：用户要的是「面料款式一致性」——图2 那块布原样铺上去，
        # 结构/针脚形态/双色对比/比例都不许变，不是用一个根数去「重新设计」花纹。
        # 原先的 intent_knit_dense（把 5-8 改成 18-24、罗纹改粗）本质是在改款式，已废弃。
        # 现在的 prompt 本身已改为「FABRIC FIDELITY / 同一块布」，无需数值校准。
        #
        # 2026-12-08 新增：two_image 链路之前完全没把用户的 scale/rot/brightness/opacity
        # 数值写进 prompt——fur/knit 单组直连时模型完全凭主观脑补尺度，导致用户把皮草
        # 放大 3x 生成效果还是默认大小。这里补一组显式数值指令，和 intent_v3 里的
        # [EXACT GEOMETRY] 段对齐。
        _g = groups[0]
        _ps = _g.get("pattern_spec") or {}
        _scale = float(_ps.get("scale", _g.get("scale", 1.0)) or 1.0)
        _rot = float(_ps.get("rot", _g.get("rot", 0.0)) or 0.0)
        _br = float(_ps.get("bright", _g.get("bright", 1.0)) or 1.0)
        _op = float(_ps.get("opacity", _g.get("opacity", 1.0)) or 1.0)
        _mode = str(_g.get("tile_mode") or _ps.get("tile_mode") or "repeat").lower()
        _geo_lines = []
        if _mode != "single":
            _geo_lines.append(
                f"FABRIC SCALE = x{_scale:.2f} relative to swatch Figure 2's own pixels — "
                f"fur strand thickness / knit stitch size MUST match this exact scale; "
                f"DO NOT rescale to a 'typical' fur or knit size you prefer. "
                f"If scale is x{_scale:.2f}, each hair/stitch should be {_scale:.2f}x "
                f"the swatch hair/stitch size.")
        else:
            _geo_lines.append(
                "FABRIC SCALE = keep swatch Figure 2's motif at natural size on the panel (single placement).")
        if abs(_rot) > 0.5:
            _geo_lines.append(f"FABRIC ROTATION = {_rot:+.1f}° clockwise from swatch orientation — match EXACTLY.")
        if _geo_lines:
            prompt += "\n\n[EXACT GEOMETRY — follow these NUMBERS literally]\n" + "\n".join(_geo_lines)

        extra = (req.get("prompt_extra") or "").strip()
        if extra:
            prompt += "\n\n" + extra

        t_gen = time.time()
        try:
            out, info = gen_api.generate(
                [base.copy(), fab.copy()], prompt, cfg,
                model=model, timeout=300, retry=1,
                image_size=(size_is_native.get(quality) if is_native else None),
                total_timeout=GEN_BUDGET,
                aspect_ratio=aspect_for_size(base.size))
        except Exception as e:  # noqa: BLE001
            log_gen_error("intent_two_image", e, {"groups": len(groups)})
            return self._json({"ok": False, "msg": f"生图失败: {type(e).__name__}: {e}"}, 502)

        out = fit_output_to_aspect(out, base.size)
        _intent_raw = out.copy()
        # 回贴策略：选区外原则上一像素不改，但**放行背景侧的飞毛**。
        # 长毛的立体感很大程度来自越出鞋面轮廓的独立毛丝；若严格按原 mask 回贴，
        # 这些毛会被整根裁掉（实测 raw 有飞毛、final 变齐整）。
        # 做法：原选区膨胀 flyaway_px，但只取「原图剪影之外」的部分 —— 背景是白的，
        # 放几根毛不影响；鞋底/鞋带/白后跟等前景像素仍在剪影内，保持原样。
        # 严格回贴，不放行越界飞毛。三种放行方案实测全部翻车：
        #   ① 结构剪影判背景 → 灰边描边 + 蓝鞋带/魔贴串毛
        #   ② 原图纯白阈值(≥245) → 白毛贴白底形成白边，鞋带被 AI 改动
        #   ③ ②再排除 AI 纯白像素 → 切出硬边，鞋面出现大块白毛斑（成片被毁）
        # 结论：飞毛必须在模型出图阶段解决，不能靠回贴放行——放行区里的 AI 像素
        # 不可控。保住干净成片优先于几根越界毛丝。需要尝试时显式传 intent_flyaway_px。
        # 优先 req 显式值；否则读动态 flyaway_px_for_group（= policy_flyaway × breach × scale）；
        # 都没有则 0。用户把皮草放大 3x 时，飞毛也应该放大 3x。
        _fly_user = req.get("intent_flyaway_px")
        if _fly_user is not None:
            flyaway = _fly_user
        else:
            flyaway = fabric_gen_policy.flyaway_px_for_group(
                groups[0], fabric_gen_policy.load(), user_override=_fly_user)
            if flyaway <= 0:
                flyaway = _pol.get("flyaway_px", 0)
        try:
            flyaway = max(0, min(40, int(flyaway)))  # 上限提到 40，支持大 scale
        except (TypeError, ValueError):
            flyaway = 0
        if flyaway > 0:
            try:
                from PIL import ImageFilter
                _gm, _ga, _bb = _group_mask(base, groups[0])
                if _gm is not None and _gm.any():
                    _dil = Image.fromarray((_gm * 255).astype("uint8")).filter(
                        ImageFilter.MaxFilter(2 * flyaway + 1))
                    _dil_arr = np.asarray(_dil) > 127
                    # 真背景 = 原图上接近纯白的像素。白底电商图背景恒为 255，
                    # 部件（含白后跟 ~219、蓝鞋面 ~174、鞋底 ~85）全部排除，
                    # 因此不会再把剪影灰边、鞋带、魔术贴误判成可放行区。
                    _base_arr = np.asarray(base.convert("RGB"))
                    _bg_side = (_base_arr.min(axis=2) >= 245)
                    # 膨胀区 ∩ 真背景 = 候选飞毛区；再排除 AI 画出的纯白像素——
                    # 白毛贴在纯白底上只会形成不自然的白边伪影，灰毛才是可见飞毛。
                    _raw_arr = np.asarray(_intent_raw.convert("RGB"))
                    _fur_is_not_white = (_raw_arr.min(axis=2) < 240)
                    _allow = _dil_arr & _bg_side & _fur_is_not_white
                    _freeze_mask = (_gm | _allow)
                    # feather=0：飞毛正好落在 mask 最外圈，若有羽化会被 50% 原图
                    # 混合冲淡甚至抹掉。选区内部本来就有 AI 过渡，不需要额外羽化。
                    out = _hard_freeze_outside(
                        out, base, groups, feather=0, mask_override=_freeze_mask)
                else:
                    out = _hard_freeze_outside(out, base, groups, feather=2)
            except Exception as e:  # noqa: BLE001
                sys.stderr.write(f"  [飞毛回贴] 失败，退回严格回贴: {e}\n")
                out = _hard_freeze_outside(out, base, groups, feather=2)
        else:
            out = _hard_freeze_outside(out, base, groups, feather=2)
        if out.size != (W, H):
            out = out.resize((W, H), Image.LANCZOS)

        # 供「强制保障」与「region_mask 回传」共用的原始核心选区
        from PIL import ImageFilter
        _gm0, _ga0, _bb0 = _group_mask(base, groups[0])

        # 2026-12-09 颜色校正（鞋头颜色错误）：2 图链路同样把选区内已生成
        # 像素的色度拉向 swatch 主色，保留生成图明度/纹理，严格限于核心 mask。
        if req.get("intent_color_lock", True) is not False and _gm0 is not None:
            out = intent_fabric.correct_region_color(
                out, base, _gm0, intent_fabric.mean_swatch_rgb(fab),
                strength=float(req.get("intent_color_lock_strength", 0.85)))

        # ── 2026-12-09「选区强制生成」：2 图直连链路同样硬保证 ─────────────
        # 这条链路以前完全没有漏画检测：模型若整块没改，成品就是原图，
        # 用户看到的就是「选区编辑好了、成品里却没生成」。
        # 这里逐组核验核心选区覆盖率，不达标就强制补上该组面料
        # （swatch 主色 + 原图光影，零纹理平铺、不留硬边）。
        if req.get("intent_force_region", True) is not False:
            try:
                _base_arr2 = np.asarray(base.convert("RGB"), dtype=np.float32)
                _floor2 = float(req.get("intent_force_min_cov", 0.85))
                _sw2 = intent_fabric.mean_swatch_rgb(fab)
                _rep2 = []
                for _gi2, _g2 in enumerate(groups):
                    _m2, _, _ = _group_mask(base, _g2)
                    if _m2 is None or not np.any(_m2):
                        _rep2.append(f"R{_gi2 + 1}:选区为空")
                        continue
                    _ar2 = int(_m2.sum())
                    _cur2 = np.asarray(out.convert("RGB"), dtype=np.float32)
                    _md2 = np.mean(np.abs(_cur2 - _base_arr2), axis=2)
                    _cv2 = float(np.sum((_md2 >= 6.0) & _m2)) / float(_ar2)
                    if _cv2 >= _floor2:
                        _rep2.append(f"R{_gi2 + 1}:{_cv2:.0%}")
                        continue
                    _need2 = (_md2 < 6.0) & _m2
                    out = intent_fabric.fill_uncovered_color(
                        out, base, _need2, _sw2,
                        strength=float(req.get("intent_force_strength", 0.95)))
                    _cur2 = np.asarray(out.convert("RGB"), dtype=np.float32)
                    _md2 = np.mean(np.abs(_cur2 - _base_arr2), axis=2)
                    _cv3 = float(np.sum((_md2 >= 6.0) & _m2)) / float(_ar2)
                    _rep2.append(f"R{_gi2 + 1}:{_cv2:.0%}→{_cv3:.0%}(强制补)")
                sys.stderr.write(
                    "  [2图链路] 选区强制保障 " + " | ".join(_rep2) + "\n")
            except Exception as _fe2:                 # noqa: BLE001
                sys.stderr.write(
                    f"  [2图链路] 强制保障跳过: {type(_fe2).__name__}: {_fe2}\n")

        # ── 2026-12-09 需求②：缝线 / 结构明暗回注（2 图链路同上）────────────
        if req.get("intent_seam_guard", True) is not False:
            try:
                _ba2 = np.asarray(base.convert("RGB"), dtype=np.float32)
                _ca2 = np.asarray(out.convert("RGB"), dtype=np.float32)
                _ch2 = np.mean(np.abs(_ca2 - _ba2), axis=2) >= 3.0
                if _ch2.any():
                    _ss2, _sd2 = _seam_profile(
                        [mat_type], float(req.get("intent_seam_strength", 0.8)))
                    if _ss2 > 0:
                        out = _seam_structure_guard(
                            out, base, _ch2, strength=_ss2, min_depth=_sd2)
            except Exception as _sg2:                 # noqa: BLE001
                sys.stderr.write(
                    f"  [2图链路] 缝线回注跳过: {type(_sg2).__name__}: {_sg2}\n")

        log_gen_request("INTENT2IMG-" + mat_type.upper(), t0, {
            "size": list(base.size), "groups": len(groups),
            "model": model, "n_images": 2, "mat_type": mat_type,
            "gen_ms": round((time.time() - t_gen) * 1000),
        })
        return self._json({
            "ok": True,
            "image": self._b64png(out),
            "image_raw": self._b64png(_intent_raw),
            "prompt": prompt,
            "regions": groups[0].get("name") or "material",
            "ms": round((time.time() - t0) * 1000),
            "gen": {"provider": info.get("provider"), "model": model,
                    "size": list(out.size), "elapsed_s": info.get("elapsed_s"),
                    "upstream": info.get("upstream")},
            "pipeline": "intent_two_image",
            "mat_type": mat_type,
            # 2026-12-09 修复（选区范围）：回传「用户核心 + 小 pad」的选区，
            # 而不是按 base_pad_px 大膨胀的 mask —— 大膨胀让 serial 回贴时
            # 把 AI 溢出到未编辑区域的像素也贴进成品（用户说"范围超过编辑"）。
            # 飞毛由 soft-alpha 单独处理，不靠这里放开边界。
            "region_mask": self._b64png(Image.fromarray(
                (mask_ops.expand_soft_mask(
                    _gm0,
                    expand_px=int(max(0, min(16, int(req.get("intent_paste_pad", 3))))),
                    feather_px=4) * 255).astype(np.uint8), mode="L"))
            if _gm0 is not None else None,
        })

    def _generate_intent_v3(self, base: Image.Image, groups: list,
                            req: dict, t0: float):
        """2026-12-07 intent_v3：3 图高亮链路（单组）/ 4 图双组 / 3+ 组串行接力。

        与 intent_two_image 的差别：多送一张「原鞋 + 半透明纯色高亮选区图」当位置指示，
        换回选区控制力；因为高亮图叠在原鞋副本上（保留 3D 曲面/缝线/遮挡），不带任何
        二维面料纹理，理论上不会触发「照抄平面贴图」的退化。此假设待 A/B 验证。

        后处理只保留三道纯边界工序（保护区挖洞 / 边缘引导硬回贴 / 遮挡回贴），
        bake_fabric_relief、_texture_fidelity_pass、_pbr_texture_pass、
        _match_region_acutance、_quality_guard、_fill_uncovered、_fade_color_ring
        在 v3 分支里一律不参与——「画材质」这件事完全交还给模型。
        """
        W, H = base.size
        cfg = gen_api.load_config(req.get("gen_config"))
        quality = str(req.get("quality") or GEN_QUALITY).lower()
        is_native = cfg.get("provider") in ("narwhal", "local")
        model = "NARWHAL" if is_native else (
            req.get("model") or _resolve_model(GEN_MODEL, quality))
        size_is_native = {"1k": "1K", "2k": "2K", "4k": "4K"}
        alpha = float(req.get("intent_highlight_alpha") or 0.28)
        base_bytes = self._image_bytes(base)

        # 保护区：上游材质分割的 lace/trim/lining 类别（真实标注，不靠猜）
        protect_mask = None
        # 鞋底屏障：outsole/midsole/hardware —— 膨胀可以延伸出鞋面选区，
        # 但绝不能糊到中底/大底/鞋扣（用户 2026-12-09 实测：灰毛压到米白中底）。
        # 与 protect_mask 分开：protect 只管"款式结构"，sole_barrier 只管"鞋底"。
        sole_barrier = None
        try:
            _mats = structure_expand.fetch_material_masks(base_bytes, (W, H))
            _pm = np.zeros((H, W), dtype=bool)
            for _k in ("lace", "trim", "lining"):
                _m = (_mats or {}).get(_k)
                if _m is not None:
                    _pm |= np.asarray(_m).astype(bool)
            if _pm.any():
                protect_mask = _pm
            _sm = np.zeros((H, W), dtype=bool)
            for _k in ("outsole", "midsole", "hardware"):
                _m = (_mats or {}).get(_k)
                if _m is not None:
                    _sm |= np.asarray(_m).astype(bool)
            if _sm.any():
                sole_barrier = _sm
        except Exception as e:  # noqa: BLE001
            sys.stderr.write(f"  [intent_v3] 保护区类别不可用，退回 occluder: {e}\n")

        # 2026-12-10 13:5x 用户：预览里白色网布鞋头/侧面网眼/领口网布保持原样，
        # 但成品把整块网布也画成了条纹（鞋头还放射状铺开）。根因：结构精炼把
        # mesh 当可覆盖材质放行，模型顺势越过选区。这里在本批不是「网布目标」时
        # 单独保存 mesh 结构，生成最后硬贴回原图，保证与前端预览一致。
        _mesh_protect_mask = None
        try:
            _mesh_target = any(
                ("mesh" in str(g.get("mat_name") or "").lower())
                or ("mesh" in str(g.get("pbr_pack") or "").lower())
                or ("网" in str(g.get("mat_name") or ""))
                or (not str(g.get("mat_name") or "").strip()
                    and str(g.get("_struct_kind") or "") == "mesh")
                for g in (groups or []))
            if not _mesh_target:
                _mm = (_mats or {}).get("mesh")
                if _mm is not None and np.asarray(_mm).any():
                    _mesh_protect_mask = np.asarray(_mm).astype(bool)
        except Exception:                       # noqa: BLE001
            _mesh_protect_mask = None

        # 2026-12-09 鞋底屏障软化量：膨胀允许侵入鞋底**上沿**这一圈，再往里才挖掉。
        # 用户实测（成品 13:40 截图）：长毛在鞋底边缘被齐刷刷切成一条直线，只有
        # 鞋头/鞋跟因为鞋底 mask 有缺口才延伸出去 —— 这不是「该不该盖鞋底」的问题，
        # 是硬削造成的假直线。留 _sole_allow px 让毛丝自然垂落到中底上沿。
        _sole_allow = int(max(6, min(14, round(min(W, H) * 0.010))))

        # 2026-12-10 真实背景量测（整单一次，送 AI 与回贴两处共用）：
        # 固定亮度阈值在这批棚拍白底上全部失准 —— 实测白底 240，旧回贴口径
        # `_c_l < 244` 把白底判成"可贴"，旧剪影口径 `亮度<245` 把白底算进剪影，
        # 两个方向一起错，成品就在鞋子轮廓外长出一坨毛（用户 10:53 成品圈出的
        # 后跟/领口/鞋头三处）。改用 floodfill+平坦度量「连着画框、又平又亮」的
        # 真背景；深底/场景图返回 None → 不启用该约束，行为与旧口径一致。
        _bg_true = _flat_border_background(base)
        if _bg_true is not None:
            sys.stderr.write(
                f"  [intent_v3] 真实背景量测 {int(_bg_true.sum())}px"
                f"（floodfill 连画框+平坦+亮），膨胀/回贴按此约束白底\n")

        # occluder 兜底：类别 mask 缺失时，至少用亮度启发式挡住鞋带/扣件
        occl = None
        try:
            occl = structure_expand.occluder_mask(base_bytes, groups, (W, H))
        except Exception:  # noqa: BLE001
            occl = None

        seg_parts = req.get("seg_parts") or None
        areas = []
        for g in groups:
            _gm0, _a0, _bb0 = _group_mask(base, g)
            areas.append(int(_a0 or 0))

        # ── 2026-12-09 编织类逐组判定（先算，供分批与后续各处共用）──────────
        # 用户要求：编织面料走**单独**的生图规则（只给选区+面料+调整数值+PBR，
        # 不限制模型发挥），且「只有编织面料单独规则，其他面料之间互不影响」。
        # 判定来源（自动）：面料库/数据库条目的 braid 字段 → 名字/分类关键词
        # （新录入「xx编织」/草编/藤编自动命中）→ 都没有则按普通材质处理。
        _braid_all = [intent_fabric.group_is_braid(g) for g in groups]
        if any(_braid_all):
            sys.stderr.write(
                "  [intent_v3] 编织类判定 "
                + " ".join(f"R{i + 1}={'编织' if b else '普通'}"
                           for i, b in enumerate(_braid_all))
                + "\n")

        # 分组：<=2 组同出（单组 3 图 / 双组 4 图）；>=3 组按面积降序串行接力。
        # 双组同出是 4 图形态（实测退化风险最高的区间），intent_v3_dual=false
        # 可强制拆成两次 3 图串行，用于 A/B 验证。
        # 2026-12-09 15:37：编织链路 = 物理描述 + PBR 图 + 无外扩/无屏障 + 普通回贴；
        # 普通材质链路不变。两者混选时强制拆开，避免 prompt/掩膜互相污染。
        # 单个编织选区不走层级排序（用户 15:37 定），2 个及以上才按层级顺序。
        _single_braid = len(groups) == 1 and bool(_braid_all) and bool(_braid_all[0])
        _mixed_braid = len(groups) > 1 and any(_braid_all) and not all(_braid_all)
        _isolate_braid = req.get("intent_braid_isolate", True) is not False
        # 2026-12-09 用户要求「优先生成编织，次选常规」；14:54 追加：
        # **毛草排最后**（见下方 LAYER_* 层级表），同类内部仍按面积从大到小。
        # 编织先跑：它要放开结构/膨胀、回贴面更大，先落地后，常规组在「已含编织」
        # 的底图上局部精修，不会把编织区重新和解一遍。
        # 毛草最后跑：毛是物理上最上层的材质，最后画才能在「已有相邻面料」的底图上
        # 把毛丝压到接缝/鞋体边缘上；否则后画的那块会把毛的边界切出一条直线
        # （用户 14:53 投诉的「边界还是存在裁切」就是这么来的）。
        # 顺序统一走 material_layer_rank（与多组串行 _generate_serial 同一口径）。
        # 2026-12-09 17:40 用户重定层级（编织除外）：
        #   编织 0 → 平面薄料(麂皮/布纹/牛仔/针织) 1 → 网格 2 →
        #   皮革/羊羔绒 3 → 带毛的 4（最上层，必须最后画），同层按面积降序。
        _rank = [material_layer_rank(g) for g in groups]
        _fur_all = [r >= LAYER_FUR for r in _rank]
        if _single_braid:
            _batch_order = [0]             # 单编织选区：直接单次生成，不做层级调度
        else:
            _batch_order = sorted(
                range(len(groups)),
                key=lambda i: (_rank[i], -float(areas[i] or 0)))
        _braid_order = _batch_order        # 兼容旧变量名（下面日志/批次都用它）
        if any(_fur_all):
            sys.stderr.write(
                "  [intent_v3] 毛草置后（最上层）"
                + " ".join(f"R{i + 1}={'毛草' if _fur_all[i] else '非毛草'}"
                           for i in range(len(groups))) + "\n")
        if _mixed_braid and _isolate_braid:
            batches = [[i] for i in _batch_order]
            sys.stderr.write(
                f"  [intent_v3] 编织与普通材质混选 → 强制串行 {len(batches)} 次调用"
                f"（编织优先、毛草最后，顺序 {_batch_order}；"
                f"编织组只走编织规则，其他组规则不变）\n")
        elif len(groups) <= 2 and req.get("intent_v3_dual", True) is not False:
            batches = [list(range(len(groups)))]
        elif multi_once_enabled(req, groups):
            # 同标签多选区：一次同步出图（模型协调同材质跨区一致性，无串味风险）。
            # 不同面料标签 → multi_once_enabled=False → 落到下面逐组串行。
            batches = [list(range(len(groups)))]
            sys.stderr.write(
                f"  [intent_v3] 同标签多选区同步生成 → 一次调用渲染 {len(groups)} 组"
                f"（不串行，顺序 {list(range(len(groups)))}）\n")
        else:
            batches = [[i] for i in _batch_order]

        # 2026-12-09 膨胀策略（按用户最终澄清重写）：
        #   · 膨胀**允许延伸出选区/鞋面轮廓**（毛丝外溢是用户要的效果）
        #   · 但不得糊到中底/大底/鞋扣（sole_barrier）—— 解决"鞋面影响鞋底"
        #   · 也不得侵入其他组核心选区（sibling barrier）—— 解决"选区被覆盖"
        #   · 可覆盖款式结构（鞋带/缝线/内衬）—— 不挖 protect 保护带
        # 开关：intent_release_region=false → 退回完全受约束（挖保护带）；
        #       intent_sil_guard=true → 额外锁死在鞋面剪影内（默认关）
        _release_region = req.get("intent_release_region", True) is not False
        # 组间互斥屏障：串行子调用从 req 带回其他组核心选区；非串行在批内用 groups 动态算
        _sibling_barrier = None
        for _su in (req.get("_sibling_masks") or []):
            _sm = self._decode_image(_su)
            if _sm is not None:
                _sb = np.asarray(_sm.convert("L")) > 127
                _sibling_barrier = _sb if _sibling_barrier is None else (_sibling_barrier | _sb)
        cur = base.copy()
        region_last = None
        _cur_before_merge = base.copy()   # 本批合并前的累积图（多批时作为"选区外"底图）
        _ring_last, _fea_last = 0, 0
        _barrier_last = None   # 本批实际生效的屏障（含软化后的鞋底），回贴衰减共用
        last_prompt, legend_last, n_calls, types_last = "", [], 0, []
        raw_last = None
        for batch in batches:
            b_groups = [groups[i] for i in batch]
            b_masks, b_swatches, b_rgbs, b_types, b_parts = [], [], [], [], []
            b_swatches_raw = []   # 烘焙前原图：只给「条带周期」测量用（见 9824 注释）
            b_braid = []  # 2026-12-09：逐组记录是否编织交叉面料（走极简 prompt）
            b_baked_flags = []   # 2026-12-09 15:23：非编织且参考图已烘焙 → 数值文案 1:1
            # 2026-12-09：单独保存「用户原始核心选区」用于漏画检测。
            # b_masks 是膨胀后的（面积可达核心 5x），若拿它当漏画率分母，
            # 模型只画核心、膨胀外圈保持原图 → 漏画率虚高到 80% → 每次都误触发重试。
            b_core_masks = []
            b_rings, b_feas = [], []    # 每组实际的膨胀 ring / 羽化 fea（回贴 alpha 逐组算）
            b_geo_specs = []           # 每组的几何参数（scale/rot/tile_mode）
            b_breach_texts = []        # 每组的边界突破 prompt 段
            for _bi, g in enumerate(b_groups):
                _gi = batch[_bi]  # 本组在 groups 中的全局索引
                # 2026-12-09 15:37 编织链路：判定统一从 _braid_all 取，
                # 下面膨胀/羽化/屏障整段对编织组直接跳过（自由打破边界限制）。
                _this_braid = _braid_all[_gi] if _gi < len(_braid_all) else False
                b_braid.append(_this_braid)
                gm, _a, _bb = _group_mask(cur, g)
                if gm is None:
                    gm = np.zeros((H, W), dtype=bool)
                # 保存原始核心选区（膨胀前的 gm），专供漏画判定 —— 绝不能拿膨胀区判定。
                b_core_masks.append(Image.fromarray(
                    (gm.astype(np.uint8) * 255), mode="L"))
                # 材质专属 + 用户 scale 动态膨胀：
                # pad = base_pad_px × boundary_breach × clip(scale, 0.05, 6.0)
                # 用户把皮草放大 3x 时，外扩量也放大 3x，毛丝才能伸出足够多
                _pad_user = req.get("intent_v3_pad")   # 用户可选覆盖
                _pad = fabric_gen_policy.expand_pad_for_group(
                    g, fabric_gen_policy.load(), user_override_pad=_pad_user)
                # 材质启发式兜底（fallback 到 intent_fabric.resolve_material_key）
                if _pad == 0:
                    _gt_key = intent_fabric.resolve_material_key(
                        (g.get("mat_name") or ""), g.get("mat_category") or "")
                    _pad_by_mat = {
                        "fur_long": 28, "fur_short": 28, "fleece": 26,
                        "knit_rib": 22, "mesh_flyknit": 10,
                    }
                    _pad = _pad_by_mat.get(_gt_key, 16)
                _pad = max(0, min(48, int(_pad)))
                # 2026-12-09 需求①：生成范围统一「外扩一圈 + 边缘柔和羽化」——
                #   · 平台 ring = max(材质 pad, 最小一圈)：即使某材质 pad 很小时也要扩，
                #     否则模型贴着用户手画的锯齿线收边，成品边缘必然生硬、露原色毛边。
                #   · 过渡带 fea = 短边 1.2%（1024 图约 12px）余弦羽化：边界 alpha=0，
                #     向内升到 1。取代旧的 GaussianBlur(max(1.5, pad*0.25))（pad=8 时
                #     只有 2px，等于没羽化；pad=48 时又糊成一片灰雾）。
                _min_ring = int(max(4, min(10, round(min(W, H) * 0.006))))
                _ring = max(_pad, _min_ring)
                _fea = int(max(6, min(18, round(min(W, H) * 0.012))))
                # 2026-12-10 13:5x 用户：「面料缩小后毛没有这么长，那就不用强制膨胀，
                # 膨胀是给模型针对面料发挥的」。scale<1 时不再给固定 ring：
                # 送 AI 的 mask 只保留核心选区 + 4px 软边（抗锯齿），不再向外扩
                # 一圈 15~30px 去引导模型；飞毛半径在同段下方同样归零。
                # scale>=1（放大）才保留按材质/scale 计算的外扩。
                _gs_scale = 1.0
                try:
                    _gs_scale = float(fabric_gen_policy._user_scale_of(g))
                except Exception:                   # noqa: BLE001
                    _gs_scale = 1.0
                # 2026-12-10 16:3x 用户③：去除选区「外扩一圈 + 羽化」的生成范围。
                # 送 AI 的 mask 就是用户画的核心选区；不再向外扩 ring，也不做 fea
                # 羽化（FABRIC_NO_EXPAND=False 可恢复旧的外扩+羽化）。
                # 2026-12-10 17:5x 用户：毛要自由膨胀、连续，不要裁一刀又漏一点。
                # 放开逻辑：FABRIC_NO_EXPAND 仅对非毛类生效（布尔开关保留可撤回）；
                # 毛类（fur_long/fur_short/fur_stripe/fleece）无论 scale 是否 <1
                # 都保留按材质算的 ring/fea，让模型有空间把毛丝画连续。
                _is_fur_gen = any(
                    k in ((g.get("mat_name") or "") + " " + (g.get("mat_category") or ""))
                    for k in ("毛", "皮草", "绒", "fur", "fleece"))
                if FABRIC_NO_EXPAND and not _is_fur_gen:
                    _ring, _fea = 0, 0
                elif _gs_scale < 1.0 and not _is_fur_gen:
                    _ring = 0
                    _fea = min(_fea, 4)
                if _this_braid:
                    # 编织不外扩不羽化（15:37 定），日志也如实报 0
                    _ring, _fea = 0, 0
                _ring_last, _fea_last = _ring, _fea
                b_rings.append(_ring)
                b_feas.append(_fea)
                # 2026-12-09 15:37 用户定：编织组**不外扩、不羽化、不加任何屏障**，
                # 让编织自由打破边界限制（可压缝线、可越到相邻面板/鞋底）。
                # 这里保持 gm = 用户画的核心选区原样，下面整段膨胀/羽化/屏障只给普通材质。
                if gm.any() and not _this_braid:
                    gm_bool_core = gm.copy()   # 原始选区核心：屏障绝不削它
                    # 一次扩到 ring+fea，再用余弦羽化把最外 fea 像素收回 0：
                    # 平台（核心 + ring）保持满覆盖，外沿连续过渡。
                    # 用可分离膨胀（先横后纵）代替 MaxFilter(2*(ring+fea)+1)：
                    # 大核时 MaxFilter 是 O(k²)，1024 图 125 核要几十秒。
                    _dil = mask_ops.dilate_bool(gm, _ring + _fea)
                    # ⓪ 2026-12-10 剪影容差裁剪：膨胀可以跨面板/跨缝线（毛丝外溢
                    #    是对的），但**画框白底上不许整片长毛** —— 只允许毛丝尖端
                    #    伸出鞋体轮廓 _sil_tol px（与 _sole_allow 同量级）。上一版
                    #    把剪影裁剪整个删掉（"膨胀可延伸出鞋面选区"），把「跨面板」
                    #    理解成了「跨到背景」，AI 被引导在白底上画毛；剪影用真实
                    #    背景取反，不能用旧「亮度<245」口径（白底 240 全算进剪影）。
                    if _bg_true is not None:
                        _sil_tol = int(max(6, min(12, round(min(W, H) * 0.010))))
                        _dil = ((_dil & mask_ops.dilate_bool(~_bg_true, _sil_tol))
                                | gm_bool_core)
                    # ① 2026-12-09 用户澄清：膨胀**可以延伸出鞋面选区**（毛丝外溢是对的）。
                    #    因此不再用 _sil 剪影把膨胀锁在鞋面内 —— 上一版加剪影是理解反了。
                    # ② 鞋底屏障：膨胀只禁止糊到中底/大底/鞋扣（sole_barrier），
                    #    其余方向（含白底）允许自由延伸。
                    # ③ 组间互斥：膨胀不得侵入其他组的核心选区。
                    #    串行时其他组由 req['_sibling_masks'] 带入；同批时从 groups 现算。
                    _sib = None
                    if _sibling_barrier is not None:
                        _sib = _sibling_barrier
                    elif len(groups) > 1:
                        for _j, _og in enumerate(groups):
                            if _j == _gi:
                                continue
                            _om, _, _ = _group_mask(base, _og)
                            if _om is not None and _om.any():
                                _sib = _om if _sib is None else (_sib | _om)
                    # 鞋底屏障：只挖「鞋底深处」，上沿 _sole_allow px 留给毛丝。
                    # erode 用补集膨胀实现（dilate_bool 是可分离的，比逐次腐蚀快）。
                    _barrier = _sib
                    if sole_barrier is not None and not _this_braid:
                        _sole_hard = ~mask_ops.dilate_bool(~sole_barrier, _sole_allow)
                        _barrier = _sole_hard if _barrier is None else (_barrier | _sole_hard)
                    # 回贴阶段用的是「整批屏障并集」：同批每组的屏障互为对方核心，
                    # 取并集后 = 全组核心 + 鞋底深处，而 core_union_bool 会把本批
                    # 所有核心强制拉回 1.0，所以不会误伤本批自己的选区。
                    _barrier_last = (_barrier if _barrier_last is None
                                     else (_barrier_last | _barrier))
                    if _barrier is not None and not _this_braid:
                        # 屏障只削「膨胀出去的部分」，原始选区核心必须完整保留，
                        # 否则用户自己选在屏障上的像素会被挖掉 → 「选区没生成完整」。
                        _dil = (_dil & ~_barrier) | gm
                    # 可选：intent_sil_guard=true 时额外加回鞋面剪影约束（默认关，
                    # 因为用户明确要膨胀可延伸出选区；这个开关只给需要锁死的场景兜底）
                    if req.get("intent_sil_guard", False) is True:
                        _sil = np.asarray(base.convert("RGB"), dtype=np.uint8).min(axis=2) < 245
                        _dil = _dil & _sil
                    # 边缘柔和羽化：从 _dil 外沿向内 _fea 像素余弦过渡
                    # （边界 0 → 平台 1），平台 = 核心 + ring，绝不会被羽化吃掉。
                    if _dil.any():
                        gm = mask_ops.feather_alpha_inside(
                            (_dil.astype(np.uint8) * 255), _fea)
                        # 羽化会跨过屏障边界渗回鞋底/别组，收一次：
                        # 屏障区内置 0，但原始选区核心强制拉回 1（用户选的像素不能被削）。
                        if _barrier is not None:
                            gm = np.where(_barrier, 0.0, gm)
                        gm = np.where(gm_bool_core, 1.0, gm)
                # 边界突破 prompt 段（fur/knit/fleece 等）
                # 2026-12-09 编织类不追加：这段是"毛丝/线圈按 px 伸出边界"的量化
                # 约束，属于结构性限制；编织要的是「只给选区+面料+数值，其余交给模型」。
                b_breach_texts.append(
                    "" if (_this_braid or FABRIC_NO_EXPAND) else
                    fabric_gen_policy.boundary_breach_prompt_text(
                        g, fabric_gen_policy.load()))
                # gm 是 0..1 float，先 round 到 uint8 再转 PIL
                gmi = Image.fromarray(((gm * 255.0).round()).astype(np.uint8), mode="L")
                # 2026-12-09 完全放开：不挖保护带，膨胀可覆盖鞋带/缝线/内衬等款式结构。
                # 仅显式回退（intent_release_region=false）时才挖保护带。
                # 2026-12-09 15:55：编织组不加任何屏障（用户明确要求），
                # 即使显式 intent_release_region=false 回退也不挖保护带。
                if (protect_mask is not None and not _release_region
                        and not _this_braid):
                    gmi = mask_ops.carve_protected(
                        gmi,
                        Image.fromarray((protect_mask * 255).astype(np.uint8), mode="L"),
                        grow=3)
                fab = self._decode_image(g.get("fabric") or "")
                if fab is None:
                    return self._json({"ok": False, "msg": "缺少面料图"}, 400)
                b_masks.append(gmi)
                b_swatches.append(fab.convert("RGB"))
                # 2026-12-09 18:2x：**烘焙前的原始小样**另存一份。
                # b_swatches 在下面会被 _bake_swatch_geo 就地替换成「已按 scale 缩小」
                # 的图（9882 行），若再拿它去量条带周期、又乘一次 scale，
                # 就是二次缩放：实测 411px 周期 → 量到烘焙图的 41px → 再 ×0.10
                # 写成「一个循环 8px / 23 个循环」，与用户数值正好差 5 倍。
                # 「数值定死」只能乘一次，所以周期永远在原图上量。
                b_swatches_raw.append(fab.convert("RGB"))
                b_rgbs.append(intent_fabric.mean_swatch_rgb(fab))
                _nm = (g.get("mat_name") or g.get("name") or "").strip()
                _gt_key = intent_fabric.resolve_material_key(
                    (g.get("mat_name") or ""), g.get("mat_category") or "")
                b_types.append(_gt_key)
                # 2026-12-09 修复（后跟生成到鞋舌）：语义部件名是模型唯一的
                # 「这块是后跟不是鞋舌」锚点。旧代码只读 part_name（前端常常
                # 不填），导致 replace_parts 恒空、prompt 无任何位置语义。
                # 现在从 part_name / part_names / name 全部来源解析并归一化。
                _part_names = intent_fabric.resolve_group_part_names(g)
                b_parts.append({
                    "part_name": " / ".join(_part_names) if _part_names else "",
                    "name": g.get("name") or "",
                    "_unrecognized_region": bool(g.get("_unrecognized_region")),
                })
                # 几何参数收集：从 group 顶层读，兼容前端平铺和 pattern_spec 两种
                # 2026-12-09 修正（用户："数值必须定死"+"检查缩放/旋转数值对不对"）：
                # ① scale 统一夹到 clamp_geo_scale（原来这里被夹到 0.1~5.0，
                #    烘焙那边又夹到 0.35~3.0 —— 用户调 x8 时两处都悄悄改了数值）；
                # ② 前端发的是 `mode: single|repeat`，旧代码只认 `tile_mode`，
                #    于是 single 永远被当成 repeat（单图面料被要求平铺）；
                # ③ rot 存归一化角度（-180~180），prompt 才不会写 "+325.0° 顺时针"。
                _ps = g.get("pattern_spec") or {}
                _scale_raw = _ps.get("scale", g.get("scale", 1.0))
                _scale = clamp_geo_scale(_scale_raw)
                try:
                    _rot = norm_rot_deg(_ps.get("rot", g.get("rot", 0.0)))
                except (TypeError, ValueError):
                    _rot = 0.0
                _tile_mode = str(_ps.get("tile_mode")
                                 or g.get("tile_mode")
                                 or g.get("mode")
                                 or "repeat").strip().lower()
                try:
                    _scale_req = float(_scale_raw)
                except (TypeError, ValueError):
                    _scale_req = 1.0
                if abs(_scale - _scale_req) > 1e-6:
                    sys.stderr.write(
                        f"  [几何参数] R{_gi + 1} scale={_scale_req} 超出可烘焙范围 "
                        f"[{GEO_SCALE_MIN}, {GEO_SCALE_MAX}]，按 x{_scale:.2f} 生成 "
                        f"（数值与参考图已同步，不会只改一处）\n")
                b_geo_specs.append({
                    "scale": _scale,
                    "rot": _rot,
                    "tile_mode": "single" if _tile_mode == "single" else "repeat",
                    "pbr_pack": g.get("pbr_pack"),
                })
                # 2026-12-09（问题②：数值调了不生效）：把 scale/rot 烘焙进 image 2，
                # 让参考图与数值块一致。
                # 2026-12-09 编织类同样烘焙：用户要求「只给调整信息和面料信息」，
                # 那调整数值就必须真的生效；编织 prompt 里写的是"从 swatch 长出结构"，
                # 把 swatch 先按数值缩放/旋转后，结构与数值才是一致的，不会互相对抗。
                _sw_baked = False
                if abs(_scale - 1.0) > 0.02 or abs(_rot) > 0.5:
                    _baked = _bake_swatch_geo(b_swatches[-1], _scale, _rot)
                    if _baked is not b_swatches[-1]:
                        b_swatches[-1] = _baked
                        _sw_baked = True
                        sys.stderr.write(
                            f"  [几何烘焙] R{_gi + 1} 参考小样按 scale=x{_scale:.2f} "
                            f"rot={_rot:+.1f}°(顺时针为正) 预处理"
                            f"{'（编织）' if _this_braid else ''}\n")
                # 2026-12-09 15:23：图已烘焙 → prompt 数值文案改用「1:1 复刻 Figure」，
                # 避免「在已缩放图上再乘一次 scale」的二次缩放（数值改了没效果）。
                # 2026-12-09 15:55 修复：编织组也必须按真实烘焙状态标注。
                # 旧代码强制 False，但上面的 _bake_swatch_geo 对编织组同样执行了 ——
                # Figure 2 已是 x3 的图，prompt 却写「按 Figure 2 再放大 x3」= x9，
                # 直接违反用户「数值定死的必须按调整数值生成」。这里统一按实际状态写。
                b_baked_flags.append(bool(_sw_baked))

            # ── 2026-12-09 白块修复：高亮图只画细轮廓线，不做任何色块填充 ──
            # 之前 fill 用 128 灰 + alpha=0.28 + feather=max(pad) 最大40px，
            # 模糊灰度大面积溢出选区，模型照抄成截图里那排白色方块。
            # 现在 fill_alpha 默认 0（不填充），feather 只用于轮廓抗锯齿，固定小值即可。
            # 区域覆盖完全靠 b_masks 膨胀 + prompt 部件名锚定，不靠图里的色块。
            _overlay_feather = 3  # 轮廓线抗锯齿带宽，固定小值
            overlay, legend = intent_fabric.build_highlight_overlay(
                cur, b_masks, b_rgbs, alpha=alpha,
                hard_black_border_px=0, feather_edge_px=_overlay_feather,
                fill_alpha=float(req.get("intent_highlight_fill", 0.0)))
            sys.stderr.write(
                f"  [intent_v3] highlight 仅轮廓线 (contour), fill_alpha="
                f"{float(req.get('intent_highlight_fill', 0.0))}, "
                f"生成范围 外扩={_ring_last}px 羽化={_fea_last}px\n")
            scene = intent_fabric.extract_scene_zones(b_parts, seg_parts=seg_parts)

            # ── 辅助参考图构造（2026-12-08）──────────────────────────────
            # 几何参考图：用 render_local._pattern_layer 按用户精确 scale/rot/tile_mode
            # 把 fabric 图平铺到**全画布的一个小面板上**（不是贴进选区！），
            # 让模型看到"tile 多大、怎么转、循环还是单图"。
            # PBR albedo 参考图：如果 group 有 pbr_pack，从包读 albedo.png 平铺渲染，
            # 让模型看到真实纹理拓扑（颗粒方向、凹槽间距、尺度规律）。
            # 两张图都是**独立参考**，不贴进鞋面 —— 提示词里明确 "NEVER paste"。
            send_refs = []          # 额外送给模型的参考图
            ref_figs_meta = []      # 给 prompt builder 的角色声明
            # 2026-12-08 终极决定：默认关 geo_ref！
            # 原因：不管面板加什么标识（红框/文字/灰色背景），模型都会把面板的
            # 平铺图案复制/投影/贴进选区——之前多次出现蓝色方块、白色方块就是这个 bug。
            # prompt 里已经有 [EXACT GEOMETRY SCALE=xN ROTATION=N°] 显式数值指令，
            # 足够让模型按用户 scale 生成——geo_ref 反而帮倒忙。
            _use_geo_ref = req.get("intent_v3_geo_ref", False) is True
            _use_pbr_ref = req.get("intent_v3_pbr_ref", False) is True
            _all_braid = bool(b_braid) and all(b_braid)
            # 2026-12-09 15:37 用户定：编织链路**必须提供 PBR 参考图**，
            # 用来跟物理描述一起告诉 AI 面料真实的纹理拓扑/粗糙度/光影响应。
            if _all_braid:
                _use_pbr_ref = True
            # 2026-12-08 新增：参考图数量上限控制。
            # 模型最多接收约 12 张图（含原图/小样/高亮 mask），多选区时每组都送
            # geo_ref + pbr_ref 会超。按组数动态分配上限，砍低优先级的。
            _max_refs = fabric_gen_policy.max_send_refs_for(len(batch))
            _total_refs_budget = _max_refs
            # 构造策略：先 geo_ref（定位关键），再 pbr_ref（细节补充）；
            # 超限时砍末尾的 pbr_ref，保证 geo_ref 优先。
            _pending_refs = []      # [(geo_or_pbr, gi, baked_swatch, gs)]
            if _all_braid:
                # 编织：PBR 图排最前（预算截断时也保它），没有 pack 就由 swatch 兜底
                for _gi, (_fab, _gs, _mk) in enumerate(zip(b_swatches, b_geo_specs, b_types)):
                    _pending_refs.append(("pbr", _gi, _fab, _gs))
                    if _use_geo_ref:
                        _pending_refs.append(("geo", _gi, _fab, _gs))
            else:
                # 普通材质：保持原顺序 geo 优先（其他面料链路零改动）
                for _gi, (_fab, _gs, _mk) in enumerate(zip(b_swatches, b_geo_specs, b_types)):
                    if _use_geo_ref:
                        _pending_refs.append(("geo", _gi, _fab, _gs))
                    _ti = str(b_types[_gi]) if _gi < len(b_types) else ""
                    _skip_pbr_pile = (NATURAL_FABRIC_GEN
                                      and ("fur" in _ti or "stripe" in _ti))
                    if _use_pbr_ref and _gs.get("pbr_pack") and not _skip_pbr_pile:
                        _pending_refs.append(("pbr", _gi, None, _gs))
                    elif _skip_pbr_pile:
                        sys.stderr.write(
                            f"  [pbr_ref] R{_gi + 1} A方案：皮草/条纹跳过 PBR albedo 面板\n")
            for _role, _gi, _fab_r, _gs in _pending_refs:
                if len(send_refs) >= _total_refs_budget:
                    break           # 达到上限就停，geo_ref 优先排队
                if _role == "geo":
                    try:
                        _panel_sz = 400
                        _panel = Image.new("RGB", (_panel_sz, _panel_sz), (230, 230, 230))
                        _scale_px = max(60, min(300, _panel_sz / max(1, _gs["scale"])))
                        _geo_layer, _ = render_local._pattern_layer(
                            _fab_r, scale=_gs["scale"], ox=0, oy=0,
                            rot=_gs["rot"],
                            x0=0, y0=0, x1=_panel_sz, y1=_panel_sz,
                            mode=_gs["tile_mode"], mirror=False)
                        _geo_rgb = _geo_layer.convert("RGB")
                        # 2026-12-08 终极修复：geo_ref 只用极简平铺面板，
                        # 去掉之前加的红色边框和"REFERENCE ONLY"黑底白字——
                        # 那些被模型当成选区内容直接画进去了！现在面板是纯平铺面料
                        # + 灰色背景，prompt 里明确说"Figure N = corner scale reference"。
                        send_refs.append(_geo_rgb)
                        ref_figs_meta.append({
                            "role": "geo_tile",
                            "region": _gi + 1,
                            "mode": _gs["tile_mode"],
                            "tile_px": int(_scale_px),
                            "labelled": False,
                        })
                    except Exception as _e:           # noqa: BLE001
                        sys.stderr.write(f"  [geo_ref] 跳过 region{_gi+1}: {_e}\n")
                elif _role == "pbr":
                    try:
                        _a_src = None
                        _dt = 220.0
                        _pname = _gs.get("pbr_pack")
                        if _pname:
                            import pbr_texture as _pbr

                            def _find(_dir, _fn):     # 2026-12-09 修复：本作用域缺 _find
                                _p = os.path.join(_dir, _fn) if _dir else _fn
                                return _p if os.path.exists(_p) else None

                            _ap = _find(_pbr.pack_dir(_pname), "albedo.png")
                            if _ap:
                                _a_src = Image.open(_ap).convert("RGB")
                                try:
                                    _m = _pbr.pack_meta(_pname)
                                    _dt = float(_m.get("default_tile") or 220)
                                except Exception:     # noqa: BLE001
                                    _dt = 220.0
                        if _a_src is None and _all_braid and _fab_r is not None:
                            # 2026-12-09 15:37：编织必须有 PBR 参考图。
                            # 用户上传的临时面料没有 pack → 用已按 scale/rot 烘焙的
                            # swatch 当 albedo 参考，至少把真实纹理拓扑送进模型。
                            _a_src = _fab_r.convert("RGB")
                            _dt = float(max(64, min(360, _a_src.width)))
                            sys.stderr.write(
                                f"  [pbr_ref] R{_gi + 1} 无 PBR 包，用烘焙 swatch 兜底\n")
                        if _a_src is not None:
                            _panel_sz = 400
                            _pbr_layer, _ = render_local._pattern_layer(
                                _a_src,
                                scale=_dt / max(1, _a_src.width),
                                ox=0, oy=0, rot=0.0,
                                x0=0, y0=0, x1=_panel_sz, y1=_panel_sz,
                                mode="repeat", mirror=False)
                            send_refs.append(_pbr_layer.convert("RGB"))
                            ref_figs_meta.append({
                                "role": "pbr_albedo",
                                "region": _gi + 1,
                                "tile_px": int(_dt),
                            })
                    except Exception as _e:           # noqa: BLE001
                        sys.stderr.write(f"  [pbr_ref] 跳过 region{_gi+1}: {_e}\n")
            if len(send_refs) < _total_refs_budget:
                pass  # 没用到上限就不打印，避免日志噪音
            else:
                sys.stderr.write(
                    f"  [intent_v3] 参考图达到上限 {len(send_refs)}/{_total_refs_budget}\n")
            # 模板选择：毛绒/针织必须用「长出材质」的强模板。
            # 2026-12-07 三次 A/B（原序 / alpha 0.16 / 材质前置）证明：4 段式组装器
            # 对毛绒一律退化成平涂——它的抽象措辞（RE-MATERIAL a region）会让模型
            # 去"填一块面"，而强模板的第一句 "covering its upper panels with the fur"
            # 是"用毛去盖"，模型才会去画毛。皮革等填材质类仍用 4 段式。
            _mk0 = b_types[0] if b_types else ""
            if _all_braid:
                # 2026-12-09 编织交叉结构专用极简 prompt：只给「选区→用哪块料 + 数值
                # + PBR 效果」，不加 SEAM-CUT/锁定区/材质物理限制，让模型自由还原
                # 两种面料上下交叉叠压。数值段由下方 _geom_lines 照常追加。
                prompt = intent_fabric.build_braid_prompt(
                    b_parts, legend, ref_figs=ref_figs_meta)
                sys.stderr.write(
                    f"  [intent_v3] 编织类极简 prompt（{len(batch)}组，PBR参考={_use_pbr_ref}）\n")
            elif len(batch) == 1 and _mk0 == "fur_stripe":
                # 条纹毛专属：条纹必须由 3D 毛发长出，绝不能平贴 swatch 方格
                prompt = INTENT_TWO_IMAGE_STRIPE_FUR_PROMPT
            elif len(batch) == 1 and _mk0 in ("fur_long", "fur_short"):
                prompt = INTENT_TWO_IMAGE_FUR_PROMPT
            elif len(batch) == 1 and _mk0 == "knit_rib":
                prompt = INTENT_TWO_IMAGE_KNIT_PROMPT
            else:
                # 字符预算：build 内部多组时自动改用精简材质段，把原始 6517 字符
                # 压到 ~3200。这里给足预算避免误伤语义，追加 GEOMETRY/breach 后
                # 在下方统一收敛到 intent_prompt_budget（默认 6000）。
                prompt = intent_fabric.build_intent_prompt_v3(
                    b_parts, legend, scene, b_types, ref_figs=ref_figs_meta,
                    char_budget=9600)
            # 2026-12-10 16:3x 用户②：模板/编织链路把“选区必须生成完整”放最前面；
            # build_intent_prompt_v3 已内置该段，避免重复。
            if "COVERAGE COMPLETENESS" not in prompt:
                prompt = _COVERAGE_PRIORITY_PROMPT + prompt

            # 2026-12-08 新增：显式写入每组的 SCALE / ROTATION / BRIGHTNESS / OPACITY
            # 数值指令 —— weight_direct_lock_block 里已验证「数值指令比锚点参考图
            # 权重更高」。intent_v3 里 build_intent_prompt_v3 只写了"match the
            # reference"的抽象措辞，但模型会自己脑补一个"好看的尺度"，导致
            # 用户把网眼密度调高/孔洞调小后生成效果还是大孔洞。
            # 这里直接把数值写死："SCALE = x2.50 → pore size MUST be 2.50x swatch"。
            # 条带周期要按「用户原始小样」量（b_swatches 是烘焙前的原图），
            # 再 ×scale 换算到鞋面；region_px 给选区跨度，用来算「该画多少条」。
            _region_px = []
            for _cm_ in b_core_masks:
                try:
                    _bb_ = _cm_.getbbox()
                except Exception:                  # noqa: BLE001
                    _bb_ = None
                _region_px.append(((_bb_[2] - _bb_[0], _bb_[3] - _bb_[1])
                                   if _bb_ else (0, 0)))
            _geom_lines = build_geom_lines(b_groups, b_geo_specs,
                                           baked_flags=b_baked_flags,
                                           region_px=_region_px,
                                           swatches=(b_swatches_raw or b_swatches))

            # 2026-12-09：数值段「前部 + 末尾」双重放置（首因 + 近因效应）。
            # 之前只放末尾，但固定模板（尤其条纹毛）通篇强调「方向跟着 image 2」，
            # 权重压过末尾数值 → 用户调的旋转/缩放不生效。前置让数值先入为主，
            # 末尾再重复一次，模型两个位置都读到，才可能压过参考图措辞。
            _geom_block = ""
            if _geom_lines:
                _geom_block = (
                    "[CLIENT NUMBERS — SCALE / motif SIZE and COLOUR are FIXED by the client "
                    "and OVERRIDE the reference swatches: never substitute your own estimate "
                    "of a 'natural' size; image 2+ has already been re-rendered to match "
                    "SCALE exactly, so obeying it is also what the picture shows. FABRIC "
                    "DIRECTION is different — the ROTATION number is only a SOFT orientation "
                    "reference, let the material wrap and deform over the 3D form instead of "
                    "forcing everything perfectly axis-aligned]\n"
                    + "\n".join(_geom_lines) + "\n")
                prompt = _geom_block + "\n" + prompt
                # 2026-12-09 18:0x：末尾复述改成**紧凑锁定行**。
                # 数值必须首尾各出现一次（首因 + 近因），但旧写法把整条 Region 行
                # 原样再抄一遍（~700 字符），多组时直接把 prompt 顶过预算 →
                # 触发裁剪 → 把模板末尾的「不许平贴小样 / 毛丝要长出去」判决段删掉。
                # 现在末尾只保留「Region N + SCALE 数值 + 图已同尺度 + 不许平贴」，
                # 数值仍写两次，字面量省的正是被误删的那几百字符。
                _rep = []
                for _ri, _sp in enumerate(b_geo_specs):
                    _sc = float(_sp.get("scale", 1.0) or 1.0)
                    _bk = bool(b_baked_flags[_ri]) if _ri < len(b_baked_flags) else False
                    _fig = 2 + _ri
                    _one = (f"Region {_ri + 1}: SCALE = x{_sc:.2f} LOCKED.")
                    _one += (f" Figure {_fig} is already rendered at that size — match it "
                             f"1:1, no second scaling; paint it onto the region, never "
                             f"paste it as a flat patch."
                             if _bk else
                             f" Motif size on the shoe MUST be x{_sc:.2f} of Figure {_fig}; "
                             f"paint it, never paste a flat patch.")
                    _rep.append(_one)
                prompt += (
                    "\n\n[REPEAT — SCALE and motif size are FINAL: they may not be adjusted, "
                    "guessed, or 'improved'. FABRIC DIRECTION stays a soft reference — wrap "
                    "and deform it naturally on the shoe's 3D form]\n"
                    + "\n".join(_rep)
                )

            # 2026-12-09 16:58 新增（用户：「膨胀边界不要出现面料小样」「鞋后跟完全失败」）：
            # 成品里最刺眼的不是算法贴错了像素，而是**面料轮廓被画成一张剪贴画**——
            # 沿选区一圈亮边/暗边、边缘干净得像矢量图，平光、没有鞋体自身的明暗，
            # 看着就是"在鞋上贴了一块小样"。这条必须交给模型端解决（后处理救不回
            # 一张已经画成贴纸的图），所以放在数值段后面、预算裁剪之前。
            # 2026-12-09 17:42 措辞纠偏：旧句"end only where the shoe's real seams /
            # panel edges ... end"把覆盖范围交给了鞋的结构线 —— 模型于是画到整块板
            # 甚至整只鞋，回贴又按用户多边形裁掉 → 交界处一条直线，"边界被裁切"。
            # 现在明确：**覆盖上限 = image 3 里那条轮廓线**，只允许毛丝/线头破边。
            prompt += (
                "\n\n[EDGE INTEGRATION — applies to EVERY region, no exceptions]\n"
                "The fabric must become the shoe's own material, not a patch lying on it. "
                "Its outline must never read as a cut-out: no continuous bright rim, no dark "
                "outline, no sticker border, no clean vector edge, no uniform-width halo. "
                "Coverage limit = the outline drawn around the region in image 3 (or, with no "
                "outline, the named panel): fill it completely, and do NOT carry the material "
                "onto parts outside it — those parts stay exactly as image 1. At that limit "
                "end the material with pile tips / fibre ends / mesh threads breaking the edge "
                "irregularly (plus the deliberate strays in the breach note), never with a "
                "straight or stamped line. Inside the region keep the shoe's own shading, "
                "ambient occlusion in the seams and stitch grooves, curvature falloff and "
                "specular response — do NOT flatten the region into an evenly lit fabric "
                "swatch, and do NOT keep a lit border along the region outline.\n")

            # 2026-12-10 17:2x 用户：图 3 只是选区轮廓，不再画黑色箭头，
            # prompt 也不许再引用箭头。方向只通过 HARD NUMBERS 的角度数值 +
            # 图 2（已按角度烘焙的小样）传达，且只当软参考。
            _fig3 = overlay
            prompt += (
                "\n\n[IMAGE 3 = LOCATION MARKER ONLY — NO DIRECTION GUIDE]\n"
                "The outline in image 3 marks WHERE to re-material; it carries no direction, "
                "colour, size or texture information of any kind. Do not read any arrow, line "
                "or symbol as an orientation cue. Orientation comes only from the ROTATION "
                "value in the NUMBERS block and the baked swatch in image 2, and that angle is "
                "a soft reference (let the material wrap and deform over the shoe's 3D form).\n"
                "\n[TEXTURE AUTHORITY — BAKED SWATCH ONLY, NO PBR HEIGHT DATA]\n"
                "The baked swatch (image 2 and any numbered swatch figure) is the ONLY texture "
                "reference: its colour and unit size are fixed, its grain direction is a soft "
                "reference. No height map, normal map, AO map or relief/bump reference is "
                "supplied — infer all surface depth from the swatch's own pixels and the "
                "shoe's original lighting. Do NOT invent a bump layer from any other figure.\n")

            # 2026-12-10 14:2x 用户：图3 不再送前端预览（模型会照抄成贴图）。
            # 只保留原轮廓图，方向仅用 HARD NUMBERS 里的数值告知。
            # 2026-12-08 新增：边界突破 prompt 段 —— 把每组 breach 段拼起来，
            # 只对 fur/knit/fleece/suede 等允许 breach 的材质追加。
            _breach_parts = [t for t in b_breach_texts if t]
            if _breach_parts:
                prompt += "\n" + "\n".join(_breach_parts)
            extra = (req.get("prompt_extra") or "").strip()
            if extra:
                prompt = prompt + "\n\n" + extra

            # 2026-12-10 11:2x 用户指令②（补到真路径）：图 2 必须是「这块布铺在
            # **这个选区**里该有的样子」—— 宽高比跟选区走、密度是烘焙后的真值。
            # 之前 _region_shaped_swatch 只加进了 _generate_weight_direct，而实际
            # 走的是 intent_v3（weight_direct=False），所以送的一直是 512² 方图，
            # 模型还得自己把方图换算进扁选区 —— 条纹条数、网眼孔距就是这么飘的。
            _send_sw = []
            for _si, _sm in enumerate(b_swatches):
                _smk = b_masks[_si] if _si < len(b_masks) else None
                # A 方案：只送中性方形材质小样，不送选区形状的平贴布。
                _ssh = (_neutral_square_swatch(_sm) if NATURAL_FABRIC_GEN
                        else _region_shaped_swatch(_sm, _smk))
                _send_sw.append(_ssh)
                sys.stderr.write(
                    f"  [参考小样] R{_si + 1} 送图 {_ssh.size[0]}x{_ssh.size[1]}"
                    f"（烘焙后 {_sm.size[0]}x{_sm.size[1]}，"
                    f"{'A方案中性方形' if NATURAL_FABRIC_GEN else ('已按选区比例' if _ssh.size != _sm.size else '未按选区比例')}）\n")
            send = [cur.convert("RGB")] + _send_sw + [_fig3] + send_refs
            # 字符预算统一收敛：追加 GEOMETRY / breach 后再裁一次，按语义优先级
            # 压缩而不是硬截尾部——硬截会丢 Region N 指令（成片缺组的根因）。
            # 2026-12-09 16:45 按实测回改（用户：「严格执行面料调整数值和 PBR 纹理」）：
            # 16:08 那次事故当时被归因到 6000，但回看日志——15:17 正常版的预算
            # 本来就是 6000（prompt 4853~6585 → 留 5520~5687，覆盖率 97%/90%），
            # 而 4000 这一档把 7157~8344 字符的指令裁到 **2986~3412**，丢掉的正是
            # "画满选区 / 按数值复现 / PBR 凹凸" 这些段，直接导致漏画 54% →
            # 保险丝补色贴片（蓝网眼变成平贴块）。数值段虽然标 vital 能留到最后，
            # 但周围支撑它的"必须真画进选区"的话被砍了，模型照样不肯画。
            # 2026-12-09 18:0x 上限 6000 → 8800（实测依据，不是猜）：
            #   ① 本机上游 NARWHAL 接受 9000 字符 prompt 并**完整执行末尾指令**
            #      （实测：9000 字符 prompt 结尾的 "draw a red heart on the midsole"
            #       在成品里出现，红像素 3999 —— 说明没有静默截断）；
            #   ② 条纹毛/针织模板本身 8400~8500 字符，压到 6000 必然要砍两三百字符，
            #      被砍掉的正是模板末尾的「不许平贴小样 / 毛丝要长出边界」判决段
            #      16:57 定过「宽度放开 ≠ 平色也贴」，砍掉判决段之后模型就重新平贴。
            # 保留前端显式传值优先，方便现场临时收缩。
            _final_budget = int(req.get("intent_prompt_budget", 9600))
            if len(prompt) > _final_budget:
                _before = len(prompt)
                prompt = intent_fabric.fit_prompt_budget(prompt, _final_budget)
                sys.stderr.write(
                    f"  [intent_v3] prompt 预算收敛 {_before} → {len(prompt)} 字符"
                    f"（上限 {_final_budget}，组数 {len(b_groups)}）\n")
            # ────────────────────────────────────────────
            t_gen = time.time()
            try:
                out, info = gen_api.generate(
                    send, prompt, cfg, model=model, timeout=300, retry=1,
                    image_size=(size_is_native.get(quality) if is_native else None),
                    total_timeout=GEN_BUDGET, aspect_ratio=aspect_for_size(base.size))
            except Exception as e:  # noqa: BLE001
                log_gen_error("intent_v3", e, {"groups": len(batch)})
                return self._json(
                    {"ok": False, "msg": f"生图失败: {type(e).__name__}: {e}"}, 502)
            n_calls += 1
            out = fit_output_to_aspect(out, base.size)
            # fit_output_to_aspect 只校正比例、不保证像素尺寸（2K 出图是 2048）。
            # merge_hard 遇到尺寸不一致会按左上角裁剪掩膜，导致整张错位、白底被当鞋面。
            if out.size != (W, H):
                out = out.resize((W, H), Image.LANCZOS)

            # 2026-12-09 17:52：**先把模型重画的背景整块换回原图**，再做任何回贴。
            # 模型每次都会把棚拍白底重画成均匀灰（实测 146 vs 原图 240），只要后面
            # 有 alpha>0 的像素（膨胀带/飞毛带/选区边缘）就会把那层灰带进成品 ——
            # 用户反复投诉的「边界灰雾 / 透明模糊 / 一圈脏边」全部来自这里。
            # 放在最前面做，后面所有链路（回贴、飞毛、合并、强制补）用的都是干净底。
            try:
                out = _normalize_raw_background(out, cur)
            except Exception as _nb:                 # noqa: BLE001
                sys.stderr.write(
                    f"  [背景归位] 跳过: {type(_nb).__name__}: {_nb}\n")

            union = np.zeros((H, W), dtype=np.uint8)
            for gm in b_masks:
                union = np.maximum(union, np.asarray(gm.convert("L"), dtype=np.uint8))
            # union 是膨胀后的（供 merge_hard 羽化回贴用），不再二次 pad。

            # ── 2026-12-09 回贴模式开关（膨胀=送 AI 的引导区，不是贴回的面料带）──
            # 用户澄清：「膨胀的放开」是针对**所有材质**的（"其他材质膨胀也放开"），
            # 之前"仅限编织"只适用于结构描述/去线/结构放开那些改动，不含膨胀。
            # ⚠️ 但 14:05 又明确：「选区边缘的膨胀不要使用面料小样」——所以两者分开：
            #   · 送 AI 的膨胀（b_masks / union，核心+ring+fea）永远保留、全材质放开；
            #   · 回贴（成品合成）只在核心选区 + _paste_pad 窄过渡（默认 3px）内，
            #     膨胀带回贴原图像素，绝不引入 AI 的面料小样纹理/颜色。
            # expand = 软屏障（鞋底/别组处 4px 羽化衰减），strict = 硬削；
            # 两者回贴范围相同，区别只在屏障处理，所以默认 expand 不会有副作用。
            # ⚠️ LOCKED：`intent_paste_mode` 默认值不得改回 strict（用户多次确认
            # "膨胀没说关闭"）；但**扩大回贴到 ring/fea 整圈**（旧 intent_paste_falloff
            # 行为）需要显式 `intent_paste_ring_fill=1`，不得设为默认 —— 见
            # .workbuddy/memory/MEMORY.md 的「膨胀」章节。
            _paste_mode = str(req.get("intent_paste_mode", "expand")).strip().lower()
            if _paste_mode not in ("expand", "strict"):
                _paste_mode = "expand"
            _paste_pad = req.get("intent_paste_pad", 3)
            try:
                _paste_pad = max(0, min(16, int(_paste_pad)))
            except (TypeError, ValueError):
                _paste_pad = 3
            core_union_bool = np.zeros((H, W), dtype=bool)
            for _cm in b_core_masks:
                core_union_bool |= np.asarray(_cm.convert("L")) > 127
            _edge_ext_used = 0      # 本批实际生效的「自然延伸带」宽度（日志/调试用）
            _ring_fill = 0          # strict 分支不定义，日志要用，先给默认值
            _edge_gate = 1
            if _paste_mode == "expand":
                # 2026-12-09 三次修正（用户 14:05：「选区边缘的膨胀不要使用面料小样」）
                # 膨胀（ring 16~48px + fea 6~18px）继续**送给 AI** 当生成引导——让模型
                # 知道面料可以在这一圈里自然延伸、毛丝越界不被当异物；但**回贴时
                # 膨胀带不贴 AI 面料**。上一版按 ring/fea 余弦把膨胀带贴回去，成品
                # 就是沿选区边缘糊出一圈小样纹理/颜色（用户说的「错误膨胀在选区外」
                # 「边界被裁/外溢」来回翻，根子都在这圈）。
                # 现在：回贴 = 核心选区 alpha=1.0 + 核心外 _paste_pad(默认 3px) 窄过渡
                # → 0；膨胀带 alpha 恒 0，保留原图像素，绝不引入面料小样。
                # intent_paste_ring_fill=1 可切回旧的「按 ring/fea 整圈贴回」。
                _ring_fill = req.get("intent_paste_ring_fill", 0)
                try:
                    _ring_fill = 1 if int(_ring_fill) else 0
                except (TypeError, ValueError):
                    _ring_fill = 0
                # 窄过渡：核心满值，核心外 _paste_pad 像素内羽化到 0（防硬切白缝）。
                paste_union_alpha = mask_ops.expand_soft_mask(
                    core_union_bool, expand_px=_paste_pad,
                    feather_px=max(2, _paste_pad))
                if _ring_fill:
                    # 旧行为（手动可选）：按各组 ring/fea 余弦把膨胀带整圈贴回。
                    _falloff = req.get("intent_paste_falloff", 1.0)
                    try:
                        _falloff = float(_falloff)
                    except (TypeError, ValueError):
                        _falloff = 1.0
                    if _falloff <= 0:
                        paste_union_alpha = np.asarray(union, dtype=np.float32) / 255.0
                        for _cm in b_core_masks:
                            _cg = np.asarray(_cm.convert("L")) > 127
                            paste_union_alpha = np.where(_cg, 1.0, paste_union_alpha)
                    else:
                        for _ci, _cm in enumerate(b_core_masks):
                            _cg = np.asarray(_cm.convert("L")) > 127
                            if not _cg.any():
                                continue
                            _R = int(max(1, b_rings[_ci] if _ci < len(b_rings) else 0))
                            _F = int(max(2, b_feas[_ci] if _ci < len(b_feas) else 0))
                            _ext = mask_ops.dilate_bool(_cg, _R + _F)
                            _al = mask_ops.feather_alpha_inside(
                                (_ext.astype(np.uint8) * 255), _R + _F)
                            paste_union_alpha = np.maximum(paste_union_alpha, _al)

                # ── 2026-12-09 14:46 修正：常规面料「边界膨胀」不能整圈消失 ──
                # 用户反馈：「我的常规面料为什么边界膨胀又没了！」
                # 14:05 的定论是「选区边缘的膨胀不要使用面料小样」——针对的是整圈
                # ring(16~48px) 被 AI 糊成一圈**平色小样**；但上一版把膨胀带 alpha
                # 硬设 0，毛丝/网布就在选区边界被齐齐切断，视觉上等于「没有膨胀」。
                # 折中方案（既保毛丝外溢，又不糊小样圈）：
                #   · 核心外再给一条**窄延伸带**：默认 ≤14px，且不超过该组 ring 的 60%；
                #     再往外（剩余 ring/fea）继续 alpha=0，保留原图。
                #   · alpha 由内向外余弦衰减（贴边处 0.9 → 外沿 0），不会是一刀切。
                #   · **逐像素门控**：只贴「AI 真的改过 且 高频细节比原图明显更密」的
                #     像素（毛丝/网孔/编织丝这类真纹理）；平色块、纯色填充一律不贴，
                #     所以不会重现"选区外糊一圈小样"。
                #   · 屏障（鞋底深处 / 别组核心）照旧软衰减，毛丝可垂到中底上沿。
                # 开关：intent_paste_edge_ext=0 → 关掉延伸带（回到纯核心+pad）；
                #       intent_paste_edge_gate=0 → 不门控，整条带都贴（更"实"、更易糊）。
                # 2026-12-09 16:57：默认 **0 = 不封顶**（整条 ring+fea 都给）。
                # 旧默认 14 就是"边界膨胀被裁"的直接原因；显式给 >0 才当上限用。
                _edge_ext = req.get("intent_paste_edge_ext", 0)
                try:
                    _edge_ext = max(0, min(60, int(_edge_ext)))
                except (TypeError, ValueError):
                    _edge_ext = 0
                _edge_gate = req.get("intent_paste_edge_gate", 1)
                try:
                    _edge_gate = 1 if int(_edge_gate) else 0
                except (TypeError, ValueError):
                    _edge_gate = 1
                # 2026-12-09 16:57 口径：**宽度整条放开，门控在"是不是真结构"上**。
                # 这一段只为「核心外的膨胀带」算 _chg/_o_det（AI 改了多少、细节多密），
                # 所以必须无条件执行 —— 上一版写成 `if _edge_ext > 0`，而默认值已改成 0，
                # 会导致下面 NameError（贴回整段被跳过 → 边界又变"没有膨胀"）。
                if not _ring_fill:
                    from PIL import ImageFilter as _IF
                    _o_l = np.asarray(out.convert("L"), dtype=np.float32)
                    _c_l = np.asarray(cur.convert("L"), dtype=np.float32)
                    _o_arr = np.asarray(out.convert("RGB"), dtype=np.float32)
                    _c_arr = np.asarray(cur.convert("RGB"), dtype=np.float32)
                    if _o_arr.shape[:2] != (H, W):
                        _o_arr = np.asarray(
                            out.convert("RGB").resize((W, H), Image.LANCZOS),
                            dtype=np.float32)
                        _o_l = _o_arr.mean(axis=2)
                    _o_det = np.abs(_o_l - np.asarray(
                        out.convert("L").filter(_IF.GaussianBlur(2)),
                        dtype=np.float32))
                    _c_det = np.abs(_c_l - np.asarray(
                        cur.convert("L").filter(_IF.GaussianBlur(2)),
                        dtype=np.float32))
                    _chg = np.abs(_o_arr - _c_arr).mean(axis=2)
                    # 2026-12-09 15:12 「边界被裁成直线」第二个根因：
                    # 旧判据只有一条 —— 要求 AI 侧高频细节比原图高 15%。
                    # 只要邻接的是**本身就有纹理**的面料（横条毛、网布、压花皮革），
                    # 原图 _c_det 已经很高，毛丝永远过不了门控 → 长毛在两种材质的
                    # 交界处被切出一条笔直的线（用户 15:08 截图就是这条直线）。
                    # 现在两路放行：
                    #   ① 细节更密（原判据，针对平底/白底）；
                    #   ② 颜色差 >20 且 AI 侧仍有细节 >2 —— 毛丝压在深色条纹/皮革上
                    #      属于这一类。纯色平铺 o_det≈0 仍被挡在门外，不会重现
                    #      "选区外糊一圈小样"。
                    # ── 2026-12-09 16:57 用户：「膨胀边界不要出现面料小样」──────
                    # 16:44 那版「整圈满值贴回」是错的：只要 AI 改过(_chg>5) 就
                    # alpha=1.0 整圈贴，膨胀带里 AI 画的**平色面料块**被原样糊上去，
                    # 成品就是沿选区边缘贴了一圈"面料小样"——14:05 早就定过：
                    # 「选区边缘的膨胀不要使用面料小样」。**宽度放开 ≠ 平色也贴**。
                    # 正确口径：宽度整条放开，门控只放在「是不是真结构」上。
                    #   · 宽度：整条 ring+fea 都给（送 AI 多大就贴多大）。「膨胀被裁」
                    #     是压窄到 14px 造成的，不是有门控造成的，别再压宽度。
                    #   · alpha：0/1 二值，不再 0.9→0 余弦 —— 半透明叠在底色上就是
                    #     16:40 投诉的"透明模糊灰雾"；二值要么是面料、要么是原图。
                    #   · 门控：只贴「AI 侧真长出了更密的高频结构」（毛丝/网孔/编织
                    #     丝），或「颜色换得够彻底(>20)且仍有细节」；平色块(o_det≈0)
                    #     一律不贴 —— 面料小样圈就是平色块贴出来的。
                    #   · 近白抑制保留：毛丝不许糊到白底上淡出一圈灰。
                    # intent_paste_edge_gate=0 关掉结构门控（不建议，会出小样圈）；
                    # intent_paste_expand_full=0 完全关掉这条带（回到核心+pad）。
                    _expand_full = req.get("intent_paste_expand_full", 1)
                    try:
                        _expand_full = 1 if int(_expand_full) else 0
                    except (TypeError, ValueError):
                        _expand_full = 1
                    if _expand_full:
                        # 近白抑制不能写成"亮度 >231 一律不贴"——这双鞋本来就是米白
                        # 鞋面（亮度 235~245），那样等于把膨胀整圈关掉，用户会立刻说
                        # 「膨胀又没了」。真正的白底是**又白又平**，鞋面再白也有粒面/
                        # 缝线。所以判"可贴"= 不够白 或 有细节。
                        # 2026-12-10 10:40（用户标准图定口径）：膨胀**宽度**不限制
                        # （整条 ring+fea 都给、不封顶），但内容必须过两道：
                        #   ① 白底不贴：背景上不许出现毛丝/条纹/色块（标准图背景是干净的，
                        #      我的 v1046 就是漏了这条 → 白底上一条条纹拖尾 + 几块毛）；
                        #   ② 必须是真结构：细节更密，或强色差且仍有细节。
                        #      平色块 o_det≈0 一律不贴（16:57「膨胀边界不要出现面料小样」）。
                        # 它们不是"限制膨胀范围"，而是"膨胀区必须是真面料结构"的判据。
                        # 2026-12-10 接线真实背景量测：白底 240 在旧口径 `< 244`
                        # 下全被放行，延伸带把 AI 画在背景上的毛整片贴回成品
                        # （轮廓外一坨毛的直接机械来源）。真背景像素一律不贴，
                        # 除非它本身有细节（鞋面亮但不平的场景兜底）。
                        # 2026-12-10 12:5x：_bg_true 是请求级实测（floodfill 连画框
                        # +平坦+亮），可靠后背景一律不贴 —— 旧的 `_c_det > 1.5`
                        # 逃生口是接线之前设计的，毛丝画在白底上细节极高全部被它
                        # 放行（11:41 后跟毛块、11:47 轮廓外毛絮的机械来源）。
                        # 轮廓外的自然毛丝由飞毛软合成（_hair 门控）负责保留。
                        if _bg_true is not None:
                            _white_ok = ~_bg_true
                        else:
                            _white_ok = (_c_l < 244.0) | (_c_det > 1.5)
                        if _edge_gate:
                            _struct = ((_chg > 5.0)
                                       & ((_o_det > np.maximum(_c_det * 1.15, 3.0))
                                          | ((_chg > 20.0) & (_o_det > 2.0))))
                        else:
                            _struct = _chg > 5.0
                        _struct = _struct & _white_ok
                        _struct = mask_ops.dilate_bool(_struct, 1)  # 保住毛丝细边
                        _band_px = 0
                        _panel_block = 0
                        # ── 2026-12-10 12:5x 第三道门：面板归属判定 ──────────
                        # 「白底不贴+真结构」挡不住"画在邻居面板上的真毛"——
                        # 本款原鞋鞋身面板本来就是灰毛，模型把毛画到鞋舌/鞋眼
                        # 扣板（米白毛圈）/大底（米白）上，这些像素是真结构+
                        # 非背景，整宽 43px 带全贴回（11:47 fur_long 有效
                        # 134688px，用户圈的三处全是这么来的）。
                        # 口径：每组取「核心边界内侧 12px 环」的原图 Lab 中位数
                        # 做该面板的原材质签名；带内像素的原图颜色须与签名同
                        # 面板（逐通道 ≤ max(3.5×MAD, 22)）才允许贴。
                        # 内环是局部的 → 面板自身的明暗渐变被签名自然覆盖
                        # （阴影里的毛也放行）；异材质面板（色相/明度跳变）拦截。
                        # 用整单 base：面板结构是原始照片的属性，串行不变。
                        # 2026-12-11 09:3x 用户：「三款都不符合，毛爬到鞋底/鞋舌」。
                        # 12-10 13:2x 曾定「越过结构让模型发挥」把这道门关了，
                        # 结果毛被整片贴到米白鞋底/鞋舌（092229 那版）→ 不符合物理。
                        # 现在默认**开**面板归属：核心内环取原图材质签名，异材质面板
                        # （鞋底/鞋舌/别组核心）上的毛不贴，同面板的毛丝照常外溢。
                        # 「背景不贴」仍然保留。要恢复旧行为传 intent_panel_gate=0。
                        _panel_gate = 1
                        try:
                            _panel_gate = 1 if int(req.get("intent_panel_gate", 1)) else 0
                        except (TypeError, ValueError):
                            _panel_gate = 1
                        _base_lab_p = None
                        if _panel_gate:
                            try:
                                _base_lab_p = mask_ops._srgb_to_lab(
                                    np.asarray(base.convert("RGB"), dtype=np.float32))
                            except Exception:                  # noqa: BLE001
                                _base_lab_p = None
                        for _ci, _cm in enumerate(b_core_masks):
                            _cg = np.asarray(_cm.convert("L")) > 127
                            if not _cg.any():
                                continue
                            _R = int(max(0, b_rings[_ci] if _ci < len(b_rings) else 0))
                            _F = int(max(0, b_feas[_ci] if _ci < len(b_feas) else 0))
                            _W_band = _R + _F
                            # 编织组 ring=fea=0：不外扩不羽化 → 无延伸带（15:47 定）。
                            if _W_band <= 0:
                                continue
                            if _edge_ext > 0:      # 可选上限，默认 0=不封顶
                                _W_band = min(_W_band, int(_edge_ext))
                            _band = mask_ops.dilate_bool(_cg, _W_band) & ~_cg
                            _al = None
                            if _base_lab_p is not None:
                                _inner = _cg & ~mask_ops.dilate_bool(~_cg, 12)
                                if int(_inner.sum()) >= 100:
                                    _sl = _base_lab_p[_inner]
                                    _sig = np.median(_sl, axis=0)
                                    _mad = np.median(
                                        np.abs(_sl - _sig[None, :]), axis=0)
                                    _thr = np.maximum(3.5 * _mad, 22.0)[None, None, :]
                                    _same = (np.abs(
                                        _base_lab_p - _sig[None, None, :])
                                        <= _thr).all(axis=2)
                                    _al = np.where(_band & _struct & _same, 1.0, 0.0)
                                    _panel_block += int(
                                        (_band & _struct & ~_same).sum())
                            if _al is None:
                                # 内环过小或 Lab 转换失败：退回无面板门控行为
                                _al = np.where(_band & _struct, 1.0, 0.0)
                            # 2026-12-10 13:2x 用户：「越过鞋子结构没事，让生图模型
                            # 自己发挥」。42px 带外缘那一刀正是"僵硬裁切"的来源：
                            # 模型画到带外的面料/毛被丢掉，断口落在一条与选区等距
                            # 的曲线上。现在把带外 1.2~2.2 倍范围内的内容也收回来，
                            # 按离核心的距离 1→0 缓收 —— 贴回边界由"模型自己画到
                            # 哪里"决定（毛丝/条纹的自然收尾），不再由我们画线。
                            # 仍要求 _struct（模型确实改画了）且非背景。
                            _W_ext = min(int(_W_band * 2.2) + 8, 110)
                            if _W_ext > _W_band:
                                try:
                                    _tail = (mask_ops.dilate_bool(_cg, _W_ext)
                                             & ~mask_ops.dilate_bool(_cg, _W_band))
                                    if _tail.any():
                                        _dd = np.asarray(intent_fabric.distance_outside(
                                            _cg, max_d=_W_ext), dtype=np.float32)
                                        _fade = np.clip(
                                            1.0 - (_dd - _W_band)
                                            / float(max(2, _W_ext - _W_band)),
                                            0.0, 1.0)
                                        _al = np.maximum(
                                            _al,
                                            np.where(_tail & _struct, _fade, 0.0))
                                except Exception:              # noqa: BLE001
                                    pass
                            _al = _al.astype(np.float32)
                            # 二值化会有"刀切"般的直线（16:57 之前是长余弦 → 灰雾，
                            # 现在是硬边 → 直线）。用 1.2px 的极窄羽化把像素边缘揉开，
                            # 既不出直线，也不会糊出十几 px 的半透明带。
                            if _al.any():
                                _al = np.asarray(
                                    Image.fromarray((_al * 255).astype(np.uint8))
                                    .filter(_IF.GaussianBlur(1.2)),
                                    dtype=np.float32) / 255.0
                            _band_px += int((_al > 0.5).sum())
                            paste_union_alpha = np.maximum(paste_union_alpha, _al)
                            _edge_ext_used = max(_edge_ext_used, _W_band)
                        sys.stderr.write(
                            f"  [intent_v3] 边界膨胀整宽放开 {_edge_ext_used}px"
                            f"（白底不贴 + 模型画到哪贴到哪；面板归属={'开' if _panel_gate else '关'}）"
                            f" 有效 {_band_px}px\n")
                if _barrier_last is not None:
                    # 屏障（软化的鞋底 + 别组核心）内衰减到 0：屏障边缘仍有一圈
                    # 4px 的过渡，避免硬切出白缝。
                    _bar_soft = mask_ops.feather_alpha_inside(
                        (np.asarray(_barrier_last).astype(np.uint8) * 255), 4)
                    paste_union_alpha = paste_union_alpha * (1.0 - _bar_soft)
            else:
                # 严格模式（旧行为，保留可切回）：核心 + 小 pad 羽化。
                paste_union_alpha = mask_ops.expand_soft_mask(
                    core_union_bool, expand_px=_paste_pad,
                    feather_px=max(2, _paste_pad))
                if _barrier_last is not None:
                    paste_union_alpha = np.where(_barrier_last, 0.0, paste_union_alpha)
            # 核心选区永远满值：用户圈的每一像素必须被覆盖（后跟缺区域根因之一）。
            paste_union_alpha = np.where(core_union_bool, 1.0, paste_union_alpha)

            # 2026-12-09 16:36 修复（用户截图：黑色网眼四周一圈均匀平滑的灰色"包边"）：
            # 相邻两个选区之间往往留着原鞋的包边/缝线条（用户画选区时自然把它让开），
            # 这条缝既不在任何一组的核心内，下层材质的「自然延伸带」又以 0.9→0 淡出
            # —— 深色网眼以半透明压在米色包边上，就混出一条均匀、无毛丝结构的中间灰
            # 带，网眼看起来像贴了一圈描边。而上层毛料因为「纹理门控」（平色块不贴）
            # 也没盖住它，于是那圈谁都没填满。
            # 毛类在物理最上层（rank 最大、最后绘制），由它把这条缝补满：
            # 只取「本组核心与隔壁核心之间、且两边都不属于」的窄缝，alpha=1。
            # 不动任何一方的核心选区（&~core &~sib），因此不会出现"抢别组区域"。
            if _sibling_barrier is not None and core_union_bool.any() \
                    and any(t in ("fur_long", "fur_short") for t in b_types):
                try:
                    _K = int(req.get("intent_seam_gap_px", 14) or 0)
                except (TypeError, ValueError):
                    _K = 14
                if _K > 0:
                    _gapm = (mask_ops.dilate_bool(core_union_bool, _K)
                             & mask_ops.dilate_bool(_sibling_barrier, _K)
                             & ~core_union_bool & ~_sibling_barrier)
                    if _gapm.any():
                        paste_union_alpha = np.where(_gapm, 1.0, paste_union_alpha)
                        sys.stderr.write(
                            f"  [intent_v3] 交界补隙 {int(_gapm.sum())}px"
                            f"（≤{_K}px：毛类补满相邻选区之间的原鞋包边，"
                            f"消除灰色描边带）\n")
            paste_union_u8 = (np.clip(paste_union_alpha, 0.0, 1.0) * 255).astype(np.uint8)

            # 2026-12-09 15:37 用户定：整段删除「编织整圈膨胀回贴」。
            # 编织现在跟普通材质一样：回贴 = 核心选区 + 窄过渡（expand 默认），
            # 而且编织本来就不外扩/不羽化，所以 union 就等于核心选区。
            # 2026-12-09 漏画检测分母修正：必须用「用户原始核心选区」而非膨胀 union。
            # 旧实现拿膨胀 union（面积可达核心 5x）当分母：模型只需画满核心，
            # 膨胀外圈本就该保持原图（那是毛丝外溢的余量，不是漏画），
            # 却被判成 80% 漏画 → 每次都误触发重试（日志里 n_calls=2 的根源）。
            # 现在 coverage_union = 核心选区并集，只衡量"用户圈的区域内有没有画满"。
            coverage_union = np.zeros((H, W), dtype=np.uint8)
            for _cm in b_core_masks:
                coverage_union = np.maximum(
                    coverage_union, np.asarray(_cm.convert("L"), dtype=np.uint8))

            # 漏画检测 + 保险丝：
            # >25% → 重试一次；重试后仍 >10% → 逐组补色（不补纹）。
            # diff_thr=6：与底图 RGB 均值差小于 6 视为"没动过"。
            _uncovered = intent_fabric.detect_uncovered_ratio(out, cur, coverage_union)
            if _uncovered > 0.25:
                sys.stderr.write(f"  [intent_v3] 选区内漏画 {_uncovered:.0%}，重试一次\n")
                try:
                    out2, info = gen_api.generate(
                        send, prompt, cfg, model=model, timeout=300, retry=1,
                        image_size=(size_is_native.get(quality) if is_native else None),
                        total_timeout=GEN_BUDGET, aspect_ratio=aspect_for_size(base.size))
                    n_calls += 1
                    out = fit_output_to_aspect(out2, base.size)
                    if out.size != (W, H):
                        out = out.resize((W, H), Image.LANCZOS)
                    # 重试出来的图同样要把模型重画的背景换回原图（见上文说明）
                    try:
                        out = _normalize_raw_background(out, cur)
                    except Exception:                # noqa: BLE001
                        pass
                    _uncovered = intent_fabric.detect_uncovered_ratio(out, cur, coverage_union)
                except Exception as e:  # noqa: BLE001
                    sys.stderr.write(f"  [intent_v3] 重试失败: {e}\n")

            # 保险丝：重试后仍有漏画 → 逐组「补色不补纹」。
            # 2026-12-09 修复：旧实现用 _pbr_texture_pass 把 swatch 的 albedo
            # **平铺**进漏画区，成品出现硬边方格小样块（用户实测鞋头米白针织区）。
            # 新实现用 LAB 换色：保留原图明度（光影/缝线），只把色度拉向该组 swatch
            # 主色，绝不引入平铺纹理。逐组处理避免串色（一组的漏画用别组纹理补）。
            _cover_fallback = req.get("intent_v3_cover_fallback", True)
            if _cover_fallback and _uncovered > 0.10:
                try:
                    _cur_arr = np.asarray(cur, dtype=np.float32)
                    _out_arr = np.asarray(out, dtype=np.float32)
                    _mad = np.mean(np.abs(_out_arr - _cur_arr), axis=2)
                    _total_filled = 0
                    for _gi, _g in enumerate(b_groups):
                        _gm, _, _ = _group_mask(cur, _g)
                        if _gm is None or not _gm.any():
                            continue
                        # 该组漏画区 = 组内 & 几乎没动过的像素
                        _miss = (_mad < 8.0) & _gm
                        if not _miss.any():
                            continue
                        _garea = int(_gm.sum())
                        _mratio = float(_miss.sum()) / float(max(1, _garea))
                        # 2026-12-09 17:00：大片没画（>25% 面积）**不许用补色糊过去**。
                        # 16:54 鞋后跟就是这么毁的：模型整块没画 → 保险丝拿 swatch
                        # 主色 + 高频残差补了 17356px → 一块平色蜂窝贴片，用户看到
                        # 的就是"完全失败 + 一块面料小样"。这里先裁出来放大重画。
                        if _mratio > 0.25:
                            _lg = _intent_local_regen(
                                out, _g, _gm, (b_swatches[_gi]
                                               if _gi < len(b_swatches) else None),
                                cfg, model, timeout=240)
                            if _lg is not None:
                                out = _lg
                                _out_arr = np.asarray(out, dtype=np.float32)
                                _mad = np.mean(np.abs(_out_arr - _cur_arr), axis=2)
                                _miss = (_mad < 8.0) & _gm
                                if not _miss.any():
                                    continue
                                _mratio = float(_miss.sum()) / float(max(1, _garea))
                        _sw_rgb = (b_rgbs[_gi] if _gi < len(b_rgbs)
                                   else intent_fabric.mean_swatch_rgb(b_swatches[_gi]))
                        out = intent_fabric.fill_uncovered_color(
                            out, cur, _miss, _sw_rgb,
                            strength=float(req.get("intent_v3_cover_strength", 0.92)),
                            swatch_img=(b_swatches[_gi] if _gi < len(b_swatches)
                                        else None),
                            # 残差纹理只在"小补"时给；大片补色（重绘也失败）时关掉，
                            # 免得又贴出一块平铺小样。
                            texture=(float(req.get("intent_cover_texture", 1.0))
                                     * (0.0 if _mratio > 0.5 else 1.0)))
                        _total_filled += int(_miss.sum())
                    sys.stderr.write(
                        f"  [intent_v3] 漏画保险丝触发：逐组补色+纹理 {_total_filled}px\n")
                except Exception as _e:              # noqa: BLE001
                    sys.stderr.write(f"  [intent_v3] 保险丝跳过: {type(_e).__name__}: {_e}\n")

            # ── 2026-12-09 边缘改由选区 alpha 统一负责，这里只按 alpha 合成 ──
            # 回贴用 paste_union_u8：
            #   · expand（默认，全材质）＝ 核心选区 + _paste_pad 窄过渡；膨胀带
            #     （ring/fea）alpha=0 → 那圈保持原图，不贴任何面料小样。
            #     送 AI 的膨胀区不受影响（union/b_masks 仍是完整膨胀）。
            #   · strict（手动切回）＝ 同范围 + 屏障硬削（无 4px 羽化）。
            #   · 编织（15:37 起）＝ 与普通材质同一套回贴，无专属覆盖。
            # 记下「本批合并前」的累积图：下面的 _hard_freeze_outside 要用它当
            # 「选区外」的底图。旧的写法传 base（整单原图），一批以上时会把前面
            # 各批已生成的面料整片退回原图（混选串行时"后跟又变回原样"）。
            _cur_before_merge = cur
            # 2026-12-10 12:xx「膨胀带色差校正」已回退：11:41 实测该批加权覆盖
            # 157592px、模型在重试后满屏画毛，无法区分收益与副作用；色差问题
            # 待用更保守的口径重新设计（疑似主因是跨批次色调漂移，非环带-核心差）。
            cur = mask_ops.merge_hard(
                out, cur, paste_union_u8,
                alpha_override=paste_union_alpha)
            _ring_mode_txt = ("整圈按 AI 像素贴回(不门控)" if _expand_full
                              else ("整圈贴回" if _ring_fill else "不贴面料小样"))
            sys.stderr.write(
                f"  [intent_v3] merge_hard 回贴模式={_paste_mode} pad={_paste_pad}px "
                f"(AI引导膨胀={_ring_last}px 羽化={_fea_last}px，"
                f"膨胀带{_ring_mode_txt}"
                f"+自然延伸带 {_edge_ext_used}px"
                f")【膨胀不设本地限制】\n")
            # ── 2026-12-10 10:25 用户指令③ ──────────────────────────────
            # 「pbr 纹理是告诉 ai 每个选区中不同面料的纹理是怎么样，不要 albedo
            #   追加生成」。
            # 也就是说 PBR 的角色只有「参考/描述」：把 albedo / height / 法线作为
            # 参考图 + 文字物理描述交给模型，让它自己长出纹理；**不许**再把 albedo
            # 的高频花事后事注入成品（那是本地换皮，会和模型画的两套晶格打架，
            # 蓝色网眼的重影就是这个来的）。
            # 默认关闭注入；显式 fabric_pbr_inject=true 才执行（保留旧行为对照）。
            _pbr_inject = _w1(req, "fabric_pbr_inject", default=False)
            if _pbr_inject:
                try:
                    _pbr_cur, _pbr_meta = _pbr_texture_pass(cur, base, b_groups, req)
                    if _pbr_meta.get("enabled"):
                        cur = _pbr_cur
                        sys.stderr.write(
                            f"  [intent_v3] 面料PBR纹理注入（显式开启） pack="
                            f"{[m.get('pack') for m in _pbr_meta.get('groups', [])]}\n")
                except Exception as _e:  # noqa: BLE001
                    sys.stderr.write(
                        f"  [intent_v3] PBR纹理注入跳过: {type(_e).__name__}: {_e}\n")
            else:
                sys.stderr.write(
                    "  [intent_v3] PBR 仅作参考（不注入 albedo，纹理由模型生成）\n")
            # 保护区二次硬贴：完全放开时跳过，让膨胀覆盖的鞋带/内衬等保持 AI 改写
            if not _release_region:
                if protect_mask is not None:
                    cur = _restore_occluders(cur, base, protect_mask)
                elif occl is not None:
                    cur = _restore_occluders(cur, base, occl)
            last_prompt, legend_last, types_last = prompt, legend, b_types
            raw_last = out.copy()
            # region_last 跟随回贴范围（expand/strict=核心+pad，编织同此），
            # 供 _hard_freeze_outside 与 serial 回贴共用同一套边界。
            region_last = paste_union_u8 > 0
            # 柔和过渡已由 union 的 alpha 承担（fea 像素余弦）。这里再做羽化等于
            # 在渐变上再乘一个渐变，边缘会被二次压暗、看上去更"脏"。
            # feather=0 → 选区外严格等于原图，选区内按 alpha 走，边界就是那条余弦。
            region_feather_last = 0

        # ── 2026-12-08 全局修正：_hard_freeze_outside 对所有材质用膨胀 mask + 动态 feather ──
        # 之前只对 fur-like 特殊处理，其他材质（leather/mesh）的选区外也被硬削！
        # 现在所有材质都用 union（膨胀后的 mask）+ 动态 feather。
        # 2026-12-09 修正：底图用「本批合并前的累积图」而不是整单原图 ——
        # 否则一批以上时，前几批已生成的面料会被这一道整片退回原图。
        cur = _hard_freeze_outside(
            cur, _cur_before_merge, groups,
            feather=region_feather_last if region_last is not None else 4,
            mask_override=region_last)

        # ── 剪影外飞毛：软 alpha 背景还原（2026-12-07）──────────────────────
        # 严格冻结会把模型自然画出的飞毛整根削掉（表现为「毛贴在里面、边缘齐整」）；
        # 直接把选区外 RAW 整块贴回又会把近白背景像素一起带进来，产生白色块状晕和
        # 方形锯齿（实测 band 内 26,617px 的亮度中位数 243，真毛丝仅约 4,000px，
        # 阈值无法分离）。所以不再二选一：按「到剪影的距离 × 毛丝纹理 × 离白底多远」
        # 算连续 alpha，近鞋处完整保留 RAW 的飞毛，远处平滑落回原白底。
        # 2026-12-09「面料严格 + 飞毛放开」：飞毛外扩距离默认跟随送 AI 的
        # 大膨胀外沿 (ring+fea)，这样 AI 在膨胀区画出的毛丝能被完整带回来 ——
        # 这才是「膨胀」该留的地方。面料主体不受影响：region 仍是核心+3px
        # 严格回贴，膨胀区的实心面料在 _hard_freeze_outside 已冻回原图，
        # 飞毛只靠纹理/非白门控把毛丝贴回，不会把整块面料带出编辑边界。
        _fly_span = int(_ring_last or 0) + int(_fea_last or 0)
        # 2026-12-10 13:4x 修复（用户：缩小面料 → 毛也变短、膨胀也应很小）：
        # 旧口径 max(20, ring+fea) 让 x0.11 的细毛仍保留 42px 飞毛，
        # 成品在鞋头/鞋跟外糊出一圈长毛 —— 这正是"边界膨胀严重"的直接来源。
        # 现在飞毛距离直接跟随材质策略 flyaway_px_for_group
        # （= base × breach × 真实 scale）：x0.11 ≈ 6px，x1 ≈ 40px。
        _fly_by_scale = 0
        _fly_scale_max = 0.0
        try:
            _fly_cfg = fabric_gen_policy.load()
            for _fg in groups:
                _fly_by_scale = max(
                    _fly_by_scale,
                    int(fabric_gen_policy.flyaway_px_for_group(_fg, _fly_cfg)))
                try:
                    _fly_scale_max = max(
                        _fly_scale_max,
                        float(fabric_gen_policy._user_scale_of(_fg)))
                except Exception:                   # noqa: BLE001
                    pass
        except Exception:                       # noqa: BLE001
            _fly_by_scale = 0
        if _fly_scale_max <= 0:
            _fly_scale_max = 1.0
        # 2026-12-10 13:5x 用户：缩小面料 → 毛本来就短，不再保留强制飞毛带；
        # 只有 scale>=1（放大/原大）才按策略保留。
        # 2026-12-10 17:5x 用户撤回（毛类）：毛丝要连续、自由膨胀，不要一被缩小就
        # 把飞毛归零、在边界切出断口。毛类无论 scale 都按策略给飞毛；飞毛在白底侧
        # alpha 恒 0（build_flyaway_alpha），只沿非白鞋体表面延伸，不会脏白底。
        _any_fur_gen = any(
            k in ((_fg.get("mat_name") or "") + " " + (_fg.get("mat_category") or ""))
            for _fg in groups
            for k in ("毛", "皮草", "绒", "fur", "fleece"))
        if _fly_scale_max < 1.0 and not _any_fur_gen:
            _fly_default = 0
        elif _fly_by_scale > 0:
            _fly_default = max(4, min(72, _fly_by_scale))
        else:
            _fly_default = max(20, min(72, _fly_span))
        _fly_d = req.get("intent_v3_flyaway", _fly_default)
        try:
            _fly_d = max(0, min(72, int(_fly_d)))
        except (TypeError, ValueError):
            _fly_d = _fly_default
        _fur_last = any(t in ("fur_long", "fur_short", "fur_stripe", "fleece")
                        for t in types_last)
        # 2026-12-10 「条纹面料边缘错误」根因：上面这行旧版只认 fur_long/fur_short，
        # **横条毛（fur_stripe）不在名单里** → 横条毛组根本不走这条"按毛丝纹理给
        # alpha"的飞毛合成，选区外的外溢只能靠膨胀带的 0/1 二值 —— 于是在白底上
        # 贴出一整块条纹（不是毛丝），在白皮革边贴出一排梳齿状的边。
        # 用户 09:17 圈的两处（鞋头一坨条纹毛压在白底上、条纹与毛的交界是硬边）
        # 都是这一条造成的。横条毛与长毛在物理上同类（毛丝都在 1~2cm 尺度），
        # 缝线回注 (_seam_profile) 早就把它按长毛处理了，这里必须一起处理。
        # 2026-12-09 14:46 修复：串行（多组/混选）时飞毛软合成被整体跳过。
        # 旧条件是 `len(batches) == 1` —— 只要选区超过 1 个（本单 3 个：毛/黑网/白网）
        # 就永远不跑，毛草边缘被严格冻结齐齐切断，正是用户说的
        # 「常规面料边界膨胀又没了」。放开限制，但背景必须用**本批合并前**的累积图
        # （_cur_before_merge），不能用整单原图 base，否则前面几批的成品会被退回原样。
        _fly_band = None
        if _fly_d > 0 and raw_last is not None and _fur_last:
            # 2026-12-09 16:33 修复（用户截图：网眼边缘一圈平滑灰带 / 网眼像贴片）：
            # restore_background_keep_flyaway 内部是 `out = raw*a + base*(1-a)`
            # —— **整张图**都会被「RAW 与底图」重新混合。旧写法在 len(batches)==1
            # 时传整单原图 base，但串行每个子请求都只有 1 组，于是毛料组一跑，
            # 别组（黑色网眼）与毛料交界那一圈就被混成「原图粉色网眼/浅皮革 × 毛」
            # 的中间色，表现为一条均匀、无毛丝结构的平滑灰带 —— 网眼看起来像贴片。
            # 底图必须与 _hard_freeze_outside 保持一致，用「本批合并前的累积图」：
            # 远景背景在累积图里本就等于原图，行为不变；已生成的别组面料则被保留。
            _fly_bg = _cur_before_merge
            # 毛丝允许在相邻表面（非白：别的面料/鞋体）上再延伸几 px，
            # 否则一到接缝就被切成直线（用户 14:53「边界还是存在裁切」）。
            # 2026-12-10 10:0x 实测撤回：这条带子踩的是**鞋体表面**，
            # 拉到 43px 满值时整鞋发毛、鞋带与鞋头白网被盖住（用户：「不如不改」）。
            # 回到 12px；白底那侧「膨胀被裁」另由 build_flyaway_alpha 的
            # 白底判定修复（245→239）解决，不靠这条加宽。
            _surf_d = req.get("intent_v3_fur_surface_px", 12)
            try:
                _surf_d = max(0, min(int(_fly_d), int(_surf_d)))
            except (TypeError, ValueError):
                _surf_d = 12
            try:
                cur = intent_fabric.restore_background_keep_flyaway(
                    cur, raw_last, _fly_bg, region_last, protect_mask,
                    max_d=_fly_d, surface_d=_surf_d)
                sys.stderr.write(
                    f"  [intent_v3] 软 alpha 保留飞毛 max_d={_fly_d}px "
                    f"表面延伸={_surf_d}px"
                    f"（背景=本批前累积图，已生成别组面料保留）\n")
            except Exception as e:  # noqa: BLE001
                sys.stderr.write(f"  [intent_v3] 飞毛软合成失败，保持严格冻结: {e}\n")
            # 保护部件最后硬贴：完全放开时跳过，允许毛/面料覆盖款式结构
            if not _release_region:
                if protect_mask is not None:
                    cur = _restore_occluders(cur, base, protect_mask)
                elif occl is not None:
                    cur = _restore_occluders(cur, base, occl)
            # 网布结构硬贴回（与前端预览一致）：本批不是网布目标时，
            # 鞋头网布/侧网眼/领口网布永远保持原图，模型越界也不会留下条纹。
            if _mesh_protect_mask is not None:
                try:
                    cur = _restore_occluders(cur, base, _mesh_protect_mask)
                except Exception as _e:         # noqa: BLE001
                    sys.stderr.write(
                        f"  [intent_v3] 网布结构还原失败: {type(_e).__name__}: {_e}\n")
            # 2026-12-09 16:26 修复（用户：「边界膨胀被裁」）：
            # 串行合并只能用「**真实合成过**的像素」当范围。region_last 只是核心
            # +pad+14px 门控带，43px 飞毛全在它外面 —— 合并那一刀会把毛丝整条削掉，
            # 成品边界又变回硬边。这里把「相对合并前底图确实变了」的那一圈毛丝记下来
            # 随 merge_mask 回传。统计放在保护部件回贴**之后**：被鞋带/内衬还原掉的
            # 像素不该算进外溢带。只用差异像素是关键：送 AI 的膨胀引导区里 AI 没画的
            # 像素差异为 0，不会被带出去，因此不会重现 16:08「把底图盖回前一组毛料」。
            try:
                if region_last is not None:
                    _a_fly = np.asarray(cur.convert("RGB"), dtype=np.int16)
                    _b_fly = np.asarray(_fly_bg.convert("RGB"), dtype=np.int16)
                    if _a_fly.shape == _b_fly.shape:
                        _dfy = np.abs(_a_fly - _b_fly).max(axis=2) > 4
                        _lim = mask_ops.dilate_bool(
                            region_last, int(_fly_d) + int(_surf_d) + 8)
                        _cand = _dfy & _lim & ~region_last
                        if _cand.any():
                            _fly_band = _cand
                            sys.stderr.write(
                                f"  [intent_v3] 飞毛外溢带 {int(_cand.sum())}px "
                                f"（并入合并范围，串行不再削掉）\n")
            except Exception as e:  # noqa: BLE001
                sys.stderr.write(f"  [intent_v3] 飞毛带统计跳过: {e}\n")
                _fly_band = None
        if cur.size != (W, H):
            cur = cur.resize((W, H), Image.LANCZOS)

        # ── 2026-12-09「选区强制生成」硬保障（force coverage guard）──────────
        # 用户要求：编辑完并填入面料小样的选区，成品里必须有这块面料，
        # 不允许出现「选区编辑好了、成品却没生成」。
        #
        # 为什么前面的机制不够：
        #   · 重试 >25% / 保险丝 >10% 都是「按整体比例」触发 —— 一个面积占比
        #     很小的选区（比如后跟小拼片）整块被漏掉时，整体漏画率可能只有 5%，
        #     两个机制都不触发，该选区就永远是原图。
        #   · 串行时每组是独立子请求，批次之间互不知情，更容易整组丢掉。
        #
        # 这里改为**逐组硬保证**：每组核心选区单独度量覆盖率，低于 min_cov
        # 就强制用该组 swatch 主色 + 原图光影补齐（零纹理平铺、不留硬边），
        # 保证「每个填了面料的选区都真的换上了该面料」。
        _force_on = req.get("intent_force_region", True) is not False
        if _force_on:
            try:
                _base_arr_f = np.asarray(base.convert("RGB"), dtype=np.float32)
                _floor = float(req.get("intent_force_min_cov", 0.85))
                _report = []
                # 逐组核验「最终成品」：用 groups 全量重算核心选区，
                # 不依赖批次变量 —— 多批（3+ 组）时也要保证每一组都生成。
                for _fgi, _fg in enumerate(groups):
                    _fcm, _, _ = _group_mask(base, _fg)
                    if _fcm is None or not np.any(_fcm):
                        _report.append(f"R{_fgi + 1}:选区为空(跳过)")
                        continue
                    _farea = int(_fcm.sum())
                    _fcur = np.asarray(cur.convert("RGB"), dtype=np.float32)
                    _fmad = np.mean(np.abs(_fcur - _base_arr_f), axis=2)
                    # 覆盖率：核心区内「真的被改过」的像素占比
                    _fcov = float(np.sum((_fmad >= 6.0) & _fcm)) / float(_farea)
                    if _fcov >= _floor:
                        _report.append(f"R{_fgi + 1}:{_fcov:.0%}")
                        continue
                    # 未达标 → 强制补足该组面料（颜色 + 纹理 + 原图光影）
                    _fsw = None
                    _fsi = None
                    try:
                        _fsi = self._decode_image(_fg.get("fabric") or "")
                        if _fsi is not None:
                            _fsw = intent_fabric.mean_swatch_rgb(_fsi)
                    except Exception:                  # noqa: BLE001
                        pass
                    if _fsw is None:
                        # 材质页只送文字规格、没有小样像素：猜一个颜色糊上去
                        # 就是用户看到的"颜色不对"。这里宁可如实报缺。
                        _report.append(f"R{_fgi + 1}:{_fcov:.0%}→缺料(无小样可补)")
                        continue
                    # 2026-12-09 17:28 用户：「鞋后跟的面料生成效果完全失败」「膨胀边界
                    # 不要出现面料小样」。根因就在这一段：覆盖率只有 61% 时直接
                    # `fill_uncovered_color(texture=1.0)` 把 swatch 原样平铺进去，
                    # 补出来的就是一块平色蜂窝贴片 —— 既是"完全失败"，也是"面料小样"。
                    # 现在：大片没画（<60%）先裁出来放大重画（_intent_local_regen），
                    # 让模型在放大后的画面里真的画一遍；只有重绘也失败才补色，
                    # 且补色默认**不带平铺纹理**（texture=0 = 只搬 LAB 色度，
                    # 保留原图明暗/缝线），彻底不再出现"小样块"。
                    _fcov0 = _fcov
                    # 2026-12-11 09:3x 用户：「三款都不符合，091728 漏一大块」。
                    # 旧阈值 0.6：漏画 60%~85%（该次 80%）直接走下面的「补色不补纹」，
                    # swatch 平均灰糊成平色块 —— 看着就是"大片灰白没填毛"。
                    # 现在：只要没到强制门槛 _floor 就先裁出重画，让模型真画一遍毛；
                    # 只有重画也够不着才退回补色（补色仍不带平铺纹理）。
                    _regen_floor = float(req.get("intent_regen_floor", _floor))
                    if _fcov < _regen_floor:
                        _lg = _intent_local_regen(
                            cur, _fg, _fcm, _fsi, cfg, model, timeout=240)
                        if _lg is not None:
                            cur = _lg
                            _fcur = np.asarray(cur.convert("RGB"), dtype=np.float32)
                            _fmad = np.mean(np.abs(_fcur - _base_arr_f), axis=2)
                            _fcov = float(np.sum((_fmad >= 6.0) & _fcm)) / float(_farea)
                            if _fcov >= _floor:
                                _report.append(
                                    f"R{_fgi + 1}:{_fcov0:.0%}→{_fcov:.0%}(局部重绘)")
                                continue
                    _fneed = (_fmad < 6.0) & _fcm
                    cur = intent_fabric.fill_uncovered_color(
                        cur, base, _fneed, _fsw,
                        strength=float(req.get("intent_force_strength", 0.95)),
                        smooth_lum=5.0, swatch_img=_fsi,
                        texture=float(req.get("intent_cover_texture", 0.0)))
                    _fcur = np.asarray(cur.convert("RGB"), dtype=np.float32)
                    _fmad = np.mean(np.abs(_fcur - _base_arr_f), axis=2)
                    _fcov2 = float(np.sum((_fmad >= 6.0) & _fcm)) / float(_farea)
                    _report.append(f"R{_fgi + 1}:{_fcov0:.0%}→{_fcov2:.0%}(补色不补纹)")
                sys.stderr.write(
                    "  [intent_v3] 选区强制保障 " + " | ".join(_report) + "\n")
            except Exception as _fe:                  # noqa: BLE001
                sys.stderr.write(
                    f"  [intent_v3] 强制保障跳过: {type(_fe).__name__}: {_fe}\n")

        # ── 2026-12-09 需求②：缝线 / 结构物理一致性回注 ──────────────────
        # 面料替换后，新料会把原鞋面的走线、拼缝、压边阴影抹平，或让印花无视
        # 缝线一路铺过去 —— 视觉上「面料和鞋结构打架」，像一张贴纸盖住了结构，
        # 不符合物理规律。这里把原图缝线/沟槽的相对明暗乘回成片的新面料上：
        # 面料的颜色/纹理/图案全部保留，缝线的位置、走向、压痕重新出现。
        # 只在「确实被改写」的像素上回注（mad>=3），原图未动处不会被二次压暗。
        if req.get("intent_seam_guard", True) is not False:
            try:
                _ba = np.asarray(base.convert("RGB"), dtype=np.float32)
                _ca = np.asarray(cur.convert("RGB"), dtype=np.float32)
                _changed = np.mean(np.abs(_ca - _ba), axis=2) >= 3.0
                # 2026-12-09 15:37 用户定：删除编织的缝线回注豁免，
                # 编织与所有材质一样参与缝线回注（不再按材质排除任何区域）。
                if _changed.any():
                    _ss, _sd = _seam_profile(
                        types_last, float(req.get("intent_seam_strength", 0.8)))
                    if _ss > 0:
                        cur = _seam_structure_guard(
                            cur, base, _changed, strength=_ss, min_depth=_sd)
                        sys.stderr.write(
                            f"  [intent_v3] 缝线回注 材质={types_last} "
                            f"strength={_ss:.2f} min_depth={_sd:.2f}\n")
            except Exception as _sg:                 # noqa: BLE001
                sys.stderr.write(f"  [intent_v3] 缝线回注跳过: {type(_sg).__name__}: {_sg}\n")

        # ── 2026-12-09 颜色校正（鞋头颜色错误）——最终一道 ────────────────
        # 放在所有后处理（飞毛软合成 / 强制补色 / 缝线回注）之后，避免被
        # restore_background_keep_flyaway 用未校正的 raw 覆盖回去。
        # 逐组把选区内已生成像素的色度拉向该组 swatch 主色，保留明度/纹理；
        # 严格限于该组核心 mask，不越界、不串色。
        if req.get("intent_color_lock", True) is not False:
            _cs = 0
            # 2026-12-09 15:37 用户定：删除编织的颜色校正豁免，
            # 编织与所有材质一样按 swatch 主色做色度校正。
            for _gi, _gg in enumerate(groups):
                # 2026-12-10 16:1x A 方案：多色皮草/条纹不做“拉向小样均值”的
                # 色度校正——均值是棕色，会把浅蓝/白条拉成偏紫/偏褐。
                _ti_c = str(b_types[_gi]) if _gi < len(b_types) else ""
                if NATURAL_FABRIC_GEN and ("stripe" in _ti_c or "fur" in _ti_c):
                    sys.stderr.write(
                        f"  [intent_v3] 颜色校正跳过 R{_gi + 1}"
                        f"（A方案：多色皮草/条纹保留小样本色）\n")
                    continue
                _cm, _, _ = _group_mask(cur, _gg)
                if _cm is None or not _cm.any():
                    continue
                _fab_i = self._decode_image(_gg.get("fabric") or "")
                if _fab_i is None:
                    continue
                cur = intent_fabric.correct_region_color(
                    cur, base, _cm, intent_fabric.mean_swatch_rgb(_fab_i),
                    strength=float(req.get("intent_color_lock_strength", 0.85)))
                _cs += 1
            if _cs:
                sys.stderr.write(f"  [intent_v3] 颜色校正 {_cs} 组 (强度 "
                                 f"{float(req.get('intent_color_lock_strength', 0.85))})\n")

        # 2026-12-09 边界亮线缝合：成品里沿选区边缘的米白细线（1~3px）。
        # 用户 13:40 截图："鞋头面料与长毛面料之间存在白色线条没有相互羽化"。
        # 只命中「边界窄带 + 亮度 >=205 + 明显高于局部均值 + 低饱和」的细线像素，
        # 用邻近真实颜色扩散覆盖；银灰毛尖（~190）达不到亮度门限，不会被抹平。
        if req.get("intent_heal_seam", True) is not False:
            _hs_total = 0
            for _hgg in groups:
                _hm2, _, _ = _group_mask(cur, _hgg)
                if _hm2 is None or not _hm2.any():
                    continue
                try:
                    cur, _nh2 = mask_ops.heal_bright_seam(cur, _hm2)
                    _hs_total += int(_nh2 or 0)
                except Exception as _eh2:          # noqa: BLE001
                    sys.stderr.write(
                        f"  [intent_v3] 边界亮线缝合跳过: {type(_eh2).__name__}: {_eh2}\n")
            if _hs_total:
                sys.stderr.write(f"  [intent_v3] 边界亮线缝合 {_hs_total}px\n")

        # 2026-12-09 去线兜底：清除成品里残留的高亮引导轮廓线（蓝/青虚线）。
        # 2026-12-09 扩到全材质：之前只给编织跑，普通材质成品里就留着这条引导线
        # （用户 13:40 截图：条纹毛与长毛之间一条白线没羽化）。判据是「轮廓窄带
        # + 高饱和 + 近调色板纯色」，面料本体（华夫格蓝/条纹棕）不在窄带内，不受影响。
        if req.get("intent_clean_guide", True) is not False:
            try:
                _gms = [groups[_i].get("mask") for _i in range(len(groups))
                        if groups[_i].get("mask") is not None]
                if _gms:
                    # band_px=9：局部重绘（_intent_local_regen）出来的引导轮廓常常
                    # 落在选区边界外 3~8px（重绘用的是放大裁剪框），旧 5px 窄带
                    # 抓不到 → 成品上留一圈橙/绿细线（用户 13:22 圈出的鞋头金线、
                    # 领口绿线）。放宽到 ±9px，阈值仍在 clean_guide_outline 内。
                    cur, _nclr = intent_fabric.clean_guide_outline(
                        cur, base, _gms, band_px=9)
                    if _nclr:
                        sys.stderr.write(
                            f"  [intent_v3] 清除残留引导轮廓线 {_nclr}px\n")
            except Exception as _cg:            # noqa: BLE001
                sys.stderr.write(f"  [intent_v3] 去线兜底跳过: {type(_cg).__name__}: {_cg}\n")

        # 2026-12-09 17:00 调试落盘：设了 FABRIC_DEBUG_DIR 就把「AI 原图 / 成品 /
        # 本次 prompt」写出来。用户反馈"看图才知道对不对"，靠指标判断已经错过两次，
        # 以后每轮改动都用真实出图自查，不再让用户当测试员。
        try:
            _dbg_dir = os.environ.get("FABRIC_DEBUG_DIR")
            if _dbg_dir:
                os.makedirs(_dbg_dir, exist_ok=True)
                _stamp = time.strftime("%H%M%S")
                _tag = f"{_stamp}_{types_last[0] if types_last else 'g'}"
                cur.save(os.path.join(_dbg_dir, f"out_{_tag}.png"))
                if raw_last is not None:
                    raw_last.save(os.path.join(_dbg_dir, f"raw_{_tag}.png"))
                with open(os.path.join(_dbg_dir, f"prompt_{_tag}.txt"),
                          "w", encoding="utf-8") as _df:
                    _df.write(last_prompt or "")
                if region_last is not None:
                    Image.fromarray(
                        (region_last.astype(np.uint8) * 255)).save(
                            os.path.join(_dbg_dir, f"region_{_tag}.png"))
        except Exception as _de:                   # noqa: BLE001
            sys.stderr.write(f"  [intent_v3] 调试落盘跳过: {type(_de).__name__}: {_de}\n")

        log_gen_request("INTENT3IMG", t0, {
            "size": [W, H], "groups": len(groups), "model": model,
            "n_images": len(groups) + 2, "n_calls": n_calls,
            "alpha": alpha, "mat_types": types_last,
            "protect_px": int(protect_mask.sum()) if protect_mask is not None else 0,
            "gen_ms": round((time.time() - t0) * 1000),
        })
        # 2026-12-09 16:26 修复（用户：「边界膨胀被裁」/「鞋跟生成失败」）：
        # 合并范围 = 紧回贴区 region_last ∪ **真实合成过的飞毛外溢带**（见上）。
        _merge_arr = None
        if region_last is not None:
            _merge_arr = region_last.copy()
            if _fly_band is not None and _fly_band.any():
                _merge_arr = _merge_arr | _fly_band
        return self._json({
            "ok": True,
            "image": self._b64png(cur),
            "image_raw": (self._b64png(raw_last) if raw_last is not None else None),
            "prompt": last_prompt,
            "regions": ", ".join(g.get("name") or "material" for g in groups),
            "ms": round((time.time() - t0) * 1000),
            "gen": {"provider": cfg.get("provider"), "model": model,
                    "size": list(cur.size), "n_calls": n_calls},
            "pipeline": "intent_v3",
            "mat_types": types_last,
            "color_legend": legend_last,
            "prompt_chars": len(last_prompt),
            # 2026-12-09 修复：回传膨胀后的有效选区，供 serial 合并时精确回贴。
            # region_last 是「原始选区按材质 pad 膨胀后」的 bool mask，
            # serial 用它而非原始 mask，膨胀覆盖才不会被削掉（问题①），
            # 且它恒不为 None（问题③：某组只有 polys 时原始 mask 为 None 会整张替换）。
            "region_mask": (self._b64png(Image.fromarray(
                (region_last.astype(np.uint8) * 255), mode="L"))
                if region_last is not None else None),
            # 2026-12-09 16:26 修复（用户：「边界膨胀被裁」/「鞋跟生成失败」）：
            # 合并范围 = 紧回贴区 region_last ∪ **真实合成过的飞毛外溢带**。
            # 不能用送 AI 的膨胀并集 union：union 里 AI 没画的像素仍是上一组底图
            # （alpha=0），拿它合并会把底图盖回前一组刚生成的毛料 —— 16:08 那次
            # 「只剩一圈灰边」就是这么来的。飞毛带只含差异像素，天然安全。
            "merge_mask": (self._b64png(Image.fromarray(
                (_merge_arr.astype(np.uint8) * 255), mode="L"))
                if _merge_arr is not None else None),
        })

    def _generate_weight_direct(self, base: Image.Image, groups: list,
                                req: dict, t0: float):
        """
        权重直传：后端零图像处理。

        送给模型的图片全部是原样：
          1) 用户上传的鞋图（缓存里的原图，一个像素不动）
          2) 视觉锚点：面料/色系页用前端按数值渲染的选区预览；
             图案页改由服务端确定性渲染（_pattern_anchor_image）——
             同一套 scale/rot 语义，且图案天然带原图光影，锚点更接近成片
          3) 用户选的面料小样（dataURL 解出来，一个像素不动）
          4) 用户选区生成的黑白 mask（白=可换、黑=冻结）

        「权重」= 缩放 / 旋转 / 明暗 / 区域占比 / 材质 / 实测母题周期，全部写进
        提示词，由模型自己理解。不调 _composite，不命中本地 PBR，不结构精炼，
        不做区域回贴，不做阶段一/阶段二，模型输出直接作为成品返回。
        """
        W, H = base.size
        quality = str(req.get("quality") or GEN_QUALITY).lower()
        regions = "、".join(g.get("name") or "material" for g in groups) or "标记区域"
        extra = (req.get("prompt_extra") or "").strip()
        # 色系替换：只改颜色/渐变，保留原有材质纹理。走专用提示词与施工单，
        # 面料的 scale / 母题 / 材质块 / AO 全部不适用。
        # 图案替换：保留原材质，只把印花换成目标图案；复用面料平铺锚点，但提示词独立。
        # 严格以请求标志分流：三个页面各传自己的标志，绝不靠选区内容推断。
        pattern_mode = bool(req.get("pattern_mode"))
        color_mode = bool(req.get("color_mode")) and not pattern_mode
        # 材质库预埋提示词：库条目自带专用生成指令（例：透明橡胶大底）。
        # 单组使用时整套默认文案换成它；多组不启用 —— 一套「单区域」文案套到
        # 多个选区上会互相串味，宁可退回通用文案。
        _preset_txt = ""
        # 2026-12-08：材质页要支持【多组】，每组用自己的材质提示词。原来只在单组时
        # 取 _preset_txt，多组时全空 → 每组都退回送小样 → AI 照抄填入的材质图。
        # 这里改成逐组收集 mat_prompts[i]（单组时同时填 _preset_txt 保持下游兼容）。
        _mat_prompts: list[str] = []
        if pattern_mode:
            # 材质页查库兜底表：切页快照曾丢 prompt / 旧 localStorage 数据没带时，
            # 按 mat_name / pbr_pack 从材质库把预埋提示词查回。只读，不影响图案/面料页。
            _mat_lib = None
            if req.get("material_mode"):
                try:
                    _idx_path = os.path.join(ROOT, "web", "materials", "index.json")
                    with open(_idx_path, "r", encoding="utf-8") as _fh:
                        _mat_lib = json.load(_fh)
                except Exception as _e:                # noqa: BLE001
                    sys.stderr.write(f"  [材质兜底] 打开材质库失败: {type(_e).__name__}: {_e}\n")
            for _gi, _g in enumerate(groups):
                _t = str(_g.get("mat_prompt") or "").strip()
                _nm = str(_g.get("mat_name") or "").strip()
                _pk = str(_g.get("pbr_pack") or "").strip()
                _hit = None
                if _mat_lib is not None:
                    for _it in (_mat_lib if isinstance(_mat_lib, list) else []):
                        if (_pk and _it.get("pack") == _pk) or (_nm and _it.get("name") == _nm):
                            _hit = _it
                            break
                if _hit:
                    # 库优先（2026-12-08 14:40）：材质库条目是提示词的权威源。
                    # 前端把 prompt 快照在选区里，改完库文案后旧选区仍带旧 prompt
                    # （例如高透亚克力旧文案让 AI 在透明跟里画 screws/pins/inner rods）。
                    # 只要能按 pack/name 匹配到库条目，就用库里的最新 prompt 覆盖快照，
                    # 用户刷新后直接生成即可，不必重新填材质。匹配不到才用前端快照 / 兜底。
                    if _hit.get("prompt"):
                        _lib_t = str(_hit["prompt"]).strip()
                        if _lib_t != _t:
                            sys.stderr.write(
                                f"  [材质库优先] 组{_gi+1}「{_nm or _pk}」用库内最新 prompt "
                                f"覆盖前端快照（{len(_t)}→{len(_lib_t)} 字符）\n")
                        _t = _lib_t
                elif not _t:
                    sys.stderr.write(
                        f"  [材质兜底] 组{_gi+1} mat_prompt 为空且库中无匹配，留待最小指令兜底\n")
                _mat_prompts.append(_t)
            if len(groups) == 1:
                _preset_txt = _mat_prompts[0] if _mat_prompts else ""
        # 材质替换页（material_mode）：整条链路只认「原图 + 选区边界 + 材质提示词」，
        # 任何参考图都不送 —— 送什么模型就照抄什么，照片会被临摹成形状。
        _mat_page = bool(pattern_mode and req.get("material_mode"))
        # 纯文字材质：材质页 + 单组 + 该条目自带完整文字规格时，只送
        # 「原图 + 选区 mask + 这段文字」，小样与铺图锚点一律不送。
        # 为什么要停送小样：模型看到材质照片会照着临摹——参照件的外形、比例、
        # 结构（罗纹/镂空/五金）一起被搬过来，成品必然「形变」。纯文字 + 刚性
        # mask 才能只改表面、不动几何。
        # 2026-12-08：不再要求条目显式标 text_only —— 材质页里 15 条材质库条目
        # 全部自带文字规格，只要进了材质页就按纯文字走（用户口径：材质页不要
        # 参考选区里填的内容，只要原图、边界、提示词）。图案页完全不受影响。
        # 2026-12-08 彻底化：材质页【任意组数】强制纯文字通道，不再依赖 _preset_txt
        # 非空，也不再限单组。用户口径：每个材质图只是提示词的载体，填入选区=告诉
        # AI 该区域用哪段文字规格，不是让 AI 临摹那张图；交给 AI 的只有原图 + 各区
        # mask。所以只要进材质页，每组的 sfig 恒为 0 —— 绝不送小样/参考图/锚点，
        # 杜绝照抄纹理（玳瑁黑斑）。图案页（_mat_page=False）完全不受影响。
        _text_only = bool(_mat_page)
        if _text_only:
            # 2026-12-08 彻底断源（后端硬闸）：材质替换页绝不接收任何材质图像素。
            # 材质图只是「提示词的载体」，填入选区=告诉 AI 该区用哪段文字规格，
            # 不是让 AI 临摹那张图。参考图（如蓝胶钉大底的蓝色胶钉）一旦以 fabric
            # base64 混进来，后端多处会解码/取色/做锚点，蓝色就可能渗进成品。
            # 这里在任何送图/后处理之前，把材质页所有组的 fabric 物理清空 ——
            # 即使前端漏传或旧缓存页面带有 fabric，也无法进入生成链路。
            for _g0 in groups:
                if isinstance(_g0, dict):
                    _g0["fabric"] = None
            sys.stderr.write(
                "  [材质断源] 已清空所有组 fabric（材质图不送 AI，只留原图+mask+提示词）\n")
            for _gi, _g in enumerate(groups):
                if _gi < len(_mat_prompts) and _mat_prompts[_gi]:
                    continue
                # prompt 仍为空（自定义上传材质、库里没名字匹配）：给一句最小文字指令，
                # 用 mat_name 告诉模型改成什么，避免纯 mask 没有材质描述而原地不动。
                _nm = str(_g.get("mat_name") or "").strip()
                _min = (
                    "Edit ONLY the pixels inside this region's mask of image 1, re-material "
                    "them as " + (_nm or "the requested material")
                    + ". Figure 1 is the untouched master for lighting, geometry and context; "
                    "keep the selected part's exact shape and everything outside the mask "
                    "pixel-identical. No reference image is attached — build the surface purely "
                    "from this description and make it belong to the shoe in Figure 1. "
                    "ZERO geometry change, no pattern, no line art, no copied texture."
                )
                while len(_mat_prompts) <= _gi:
                    _mat_prompts.append("")
                _mat_prompts[_gi] = _min
                sys.stderr.write(
                    f"  [材质纯文字] 组{_gi+1} 无预埋 prompt，用 mat_name 生成最小指令: {_nm!r}\n")
            if len(groups) == 1:
                _preset_txt = _mat_prompts[0]
        # 三期步骤 3-2：非覆盖部件禁入。大底/中底/鞋带/内衬不支持印花，
        # 用户误选会把图案印到橡胶大底纹路上，必然穿帮。成本低，默认开。
        # 预埋提示词例外：这类材质的指令本身就是「只改大底/鞋带」，护栏反而会拦住。
        if pattern_mode and not _preset_txt and _pat_sw(req, "pattern_part_guard"):
            _NON_COVERABLE = {"outsole", "midsole", "sole_edge", "lace",
                              "lining", "鞋带", "大底", "中底", "内衬"}
            bad = []
            for _g in groups:
                _parts = set(str(x).strip().lower()
                             for x in (_g.get("part_names") or [])
                             if x)
                if _parts and _parts <= _NON_COVERABLE:
                    bad.append(_g.get("name") or "未命名选区")
            if bad:
                return self._json({
                    "ok": False,
                    "msg": "大底/中底/鞋带等部件不支持印花，请重新选择鞋面区域"
                           f"（{('、'.join(bad))}）",
                }, 400)

        # 图案二期灰度开关（默认关）：把 req 层开关折算到每组的渲染 spec，
        # 由 pattern_bridge → pattern_render 消费。关掉时字段为 False，行为同改造前。
        if pattern_mode:
            _p2_flags = {
                "linear": _pat_sw(req, "pattern_linear"),
                "cyl_wrap": _pat_sw(req, "pattern_cyl_wrap"),
                "erase_old_print": (_pat_sw(req, "pattern_erase_old")
                                    and any(g.get("erase_old_print") for g in groups)),
            }
            try:
                _p2_flags["cyl_wrap_k"] = float(req.get("pattern_cyl_wrap_k", 0.55))
            except Exception:                                   # noqa: BLE001
                _p2_flags["cyl_wrap_k"] = 0.55
            for _g in groups:
                for _k, _v in _p2_flags.items():
                    _g[_k] = _v
        # C1 强度：色系页独有，面料页恒 0（面料自带颜色，没有「染准」这回事）
        c1_strength = 0.0
        if color_mode:
            try:
                c1_strength = float(req.get("c1_strength", C1_DEFAULT))
            except Exception:                                  # noqa: BLE001
                c1_strength = C1_DEFAULT

        # 配置 / 模型 / 探活：与正常生图一致，内网不可达要给出明确报错。
        try:
            cfg = gen_api.load_config(GEN_CFG_PATH)
            if cfg.get("provider") in ("narwhal", "local"):
                st = gen_api.narwhal_status(timeout=1.2)
                if not st.get("ok"):
                    log_gen_request("NET_DOWN", t0, {
                        "size": list(base.size), "groups": len(groups),
                        "status": st,
                    })
                    return self._json({
                        "ok": False, "net_error": True,
                        "msg": "未连接内网或生图服务不可达，请先连接公司内网再生成",
                    })
                model = "NARWHAL"
            else:
                model = req.get("model") or _resolve_model(GEN_MODEL, quality)
            timeout = int(req.get("timeout", 300))
        except Exception as e:                                   # noqa: BLE001
            return self._json({"ok": False, "msg": f"生图配置失败: {e}"}, 502)

        # 逐组三图配对 —— 多选区准确性的核心改造。
        #   每组 = TARGET（只有这一组换好面料的原图） + SWATCH（该组面料小样）
        #          + MASK（只有这一组是白的独立选区图），三张紧挨着按组顺序送。
        # 废弃旧做法：一张合并 mask + 一张彩色 REGION ID MAP + N 张面料分开列。
        # 多组时模型要在十几张图里自己猜「哪块归哪块布」，必然串味 / 透底 / 漏组。
        images = [base.copy()]          # Figure 1：未换面料的原图，几何与光影母版
        # 图案页的锚点优先由服务端确定性渲染（见下方 _pattern_anchor_image），
        # 这里解出来的前端预览只作兜底：引擎不可用/选区为空时才用它。
        # 前端已不再为图案页上传 preview（省掉 8.2MB 请求体），老客户端仍兼容。
        try:
            pv = (self._decode_image(req.get("preview") or "")
                  if req.get("preview") else None)
        except Exception:
            pv = None
        _pv_src = "前端预览" if pv is not None else "无"
        if pv is not None and pv.size != (W, H):
            try:
                pv = pv.resize((W, H), Image.LANCZOS)
            except Exception:
                pv = None

        # 选区外扩：先按原始 groups 算好每组的扩后 mask（相邻组互斥归属），
        # 送 AI 的独立 mask 用它，贴回边界也用它，两处必须一致。
        if color_mode:
            radius = max(COLOR_EXPAND_MIN,
                         min(COLOR_EXPAND_MAX, round(min(W, H) * COLOR_EXPAND_RATIO)))
        else:
            radius = max(REGION_EXPAND_MIN,
                         min(REGION_EXPAND_MAX, round(min(W, H) * REGION_EXPAND_RATIO)))
        # W1 color_tight_ring：色系外扩环 12~28px → G2 推荐 4~8px；
        # W2 fabric_tight_ring：面料外扩环 → G2 推荐 2~3px；
        # 前端显式 expand_radius 仍优先（它是最上层意图），不覆盖。
        if req.get("expand_radius") is None:
            if color_mode and _w1(req, "color_tight_ring"):
                radius = mask_ops.ring_width_for(base.size, mode="color")
            elif not color_mode and not pattern_mode and _w1(req, "fabric_tight_ring"):
                radius = mask_ops.ring_width_for(base.size, mode="fabric")
        # 前端可显式覆盖缓冲圈宽度（0=关闭扩边）
        try:
            if req.get("expand_radius") is not None:
                radius = max(0, min(64, int(req["expand_radius"])))
        except Exception:
            pass
        # ---- 选区对位补齐：先用原图结构把「手画的选区」校正一次 ----
        # 手画的选区永远不完美：贴边处少几个像素（换完留一条原色毛边）、
        # 顺手勾出去吃到中底/鞋带（那几块被洗白）。这里用原图的结构分割
        # 做两件事：① 剔除越过面板边界的部分；② 补回同面板内贴边的漏选小块。
        # 送进模型的白块从此是「真实的面板边界」，而不是用户手的抖动。
        #
        # 色系页同样要跑（用户口径：「选区没编辑到位的地方，AI 要补全」）：
        #   差别只在半径 —— 面料页是「补手抖的 3px」，色系页是「补整条漏在
        #   面板外面的边」，所以给 0.045×短边（1800 图约 80px）。
        #   手改过形状的组一律跳过，否则会把用户特意抠掉的那块长回来。
        refine_meta = {"enabled": False}
        if req.get("mask_refine", True) and structure_expand:
            try:
                _mode = str(req.get("mask_refine_mode") or "gaps")
                _rad = int(req.get("mask_refine_radius") or 0)
                if color_mode:
                    _mode = "gaps"          # 色系页只补不裁，绝不删用户选中的部分
                    if not _rad:
                        _rad = int(max(10, min(110, round(min(W, H) * 0.045))))
                groups, refine_meta = _structure_align(
                    self._image_bytes(base), base, groups,
                    mode=_mode, radius_px=_rad, skip_edited=True,
                    snap_unrecognized=(color_mode and _w1(req, "snap_unrecognized")))
                if refine_meta.get("enabled"):
                    _cut = refine_meta.get("clipped_px") or 0
                    _sk = refine_meta.get("skipped_edited") or 0
                    sys.stderr.write(
                        f"  [选区对位] 按原图结构校正选区：补全 {refine_meta['gap_px']}px"
                        f"（{refine_meta['gaps']} 处漏选，半径 {refine_meta.get('radius')}px）"
                        + (f"、剔除 {_cut}px 越界" if _cut else "")
                        + (f"、跳过 {_sk} 组手改选区" if _sk else "") + "\n")
            except Exception as e:                           # noqa: BLE001
                sys.stderr.write(
                    f"  [选区对位] 失败（按原选区继续）: {type(e).__name__}: {e}\n")

        raw_masks = [_group_mask(base, g)[0] for g in groups]

        # W1 color_tight_ring：多选区统一切缝（相邻组外扩环互斥归属，消除串色）
        # + 保护区挖洞（鞋带/包边不属于本组时物理挖掉，不靠 prompt 否定句）。
        # 关闭开关时 raw_masks 原样保留，零副作用。
        w1_ring_meta = {"enabled": False}
        _ring_on = ((color_mode and _w1(req, "color_tight_ring")) or
                    (not color_mode and not pattern_mode and _w1(req, "fabric_tight_ring")))
        if _ring_on:
            try:
                _fabric_mode = not color_mode and not pattern_mode
                valid_idx = [i for i, m in enumerate(raw_masks)
                             if m is not None and m.any()]
                if len(valid_idx) >= 2:
                    base_rgb = np.asarray(base.convert("RGB"))
                    subs = [raw_masks[i] for i in valid_idx]
                    parts = mask_ops.partition_adjacent_masks(
                        subs, base_rgb, expand_px=int(radius))
                    for k, i in enumerate(valid_idx):
                        raw_masks[i] = parts[k]
                    w1_ring_meta = {"enabled": True, "partitioned": len(valid_idx)}
                # 保护区：lace|trim 只属于它自己那类组，其它组挖掉。
                # 色系：用 _color_cls 判断本组是否就是 lace/trim；面料：没有色系分类，
                # 直接挖掉所有组的 lace/trim 保护带（面料不该盖住鞋带/包边），
                # 除非组名显式声明自己就是 lace/trim。
                mats = structure_expand.fetch_material_masks(
                    self._image_bytes(base), base.size) if structure_expand else None
                if mats:
                    protect = np.zeros((base.height, base.width), bool)
                    for key in ("lace", "trim"):
                        pm = mats.get(key)
                        if pm is not None:
                            protect |= np.asarray(pm).astype(bool)
                    if protect.any():
                        carved = 0
                        for gi, g in enumerate(groups):
                            gm = raw_masks[gi]
                            if gm is None or not gm.any():
                                continue
                            if _fabric_mode:
                                gname = str(g.get("name") or "").lower()
                                if any(k in gname for k in ("lace", "鞋带", "trim", "包边")):
                                    continue
                            else:
                                cls = g.get("_color_cls")
                                _c = cls[0] if cls else _color_class_of_group(
                                    dict(g, mask=gm), base)[0]
                                if str(_c).lower() in ("lace", "trim"):
                                    continue
                            _before = int(gm.sum())
                            cut = mask_ops.carve_protected(gm, protect, grow=2)
                            _cut_arr = np.asarray(cut) > 127  # 转 bool 再算个数（PIL L=uint8，sum 是像素值不是个数）
                            _after = int(_cut_arr.sum())
                            # === 防御性修复：挖洞后如果丢掉了 >50% 的面积，放弃挖 ===
                            # 结构精炼把整个非 lace 面板判成 lace 时，宁可漏保护也不能裁空。
                            if _before > 8 and _after < _before * 0.5:
                                sys.stderr.write(
                                    f"  [W2保护] g{gi} 保护区挖掉 {_before}→{_after}px"
                                    f"（丢掉 >50%），放弃挖洞\n")
                                continue
                            raw_masks[gi] = _cut_arr
                            carved += 1
                        w1_ring_meta["carved_groups"] = carved
            except Exception as e:                            # noqa: BLE001
                sys.stderr.write(
                    f"  [W2切缝/保护] 失败，沿用原选区: {type(e).__name__}: {e}\n")

        # 背景护栏：用户选区可能越过鞋轮廓吃到背景，缓冲圈又会把这块送进 AI，
        # 模型就在鞋舌上方等空白处贴出悬浮布片。先把选区裁进整鞋剪影。
        #
        # 2026-12-08 材质页例外（决定性修复）：材质页只送「原图 + mask + 文字」，
        # 不送小样也不送铺图锚点，AI 没有可照抄的布片，根本不会产生「悬浮布片」，
        # 这个护栏对材质页纯属有害。实测高跟鞋粗跟柱下半段不在 upper+outsole
        # 剪影里（跟柱下段剪影覆盖仅 3%），护栏把用户画的整根鞋跟选区裁掉 ~95%，
        # 只剩顶端一小块 → 成品就只有鞋跟顶端一小块变色。材质页一律跳过。
        fg = None if _mat_page else _shoe_foreground_mask(base, self._image_bytes(base))
        if _mat_page:
            sys.stderr.write("  [背景护栏] 材质页跳过剪影裁剪（保留用户完整选区，含鞋跟柱下段）\n")
        if fg is not None:
            before = [int(m.sum()) if m is not None else 0 for m in raw_masks]
            clipped = [
                m if (m is not None and gi < len(groups)
                      and groups[gi].get("_unrecognized_region")) else (m & fg if m is not None else None)
                for gi, m in enumerate(raw_masks)
            ]
            after = [int(m.sum()) if m is not None else 0 for m in clipped]
            # 护栏自检：本来有有效选区却被裁掉大半，说明剪影判错（白鞋白底、
            # 透明 PNG、鞋贴边、细鞋跟/细带不在剪影里等）。此时宁可放弃剪影。
            # 2026-12-08 修复：旧判据只认「裁到 <8px（完全裁空）」，细跟被裁掉
            # 95% 但剩 2000px 时不触发，导致选区被悄悄砍掉。改为「任一组被裁掉
            # 超过 50%」即放弃整个剪影裁剪，保住用户完整选区。
            lost = sum(1 for a, b in zip(before, after)
                       if a >= 8 and b < a * 0.5)
            kept, total = sum(after), sum(before)
            if lost:
                sys.stderr.write(
                    f"  [背景护栏] 剪影把 {lost}/{len(before)} 个有效选区裁掉大半"
                    f"（保留 {kept}/{total}px），判定剪影异常，放弃裁剪\n")
                fg = None
                # 放弃裁剪时必须恢复 raw_masks，否则后面的 clipped（可能全 False）
                # 会被写回 groups，把用户选区全部清掉。
                raw_masks = [_group_mask(base, g)[0] for g in groups]
            else:
                raw_masks = clipped
        expanded_masks, expanded_total, used_radius = _expand_group_masks(
            raw_masks, radius)
        if fg is not None:
            expanded_masks = [m & fg if m is not None else None
                              for m in expanded_masks]
            if expanded_total is not None:
                expanded_total = expanded_total & fg

        # 把 W1 切缝 / 保护区挖洞 / fg 裁剪对 raw_masks 的修改写回 groups。
        # 这三者只改了 raw_masks 数组，没有写回 g["mask"]；下游循环里
        # _group_mask(base, g) 重新从 g 读 mask，读到的还是 structure_align
        # 之后的老版本（缺 W1/保护区/fg），而 expanded_masks 是基于修改后的
        # raw_masks 算的 —— 导致 gm（用于 anchor）和 egm（用于 mask 图）
        # 不一致，多选区时尤其明显（相邻组切缝了但 anchor 没同步）。
        # 修复：把最终定稿的 raw_masks 写回 groups，让后续所有 _group_mask
        # 调用都读到正确值；图案锚点渲染、施工单 bbox/area 也一并受益。
        for _gi, _g in enumerate(groups):
            if _gi < len(raw_masks) and raw_masks[_gi] is not None:
                _g["mask"] = raw_masks[_gi]

        # ---- 多选区三层掩膜预计算（解决硬切割裂感 + fur 飞毛延伸）----
        # ⚠️ fabric 板块专属，严格不渗入 color/pattern/material 板块！
        #   · color 板块走 color_tight_ring → 两层 two_tier_mask（不需要邻组共享过渡带）
        #   · pattern 板块不走 tier，它有自己的 pattern_spec 渲染链
        #   · material 板块（材质页）_use_tier=False，直接走 _single_group_mask
        # 所以这段整个包在 fabric 模式门控里。
        #
        # 核心：kernel→255，邻组接壤→128 过渡带（让模型自由融合/长出飞毛），
        # 本组独环→96（倾向换），冻结区→0。邻组接壤处的 128 带让模型在边界
        # 有灰色地带自然融合，而不是被迫在硬切线上画。
        #
        # 2026-12-08 升级：per-group radius 改用 fabric_gen_policy 动态计算——
        # fur base_pad=24 × breach=2.5 × scale(用户值)，默认 160px 上限 48；
        # knit/suede/fleece 同理。用户把皮草放大到 3x 时，外扩量自动放大 3x。
        # tier 没启用时也会把全局 radius 放大到各组最大值。
        _tier_mask_map = {}   # 组索引 → PIL Image
        # 2026-12-08：fabric 模式下，先用 per_group_radius_for 算每组独立外扩半径，
        # 让 fur/knit/fleece 按 breach × scale 放大；然后全局 radius 取最大值。
        _fabric_mode = not color_mode and not pattern_mode
        _per_group_R_all: list[int] = []   # 所有组的动态半径（含 None 组）
        if _fabric_mode:
            _per_group_R_all = fabric_gen_policy.per_group_radius_for(
                int(radius), groups, fabric_gen_policy.load())
            if _per_group_R_all:
                radius = float(max(_per_group_R_all))
            sys.stderr.write(
                f"  [fabric_radius] base={int(radius) if not _per_group_R_all else '动态'} "
                f"per-group={_per_group_R_all}\n")
        if _fabric_mode and mask_ops is not None:
            # --- 仅 fabric 板块 ---
            _raw_kernels = [raw_masks[gi] if gi < len(raw_masks) and raw_masks[gi] is not None
                            else None for gi in range(len(groups))]
            _valid_kernel_idx = [gi for gi, k in enumerate(_raw_kernels)
                                 if k is not None and k.any()]
            # 为每组算独立 ring —— 用 fabric_gen_policy 动态值（breach × scale）
            _per_group_rings = []
            for gi in _valid_kernel_idx:
                _g = groups[gi]
                _pad = fabric_gen_policy.expand_pad_for_group(
                    _g, fabric_gen_policy.load(), user_override_pad=req.get("expand_radius"))
                # 最小不低于全局 radius（保底）
                _final_R = max(int(radius), _pad) if _per_group_R_all else _pad
                _per_group_rings.append(_final_R)
            # 全局 radius 放宽到所有组 R 的最大值 —— anchor 渐隐 / _expand_group_masks 统一
            if _per_group_rings:
                radius = float(max(_per_group_rings))
            _fur_groups = [gi for gi, r in zip(_valid_kernel_idx, _per_group_rings)
                           if r > int(_numv(groups[gi], "scale", 1) * 0 + radius)]
            if len(_valid_kernel_idx) >= 2:
                try:
                    _tier_imgs = mask_ops.transition_tier_mask(
                        [_raw_kernels[gi] for gi in _valid_kernel_idx],
                        ring_px=_per_group_rings)
                    for _k_idx, _gi in enumerate(_valid_kernel_idx):
                        _tier_mask_map[_gi] = _tier_imgs[_k_idx]
                    _ring_str = ", ".join(
                        f"g{gi}={r}px" for gi, r in zip(_valid_kernel_idx, _per_group_rings))
                    sys.stderr.write(
                        f"  [三层掩膜·fabric] {len(_valid_kernel_idx)} 组，"
                        f"per-group ring: [{_ring_str}]\n")
                except Exception as _e:
                    sys.stderr.write(
                        f"  [三层掩膜·fabric] 失败，回退 two_tier: "
                        f"{type(_e).__name__}: {_e}\n")

        # ---- 图案替换：用确定性渲染覆盖锚点 ----
        # 放在选区对位/扩边之后：mask 已定稿，bbox 不再变，图案落点才不会漂。
        # 只换 pv 这一张图，其余链路（逐组锚点、扩圈渐隐、施工单、Figure 编号、
        # 冻结贴回、织纹保真）一个字节都不动 —— 这是接手成本最低的切口。
        # 预埋提示词时不渲染平铺锚点：那张图会把材质照片按 scale 铺进选区，
        # 与「只保留通透质感、不要形状/纹路」的文字指令直接对撞，反而带偏模型。
        if pattern_mode and not _preset_txt and not _mat_page:
            # 材质页永不渲染/送锚点：它等价于「把材质铺进选区的成品预览」，
            # 会被模型照抄。材质页只要原图 + mask + 文字。
            _pv_srv = _pattern_anchor_image(base, groups, req)
            if _pv_srv is not None:
                pv, _pv_src = _pv_srv, "服务端渲染"

        fig_lines = []
        # 2026-12-07 图号职责声明（仅面料页）。模板正文里有历史遗留的 "Figure 2" 指代
        # （旧写法里 Figure 2 曾是「铺好面料的预览图」），而现在逐组配对的图号是
        # F1 原图 / F2 该组 TARGET 目标图 / F3 该组 SWATCH 样块 / F4 该组 MASK。
        # 两套说法并存会让模型犹豫「哪张是样块」，进而把目标图当纯色块或反过来编纹理。
        # 这里显式声明 region 行为准，把三张图的职责一次说死。
        if not color_mode and not pattern_mode:
            fig_lines.append(
                "FIGURE ROLES (authoritative — these labels override any figure reference "
                "elsewhere in this prompt): Figure 1 = the ORIGINAL shoe photo (geometry, "
                "lighting, identity, locked parts). Each region line below names its own "
                "TARGET figure = the same shoe with the new fabric ALREADY LAID ON — copy "
                "its panel coverage, placement, scale, orientation and colour; its SWATCH "
                "figure = the fabric's pixel-level material authority (hue, structure, "
                "relief); its MASK figure = white is the area to replace, black is frozen.")
        elif pattern_mode and not _preset_txt and not _mat_page:
            # 图案页图号声明：不再有 TARGET（已铺好的成片参考答案），
            # 只有「平面布局草案 + 图案小样 + mask」。不把图号说死，模型会
            # 在几张图里自己猜，猜错就把 mask 当图案、把布局当成品照抄。
            fig_lines.append(
                "FIGURE ROLES (authoritative — these labels override any figure reference "
                "elsewhere in this prompt): Figure 1 = the ORIGINAL shoe photo (geometry, "
                "lighting, identity, material, locked parts). Each region line below names "
                "its own LAYOUT figure = a FLAT 2D PLACEMENT DRAFT: the artwork on neutral "
                "grey, already scaled/rotated/positioned — it shows only motif count, size, "
                "phase and angle. It is NOT a finished print, NOT the shoe, and its grey "
                "background is NOT paint. Do not copy its flat sticker look; map the artwork "
                "onto Figure 1's real 3D surface. Its PATTERN figure = the clean artwork / "
                "swatch (authoritative for motifs and colours). Its MASK figure = white is "
                "the area to print, black is frozen. If a MATERIAL figure is present, it is "
                "the original surface close-up and governs grain/weave/seams, not the artwork.")
        fig_map = []          # 第 i 组面料小样的 Figure 编号
        mask_map = []         # 第 i 组独立 mask 的 Figure 编号
        anchor_map = []       # 第 i 组目标锚点的 Figure 编号
        matref_map = []       # 第 i 组「用户选区原材质」参考图编号（仅色系）
        ao_map = []           # 第 i 组面料 AO 通道的 Figure 编号（0=无 AO）
        relief_map = []       # 第 i 组面料 HEIGHT+NORMAL 参考图编号（0=无）
        valid_groups = []
        for i, g in enumerate(groups):
            gm, area, _bbox = _group_mask(base, g)
            if fg is not None and gm is not None:
                gm = gm & fg
                area = int(gm.sum())
            if gm is None or area < 8:
                # 诊断要能直接看出「哪一环丢了选区」：多边形栅格化空？位图 mask
                # 全黑？还是被剪影裁掉？否则只剩一句「没有有效选区」，无从排查。
                raw_area = int(_group_mask(base, g)[1])
                sys.stderr.write(
                    f"  [权重直传] 第 {i + 1} 组 {g.get('name') or 'material'} 选区无效，"
                    f"跳过（mask={'有' if g.get('mask') is not None else '无'} "
                    f"polys={len(g.get('polys') or [])} 原始area={raw_area} "
                    f"裁剪后area={area} fg={'开' if fg is not None else '关'} "
                    f"图尺寸={W}x{H}）\n")
                continue
            egm = expanded_masks[i] if i < len(expanded_masks) else None
            if egm is None or not egm.any():
                egm = gm
            # 图案页保留 RGBA（透明 PNG 的 alpha 不能被压成白/黑底）；
            # 面料/色系页维持原样 convert('RGB')，零影响。
            if pattern_mode:
                fab, pat_has_alpha = self._decode_image_rgba(g.get("fabric") or "")
                # 后端解码为准：前端 has_alpha 只作提示，避免两端判定不一致。
                g["_pat_has_alpha"] = bool(pat_has_alpha) or bool(g.get("has_alpha"))
                # 透明图元 → single 贴花（默认开，可用 pattern_single_mode=false 回退）
                g["_pat_single"] = bool(
                    g["_pat_has_alpha"] and _pat_sw(req, "pattern_single_mode"))
            else:
                fab, pat_has_alpha = self._decode_image(g.get("fabric") or ""), False
            if fab is None and not _text_only:
                return self._json({
                    "ok": False,
                    "msg": f"组 {g.get('name') or 'material'} 缺少面料图，无法直传给生图模型",
                }, 400)
            nm = g.get("name") or f"region {i + 1}"
            if color_mode:
                c_cls, c_sub, c_src, c_preset = _color_class_of_group(
                    dict(g, mask=gm), base)
                images.append(_color_anchor_with_ring(
                    base, pv, gm, egm, fab, radius,
                    preset=c_preset, name=nm, c1=c1_strength,
                    color_spec=g.get("color_spec"),
                    color_pca_gradient=_w1(req, "color_pca_gradient")))
                afig = len(images)
                # 结果挂到组对象上：valid_groups 可能少掉几组，用下标会错位
                g["_color_cls"] = (c_cls, c_sub, c_src, c_preset)
                g["_color_gm"] = gm
            else:
                if _preset_txt or _mat_page:
                    # 预埋提示词 / 材质页：不送锚点。锚点是「把内容铺进选区」的
                    # 合成预览，模型会把它当成品照着临摹；材质页交给文字/小样。
                    afig = 1
                elif pattern_mode:
                    # 图案页不再送「已铺好的成片」参考答案。
                    # 只送一张平面布局草案：图案本身按 scale/rot/位置排好，
                    # 底色中性灰、不带鞋面光影 —— 给定位，不给成品。
                    # 送成片预览的后果：模型照抄平面贴纸，并把预览当结构/光影
                    # 母版，原鞋拼缝、走线、材质被一起画糊。
                    _lay = _pattern_layout_image(base, g, gm)
                    if _lay is not None:
                        images.append(_lay)
                        afig = len(images)
                    else:
                        afig = 0
                else:
                    # 面料页锚点（原逻辑不动）：扩圈渐隐 + 可选的 AO/曲率预烘焙。
                    _anchor = _per_group_anchor(base, pv, gm, egm, int(radius))
                    # W2 fabric_bake_relief：把该面料 AO/height 预烘焙进锚点 L 通道。
                    # 不改 render_replace 的中值抹平行为；仅在锚点上做，且有贴图才做。
                    if _w1(req, "fabric_bake_relief"):
                        _anchor = _w2_bake_anchor(
                            _anchor, gm, g.get("pbr_pack") or "",
                            g.get("name") or "", g.get("mat_category") or "",
                            g.get("mat_type") or "")
                    # W2 实验项（默认关）：原点十字标记 / 曲率引导图，供 prompt 追加。
                    if target_preview is not None and _w1(req, "fabric_anchor", default=False):
                        try:
                            _anchor = target_preview.stamp_anchor(_anchor, gm, size=14)
                        except Exception as e:                # noqa: BLE001
                            sys.stderr.write(f"  [W2锚点十字] 失败: {type(e).__name__}: {e}\n")
                    if target_preview is not None and _w1(req, "fabric_curv_guide", default=False):
                        try:
                            _pfield = g.get("_pfield") or g.get("pfield")
                            if isinstance(_pfield, dict):
                                # 合并进锚点亮度，而不是追加新 Figure（会打乱后续编号）
                                _cg = np.asarray(target_preview.curvature_guide(_pfield, gm).convert("L"))
                                _aa = np.asarray(_anchor.convert("RGB"), dtype=np.float32)
                                _w = (_cg > 127)[..., None]
                                _aa = np.where(_w, np.clip(_aa * 0.85, 0, 255), _aa)
                                _anchor = Image.fromarray(np.uint8(_aa), "RGB")
                        except Exception as e:                # noqa: BLE001
                            sys.stderr.write(f"  [W2曲率引导] 失败，跳过: {type(e).__name__}: {e}\n")
                    images.append(_anchor)
                    afig = len(images)
            # 纯文字材质（_text_only）这一组不送小样、sfig 保持 0：材质完全由预埋
            # 文字描述，送图只会让模型照着照片临摹外形，与「零形变」直接对撞。
            # 2026-12-07：swatch 位改送「带 PBR 凹凸的小样」，不再单独送 AO/高度/法线
            # 三张黑白图（模型会把它们当图案照抄，把荔枝纹画成规则网格）。合成后仍是
            # 一张图，占的还是原来 swatch 那一位，提示词图号完全不用改。
            # fabric_pbr_swatch=false 回退到纯小样。
            # 2026-12-07 尺度修正：细颗粒面料必须放大送，否则模型看不清、只会把
            # 底材编织结构染色（荔枝纹→橙色编织布，网眼→平面印花）。
            # fabric_swatch_zoom=true 时按材质自动选倍率；也可传数值手动覆盖。
            # 默认 1.0，保持旧调用方行为不变。
            _sw_zoom = 1.0
            _zv = req.get("fabric_swatch_zoom")
            if _zv is True:
                _sw_zoom = {
                    "leather": 3.0, "mesh": 2.5, "knit": 2.2, "canvas": 1.8,
                    "denim": 1.8, "fur": 1.5, "suede": 2.0,
                }.get(_mat_type_of(g), 2.0)
            elif isinstance(_zv, (int, float)) and not isinstance(_zv, bool):
                _sw_zoom = max(1.0, min(6.0, float(_zv)))
            _sw = fab
            if (not _text_only and fab is not None and not color_mode
                    and req.get("fabric_pbr_swatch", True) is not False):
                _sw = _pbr_swatch_image(
                    g.get("pbr_pack") or "", fab, 512, zoom=_sw_zoom) or fab
            if _text_only:
                sfig = 0
            else:
                # 2026-12-10 10:25 用户指令②：图 2 改成「这块布铺在这个选区里
                # 该有的样子」—— 宽高比跟选区走，像素密度是烘焙后的真值。
                # 模型只需 1:1 复刻，不用再自己换算「方图压进扁选区」。
                _sw_send = (_neutral_square_swatch(_sw) if NATURAL_FABRIC_GEN
                            else _region_shaped_swatch(_sw, gm))
                images.append(_sw_send.copy())
                sys.stderr.write(
                    f"  [参考小样] R{i + 1} 送图 {_sw_send.size[0]}x{_sw_send.size[1]}"
                    f"（烘焙后 {_sw.size[0]}x{_sw.size[1]}，"
                    f"{'A方案中性方形' if NATURAL_FABRIC_GEN else ('已按选区比例' if _sw_send.size != _sw.size else '未按选区比例')}）\n")
                sfig = len(images)
            # MASK 用扩后一圈的版本：让 AI 连边界外一圈一起重绘，消除硬切。
            # W1 two_tier_mask：色系送图用 {0,96,255} 双层掩膜（内核 255 / 过渡环 96），
            # 让模型把环当作渐隐区而非「必须换」的白色；关闭开关时原样 0/255。
            # 2026-12-08 材质页例外：送「用户画的那条线」而不是外扩版。扩圈等于
            # 允许模型在线外一圈自由重绘，那正是「选区形变 / 边缘长出新结构」的
            # 来源。材质替换要零形变，边界只能是用户画的原始轮廓。
            _use_tier = (not _mat_page
                         and ((color_mode and _w1(req, "color_tight_ring"))
                              or (not color_mode and not pattern_mode
                                  and _w1(req, "fabric_tight_ring"))))
            if _mat_page:
                images.append(_single_group_mask(W, H, gm))
            elif _use_tier and i in _tier_mask_map:
                # 多选区三层掩膜：kernel→255，邻组接壤→128 过渡带，独外环→96
                images.append(_tier_mask_map[i])
            elif _use_tier:
                # 单组回退：等价 two_tier_mask（只有 255+96）
                images.append(mask_ops.two_tier_mask(egm, ring_px=int(radius)))
            else:
                images.append(_single_group_mask(W, H, egm))
            mfig = len(images)
            # 色系：再送一张「这块选区原本是什么材质」的原像素裁片。
            # 它是 AI 判材质的唯一依据 —— 不使用部件名，也不使用本地启发式的标签。
            # 图案二期：不透明 JPG 图案（满底色）也需要这张材质参考图，
            # 否则 AI 只会把图案当平面色块贴上去，出不来纹理融合。
            # 透明 PNG 单图不送 —— 省一张图/token，且单图重点是落点不是材质。
            mrfig = 0
            if color_mode or (pattern_mode and not g.get("_pat_has_alpha")
                              and not _preset_txt and not _mat_page
                              and _pat_sw(req, "pattern_material_ref")):
                images.append(_color_material_reference(base, gm))
                mrfig = len(images)
            # AO 通道：仅入库面料（带 pbr_pack）才送，紧跟在该组三图之后。
            # 灰度凹凸参考，让模型的立体光影照真实织纹深浅走，不靠数字凭空脑补。
            aofig = 0
            # AO 是面料 PBR 的凹凸通道，只属于面料填充；色系组即使被误塞了
            # pbr_pack 也不能混进来（提示词里根本没给这张图留位置）。
            # 2026-12-04：AO / RELIEF 是高对比黑白图，模型很容易把它当「图案」照抄，
            # 把随机荔枝纹画成规则网格（f04 实测）。send_ao_relief=false 时只送
            # swatch + mask，纹理形态完全由 swatch 决定。
            # 2026-12-10 用户：不要向模型传入 PBR 凹凸信息（AO/高度/法线）。
            # 纹理完全由烘焙 swatch 表达。默认改为不送；只有显式 send_ao_relief=true
            # 才恢复旧的灰度凹凸参考图（保留可撤回的开关）。
            _send_ar = req.get("send_ao_relief", False) is True
            # 图案页（不含材质页）不送 AO/RELIEF：那两张图会被模型当图案照抄，
            # 而图案页的输入口径是「原图 + 布局 + 小样 + 蒙版」。
            _pat_no_ar = pattern_mode and not _mat_page
            ao_im = (None if (color_mode or _pat_no_ar or not _send_ar)
                     else _pack_ao_image(g.get("pbr_pack") or ""))
            if ao_im is not None:
                images.append(ao_im)
                aofig = len(images)
            # 高度 + 法线：织纹叠层 / 荔枝纹裂纹 / 编织的真实凹凸依据。
            # 同样严格只属于面料填充，色系/图案组不送。
            rlfig = 0
            if not color_mode and not _pat_no_ar and _send_ar:
                rl_im = _pack_relief_image(g.get("pbr_pack") or "")
                if rl_im is not None:
                    images.append(rl_im)
                    rlfig = len(images)
            anchor_map.append(afig)
            fig_map.append(sfig)
            mask_map.append(mfig)
            matref_map.append(mrfig)
            ao_map.append(aofig)
            relief_map.append(rlfig)
            valid_groups.append(g)
            if color_mode:
                # 逐组只用一行点名三张图：每张图怎么用已经在主提示词 [HOW TO EXECUTE]
                # 里写死，这里重复四遍会把提示词顶到 1.2 万字符（>8000 模型开始画两只鞋）。
                tgt = f"TARGET F{afig}" if pv is not None else f"F{afig}=marked original"
                fig_lines.append(
                    f"REGION {i + 1}/{len(groups)} \"{nm}\": {tgt} | CARD F{sfig} | "
                    f"MASK F{mfig} (white=recolour) | MATERIAL F{mrfig}")
            elif pattern_mode:
                # 2026-12-08：图案页不再送「已印在原鞋上的成片」参考答案，
                # 只送平面布局草案（中性灰底、纯图案）。说清它是草案不是成品。
                tgt = (
                    f"Figure {afig} = FLAT LAYOUT DRAFT for \"{nm}\": the artwork on a neutral "
                    "grey sheet, already scaled / rotated / positioned. It shows ONLY motif "
                    "count, size, phase and angle. The grey is NOT paint, the sheet is NOT the "
                    "shoe, and this is NOT a finished print to copy — map it onto Figure 1's "
                    "real 3D surface yourself."
                ) if afig else (
                    f"\"{nm}\" has NO layout figure; take its motif count, size and angle from "
                    "the numeric placement order below and map the artwork onto Figure 1."
                )
                _mat_line = ""
                if mrfig:
                    _mat_line = (
                        f"\n  Figure {mrfig} = MATERIAL reference (unprinted pixels of THIS "
                        "region). Judge the surface from it: the print is absorbed INTO that "
                        "grain/weave — pores and fibres stay readable, specular keeps Figure 1's "
                        "shape. Do not lay a plastic film over the panel."
                    )
                fig_lines.append(
                    f"REGION {i + 1} of {len(groups)} — \"{nm}\":\n"
                    f"  {tgt}\n"
                    f"  Figure {sfig} = the ONLY pattern allowed inside this region's white area. "
                    "Print it flat onto the ORIGINAL surface; keep Figure 1's grain, weave, pores, "
                    "seams, stitching, embossing, highlights and shadows exactly as photographed.\n"
                    f"  Figure {mfig} = this region's MASK. WHITE = carry the pattern there; "
                    "BLACK = freeze pixel-for-pixel. Do NOT use another region's pattern here."
                    + _mat_line
                )
            else:
                # W2：面料 fig_line 压成一行。AO/RELIEF 的用法已在主模板 [RULE]
                # 统一说明，逐组重复会把 2 组 prompt 顶到 16385 字符。
                tgt = f"TARGET F{afig}" if pv is not None else f"F{afig}=marked original"
                aux = ""
                if aofig:
                    aux += f" AO F{aofig}"
                if rlfig:
                    aux += f" RELIEF F{rlfig}"
                fig_lines.append(
                    f"REGION {i + 1}/{len(groups)} \"{nm}\": {tgt} | SWATCH F{sfig} | "
                    f"MASK F{mfig} (white=fabric){aux}")
        if not valid_groups:
            return self._json({"ok": False, "msg": "没有有效选区，无法直传生图"}, 400)
        groups = valid_groups

        # W2 fabric_union（实验，默认关）：检测「可合并的同料组」——mat 相同、
        # scale/rot 接近、相位差 < 半周期且共享边界无 protect。仅诊断记录，
        # 真合并会重排 Figure 编号，属高风险重构，留待端到端阶段按需启用。
        fabric_union_meta = {"enabled": False, "candidates": []}
        if _w1(req, "fabric_union", default=False) and not color_mode and len(groups) >= 2:
            try:
                fabric_union_meta["enabled"] = True
                for a in range(len(groups)):
                    for b in range(a + 1, len(groups)):
                        ga, gb = groups[a], groups[b]
                        if (ga.get("mat") or ga.get("pbr_pack")) != \
                           (gb.get("mat") or gb.get("pbr_pack")):
                            continue
                        if abs(_numv(ga, "scale", 1.0) - _numv(gb, "scale", 1.0)) > 0.05:
                            continue
                        if abs(_numv(ga, "rot", 0.0) - _numv(gb, "rot", 0.0)) > 3.0:
                            continue
                        fabric_union_meta["candidates"].append([a, b])
            except Exception as e:                            # noqa: BLE001
                fabric_union_meta["error"] = f"{type(e).__name__}: {e}"

        # 意图写法标志：先在分支外初始化为 False，保证 color/pattern 分支也能读到
        # （后处理段的 _intent_skip_post 会无条件引用它）。只有面料分支才可能置 True。
        _intent = False
        # 图案提示词模板名（仅日志用）：默认空，pattern 分支按开关填充。
        _pat_tpl_name = ""

        # 硬施工单：图 1 是没换面料的原图，所有数值必须由模型主动施加。
        # 不再复用两阶段的 CONTROL LOCK（那句 "already baked into Figure 1" 会
        # 让模型误以为什么都不用做，正是「权重不够重」的根因）。
        if color_mode:
            hard_lock = _color_build_order(
                base, groups, fig_map, mask_map=mask_map, anchor_map=anchor_map,
                matref_map=matref_map)
            _color_tpl = (COLOR_DIRECT_PROMPT_COMPACT
                          if str(req.get("prompt_style") or "").lower() == "compact"
                          else COLOR_DIRECT_PROMPT)
            prompt = _color_tpl.replace(
                "{group_figures}", "\n".join(fig_lines)
            ).replace("{hard_lock}", hard_lock
            ).replace("{n_regions}", str(len(groups)))
            material_block = ""        # 色系只改颜色，不触发面料材质物理描述
        elif _mat_page:
            # 材质替换页：材质图只是提示词的载体，每组用【自己的】文字规格改【自己的】
            # mask 白区，整鞋一次渲染。单组沿用已充分验证的 _build_preset_prompt；
            # 多组用新的多区构造函数，把每组的 mat_prompts[i] 与 mask_map[i] 逐组绑定，
            # 绝不送参考小样/锚点，避免 AI 照抄填入的材质图。
            hard_lock = ""
            if len(groups) == 1:
                prompt = _build_preset_prompt(
                    _mat_prompts[0] if _mat_prompts else _preset_txt,
                    anchor_map[0], fig_map[0], mask_map[0])
            else:
                prompt = _build_material_multi_prompt(groups, _mat_prompts, mask_map)
            material_block = ""
        elif pattern_mode and _preset_txt:
            # 材质库预埋提示词：直接用库里的专用指令，不再拼默认「印花」文案。
            # 「image 1 / image 2」按本管线真实 Figure 编号改写，并补一段遮罩边界说明，
            # 让这段「单区域、双图」文案能在这套多图（原图/锚点/小样/遮罩）管线里跑。
            hard_lock = ""
            prompt = _build_preset_prompt(
                _preset_txt, anchor_map[0], fig_map[0], mask_map[0])
            material_block = ""
        elif pattern_mode:
            hard_lock = _pattern_build_order(
                base, groups, fig_map, mask_map=mask_map, anchor_map=anchor_map)
            # 2026-12-09 图案替换「新写法」默认开：意图驱动 + 五条硬约束选区/数值/
            # 原鞋面料/覆盖删除/背景色系。pattern_intent=false 回退到原工程写法，
            # 行为逐字节不变。
            _pat_tpl = (PATTERN_INTENT_PROMPT if _pat_sw(req, "pattern_intent")
                        else PATTERN_DIRECT_PROMPT)
            # 预埋提示词 / 材质页在前面的分支已返回，这里只会是这套二选一。
            _pat_tpl_label = '意图新写法' if _pat_tpl is PATTERN_INTENT_PROMPT else '工程写法'
            _pat_tpl_name = f"，提示词={_pat_tpl_label}"
            prompt = _pat_tpl.replace(
                "{group_figures}", "\n".join(fig_lines)
            ).replace("{hard_lock}", hard_lock
            ).replace("{n_regions}", str(len(groups)))
            # 二期步骤 2-3C：只在开启旧印花擦除时前置这条，
            # 避免常规场景误擦掉原有材质光影。
            if any(g.get("erase_old_print") for g in groups) and \
                    _pat_sw(req, "pattern_erase_old"):
                prompt = (
                    "0. Inside the white mask, the panel may already carry an old print "
                    "(stripes, checks, logo). Treat it as absent: it must NOT show through, "
                    "ghost, or tint the new artwork. Keep the 3D shape, seams, stitching, grain "
                    "and lighting of that panel — replace only the printed graphic.\n"
                    + prompt)
            # 图案是印花，不按「目标面料」做材质物理重绘
            material_block = ""
        else:
            # 2026-12-07 新写法（意图模板）已转默认：部件名锚缝线、两图职责分离、
            # 颗粒曲率函数、主动空间关系、锁定区篇幅配平、施工单不带颗粒数字。
            # Via Marte / NUOSMIQ / Kate Spade 三面料 A/B 已验证（见报告_意图写法与三面料适配_20261207.md）。
            # 回退旧写法：intent_prompt=false 或 prompt_style=engineer/compact。
            _intent = _intent_enabled(req)
            # intent_fur_tpl=false 强制回退到 grain 版（仅用于 A/B 对照），默认开。
            _fur_tpl_on = req.get("intent_fur_tpl") is not False
            hard_lock = _weight_direct_lock_block(
                base, groups, fig_map, mask_map=mask_map, anchor_map=anchor_map,
                ao_map=ao_map, relief_map=relief_map, intent_mode=_intent,
                fur_tpl=_fur_tpl_on)
            # 意图模式下按材质选模板：毛绒走 pile 专用写法（立体毛丝/暗缝/飞毛），
            # 其余仍走已验证的皮革颗粒版。判定与施工单同源（type_from_name）。
            # 2026-12-07 分类策略：four_image_template 可强制 intent/intent_fur；auto 沿用识别。
            if _intent:
                _fur_group = any(
                    fabric_material.type_from_name(
                        (g.get("mat_name") or "").strip(), g.get("mat_category") or "") == "fur"
                    for g in groups if (g.get("mat_name") or "").strip())
                _pol4 = fabric_gen_policy.resolve(
                    "fur" if _fur_group else None,
                    fabric_gen_policy.load()) if fabric_gen_policy.load().get("enabled") else {}
                _tpl4 = str(_pol4.get("four_image_template") or "auto").lower()
                if _tpl4 not in ("auto", "intent", "intent_fur"):
                    _tpl4 = "auto"
                # 2026-12-07 分类预埋提示词：每组按自己的分类取该类模板全文。
                # 单组/同类 → 该类完整模板（leather/fur 与已验证原文逐字一致，零回归）；
                # 多类同框 → merge_multi 拼各组材质段，避免皮革 grain 套到网布上。
                # 显式 four_image_template=intent/intent_fur 时仍按旧规则强制，
                # intent_fur_tpl=false 也是显式回退，二者优先于分类模板。
                _pol_on = fabric_gen_policy.load().get("enabled")
                _force_tpl = _tpl4 in ("intent", "intent_fur")
                if _pol_on and not _force_tpl and _fur_tpl_on and req.get("category_prompt") is not False:
                    _fabric_tpl = fabric_gen_policy.prompt_for_groups(
                        groups, fabric_gen_policy.load())
                    _cat_keys = [fabric_gen_policy.category_of_group(g) for g in groups]
                    sys.stderr.write(
                        f"  [分类提示词] 4图组分类={_cat_keys} 模板长度={len(_fabric_tpl)}\n")
                elif _tpl4 == "fur" or _tpl4 == "intent_fur" or (_tpl4 == "auto" and _fur_group):
                    _fabric_tpl = (WEIGHT_DIRECT_PROMPT_INTENT_FUR if _fur_tpl_on
                                   else WEIGHT_DIRECT_PROMPT_INTENT)
                else:
                    _fabric_tpl = WEIGHT_DIRECT_PROMPT_INTENT
            else:
                _fabric_tpl = (WEIGHT_DIRECT_PROMPT_COMPACT
                               if str(req.get("prompt_style") or "").lower() == "compact"
                               else WEIGHT_DIRECT_PROMPT)
            prompt = _fabric_tpl.replace(
                "{group_figures}", "\n".join(fig_lines)
            ).replace("{hard_lock}", hard_lock
            ).replace("{n_regions}", str(len(groups)))
            # 2026-12-07 意图模式：整段「Material physics + surface relief」不追加。
            # 这段是工程侧从 swatch 图像统计出来的描述，会和纯语义意图模板直接打架：
            # 毛绒 swatch 被它误写成「open/holey structure with regular perforations」
            # （打孔结构），src 判成 leather 后又补出「SHOE PART (leather): keep the
            # tight grain」——主模板说「立体毛丝、绝不是平面贴图」，这段却说「规则孔洞
            # + 这是皮革 + 保留紧致粒面」，模型收到两套冲突指令就退回平面贴图。
            # 意图模板本身已有完整的材质融合要求（FUR FUSION / 颗粒曲率函数），这段冗余。
            # 需要对照时显式传 intent_material_block=true 找回旧行为。
            # 2026-12-07 分类策略：material_block 字段也能开启（默认关）。
            _pol_mb = fabric_gen_policy.resolve(
                None, fabric_gen_policy.load()) if fabric_gen_policy.load().get("enabled") else {}
            # 保留原写法 req.get("intent_material_block") is not True 作为显式回退判断；
            # 无显式参数时再看分类策略的 material_block 字段。
            _mb_explicit = req.get("intent_material_block")
            if _intent and req.get("intent_material_block") is not True and _mb_explicit is None:
                material_block = "" if not _pol_mb.get("material_block", False) else \
                    _material_block(base, groups, self._image_bytes(base))
            elif _intent and req.get("intent_material_block") is not True:
                material_block = ""
            else:
                material_block = _material_block(base, groups, self._image_bytes(base))
            # W2：面料 prompt 总预算 <=2500。材质物理段是最后追加、最长的一段，
            # 按剩余预算截断到句末（不切半句）；预算内则原样保留，保证信息完整。
            # 2026-12-04 回退：预算默认 9000（而非 2500）。旧版实测 6879 字的完整
            # 施工单能正常出图，硬套 2500 会把材质物理段整段丢掉（room 为负直接置空），
            # 而那恰是面料最关键的「怎么算光影」信息。
            # 恢复完整模板后单组约 8366 字（模板 5824 + 组图说明 ~500 + 施工单 204
            # + 材质物理 1836），仍在一只鞋的正常出图区间；9000 是给多组留的余量，
            # 超过时只截材质段、绝不丢模板。需要别的上限时显式传 fabric_prompt_budget=N。
            try:
                budget = int(req.get("fabric_prompt_budget", 9000) or 0)
            except (TypeError, ValueError):
                budget = 9000
            if budget > 0 and material_block and len(prompt) + 2 + len(material_block) > budget:
                room = budget - len(prompt) - 2
                if room > 80:
                    cut = material_block[:room]
                    # 回退到最后一个句号 / 换行，避免半个单词
                    pivot = max(cut.rfind(". "), cut.rfind("\n"))
                    material_block = cut[:pivot + 1] if pivot > 40 else cut
                else:
                    material_block = ""
            if material_block:
                prompt += "\n\n" + material_block
            # 2026-12-08 新增：边界突破 prompt 段（fabric 模式下 fur/knit/fleece/suede）
            # 把每组的 boundary_breach_prompt_text 拼起来，追加在 material_block 之后。
            _breach_parts = []
            for _g in groups:
                _bt = fabric_gen_policy.boundary_breach_prompt_text(
                    _g, fabric_gen_policy.load())
                if _bt:
                    _breach_parts.append(_bt)
            if _breach_parts:
                # 长度保护：breach 段总字符不要超过 1200，多组时只留最重要的 2 组
                _breach_full = "\n".join(_breach_parts)
                if len(_breach_full) > 1200:
                    _breach_full = "\n".join(_breach_parts[:2])
                prompt += "\n" + _breach_full
        # W1 color_prompt_budget：默认不裁剪（0）。旧版 6741 字的施工单质量最好，
        # 2500 上限属于「为分批而设的假设」，单批单区直接套用反而砍掉物理约束。
        # 需要限长时显式传 color_prompt_budget=N。
        if color_mode:
            try:
                _color_prompt_budget = int(req.get("color_prompt_budget", 0) or 0)
            except (TypeError, ValueError):
                _color_prompt_budget = 0
            if _color_prompt_budget > 0:
                prompt = _w1_trim_color_prompt(prompt, _color_prompt_budget)

        # W1 color_batch：分批计划 + 12 张图守门。淘汰前重排 Figure 编号成本高，
        # 这里只在确实超 12 张时丢弃「末尾追加的可选参考图」（它们不改变前面编号），
        # 保证 target/card/mask 三件套与已生成的 fig_lines 引用完全不动。
        w1_batch_info = {"enabled": False}
        _do_color_batch = color_mode and _w1(req, "color_batch")
        _do_fabric_batch = (not color_mode and not pattern_mode
                            and _w1(req, "fabric_batch"))
        if _do_color_batch or _do_fabric_batch:
            if _do_color_batch:
                _batch_masks = [np.asarray(g.get("_color_gm"))
                                if g.get("_color_gm") is not None
                                else np.asarray(_group_mask(base, g)[0]) for g in groups]
            else:
                _batch_masks = [np.asarray(_group_mask(base, g)[0]) for g in groups]
            w1_batch_info = _w1_batch_plan(
                _batch_masks, images, prompt, matref_map, ao_map, relief_map, True)
            # batch_serial：按 sorted_by_depth 升序串行（记录顺序供端到端）
            if _do_fabric_batch and req.get("batch_serial"):
                try:
                    w1_batch_info["depth_order"] = batch_planner.sorted_by_depth(
                        [{"mask": m} for m in _batch_masks])
                except Exception as e:                        # noqa: BLE001
                    w1_batch_info["depth_error"] = f"{type(e).__name__}: {e}"
            drop = set(range(len(images))) - set(w1_batch_info["keep_figures"])
            if drop:
                keep = sorted(w1_batch_info["keep_figures"])
                remap = {old: new for new, old in enumerate(keep)}
                images = [images[i] for i in keep]
                # prompt / hard_lock 里的 F<old> / Figure <old> 同步重映射
                def _remap_figs(text: str) -> str:
                    return re.sub(
                        r"\b(Figure |F)(\d+)\b",
                        lambda m: m.group(1) + str(remap.get(int(m.group(2)),
                                                           int(m.group(2)))), text)
                prompt = _remap_figs(prompt)
                sys.stderr.write(
                    f"  [{'W1' if _do_color_batch else 'W2'}分批] "
                    f"{w1_batch_info.get('batches')} 批；"
                    f"图 {w1_batch_info['n_images_in']}→{len(images)}（淘汰可选参考图 "
                    f"{w1_batch_info['trimmed']} 张）\n")

        if extra:
            prompt += "\n\n[EXTRA USER INTENT]\n" + extra
            if color_mode:
                prompt = _w1_trim_color_prompt(prompt, _color_prompt_budget)
        n_ao = sum(1 for x in ao_map if x)
        n_relief = sum(1 for x in relief_map if x)
        n_matref = sum(1 for x in matref_map if x)
        sys.stderr.write(
            f"  [{'色系直传' if color_mode else ('图案直传' if pattern_mode else '权重直传')}] 原图 {W}×{H} + {len(groups)} 组逐组配对"
            f"（共 {len(images) - 1} 张参考图"
            f"{'，图案按 LAYOUT 平面草案送图（不送成品参考答案）' if pattern_mode and not _mat_page and not _preset_txt else ('，含' + _pv_src + '目标锚点' if pv is not None else '，无目标锚点')}"
            f"{_pat_tpl_name}"
            f"{f'，含 {n_matref} 张选区材质参考（AI 自判）' if n_matref else ''}"
            f"{f'，含 {n_ao} 张面料 AO 参考' if n_ao else '，无 AO 参考'}"
            f"{f'，含 {n_relief} 张高度/法线凹凸参考' if n_relief else ''}），"
            f"组名={[g.get('name') for g in groups]}，"
            f"硬性施工单 {len(hard_lock)} 字符，材质物理 {len(material_block)} 字符\n"
        )

        size_is_native = {"1k": "1K", "2k": "2K", "4k": "4K"}
        is_native = cfg.get("provider") in ("narwhal", "local")

        # ---- 漏画重试（retry_on_uncovered，默认开）----
        # 拿到 AI 原片先量「选区内有多少像素没动」；超标就重发一次。
        # 内网端点零成本，只多花 ~50 秒；不重发的话下游只能平铺补齐，
        # 成片看着"成功"，其实那块材质是本地涂的。
        _retry_on = req.get("retry_on_uncovered", True) is not False
        _retry_thr = float(req.get("retry_uncovered_thr", 0.20))
        _paint_thr = float(req.get("retry_unpainted_thr", UNPAINTED_THR))
        _retry_max = max(0, int(req.get("retry_uncovered_max", 2)))
        _retry_secs = float(req.get("retry_uncovered_budget", 150.0))
        _u_mask = None
        _u_tgt = None
        _u_expect = 999.0
        if _retry_on and groups:
            try:
                _u_mask = np.zeros((base.size[1], base.size[0]), dtype=bool)
                _u_expect = 0.0
                for _g in groups:
                    _gm = _g.get("_color_gm")
                    if _gm is None:
                        _gm, _a, _bb = _group_mask(base, _g)
                    if _gm is None:
                        continue
                    _gm = np.asarray(_gm, dtype=bool)
                    _u_mask = _u_mask | _gm
                    _tgt = None
                    _hex = _g.get("color") or ""
                    if not _hex and isinstance(_g.get("color_spec"), dict):
                        _stops = _g["color_spec"].get("stops") or []
                        _hex = (_stops[0].get("px") or "") if _stops else ""
                    if _hex:
                        try:
                            _tgt = np.array(
                                [int(str(_hex).lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)],
                                dtype=np.float32)
                        except Exception:                  # noqa: BLE001
                            _tgt = None
                    elif _g.get("fabric"):
                        _sw = Handler._decode_image(_g.get("fabric") or "")
                        if _sw is not None:
                            _tgt = _median_rgb(_sw)
                    if _tgt is not None:
                        _ex = expects_color_change(base, _gm, _tgt)
                        # 记下「色差最大」那组的目标色，作为铺料判定的参照
                        if _ex >= _u_expect or _u_tgt is None:
                            _u_expect, _u_tgt = _ex, _tgt
                if not _u_mask.any() or _u_expect < UNCOVERED_EXPECT_MIN:
                    _retry_on = False
                    if _u_expect < UNCOVERED_EXPECT_MIN:
                        sys.stderr.write(
                            f"  [漏画重试] 目标色与底图差 {_u_expect:.0f} < "
                            f"{UNCOVERED_EXPECT_MIN:.0f}（本来就该保持原样），不重试\n")
            except Exception as _e:                            # noqa: BLE001
                _retry_on = False
                sys.stderr.write(f"  [漏画重试] 初始化跳过: {type(_e).__name__}: {_e}\n")

        _retry_log = []
        _miss_log = []
        _miss = None
        _t_gen = time.time()
        try:
            for _attempt in range(_retry_max + 1):
                # 图案透明 PNG：把对应 swatch Figure 标成「合成中性灰」再送上游，
                # 避免 convert('RGB') 的第二次 alpha 丢失（白/黑底→铺白/污染暗部）。
                _pat_alpha_idx = set()
                if pattern_mode:
                    for _gi, _sfig in enumerate(fig_map):
                        _vg = valid_groups[_gi] if _gi < len(valid_groups) else None
                        if _sfig and _vg is not None and _vg.get("_pat_has_alpha"):
                            _pat_alpha_idx.add(_sfig)
                # 送图诊断（材质页）：逐张列出真正送进模型的图片，一锤定音是否混入了参考图。
                # 正常材质页应只有：Figure 1 原图 + 每组一张 mask（共 1+组数 张），无小样/锚点。
                if _mat_page:
                    _fig_desc = []
                    for _ii, _im in enumerate(images, 1):
                        _mb = io.BytesIO()
                        try:
                            _im.convert("RGB").save(_mb, format="PNG")
                            _kb = len(_mb.getvalue()) // 1024
                        except Exception:                # noqa: BLE001
                            _kb = -1
                        _fig_desc.append(
                            f"F{_ii}={_im.size[0]}x{_im.size[1]}/{_kb}KB")
                    sys.stderr.write(
                        f"  [送图诊断·材质页] 共 {len(images)} 张: {' '.join(_fig_desc)} | "
                        f"prompt前120字={prompt[:120]!r}\n")
                out, info = gen_api.generate(
                    images, prompt, cfg, model=model, timeout=timeout,
                    image_size=(size_is_native.get(quality) if is_native else None),
                    total_timeout=GEN_BUDGET,
                    aspect_ratio=aspect_for_size(base.size),
                    alpha_bg_idx=(_pat_alpha_idx or None),
                )
                # 上游只给标准画幅，居中裁回上传图比例：不拉伸，选区才不会整体错位
                out = fit_output_to_aspect(out, base.size)
                # 坐标系归一：后面「区域冻结 / 织纹保真 / 结构关系」全部按原图坐标
                # 光栅化选区，成品尺寸必须先对齐原图，否则区域锁会失效或选区错位。
                if out.size != base.size:
                    sys.stderr.write(
                        f"  [尺寸归一] AI 成片 {out.size[0]}×{out.size[1]} → "
                        f"原图 {base.size[0]}×{base.size[1]}\n")
                    out = out.resize(base.size, Image.LANCZOS)

                if not _retry_on:
                    break
                _miss = uncovered_rate(out, base, _u_mask)
                # 主判据换成「铺料比例」：差异口径会把「保留包边」误判成「没画」。
                _painted, _psep = painted_fraction(out, base, _u_mask, _u_tgt)
                if _psep < UNCOVERED_SEP_MIN:
                    # 目标色与底图色度几乎一样（白网布贴白网布）：模型不可能
                    # 产生色度变化，差异口径的 miss 只反映纹理/明度抖动，
                    # 拿它重发是白等一趟 —— 直接放行，交给补齐走彩度口径兜底。
                    sys.stderr.write(
                        f"  [漏画重试] 目标色与底图色度仅差 {_psep:.1f}"
                        f"（同色换料），不做重发判断\n")
                    break
                _bad = 1.0 - _painted
                _thr_use = _paint_thr
                _retry_log.append(round(_bad, 4))
                _miss_log.append(round(_miss, 4))
                _go, _why = retry_decision(_retry_log, _thr_use, _retry_max)
                if not _go:
                    if _why.startswith("漏画稳定"):
                        sys.stderr.write(
                            f"  [漏画重试] 连续两次都是未铺 {100 * _bad:.1f}%，"
                            f"判定该样本确定性漏画，停止重发\n")
                    break
                if time.time() - _t_gen > _retry_secs:
                    sys.stderr.write(
                        f"  [漏画重试] 未铺 {100 * _bad:.1f}%（差异口径漏画 {100 * _miss:.1f}%），"
                        f"但已耗时 {time.time() - _t_gen:.0f}s 超预算，不再重发\n")
                    break
                sys.stderr.write(
                    f"  [漏画重试] 第 {len(_retry_log)} 次未铺 {100 * _bad:.1f}% "
                    f"> {100 * _thr_use:.0f}%（差异口径漏画 {100 * _miss:.1f}%），"
                    f"重发（{len(_retry_log)}/{_retry_max}）\n")
            if _retry_log:
                info["uncovered_rate"] = _miss_log[-1]
                info["unpainted_rate"] = round(1.0 - _retry_log[-1], 4)
                info["uncovered_tries"] = len(_retry_log) - 1
                info["uncovered_log"] = _miss_log
                sys.stderr.write(
                    f"  [漏画重试] 采用第 {len(_retry_log)} 次出片，未铺 "
                    f"{100 * _retry_log[-1]:.1f}%（差异口径漏画 {100 * _miss_log[-1]:.1f}%）\n")
        except Exception as e:                                   # noqa: BLE001
            sys.stderr.write(f"  权重直传生图失败: {e}\n")
            log_gen_error("权重直传生图", e, {
                "module": module_tag(req), "size": list(base.size),
                "groups": len(groups), "quality": quality, "timeout": timeout,
                "images": len(images), "prompt_chars": len(prompt),
                "color_mode": color_mode, "pattern_mode": pattern_mode,
            })
            log_gen_request("GEN_FAIL", t0, {
                "size": list(base.size), "groups": len(groups),
                "quality": quality, "error": str(e)[:200],
            })
            return self._json({"ok": False, "msg": f"生图失败：{e}"}, 502)

        raw_out = out.copy()                    # 保留 AI 原图，便于对比
        lock_meta = {"enabled": False}
        # 区域贴回：只把选区外的像素还原成原图、保住鞋子结构。
        # 选区内 100% 保留 AI 生图结果，不做任何本地渲染介入
        # （纹理锁定 / 高频回注已下线，避免本地贴图覆盖 AI 生成的面料）。
        # 2026-12-08 材质页强制开启：GEN_V2 把回贴关掉了，面料页可以接受模型
        # 顺手重画整张图，但材质替换不能 —— 一旦不回贴，模型会把鞋跟轮廓、
        # 鞋身比例、背景一起重画，表现就是「选区形变」。材质页一律回贴，
        # 且按 strict（用户画的那条线）冻结，不外扩。
        if req.get("texture_lock", True) or _mat_page:
            try:
                locked = out.copy()
                # 区域外强制回贴原图。strict_region：冻结边界 = 用户画的那条线，
                # 还是含外扩缓冲圈。
                #   2026-12-02：两页统一改为「含缓冲圈 + 圈内渐隐」。旧版面料页
                #   默认严格（按用户那条线硬切），把送 AI 的扩圈过渡整圈盖掉 ——
                #   表现就是选区边缘一刀切、相交选区有接缝、AI 没画到的边留原色。
                #   现在冻结边界用扩后的总 mask，圈内再按距离渐隐回原图，所以
                #   真正的「改动范围」仍止于扩圈外沿（比原选区多一圈），圈外
                #   一像素不动；圈内是自然过渡，不再是贴纸边。
                #   req 显式传 strict_region=True 可退回严格模式。
                #   材质页恒 strict：冻结边界只能是用户画的轮廓，外扩一圈就等于
                #   默许模型在原轮廓外再造结构（形变的直接来源）。
                strict = bool(req.get("strict_region", False)) or _mat_page
                ovr = None if strict else (
                    expanded_total if expanded_total is not None else None)
                locked = _hard_freeze_outside(locked, base, groups, feather=3,
                                              mask_override=ovr)
                vl = _verify_region_lock(locked, base, groups, tol=3.0,
                                         mask_override=ovr)
                out = vl["img"]
                ring_meta = {"enabled": False}
                if not strict and expanded_masks:
                    try:
                        rmin = float(req.get("ring_min_alpha", 0.25))
                    except (TypeError, ValueError):
                        rmin = 0.25
                    _fabric_mode = not color_mode and not pattern_mode
                    _smooth = ((color_mode and _w1(req, "color_smooth_boundary")) or
                               (_fabric_mode and _w1(req, "fabric_smooth_boundary")))
                    out, ring_meta = _fade_color_ring(
                        out, base, [g.get("mask") for g in groups],
                        expanded_masks, int(radius), ring_min_alpha=rmin,
                        smooth_zero_tail=_smooth)
                    if ring_meta.get("enabled"):
                        sys.stderr.write(
                            f"  [边界羽化] 选区外 {int(radius)}px 缓冲圈已按距离渐隐"
                            f"（{ring_meta['faded_px']}px，贴选区 100% → 圈外沿 "
                            f"{int(rmin * 100)}%）\n")
                lock_meta = {
                    "enabled": True,
                    "strict": bool(strict),
                    "outside_changed_px": vl["outside_changed_px"],
                    "ring": ring_meta,
                }
                sys.stderr.write(
                    f"  [区域贴回] 选区内 100% 保留 AI 生图，区域外回贴原图"
                    f"（{'严格按选区' if strict else f'含 {int(radius)}px 缓冲圈，圈内渐隐'}），"
                    f"越界改动={vl['outside_changed_px']}px\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [区域贴回] 失败，保留 AI 原图: {type(e).__name__}: {e}\n")
                lock_meta = {"enabled": False, "error": str(e)}
        lock_meta["mask_refine"] = refine_meta

        # 区域补全（色系版）：模型只染了它认得出的那几块（皮革拼条/眼片/包边原样
        # 留着），剩下的用同一支色卡的物理换色补上。必须排在色系校准**之前**：
        # ① 「有没有动过」要拿 AI 原片跟原图比，校准改过色就判不出来了；
        # ② 校准看的是这一组的整体色/明/细节，补丁也得一起被校准到色卡上。
        cf_meta = {"enabled": False}
        if color_mode:
            try:
                out, cf_meta = _color_fill_uncovered(out, base, groups, req)
                if cf_meta.get("enabled"):
                    sys.stderr.write(
                        "  [区域补全] "
                        + "、".join(f"{x['name']}（{x['class_cn']}）补 {x['filled_px']}px"
                                   f"（占该组 {x['ratio'] * 100:.0f}%）"
                                   for x in cf_meta["groups"]) + "\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [区域补全] 失败: {type(e).__name__}: {e}\n")
        lock_meta["color_fill"] = cf_meta

        # 色系成片校准：颜色仍取色卡，光影/镜面取 AI 成片；模型把材质画平的那几组
        # 从原图借回光影与细节（判据见 color_render.flatness）。必须排在区域贴回
        # 之后、收口冻结之前 —— 让边界溢出的几像素由最后那道冻结清掉。
        col_meta = {"enabled": False}
        if color_mode:
            try:
                out, col_meta = _color_render_pass(out, base, groups, req)
                if col_meta.get("enabled") or col_meta.get("groups"):
                    def _fmt_col(x):
                        bits = [f"{x['name']}·{x['class_cn']} ΔE{x['dE']}"]
                        if abs(x.get("dL") or 0) >= 10:
                            bits.append(f"ΔL{x['dL']}")
                        fixed = False
                        for key, tag in (("w_color", "色度"), ("w_light", "明度"),
                                         ("w_detail", "细节")):
                            if (x.get(key) or 0) >= 0.1:
                                bits.append(f"{tag}{x[key]:.2f}")
                                fixed = True
                        if not fixed:
                            bits.append("AI 合格·保留")
                        return " ".join(bits)

                    sys.stderr.write(
                        "  [色系校准] "
                        + "、".join(_fmt_col(x) for x in col_meta.get("groups") or [])
                        + ("（全部保留 AI 原片）" if col_meta.get("skipped") else "") + "\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [色系校准] 失败，保留 AI 原片: {type(e).__name__}: {e}\n")

        # W1 color_seam_fit：色系交界贴合（首次让色系走共用结构关系代码）。
        # ① _structure_relation_pass 现在显式吃 color_mode 开关，不碰面料默认路径；
        # ② 1px 边界线 → G4 seam_lock_overlay 把原图暗缝回注，只动 L。
        seam_meta = {"enabled": False}
        if color_mode and _w1(req, "color_seam_fit"):
            try:
                _seam_req = dict(req, edge_contact_gain=0.22, _allow_color_seam=True)
                out, seam_meta = self._structure_relation_pass(out, base, groups, _seam_req)
                boundary = np.zeros((base.height, base.width), bool)
                for g in groups:
                    gm, _a, _ = _group_mask(base, g)
                    if gm is None or not gm.any():
                        continue
                    # 内边界 1px（形态学 erode 差分）
                    inner = gm & ~_dilate_square(~gm, 1)
                    boundary |= inner
                if boundary.any():
                    out = target_preview.seam_lock_overlay(
                        out, base, boundary, band_px=4, strength=0.65)
                seam_meta["seam_lock"] = bool(boundary.any())
                sys.stderr.write(
                    f"  [色系交界] 接触阴影 + 缝线锁定（{seam_meta.get('groups', 0)} 组）\n")
            except Exception as e:                            # noqa: BLE001
                sys.stderr.write(
                    f"  [色系交界] 失败，保留原样: {type(e).__name__}: {e}\n")
        lock_meta["color_seam"] = seam_meta
        lock_meta["color_render"] = col_meta

        # W1 color_crop_regen：失败回退式重试 / 强制裁剪重绘。
        # baseline 用 G0 实测中位（reports/G0-report.md §2），judge_color 必须传它，
        # 否则绝对门槛会让每个请求都重试。
        crop_meta = {"enabled": False, "groups": []}
        if color_mode and _w1(req, "color_crop_regen"):
            _w1_baseline = {
                "residual": 0.420, "dE_p90": 22.467, "dL": -5.119, "detail": 0.938}
            try:
                out, crop_meta = _w1_crop_regen(
                    out, base, groups, req, _w1_baseline, cfg, model, timeout)
            except Exception as e:                            # noqa: BLE001
                sys.stderr.write(
                    f"  [裁剪重绘] 整体失败，保留原片: {type(e).__name__}: {e}\n")
        lock_meta["color_crop_regen"] = crop_meta

        # 织纹保真：AI 只学到「蓝色网布」这类概念，颜色对但织纹拓扑会被改掉
        # （圆形华夫格→菱形网格）。这里按组把真实面料高频回注到 AI 光影上；
        # 失败自动降级为纯 AI 结果，绝不让后处理毁掉成片。
        tex_meta = {"enabled": False}
        # 2026-12-07 意图模式：Lovart 写法让模型自己把织纹画对（Via Marte 实测
        # raw on 颗粒自然、无网格），本地高频回注反而把好纹理压平。意图模式下
        # 默认跳过，可显式 texture_fidelity_force=true 找回。
        # 2026-12-07 分类策略：skip_postprocess 可按类关闭（让后处理重新参与）。
        # 优先级：req 显式 intent_postprocess > 分类策略 skip_postprocess > 默认 True。
        _pol_post = fabric_gen_policy.resolve(
            None, fabric_gen_policy.load()) if fabric_gen_policy.load().get("enabled") else {}
        _skip_by_policy = _pol_post.get("skip_postprocess", True)
        if "intent_postprocess" in req:
            _intent_skip_post = bool(_intent) and req.get("intent_postprocess") is not True
        else:
            _intent_skip_post = bool(_intent) and bool(_skip_by_policy)
        # 图案跳过织纹保真：该 pass 会按 mode 把 swatch 平铺进整个 mask，
        # 等于给单图模式补了一层底（选区里 motif 之外多一层淡图案）。
        _pat_skip_texfid = pattern_mode and _pat_sw(req, "pattern_skip_texfid")
        if not color_mode and not _intent_skip_post and not _pat_skip_texfid:
            try:
                out, tex_meta = self._texture_fidelity_pass(out, base, groups, req)
                if tex_meta.get("enabled"):
                    sys.stderr.write(
                        f"  [织纹保真] 已回注 {len(tex_meta['groups'])} 组真实织纹"
                        f"（mix={tex_meta['mix']:.2f}）\n")
                elif tex_meta.get("error"):
                    sys.stderr.write(f"  [织纹保真] 跳过: {tex_meta['error']}\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [织纹保真] 整体失败，保留 AI 原图: {type(e).__name__}: {e}\n")
        lock_meta["texture_fidelity"] = tex_meta

        # 结构关系：所有面料（含皮革/麂皮等被织纹保真跳过的）都在交界处
        # 生成接触阴影/压边高光，消除平贴纸感。失败自动降级，不影响成片。
        struct_meta = {"enabled": False}
        # 图案页默认跳过：这个 pass 是「面料压进拼缝」的 3D 接触阴影 + 迎光亮边。
        # 印花是薄油墨，不该有厚度边；而且它会沿选区边界画一圈明暗线，
        # 正是用户说的「选区边缘割裂感」。图案的边界融合交给 prompt 的 EDGE 规则
        # 与后处理羽化，不用这层假边缘。
        _pat_skip_struct = (pattern_mode and not _mat_page
                            and not _pat_sw(req, "pattern_edge_contact"))
        if not color_mode and not _intent_skip_post and not _pat_skip_struct:
            try:
                out, struct_meta = self._structure_relation_pass(out, base, groups, req)
                if struct_meta.get("enabled"):
                    sys.stderr.write(
                        f"  [结构关系] {struct_meta['groups']} 组交界压边已生成"
                        f"（gain={struct_meta['edge_gain']:.2f}）\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [结构关系] 失败，保留原图: {type(e).__name__}: {e}\n")
        lock_meta["structure_relation"] = struct_meta

        # 锐度对齐：选区外是真实照片，选区内是模型出图，天生偏软。量出两边
        # 的梯度能量差距，只补缺口，避免「糊了一块贴纸」的观感。
        acuity_meta = {"enabled": False}
        if not color_mode:
            try:
                # 材质页把锐化上限从 45% 压到 15%：材质替换考的是表面质感，
                # 过度 unsharp 会把模型画出来的纹路/边界线一并锐化放大，
                # 看起来就像「参考图的线条被描了一遍」。压到 15% 仍有基本的
                # 锐度对齐，不会过锐出白边。
                out, acuity_meta = _match_region_acutance(
                    out, base, groups, max_amount=(0.15 if _mat_page else 0.45))
                if acuity_meta.get("enabled"):
                    sys.stderr.write(
                        f"  [锐度对齐] {acuity_meta['groups']} 组选区内锐度已对齐"
                        f"周围照片（+{int(acuity_meta['amount'] * 100)}%）\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [锐度对齐] 失败，保留原样: {type(e).__name__}: {e}\n")
        lock_meta["acutance"] = acuity_meta

        # 成片保险丝：逐组对比「后处理成片」与「AI 原图」的细节量，
        # 任何一组被后处理弄糊了就整组退回 AI（见 _quality_guard 说明）。
        # 2026-12-07：quality_guard=false 可关闭（质检整段去掉，完全信任模型输出）。
        guard_meta = {"enabled": False, "skipped": True}
        if not color_mode and req.get("quality_guard", True) is not False:
            try:
                out, guard_meta = _quality_guard(out, raw_out, base, groups)
                if guard_meta.get("enabled"):
                    sys.stderr.write(
                        "  [成片保险丝] 后处理让 "
                        + "、".join(f"{x['name']}({x['out_acu']}→{x['ai_acu']})"
                                   for x in guard_meta["reverted"])
                        + " 细节低于 AI 原图，已整组退回 AI\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [成片保险丝] 失败: {type(e).__name__}: {e}\n")
        lock_meta["quality_guard"] = guard_meta

        # 漏画补齐：模型在大选区里常「只换它认得出是布的那几块」，皮革拼条/
        # 眼片/包边原样留着 —— 用户看到就是「选了整鞋面却没换整鞋面」。
        # 必须排在保险丝之后：补齐用的是平铺面料，细节量天然低于 AI 渲染，
        # 放在前面会被保险丝判成「后处理弄糊了」而整组回退，等于白补。
        cov_meta = {"enabled": False}
        # 意图模式下模型把选区画完整（Via Marte 实测 AI 原片漏画仅 2.9%），
        # 平铺补齐只会把模型画对的区域涂成硬边色块，默认跳过。
        _pat_cov_src = (pattern_mode and not _mat_page and pv is not None
                        and _pv_src == "服务端渲染"
                        and _pat_sw(req, "pattern_coverage_fill_src"))
        # 图案页且拿不到服务端图案锚点时，宁可保留 AI 原片也不要用面料
        # render_local 去补（语义不同 → 鞋头会补出更密的第二套平铺）。
        _skip_cov = (pattern_mode and not _mat_page and not _pat_cov_src
                     and _pat_sw(req, "pattern_coverage_fill_src"))
        if _skip_cov:
            sys.stderr.write("  [漏画补齐] 图案页无图案锚点，跳过面料平铺补齐\n")
        elif not color_mode and not _intent_skip_post:
            try:
                out, cov_meta = _fill_uncovered(
                    out, base, groups, req,
                    base_bytes=self._image_bytes(base),
                    fill_src=(pv if _pat_cov_src else None))
                if cov_meta.get("enabled"):
                    sys.stderr.write(
                        "  [漏画补齐] "
                        + "、".join(f"{x['name']} 补 {x['filled_px']}px"
                                   f"（占该组 {x['ratio'] * 100:.0f}%）"
                                   for x in cov_meta["groups"])
                        + ("，选区内残留的原图已被图案覆盖\n"
                           if _pat_cov_src else "，选区内残留的原图已被面料覆盖\n"))
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [漏画补齐] 失败: {type(e).__name__}: {e}\n")
        lock_meta["coverage"] = cov_meta

        # PBR 纹理落地：AI 常只学到颜色没学到纹理拓扑（荔枝纹画成斜纹）。
        # 用面料包的 albedo 高频 + height 法线光影把真实纹理铺进选区，
        # 必须排在材质物理之前（后者从成片提颗粒法线，纹理对了法线才对）。
        pbr_meta = {"enabled": False}
        _pat_skip_pbr = (pattern_mode and not _mat_page
                         and _pat_sw(req, "pattern_skip_pbr"))
        # 纹理落地独立于「后处理」总闸：用户只想要纹理补正、不要其它后处理时，
        # 显式 pbr_texture=true 仍要执行（前端只有勾「纹理落地」才传 true）。
        _pbr_standalone = req.get("pbr_texture") is True
        if (not color_mode and not _pat_skip_pbr
                and (not _intent_skip_post or _pbr_standalone)):
            try:
                out, pbr_meta = _pbr_texture_pass(out, base, groups, req)
                if pbr_meta.get("enabled"):
                    sys.stderr.write(
                        "  [PBR纹理落地] "
                        + "、".join(f"{x['name']}·{x['pack']}"
                                   for x in pbr_meta["groups"])
                        + " 已按真实面料纹理重铺\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [PBR纹理落地] 失败: {type(e).__name__}: {e}\n")
        lock_meta["pbr_texture"] = pbr_meta

        # 材质物理：把「毛绒 / 皮革 / 针织」的画法从平涂色块拉回真实材质。
        # 必须排在漏画补齐之后（补丁也要吃到毛丝/高光/浮雕），
        # 排在保险丝之后（它主动改光影，会干扰"细节量"判定）。
        #
        # 2026-12-08 材质页一律跳过（重要）：
        # 这个 pass 的织物分支会「拿材质贴图的亮度当法线，按光向逐像素重打光」，
        # 也就是把参考小样的纹理**本地铺进选区**。材质页已经不把参考图送给模型，
        # 但这一步会绕过前面所有拦截，直接把示例图的纹理/线条画到成品上 ——
        # 表现就是「鞋底上全是选区里填的参考图线条」。
        # 材质页的材质信息全部来自文字，本地再按错误的材质大类重打光只会破坏它。
        mat_meta = {"enabled": False, "skipped": "material_page"}
        # 图案页同样跳过（2026-12-08）：图案是印在**原有材质**上的油墨层，
        # 材质大类重打光（纺织分支尤其）会拿图案小样的亮度当法线，再按光向
        # 逐像素重打光 —— 等于把印花当成「织出来的凹凸」二次渲染。表现就是
        # 图案被拉出立体阴影、母题被迫重排（形变），同时原图的拼缝/走线
        # 被这层假法线压平（结构不清晰）。图案的立体感由 motif 合成 +
        # 曲面光影继承提供，不需要这一步。
        _pat_skip_matphys = (pattern_mode and not _mat_page
                             and _pat_sw(req, "pattern_skip_material_physics"))
        if _pat_skip_matphys:
            mat_meta = {"enabled": False, "skipped": "pattern_page"}
        # 关掉「后处理」总闸时这两道也一并跳过：用户要的是裸 AI 原片，
        # 只在他显式勾了纹理落地时补纹理。
        elif not color_mode and not _mat_page and not _intent_skip_post:
            try:
                out, mat_meta = _material_physics_pass(out, base, groups, req,
                                                      base_bytes=self._image_bytes(base))
                if mat_meta.get("enabled"):
                    sys.stderr.write(
                        "  [材质物理] "
                        + "、".join(f"{x['name']}·{x['class_cn']}"
                                   for x in mat_meta["groups"])
                        + " 已按材质大类重打光\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [材质物理] 失败: {type(e).__name__}: {e}\n")
        lock_meta["material_physics"] = mat_meta

        # 曲面光影继承（2026-12-07）：把原图低频明暗搬到新面料上，修「像贴纸」。
        # 放在材质物理之后 —— 重打光会重新分配高光，这里要的是最终的那一层
        # 「曲面朝向」信息，晚做才不会被覆盖。只动低频，不碰纹理与色相。
        shade_meta = {"enabled": False}
        if not color_mode and not _intent_skip_post:
            try:
                out, shade_meta = _curvature_shade_pass(out, base, groups, req)
                if shade_meta.get("enabled"):
                    sys.stderr.write(
                        "  [曲面光影] "
                        + "、".join(f"{x['name']}(gain {x['gain']}, σ{x['sigma']})"
                                   for x in shade_meta["groups"])
                        + " 已继承原图低频明暗\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [曲面光影] 失败: {type(e).__name__}: {e}\n")
        lock_meta["curvature_shade"] = shade_meta

        # 远处还原：模型有时会顺手把整只鞋都换掉（只圈了后跟、成片整面上色）。
        # 只还原「离选区 >24px 且明显改色」的像素，边界圈内不动，
        # 所以不影响模型自己做的过渡与投影。
        far_meta = {"enabled": False}
        if not color_mode:
            try:
                out, far_meta = _far_outside_guard(out, base, groups, req)
                if far_meta.get("enabled"):
                    sys.stderr.write(
                        f"  [远处还原] 选区外跑题改动 {far_meta['restored_px']}px "
                        f"已还原成原图\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [远处还原] 失败: {type(e).__name__}: {e}\n")
        lock_meta["far_guard"] = far_meta

        # W2 fabric_crop_regen：未识别区域 / 漏画 >0.15 / judge_fabric 不达标 →
        # 局部放大重绘 + paste_back 精准回贴。放在材质物理之后、收口冻结之前。
        crop_fabric_meta = {"enabled": False, "groups": []}
        if not color_mode and _w1(req, "fabric_crop_regen"):
            try:
                out, crop_fabric_meta = _w2_crop_regen(
                    out, base, groups, req, cfg, model, timeout)
                if crop_fabric_meta.get("enabled"):
                    sys.stderr.write(
                        f"  [面料裁剪重绘] {len(crop_fabric_meta['groups'])} 组已局部重绘回贴\n")
            except Exception as e:                            # noqa: BLE001
                sys.stderr.write(
                    f"  [面料裁剪重绘] 整体失败，保留原片: {type(e).__name__}: {e}\n")
        lock_meta["fabric_crop_regen"] = crop_fabric_meta

        # 图案 motif 级精确合成（2026-12-07 改造步骤 1-9）：
        # 按 opacity 把 AI 成片混合回原图，motif_mask 之外（透明图元的空白处）
        # 100% 保留原鞋面。多组用「各组 eff_mask × opacity 求并集」一次性混合，
        # 避免逐组叠加过曝。必须在收口冻结之前，否则会被 _hard_freeze 覆盖。
        pat_recompose_meta = {"enabled": False}
        if (pattern_mode and _PATTERN_ENGINE and pattern_render is not None
                and _pat_sw(req, "pattern_motif_lock")):
            try:
                _union_arr = _total_region_mask(groups, W, H).astype(np.float32)
                _motif_arr = np.zeros((H, W), dtype=np.float32)
                _motif_hit = False
                _op = 1.0
                _mi = 0
                for _g in groups:
                    _em = _g.get("_eff_mask")
                    _op = _numv(_g, "opacity", 1.0)
                    if _em is None:
                        continue
                    _ea = np.asarray(
                        _em.convert("L").resize((W, H), Image.Resampling.BILINEAR),
                        dtype=np.float32) / 255.0
                    _motif_arr = np.maximum(_motif_arr, _ea * float(np.clip(_op, 0.0, 1.0)))
                    _motif_hit = True
                    _mi += 1
                if _motif_hit and _motif_arr.max() > 0.01:
                    _motif_img = Image.fromarray(
                        np.clip(_motif_arr * 255.0, 0, 255).astype(np.uint8), "L")
                    _union_img = Image.fromarray(
                        np.clip(_union_arr * 255.0, 0, 255).astype(np.uint8), "L")
                    # op 已经乘进 _motif_arr，传给合成函数时用 1.0 避免二次相乘
                    out = pattern_render.pattern_post_recompose(
                        base, pv if pv is not None else base, out, _union_img,
                        mat_class=(groups[0].get("mat_class") or pattern_render.DEFAULT_CLASS
                                   if groups else pattern_render.DEFAULT_CLASS),
                        detail_reinject=0.45,   # 0.20 太弱：缝线/高光/粒纹被抹平 → 整体偏脏
                                                # 提到 0.45（介于 0.20 和皮革 0.55 之间）
                                                # 既保留印刷层的平面感，又有足够高频不发灰
                        motif_mask=_motif_img, opacity=1.0)
                    pat_recompose_meta = {
                        "enabled": True, "groups": _mi,
                        "motif_cov": round(float((_motif_arr > 0.1).mean()), 4)}
                    sys.stderr.write(
                        f"  [图案合成] motif 级回贴 {_mi} 组，覆盖 "
                        f"{pat_recompose_meta['motif_cov'] * 100:.1f}%（线性混合）\n")
                else:
                    sys.stderr.write("  [图案合成] 无有效 motif mask，保留 AI 原图\n")
            except Exception as e:                            # noqa: BLE001
                sys.stderr.write(
                    f"  [图案合成] 失败，保留 AI 原图: {type(e).__name__}: {e}\n")
        lock_meta["pattern_recompose"] = pat_recompose_meta

        # 三期步骤 3-1：遮挡物回贴（鞋带/扣件/内衬压在鞋面上的部分）。
        # 图案走的权重直传链路原本没有这一步，AI 会把图案印到鞋带上 ——
        # 比贴图感更不可接受。必须在 pattern_post_recompose 之后、
        # _hard_freeze_outside 之前，否则鞋带上的图案会被再度合成回去。
        pat_occl_meta = {"enabled": False}
        if pattern_mode and _pat_sw(req, "pattern_occluder") and structure_expand:
            try:
                _bb = self._image_bytes(base)
                _occl = structure_expand.occluder_mask(_bb, groups, (W, H))
                if _occl is not None and np.asarray(_occl).any():
                    out = _restore_occluders(out, base, _occl)
                    pat_occl_meta = {"enabled": True}
                    sys.stderr.write("  [图案遮挡] 鞋带/扣件/内衬已回贴原图\n")
            except Exception as e:                            # noqa: BLE001
                sys.stderr.write(
                    f"  [图案遮挡] 失败，跳过: {type(e).__name__}: {e}\n")
        lock_meta["pattern_occluder"] = pat_occl_meta

        # 收口冻结：织纹回注 / 压边 / 锐度对齐都带羽化，边界会有几像素外溢。
        # 最后再冻一次，保证「选区外 == 原图」是硬约束，而不是近似。
        # 色系页的边界要跟第一道贴回一致（含缓冲圈），否则刚做好的圈内渐隐
        # 会被这里按用户那条线重新切掉。
        if lock_meta.get("enabled"):
            try:
                # 与第一道贴回用同一个边界（默认含扩圈），否则圈内渐隐会被重切。
                strict = req.get("strict_region", False)
                ovr = None if strict else (
                    expanded_total if expanded_total is not None else None)
                out = _hard_freeze_outside(out, base, groups, feather=2,
                                           mask_override=ovr)
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [收口冻结] 失败: {type(e).__name__}: {e}\n")

        # 绒毛外溢：长毛在选区边界上必须有几缕伸出去，否则就是"贴纸剪出来的硬边"。
        # 只画在背景上、且必须在收口冻结之后（之前做会被还原）。
        spill_meta = {"enabled": False}
        if lock_meta.get("enabled") and not color_mode:
            try:
                out, spill_meta = _fur_spill(out, base, groups, req,
                                             base_bytes=self._image_bytes(base))
                if spill_meta.get("enabled"):
                    sys.stderr.write(
                        f"  [绒毛外溢] 边界飞毛 {spill_meta['spilled_px']}px"
                        f"（半径 {spill_meta['radius_px']}px，背景+相邻鞋面）\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [绒毛外溢] 失败: {type(e).__name__}: {e}\n")
        lock_meta["fur_spill"] = spill_meta

        log_gen_request("OK", t0, {
            "size": list(base.size), "groups": len(groups),
            "quality": quality, "upstream_s": info.get("elapsed_s"),
            "aspect": info.get("aspect_ratio"),
        })
        # 上游走了哪条路：Flow2API 包装器是「Flow 主路径 → Gemini 兜底」，
        # 兜底路径对 mask 约束明显更弱（2026-12-04 漏画 36%~61% 期间唯一能拿到的
        # 上游侧线索）。每次生成打一行，便于把漏画和路径对上。
        sys.stderr.write(
            f"  [上游] {info.get('upstream_path') or '?'} @ {info.get('upstream')}"
            f"（第 {info.get('attempt')} 次尝试，{info.get('elapsed_s')}s，"
            f"keys={info.get('raw_keys')}）\n")
        # 现象级线索：漏画率和上游路径同屏，便于一眼看出「是端点没画还是兜底路径弱」
        if info.get("uncovered_rate") is not None:
            sys.stderr.write(
                f"  [漏画] 选区未动 {100 * info['uncovered_rate']:.1f}%，"
                f"重发 {info.get('uncovered_tries', 0)} 次，"
                f"历程 {info.get('uncovered_log')}\n")
        return self._json({
            "ok": True,
            "image": self._b64png(out),
            "image_raw": self._b64png(raw_out),  # 锁定前的 AI 原图（对比用）
            "prompt": prompt,
            "regions": regions,
            "ms": round((time.time() - t0) * 1000),
            "gen": {"provider": info.get("provider"), "model": model,
                    "size": list(out.size), "elapsed_s": info.get("elapsed_s"),
                    "aspect_ratio": info.get("aspect_ratio"),
                    "uncovered_rate": info.get("uncovered_rate"),
                    "uncovered_tries": info.get("uncovered_tries")},
            "pipeline": "weight_direct",
            "color_mode": color_mode,
            "pattern_mode": pattern_mode,
            # 本次是否走了材质库预埋提示词（前端据此在结果说明里标注）
            "preset_prompt": bool(_preset_txt),
            # 纯文字材质：只送了原图 + 遮罩 + 文字，没送参考小样（材质页新口径）
            "text_only": bool(_text_only),
            # 锚点来源：图案页现在是「平面布局草案」，不再送成品参考答案；
            # 面料/色系页仍是确定性预览锚点，前端据此提示锁定方式。
            "anchor_source": ("pattern_layout"
                              if pattern_mode and not _mat_page and not _preset_txt
                              else (_pv_src if pv is not None else "none")),
            "c1": {"strength": round(c1_strength, 2),
                   "fit": "L_final = 0.84 × L_target + 3.7"},
            "texture_lock": lock_meta,
            "w2": {"fabric_union": fabric_union_meta,
                   "prompt_chars": len(prompt),
                   "n_images": len(images)},
            "expand": {"enabled": bool(used_radius), "radius_px": int(used_radius),
                       "baseline": "short_side_1pct_clamped_6_12"},
        })

    def _generate_two_stage(self, base, composite, groups, cfg, model, quality,
                            timeout, mesh_group_infos, extra, t0, expand_meta=None,
                            occl=None, opts=None):
        opts = opts or {}
        """
        两阶段：
          阶段一（局部精修）——输入 = [贴图, 黑白mask]，原分辨率 1K，只精修白区。
          阶段二（整体升清）——输入 = [阶段一结果]，2K/4K，选区内容像素级锁定。
        返回与 api_generate 相同的响应 dict；失败返回 {"error": ...}。
        """
        W, H = base.size
        regions = "、".join(g["name"] for g in groups) or "标记区域"
        size_is_native = {"1k": "1K", "2k": "2K", "4k": "4K"}
        is_native = cfg.get("provider") in ("narwhal", "local")
        stage2_raw_for_cmp = None

        # -------- 阶段一：选区局部精修 --------
        t1 = time.time()
        mask_img = _edit_mask_image(W, H, groups, occl=occl)
        fabric_block = _fabric_block_from_composite(composite, groups)
        prompt1 = LOCAL_REFINE_PROMPT.replace("{region_fabric}", fabric_block)
        # 材质物理描述：识别目标面料 + 鞋上原材质，给出「原材质→目标材质」的换材要点。
        # 以前只在旧单阶段链路用，两阶段一直是空的。
        material_block = _material_block(
            base, groups, self._image_bytes(base) if hasattr(self, "_image_bytes") else None)
        if material_block:
            prompt1 += "\n\n" + material_block
            sys.stderr.write(f"  [材质物理] 已注入 {len(material_block)} 字符\n")
        # 控制锁：把编辑器里的缩放/旋转/明暗/区域占比/材质名 + 实测母题周期复述给模型。
        # 数值早已烧进 Figure 1，这里只是让模型「读得到」，避免它按自己的密度重排。
        control_block = _control_lock_block(base, groups)
        if control_block:
            prompt1 += "\n\n" + control_block
            sys.stderr.write(f"  [控制锁] 已注入 {len(control_block)} 字符"
                             f"（缩放/旋转/明暗/区域占比/材质/母题周期）\n")
        if extra:
            prompt1 += "\n\n[EXTRA USER INTENT]\n" + extra
        sys.stderr.write(f"  [两阶段·1/2] 选区局部精修，mask 白区像素={int((np.asarray(mask_img)[...,0]>127).sum())}\n")
        try:
            stage1_raw, info1 = gen_api.generate(
                [composite.convert("RGB"), mask_img], prompt1, cfg,
                model=model, timeout=timeout,
                image_size=(size_is_native.get("1k") if is_native else None),
                total_timeout=GEN_BUDGET,
                aspect_ratio=aspect_for_size(base.size),
            )
            stage1_raw = fit_output_to_aspect(stage1_raw, base.size)
        except Exception as e:
            sys.stderr.write(f"  阶段一生图失败: {e}\n")
            return {"error": f"选区精修失败：{e}"}

        # 阶段一后处理：低频（形状 + 光影 + 图案布局）来自贴图 —— 贴图现在由
        # structure_expand 按「目标结构族 ∩ 选区半径 − 遮挡结构」裁过，形状与 3D 明暗
        # 都是对的，把它锁回来才能保住拼缝/缝线/褶皱，不会被模型抹平；高频取模型消贴纸感。
        stage1 = _reflow_modelhigh(
            stage1_raw, composite, composite, groups, (W, H), (W, H),
            hf=0.85, sigma_ratio=25.0, feather_px=1.4,
            shape_from_model=False,
        )
        stage1 = _freeze_outside_region(stage1, base, groups)
        # 结构线回归：模型会把鞋面的拼缝/缝线/褶皱抹掉，这里把原图的结构边缘重新压回去
        stage1 = _reimpose_structure(stage1, base, groups, amount=0.55,
                                     fur_amount_scale=float(opts.get("fur_reimpose_scale", 0.12)),
                                     chroma_guard=opts.get("reimpose_chroma_guard", True) is not False)
        stage1 = _restore_occluders(stage1, base, occl)
        if mesh_group_infos:
            try:
                stage1 = _compose_mesh_final(stage1, base, mesh_group_infos)
            except Exception as e:
                sys.stderr.write(f"  阶段一 mesh 合成失败(跳过): {e}\n")
        t1s = round(time.time() - t1, 1)
        sys.stderr.write(f"  [两阶段·1/2] 完成 {t1s}s\n")

        # -------- 阶段二：整体升清到 2K/4K --------
        t2 = time.time()
        if quality == "1k" and is_native:
            # 1k 档：阶段二仍跑，但用 1K 输出（保"整体再生成一次"的语义）
            pass
        img_size2 = size_is_native.get(quality, "2K") if is_native else None
        prompt2 = UPSCALE_PROMPT
        # 升清阶段同样要锁：否则模型会把图案重新平铺、重新打光，
        # 阶段一刚锁好的缩放/旋转/明暗在这里又被打散。
        if regions:
            prompt2 += (
                "\n\n[SELECTION LOCK — do not disturb the replaced area]\n"
                f"The re-upholstered area ({regions}) is final. Its fabric pattern, scale, rotation, "
                "brightness, colour and boundary must survive this upscale unchanged. "
                "Do not re-tile, re-scale, re-rotate, re-colour or re-light it, and do not move its edge."
            )
        sys.stderr.write(f"  [两阶段·2/2] 整体升清 {quality} → {img_size2}\n")
        try:
            stage2_raw, info2 = gen_api.generate(
                [stage1], prompt2, cfg, model=model, timeout=timeout, image_size=img_size2,
                total_timeout=GEN_BUDGET,
                aspect_ratio=aspect_for_size(base.size),
            )
            stage2_raw = fit_output_to_aspect(stage2_raw, base.size)
            stage2_raw_for_cmp = stage2_raw
        except Exception as e:
            sys.stderr.write(f"  阶段二生图失败: {e}\n")
            # 阶段二失败：退回阶段一结果（已是可用的精修成片，原分辨率）
            stage2 = stage1
            info2 = {"stage": "upscale_failed", "error": str(e)}
        else:
            OW, OH = stage2_raw.size
            # 选区锁定：低频(=面料/图案/光影)锁阶段一，高频取升清细节；区域外=阶段一(=原图)
            stage2 = _reflow_modelhigh(
                stage2_raw, stage1, stage1, groups, (W, H), (OW, OH),
                hf=1.0, sigma_ratio=90.0, feather_px=1.4,
            )
            if mesh_group_infos:
                try:
                    stage2 = _compose_mesh_final(stage2, base, mesh_group_infos)
                except Exception as e:
                    sys.stderr.write(f"  阶段二 mesh 合成失败(跳过): {e}\n")
        t2s = round(time.time() - t2, 1)
        sys.stderr.write(f"  [两阶段·2/2] 完成 {t2s}s\n")

        # 细节回归：结构线（拼缝/缝线/褶皱）压回去，再锁区域外
        stage2 = _reimpose_structure(stage2, base, groups, amount=0.45,
                                     fur_amount_scale=float(opts.get("fur_reimpose_scale", 0.12)),
                                     chroma_guard=opts.get("reimpose_chroma_guard", True) is not False)
        # PBR 纹理落地：auto 模式默认对绒毛组注入真实纤维；其它材质需显式开启
        try:
            stage2, _pbr = _pbr_texture_pass(stage2, base, groups, opts)
            if _pbr.get("enabled"):
                sys.stderr.write("  [PBR纹理落地] 两阶段成片已按真实面料纹理重铺\n")
        except Exception as e:                                   # noqa: BLE001
            sys.stderr.write(f"  [PBR纹理落地] 两阶段失败: {type(e).__name__}: {e}\n")
        # 材质物理：毛绒压高光+厚度、皮革强高光、针织浮雕（与权重直传同一条规则）
        try:
            stage2, _mp = _material_physics_pass(stage2, base, groups, opts,
                                                 base_bytes=self._image_bytes(base))
            if _mp.get("enabled"):
                sys.stderr.write("  [材质物理] 两阶段成片已按材质重打光\n")
        except Exception as e:                                   # noqa: BLE001
            sys.stderr.write(f"  [材质物理] 两阶段失败: {type(e).__name__}: {e}\n")
        # 遮挡结构回贴（鞋带/扣件/织带/内衬绝不能被面料盖住）
        stage2 = _restore_occluders(stage2, base, occl)

        # 最终硬约束：区域外必须 100% = 原图
        vl = _verify_region_lock(stage2, base, groups)
        if vl["outside_changed_px"] > 0:
            sys.stderr.write(
                f"  [区域约束] 区域外不一致像素={vl['outside_changed_px']} "
                f"(max_diff={vl['outside_max_diff']:.1f})，已强制回贴原图\n")
        im = vl["img"]
        # 绒毛外溢：默认关闭，边界飞毛交给模型按参考图生成；显式开启才本地硬画
        try:
            im, _sp = _fur_spill(im, base, groups, opts,
                                 base_bytes=self._image_bytes(base))
            if _sp.get("enabled"):
                sys.stderr.write(f"  [绒毛外溢] 边界飞毛 {_sp['spilled_px']}px\n")
        except Exception as e:                                   # noqa: BLE001
            sys.stderr.write(f"  [绒毛外溢] 两阶段失败: {type(e).__name__}: {e}\n")

        return {
            "ok": True,
            "image": self._b64png(im),
            "image_stage1": self._b64png(stage1),   # 选区精修结果（原分辨率），用于对比
            "image_raw": self._b64png(stage2_raw_for_cmp or stage2),
            "composite": self._b64png(composite),
            "prompt": prompt1 + "\n\n===== STAGE 2 =====\n" + prompt2,
            "regions": regions,
            "ms": round((time.time() - t0) * 1000),
            "gen": {
                "provider": cfg.get("provider"), "model": model,
                "stage1_s": t1s, "stage2_s": t2s,
                "stage1": info1, "stage2": info2,
                "size": list(im.size),
            },
            "pipeline": "two_stage",
            "expand": expand_meta or {"enabled": False},
        }

    # ---------------- 导出给 ComfyUI：原图 / 白剪影 / 贴图 ----------------
    def api_export(self, raw: bytes):
        """
        输出新工作流需要的三张图（对应它的三个 Load 节点）：
          fig2_original —— 鞋子原图（378 LoadImage）
          silhouette    —— 白剪影，白=要重绘的区域（363 LoadImage → ImageToMask）
          fig1_composite—— 面料平铺后的"贴图"（42 那个加载节点，替代原来的材质图）
        """
        try:
            req = json.loads(raw.decode("utf-8"))
        except Exception:
            return self._json({"ok": False, "msg": "请求体不是合法 JSON"}, 400)
        base, _ = self._base_image(req)
        if base is None:
            return self._json({"ok": False, "msg": "缺少底图"}, 400)

        groups = self._groups(req, base.size)
        if not groups:
            return self._json({"ok": False, "msg": "masks 为空"}, 400)

        # 与预览/成片共用管线：PBR 命中时导出的图2 就是成片本身
        try:
            c = self._composite(base, groups, req)
        except ValueError as e:
            return self._json({"ok": False, "msg": str(e)}, 400)
        composite = c["image"]

        # 剪影：只覆盖"填了面料的区域"。有像素 mask 时按位图出，
        # 不再把多边形内环当实心填充（镂空会被涂白）。
        sil_polys = []
        for m in req.get("silhouette_masks") or []:
            pts = m.get("points") or m
            if isinstance(pts, list) and len(pts) >= 3:
                sil_polys.append(pts)
        sil_mask = None if sil_polys else _total_region_mask(groups, base.width, base.height)
        sil = render_local.silhouette(base.size, sil_polys, mask=sil_mask)

        patterns = []
        for g in groups:
            fab = self._decode_image(g["fabric"] or "")
            if fab is not None:
                patterns.append({
                    "name": g["name"],
                    "image": self._b64png(render_local.pattern_sheet(fab, size=1024, repeat=2)),
                })

        regions = "、".join(g["name"] for g in groups) or "the marked area"
        prompt = SHOE_PROMPT.replace("{regions}", regions)

        self._json({
            "ok": True,
            "fig1_original": self._b64png(base),          # 图1：原图（几何母版）
            "fig2_composite": self._b64png(composite),    # 图2：面料填入后的合并图（材质母版）
            "silhouette": self._b64png(sil),              # 白剪影：白=要重绘的范围
            "patterns": patterns,
            "prompt": prompt,
            "regions": regions,
            "size": [base.width, base.height],
            "pipeline": c["pipeline"], "pbr": c["pbr"],
            "note": "图1→原图节点，图2→贴图节点，silhouette→红区(ImageToMask)节点；"
                    "prompt 已含区域名。图2 与预览/成片同源："
                    + ("PBR 命中时输出即成品。" if c["pipeline"] == "pbr_local"
                       else "平铺贴图，成片走 AI 精修。"),
        })


class QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # 浏览器关 keep-alive 连接时的 ConnectionReset 不必刷一屏 traceback
        et = sys.exc_info()[0]
        if et and issubclass(et, (ConnectionResetError, ConnectionAbortedError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


class _TeeStderr:
    """把 stderr 同时写到控制台和 logs/server.log（运维日志，非调试残留）。

    后台窗口的输出没法回看 —— 每次面料链路出问题都只能靠 gen_requests.log 的
    汇总行反推，看不到 `[intent_v3] 选区强制保障 R1:..` 这类逐组结论。
    这里落一份滚动文件（4MB 轮转 1 份），控制台行为完全不变。
    """
    def __init__(self, sink, path: str, max_bytes: int = 4 * 1024 * 1024):
        self._sink = sink
        self._path = path
        self._max = max_bytes
        self._fh = None
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self._fh = open(path, "a", encoding="utf-8", errors="replace")
        except Exception:                                   # noqa: BLE001
            self._fh = None

    def _rotate_if_needed(self):
        try:
            if self._fh and self._fh.tell() > self._max:
                self._fh.close()
                bak = self._path + ".1"
                try:
                    if os.path.exists(bak):
                        os.remove(bak)
                    os.replace(self._path, bak)
                except Exception:                           # noqa: BLE001
                    pass
                self._fh = open(self._path, "a", encoding="utf-8", errors="replace")
        except Exception:                                   # noqa: BLE001
            pass

    def write(self, s):
        try:
            self._sink.write(s)
        except Exception:                                   # noqa: BLE001
            pass
        if self._fh:
            try:
                self._fh.write(s)
                self._fh.flush()
                self._rotate_if_needed()
            except Exception:                               # noqa: BLE001
                pass
        return len(s)

    def flush(self):
        try:
            self._sink.flush()
        except Exception:                                   # noqa: BLE001
            pass
        if self._fh:
            try:
                self._fh.flush()
            except Exception:                               # noqa: BLE001
                pass

    def isatty(self):
        return False

    def fileno(self):
        try:
            return self._sink.fileno()
        except Exception:                                   # noqa: BLE001
            return -1


class _AsyncStderr:
    """
    把 stderr 改成「有界队列 + 后台写线程」，避免请求线程卡在控制台输出上。

    Windows 控制台开启「快速编辑模式」时，只要窗口里有文本被选中，任何写入
    都会阻塞，直到用户点一下窗口。原来的 log_message() 在每次 /api/ 请求都写
    stderr，于是前端 /api/seg 一直收不到响应，HUD 永远停在「分割中…」。
    这里让写日志的线程单独去阻塞，请求线程只做 put_nowait（队列满就丢日志），
    因此控制台被选中也不会拖住接口。
    """
    def __init__(self, sink, maxsize=512):
        self._sink = sink
        self._q = queue.Queue(maxsize=maxsize)
        threading.Thread(target=self._run, name="log-writer", daemon=True).start()

    def _run(self):
        while True:
            chunk = self._q.get()
            if chunk is None:
                return
            try:
                self._sink.write(chunk)
                self._sink.flush()
            except Exception:                                  # noqa: BLE001
                pass

    def write(self, s):
        try:
            self._q.put_nowait(s)
        except queue.Full:
            pass
        return len(s)

    def flush(self):
        pass

    def isatty(self):
        return False

    def fileno(self):
        try:
            return self._sink.fileno()
        except Exception:                                      # noqa: BLE001
            return -1


def main():
    global UPSTREAM, GEN_CFG_PATH, GEN_MODEL, GEN_QUALITY
    # SYNC_LOG=1：日志同步直写（排查崩溃时用，异步写线程可能在进程异常退出时丢日志）
    if not os.environ.get("SYNC_LOG"):
        sys.stderr = _AsyncStderr(sys.stderr)
    # 并写一份滚动文件：后台窗口看得到、事后也能查（logs/server.log）
    try:
        sys.stderr = _TeeStderr(
            sys.stderr, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                     "logs", "server.log"))
    except Exception:                                       # noqa: BLE001
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=int(os.environ.get("PORT") or 8770))
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--upstream", default=UPSTREAM)
    ap.add_argument("--gen-config", default=None,
                    help="可选：外部付费网关配置 json（api_key + api_base_url）。"
                         "不传则默认走内网 NARWHAL，无需 Key")
    ap.add_argument("--gen-model", default=GEN_MODEL, help="外部网关的基础模型，默认 nano-banana-pro")
    ap.add_argument("--gen-quality", default=GEN_QUALITY, help="输出档位 1k/2k/4k，默认 2k")
    ap.add_argument("--narwhal-host", default=None,
                    help="内网 NARWHAL 主机，默认 http://192.168.2.210")
    ap.add_argument("--narwhal-ports", default=None,
                    help="内网 NARWHAL 端口，逗号分隔，默认 18080,18083,18086")
    ap.add_argument("--narwhal-skill", default=None,
                    help="narwhal-image-endpoint skill 目录（仅用于定位，不影响出图）")
    a = ap.parse_args()
    UPSTREAM = a.upstream
    GEN_CFG_PATH = a.gen_config
    GEN_MODEL = a.gen_model
    GEN_QUALITY = a.gen_quality
    gen_api.configure_narwhal(a.narwhal_host, a.narwhal_ports, a.narwhal_skill)
    # 面料库自检：新加面料缺 category / pack / 长短毛语义时，直接在这里告警，
    # 避免「短毛被 AI 画成长毛」「纹理锁定锁成默认针织纹」这类问题等到出图才发现。
    try:
        import fabric_audit
        rep, ferr = fabric_audit.audit_all()
        sys.stderr.write((fabric_audit.summary(rep) if not ferr else
                          f"[面料自检] {ferr}") + "\n")
    except Exception as e:                                 # noqa: BLE001
        sys.stderr.write(f"[面料自检] 跳过: {type(e).__name__}: {e}\n")
    srv = QuietServer((a.host, a.port), Handler)
    try:
        gsrc = gen_api.load_config(GEN_CFG_PATH)
        if gsrc.get("provider") == "narwhal":
            gtxt = "内网 NARWHAL " + gsrc["api_base"]
        else:
            gtxt = f"{gsrc.get('provider')} @ {gsrc['api_base']}"
    except Exception as e:                                 # noqa: BLE001
        gtxt = f"未就绪（{e}）"
    print(f"[面料填充] http://{a.host}:{a.port}   seg={UPSTREAM}")
    print(f"[面料填充] 生图：{gtxt}")
    px = urllib.request.getproxies()
    if px:
        sys.stderr.write(
            f"[注意] 检测到系统代理 {px}，已对内网地址强制直连（否则会收到 403 Forbidden）\n"
        )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n[面料填充] 已停止")


if __name__ == "__main__":
    main()
