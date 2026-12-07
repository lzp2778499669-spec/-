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
from PIL import Image, ImageEnhance

import gen_api
import render_local
import fabric_material
import structure_expand   # 结构补全：贴边小补，解决分割欠选斜面问题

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


# 2026-12-07 意图写法（Lovart / GPT Image 2.6 基准）：默认关，用 req["intent_prompt"]=true 启用。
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

REPLACE ZONE: only the leather panels listed in the build order below. Their boundaries are
anchored to the STITCH LINE and the sewn construction edge, not to colour similarity — a pale
leather panel and a cream mesh panel can have close values, so never group them by colour.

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

FINAL CHECK (silently): only the named leather panels changed? every locked part — sole, laces,
eyelets, logo, mesh, stitching, background — still as Figure 1? grain natural and irregular,
not tiled or lattice-shaped? boundaries read as real seams with thickness?"""

# 图案替换专用：与「换布料」不同 —— 保留原鞋面的材质/织纹/光影，只把选区内的
# 印花/图案换掉。图案是平铺的平面印刷（不是一块新面料），不能把鞋面重做成另一种材质。
PATTERN_DIRECT_PROMPT = """[TASK: REPLACE THE PRINTED PATTERN IN THE MARKED WHITE AREAS — ONE PASS, IMAGE EDIT]
Figure 1 = ORIGINAL SHOE PHOTO. Use it as the guide for geometry, sole tread, stitching,
logos, laces, camera, background, lighting, AND for the ORIGINAL MATERIAL of each panel.
Figure 1 does not yet contain the target pattern — please print it onto the existing surface.
Every region has THREE figures: a TARGET (where the pattern should go), a PATTERN swatch,
and a MASK. The group_figures block labels each figure explicitly; trust those labels.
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

[HOW TO EXECUTE]
1. For each region, fill ONLY its WHITE mask pixels with that region's pattern swatch.
   Tile it at the scale and rotation given in the placement order. The TARGET figure
   already shows the intended density, angle and placement — take its motif size and
   spacing as the reference. Keep BLACK pixels identical to Figure 1.
2. Keep the panel's original material visible THROUGH the print: pores, grain, weave,
   stitching and embossing stay readable; the print darkens in creases and recesses and
   lightens where the studio light hits, exactly like Figure 1's surface.
3. Preserve every highlight and shadow from Figure 1. The pattern takes the panel's light;
   do not relight, do not add a broad white sheen, do not paint a coloured halo.
4. Render the boundary naturally: carry the pattern right up to the mask edge with the
   panel's own seam / contact shadow. Avoid bare rims, sticker outlines, halos or gaps.
5. Multi-region isolation: each region uses ONLY its own pattern swatch; never copy one
   region's pattern into another, never average or swap them.
6. Same shoe, same camera, same pose. No second shoe, no collage, no new parts.

{hard_lock}

FINAL CHECK (silently): did every one of the {n_regions} regions receive its own pattern
inside the white mask, at the requested scale/rotation, while the original material,
stitching, seams and lighting stayed as Figure 1 — and every pixel outside the mask is
unchanged?"""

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
    from PIL import ImageFilter
    # 只对 mask 向内羽化：膨胀一圈得到"边界内侧带"，带外（含整个区域外）= 原图
    inner = np.asarray(Image.fromarray((mask * 255).astype(np.uint8))
                       .filter(ImageFilter.MinFilter(max(3, 2 * feather + 1)))) > 127
    a = np.asarray(img.convert("RGB")).astype(np.float32)
    b = np.asarray(base.convert("RGB")).astype(np.float32)
    a[~inner] = b[~inner]                      # 区域外 + 边界带外侧：硬回贴
    # 边界带内侧 feather 像素做线性混合（越靠里越保留 AI）
    band = mask & ~inner
    if band.any() and feather > 0:
        dil = np.asarray(Image.fromarray((mask * 255).astype(np.uint8))
                         .filter(ImageFilter.MaxFilter(max(3, 2 * feather + 1)))) > 127
        edge = band & (dil & ~inner)
        w = np.where(edge, 0.5, 1.0)[..., None]
        a = a * w + b * (1 - w)                # 混合 50% 原图，软化接缝
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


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
    """图案替换：用确定性渲染生成「目标锚点」，替代前端 canvas 平铺图。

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

    返回 None 表示引擎不可用或渲染无变化，调用方退回前端预览。
    """
    if not _PATTERN_ENGINE or pattern_render is None or pattern_bridge is None:
        return None
    t0 = time.perf_counter()
    try:
        raw_groups = req.get("groups") or []
        gs = pattern_bridge.merge_raw_group_fields(groups, raw_groups)
        eg = pattern_bridge.engine_groups_from_request(gs, base.size)
        if not eg:
            sys.stderr.write("  [图案锚点] 没有可渲染的选区（mask/polys 均空），退回前端预览\n")
            return None
        # 锚点必须全分辨率：送模型的是「照抄基准」，降采样后再放大等于先糊一遍。
        im = pattern_render.render_pattern_regions(
            base_img=base, groups=eg, max_side=None, use_cache=True)
        # 无变化保护：选区为空或图案与底色同色时，别把「等于原图」的图当锚点，
        # 否则施工单写 TARGET 实际给的是 F1，模型无从判断要动哪里。
        a = np.asarray(im.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32)
        b = np.asarray(base.convert("RGB").resize((256, 256), Image.BILINEAR), dtype=np.float32)
        if float(np.abs(a - b).mean()) < 0.8:
            sys.stderr.write("  [图案锚点] 渲染结果与原图几乎一致，退回前端预览\n")
            return None
        sys.stderr.write(
            f"  [图案锚点] 服务端确定性渲染 {len(eg)} 组，{im.width}×{im.height}，"
            f"{int(round((time.perf_counter() - t0) * 1000))}ms\n")
        return im
    except Exception as e:                                     # noqa: BLE001
        sys.stderr.write(f"  [图案锚点] 渲染失败，退回前端预览：{type(e).__name__}: {e}\n")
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


def _pbr_texture_pass(out: Image.Image, base: Image.Image, groups: list,
                      req: dict) -> tuple[Image.Image, dict]:
    """把面料 PBR 的真实纹理铺进 AI 成片的选区里。

    为什么需要：AI 经常只学到「橙红色」而没学到「一粒粒荔枝裂纹」，画成细斜纹；
    提示词再怎么写也压不住模型自己的纹理先验。面料包里本来就有 albedo / height，
    这里按用户设定的 scale / 偏移 / 旋转对齐后，把 PBR 的高频颜色 + height 法线光影
    替换进选区，只改高频细节，保留 AI 的大尺度光影、鞋子结构和选区外像素。

    默认策略（2026-12-02 三轮实测后定）：
    - 绒毛/短毛/长毛（fur）：**默认开启**。内网生图端点画不出细密绒毛纤维，
      只画成平滑麂皮；这块面料的真实纤维是质感唯一可靠来源，必须把 albedo 高频
      + height 法线铺进选区，才对得上用户上传的面料图。只注入高频细节，不铺大色块，
      保留 AI 的大尺度光影与鞋子结构；显式 pbr_texture=False 可关。
    - 其它材质（皮革/网眼/织纹）：仍默认关闭，显式 pbr_texture=true 才硬铺。
      这些类别模型通常能画对，无需本地覆盖。
    """
    meta = {"enabled": False, "groups": []}
    pbr_req = req.get("pbr_texture", "auto")
    # False = 全关；True = 全部组都开；auto/None = 只对绒毛组开（W2 前行为）。
    if pbr_req is False:
        return out, meta
    auto_fur = (pbr_req is None or pbr_req == "auto")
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
            gm, area, _bb = _group_mask(base, g)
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

            ap, hp = _find("albedo.png"), _find("height.png")
            if not ap and not hp:
                continue
            # W2：auto 放行的凹凸类组，必须真的有 height 贴图才铺（否则没意义）
            if _needs_relief and not hp:
                continue
            sc = float(_numv(g, "scale", 1.0))
            ox = float(_numv(g, "ox", 0.0))
            oy = float(_numv(g, "oy", 0.0))
            rot = float(_numv(g, "rot", 0.0))
            mode = g.get("mode") or "repeat"
            mirror = bool(g.get("mirror", True))

            A = Hh = None
            if ap:
                try:
                    a_src = Image.open(ap).convert("RGB")
                    a_layer, _ = _rl._pattern_layer(
                        a_src, sc, ox, oy, rot, 0, 0, W, H, mode=mode, mirror=mirror)
                    A = np.asarray(a_layer.convert("RGB"), dtype=np.float32)
                except Exception:                            # noqa: BLE001
                    A = None
            if hp:
                try:
                    h_src = Image.open(hp).convert("L")
                    h_layer, _ = _rl._pattern_layer(
                        h_src, sc, ox, oy, rot, 0, 0, W, H, mode=mode, mirror=mirror)
                    Hh = np.asarray(h_layer.convert("L"), dtype=np.float32)
                except Exception:                            # noqa: BLE001
                    Hh = None
            if A is None and Hh is None:
                continue

            mtype = _mat_type_of(g)
            txt = f"{g.get('mat_name') or ''} {g.get('mat_category') or ''} {pk}".lower()
            info = {"name": g.get("name") or "", "type": mtype, "pack": pk}
            if any(k in txt for k in ("荔枝", "lychee", "pebble", "裂纹")):
                sig, w_hf, amp, ao_gain = 9.0, 0.88, 16.0, 0.25
            elif any(k in txt for k in ("mesh", "网眼", "网布", "knit", "飞织")):
                sig, w_hf, amp, ao_gain = 5.0, 0.85, 14.0, 0.60
            elif any(k in txt for k in ("fur", "毛", "pile", "sherpa", "绒", "fleece")):
                # 短绒纤维极细：sig 必须小（保留纤维而不是抹成大斑），高频权重拉高。
                sig = float(req.get("fur_fiber_sigma", 1.6))
                w_hf = float(req.get("fur_fiber_hf", 0.92))
                amp = float(req.get("fur_fiber_amp", 10.0))
                ao_gain = float(req.get("fur_fiber_ao", 0.10))
            else:
                sig, w_hf, amp, ao_gain = 7.0, 0.78, 12.0, 0.25

            new = o.copy()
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
                else:
                    lo_ai = recompose._blur(o, sig)
                    new = lo_ai + (A - lo_pbr) * w_hf
                    info["albedo_mode"] = "replace"
                info["albedo_hf"] = round(w_hf, 2)
            if Hh is not None:
                hfine = Hh - recompose._blur(Hh, max(1.5, sig * 0.25))
                gx = np.zeros_like(hfine)
                gy = np.zeros_like(hfine)
                gx[:, 1:] = hfine[:, 1:] - hfine[:, :-1]
                gy[1:, :] = hfine[1:, :] - hfine[:-1, :]
                sd = float(np.abs(gx).std()) + 1e-3
                nx, ny = -gx / sd, -gy / sd
                lx, ly, lz = -0.42, -0.55, 0.72
                den = np.sqrt(nx * nx + ny * ny + 1.0)
                shade = (nx * lx + ny * ly + lz) / den
                shade -= float(shade.mean())
                new += shade[..., None] * amp
                valley = np.clip(recompose._blur(Hh, max(2.0, sig * 0.5)) - Hh, 0, None)
                vstd = float(valley[gm].std()) + 1e-3
                new -= np.clip(valley / vstd, 0, 2)[..., None] * (ao_gain * 8.0)
                info.update({"height_amp": amp, "ao": ao_gain})

            alpha = recompose._feather_mask(gm.astype(np.float32), border_px=2.0)
            alpha = np.clip(alpha, 0.0, 1.0)[..., None]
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
            o = o * (1.0 - alpha) + new * alpha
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
                    req: dict, base_bytes: bytes | None = None
                    ) -> tuple[Image.Image, dict]:
    """AI 漏画补齐：选区内「还是原图」的地方，用同参数面料按原图光影补上。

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
            min_ratio = float(req.get("coverage_fill_min", 0.005))
        except (TypeError, ValueError):
            min_ratio = 0.005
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


def _pattern_build_order(base: Image.Image, groups: list[dict],
                         fig_map: list[int],
                         mask_map: list[int] | None = None,
                         anchor_map: list[int] | None = None) -> str:
    """图案替换施工单：逐组写死图案 Figure 编号 + 平铺数值。

    与面料施工单的区别：这里不描述「目标材质」，只要求把图案平铺到原材质表面。
    数值直接来自编辑器滑块（scale / rot / bright / mode），模型按此执行。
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
        mode = g.get("mode") or "repeat"
        head = f'  Region "{name}"'
        if anchor_map and i < len(anchor_map) and anchor_map[i]:
            head += f" [TARGET Figure {anchor_map[i]}]"
        head += f" <- pattern Figure {fig}"
        if mask_map and i < len(mask_map) and mask_map[i]:
            head += f", mask Figure {mask_map[i]}"
        if area:
            head += (f" (white mask x {100*x0/W:.0f}-{100*x1/W:.0f}%, "
                     f"y {100*y0/H:.0f}-{100*y1/H:.0f}%, {100*area/total:.1f}% of frame)")
        lines.append(head + ":")
        lines.append(
            f"    PATTERN = Figure {fig}. Tile this exact artwork inside the white mask; "
            f"layout = {mode}. Use its colours and motifs exactly, never a similar pattern.")
        lines.append(
            f"    SCALE = x{sc:.3f} relative to Figure {fig}'s own pixels. The TARGET figure "
            f"already shows roughly this motif size and density — match it rather than a "
            f"'typical' print scale.")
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
                              intent_mode: bool = False) -> str:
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

        # 任务卡：删除 scale/ox/oy/rot/opacity/bright 的数值文本，只保留 motif count
        # （across/down）—— 数值已烤进 TARGET 锚点，文字再写一遍是冗余且易被端点截断。
        #
        # 2026-12-04：随机粒面不能给「母题周期」，但**必须给颗粒尺寸**。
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
                    if murl and mask_arr is None:
                        mask_arr = Handler._mask_url_to_array(murl, size)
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
                            "texture_mode": g.get("texture_mode"),
                            "name": g.get("name") or "material",
                            "mat_name": g.get("mat_name") or "",
                            "mat_category": g.get("mat_category") or "",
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
        groups = self._groups(req, base.size)
        if not groups:
            log_gen_request("NO_FABRIC", t0, {"size": list(base.size)})
            return self._json({"ok": False, "msg": "还没有填充面料或图案"}, 400)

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
            return new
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
        last_ok = None
        fails = 0
        for i, rg in enumerate(raw_groups):
            name = rg.get("name") or f"group{i + 1}"
            sub = {k: v for k, v in req.items()
                   if k not in ("base", "image_id", "groups", "masks", "fabric")}
            sub["groups"] = [rg]
            sub["base"] = self._img_dataurl(cur)
            sub["_serial_sub"] = True
            sub["serial_groups"] = False
            sys.stderr.write(f"  [分组串行] 第 {i + 1}/{len(raw_groups)} 组：{name}\n")
            t1 = time.time()
            try:
                rq = urllib.request.Request(
                    url, data=json.dumps(sub, ensure_ascii=False).encode("utf-8"),
                    headers={"Content-Type": "application/json"})
                with urllib.request.urlopen(rq, timeout=GEN_BUDGET + 240) as r:
                    d = json.loads(r.read().decode("utf-8"))
            except Exception as e:                             # noqa: BLE001
                fails += 1
                sys.stderr.write(
                    f"  [分组串行] 第 {i + 1} 组异常：{type(e).__name__}: {e}\n")
                steps.append({"group": i, "name": name, "ok": False,
                              "error": f"{type(e).__name__}: {e}"})
                continue
            if not d.get("ok"):
                fails += 1
                sys.stderr.write(
                    f"  [分组串行] 第 {i + 1} 组失败：{d.get('msg')}\n")
                steps.append({"group": i, "name": name, "ok": False,
                              "error": str(d.get("msg"))})
                continue
            im = self._decode_image(d.get("image") or "")
            if im is None:
                fails += 1
                steps.append({"group": i, "name": name, "ok": False,
                              "error": "返回图解码失败"})
                continue
            # 只采纳本组选区，其余回贴 —— 下一组的底图因此等于「原图 + 已完成的组」。
            # 基准必须是当前累积底图 cur，不能用原始 base：用 base 会把前面各组
            # 已完成的成果一起抹掉（首次实现踩过，第 1 组铺料从 81.6% 掉到 12.6%）。
            gm = (groups[i].get("mask") if i < len(groups) else None)
            cur = self._keep_outside(im, cur, gm)
            last_ok = d
            step = {"group": i, "name": name, "ok": True,
                    "wall_s": round(time.time() - t1, 1),
                    "uncovered_rate": (d.get("gen") or {}).get("uncovered_rate"),
                    "uncovered_tries": (d.get("gen") or {}).get("uncovered_tries")}
            steps.append(step)
            sys.stderr.write(
                f"  [分组串行] 第 {i + 1} 组完成 {step['wall_s']}s"
                f"（漏画 {step['uncovered_rate']}）\n")

        ok_n = sum(1 for s in steps if s.get("ok"))
        log_gen_request("SERIAL_DONE", t0, {
            "groups": len(raw_groups), "ok": ok_n, "fails": fails,
            "wall_s": round(time.time() - t0, 1)})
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
        out["serial_mode"] = True
        out["groups_total"] = len(raw_groups)
        out["groups_ok"] = ok_n
        if fails:
            out["serial_warning"] = f"{fails} 组失败，成品只含成功的 {ok_n} 组"
        return self._json(out)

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
                            cut = mask_ops.carve_protected(gm, protect, grow=2)
                            raw_masks[gi] = np.asarray(cut) > 127
                            carved += 1
                        w1_ring_meta["carved_groups"] = carved
            except Exception as e:                            # noqa: BLE001
                sys.stderr.write(
                    f"  [W2切缝/保护] 失败，沿用原选区: {type(e).__name__}: {e}\n")

        # 背景护栏：用户选区可能越过鞋轮廓吃到背景，缓冲圈又会把这块送进 AI，
        # 模型就在鞋舌上方等空白处贴出悬浮布片。先把选区裁进整鞋剪影。
        fg = _shoe_foreground_mask(base, self._image_bytes(base))
        if fg is not None:
            before = [int(m.sum()) if m is not None else 0 for m in raw_masks]
            clipped = [
                m if (m is not None and gi < len(groups)
                      and groups[gi].get("_unrecognized_region")) else (m & fg if m is not None else None)
                for gi, m in enumerate(raw_masks)
            ]
            after = [int(m.sum()) if m is not None else 0 for m in clipped]
            # 护栏自检：本来有有效选区（≥8px）却被裁空/裁掉大半，说明剪影判错
            # （白鞋白底、透明 PNG、鞋贴边等）。此时宁可放弃剪影，也不能让用户
            # 明明画了选区却收到「没有有效选区」的 400。
            lost = sum(1 for a, b in zip(before, after) if a >= 8 and b < 8)
            kept, total = sum(after), sum(before)
            if lost and kept < max(8, int(total * 0.15)):
                sys.stderr.write(
                    f"  [背景护栏] 剪影把 {lost}/{len(before)} 个有效选区裁空"
                    f"（保留 {kept}/{total}px），判定剪影异常，放弃裁剪\n")
                fg = None
            else:
                raw_masks = clipped
        expanded_masks, expanded_total, used_radius = _expand_group_masks(
            raw_masks, radius)
        if fg is not None:
            expanded_masks = [m & fg if m is not None else None
                              for m in expanded_masks]
            if expanded_total is not None:
                expanded_total = expanded_total & fg

        # ---- 图案替换：用确定性渲染覆盖锚点 ----
        # 放在选区对位/扩边之后：mask 已定稿，bbox 不再变，图案落点才不会漂。
        # 只换 pv 这一张图，其余链路（逐组锚点、扩圈渐隐、施工单、Figure 编号、
        # 冻结贴回、织纹保真）一个字节都不动 —— 这是接手成本最低的切口。
        if pattern_mode:
            _pv_srv = _pattern_anchor_image(base, groups, req)
            if _pv_srv is not None:
                pv, _pv_src = _pv_srv, "服务端渲染"

        fig_lines = []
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
            fab = self._decode_image(g.get("fabric") or "")
            if fab is None:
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
                # 结果挂到组对象上：valid_groups 可能少掉几组，用下标会错位
                g["_color_cls"] = (c_cls, c_sub, c_src, c_preset)
                g["_color_gm"] = gm
            else:
                # 面料页锚点也带扩圈渐隐（与颜色页一致）：边界过渡由锚点直接
                # 示范给模型，scale 也靠这张已铺好纹理的预览图被照抄。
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
                    except Exception as e:                    # noqa: BLE001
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
                    except Exception as e:                    # noqa: BLE001
                        sys.stderr.write(f"  [W2曲率引导] 失败，跳过: {type(e).__name__}: {e}\n")
                images.append(_anchor)
            afig = len(images)
            images.append(fab.copy())
            sfig = len(images)
            # MASK 用扩后一圈的版本：让 AI 连边界外一圈一起重绘，消除硬切。
            # W1 two_tier_mask：色系送图用 {0,96,255} 双层掩膜（内核 255 / 过渡环 96），
            # 让模型把环当作渐隐区而非「必须换」的白色；关闭开关时原样 0/255。
            if color_mode and _w1(req, "color_tight_ring"):
                images.append(mask_ops.two_tier_mask(egm, ring_px=int(radius)))
            elif not color_mode and not pattern_mode and _w1(req, "fabric_tight_ring"):
                images.append(mask_ops.two_tier_mask(egm, ring_px=int(radius)))
            else:
                images.append(_single_group_mask(W, H, egm))
            mfig = len(images)
            # 色系：再送一张「这块选区原本是什么材质」的原像素裁片。
            # 它是 AI 判材质的唯一依据 —— 不使用部件名，也不使用本地启发式的标签。
            mrfig = 0
            if color_mode:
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
            _send_ar = req.get("send_ao_relief", True) is not False
            ao_im = (None if (color_mode or not _send_ar)
                     else _pack_ao_image(g.get("pbr_pack") or ""))
            if ao_im is not None:
                images.append(ao_im)
                aofig = len(images)
            # 高度 + 法线：织纹叠层 / 荔枝纹裂纹 / 编织的真实凹凸依据。
            # 同样严格只属于面料填充，色系组不送。
            rlfig = 0
            if not color_mode and _send_ar:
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
                tgt = (
                    f"Figure {afig} = TARGET for \"{nm}\": ONLY the WHITE part of Figure {mfig} "
                    "is the target — that area already shows the pattern at the intended scale, "
                    "angle and placement. Everything else in this figure is unchanged original "
                    "and must be ignored."
                ) if pv is not None else (
                    f"Figure {afig} = ORIGINAL SHOE with \"{nm}\"'s selected area marked; "
                    "use Figure 1 for geometry and original material."
                )
                fig_lines.append(
                    f"REGION {i + 1} of {len(groups)} — \"{nm}\":\n"
                    f"  {tgt}\n"
                    f"  Figure {sfig} = the ONLY pattern allowed inside this region's white area. "
                    "Print it flat onto the ORIGINAL surface; keep Figure 1's grain, weave, pores, "
                    "seams, stitching, embossing, highlights and shadows exactly as photographed.\n"
                    f"  Figure {mfig} = this region's MASK. WHITE = carry the pattern there; "
                    "BLACK = freeze pixel-for-pixel. Do NOT use another region's pattern here."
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
        elif pattern_mode:
            hard_lock = _pattern_build_order(
                base, groups, fig_map, mask_map=mask_map, anchor_map=anchor_map)
            prompt = PATTERN_DIRECT_PROMPT.replace(
                "{group_figures}", "\n".join(fig_lines)
            ).replace("{hard_lock}", hard_lock
            ).replace("{n_regions}", str(len(groups)))
            # 图案是印花，不按「目标面料」做材质物理重绘
            material_block = ""
        else:
            # 2026-12-07 意图写法开关（默认关，保持旧行为）：
            # req["intent_prompt"]=true 时改用 Lovart 基准的提示词结构 —— 部件名锚缝线、
            # 两图职责分离、颗粒曲率函数、主动空间关系、锁定区篇幅配平、施工单不带颗粒数字。
            # Via Marte 基准鞋 A/B 实测意图写法完胜（见 reports/lovart_intent_ab/），
            # 但尚未在全部样本/多组场景回归，故先不转默认。
            _intent = req.get("intent_prompt") is True or (
                str(req.get("prompt_style") or "").lower() == "intent")
            hard_lock = _weight_direct_lock_block(
                base, groups, fig_map, mask_map=mask_map, anchor_map=anchor_map,
                ao_map=ao_map, relief_map=relief_map, intent_mode=_intent)
            _fabric_tpl = (WEIGHT_DIRECT_PROMPT_INTENT if _intent else
                           WEIGHT_DIRECT_PROMPT_COMPACT
                           if str(req.get("prompt_style") or "").lower() == "compact"
                           else WEIGHT_DIRECT_PROMPT)
            prompt = _fabric_tpl.replace(
                "{group_figures}", "\n".join(fig_lines)
            ).replace("{hard_lock}", hard_lock
            ).replace("{n_regions}", str(len(groups)))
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
            f"{'，含' + _pv_src + '目标锚点' if pv is not None else '，无目标锚点'}"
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
                out, info = gen_api.generate(
                    images, prompt, cfg, model=model, timeout=timeout,
                    image_size=(size_is_native.get(quality) if is_native else None),
                    total_timeout=GEN_BUDGET,
                    aspect_ratio=aspect_for_size(base.size),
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
        if req.get("texture_lock", True):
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
                strict = req.get("strict_region", False)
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
        _intent_skip_post = bool(_intent) and req.get("intent_postprocess") is not True
        if not color_mode and not _intent_skip_post:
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
        if not color_mode and not _intent_skip_post:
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
                out, acuity_meta = _match_region_acutance(out, base, groups)
                if acuity_meta.get("enabled"):
                    sys.stderr.write(
                        f"  [锐度对齐] {acuity_meta['groups']} 组选区内锐度已对齐"
                        f"周围照片（+{int(acuity_meta['amount'] * 100)}%）\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [锐度对齐] 失败，保留原样: {type(e).__name__}: {e}\n")
        lock_meta["acutance"] = acuity_meta

        # 成片保险丝：逐组对比「后处理成片」与「AI 原图」的细节量，
        # 任何一组被后处理弄糊了就整组退回 AI（见 _quality_guard 说明）。
        guard_meta = {"enabled": False}
        if not color_mode:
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
        if not color_mode and not _intent_skip_post:
            try:
                out, cov_meta = _fill_uncovered(out, base, groups, req,
                                                base_bytes=self._image_bytes(base))
                if cov_meta.get("enabled"):
                    sys.stderr.write(
                        "  [漏画补齐] "
                        + "、".join(f"{x['name']} 补 {x['filled_px']}px"
                                   f"（占该组 {x['ratio'] * 100:.0f}%）"
                                   for x in cov_meta["groups"])
                        + "，选区内残留的原图已被面料覆盖\n")
            except Exception as e:              # noqa: BLE001
                sys.stderr.write(f"  [漏画补齐] 失败: {type(e).__name__}: {e}\n")
        lock_meta["coverage"] = cov_meta

        # PBR 纹理落地：AI 常只学到颜色没学到纹理拓扑（荔枝纹画成斜纹）。
        # 用面料包的 albedo 高频 + height 法线光影把真实纹理铺进选区，
        # 必须排在材质物理之前（后者从成片提颗粒法线，纹理对了法线才对）。
        pbr_meta = {"enabled": False}
        if not color_mode and not _intent_skip_post:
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
        mat_meta = {"enabled": False}
        if not color_mode:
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
            # 锚点来源：服务端渲染 = 确定性物理渲染，前端预览 = 引擎不可用时的兜底。
            # 前端据此提示"位置由服务端锁定"，出问题也能一眼看出走的是哪条路。
            "anchor_source": _pv_src if pv is not None else "none",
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
