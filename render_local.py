#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
本地材质替换渲染：把面料铺进指定区域，并保留原图的褶皱 / 光影 / 明暗层次。

为什么需要这一步：
    前端 canvas 里看到的只是"平铺"，图案是平的，不跟鞋子的起伏走。
    真正像"换了材质"的关键是——保留原图在区域内的明暗结构（褶皱、高光、阴影、边缘暗角），
    只替换颜色与纹理。

算法（三步，无任何外部依赖）：
    1) 平铺：按前端同一套 (scale, ox, oy) 把面料铺满区域 bbox —— 保证与所见一致
    2) 取明暗：对原图求亮度 L，用大幅高斯模糊得到局部基准 Lb，
       比值 r = L / Lb 就是"这块布被照成什么样"的低/中频结构（褶皱、高光、暗角都在里面）
    3) 合成：out = 面料 × r^strength，再按羽化后的 mask 与原图合回去

为什么不直接 multiply 原图颜色：
    原图自身带材质颜色（比如橄榄绿皮革），multiply 会把面料染绿。
    用"亮度比值"而不是"亮度本身"，就把颜色信息剥掉了，只留光照结构。
"""
from __future__ import annotations

import hashlib
import math
from typing import Iterable, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFilter



def _bg_mask(base: Image.Image, tol: int = 30) -> np.ndarray:
    """
    粗估背景：从四条边取中位色，颜色接近的算背景。
    只用来判断"这条边界是不是鞋子的外轮廓"，估错也不致命（会退化成不处理）。
    """
    a = np.asarray(base.convert("RGB")).astype(np.int16)
    h, w, _ = a.shape
    k = max(2, min(6, min(h, w) // 50))
    border = np.concatenate([
        a[0:k].reshape(-1, 3), a[-k:].reshape(-1, 3),
        a[:, 0:k].reshape(-1, 3), a[:, -k:].reshape(-1, 3),
    ])
    med = np.median(border, axis=0)
    dist = np.abs(a - med).sum(2)
    return dist < tol * 3


def _chaikin(pts: list[tuple[float, float]], iters: int = 2) -> list[tuple[float, float]]:
    """Chaikin 细分：把多边形顶点插值平滑，消掉分割轮廓的锯齿与台阶。"""
    if len(pts) < 3:
        return pts
    for _ in range(max(0, iters)):
        out = []
        n = len(pts)
        for i in range(n):
            x0, y0 = pts[i]
            x1, y1 = pts[(i + 1) % n]
            out.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            out.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        pts = out
    return pts


def _rasterize(polygons: Sequence[Sequence[Sequence[float]]], w: int, h: int,
               smooth: int = 2) -> np.ndarray:
    """
    多块多边形合成一个 0/1 遮罩。逐块绘制，重叠即并集。

    smooth: Chaikin 平滑迭代次数。分割给的是"像素级追踪"的轮廓，放大后是台阶状的，
            直接拿去合成会在图2 上留下锯齿边 —— 模型会把锯齿照抄成"剪贴"感。
    """
    m = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(m)
    for poly in polygons:
        pts = [(float(p[0]), float(p[1])) for p in poly if len(p) >= 2]
        if len(pts) >= 3:
            d.polygon(_chaikin(pts, smooth), fill=255)
    return np.asarray(m) > 127


def _bbox_of(mask: np.ndarray) -> tuple[int, int, int, int]:
    ys, xs = np.where(mask)
    if len(xs) == 0:
        return (0, 0, 0, 0)
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def _edge_feather(tile: Image.Image, frac: float = 0.10) -> Image.Image:
    """
    给贴片做四周渐隐的 alpha（RGBA）。平铺时相邻贴片边缘互相叠合淡入淡出，
    接缝就不会是一条硬线 —— 面料图大多不是无缝纹理，硬拼必然留缝，模型会把它当真缝画出来。
    """
    w, h = tile.size
    a = Image.new("L", (w, h), 255)
    m = max(2, int(round(min(w, h) * max(0.02, min(0.3, frac)))))
    px = a.load()
    for y in range(h):
        fy = min(1.0, (min(y, h - 1 - y) + 0.5) / m)
        for x in range(w):
            fx = min(1.0, (min(x, w - 1 - x) + 0.5) / m)
            px[x, y] = int(255 * min(fx, fy))
    out = tile.convert("RGBA")
    out.putalpha(a)
    return out


def _tile_once(fab: Image.Image, fw: int, fh: int, ox: float, oy: float,
               x0: int, y0: int, x1: int, y1: int, feather: float = 0.0,
               mirror: bool = False) -> Image.Image:
    """
    把已缩放的贴片按 (ox,oy) 为格点原点平铺满 bbox。

    mirror=True 时用镜像拼接（相邻贴片翻转，公共边天然一致，不会有平铺接缝）。
    **默认关闭**：图案/logo 类面料一旦镜像，母题会变成反字（GG 会揉成 GGG），
    所以只有确定无方向性的纯色料才建议开。
    feather>0 时改为"重叠 + 边缘渐隐"的拼法：步进小于贴片尺寸，四周羽化互相叠合，
    这样图案仍然连续，但不会留下一条硬接缝（源图不是无缝纹理时尤其明显）。
    """
    w, h = x1 - x0, y1 - y0
    canvas = Image.new("RGB", (max(1, w), max(1, h)), (0, 0, 0))

    if feather > 0:
        fr = max(0.04, min(0.28, float(feather)))
        step_x = max(4, int(round(fw * (1 - fr))))
        step_y = max(4, int(round(fh * (1 - fr))))
        ft = _edge_feather(fab, fr * 0.9)
        # 先垫一层不透明底图，避免叠合处透出黑底
        sx = ox + math.floor((x0 - ox) / step_x) * step_x
        sy = oy + math.floor((y0 - oy) / step_y) * step_y
        canvas.paste(fab, (int(round(sx - x0)), int(round(sy - y0))))
        y = sy - step_y
        while y < y1:
            x = sx - step_x
            while x < x1:
                canvas.paste(ft, (int(round(x - x0)), int(round(y - y0))), ft)
                x += step_x
            y += step_y
        return canvas

    sx = ox + math.floor((x0 - ox) / fw) * fw
    sy = oy + math.floor((y0 - oy) / fh) * fh

    if mirror:
        # 镜像拼接：横向奇数列、纵向奇数行做翻转，相邻贴片的公共边完全一致 →
        # 无论源图是否无缝，都不会出现接缝（直接重复必然留下一条大网格）
        fx = fab.transpose(Image.FLIP_LEFT_RIGHT)
        fy = fab.transpose(Image.FLIP_TOP_BOTTOM)
        fxy = fx.transpose(Image.FLIP_TOP_BOTTOM)
        iy = 0
        y = sy
        while y < y1:
            ix = 0
            x = sx
            while x < x1:
                t = fab if (ix % 2 == 0 and iy % 2 == 0) else \
                    fx if iy % 2 == 0 else \
                    fy if ix % 2 == 0 else fxy
                canvas.paste(t, (int(round(x - x0)), int(round(y - y0))))
                x += fw
                ix += 1
            y += fh
            iy += 1
        return canvas

    y = sy
    while y < y1:
        x = sx
        while x < x1:
            canvas.paste(fab, (int(round(x - x0)), int(round(y - y0))))
            x += fw
        y += fh
    return canvas



def _bilerp(arr: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """双线性采样（不依赖 scipy）：arr 为 HxWxC，xs/ys 为浮点像素坐标。"""
    h, w = arr.shape[:2]
    xs = np.clip(xs, 0, w - 1.001)
    ys = np.clip(ys, 0, h - 1.001)
    x0 = np.floor(xs).astype(np.int32)
    y0 = np.floor(ys).astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    fx = (xs - x0)[..., None]
    fy = (ys - y0)[..., None]
    top = arr[y0, x0] * (1 - fx) + arr[y0, x1] * fx
    bot = arr[y1, x0] * (1 - fx) + arr[y1, x1] * fx
    return top * (1 - fy) + bot * fy


def _cyl_warp(layer: np.ndarray, kx: float, ky: float, edge_gain: float = 0.55,
              center: tuple[float, float] | None = None,
              half: tuple[float, float] | None = None) -> np.ndarray:
    """
    圆柱投影扭曲：把"屏幕坐标"映射到"弧长坐标"再采样。

    侧面看一个圆柱，屏幕上靠近轮廓线的地方表面是**掠射**的，图案会被强烈压缩；
    正中间几乎不变形。用 u → asin(u)/(π/2) 做这个映射：
    u 是 bbox 归一化坐标（-1..1），变换后中段近似不变、边缘被挤密。

    kx / ky: 横向 / 纵向扭曲强度（0 = 不变形）。真实鞋面横向包裹更明显，纵向较小。
    """
    if kx <= 0 and ky <= 0:
        return layer
    h, w = layer.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    if center is not None:
        cx, cy = float(center[0]), float(center[1])
    else:
        cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    if half is not None:
        hw, hh = max(1.0, float(half[0])), max(1.0, float(half[1]))
    else:
        hw, hh = max(1.0, w / 2.0), max(1.0, h / 2.0)

    u = (xx - cx) / hw
    v = (yy - cy) / hh
    su = np.arcsin(np.clip(u, -1, 1)) / (np.pi / 2)
    sv = np.arcsin(np.clip(v, -1, 1)) / (np.pi / 2)

    u2 = (1 - kx) * u + kx * su
    v2 = (1 - ky) * v + ky * sv

    # 轮廓区增益：靠近 bbox 两端时进一步把采样点向外推 → 图案被明显挤密，
    # 这就是"贴到圆弧边缘时图案突然变窄"的观感（纯 asin 只在极边缘才明显）
    if edge_gain > 0:
        for arr, k in ((u2, edge_gain), (v2, edge_gain * 0.6)):
            over = np.clip((np.abs(arr) - 0.58) / 0.42, 0, 1)
            arr *= (1 + k * over * over)
    return _bilerp(layer, cx + u2 * hw, cy + v2 * hh)


# 四方连续缓存：同一张面料在一次进程里只算一次
_SEAM_CACHE: dict = {}
_SEAM_OK = 1.30          # 接缝比 ≤ 它就算本来无缝，不折腾


def _seamless(fabric: Image.Image) -> Image.Image:
    """
    循环平铺前先把面料做成「四方连续」，否则一块块拼起来接缝处会断纹。

    这一步必须做在**平铺之前**：平铺之后就没有周期信息了，只能看着缝叹气。
    本来就无缝的图（接缝比 ≤1.3）原样返回，免得白裁一刀把细节弄糊。
    用户后来加进面料库的新图如果没现成无缝版，也会在这里被兜住 ——
    它才是 render_replace / pattern_sheet 的唯一入口。
    """
    try:
        import seamless
    except Exception:                                        # noqa: BLE001
        return fabric
    try:
        rgb = fabric.convert("RGB") if fabric.mode != "RGB" else fabric
        key = (rgb.size, hashlib.md5(rgb.tobytes()).hexdigest())
    except Exception:                                        # noqa: BLE001
        return fabric
    got = _SEAM_CACHE.get(key)
    if got is not None:
        return got
    try:
        a = np.asarray(rgb, dtype=np.float32)
        sv, sh = seamless.seam_score(a)
        out = rgb if (sv <= _SEAM_OK and sh <= _SEAM_OK) else seamless.seamless_image(rgb)
    except Exception as e:                                   # noqa: BLE001
        print(f"  [无缝] 处理失败，按原图平铺: {type(e).__name__}: {e}")
        out = rgb
    if len(_SEAM_CACHE) > 64:
        _SEAM_CACHE.clear()
    _SEAM_CACHE[key] = out
    return out


def _pattern_layer(fabric: Image.Image, scale: float, ox: float, oy: float, rot: float,
                   x0: int, y0: int, x1: int, y1: int, mode: str = "repeat",
                   warp_x: float = 0.0, warp_y: float = 0.0, edge_gain: float = 0.0,
                   tile_feather: float = 0.0, mirror: bool = False):
    """
    生成 bbox 范围的图案层（RGB）。

    rot   : 顺时针角度（与前端 canvas 的 rotate 同向）
    mode  : repeat=循环平铺（默认） / single=单图（不平铺，超出部分透明）
    """
    fw = max(1, int(round(fabric.width * scale)))
    fh = max(1, int(round(fabric.height * scale)))
    # 循环模式：先用四方连续版再平铺；单图模式只贴一张，保持原样
    src = fabric if mode == "single" else _seamless(fabric)
    tile = src.resize((fw, fh), Image.LANCZOS) if (fw, fh) != src.size else src
    w, h = x1 - x0, y1 - y0

    if mode == "single":
        layer = Image.new("RGB", (max(1, w), max(1, h)), (0, 0, 0))
        mask = Image.new("L", layer.size, 0)
        mask.paste(255, (int(round(ox - x0)), int(round(oy - y0)), 
                         int(round(ox - x0)) + fw, int(round(oy - y0)) + fh))
        layer.paste(tile, (int(round(ox - x0)), int(round(oy - y0))))
        out = Image.new("RGB", layer.size, (0, 0, 0))
        out.paste(layer, (0, 0), mask)
        if abs(rot) > 1e-6:
            out = out.rotate(-rot, center=(ox - x0, oy - y0), resample=Image.BICUBIC)
        return out, mask.rotate(-rot, center=(ox - x0, oy - y0), resample=Image.BICUBIC) if abs(rot) > 1e-6 else mask

    if warp_x > 0 or warp_y > 0:
        # 先铺一块带余量的画布再扭曲，最后裁回 bbox —— 否则采样会越界被钳制成拖尾
        mg = int(max(w, h) * 0.3) + 8
        big = _tile_once(tile, fw, fh, ox, oy, x0 - mg, y0 - mg, x1 + mg, y1 + mg,
                         feather=float(tile_feather))
        # 相对大画布的 bbox 中心
        cx_big = ((x0 + x1) / 2.0) - (x0 - mg)
        cy_big = ((y0 + y1) / 2.0) - (y0 - mg)
        warped = _cyl_warp(
            np.asarray(big).astype(np.float32), warp_x, warp_y, edge_gain,
            center=(cx_big, cy_big), half=(w / 2.0, h / 2.0))
        plain = Image.fromarray(np.clip(warped, 0, 255).astype(np.uint8)).crop(
            (mg, mg, mg + w, mg + h))
    else:
        plain = _tile_once(tile, fw, fh, ox, oy, x0, y0, x1, y1, feather=float(tile_feather))
    full_mask = Image.new("L", (w, h), 255)
    if abs(rot) <= 1e-6:
        return plain, full_mask

    # 旋转：先铺一块更大的（外扩对角线），绕 (ox,oy) 旋转后再裁回 bbox
    pad = int(math.hypot(w, h)) + max(fw, fh) + 8
    big = _tile_once(tile, fw, fh, ox, oy, x0 - pad, y0 - pad, x1 + pad, y1 + pad)
    cx, cy = ox - (x0 - pad), oy - (y0 - pad)
    big = big.rotate(-rot, center=(cx, cy), resample=Image.BICUBIC)   # PIL 正角逆时针 → 取负为顺时针
    cropped = big.crop((pad, pad, pad + w, pad + h))
    return cropped, Image.new("L", (w, h), 255)


def render_replace(
    base: Image.Image,
    fabric: Image.Image,
    polygons: Iterable[Sequence[Sequence[float]]],
    scale: float | None = None,
    ox: float | None = None,
    oy: float | None = None,
    strength: float = 1.0,
    feather: float = 1.2,
    detail: float = 0.0,
    mid_w: float = 0.0,
    texture_blur: float | None = None,
    texture_mode: str = "median",
    edge_tuck: float = 2.0,
    edge_soft: float = 3.0,
    tile_feather: float = 0.0,
    mirror: bool = False,
    shade_normalize: bool = True,
    shade_amount: float = 0.9,
    keep_edges: float = 0.85,
    warp_x: float = 0.32,
    warp_y: float = 0.14,
    warp_gain: float = 0.20,
    shade_from: Image.Image | None = None,
    rot: float = 0.0,
    opacity: float = 1.0,
    mode: str = "repeat",
    keep_holes: bool = False,
    hole_boost: float = 0.0,
    hole_see_through: float = 0.0,
    mask: np.ndarray | None = None,
) -> tuple[Image.Image, dict]:
    """
    返回 (合成图, 诊断信息)。

    strength : 明暗结构总强度，1.0 为默认；0 = 纯平铺
    feather  : 内部拼缝的羽化像素（真实拼缝应当锐利，默认 1.2）
    edge_tuck: 外轮廓处向内收的像素数 —— 让材质"收进"鞋体轮廓里被挡住，
               而不是硬切在轮廓上（默认 2.0）
    edge_soft: 外轮廓处的额外柔化半径（默认 3.0）。真实物体在轮廓处会有
               轻微的深度衰减/遮挡过渡，过锐的切边就是"贴纸感"的来源
    shade_normalize: 明暗比值是否按区域归一化（默认 True）。关掉会让原图的整体明暗
               压到新材质上，材质看起来"旧、脏、偏色"。
    shade_amount: 明暗起伏的保留比例（默认 0.9），调小更"平、更像棚拍新品"。
    mirror: 是否镜像拼接。默认 False —— 图案类面料镜像后母题会反转，绝不能用。
    tile_feather: 平铺接缝的羽化重叠比例（0 = 硬拼）。面料图大多不是无缝纹理，
               硬拼会在合成图上留一条明显接缝，模型会把它当成真缝画进成品。
    keep_edges: 强结构线（拼缝/缝线/轮廓）从原图要回的比例，默认 0.85。
               去纹理时如果连结构一起抹掉，模型会丢失形状线索 → 鞋形被改。
    warp_x / warp_y: 圆柱投影扭曲强度（默认 0.55 / 0.25）。让图案随鞋面弧度
               **在小尺度上被压缩/拉伸**，而不是全程等大等距——这是"平贴感"的
               真正来源。0 = 不扭曲（纯平铺）
    detail   : 原图高频回填比例（0 = 完全不传原材质纹理，默认）
    mid_w    : 中频段权重（0 = 不传原材质色块/大纹理，默认）
    texture_blur: 抹平原材质的平滑半径（texture_mode='blur' 时生效）
    texture_mode: 抹平原材质的方式
               'median'（默认）：中值滤波 —— **去细纹但保留硬边**，
                  网眼、织纹、颗粒被去掉，拼缝/轮廓线这类结构还在
               'blur'：纯高斯 —— 更干净，但连拼缝一起糊掉，容易变成"贴纸"
               两者都是先"抹平原材质"再叠加新材质，区域内的纹理完全来自新材质。
    shade_from: 明暗结构的来源图。多组材质连续渲染时必须固定成**原图**，
               否则第二组会继承第一组的纹理明暗。
    mask: 像素级选区（bool/0-1，尺寸=base）。有它就以它为准，不再用
           polygons 光栅化 —— 轮廓只有外环，内环/孔洞会被逐块并集填平。
    """
    base = base.convert("RGB")
    fabric = fabric.convert("RGB")
    W, H = base.size
    if mask is not None:
        try:
            _m = np.asarray(mask)
            if _m.shape[:2] == (H, W) and _m.any():
                mask = _m.astype(bool)
            else:
                mask = _rasterize(polygons, W, H)
        except Exception:
            mask = _rasterize(polygons, W, H)
    else:
        mask = _rasterize(polygons, W, H)
    if not mask.any():
        return base, {"ok": False, "reason": "mask_empty"}

    x0, y0, x1, y1 = _bbox_of(mask)

    # 没有给参数时按区域自动定一个合理密度（与前端默认一致：短边约 45%）
    if scale is None:
        short = min(fabric.width, fabric.height)
        scale = max(0.01, min(12.0, (min(x1 - x0, y1 - y0) * 0.45) / max(1, short)))
    if ox is None or oy is None:
        fw, fh = fabric.width * scale, fabric.height * scale
        ox = x0 + (x1 - x0) / 2 - fw / 2
        oy = y0 + (y1 - y0) / 2 - fh / 2

    layer, layer_mask = _pattern_layer(fabric, scale, ox, oy, float(rot),
                                       x0, y0, x1, y1, mode,
                                       float(warp_x), float(warp_y), float(warp_gain),
                                       float(tile_feather), bool(mirror))
    fab = np.asarray(layer).astype(np.float32)
    # 区域内的生效遮罩：单图模式下还要与「图案实际覆盖范围」相交
    mregion = mask[y0:y1, x0:x1]
    if mode == "single":
        mregion = mregion & (np.asarray(layer_mask) > 127)

    b = np.asarray(base).astype(np.float32)
    src = np.asarray((shade_from or base).convert("RGB")).astype(np.float32)
    L = 0.299 * src[..., 0] + 0.587 * src[..., 1] + 0.114 * src[..., 2]
    short = max(8, min(x1 - x0, y1 - y0))

    def blur(a, s):
        return np.asarray(
            Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(s))
        ).astype(np.float32)

    eps = 12.0
    # 1) 抹平原材质：把织纹 / 网眼 / 颗粒去掉，只留明暗与结构
    tb = float(texture_blur) if texture_blur is not None else max(2.5, short / 90.0)
    mode_tex = (texture_mode or "median").lower()
    if mode_tex == "blur":
        L_tex = blur(L, tb)
        ker = 0
    else:
        # 中值核按**图像**短边走（纹理的像素大小只跟分辨率有关，跟区域大小无关），
        # 上限 9：2048 图上 9 约 1.1s
        img_short = min(W, H)
        k = int(round(max(5.0, min(9.0, img_short / 150.0))))
        if k % 2 == 0:
            k += 1
        Li = Image.fromarray(np.clip(L, 0, 255).astype(np.uint8))
        L_tex = np.asarray(
            Li.filter(ImageFilter.MedianFilter(k)).filter(ImageFilter.GaussianBlur(1.0))
        ).astype(np.float32)
        ker = k

    # 1b) 保边：把强梯度（拼缝、缝线、轮廓）从原图要回来。
    #     中值去掉了细纹，也顺手抹平了这些结构线 —— 合成图因此"看不出鞋怎么拼的"，
    #     模型会丢掉形状线索自行发挥（实测区域内梯度能量掉了 65%）。
    if float(keep_edges) > 0:
        gx = np.abs(np.diff(L, axis=1, prepend=L[:, :1]))
        gy = np.abs(np.diff(L, axis=0, prepend=L[:1, :]))
        g = np.maximum(gx, gy)
        thr = max(6.0, float(np.percentile(g[mask], 88)) if mask.any() else 10.0)
        w = np.clip((g - thr) / max(1.0, thr), 0, 1) * float(keep_edges)
        w = blur(w * 255.0, 1.0) / 255.0
        L_tex = L_tex * (1 - w) + L * w

    # 2) 在"已抹平"的图上取局部光照基准 —— 褶皱、起伏、受光都在这条低频里
    L_shade = blur(L_tex, max(8.0, short / 14.0))
    r = ((L_tex + eps) / (L_shade + eps)) ** float(strength)

    # 3) 可选：回填一点原图高频（默认关闭，开了会把旧材质纹理带回来）
    if float(mid_w) > 0:
        L_mid = blur(L, max(6.0, short / 18.0))
        r *= np.clip((L + eps) / (L_mid + eps), 0.75, 1.35) ** float(mid_w)
    if float(detail) > 0:
        Ls = blur(L, 1.2)
        hp = np.clip((L - Ls) / 22.0, -1.0, 1.0) * float(detail)
        r = r * (1.0 + 0.12 * hp)

    # 关键：把明暗比值在区域内归一化（均值=1）。
    # 不归一化时，原图的整体明暗会把新材质整体压暗（实测合成图比面料暗 15/11/7），
    # 模型就渲染出"脏的/旧的"材质 —— 原材质的影响就是这么来的。
    if shade_normalize and mask.any():
        mu = float(r[mask].mean())
        if mu > 1e-6:
            r = r / mu
    # 再压缩一点起伏幅度：电商棚拍的新料子不该有这么重的明暗反差
    if float(shade_amount) != 1.0:
        r = 1.0 + (r - 1.0) * float(shade_amount)
    r = np.clip(r, 0.2, 3.0)

    sub = np.clip(fab * r[y0:y1, x0:x1, None], 0, 255)

    # 网布/镂空面料：保留面料自身的孔洞高频，并增强孔洞对比度。
    # 根因：fab 平铺层里网布的"孔洞"是高频暗部，但被上面 r（来自原图、通常是
    # 连续皮革的明暗）乘过后对比被稀释，模型看到的是"实心蓝布"而非"有洞的网"。
    # 这里把面料的局部暗部（孔洞）压得更暗、亮部提亮，让图2 直接呈现镂空结构。
    if keep_holes or hole_boost > 0:
        fabL = 0.299 * fab[..., 0] + 0.587 * fab[..., 1] + 0.114 * fab[..., 2]
        fabLb = blur(fabL, max(2.0, short / 40.0))           # 面料自身低频
        fab_resid = fabL - fabLb                              # 高频 = 孔洞/织纹
        # 增强系数：暗部更暗、亮部更亮，放大孔洞对比
        boost = float(hole_boost) if hole_boost > 0 else 0.55
        gain = 1.0 + boost * np.clip(np.abs(fab_resid) / 40.0, 0.0, 1.5)
        sub = np.clip(sub * gain[..., None], 0, 255)
        if keep_holes:
            # 保留孔洞：把面料高频残差按比例加回，抵消原图明暗对它的抹平
            sub = np.clip(sub + fab_resid[..., None] * 0.35, 0, 255)

        # 孔洞透底：把网布孔洞（高频暗部）替换成鞋面原图对应位置的暗色，
        # 模拟"透过网眼看到鞋面下方的内衬"。这是让模型理解"镂空"而非"印花"的关键：
        # 模型看到孔洞里透出的是鞋面材质/内衬的深色，而不是面料自身的深色花纹。
        if hole_see_through > 0 and keep_holes:
            fabL = 0.299 * fab[..., 0] + 0.587 * fab[..., 1] + 0.114 * fab[..., 2]
            fabLb = blur(fabL, max(2.0, short / 40.0))
            resid = fabL - fabLb
            # 孔洞 = 明显暗于面料自身低频的像素（深坑）
            hole_map = np.clip((-resid) / 32.0, 0.0, 1.0)  # resid 负值越大越像孔
            hole_map = (hole_map > 0.45).astype(np.float32)
            # 鞋面原图对应位置的暗色（压暗一点，模拟内衬阴影）
            under = src[y0:y1, x0:x1].copy()
            underL = 0.299 * under[..., 0] + 0.587 * under[..., 1] + 0.114 * under[..., 2]
            under = under * np.clip(underL / (underL.mean() + 1e-6), 0.5, 1.0)[..., None]
            under = under * 0.55  # 内衬通常更暗
            # 只在孔洞处混入透底色，强度由 hole_see_through 控制
            alpha = np.clip(hole_map * float(hole_see_through), 0.0, 1.0)[..., None]
            sub = sub * (1.0 - alpha) + under * alpha

    op = max(0.0, min(1.0, float(opacity)))
    if op < 1.0:
        under = b[y0:y1, x0:x1]
        sub = under * (1 - op) + sub * op
    out = b.copy()
    out[y0:y1, x0:x1][mregion] = sub[mregion]

    # ---- 边缘：内部拼缝保持锐利，外轮廓处向内收敛 + 柔化 ----
    m_u8 = Image.fromarray((mask * 255).astype(np.uint8))
    a = None
    if float(feather) > 0 or float(edge_tuck) > 0:
        a_in = np.asarray(m_u8.filter(ImageFilter.GaussianBlur(max(0.6, float(feather))))
                          ).astype(np.float32) / 255.0
        a = a_in
        if float(edge_tuck) > 0:
            try:
                bg = _bg_mask(base)
                # 位于外轮廓上的那圈：遮罩外扩后与背景相交的部分
                near = np.asarray(
                    m_u8.filter(ImageFilter.MaxFilter(7))
                ) > 127
                zone = (near & bg).astype(np.uint8) * 255
                if zone.sum() > 255 * 80:                       # 外轮廓足够长才处理
                    er = max(3, int(round(float(edge_tuck) * 2 + 1)))
                    if er % 2 == 0:
                        er += 1
                    m_er = np.asarray(m_u8.filter(ImageFilter.MinFilter(er))
                                      ).astype(np.float32) / 255.0
                    a_out = np.asarray(
                        Image.fromarray((m_er * 255).astype(np.uint8)).filter(
                            ImageFilter.GaussianBlur(max(1.0, float(edge_soft))))
                    ).astype(np.float32) / 255.0
                    w_zone = np.asarray(
                        Image.fromarray(zone).filter(ImageFilter.GaussianBlur(2.0))
                    ).astype(np.float32) / 255.0
                    a = a_in * (1 - w_zone) + a_out * w_zone
            except Exception:
                pass
    if a is not None:
        aa = a[..., None]
        out = np.clip(b * (1 - aa) + out * aa, 0, 255)

    info = {
        "ok": True,
        "bbox": [x0, y0, x1, y1],
        "scale": round(float(scale), 4),
        "sigma_macro": round(max(20.0, short / 3.0), 1),
        "sigma_mid": round(max(6.0, short / 18.0), 1),
        "sigma_texture": round(tb, 1),
        "texture_mode": mode_tex,
        "texture_kernel": ker,
        "tile_feather": round(float(tile_feather), 2),
        "mirror": bool(mirror),
        "shade_normalize": bool(shade_normalize),
        "shade_amount": round(float(shade_amount), 2),
        "keep_edges": round(float(keep_edges), 2),
        "warp_x": round(float(warp_x), 2),
        "warp_gain": round(float(warp_gain), 2),
        "warp_y": round(float(warp_y), 2),
        "edge_tuck": round(float(edge_tuck), 1),
        "edge_soft": round(float(edge_soft), 1),
        "coverage_pct": round(float(mask.mean() * 100), 2),
        "strength": strength,
        "rot": round(float(rot), 2),
        "opacity": round(float(opacity), 2),
        "mode": mode,
        "keep_holes": bool(keep_holes),
        "hole_boost": round(float(hole_boost), 2),
    }
    return Image.fromarray(out.astype(np.uint8)), info


def paint_red_zone(base: Image.Image, polygons: Iterable[Sequence[Sequence[float]]],
                   feather: float = 0.0) -> Image.Image:
    """
    把选中区域涂成纯红 —— 对应那套 ComfyUI 工作流里「红区 = 放置位置」的约定。
    Fig2（鞋图 + 红区）就是它。
    """
    base = base.convert("RGB")
    W, H = base.size
    mask = _rasterize(polygons, W, H)
    m = Image.fromarray((mask * 255).astype(np.uint8))
    if feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(feather))
    out = base.copy()
    out.paste(Image.new("RGB", (W, H), (255, 0, 0)), (0, 0), m)
    return out


def pattern_sheet(fabric: Image.Image, size: int = 1024, repeat: int = 2) -> Image.Image:
    """
    把面料做成一张正方形「图案样张」—— 对应工作流里的 Fig1。
    平铺 repeat×repeat 次，让模型看到的是一个可延续的图案，而不是单张切片。
    """
    fabric = _seamless(fabric.convert("RGB"))
    cell = max(1, size // max(1, repeat))
    tile = fabric.resize((cell, cell), Image.LANCZOS)
    sheet = Image.new("RGB", (cell * repeat, cell * repeat))
    for y in range(repeat):
        for x in range(repeat):
            sheet.paste(tile, (x * cell, y * cell))
    return sheet



def silhouette(base_size: tuple[int, int], polygons: Iterable[Sequence[Sequence[float]]],
               feather: float = 1.0, mask: np.ndarray | None = None) -> Image.Image:
    """
    白剪影（白=要重绘的区域，黑=不动的区域）——对应工作流里「红区示意图」那张图的作用。

    为什么是白底黑：ImageToMask(red) 取红通道，白色(255,0,0)/(255,255,255) 都会得到 1，
    黑色得到 0。所以这张图既是遮罩源，也是人眼能看懂的"范围示意"。
    """
    W, H = base_size
    if mask is None:
        mask = _rasterize(polygons, W, H)
    else:
        _m = np.asarray(mask)
        mask = _m.astype(bool) if _m.shape[:2] == (H, W) else _rasterize(polygons, W, H)
    m = Image.fromarray((mask * 255).astype(np.uint8))
    if feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(feather))
    out = Image.new("RGB", (W, H), (0, 0, 0))
    out.paste(Image.new("RGB", (W, H), (255, 255, 255)), (0, 0), m)
    return out
