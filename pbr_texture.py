# -*- coding: utf-8 -*-
"""
PBR 材质包贴面合成（本地确定性，不调 AI）

设计原则（一句话）：
    颜色与织纹只来自材质包，光影与结构只来自原图，两边不互相污染。

数据流：
    base_img ─┐
    polys/mask─┼─▶ 选区裁切 → albedo 平铺 → 曲面法线(由 mask 估) + 法线贴图
    材质包 ───┘                ↓ 估光向 / 褶皱 / AO / 粗糙度高光
                              ↓ 原图强边缘 reimpose
                              ↓ 区域均值亮度对齐
                          成品（区域外 100% 原图）

与旧链路 render_local.render_replace 的区别：
    旧：原图取色 + shade 归一化 + 平铺扭曲 → 过曝 / 贴纸感 / 花型被抹平
    新：albedo 定色、N·L 分层打光、法线驱动织纹随曲面压窄、区域外像素零改动

只依赖 numpy + PIL（复用本工程的 render_local / pbr_render 里的光向与褶皱估计）。

对外接口：
    render(base_img, polys, maps_dir=None, tile=None, reimpose=0.85,
           nmix=0.75, tongue=False, feather=1.6) -> PIL.Image
    render_groups(base_img, groups, ...) -> (Image, meta)
"""
from __future__ import annotations

import json
import math
import os
import sys
from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

import render_local as _rl
import pbr_render as _pbr

HERE = os.path.dirname(os.path.abspath(__file__))
PACK_ROOT = os.path.join(HERE, "material_kb", "pbr")
CHANNELS = ("albedo", "normal", "roughness", "ao", "height")
DEFAULT_PACK = "suede_plain"
# AO 腔体强度：0 = 不用 AO，1 = 凹陷处全黑。0.55 在「有深度」与「不出现
# 生硬黑圈」之间取的折中（对 24 套新包实测，0.5~0.6 区间最自然）。
_AO_STRENGTH = 0.55

# 面料语义 → 材质包（名字/分类里出现关键词就切包；命中不到用默认包）
#
# 2026-12-01：材质库整体换成用户提供的新图后，下面三套旧包（不在面料库里、
# 也没有新版图）已从 material_kb/pbr/ 删除：knit_gray_2k / mesh_gray_2k / boucle_2k。
#
# 两条铁律（踩过的坑）：
#   1) 这里和 DEFAULT_PACK 绝不能出现已删除的包名 —— resolve_pack() 结尾直接
#      return 兜底包，不做存在性检查，指错了 pack_dir() 就抛 FileNotFoundError。
#   2) 兜底包必须是**五通道齐全**的包。材质库里有 15 套包只有 albedo+ao
#      （当初只导了原图+AO），load_maps 会抛「缺关键通道」，外层 try 把它接住后
#      整单回退 AI 链路 —— 等于本地 PBR 白做。所以默认包用 suede_plain（736×736、
#      albedo/normal/roughness/height/ao 全有、无镂空、纹理最中性）。
PACK_KEYWORDS = (
    (("泡泡", "圈圈", "boucle", "bubbly", "圈圈纱"), "fur_cream"),
    (("网布", "网眼", "网孔", "透气", "飞织", "mesh", "mesh_fine"), "mesh_black"),
    (("针织", "knit", "毛衣"), "suede_plain"),
)


# ============================================================
#  材质包
# ============================================================
def list_packs() -> list[str]:
    if not os.path.isdir(PACK_ROOT):
        return []
    out = []
    for d in sorted(os.listdir(PACK_ROOT)):
        pd = os.path.join(PACK_ROOT, d)
        if not os.path.isdir(pd):
            continue
        if os.path.isfile(os.path.join(pd, "albedo.png")):
            out.append(d)
            continue
        # 派生包：只带 alpha.png + pack.json（inherit 底包），不重复存五通道
        try:
            mt = json.load(open(os.path.join(pd, "pack.json"), encoding="utf-8"))
        except Exception:
            continue
        base = mt.get("inherit")
        if base and os.path.isfile(os.path.join(PACK_ROOT, base, "albedo.png")):
            out.append(d)
    return out


def _pack_complete(p: str) -> bool:
    """能不能直接交给 load_maps：albedo/normal/roughness 三个关键通道齐全即可。

    材质库里有一批包只导了 albedo+ao（原图+AO 入库），缺 normal 时 load_maps
    会抛「缺关键通道」，外层接住后整单回退 AI —— 当兜底包用等于白跑。
    """
    d = os.path.join(PACK_ROOT, p)
    if not os.path.isdir(d):
        return False
    if all(os.path.isfile(os.path.join(d, c + ".png"))
           for c in ("albedo", "normal", "roughness")):
        return True
    # 派生包：通道从 inherit 底包继承
    try:
        mt = json.load(open(os.path.join(d, "pack.json"), encoding="utf-8"))
    except Exception:                                        # noqa: BLE001
        return False
    base = mt.get("inherit")
    return bool(base) and _pack_complete(base)


def fallback_pack() -> str:
    """兜底包：DEFAULT_PACK 可用就用它，否则退到第一个通道齐全的包。

    resolve_pack() 猜不到材质时直接返回这个包，之后必然要 load_maps，
    所以这里必须保证返回的包真的能读 —— 宁可用别的包，也不能让整单回退 AI。
    """
    if _pack_complete(DEFAULT_PACK):
        return DEFAULT_PACK
    for p in list_packs():
        if _pack_complete(p):
            return p
    return DEFAULT_PACK


def pack_dir(pack_or_dir: str | None = None) -> str:
    """pack 名 → 绝对目录；直接给目录也认。"""
    if not pack_or_dir:
        pack_or_dir = fallback_pack()
    if os.path.isdir(pack_or_dir):
        return pack_or_dir
    p = os.path.join(PACK_ROOT, pack_or_dir)
    if os.path.isdir(p):
        return p
    raise FileNotFoundError(f"材质包不存在：{pack_or_dir}（可选 {list_packs()}）")


@lru_cache(maxsize=8)
def _load_maps_cached(d: str) -> dict:
    """
    读五通道（+可选 alpha）成 float32 数组。缓存按目录，换包不用重读。
    派生包（pack.json 里写了 inherit）自己只放差异通道，其余从底包继承。
    """
    meta_p = os.path.join(d, "pack.json")
    meta = {}
    if os.path.exists(meta_p):
        try:
            meta = json.load(open(meta_p, encoding="utf-8"))
        except Exception:
            meta = {}

    out = {}
    for c in CHANNELS:
        p = os.path.join(d, f"{c}.png")
        if not os.path.exists(p):
            out[c] = None
            continue
        im = Image.open(p)
        out[c] = np.asarray(im.convert("RGB" if c in ("albedo", "normal") else "L"),
                            dtype=np.float32)
    ap = os.path.join(d, "alpha.png")
    out["alpha"] = (np.asarray(Image.open(ap).convert("L"), dtype=np.float32)
                    if os.path.exists(ap) else None)

    base = meta.get("inherit")
    if base:
        bdir = pack_dir(base)
        if bdir != d:
            bm = _load_maps_cached(bdir)
            for c in CHANNELS:
                if out[c] is None:
                    out[c] = bm.get(c)
            meta = {**(bm.get("meta") or {}), **meta}
    for c in ("albedo", "normal"):
        if out.get(c) is None:
            raise FileNotFoundError(f"材质包缺关键通道：{os.path.join(d, c + '.png')}")
    _apply_seamless(d, out)
    out["meta"] = meta
    return out


_SEAM_DONE: set[str] = set()


def _apply_seamless(d: str, out: dict) -> None:
    """
    把通道换成「四方连续」版（_seamless/ 那一套）。

    循环模式出图就是拿贴图不停平铺，源图不无缝就必然是一张张单图硬拼、接缝错位。
    这里只替换像素，不碰 pack.json / 分类 / 包名，选包逻辑完全不受影响。
    处理失败就保持原图 —— 宁可有点接缝，也不能让整单渲染失败。

    只认**已经放在盘上的** _seamless/<通道>.png：用户自己会提供四方连续图，
    不再由 ensure_pack() 现场裁切生成（那一步会改图案）。
    """
    try:
        import seamless as _sl                 # 只取子目录名，不调用 ensure_pack
        sub = _sl.SEAM_SUBDIR
    except Exception:                          # noqa: BLE001
        sub = "_seamless"
    for c in tuple(CHANNELS) + ("alpha",):
        if out.get(c) is None:
            continue
        p = os.path.join(d, sub, c + ".png")
        if not os.path.exists(p):
            continue
        mode = "RGB" if c in ("albedo", "normal") else "L"
        try:
            arr = np.asarray(Image.open(p).convert(mode), dtype=np.float32)
        except Exception:
            continue
        if arr.shape[:2] == out[c].shape[:2]:
            out[c] = arr


def load_maps(pack_or_dir: str | None = None) -> dict:
    return _load_maps_cached(pack_dir(pack_or_dir))


@lru_cache(maxsize=64)
def pack_meta(pack_or_dir: str) -> dict:
    """只读 pack.json（不加载贴图），选包时用。"""
    p = os.path.join(pack_dir(pack_or_dir), "pack.json")
    if not os.path.exists(p):
        return {}
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:
        return {}


def packs_in_category(category: str) -> list[str]:
    """按 pack.json 里写的中文分类标签取包（前端标签直接用得上）。"""
    if not category:
        return []
    return [p for p in list_packs() if pack_meta(p).get("category") == category]


def resolve_pack(fab: Image.Image | None = None, name: str = "",
                 category: str = "", pack: str | None = None) -> str:
    """
    选材质包：显式 pack > 分类标签精确匹配 > 名字关键词 > 默认包。
    只看语义，不猜颜色 —— 猜错的代价（贴错织纹）比统一用默认包更大。
    """
    if pack:
        if pack in list_packs():
            return pack
        print(f"  [PBR] 材质包不存在：{pack}，改用自动选择")
    by_cat = packs_in_category(category)
    if by_cat:
        # 同分类里优先挑通道齐全的：缺 normal 的包会让整单回退 AI，
        # 分类只是"粗筛"，换个能渲染的同族包比直接放弃更划算。
        for p in by_cat:
            if _pack_complete(p):
                return p
        return by_cat[0]
    txt = f"{name} {category}".lower()
    if txt.strip():
        for words, pk in PACK_KEYWORDS:
            if any(w.lower() in txt for w in words) and pk in list_packs():
                return pk
    return fallback_pack()


# ============================================================
#  基础工具
# ============================================================
def _lum(a: np.ndarray) -> np.ndarray:
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _to_pil(a: np.ndarray, mode: str = "L") -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), mode)


def _resize_map(a: np.ndarray, t: int) -> np.ndarray:
    """
    把某通道缩到 t×t（LANCZOS，保留织纹能量）。

    关键：先按 wrap 补一圈边再缩、最后裁回中心 —— PIL 默认在边界按边缘像素钳制，
    会把「四方连续」接缝处揉掉一两个像素，平铺时又能看出来。
    """
    n0 = a.shape[0]
    if n0 == t:
        return np.asarray(a, dtype=np.float32)
    q = max(2, int(round(n0 / 16.0)))
    pad = np.pad(a, ((q, q), (q, q), (0, 0)) if a.ndim == 3 else ((q, q), (q, q)),
                 mode="wrap")
    q2 = max(2, int(round(q * t / float(n0))))
    T = t + 2 * q2
    if pad.ndim == 2:
        im = _to_pil(pad, "L").resize((T, T), Image.LANCZOS)
    else:
        im = _to_pil(pad, "RGB").resize((T, T), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32)
    return arr[q2:q2 + t, q2:q2 + t]


def _rotate_tile(a: np.ndarray, t: int, rot: float,
                 nearest: bool = False) -> np.ndarray:
    """
    【不要用它做平铺】历史实现，仅留作对照/单块预览。

    它"旋转后再取中间块"，得到的块**已经不是四方连续的了** —— 旋转矩阵把
    平移向量 t 转成了 t(cosθ,-sinθ)，块左右边缘对不上（实测 13° 接缝比 0.16→8.94）。
    平铺请走 `_tile()` → `_tile_rot()`，旋转做在 UV 采样上，与角度无关地保持连续。

    把一张 t×t 材质块整体旋转 rot 度（顺时针）。

    做法：先按 3×3 平铺成连续图案，绕正中心转，再取回中间那一块。
    直接转单块会露黑角；转"已经连续"的更大块，取中间就仍是连续的织纹。

    nearest=True 用于 alpha 这类硬边通道：双三次插值会把孔洞糊成半透明灰边，
    旋转 45° 后孔阵直接消失（实测网眼变一片灰纹），所以用最近邻 + 重二值化。
    """
    if abs(rot) <= 0.05:
        return a
    nd = a.ndim
    big = np.tile(a, (3, 3) if nd == 2 else (3, 3, 1))
    mode = "L" if nd == 2 else "RGB"
    im = _to_pil(big, mode).rotate(float(-rot),          # PIL 正角逆时针 → 取负为顺时针
                                   resample=Image.NEAREST if nearest else Image.BICUBIC,
                                   center=(1.5 * t, 1.5 * t))
    out = np.asarray(im, dtype=np.float32)[t:2 * t, t:2 * t]
    if nearest:
        out = (out > 127.0).astype(np.float32) * 255.0
    return out


def _tile_rot(small: np.ndarray, t: int, h: int, w: int,
              ox: float, oy: float, rot: float, nearest: bool = False) -> np.ndarray:
    """
    带旋转的平铺：**把旋转做在 UV 采样上**，不是先转贴图再平铺。

    为什么必须这样（这一版的核心）：
        一张四方连续的贴图旋转任意角度后，从中间裁回 t×t 的那个方块，
        左右边缘已经对不上了 —— 旋转矩阵把平移向量 t 转成了斜的 t(cosθ, -sinθ)，
        除非 θ 是 90° 的整数倍，否则 b(x+t,y) ≠ b(x,y)。
        实测 fur_stripe 转 13°：接缝比 0.16 → **8.94**，平铺出来就是一块块单图硬拼。
        在 UV 上转，采样坐标本身连续，接缝只取决于贴图是否无缝，与角度无关。
    """
    rad = math.radians(float(rot))
    cs, sn = math.cos(rad), math.sin(rad)
    half = t / 2.0                       # 绕贴图中心转，和旧 _rotate_tile 的中心一致
    xs = np.arange(w, dtype=np.float32) + float(ox)
    out = np.empty((h, w) + tuple(small.shape[2:]), dtype=np.float32)
    is_rgb = small.ndim == 3
    step = max(48, int(300000 // max(1, w)))     # 分块处理，控制峰值内存（2400×1881 一次要几百 MB）
    for r0 in range(0, h, step):
        r1 = min(h, r0 + step)
        Y = (np.arange(r0, r1, dtype=np.float32) + float(oy))[:, None]
        dX = xs[None, :] - half
        dY = Y - half
        # 内容顺时针转 θ ⇔ 采样坐标逆时针转 θ
        U = half + dX * cs + dY * sn
        V = half - dX * sn + dY * cs
        Ui = np.mod(U, t)
        Vi = np.mod(V, t)
        if nearest:
            xi = np.mod(np.rint(Ui).astype(np.int32), t)
            yi = np.mod(np.rint(Vi).astype(np.int32), t)
            out[r0:r1] = small[yi, xi]
            continue
        x0 = np.floor(Ui)
        y0 = np.floor(Vi)
        fx = (Ui - x0)
        fy = (Vi - y0)
        if is_rgb:
            fx = fx[..., None]
            fy = fy[..., None]
        x0 = np.mod(x0.astype(np.int32), t)
        y0 = np.mod(y0.astype(np.int32), t)
        x1 = (x0 + 1) % t
        y1 = (y0 + 1) % t
        top = small[y0, x0] + (small[y0, x1] - small[y0, x0]) * fx
        bot = small[y1, x0] + (small[y1, x1] - small[y1, x0]) * fx
        out[r0:r1] = top + (bot - top) * fy
    return out


def _tile(a: np.ndarray, t: int, h: int, w: int, ox: int = 0, oy: int = 0,
          rot: float = 0.0, nearest: bool = False) -> np.ndarray:
    """缩到 t×t 后重复平铺到 h×w（不镜像，避免图案反向），带相位偏移与旋转。"""
    small = _resize_map(a, t)
    if abs(rot) > 0.05:
        # 旋转走 UV 采样：先转贴图再平铺必然在方块边界错位（见 _tile_rot 注释）
        if nearest:
            out = _tile_rot(small, t, h, w, ox, oy, rot, nearest=True)
            return (out > 127.0).astype(np.float32) * 255.0
        return _tile_rot(small, t, h, w, ox, oy, rot)
    ry = int(np.ceil((h + t) / t)) + 1
    rx = int(np.ceil((w + t) / t)) + 1
    big = np.tile(small, (ry, rx) if small.ndim == 2 else (ry, rx, 1))
    oy_i, ox_i = int(oy) % t, int(ox) % t
    return big[oy_i:oy_i + h, ox_i:ox_i + w]


def _curve_normal(mask: np.ndarray, short: int) -> np.ndarray:
    """只用 mask 估曲面法线 —— 不掺原材质纹理，织纹全部交给法线贴图。"""
    hgt = np.asarray(_to_pil(mask * 255.0, "L")
                     .filter(ImageFilter.GaussianBlur(max(3.0, short / 9.0))),
                     dtype=np.float32) / 255.0
    hgt /= max(1e-6, float(hgt.max()))
    gy, gx = np.gradient(hgt)
    nz = np.power(np.clip(hgt, 0, 1), 0.85) + 0.12
    n = np.stack([-gx * 3.2, -gy * 3.2, nz], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
    return n.astype(np.float32)


def _reimpose(out: np.ndarray, crop: np.ndarray, m: np.ndarray,
              amount: float = 0.6, sigma: float = 3.0,
              keep_pct: float = 88.0) -> np.ndarray:
    """
    把原图**褶皱/起伏**的明暗压回结果，让材质跟着鞋面走。

    只取「中等尺度」那一层（sigma → 大尺度之间），**不取最细的高频**：
    最细的那一层恰恰是原鞋的缝线、车线、logo、印花字 —— 压回去会像一块
    半透明印花布蒙在鞋上（实测能看到 "umbro" 字样透过毛面，就是这一步造成的）。
    旧实现只保留最强 12% 的细节，等于专挑缝线和 logo 往面料上盖。
    """
    if amount <= 0 or not m.any():
        return out
    h, w = m.shape
    short = max(8, min(h, w))
    big = max(6.0, sigma * 2.0, short / 40.0)          # 大尺度（光影/鼓包）
    g3 = np.asarray(_to_pil(_lum(crop), "L")
                    .filter(ImageFilter.GaussianBlur(max(0.8, sigma))), dtype=np.float32)
    gb = np.asarray(_to_pil(_lum(crop), "L")
                    .filter(ImageFilter.GaussianBlur(big)), dtype=np.float32)
    detail = g3 - gb                                    # 带状：留下褶皱，滤掉缝线
    absd = np.abs(detail)
    thr = max(1.5, float(np.percentile(absd[m], keep_pct)))
    wgt = np.clip((absd - thr * 0.6) / max(1e-3, thr * 0.9), 0, 1)
    ratio = np.clip(1.0 + amount * wgt * (detail / np.maximum(gb, 1.0)), 0.6, 1.6)
    return out * ratio[..., None]


# ============================================================
#  核心：单区域合成
# ============================================================
def pbr_render_region(crop: np.ndarray, m: np.ndarray, maps: dict, t: int,
                      light_gain: float = 0.95, amb: float = 0.26,
                      nmix: float = 0.75, spec_k: float = 0.12,
                      bright_match: bool = True, reimpose_amt: float = 0.85,
                      use_alpha: bool = False, hole_gain: float = 1.0,
                      rot: float = 0.0, phase: tuple = (0, 0),
                      opacity: float = 1.0, fold_amt: float = 1.15,
                      gain: float = 1.0,
                      occl_crop: np.ndarray | None = None,
                      profile: dict | None = None,
                      part: dict | None = None,
                      pfield: dict | None = None) -> np.ndarray:
    """
    albedo × shading × fold × AO + spec，区域均值对齐原图。

    渲染固定走平面路径：面料按等距像素平铺、法线来自选区轮廓与微观法线通道，
    不做曲面高度场形变 / 透视缩短 / 高度场自阴影（形体引擎已下线）。

      crop  H×W×3 float32 原图裁块
      m     H×W bool      选区（已扣掉遮挡结构）
      maps  材质包通道（0..255 float32）
      t     贴图平铺周期（px）
      rot   图案旋转角度（顺时针，与前端 canvas / render_local 同向）
      phase 平铺相位 (px_x, px_y)，来自前端图案锚点与选区 bbox 的相对位置
      opacity 图案不透明度（前端的「透明度」滑杆已下线，恒为 1；保留参数供脚本用）
      gain    面料自身的亮度系数（网页「明暗」）：1=原色、<1 压暗、>1 提亮。
              只乘面料，孔洞与褶皱结构不动 —— 它**不是**透明度，不会让原鞋面透出来
      occl_crop 遮挡结构掩膜（已裁到 crop bbox），用于在布面上投接触阴影
    """
    h, w = m.shape
    short = max(8, min(h, w))
    phx, phy = int(phase[0]), int(phase[1])

    # ---- 贴图通道：等距像素平铺（形体引擎已下线，固定走平面路径）----
    alb = _tile(maps["albedo"], t, h, w, phx, phy, rot) / 255.0
    nrm = _tile(maps["normal"], t, h, w, phx, phy, rot) / 255.0 * 2.0 - 1.0
    rough = (_tile(maps["roughness"], t, h, w, phx, phy, rot) / 255.0
             if maps.get("roughness") is not None
             else np.full((h, w), 0.72, np.float32))
    ao = (_tile(maps["ao"], t, h, w, phx, phy, rot) / 255.0
          if maps.get("ao") is not None
          else np.ones((h, w), np.float32))
    # AO 当「腔体」用，不当「亮度系数」用。
    #
    # 不同来源的 AO 曝光差得极大：老导出包均值 ~0.75（正常），用户新给的
    # 7 通道包均值只有 0.13~0.35（大片纯黑的深腔图）。原来的 `illum *= ao`
    # 会连整体亮度一起乘进去，暗包的结果就是整块面料发黑（illum 归一被
    # clip 在 2.0，救不回来）；而硬把它除到均值 1 又会把亮脊放大 3 倍，
    # 出塑料白高光（实测华夫格变成一颗颗水泡）。
    #
    # 所以改成：以「95 分位（开阔表面）＝1」定标，只按强度压暗凹陷处，
    # 表面永远保持 1（不放大）。老 AO（均值 0.75、p95≈0.9）走这条路
    # 与原行为几乎一致，暗包则被扶到可用范围，且不会出现死黑圈。
    if maps.get("ao") is not None:
        _p95 = float(np.percentile(ao, 95))
        if _p95 > 1e-3:
            _rel = np.clip(ao / _p95, 0.0, 1.0)
            ao = 1.0 - _AO_STRENGTH * (1.0 - _rel)
    n = _curve_normal(m, short)
    light = _pbr._estimate_light(crop, m, n)
    fold = _pbr._fold_map(crop, m, amount=fold_amt, keep_seams=False)

    # 微观法线叠到曲面法线上；z 分量衰减防翻面
    nn = np.stack([n[..., 0] + nrm[..., 0] * nmix,
                   n[..., 1] + nrm[..., 1] * nmix,
                   np.maximum(n[..., 2] + nrm[..., 2] * nmix * 0.25, 0.05)], -1)
    nn /= np.linalg.norm(nn, axis=-1, keepdims=True) + 1e-6

    # 区域边缘 AO：沿轮廓压一圈，材质才"坐"在鞋上而不是浮着
    edge = np.clip(1.0 - np.asarray(_to_pil(m * 255.0, "L")
                                    .filter(ImageFilter.GaussianBlur(3.0)),
                                    dtype=np.float32) / 255.0, 0, 1)
    edge_ao = 1.0 - 0.32 * edge * m
    diff = np.clip((nn * light).sum(-1), 0.0, 1.0)
    illum = (amb + light_gain * diff) * fold * ao * edge_ao

    # 光照整体归一到 1：材质该多亮就多亮（albedo 说话），这里只负责相对明暗。
    # 不归一的话 amb 偏低会把所有材质整体压暗，选「米白毛」出来的却是灰毛；
    # 归一后 bright_match=true 的包结果不变（k 会补偿回来），false 的包颜色才准。
    if m.any():
        _mi = float(illum[m].mean())
        if _mi > 1e-6:
            illum *= float(np.clip(1.0 / _mi, 0.5, 2.0))

    # 镜面：指数逐像素由 roughness 决定（不是全局常数）
    v = np.array([0.0, 0.0, 1.0], np.float32)
    hv = light + v
    hv /= np.linalg.norm(hv) + 1e-6
    nh = np.clip((nn * hv).sum(-1), 0, 1)
    expo = 8.0 + 120.0 * np.power(np.clip(1.0 - rough, 0, 1), 2)
    spec = np.power(nh, expo) * spec_k * m
    out = alb * 255.0 * illum[..., None] + spec[..., None] * 255.0

    # 可选：alpha 透空（材质包有 alpha.png 才走）
    #   孔后颜色不用固定色号，而是原图低频（保留原光影/内衬色）压暗 ——
    #   这样孔里看到的是"这只鞋的里面"，换只鞋也不会串色。
    hole = None
    if use_alpha and maps.get("alpha") is not None:
        # alpha_soft（pack.json 的 render 段，0~1，默认 0=旧行为）：
        #   0 = 硬二值孔（孔边一刀切，适合本来就锐利的冲孔网）
        #   >0 = 孔边按 alpha 灰度平滑过渡，孔壁带一圈半透纱线。
        #   真实针织/华夫格的孔是纱线绕出来的，硬切会像"挖破的洞"。
        _sov = (maps.get("meta") or {}).get("render") or {}
        _soft = float(_sov.get("alpha_soft", 0.0) or 0.0)
        raw = _tile(maps["alpha"], t, h, w, phx, phy, rot, nearest=False) / 255.0
        hole = 1.0 - np.clip(raw, 0.0, 1.0)
        if _soft <= 0.001:
            hole = 1.0 - np.clip(
                _tile(maps["alpha"], t, h, w, phx, phy, rot, nearest=True) / 255.0,
                0.0, 1.0)
        # 孔口 AO：纱线断面靠近孔边要压暗，否则孔像画上去的圆点
        hb = np.asarray(_to_pil(hole * 255.0, "L")
                        .filter(ImageFilter.GaussianBlur(2.2)), dtype=np.float32) / 255.0
        out *= (1.0 - 0.40 * np.clip(hb - hole, 0, 1))[..., None]

    out = _reimpose(out, crop, m, amount=reimpose_amt)

    if hole is not None:
        sig = max(2.0, short / 14.0)
        # 孔后颜色 = 原图真实的"孔色"（暗部分位色，保留内衬色相）
        #            × 原图低频明暗（保留光影，孔才不会是一片死色）
        gray = _lum(crop)
        lf = np.asarray(_to_pil(gray, "L").filter(ImageFilter.GaussianBlur(sig)),
                        dtype=np.float32)
        dark = (np.percentile(crop[m], 12, axis=0) if m.any()
                else np.array([72, 68, 60], np.float32))
        ref = float(lf[m].mean()) if m.any() else 1.0
        _sov2 = (maps.get("meta") or {}).get("render") or {}
        if bool(_sov2.get("hole_local", False)):
            # hole_local：孔里透出**这一块鞋面本身**（保留布纹/缝线的细节），
            # 而不是全选区一个暗色号。只压暗、跟着低频明暗走 ——
            # 华夫格这类大孔，孔内一块平色会像"贴了几个圆角贴片"。
            bg = crop
            if bg.shape[:2] != out.shape[:2]:
                bg = np.asarray(Image.fromarray(np.clip(crop, 0, 255).astype(np.uint8))
                                .resize((out.shape[1], out.shape[0]), Image.LANCZOS),
                                dtype=np.float32)
            behind = bg * np.clip(lf / max(1.0, ref), 0.60, 1.30)[..., None]
        else:
            behind = dark.reshape(1, 1, 3) * np.clip(lf / max(1.0, ref), 0.45, 1.5)[..., None]
        # 孔内靠边再压一层，做出"孔有深度"的暗环
        rim = np.clip(hole - np.asarray(_to_pil(hole * 255.0, "L")
                                        .filter(ImageFilter.GaussianBlur(2.6)),
                                        dtype=np.float32) / 255.0, 0, 1)
        behind = behind * (hole_gain * (1.0 - 0.30 * rim))[..., None]
        out = out * (1.0 - hole[..., None]) + behind * hole[..., None]

    # 区域均值亮度对齐原图（限幅，防发暗/发脏/过曝）
    if bright_match and int(m.sum()) > 200:
        lo = _lum(crop)
        lu = _lum(out)
        k = float(lo[m].mean()) / max(1e-6, float(lu[m].mean()))
        k = float(np.clip(k, 0.65, 1.45))
        if hole is not None:
            # 只提亮纱线，孔保持绝对暗度 —— 否则对齐会把孔一起抬灰，网眼就"糊"了
            out = out * (1.0 + (k - 1.0) * (1.0 - hole))[..., None]
        else:
            out = out * k

    # 网页「明暗」：只改这块面料自己的亮度。
    #   必须放在 bright_match **之后** —— 均值对齐会把区域亮度拉回原图，
    #   放前面等于白改；而放在这里就能真正变亮/变暗。
    #   有 alpha 孔洞时只提纱线（孔里看到的是鞋内侧，不该跟着亮）。
    gk = float(gain if gain is not None else 1.0)
    if abs(gk - 1.0) > 0.003:
        gk = float(np.clip(gk, 0.0, 3.0))
        if hole is not None:
            out = out + out * (1.0 - hole[..., None]) * (gk - 1.0)
        else:
            out = out * gk

    # 前端「透明度」滑杆：<1 时与选区内原图像素混合（等价 canvas 的 globalAlpha），
    # 这样调低透明度=面料半透、原鞋面透出来，和画布预览同一个意思
    if opacity < 0.999:
        op = float(np.clip(opacity, 0.0, 1.0))
        out = np.where(m[..., None], out * op + crop * (1.0 - op), out)

    return np.clip(out, 0, 255)


def _paste(base_arr: np.ndarray, out_crop: np.ndarray, bbox, mask: np.ndarray,
           feather: float = 1.6) -> np.ndarray:
    """把合成结果贴回整图：mask 外 100% 原图，边缘 feather 羽化。"""
    bx0, by0, bx1, by1 = bbox
    full = base_arr.astype(np.float32).copy()
    a = np.asarray(_to_pil(mask * 255.0, "L").filter(ImageFilter.GaussianBlur(feather)),
                   dtype=np.float32) / 255.0
    a = np.clip(a, 0, 1)[..., None]
    reg = full[by0:by1, bx0:bx1]
    full[by0:by1, bx0:bx1] = reg * (1 - a) + out_crop * a
    return np.clip(full, 0, 255)


# ============================================================
#  对外接口
# ============================================================
def _pf_crop(pf: dict, size: tuple, box: tuple) -> dict:
    """位置场图先缩到当前图像尺寸、再切到裁块。render_groups 会按输出倍率放大，
    2K 下位置场还是原图尺寸，不缩放就会错位。"""
    H, W = size
    x0, y0, x1, y1 = box
    out = {}
    for k, v in pf.items():
        if not isinstance(v, np.ndarray):
            out[k] = v
            continue
        if v.shape != (H, W):
            v = np.asarray(Image.fromarray(np.asarray(v, np.float32), "F")
                           .resize((W, H), Image.BILINEAR), np.float32)
        out[k] = v[y0:y1, x0:x1]
    return out


def render(base_img: Image.Image, polys=None, maps_dir: str | None = None, *,
           mask: np.ndarray | None = None,
           occl: np.ndarray | None = None,
           tile: int | None = None,
           scale: float | None = None,
           fab_short: int | None = None,
           ox: float | None = None, oy: float | None = None,
           rot: float = 0.0, opacity: float = 1.0, bright: float | None = None,
           mode: str = "repeat",
           reimpose: float | None = None,
           nmix: float | None = None,
           tongue=False,
           feather: float = 1.6,
           out_size: int | None = None,
           pack: str | None = None,
           use_alpha: bool | None = None,
           hole_gain: float | None = None,
           bright_match: bool | None = None,
           profile: dict | None = None,
           part: dict | None = None,
           pfield: dict | None = None,
           return_meta: bool = False):
    """
    把材质包贴到选区上，返回整图（区域外 100% 原图）。

    base_img   原图（RGB）
    polys      多边形列表 [[(x,y),...], ...]（原图坐标）
    maps_dir   材质包目录或包名；None 用默认包
    mask       也可直接给 bool 掩码（原图尺寸），与 polys 取并集
    occl       遮挡结构掩码（鞋带/扣件/内衬），会从选区里挖掉
    tile       平铺周期 px（**原图坐标**，内部按输出倍率换算）；None 时看 scale / 包的 default_tile
    scale      前端「缩放」：面料图相对原始像素的倍数；平铺周期 = fab_short × scale
    fab_short  面料图短边像素（用来把 scale 换成周期）；不给就退回 tile / default_tile
    ox, oy     图案锚点（原图坐标，前端图案的图层原点）→ 决定平铺相位；None 从头铺
    rot        图案旋转角度（顺时针，与前端 canvas / render_local 同向）
    opacity    图案不透明度（前端「透明度」滑杆已下线，保留参数供脚本用）
    bright     网页「明暗」：面料自身的亮度系数（1=原色、<1 压暗、>1 提亮）。
               它只乘面料表面，不会让原鞋面透出来（那不是透明度）。
    mode       repeat=循环平铺（四方连续，接缝不出断线）/ single=单图，只放一张
    out_size   输出长边；None 保持原图尺寸（调用方要 2K 就传 2048）
    tongue     兼容参数：bool 掩码（与选区取并集）或 None/bool（无掩码时无效）
    use_alpha  None=有 alpha.png 就用；False 强制不用
    return_meta 返回 (img, meta)
    """
    if not isinstance(base_img, Image.Image):
        raise TypeError("base_img 必须是 PIL.Image")
    base = base_img.convert("RGB")
    W0, H0 = base.size

    # 输出倍率
    s = 1.0
    if out_size:
        s = float(out_size) / float(max(W0, H0))
        s = max(0.25, min(4.0, s))
    W, H = int(round(W0 * s)), int(round(H0 * s))
    work = base.resize((W, H), Image.LANCZOS) if s != 1.0 else base
    base_arr = np.asarray(work).astype(np.float32)

    # ---- 选区 ----
    m_full = np.zeros((H, W), bool)
    if polys:
        sp = [[(float(x) * s, float(y) * s) for (x, y) in p] for p in polys]
        m_full |= _rl._rasterize(sp, W, H)
    if mask is not None:
        mk = np.asarray(mask)
        if mk.shape != (H, W):
            mk = np.asarray(_to_pil(mk.astype(np.float32) * 255.0, "L")
                            .resize((W, H), Image.NEAREST)) > 127
        m_full |= mk.astype(bool)
    if tongue is not None and not isinstance(tongue, (bool, int)):
        tk = np.asarray(tongue)
        if tk.shape != (H, W):
            tk = np.asarray(_to_pil(tk.astype(np.float32) * 255.0, "L")
                            .resize((W, H), Image.NEAREST)) > 127
        m_full |= tk.astype(bool)
    if not m_full.any():
        raise ValueError("选区为空：polys / mask 至少给一个")

    # 遮挡结构必须从选区里挖掉（面料永远压不到鞋带/扣件上）
    if occl is not None:
        oc = np.asarray(occl)
        if oc.shape != (H, W):
            oc = np.asarray(_to_pil(oc.astype(np.float32) * 255.0, "L")
                            .resize((W, H), Image.NEAREST)) > 127
        m_full &= ~oc.astype(bool)

    maps = load_maps(maps_dir or pack)
    # 包级渲染参数（pack.json 的 render 段）：开了 alpha 的包必须调低 reimpose，
    # 否则原图原来的孔点阵会被重新压回去，和新孔互相打架，看起来"发毛"。
    ov = (maps.get("meta") or {}).get("render") or {}
    # 平铺周期的取法（都按**原图坐标**，最后随输出倍率 s 一起放大）：
    #   1) 显式 tile 最优先（调用方已经算好）
    #   2) 前端「缩放」滑杆：周期 = 面料图短边 × scale，与画布预览同一条公式
    #   3) 兜底才用材质包自己调好的 default_tile
    t_src = tile
    if t_src is None and scale and fab_short:
        t_src = float(fab_short) * float(scale)
    if not t_src:
        t_src = ov.get("tile") or (maps.get("meta") or {}).get("default_tile") or 320
    t = max(8, int(round(float(t_src) * s)))
    if reimpose is None:
        reimpose = float(ov.get("reimpose", 0.85))
    if nmix is None:
        nmix = float(ov.get("nmix", 0.75))
    if hole_gain is None:
        hole_gain = float(ov.get("hole_gain", 1.0))
    if bright_match is None:
        bright_match = bool(ov.get("bright_match", True))
    if use_alpha is None:
        use_alpha = maps.get("alpha") is not None

    # 网页「明暗」：面料自身亮度系数（1=原色）。结构褶皱固定取原图低频，不跟着它变。
    gk = 1.0 if bright is None else float(bright)
    gk = max(0.0, min(3.0, gk))

    # 单图模式：只在锚点处贴一张，选区内其余位置保留原图（不铺满）
    if str(mode).lower() == "single":
        if ox is None or oy is None:
            sys.stderr.write("  [PBR] 单图模式缺图案锚点，退回循环平铺\n")
        else:
            sub = np.zeros_like(m_full)
            rx = int(round(float(ox) * s))
            ry = int(round(float(oy) * s))
            rx0, ry0 = max(0, rx), max(0, ry)
            rx1, ry1 = min(W, rx + t), min(H, ry + t)
            if rx1 > rx0 and ry1 > ry0:
                sub[ry0:ry1, rx0:rx1] = True
                m_full = m_full & sub
            if not m_full.any():
                return (base_img if not return_meta else
                        (base_img, {"pack": os.path.basename(pack_dir(maps_dir or pack)),
                                    "mode": "single", "px": 0}))

    x0, y0, x1, y1 = _rl._bbox_of(m_full)
    crop = base_arr[y0:y1, x0:x1]
    m = m_full[y0:y1, x0:x1]

    # 图案相位：锚点 (ox,oy) 处是图案左上角，选区裁块从 (x0,y0) 开始 →
    # 相对位移就是平铺相位（_tile 内部再对 t 取模）
    if ox is not None and oy is not None:
        phx = int(round(x0 - float(ox) * s))
        phy = int(round(y0 - float(oy) * s))
    else:
        phx = phy = 0

    out = pbr_render_region(crop, m, maps, t, nmix=nmix,
                            reimpose_amt=reimpose, use_alpha=use_alpha,
                            hole_gain=hole_gain, bright_match=bright_match,
                            rot=float(rot or 0.0), phase=(phx, phy),
                            opacity=float(1.0 if opacity is None else opacity),
                            gain=gk,
                            # 遮挡结构裁到同一 bbox：鞋带位置不再铺面料
                            occl_crop=(np.asarray(occl).astype(bool)[y0:y1, x0:x1]
                                       if occl is not None else None))
    full = _paste(base_arr, out, (x0, y0, x1, y1), m, feather=feather)
    img = Image.fromarray(full.astype(np.uint8), "RGB")

    if not return_meta:
        return img
    st = region_stats(img, m_full, y0, y1, x0, x1)
    meta = {"pack": os.path.basename(pack_dir(maps_dir or pack)),
            "tile": t, "tile_src": round(float(t_src), 1),
            "rot": float(rot or 0.0), "opacity": float(1.0 if opacity is None else opacity),
            "mode": str(mode),
            "bright": round(gk, 2), "fold": 1.15,
            "phase": [phx, phy],
            "bbox": [x0, y0, x1, y1], "size": [W, H],
            "alpha": bool(use_alpha and maps.get("alpha") is not None),
            "px": int(m_full.sum()), "reimpose": reimpose, "nmix": nmix,
            "out_size": out_size or 0, **st}
    return img, meta


def render_groups(base_img: Image.Image, groups: list, *, out_size: int | None = None,
                  tile: int | None = None, reimpose: float | None = None,
                  nmix: float | None = None, feather: float = 1.6,
                  occl: np.ndarray | None = None, pack: str | None = None,
                  return_meta: bool = False):
    """
    多组顺序合成（等价于 render_local 的循环语义：后一组基于前一组的结果）。

    groups: [{"polys": [...], "pack": "mesh_gray_2k", "tile": 320,
              "reimpose": 0.85, "nmix": 0.75, "mask": ndarray?}, ...]
    组的参数留空就用材质包 pack.json 里的 render 段，再不行才用全局默认。
    """
    cur = base_img.convert("RGB")
    # 放大只做一次：先按 out_size 把底图和选区坐标一起换到输出尺度。
    # （早先每组各自 out_size=2048 会把第一组后的图再放大一次，
    #   第二组还按原图坐标贴，结果整块贴到错误位置。）
    s = 1.0
    if out_size:
        W0, H0 = cur.size
        s = float(out_size) / float(max(W0, H0))
        s = max(0.25, min(4.0, s))
        if s != 1.0:
            cur = cur.resize((int(round(W0 * s)), int(round(H0 * s))), Image.LANCZOS)
    metas = []
    for i, g in enumerate(groups):
        polys = g.get("polys") or None
        if polys and s != 1.0:
            polys = [[(float(x) * s, float(y) * s) for (x, y) in p] for p in polys]
        if not polys and g.get("mask") is None:
            continue
        # 图案锚点同样要跟着放大 —— 否则 2K 输出时相位会偏，图案接缝对不上预览
        g_ox, g_oy = g.get("ox"), g.get("oy")
        if g_ox is not None and g_oy is not None and s != 1.0:
            g_ox, g_oy = float(g_ox) * s, float(g_oy) * s
        # 平铺周期同理：缩放在**原图坐标**里算好，再乘本函数的放大倍率。
        # （render() 这层 out_size=None，它自己的 s 恒为 1，不会重复放大）
        g_tile = g.get("tile") or tile
        if g_tile is None and g.get("scale") and g.get("fab_short"):
            g_tile = float(g["fab_short"]) * float(g["scale"])
        if g_tile and s != 1.0:
            g_tile = float(g_tile) * s
        cur, mt = render(
            cur, polys, g.get("pack") or pack,
            mask=g.get("mask"), occl=occl,
            tile=g_tile,
            scale=g.get("scale"), fab_short=g.get("fab_short"),
            ox=g_ox, oy=g_oy,
            rot=float(g.get("rot") or 0.0),
            opacity=float(1.0 if g.get("opacity") is None else g.get("opacity")),
            bright=(float(g["bright"]) if g.get("bright") is not None else 1.0),
            # 部件级的孔径开合度（部件表 open）：鞋侧孔更开、鞋头更收
            hole_gain=(float(g["hole_gain"]) if g.get("hole_gain") is not None else None),
            mode=str(g.get("mode") or "repeat"),
            reimpose=g.get("reimpose") if g.get("reimpose") is not None else reimpose,
            nmix=g.get("nmix") if g.get("nmix") is not None else nmix,
            feather=feather, out_size=None, return_meta=True,
        )
        mt["name"] = g.get("name") or f"g{i + 1}"
        metas.append(mt)
    if return_meta:
        return cur, {"groups": metas}
    return cur


# ============================================================
#  指标
# ============================================================
def region_stats(img: Image.Image, mask: np.ndarray, y0: int, y1: int,
                 x0: int, x1: int) -> dict:
    a = np.asarray(img.convert("RGB")).astype(np.float32)[y0:y1, x0:x1]
    m = mask[y0:y1, x0:x1]
    if not m.any():
        return {"mean_L": 0.0, "std_L": 0.0, "hf": 0.0}
    L = _lum(a)
    f = L - np.asarray(_to_pil(L, "L").filter(ImageFilter.GaussianBlur(1.2)),
                       dtype=np.float32)
    return {"mean_L": round(float(L[m].mean()), 1),
            "std_L": round(float(L[m].std()), 1),
            "hf": round(float(f[m].std()), 2)}


def _selftest(argv=None):
    """离线自检：web/demo.jpg + web/demo_seg.json 跑一遍，出对比图与指标。"""
    import argparse
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--shoe", default=os.path.join(HERE, "web", "demo.jpg"))
    ap.add_argument("--seg", default=os.path.join(HERE, "web", "demo_seg.json"))
    ap.add_argument("--kind", default="mesh")
    ap.add_argument("--pack", default=None)
    ap.add_argument("--tiles", default="256,320,448")
    ap.add_argument("--out", default=os.path.join(HERE, "_pbr_check"))
    ap.add_argument("--size", type=int, default=2048)
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    seg = json.load(open(a.seg, encoding="utf-8"))
    base = Image.open(a.shoe).convert("RGB")
    sc = base.width / float(seg.get("width") or base.width)
    by = {m["nameE"].lower(): m for m in seg["masks"] if m.get("nameE")}
    if a.kind not in by:
        raise SystemExit(f"seg 里没有 {a.kind}，可选 {sorted(by)}")
    polys = [[(float(p[0]) * sc, float(p[1]) * sc) for p in by[a.kind]["maskCoords"]]]

    print(f"shoe={base.size} kind={a.kind} pack={resolve_pack(pack=a.pack)} out={a.size}")
    ref = base.resize((a.size, a.size), Image.LANCZOS)
    mk = _rl._rasterize([[(x * a.size / base.width, y * a.size / base.height)
                          for (x, y) in p] for p in polys], a.size, a.size)
    x0, y0, x1, y1 = _rl._bbox_of(mk)
    print(f"region={x1 - x0}x{y1 - y0} px={int(mk.sum())}")
    print(f"{'':22s} {'mean_L':>7s} {'std_L':>7s} {'hf':>6s}")
    print(f"{'ORIGINAL':22s} " + " ".join(f"{v:7.1f}" for v in
          (region_stats(ref, mk, y0, y1, x0, x1)[k] for k in ('mean_L', 'std_L', 'hf'))))

    ims = []
    for t in [int(v) for v in a.tiles.split(",") if v.strip()]:
        t0 = time.time()
        im, mt = render(base, polys, a.pack, tile=t, out_size=a.size, return_meta=True)
        dt = time.time() - t0
        p = os.path.join(a.out, f"pbr_{a.kind}_{mt['pack']}_T{t}.jpg")
        im.save(p, quality=93)
        st = region_stats(im, mk, y0, y1, x0, x1)
        print(f"{'PBR T=' + str(t) + f' ({dt:.1f}s)':22s} "
              + " ".join(f"{st[k]:7.1f}" for k in ('mean_L', 'std_L', 'hf')))
        ims.append((f"PBR {mt['pack']} T={t}", im.crop((x0, y0, x1, y1))))

    # 对比图
    panels = [("ORIGINAL", ref.crop((x0, y0, x1, y1)))] + ims
    w, h = panels[0][1].size
    sc2 = max(1, min(2, 2400 // max(1, w)))
    canvas = Image.new("RGB", (w * sc2 * len(panels), h * sc2 + 24), (16, 16, 16))
    d = ImageDraw.Draw(canvas)
    for i, (nm, im) in enumerate(panels):
        canvas.paste(im.resize((w * sc2, h * sc2), Image.LANCZOS), (i * w * sc2, 24))
        d.text((i * w * sc2 + 8, 6), nm, fill=(255, 255, 255))
    pz = os.path.join(a.out, f"compare_{a.kind}.jpg")
    canvas.save(pz, quality=92)
    print("saved", pz, canvas.size)


if __name__ == "__main__":
    _selftest()
