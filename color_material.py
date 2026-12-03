#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
色系替换 · 材质色感预设（五类材质）+ 提示词句 + 判别器

为什么需要这个模块
------------------
「换色」不是「把色卡铺上去」。同一支色号，染在天然皮革、PU 膜、织物、毛皮、
橡胶上，是五种完全不同的颜色表现：

  * 天然皮革：染进粒面里，镜面高光仍是白色的（染料不发光），凹处积色更深更艳，
              中调还留有皮子本身的不均匀 —— 所以暗色皮看起来仍有亮脊和厚度。
  * 人造革：  更像喷了一层彩色漆，高光硬、亮、几乎纯白且不随曲率变软，
              本体均匀无斑，折痕是硬棱（暗但不掉彩度）。
  * 纺织物：  纱线染色，完全没有镜面白高光（只有一点点柔光），颜色沉进线圈谷底、
              线冠上略微提亮，凹凸自己投影 —— 所以暗色布看起来是「深的」而不是「黑的」。
  * 毛皮：    光被毛丝吃掉，高光只能是被打碎的零星闪点；毛根/簇间最深，毛尖略浅，
              明暗柔且带颗粒，永远不该出现成片光滑高光。
  * 橡胶：    半哑光着色壳，一大片柔和低强度高光顺着曲率铺开，并被本体颜色微微染色，
              本体均匀无方向性，边缘圆角带接触阴影。

一套数值预设同时供三处使用，保证「提示词 / 约束 / 渲染」不会各说一套：
  1) 提示词：response_text() 把上面的物理规律写成模型可执行的句子；
  2) 约束：  flat_* 阈值用于判断 AI 是否把材质平涂了（见 color_render.guard）；
  3) 渲染：  color_render 直接用 preset 做物理换色（albedo × 光照 + 镜面）。

数值口径：2048px 画面下的像素 / 比例；调用方按 min(W,H)/2048 缩放。
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# 五大类色感预设
#
# preset 字段（全部是物理量，不是形容词）：
#   gamma        光影对比。>1 压暗暗部（皮/橡胶更硬），<1 提亮暗部（毛/布更柔）
#   spec_keep    镜面高光保留比例。高光是光源反射，不吃染料 —— 越亮越像真材质
#   spec_tight   高光尺度(px)。小=锐利镜面（革），大=宽柔高光（橡胶）
#   spec_gain    高光强度
#   spec_tint    高光被本体色染色的比例（0=纯白高光，橡胶要一点）
#   sheen        曲面宽反光。暗色下「看得出立体」主要靠它，不是靠细节
#   shadow_sat   暗部加饱和（染料在凹处积存）
#   high_sat     亮部去饱和（受光处染料被冲淡）
#   warm         暗部 b* 偏移（负=阴影偏冷，正=偏暖）
#   relief       微浮雕重打光强度（用原图梯度当法线）
#   edge_ao      内缘接触阴影宽度(px)，做出厚度
#   chroma_scat  色度散射半径(px)，模拟次表面/绒毛的柔化
#   strand       丝状噪声强度（只有毛皮用）
#   flat_grad    判定「被平涂」的梯度能量下限（相对原图比例）
#   flat_spec    判定「高光被抹掉」的镜面能量下限（相对原图比例）
# ---------------------------------------------------------------------------
COLOR_CLASSES = {
    "natural_leather": {
        "label_cn": "天然皮革",
        "en": "natural hide leather",
        "types": ("leather", "suede", "patent"),
        "words": ("dyed through a natural hide grain: the specular highlight stays WHITE and "
                  "tight and runs along the convex panels, while the dye reads deeper and more "
                  "saturated inside creases, stitch grooves and panel seams; the hide keeps a "
                  "slight tonal unevenness across its surface instead of one dead flat colour"),
        "rule": ("It must look like dyed hide, not painted plastic: a bright near-white "
                 "highlight band on every convex panel, a clean dark crease line in every fold, "
                 "and a visible tonal gradient from the lit side into the shadow — the new "
                 "colour must get darker AND stay saturated where the leather turns away."),
        "short": ("white tight highlight along the convex panels; dye deeper AND more saturated in every crease, stitch groove and seam; slight tonal unevenness across the hide"),
        "preset": {"gamma": 1.10, "spec_keep": 0.85, "spec_tight": 1.6, "spec_gain": 0.62,
                   "spec_tint": 0.10, "sheen": 0.35, "shadow_sat": 0.55, "high_sat": 0.45,
                   "warm": -1.2, "relief": 0.55, "edge_ao": 6, "chroma_scat": 1.5,
                   "strand": 0.0, "flat_grad": 0.55, "flat_spec": 0.45},
        "sub": {
            # 漆皮/镜面：高光更狠更锐，几乎没有漫反射
            "patent": {"spec_keep": 1.25, "spec_tight": 1.0, "spec_gain": 0.76,
                       "sheen": 0.55, "gamma": 1.18, "shadow_sat": 0.35},
            # 麂皮/磨砂：完全哑光，靠绒毛颗粒吃光
            "suede": {"spec_keep": 0.05, "spec_gain": 0.06, "sheen": 0.02,
                      "relief": 0.95, "gamma": 0.92, "shadow_sat": 0.70,
                      "chroma_scat": 2.4},
        },
    },
    "synthetic_leather": {
        "label_cn": "人造革",
        "en": "PU/PVC synthetic leather",
        "types": ("pu",),
        "words": ("a pigmented PU/PVC film: a hard, bright, almost white specular streak that "
                  "stays crisp over the curvature, a perfectly even body with no mottling, and "
                  "sharp angular creases that darken without losing chroma"),
        "rule": ("Render it as man-made: the highlight is harder, brighter and more uniform than "
                 "real hide and does not soften as the panel turns away; the body colour is dead "
                 "even; creases are sharp angular breaks, not soft folds."),
        "short": ("hard bright near-white highlight that stays crisp as the panel turns away; dead-even body; sharp angular creases that darken without losing chroma"),
        "preset": {"gamma": 1.06, "spec_keep": 1.00, "spec_tight": 1.1, "spec_gain": 0.70,
                   "spec_tint": 0.06, "sheen": 0.50, "shadow_sat": 0.35, "high_sat": 0.55,
                   "warm": -0.8, "relief": 0.40, "edge_ao": 4, "chroma_scat": 0.8,
                   "strand": 0.0, "flat_grad": 0.55, "flat_spec": 0.55},
    },
    "textile": {
        "label_cn": "纺织/织物",
        "en": "textile / woven fabric",
        "types": ("knit", "mesh", "canvas", "denim"),
        "words": ("dyed yarn: no white specular at all, only a faint soft sheen; the colour sinks "
                  "into the yarn valleys and lifts on the thread crowns, so every loop, rib and "
                  "mesh opening keeps its own tiny shadow and the fabric reads as real depth"),
        "rule": ("The relief must survive the recolour: each yarn row and each mesh opening "
                 "still casts its own small shadow, recesses read deeper and more saturated, "
                 "thread crowns slightly lighter — never a printed flat colour over a blur."),
        "short": ("no white highlight at all; colour sinks into the yarn valleys and lifts on the thread crowns; every loop and mesh opening keeps its own small shadow"),
        "preset": {"gamma": 0.96, "spec_keep": 0.22, "spec_tight": 2.6, "spec_gain": 0.22,
                   "spec_tint": 0.30, "sheen": 0.05, "shadow_sat": 0.70, "high_sat": 0.20,
                   "warm": -0.5, "relief": 0.85, "edge_ao": 8, "chroma_scat": 1.2,
                   "strand": 0.0, "flat_grad": 0.50, "flat_spec": 0.25},
    },
    "fur": {
        "label_cn": "毛皮/皮毛一体",
        "en": "fur / shearling pile",
        "types": ("fur",),
        "words": ("dyed pile: light is absorbed by the individual hairs, so the highlight exists "
                  "only as scattered, broken glints and never as a smooth patch; the colour is "
                  "darkest at the roots and between clumps and slightly lighter at the tips, with "
                  "soft grainy shading across the whole surface"),
        "rule": ("No smooth specular anywhere. The colour must live in the pile: darker and "
                 "denser where the hairs pack together, lighter on the tips that catch the light, "
                 "with a broken grainy highlight and a soft shadow where the pile meets the edge."),
        "short": ("no smooth highlight, only broken scattered glints; darkest between the clumps, lighter on the tips; soft grainy shading, never a plastic sheen"),
        "preset": {"gamma": 0.90, "spec_keep": 0.10, "spec_tight": 4.0, "spec_gain": 0.12,
                   "spec_tint": 0.35, "sheen": 0.00, "shadow_sat": 0.45, "high_sat": 0.10,
                   "warm": 0.6, "relief": 0.50, "edge_ao": 10, "chroma_scat": 2.2,
                   "strand": 0.55, "flat_grad": 0.45, "flat_spec": 0.20},
    },
    "rubber": {
        "label_cn": "橡胶/发泡",
        "en": "moulded rubber / EVA foam",
        "types": ("rubber",),
        "words": ("a semi-matte pigmented rubber shell: one broad, soft, low-intensity highlight "
                  "that saturates gently over the curvature and is slightly tinted by the body "
                  "colour, an even non-directional body, rounded edges with a soft contact shadow"),
        "rule": ("The highlight must be broad and soft — it wraps the curvature instead of "
                 "sitting on it like a stripe. The body stays even and semi-matte with no grain "
                 "and no weave, and the colour keeps its chroma in the mid-tones."),
        "short": ("one broad soft highlight that saturates over the curvature and is slightly tinted by the body; even non-directional semi-matte body; rounded edges"),
        "preset": {"gamma": 1.02, "spec_keep": 0.55, "spec_tight": 3.2, "spec_gain": 0.38,
                   "spec_tint": 0.45, "sheen": 0.55, "shadow_sat": 0.30, "high_sat": 0.30,
                   "warm": -1.5, "relief": 0.15, "edge_ao": 5, "chroma_scat": 1.6,
                   "strand": 0.0, "flat_grad": 0.55, "flat_spec": 0.40},
    },
}

# 认不出材质时的保守预设：取天然皮革与纺织之间的中间值，
# 只保证「不平涂」这一条底线，不硬套任何一类。
DEFAULT_CLASS = "natural_leather"

CLASS_ORDER = ("natural_leather", "synthetic_leather", "textile", "fur", "rubber")


def class_of_type(mtype: str | None) -> str | None:
    """细分类 → 五大类。未知返回 None。"""
    if not mtype:
        return None
    for k, v in COLOR_CLASSES.items():
        if mtype in v["types"]:
            return k
    return None


def sub_of_type(mtype: str | None) -> str | None:
    """细分类在类内的特化键（patent / suede），没有就 None。"""
    for k, v in COLOR_CLASSES.items():
        if mtype in (v.get("sub") or {}):
            return mtype
    return None


def preset_for(mtype: str | None = None, cls: str | None = None,
               scale: float = 1.0) -> dict:
    """取该材质（或大类）的色感预设，已按图幅缩放像素类参数。

    scale = min(W,H)/2048，让 6px 的接触阴影在 800px 图上变成 2px 而不是 0。
    """
    key = cls or class_of_type(mtype) or DEFAULT_CLASS
    base = dict(COLOR_CLASSES[key]["preset"])
    sub = sub_of_type(mtype)
    if sub:
        base.update(COLOR_CLASSES[key]["sub"][sub])
    s = float(scale)
    for k in ("spec_tight", "edge_ao", "chroma_scat"):
        if k in base:
            base[k] = max(0.0, float(base[k]) * (s if s > 0 else 1.0))
    base["class"] = key
    base["class_cn"] = COLOR_CLASSES[key]["label_cn"]
    base["sub"] = sub or ""
    return base


def response_text(mtype: str | None = None, cls: str | None = None) -> str:
    """给模型的「这一类材质换色后应该长什么样」的一句话。

    只写物理规律（高光怎么走、暗部怎么变、颜色沉在哪里），不写形容词堆砌 ——
    模型对「specular stays white」的执行率远高于「realistic premium look」。
    """
    key = cls or class_of_type(mtype) or DEFAULT_CLASS
    c = COLOR_CLASSES[key]
    txt = c["words"] + ". " + c["rule"]
    sub = sub_of_type(mtype)
    if sub == "patent":
        txt += (" Because this is a patent/mirror finish, the reflection is nearly a window: "
                "tight bright core, hard dark break between reflections, almost no diffuse.")
    elif sub == "suede":
        txt += (" Because this is suede/nubuck, the surface is fully matte: light is absorbed "
                "into the nap, there is no white highlight at all, only soft shading.")
    return txt


def short_response(mtype: str | None = None, cls: str | None = None) -> str:
    """施工单用的紧凑版（一句话）。主提示词已经有材质总表，这里只补该组的具体表现，
    两份都写全文会让提示词超长（实测 >8000 字符模型会画两只鞋）。"""
    key = cls or class_of_type(mtype) or DEFAULT_CLASS
    sub = sub_of_type(mtype)
    txt = COLOR_CLASSES[key]["short"]
    if sub == "patent":
        txt = ("patent / mirror finish: near-window reflection with a hard bright core and "
               "almost no diffuse; " + txt)
    elif sub == "suede":
        txt = ("suede / nubuck: fully matte, light absorbed into the nap, no white highlight "
               "at all; " + txt)
    return f"{COLOR_CLASSES[key]['label_cn']} / {COLOR_CLASSES[key]['en']} — {txt}"


# ---------------------------------------------------------------------------
# 部件名 / 分类名 → 材质大类
#
# 色系替换拿到的「面料」就是鞋上原来那块，没有面料库标签，只有用户/分割给的部件名。
# 部件名是最强信号（中底一定是橡胶/发泡，网布一定是织物），所以排第一。
# ---------------------------------------------------------------------------
REGION_HINTS = [
    (("中底", "大底", "外底", "鞋底", "橡胶", "发泡", "eva", "phylon", "tpu", "outsole",
      "midsole", "rubber", "sole"), "rubber"),
    (("人造革", "合成革", "超纤", "微纤", "pu", "pvc", "synthetic", "faux"), "synthetic_leather"),
    (("毛皮", "皮毛一体", "绒毛", "长毛", "短毛", "剪绒", "摇粒绒", "fur", "shearling",
      "pile"), "fur"),
    (("网布", "网眼", "网纱", "飞织", "三明治", "内衬", "里布", "鞋垫", "鞋带", "织带",
      "帆布", "针织", "牛仔", "斜纹", "布", "mesh", "knit", "textile", "canvas",
      "lining", "lace"), "textile"),
    (("皮革", "真皮", "头层", "牛皮", "羊皮", "猪皮", "麂皮", "翻毛", "绒面", "漆皮",
      "亮面", "油蜡", "leather", "suede", "patent", "hide"), "natural_leather"),
]

# 细分类提示：同一个大类里，名字带这些词就要走类内特化
SUB_HINTS = [
    (("漆皮", "亮面", "镜面", "patent", "gloss"), "patent"),
    (("麂皮", "磨砂", "翻毛", "绒面", "suede", "nubuck"), "suede"),
    (("人造革", "pu", "pvc", "超纤", "synthetic"), "pu"),
    (("网布", "网眼", "飞织", "mesh"), "mesh"),
    (("针织", "帆布", "knit", "canvas"), "knit"),
]


def type_from_region(name: str = "") -> str | None:
    """部件名 → 细分类（给 fabric_material 的预设体系用）。"""
    txt = (name or "").lower()
    if not txt:
        return None
    for keys, t in SUB_HINTS:
        for k in keys:
            if k in txt:
                return t
    for keys, cls in REGION_HINTS:
        for k in keys:
            if k in txt:
                return COLOR_CLASSES[cls]["types"][0]
    return None


def class_from_region(name: str = "") -> str | None:
    txt = (name or "").lower()
    if not txt:
        return None
    for keys, cls in REGION_HINTS:
        for k in keys:
            if k in txt:
                return cls
    return None


def classify_patch(patch_rgb, name: str = "") -> tuple[str, str, str]:
    """判这一块「原鞋表面」属于哪一类材质。

    参数
      patch_rgb：原图该选区的像素 (N,3) uint8 或一张 PIL 裁片
      name     ：部件名（用户命名 / 分割名），最强信号

    返回 (class, subtype_type, source)，source ∈ {"name","physics","default"}。
    """
    cls = class_from_region(name)
    sub = type_from_region(name) or ""
    if cls:
        # 名字说「皮革」但其实是漆皮/麂皮：仍归天然皮革，类内特化交给 sub 决定
        st = sub if (sub and class_of_type(sub) == cls) else ""
        return cls, st, "name"

    try:
        import fabric_material as _fm
        a = patch_rgb
        if not isinstance(a, np.ndarray):
            a = np.asarray(a.convert("RGB"))          # PIL
        a = np.asarray(a)
        if a.ndim == 3 and a.shape[0] * a.shape[1] > 240 * 240:
            from PIL import Image as _Im
            a = np.asarray(_Im.fromarray(a.astype(np.uint8)).resize((200, 200)))
        if a.ndim == 3:
            a = a.reshape(-1, 3)
        if a.shape[0] < 64:
            return DEFAULT_CLASS, "", "default"
        from PIL import Image as _Im
        grid = a.reshape(-1, 1, 3).astype(np.uint8)
        p = _fm.measure_physics(_Im.fromarray(grid))
    except Exception:                                          # noqa: BLE001
        return DEFAULT_CLASS, "", "default"

    sheen, holes, grain = p["sheen"], p["holes"], p["grain"]
    # 先认最不会错的两种：镂空 → 织物；强镜面 + 极细颗粒 → 亮面革
    if holes >= 0.45:
        return "textile", "mesh", "physics"
    if sheen >= 0.55 and grain < 0.30:
        return "synthetic_leather", "pu", "physics"
    if sheen >= 0.28 and grain < 0.22:
        return "natural_leather", "leather", "physics"
    if grain >= 0.30 and sheen < 0.22:
        # 有颗粒又没高光：布或麂皮。麂皮无法从像素上稳定区分，按织物处理更安全
        # （织物的高光更弱，误判成麂皮会让皮革区域变成一片哑光死色）。
        return "textile", "knit", "physics"
    return DEFAULT_CLASS, "leather", "default"
