#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
面料材质识别 + 物理画像 + 换材转换要点。

设计原则（2026-11-20 实测标定后确定）：
  * 不强行"猜种类"。纯 numpy/PIL 数像素，能稳定测准的只有**物理量**（镂空感、
    光泽、颗粒、明暗起伏、颜色纯度）。"这是网布还是压纹皮"本质是语义判断，
    像素统计上可以长得一模一样 —— 所以种类只是**辅助标签 + 置信度**，拿不准就是
    unknown。
  * 三层兜底：
      第 1 层：物理量（永远输出，这是写 prompt 的主料）
      第 2 层：种类标签（只在特征明显时给，带 confidence，不硬判）
      第 3 层：未知/新材料 → 只写实测物理事实，让模型照物理量画，不照标签猜。
  * 只覆盖鞋子场景。所有描述词按鞋材（鞋面/中底/内衬）写。

本模块无任何第三方依赖，只用 numpy + PIL。
"""
from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


# ---------------------------------------------------------------------------
# 材质物理档案：每类一套「给模型的英文描述词」。
# 这里只放"稳定、不会误伤"的材质语义；拿不准的不要硬塞。
# ---------------------------------------------------------------------------
MATERIAL_PHYSICS = {
    # 实心、连续、有光泽变化的皮革
    # 关键物理：硬挺 → 高光锐利且沿面曲率拉伸；有皮纹 → 高光里仍看得到细纹；
    # 凹陷/拼缝处必须有清晰暗部，否则就是"塑料片"而不是"皮"。
    "leather": {
        "label_cn": "皮革",
        "words": ("firm stiff leather holding its own shape, taut and dimensionally stable, "
                  "strong semi-mirror specular highlights that follow the panel curvature and "
                  "stretch into elongated sheen bands over convex areas, fine natural grain "
                  "still visible inside the highlight, deep clean shadow in creases and along "
                  "panel seams, crisp hard edge where the panel ends"),
        "holes": 0.0, "sheen": 0.5, "grain": 0.3, "rigidity": 0.85, "transparency": 0.0,
    },
    # 亮面 / 漆皮 / 缎面：强高光、镜面感
    "patent": {
        "label_cn": "亮面/漆皮/缎面",
        "words": ("mirror-gloss lacquered surface with tight sharp window-like reflections and "
                  "a hard specular core, almost no diffuse response, stiff shell-like rigidity, "
                  "crisp mirror-bright highlights sliding along the curvature"),
        "holes": 0.0, "sheen": 0.95, "grain": 0.05, "rigidity": 0.8, "transparency": 0.0,
    },
    # 麂皮 / 磨砂：细密绒毛、无高光
    "suede": {
        "label_cn": "麂皮/磨砂",
        "words": ("soft napped suede with fine short velvety fuzz, completely matte with no "
                  "specular highlight at all, light absorbed into the nap, soft gradual shading, "
                  "slightly fuzzy edge"),
        "holes": 0.0, "sheen": 0.05, "grain": 0.6, "rigidity": 0.5, "transparency": 0.0,
    },
    # 网布 / 飞织 / 三明治网：规则镂空、低支撑、软光影、透底
    "mesh": {
        "label_cn": "网布/镂空",
        "words": ("open mesh with a regular grid of real through-holes (each hole is a "
                  "dark opening you can see INTO, revealing the darker lining/void behind, "
                  "NOT a printed dot or a woven surface). Low structural support, soft "
                  "diffuse light with no mirror gloss, surface sits soft and slightly "
                  "relaxed, holes stay visible across the whole panel"),
        "holes": 0.8, "sheen": 0.1, "grain": 0.5, "rigidity": 0.25, "transparency": 0.6,
    },
    # 皮草 / 毛皮：表层是绒针，有方向性、几乎无高光
    # 关键物理：绒毛不规律（长短/方向/成簇不一致）、有厚度（毛丛之间是深暗的缝）、
    # 反光被毛丝打散（不该出现成片镜面高光）、轮廓边缘有飞毛伸出本体。
    "fur": {
        "label_cn": "皮草/毛皮",
        "words": ("thick dense fur pile with real volume and weight sitting proud of the "
                  "surface, individual hairs of irregular length and direction, clumped strands "
                  "with deep shadow in the gaps between them, almost no specular (any highlight "
                  "is broken up and scattered by the individual hairs, never a smooth mirror "
                  "patch), and a ragged flyaway silhouette where loose hairs extend a few pixels "
                  "past the panel edge"),
        "holes": 0.0, "sheen": 0.08, "grain": 0.85, "rigidity": 0.2, "transparency": 0.0,
    },
    # 针织 / 帆布：织物、无镂空、哑光偏柔
    # 关键物理：立体肌理 → 线圈/罗纹有实际起伏，顶峰受光、谷底落影（凹凸必须看得见）。
    "knit": {
        "label_cn": "针织/帆布",
        "words": ("knitted fabric with pronounced three-dimensional relief: raised yarn loops "
                  "and ribs lit on their crests and dropping into shadow in the valleys, an "
                  "embossed bumpy surface whose depth is visible at a glance, matte yarn with "
                  "only a faint soft sheen, stitches that follow the curvature and compress "
                  "where the upper flexes"),
        "holes": 0.0, "sheen": 0.08, "grain": 0.5, "rigidity": 0.35, "transparency": 0.05,
    },
    # 人造革：比真皮更"规整、更亮、更假"—— 均匀压纹 + 硬高光 + 尖角折痕
    "pu": {
        "label_cn": "人造革",
        "words": ("synthetic PU/PVC leather: perfectly even repeated emboss, harder and flatter "
                  "specular than real hide, sharper angular creases, faint plastic sheen, "
                  "completely uniform color"),
        "holes": 0.0, "sheen": 0.6, "grain": 0.35, "rigidity": 0.75, "transparency": 0.0,
    },
    # 橡胶：光滑半哑光壳，高光是大片柔和的（不是皮革那种细亮带）
    "rubber": {
        "label_cn": "橡胶",
        "words": ("moulded rubber: a smooth semi-matte shell with a broad soft highlight that "
                  "wraps the curvature, no weave, no grain, no pores, thick slightly rounded "
                  "panel edges"),
        "holes": 0.0, "sheen": 0.55, "grain": 0.02, "rigidity": 0.7, "transparency": 0.0,
    },
}


# ---------------------------------------------------------------------------
# 每种材质「必须被画出来」的物理特征（一句祈使句，拼在材质描述后面）。
# 这是从用户反馈倒推出来的硬约束：模型默认会把所有面料都画成"平涂色块"，
# 毛绒不毛、皮革不亮、针织不凸 —— 必须逐条点名，否则等于没提。
# ---------------------------------------------------------------------------
RENDER_RULES = {
    "fur": ("It must look thick and heavy: no broad smooth specular highlight anywhere "
            "(highlights are broken up by individual hairs), strand length and lay direction "
            "irregular and clumped, with a few loose hairs crossing the panel edge."),
    "leather": ("It must look stiff and glossy: one continuous sharp highlight band running "
                "along each convex panel, a clean dark shadow in every crease and seam, "
                "never a flat matte fill."),
    "patent": ("It must read as a hard reflective shell: tight window-like reflections with a "
               "bright specular core, deep dark areas between them."),
    "suede": ("It must read fully matte: no white highlight at all, light absorbed into the "
              "nap, soft shading only."),
    "knit": ("Its relief must be physically visible: every yarn row casts a small shadow on the "
             "row below so the surface reads as raised bumps with real depth, not as a printed "
             "flat grid."),
    "mesh": ("Every hole must read as an opening you can see into, not a printed dot."),
    "pu": ("It must read as man-made: a perfectly even embossed repeat, a hard bright "
           "highlight that does not soften with the curvature, sharper angular creases than "
           "real hide, and uniform color with no natural variation."),
    "rubber": ("It must read as a moulded rubber shell: a broad soft saturating highlight "
               "that wraps the curvature, a semi-matte body with no weave or grain, thick "
               "slightly rounded panel edges, and no fabric texture at all."),
}


# ---------------------------------------------------------------------------
# 五大材质类别（业务口径）：天然皮革 / 人造革 / 纺织织物 / 毛皮皮毛一体 / 橡胶
#
# 分工：
#   words  —— 写进 prompt 的"这是什么材质"（给模型的语义描述）
#   rule   —— 写进 prompt 的硬约束（模型默认会把一切面料画成平涂色块）
#   preset —— 出图后本地后处理的数值预设（高光强度/浮雕幅度/毛丝/飞毛…），
#             同一类材质共用一套，避免"同一个毛绒有时亮有时哑"。
# 细分类（leather/suede/patent/pu/knit/mesh/fur/rubber）只作为类内微调。
# ---------------------------------------------------------------------------
MATERIAL_CLASSES = {
    "natural_leather": {
        "label_cn": "天然皮革",
        "en": "natural hide leather",
        "types": ("leather", "suede", "patent"),
        "words": ("natural hide: a tight irregular grain over dense fiber, semi-mirror "
                  "specular that follows the panel curvature, gentle color variation across the "
                  "hide, soft rounded creases, edges that thin out slightly"),
        "rule": ("Render it as real hide: highlight bands run along the convex panels, every "
                 "crease and seam carries a clean shadow, grain density varies slightly across "
                 "the panel instead of tiling evenly, and the surface stays stiff — it must not "
                 "drape or wrinkle like cloth."),
        "preset": {"spec": 44, "gloss": 0.95, "band": (16.0, 60.0), "fine": 0.14,
                   "shadow": 0.35, "warp": (0.22, 0.10, 0.14), "mirror": True},
    },
    "synthetic_leather": {
        "label_cn": "人造革",
        "en": "synthetic leather",
        "types": ("pu",),
        "words": ("PU/PVC film: a perfectly even repeated emboss, harder and "
                  "flatter specular than real hide, sharper angular creases, faint plastic "
                  "sheen, completely uniform color"),
        "rule": ("Render it as man-made: a glossy uniform surface with a hard bright highlight "
                 "that stays crisp over the curvature, an evenly repeated emboss, and sharper "
                 "creases than real leather — cleaner, more regular, slightly plastic."),
        "preset": {"spec": 58, "gloss": 1.10, "band": (12.0, 52.0), "fine": 0.18,
                   "shadow": 0.22, "warp": (0.18, 0.08, 0.10), "mirror": True},
    },
    "textile": {
        "label_cn": "纺织/织物",
        "en": "textile / woven fabric",
        "types": ("knit", "mesh", "canvas", "denim"),
        "words": ("woven or knitted textile: real yarn construction with visible interlacing, "
                  "raised thread crowns and shadowed valleys, matte yarn with only a faint soft "
                  "sheen, drapes and compresses where the upper flexes"),
        "rule": ("Its relief must be physically visible: every yarn row casts a small shadow on "
                 "the row below, so the surface reads as raised threads with real depth — never "
                 "a printed flat grid, and never a plastic film."),
        "preset": {"relief": 36.0, "ao": 0.20, "spec_kill": 0.0, "warp": (0.28, 0.12, 0.16),
                   "mirror": True},
    },
    "fur": {
        "label_cn": "毛皮/皮毛一体",
        "en": "fur / shearling",
        "types": ("fur",),
        "words": ("fur pile with real volume and weight: individual hairs of irregular length "
                  "and lay direction, clumped strands with deep shadow between them, almost no "
                  "specular (highlights broken up by the hairs), a ragged flyaway edge"),
        "rule": ("Render it thick and heavy: no broad smooth specular anywhere, strand length "
                 "and direction irregular and clumped, a few loose hairs crossing the panel "
                 "edge, and a soft shadow where the pile meets the panel boundary. It must "
                 "never look like a printed plush pattern or a flat velvet print."),
        "preset": {"spec_kill": 0.72, "strand": 6.5, "edge_ao": 11.0, "spill": True,
                   "warp": (0.12, 0.06, 0.08), "mirror": False},
    },
    "rubber": {
        "label_cn": "橡胶",
        "en": "moulded rubber",
        "types": ("rubber",),
        "words": ("moulded rubber: a smooth semi-matte shell with a broad soft highlight that "
                  "wraps the curvature, no weave, no grain, no pores, thick slightly rounded "
                  "panel edges"),
        "rule": ("Render it as rubber: one broad soft highlight that saturates gently over the "
                 "curvature, a semi-matte body, no fabric texture and no grain at all, and "
                 "thicker rounded edges than leather."),
        "preset": {"spec": 72, "gloss": 0.50, "band": (26.0, 110.0), "fine": 0.06,
                   "shadow": 0.18, "warp": (0.0, 0.0, 0.0), "mirror": True},
    },
}


def class_of(mtype: str | None) -> str | None:
    """细分类 → 五大类。未知返回 None。"""
    if not mtype:
        return None
    for k, v in MATERIAL_CLASSES.items():
        if mtype in v["types"]:
            return k
    return None


def preset_for(mtype: str | None) -> dict:
    """该细分类所属类别的后处理预设（找不到就用天然皮革那套保守值）。"""
    cls = class_of(mtype)
    return dict(MATERIAL_CLASSES[cls]["preset"]) if cls else dict(
        MATERIAL_CLASSES["natural_leather"]["preset"])


# ---------------------------------------------------------------------------
# 物理量测量
# ---------------------------------------------------------------------------
def measure_physics(im: Image.Image) -> dict:
    """
    从一张面料图测出可稳定量化的物理量（0~1 归一化）。

    返回：
      holes        镂空/孔洞感（规则起伏 + 局部深坑的强弱）
      sheen        光泽度（高光像素占比映射）
      grain        颗粒/纹理粗糙度（高频梯度映射）
      relief       明暗起伏幅度（相对整体标准差）
      saturation   颜色饱和度
      brightness   平均亮度
    """
    a = np.asarray(im.convert("RGB")).astype(np.float32)
    L = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    mu, sd = float(L.mean()), float(L.std()) + 1e-6

    # 光泽：高光像素占比
    spec = float((L > mu + 1.8 * sd).mean())

    # 颗粒：高频梯度（像素级明暗跳变）
    gx = float(np.abs(np.diff(L, axis=1)).mean())
    gy = float(np.abs(np.diff(L, axis=0)).mean())
    grain_raw = (gx + gy) / 2

    # 镂空/孔洞感：局部起伏幅度 相对 整体标准差。
    # 用"相对"而非"绝对"：黑网布的孔洞起伏绝对值小，但占整体对比的比例高，
    # 这样它也能被识别成"有镂空"，而不是被误判成素面。
    small = Image.fromarray(L.astype(np.uint8)).resize((96, 96), Image.LANCZOS)
    Ls = np.asarray(small).astype(np.float32)
    Lb = np.asarray(small.filter(ImageFilter.GaussianBlur(9))).astype(np.float32)
    resid = np.abs(Ls - Lb)
    local_contrast = float(resid.mean())
    relief = min(1.0, local_contrast / max(sd, 6.0))

    # 饱和度（HSV 的 S 均值）
    import colorsys  # noqa: PLC0415
    r = a[..., 0] / 255.0
    g = a[..., 1] / 255.0
    b = a[..., 2] / 255.0
    mx = np.maximum(np.maximum(r, g), b)
    mn = np.minimum(np.minimum(r, g), b)
    sat = float(((mx - mn) / (mx + 1e-6)).mean())

    # 归一化映射
    sheen = min(1.0, spec / 0.10)                       # spec≈0.1 时判满
    grain_n = min(1.0, grain_raw / 40.0)                # grain≈40 时判满
    holes = min(1.0, relief / 0.55)                     # relief≈0.55 判满
    brightness = min(1.0, mu / 255.0)

    return {
        "holes": round(holes, 3),
        "sheen": round(sheen, 3),
        "grain": round(grain_n, 3),
        "relief": round(relief, 3),
        "saturation": round(sat, 3),
        "brightness": round(brightness, 3),
        # 原始值留着调试
        "_spec": round(spec, 4),
        "_grain_raw": round(grain_raw, 2),
        "_local_contrast": round(local_contrast, 2),
    }


# ---------------------------------------------------------------------------
# 种类归类（辅助标签，带置信度，不硬判）
# ---------------------------------------------------------------------------
def classify_material(im: Image.Image) -> dict:
    """
    返回 {type, confidence, physics, label_cn}。

    归类策略（保守）：
      * 只在高置信、特征明显时才给具体标签，否则 type = "unknown"。
      * 物理量永远返回，即使 unknown 也能写 prompt（这是兜底主料）。
    """
    p = measure_physics(im)

    # 用"强信号"逐条判，宁可 unknown 也不误判。
    # 关键：网布 / 印花 / 压纹在像素上是"同构的规则纹理"，靠局部起伏分不开
    # （实测 GG 印花皮、压纹皮都被误判成网布）。所以：
    #   * 网布只在「镂空感极强 + 光泽极低 + 颜色较纯(低饱和)」时判 —— 印花通常是
    #     高饱和多色，压纹通常有中等光泽，网布是低饱和单色 + 哑光。
    #   * 其余一律 unknown，交给物理描述兜底。
    t = "unknown"
    conf = 0.0
    label = "未知材质"

    if p["sheen"] >= 0.75 and p["holes"] < 0.25 and p["grain"] < 0.25:
        # 强高光 + 无镂空 + 细腻 → 亮面/漆皮/缎面
        t, conf, label = "patent", 0.85, MATERIAL_PHYSICS["patent"]["label_cn"]
    elif (p["holes"] >= 0.85 and p["sheen"] < 0.25 and p["saturation"] < 0.35):
        # 镂空感极强 + 极低光泽 + 低饱和(单色) → 网布。
        # 高饱和多色 → 更像印花，不判网布。
        t, conf, label = "mesh", 0.75, MATERIAL_PHYSICS["mesh"]["label_cn"]
    elif p["holes"] < 0.15 and p["sheen"] < 0.12 and p["grain"] >= 0.35:
        # 实心 + 极哑光 + 有明显颗粒 → 麂皮/磨砂
        t, conf, label = "suede", 0.6, MATERIAL_PHYSICS["suede"]["label_cn"]
    elif p["holes"] < 0.15 and p["grain"] < 0.18 and 0.12 <= p["sheen"] < 0.7:
        # 实心 + 细腻 + 中等光泽 → 皮革
        t, conf, label = "leather", 0.55, MATERIAL_PHYSICS["leather"]["label_cn"]
    elif p["holes"] < 0.15 and p["grain"] >= 0.18 and p["sheen"] < 0.2:
        # 实心 + 有织物颗粒 + 低光泽 → 针织/帆布
        t, conf, label = "knit", 0.5, MATERIAL_PHYSICS["knit"]["label_cn"]

    return {"type": t, "confidence": round(conf, 2), "physics": p, "label_cn": label}


# ---------------------------------------------------------------------------
# 从面料名 / 分类标签提取材质语义（比识别器更可靠，但只覆盖带语义的少数）
# ---------------------------------------------------------------------------
_NAME_HINTS = [
    (("网布", "网纱", "网眼", "三明治", "飞织", "镂空", "透气"), "mesh"),
    # 人造革必须排在「皮革」之前：名字里同时含"PU"和"革"时要判成人造革
    (("人造革", "合成革", "超纤", "微纤", "pu", "pvc", "faux leather", "microfiber",
      "vegan leather"), "pu"),
    (("橡胶", "rubber", "硫化", "生胶", "胶质"), "rubber"),
    (("麂皮", "磨砂", "翻毛", "绒面", "反绒"), "suede"),
    (("皮毛一体", "剪切绒", "剪绒", "shearling"), "fur"),
    # 2026-12-09：横条/条纹毛单独识别，避免被下一行「皮草」吞成普通 fur
    # （普通 fur 走纯色毛模板，无法表达条纹 → 模型照抄 swatch 方格）
    (("横条", "条纹", "stripe", "striped", "斑马纹", "zebra"), "fur_stripe"),
    (("皮草", "毛皮", "仿毛", "长毛", "短毛", "毛呢"), "fur"),
    (("油蜡", "漆皮", "亮面", "镜面", "反光", "珠光"), "patent"),
    (("真皮", "头层", "牛皮", "羊皮", "猪皮", "皮革", "革"), "leather"),
    # 2026-12-07 修正：帆布/牛仔此前被「布」这条宽泛规则吞成 knit，导致
    # 它们误走 2 图直连（无 mask 约束，AI 会自己编条纹、改鞋带）。
    # 细分类 canvas / denim 本就在 textile 大类里（preset 正确），只是没被识别命中，
    # 所以这里必须在 knit 之前单独列出，且「编织」类（草编/藤编）归 canvas。
    (("帆布", "canvas", "棉麻", "亚麻", "麻布", "粗布", "草编", "藤编", "编织",
      "wicker", "straw", "jute", "burlap"), "canvas"),
    (("牛仔", "denim", "丹宁"), "denim"),
    # 2026-12-09 17:48 用户：「牛仔/布纹/帆布需要与皮革隔离」。
    # 「布纹/牛津/斜纹/灯芯绒」这类平整机织物原来被下面 knit 那行的泛化「布」吞掉，
    # 于是走了针织的 2 图直连 + 针织模板（要求线圈/网孔）—— 布纹被当成针织。
    # 这里并到 canvas（已有 canvas/woven textile 的融合段，明确写 NOT a smooth leather），
    # 保持 4 图链路 + 机织物物理描述。
    (("布纹", "牛津", "斜纹", "灯芯绒", "平纹", "机织", "梭织", "麻花呢", "人字", "麻编",
      "twill", "oxford", "corduroy", "ripstop", "cordura", "chambray", "herringbone"), "canvas"),
    # 2026-12-08 修复：华夫格/威化格是针织的一种，必须在 canvas 之前匹配
    (("华夫", "威化", "waffle"), "knit"),
    (("针织", "织带", "牛津", "斜纹", "纺织", "织物", "罗纹", "毛线", "毛衣", "sweater", "knit", "rib", "布"), "knit"),
]


def type_from_name(name: str, category: str = "") -> str | None:
    """从面料显示名/分类标签猜材质类型。命中返回类型，否则 None。"""
    text = (name or "") + " " + (category or "")
    for keys, t in _NAME_HINTS:
        for k in keys:
            if k.lower() in text.lower():
                return t
    return None


# ---------------------------------------------------------------------------
# 提示词生成
# ---------------------------------------------------------------------------
def _physics_sentence(p: dict) -> str:
    """把实测物理量转成一句给模型的英文描述（无论认不认识都用）。"""
    parts = []
    if p["holes"] >= 0.6:
        parts.append("has a pronounced open/holey structure with regular perforations")
    elif p["holes"] >= 0.3:
        parts.append("has a light perforated/embossed relief")
    else:
        parts.append("has a solid continuous surface (no holes)")

    if p["sheen"] >= 0.6:
        parts.append("strong glossy highlights")
    elif p["sheen"] >= 0.25:
        parts.append("moderate sheen")
    else:
        parts.append("matte, non-reflective finish")

    if p["grain"] >= 0.5:
        parts.append("coarse visible grain/texture")
    elif p["grain"] >= 0.2:
        parts.append("fine visible texture")
    else:
        parts.append("very smooth surface")

    return "; ".join(parts)


# 短毛 / 剪绒：名字或分类里出现这些词时，fur 的默认描述（"directional individual
# hairs / fuzzy silhouette"）会把模型引向长毛皮草。实测用户选「米白短毛」却出
# 长毛，根因就在这句。这里给短毛单独一版措辞：强调绒面短、密、平整、边界干净。
SHORT_PILE_HINTS = ("短毛", "短绒", "剪绒", "平绒", "割绒", "羊羔毛", "仿羊羔",
                    "sherpa", "shearling", "suede", "麂皮", "密绒", "毛绒布",
                    "short pile", "short-pile", "short hair", "cropped",
                    "velour", "velvet")
SHORT_PILE_WORDS = ("very short dense evenly cropped pile with real thickness — the nap has "
                    "body and casts soft shadow on itself, it is NOT a flat printed surface; "
                    "individual hairs short with slightly irregular lay direction, NO long "
                    "shaggy strands; only faint scattered highlights broken up by the hairs "
                    "(never a smooth mirror patch); the boundary is a soft fuzzy edge, not a "
                    "hard cut line")


def is_short_pile(name: str = "", category: str = "") -> bool:
    txt = f"{name or ''} {category or ''}".lower()
    return any(h in txt for h in SHORT_PILE_HINTS)


def describe_material(im: Image.Image, role: str = "target", name: str = "",
                      category: str = "", user_type: str | None = None) -> dict:
    """
    给一块面料图产出「写进 prompt 的材质描述」。

    role:
      "target" —— 目标面料（要换上去的）
      "source" —— 原材质（鞋上原来被替换的那块）
    区别只在措辞（source 用过去时描述"原来的实心皮革"）。

    走 resolve_material 三源融合（user_type > 名字语义 > 识别器），
    确保名字里带"网布"的面料能稳定命中 mesh，而不是退化到物理兜底。
    """
    r = resolve_material(im, name=name, category=category, user_type=user_type)
    p = r["physics"]
    phy = _physics_sentence(p)

    if r["type"] != "unknown":
        short_pile = (r["type"] == "fur" and is_short_pile(name, category))
        words = MATERIAL_PHYSICS[r["type"]]["words"]
        # 短毛覆盖：fur 默认写的是长毛皮草，名字/分类带「短毛」时改用短绒措辞。
        # 只换文案，不改 r["type"]（PBR 白名单、TYPE_TO_CATEGORY 全部不受影响）。
        if short_pile:
            words = SHORT_PILE_WORDS
        # 大类身份：先说清"这是五大类里的哪一类"，模型才会用对的物理规律画
        # （皮要硬、毛要哑、针织要凸、橡胶要柔高光）。
        cls = class_of(r["type"])
        cdef = MATERIAL_CLASSES.get(cls) if cls else None
        # 大类内的细化标签（斜纹皮/S绒面/漆面/网眼…），用来区分同一类里的不同面
        tag = {
            "leather": "smooth grain finish", "patent": "patent mirror finish",
            "suede": "suede nap", "mesh": "open mesh", "knit": "knit",
            "fur": "long pile" if not short_pile else "short cropped pile",
            "pu": "PU/PVC", "rubber": "",
        }.get(r["type"], r["type"])
        if cdef:
            head = f"{cdef['en']} ({tag})" if tag else cdef["en"]
            # 大类措辞与细分类措辞高度重合时只用一份，避免 prompt 里同义重复。
            if r["type"] in ("leather", "knit", "pu", "rubber", "fur") and not short_pile:
                words = cdef["words"]
        else:
            head = tag
        if role == "source":
            text = (f"The original material is {head} ({words}). Measured surface: {phy}.")
        else:
            text = (f"The target material is {head}: {words}. Measured surface: {phy}.")
            # 目标材质才追加硬约束：模型默认把一切面料画成平涂色块，
            # 必须按大类逐条点名（毛要厚重不反光 / 皮要硬挺有高光 / 针织要凸 / 橡胶要柔高光）。
            rules = []
            if cdef:
                rules.append(cdef["rule"])
            # 只有「大类规则说不清的特殊面」才追加细分类规则（漆面/绒面/网眼）
            if r["type"] in ("patent", "suede", "mesh"):
                rules.append(RENDER_RULES[r["type"]])
            if short_pile:
                rules = ["It must read as a short dense pile with visible thickness: no broad "
                         "specular highlight, gentle irregular shading across the pile, and a "
                         "soft fuzzy edge instead of a hard cut line."]
            if rules:
                text += " " + " ".join(rules)
    else:
        # 未知/新材料：只写实测物理事实，不猜种类
        if role == "source":
            text = (f"The original material's measured surface: {phy}. "
                    "Render the source as whatever that surface implies; do not invent a category.")
        else:
            text = (f"The target material's measured surface: {phy}. "
                    "Render it faithfully from these physical properties; do not assume a familiar "
                    "category (it may be a new/unknown material).")

    return {"text": text, "type": r["type"], "confidence": r["confidence"],
            "label_cn": r["label_cn"], "physics": p, "source": r["source"]}


def resolve_material(im: Image.Image, name: str = "", category: str = "",
                     user_type: str | None = None) -> dict:
    """
    三源融合，确定一块面料的最终材质判定：

      优先级：user_type（用户手动指定） > name/category 语义 > 识别器物理量。

    返回 {type, confidence, label_cn, physics, source}。
      source ∈ {"user", "name", "vision", "fallback"}，标识判定来自哪一路。
    """
    # 1) 用户手动指定（最可靠）
    if user_type and user_type in MATERIAL_PHYSICS:
        return {"type": user_type, "confidence": 1.0,
                "label_cn": MATERIAL_PHYSICS[user_type]["label_cn"],
                "physics": measure_physics(im), "source": "user"}

    # 2) 名字/分类语义（可靠，但只覆盖带语义的少数）
    nt = type_from_name(name, category)
    if nt:
        return {"type": nt, "confidence": 0.9,
                "label_cn": MATERIAL_PHYSICS[nt]["label_cn"],
                "physics": measure_physics(im), "source": "name"}

    # 3) 识别器（保守，可能 unknown）
    r = classify_material(im)
    r["source"] = "vision" if r["type"] != "unknown" else "fallback"
    return r


def transfer_notes(src_type: str, dst_type: str) -> str:
    """
    生成"原材质 → 目标材质"的换材要点（英文，写进 prompt）。

    只在**两个类型都明确**时才有针对性要点；否则返回空串（靠物理量兜底）。
    """
    if src_type == "unknown" or dst_type == "unknown":
        return ""

    key = (src_type, dst_type)

    # 皮革 → 网布：这是本模块要打的头号场景
    if key == ("leather", "mesh"):
        return (
            "Replace the solid leather with an open mesh: render a regular grid of REAL "
            "through-holes across the whole panel — each hole must read as a dark opening "
            "you can see into (revealing the darker lining or void behind), never a printed "
            "dot or a solid woven surface. Soften the highlights (mesh has no mirror gloss), "
            "let the surface sit slightly lower and softer (mesh lacks leather's rigidity), "
            "and keep the holes visible from toe to heel. Do NOT render the mesh as a solid "
            "leather or a flat printed fabric."
        )
    if key == ("patent", "mesh"):
        return (
            "Replace the glossy patent surface with an open mesh: drop the mirror highlights to a "
            "soft matte, add regular perforations, and let the structure relax slightly. Do NOT "
            "keep any glossy sheen."
        )
    if key == ("suede", "mesh"):
        return (
            "Replace the napped suede with an open mesh: remove the velvety fuzz, add regular "
            "perforations, and let light show through the holes. Do NOT keep the soft nap."
        )
    if key == ("knit", "mesh"):
        return (
            "Replace the knit fabric with an open mesh: convert the yarn texture into regular "
            "perforations with visible through-holes, and keep the soft relaxed drape."
        )

    # 网布 → 皮革 / 亮面（反方向）
    if key == ("mesh", "leather"):
        return (
            "Replace the open mesh with a solid leather: close up the perforations into a smooth "
            "continuous surface, add moderate highlights that follow the curvature, and restore "
            "firm structural support. Do NOT leave any holes."
        )
    if key == ("mesh", "patent"):
        return (
            "Replace the open mesh with a glossy patent surface: close the holes, add sharp mirror "
            "highlights, and give it a firm smooth finish."
        )

    # 其它明确组合：给一条通用、安全的要点
    src_label = MATERIAL_PHYSICS.get(src_type, {}).get("label_cn", src_type)
    dst_label = MATERIAL_PHYSICS.get(dst_type, {}).get("label_cn", dst_type)
    return (
        f"Replace the {src_label} surface with the {dst_label} material, faithfully matching the "
        f"target material's surface character (holes, sheen, grain, rigidity) as described above. "
        "Do not carry over the source material's finish."
    )
