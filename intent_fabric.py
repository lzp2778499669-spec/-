"""intent_fabric.py — 面料替换「意图驱动 v3」核心模块

核心设计：
1. 去 2D 平面铺图 TARGET：用「原鞋 + 半透明高亮选区图」替代 render_replace 铺图预览，
   消除多模态生图模型的“贴图退化效应”，同时保留像素级选区与多选区控制力。
2. 动态互补高亮色：按 Swatch 主色自动选择高对比高亮色，降低高亮色串入面料底色的风险。
3. 4 段式动态 Prompt 组装：共用内核 + 动态分割区域与 3 次点名锁定 + 材质物理插件 + 保真护栏，
   彻底消除单鞋过拟合与 5000+ 字符静态模板膨胀。

约束：仅依赖 Python 标准库 + numpy + Pillow，严禁 import server / Flask / cv2 / scipy。
"""

from __future__ import annotations

import colorsys
import re
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageFilter


# ═══════════════════════════════════════════════════════════════════════
# 2026-12-10 定稿：prompt 压缩规则（用户要求「必须保留什么 / 什么可压缩」）
#
# ① 必须保留（P0，一字不删、不硬截）：
#    - 图像角色：Image 1 原鞋 / Image 2 面料 / Image 3 整体预览
#    - 数值与几何：SCALE / ROTATION / HARD NUMBERS / EXACT GEOMETRY
#    - 方向：GLOBAL PATTERN DIRECTION（整鞋单一方向）
#    - 覆盖：COVERAGE / NO UNTOUCHED ISLANDS / COMPOSITION
#    - 区域绑定：Region N / R1= / PART IDENTITY
#    - 材质硬判据：MATERIAL PHYSICS / GROWTH BAND / GROW THE / READ AS FUR
#    - 边界判决：MICRO BREACH / JUDGE SUCCESS / ABSOLUTELY NO / PASTED SWATCH
#    - 锁定与物理：SEAM-CUT RULE / LOCKED ZONE / 2nd/3rd lock
#    - 终检：FINAL CHECK
# ② 可压缩（P1，保留首句+末句，删中间解释/形容词/重复清单）：
#    - 材质段的详细解释、failure_modes 长列表
#    - 条纹/毛流的观感描述、光照/阴影形容词
#    - 锁定区的 1st lock 逐项展开（后面 2nd/3rd lock 还有点名）
# ③ 优先删除（P2，先于 P1 删除）：
#    - Internal stitches 内部缝线细节
#    - EMBROIDERY / LOGO LAYER 刺绣细节
#    - 背景/棚拍/胶片/道具描述
#    - 重复的终检、mental-check 扩写
#
# 原则：P0 超预算时**允许略超预算**，绝不把方向/数值/预览段切半；
#       宁可多给模型几百字，也不要再出现「方向段被整段删掉」的事故。
# ═══════════════════════════════════════════════════════════════════════
_PROMPT_PROTECTED = (
    # 图像角色 / 预览权威
    "IMAGE 1", "IMAGE 2", "IMAGE 3", "IMAGE 4", "FIGURE 1", "FIGURE 2", "FIGURE 3",
    # 2026-12-10：图3 只是选区定位图，不再有/不再引用任何方向箭头。
    "LOCATION MARKER ONLY", "NO DIRECTION GUIDE", "TEXTURE AUTHORITY",
    "CLIENT-APPROVED PREVIEW", "FABRIC ANGLE", "FABRIC ROTATION",
    "FABRIC DIRECTION", "LOCKED FABRIC DIRECTION",
    # 数值 / 几何 / 方向
    "[EXACT NUMBERS", "[HARD NUMBERS", "[CLIENT NUMBERS", "[REPEAT", "[EXACT GEOMETRY",
    "GLOBAL PATTERN DIRECTION", "BAND RHYTHM", "PILE LENGTH",
    # 覆盖 / 区域绑定
    "COVERAGE", "NO UNTOUCHED ISLANDS", "COMPOSITION", "COVERAGE COMPLETENESS",
    "REGION 1", "R1=", "PART IDENTITY",
    # 材质硬判据 / 生长 / 边界判决
    "MATERIAL PHYSICS", "GROWTH BAND", "GROW THE", "READ AS FUR",
    "JUDGE SUCCESS", "ABSOLUTELY NO", "PASTED SWATCH", "[MICRO BREACH",
    "LARGE-SCALE STRUCTURE",
    # 物理 / 锁定 / 终检
    "SEAM-CUT RULE", "LOCKED ZONE", "2ND LOCK", "3RD LOCK",
    "FINAL CHECK", "[FINAL",
)

_PROMPT_DROP_FIRST = (
    "INTERNAL STITCHES INSIDE A REGION",
    "EMBROIDERY / LOGO LAYER",
    "ZOOM IN MENTALLY",
    "SILENTLY VERIFY",
)


# 高亮候选色板：(英文颜色名, RGB, HEX, 色相中心 0..360)
_HIGHLIGHT_PALETTE: list[tuple[str, tuple[int, int, int], str, float]] = [
    ("translucent magenta", (255, 0, 170), "#FF00AA", 320.0),
    ("translucent cyan", (0, 229, 255), "#00E5FF", 186.0),
    ("translucent lime green", (40, 255, 90), "#28FF5A", 134.0),
    ("translucent bright orange", (255, 136, 0), "#FF8800", 32.0),
]

# 常见鞋类部件标准英文名映射（对齐分割服务常见中英文标签）
_PART_NAME_MAP: dict[str, str] = {
    "鞋头": "toe cap",
    "前帮": "vamp",
    "脚背": "vamp / instep",
    "鞋面": "upper panel",
    "侧面": "side quarter panel",
    "侧帮": "quarter panel",
    "外腰": "lateral quarter",
    "内腰": "medial quarter",
    "后跟": "heel counter",
    "后跟贴片": "heel tab",
    "鞋眼片": "eyestay",
    "鞋舌": "tongue",
    "鞋领": "collar",
    "鞋带": "laces and their exact tying pattern",
    "魔术贴": "velcro strap",
    "鞋底": "outsole and midsole with its embossing, grooves and tread",
    "大底": "outsole",
    "中底": "midsole",
    "围条": "foxing tape",
    "内衬": "inner lining and sockliner",
    "鞋眼": "metal eyelets and hardware",
    "扣件": "buckles and hardware",
    "标志": "brand logo",
    "刺绣": "embroidery motif",
    "toe": "toe cap",
    "vamp": "vamp",
    "instep": "instep / vamp",
    "side": "side quarter panel",
    "quarter": "quarter panel",
    "heel": "heel counter",
    "heel_tab": "heel tab",
    "eyestay": "eyestay",
    "tongue": "tongue",
    "collar": "collar",
    "lace": "laces and their exact tying pattern",
    "laces": "laces and their exact tying pattern",
    "strap": "strap",
    "velcro": "velcro strap",
    "sole": "outsole and midsole with its embossing, grooves and tread",
    "outsole": "outsole",
    "midsole": "midsole",
    "lining": "inner lining and sockliner",
    "eyelet": "metal eyelets and hardware",
    "eyelets": "metal eyelets and hardware",
    "trim": "decorative trim and hardware",
    "logo": "brand logo",
    "embroidery": "embroidery motif",
}

# 默认始终应被检查的常见保护部件（仅在未提供分割列表时兜底）
_DEFAULT_LOCKED_PARTS: list[str] = [
    "outsole and midsole with its embossing, grooves and tread",
    "laces and their exact tying pattern",
    "metal eyelets, buckles, and hardware",
    "inner lining and sockliner",
    "the studio background, cast shadow and contact shadow",
    "the shoe's single silhouette, framing and camera angle",
    "every non-highlighted panel and seam outside the marked region",
]

# 第 2/3 次点名用的极简锁定清单：只列关键词，省下的篇幅留给材质硬判据。
# （完整清单在第 1 次锁定时已逐项列出，这里保留“同一部件被点名三次”的写法）
_LOCK_KEYWORDS: list[str] = [
    "outsole", "laces", "hardware", "lining", "background", "framing",
]

# 材质物理插件注册表：每个插件聚焦 3D 生长物理规律 + 尺度保真 + 2~3 条具体失败模式
MATERIAL_PLUGINS: dict[str, dict[str, str]] = {
    "fur_long": {
        "label": "long-pile fur",
        "growth_physics": (
            "GROW real three-dimensional long fur strands fresh across the curved shoe surface "
            "matching the swatch's fiber thickness, pile length, color tone, and tuft density. "
            "Individual strands must have distinct tapered tips, natural directional flow that "
            "varies across tufts, and deep dark crevices with micro-shadows between overlapping clumps. "
            "Let fine hairs stand slightly upright along the INNER edge of the marked panel so the "
            "silhouette feels organically fluffy while staying strictly inside the shoe panel. "
            # 硬判据：实测这一段是「立体 vs 平面贴图」的分水岭，缺了它模型就画成笔触状平铺
            "THE DECISIVE TEST: individual hairs must be VISIBLE as separate thin strands with their "
            "own tips, especially along the upper silhouette and panel edges where stray hairs break "
            "the outline and catch the light one by one. If the panel reads as a smooth fuzzy "
            "photograph with no resolvable strands and no flyaway edge, the result has FAILED."
        ),
        "scale_fidelity": (
            "Match the swatch's strand thickness and tuft scale proportionally to a real shoe; "
            "never stretch macro fibers into giant streaks or shrink them into smooth velvet."
        ),
        "failure_modes": (
            "Seal off these failure modes: NO flat grey fuzzy photo pasted onto the panel, "
            "NO uniform combed felt/velour sheet without separated strands, "
            "NO fur spilling onto the background, sole, laces, or straps."
        ),
    },
    "fur_short": {
        "label": "shearling / curly short fleece",
        "growth_physics": (
            "GROW dense three-dimensional curly shearling / short fleece clusters fresh onto the panel, "
            "with tight nubby wool curls, soft micro-occlusions between clusters, and matte diffuse light "
            "wrapping naturally over the shoe's 3D form. Maintain organic curl irregularity across seams."
        ),
        "scale_fidelity": (
            "Preserve the exact curl size and loft density of the swatch scaled realistically to the shoe."
        ),
        "failure_modes": (
            "Seal off these failure modes: NO flat printed fleece wallpaper, "
            "NO overly long shaggy fur strands, NO smooth foam or matte paint look."
        ),
    },
    "fur_stripe": {
        "label": "striped / banded long-pile fur",
        "growth_physics": (
            "GROW real three-dimensional fur strands across the panel, and form the swatch's "
            "BANDED STRIPES from the FUR ITSELF: each stripe is a band of strands of a different "
            "colour, grown in place, so the stripes break into individual tufts and hairs at their "
            "edges — the 3D curvature may compress or stretch the spacing and the pile may wrap the "
            "form; how it flows is yours to render naturally, just not as a flat decal. The colour "
            "boundaries are made of "
            "hair, not printed lines. Strand thickness and pile character follow the swatch; "
            "the band size follows the SCALE number. Individual tapered tips and dark gaps "
            "between tufts are visible throughout."
        ),
        "scale_fidelity": (
            "The fabric's main direction follows the client's rotation; colours, band "
            "character and relative widths come from the swatch; the SCALE number is a size "
            "reference. Build the material as grown fur on the shoe — never a resized copy "
            "of the swatch pixels."
        ),
        "failure_modes": (
            "CRITICAL: NO flat pasted swatch, NO hard-edged zebra rectangle, NO printed/tiled stripe "
            "pattern, NO sticker-like colour blocks with a razor-straight cut. The stripes must READ "
            "AS FUR: soft irregular hairy edges, strands crossing each band boundary, flyaway tips at "
            "the silhouette. NO stripes on the sole, laces, logos or background."
        ),
    },
    "knit_rib": {
        "label": "ribbed / textured knit fabric",
        "growth_physics": (
            "RE-WEAVE the marked panel as real three-dimensional knit fabric matching the swatch's exact "
            "stitch geometry, yarn loft, rib/wale structure, and two-tone contrast. Follow the shoe last's "
            "3D curvature by compressing the rib spacing slightly where the surface turns away — the "
            "rib spacing may compress with the 3D form; how it wraps is yours to render naturally, "
            "just not as a flat decal. Let "
            "yarn loops catch soft directional studio highlights and cast tiny recessed shadows."
        ),
        "scale_fidelity": (
            "FABRIC FIDELITY: treat the swatch as the exact textile itself scaled down uniformly. "
            "The rib count and stitch density across the panel must follow ONLY from the swatch's own "
            "proportions—never invent a different pattern or pick an arbitrary coarse stripe count."
        ),
        "failure_modes": (
            "Seal off these failure modes: NO muddy grey smeared ribs, NO flat printed stripe decal, "
            "NO metallic outline halos, NO redesigning the stitch structure into fewer wide bars."
        ),
    },
    "leather_pebbled": {
        "label": "pebbled / embossed leather",
        "growth_physics": (
            "RE-FORM the marked panel as genuine three-dimensional pebbled/embossed leather matching "
            "the swatch's exact grain morphology, pebble depth, color, and semi-matte sheen. "
            "Let the grain compress in concave creases, stretch subtly over the convex toe dome, "
            "and depress slightly along stitched seam lines with crisp natural specular roll-off."
        ),
        "scale_fidelity": (
            "Match the swatch's pebble grain scale and surface sheen faithfully to real footwear leather."
        ),
        "failure_modes": (
            "Seal off these failure modes: NO flat tiled leather texture pasted over the photo, "
            "NO artificial harsh plastic emboss noise, NO erasing natural shoe creases or stitch indentations."
        ),
    },
    "leather_smooth": {
        "label": "smooth full-grain / calfskin leather",
        "growth_physics": (
            "RE-FORM the marked panel as authentic smooth leather matching the swatch's exact color, "
            "subtle micro-pores, and specular finish. Preserve crisp studio highlight roll-off, natural "
            "panel thickness at cut edges, and soft wear creases along the flex zones."
        ),
        "scale_fidelity": (
            "Match the swatch's exact surface gloss level (matte / satin / semi-gloss) and fine pore density."
        ),
        "failure_modes": (
            "Seal off these failure modes: NO flat untextured solid color fill, "
            "NO exaggerated plastic mirror reflection unless the swatch is patent leather."
        ),
    },
    "suede": {
        "label": "suede / nubuck",
        "growth_physics": (
            "RE-FORM the marked panel as genuine velvety suede/nubuck matching the swatch's exact color "
            "and ultra-fine fibrous nap. Render soft matte light absorption, subtle directional nap "
            "shading across curved panels, and slightly softened light falloff at seam edges."
        ),
        "scale_fidelity": (
            "Preserve the swatch's fine powdery nap texture without turning it into coarse fleece or smooth leather."
        ),
        "failure_modes": (
            "Seal off these failure modes: NO glossy specular highlights, NO flat airbrushed paint look, "
            "NO coarse long fur hairs."
        ),
    },
    "mesh_flyknit": {
        "label": "engineered mesh / flyknit",
        "growth_physics": (
            "RE-WEAVE the marked panel as breathable 3D engineered mesh / flyknit — NOT a flat dot pattern.\n"
            "PBR VOLUME REQUIREMENTS (every pore and thread MUST satisfy ALL of these):\n"
            "1. Each YARN has a ROUND cylindrical cross-section — it catches ambient light on the upper "
            "arc and falls into shadow on the lower arc, like a real thread. No flat painted lines.\n"
            "2. Each PORE is a real HOLE going THROUGH the mesh plane — the hole interior is DARKER "
            "than the front surface (as if light falls into the cavity), with the thread rim catching "
            "a bright highlight ring. No flat painted dots or circles on a solid background.\n"
            "3. Thread intersections have LAYERING — one thread visibly crosses over the other, "
            "casting a tiny shadow stripe onto the thread beneath it.\n"
            "4. The mesh wraps naturally around shoe contours — threads foreshorten on curves, "
            "pore spacing compresses around tight bends and opens on flat planes.\n"
            "5. Multiple weave LAYERS are visible — foreground threads overlap background threads "
            "at crossings, creating depth, not a single flat grid."
        ),
        "scale_fidelity": (
            "MATCH THE USER-SPECIFIED SCALE FACTOR EXACTLY. The pore size, yarn thickness, weave "
            "pitch and hole density MUST follow the EXACT SCALE number given in the GEOMETRY section "
            "of this prompt. If the scale is x2.5, every pore and thread intersection is 2.5x larger "
            "than the swatch. If the scale is x0.7, they are 0.7x smaller. Do NOT default to a "
            "'natural-looking' mesh scale — the EXACT SCALE number is the only authority."
        ),
        "failure_modes": (
            "Seal off these failure modes: NO flat solid cloth with painted dots, "
            "NO flat grid without depth, NO smeared blurry weave, NO distorted perspective, "
            "NO painted circles on a flat surface, NO ignoring the scale number."
        ),
    },
    # 2026-12-09 17:48 用户：「牛仔/布纹/帆布需要与皮革隔离」。
    # 这些平整机织物原来没有入口，一路落到 leather_pebbled 兜底，材质段写的是
    # "RE-FORM ... pebbled/embossed leather matching the swatch's grain morphology"
    # —— 等于命令模型把牛仔布重新画成荔枝纹皮面。这里独立成 woven，
    # 只描述「经纬交织」这一件事，颜色/纹理一律从图 2 读（不得写死某块小样）。
    "woven": {
        "label": "woven cloth / canvas / denim",
        "growth_physics": (
            "RE-WEAVE the marked panel as genuine three-dimensional WOVEN CLOTH. Read the weave "
            "type, yarn thickness, thread count, colour and finish OFF THE SWATCH, and reproduce "
            "that one cloth — never substitute a generic canvas or a denim from memory.\n"
            "WEAVE CONSTRUCTION (this is what separates cloth from hide or mesh):\n"
            "1. WARP and WEFT yarns interlace OVER-UNDER at a visible regular pitch. Every crossing "
            "has a small yarn CROWN that catches the studio light and a shadowed valley beside it — "
            "the surface reads as interlaced threads, not as a bumpy hide.\n"
            "2. The weave DIRECTION and TYPE must be the swatch's own — a diagonal twill, a plain "
            "1:1 grid, a warp-faced rib, a basket check. Do not convert one weave into another and "
            "do not rotate it against the swatch.\n"
            "3. Yarn thickness is slightly IRREGULAR (slubs, nubs, thick-and-thin places) exactly as "
            "in the swatch. The cloth is matte, diffuses light, and carries a faint fibre fuzz along "
            "the yarn surface — never a plastic film.\n"
            "4. Colour lives in the DYED YARNS, not in paint: if the swatch shows two different yarn "
            "colours in warp and weft, a faded cast on the raised crowns, or a heathered speckled "
            "mix, render that yarn-level variation — but ONLY if the swatch actually shows it. "
            "Never invent a fade, a wash or a second colour that is not visible in the swatch.\n"
            "5. The cloth follows the shoe last: weave pitch compresses where the panel turns away, "
            "the cut edge frays into individual yarn ends instead of a clean guillotine line, and "
            "soft fold shadows sit where the upper creases."
        ),
        "scale_fidelity": (
            "Yarn thickness and weave pitch are the user's SCALE value applied to the swatch — match "
            "that unit size at 1:1 and keep ONE uniform weave pitch across the whole region. Never "
            "vary the weave scale across the panel to 'make it fit', and never re-invent a coarser "
            "weave because it reads better at a distance."
        ),
        "failure_modes": (
            "Seal off these failure modes: NO hide grain or embossed relief (this is "
            "CLOTH, not hide), NO smooth painted solid fill, NO flat tiled copy of the swatch, "
            "NO knitted loops or mesh holes, "
            "NO moire / screen-door interference pattern, NO glossy plastic sheen, "
            "NO printed stripe that ignores the thread direction."
        ),
    },
}


# 多组（>=2）场景的材质段精简版：保留「核心动作 + 硬判据 + 失败模式禁用清单」，
# 砍掉重复的氛围描写。实测 3 组完整版材质段 3646 字符会把总 prompt 顶到 6517，
# 远超模型上下文预算、导致后面的 Region 指令被截断（表现为只生成两组）。
# 精简版每组约 200 字符，3 组材质段压到 ~700，总长稳定在 3200 以内。
MATERIAL_COMPACT: dict[str, str] = {
    "fur_long": (
        "GROW separate 3D long-fur strands with tapered tips and varying tuft flow; "
        "DECISIVE TEST: individual hairs VISIBLE as thin strands with flyaway tips at the "
        "silhouette — a smooth fuzzy photo FAILS. NO flat grey paste, NO felt sheet, "
        "NO fur on sole/laces/background."),
    "fur_short": (
        "GROW dense 3D curly shearling with nubby curls and micro-occlusions. "
        "NO flat printed fleece, NO long shaggy strands, NO foam look."),
    "fur_stripe": (
        "GROW 3D long fur whose BANDED STRIPES are made of the strands themselves — each band a "
        "different fur colour growing in place, edges breaking into tufts and hairs, stripes bending "
        "with the shoe's curvature. CRITICAL: NO flat pasted swatch, NO hard-edged zebra rectangle, "
        "NO printed/tiled stripe sticker; band width/order follow the swatch. NO fur on sole/laces."),
    "knit_rib": (
        "RE-WEAVE as 3D knit following the swatch's stitch geometry; FABRIC FIDELITY: "
        "rib count follows ONLY the swatch, never invent stripes. NO muddy smeared ribs, "
        "NO flat stripe decal, NO redesign into wide bars."),
    "leather_pebbled": (
        "RE-FORM as 3D pebbled leather with the swatch's exact grain depth and sheen. "
        "NO flat tiled texture, NO plastic emboss noise, NO erasing creases."),
    "leather_smooth": (
        "RE-FORM as smooth leather with the swatch's exact gloss and fine pores. "
        "NO flat solid fill, NO plastic mirror unless patent."),
    "suede": (
        "RE-FORM as velvety suede with fine powdery nap and matte light absorption. "
        "NO glossy highlight, NO airbrushed look, NO long fur hairs."),
    "mesh_flyknit": (
        "RE-WEAVE as 3D mesh/flyknit with ROUND yarn cylinders and real pores — NOT a flat "
        "dot grid; MATCH THE USER-SPECIFIED SCALE EXACTLY. NO painted dots, NO flat grid, "
        "NO blurry weave, NO ignoring the scale number."),
    "woven": (
        "RE-WEAVE as 3D WOVEN CLOTH: warp and weft interlace over-under with lit yarn crowns and "
        "shadowed valleys; weave type and direction come from the swatch. Matte dyed yarns, slight "
        "slub irregularity, cut edges fray into yarn ends. NO hide grain or embossed relief, NO smooth "
        "painted fill, NO flat pasted swatch, NO knit loops or mesh holes."),
}


def resolve_material_key(mat_name: str = "", mat_category: str = "") -> str:
    """将中文/英文面料名称或分类映射到 MATERIAL_PLUGINS 键名。"""
    text = f"{mat_category} {mat_name}".lower()
    # 2026-12-09：条纹/横条毛必须先于泛化的「皮草/长毛」匹配。
    # 否则「棕白横条毛」命中「皮草」→ fur_long → 套用纯色毛模板（禁止重复图案），
    # 模型无法生成条纹，只能把 swatch 的横条像素平贴成硬边方块。
    if any(k in text for k in ("横条", "条纹", "stripe", "striped", "斑马纹", "zebra")):
        return "fur_stripe"
    if any(k in text for k in ("羊羔", "卷毛", "shearling", "fleece", "teddy", "短毛")):
        return "fur_short"
    if any(k in text for k in ("长毛", "毛绒", "皮草", "fur", "pile", "plush", "兔毛", "狐狸毛")):
        return "fur_long"
    # 华夫格/威化格是针织的一种，要在 mesh 之前匹配！
    if any(k in text for k in ("针织", "罗纹", "毛线", "华夫", "威化", "waffle", "knit", "rib", "sweater", "编织")):
        return "knit_rib"
    if any(k in text for k in ("网布", "网眼", "飞织", "mesh", "flyknit", "jacquard")):
        return "mesh_flyknit"
    # 2026-12-09 17:48 用户：「牛仔/布纹/帆布需要与皮革隔离」。
    # 平整机织物原来没有键位，一路落到 leather_pebbled 兜底 → 材质段写的是
    # "RE-FORM ... pebbled/embossed leather matching the swatch's grain morphology"，
    # 等于命令模型把牛仔布重画成荔枝纹皮面。这里独立成 woven。
    # 必须排在 suede / leather 之前：「磨砂牛仔」「反毛布纹」这类复合名要算布、不算皮。
    if any(k in text for k in (
            "牛仔", "denim", "jean", "帆布", "canvas", "鸭帆布",
            "布纹", "机织", "梭织", "平纹", "斜纹", "twill",
            "亚麻", "linen", "牛津", "oxford", "人字", "herringbone",
            "灯芯绒", "corduroy", "cordura", "ripstop",
            "尼龙", "nylon", "涤纶", "polyester", "棉布")):
        return "woven"
    if any(k in text for k in ("绒面", "反毛", "翻毛", "磨砂", "麂皮", "suede", "nubuck")):
        return "suede"
    if any(k in text for k in ("荔枝", "摔纹", "压纹", "压花", "鳄鱼", "蛇纹", "pebble", "emboss", "grain")):
        return "leather_pebbled"
    if any(k in text for k in ("皮", "leather", "calf", "nappa", "pu", "超纤", "漆皮", "patent")):
        return "leather_smooth"
    return "leather_pebbled"


# 2026-12-09 编织类专用识别：只收「一眼可见立体交叉叠压」的编织——
# 皮革编织 / 绳编 / 草编 / 藤编这类两种材料明显上下穿插的结构。
# 通用 prompt 的 SEAM-CUT / 锁定区 / 材质物理长篇会压制这种交叉结构，
# 故单独识别并走极简 prompt（选区 + 数值 + PBR，不做结构性限制）。
# 2026-12-09 用户澄清：牛仔/帆布/人字纹/亚麻/牛津等「平整机织物」不算编织，
# 它们交叉结构不明显，仍走原规则；不要混入本清单。
_BRAID_KEYWORDS = (
    "编织", "针织编织", "皮革编织", "绳编", "藤织", "藤编", "草编", "织带",
    "交织", "竹编", "辫编",
    "braid", "braided", "woven", "wicker", "rattan", "rattan weave",
    "basket weave", "interlace", "interwoven", "macrame",
)

# 明确的取反信号：名字里带这些词、又不带上面的编织词时，一律**不**算编织。
# 用户原话：「只算一眼明显的立体编织，不要将牛仔这类归为编织」。
_BRAID_NEGATIVE = (
    "牛仔", "帆布", "亚麻", "牛津", "织纹", "网眼", "网布",
    "denim", "canvas", "linen", "oxford", "mesh",
)

# 硬取反：这些是「平整斜纹/凹凸格」的织法名字，就算同一条目里写了"编织"，
# 也不是立体交叉叠压（实测：米白人字纹编织、蓝色华夫格）。用户明确
# 「人字纹不算编织」，所以这类优先判否。
_BRAID_HARD_NEGATIVE = (
    "人字", "华夫", "herringbone", "waffle",
)


def braid_flag_of(g: dict) -> bool | None:
    """从请求里读「显式编织标记」：面料库条目 / 数据库录入可以直接写。

    支持 mat_braid / braid / is_braid 三个键（bool 或 "1"/"true"/"编织" 等）。
    返回 None 表示「调用方没表态」，交给名字/分类关键词判断。
    """
    if not isinstance(g, dict):
        return None
    for k in ("mat_braid", "braid", "is_braid"):
        if k not in g:
            continue
        v = g.get(k)
        if v is None:
            continue
        if isinstance(v, bool):
            return v
        s = str(v).strip().lower()
        if s in ("1", "true", "yes", "y", "on", "编织", "braid", "braided"):
            return True
        if s in ("", "0", "false", "no", "n", "off", "其他", "none"):
            return False
    return None


def is_braid_material(mat_name: str = "", mat_category: str = "",
                      flag: bool | None = None) -> bool:
    """是否编织交叉结构面料 → 走极简 prompt（不施加结构性限制）。

    判定顺序（2026-12-09 用户要求「自动」，且「不要影响其他面料」）：
      ① flag 显式给出（面料库/数据库条目的 braid 字段、请求的 mat_braid）→ 直接用它；
      ② 名字/分类带「人字/华夫」这类平整织法词 → 否（哪怕同时写了"编织"）；
      ③ 名字/分类命中编织词（编织/草编/藤织/绳编/织带/basket weave…）→ 是；
         数据库新录入「xx编织」「草编」的面料自动生效，无需再配；
      ④ 名字/分类只有「牛仔/帆布/亚麻/牛津/网眼」这类平整织物词 → 否；
      ⑤ 其余 → 否（普通材质行为完全不变）。
    """
    if flag is not None:
        return bool(flag)
    text = f"{mat_category} {mat_name}".lower()
    if any(k in text for k in _BRAID_HARD_NEGATIVE):
        return False
    if any(k in text for k in _BRAID_KEYWORDS):
        return True
    if any(k in text for k in _BRAID_NEGATIVE):
        return False
    return False


def group_is_braid(g: dict) -> bool:
    """按整组信息判定编织（名字 + 分类 + 细分类 + 显式标记）。"""
    if not isinstance(g, dict):
        return False
    name = " ".join(str(g.get(k) or "") for k in ("mat_name", "name"))
    cat = " ".join(str(g.get(k) or "") for k in ("mat_category", "mat_class"))
    return is_braid_material(name, cat, braid_flag_of(g))


def mean_swatch_rgb(swatch: Image.Image) -> tuple[int, int, int]:
    """估算 Swatch 主色 RGB（忽略透明像素）。

    2026-12-09 修复（鞋头颜色错误）：旧实现直接对整张 swatch 求均值，
    面料小样常带白/灰边、裁切留白、深浅纹理——均值被背景拉偏，
    force guard / 保险丝据此补出来的颜色就错了（如粉色毛补成灰褐）。
    改为「主色簇」估计：先在 3D RGB 上取中位数附近 60% 的像素再平均，
    即排除离群的背景/高光，保留面料本体的代表色。
    """
    rgba = swatch.convert("RGBA").resize((64, 64), Image.Resampling.BILINEAR)
    arr = np.asarray(rgba, dtype=np.float32)
    alpha = arr[..., 3]
    valid = alpha > 128
    px = arr[valid, :3] if np.any(valid) else arr[..., :3].reshape(-1, 3)
    if px.size == 0:
        return (128, 128, 128)
    med = np.median(px, axis=0)
    # 以中位色为锚，取距离最近的 60%，避开白边/深斑离群点
    dist = np.sqrt(((px - med) ** 2).sum(axis=1))
    keep = dist <= np.percentile(dist, 60)
    core = px[keep] if keep.any() else px
    rgb = core.mean(axis=0)
    return (int(round(rgb[0])), int(round(rgb[1])), int(round(rgb[2])))


def pick_contrast_highlight_color(
    swatch_rgb: tuple[int, int, int],
    used_indices: set[int] | None = None,
) -> tuple[int, str, tuple[int, int, int], str]:
    """根据 Swatch 主色选择对比度最高且未被占用的高亮色。"""
    used = used_indices or set()
    r, g, b = [c / 255.0 for c in swatch_rgb]
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    swatch_deg = h * 360.0

    best_idx = -1
    best_score = -1.0
    for idx, (name, rgb, hex_code, pal_deg) in enumerate(_HIGHLIGHT_PALETTE):
        if idx in used:
            continue
        if s < 0.18:
            # 无彩色（白/灰/黑）优先选品红或青色，对白/米色针织和银灰毛绒都极其清晰
            score = 180.0 - idx * 10.0
        else:
            diff = abs(swatch_deg - pal_deg)
            hue_dist = min(diff, 360.0 - diff)
            score = hue_dist
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx < 0:
        best_idx = 0
    name, rgb, hex_code, _ = _HIGHLIGHT_PALETTE[best_idx]
    return best_idx, name, rgb, hex_code


def _normalize_mask(mask: Image.Image | np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """将 PIL.Image 或 ndarray 统一为与 base 同尺寸的 bool 掩膜。"""
    W, H = size
    if isinstance(mask, Image.Image):
        if mask.size != (W, H):
            mask = mask.resize((W, H), Image.Resampling.NEAREST)
        arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    else:
        arr = np.asarray(mask)
        if arr.ndim == 3:
            arr = arr[..., 0]
        # 2026-12-09：bool mask 直接返回（bool>127 会全 False，是隐藏 bug）
        if arr.dtype == np.bool_:
            m = arr
            if m.shape != (H, W):
                m = np.asarray(Image.fromarray(m.astype(np.uint8) * 255, mode="L")
                               .resize((H, W), Image.Resampling.NEAREST)) > 127
            return m
        if arr.shape != (H, W):
            pil_m = Image.fromarray((arr > 127).astype(np.uint8) * 255, mode="L").resize(
                (W, H), Image.Resampling.NEAREST
            )
            arr = np.asarray(pil_m, dtype=np.uint8)
    return arr > 127


def _extract_inner_contour(mask_bool: np.ndarray, width_px: int = 2) -> np.ndarray:
    """用 Pillow MinFilter 提取掩膜内侧 2px 清晰轮廓线，零外部依赖。"""
    if width_px <= 0 or not np.any(mask_bool):
        return np.zeros_like(mask_bool, dtype=bool)
    pil_m = Image.fromarray(mask_bool.astype(np.uint8) * 255, mode="L")
    k = max(3, width_px * 2 + 1)
    eroded = np.asarray(pil_m.filter(ImageFilter.MinFilter(k)), dtype=np.uint8) > 127
    return mask_bool & (~eroded)


def build_highlight_overlay(
    base: Image.Image,
    group_masks: list[Image.Image | np.ndarray],
    swatch_rgbs: list[tuple[int, int, int]],
    alpha: float = 0.28,
    contour_px: int = 3,
    hard_black_border_px: int = 0,
    feather_edge_px: int = 3,
    fill_alpha: float = 0.0,
) -> tuple[Image.Image, list[dict[str, Any]]]:
    """在原鞋副本上绘制**无颜色轮廓高亮图**。

    2026-12-09 修复（白色方块）：彻底移除灰度/彩色色块填充。
    实测即使是非彩色灰度填充（alpha=0.28 + 大 feather），模型仍会把色块照抄进
    成片——截图表现为选区内出现一排规整白色方块。现在默认只画**细轮廓线**，
    区域位置完全靠轮廓线 + prompt 里的部件名锚定，图中不再有任何可被照抄的色块。

    Args:
        base: 原鞋 RGB 图像
        group_masks: 每组选区的 mask（支持 1~4 组）
        swatch_rgbs: 每组 Swatch 的主色 RGB（当前不用于涂色，仅 legend 用）
        alpha: 兼容旧参数；仅当 fill_alpha>0 时作为填充系数
        contour_px: 轮廓线宽度（像素）
        hard_black_border_px: 已废弃，保留兼容
        feather_edge_px: GaussianBlur 抗锯齿带宽（仅影响填充，默认无填充故不生效）
        fill_alpha: 区域填充系数，默认 0=只画轮廓线（杜绝色块照抄）

    Returns:
        (overlay_img, color_legend)
    """
    if not group_masks:
        raise ValueError("group_masks cannot be empty")
    fill_alpha = float(np.clip(fill_alpha, 0.0, 0.30))
    alpha = fill_alpha  # 兼容：后续填充分支统一用 alpha
    hard_black_border_px = int(max(0, hard_black_border_px))
    feather_edge_px = int(max(0, feather_edge_px))
    base_rgb = base.convert("RGB")
    out = np.asarray(base_rgb, dtype=np.float32).copy()

    used_colors: set[int] = set()
    legend: list[dict[str, Any]] = []

    for i, raw_m in enumerate(group_masks):
        m_bool = _normalize_mask(raw_m, base_rgb.size)
        s_rgb = swatch_rgbs[i] if i < len(swatch_rgbs) else (128, 128, 128)
        c_idx, c_name, c_rgb, c_hex = pick_contrast_highlight_color(s_rgb, used_colors)
        used_colors.add(c_idx)

        if np.any(m_bool):
            # ① 区域填充：默认关闭（fill_alpha=0）。
            # 2026-12-09：任何色块填充（灰/彩）都会在大 feather 下溢出并被模型照抄成
            # 白色/彩色方块，故默认只留轮廓线。仅显式 fill_alpha>0 才走旧填充。
            if alpha > 0:
                _gray_val = 128.0
                if feather_edge_px > 0:
                    _m_float = m_bool.astype(np.float32)
                    _m_img = Image.fromarray((_m_float * 255).astype(np.uint8), mode="L")
                    _m_blur = np.asarray(
                        _m_img.filter(ImageFilter.GaussianBlur(feather_edge_px)),
                        dtype=np.float32) / 255.0
                    _blend = np.clip(_m_blur * alpha, 0.0, 1.0)[..., None]
                    out = out * (1.0 - _blend) + _gray_val * _blend
                else:
                    _blend = np.clip(m_bool.astype(np.float32) * alpha, 0.0, 1.0)[..., None]
                    out = out * (1.0 - _blend) + _gray_val * _blend

            # ② 彩色轮廓细线（contour_px=3）——给模型清晰的"Region N"边界线
            # 轮廓线是纯色细线，不是大面积色块，不会被复制
            if contour_px > 0:
                from PIL import ImageDraw
                _m_img_l = Image.fromarray((m_bool.astype(np.uint8) * 255), mode="L")
                # 用 ImageDraw 画轮廓——把 mask 的边缘像素画成彩色细线
                _contour_mask = _extract_inner_contour(m_bool, width_px=contour_px)
                if np.any(_contour_mask):
                    _cx, _cy = np.where(_contour_mask)
                    out[_cx, _cy] = np.array(c_rgb, dtype=np.float32)

            # 硬黑边（已废弃，兼容）
            if hard_black_border_px > 0:
                black_ring = _extract_inner_contour(m_bool, width_px=hard_black_border_px)
                if np.any(black_ring):
                    out[black_ring] = 0.0

        legend.append(
            {
                "group_idx": i,
                "color_name": c_name,
                "rgb": c_rgb,
                "hex": c_hex,
            }
        )

    overlay_img = Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB")
    return overlay_img, legend


def clean_guide_outline(
    img: Image.Image,
    base: Image.Image,
    group_masks: list[Image.Image | np.ndarray],
    band_px: int = 5,
    color_dist_thr: float = 70.0,
    sat_thr: float = 0.45,
) -> tuple[Image.Image, int]:
    """清除成品里残留的高亮引导轮廓线（蓝/青/橙/绿细线）。

    2026-12-09：模型会把 overlay 的彩色轮廓线照抄进成品（用户实测鞋面下缘一圈
    蓝/青细虚线）。prompt 已加"不得绘制轮廓线"，但模型不一定听话，这里做
    确定性兜底。

    **仅用于编织类**（由调用方 _all_braid 门控），避免影响其他材质。

    判据（三重，宁可不删也不误删）：
      1) 位置在轮廓窄带内；
      2) 高饱和（sat >= sat_thr）；
      3) 与调色板某个引导色的 RGB 距离 <= color_dist_thr（严格）。
    调色板是纯青/品红/亮绿/亮橙这类极饱和色，真实面料（酒红皮革、米色纸绳）
    不会落进 50 的距离内，因此不会误伤面料本体。

    2026-12-10 14:0x（用户：鞋头一圈金色线、领口一圈绿色线）：
      旧判据 sat>=0.60 / dist<=50 太严，模型把橙/绿线画得偏暗、带抗锯齿，
      大批像素落网外（3203px 亮线只清掉 1077px）。现在放宽到 sat>=0.45 /
      dist<=70、窄带 4→5px；修补也从"贴回原图"改成**邻域中值**——沿选区
      边界两侧一边是新面料、一边是原结构，取中值不会留一块突兀的原图白斑。
    """
    if not group_masks:
        return img, 0
    base_rgb = base.convert("RGB")
    if img.size != base_rgb.size:
        return img, 0
    out = np.asarray(img.convert("RGB"), dtype=np.float32).copy()
    b_arr = np.asarray(base_rgb, dtype=np.float32)

    # 累计所有组的「轮廓窄带」（内轮廓再向外扩 band_px，覆盖 AI 可能画偏的一点点）
    band = np.zeros(out.shape[:2], dtype=bool)
    for raw_m in group_masks:
        m_bool = _normalize_mask(raw_m, base_rgb.size)
        if not np.any(m_bool):
            continue
        ring = _extract_inner_contour(m_bool, width_px=3)
        if not np.any(ring):
            continue
        ring_img = Image.fromarray((ring.astype(np.uint8) * 255), mode="L")
        k = max(3, band_px * 2 + 1)
        band |= np.asarray(ring_img.filter(ImageFilter.MaxFilter(k)),
                           dtype=np.uint8) > 127
    if not np.any(band):
        return img, 0

    # 调色板各色的 RGB
    pal = [np.array(rgb, dtype=np.float32) for (_n, rgb, _h, _d) in _HIGHLIGHT_PALETTE]
    mx = out.max(axis=2)
    mn = out.min(axis=2)
    sat = np.where(mx > 1e-3, (mx - mn) / np.maximum(mx, 1e-3), 0.0)

    kill = np.zeros(out.shape[:2], dtype=bool)
    ys, xs = np.where(band)
    for y, x in zip(ys, xs):
        if sat[y, x] < sat_thr:
            continue
        px = out[y, x]
        dmin = min(float(np.linalg.norm(px - c)) for c in pal)
        if dmin <= color_dist_thr:
            kill[y, x] = True
    n = int(kill.sum())
    if n:
        # 2026-12-10 14:0x：用邻域中值修补（旧写法贴回原图，会在成品上留下一块
        # 与原鞋同色的突兀白斑/皮革斑）。中值只依赖紧邻像素，沿边界过渡自然。
        med = np.asarray(
            Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).filter(
                ImageFilter.MedianFilter(5)), dtype=np.float32)
        out[kill] = med[kill]
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), mode="RGB"), n


def _normalize_part_label(raw: str) -> str:
    s = (raw or "").strip()
    if not s:
        return ""
    low = s.lower()
    if low in _PART_NAME_MAP:
        return _PART_NAME_MAP[low]
    for k, v in _PART_NAME_MAP.items():
        if k in low:
            return v
    return s


def resolve_group_part_names(g: dict[str, Any]) -> list[str]:
    """从一个 group 里解析出可靠的「部件语义名」列表（heel / toe cap / tongue ...）。

    2026-12-09 修复（选区串位）：前端填入选区时把 r.nameE/中文部件名写进
    group.name（形如「面料·后跟#2」）或 part_names/part_name。但后端旧链路
    _groups() 只透传了 name，_generate_intent_v3 又只读 part_name → 语义
    全部丢失，prompt 里 replace_parts 为空，模型没有任何「这块是后跟不是
    鞋舌」的锚点，于是把后跟的毛长到鞋舌上。

    这里集中解析所有可能的来源，并做归一化（中文→英文标准部件名）。
    返回去重后的标准名；无法识别时返回原文（仍可当锚点，总比空好）。
    """
    out: list[str] = []

    def _add(token: str, strict: bool):
        token = token.strip()
        if not token or token.lower() in ("structure", "material", "面料", "选区"):
            return
        norm = _normalize_part_label(token)
        # strict=True（来自 name/mat_name 的分词）：只收真正命中部件表的，
        # 否则「浅灰长毛皮草」这种面料名会被当成部件误导模型。
        if strict and norm == token:
            return
        if norm and norm not in out:
            out.append(norm)

    # 显式部件字段：可信，原文也收（归一化后）
    for key in ("part_name", "part_names"):
        v = g.get(key)
        if isinstance(v, str):
            _add(v, strict=False)
        elif isinstance(v, (list, tuple)):
            for x in v:
                if x:
                    _add(str(x), strict=False)
    # name 形如「浅灰长毛皮草·后跟#2」：只从分词里挑命中部件表的段。
    for key in ("name", "mat_name"):
        v = g.get(key)
        if isinstance(v, str):
            for token in re.split(r"[·/#、,，\s|]+", v):
                _add(token, strict=True)
    return out


def extract_scene_zones(
    groups: list[dict[str, Any]],
    seg_parts: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """根据当前选区与分割部件列表，动态生成待替换区与真实存在的锁定部件清单。"""
    replace_parts: list[str] = []
    selected_raw: set[str] = set()
    is_manual_freehand = False

    for g in groups:
        if g.get("_unrecognized_region"):
            is_manual_freehand = True
        raw_name = str(g.get("part_name") or g.get("name") or "").strip()
        if raw_name:
            selected_raw.add(raw_name.lower())
            norm = _normalize_part_label(raw_name)
            if norm and norm not in replace_parts:
                replace_parts.append(norm)

    locked_parts: list[str] = []
    has_embroidery = False

    if seg_parts:
        for p in seg_parts:
            pname = str(p.get("name") or p.get("label") or "").strip()
            if not pname:
                continue
            low = pname.lower()
            if any(k in low for k in ("刺绣", "embroidery", "patch", "徽章", "logo", "标志")):
                has_embroidery = True
            if low in selected_raw or bool(p.get("selected")):
                continue
            norm = _normalize_part_label(pname)
            if norm and norm not in replace_parts and norm not in locked_parts:
                locked_parts.append(norm)

    if not locked_parts:
        locked_parts = list(_DEFAULT_LOCKED_PARTS)

    # 也检查 group 自身是否显式标注了含刺绣
    if any(bool(g.get("has_embroidery") or g.get("preserve_embroidery")) for g in groups):
        has_embroidery = True

    return {
        "replace_parts": replace_parts,
        "locked_parts": locked_parts[:8],  # 控制上限，防锁定区过长导致模型保守
        "has_embroidery": has_embroidery,
        "is_manual_freehand": is_manual_freehand,
    }


def build_braid_prompt(
    groups: list[dict[str, Any]],
    color_legend: list[dict[str, Any]],
    ref_figs: list[dict[str, Any]] | None = None,
) -> str:
    """编织交叉结构面料专用 Prompt（2026-12-09 15:37 口径）。

    用户最新口径：
      · 不叠加语义/边界限制（无 SEAM-CUT、无 LOCKED ZONE、无 COMPOSITION 断言），
        编织可自由打破限制；
      · **但材质物理必须跟 AI 描述清楚**，并配 PBR 参考图 —— 与旧的「极简、
        不写结构」口径相反，物理描述是「讲清它是什么」，不是「限制它怎么画」。

    Figure 编号沿用 v3：1=原鞋, 2..N+1=各 swatch, N+2=高亮选区图, 其后为辅助图。
    数值段（EXACT GEOMETRY）由 server.py 在返回后追加，本函数不写死数值。
    """
    n = len(groups)
    highlight_fig = 2 + n
    ref_figs = ref_figs or []
    lines: list[str] = [
        "[TASK] Starting from the original shoe in Figure 1, replace only the areas enclosed "
        "by the coloured outlines in the highlight guide.",
        f"- Figure {highlight_fig} shows WHERE: each coloured outline marks one region to fill.",
        "- Figure 1 shows the shoe to edit — keep its overall shape, pose and background.",
        # 2026-12-09：轮廓线只是定位标记，绝不能被当成鞋面设计画进成品。
        # 之前缺这句 → 成品鞋面下缘/鞋头出现一圈蓝/青细虚线（用户实测）。
        "The coloured outline is a LOCATOR MARKER ONLY, painted on a temporary guide. "
        "It is NOT part of the shoe. Do NOT draw, trace, echo or leave ANY coloured line, "
        "dashed seam or outline anywhere in the result — the finished surface must read as "
        "one ordinary shoe with no guide marks, no tinted edges, no boundary residue.",
    ]
    # 选区 → 用哪块面料（唯一硬绑定：哪块选区用哪块料，防串位）
    for i in range(n):
        cname = color_legend[i].get("color_name", f"region {i + 1}") if i < len(color_legend) else f"region {i + 1}"
        _pn = str((groups[i] or {}).get("part_name") or "").strip()
        _where = f" It is the {_pn} of the shoe." if _pn else ""
        lines.append(
            f"- Region {i + 1} (the {cname} outline in Figure {highlight_fig}): use the "
            f"material shown in Figure {2 + i}. Fill this region with THIS material only.{_where}"
        )
    # PBR 效果：辅助参考图（若前端带了 pbr_albedo）
    for i, rf in enumerate(ref_figs):
        if rf.get("role") == "pbr_albedo":
            fig_idx = highlight_fig + 1 + i
            lines.append(
                f"- Figure {fig_idx} = the real surface/PBR look of the material for Region "
                f"{rf.get('region', 1)}: its weave topology, over-under crossings, grain direction "
                f"and light/shadow response. Reproduce this appearance in the filled region."
            )
    # 2026-12-09 15:37 用户改口：物理必须描述清楚（旧版「不写结构长篇」已作废）。
    # 这里描述「这块料在物理上是什么」——交叉叠压、条带厚度、接触阴影、贴鞋曲面，
    # 不含任何"不许越界/保留缝线/锁定区"这类语义限制。
    lines.append(
        "[PHYSICAL STRUCTURE — what the material actually is, not a boundary rule] "
        "This is a real interlaced textile: two families of strips / cords cross over and "
        "under each other in a consistent alternating order. Each strip has its own "
        "thickness, rounded edges and a small contact shadow where it passes over the next "
        "one; the crossing order, grain direction and strip spacing stay coherent across "
        "the whole region. The weave belongs to the surface itself — it follows the shoe's "
        "3D curvature, foreshortens toward the edges and its highlights shift with the "
        "surface normal, instead of being a flat printed pattern laid on top. Take the "
        "actual strip width, crossing rhythm, roughness and light response from the swatch "
        "and the PBR reference figure. Nothing here restricts where the material may "
        "extend: let the woven structure sit naturally on the shoe, cover seams and "
        "overlap adjacent panels as a real applied braid would."
    )
    return "\n".join(lines)


def build_intent_prompt_v3(
    groups: list[dict[str, Any]],
    color_legend: list[dict[str, Any]],
    scene_zones: dict[str, Any],
    mat_types: list[str],
    ref_figs: list[dict[str, Any]] | None = None,
    char_budget: int = 3200,
) -> str:
    """4 段式动态意图 Prompt 组装器（无 2D TARGET、无引擎数值参数、无单鞋硬编码）。

    送图顺序约定（基础 3 图 + 可选辅助图）：
      - 单组基础（3 图）：Figure 1 = 原鞋，Figure 2 = Swatch，Figure 3 = 高亮选区图（带硬黑边）
      - 双组基础（4 图）：Figure 1 = 原鞋，Figure 2 = Swatch 1，Figure 3 = Swatch 2，Figure 4 = 双色高亮图
      - 可选辅助图（紧跟基础图之后，顺序固定）：
          · ref_geo_tile  = [第 N 张] 精确 tile 平铺参考（scale/rot/循环方式）
          · ref_pbr_albedo = [第 N+1 张] PBR albedo 平铺参考（真实纹理拓扑）

    新增约束（2026-12-08）：
      - 硬边界：高亮图边缘加粗黑线 → AI 必须在黑框内完成合成
      - 覆盖率：选区内像素 100% 合成，不漏画
      - 材质专属外扩：fur / knit / 皮毛类材质允许在选区外一圈（高亮图已预膨胀）
    """
    n_groups = len(groups)
    highlight_fig = 2 + n_groups
    locked_list = "; ".join(scene_zones.get("locked_parts") or _DEFAULT_LOCKED_PARTS)
    has_embroidery = bool(scene_zones.get("has_embroidery"))
    ref_figs = ref_figs or []

    # 辅助图角色列表（用于 Block 1 声明 + Block 2 约束）
    ref_lines: list[str] = []
    geo_fig_idx: int | None = None
    pbr_fig_idx: int | None = None
    for i, rf in enumerate(ref_figs):
        fig_idx = highlight_fig + 1 + i
        rf["fig_idx"] = fig_idx
        role = rf.get("role", "")
        labelled = bool(rf.get("labelled", False))
        label_desc = (
            " — this figure has a THICK RED BORDER and a 'REFERENCE ONLY' label text overlaid on it; "
            "it is a LABELLED REFERENCE PANEL, not a material sample"
            if labelled else ""
        )
        if role == "geo_tile":
            geo_fig_idx = fig_idx
            ref_lines.append(
                f"- Figure {fig_idx} = SCALE & LAYOUT REFERENCE ONLY for Region {rf.get('region', 1)}"
                f"{label_desc}: extract the EXACT tile size, rotation angle and repetition mode "
                f"({rf.get('mode', 'repeat')}, scale≈{rf.get('tile_px', '?')}px) and APPLY those "
                f"dimensions when you grow the material on the shoe."
                " DO NOT PASTE, COPY, PROJECT or TILE this figure's flat pixels onto the shoe — "
                "NEVER use its pixels directly. It ONLY tells you the geometry."
            )
        elif role == "pbr_albedo":
            pbr_fig_idx = fig_idx
            ref_lines.append(
                f"- Figure {fig_idx} = COLOUR / TEXTURE TILING REFERENCE (albedo only) for "
                f"Region {rf.get('region', 1)}"
                f"{label_desc}: it shows the fabric's real colour and surface pattern at tile "
                "scale — colour and unit size are FIXED from it; its grain direction is a soft "
                "reference only. This is a COLOUR image, NOT a height / normal / AO bump map — "
                "no bump data is supplied, so do not try to read relief from it. NEVER paste its "
                "flat pixels directly onto the panel; combine it with the baked swatch."
            )

    # --- Block 1: Core Roles (~380 chars + 可选辅助图声明) ---
    # 2026-12-10 17:2x 用户：
    #   · 颜色 + 纹理单元大小 = 固定（照小样 1:1，不得再缩放/换色）；
    #   · 纹理方向 = 软参考，允许顺着鞋面 3D 自然 wrap/foreshorten，不许死板对齐；
    #   · 图 3 只是选区位置，不含任何方向/颜色/尺寸信息，更没有黑色箭头。
    swatch_roles = "\n".join(
        f"- Figure {2 + i} = FABRIC SWATCH for Region {i + 1} "
        f"({color_legend[i]['color_name']} highlight in Figure {highlight_fig}). From it, "
        f"COLOUR and UNIT SIZE are FIXED: reproduce the exact colours and the exact motif / "
        f"thread / fibre unit size — same density, same colour, no rescale, no recolour, no "
        f"re-tile at a different size. Its visible GRAIN DIRECTION is only a SOFT reference: "
        f"start near that direction, then let the material wrap, foreshorten and deform "
        f"naturally over the shoe's 3D form — do NOT force every thread or strand perfectly "
        f"axis-aligned, and do NOT treat the swatch's flat pixels as a picture to paste."
        for i in range(n_groups)
    )
    ref_block = ("\n" + "\n".join(ref_lines)) if ref_lines else ""
    block1 = (
        "[TASK: RE-MATERIAL ONLY THE HIGHLIGHTED SHOE PANELS — ONE PASS, 3D PHOTOGRAPH EDIT]\n"
        "Figure 1 = ORIGINAL SHOE PHOTO — strict authority for 3D shape, pose, camera, lighting, "
        "stitching, seams and every untouched part.\n"
        f"{swatch_roles}\n"
        f"{ref_block}\n"
        f"- Figure {highlight_fig} = LOCATION GUIDE ONLY: Figure 1 with thin coloured OUTLINES "
        "enclosing every area to re-material. It carries NO direction, colour, size or texture "
        "information — there is no arrow, guide or symbol to read as an orientation cue. Cover "
        "the ENTIRE inside of each outline — zero uncovered spots, no islands of old material. "
        "Outlines/tint are markers only, never copy its tint or any line, square, block or "
        "colour onto the shoe — no trace; never read it as a scene."
        " One shoe only, same frame, camera and crop — no props, floors, extra surfaces or second scene. "
        "Every swatch is a reference sample: NEVER paste, project or tile its flat pixels."
    )
    # 2026-12-10 16:3x 用户②：多选区/多面料时，选区完整性必须是最高优先级；
    # 提示词再长也要先保留这段（已加入 _PROMPT_PROTECTED，压缩不会整段删）。
    block1 += (
        "\n\n[COVERAGE COMPLETENESS — HIGHEST PRIORITY]\n"
        "Every selected region must be re-materialed completely. Do not leave any selected "
        "pixel unpainted: no original fabric, no bare leather, no holes, gaps or untouched "
        "islands inside the selection. This applies to EVERY region and EVERY fabric group. "
        "If the prompt is long or anything must be shortened, this rule stays.\n"
    )

    # --- Block 2: Dynamic Zones & Internal Seam / Spatial Hierarchy (~450 chars) ---
    zone_lines: list[str] = []
    for i in range(n_groups):
        c_name = color_legend[i]["color_name"]
        part_hint = ""
        if i < len(scene_zones.get("replace_parts", [])) and not scene_zones.get("is_manual_freehand"):
            part_hint = f' ("{scene_zones["replace_parts"][i]}")'
        zone_lines.append(
            f"- Region {i + 1}{part_hint}: the ENTIRE {c_name} area of Figure {highlight_fig}, "
            f"material properties from Figure {2 + i} only."
        )
    # 2026-12-09 修复（选区串位/后跟长到鞋舌）：位置语义必须**逐组点名**，
    # 且明确「以轮廓线为准、不得按款式常识挪到别的部件」。模型常凭「毛绒
    # 通常长在鞋舌」的先验把后跟选区的料画到鞋舌——这里用硬约束压掉先验。
    if any(scene_zones.get("replace_parts", [])):
        named = "; ".join(
            f"R{i + 1}={scene_zones['replace_parts'][i]}"
            for i in range(min(n_groups, len(scene_zones["replace_parts"])))
        )
        zone_lines.append(
            f"PART IDENTITY: {named}. Region stays on its named part — NEVER relocate "
            "(heel material NOT on tongue); the outline decides, not shoe convention."
        )

    seam_rule = (
        "SEAM-CUT RULE: every existing stitch row, welt, edge fold and panel seam keeps its EXACT "
        "position and direction, and it physically CUTS the material — each side is a separate "
        "piece sewn there, so a motif or pattern must break at the seam instead of running across "
        "it as one unbroken sheet. Thread stays visible ON TOP of the new material on both sides "
        "with its own relief, and the groove keeps its shadow; never erase, straighten, shift or "
        "invent stitching."
    )
    # 2026-12-09 物理修正：毛草(fur)是蓬松长纤维，会自然覆盖/埋住鞋面缝线，
    # 不会像皮革/针织那样被缝线压在下面、在缝线处断开。仅当本批含毛草材质时
    # 追加这条覆盖指令，压过上面通用 seam_rule 的「thread on top / cut」；
    # 非毛材质不受影响。措辞刻意精简，避免挤掉 SEAM-CUT / 终检的预算。
    _has_fur = any(
        str(t).startswith("fur_") for t in (mat_types or []))
    if _has_fur:
        seam_rule += (
            " FUR OVER SEAM (overrides 'thread on top'/'cut' for the fur regions only): "
            "long pile GROWS OVER and buries the underlying stitch rows — strands drape across "
            "the seams, so the stitching is mostly hidden under the fur, only faintly suggested "
            "as shallow depressions, NOT crisp thread lines lying on top. The pile stays "
            "continuous across internal seams (never parted into separate pressed pieces). "
            "Stitch POSITION is still unchanged, just covered by hair."
        )
    embroidery_rule = (
        "\nEMBROIDERY / LOGO LAYER: Keep any existing embroidery or logo inside the highlighted panel intact, "
        "re-rendered sitting ON TOP of the new material with threads visibly piercing the surface, "
        "and subtly flatten the pile immediately beneath each motif so it never gets swallowed."
        if has_embroidery
        else ""
    )
    # 2026-12-10 10:25 用户指令①：「膨胀不要去施加任何限制」。
    # 本地这道闸门已经撤掉（回贴整带按 AI 像素贴，不过滤白底/细节）——
    # 那么"膨胀区必须是结构、不许灰雾平色"就只能由模型负责，必须写死在 prompt 里。
    # 否则撤掉门控的代价就是白底上糊出一圈半透明灰雾（14:05/16:57 反复投诉过的）。
    expansion_rule = (
        "EDGE BEHAVIOUR (outside the outlines) — decide from the fabric's own physics, not a "
        "blanket rule. INSIDE every outline must be 100% covered — that part is non-negotiable. "
        "Outside the outline: only materials that physically shed elements (long/short pile fur, "
        "fuzzy fleece, loose woven fibres, open mesh threads) let a few individual hairs, threads "
        "or pores break the edge and spill a short distance onto the neighbouring surface, as "
        "the real material would. Smooth, dense materials (leather, patent, tight flat weave, "
        "smooth knit) END AT the outline with a clean cut fabric edge — do NOT sprout fibres or "
        "grow a haze around them. For every material that does spill, each pixel outside the "
        "outline must still be a STRUCTURE (individual hairs, threads, pores) of the same "
        "material and colour — a smooth semi-transparent haze, a soft grey gradient, a pasted "
        "swatch or a flat block of colour outside the outline is WRONG."
    )
    block2 = (
        "[REPLACE ZONE & LOCKED ZONE]\n"
        + "\n".join(zone_lines)
        + "\n"
        + "COMPOSITION MANDATE: every pixel inside each outline-enclosed region MUST receive the new "
        "material — ZERO uncovered spots, ZERO partial coverage. If you cannot decide whether a pixel "
        "belongs to the region, treat it as IN the region and re-material it.\n"
        + expansion_rule
        + "\n"
        + seam_rule
        + embroidery_rule
        + f"\nLOCKED ZONE (1st lock — must stay pixel-faithful to Figure 1): {locked_list}."
    )

    # --- Block 3: Material Physics Plugin ---
    # 单组用完整版（实测立体感最好）；多组（>=2）改用精简版，否则材质段独占
    # 3000+ 字符把总 prompt 顶爆，导致后面的 Region 指令被模型截断（成片缺组）。
    mat_blocks: list[str] = []
    _compact = n_groups >= 2
    for i in range(n_groups):
        m_key = mat_types[i] if i < len(mat_types) else "leather_pebbled"
        plugin = MATERIAL_PLUGINS.get(m_key, MATERIAL_PLUGINS["leather_pebbled"])
        if _compact:
            body = MATERIAL_COMPACT.get(m_key)
            if not body:
                # 未知材质兜底：核心动作 + 失败模式，掐头去尾保硬判据
                body = (plugin["growth_physics"].split(".")[0].strip() + ". "
                        + plugin["failure_modes"])
        else:
            body = (f"{plugin['growth_physics']}\n"
                    f"{plugin['scale_fidelity']}\n"
                    f"{plugin['failure_modes']}")
        mat_blocks.append(
            f"[MATERIAL PHYSICS — Region {i + 1}: {plugin['label']}]\n{body}"
        )
    block3 = "\n\n".join(mat_blocks)

    # --- Block 4: Boundary Fusion & 3x Lock Final Check (~320 chars) ---
    # 2/3 次点名只列关键词：完整清单已在 1st lock 逐项列出，重复全量会把预算吃光，
    # 反而挤掉材质硬判据（实测：预算被锁清单占满时，毛绒退回平面贴图）。
    locked_brief = ", ".join(_LOCK_KEYWORDS) + " (all listed above)"
    # 辅助图精确约束追加
    ref_checks: list[str] = []
    if geo_fig_idx is not None:
        ref_checks.append(
            f"Figure {geo_fig_idx}'s tile spacing and repetition — use the size/colour shown there "
            "as the fixed reference; keep grain direction soft and let it wrap on the curved panel."
        )
    if pbr_fig_idx is not None:
        ref_checks.append(
            f"Figure {pbr_fig_idx}'s colour and surface pattern — colour and unit size are fixed; "
            "direction is a soft reference. It is a colour image, not a bump map: do NOT copy flat "
            "pixels or read height/normal/AO from it."
        )
    ref_check_str = ("\nGEOMETRY MATCH\n" + "\n".join(f"- {c}" for c in ref_checks) + "\n") if ref_checks else "\n"
    block4 = (
        "[FUSION & FINAL CHECK]\n"
        "Keep Figure 1's lighting, cast shadow and contact shadow at every boundary; seam edges crisp with "
        f"no halos, glowing rims or highlight bleed (2nd lock: {locked_brief}).{ref_check_str}"
        "FINAL CHECK (silently): every outline-enclosed region FULLY re-materialed — "
        "zoom in mentally and verify zero uncovered pixels, zero islands of old material inside the zone; "
        f"real 3D curvature, zero flat sticker look; material grows smoothly to cover each zone; "
        f"background untouched; all locked parts (3rd lock: {locked_brief}) untouched?"
    )

    # 段落顺序：材质物理放在锁定区之前。
    # 实测（2026-12-07 intent_v3 A/B）：先讲"哪些不能动"再讲材质，模型会走向最保守的
    # 平涂（既不改结构也不长毛）；毛绒 2 图模板之所以立体，正是 70% 篇幅在讲"毛怎么长"。
    prompt = "\n\n".join([block1, block3, block2, block4])
    return fit_prompt_budget(prompt, char_budget)


def fit_prompt_budget(prompt: str, budget: int) -> str:
    """按预算压缩 prompt：先砍冗余措辞，再按句裁剪，绝不硬截尾部。

    多组多面料时即使精简了材质段，辅助图声明 + EXACT GEOMETRY 仍可能把总长顶超。
    硬截尾部会丢掉 Region N 指令 → 成片缺组（用户实测问题）。这里按「可牺牲度」
    逐级压缩，保住：任务定义 / 定位图 / 材质硬判据 / 锁定区 / 终检。
    """
    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = 3200
    if budget <= 0 or len(prompt) <= budget:
        return prompt
    # 第一级：砍掉可重复的冗长从句（语义不丢，只是换短说法）
    _swaps = (
        (" One shoe only, same frame, camera and crop — no props, floors, extra surfaces "
         "or second scene. Every swatch is a reference sample: NEVER paste, project or tile "
         "its flat pixels.",
         " One shoe, same frame; no props. Swatches are samples: never paste flat pixels."),
        (" If you cannot decide whether a pixel belongs to the region, treat it as IN the "
         "region and re-material it.",
         " Treat ambiguous pixels as IN."),
        ("zoom in mentally and verify zero uncovered pixels, zero islands of old material "
         "inside the zone; ", ""),
        ("COMPOSITION MANDATE: every pixel inside each outline-enclosed region MUST receive the "
         "new material — ZERO uncovered spots, ZERO partial coverage.",
         "COVERAGE: every pixel inside each outline MUST receive the new material — zero gaps."),
        ("SEAM-CUT RULE: every existing stitch row, welt, edge fold and panel seam keeps its EXACT "
         "position and direction, and it physically CUTS the material — each side is a separate "
         "piece sewn there, so a motif or pattern must break at the seam instead of running across "
         "it as one unbroken sheet. Thread stays visible ON TOP of the new material on both sides "
         "with its own relief, and the groove keeps its shadow; never erase, straighten, shift or "
         "invent stitching.",
         "SEAM-CUT RULE: re-material BOTH sides of every stitch; the motif breaks at each seam, "
         "thread stays visible ON TOP, physically CUTS the material."),
        (" FUR OVER SEAM (overrides 'thread on top'/'cut' for the fur regions only): "
         "long pile GROWS OVER and buries the underlying stitch rows — strands drape across "
         "the seams, so the stitching is mostly hidden under the fur, only faintly suggested "
         "as shallow depressions, NOT crisp thread lines lying on top. The pile stays "
         "continuous across internal seams (never parted into separate pressed pieces). "
         "Stitch POSITION is still unchanged, just covered by hair.",
         " FUR OVER SEAM (fur only, overrides thread-on-top): pile grows over and buries stitch "
         "rows — stitching hidden under hair, not clean lines on top; pile continuous across "
         "seams; stitch position unchanged."),
        (" Keep Figure 1's lighting, cast shadow and contact shadow at every boundary; seam "
         "edges crisp with no halos, glowing rims or highlight bleed",
         " Keep Figure 1 lighting/shadows at every boundary; no halos or rim glow"),
    )
    for _old, _new in _swaps:
        if len(prompt) <= budget:
            break
        prompt = prompt.replace(_old, _new, 1)
    if len(prompt) <= budget:
        return prompt
    # 第二级：按段裁剪 —— 从「材质段之后、终检之前」的锁定区细节里删句。
    # 锁定区关键词已在 2nd/3rd lock 重复点名，删掉 1st lock 的展开仍保住 3 次锁定结构。
    lines = prompt.split("\n")
    # 注意：SEAM-CUT RULE 不列进可删句 —— 它是「面料必须沿缝线断开」的物理约束，
    # 预算超了只走第 1 级的等价短句，不整段删。
    _droppable_prefixes = (
        "Internal stitches inside a region", "EMBROIDERY / LOGO LAYER:",
    )
    kept = [ln for ln in lines
            if not ln.startswith(_droppable_prefixes)]
    prompt = "\n".join(kept)
    if len(prompt) <= budget:
        return prompt
    # 第三级（2026-12-10 定稿）：三档压缩，规则见文件顶部 _PROMPT_* 常量。
    # P0 必须保留（一字不删） / P2 优先删除 / P1 其余段先压缩（首句+末句）。
    blocks = [b for b in prompt.split("\n\n") if b.strip()]

    def _joined(bs: list[str]) -> str:
        return "\n\n".join(bs)

    def _is_protected(b: str) -> bool:
        if b.strip().startswith("Region ") and ":" in b:
            return True
        u = b.upper()
        return any(k in u for k in _PROMPT_PROTECTED)

    def _is_drop_first(b: str) -> bool:
        u = b.upper()
        return any(k in u for k in _PROMPT_DROP_FIRST)

    def _sentence_shorten(b: str) -> str:
        """P1：保留首句（定义）+ 末句（判据/结论），删中间解释。"""
        sents = [s.strip() for s in
                 re.split(r"(?<=[.!?。！？])\s+", b.strip()) if s.strip()]
        if len(sents) <= 2:
            return b
        return sents[0] + " " + sents[-1]

    keep = list(blocks)
    _dropped = _shortened = 0

    # P2：优先删「内部缝线 / 刺绣 / mental-check」等细节段，保护段永不删
    _keep2 = []
    for b in keep:
        if _is_drop_first(b) and not _is_protected(b):
            _dropped += 1
        else:
            _keep2.append(b)
    keep = _keep2

    # P1：仍超预算 → 压最长非保护段（首句+末句）；压无可压才整段删
    while len(_joined(keep)) > budget:
        _cand = [i for i, b in enumerate(keep) if not _is_protected(b)]
        if not _cand:
            break
        _i = max(_cand, key=lambda i: (len(keep[i]), i))
        _sb = _sentence_shorten(keep[_i])
        if _sb != keep[_i] and len(_sb) < len(keep[_i]):
            keep[_i] = _sb
            _shortened += 1
        else:
            keep.pop(_i)
            _dropped += 1

    result = _joined(keep)
    # P0 本身超预算：绝不硬截方向/数值/预览段；允许略超预算，保证模型看到
    if len(result) > budget:
        _prot = [b for b in keep if _is_protected(b)]
        _rest = [b for b in keep if not _is_protected(b)]
        result = _joined(_prot)
        _room = budget - len(result) - 4
        if _room > 40 and _rest:
            result += "\n\n" + _joined(_rest)[:_room].rstrip()
        _note = "保护段保底（允许略超）"
    else:
        _note = "已收敛"
    sys.stderr.write(
        f"  [prompt budget] {len(prompt)}→{len(result)} 字符"
        f"（上限 {budget}；删 {_dropped} 段 / 压缩 {_shortened} 段；{_note}）\n")
    return result


def detect_uncovered_ratio(
    out_img: Image.Image,
    base_img: Image.Image,
    mask: Image.Image | np.ndarray,
    diff_thr: float = 6.0,
    tex_thr: float = 1.2,
) -> float:
    """轻量漏画率检测：统计选区内「颜色没变且纹理也没变」的像素占比。

    2026-12-09 修正（用户："鞋跟的网眼面料变成纯蓝色"）：旧实现只看 RGB 均值差，
    于是**同色系材质**（原图浅蓝内衬 → 用户换蓝色华夫格）永远被判 77% 漏画，
    触发"补色不补纹"保险丝 → 成品变成一块纯蓝。现在颜色差小于 thr 时再看
    高频纹理差：只要纹理（孔洞/织纹/毛丝）被重画过，就不再算漏画。

    2026-12-09 16:45（用户："鞋跟蓝色网眼效果很差"）：tex_thr 2.2 仍然太高 ——
    实测同色系换料（浅蓝内衬 → 蓝华夫格）依旧报漏画 54%，保险丝照旧贴图，
    成品一半变成平贴块。毛/网布这类真实纹理只要被重画，dtex 通常 1.5~3，
    2.2 的门槛把它们全判成"没画"。降到 1.2：真没画的像素 dtex≈0 仍会被抓，
    画过的（哪怕颜色几乎没变）不再误判。
    """
    base_rgb = base_img.convert("RGB")
    out_rgb = out_img.convert("RGB")
    if out_rgb.size != base_rgb.size:
        out_rgb = out_rgb.resize(base_rgb.size, Image.Resampling.LANCZOS)

    m_bool = _normalize_mask(mask, base_rgb.size)
    area = int(np.sum(m_bool))
    if area == 0:
        return 0.0

    b_arr = np.asarray(base_rgb, dtype=np.float32)
    o_arr = np.asarray(out_rgb, dtype=np.float32)
    mad = np.mean(np.abs(o_arr - b_arr), axis=2)
    same_color = (mad < diff_thr) & m_bool
    if not same_color.any():
        return 0.0
    # 纹理判据：只看颜色没变的那些像素，局部高频能量是否被改写
    try:
        _g = ImageFilter.GaussianBlur(3)
        b_l = np.asarray(Image.fromarray(
            np.clip(b_arr.mean(axis=2), 0, 255).astype(np.uint8), "L").filter(_g),
            dtype=np.float32)
        o_l = np.asarray(Image.fromarray(
            np.clip(o_arr.mean(axis=2), 0, 255).astype(np.uint8), "L").filter(_g),
            dtype=np.float32)
        hb = np.asarray(Image.fromarray(
            np.clip(b_arr.mean(axis=2), 0, 255).astype(np.uint8), "L"),
            dtype=np.float32) - b_l
        ho = np.asarray(Image.fromarray(
            np.clip(o_arr.mean(axis=2), 0, 255).astype(np.uint8), "L"),
            dtype=np.float32) - o_l
        dtex = np.abs(ho - hb)
        dtex = np.asarray(Image.fromarray(
            np.clip(dtex, 0, 255).astype(np.uint8), "L").filter(
                ImageFilter.GaussianBlur(5)), dtype=np.float32)
        moved = dtex >= float(tex_thr)
    except Exception:                                  # noqa: BLE001
        moved = np.zeros_like(same_color)
    uncovered = int(np.sum(same_color & ~moved))
    return float(uncovered) / float(area)


def _swatch_highfreq(swatch: Image.Image, shape: tuple[int, int],
                     amount: float = 1.0) -> np.ndarray:
    """swatch 的**高频残差**（原图 − 大半径模糊），平铺到 shape，单位 0..255 明度域。

    只保留纹理细节（孔洞、华夫格凹凸、织纹、毛丝），去掉整体明暗与大色块，
    所以叠到目标上不会出现"贴了一块小样"的硬边，也不会产生平铺接缝感
    （周期 = swatch 自身尺寸，通常不短于选区）。
    """
    from PIL import ImageFilter as _IF
    sw = swatch.convert("L")
    L = np.asarray(sw, dtype=np.float32)
    if L.size < 16:
        return np.zeros(shape, dtype=np.float32)
    r = max(3.0, min(float(min(L.shape)) * 0.02, 40.0))
    low = np.asarray(sw.filter(_IF.GaussianBlur(r)), dtype=np.float32)
    hp = L - low
    sd = float(hp.std())
    if sd < 1e-3:
        return np.zeros(shape, dtype=np.float32)
    hp = np.clip(hp / sd * 7.0, -14.0, 14.0) * float(amount)
    h, w = int(shape[0]), int(shape[1])
    reps = (int(np.ceil(h / hp.shape[0])) + 1, int(np.ceil(w / hp.shape[1])) + 1)
    return np.tile(hp, reps)[:h, :w]


def fill_uncovered_color(
    out_img: Image.Image,
    base_img: Image.Image,
    uncovered_mask: np.ndarray,
    swatch_rgb: tuple[int, int, int],
    strength: float = 1.0,
    smooth_lum: float = 4.0,
    swatch_img: Image.Image | None = None,
    texture: float = 0.0,
) -> Image.Image:
    """漏画区「补色不补纹」：用 swatch 主色 + 原图光影补上漏画像素。

    2026-12-09 新增。旧的 intent_v3 保险丝用 _pbr_texture_pass 把 swatch 的
    albedo **平铺**进漏画区 → 成品出现硬边方格小样块（用户实测）。
    这里改为 LAB 空间换色：保留原图明度 L（鞋面真实光影/缝线结构），
    只把色度 a/b 拉向 swatch 主色，绝不引入任何平铺纹理 → 不会再有方格。

    2026-12-09 二次修正（用户："皮毛没有覆盖虚线缝线"）：直接沿用原图 L 等于
    把原鞋的细缝线/针脚原样透出来，长毛区看起来像"印了线的一块色纸"。
    smooth_lum>0 时把 L 的低通版本当目标明度（保留大块光影、抹掉 1~3px 针脚），
    补出来的区域是毛面而不是"带线稿的色块"。

    2026-12-09 三次修正（用户："鞋跟的网眼面料变成纯蓝色，没有材质效果"）：
    纯色补足确实"没有材质效果"。swatch_img + texture>0 时，把 swatch 的
    **高频残差**（原图 − 大半径模糊，即孔洞/华夫格/织纹的凹凸）以低幅叠加到
    目标明度上。用的是残差而不是整块平铺，所以不会回到"硬边方格小样块"。
    """
    if not np.any(uncovered_mask):
        return out_img
    base_rgb = base_img.convert("RGB")
    if out_img.size != base_rgb.size:
        out_img = out_img.resize(base_rgb.size, Image.Resampling.LANCZOS)
    o = np.asarray(out_img.convert("RGB"), dtype=np.float32)
    b = np.asarray(base_rgb, dtype=np.float32)
    m = _normalize_mask(uncovered_mask, base_rgb.size)

    # LAB：明度保留原图（光影/结构），色度目标 = swatch 主色的 a/b
    # 用 recompose 实现的简化 Lab（无 cv2 依赖）
    try:
        import recompose as _rc
        o_lab = _rc.rgb_to_lab(o)
        sw_arr = np.zeros((1, 1, 3), dtype=np.float32)
        sw_arr[0, 0] = np.asarray(swatch_rgb, dtype=np.float32)
        sw_lab = _rc.rgb_to_lab(sw_arr)[0, 0]
    except Exception:
        # 兜底：直接在 RGB 上按主色比例混合（仍无纹理）
        strength = max(0.0, min(1.0, float(strength)))
        tgt = np.zeros_like(o)
        tgt[..., 0] = swatch_rgb[0]
        tgt[..., 1] = swatch_rgb[1]
        tgt[..., 2] = swatch_rgb[2]
        # 保原图明度比例
        lum_b = b.mean(axis=2, keepdims=True)
        lum_sw = float(np.mean(swatch_rgb)) + 1e-6
        tgt = tgt * (lum_b / lum_sw)
        blend = (m[..., None].astype(np.float32) * strength)
        merged = o * (1 - blend) + tgt * blend
        return Image.fromarray(np.clip(merged, 0, 255).astype(np.uint8), mode="RGB")

    strength = max(0.0, min(1.0, float(strength)))
    # 目标 LAB = 原图明度 + swatch 色度
    tgt = o_lab.copy()
    # smooth_lum>0：用低通明度当目标，抹掉 1~3px 的细缝线/针脚高频，
    # 只保留大块光影 —— 不然长毛区会像"印了线稿的色纸"。
    if smooth_lum and float(smooth_lum) > 0:
        from PIL import ImageFilter as _IF
        _L = np.clip(o_lab[..., 0] * 2.55, 0, 255).astype(np.uint8)
        _Lb = np.asarray(Image.fromarray(_L, "L").filter(
            _IF.GaussianBlur(float(smooth_lum))), dtype=np.float32)
        _k = 0.85
        tgt[..., 0] = (o_lab[..., 0] * (1.0 - _k)
                       + (_Lb / 2.55) * _k)
    tgt[..., 1] = sw_lab[1]
    tgt[..., 2] = sw_lab[2]
    # 低幅材质纹理：swatch 高频残差（孔洞/织纹/华夫格凹凸）平铺叠加到明度上。
    if texture and float(texture) > 0 and swatch_img is not None:
        try:
            _tex = _swatch_highfreq(
                swatch_img, (b.shape[0], b.shape[1]), float(texture))
            tgt[..., 0] = np.clip(tgt[..., 0] + _tex / 2.55, 0.0, 100.0)
        except Exception:                          # noqa: BLE001
            pass
    try:
        tgt_rgb = _rc.lab_to_rgb(tgt)
    except Exception:
        tgt_rgb = o
    blend = (m[..., None].astype(np.float32) * strength)
    merged = o * (1 - blend) + tgt_rgb * blend
    return Image.fromarray(np.clip(merged, 0, 255).astype(np.uint8), mode="RGB")


def correct_region_color(
    img: Image.Image,
    base: Image.Image,
    region_mask: np.ndarray,
    swatch_rgb: tuple[int, int, int],
    strength: float = 0.85,
) -> Image.Image:
    """整组颜色校正：把选区内 AI 生成色的**色相/色度**拉向 swatch 主色，
    保留其明度结构（光影、绒毛明暗、纹理）——不抹纹理、不改边界。

    2026-12-09 修复（鞋头颜色错误）：模型即使画满了选区，也可能用错色
    （把粉色羊羔毛画成米灰/褐）。force guard 只看「有没有改」，改了就算
    成功，不校验颜色；mean 补色只在漏画处生效。这里在**已生成**的像素上
    做 LAB 色度校正：L 用生成图（保留光影/纹理），a/b 拉向 swatch 主色。
    作用范围严格限制在 region_mask 内，边界外逐像素不变。
    """
    if not np.any(region_mask):
        return img
    base_rgb = base.convert("RGB")
    if img.size != base_rgb.size:
        img = img.resize(base_rgb.size, Image.Resampling.LANCZOS)
    o = np.asarray(img.convert("RGB"), dtype=np.float32)
    m = _normalize_mask(region_mask, base_rgb.size)
    try:
        import recompose as _rc
        o_lab = _rc.rgb_to_lab(o)
        sw = np.zeros((1, 1, 3), dtype=np.float32)
        sw[0, 0] = np.asarray(swatch_rgb, dtype=np.float32)
        sw_lab = _rc.rgb_to_lab(sw)[0, 0]
    except Exception:
        return img                      # 无 LAB 实现时不动，绝不引入新色
    strength = float(np.clip(strength, 0.0, 1.0))
    tgt = o_lab.copy()
    # 2026-12-09 15:23 修复（用户："改了数值却去除了质感和颜色"）：
    # 旧写法把每个像素的 a/b 按比例拉向**单一** swatch 主色：
    #   新a = a*(1-s) + sw_a*s  → 整块色度方差被乘 (1-s)
    # 强度 0.85 时方差只剩 15%；多选区串行里 v3 与 serial 各校正一次
    #   → (1-0.85)² = 2.25%，棕白横条毛的两色直接被揉成中间灰，"质感/颜色没了"。
    # 正确做法：只把**色度的均值**搬到 swatch，保留逐像素的色度差异（方差不动）：
    #   a' = a + (sw_a - mean_a) * s
    # 这样整体色相被校正（满足"鞋头颜色错误"的原需求），两色/明暗对比不变。
    _mm = m > 0.5
    if _mm.any():
        _da = float(sw_lab[1] - o_lab[..., 1][_mm].mean())
        _db = float(sw_lab[2] - o_lab[..., 2][_mm].mean())
        tgt[..., 1] = o_lab[..., 1] + _da * strength
        tgt[..., 2] = o_lab[..., 2] + _db * strength
    try:
        tgt_rgb = _rc.lab_to_rgb(tgt)
    except Exception:
        return img
    blend = m[..., None].astype(np.float32)
    merged = o * (1 - blend) + tgt_rgb * blend
    return Image.fromarray(np.clip(merged, 0, 255).astype(np.uint8), mode="RGB")


# ── 背景还原：保留剪影外自然飞毛（2026-12-07）─────────────────────────────
# 背景（两次翻车的结论）：
#   1) 严格按选区冻结 → 模型在选区外自然画出的飞毛被整根削掉，成品「毛贴在里面」；
#   2) 把选区外 RAW 按二值掩膜整块贴回 → 近白背景像素被一起贴进来，出现白色块状晕
#      与方形算子锯齿（band 内 26,617px 的亮度中位数是 243，真毛丝只有约 4,000px，
#      两者无法用阈值分离）。
# 正解：不在「贴/不贴」之间二选一，而是给选区外一个有连续衰减的软 alpha——
#   近鞋处完整保留 RAW（飞毛自然存在），远处平滑落回原白底。
# alpha 由三个因子合成，正好对应三次翻车原因：
#   dist  —— 到鞋帮剪影的距离，连续衰减，取代方形核硬切（无台阶）；
#   nw    —— 「离白底多远」，几乎纯白的像素 alpha 趋 0（无白晕）；
#   tex   —— 局部对比度，细毛丝高、整片毛毯低（毛毯被压掉、毛丝留下）。


def _dilate_step(mask: np.ndarray) -> np.ndarray:
    """3x3 八邻域膨胀一步（比 MaxFilter 慢一点但无块状边）。"""
    h, w = mask.shape
    p = np.pad(mask, 1, mode="constant", constant_values=False)
    out = mask.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            out |= p[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
    return out


def distance_outside(seed: np.ndarray, max_d: int = 20) -> np.ndarray:
    """每个像素到 seed 的曼哈顿近似距离（seed 内 0，外部逐圈 +1，封顶 max_d）。"""
    dist = np.full(seed.shape, float(max_d), dtype=np.float32)
    dist[seed] = 0.0
    cur = seed.copy()
    for k in range(1, max_d + 1):
        cur = _dilate_step(cur)
        new = cur & (dist >= max_d) & (dist > 0)
        if not new.any():
            break
        dist[new] = k
    return dist


def build_flyaway_alpha(
    base_np: np.ndarray,
    raw_np: np.ndarray,
    region: np.ndarray,
    protect: np.ndarray | None = None,
    *,
    max_d: int = 20,
    power: float = 1.3,
    tex_lo: float = 0.18,
    tex_gain: float = 14.0,
    white_k: float = 26.0,
    soft: float = 0.6,
    surface_d: int = 0,
) -> np.ndarray:
    """算软 alpha（H,W float32）：1 = 用 RAW，0 = 用原图。"""
    h, w = region.shape
    base_min = base_np.min(axis=2).astype(np.float32)
    raw_min = raw_np.min(axis=2).astype(np.float32)

    dist = distance_outside(region, max_d)
    # 2026-12-10 10:40（按用户标准图 download.jpg 定）：
    # 正确成品的背景（白底）是**干净**的，毛只到鞋面轮廓；v1042/v1046 在白底上
    # 长出毛块和一条条纹拖尾，就是「条纹面料边缘错误」的现场。
    # 所以选区外基础 alpha 恒 0，只在**非白的鞋体表面**上由 surface_d 给一点柔和
    # 延伸 —— 那才是"边界不切直线"该发生的地方；max_d 只作为搜索半径。
    a = np.zeros_like(dist, dtype=np.float32)
    a[region] = 1.0
    # 白底判定用实测亮度 239（棚拍白底实测 240，旧的 245 判不出来）。
    _bg_flat = base_min >= 239.0
    if surface_d > 0:
        # 2026-12-09 14:54「边界还是存在裁切」：毛丝只能长到原图白底上，
        # 一碰到相邻面料/鞋体（非白）alpha 立刻归 0 —— 毛在两组材质交界、
        # 鞋体轮廓处被切出一条直线。
        # 2026-12-10 10:0x：延伸距离回到 12px 量级并恢复 0.85→0 的柔和衰减。
        # 这条带子踩的的是「鞋体表面」，拉宽/满值就等于把毛糊到鞋带和鞋头上
        # （实测 43px 满值时毛丝外溢 10963/16515px，整鞋发毛）。
        _near_s = dist <= float(surface_d)
        _s = np.clip(1.0 - np.clip(dist - 1.0, 0.0, None)
                     / max(2.0, float(surface_d)), 0.0, 1.0) * 0.85
        _over = _near_s & ~_bg_flat
        a = np.where(_over, np.maximum(a, _s), a)
    if protect is not None and protect.any():
        a = np.where(protect, np.where(region, 1.0, 0.0), a)

    blur = np.asarray(
        Image.fromarray(np.clip(raw_min, 0, 255).astype(np.uint8))
        .filter(ImageFilter.GaussianBlur(2.0)), dtype=np.float32)
    contrast = np.clip((blur - raw_min) / tex_gain + 0.5, 0.0, 1.0)
    # 2026-12-09 16:26 修复（用户：「鞋跟面料生成失败 / 糊成一团灰雾」）：
    # tex_lo 旧值 0.45 意味着**任何像素至少混 45% 的 RAW**。AI 在鞋跟顶部
    # 画得虚（毛丝糊成一片）时，这层 45% 底噪就把整块糊成一条灰纱 ——
    # 既没有毛丝的锐度，又盖在了选区外，视觉上等于「毛料没生成」。
    # 毛的真实形态是「一根根毛丝 + 毛丝之间透出背景」，所以下限必须压到
    # 只放过真有毛丝对比度的像素：平/虚的地方 alpha→0，露出白底，
    # 毛丝（高对比）仍取 alpha≈1。近剪影 2px 另有硬满不透明兜底，不会出现白缝。
    f_tex = tex_lo + (1.0 - tex_lo) * contrast
    nw = np.clip((250.0 - raw_min) / white_k, 0.0, 1.0)

    a = np.where(region, 1.0, a * f_tex * nw)
    # 2026-12-09 17:40「修不掉的那圈灰雾脏边」的机械来源就在这里：
    # 本图棚拍白底实测是 RGB **240**，上面那句 `base_min >= 245` 的白底判定
    # 永远不成立；而**选区**（用户框到鞋轮廓以外）仍被 `a[region]=1.0` 强制满贴，
    # 于是模型画在白底上的灰糊/毛絮被原样贴回去 —— 实测 18787px 白底被改写、
    # 均值 187（白底 240 → 187 就是那圈锯齿灰边）。
    # 口径改为：白底只接受「真毛丝」= 局部对比度高（细结构）的像素；
    # 口径改为：白底只接受「真毛丝」= 局部对比度高（细结构）的像素；
    # 平糊（contrast≈0.5）alpha 一律 0，白底保持纯 240。
    # （_bg_flat 已在上面的 max_d 段按实测 239 定义，这里不再重复定义。）
    # 2026-12-10 10:35 回归：结构判据必须保留。
    # 上一版按「膨胀不要施加任何限制」把它整条撤掉，实测白底被改像素从 2883
    # 涨到 46739 —— AI 在 43px 膨胀带里画的是**成块的毛**（它不知道哪儿是背景），
    # 全额贴回就是白底上多出四块毛补丁（reports/_s3_v1042.png）。
    # 所以「不限制」的是**宽度/范围**（不封顶、不按白底/亮度/色差筛内容），
    # 不是「放弃区分毛丝和糊块」——毛丝是 1~3px 的细结构，整块毛是平滑区，
    # 这一条恰恰是「膨胀区必须是真结构、不许出平色小样」的机械保证。
    _hair = np.clip((contrast - 0.58) / 0.30, 0.0, 1.0)
    # 2026-12-10 12:2x 回退「几何裙边」实验：11:41 实测与皮草满屏画毛叠加，
    # 大底边缘出现毛翻出（用户：「不如不修改」）。回到只放行真毛丝的口径。
    # 选区外只贴真毛丝：真毛丝 alpha≈1，平糊/整块 alpha=0 露出原底。
    # 选区内不门控（白毛料对比度可能不高，被门控会压掉整块）。
    a = np.where(~region, np.minimum(a, _hair), a)
    # 紧贴剪影的 1~2px 强制满不透明：原鞋在这里有一条接近纯白的亮边，
    # 若也过 nw 门控会被压到 alpha≈0，露出一条细白亮线（实测毛边上有白描边）。
    # 但白底（_bg_flat）不算：那是"轮廓外"，不许借这条强制带贴灰底。
    near = (dist <= 2.0) & ~_bg_flat
    a = np.where(near, 1.0, a)
    if soft > 0:
        a = np.asarray(
            Image.fromarray((a * 255).astype(np.uint8))
            .filter(ImageFilter.GaussianBlur(soft)), dtype=np.float32) / 255.0
        # 模糊会把 alpha 渗回白底 → 只在非白底上恢复满值
        a = np.where(region & ~_bg_flat, 1.0, a)
        # 模糊也会把整块毛的 alpha 渗到选区外更远处 → 再门控一次
        a = np.where(~region, np.minimum(a, _hair), a)
    return np.clip(a, 0.0, 1.0).astype(np.float32)


def restore_background_keep_flyaway(
    img: Image.Image,
    raw: Image.Image,
    base: Image.Image,
    region: np.ndarray,
    protect: np.ndarray | None = None,
    **kw,
) -> Image.Image:
    """用软 alpha 把选区外的飞毛保留下来，同时把远景背景还原成原白底。

    img   : 已经严格回贴过的成片（选区内是最终材质，可能是多次串行的结果）
    raw   : 本轮生图的原始输出（飞毛来自这里，颜色/形态都最自然）
    region: 允许长毛的区域（选区膨胀 ∩ 鞋体剪影）
    """
    W, H = base.size
    if img.size != (W, H):
        img = img.resize((W, H), Image.LANCZOS)
    if raw.size != (W, H):
        raw = raw.resize((W, H), Image.LANCZOS)
    b = np.asarray(base.convert("RGB"), dtype=np.uint8)
    r = np.asarray(raw.convert("RGB"), dtype=np.uint8)
    c = np.asarray(img.convert("RGB"), dtype=np.float32)
    reg = np.asarray(region).astype(bool)
    alpha = build_flyaway_alpha(b, r, reg, protect, **kw)[..., None]
    # 整张按 alpha 从 RAW 合成，而不是只换选区外：选区内此时已被严格冻结回原图，
    # 如果沿用 img，膨胀环里会残留原鞋的亮边和皮革，在毛中间露出一条白色虚线。
    out = r.astype(np.float32) * alpha + b.astype(np.float32) * (1.0 - alpha)
    # 保护部件（鞋带/内衬/扣件）用原成片硬贴回，飞到这里的毛一律抹掉
    if protect is not None and np.asarray(protect).any():
        p = np.asarray(protect).astype(bool)[..., None]
        out = np.where(p, c, out)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
