#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fabric_prompts —— 每个面料分类预埋一套完整提示词模板（数据驱动，零外部依赖）。

2026-12-07：把「材质专属写法」从 server.py 的 4 套全局常量（通用 intent / intent_fur /
2图 fur / 2图 knit）扩展为按细分类一组一套。骨架沿用已验证的 intent 写法：
    Figure 1 = 几何与身份权威；Figure 2 = 材质与颜色权威；
    白区整体覆盖 + 内部缝线两侧都换；锁定区三次点名；施工单不带颗粒数字。
只有「MATERIAL FUSION REQUIREMENTS」段随分类改写为该材质的真实物理，避免
用皮革的 grain 写法去画毛绒/网布/针织导致退化成平面贴图。

对外接口
--------
FOUR_IMAGE : dict[str, str]   每类完整 4 图 intent 模板（含占位符）
TWO_IMAGE  : dict[str, str]   2 图直连模板（fur / knit；其它类可按需回填）
prompt_for(mtype, override="")      取该类 4 图模板；override 非空优先
two_image_prompt_for(mtype, override="")  取该类 2 图模板
material_segment(mtype)             取该类 FUSION 段（多组拼接用）
merge_multi(group_types)            多组不同分类时的骨架 + 多材质段拼接
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# 共享骨架（与 server.py 的 WEIGHT_DIRECT_PROMPT_INTENT 结构一致）
# ---------------------------------------------------------------------------
_HEAD = """[TASK: RE-MATERIAL ONLY THE NAMED PANELS — ONE PASS, IMAGE EDIT]
Edit Figure 1 by re-materialing ONLY its upper panels, using the {label} swatch in
Figure 2. Figure 1 = geometry and identity authority. Figure 2 = material and colour authority:
identical hue, chroma, surface sheen and surface structure to that swatch, nothing else — the
colour words are only a semantic label, the real fidelity comes from Figure 2's pixels.

{group_figures}

REPLACE ZONE: the entire white mask area of the target figure, including EVERY stitched
sub-panel inside it — the toe box, the side quarters, the heel, and any panel divided by an
internal seam. An internal stitch line is a DETAIL TO KEEP, NOT a border that splits the
region: re-material the panels on BOTH sides of every internal stitch. Only the mask's outer
edge and the named locked parts (mesh, laces, sole, eyelets, logo) define where the material
stops. Do not leave any part of the white area in its original colour because a seam runs
through it. The region's outer boundary follows the sewn construction edge, not colour
similarity — a pale panel and a cream mesh panel can have close values, so never group them
by colour.

LOCKED ZONE (must remain unchanged, pixel-faithful to Figure 1): the shoe's silhouette,
proportion, perspective, camera angle and framing; the sole with its embossing, grooves and
tread; every panel that is not the assigned material; the laces and their exact tying pattern;
all metal eyelets; any logo or decorative emblem; every existing stitch line, seam and
needle-sewn detail; the background, the cast shadow, and the original lighting direction and
intensity. Each of these is named again below in the fusion rules: a detail named three times
(locked / fusion / avoid) is a stable boundary; a detail named once tends to dissolve.

"""

_TAIL = """
Absolutely no texture-tiling seams, no sticker-like flat overlay, no paint-bucket recolour, and
no colour bleed onto the mesh, the laces, the sole, the background or the logo. Render as
photorealistic commercial product photography, with the same sharpness, micro-contrast and
detail level as the source image.

NO HALO: never paint a glow, halo, bright rim, outline or colour fringe (especially cyan or
blue) along the boundary of the white mask. The new material simply continues into the
neighbouring panel and the original seam / contact shadow does the separating work.

{hard_lock}

FINAL CHECK (silently): is the WHOLE white area covered, including the toe box and both sides
of every internal seam — no original-colour panel left because a stitch divides it? every
locked part — sole, laces, eyelets, logo, mesh, stitching, background — still as Figure 1?
the surface reads as the correct material with natural, non-repeating structure? boundaries
read as real seams with thickness? is there any glow or colour fringe at the mask edge?"""

# ---------------------------------------------------------------------------
# 每类专属材质融合写法（完整成段的英文指令，可直接替换骨架的 FUSION 段）
# ---------------------------------------------------------------------------
_FUSION = {}

# 兜底类：不预设是皮革，只要求「忠实跟随样块本身的材质与表面结构」。
# 用于系统识别不出细分类、落到 default 的图，避免凭空长出皮革粒面。
_FUSION["default"] = """MATERIAL FUSION REQUIREMENTS (material-neutral — follow the swatch): the
surface must reproduce whatever material the swatch actually shows — leather, suede, textile,
synthetic, rubber or other — with its own true surface structure, sheen and scale. Take the
structure, grain/weave/nap/pore character and gloss level DIRECTLY from the swatch; do NOT
assume leather, do NOT invent pebbled grain, and do NOT impose any material the swatch lacks.
Let that structure wrap the true 3D curvature of each panel — compress, stretch and foreshorten
naturally over curves, heel radii and side bulges — at a realistic scale for this viewing
distance: clearly legible but never oversized, never tiled, never a repeating flat pattern,
never aligned into a regular lattice. Keep spacing irregular and varied as in the swatch. At
every panel junction add a natural pressed-edge shadow and a slight rolled thickness so the new
material meets the neighbouring parts, the laces, the sole and the stitching convincingly — a
seam is two edges with thickness, not a soft gradient. Any logo or eyelet must sit ON TOP of the
new material with correct contact shadow and unchanged metal sparkle — give it an explicit layer
position so it is not dissolved as a colour patch. Every stitch line is a reference: the surface
structure runs around it, never over it."""

_FUSION["leather"] = """MATERIAL FUSION REQUIREMENTS (full-grain / pebbled leather): the grain
must wrap the true 3D curvature of each panel — nodule scale reads larger and clearer on flat
areas, and compresses, stretches and foreshortens naturally across curves, heel radii and side
bulges. Keep the grain at a realistic scale for this viewing distance: clearly legible but
never oversized, never tiled, never repeating as a flat pattern. There is NO motif grid — grain
size follows the swatch, spacing stays irregular, varied granule size, wandering rows, never
aligned into a regular lattice or honeycomb. At every panel junction add a natural pressed-edge
shadow and a slight rolled thickness so the new leather meets the mesh, the laces, the sole and
the stitching convincingly — a seam is two edges with thickness, not a soft gradient. Any logo
or eyelet must sit ON TOP of the new leather with correct contact shadow and unchanged metal
sparkle — give it an explicit layer position so it is not dissolved as a colour patch. Every
stitch line is a reference: the grain runs around it, never over it."""

_FUSION["suede"] = """MATERIAL FUSION REQUIREMENTS (suede / napped leather): the surface is a
dense, short, velvety nap — a fine uniform fuzz standing only a fraction of a millimetre proud
of the panel — NOT pebbled grain, NOT long fur, NOT a smooth hide. There is no mirror highlight:
light is absorbed and breaks into a soft, broad sheen that shifts with the nap direction, with
subtle tonal patches where the nap lies one way or another. Keep the nap direction consistent
with the swatch and flowing with the panel, and let it lie denser at seam edges. Colour reads
slightly deeper where the nap is compressed and lighter where it catches the light; never paint
hard specular dots or glossy streaks. At every panel junction the suede meets the neighbouring
material with a soft but definite edge and a faint rolled thickness, never a gradient bleed.
Any logo or eyelet sits ON TOP with its own contact shadow and unchanged metal sparkle. Every
stitch line stays visible on top of the nap on both sides; the nap parts slightly along it."""

_FUSION["patent"] = """MATERIAL FUSION REQUIREMENTS (patent / vernished leather): the surface is
smooth, glassy and high-gloss with a clear coat — long, sharp, continuous mirror streaks and a
crisp highlight that follows the panel's curvature, NOT pebbled grain, NOT matte, NOT a fuzzy
nap. Keep the swatch's exact colour and the glassy sheen intensity; the highlight is a narrow,
well-defined band that bends with the form and breaks at seams, not a broad soft glow. Reflections
must belong to the studio light already in Figure 1 — do not invent new lamps, windows or
coloured reflections. Keep the surface perfectly smooth at this viewing distance: no orange-peel
bumps, no grain nodules, no tiling, no scratches unless the swatch has them. At every panel
junction the patent leather has a crisp edge with a thin bright rim and a pressed contact shadow;
never let the gloss bleed onto the mesh, laces, sole or background. Any logo or eyelet sits ON TOP
with an unchanged sparkle and its own contact shadow. Every stitch line stays visible on top of
the glossy surface on both sides."""

_FUSION["pu"] = """MATERIAL FUSION REQUIREMENTS (synthetic / PU leather): the surface carries a
fine, regular-but-natural grain — smaller and more even than full-grain leather, with a subtle
uniformity that reads as manufactured, but never a perfect repeating lattice or a printed dot
grid. Keep the grain scale and sheen exactly as the swatch: a slight, even satin glow rather than
the deep irregular nodules of genuine hide. The texture compresses and foreshortens across
curves and heel radii, never tiled or stretched into alignment. At every panel junction add a
thin pressed-edge shadow and a slight rolled thickness; the synthetic skin meets the mesh, laces
and sole as a real layered material, not a colour change. Any logo or eyelet sits ON TOP with
correct contact shadow and unchanged metal sparkle. Every stitch line stays visible on top of the
surface on both sides; the grain runs around it."""

_FUSION["rubber"] = """MATERIAL FUSION REQUIREMENTS (rubber / moulded): the surface is dense,
matte-to-satin and slightly yielding, with a fine moulded micro-texture — shallow, even dimples
or a soft matte skin — NOT leather grain, NOT glossy patent, NOT fabric weave. Light falls as a
soft, even diffuse sheen with a faint edge roll-off; there is no sharp mirror highlight and no
fuzzy halo. Keep the moulded texture continuous across adjacent panels and let it compress
naturally where the form turns away; no tiling seams, no repeating emboss unless the swatch has
it. At every panel junction the rubber meets the neighbouring material with a clean, slightly
rounded edge and a soft contact shadow; keep the existing grooves and embossing from Figure 1
unchanged, adding no new relief. Any logo or eyelet sits ON TOP with correct contact shadow and
unchanged sparkle. Every stitch line stays visible on top of the rubber on both sides."""

_FUSION["mesh"] = """MATERIAL FUSION REQUIREMENTS (open knit mesh): the defining feature is OPEN
PORES — a visible network of interlaced yarns with real holes between them, through which the
darker inner layer or shadow is glimpsed. Keep the pores open; do NOT fill them with a flat
print, do NOT paint the mesh as an opaque sheet, and do NOT invent new holes beyond the swatch's
own structure. The yarn network compresses and foreshortens across the toe curve and side bulge,
and each yarn catches a small broken highlight along its crown while the pores stay dark. Preserve
the mesh's exact hole size, yarn thickness and colour contrast from the swatch. At the boundary
with leather or synthetic panels, the mesh ends at a clean bound edge with a slight rolled
thickness and a soft contact shadow; never let it bleed onto those panels. Any logo or eyelet
sits ON TOP with correct contact shadow. Every stitch line stays visible on top of the mesh on
both sides; the yarns part around it."""

_FUSION["canvas"] = """MATERIAL FUSION REQUIREMENTS (canvas / woven textile): the surface is a
tight plain or twill weave of thick, matte yarns — a clearly readable over-under interlacing with
a slightly coarse, dry hand, NOT a smooth leather, NOT a glossy surface, NOT an open mesh. Keep
the weave structure, yarn thickness and colour exactly as the swatch; individual threads catch
tiny broken highlights on their crowns while the crossings stay in soft shadow. The weave bends
and compresses with the panel's 3D curvature, never tiled or aligned into a perfect repeating
grid beyond what the swatch shows. Light is absorbed with a broad soft falloff — no mirror
highlight, no glossy sheen. At every panel junction the canvas ends with a visible cut edge, a
slight rolled thickness and a faint stray-fibre halo; it meets leather, sole and laces as a real
layered fabric, never a colour patch. Any logo or eyelet sits ON TOP with correct contact shadow.
Every stitch line stays visible on top of the canvas on both sides."""

_FUSION["denim"] = """MATERIAL FUSION REQUIREMENTS (denim / twill cotton): the surface is a coarse
cotton twill with a visible diagonal rib, dyed unevenly so the warp reads a shade lighter than
the weft — NOT a flat uniform blue, NOT leather, NOT a glossy surface. Keep the diagonal twill
direction, yarn coarseness and the swatch's exact wash/fade pattern: subtle lighter wear along
raised edges and seams, deeper indigo in recesses, no invented distress or holes. The twill
compresses and foreshortens across curves; highlights are tiny and broken on yarn crowns, the
overall finish is matte with a faint fibrous bloom. At every panel junction the denim ends with a
visible cut edge, a slight rolled thickness and short stray fibres; it meets leather, sole and
laces as a real layered fabric. Any logo, rivet or eyelet sits ON TOP with correct contact shadow
and unchanged metal sparkle. Every stitch line — especially the characteristic contrast topstitch
— stays visible on top of the denim on both sides."""

_FUSION["fur"] = """MATERIAL FUSION REQUIREMENTS (this is a real three-dimensional pile, NOT a flat
fuzzy picture): the single most important test — individual hairs must be VISIBLE as separate
strands with their own tips, especially along the panel's silhouette and edges, where hairs break
the outline against the background and catch the light one by one. If the surface reads as a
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
sparkle — give it an explicit layer position so it is not buried in the fur. Every stitch line
is a reference: the pile is parted around it, never painted over it, and it reads on top of the
fur on BOTH sides of the seam."""

_FUSION["knit"] = """MATERIAL FUSION REQUIREMENTS (knitted textile / jacquard): the defining feature
is real knit structure — visible interlocking loops and, if the swatch has them, raised rib
columns in a second tone. Treat the swatch as the SAME piece of cloth cut and scaled to the panel:
keep its stitch shape, two-tone contrast, loop width ratio and internal proportions unchanged;
shrink the whole motif uniformly to shoe scale, never redesign it into coarser stripes or denser
ribs. The dark ribs sit RECESSED between raised, pillowy cream loop bands; deepen the shadow in
those channels so the relief is tangible without changing their colour. Loops catch tiny broken
highlights on their tips; the finish is light-absorbing and matte — no smooth semi-gloss leather
sheen, no broad mirror reflection. The motif bends, wraps and foreshortens over the toe curve and
heel radius and stays continuous across adjacent panels, reading as one piece of knitting.
EMBROIDERY / DECALS — MUST SURVIVE INTACT (same-colour motifs are the #1 failure mode): any
character, patch or logo on the upper keeps its exact position, size, angle, colour and count,
re-rendered as satin-stitch embroidery sitting ON TOP of the knit with threads piercing the loops;
flatten the knit into a LOW-PILE GROUND under every motif so a light face and its fine outline stay
crisp against the yarn. At the boundary the knit ends with a visible cut edge, a slight rolled
thickness and a faint stray-fibre halo. Any lace, strap or trim that is itself pile is PILE, not
knit — keep its soft pile texture, never convert it to the knit."""


_JUNCTION_RULE = (
    "every stitch line's POSITION and RELIEF (but its colour must follow the newly\n"
    "applied material on BOTH sides of the seam, so no pale uncovered strip remains);\n"
    "ANY narrow welt, piping, folded edge or bound trim that runs ALONG the shared border\n"
    "between two re-materialed panels is ALSO part of the assigned material — recolour it\n"
    "to match the swatch on its adjacent side. Never leave a grey/green/white original-colour\n"
    "strip along a mask intersection; only laces, eyelets and the sole stay pixel-locked.")


def _build(label: str, fusion: str) -> str:
    head = _HEAD
    # 2026-12-07 junction fix：mesh 解绑 + 缝线/压边颜色跟随对所有模板生效。
    # 只对 mesh 做时，皮革/网眼相交处皮革那侧仍读「mesh 锁死 + 缝线原样保留」，
    # 交界就永远留一条原色缝边。锁死清单里的 mesh 只锁选区外；选区内要重画。
    head = head.replace(
        "the named locked parts (mesh, laces, sole, eyelets, logo) define where the material\n"
        "stops. Do not leave any part of the white area in its original colour because a seam runs",
        "the named locked parts (laces, sole, eyelets, logo) define where the material\n"
        "stops. Mesh panels OUTSIDE the white mask stay pixel-locked; mesh INSIDE the white\n"
        "mask IS the assigned material and MUST be re-rendered from the swatch — never keep\n"
        "its original pixels. Do not leave any part of the white area in its original colour because a seam runs")
    head = head.replace(
        "every existing stitch line, seam and\nneedle-sewn detail;",
        _JUNCTION_RULE)
    return (head.replace("{label}", label)
            + fusion + "\n" + _TAIL).replace("{label}", label)


# leather / fur 的 4 图模板：与 server.py 的 WEIGHT_DIRECT_PROMPT_INTENT /
# WEIGHT_DIRECT_PROMPT_INTENT_FUR 逐字一致 —— 这两套经过 Via Marte / NUOSMIQ A/B
# 实测验证，保持原样可确保「预埋模板」上线后这两类零行为变化。
_LEATHER_VERIFIED = """[TASK: RE-MATERIAL ONLY THE NAMED PANELS — ONE PASS, IMAGE EDIT]
Edit Figure 1 by re-materialing ONLY its leather upper panels, using the leather swatch in
Figure 2. Figure 1 = geometry and identity authority. Figure 2 = material and colour authority:
identical hue, chroma, surface sheen and grain structure to that swatch, nothing else — the
colour words are only a semantic label, the real fidelity comes from Figure 2's pixels.

{group_figures}

REPLACE ZONE: the entire white mask area of the target figure, including EVERY stitched
sub-panel inside it — the toe box, the side quarters, the heel, and any panel divided by an
internal seam. An internal stitch line is a DETAIL TO KEEP, NOT a border that splits the
region: re-material the panels on BOTH sides of every internal stitch. Only the mask's outer
edge and the named locked parts (laces, sole, eyelets, logo) define where the leather
stops. Mesh panels OUTSIDE the white mask stay pixel-locked; mesh INSIDE the white mask IS
the assigned leather and MUST be re-rendered from the swatch — never keep its original
pixels. Do not leave any part of the white area in its original colour because a seam runs
through it. The region's outer boundary follows the sewn construction edge, not colour
similarity — a pale leather panel and a cream mesh panel can have close values, so never
group them by colour.

LOCKED ZONE (must remain unchanged, pixel-faithful to Figure 1): the shoe's silhouette,
proportion, perspective, camera angle and framing; the sole with its embossing, grooves and
tread; every non-leather panel (mesh, knit, textile) OUTSIDE the white mask; the laces and
their exact tying pattern; all metal eyelets; any logo or decorative emblem; every stitch
line's POSITION and RELIEF (but its colour must follow the newly applied leather on BOTH sides
of the seam, so no pale uncovered strip remains); ANY narrow welt, piping, folded edge or bound
trim along a shared panel border is ALSO the assigned material — recolour it to match the
swatch; never leave a grey/green/white strip along a mask intersection; only laces, eyelets
and the sole stay pixel-locked; the background, the cast shadow, and the original lighting
direction and intensity. Each of these is named again below in the fusion rules: a detail named three times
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

_FUR_VERIFIED = """[TASK: RE-MATERIAL ONLY THE NAMED PANELS — ONE PASS, IMAGE EDIT]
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
edge and the named locked parts (laces, sole, eyelets, logo) define where the pile stops.
Mesh panels OUTSIDE the white mask stay pixel-locked; mesh INSIDE the white mask IS the
assigned pile and MUST be re-rendered from the swatch — never keep its original pixels.
Do not leave any part of the white area in its original colour because a seam runs through it.
The region's outer boundary follows the sewn construction edge, not colour similarity — a pale
fur panel and a cream mesh panel can have close values, so never group them by colour.

LOCKED ZONE (must remain unchanged, pixel-faithful to Figure 1): the shoe's silhouette,
proportion, perspective, camera angle and framing; the sole with its embossing, grooves and
tread; every non-fur panel (mesh, knit, textile); the laces and their exact tying pattern;
all metal eyelets; any logo or decorative emblem; every stitch line's POSITION and RELIEF
(but its colour must follow the newly applied pile on BOTH sides of the seam, so no pale
uncovered strip remains) — a stitch running INSIDE the region stays visible while BOTH of its
neighbouring panels still receive the fur; ANY narrow welt/piping along a shared border is
ALSO the assigned material; never leave a grey/green/white strip along a mask intersection;
the background, the cast shadow, and the original lighting direction and intensity. Each of these is named again below in the fusion rules: a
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
sparkle — give it an explicit layer position so it is not buried in the fur. Every stitch line
is a reference: the pile is parted around it, never painted over it, and it reads on top of the
fur on BOTH sides of the seam.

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

# 每类完整 4 图 intent 模板（default 与皮革同源，作为兜底）
FOUR_IMAGE = {
    # 兜底改为材质中性版：不再指向逐字验证的皮革原文（见 2026-12-07 逐类审阅）。
    "default": _build("material", _FUSION["default"]),
    "leather": _LEATHER_VERIFIED,
    "suede": _build("suede", _FUSION["suede"]),
    "patent": _build("patent leather", _FUSION["patent"]),
    "pu": _build("synthetic leather", _FUSION["pu"]),
    "rubber": _build("rubber", _FUSION["rubber"]),
    "mesh": _build("open mesh", _FUSION["mesh"]),
    "canvas": _build("canvas", _FUSION["canvas"]),
    "denim": _build("denim", _FUSION["denim"]),
    "fur": _FUR_VERIFIED,
    "knit": _build("knitted textile", _FUSION["knit"]),
}

# 2 图直连模板：与 server.py 的 INTENT_TWO_IMAGE_* 一致（此处独立存一份，
# 避免 fabric_prompts -> server 的循环 import）。只服务 fur / knit 两类。
TWO_IMAGE_FUR = """Edit image 1 — the sneaker in the studio product photo — by
covering ONLY its upper panels with the long-pile fur shown in image 2.

Image 1 = geometry and identity authority: keep the exact shoe silhouette, perspective, camera
angle, every stitch and seam, the outsole and midsole with their tread and grooves, all laces,
straps, eyelets, logos and hardware, the cast shadow and the studio background, all pixel-faithful.

Image 3 (when present) = the SAME frame as image 1 with a translucent tint marking WHERE the
panels to be re-covered are. Use it only to locate those panels; the fur itself comes from
image 2's material properties, drawn fresh on image 1's geometry.

One shoe only, same frame, same camera and crop — no props, no floor, no platform, no second
surface, no added background scene.

Image 2 = material authority for PROPERTIES ONLY: colour, pile length, fibre thickness and
density. Image 2 is a FLAT swatch photographed from above — it is a reference sample, NOT a
picture to paste, project or tile onto the shoe. Do NOT copy its flat pixels. Instead GROW the
same fur fresh as real three-dimensional strands standing out of the panels, following their
curvature and the studio light.

Draw visible individual hairs — separate thin strands with their own tips, standing upright
along the INSIDE of every panel edge and the shoe's upper outline, so the boundary reads as a
fine irregular fur fringe rather than a clean stamped line. Keep all hairs WITHIN the upper
panels, and TERMINATE them exactly where the upper ends: at the collar opening rim, at the
heel-tab seam, and at the sole edge. No fibres inside the shoe opening, none curling over the
collar edge, none on the heel tab — the lining, collar rim and heel tab keep their appearance
exactly as in image 1. Do not draw hairs over the background,
the sole, the laces or the straps. Hairs overlap
and cast tiny shadows on each other; dark gaps sit between clumps; a few loose hairs lie across
the seam edges. Length and direction vary
between clumps — never one even combed nap, never a repeating pattern. Pile compresses where the
panel turns away and is fuller on flat faces. Any lace, strap, eyelet or logo stays ON TOP of the
fur with a correct contact shadow, never buried. Every stitch line stays visible on top of the
fur on both sides. The upper's panel seams physically CUT the fur: each side is a separate
piece sewn there, the pile is pressed and parted along the seam, and the fur never bridges a
seam as one unbroken sheet.

Absolutely no flat grey fuzzy picture, no printed fur texture, no velvet pasted on, no tiling,
no paint-bucket recolour, no colour bleed onto the sole, laces, straps, logos or background.
Render as photorealistic commercial product photography with the same sharpness as image 1."""

TWO_IMAGE_KNIT = """Edit image 1 — the sneaker in the studio product photo — by re-covering ONLY the marked region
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

TWO_IMAGE = {
    "fur": TWO_IMAGE_FUR,
    "knit": TWO_IMAGE_KNIT,
}

# 2 图链路的材质段（给非 fur/knit 类临时切到 2 图时拼一句，避免空 FUSION）
_TWO_IMAGE_FALLBACK_NOTE = (
    "\n\nMATERIAL NOTE: match the swatch in image 2 exactly — its colour, surface structure "
    "and sheen — and render that material fresh on image 1's upper panels, wrapping the real "
    "3D curvature, with no flat print or tiled repeat. Keep every locked part pixel-faithful."
)


def prompt_for(mtype: str | None, override: str = "") -> str:
    """取该类完整 4 图模板；override 非空优先（前端/配置里的自定义全文）。"""
    if isinstance(override, str) and override.strip():
        return override
    return FOUR_IMAGE.get(mtype or "default") or FOUR_IMAGE["default"]


def two_image_prompt_for(mtype: str | None, override: str = "") -> str:
    """取该类 2 图模板；override 非空优先；未预埋类回退 fur 模板 + 材质提示。"""
    if isinstance(override, str) and override.strip():
        return override
    base = TWO_IMAGE.get(mtype or "")
    if base:
        return base
    return TWO_IMAGE_FUR + _TWO_IMAGE_FALLBACK_NOTE


def material_segment(mtype: str | None) -> str:
    """取该类 FUSION 段原文（多组拼接用）。"""
    return _FUSION.get(mtype or "") or _FUSION["leather"]


def merge_multi(group_types: list[str]) -> str:
    """多组不同分类时的骨架 + 各组材质段拼接。

    每组段落带 REGION 标签，明确「哪一组用哪种材质物理」，避免一次多组时
    所有组都被同一段（如皮革 grain）覆盖。占位符与单组模板一致。
    """
    segs = []
    for i, t in enumerate(group_types):
        segs.append(f"REGION {i + 1} — {t or 'material'}:\n" + material_segment(t))
    fusion = ("MATERIAL FUSION REQUIREMENTS — PER REGION (each region follows ONLY its own "
              "material rules below; never apply one region's structure to another):\n\n"
              + "\n\n".join(segs))
    return (_HEAD.replace("{label}", "assigned")
            + fusion + "\n" + _TAIL)


def summary() -> str:
    return (f"[分类提示词] 4图 {len(FOUR_IMAGE)} 类 / 2图 {len(TWO_IMAGE)} 类；"
            f"占位符完整 {all('{group_figures}' in t and '{hard_lock}' in t for t in FOUR_IMAGE.values())}")
