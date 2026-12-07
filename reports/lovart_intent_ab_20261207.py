#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""lovart_intent_ab — 同一张鞋、同一块面料、同一组图，只换提示词写法。

arm engineer : 当前项目的工程指令写法（图号 / MOTIFS 数字 / mask 语言 / 被动清单）
arm intent   : Lovart GPT Image 2.6 基准的意图写法（部件名锚缝线 / 两图职责 /
               曲率函数 / 主动空间关系 / 锁定区配平 / 禁平铺）

两臂都只送 3 张图：Figure1=原鞋, Figure2=荔枝纹 swatch, Figure3=皮革选区。
不经过 server.py 的任何后处理，纯比提示词。
"""
import argparse
import io
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import gen_api  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

OUT = ROOT / "reports" / "lovart_intent_ab"
BASE = ROOT / "reports" / "_viamarte_base.png"
MASK = ROOT / "reports" / "_viamarte_mask_leather.png"
SWATCH = ROOT / "web" / "fabrics" / "leather_lychee_orange.jpg"

# Lovart 提示词里逐字列出的四个裁片组 + 两处同类材质补全。
PARTS = ("toe bumper / toe wrap, eyestay panels flanking the lacing, "
         "side saddle and quarter panels, heel counter, leather collar edging, "
         "and the leather trim running down to the midsole")
LOCKED = ("the off-white chunky rubber sole with its VM embossing, side grooves and "
          "anti-slip tread; the white perforated mesh toe box and mesh tongue; the thick "
          "braided woven laces and their exact tying pattern; the gold metal eyelets; the "
          "rhinestone-encrusted gold V logo on the side panel; every existing stitch line, "
          "seam and needle-sewn detail; the pale-grey studio background, the soft cast "
          "shadow, and the original lighting direction and intensity")


def arm_engineer() -> str:
    """当前工程模板的浓缩写法。"""
    return f"""[TASK: REPLACE FABRIC IN THE MARKED WHITE AREAS — ONE PASS, IMAGE EDIT]
Figure 1 = ORIGINAL SHOE PHOTO. Figure 2 = fabric SWATCH. Figure 3 = MASK (white=fabric, black=keep).

[THINGS TO AVOID]
A. The mask figure is a WORK INSTRUCTION, not image content. Output a clean product photo.
B2. COVER THE WHOLE WHITE AREA, right up to the mask edge, no leftover original strip.
B3. Keep boundaries free of dark outlines; contact shadow should read as soft shading.
D. KEEP THE SHOE'S CONSTRUCTION AS A GUIDE. Every sole tread, groove, embossed logo, stitch row,
   seam, eyelet, panel edge in Figure 1 is best kept as drawn. Avoid carving, smoothing, adding,
   removing or relocating structural details.
E. Avoid relighting or re-rendering the whole shoe.

[HOW TO EXECUTE]
1. Find the WHITE mask pixels in Figure 3; place Figure 2's swatch into them using the build
   order below. Take the TARGET's motif count, angle and density as reference, then render
   real surface relief: lychee cells with dark fissures, small broken highlights on crowns,
   dark valleys, compressed where the surface turns away. Keep every seam, stitch and outline
   from Figure 1 in place.
2. Render the transition band at the boundary: carry fabric up to the line with a natural seam
   shadow; grey feather pixels at the mask edge still belong to the region.
3. Keep every BLACK pixel close to Figure 1.

[BUILD ORDER]
  Region "orange lychee pebbled leather": SWATCH Figure 2, MASK Figure 3 (white 15.4% of frame).
    MATERIAL = orange lychee pebbled leather (leather)
    MOTIFS ≈ 21 across × 21 down (match TARGET).

FINAL CHECK: swatch placed in every white pixel? original hidden? motif count right? every sole
tread, stitch, eyelet and outline close to Figure 1 — and everything outside the mask unchanged?"""


def arm_intent() -> str:
    """Lovart 基准的意图写法。"""
    return f"""Edit image 1 — the cream-white low-top lace-up sneaker studio product photo — by
re-materialing ONLY its leather upper panels, using the orange-red lychee pebble-grain leather
shown in image 2.

Figure 1 = geometry and identity authority. Figure 2 = material and colour authority.
Figure 3 = the leather panels, marked so you know which parts are editable; treat it as a
work instruction, not image content.

REPLACE ZONE (the only area to be re-rendered): {PARTS}. Convert all of these into the exact
orange-red lychee pebbled leather of image 2: identical hue, chroma, surface sheen and grain
structure to that swatch, nothing else. The colour words are only a semantic label — the real
fidelity comes from image 2's actual pixels, not from adjectives.

LOCKED ZONE (must remain unchanged, pixel-faithful to image 1): the shoe's silhouette,
proportion, perspective, camera angle and framing; {LOCKED}. The boundary of each leather
panel is anchored to the STITCH LINE and the sewn construction edge, not to colour similarity —
the cream mesh and the pale leather have close values, so never group them by colour.

MATERIAL FUSION REQUIREMENTS: the lychee grain must wrap the true 3D curvature of each panel —
nodule scale reads larger and clearer on flat areas, and compresses, stretches and foreshortens
naturally across the toe curve, the heel radius and the side bulge. Keep the grain at a realistic
lychee-leather scale for this viewing distance: nodules clearly legible but never oversized,
never tiled, never repeating as a flat pattern. There is NO motif grid — grain size follows the
swatch, spacing stays irregular, varied granule size, wandering rows, never aligned into a
regular lattice or honeycomb. At every panel junction add a natural pressed-edge shadow and a
slight rolled leather thickness so the new leather meets the mesh, the laces, the sole and the
stitching convincingly — a seam is two edges with thickness, not a soft gradient. The rhinestone
V logo and the gold eyelets must sit ON TOP of the new orange leather with correct contact
shadow and unchanged metal sparkle — give them an explicit layer position so they are not
dissolved as colour patches. Every existing stitch line is a reference: the grain runs around it,
never over it.

Absolutely no texture-tiling seams, no sticker-like flat overlay, no paint-bucket recolor, and
no orange colour bleed onto the white mesh, the laces, the sole, the background or the logo.

Render as photorealistic commercial product photography, with the same sharpness, micro-contrast
and detail level as the source image."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="engineer,intent")
    ap.add_argument("--size", default="2K")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    base = Image.open(BASE).convert("RGB")
    swatch = Image.open(SWATCH).convert("RGB")
    mask = Image.open(MASK).convert("RGB")
    images = [base, swatch, mask]

    arms = [x.strip() for x in a.arms.split(",") if x.strip()]
    prompts = {"engineer": arm_engineer, "intent": arm_intent}

    cfg = gen_api.load_config(None)
    rows = []
    for arm in arms:
        prompt = prompts[arm]()
        t0 = time.time()
        try:
            out, info = gen_api.generate(
                images, prompt, cfg, timeout=300, retry=1,
                image_size=a.size, total_timeout=420, aspect_ratio="1:1")
        except Exception as e:  # noqa: BLE001
            print(f"[{arm}] FAIL {type(e).__name__}: {str(e)[:200]}")
            rows.append(dict(arm=arm, ok=False, error=f"{type(e).__name__}: {e}"))
            continue
        wall = round(time.time() - t0, 1)
        tag = f"{arm}"
        out.save(OUT / f"final_{tag}.png")
        (OUT / f"prompt_{tag}.txt").write_text(prompt, encoding="utf-8")
        row = dict(arm=arm, ok=True, wall=wall, prompt_chars=len(prompt),
                   upstream=info.get("upstream"), path=info.get("upstream_path"))
        rows.append(row)
        print(f"[{arm}] ok {wall}s chars={len(prompt)} path={info.get('upstream_path')}")

    (OUT / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    # 拼图
    ims = [("base (original)", base)]
    for r in rows:
        if r.get("ok"):
            ims.append((f"arm {r['arm']}", Image.open(OUT / f"final_{r['arm']}.png").convert("RGB")))
    if len(ims) >= 2:
        h = 700
        th = []
        for t, im in ims:
            im = im.resize((int(im.width * h / im.height), h), Image.LANCZOS)
            th.append((t, im))
        W = sum(i.width for _, i in th) + 16 * (len(th) - 1)
        canvas = Image.new("RGB", (W, h + 34), "white")
        dr = ImageDraw.Draw(canvas)
        x = 0
        for t, im in th:
            canvas.paste(im, (x, 34))
            dr.text((x + 8, 12), t, fill=(0, 0, 0))
            x += im.width + 16
        canvas.save(OUT / "compare.png")
        print("saved", OUT / "compare.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
