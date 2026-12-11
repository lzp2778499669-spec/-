#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""验证模型差异：严格按 Lovart 接口形态（只传图1+图2，无 mask、无后处理）。

三臂都直连当前 gen_api 配置的生图后端（实测 NARWHAL），只换 prompt：
  a) intent  : 项目意图模板的浓缩版（结构权威/材质属性/飞毛判据）
  b) minimal : 极简白话 —— 把图2的毛长到图1鞋面上
  c) strands : 强制单根毛丝 + 轮廓飞毛判据

若三臂都出平面贴图 → 证明是 NARWHAL 模型能力问题，prompt 无解。
若某臂出立体毛丝 → 证明是 prompt 问题，回到模板继续改。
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

OUT = ROOT / "reports" / "model_diff_probe"
BASE = ROOT / "reports" / "_nuosmiq_base.png"
SWATCH = ROOT / "web" / "fabrics" / "fur_silver_long.jpg"


def arm_intent() -> str:
    return """Edit image 1 — the light-blue German trainer sneaker studio product photo — by
re-materialing ONLY its leather upper panels with the silver-grey long-pile fur shown in image 2.

Image 1 = geometry and identity authority: keep the exact shoe silhouette, perspective, camera,
sole with its brown tread, laces, blue velcro strap, white heel tab, every stitch line, the
cast shadow and the studio background, all pixel-faithful.

Image 2 = material authority for PROPERTIES ONLY: colour, pile length, fibre thickness and
density. Image 2 is a FLAT swatch photographed from above — it is a reference sample, NOT a
picture to paste, project or tile onto the shoe. Do NOT copy its flat pixels. Instead GROW the
same fur fresh as real three-dimensional strands standing out of the panels, following their
curvature and the studio light.

The single most important test: individual hairs must be VISIBLE as separate strands with
their own tips, especially along the upper silhouette and panel edges, where hairs break the
outline against the background and catch the light one by one. If the surface reads as a
smooth fuzzy photograph with no resolvable strands or flyaway edge, the result has FAILED.
Build a dense mass of fine hairs with real volume: length and direction vary between clumps,
gaps between clumps stay dark, piles cast tiny self-shadows, light breaks into scattered glints
along individual strands. At the boundary a few stray hairs cross over, so the edge is soft and
irregular. Every stitch line stays visible on top of the fur on both sides. No flat plush print,
no velvet texture pasted on, no tiling, no paint-bucket recolour, no colour bleed onto the sole,
laces, velcro, heel tab or background. Photorealistic commercial product photography."""


def arm_minimal() -> str:
    return """Replace the light-blue leather upper of the shoe in image 1 with the silver-grey
long fur from image 2. Keep the sole, laces, velcro strap, white heel tab, stitching and
background unchanged. The fur must look like real fluffy fur, not a flat pattern."""


def arm_strands() -> str:
    return """Edit image 1 (the blue German trainer shoe): cover only its blue upper panels with
long silver-grey fur like image 2. Draw visible individual hairs — you must be able to see
separate thin hair strands and their tips, sticking out along the shoe's top outline and edges.
Hairs overlap and cast tiny shadows on each other. Dark gaps between hair clumps. Some loose
hairs stick out past the seam edges into the air. Do NOT make a flat grey fuzzy picture or a
printed fur texture. Keep the brown sole, blue laces, blue velcro strap, white heel, all stitching
and the white background exactly as in image 1."""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="intent,minimal,strands")
    ap.add_argument("--size", default="2k")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    base = Image.open(BASE).convert("RGB")
    swatch = Image.open(SWATCH).convert("RGB")
    images = [base, swatch]  # 严格 2 图，和图1/图2 对应

    cfg = gen_api.load_config(None)
    print("backend:", cfg.get("provider"), cfg.get("model"), cfg.get("api_base"))

    prompts = {"intent": arm_intent, "minimal": arm_minimal, "strands": arm_strands}
    rows = []
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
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
        out.save(OUT / f"final_{arm}.png")
        (OUT / f"prompt_{arm}.txt").write_text(prompt, encoding="utf-8")
        rows.append(dict(arm=arm, ok=True, wall=wall, prompt_chars=len(prompt),
                         upstream=info.get("upstream")))
        print(f"[{arm}] ok {wall}s chars={len(prompt)}")

    (OUT / "results.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    ims = [("base (original)", base)] + [
        (f"arm {r['arm']}", Image.open(OUT / f"final_{r['arm']}.png").convert("RGB"))
        for r in rows if r.get("ok")]
    if len(ims) >= 2:
        h = 700
        th = [(t, im.resize((int(im.width * h / im.height), h), Image.LANCZOS)) for t, im in ims]
        W = sum(i.width for _, i in th) + 16 * (len(th) - 1)
        c = Image.new("RGB", (W, h + 34), "white")
        dr = ImageDraw.Draw(c)
        x = 0
        for t, im in th:
            c.paste(im, (x, 34))
            dr.text((x + 8, 12), t, fill=(0, 0, 0))
            x += im.width + 16
        c.save(OUT / "compare.png")
        print("saved", OUT / "compare.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
