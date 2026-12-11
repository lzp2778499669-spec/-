#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""intent_v3 归因实验：3 图退化到底是「图数」还是「4 段式 prompt」造成的。

单变量对照（同一鞋 / 同一 swatch / 同一高亮图）：
  arm 3img_furprompt : [原鞋, swatch, 高亮图] + INTENT_TWO_IMAGE_FUR_PROMPT（只变图数）
  arm 3img_hl_second : [原鞋, 高亮图, swatch] + 同一 prompt（图序变体：高亮图不在最后）

判读：
  3img_furprompt 立体 → 退化来自 v3 的 4 段式 prompt（毛丝硬判据被稀释）；
  3img_furprompt 仍平 → 退化来自第 3 张二维标注图本身，高亮方案在 3 图上不可行。
"""
import argparse
import ast
import sys
import time
from pathlib import Path

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import gen_api  # noqa: E402

OUT = ROOT / "reports" / "intent_v3_attrib"
BASE = ROOT / "reports" / "_nuosmiq_base.png"
SWATCH = ROOT / "web" / "fabrics" / "fur_silver_long.jpg"
OVERLAY = ROOT / "reports" / "intent_v3_probe" / "fig3_overlay.png"


def load_const(name: str) -> str:
    """从 server.py 里取字符串常量，避免 import server 触发行级初始化。"""
    src = (ROOT / "server.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id == name:
                    return ast.literal_eval(node.value)
    raise KeyError(name)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="3img_furprompt,3img_hl_second")
    ap.add_argument("--size", default="2k")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    base = Image.open(BASE).convert("RGB")
    swatch = Image.open(SWATCH).convert("RGB")
    overlay = Image.open(OVERLAY).convert("RGB")
    fur_prompt = load_const("INTENT_TWO_IMAGE_FUR_PROMPT")

    arms = {
        "3img_furprompt": [base, swatch, overlay],
        "3img_hl_second": [base, overlay, swatch],
    }
    cfg = gen_api.load_config(None)
    print("backend:", cfg.get("provider"), cfg.get("model"))

    rows = []
    for arm in [x.strip() for x in a.arms.split(",") if x.strip()]:
        t0 = time.time()
        try:
            out, info = gen_api.generate(
                [im.copy() for im in arms[arm]], fur_prompt, cfg,
                timeout=300, retry=1, image_size=a.size, total_timeout=420,
                aspect_ratio="1:1")
        except Exception as e:  # noqa: BLE001
            print(f"[{arm}] FAIL {type(e).__name__}: {str(e)[:160]}")
            rows.append(dict(arm=arm, ok=False))
            continue
        wall = round(time.time() - t0, 1)
        out.save(OUT / f"final_{arm}.png")
        rows.append(dict(arm=arm, ok=True, wall=wall, prompt_chars=len(fur_prompt),
                         upstream=info.get("upstream")))
        print(f"[{arm}] ok {wall}s")

    ims = [("original", base)]
    ims += [(r["arm"], Image.open(OUT / f"final_{r['arm']}.png").convert("RGB"))
            for r in rows if r.get("ok")]
    h = 720
    th = [(t, im.resize((int(im.width * h / im.height), h), Image.LANCZOS)) for t, im in ims]
    W = sum(i.width for _, i in th) + 14 * (len(th) - 1)
    c = Image.new("RGB", (W, h + 36), "white")
    dr = ImageDraw.Draw(c)
    x = 0
    for t, im in th:
        c.paste(im, (x, 36))
        dr.text((x + 8, 14), t, fill=(0, 0, 0))
        x += im.width + 14
    c.save(OUT / "compare.png")
    print("saved", OUT / "compare.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
