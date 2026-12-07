#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""f04（2 组 2 材质）在「完整提示词」下的重跑 + 织纹回注 A/B。

背景：f04 旧产物把皮革铺成橙红「鳞片」，疑似两处来源之一：
  ① 精简提示词里的 "Place SWATCH at full opacity ... Build the fabric's REAL relief
     from its swatch"，让小样被当贴图放大；
  ② texture_lock（_texture_fidelity_pass）把面料高频回注盖在模型光影上。
本轮 ① 已恢复完整模板，故跑两臂把 ② 也分离出来：
  lock_on  = texture_lock=True（当前默认）
  lock_off = texture_lock=False（纯模型 + 兜底）
用法：python reports/f04_promptfix_ab_20261204.py
"""
from __future__ import annotations

import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import sample_matrix as SM          # noqa: E402
import quality_metrics as QM        # noqa: E402

OUT = HERE / "f04_promptfix"
ARMS = (("lock_on", True), ("lock_off", False))


def load_srv():
    import importlib.util
    spec = importlib.util.spec_from_file_location("srv_f04", ROOT / "server.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv_f04"] = m
    spec.loader.exec_module(m)
    return m


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="lock_on,lock_off",
                    help="逗号分隔：lock_on / lock_off")
    ap.add_argument("--tag", default="", help="产物后缀，避免覆盖")
    ap.add_argument("--no-ao", action="store_true", help="不送 AO/RELIEF 图")
    ap.add_argument("--serial", default="",
                    help="非空则显式传 serial_groups（true/false）")
    a = ap.parse_args()
    want = tuple(x.strip() for x in a.arms.split(",") if x.strip())
    arms = tuple((t, l) for t, l in ARMS if t in want)

    OUT.mkdir(exist_ok=True)
    srv = load_srv()
    item = next(m for m in SM.M if m["id"] == "f04")
    base = SM.load_base(item["base"])
    masks = SM.part_masks(item["base"])
    gs_gen, _, used = SM.build_groups(item, masks, base.size, for_preview=False)

    # 每组的目标色（用于算铺料/画错色）
    tgts = []
    for g in gs_gen:
        sw = srv.Handler._decode_image(g["fabric"])
        tgts.append((np.asarray(used[len(tgts)], dtype=bool), srv._median_rgb(sw)))

    rows = []
    for tag, lock in arms:
        t0 = time.time()
        print(f"[f04 {tag}] 请求中… texture_lock={lock}", flush=True)
        body = {"module": "fabric", "base": SM.b64url(base), "groups": gs_gen,
                "quality": "2k", "weight_direct": True, "texture_lock": lock,
                "pbr_local": False, "color_mode": False}
        if a.serial:
            body["serial_groups"] = a.serial.lower() in ("1", "true", "yes")
        if a.no_ao:
            body["send_ao_relief"] = False
        d = SM.post("/api/generate", body, timeout=1800)
        if not d.get("ok"):
            print(f"  失败：{d.get('msg')}")
            continue
        raw = Image.open(io.BytesIO(base64.b64decode(
            d["image_raw"].split(",", 1)[-1]))).convert("RGB").resize(base.size, Image.LANCZOS)
        fin = Image.open(io.BytesIO(base64.b64decode(
            d["image"].split(",", 1)[-1]))).convert("RGB").resize(base.size, Image.LANCZOS)
        sfx = (a.tag or "") + tag
        raw.save(OUT / f"raw_{sfx}.png")
        fin.save(OUT / f"final_{sfx}.png")

        met = {}
        for gi, (m, tgt) in enumerate(tgts):
            pf, sep = srv.painted_fraction(raw, base, m, tgt)
            wrong, wi = srv.painted_wrong_color(raw, base, m)
            met[f"g{gi}"] = dict(paint=round(pf, 4), sep=round(sep, 2),
                                 changed=wi["changed"], de_p90=wi["de_p90"],
                                 wrong=int(wrong))
        row = dict(arm=tag, texture_lock=int(lock), wall_s=round(time.time() - t0, 1),
                   serial=d.get("serial_mode"), groups_ok=d.get("groups_ok"), **met)
        rows.append(row)
        print("  " + json.dumps(row, ensure_ascii=False), flush=True)

    (OUT / "ab.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")

    # 三联对比：base / lock_on / lock_off
    ims = [("raw_base", base)]
    for tag, _ in arms:
        p = OUT / f"final_{(a.tag or '') + tag}.png"
        if p.exists():
            ims.append((tag, Image.open(p).convert("RGB")))
    if len(ims) >= 2:
        h = 620
        thumbs = [(im.resize((int(im.width * h / im.height), h), Image.LANCZOS), t)
                  for t, im in ims]
        w = sum(t.width for t, _ in thumbs) + 20 * (len(thumbs) - 1)
        canvas = Image.new("RGB", (w, h + 34), "white")
        x = 0
        from PIL import ImageDraw
        dr = ImageDraw.Draw(canvas)
        for t, im in thumbs:
            canvas.paste(im, (x, 34))
            dr.text((x + 8, 12), t, fill=(0, 0, 0))
            x += im.width + 20
        canvas.save(OUT / "compare.png")
        print("compare.png", canvas.size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
