#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""f06 同一请求重复 3 次，量铺料率是否可复现（内网端点零额度）。

交接报告 §12.2 / §8.7：端点铺料隔 40 分钟变动 >10pp，f08 甚至 92.5%→0.0%，
导致「能不能建基线」没定论。本脚本只重跑 f06（白中底贴荔枝纹皮革，
sep 足够大、判据适用），每次保存 raw/final 并立刻量铺料率与画错色判据。

不覆盖 samples/f06/，产物放 reports/f06_repeat3/。
用法：python reports/f06_repeat3_20261204.py
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

import sample_matrix as SM          # noqa: E402
import quality_metrics as QM        # noqa: E402

OUT = HERE / "f06_repeat3"
N = 3


def load_srv():
    spec = importlib.util.spec_from_file_location("srv_repeat", ROOT / "server.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv_repeat"] = m
    spec.loader.exec_module(m)
    return m


def blur(arr, r):
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="L")
    return np.asarray(im.filter(ImageFilter.GaussianBlur(r)), dtype=np.float32)


def probe(srv, raw, base, mask, tgt):
    pf, sep = srv.painted_fraction(raw, base, mask, tgt)
    b = np.asarray(base, np.float32)
    r = np.asarray(raw, np.float32)
    lb, lr = QM.rgb_to_lab(b), QM.rgb_to_lab(r)
    de = QM.delta_e_2000(lb[mask], lr[mask])
    Lb, Lr = lb[..., 0], lr[..., 0]
    hfb, hfr = Lb - blur(Lb, 2.0), Lr - blur(Lr, 2.0)
    return dict(
        paint=round(pf, 4), sep=round(sep, 2),
        miss=round(float((np.max(np.abs(r - b), axis=-1)[mask] < 10).mean()), 4),
        changed=round(float((np.max(np.abs(r - b), axis=-1)[mask] > 10).mean()), 4),
        dE_med=round(float(np.median(de)), 2), dE_p90=round(float(np.percentile(de, 90)), 2),
        hf_change=round(float(np.mean(np.abs(hfr - hfb)[mask])), 3),
        lf_change=round(float(np.mean(np.abs(blur(Lr, 4.0) - blur(Lb, 4.0))[mask])), 3),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", type=int, default=list(range(1, N + 1)),
                    help="只跑指定序号（断连后续跑用）")
    a = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    srv = load_srv()
    item = next(m for m in SM.M if m["id"] == "f06")
    base = SM.load_base(item["base"])
    masks = SM.part_masks(item["base"])
    gs_pv, tg, used = SM.build_groups(item, masks, base.size, for_preview=True)
    gs_gen, _, _ = SM.build_groups(item, masks, base.size, for_preview=False)
    mask = used[0]
    mask.save(OUT / "mask.png")
    sw = srv.Handler._decode_image(gs_gen[0]["fabric"])
    tgt = srv._median_rgb(sw)
    (OUT / "config.json").write_text(json.dumps(
        {"id": "f06", "base": item["base"], "tgt_rgb": tgt.tolist(),
         "mask_px": int(np.asarray(mask, dtype=bool).sum()),
         "n": N}, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = []
    if (OUT / "repeat.csv").exists():
        with (OUT / "repeat.csv").open(encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if int(r["run"]) not in a.runs]
    for i in a.runs:
        t0 = time.time()
        print(f"[f06 repeat {i}/{N}] 请求中…", flush=True)
        pv = SM.post("/api/color_preview",
                     {"base": SM.b64url(base), "groups": gs_pv, "material_aware": True},
                     timeout=600)
        if not pv.get("ok"):
            raise RuntimeError(f"preview 失败：{pv.get('msg')}")
        body = {"module": "fabric", "base": SM.b64url(base), "groups": gs_gen,
                "quality": "2k", "weight_direct": True, "texture_lock": True,
                "pbr_local": False, "color_mode": False}
        d = SM.post("/api/generate", body, timeout=1500)
        if not d.get("ok"):
            raise RuntimeError(f"generate 失败：{d.get('msg')}")
        raw = Image.open(io.BytesIO(__import__("base64").b64decode(
            d["image_raw"].split(",", 1)[-1]))).convert("RGB").resize(base.size, Image.LANCZOS)
        raw.save(OUT / f"raw_{i}.png")
        Image.open(io.BytesIO(__import__("base64").b64decode(
            d["image"].split(",", 1)[-1]))).convert("RGB").save(OUT / f"final_{i}.png")
        m = np.asarray(mask, dtype=bool)
        r = probe(srv, raw, base, m, tgt)
        r["run"] = i
        r["wall_s"] = round(time.time() - t0, 1)
        r["grade"] = ("同色换料" if r["sep"] < 4 else "全铺" if r["paint"] >= .70
                      else "部分" if r["paint"] >= .40 else "保留结构" if r["paint"] >= .05
                      else "**真漏画**")
        rows = [x for x in rows if int(x["run"]) != i]
        rows.append(r)
        rows.sort(key=lambda x: int(x["run"]))
        print("  " + json.dumps(r, ensure_ascii=False), flush=True)
        with (OUT / "repeat.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

    paints = [float(x["paint"]) for x in rows]
    print(f"\n铺料率：{'、'.join(f'{x:.1%}' for x in paints)}；"
          f"极差 {max(paints) - min(paints):.1%}；分级 {'、'.join(x['grade'] for x in rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
