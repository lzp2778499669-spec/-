#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""f03 真实生图端到端：验证「画了但画错色」判据在完整服务链路触发。

前两轮已在纯函数与生产函数级验证判据；本轮补最后一环：**新生成的一片**，
经完整 /api/generate 链路，看服务端是否真在补齐阶段打出
`[漏画补齐] ... 画了但画错色 ... 跳过补齐` 并保留 AI 原片。

判据是否命中由两处交叉确认：
  1. 本脚本对返回的新 raw 调 painted_wrong_color + painted_fraction（预期）；
  2. 服务端 stderr 日志（实际接线行为）——由外层 TaskOutput 核对。

f03 画错色是概率事件（铺料波动大），故连续跑 N 张，统计命中率。
不覆盖 samples/f03/；产物放 reports/f03_gate_e2e/。
用法：python reports/f03_gate_e2e_20261204.py [--n 3]
"""
from __future__ import annotations

import argparse
import base64
import csv
import importlib.util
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


def load_srv():
    spec = importlib.util.spec_from_file_location("srv_gate_e2e", ROOT / "server.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv_gate_e2e"] = m
    spec.loader.exec_module(m)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3)
    a = ap.parse_args()

    OUT = HERE / "f03_gate_e2e"
    OUT.mkdir(exist_ok=True)
    srv = load_srv()

    item = next(m for m in SM.M if m["id"] == "f03")
    base = SM.load_base(item["base"])
    masks = SM.part_masks(item["base"])
    gs_pv, tg, used = SM.build_groups(item, masks, base.size, for_preview=True)
    gs_gen, _, _ = SM.build_groups(item, masks, base.size, for_preview=False)
    mask = np.asarray(used[0], dtype=bool)
    sw = srv.Handler._decode_image(gs_gen[0]["fabric"])
    tgt = srv._median_rgb(sw)

    rows = []
    for i in range(1, a.n + 1):
        t0 = time.time()
        print(f"[f03 e2e {i}/{a.n}] 请求中…", flush=True)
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

        raw = Image.open(io.BytesIO(base64.b64decode(
            d["image_raw"].split(",", 1)[-1]))).convert("RGB").resize(base.size, Image.LANCZOS)
        fin = Image.open(io.BytesIO(base64.b64decode(
            d["image"].split(",", 1)[-1]))).convert("RGB").resize(base.size, Image.LANCZOS)
        raw.save(OUT / f"raw_{i}.png")
        fin.save(OUT / f"final_{i}.png")

        pf, sep = srv.painted_fraction(raw, base, mask, tgt)
        wrong, wi = srv.painted_wrong_color(raw, base, mask)
        b = np.asarray(base, np.float32)
        r = np.asarray(raw, np.float32)
        de = QM.delta_e_2000(QM.rgb_to_lab(b)[mask], QM.rgb_to_lab(r)[mask])
        row = dict(run=i, wall_s=round(time.time() - t0, 1),
                   paint=round(pf, 4), sep=round(sep, 2),
                   changed=wi["changed"], de_p90=wi["de_p90"],
                   de90_probe=round(float(np.percentile(de, 90)), 2),
                   wrong_color=int(wrong), expect_skip=int(wrong and pf < 0.05 and sep >= 4))
        rows.append(row)
        print("  " + json.dumps(row, ensure_ascii=False), flush=True)
        with (OUT / "e2e.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)

    hits = sum(r["expect_skip"] for r in rows)
    print(f"\n{np.mean([r['paint'] for r in rows]):.1%} 平均铺料；"
          f"判据命中 {hits}/{len(rows)} 张 → 服务端日志应出现同次数「跳过补齐」")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
