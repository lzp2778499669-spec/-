#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""seam 下降归因 A/B：对已落盘的面料样本重放，唯一变量是 W2 开关。

配置：
  default  : 当前默认（全开）
  bake_off : fabric_bake_relief=False
  ring_off : fabric_tight_ring=False + fabric_smooth_boundary=False

只写 reports/samples/<id>/final_seamab_<config>.png，不覆盖 final.png。
"""
import argparse
import csv
import json
import os
import sys
import time

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ab_bench as AB                      # noqa: E402
import ab_c1                               # noqa: E402
import quality_metrics as QM               # noqa: E402
import sample_matrix as SM                 # noqa: E402

CONFIGS = {
    "default": {},
    "bake_off": {"fabric_bake_relief": False},
    "ring_off": {"fabric_tight_ring": False, "fabric_smooth_boundary": False},
    "texture_off": {"fabric_texture_relief": False},
    "pbr_off": {"fabric_pbr_auto_relief": False},
}
SID_DIRS = ("f01", "f05", "f06", "f08")   # seam 降幅最大 + 有重复噪声底的样本
OUT = os.path.join(HERE, "seam_ab.csv")


def score(base_p, final_p, mask_p):
    base = Image.open(base_p).convert("RGB")
    final = Image.open(final_p).convert("RGB")
    mask = Image.open(mask_p).convert("L")
    ma = np.asarray(mask) > 127
    m = AB.metrics_fabric(base, final, ma)
    return {
        "old_seam": m["seam_continuity"],
        "new_seam_b12": QM.seam_continuity(final, mask, 12),
        "new_seam_b8": QM.seam_continuity(final, mask, 8),
        "new_seam_b12_blur": QM.seam_continuity(final.filter(ImageFilter.GaussianBlur(2.0)), mask, 12),
        "detail": m["detail"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=list(SID_DIRS))
    ap.add_argument("--configs", nargs="*", default=list(CONFIGS))
    ap.add_argument("--reuse", action="store_true", help="已有成片则跳过生图")
    a = ap.parse_args()

    old = []
    if os.path.exists(OUT):
        old = list(csv.DictReader(open(OUT, encoding="utf-8")))
    done = {(r["sample_id"], r["config"]) for r in old}
    rows = list(old)

    for sid in a.only:
        d = os.path.join(SM.SAMP_DIR, sid)
        base_p = os.path.join(d, "base.png")
        mask_p = os.path.join(d, "mask_1.png")
        base, gs, tg, meta = ab_c1.rebuild_groups(sid)
        for cfg in a.configs:
            if (sid, cfg) in done and a.reuse:
                print("[%s %s] 已有成片，跳过" % (sid, cfg), flush=True)
                continue
            body = {
                "module": meta["page"], "base": SM.b64url(base), "groups": gs,
                "quality": "2k", "weight_direct": True, "texture_lock": True,
                "pbr_local": False, "color_mode": False, "c1_strength": 0.0,
            }
            body.update(CONFIGS[cfg])
            t0 = time.time()
            print("[%s %s] 提交生图 ..." % (sid, cfg), flush=True)
            try:
                resp = SM.post("/api/generate", body, timeout=1500)
                if not resp.get("ok"):
                    raise RuntimeError(resp.get("msg") or str(resp)[:200])
                fp = os.path.join(d, "final_seamab_%s.png" % cfg)
                SM.save_url(resp["image"], fp)
            except Exception as e:                                  # noqa: BLE001
                print("[%s %s] 失败：%s" % (sid, cfg, e), flush=True)
                continue
            s = score(base_p, fp, mask_p)
            s.update(sample_id=sid, config=cfg, wall_clock_s=round(time.time() - t0, 1))
            rows = [r for r in rows if not (r["sample_id"] == sid and r["config"] == cfg)]
            rows.append(s)
            print("      old_seam=%.3f new12=%.3f new8=%.3f blur12=%.3f detail=%.3f (%.1fs)" %
                  (s["old_seam"], s["new_seam_b12"], s["new_seam_b8"],
                   s["new_seam_b12_blur"], s["detail"], s["wall_clock_s"]), flush=True)
            with open(OUT, "w", encoding="utf-8", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
                w.writeheader(); w.writerows(rows)
    print("完成，结果写入", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
