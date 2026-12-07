#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""端点探活：1 张，判断 AI 是否恢复正常铺料（决定要不要跑 P0 的 9 组基线）。

判据：AI 原片（image_raw）在选区内「与底图几乎无差异」的像素占比 = 漏画率。
  12-03 正常：<1%
  12-04 异常：54%–61%（连续 4 次）
阈值取 20%：超过就说明端点仍在漏画，P0 基线应暂缓。

用法：python reports/probe_endpoint.py [sid]
输出：reports/samples/<sid>/probe_raw_check.png、probe_final_check.png
      reports/endpoint_probe.csv（追加一行）
"""
import csv
import os
import sys
import time

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ab_c1                                # noqa: E402
import quality_metrics as QM                # noqa: E402
import sample_matrix as SM                  # noqa: E402

OUT = os.path.join(HERE, "endpoint_probe.csv")


def main():
    sid = sys.argv[1] if len(sys.argv) > 1 else "f06"
    d = os.path.join(SM.SAMP_DIR, sid)
    base, gs, _tg, meta = ab_c1.rebuild_groups(sid)
    mask = np.asarray(Image.open(os.path.join(d, "mask_1.png")).convert("L")) > 127

    body = {
        "module": meta["page"], "base": SM.b64url(base), "groups": gs,
        "quality": "2k", "weight_direct": True, "texture_lock": True,
        "pbr_local": False, "color_mode": False, "c1_strength": 0.0,
    }
    t0 = time.time()
    print("[探活] 提交 %s ..." % sid, flush=True)
    resp = SM.post("/api/generate", body, timeout=1500)
    if not resp.get("ok"):
        print("提交失败：", str(resp)[:300])
        return 1
    wall = time.time() - t0

    fp_raw = os.path.join(d, "probe_raw_check.png")
    fp_fin = os.path.join(d, "probe_final_check.png")
    SM.save_url(resp["image"], fp_fin)
    if resp.get("image_raw"):
        SM.save_url(resp["image_raw"], fp_raw)
    else:
        print("!! 响应没有 image_raw，无法判漏画率")
        return 1

    b = np.asarray(base.convert("RGB"), dtype=np.float32)
    r = np.asarray(Image.open(fp_raw).convert("RGB").resize(base.size), dtype=np.float32)
    f = np.asarray(Image.open(fp_fin).convert("RGB").resize(base.size), dtype=np.float32)
    diff = np.abs(r - b).max(axis=2)
    miss = float((diff < 10)[mask].mean())

    import server as SRV
    lab = SRV.recompose.rgb_to_lab(f)
    lab_o = SRV.recompose.rgb_to_lab(r)
    c_f = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    c_o = np.sqrt(lab_o[..., 1] ** 2 + lab_o[..., 2] ** 2)
    fine, coarse = QM.detail_scales(Image.open(fp_fin).convert("RGB"), base, mask, 4)
    lp = QM.seam_continuity_lp(Image.open(fp_fin).convert("RGB"), mask)

    row = dict(sample_id=sid, wall_clock_s=round(wall, 1),
               miss_ratio=round(miss, 3),
               raw_chroma=round(float(np.median(c_o[mask])), 1),
               final_rgb="%d,%d,%d" % tuple(f[mask].mean(0).round().astype(int)),
               final_chroma=round(float(np.median(c_f[mask])), 1),
               white8=round(float((c_f[mask] < 8).mean()), 4),
               fine=round(fine, 3), coarse=round(coarse, 3),
               seam_lp=None if lp is None else round(lp, 3),
               use_mat=bool((resp.get("coverage") or {}).get("enabled")),
               cov_ratio=((resp.get("coverage") or {}).get("groups") or [{}])[0].get("ratio"),
               pbr_mode=(((resp.get("texture_lock") or {}).get("pbr_texture") or {})
                         .get("groups") or [{}])[0].get("albedo_mode"))

    rows = list(csv.DictReader(open(OUT, encoding="utf-8"))) if os.path.exists(OUT) else []
    rows.append({k: ("" if v is None else v) for k, v in row.items()})
    with open(OUT, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerows(rows)

    print("\n漏画率 %.1f%%（阈值 20%%）" % (100 * miss))
    print("AI 原片彩度中位 %.1f | 成片 RGB %s 彩度 %.1f" %
          (np.median(c_o[mask]), row["final_rgb"], row["final_chroma"]))
    print("补齐占比 %s | PBR 模式 %s | fine %.2f coarse %.2f seam %s (%.0fs)" %
          (row["cov_ratio"], row["pbr_mode"], fine, coarse, row["seam_lp"], wall))
    print("结论：%s" % ("端点正常，可以跑 9 组基线" if miss < 0.20
                       else "端点仍在漏画，暂缓 P0，先排查端点"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
