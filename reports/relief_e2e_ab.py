#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""凹凸注入公式的端到端 A/B：同 HEAD、同请求，唯一变量是 fabric_relief_additive。

为什么要真跑：进程内验证只覆盖了 _pbr_texture_pass，无法证明叠加式与下游 pass
（texture_lock / 边界融合 / 明度守门）叠加后仍然成立。这里只跑 2 张。

输出 reports/samples/<id>/final_ab_replace.png、final_ab_additive.png
（不覆盖 final.png），结果写 reports/relief_e2e_ab.csv
"""
import csv
import json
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

# 2026-12-04 修正：fabric_relief_additive 已默认 True，
# replace 臂必须显式传 False，否则两臂跑成同一配置（旧脚本的坑）。
CONFIGS = [
    ("replace", {"fabric_relief_additive": False}),
    ("additive", {"fabric_relief_additive": True}),
]
OUT = os.path.join(HERE, "relief_e2e_ab.csv")


def score(base, raw, final, mask):
    """双尺度：相对 raw（AI 原片）的变化，与离线结论同口径。"""
    f0, c0 = QM.detail_scales(raw, base, mask, 4)
    f1, c1 = QM.detail_scales(final, base, mask, 4)
    lp = QM.seam_continuity_lp(final, mask)
    return dict(fine_raw=round(f0, 4), coarse_raw=round(c0, 4),
                fine=round(f1, 4), coarse=round(c1, 4),
                d_fine=round(f1 - f0, 4), d_coarse=round(c1 - c0, 4),
                seam_lp=None if lp is None else round(lp, 4))


def main():
    sid = sys.argv[1] if len(sys.argv) > 1 else "f06"
    only = sys.argv[2:] or None            # 只跑指定配置，省额度
    todo = [c for c in CONFIGS if not only or c[0] in only]
    d = os.path.join(SM.SAMP_DIR, sid)
    base_p = os.path.join(d, "base.png")
    base, gs, tg, meta = ab_c1.rebuild_groups(sid)
    raw = Image.open(os.path.join(d, "raw.png")).convert("RGB")
    mask = np.asarray(Image.open(os.path.join(d, "mask_1.png")).convert("L")) > 127

    rows = list(csv.DictReader(open(OUT, encoding="utf-8"))) if os.path.exists(OUT) else []
    # 先剔除本次要重跑的配置，避免旧值重复；新结果在循环里追加
    rows = [r for r in rows
            if not (r["sample_id"] == sid and r["config"] in [t for t, _ in todo])]
    for tag, extra in todo:
        body = {
            "module": meta["page"], "base": SM.b64url(base), "groups": gs,
            "quality": "2k", "weight_direct": True, "texture_lock": True,
            "pbr_local": False, "color_mode": False, "c1_strength": 0.0,
        }
        body.update(extra)
        t0 = time.time()
        print("[%s %s] 提交生图 ..." % (sid, tag), flush=True)
        try:
            resp = SM.post("/api/generate", body, timeout=1500)
            if not resp.get("ok"):
                raise RuntimeError(resp.get("msg") or str(resp)[:200])
            fp = os.path.join(d, "final_ab_%s.png" % tag)
            SM.save_url(resp["image"], fp)
            # 取证：AI 原片 / 喂给 AI 的合成预览 / 实际 prompt
            for key, suffix in (("image_raw", "raw"), ("composite", "composite")):
                if resp.get(key):
                    SM.save_url(resp[key], os.path.join(d, "probe_%s_%s.png" % (suffix, tag)))
            if resp.get("prompt"):
                open(os.path.join(HERE, "probe_prompt_%s.txt" % tag), "w",
                     encoding="utf-8").write(resp["prompt"])
        except Exception as e:                                   # noqa: BLE001
            print("[%s %s] 失败：%s" % (sid, tag, e), flush=True)
            continue
        final = Image.open(fp).convert("RGB")
        s = score(base, raw, final, mask)
        # PBR 元数据落在 texture_lock.pbr_texture（不是顶层 pbr）
        pbr = ((resp.get("texture_lock") or {}).get("pbr_texture") or {})
        grp = (pbr.get("groups") or [{}])[0]
        s.update(sample_id=sid, config=tag, file=os.path.basename(fp),
                 wall_clock_s=round(time.time() - t0, 1),
                 pbr_enabled=pbr.get("enabled"),
                 albedo_mode=grp.get("albedo_mode"),
                 auto_gain=grp.get("auto_gain"), albedo_hf=grp.get("albedo_hf"))
        rows.append(s)
        print("      d_fine=%+.3f d_coarse=%+.3f seam_lp=%s pbr=%s mode=%s gain=%s (%.0fs)"
              % (s["d_fine"], s["d_coarse"], s["seam_lp"], s["pbr_enabled"],
                 s["albedo_mode"], s["auto_gain"], s["wall_clock_s"]), flush=True)

    if rows:
        with open(OUT, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print("写入", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
