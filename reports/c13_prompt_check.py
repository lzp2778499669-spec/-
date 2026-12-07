#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""c13 三组超长 prompt 的端到端核验（重启服务后运行）。

唯一变量：服务端 W1 color_prompt_budget 新裁剪逻辑。
输出：reports/samples/c13/final_promptcheck.png、reports/c13_promptcheck.md。
"""
import csv
import json
import os
import sys
import time

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ab_bench as AB                      # noqa: E402
import ab_c1                               # noqa: E402
import sample_matrix as SM                 # noqa: E402


def main():
    sid = "c13"
    d = os.path.join(SM.SAMP_DIR, sid)
    base, gs, tg, meta = ab_c1.rebuild_groups(sid)
    body = {
        "module": "color", "base": SM.b64url(base), "groups": gs,
        "quality": "2k", "weight_direct": True, "texture_lock": True,
        "pbr_local": False, "color_mode": True, "c1_strength": 0.0,
    }
    t0 = time.time()
    resp = SM.post("/api/generate", body, timeout=1500)
    if not resp.get("ok"):
        print("失败:", resp.get("msg"))
        return 1
    fp = os.path.join(d, "final_promptcheck.png")
    SM.save_url(resp["image"], fp)
    prompt = resp.get("prompt") or ""
    open(os.path.join(HERE, "c13_promptcheck.txt"), "w", encoding="utf-8").write(prompt)

    before = {}
    for r in csv.DictReader(open(os.path.join(HERE, "final.csv"), encoding="utf-8")):
        if r["sample_id"].startswith("c13-"):
            before[r["sample_id"]] = r
    final = Image.open(fp).convert("RGB")
    lines = ["# c13 prompt 预算端到端核验\n",
             "- prompt 字符数：2608 → %d（红线 2500）" % len(prompt),
             "- 墙钟：%.1fs" % (time.time() - t0), ""]
    lines.append("| 组 | residual 前→后 | dE_p90 前→后 | dL 前→后 | detail 前→后 |")
    lines.append("|---|---:|---:|---:|---:|")
    for i, g in enumerate(meta["groups"], 1):
        mask = Image.open(os.path.join(d, "mask_%d.png" % i)).convert("L")
        ma = __import__("numpy").asarray(mask) > 127
        m = AB.metrics_color(base, final, ma, g.get("color") or "#000000")
        key = "c13-g%d" % i
        b = before.get(key, {})
        def fmt(k, f="%.4f"):
            v = b.get(k, "")
            return f % m[k] if (v not in ("", None) and m[k] is not None) else "-"
        lines.append("| %s | %s→%s | %s→%s | %s→%s | %s→%s |" % (
            key, b.get("residual", "-"), fmt("residual"),
            b.get("dE_p90", "-"), fmt("dE_p90"),
            b.get("dL", "-"), fmt("dL"),
            b.get("detail", "-"), fmt("detail")))
    lines.append("\n所有指标为单次生成，噪声内差异不判定改善/退化；本核验只确认"
                 "「裁剪后不出现跨 2σ 退化」。\n")
    out = os.path.join(HERE, "c13_promptcheck.md")
    open(out, "w", encoding="utf-8").write("\n".join(lines))
    print("prompt", len(prompt), "字符；报告写入", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
