#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""c01–c05 色系样本重生成 + 指标重算（2026-12-04 续做）

问题（交接报告 §12.1 第 10 条）：
  `reports/baseline.csv` 与 `reports/final.csv` 里 c01–c05 的行**逐字节相同**，
  说明这 5 组从没在当前链路上重跑过，成片是 12-03 的旧产物，
  主判定已把它们剔除 → 色系证据只剩 c06–c09 四组。

做法：
  1. 先把旧产物整目录备份到 reports/_color_c01c05_old_20261204/；
  2. 用 reports/capture_sample.py 从归档会话重放一次生成（--color 覆盖目标色），
     服务端是当前代码，产出新 final.png / raw.png / meta.json；
  3. 用 ab_bench 重算色系指标（dE_p90/dL/improve 都是**相对目标色**的绝对量，
     不依赖"旧成片"，所以重算即有效）；
  4. 只把 c01–c05 这 5 行合回 reports/final.csv，其余行原样保留。

用法：
    python reports/color_c01c05_regen_20261204.py            # 全流程
    python reports/color_c01c05_regen_20261204.py --recompute-only
"""
import argparse
import csv
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

import ab_bench as AB                       # noqa: E402

ARCHIVE = os.path.join(os.path.dirname(ROOT), "_cleanup_archive_20261203", "root")
BACKUP = os.path.join(HERE, "_color_c01c05_old_20261204")
FINAL_CSV = os.path.join(HERE, "final.csv")
BASE_CSV = os.path.join(HERE, "baseline.csv")
TMP_CSV = os.path.join(HERE, "_color_regen_rows.csv")
CMP_CSV = os.path.join(HERE, "color_c01c05_regen_20261204.csv")

# 目标色沿用 12-03 采集时的取值（米 / 砖红 / 藏蓝 / 绿 / 白）
COLORS = [
    ("c01", "#D8C5B4", "米色"),
    ("c02", "#B03A2E", "砖红"),
    ("c03", "#1B3A5C", "藏蓝"),
    ("c04", "#2E7D32", "绿"),
    ("c05", "#F2F2F0", "白"),
]

KEEP = ("residual", "improve", "dE_p90", "de_base_p90", "dL", "detail")


def backup_old():
    os.makedirs(BACKUP, exist_ok=True)
    for sid, _c, _n in COLORS:
        src = os.path.join(HERE, "samples", sid)
        dst = os.path.join(BACKUP, sid)
        os.makedirs(dst, exist_ok=True)
        n = 0
        for f in ("final.png", "raw.png", "preview.png", "meta.json", "prompt.txt"):
            p = os.path.join(src, f)
            if os.path.exists(p):
                shutil.copy2(p, os.path.join(dst, f))
                n += 1
        print("  备份 %s：%d 个文件" % (sid, n), flush=True)


def regen_one(sid, hex_color, name):
    cmd = [sys.executable, os.path.join(HERE, "capture_sample.py"),
           "--from", ARCHIVE, "--id", sid, "--color", hex_color]
    t0 = time.time()
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    el = time.time() - t0
    tail = (p.stdout or "").strip().splitlines()[-3:]
    print("  [%s %s %s] exit=%d %.0fs" % (sid, name, hex_color, p.returncode, el), flush=True)
    for ln in tail:
        print("      " + ln, flush=True)
    if p.returncode != 0:
        print("      stderr: " + (p.stderr or "")[-400:], flush=True)
        return False
    return True


def read_rows(path):
    if not os.path.exists(path):
        return [], []
    with open(path, encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        return list(rd), list(rd.fieldnames)


def recompute():
    """用 ab_bench 重算色系全量，抽出 c01–c05 行。"""
    cmd = [sys.executable, os.path.join(ROOT, "ab_bench.py"),
           "--page", "color", "--out", TMP_CSV]
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        print(p.stdout[-1500:], p.stderr[-800:], flush=True)
        raise SystemExit("ab_bench 失败")
    rows, _ = read_rows(TMP_CSV)
    return [r for r in rows if r["sample_id"] in {c[0] for c in COLORS}]


def merge_into_final(new_rows):
    rows, fields = read_rows(FINAL_CSV)
    if not fields:
        raise SystemExit("final.csv 不存在")
    by_id = {r["sample_id"]: r for r in new_rows}
    hit = 0
    for i, r in enumerate(rows):
        if r["sample_id"] in by_id:
            nr = by_id[r["sample_id"]]
            rows[i] = {k: nr.get(k, r.get(k, "")) for k in fields}
            hit += 1
    if hit != len(by_id):
        print("  ! 只替换了 %d/%d 行（其余可能在 final.csv 里不存在）"
              % (hit, len(by_id)), flush=True)
    with open(FINAL_CSV, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return hit


def fnum(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def compare(old_rows, new_rows):
    old = {r["sample_id"]: r for r in old_rows}
    lines = ["sample_id,color,name,metric,old,new,delta"]
    print("\n%-4s %-6s %-4s  %-11s %9s %9s %9s"
          % ("id", "色", "名", "指标", "旧", "新", "Δ"), flush=True)
    for r in new_rows:
        sid = r["sample_id"]
        o = old.get(sid, {})
        hexc = next(c[1] for c in COLORS if c[0] == sid)
        nm = next(c[2] for c in COLORS if c[0] == sid)
        for k in KEEP:
            a, b = fnum(o.get(k)), fnum(r.get(k))
            d = (b - a) if (a is not None and b is not None) else None
            lines.append("%s,%s,%s,%s,%s,%s,%s" % (
                sid, hexc, nm, k,
                "" if a is None else "%.4f" % a,
                "" if b is None else "%.4f" % b,
                "" if d is None else "%.4f" % d))
            print("%-4s %-6s %-4s  %-11s %9s %9s %9s"
                  % (sid, hexc, nm, k,
                     "-" if a is None else "%.3f" % a,
                     "-" if b is None else "%.3f" % b,
                     "-" if d is None else "%+.3f" % d), flush=True)
    with open(CMP_CSV, "w", encoding="utf-8", newline="") as fh:
        fh.write("\n".join(lines) + "\n")
    return CMP_CSV


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute-only", action="store_true")
    a = ap.parse_args()

    old_rows, _ = read_rows(FINAL_CSV)

    if not a.recompute_only:
        print("=== 1. 备份旧产物 ===", flush=True)
        backup_old()
        print("=== 2. 重生成 5 组（各约 2 分钟）===", flush=True)
        ok = 0
        for sid, hexc, nm in COLORS:
            if regen_one(sid, hexc, nm):
                ok += 1
        print("  成功 %d/%d" % (ok, len(COLORS)), flush=True)

    print("=== 3. 重算色系指标 ===", flush=True)
    new_rows = recompute()
    print("  重算 %d 行" % len(new_rows), flush=True)

    print("=== 4. 合回 final.csv ===", flush=True)
    print("  替换 %d 行" % merge_into_final(new_rows), flush=True)

    print("=== 5. 新旧对照 ===", flush=True)
    path = compare(old_rows, new_rows)
    print("\n对照表：%s" % path, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
