"""补齐 f04~f08 重生成前成片的基线指标（G0 基线未含这些组）。

做法：把备份 manifest 里 f04-g1~f08 的 final 指向备份目录的旧成片，
用 ab_bench.evaluate 重算，产出 baseline_fabric_extra.csv。
这样面料页可比样本从 3 组增至 8 组，满足 n>=5 的统计门槛。

用法：
    python reports/v1_fabric_extra.py <备份 samples.json 路径>
"""
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import ab_bench  # noqa: E402


def main():
    if len(sys.argv) < 2:
        print("用法: python reports/v1_fabric_extra.py <备份 samples.json>")
        return 2
    bak_manifest = sys.argv[1]
    bak_root = os.path.dirname(bak_manifest)
    doc = json.load(open(bak_manifest, encoding="utf-8"))["samples"]
    targets = [s for s in doc if s["id"].startswith(("f04-", "f05-", "f06-", "f07-", "f08-"))]

    rows = []
    for s in targets:
        p = dict(s)
        for k in ("base", "final", "mask"):
            if p.get(k):
                rp = p[k] if os.path.isabs(p[k]) else os.path.join(bak_root, p[k])
                p[k] = os.path.normpath(rp)
        try:
            rows.append(ab_bench.evaluate(p))
            print("  ✓ %s" % s["id"])
        except Exception as e:
            print("  ✗ %s: %s" % (s["id"], e))

    out = os.path.join(HERE, "baseline_fabric_extra.csv")
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=ab_bench.COLS)
        w.writeheader()
        w.writerows(rows)
    print("已写入 %s（%d 行）" % (out, len(rows)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
