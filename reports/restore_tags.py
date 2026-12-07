"""V1 重生成后恢复 G0 打标（tag / synthetic / target_hex 等）。

sample_matrix.register() 只写 id/page/base/final/mask/part/指标 等字段，
会丢掉 G0 打上的 tag 与 synthetic 标记——4 大痛点目检要靠这些字段选样本。
本脚本从重生成前的 manifest 快照按 id 回填这些字段，不改任何成片路径。

用法：
    python reports/restore_tags.py <备份的 samples.json 路径>
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "samples.json")
# 这些字段由 G0 打标/生成时写入，重生成不应抹掉
PRESERVE = ("tag", "synthetic", "target_hex", "pack", "base_key", "note",
            "why", "expect_scale")


def main():
    if len(sys.argv) < 2:
        print("用法: python reports/restore_tags.py <备份 samples.json>")
        return 2
    src = sys.argv[1]
    with open(src, encoding="utf-8") as fh:
        old = {s["id"]: s for s in json.load(fh)["samples"]}
    with open(MANIFEST, encoding="utf-8") as fh:
        doc = json.load(fh)

    restored, missing = 0, []
    for s in doc["samples"]:
        o = old.get(s["id"])
        if o is None:
            missing.append(s["id"])
            continue
        for k in PRESERVE:
            if k in o:
                s[k] = o[k]
                restored += 1
    with open(MANIFEST, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)

    import collections
    tags = collections.Counter(t for s in doc["samples"] for t in (s.get("tag") or []))
    syn = [s["id"] for s in doc["samples"] if s.get("synthetic")]
    print("回填字段 %d 处；样本 %d 条" % (restored, len(doc["samples"])))
    print("tag 计数:", dict(tags))
    print("synthetic:", syn)
    if missing:
        print("备份中不存在的 id（新生成，无需回填）:", missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
