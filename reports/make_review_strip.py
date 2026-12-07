"""V1 4 大痛点目检三联图：底图 / 重生成前 / 重生成后。

用法：
    python reports/make_review_strip.py <备份samples目录> <tag> [输出目录]

从备份 manifest 按 tag 选样本，拼三联对比图，便于人工目检。
"""
import json
import os
import sys

from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "samples.json")
CUR = os.path.join(HERE, "samples")


def load(im, path, size):
    try:
        return Image.open(path).convert("RGB").resize(size, Image.LANCZOS)
    except Exception:
        return Image.new("RGB", size, (128, 128, 128))


def main():
    if len(sys.argv) < 3:
        print("用法: python reports/make_review_strip.py <备份samples目录> <tag> [输出目录]")
        return 2
    bk_samples, tag = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) > 3 else os.path.join(HERE, "review_" + tag)
    os.makedirs(out, exist_ok=True)

    doc = json.load(open(MANIFEST, encoding="utf-8"))["samples"]
    ids = []
    for s in doc:
        if tag in (s.get("tag") or []) and not s.get("synthetic"):
            base_id = s["id"].split("-g")[0]
            if base_id not in ids:
                ids.append(base_id)
    print("tag=%s 真实样本基础 id: %s" % (tag, ids))

    TW = 320
    for sid in ids:
        base_p = os.path.join(CUR, sid, "base.png")
        if not os.path.isfile(base_p):
            continue
        W, H = Image.open(base_p).size
        th = int(H * TW / W)
        size = (TW, th)
        ims = [
            load(None, base_p, size),
            load(None, os.path.join(bk_samples, sid, "final.png"), size),
            load(None, os.path.join(CUR, sid, "final.png"), size),
        ]
        strip = Image.new("RGB", (TW * 3, th + 28), (250, 250, 250))
        d = ImageDraw.Draw(strip)
        for i, (im, lab) in enumerate(zip(ims, ("BASE", "BEFORE", "AFTER"))):
            strip.paste(im, (i * TW, 28))
            d.text((i * TW + 6, 8), "%s  %s" % (sid, lab), fill=(10, 10, 10))
        strip.save(os.path.join(out, "%s_%s_strip.jpg" % (tag, sid)), quality=90)
    print("已写入", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
