#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""probe_seg.py — 对候选底图跑一次真实分割，输出部件清单（不做任何渲染）

用法：python reports/probe_seg.py <图1> <图2> ...
"""
import base64
import io
import json
import os
import sys
import urllib.request

from PIL import Image

API = "http://127.0.0.1:8770"


def b64(im):
    b = io.BytesIO()
    im.save(b, "PNG")
    return base64.b64encode(b.getvalue()).decode()


def main():
    for p in sys.argv[1:]:
        im = Image.open(p).convert("RGB")
        # 与前端一致：jpg 按 0.92 质量传，体积可控
        buf = io.BytesIO()
        im.save(buf, "JPEG", quality=92)
        raw = base64.b64encode(buf.getvalue()).decode()
        req = urllib.request.Request(
            API + "/api/seg",
            data=json.dumps({"base64_string": raw, "module": "color"}).encode(),
            headers={"Content-Type": "application/json"})
        t = __import__("time").time()
        try:
            with urllib.request.urlopen(req, timeout=400) as r:
                d = json.loads(r.read().decode())
        except Exception as e:
            print("%s -> ERROR %s" % (p, e))
            continue
        el = __import__("time").time() - t
        ms = d.get("masks") or []
        print("\n=== %s %s code=%s %.1fs masks=%d image_id=%s"
              % (os.path.basename(p), im.size, d.get("code"), el, len(ms), d.get("image_id")))
        for m in ms:
            xs = [q[0] for q in m["maskCoords"]]
            ys = [q[1] for q in m["maskCoords"]]
            print("  classId=%-2s %-6s %-14s pts=%-5d x[%d,%d] y[%d,%d] score=%s"
                  % (m.get("classId"), m.get("nameE"), m.get("nameC"), len(m["maskCoords"]),
                     min(xs), max(xs), min(ys), max(ys), m.get("score")))
        if d.get("msg"):
            print("  msg:", d.get("msg"))


if __name__ == "__main__":
    main()
