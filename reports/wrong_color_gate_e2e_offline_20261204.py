#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""零额度端到端：拿真实 f03/f08 的 AI 原片直接调用生产 `_fill_uncovered`。

单测只能验证纯函数与源码接线；本脚本验证**生产函数本身**：
  f03（画错色）→ meta 记 skipped_wrong_color、out 等于 raw（未叠白）
  f08（真没画）→ 正常补齐、out 不等于 raw
两者用同一个 group 构造（同一 swatch/mask/请求），唯一变量是 AI 原片。

用法：python reports/wrong_color_gate_e2e_offline_20261204.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(HERE))


def load_srv():
    spec = importlib.util.spec_from_file_location("srv_gate", ROOT / "server.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["srv_gate"] = m
    spec.loader.exec_module(m)
    return m


def main():
    S = load_srv()
    import sample_matrix as SM

    out = []
    for sid, want_skip in (("f03", True), ("f08", False)):
        d = HERE / "samples" / sid
        base = Image.open(d / "base.png").convert("RGB")
        raw = Image.open(d / "raw.png").convert("RGB").resize(base.size, Image.LANCZOS)
        m = Image.open(d / "mask_1.png").convert("L").resize(base.size)
        swatch = Image.open(ROOT / "material_kb" / "pbr" /
                            ("mesh_white" if sid == "f03" else "suede_quilt") /
                            "albedo.png").convert("RGB")
        g = {
            "name": f"{sid}-gate-probe",
            "fabric": SM.b64url(swatch),
            "mask": np.asarray(m) > 127,
            "scale": 1.0, "ox": 0.0, "oy": 0.0, "rot": 0.0,
            "opacity": 1.0, "bright": 1.0, "mode": "repeat",
        }
        req = {"coverage_fill": True, "coverage_fill_neutral": "auto"}
        result, meta = S._fill_uncovered(raw.copy(), base, [g], req)
        skipped = any(x.get("skipped_wrong_color") for x in meta.get("groups", []))
        changed = float(np.abs(np.asarray(result, np.float32) -
                               np.asarray(raw, np.float32)).max())
        ok = skipped == want_skip and (changed < 1.0 if want_skip else changed >= 1.0)
        print(f"[{sid}] skipped={skipped} want={want_skip} "
              f"out−raw_max={changed:.1f} groups={json.dumps(meta.get('groups', []), ensure_ascii=False)} "
              f"→ {'OK' if ok else 'FAIL'}")
        out.append(ok)

    # 开关回退：f03 关掉 guard 后应恢复补齐
    d = HERE / "samples" / "f03"
    base = Image.open(d / "base.png").convert("RGB")
    raw = Image.open(d / "raw.png").convert("RGB").resize(base.size, Image.LANCZOS)
    m = Image.open(d / "mask_1.png").convert("L").resize(base.size)
    swatch = Image.open(ROOT / "material_kb" / "pbr" / "mesh_white" / "albedo.png").convert("RGB")
    g = {"name": "f03-off", "fabric": SM.b64url(swatch), "mask": np.asarray(m) > 127,
         "scale": 1.0, "ox": 0.0, "oy": 0.0, "rot": 0.0, "opacity": 1.0,
         "bright": 1.0, "mode": "repeat"}
    result, meta = S._fill_uncovered(raw.copy(), base, [g],
                                     {"coverage_fill": True,
                                      "coverage_fill_wrong_color_guard": False})
    skipped = any(x.get("skipped_wrong_color") for x in meta.get("groups", []))
    changed = float(np.abs(np.asarray(result, np.float32) -
                           np.asarray(raw, np.float32)).max())
    ok = not skipped and changed >= 1.0
    print(f"[f03 guard=off] skipped={skipped} out−raw_max={changed:.1f} → {'OK' if ok else 'FAIL'}")
    out.append(ok)

    print("\n" + ("全部通过" if all(out) else f"FAIL {out.count(False)} 项"))
    return 0 if all(out) else 1


if __name__ == "__main__":
    raise SystemExit(main())
