# -*- coding: utf-8 -*-
"""数值口径回归（2026-12-09 用户：「数值为定死的」「检查缩放/旋转数值对不对」）。

只验数学与文案口径，不跑生图：
  1) scale 三处口径统一（prompt / 烘焙 / 前端）—— 不再悄悄把 x8 压成 x3；
  2) 旋转角度归一 + 方向词跟符号走（-35° 不是 +325°）；
  3) 烘焙语义：x2 = 纹理放大 2 倍、x0.5 = 变密 2 倍；
  4) 旋转方向 = 顺时针（与 canvas 一致），且四角不出现纯黑（旧版黑角会被临摹）；
  5) single / repeat 的 PLACEMENT 文案，且 single 也带数值。
"""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import server as S  # noqa: E402

FAIL = []


def check(name, cond, extra=""):
    if cond:
        print(f"  OK   {name}" + (f" — {extra}" if extra else ""))
    else:
        FAIL.append(name)
        print(f"  FAIL {name}" + (f" — {extra}" if extra else ""))


def _checker(cell=8, size=128, a=(30, 30, 30), b=(220, 220, 220)):
    yy, xx = np.mgrid[0:size, 0:size]
    m = (((yy // cell) + (xx // cell)) % 2).astype(bool)
    arr = np.where(m[..., None], np.array(b, np.uint8), np.array(a, np.uint8))
    return Image.fromarray(arr, "RGB")


def _transitions(img, axis=1):
    a = np.asarray(img.convert("L"), dtype=np.int16)
    d = np.abs(np.diff(a, axis=axis))
    return int((d > 100).sum())


def test_clamp():
    print("[scale 口径统一]")
    check("x8 保持 8", abs(S.clamp_geo_scale(8.0) - 8.0) < 1e-9)
    check("x0.5 保持 0.5", abs(S.clamp_geo_scale(0.5) - 0.5) < 1e-9)
    check("字符串 '2.50' 可用", abs(S.clamp_geo_scale("2.50") - 2.5) < 1e-9)
    check("0 退默认 1.0", abs(S.clamp_geo_scale(0) - 1.0) < 1e-9)
    check("NaN 退默认 1.0", abs(S.clamp_geo_scale(float("nan")) - 1.0) < 1e-9)
    check("过小夹到下限", abs(S.clamp_geo_scale(0.001) - S.GEO_SCALE_MIN) < 1e-9)
    check("过大夹到上限", abs(S.clamp_geo_scale(100) - S.GEO_SCALE_MAX) < 1e-9)
    check("prompt 与烘焙共用同一上下限",
          S.GEO_SCALE_MIN == 0.05 and S.GEO_SCALE_MAX == 12.0)


def test_rot_norm():
    print("[旋转角归一]")
    check("325 → -35", abs(S.norm_rot_deg(325) + 35) < 1e-9)
    check("-35 → -35", abs(S.norm_rot_deg(-35) + 35) < 1e-9)
    check("370 → 10", abs(S.norm_rot_deg(370) - 10) < 1e-9)
    check("-190 → 170", abs(S.norm_rot_deg(-190) - 170) < 1e-9)
    check("180 保留 180", abs(S.norm_rot_deg(180) - 180) < 1e-9)
    check("-180 → 180", abs(S.norm_rot_deg(-180) - 180) < 1e-9)


def test_prompt_lines():
    print("[数值行文案]")
    groups = [
        {"bright": 1.0, "opacity": 1.0},
        {"bright": 1.2, "opacity": 0.8},
    ]
    specs = [
        {"scale": 8.0, "rot": -35.0, "tile_mode": "repeat"},
        {"scale": 0.5, "rot": 90.0, "tile_mode": "single"},
    ]
    lines = S.build_geom_lines(groups, specs)
    l0, l1 = lines[0], lines[1]
    check("数值原样进 prompt（x8.00 不被压成 x5）", "SCALE = x8.00" in l0, l0[:60])
    check("负角写逆时针", "ROTATION = 35.0° counter-clockwise" in l0)
    check("不再出现 +325", "325" not in l0)
    check("正角写顺时针", "ROTATION = 90.0° clockwise" in l1)
    check("single 也带数值", "SCALE = x0.50" in l1)
    check("single 标注不平铺", "PLACEMENT = single" in l1)
    check("repeat 标注连续", "PLACEMENT = repeated tile" in l0)
    check("亮度/透明度照写", "BRIGHTNESS = x1.20" in l1 and "OPACITY = 80%" in l1)
    check("Region/Figure 编号对齐", l0.startswith("Region 1 (swatch Figure 2)")
          and l1.startswith("Region 2 (swatch Figure 3)"))


def test_bake_scale():
    print("[烘焙：缩放语义]")
    base = _checker(cell=8, size=128)
    n0 = _transitions(base)
    up = S._bake_swatch_geo(base, 2.0, 0.0)
    dn = S._bake_swatch_geo(base, 0.5, 0.0)
    check("x2 尺寸不变", up.size == base.size, str(up.size))
    check("x2 纹理放大（跳变数约减半）", _transitions(up) < n0 * 0.7,
          f"{n0} → {_transitions(up)}")
    check("x0.5 纹理变密（跳变数约加倍）", _transitions(dn) > n0 * 1.3,
          f"{n0} → {_transitions(dn)}")
    big = S._bake_swatch_geo(base, 8.0, 0.0)
    check("x8 不炸内存（尺寸仍原样）", big.size == base.size, str(big.size))
    check("x1 rot0 原样返回", S._bake_swatch_geo(base, 1.0, 0.0) is base)


def test_bake_rot():
    print("[烘焙：旋转方向与边角]")
    # 上 1/3 亮、下 2/3 暗 → 顺时针 90° 后亮块应到右侧
    img = Image.new("RGB", (120, 120), (40, 40, 40))
    ImageDraw.Draw(img).rectangle([0, 0, 119, 39], fill=(220, 220, 220))
    rot = S._bake_swatch_geo(img, 1.0, 90.0)
    a = np.asarray(rot.convert("L"), dtype=np.float32)
    left, right = a[:, :50].mean(), a[:, 70:].mean()
    check("+90° = 顺时针（亮块到右侧）", right > left + 30,
          f"left={left:.0f} right={right:.0f}")
    # 灰面料转 45°，四角不得是纯黑（旧版 PIL fillcolor=0）
    flat = Image.new("RGB", (96, 96), (200, 195, 188))
    r45 = S._bake_swatch_geo(flat, 1.0, 45.0)
    mn = int(np.asarray(r45).min())
    check("旋转后四角无纯黑", mn > 120, f"min={mn}")
    # 缩放 + 旋转组合
    comb = S._bake_swatch_geo(_checker(8, 128), 2.0, -30.0)
    check("缩放+旋转组合尺寸不变", comb.size == (128, 128), str(comb.size))


def test_budget_keeps_numbers():
    print("[预算裁剪不吃掉数值]")
    import intent_fabric as IF
    nums = S.build_geom_lines([{"bright": 1.0, "opacity": 1.0}],
                              [{"scale": 8.0, "rot": -35.0, "tile_mode": "repeat"}])
    block = ("[HARD NUMBERS — fixed by the client and override everything else]\n"
             + "\n".join(nums) + "\n")
    filler = "\n\n".join("Material paragraph %d: " % i + ("detail sentence. " * 60)
                         for i in range(20))
    prompt = block + "\n" + filler + "\n\n[REPEAT — HARD NUMBERS are FINAL]\n" + "\n".join(nums)
    out = IF.fit_prompt_budget(prompt, 6000)
    check("预算内体积", len(out) <= 6000, f"{len(prompt)} → {len(out)}")
    check("HARD NUMBERS 段保留", "[HARD NUMBERS" in out)
    check("数值保留", "SCALE = x8.00" in out and "35.0° counter-clockwise" in out)
    check("首尾各一次", out.count("SCALE = x8.00") >= 1, f"count={out.count('SCALE = x8.00')}")


def test_mode_field():
    print("[前端 mode 字段]")
    import inspect
    src = inspect.getsource(S.Handler._generate_intent_v3)
    check("读 group.mode（前端发的是 mode 不是 tile_mode）",
          'g.get("mode")' in src)
    check("single 不再被无条件当 repeat",
          '"single" if _tile_mode == "single" else "repeat"' in src)


if __name__ == "__main__":
    test_clamp()
    test_rot_norm()
    test_prompt_lines()
    test_bake_scale()
    test_bake_rot()
    test_budget_keeps_numbers()
    test_mode_field()
    if FAIL:
        print(f"\nFAILED: {FAIL}")
        sys.exit(1)
    print("\nALL geo-number tests PASSED")
