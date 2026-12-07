"""漏画补齐的颜色对齐守卫（coverage_fill_align）回归测试。

背景（2026-12-04 实测 f06）：AI 大范围漏画时，选区内 61% 仍是原图白色，
而「AI 已生成」的那 39% 其实也是白色。旧逻辑把补丁颜色对齐到这块白区，
结果棕色皮革补丁被整体拉白 —— 面积补上了、颜色一点没补上（227→210→202，
全流程都不出棕），面料页名存实亡。

新逻辑 auto：若 ok 区与底图几乎一致（=同样没动过），判定基准不可信，
跳过颜色对齐，保留 swatch 本色 + 底图明暗。

零额度：全合成图，不调生图端点。
"""
import base64
import io
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from PIL import Image                                        # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  {'OK ' if cond else 'FAIL'} {name}" + (f"  [{detail}]" if detail else ""))
    if not cond:
        FAIL.append(name)


def b64png(im):
    buf = io.BytesIO()
    im.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def make_case():
    """底图全白 240；AI 成片左半带噪声白（会被判"改过"）、右半纯白（漏画）。

    选区内没有任何真正的改色 → 复现「AI 整组漏画」的极端场景。
    """
    rng = np.random.default_rng(7)
    H = W = 120
    base = np.full((H, W, 3), 240, np.uint8)
    out = base.copy()
    out[:, : W // 2] = np.clip(
        240 + rng.normal(0, 7, (H, W // 2, 3)), 0, 255).astype(np.uint8)
    mask = np.zeros((H, W), bool)
    mask[20:100, 20:100] = True
    swatch = Image.new("RGB", (48, 48), (128, 80, 50))       # 棕色面料
    g = {
        "name": "棕褐荔枝纹皮革·midsole#1",
        "fabric": b64png(swatch),
        "mat_name": "棕褐荔枝纹皮革", "mat_category": "",
        "pbr_pack": "", "scale": 1.0, "ox": 0.0, "oy": 0.0, "rot": 0.0,
        "opacity": 1.0, "mode": "repeat", "bright": 1.0,
        "mask": mask,
    }
    return Image.fromarray(base), Image.fromarray(out), mask, g


def run(align):
    import server as S
    base, out, mask, g = make_case()
    req = {} if align == "auto" else {"coverage_fill_align": align}
    o, meta = S._fill_uncovered(out, base, [g], req)
    a = np.asarray(o.convert("RGB"), np.float32)
    rgb = a[mask].mean(0)
    sat = float((a[mask].max(1) - a[mask].min(1)).mean())
    return rgb, sat, meta


def main():
    print("=" * 60)
    print("漏画补齐 · 颜色对齐守卫")
    print("=" * 60)

    old_rgb, old_sat, old_meta = run(True)
    new_rgb, new_sat, new_meta = run("auto")

    print("\n[1] 旧行为（align=True）会把补丁拉白")
    check("旧行为确实补了面积", bool(old_meta.get("enabled")),
          f"groups={len(old_meta.get('groups') or [])}")
    check("旧行为补丁几乎无彩度（被拉白）", old_sat < 20,
          f"sat={old_sat:.1f} rgb={np.round(old_rgb, 0)}")

    print("\n[2] auto 跳过对齐，保住 swatch 本色")
    check("auto 确实补了面积", bool(new_meta.get("enabled")))
    check("auto 补丁有明确的棕色", new_rgb[0] - new_rgb[2] > 30,
          f"R-B={new_rgb[0] - new_rgb[2]:.0f} rgb={np.round(new_rgb, 0)}")
    check("auto 彩度显著高于旧行为", new_sat > old_sat + 15,
          f"{old_sat:.1f} -> {new_sat:.1f}")

    print("\n[3] 开关语义")
    base, out, mask, g = make_case()
    import server as S
    _, m_off = S._fill_uncovered(out, base, [dict(g)], {"coverage_fill": False})
    check("coverage_fill=False 完全不补", not m_off.get("enabled"))
    check("server.py 读取 coverage_fill_align", "coverage_fill_align" in
          open(os.path.join(ROOT, "server.py"), encoding="utf-8").read())

    print("\n" + "=" * 60)
    if FAIL:
        print(f"失败 {len(FAIL)} 项: {FAIL}")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
