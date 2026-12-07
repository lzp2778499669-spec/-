"""漏画补齐的第二判据：彩度（coverage_fill_neutral）回归测试。

背景（2026-12-04，f06 白中底贴棕褐皮革）：
  `diff=|out-base|` 只认得出「原封不动的原图」。AI 把白中底压平后又重画一遍白
  （实测选区内彩度中位 2.7，与原图白底几乎同色），diff 立刻 >10，被判成
  「AI 已生成」跳过 —— 面积只补到 60%，剩下大片白斑（色度不符 13.4% vs 好成片 11.8%）。
  实测被漏掉的 21% 像素全是中性色（发泡/橡胶 C≈3），而面料 C≈25~30，彩度分得开。

风险：AI 正常渲染的皮革高光也是「亮而低彩」（实测占 6.5%），一刀切会抹掉高光。
所以先用 ok 区自检「AI 到底上没上色」：ok 区彩度低 ⇒ AI 没上色 ⇒ 中性像素全是残留；
ok 区是面料色 ⇒ 那些低彩像素是高光，保持旧行为。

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


def fabric_group(mask, rgb=(128, 80, 50)):
    return {
        "name": "棕褐荔枝纹皮革·midsole#1",
        "fabric": b64png(Image.new("RGB", (48, 48), rgb)),
        "mat_name": "棕褐荔枝纹皮革", "mat_category": "",
        "pbr_pack": "", "scale": 1.0, "ox": 0.0, "oy": 0.0, "rot": 0.0,
        "opacity": 1.0, "mode": "repeat", "bright": 1.0,
        "mask": mask,
    }


def canvas(h=120, w=120, rgb=(236, 233, 229)):
    """白色中底：底图与「AI 原片」都是白的，差在 AI 把它压平了。"""
    H = W = 120
    b = np.full((H, W, 3), rgb, np.uint8)
    mask = np.zeros((H, W), bool)
    mask[20:100, 20:100] = True
    return Image.fromarray(b), mask


def chroma_stats(im, mask):
    from PIL import Image as _I
    import server as S
    a = np.asarray(im.convert("RGB"), np.float32)
    lab = S.recompose.rgb_to_lab(a)
    c = np.sqrt(lab[..., 1] ** 2 + lab[..., 2] ** 2)
    return float(np.median(c[mask])), float((c[mask] < 8).mean())


def case_blank():
    """AI 一点没画：原片整片白（比底图更平、更亮），只有轻微噪点差异。"""
    base, mask = canvas()
    rng = np.random.default_rng(11)
    o = np.clip(236 + rng.normal(0, 6, (120, 120, 3)), 0, 255).astype(np.uint8)
    return base, Image.fromarray(o), mask


def case_painted():
    """AI 正常上色：选区内已是棕色皮革，但带几处「亮而低彩」的皮革高光。"""
    base, mask = canvas()
    a = np.full((120, 120, 3), (236, 233, 229), np.uint8)
    a[mask] = (140, 96, 68)
    a[28:34, 40:70] = (216, 208, 202)          # 高光：亮、低彩
    a[70:74, 30:80] = (198, 190, 184)
    return base, Image.fromarray(a), mask


def run(out, base, mask, **req):
    import server as S
    r = {"coverage_fill": True}
    r.update(req)
    o, meta = S._fill_uncovered(out, base, [fabric_group(mask)], r)
    return o, meta


def main():
    print("=" * 60)
    print("漏画补齐 · 彩度第二判据")
    print("=" * 60)

    base, out, mask = case_blank()
    o_off, m_off = run(out, base, mask, coverage_fill_neutral="off")
    o_auto, m_auto = run(out, base, mask)
    c_off, w_off = chroma_stats(o_off, mask)
    c_auto, w_auto = chroma_stats(o_auto, mask)

    print("\n[1] AI 没上色时，旧判据留下大片中性残白")
    check("off 有白色残留", w_off > 0.05, f"C<8 {100 * w_off:.1f}%")
    print("\n[2] auto 用彩度判据把中性残留补齐")
    check("auto 补了面积", bool(m_auto.get("enabled")))
    check("auto 白残留显著下降", w_auto < 0.02, f"{100 * w_off:.1f}% -> {100 * w_auto:.1f}%")
    check("auto 补完是面料色（有彩度）", c_auto > 20, f"C 中位 {c_auto:.1f}")

    print("\n[3] AI 正常上色时，判据必须静默（不能抹掉高光）")
    base2, out2, mask2 = case_painted()
    p_off, _ = run(out2, base2, mask2, coverage_fill_neutral="off")
    p_auto, _ = run(out2, base2, mask2)
    d = np.abs(np.asarray(p_off.convert("RGB"), np.float32)
               - np.asarray(p_auto.convert("RGB"), np.float32)).max()
    check("两档输出逐像素一致", d < 1.0, f"max diff {d:.2f}")
    hl = np.asarray(p_auto.convert("RGB"), np.float32)[28:34, 40:70]
    check("皮革高光仍在（没被面料糊掉）", hl.mean() > 190,
          "高光 RGB %s" % np.round(hl.reshape(-1, 3).mean(0), 0).astype(int).tolist())

    print("\n[4] 颜色对齐联动：AI 没上色时不能把补丁拉回白色")
    o_a, _ = run(out, base, mask)                       # align 默认 auto
    c_a, _ = chroma_stats(o_a, mask)
    check("auto 下补丁不被拉白", c_a > 20, f"C 中位 {c_a:.1f}")
    o_force, _ = run(out, base, mask, coverage_fill_align=True)   # 显式 true = 旧行为
    c_f, _ = chroma_stats(o_force, mask)
    check("align=true 仍保留旧行为（可回退）", c_f < c_a - 5,
          f"auto {c_a:.1f} / true {c_f:.1f}")

    print("\n[5] 开关语义")
    src = open(os.path.join(ROOT, "server.py"), encoding="utf-8").read()
    for k in ("coverage_fill_neutral", "coverage_fill_neutral_chroma",
              "coverage_fill_neutral_min_l"):
        check(f"server.py 读取 {k}", k in src)
    o_always, _ = run(out2, base2, mask2, coverage_fill_neutral="always")
    d2 = np.abs(np.asarray(p_off.convert("RGB"), np.float32)
                - np.asarray(o_always.convert("RGB"), np.float32)).max()
    check("always 会连高光一起补（与 off 不同）", d2 > 3.0, f"max diff {d2:.2f}")

    print("\n" + "=" * 60)
    if FAIL:
        print(f"失败 {len(FAIL)} 项: {FAIL}")
        sys.exit(1)
    print("全部通过")


if __name__ == "__main__":
    main()
