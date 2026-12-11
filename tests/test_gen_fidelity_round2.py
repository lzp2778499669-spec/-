"""tests/test_gen_fidelity_round2.py — 2026-12-09 13:13 用户 5 问题的回归锁定

覆盖：
1) 回贴模式开关：所有材质默认 expand（送 AI 的膨胀放开），但回贴只在核心+pad；
   膨胀带不贴面料小样；strict 可手动切回；核心选区永不缺。
2) 数值权重：条纹/针织模板含「数值优先于参考图」声明；fit_prompt_budget 保留数值段/终检。
3) 预算上限：默认 6000；超预算按段裁剪不砍关键段。
"""
from __future__ import annotations

import os
import sys

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import numpy as np
from PIL import Image
import mask_ops as M
import intent_fabric as inf
import server as S

FAIL = []


def check(name, cond, msg=""):
    ok = bool(cond)
    print(f"  {'OK  ' if ok else 'FAIL'} {name}" + (f" — {msg}" if msg else ""))
    if not ok:
        FAIL.append(name)


def test_templates_number_priority():
    print("[模板数值优先措辞]")
    check("条纹模板声明方向/尺寸不取 image2",
          "DIRECTION and SIZE are NOT taken from image 2" in S.INTENT_TWO_IMAGE_STRIPE_FUR_PROMPT)
    check("针织模板有 NUMBER PRIORITY",
          "[NUMBER PRIORITY]" in S.INTENT_TWO_IMAGE_KNIT_PROMPT)
    check("毛绒模板有数值覆盖声明",
          "If a NUMBERS block specifies SCALE or ROTATION" in S.INTENT_TWO_IMAGE_FUR_PROMPT)


def test_budget_keeps_vital():
    print("[预算按段裁剪保留关键段]")
    long = ("[EXACT NUMBERS — obey BEFORE anything]\n"
            "Region 1 (swatch Figure 2): SCALE = x2.50 ROTATION = +35.0\n\n"
            + "X" * 5000 + "\n\n[FINAL CHECK: cover every region]")
    r = inf.fit_prompt_budget(long, 600)
    check("结果不超预算", len(r) <= 600, f"len={len(r)}")
    check("数值块保留", "[EXACT NUMBERS" in r and "ROTATION" in r)
    check("终检保留", "FINAL CHECK" in r)


def test_paste_modes():
    print("[回贴模式 expand / strict]")
    core = np.zeros((256, 256), bool)
    core[100:150, 100:150] = True
    guide = M.expand_soft_mask(core, expand_px=24, feather_px=12) > 0
    strict = M.expand_soft_mask(core, expand_px=3, feather_px=3) > 0
    check("expand 保住选区外膨胀", guide.sum() > strict.sum() * 2,
          f"expand={guide.sum()} strict={strict.sum()}")
    check("两模式核心都不缺", (guide & core).sum() == core.sum()
          and (strict & core).sum() == core.sum())
    import inspect
    src = inspect.getsource(S.Handler._generate_intent_v3)
    check("全材质默认 expand（膨胀放开）", 'intent_paste_mode", "expand"' in src)
    check("strict 仍可手动切回", '"strict"' in src)
    check("默认膨胀带不贴面料小样", 'intent_paste_ring_fill", 0' in src)
    # 2026-12-09 15:37 用户定：编织删除整圈膨胀回贴（不外扩），并强制 PBR 参考。
    check("编织不外扩(不再强制 union 回贴)", "paste_union_u8 = union" not in src)
    check("编织强制 PBR 参考", "if _all_braid:" in src and "_use_pbr_ref = True" in src)


def test_paste_edge_ext():
    print("[常规面料边界膨胀：自然延伸带 + 纹理门控]")
    import inspect
    src = inspect.getsource(S.Handler._generate_intent_v3)
    # 2026-12-09 14:46 用户：「我的常规面料为什么边界膨胀又没了！」
    # 上一版把膨胀带 alpha 硬设 0，毛丝在选区边界被齐齐切断。
    # 2026-12-09 16:57 用户：「膨胀边界不要出现面料小样」——
    # 宽度必须整条放开（默认 0 = 不封顶，ring+fea 全给），门控放在"是不是真结构"上。
    check("延伸带宽度默认不封顶", 'intent_paste_edge_ext", 0' in src)
    check("纹理门控默认开", 'intent_paste_edge_gate", 1' in src)
    # 2026-12-10 10:25 用户指令①「膨胀不要去施加任何限制」：
    # 膨胀带整条按 AI 像素贴，本地不再做近白抑制 / 细节更密 / 强色差三道门控。
    # 只保留「AI 几乎没改（_chg<=5）就不贴」这条防反向下限（不是限制）。
    # 2026-12-10 10:40 按标准图定：宽度不限制，但白底不贴 + 必须真结构
    check("膨胀带白底不贴", "_white_ok = (_c_l < 244.0)" in src)
    check("膨胀带必须是真结构（平色不贴）",
          "_o_det > np.maximum(_c_det * 1.15, 3.0)" in src)
    check("膨胀带 alpha 二值+窄羽化（不出灰雾/直线）", "GaussianBlur(1.2)" in src)
    # 串行（多选区分次生成）时飞毛软合成也要跑，且底图用本批前的累积图
    # 16:33：底图**无条件**用累积图。旧写法 `base if len(batches)==1 else ...`
    # 在串行子请求里恒取 base（整单原图），毛料组会把别组面料交界混成原图灰带。
    check("串行也保留飞毛", "_fly_bg = _cur_before_merge" in src)
    check("飞毛底图不再按组数退回原图",
          "base if len(batches) == 1 else _cur_before_merge" not in src)
    check("飞毛不再被 len(batches)==1 拦掉",
          "_fur_last and len(batches) == 1" not in src)
    # 带内 alpha 由内向外递减、带外归零
    core = np.zeros((200, 200), bool)
    core[80:120, 80:120] = True
    ext = 12
    band = M.dilate_bool(core, ext)
    ramp = M.feather_alpha_inside((band.astype(np.uint8) * 255), ext)
    check("核心内=1", abs(float(ramp[100, 100]) - 1.0) < 0.02, f"{ramp[100, 100]:.2f}")
    check("带内 3px 仍有值（毛丝外溢）", float(ramp[77, 100]) > 0.3,
          f"{ramp[77, 100]:.2f}")
    check("带外归零", float(ramp[66, 100]) == 0.0, f"{ramp[66, 100]:.2f}")
    check("递减单调", float(ramp[79, 100]) > float(ramp[72, 100]))


def test_fur_over_surface():
    print("[毛草最上层：毛丝可越过相邻材质接缝]")
    import inspect
    src = inspect.getsource(S.Handler._generate_intent_v3)
    check("毛草排在批次最后（统一层级函数）",
          "_rank = [material_layer_rank(g) for g in groups]" in src)
    # 2026-12-10 09:55（改动①）：12px 硬顶是「选区外膨胀异常」的直接原因，
    # 默认改为跟随整条带宽（= max_d），宽度交给 _hair 结构门控。
    check("表面延伸默认 12px（43px 实测更差）", 'intent_v3_fur_surface_px", 12' in src)
    # 非白相邻面：不给 surface_d 时 3px 外 alpha≈0（被切直线）；给了就能外溢
    region = np.zeros((120, 120), bool)
    region[40:80, 40:80] = True
    base = np.full((120, 120, 3), 110, np.uint8)      # 相邻面料：深色非白
    raw = base.copy()
    raw[36:39, :] = 40
    a0 = inf.build_flyaway_alpha(base, raw, region, None, max_d=20, surface_d=0)
    a6 = inf.build_flyaway_alpha(base, raw, region, None, max_d=20, surface_d=6)
    check("不给 surface_d：非白面 3px 外被切断", float(a0[37, 60]) < 0.3,
          f"{a0[37, 60]:.3f}")
    check("给 surface_d：非白面 3px 外仍保留毛丝", float(a6[37, 60]) > 0.45,
          f"{a6[37, 60]:.3f}")
    check("表面延伸不外溢太远（7px 后归零）", float(a6[33, 60]) < 0.05,
          f"{a6[33, 60]:.3f}")


def test_serial_order_and_bake_floor():
    print("[多组绘制顺序 + 烘焙质感下限]")
    from PIL import Image

    base = Image.new("RGB", (200, 200), (255, 255, 255))

    def _g(name, cat, box):
        return {"name": name, "mat_name": name, "mat_category": cat,
                "polys": [[[box[0], box[1]], [box[2], box[1]],
                           [box[2], box[3]], [box[0], box[3]]]]}

    groups = [_g("深灰长毛皮草", "皮草", (10, 10, 90, 90)),
              _g("棕色压花皮革", "皮革", (10, 10, 70, 70)),
              _g("米色纸绳编织", "纺织", (10, 10, 40, 40))]
    order = S.serial_batch_order(groups, base)
    check("多组顺序：编织先、长毛最后", order[0] == 2 and order[-1] == 0, str(order))
    # 用户 15:02「边界还是被裁切」：多组实际走 _generate_serial，顺序必须在那里生效
    import inspect
    src = inspect.getsource(S.Handler._generate_serial)
    check("串行循环用 serial_batch_order", "for i in _order:" in src)

    # 2026-12-09 17:40 用户定（编织除外）：
    #   平面的麂皮、布纹、牛仔优先 → 网格 → 皮革、羊羔绒 → 最后带毛的
    check("层级常量齐全",
          all(hasattr(S, n) for n in ("LAYER_BRAID", "LAYER_FLAT", "LAYER_MESH",
                                      "LAYER_LEATHER_SHEARLING", "LAYER_FUR")))
    _exp = {"米色麂皮": S.LAYER_FLAT, "米白布纹": S.LAYER_FLAT,
            "黑色牛仔布": S.LAYER_FLAT, "罗纹针织": S.LAYER_FLAT,
            "黑色大网眼网布": S.LAYER_MESH, "白飞织": S.LAYER_MESH,
            "棕色压花皮革": S.LAYER_LEATHER_SHEARLING,
            "米白羊羔绒": S.LAYER_LEATHER_SHEARLING,
            "深灰长毛皮草": S.LAYER_FUR, "棕白横条毛": S.LAYER_FUR,
            "黑色短毛": S.LAYER_FUR, "米色纸绳编织": S.LAYER_BRAID}
    _bad = []
    for _nm, _want in _exp.items():
        _got = S.material_layer_rank({"name": _nm, "mat_name": _nm})
        if _got != _want:
            _bad.append(f"{_nm}:{_got}!={_want}")
    check("五层归类正确（麂皮/布纹/牛仔/针织→网格→皮革/羊羔绒→带毛的）",
          not _bad, " ".join(_bad))

    _gs = [_g("深灰长毛皮草", "皮草", (10, 10, 120, 120)),
           _g("米白羊羔绒", "毛绒", (20, 20, 110, 110)),
           _g("棕色压花皮革", "皮革", (30, 30, 100, 100)),
           _g("黑色大网眼网布", "网布", (40, 40, 95, 95)),
           _g("黑色牛仔布", "纺织", (50, 50, 90, 90)),
           _g("米色纸绳编织", "纺织", (60, 60, 80, 80))]
    _names = [_gs[i]["name"] for i in S.serial_batch_order(_gs, base)]
    check("实排：编织→牛仔→网布→羊羔绒/皮革→长毛皮草",
          _names == ["米色纸绳编织", "黑色牛仔布", "黑色大网眼网布",
                     "米白羊羔绒", "棕色压花皮革", "深灰长毛皮草"], str(_names))

    # 2026-12-09 用户：「调整图案后生成的面料会失去质感和原本的颜色」
    # 根因：缩小烘焙把 512 小样重采样成 25px 再平铺 → 灰度 std 只剩 31%。
    fab = Image.open(os.path.join(_PROJ, "web", "fabrics", "fur_gray_long.jpg")).convert("RGB")
    a0 = np.asarray(fab, dtype=np.float32).mean(axis=2)

    def _det(im):
        g = np.asarray(im, dtype=np.float32).mean(axis=2)
        return (np.abs(np.diff(g, axis=1)).mean() + np.abs(np.diff(g, axis=0)).mean()) / 2

    d0, s0 = _det(fab), float(a0.std())
    b05 = S._bake_swatch_geo(fab, 0.05, 0)
    b25 = S._bake_swatch_geo(fab, 0.25, 0)
    g05 = np.asarray(b05, dtype=np.float32).mean(axis=2)
    check("x0.05 不再把细节压平（细节 ≥85%）", _det(b05) >= d0 * 0.85,
          f"{_det(b05):.1f} / {d0:.1f}")
    check("x0.05 不再把对比度压平（std ≥65%）", float(g05.std()) >= s0 * 0.65,
          f"{g05.std():.1f} / {s0:.1f}")
    # 2026-12-09 15:10 用户「鞋头面料没有跟随调整数值生成」：0.25 硬下限把参考图
    # 放大 2.7 倍，模型信图不信字 → 数值失效。下限改成「单元 ≥48px」的可辨识下限，
    # 大图（1645px 条纹小样）用户设多少就按多少烘焙。
    big = Image.open(os.path.join(_PROJ, "web", "fabrics", "fur_stripe.jpg")).convert("RGB")
    bo = S._bake_swatch_geo(big, 0.09, 0)
    check("大图 x0.09 按真值烘焙（不被抬到 0.25）",
          abs(np.asarray(bo, dtype=np.float32).mean()
              - np.asarray(S._bake_swatch_geo(big, 0.09, 0, min_scale=0.001),
                           dtype=np.float32).mean()) < 0.5)
    # 单元周期必须真的变小：x0.09 的主频周期应显著小于 x0.25
    def _period(img):
        r = np.asarray(img.convert("L"), dtype=np.float32)[img.size[1] // 2]
        r = r - r.mean()
        ac = np.correlate(r, r, mode="full")[len(r) - 1:]
        ac = ac / max(1e-6, ac[0])
        pk = int(np.argmax(ac[6:]) + 6)
        return pk
    p09, p25 = _period(bo), _period(S._bake_swatch_geo(big, 0.25, 0))
    check("x0.09 的平铺周期比 x0.25 更密", p09 < p25 * 0.8, f"{p09} vs {p25}")
    check("小图 x0.05 抬到可辨识下限（>0.05）",
          not np.array_equal(np.asarray(b05), np.asarray(S._bake_swatch_geo(fab, 0.05, 0, min_scale=0.001))))
    m0 = np.asarray(fab, dtype=np.float32).reshape(-1, 3).mean(axis=0)
    m1 = np.asarray(b05, dtype=np.float32).reshape(-1, 3).mean(axis=0)
    check("颜色不偏（均值差 <3）", float(np.abs(m0 - m1).max()) < 3.0,
          f"{np.abs(m0 - m1).max():.1f}")


def test_edge_overlap_and_gate():
    """2026-12-09 15:12 用户「边界还是被裁切」的三处修复。"""
    print("[边界压边 / 纹理门控 / 飞毛越面]")
    import inspect
    ser = inspect.getsource(S.Handler._generate_serial)
    v3 = inspect.getsource(S.Handler._generate_intent_v3)
    # ① 上层（毛类）可以把别组核心向内收，毛丝才能压过交界
    check("串行支持上层压边 sib_soft", "intent_v3_sib_soft_px" in ser
          and "上层压边" in ser)
    # ② 只对带毛类（rank>=LAYER_FUR）且确实画在后面的组放开，常规组之间不互相啃
    #    2026-12-09 17:40 层级重编号（编织0/平面1/网格2/皮革羊羔绒3/带毛的4），
    #    这里改成对照具名常量，避免以后再改编号时静默失效。
    check("压边只给上层毛类",
          "_this_rank >= LAYER_FUR" in ser
          and "_my_pos > _order.index(_j)" in ser)
    # ③ 回贴门控：2026-12-10 10:25 用户「膨胀不要施加任何限制」→ 门控整段撤掉，
    #    膨胀带按 AI 像素贴（只保留 _chg<=5 的防反向下限）
    check("膨胀带门控（白底不贴+真结构）",
          "(_chg > 20.0) & (_o_det > 2.0)" in v3)
    # ④ 飞毛跨表面延伸：12px（43px 满值实测整鞋发毛，已撤回）
    check("飞毛表面延伸默认 12px", 'intent_v3_fur_surface_px", 12' in v3)
    # ⑤ 烘焙：大图按真值，不再被 0.25 抬放大
    check("烘焙改可辨识下限（48px 单元）", "min_tile_px: int = 48" in
          inspect.getsource(S._bake_swatch_geo))


def test_default_budget_9600():
    print("[默认预算 9600]")
    import inspect
    src = inspect.getsource(S.Handler._generate_intent_v3)
    # 2026-12-09 18:0x 定：9600（实测上游接受 9000+ 且完整执行末尾判决段，
    # 无静默截断）。6000 会裁掉 [MICRO BREACH] / 判决段 → 平贴小样 + 切齐边界。
    check("intent_prompt_budget 默认 9600",
          'intent_prompt_budget", 9600' in src)


def test_expand_alpha_decays():
    print("[回贴 alpha：核心满值，膨胀带=0（不贴面料小样）]")
    core = np.zeros((300, 300), bool)
    core[120:180, 120:180] = True
    # 默认回贴 = 核心 + pad(3px) 窄过渡
    al = M.expand_soft_mask(core, expand_px=3, feather_px=3)
    check("核心=1", abs(float(al[150, 150]) - 1.0) < 0.01, f"{al[150, 150]:.2f}")
    check("核心边界=1", float(al[150, 120]) > 0.98, f"{al[150, 120]:.2f}")
    check("pad 外 10px = 0（膨胀带不贴）", float(al[150, 110]) == 0.0,
          f"{al[150, 110]:.2f}")
    check("pad 外 25px = 0", float(al[150, 95]) == 0.0, f"{al[150, 95]:.2f}")
    # 可选 ring_fill 旧行为仍可用（仅显式开启）
    R, F = 20, 10
    ext = M.dilate_bool(core, R + F)
    al2 = M.feather_alpha_inside((ext.astype(np.uint8) * 255), R + F)
    check("ring_fill 选项：核心=1", abs(float(al2[150, 150]) - 1.0) < 0.01)
    check("ring_fill 选项：外沿=0", float(al2[150, 89]) < 0.05, f"{al2[150, 89]:.2f}")


def test_seam_heal():
    print("[边界亮线缝合]")
    from PIL import Image, ImageDraw
    h = w = 200
    mask = np.zeros((h, w), bool)
    mask[60:140, 60:140] = True
    img = Image.new("RGB", (w, h), (120, 120, 120))
    ImageDraw.Draw(img).rectangle([60, 60, 139, 139],
                                  outline=(232, 226, 214), width=2)
    new, n = M.heal_bright_seam(img, mask)
    a = np.asarray(new, dtype=float)
    b = np.asarray(img, dtype=float)
    check("命中白线像素", n > 100, f"hit={n}")
    check("白线被压下", a[60, 70:130].mean() < b[60, 70:130].mean() - 60,
          f"{b[60, 70:130].mean():.0f}->{a[60, 70:130].mean():.0f}")
    check("面料内部不动", abs(float(a[100, 100].mean()) - 120.0) < 1.0)


def test_uncovered_texture_aware():
    print("[漏画检测：同色但纹理变了不算漏画]")
    from PIL import Image
    h = w = 200
    mask = np.zeros((h, w), bool)
    mask[60:140, 60:140] = True
    base = Image.new("RGB", (w, h), (150, 170, 200))
    arr = np.asarray(base, dtype=np.float32).copy()
    yy, xx = np.mgrid[0:h, 0:w]
    tex = ((((yy + xx) % 4) < 2) * 20 - 10).astype(np.float32)
    arr[60:140, 60:140] += tex[60:140, 60:140][..., None]
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    r = inf.detect_uncovered_ratio(out, base, mask)
    check("纹理改写后漏画率≈0", r < 0.05, f"{r:.3f}")
    r2 = inf.detect_uncovered_ratio(base, base, mask)
    check("完全没改仍判漏画", r2 > 0.95, f"{r2:.3f}")


def test_bake_swatch_geo():
    print("[数值烘焙进参考小样]")
    from PIL import Image
    n = 200
    yy, xx = np.mgrid[0:n, 0:n]
    ck = (((yy // 8 + xx // 8) % 2) * 255).astype(np.uint8)
    img = Image.fromarray(np.stack([ck] * 3, -1), "RGB")
    out = S._bake_swatch_geo(img, 2.0, 0.0)

    def trans(im):
        row = np.asarray(im.convert("L"), dtype=np.int16)[100]
        return int((np.abs(np.diff(row)) > 100).sum())

    check("尺寸不变", out.size == img.size, str(out.size))
    check("纹理放大（跳变数约减半）", trans(out) * 2 <= trans(img) + 2,
          f"{trans(img)}->{trans(out)}")
    same = S._bake_swatch_geo(img, 1.0, 0.0)
    check("scale=1/rot=0 原样返回", same is img)


def test_1523_fixes():
    """2026-12-09 15:23 用户三问题：边界裁切 / 数值改了没效果 / 编织不受影响。"""
    print("[15:23 三问题回归]")
    # 1) 烘焙过的组：数值文案是 1:1 复刻，不再叫模型二次乘 scale
    plain = S.build_geom_lines([{"bright": 1, "opacity": 1}],
                               [{"scale": 0.09, "rot": 0, "tile_mode": "repeat"}])[0]
    baked = S.build_geom_lines([{"bright": 1, "opacity": 1}],
                               [{"scale": 0.09, "rot": 0, "tile_mode": "repeat"}],
                               baked_flags=[True])[0]
    check("数值仍原样可见", "SCALE = x0.09" in baked and "SCALE = x0.09" in plain)
    # 16:45 用户「严格执行面料调整数值」：改成 LOCKED VALUE 硬约束，
    # 同时仍明确「不许把小样贴上去」（否则模型漏画改贴参考图）。
    check("烘焙组文案=数值锁定+必须画进选区",
          "LOCKED VALUE, hard requirement" in baked
          and "Do NOT scale a second time" in baked
          and "must be painted onto the shoe surface" in baked
          and "paste Figure 2 itself" in baked)
    check("未烘焙组保持旧文案", "MUST be exactly x0.09 of swatch" in plain)
    rot_b = S.build_geom_lines([{"bright": 1, "opacity": 1}],
                               [{"scale": 1, "rot": -35, "tile_mode": "repeat"}],
                               baked_flags=[True])[0]
    check("旋转烘焙组文案=方向参考", "ROTATION = 35.0° counter-clockwise" in rot_b
          and "do NOT rotate a second time" in rot_b)

    # 2) 颜色校正：搬均值、保方差（两色对比不被 0.85² 揉平）
    base = Image.new("RGB", (128, 128), (128, 128, 128))
    gen = np.zeros((128, 128, 3), np.uint8)
    gen[:, :64] = (200, 120, 60)       # 棕
    gen[:, 64:] = (230, 228, 222)      # 白
    gimg = Image.fromarray(gen, "RGB")
    mask = np.ones((128, 128), bool)
    out = np.asarray(inf.correct_region_color(gimg, base, mask, (190, 150, 110),
                                              strength=0.85)).astype(float)
    left = out[:, :64].mean(axis=(0, 1))
    right = out[:, 64:].mean(axis=(0, 1))
    contrast = float(np.abs(left - right).mean())
    check("两色对比保留（不被揉成中间色）", contrast > 60, f"Δ={contrast:.1f}")
    # 均值确实拉向 swatch（校正仍然生效）
    mean_rgb = out.mean(axis=(0, 1))
    check("整体色相拉向 swatch", abs(mean_rgb[0] - mean_rgb[2]) > 10,
          f"mean={mean_rgb.round(1)}")

    # 3) 编织不受影响：baked_flags=False 时文案与原版逐字节相同
    braid_line = S.build_geom_lines([{"bright": 1, "opacity": 1}],
                                    [{"scale": 0.09, "rot": 0, "tile_mode": "repeat"}],
                                    baked_flags=[False])[0]
    check("编织组文案逐字节不变", braid_line == plain)
    src = open(os.path.join(_PROJ, "server.py"), encoding="utf-8").read()
    # 16:26：serial 合并重新用 merge_mask，但它只含「region_last ∪ 真实飞毛外溢带」，
    # 绝不能再退回 16:08 的「膨胀并集 union」——那会把未合成的底图盖回前一组毛料。
    _serial_src = src[src.find("def _generate_serial"):src.find("def _generate_weight_direct")]
    check("合并优先用安全版 merge_mask", 'd.get("merge_mask")' in _serial_src)
    check("merge_mask 不含 union 膨胀并集",
          "_merge_arr = _merge_arr | _fly_band" in src
          and "np.maximum(region_last.astype(np.uint8),\n                            union.astype(np.uint8))" not in src)
    check("飞毛带按差异像素统计", "np.abs(_a_fly - _b_fly).max(axis=2) > 4" in src)
    check("逐档压边仍停用", "for _try in (_sib_soft," not in src)


if __name__ == "__main__":
    test_1523_fixes()
    test_templates_number_priority()
    test_budget_keeps_vital()
    test_paste_modes()
    test_paste_edge_ext()
    test_fur_over_surface()
    test_serial_order_and_bake_floor()
    test_edge_overlap_and_gate()
    test_default_budget_6000()
    test_expand_alpha_decays()
    test_seam_heal()
    test_uncovered_texture_aware()
    test_bake_swatch_geo()
    if FAIL:
        print(f"\nFAILED: {FAIL}")
        sys.exit(1)
    print("\nALL round2 fidelity tests PASSED")
