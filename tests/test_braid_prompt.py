"""tests/test_braid_prompt.py — 编织交叉结构面料专属链路回归（2026-12-09）

2026-12-09 15:37 最新口径：
  · 面料库只认 braid 标签，不按名字猜；多图模式上传的临时面料才识别；
  · 编织不外扩、不羽化、不加屏障，可自由打破限制；
  · 物理结构必须描述清楚，并强制提供 PBR 参考图；
  · 单个编织选区不走层级排序，2 个及以上才按层级顺序；
  · 删除整圈膨胀回贴 + 缝线/颜色校正豁免；
  · 以上改动只在编织专属链路，其他面料规则不变。
"""
from __future__ import annotations

import os
import sys

_PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJ not in sys.path:
    sys.path.insert(0, _PROJ)

import intent_fabric as inf

FAIL = []


def check(name, cond, msg=""):
    if cond:
        print(f"  OK  {name}")
    else:
        FAIL.append(f"{name}: {msg}")
        print(f"  FAIL {name} {msg}")


# 1. 编织类识别
braid_names = ["皮革编织", "针织编织", "绳编", "草编", "藤织", "织带",
               "woven leather", "braided", "braid"]
for n in braid_names:
    check(f"识别编织:{n}", inf.is_braid_material(n, ""))

# 2026-12-09 用户澄清：牛仔/帆布/人字纹等平整机织物不算编织
non_braid = ["棕色荔枝纹皮革", "长毛皮草", "网眼", "普通光面皮革", "麂皮",
             "牛仔", "denim", "帆布", "人字纹", "亚麻", "牛津纺", "织纹", "麻花"]
for n in non_braid:
    check(f"非编织:{n}", not inf.is_braid_material(n, ""))

# 2. 专属 prompt：选区绑定 + PBR + 清晰的材质物理描述，但不加任何边界限制
legend = [{"color_name": "A"}, {"color_name": "B"}]
p = inf.build_braid_prompt(
    [{"name": "g1"}, {"name": "g2"}], legend,
    ref_figs=[{"role": "pbr_albedo", "region": 1, "fig_idx": 5}])

check("选区-面料绑定 R1", "use the material shown in Figure 2" in p)
check("选区-面料绑定 R2", "use the material shown in Figure 3" in p)
check("PBR 参考声明", "PBR" in p and "Figure 5" in p)
# 15:37 用户改口：物理必须描述清楚（旧「极简、不写结构」作废）
check("物理结构写清楚", "PHYSICAL STRUCTURE" in p
      and "cross over and under" in p and "contact shadow" in p)
check("不是平面印花", "flat printed pattern" in p)
check("物理描述不含边界限制", "not a boundary rule" in p.lower())
# 轮廓线仅定位、不得画进成品（防蓝线残留）
check("轮廓线不得落地", "LOCATOR MARKER ONLY" in p)
for banned in ("SEAM-CUT", "LOCKED ZONE", "COMPOSITION MANDATE",
               "never erase", "physically CUT", "FUR OVER SEAM"):
    check(f"无限制:{banned}", banned not in p)

# 3. 无 PBR 图时也能工作（只靠 swatch）
p2 = inf.build_braid_prompt([{"name": "g1"}], [{"color_name": "A"}])
check("无参考图仍生成绑定", "use the material shown in Figure 2" in p2)
check("无参考图不报 PBR", "Figure 5" not in p2)

# 4. 2026-12-09 自动判定：数据库新录入 / 上传面料只要是编织大类就自动生效
check("分类=编织自动识别", inf.is_braid_material("", "编织"))
check("分类=编织大类自动识别", inf.is_braid_material("", "编织大类"))
check("数据库条目名含草编", inf.is_braid_material("浅棕粗草编藤织", "纺织"))
check("数据库条目名含编织", inf.is_braid_material("深蓝牛仔皮革编织纹", "皮革"))
check("纸绳编织", inf.is_braid_material("米色纸绳编织", "纺织"))
check("竹编", inf.is_braid_material("竹编片", ""))
check("英文 basket weave", inf.is_braid_material("basket weave", ""))
check("华夫格不算", not inf.is_braid_material("蓝色华夫格", "网布"))
check("网眼不算", not inf.is_braid_material("黑色网眼", "网布"))
check("人字纹不算", not inf.is_braid_material("深棕人字纹麻编", "纺织"))
# 名字里同时有"编织"和"人字"：人字是平整斜纹，优先判否（用户明确人字纹不算编织）
check("人字纹编织不算", not inf.is_braid_material("米白人字纹编织", "纺织"))
check("华夫+编织不算", not inf.is_braid_material("编织华夫格", "网布"))
check("牛仔布纹不算", not inf.is_braid_material("深蓝牛仔布纹", "纺织"))
check("帆布不算", not inf.is_braid_material("本白帆布织纹", "纺织"))

# 显式标记优先（面料库/数据库条目里的 braid 字段、请求的 mat_braid）
check("显式 True 覆盖名字", inf.is_braid_material("普通皮革", "皮革", True))
check("显式 False 覆盖名字", not inf.is_braid_material("皮革编织", "皮革", False))
check("braid_flag_of 读 mat_braid=1", inf.braid_flag_of({"mat_braid": 1}) is True)
check("braid_flag_of 读 braid='编织'", inf.braid_flag_of({"braid": "编织"}) is True)
check("braid_flag_of 读 is_braid=false", inf.braid_flag_of({"is_braid": "false"}) is False)
check("braid_flag_of 无字段→None", inf.braid_flag_of({"name": "x"}) is None)
check("group_is_braid 走 mat_class",
      inf.group_is_braid({"mat_name": "交叉料", "mat_class": "编织"}))
check("group_is_braid 普通组", not inf.group_is_braid({"mat_name": "荔枝纹皮革"}))

# 5. 编织 prompt 带部件名（定位信息，不是结构限制）
p3 = inf.build_braid_prompt(
    [{"name": "g1", "part_name": "toe cap"}], [{"color_name": "A"}])
check("带部件名定位", "It is the toe cap of the shoe." in p3)

# 6. server 侧接线（源码断言）：编织规则只作用于编织，其他材质零影响
_src = open(os.path.join(_PROJ, "server.py"), encoding="utf-8").read()
check("编织与普通混选→强制串行",
      "_mixed_braid" in _src and "intent_braid_isolate" in _src)
check("编织不外扩/不羽化/不加屏障",
      "if gm.any() and not _this_braid:" in _src
      and "elif _this_braid and _sib is not None" not in _src)
check("编织不追加边界突破段", '"" if _this_braid else' in _src)
check("编织不再跳颜色校正", "_skip_braid" not in _src)
check("编织不再跳缝线回注", "_all_braid_seam" not in _src)
check("编织整圈膨胀回贴已删除", "paste_union_u8 = union" not in _src)
check("编织强制PBR参考图+swatch兜底",
      "_use_pbr_ref = True" in _src and "无 PBR 包，用烘焙 swatch 兜底" in _src)
check("编织也按数值烘焙参考小样", "（编织）" in _src)
# 混选串行时多批次的冻结必须用「本批合并前」的累积图，否则前几批会被退回原图
check("多批冻结用累积底图", "_cur_before_merge" in _src)
# 2026-12-09 用户要求「优先生成编织，次选常规」；14:54 追加毛草排最后（最上层）
check("串行顺序编织优先、毛草最后",
      "_batch_order" in _src
      and "_rank = [material_layer_rank(g) for g in groups]" in _src
      and "batches = [[i] for i in _batch_order]" in _src
      and "_order = serial_batch_order(groups, base)" in _src)
# 15:37：单编织选区不排序，2+ 才排序
check("单编织选区跳过层级排序",
      "_single_braid" in _src and "if len(groups) == 1:" in _src)
# 15:55 三个修复回归：
# ① 编织 swatch 已烘焙就必须写 1:1 文案，否则 x3 的图再乘 3 = x9
check("编织参考图不再二次缩放",
      "b_baked_flags.append(bool(_sw_baked))" in _src
      and "b_baked_flags.append(bool(_sw_baked and not _this_braid))" not in _src)
# ② ring=0（编织）不再拿到延伸带：宽度 = ring+fea，编织两者都为 0 → 直接跳过
check("ring=0无延伸带", "if _W_band <= 0:" in _src and "_W_band = _R + _F" in _src)
# ③ 显式 release_region=false 也不给编织挖保护带
check("编织不被保护带挖洞",
      "and not _this_braid):\n                    gmi = mask_ops.carve_protected(" in _src)
# 函数级：烘焙后的数值文案不得出现「再乘一次」
_baked_lines = __import__("server").build_geom_lines(
    [{}], [{"scale": 3.0, "rot": 0.0, "tile_mode": "repeat"}],
    baked_flags=[True])
check("烘焙文案=数值锁定+必须画进选区",
      "LOCKED VALUE, hard requirement" in _baked_lines[0]
      and "Do NOT scale a second time" in _baked_lines[0]
      and "must be painted onto the shoe surface" in _baked_lines[0])

# 7. 前端：面料库标签直接采信，上传面料才识别
_js = open(os.path.join(_PROJ, "web", "app.js"), encoding="utf-8").read()
check("库面料只认 braid 标签", "const br = it.braid === true;" in _js)
check("上传临时面料才识别", "const br = detectBraid(nm, '');" in _js)

if FAIL:
    print(f"\n{len(FAIL)} FAILED")
    for f in FAIL:
        print("  -", f)
    sys.exit(1)
print("\nALL braid prompt tests PASSED")
