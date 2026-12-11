#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fabric_gen_policy —— 面料分类 → 生成策略配置（数据驱动，零外部依赖）。

背景
----
2026-12-07 之前，fur/knit 走 2 图、皮革走 4 图、后处理跳过、飞毛放行等
全部写死在 server.py 的链路里。新增一类面料或用户上传图片时，只能改代码。

本模块把「识别出的细分类 → 怎么生成」抽成一份 JSON 配置：
    - 主键：fabric_material.type_from_name() 的细分类
            (leather / suede / patent / pu / mesh / knit / fur / rubber / canvas / denim)
      外加 ``default`` 兜底。
    - 字段：pipeline / two_image_template / four_image_template /
            skip_postprocess / flyaway_px / material_block / preset / note。
    - 电源：``enabled`` 总开关；关掉即回到硬编码行为。

设计约束（重要）
----------------
1. **零行为变化**：DEFAULT 与当前 server.py 硬编码完全等价。
   fur/knit 单组 → 2 图；其余 → 4 图；意图模式跳过后处理；飞毛 0；
   material_block 关；preset 不覆盖（preset_override={}）。
2. **识别沿用现有**：不新增分类器，只调 fabric_material.type_from_name()
   （名字 + 分类文字），用户上传图没 category 时靠文件名，识别不出落 default。
3. **优先级**：req 显式参数 > 分类策略 > 硬编码默认。调用方在 server.py 里
   自己判断 req 是否显式给出（见 resolve() 的 docstring）。

配置读写
--------
路径默认 ``material_kb/gen_policy.json``，可用 ``load(path)`` / ``save(cfg, path)``。
"""
from __future__ import annotations

import copy
import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_PATH = ROOT / "material_kb" / "gen_policy.json"

_LOCK = threading.RLock()
_CACHE = None          # 已解析配置（含磁盘内容），None 表示未加载
_CACHE_PATH = None


# ---------------------------------------------------------------------------
# 默认策略：与 2026-12-07 server.py 硬编码行为逐项等价
# ---------------------------------------------------------------------------
def _policy(pipeline="four_image", two_image_template="auto",
            four_image_template="auto", skip_postprocess=True,
            flyaway_px=0, material_block=False, preset_override=None,
            note="", prompt_template="", two_image_prompt="",
            boundary_breach=1.0, base_pad_px=6, allow_flyaway_breach=False,
            max_pad_px=48, large_scale_breach=False):
    """
    boundary_breach: 0~5 边界突破系数。fur/knit/fleece 类允许生成结果自然溢出选区
        (飞毛/编织线圈伸出边界)，值越大允许溢出越多。leather/mesh 默认 1.0 (不突破)。
    base_pad_px: 生成时的基础外扩像素 (生成范围 = 用户选区向外 pad 这么多)。
        实际 pad 还会乘 boundary_breach 和用户 scale 系数。
    allow_flyaway_breach: True 时提示词追加 "ALLOW BOUNDARY BREACH" 指令，
        显式告诉模型可以在选区长毛/编织/绒圈伸出。
    max_pad_px: 此分类的 pad 硬上限（fur/knit 允许 80px，leather 默认 24px）。
    large_scale_breach: True 时追加「大尺度结构覆盖」prompt——不是几根毛丝伸出，
        而是材质整体覆盖选区外的结构（鞋头、鞋跟、鞋舌、鞋喉等），
        尤其当用户把 scale 放大时，材质应长到选区外的结构上。
    """
    return {
        "pipeline": pipeline,                # auto | two_image | four_image
        "two_image_template": two_image_template,    # auto | fur | knit
        "four_image_template": four_image_template,  # auto | intent | intent_fur
        "skip_postprocess": skip_postprocess,
        "flyaway_px": flyaway_px,
        "material_block": material_block,
        "preset_override": preset_override or {},
        # 2026-12-07 分类预埋提示词：每类一套完整模板全文。
        # 空串 = 用 fabric_prompts 的内置默认；非空 = 用户自定义全文，优先级最高。
        "prompt_template": prompt_template,
        "two_image_prompt": two_image_prompt,
        # 2026-12-08 新增：边界突破与动态 pad 相关字段
        "boundary_breach": boundary_breach,
        "base_pad_px": base_pad_px,
        "allow_flyaway_breach": allow_flyaway_breach,
        "max_pad_px": max_pad_px,
        "large_scale_breach": large_scale_breach,
        "note": note,
    }


DEFAULT_CONFIG = {
    "version": 1,
    "enabled": True,
    "description": "面料分类 → 生成策略。主键为 type_from_name 识别的细分类；default 兜底。",
    "categories": {
        "default": _policy(note="未识别 / 其它材质：沿用 4 图意图链路",
                           base_pad_px=8, boundary_breach=1.0, max_pad_px=24),
        "leather": _policy(note="皮革裁片边界复杂，保留 4 图 mask 约束",
                           base_pad_px=8, boundary_breach=1.0, max_pad_px=24),
        "suede": _policy(note="麂皮按皮革类处理（短绒边缘可微溢出 + 结构覆盖）",
                         base_pad_px=10, boundary_breach=1.2,
                         allow_flyaway_breach=True, max_pad_px=60, large_scale_breach=True),
        "patent": _policy(note="漆皮按皮革类处理（硬高光圈不溢出）",
                          base_pad_px=6, boundary_breach=1.0, max_pad_px=18),
        "pu": _policy(note="人造革按皮革类处理",
                      base_pad_px=8, boundary_breach=1.0, max_pad_px=24),
        "rubber": _policy(note="橡胶按皮革类处理（边界靠 mask）",
                          base_pad_px=6, boundary_breach=1.0, max_pad_px=18),
        "mesh": _policy(note="飞织网布：允许孔洞突破边界、跟随用户 scale",
                        base_pad_px=14, boundary_breach=1.5, max_pad_px=30),
        "canvas": _policy(note="帆布按纺织类处理，保持 4 图",
                          base_pad_px=10, boundary_breach=1.0, max_pad_px=30),
        "denim": _policy(note="牛仔按纺织类处理，保持 4 图",
                         base_pad_px=10, boundary_breach=1.0, max_pad_px=30),
        # 2 图直连（2026-12-07 报告验证：立体感显著优于 4 图）
        "fur": _policy(pipeline="two_image", two_image_template="fur",
                       note="长毛/短毛：2 图直连，毛丝立体；允许飞毛 + 大尺度结构覆盖",
                       base_pad_px=24, boundary_breach=2.5,
                       flyaway_px=20, allow_flyaway_breach=True,
                       max_pad_px=80, large_scale_breach=True),
        # 2026-12-08 关键修复：intent_fabric.resolve_material_key 返回 "fur_long"/"fur_short"
        # 但 DEFAULT_CONFIG 里只有 "fur"，导致 resolve() fallback 到 default！
        # 补全完整 key + 别名，让所有识别结果都能命中正确策略。
        "fur_long": _policy(pipeline="two_image", two_image_template="fur",
                            note="长毛皮草（intent_fabric 细分类）",
                            base_pad_px=24, boundary_breach=2.5,
                            flyaway_px=20, allow_flyaway_breach=True,
                            max_pad_px=80, large_scale_breach=True),
        "fur_short": _policy(pipeline="two_image", two_image_template="fur",
                             note="短毛羊羔绒（intent_fabric 细分类）",
                             base_pad_px=24, boundary_breach=2.5,
                             flyaway_px=18, allow_flyaway_breach=True,
                             max_pad_px=80, large_scale_breach=True),
        # 2026-12-09 新增：条纹/横条毛（棕白横条毛 fur_stripe）。
        # 特性同长毛，但必须走 stripe 专属模板把「条纹随 3D 毛发生长」写清楚，
        # 否则纯色 fur 模板的 "never a repeating pattern" 会让模型照抄 swatch 方格。
        "fur_stripe": _policy(pipeline="two_image", two_image_template="fur",
                              note="条纹/横条长毛（intent_fabric 细分类，专属 prompt）",
                              base_pad_px=24, boundary_breach=2.5,
                              flyaway_px=20, allow_flyaway_breach=True,
                              max_pad_px=80, large_scale_breach=True),
        "knit": _policy(pipeline="two_image", two_image_template="knit",
                        note="针织提花：2 图直连，保款式与刺绣；线圈微溢出 + 结构覆盖",
                        base_pad_px=18, boundary_breach=1.6,
                        flyaway_px=8, allow_flyaway_breach=True,
                        max_pad_px=80, large_scale_breach=True),
        "knit_rib": _policy(pipeline="two_image", two_image_template="knit",
                            note="罗纹针织（intent_fabric 细分类）",
                            base_pad_px=18, boundary_breach=1.6,
                            flyaway_px=8, allow_flyaway_breach=True,
                            max_pad_px=80, large_scale_breach=True),
        # 2026-12-08 新增：fleece 抓绒/摇粒绒，特性介于 fur 和 knit 之间
        "fleece": _policy(pipeline="two_image", two_image_template="fur",
                          note="抓绒/摇粒绒：允许绒圈突破边界 + 结构覆盖",
                          base_pad_px=20, boundary_breach=2.0,
                          flyaway_px=14, allow_flyaway_breach=True,
                          max_pad_px=80, large_scale_breach=True),
        # 2026-12-08 关键修复：intent_fabric 返回 "mesh_flyknit"，DEFAULT_CONFIG 只有 "mesh"
        "mesh_flyknit": _policy(note="飞织网布（intent_fabric 细分类）",
                                base_pad_px=14, boundary_breach=1.2, max_pad_px=24),
        # 2026-12-08 关键修复：intent_fabric 返回 "leather_pebbled"/"leather_smooth"
        "leather_pebbled": _policy(note="荔枝纹/压纹皮革（intent_fabric 细分类）",
                                   base_pad_px=8, boundary_breach=1.0, max_pad_px=24),
        "leather_smooth": _policy(note="光面皮革（intent_fabric 细分类）",
                                  base_pad_px=8, boundary_breach=1.0, max_pad_px=24),
    },
}

# 2026-12-07 分类预埋提示词：把每类的完整模板全文回填进默认配置。
# 单独放在这里而不是写进上面的字面量，是为了让「模板正文」只有一个来源
# (fabric_prompts.FOUR_IMAGE / TWO_IMAGE)，面板「恢复默认」也能拿到同一份。
try:
    import fabric_prompts as _fp
except Exception:                                           # noqa: BLE001
    _fp = None
if _fp is not None:
    for _key, _pol in DEFAULT_CONFIG["categories"].items():
        _pol["prompt_template"] = _fp.FOUR_IMAGE.get(
            _key, _fp.FOUR_IMAGE["default"])
        if _key in _fp.TWO_IMAGE:
            _pol["two_image_prompt"] = _fp.TWO_IMAGE[_key]

FIELDS = tuple(DEFAULT_CONFIG["categories"]["default"].keys())
TWO_IMAGE_TEMPLATES = ("auto", "fur", "knit")
FOUR_IMAGE_TEMPLATES = ("auto", "intent", "intent_fur")
PIPELINES = ("auto", "two_image", "four_image")
PROMPT_FIELDS = ("prompt_template", "two_image_prompt")


def _normalize(cfg: dict) -> dict:
    """补齐缺失分类/字段，剔除未知字段。返回新的 dict，不改入参。

    合并策略（2026-12-08 修复）:
      · DEFAULT_CONFIG 是所有分类的「系统默认」值，每类可以有专属 boundary_breach
        / base_pad_px / flyaway_px 等字段（如 fur=breach 2.5 / pad 24）。
      · 磁盘 JSON（cfg）是用户可能定制的覆盖值。
      · 对每类，初始化顺序:
          ① 如果该类在 DEFAULT_CONFIG 里有定义 → 用系统默认做 base
          ② 否则用 "default" 分类做 base
          ③ 然后 cfg 里该类的每个字段覆盖 base 上的同名字段
        这样 DEFAULT_CONFIG 里 fur 的 breach=2.5 不会被 default 的 breach=1.0 覆盖。
    """
    out = copy.deepcopy(DEFAULT_CONFIG)
    if not isinstance(cfg, dict):
        return out
    if "enabled" in cfg:
        out["enabled"] = bool(cfg["enabled"])
    cats = cfg.get("categories")
    if not isinstance(cats, dict):
        return out
    default_base = out["categories"]["default"]
    # 先把 DEFAULT_CONFIG 里的分类保留作为初始值（系统默认）
    _default_cats = copy.deepcopy(DEFAULT_CONFIG["categories"])
    for key, val in cats.items():
        if not isinstance(key, str) or not isinstance(val, dict):
            continue
        # 初始化：优先用 DEFAULT_CONFIG 里该类的系统默认值，
        # 没定义过才用 default 分类兜底
        if key in _default_cats and isinstance(_default_cats[key], dict):
            merged = copy.deepcopy(_default_cats[key])
        else:
            merged = copy.deepcopy(default_base)
        # 磁盘配置逐字段覆盖
        for f in FIELDS:
            if f in val:
                merged[f] = copy.deepcopy(val[f])
        out["categories"][key] = merged
    # 再补一遍 DEFAULT_CONFIG 里有但磁盘 cfg 里没有的分类（新增分类场景）
    for key in _default_cats:
        if key not in out["categories"]:
            out["categories"][key] = copy.deepcopy(_default_cats[key])
    return out


def load(path: str | os.PathLike | None = None, *, reload: bool = False) -> dict:
    """读取配置（带缓存）。文件不存在时返回 DEFAULT_CONFIG 的深拷贝。"""
    global _CACHE, _CACHE_PATH
    p = Path(path) if path else DEFAULT_PATH
    with _LOCK:
        if not reload and _CACHE is not None and _CACHE_PATH == str(p):
            return copy.deepcopy(_CACHE)
        cfg = copy.deepcopy(DEFAULT_CONFIG)
        try:
            if p.exists():
                raw = json.loads(p.read_text(encoding="utf-8"))
                cfg = _normalize(raw)
        except Exception:                                   # noqa: BLE001
            cfg = copy.deepcopy(DEFAULT_CONFIG)
        _CACHE, _CACHE_PATH = cfg, str(p)
        return copy.deepcopy(cfg)


def save(cfg: dict, path: str | os.PathLike | None = None) -> dict:
    """校验并落盘，同时刷新缓存。返回规范化后的配置。"""
    global _CACHE, _CACHE_PATH
    p = Path(path) if path else DEFAULT_PATH
    norm = _normalize(cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(norm, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(str(tmp), str(p))
        _CACHE, _CACHE_PATH = norm, str(p)
    return copy.deepcopy(norm)


def classify(name: str = "", category: str = "") -> str | None:
    """沿用 fabric_material.type_from_name 识别细分类；失败返回 None。"""
    try:
        import fabric_material
        return fabric_material.type_from_name(name or "", category or "")
    except Exception:                                       # noqa: BLE001
        return None


def resolve(mtype: str | None, cfg: dict | None = None) -> dict:
    """取某个细分类的生效策略。

    调用方负责优先级：req 显式参数 > 本函数结果 > 硬编码默认。
    cfg=None 时自动读缓存配置。
    """
    c = cfg if isinstance(cfg, dict) else load()
    cats = c.get("categories") or {}
    key = mtype if isinstance(mtype, str) and mtype in cats else "default"
    pol = dict(cats.get("default") or DEFAULT_CONFIG["categories"]["default"])
    pol.update(cats.get(key) or {})
    pol["matched"] = key
    pol["enabled"] = bool(c.get("enabled", True))
    return pol


def resolve_group(group: dict, cfg: dict | None = None) -> dict:
    """从前端 group（mat_name / mat_category / mat_class）解析策略。"""
    mtype = (group or {}).get("mat_class") or classify(
        (group or {}).get("mat_name") or "", (group or {}).get("mat_category") or "")
    return resolve(mtype, cfg)


def validate(cfg: dict) -> list[str]:
    """返回配置错误列表；空列表表示合法。给 API 保存前调用。"""
    errs = []
    if not isinstance(cfg, dict):
        return ["配置必须是对象"]
    cats = cfg.get("categories")
    if not isinstance(cats, dict):
        return ["categories 必须是对象"]
    for key, val in cats.items():
        if not isinstance(val, dict):
            errs.append(f"{key}: 策略必须是对象")
            continue
        if val.get("pipeline") not in PIPELINES:
            errs.append(f"{key}: pipeline 必须是 {PIPELINES}")
        if val.get("two_image_template") not in TWO_IMAGE_TEMPLATES:
            errs.append(f"{key}: two_image_template 必须是 {TWO_IMAGE_TEMPLATES}")
        if val.get("four_image_template") not in FOUR_IMAGE_TEMPLATES:
            errs.append(f"{key}: four_image_template 必须是 {FOUR_IMAGE_TEMPLATES}")
        try:
            px = int(val.get("flyaway_px", 0))
            if px < 0 or px > 24:
                errs.append(f"{key}: flyaway_px 必须在 0..24")
        except (TypeError, ValueError):
            errs.append(f"{key}: flyaway_px 必须是整数")
        if not isinstance(val.get("preset_override", {}), dict):
            errs.append(f"{key}: preset_override 必须是对象")
        for pf in PROMPT_FIELDS:
            if pf in val and not isinstance(val[pf], str):
                errs.append(f"{key}: {pf} 必须是文本")
    return errs


def prompt_for(mtype: str | None, cfg: dict | None = None) -> str:
    """取某类的 4 图完整提示词：配置自定义全文优先，否则内置默认。"""
    pol = resolve(mtype, cfg)
    override = pol.get("prompt_template") or ""
    if _fp is not None:
        return _fp.prompt_for(pol.get("matched"), override)
    return override or ""


def two_image_prompt_for(mtype: str | None, cfg: dict | None = None) -> str:
    """取某类的 2 图提示词：配置自定义全文优先，否则内置默认。"""
    pol = resolve(mtype, cfg)
    override = pol.get("two_image_prompt") or ""
    if _fp is not None:
        return _fp.two_image_prompt_for(pol.get("matched"), override)
    return override or ""


def category_of_group(group: dict) -> str | None:
    """从前端 group 解析分类键（mat_class 显式 > 名字/分类文字识别）。"""
    return (group or {}).get("mat_class") or classify(
        (group or {}).get("mat_name") or "", (group or {}).get("mat_category") or "")


def prompt_for_groups(groups: list[dict], cfg: dict | None = None) -> str:
    """多组提示词：单组/同类取该类全文；多类按组拼接各自材质段（带 REGION 标签）。

    这是「点击多个选区 → 选用多组提示词」的核心：每组只遵循自己的材质物理，
    不会把皮革 grain 套到同组的网布/毛绒上。多组串行时每组独立成子请求，
    自然走单组分支；非串行多组（一次喂多组）走 merge 分支。
    """
    types = [category_of_group(g) for g in (groups or [])]
    uniq = [t for t in dict.fromkeys(types) if t]
    c = cfg if isinstance(cfg, dict) else load()
    if len(uniq) <= 1:
        return prompt_for(uniq[0] if uniq else None, c)
    # 多类：优先把每类的自定义全文里的 FUSION 段抽出来拼；没有 fabric_prompts
    # 时退化为把各类全文直接拼接（仍保证每类规则都在）。
    if _fp is not None:
        return _fp.merge_multi(types)
    return "\n\n".join(
        f"REGION {i + 1} — {t}:\n{prompt_for(t, c)}" for i, t in enumerate(types))


def summary(cfg: dict | None = None) -> str:
    """一行式摘要，供启动日志/自检使用。"""
    c = cfg if isinstance(cfg, dict) else load()
    if not c.get("enabled", True):
        return "[面料策略] 总开关关闭（沿用硬编码行为）"
    rows = []
    for k, v in (c.get("categories") or {}).items():
        rows.append(f"{k}:{v.get('pipeline', 'auto')}")
    return "[面料策略] " + " ".join(rows)


# ===========================================================================
# 2026-12-08 新增：动态 pad / flyaway / 边界突破函数
#
# 核心思想：生成外扩量和飞毛长度不是固定像素，而是 = 基础值 × boundary_breach
# × 用户 scale 系数。用户把皮草放大到 3x 时，毛丝也应该放大 3x，外扩量也同步放大。
# ===========================================================================

def _user_scale_of(group: dict) -> float:
    """从 group 解析用户 scale 参数，兼容 pattern_spec 嵌套和 group 顶层两种。"""
    if not isinstance(group, dict):
        return 1.0
    try:
        ps = group.get("pattern_spec") or {}
        s = ps.get("scale")
        if s is None:
            s = group.get("scale", 1.0)
        v = float(s) if s is not None else 1.0
        # 2026-12-10 13:4x 修复（用户：缩小面料时毛和膨胀也必须一起缩小）：
        # 旧下限 0.5 把小 scale 全部抬成 x0.5 —— 用户设 x0.106 时，
        # pad/flyaway 仍按 24×2.5×0.5 算出 30px 外扩 + 25px 飞毛，
        # 毛自然又长又厚，成品边界整圈膨胀。这里只保留非法值保护，
        # 真实值一路按比例缩小（0.05 以下才视为脏数据）。
        return max(0.05, min(6.0, v))
    except (TypeError, ValueError):
        return 1.0


def _is_breach_allowed(mtype: str | None, mat_name: str = "", mat_category: str = "") -> bool:
    """启发式判断某材质是否允许边界突破（fur/knit/fleece 等）。
    除了查策略 allow_flyaway_breach，还兜底用 mat_name/mat_category 关键词匹配。"""
    breach_keywords = (
        "fur", "pile", "sherpa", "shearling", "plush", "fleece", "nap",
        "毛", "绒", "长毛", "短毛", "毛绒", "皮草", "抓绒", "摇粒绒", "羊羔绒",
        "knit", "织", "编", "提花", "罗纹", "线圈",
    )
    if mtype in ("fur", "knit", "fleece", "suede"):
        return True
    text = (mat_name or "") + " " + (mat_category or "")
    low = text.lower()
    return any(k in low or k in text for k in breach_keywords)


def expand_pad_for_group(group: dict, cfg: dict | None = None,
                         user_override_pad: int | None = None) -> int:
    """
    根据材质分类 + 用户 scale 系数计算该组的动态生成外扩像素 (pad)。

    公式:
        scale >= 1.0: pad = base_pad_px × boundary_breach × clip(scale, 0.05, 6.0)
        scale <  1.0: pad = 0（用户：面料缩小后毛更短，不再强制外扩）
        上限 = 该分类的 max_pad_px（fur/knit/fleece=80, leather=24, patent=18）

    用途：送 AI 的 mask 高亮图要在用户选区基础上外扩这么多像素，让模型知道
    「在选区外一圈也可以生成这种材质」——对 fur/knit 允许毛丝/线圈伸出边界，
    对 leather/mesh 保持边界对齐即可。

    2026-12-08 升级：
      · 硬上限改为分类专属 max_pad_px（DEFAULT_CONFIG 里 fur=80, leather=24）
      · fur/knit/fleece 大尺度结构覆盖场景需要 80px 外扩，足够覆盖鞋头鞋跟等
        选区外的大结构
    """
    pol = resolve_group(group, cfg)
    base = int(pol.get("base_pad_px", 6))
    breach = float(pol.get("boundary_breach", 1.0))
    scale = _user_scale_of(group)
    max_cap = int(pol.get("max_pad_px", 48))

    if user_override_pad is not None:
        try:
            return max(0, min(max_cap, int(user_override_pad)))
        except (TypeError, ValueError):
            pass

    # 2026-12-10 13:5x 用户定：面料缩小时毛本来就短，不再强制外扩；
    # 外扩只服务「放大后毛变长」的场景。scale<1 一律 0，膨胀交给生图模型
    # 按面料自己发挥（mask 只保留核心选区 + 少量软边）。
    if scale < 1.0:
        return 0

    pad = base * breach * scale
    pad = max(0, min(max_cap, int(round(pad))))
    return pad


def flyaway_px_for_group(group: dict, cfg: dict | None = None,
                         user_override: int | None = None) -> int:
    """
    计算该组的飞毛/绒圈延伸像素 (flyaway_px)，乘用户 scale。

    公式:
        scale >= 1.0: flyaway = policy_flyaway × boundary_breach × clip(scale, 0.05, 6.0)
        scale <  1.0: flyaway = 0（缩小面料不保留强制飞毛带）
        上限 40px，breach=1.0 或 allow_flyaway_breach=False 时直接返回 0

    用途：intent_v3 的软 alpha 飞毛保留、intent_two_image 的 flyaway_px。
    """
    pol = resolve_group(group, cfg)
    breach = float(pol.get("boundary_breach", 1.0))
    base = int(pol.get("flyaway_px", 0))
    allow = bool(pol.get("allow_flyaway_breach", False))
    scale = _user_scale_of(group)

    if user_override is not None:
        try:
            return max(0, min(40, int(user_override)))
        except (TypeError, ValueError):
            pass

    # 2026-12-10 13:5x 用户定：缩小面料 → 毛短，不保留强制飞毛带。
    if scale < 1.0:
        return 0

    # 边界突破系数不够，或显式禁止 → 不飞
    if breach < 1.3 or not allow:
        return 0
    if base <= 0:
        return 0

    flyaway = base * breach * scale
    return max(0, min(40, int(round(flyaway))))


def boundary_breach_prompt_text(group: dict, cfg: dict | None = None) -> str:
    """
    生成一段「允许边界突破」的 prompt 追加文本，给 fur/knit/fleece 等面料用。

    返回值由两层拼接（每层独立条件触发）：
      ① 小尺度飞毛：allow_flyaway_breach=True + breach>=1.3 时触发
         —— 毛丝/绒圈伸出选区几像素（flyaway_px）
      ② 大尺度结构覆盖：large_scale_breach=True 时触发
         —— 材质整体覆盖选区外的大结构（鞋头、鞋跟、鞋舌）
         —— 用户把 scale 放大时（如皮草 3x）这层格外重要，
            材质应当按放大后的尺度延伸到选区外结构上

    两层独立判断，都可能为空；拼接时跳过空段。
    """
    pol = resolve_group(group, cfg)
    mtype = category_of_group(group) or ""
    mat_name = (group.get("mat_name") or "")
    scale = _user_scale_of(group)
    pad = expand_pad_for_group(group, cfg)
    flyaway = flyaway_px_for_group(group, cfg)
    max_cap = int(pol.get("max_pad_px", 48))
    large_breach = bool(pol.get("large_scale_breach", False))

    _is_fur = mtype in ("fur", "fleece") or "fur" in mtype or "毛" in mat_name or "绒" in mat_name
    _is_knit = mtype == "knit" or "knit" in mtype or "织" in mat_name or "编" in mat_name
    _is_mesh = mtype == "mesh" or "mesh" in mtype or "网" in mat_name or "网眼" in mat_name or "飞织" in mat_name
    _is_suede = mtype == "suede" or "麂" in mat_name or "磨砂" in mat_name
    _is_leather = mtype == "leather" or "皮" in mat_name

    parts = []

    # ===== 第①层：小尺度飞毛/线圈伸出 =====
    breach = float(pol.get("boundary_breach", 1.0))
    allow = bool(pol.get("allow_flyaway_breach", False))
    if allow and breach >= 1.3 and flyaway > 0:
        if _is_fur:
            # 2026-12-09 17:42 措辞纠偏（三处与实图不符）：
            # ① 旧句 "PAST the white mask boundary" —— 送上去的 image 3 只有一条彩色
            #    轮廓线，**没有白色 mask 区域**（fill_alpha=0）；模型按"白块"去找，
            #    找不到就自己猜边界 → 该画的没画、该停的没停。
            # ② 这里再打一个 "Scale x{scale}" —— 与 HARD NUMBERS 的 LOCKED 数值冲突
            #    （本处 0.5~6.0 clamp，用户 0.37 被抬成 0.50 → 同一份 prompt 出现两个
            #    不同 scale，"数值调了没效果"的一半原因）。数值只由 HARD NUMBERS 给。
            parts.append(
                f"[MICRO BREACH — stray hairs]\n"
                f"Individual {mtype or 'fur'} hairs / tufts MUST grow PAST the coloured "
                f"outline drawn around the region in image 3 by ~{flyaway}px. That outline "
                f"marks the CORE area — hair tips naturally fluff and break past it. Do NOT "
                f"give the fur a neat flat cut edge. Strand thickness must match the "
                f"reference swatch — do NOT thin hairs just because they cross the outline."
            )
        elif _is_knit:
            parts.append(
                f"[MICRO BREACH — protruding stitches]\n"
                f"A few {mtype or 'knit'} edge loops stand proud ~{flyaway // 2}px beyond "
                f"the coloured outline in image 3 at their natural relief height. Do NOT "
                f"force a sharp flat cut — that outline marks core coverage, not a hard "
                f"guillotine. Stitch size and loop spacing must match the reference swatch."
            )
        elif _is_suede:
            parts.append(
                f"[MICRO BREACH — feathered nap]\n"
                f"The {mtype or 'suede'} fine nap fades feathered ~{flyaway // 2}px past "
                f"the coloured outline in image 3 — real suede nap does not end in a "
                f"geometric line."
            )

    # ===== 第②层：大尺度结构覆盖（鞋头鞋跟等选区外结构）=====
    # 2026-12-10 13:4x 修复（用户：缩小面料时毛/图案一起缩小，膨胀也应很小）：
    # 这段旧版**无条件注入**，x0.10 的细毛也被要求「盖住鞋头/鞋跟等选区外结构」，
    # 模型照做 → 成品在鞋头/鞋跟外糊出大块毛，边界膨胀严重。
    # 大尺度覆盖只在面料尺度不小于 1:1（未缩小）时才成立；缩小面料只允许微飞毛。
    if large_breach and scale >= 1.0:
        if _is_fur:
            # 皮草大尺度：用户把皮草放大时，毛丝才可能长到鞋头/鞋跟选区外的结构上
            parts.append(
                f"[LARGE-SCALE STRUCTURE BREACH — COVER OUTER STRUCTURES]\n"
                f"The {mtype or 'fur'} MUST NOT stop at the mask edge on large shoe structures. "
                f"At the TOE CAP — the fur pile MUST extend and cover the rounded toe surface "
                f"even if that toe cap area falls OUTSIDE the original mask. At the HEEL TAB / "
                f"HEEL COUNTER — the fur MUST wrap over the heel structure. At the COLLAR / "
                f"SHANK — fur may slightly spill onto the collar rim or shank area that the "
                f"mask originally excluded. The mask tells you WHERE TO START growing fur — "
                f"not where to STOP growing it on connected structures. The current FABRIC "
                f"SCALE is x{scale:.2f}: tuft size follows that number, so where tufts "
                f"naturally reach a connected structure let them cross — DO NOT clip them "
                f"back to the mask. The fur reads as a continuous three-dimensional "
                f"pile covering its natural anatomical surface — it does not have a cookie-cutter "
                f"shape matching the exact mask polygon. The expanded generation zone covers "
                f"~{pad}px beyond your original mask edge for this reason."
            )
        elif _is_knit:
            parts.append(
                f"[LARGE-SCALE STRUCTURE BREACH — COVER OUTER STRUCTURES]\n"
                f"The {mtype or 'knit'} fabrication MUST wrap continuously across shoe structures "
                f"even where the mask does not perfectly extend. Knit upper construction wraps "
                f"naturally over the toe cap, heel counter and collar rim — let your knit "
                f"continue across these structures rather than stopping at the mask edge. "
                f"At scale x{scale:.2f}, stitch size follows that number; let a few extra "
                f"rows cover a neighbouring panel organically — DO NOT terminate the knit "
                f"pattern abruptly at the mask polygon. Treat the mask as a coverage priority, "
                f"not a hard geometric boundary."
            )
        elif _is_suede:
            parts.append(
                f"[LARGE-SCALE STRUCTURE BREACH — soft coverage spill]\n"
                f"The {mtype or 'suede'} nap may softly extend onto neighbouring toe cap / heel "
                f"structures for a natural garment silhouette — real suede uppers don't end in a "
                f"perfectly sharp mask shape."
            )

    # ===== 第③层：mesh 网布专属 breach（孔洞结构越过边界）=====
    if _is_mesh:
        parts.append(
            f"[MESH BOUNDARY RULE — do NOT hard-cut at the tint edge]\n"
            f"The mesh pore pattern MUST NOT terminate sharply at the tinted mask edge. "
            f"Pores and yarns naturally flow beyond the visible tint boundary by ~{max(3, pad // 2)}px — "
            f"a real mesh upper does not have a cookie-cutter outline. Scale x{scale:.2f}: "
            f"if your pore size is already expanded to this scale, let the last row of pores "
            f"extend slightly past the tint; DO NOT clip the mesh to a perfect polygon."
        )

    # ===== 第④层：leather 皮革专属（缝线自然过渡）=====
    if _is_leather:
        parts.append(
            f"[LEATHER BOUNDARY RULE — do NOT hard-cut at the tint edge]\n"
            f"The leather panel edge MUST have a natural leather finishing, not a hard flat cut. "
            f"At the boundary where the tint fades out, the leather texture should gradually "
            f"blend over ~{max(2, pad)}px into the surrounding area — as if the leather panel "
            f"has a stitched seam or folded edge rather than being cut with a guillotine."
        )

    # ===== 第⑤层：所有材质的基础指令（最后保底，确保至少有一条）=====
    if not parts:
        parts.append(
            f"[BOUNDARY RULE — apply to all materials]\n"
            f"The tinted mask marks the CORE coverage area — do NOT draw a hard geometric "
            f"cut exactly at the tint edge. Let your material texture extend smoothly ~"
            f"{max(2, pad)}px beyond the visible tint for a natural transition."
        )

    if not parts:
        return ""
    return "\n" + "\n\n".join(parts)


def max_send_refs_for(n_groups: int) -> int:
    """
    多选区参考图数量上限。模型通常最多接收 12 张参考图 (含原图和 mask)，
    给每组分配 geo_ref + pbr_ref 时要控总量，超了就砍低优先级的。

    返回最多允许的「额外参考图」(不含原图/小样/锚点/mask 那些核心图)。
    """
    if n_groups <= 1:
        return 6
    if n_groups <= 2:
        return 8
    if n_groups <= 3:
        return 6
    if n_groups <= 5:
        return 5
    return 3


def per_group_radius_for(base_radius: int, groups: list[dict],
                         cfg: dict | None = None) -> list[int]:
    """
    为每组返回独立的外扩半径 (用于 _expand_group_masks 的 per-group 场景)。

    公式: per_group_radius[i] = ceil(base_radius × boundary_breach[i] × scale[i])
    非 breach 组半径不变；fur/knit/fleece 按 breach 放大。

    Returns:
        list[int] — 与 groups 等长，每组一个 radius
    """
    out = []
    for g in (groups or []):
        pol = resolve_group(g, cfg)
        breach = float(pol.get("boundary_breach", 1.0))
        scale = _user_scale_of(g)
        r = base_radius * breach * scale
        out.append(max(0, int(round(r))))
    return out
