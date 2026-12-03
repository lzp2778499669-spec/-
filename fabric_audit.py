#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
面料库自检：新加面料后跑一遍，提前拦住「短毛被画成长毛 / 锁错织纹」这类坑。

用法：
    python fabric_audit.py            # 打印完整报告
    python fabric_audit.py --quiet    # 只打印有问题的条目

背景（2026-11-26 实测）：
    fabric_seamless.scan_new_fabrics() 把新拷进 web/fabrics/ 的图片收录进
    index.json 时，只写 {name: 文件名, file: 文件名}，category / pack 都是空的。
    后果有两层：
      1) 提示词层：type_from_name() 只能拿文件名猜材质。名字带「毛」就归 fur，
         而 fur 的默认描述是长毛皮草 → 短毛也会被画成长毛。
      2) 像素层：pbr_texture.resolve_pack() 猜不到包就回落默认 textile_knit_cream，
         纹理锁定会把新面料的高频纹理锁成针织纹 → 完全画错。
    所以新面料必须在 index.json 里补齐 category / pack，并在名字里写明
    「短毛 / 短绒 / 剪绒 / 平绒」这类语义。本脚本逐条检查这件事。

退出码：0 = 无 error；1 = 至少一条 error（可直接用于脚本/CI）。
"""
from __future__ import annotations

import io
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

FAB_DIR = os.path.join(HERE, "web", "fabrics")
INDEX = os.path.join(FAB_DIR, "index.json")
PACK_ROOT = os.path.join(HERE, "material_kb", "pbr")

# 毛绒语义：命中后必须显式说明长毛还是短毛，否则 fur 默认按长毛画。
FURRY_HINTS = ("毛", "绒", "fur", "pile", "plush", "velvet", "velour",
               "羊羔", "摇粒", "雪尼尔", "珊瑚绒", "长毛", "短毛")
LONG_HINTS = ("长毛", "长绒", "毛茸", "蓬松", "长毛绒", "shagg", "long pile",
              "long-pile", "fuzzy", "fluffy")


def _load_packs() -> list[str]:
    out = []
    if not os.path.isdir(PACK_ROOT):
        return out
    for d in sorted(os.listdir(PACK_ROOT)):
        if os.path.isfile(os.path.join(PACK_ROOT, d, "pack.json")):
            out.append(d)
    return out


def _pack_category(pack: str) -> str:
    try:
        with io.open(os.path.join(PACK_ROOT, pack, "pack.json"), encoding="utf-8") as f:
            return str(json.load(f).get("category") or "")
    except Exception:                                          # noqa: BLE001
        return ""


def _read_index() -> tuple[list, str | None]:
    if not os.path.isfile(INDEX):
        return [], f"找不到 {INDEX}"
    try:
        with io.open(INDEX, encoding="utf-8") as f:
            d = json.load(f)
        if not isinstance(d, list):
            return [], "index.json 顶层必须是列表"
        return d, None
    except Exception as e:                                    # noqa: BLE001
        return [], f"index.json 解析失败: {type(e).__name__}: {e}"


def audit_one(item: dict, packs: list[str]) -> dict:
    """检查单条面料条目，返回 {name, level, problems, advice, ...}。"""
    name = str(item.get("name") or "").strip()
    file = str(item.get("file") or "").strip()
    cat = str(item.get("category") or "").strip()
    pack = str(item.get("pack") or "").strip()
    tile = str(item.get("tile") or "").strip()
    problems: list[str] = []
    advice: list[str] = []

    if not file:
        problems.append("缺 file 字段")
    elif not os.path.isfile(os.path.join(FAB_DIR, file)):
        problems.append(f"图片不存在: {file}")

    # 1. 提示词层：名字/分类有没有材质语义
    semantic = None
    try:
        import fabric_material as fm
        semantic = fm.type_from_name(name, cat)
        short = fm.is_short_pile(name, cat)
    except Exception:                                          # noqa: BLE001
        short = any(h in f"{name} {cat}".lower() for h in
                    ("短毛", "短绒", "剪绒", "平绒", "short pile", "short-pile",
                     "velour", "velvet", "cropped"))
    if not semantic:
        problems.append("name/category 无材质语义，提示词只能靠像素统计猜")
        advice.append("在 name 里写明材质，例如「蓝色短毛绒」「米白网眼」")
    elif semantic == "fur":
        hay = f"{name} {cat}".lower()
        has_long = any(h in hay for h in LONG_HINTS)
        # 已知 fur 包能反推毛长：fur_cream 是短毛、fur_stripe 是长毛条纹。
        # 短毛包 + 没写短毛语义 = 提示词(长毛)和纹理锁定(短毛)互相打架，必须报。
        short_pack = "cream" in pack.lower() or "short" in pack.lower()
        long_pack = "stripe" in pack.lower() or "long" in pack.lower()
        if short_pack and not short:
            problems.append("pack 是短毛包，但 name 没写「短毛/短绒/剪绒」→ 提示词仍按长毛写")
            advice.append("name 改成带「短毛/短绒/剪绒/平绒」，例如「米白短毛」")
        elif not short and not has_long and not long_pack:
            problems.append("毛绒类未标明长/短毛 → 默认按「长毛皮草」写提示词")
            advice.append("短毛请在 name 带「短毛/短绒/剪绒/平绒」；长毛带「长毛/长绒」")

    # 2. 像素层：PBR 包决定纹理锁定锁什么织纹
    cat_packs = [p for p in packs if _pack_category(p) == cat] if cat else []
    if not pack:
        if cat_packs:
            problems.append(f"缺 pack → 会按 category 取第一个包 {cat_packs[0]}"
                            "（配色/毛长可能不对）")
        else:
            problems.append("缺 pack → 纹理锁定会回落默认 textile_knit_cream（锁成针织纹）")
        if semantic in ("mesh",):
            advice.append("pack 填 mesh_blue_waffle / mesh_white / mesh_black")
        elif semantic == "fur":
            advice.append("pack 填 fur_cream（短毛）或 fur_stripe（长毛条纹）")
        elif semantic == "leather":
            advice.append("pack 填 leather_emboss / leather_tile")
        elif semantic == "suede":
            advice.append("pack 填 suede_plain / suede_quilt")
        else:
            advice.append("pack 填一个和面料同类的包；可用 python fabric_audit.py --packs 查看")
    elif pack not in packs:
        problems.append(f"pack「{pack}」不存在 → 会回落默认包")
        advice.append(f"可选包：{', '.join(packs)}")

    if not cat:
        problems.append("缺 category → PBR 包无法按分类精确匹配")
        advice.append("category 填：网布 / 皮革 / 麂皮 / 皮草 / 针织 之一")
    elif not pack and len(cat_packs) > 1:
        # resolve_pack 按 category 匹配时会取列表第一个包。皮草/网布/皮革下
        # 都有多个包，只写 category 不写 pack 会锁到「排序第一个」的配色和毛长。
        advice.append("当前分类有多个包（" + " / ".join(cat_packs)
                      + "），显式挑一个填进 pack 才不会锁错配色")

    # 3. 无缝图：循环预览的接缝
    if not tile:
        problems.append("缺 tile → 循环模式用单张原图硬拼，会有明显接缝")
        advice.append("重启一次服务，会自动补 seamless 图（或调 /api/fabrics/tile）")
    elif not os.path.isfile(os.path.join(FAB_DIR, tile)):
        problems.append(f"tile 文件不存在: {tile}")
        advice.append("重启一次服务自动补，或删掉这条 tile 字段让它重建")

    level = "error" if any(p.startswith("图片不存在") or "不存在" in p and "pack" in p
                           for p in problems) else ("warn" if problems else "ok")
    return {"name": name or file or "(无名)", "file": file, "level": level,
            "problems": problems, "advice": advice,
            "semantic": semantic or "unknown", "short": bool(short),
            "category": cat, "pack": pack}


def audit_all() -> tuple[dict, str | None]:
    items, err = _read_index()
    packs = _load_packs()
    rows = [audit_one(it, packs) for it in items if isinstance(it, dict)]
    return {"rows": rows, "packs": packs, "count": len(rows)}, err


def summary(report: dict) -> str:
    rows = report.get("rows", [])
    bad = [r for r in rows if r["level"] != "ok"]
    errs = sum(1 for r in rows if r["level"] == "error")
    if not bad:
        return f"[面料自检] {len(rows)} 条全部合格"
    names = "、".join(r["name"] for r in bad[:5])
    more = f" 等 {len(bad)} 条" if len(bad) > 5 else ""
    return (f"[面料自检] {len(rows)} 条中有 {len(bad)} 条需处理"
            f"（error {errs}）：{names}{more}　→ 运行 python fabric_audit.py 看详情")


def main() -> int:
    args = set(sys.argv[1:])
    report, err = audit_all()
    if err:
        print(f"[面料自检] {err}")
        return 1
    rows, packs = report["rows"], report["packs"]
    print(f"[面料自检] web/fabrics/index.json · {len(rows)} 条 · 可选包 {len(packs)} 个")
    if "--packs" in args:
        print("  可选 PBR 包：" + ", ".join(packs))
    for r in rows:
        icon = {"ok": "OK ", "warn": "WARN", "error": "FAIL"}[r["level"]]
        print(f"  [{icon}] {r['name']}  (type={r['semantic']}"
              + ("/短毛" if r["short"] else "") + f", pack={r['pack'] or '空'})")
        if "--quiet" in args and r["level"] == "ok":
            continue
        for p in r["problems"]:
            print(f"        ! {p}")
        for a in r["advice"]:
            print(f"        → {a}")
    print("  规则：name 写明材质与长短毛 · category 填分类 · pack 填同类 PBR 包 · tile 自动补")
    print("  最短示例：{\"name\": \"奶油色短毛绒\", \"file\": \"cream.jpg\", "
          "\"category\": \"皮草\", \"pack\": \"fur_cream\"}")
    return 1 if any(r["level"] == "error" for r in rows) else 0


if __name__ == "__main__":
    raise SystemExit(main())
