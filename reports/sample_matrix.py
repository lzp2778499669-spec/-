#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sample_matrix.py — 按矩阵批量采样本（G0 扩容）

为什么要有这个脚本
------------------
第一版基线只有 5 组、全是同一只鞋的皮革区、全在色系页。它能证明「纹理不是
瓶颈」，但证明不了「多选区会不会残留」「相交选区听谁的」「换材质还能不能看」，
更给不出面料页的任何数据。本脚本按**覆盖面**而不是条数排矩阵：

  底图      A = 场景灰底 · 复古多材质跑鞋（1024²）
            B = 纯白底 · 灰白竞速鞋（1800×2400，结构最碎、最易失败）
  色域      跨色相（红/绿/蓝/黄）、明度极值（近黑/近白/白到白）
  材质      皮革 / 网布（半透）/ 外底（橡胶暗部）/ 中底 / 内衬（被包住）
  多选区    2 组、3 组同时改（痛点①：原图残留）
  相交      故意膨胀让两组 mask 重叠（痛点②：相交听谁的）
  面料页    同一选区换三种材质（痛点④）；透空网布（最难）

用法
----
    python reports/sample_matrix.py --list                 # 只看矩阵
    python reports/sample_matrix.py                        # 跑全部未完成的
    python reports/sample_matrix.py --only c1 f0           # 按 id 前缀过滤
    python reports/sample_matrix.py --budget 25            # 跑满 25 分钟就停
    python reports/sample_matrix.py --force c06            # 强制重跑

产出
----
    reports/bases/<K>.png             底图（从原位置拷进来，入库）
    reports/bases/<K>.seg.json        分割结果（缓存，只跑一次）
    reports/samples/<id>/base.png     底图
    reports/samples/<id>/final.png    AI 成片
    reports/samples/<id>/mask_<n>.png 第 n 组选区（白=选区）
    reports/samples/<id>/prompt.txt   实际提示词
    reports/samples/<id>/meta.json    配置与耗时
    reports/samples.json              登记表（每组一条，供 ab_bench 吃）
"""
import argparse
import base64
import io
import json
import os
import shutil
import sys
import time
import traceback
import urllib.request

from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
API = "http://127.0.0.1:8770"
BASES_DIR = os.path.join(HERE, "bases")
SAMP_DIR = os.path.join(HERE, "samples")
MANIFEST = os.path.join(HERE, "samples.json")
PBR_DIR = os.path.join(ROOT, "material_kb", "pbr")

# ---------------------------------------------------------------- 底图
BASES = [
    # key, 源文件, 说明
    ("A", os.path.join(ROOT, "web", "demo.jpg"),
     "场景灰底 · 复古跑鞋（绿/米拼色，皮革+网布+内衬）"),
    ("B", os.path.join(ROOT, "..", "_cleanup_archive_20261203", "root", "_ab_原图.png"),
     "纯白底 · 灰白竞速鞋（结构碎、大底齿纹密，最易失败）"),
]

# ---------------------------------------------------------------- 矩阵
# part 用分割接口的 nameE。color 为色系目标色；pack 为面料包名（面料页）。
# inflate: 让该组 mask 外扩 N 像素，用来制造「两块选区相交」。
M = [
    # ---- 底图 A · 单组色域边界（c01~c05 已覆盖米/砖红/藏蓝/绿/白）----
    dict(id="c06", base="A", part="leather", color="#141414",
         why="近黑：明度极值，模型最爱留高光"),
    dict(id="c07", base="A", part="leather", color="#E8B923",
         why="高饱和黄：色相最难，容易漂成土黄"),
    dict(id="c08", base="A", part="mesh", color="#E6D3B3",
         why="半透网布浅色：透空结构会露出底色"),
    dict(id="c09", base="A", part="mesh", color="#22324A",
         why="半透网布深色：透空+深色，最容易漏"),
    dict(id="c10", base="A", part="outsole", color="#B5651D",
         why="橡胶外底：小面积+深暗部，独立部件"),
    dict(id="c11", base="A", part="lining", color="#7A2E4A",
         why="内衬：被皮革包住的小区域，残留高发"),
    # ---- 底图 A · 多选区（痛点①）----
    dict(id="c12", base="A", groups=[
        dict(part="leather", color="#1B3A5C"),
        dict(part="outsole", color="#141414")],
         why="2 组同时改：皮革与鞋底颜色不同，测原图残留"),
    dict(id="c13", base="A", groups=[
        dict(part="leather", color="#C0392B"),
        dict(part="mesh", color="#E6D3B3"),
        dict(part="midsole", color="#F0EDE6")],
         why="3 组同时改：皮革+网布+中底，测多组串色"),
    # ---- 底图 A · 相交选区（痛点②）----
    dict(id="c14", base="A", groups=[
        dict(part="leather", color="#1B3A5C"),
        dict(part="lace", color="#F2F2F0", inflate=12)],
         why="鞋带膨胀 12px 咬进皮革：相交处听谁的"),
    dict(id="c15", base="A", groups=[
        dict(part="leather", color="#C0392B"),
        dict(part="lining", color="#E6D3B3", inflate=10)],
         why="内衬膨胀咬进皮革：天然重叠区的归属"),
    # ---- 底图 B · 白底最难场景 ----
    dict(id="c16", base="B", part="leather", color="#141414",
         why="白底灰白鞋改近黑：边缘溢出最刺眼"),
    dict(id="c17", base="B", part="leather", color="#8B1A1A",
         why="白底深红：中间明度，看色相保真"),
    dict(id="c18", base="B", part="leather", color="#FFFFFF",
         why="白→白：零变化对照，测「无谓改动」"),
    dict(id="c19", base="B", part="midsole", color="#2B2B2B",
         why="白中底改黑：长条大区域+齿纹阴影"),
    dict(id="c20", base="B", groups=[
        dict(part="leather", color="#2E7D32"),
        dict(part="midsole", color="#EFE7D8")],
         why="白底 2 组：深绿鞋面+米中底"),
    dict(id="c21", base="B", part="mesh", color="#1B3A5C",
         why="白底网布深蓝：透空骨架+白底"),
    # ---- 面料页（痛点③④）----
    dict(id="f01", base="A", page="fabric", part="leather", pack="leather_lychee_brown",
         why="皮革区贴荔枝纹皮革：基准"),
    dict(id="f02", base="A", page="fabric", part="leather", pack="suede_matte_brown",
         why="同一选区换绒面：材质换了还要像长在鞋上"),
    dict(id="f03", base="A", page="fabric", part="leather", pack="mesh_white",
         why="同一选区换透空网布：最难的一档"),
    dict(id="f04", base="A", page="fabric", groups=[
        dict(part="leather", pack="leather_lychee_orange"),
        dict(part="outsole", pack="mesh_black")],
         why="2 组 2 材质：皮革鞋面+网布外底，测分组不串味"),
    dict(id="f05", base="B", page="fabric", part="leather", pack="textile_herringbone_cream",
         why="白底鞋面贴人字纹布：浅色布+白底"),
    dict(id="f06", base="B", page="fabric", part="midsole", pack="leather_lychee_brown",
         why="白中底贴皮革：跨材质换到发泡层"),
    dict(id="f07", base="B", page="fabric", part="mesh", pack="mesh_white",
         why="白底网布区贴白网布：同色不同纹"),
    dict(id="f08", base="A", page="fabric", part="lining", pack="suede_quilt",
         why="内衬贴绗缝绒面：被包住的小区域"),
]


def norm(item):
    """统一成 groups 列表。"""
    if item.get("groups"):
        return item["groups"]
    return [dict(part=item["part"], color=item.get("color"), pack=item.get("pack"),
                 inflate=item.get("inflate"))]


# ---------------------------------------------------------------- 基础工具
def b64url(im, fmt="PNG"):
    b = io.BytesIO()
    im.save(b, fmt)
    return "data:image/%s;base64,%s" % (fmt.lower(), base64.b64encode(b.getvalue()).decode())


def save_url(url, path):
    Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[-1]))).convert("RGB").save(path)


def post(path, payload, timeout=1200):
    req = urllib.request.Request(
        API + path, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def load_base(key):
    for k, src, _ in BASES:
        if k != key:
            continue
        dst = os.path.join(BASES_DIR, key + ".png")
        if not os.path.exists(dst):
            os.makedirs(BASES_DIR, exist_ok=True)
            shutil.copyfile(src, dst)
        return Image.open(dst).convert("RGB")
    raise SystemExit("未知底图 %s" % key)


def seg_base(key):
    """底图分割：结果缓存到 bases/<K>.seg.json，只跑一次。"""
    jp = os.path.join(BASES_DIR, key + ".seg.json")
    if os.path.exists(jp):
        return json.load(open(jp, encoding="utf-8"))
    im = load_base(key)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    d = post("/api/seg", {"base64_string": base64.b64encode(buf.getvalue()).decode(),
                          "module": "color"}, timeout=600)
    if d.get("code") != 0 or not d.get("masks"):
        raise SystemExit("底图 %s 分割失败：%s" % (key, d.get("msg")))
    json.dump(d, open(jp, "w", encoding="utf-8"), ensure_ascii=False)
    return d


def part_masks(key):
    """把分割多边形光栅化成 {nameE: Image('L')}，尺寸与底图一致。"""
    im = load_base(key)
    W, H = im.size
    cache = os.path.join(BASES_DIR, key + ".masks")
    os.makedirs(cache, exist_ok=True)
    out = {}
    d = seg_base(key)
    for m in d["masks"]:
        ne = m["nameE"]
        p = os.path.join(cache, ne + ".png")
        if not os.path.exists(p):
            mi = Image.new("L", (W, H), 0)
            dr = ImageDraw.Draw(mi)
            pts = [(float(q[0]), float(q[1])) for q in m["maskCoords"]]
            if len(pts) >= 3:
                dr.polygon(pts, fill=255)
            mi.save(p)
        out[ne] = Image.open(p).convert("L")
    return out


def inflate(mask, px):
    if not px:
        return mask
    # MaxFilter 只吃奇数核，且上限很大时很慢；12px 以内够用
    k = int(px) * 2 + 1
    return mask.filter(ImageFilter.MaxFilter(k if k % 2 else k + 1))


def bbox_of(mask):
    bb = mask.getbbox()
    if not bb:
        return None
    return [max(0, bb[0] - 4), max(0, bb[1] - 4), bb[2] + 4, bb[3] + 4]


def solid_card(hex_color, w, h):
    c = tuple(int(hex_color[i:i + 2], 16) for i in (1, 3, 5))
    return Image.new("RGB", (max(1, int(w)), max(1, int(h))), c)


def pack_albedo(pack):
    p = os.path.join(PBR_DIR, pack, "albedo.png")
    if not os.path.exists(p):
        raise SystemExit("面料包缺 albedo：%s" % p)
    return Image.open(p).convert("RGB")


def pack_label(pack):
    p = os.path.join(PBR_DIR, pack, "pack.json")
    if os.path.exists(p):
        try:
            return json.load(open(p, encoding="utf-8")).get("label") or pack
        except Exception:
            pass
    return pack


# ---------------------------------------------------------------- 造组
def build_groups(item, masks, base_size, for_preview):
    """返回 (groups, targets, used_masks)。used_masks 是该组真正用的位图（含膨胀）。"""
    gs, tg, used = [], [], []
    for i, spec in enumerate(norm(item)):
        part = spec["part"]
        if part not in masks:
            raise SystemExit("%s 底图 %s 没有部件 %s（有：%s）"
                             % (item["id"], item["base"], part, "/".join(masks)))
        m = masks[part]
        if spec.get("inflate"):
            m = inflate(m, spec["inflate"])
        bb = bbox_of(m) or [0, 0, base_size[0], base_size[1]]
        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
        is_fabric = item.get("page") == "fabric"
        if is_fabric:
            pack = spec["pack"]
            g = {
                "name": "%s·%s#%d" % (pack_label(pack), part, i + 1),
                "fabric": b64url(pack_albedo(pack)),
                "scale": 1, "ox": 0, "oy": 0, "rot": 0,
                "opacity": 1, "bright": 1, "mode": "repeat",
                "mat_name": pack_label(pack), "mat_category": "",
                "pbr_pack": pack,
                "masks": [{"name": part, "mask": b64url(m)}],
            }
            tg.append({"i": i, "part": part, "pack": pack, "bbox": bb, "mode": "fabric"})
        else:
            col = spec["color"].upper()
            spec_col = {"mode": "single", "stops": [{"px": col, "l": 0}], "label": col}
            card = solid_card(col, bw, bh)
            g = {
                "name": "%s·色系#%d" % (part, i + 1),
                "fabric": b64url(card),
                "color_spec": spec_col,
                "scale": 1,
                "ox": bb[0] if for_preview else 0,
                "oy": bb[1] if for_preview else 0,
                "rot": 0, "opacity": 1, "bright": 1,
                "mode": "single" if for_preview else "repeat",
                "mat_name": part, "mat_category": "", "pbr_pack": "",
                "masks": [{"name": part, "mask": b64url(m)}],
            }
            cov = coverage(m)
            tg.append({"i": i, "part": part, "color": col, "bbox": bb,
                       "mode": "single", "coverage": cov})
        gs.append(g)
        used.append(m)
    return gs, tg, used


def coverage(mask):
    px = mask.histogram()
    on = px[255] if len(px) > 255 else 0
    tot = mask.size[0] * mask.size[1]
    return round(100.0 * on / tot, 2) if tot else 0.0


# ---------------------------------------------------------------- 主流程
def done(item):
    d = os.path.join(SAMP_DIR, item["id"])
    mp = os.path.join(d, "meta.json")
    if not os.path.exists(os.path.join(d, "final.png")):
        return False
    try:
        return bool(json.load(open(mp, encoding="utf-8")).get("complete"))
    except Exception:
        return False


def run_one(item):
    sid = item["id"]
    outdir = os.path.join(SAMP_DIR, sid)
    os.makedirs(outdir, exist_ok=True)
    base = load_base(item["base"])
    masks = part_masks(item["base"])
    W, H = base.size
    page = item.get("page") or "color"

    gs_pv, tg, used = build_groups(item, masks, base.size, for_preview=True)
    gs_gen, _, _ = build_groups(item, masks, base.size, for_preview=False)

    print("  %-4s %sx%s %d 组 %s" % (sid, W, H, len(gs_gen),
          " | ".join(("%s→%s" % (t["part"], t.get("color") or t.get("pack"))) for t in tg)))

    # 落盘底图与每组实际用的选区位图（含膨胀后的形状）
    base.save(os.path.join(outdir, "base.png"))
    for t, m in zip(tg, used):
        m.save(os.path.join(outdir, "mask_%d.png" % (t["i"] + 1)))

    t0 = time.time()
    pv = post("/api/color_preview", {"base": b64url(base), "groups": gs_pv,
                                     "material_aware": True}, timeout=600)
    if not pv.get("ok"):
        raise RuntimeError("preview 失败：%s" % pv.get("msg"))
    save_url(pv["image"], os.path.join(outdir, "preview.png"))
    pv_s = time.time() - t0

    body = {
        "module": page, "base": b64url(base), "groups": gs_gen, "quality": "2k",
        "weight_direct": True, "texture_lock": True, "pbr_local": False,
        "color_mode": (page == "color"),
    }
    t0 = time.time()
    d = post("/api/generate", body, timeout=1500)
    el = time.time() - t0
    if not d.get("ok"):
        raise RuntimeError("generate 失败：%s" % d.get("msg"))
    save_url(d["image"], os.path.join(outdir, "final.png"))
    if d.get("image_raw"):
        save_url(d["image_raw"], os.path.join(outdir, "raw.png"))
    prompt = d.get("prompt") or ""
    open(os.path.join(outdir, "prompt.txt"), "w", encoding="utf-8").write(prompt)

    meta = {
        "id": sid, "page": page, "base_key": item["base"], "why": item.get("why"),
        "base_size": [W, H], "groups": tg, "preview_s": round(pv_s, 1),
        "wall_clock_s": round(el, 1), "n_calls": 1,
        "prompt_chars": len(prompt), "n_images": prompt.count("Figure"),
        "pipeline": d.get("pipeline"), "captured_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "complete": True,
    }
    for k in ("expand", "texture_lock"):
        if isinstance(d.get(k), dict):
            meta[k] = {kk: d[k].get(kk) for kk in ("enabled", "radius_px", "gaps", "clipped")}
    json.dump(meta, open(os.path.join(outdir, "meta.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("       ok %.0fs prompt=%d 字符" % (el, len(prompt)))
    return meta


def register(sid):
    """把一条样本的每组登记进 samples.json（ab_bench 按组打分）。"""
    mp = os.path.join(SAMP_DIR, sid, "meta.json")
    meta = json.load(open(mp, encoding="utf-8"))
    doc = {"samples": []}
    if os.path.exists(MANIFEST):
        try:
            doc = json.load(open(MANIFEST, encoding="utf-8"))
        except Exception:
            doc = {"samples": []}
    keep = [s for s in doc["samples"] if not str(s["id"]).startswith(sid + "-g")
            and s["id"] != sid]
    for t in meta["groups"]:
        e = {
            "id": "%s-g%d" % (sid, t["i"] + 1),
            "page": meta["page"],
            "base": "samples/%s/base.png" % sid,
            "final": "samples/%s/final.png" % sid,
            "mask": "samples/%s/mask_%d.png" % (sid, t["i"] + 1),
            "base_key": meta["base_key"], "part": t["part"],
            "note": meta.get("why") or "",
            "wall_clock_s": meta.get("wall_clock_s"),
            "n_calls": meta.get("n_calls"),
            "prompt_chars": meta.get("prompt_chars"),
            "n_images": meta.get("n_images"),
        }
        if meta["page"] == "color":
            e["target_hex"] = t["color"]
        else:
            e["pack"] = t.get("pack")
        keep.append(e)
    doc["samples"] = keep
    json.dump(doc, open(MANIFEST, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="只打印矩阵")
    ap.add_argument("--only", nargs="*", default=None, help="按 id 前缀过滤")
    ap.add_argument("--force", nargs="*", default=None, help="强制重跑这些 id")
    ap.add_argument("--budget", type=float, default=0, help="分钟预算，超了就停")
    a = ap.parse_args()

    items = M
    if a.only:
        items = [m for m in M if any(m["id"].startswith(p) for p in a.only)]

    if a.list:
        print("%-5s %-5s %-6s %-28s %s" % ("id", "底图", "页", "改动", "为什么"))
        for m in items:
            ch = " | ".join("%s→%s" % (s["part"], s.get("color") or s.get("pack"))
                            for s in norm(m))
            print("%-5s %-5s %-6s %-28s %s" % (m["id"], m["base"], m.get("page") or "color",
                                               ch, m.get("why", "")))
        n_ok = sum(1 for m in items if done(m))
        print("\n共 %d 组，已完成 %d，待跑 %d" % (len(items), n_ok, len(items) - n_ok))
        return 0

    todo = [m for m in items
            if (a.force and m["id"] in a.force) or not done(m)]
    print("待跑 %d 组：%s" % (len(todo), " ".join(m["id"] for m in todo)))
    t_start = time.time()
    ok, fail = [], []
    for n, m in enumerate(todo, 1):
        if a.budget and (time.time() - t_start) / 60.0 > a.budget:
            print("\n预算 %.0f 分钟到，停在 %s 之前。剩余 %d 组。"
                  % (a.budget, m["id"], len(todo) - n + 1))
            break
        print("[%d/%d] %s  %s" % (n, len(todo), m["id"], m.get("why", "")))
        for attempt in (1, 2):
            try:
                run_one(m)
                register(m["id"])
                ok.append(m["id"])
                break
            except Exception as e:
                print("       失败(%d/2)：%s" % (attempt, e))
                if attempt == 2:
                    fail.append((m["id"], str(e)))
                else:
                    time.sleep(3)
    print("\n完成 %d 组：%s" % (len(ok), " ".join(ok)))
    if fail:
        print("失败 %d 组：" % len(fail))
        for sid, err in fail:
            print("  %-5s %s" % (sid, err[:160]))
    print("总耗时 %.1f 分钟" % ((time.time() - t_start) / 60.0))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\n中断。已完成的样本都已登记，可重跑续上。")
        sys.exit(130)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
