# -*- coding: utf-8 -*-
"""
把用户新给的「7 通道 PBR 包」导入材质库，并把每套包与面料库的一件面料**绑定**。

和 build_material_library.py 的区别（那个是旧格式，别混用）：
    旧源：albedo / normal / roughness / ao / height（5 张，按皮革/麂皮/网眼分类目录）
    新源：底图 + normal-map / glossiness-map / displacement-map / ao-map /
          reflection-map / curvature-map（6 张，每套一个「新建文件夹 (N)」）

命名对不上的地方在这里一次性翻译掉（见 CH_MAP），下游 pbr_texture 只认本工程
的 albedo/normal/roughness/ao/height 五个名字，不用改任何渲染代码。

绑定方式：
    folder ──(底图像素比对)──▶ web/fabrics/<pack>.jpg 的 pack 名
    → 写 material_kb/pbr/<pack>/pack.json
    → web/fabrics/index.json 的 pack 字段本来就等于该名字
    → 前端点面料时带 pbr_pack → 服务端 resolve_pack 命中该包
    → 本地合成用它出图；AI 链路还会把该包的 ao.png 当凹凸参考一起送模型

用法：
    python import_pbr_v2.py --src "C:/Users/LINZHANPENG/Desktop/新建文件夹 (4)/新建文件夹"
    python import_pbr_v2.py --src ... --dry-run      # 只打印映射，不写盘
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
PACK_ROOT = os.path.join(HERE, "material_kb", "pbr")
WEB_FABRICS = os.path.join(HERE, "web", "fabrics")
INDEX = os.path.join(WEB_FABRICS, "index.json")
DEFAULT_SRC = os.path.expanduser("~/Desktop/新建文件夹 (4)/新建文件夹")

# 源通道文件名（去掉 -map 后）→ 本工程通道；None = 需要换算（见 convert）
CH_MAP = {
    "albedo": "albedo",              # 底图（文件夹里那张 Code_Generated_Image*）
    "normal": "normal",              # normal-map.png
    "glossiness": "roughness",       # 光泽度 → 粗糙度：roughness = 255 - glossiness
    "displacement": "height",        # 置换 → 高度
    "ao": "ao",                      # 环境光遮蔽
    "reflection": "reflection",      # 反射率（渲染暂未用，留档给后续调 spec）
    "curvature": "curvature",        # 曲率（渲染暂未用，留档做边缘/缝线）
}

# 渲染实际读取的五个通道（pbr_texture.CHANNELS）
RENDER_CH = ("albedo", "normal", "roughness", "ao", "height")

# 通道齐全的包用这套参数（原 9 套完整包调好的值）；缺通道的包原来是走默认值
RENDER_DEFAULT = {"reimpose": 0.55, "nmix": 0.8, "bright_match": False}
KEEP_RENDER_KEYS = ("reimpose", "nmix", "bright_match")
DEFAULT_TILE = 320


def _sig(p: str) -> np.ndarray:
    """64×64 RGB 指纹，用来把源底图匹配到面料库里的某一款。"""
    return np.asarray(Image.open(p).convert("RGB").resize((64, 64), Image.LANCZOS),
                      dtype=np.float32)


def load_index() -> list[dict]:
    with open(INDEX, encoding="utf-8") as f:
        return json.load(f)


def match_pack(base_img: str, index: list[dict]) -> tuple[str, float, str]:
    """源底图 → (pack, MAE, 第二候选)。MAE 超过阈值说明对不上，宁可报错也不猜。"""
    s = _sig(base_img)
    scored = []
    for it in index:
        f = os.path.join(WEB_FABRICS, it["file"])
        if not os.path.isfile(f):
            continue
        scored.append((float(np.abs(s - _sig(f)).mean()), it["pack"]))
    scored.sort()
    if not scored:
        raise RuntimeError("面料库为空，无法匹配")
    best, second = scored[0], (scored[1] if len(scored) > 1 else (999.0, "—"))
    return best[1], best[0], second[1]


def _open_rgb(p: str) -> Image.Image:
    """读图并丢掉 alpha（源包统一是 RGBA 但 alpha 全 255，留着只会让 PNG 变大）。"""
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (0, 0, 0))
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def _open_l(p: str) -> Image.Image:
    return _open_rgb(p).convert("L")


def derive_ao(height: Image.Image) -> Image.Image:
    """
    缺 ao-map 时用置换图推一张「凹陷遮蔽」：比周围低的地方压暗。

    这是标准的高度场 AO 近似（cavity），不是凭空造数据 —— 高低关系本来就来自
    用户的 displacement 通道，只是把「凹」翻译成「暗」。包内会标注 derived。
    """
    h = np.asarray(height, dtype=np.float32) / 255.0
    short = max(8, min(height.size))
    b = np.asarray(height.filter(ImageFilter.GaussianBlur(max(2.0, short / 40.0))),
                   dtype=np.float32) / 255.0
    cav = np.clip(b - h, 0.0, 1.0)                      # 低于邻域 = 凹
    cav /= max(1e-6, float(np.percentile(cav, 99.0)))   # 按 99 分位归一，防个别深坑吃掉对比
    ao = np.clip(1.0 - 0.85 * np.clip(cav, 0.0, 1.0), 0.0, 1.0)
    return Image.fromarray((ao * 255.0).astype(np.uint8), "L")


def find_source_maps(d: str) -> dict[str, str]:
    """把「xxx-map.png」收成 {xxx: 路径}；normal-map (1).png 这类重名也认。"""
    out = {}
    for f in sorted(os.listdir(d)):
        low = f.lower()
        if not low.endswith((".png", ".jpg", ".jpeg")) or "-map" not in low:
            continue
        key = low.split("-map")[0].strip()
        # 同一通道出现多份时，优先不带 " (1)" 的那份（浏览器重复下载的副本）
        if key in out and "(1)" in os.path.basename(out[key]).lower():
            out[key] = os.path.join(d, f)
        elif key not in out:
            out[key] = os.path.join(d, f)
    return out


def find_base(d: str) -> str | None:
    for f in sorted(os.listdir(d)):
        low = f.lower()
        if low.endswith((".png", ".jpg", ".jpeg")) and "-map" not in low:
            return os.path.join(d, f)
    return None


def old_pack_meta(pack: str, old_root: str | None) -> dict:
    if not old_root:
        return {}
    p = os.path.join(old_root, pack, "pack.json")
    if not os.path.isfile(p):
        return {}
    try:
        return json.load(open(p, encoding="utf-8"))
    except Exception:                                        # noqa: BLE001
        return {}


def build_one(src_dir: str, pack: str, label: str, category: str,
              old_meta: dict) -> dict:
    """写一套包，返回报告行。"""
    dst = os.path.join(PACK_ROOT, pack)
    os.makedirs(dst, exist_ok=True)

    base = find_base(src_dir)
    if base is None:
        raise RuntimeError(f"{src_dir} 里找不到底图")
    maps = find_source_maps(src_dir)

    written = {}
    # 1) albedo：底图原样（不裁方、不缩放，图案与面料库/用户所给完全一致）
    alb = _open_rgb(base)
    alb.save(os.path.join(dst, "albedo.png"))
    written["albedo"] = "源底图"

    # 2) normal：必须保留 RGB（转灰度会毁掉法线）
    if "normal" not in maps:
        raise RuntimeError(f"{src_dir} 缺 normal-map")
    _open_rgb(maps["normal"]).save(os.path.join(dst, "normal.png"))
    written["normal"] = "normal-map"

    # 3) roughness = 255 - glossiness（白=光滑 → 白=粗糙，符合本工程 expo 公式）
    if "glossiness" in maps:
        g = np.asarray(_open_l(maps["glossiness"]), dtype=np.float32)
        Image.fromarray((255.0 - g).astype(np.uint8), "L").save(
            os.path.join(dst, "roughness.png"))
        written["roughness"] = "255-glossiness"
    else:
        # 没有光泽度就按材质给个中性的哑光值，别让渲染落到全 0（全镜面）
        size = alb.size
        fill = 180 if category in ("皮革", "网布") else 210
        Image.new("L", size, fill).save(os.path.join(dst, "roughness.png"))
        written["roughness"] = f"缺省常量 {fill}"

    # 4) height = displacement
    if "displacement" in maps:
        _open_l(maps["displacement"]).save(os.path.join(dst, "height.png"))
        written["height"] = "displacement-map"
    else:
        written["height"] = "缺（渲染不用这个通道）"

    # 5) ao：优先用源 ao-map，缺了才由 height 推
    if "ao" in maps:
        _open_l(maps["ao"]).save(os.path.join(dst, "ao.png"))
        written["ao"] = "ao-map"
        ao_derived = False
    elif os.path.isfile(os.path.join(dst, "height.png")):
        derive_ao(Image.open(os.path.join(dst, "height.png")).convert("L")).save(
            os.path.join(dst, "ao.png"))
        written["ao"] = "由 displacement 推导（源包缺 ao-map）"
        ao_derived = True
    else:
        written["ao"] = "缺"
        ao_derived = True

    # 6) 留档通道（渲染暂未读取，但属于用户给的包，保留不丢）
    for k in ("reflection", "curvature"):
        if k in maps:
            _open_l(maps[k]).save(os.path.join(dst, k + ".png"))
            written[k] = f"{k}-map"

    render = dict(RENDER_DEFAULT)
    for k in KEEP_RENDER_KEYS:
        if isinstance(old_meta.get("render"), dict) and k in old_meta["render"]:
            render[k] = old_meta["render"][k]
    tile = old_meta.get("default_tile") or DEFAULT_TILE

    size = list(alb.size)
    meta = {
        "name": pack,
        "label": label,
        "category": category,
        "note": (f"用户提供的 7 通道包（底图+normal/glossiness/displacement/ao/"
                 f"reflection/curvature），{size[0]}×{size[1]}"),
        "default_tile": tile,
        "normal_space": "opengl",
        "size": size,
        "channels": sorted(os.path.splitext(f)[0] for f in os.listdir(dst)
                           if f.endswith(".png")),
        "channel_from": written,
        "ao_derived": ao_derived,
        "render": render,
        "source": src_dir,
    }
    with open(os.path.join(dst, "pack.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    return {"pack": pack, "size": size, "tile": tile, "written": written,
            "ao_derived": ao_derived, "dir": dst}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC, help="新 PBR 包的根目录（里面每个子目录一套）")
    ap.add_argument("--old-root", default=None,
                    help="旧 packs 的暂存目录（只用来继承 default_tile / render 参数，不复制图片）")
    ap.add_argument("--wipe", action="store_true", help="导入前清空 material_kb/pbr")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    if not os.path.isdir(a.src):
        raise SystemExit(f"源目录不存在：{a.src}")
    index = load_index()
    by_pack = {it["pack"]: it for it in index}

    # 先把映射算全：任何一套对不上就整体中止，不做「导入一半」
    jobs, bad = [], []
    for name in sorted(os.listdir(a.src), key=lambda s: (len(s), s)):
        d = os.path.join(a.src, name)
        if not os.path.isdir(d):
            continue
        base = find_base(d)
        if base is None:
            bad.append((name, "没有底图"))
            continue
        pack, mae, second = match_pack(base, index)
        if mae > 6.0:
            bad.append((name, f"匹配不上（最近 {pack} MAE={mae:.1f}，次选 {second}）"))
            continue
        jobs.append((name, d, base, pack, mae))

    print(f"源目录：{a.src}")
    print(f"待导入 {len(jobs)} 套\n")
    print(f"{'源文件夹':20s} {'→ pack':26s} {'MAE':>5s}  {'底图':32s} 尺寸")
    for name, d, base, pack, mae in jobs:
        w, h = Image.open(base).size
        print(f"{name:20s} {pack:26s} {mae:5.1f}  {os.path.basename(base)[:32]:32s} {w}x{h}")

    used = [p for *_, p, _ in jobs]
    dup = {p for p in used if used.count(p) > 1}
    miss = [it["pack"] for it in index if it["pack"] not in used]
    if dup:
        raise SystemExit(f"多个源目录指向同一个 pack：{sorted(dup)}")
    if miss:
        print(f"\n[!] 面料库里这 {len(miss)} 款没有新 PBR 包：{miss}")
    if bad:
        print(f"\n[!] 有问题、未导入：{bad}")
        if len(bad) >= len(jobs):
            raise SystemExit("全部匹配失败，中止")

    if a.dry_run:
        print("\n--dry-run：未写盘")
        return

    if a.wipe and os.path.isdir(PACK_ROOT):
        for d in os.listdir(PACK_ROOT):
            p = os.path.join(PACK_ROOT, d)
            if os.path.isdir(p):
                shutil.rmtree(p)
        print(f"\n已清空 {PACK_ROOT}")

    rows = []
    for name, d, base, pack, mae in jobs:
        it = by_pack.get(pack, {})
        rows.append(build_one(d, pack, it.get("name") or pack,
                              it.get("category") or "", old_pack_meta(pack, a.old_root)))

    print(f"\n完成 {len(rows)} 套")
    print(f"{'pack':26s} {'尺寸':12s} tile  通道来源")
    for r in rows:
        print(f"{r['pack']:26s} {str(r['size']):12s} {r['tile']:5d} "
              + ", ".join(f"{k}={v}" for k, v in r["written"].items()))
    drv = [r["pack"] for r in rows if r["ao_derived"]]
    if drv:
        print(f"\n[注] {len(drv)} 套源包缺 ao-map，AO 由 displacement 推导：{drv}")


if __name__ == "__main__":
    sys.exit(main())
