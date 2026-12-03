# -*- coding: utf-8 -*-
"""
面料库（web/fabrics/）的四方连续（无缝）管理 —— 保证「后加进来的图」也一样无缝。

**2026-12-01 说明：四方连续图由用户自己提供（放到 web/fabrics/_seam/），
本模块不再主动裁切/缩放去造图 —— 只在 _seam 缺图时做一次边缘窄带兜底。**

为什么单独一层：seamless.py 只负责「一张图怎么做成四方连续」，
但面料库是个**有索引的目录**，加图有三条路，任何一条漏了都会让循环模式
退回成单图硬拼（接缝肉眼可见）：

  1) python import_fabrics.py 某文件夹        → 导入时自动补（本模块负责）
  2) 直接把 jpg 拷进 web/fabrics/             → GET /fabrics/index.json 时自动收录 + 补
  3) 手工编辑 index.json 加条目               → 同上，缺 tile 就补

对外三个入口：
  ensure_fabric_index()  收录新图 + 补齐所有缺 tile 的（可给时间预算，超时的转后台）
  ensure_fabric_tiles()  只补指定文件的 tile
  pending_files()        还差哪些没做（服务端先判断，没事就不必跑）

index.json 的每条：{name, file, category, pack, tile}
  tile 是相对 web/fabrics/ 的路径，前端循环模式直接用它平铺。
"""
from __future__ import annotations

import json
import os
import threading
import time

import numpy as np
from PIL import Image

import seamless

HERE = os.path.dirname(os.path.abspath(__file__))
FAB_DIR = os.path.join(HERE, "web", "fabrics")
SEAM_DIRNAME = "_seam"
EXTS = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
# 接缝比 ≤ 这个值就认为本来无缝，原样复制、不再裁切缩放（免得把好图弄糊）
SEAM_OK = 1.30

# 同一个进程里可能被 HTTP 线程和后台线程同时调，串行化最省事
_LOCK = threading.Lock()
_BG: dict[str, threading.Thread] = {}


# ============================================================
#  index.json 读写
# ============================================================
def _index_path(fab_dir: str) -> str:
    return os.path.join(fab_dir, "index.json")


def load_index(fab_dir: str | None = None) -> list[dict]:
    p = _index_path(fab_dir or FAB_DIR)
    if not os.path.exists(p):
        return []
    try:
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
    except Exception:
        return []
    items = d if isinstance(d, list) else d.get("items", [])
    return [it for it in items if isinstance(it, dict) and it.get("file")]


def save_index(items: list[dict], fab_dir: str | None = None) -> None:
    """原子写：先写 .tmp 再 replace，避免前端正好读到半截 JSON。"""
    p = _index_path(fab_dir or FAB_DIR)
    # tmp 名带线程号：HTTP 线程和后台补图线程可能同时写，不能撞同一个临时文件
    tmp = f"{p}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    os.replace(tmp, p)


# ============================================================
#  收录未登记的图片
# ============================================================
def scan_new_fabrics(fab_dir: str | None = None) -> list[str]:
    """
    把 fab_dir 顶层「还没写进 index.json」的图片追加成条目。
    name 用文件名（去扩展名），category 留空（前端会显示成未分类角标）。
    _seam 这类子目录不扫，索引文件本身也不算。
    """
    d = fab_dir or FAB_DIR
    if not os.path.isdir(d):
        return []
    with _LOCK:                      # 读-改-写要整段锁住，否则会和补 tile 的线程互相覆盖
        items = load_index(d)
        known = {it["file"] for it in items}
        added = []
        for fn in sorted(os.listdir(d)):
            p = os.path.join(d, fn)
            if not os.path.isfile(p):
                continue
            if os.path.splitext(fn)[1].lower() not in EXTS:
                continue
            if fn in known:
                continue
            items.append({"name": os.path.splitext(fn)[0], "file": fn})
            known.add(fn)
            added.append(fn)
        if added:
            save_index(items, d)
    return added


# ============================================================
#  单张 / 批量补 tile
# ============================================================
def _tile_rel(fn: str) -> str:
    return f"{SEAM_DIRNAME}/{os.path.splitext(fn)[0]}.jpg"


def _open_rgb(p: str) -> Image.Image:
    im = Image.open(p)
    if im.mode in ("RGBA", "LA", "P"):
        # 透明底的面料图：铺白底再处理，否则 convert('RGB') 会把透明处变黑，
        # 做出来像一块脏边
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        return bg
    return im.convert("RGB")


def _already_seamless(a: np.ndarray) -> bool:
    sv, sh = seamless.seam_score(a)
    return sv <= SEAM_OK and sh <= SEAM_OK


def make_tile(fn: str, fab_dir: str | None = None, force: bool = False,
              report: bool = False) -> str | None:
    """
    给面料库里的一个文件生成 _seam 版，返回相对路径；失败返回 None。

    优先用**已有的** _seam/<name>.jpg（用户自己提供的四方连续图），
    只有缺图时才走 seamless 兜底：fabric_tile_image 只对超标接缝做边缘窄带
    过渡，中间像素原样保留（不裁切、不缩放，图案不被毁）。
    """
    d = fab_dir or FAB_DIR
    src = os.path.join(d, fn)
    if not os.path.isfile(src):
        return None
    rel = _tile_rel(fn)
    dst = os.path.join(d, rel)
    if os.path.exists(dst) and not force:
        return rel
    try:
        im = _open_rgb(src)
        a0 = np.asarray(im, dtype=np.float32)
        t0 = time.time()
        if _already_seamless(a0):
            out = im                     # 本来就是无缝的，别动它
            note = "已无缝"
        else:
            # 面料库专用：保留原图尺寸和图案，只对超标接缝做边缘窄带过渡。
            # 不能用 seamless.seamless_image —— 它的周期裁切 + 缩放会把
            # 网眼/绗缝挤压变形，看起来像重影。用户要的是「原本的面料图片
            # 不被毁」，所以中间像素必须原样保留（实测 MAE=0）。
            out = seamless.fabric_tile_image(im)
            note = ""
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        out.save(dst, quality=92)
        if report:
            a1 = np.asarray(out, np.float32)
            sv0, sh0 = seamless.seam_score(a0)
            sv1, sh1 = seamless.seam_score(a1)
            print(f"  {fn:34s} 接缝 {sv0:.1f}x/{sh0:.1f}x → {sv1:.1f}x/{sh1:.1f}x "
                  f"{note} ({time.time() - t0:.1f}s)")
        return rel
    except Exception as e:
        print(f"  [!] {fn} 无缝化失败: {type(e).__name__}: {e}")
        return None


def ensure_fabric_tiles(files: list[str] | None = None, fab_dir: str | None = None,
                        force: bool = False, report: bool = False) -> dict[str, str]:
    """
    给 files（None = index.json 里的全部）生成缺的 _seam 版，并把 tile 写回 index.json。
    返回 {file: "_seam/xxx.jpg"}。
    """
    d = fab_dir or FAB_DIR
    with _LOCK:
        items = load_index(d)
        want = None if files is None else set(files)
        out: dict[str, str] = {}
        dirty = False
        for it in items:
            fn = it["file"]
            if want is not None and fn not in want:
                continue
            rel = make_tile(fn, d, force=force, report=report)
            if not rel:
                continue
            out[fn] = rel
            if it.get("tile") != rel:
                it["tile"] = rel
                dirty = True
        if dirty:
            save_index(items, d)
        return out


# ============================================================
#  还差哪些
# ============================================================
def pending_files(fab_dir: str | None = None) -> list[str]:
    """index.json 里 tile 字段缺失、或 tile 文件不在盘上的文件。"""
    d = fab_dir or FAB_DIR
    out = []
    for it in load_index(d):
        rel = it.get("tile")
        if rel and os.path.exists(os.path.join(d, rel)):
            continue
        if not os.path.exists(os.path.join(d, it["file"])):
            continue
        out.append(it["file"])
    return out


def unindexed_files(fab_dir: str | None = None) -> list[str]:
    """目录里存在、但 index.json 还没登记的图片。"""
    d = fab_dir or FAB_DIR
    if not os.path.isdir(d):
        return []
    known = {it["file"] for it in load_index(d)}
    return [fn for fn in sorted(os.listdir(d))
            if os.path.splitext(fn)[1].lower() in EXTS
            and os.path.isfile(os.path.join(d, fn)) and fn not in known]


# ============================================================
#  总入口：收录 + 补齐（带时间预算）
# ============================================================
def _run_bg(files: list[str], fab_dir: str) -> None:
    """预算用完剩下的丢后台慢慢做，不阻塞首屏。"""
    if fab_dir in _BG and _BG[fab_dir].is_alive():
        return

    def job():
        try:
            ensure_fabric_tiles(files, fab_dir)
        finally:
            _BG.pop(fab_dir, None)

    t = threading.Thread(target=job, name="fabric-seamless-bg", daemon=True)
    _BG[fab_dir] = t
    t.start()


def ensure_fabric_index(fab_dir: str | None = None, budget: float | None = None,
                        report: bool = False) -> dict:
    """
    收录目录里未登记的图 → 补齐所有缺 tile 的。
    budget（秒）用完就把剩下的交给后台线程，函数立刻返回（返回里 pending 有值）。

    返回值：{added: [新收录], tiled: {file: tile}, pending: [还没做完的]}
    """
    d = fab_dir or FAB_DIR
    added = scan_new_fabrics(d)
    todo = pending_files(d)
    if report and (added or todo):
        print(f"[面料库] 新收录 {len(added)} 张，待补无缝 {len(todo)} 张")
    if not todo:
        return {"added": added, "tiled": {}, "pending": []}

    t0 = time.time()
    done: dict[str, str] = {}
    left: list[str] = []
    for fn in todo:
        if budget is not None and time.time() - t0 > budget:
            left.append(fn)
            continue
        rel = make_tile(fn, d, report=report)
        if rel:
            done[fn] = rel
        else:
            left.append(fn)
    if done:
        # 一次性写回，别每张都重写 index.json
        with _LOCK:
            items = load_index(d)
            for it in items:
                rel = done.get(it["file"])
                if rel and it.get("tile") != rel:
                    it["tile"] = rel
            save_index(items, d)
    if left:
        _run_bg(left, d)
    return {"added": added, "tiled": done, "pending": left}


def sync_files(files: list[str], fab_dir: str | None = None) -> dict:
    """HTTP 兜底入口：只补指定文件（前端发现某条没 tile 时调）。"""
    d = fab_dir or FAB_DIR
    known = {it["file"] for it in load_index(d)}
    files = [f for f in (files or []) if f in known]
    return ensure_fabric_tiles(files, d) if files else {}


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="面料库四方连续补齐")
    ap.add_argument("--force", action="store_true", help="已有也重算")
    ap.add_argument("--report", action="store_true", help="逐个打印接缝比")
    a = ap.parse_args()
    if a.force:
        r = ensure_fabric_tiles(None, force=True, report=True)
        print(f"重算 {len(r)} 张")
    else:
        r = ensure_fabric_index(report=a.report or True)
        print(f"新收录 {len(r['added'])}，补无缝 {len(r['tiled'])}，留后台 {len(r['pending'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
