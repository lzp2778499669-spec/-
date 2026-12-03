# -*- coding: utf-8 -*-
"""
四方连续（无缝循环）处理。

循环模式出图的贴图必须是「四方连续」的：右边缘接左边缘、下边缘接上边缘都不能断。
现成的面料照片 / 材质贴图大多不是这样 —— 直接 np.tile 就是一张张单图硬拼，
接缝处能看到明显的错位线和重复边界。

两条路，按贴图有没有明显周期自动选：

1) 有周期（网格、网眼孔阵、绗缝方块、横条毛、鳄纹格）：
   自相关估出 X / Y 方向的基本周期 → 裁到整数个周期 → 缩放回原尺寸。
   图案格子线在接缝处自然接上，没有重影，是最干净的做法。

2) 没周期（素面麂皮、杂乱短毛、以及周期估得不准的）：
   沿该轴把图偏移半幅后交叉淡化（"偏移半格"法）——
   原本的接缝被搬到画面中间，再用羽化掩膜糊掉，边界上不留硬线。
   代价是过渡带会略微柔一点，但绝不会出现断线。

多通道材质包必须用**同一套裁切与缩放**，否则法线/粗糙度会和 albedo 错位。

命令行：
  python seamless.py --report                 # 只体检，不写文件
  python seamless.py --all                    # 给所有材质包生成 _seamless/
  python seamless.py --pack mesh_black --force
  python seamless.py --fabrics                # 给面料库缩略图生成 web/fabrics/_seam/
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image

CHANNELS = ("albedo", "normal", "roughness", "ao", "height", "alpha")
SEAM_SUBDIR = "_seamless"
# 接缝比（跨边界差 / 内部相邻差）超过它，就认为这条边是断的
SEAM_BAD = 2.0


# ============================================================
#  体检
# ============================================================
def _gray(a: np.ndarray) -> np.ndarray:
    return a.mean(axis=2) if a.ndim == 3 else a


def _v_seam(a: np.ndarray) -> float:
    """左右接缝比：右边缘接左边缘的跳变 / 内部相邻列的平均差。≈1 就是无缝。"""
    a = a.astype(np.float32)
    return (float(np.abs(a[:, 0] - a[:, -1]).mean())
            / max(float(np.abs(np.diff(a, axis=1)).mean()), 1e-6))


def _h_seam(a: np.ndarray) -> float:
    """上下接缝比：下边缘接上边缘的跳变 / 内部相邻行的平均差。"""
    a = a.astype(np.float32)
    return (float(np.abs(a[0, :] - a[-1, :]).mean())
            / max(float(np.abs(np.diff(a, axis=0)).mean()), 1e-6))


def seam_score(a: np.ndarray) -> tuple[float, float]:
    """(左右接缝比, 上下接缝比)。≈1 无缝；>2 基本是硬断。"""
    return _v_seam(a), _h_seam(a)


# ============================================================
#  周期估计
# ============================================================
def _profile(a: np.ndarray, axis: int) -> np.ndarray:
    """沿某一轴的灰度投影：axis=0 得每列均值（找 X 周期），axis=1 得每行均值（找 Y 周期）。"""
    return _gray(a.astype(np.float32)).mean(axis=axis)


def estimate_period(prof: np.ndarray, min_corr: float = 0.62) -> tuple[int | None, float]:
    """自相关找基本周期。返回 (周期px, 相关系数)；找不到返回 (None, 最高相关)。"""
    n = int(len(prof))
    if n < 16:
        return None, 0.0
    q = prof.astype(np.float64)
    q = q - q.mean()
    if q.std() < 1e-6:
        return None, 0.0
    lo = max(6, int(round(n * 0.02)))
    hi = max(lo + 4, n // 2)
    corr: dict[int, float] = {}
    best = 0.0
    for s in range(lo, hi):
        a, b = q[:-s], q[s:]
        d = float(np.linalg.norm(a) * np.linalg.norm(b))
        if d < 1e-9:
            continue
        c = float(a @ b) / d
        corr[s] = c
        if c > best:
            best = c
    if not corr or best < min_corr:
        return None, best
    # 取"显著峰"里最小的那个 —— 否则容易把 2 倍周期当成基频，裁出来还是断
    peaks = [s for s in corr
             if corr[s] >= 0.86 * best
             and corr[s] >= corr.get(s - 1, -1.0)
             and corr[s] >= corr.get(s + 1, -1.0)]
    px = min(peaks) if peaks else max(corr, key=corr.get)
    return int(px), best


# ============================================================
#  处理
# ============================================================
def _best_trim(a: np.ndarray, axis: int, period: int | None, lo_frac: float = 0.55) -> int:
    """
    在「最多削掉约一个周期」的范围内，找让接缝跳变最小的新尺寸。

    为什么不直接裁到整数个周期：自相关估出的周期有 ±1px 误差，裁 k 个周期后
    相位差 0.1 周期就足够看出接缝。这里改为直接把「首列 vs 候选末列」的差
    向量化算出来，取最小的那个 —— 不依赖周期估得准不准。
    """
    n = int(a.shape[axis])
    if n < 48 or not period:
        return n
    lo = max(int(n * lo_frac), n - int(round(period * 2.2)), 24)
    if lo >= n - 8:
        return n
    v = a[..., None].astype(np.float32) if a.ndim == 2 else a.astype(np.float32)
    if axis == 1:      # 横向：新图第一列 vs 候选末列
        d_val = np.abs(v[:, 0:1, :] - v).mean(axis=(0, 2))
        d_slp = np.abs(v[:, 1:2, :] - v).mean(axis=(0, 2))
    else:              # 纵向：新图第一行 vs 候选末行
        d_val = np.abs(v[0:1, :, :] - v).mean(axis=(1, 2))
        d_slp = np.abs(v[1:2, :, :] - v).mean(axis=(1, 2))
    score = d_val + 0.5 * d_slp                                 # 值连续 + 斜率连续
    idx = np.arange(n)
    band = (idx >= lo) & (idx <= n - 2)                          # 末列/末行取 idx，故到 n-2
    if not band.any():
        return n
    k = int(np.argmin(np.where(band, score, np.inf)))
    return k + 1                                                # 新尺寸 = 末索引 + 1


def plan(a: np.ndarray, min_corr: float = 0.70) -> dict:
    """按 albedo 定一套裁切方案（所有通道共用）。"""
    h, w = a.shape[:2]
    px, cx = estimate_period(_profile(a, 0))
    py, cy = estimate_period(_profile(a, 1))
    w2 = _best_trim(a, 1, px if (px and cx >= min_corr) else None)
    h2 = _best_trim(a, 0, py if (py and cy >= min_corr) else None)
    return {"px": px, "py": py, "cx": round(cx, 3), "cy": round(cy, 3),
            "w": w, "h": h, "w2": w2, "h2": h2}


def _blend_axis(a: np.ndarray, axis: int, band: float = 0.08) -> np.ndarray:
    """
    只在接缝两侧窄带内用「偏移半幅版」过渡，带外（图中间约 84%）保持原图不动。

    历史坑：旧版 band=0.55 且权重是 0.5+0.5cos，等于整幅图和偏移半幅版
    50/50 叠加 —— 网眼/绗缝/编织这类周期图案会直接重影（一个孔变俩），
    面料看着像被毁了。接缝修好了但纹理没了，不可接受。

    现在：权重只在距边缘 band 比例内从 1 平滑降到 0，过渡区宽度按像素算
    约 band*n/2；中段严格用原图，纹理一个像素都不改。
    """
    n = int(a.shape[axis])
    if n < 8:
        return a
    b = np.roll(a, n // 2, axis=axis)
    t = np.arange(n, dtype=np.float32)
    d = np.minimum(t, n - 1 - t) / (n / 2.0)          # 0 = 边缘, 1 = 中心
    wgt = 0.5 + 0.5 * np.cos(np.pi * np.clip(d / band, 0.0, 1.0))
    shape = [1] * a.ndim
    shape[axis] = n
    wgt = wgt.reshape(shape)
    return a * (1.0 - wgt) + b * wgt


def _resize(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = a.shape[1], a.shape[0]
    if (w, h) == tuple(size):
        return a
    if a.ndim == 3:
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "RGB")
    else:
        im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), "L")
    im = im.resize((int(size[0]), int(size[1])), Image.LANCZOS)
    return np.asarray(im, dtype=np.float32)


def apply_plan(a: np.ndarray, pl: dict, min_corr: float = 0.70) -> np.ndarray:
    """按方案裁到接缝最不明显 → 缩放回原尺寸 → 仍然断的轴再做偏移淡化。"""
    h, w = a.shape[:2]
    # 两个轴**各自**判断要不要削：只削真的变好了的那个方向。
    # 合成一个总分不行 —— 实测会出现「左右好了、上下更差」却被接受。
    w2, h2 = w, h
    cand_w = min(pl["w2"], w)
    if cand_w < w and _v_seam(a[:, :cand_w]) < _v_seam(a) * 0.85:
        w2 = cand_w
    cand_h = min(pl["h2"], h)
    if cand_h < h and _h_seam(a[:cand_h, :]) < _h_seam(a) * 0.85:
        h2 = cand_h
    out = a
    if (w2, h2) != (w, h):
        out = _resize(a[:h2, :w2], (w, h))     # 缩放不改连续性，接缝照样接得上
    # 削完还断的轴，用「偏移半幅 + 羽化」兜底（素面/杂乱纹理走这条）
    if _v_seam(out) > SEAM_BAD:
        out = _blend_axis(out, 1)
    if _h_seam(out) > SEAM_BAD:
        out = _blend_axis(out, 0)
    return np.clip(out, 0, 255)


def make_seamless(a: np.ndarray) -> np.ndarray:
    return apply_plan(a, plan(a))


def seamless_image(im: Image.Image) -> Image.Image:
    """给单张面料图（缩略图/用户拖进来的图）做四方连续，尺寸不变。"""
    rgb = im.convert("RGB")
    a = np.asarray(rgb, dtype=np.float32)
    out = make_seamless(a)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


def fabric_tile_image(im: Image.Image, seam_bad: float | None = None) -> Image.Image:
    """
    面料库缩略图专用：保留整幅原图，只把超标接缝的边缘窄带做过渡。

    为什么不用 seamless_image（周期裁切 + 缩放）：_best_trim 会把图裁掉
    一截再拉回原尺寸，网眼/绗缝/编织被挤压变形，看上去就是「面料被毁了、
    图案重影」。对面料图而言，图案完整性优先于把接缝数字做到完美 ——
    原尺寸不动、只修边缘约 4% 的窄带，中间像素 MAE = 0，纹理完全保留。
    """
    bad = SEAM_BAD if seam_bad is None else seam_bad
    a = np.asarray(im.convert("RGB"), dtype=np.float32)
    v, h = seam_score(a)
    out = a.copy()
    if v > bad:
        out = _blend_axis(out, 1)
    if h > bad:
        out = _blend_axis(out, 0)
    return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8), "RGB")


# ============================================================
#  材质包：整套通道共用一套裁切
# ============================================================
def _read_ch(path: str, ch: str) -> np.ndarray:
    im = Image.open(path)
    return np.asarray(im.convert("RGB" if ch in ("albedo", "normal") else "L"),
                      dtype=np.float32)


def _save_ch(a: np.ndarray, path: str, ch: str, soft: float = 0.0) -> None:
    if ch == "alpha" and soft <= 0.001:
        a = np.where(a >= 128, 255.0, 0.0)     # 孔洞是硬边，别糊出半透明灰边
    # soft>0：面料包显式要求软孔边（针织/华夫格的孔是纱线绕出来的），保留灰度
    mode = "RGB" if a.ndim == 3 else "L"
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), mode).save(path)


def ensure_pack(pack: str | None = None, pack_dir: str | None = None,
                force: bool = False, report: bool = False) -> dict:
    """
    给一个材质包生成 _seamless/<通道>.png 并返回 {通道: 路径}。
    albedo 定方案，其余通道照同一套裁切/缩放，保证像素对齐。
    """
    d = pack_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                 "material_kb", "pbr", pack or "")
    if not os.path.isdir(d):
        raise FileNotFoundError(d)
    outp = os.path.join(d, SEAM_SUBDIR)
    chans = {c: os.path.join(d, c + ".png") for c in CHANNELS}
    chans = {c: p for c, p in chans.items() if os.path.exists(p)}
    if "albedo" not in chans:
        # 不完整的素材包（比如只剩 normal/ao 的中间产物）直接跳过，别让批量任务中断
        if report:
            print(f"  {os.path.basename(d):16s} 跳过（缺 albedo.png）")
        return {}
    has = all(os.path.exists(os.path.join(outp, c + ".png")) for c in chans)
    if has and not force and not report:
        return {c: os.path.join(outp, c + ".png") for c in chans}

    ref = _read_ch(chans["albedo"], "albedo")
    pl = plan(ref)
    _soft = 0.0
    try:
        _meta = json.load(open(os.path.join(d, "pack.json"), encoding="utf-8"))
        _soft = float((_meta.get("render") or {}).get("alpha_soft", 0.0) or 0.0)
    except Exception:                                    # noqa: BLE001
        _soft = 0.0
    if report:
        print(f"  {os.path.basename(d):16s} {pl['w']}x{pl['h']} "
              f"X周期={pl['px']}(corr{pl['cx']}) Y周期={pl['py']}(corr{pl['cy']}) "
              f"→ 裁 {pl['w2']}x{pl['h2']}")
    os.makedirs(outp, exist_ok=True)
    out = {}
    for c, p in chans.items():
        a = _read_ch(p, c)
        if a.shape[:2] != ref.shape[:2]:        # 尺寸不一致就别硬套方案
            b = make_seamless(a)
        else:
            b = apply_plan(a, pl)
        if report:
            sv0, sh0 = seam_score(a)
            sv1, sh1 = seam_score(b)
            print(f"    {c:10s} 接缝 {sv0:.1f}x/{sh0:.1f}x → {sv1:.1f}x/{sh1:.1f}x")
        q = os.path.join(outp, c + ".png")
        _save_ch(b, q, c, soft=_soft)
        out[c] = q
    return out


def list_packs() -> list[str]:
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "material_kb", "pbr")
    if not os.path.isdir(root):
        return []
    return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))


# ============================================================
#  面料库缩略图：循环模式预览要用的无缝版本
# ============================================================
def make_fabric_tiles(force: bool = False, report: bool = True) -> list[str]:
    """兼容旧入口：转给 fabric_seamless 统一处理（新收录 + 补缺 tile 一起做）。"""
    try:
        import fabric_seamless as fs
    except Exception as e:                                   # noqa: BLE001
        print(f"[!] fabric_seamless 不可用: {e}")
        return []
    if force:
        fs.ensure_fabric_tiles(None, force=True, report=report)
    r = fs.ensure_fabric_index(report=report)
    if r["pending"]:
        fs.ensure_fabric_tiles(r["pending"], report=report)   # 命令行下不做后台，直接做完
    out = []
    for it in fs.load_index():
        if it.get("tile"):
            out.append(os.path.join(fs.FAB_DIR, it["tile"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="四方连续（无缝平铺）处理")
    ap.add_argument("--pack", help="只处理一个材质包")
    ap.add_argument("--all", action="store_true", help="处理 material_kb/pbr 下全部素材包")
    ap.add_argument("--fabrics", action="store_true", help="生成面料库的无缝预览图")
    ap.add_argument("--report", action="store_true", help="只体检，不写文件")
    ap.add_argument("--force", action="store_true", help="已有也重算")
    a = ap.parse_args()

    if a.fabrics:
        made = make_fabric_tiles(force=a.force, report=True)
        print(f"面料预览无缝图：{len(made)} 张")
        return 0
    packs = [a.pack] if a.pack else (list_packs() if a.all else [])
    if not packs:
        ap.print_help()
        return 1
    for p in packs:
        print(f"[{p}]")
        ensure_pack(p, force=a.force, report=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
