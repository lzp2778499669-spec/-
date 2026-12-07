#!/usr/bin/env python3
"""
方案 A v2（主图反转：本地确定性预合成 + 暗槽保结构 → NARWHAL 写实融合 → Lab 色度锚定 + 轻量叠加式 PBR）验证脚本。

常用命令：
  1) 零额度离线验证后处理（直接读取已生成的 precomp.png 和 harm_raw.png，检验 f01 发灰 & f08 格纹柔化）：
     python reports/verify_harmonize_ab.py --ids f01 f03 f06 f08 --out-dir reports/harmonize_ab --post-only

  2) 零额度检查预合成图（含暗槽保结构与自动 scale）：
     python reports/verify_harmonize_ab.py --ids f01 f03 f06 f08 --dry-run

  3) 完整跑 NARWHAL 写实融合 + 后处理：
     python reports/verify_harmonize_ab.py --ids f01 f03 f06 f08 --out-dir reports/harmonize_ab_v2

  4) 测单组融合稳定性（重复 3 次）：
     python reports/verify_harmonize_ab.py --ids f06 --repeat 3 --out-dir reports/harmonize_f06_rep

依赖：仅 Python 标准库 + numpy + Pillow + 项目内现有模块。
"""

from __future__ import annotations

import argparse
import csv
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent if SCRIPT_DIR.name == "reports" else SCRIPT_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# ── Prompt（约 900 字符，零否定句，严格 < 2500 字符）──────────────────────────
HARMONIZE_PROMPT = (
    "[TASK: PHOTOREALISTIC MATERIAL HARMONIZATION — ONE PASS, IMAGE EDIT]\n"
    "Figure 1 is a shoe photograph where the target fabric has already been applied to "
    "the white area shown in Figure 3, with full coverage and exact target colour/scale.\n"
    "Figure 2 is the original studio shoe photograph showing the authentic 3D shoe geometry, "
    "camera angle, background, lighting direction, cast shadows, and stitched seam structure.\n"
    "Figure 3 is the region mask (WHITE = area to harmonize, BLACK = untouched area).\n\n"
    "[HOW TO EXECUTE]\n"
    "1. Preserve the exact fabric colour, hue, brightness level, and weave/grain scale from "
    "Figure 1 across the entire WHITE area of Figure 3, including panel piping and trim edges.\n"
    "2. Re-render realistic 3D surface shading, soft creases, micro-relief lighting, specular "
    "highlights, and natural contact shadows along panel seams inside the WHITE area so it "
    "matches the exact studio illumination and 3D curvature of Figure 2.\n"
    "3. Keep stitched thread lines, midsole mould grooves, panel fold creases, and physical "
    "edge transitions crisp and naturally integrated with neighbouring panels.\n"
    "4. Keep every pixel in the BLACK area identical to Figure 2 in geometry, colour, and background."
)


def _try_import(name: str):
    try:
        return __import__(name)
    except Exception:
        return None


gen_api = _try_import("gen_api")
render_local = _try_import("render_local")
target_preview = _try_import("target_preview")
mask_ops = _try_import("mask_ops")
quality_metrics = _try_import("quality_metrics")


# ── 标准 CIE Lab <-> sRGB（已修正暗部线性段公式，零往返误差）─────────────────
def _rgb_to_lab(rgb: np.ndarray) -> np.ndarray:
    x = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    lin = np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
    X = lin[..., 0] * 0.4124564 + lin[..., 1] * 0.3575761 + lin[..., 2] * 0.1804375
    Y = lin[..., 0] * 0.2126729 + lin[..., 1] * 0.7151522 + lin[..., 2] * 0.0721750
    Z = lin[..., 0] * 0.0193339 + lin[..., 1] * 0.1191920 + lin[..., 2] * 0.9503041
    X /= 0.95047
    Z /= 1.08883
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    f = lambda t: np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kap * t + 16.0) / 116.0)
    fx, fy, fz = f(X), f(Y), f(Z)
    L = 116.0 * fy - 16.0
    a = 500.0 * (fx - fy)
    b = 200.0 * (fy - fz)
    return np.stack([L, a, b], axis=-1).astype(np.float32)


def _lab_to_rgb(lab: np.ndarray) -> np.ndarray:
    L = lab[..., 0].astype(np.float32)
    a = lab[..., 1].astype(np.float32)
    b = lab[..., 2].astype(np.float32)
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    eps = 216.0 / 24389.0
    kap = 24389.0 / 27.0
    inv = lambda f: np.where(f ** 3 > eps, f ** 3, (116.0 * f - 16.0) / kap)
    X = inv(fx) * 0.95047
    Y = np.where(L > kap * eps, ((L + 16.0) / 116.0) ** 3, L / kap)
    Z = inv(fz) * 1.08883
    r = X * 3.2404542 + Y * -1.5371385 + Z * -0.4985314
    g = X * -0.9692660 + Y * 1.8760108 + Z * 0.0415560
    bl = X * 0.0556434 + Y * -0.2040259 + Z * 1.0572252
    lin = np.clip(np.stack([r, g, bl], axis=-1), 0.0, 1.0)
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 1e-8), 1.0 / 2.4) - 0.055)
    return np.clip(np.round(srgb * 255.0), 0.0, 255.0).astype(np.uint8)


def _blur_2d(arr: np.ndarray, radius: float) -> np.ndarray:
    """单通道 float32 图像高斯模糊（纯 Pillow，无 scipy 依赖）。"""
    lo, hi = float(arr.min()), float(arr.max())
    if hi - lo < 1e-6:
        return arr.copy()
    u8 = np.clip((arr - lo) / (hi - lo) * 255.0, 0.0, 255.0).astype(np.uint8)
    b = Image.fromarray(u8, mode="L").filter(ImageFilter.GaussianBlur(radius=float(radius)))
    return (np.asarray(b, dtype=np.float32) / 255.0) * (hi - lo) + lo


# ── 指标计算（a/b 铺料 + dE_p90 + 双尺度 + seam_lp）──────────────────────────
def _painted_fraction_ab(
    raw_img: Image.Image,
    base_img: Image.Image,
    mask_bool: np.ndarray,
    target_rgb: np.ndarray,
) -> tuple[float, float]:
    raw_lab = _rgb_to_lab(np.asarray(raw_img.convert("RGB"), dtype=np.float32))
    base_lab = _rgb_to_lab(np.asarray(base_img.convert("RGB"), dtype=np.float32))
    tgt_lab = _rgb_to_lab(target_rgb.reshape(1, 1, 3).astype(np.float32))[0, 0]

    b_ab = base_lab[mask_bool][:, 1:3]
    r_ab = raw_lab[mask_bool][:, 1:3]
    t_ab = tgt_lab[1:3]

    sep = float(np.linalg.norm(np.median(b_ab, axis=0) - t_ab))
    d_raw_tgt = np.linalg.norm(r_ab - t_ab[None, :], axis=-1)
    d_raw_base = np.linalg.norm(r_ab - b_ab, axis=-1)
    frac = float(np.mean(d_raw_tgt < d_raw_base))
    return frac, sep


def _compute_metrics(
    out_img: Image.Image,
    raw_img: Image.Image,
    base_img: Image.Image,
    mask_img: Image.Image,
    swatch_img: Image.Image,
) -> dict[str, Any]:
    mask_arr = np.asarray(mask_img.convert("L"), dtype=np.uint8)
    mask_bool = mask_arr >= 200
    if not mask_bool.any():
        mask_bool = mask_arr > 127

    sw_arr = np.asarray(swatch_img.convert("RGB"), dtype=np.float32)
    target_rgb = np.median(sw_arr.reshape(-1, 3), axis=0)

    paint_raw, sep = _painted_fraction_ab(raw_img, base_img, mask_bool, target_rgb)
    paint_final, _ = _painted_fraction_ab(out_img, base_img, mask_bool, target_rgb)

    res: dict[str, Any] = {
        "paint_raw": round(paint_raw, 4),
        "paint_final": round(paint_final, 4),
        "ab_sep": round(sep, 2),
        "dE_p90": None,
        "fine": None,
        "coarse": None,
        "seam_lp": None,
    }

    if quality_metrics is not None:
        try:
            res["dE_p90"] = round(float(quality_metrics.de_p90(out_img, mask_img, target_rgb)), 2)
        except Exception:
            pass
        try:
            if hasattr(quality_metrics, "detail_scales"):
                ds = quality_metrics.detail_scales(out_img, base_img, mask_img)
                if isinstance(ds, dict):
                    res["fine"] = round(float(ds.get("fine", 0.0)), 4)
                    res["coarse"] = round(float(ds.get("coarse", 0.0)), 4)
                elif isinstance(ds, (tuple, list)) and len(ds) >= 2:
                    res["fine"] = round(float(ds[0]), 4)
                    res["coarse"] = round(float(ds[1]), 4)
        except Exception:
            pass
        try:
            if hasattr(quality_metrics, "seam_continuity_lp"):
                res["seam_lp"] = round(float(quality_metrics.seam_continuity_lp(out_img, mask_img)), 4)
            elif hasattr(quality_metrics, "seam_continuity"):
                res["seam_lp"] = round(float(quality_metrics.seam_continuity(out_img, mask_img)), 4)
        except Exception:
            pass

    return res


# ── 样本路径解析（未显式给出的 scale/ox/oy 返回 None，交由 render_replace 自动计算）──
def _resolve_path(p: str | None, base_dir: Path) -> Path | None:
    if not p:
        return None
    cand = Path(p)
    if cand.is_file():
        return cand
    for root in (base_dir, PROJECT_ROOT, PROJECT_ROOT / "reports"):
        c2 = root / p
        if c2.is_file():
            return c2
    return None


def _find_pack_maps(pack_name: str | None, sample_dir: Path) -> dict[str, Path | None]:
    found: dict[str, Path | None] = {"swatch": None, "height": None, "ao": None}
    for k, names in {
        "swatch": ("swatch.png", "swatch.jpg", "swatch_1.png", "albedo.png"),
        "height": ("height.png", "height.jpg", "displacement.png"),
        "ao": ("ao.png", "ao.jpg", "ambient_occlusion.png"),
    }.items():
        for nm in names:
            p = sample_dir / nm
            if p.is_file():
                found[k] = p
                break

    if pack_name:
        for r in (
            PROJECT_ROOT / "material_kb" / "pbr" / pack_name,
            PROJECT_ROOT / "material_kb" / "fabrics" / pack_name,
            PROJECT_ROOT / "pbr_packs" / pack_name,
            PROJECT_ROOT / "fabrics" / pack_name,
        ):
            if not r.is_dir():
                continue
            for k, pats in {
                "swatch": ("albedo.png", "albedo.jpg", "diffuse.png", "color.png", "swatch.png"),
                "height": ("height.png", "height.jpg", "disp.png", "bump.png"),
                "ao": ("ao.png", "ao.jpg", "occlusion.png"),
            }.items():
                if found[k] is not None:
                    continue
                for nm in pats:
                    p = r / nm
                    if p.is_file():
                        found[k] = p
                        break
    return found


def _opt_float(val: Any) -> float | None:
    return None if val is None else float(val)


def load_sample_spec(sample_id: str, manifest_path: Path) -> dict[str, Any]:
    base_id = sample_id.split("-")[0]
    sample_dir = PROJECT_ROOT / "reports" / "samples" / base_id

    entry: dict[str, Any] = {}
    if manifest_path.is_file():
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        rows = data.get("samples", data) if isinstance(data, dict) else data
        for r in rows:
            sid = str(r.get("sample_id") or r.get("id") or "")
            if sid == sample_id or sid.startswith(base_id + "-") or sid == base_id:
                entry = r
                break

    meta: dict[str, Any] = {}
    meta_file = sample_dir / "meta.json"
    if meta_file.is_file():
        meta = json.loads(meta_file.read_text(encoding="utf-8"))

    base_path = (
        _resolve_path(entry.get("base"), sample_dir)
        or _resolve_path(meta.get("base"), sample_dir)
        or (sample_dir / "base.png" if (sample_dir / "base.png").is_file() else None)
    )
    if base_path is None:
        raise FileNotFoundError(f"[{sample_id}] 找不到 base.png（检查 {sample_dir}）")

    mask_path = _resolve_path(entry.get("mask"), sample_dir)
    if mask_path is None:
        for nm in ("mask_1.png", "mask.png", "mask_0.png"):
            if (sample_dir / nm).is_file():
                mask_path = sample_dir / nm
                break
    if mask_path is None:
        raise FileNotFoundError(f"[{sample_id}] 找不到 mask 文件（检查 {sample_dir}）")

    old_final_path = (
        _resolve_path(entry.get("final"), sample_dir)
        or (sample_dir / "final.png" if (sample_dir / "final.png").is_file() else None)
    )

    groups_meta = meta.get("groups") or []
    g0 = groups_meta[0] if groups_meta else {}
    pack_name = entry.get("pack") or g0.get("pack") or meta.get("pack")
    maps = _find_pack_maps(pack_name, sample_dir)
    swatch_path = (
        _resolve_path(entry.get("swatch"), sample_dir)
        or _resolve_path(g0.get("swatch"), sample_dir)
        or maps["swatch"]
    )
    if swatch_path is None:
        raise FileNotFoundError(
            f"[{sample_id}] 找不到 swatch/albedo 面料图（pack={pack_name}，检查 {sample_dir} 或 material_kb/）"
        )

    return {
        "sample_id": entry.get("sample_id") or sample_id,
        "base_id": base_id,
        "sample_dir": sample_dir,
        "base_path": base_path,
        "mask_path": mask_path,
        "old_final_path": old_final_path,
        "swatch_path": swatch_path,
        "height_path": maps["height"],
        "ao_path": maps["ao"],
        "pack": pack_name or "",
        "scale": _opt_float(g0.get("scale", entry.get("scale"))),
        "rot": _opt_float(g0.get("rot", entry.get("rot"))),
        "ox": _opt_float(g0.get("ox", entry.get("ox"))),
        "oy": _opt_float(g0.get("oy", entry.get("oy"))),
    }


# ── 阶段 1：本地确定性预合成 + 暗槽结构透传 ──────────────────────────────────
def _auto_scale_estimate(mask_arr: np.ndarray, swatch_size: tuple[int, int]) -> float:
    ys, xs = np.where(mask_arr > 127)
    if len(xs) == 0:
        return 0.5
    m_short = max(16, min(int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)))
    s_short = max(16, min(swatch_size))
    return float(np.clip(m_short * 0.45 / s_short, 0.08, 2.0))


def _tile_map_to_size(map_img: Image.Image, size: tuple[int, int], scale: float) -> np.ndarray:
    W, H = size
    g = map_img.convert("L")
    tw = max(16, int(round(g.width * max(scale, 0.05))))
    th = max(16, int(round(g.height * max(scale, 0.05))))
    g = g.resize((tw, th), Image.LANCZOS)
    arr = np.asarray(g, dtype=np.float32) / 255.0
    return np.tile(arr, ((H + th - 1) // th, (W + tw - 1) // tw))[:H, :W]


def _tile_rgb_to_size(rgb_img: Image.Image, size: tuple[int, int], scale: float) -> np.ndarray:
    W, H = size
    im = rgb_img.convert("RGB")
    tw = max(16, int(round(im.width * max(scale, 0.05))))
    th = max(16, int(round(im.height * max(scale, 0.05))))
    im = im.resize((tw, th), Image.LANCZOS)
    arr = np.asarray(im, dtype=np.float32)
    return np.tile(arr, ((H + th - 1) // th, (W + tw - 1) // tw, 1))[:H, :W]


def preserve_structural_grooves(
    precomp: Image.Image,
    base: Image.Image,
    mask_arr: np.ndarray,
    strength: float = 0.60,
    radius: float = 4.0,
    noise_floor: float = 3.0,
) -> Image.Image:
    """从原图 Lab L 提取暗槽/分模线/走线（过滤细碎噪声），叠加回 precomp 的 L 通道。"""
    if strength <= 0.0:
        return precomp
    m = mask_arr > 127
    if not m.any():
        return precomp
    base_lab = _rgb_to_lab(np.asarray(base.convert("RGB"), dtype=np.float32))
    pre_lab = _rgb_to_lab(np.asarray(precomp.convert("RGB"), dtype=np.float32))

    L_base = base_lab[..., 0]
    diff = L_base - _blur_2d(L_base, radius=radius)
    # 仅保留比周围显著偏暗的凹槽与分模线（diff < -noise_floor）
    groove = np.minimum(0.0, diff + noise_floor)
    L_new = pre_lab[..., 0].copy()
    L_new[m] = np.clip(L_new[m] + strength * groove[m], 0.0, 100.0)
    out_lab = pre_lab.copy()
    out_lab[..., 0] = L_new
    return Image.fromarray(_lab_to_rgb(out_lab))


def build_precomp(
    base: Image.Image,
    swatch: Image.Image,
    mask: Image.Image,
    scale: float | None = None,
    rot: float | None = None,
    ox: float | None = None,
    oy: float | None = None,
    height_img: Image.Image | None = None,
    ao_img: Image.Image | None = None,
    groove_strength: float = 0.60,
) -> tuple[Image.Image, float]:
    """生成 100% 铺满、自动对齐图案尺度、带暗槽结构与凹凸预烘焙的预合成鞋图。"""
    mask_l = mask.convert("L")
    mask_arr = np.asarray(mask_l, dtype=np.uint8)
    eff_scale = scale if scale is not None else _auto_scale_estimate(mask_arr, swatch.size)

    if render_local is not None and hasattr(render_local, "render_replace"):
        sig = inspect.signature(render_local.render_replace)
        kwargs: dict[str, Any] = {}
        for k, v in {
            "scale": scale,
            "rot": rot,
            "ox": ox,
            "oy": oy,
            "shade_from": base,
            "strength": 1.0,
        }.items():
            if v is not None and k in sig.parameters:
                kwargs[k] = v
        # render_replace 的第 3 个位置参数是 polygons（多边形列表），不是 mask。
        # 直接塞 PIL 图会进 _rasterize 里被当多边形遍历而抛 TypeError，
        # 所以这里显式传空 polygons + 关键字 mask。
        if "mask" in sig.parameters:
            kwargs["mask"] = mask_arr.astype(bool)
            out = render_local.render_replace(base, swatch, [], **kwargs)
        else:
            out = render_local.render_replace(base, swatch, mask_l, **kwargs)
        if isinstance(out, tuple):
            precomp = out[0]
            if len(out) > 1 and isinstance(out[1], dict) and out[1].get("scale"):
                eff_scale = float(out[1]["scale"])
        else:
            precomp = out
    else:
        tiled = _tile_rgb_to_size(swatch, base.size, eff_scale)
        b_arr = np.asarray(base.convert("RGB"), dtype=np.float32)
        b_gray = b_arr.mean(axis=-1, keepdims=True)
        b_low = np.asarray(base.convert("L").filter(ImageFilter.GaussianBlur(12)), dtype=np.float32)[..., None]
        ratio = np.clip((b_gray + 8.0) / (b_low + 8.0), 0.45, 1.55)
        lit = np.clip(tiled * ratio, 0, 255)
        precomp = Image.fromarray(np.where((mask_arr > 127)[..., None], lit, b_arr).astype(np.uint8))

    # 预烘焙 3D 法线凹凸与叠层 AO（与 render_replace 同一 eff_scale）
    if (
        (height_img is not None or ao_img is not None)
        and target_preview is not None
        and hasattr(target_preview, "bake_fabric_relief")
    ):
        h_tile = _tile_map_to_size(height_img, base.size, eff_scale) if height_img is not None else None
        ao_tile = _tile_map_to_size(ao_img, base.size, eff_scale) if ao_img is not None else None
        precomp = target_preview.bake_fabric_relief(
            precomp,
            mask_arr,
            height_map=h_tile,
            ao_map=ao_tile,
            relief_amp=14.0,
            ao_gain=0.40,
        )

    # 透传原图暗槽（中底分模线、走线凹槽）
    precomp = preserve_structural_grooves(precomp, base, mask_arr, strength=groove_strength)
    return precomp.convert("RGB"), eff_scale


# ── 阶段 2：调用现有内网 NARWHAL 端点 ────────────────────────────────────────
def _pick_aspect_ratio(size: tuple[int, int]) -> str:
    w, h = size
    r = w / max(h, 1)
    candidates = [
        ("1:1", 1.0), ("3:4", 3 / 4), ("4:3", 4 / 3),
        ("2:3", 2 / 3), ("3:2", 3 / 2), ("9:16", 9 / 16), ("16:9", 16 / 9),
    ]
    return min(candidates, key=lambda kv: abs(kv[1] - r))[0]


def call_narwhal_harmonize(
    precomp: Image.Image,
    base: Image.Image,
    mask: Image.Image,
    prompt: str = HARMONIZE_PROMPT,
) -> tuple[Image.Image, dict[str, Any]]:
    if gen_api is None or not hasattr(gen_api, "generate"):
        raise RuntimeError("未能导入 gen_api.generate，请确认在项目根目录或 reports/ 下运行。")

    images = [precomp.convert("RGB"), base.convert("RGB"), mask.convert("L").convert("RGB")]
    aspect = _pick_aspect_ratio(base.size)
    cfg = gen_api.load_config() if hasattr(gen_api, "load_config") else None

    sig = inspect.signature(gen_api.generate)
    params = sig.parameters
    kwargs: dict[str, Any] = {}
    if "prompt" in params:
        kwargs["prompt"] = prompt
    if "images" in params:
        kwargs["images"] = images
    elif "ref_images" in params:
        kwargs["ref_images"] = images
    if "aspect_ratio" in params:
        kwargs["aspect_ratio"] = aspect
    elif "aspect" in params:
        kwargs["aspect"] = aspect
    if "image_size" in params:
        kwargs["image_size"] = "2K"
    if "cfg" in params and cfg is not None:
        kwargs["cfg"] = cfg
    elif "config" in params and cfg is not None:
        kwargs["config"] = cfg

    t0 = time.time()
    out = gen_api.generate(**kwargs) if kwargs else gen_api.generate(prompt, images)
    elapsed = time.time() - t0

    meta: dict[str, Any] = {"wall_clock_s": round(elapsed, 2), "upstream_path": ""}
    if isinstance(out, tuple):
        img = out[0]
        if len(out) > 1 and isinstance(out[1], dict):
            meta.update(out[1])
    elif isinstance(out, dict):
        img = out.get("image") or out.get("img")
        meta.update({k: v for k, v in out.items() if k not in ("image", "img")})
    else:
        img = out

    if not isinstance(img, Image.Image):
        raise TypeError(f"gen_api.generate 返回了非 PIL.Image 类型: {type(img)}")
    if img.size != base.size:
        img = img.resize(base.size, Image.LANCZOS)
    return img.convert("RGB"), meta


# ── 阶段 3：融合后处理（Lab 色度锚定 + 轻量叠加式 PBR + 选区外硬冻结）──────────
def _gaussian_blur_2d(arr: np.ndarray, sigma: float) -> np.ndarray:
    """对 2D float 数组做可分离高斯模糊（edge padding）。

    不用 PIL 是因为 L 在 0–100 量级，转 uint8 会引入 ~0.4 单位的量化阶梯，
    而我们要分离的正是这个量级的高频。
    """
    if sigma <= 0.0:
        return arr.astype(np.float32, copy=False)
    r = int(max(1, round(sigma * 2.5)))
    x = np.arange(-r, r + 1, dtype=np.float32)
    kernel = np.exp(-(x * x) / (2.0 * sigma * sigma))
    kernel /= kernel.sum()

    a = arr.astype(np.float32, copy=False)
    h, w = a.shape
    ap = np.pad(a, ((0, 0), (r, r)), mode="edge")
    acc = np.zeros((h, w), dtype=np.float32)
    for i, kw in enumerate(kernel):
        acc += kw * ap[:, i:i + w]
    ap = np.pad(acc, ((r, r), (0, 0)), mode="edge")
    out = np.zeros((h, w), dtype=np.float32)
    for i, kw in enumerate(kernel):
        out += kw * ap[i:i + h, :]
    return out


def apply_l_deviation_cap(
    L_h: np.ndarray,
    L_p: np.ndarray,
    cap: float,
    mode: str = "soft",
    dead: float | None = None,
    k: float = 6.0,
    sigma: float = 3.0,
) -> np.ndarray:
    """按「相对 precomp 的亮度偏差」加权压缩 AI 提亮量，替代硬 min。

    hard  min(L_h, L_p+cap)：在 L_p+cap 处一刀切。
    soft  逐像素软饱和：设 x = 提亮量 − cap，
          trim = x − k·(1 − e^(−x/k))，剩余超出 = k·(1 − e^(−x/k)) ∈ [0, k)。
          偏差小时几乎不压（x=0 处导数为 0，平滑进入），偏差大时趋近完全压到 cap，
          残留最多 k 个 L 单位。形状连续可导，不会在阈值处产生硬边/色阶断层。

    sigma > 0 时改为「只压低频、保高频」（默认 0 关闭）。
    **实测该模式有害，别开**：AI 提亮的过曝斑块与要保留的材质细节是同批像素的同一维
    量（L），不存在可分离的尺度带。只压低频等于只压亮斑的底座，峰值仍是亮的：
    f01 粉化 2.0%→50.1%、f08 37.0%→66.7%，且 sigma 越大越差（6/10/16 → 59%/65%/75%）。

    dead：在 cap 之上再放宽的死区（默认 0，即严格按 cap）。
    k：软饱和尺度（L 单位），越小越接近 hard，越大越宽松。
    """
    if cap <= 0.0:
        return L_h
    if mode == "hard":
        return np.minimum(L_h, L_p + cap)
    cap_eff = cap + (dead or 0.0)

    if sigma > 0.0:
        L_ref = _gaussian_blur_2d(L_h, sigma)
        P_ref = _gaussian_blur_2d(L_p, sigma)
    else:
        L_ref, P_ref = L_h, L_p
    excess = np.maximum(0.0, (L_ref - P_ref) - cap_eff)
    kk = max(k, 1e-3)
    trim = excess - kk * (1.0 - np.exp(-excess / kk))
    return L_h - trim


def apply_chroma_lock(
    harm_raw: Image.Image,
    precomp: Image.Image,
    mask_arr: np.ndarray,
    strength: float = 0.70,
    spec_l_start: float = 70.0,
    spec_l_end: float = 88.0,
    l_cap: float = 0.0,
    l_cap_mode: str = "soft",
    l_cap_dead: float | None = None,
    l_cap_k: float = 1.0,
    l_cap_sigma: float = 0.0,
) -> Image.Image:
    """
    保留 NARWHAL 融合输出的 3D 明暗与高光 L，用 precomp 锚定被拉灰的色度 a/b。
    高光区（L > spec_l_start）平滑衰减锚定权重，保留近白色真实镜面高光。

    l_cap > 0 时额外限制 L 相对 precomp 的提亮量（见 apply_l_deviation_cap）。
    为什么需要它：底图该区域本来就是亮的（f01 选区 L 中位 53.3、39.7% 的像素 L>60），
    AI 会把这份亮度结构当材质保留下来，只锚 a/b 会把亮区推成粉橘色
    （实测粉化像素 87.4%、dE_p90 26.57）；加上限后粉化降到 1.0%、dE 降到 19.04。

    顺序说明：先压 L，再用压缩后的 L 算高光淡出权重。
    否则被压暗的亮块仍按“原 L 很高”被衰减锚定，色度补不到位、继续发灰。
    """
    if strength <= 0.0 and l_cap <= 0.0:
        return harm_raw
    m = mask_arr > 127
    if not m.any():
        return harm_raw

    h_lab = _rgb_to_lab(np.asarray(harm_raw.convert("RGB"), dtype=np.float32))
    p_lab = _rgb_to_lab(np.asarray(precomp.convert("RGB"), dtype=np.float32))

    L_h = h_lab[..., 0]
    L_use = L_h
    if l_cap > 0.0:
        L_use = np.where(
            m,
            apply_l_deviation_cap(
                L_h, p_lab[..., 0], l_cap,
                mode=l_cap_mode, dead=l_cap_dead, k=l_cap_k, sigma=l_cap_sigma,
            ),
            L_h,
        )

    span = max(spec_l_end - spec_l_start, 1e-3)
    spec_fade = np.clip((spec_l_end - L_use) / span, 0.0, 1.0)
    w = (strength * spec_fade)[..., None]

    out_lab = h_lab.copy()
    ab_mix = w * p_lab[..., 1:3] + (1.0 - w) * h_lab[..., 1:3]
    out_lab[..., 1:3] = np.where(m[..., None], ab_mix, h_lab[..., 1:3])
    if l_cap > 0.0:
        out_lab[..., 0] = L_use
    return Image.fromarray(_lab_to_rgb(out_lab))


def apply_additive_pbr_relief(
    img: Image.Image,
    mask_arr: np.ndarray,
    swatch: Image.Image,
    scale: float,
    height_img: Image.Image | None = None,
    w_hf: float = 0.50,
    sig: float = 6.0,
    height_amp: float = 10.0,
) -> Image.Image:
    """
    叠加式 PBR 微纹理回注（不替换原图高频，保住 AI 生成的 3D 缝线与折皱）：
      new = img + (albedo - blur(albedo, sig)) * w_hf + height_normal_shading
    """
    if w_hf <= 0.0 and height_img is None:
        return img
    m = mask_arr > 127
    if not m.any():
        return img

    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    delta = np.zeros_like(arr, dtype=np.float32)

    if w_hf > 0.0:
        alb = _tile_rgb_to_size(swatch, img.size, scale)
        alb_blur = np.asarray(
            Image.fromarray(np.clip(alb, 0, 255).astype(np.uint8)).filter(
                ImageFilter.GaussianBlur(radius=float(sig))
            ),
            dtype=np.float32,
        )
        delta += (alb - alb_blur) * float(w_hf)

    if height_img is not None and height_amp > 0.0:
        h = _tile_map_to_size(height_img, img.size, scale)
        h_fine = h - _blur_2d(h, radius=4.0)
        gy, gx = np.gradient(h_fine)
        nx, ny, nz = -gx * 2.5, -gy * 2.5, np.ones_like(h_fine)
        norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
        nx, ny, nz = nx / norm, ny / norm, nz / norm
        lx, ly, lz = -0.42, -0.55, 0.72
        lnorm = (lx * lx + ly * ly + lz * lz) ** 0.5
        dot = nx * (lx / lnorm) + ny * (ly / lnorm) + nz * (lz / lnorm)
        shade = (dot - (lz / lnorm)) * float(height_amp)
        delta += shade[..., None]

    # 选区边缘 2px 轻羽化避免硬接缝
    m_f = np.asarray(
        Image.fromarray((m.astype(np.uint8) * 255), mode="L").filter(ImageFilter.GaussianBlur(1.5)),
        dtype=np.float32,
    )[..., None] / 255.0
    out = np.clip(arr + delta * m_f, 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(out)


def freeze_outside(img: Image.Image, base: Image.Image, mask: Image.Image) -> Image.Image:
    if mask_ops is not None and hasattr(mask_ops, "merge_hard"):
        return mask_ops.merge_hard(img, base, mask, feather=3, base_edge_guide=True)
    m_blur = mask.convert("L").filter(ImageFilter.GaussianBlur(1.5))
    alpha = (np.asarray(m_blur, dtype=np.float32) / 255.0)[..., None]
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    b = np.asarray(base.convert("RGB"), dtype=np.float32)
    return Image.fromarray(np.clip(a * alpha + b * (1.0 - alpha), 0, 255).astype(np.uint8))


def postprocess_harmonized(
    harm_raw: Image.Image,
    precomp: Image.Image,
    base: Image.Image,
    mask: Image.Image,
    swatch: Image.Image,
    eff_scale: float,
    height_img: Image.Image | None,
    chroma_lock: float,
    post_relief: float,
    l_cap: float = 0.0,
    l_cap_mode: str = "soft",
    l_cap_dead: float | None = None,
    l_cap_k: float = 1.0,
) -> Image.Image:
    mask_arr = np.asarray(mask.convert("L"), dtype=np.uint8)
    out = apply_chroma_lock(
        harm_raw, precomp, mask_arr, strength=chroma_lock, l_cap=l_cap,
        l_cap_mode=l_cap_mode, l_cap_dead=l_cap_dead, l_cap_k=l_cap_k,
    )
    if post_relief > 0.0:
        out = apply_additive_pbr_relief(
            out, mask_arr, swatch, scale=eff_scale,
            height_img=height_img, w_hf=post_relief, height_amp=10.0 * post_relief / 0.5,
        )
    return freeze_outside(out, base, mask)


# ── 阶段 4：四联目检图（整鞋 + 局部高倍放大）──────────────────────────────────
def make_review_sheet(
    panels: list[tuple[str, Image.Image]],
    mask: Image.Image,
    out_path: Path,
    title: str,
) -> None:
    m_arr = np.asarray(mask.convert("L"), dtype=np.uint8) > 127
    ys, xs = np.where(m_arr)
    W, H = panels[0][1].size
    if len(xs) > 0:
        pad = 40
        x0, y0 = max(0, int(xs.min()) - pad), max(0, int(ys.min()) - pad)
        x1, y1 = min(W, int(xs.max()) + pad), min(H, int(ys.max()) + pad)
    else:
        x0, y0, x1, y1 = 0, 0, W, H

    cell_w, cell_h, hdr_h = 480, 480, 34
    n = len(panels)
    canvas = Image.new("RGB", (cell_w * n, (cell_h + hdr_h) * 2), (24, 24, 24))
    draw = ImageDraw.Draw(canvas)

    def _fit(im: Image.Image, tw: int, th: int) -> Image.Image:
        im = im.copy()
        im.thumbnail((tw, th), Image.LANCZOS)
        bg = Image.new("RGB", (tw, th), (16, 16, 16))
        bg.paste(im, ((tw - im.width) // 2, (th - im.height) // 2))
        return bg

    for idx, (lbl, im) in enumerate(panels):
        im_rgb = im.convert("RGB")
        x = idx * cell_w
        draw.text((x + 10, 8), f"{title} | {lbl}", fill=(240, 240, 240))
        canvas.paste(_fit(im_rgb, cell_w, cell_h), (x, hdr_h))
        y2 = cell_h + hdr_h
        draw.text((x + 10, y2 + 8), f"ZOOM: {lbl}", fill=(180, 230, 180))
        canvas.paste(_fit(im_rgb.crop((x0, y0, x1, y1)), cell_w, cell_h), (x, y2 + hdr_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


# ── 主流程 ────────────────────────────────────────────────────────────────────
def main() -> int:
    parser = argparse.ArgumentParser(description="方案 A v2：预合成 + 暗槽 → NARWHAL 写实融合 → 色度锚定 + 叠加式 PBR")
    parser.add_argument("--ids", nargs="+", default=["f01", "f03", "f06", "f08"], help="待测样本 ID")
    parser.add_argument("--repeat", type=int, default=1, help="每个样本重复次数")
    parser.add_argument("--manifest", default=str(PROJECT_ROOT / "reports" / "samples.json"))
    parser.add_argument("--out-dir", default=str(PROJECT_ROOT / "reports" / "harmonize_ab"))
    parser.add_argument("--dry-run", action="store_true", help="只跑本地预合成，不调 NARWHAL")
    parser.add_argument("--post-only", action="store_true", help="零额度离线模式：直接读已有 precomp + harm_raw 跑后处理对比")
    parser.add_argument("--groove-strength", type=float, default=0.60, help="预合成暗槽结构透传强度（0 关闭）")
    parser.add_argument("--chroma-lock", type=float, default=0.70, help="融合后 Lab 色度锚定强度（0 关闭）")
    parser.add_argument("--post-relief", type=float, default=0.50, help="融合后叠加式 PBR 纹理回注强度（0 关闭）")
    parser.add_argument("--l-cap", type=float, default=0.0, help="限制融合后相对 precomp 的提亮量上限（0 关闭，只在选区内的亮区生效）")
    parser.add_argument("--l-cap-mode", choices=["soft", "hard"], default="soft", help="soft=按偏差加权软饱和（默认）；hard=逐像素硬 min（旧行为，可回溯）")
    parser.add_argument("--l-cap-dead", type=float, default=None, help="soft 模式死区：cap 之上再放宽的容差（默认 0，严格按 cap）")
    parser.add_argument("--l-cap-k", type=float, default=1.0, help="soft 模式软饱和尺度（L 单位）：1.0≈平滑版 hard（默认）；越大残留越多、粉化越重")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = Path(args.manifest)

    print(
        f"[INFO] mode={'post-only' if args.post_only else ('dry-run' if args.dry_run else 'full')} | "
        f"groove={args.groove_strength} chroma_lock={args.chroma_lock} post_relief={args.post_relief} l_cap={args.l_cap}({args.l_cap_mode})"
    )

    rows: list[dict[str, Any]] = []

    for sid in args.ids:
        spec = load_sample_spec(sid, manifest_path)
        base = Image.open(spec["base_path"]).convert("RGB")
        mask = Image.open(spec["mask_path"]).convert("L")
        swatch = Image.open(spec["swatch_path"]).convert("RGB")
        old_final = Image.open(spec["old_final_path"]).convert("RGB") if spec["old_final_path"] else None
        h_img = Image.open(spec["height_path"]) if spec["height_path"] else None
        ao_img = Image.open(spec["ao_path"]) if spec["ao_path"] else None
        mask_arr = np.asarray(mask, dtype=np.uint8)

        if args.post_only:
            precomp_path = out_dir / f"{sid}_precomp.png"
            harm_raw_path = out_dir / f"{sid}_harm_raw.png"
            if not precomp_path.is_file() or not harm_raw_path.is_file():
                raise FileNotFoundError(
                    f"[{sid}] --post-only 需要已存在的 {precomp_path.name} 与 {harm_raw_path.name}（位于 {out_dir}）"
                )
            precomp = Image.open(precomp_path).convert("RGB")
            harm_raw = Image.open(harm_raw_path).convert("RGB")
            if harm_raw.size != base.size:
                harm_raw = harm_raw.resize(base.size, Image.LANCZOS)
            eff_scale = spec["scale"] if spec["scale"] is not None else _auto_scale_estimate(mask_arr, swatch.size)

            harm_before = freeze_outside(harm_raw, base, mask)
            harm_v2 = postprocess_harmonized(
                harm_raw, precomp, base, mask, swatch, eff_scale, h_img,
                chroma_lock=args.chroma_lock, post_relief=args.post_relief, l_cap=args.l_cap,
                l_cap_mode=args.l_cap_mode, l_cap_dead=args.l_cap_dead, l_cap_k=args.l_cap_k,
            )
            harm_v2.save(out_dir / f"{sid}_harm_v2.png")

            m_before = _compute_metrics(harm_before, harm_raw, base, mask, swatch)
            m_after = _compute_metrics(harm_v2, harm_v2, base, mask, swatch)
            row = {
                "tag": sid,
                "pack": spec["pack"],
                "paint_before": m_before["paint_final"],
                "paint_v2": m_after["paint_final"],
                "dE_p90_before": m_before["dE_p90"],
                "dE_p90_v2": m_after["dE_p90"],
                "fine_before": m_before["fine"],
                "fine_v2": m_after["fine"],
                "coarse_before": m_before["coarse"],
                "coarse_v2": m_after["coarse"],
                "seam_lp_before": m_before["seam_lp"],
                "seam_lp_v2": m_after["seam_lp"],
            }
            rows.append(row)
            print(
                f"  [{sid}] POST-ONLY | paint: {row['paint_before']:.1%} → {row['paint_v2']:.1%} | "
                f"dE_p90: {row['dE_p90_before']} → {row['dE_p90_v2']} | "
                f"fine/coarse: {row['fine_before']}/{row['coarse_before']} → {row['fine_v2']}/{row['coarse_v2']} | "
                f"seam_lp: {row['seam_lp_before']} → {row['seam_lp_v2']}"
            )
            make_review_sheet(
                [
                    ("Precomp", precomp),
                    ("Harm Before", harm_before),
                    ("Harm V2 (Lock+PBR)", harm_v2),
                    ("Old Final", old_final or base),
                ],
                mask,
                out_dir / f"review_{sid}_post.png",
                title=f"{sid} POST",
            )
            continue

        # 完整/dry-run 路径：构建含暗槽保结构的 precomp
        precomp, eff_scale = build_precomp(
            base, swatch, mask,
            scale=spec["scale"], rot=spec["rot"], ox=spec["ox"], oy=spec["oy"],
            height_img=h_img, ao_img=ao_img,
            groove_strength=args.groove_strength,
        )
        precomp.save(out_dir / f"{sid}_precomp.png")
        print(f"[{sid}] precomp 已保存 (pack={spec['pack']}, eff_scale={eff_scale:.3f})")

        if args.dry_run:
            m_pre = _compute_metrics(precomp, precomp, base, mask, swatch)
            print(f"  [DRY-RUN] precomp 指标: {m_pre}")
            continue

        for r_idx in range(1, args.repeat + 1):
            tag = f"{sid}_r{r_idx}" if args.repeat > 1 else sid
            print(f"[{tag}] 调用 NARWHAL 写实融合...")
            harm_raw, meta = call_narwhal_harmonize(precomp, base, mask, HARMONIZE_PROMPT)
            harm_v2 = postprocess_harmonized(
                harm_raw, precomp, base, mask, swatch, eff_scale, h_img,
                chroma_lock=args.chroma_lock, post_relief=args.post_relief, l_cap=args.l_cap,
                l_cap_mode=args.l_cap_mode, l_cap_dead=args.l_cap_dead, l_cap_k=args.l_cap_k,
            )
            harm_raw.save(out_dir / f"{tag}_harm_raw.png")
            harm_v2.save(out_dir / f"{tag}_harm_v2.png")

            m_new = _compute_metrics(harm_v2, harm_raw, base, mask, swatch)
            m_old = _compute_metrics(old_final, old_final, base, mask, swatch) if old_final else {}
            row = {
                "tag": tag,
                "pack": spec["pack"],
                "paint_raw": m_new["paint_raw"],
                "paint_v2": m_new["paint_final"],
                "paint_old": m_old.get("paint_final"),
                "dE_p90_v2": m_new["dE_p90"],
                "dE_p90_old": m_old.get("dE_p90"),
                "fine_v2": m_new["fine"],
                "coarse_v2": m_new["coarse"],
                "seam_lp_v2": m_new["seam_lp"],
                "wall_clock_s": meta.get("wall_clock_s"),
                "upstream_path": meta.get("upstream_path", ""),
                "prompt_chars": len(HARMONIZE_PROMPT),
                "n_images": 3,
            }
            rows.append(row)
            print(
                f"  [{tag}] {row['wall_clock_s']}s | paint raw→v2={row['paint_raw']:.1%}→{row['paint_v2']:.1%} "
                f"(old={row['paint_old']}) | dE_p90={row['dE_p90_v2']} | "
                f"fine/coarse={row['fine_v2']}/{row['coarse_v2']}"
            )
            make_review_sheet(
                [
                    ("Base", base),
                    ("Precomp (Groove)", precomp),
                    ("Old Final", old_final or base),
                    ("Harm V2", harm_v2),
                ],
                mask,
                out_dir / f"review_{tag}.png",
                title=tag,
            )

    if rows:
        stem = "summary_post" if args.post_only else "summary"
        csv_path = out_dir / f"{stem}.csv"
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

        md_path = out_dir / f"{stem}.md"
        if args.post_only:
            lines = [
                "# 方案 A 离线后处理对比（Lab 色度锚定 + 轻量叠加式 PBR）\n",
                "| 样本 | 面料 | 铺料 Before → V2 | dE_p90 Before → V2 | fine Before → V2 | coarse Before → V2 | seam_lp Before → V2 |",
                "|---|---|---|---:|---:|---:|---:|",
            ]
            for r in rows:
                lines.append(
                    f"| {r['tag']} | {r['pack']} | {r['paint_before']:.1%} → {r['paint_v2']:.1%} | "
                    f"{r['dE_p90_before']} → {r['dE_p90_v2']} | {r['fine_before']} → {r['fine_v2']} | "
                    f"{r['coarse_before']} → {r['coarse_v2']} | {r['seam_lp_before']} → {r['seam_lp_v2']} |"
                )
        else:
            lines = [
                "# 方案 A v2（预合成 + 暗槽 → 融合 → 色度锚定 + 叠加式 PBR）验证结果\n",
                "| 样本 | 面料 | 铺料(raw→v2) | 旧铺料 | dE_p90(v2/旧) | fine / coarse | seam_lp | 耗时(s) |",
                "|---|---|---|---:|---|---:|---:|---:|",
            ]
            for r in rows:
                lines.append(
                    f"| {r['tag']} | {r['pack']} | {r['paint_raw']:.1%}→{r['paint_v2']:.1%} | {r['paint_old']} | "
                    f"{r['dE_p90_v2']} / {r['dE_p90_old']} | {r['fine_v2']} / {r['coarse_v2']} | "
                    f"{r['seam_lp_v2']} | {r['wall_clock_s']} |"
                )
        md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"\n[DONE] 汇总已写入: {csv_path} 与 {md_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())