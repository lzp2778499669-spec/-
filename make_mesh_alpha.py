# -*- coding: utf-8 -*-
"""
给材质包生成 alpha 透空通道（把「实心针织」变成真网眼）。

为什么单独写生成器而不是手画一张：
    · alpha 必须和 normal / height 的谷底对齐，孔才像"织出来的"而不是"贴了个网格"
    · 必须是可无缝平铺的（贴图按 tile 周期重复），孔位要落在整数格上
    · 孔径 / 孔距 / 错位方式要能按面料调（细网眼 vs 大网眼）

做法：
    1. 在 height 图上按整数格取每格的最暗点（±snap×pitch 内微调）→ 孔心落在纱线间隙
    2. 按错位方格（相邻行错半格）画圆角方孔，孔径 = hole×pitch
    3. 超级采样之外再做 1px 抗锯齿；越界孔洞按平铺环绕自动补齐（保证无缝）
    4. 只写 alpha.png + pack.json（inherit 指向底包），不复制 5 通道

用法：
    python make_mesh_alpha.py --base textile_knit_cream --name mesh_alpha --cells 32
    python make_mesh_alpha.py --base textile_knit_cream --name mesh_fine --cells 40 --hole 0.23

    注：2026-12-01 起材质库换成用户自出新图，旧的 knit_gray_2k / mesh_gray_2k
    已删除，--base 默认值随之改成 textile_knit_cream（底包必须真实存在，
    否则读 height 时会 FileNotFoundError）。
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
PACK_ROOT = os.path.join(HERE, "material_kb", "pbr")


def _hash01(i: int, j: int, salt: int = 0) -> float:
    """确定性伪随机（不用 random，保证同参数每次生成的图完全一致）。"""
    x = (i * 73856093) ^ (j * 19349663) ^ (salt * 83492791)
    x = (x ^ (x >> 13)) * 1274126177 & 0xFFFFFFFF
    return ((x ^ (x >> 16)) & 0xFFFFFF) / float(0xFFFFFF)


def _sdf_rbox(px: np.ndarray, py: np.ndarray, half: float, rad: float) -> np.ndarray:
    """圆角方孔的 signed distance（<0 在孔内）。"""
    qx = np.abs(px) - (half - rad)
    qy = np.abs(py) - (half - rad)
    outside = np.hypot(np.maximum(qx, 0.0), np.maximum(qy, 0.0))
    inside = np.minimum(np.maximum(qx, qy), 0.0)
    return outside + inside - rad


def build_alpha(base_dir: str, cells: int = 32, hole: float = 0.23,
                stagger: bool = True, snap: float = 0.08,
                vary: float = 0.06, corner: float = 0.34,
                aa: float = 1.0) -> np.ndarray:
    """
    返回 S×S float32 的 alpha（0..255，255=纱线，0=孔）。

    cells   一条边上的格子数（2048/cells = 孔距 px）
    hole    孔径 / 孔距（0.23 ≈ 孔面积占 21%，对齐原图网眼）
    snap    孔心向 height 谷底微调的最大幅度（×孔距），0 = 正对格心
    vary    孔径逐孔随机浮动（±比例），0 = 完全一致
    """
    S = 2048
    hgt_p = os.path.join(base_dir, "height.png")
    if os.path.exists(hgt_p):
        hgt = np.asarray(Image.open(hgt_p).convert("L").resize((S, S), Image.LANCZOS),
                         dtype=np.float32)
        # 只保留宏观起伏（去掉纱线级噪点），谷底才代表真正的"孔位"
        hgt = np.asarray(Image.fromarray(hgt.astype(np.uint8))
                         .filter(ImageFilter.GaussianBlur(max(1.0, S / cells / 8))),
                         dtype=np.float32)
    else:
        hgt = np.zeros((S, S), np.float32)

    pitch = S / float(cells)
    alpha = np.ones((S, S), np.float32) * 255.0
    win = max(1, int(round(pitch * snap)))
    ext = int(round(pitch * (hole + vary) * 0.75)) + 4

    for j in range(cells):
        cy0 = (j + 0.5) * pitch
        for i in range(cells):
            cx0 = (i + 0.5) * pitch + (pitch * 0.5 if (stagger and j % 2) else 0.0)

            # 孔心吸附到本格 height 的谷底
            dx = dy = 0.0
            if win > 0:
                y0 = int(round(cy0)) - win
                x0 = int(round(cx0)) - win
                ys = np.arange(y0, y0 + 2 * win + 1) % S
                xs = np.arange(x0, x0 + 2 * win + 1) % S
                patch = hgt[np.ix_(ys, xs)]
                k = int(np.argmin(patch))
                dy = (k // patch.shape[1]) - win
                dx = (k % patch.shape[1]) - win
            cy, cx = cy0 + dy, cx0 + dx

            half = pitch * hole * (1.0 + vary * (2 * _hash01(i, j, 1) - 1.0))
            rad = half * corner          # 圆角半径：0.25 ≈ 方孔带软角，1.0 ≈ 圆孔

            ys = np.arange(int(cy - ext), int(cy + ext) + 1)
            xs = np.arange(int(cx - ext), int(cx + ext) + 1)
            iy, ix = ys % S, xs % S
            Y, X = np.meshgrid(ys.astype(np.float32), xs.astype(np.float32), indexing="ij")
            d = _sdf_rbox(X - cx, Y - cy, half, min(rad, half * 0.9))
            # d<0 孔内 → alpha 0；1px 过渡做抗锯齿
            a_new = np.clip(d / max(1e-3, aa) + 0.5, 0.0, 1.0) * 255.0
            idx = np.ix_(iy, ix)
            alpha[idx] = np.minimum(alpha[idx], a_new)

    return alpha


def derive_normal_ao(alpha: np.ndarray, yarn_blur: float = 6.0,
                     strength: float = 2.2, ao_k: float = 0.42):
    """
    由 alpha 反推纱线的法线与 AO。

    为什么不用底包的 normal：底包是密针织，织纹周期（~64px@2048）和网眼孔距
    （~85px）几乎同尺度，两张高频图叠在一起会互相干涉，成品看起来"发毛"。
    这里直接按孔的几何造纱线断面（孔边隆起、孔心塌陷），法线只围孔走，干净。

    OpenGL 约定（Y 朝上），与本工程 pbr_render 的 _curve_normal 一致：
        nx = -dh/dx, ny = -dh/dy, nz = 1
    """
    a = np.clip(alpha / 255.0, 0.0, 1.0)
    # 纱线断面：孔外是高的，孔内塌下去；blur 让断面变成圆弧而不是刀切边
    h = np.asarray(Image.fromarray((a * 255).astype(np.uint8), "L")
                   .filter(ImageFilter.GaussianBlur(yarn_blur)), dtype=np.float32) / 255.0
    h = np.power(np.clip(h, 0, 1), 0.65)          # 压平纱线顶面，凸起只留在孔口
    h = h / max(1e-6, float(h.max()))

    gy, gx = np.gradient(h)
    n = np.stack([-gx * strength, -gy * strength, np.ones_like(h)], -1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True) + 1e-6
    nrm = ((n * 0.5 + 0.5) * 255.0).clip(0, 255).astype(np.uint8)

    # AO：孔口一圈最暗（纱线断面挡光），纱线顶面不压
    ao = np.clip(0.45 + 0.55 * h, 0, 1)
    ao = 1.0 - ao_k * (1.0 - ao)
    return nrm, (ao * 255.0).clip(0, 255).astype(np.uint8)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="textile_knit_cream", help="底包（提供 albedo/height 等）")
    ap.add_argument("--name", default="mesh_alpha", help="新包名（只含 alpha + pack.json）")
    ap.add_argument("--cells", type=int, default=32, help="一条边格子数，2048/cells=孔距")
    ap.add_argument("--hole", type=float, default=0.16, help="孔半宽/孔距（0.16≈孔占孔距32%）")
    ap.add_argument("--snap", type=float, default=0.08, help="孔心吸附谷底的幅度")
    ap.add_argument("--vary", type=float, default=0.06, help="孔径随机浮动")
    ap.add_argument("--corner", type=float, default=0.25, help="圆角/半宽（0.25≈方孔，1≈圆孔）")
    ap.add_argument("--no-stagger", action="store_true", help="不要错位（正方格）")
    ap.add_argument("--label", default="", help="展示名")
    ap.add_argument("--tile", type=int, default=0, help="默认平铺周期，0=沿用底包")
    # 开了孔之后，原图的高频细节恰好是"旧孔点阵"，reimpose 压太高会和新孔打架（发毛）
    ap.add_argument("--reimpose", type=float, default=0.35, help="原图强边缘回压强度")
    ap.add_argument("--nmix", type=float, default=1.0, help="微观法线强度")
    ap.add_argument("--hole-gain", type=float, default=1.0, help="孔内亮度系数")
    ap.add_argument("--no-derive-normal", action="store_true",
                    help="不按 alpha 生成法线/AO，沿用底包的（会和孔距干涉，一般不要）")
    ap.add_argument("--yarn-blur", type=float, default=6.0, help="纱线断面圆弧半径(px@2048)")
    ap.add_argument("--normal-strength", type=float, default=2.2, help="孔口起伏强度")
    ap.add_argument("--ao-k", type=float, default=0.42, help="孔口 AO 强度")
    a = ap.parse_args(argv)

    base_dir = os.path.join(PACK_ROOT, a.base)
    if not os.path.isdir(base_dir):
        raise SystemExit(f"底包不存在：{base_dir}")
    bmeta = {}
    bp = os.path.join(base_dir, "pack.json")
    if os.path.exists(bp):
        bmeta = json.load(open(bp, encoding="utf-8"))

    alpha = build_alpha(base_dir, cells=a.cells, hole=a.hole, stagger=not a.no_stagger,
                        snap=a.snap, vary=a.vary, corner=a.corner)

    out_dir = os.path.join(PACK_ROOT, a.name)
    os.makedirs(out_dir, exist_ok=True)
    Image.fromarray(alpha.astype(np.uint8), "L").save(os.path.join(out_dir, "alpha.png"),
                                                      optimize=True)
    derived = []
    if not a.no_derive_normal:
        nrm, ao = derive_normal_ao(alpha, yarn_blur=a.yarn_blur,
                                   strength=a.normal_strength, ao_k=a.ao_k)
        Image.fromarray(nrm, "RGB").save(os.path.join(out_dir, "normal.png"), optimize=True)
        Image.fromarray(ao, "L").save(os.path.join(out_dir, "ao.png"), optimize=True)
        derived = ["normal", "ao"]

    pitch = 2048.0 / a.cells
    holes = float((alpha < 128).mean())
    meta = {
        "name": a.name,
        "label": a.label or f"{bmeta.get('label', a.base)} · 网眼",
        "note": (f"由 {a.base} 派生：错位方格开孔，孔距 {pitch:.0f}px@{2048}、"
                 f"孔宽 {a.hole * 2:.2f}×孔距，孔面积 {holes * 100:.0f}%"),
        "inherit": a.base,
        "default_tile": a.tile or bmeta.get("default_tile") or 320,
        "normal_space": bmeta.get("normal_space", "opengl"),
        "has_alpha": True,
        "derived": derived,
        "render": {"reimpose": a.reimpose, "nmix": a.nmix, "hole_gain": a.hole_gain},
        "alpha": {"cells": a.cells, "hole": a.hole, "stagger": not a.no_stagger,
                  "snap": a.snap, "vary": a.vary, "pitch_px": round(pitch, 1),
                  "hole_ratio": round(holes, 4)},
    }
    json.dump(meta, open(os.path.join(out_dir, "pack.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)

    print(f"pack={a.name} <- {a.base}")
    print(f"  孔距 {pitch:.0f}px / 孔径 {a.hole * pitch * 2:.0f}px / 孔面积 {holes * 100:.1f}%")
    print(f"  覆盖通道：alpha{('、' + '、'.join(derived)) if derived else ''}（其余继承 {a.base}）")
    for f in ["alpha.png"] + [f"{c}.png" for c in derived]:
        print(f"  {f:12s} {os.path.getsize(os.path.join(out_dir, f)) // 1024} KB")


if __name__ == "__main__":
    main()
