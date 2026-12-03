# -*- coding: utf-8 -*-
"""部件模型：同一块面料贴到鞋面不同结构件上，贴合方式必须不同。

用户原话：「同一块网面，在鞋面和鞋头的平铺位置、空洞、3d 效果都是不一样的，不是平铺」。

差别不是"给平面加阴影"，而是三件事各自不同：

  1. 曲率方向 —— 鞋头是被包成球的（前后左右都弯），鞋侧大片是柱面
     （沿鞋长几乎不弯，只有上下弯），下沿条是单轴长条。这决定法线朝向、
     明暗分布，以及**图案/孔洞往哪个方向被压密**。
  2. 边缘关系 —— 鞋头外沿被包边压住（暗沟 + 外侧亮线），侧片是拼缝
     （窄沟），鞋舌是自由边（软塌收进去），中底是硬边（压死、不翘）。
  3. 单元的形变 —— 网眼孔在球面上是四向压缩、在柱面上只单向压扁，
     孔距也只在弯曲方向变密。孔洞跟着曲率走，才不像"等距正圆贴纸"。

本模块只做结构件判定与参数表（孔径/角度按部件走）；形体引擎已下线，
不再做曲面高度场形变。
"""
from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# 部件参数表
# ---------------------------------------------------------------------------
# curv_u 沿部件主轴（长方向）、curv_v 垂直主轴。
#   1.0 = 该方向正常弯曲；<1 = 该方向更平（柱面）；>1 = 该方向弯得更狠。
# edge 边缘关系：bind 被包边压住 / seam 拼缝 / free 自由边 / hard 硬边压死
# hole 孔洞形变强度：球面上四向都压（1.0），柱面上只有单向（0.6）
# tile 孔径/密度倍数（参考图的关键）：同一根纱的针织鞋面，鞋头孔小而密、
#      侧身孔大而开、后跟几乎实心 —— 织密是**按结构分区**变的。
#      只对带孔洞的材质包生效（有 alpha 的网布/针织/皮草），印花面料不缩放。
PARTS = {
    # 鞋头：球形包裹，外沿有包边（toe cap 压着下面的网布）
    "toe":        dict(curv_u=0.95, curv_v=1.05, edge="bind", hole=1.00, wrap=1.65,
                       tile=0.68, open=0.90),
    # 鞋侧大片网布：柱面，沿鞋长方向几乎不弯；织密最开（参考图里侧身大孔）
    "quarter":    dict(curv_u=0.28, curv_v=1.00, edge="seam", hole=0.70, wrap=0.38,
                       tile=1.34, open=1.18),
    # 后跟围条：竖向包一圈，水平方向弯得厉害；后跟通常织得最密
    "heel":       dict(curv_u=1.05, curv_v=0.55, edge="bind", hole=0.85, wrap=1.45,
                       tile=0.62, open=0.82),
    # 下沿条 / 装饰条：细长、硬、单轴
    "strip":      dict(curv_u=0.12, curv_v=0.55, edge="seam", hole=0.45, wrap=0.40,
                       tile=0.85, open=0.95),
    # 鞋舌：软塌、被鞋带压住、堆皱
    "tongue":     dict(curv_u=0.35, curv_v=0.45, edge="free", hole=0.55, wrap=0.50,
                       tile=0.92, open=1.00),
    # 鞋口 / 领口：环形软包，罗纹密织
    "collar":     dict(curv_u=0.85, curv_v=0.60, edge="free", hole=0.60, wrap=0.80,
                       tile=0.70, open=0.88),
    # 中底/外底：硬材，几乎不变形，也不该被面料覆盖（兜底时才用）
    "sole":       dict(curv_u=0.05, curv_v=0.20, edge="hard", hole=0.30, wrap=0.20,
                       tile=1.00, open=1.00),
    # 内衬
    "lining":     dict(curv_u=0.55, curv_v=0.75, edge="free", hole=0.75, wrap=0.70,
                       tile=0.80, open=0.92),
    # 认不出来：中性，别自作聪明
    "panel":      dict(curv_u=0.70, curv_v=0.90, edge="seam", hole=0.80, wrap=0.70,
                       tile=1.00, open=1.00),
}

# 结构分割类别 → 基础部件（还需按位置细分鞋头/后跟）
_KIND_BASE = {
    "trim": "strip", "lace": "strip",
    "lining": "lining", "midsole": "sole", "outsole": "sole",
    "mesh": "quarter", "leather": "quarter", "upperalt": "quarter",
}

_LABEL = {
    "toe": "鞋头", "quarter": "鞋侧", "heel": "后跟", "strip": "条带",
    "tongue": "鞋舌", "collar": "鞋口", "sole": "鞋底", "lining": "内衬",
    "panel": "通用",
}


def _pca_axis(m: np.ndarray) -> tuple:
    """选区主轴：返回 (角度弧度, 长轴半径, 短轴半径)。角度按图像坐标 (x 右, y 下)。"""
    ys, xs = np.where(m)
    if xs.size < 8:
        return 0.0, 1.0, 1.0
    x = xs.astype(np.float64) - xs.mean()
    y = ys.astype(np.float64) - ys.mean()
    cxx, cyy, cxy = (x * x).mean(), (y * y).mean(), (x * y).mean()
    # 2x2 协方差闭式解
    tr, det = cxx + cyy, cxx * cyy - cxy * cxy
    tmp = np.sqrt(max(0.0, tr * tr / 4.0 - det))
    l1, l2 = tr / 2.0 + tmp, max(1e-6, tr / 2.0 - tmp)
    ang = 0.5 * np.arctan2(2.0 * cxy, cxx - cyy)
    # 特征值对应方向：l1 的方向与 (cxy, l1-cxx) 同向
    vx, vy = cxy, l1 - cxx
    if abs(vx) + abs(vy) < 1e-9:
        vx, vy = 1.0, 0.0
    ang = float(np.arctan2(vy, vx))
    # 长宽比用特征值开方（≈ 2σ 半径）
    a, b = float(np.sqrt(l1)) * 2.0, float(np.sqrt(l2)) * 2.0
    return ang, max(a, b), max(1e-6, min(a, b))


def classify(mask: np.ndarray, shoe: np.ndarray | None, kind: str = "") -> dict:
    """
    按「结构类别 + 选区在整鞋上的位置与形状」判定部件。

    mask 选区（原图尺寸 bool）；shoe 整只鞋的 mask（各类别并集，可为 None）；
    kind 结构分割给出的类别（mesh / leather / trim / lace / lining / midsole…）。

    位置用整鞋 bbox 归一化：cx<0.32 = 鞋头、cx>0.76 = 后跟。没有整鞋 mask 时
    退化为只看形状（细长 → 条带），绝不硬猜鞋头 —— 猜错会让整个贴合方向反掉。
    """
    if mask is None or not mask.any():
        return dict(part="panel", label=_LABEL["panel"], axis=0.0,
                    ratio=1.0, cx=0.5, **PARTS["panel"])

    ang, a, b = _pca_axis(mask)
    ratio = float(a / max(1e-6, b))

    cx, cy_top = 0.5, 0.5
    if shoe is not None and shoe.any():
        ys, xs = np.where(shoe)
        x0, x1 = float(xs.min()), float(xs.max())
        y0, y1 = float(ys.min()), float(ys.max())
        ys2, xs2 = np.where(mask)
        cx = float((xs2.mean() - x0) / max(1.0, x1 - x0))
        cy_top = float((ys2.mean() - y0) / max(1.0, y1 - y0))

    k = (kind or "").lower()
    if k in ("midsole", "outsole"):
        part = "sole"
    elif k in ("lace",):
        part = "strip"
    elif k == "trim":
        part = "strip"
    elif k == "lining":
        part = "lining"
    elif k == "mesh":
        part = "toe" if cx < 0.32 else ("heel" if cx > 0.76 else "quarter")
    elif k in ("leather", "upperalt"):
        # 上半部靠前的窄片多半是鞋舌/鞋带片，其余按前后分
        if 0.34 < cx < 0.68 and cy_top < 0.34 and ratio < 2.4:
            part = "tongue"
        elif cx < 0.32:
            part = "toe"
        elif cx > 0.76:
            part = "heel"
        else:
            part = "quarter"
    else:
        # 没有结构类别时只看形状：细长条 > 大面积 > 中性
        part = "strip" if ratio > 2.8 else "panel"

    p = dict(PARTS[part])
    p.update(part=part, label=_LABEL[part], axis=ang, ratio=ratio,
             cx=round(cx, 3), span=max(a, b), width=min(a, b))
    return p


def from_group(g, mask: np.ndarray | None, shoe: np.ndarray | None) -> dict:
    """给渲染器用：组的 kind（结构分割写回的）+ 选区几何 → 部件参数。"""
    kind = ""
    if isinstance(g, dict):
        kind = g.get("kind") or g.get("part") or ""
    if kind in PARTS:                       # 已经是部件名（前端 / 测试直接指定）
        p = dict(PARTS[kind])
        ang, a, b = _pca_axis(mask) if mask is not None and mask.any() else (0.0, 1.0, 1.0)
        p.update(part=kind, label=_LABEL[kind], axis=ang, ratio=a / max(1e-6, b),
                 span=a, width=b)
        return p
    return classify(mask, shoe, kind)

def split_panels(mask: np.ndarray, mats: dict | None, *,
                 min_ratio: float = 0.10, min_px: int = 1200,
                 max_panels: int = 3) -> list:
    """
    把一个选区按鞋子**原本的结构**切成几块，每块独立贴合。

    用户原话：「我的选区选中了网面和鞋头，那么替换的面料要根据鞋子原本的款式
    结构更改不同的角度和 3d 效果」——所以不能整片一起算。

    做法：选区 ∩ 各结构类别（mesh / leather / trim / lining …），交集够大的
    才算一块；每块再按连通分量拆（两只鞋、被遮挡结构切断的小块）。
    返回 [(sub_mask, part_dict), ...]，part 里带 axis / curv_u / curv_v / edge，
    渲染器据此各自算角度与 3D。

    mats 为空时退化为整片一块（只按形状+位置判部件），不会乱切。
    """
    if mask is None or not mask.any():
        return []
    total = int(mask.sum())
    shoe = None
    if mats:
        shoe = np.zeros(mask.shape, bool)
        for m in mats.values():
            shoe |= m

    pieces = []
    if mats:
        rest = mask.copy()
        order = sorted(mats.items(), key=lambda kv: -int((mask & kv[1]).sum()))
        for k, m in order:
            inter = mask & m & rest
            if int(inter.sum()) < max(min_px, int(total * min_ratio)):
                continue
            pieces.append((k, inter))
            rest &= ~m
        # 结构没覆盖到的零碎（拼缝处 1~2px 缝）归到最近的主块，避免漏白边
        if rest.any():
            if int(rest.sum()) >= min_px // 4 and pieces:
                k0, m0 = max(pieces, key=lambda kv: int(kv[1].sum()))
                pieces = [(k, (m | rest) if k == k0 else m) for k, m in pieces]
    if not pieces:
        pieces = [("", mask)]

    out = []
    for kind, pm in pieces:
        comps = _components(pm, min_px)
        for c in comps:
            out.append([c, classify(c, shoe, kind), kind])

    # 碎块并进最大的那块：按材质切会切出鞋带孔周边、拼缝边这类小碎片，
    # 每片都独立转角度就会变成"打补丁"（实测 6 块、角度 -40° 全是噪声）。
    if out:
        out.sort(key=lambda t: -int(t[0].sum()))
        keep = out[:max_panels]
        big = keep[0]
        merged = big[0].copy()
        rest = []
        for e in out[max_panels:]:
            merged |= e[0]
        # 面积不到 12% 的碎块并回主块 —— 每片独立转角度会变成"打补丁"
        for e in keep[1:]:
            if int(e[0].sum()) < total * 0.12:
                merged |= e[0]
            else:
                rest.append(e)
        big[0] = merged
        out = [big] + rest
        out[0][1] = classify(out[0][0], shoe, out[0][2])
    return [(c, part) for c, part, _ in out]


def _components(m: np.ndarray, min_px: int) -> list:
    """4 连通分量（纯 numpy 洪水填充，避免依赖 scipy）。"""
    h, w = m.shape
    lab = np.zeros((h, w), np.int32)
    ys, xs = np.where(m)
    cur = 0
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0] or not m[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        lab[y0, x0] = cur
        while stack:
            y, x = stack.pop()
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                ny, nx = y + dy, x + dx
                if 0 <= ny < h and 0 <= nx < w and m[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = cur
                    stack.append((ny, nx))
    out = []
    for k in range(1, cur + 1):
        cm = lab == k
        if int(cm.sum()) >= min_px:
            out.append(cm)
    if not out and cur:
        out = [m]
    return out

# ---------------------------------------------------------------------------
# 位置场：同一块面料贴在一整片鞋面上时，参数沿位置**连续变化**
# ---------------------------------------------------------------------------
def _smooth(t: np.ndarray) -> np.ndarray:
    """0..1 平滑阶跃（0 端导数也为 0，避免出现一条硬分界的"色带"）。"""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def field(mask: np.ndarray, shoe: np.ndarray | None,
          toe_end: float = 0.30, heel_start: float = 0.72) -> dict:
    """
    按像素算「这块布此刻贴在鞋的哪个部位」，输出参数图。

    为什么要连续场而不是把选区切成几块再拼：
        一块皮革从鞋头一直铺到鞋侧是**同一片料**，硬切会在中间留下一道
        布纹/明暗的断线（实测很像打补丁）。真实鞋子上是渐变：越靠近鞋头
        包得越紧、显色越深，到鞋腰就摊平了。所以这里用连续场。

    返回 dict（每项都是 HxW float32）：
        wrap  凸起倍数（鞋头/后跟 1.1、鞋腰 0.5）
        cu,cv 曲率各向异性（鞋头 0.95/1.05 球面、鞋腰 0.28/1.0 柱面）
        tile  孔径/密度倍数（鞋头 0.72 细密、鞋腰 1.30 开孔大）
        toe   鞋头权重（0..1），给外部调试用
    """
    h, w = mask.shape
    ys, xs = np.where(mask) if mask.any() else (np.array([0]), np.array([0]))
    if shoe is not None and shoe.any():
        sy, sx = np.where(shoe)
        x0, x1 = float(sx.min()), float(sx.max())
    else:
        x0, x1 = float(xs.min()), float(xs.max())
    span = max(1.0, x1 - x0)

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = np.clip((xx - x0) / span, 0.0, 1.0)

    wt = _smooth(1.0 - cx / max(1e-3, toe_end))            # 鞋头权重
    wh = _smooth((cx - heel_start) / max(1e-3, 1.0 - heel_start))
    wq = np.clip(1.0 - wt - wh, 0.0, 1.0)                  # 鞋腰/鞋身

    def _mix(key):
        t, q, hh = PARTS["toe"][key], PARTS["quarter"][key], PARTS["heel"][key]
        return (wt * t + wq * q + wh * hh).astype(np.float32)

    return {"wrap": _mix("wrap"), "cu": _mix("curv_u"), "cv": _mix("curv_v"),
            "tile": _mix("tile"), "toe": wt.astype(np.float32),
            "heel": wh.astype(np.float32), "cx": cx.astype(np.float32)}
