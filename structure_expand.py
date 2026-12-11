#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
结构补全（贴边小补）—— 解决分割接口欠分割导致的「选区漏选斜面小块」问题。

思路（用户 2026-11-23 确认的策略）：
  1. 只补「与现有选区直接相连」的小块 —— 斜面那种贴着主选区、但分割没抓到的漏选区。
  2. 补全严格限制在「同结构的完整 mask」内 —— 鞋面漏选块绝不跨到中底/鞋底。
  3. 禁区只有背景/阴影 —— 结构 mask 天然把背景排除，所以不会补到背景。
  4. 补全的是「零散小块」，不做整结构全覆盖。

上游结构 mask：192.168.2.21:18087 的 /api/shoes_upper_mask（整鞋面）、
/api/shoes_outsole_mask（整外底），返回像素级 maskCoords，格式与普通分割一致。

只依赖 numpy + PIL（本机没装 scipy/cv2/skimage），连通域用纯 numpy BFS + 下采样加速。
"""
import base64
import hashlib
import io
import json
import os
import sys
import time
import urllib.request

import numpy as np
from PIL import Image

try:
    import render_local
except Exception:
    render_local = None

# 上游地址：与 server.py 的 UPSTREAM 同源（18087），可被环境变量覆盖
_SEG_BASE = os.environ.get("SEG_BASE") or "http://192.168.2.21:18087"
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# 同进程内缓存：同一张图的结构 mask 只请求一次（key = 图 SHA1 + 结构名）
_MASK_CACHE = {}
_MASK_CACHE_MAX = 12

# ---- 贴边小补参数（可用环境变量微调）----
GAP_MAX_RATIO = float(os.environ.get("SE_GAP_MAX_RATIO", "0.35"))  # 单个补块 ≤ 选区面积的 35%
GAP_MIN_PX = int(os.environ.get("SE_GAP_MIN_PX", "40"))            # 小于此面积的补块忽略（去噪）
GAP_TOTAL_RATIO = float(os.environ.get("SE_GAP_TOTAL_RATIO", "0.60"))  # 所有补块合计 ≤ 选区 60%
GAP_DILATE_PX = int(os.environ.get("SE_GAP_DILATE_PX", "3"))      # 「贴边」判定：几像素内算相连
DOWNSAMPLE = 2  # 连通域分析在 1/2 分辨率上做，1024→512，足够精确且快 4 倍


def log(msg: str):
    sys.stderr.write(f"  [结构精炼] {msg}\n")


def _key_of(data: bytes, kind: str) -> str:
    return hashlib.sha1(data).hexdigest()[:16] + "|" + kind


def fetch_structure_masks(image_bytes: bytes, size_wh: tuple):
    """
    调上游拿 {upper: mask, outsole: mask}（bool 数组，尺寸 = size_wh）。
    任一接口失败返回空 mask（降级：不做补全，不影响原流程）。
    """
    W, H = size_wh
    empty = np.zeros((H, W), dtype=bool)
    out = {"upper": empty.copy(), "outsole": empty.copy()}
    b64 = base64.b64encode(image_bytes).decode()
    for kind, ep in (("upper", "shoes_upper_mask"), ("outsole", "shoes_outsole_mask")):
        k = _key_of(image_bytes, kind)
        if k in _MASK_CACHE:
            out[kind] = _MASK_CACHE[k]
            continue
        try:
            req = urllib.request.Request(
                f"{_SEG_BASE}/api/{ep}",
                data=json.dumps({"base64_string": b64}).encode(),
                headers={"Content-Type": "application/json"}, method="POST",
            )
            with _OPENER.open(req, timeout=90) as r:
                j = json.loads(r.read())
            masks = j.get("masks") or []
            if j.get("code") != 0 or not masks:
                log(f"{kind} 接口无结果（code={j.get('code')}）")
                continue
            polys = [m["maskCoords"] for m in masks if len(m.get("maskCoords") or []) >= 3]
            if render_local is None or not polys:
                continue
            mask = render_local._rasterize(polys, W, H, smooth=0)  # 结构边界不再平滑，保持原始
            out[kind] = mask
            _MASK_CACHE[k] = mask
            if len(_MASK_CACHE) > _MASK_CACHE_MAX:
                _MASK_CACHE.pop(next(iter(_MASK_CACHE)))
            log(f"{kind} 结构 mask 就绪，覆盖 {int(mask.sum())} px")
        except Exception as e:
            log(f"{kind} 接口失败（跳过）: {type(e).__name__}: {e}")
    return out


def _subtract_dark_occluders(mask: np.ndarray, base_rgb: Image.Image,
                             ds: int = 2, min_px: int = 150,
                             ratio: float = 0.55, dilate_px: int = 2):
    """
    图像级遮挡扣除：选区内**明显比该面板暗得多**的大块 = 压在面板上的东西
    （鞋带、扣件、织带、logo 片、黑皮包边），分割接口常把它们误并进 mesh/鞋面。

    判据用「相对面板中位亮度」而不是绝对阈值：
      thr = min(110, 面板中位亮度 × ratio)，再要求连通块 ≥ min_px，避免误伤褶皱阴影。
    返回 (新 mask, 扣除像素数)。
    """
    if not mask.any():
        return mask, 0
    a = np.asarray(base_rgb.convert("RGB")).astype(np.float32)
    if a.shape[:2] != mask.shape:
        a = np.asarray(base_rgb.convert("RGB").resize((mask.shape[1], mask.shape[0]),
                                                      Image.LANCZOS)).astype(np.float32)
    luma = a.mean(axis=2)
    med = float(np.median(luma[mask]))
    thr = min(110.0, med * float(ratio))
    dark = (luma < thr) & mask
    if not dark.any():
        return mask, 0
    H, W = mask.shape
    wd, hd = max(1, W // ds), max(1, H // ds)
    dd = np.asarray(Image.fromarray((dark * 255).astype(np.uint8))
                    .resize((wd, hd), Image.NEAREST)) > 127
    if not dd.any():
        return mask, 0
    labels, n = _connected_components(dd)
    keep = np.zeros_like(dd)
    min_ds = max(1, int(min_px) // (ds * ds))
    for lab in range(1, n + 1):
        comp = labels == lab
        if int(comp.sum()) >= min_ds:
            keep |= comp
    if not keep.any():
        return mask, 0
    keep_full = np.asarray(Image.fromarray((keep * 255).astype(np.uint8))
                           .resize((W, H), Image.NEAREST)) > 127
    keep_full = _dilate(keep_full, max(0, int(dilate_px)))
    removed = int((mask & keep_full).sum())
    return mask & ~keep_full, removed


def occluder_mask(base_bytes: bytes, groups: list, size_wh: tuple,
                  dilate_px: int = 3) -> np.ndarray:
    """
    「遮挡结构」像素级 mask（bool，True = 压在鞋面上的东西，面料一律不许盖）。

    两块来源合并：
      ① 类别：上游材质分割给的 lace（鞋带）/ lining（内衬）；
      ② 图像：选区内相对亮度过低的大块（扣件、织带、黑皮包边、logo 片）。
    只在选区内生效，外扩 dilate_px 让面料"收进"遮挡边缘。

    之所以放在合成之后单独回贴原图（而不是只靠 polys 扣洞），是因为 polys
    → 光栅化那一步会把每行左右边界之间的所有像素都填回来，洞会被填平。
    返回 None 表示不可用。
    """
    if not groups:
        return None
    W, H = size_wh
    if render_local is None:
        return None
    region = np.zeros((H, W), dtype=bool)
    for g in groups:
        mk = g.get("mask")
        if mk is not None and np.asarray(mk).shape == (H, W):
            region |= np.asarray(mk).astype(bool)          # 有像素掩膜就以它为准
            continue
        polys = g.get("polys") or []
        if polys:
            region |= render_local._rasterize(polys, W, H, smooth=0)
    if not region.any():
        return None

    occ = np.zeros((H, W), dtype=bool)
    mats = fetch_material_masks(base_bytes, (W, H))
    if mats:
        for k in OCCLUDERS:
            m = mats.get(k)
            if m is not None:
                occ |= m
    try:
        base_img = Image.open(io.BytesIO(base_bytes)).convert("RGB")
        if base_img.size != (W, H):
            base_img = base_img.resize((W, H), Image.LANCZOS)
        a = np.asarray(base_img).astype(np.float32)
        luma = a.mean(axis=2)
        med = float(np.median(luma[region]))
        thr = min(110.0, med * 0.55)
        dark = (luma < thr) & region
        if dark.any():
            ds = DOWNSAMPLE
            wd, hd = max(1, W // ds), max(1, H // ds)
            dd = np.asarray(Image.fromarray((dark * 255).astype(np.uint8))
                            .resize((wd, hd), Image.NEAREST)) > 127
            labels, n = _connected_components(dd)
            keep = np.zeros_like(dd)
            min_ds = max(1, 150 // (ds * ds))
            for lab in range(1, n + 1):
                comp = labels == lab
                if int(comp.sum()) >= min_ds:
                    keep |= comp
            if keep.any():
                dk = np.asarray(Image.fromarray((keep * 255).astype(np.uint8))
                                .resize((W, H), Image.NEAREST)) > 127
                occ |= dk & region
    except Exception as e:
        log(f"遮挡 mask 图像部分失败（只用类别）: {type(e).__name__}: {e}")

    occ &= _dilate(region, 2)      # 只处理贴着选区附近的
    if not occ.any():
        return None
    return _dilate(occ, max(0, int(dilate_px)))


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """矩形膨胀（纯 numpy，用切片移位做，避免依赖 scipy）。"""
    if r <= 0:
        return mask
    out = np.zeros_like(mask)
    H, W = mask.shape
    for dy in range(-r, r + 1):
        y0, y1 = max(0, dy), min(H, H + dy)
        for dx in range(-r, r + 1):
            x0, x1 = max(0, dx), min(W, W + dx)
            out[y0:y1, x0:x1] |= mask[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out


# ============================================================
#  多类别材质分割：判断「整鞋结构」——哪个是鞋面 / 网布 / 鞋带 / 包边 / 中底
#  这是「生成前先判结构」的数据来源（v2026.11.23h）
# ============================================================
MATERIAL_EP = os.environ.get("SE_MATERIAL_EP", "shoes_material_seg_mask")

# 选中某类时，允许「并入」的相邻同类结构（包边是鞋面的收边，必须并进来，
# 否则面料只铺到拼缝就停，看着像少了一圈白边）
FAMILY = {
    "mesh": {"mesh", "trim"},
    "upperalt": {"upperalt", "trim"},
    "trim": {"trim", "mesh", "upperalt"},
    "lining": {"lining"},
    "lace": {"lace"},
    "outsole": {"outsole"},
    "midsole": {"midsole"},
}

# 永远不许被面料覆盖的「遮挡结构」：这些是压在鞋面上层的东西
OCCLUDERS = ("lace", "lining")

# 「可以被面料覆盖」的结构：选区里出现哪几类，就允许面料铺到哪几类。
# 一个选区跨网面+皮片是常态（用户就是这么框的），按件拆分在后面做，
# 这里绝不能只留占多数的那一类。
COVERABLE = ("mesh", "leather", "upperalt", "trim")

# 选区允许在自身周围生长的最大半径（像素，按 1920 基准；内部会按图宽缩放）
# 用于「补包边 / 补漏选斜面」同时防止跳到另一只鞋或整块鞋面
GROW_RADIUS_PX = int(os.environ.get("SE_GROW_RADIUS_PX", "10"))
# 遮挡结构外扩：面料在鞋带/内衬边缘要"收进去"几像素，避免糊在鞋带上
BLOCK_DILATE_PX = int(os.environ.get("SE_BLOCK_DILATE_PX", "3"))

_MAT_CACHE = {}


def fetch_material_masks(image_bytes: bytes, size_wh: tuple) -> dict:
    """
    调上游 /api/shoes_material_seg_mask 拿**多类别**结构 mask。

    返回 {nameE: bool mask}，例如
      {"mesh":..., "upperalt":..., "lace":..., "lining":..., "trim":...,
       "outsole":..., "midsole":...}
    失败返回 {}（调用方降级到 upper/outsole 两分类逻辑）。
    """
    W, H = size_wh
    k = _key_of(image_bytes, "material_all")
    if k in _MAT_CACHE:
        return _MAT_CACHE[k]
    if render_local is None:
        return {}
    out = {}
    try:
        b64 = base64.b64encode(image_bytes).decode()
        req = urllib.request.Request(
            f"{_SEG_BASE}/api/{MATERIAL_EP}",
            data=json.dumps({"base64_string": b64}).encode(),
            headers={"Content-Type": "application/json"}, method="POST",
        )
        with _OPENER.open(req, timeout=120) as r:
            j = json.loads(r.read())
        masks = j.get("masks") or []
        if not masks:
            log("材质分割无结果，降级为两分类结构约束")
            return {}
        # 上游坐标可能是 1920 基准；按返回的 width/height 缩放到目标尺寸
        sw, sh = float(j.get("width") or W), float(j.get("height") or H)
        # 每个类别可能有多个连通块（两只鞋各一个），全部取并集
        grouped = {}
        for m in masks:
            name = (m.get("nameE") or "").lower()
            pts = m.get("maskCoords") or []
            if not name or len(pts) < 3:
                continue
            grouped.setdefault(name, []).append(pts)
        for name, polys_list in grouped.items():
            polys = [[[p[0] * W / sw, p[1] * H / sh] for p in pts] for pts in polys_list]
            out[name] = render_local._rasterize(polys, W, H, smooth=0)
        if out:
            log("材质结构就绪：" + "、".join(f"{n}={int(m.sum())}px" for n, m in out.items()))
            _MAT_CACHE[k] = out
            if len(_MAT_CACHE) > _MASK_CACHE_MAX:
                _MAT_CACHE.pop(next(iter(_MAT_CACHE)))
    except Exception as e:
        log(f"材质分割失败（降级）: {type(e).__name__}: {e}")
        return {}
    return out



def _connected_components(mask: np.ndarray) -> tuple:
    """4-邻域连通域标记（纯 numpy BFS）。返回 (labels, count)。"""
    H, W = mask.shape
    labels = np.zeros((H, W), dtype=np.int32)
    cur = 0
    # 用 Python list 做队列；图像已下采样，规模可控
    for sy, sx in zip(*np.where(mask)):
        if labels[sy, sx]:
            continue
        cur += 1
        labels[sy, sx] = cur
        queue = [(int(sy), int(sx))]
        head = 0
        while head < len(queue):
            y, x = queue[head]
            head += 1
            for ny, nx in ((y-1, x), (y+1, x), (y, x-1), (y, x+1)):
                if 0 <= ny < H and 0 <= nx < W and mask[ny, nx] and not labels[ny, nx]:
                    labels[ny, nx] = cur
                    queue.append((ny, nx))
    return labels, cur


def _mask_full(final_mask: np.ndarray, ds: int, W: int, H: int) -> np.ndarray:
    """把降采样下的最终选区升回原图尺寸（NEAREST，不引入半像素灰边）。"""
    if final_mask.shape == (H, W):
        return final_mask.astype(bool)
    return np.asarray(
        Image.fromarray((final_mask.astype(np.uint8) * 255)).resize((W, H), Image.NEAREST)
    ) > 127


def _mask_rings(comp: np.ndarray) -> list:
    """
    从 bool 连通域提取**真实轮廓环**（沿像素边 crack 追踪）。

    为什么不用「逐行取最左/最右」那套（老实现）：
        逐行 min/max 等于对每一行求凸包 —— 凹口、鞋带缺口、孔洞全部被填平。
        实测一个 900x400、带 280x130 缺口和一个小孔的 mask：
        转成多边形再光栅化后**多画了 20% 面积**（IoU 0.82），
        而且缺口处的边界变成一条笔直的水平线，正是「面料贴到选区外」的样子。
        这里沿真实边界走，凹口原样保留（IoU ≈ 0.99）。
    """
    H, W = comp.shape
    p = np.zeros((H + 2, W + 2), bool)
    p[1:-1, 1:-1] = comp
    up = ~p[:-2, 1:-1]
    dn = ~p[2:, 1:-1]
    lf = ~p[1:-1, :-2]
    rt = ~p[1:-1, 2:]

    # 每条有向边让「内侧」在左手边，串起来自然成环；孔洞会得到方向相反的环
    nxt = {}
    ys, xs = np.where(comp & up)
    for y, x in zip(ys.tolist(), xs.tolist()):
        nxt[(x, y)] = (x + 1, y)
    ys, xs = np.where(comp & rt)
    for y, x in zip(ys.tolist(), xs.tolist()):
        nxt[(x + 1, y)] = (x + 1, y + 1)
    ys, xs = np.where(comp & dn)
    for y, x in zip(ys.tolist(), xs.tolist()):
        nxt[(x + 1, y + 1)] = (x, y + 1)
    ys, xs = np.where(comp & lf)
    for y, x in zip(ys.tolist(), xs.tolist()):
        nxt[(x, y + 1)] = (x, y)

    rings = []
    while nxt:
        start = next(iter(nxt))
        cur = nxt.pop(start)
        ring = [start]
        guard = 0
        while cur != start and cur in nxt and guard < 4 * H * W:
            ring.append(cur)
            cur = nxt.pop(cur)
            guard += 1
        if len(ring) >= 4:
            rings.append(ring)
    return rings


def _ring_area(ring: list) -> float:
    """鞋带公式取环面积（绝对值）。"""
    a = 0.0
    n = len(ring)
    for i in range(n):
        x0, y0 = ring[i]
        x1, y1 = ring[(i + 1) % n]
        a += x0 * y1 - x1 * y0
    return abs(a) * 0.5


def _mask_to_polys(mask: np.ndarray, scale: float = 1.0,
                   min_area: int = 8) -> list:
    """
    从 bool mask 提取外轮廓多边形（保凹口）。

    只返回**外轮廓**环：孔洞环不转多边形 —— 下游 _rasterize 是逐块并集，
    把孔也并进去等于把孔填平，反而更糟；孔由 occl（遮挡结构）单独扣。
    """
    H, W = mask.shape
    if not mask.any():
        return []
    labels, n = _connected_components(mask)
    polys = []
    for lab in range(1, n + 1):
        comp = labels == lab
        if int(comp.sum()) < min_area:
            continue
        rings = _mask_rings(comp)
        if not rings:
            continue
        ring = max(rings, key=_ring_area)          # 面积最大的环 = 外轮廓
        # 刻意**不抽稀**：下游 _rasterize 默认走 Chaikin 平滑，它按"相邻边长"切拐角。
        # 阶梯轮廓邻居只差 1px，切 0.25px 看不出；一旦抽成几条长边，拐角会被切掉
        # 四分之一个边长（实测同一条轮廓抽稀后 IoU 0.84、少画 14%）。
        if len(ring) >= 3:
            polys.append([[px * scale, py * scale] for px, py in ring])
    return polys


def _erode(mask: np.ndarray, r: int = 1) -> np.ndarray:
    """矩形腐蚀（纯 numpy）。"""
    if r <= 0:
        return mask
    out = np.ones_like(mask)
    H, W = mask.shape
    for dy in range(-r, r + 1):
        y0, y1 = max(0, dy), min(H, H + dy)
        for dx in range(-r, r + 1):
            x0, x1 = max(0, dx), min(W, W + dx)
            out[y0:y1, x0:x1] &= mask[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
    return out


def _trace_boundary(boundary: np.ndarray) -> list:
    """沿 bool 边界图做 Moore 邻域轮廓追踪，返回 [(x,y),...] 点列。"""
    H, W = boundary.shape
    ys, xs = np.where(boundary)
    if len(ys) == 0:
        return []
    sy, sx = int(ys[0]), int(xs[0])
    # 8 邻域，从正上方开始顺时针
    dirs = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    contour = []
    y, x = sy, sx
    b = 0  # 回溯方向
    for _ in range(H * W * 4):
        contour.append((x, y))
        found = False
        for i in range(8):
            k = (b - i) % 8  # 逆时针找（保证贴着边界走）
            dy, dx = dirs[k]
            ny, nx = y + dy, x + dx
            if 0 <= ny < H and 0 <= nx < W and boundary[ny, nx]:
                y, x = ny, nx
                b = (k + 5) % 8
                found = True
                break
        if not found or (x == sx and y == sy and len(contour) > 2):
            break
    return contour


def _group_kind(gm: np.ndarray, structs: dict) -> tuple:
    """判断一个选区 mask 主要属于哪个结构。返回 (kind, struct_mask, overlap_ratio)。"""
    overlaps = {k: int((gm & m).sum()) for k, m in structs.items()}
    kind = max(overlaps, key=overlaps.get)
    area = max(1, int(gm.sum()))
    return kind, structs[kind], overlaps[kind] / area


def refine_groups(base_bytes: bytes, groups: list, size_wh: tuple):
    """
    主入口（v2）：一步完成「框选∩结构裁剪 + 结构内贴边小补」。

    groups: [{polys: [[[x,y],...],...], ...}]
    返回 (new_groups, meta)：
      new_groups —— 每个 group 的 polys 已被修正：
        ① 先裁掉框内混入的非目标结构（如框边缘贴到的中底 → 剔除，保持原图）；
        ② 再补同结构内贴着选区的漏选小块（斜面那种）。
      meta —— {"clipped": [{gi,removed_px,kind}], "gaps":[...], ...}

    这样既解决「框选混入中底被洗白」，又保留「补斜面漏选」。
    """
    import copy
    if not groups:
        return groups, {"clipped": [], "gaps": [], "enabled": False}
    W, H = size_wh
    # 先做「整鞋结构判定」：多类别材质分割（网布/鞋面/鞋带/包边/中底…）
    structs = {}
    if not fetch_material_masks(base_bytes, (W, H)):
        # 多类别不可用时，才退回两分类（整鞋面 / 整外底）
        structs = fetch_structure_masks(base_bytes, (W, H))
        if not any(m.any() for m in structs.values()):
            log("无结构 mask，跳过结构精炼")
            return groups, {"clipped": [], "gaps": [], "enabled": False}

    new_groups = copy.deepcopy(groups)
    g_masks = []
    for g in groups:
        polys = g.get("polys") or []
        mk = g.get("mask")
        if mk is not None and np.asarray(mk).shape == (H, W):
            gm = np.asarray(mk).astype(bool)      # 位图是真相：孔洞/凹口不被并集填平
        elif render_local and polys:
            gm = render_local._rasterize(polys, W, H, smooth=0)
        else:
            gm = np.zeros((H, W), dtype=bool)
        g_masks.append(gm)

    # 其他 group 的并集（补块不能侵入已属于别组的结构）
    all_sel = np.zeros((H, W), dtype=bool)
    for gm in g_masks:
        all_sel |= gm

    meta = {"clipped": [], "gaps": [], "enabled": True,
            "excluded": [], "trim_added": 0, "kinds": [], "material": False}
    ds = DOWNSAMPLE
    wd, hd = max(1, W // ds), max(1, H // ds)

    def _down(m):
        return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((wd, hd), Image.NEAREST)) > 127

    # ---- 结构判定（生成前）：优先用多类别材质分割，退化为 upper/outsole 两分类 ----
    mats = fetch_material_masks(base_bytes, (W, H))
    use_mat = bool(mats)
    _UPPER = None
    if use_mat:
        try:
            _st = fetch_structure_masks(base_bytes, (W, H)) or {}
            u = _st.get("upper")
            if u is not None and u.any():
                _UPPER = u
        except Exception as e:                              # noqa: BLE001
            log(f"整鞋 mask 不可用（未知区不兜底）: {type(e).__name__}: {e}")
            _UPPER = None
    meta["material"] = use_mat
    R = max(2, int(round(GROW_RADIUS_PX * W / 1920.0)))     # 生长半径（原图像素）
    Rd = max(1, R // ds)
    Bd = max(1, BLOCK_DILATE_PX // ds)

    for gi, gm in enumerate(g_masks):
        if not gm.any():
            continue

        if use_mat:
            # ① 目标结构 = 与选区重叠最多的材质类别
            overlaps = {k: int((gm & m).sum()) for k, m in mats.items()}
            kind = max(overlaps, key=overlaps.get)
            area = max(1, int(gm.sum()))
            ratio = overlaps[kind] / area
            if ratio < 0.05:
                log(f"组{gi} 几乎不在任何材质结构内(ratio={ratio:.2f})，跳过结构约束")
                continue
            family = FAMILY.get(kind, {kind})
            # 2026-12-10 13:5x 用户：前端预览里白色网布鞋头/侧面网眼/领口网布保持原样。
            # 选区以皮面等非 mesh 材质为主时，mesh 不再算「可覆盖」，按遮挡结构排除；
            # 只有用户选区本身以 mesh 为主（kind=='mesh'）时才允许覆盖网布。
            _mesh_exclude = (kind != "mesh" and "mesh" in mats)
            allowed = np.zeros((H, W), dtype=bool)
            for k in family:
                if _mesh_exclude and k == "mesh":
                    continue
                if k in mats:
                    allowed |= mats[k]
            # 用户框里同时压住网面和皮片时，**不能只留占多数的那一类**：
            # 那会把另一种材质整片裁掉（实测鞋头白色网布被吃掉，只剩一圈皮面）。
            # 布料本来就是可以分别贴到各个可覆盖结构上的，所以这里把选区里
            # 出现的所有「可覆盖结构」都放行，交给 partmodel 按件拆分，
            # 各自算角度与 3D；中底/外底/鞋带/内衬仍然严格排除。
            for k in COVERABLE:
                if _mesh_exclude and k == "mesh":
                    continue
                if k in mats and int((gm & mats[k]).sum()) > 0:
                    allowed |= mats[k]
            if not allowed.any():
                allowed = mats[kind]
            # ② 遮挡结构 —— 只剔除**明确知道**不能盖的类别。
            # 早先这里是"不属于目标族的全删"，结果把分割器认不出来的像素
            # （实测鞋头白色网布一片 75k px 完全没分类）也一起裁掉，
            # 布料只铺到皮面上、鞋头留白。未知 ≠ 不能贴，必须保留。
            blocked = np.zeros((H, W), dtype=bool)
            for k in ("midsole", "outsole", "lace", "lining"):
                if k in mats and k not in family:
                    blocked |= mats[k]
            # 非网布目标：mesh 作为遮挡结构，选区里压到的网布也不送 AI
            if _mesh_exclude:
                blocked |= mats["mesh"]
            blocked &= ~allowed          # 类别重叠区（如包边压在鞋面上）归 allowed

            # ④ 裁剪：只去掉鞋底/鞋带/内衬；但"未知像素"必须再被**整鞋面**兜住，
            # 否则选框里的背景（分割器认不出、也不属于任何材质类）会被一起贴上布。
            if _UPPER is not None and _UPPER.any():
                A = gm & ~blocked & _UPPER
            else:
                A = gm & ~blocked
            for k, m in mats.items():
                if k in family:
                    continue
                cut = int((gm & m).sum())
                if cut > 50:
                    meta["excluded"].append({"group": gi, "kind": k, "px": cut})
            removed = int((gm & blocked).sum())
            if removed > 50:
                meta["clipped"].append({"group": gi, "removed_px": removed, "kind": kind})

            Ad = _down(A)
            if not Ad.any():
                log(f"组{gi}({kind}) 裁剪后为空，保留原选区")
                continue
            Sd = _down(allowed)
            Bdd = _dilate(_down(blocked), Bd)
            Other = _down(all_sel & ~gm)
            near = _dilate(Ad, Rd)                      # ⑤ 只允许在选区自身半径内生长
            cand = Sd & near & ~Ad & ~Bdd & ~Other      # 可并入 = 同族（含包边）+ 贴边 + 未选

            kept = np.zeros_like(cand)
            if cand.any():
                labels, n = _connected_components(cand)
                a_area = max(1, int(Ad.sum()))
                max_one = max(GAP_MIN_PX // (ds * ds), int(a_area * GAP_MAX_RATIO))
                total_budget = int(a_area * GAP_TOTAL_RATIO)
                kept_total = 0
                for lab in range(1, n + 1):
                    comp = labels == lab
                    area_c = int(comp.sum())
                    if area_c < max(2, GAP_MIN_PX // (ds * ds)) or area_c > max_one:
                        continue
                    if kept_total + area_c > total_budget:
                        continue
                    kept |= comp
                    kept_total += area_c
            kept &= Sd & ~Bdd

            # ⑥ 包边（trim）特例：贴着选区的整条包边必须并进来 —— 它是这块鞋面的收边，
            #    漏掉就会出现「鞋面白边没被归纳进入、面料停在半截」的观感。
            #    包边是细长结构且面积很小，允许整条并，不受生长半径限制。
            trim_m = mats.get("trim")
            if trim_m is not None and trim_m.any() and kind != "trim":
                tm = _down(trim_m) & ~Bdd
                if tm.any():
                    touch = _dilate(Ad | kept, max(2, Rd))
                    tlabels, tn = _connected_components(tm)
                    tb = 0
                    for lab in range(1, tn + 1):
                        comp = tlabels == lab
                        if not (comp & touch).any():
                            continue
                        if tb > int(Ad.sum() * 0.5):
                            break
                        kept |= comp
                        tb += int(comp.sum())

            final_mask = (Ad | kept) & ~Bdd
            # ⑦ 图像级遮挡扣除：分割把鞋带/扣件/织带误并进面板时，用相对亮度再兜一次
            try:
                _full = np.asarray(Image.fromarray((final_mask * 255).astype(np.uint8))
                                   .resize((W, H), Image.NEAREST)) > 127
                _base_img = Image.open(io.BytesIO(base_bytes)).convert("RGB")
                _full2, _dark_px = _subtract_dark_occluders(_full, _base_img, ds=ds, dilate_px=3)
                if _dark_px > 0:
                    meta.setdefault("dark_removed", 0)
                    meta["dark_removed"] += _dark_px
                    log(f"组{gi}({kind}) 再扣暗色遮挡 {_dark_px}px（鞋带/扣件/织带）")
                    final_mask = np.asarray(Image.fromarray((_full2 * 255).astype(np.uint8))
                                            .resize((wd, hd), Image.NEAREST)) > 127
            except Exception as e:
                log(f"组{gi} 暗色遮挡扣除失败（跳过）: {type(e).__name__}: {e}")
            trim_px = int((kept & _down(mats.get("trim", np.zeros_like(gm)))).sum()) * ds * ds
            if trim_px > 0:
                meta["trim_added"] += trim_px
                log(f"组{gi}({kind}) 并入包边/贴边 {trim_px}px")
            final_polys = _mask_to_polys(final_mask, scale=ds, min_area=4)
            if not final_polys:
                log(f"组{gi}({kind}) 精炼后为空，保留原选区")
                continue
            new_groups[gi]["polys"] = final_polys
            # 精炼后的**像素级**选区一起带下去。polys 只存外轮廓，凹口里的鞋带区、
            # 孔洞在光栅化时会被填平（下游 _rasterize 是逐块并集）；PBR 合成优先用
            # 这张 mask，压根不经过多边形，画出来才严格等于选区。
            new_groups[gi]["mask"] = _mask_full(final_mask, ds, W, H)
            new_groups[gi]["_struct_kind"] = kind
            meta["kinds"].append(kind)
            if kept.any():
                meta["gaps"].append({"group": gi, "kind": kind, "px": int(kept.sum()) * ds * ds})
            if meta["excluded"]:
                log(f"组{gi}({kind}) 扣除遮挡结构：" + "、".join(
                    f"{e['kind']}={e['px']}px" for e in meta["excluded"] if e["group"] == gi))
            continue

        # ---- 降级路径：只有 upper / outsole 两类（旧逻辑）----
        kind, struct, ratio = _group_kind(gm, structs)
        if ratio < 0.05:
            # 选区几乎不在任何已知结构里（鞋带/logo/手绘纯背景），不做任何结构约束
            log(f"组{gi} 不在已知结构内(ratio={ratio:.2f})，跳过")
            continue

        A = gm & struct          # ① 裁剪：框内只保留属于目标结构的部分
        removed = int((gm & ~struct).sum())
        if removed > 50:
            meta["clipped"].append({"group": gi, "removed_px": removed, "kind": kind})
            log(f"组{gi}({kind}) 裁掉框内非结构像素 {removed}px（如中底）")

        Ad = _down(A)
        S = _down(struct)
        Other = _down(all_sel & ~gm)
        near = _dilate(Ad, max(1, GAP_DILATE_PX // ds))
        cand = S & ~Ad & ~Other & near   # ② 补：同结构内、贴边、未选、不属于别组

        kept = np.zeros_like(cand)
        if cand.any():
            labels, n = _connected_components(cand)
            a_area = max(1, int(Ad.sum()))
            max_one = max(GAP_MIN_PX // (ds*ds), int(a_area * GAP_MAX_RATIO))
            total_budget = int(a_area * GAP_TOTAL_RATIO)
            kept_total = 0
            for lab in range(1, n + 1):
                comp = labels == lab
                area = int(comp.sum())
                if area < max(2, GAP_MIN_PX // (ds*ds)) or area > max_one:
                    continue
                if kept_total + area > total_budget:
                    continue
                kept |= comp
                kept_total += area
        kept &= S   # 兜底：补块严格限制在同结构内

        # 最终选区 = 裁剪后的 A ∪ 补块 kept，转回 polys
        final_mask = Ad | kept
        final_polys = _mask_to_polys(final_mask, scale=ds, min_area=4)
        if not final_polys:
            # 极端情况：裁完为空，退回原 polys（不让它变成没选区）
            log(f"组{gi} 裁剪后为空，保留原选区")
            continue
        new_groups[gi]["polys"] = final_polys
        new_groups[gi]["mask"] = _mask_full(final_mask, ds, W, H)
        new_groups[gi]["_struct_kind"] = kind
        meta["kinds"].append(kind)
        if kept.any():
            meta["gaps"].append({"group": gi, "kind": kind, "px": int(kept.sum()) * ds * ds})
            log(f"组{gi}({kind}) 补贴边小块 {int(kept.sum()) * ds * ds}px")

    meta["kinds"] = sorted(set(meta["kinds"]))
    return new_groups, meta


def find_gaps(base_bytes: bytes, groups: list, size_wh: tuple):
    """
    （旧版，保留兼容）只找补块，不做裁剪。新代码请用 refine_groups。
    """
    if not groups:
        return []
    W, H = size_wh
    structs = fetch_structure_masks(base_bytes, (W, H))
    if not any(m.any() for m in structs.values()):
        log("无结构 mask，跳过补全")
        return []

    # 所有 group 的选区并集（补区绝不能侵入别的 group 已选区域）
    all_sel = np.zeros((H, W), dtype=bool)
    g_masks = []
    for g in groups:
        polys = g.get("polys") or []
        gm = render_local._rasterize(polys, W, H, smooth=0) if (render_local and polys) else np.zeros((H, W), dtype=bool)
        g_masks.append(gm)
        all_sel |= gm

    results = []
    ds = DOWNSAMPLE
    wd, hd = max(1, W // ds), max(1, H // ds)

    def _down(m):
        return np.asarray(Image.fromarray((m * 255).astype(np.uint8)).resize((wd, hd), Image.NEAREST)) > 127

    for gi, gm in enumerate(g_masks):
        if not gm.any():
            continue
        # 归属结构：与该 group 选区重叠最多的结构
        overlaps = {k: int((gm & m).sum()) for k, m in structs.items()}
        kind = max(overlaps, key=overlaps.get)
        struct = structs[kind]
        if overlaps[kind] < max(200, int(gm.sum()) * 0.05):
            # 选区几乎不在任何已知结构里（可能选了鞋带/logo），跳过补全
            log(f"组{gi} 选区不在已知结构内，跳过")
            continue

        # 降采样做连通域
        A = _down(gm)
        S = _down(struct)
        Other = _down(all_sel & ~gm)
        near = _dilate(A, max(1, GAP_DILATE_PX // ds))
        cand = S & ~A & ~Other & near   # 结构内 + 未选 + 不属于别组 + 贴边

        if not cand.any():
            continue
        labels, n = _connected_components(cand)
        a_area = int(A.sum())
        kept = np.zeros_like(cand)
        max_one = max(GAP_MIN_PX // (ds*ds), int(a_area * GAP_MAX_RATIO))
        total_budget = int(a_area * GAP_TOTAL_RATIO)
        kept_total = 0
        for lab in range(1, n + 1):
            comp = labels == lab
            area = int(comp.sum())
            if area < max(2, GAP_MIN_PX // (ds*ds)) or area > max_one:
                continue
            if kept_total + area > total_budget:
                continue
            kept |= comp
            kept_total += area

        if not kept.any():
            log(f"组{gi}({kind}) 无符合面积条件的贴边补块")
            continue
        # 严格裁剪回结构内（再兜一次底，绝不跨结构）
        kept &= S
        extra_polys = _mask_to_polys(kept, scale=ds, min_area=4)
        if not extra_polys:
            continue
        log(f"组{gi}({kind}) 补 {kept_total * ds*ds} px，{len(extra_polys)} 块")
        results.append({"group_index": gi, "extra_polys": extra_polys, "kind": kind})

    return results


def expand_groups(groups: list, gaps: list) -> list:
    """把 gaps 的 extra_polys 合并进对应 group，返回新的 groups（不改原对象）。"""
    import copy
    out = copy.deepcopy(groups)
    for gap in gaps:
        gi = gap["group_index"]
        if 0 <= gi < len(out):
            out[gi]["polys"] = list(out[gi].get("polys") or []) + gap["extra_polys"]
    return out
