#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G3 空间邻接分批（纯函数）。

把 mask 膨胀 gap_px 后按交集建邻接图，再做带容量约束的 DSATUR 图着色。
每个批次的 mask 数 <= max_per_batch；按“每组约 4~5 张参考图 + 1 张底图”
估算，默认 max_per_batch=2 时 2 组共 11 张送图，守住 12 张红线，
prompt 也随批次数量受控（<=2500 字符由上游按批组装保证）。

不依赖 server.py / Flask，不引入 numpy 之外的第三方依赖。
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np


def _as_bool_2d(mask: Any) -> np.ndarray:
    """把任意 mask 规范成二维 bool 数组；不修改输入。"""
    a = np.asarray(mask)
    if a.ndim == 0:
        return np.array([[bool(a)]], dtype=bool)
    while a.ndim > 2:
        a = np.any(a, axis=-1)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    return a.astype(bool, copy=False)


def _sliding_any(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """沿 axis 做半径 r 的滑动“窗口内是否存在 True”（可分离最大滤波）。"""
    if r <= 0 or a.size == 0:
        return a.copy()
    swapped = axis != a.ndim - 1
    work = np.swapaxes(a, axis, -1) if swapped else a

    pad_width = [(0, 0)] * (work.ndim - 1) + [(r, r)]
    padded = np.pad(work, pad_width, mode="constant", constant_values=False)
    cs = np.cumsum(padded, axis=-1, dtype=np.int32)

    length = work.shape[-1]
    window = 2 * r + 1
    end = cs[..., window - 1: window - 1 + length]
    prev = np.concatenate(
        [np.zeros(cs.shape[:-1] + (1,), dtype=np.int32), cs[..., :length - 1]],
        axis=-1,
    )
    out = (end - prev) > 0
    return np.swapaxes(out, axis, -1) if swapped else out


def _dilate_bool(a: np.ndarray, r: int) -> np.ndarray:
    """方形结构元膨胀（Chebyshev 半径 r），仅用 numpy。"""
    if r <= 0 or a.size == 0 or not np.any(a):
        return a.copy()
    return _sliding_any(_sliding_any(a, r, axis=1), r, axis=0)


def _to_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _build_adjacency(masks: Sequence[np.ndarray], radius: int) -> list[set[int]]:
    arrays = [_as_bool_2d(m) for m in masks]
    height = max((a.shape[0] for a in arrays), default=0)
    width = max((a.shape[1] for a in arrays), default=0)

    canvases: list[np.ndarray] = []
    for a in arrays:
        canvas = np.zeros((height, width), dtype=bool)
        h = min(a.shape[0], height)
        w = min(a.shape[1], width)
        if h > 0 and w > 0:
            canvas[:h, :w] = a[:h, :w]
        canvases.append(canvas)

    dilated = [_dilate_bool(c, radius) for c in canvases]
    n = len(dilated)
    adj: list[set[int]] = [set() for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if np.any(dilated[i] & dilated[j]):
                adj[i].add(j)
                adj[j].add(i)
    return adj


def plan_batches(
    masks: list[np.ndarray],
    gap_px: int = 8,
    max_per_batch: int = 2,
) -> list[list[int]]:
    """按空间邻接分批；返回每批的 mask 下标列表。

    DSATUR：每步取未着色顶点中 (已着色邻居颜色数, 度数) 最大者，
    同分时取下标最小者；选最小可用颜色，且该颜色未满 max_per_batch。
    最后按每批最小原始下标排序输出，保证结果确定且可复现。
    """
    if not masks:
        return []

    n = len(masks)
    if n == 1:
        return [[0]]

    radius = max(0, _to_int(gap_px, 0))
    cap = max(1, _to_int(max_per_batch, 1))
    adj = _build_adjacency(masks, radius)

    colors = [-1] * n
    members: list[list[int]] = []
    occupied: list[set[int]] = []

    for _ in range(n):
        best = -1
        best_key: tuple[int, int, int] | None = None
        for v in range(n):
            if colors[v] != -1:
                continue
            saturation = len({colors[u] for u in adj[v] if colors[u] != -1})
            key = (saturation, len(adj[v]), -v)
            if best_key is None or key > best_key:
                best, best_key = v, key

        chosen = -1
        for color_idx, color_members in enumerate(members):
            if len(color_members) >= cap:
                continue
            if occupied[color_idx] & adj[best]:
                continue
            chosen = color_idx
            break

        if chosen == -1:
            chosen = len(members)
            members.append([])
            occupied.append(set())

        members[chosen].append(best)
        occupied[chosen].add(best)
        colors[best] = chosen

    batches = [sorted(batch) for batch in members]
    batches.sort(key=lambda batch: (batch[0], len(batch)))
    return batches


def _valid_number(value: Any) -> float | None:
    if isinstance(value, (bool, np.bool_)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _mask_area(mask: Any) -> int:
    if mask is None:
        return 0
    try:
        a = np.asarray(mask)
    except Exception:
        return 0
    if a.ndim == 0:
        return int(bool(a))
    while a.ndim > 2:
        a = np.any(a, axis=-1)
    if a.ndim == 1:
        a = a.reshape(1, -1)
    return int(np.count_nonzero(a))


def sorted_by_depth(groups: list[dict]) -> list[int]:
    """深度排序：有效数值 z 升序优先；其余按 mask 面积降序（索引升序兜底）。"""
    keys: list[tuple[int, float, int]] = []
    for i, group in enumerate(groups):
        data = group if isinstance(group, dict) else {}
        z = _valid_number(data.get("z"))
        if z is not None:
            keys.append((0, z, i))
        else:
            keys.append((1, -float(_mask_area(data.get("mask"))), i))
    keys.sort(key=lambda item: (item[0], item[1], item[2]))
    return [i for _, _, i in keys]


__all__ = ["plan_batches", "sorted_by_depth"]
