#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""G3 分批自测：python tests/test_g3_batch.py"""
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from batch_planner import plan_batches, sorted_by_depth  # noqa: E402

FAIL: list[str] = []


def check(name: str, cond: bool, detail: str = "") -> None:
    print(("  ✓ " if cond else "  ✗ ") + name + (("  " + detail) if detail else ""))
    if not cond:
        FAIL.append(name)


def rect(h: int, w: int, r0: int, c0: int, r1: int, c1: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=bool)
    m[r0:r1 + 1, c0:c1 + 1] = True
    return m


def dilate_slow(mask: np.ndarray, r: int) -> np.ndarray:
    """独立于实现的方形膨胀，用于交叉验证批内不接触。"""
    a = np.asarray(mask, dtype=bool)
    h, w = a.shape
    out = np.zeros((h, w), dtype=bool)
    for dy in range(-r, r + 1):
        ys0, ys1 = max(0, dy), min(h, h + dy)
        for dx in range(-r, r + 1):
            xs0, xs1 = max(0, dx), min(w, w + dx)
            if ys0 >= ys1 or xs0 >= xs1:
                continue
            out[ys0:ys1, xs0:xs1] |= a[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx]
    return out


def test_empty_and_single() -> None:
    print("\n[0] 空输入 / 单 mask")
    check("空输入返回 []", plan_batches([]) == [])
    check("单 mask 返回 [[0]]", plan_batches([rect(8, 8, 1, 1, 3, 3)]) == [[0]])


def test_two_non_touching() -> None:
    print("\n[1] 2 个不接触")
    masks = [rect(20, 20, 2, 2, 5, 5), rect(20, 20, 2, 10, 5, 13)]
    got = plan_batches(masks, gap_px=1, max_per_batch=2)
    check("同批 [[0,1]]", got == [[0, 1]], str(got))


def test_three_non_touching_cap2() -> None:
    print("\n[2] 3 个不接触 + max=2")
    masks = [
        rect(30, 30, 2, 2, 5, 5),
        rect(30, 30, 2, 12, 5, 15),
        rect(30, 30, 2, 22, 5, 25),
    ]
    got = plan_batches(masks, gap_px=1, max_per_batch=2)
    ok = len(got) == 2 and sorted(i for b in got for i in b) == [0, 1, 2] \
        and all(len(b) <= 2 for b in got)
    check("恰好 2 批且容量合规", ok, str(got))


def test_three_clique() -> None:
    print("\n[3] 3 个两两重叠")
    masks = [
        rect(12, 12, 2, 2, 6, 6),
        rect(12, 12, 3, 3, 7, 7),
        rect(12, 12, 4, 4, 8, 8),
    ]
    got = plan_batches(masks, gap_px=1, max_per_batch=2)
    check("三批单例 [[0],[1],[2]]", got == [[0], [1], [2]], str(got))


def test_chain() -> None:
    print("\n[4] 链式 A-B-C")
    masks = [
        rect(20, 20, 2, 2, 5, 5),
        rect(20, 20, 2, 7, 5, 10),
        rect(20, 20, 2, 12, 5, 15),
    ]
    got = plan_batches(masks, gap_px=1, max_per_batch=2)
    check("[[0,2],[1]]", got == [[0, 2], [1]], str(got))


def test_random_ten() -> None:
    print("\n[5] 10 个随机 mask")
    rng = np.random.default_rng(20261203)
    masks = []
    for _ in range(10):
        m = np.zeros((64, 64), dtype=bool)
        for _ in range(int(rng.integers(1, 3))):
            rh, rw = int(rng.integers(4, 10)), int(rng.integers(4, 10))
            y, x = int(rng.integers(0, 64 - rh + 1)), int(rng.integers(0, 64 - rw + 1))
            m[y:y + rh, x:x + rw] = True
        masks.append(m)

    gap, cap = 2, 2
    batches = plan_batches(masks, gap_px=gap, max_per_batch=cap)
    flat = [i for b in batches for i in b]
    coverage = sorted(flat) == list(range(10)) and len(flat) == 10
    capacity_ok = all(1 <= len(b) <= cap for b in batches)

    dilated = [dilate_slow(m, gap) for m in masks]
    separated = True
    for batch in batches:
        for a in range(len(batch)):
            for b in range(a + 1, len(batch)):
                if np.any(dilated[batch[a]] & dilated[batch[b]]):
                    separated = False
    check("批内膨胀后交集为 0", separated, str(batches))
    check("批长 <= 2 且全覆盖", capacity_ok and coverage, str(batches))


def test_sorted_by_depth_z() -> None:
    print("\n[6] sorted_by_depth: z 升序")
    groups = [
        {"z": 3, "mask": np.ones((2, 2), bool)},
        {"z": np.float64(1.5), "mask": np.ones((9, 9), bool)},
        {"z": 2.0, "mask": np.ones((4, 4), bool)},
    ]
    got = sorted_by_depth(groups)
    check("[1,2,0]", got == [1, 2, 0], str(got))


def test_sorted_by_depth_area() -> None:
    print("\n[7] sorted_by_depth: 无 z 时面积降序")
    groups = [
        {"mask": np.ones((2, 2), bool)},
        {"mask": Image.new("L", (5, 5), 1)},
        {"mask": np.ones((3, 3), bool)},
    ]
    got = sorted_by_depth(groups)
    check("[1,2,0]（含 PIL.Image）", got == [1, 2, 0], str(got))


def main() -> int:
    test_empty_and_single()
    test_two_non_touching()
    test_three_non_touching_cap2()
    test_three_clique()
    test_chain()
    test_random_ten()
    test_sorted_by_depth_z()
    test_sorted_by_depth_area()
    print("\n" + ("9 项全部通过" if not FAIL else "失败 %d 项: %s" % (len(FAIL), FAIL)))
    return 0 if not FAIL else 1


if __name__ == "__main__":
    sys.exit(main())
