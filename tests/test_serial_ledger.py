#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""分组串行「选区账本」回归测试（2026-12-09）。

锁住三件事：
  1. 覆盖率以**整单原始底图**为基准 —— 前一组把颜色糊进本组核心区时，
     本组不会被误判成"已经生成"；
  2. 覆盖率过低会自动重跑一次（重新采样），取覆盖率更高的那次；
  3. 模型画到选区外（例如鞋舌）时，回贴只按本组选区裁，绝不带到成品里；
     剩余没生成的组在账本里如实标「缺料」，不再静默成功。
"""
import io
import json
import sys
import base64
import types
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, ".")

import server as S  # noqa: E402

W = H = 256


def _dataurl(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def _mask(nparr: np.ndarray) -> str:
    return _dataurl(Image.fromarray((nparr.astype(np.uint8) * 255), mode="L"))


def _decode(url: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(url.split(",")[-1])))


class _FakeResp:
    def __init__(self, payload: bytes):
        self._p = payload

    def read(self):
        return self._p

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class SerialLedgerTest(unittest.TestCase):
    def setUp(self):
        # 底图：白底 + 一块灰色鞋面（含一条深色缝线）
        arr = np.full((H, W, 3), 246, np.uint8)
        arr[40:200, 30:230] = (170, 168, 160)
        arr[120:122, 30:230] = (120, 118, 112)
        self.base = Image.fromarray(arr, "RGB")

        # 三块互不重叠的选区：脚背 / 后跟 / 侧面
        self.m1 = np.zeros((H, W), bool); self.m1[50:110, 40:220] = True
        self.m2 = np.zeros((H, W), bool); self.m2[120:190, 40:120] = True
        self.m3 = np.zeros((H, W), bool); self.m3[120:190, 130:220] = True
        self.cores = [self.m1, self.m2, self.m3]

        # 前端实际发的形状：masks[] 里挂位图 dataurl（没有多边形）
        self.raw_groups = [
            {"name": "脚背", "mat_name": "皮革",
             "fabric": _dataurl(Image.new("RGB", (32, 32), (60, 90, 140))),
             "masks": [{"name": "s", "mask": _mask(self.m1)}]},
            {"name": "后跟", "mat_name": "皮革",
             "fabric": _dataurl(Image.new("RGB", (32, 32), (200, 80, 80))),
             "masks": [{"name": "s", "mask": _mask(self.m2)}]},
            {"name": "侧面", "mat_name": "皮革",          # 无小样（材质页只送文字）
             "masks": [{"name": "s", "mask": _mask(self.m3)}]},
        ]
        self.groups = S.Handler._groups({"groups": self.raw_groups}, (W, H))

    def _run(self, behavior):
        """behavior: dict group_idx -> "paint" | "nothing" | "elsewhere" """
        calls = []
        bodies = []

        def fake_urlopen(req, timeout=None):
            body = json.loads(req.data.decode("utf-8"))
            bodies.append(body)
            g = body["groups"][0]
            idx = next(i for i, r in enumerate(self.raw_groups)
                       if r["name"] == g.get("name"))
            calls.append(idx)
            cur = _decode(body["base"])
            a = np.asarray(cur).copy()
            mode = behavior.get(idx, "paint")
            if mode == "paint":
                a[self.cores[idx]] = (40, 200, 90)
            elif mode == "elsewhere":
                a[5:30, 5:60] = (40, 200, 90)      # 画到"鞋舌/背景"上
            out = Image.fromarray(a, "RGB")
            payload = {"ok": True, "image": _dataurl(out),
                       "region_mask": _mask(self.cores[idx]),
                       "gen": {"provider": "mock", "uncovered_rate": 0.0}}
            return _FakeResp(json.dumps(payload).encode("utf-8"))

        orig = S.urllib.request.urlopen
        S.urllib.request.urlopen = fake_urlopen
        cap = {}
        orig_json = S.Handler._json
        S.Handler._json = lambda self, obj, code=200: cap.update(obj) or '{"ok":1}'
        try:
            h = S.Handler.__new__(S.Handler)
            h.server = types.SimpleNamespace(
                server_address=("127.0.0.1", 8770))
            S.Handler._generate_serial(
                h, self.base, {"intent_force_region": True},
                self.raw_groups, self.groups, 0.0)
        finally:
            S.urllib.request.urlopen = orig
            S.Handler._json = orig_json
        self.bodies = bodies
        return cap, calls

    def test_all_groups_paint(self):
        cap, calls = self._run({})
        led = {d["name"]: d for d in cap.get("region_ledger") or []}
        self.assertEqual(len(calls), 3)
        self.assertTrue(all(d["cov"] > 0.95 for d in led.values()), led)
        self.assertFalse(cap.get("missing_groups"))
        # 组间互斥屏障必须真的带上别组核心选区（曾经因为拿 raw_groups 取 mask
        # 恒为空 → 屏障形同虚设 → 先跑的大面积面料盖掉后面几组）
        for b in self.bodies:
            self.assertTrue(b.get("_sibling_masks"), b.get("_sibling_masks"))
            for u in b["_sibling_masks"]:
                self.assertTrue(str(u).startswith("data:image/"), u[:24])

        out = np.asarray(_decode(cap["image"]))
        base_arr = np.asarray(self.base)
        union = self.m1 | self.m2 | self.m3
        # 选区内被改成绿色
        self.assertGreater(out[self.m1][:, 1].mean(), out[self.m1][:, 0].mean())
        # 选区外（背景）等于原图（回传是 JPEG q92，容许 ±4 的编码误差）
        _d = np.abs(out.astype(int) - base_arr.astype(int)).max(axis=2)
        # JPEG q92 在硬边上会有振铃，这里只要求「没有成片搬运」：
        _big = int((_d[~union] > 40).sum())
        self.assertEqual(_big, 0)
        self.assertLess(float(_d[~union].mean()), 3.0)

    def test_group_paints_nothing_rerolls_then_reports(self):
        # 侧面组：没有小样（材质页只送文字），模型又什么都没画
        cap, calls = self._run({2: "nothing"})
        led = {d["name"]: d for d in cap.get("region_ledger") or []}
        # 被重跑了一次（重新采样，取覆盖率更高的那次）
        self.assertEqual(calls.count(2), 2, calls)
        # 无小样 → 绝不编颜色糊上去，如实报缺
        self.assertIn("缺料", led["侧面"]["state"])
        self.assertLess(led["侧面"]["cov"], 0.1)
        self.assertIn("侧面", cap.get("missing_groups") or [])

    def test_group_with_swatch_is_filled(self):
        # 后跟组有小样：模型没画 → 用 swatch 主色补足（不再是原图）
        cap, calls = self._run({1: "nothing"})
        led = {d["name"]: d for d in cap.get("region_ledger") or []}
        self.assertEqual(calls.count(1), 2, calls)
        self.assertIn("补足", led["后跟"]["state"])
        self.assertGreater(led["后跟"]["cov"], 0.9)

    def test_group_paints_elsewhere_is_clipped(self):
        cap, calls = self._run({2: "elsewhere"})
        out = np.asarray(_decode(cap["image"]))
        base_arr = np.asarray(self.base)
        # 模型在左上角画的绿色绝不允许进入成品
        self.assertTrue(np.array_equal(out[5:30, 5:60], base_arr[5:30, 5:60]))
        # 侧面组被裁空 → 覆盖率 0 → 重跑一次
        self.assertEqual(calls.count(2), 2, calls)
        led = {d["name"]: d for d in cap.get("region_ledger") or []}
        self.assertLess(led["侧面"]["cov"], 0.1)

    def test_no_swatch_region_stays_original(self):
        cap, calls = self._run({2: "nothing"})
        out = np.asarray(_decode(cap["image"]))
        base_arr = np.asarray(self.base)
        # 侧面组没有小样 → 保持原图（绝不编一个颜色出来）
        _d = np.abs(out[self.m3].astype(int) - base_arr[self.m3].astype(int)).max()
        self.assertLessEqual(int(_d), 4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
