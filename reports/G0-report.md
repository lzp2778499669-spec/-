# G0 基线重测报告（v2.1 · 实测对齐版）

日期：2026-12-03
HEAD：`eed2c52`（`feat(C1): 锚点超调证伪 + 明度配平死区修正`）
状态：**M0 准出达标** — 30 组基线已重测、4 类 tag 各 ≥4、selftest 30/30、单实例自检通过。
本报告取代旧的「5 组样本 / 12 列 / 建议上 C1」版本；C1 已被 A/B 证伪并保持默认关闭。

---

## 0. M0 结论（任务卡要求格式）

> 色系 `residual` 中位 = **0.420**、`dE_p90` = **22.467**、`dL` = **-5.119**；
> 面料 `detail` = **1.218**、`seam_continuity` = **0.544**（旧口径，见 §5）；
> 4 类 tag 实际组数 = `fabric_relief` **10** / `color_multi_seam` **11** /
> `uncovered_edge` **4** / `unrecognized_manual` **4**。

`baseline.csv` 共 **30 行**（色系 27 / 面料 3），14 列契约未动。
另有 36 点完整版 `reports/baseline_all.csv`（含面料 9 点），供 M2/M3 分面复核。

---

## 1. G0 四件事完成情况

### 1.1 补单测 — 完成

`tests/test_g0_bench.py` 新增 `[7] target_anchor_L strength 语义`，**不改 `color_target.py` 实现**：

- `strength=0` 严格等于 `clip(L_target, 2, 100)`（4 个 L* 点 + 下限 2 边界）；
- `strength=1` 严格等于 `clip(L_target - pending_shift(L_target), 2, 100)`（含浅色端 100 封顶）；
- `strength=0.5` 严格落在两者之间（L*=6.3 / 20 / 55 / 80）。

顺带修正同文件一处**陈旧断言**：原 `[6] CSV 契约` 仍断言 12 列，与现网 14 列不符（此前必然失败），
现改为 14 列完整顺序。运行 `python tests/test_g0_bench.py` → **全部通过**（7 组、26 条断言）。

### 1.2 `scale_ratio` 挂钩 — 完成

`ab_bench.py` 仅在 `COLS` 之后新增：

```python
try:
    from quality_metrics import scale_ratio as _scale_ratio
except ImportError:
    _scale_ratio = None
```

并在 `evaluate()` 中：面料样本且 `_scale_ratio` 可用、样本带 `pack`、
`material_kb/pbr/<pack>/albedo.png` 存在时回填；缺项或判据异常一律留空字符串，不填 0、不编造。
**`COLS` 与列序、14 列契约、其余指标口径均未改。** 当前 `_scale_ratio = None`（G1 未落地），
`scale_ratio` 列全空，符合预期；G1 完成后自动生效，无需再改本文件。

### 1.3 样本打标 + 2 类缺失样本 — 完成

`reports/samples.json` 原有 36 点全部新增 `tag: list[str]`（原字段一律保留）。
新增工具 `reports/tag_samples.py`，**幂等**（连跑三次结果一致）。

| tag | 组数 | 来源 |
|---|---|---|
| `fabric_relief` | 10 | 7 条真实面料点（荔枝纹 ×3、网眼 ×3、人字纹布 ×1）+ 3 条合成面料点 |
| `color_multi_seam` | 11 | 现成 5 组：`c12`(2) / `c13`(3) / `c14`(2) / `c15`(2) / `c20`(2) |
| `uncovered_edge` | 4 | 合成（现有样本一条都没有） |
| `unrecognized_manual` | 4 | 合成（现有样本一条都没有） |

真实失败案例路径已查：`../_cleanup_archive_20261203/` 只有裸图与 `_incoming_new/`，
**没有** base/final/mask 三件套，无法直接复用；已按任务卡走合成路径，
每条都标 `"synthetic": true`、`"source": "<源 id>"`、`"note": "..."`。
合成 mask 落在 `reports/samples/_synthetic/`，base 与 final 复用真实样本（不花生图额度）。

- `syn-ue-01..04`：源 mask 用 `MaxFilter` 向外膨胀 6~12px，制造"掩膜偏出真实边界、成片漏画"。
- `syn-um-01..04`：在源 mask 腐蚀后的内核像素周围画 8 顶点不规则小多边形，制造"分割认不出、用户只圈一小块"。
  掩膜值域严格 `{0,255}`，且全部落在真实内核内。

**M4 目检不得只用这 8 条合成样本**；真实侧可用 `fabric_relief` 10 条与 `color_multi_seam` 11 条。

### 1.4 当前 HEAD 重测基线 — 完成

```bash
$PY tests/test_g0_bench.py            # 全部通过
$PY ab_bench.py --selftest            # ΔE2000 自检: 30/30 通过
$PY ab_bench.py --page all --samples 30 --out reports/baseline.csv   # 30 行
$PY ab_bench.py --page all --samples 36 --out reports/baseline_all.csv  # 36 点完整版
```

旧 `baseline_v1.csv` 已改名归档为 `reports/baseline_prefix.csv`（明度修正前，仅作历史对照）。
`baseline_g0.csv`（首批 5 组）保留不动。

**单实例自检**：`netstat -ano | grep :8770` → 仅 1 个 LISTENING（PID 22424），健康检查 HTTP 200。
开工前该端口曾无任何监听（交接说明里的 PID 32432 已失效），本轮已重新启动唯一实例。
此前 1800×2400 样本两次无 traceback 崩溃疑似双实例；本轮 30 组重测全过程未复现崩溃，
结论记为"单实例下未复现，V1 端到端冒烟时需再确认"。

---

## 2. 基线数字（当前 HEAD，30 组）

| 面 | n | residual | improve | dE_p90 | de_base_p90 | dL | detail | seam_continuity |
|---|---|---|---|---|---|---|---|---|
| 色系 | 27 | **0.420** | 0.465 | **22.467** | 47.116 | **-5.119** | 0.938 | — |
| 面料 | 3 | 0.771 | — | — | — | — | **1.218** | **0.544** |
| 全量 | 30 | 0.439 | 0.465 | 22.467 | 47.116 | -5.119 | 0.954 | 0.544 |

判读：

- 色系 `dL = -5.12` 仍偏暗，但比旧口径 `-10.14` 收窄（新口径是"成片−目标色"，旧口径是"成片−底图"，不可直接相减）。
- `detail` 色系 0.938 / 面料 1.218 —— **纹理仍不是瓶颈**，与旧结论一致。
- 面料 `seam_continuity = 0.544` 是 `ab_bench.metrics_fabric` 的**旧梯度比口径**，
  不是 G1 契约里的 16-bin 梯度方向直方图皮尔逊相关；M3 验收前必须由 G1 回填（见 §5）。

---

## 3. 与噪声底的关系（判读用）

`reports/repeat_noise.csv`：σ(residual)=0.030 / σ(dE_p90)=2.39 / σ(dL)=1.68。
2σ 门槛分别为 **0.060 / 4.78 / 3.36**。本基线是**同 HEAD 静态重算**，
不含生图随机性；W1/W2 的 `after_*.csv` 对比仍须按 2σ 判读，<2σ 一律写"无变化"。

---

## 4. 本轮改文件清单

| 文件 | 变更 |
|---|---|
| `tests/test_g0_bench.py` | +strength 语义测试；CSV 契约 12→14 列 |
| `ab_bench.py` | +`scale_ratio` 挂钩（COLS 未动） |
| `reports/samples.json` | 44 条（36 原 + 8 合成），全部带 `tag` |
| `reports/tag_samples.py` | 新建：幂等打标 + 合成样本生成 |
| `reports/samples/_synthetic/*.png` | 8 张合成 mask |
| `reports/baseline.csv` | 30 行，当前 HEAD |
| `reports/baseline_all.csv` | 36 点完整版 |
| `reports/baseline_prefix.csv` | 由 `baseline_v1.csv` 改名归档 |

未改：`server.py` / `color_render.py` / `color_target.py` / `render_local.py` /
`structure_expand.py` / `gen_api.py` / `web/*`（web 的未提交改动保持原样）。

---

## 5. 交接给 Wave 1 的两点注意

1. **成片早于明度修正**：`reports/samples/*/final.png` 采集于 13:48~14:14，
   `eed2c52` 的明度死区修正提交于 15:13。本轮 `baseline.csv` 是按**当前 `ab_bench.py` 口径**
   对已落盘成片重算的指标，并未重新调用生图端点。若要让 M2/M3 的 `after_*.csv`
   与真正同 HEAD 的成片对比，须在 W1/W2 接线后用服务重放生成新成片；
   否则"改善"结论需按 §0.5 的 2σ 与本节风险一起解读。
2. **`seam_continuity` 待 G1 回填**：G1 需把 16-bin 梯度方向直方图相关的实现落到
   `quality_metrics.py`，并用现成 9 条面料样本回填 `baseline.csv` 该列，M3 才能验收。
   当前该列来自 `ab_bench.metrics_fabric` 的旧口径。

---

## 6. 红线遵守情况

- 未改 `gen_api.py` 请求体；未新增否定句；未把引擎数值参数写进 prompt。
- 未动 `ab_bench.py` 的 14 列契约；未回退 `_color_render_pass` 的 `(|dL|-3)/6`；
  未移除 `_min_area`；`c1_strength` 保持 0 且开关保留。
- 未引入 numpy/Pillow 之外依赖；无 <2σ 结论；基线标注为当前 HEAD 重算（见 §5 风险）。
