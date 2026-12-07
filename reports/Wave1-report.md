# Wave 1 验收报告（G1~G5 五个纯函数模块）

日期：2026-12-03
HEAD：`eed2c52`（与 G0 基线同一 HEAD，未改生产代码）
状态：**5 个模块全部完成，单测全过，M1 的模块侧条件达标**

---

## 0. 决策门 M1 核对

| 条件 | 要求 | 实测 | 结论 |
|---|---|---|---|
| 5 份 `test_g*.py` | 全 exit 0 | G1 27/27、G2 23/23、G3 9/9、G4 13/13、G5 16/16 | ✅ |
| ΔE2000 权威向量 | 34/34，误差 <1e-4 | **34/34**，max_err=4.95e-05 | ✅ |
| `scale_ratio` 接入 `ab_bench.py` | 无报错、自动生效 | `_scale_ratio` 已绑定，面料 3 点回填 1.47/1.20/3.46 | ✅ |
| 零 import server/Flask | 五个模块均无 | 仅 docstring 提及，无实际 import | ✅ |
| 禁 scipy/skimage/cv2 | 无 | 五个模块仅 numpy + Pillow | ✅ |
| 生产文件零改动 | server/color_render/color_target/render_local/structure_expand/gen_api | `git status` 均未修改 | ✅ |
| 编译 | 全 OK | `py_compile` 8 个文件全过 | ✅ |
| 单实例 | 1 个 LISTENING | 8770 仅 PID 22424 一个 LISTENING | ✅ |

> G6（彩度归位空转诊断）是 Wave 1 的第六张**只读**任务卡，不属于"五个模块"，已完成。
> 根因：`correct()` 只按彩度比值等比缩放 `a/b`，不旋转色相；目标近灰时 `k` 被强制为 1。
> 产出 `reports/chroma-diagnosis.md`（根因 + 证据 + 可执行补丁规格）与
> `tests/test_g6_chroma.py`（默认复现模式 exit 0；`G6_EXPECT_FIXED=1` 为修复验收模式）。
> **M1 完整准出达标。**

---

## 1. 五个模块

| 模块 | 文件 | 单测 | 关键实现 |
|---|---|---|---|
| G1 判据库 | `quality_metrics.py` | `tests/test_g1_metrics.py` 27/27 | Sharma 34 向量；`core=mask>=200`；`residual_rate` 用 ΔE>10 面积占比，旧口径另存 `residual_legacy`；16-bin 梯度直方图 `seam_continuity`；积分图内接方形 + FFT 主峰 `scale_ratio`；相对基线判定 + 绝对模式标记 |
| G2 掩膜 | `mask_ops.py` | `tests/test_g2_mask.py` 23/23 | 双层掩膜 `{0,96,255}`；`carve_protected` 保护带置 0；多选区切缝交集 0；Sobel 边缘引导羽化；`local_edge_snap` 带面积比/IoU 护栏；`merge_hard` mask 外逐像素守恒 |
| G3 分批 | `batch_planner.py` | `tests/test_g3_batch.py` 9/9 | 可分离方形膨胀建邻接图 + 带容量 DSATUR；批内交集 0、批长 ≤2；`sorted_by_depth` 有效 z 升序/否则面积降序 |
| G4 目标预览 | `target_preview.py` | `tests/test_g4_target.py` 13/13 | PCA 主轴/径向 `gradient_field`；Lab 只改 L 的 `bake_fabric_relief` 与 `seam_lock_overlay`（mask 外逐像素守恒）；`curvature_guide`/`stamp_anchor` 实验工具 |
| G5 裁剪重绘 | `crop_regen.py` | `tests/test_g5_crop.py` 16/16 | `plan_crop` 按选区长边、force 抬边距到 0.28、按宽高比选画幅；mask 用 NEAREST 保 `{0,96,255}`；`paste_back` 走 G2 `merge_hard`，框外与 base 逐像素相等 |

---

## 2. 与 G0 基线的衔接

- `baseline.csv` 已刷新：`scale_ratio` 列对 3 个面料样本生效（f01-g1=1.4705、f02-g1=1.2031、f03-g1=3.459）。
  刷新前后**其余 13 列零差异**（逐字段比对 30 行），未引入口径漂移，仍与 `eed2c52` 同一 HEAD。
- 色系 `seam_continuity` 列仍空（G1 契约中该指标仅面料用）；面料该列现为 `ab_bench` 的旧梯度比口径，
  与 G1 的 16-bin 直方图口径不同。若 M3 要用 G1 口径验收，需另跑回填脚本并在报告中注明口径切换。
- `ab_bench.py --selftest` 仍是 30/30（G0 标尺的 14 列契约未动）；34/34 在 `quality_metrics.py`
  自检与 `test_g1_metrics.py` 中验证。

---

## 3. 下一步

1. ~~**G6**：只读诊断 `strength_color` 空转，产出 `reports/chroma-diagnosis.md` + 补丁规格。~~ **已完成**。
2. **Wave 2 W1**：色系链路接线。开工前三条件不变——`c1_strength=0`、不回退 `(|dL|-3)/6`、不移除 `_min_area`。彩度补丁按 `chroma-diagnosis.md` §5 落地，带 `color_chroma_fix` 开关。
3. **Wave 3 W2**：面料链路接线，含 prompt 从 16385 压到 ≤2500（最大工作量）。
4. **Wave 4 V1**：全量 30 组回归 + 4 大痛点目检（真实样本优先，合成仅补充）。
