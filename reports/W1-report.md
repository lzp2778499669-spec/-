# W1 · 色系链路与未识别选区接线报告

日期：2026-12-03
范围：**代码全接线 + 静态验证**（用户选定；不耗生图额度）
HEAD 基线：`eed2c52`；接线在生产文件上工作树修改，未提交

---

## 0. 结论

W1 十步全部落地，9 个回退开关齐全；三条红线未破；`prompt` 峰值 2354 ≤ 2500；
G0~G6 七份单测全 exit 0；服务重启后单实例、健康检查 200、色系预览烟测 200。
**M2 的 2σ 端到端对比未做**（按用户选定范围，需重放约 27 组色系成片），见 §4。

---

## 1. 十步落点

| # | 项 | 落点 | 开关 |
|---|---|---|---|
| 1 | 未识别手绘局部吸附 | `server.py:_structure_align` gaps 分支调 `mask_ops.local_edge_snap`，打标 `_unrecognized_region`；`_shoe_foreground_mask` 裁剪阶段对该标记组跳过 | `snap_unrecognized` |
| 2 | 渐变场接入 | `server.py:_w1_gradient_card` → `target_preview.gradient_field`，在 `_color_anchor_with_ring` 生成锚点前重铺色卡；`recolor + c1_grade` 主路径不动 | `color_pca_gradient` |
| 3 | 彩度归位修复 | `color_render.correct()` 按 G6 补丁 §5：保彩度色相旋转（±90° 限幅、10° 死区、k 下限 0.35）；旧行为 `color_chroma_fix=False` 保留 | `color_chroma_fix` |
| 4 | 收紧外扩环 / 切缝 / 保护区 | `radius` 改 `mask_ops.ring_width_for`（12~28→4~8）；`partition_adjacent_masks` 多组互斥；`fetch_material_masks` 的 lace\|trim 对非本类组 `carve_protected`；送图 mask 用 `two_tier_mask{0,96,255}` | `color_tight_ring` |
| 5 | 分批计划 + 图数守门 | `server.py:_w1_batch_plan` 调 `batch_planner.plan_batches` + `sorted_by_depth`；>12 张时淘汰可省略参考图并重排 Figure 编号，保住 target/card/mask 三件套 | `color_batch` |
| 6 | 25% 断崖修复 | `_fade_color_ring` 新增 `smooth_zero_tail`，最外 `min(3,max(2,ring_px//3))` 圈余弦衰减到 0 | `color_smooth_boundary` |
| 7 | 半透明残影补全 | `_color_fill_uncovered` 增 ΔE 条件：`ΔE(out,base)<ΔE(out,target)` 计入 untouched；`color_fill_min` 默认 0.02→0.005（与面料 `coverage_fill_min` 对齐） | `color_ghost_fill` |
| 8 | 色系交界贴合 | `_structure_relation_pass` 加 `_allow_color_seam` 放行（面料默认路径不变）；`target_preview.seam_lock_overlay` 回注 1px 边界暗缝 | `color_seam_fit` |
| 9 | 失败重试 + 裁剪重绘 | `server.py:_w1_crop_regen`：`judge_color(baseline=...)` + 漏画率>0.15 → `plan_crop` → 局部重生成 → `paste_back`；`_unrecognized_region` 走 force | `color_crop_regen` |
| 10 | prompt 精简 | `COLOR_DIRECT_PROMPT` 5763→1765 字符、删除全部否定句；`_color_build_order` 去掉重复物理长段 | 常驻 |

`_w1(req, key)` 统一读开关：模块不可用时全部自动关闭（回到接线前行为）。

---

## 2. 三条红线核查

| 红线 | 状态 |
|---|---|
| `c1_strength` 保持 0 | ✅ server.py:6212 `c1_strength = 0.0` |
| 不回退明度死区修正 `(|dL|-3)/6` | ✅ server.py:3002 原样；旧公式仍在 `_WL_LEGACY` 开关下 |
| 不移除 `_min_area` 面积保护 | ✅ server.py:2964 `max(512, W*H*0.002)` |

面料分支：`_structure_relation_pass` 的 `not color_mode` 路径、`_texture_fidelity_pass` 等默认行为未改；
`color_render.correct()` 的 `color_chroma_fix` 默认 False（只有色系 `_color_render_pass` 显式传开关）。

---

## 3. 静态验收结果

| 项 | 结果 |
|---|---|
| 全量 py_compile | server / ab_bench / color_target / color_render / quality_metrics / mask_ops / batch_planner / target_preview / crop_regen / structure_expand 全 OK |
| G0~G6 单测 | 7/7 exit 0（g0/g2/g3/g5/g6 报"全部通过"，g1/g4 无失败输出） |
| ab_bench --selftest | 30/30 通过 |
| ΔE2000 权威向量 | 34/34（test_g1，max_err 4.95e-05） |
| prompt 峰值（3 组） | **2354 ≤ 2500** ✅（主模板 1765 + 3×77 fig_lines + 358 hard_lock） |
| 否定句 | 主模板 0 处（avoid/don't/never 全清） |
| 服务 | 重启后 8770 单实例 PID 42644；health HTTP 200；三端口全通 |
| 色系预览烟测 | `/api/color_preview` HTTP 200、ok=true、image=true（不耗额度） |
| G6 修复开关生效 | `color_chroma_fix=True` 三档 hueErr 179°→134°→90°（限幅规格内）；默认 False 原复现模式全过 |

---

## 4. 未做 / 交接给下一阶段

1. **M2 端到端验收未跑**（用户选定"静态验证"范围）。需重放约 27 组色系成片：
   ```bash
   python reports/sample_matrix.py --only c0 c1 c2 ...   # 重生成色系成片
   python ab_bench.py --page color --baseline reports/baseline.csv --out reports/after_color.csv
   ```
   判据：`residual` 或 `dE_p90` 中位改善 ≥2σ（0.060 / 4.78），另一项退化 <2σ；
   `detail` 不低于基线；`n_images≤12`、`prompt_chars≤2500`；面料 5 组零退化。
2. **第 5 步的真并行未实现**：当前实现是"分批计划 + 图数守门 + Figure 编号重排"，
   多批仍按单次生成（超 12 张时淘汰可选参考图压到红线内）。批间 `ThreadPoolExecutor`
   并行 + 统一 `merge_hard` 后处理属高风险重构，需在端到端阶段做并单独验证跨批接缝。
3. **彩度修复的角度限幅**：G6 补丁用 ±90° 限幅（避免渐变翻转），实测最大只能把 179°
   色相差降到 90°。若 M2 要求更彻底，需评估放宽限幅的多组目检风险。
4. 3 个可选开关未在静态验证中逐项跑 A/B（`color_pca_gradient` / `color_ghost_fill` /
   `color_batch` 的真并行部分）。

---

## 5. 本轮改文件

- `server.py`：W1 模块导入 + `_w1()` + 十步接线（含 4 个新辅助函数）
- `color_render.py`：`correct()` 内 G6 彩度补丁（`color_chroma_fix` 开关）
- `reports/W1-report.md`：本报告

未改：`structure_expand.py`（吸附逻辑落在 server 的 `_structure_align`，避免改结构模块）、
`ab_bench.py`（仅 G0 挂钩）、`color_target.py`、`reports/baseline.csv`（M2 前不动基线）。
