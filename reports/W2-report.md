# W2 · 面料链路与凹凸质感强化接线报告

日期：2026-12-03　范围：按用户选择「代码全接线 + 静态验证」（M3 端到端 2σ 留作下一步）
依赖：W1 已完成（M1 完整准出）。HEAD 仍为 `eed2c52`，本轮只改 `server.py`（`render_local.py` 虽在 files_owned 内，但 W2 全部接线点都在 server 侧调用现成函数，无需修改）。

## 0. 开工前必做事

| 项 | 结论 |
|---|---|
| 面料 prompt 现状 | f01 单组 12026 / f04 两组 16385 字符（落盘快照 `reports/samples/fXX/prompt.txt`）；n_images 36~54（旧采集口径） |
| 端点截断行为 | `gen_api.py` 客户端无截断；`gen_requests.log` 里 16385 字符请求均返回 OK，无 413/token 报错。是否「静默忽略尾部内容」无法从日志判断，需对照成片（耗额度），如实标注为**待端到端确认** |
| `coverage_fill_min=0.005` | 现网已是 0.005，按任务卡不重复改 |
| seam_continuity 基线 | G1 已回填（baseline.csv 面料 seam 中位 0.544），M3 可判两项 |

## 1. 七步落地

| 步 | 内容 | 落点 |
|---|---|---|
| 1 | TARGET 预烘焙 AO/height | 新增 `_w2_bake_anchor()`；锚点生成后按材质分档（荔枝纹 16/0.25、网眼飞织 14/0.60、其它 12/0.35）调 `target_preview.bake_fabric_relief()`，只在 gm 内写 L。不改 `render_replace` 默认行为 |
| 2 | 放开 `_pbr_texture_pass` + 微纹理回注 | auto 从「仅 fur」扩到带 height 的编织/网眼/飞织/荔枝纹/压纹皮革；`_texture_fidelity_pass` 跳过名单 `("leather","suede","fur","patent")`→`("suede","fur","patent")`，荔枝纹用 `sig=4.5/mix=0.30` 本组专用参数回注 |
| 3 | 掩膜收紧 + 挖洞 + 断崖 | 面料 radius 用 `ring_width_for(size,"fabric")`（2~3px）；送图 `two_tier_mask`；`carve_protected(lace\|trim, grow=2)`（面料按组名跳过 lace/trim 自身组）；`_fade_color_ring(smooth_zero_tail=True)` |
| 4 | 分批 + 统一后处理 | `fabric_batch` 开关接 `_w1_batch_plan`，`plan_batches(max_per_batch=2)` + 12 张守门 + Figure 重排；`batch_serial=True` 按 `sorted_by_depth` 记录顺序。现网后处理顺序已与任务卡一致（织纹→结构→锐度→护栏→漏画→PBR→材质物理→冻结+绒毛），无需改 |
| 5 | 未识别区强制 crop_regen | 新增 `_w2_crop_regen()`：force / 漏画率>0.15 / `judge_fabric(ok=False)`（baseline=detail 1.218, seam 0.544）三触发；传 `min_period=motif_period`；`crop_regen.paste_back` 精准回贴。插在材质物理后、收口冻结前 |
| 6 | 施工单清理 + Prompt 瘦身 | `WEIGHT_DIRECT_PROMPT` 5824→1195；删 `THINGS TO AVOID` 全部否定句；施工单删 scale/ox/oy/rot/opacity/bright 数值文本，只留 motif count（across/down）；fig_lines 多段→一行；material_block 按剩余预算截断到句末 |
| 7 | 实验项默认关挂接 | `fabric_anchor`（stamp_anchor 绿十字）/ `fabric_curv_guide`（curvature_guide 并入锚点亮度，不新增 Figure）/ `fabric_union`（同料同 scale/rot 合并候选诊断），三项 `_w1(..., default=False)` |

## 2. Prompt 瘦身实测

| 项 | 压缩前 | 压缩后 |
|---|---|---|
| 主模板 `WEIGHT_DIRECT_PROMPT` | 5824 | **1195** |
| f01 完整 prompt（1 组） | 12026 | 结构上界 ~1400 |
| f04 完整 prompt（2 组） | 16385 | 结构上界 ~1605（含施工单上界） |
| 否定句（avoid/do not/never） | 大量 | 0 |
| 2 组 / 3 组 ≤2500 | 否 | **是**（`tests/test_g2_wiring.py` 验证） |

材质物理段保留按剩余预算截断（`fabric_prompt_budget` 默认 2500），预算内原样保留。

## 3. 回退开关

| 开关 | 默认 | 位置 |
|---|---|---|
| `fabric_bake_relief` | True | 锚点预烘焙 |
| `fabric_pbr_auto_relief` | True | PBR auto 扩展 |
| `fabric_batch` | True | 分批守门 |
| `fabric_smooth_boundary` | True | 断崖修复 |
| `fabric_crop_regen` | True | 局部重绘 |
| `fabric_tight_ring` | True | 2~3px 环 + 挖洞 + 双层掩膜 |
| `fabric_texture_relief` | True | 跳过名单收紧 + 荔枝纹回注 |
| `fabric_anchor` / `fabric_curv_guide` / `fabric_union` | False | 实验项 |
| `batch_serial` | 缺省 False | 深度序串行诊断 |
| `fabric_prompt_budget` | 2500 | prompt 预算 |

全部通过 `_w1(req, key)` 统一读取（显式 False 关闭，缺省按默认）。

## 4. 静态验收（用户选择范围）

- 全量编译 OK（server / color_render / structure_expand / render_local / ab_bench / color_target / 五个 G1~G5 模块）
- G0~G6 七份单测全部 exit 0；新增 `tests/test_g2_wiring.py` 全部通过（prompt 预算、否定句、W1 三红线、W2 开关、数值安全）
- `ab_bench --selftest` 30/30
- 三条 W1 红线守恒：`c1_strength=0`、明度 `(|dL|-3)/6`、`_min_area` 均未动
- 服务重启后 8770 单实例、health 200、面料自检 31 条合格、color_preview 烟测 ok=true

## 5. 未做 / 风险（如实标注）

1. **M3 端到端 2σ 未跑**（用户选择范围）。命令：
   `python ab_bench.py --page fabric --baseline reports/baseline.csv --out reports/after_fabric.csv`
   判据：detail / seam_continuity 中位改善 ≥2σ 或至少不退化；色系 `after_color.csv` 零退化。
2. **真并行未实现**：第 4 步目前是「分批计划 + 超 12 张淘汰可选参考图 + Figure 重排」，多批仍按单次生成。批间 `ThreadPoolExecutor` + `merge_hard` 拼整图属高风险重构，静态验证覆盖不了，留到端到端阶段。
3. **`fabric_union` 真合并未实现**：只做候选诊断，不改 groups 结构（合并会重排 Figure 编号）。
4. **端点截断存疑**：16385 字符请求返回 OK 但无法排除静默忽略尾部，瘦身本身已消除该风险，但历史成片是否曾受影响需端到端对照。
5. **`render_local.py` 未改**：任务卡 files_owned 含它，但本轮接线点全在 server 侧调用其现成函数，无改动需要。

## 6. 交付物

- `server.py`（W2 全部接线，单文件）
- `tests/test_g2_wiring.py`（新增静态验收）
- 本报告 `reports/W2-report.md`

下一步：M3 端到端（重放面料成片 + ab_bench 对比），或 V1 全局回归。
