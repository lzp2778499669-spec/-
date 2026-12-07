# V1 · 全局回归与 4 大痛点专项验收报告（Wave 4）

日期：2026-12-03　范围：按用户既定「静态验证优先」路线，本轮完成 **M4 的离线准出部分**；
真跑生图部分（全量 30 组回归 + 4 类目检）**未执行**，入口与判定口径见 §3。
依赖：W1（M1 准出）、W2（M2 静态准出）已完成。本轮只新增 `tests/test_v1_regression.py`
与本报告，未修改任何生产代码。

---

## 1. 共用代码防退化核查（任务卡 V1 步骤 2）— 全部通过

离线脚本：`tests/test_v1_regression.py`，零生图额度，6 组 16 项断言全过。

| # | 核查项 | 方法 | 结果 |
|---|--------|------|------|
| 1 | `_fade_color_ring(smooth_zero_tail=False)` 与改前逐像素一致 | 默认调用 vs 显式 False 逐像素比对；再与 True 对比证明修复生效且未污染默认 | OK |
| 2 | `_hard_freeze_outside` 选区外与 `base` `np.array_equal` | 64×64 mock，选区外逐像素相等、选区内确被改写 | OK |
| 3 | `_restore_occluders` 鞋带/遮挡回贴正常 | 遮挡核心逐像素 == base；无 occl 原样返回 | OK |
| 4 | `render_replace()` 默认抹平行为未变 | 源码签名：texture_mode=`median`、texture_blur=`None`→`max(2.5, short/90)`、mirror=`False` | OK |
| 5 | `_color_render_pass` 明度公式仍为 `(|dL|-3)/6` | 新式存在、`(|dL|-10)/22` 仅在 `_WL_LEGACY` 分支、`COLOR_WL_LEGACY` 默认 0 | OK |
| 6 | 回退开关清单 | `fabric_anchor`/`fabric_curv_guide`/`fabric_union` 默认关；`color_chroma_fix`/`color_fill`/`fabric_smooth_boundary` 有读取点 | OK |

**三条 W1 红线复核**：`c1_strength=0`（`C1_DEFAULT=0.0`）、明度 `(|dL|-3)/6`、`_min_area`
均守恒（`test_g2_wiring.py` 已覆盖，本轮全量回归再次通过）。

## 2. 全量测试套件回归

9 个测试文件全部 PASS：

```
test_g0_bench.py      PASS    test_g1_metrics.py    PASS
test_g2_mask.py       PASS    test_g2_wiring.py     PASS
test_g3_batch.py      PASS    test_g4_target.py     PASS
test_g5_crop.py       PASS    test_g6_chroma.py     PASS
test_v1_regression.py PASS
```

服务单实例确认：`GET /api/gen/health` → 200，配置 `narwhal`，质量 `2k`，
`local_pbr_ok=true`，端点 18080/18083/18086 全通。旧后台进程（日志停在 16:55–16:56）
为主动 `taskkill` 的实例，其失败通知非新问题。

## 3. 真跑部分（用户放行额度后已执行，2026-12-03）

> 本节初稿写于放行前。用户随后选择「直接全量 V1」，以下步骤**已全部执行**，
> 结果见 `reports/regression.md`（执行摘要）与 `reports/visual_review.md`（目检）。
> 24 个基础 id 重生成（38.4 分钟、零失败）、ab_bench 出 `final.csv`、2σ 判定、
> 4 类目检、端到端冒烟均完成。关键结论：M3 面料 detail 超 2σ 改善但 seam 两口径同向下降；
> M2 色系四项指标全在噪声内、未达 2σ。

以下为当时的执行入口（保留备查）：

### 3.1 全量 30 组回归（M4 主门槛）

```bash
PY=/c/Users/LINZHANPENG/AppData/Local/Programs/Python/Python311/python
$PY ab_bench.py --page all --baseline reports/baseline.csv --out reports/final.csv
```

产出 14 列 `baseline / after / delta` 对比表。判定：任一核心指标相对基线退化
**≥ 2σ**（σ 口径见总纲 §0.5：residual 0.030 / dE_p90 2.39 / dL 1.68）即标红，
关闭对应开关复测确认恢复；变化量 < 2σ 一律记「噪声内不可判定」，不得写成改善/退化。

### 3.2 4 大痛点目检（每类 ≥ 4 组，不得只用合成样本）

- 编织/皮革凹凸：起伏、叠层阴影、颗粒清晰且无过锐噪点；
- 漏画与轮廓：边角无残影，外缘无 25% 硬阶梯；
- 未识别手绘：边缘贴合、2K 重绘无补丁感；
- 色系多选区交界：无串色/白边，缝线压边保留。

`reports/samples.json` 现含 44 组（36 真实 + 8 合成），4 类 tag 计数：
fabric_relief 10 / color_multi_seam 11 / uncovered_edge 4 / unrecognized_manual 4。
`uncovered_edge` 与 `unrecognized_manual` 各 4 组，**刚好达到 ≥4 下限**，若目检剔除非合成
样本后不足 4 组，按总纲 M0 备注标「样本不足」。

### 3.3 端到端冒烟

前端选区 → 生图 → 后处理 → 返回无 500，墙钟无异常飙升；确认只有 1 个服务实例
（当前已确认 health 200、单实例）。

## 4. 结论与状态（更新：全量 V1 已完成）

- **已完成**：M0（G0 基线重测与打标）、M1（W1 完整准出）、W2 静态准出、
  V1 离线防退化核查、**V1 全量真跑回归 + 2σ 判定 + 4 类目检 + 端到端冒烟**。
- **判定结论**：M3 面料部分达成（detail/residual 超 2σ 改善，seam 两口径同向下降）；
  M2 色系四项全在噪声内、**未达 2σ**；M4 有条件通过。详见 `reports/regression.md`。
- **仍未执行**：真并行 `ThreadPoolExecutor` 与 `fabric_union` 真合并（高风险重构）、
  端点超长 prompt 静默截断的严格确认（3 组 2608 字符实测返回 OK）。
- **风险保留**：`c01–c05` 未重生成（已剔除主判定）；痛点③专用 tag 全合成、样本不足；
  seam 无 σ 口径；面料 `seam_continuity` 旧梯度比口径与新口径同向下降。
- **禁止带病上线**：seam 下降无 σ 不可判定、不触发强制回退，但列为待决风险，
  建议 A/B 复测 `fabric_tight_ring`/`fabric_smooth_boundary` 后再上线。
