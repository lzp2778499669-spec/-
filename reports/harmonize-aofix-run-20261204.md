# AO 修复后重跑融合 + 判据验证（2026-12-04 15:00–，续接交接报告 §8.11 / §12）

> 交接报告最后要求：**必须重跑一次融合（4 张）**，才能给 AO 归一化修复后的新结论。
> 本轮按该要求执行，并把同轮可做的两项零额度验证一并收口：`l_cap` 开/关、
> 「画了但画错色」第二判据。原始交接结论见 `新建文件夹/交接报告-全量-20261204.md` §8.11。

## 0. 一句话结论

1. **4 张融合全部成功**，`l_cap=0` 下新链路相对现网终片 3 胜 1 负（lab20 口径），
   **f03 仍是唯一败组**——AO 修复救了 precomp，但没救融合阶段。
2. `l_cap` **不是 no-op，也不是之前说的"只在旧参照下有用"**：同输入开/关下
   f06 lab20 +6.7pp、dE_p90 −6.29，f01 +1.2pp，f03/f08 各 −0.4/−0.5pp；
   收益集中而非全局。单次融合方差大，暂不建议改默认值，需重复验证。
3. **f03 复现了「画了但画错色」**：本轮 raw 铺料 1.1%（lab20 3.1%），但逐像素
   `changed_frac=54.7%`、`dE00_p90=17.28`，与 f08 真没画（37.0% / 6.12）可分；
   已给出可执行阈值（见 §4），**不建议在 raw 上叠平铺补丁**。
4. 现网 W2 PBR 端到端 A/B 在新链路上重验：**叠加式仍优于替换式**（coarse +0.360 vs −0.703），
   默认开保持不变；但旧 A/B 脚本的 replace 臂因默认值转正而失效，已修（见 §5）。

## 1. 执行前置

| 项 | 结果 |
|---|---|
| Python / 依赖 | Python 3.11.9、numpy 2.4.6、Pillow 13.0.0 |
| 测试 | `tests/test_*.py` **14 份全 PASS**；`ab_bench.py --selftest` **30/30** |
| 内网端点 | 18080/18083/18086 均可达（GET 返回 405，POST 正常） |
| 服务 | 本机 `127.0.0.1:8770` 单实例，health 200，`narwhal` / `local_pbr_ok=true` |
| precomp 一致性 | 新生成的 `f01_precomp.png` 与 AO 修复版 `f01_precomp_aofix.png` **逐像素相同**（maxdiff=0） |

命令：

```bash
python reports/verify_harmonize_ab.py --ids f01 f03 f06 f08 \
  --out-dir reports/harmonize_ab_aofix_run
python reports/verify_harmonize_ab.py --ids f01 f03 f06 f08 \
  --out-dir reports/harmonize_ab_aofix_run/_post_lcap8 --post-only --l-cap 8.0
python reports/harmonize_aofix_eval_20261204.py
```

融合日志：`reports/_run_harmonize_aofix.log`（4/4 成功，耗时 116/54/161/69 s，零失败）；
`l_cap` 对照日志：`reports/_run_aofix_lcap8.log`。

## 2. 新链路结果（主判据 `paint_lab20`，既离开原色又 dE00<20）

| 样本 | 现网 old_final | 新 precomp | 新 harm_raw | **新 v2 (l_cap=0)** | 差 vs 现网 |
|---|---:|---:|---:|---:|---:|
| f01 | 37.0% | 89.1% | 88.9% | **85.5%** | **+48.5** |
| f03 | 30.1% | 59.5% | 3.1% | **9.7%** | **−20.4** |
| f06 | 78.4% | 94.4% | 87.1% | **86.7%** | **+8.3** |
| f08 | 56.1% | 69.7% | 80.8% | **64.2%** | **+7.6** |

dE_p90：f01 33.38→**20.37**、f03 71.19→**58.25**、f06 26.70→**22.90**、f08 27.56→**26.32**。
双尺度 fine/coarse（v2）：f01 0.726/0.966、f03 1.271/1.129、f06 2.526/1.504、f08 2.279/1.092。

**目检（`reports/harmonize_ab_aofix_run/review_f0*.png`）**：

- f01：棕色荔枝纹铺满、未见粉橘；包边的白色装饰条与缝线保留，明显优于 old_final 的灰褐拼色。
- f03：precomp 是干净灰白网布；Harm V2 变成偏深灰网布，但**网眼结构清晰**，
  完全不是 old_final 的豹纹/迷彩废片。lab20 的 −20.4pp 主要罚的是亮度（L=52.7 vs 目标 84.6），
  不是纹理错；**指标与目检在此指向不同，不能只看 lab20 判 f03 更差**。
- f06：荔枝纹与中底分模线保留，Harm V2 与 old_final 接近但明暗更稳。
- f08：方形绗缝在 precomp/Harm V2 中可见，旧链路是斑驳块；coarse 1.092 > 旧 1.019。

## 3. `l_cap` 开/关（同一批 harm_raw / precomp）

| 样本 | lab20 (0 → 8) | dE_p90 (0 → 8) | L_med (0 → 8) | pink (0 → 8) | fine (0 → 8) |
|---|---:|---:|---:|---:|---:|
| f01 | 85.5% → **86.7%** | 20.37 → **19.54** | 36.9 → 36.4 | 5.8% → **5.3%** | 0.726 → 0.723 |
| f03 | **9.7%** → 9.3% | 58.25 → 58.73 | 52.7 → 50.3 | 0.5% → 0.5% | 1.271 → 1.368 |
| f06 | 86.7% → **93.4%** | 22.90 → **16.61** | 42.6 → 40.1 | 12.8% → **8.4%** | 2.526 → 2.811 |
| f08 | **64.2%** → 63.7% | 26.32 → 26.63 | 58.5 → 58.2 | 12.3% → 11.8% | 2.279 → 2.311 |

- 交接报告 §8.11 的预测「AO 修好后 `l_cap` 大概率 no-op」**不成立**：f06 收益明确。
- 但收益不全局（f03/f08 微负），且历史记录显示单次融合 dE 可跨轮波动数点（f06 11.43↔15.93）。
- 当前 `verify_harmonize_ab.py` 的 `--l-cap` 默认仍是 0；**保持默认不变**，等重复观测再定。

## 4. 「画了但画错色」第二判据（零额度）

脚本 `reports/paint_change_probe_20261204.py`，结果 `reports/paint-change-probe/change.csv`/`.md`。
判据**不比对目标色**，只用 raw 相对 base 的变化量：

| 组 | 铺料(paint_ab) | changed_frac | dE00_med | dE00_p90 | hf_change | lf_change | 判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| f03-g1 | 1.0% | **54.7%** | 4.38 | **17.28** | 6.46 | 2.84 | 画错色 |
| f08-g1 | 0.0% | 37.0% | 3.30 | **6.12** | 2.80 | 0.71 | 真没画 |
| f05-g1 | 10.9% | 41.3% | 2.32 | 13.06 | 3.69 | 2.76 | 保留结构（铺料>5%，不进此判据） |

建议阈值（只有 f03/f08 一对正负例，标为初值）：

```text
铺料 < 5% 且 changed_frac < 0.45 且 dE00_p90 < 10  → 真没画，允许平铺补齐
铺料 < 5% 且 changed_frac > 0.50 且 dE00_p90 >= 12 → 画了但画错色，
    禁止在 raw 上叠白补丁；改用重发或本地预合成（方案 A）
```

关键教训：两组的**中位 RGB 几乎等于 base**（f03 128,127,109 vs 127,129,110；
f08 217,206,193 vs 214,206,190），必须看逐像素 p90 / 变化面积，不能只比中位色。
本轮融合 f03 再次复现（raw ab 铺料 1.1%、lab20 3.1%），说明这不是一次偶然。

## 5. 修复后链路上的 PBR 端到端重验

重跑 `reports/relief_e2e_ab.py f06`（2 张），旧数据备份在 `reports/_pbr_e2e_backup_20261204/`。
**先抓到一个脚本坑**：`fabric_relief_additive` 已默认 True，而旧脚本的 replace 臂只传 `{}`，
导致第一轮两臂的 `albedo_mode` 都是 `additive`（`reports/_run_relief_e2e_aofix.log` 中可见）。
已把 CONFIGS 改为两臂都显式传值，补跑真实 replace（`_run_relief_e2e_aofix_replace.log`）。

| 配置（显式传值） | d_fine | d_coarse | seam_lp | albedo_mode |
|---|---:|---:|---:|---|
| replace（`false`） | +2.803 | **−0.703** | 0.899 | replace |
| additive（`true`） | **+3.001** | **+0.360** | 0.859 | additive |

**结论**：修复后链路上"叠加式保结构、替换式拿结构换颗粒"仍然成立，
coarse 差 1.06（远大于旧口径噪声），支持 `fabric_relief_additive=True` 默认值。
seam_lp 仍是替换式略高（+0.040），与历史同向，仍按 §3 的归因视为纹理改变梯度直方图，不是断边。
两臂各 1 张，只能作为方向证据；若要严格量化需重复观测。

> 这轮同时证明：`_as_mask` bool / AO 归一化的修复**没有推翻** PBR 公式结论，
> 但旧的 `relief_e2e_ab.py` 脚本在开关转正后失效——以后所有 A/B 脚本必须**两臂都显式传开关值**。

## 6. 产物索引

| 内容 | 路径 |
|---|---|
| 4 组融合产物 + 四格目检 | `reports/harmonize_ab_aofix_run/`（`summary.md/.csv`、`review_f0*.png`） |
| 同输入 l_cap 对照 | `reports/harmonize_ab_aofix_run/_post_lcap8/` |
| 多口径复评 | `reports/harmonize-aofix-eval/eval.md` / `eval.csv` |
| 画错色判据 | `reports/paint-change-probe/change.md` / `change.csv` |
| 日志 | `reports/_run_harmonize_aofix.log`、`reports/_run_aofix_lcap8.log`、`reports/_run_relief_e2e_aofix*.log` |
| PBR 新 A/B 数据 | `reports/relief_e2e_ab.csv`（旧数据备份在 `reports/_pbr_e2e_backup_20261204/`） |
