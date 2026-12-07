# seam 噪声底 σ 固定（2026-12-04）

> 零生图额度。接 followup §5 第 1 条「固定 seam 新判据：低通/小 band + ≥3 组重复噪声底，写回 SIGMA/v1_compare.py」。
> 数据：`reports/seam_sigma_pooled_20261204.json`；归因依据：`reports/seam-sigma-analysis.md`。

## 1. 为什么现在能固定

seam 从上线起就**没有 σ**，regression.md 因此写「下降方向不利但无 σ 口径，
不触发强制回退，列为风险待决」。此前只有 f01 一组 4 张的 provisional σ（n=1，
不能当门槛）。本轮把可用的重复成片凑到 **4 组**（f01/f06/c06/c07，共 13 张），
满足 ≥3 组要求，按自由度加权 pooled ddof=1 得正式 σ。

| 组 | 重复数 | 来源 |
|---|---:|---|
| f01 | 4 | `reports/samples/f01/final{,_rep1,_rep2,_rep3}.png` |
| f06 | 3 | `reports/f06_repeat3/final_{1,2,3}.png` |
| c06 | 3 | `reports/samples/c06/final_rep{1,2,3}.png` |
| c07 | 3 | `reports/samples/c07/final_rep{1,2,3}.png` |

## 2. 三口径 σ（df=9）

| 口径 | 定义 | pooled σ | 2σ | 用途 |
|---|---|---:|---:|---|
| `old` | ab_bench 外环梯度/内环梯度 | **0.0441** | 0.0882 | CSV `seam_continuity` 列，诊断 |
| `b8` | 16-bin 梯度方向相关，band=8 raw | **0.0456** | 0.0912 | 验收可选口径 |
| `lp12` | σ=2px 低通 + band=12 | **0.0462** | 0.0925 | **主验收口径** |

逐组 σ（`seam_sigma_pooled_20261204.json`）：

| 组 | old | b8 | lp12 |
|---|---:|---:|---:|
| f01 (n=4) | 0.0577 | 0.0670 | 0.0644 |
| f06 (n=3) | 0.0079 | 0.0221 | 0.0207 |
| c06 (n=3) | 0.0607 | 0.0378 | 0.0526 |
| c07 (n=3) | 0.0046 | 0.0265 | 0.0141 |
| **pooled (df=9)** | **0.0441** | **0.0456** | **0.0462** |

组内离散度差异大（f06/c07 远小于 f01/c06），说明噪声底与样本本身纹理强度相关，
用 pooled 而非单组最大值是合理的折中；df=9 仍偏小，属**正式但仍可增补**的门槛。

## 3. 口径归属（关键，不可互换）

- `reports/v1_compare.py` 的 `SIGMA["seam_continuity"]=0.0441` —— CSV 该列由
  `ab_bench.metrics_fabric` 算，是**旧口径**，只能配旧 σ。
- `reports/paired_stats.py` 的 `SIGMA_MEAS`：`seam=0.0441` / `seam_b8=0.0456` /
  `seam_b12lp=0.0462`。
- `quality_metrics.seam_continuity_lp`（σ=2px 低通 + band=12）是**验收口径**；
  raw band≥12 量到的是 W2 凹凸高频改变梯度方向分布，不是边界断层，只作诊断。

⚠️ `paired_stats.judge()` 用配对差分 bootstrap CI + 符号检验，**不读 `SIGMA_MEAS`**。
`SIGMA_MEAS` 只作与主判定互相印证的测量噪声记录。把单样本 2σ 拿去卡 n 组中位数
正是该脚本要纠正的错误做法（见 `reports/verdict-20261204.md`）。

## 4. 固定后的判定变化（结论不反转）

`v1_compare.py`（旧口径，逐组诊断工具）：

| 数据 | 固定前 | 固定后 |
|---|---|---|
| baseline.csv / final.csv（fabric n=3） | 无σ口径 | 噪声内 Δ=-0.0183，2σ=0.0882 |
| baseline_regen / final_regen（fabric n=9） | 无σ口径 | **退化** Δ=-0.1114 超 2σ=0.0882 🔴 |

`paired_stats.py`（主判定，配对口径，n=9）：

| 指标 | 固定前 | 固定后 |
|---|---|---|
| seam 旧口径 | 退化 | 退化（CI 不含 0，p=0.0391） |
| seam b8 | 噪声内 | 噪声内 |
| seam b12lp（验收口径） | 噪声内 | 噪声内（CI 跨 0） |

**判读**：旧口径超 2σ 退化，但按验收口径（lp12）配对判定仍在噪声内，且归因报告
证明旧口径降幅是高频纹理效应。因此**维持不回退**，SEAM 从「无 σ 不可判」升级为
「旧口径可判退化、验收口径噪声内、按验收口径不回退」。这是口径明确化，不是反转。

## 5. 验证

- 新增 `tests/test_seam_sigma.py`：14 项断言（σ 写回值、4 组来源、df、三口径不串线、
  f01 复算一致、judge() 不读 SIGMA_MEAS、验收口径声明），**ALL PASS**。
- 全量回归见下节。`v1_compare.py`、`paired_stats.py` 均可正常运行并产出报告。

## 6. 遗留

1. df=9 偏小；后续每积累一组重复成片应重算 pooled σ（脚本逻辑已固化在
   `tests/test_seam_sigma.py` 的复算路径）。
2. seam 旧口径退化虽不触发回退，但 `fabric_tight_ring` 等开关的 seam A/B
   （`reports/seam_ab.csv`）已有数据，可据新 σ 重新判读是否值得调参。
3. 本轮只固定 σ，不改任何 `fabric_*` 开关默认值。
