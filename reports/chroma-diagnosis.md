# G6 · 彩度归位空转诊断报告

日期：2026-12-03
HEAD：`eed2c52` · **只读诊断，未改任何生产代码，零生图额度**
验收测试：`python tests/test_g6_chroma.py` → exit 0（当前根因复现模式）

---

## 0. 结论（一句话）

`correct()` 的「色度归位」**只按彩度比值等比缩放 `a/b`，完全不旋转色相**。
所以 `strength_color` 从 0.71 调到 1.0 时：色相染错的样本（彩度比≈1）权重乘在恒≈1 的
`scale` 上，近灰目标则被 `c_cd > 0.8` 分支强制 `k=1` —— 两种情况下 `a/b` 都不动，
指标自然纹丝不动。**不是调用侧没传参，也不是结果被 `clip` 吃掉或没写回 RGB。**

---

## 1. 排除项（先把三种猜测钉死）

| 猜测 | 判定 | 证据 |
|---|---|---|
| ① 调用侧没传 `strength_color` | **排除** | `server.py:2853` `wc = clip((de-6)/20, 0, 1)`；`server.py:2878` 写入 `items`；`sweep_correct.py` 也是直接把 `wc` 传进 `correct()` |
| ② 结果被后续 `blend`/`clip` 吃掉 | **排除** | `correct()` 内 `region = out[cy0:cy1,cx0:cx1]` 是视图，`out` 在 `lab2rgb(out)` 前写回；对照实验 B 三档输出显著不同 |
| ③ 只调了 a/b 没合成回 RGB | **排除** | 对照实验 B：`a/b` 均值随 wc 从 7.90 → 10.77 → 14.08，已完整回写为 RGB |

**真正的情形是任务卡里的 ①：`wc` 乘在一个恒等于 1 的量上。**

---

## 2. 根因（代码级）

`color_render.py:533-549`：

```python
c_ai = mean(hypot(a, b))          # 成片彩度
c_cd = mean(hypot(ca, cb))        # 色卡彩度
k = clip(c_cd/max(c_ai,1.5), 0.75, 2.6) if c_cd > 0.8 else 1.0
scale = min(C*k, c_cap) / C       # 每个像素的彩度缩放比
na = a * (1 + (scale-1) * alpha * wc)
nb = b * (1 + (scale-1) * alpha * wc)
```

三个致命分支：

1. **色相错、彩度对**（`c_ai ≈ c_cd`）：`k ≈ 1` → `scale ≈ 1` → `na=a, nb=b`，
   无论 `wc` 是 0.71 还是 1.0 都不动。代码注释写"不旋转色相 —— 渐变选区平均色相
   没有意义"，于是把**色相修复这件事整个删掉了**。
2. **目标近灰**（`c_cd <= 0.8`）：`k` 被强制为 1.0，连去饱和都不做。
   真实样本里色相差最大的 8 条**全部**是黑/白/灰目标（c05/c06-g1/c12-g2/c14-g2/
   c16-g1/c18-g1/syn-ue-02/syn-ue-03）。
3. **成片近灰**（`c_ai < 1.5`）：分母被钳到 1.5，且 `C≈0` 时 `scale` 走 `where` 的
   默认分支恒为 1.0，完全空转。

---

## 3. 最小复现证据（128×128 纯色，只开 wc）

| 场景 | 成片 (a,b) | 目标 (a,b) | wc=0 | wc=0.5 | wc=1.0 |
|---|---|---|---|---|---|
| A 同彩度异色相 | (+8,+12) | (-8,-12) | hueErr **179.1°** | **178.2°** | **178.2°** |
| B 异彩度同色相 | (+4,+6) | (-8,-12) | C=7.90 | C=10.77 | C=**14.08** |
| C 灰成片 | (0,0) | (-8,-12) | C=0.715 | C=0.715 | C=0.715 |

场景 B 证明写回通路完全正常；A/C 证明空转只发生在"色相错"和"近灰"两类。

## 4. 真实样本离线重放（320px，只开 wc，dE76）

| 样本 | 色相误差 | wc=0 → wc=1 dE76 | 变化 |
|---|---:|---:|---:|
| c14-g2 | 157° | 18.39 → 18.38 | +0.01 |
| c16-g1 | 78° | 10.52 → 10.53 | **-0.02（反向）** |
| c05 | 42° | 11.64 → 11.46 | +0.17 |
| c12-g2 | 68° | 6.81 → 6.51 | +0.30 |

对照 c07-g1（色相本来就准，5.6°）：13.72 → 12.99（+0.73）。
**染错色的样本反而是改善最小的**，与 `sweep_correct.csv` 的 12 组扫描完全一致。
全部远小于 2σ 门槛（dE_p90 = 4.78）。

---

## 5. 补丁规格（交 W1 落地）

### 5.1 改动位置

`color_render.py:533-549`，`if wc > 0:` 块内部。新增 `color_chroma_fix: bool = True`
开关：关闭时**逐字保留当前代码**，便于 A/B。

### 5.2 PATCH-1：修近灰强制空转

```python
# 原：k = clip(c_cd/max(c_ai,1.5), 0.75, 2.6) if c_cd > 0.8 else 1.0
# 新：目标近灰时允许去饱和，下限放宽到 0.35
k = float(np.clip(c_cd / max(c_ai, 1.5), 0.35, 2.6))
```

### 5.3 PATCH-2：保彩度色相旋转（核心）

在 `mix = alpha[..., 0] * wc` 之后、`na/nb` 计算之前插入：

```python
if c_ai >= 2.0 and c_cd >= 2.0:
    ma, mb = float(a[stat].mean()), float(b[stat].mean())
    mca, mcb = float(ca[stat].mean()), float(cb[stat].mean())
    dth = float((np.arctan2(mcb, mca) - np.arctan2(mb, ma) + np.pi)
                % (2 * np.pi) - np.pi)
    dth = float(np.clip(dth, -np.pi / 2, np.pi / 2))   # 单次最多转 90°
    if abs(dth) > np.radians(10.0):                   # 10° 死区，别动噪声
        th = dth * mix                                # 按 alpha*wc 插值
        cs, sn = np.cos(th), np.sin(th)
        ra, rb = a * cs - b * sn, a * sn + b * cs
        C2 = np.hypot(ra, rb)
        sc2 = np.where(C2 > 1e-3,
                       np.minimum(C2 * k, c_cap) / np.maximum(C2, 1e-3), 1.0)
        na, nb = ra * (1 + (sc2 - 1) * mix), rb * (1 + (sc2 - 1) * mix)
    else:
        na = a * (1 + (scale - 1) * mix)
        nb = b * (1 + (scale - 1) * mix)
else:
    na = a * (1 + (scale - 1) * mix)
    nb = b * (1 + (scale - 1) * mix)
```

**为什么用旋转而不是平移 `a/b`**：渐变选区（紫→金）两端色相不同，平移会把两端压到
同一色相、渐变塌掉；整组旋同一个角度则保留两端相对色相结构，只是整体转过去。

### 5.4 三道护栏（不可删）

1. `c_ai >= 2.0 and c_cd >= 2.0` —— 近灰色相无定义，不旋转；
2. `dth` 限幅 ±90° —— c14-g2 差 157°，一次转 90° 已足够大幅改善，避免翻转；
3. `|dth| > 10°` 死区 + `mix = alpha*wc` —— 边缘羽化、小幅噪声不动。

### 5.5 验收方式

```bash
G6_EXPECT_FIXED=1 python tests/test_g6_chroma.py
```

修复后应看到：场景 A `hueErr` 从 179° 降到 <10° 且随 wc 单调下降；
场景 C 彩度随 wc 上升；真实样本至少 2 条 dE76 改善 >3。

---

## 6. 预期与风险（给 M2 的诚实提示）

1. **修好≠全量中位数过 2σ**。27 条色系样本里色相明显染错的只有 4~8 条，
   中位数由多数"色相本来就准"的样本决定。补丁主要改善 `color_multi_seam` /
   近灰目标这类**分面**，M2 若仍用全量中位数判读，很可能写成"无变化"。
   建议 M2 同时按 tag 分面出数，并把这一点写进结论。
2. **渐变目检必须做**。旋转对紫→金渐变的风险不能靠指标排除；V1 目检要专门看
   c13-g1 / c20-g1 这类多色渐变选区。
3. **server 侧 `wc` 阈值漏检**：`wc = clip((de-6)/20,0,1)`，dE<6 的样本 wc=0，
   即使色相错也不会进入 `correct()`。这是调用侧阈值问题，不在 G6 补丁范围，
   W1 接线时观察是否需要单独处理（不要顺手改，避免破坏已通过的明度修正）。
4. **多组 `stat` 排除逻辑**：`correct()` 会用更大组掩膜排除统计像素，旋转角度
   取自 `stat` 区域；多选区重叠样本（c12/c13/c14/c15/c20）需在 W1 A/B 中确认
   不会把一组的色相转到另一组上。
5. 本诊断只用 dE76 做快速口径；正式验收仍以 `ab_bench` 的 CIEDE2000 为准。

---

## 7. 本轮产出

- `tests/test_g6_chroma.py`（默认复现模式 + `G6_EXPECT_FIXED=1` 修复验收模式）
- `reports/chroma-diagnosis.md`（本文件）

未改：`color_render.py` / `server.py` / `structure_expand.py` / 任何生产文件。
