# 端点探活：漏画仍在（2026-12-04 10:38，1 次生成）

样本 `f06`，同 prompt、同 mask、同 swatch、同底图，只跑 1 张判断是否恢复。

## 0. 结论

**端点没有恢复**：漏画率 **44.5%**（判定阈值 20%，12-03 正常时 <1%）。
按约定**暂停 P0 的 9 组基线**，另外 8 张没有消耗。

## 1. 探活数据

| 指标 | 本次 10:38 | 12-03 正常 | 12-04 10:00–10:19（4 次） |
|---|---:|---:|---:|
| 漏画率（选区内 diff<10） | **44.5%** | <1% | 54%–61% |
| AI 原片彩度中位 | 4.6 | ~25 | ~2.7 |
| 成片选区 RGB | 167,124,96 | 138,100,78 | 202,198,193（修复前） |
| 成片彩度中位 | 25.0 | 27 | 9.6 |
| 补齐占比（服务端日志） | 36% | — | 60% |
| PBR 模式 | additive（新默认） | replace | — |
| fine / coarse / seam_lp | 5.53 / 1.78 / 0.867 | — | — |

注意两点：

1. 这次是**部分漏画**（36%），不是 12-04 上午那种「整片没画」（60%）。所以
   `coverage_fill_neutral` 的「AI 未上色」自检**没有触发**（ok 区有 64% 是真皮革），
   走的是普通 diff 判据 —— 这是设计预期，不是失效。
2. 成片 167,124,96 比历史 138,100,78 明显偏浅。这批数据是「AI 画了 55% + 平铺补 36%」
   的混合产物，**不能当基线用**，也再次印证 9 组基线现在跑没意义。

## 2. 本地侧已排除

| 假设 | 检验 | 结论 |
|---|---|---|
| prompt 被改 | `prompt.txt` vs `probe_prompt_replace.txt` 逐字节 diff 为空 | 排除 |
| 送图/尺寸变了 | 三份 AI 原片均为 1800×2400 | 排除 |
| 底图 / mask / swatch 换了 | `ab_c1.rebuild_groups` 每次从落盘重建，同一份 | 排除 |
| 本地代码引起 | 端点返回的 `image_raw` 本身就漏画（补齐之后才补上） | 排除 |
| 额度/并发 | 单实例串行提交，HTTP 200，耗时 100s（正常区间） | 排除 |

## 3. 上游侧能拿到什么（都是零成本 GET）

| 项 | 结果 |
|---|---|
| 服务标识 | `Flow2API-TokenDynamic`，描述为「OpenAI-compatible API for Google Flow (token_server + fsproxy fallback)」 |
| 接口面 | 只有 `/`、`/generate_image`、`/generate_image/{tail}`，三个端口（18080/18083/18086）openapi 完全相同 |
| 统计/状态端点 | 无；`/` 只返回 `{"message":"Hello World — app_token_dynamic"}` |
| 请求字段 | `contents`、`generationConfig{responseModalities,imageConfig{aspectRatio,imageSize}}`、`count`、`model_name`(默认 BELUGA)、`generate_type` |
| 本机已 pin | `model_name=NARWHAL`、`imageSize=2K`、`aspectRatio` 由底图算 |

**关键结构**：包装器的设计是「**Flow 主路径 → Gemini 兜底**」。两条路的响应形状不同
（`data.image_base64` vs `candidates[].content.parts[].inlineData`），而 Gemini 原生
路径对「只在 mask 内改动」这类约束明显更弱 —— 这与观察到的「只换它认得出的那几块」
高度吻合。

现有代码把两种形状合并解包了（`_narwhal_extract` 都接），所以**过去看不出用了哪条路**。

## 4. 本轮新增（零额度）：把上游路径记下来

`gen_api._narwhal_extract_ex()` 返回 `(base64, 路径标签)`，标签取值 `flow` /
`gemini` / `flat:<key>` / `none`，并写进生成 meta 的 `upstream_path`、
`raw_keys`。`server.py` 每次生成打一行：

```
  [上游] flow|gemini @ http://192.168.2.210:1808x（第 1 次尝试，100s，keys=[...]）
```

**下一次生成就能判定是不是走了 Gemini 兜底**，不必再猜。已验证四种响应形状
的打标全部正确。

## 5. 建议

| 优先级 | 事项 | 成本 |
|---|---|---|
| P3-a | 向端点维护方确认：10:00 前后是否换过 token / 账号 / 兜底策略（Flow token 过期会整体转 Gemini 兜底） | 沟通 |
| P3-b | 下次任意生成时看 `[上游]` 一行；若是 `gemini`，则漏画属预期外行为退化，需上游修 | 0 |
| P3-c | 若上游短期修不好：在 `_fill_uncovered` 前面加一道「AI 几乎没画 ⇒ 直接整组平铺 + 走材质物理」的快路径，把 80 秒里 AI 的这部分白跑掉（省时间，不改画质） | 纯代码 |
| P0 | 9 组面料基线 —— **待端点恢复后再跑**（跑前用 `reports/probe_endpoint.py` 复查一次，1 张） | 9 张 |

## 6. 产物

- `reports/probe_endpoint.py`（探活脚本，含判据与阈值）
- `reports/endpoint_probe.csv`（历次探活记录）
- `reports/samples/f06/probe_raw_check.png`、`probe_final_check.png`
- `reports/_up_openapi.json`（上游接口快照，排查用）
