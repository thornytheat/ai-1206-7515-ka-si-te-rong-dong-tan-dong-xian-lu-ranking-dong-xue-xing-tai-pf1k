# 喀斯特溶洞探洞线路精排引擎技术规格 (`SPEC`)

## 1. 数据契约与量纲定义

### 1.1 领队偏好输入 (`ExpeditionBrief`)
- `brief_id`: 非空字符串，唯一请求标识。
- `srt_level`: 整数 `0..4`，对应 `L0`（平路观光）、`L1`（基础单绳）、`L2`（常规竖井换锁）、`L3`（复杂过节点与绳索救援）、`L4`（深竖井高难度探险）。
- `waterproof_grade`: 整数 `0..8`，映射自 `IPX0..IPX8` 或文字描述（`dry`=2, `splash`=4, `wade`=6, `siphon_dive`=8）。
- `preferred_morphologies`: 归一化后的形态元组，元素限定于 `{"shaft", "stream", "dry_gallery"}`。
- `headcount`: 整数，范围 `[1, 24]`，解析缺失时退化默认值 `4` 并记录 `FALLBACK_HEADCOUNT`。
- `max_vertical_m`: 浮点米数，`ft` 自动乘以 `0.3048` 换算为米。
- `target_entry_utc`: ISO-8601 字符串统一规约为 UTC `YYYY-MM-DDTHH:MM:SSZ`。

### 1.2 水文特征向量 (`HydroVector`)
包含 5 个实数通道：
1. `flow_m3_s`: 地下河流量（`m³/s`）。
2. `siphon_level_cm`: 虹吸段基线水位（`cm`，山区高原台站常含 `1e5` 级气压/高程折算基准）。
3. `turbidity_ntu`: 浑浊度（`NTU`）。
4. `drip_rate_l_min`: 顶板渗滴水速率（`L/min`）。
5. `water_temp_c`: 水温（`°C`）。

### 1.3 候选线路特征与掩码布局 (`BatchScoreInput`)
- 批推理支持变长候选列表，统一对齐至内部槽位数组 `candidates[B][N]` 与有效掩码 `valid_mask[B][N]`（`1` 为真实溶洞， `0` 为填充占位槽位）。
- 所有归一化、Logits 计算、Softmax 与自由能计算仅在 `valid_mask[b][i] == 1` 的元素上生效；`valid_mask[b][i] == 0` 的输出概率严格为 `0.0`，评分严格为 `-inf` 隔离值并在最终序列化阶段剔除。

## 2. 核心数学公式与数值容限

### 2.1 单趟 Welford 在线标准化
对每个通道 $c$，按样本序号 $k = 1, \dots, n$ 更新：
$$
\delta_k = x_k - \mu_{k-1}, \quad \mu_k = \mu_{k-1} + \frac{\delta_k}{k}, \quad \delta_{k}' = x_k - \mu_k, \quad M_{2,k} = M_{2,k-1} + \delta_k \delta_{k}'
$$
总体方差 $\sigma^2 = \max(0, M_{2,n} / n)$，标准差 $\sigma_{\varepsilon} = \sqrt{\sigma^2 + \varepsilon}$（默认 $\varepsilon = 10^{-8}$），标准化值：
$$
z = \operatorname{clip}\left(\frac{x - \mu}{\sigma_{\varepsilon}}, -8.0, 8.0\right)
$$
即使输入包含 $10^5$ 级常数基准偏置或全常数零方差列，均无负方差或除零错误。

### 2.2 平移稳定 LogSumExp / Softmax 与自由能 OOD 拒判
给定有效通道 logits $\{l_i\}$ 与温度 $T > 0$，缩放后 $s_i = l_i / T$，取 $m = \max_i s_i$：
$$
\operatorname{LogSumExp}(s) = m + \ln \sum_i \exp(s_i - m), \quad p_i = \frac{\exp(s_i - m)}{\sum_j \exp(s_j - m)}
$$
相对 50 位 `Decimal` 高精度参考实现，绝对误差容限 `atol < 1e-6`（含 `±500` 极端输入）。
Helmholtz 自由能定义为：
$$
E_{\text{free}}(l) = -T \cdot \operatorname{LogSumExp}(l / T)
$$
当 $E_{\text{free}} > \tau_{\text{ood}}$ 或单通道标准化异常范数 $\|z\|_2 > \tau_{\text{hydro}}$ 时，候选线路标记 `OOD_REJECTED` 并从有效排序池剔除。

### 2.3 Hamilton 最大余额配额分配
对形态 $k \in \{\text{shaft}, \text{stream}, \text{dry\_gallery}\}$ 给定目标名额 $Q$ 与 `Decimal` 权重 $w_k$：
- 理论配额 $q_k = Q \cdot \frac{w_k}{\sum_j w_j}$，先取整数部分并受 $[l_k, u_k]$ 上下界钳制；
- 剩余名额 $R = Q - \sum_k a_k$ 按小数余数降序逐一分配，确保 $\sum_k a_k = Q$ 精确守恒。

### 2.4 地下河涨水半开区间判定
任意涨水预警窗表示为 UTC 半开区间 $[t_{\text{start}}, t_{\text{end}})$：若入洞评估时刻 $t_{\text{eval}}$ 满足 $t_{\text{start}} \le t_{\text{eval}} < t_{\text{end}}$，则判定命中涨水禁入；若两张预警窗满足 $\max(s_1, s_2) < \min(e_1, e_2)$，上报冲突码 `OVERLAP_FLOOD_WINDOW`。

### 2.5 离线评测三态安全语义
- `OK`: `relevant_count > 0` 且 `candidate_count > 0`，正常输出 `NDCG@k`、`MRR`、`Recall@k`、`ILD`。
- `EMPTY_RELEVANT`: 查询无相关标准线路，指标返回 `0.0` 并独立计入 `empty_relevant_count`，不拉低有效查询均值。
- `ALL_NEGATIVE`: 候选集全为负样本（或相关度全为 0），安全返回并计入 `all_negative_count`。
- `EMPTY_CANDIDATES`: 候选列表为空，计入 `empty_candidates_count`。

### 2.6 路线单签发与在途结果沿用裁定
- 路线单（`route_sheet`）为不可变签发文档，以申请单 `brief_id` 作为幂等键（`UNIQUE(request_id)`）：同一张申请单重试只返回已签发的原单并标注 `idempotent_replay=true`，绝不重复签发、不重复写台账。
- 签发在单个 `BEGIN IMMEDIATE` 事务内读取事务时刻仍有效的策略版本（`policy_version` + `config_hash`，即放行依据），并与哈希链台账行同事务写入，保证路线单与台账引用的放行依据严格一致；事务内捕获的依据与调度计算依据不一致时按 `STALE_POLICY_VERSION` 重试。
- 在途精排结果（携带其计算时的 `policy_version`/`config_hash`）按当前有效策略的硬性安全闸逐洞复核：
  - `FULL_CARRY_OVER`：在途名单全部仍可放行（无涨水/全局禁入窗命中、洞道仍在候选目录），保留原顺序与原分值直接沿用，避免可继续适用的队伍被全量重排拖住。
  - `FULL_RERANK_REQUIRED`：任一洞道被新近禁入或已移出目录，废弃在途结果并按当前有效策略全量重排后才签发，领队不会拿到当前策略禁止的洞道。
  - `FRESH_RANKING`：未提供在途结果，按当前有效策略全新精排签发。
- 策略回滚只切换当前有效版本，已签发路线单不可变，仍可按原顺序、原分值与原放行依据（`release_basis`）查回。

## 3. 退化状态码表
| 状态码 | 触发模块 | 说明 |
|---|---|---|
| `FALLBACK_HEADCOUNT` | `caver_pref_prep` | 领队简报缺少有效人数或超出范围时采用安全默认人数并标注 |
| `CONSTANT_HYDRO_CHANNEL` | `siphon_welford_norm` | 水文特征在拟合集方差为零，由 `eps` 稳定护航输出零偏置 |
| `OOD_HYDRO_REJECTED` | `passage_match_ranker` | 自由能或水文 Z-Score 范数超出安全域，拒绝高置信放行 |
| `OVERLAP_FLOOD_WINDOW` | `flood_surge_rerank` | 同一溶洞存在重叠的暗河涨水预警窗口 |
| `HAZARD_WINDOW_EXCLUDED` | `flood_surge_rerank` | 入洞时刻落入 `[start, end)` 半开涨水险窗而被剔除 |
| `STALE_POLICY_VERSION` | `karst_policy_vault` / `route_sheet_dispatch` | 提交的 `expected_version` 与当前有效版本不一致，或签发事务内放行依据发生并发漂移 |
| `WAL_DEGRADED_FALLBACK` | `karst_wal_db` | 主库路径不可写时自动切换至临时/内存兜底库 |
| `DUPLICATE_ROUTE_REQUEST` | `route_sheet_dispatch` | 同一申请单（`request_id`）已签发过路线单，重试走幂等返回而非重复签发 |
| `ROUTE_SHEET_NOT_FOUND` | `route_sheet_dispatch` | 按 `sheet_id`/`request_id` 查回时不存在对应路线单 |
| `EMPTY_SCHEDULE` / `EMPTY_BRIEF_ID` / `INVALID_CARRY_SCOPE` | `route_sheet_dispatch` | 签发输入为空名单、缺少申请标识或携带非法沿用范围 |
