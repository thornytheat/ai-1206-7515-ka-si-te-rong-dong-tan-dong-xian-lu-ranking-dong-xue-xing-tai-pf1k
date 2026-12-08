# 喀斯特溶洞探洞线路精排与洞穴形态打散及水位重排引擎设计文档

## 1. 项目定位与核心目标
- 应用领域：AI/ML - 搜索与推荐
- 工程定位：纯 Python 3.11 标准库实现的溶洞探险线路精排与动态重排引擎，集成水文特征稳健归约、批不变性精排、形态配额打散、暗河涨水半开窗口拦截及 SQLite WAL 版本持久化。
- 目标场景：洞穴探险领队与喀斯特地质调查队在制定下洞计划时，输入队伍 SRT 技能、防水等级、成员数量及计划入洞时刻，系统从本地溶洞线路库中输出洞穴形态均衡打散且严格避开地下河涨水时段的探洞终排单。

## 2. 系统模块划分与调用入口
| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `caver_pref_prep` | 解析领队原始文本与结构化请求，归一全角/BOM/单位并校验 SRT/防水/人数 | `POST /api/v1/prep/parse` | `src/caving_karst_rank/caver_pref_prep/service.py` | `tests/test_caver_pref_prep.py` |
| `siphon_welford_norm` | 单趟 Welford 水文特征均值/方差拟合与锁定推理期单样本归一化 | `POST /api/v1/hydro/normalize` | `src/caving_karst_rank/siphon_welford_norm/service.py` | `tests/test_siphon_welford_norm.py` |
| `passage_match_ranker` | 平移稳定 LogSumExp/Softmax 评分、温度校准、自由能 OOD 拒判与批不变推理 | `POST /api/v1/rank/score` | `src/caving_karst_rank/passage_match_ranker/service.py` | `tests/test_passage_match_ranker.py` |
| `morph_div_mix` | 竖井/暗河水洞/旱洞廊道滑动窗口打散与 Hamilton 最大余额法配额分配 | `POST /api/v1/mix/allocate` | `src/caving_karst_rank/morph_div_mix/service.py` | `tests/test_morph_div_mix.py` |
| `flood_surge_rerank` | 暗河涨水 UTC 半开区间 `[start, end)` 剔除、重叠窗口校验与时效避险重排 | `POST /api/v1/rerank` / `CLI rerank` | `src/caving_karst_rank/flood_surge_rerank/service.py` | `tests/test_flood_surge_rerank.py` |
| `karst_policy_vault` | SQLite WAL 事务乐观锁发布/回滚形态配额与涨水策略，更新 `config_hash` 并失效缓存 | `POST /api/v1/policy/publish` / `CLI policy` | `src/caving_karst_rank/karst_policy_vault/service.py` | `tests/test_karst_policy_vault.py` |
| `route_sheet_dispatch` | 在途精排结果按当前有效策略逐洞复核裁定沿用范围，单事务签发幂等、可查回的路线单并与台账共用放行依据 | `POST /api/v1/route-sheets/issue` / `GET /api/v1/route-sheets` / `CLI dispatch` | `src/caving_karst_rank/route_sheet_dispatch/service.py` | `tests/test_route_sheet_dispatch.py` |
| `cavern_rank_journal` | 记录 SHA-256 哈希链排序审计流水，支持防篡改校验与原子 JSON 导出 | `GET /api/v1/journal/entries` / `POST /api/v1/journal/export` | `src/caving_karst_rank/cavern_rank_journal/service.py` | `tests/test_cavern_rank_journal.py` |
| `karst_ranking_eval` | 计算离线 NDCG@k、MRR、Recall@k、形态 ILD 与 ECE，安全隔离空集/全负桶 | `POST /api/v1/eval/run` / `CLI eval` | `src/caving_karst_rank/karst_ranking_eval/service.py` | `tests/test_karst_ranking_eval.py` |

## 3. 关键边界条件与防错设计
| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 暗河涨水窗起止端点与跨时区输入 | 闭区间双计边界或 `+08:00` 与 `Z` 时区混用导致误放行或误拦截 | 统一转换至 UTC 秒级时间戳，采用半开区间 `[start, end)` 判断入洞时刻并检测区间重叠冲突 | `src/caving_karst_rank/flood_surge_rerank/service.py` | `tests/test_flood_surge_rerank.py::TestFloodSurgeRerank::test_half_open_utc_window_and_overlap` |
| 溶洞形态目标名额按比例分摊非整除 | 各自四舍五入后总配额偏离目标席位总数 | 基于 `Decimal` 计算配额下界与余数，执行 Hamilton 最大余额法补齐并断言总和守恒 | `src/caving_karst_rank/morph_div_mix/service.py` | `tests/test_morph_div_mix.py::TestMorphDivMix::test_hamilton_quota_exact_conservation` |
| 策略并发发布或回滚携带陈旧版本号 | 后到请求无条件覆盖最新生效的形态配额与涨水规程 | SQLite WAL `BEGIN IMMEDIATE` 事务内校验 `expected_version == active_version`，失配拒绝并报错 | `src/caving_karst_rank/karst_wal_db.py` | `tests/test_karst_policy_vault.py::TestKarstPolicyVault::test_stale_version_rejected_and_cache_invalidated` |
| 极端温度缩放或异常打分 logits 达 `±500` | 直接计算 `exp(x)` 溢出引发 `OverflowError`、`inf` 或 `NaN` | 减去最大 logit 偏移量后再指数求和，并与 50 位 `Decimal` 高精度参考对账 | `src/caving_karst_rank/passage_match_ranker/service.py` | `tests/test_passage_match_ranker.py::TestPassageMatchRanker::test_shifted_logsumexp_softmax_extreme_logits` |
| 喀斯特海拔/基线水压达 `1e5` 且特征全常数 | 朴素二阶矩公式相消产生负方差或零方差除零得 `NaN` | 采用单趟 Welford 在线算法更新均值与 `M2`，并在 `sqrt(var + eps)` 内部加入稳定项 `eps` | `src/caving_karst_rank/siphon_welford_norm/service.py` | `tests/test_siphon_welford_norm.py::TestSiphonWelfordNorm::test_large_offset_and_constant_feature_stability` |
| 异常/极端水文洞道触发高置信误放行 | 未校准分数对分布外探洞环境输出虚高概率 | 温度缩放校准降低 ECE，结合 Helmholtz 自由能阈值对分布外候选标记拒判 | `src/caving_karst_rank/passage_match_ranker/service.py` | `tests/test_passage_match_ranker.py::TestPassageMatchRanker::test_temperature_calibration_and_ood_rejection` |
| 单条请求与补齐批次混排结果漂移 | 动态 Padding 参与归约污染有效溶洞特征与排序分 | 推理期锁定全局水文统计量并沿打分层逐位透传有效 `mask`，补齐槽位彻底隔离 | `src/caving_karst_rank/passage_match_ranker/service.py` | `tests/test_passage_match_ranker.py::TestPassageMatchRanker::test_batch_invariance_single_vs_padded_batch8` |
| 策略换版或回滚后下游继续命中旧缓存 | 新涨水缓冲时间或形态上限已生效，排序或日志却返回旧结果 | 策略发布/回滚即时生成新 `config_hash` 并同步清空评分、涨水重排与日志模块缓存 | `src/caving_karst_rank/karst_policy_vault/service.py` | `tests/test_karst_policy_vault.py::TestKarstPolicyVault::test_publish_rollback_invalidates_downstream_caches` |
| 策略换版期间部分简报仍在计算，全量重排拖累原名单仍适用的队伍，照发又可能放行新近禁入洞道 | 无条件重排造成延迟与名单抖动，或无条件照发把当前策略已禁入的洞道交给领队 | 由 `route_sheet_dispatch` 按当前有效策略对在途名单逐洞复核硬性安全闸（涨水/全局禁入窗、候选目录），全部可放行则 `FULL_CARRY_OVER` 保留原顺序原分值，任一禁入则 `FULL_RERANK_REQUIRED` 全量重排后才签发 | `src/caving_karst_rank/route_sheet_dispatch/service.py` | `tests/test_route_sheet_dispatch.py::TestRouteSheetDispatch::test_in_flight_carries_over_with_original_order_and_scores_when_still_releasable` 与 `::test_newly_banned_cave_forces_full_rerun_and_never_leaks_into_sheet` |
| 策略并发切换瞬间签发路线单 | 路线单记录的放行依据与台账、当前有效策略不一致，新旧策略混用 | 在单个 `BEGIN IMMEDIATE` 事务内读取事务时刻的活动策略版本并同事务写路线单与哈希链台账；捕获依据与计算依据不一致时抛 `STALE_POLICY_VERSION` 并在服务层按新策略重试 | `src/caving_karst_rank/karst_wal_db.py` | `tests/test_route_sheet_dispatch.py::TestRouteSheetDispatch::test_concurrent_policy_switch_retries_onto_new_basis` 与 `::test_parallel_retries_of_same_application_issue_once` |
| 同一张申请单网络重试或用户重复提交 | 重复签发路线单、重复写台账，领队拿到互相矛盾的多张单 | `karst_route_sheets.request_id` 唯一约束 + 签发前查重，重试返回原单并标记 `idempotent_replay`，不新增台账行 | `src/caving_karst_rank/karst_wal_db.py` | `tests/test_route_sheet_dispatch.py::TestRouteSheetDispatch::test_retry_same_application_does_not_reissue` |
| 策略回滚后历史路线单需要查回 | 回滚覆盖历史决策，原顺序、分值与放行依据无法追溯 | 路线单为不可变记录，独立保存 `schedule`/`brief`/`release_basis`，回滚只切活动版本不改写已签发单，仍可按原顺序、分值、依据查回 | `src/caving_karst_rank/route_sheet_dispatch/service.py` | `tests/test_route_sheet_dispatch.py::TestRouteSheetDispatch::test_rollback_keeps_issued_sheet_lookup_with_original_order_scores_basis` |

## 4. 核心一致性与工程不变式
- **版本单调与传播一致性**：`karst_policy_versions` 版本号严格单调递增，每次发布或回滚生成确定性 SHA-256 `config_hash`，并触发 `passage_match_ranker`、`flood_surge_rerank` 与 `cavern_rank_journal` 的缓存清除，确保新旧策略绝不混用。
- **配额守恒与形态打散不变式**：形态配额分配严格满足 `sum(allocated_slots.values()) == requested_slots`，任意相邻窗口 `W` 内同形态溶洞不超过窗口上限。
- **批不变性与数值精度不变式**：`batch=1` 逐条推理与包含无效填充槽位的 `batch=8` 拼批推理在所有有效候选上分差 `< 1e-6`；`±500` 极端 Logits 相对 50 位 `Decimal` 参考值误差 `< 1e-6`。
- **审计链与不可写路径退化不变式**：日志表每条记录满足 `prev_hash[n] == entry_hash[n-1]`；当持久化路径父目录为只读阻塞文件时，存储层自动退化至内存 WAL 或临时兜底库并返回明确退化状态码。
- **路线单签发一致性与幂等不变式**：路线单与对应哈希链台账行在同一 `BEGIN IMMEDIATE` 事务写入，二者 `config_hash` 必须等于事务时刻的活动策略哈希；每个 `request_id` 至多存在一张路线单，重试返回原单（`idempotent_replay=true`）且不新增台账行；在途沿用为 `FULL_CARRY_OVER` 时路线单顺序与分值必须与在途结果逐位一致，为 `FULL_RERANK_REQUIRED` 时禁入洞道不得出现在新单中。
- **回滚可查回不变式**：策略发布/回滚只追加单调版本并切换活动指针，永不改写或删除 `karst_route_sheets` 行；任意历史路线单在回滚后仍按其保存的原顺序、原分值与原 `release_basis` 查回。

## 5. 当前范围与运行边界
- 纯 Python 3.11 标准库离线自足运行，不依赖第三方数值包、外网权重或外部数据库服务。
- 当前单机 SQLite WAL 并发控制面向单节点部署，不涵盖跨机房分布式共识协议。
