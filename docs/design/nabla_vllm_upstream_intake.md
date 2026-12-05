# 上游 PR 吸收记录

本页记录 nabla-vllm 挑选 vLLM 和 SGLang 上游 PR 的结论：哪些移植后开了 PR，哪些在 H100 上验证后决定不取，哪些对照源码后确认已有、不触发或不适用。范围是 2026-12-01 起的每日扫描，更新至 2026-12-05。

每天增量查看 vLLM 和 SGLang 新合入的 PR、有更新的 open PR 和新关闭的 PR。每个候选走同一条路径：读上游 PR 的实际改动，对照 Nabla main 源码，需要时移植到 `codex/` 分支，在 H100 上复测，然后决定开或不开 PR。筛选范围是与 Qwen3.8-Flash-Next、DeepSeek-V4.1-Flash、NIXL P/D 和 SM90 kernel 相关的 PR；其他模型、Blackwell 专属 kernel 和非 NVIDIA 后端的 PR 不逐条记录。

本页只写决定和关键数字。开了 PR 的候选，完整命令、原始输出和 pytest 摘要在对应的 Nabla PR 正文里；没开 PR 的候选只有本页的数字。未注明仓库的 `#N` 指 vLLM PR，SGLang 的 PR 集中在「SGLang 交叉核对」一节。v0.1.0 集成时引入的来源 PR 见[下游 PR 集成](nabla_vllm_pr_integration.md)。

## 已移植并开出 PR

| 上游 PR | Nabla PR | 改动 | H100 结果 | 未测项与已知代价 |
| --- | --- | --- | --- | --- |
| vLLM [#70750](https://github.com/vllm-project/vllm/pull/70750)、[#70329](https://github.com/vllm-project/vllm/pull/70329)、[#69122](https://github.com/vllm-project/vllm/pull/69122) | [#15](https://github.com/zhangxin81/nabla-vllm/pull/15)（已合入） | HC up-projection 与 gate mix 在 M 不超过 16 时走 CuTe-DSL 小 M kernel，M 不小于 512 时走 Triton，其余保持 `F.linear`；combine-norm 提前触发 PDL；HC expand 由 `repeat` 改为 `torch.cat` | TP4 decode 的 ms/token：并发 1、4、8 分别降低约 6%、4%–7%、3%，并发 16 和 64 在噪声内。微基准 M=1–64 快 2.3–3.0 倍，与参考实现最大绝对误差不超过 0.0078 | greedy 输出 10 条里 5 条逐 token 一致，其余是近义词选择不同；prefill 在这台机器上无法下结论 |
| vLLM [#69882](https://github.com/vllm-project/vllm/pull/69882) | [#16](https://github.com/zhangxin81/nabla-vllm/pull/16)（已合入） | QSA KV cache spec 保留 `mrope_section` 和 `mrope_interleaved`，prefill 与 decode 使用同一布局 | 正确性修复。decode 与 prefill 持平，greedy 10/10 逐 token 一致 | 无 |
| vLLM [#70816](https://github.com/vllm-project/vllm/pull/70816)（上游已关闭，由 [#71242](https://github.com/vllm-project/vllm/pull/71242) 取代） | [#19](https://github.com/zhangxin81/nabla-vllm/pull/19)、[#22](https://github.com/zhangxin81/nabla-vllm/pull/22)（均已合入） | MTP 的投机 token 数 K 为 5–8 时，QSA raw-key ring 容量不能整除 attention block size，启动即断言。#22 按 #71242 把 ring 容量改为 `next_power_of_2(4+K)`，block size 不变 | 单卡、无权重：新测试在分支通过，在 main 失败 | 未用真实权重跑 K=5–8 的服务 |
| vLLM [#64621](https://github.com/vllm-project/vllm/pull/64621) | [#20](https://github.com/zhangxin81/nabla-vllm/pull/20)（已合入） | GDN prefill 在最长 query 段小于 3072 token 时走 FlashInfer regular 路径（`use_cp=False`）。上游按 batch 总 token 数判断，Nabla 改按最长段 | TP4 同进程 forward：路由改变的 8 个形状快 2.3%–11.6%，路由不变的对照形状持平。微基准 256–1024 token 快 3.3 倍，4096 token 起变慢 | H20 未测，阈值可能不同 |
| vLLM [#71075](https://github.com/vllm-project/vllm/pull/71075) | [#21](https://github.com/zhangxin81/nabla-vllm/pull/21)（已合入） | spec-prefix 连续的混合 batch 按前缀切片，让 decode 部分走 fused MTP kernel | TP4、MTP K=3、`vllm bench serve` ABAB：输出 tok/s 提高 6.43%、5.05%、3.15%，TPOT p50 降低 3.75%–6.69%，TTFT p50 降低 1.93%–7.00% | 并发 128 的 TPOT p99 升高 10.99%，原因未定位；未做 greedy 一致性和 lm_eval |
| vLLM [#71864](https://github.com/vllm-project/vllm/pull/71864) | [#24](https://github.com/zhangxin81/nabla-vllm/pull/24)（待合入） | Mamba `_cache_partial_tail_block` 在整块边界不再发布陈旧状态 | 单卡：新测试在分支 4 个通过，在 main 4 个失败。多轮回放中陈旧发布从 62 次降到 0，命中率从 58.3% 降到 52.7%，少掉的全是陈旧命中，重算 token 增加 13.4% | 未用真实权重跑端到端服务；H20 未测 |

## H100 验证后不开 PR

| 上游 PR | 想法 | H100 结果 | 不取的原因 | 保留分支 |
| --- | --- | --- | --- | --- |
| vLLM [#70349](https://github.com/vllm-project/vllm/pull/70349) | FP8 KV cache 下 QSA 的 Q 也用 FP8 | decode 持平，并发 16 为 −0.9%。GSM8K 从 0.7847 降到 0.7688，差 1.59 个百分点（McNemar p=0.199） | 没有性能收益，精度变化方向为负 | 无，分支已删除 |
| vLLM [#58449](https://github.com/vllm-project/vllm/pull/58449) | QSA draft metadata 在 CUDA graph 内原地刷新，不再每步重建 | MTP K=4：并发 1 和 4 的 decode 慢 1.3%，并发 8–64 在噪声内 | H100 上 GPU 和主机 CPU 都快，原地刷新比重建更贵 | 无，分支已删除 |
| vLLM [#71326](https://github.com/vllm-project/vllm/pull/71326)、[#71680](https://github.com/vllm-project/vllm/pull/71680) | Qwen3.8-Flash-Next 的自适应验证（adaptive verification） | 服务吞吐 −0.5% 和 +1.8%，落在 main 自身两臂 4.5% 和 6.7% 的波动内。离线 decode 并发 1 慢 33% 和 59% | H100 TP4 下每步不超过 640 token 的 MoE 受权重带宽限制，少验证 draft 并不缩短每步时间。上游 20%–29% 的收益来自 H200 TP4+EP | `codex/nabla-qwen38-av` |
| vLLM [#69626](https://github.com/vllm-project/vllm/pull/69626) | Mamba prefix cache 优先淘汰被取代的状态 | 命中率相同（60.20%–60.40%），preemption 为 0，CPU 回放逐项相同 | block size 1664 下，请求的最新缓存状态约每 2.2 轮才前进一次，LRU 本来就先淘汰会话内最老的状态。上游收益来自每会话约 64 轮的长 trace | `codex/nabla-mamba-deprioritize-superseded` |

## 对照源码后不移植

- **Nabla main 已有**：[#67634](https://github.com/vllm-project/vllm/pull/67634)（HC-SP 小 batch 回落）、[#67539](https://github.com/vllm-project/vllm/pull/67539)（Engram pool 走 NVLink/RDMA）、[#67680](https://github.com/vllm-project/vllm/pull/67680) 和 [#68227](https://github.com/vllm-project/vllm/pull/68227)（NIXL 兼容性检查）、[#69086](https://github.com/vllm-project/vllm/pull/69086)（FlashInfer SM90 sparse MLA ShardQ）、[#71368](https://github.com/vllm-project/vllm/pull/71368)（Mamba checkpoint backoff 默认关，Nabla 行为等价）、[#66791](https://github.com/vllm-project/vllm/pull/66791)（HC up/gate Triton kernel）、[#67725](https://github.com/vllm-project/vllm/pull/67725)（MTP Gemma RMSNorm 融合）、[#68842](https://github.com/vllm-project/vllm/pull/68842)（QSA sm_100 split-K 配置）。
- **缺陷存在，但当前配置不触发**：[#70958](https://github.com/vllm-project/vllm/pull/70958)（draft model 下 Mamba prefill 卡住，要同时开 MTP 并调小 `max_num_batched_tokens`）、[#67447](https://github.com/vllm-project/vllm/pull/67447)（causal-conv 混合 dtype cast，H100 上 conv state 是 BF16）、[#71919](https://github.com/vllm-project/vllm/pull/71919)（MTP `skip_topk` 的 padding 行，decode kernel 每次读取都有掩码）、[#71999](https://github.com/vllm-project/vllm/pull/71999)（MTP `lm_head` 的 `quant_config`，`lm_head` 本来就不量化）、[#71980](https://github.com/vllm-project/vllm/pull/71980)（QSA Triton 偏移用 int64，页偏移已是 int64）。
- **只改 Nabla 不构建的 csrc**：[#69135](https://github.com/vllm-project/vllm/pull/69135)、[#69065](https://github.com/vllm-project/vllm/pull/69065) / [#70253](https://github.com/vllm-project/vllm/pull/70253)、[#70914](https://github.com/vllm-project/vllm/pull/70914)、[#71343](https://github.com/vllm-project/vllm/pull/71343)。
- **目标硬件或后端不走**：[#67740](https://github.com/vllm-project/vllm/pull/67740) 和 [#71748](https://github.com/vllm-project/vllm/pull/71748)（SM100 专属，或只影响 SM89 以下）、[#69158](https://github.com/vllm-project/vllm/pull/69158)（需要 BF16 KV 和 FA3）、[#66749](https://github.com/vllm-project/vllm/pull/66749)（BF16 MoE 后端）、[#61434](https://github.com/vllm-project/vllm/pull/61434)（Triton GDN spec 路径，默认走 CUDA fused MTP op）、[#68801](https://github.com/vllm-project/vllm/pull/68801) / [#71811](https://github.com/vllm-project/vllm/pull/71811) / [#71830](https://github.com/vllm-project/vllm/pull/71830) / [#71994](https://github.com/vllm-project/vllm/pull/71994)（csrc kernel，或 Cutlass、SM100 FlashInfer MoE 路径）。
- **非目标模型或 Nabla 未启用的功能**：[#68321](https://github.com/vllm-project/vllm/pull/68321)（HYV4）、[#61152](https://github.com/vllm-project/vllm/pull/61152)（窄 draft 词表）、[#65510](https://github.com/vllm-project/vllm/pull/65510) / [#64878](https://github.com/vllm-project/vllm/pull/64878) / [#71617](https://github.com/vllm-project/vllm/pull/71617) / [#71166](https://github.com/vllm-project/vllm/pull/71166)（ReplaySSM、MRV2）、[#71399](https://github.com/vllm-project/vllm/pull/71399)（DP 调度）、[#71185](https://github.com/vllm-project/vllm/pull/71185)（DFlash2）、[#71696](https://github.com/vllm-project/vllm/pull/71696)（grouped top-k）、[#71621](https://github.com/vllm-project/vllm/pull/71621) / [#71317](https://github.com/vllm-project/vllm/pull/71317) / [#71498](https://github.com/vllm-project/vllm/pull/71498)（其他 KV connector）、[#71685](https://github.com/vllm-project/vllm/pull/71685)（PP）、[#68742](https://github.com/vllm-project/vllm/pull/68742)（上游 NIXL 的 `_splits_kernel_rows` 路径）、[#71899](https://github.com/vllm-project/vllm/pull/71899) / [#71818](https://github.com/vllm-project/vllm/pull/71818)（NVML、NCCL 基础设施）。
- **取了没有直接收益**：[#70994](https://github.com/vllm-project/vllm/pull/70994)（Mamba block-slot 语义大重构，Nabla 已有自己的稀疏保留框架）、[#69824](https://github.com/vllm-project/vllm/pull/69824)（只影响 `created_cache_tokens` 统计）、[#70214](https://github.com/vllm-project/vllm/pull/70214)（lm_head 在线量化的基础功能未移植）、[#54912](https://github.com/vllm-project/vllm/pull/54912)（[#70816](https://github.com/vllm-project/vllm/pull/70816) 的对照方案，小 block size 下仍启动失败）、[#71715](https://github.com/vllm-project/vllm/pull/71715)（只在 KV connector、expandable_segments 和 cumem allocator 同时开启时触发）。

## 有前提的待办

| 上游 PR | 等什么 |
| --- | --- |
| [#67064](https://github.com/vllm-project/vllm/pull/67064) | 2 节点 P/D 的 H100 环境，验证多轮对话下 decode 侧的命中率和 TTFT |
| [#69778](https://github.com/vllm-project/vllm/pull/69778)，以及和它相关的 [#65606](https://github.com/vllm-project/vllm/pull/65606)、[#70028](https://github.com/vllm-project/vllm/pull/70028)、[#71037](https://github.com/vllm-project/vllm/pull/71037) | 运行时的 `silu_and_mul_per_block_quant` 已支持 `is_scale_transposed`；还差 H100 上 block-FP8 MoE 的微基准和端到端对照 |
| [#69701](https://github.com/vllm-project/vllm/pull/69701) | 部署开启 async scheduling。同步调度下收益很小 |
| [#62004](https://github.com/vllm-project/vllm/pull/62004)、[#69775](https://github.com/vllm-project/vllm/pull/69775)、[#69180](https://github.com/vllm-project/vllm/pull/69180) | ReplaySSM 的投机版本在上游合入 |
| [#68684](https://github.com/vllm-project/vllm/pull/68684)、[#70786](https://github.com/vllm-project/vllm/pull/70786) | TP1 部署，或用 preload daemon 做快速启动 |
| [#70829](https://github.com/vllm-project/vllm/pull/70829) | MTP 上 P/D |
| [#69446](https://github.com/vllm-project/vllm/pull/69446)、[#69125](https://github.com/vllm-project/vllm/pull/69125)、[#71845](https://github.com/vllm-project/vllm/pull/71845)、[#61121](https://github.com/vllm-project/vllm/pull/61121)、[#61746](https://github.com/vllm-project/vllm/pull/61746)、[#71908](https://github.com/vllm-project/vllm/pull/71908) | DeepSeek-V4.1 在 H100 上的部署形状和验证 |
| [#70743](https://github.com/vllm-project/vllm/pull/70743) | 先核对 NIXL 的外部命中是否在同一步被采纳 |
| [#64371](https://github.com/vllm-project/vllm/pull/64371) | 先核对部署是否使用 process checkpoint |
| [#71605](https://github.com/vllm-project/vllm/pull/71605) | 依赖已否决的 [#69626](https://github.com/vllm-project/vllm/pull/69626) |

## 只记了标题，尚未对照源码

- Qwen3.8 相关：[#70838](https://github.com/vllm-project/vllm/pull/70838) 和 [#67084](https://github.com/vllm-project/vllm/pull/67084)（上游已合入，先核对这两个）、[#69609](https://github.com/vllm-project/vllm/pull/69609)、[#70716](https://github.com/vllm-project/vllm/pull/70716)、[#54612](https://github.com/vllm-project/vllm/pull/54612)、[#70019](https://github.com/vllm-project/vllm/pull/70019) / [#54846](https://github.com/vllm-project/vllm/pull/54846)、[#60464](https://github.com/vllm-project/vllm/pull/60464)、[#70629](https://github.com/vllm-project/vllm/pull/70629)、[#69907](https://github.com/vllm-project/vllm/pull/69907)。
- P/D：[#71573](https://github.com/vllm-project/vllm/pull/71573)、[#71614](https://github.com/vllm-project/vllm/pull/71614)；关闭原因待查：[#70647](https://github.com/vllm-project/vllm/pull/70647)、[#68787](https://github.com/vllm-project/vllm/pull/68787)、[#61619](https://github.com/vllm-project/vllm/pull/61619)。
- 其他：[#71735](https://github.com/vllm-project/vllm/pull/71735)（上游未给出收益）。

## SGLang 交叉核对

SGLang 是 Nabla 的参考实现，代码不能直接搬过来。正确性类 PR 回到 Nabla 源码核对有没有同类缺陷，性能类 PR 只借鉴思路。

- **已核对，Nabla 已正确**：[#54413](https://github.com/sgl-project/sglang/pull/54413)（QSA ring 容量覆盖一个投机步）、[#51915](https://github.com/sgl-project/sglang/pull/51915)（chunked prefill 截断点对齐 compress ratio）、[#51071](https://github.com/sgl-project/sglang/pull/51071)（metadata kernel 已 `do_not_specialize`）、[#54490](https://github.com/sgl-project/sglang/pull/54490)（QK-norm、RoPE 和 KV 写已在一个 launch 里）。
- **已核对，不适用**：[#53163](https://github.com/sgl-project/sglang/pull/53163)、[#53675](https://github.com/sgl-project/sglang/pull/53675)、[#52505](https://github.com/sgl-project/sglang/pull/52505)、[#54383](https://github.com/sgl-project/sglang/pull/54383)、[#52974](https://github.com/sgl-project/sglang/pull/52974)、[#50622](https://github.com/sgl-project/sglang/pull/50622)、[#53258](https://github.com/sgl-project/sglang/pull/53258)、[#54434](https://github.com/sgl-project/sglang/pull/54434)、[#54853](https://github.com/sgl-project/sglang/pull/54853)、[#54686](https://github.com/sgl-project/sglang/pull/54686)、[#54948](https://github.com/sgl-project/sglang/pull/54948)、[#54989](https://github.com/sgl-project/sglang/pull/54989)、[#55288](https://github.com/sgl-project/sglang/pull/55288)、[#55489](https://github.com/sgl-project/sglang/pull/55489)、[#55313](https://github.com/sgl-project/sglang/pull/55313)、[#55468](https://github.com/sgl-project/sglang/pull/55468)、[#55441](https://github.com/sgl-project/sglang/pull/55441)、[#55443](https://github.com/sgl-project/sglang/pull/55443)。多数修的是 SGLang 自己的实现问题（K/V scratch 生命周期、DP 空 rank、ngram 投机、conv-state 写入），或者依赖 Nabla 不用的后端和硬件（FA3、FlashInfer GDN decode、SM86/SM89、180 GiB 以上显存）。
- **可借鉴，尚未动手**：[#55079](https://github.com/sgl-project/sglang/pull/55079)（GDN prefill 合并 q/k 的 l2-norm，每层省一次 launch，收益很小）、[#53986](https://github.com/sgl-project/sglang/pull/53986)（HC 在 M 为 16 到 512 之间时仍走 `F.linear` 加 gate mix）、[#54845](https://github.com/sgl-project/sglang/pull/54845) / [#54576](https://github.com/sgl-project/sglang/pull/54576)（decode 侧等 prefill 完成后再分配 KV）、[#54891](https://github.com/sgl-project/sglang/pull/54891)（prefill 侧 draft hidden states 异步 D2H）、[#55456](https://github.com/sgl-project/sglang/pull/55456)（MTP index sharing 跳过 page-table 拷贝）、[#55028](https://github.com/sgl-project/sglang/pull/55028)（RMSNorm 融合 FP8 量化，与 [#70028](https://github.com/vllm-project/vllm/pull/70028) 同方向）、[#53428](https://github.com/sgl-project/sglang/pull/53428) / [#55415](https://github.com/sgl-project/sglang/pull/55415)（DeepSeek-V4.1 的 SWA bounded replay 默认关，与 [#71845](https://github.com/vllm-project/vllm/pull/71845) 同方向）、[#52610](https://github.com/sgl-project/sglang/pull/52610)（待核对 Nabla 在 mrope 下 fused QK-norm+RoPE 是否仍生效）。
- **只记了思路**：[#46631](https://github.com/sgl-project/sglang/pull/46631) / [#51242](https://github.com/sgl-project/sglang/pull/51242)、[#51680](https://github.com/sgl-project/sglang/pull/51680)、[#52421](https://github.com/sgl-project/sglang/pull/52421)、[#52679](https://github.com/sgl-project/sglang/pull/52679)、[#51072](https://github.com/sgl-project/sglang/pull/51072)、[#53969](https://github.com/sgl-project/sglang/pull/53969)、[#54804](https://github.com/sgl-project/sglang/pull/54804)、[#54415](https://github.com/sgl-project/sglang/pull/54415) / [#54294](https://github.com/sgl-project/sglang/pull/54294)、[#52597](https://github.com/sgl-project/sglang/pull/52597)、[#54206](https://github.com/sgl-project/sglang/pull/54206) / [#54422](https://github.com/sgl-project/sglang/pull/54422)、[#50038](https://github.com/sgl-project/sglang/pull/50038)、[#51709](https://github.com/sgl-project/sglang/pull/51709)、[#55269](https://github.com/sgl-project/sglang/pull/55269)、[#51636](https://github.com/sgl-project/sglang/pull/51636)、[#54951](https://github.com/sgl-project/sglang/pull/54951)。

## 测量口径

- 硬件与软件：H100-SXM-80GB，默认 TP4；torch 2.14.0+cu130。模型为 Qwen3.8-Flash-Next 的 FP8 权重，FP8 KV cache，MTP K=3 或 4，逐项注明。H100 上 GDN prefill 默认走 FlashInfer。
- attention block size：MTP K=3 或不开 MTP 时为 1600，MTP K=4 时为 1664。
- decode：`LLM.generate` 固定输出 256 token，跑 3 轮取中位数，比较 ms/token。
- serving：`vllm bench serve`，固定长度随机负载加 Poisson 到达；main 和分支各起一个 server，按 ABAB 顺序交替。
- 噪声：同一份代码的 decode 结果离散约 ±2%。分进程的 serving 结果漂移 ±5%–18%，对照臂同样漂移，小于漂移的差异不下结论。greedy 输出在同一次运行内可复现，跨运行只有 7/10 一致。这台机器的 prefill 同码两轮相差约 30%，不据此下 prefill 结论。
- 判据：H100 上收益超出噪声，或者修复了已复现的缺陷，才开 PR。否则保留分支，不开 PR。

## 维护方式

每轮扫描后更新本页和开头的日期：一条上游 PR 一行，写决定和关键数字，链接到 Nabla PR，不贴原始日志。上游状态变化（合入、改向、被取代）时改原行，不另起一行。
