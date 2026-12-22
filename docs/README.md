# nabla-vllm docs: Qwen3.8-Flash-Next / DeepSeek-V4.1-Flash CUDA inference

> Documentation for a CUDA-first, specialized vLLM fork focused on Qwen3.8-Flash-Next, DeepSeek-V4.1-Flash, prefill/decode disaggregation (P/D), NIXL, and CUDA IPC.

nabla-vllm 是独立维护的 vLLM downstream / specialized fork，面向 **Qwen3.8-Flash-Next** 和
**DeepSeek-V4.1-Flash** 的 NVIDIA CUDA 推理。项目聚焦目标模型的执行路径、
P/D 分离和目标算子优化，按固定源码、硬件、精度和请求形状记录性能与正确性。

## 适合谁 / Who should start with these docs

如果你在找下面这些内容，先从这套文档开始：

- `Qwen3.8-Flash-Next vLLM serving`
- `DeepSeek-V4.1-Flash on NVIDIA CUDA`
- `prefill/decode disaggregation with NIXL or CUDA IPC`
- `H20 / H100 benchmark-backed vLLM fork`

## 关键词 / Searchable topics

Qwen3.8-Flash-Next、DeepSeek-V4.1-Flash、vLLM fork、CUDA inference、LLM serving、
prefill/decode disaggregation、P/D disaggregation、disaggregated serving、NIXL、NixlConnector、
CUDA IPC、H20、H100、B200、FlashMLA。

## 与上游关系 / nabla-vllm vs upstream vLLM

- 需要更广的模型和硬件矩阵，先看上游 vLLM 文档。
- 需要这两个目标模型的 CUDA-first 运行时、P/D 方案和下游 patch / benchmark 记录，再看 nabla-vllm。
- 这套文档默认把 `nabla-vllm` 当成收窄后的 specialized fork，而不是上游通用能力的完整镜像。

## 目标模型和执行范围 / Scope

| 范围 | 当前定位 |
| --- | --- |
| 模型 | 两个目标模型及其保留的兼容 draft／MTP 架构 |
| 硬件 | NVIDIA CUDA；保留 H20、H100、B200 等架构的选择路径，实测范围逐项记录 |
| 缓存 | 上游混合 KV／GDN BlockPool 与 checkpoint 策略；旧独立 ownership 方案已回退 |
| P/D | NixlConnector 和显式开启的同机 CUDA IPC，要求匹配配置和缓存几何 |
| 算子 | 保留原有多维阈值和各算子的配置选择，优化范围以对应源码和实测为准 |
| 兼容入口 | 安装包与主命令为 nabla-vllm，Python imports、兼容命令和配置继续使用 vllm 名称 |

代码中保留某项接口或硬件分支，不等于全部部署组合已验证。多模态、推测解码、
不同量化格式和并行拓扑以各自的检查与实测为准。CPU／ROCm／XPU／TPU 推理平台
及无关的 native 模型注册已移除；上游的通用模型和硬件目录不代表本项目能力。

## 从目标模型配置开始 / Quick start

- [快速开始](getting_started/quickstart.md)：使用本仓库和已有目标模型权重。
- [CUDA 安装与构建](getting_started/installation/README.md)：核对源码与二进制版本。
- [模型范围](models/supported_models.md)：确认 checkpoint architecture 和验证范围。
- [离线推理](serving/offline_inference.md)：直接跑通目标模型。
- [在线服务](serving/online_serving/README.md)：用 `nabla-vllm` / `vllm serve` 启动服务。
- [NIXL P/D 配置](features/nixl_connector_usage.md)：检查传输与缓存条件。
- [v0.3 H100 发版验证](benchmarks/nabla-vllm/v03-h100-release-20261222.md)：查看已完成的 H100 覆盖、pytest 与 v0.2 同机对照。
- [历史 H100 对照](benchmarks/nabla-vllm/h100-cache-rollback-20261122.md) 与 [H20 优化记录](benchmarks/nabla-vllm/h20-input-host-planning-20261123.md)：查看缓存回退版本和 H20 历史记录。

## 性能证据对应具体版本 / Benchmarks and validation

[下游 PR 集成](design/nabla_vllm_pr_integration.md)记录源提交和实际适配。
[上游 PR 吸收记录](design/nabla_vllm_upstream_intake.md)记录每日筛选 vLLM 和 SGLang PR 的结论：
哪些移植后开了 PR、哪些在 H100 验证后不取、哪些对照源码后确认不适用。
[v0.3 H100 发版验证](benchmarks/nabla-vllm/v03-h100-release-20261222.md)
记录已完成的 Qwen 4P4D 主路径、异构 MTP、故障路径、定向 pytest，以及
v0.2 同机输出对照和代表点性能；逐作业状态与未覆盖边界分开记录。
[H100 对照](benchmarks/nabla-vllm/h100-cache-rollback-20261122.md)与
[H20 输入准备和 CPU 计划优化](benchmarks/nabla-vllm/h20-input-host-planning-20261123.md)
使用不同源码与负载，分别保留原始结果和输出差异。
组件、消融和完整服务收益不能相加，也不能把未建立精度等价的观测写成普遍优势。

[Qwen3.8 H100 算子现状](benchmarks/nabla-vllm/qwen38-h100-operator-profile-20261124.md)
记录 Prefill 与 Decode 的热点；
[后续优化验收](benchmarks/nabla-vllm/qwen38-h100-profile-optimizations-20261124.md)
记录回退统一分桶后主干上的 MoE 融合、54 点 P/D 对照及真实输入数值检查。

[Qwen 共享专家门控](benchmarks/nabla-vllm/qwen-shared-gate-20261125.md)
记录相对已融合 MoE 基线的 40 点服务对照、组内重复波动和固定质量检查。

## 来源和贡献 / Upstream, history, and contributions

上游来源是 [vLLM](https://github.com/vllm-project/vllm)。vLLM 衍生内容沿用
Apache-2.0 许可和源码版权；明确列出的原创文档与 benchmark 产物采用 MITNC-1.0，
逐文件范围见[许可证范围](../LICENSE-SCOPE.md)。main 已整理为单一初始快照，旧 checkout 迁移见
[历史说明](design/nabla_history.md)。项目问题和建议提交到
[nabla-vllm GitHub](https://github.com/zhangxin81/nabla-vllm/issues)，
开发流程见[贡献指南](contributing/README.md)。
