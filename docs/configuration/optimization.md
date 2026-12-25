# Optimization and Tuning

This guide covers optimization strategies and performance tuning for vLLM V1.

!!! tip
    Running out of memory? Consult [this guide](./conserving_memory.md) on how to conserve memory.

## NVIDIA GDN backends

The Qwen3.8-Flash-Next GDN path supports `auto`, `triton`, `flashinfer`,
and `cutedsl` in `additional_config.gdn_prefill_backend`. `auto` chooses
FlashInfer on Hopper, including H20 and H100. Blackwell FlashInfer and
CuteDSL selection retains their head-dimension and CUDA-runtime requirements.
Explicit implementations that cannot run on the device fall back to Triton/FLA.
CPU, XPU, SYCL, HIP, and AITER inference implementations have been removed.

Within the FlashInfer backend, a prefill batch whose longest query segment is
under 3072 tokens takes FlashInfer's regular route; longer segments keep
FlashInfer's own `auto` choice. On H100 TP4 the regular route is 3.3x faster
per call at 256–1024 tokens and 1.75x at 2048, and slower from 4096 on.

KV token pages and GDN state slots share a byte budget while retaining separate
slot capacities. Prefix-checkpoint retention decides which token positions can
be resumed; it does not set the physical page width. See
[specialized hybrid-cache management](../design/specialized_hybrid_cache.md).

## Qwen3.8-Flash-Next KV cache block size

Qwen3.8-Flash-Next packs the KV and indexer pages of every QSA layer into one
block row. The attention block size is set so that this row holds one GDN cycle
(three GDN states) per QSA layer, which lets a GDN layer group fill its blocks.
With MTP speculative decoding and FP8 KV at TP4 the block size is 336 tokens;
sizing the row against a single QSA layer gave 1664. A larger `--block-size` is
kept.

The smaller block lowers what each request reserves. On four H100s at TP4 with
MTP `num_speculative_tokens` 4, FP8 KV and prefix caching off, a request with a
1K context reserves 168 MiB instead of 261 MiB, and the server reports 23.8%
more KV tokens (`GPU KV cache size` 2,814,651 instead of 2,272,980).

The gain depends on what limits the number of running requests:

- **KV cache capacity.** With 256 concurrent 1K-input requests, 256 concurrent
  4K-input requests and 128 requests producing 8K outputs, output throughput
  rose 20.5%, 9.0% and 8.3% in one round, because more requests ran at once
  (127 to 196, 117 to 175 and 127 to 128).
- **`--max-num-seqs` below that capacity.** With 64 concurrent requests, output
  throughput was −1.2% to +5.2% (mean of three server processes per block size)
  and the forward step takes the same time, so the block size does not help
  here.

To use the earlier block size:

```bash
vllm serve /path/to/Qwen3.8-Flash-Next-FP8 --block-size 1664
```

These numbers were measured on H100 TP4 without expert parallelism. Prefix
caching, P/D disaggregation and H20 were not measured with the 336-token block.

## Optimization Levels

### H100 UE8M0 MoE activation

For Qwen3.8-Flash-Next's 640-column expert intermediate on H100,
TritonExperts combines BF16 SiLU-and-mul and group-128 UE8M0 FP8
quantization in one kernel. It preserves both native BF16 rounding steps,
the FP8 bytes and the scale layout. Expert routing and GEMM configuration
remain unchanged. Clamp, LoRA, quantization emulation and other intermediate
widths keep their existing activation paths.

### Nabla SM90 graph coverage and host planning

For Qwen3.8-Flash-Next (`qwen4_exp`) and DeepSeek-V4.1-Flash
(`deepseek_v41`) on H20/H100, the default prefill CUDA graph limit is
1024 tokens, capped by `max_num_batched_tokens`. On H100, `qwen4_exp` uses
4096 tokens: a new 1K prompt scheduled with running decodes makes a step
of about 1030 tokens, which the 1024 limit runs eager, where host launches
dominate the step. At `--max-num-batched-tokens 8192` and
`--max-model-len 32768`, the wider limit takes about 0.9 GiB more capture
memory and leaves about 2.6% fewer KV cache tokens. If requests then wait
for KV cache blocks, raise `--gpu-memory-utilization` by about 0.01 on an
80 GB GPU to restore the KV cache size. The wider limit was measured on H100
only; H20 and `deepseek_v41` keep 1024. Uniform decode graphs use a
512-token budget and use the request-count grid. SM100 keeps its existing
8192-token defaults. Explicit compilation settings take precedence.

More graph coverage reduces repeated host work for large prefill chunks but
uses additional capture memory and startup time. To retain a smaller prefill
limit, use the existing configuration:

```bash
vllm serve /path/to/model \
  --compilation-config '{"max_prefill_cudagraph_capture_tokens":512}'
```

Graph padding can change kernel selection and floating-point results. For
example, Qwen HC down+SiLU fusion supports at most 48 padded rows: 33 requests
padded to 40 retain it, while padding to 64 selects another implementation.
Evaluate the intended request shapes and model accuracy when changing grids.

PLE history and request offsets are prepared by one integer staging kernel.
Workspace views are reused only after locking, separately per microbatch and
lane, and discarded on unlock or growth. Humming buffer plans are immutable,
bounded per expert instance, and keyed by shape, dtype, activation and dispatch
capacity. Attention builders reuse CPU query lengths within one batch; request
offset replacement invalidates them. These paths preserve rollback and cache
ownership. Engram's hardware and offloaded-weight storage checks remain active.

The same-host NIXL CUDA IPC path indexes registered peer address ranges once.
Peer cleanup or re-registration discards the plan; overlapping registrations
retain first-match precedence. Bounds, aliased-span validation and stream/event
lifetimes remain enforced. See [NIXL usage](../features/nixl_connector_usage.md)
for the local fast-path prerequisites.

Feature-level evidence, paired H20 serving results and output differences are
recorded in [the H20 input and host planning benchmark](../benchmarks/nabla-vllm/h20-input-host-planning-20261123.md).

vLLM provides 4 optimization levels (`-O0`, `-O1`, `-O2`, `-O3`) that allow users to trade off startup time for performance:

- `-O0`: No optimizations. Fastest startup time, but lowest performance.
- `-O1`: Fast optimization. Simple compilation and fast fusions, and PIECEWISE cudagraphs.
- `-O2`: Default optimization. Additional compilation ranges, additional fusions, FULL_AND_PIECEWISE cudagraphs.
- `-O3`: Aggressive optimization. Currently equal to `-O2`, but may include additional time-consuming or experimental optimizations in the future.

For more information, see the [optimization level documentation](../design/optimization_levels.md).

## Faster Startup

Beyond the optimization levels, three mechanisms reduce time-to-first-token on repeated boots of the same (model, config, hardware) combination:

- **Reuse the compile cache.** vLLM persists `torch.compile` artifacts under `VLLM_CACHE_ROOT` (default `~/.cache/vllm`), and the cache directory can be copied between machines or baked into a container image; see the [torch.compile design doc](../design/torch_compile.md). Set `VLLM_FORCE_AOT_LOAD=1` to fail loudly instead of silently recompiling when the cache misses (any change to the model, config, relevant `VLLM_*` environment variables, torch build, or GPU model invalidates it).
- **Skip memory profiling with `--kv-cache-memory`.** On startup, vLLM logs the exact `--kv-cache-memory` value that reproduces the current allocation. Passing it back on the next boot skips the memory-profiling measurement and the CUDA-graph memory estimation pass. Note that this has performance implications: the KV cache is sized to exactly the given value instead of being measured, so a conservative value caps batch concurrency (and therefore throughput), while an optimistic one fails at allocation time. The value is only valid on the same GPU with the same initial free memory; if a boot OOMs after hardware or co-tenant changes, remove the flag to re-profile. On CUDA and ROCm, the flag also turns off the extensible KV cache (see [GPU Memory Utilization](#gpu-memory-utilization)), whose measured sizing already skips the CUDA-graph memory estimation pass.
- **Serve without CUDA graphs using `--enforce-eager`.** Skips both compilation and CUDA-graph capture for the fastest possible startup, at the cost of steady-state decode performance. Useful for development loops and for measuring how much of a boot is compile/capture.

## GPU Memory Utilization

On CUDA and ROCm, vLLM sizes the KV cache from the memory actually free after
CUDA graph capture and warmup (the extensible KV cache, `--enable-extensible-kv-cache`).
It keeps the transient memory it measured free, plus a safety margin, so
`gpu_memory_utilization` defaults to 1.0 there and doesn't need tuning to avoid
out-of-memory errors. Leave it unset unless you need to leave headroom: an explicit
value is a hard cap on everything the instance uses, and anything below 1.0 takes
memory away from the KV cache. vLLM warns at startup when a value above 0.7 keeps
free memory out of the KV cache.

Set it below 1.0 only to leave memory for something vLLM doesn't measure:

- **Other processes on the same GPU**, such as another vLLM instance, a colocated
  training process, or an encoder instance, especially ones that allocate memory after
  vLLM has started. vLLM measures free memory once, after warmup, so it can't see
  later allocations.
- **Unified-memory devices**, such as DGX Spark (GB10) or Jetson, where the CPU and
  the operating system share the same memory.
- **Weight updates**, for example in reinforcement learning. Weight transfer engines
  create their communicators and receive buffers (such as the NCCL backend's packed
  buffers or [sharded RDT](../training/weight_transfer/sharded_rdt.md)'s receive
  buffers) after the KV cache is sized, and vLLM doesn't reserve memory for them.
  During a pause that cleared the KV cache, a layer-by-layer update that is short of
  memory for the weights borrows the cache's memory, but that check doesn't count
  these buffers.
- **KV connectors that allocate their own device buffers**, which they do after the
  KV cache is sized (for example the HF3FS connector's copy buffers).

On other platforms (TPU, XPU, CPU and others), and where vLLM falls back to
estimate-based sizing, `gpu_memory_utilization` still sets the fraction of device memory
vLLM uses for weights, activations and the KV cache: it defaults to 0.92, and a higher
value gives a larger KV cache. vLLM falls back, for example, with
`--no-enable-extensible-kv-cache`, `--kv-cache-memory` or `--num-gpu-blocks-override`,
with KV connectors that share or register the KV cache in ways it doesn't support
(LMCache's multi-process connector; NIXL or Mooncake on ROCm), and with NIXL
within a host that has no IMEX channel.

## Preemption

Due to the autoregressive nature of transformer architecture, there are times when KV cache space is insufficient to handle all batched requests.
In such cases, vLLM can preempt requests to free up KV cache space for other requests. Preempted requests are recomputed when sufficient KV cache space becomes
available again. When this occurs, you may see the following warning:

```text
WARNING 05-09 00:49:33 scheduler.py:1057 Sequence group 0 is preempted by PreemptionMode.RECOMPUTE mode because there is not enough KV cache space. This can affect the end-to-end performance. Increase gpu_memory_utilization or tensor_parallel_size to provide more KV cache memory. total_cumulative_preemption_cnt=1
```

While this mechanism ensures system robustness, preemption and recomputation can adversely affect end-to-end latency.
If you frequently encounter preemptions, consider the following actions:

- Leave `gpu_memory_utilization` unset, or increase it. With the extensible KV cache (the default on CUDA and ROCm) it defaults to 1.0, and a lower value takes memory away from the KV cache; elsewhere it defaults to 0.92 and sets the fraction of device memory vLLM uses. See [GPU Memory Utilization](#gpu-memory-utilization).
- Decrease `max_num_seqs` or `max_num_batched_tokens`. This reduces the number of concurrent requests in a batch, thereby requiring less KV cache space.
- Increase `tensor_parallel_size`. This shards model weights across GPUs, allowing each GPU to have more memory available for KV cache. However, increasing this value may cause excessive synchronization overhead.
- Increase `pipeline_parallel_size`. This distributes model layers across GPUs, reducing the memory needed for model weights on each GPU, indirectly leaving more memory available for KV cache. However, increasing this value may cause latency penalties.

You can monitor the number of preemption requests through Prometheus metrics exposed by vLLM. Additionally, you can log the cumulative number of preemption requests by setting `disable_log_stats=False`.

In vLLM V1, the default preemption mode is `RECOMPUTE` rather than `SWAP`, as recomputation has lower overhead in the V1 architecture.

## Chunked Prefill

Chunked prefill allows vLLM to process large prefills in smaller chunks and batch them together with decode requests. This feature helps improve both throughput and latency by better balancing compute-bound (prefill) and memory-bound (decode) operations.

In V1, **chunked prefill is enabled by default whenever possible**. With chunked prefill enabled, the scheduling policy prioritizes decode requests. It batches all pending decode requests before scheduling any prefill operations. When there are available tokens in the `max_num_batched_tokens` budget, it schedules pending prefills. If a pending prefill request cannot fit into `max_num_batched_tokens`, it automatically chunks it.

This policy has two benefits:

- It improves inter-token latency (ITL) and generation decode because decode requests are prioritized.
- It helps achieve better GPU utilization by locating compute-bound (prefill) and memory-bound (decode) requests to the same batch.

### Performance Tuning with Chunked Prefill

You can tune the performance by adjusting `max_num_batched_tokens`:

- Smaller values (e.g., 2048) achieve better ITL because there are fewer prefills slowing down decodes.
- Higher values achieve better time to first token (TTFT) as you can process more prefill tokens in a batch.
- For optimal throughput, we recommend setting `max_num_batched_tokens > 8192` especially for smaller models on large GPUs.
- If `max_num_batched_tokens` is the same as `max_model_len`, that's almost the equivalent to the V0 default scheduling policy (except that it still prioritizes decodes).

!!! warning
    When chunked prefill is disabled, `max_num_batched_tokens` must be greater than `max_model_len`.  
    In that case, if `max_num_batched_tokens < max_model_len`, vLLM may crash at server start‑up.

```python
from vllm import LLM

# Set max_num_batched_tokens to tune performance
llm = LLM(model="meta-llama/Llama-3.1-8B-Instruct", max_num_batched_tokens=16384)
```

See related papers for more details (<https://arxiv.org/pdf/2401.08671> or <https://arxiv.org/pdf/2308.16369>).

## Qwen3.8-Flash-Next QSA prefill

On a single NVIDIA SM90 node with tensor parallel size 4 or 8 and the multiprocessing executor, the Qwen4Exp QSA indexer automatically distributes large prefill query batches across ranks and gathers the selected indices. The measured path uses BF16 indexer Q/K, four 128-dimensional indexer heads, a 2048-token selection budget, and compression ratio 4. It requires at least 4096 actual prefill rows in the scheduling step and a maximum context length of at least 65536 tokens; `--max-num-batched-tokens` alone does not determine eligibility. Smaller batches retain replicated selection.

Decode remains unchanged. DCP, PCP, batch-invariant execution, disabled PyNCCL, NCCL symmetric-memory collectives, and FULL graphs for mixed batches retain replicated selection. The optimization adds no CLI option; changing the prefill token budget affects scheduling independently of this optimization.

The standalone selector benchmark accepts the physical compressed-cache page
size, checks valid non-duplicate indices and exact selected scores before timing,
and includes the final TP exchange:

```bash
.venv/bin/python -m torch.distributed.run --standalone --nproc-per-node=4 \
  benchmarks/kernels/benchmark_qsa_tp_prefill.py \
  --page-size 400 --rows 4096 8192 --contexts 65536 131072 \
  --output qsa-tp-prefill.json
```

Use the page size from the deployed cache layout. Top-K indices can be returned
in different orders; the benchmark compares their scores with the complete
logits' Top-K. Its warm-cache maximum-rank CUDA event timings measure the selector
and its exchange, rather than model forward or serving latency.

A controlled H20 TP4/EP4 serving comparison against Nabla commit `1f075a3158`
used FP8 main KV, BF16 indexer KV, a 4096-token chunk budget, fixed CPU affinity,
and A/B/B/A repeats. At 131000 input tokens and concurrency 1, the two seeds
improved output throughput by 2.64% and reduced median TTFT by 2.52% and 2.63%;
within-arm repeat spread was below 0.3%. All 320 timed requests succeeded,
with 67/67 quality probes and 8/8 long-context stress checks in each repeat.
The corresponding H100 standalone and 4P4D groups did not establish a stable
serving gain. These results do not cover FP8 indexer KV or establish gains
against later Nabla commits.

With an 8192-token chunk budget and 261888 input tokens at concurrency 1,
separate controlled A/B/B/A groups improved output throughput by 7.85%/7.89%
on H20 and 7.32%/7.52% on H100 for seeds 43/47. Median TTFT decreased by
7.40%/7.44% and 7.08%/7.14%, respectively. Each hardware group completed
192/192 timed requests and all 67 quality and eight long-context probes per run.
The 32K/C4 controls were near flat; TPOT did not show a consistent improvement.
These groups use the same frozen baseline, FP8 main KV and BF16 indexer KV;
they do not measure TP8 or H20 4P4D serving. See the
[complete Qwen validation](../benchmarks/nabla-vllm/qwen-qsa-20261124.md)
for per-run data, negative results and excluded runs.

### Tile-Union QSA Prefill Kernel on H100

On H100, a large QSA prefill call can read the union of the 4-token blocks
selected by the rows of a tile once, instead of reading each row's selection on
its own. Adjacent rows of one request select mostly the same blocks, so the
union is about 1.6 times the blocks of a single row at 8K tokens and 2.5 times
at 16K.

Selection is automatic and adds no CLI option. The kernel serves a call when
all of these hold:

- The GPU is SM90 and the call is a prefill call with logical indices.
- Each rank has at most 8 query heads per KV head, which is the TP4 and TP8
  split of Qwen3.8-Flash-Next. At 12 query heads per KV head (TP1 and TP2) the
  kernel is slower and stays off.
- The step has at least 6144 prefill rows with an FP8 KV cache, or 5120 rows
  with a BF16 KV cache. Smaller steps are bound by CPU launch time and keep the
  per-row kernel.
- Within a call, a tile whose rows select more than 1200 blocks (FP8) or 1400
  blocks (BF16) keeps the per-row kernel. This is the usual case for rows past
  about 16K tokens.

The kernel reserves about 108 MiB of scratch memory at
`--max-num-batched-tokens 8192 --max-num-seqs 128 --max-model-len 32768`, before
the KV cache size is computed.

On 4xH100 with `Qwen/Qwen3.8-Flash-Next-FP8`, TP4, MTP with 4 speculative
tokens and an FP8 KV cache, eager prefill steps of 6144 to 8192 rows were 2.9%
to 3.7% faster. Serving 16K-token prompts at concurrency 64 improved output
throughput by 1.73% and mean TTFT by 2.44%. Prompts of 32K tokens and
decode-heavy traffic were unchanged.

## Parallelism Strategies

vLLM supports multiple parallelism strategies that can be combined to optimize performance across different hardware configurations.

### Tensor Parallelism (TP)

Tensor parallelism shards model parameters across multiple GPUs within each model layer. This is the most common strategy for large model inference within a single node.

**When to use:**

- When the model is too large to fit on a single GPU
- When you need to reduce memory pressure per GPU to allow more KV cache space for higher throughput

```python
from vllm import LLM

# Split model across 4 GPUs
llm = LLM(model="meta-llama/Llama-3.3-70B-Instruct", tensor_parallel_size=4)
```

For models that are too large to fit on a single GPU (like 70B parameter models), tensor parallelism is essential.

### Qwen3.8-Flash-Next HC Sequence Parallelism

`--enable-hc-sp` shards Qwen3.8-Flash-Next's hyper-connection (HC) and
per-layer embedding (PLE) computation across TP ranks. Each rank then runs
those kernels on its share of the token rows, and the per-layer TP all-reduce
becomes an all-gather before attention and a reduce-scatter after it. The
gather and scatter cost more than the sharded kernels save when a forward
carries few tokens, so a forward with fewer than 20 tokens keeps the HC rows
replicated and all-reduces the attention and MoE outputs instead.

An eager forward has a second limit. Below 6144 tokens it is bound by its
host launches (134–149 ms per target forward on H100 at TP4), and sharding the
rows adds launches without reliably lowering the GPU time: a 1025-row prefill
batch takes 6% longer and a 4096-row one 7.5% longer. Such a forward keeps the
rows replicated as well. A forward replayed from a CUDA graph is not host-bound
and shards from 20 tokens. A prefill batch is replayed from a CUDA graph when
it has at most `max_prefill_cudagraph_capture_tokens` tokens; larger ones run
eagerly. So in serving the rows are sharded for decode and verify steps, for
prefill batches that a CUDA graph replays, and for prefill batches of at least
6144 tokens.

On 4×H100 at TP4 with MTP (4 draft tokens) and FP8 KV, one model step takes
this long with `--enable-hc-sp`, relative to a run without it:

| Forward | Tokens | Step time |
| --- | --- | --- |
| Verify, 1 request | 5 | unchanged (sharded: +7.7%) |
| Verify, 2 requests | 10 | unchanged (sharded: +8.0%) |
| Verify, 4 requests | 20 | −1.7% |
| Verify, 8 requests | 40 | −2.8% |
| Verify, 16 requests | 80 | +0.5% |
| Verify, 32 requests | 160 | −1.0% |
| Verify, 64 requests | 320 | −1.1% |
| 8K prefill | 8192 | −10.8% |

Without MTP, a decode step for 16 requests (16 tokens) is also unchanged
(sharded: +1.6%), and a decode step for 20 requests (20 tokens) is −3.0%.

The 80-token step is the one dip: with 20 rows per rank, the HC down
projection takes the small-M kernel, which is slower there than the GEMM on
80 replicated rows.

The thresholds apply to the padded token count of each forward, so request
concurrency or input length alone does not determine the path, and CUDA graph
padding can move a batch above them. KV and recurrent cache ownership are
unchanged across layouts.

To change the token threshold, set `hc_sp_min_tokens`, an integer field in
`--additional-config`. `0` shards every forward, including the small eager
ones:

```bash
vllm serve Qwen/Qwen3.8-Flash-Next-FP8 \
  --tensor-parallel-size 4 \
  --enable-hc-sp \
  --additional-config '{"hc_sp_min_tokens": 0}'
```

Keeping the rows replicated requires DP=1, PP=1, no context parallelism, no
MoE sequence parallelism, no LoRA, a MoE backend other than
`deep_gemm_mega_moe`, and SM90. Elsewhere every forward is sharded.
`torch.compile`, CUDA graphs and speculative decoding are supported. An
explicit `hc_sp_min_tokens` that conflicts with these requirements fails
during model construction.

`vllm bench forward` and `--enforce-eager` run without the engine's CUDA
graphs, so every forward there follows the eager rule; pass
`--additional-config '{"hc_sp_min_tokens": 0}'` to measure the sharded kernels
on small batches.

Both thresholds were measured on H100; benchmark the intended workload before
relying on them for another GPU or TP size.

### Pipeline Parallelism (PP)

Pipeline parallelism distributes model layers across multiple GPUs. Each GPU processes different parts of the model in sequence.

**When to use:**

- When you've already maxed out efficient tensor parallelism but need to distribute the model further, or across nodes
- For very deep and narrow models where layer distribution is more efficient than tensor sharding

Pipeline parallelism can be combined with tensor parallelism for very large models:

```python
from vllm import LLM

# Combine pipeline and tensor parallelism
llm = LLM(
    model="meta-llama/Llama-3.3-70B-Instruct",
    tensor_parallel_size=4,
    pipeline_parallel_size=2,
)
```

### Expert Parallelism (EP)

Expert parallelism is a specialized form of parallelism for Mixture of Experts (MoE) models, where different expert networks are distributed across GPUs.

**When to use:**

- Specifically for MoE models (like DeepSeekV3, Qwen3MoE, Llama-4)
- When you want to balance the expert computation load across GPUs

Expert parallelism is enabled by setting `enable_expert_parallel=True`, which will use expert parallelism instead of tensor parallelism for MoE layers.
It will use the same degree of parallelism as what you have set for tensor parallelism.

### Data Parallelism (DP)

Data parallelism replicates the entire model across multiple GPU sets and processes different batches of requests in parallel.

**When to use:**

- When you have enough GPUs to replicate the entire model
- When you need to scale throughput rather than model size
- In multi-user environments where isolation between request batches is beneficial

Data parallelism can be combined with the other parallelism strategies and is set by `data_parallel_size=N`.
Note that MoE layers will be sharded according to the product of the tensor parallel size and data parallel size.

### NUMA Binding for Multi-Socket GPU Nodes

On multi-socket GPU servers, GPU worker processes can lose performance if their
CPU execution and memory allocation drift away from the NUMA node nearest to the
GPU. vLLM can pin each worker with `numactl` before the Python subprocess starts,
so the interpreter, imports, and early allocator state are created with the
desired NUMA policy from the beginning.

By default, vLLM binds automatically when the environment supports it:
CUDA-alike platform, multiple NUMA nodes, `numactl` installed, permission to
set NUMA memory policy, unrestricted CPU affinity, a default NUMA memory policy,
the `spawn` multiprocessing start method (the CLI default), and a local `mp` or
`uni` executor with multiprocessing DP, including supported prefill context
parallelism (PCP) launches. Ray, external launchers and `--device-ids` remapping
are excluded from automatic binding.
Otherwise vLLM starts unbound. Use
`--numa-bind` to make a missing `numactl` or undetectable GPU-to-NUMA topology a
startup error, or `--no-numa-bind` to disable binding. Passing
`--numa-bind-nodes` or `--numa-bind-cpus` explicitly enables binding even without
`--numa-bind`: either list requests strict `--membind`, not automatic soft memory
preference or CPU-only binding. Neither can be combined with `--no-numa-bind`.
Automatic binding preserves an existing non-default memory policy, such as
interleave, preferred-node, or bind. Explicit enablement may override it.

Automatic binding uses `--cpunodebind=<node> --preferred=<node>` for each worker:
memory allocations prefer the GPU-local node but can fall back to other nodes.
EngineCore prefers its shard's nodes with `--preferred-many=<nodes>` when the
shard spans multiple NUMA nodes, or `--preferred=<node>` for a single-node shard.
Explicit `--numa-bind` or binding lists retain strict `--membind=<nodes>`.
When you need a custom CPU policy, add `--numa-bind-cpus` and vLLM will switch
to `--physcpubind=<cpu-list>`.

Automatic eligibility and topology validation happen in each local launcher
before starting its first bound subprocess, using freshly discovered topology.
The mapping must cover all visible GPUs and local workers, and each mapped NUMA
node must have CPUs. The resolved decision and mapping are passed to spawned
children, so an already-bound EngineCore does not repeat detection under its
restricted CPU affinity.
PCP workers use the full TP × PCP × PP shard size for local DP GPU offsets;
EngineCore's CPU affinity covers all workers in its shard.
Multi-node multiprocessing launchers resolve their own host-local mapping;
NUMA node IDs are never interpreted as cluster-wide IDs.

Before each bound launch, vLLM probes the selected policy with
`numactl <args> true`. If CPU-and-memory binding is rejected, it retries with
CPU-only binding; if that is also rejected, the subprocess starts unbound.
Logs report the selected policy or fallback. If `--preferred-many` is unsupported,
automatic mode falls back to CPU-only binding, never strict memory binding.
These probes test policy acceptance, not future allocation capacity.

These `--numa-bind*` options only apply to GPU execution processes. They do not
configure the CPU backend's separate thread-affinity controls. Automatic
GPU-to-NUMA detection is currently implemented for CUDA/NVML-based as well as
ROCM-based platforms; other GPU backends must provide explicit binding lists if
they use these options.

`--numa-bind-nodes` takes one non-negative NUMA node index per visible GPU, in
the same order as the GPU indices.
`--numa-bind-cpus` takes one `numactl` CPU list per visible GPU, in the same
order as the GPU indices. Each CPU list must use
`numactl --physcpubind` syntax such as `0-3`, `0,2,4-7`, or `16-31,48-63`.

```bash
# Require binding, auto-detecting NUMA nodes for visible GPUs
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 4 \
  --numa-bind

# Explicit NUMA-node mapping
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 4 \
  --numa-bind \
  --numa-bind-nodes 0 0 1 1

# Explicit CPU pinning, useful for PCT or other high-frequency core layouts
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --tensor-parallel-size 4 \
  --numa-bind \
  --numa-bind-nodes 0 0 1 1 \
  --numa-bind-cpus 0-3 4-7 48-51 52-55
```

Notes:

- The CLI defaults to `spawn` when `VLLM_WORKER_MULTIPROC_METHOD` is unset. Automatic NUMA binding never changes the start method: if it is `fork`, default binding stays off. Python API usage normally defaults to `fork`; set `VLLM_WORKER_MULTIPROC_METHOD=spawn` to allow binding and follow Python's `if __name__ == "__main__":` requirements.
- Automatic memory preference permits allocations on other NUMA nodes when local memory is unavailable. Explicit `--numa-bind` still uses `--membind`, which restricts host allocations to the selected nodes; for host-memory-heavy setups (e.g. large CPU KV offload), avoid explicit strict binding if workers need memory from other nodes. The policy probes do not check allocation capacity or container memory limits.
- Automatic detection relies on NVML (CUDA) or amdsmi (ROCm) and NUMA support from the host. If it cannot determine the mapping reliably, default mode starts unbound; pass `--numa-bind-nodes` to provide a mapping explicitly.
- Explicit `--numa-bind-nodes` and `--numa-bind-cpus` values must be valid `numactl` inputs. vLLM does a small amount of validation, but the effective binding semantics are still determined by `numactl`.
- The current implementation binds GPU execution processes such as `EngineCore` and multiprocessing workers. It does not apply NUMA binding to frontend API server processes or the DP coordinator.
- Ray actors are not bound by the multiprocessing executable wrapper. Enabling automatic NUMA binding for Ray requires a separate actor-launch implementation.
- In containerized environments, NUMA policy syscalls may require extra permissions, such as `--cap-add SYS_NICE` when running via `docker run`.

### CPU Backend Thread Affinity

!!! note "Upstream CPU-backend reference"
    This subsection concerns a CPU inference backend removed from Nabla.
    CPU resources used for CUDA scheduling or Engram offload are described
    separately below; they do not enable CPU model execution.

The CPU backend uses a different mechanism from `--numa-bind`. CPU execution is
configured through CPU-specific environment variables such as
`VLLM_CPU_OMP_THREADS_BIND`, `VLLM_CPU_NUM_OF_RESERVED_CPU`, and
`CPU_VISIBLE_MEMORY_NODES`, rather than the GPU-oriented `--numa-bind*` CLI
options.

By default, `VLLM_CPU_OMP_THREADS_BIND=auto` derives OpenMP placement from the
available CPU and NUMA topology for each CPU worker. To override the automatic
policy, set `VLLM_CPU_OMP_THREADS_BIND` explicitly using the CPU list format
documented for the CPU backend, or use `nobind` to disable this behavior.

For the current CPU backend setup and tuning guidance, see:

- [Related runtime environment variables](../getting_started/installation/cpu.md)
- [How to decide `VLLM_CPU_OMP_THREADS_BIND`](../getting_started/installation/cpu.md)

The GPU-only `--numa-bind`, `--numa-bind-nodes`, and `--numa-bind-cpus` options
do not configure CPU worker affinity.

### Batch-level DP for Multi-Modal Encoders

By default, TP is used to shard the weights of multi-modal encoders just like for language decoders,
in order to reduce the memory and compute load on each GPU.

However, since the size of multi-modal encoders is very small compared to language decoders,
there is relatively little gain from TP. On the other hand, TP incurs significant communication
overhead because of all-reduce being performed after every layer.

Given this, it may be advantageous to instead shard the batched input data using TP, essentially
performing batch-level DP. This has been shown to improve the throughput and TTFT by around 10% for
`tensor_parallel_size=8`. For vision encoders that use hardware-unoptimized Conv3D operations,
batch-level DP can provide another 40% improvement compared to regular TP.

Nevertheless, since the weights of the multi-modal encoder are replicated across each TP rank,
there will be a minor increase in memory consumption and may cause OOM if you can barely fit the model already.

You can enable batch-level DP by setting `mm_encoder_tp_mode="data"`, for example:

```python
from vllm import LLM

llm = LLM(
    model="Qwen/Qwen2.5-VL-72B-Instruct",
    tensor_parallel_size=4,
    # When mm_encoder_tp_mode="data",
    # the vision encoder uses TP=4 (not DP=1) to shard the input data,
    # so the TP size becomes the effective DP size.
    # Note that this is independent of the DP size for language decoder which is used in expert parallel setting.
    mm_encoder_tp_mode="data",
    # The language decoder uses TP=4 to shard the weights regardless
    # of the setting of mm_encoder_tp_mode
)
```

!!! important
    Batch-level DP is not to be confused with API request-level DP
    (which is instead controlled by `data_parallel_size`).

Batch-level DP needs to be implemented on a per-model basis,
and enabled by setting `supports_encoder_tp_data = True` in the model class.
Regardless, you need to set `mm_encoder_tp_mode="data"` in engine arguments to use this feature.

Known supported models (with corresponding benchmarks):

- dots_ocr (<https://github.com/vllm-project/vllm/pull/25466>)
- GLM-4.1V or above (<https://github.com/vllm-project/vllm/pull/23168>)
- InternVL (<https://github.com/vllm-project/vllm/pull/23909>)
- Kimi-VL (<https://github.com/vllm-project/vllm/pull/23817>)
- Llama4 (<https://github.com/vllm-project/vllm/pull/18368>)
- MiniCPM-V-2.5 or above (<https://github.com/vllm-project/vllm/pull/23327>, <https://github.com/vllm-project/vllm/pull/23948>)
- Qwen2-VL or above (<https://github.com/vllm-project/vllm/pull/22742>, <https://github.com/vllm-project/vllm/pull/24955>, <https://github.com/vllm-project/vllm/pull/25445>)
- Step3 (<https://github.com/vllm-project/vllm/pull/22697>)

## Input Processing

### fastokens Backend

By default vLLM uses the standard Hugging Face `tokenizers` library to power
the fast tokenizer. For BPE tokenizers (Qwen, Llama, DeepSeek, GPT-OSS, etc.)
you can switch to the [fastokens](https://github.com/crusoecloud/fastokens)
Rust backend, a drop-in replacement that's substantially faster on
encode/decode and on streaming detokenization. `VLLM_USE_FASTOKENS` is
available in vLLM v0.23.0 and later. If your installed vLLM version does not
recognize the environment variable, upgrade vLLM before enabling the override:

```console
VLLM_USE_FASTOKENS=1 vllm serve Qwen/Qwen3-8B
```

Equivalent in the offline API:

```python
import os
os.environ["VLLM_USE_FASTOKENS"] = "1"

from vllm import LLM
llm = LLM(model="Qwen/Qwen3-8B")
```

The `fastokens` Python package (>= 0.3.5) must be installed; if it isn't, or
is older, vLLM raises a clear `ImportError` at tokenizer load. The override applies to
any `--tokenizer-mode` that ends up loading an HF fast tokenizer (`hf`,
`deepseek_v32`, `deepseek_v4`, …). Models that don't use the HF
fast tokenizer (`mistral`, `kimi_audio`) ignore the flag.

Tokenizer-bound workloads — long shared prefixes, bursty short prompts,
batch detokenization — see the largest wins. If your bottleneck is GPU
prefill/decode, the tokenizer change is unlikely to be visible end-to-end.

### Parallel Processing

You can run input processing in parallel via [API server scale-out](../serving/data_parallel_deployment.md#internal-load-balancing).
This is useful when input processing (which is run inside the API server)
becomes a bottleneck compared to model execution (which is run inside engine core)
and you have excess CPU capacity.

```console
# Run 4 API processes and 1 engine core process
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --api-server-count 4

# Run 4 API processes and 2 engine core processes
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --api-server-count 4 -dp 2
```

!!! note
    API server scale-out is only available for online inference.

!!! warning
    By default, 8 CPU threads are used in each API server to load media items (e.g. images)
    from request data.

    If you apply API server scale-out, consider adjusting `VLLM_MEDIA_LOADING_THREAD_COUNT`
    to avoid CPU resource exhaustion.

!!! note
    API server scale-out disables [multi-modal IPC caching](#ipc-caching)
    because it requires a one-to-one correspondence between API and engine core processes.

    This does not impact [multi-modal processor caching](#processor-caching).

## Multi-Modal Caching

Multi-modal caching avoids repeated transfer or processing of the same multi-modal data,
which commonly occurs in multi-turn conversations.

### Processor Caching

Multi-modal processor caching is automatically enabled
to avoid repeatedly processing the same multi-modal inputs in `BaseMultiModalProcessor`.

### IPC Caching

Multi-modal IPC caching is automatically enabled when
there is a one-to-one correspondence between API (`P0`) and engine core (`P1`) processes,
to avoid repeatedly transferring the same multi-modal inputs between them.

#### Key-Replicated Cache

By default, IPC caching uses a **key-replicated cache**, where cache keys exist
in both the API (`P0`) and engine core (`P1`) processes, but the actual cache
data resides only in `P1`.

#### Shared Memory Cache

When multiple worker processes are involved (e.g., when TP > 1), a
**shared-memory cache** is more efficient. This can be enabled by setting
`mm_processor_cache_type="shm"`. In this mode, cache keys are stored
on `P0`, while the cache data itself lives in shared memory accessible by all
processes.

### Configuration

You can adjust the size of the cache by setting the value of `mm_processor_cache_gb` (default 4 GiB).
A processed item larger than this budget is served uncached (with a warning)
instead of failing engine startup; raise `mm_processor_cache_gb` if you want
those items cached.

With processor-only caching, a request can contain more processed multi-modal
data than the cache budget. Cached tensors and prompt updates needed by the
request remain referenced while its inputs are merged, even if they are evicted
from the LRU. The budget limits cache storage, not transient per-request memory.

If you do not benefit much from the cache, you can disable both IPC
and processor caching completely via `mm_processor_cache_gb=0`.

Examples:

```python
# Use a larger cache
llm = LLM(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    mm_processor_cache_gb=8,
)

# Use a shared-memory based IPC cache
llm = LLM(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    tensor_parallel_size=2,
    mm_processor_cache_type="shm",
    mm_processor_cache_gb=8,
)

# Disable the cache
llm = LLM(
    model="Qwen/Qwen2.5-VL-3B-Instruct",
    mm_processor_cache_gb=0,
)
```

### Cache Placement

Based on the configuration, the content of the multi-modal caches on `P0` and `P1` are as follows:

| mm_processor_cache_type | Cache Type | `P0` Cache | `P1` Engine Cache | `P1` Worker Cache | Max. Memory |
| ----------------- | ----------- | ---------- | ---------- | ----------- | ----------- |
| lru | Processor Caching | K + V | N/A | N/A | `mm_processor_cache_gb * data_parallel_size` |
| lru | Key-Replicated Caching | K | K + V | N/A | `mm_processor_cache_gb * api_server_count` |
| shm | Shared Memory Caching | K | N/A | V | `mm_processor_cache_gb * api_server_count` |
| N/A | Disabled | N/A | N/A | N/A | `0` |

K: Stores the hashes of multi-modal items
V: Stores the processed tensor data of multi-modal items

## CPU Resources for GPU Deployments

vLLM V1 uses a multi-process architecture (see [V1 Process Architecture](../design/arch_overview.md#v1-process-architecture)) where each process requires CPU resources. Underprovisioning CPU cores is a common source of performance degradation, especially in virtualized environments.

### Minimum CPU Requirements

For a deployment with `N` GPUs, there are at minimum:

- **1 API server process** -- handles HTTP requests, tokenization, and input processing
- **1 engine core process** -- runs the scheduler and coordinates GPU workers
- **N GPU worker processes** -- one per GPU, executes model forward passes

This means there are always at least **`2 + N` processes** competing for CPU time.

!!! warning
    Using fewer physical CPU cores than processes will cause contention and significantly degrade throughput and latency. The engine core process runs a busy loop and is particularly sensitive to CPU starvation.

The minimum is `2 + N` physical cores (1 for the API server, 1 for the engine core, and 1 per GPU worker). In practice, allocating more cores improves performance because the OS, PyTorch background threads, and other system processes also need CPU time.

!!! important
    Please note we are referring to **physical CPU cores** here. If your system has hyperthreading enabled, then 1 vCPU = 1 hyperthread = 1/2 physical CPU core, so you need `2 x (2 + N)` minimum vCPUs.

### Data Parallel and Multi-API Server Deployments

When using data parallelism or multiple API servers, the CPU requirements increase:

```console
Minimum physical cores = A + DP + N + (1 if DP > 1 else 0)
```

where `A` is the API server count (defaults to `DP`), `DP` is the data parallel size, and `N` is the total number of GPUs. For example, with `DP=4, TP=2` on 8 GPUs:

```console
4 API servers + 4 engine cores + 8 GPU workers + 1 DP coordinator = 17 processes
```

### Performance Impact

CPU underprovisioning particularly impacts:

- **Input processing throughput** -- tokenization, chat template rendering, and multi-modal data loading all run on CPU
- **Scheduling latency** -- the engine core scheduler runs on CPU and directly affects how quickly new tokens are dispatched to the GPU workers
- **Output processing** -- detokenization, networking, and especially streaming token responses use CPU cycles

If you observe that GPU utilization is lower than expected, CPU contention may be the bottleneck. Increasing the number of available CPU cores and even the clock speed can significantly improve end-to-end performance.

## Attention Backend Selection

vLLM supports multiple attention backends optimized for different hardware and use cases. The backend is automatically selected based on your GPU architecture, model type, and configuration, but you can also manually specify one for optimal performance.

For detailed information on available backends, their feature support, and how to configure them, see the [Attention Backend Feature Support](../design/attention_backends.md) documentation.

## Qwen Shared-Expert Gate on Hopper

Qwen MoE shared experts keep the original gate module and GEMM. On Hopper,
contiguous BF16 output rows with a BF16 scalar gate use a fused sigmoid and
multiply for 1–8 padded model rows and up to 4096 output columns. The sigmoid
result is rounded to BF16 before the product, preserving the eager sequence's
intermediate dtype.

Selection is automatic. Larger batches, other devices or dtypes, strided
inputs, compilation and `VLLM_BATCH_INVARIANT=1` retain the eager scalar gate
path. Existing same-shaped attention gates keep their previous arithmetic.
No gate module hooks, quantization methods or GEMM backend are bypassed.

The shared-gate direction follows
[SGLang #26727](https://github.com/sgl-project/sglang/pull/26727) and the existing
[vLLM #43190](https://github.com/vllm-project/vllm/pull/43190). This adaptation
keeps the dot product outside the fusion. Compare the complete gate chain with:

```bash
uv pip install 'cupti-python==13.5.0'
.venv/bin/python benchmarks/kernels/benchmark_shared_expert_gate.py \
  --num-tokens 1 8 32 64 128 129 1024 --output-json gate-results.json
```

The benchmark uses real `ReplicatedLinear`, CUDA graph replay and cold-L2
CUPTI timing. It measures the gate chain; serving performance requires a
separate model and request benchmark.

The [Qwen H100 serving report](../benchmarks/nabla-vllm/qwen-shared-gate-20261125.md)
records the incremental benefit over the already-fused H100 MoE baseline,
four process arms, fixed quality checks and all request shapes.

## H20 Qwen4Exp FP8 QSA kernels

On NVIDIA H20 (SM90, 78 SMs), native E4M3 QSA KV caches use an eight-warp
split-K launch for 1–7 query rows when a rank has six query heads, head dimension
256 and 1600-token cache pages with packed logical selections. Externally
resolved physical selections, eight or more rows, other head/page shapes,
BF16 caches and other devices retain their existing launch tables. Warmup
includes the same specialization as runtime.

The FP8 indexer scorer uses query tile 16, eight KV tiles per CTA and aligned
visible-prefix stores for four 128-dimensional query heads, 400-token cache
pages, 1–4096 scored rows, query offset zero and one or two requests. Other
shapes and offset windows retain the original scorer. Invisible logits remain
undefined. The packed attention selection count remains authoritative during
CUDA Graph replay, including partial final tiles.

These choices were selected through 80 candidate evaluations per phase bucket
on one H20. Against the frozen operator baseline from `7a2fbe18e2` with the
live-selection-count correction, independent holdout matrices measured 1.155× for
small prefill attention, 1.092× for decode, 1.074× for mixed attention and
1.361× for indexer prefill. Each matrix was evaluated separately with CUPTI,
CUDA Graph and L2 refreshed before every replay. They are operator results;
H100, complete-model quality and P/D serving performance have not been validated
for this change. These measurements are not a comparison against the current
repository parent; `benchmarks/kernels/benchmark_qsa_h20_fp8.py` provides that
comparison. No new flag or environment variable is required.
