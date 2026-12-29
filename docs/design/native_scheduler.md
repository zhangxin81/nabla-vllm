# Native scheduling and model cache policies

The experimental Rust scheduler owns request order, token progress and the KV
block tables. Python builds the resolved layout once and uses PyO3 to exchange
worker plans and model outputs in batches. Allocation, scheduling and token
commit run without the GIL. The worker protocol and GPU tensors are unchanged.

```bash
nabla-vllm serve "$MODEL" \
  --scheduler-cls vllm.v1.core.sched.native.NativeScheduler \
  --no-async-scheduling --no-enable-prefix-caching
```

This path runs synchronous FCFS with fixed speculative width, local KV, or
CUDA NIXL Push when every model KV group participates in the transfer. P keeps
the source pages until the worker reports send completion. D does not
schedule compute until every worker has confirmed receipt; cancelling a
request does not release its destination pages before that confirmation.
Push addresses the request and its page tables directly, without generating
Python prompt-block hashes.
Asynchronous scheduling, Qwen prefix caching and other KV connectors still
use the default Python scheduler. Select the scheduler at startup.

On a checkout already using a matching CUDA build, rebuild only the
scheduler extension when iterating on Rust. The frontend binary and CUDA
extensions stay as they are:

```bash
uv pip install -r requirements/build/rust.txt
.venv/bin/python tools/build_rust.py --release --scheduler-only
```

- **Qwen3.8-Flash-Next:** QSA KV and compressed index pages use logical token
  coordinates. The raw-key ring owns one block until request retirement. GDN
  and PLE group lifetimes use their own recurrent state and speculative block
  counts. Rejected drafts roll back the committed boundary before reclamation.
- **DeepSeek-V4.1-Flash:** compressed MLA and index pages use the existing
  shared-table plan, so a consumer layer does not allocate another copy.
  With local `--enable-prefix-caching` and `--swa-bounded-replay`, Rust
  hashes token blocks and shares committed compressed pages. Each hit
  replays the last sliding window in private pages, and the compressor ring
  remains request-local. Native prefix caching uses local SHA-256 identities
  and cannot be combined with P/D.

Compilation stays independent of the scheduler. The existing FX partitions,
Inductor passes and CUDA Graphs keep their semantic boundaries. Use the
[piecewise compile trace](debug_vllm_compile.md#identify-which-piecewise-artifacts-were-reused)
to compare cold compilation, artifact reuse and exact-size dispatch before
changing a lowering. To try the model regions independently of the scheduler,
pass `--compilation-config '{"compile_model_regions": true}'`, keeping the
rest of the compilation configuration the same in every arm. This works
with the models' default breakable CUDA graphs: the runner still captures
the model, and Inductor only lowers the selected tensor regions.
Qwen3.8 compiles the PLE residual additions when using sequence parallelism;
DeepSeek-V4.1 compiles the final stream collapse and RMSNorm on its ordinary
decoder path. Collective operations, attention and KV writes remain outside
both regions. Inductor keeps these regions' intermediate BF16 rounding
without changing the policy for the rest of the model. DeepSeek also
preserves the selected RMSNorm backend's weight-multiply precision:
`vllm_c` multiplies in FP32, while `native` rounds to the weight dtype first.
Other RMSNorm providers keep the existing path. Omit the option to keep
the existing implementations.

## Compare service performance

Run the same checkpoint on the same ranks with identical requests, eager/graph
settings, sampling and KV capacity. Start with four arms: neither option,
native scheduler only, compiled regions only, and both. Keep async scheduling
and prefix caching off in every arm. Use fresh service processes and alternate
arm order on repeated runs so startup and cache effects are visible.

For DeepSeek prefix replay, run a separate pair with prefix caching and
bounded replay enabled in both arms. Warm the same prefix in each service
and check that the replayed rows rebuild only private KV.

For P/D, use `NixlPushConnector` and the same
[Push proxy](https://github.com/zhangxin81/nabla-vllm/blob/main/examples/disaggregated/disaggregated_serving/disagg_proxy_pushconnector_demo.py)
in every arm. Pull-mode results are not a baseline for this comparison.
`benchmarks/specialized/serve_matrix.py` measures throughput, TTFT, TPOT, ITL
and failures. Run its `--greedy-only` token check on the baseline and each
candidate before comparing load curves. Record checkpoint, dtype, rank
placement, resolved KV layout and compilation traces with each run.
