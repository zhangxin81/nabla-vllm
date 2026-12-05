# nabla-vllm downstream PR integration

The cache-ownership refactor was reverted after v0.1.0. Native pool sizing,
PLE/GDN folding, shared byte admission, checkpoint-policy extraction and
covering-region cache adaptations below describe the historical integration.
The current cache runtime restores upstream `8e45c458f6`; kernel and IPC
contributions remain. See [current cache policy](specialized_hybrid_cache.md).

PRs screened after v0.1.0, whether ported, rejected after H100 measurement or
ruled out by source comparison, are recorded in the
[upstream PR intake log](nabla_vllm_upstream_intake.md).

The current integration uses upstream baseline
`8e45c458f619dbabff879c0f53c58fd9f296e983`. The original specialization used
`898a7c68c2d1e869ebde2ce25ffbfc1e253bf0b4`. Source PRs are pinned
below so later upstream updates can be compared without importing an old branch's
unrelated history. It does not merge or modify the upstream PRs.

## Source revisions

| Upstream PR | Source head | Downstream behavior |
| --- | --- | --- |
| [#67468](https://github.com/vllm-project/vllm/pull/67468) | `293757b4e919d12e750591ad9bba15983ae2be54` | Native small-head BF16 FlashMLA dispatch on the measured H20/H100 configurations; other cutoffs retained. |
| [#43594](https://github.com/vllm-project/vllm/pull/43594) | `fadc6e752e92ab10603a7de1d2f68479c7fea866` | Batched native context KV writes for the DFlash family, with per-layer mappings and backend fallback. |
| [#65136](https://github.com/vllm-project/vllm/pull/65136) | `d99c7cb54b86c11c051fc825941e0b6924e7c6a6` | Development-mode prefix reset through every configured toy-proxy backend, with authentication and partial failure reporting. |
| [#65639](https://github.com/vllm-project/vllm/pull/65639) | `a7ae623ae938e61d5385d7349581dcc12c3b0e39` | Opt-in same-host CUDA IPC pulls with stream dependencies and descriptor alias coalescing. |
| [#41115](https://github.com/vllm-project/vllm/pull/41115) | `094be7739a29924f0fb297c06528070d50aeea44` | Shape-aware per-token FP8 launch sizes and direct-op argument validation. Shared-memory row caching remains disabled. |
| [#42301](https://github.com/vllm-project/vllm/pull/42301) | `f328e7925aec7899314ee1f0f38df8dc885ae5dd` | Already covered by upstream [#64425](https://github.com/vllm-project/vllm/pull/64425), commit `914d61fc538a84e8487cb16fe8241a70f6f4bf9e`, present in this baseline. |
| [#65094](https://github.com/vllm-project/vllm/pull/65094) | `5c64c17f32d0cdce57120a7852472b3272d6846d` | Forward UCX backend parameters and synchronize agent access in both pull and push modes; retain independent region capacities. |
| [#64921](https://github.com/vllm-project/vllm/pull/64921) | `644f2acb4ce773746838c9dc85027657d62f39ca` | Keep DeepSeek V4.1 decoder replay disabled when the selected cut cannot be replayed. |
| [#67740](https://github.com/vllm-project/vllm/pull/67740) | `819fbdf5645e1c4f139bf81b741548bc31c22779` | SM100 QSA FP8 prefill with contiguous DeepGEMM logits, native compressed key addressing and bounded scratch planning. The shared metadata builder installs the plan. |
| [#68856](https://github.com/vllm-project/vllm/pull/68856) | `4c1896978a9173f4a9918eedf2ca7be345c7bc0c` | Preserve the existing SM90 router tuning and add an H100 CI job for its correctness suite. |
| [#64846](https://github.com/vllm-project/vllm/pull/64846) | `c17f9ce00a52fa7b5ce89ff25b02e6bb30722b51` | PDL launches for packed GDN decode, sigmoid gate, gated norm and Triton MoE. Each waits before its first read; no early dependent trigger. Gated norm is moved into the shared GDN package and connected to Qwen4Exp outside compilation. |
| [#64670](https://github.com/vllm-project/vllm/pull/64670) | `31c4f772dd375f4fd271b473688ce31f8e425adc` | Copy offloaded GDN warmup parameters to the cache device. Test a real Qwen GDN layer and retain the original CPU parameters. |
| [#69041](https://github.com/vllm-project/vllm/pull/69041) | `0230b05c3afa0498ea46d9e0df5dd055046804fc` | Default asynchronous generation rendering to four workers; preserve one for offline `LLM`, pooling and explicit overrides. `EngineArgs` mirrors the owning `ModelConfig` default. |
| [#69023](https://github.com/vllm-project/vllm/pull/69023) | `0d69deb811589538cd331157eface431993c47da` | Read the DSpark draft's native MegaMoE flag from its first FFN layer, matching the weight loader. Specialized DSpark remains disabled in the H100 serving comparison. |
| [#65606](https://github.com/vllm-project/vllm/pull/65606) | `68d75d9c767853283bfe407d60fc687beb608546` | Shard eligible SM90 BF16 QSA prefill rows on TP4/TP8 and exchange final indices. See [Qwen validation](../benchmarks/nabla-vllm/qwen-qsa-20261124.md) for H20/H100 serving gains, controls and P/D limits. |

### Closure-migration source revisions

These sources were adapted while moving the cache and model dependency closure.
They are source references, not claims that every source branch was merged in full.

| PR | Reviewed source head | Adaptation |
| --- | --- | --- |
| [#67756](https://github.com/vllm-project/vllm/pull/67756) | `1fa7a6fa767da17088d50804c9df611d23041d0c` | Keep capability and metadata inspection from creating inference CUDA contexts. |
| [#67171](https://github.com/vllm-project/vllm/pull/67171) | `2058125f42144b7a4ccb9b8106aa9117ac9a9915` | Use compatible state groups to fill packed-cache stride padding. |
| [#67173](https://github.com/vllm-project/vllm/pull/67173) | `e8197a70fa91e304abd8f7c9f62a37f1a6409116` | Keep token-slot caches at their native kernel block granularity. |
| [#61461](https://github.com/vllm-project/vllm/pull/61461) | `f1bee0714be1f1741a953eddc8aa4a637ca7603e` | Retain SM90 small-batch mHC dispatch. |
| [#66754](https://github.com/vllm-project/vllm/pull/66754) | `289b89a13ee431b01328dc502830f0ea45044907` | Delay sequence-parallel gather until after attention projection. |
| [#67712](https://github.com/vllm-project/vllm/pull/67712) | `2806929ad924d6db3ebead0352e09e088f04cc01` | Reuse prefill chunk metadata. |
| [#64661](https://github.com/vllm-project/vllm/pull/64661) | `899b088126c6aa8e4ed42f6363aac391a311d907` | Coalesce compatible covering regions with matching native stride and capacity. |
| [#67634](https://github.com/vllm-project/vllm/pull/67634) | `c9ba596634f2ea9d3a23f9855e39affe251ef159` | Bypass unhelpful small-SM90 HCSP work. |
| [#68440](https://github.com/vllm-project/vllm/pull/68440) | `483f44d178145c44fa2de6983447fd5a318d3141` | Fold compatible PLE/GDN groups and expose the transfer layout. |
| [#68423](https://github.com/vllm-project/vllm/pull/68423) | `05a66f215ae438a6fb9ab9a8df2b573eda840db2` | Retain InstantTensor 0.2.3 and the shared checkpoint row-reader requirements. |
| [#66045](https://github.com/vllm-project/vllm/pull/66045) | `5cc33a82d42b0d9928136fc00a22b9c23e9b82b7` | Keep target and draft expert placement distinct. |
| [#60874](https://github.com/vllm-project/vllm/pull/60874) | `7d1205b456379705de6c70a56cd91aa68e00afa2` | Bound compressed-logit scratch storage for the DeepSeek V4.1 indexer. |

The GDN overlap implementation from #64425 is retained. The retained Qwen NVIDIA caller
enables it outside `torch.compile`; the layer restricts overlap to compatible
cuBLAS projections, CUDA graph capture, and at most 256 tokens. LoRA and
ubatching retain serial execution. Reapplying #42301's older unconditional
stream overlap would remove these restrictions.

Closed PR [#39902](https://github.com/vllm-project/vllm/pull/39902) is superseded by
merged [#39904](https://github.com/vllm-project/vllm/pull/39904). Its changes are
already in the baseline.

## Adaptation to the current tree

NIXL descriptor handles remain owned by the current per-PP-stage structures.
Lease-expiry checks, source lifetime tracking, and M-RoPE initialization are
preserved. Protocol version **20** restores upstream shared-pool geometry while retaining
the IPC allocation metadata introduced in version 18.
P and D must run the same revision. IPC remains disabled unless both ends
explicitly opt in; see the
[NIXL usage guide](../features/nixl_connector_usage.md).

FP8 changes are applied to `csrc/quantization/w8a8/fp8/common.cu`, the current
location of the stable-ABI implementation. Other static and dynamic per-tensor
vectorized kernels are retained. Per-token launch sizes are 128 threads up to
hidden size 2048, 512 threads for hidden sizes at least 16384 on SM90+, and 256
otherwise. The direct op validates the scales' CUDA device, float32 dtype and
capacity, the output device, and a scalar float32 CUDA scale bound when supplied.

The DFlash documentation keeps the current DSpine instructions alongside the
context-write description. The proxy reset documentation keeps the current DCP
configuration rules.

## Validation scope

The results below describe the original integration. The combined runtime
has separate H100 serving evidence in the final baseline; historical passes
apply only to the revisions and paths named here.

Host validation uses the existing uv-managed Python environment and
`VLLM_TARGET_DEVICE=empty`. This mode has no inference backend.

```bash
HF_HUB_OFFLINE=1 VLLM_TARGET_DEVICE=empty .venv/bin/python -m pytest -q \
  tests/v1/core/test_prefix_caching.py \
  tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py \
  tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py \
  tests/v1/core/test_deferred_block_free.py

HF_HUB_OFFLINE=1 VLLM_TARGET_DEVICE=empty .venv/bin/python -m pytest -q \
  -m cpu_test \
  tests/v1/kv_connector/unit/test_nixl_connector.py \
  tests/v1/kv_connector/unit/test_nixl_desc_geometry.py \
  -k 'local_fastpath or local_ipc'

HF_HUB_OFFLINE=1 VLLM_TARGET_DEVICE=empty .venv/bin/python -m pytest -q \
  -m cpu_test tests/v1/kv_connector/unit/test_nixl_proxy.py \
  -k 'not real_backend'
```

The cache/prefix/deferred-free suites passed: **530 passed in 89.32s**. IPC
geometry and scheduler-selection tests passed: **6 passed, 583 deselected in
2.34s**. Peer replacement and lease lifecycle checks passed: **35 passed,
187 deselected in 6.43s**. PP receiving-role rejection tests passed after
installing the missing dependency: **8 passed, 214 deselected in 7.72s**.
Proxy HTTP tests passed: **10 passed, 2 deselected in 2.39s**.

The full NIXL CPU suites are not a passing validation of this environment.
Failures include hybrid-cache construction and host NUMA discovery. The
259 failing test IDs exactly match the failures on the pre-integration commit
`36e545952313efa58e2109ab6b1abe9f6b8668ba`. The initial candidate run also had
seven collection/setup errors from a missing test dependency. These are not a
full-suite pass, and these patches do not resolve the baseline failures.
Native-server reset coverage requires an inference-enabled installation and
model weights.

## Current combined-tree validation

The independent cache arena passed **475 passed in 183.14s (0:03:03)** on the
Linux H100 worker. The transfer-ratio regression subset passed **10 passed,
222 deselected, 17 warnings in 45.10s**. These precede the latest PDL addition.
The current host admission regression command was:

```bash
VLLM_TARGET_DEVICE=empty HF_HUB_OFFLINE=1 .venv/bin/python -m pytest \
  --confcutdir=tests/v1/core tests/v1/core/test_prefix_caching.py -q \
  -k 'state_slots_and_token or overlapping_allocation or arena_admission or admission_plan_survives or live_state_references or byte_ranges_reject or native_cache_manager or arena_reserves or native_gdn_import'
```

Result: **12 passed, 238 deselected in 12.91s**. Both the loaded GDN state and
the first writable decode state participate in one admission plan.

The added interleaving stress test performs 1,000 page/state allocation,
reference and release operations, independently checking live byte ownership
and overlapping cached-entry eviction. With the admission regressions:
**13 passed, 238 deselected in 10.51s**.

After the PDL addition and shared gated-norm migration, the existing packed
decode, gated-norm and sigmoid-gate suites plus native byte-copy/zeroing tests
passed on H100: **63 passed, 83 deselected in 32.03s**. The 83 deselections are
the unrelated attention utilities in the same worker file; no failing case was
removed or skipped. The first run exposed 17 imports of the deleted Qwen3.5
norm module. Their imports now exercise the shared GDN implementation, retaining
the original exact and FP8 assertions.

The full Triton MoE suite passed on H100: **991 passed, 331 skipped, 3 warnings
in 397.54s (0:06:37)**. Skipped cases retain their existing platform and
configuration requirements; these are not validation of the skipped hardware.

The GDN offload warmup regression constructs a real Qwen GDN layer, binds a
CUDA cache and checks that CPU parameters reach warmup on that device without
changing their values. On the pre-fix source it failed at the device assertion:
**1 failed, 3 deselected in 7.47s**. With #64670 the warmup file passed:
**2 passed, 2 skipped in 9.17s**; the two skipped cases require ROCm.

Expanded gated-norm coverage uses 4/12/24/48 value heads, FP32/BF16 norm
weights and 1/37/63/64/65/129 token rows. It exposed a reduction-layout
change: the shared kernel selected its row tile from tokens instead of
`tokens * value_heads`, which the replaced FLA operation uses. Before the
fix: **47 failed, 145 passed, 10 deselected in 81.69s (0:01:21)**. With the
original tile selection restored, the whole norm suite passed:
**202 passed in 82.77s (0:01:22)**. No tolerance or equality assertion changed.

The metadata-only cache/prefix/deferred-free run initially failed model
inspection because FLA detected the available CUDA driver while the explicitly
selected platform was `empty`. GPU-name probing now requires the selected
CUDA platform, and the shared norm is imported only at layer construction.
After the fix: **284 passed in 46.15s**:

```bash
PYTHONPATH=<candidate-source> VLLM_TARGET_DEVICE=empty HF_HUB_OFFLINE=1 \
  .venv/bin/python -m pytest --confcutdir=<candidate-source>/tests/v1/core \
  <candidate-source>/tests/v1/core/test_prefix_caching.py \
  <candidate-source>/tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py \
  <candidate-source>/tests/v1/core/test_deferred_block_free.py -q
```

The stage17 Qwen H100 4P4D IPC diagnostic cancelled 12 requests, drained the
queues, served three follow-up requests and reset the prefix caches. The
strict direct-versus-P/D diagnostic had **12 token mismatches in 30 comparisons**.
Upstream `2aa47529f02bb34cf869c35c4345000fa2934c78` reproduced all 12 at exactly
the same comparison labels with prefix caching disabled. Comparing candidate
and upstream on the same paths and shapes produced identical token sequences
for every saved length case: 63, 64, 65, 127, 128, 129, 512, 4096 and 16384
input tokens, including 129/256 and 4096/256 input/output cases. The short
cases also had identical chosen-token logprobs; long-case maximum deltas were
0.00020–0.01840. The original strict diagnostic remains recorded as failed;
the matched-path comparison does not weaken it or establish batch invariance.
No throughput or release-readiness claim follows from these tests.

Real connector construction with an external NIXL backend recorder passed
**6 passed, 226 deselected, 17 warnings in 42.80s**:

```bash
PYTHONPATH=<candidate-source> HF_HUB_OFFLINE=1 .venv/bin/python -m pytest \
  <candidate-source>/tests/v1/kv_connector/unit/test_nixl_connector.py -q \
  -k 'ucx_backend_params or agent_is_synchronized'
```

## Community screening boundaries

The November 20 screening also considered the following proposals. Keeping a
proposal out of this integration does not assert that it has no benefit.

| PRs | Current disposition |
| --- | --- |
| #68636 | The change targets the older DeepSeek V4 attention specs. V4.1 already constrains SWA stride by the interleaved record sizes and indexer stride by its 256-byte requirement; do not substitute the older 576-byte constant. |
| #67593 and #67203 | Chunked WRITE uses `NixlPushConnector`, including a stacked protocol and scheduler change. The requested baseline uses `NixlConnector` pull; this needs a separate transfer validation and performance arm. |
| #46251 and #64611 | Alternative cache allocation designs; the independent native-stride arena already changes their ownership and worker assumptions. Importing them together would install competing allocation designs. |
| #58863, #67590, #64870, #64884, #65061, #65064, #65069 | RecoverSSM and batch-invariance stacks require a complete compatible dependency chain and model validation. They are not enabled by the greedy serving baseline. |
| #68291, #68366 | Mega gate / specialized decode proposals require architecture and parallel-layout validation; a PR title is insufficient evidence for the H100 TP4/EP4 baseline. |
| #68569 | Processed-logprob batch-invariance fix identified; the current diagnostic uses the default numerical mode, so this does not establish a fix for its divergence. |
| ROCm, XPU, CPU and unrelated model proposals | Outside the NVIDIA target-model dependency closure. |

Original PR benchmark results describe their original revisions and
environments; they do not establish speedups for the combined downstream tree.
The current combined-tree checks above supersede the original validation
scope only for the paths they exercise. Before deployment,
validate FP8 outputs and strided layouts, FlashMLA graph replay, DFlash context
writes and acceptance, and IPC output equivalence, concurrency, cancellation,
preemption, peer restart, block reuse, and transfer lifetime on the actual P/D
configuration. H20/H100/B200 coverage and both target models remain necessary.

## Final review and release gates

The cache review identified and fixed allocation-order dependence, the missing
writable GDN slot after an external import, null-region warmup, transfer
registration generation ordering, and parameter-device warmup. The worker
checks exercise native byte copies and zeroing. The stress test independently
accounts for live bytes after 1,000 interleaved allocation/reference/free/eviction
operations.

The second review found a gated-norm row-tile mismatch and eager FLA device
inspection on the metadata platform; both were corrected before the final
model comparison. It also removed a Cohere-only router import and its unused
model dependency, repaired the rendered model scope and NIXL protocol guide,
and made distribution/CLI/snapshot identity match `nabla-vllm`. The `vllm`
Python namespace and CLI alias remain so the existing CUDA and NIXL interfaces
keep their names.

On the earlier immutable `a74843081de800058ae80d8dac8483e7439057de` source, the
cache, partial-prefix, deferred-free and checkpoint-splitting command passed
**525 passed in 25.16s**:

```bash
PYTHONPATH=<candidate-source> VLLM_TARGET_DEVICE=empty HF_HUB_OFFLINE=1 \
  .venv/bin/python -m pytest --confcutdir=<candidate-source>/tests/v1/core \
  <candidate-source>/tests/v1/core/test_prefix_caching.py \
  <candidate-source>/tests/v1/core/prefix_cache/test_partial_prefix_cache_primitives.py \
  <candidate-source>/tests/v1/core/prefix_cache/test_partial_prefix_cache_hits.py \
  <candidate-source>/tests/v1/core/test_deferred_block_free.py \
  <candidate-source>/tests/v1/core/test_mamba_align_chunk_split.py -q
```

The benchmark dry run checks all 39 first-round cases, common seeds, greedy
sampling, request counts and absence of writes. Renamed-package installation
and both CLI aliases completed on the metadata platform; the version suite
passed **13 passed in 1.37s** (`.venv/bin/python -m pytest --confcutdir=tests
 tests/test_version.py -q`). GPU serving and throughput results are recorded in
the [H100 baseline](../benchmarks/nabla-vllm/h100-4p4d-20261120.md), with their
exact source revisions and remaining numerical/feature limitations.

Community screening is pinned to the fetched source revisions. Proposals for
other hardware, different quantization contracts, different connectors or
parallel layouts, and incomplete speculative/batch-invariance stacks are not
implicitly enabled. In particular, #65297/#66126 tune per-token/per-channel
scaled GEMMs; the two tested Qwen checkpoints use dynamic 128x128 block FP8.

PR #61121 requires common whole-row strides; the native arena's distinct group
strides must keep independent regions. #62343 applies to short Triton/FLA
prefills, while the measured Qwen setup selects FlashInfer prefill. #64161's
large shared-block heuristic is bypassed by native page/state sizing.

PRs #64893/#64364 depend on DSpark and specialized decode, and #66236 partitions rows
in pure TP rather than the measured TP4/EP4 layout. Their original measurements
do not establish a gain for this combination.

The SWA metadata migration additionally adapts
[#64253](https://github.com/vllm-project/vllm/pull/64253): same-spec causal
text decode groups build one leader and populate the sibling groups in one
Triton launch. Each sibling keeps its own physical table, slot mapping and
per-layer attention plan. DSpark/non-causal and image-window configurations
keep their existing builder path. The new H100 checks cover 3/128 requests,
contiguous/padded table strides, invalid rows, replay starts and CUDA graph
replay after inputs change: **4 passed, 36 deselected in 22.48s**. The H100
and B200 attention steps include the model-state source dependency.

The arena also removes the permanently reserved null byte region from each
native pool's free queue, avoiding repeated scans of unallocatable virtual IDs.
The native admission/reference/eviction regressions passed after this change:
**13 passed, 238 deselected in 11.94s**.

Additional source-contract checks distinguish proposals from changes active in
the measured runtime. PR #57235 changes the retired MRV1 runner and Qwen3.5;
the retained MRV2 runner has a separate batch-sharded local-logit implementation
and does not consume that PR's `get_top_tokens` contract.
PR #63329's grouped Humming WO-A implementation targets an older projection
contract; the current V4.1 projection calls `grouped_forward`.
PR #68291 widens Mega Gate's hardware gate only for explicitly selected native
MegaMoE backends. PRs #56982 and #63516 change SM100 block-FP8 dispatch, requiring
Blackwell validation before their original measurements can support a claim
for this tree. None of these source changes is treated as a measured H100
TP4/EP4 improvement merely from its title.

The supplemental community scan reviewed PRs updated since 2026-11-20.
[#69008](https://github.com/vllm-project/vllm/pull/69008), source
`217ae8fefeee535a5df14014e5002971f95f5b35`, changes mixed DRAM/VRAM
HiSparse MLA/Mamba transfers. The measured target caches are all in VRAM;
Engram CPU weight offload does not create a host KV region. The patch is not
applied to the native independent-capacity descriptor implementation without
an applicable mixed-memory transfer validation.
[#68908](https://github.com/vllm-project/vllm/pull/68908), source
`83807439fa5dbb892ea60be69c23ad21df0ec908`, changes partial-tail accounting
in `OffloadingConnector`, outside the selected NIXL serving path. Neither PR
is counted as an integrated or measured improvement.

The renderer regression uses a real saved Qwen config and `EngineArgs` rather
than a replaced constructor. Its unset-default assertion failed on the
pre-change configuration: **1 failed, 2 passed, 12 deselected in 37.03s**.
With the default adaptation: **3 passed, 12 deselected in 35.90s**. The Mac
attempt stopped at collection because `torchvision` was absent; the results
above are from the Linux environment. The final controlled serving comparison
sets `--renderer-num-workers 4` on both upstream and downstream. Historical
renderer-one diagnostics retain their original configuration and provenance.
The existing DSpark end-to-end regression requires four SM103 GPUs; H100
results do not validate that specialized path.

The actual offline entrypoints were also validated on H100 with a small
two-layer Qwen GDN/QSA model and dummy weights. `LLM` resolved the default to
one worker; `LLM.from_engine_args` also resolved its unset value to one; an
explicit eight remained eight. Each generated one requested token. Initial
validation-only configuration errors (`tokenizer_mode=skip` selecting an
unregistered renderer, and an unset GDN output gate) were corrected; their
logs remain separate. These checks establish entrypoint behavior, not quality.

The subsequent ROCm closure removal deletes MoRIIO registration, runtime,
proxy, tests and AMD disaggregation jobs (45 files, 21,833 deleted lines).
NIXL pull/push resolution and exact zeroed CPU buffer sizes 0/1/4095/4096/4097
were checked through real objects. Native byte-copy/zeroing GPU tests passed:
**4 passed, 83 deselected in 22.56s**. The original contributor credits remain.

The coordinator's empty-allocation path preserves full byte reservations for
every allocation and prefix hit. The existing real manager regression now
also checks a page-internal continuation before the next page/state boundary.
On frozen `2f988fa77a557eba6e1eab57586c2708bbdbc844`, the full cache suites
passed **528 passed in 26.59s**. Real serving traces and continuing performance
measurements are recorded in the H100 baseline; no unmeasured gain is claimed.

The subsequent native placement change `b1e3f20751` uses soft per-stride address
cursors without reserving family quotas. A growing family can still borrow
the shared free budget. The complete cache suites passed **529 passed in
24.50s**. The forward byte-ownership test now uses a mixed decode/prefill shape
to exercise noncontiguous IDs after clustering, retaining all 320-byte
disjointness, zeroing, restore and neighbor checks: **19 passed in 9.75s**.
The H100 baseline records the paired serving diagnosis separately from the
final matrix. Historical source checks remain historical evidence.

## v0.1.0 measured runtime

The main throughput matrix is fixed at `b1e3f20751cd7cd602c8d7df896bd33a63e781f0`:
801 valid cases and 58,248 measured requests. Candidate prefix runs were
remeasured at `0d42cd781e6330ced5f4d7807308abbb8351d2fe` after repairing the
zero-hit changed-suffix replay. That matrix contains 162 cases, 4,752 measured
requests and nine final direct-prefill probes. Upstream and the common client
remain at `8e45c458f619dbabff879c0f53c58fd9f296e983`. The historical Qwen upstream
prefix arm was resumed unchanged; the failed b1 candidate prefix arm is excluded.

The sparse native policy now retains completed prefill chunk boundaries in
both state and sliding-window groups. The two-variant base regression failed:
**2 failed, 255 deselected in 19.51s**. On frozen 0d42cd781e, the cache,
partial-prefix, deferred-free and checkpoint-splitting command above passed:
**531 passed in 24.72s**. Final candidate Qwen probes reused 8,192 of 8,448 queried
tokens; upstream Qwen reused 8,000. All three DeepSeek paths reused 8,192.
No throughput row or exact-token assertion was weakened to obtain these results.

The measured runtime's C/CUDA sources and CMake pins are unchanged from b1.
Twelve native libraries and 969 CMake-installed dependency-package files were
reused with identical hashes. A first startup missing those generated packages
failed before measurements and is retained as an environment failure. Later
project-identity and data commits do not alter the frozen runtime.

The complete result includes negative evidence. DeepSeek cache-enabled unique
8448/128 input/output at concurrency 32 has a NIXL three-round mean throughput
ratio of **0.8408**; IPC is **0.9639**. Selected NIXL descriptors grew 7.55x for
similar transferred bytes in the third run. Preparation/control costs require
further profiling; this stable regression remains unresolved. Main-matrix
DeepSeek exact-token checks also remain failed (18/24 mismatches per candidate
arm, with upstream repeat instability reproduced). No quality evaluation was
performed. The final baseline records source boundaries, latency, variability,
absolute throughput, raw requests and the retained failures.
