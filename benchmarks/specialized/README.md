# Target-model serving matrix

`serve_matrix.py` runs against a healthy, already configured P/D proxy. It
uses the installed vLLM benchmark CLI, preserves detailed request results and
refuses to mix different experiment manifests in one result directory.

The intended topology is eight H100s: GPUs 0–3 for prefill and GPUs 4–7 for
decode, with TP=4, EP=4, DP=1 and PP=1 on each side. Both sides must use the
same source revision and `NixlConnector` protocol. For the same-host IPC arm,
both sides set `kv_connector_extra_config.enable_local_fastpath=true`.

Start the servers with the recorded model-specific settings and close the
prefix cache for the main matrix. Set `PYTHONPATH` to one fixed benchmark
client source for all arms. The manifest should record server/client source
SHAs, model fingerprints, dependency versions, hardware, sampling and server
arguments. At minimum the runner consumes this model mapping:

```json
{
  "models": {
    "qwen": {"weight_path": "/models/qwen"},
    "deepseek": {
      "weight_path": "/models/deepseek",
      "tokenizer_mode": "deepseek_v41"
    }
  }
}
```

The keys must match `--served-model-name`. Use a new output root whenever
sources, checkpoints or other experiment conditions change:

```bash
.venv/bin/python benchmarks/specialized/serve_matrix.py \
  --manifest experiment.json --output-root results/new-experiment \
  --model qwen --arm upstream_nixl --round 1
```

The current cache-rollback comparison uses two distinct checkpoints and four
arms: `upstream_nixl`, `nabla_initial_nixl`, `nabla_initial_ipc` and
`nabla_default_nixl`. The two historical Qwen FP8 directories have identical
weight fingerprints; they do not define different model precisions. Record
each arm's source SHA and connector settings in the manifest.

Repeat for all four arms and both models. Round 1 has 39 cases per arm/model.
Rounds 2 and 3 select concurrency 1, 8 and
the smallest concurrency reaching 95% of the upstream round-1 peak for each
input/output shape. The selected points are shared across arms.

```bash
.venv/bin/python benchmarks/specialized/serve_matrix.py \
  --manifest experiment.json --output-root results/new-experiment \
  --model qwen --arm nabla_initial_ipc --round 2
```

For a matched A/B, set `workloads` under the model to repeat the same
points in every round instead of selecting saturation points from round 1:

```json
"workloads": [
  {"input_tokens": 1024, "output_tokens": 256, "concurrency": [1, 8, 32]},
  {"input_tokens": 8192, "output_tokens": 128, "concurrency": [8]}
]
```

`--dry-run` prints commands without sending requests or writing results.
Each measured case uses one warmup, `max(8, 2 * concurrency)` requests,
greedy sampling, ignore-EOS and fixed length/seed parameters. A case with
shorter output than requested is incomplete even when every request
returned HTTP 200. Report actual request lengths, completion counts, token
throughput, TTFT, TPOT, ITL and end-to-end latency. Low-sample p95/p99
values describe these runs rather than production SLAs. Measure shared-prefix
workloads separately and report cache-hit metrics and the reusable boundary.

## Check token IDs before timing

Add `greedy_cases` under each model in the experiment manifest. Use the same
cases in every arm. `prompt` may be text or a list of exact token IDs.

```json
"greedy_cases": {
  "short": {"prompt": "Explain how a cache works in one sentence.", "max_tokens": 32}
}
```

Run `--greedy-only` on the baseline first, then on each candidate. Use
`--reference-arm` to name the baseline if it is not `upstream_nixl`. The check
sends singleton requests through `/v1/completions` and compares actual output
token IDs against the baseline's first round. A missing token, another finish
reason, or a first differing token fails the check. Use separate load tests to
measure streaming latency and throughput.
