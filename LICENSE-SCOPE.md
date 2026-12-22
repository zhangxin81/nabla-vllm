# License scope

nabla-vllm is a mixed-license repository. This file identifies the original
material licensed under MITNC-1.0. It does not change the license of upstream
vLLM or third-party material.

## Default: Apache-2.0

Unless a file is listed below, or carries a different SPDX identifier or
copyright notice, repository content is distributed under Apache-2.0. See
[`LICENSE`](LICENSE). This includes vLLM-derived source, tests, build
configuration, model recipes, modified upstream files, and upstream
documentation.

Upstream and third-party copyright, attribution, and license notices remain in
their original files.

## Original Nabla material: MITNC-1.0

The following files are original work by `zhangxin81` and are licensed under
`LicenseRef-MITNC-1.0`, reproduced in
[`LICENSES/LicenseRef-MITNC-1.0.txt`](LICENSES/LicenseRef-MITNC-1.0.txt):

- `benchmarks/specialized/README.md`
- `docs/benchmarks/nabla-vllm/all-cases.csv`
- `docs/benchmarks/nabla-vllm/all-repeat-points.csv`
- `docs/benchmarks/nabla-vllm/cache-rollback-all-cases.csv`
- `docs/benchmarks/nabla-vllm/cache-rollback-all-repeat-points.csv`
- `docs/benchmarks/nabla-vllm/cache-rollback-connector-pairs.csv`
- `docs/benchmarks/nabla-vllm/cache-rollback-matched-saturation.csv`
- `docs/benchmarks/nabla-vllm/cache-rollback-prefix-all-cases.csv`
- `docs/benchmarks/nabla-vllm/cache-rollback-prefix-summary.csv`
- `docs/benchmarks/nabla-vllm/cache-rollback-prefix-throughput.svg`
- `docs/benchmarks/nabla-vllm/cache-rollback-qwen-ipc-first-round.csv`
- `docs/benchmarks/nabla-vllm/cache-rollback-qwen-nixl-first-round.csv`
- `docs/benchmarks/nabla-vllm/cache-rollback-throughput-r1.svg`
- `docs/benchmarks/nabla-vllm/deepseek-first-round.csv`
- `docs/benchmarks/nabla-vllm/deepseek-first-round.svg`
- `docs/benchmarks/nabla-vllm/h100-4p4d-20261120.md`
- `docs/benchmarks/nabla-vllm/h100-cache-rollback-20261122.md`
- `docs/benchmarks/nabla-vllm/h20-input-host-planning-20261123.md`
- `docs/benchmarks/nabla-vllm/matched-saturation.csv`
- `docs/benchmarks/nabla-vllm/prefix-all-cases.csv`
- `docs/benchmarks/nabla-vllm/prefix-summary.csv`
- `docs/benchmarks/nabla-vllm/prefix-throughput.svg`
- `docs/benchmarks/nabla-vllm/qsa-h100-qwen-long-final.csv`
- `docs/benchmarks/nabla-vllm/qsa-h100-qwen-main-pd-final.csv`
- `docs/benchmarks/nabla-vllm/qsa-h100-qwen-main-pinned-final.csv`
- `docs/benchmarks/nabla-vllm/qsa-h20-qwen-long-final.csv`
- `docs/benchmarks/nabla-vllm/qsa-h20-qwen-main-pinned-final.csv`
- `docs/benchmarks/nabla-vllm/qsa-serving-per-run.csv`
- `docs/benchmarks/nabla-vllm/qsa-validation-receipts.json`
- `docs/benchmarks/nabla-vllm/qwen-additional-first-round.csv`
- `docs/benchmarks/nabla-vllm/qwen-additional-first-round.svg`
- `docs/benchmarks/nabla-vllm/qwen-first-round.csv`
- `docs/benchmarks/nabla-vllm/qwen-first-round.svg`
- `docs/benchmarks/nabla-vllm/qwen-qsa-20261124.md`
- `docs/benchmarks/nabla-vllm/qwen-shared-gate-20261125.csv`
- `docs/benchmarks/nabla-vllm/qwen-shared-gate-20261125.json.gz`
- `docs/benchmarks/nabla-vllm/qwen-shared-gate-20261125.md`
- `docs/benchmarks/nabla-vllm/qwen38-h100-actquant-20261124.csv`
- `docs/benchmarks/nabla-vllm/qwen38-h100-actquant-20261124.json`
- `docs/benchmarks/nabla-vllm/qwen38-h100-operator-profile-20261124.md`
- `docs/benchmarks/nabla-vllm/qwen38-h100-profile-optimizations-20261124.md`
- `docs/benchmarks/nabla-vllm/qwen38-h100-qsa-screen-20261124.csv`
- `docs/benchmarks/nabla-vllm/qwen38-h100-qsa-screen-20261124.json`
- `docs/benchmarks/nabla-vllm/qwen38-profile-decode-batches.csv`
- `docs/benchmarks/nabla-vllm/qwen38-profile-kernels.csv`
- `docs/benchmarks/nabla-vllm/qwen38-profile-memcpy.csv`
- `docs/benchmarks/nabla-vllm/qwen38-profile-operator-shares.svg`
- `docs/benchmarks/nabla-vllm/qwen38-profile-ranks.json`
- `docs/benchmarks/nabla-vllm/qwen38-profile-stage-categories.csv`
- `docs/benchmarks/nabla-vllm/qwen38-profile-validation.json`
- `docs/benchmarks/nabla-vllm/throughput-r1.svg`
- `docs/benchmarks/nabla-vllm/v03-h100-release-20261222.md`
- `docs/benchmarks/nabla-vllm/v03-h100-release-prefix.csv`
- `docs/benchmarks/nabla-vllm/v03-h100-release-serving.csv`
- `docs/contributing/agents.md`
- `docs/design/nabla_history.md`
- `docs/design/nabla_vllm_pr_integration.md`
- `docs/design/nabla_vllm_upstream_intake.md`
- `docs/design/specialized_hybrid_cache.md`

This list is exhaustive for this revision. New files are Apache-2.0 by default.
To license a new original file under MITNC-1.0, add its exact path here in the
same change and include its SPDX identifier where the file format permits it.

MITNC-1.0 applies only to original expression in the listed files. Third-party
or upstream text, code snippets, commands, tables, images, or data quoted or
reproduced in those files remain under their original licenses. A code sample
taken from an Apache-2.0 file remains Apache-2.0. Nothing in this file
relicenses upstream or third-party material.

## Distribution metadata

`pyproject.toml` declares `Apache-2.0 AND LicenseRef-MITNC-1.0` because the
project distribution contains material under both licenses. The corresponding
license texts are [`LICENSE`](LICENSE) and
[`LICENSES/LicenseRef-MITNC-1.0.txt`](LICENSES/LicenseRef-MITNC-1.0.txt).

MITNC-1.0 is source-available and is not an OSI-approved open-source license.
