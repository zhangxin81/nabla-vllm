// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use super::*;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyModule;

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct GroupConfig {
    block_size: usize,
    zero_on_alloc: bool,
    kind: String,
    retained_tokens: usize,
    admission_blocks: usize,
    draft_blocks: usize,
}

impl TryFrom<GroupConfig> for Group {
    type Error = PyErr;

    fn try_from(value: GroupConfig) -> PyResult<Self> {
        let layout = match value.kind.as_str() {
            "paged" => Layout::Paged,
            "window" => Layout::Window {
                retained_tokens: value.retained_tokens,
                admission_blocks: value.admission_blocks,
            },
            "ring" => Layout::Ring,
            "recurrent" => Layout::Recurrent {
                draft_blocks: value.draft_blocks,
            },
            kind => return Err(PyValueError::new_err(format!("unknown KV policy {kind}"))),
        };
        Ok(Self {
            block_size: value.block_size,
            zero_on_alloc: value.zero_on_alloc,
            layout,
        })
    }
}

type RowData = (
    RequestId,
    Option<Vec<Token>>,
    usize,
    usize,
    usize,
    usize,
    Vec<Token>,
    Option<Tables>,
);
type StepData = (
    Vec<RowData>,
    Vec<RequestId>,
    Vec<RequestId>,
    Vec<Block>,
    bool,
    Vec<Transfer>,
);
type CompletionData = (
    RequestId,
    Vec<Token>,
    Option<(&'static str, Option<Token>)>,
    Option<(usize, Tables)>,
    usize,
);
type TokenBatch = Vec<(RequestId, Vec<Token>)>;

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct PyTransferConfig {
    max_receiving: Option<usize>,
    max_starts: usize,
    speculative_tokens: usize,
    recompute_failed: bool,
}

#[derive(FromPyObject)]
#[pyo3(from_item_all)]
struct PyPrefixConfig {
    hash_block_size: usize,
    alignment: usize,
    replay_tokens: usize,
    hash_lookahead: usize,
}

#[pyclass(name = "Scheduler", module = "vllm._rust_scheduler")]
struct NativeScheduler {
    scheduler: Scheduler,
}

#[pymethods]
impl NativeScheduler {
    #[new]
    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (num_blocks, groups, *, max_running, max_scheduled, max_input,
        max_model_len, prefill_chunk, draft_slots, lookahead, prefill_lookahead,
        reserve_prompt, watermark, transfer=None, prefix=None))]
    fn new(
        num_blocks: Block,
        groups: Vec<GroupConfig>,
        max_running: usize,
        max_scheduled: usize,
        max_input: usize,
        max_model_len: usize,
        prefill_chunk: usize,
        draft_slots: usize,
        lookahead: usize,
        prefill_lookahead: usize,
        reserve_prompt: bool,
        watermark: usize,
        transfer: Option<PyTransferConfig>,
        prefix: Option<PyPrefixConfig>,
    ) -> PyResult<Self> {
        let config = Config {
            max_running,
            max_scheduled,
            max_input,
            max_model_len,
            prefill_chunk,
            draft_slots,
            lookahead,
            prefill_lookahead,
            reserve_prompt,
            watermark,
            transfer: transfer.map(|value| TransferConfig {
                max_receiving: value.max_receiving,
                max_starts: value.max_starts,
                speculative_tokens: value.speculative_tokens,
                recompute_failed: value.recompute_failed,
            }),
            prefix: prefix.map(|value| PrefixConfig {
                hash_block_size: value.hash_block_size,
                alignment: value.alignment,
                replay_tokens: value.replay_tokens,
                hash_lookahead: value.hash_lookahead,
            }),
        };
        let groups = groups.into_iter().map(Group::try_from).collect::<PyResult<_>>()?;
        Ok(Self {
            scheduler: Scheduler::new(config, num_blocks, groups),
        })
    }

    #[allow(clippy::too_many_arguments)]
    #[pyo3(signature = (
        id, prompt, max_tokens, eos, stop_tokens, export=false, import_tokens=0, prefix=None
    ))]
    fn add(
        &mut self,
        py: Python<'_>,
        id: RequestId,
        prompt: Vec<Token>,
        max_tokens: usize,
        eos: Option<Token>,
        stop_tokens: Vec<Token>,
        export: bool,
        import_tokens: usize,
        prefix: Option<(Option<String>, Option<usize>)>,
    ) {
        py.detach(|| {
            self.scheduler.add(
                id,
                prompt,
                Stop {
                    max_tokens,
                    eos,
                    tokens: stop_tokens,
                },
                export,
                import_tokens,
                prefix.unwrap_or_default(),
            );
        });
    }

    fn abort(&mut self, py: Python<'_>, ids: Vec<RequestId>) {
        py.detach(|| self.scheduler.abort(ids));
    }

    fn counts(&self) -> (usize, usize, bool) {
        self.scheduler.counts()
    }

    fn unfinished(&self, pause_new: bool, pause_all: bool) -> usize {
        self.scheduler.unfinished(pause_new, pause_all)
    }

    fn transfer_events(
        &mut self,
        py: Python<'_>,
        received: Vec<(RequestId, bool)>,
        sent: Vec<RequestId>,
    ) -> Vec<RequestId> {
        py.detach(|| self.scheduler.transfer_events(received, sent))
    }

    fn cache_usage(&self) -> f64 {
        self.scheduler.cache_usage()
    }

    fn reset_cache(&mut self, py: Python<'_>, preempt_running: bool) -> bool {
        py.detach(|| self.scheduler.reset_cache(preempt_running))
    }

    fn schedule(&mut self, py: Python<'_>, pause_new: bool, pause_all: bool) -> StepData {
        let Step {
            rows,
            preempted,
            finished,
            zero,
            skip_drafts,
            receives,
        } = py.detach(|| self.scheduler.schedule(pause_new, pause_all));
        (
            rows.into_iter()
                .map(|row| {
                    (
                        row.id,
                        row.prefill,
                        row.from,
                        row.count,
                        row.output_count,
                        row.prefix_hit,
                        row.drafts,
                        row.blocks,
                    )
                })
                .collect(),
            preempted,
            finished,
            zero,
            skip_drafts,
            receives,
        )
    }

    fn complete(&mut self, py: Python<'_>, sampled: TokenBatch) -> Vec<CompletionData> {
        py.detach(|| self.scheduler.complete(sampled))
            .into_iter()
            .map(|result| {
                let finish = result.finish.map(|reason| match reason {
                    Finish::Eos => ("stop", None),
                    Finish::StopToken(token) => ("stop", Some(token)),
                    Finish::Length => ("length", None),
                });
                (
                    result.id,
                    result.tokens,
                    finish,
                    result.offer,
                    result.published_prefix_tokens,
                )
            })
            .collect()
    }

    fn set_drafts(&mut self, py: Python<'_>, drafts: TokenBatch) {
        py.detach(|| self.scheduler.set_drafts(drafts));
    }
}

#[pymodule]
fn _rust_scheduler(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<NativeScheduler>()
}
