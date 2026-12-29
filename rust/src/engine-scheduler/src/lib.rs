// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod cache;
mod prefix;
#[cfg(feature = "python")]
mod python;

use cache::{Allocation, Cache};
pub use cache::{Block, Group, Layout, Tables};
pub use prefix::Config as PrefixConfig;
use std::collections::{HashMap, VecDeque};

pub type RequestId = u64;
pub type Token = i32;

pub struct Config {
    pub max_running: usize,
    pub max_scheduled: usize,
    pub max_input: usize,
    pub max_model_len: usize,
    pub prefill_chunk: usize,
    pub draft_slots: usize,
    pub lookahead: usize,
    pub prefill_lookahead: usize,
    pub reserve_prompt: bool,
    pub watermark: usize,
    pub transfer: Option<TransferConfig>,
    pub prefix: Option<PrefixConfig>,
}

pub struct TransferConfig {
    pub max_receiving: Option<usize>,
    pub max_starts: usize,
    pub speculative_tokens: usize,
    pub recompute_failed: bool,
}

pub type Transfer = (RequestId, usize, Tables);

pub struct Stop {
    pub max_tokens: usize,
    pub eos: Option<Token>,
    pub tokens: Vec<Token>,
}

struct Request {
    prompt_len: usize,
    tokens: Vec<Token>,
    stop: Stop,
    computed: usize,
    // One remaining row can be the last prompt token or a sampled decode input.
    is_prefill_chunk: bool,
    drafts: Vec<Token>,
    blocks: Tables,
    import_tokens: usize,
    export: bool,
    prefix: Option<prefix::Request>,
    prefix_hit: usize,
}

#[derive(Debug, PartialEq)]
pub struct Row {
    pub id: RequestId,
    /// All known tokens, sent only when the worker needs to create request state.
    pub prefill: Option<Vec<Token>>,
    pub from: usize,
    pub prefix_hit: usize,
    pub count: usize,
    pub output_count: usize,
    pub drafts: Vec<Token>,
    pub blocks: Option<Tables>,
}

#[derive(Debug, Default, PartialEq)]
pub struct Step {
    pub rows: Vec<Row>,
    pub preempted: Vec<RequestId>,
    pub finished: Vec<RequestId>,
    pub zero: Vec<Block>,
    pub skip_drafts: bool,
    pub receives: Vec<Transfer>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Finish {
    Eos,
    StopToken(Token),
    Length,
}

#[derive(Debug, PartialEq)]
pub struct Completion {
    pub id: RequestId,
    pub tokens: Vec<Token>,
    pub finish: Option<Finish>,
    pub offer: Option<(usize, Tables)>,
    pub published_prefix_tokens: usize,
}

enum Lease {
    Send(Tables),
    Receive(Tables),
}

/// Owns scheduling and page state for a synchronous worker. The previous
/// step completes before another step can consume its committed KV state.
pub struct Scheduler {
    config: Config,
    cache: Cache,
    requests: HashMap<RequestId, Request>,
    waiting: VecDeque<RequestId>,
    imports: VecDeque<RequestId>,
    receiving: VecDeque<RequestId>,
    ready: VecDeque<RequestId>,
    leases: HashMap<RequestId, Lease>,
    running: Vec<RequestId>,
    finished: Vec<RequestId>,
    reset: Vec<RequestId>,
    inflight: Vec<(RequestId, usize)>,
}

impl Scheduler {
    pub fn new(mut config: Config, num_blocks: Block, groups: Vec<Group>) -> Self {
        let cache = Cache::new(num_blocks, groups, config.prefix.take());
        Self {
            config,
            cache,
            requests: HashMap::new(),
            waiting: VecDeque::new(),
            imports: VecDeque::new(),
            receiving: VecDeque::new(),
            ready: VecDeque::new(),
            leases: HashMap::new(),
            running: Vec::new(),
            finished: Vec::new(),
            reset: Vec::new(),
            inflight: Vec::new(),
        }
    }

    pub fn add(
        &mut self,
        id: RequestId,
        prompt: Vec<Token>,
        stop: Stop,
        export: bool,
        import_tokens: usize,
        prefix: (Option<String>, Option<usize>),
    ) {
        let cache_prefix = self.cache.prefix_request(prefix.0.as_deref(), prefix.1, &prompt);
        self.requests.insert(
            id,
            Request {
                prompt_len: prompt.len(),
                tokens: prompt,
                stop,
                computed: 0,
                is_prefill_chunk: false,
                drafts: Vec::new(),
                blocks: self.cache.empty_tables(),
                import_tokens,
                export,
                prefix: cache_prefix,
                prefix_hit: 0,
            },
        );
        if import_tokens > 0 {
            self.imports.push_back(id);
        } else {
            self.waiting.push_back(id);
        }
    }

    pub fn abort(&mut self, ids: Vec<RequestId>) {
        for id in ids {
            self.retire(id, false);
        }
    }

    fn retire(&mut self, id: RequestId, publish: bool) -> Option<(usize, Tables)> {
        let mut request = self.requests.remove(&id)?;
        if let Some(i) = self.running.iter().position(|&running| running == id) {
            self.running.remove(i);
        } else {
            self.waiting.retain(|&waiting| waiting != id);
            self.imports.retain(|&waiting| waiting != id);
            self.ready.retain(|&ready| ready != id);
        }
        self.finished.push(id);
        if self.receiving.iter().any(|&receiving| receiving == id) {
            self.leases.insert(id, Lease::Receive(request.blocks));
            return None;
        }
        if publish && request.export {
            let blocks = self.cache.offer(&mut request.blocks, request.computed);
            self.leases.insert(id, Lease::Send(request.blocks));
            return Some((request.computed, blocks));
        }
        self.cache.release(&mut request.blocks);
        None
    }

    /// `received` carries the aggregate worker fence, not a per-rank failure.
    /// A cancelled registration still owns its destination until that fence.
    pub fn transfer_events(
        &mut self,
        received: Vec<(RequestId, bool)>,
        sent: Vec<RequestId>,
    ) -> Vec<RequestId> {
        for id in sent {
            if matches!(self.leases.get(&id), Some(Lease::Send(_))) {
                let Some(Lease::Send(mut blocks)) = self.leases.remove(&id) else {
                    unreachable!()
                };
                self.cache.release(&mut blocks);
            }
        }
        let mut failed = Vec::new();
        let outcomes: HashMap<_, _> = received.into_iter().collect();
        for id in std::mem::take(&mut self.receiving) {
            let Some(&ok) = outcomes.get(&id) else {
                self.receiving.push_back(id);
                continue;
            };
            if let Some(Lease::Receive(mut blocks)) = self.leases.remove(&id) {
                self.cache.release(&mut blocks);
                continue;
            }
            let request = self.requests.get_mut(&id).expect("live receive");
            if ok {
                // A full prompt hit recomputes its final position to sample.
                request.computed = request.import_tokens.min(request.tokens.len() - 1);
                request.import_tokens = 0;
                self.ready.push_back(id);
            } else if self.config.transfer.as_ref().is_some_and(|cfg| cfg.recompute_failed) {
                self.cache.release(&mut request.blocks);
                request.import_tokens = 0;
                self.waiting.push_front(id);
            } else {
                self.retire(id, false);
                failed.push(id);
            }
        }
        failed
    }

    pub fn counts(&self) -> (usize, usize, bool) {
        (
            self.running.len(),
            self.requests.len() - self.running.len(),
            !self.finished.is_empty() || !self.leases.is_empty(),
        )
    }

    pub fn cache_usage(&self) -> f64 {
        self.cache.usage()
    }

    pub fn reset_cache(&mut self, preempt_running: bool) -> bool {
        if preempt_running {
            // Utilities are processed between synchronous worker steps.
            while let Some(id) = self.preempt_tail() {
                self.reset.push(id);
            }
            for id in self.ready.drain(..).rev() {
                let request = self.requests.get_mut(&id).unwrap();
                self.cache.release(&mut request.blocks);
                request.computed = 0;
                self.waiting.push_front(id);
            }
        }
        self.cache.reset()
    }

    pub fn unfinished(&self, pause_new: bool, pause_all: bool) -> usize {
        if pause_all {
            0
        } else if pause_new {
            self.requests.len() - self.waiting.len() - self.imports.len()
        } else {
            self.requests.len()
        }
    }

    fn preempt_tail(&mut self) -> Option<RequestId> {
        let id = self.running.pop()?;
        let request = self.requests.get_mut(&id).unwrap();
        self.cache.release(&mut request.blocks);
        request.computed = 0;
        request.reset_prefix();
        request.drafts.clear();
        self.waiting.push_front(id);
        Some(id)
    }

    pub fn set_drafts(&mut self, drafts: Vec<(RequestId, Vec<Token>)>) {
        for (id, tokens) in drafts {
            if let Some(request) = self.requests.get_mut(&id)
                && request.computed > 0
                && !request.is_prefill_chunk
            {
                request.drafts = tokens;
            }
        }
    }

    pub fn schedule(&mut self, pause_new: bool, pause_all: bool) -> Step {
        let mut step = Step {
            finished: std::mem::take(&mut self.finished),
            preempted: std::mem::take(&mut self.reset),
            skip_drafts: self.config.lookahead > 0,
            ..Step::default()
        };
        if pause_all {
            return step;
        }

        let mut budget = self.config.max_scheduled;
        let mut input = self.config.max_input;
        let reset_count = step.preempted.len();
        let long_chunk = if self.requests.len() > 1 {
            self.config.prefill_chunk
        } else {
            0
        };

        let mut i = 0;
        let mut prefill_scheduled = false;
        while i < self.running.len() && budget > 0 && input > self.config.draft_slots {
            let id = self.running[i];
            let request = &self.requests[&id];
            let was_prefilling = request.is_prefill_chunk;
            let limit = budget.min(input - self.config.draft_slots);
            let count = self.query_tokens(request, limit, long_chunk, true);
            if count == 0 {
                i += 1;
                continue;
            }
            loop {
                if self.allocate_row(&mut step, id, count, 0, false, 0) {
                    prefill_scheduled |= was_prefilling;
                    budget -= count;
                    input -= count + self.config.draft_slots;
                    i += 1;
                    break;
                }
                let victim = self.preempt_tail().expect("the current row is running");
                step.preempted.push(victim);
                if victim == id {
                    break;
                }
            }
        }

        if !self.ready.is_empty() && step.preempted.len() == reset_count {
            while let Some(&id) = self.ready.front() {
                if self.running.len() == self.config.max_running
                    || budget == 0
                    || input <= self.config.draft_slots
                {
                    break;
                }
                let request = &self.requests[&id];
                let remaining = request.tokens.len() - request.computed;
                let limit = budget.min(input - self.config.draft_slots);
                let mut pad = 0;
                let speculative = self.config.transfer.as_ref().unwrap().speculative_tokens;
                if speculative > 0
                    && remaining == 1
                    && request.computed > 0
                    && !prefill_scheduled
                    && request.computed + speculative + 2 <= self.config.max_model_len
                {
                    if 1 + speculative > limit {
                        break;
                    }
                    if long_chunk == 0 || speculative < long_chunk {
                        pad = speculative;
                    }
                }
                let count = self.query_tokens(request, limit, long_chunk, false) + pad;
                if count == 0 || !self.allocate_row(&mut step, id, count, 0, true, pad) {
                    break;
                }
                self.ready.pop_front();
                self.running.push(id);
                budget -= count;
                input -= count + self.config.draft_slots;
            }
        }

        if !pause_new && step.preempted.len() == reset_count {
            // Requests that cannot leave enough lookahead at the end of this
            // prefill chunk do not prevent a shorter request from running.
            let mut deferred = Vec::new();
            while let Some(&id) = self.waiting.front() {
                if self.running.len() == self.config.max_running
                    || budget == 0
                    || input <= self.config.draft_slots
                {
                    break;
                }
                let request = self.requests.get_mut(&id).unwrap();
                if let Some(prefix) = request.prefix.as_mut() {
                    (request.prefix_hit, request.computed) = self.cache.adopt_prefix(
                        &mut request.blocks,
                        prefix,
                        request.tokens.len() - 1,
                    );
                }
                let count = self.query_tokens(
                    &self.requests[&id],
                    budget.min(input - self.config.draft_slots),
                    long_chunk,
                    false,
                );
                if count == 0 {
                    self.undo_prefix_hit(id);
                    deferred.push(self.waiting.pop_front().unwrap());
                    continue;
                }
                let watermark = if self.running.is_empty() {
                    0
                } else {
                    self.config.watermark
                };
                let headroom = watermark + self.receive_reservations();
                if !self.allocate_row(&mut step, id, count, headroom, true, 0) {
                    self.undo_prefix_hit(id);
                    break;
                }
                self.waiting.pop_front();
                self.running.push(id);
                budget -= count;
                input -= count + self.config.draft_slots;
            }
            for id in deferred.into_iter().rev() {
                self.waiting.push_front(id);
            }
            self.schedule_receives(&mut step, budget);
        }
        step.zero = self.cache.take_zero_ids();
        step
    }

    fn undo_prefix_hit(&mut self, id: RequestId) {
        let request = self.requests.get_mut(&id).unwrap();
        if request.prefix_hit > 0 {
            self.cache.release(&mut request.blocks);
            request.computed = 0;
            request.reset_prefix();
        }
    }

    fn receive_reservations(&self) -> usize {
        let Some(transfer) = &self.config.transfer else {
            return 0;
        };
        let extra = if transfer.speculative_tokens > 0 {
            1 + transfer.speculative_tokens + self.config.lookahead
        } else {
            0
        };
        self.receiving
            .iter()
            .chain(&self.ready)
            .filter_map(|id| self.requests.get(id))
            .map(|req| {
                let slots = (req.tokens.len() + extra).min(self.config.max_model_len);
                let committed = req.computed.max(req.import_tokens);
                self.cache.remaining_reservation(&req.blocks, slots, committed)
            })
            .sum()
    }

    fn schedule_receives(&mut self, step: &mut Step, budget: usize) {
        let Some(transfer) = &self.config.transfer else {
            return;
        };
        if transfer.max_receiving.is_none()
            && (budget == 0 || self.running.len() == self.config.max_running)
        {
            return;
        }
        let max_receiving = transfer.max_receiving.unwrap_or(usize::MAX);
        let max_starts = transfer.max_starts;
        let spec_slots = if transfer.speculative_tokens > 0 {
            1 + transfer.speculative_tokens + self.config.lookahead
        } else {
            0
        };
        let mut reservations = self.receive_reservations();
        reservations += self
            .running
            .iter()
            .map(|id| &self.requests[id])
            .filter(|req| req.computed < req.prompt_len)
            .map(|req| {
                let slots = (req.tokens.len() + spec_slots).min(self.config.max_model_len);
                self.cache.remaining_reservation(&req.blocks, slots, req.computed)
            })
            .sum::<usize>();
        while let Some(&id) = self.imports.front() {
            if step.receives.len() == max_starts
                || self.ready.len() + self.receiving.len() >= max_receiving
            {
                break;
            }
            let request = self.requests.get_mut(&id).unwrap();
            let slots = (request.tokens.len() + spec_slots).min(self.config.max_model_len);
            let headroom = if self.running.is_empty() {
                0
            } else {
                self.config.watermark
            };
            if !self.cache.import(
                &mut request.blocks,
                request.import_tokens,
                slots,
                reservations + headroom,
            ) {
                break;
            }
            reservations +=
                self.cache.remaining_reservation(&request.blocks, slots, request.import_tokens);
            let destinations = request
                .blocks
                .iter()
                .map(|table| table.iter().copied().filter(|&block| block != 0).collect())
                .collect();
            step.receives.push((id, request.import_tokens, destinations));
            self.receiving.push_back(self.imports.pop_front().unwrap());
        }
    }

    fn query_tokens(&self, request: &Request, limit: usize, chunk: usize, running: bool) -> usize {
        let unscheduled = request.tokens.len().saturating_sub(request.computed);
        let wanted = unscheduled + request.drafts.len();
        let mut count = wanted.min(limit);
        if chunk > 0 {
            count = count.min(chunk);
        }
        if running {
            count = count.min(self.config.max_model_len.saturating_sub(request.computed + 1));
        }
        let remaining = unscheduled.saturating_sub(count);
        if remaining > 0 {
            count = count.saturating_sub(self.config.prefill_lookahead.saturating_sub(remaining));
        }
        count
    }

    fn allocate_row(
        &mut self,
        step: &mut Step,
        id: RequestId,
        count: usize,
        headroom: usize,
        new: bool,
        pad: usize,
    ) -> bool {
        let request = self.requests.get_mut(&id).unwrap();
        if new
            && self.config.reserve_prompt
            && !self.cache.can_admit(
                &request.blocks,
                request.tokens.len(),
                request.computed,
                headroom,
            )
        {
            return false;
        }
        let from = request.computed;
        let to = from + count;
        let slots = (to + self.config.lookahead).min(self.config.max_model_len);
        let adopted = new && request.blocks.iter().any(|table| !table.is_empty());
        let mut blocks = match self.cache.allocate(&mut request.blocks, from, slots, headroom) {
            Allocation::Full => return false,
            Allocation::Unchanged => None,
            Allocation::Extended(blocks) => Some(blocks),
        };
        if adopted {
            blocks = Some(request.blocks.clone());
        }
        let mut drafts = std::mem::take(&mut request.drafts);
        if pad > 0 {
            drafts.resize(pad, -1);
        } else {
            drafts.truncate(to.saturating_sub(request.tokens.len()));
        }
        let output_count = request.tokens.len() - request.prompt_len;
        request.is_prefill_chunk = to < request.tokens.len();
        step.skip_drafts &= request.is_prefill_chunk || output_count + 1 >= request.stop.max_tokens;
        self.inflight.push((id, drafts.len()));
        request.computed = to;
        step.rows.push(Row {
            id,
            prefill: new.then(|| request.tokens.clone()),
            from,
            prefix_hit: if new { request.prefix_hit } else { 0 },
            count,
            output_count,
            drafts,
            blocks,
        });
        true
    }

    /// Commits worker output in scheduler order, not worker batch order.
    /// Drafts not accepted by the target never advance the committed boundary.
    pub fn complete(&mut self, sampled: Vec<(RequestId, Vec<Token>)>) -> Vec<Completion> {
        let mut sampled: HashMap<_, _> = sampled.into_iter().collect();
        let mut results = Vec::new();
        for (id, drafts) in std::mem::take(&mut self.inflight) {
            let Some(request) = self.requests.get_mut(&id) else {
                continue;
            };
            let mut tokens = sampled.remove(&id).expect("worker output for each live row");
            if tokens.is_empty() {
                if let Some(prefix) = request.prefix.as_mut() {
                    self.cache.publish_prefix(
                        &request.blocks,
                        prefix,
                        &request.tokens,
                        request.computed,
                    );
                }
                continue;
            }
            request.computed -= drafts.saturating_sub(tokens.len() - 1);
            let mut finish = None;
            for (i, &token) in tokens.iter().enumerate() {
                request.tokens.push(token);
                finish = if request.stop.eos == Some(token) {
                    Some(Finish::Eos)
                } else if request.stop.tokens.contains(&token) {
                    Some(Finish::StopToken(token))
                } else if request.tokens.len() >= self.config.max_model_len
                    || request.tokens.len() - request.prompt_len >= request.stop.max_tokens
                {
                    Some(Finish::Length)
                } else {
                    None
                };
                if finish.is_some() {
                    tokens.truncate(i + 1);
                    break;
                }
            }
            // The final sampled token is not yet materialized in KV.
            let committed = request.computed.min(request.tokens.len() - 1);
            let published_prefix_tokens = if let Some(prefix) = request.prefix.as_mut() {
                self.cache.publish_prefix(&request.blocks, prefix, &request.tokens, committed);
                prefix.published
            } else {
                0
            };
            let offer = if finish.is_some() {
                request.computed = committed;
                self.retire(id, true)
            } else {
                None
            };
            results.push(Completion {
                id,
                tokens,
                finish,
                offer,
                published_prefix_tokens,
            });
        }
        results
    }
}

impl Request {
    fn reset_prefix(&mut self) {
        self.prefix_hit = 0;
        if let Some(prefix) = self.prefix.as_mut() {
            prefix.published = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pressure_restarts_preempted_request_from_its_known_tokens() {
        let config = Config {
            max_running: 2,
            max_scheduled: 4,
            max_input: 4,
            max_model_len: 32,
            prefill_chunk: 0,
            draft_slots: 0,
            lookahead: 0,
            prefill_lookahead: 0,
            reserve_prompt: true,
            watermark: 0,
            transfer: None,
            prefix: None,
        };
        let mut scheduler = Scheduler::new(
            config,
            4,
            vec![Group {
                layout: Layout::Paged,
                block_size: 2,
                zero_on_alloc: false,
            }],
        );
        for id in [1, 2] {
            scheduler.add(
                id,
                vec![3, 4],
                Stop {
                    max_tokens: 2,
                    eos: None,
                    tokens: vec![],
                },
                false,
                0,
                (None, None),
            );
        }
        let first = scheduler.schedule(false, false);
        assert_eq!(first.rows.len(), 2);
        scheduler.complete(vec![(1, vec![5]), (2, vec![6])]);

        let pressure = scheduler.schedule(false, false);
        assert_eq!(pressure.preempted, [2]);
        assert_eq!(pressure.rows.len(), 1);
        assert_eq!(pressure.rows[0].id, 1);
        assert_eq!(
            scheduler.complete(vec![(1, vec![7])])[0].finish,
            Some(Finish::Length)
        );

        let replay = scheduler.schedule(false, false);
        assert_eq!(replay.finished, [1]);
        assert_eq!(
            replay.rows[0].prefill.as_deref(),
            Some([3, 4, 6].as_slice())
        );
        assert_eq!(replay.rows[0].from, 0);
        assert_eq!(replay.rows[0].count, 3);
    }

    #[test]
    fn receive_lease_protects_window_pages_after_cancellation() {
        let config = Config {
            max_running: 2,
            max_scheduled: 64,
            max_input: 64,
            max_model_len: 64,
            prefill_chunk: 0,
            draft_slots: 0,
            lookahead: 0,
            prefill_lookahead: 0,
            reserve_prompt: true,
            watermark: 0,
            transfer: Some(TransferConfig {
                max_receiving: Some(1),
                max_starts: 1,
                speculative_tokens: 0,
                recompute_failed: false,
            }),
            prefix: None,
        };
        let groups = vec![Group {
            layout: Layout::Window {
                retained_tokens: 8,
                admission_blocks: 4,
            },
            block_size: 4,
            zero_on_alloc: true,
        }];
        let mut scheduler = Scheduler::new(config, 5, groups);
        for id in [1, 2] {
            scheduler.add(
                id,
                vec![1; 18],
                Stop {
                    max_tokens: 2,
                    eos: None,
                    tokens: vec![],
                },
                false,
                17,
                (None, None),
            );
        }
        let first = scheduler.schedule(false, false);
        assert_eq!(first.receives, [(1, 17, vec![vec![1, 2, 3]])]);
        assert!(first.rows.is_empty() && first.zero.is_empty());
        scheduler.abort(vec![1]);
        assert!(scheduler.schedule(false, false).receives.is_empty());
        scheduler.transfer_events(vec![(1, true)], vec![]);
        let second = scheduler.schedule(false, false);
        assert_eq!(second.receives, [(2, 17, vec![vec![3, 2, 1]])]);
        scheduler.transfer_events(vec![(2, true)], vec![]);
        let continuation = scheduler.schedule(false, false);
        assert_eq!(continuation.rows[0].from, 17);
        assert_eq!(continuation.rows[0].blocks, Some(vec![vec![0, 0, 3, 2, 1]]));
    }
}
