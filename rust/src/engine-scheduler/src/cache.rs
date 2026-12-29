// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use crate::Token;
use crate::prefix::{self, Prefix};
use std::collections::VecDeque;

pub type Block = u32;
pub type Tables = Vec<Vec<Block>>;

pub enum Allocation {
    Full,
    Unchanged,
    Extended(Tables),
}

/// Allocation policies for the worker's resolved KV groups, in logical
/// token coordinates. Compression and shared layers are already accounted
/// for by the worker's layout: a shared page still has just one owner.
#[derive(Clone, Copy)]
pub enum Layout {
    Paged,
    Window {
        retained_tokens: usize,
        admission_blocks: usize,
    },
    Ring,
    Recurrent {
        draft_blocks: usize,
    },
}

pub struct Group {
    pub layout: Layout,
    pub block_size: usize,
    pub zero_on_alloc: bool,
}

impl Group {
    fn state_pages(&self, slots: usize) -> usize {
        match self.layout {
            Layout::Ring => 1,
            _ => slots.div_ceil(self.block_size),
        }
    }

    fn required(&self, slots: usize) -> usize {
        match self.layout {
            Layout::Recurrent { draft_blocks } => self.state_pages(slots) + draft_blocks,
            _ => self.state_pages(slots),
        }
    }

    fn reservation(&self, slots: usize) -> usize {
        let blocks = self.required(slots);
        match self.layout {
            Layout::Window {
                admission_blocks, ..
            } => blocks.min(admission_blocks),
            _ => blocks,
        }
    }

    fn retired(&self, committed: usize) -> usize {
        let retained = match self.layout {
            Layout::Window {
                retained_tokens, ..
            } => retained_tokens,
            Layout::Recurrent { .. } => 1,
            _ => return 0,
        };
        committed.saturating_sub(retained) / self.block_size
    }
}

pub struct Cache {
    groups: Vec<Group>,
    free: VecDeque<Block>,
    capacity: usize,
    zero: Tables,
    prefix: Option<Prefix>,
}

impl Cache {
    pub fn new(num_blocks: Block, groups: Vec<Group>, prefix: Option<prefix::Config>) -> Self {
        // Block 0 is the worker's null block, not a page that can be leased.
        let zero = vec![Vec::new(); groups.len()];
        let prefix = prefix.map(|config| Prefix::new(config, num_blocks as usize, groups.len()));
        Self {
            groups,
            free: (1..num_blocks).collect(),
            capacity: (num_blocks - 1) as usize,
            zero,
            prefix,
        }
    }

    pub fn usage(&self) -> f64 {
        1.0 - self.available() as f64 / self.capacity as f64
    }

    fn available(&self) -> usize {
        self.free.len() + self.prefix.as_ref().map_or(0, Prefix::idle_count)
    }

    fn allocate_pages(&mut self, count: usize) -> Vec<Block> {
        let Some(prefix) = self.prefix.as_mut() else {
            return self.free.drain(..count).collect();
        };
        (0..count)
            .map(|_| {
                let block = self.free.pop_front().or_else(|| prefix.evict_oldest()).unwrap();
                prefix.lease(block);
                block
            })
            .collect()
    }

    pub fn empty_tables(&self) -> Tables {
        vec![Vec::new(); self.groups.len()]
    }

    pub fn take_zero_ids(&mut self) -> Vec<Block> {
        self.zero.iter_mut().flat_map(|group| group.drain(..)).collect()
    }

    /// Admission is checked before retiring any blocks, matching the
    /// scheduler's full-sequence gate. The per-step check uses the live pool.
    pub fn remaining_reservation(&self, tables: &Tables, slots: usize, committed: usize) -> usize {
        self.groups
            .iter()
            .zip(tables)
            .map(|(group, table)| {
                group
                    .required(slots)
                    .min(group.reservation(slots) + group.retired(committed))
                    .saturating_sub(table.len())
            })
            .sum()
    }

    pub fn can_admit(
        &self,
        tables: &Tables,
        slots: usize,
        committed: usize,
        headroom: usize,
    ) -> bool {
        self.remaining_reservation(tables, slots, committed) + headroom <= self.available()
    }

    pub fn reset(&mut self) -> bool {
        if self.available() != self.capacity {
            return false;
        }
        if let Some(prefix) = self.prefix.as_mut() {
            self.free.extend(prefix.clear());
        }
        true
    }

    pub fn prefix_request(
        &self,
        salt: Option<&str>,
        limit: Option<usize>,
        tokens: &[Token],
    ) -> Option<prefix::Request> {
        let prefix = self.prefix.as_ref()?;
        let mut request = prefix::Request::new(salt, limit);
        request.extend(&prefix.config, tokens);
        Some(request)
    }

    /// The cache hit is common to every compressed KV and index table.
    /// SWA and compressor rings are request-local and rebuilt by replay.
    pub fn adopt_prefix(
        &mut self,
        tables: &mut Tables,
        request: &mut prefix::Request,
        limit: usize,
    ) -> (usize, usize) {
        let prefix = self.prefix.as_mut().unwrap();
        let config = &prefix.config;
        let hashes = &request.hashes;
        let bound = limit
            .min(request.limit.unwrap_or(usize::MAX))
            .min(hashes.len() * config.hash_block_size);
        let mut hit = bound / config.alignment * config.alignment;
        for (id, group) in self.groups.iter().enumerate() {
            if !matches!(group.layout, Layout::Paged) {
                continue;
            }
            let step = group.block_size / config.hash_block_size;
            for i in 0..hit / group.block_size {
                let Some(block) = prefix.lookup(id, &hashes[(i + 1) * step - 1]) else {
                    hit = (i * group.block_size) / config.alignment * config.alignment;
                    break;
                };
                tables[id].push(block);
            }
        }
        if hit <= config.replay_tokens {
            for table in tables {
                table.clear();
            }
            return (0, 0);
        }
        let start = hit - config.replay_tokens;
        for (group, table) in self.groups.iter().zip(tables) {
            match group.layout {
                Layout::Paged => {
                    table.truncate(hit / group.block_size);
                    for &block in table.iter() {
                        prefix.lease(block);
                    }
                }
                Layout::Window { .. } => table.resize(start / group.block_size, 0),
                _ => {}
            }
        }
        request.published = hit;
        (hit, start)
    }

    pub fn publish_prefix(
        &mut self,
        tables: &Tables,
        request: &mut prefix::Request,
        tokens: &[Token],
        committed: usize,
    ) {
        let prefix = self.prefix.as_mut().unwrap();
        request.extend(&prefix.config, tokens);
        let hash_size = prefix.config.hash_block_size;
        let alignment = prefix.config.alignment;
        let end = committed.min(request.hashes.len() * hash_size) / alignment * alignment;
        for (id, (group, table)) in self.groups.iter().zip(tables).enumerate() {
            if matches!(group.layout, Layout::Paged) {
                let step = group.block_size / hash_size;
                let start = request.published / group.block_size;
                let stop = (end / group.block_size).max(start);
                for (i, &block) in table[start..stop].iter().enumerate() {
                    prefix.publish(id, block, &request.hashes[(start + i + 1) * step - 1]);
                }
            }
        }
        request.published = request.published.max(end);
    }

    fn retire_prefix(
        group: &Group,
        table: &mut [Block],
        committed: usize,
        free: &mut VecDeque<Block>,
        mut prefix: Option<&mut Prefix>,
    ) {
        let retire = group.retired(committed).min(table.len());
        let first = table[..retire].iter().rposition(|&block| block == 0);
        // Prepend in reverse eviction order, without revisiting the null prefix.
        for block in &mut table[first.map_or(0, |i| i + 1)..retire] {
            let id = std::mem::take(block);
            if prefix.as_deref_mut().is_none_or(|prefix| prefix.release(id)) {
                free.push_front(id);
            }
        }
    }

    pub fn offer(&mut self, tables: &mut Tables, committed: usize) -> Tables {
        self.groups
            .iter()
            .zip(tables)
            .map(|(group, table)| {
                Self::retire_prefix(group, table, committed, &mut self.free, None);
                // Attention never exports uncommitted lookahead. Recurrent
                // groups keep trailing scratch so NIXL can locate the state.
                let end = match group.layout {
                    Layout::Recurrent { .. } => table.len(),
                    _ => group.state_pages(committed).min(table.len()),
                };
                table[..end].to_vec()
            })
            .collect()
    }

    pub fn import(
        &mut self,
        tables: &mut Tables,
        tokens: usize,
        slots: usize,
        headroom: usize,
    ) -> bool {
        let required: usize = self
            .groups
            .iter()
            .map(|group| {
                let incoming = group.required(tokens) - group.retired(tokens);
                let promoted =
                    (group.required(slots) - group.retired(tokens)).min(group.reservation(slots));
                incoming.max(promoted)
            })
            .sum();
        if required + headroom > self.free.len() {
            return false;
        }
        // Reserve destination pages before the connector can publish them.
        // Transfer writes these pages; putting them on the zero list races it.
        for (group, table) in self.groups.iter().zip(tables.iter_mut()) {
            let skipped = group.retired(tokens);
            table.resize(skipped, 0);
            table.extend(self.free.drain(..group.state_pages(tokens) - skipped));
        }
        for (group, table) in self.groups.iter().zip(tables) {
            let scratch = group.required(tokens) - table.len();
            table.extend(self.free.drain(..scratch));
        }
        true
    }

    /// Return only appended columns. Retired columns stay in logical
    /// position and may not be read by the next forward.
    pub fn allocate(
        &mut self,
        tables: &mut Tables,
        committed: usize,
        slots: usize,
        headroom: usize,
    ) -> Allocation {
        let mut missing = 0;
        for (group, table) in self.groups.iter().zip(tables.iter_mut()) {
            Self::retire_prefix(
                group,
                table,
                committed,
                &mut self.free,
                self.prefix.as_mut(),
            );
            missing += group.required(slots).saturating_sub(table.len());
        }
        if missing + headroom > self.available() {
            return Allocation::Full;
        }
        if missing == 0 {
            return Allocation::Unchanged;
        }
        let mut appends = Vec::with_capacity(self.groups.len());
        for (id, table) in tables.iter_mut().enumerate() {
            let count = self.groups[id].required(slots).saturating_sub(table.len());
            let blocks = self.allocate_pages(count);
            if self.groups[id].zero_on_alloc {
                self.zero[id].extend_from_slice(&blocks);
            }
            table.extend_from_slice(&blocks);
            appends.push(blocks);
        }
        Allocation::Extended(appends)
    }

    pub fn release(&mut self, tables: &mut Tables) {
        for table in tables {
            // The most recently appended page of this group is next to be
            // allocated; groups are released in KV table order.
            for block in table.drain(..).filter(|&block| block != 0) {
                if self.prefix.as_mut().is_none_or(|prefix| prefix.release(block)) {
                    self.free.push_front(block);
                }
            }
        }
    }
}
