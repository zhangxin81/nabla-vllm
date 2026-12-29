// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use crate::Block;
use sha2::{Digest, Sha256};
use std::collections::{BTreeSet, HashMap};

pub type Hash = [u8; 32];

pub struct Config {
    pub hash_block_size: usize,
    pub alignment: usize,
    pub replay_tokens: usize,
    pub hash_lookahead: usize,
}

/// Local text-prefix identity. The chain includes the drafter's lookahead
/// whenever it affects materialized KV at the end of a block.
pub struct Request {
    seed: Hash,
    pub hashes: Vec<Hash>,
    pub limit: Option<usize>,
    pub published: usize,
}

impl Request {
    pub fn new(salt: Option<&str>, limit: Option<usize>) -> Self {
        Self {
            seed: Sha256::digest(salt.unwrap_or_default().as_bytes()).into(),
            hashes: Vec::new(),
            limit,
            published: 0,
        }
    }

    pub fn extend(&mut self, config: &Config, tokens: &[crate::Token]) {
        let from = self.hashes.len() * config.hash_block_size;
        let known = tokens.len().saturating_sub(config.hash_lookahead);
        if from + config.hash_block_size > known {
            return;
        }
        for start in (from..=known - config.hash_block_size).step_by(config.hash_block_size) {
            let end = start + config.hash_block_size + config.hash_lookahead;
            let mut digest = Sha256::new();
            digest.update(self.hashes.last().unwrap_or(&self.seed));
            for token in &tokens[start..end] {
                digest.update(token.to_le_bytes());
            }
            self.hashes.push(digest.finalize().into());
        }
    }
}

#[derive(Default)]
struct Page {
    refs: usize,
    key: Option<(usize, Hash)>,
    idle_since: u64,
}

/// Idle cached pages remain allocatable. Unnamed free pages are used first.
pub struct Prefix {
    pub config: Config,
    keys: Vec<HashMap<Hash, Block>>,
    pages: Vec<Page>,
    idle: BTreeSet<(u64, Block)>,
    clock: u64,
}

impl Prefix {
    pub fn new(config: Config, pages: usize, groups: usize) -> Self {
        Self {
            config,
            keys: (0..groups).map(|_| HashMap::new()).collect(),
            pages: (0..pages).map(|_| Page::default()).collect(),
            idle: BTreeSet::new(),
            clock: 0,
        }
    }

    pub fn idle_count(&self) -> usize {
        self.idle.len()
    }

    pub fn lookup(&self, group: usize, hash: &Hash) -> Option<Block> {
        self.keys[group].get(hash).copied()
    }

    pub fn lease(&mut self, block: Block) {
        let page = &mut self.pages[block as usize];
        if page.refs == 0 {
            self.idle.remove(&(page.idle_since, block));
        }
        page.refs += 1;
    }

    /// Return true for an unnamed page that has no remaining readers.
    pub fn release(&mut self, block: Block) -> bool {
        let page = &mut self.pages[block as usize];
        page.refs -= 1;
        if page.refs > 0 {
            return false;
        }
        if page.key.is_none() {
            return true;
        }
        self.clock += 1;
        page.idle_since = self.clock;
        self.idle.insert((self.clock, block));
        false
    }

    pub fn evict_oldest(&mut self) -> Option<Block> {
        let (_, block) = self.idle.pop_first()?;
        let (group, hash) = self.pages[block as usize].key.take().unwrap();
        self.keys[group].remove(&hash);
        Some(block)
    }

    pub fn publish(&mut self, group: usize, block: Block, hash: &Hash) {
        let page = &mut self.pages[block as usize];
        if page.key.is_none() && !self.keys[group].contains_key(hash) {
            self.keys[group].insert(*hash, block);
            page.key = Some((group, *hash));
        }
    }

    pub fn clear(&mut self) -> impl Iterator<Item = Block> + '_ {
        for keys in &mut self.keys {
            keys.clear();
        }
        for page in &mut self.pages {
            page.key = None;
        }
        std::mem::take(&mut self.idle).into_iter().map(|(_, block)| block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn evicts_idle_pages_but_never_a_shared_reader() {
        let mut prefix = Prefix::new(
            Config {
                hash_block_size: 8,
                alignment: 16,
                replay_tokens: 8,
                hash_lookahead: 0,
            },
            4,
            1,
        );
        let shared = [1; 32];
        let idle = [2; 32];
        prefix.lease(1);
        prefix.publish(0, 1, &shared);
        prefix.lease(prefix.lookup(0, &shared).unwrap());
        assert!(!prefix.release(1));
        prefix.lease(2);
        prefix.publish(0, 2, &idle);
        assert!(!prefix.release(2));

        assert_eq!(prefix.evict_oldest(), Some(2));
        assert_eq!(prefix.lookup(0, &idle), None);
        assert_eq!(prefix.evict_oldest(), None);
        assert_eq!(prefix.lookup(0, &shared), Some(1));
        assert!(!prefix.release(1));
        assert_eq!(prefix.evict_oldest(), Some(1));
    }

    #[test]
    fn a_block_is_named_only_when_its_lookahead_is_known() {
        let config = Config {
            hash_block_size: 2,
            alignment: 2,
            replay_tokens: 2,
            hash_lookahead: 1,
        };
        let mut generated = Request::new(None, None);
        generated.extend(&config, &[1, 2]);
        assert!(generated.hashes.is_empty());
        generated.extend(&config, &[1, 2, 3]);
        generated.extend(&config, &[1, 2, 3, 4, 5]);
        let mut prompt = Request::new(None, None);
        prompt.extend(&config, &[1, 2, 3, 4, 5]);
        assert_eq!(generated.hashes, prompt.hashes);
        let mut other = Request::new(None, None);
        other.extend(&config, &[1, 2, 6, 4, 5]);
        assert_ne!(prompt.hashes[0], other.hashes[0]);
    }
}
