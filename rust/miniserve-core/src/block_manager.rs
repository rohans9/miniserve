//! KV block accounting: logical blocks and per-sequence block tables.
//!
//! Mirrors `miniserve.sched_ref.block_manager.BlockManager`, including FIFO block reuse so
//! block ids are deterministic and comparable with the Python reference.

use std::collections::{HashMap, VecDeque};
use std::fmt;

pub type SeqId = i64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BlockError {
    InvalidConfig(&'static str),
    InvalidRequest(&'static str),
    AlreadyAllocated(SeqId),
    OutOfBlocks {
        seq_id: SeqId,
        needed: usize,
        free: usize,
    },
    UnknownSequence(SeqId),
    Corrupt(&'static str),
}

impl fmt::Display for BlockError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) | Self::InvalidRequest(m) | Self::Corrupt(m) => f.write_str(m),
            Self::AlreadyAllocated(id) => write!(f, "sequence {id} already has blocks"),
            Self::OutOfBlocks {
                seq_id,
                needed,
                free,
            } => {
                write!(
                    f,
                    "need {needed} blocks for sequence {seq_id}, only {free} free"
                )
            }
            Self::UnknownSequence(id) => write!(f, "sequence {id} has no blocks"),
        }
    }
}

impl std::error::Error for BlockError {}

#[derive(Debug, Clone)]
pub struct BlockManager {
    total: usize,
    block_size: usize,
    free: VecDeque<u32>,
    tables: HashMap<SeqId, Vec<u32>>,
}

impl BlockManager {
    pub fn new(total_blocks: usize, block_size: usize) -> Result<Self, BlockError> {
        if total_blocks < 1 || block_size < 1 {
            return Err(BlockError::InvalidConfig(
                "total_blocks and block_size must be at least 1",
            ));
        }
        let total_ids = u32::try_from(total_blocks)
            .map_err(|_| BlockError::InvalidConfig("total_blocks must fit in 32 bits"))?;
        Ok(Self {
            total: total_blocks,
            block_size,
            free: (0..total_ids).collect(),
            tables: HashMap::new(),
        })
    }

    pub fn total_blocks(&self) -> usize {
        self.total
    }

    pub fn block_size(&self) -> usize {
        self.block_size
    }

    pub fn free_blocks(&self) -> usize {
        self.free.len()
    }

    pub fn used_blocks(&self) -> usize {
        self.total - self.free.len()
    }

    pub fn blocks_needed(&self, num_tokens: usize) -> usize {
        num_tokens.div_ceil(self.block_size)
    }

    pub fn can_allocate(&self, num_blocks: usize) -> bool {
        num_blocks <= self.free.len()
    }

    pub fn allocate(&mut self, seq_id: SeqId, num_blocks: usize) -> Result<&[u32], BlockError> {
        if num_blocks < 1 {
            return Err(BlockError::InvalidRequest("num_blocks must be at least 1"));
        }
        if self.tables.contains_key(&seq_id) {
            return Err(BlockError::AlreadyAllocated(seq_id));
        }
        if !self.can_allocate(num_blocks) {
            return Err(BlockError::OutOfBlocks {
                seq_id,
                needed: num_blocks,
                free: self.free.len(),
            });
        }
        let table: Vec<u32> = self.free.drain(..num_blocks).collect();
        Ok(self.tables.entry(seq_id).or_insert(table))
    }

    /// Return a sequence's blocks to the pool and report how many were freed.
    pub fn free(&mut self, seq_id: SeqId) -> Result<usize, BlockError> {
        let table = self
            .tables
            .remove(&seq_id)
            .ok_or(BlockError::UnknownSequence(seq_id))?;
        let n = table.len();
        self.free.extend(table);
        Ok(n)
    }

    pub fn block_table(&self, seq_id: SeqId) -> Result<&[u32], BlockError> {
        self.tables
            .get(&seq_id)
            .map(Vec::as_slice)
            .ok_or(BlockError::UnknownSequence(seq_id))
    }

    pub fn has_sequence(&self, seq_id: SeqId) -> bool {
        self.tables.contains_key(&seq_id)
    }

    /// Fail if `free + used != total`, or any block is lost, duplicated or out of range.
    pub fn check_invariants(&self) -> Result<(), BlockError> {
        let mut seen = vec![false; self.total];
        let mut count = 0usize;
        let ids = self.tables.values().flatten().chain(self.free.iter());
        for &b in ids {
            let slot = seen.get_mut(b as usize).ok_or(BlockError::Corrupt(
                "blocks are lost, duplicated or out of range",
            ))?;
            if *slot {
                return Err(BlockError::Corrupt(
                    "blocks are lost, duplicated or out of range",
                ));
            }
            *slot = true;
            count += 1;
        }
        if count != self.total {
            return Err(BlockError::Corrupt(
                "blocks are lost, duplicated or out of range",
            ));
        }
        let owned: usize = self.tables.values().map(Vec::len).sum();
        if owned != self.used_blocks() {
            return Err(BlockError::Corrupt(
                "used block count does not match the block tables",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocation_is_fifo_and_free_returns_blocks_to_the_back() {
        let mut m = BlockManager::new(6, 16).unwrap();
        assert_eq!(m.allocate(1, 2).unwrap(), &[0, 1]);
        assert_eq!(m.allocate(2, 2).unwrap(), &[2, 3]);
        assert_eq!(m.free(1).unwrap(), 2);
        assert_eq!(m.allocate(3, 4).unwrap(), &[4, 5, 0, 1]);
        m.check_invariants().unwrap();
    }

    #[test]
    fn errors_leave_state_unchanged() {
        let mut m = BlockManager::new(2, 16).unwrap();
        assert!(matches!(
            m.allocate(1, 3),
            Err(BlockError::OutOfBlocks { .. })
        ));
        assert!(matches!(
            m.allocate(1, 0),
            Err(BlockError::InvalidRequest(_))
        ));
        m.allocate(1, 1).unwrap();
        assert_eq!(m.allocate(1, 1), Err(BlockError::AlreadyAllocated(1)));
        assert_eq!(m.free(9), Err(BlockError::UnknownSequence(9)));
        assert_eq!(m.free_blocks(), 1);
        m.check_invariants().unwrap();
    }

    #[test]
    fn blocks_needed_rounds_up() {
        let m = BlockManager::new(1, 16).unwrap();
        assert_eq!([0, 1, 16, 17].map(|t| m.blocks_needed(t)), [0, 1, 1, 2]);
    }
}
