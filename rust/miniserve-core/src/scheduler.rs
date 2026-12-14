//! FIFO scheduler with memory-aware admission, bounded bypass and chunked prefill.
//!
//! A port of `miniserve.sched_ref.scheduler.Scheduler` that tracks metadata only: token ids,
//! timestamps and request objects stay on the Python side. The engine loop crosses the boundary
//! once per iteration with `plan` and once with `update`.
//!
//! Policy (identical to the reference)
//! - Admission is FIFO while fewer than `max_active_seqs` are active and the block pool can hold
//!   `prompt + max_tokens` tokens (full reservation, so no preemption).
//! - If the head cannot fit, later requests that fit may be admitted ahead of it, but each request
//!   is bypassed by at most `max_bypass` later arrivals; after that it blocks everything behind it.
//! - `static_batching` admits only when no sequence is active; `max_active_seqs = 1` is sequential.
//! - Each iteration spends at most `max_batch_tokens`: one token per running sequence first, then
//!   prompt chunks for prefilling sequences in admission order.

use std::collections::{HashMap, VecDeque};
use std::fmt;

use crate::block_manager::{BlockError, BlockManager, SeqId};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SchedulerError {
    InvalidConfig(&'static str),
    DuplicateRequest(SeqId),
    /// The caller reported a result that is impossible for the sequence's current state.
    IllegalState {
        seq_id: SeqId,
        action: &'static str,
    },
    Block(BlockError),
}

impl fmt::Display for SchedulerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(m) => f.write_str(m),
            Self::DuplicateRequest(id) => write!(f, "request {id} is already in the scheduler"),
            Self::IllegalState { seq_id, action } => {
                write!(
                    f,
                    "cannot {action} for sequence {seq_id} in its current state"
                )
            }
            Self::Block(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for SchedulerError {}

impl From<BlockError> for SchedulerError {
    fn from(e: BlockError) -> Self {
        Self::Block(e)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SchedulerConfig {
    pub total_blocks: usize,
    pub block_size: usize,
    pub max_active_seqs: usize,
    pub max_batch_tokens: usize,
    pub max_queue: usize,
    pub max_bypass: usize,
    pub static_batching: bool,
}

impl Default for SchedulerConfig {
    fn default() -> Self {
        Self {
            total_blocks: 4096,
            block_size: 16,
            max_active_seqs: 4,
            max_batch_tokens: 2048,
            max_queue: 64,
            max_bypass: 8,
            static_batching: false,
        }
    }
}

impl SchedulerConfig {
    pub fn validate(&self) -> Result<(), SchedulerError> {
        let sizes = [
            self.total_blocks,
            self.block_size,
            self.max_active_seqs,
            self.max_queue,
        ];
        if sizes.iter().any(|&v| v < 1) {
            return Err(SchedulerError::InvalidConfig(
                "block and queue sizes and max_active_seqs must be at least 1",
            ));
        }
        if self.max_batch_tokens <= self.max_active_seqs {
            return Err(SchedulerError::InvalidConfig(
                "max_batch_tokens must exceed max_active_seqs so prefill can progress",
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeqState {
    Queued,
    Admitted,
    Prefilling,
    Running,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SubmitOutcome {
    Queued,
    Rejected,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Terminal {
    Completed,
    Rejected,
    Cancelled,
    Failed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillWork {
    pub seq_id: SeqId,
    pub tokens: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct IterationPlan {
    pub admitted: Vec<SeqId>,
    pub prefill: Vec<PrefillWork>,
    pub decode: Vec<SeqId>,
}

impl IterationPlan {
    pub fn prefill_tokens(&self) -> usize {
        self.prefill.iter().map(|w| w.tokens).sum()
    }

    pub fn is_empty(&self) -> bool {
        self.prefill.is_empty() && self.decode.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillResult {
    pub seq_id: SeqId,
    pub tokens_processed: usize,
    pub done: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeResult {
    pub seq_id: SeqId,
    pub finished: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SchedulerStats {
    pub queued: usize,
    pub active: usize,
    pub prefilling: usize,
    pub running: usize,
    pub free_blocks: usize,
    pub used_blocks: usize,
    /// Prompt tokens prefilled plus tokens generated, over active sequences.
    pub tokens_in_use: usize,
    pub completed: usize,
    pub rejected: usize,
    pub cancelled: usize,
    pub failed: usize,
}

#[derive(Debug, Clone)]
struct Meta {
    prompt_len: usize,
    reserved_tokens: usize,
    state: SeqState,
    prefilled: usize,
    generated: usize,
    bypassed: usize,
}

#[derive(Debug, Clone)]
pub struct Scheduler {
    config: SchedulerConfig,
    blocks: BlockManager,
    queue: VecDeque<SeqId>,
    active: Vec<SeqId>, // admission order
    live: HashMap<SeqId, Meta>,
    released: Vec<SeqId>,
    totals: [usize; 4],
}

impl Scheduler {
    pub fn new(config: SchedulerConfig) -> Result<Self, SchedulerError> {
        config.validate()?;
        let blocks = BlockManager::new(config.total_blocks, config.block_size)?;
        Ok(Self {
            config,
            blocks,
            queue: VecDeque::new(),
            active: Vec::new(),
            live: HashMap::new(),
            released: Vec::new(),
            totals: [0; 4],
        })
    }

    pub fn config(&self) -> &SchedulerConfig {
        &self.config
    }

    pub fn blocks(&self) -> &BlockManager {
        &self.blocks
    }

    pub fn has_work(&self) -> bool {
        !self.live.is_empty()
    }

    pub fn state(&self, seq_id: SeqId) -> Option<SeqState> {
        self.live.get(&seq_id).map(|m| m.state)
    }

    /// Queue a request, or reject it if the queue is full or it can never fit.
    pub fn submit(
        &mut self,
        seq_id: SeqId,
        prompt_len: usize,
        reserved_tokens: usize,
    ) -> Result<SubmitOutcome, SchedulerError> {
        if self.live.contains_key(&seq_id) {
            return Err(SchedulerError::DuplicateRequest(seq_id));
        }
        let needs = self.blocks.blocks_needed(reserved_tokens);
        if needs > self.blocks.total_blocks() || self.queue.len() >= self.config.max_queue {
            self.totals[Terminal::Rejected as usize] += 1;
            return Ok(SubmitOutcome::Rejected);
        }
        self.queue.push_back(seq_id);
        self.live.insert(
            seq_id,
            Meta {
                prompt_len,
                reserved_tokens,
                state: SeqState::Queued,
                prefilled: 0,
                generated: 0,
                bypassed: 0,
            },
        );
        Ok(SubmitOutcome::Queued)
    }

    pub fn cancel(&mut self, seq_id: SeqId) -> bool {
        self.terminate(seq_id, Terminal::Cancelled)
    }

    /// Fail an admitted sequence. Returns false for unknown ids, and an error for queued ones
    /// (a request must be admitted before it can fail, as in the reference state machine).
    pub fn fail(&mut self, seq_id: SeqId) -> Result<bool, SchedulerError> {
        match self.live.get(&seq_id) {
            None => Ok(false),
            Some(m) if m.state == SeqState::Queued => Err(SchedulerError::IllegalState {
                seq_id,
                action: "fail",
            }),
            Some(_) => Ok(self.terminate(seq_id, Terminal::Failed)),
        }
    }

    pub fn plan(&mut self) -> IterationPlan {
        let decode: Vec<SeqId> = self
            .active
            .iter()
            .copied()
            .filter(|id| self.live[id].state == SeqState::Running)
            .collect();
        let admitted = self.admit();
        let mut budget = self.config.max_batch_tokens as i64 - decode.len() as i64;
        let mut prefill = Vec::new();
        for &id in &self.active {
            let meta = self.live.get_mut(&id).expect("active sequences are live");
            if !matches!(meta.state, SeqState::Admitted | SeqState::Prefilling) || budget <= 0 {
                continue;
            }
            let remaining = meta.prompt_len.saturating_sub(meta.prefilled);
            let chunk = remaining.min(budget as usize);
            meta.state = SeqState::Prefilling;
            prefill.push(PrefillWork {
                seq_id: id,
                tokens: chunk,
            });
            budget -= chunk as i64;
        }
        IterationPlan {
            admitted,
            prefill,
            decode,
        }
    }

    /// Apply backend results for the iteration that just ran. Returns the sequences that
    /// completed, in decode order. Results for sequences no longer active are ignored.
    pub fn update(
        &mut self,
        prefill: &[PrefillResult],
        decode: &[DecodeResult],
    ) -> Result<Vec<SeqId>, SchedulerError> {
        for p in prefill {
            let Some(meta) = self
                .live
                .get_mut(&p.seq_id)
                .filter(|m| m.state != SeqState::Queued)
            else {
                continue;
            };
            if meta.state != SeqState::Prefilling {
                return Err(SchedulerError::IllegalState {
                    seq_id: p.seq_id,
                    action: "apply prefill",
                });
            }
            meta.prefilled += p.tokens_processed;
            if p.done {
                meta.state = SeqState::Running;
            }
        }
        let mut completed = Vec::new();
        for d in decode {
            let Some(meta) = self
                .live
                .get_mut(&d.seq_id)
                .filter(|m| m.state != SeqState::Queued)
            else {
                continue;
            };
            if meta.state != SeqState::Running {
                return Err(SchedulerError::IllegalState {
                    seq_id: d.seq_id,
                    action: "apply decode",
                });
            }
            meta.generated += 1;
            if d.finished {
                self.terminate(d.seq_id, Terminal::Completed);
                completed.push(d.seq_id);
            }
        }
        Ok(completed)
    }

    /// Ids of admitted sequences that ended since the last call; the backend must drop them.
    pub fn take_released(&mut self) -> Vec<SeqId> {
        std::mem::take(&mut self.released)
    }

    pub fn stats(&self) -> SchedulerStats {
        let mut s = SchedulerStats {
            queued: self.queue.len(),
            active: self.active.len(),
            free_blocks: self.blocks.free_blocks(),
            used_blocks: self.blocks.used_blocks(),
            completed: self.totals[Terminal::Completed as usize],
            rejected: self.totals[Terminal::Rejected as usize],
            cancelled: self.totals[Terminal::Cancelled as usize],
            failed: self.totals[Terminal::Failed as usize],
            ..SchedulerStats::default()
        };
        for id in &self.active {
            let m = &self.live[id];
            match m.state {
                SeqState::Running => s.running += 1,
                _ => s.prefilling += 1,
            }
            s.tokens_in_use += m.prefilled + m.generated;
        }
        s
    }

    fn admit(&mut self) -> Vec<SeqId> {
        let mut admitted = Vec::new();
        if self.config.static_batching && !self.active.is_empty() {
            return admitted;
        }
        let mut skipped: Vec<SeqId> = Vec::new();
        let candidates: Vec<SeqId> = self.queue.iter().copied().collect();
        for id in candidates {
            if self.active.len() >= self.config.max_active_seqs {
                break;
            }
            let needs = self.blocks.blocks_needed(self.live[&id].reserved_tokens);
            if !self.blocks.can_allocate(needs) {
                skipped.push(id);
                continue;
            }
            // Admitting past a request already at its bypass limit would break the bound.
            if skipped
                .iter()
                .any(|s| self.live[s].bypassed >= self.config.max_bypass)
            {
                break;
            }
            let pos = self
                .queue
                .iter()
                .position(|&q| q == id)
                .expect("candidate is queued");
            self.queue.remove(pos);
            self.blocks
                .allocate(id, needs)
                .expect("can_allocate was checked");
            self.live
                .get_mut(&id)
                .expect("queued sequences are live")
                .state = SeqState::Admitted;
            self.active.push(id);
            for s in &skipped {
                self.live
                    .get_mut(s)
                    .expect("skipped sequences are live")
                    .bypassed += 1;
            }
            admitted.push(id);
        }
        admitted
    }

    fn terminate(&mut self, seq_id: SeqId, target: Terminal) -> bool {
        let Some(meta) = self.live.remove(&seq_id) else {
            return false;
        };
        if meta.state == SeqState::Queued {
            let pos = self
                .queue
                .iter()
                .position(|&q| q == seq_id)
                .expect("queued sequence");
            self.queue.remove(pos);
        } else {
            let pos = self
                .active
                .iter()
                .position(|&a| a == seq_id)
                .expect("active sequence");
            self.active.remove(pos);
            self.blocks
                .free(seq_id)
                .expect("active sequences hold blocks");
            self.released.push(seq_id);
        }
        self.totals[target as usize] += 1;
        true
    }

    /// Fail if internal bookkeeping disagrees with itself; used by tests and the soak check.
    pub fn check_invariants(&self) -> Result<(), SchedulerError> {
        self.blocks.check_invariants()?;
        let bad = |m| SchedulerError::Block(BlockError::Corrupt(m));
        if self.live.len() != self.queue.len() + self.active.len() {
            return Err(bad("live set does not match queue plus active"));
        }
        if self.active.iter().any(|id| !self.blocks.has_sequence(*id)) {
            return Err(bad("active sequence without blocks"));
        }
        Ok(())
    }
}
