//! Property tests: random operation sequences must preserve the scheduler's invariants.

use std::collections::HashMap;

use miniserve_core::{
    DecodeResult, PrefillResult, Scheduler, SchedulerConfig, SeqId, SubmitOutcome,
};
use proptest::prelude::*;

#[derive(Debug, Clone)]
enum Op {
    Submit {
        prompt: usize,
        max_tokens: usize,
        stop_after: usize,
    },
    Cancel {
        pick: usize,
    },
    Step,
}

fn op() -> impl Strategy<Value = Op> {
    prop_oneof![
        4 => (1usize..60, 1usize..40, 1usize..40)
            .prop_map(|(prompt, max_tokens, stop_after)| Op::Submit { prompt, max_tokens, stop_after }),
        1 => (0usize..64).prop_map(|pick| Op::Cancel { pick }),
        6 => Just(Op::Step),
    ]
}

fn config() -> impl Strategy<Value = SchedulerConfig> {
    (
        1usize..24,
        1usize..9,
        1usize..5,
        0usize..4,
        any::<bool>(),
        1usize..16,
    )
        .prop_map(
            |(total_blocks, block_size, max_active_seqs, max_bypass, static_batching, extra)| {
                SchedulerConfig {
                    total_blocks,
                    block_size,
                    max_active_seqs,
                    max_batch_tokens: max_active_seqs + extra,
                    max_queue: 6,
                    max_bypass,
                    static_batching,
                }
            },
        )
}

/// What the "backend" still has to do for one sequence.
struct Work {
    prompt_left: usize,
    tokens_left: usize,
    stop_after: usize, // may stop before `max_tokens`, like an EOS
    generated: usize,
}

struct Harness {
    sched: Scheduler,
    cfg: SchedulerConfig,
    work: HashMap<SeqId, Work>,
    next_id: SeqId,
}

impl Harness {
    fn new(cfg: SchedulerConfig) -> Self {
        Self {
            sched: Scheduler::new(cfg.clone()).unwrap(),
            cfg,
            work: HashMap::new(),
            next_id: 0,
        }
    }

    fn submit(&mut self, prompt: usize, max_tokens: usize, stop_after: usize) {
        let id = self.next_id;
        self.next_id += 1;
        let out = self.sched.submit(id, prompt, prompt + max_tokens).unwrap();
        if out == SubmitOutcome::Queued {
            self.work.insert(
                id,
                Work {
                    prompt_left: prompt,
                    tokens_left: max_tokens,
                    stop_after,
                    generated: 0,
                },
            );
        }
    }

    fn cancel(&mut self, pick: usize) {
        let mut ids: Vec<SeqId> = self.work.keys().copied().collect();
        ids.sort_unstable();
        if let Some(&id) = ids.get(pick % ids.len().max(1)) {
            self.sched.cancel(id);
            self.work.remove(&id);
        }
    }

    fn step(&mut self) -> Result<(), TestCaseError> {
        if !self.sched.has_work() {
            return Ok(());
        }
        let plan = self.sched.plan();
        prop_assert!(!plan.is_empty(), "scheduler made no progress");
        prop_assert!(plan.prefill_tokens() + plan.decode.len() <= self.cfg.max_batch_tokens);
        prop_assert!(self.sched.stats().active <= self.cfg.max_active_seqs);

        let prefill: Vec<PrefillResult> = plan
            .prefill
            .iter()
            .map(|w| {
                let work = self.work.get_mut(&w.seq_id).unwrap();
                assert!(
                    w.tokens <= work.prompt_left,
                    "chunk exceeds the remaining prompt"
                );
                work.prompt_left -= w.tokens;
                PrefillResult {
                    seq_id: w.seq_id,
                    tokens_processed: w.tokens,
                    done: work.prompt_left == 0,
                }
            })
            .collect();
        let decode: Vec<DecodeResult> = plan
            .decode
            .iter()
            .map(|&id| {
                let work = self.work.get_mut(&id).unwrap();
                work.tokens_left -= 1;
                work.generated += 1;
                DecodeResult {
                    seq_id: id,
                    finished: work.tokens_left == 0 || work.generated >= work.stop_after,
                }
            })
            .collect();
        for id in self.sched.update(&prefill, &decode).unwrap() {
            self.work.remove(&id);
        }
        self.sched.check_invariants().unwrap();
        for id in self.sched.take_released() {
            prop_assert!(
                !self.sched.blocks().has_sequence(id),
                "released sequence kept blocks"
            );
        }
        Ok(())
    }
}

proptest! {
    #[test]
    fn invariants_hold_and_everything_drains(
        cfg in config(),
        ops in proptest::collection::vec(op(), 1..120),
    ) {
        let mut h = Harness::new(cfg);
        for op in ops {
            match op {
                Op::Submit { prompt, max_tokens, stop_after } => h.submit(prompt, max_tokens, stop_after),
                Op::Cancel { pick } => h.cancel(pick),
                Op::Step => h.step()?,
            }
            h.sched.check_invariants().unwrap();
        }
        // No new arrivals: every remaining sequence must finish and free its blocks.
        for _ in 0..10_000 {
            if !h.sched.has_work() {
                break;
            }
            h.step()?;
        }
        prop_assert!(!h.sched.has_work(), "scheduler did not drain");
        prop_assert_eq!(h.sched.blocks().used_blocks(), 0);
        let st = h.sched.stats();
        prop_assert_eq!(st.active + st.queued, 0);
    }
}
