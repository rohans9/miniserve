//! Python bindings: one boundary crossing per scheduler call, metadata only.

use miniserve_core::{
    BlockError, DecodeResult, PrefillResult, Scheduler, SchedulerConfig, SchedulerError,
    SubmitOutcome,
};
use pyo3::exceptions::{PyKeyError, PyValueError};
use pyo3::prelude::*;

fn value_error(e: impl std::fmt::Display) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn block_error(e: BlockError) -> PyErr {
    match e {
        BlockError::UnknownSequence(id) => PyKeyError::new_err(id),
        other => value_error(other),
    }
}

fn sched_error(e: SchedulerError) -> PyErr {
    match e {
        SchedulerError::Block(b) => block_error(b),
        other => value_error(other),
    }
}

type PlanTuple = (Vec<i64>, Vec<(i64, usize)>, Vec<i64>);
type StatsTuple = (
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
    usize,
);

#[pyclass(name = "CoreScheduler", module = "miniserve_core_py")]
struct CoreScheduler {
    inner: Scheduler,
}

#[pymethods]
impl CoreScheduler {
    #[new]
    #[pyo3(signature = (
        total_blocks=4096, block_size=16, max_active_seqs=4, max_batch_tokens=2048,
        max_queue=64, max_bypass=8, static_batching=false
    ))]
    fn new(
        total_blocks: usize,
        block_size: usize,
        max_active_seqs: usize,
        max_batch_tokens: usize,
        max_queue: usize,
        max_bypass: usize,
        static_batching: bool,
    ) -> PyResult<Self> {
        let config = SchedulerConfig {
            total_blocks,
            block_size,
            max_active_seqs,
            max_batch_tokens,
            max_queue,
            max_bypass,
            static_batching,
        };
        Ok(Self {
            inner: Scheduler::new(config).map_err(sched_error)?,
        })
    }

    /// Returns True if the request was queued, False if it was rejected.
    fn submit(&mut self, seq_id: i64, prompt_len: usize, reserved_tokens: usize) -> PyResult<bool> {
        let out = self
            .inner
            .submit(seq_id, prompt_len, reserved_tokens)
            .map_err(sched_error)?;
        Ok(out == SubmitOutcome::Queued)
    }

    fn cancel(&mut self, seq_id: i64) -> bool {
        self.inner.cancel(seq_id)
    }

    fn fail(&mut self, seq_id: i64) -> PyResult<bool> {
        self.inner.fail(seq_id).map_err(sched_error)
    }

    /// Returns `(admitted, [(seq_id, tokens)], decode)`.
    fn plan(&mut self, py: Python<'_>) -> PlanTuple {
        let plan = py.detach(|| self.inner.plan());
        let prefill = plan.prefill.iter().map(|w| (w.seq_id, w.tokens)).collect();
        (plan.admitted, prefill, plan.decode)
    }

    /// Takes `[(seq_id, tokens_processed, done)]` and `[(seq_id, finished)]`; returns completed ids.
    fn update(
        &mut self,
        py: Python<'_>,
        prefill: Vec<(i64, usize, bool)>,
        decode: Vec<(i64, bool)>,
    ) -> PyResult<Vec<i64>> {
        let prefill: Vec<PrefillResult> = prefill
            .into_iter()
            .map(|(seq_id, tokens_processed, done)| PrefillResult {
                seq_id,
                tokens_processed,
                done,
            })
            .collect();
        let decode: Vec<DecodeResult> = decode
            .into_iter()
            .map(|(seq_id, finished)| DecodeResult { seq_id, finished })
            .collect();
        py.detach(|| self.inner.update(&prefill, &decode))
            .map_err(sched_error)
    }

    fn take_released(&mut self) -> Vec<i64> {
        self.inner.take_released()
    }

    fn stats(&self) -> StatsTuple {
        let s = self.inner.stats();
        (
            s.queued,
            s.active,
            s.prefilling,
            s.running,
            s.free_blocks,
            s.used_blocks,
            s.tokens_in_use,
            s.completed,
            s.rejected,
            s.cancelled,
            s.failed,
        )
    }

    #[getter]
    fn has_work(&self) -> bool {
        self.inner.has_work()
    }

    #[getter]
    fn total_blocks(&self) -> usize {
        self.inner.blocks().total_blocks()
    }

    #[getter]
    fn block_size(&self) -> usize {
        self.inner.blocks().block_size()
    }

    #[getter]
    fn free_blocks(&self) -> usize {
        self.inner.blocks().free_blocks()
    }

    #[getter]
    fn used_blocks(&self) -> usize {
        self.inner.blocks().used_blocks()
    }

    fn blocks_needed(&self, num_tokens: usize) -> usize {
        self.inner.blocks().blocks_needed(num_tokens)
    }

    fn can_allocate(&self, num_blocks: usize) -> bool {
        self.inner.blocks().can_allocate(num_blocks)
    }

    fn block_table(&self, seq_id: i64) -> PyResult<Vec<u32>> {
        self.inner
            .blocks()
            .block_table(seq_id)
            .map(<[u32]>::to_vec)
            .map_err(block_error)
    }

    fn has_sequence(&self, seq_id: i64) -> bool {
        self.inner.blocks().has_sequence(seq_id)
    }

    fn check_invariants(&self) -> PyResult<()> {
        self.inner.check_invariants().map_err(sched_error)
    }
}

#[pymodule]
fn miniserve_core_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<CoreScheduler>()
}
