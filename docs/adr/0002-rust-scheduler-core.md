# ADR 0002: Rust scheduler core behind the same interface

- Status: accepted
- Date: 2026-12-02

## Context
Tier 2 asked for a go/no-go measurement of Python scheduler overhead before porting. Tier 1 runs on the
real model (`benchmarks/results/runs.csv`) show about 0.008 ms of scheduler time per iteration against
roughly 8 ms steps, about 0.1%. Speed does not justify a port. The remaining reasons are safety (no
aliasing or hidden mutation in the block manager) and testability (a second implementation that must agree
with the reference exposes bugs in both).

## Decision
1. Port the block manager and scheduler to Rust (`rust/miniserve-core`), with PyO3 bindings in
   `rust/miniserve-py` built by maturin. The Python reference in `sched_ref/` stays the source of truth.
2. Rust handles **metadata only**. Request objects, state machines, tokens and timestamps stay in Python
   (`sched_ref/rust_scheduler.py`). One boundary crossing per `plan` and per `update`; the GIL is released
   during the Rust call.
3. Both implementations satisfy the `SchedulerLike` protocol (`sched_ref/protocol.py`). The engine loop,
   simulator and service take a `scheduler_factory`, defaulting to the Python scheduler.
4. Correctness is defined by agreement with the Python reference: hypothesis differential tests compare
   plans, stats, block tables, finished sequences and errors after every operation. Rust-only property
   tests (`proptest`) check invariants and drain-to-zero.

## Consequences
- The Rust extension is optional. Without it the differential tests skip and everything else runs.
- `update` must report results for the plan just returned. The Rust core rejects results that are
  impossible for a sequence's state (a stricter contract than the reference).
- Because per-sequence Python bookkeeping stays on the Python side, the Rust speedup is modest
  (see [tier2_report.md](../tier2_report.md)).
