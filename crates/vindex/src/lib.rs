//! `vindex`: a fast embedded vector search index in pure Rust.
//!
//! Combines a Vamana/DiskANN proximity graph with SQ8/SQ4 quantized SIMD traversal,
//! Möbius-transformed build space for maximum inner product (MIPS), query-guided
//! links for out-of-distribution (OOD) workloads, per-query recall-targeted early stopping,
//! and unbiased online recall auditing.

// Index loops are kept where they follow SIMD lane order or index several arrays together, and internal
// builders take disjoint fields as separate arguments to keep borrows clean.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub mod audit;
#[cfg(feature = "research")]
pub mod buckets;
pub(crate) mod build;
pub(crate) mod changes;
pub mod codes;
#[cfg(feature = "research")]
pub mod debug;
pub(crate) mod effort;
pub(crate) mod graph;
pub mod index;
pub(crate) mod layout;
pub mod metric;
pub mod persist;
pub(crate) mod prefetch;
pub mod progress;
pub(crate) mod prune;
pub(crate) mod qlinks;
pub(crate) mod rng;
pub(crate) mod score;
pub(crate) mod search;
pub(crate) mod store;
pub mod suggest;
pub mod tune;
pub mod usage;

pub use audit::{Checked, Estimate};
pub use index::{
    AdaptReport, BuildSpaceKind, Effort, Error, Index, Memory, Repair, Result, SearchOut, Settings,
    SpotReport, Stats, Switch, Tune,
};
pub use metric::Metric;
pub use persist::Numbers;
pub use progress::{Progress, ProgressNow};
pub use suggest::Suggestion;
pub use tune::{Trial, Tuning};
pub use usage::{Usage, UsageReport};
