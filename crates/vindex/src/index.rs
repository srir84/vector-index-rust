//! The public index: settings, build, search, statistics.

use std::collections::{BTreeMap, HashMap};
use std::hash::{BuildHasher, Hasher};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use rayon::prelude::*;
use serde::Serialize;

use crate::build::{back_links, out_links_batch_cancellable};
use crate::effort::{self, KTable, Learned, L1, MAX_CALIBRATED_K};
use crate::graph::Graph;
use crate::metric::{dot, normalize, Metric};
use crate::prune::BuildSpace;
use crate::qlinks;
use crate::rng::Rng;
use crate::codes::Codes;
use crate::prefetch::prefetch_bytes;
use crate::progress::Progress;
use crate::score::{CodeScore, FullScore, Score};
use std::sync::{Arc, Mutex, RwLock};
use crate::search::{finish_plain, finish_rerank, pack_dist_key, seed, unpack_dist_key, walk, walk_filtered, walk_with, Scratch, SlotMask, SortedList};
use crate::store::Store;
use crate::audit::{Checked, Estimate, Sample, SpotChecks, RELEARN_MIN};
use crate::tune::Tuning;
use crate::usage::{Usage, UsageReport};

/// An error with a plain message.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Error(pub(crate) String);

impl Error {
    /// Human-readable error message.
    pub fn message(&self) -> &str {
        &self.0
    }

    /// Whether this error resulted from cooperative build cancellation (`Index::cancel_build` / `Progress::cancel`).
    pub fn is_cancelled(&self) -> bool {
        self.0 == "build cancelled"
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

fn err<T>(msg: impl Into<String>) -> Result<T> {
    Err(Error(msg.into()))
}

/// Refuse numbers that are not finite: a NaN distance has no place in a sorted list.
pub(crate) fn check_finite(x: &[f32], what: &str) -> Result<()> {
    if x.iter().all(|v| v.is_finite()) {
        Ok(())
    } else {
        err(format!("{what} hold a number that is not finite (NaN or infinity)"))
    }
}

/// Where links are built: the real numbers, or flipped copies x / |x|^2 (best-score data).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum BuildSpaceKind {
    /// Flipped for best score, the real numbers otherwise.
    Auto,
    Same,
    Flipped,
}

/// Whether the build runs trial benchmarks to pick graph degree and slack automatically.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Tune {
    Auto,
    Off,
}

/// A switch that can also decide for itself.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Switch {
    Auto,
    On,
    Off,
}

/// How a delete repairs neighbors that pointed to the deleted item: `Append` appends its
/// replacements while there is room (parts 1 to 4, with 3 replacements), `Prune` the whole list again as a build
/// would, or `Occlude` (part 5's default, with 8): add a replacement only where the item's own links do not already
/// reach that way (a build's rule, kept links first). On Landmark at full size, 210,831 changes left a drift of
/// -1.08 points with `Append`, -4.96 with `Prune` (lists fell to 10 links), and -0.63 with `Occlude` and 8.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum Repair {
    Append,
    Prune,
    Occlude,
}

/// Every setting, with the final design's defaults (DESIGN.md section 1).
#[derive(Clone, Debug, Serialize)]
pub struct Settings {
    pub r: usize,
    pub l_build: usize,
    pub alpha: f32,
    pub degree_slack: f32,
    pub build_space: BuildSpaceKind,
    pub seed: u64,
    pub max_batch_frac: f32,
    pub code_bits: u8,
    pub rerank: usize,
    pub question_links: Switch,
    pub ood_ratio: f32,
    pub q_topk: usize,
    pub q_links_max: usize,
    pub q_rounds: usize,
    pub learned_effort: bool,
    pub effort_questions: usize,
    pub n_replace: usize,
    pub qlinks_refresh_every: u64,
    pub cleanup_batch: usize,
    /// Spare slots reserved at build, as a share of the items (room for adds before the arrays grow).
    pub spare: f32,
    /// Track online usage statistics during search.
    pub track_usage: bool,
    /// Spot checks may cost this share of the checks searches make (DESIGN.md section 14); 0 turns them off.
    pub audit_budget: f64,
    /// Learn the effort table on sample questions the question links do not use (DESIGN.md section 15).
    pub effort_apart: bool,
    /// After this many new spot-checked questions, learn the effort table again from them if the spot checks
    /// show a target missed (DESIGN.md section 15); 0 never does it on its own.
    pub relearn_every: u64,
    /// Pick links per item and slack at build, on a trial (DESIGN.md section 16).
    pub tune: Tune,
    /// The accuracy the tuning aims at.
    pub tune_target: f64,
    /// The tuning skips choices that keep more bytes per item in memory than this (0: no limit).
    pub max_bytes_per_item: usize,
    /// After the build, renumber items so linked items sit near each other in memory (DESIGN.md section 18).
    pub renumber: bool,
    /// How a question is held against the 1-byte copies: 32 (floats), or 16 or 8 (whole numbers; DESIGN.md
    /// section 19). Changes the walk's distances slightly; the re-check with the full numbers is unchanged.
    pub question_bits: u8,
    /// Extra links for popular items (part 3, DESIGN.md section 22): `Auto` makes them when the sample questions'
    /// answers bunch up on few items and, when the tuning runs, keeps them only if faster; `On` always keeps them
    /// (with question links); `Off` never makes them.
    pub popular_links: Switch,
    /// How a delete repairs neighbors that pointed to the deleted item.
    pub repair: Repair,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            r: 32,
            l_build: 200,
            alpha: 1.2,
            degree_slack: 1.3,
            build_space: BuildSpaceKind::Auto,
            seed: 7,
            max_batch_frac: 0.02,
            code_bits: 8,
            rerank: 50,
            question_links: Switch::Auto,
            ood_ratio: 1.5,
            q_topk: 32,
            q_links_max: 16,
            q_rounds: 2,
            learned_effort: true,
            effort_questions: 3000,
            n_replace: 8,
            qlinks_refresh_every: 0,
            cleanup_batch: 1000,
            spare: 0.12,
            track_usage: true,
            audit_budget: 0.02,
            effort_apart: true,
            relearn_every: 500,
            tune: Tune::Auto,
            tune_target: 0.95,
            max_bytes_per_item: 0,
            renumber: true,
            question_bits: 16,
            popular_links: Switch::Auto,
            repair: Repair::Occlude,
        }
    }
}

impl Settings {
    /// Link slots per item: room to grow before a list is pruned back to `r` (DiskANN uses 1.3 x r).
    pub fn slots(&self) -> usize {
        self.r.max((self.degree_slack * self.r as f32) as usize)
    }

    /// Set one setting from text (used by the Python package).
    pub fn set(&mut self, key: &str, value: &str) -> Result<()> {
        fn num<T: std::str::FromStr>(k: &str, v: &str) -> Result<T> {
            v.parse::<T>().map_err(|_| Error(format!("setting {k}: cannot read {v:?}")))
        }
        fn flag(k: &str, v: &str) -> Result<bool> {
            match v {
                "true" | "True" | "1" | "on" | "yes" => Ok(true),
                "false" | "False" | "0" | "off" | "no" => Ok(false),
                _ => err(format!("{k}: use true or false, not {v:?}")),
            }
        }
        match key {
            "r" => self.r = num(key, value)?,
            "l_build" => self.l_build = num(key, value)?,
            "alpha" => self.alpha = num(key, value)?,
            "degree_slack" => self.degree_slack = num(key, value)?,
            "seed" => self.seed = num(key, value)?,
            "max_batch_frac" => self.max_batch_frac = num(key, value)?,
            "code_bits" => self.code_bits = num(key, value)?,
            "rerank" => self.rerank = num(key, value)?,
            "ood_ratio" => self.ood_ratio = num(key, value)?,
            "q_topk" => self.q_topk = num(key, value)?,
            "q_links_max" => self.q_links_max = num(key, value)?,
            "q_rounds" => self.q_rounds = num(key, value)?,
            "effort_questions" => self.effort_questions = num(key, value)?,
            "n_replace" => self.n_replace = num(key, value)?,
            "qlinks_refresh_every" => self.qlinks_refresh_every = num(key, value)?,
            "cleanup_batch" => self.cleanup_batch = num(key, value)?,
            "spare" => self.spare = num(key, value)?,
            "audit_budget" => self.audit_budget = num(key, value)?,
            "relearn_every" => self.relearn_every = num(key, value)?,
            "tune_target" => self.tune_target = num(key, value)?,
            "max_bytes_per_item" => self.max_bytes_per_item = num(key, value)?,
            "tune" => {
                self.tune = match value {
                    "auto" | "on" | "true" | "True" => Tune::Auto,
                    "off" | "false" | "False" => Tune::Off,
                    _ => return err(format!("tune: use auto or off, not {value:?}")),
                }
            }
            "learned_effort" => self.learned_effort = flag(key, value)?,
            "track_usage" => self.track_usage = flag(key, value)?,
            "effort_apart" => self.effort_apart = flag(key, value)?,
            "renumber" => self.renumber = flag(key, value)?,
            "question_bits" => self.question_bits = num(key, value)?,
            "build_space" => {
                self.build_space = match value {
                    "auto" => BuildSpaceKind::Auto,
                    "same" => BuildSpaceKind::Same,
                    "flipped" | "mobius" => BuildSpaceKind::Flipped,
                    _ => return err(format!("build_space: use auto, same or flipped, not {value:?}")),
                }
            }
            "question_links" | "popular_links" => {
                let v = match value {
                    "auto" => Switch::Auto,
                    "on" | "true" | "True" => Switch::On,
                    "off" | "false" | "False" => Switch::Off,
                    _ => return err(format!("{key}: use auto, on or off, not {value:?}")),
                };
                if key == "question_links" {
                    self.question_links = v;
                } else {
                    self.popular_links = v;
                }
            }
            "repair" => {
                self.repair = match value {
                    "append" => Repair::Append,
                    "prune" => Repair::Prune,
                    "occlude" => Repair::Occlude,
                    _ => return err(format!("repair: use append, prune or occlude, not {value:?}")),
                }
            }
            _ => return err(format!("unknown setting {key:?}")),
        }
        Ok(())
    }
}

/// Options controlling [`Index::build_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct BuildOptions {
    /// Optional upper bound on estimated peak RAM bytes allocated by the index during build
    /// (including temporary flipped build vectors and tuning trials when enabled).
    pub max_memory_bytes: Option<usize>,
}

/// How hard a search looks: a fixed list size, or a target accuracy (learned effort).
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub enum Effort {
    List(usize),
    Target(f64),
}

/// Results of a batch search: k per question (-1 / infinity where fewer were found), and checks per question.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SearchOut {
    pub k: usize,
    pub ids: Vec<i64>,
    pub dists: Vec<f32>,
    pub checks: Vec<u64>,
}

impl SearchOut {
    /// Number of queries in this batch result.
    pub fn queries(&self) -> usize {
        self.checks.len()
    }

    /// Valid `(id, distance)` pairs for query `i`, skipping `-1` padding when fewer than `k` items exist.
    pub fn hits(&self, i: usize) -> impl Iterator<Item = (u64, f32)> + '_ {
        let start = i * self.k;
        let end = start + self.k;
        self.ids[start..end]
            .iter()
            .zip(&self.dists[start..end])
            .filter_map(|(&id, &d)| (id >= 0).then_some((id as u64, d)))
    }
}

/// Strategy chosen by [`Index::search_filtered`] based on filter selectivity and storage mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub enum FilterStrategy {
    /// Exact brute-force scan over every allowed live item (recall = 1.0).
    Exact,
    /// Traverse all live graph vertices while collecting and reranking only allowed items (uncalibrated approximate).
    GraphWalk,
}

/// Results of a constrained ID-allowlist filtered search.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct FilteredSearchOut {
    pub out: SearchOut,
    /// Execution strategy selected for this allowlist (`Exact` on small allowlists, `GraphWalk` otherwise).
    /// Note: storage-specific exact thresholds mean RAM and SSD modes may pick different strategies near the crossover.
    pub strategy: FilterStrategy,
    /// Distinct live items in the index matching `allow`.
    pub allowed_live: usize,
    /// Fraction of live index items matching `allow` (`0.0` when the index has no live items).
    pub selectivity: f64,
    /// Number of queries in a `GraphWalk` batch that underfilled `< min(k, allowed_live)` and were rescued by exact scan.
    pub rescued_queries: usize,
}

impl FilteredSearchOut {
    /// Whether the batch ran exact brute-force (recall = 1.0) — either via `FilterStrategy::Exact` or
    /// when every query in a non-empty batch was rescued by exact scan.
    #[inline]
    pub fn is_exact(&self) -> bool {
        self.strategy == FilterStrategy::Exact || (self.queries() > 0 && self.rescued_queries == self.queries())
    }

    /// Number of queries in this filtered batch result.
    #[inline]
    pub fn queries(&self) -> usize {
        self.out.queries()
    }

    /// Valid `(id, distance)` pairs for query `i`, skipping `-1` padding when fewer than `k` allowed items exist.
    #[inline]
    pub fn hits(&self, i: usize) -> impl Iterator<Item = (u64, f32)> + '_ {
        self.out.hits(i)
    }
}

/// Facts about the index, for checking.
#[derive(Clone, Debug, Default, PartialEq, Serialize)]
pub struct Stats {
    pub items: usize,
    pub start: u32,
    pub build_checks: u64,
    pub change_checks: u64,
    pub mean_links: f64,
    pub no_links_in: usize,
    pub unreachable: usize,
    pub build_space: &'static str,
    pub ood_ratio: Option<f32>,
    pub question_links: bool,
    pub question_link_items: usize,
    /// Items with extra links (part 3), and how many extra links there are.
    pub popular_items: usize,
    pub extra_links: usize,
}

/// Summary returned by [`Index::adapt_queries`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct AdaptReport {
    /// Measured out-of-distribution ratio (query-to-item median cosine distance over item-to-item median), if tested.
    pub ood_ratio: Option<f32>,
    /// Whether query-guided links are active after adaptation.
    pub question_links: bool,
    /// Number of items whose link lists were updated by query links.
    pub question_link_items: usize,
    /// Number of popular items given extra hub links.
    pub popular_items: usize,
    /// Number of queries used to calibrate the learned effort table.
    pub effort_questions: usize,
}

/// Immutable snapshot of a calibrated effort table, its monitor epoch, and the mutation generation
/// it was calibrated against. Always published and read atomically as one `Arc<Calibrated>`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Calibrated {
    pub table: Learned,
    pub epoch: u64,
    pub generation: u64,
}

/// Cached build-time structural and codec health measurements (read by `diagnostics()` in O(1)).
#[derive(Clone, Debug)]
pub(crate) struct BuildHealth {
    pub(crate) generation: u64,
    pub(crate) live_items: usize,
    pub(crate) unreachable: usize,
    pub(crate) codec_probes: usize,
    pub(crate) initial_codec_recall: f64,
    pub(crate) initial_codec_zero_hits: f64,
    pub(crate) codec_fallback: Option<&'static str>,
    /// True when `codec_fallback` actually repaired accuracy (false when blocked by `max_bytes_per_item`).
    pub(crate) codec_repaired: bool,
}

/// The vector index.
///
/// Build once with [`Index::build`] (optionally without training queries), search with [`Index::search`],
/// adapt to real query traffic with [`Index::adapt_queries`], mutate in place with [`Index::add`] /
/// [`Index::delete`] / [`Index::update`], and persist with [`Index::save`] / [`Index::load`].
pub struct Index {
    pub(crate) dim: usize,
    pub(crate) metric: Metric,
    pub(crate) s: Settings,
    /// Full numbers (search space), slot-major.
    pub(crate) store: Store,
    /// Build copies (flipped), materialized temporarily during build/linking and lazily on mutation.
    pub(crate) flipped: Option<Vec<f32>>,
    pub(crate) graph: Graph,
    pub(crate) ext: Vec<u64>,
    pub(crate) slot_of: HashMap<u64, u32>,
    pub(crate) n_used: usize,
    pub(crate) start: u32,
    pub(crate) build_checks: u64,
    pub(crate) change_checks: u64,
    /// Learned effort snapshot (`table`, `epoch`, `generation`), behind a lock so it can be relearned while searches run.
    pub(crate) effort: RwLock<Option<Arc<Calibrated>>>,
    /// Training queries kept when query links are active.
    pub(crate) train_q: Option<Vec<f32>>,
    /// Measured out-of-distribution ratio, when the test ran.
    pub(crate) ood_ratio: Option<f32>,
    /// Items whose links were updated by the last round of query links.
    pub(crate) question_link_items: usize,
    /// Quantized codes (8-bit or 4-bit), when enabled.
    pub(crate) codes: Option<Codes>,
    /// Freed slots ready for reuse, and deleted slots waiting to be recycled in a batch.
    pub(crate) free: Vec<u32>,
    pub(crate) pending_free: Vec<u32>,
    /// Mutations since build.
    pub(crate) changes: u64,
    /// Monotonic mutation generation (incremented on every add/delete/update) to detect stale audit samples.
    pub(crate) generation: u64,
    /// Reusable scratch buffer for single-item mutations (avoids allocating/zeroing O(capacity) per change).
    pub(crate) link_scratch: crate::build::LinkScratch,
    /// Usage counters and spot checks, merged once per search call.
    pub(crate) monitor: Mutex<Monitor>,
    /// Cached `(median_item_gap_f64, generation)` baseline (invalidated after heavy churn or `adapt_queries`).
    pub(crate) item_gap: Mutex<Option<(f64, u64)>>,
    /// What build-time autotuning tried and chose, when `tune == Tune::Auto` ran.
    pub(crate) tuning: Option<Tuning>,
    /// Cached build-time structural and quantization health (in-memory only; never persisted).
    pub(crate) build_health: Option<BuildHealth>,
    /// Experimental bucket search index (`research` feature only).
    #[cfg(feature = "research")]
    pub buckets: Option<crate::buckets::Buckets>,
    /// Current build progress, readable concurrently while `build` runs.
    pub(crate) progress: Arc<Progress>,
}

const _: fn() = || {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Index>();
};

/// Bytes kept in memory, by part (DESIGN.md section 10).
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Memory {
    pub items: usize,
    pub links: usize,
    pub numbers: usize,
    pub other: usize,
    pub total: usize,
    /// Full-vector bytes memory-mapped from SSD when loaded with `vectors="ssd"` (`0` in RAM mode).
    pub full_numbers_on_ssd: usize,
}

/// Compute the slot capacity allocated during build for `n` items and `spare` fraction.
pub(crate) fn build_capacity(n: usize, spare: f32) -> Result<usize> {
    if spare > 0.0 {
        let scaled = (n as f64) * (1.0 + spare as f64);
        if !scaled.is_finite() || scaled > (usize::MAX - 16) as f64 {
            return err("build capacity overflows");
        }
        Ok((scaled as usize).saturating_add(16).max(n))
    } else {
        Ok(n)
    }
}

/// Closed-form phase-by-phase estimate of peak RAM bytes allocated by `Index` during `build`,
/// including resident structures (`Store`, `Graph`, `ext`, `slot_of`, optional `train_q`, `Graph::extra`,
/// quantized `Codes`) and peak phase-local temporaries (flipped build copies, linking outputs/backlinks,
/// per-worker `Visited` arrays, query-link answer/pair buffers, duplicate/reachability repair scratch,
/// BFS renumbering maps, and effort-calibration buffers).
pub fn estimate_build_bytes(
    n: usize,
    dim: usize,
    metric: Metric,
    s: &Settings,
    train_q_floats: usize,
    threads: usize,
) -> Result<usize> {
    let cap = build_capacity(n, s.spare)?;
    let slots = s.slots();
    let workers = threads.max(1);
    let n_train = if dim > 0 { train_q_floats / dim } else { 0 };
    let uses_flipped = match s.build_space {
        BuildSpaceKind::Auto => metric == Metric::Ip,
        BuildSpaceKind::Same => false,
        BuildSpaceKind::Flipped => metric != Metric::Cos,
    };

    let add = |acc: usize, b: usize| -> Result<usize> {
        acc.checked_add(b).ok_or_else(|| Error("build memory estimate overflows".into()))
    };
    let mul = |a: usize, b: usize| -> Result<usize> {
        a.checked_mul(b).ok_or_else(|| Error("build memory estimate overflows".into()))
    };

    // Resident base structures (live across all post-allocation build phases).
    let store_bytes = mul(mul(cap, dim)?, 4)?;
    let nbrs_bytes = mul(mul(cap, slots)?, 4)?;
    let graph_meta = mul(cap, 5)?; // deg (4) + alive (1)
    let ext_bytes = mul(cap, 8)?;
    // Hashbrown rounds bucket count to power-of-two at 7/8 load factor (16B entry + 1B ctrl); keep >= 24*n to match `memory()`.
    let hb_buckets = (n.saturating_mul(8) / 7).max(8).checked_next_power_of_two().unwrap_or(usize::MAX);
    let slot_of_bytes = mul(n, 24)?.max(hb_buckets.saturating_mul(17));
    let train_q_bytes = if s.question_links != Switch::Off && train_q_floats > 0 {
        mul(train_q_floats, 4)?
    } else {
        0
    };

    let mut resident_base = 0usize;
    for part in [store_bytes, nbrs_bytes, graph_meta, ext_bytes, slot_of_bytes, train_q_bytes] {
        resident_base = add(resident_base, part)?;
    }

    // Worst-case resident `Graph::extra` when query + popular links may run.
    let extra_resident = if s.question_links != Switch::Off && s.popular_links != Switch::Off && n_train > 0 && n > 1 {
        let max_pop_items = n.min(n_train.saturating_mul(POPULAR_TOP));
        let max_extra_links = mul(max_pop_items, POPULAR_MAX.min(n - 1))?;
        add(mul(cap, 5)?, mul(max_extra_links, 4)?)?
    } else {
        0
    };

    // Quantized codes (allocated after `flipped` is dropped).
    let codes_bytes = if s.code_bits != 0 {
        let rb = Codes::row_bytes_for(dim, s.code_bits);
        let c_data = mul(cap, rb)?;
        if metric == Metric::L2 {
            add(c_data, mul(cap, 8)?)?
        } else {
            c_data
        }
    } else {
        0
    };

    let flipped_bytes = if uses_flipped { store_bytes } else { 0 };
    let worker_visited = mul(mul(workers, cap)?, 4)?;

    // Phase 1: graph linking (resident_base + flipped + order + batch outs/backlink pairs + worker Visited).
    let max_batch = ((s.max_batch_frac * n as f32) as usize).max(1);
    let batch_tmp = mul(mul(max_batch, s.r)?, 12)?;
    let phase1 = add(add(add(add(resident_base, flipped_bytes)?, mul(n, 4)?)?, batch_tmp)?, worker_visited)?;

    // Phase 2: query-guided + popular links (still holds flipped; allocates answers + pair lists + extra).
    let phase2 = if s.question_links != Switch::Off && n_train > 0 && n >= 2 {
        let k_eff = s.q_topk.min(n);
        // Include per-query Vec<i64> header + Rayon collect/allocator overhead (64 B/query) alongside payload.
        let per_query = add(mul(k_eff, 8)?, 64)?;
        let answers_bytes = mul(n_train, per_query)?;
        let link_pairs = add(mul(mul(n_train, k_eff.saturating_sub(1))?, 16)?, mul(n, 24)?)?;
        let pop_pairs = if s.popular_links != Switch::Off {
            let top_eff = POPULAR_TOP.min(k_eff);
            add(mul(mul(n_train, top_eff.saturating_mul(top_eff.saturating_sub(1)))?, 8)?, cap)?
        } else {
            0
        };
        let q_tmp = add(add(answers_bytes, link_pairs.max(pop_pairs))?, worker_visited)?;
        add(add(add(resident_base, flipped_bytes)?, extra_resident)?, q_tmp)?
    } else {
        resident_base
    };

    // Phase 3: duplicate & reachability repair (after flipped is dropped: hashes 16B + class_of 4B + class_reps 4B + BFS 5B).
    let phase3 = add(add(resident_base, extra_resident)?, mul(n, 29)?)?;

    // Phase 4: codes + BFS renumbering (order 4B + inv 4B + BFS 5B + replacement slot_of 24B).
    let renum_tmp = if s.renumber { mul(n, 37)? } else { 0 };
    let codes_train_tmp = if s.code_bits != 0 { add(mul(n, 4)?, mul(dim, 8)?)? } else { 0 };
    let phase4 = add(add(add(resident_base, extra_resident)?, codes_bytes)?, renum_tmp.max(codes_train_tmp))?;

    // Phase 5: effort calibration (scaled qs copy + per-worker exact distances or L_GRID runs).
    let phase5 = if s.learned_effort && s.effort_questions > 0 && n_train > 0 {
        let eq = n_train.min(s.effort_questions);
        let qs_bytes = mul(mul(eq, dim)?, 4)?;
        let exact_tmp = add(mul(mul(workers, n)?, 4)?, mul(n, 4)?)?;
        let runs_tmp = add(mul(eq, 640)?, mul(eq.min(500), 3200)?)?;
        add(add(add(add(resident_base, extra_resident)?, codes_bytes)?, qs_bytes)?, exact_tmp.max(runs_tmp))?
    } else {
        add(add(resident_base, extra_resident)?, codes_bytes)?
    };

    Ok(phase1.max(phase2).max(phase3).max(phase4).max(phase5))
}

/// The space links are built in, from the fields that hold it (so the map can be changed at the same time).
pub(crate) fn space_of<'a>(flipped: &'a Option<Vec<f32>>, store: &'a Store, dim: usize, metric: Metric) -> BuildSpace<'a> {
    match flipped {
        Some(b) => BuildSpace { data: b, dim, metric: Metric::L2 },
        None => match store {
            Store::Ram { data, .. } => BuildSpace { data, dim, metric },
            Store::Mapped { .. } => panic!("linking needs the full numbers in memory"),
        },
    }
}

pub(crate) const NO_ID: u64 = u64::MAX;
const _: () = assert!(NO_ID as i64 == -1);
/// Question links find their answers re-checking this many with the full numbers, whatever count searches use, so
/// the map does not depend on the re-check count (part 3: the tuning picks that after the build).
const QLINK_RERANK: usize = 50;
/// Popular items (DESIGN.md section 22): those in some sample question's first `POPULAR_TOP` answers; each gets up
/// to `POPULAR_MAX` extra links, when the distinct items among the answers are at most `POPULAR_SHARE` of the most
/// there could be.
const POPULAR_TOP: usize = 10;
pub const POPULAR_MAX: usize = 64;
const POPULAR_SHARE: f64 = 0.25;

thread_local! {
    /// Each thread's working memory for searches (list, seen marks, the scaled question), kept between calls so a
    /// search allocates nothing.
    static WORK: std::cell::RefCell<(Scratch, Vec<f32>)> = std::cell::RefCell::new((Scratch::default(), Vec::new()));
}

/// How one search decides its list size.
enum Plan<'a> {
    Fixed(usize),
    Learned { cuts: &'a [f32], table: &'a [usize], lmax: usize },
}

/// Online usage counters and recall spot checks, guarded under one lock.
#[derive(Default)]
pub(crate) struct Monitor {
    pub usage: Usage,
    pub spot: SpotChecks,
    /// Scale-free quarter-octave query-gap histogram for `Metric::L2` (empty for `Cos`/`Ip`).
    pub l2_gap: BTreeMap<i16, u64>,
}

/// What the spot checks have found so far.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct SpotReport {
    /// One estimate per kind of search (a target or a list size).
    pub estimates: Vec<Estimate>,
    /// Questions kept and waiting for `audit`, and questions not kept because that list was full.
    pub pending: usize,
    pub dropped: u64,
    /// Checks spent on spot checks, and checks searches made (when usage is tracked).
    pub checks: u64,
    pub search_checks: u64,
    /// Whether this `audit` learned the effort table again.
    pub relearned: bool,
}

/// What one search found, before ids are mapped back.
struct One {
    n: usize,
    checks: u64,
    /// Of the checks, re-checks with the full numbers.
    rechecks: u64,
    z: f32,
}

impl Index {
    /// Validate `dim` and all settings (called by `Index::new` and `Index::load`).
    pub(crate) fn validate_settings(dim: usize, s: &Settings) -> Result<()> {
        if dim == 0 || dim > 65_536 {
            return err("dim must be in 1..=65536");
        }
        if s.r < 2 || s.r > 4096 || s.l_build < 1 || s.l_build > (1 << 20) || !s.alpha.is_finite() || s.alpha < 1.0 {
            return err("need r in 2..=4096, l_build in 1..=1048576 and finite alpha >= 1");
        }
        if !s.degree_slack.is_finite() || s.degree_slack < 1.0 || s.degree_slack > 8.0 {
            return err("degree_slack must be finite and in 1..=8");
        }
        if !s.spare.is_finite() || s.spare < 0.0 || s.spare > 10.0 {
            return err("spare must be finite and in 0..=10");
        }
        if s.rerank > (1 << 20) {
            return err("rerank must be <= 1048576");
        }
        if s.q_topk == 0 || s.q_topk > 4096 || s.q_links_max > 255 || s.q_rounds > 16 {
            return err("need q_topk in 1..=4096, q_links_max <= 255 and q_rounds <= 16");
        }
        if s.effort_questions > 1_000_000 || s.n_replace > 4096 || s.cleanup_batch > 10_000_000 {
            return err("need effort_questions <= 1000000, n_replace <= 4096 and cleanup_batch <= 10000000");
        }
        if !s.ood_ratio.is_finite() || s.ood_ratio <= 0.0 {
            return err("ood_ratio must be finite and > 0");
        }
        if !s.audit_budget.is_finite() || s.audit_budget < 0.0 {
            return err("audit_budget must be finite and >= 0");
        }
        if !s.max_batch_frac.is_finite() || s.max_batch_frac <= 0.0 || s.max_batch_frac > 1.0 {
            return err("max_batch_frac must be finite and in (0, 1]");
        }
        if !s.tune_target.is_finite() || !(0.0..=1.0).contains(&s.tune_target) {
            return err("tune_target must be finite and in 0..=1");
        }
        if ![0, 4, 8].contains(&s.code_bits) {
            return err("code_bits must be 0 (off), 4 or 8");
        }
        if s.code_bits == 4 && s.question_bits != 16 {
            return err("4-bit copies need question_bits=16");
        }
        if ![8, 16, 32].contains(&s.question_bits) {
            return err("question_bits must be 8, 16 or 32");
        }
        Ok(())
    }

    pub fn new(dim: usize, metric: Metric, s: Settings) -> Result<Self> {
        Self::validate_settings(dim, &s)?;
        Ok(Index {
            dim,
            metric,
            graph: Graph::new(0, s.slots()),
            s,
            store: Store::ram(dim, 0),
            flipped: None,
            ext: Vec::new(),
            slot_of: HashMap::new(),
            n_used: 0,
            start: 0,
            build_checks: 0,
            change_checks: 0,
            effort: RwLock::new(None),
            train_q: None,
            ood_ratio: None,
            question_link_items: 0,
            codes: None,
            free: Vec::new(),
            pending_free: Vec::new(),
            changes: 0,
            generation: 0,
            link_scratch: crate::build::LinkScratch::default(),
            monitor: Mutex::new(Monitor::default()),
            item_gap: Mutex::new(None),
            tuning: None,
            build_health: None,
            #[cfg(feature = "research")]
            buckets: None,
            progress: Arc::default(),
        })
    }

    /// Vector dimensionality.
    pub fn dim(&self) -> usize {
        self.dim
    }

    /// Distance metric.
    pub fn metric(&self) -> Metric {
        self.metric
    }

    /// Active settings (read-only; prevents mutating validated invariants after construction).
    pub fn settings(&self) -> &Settings {
        &self.s
    }

    /// Number of live items currently in the index.
    pub fn len(&self) -> usize {
        self.slot_of.len()
    }

    /// Whether the index has no live items.
    pub fn is_empty(&self) -> bool {
        self.slot_of.is_empty()
    }

    /// Total internal slots allocated so far (live + tombstoned/free).
    pub fn slots_used(&self) -> usize {
        self.n_used
    }

    /// Number of mutations (`add`, `delete`, `update`) applied since build.
    pub fn changes(&self) -> u64 {
        self.changes
    }

    /// Measured out-of-distribution ratio, if computed.
    pub fn ood_ratio(&self) -> Option<f32> {
        self.ood_ratio
    }

    /// Build progress handle, safe to poll concurrently while `build` runs.
    pub fn progress(&self) -> Arc<Progress> {
        self.progress.clone()
    }

    /// Request cooperative build cancellation on this index's [`Progress`] handle.
    /// In Rust, because `build(&mut self, ...)` holds `&mut self`, clone [`Index::progress`] beforehand
    /// and call `progress.cancel()` from another thread to abort an in-flight build.
    pub fn cancel_build(&self) {
        self.progress.cancel();
    }

    /// Build-time tuning report, if `tune == Tune::Auto` ran.
    pub fn tuning(&self) -> Option<&Tuning> {
        self.tuning.as_ref()
    }

    /// Whether a calibrated per-query effort table is available for `Effort::Target(...)`.
    pub fn has_learned_effort(&self) -> bool {
        self.calibrated().is_some()
    }

    /// Read-only list sizes and cut points for a target recall at `k = 10`, if a learned effort table exists.
    pub fn effort_table(&self, target: f64) -> Result<(Vec<usize>, Vec<f32>)> {
        self.effort_table_for_k(target, 10)
    }

    /// Read-only list sizes and cut points for a target recall at `k` (`1..=100`), if a learned effort table exists.
    pub fn effort_table_for_k(&self, target: f64, k: usize) -> Result<(Vec<usize>, Vec<f32>)> {
        if !target.is_finite() || !(0.0..=1.0).contains(&target) {
            return err("target must be a finite number between 0 and 1");
        }
        if k == 0 {
            return err("k must be at least 1");
        }
        if k > MAX_CALIBRATED_K {
            return err(format!(
                "learned effort targets are calibrated for k <= {MAX_CALIBRATED_K}; pass list_size / Effort::List for k={k}"
            ));
        }
        match self.calibrated() {
            Some(c) => Ok((c.table.table_for_k(target, k), c.table.cuts.clone())),
            None => err("this index has no calibrated effort table; call adapt_queries(queries) or pass train_queries at build"),
        }
    }

    fn uses_flipped(&self) -> bool {
        match self.s.build_space {
            BuildSpaceKind::Auto => self.metric == Metric::Ip,
            BuildSpaceKind::Same => false,
            BuildSpaceKind::Flipped => self.metric != Metric::Cos,
        }
    }

    /// The space links are built in.
    pub(crate) fn build_space(&self) -> BuildSpace<'_> {
        space_of(&self.flipped, &self.store, self.dim, self.metric)
    }

    /// Materialize flipped build copies lazily before mutations (search never reads them, so they are dropped
    /// after build and omitted on load to save ~dim * 4 bytes/item in steady-state RAM).
    pub(crate) fn ensure_flipped(&mut self) {
        if self.uses_flipped() && self.flipped.is_none() && !self.store.is_mapped() {
            self.recompute_flipped();
        }
    }

    /// Rebuild the flipped build copies from the full numbers (after loading). Only with the numbers in memory:
    /// an index loaded with its numbers on SSD only searches, and searching does not need them.
    pub(crate) fn recompute_flipped(&mut self) {
        if !self.uses_flipped() || self.store.is_mapped() {
            self.flipped = None;
            return;
        }
        let (d, cap) = (self.dim, self.graph.capacity());
        let mut b = vec![0f32; cap * d];
        for u in 0..self.n_used {
            Self::flip_into(self.store.row(u), &mut b[u * d..(u + 1) * d]);
        }
        self.flipped = Some(b);
    }

    /// The flipped copy x / |x|^2 of one item.
    pub(crate) fn flip_into(x: &[f32], out: &mut [f32]) {
        let n2: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        let inv = 1.0 / n2.max(1e-12);
        for (o, v) in out.iter_mut().zip(x) {
            *o = (*v as f64 * inv) as f32;
        }
    }

    /// Build from `x` (`n` rows of `dim`) with ids `ids`. `train_q` is optional: when omitted, builds a clean
    /// graph without a calibrated effort table (ready for fixed-`list_size` search or later [`Index::adapt_queries`]).
    pub fn build(&mut self, x: &[f32], ids: &[u64], train_q: Option<&[f32]>) -> Result<()> {
        self.build_inner(x, ids, train_q, None, BuildOptions::default(), true, false)
    }

    /// Lightweight `k = 10`-only build used inside `tune::search` trial indexes (skips `k = 100` calibration).
    pub(crate) fn build_trial(&mut self, x: &[f32], ids: &[u64], train_q: Option<&[f32]>) -> Result<()> {
        self.build_inner(x, ids, train_q, None, BuildOptions::default(), false, true)
    }

    /// Build from `x` (`n` rows of `dim`) using sequential ids `0..n`.
    pub fn build_auto_ids(&mut self, x: &[f32], train_q: Option<&[f32]>) -> Result<()> {
        if !x.len().is_multiple_of(self.dim) {
            return err(format!("x has {} numbers, which is not whole rows of {}", x.len(), self.dim));
        }
        let ids: Vec<u64> = (0..(x.len() / self.dim) as u64).collect();
        self.build(x, &ids, train_q)
    }

    /// `build`, with an explicit insertion order (row indices, start item first).
    pub fn build_in_order(&mut self, x: &[f32], ids: &[u64], train_q: Option<&[f32]>, order: Option<&[u32]>) -> Result<()> {
        self.build_inner(x, ids, train_q, order, BuildOptions::default(), true, false)
    }

    /// Build with explicit options (e.g. peak RAM guard [`BuildOptions::max_memory_bytes`]) and optional insertion order.
    /// On cooperative cancellation ([`Progress::cancel`]) or memory-budget failure, rolls the index back to a clean unbuilt state.
    pub fn build_with_options(
        &mut self,
        x: &[f32],
        ids: &[u64],
        train_q: Option<&[f32]>,
        order: Option<&[u32]>,
        opts: BuildOptions,
    ) -> Result<()> {
        self.build_inner(x, ids, train_q, order, opts, true, false)
    }

    /// Restore a partially built index back to a clean unbuilt state (zero live items, original settings restored,
    /// all large allocations released). When `reset_progress` is true (top-level build rollback), also clears
    /// stale `ProgressNow` and any pending cancel flag for this failed attempt so retries start clean.
    fn reset_unbuilt(&mut self, orig_settings: Settings, reset_progress: bool) {
        self.s = orig_settings;
        self.store = Store::ram(self.dim, 0);
        self.flipped = None;
        self.graph = Graph::new(0, self.s.slots());
        self.ext = Vec::new();
        self.slot_of = HashMap::new();
        self.n_used = 0;
        self.start = 0;
        self.build_checks = 0;
        self.change_checks = 0;
        self.put_calibrated(None);
        self.train_q = None;
        self.ood_ratio = None;
        self.question_link_items = 0;
        self.codes = None;
        self.free = Vec::new();
        self.pending_free = Vec::new();
        self.changes = 0;
        self.generation = 0;
        self.tuning = None;
        self.build_health = None;
        *self.item_gap.lock().unwrap_or_else(|e| e.into_inner()) = None;
        if reset_progress {
            self.progress.reset_now();
            self.progress.reset_cancel();
        }
    }

    fn build_inner(
        &mut self,
        x: &[f32],
        ids: &[u64],
        train_q: Option<&[f32]>,
        order: Option<&[u32]>,
        opts: BuildOptions,
        multi_k: bool,
        is_trial: bool,
    ) -> Result<()> {
        if self.n_used > 0 {
            return err("this index is already built; make a new one");
        }
        let orig_settings = self.s.clone();
        let res = self.build_inner_body(x, ids, train_q, order, opts, multi_k);
        if res.is_err() {
            // Centralized rollback: ANY failure (cancel, memory guard, bad input, OOM) restores pristine unbuilt state
            // and (for top-level builds) clears stale progress + cancel state so retries never inherit a prior attempt's flag.
            self.reset_unbuilt(orig_settings, !is_trial);
        }
        res
    }

    fn build_inner_body(
        &mut self,
        x: &[f32],
        ids: &[u64],
        train_q: Option<&[f32]>,
        order: Option<&[u32]>,
        opts: BuildOptions,
        multi_k: bool,
    ) -> Result<()> {
        let d = self.dim;
        if !x.len().is_multiple_of(d) || x.len() / d != ids.len() {
            return err(format!("x has {} numbers, which is not {} rows of {d}", x.len(), ids.len()));
        }
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        let n = ids.len();
        if n == 0 {
            return err("nothing to build");
        }
        if n >= (1usize << 31) {
            return err("index supports at most 2^31 - 1 items");
        }
        if let Some(tq) = train_q {
            if tq.len() % d != 0 {
                return err("training queries are not whole rows");
            }
        }
        if self.s.question_links == Switch::On && train_q.is_none_or(|t| t.is_empty()) {
            return err("question_links=\"on\" requires training queries");
        }
        let tq_floats = train_q.map_or(0, |t| t.len());
        let threads = rayon::current_num_threads().max(1);
        // Pre-flight peak RAM budget check BEFORE allocating order bitmaps, ID sets, tuning trials, or index buffers.
        if let Some(budget) = opts.max_memory_bytes {
            let est = estimate_build_bytes(n, d, self.metric, &self.s, tq_floats, threads)?;
            if est > budget {
                return err(format!("build requires ~{est} bytes, exceeding max_memory_bytes ({budget})"));
            }
        }
        check_finite(x, "the items")?;
        if let Some(tq) = train_q {
            check_finite(tq, "the training queries")?;
        }
        if let Some(o) = order {
            let mut seen = Vec::new();
            seen.try_reserve_exact(n).map_err(|_| Error("order validation allocation too large".into()))?;
            seen.resize(n, false);
            let once = o.len() == n && o.iter().all(|&i| (i as usize) < n && !std::mem::replace(&mut seen[i as usize], true));
            if !once {
                return err("order must list every row once");
            }
        }
        // Validate ids (in 0..=i64::MAX, no duplicates) BEFORE spending time on tuning trials.
        {
            let mut seen_ids = std::collections::HashSet::new();
            seen_ids.try_reserve(n).map_err(|_| Error("id validation allocation too large".into()))?;
            for &id in ids {
                if id == NO_ID || id > i64::MAX as u64 {
                    return err("ids must be in 0..=i64::MAX");
                }
                if !seen_ids.insert(id) {
                    return err(format!("id {id} appears twice"));
                }
            }
        }
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        // Auto-tune graph degree, slack, and code width on a sample when enabled and effort learning is on.
        if self.s.tune == Tune::Auto && self.s.learned_effort {
            self.progress.phase("trying settings on a sample".to_string());
            let progress = self.progress.clone();
            if let Some(t) = train_q.and_then(|tq| crate::tune::pick(&self.s, self.metric, d, x, tq, &progress, opts.max_memory_bytes)) {
                if self.progress.is_cancelled() {
                    return err("build cancelled");
                }
                self.s.r = t.chosen_r;
                self.s.alpha = t.chosen_alpha;
                self.s.code_bits = t.chosen_code_bits;
                self.tuning = Some(t);
            }
            if self.progress.is_cancelled() {
                return err("build cancelled");
            }
            self.progress.phase("building".to_string());
        }
        if let Some(budget) = opts.max_memory_bytes {
            let est = estimate_build_bytes(n, d, self.metric, &self.s, tq_floats, threads)?;
            if est > budget {
                return err(format!(
                    "build with active settings (r={}, code_bits={}) requires ~{est} bytes, exceeding max_memory_bytes ({budget})",
                    self.s.r, self.s.code_bits
                ));
            }
        }
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        self.progress.step("storing the items", 0);
        // full numbers (cosine data scaled to length 1), ids; spare slots for adds
        let cap = build_capacity(n, self.s.spare)?;
        self.store = Store::try_ram(d, cap).ok_or_else(|| Error("build store allocation too large".into()))?;
        let mut ext = Vec::new();
        ext.try_reserve_exact(cap).map_err(|_| Error("build ids allocation too large".into()))?;
        ext.resize(cap, NO_ID);
        self.ext = ext;
        let mut slot_of = HashMap::new();
        slot_of.try_reserve(n).map_err(|_| Error("build id map allocation too large".into()))?;
        self.slot_of = slot_of;
        let mut row = vec![0f32; d];
        for i in 0..n {
            if (i & 0x3FFF) == 0 && self.progress.is_cancelled() {
                return err("build cancelled");
            }
            row.copy_from_slice(&x[i * d..(i + 1) * d]);
            if self.metric == Metric::Cos {
                normalize(&mut row);
            }
            self.store.set(i, &row);
            self.slot_of.insert(ids[i], i as u32);
            self.ext[i] = ids[i];
        }
        self.n_used = n;
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        // build copies (dropped once build-time linking finishes so steady-state search uses no extra RAM)
        self.flipped = if self.uses_flipped() {
            let flen = cap.checked_mul(d).ok_or_else(|| Error("build flipped size overflows".into()))?;
            let mut b = Vec::new();
            b.try_reserve_exact(flen).map_err(|_| Error("build flipped allocation too large".into()))?;
            b.resize(flen, 0f32);
            for i in 0..n {
                if (i & 0x3FFF) == 0 && self.progress.is_cancelled() {
                    return err("build cancelled");
                }
                Self::flip_into(self.store.row(i), &mut b[i * d..(i + 1) * d]);
            }
            Some(b)
        } else {
            None
        };
        self.graph = Graph::try_new(cap, self.s.slots()).ok_or_else(|| Error("build graph allocation too large".into()))?;
        self.progress.step("linking the items", n.saturating_sub(1) as u64);
        if !self.link_all(order) {
            return err("build cancelled");
        }
        // Keep post-build tuning's timing tail strictly disjoint from both question_links and effort_q.
        let timing_n = self.tuning.as_ref().map_or(0, |t| t.timing_questions);
        let (build_tq, timing_q): (Option<&[f32]>, Option<&[f32]>) = match train_q {
            Some(tq) if timing_n > 0 && tq.len() > timing_n * d => {
                let (b, t) = tq.split_at(tq.len() - timing_n * d);
                (Some(b), Some(t))
            }
            other => (other, None),
        };
        let mut effort_q = build_tq;
        if let Some(tq) = build_tq.filter(|t| !t.is_empty()) {
            if self.progress.is_cancelled() {
                return err("build cancelled");
            }
            if self.question_links_wanted(tq) {
                let n_train = tq.len() / d;
                let links_q = if self.s.effort_apart && n_train >= 2 {
                    let ne = self.s.effort_questions.min(n_train / 2);
                    effort_q = Some(&tq[..ne * d]);
                    &tq[ne * d..]
                } else {
                    tq
                };
                self.progress.step("linking the sample questions' answers", 0);
                self.question_links_inner(links_q, true, opts.max_memory_bytes)?;
            }
        }
        // Release flipped build copies now that linking is complete; mutations reconstruct lazily if needed.
        self.flipped = None;
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        // Wire exact-duplicate rings, anchor exact-zero Ip rows, and repair any disconnected components
        // before renumbering so every live item is reachable from `start` with zero format change.
        let (class_of, class_reps, unreachable) = self.repair_duplicates_and_reachability();
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        if self.s.code_bits != 0 {
            self.progress.step("making the small copies", 0);
            self.make_codes();
        }
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        let (codec_probes, initial_codec_recall, initial_codec_zero_hits, codec_fallback, codec_repaired) =
            if self.s.tune == Tune::Auto && self.codes.is_some() {
                self.check_codec_fidelity(&class_of, class_reps)
            } else {
                (0, 1.0, 0.0, None, true)
            };
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        if codec_fallback.is_some() {
            if let Some(t) = &mut self.tuning {
                t.chosen_code_bits = self.s.code_bits;
                t.chosen_rerank = self.s.rerank;
            }
        }
        self.build_health = Some(BuildHealth {
            generation: self.generation,
            live_items: n,
            unreachable,
            codec_probes,
            initial_codec_recall,
            initial_codec_zero_hits,
            codec_fallback,
            codec_repaired,
        });
        let mut effort_truth = None;
        if self.s.learned_effort && self.s.effort_questions > 0 {
            if let Some(eq) = effort_q.filter(|q| !q.is_empty()) {
                self.progress.step("learning the effort table", 0);
                let cancel = Some(self.progress.as_ref());
                if multi_k {
                    let Some((qs, d1, d10, d100)) = self.scaled_with_thresholds_cancellable(eq, cancel) else {
                        return err("build cancelled");
                    };
                    let learned = if timing_q.is_some() {
                        // Fast k=10 table during post-build tuning; extra k∈{1,100} tables attached once tuning picks winners.
                        self.learn_from(&qs, &d10, cancel)
                    } else {
                        self.learn_from_multi(&qs, &d1, &d10, &d100, cancel)
                    };
                    let Some(learned) = learned else {
                        return err("build cancelled");
                    };
                    self.set_learned(Some(learned));
                    effort_truth = Some((qs, d1, d10, d100));
                } else {
                    let Some((qs, d10)) = self.scaled_with_tenth_cancellable(eq, cancel) else {
                        return err("build cancelled");
                    };
                    let Some(learned) = self.learn_from(&qs, &d10, cancel) else {
                        return err("build cancelled");
                    };
                    self.set_learned(Some(learned));
                }
            }
        }
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        if self.s.renumber {
            self.progress.step("renumbering", 0);
            self.renumber();
        }
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        // Post-build full-size tuning (popular links, copy size, rerank) using a single shared ground-truth scan.
        if let (Some((qs, d1, d10, d100)), Some(timing)) = (effort_truth, timing_q) {
            let mut scaled = timing.to_vec();
            if self.metric == Metric::Cos {
                scaled.chunks_mut(d).for_each(normalize);
            }
            let Some(timing_tenth) = self.tenth_distances_cancellable(&scaled, Some(self.progress.as_ref())) else {
                return err("build cancelled");
            };
            if self.graph.has_extra() && self.s.popular_links == Switch::Auto {
                self.progress.step("timing extra links for popular items", 0);
                self.choose_popular_links(&qs, &d10, timing, &timing_tenth);
                if self.progress.is_cancelled() {
                    return err("build cancelled");
                }
            }
            if codec_fallback.is_none() && self.s.code_bits == 8 && self.s.question_bits == 16 {
                self.progress.step("timing 8-bit against 4-bit copies", 0);
                self.choose_copy_size(&qs, &d10, timing, &timing_tenth, opts.max_memory_bytes);
                if self.progress.is_cancelled() {
                    return err("build cancelled");
                }
            }
            if codec_fallback.is_none() && self.codes.is_some() {
                self.progress.step("timing the re-check count", 0);
                self.choose_rerank(&qs, &d10, timing, &timing_tenth);
                if self.progress.is_cancelled() {
                    return err("build cancelled");
                }
            }
            // Attach k∈{1,100} tables onto the winning k=10 table (avoids re-running k=10 calibration).
            if let Some(c) = self.calibrated() {
                self.progress.step("calibrating k-aware effort tables", 0);
                let Some(upgraded) = self.attach_extra_k_tables(c.table.clone(), &qs, &d1, &d100, Some(self.progress.as_ref())) else {
                    return err("build cancelled");
                };
                self.set_learned(Some(upgraded));
            }
        }
        // Final cancellation and resident-memory budget guard before publishing a completed build.
        if self.progress.is_cancelled() {
            return err("build cancelled");
        }
        if let Some(budget) = opts.max_memory_bytes {
            let total = self.memory().total;
            if total > budget {
                return err(format!("built index uses {total} bytes, exceeding max_memory_bytes ({budget})"));
            }
        }
        Ok(())
    }

    /// The first `effort_questions` rows, scaled as searches scale them, with their true 10th distances (cancellable).
    fn scaled_with_tenth_cancellable(&self, train_q: &[f32], cancel: Option<&Progress>) -> Option<(Vec<f32>, Vec<f32>)> {
        let d = self.dim;
        let nq = (train_q.len() / d).min(self.s.effort_questions);
        let mut qs = train_q[..nq * d].to_vec();
        if self.metric == Metric::Cos {
            qs.chunks_mut(d).for_each(normalize);
        }
        let tenth = self.tenth_distances_cancellable(&qs, cancel)?;
        Some((qs, tenth))
    }

    /// The first `effort_questions` rows, scaled as searches scale them, with their true 1st, 10th, and 100th distances (cancellable).
    #[allow(clippy::type_complexity)]
    fn scaled_with_thresholds_cancellable(
        &self,
        train_q: &[f32],
        cancel: Option<&Progress>,
    ) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>)> {
        let d = self.dim;
        let nq = (train_q.len() / d).min(self.s.effort_questions);
        let mut qs = train_q[..nq * d].to_vec();
        if self.metric == Metric::Cos {
            qs.chunks_mut(d).for_each(normalize);
        }
        let (d1, d10, d100) = self.topk_thresholds_cancellable(&qs, cancel)?;
        Some((qs, d1, d10, d100))
    }

    /// The first `effort_questions` rows, scaled as searches scale them, with their true 1st, 10th, and 100th distances.
    fn scaled_with_thresholds(&self, train_q: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
        self.scaled_with_thresholds_cancellable(train_q, None).expect("uncancellable scan")
    }

    /// Popular items' extra links, kept or dropped on the real index (DESIGN.md section 22): timed at the tuning
    /// target with them, then without (the effort table learned again for that, from the same questions), taking
    /// turns (longer when close, part 5); kept only when more than 5% faster. Either way the setting becomes `On` or `Off`, so later rounds of
    /// question links (after changes) make them again only if they were kept.
    fn choose_popular_links(&mut self, qs: &[f32], tenth: &[f32], timing_q: &[f32], timing_tenth: &[f32]) {
        let target = self.s.tune_target;
        let cancel = Some(self.progress.clone());
        let p_on = crate::tune::plan(self, timing_q, timing_tenth, target, cancel.as_deref());
        let on_table = self.calibrated();
        let mut ex = self.graph.extra.take();
        let Some(off_learned) = self.learn_from(qs, tenth, cancel.as_deref()) else {
            self.graph.extra = ex;
            self.put_calibrated(on_table);
            return;
        };
        self.set_learned(Some(off_learned));
        let off_table = self.calibrated();
        let p_off = crate::tune::plan(self, timing_q, timing_tenth, target, cancel.as_deref());
        let (mut t_on, mut t_off) = (f64::INFINITY, f64::INFINITY);
        for rounds in [crate::tune::ROUNDS, crate::tune::MORE_ROUNDS] {
            for _ in 0..rounds {
                if self.progress.is_cancelled() {
                    std::mem::swap(&mut self.graph.extra, &mut ex);
                    self.put_calibrated(on_table);
                    return;
                }
                if let Some(p) = p_off {
                    t_off = t_off.min(crate::tune::time_plan(self, timing_q, &p, cancel.as_deref()));
                }
                if let Some(p) = p_on {
                    std::mem::swap(&mut self.graph.extra, &mut ex);
                    self.put_calibrated(on_table.clone());
                    t_on = t_on.min(crate::tune::time_plan(self, timing_q, &p, cancel.as_deref()));
                    std::mem::swap(&mut self.graph.extra, &mut ex);
                    self.put_calibrated(off_table.clone());
                }
            }
            if !crate::tune::close(t_off / (crate::tune::CLEAR_WIN * t_on)) {
                break; // not a close call (those are timed longer, part 5)
            }
        }
        let keep = t_on.is_finite() && (!t_off.is_finite() || t_off > crate::tune::CLEAR_WIN * t_on);
        if keep {
            std::mem::swap(&mut self.graph.extra, &mut ex);
            self.put_calibrated(on_table);
        }
        self.s.popular_links = if keep { Switch::On } else { Switch::Off };
        if let Some(t) = self.tuning.as_mut() {
            for (label, sec, p) in [("full size, popular links on", t_on, p_on), ("full size, popular links off", t_off, p_off)] {
                t.trials.push(crate::tune::Trial {
                    r: self.s.r,
                    alpha: self.s.alpha,
                    code_bits: self.s.code_bits,
                    rerank: self.s.rerank,
                    links: label.to_string(),
                    question_links: self.train_q.is_some(),
                    searches_per_s: sec.is_finite().then_some(1.0 / sec),
                    checks: p.map(|p| p.checks),
                    bytes_per_item: 0.0,
                    seconds: 0.0,
                });
            }
        }
    }

    /// Copy size, chosen on the real index (DESIGN.md section 19): time it at the tuning target with its 1-byte
    /// copies, then with 4-bit copies (the effort table learned again for them, from the same questions), taking
    /// turns (longer when close, part 5); keep the 4-bit copies only when more than 5% faster. A trial small enough to sit in the chip's caches
    /// cannot see what smaller copies save in memory reads.
    fn choose_copy_size(
        &mut self,
        qs: &[f32],
        tenth: &[f32],
        timing_q: &[f32],
        timing_tenth: &[f32],
        max_memory_bytes: Option<usize>,
    ) {
        let d = self.dim;
        let target = self.s.tune_target;
        if let Some(budget) = max_memory_bytes {
            // Holding both 8-bit and temporary 4-bit codes simultaneously requires extra `cap * rb4` (+ norm2 on L2).
            let cap = self.graph.capacity();
            let extra4 = cap
                .saturating_mul(Codes::row_bytes_for(d, 4))
                .saturating_add(if self.metric == Metric::L2 { cap.saturating_mul(8) } else { 0 });
            if self.memory().total.saturating_add(extra4) > budget {
                return;
            }
        }
        let cancel = Some(self.progress.clone());
        let Some(p8) = crate::tune::plan(self, timing_q, timing_tenth, target, cancel.as_deref()) else { return };
        let mut other = (self.codes.take(), self.calibrated());
        self.s.code_bits = 4;
        self.make_codes();
        let Some(l4) = self.learn_from(qs, tenth, cancel.as_deref()) else {
            self.codes = other.0;
            self.put_calibrated(other.1);
            self.s.code_bits = 8;
            return;
        };
        self.set_learned(Some(l4));
        let p4 = crate::tune::plan(self, timing_q, timing_tenth, target, cancel.as_deref());
        let swap = |idx: &mut Index, other: &mut (Option<Codes>, Option<Arc<Calibrated>>)| {
            std::mem::swap(&mut idx.codes, &mut other.0);
            let e = idx.calibrated();
            idx.put_calibrated(other.1.take());
            other.1 = e;
        };
        let (mut t4, mut t8) = (f64::INFINITY, f64::INFINITY);
        if let Some(p4) = p4 {
            for rounds in [crate::tune::ROUNDS, crate::tune::MORE_ROUNDS] {
                for _ in 0..rounds {
                    if self.progress.is_cancelled() {
                        swap(self, &mut other);
                        self.s.code_bits = 8;
                        return;
                    }
                    t4 = t4.min(crate::tune::time_plan(self, timing_q, &p4, cancel.as_deref()));
                    swap(self, &mut other);
                    t8 = t8.min(crate::tune::time_plan(self, timing_q, &p8, cancel.as_deref()));
                    swap(self, &mut other);
                }
                if !crate::tune::close(t8 / (crate::tune::CLEAR_WIN * t4)) {
                    break; // not a close call (those are timed longer, part 5)
                }
            }
        }
        let keep4 = t4.is_finite() && t8 > crate::tune::CLEAR_WIN * t4;
        if !keep4 {
            swap(self, &mut other); // back to the 1-byte copies and their table
            self.s.code_bits = 8;
        }
        if let Some(t) = self.tuning.as_mut() {
            for (bits, sec, p) in [(8u8, t8, Some(p8)), (4, t4, p4)] {
                t.trials.push(crate::tune::Trial {
                    r: self.s.r,
                    alpha: self.s.alpha,
                    code_bits: bits,
                    rerank: self.s.rerank,
                    links: "full size".to_string(),
                    question_links: self.train_q.is_some(),
                    searches_per_s: sec.is_finite().then_some(1.0 / sec),
                    checks: p.map(|p| p.checks),
                    bytes_per_item: crate::tune::bytes_per_item(&Settings { code_bits: bits, ..self.s.clone() }, d),
                    seconds: 0.0,
                });
            }
            t.chosen_code_bits = self.s.code_bits;
        }
    }

    /// Re-check count, chosen on the real index after the copy size (DESIGN.md section 20): each count in
    /// `RERANK_CHOICES` gets its own effort table, learned from the same questions (the map does not depend on the
    /// count), and all are timed at the tuning target, taking turns. The plainest count within 2% of the fastest is
    /// kept: the count in use first, then the nearest to it (part 5: a 2% bar alone let timing noise decide). Counts
    /// close to that bar are timed longer, with the fastest.
    fn choose_rerank(&mut self, qs: &[f32], tenth: &[f32], timing_q: &[f32], timing_tenth: &[f32]) {
        let d = self.dim;
        let target = self.s.tune_target;
        let start = self.s.rerank;
        let mut counts: Vec<usize> = crate::tune::RERANK_CHOICES.to_vec();
        if !counts.contains(&start) {
            counts.push(start);
        }
        counts.sort_by_key(|&c| (c.abs_diff(start), std::cmp::Reverse(c))); // plainest first: the count in use
        // each count with its table and where it reaches the target; the count in use keeps its own table
        let cancel = Some(self.progress.clone());
        let start_table = self.calibrated();
        let mut cands: Vec<(usize, Option<Arc<Calibrated>>, Option<crate::tune::Plan>)> = Vec::new();
        for &c in &counts {
            if self.progress.is_cancelled() {
                self.s.rerank = start;
                self.put_calibrated(start_table);
                return;
            }
            self.s.rerank = c;
            let table = if c == start {
                start_table.clone()
            } else {
                let Some(learned) = self.learn_from(qs, tenth, cancel.as_deref()) else {
                    self.s.rerank = start;
                    self.put_calibrated(start_table);
                    return;
                };
                Some(Arc::new(Calibrated { table: learned, epoch: 0, generation: self.generation }))
            };
            self.put_calibrated(table.clone());
            let p = crate::tune::plan(self, timing_q, timing_tenth, target, cancel.as_deref());
            cands.push((c, table, p));
        }
        let mut best = vec![f64::INFINITY; cands.len()];
        let mut who: Vec<usize> = (0..cands.len()).collect();
        for rounds in [crate::tune::ROUNDS, crate::tune::MORE_ROUNDS] {
            for _ in 0..rounds {
                for &i in &who {
                    if self.progress.is_cancelled() {
                        self.s.rerank = start;
                        self.put_calibrated(start_table);
                        return;
                    }
                    let (c, table, p) = &cands[i];
                    if let Some(p) = p {
                        self.s.rerank = *c;
                        self.put_calibrated(table.clone());
                        best[i] = best[i].min(crate::tune::time_plan(self, timing_q, p, cancel.as_deref()));
                    }
                }
            }
            // the counts close to the tie bar are timed longer, with the fastest (part 5)
            let fastest = best.iter().copied().fold(f64::INFINITY, f64::min);
            who = (0..cands.len()).filter(|&i| crate::tune::close(crate::tune::TIE * fastest / best[i])).collect();
            if who.is_empty() {
                break;
            }
            who.extend(best.iter().position(|&b| b == fastest));
        }
        let fastest = best.iter().copied().fold(f64::INFINITY, f64::min);
        let pick = (0..cands.len()).find(|&i| best[i] <= crate::tune::TIE * fastest).unwrap_or(0);
        self.s.rerank = cands[pick].0;
        self.put_calibrated(cands[pick].1.clone());
        if let Some(t) = self.tuning.as_mut() {
            for ((c, _, p), sec) in cands.iter().zip(&best) {
                t.trials.push(crate::tune::Trial {
                    r: self.s.r,
                    alpha: self.s.alpha,
                    code_bits: self.s.code_bits,
                    rerank: *c,
                    links: "full size, re-check".to_string(),
                    question_links: self.train_q.is_some(),
                    searches_per_s: sec.is_finite().then_some(1.0 / sec),
                    checks: p.map(|p| p.checks),
                    bytes_per_item: crate::tune::bytes_per_item(&self.s, d),
                    seconds: 0.0,
                });
            }
            t.chosen_rerank = self.s.rerank;
        }
    }

    /// Swap in a pre-built calibration snapshot during build-time tuning (no monitor epoch bump).
    fn put_calibrated(&self, l: Option<Arc<Calibrated>>) {
        *self.effort.write().unwrap_or_else(|e| e.into_inner()) = l;
    }

    /// The "questions unlike items?" test (or the switch): are question links on? (DESIGN.md section 8)
    fn question_links_wanted(&mut self, train_q: &[f32]) -> bool {
        match self.s.question_links {
            Switch::Off => false,
            Switch::On => true,
            Switch::Auto => {
                let alive: Vec<u32> = (0..self.n_used as u32).filter(|&u| self.graph.is_alive(u as usize)).collect();
                let (ratio, gap, checks) = qlinks::questions_unlike_items(&self.store, &alive, train_q, self.dim, self.metric, 5);
                self.build_checks += checks;
                self.ood_ratio = Some(ratio);
                if alive.len() >= 2 && gap >= 0.0 && gap.is_finite() {
                    *self.item_gap.lock().unwrap_or_else(|e| e.into_inner()) = Some((gap, self.generation));
                }
                ratio > self.s.ood_ratio
            }
        }
    }

    /// Question links from these training questions, made `q_rounds` times; the questions are kept for the
    /// refresh after changes.
    fn question_links(&mut self, train_q: &[f32]) {
        let _ = self.question_links_inner(train_q, false, None);
    }

    fn question_links_inner(&mut self, train_q: &[f32], cancellable: bool, max_memory_bytes: Option<usize>) -> Result<()> {
        let mut tq = train_q.to_vec();
        if self.metric == Metric::Cos {
            tq.chunks_mut(self.dim).for_each(normalize);
        }
        self.train_q = Some(tq);
        for _ in 0..self.s.q_rounds {
            let checks = self.question_links_round_inner(cancellable, max_memory_bytes)?;
            self.build_checks += checks;
        }
        Ok(())
    }

    /// Adapt an already-built index to real query traffic without rebuilding the base graph:
    /// detects out-of-distribution shift, wires query-guided and popular-node hub links when warranted,
    /// and calibrates the per-query learned effort table on a disjoint slice of `queries`.
    pub fn adapt_queries(&mut self, queries: &[f32]) -> Result<AdaptReport> {
        let d = self.dim;
        if self.n_used == 0 || self.slot_of.is_empty() {
            return err("build the index with live items before adapting to queries");
        }
        if self.store.is_mapped() {
            return err("the full vectors are on SSD (read-only); load with vectors=\"ram\" to adapt the graph");
        }
        if queries.is_empty() || !queries.len().is_multiple_of(d) {
            return err("queries must be a non-empty array of whole rows");
        }
        check_finite(queries, "the queries")?;

        let n_q = queries.len() / d;
        let mut effort_q = queries;
        if self.s.question_links != Switch::Auto {
            self.ood_ratio = None;
        }
        if self.question_links_wanted(queries) {
            let links_q = if self.s.effort_apart && n_q >= 2 {
                let ne = self.s.effort_questions.min(n_q / 2);
                effort_q = &queries[..ne * d];
                &queries[ne * d..]
            } else {
                queries
            };
            self.question_links(links_q);
            // Release lazily materialized flipped copies once linking finishes.
            self.flipped = None;
        } else {
            // Clear stale query-guided state (including any extra links derived from old training queries).
            self.train_q = None;
            self.question_link_items = 0;
            self.graph.clear_extra();
        }
        let mut effort_used = 0usize;
        if self.s.learned_effort && !effort_q.is_empty() && self.s.effort_questions > 0 {
            let (qs, d1, d10, d100) = self.scaled_with_thresholds(effort_q);
            effort_used = d10.len();
            if effort_used > 0 {
                self.publish_learned(self.learn_from_multi(&qs, &d1, &d10, &d100, None));
            }
        }
        Ok(AdaptReport {
            ood_ratio: self.ood_ratio,
            question_links: self.train_q.is_some(),
            question_link_items: self.question_link_items,
            popular_items: self.graph.popular_item_count(),
            effort_questions: effort_used,
        })
    }

    /// Explicitly refresh query-guided links (and popular-node extra links) from the stored training queries.
    pub fn refresh_query_links(&mut self) -> Result<u64> {
        if self.store.is_mapped() {
            return err("the full vectors are on SSD (read-only); load with vectors=\"ram\" to refresh links");
        }
        if self.train_q.is_none() {
            return Ok(0);
        }
        let checks = self.question_links_round();
        self.flipped = None;
        self.change_checks += checks;
        Ok(checks)
    }

    /// One round of question links with the remembered training questions: find each one's top answers with
    /// the current search, then link them. Returns the checks made.
    pub(crate) fn question_links_round(&mut self) -> u64 {
        self.question_links_round_inner(false, None).unwrap_or(0)
    }

    fn question_links_round_inner(&mut self, cancellable: bool, max_memory_bytes: Option<usize>) -> Result<u64> {
        let Some(tq) = self.train_q.as_ref() else { return Ok(0) };
        if cancellable && self.progress.is_cancelled() {
            return err("build cancelled");
        }
        let d = self.dim;
        let k = self.s.q_topk.min(self.slot_of.len());
        // Query links pair distinct top answers (`row.len() >= 2`) and popular links pair distinct co-hits (`b != a`);
        // with fewer than 2 live items neither can create any link.
        if k < 2 {
            return Ok(0);
        }
        let plan_l = self.s.l_build.max(k);
        let checks_sum = std::sync::atomic::AtomicU64::new(0);
        let answers: Option<Vec<Vec<i64>>> = tq
            .par_chunks(d)
            .map_init(Scratch::default, |s, q| {
                if cancellable && self.progress.is_cancelled() {
                    return None;
                }
                let (mut ids, mut ds) = (vec![-1i64; k], vec![f32::INFINITY; k]);
                let one = self.search_one_rr(q, k, QLINK_RERANK, &Plan::Fixed(plan_l), s, &mut ids, &mut ds);
                checks_sum.fetch_add(one.checks, Ordering::Relaxed);
                Some(ids)
            })
            .collect();
        let Some(answers) = answers else {
            return err("build cancelled");
        };
        if cancellable && self.progress.is_cancelled() {
            return err("build cancelled");
        }
        let checks = checks_sum.load(Ordering::Relaxed);
        self.ensure_flipped();
        let sp = space_of(&self.flipped, &self.store, self.dim, self.metric);
        self.question_link_items = qlinks::link_answers(&mut self.graph, &sp, &answers, self.s.r, self.s.alpha, self.s.q_links_max);
        // part 3: popular items' extra links, from the same answers
        if self.s.popular_links != Switch::Off {
            let share = if self.s.popular_links == Switch::On { f64::INFINITY } else { POPULAR_SHARE };
            match qlinks::popular_links(&self.graph, &answers, self.slot_of.len(), POPULAR_TOP, POPULAR_MAX, share) {
                Some(lists) => {
                    if let Some(budget) = max_memory_bytes {
                        let new_flat: usize = lists.iter().map(|(_, l)| l.len()).sum();
                        let new_extra = self.graph.capacity().saturating_mul(5).saturating_add(new_flat.saturating_mul(4));
                        let base_without_extra = self.memory().total.saturating_sub(self.graph.extra_bytes());
                        let next_total = base_without_extra.saturating_add(new_extra);
                        if next_total > budget {
                            return err(format!(
                                "popular links require {next_total} bytes, exceeding max_memory_bytes ({budget})"
                            ));
                        }
                    }
                    self.graph.set_extra(&lists);
                }
                None => self.graph.clear_extra(),
            }
        }
        // Preserve directed reachability after query-link pruning (e.g. duplicate-heavy graphs).
        let remaining = self.repair_reachability_only();
        self.record_reachability_health(remaining);
        Ok(checks)
    }

    /// The 1-byte copies of every item (DESIGN.md section 3); their scale comes from the items in the index now.
    pub(crate) fn make_codes(&mut self) {
        let alive: Vec<usize> = (0..self.n_used).filter(|&u| self.graph.is_alive(u)).collect();
        let mut c = Codes::train_bits(alive.iter().map(|&u| self.store.row(u)), self.dim, self.metric, self.graph.capacity(),
                                      self.s.code_bits);
        c.qbits = self.s.question_bits;
        for &u in &alive {
            c.set(u, self.store.row(u));
        }
        self.codes = Some(c);
    }

    /// Resident bytes kept in memory, by part, plus the full-vector file bytes mapped from SSD when in SSD mode.
    pub fn memory(&self) -> Memory {
        let n = self.n_used;
        let links = self.graph.nbrs.len() * 4 + self.graph.deg.len() * 4 + self.graph.extra_bytes();
        let (store_ram, ssd) = match &self.store {
            Store::Ram { data, .. } => (data.len() * 4, 0),
            Store::Mapped { dim, rows, .. } => (0, dim * rows * 4),
        };
        let code_ram = self.codes.as_ref().map_or(0, |c| c.data.len() + c.norm2.len() * std::mem::size_of::<f64>());
        let numbers = store_ram + code_ram;
        let other = self.ext.len() * 8
            + self.graph.alive.len()
            + self.slot_of.len() * 24
            + self.flipped.as_ref().map_or(0, |f| f.len() * 4)
            + self.train_q.as_ref().map_or(0, |t| t.len() * 4);
        Memory { items: n, links, numbers, other, total: links + numbers + other, full_numbers_on_ssd: ssd }
    }

    /// True 1st, 10th, and 100th distances among the alive items for each already-scaled question,
    /// computed in one shared pass over the items.
    pub(crate) fn topk_thresholds(&self, qs: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        self.topk_thresholds_cancellable(qs, None).expect("uncancellable scan")
    }

    fn topk_thresholds_cancellable(&self, qs: &[f32], cancel: Option<&Progress>) -> Option<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        if cancel.is_some_and(Progress::is_cancelled) {
            return None;
        }
        let d = self.dim;
        let nq = qs.len() / d;
        let alive: Vec<u32> = (0..self.n_used as u32).filter(|&u| self.graph.is_alive(u as usize)).collect();
        if alive.is_empty() {
            return Some((vec![f32::INFINITY; nq], vec![f32::INFINITY; nq], vec![f32::INFINITY; nq]));
        }
        let rows: Option<Vec<(f32, f32, f32)>> = qs
            .par_chunks(d)
            .map_init(Vec::<f32>::new, |all, q| {
                if cancel.is_some_and(Progress::is_cancelled) {
                    return None;
                }
                all.clear();
                all.extend(alive.iter().map(|&u| self.metric.distance(q, self.store.row(u as usize))));
                let len = all.len();
                let k100 = 99.min(len - 1);
                let d100 = *all.select_nth_unstable_by(k100, |a, b| a.total_cmp(b)).1;
                let k10 = 9.min(len - 1);
                let d10 = *all[..=k100].select_nth_unstable_by(k10, |a, b| a.total_cmp(b)).1;
                let d1 = all[..=k10].iter().copied().min_by(|a, b| a.total_cmp(b)).unwrap_or(d10);
                Some((d1, d10, d100))
            })
            .collect();
        let rows = rows?;
        let (mut d1, mut d10, mut d100) = (Vec::with_capacity(nq), Vec::with_capacity(nq), Vec::with_capacity(nq));
        for (a, b, c) in rows {
            d1.push(a);
            d10.push(b);
            d100.push(c);
        }
        Some((d1, d10, d100))
    }

    /// The training questions' true 10th distance among the alive items, found by checking every item.
    pub(crate) fn tenth_distances(&self, qs: &[f32]) -> Vec<f32> {
        self.tenth_distances_cancellable(qs, None).expect("uncancellable scan")
    }

    fn tenth_distances_cancellable(&self, qs: &[f32], cancel: Option<&Progress>) -> Option<Vec<f32>> {
        if cancel.is_some_and(Progress::is_cancelled) {
            return None;
        }
        let d = self.dim;
        let alive: Vec<u32> = (0..self.n_used as u32).filter(|&u| self.graph.is_alive(u as usize)).collect();
        if alive.is_empty() {
            return Some(vec![f32::INFINITY; qs.len() / d]);
        }
        qs.par_chunks(d)
            .map_init(Vec::<f32>::new, |all, q| {
                if cancel.is_some_and(Progress::is_cancelled) {
                    return None;
                }
                all.clear();
                all.extend(alive.iter().map(|&u| self.metric.distance(q, self.store.row(u as usize))));
                let k = 9.min(all.len().saturating_sub(1));
                Some(*all.select_nth_unstable_by(k, |a, b| a.total_cmp(b)).1)
            })
            .collect()
    }

    /// The calibrated effort snapshot in use, if any.
    pub(crate) fn calibrated(&self) -> Option<Arc<Calibrated>> {
        self.effort.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    /// Set the effort table during build or load (without touching monitor epoch).
    pub(crate) fn set_learned(&self, l: Option<Learned>) {
        self.set_learned_at(l, 0, self.generation);
    }

    pub(crate) fn set_learned_at(&self, l: Option<Learned>, epoch: u64, generation: u64) {
        *self.effort.write().unwrap_or_else(|e| e.into_inner()) =
            l.map(|table| Arc::new(Calibrated { table, epoch, generation }));
    }

    /// Learn the effort table from the first `effort_questions` training questions (DESIGN.md section 5).
    pub fn learn_effort(&self, train_q: &[f32]) -> Result<()> {
        let d = self.dim;
        if train_q.is_empty() || !train_q.len().is_multiple_of(d) {
            return err("training questions must be a non-empty array of whole rows");
        }
        check_finite(train_q, "the training questions")?;
        if self.slot_of.is_empty() {
            return err("the index has no live items; build it before learning effort");
        }
        let nq = (train_q.len() / d).min(self.s.effort_questions);
        if nq == 0 {
            return err("effort_questions must be at least 1 to learn effort");
        }
        let mut qs = train_q[..nq * d].to_vec();
        if self.metric == Metric::Cos {
            qs.chunks_mut(d).for_each(normalize);
        }
        let (d1, d10, d100) = self.topk_thresholds(&qs);
        self.publish_learned(self.learn_from_multi(&qs, &d1, &d10, &d100, None));
        Ok(())
    }

    /// Learn the effort table again from the spot-checked questions (DESIGN.md section 15). Recomputes true
    /// `k ∈ {1, 10, 100}` thresholds on the current live items so stale ground truth never corrupts calibration.
    /// Needs `RELEARN_MIN` of them; returns how many were used.
    pub fn relearn_effort(&self) -> Option<usize> {
        self.calibrated()?;
        if self.slot_of.is_empty() {
            return None;
        }
        let checked: Vec<Checked> = self.checked_questions().into_iter().filter(|c| c.tenth.is_finite()).collect();
        if checked.len() < RELEARN_MIN {
            return None;
        }
        let qs: Vec<f32> = checked.iter().flat_map(|c| c.q.iter().copied()).collect();
        let (d1, d10, d100) = self.topk_thresholds(&qs);
        self.publish_learned(self.learn_from_multi(&qs, &d1, &d10, &d100, None));
        Some(checked.len())
    }

    /// Whether beam width `l` has exhausted both graph traversal and exact reranking for `k` on `n_live` items.
    fn beam_exhausted(&self, k: usize, l: usize, n_live: usize) -> bool {
        if l < n_live {
            return false;
        }
        match &self.codes {
            None => true,
            Some(_) if self.s.rerank <= 1 => true,
            Some(_) => effective_rerank(self.s.rerank, k, l) >= n_live,
        }
    }

    /// Whether `k = 1` and `k = 10` share the exact same graph walk and rerank pool for every `l`.
    #[inline]
    fn k1_shares_k10_runs(&self) -> bool {
        self.codes.is_none() || self.s.rerank >= 10
    }

    /// Fast `k = 10` table from already-scaled questions and their true 10th distances (used inside build-time tuning trials).
    fn learn_from(&self, qs: &[f32], tenth: &[f32], cancel: Option<&Progress>) -> Option<Learned> {
        if cancel.is_some_and(Progress::is_cancelled) {
            return None;
        }
        let nq = tenth.len();
        let n_live = self.slot_of.len();
        // first stage alone: each question's hardness z
        let z: Vec<f32> = self.run_learned(qs, &[], &[L1]).into_iter().map(|r| r.2).collect();
        let mut sorted = z.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let cuts: Vec<f32> = (1..effort::N_BINS).map(|i| effort::quantile(&sorted, i as f64 / effort::N_BINS as f64)).collect();
        let bins: Vec<usize> = z.iter().map(|&v| effort::bin_of(&cuts, v)).collect();
        let (mut levels, mut correct, mut checks) = (Vec::new(), Vec::new(), Vec::new());
        for &l in effort::L_GRID.iter() {
            if cancel.is_some_and(Progress::is_cancelled) {
                return None;
            }
            let runs = self.run_learned(qs, &[], &[l]);
            let c: Vec<u32> = runs
                .iter()
                .zip(tenth)
                .map(|(r, &t)| r.0.iter().filter(|&&dd| effort::within_tie(self.metric, dd, t)).count().min(10) as u32)
                .collect();
            let mean = c.iter().map(|&v| v as f64).sum::<f64>() / (10.0 * nq.max(1) as f64);
            levels.push(l);
            correct.push(c);
            checks.push(runs.iter().map(|r| r.1).collect::<Vec<u64>>());
            if mean >= effort::ENOUGH || self.beam_exhausted(10, l, n_live) {
                break;
            }
        }
        if cancel.is_some_and(Progress::is_cancelled) {
            return None;
        }
        Some(Learned::from_runs(cuts, &bins, levels, &correct, &checks))
    }

    /// Calibrate a `KTable` for a specific anchor `k` (e.g. `k = 1` when `rerank < 10`, or `k = 100` on `<= 500` queries).
    fn learn_k_table(
        &self,
        qs: &[f32],
        bins: &[usize],
        thresh: &[f32],
        k_eff: usize,
        plateau_stop: bool,
        cancel: Option<&Progress>,
    ) -> Option<KTable> {
        let nq = thresh.len();
        let n_live = self.slot_of.len();
        let start_l = k_eff.max(L1);
        let mut grid: Vec<usize> = effort::L_GRID.iter().copied().filter(|&l| l >= start_l).collect();
        if grid.first().copied() != Some(start_l) {
            grid.insert(0, start_l);
        }
        let (mut levels, mut corr_all, mut chk_all) = (Vec::new(), Vec::new(), Vec::new());
        let mut prev_mean = -1.0f64;
        let mut prev_eff_rr = 0usize;
        for l in grid {
            if cancel.is_some_and(Progress::is_cancelled) {
                return None;
            }
            let runs = self.run_learned_k(qs, k_eff, &[], &[l]);
            let corr: Vec<u32> = if k_eff == 1 {
                runs.iter()
                    .zip(thresh)
                    .map(|(r, &t)| usize::from(r.0.first().is_some_and(|&dd| effort::within_tie(self.metric, dd, t))) as u32)
                    .collect()
            } else {
                runs.iter()
                    .zip(thresh)
                    .map(|(r, &t)| r.0.iter().filter(|&&dd| effort::within_tie(self.metric, dd, t)).count().min(k_eff) as u32)
                    .collect()
            };
            let mean = corr.iter().map(|&v| v as f64).sum::<f64>() / (k_eff as f64 * nq.max(1) as f64);
            let eff_rr = effective_rerank(self.s.rerank, k_eff, l);
            levels.push(l);
            corr_all.push(corr);
            chk_all.push(runs.iter().map(|r| r.1).collect::<Vec<u64>>());
            let rerank_progressed = self.codes.is_none() || self.s.rerank <= 1 || eff_rr > prev_eff_rr;
            let plateaued = plateau_stop && l >= 600 && prev_mean >= 0.0 && rerank_progressed && (mean - prev_mean) < 5e-4;
            if mean >= effort::ENOUGH || self.beam_exhausted(k_eff, l, n_live) || plateaued {
                break;
            }
            prev_mean = mean;
            prev_eff_rr = eff_rr;
        }
        if cancel.is_some_and(Progress::is_cancelled) {
            return None;
        }
        Some(KTable::from_runs(k_eff, bins, levels, &corr_all, &chk_all))
    }

    /// Attach `k = 1` and `k = 100` calibration grids onto an existing `k = 10` `Learned` table without re-running `k = 10`.
    fn attach_extra_k_tables(
        &self,
        mut base: Learned,
        qs: &[f32],
        d1: &[f32],
        d100: &[f32],
        cancel: Option<&Progress>,
    ) -> Option<Learned> {
        if cancel.is_some_and(Progress::is_cancelled) {
            return None;
        }
        let d = self.dim;
        let nq = d1.len();
        let n_live = self.slot_of.len();
        if nq == 0 || n_live == 0 {
            return Some(base);
        }
        let z: Vec<f32> = self.run_learned(qs, &[], &[L1]).into_iter().map(|r| r.2).collect();
        let bins: Vec<usize> = z.iter().map(|&v| effort::bin_of(&base.cuts, v)).collect();
        if base.k1.is_none() {
            base.k1 = Some(self.learn_k_table(qs, &bins, d1, 1, false, cancel)?);
        }
        if base.k100.is_none() && n_live > 10 {
            let k_eff = MAX_CALIBRATED_K.min(n_live);
            // 500 queries * 100 hits = 50k hits (2.5x the sample size of 2k * 10) at 4x lower build cost.
            let nq100 = nq.min(500);
            base.k100 = Some(self.learn_k_table(&qs[..nq100 * d], &bins[..nq100], &d100[..nq100], k_eff, true, cancel)?);
        }
        Some(base)
    }

    /// Full multi-`k` (`k ∈ {1, 10, 100}`) effort table from already-scaled questions and their true
    /// `(d1, d10, d100)` thresholds. Reuses `k = 10` runs for `k = 1` whenever rerank pools match (`rerank >= 10` or exact walk).
    fn learn_from_multi(
        &self,
        qs: &[f32],
        d1: &[f32],
        d10: &[f32],
        d100: &[f32],
        cancel: Option<&Progress>,
    ) -> Option<Learned> {
        if cancel.is_some_and(Progress::is_cancelled) {
            return None;
        }
        let d = self.dim;
        let nq = d10.len();
        let n_live = self.slot_of.len();
        let z: Vec<f32> = self.run_learned(qs, &[], &[L1]).into_iter().map(|r| r.2).collect();
        let mut sorted = z.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let cuts: Vec<f32> = (1..effort::N_BINS).map(|i| effort::quantile(&sorted, i as f64 / effort::N_BINS as f64)).collect();
        let bins: Vec<usize> = z.iter().map(|&v| effort::bin_of(&cuts, v)).collect();
        let share_k1 = self.k1_shares_k10_runs();
        let (mut levels, mut corr10, mut corr1, mut checks) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for &l in effort::L_GRID.iter() {
            if cancel.is_some_and(Progress::is_cancelled) {
                return None;
            }
            let runs = self.run_learned(qs, &[], &[l]);
            let c10: Vec<u32> = runs
                .iter()
                .zip(d10)
                .map(|(r, &t)| r.0.iter().filter(|&&dd| effort::within_tie(self.metric, dd, t)).count().min(10) as u32)
                .collect();
            let mean10 = c10.iter().map(|&v| v as f64).sum::<f64>() / (10.0 * nq.max(1) as f64);
            let mean1 = if share_k1 {
                let c1: Vec<u32> = runs
                    .iter()
                    .zip(d1)
                    .map(|(r, &t)| usize::from(r.0.first().is_some_and(|&dd| effort::within_tie(self.metric, dd, t))) as u32)
                    .collect();
                let m = c1.iter().map(|&v| v as f64).sum::<f64>() / (nq.max(1) as f64);
                corr1.push(c1);
                m
            } else {
                1.0
            };
            levels.push(l);
            corr10.push(c10);
            checks.push(runs.iter().map(|r| r.1).collect::<Vec<u64>>());
            let done_recall = mean10 >= effort::ENOUGH && (!share_k1 || mean1 >= effort::ENOUGH);
            if done_recall || self.beam_exhausted(10, l, n_live) {
                break;
            }
        }
        if cancel.is_some_and(Progress::is_cancelled) {
            return None;
        }
        let mut learned = Learned::from_runs(cuts, &bins, levels.clone(), &corr10, &checks);
        learned.k1 = Some(if share_k1 {
            KTable::from_runs(1, &bins, levels, &corr1, &checks)
        } else {
            self.learn_k_table(qs, &bins, d1, 1, false, cancel)?
        });
        if n_live > 10 {
            let k_eff = MAX_CALIBRATED_K.min(n_live);
            let nq100 = nq.min(500);
            learned.k100 = Some(self.learn_k_table(&qs[..nq100 * d], &bins[..nq100], &d100[..nq100], k_eff, true, cancel)?);
        }
        Some(learned)
    }

    /// Run learned-effort searches at `k = 10` for already-scaled questions; per question: (found distances, checks, z).
    fn run_learned(&self, qs: &[f32], cuts: &[f32], table: &[usize]) -> Vec<(Vec<f32>, u64, f32)> {
        self.run_learned_k(qs, 10, cuts, table)
    }

    /// Run learned-effort searches at arbitrary `k` for already-scaled questions; per question: (found distances, checks, z).
    fn run_learned_k(&self, qs: &[f32], k: usize, cuts: &[f32], table: &[usize]) -> Vec<(Vec<f32>, u64, f32)> {
        let d = self.dim;
        let lmax = table.iter().copied().max().unwrap_or(L1).max(L1).max(k);
        qs.par_chunks(d)
            .map_init(Scratch::default, |s, q| {
                let plan = Plan::Learned { cuts, table, lmax };
                let (mut ids, mut ds) = (vec![-1i64; k], vec![f32::INFINITY; k]);
                let one = self.search_one(q, k, &plan, s, &mut ids, &mut ds);
                (ds[..one.n].to_vec(), one.checks, one.z)
            })
            .collect()
    }

    /// One search for an already-scaled question. Writes slots (not ids) into `ids`.
    fn search_one(&self, q: &[f32], k: usize, plan: &Plan, s: &mut Scratch, ids: &mut [i64], dists: &mut [f32]) -> One {
        self.search_one_rr(q, k, self.s.rerank, plan, s, ids, dists)
    }

    /// `search_one` re-checking the first `effective_rerank(rr, k, actual_l)` entries with the full numbers (when codes are on).
    #[allow(clippy::too_many_arguments)]
    fn search_one_rr(&self, q: &[f32], k: usize, rr: usize, plan: &Plan, s: &mut Scratch, ids: &mut [i64], dists: &mut [f32]) -> One {
        match &self.codes {
            Some(c) => {
                let Scratch { list, visited, prep, rerank, .. } = s;
                c.prepare_search(q, prep);
                let mut sc = CodeScore { codes: c, prep: &*prep };
                let (mut checks, z, actual_l) = self.walk_plan(k, rr, plan, list, visited, &mut sc);
                let eff_rr = effective_rerank(rr, k, actual_l);
                let mut full = FullScore { metric: self.metric, q, store: &self.store };
                let (n, rc) = finish_rerank(&self.graph, self.len() == self.n_used, list, k, eff_rr, &mut full, rerank, ids, dists, |slots| self.prefetch_rerank(slots));
                checks += rc;
                One { n, checks, rechecks: rc, z }
            }
            None => {
                let Scratch { list, visited, .. } = s;
                let mut sc = FullScore { metric: self.metric, q, store: &self.store };
                let (checks, z, _) = self.walk_plan(k, rr, plan, list, visited, &mut sc);
                let n = finish_plain(&self.graph, list, k, ids, dists);
                One { n, checks, rechecks: 0, z }
            }
        }
    }

    /// Start loading the full numbers of the entries the re-check will read (memory or SSD).
    fn prefetch_rerank(&self, slots: &[u32]) {
        let cap = crate::prefetch::rerank_prefetch_cap();
        if cap == 0 {
            return;
        }
        let picked = &slots[..slots.len().min(cap)];
        if self.store.is_mapped() {
            self.store.prefetch_rows(picked);
        } else {
            for &i in picked {
                let r = self.store.row(i as usize);
                prefetch_bytes(r.as_ptr() as *const u8, r.len() * 4);
            }
        }
    }

    /// The walk for one search plan: fixed list size, or the learned effort's two stages; `rr` is the base
    /// re-check count (`effective_rerank` scales it with `k` and logical beam `l`, independent of backing
    /// `graph.capacity()` so save/load answers stay identical). Returns `(checks, z, logical_l)`.
    fn walk_plan<S: Score>(
        &self,
        k: usize,
        rr: usize,
        plan: &Plan,
        list: &mut SortedList,
        visited: &mut crate::search::Visited,
        sc: &mut S,
    ) -> (u64, f32, usize) {
        visited.begin(self.graph.capacity());
        let max_list = self.graph.capacity().max(1);
        let has_codes = self.codes.is_some();
        let reads_for = |logical_l: usize| if has_codes { effective_rerank(rr, k, logical_l) } else { k }.min(max_list);
        let (cap, first, mut chosen_l) = match plan {
            Plan::Fixed(l) => {
                let logical_l = (*l).max(k);
                let l_clamped = logical_l.min(max_list);
                let eff_reads = reads_for(logical_l);
                (l_clamped.max(eff_reads).saturating_add(1), l_clamped.saturating_add(1), logical_l)
            }
            Plan::Learned { lmax, .. } => {
                let logical_max = (*lmax).max(L1).max(k);
                let l_clamped = logical_max.min(max_list);
                let max_reads = reads_for(logical_max);
                (l_clamped.max(max_reads).saturating_add(1), L1.min(max_list).saturating_add(1), L1.max(k))
            }
        };
        list.reset(cap);
        let beam_for = |z: f32| match plan {
            Plan::Fixed(l) => (*l).max(k),
            Plan::Learned { cuts, table, .. } => {
                let bin = effort::bin_of(cuts, z).min(table.len() - 1);
                table[bin].max(L1).max(k)
            }
        };
        let mut z = 0.0;
        let all_live = self.slot_of.len() == self.n_used;
        if (self.start as usize) < self.graph.capacity() && self.graph.is_alive(self.start as usize) {
            let record_stage1 = matches!(plan, Plan::Learned { .. }) || reads_for(chosen_l) > first;
            let grow = |kth: f32| {
                if matches!(plan, Plan::Learned { .. }) {
                    z = -kth;
                }
                let l_logical = beam_for(z);
                chosen_l = l_logical;
                (l_logical.min(max_list).saturating_add(1), reads_for(l_logical))
            };
            let res = if all_live {
                crate::search::heap_walk_with::<S, false>(&self.graph, self.start, visited, sc, list, first, record_stage1, grow)
            } else {
                crate::search::heap_walk_with::<S, true>(&self.graph, self.start, visited, sc, list, first, record_stage1, grow)
            };
            if let Some(checks) = res {
                return (checks, z, chosen_l);
            }
            list.reset(cap);
            visited.begin(self.graph.capacity());
        }
        let mut checks = seed(&self.graph, list, visited, &[self.start], sc);
        // no slot in use is deleted (the usual case after a build): no link can lead to a deleted item
        let any_dead = self.slot_of.len() < self.n_used;
        let go = |list: &mut SortedList, visited: &mut crate::search::Visited, sc: &mut S, limit: usize| {
            if any_dead { walk(&self.graph, list, visited, sc, limit, None).0 } else { walk_with::<S, false>(&self.graph, list, visited, sc, limit, None).0 }
        };
        checks += go(list, visited, sc, first);
        if matches!(plan, Plan::Learned { .. }) {
            // Stage-1 hardness is always measured at L1 (10) so it matches the cuts learned during calibration.
            z = -self.kth_alive(list, L1);
            // Stage 2 must expand at least k candidates (bounded by graph capacity) so k > table[b] never underfills.
            let l_logical = beam_for(z);
            chosen_l = l_logical;
            let grow = l_logical.min(max_list).saturating_add(1);
            list.shrink_cap(grow.max(reads_for(l_logical).saturating_add(1)));
            checks += go(list, visited, sc, grow);
        }
        (checks, z, chosen_l)
    }

    /// Distance of the k-th alive entry in the list (of the last alive one if there are fewer).
    fn kth_alive(&self, list: &SortedList, k: usize) -> f32 {
        let mut m = 0;
        let mut dk = f32::INFINITY;
        for j in 0..list.size {
            if !self.graph.is_alive(list.id(j) as usize) {
                continue;
            }
            m += 1;
            dk = list.dist(j);
            if m == k {
                break;
            }
        }
        dk
    }

    /// The map: start item, shuffled order, growing batches (DESIGN.md section 7). Returns `false` if cancelled.
    fn link_all(&mut self, given: Option<&[u32]>) -> bool {
        let n = self.n_used;
        let d = self.dim;
        let sp = self.build_space();
        // start: the item closest to the average in build space. For directional metrics (Cos/Ip),
        // exclude exact-zero rows so a single zero vector cannot hijack the entry point; fall back to
        // all rows if every vector is zero. For L2, zero is a normal point and eligible as start.
        let is_nonzero_stored = |i: usize| -> bool { self.store.row(i).iter().any(|&v| v != 0.0) };
        let filter_zero = self.metric != Metric::L2 && (0..n).any(is_nonzero_stored);
        let mut mean = vec![0f64; d];
        let mut count = 0usize;
        for i in 0..n {
            if filter_zero && !is_nonzero_stored(i) {
                continue;
            }
            count += 1;
            for (m, v) in mean.iter_mut().zip(sp.row(i as u32)) {
                *m += *v as f64;
            }
        }
        let denom = count.max(1) as f64;
        for m in &mut mean {
            *m /= denom;
        }
        let mut start: Option<u32> = None;
        let mut best = f64::INFINITY;
        for i in 0..n {
            if filter_zero && !is_nonzero_stored(i) {
                continue;
            }
            if start.is_none() {
                start = Some(i as u32);
            }
            let dd: f64 = sp
                .row(i as u32)
                .iter()
                .zip(&mean)
                .map(|(&v, &m)| {
                    let t = v as f64 - m;
                    t * t
                })
                .sum();
            if dd < best {
                best = dd;
                start = Some(i as u32);
            }
        }
        if self.progress.is_cancelled() {
            return false;
        }
        let mut start = start.unwrap_or(0);
        let order: Vec<u32> = match given {
            Some(o) => {
                start = o[0];
                o[1..].to_vec()
            }
            None => {
                let mut o: Vec<u32> = (0..n as u32).filter(|&i| i != start).collect();
                Rng::new(self.s.seed).shuffle(&mut o);
                o
            }
        };
        let (r, l, alpha) = (self.s.r, self.s.l_build, self.s.alpha);
        let max_batch = ((self.s.max_batch_frac * n as f32) as usize).max(1);
        let flipped = self.flipped.take();
        let mut graph = std::mem::replace(&mut self.graph, Graph::new(0, 1));
        graph.alive[start as usize] = 1;
        let mut checks = 0u64;
        let mut completed = true;
        {
            let sp = match &flipped {
                Some(b) => BuildSpace { data: b, dim: d, metric: Metric::L2 },
                None => self.build_space(),
            };
            let (mut pos, mut bsz) = (0usize, 1usize);
            while pos < order.len() {
                if self.progress.is_cancelled() {
                    completed = false;
                    break;
                }
                let batch = &order[pos..(pos + bsz).min(order.len())];
                let Some((outs, c)) = out_links_batch_cancellable(&graph, &sp, start, batch, l, r, alpha, &self.progress) else {
                    completed = false;
                    break;
                };
                checks += c;
                for (&u, out) in batch.iter().zip(&outs) {
                    graph.set_links(u as usize, out);
                    graph.alive[u as usize] = 1;
                }
                if self.progress.is_cancelled() {
                    completed = false;
                    break;
                }
                back_links(&mut graph, &sp, batch, r, alpha);
                self.progress.advance(batch.len() as u64);
                pos += batch.len();
                bsz = (bsz * 2).min(max_batch);
            }
        }
        self.graph = graph;
        self.flipped = flipped;
        self.start = start;
        self.build_checks += checks;
        completed
    }

    /// Group exact bit-identical rows (canonicalizing `-0.0` to `+0.0`) using a per-build randomized SipHash,
    /// wire each duplicate group into a directed ring, ensure an exact-zero `Metric::Ip` row is linked from
    /// `start` when present, and bridge any remaining disconnected components via spanning-tree-protected BFS.
    /// Returns `(class_of, class_reps, remaining_unreachable)`.
    pub(crate) fn repair_duplicates_and_reachability(&mut self) -> (Vec<u32>, Vec<u32>, usize) {
        let n = self.n_used;
        if n == 0 {
            return (Vec::new(), Vec::new(), 0);
        }
        // Per-build randomized SipHash prevents O(N^2 * D) collision flooding and parallelizes cleanly.
        let hasher_state = std::collections::hash_map::RandomState::new();
        let store = &self.store;
        let mut hashes: Vec<(u64, u32)> = (0..n)
            .into_par_iter()
            .map(|i| (canonical_row_hash(&hasher_state, store.row(i)), i as u32))
            .collect();
        hashes.par_sort_unstable_by_key(|&(h, idx)| (h, idx));

        // Linearly scan equal-hash runs: allocate member Vecs ONLY for duplicate classes (len >= 2).
        let mut class_of = vec![0u32; n];
        let mut class_reps: Vec<u32> = Vec::with_capacity(n);
        let mut dup_groups: Vec<Vec<u32>> = Vec::new();
        let mut i = 0usize;
        while i < n {
            let h = hashes[i].0;
            let mut j = i + 1;
            while j < n && hashes[j].0 == h {
                j += 1;
            }
            if j - i == 1 {
                let slot = hashes[i].1;
                let gid = class_reps.len() as u32;
                class_reps.push(slot);
                class_of[slot as usize] = gid;
            } else {
                // Local sub-classes within this hash run (usually 1 exact-duplicate class).
                let mut local: Vec<(u32, u32, Option<usize>)> = Vec::new(); // (rep, gid, dup_idx)
                for &(_, slot) in &hashes[i..j] {
                    let row = self.store.row(slot as usize);
                    let mut found = None;
                    for (li, &(rep, gid, _)) in local.iter().enumerate() {
                        if rows_bit_equal(row, self.store.row(rep as usize)) {
                            found = Some((li, gid));
                            break;
                        }
                    }
                    if let Some((li, gid)) = found {
                        class_of[slot as usize] = gid;
                        if let Some(di) = local[li].2 {
                            dup_groups[di].push(slot);
                        } else {
                            let rep = local[li].0;
                            let di = dup_groups.len();
                            dup_groups.push(vec![rep, slot]);
                            local[li].2 = Some(di);
                        }
                    } else {
                        let gid = class_reps.len() as u32;
                        class_reps.push(slot);
                        class_of[slot as usize] = gid;
                        local.push((slot, gid, None));
                    }
                }
            }
            i = j;
        }

        // 1. Wire exact-duplicate rings: each duplicate links to the next member in its class (1 slot).
        //    Sort groups by first member so ring attachment order is 100% deterministic across builds.
        //    Retry any edge rejected on the first pass (tight `r=2`) once sibling ring edges raise in-degrees.
        dup_groups.sort_unstable_by_key(|g| g[0]);
        let mut indeg = if !dup_groups.is_empty() || self.metric == Metric::Ip {
            self.graph.in_degrees(n)
        } else {
            Vec::new()
        };
        if !dup_groups.is_empty() {
            let mut deferred: Vec<(usize, u32)> = Vec::new();
            for grp in &dup_groups {
                for w in 0..grp.len() {
                    let src = grp[w] as usize;
                    let dst = grp[(w + 1) % grp.len()];
                    if !attach_edge_indeg(&mut self.graph, &mut indeg, src, dst) {
                        deferred.push((src, dst));
                    }
                }
            }
            for (src, dst) in deferred {
                let _ = attach_edge_indeg(&mut self.graph, &mut indeg, src, dst);
            }
        }

        // 2. For Metric::Ip, if `start` is nonzero and an exact-zero row exists, link `start -> zero_rep`
        //    so zero vectors are scored on hop 1 when all nonzero dot products are negative.
        let mut ip_zero_target: Option<u32> = None;
        if self.metric == Metric::Ip && self.store.row(self.start as usize).iter().any(|&v| v != 0.0) {
            if let Some(z) = (0..n).find(|&idx| self.store.row(idx).iter().all(|&v| v == 0.0)) {
                let z32 = z as u32;
                if attach_edge_indeg(&mut self.graph, &mut indeg, self.start as usize, z32) {
                    ip_zero_target = Some(z32);
                }
            }
        }

        // 3. Spanning-tree-protected BFS bridging + fresh verification BFS.
        let remaining_unreachable = self.bridge_unreachable(ip_zero_target);
        (class_of, class_reps, remaining_unreachable)
    }

    /// Lightweight reachability repair (used after query-link pruning or duplicate-delete eviction),
    /// preserving the `Ip` zero-anchor if present.
    pub(crate) fn repair_reachability_only(&mut self) -> usize {
        if self.n_used == 0 || !self.graph.is_alive(self.start as usize) {
            return 0;
        }
        let ip_zero_target = if self.metric == Metric::Ip && self.store.row(self.start as usize).iter().any(|&v| v != 0.0) {
            self.graph
                .links(self.start as usize)
                .iter()
                .copied()
                .find(|&w| self.graph.is_alive(w as usize) && self.store.row(w as usize).iter().all(|&v| v == 0.0))
        } else {
            None
        };
        self.bridge_unreachable(ip_zero_target)
    }

    /// Update (or create) cached `BuildHealth` with a fresh verified reachability count at current generation.
    pub(crate) fn record_reachability_health(&mut self, unreachable: usize) {
        let gen = self.generation;
        let live = self.slot_of.len();
        let h = self.build_health.get_or_insert(BuildHealth {
            generation: gen,
            live_items: live,
            unreachable,
            codec_probes: 0,
            initial_codec_recall: 1.0,
            initial_codec_zero_hits: 0.0,
            codec_fallback: None,
            codec_repaired: true,
        });
        h.generation = gen;
        h.live_items = live;
        h.unreachable = unreachable;
    }

    /// Bridge any alive items unreachable from `start` without evicting any BFS spanning-tree edge
    /// (or the optional `start -> ip_zero_target` edge), then verify with a fresh BFS from `start`.
    fn bridge_unreachable(&mut self, ip_zero_target: Option<u32>) -> usize {
        let n = self.n_used;
        if n == 0 || !self.graph.is_alive(self.start as usize) {
            return (0..n).filter(|&u| self.graph.is_alive(u)).count();
        }
        let mut seen = vec![false; n];
        let mut tree_parent = vec![u32::MAX; n];
        let mut reachable = Vec::with_capacity(n);
        let mut queue = std::collections::VecDeque::new();
        let mark_component = |root: u32,
                              parent: u32,
                              graph: &Graph,
                              seen: &mut [bool],
                              tree_parent: &mut [u32],
                              reachable: &mut Vec<u32>,
                              queue: &mut std::collections::VecDeque<u32>| {
            if seen[root as usize] {
                return;
            }
            seen[root as usize] = true;
            tree_parent[root as usize] = parent;
            queue.push_back(root);
            while let Some(u) = queue.pop_front() {
                reachable.push(u);
                for &v in graph.links(u as usize) {
                    let vi = v as usize;
                    if vi < seen.len() && graph.is_alive(vi) && !seen[vi] {
                        seen[vi] = true;
                        tree_parent[vi] = u;
                        queue.push_back(v);
                    }
                }
            }
        };
        mark_component(self.start, u32::MAX, &self.graph, &mut seen, &mut tree_parent, &mut reachable, &mut queue);

        let mut any_unreached = false;
        if !reachable.is_empty() {
            for u in 0..n {
                if !self.graph.is_alive(u) || seen[u] {
                    continue;
                }
                any_unreached = true;
                let u32_id = u as u32;
                let u_row = self.store.row(u);
                let step = (reachable.len() / 32).max(1);
                let mut best_anchor: Option<u32> = None;
                let mut best_d = f32::INFINITY;
                for &cand in reachable.iter().step_by(step).take(32) {
                    if !can_attach_protected(&self.graph, &tree_parent, self.start, ip_zero_target, cand as usize, u32_id) {
                        continue;
                    }
                    let dd = self.metric.distance(u_row, self.store.row(cand as usize));
                    if best_anchor.is_none() || dd < best_d {
                        best_d = dd;
                        best_anchor = Some(cand);
                    }
                }
                // Fallback: scan reachable nodes in reverse so newly bridged tails are checked first (avoids O(N^2) prefix rescan).
                if best_anchor.is_none() {
                    best_anchor = reachable
                        .iter()
                        .rev()
                        .copied()
                        .find(|&cand| can_attach_protected(&self.graph, &tree_parent, self.start, ip_zero_target, cand as usize, u32_id));
                }
                if let Some(anchor) = best_anchor {
                    if attach_edge_protected(&mut self.graph, &tree_parent, self.start, ip_zero_target, anchor as usize, u32_id) {
                        mark_component(u32_id, anchor, &self.graph, &mut seen, &mut tree_parent, &mut reachable, &mut queue);
                    }
                }
            }
        }
        // If the initial BFS already visited every alive slot without modifying any edge, skip the second BFS.
        if !any_unreached {
            return 0;
        }

        // Fresh verification BFS from `start` so the returned unreachable count can never lie.
        seen.fill(false);
        queue.clear();
        seen[self.start as usize] = true;
        queue.push_back(self.start);
        while let Some(u) = queue.pop_front() {
            for &v in self.graph.links(u as usize) {
                let vi = v as usize;
                if vi < n && self.graph.is_alive(vi) && !seen[vi] {
                    seen[vi] = true;
                    queue.push_back(v);
                }
            }
        }
        (0..n).filter(|&u| self.graph.is_alive(u) && !seen[u]).count()
    }

    /// Day-0/build-time quantization fidelity self-check (runs when `tune == Tune::Auto` and codes exist).
    /// Deterministic for a fixed `seed`: sorts `class_reps` by slot before seeded sampling.
    /// Progressive 2-stage sampling: evaluates 32 distinct-class probes first (fast-exiting on clean data) and
    /// expands to 128 probes only if ambiguous or failing without re-evaluating the first 32 probes.
    /// Returns `(probes_used, initial_recall, initial_zero_hits, fallback_label, codec_repaired)`.
    pub(crate) fn check_codec_fidelity(&mut self, class_of: &[u32], mut class_reps: Vec<u32>) -> (usize, f64, f64, Option<&'static str>, bool) {
        const FAST_PROBES: usize = 32;
        const MAX_PROBES: usize = 128;
        const MAX_REF: usize = 16_384;
        const FAST_RECALL: f64 = 0.985;
        const MIN_RECALL: f64 = 0.97;
        const MAX_ZERO_HITS: f64 = 0.01;

        let n = self.n_used;
        if n < 64 || class_of.len() != n || class_reps.len() < 16 {
            return (0, 1.0, 0.0, None, true);
        }
        // Sort class_reps by slot so seeded sampling is 100% deterministic despite per-build randomized SipHash.
        class_reps.sort_unstable();
        let mut rng = Rng::new(self.s.seed ^ 0xC0DE_F1D3);
        let probe_idx = rng.sample(class_reps.len(), MAX_PROBES.min(class_reps.len()));
        let all_probes: Vec<u32> = probe_idx.into_iter().map(|i| class_reps[i]).collect();
        // Sample references from distinct equivalence classes and sort ascending for sequential memory streaming.
        let mut ref_slots: Vec<u32> = if class_reps.len() <= MAX_REF {
            class_reps
        } else {
            rng.sample(class_reps.len(), MAX_REF).into_iter().map(|i| class_reps[i]).collect()
        };
        ref_slots.sort_unstable();

        let ref_other = ref_slots.len().saturating_sub(1);
        let max_rr = (ref_other / 2).max(1);
        let target_k = 10usize.min(max_rr);

        let metric = self.metric;
        let store = &self.store;
        let compute_truth = |probes: &[u32]| -> (Vec<(usize, f64, f64, usize)>, u64) {
            let res: Vec<(usize, f64, f64, usize)> = probes
                .par_iter()
                .map(|&p| {
                    let pc = class_of[p as usize];
                    let q = store.row(p as usize);
                    let qn2: f64 = if metric == Metric::Ip {
                        q.iter().map(|&v| (v as f64) * (v as f64)).sum()
                    } else {
                        1.0
                    };
                    let mut dists: Vec<f64> = Vec::with_capacity(ref_slots.len());
                    for &u in &ref_slots {
                        if class_of[u as usize] == pc {
                            continue;
                        }
                        dists.push(exact_f64_dist(metric, q, store.row(u as usize)));
                    }
                    let k = target_k.min(dists.len());
                    if k == 0 {
                        return (0, f64::INFINITY, 0.0, 0);
                    }
                    let (_, kth, _) = dists.select_nth_unstable_by(k - 1, |a, b| a.total_cmp(b));
                    let tk = *kth;
                    let tol = scale_relative_tol(metric, tk, qn2);
                    let n_strict = dists[..k].iter().filter(|&&d| d < tk - tol).count();
                    (k, tk, tol, n_strict)
                })
                .collect();
            let checks = (probes.len() * ref_slots.len()) as u64;
            (res, checks)
        };

        // Reduce exact integer `(hits, total_k, zero_hits, counted)` so recall is bit-deterministic across
        // any Rayon thread count (immune to floating-point parallel reduction order).
        let eval_raw = |codes: &Codes, probes: &[u32], truth: &[(usize, f64, f64, usize)], rerank: usize| -> (u64, u64, usize, usize, u64) {
            let (sum_hits, sum_k, zeros, counted) = probes
                .par_iter()
                .zip(truth)
                .map(|(&p, &(k, tk, tol, n_strict))| {
                    if k == 0 {
                        return (0u64, 0u64, 0usize, 0usize);
                    }
                    let pc = class_of[p as usize];
                    let q = store.row(p as usize);
                    let mut prep = crate::codes::Prepared::default();
                    codes.prepare_search(q, &mut prep);
                    // Clamp shortlist to at most half the reference pool so a flat/collapsed codec can never
                    // trivially swallow every distinct class, and huge `rerank` settings never over-allocate scratch.
                    let rr = rerank.min(max_rr).max(k);
                    let mut top: Vec<(f32, u32)> = Vec::with_capacity(rr.saturating_mul(2).min(ref_slots.len().max(2)));
                    let mut worst = f32::INFINITY;
                    let push_cand = |cd: f32, u: u32, top: &mut Vec<(f32, u32)>, worst: &mut f32| {
                        if top.len() < rr || cd < *worst {
                            top.push((cd, u));
                            if top.len() >= rr * 2 {
                                let (_, nth, _) = top.select_nth_unstable_by(rr - 1, |a, b| a.0.total_cmp(&b.0));
                                *worst = nth.0;
                                top.truncate(rr);
                            }
                        }
                    };
                    // Route through `CodeScore::many` so `Codes::distance_n::<4>` stays single-caller inlined in search.
                    let mut sc = CodeScore { codes, prep: &prep };
                    let mut ds_buf = [0f32; 256];
                    for chunk in ref_slots.chunks(256) {
                        let ds = &mut ds_buf[..chunk.len()];
                        sc.many(chunk, ds);
                        for (&u, &cd) in chunk.iter().zip(ds.iter()) {
                            if class_of[u as usize] != pc {
                                push_cand(cd, u, &mut top, &mut worst);
                            }
                        }
                    }
                    if top.len() > rr {
                        top.select_nth_unstable_by(rr - 1, |a, b| a.0.total_cmp(&b.0));
                        top.truncate(rr);
                    }
                    let mut strict_hits = 0usize;
                    let mut tie_hits = 0usize;
                    for &(_, u) in &top {
                        let ed = exact_f64_dist(metric, q, store.row(u as usize));
                        if ed < tk - tol {
                            strict_hits += 1;
                        } else if ed <= tk + tol {
                            tie_hits += 1;
                        }
                    }
                    let hits = (strict_hits + tie_hits.min(k.saturating_sub(n_strict))).min(k);
                    (hits as u64, k as u64, usize::from(hits == 0), 1usize)
                })
                .reduce(|| (0, 0, 0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2, a.3 + b.3));
            let checks = (probes.len() * ref_slots.len()) as u64;
            (sum_hits, sum_k, zeros, counted, checks)
        };
        let finalize = |sum_hits: u64, sum_k: u64, zeros: usize, counted: usize| -> (f64, f64) {
            if counted == 0 || sum_k == 0 {
                (1.0, 0.0)
            } else {
                (sum_hits as f64 / sum_k as f64, zeros as f64 / counted as f64)
            }
        };

        // Take ownership of `Codes` temporarily so we can toggle `qbits` in place with zero multi-GB clones.
        let mut codes = self.codes.take().unwrap();
        let orig_qbits = codes.qbits;
        let orig_rr = self.s.rerank;

        // Stage 1: fast 32-probe screen so clean datasets exit immediately.
        let fast_n = FAST_PROBES.min(all_probes.len());
        let (mut truth, c_t1) = compute_truth(&all_probes[..fast_n]);
        self.build_checks += c_t1;
        let (h1, k1, z1_cnt, n1, c_e1) = eval_raw(&codes, &all_probes[..fast_n], &truth, orig_rr);
        self.build_checks += c_e1;
        let (r1, z1) = finalize(h1, k1, z1_cnt, n1);
        if r1 >= FAST_RECALL && z1 == 0.0 {
            self.codes = Some(codes);
            return (fast_n, r1, z1, None, true);
        }

        // Stage 2: expand to remaining probes (up to 128 total) without re-scoring Stage 1 probes.
        let (init_r, init_z) = if all_probes.len() > fast_n {
            let (t2, c_t2) = compute_truth(&all_probes[fast_n..]);
            self.build_checks += c_t2;
            let (h2, k2, z2_cnt, n2, c_e2) = eval_raw(&codes, &all_probes[fast_n..], &t2, orig_rr);
            self.build_checks += c_e2;
            truth.extend(t2);
            finalize(h1 + h2, k1 + k2, z1_cnt + z2_cnt, n1 + n2)
        } else {
            (r1, z1)
        };
        let passes = |r: f64, z: f64| r >= MIN_RECALL && z <= MAX_ZERO_HITS;
        if passes(init_r, init_z) {
            self.codes = Some(codes);
            return (all_probes.len(), init_r, init_z, None, true);
        }

        let mut best_q32 = false;
        let mut cur_r = init_r;
        if self.s.code_bits == 8 && self.s.question_bits != 32 {
            codes.qbits = 32;
            let (h32, k32, z32_cnt, n32, c32) = eval_raw(&codes, &all_probes, &truth, orig_rr);
            self.build_checks += c32;
            let (r32, z32) = finalize(h32, k32, z32_cnt, n32);
            if passes(r32, z32) {
                self.s.question_bits = 32;
                self.codes = Some(codes);
                return (all_probes.len(), init_r, init_z, Some("question_bits=32"), true);
            }
            if r32 > init_r + 1e-4 {
                best_q32 = true;
                cur_r = r32;
            }
        }

        // Only try widening rerank when the reference pool is much larger than 200 (so 200 doesn't trivially
        // swallow the whole pool) and the codec is non-blind (`cur_r >= 0.50`) so the graph walk can still navigate.
        let mut best_rr200 = false;
        if orig_rr < 200 && ref_slots.len() >= 1_000 && cur_r >= 0.50 {
            codes.qbits = if best_q32 { 32 } else { orig_qbits };
            let (h200, k200, z200_cnt, n200, c200) = eval_raw(&codes, &all_probes, &truth, 200);
            self.build_checks += c200;
            let (r200, z200) = finalize(h200, k200, z200_cnt, n200);
            if passes(r200, z200) {
                self.s.rerank = 200;
                if best_q32 {
                    self.s.question_bits = 32;
                    self.codes = Some(codes);
                    return (all_probes.len(), init_r, init_z, Some("question_bits=32, rerank=200"), true);
                }
                self.codes = Some(codes);
                return (all_probes.len(), init_r, init_z, Some("rerank=200"), true);
            }
            if r200 > cur_r + 1e-4 {
                best_rr200 = true;
            }
        }

        // Respect explicit `max_bytes_per_item` memory budget before switching to exact float32 walk.
        let exact_s = Settings { code_bits: 0, ..self.s.clone() };
        let exact_allowed = self.s.max_bytes_per_item == 0
            || crate::tune::bytes_per_item(&exact_s, self.dim) <= self.s.max_bytes_per_item as f64;
        if !exact_allowed {
            codes.qbits = if best_q32 { 32 } else { orig_qbits };
            if best_q32 {
                self.s.question_bits = 32;
            }
            if best_rr200 {
                self.s.rerank = 200;
            }
            self.codes = Some(codes);
            let note = match (best_q32, best_rr200) {
                (true, true) => "question_bits=32, rerank=200 (exact walk blocked by max_bytes_per_item)",
                (true, false) => "question_bits=32 (exact walk blocked by max_bytes_per_item)",
                (false, true) => "rerank=200 (exact walk blocked by max_bytes_per_item)",
                (false, false) => "code_bits=0 blocked by max_bytes_per_item (settings unchanged)",
            };
            return (all_probes.len(), init_r, init_z, Some(note), false);
        }

        self.s.code_bits = 0;
        self.codes = None;
        (all_probes.len(), init_r, init_z, Some("code_bits=0 (exact float32 walk)"), true)
    }

    /// Group the live items into buckets of about `per_bucket` items, for the experimental bucket search
    /// (`research` feature only). Needs the full numbers in memory.
    #[cfg(feature = "research")]
    pub fn build_buckets(&mut self, per_bucket: usize, eta: f32) -> Result<()> {
        self.build_buckets_with(per_bucket, eta, crate::buckets::KMEANS_ROUNDS, crate::buckets::KMEANS_ROWS_PER_CENTRE)
    }

    /// `build_buckets` with explicit k-means rounds and sample rows per centre (`research` feature only).
    #[cfg(feature = "research")]
    pub fn build_buckets_with(&mut self, per_bucket: usize, eta: f32, rounds: usize, per_centre: usize) -> Result<()> {
        if self.n_used == 0 || self.slot_of.is_empty() {
            return err("build the index with live items before building buckets");
        }
        if per_bucket == 0 || per_centre == 0 {
            return err("per_bucket and per_centre must be at least 1");
        }
        if !eta.is_finite() || eta < 0.0 {
            return err("eta must be finite and non-negative");
        }
        let Store::Ram { data, .. } = &self.store else {
            return err("the full numbers are on SSD; load with numbers=\"ram\" to build buckets");
        };
        let alive: Vec<bool> = (0..self.n_used).map(|u| self.graph.is_alive(u)).collect();
        let rows = &data[..self.n_used * self.dim];
        self.buckets = Some(crate::buckets::Buckets::build_with(rows, &alive, self.dim, self.metric, per_bucket, eta, rounds, per_centre, self.s.seed));
        Ok(())
    }

    /// Search with the experimental buckets (`research` feature only).
    #[cfg(feature = "research")]
    pub fn search_buckets(&self, q: &[f32], k: usize, n_probe: usize, pool: usize, parallel: bool) -> Result<SearchOut> {
        let Some(b) = &self.buckets else { return err("this index has no buckets; build them first") };
        let d = self.dim;
        if k == 0 {
            return err("k must be at least 1");
        }
        if !q.len().is_multiple_of(d) {
            return err("questions are not whole rows");
        }
        check_finite(q, "the questions")?;
        let nq = q.len() / d;
        let out_len = nq.checked_mul(k).ok_or_else(|| Error("nq * k overflows output size".into()))?;
        let mut out = SearchOut { k, ids: vec![-1; out_len], dists: vec![f32::INFINITY; out_len], checks: vec![0; nq] };
        let one = |i: usize, oi: &mut [i64], od: &mut [f32], oc: &mut u64| {
            let mut qb = q[i * d..(i + 1) * d].to_vec();
            if self.metric == Metric::Cos {
                normalize(&mut qb);
            }
            let mut w = crate::buckets::Work::default();
            let cands = b.scan(&qb, n_probe, pool.max(k), |u| self.graph.is_alive(u as usize), &mut w);
            let slots: Vec<u32> = cands.iter().map(|c| c.1).collect();
            self.store.prefetch_rows(&slots);
            let mut exact: Vec<(f32, u32)> = slots.iter().map(|&u| (self.metric.distance(&qb, self.store.row(u as usize)), u)).collect();
            exact.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            for (j, &(dd, u)) in exact.iter().take(k).enumerate() {
                oi[j] = self.ext[u as usize] as i64;
                od[j] = dd;
            }
            *oc = w.scanned + exact.len() as u64;
        };
        let rows = out.ids.chunks_mut(k).zip(out.dists.chunks_mut(k)).zip(out.checks.iter_mut());
        if parallel {
            rows.collect::<Vec<_>>().into_par_iter().enumerate().for_each(|(i, ((oi, od), oc))| one(i, oi, od, oc));
        } else {
            rows.enumerate().for_each(|(i, ((oi, od), oc))| one(i, oi, od, oc));
        }
        Ok(out)
    }

    /// Search a batch of questions (rows of `dim`), spread over the current rayon pool.
    pub fn search(&self, q: &[f32], k: usize, effort: Effort) -> Result<SearchOut> {
        self.search_batch(q, k, effort, true, false)
    }

    /// `search` on the calling thread only, with no thread pool: searches started from several threads at once
    /// each run on their own thread, side by side.
    pub fn search_here(&self, q: &[f32], k: usize, effort: Effort) -> Result<SearchOut> {
        self.search_batch(q, k, effort, false, false)
    }

    /// `search` (`parallel`) or `search_here`, left out of the usage stats and the spot checks: the index's own
    /// timing of itself (suggestions) is not use.
    pub(crate) fn search_quiet(&self, q: &[f32], k: usize, effort: Effort, parallel: bool) -> Result<SearchOut> {
        self.search_batch(q, k, effort, parallel, true)
    }

    fn search_batch(&self, q: &[f32], k: usize, effort: Effort, parallel: bool, quiet: bool) -> Result<SearchOut> {
        let d = self.dim;
        if k == 0 || k > 100_000 {
            return err("k must be in 1..=100000");
        }
        if !q.len().is_multiple_of(d) {
            return err("questions are not whole rows");
        }
        check_finite(q, "the questions")?;
        if self.n_used == 0 {
            return err("the index is empty; build it first");
        }
        // Fixed-list searches skip the effort lock entirely; target searches read `{table, epoch}` atomically.
        let (calib, table, lmax, table_epoch) = match effort {
            Effort::List(_) => (None, [L1; effort::N_BINS], 0, 0u64),
            Effort::Target(t) => {
                if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                    return err("target must be a finite number between 0 and 1");
                }
                if k > MAX_CALIBRATED_K {
                    return err(format!(
                        "learned effort targets are calibrated for k <= {MAX_CALIBRATED_K}; pass list_size / Effort::List for k={k}"
                    ));
                }
                match self.calibrated() {
                    Some(c) => {
                        let tab = c.table.table_array_for_k(t, k);
                        let lmax = tab.iter().copied().max().unwrap_or(L1).max(L1).max(k);
                        let ep = c.epoch;
                        (Some(c), tab, lmax, ep)
                    }
                    None => return err("this index has no learned effort; search with list_size=..."),
                }
            }
        };
        let cuts: &[f32] = calib.as_ref().map(|c| c.table.cuts.as_slice()).unwrap_or(&[]);
        let nq = q.len() / d;
        let out_len = nq.checked_mul(k).ok_or_else(|| Error("nq * k overflows output size".into()))?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(out_len).map_err(|_| Error("search output ids allocation too large".into()))?;
        ids.resize(out_len, -1);
        let mut dists = Vec::new();
        dists.try_reserve_exact(out_len).map_err(|_| Error("search output dists allocation too large".into()))?;
        dists.resize(out_len, f32::INFINITY);
        let mut checks = Vec::new();
        checks.try_reserve_exact(nq).map_err(|_| Error("search output checks allocation too large".into()))?;
        checks.resize(nq, 0);
        let mut out = SearchOut { k, ids, dists, checks };
        // If every item has been deleted, return empty (-1 / inf) immediately without walking a dead start or poisoning audit.
        if self.slot_of.is_empty() {
            if self.s.track_usage && !quiet {
                let mut m = self.monitor();
                m.usage.calls = m.usage.calls.saturating_add(1);
                m.usage.questions = m.usage.questions.saturating_add(nq as u64);
                if matches!(effort, Effort::List(_)) {
                    m.usage.fixed = m.usage.fixed.saturating_add(nq as u64);
                }
            }
            return Ok(out);
        }
        let cos = self.metric == Metric::Cos;
        let l2 = self.metric == Metric::L2;
        let track = self.s.track_usage && !quiet;
        let one = |i: usize, oi: &mut [i64], od: &mut [f32], oc: &mut u64, t: &mut Usage, l2g: &mut L2GapAcc| {
            WORK.with(|w| {
                let t0 = track.then(Instant::now);
                let mut w = w.borrow_mut();
                let (s, qb) = &mut *w;
                let qrow: &[f32] = if cos {
                    qb.clear();
                    qb.extend_from_slice(&q[i * d..(i + 1) * d]);
                    normalize(qb);
                    qb.as_slice()
                } else {
                    &q[i * d..(i + 1) * d]
                };
                let plan = match effort {
                    Effort::List(l) => Plan::Fixed(l.min(self.n_used.saturating_mul(2).max(1)).max(k)),
                    Effort::Target(_) => Plan::Learned { cuts, table: &table, lmax },
                };
                let r = self.search_one(qrow, k, &plan, s, oi, od);
                if let Some(t0) = t0 {
                    let gap = if r.n > 0 {
                        if l2 {
                            let g64 = if od[0].is_finite() && od[0] >= f32::MIN_POSITIVE {
                                od[0] as f64
                            } else {
                                l2sq_f64(qrow, self.store.row(oi[0] as usize))
                            };
                            if let Some(b) = crate::usage::l2_gap_bucket(g64) {
                                l2g.add(b);
                            }
                            // Leave legacy angular `Usage::gap` empty on L2 so old v2 rollback readers never
                            // divide squared L2 distances by an angular baseline.
                            None
                        } else {
                            Some(self.angle_gap(qrow, oi[0] as usize, od[0]))
                        }
                    } else {
                        None
                    };
                    let bin = matches!(effort, Effort::Target(_)).then(|| effort::bin_of(cuts, r.z));
                    t.question(r.checks, r.rechecks, t0.elapsed().as_nanos() as u64, bin, gap);
                }
                for v in oi[..r.n].iter_mut() {
                    *v = self.ext[*v as usize] as i64;
                }
                *oc = r.checks;
            })
        };
        // each part of the batch adds up its own tally; the index's is locked once per call
        let (mut tally, tally_l2) = if parallel {
            out.ids
                .par_chunks_mut(k)
                .zip(out.dists.par_chunks_mut(k))
                .zip(out.checks.par_iter_mut())
                .enumerate()
                .fold(
                    || (Usage::default(), L2GapAcc::Empty),
                    |(mut t, mut l2g), (i, ((oi, od), oc))| {
                        one(i, oi, od, oc, &mut t, &mut l2g);
                        (t, l2g)
                    },
                )
                .reduce(
                    || (Usage::default(), L2GapAcc::Empty),
                    |(mut a, mut al), (b, bl)| {
                        a.merge(&b);
                        al.merge(bl);
                        (a, al)
                    },
                )
        } else {
            let (mut t, mut l2g) = (Usage::default(), L2GapAcc::Empty);
            for (i, ((oi, od), oc)) in out.ids.chunks_mut(k).zip(out.dists.chunks_mut(k)).zip(out.checks.iter_mut()).enumerate() {
                one(i, oi, od, oc, &mut t, &mut l2g);
            }
            (t, l2g)
        };
        let budget = if quiet { 0.0 } else { self.s.audit_budget };
        if track || budget > 0.0 {
            let mut m = self.monitor();
            if track {
                tally.calls = 1;
                m.usage.merge(&tally);
                tally_l2.merge_into(&mut m.l2_gap);
            }
            if budget > 0.0 {
                let checks: u64 = out.checks.iter().sum();
                let question = |j: usize| {
                    let mut v = q[j * d..(j + 1) * d].to_vec();
                    if cos {
                        normalize(&mut v);
                    }
                    v
                };
                m.spot.offer(budget, checks, self.slot_of.len(), d, k, effort, nq, self.generation, table_epoch, question, &out.ids);
            }
        }
        Ok(out)
    }

    /// Filtered search constrained to external IDs in `allow`, in parallel across queries.
    ///
    /// Uses exact brute-force (`FilterStrategy::Exact`, recall = 1.0) when the allowed live subset is small,
    /// and a traverse-all / collect-allowed Vamana graph walk (`FilterStrategy::GraphWalk`) otherwise.
    /// Takes an explicit `list_size` (never `Effort::Target`, because learned effort is calibrated on
    /// unfiltered queries) and is excluded from `audit()` and OOD `usage()` telemetry.
    pub fn search_filtered(&self, q: &[f32], k: usize, list_size: usize, allow: &[u64]) -> Result<FilteredSearchOut> {
        self.search_filtered_inner(q, k, list_size, allow, true)
    }

    /// Same as [`Index::search_filtered`], running on the calling thread without Rayon fan-out.
    pub fn search_filtered_here(&self, q: &[f32], k: usize, list_size: usize, allow: &[u64]) -> Result<FilteredSearchOut> {
        self.search_filtered_inner(q, k, list_size, allow, false)
    }

    fn search_filtered_inner(
        &self,
        q: &[f32],
        k: usize,
        list_size: usize,
        allow: &[u64],
        parallel: bool,
    ) -> Result<FilteredSearchOut> {
        let d = self.dim;
        if k == 0 || k > 100_000 {
            return err("k must be in 1..=100000");
        }
        if list_size == 0 {
            return err("list_size must be at least 1");
        }
        if !q.len().is_multiple_of(d) {
            return err("questions are not whole rows");
        }
        check_finite(q, "the questions")?;
        if self.n_used == 0 {
            return err("the index is empty; build it first");
        }
        let nq = q.len() / d;
        let out_len = nq.checked_mul(k).ok_or_else(|| Error("nq * k overflows output size".into()))?;
        let mut ids = Vec::new();
        ids.try_reserve_exact(out_len).map_err(|_| Error("search output ids allocation too large".into()))?;
        ids.resize(out_len, -1);
        let mut dists = Vec::new();
        dists.try_reserve_exact(out_len).map_err(|_| Error("search output dists allocation too large".into()))?;
        dists.resize(out_len, f32::INFINITY);
        let mut checks = Vec::new();
        checks.try_reserve_exact(nq).map_err(|_| Error("search output checks allocation too large".into()))?;
        checks.resize(nq, 0);
        let mut out = SearchOut { k, ids, dists, checks };

        let live = self.slot_of.len();
        if live == 0 || allow.is_empty() {
            return Ok(FilteredSearchOut {
                out,
                strategy: FilterStrategy::Exact,
                allowed_live: 0,
                selectivity: 0.0,
                rescued_queries: 0,
            });
        }

        let logical_l = list_size.min(self.n_used.saturating_mul(2).max(1)).max(k);
        let exact_cap = if self.store.is_mapped() { 1024usize } else { 16_384usize };
        let should_exact = |m: usize| -> bool {
            if m == 0 || m <= k {
                return true;
            }
            if self.store.is_mapped() {
                m <= 64 || (m.saturating_mul(100) <= live && m <= exact_cap)
            } else {
                let work_cap = if self.codes.is_none() {
                    logical_l.saturating_mul(self.s.r.max(8))
                } else {
                    logical_l.saturating_mul(self.s.r.max(8)) / 4
                };
                m <= 256
                    || (m.saturating_mul(50) <= live && m <= exact_cap)
                    || (m <= work_cap.min(exact_cap) && m.saturating_mul(5) <= live)
            }
        };

        enum ResolvedAllow {
            Exact(Vec<u32>),
            Walk(SlotMask),
        }

        let (resolved, allowed_live) = if allow.len() <= exact_cap {
            let mut slots = Vec::with_capacity(allow.len().min(live));
            for &id in allow {
                if let Some(&slot) = self.slot_of.get(&id) {
                    slots.push(slot);
                }
            }
            slots.sort_unstable();
            slots.dedup();
            let m = slots.len();
            if should_exact(m) {
                (ResolvedAllow::Exact(slots), m)
            } else {
                let mut mask = SlotMask::try_new(self.n_used)
                    .ok_or_else(|| Error("filtered search slot bitset allocation too large".into()))?;
                for &s in &slots {
                    mask.insert(s);
                }
                (ResolvedAllow::Walk(mask), m)
            }
        } else {
            let mut mask = SlotMask::try_new(self.n_used)
                .ok_or_else(|| Error("filtered search slot bitset allocation too large".into()))?;
            let mut m = 0usize;
            for &id in allow {
                if let Some(&slot) = self.slot_of.get(&id) {
                    if mask.insert(slot) {
                        m += 1;
                    }
                }
            }
            if should_exact(m) {
                let slots: Vec<u32> = mask.iter_slots().collect();
                (ResolvedAllow::Exact(slots), m)
            } else {
                (ResolvedAllow::Walk(mask), m)
            }
        };

        let selectivity = allowed_live as f64 / live as f64;
        let strategy = match &resolved {
            ResolvedAllow::Exact(_) => FilterStrategy::Exact,
            ResolvedAllow::Walk(_) => FilterStrategy::GraphWalk,
        };
        if allowed_live == 0 || nq == 0 {
            return Ok(FilteredSearchOut { out, strategy, allowed_live, selectivity, rescued_queries: 0 });
        }

        let cos = self.metric == Metric::Cos;
        let rescued_count = AtomicUsize::new(0);
        let one = |i: usize, oi: &mut [i64], od: &mut [f32], oc: &mut u64| {
            WORK.with(|w| {
                let mut w = w.borrow_mut();
                let (s, qb) = &mut *w;
                let qrow: &[f32] = if cos {
                    qb.clear();
                    qb.extend_from_slice(&q[i * d..(i + 1) * d]);
                    normalize(qb);
                    qb.as_slice()
                } else {
                    &q[i * d..(i + 1) * d]
                };
                match &resolved {
                    ResolvedAllow::Exact(slots) => {
                        *oc = self.exact_filtered_slots(qrow, k, slots, oi, od);
                    }
                    ResolvedAllow::Walk(mask) => {
                        let (chk, rescued) = self.walk_filtered_one(qrow, k, logical_l, allowed_live, mask, s, oi, od);
                        *oc = chk;
                        if rescued {
                            rescued_count.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                }
            });
        };

        if parallel && nq > 1 {
            out.ids
                .par_chunks_mut(k)
                .zip(out.dists.par_chunks_mut(k))
                .zip(out.checks.par_iter_mut())
                .enumerate()
                .for_each(|(i, ((oi, od), oc))| one(i, oi, od, oc));
        } else {
            for (i, ((oi, od), oc)) in out.ids.chunks_mut(k).zip(out.dists.chunks_mut(k)).zip(out.checks.iter_mut()).enumerate() {
                one(i, oi, od, oc);
            }
        }

        Ok(FilteredSearchOut {
            out,
            strategy,
            allowed_live,
            selectivity,
            rescued_queries: rescued_count.load(Ordering::Relaxed),
        })
    }

    /// Exact brute-force top-`k` over sorted ascending `slots` using batched SSD/RAM prefetching,
    /// 4-at-a-time distance scoring, and a bounded `O(k)` max-heap.
    fn exact_filtered_slots(&self, qrow: &[f32], k: usize, slots: &[u32], oi: &mut [i64], od: &mut [f32]) -> u64 {
        let take = k.min(slots.len());
        if take == 0 {
            return 0;
        }
        let mut heap = std::collections::BinaryHeap::<u64>::with_capacity(take.saturating_add(1));
        let mut push = |d: f32, slot: u32| {
            let key = pack_dist_key(d, slot);
            if heap.len() < take {
                heap.push(key);
            } else if let Some(mut worst) = heap.peek_mut() {
                if key < *worst {
                    *worst = key;
                }
            }
        };
        let mapped = self.store.is_mapped();
        let ssd_batch = crate::prefetch::rerank_prefetch_cap().max(64);
        if mapped {
            for block in slots.chunks(ssd_batch) {
                self.store.prefetch_rows(block);
                let (quads, rem) = block.as_chunks::<4>();
                for c in quads {
                    let rows = c.map(|u| self.store.row(u as usize));
                    let ds = self.metric.distance_n(qrow, rows);
                    for j in 0..4 {
                        push(ds[j], c[j]);
                    }
                }
                for &u in rem {
                    push(self.metric.distance(qrow, self.store.row(u as usize)), u);
                }
            }
        } else {
            let (quads, rem) = slots.as_chunks::<4>();
            for (qi, c) in quads.iter().enumerate() {
                if let Some(ahead) = quads.get(qi + 2) {
                    for &u in ahead {
                        let r = self.store.row(u as usize);
                        prefetch_bytes(r.as_ptr() as *const u8, r.len() * 4);
                    }
                }
                let rows = c.map(|u| self.store.row(u as usize));
                let ds = self.metric.distance_n(qrow, rows);
                for j in 0..4 {
                    push(ds[j], c[j]);
                }
            }
            for &u in rem {
                push(self.metric.distance(qrow, self.store.row(u as usize)), u);
            }
        }
        let mut best = heap.into_vec();
        best.sort_unstable();
        for (j, &key) in best.iter().enumerate() {
            let (d, slot) = unpack_dist_key(key);
            oi[j] = self.ext[slot as usize] as i64;
            od[j] = d;
        }
        slots.len() as u64
    }

    /// Exact fallback scanning set bits of `mask` in ascending slot order using batched prefetching
    /// and a bounded `O(k)` heap (avoids materializing a full `Vec<u32>` of all allowed slots).
    fn exact_filtered_mask(&self, qrow: &[f32], k: usize, allowed_live: usize, mask: &SlotMask, oi: &mut [i64], od: &mut [f32]) -> u64 {
        let take = k.min(allowed_live);
        if take == 0 {
            return 0;
        }
        let mut heap = std::collections::BinaryHeap::<u64>::with_capacity(take.saturating_add(1));
        let mut push = |d: f32, slot: u32| {
            let key = pack_dist_key(d, slot);
            if heap.len() < take {
                heap.push(key);
            } else if let Some(mut worst) = heap.peek_mut() {
                if key < *worst {
                    *worst = key;
                }
            }
        };
        let mapped = self.store.is_mapped();
        let mut batch = [0u32; 64];
        let mut bn = 0usize;
        let mut count = 0u64;
        let mut score_batch = |b: &[u32]| {
            if mapped {
                self.store.prefetch_rows(b);
            }
            let (quads, rem) = b.as_chunks::<4>();
            for (qi, c) in quads.iter().enumerate() {
                if !mapped {
                    if let Some(ahead) = quads.get(qi + 2) {
                        for &u in ahead {
                            let r = self.store.row(u as usize);
                            prefetch_bytes(r.as_ptr() as *const u8, r.len() * 4);
                        }
                    }
                }
                let rows = c.map(|u| self.store.row(u as usize));
                let ds = self.metric.distance_n(qrow, rows);
                for j in 0..4 {
                    push(ds[j], c[j]);
                }
            }
            for &u in rem {
                push(self.metric.distance(qrow, self.store.row(u as usize)), u);
            }
            count += b.len() as u64;
        };
        for slot in mask.iter_slots() {
            batch[bn] = slot;
            bn += 1;
            if bn == batch.len() {
                score_batch(&batch);
                bn = 0;
            }
        }
        if bn > 0 {
            score_batch(&batch[..bn]);
        }
        let mut best = heap.into_vec();
        best.sort_unstable();
        for (j, &key) in best.iter().enumerate() {
            let (d, slot) = unpack_dist_key(key);
            oi[j] = self.ext[slot as usize] as i64;
            od[j] = d;
        }
        count
    }

    /// Filtered graph walk for one already-scaled query; falls back to exact mask scan if the walk underfills
    /// `< min(k, allowed_live)`. Returns `(checks, rescued)`.
    #[allow(clippy::too_many_arguments)]
    fn walk_filtered_one(
        &self,
        qrow: &[f32],
        k: usize,
        logical_l: usize,
        allowed_live: usize,
        mask: &SlotMask,
        s: &mut Scratch,
        oi: &mut [i64],
        od: &mut [f32],
    ) -> (u64, bool) {
        let max_list = self.graph.capacity().max(1);
        let nav_limit = logical_l.min(max_list).saturating_add(1);
        let eff_rr = if self.codes.is_some() {
            effective_rerank(self.s.rerank, k, logical_l)
        } else {
            k
        };
        let collect_cap = eff_rr.max(k).min(allowed_live).max(1);
        let all_live = self.slot_of.len() == self.n_used;
        let want = k.min(allowed_live);

        let (checks, found, rescued) = match &self.codes {
            Some(c) => {
                let Scratch { list, filtered, visited, prep, rerank, .. } = s;
                visited.begin(self.graph.capacity());
                c.prepare_search(qrow, prep);
                let mut sc = CodeScore { codes: c, prep: &*prep };
                let walk_checks = if all_live {
                    walk_filtered::<_, false>(&self.graph, self.start, filtered, list, visited, mask, &mut sc, nav_limit, collect_cap)
                } else {
                    walk_filtered::<_, true>(&self.graph, self.start, filtered, list, visited, mask, &mut sc, nav_limit, collect_cap)
                };
                if list.size < want {
                    list.shrink_if_large();
                    let exact_checks = self.exact_filtered_mask(qrow, k, allowed_live, mask, oi, od);
                    return (walk_checks.saturating_add(exact_checks), true);
                }
                let mut full = FullScore { metric: self.metric, q: qrow, store: &self.store };
                let (n, rc) = finish_rerank(
                    &self.graph,
                    true, // every slot in `list` is already verified alive & in `mask`
                    list,
                    k,
                    eff_rr,
                    &mut full,
                    rerank,
                    oi,
                    od,
                    |slots| self.prefetch_rerank(slots),
                );
                list.shrink_if_large();
                (walk_checks.saturating_add(rc), n, false)
            }
            None => {
                let Scratch { list, filtered, visited, .. } = s;
                visited.begin(self.graph.capacity());
                let mut sc = FullScore { metric: self.metric, q: qrow, store: &self.store };
                let walk_checks = if all_live {
                    walk_filtered::<_, false>(&self.graph, self.start, filtered, list, visited, mask, &mut sc, nav_limit, collect_cap)
                } else {
                    walk_filtered::<_, true>(&self.graph, self.start, filtered, list, visited, mask, &mut sc, nav_limit, collect_cap)
                };
                if list.size < want {
                    list.shrink_if_large();
                    let exact_checks = self.exact_filtered_mask(qrow, k, allowed_live, mask, oi, od);
                    return (walk_checks.saturating_add(exact_checks), true);
                }
                let n = finish_plain(&self.graph, list, k, oi, od);
                list.shrink_if_large();
                (walk_checks, n, false)
            }
        };
        for v in oi[..found].iter_mut() {
            *v = self.ext[*v as usize] as i64;
        }
        // Zero-chance guard: if finish returned fewer than `want`, rescue with exact mask scan.
        if found < want {
            return (checks.saturating_add(self.exact_filtered_mask(qrow, k, allowed_live, mask, oi, od)), true);
        }
        (checks, rescued)
    }

    /// Metric-aligned distance from a query to its top-1 item for online OOD shift tracking:
    /// `Cos` and `Ip` use cosine angle `1 - cos`; `L2` uses squared L2 distance (matching `1 - cos`
    /// scaling on unit vectors so the shared `ood_ratio = 1.5` threshold is unit-consistent).
    fn angle_gap(&self, q: &[f32], slot: usize, dist: f32) -> f32 {
        match self.metric {
            Metric::Cos => dist, // both scaled to length 1: the distance is already 1 - cosine
            Metric::L2 => dist.max(0.0),
            Metric::Ip => {
                let x = self.store.row(slot);
                let qn2_32 = dot(q, q);
                let xn2_32 = dot(x, x);
                let fast_norms = qn2_32.is_finite() && qn2_32 >= f32::MIN_POSITIVE && xn2_32.is_finite() && xn2_32 >= f32::MIN_POSITIVE;
                let qn2 = if qn2_32.is_finite() && qn2_32 >= f32::MIN_POSITIVE {
                    qn2_32 as f64
                } else {
                    q.iter().map(|&v| (v as f64) * (v as f64)).sum()
                };
                let xn2 = if xn2_32.is_finite() && xn2_32 >= f32::MIN_POSITIVE {
                    xn2_32 as f64
                } else {
                    x.iter().map(|&v| (v as f64) * (v as f64)).sum()
                };
                let n = (qn2 * xn2).sqrt();
                if n > 0.0 && n.is_finite() {
                    let d64 = if fast_norms {
                        let d = dot(q, x);
                        if d.is_finite() {
                            d as f64
                        } else {
                            q.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>()
                        }
                    } else {
                        q.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>()
                    };
                    (1.0 - d64 / n) as f32
                } else {
                    1.0
                }
            }
        }
    }

    pub(crate) fn monitor(&self) -> std::sync::MutexGuard<'_, Monitor> {
        self.monitor.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Online usage counters recorded since build or the last reset.
    pub fn usage(&self) -> Usage {
        self.monitor().usage.clone()
    }

    /// Atomically publish a newly learned effort table and bump the table epoch under the monitor lock,
    /// matching `save()`'s lock order (`monitor` -> `effort`) so concurrent saves never tear table vs sums/epoch.
    pub(crate) fn publish_learned(&self, l: Option<Learned>) {
        let mut m = self.monitor();
        m.spot.bump_table_epoch();
        let epoch = m.spot.table_epoch;
        self.set_learned_at(l, epoch, self.generation);
    }

    /// Start the usage counters and the spot checks' counts again from zero (the checked questions are kept).
    pub fn reset_usage(&self) {
        let mut m = self.monitor();
        m.usage = Usage::default();
        m.l2_gap.clear();
        m.spot.reset();
    }

    /// Find the true answers of the questions the spot checks kept, by checking every item with the full
    /// numbers, and add them to the estimates (DESIGN.md section 14). Searches can run meanwhile.
    pub fn audit(&self) -> SpotReport {
        let mut pending = std::mem::take(&mut self.monitor().spot.pending);
        let before = pending.len();
        // Allow a small mutation drift (up to max(1, 0.1% of live items)) so streaming writes don't starve auditing,
        // while discarding severely stale samples and accounting for them in `dropped`.
        let max_drift = (self.slot_of.len() / 1000).max(1) as u64;
        pending.retain(|s| self.generation.saturating_sub(s.generation) <= max_drift);
        let stale = before - pending.len();
        if stale > 0 {
            let mut m = self.monitor();
            m.spot.dropped = m.spot.dropped.saturating_add(stale as u64);
        }
        if !pending.is_empty() {
            // items in memory order, so the reads stream; 8 questions share each pass over the items
            let alive: Vec<u32> = (0..self.n_used as u32).filter(|&u| self.graph.is_alive(u as usize)).collect();
            if alive.is_empty() {
                let mut m = self.monitor();
                m.spot.dropped = m.spot.dropped.saturating_add(pending.len() as u64);
                drop(m);
                return self.spot_report();
            }
            let done: Vec<Checked> = pending.par_chunks(8).flat_map_iter(|b| self.check_block(b, &alive)).collect();
            let mut m = self.monitor();
            m.spot.checks = m.spot.checks.saturating_add((done.len() * alive.len()) as u64);
            let mut accepted = 0u64;
            for c in done {
                if m.spot.add(c) {
                    accepted += 1;
                }
            }
            m.spot.since_learn = m.spot.since_learn.saturating_add(accepted);
            let due = self.s.relearn_every > 0 && m.spot.since_learn >= self.s.relearn_every && m.spot.target_missed();
            drop(m);
            if due {
                // report what the spot checks saw, before learning again starts the targets' counts afresh
                let mut r = self.spot_report();
                if self.relearn_effort().is_some() {
                    r.relearned = true;
                    return r;
                }
            }
        }
        self.spot_report()
    }

    /// What the spot checks have found so far, without checking the waiting questions.
    pub fn spot_report(&self) -> SpotReport {
        let m = self.monitor();
        SpotReport {
            estimates: m.spot.estimates(),
            pending: m.spot.pending.len(),
            dropped: m.spot.dropped,
            checks: m.spot.checks,
            search_checks: m.usage.checks,
            relearned: false,
        }
    }

    /// The queries spot-checked most recently, with their true answers' distances, newest last.
    pub fn checked_queries(&self) -> Vec<Checked> {
        self.checked_questions()
    }

    /// Alias of [`Index::checked_queries`] kept for backward compatibility.
    pub fn checked_questions(&self) -> Vec<Checked> {
        self.monitor().spot.window.iter().cloned().collect()
    }

    /// Spot checks for a few questions in one pass over the items: each question's true k-th and 10th distances
    /// among the alive items, and how many of the answers it got are within the k-th (ties count, as in the
    /// learned effort and the validation). Items are scored four at a time with the same arithmetic as one at a
    /// time, and each question keeps only its closest few distances.
    fn check_block(&self, block: &[Sample], alive: &[u32]) -> Vec<Checked> {
        let keep: Vec<usize> = block.iter().map(|s| s.k.max(10)).collect();
        let mut best: Vec<Vec<f32>> = keep.iter().map(|&n| Vec::with_capacity(n + 1)).collect();
        let add = |b: &mut Vec<f32>, n: usize, d: f32| {
            if b.len() == n && d >= b[n - 1] {
                return;
            }
            let at = b.partition_point(|&x| x <= d);
            b.insert(at, d);
            b.truncate(n);
        };
        let (quads, rem) = alive.as_chunks::<4>();
        for c in quads {
            let rows = c.map(|u| self.store.row(u as usize));
            for (i, s) in block.iter().enumerate() {
                for d in self.metric.distance_n(&s.q, rows) {
                    add(&mut best[i], keep[i], d);
                }
            }
        }
        for &u in rem {
            for (i, s) in block.iter().enumerate() {
                add(&mut best[i], keep[i], self.metric.distance(&s.q, self.store.row(u as usize)));
            }
        }
        let nth = |b: &[f32], n: usize| if b.is_empty() { f32::INFINITY } else { b[n.clamp(1, b.len()) - 1] };
        block
            .iter()
            .zip(&best)
            .map(|(s, b)| {
                let k_eff = s.k.min(alive.len());
                let (kth, tenth) = (nth(b, k_eff.max(1)), nth(b, 10));
                let mut seen: Vec<u32> = Vec::with_capacity(k_eff);
                let mut correct = 0u32;
                for &id in s.found.iter().take(s.k) {
                    let Some(&u) = (id >= 0).then(|| self.slot_of.get(&(id as u64))).flatten() else { continue };
                    if seen.contains(&u) {
                        continue;
                    }
                    seen.push(u);
                    if effort::within_tie(self.metric, self.metric.distance(&s.q, self.store.row(u as usize)), kth) {
                        correct += 1;
                    }
                }
                Checked {
                    q: s.q.clone(),
                    effort: s.effort,
                    k: k_eff.max(1),
                    correct,
                    kth,
                    tenth,
                    generation: s.generation,
                    table_epoch: s.table_epoch,
                }
            })
            .collect()
    }

    /// The usage counters with the numbers worth reading worked out.
    pub fn usage_report(&self) -> UsageReport {
        self.usage_report_with_gap(self.item_gap_f64())
    }

    /// Build a `UsageReport` using the supplied `f64` `item_gap` baseline (using scale-free `l2_gap` on `Metric::L2`).
    pub(crate) fn usage_report_with_gap(&self, item_gap: Option<f64>) -> UsageReport {
        let m = self.monitor();
        let gap_f32 = item_gap.and_then(|g| {
            let g32 = g as f32;
            (g32 > 0.0 && g32.is_finite()).then_some(g32)
        });
        let mut rep = m.usage.report(gap_f32);
        if self.metric == Metric::L2 {
            rep.unlike_items = match (crate::usage::l2_gap_median(&m.l2_gap), item_gap) {
                (Some(med), Some(g)) if g > 0.0 && g.is_finite() => Some(med / g),
                _ => None,
            };
        }
        rep
    }

    /// Cached `f64` item-gap baseline without triggering a scan (used by `diagnostics()` and `save()`).
    pub(crate) fn cached_item_gap_f64(&self) -> Option<f64> {
        self.cached_item_gap_entry().flatten()
    }

    /// Returns `Some(gap_opt)` if a fresh cached baseline exists (including a cached 0.0 for all-duplicate items
    /// at the exact current generation), or `None` if uncomputed or invalidated by mutations.
    fn cached_item_gap_entry(&self) -> Option<Option<f64>> {
        let guard = self.item_gap.lock().unwrap_or_else(|e| e.into_inner());
        let (g, gen) = (*guard)?;
        // Invalidate a cached 0.0 all-duplicate baseline immediately on any mutation so adding a distinct item refreshes it.
        if g == 0.0 && gen != self.generation {
            return None;
        }
        let stale_limit = (self.slot_of.len() / 10).max(64) as u64;
        if self.generation.saturating_sub(gen) > stale_limit {
            return None;
        }
        Some((g > 0.0 && g.is_finite()).then_some(g))
    }

    /// Internal `f64` nearest-distinct-neighbor baseline (preserves full squared-L2 dynamic range `1e-90..1e80`).
    fn item_gap_f64(&self) -> Option<f64> {
        if self.slot_of.len() < 2 {
            return None;
        }
        if let Some(cached) = self.cached_item_gap_entry() {
            return cached;
        }
        let alive: Vec<u32> = (0..self.n_used as u32).filter(|&u| self.graph.is_alive(u as usize)).collect();
        let g = qlinks::items_gap(&self.store, &alive, self.metric, 5).0;
        if g.is_finite() && g >= 0.0 {
            *self.item_gap.lock().unwrap_or_else(|e| e.into_inner()) = Some((g, self.generation));
            (g > 0.0).then_some(g)
        } else {
            None
        }
    }

    /// The items' own median nearest-distinct-neighbor distance (squared L2 for `Metric::L2`, cosine angle
    /// `1 - cos` for `Cos`/`Ip`); worked out on a sample of 256 items and refreshed if mutations invalidated it.
    pub fn item_gap(&self) -> Option<f32> {
        self.item_gap_f64().and_then(|g| {
            let g32 = g.min(f32::MAX as f64) as f32;
            (g32 > 0.0 && g32.is_finite()).then_some(g32)
        })
    }

    pub fn stats(&self) -> Stats {
        let n = self.n_used;
        let alive: Vec<usize> = (0..n).filter(|&u| self.graph.is_alive(u)).collect();
        let links: usize = alive.iter().map(|&u| self.graph.links(u).len()).sum();
        let indeg = self.graph.in_degrees(n);
        let no_in = alive.iter().filter(|&&u| indeg[u] == 0 && u as u32 != self.start).count();
        // reachable from the start
        let mut seen = vec![false; self.graph.capacity()];
        let mut stack = Vec::new();
        if !alive.is_empty()
            && (self.start as usize) < self.graph.capacity()
            && self.graph.is_alive(self.start as usize)
        {
            seen[self.start as usize] = true;
            stack.push(self.start);
        }
        while let Some(u) = stack.pop() {
            for &v in self.graph.links(u as usize) {
                if !seen[v as usize] && self.graph.is_alive(v as usize) {
                    seen[v as usize] = true;
                    stack.push(v);
                }
            }
        }
        Stats {
            items: alive.len(),
            start: self.start,
            build_checks: self.build_checks,
            change_checks: self.change_checks,
            mean_links: links as f64 / alive.len().max(1) as f64,
            no_links_in: no_in,
            unreachable: alive.iter().filter(|&&u| !seen[u]).count(),
            build_space: if self.uses_flipped() { "flipped" } else { "same" },
            ood_ratio: self.ood_ratio,
            question_links: self.train_q.is_some(),
            question_link_items: self.question_link_items,
            popular_items: self.graph.popular_item_count(),
            extra_links: self.graph.extra_link_count(),
        }
    }

    /// Exhaustive structural invariant check for unit and state-machine tests.
    #[cfg(test)]
    pub(crate) fn check_invariants(&self) {
        let cap = self.graph.capacity();
        assert!(self.n_used <= cap, "n_used {} > capacity {}", self.n_used, cap);
        assert_eq!(self.ext.len(), cap, "ext len mismatch");
        if let Store::Ram { data, dim } = &self.store {
            assert_eq!(*dim, self.dim);
            assert_eq!(data.len(), cap * self.dim, "ram store len mismatch");
        }
        if let Some(f) = &self.flipped {
            assert_eq!(f.len(), cap * self.dim, "flipped len mismatch");
        }
        if let Some(c) = &self.codes {
            assert_eq!(c.data.len(), cap * c.row_bytes(), "codes len mismatch");
        }
        if let Some(ex) = &self.graph.extra {
            assert_eq!(ex.at.len(), cap);
            assert_eq!(ex.n.len(), cap);
        }
        // Bijection: slot_of <-> ext <-> graph.alive
        let mut alive_count = 0usize;
        for u in 0..self.n_used {
            if self.graph.is_alive(u) {
                alive_count += 1;
                let id = self.ext[u];
                assert_ne!(id, NO_ID, "live slot {u} has NO_ID");
                assert_eq!(self.slot_of.get(&id), Some(&(u as u32)), "slot_of mismatch for id {id}");
                for &v in self.graph.links(u) {
                    assert!((v as usize) < self.n_used, "base edge {u}->{v} out of range {}", self.n_used);
                }
                for &v in self.graph.extra_links(u) {
                    assert!((v as usize) < self.n_used, "extra edge {u}->{v} out of range {}", self.n_used);
                }
            } else {
                assert_eq!(self.ext[u], NO_ID, "dead slot {u} retains id {}", self.ext[u]);
            }
        }
        assert_eq!(alive_count, self.slot_of.len(), "alive count vs slot_of len mismatch");
        if alive_count > 0 {
            assert!((self.start as usize) < self.n_used && self.graph.is_alive(self.start as usize), "start {} is dead", self.start);
        }
        // Free / pending_free disjointness and cleanliness
        let mut seen_dead = vec![false; self.n_used];
        let mut ready_set = vec![false; self.n_used];
        for &u in &self.free {
            let ui = u as usize;
            assert!(ui < self.n_used && !self.graph.is_alive(ui), "ready free slot {u} invalid or alive");
            assert!(!std::mem::replace(&mut seen_dead[ui], true), "duplicate free slot {u}");
            ready_set[ui] = true;
        }
        for &u in &self.pending_free {
            let ui = u as usize;
            assert!(ui < self.n_used && !self.graph.is_alive(ui), "pending_free slot {u} invalid or alive");
            assert!(!std::mem::replace(&mut seen_dead[ui], true), "duplicate pending_free slot {u}");
        }
        // Ready free slots must have ZERO live inbound base or extra links
        for u in 0..self.n_used {
            if self.graph.is_alive(u) {
                for &v in self.graph.links(u) {
                    assert!(!ready_set[v as usize], "live slot {u} still links to ready free slot {v}");
                }
                for &v in self.graph.extra_links(u) {
                    assert!(!ready_set[v as usize], "live slot {u} still extra-links to ready free slot {v}");
                }
            }
        }
    }
}

/// Zero-allocation accumulator for `Metric::L2` quarter-octave gap buckets during single-query or same-bucket search.
enum L2GapAcc {
    Empty,
    One(i16, u64),
    Many(BTreeMap<i16, u64>),
}

impl L2GapAcc {
    #[inline]
    fn add(&mut self, b: i16) {
        match self {
            L2GapAcc::Empty => *self = L2GapAcc::One(b, 1),
            L2GapAcc::One(prev, cnt) if *prev == b => *cnt = cnt.saturating_add(1),
            L2GapAcc::One(prev, cnt) => {
                let mut map = BTreeMap::new();
                map.insert(*prev, *cnt);
                map.insert(b, 1);
                *self = L2GapAcc::Many(map);
            }
            L2GapAcc::Many(map) => {
                let e = map.entry(b).or_insert(0);
                *e = e.saturating_add(1);
            }
        }
    }

    fn merge(&mut self, other: Self) {
        match other {
            L2GapAcc::Empty => {}
            L2GapAcc::One(b, c) => match self {
                L2GapAcc::Empty => *self = L2GapAcc::One(b, c),
                L2GapAcc::One(prev, cnt) if *prev == b => *cnt = cnt.saturating_add(c),
                L2GapAcc::One(prev, cnt) => {
                    let mut map = BTreeMap::new();
                    map.insert(*prev, *cnt);
                    map.insert(b, c);
                    *self = L2GapAcc::Many(map);
                }
                L2GapAcc::Many(map) => {
                    let e = map.entry(b).or_insert(0);
                    *e = e.saturating_add(c);
                }
            },
            L2GapAcc::Many(omap) => match self {
                L2GapAcc::Empty => *self = L2GapAcc::Many(omap),
                L2GapAcc::One(b, c) => {
                    let (prev, cnt) = (*b, *c);
                    let mut map = omap;
                    let e = map.entry(prev).or_insert(0);
                    *e = e.saturating_add(cnt);
                    *self = L2GapAcc::Many(map);
                }
                L2GapAcc::Many(map) => {
                    for (k, v) in omap {
                        let e = map.entry(k).or_insert(0);
                        *e = e.saturating_add(v);
                    }
                }
            },
        }
    }

    fn merge_into(self, dst: &mut BTreeMap<i16, u64>) {
        match self {
            L2GapAcc::Empty => {}
            L2GapAcc::One(b, c) => {
                let e = dst.entry(b).or_insert(0);
                *e = e.saturating_add(c);
            }
            L2GapAcc::Many(map) => {
                for (k, v) in map {
                    let e = dst.entry(k).or_insert(0);
                    *e = e.saturating_add(v);
                }
            }
        }
    }
}

/// Overflow/underflow-safe squared L2 distance computed in `f64`.
#[cold]
fn l2sq_f64(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| {
            let t = x as f64 - y as f64;
            t * t
        })
        .sum::<f64>()
        .max(0.0)
}

/// Randomized SipHash of a finite f32 vector (treating `-0.0` identically to `+0.0`).
fn canonical_row_hash(state: &std::collections::hash_map::RandomState, row: &[f32]) -> u64 {
    let mut h = state.build_hasher();
    for &v in row {
        let bits = if v == 0.0 { 0u32 } else { v.to_bits() };
        h.write_u32(bits);
    }
    h.finish()
}

/// Exact coordinate-wise bit equality treating `-0.0` as equal to `+0.0`.
pub(crate) fn rows_bit_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(&x, &y)| {
            let bx = if x == 0.0 { 0u32 } else { x.to_bits() };
            let by = if y == 0.0 { 0u32 } else { y.to_bits() };
            bx == by
        })
}

/// Attach directed edge `src -> dst` in `graph` without dropping any neighbor's in-degree to 0.
/// Returns `true` if `dst` is in `graph.links(src)` after the call.
fn attach_edge_indeg(graph: &mut Graph, indeg: &mut [u32], src: usize, dst: u32) -> bool {
    if dst == src as u32 || graph.slots == 0 {
        return false;
    }
    let deg = graph.deg[src] as usize;
    let base = src * graph.slots;
    if graph.nbrs[base..base + deg].contains(&dst) {
        return true;
    }
    if deg < graph.slots {
        graph.nbrs[base + deg] = dst;
        graph.deg[src] = (deg + 1) as u32;
        indeg[dst as usize] += 1;
        return true;
    }
    if let Some(pos) = (0..deg).rev().find(|&j| {
        let w = graph.nbrs[base + j] as usize;
        w < indeg.len() && indeg[w] >= 2
    }) {
        let old = graph.nbrs[base + pos] as usize;
        indeg[old] -= 1;
        graph.nbrs[base + pos] = dst;
        indeg[dst as usize] += 1;
        return true;
    }
    false
}

/// Returns whether `src` can accept directed edge `src -> dst` without evicting any BFS spanning-tree edge
/// (`tree_parent[w] == src`) or the protected `start -> ip_zero_target` anchor.
fn can_attach_protected(
    graph: &Graph,
    tree_parent: &[u32],
    start: u32,
    ip_zero_target: Option<u32>,
    src: usize,
    dst: u32,
) -> bool {
    if dst == src as u32 || graph.slots == 0 {
        return false;
    }
    let deg = graph.deg[src] as usize;
    let base = src * graph.slots;
    if deg < graph.slots || graph.nbrs[base..base + deg].contains(&dst) {
        return true;
    }
    let src32 = src as u32;
    (0..deg).any(|j| {
        let w = graph.nbrs[base + j];
        let wi = w as usize;
        let is_tree = wi < tree_parent.len() && tree_parent[wi] == src32;
        let is_ip_zero = src32 == start && ip_zero_target == Some(w);
        !is_tree && !is_ip_zero
    })
}

/// Attach directed edge `src -> dst` in `graph` while never evicting any BFS spanning-tree edge or
/// the protected `start -> ip_zero_target` anchor. Returns `true` if `dst` is in `graph.links(src)`.
fn attach_edge_protected(
    graph: &mut Graph,
    tree_parent: &[u32],
    start: u32,
    ip_zero_target: Option<u32>,
    src: usize,
    dst: u32,
) -> bool {
    if dst == src as u32 || graph.slots == 0 {
        return false;
    }
    let deg = graph.deg[src] as usize;
    let base = src * graph.slots;
    if graph.nbrs[base..base + deg].contains(&dst) {
        return true;
    }
    if deg < graph.slots {
        graph.nbrs[base + deg] = dst;
        graph.deg[src] = (deg + 1) as u32;
        return true;
    }
    let src32 = src as u32;
    if let Some(pos) = (0..deg).rev().find(|&j| {
        let w = graph.nbrs[base + j];
        let wi = w as usize;
        let is_tree = wi < tree_parent.len() && tree_parent[wi] == src32;
        let is_ip_zero = src32 == start && ip_zero_target == Some(w);
        !is_tree && !is_ip_zero
    }) {
        graph.nbrs[base + pos] = dst;
        return true;
    }
    false
}

/// Effective exact-rerank pool size for a query returning `k` results with logical beam width `l` and
/// configured `base_rr` (tuned at `k = 10`). Monotonically non-decreasing in `base_rr`, `k`, and `l`:
/// - `base_rr <= 1`: exact-scores only the returned `k` items (preserves explicit opt-out / raw-code tests).
/// - `base_rr >= 2`: scales with `k` beyond `10` up to `max(2*k, base_rr)` (keeping `k = 100` within the
///   256-row prefetch budget), and widens to `l / 2` on high-recall beams so small `rerank` never caps 99%+ recall.
#[inline]
pub(crate) fn effective_rerank(base_rr: usize, k: usize, l: usize) -> usize {
    if base_rr <= 1 {
        return k;
    }
    let k_rr = if k <= 10 {
        base_rr.max(k)
    } else {
        base_rr.saturating_mul(k).div_ceil(10).min(k.saturating_mul(2).max(base_rr)).max(k)
    };
    k_rr.max(l / 2)
}

/// Scale-relative exact-tie tolerance for `check_codec_fidelity` (invariant to rescaling `x -> c * x`).
#[inline]
fn scale_relative_tol(metric: Metric, tk: f64, qn2: f64) -> f64 {
    match metric {
        Metric::L2 => 1e-11 * tk.abs(),
        Metric::Cos => 1e-11 * tk.abs().max(1e-12),
        Metric::Ip => 1e-11 * tk.abs().max(1e-12 * qn2),
    }
}

/// Exact `f64` search-space distance used by the build-time quantization fidelity check.
fn exact_f64_dist(metric: Metric, q: &[f32], x: &[f32]) -> f64 {
    match metric {
        Metric::L2 => q
            .iter()
            .zip(x)
            .map(|(&a, &b)| {
                let d = a as f64 - b as f64;
                d * d
            })
            .sum(),
        Metric::Cos => 1.0 - q.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>(),
        Metric::Ip => -q.iter().zip(x).map(|(&a, &b)| a as f64 * b as f64).sum::<f64>(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        (0..n * d).map(|_| (r.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).collect()
    }

    /// The exact top 10 of each question by checking every item, as ids.
    fn exact_top10(x: &[f32], q: &[f32], d: usize, metric: Metric) -> Vec<Vec<u64>> {
        let (mut xs, mut qs) = (x.to_vec(), q.to_vec());
        if metric == Metric::Cos {
            xs.chunks_mut(d).for_each(normalize);
            qs.chunks_mut(d).for_each(normalize);
        }
        qs.chunks(d)
            .map(|qq| {
                let mut all: Vec<(f32, u64)> = xs.chunks(d).enumerate().map(|(i, r)| (metric.distance(qq, r), i as u64)).collect();
                all.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
                all.iter().take(10).map(|p| p.1).collect()
            })
            .collect()
    }

    #[test]
    fn finds_the_true_top_10() {
        // the default build without the settings trials (they only time choices), searched at the 95% target,
        // against the exact answers: recall@10 on new questions
        let (d, n) = (24, 20_000);
        let (x, tq, q) = (data(n, d, 11), data(2000, d, 12), data(200, d, 13));
        for metric in [Metric::Cos, Metric::Ip, Metric::L2] {
            let mut a = Index::new(d, metric, Settings { tune: Tune::Off, ..Settings::default() }).unwrap();
            a.build(&x, &(0..n as u64).collect::<Vec<_>>(), Some(&tq)).unwrap();
            let truth = exact_top10(&x, &q, d, metric);
            let out = a.search(&q, 10, Effort::Target(0.95)).unwrap();
            let found: usize = out
                .ids
                .chunks(10)
                .zip(&truth)
                .map(|(got, t)| got.iter().filter(|&&g| g >= 0 && t.contains(&(g as u64))).count())
                .sum();
            let recall = found as f64 / (10 * truth.len()) as f64;
            assert!(recall >= 0.90, "{metric:?}: recall@10 {recall:.3} at target 0.95");
        }
    }

    #[test]
    fn refuses_bad_input() {
        let (d, n) = (8, 500);
        let s = Settings { learned_effort: false, tune: Tune::Off, ..Settings::default() };
        let ids: Vec<u64> = (0..n as u64).collect();
        let mut a = Index::new(d, Metric::L2, s.clone()).unwrap();
        let mut order: Vec<u32> = (0..n as u32).collect();
        order[1] = 0; // row 0 twice, row 1 never
        assert!(a.build_in_order(&data(n, d, 1), &ids, None, Some(&order)).is_err());
        assert_eq!(a.n_used, 0, "a refused build leaves the index empty");
        a.build(&data(n, d, 1), &ids, None).unwrap();
        assert!(a.search(&data(1, d, 2), 0, Effort::List(50)).is_err(), "k = 0");
        assert!(a.search(&data(1, d, 2), 1, Effort::List(50)).is_ok());
    }

    #[test]
    fn reads_switches_as_words() {
        let mut s = Settings::default();
        for (v, want) in [("on", true), ("off", false), ("yes", true), ("no", false), ("True", true), ("0", false)] {
            s.set("renumber", v).unwrap();
            assert_eq!(s.renumber, want, "{v}");
        }
        assert!(s.set("learned_effort", "maybe").is_err());
    }

    #[test]
    fn progress_counts_every_linked_item() {
        let (d, n) = (8, 2000);
        let s = Settings { learned_effort: false, code_bits: 0, renumber: false, tune: Tune::Off, ..Settings::default() };
        let mut a = Index::new(d, Metric::L2, s).unwrap();
        a.build(&data(n, d, 4), &(0..n as u64).collect::<Vec<_>>(), None).unwrap();
        let p = a.progress.now();
        assert_eq!((p.step.as_str(), p.done, p.total), ("linking the items", n as u64 - 1, n as u64 - 1));
    }

    #[test]
    fn usage_counts_what_searches_returned() {
        let d = 16;
        let (x, tq, q) = (data(3000, d, 1), data(500, d, 2), data(70, d, 3));
        for metric in [Metric::Cos, Metric::Ip, Metric::L2] {
            let s = Settings { r: 12, l_build: 40, effort_questions: 400, ..Settings::default() };
            let mut a = Index::new(d, metric, s).unwrap();
            a.build(&x, &(0..3000u64).collect::<Vec<_>>(), Some(&tq)).unwrap();
            assert_eq!(a.usage(), Usage::default(), "the build's own searches are not counted");
            let r1 = a.search(&q, 10, Effort::Target(0.95)).unwrap(); // spread over the pool
            let r2 = a.search_here(&q[..d * 9], 10, Effort::List(80)).unwrap(); // one thread
            let u = a.usage();
            assert_eq!((u.calls, u.questions, u.fixed), (2, 79, 9));
            assert_eq!(u.checks, r1.checks.iter().chain(&r2.checks).sum::<u64>());
            // a list of 80 holds at least 50 to re-check; the learned effort's shorter lists may hold fewer
            assert!(u.rechecks > 9 * 50 && u.rechecks <= 79 * 50);
            assert_eq!(u.bins.iter().sum::<u64>(), 70);
            assert_eq!(u.time.iter().sum::<u64>(), 79);
            if metric != Metric::L2 {
                assert_eq!(u.gap.iter().sum::<u64>(), 79);
            } else {
                assert_eq!(u.gap.iter().sum::<u64>(), 0, "L2 stores squared-L2 gaps in l2_gap, not angular Usage::gap");
            }
            let r = a.usage_report();
            assert!(r.unlike_items.unwrap() > 0.0 && r.typical_ms.unwrap() > 0.0);
            a.reset_usage();
            assert_eq!(a.usage(), Usage::default());
            a.search_here(&q[..d * 9], 10, Effort::List(80)).unwrap();
            assert_eq!(a.usage().rechecks, 9 * 50, "a list of 80 re-checks its best 50");
            a.reset_usage();
            a.s.track_usage = false;
            a.search(&q, 10, Effort::List(30)).unwrap();
            assert_eq!(a.usage(), Usage::default(), "nothing is counted with track_usage off");
        }
    }

    #[test]
    fn audit_matches_a_brute_force_count() {
        let d = 16;
        let (x, tq, q) = (data(3000, d, 4), data(500, d, 5), data(60, d, 6));
        for metric in [Metric::Cos, Metric::Ip, Metric::L2] {
            // a budget this large keeps every question of every call
            let s = Settings { r: 8, l_build: 20, effort_questions: 400, audit_budget: 1e12, ..Settings::default() };
            let mut a = Index::new(d, metric, s).unwrap();
            a.build(&x, &(0..3000u64).collect::<Vec<_>>(), Some(&tq)).unwrap();
            let r = a.search(&q, 10, Effort::List(12)).unwrap();
            assert_eq!(a.spot_report().pending, 60);
            let rep = a.audit();
            assert_eq!(rep.pending, 0);
            assert_eq!(rep.checks, 60 * 3000);
            // the same count, done here by sorting every item's distance
            let mut want = 0usize;
            for i in 0..60 {
                let mut qi = q[i * d..(i + 1) * d].to_vec();
                if metric == Metric::Cos {
                    normalize(&mut qi);
                }
                let mut all: Vec<f32> = (0..3000).map(|u| metric.distance(&qi, a.store.row(u))).collect();
                all.sort_by(|a, b| a.total_cmp(b));
                let tenth = all[9];
                want += r.ids[i * 10..(i + 1) * 10]
                    .iter()
                    .filter(|&&id| id >= 0 && effort::within_tie(metric, metric.distance(&qi, a.store.row(a.slot_of[&(id as u64)] as usize)), tenth))
                    .count();
            }
            let e = &rep.estimates[0];
            assert_eq!((e.label.as_str(), e.questions), ("list 12", 60));
            assert!((e.accuracy - want as f64 / 600.0).abs() < 1e-12, "{metric:?}: {} vs {}", e.accuracy, want as f64 / 600.0);
            assert_eq!(a.checked_questions().len(), 60);
        }
        // the default budget: unbiased sampling keeps spot-check cost near 2% of search checks
        let mut b = Index::new(d, Metric::Cos, Settings { r: 8, l_build: 20, effort_questions: 400, ..Settings::default() }).unwrap();
        b.build(&x, &(0..3000u64).collect::<Vec<_>>(), Some(&tq)).unwrap();
        for _ in 0..200 {
            b.search(&q, 10, Effort::List(40)).unwrap();
        }
        let rep = b.audit();
        let share = rep.checks as f64 / rep.search_checks as f64;
        assert!(share <= 0.03 && share > 0.01, "spot checks used {share:.4} of the search checks");
    }

    #[test]
    fn effort_is_learned_again_from_checked_questions() {
        let d = 16;
        let (x, tq) = (data(4000, d, 7), data(1200, d, 8));
        let s = Settings { r: 10, l_build: 30, effort_questions: 600, audit_budget: 1e12, relearn_every: 0, ..Settings::default() };
        let a = {
            let mut a = Index::new(d, Metric::L2, s).unwrap();
            a.build(&x, &(0..4000u64).collect::<Vec<_>>(), Some(&tq)).unwrap();
            a
        };
        let before = a.calibrated().unwrap().table.clone();
        // too few checked questions: nothing changes
        a.search(&data(100, d, 9), 10, Effort::Target(0.95)).unwrap();
        a.audit();
        assert_eq!(a.relearn_effort(), None);
        assert_eq!(a.calibrated().unwrap().table, before);
        // enough: the table is learned from them, and the target's counts start again
        a.search(&data(500, d, 10), 10, Effort::Target(0.95)).unwrap();
        a.audit();
        assert_eq!(a.relearn_effort(), Some(600));
        let after = a.calibrated().unwrap().table.clone();
        assert_eq!(after.questions, 600);
        assert_ne!(after.cuts, before.cuts);
        assert!(a.spot_report().estimates.iter().all(|e| !e.label.starts_with("target")));
        assert_eq!(a.checked_questions().len(), 600, "the checked questions are kept");
    }

    #[test]
    fn effort_apart_keeps_the_tables_questions_away_from_question_links() {
        let d = 16;
        let (x, tq) = (data(3000, d, 11), data(1000, d, 12));
        let mut tables = Vec::new();
        for apart in [false, true] {
            let s = Settings { r: 10, l_build: 30, effort_questions: 300, question_links: Switch::On, effort_apart: apart, ..Settings::default() };
            let mut a = Index::new(d, Metric::Cos, s).unwrap();
            a.build(&x, &(0..3000u64).collect::<Vec<_>>(), Some(&tq)).unwrap();
            // the links keep the questions after the table's 300 when apart, all 1,000 otherwise
            assert_eq!(a.train_q.as_ref().unwrap().len() / d, if apart { 700 } else { 1000 });
            tables.push(a.calibrated().unwrap().table.questions);
        }
        assert_eq!(tables, vec![300, 300]);
    }

    #[test]
    fn popular_items_get_extra_links_that_survive_save_renumbering_and_deletes() {
        // best score, with questions leaning one way: a few long items are everyone's answers
        let d = 12;
        let n = 3000;
        let mut x = data(n, d, 21);
        for u in 0..40 {
            for j in 0..d {
                x[u * d + j] *= 6.0;
            }
        }
        let mut tq = data(1200, d, 22);
        for v in tq.iter_mut() {
            *v += 0.3;
        }
        let ids: Vec<u64> = (0..n as u64).collect();
        let base = Settings { r: 12, l_build: 40, effort_questions: 300, question_links: Switch::On, tune: Tune::Off, ..Settings::default() };
        let mut on = Index::new(d, Metric::Ip, Settings { popular_links: Switch::Auto, ..base.clone() }).unwrap();
        on.build(&x, &ids, Some(&tq)).unwrap();
        let st = on.stats();
        assert!(st.popular_items > 0 && st.popular_items < n / 4, "answers bunch up: {} popular items", st.popular_items);
        for u in 0..n {
            let ex = on.graph.extra_links(u);
            assert!(ex.len() <= POPULAR_MAX && ex.iter().all(|&v| (v as usize) < n && v as usize != u));
            assert!(ex.iter().all(|v| !on.graph.links(u).contains(v)), "extra links leave out the item's own links");
        }
        let mut off = Index::new(d, Metric::Ip, Settings { popular_links: Switch::Off, ..base.clone() }).unwrap();
        off.build(&x, &ids, Some(&tq)).unwrap();
        assert_eq!(off.stats().popular_items, 0);
        // items that do not bunch up get none
        let mut flat = Index::new(d, Metric::Cos, Settings { popular_links: Switch::Auto, ..base.clone() }).unwrap();
        flat.build(&data(n, d, 23), &ids, Some(&data(1200, d, 24))).unwrap();
        assert_eq!(flat.stats().popular_items, 0);
        // the same answers after save and load, and after renumbering (the slots differ, the answers do not)
        let q = data(60, d, 25);
        let before = on.search(&q, 10, Effort::List(30)).unwrap();
        let dir = std::env::temp_dir().join(format!("vindex-test-popular-{}", std::process::id()));
        on.save(&dir).unwrap();
        let back = Index::load(&dir, crate::persist::Numbers::Ram).unwrap();
        let after = back.search(&q, 10, Effort::List(30)).unwrap();
        assert_eq!((before.ids, before.dists, before.checks), (after.ids, after.dists, after.checks));
        assert_eq!(back.stats().popular_items, st.popular_items);
        std::fs::remove_dir_all(&dir).ok();
        let mut plain = Index::new(d, Metric::Ip, Settings { renumber: false, ..base.clone() }).unwrap();
        plain.build(&x, &ids, Some(&tq)).unwrap();
        let p = plain.search(&q, 10, Effort::List(30)).unwrap();
        let r = on.search(&q, 10, Effort::List(30)).unwrap();
        assert_eq!((p.ids, p.dists, p.checks), (r.ids, r.dists, r.checks));
        // deletes: once freed slots are recycled, no extra link leads to a deleted item, and a reused slot has none
        for id in 0..200u64 {
            on.delete(id).unwrap();
        }
        on.s.cleanup_batch = 1;
        on.add(1_000_000, &x[..d]).unwrap();
        for u in 0..on.n_used {
            assert!(on.graph.extra_links(u).iter().all(|&v| on.graph.is_alive(v as usize)));
        }
        let u = on.slot_of[&1_000_000] as usize;
        assert!(on.graph.extra_links(u).is_empty());
    }

    #[test]
    fn sq8_f32_l2_overflow_public_search_returns_exact_winner() {
        let scale = 2.0f32.powi(58);
        let base = [0.0f32, 127.0 * scale, 255.0 * scale];
        let perms = [[0, 1, 2], [0, 2, 1], [1, 0, 2], [1, 2, 0], [2, 0, 1], [2, 1, 0]];
        for perm in perms {
            let x: Vec<f32> = perm.iter().map(|&i| base[i]).collect();
            let ids: Vec<u64> = perm.iter().map(|&i| i as u64).collect();
            let s = Settings {
                r: 2,
                l_build: 10,
                code_bits: 8,
                question_bits: 32,
                rerank: 1,
                learned_effort: false,
                tune: Tune::Off,
                ..Settings::default()
            };
            let mut idx = Index::new(1, Metric::L2, s).unwrap();
            idx.build(&x, &ids, None).unwrap();
            let out = idx.search(&[127.0 * scale], 1, Effort::List(10)).unwrap();
            assert_eq!(out.ids, vec![1], "wrong winner for perm {perm:?}: {out:?}");
            assert_eq!(out.dists[0], 0.0, "wrong distance for perm {perm:?}: {out:?}");
        }
    }

    #[test]
    fn non_k10_target_miss_does_not_trigger_k10_auto_relearn() {
        let mut s = SpotChecks::default();
        for _ in 0..20 {
            s.add(Checked {
                q: vec![0.0],
                effort: Effort::Target(0.95),
                k: 25,
                correct: 0,
                kth: 1.0,
                tenth: 1.0,
                generation: 0,
                table_epoch: 0,
            });
        }
        assert!(!s.target_missed(), "k!=10 target miss must not trigger k=10 auto-relearn");
    }

    #[test]
    fn effective_rerank_is_monotonic_and_breaks_99pct_ceiling() {
        // Monotonicity + explicit <=1 opt-out preservation.
        for k in [1usize, 10, 50, 100] {
            assert_eq!(effective_rerank(0, k, 400), k);
            assert_eq!(effective_rerank(1, k, 400), k);
            assert_eq!(effective_rerank(50, 10, 100), 50);
            assert_eq!(effective_rerank(50, 10, 400), 200);
            assert_eq!(effective_rerank(15, 10, 400), 200);
            assert_eq!(effective_rerank(15, 100, 100), 150);
            assert_eq!(effective_rerank(50, 100, 100), 200);
            assert_eq!(effective_rerank(200, 100, 100), 200);
            for rr in [0usize, 1, 2, 15, 50, 200] {
                assert!(effective_rerank(rr, k, 100) <= effective_rerank(rr, k, 400));
                assert!(effective_rerank(rr, k, 400) <= effective_rerank(rr + 1, k, 400));
            }
        }

        // Real index with 4-bit codes + small rerank=15 must break the 99% recall ceiling cleanly.
        let (n, d) = (1500, 32);
        let x = data(n, d, 811);
        let tq = data(300, d, 812);
        let q = data(120, d, 813);
        let s = Settings {
            r: 24,
            l_build: 64,
            code_bits: 4,
            question_bits: 16,
            rerank: 15,
            tune: Tune::Off,
            question_links: Switch::Off,
            effort_questions: 300,
            ..Settings::default()
        };
        let mut idx = Index::new(d, Metric::Cos, s).unwrap();
        idx.build_auto_ids(&x, Some(&tq)).unwrap();

        let exact_recall = |out: &SearchOut, k: usize| -> f64 {
            let mut hits = 0usize;
            for (qi, qrow) in q.chunks_exact(d).enumerate() {
                let mut qn = qrow.to_vec();
                normalize(&mut qn);
                let mut dists: Vec<f32> = x
                    .chunks_exact(d)
                    .map(|row| {
                        let mut rn = row.to_vec();
                        normalize(&mut rn);
                        Metric::Cos.distance(&qn, &rn)
                    })
                    .collect();
                let kth = *dists.select_nth_unstable_by(k - 1, |a, b| a.total_cmp(b)).1;
                hits += out.dists[qi * k..(qi + 1) * k]
                    .iter()
                    .filter(|&&dd| effort::within_tie(Metric::Cos, dd, kth))
                    .count()
                    .min(k);
            }
            hits as f64 / ((q.len() / d) * k) as f64
        };

        // High target (0.99) with rerank=15 + 4-bit codes must achieve >= 0.975 recall@10.
        let out99 = idx.search(&q, 10, Effort::Target(0.99)).unwrap();
        let rec99 = exact_recall(&out99, 10);
        assert!(rec99 >= 0.975, "4-bit rerank=15 target=0.99 recall@10 stuck at {rec99:.4}");

        // k-aware calibration: k=1, k=10, k=50, k=100 all hit their targets; k=101 rejected cleanly.
        let out1 = idx.search(&q, 1, Effort::Target(0.95)).unwrap();
        assert!(exact_recall(&out1, 1) >= 0.90);
        let out100 = idx.search(&q, 100, Effort::Target(0.95)).unwrap();
        let rec100 = exact_recall(&out100, 100);
        assert!(rec100 >= 0.92, "k=100 target=0.95 recall@100 too low: {rec100:.4}");
        assert!(idx.search(&q, 101, Effort::Target(0.95)).is_err());
        assert!(idx.effort_table_for_k(0.95, 101).is_err());

        // effort_k.bin round-trips identically through save/load.
        let (t1_a, _) = idx.effort_table_for_k(0.95, 1).unwrap();
        let (t100_a, _) = idx.effort_table_for_k(0.95, 100).unwrap();
        let dir = std::env::temp_dir().join(format!("vindex-k-effort-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        idx.save(&dir).unwrap();
        let loaded = Index::load(&dir, crate::persist::Numbers::Ram).unwrap();
        assert_eq!(loaded.effort_table_for_k(0.95, 1).unwrap().0, t1_a);
        assert_eq!(loaded.effort_table_for_k(0.95, 100).unwrap().0, t100_a);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pr18_round1_regressions_low_rerank_k1_capacity_invariance_and_exhaustive_rerank() {
        // 1. Codex P0 #1: rerank=2 (< 10) must calibrate k=1 separately so k=1 search hits its target (no k=10 mismatch).
        let x = data(400, 32, 911);
        let tq = data(120, 32, 912);
        let s_low_rr = Settings {
            r: 16,
            l_build: 48,
            code_bits: 4,
            question_bits: 16,
            rerank: 2,
            tune: Tune::Off,
            question_links: Switch::Off,
            effort_questions: 120,
            ..Settings::default()
        };
        let mut idx = Index::new(32, Metric::Cos, s_low_rr).unwrap();
        idx.build_auto_ids(&x, Some(&tq)).unwrap();
        let cal = idx.calibrated().unwrap();
        assert_eq!(cal.table.k1.as_ref().unwrap().k, 1);
        // k=1 checks at L=10 must be strictly lower than k=10 checks at L=10 because rerank pools differ (5 vs 10).
        let k1_chk: f64 = cal.table.k1.as_ref().unwrap().checks[..effort::N_BINS].iter().sum();
        let k10_chk: f64 = cal.table.checks[..effort::N_BINS].iter().sum();
        assert!(k1_chk < k10_chk, "expected k=1 to run separately when rerank<10 ({k1_chk} vs {k10_chk})");

        // 2. Codex P0 #2: save/load with differing backing capacity must produce BIT-FOR-BIT identical answers.
        let x110 = data(110, 16, 913);
        let q110 = data(20, 16, 914);
        let s_cap = Settings {
            r: 12,
            l_build: 32,
            code_bits: 4,
            question_bits: 16,
            rerank: 15,
            spare: 0.2,
            tune: Tune::Off,
            question_links: Switch::Off,
            learned_effort: false,
            ..Settings::default()
        };
        let mut a = Index::new(16, Metric::Cos, s_cap).unwrap();
        a.build_auto_ids(&x110, None).unwrap();
        // Force a larger backing capacity via add/delete without changing live vectors (mimics grown graph).
        a.add_batch(&(1000..1040).collect::<Vec<_>>(), &data(40, 16, 915)).unwrap();
        a.delete_batch(&(1000..1040).collect::<Vec<_>>()).unwrap();
        let dir = std::env::temp_dir().join(format!("vindex-cap-inv-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        a.save(&dir).unwrap();
        let b = Index::load(&dir, crate::persist::Numbers::Ram).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        let out_a = a.search(&q110, 10, Effort::List(150)).unwrap();
        let out_b = b.search(&q110, 10, Effort::List(150)).unwrap();
        assert_eq!(out_a.ids, out_b.ids, "save/load must not change answers across capacity changes");
        assert_eq!(out_a.dists, out_b.dists);

        // 3. Codex P1 #3: 100-item 4-bit IP with rr=15 must continue calibration past L=100 until rerank is exhaustive (L=200).
        let n_ip = 100;
        let mut x_ip = vec![0.0f32; n_ip * n_ip];
        for i in 0..n_ip {
            x_ip[i * n_ip + i] = 1.0;
        }
        for j in 0..n_ip {
            x_ip[(n_ip - 1) * n_ip + j] = -1000.0;
        }
        let q_ip = x_ip[..(n_ip - 1) * n_ip].to_vec();
        let s_ip = Settings {
            r: 16,
            l_build: 32,
            code_bits: 4,
            question_bits: 16,
            rerank: 15,
            tune: Tune::Off,
            question_links: Switch::Off,
            effort_questions: 99,
            ..Settings::default()
        };
        let mut idx_ip = Index::new(n_ip, Metric::Ip, s_ip).unwrap();
        idx_ip.build_auto_ids(&x_ip, None).unwrap();
        idx_ip.learn_effort(&q_ip).unwrap();
        let out_ip = idx_ip.search(&q_ip, 1, Effort::Target(0.99)).unwrap();
        let exact_hits = out_ip.dists.iter().filter(|&&dd| dd < -0.5).count();
        assert_eq!(exact_hits, n_ip - 1, "expected 99/99 hits with exhaustive rerank at L=200, got {exact_hits}");

        // 4. Codex R2 P0 #1: 300-item 4-bit IP with rr=20, k=100 must NOT false-plateau at L=300..400 (both rr=200).
        let n300 = 300;
        let mut x300 = vec![0.0f32; n300 * n300];
        for i in 0..n300 {
            x300[i * n300 + i] = 1.0;
        }
        for j in 0..n300 {
            x300[(n300 - 1) * n300 + j] = -1000.0;
        }
        let mut q300 = vec![0.0f32; 20 * n300];
        for qi in 0..20 {
            for j in 0..100 {
                q300[qi * n300 + ((qi * 7 + j) % (n300 - 1))] = 1.0;
            }
        }
        let s300 = Settings {
            r: 16,
            l_build: 32,
            code_bits: 4,
            question_bits: 16,
            rerank: 20,
            tune: Tune::Off,
            question_links: Switch::Off,
            effort_questions: 20,
            ..Settings::default()
        };
        let mut idx300 = Index::new(n300, Metric::Ip, s300).unwrap();
        idx300.build_auto_ids(&x300, Some(&q300)).unwrap();
        let out300 = idx300.search(&q300, 100, Effort::Target(0.99)).unwrap();
        let rec300 = out300.dists.iter().filter(|&&dd| dd < -0.5).count() as f64 / (20.0 * 100.0);
        assert!(rec300 >= 0.99, "expected >=0.99 recall@100 without false plateau at L=400, got {rec300:.4}");

        // 5. Codex R2 P0 #2: build 11 items -> delete 1 -> compact to 10 -> save/load must succeed.
        let mut idx11 = Index::new(8, Metric::Cos, Settings { r: 6, l_build: 16, tune: Tune::Off, question_links: Switch::Off, effort_questions: 20, ..Settings::default() }).unwrap();
        idx11.build_auto_ids(&data(11, 8, 920), Some(&data(20, 8, 921))).unwrap();
        idx11.delete(0).unwrap();
        idx11.compact().unwrap();
        let dir11 = std::env::temp_dir().join(format!("vindex-compact-11to10-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir11);
        idx11.save(&dir11).unwrap();
        let loaded11 = Index::load(&dir11, crate::persist::Numbers::Ram).unwrap();
        assert_eq!(loaded11.len(), 10);
        let _ = std::fs::remove_dir_all(&dir11);

        // 6. Codex R2 P0 #3: effort_questions=0 with train_queries must NOT emit an unloadable 0-question effort table.
        let mut idx0 = Index::new(8, Metric::Cos, Settings { r: 6, l_build: 16, tune: Tune::Off, question_links: Switch::Off, effort_questions: 0, ..Settings::default() }).unwrap();
        idx0.build_auto_ids(&data(32, 8, 922), Some(&data(20, 8, 923))).unwrap();
        assert!(!idx0.has_learned_effort());
        let dir0 = std::env::temp_dir().join(format!("vindex-eq0-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir0);
        idx0.save(&dir0).unwrap();
        let loaded0 = Index::load(&dir0, crate::persist::Numbers::Ram).unwrap();
        assert!(!loaded0.has_learned_effort());
        let _ = std::fs::remove_dir_all(&dir0);
    }

    #[test]
    fn filtered_allowlist_exact_graph_walk_underfill_ssd_and_audit_isolation() {
        let (n, d) = (1200, 16);
        let x = data(n, d, 1901);
        let tq = data(200, d, 1902);
        let q = data(30, d, 1903);
        let ids: Vec<u64> = (0..n as u64).map(|i| i * 5 + 100).collect();

        for (metric, code_bits) in [(Metric::Cos, 8u8), (Metric::L2, 4u8), (Metric::Ip, 0u8)] {
            let s = Settings {
                r: 16,
                l_build: 48,
                code_bits,
                question_bits: if code_bits == 4 { 16 } else { 32 },
                tune: Tune::Off,
                question_links: Switch::Off,
                effort_questions: 200,
                audit_budget: 1e12, // if filtered search polluted audit, spot checks would explode
                ..Settings::default()
            };
            let mut idx = Index::new(d, metric, s).unwrap();
            idx.build(&x, &ids, Some(&tq)).unwrap();

            // Delete 50 items so tombstones exist alongside allowed IDs.
            let deleted: Vec<u64> = ids[..50].to_vec();
            idx.delete_batch(&deleted).unwrap();

            // 1. Small allowlist (15 live + duplicates + unknown + deleted) -> Exact strategy, recall == 1.0!
            let mut small_allow: Vec<u64> = ids[100..115].to_vec();
            small_allow.extend_from_slice(&ids[100..105]); // duplicates
            small_allow.push(999_999_999); // unknown
            small_allow.push(deleted[0]); // deleted
            let small_set: std::collections::HashSet<u64> = ids[100..115].iter().copied().collect();
            let rep_exact = idx.search_filtered(&q, 5, 64, &small_allow).unwrap();
            assert_eq!(rep_exact.strategy, FilterStrategy::Exact);
            assert!(rep_exact.is_exact());
            assert_eq!(rep_exact.allowed_live, 15);
            assert!((rep_exact.selectivity - 15.0 / (n - 50) as f64).abs() < 1e-9);
            for qi in 0..30 {
                let mut qn = q[qi * d..(qi + 1) * d].to_vec();
                if metric == Metric::Cos {
                    normalize(&mut qn);
                }
                let mut exact: Vec<(f32, u64)> = (100..115)
                    .map(|j| {
                        let mut rn = x[j * d..(j + 1) * d].to_vec();
                        if metric == Metric::Cos {
                            normalize(&mut rn);
                        }
                        (metric.distance(&qn, &rn), ids[j])
                    })
                    .collect();
                exact.sort_by(|a, b| a.0.total_cmp(&b.0));
                let got: Vec<u64> = rep_exact.out.hits(qi).map(|(id, _)| id).collect();
                assert_eq!(got.len(), 5);
                assert!(got.iter().all(|id| small_set.contains(id)));
                assert_eq!(got[0], exact[0].1, "{metric:?} exact top-1 mismatch on q {qi}");
            }

            // 2. Large allowlist (~50% selectivity) -> GraphWalk strategy, every ID allowed, high recall!
            let large_allow: Vec<u64> = ids[50..].iter().step_by(2).copied().collect();
            let large_set: std::collections::HashSet<u64> = large_allow.iter().copied().collect();
            let rep_walk = idx.search_filtered(&q, 10, 80, &large_allow).unwrap();
            assert_eq!(rep_walk.strategy, FilterStrategy::GraphWalk);
            assert!(!rep_walk.is_exact());
            assert_eq!(rep_walk.allowed_live, large_allow.len());
            let mut hits = 0usize;
            for qi in 0..30 {
                let got: Vec<u64> = rep_walk.out.hits(qi).map(|(id, _)| id).collect();
                assert_eq!(got.len(), 10);
                let uniq: std::collections::HashSet<u64> = got.iter().copied().collect();
                assert_eq!(uniq.len(), 10, "duplicate IDs in filtered walk result");
                assert!(got.iter().all(|id| large_set.contains(id)));
                let mut qn = q[qi * d..(qi + 1) * d].to_vec();
                if metric == Metric::Cos {
                    normalize(&mut qn);
                }
                let mut exact_d: Vec<f32> = (50..n)
                    .step_by(2)
                    .map(|j| {
                        let mut rn = x[j * d..(j + 1) * d].to_vec();
                        if metric == Metric::Cos {
                            normalize(&mut rn);
                        }
                        metric.distance(&qn, &rn)
                    })
                    .collect();
                let tenth = *exact_d.select_nth_unstable_by(9, |a, b| a.total_cmp(b)).1;
                hits += rep_walk.out.dists[qi * 10..(qi + 1) * 10]
                    .iter()
                    .filter(|&&dd| effort::within_tie(metric, dd, tenth))
                    .count()
                    .min(10);
            }
            let rec = hits as f64 / 300.0;
            assert!(rec >= 0.85, "{metric:?} cb={code_bits}: filtered GraphWalk recall@10 too low: {rec:.3}");

            // 3. Edge cases: empty allowlist, unknown-only allowlist, m < k, nq == 0, invalid k/list_size.
            let empty_rep = idx.search_filtered(&q[..d], 5, 32, &[]).unwrap();
            assert_eq!(empty_rep.strategy, FilterStrategy::Exact);
            assert_eq!(empty_rep.allowed_live, 0);
            assert_eq!(empty_rep.out.hits(0).count(), 0);
            let unk_rep = idx.search_filtered(&q[..d], 5, 32, &[999_999, deleted[1]]).unwrap();
            assert_eq!(unk_rep.allowed_live, 0);
            assert_eq!(unk_rep.out.hits(0).count(), 0);
            let few_rep = idx.search_filtered(&q[..d], 10, 32, &ids[100..103]).unwrap();
            assert_eq!(few_rep.out.hits(0).count(), 3);
            assert_eq!(idx.search_filtered(&[], 5, 32, &large_allow).unwrap().out.queries(), 0);
            assert!(idx.search_filtered(&q[..d], 0, 32, &large_allow).is_err());
            assert!(idx.search_filtered(&q[..d], 10, 0, &large_allow).is_err());

            // 4. Audit & usage isolation: filtered searches must NOT add spot checks or usage telemetry.
            let spot_rep = idx.audit();
            assert!(spot_rep.estimates.is_empty() && spot_rep.checks == 0, "filtered searches must be excluded from audit()");
            assert_eq!(idx.usage().questions, 0, "filtered searches must not pollute OOD/hardness usage");

            // 5. SSD mode (`Numbers::Ssd`) works identically for both Exact and GraphWalk.
            let dir = std::env::temp_dir().join(format!("vindex-filtered-ssd-{metric:?}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            idx.save(&dir).unwrap();
            let ssd = Index::load(&dir, crate::persist::Numbers::Ssd).unwrap();
            let ssd_exact = ssd.search_filtered(&q[..3 * d], 5, 64, &small_allow).unwrap();
            assert_eq!(ssd_exact.strategy, FilterStrategy::Exact);
            assert_eq!(ssd_exact.out.ids, rep_exact.out.ids[..15]);
            let ssd_walk = ssd.search_filtered(&q[..3 * d], 10, 80, &large_allow).unwrap();
            assert_eq!(ssd_walk.strategy, FilterStrategy::GraphWalk);
            assert_eq!(ssd_walk.out.ids, rep_walk.out.ids[..30]);
            let _ = std::fs::remove_dir_all(&dir);
        }

        // 6. Clustered/isolated underfill rescue: even with tiny list_size=1 on a large allowlist,
        //    filtered search must rescue and return full k distinct allowed IDs (never spurious -1 holes).
        let mut cx = vec![0.0f32; 1000 * 2];
        for i in 0..1000 {
            cx[i * 2] = i as f32;
        }
        let cids: Vec<u64> = (0..1000).collect();
        let mut cidx = Index::new(2, Metric::L2, Settings { r: 6, l_build: 16, code_bits: 8, tune: Tune::Off, learned_effort: false, ..Settings::default() }).unwrap();
        cidx.build(&cx, &cids, None).unwrap();
        let far_allow: Vec<u64> = (600..1000).collect();
        let rescued = cidx.search_filtered(&[0.0, 0.0], 10, 1, &far_allow).unwrap();
        assert_eq!(rescued.queries(), 1);
        assert_eq!(rescued.hits(0).count(), 10, "underfill rescue must fill all k allowed hits");
        assert!(rescued.hits(0).all(|(id, _)| id >= 600));
        assert_eq!(rescued.rescued_queries, 1);
        assert!(rescued.is_exact(), "all queries rescued -> exact");
    }

    #[test]
    fn randomized_state_machine_preserves_invariants_across_mutations_and_persistence() {
        let d = 8;
        let dir = std::env::temp_dir().join(format!("vindex-sm-{}", std::process::id()));
        for (seed, metric, code_bits, repair) in [
            (101u64, Metric::Cos, 8u8, Repair::Occlude),
            (202u64, Metric::L2, 4u8, Repair::Prune),
            (303u64, Metric::Ip, 0u8, Repair::Append),
        ] {
            let mut rng = Rng::new(seed);
            let rand_vec = |rng: &mut Rng| -> Vec<f32> {
                (0..d).map(|_| (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).collect()
            };
            let n0 = 80;
            let mut x0 = Vec::with_capacity(n0 * d);
            let mut live: HashMap<u64, Vec<f32>> = HashMap::new();
            for i in 0..n0 as u64 {
                let v = rand_vec(&mut rng);
                x0.extend_from_slice(&v);
                live.insert(i, v);
            }
            let tq: Vec<f32> = (0..60).flat_map(|_| rand_vec(&mut rng)).collect();
            let s = Settings {
                r: 6,
                l_build: 16,
                code_bits,
                question_bits: 16,
                repair,
                cleanup_batch: 7,
                effort_questions: 50,
                audit_budget: 0.5,
                relearn_every: 0,
                tune: Tune::Off,
                ..Settings::default()
            };
            let mut idx = Index::new(d, metric, s).unwrap();
            idx.build_auto_ids(&x0, Some(&tq)).unwrap();
            idx.check_invariants();
            let mut next_id = n0 as u64;

            for step in 0..100 {
                let op = rng.below(14);
                match op {
                    0..=1 => {
                        let v = rand_vec(&mut rng);
                        idx.add(next_id, &v).unwrap();
                        live.insert(next_id, v);
                        next_id += 1;
                    }
                    2..=3 => {
                        if !live.is_empty() {
                            let keys: Vec<u64> = live.keys().copied().collect();
                            let pick = keys[rng.below(keys.len() as u64) as usize];
                            idx.delete(pick).unwrap();
                            live.remove(&pick);
                        }
                    }
                    4 => {
                        if !live.is_empty() {
                            let keys: Vec<u64> = live.keys().copied().collect();
                            let pick = keys[rng.below(keys.len() as u64) as usize];
                            let v = rand_vec(&mut rng);
                            idx.update(pick, &v).unwrap();
                            live.insert(pick, v);
                        }
                    }
                    5 => {
                        let cnt = (rng.below(6) as usize) + 1;
                        let mut b_ids = Vec::with_capacity(cnt);
                        let mut b_x = Vec::with_capacity(cnt * d);
                        for _ in 0..cnt {
                            let v = rand_vec(&mut rng);
                            b_ids.push(next_id);
                            b_x.extend_from_slice(&v);
                            live.insert(next_id, v);
                            next_id += 1;
                        }
                        idx.add_batch(&b_ids, &b_x).unwrap();
                    }
                    6 => {
                        if live.len() >= 2 {
                            let mut keys: Vec<u64> = live.keys().copied().collect();
                            keys.sort_unstable();
                            let cnt = (rng.below(4) as usize + 1).min(keys.len());
                            let mut del = Vec::with_capacity(cnt);
                            for _ in 0..cnt {
                                let pos = rng.below(keys.len() as u64) as usize;
                                let id = keys.swap_remove(pos);
                                live.remove(&id);
                                del.push(id);
                            }
                            idx.delete_batch(&del).unwrap();
                        }
                    }
                    7 => {
                        let mut keys: Vec<u64> = live.keys().copied().collect();
                        keys.sort_unstable();
                        let n_upd = (rng.below(3) as usize).min(keys.len());
                        let n_add = (rng.below(3) as usize) + 1;
                        let mut u_ids = Vec::with_capacity(n_upd + n_add);
                        let mut u_x = Vec::with_capacity((n_upd + n_add) * d);
                        for _ in 0..n_upd {
                            let pos = rng.below(keys.len() as u64) as usize;
                            let id = keys.swap_remove(pos);
                            let v = rand_vec(&mut rng);
                            u_ids.push(id);
                            u_x.extend_from_slice(&v);
                            live.insert(id, v);
                        }
                        for _ in 0..n_add {
                            let v = rand_vec(&mut rng);
                            u_ids.push(next_id);
                            u_x.extend_from_slice(&v);
                            live.insert(next_id, v);
                            next_id += 1;
                        }
                        idx.upsert_batch(&u_ids, &u_x).unwrap();
                    }
                    8 => {
                        let rep = idx.compact().unwrap();
                        assert_eq!(rep.live_items, live.len());
                    }
                    9..=10 => {
                        let q = rand_vec(&mut rng);
                        let k = [1, 5, 10, 20][rng.below(4) as usize];
                        let eff = if rng.below(2) == 0 && idx.has_learned_effort() {
                            Effort::Target(0.95)
                        } else {
                            Effort::List(24)
                        };
                        let out = idx.search(&q, k, eff).unwrap();
                        assert_eq!(out.queries(), 1);
                        let hits: Vec<(u64, f32)> = out.hits(0).collect();
                        let mut uniq = std::collections::HashSet::new();
                        for &(id, dist) in &hits {
                            assert!(live.contains_key(&id), "returned dead/unknown id {id} at step {step}");
                            assert!(uniq.insert(id), "duplicate id {id} at step {step}");
                            assert!(dist.is_finite());
                        }
                        assert!(hits.windows(2).all(|w| w[0].1 <= w[1].1 + 1e-6), "unsorted hits at step {step}");
                    }
                    11 => {
                        let _ = idx.audit();
                        let _ = idx.relearn_effort();
                        let _ = idx.diagnostics();
                    }
                    12 => {
                        if !live.is_empty() {
                            let q_batch: Vec<f32> = (0..30).flat_map(|_| rand_vec(&mut rng)).collect();
                            let _ = idx.adapt_queries(&q_batch).unwrap();
                        }
                    }
                    _ => {
                        let _ = std::fs::remove_dir_all(&dir);
                        idx.save(&dir).unwrap();
                        let reloaded = Index::load(&dir, crate::persist::Numbers::Ram).unwrap();
                        reloaded.check_invariants();
                        let q = rand_vec(&mut rng);
                        let a = idx.search(&q, 5, Effort::List(24)).unwrap();
                        let b = reloaded.search(&q, 5, Effort::List(24)).unwrap();
                        assert_eq!(a.ids, b.ids, "save/load ids diverged at step {step}");
                        let ssd = Index::load(&dir, crate::persist::Numbers::Ssd).unwrap();
                        let c = ssd.search(&q, 5, Effort::List(24)).unwrap();
                        assert_eq!(a.ids, c.ids, "ssd ids diverged at step {step}");
                        idx = reloaded;
                    }
                }
                idx.check_invariants();
            }
            // Delete every remaining live item, verify search + re-add recovery.
            for id in live.keys().copied().collect::<Vec<_>>() {
                idx.delete(id).unwrap();
            }
            idx.check_invariants();
            let empty_out = idx.search(&rand_vec(&mut rng), 5, Effort::List(10)).unwrap();
            assert_eq!(empty_out.hits(0).count(), 0);
            let revived = rand_vec(&mut rng);
            idx.add(next_id, &revived).unwrap();
            idx.check_invariants();
            let back = idx.search(&revived, 1, Effort::List(10)).unwrap();
            assert_eq!(back.ids, vec![next_id as i64]);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn reports_and_configs_serialize_to_json() {
        let d = 16;
        let x = data(200, d, 301);
        let tq = data(80, d, 302);
        let q = data(8, d, 303);
        let s = Settings {
            r: 12,
            l_build: 32,
            tune: Tune::Off,
            audit_budget: 1e12,
            effort_questions: 80,
            ..Settings::default()
        };
        let mut idx = Index::new(d, Metric::Cos, s.clone()).unwrap();
        idx.build_auto_ids(&x, Some(&tq)).unwrap();

        let out = idx.search(&q, 5, Effort::Target(0.95)).unwrap();
        let filt = idx.search_filtered(&q, 5, 40, &[0, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        let spot = idx.audit();
        let usage = idx.usage_report();
        let stats = idx.stats();
        let mem = idx.memory();
        let prog = idx.progress().now();
        let diag = idx.diagnostics();
        let adapt = idx.adapt_queries(&tq).unwrap();
        idx.delete(0).unwrap();
        let comp = idx.compact().unwrap();
        let checked = idx.checked_queries();
        assert_eq!(checked.len(), idx.checked_questions().len());

        // Every public report, result, error, and config struct must serialize cleanly to valid JSON.
        for (label, json) in [
            ("Error", serde_json::to_string(&Error("sample error".into())).unwrap()),
            ("Settings", serde_json::to_string(&s).unwrap()),
            ("BuildOptions", serde_json::to_string(&BuildOptions { max_memory_bytes: Some(1 << 20) }).unwrap()),
            ("LoadOptions", serde_json::to_string(&crate::persist::LoadOptions { max_memory_bytes: Some(1 << 20) }).unwrap()),
            ("Metric", serde_json::to_string(&Metric::Cos).unwrap()),
            ("Numbers", serde_json::to_string(&crate::persist::Numbers::Ssd).unwrap()),
            ("Effort", serde_json::to_string(&Effort::Target(0.95)).unwrap()),
            ("SearchOut", serde_json::to_string(&out).unwrap()),
            ("FilteredSearchOut", serde_json::to_string(&filt).unwrap()),
            ("FilterStrategy", serde_json::to_string(&filt.strategy).unwrap()),
            ("Stats", serde_json::to_string(&stats).unwrap()),
            ("Memory", serde_json::to_string(&mem).unwrap()),
            ("UsageReport", serde_json::to_string(&usage).unwrap()),
            ("SpotReport", serde_json::to_string(&spot).unwrap()),
            ("Checked", serde_json::to_string(&checked).unwrap()),
            ("ProgressNow", serde_json::to_string(&prog).unwrap()),
            ("Diagnostics", serde_json::to_string(&diag).unwrap()),
            ("AdaptReport", serde_json::to_string(&adapt).unwrap()),
            ("CompactReport", serde_json::to_string(&comp).unwrap()),
        ] {
            let v: serde_json::Value = serde_json::from_str(&json)
                .unwrap_or_else(|e| panic!("{label} produced invalid JSON: {e} -> {json}"));
            assert!(!v.is_null(), "{label} serialized as null");
        }
    }

    #[test]
    fn cooperative_build_cancel_and_memory_budget_rollback_cleanly() {
        let d = 16;
        let n = 600;
        let x = data(n, d, 401);
        let ids: Vec<u64> = (0..n as u64).collect();
        let tq = data(120, d, 402);

        // 1. Pre-cancelled build aborts immediately, leaves index pristine, and consumes cancel so retry succeeds.
        let s = Settings { r: 12, l_build: 32, tune: Tune::Off, effort_questions: 100, ..Settings::default() };
        let mut idx = Index::new(d, Metric::Ip, s.clone()).unwrap();
        idx.cancel_build();
        let err = idx.build(&x, &ids, Some(&tq)).unwrap_err();
        assert!(err.is_cancelled(), "expected cancelled error, got: {err}");
        assert_eq!(idx.len(), 0);
        assert_eq!(idx.slots_used(), 0);
        assert_eq!(idx.memory().total, 0);
        idx.check_invariants();
        // Cancel was consumed by the aborted build; retry now succeeds cleanly.
        idx.build(&x, &ids, Some(&tq)).unwrap();
        assert_eq!(idx.len(), n);
        idx.check_invariants();

        // 2. Stray cancel_build() after build must NOT break post-build adapt_queries / learn_effort.
        idx.cancel_build();
        let rep = idx.adapt_queries(&tq).unwrap();
        assert!(rep.effort_questions > 0);
        idx.learn_effort(&tq).unwrap();
        assert!(idx.has_learned_effort());

        // 3. Concurrent in-flight cancellation from another thread rolls back cleanly and restores Settings.
        let big_n = 2500;
        let big_x = data(big_n, d, 403);
        let big_ids: Vec<u64> = (0..big_n as u64).collect();
        let mut idx2 = Index::new(d, Metric::Cos, Settings { r: 24, l_build: 96, tune: Tune::Off, ..Settings::default() }).unwrap();
        let prog = idx2.progress();
        let handle = std::thread::spawn(move || {
            // Wait until linking starts (or tiny fallback delay), then cancel.
            for _ in 0..2000 {
                if prog.now().done > 0 {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_micros(200));
            }
            prog.cancel();
        });
        let res = idx2.build(&big_x, &big_ids, Some(&tq));
        handle.join().unwrap();
        if let Err(e) = res {
            assert!(e.is_cancelled(), "unexpected build error: {e}");
            assert_eq!(idx2.len(), 0);
            assert_eq!(idx2.slots_used(), 0);
            assert_eq!(idx2.memory().total, 0);
            assert_eq!(idx2.settings().r, 24);
            assert!(idx2.tuning().is_none());
            idx2.check_invariants();
            // Subsequent clean build works on the same handle.
            idx2.build(&x, &ids, None).unwrap();
            assert_eq!(idx2.len(), n);
        } else {
            // If build finished on a very fast CPU before the cancel thread ran, index must still be valid.
            assert_eq!(idx2.len(), big_n);
            idx2.check_invariants();
        }

        // 4. BuildOptions::max_memory_bytes rejects undersized budgets before allocating and succeeds when sufficient.
        let mut idx3 = Index::new(d, Metric::L2, s).unwrap();
        let too_small = BuildOptions { max_memory_bytes: Some(1024) };
        let mem_err = idx3.build_with_options(&x, &ids, Some(&tq), None, too_small).unwrap_err();
        assert!(mem_err.message().contains("max_memory_bytes"), "unexpected message: {mem_err}");
        assert_eq!(idx3.len(), 0);
        assert_eq!(idx3.slots_used(), 0);
        assert_eq!(idx3.memory().total, 0);
        idx3.check_invariants();

        let enough = BuildOptions { max_memory_bytes: Some(64 * 1024 * 1024) };
        idx3.build_with_options(&x, &ids, Some(&tq), None, enough).unwrap();
        assert_eq!(idx3.len(), n);
        assert!(idx3.memory().total <= 64 * 1024 * 1024);
        idx3.check_invariants();
    }

    #[test]
    fn round2_regressions_memory_budget_popular_links_qtopk_cancel_progress_and_suggest() {
        // 1. Codex P0-1: popular_links extra storage MUST be accounted for so a budgeted build never exceeds budget.
        let x_pop: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let ids_pop: Vec<u64> = (0..100).collect();
        let s_pop = Settings {
            r: 2,
            degree_slack: 1.0,
            code_bits: 0,
            spare: 0.0,
            tune: Tune::Off,
            question_links: Switch::On,
            popular_links: Switch::On,
            effort_apart: false,
            learned_effort: false,
            q_topk: 10,
            q_rounds: 1,
            ..Settings::default()
        };
        let mut idx_pop = Index::new(1, Metric::L2, s_pop.clone()).unwrap();
        let err_pop = idx_pop
            .build_with_options(&x_pop, &ids_pop, Some(&x_pop), None, BuildOptions { max_memory_bytes: Some(5_700) })
            .unwrap_err();
        assert!(err_pop.message().contains("max_memory_bytes"), "unexpected error: {err_pop}");
        assert_eq!(idx_pop.len(), 0);
        assert_eq!(idx_pop.memory().total, 0);
        idx_pop.check_invariants();

        // With sufficient budget, build succeeds and retained memory strictly respects the budget.
        let est_pop = estimate_build_bytes(100, 1, Metric::L2, &s_pop, x_pop.len(), rayon::current_num_threads()).unwrap();
        idx_pop
            .build_with_options(&x_pop, &ids_pop, Some(&x_pop), None, BuildOptions { max_memory_bytes: Some(est_pop) })
            .unwrap();
        assert!(idx_pop.memory().total <= est_pop, "memory {} > budget {}", idx_pop.memory().total, est_pop);

        // 2. Codex P0-2: huge q_topk on tiny n must be clamped AND per-query Vec overhead accounted for.
        let x1 = vec![0.0f32];
        let q1000 = vec![0.0f32; 1000];
        let s_qtop = Settings {
            r: 2,
            degree_slack: 1.0,
            spare: 0.0,
            code_bits: 0,
            tune: Tune::Off,
            question_links: Switch::On,
            popular_links: Switch::Off,
            effort_apart: false,
            learned_effort: false,
            q_topk: 4096,
            q_rounds: 1,
            ..Settings::default()
        };
        let mut idx_qtop = Index::new(1, Metric::L2, s_qtop.clone()).unwrap();
        let err_qtop = idx_qtop
            .build_with_options(&x1, &[0], Some(&q1000), None, BuildOptions { max_memory_bytes: Some(4_053) })
            .unwrap_err();
        assert!(err_qtop.message().contains("max_memory_bytes"), "unexpected error: {err_qtop}");
        assert_eq!(idx_qtop.len(), 0);
        // For n=2 with 1000 queries, per-query Vec overhead + answers + pairs must exceed naive 16 KB estimate.
        let est_n2 = estimate_build_bytes(2, 1, Metric::L2, &s_qtop, q1000.len(), 1).unwrap();
        assert!(est_n2 >= 100_000, "expected >= 100 KB accounting for 1000 query Vecs + pairs, got {est_n2}");
        let mut idx_qtop2 = Index::new(1, Metric::L2, s_qtop).unwrap();
        let err_qtop2 = idx_qtop2
            .build_with_options(&[0.0, 1.0], &[0, 1], Some(&q1000), None, BuildOptions { max_memory_bytes: Some(25_000) })
            .unwrap_err();
        assert!(err_qtop2.message().contains("max_memory_bytes"), "unexpected error: {err_qtop2}");
        assert_eq!(idx_qtop2.len(), 0);

        // 3. Codex P1-1 & P1-2: cancelled build clears stale ProgressNow, and cancel during failed budget attempt
        //    does NOT poison the next build attempt.
        let d = 8;
        let x_small = data(200, d, 501);
        let ids_small: Vec<u64> = (0..200).collect();
        let mut idx_p = Index::new(d, Metric::Cos, Settings { r: 8, l_build: 20, tune: Tune::Off, ..Settings::default() }).unwrap();
        idx_p.progress.phase("linking".into());
        idx_p.progress.step("linking the items", 199);
        idx_p.progress.advance(50);
        idx_p.cancel_build();
        assert!(idx_p.build(&x_small, &ids_small, None).unwrap_err().is_cancelled());
        let pnow = idx_p.progress().now();
        assert_eq!((pnow.phase.as_str(), pnow.step.as_str(), pnow.done, pnow.total), ("", "", 0, 0));

        // Simulate cancel arriving on a budget-rejected attempt: retry must still succeed (not fail with cancelled).
        let mut idx_b = Index::new(d, Metric::Cos, Settings { r: 8, l_build: 20, tune: Tune::Off, ..Settings::default() }).unwrap();
        let err_budget = idx_b
            .build_with_options(&x_small, &ids_small, None, None, BuildOptions { max_memory_bytes: Some(1) })
            .unwrap_err();
        assert!(err_budget.message().contains("max_memory_bytes"));
        idx_b.build(&x_small, &ids_small, None).unwrap();
        assert_eq!(idx_b.len(), 200);

        // 4. Codex P0-3: stray cancel_build() after build must NOT corrupt tune::plan / tune::time_plan / suggest().
        let x_s = data(300, d, 502);
        let tq_s = data(120, d, 503);
        let mut idx_s = Index::new(
            d,
            Metric::Cos,
            Settings { r: 12, l_build: 32, tune: Tune::Off, effort_questions: 120, ..Settings::default() },
        )
        .unwrap();
        idx_s.build_auto_ids(&x_s, Some(&tq_s)).unwrap();
        let tenth = idx_s.tenth_distances(&tq_s);
        let plan_before = crate::tune::plan(&idx_s, &tq_s, &tenth, 0.90, None);
        assert!(plan_before.is_some());
        idx_s.cancel_build();
        // With explicit None (or fresh Progress as suggest() passes), borrowed index's stray cancel is ignored!
        let fresh = Arc::new(Progress::default());
        let plan_after = crate::tune::plan(&idx_s, &tq_s, &tenth, 0.90, Some(&fresh));
        assert!(plan_after.is_some(), "stray cancel_build() corrupted plan() on borrowed index");
        let sec = crate::tune::time_plan(&idx_s, &tq_s, &plan_after.unwrap(), Some(&fresh));
        assert!(sec.is_finite() && sec > 0.0, "stray cancel_build() corrupted time_plan(): {sec}");
    }
}
