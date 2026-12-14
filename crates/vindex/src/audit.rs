//! Online recall spot checks: samples searched queries and compares returned results against exact ground truth.
//! got; `Index::audit` later finds its true answers by checking every item, and the results add up to an
//! accuracy estimate with a margin of error.
//!
//! How often: each search call earns credit, `audit_budget` times the checks it made; a spot check costs one
//! check per item in the index. So spot checks cost about `audit_budget` of the checks searches make, whatever
//! the size of the index.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::index::Effort;

/// Checked questions kept, newest last, with their true answers (the effort table can be learned again from them).
pub const WINDOW: usize = 2000;
/// Learning the effort table again needs at least this many spot-checked questions.
pub const RELEARN_MIN: usize = 500;
/// Questions waiting for `audit` are capped at this many bytes of numbers; more are not kept.
const PENDING_BYTES: usize = 16 << 20;

/// A searched question kept for a spot check: the question as searched, and the ids it got.
pub struct Sample {
    pub q: Vec<f32>,
    pub k: usize,
    pub effort: Effort,
    pub found: Vec<i64>,
    pub generation: u64,
    pub table_epoch: u64,
}

/// A spot-checked question.
#[derive(Clone, Debug, Serialize)]
pub struct Checked {
    pub q: Vec<f32>,
    pub effort: Effort,
    pub k: usize,
    /// How many of the k answers were really among the k closest (ties count).
    pub correct: u32,
    /// The true k-th and 10th distances.
    pub kth: f32,
    pub tenth: f32,
    /// Index mutation generation when this sample was searched.
    pub generation: u64,
    /// Effort table epoch active when this sample was searched.
    pub table_epoch: u64,
}

/// Sums for one kind of search (a target or a list size).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Sums {
    pub questions: u64,
    /// Of each question's accuracy (correct / k), and of its square.
    pub sum: f64,
    pub sum_sq: f64,
    /// Answers asked for, and how many were right.
    pub answers: u64,
    pub correct: u64,
}

/// One kind of search's estimate.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Estimate {
    pub label: String,
    pub questions: u64,
    pub accuracy: f64,
    /// Half-width of a 95% interval: the real accuracy of these searches is in `accuracy ± margin` about 19 times
    /// in 20. None below two questions.
    pub margin: Option<f64>,
    /// 10th-percentile per-query accuracy over the checked window (tail recall); None below 10 questions.
    pub p10: Option<f64>,
}

/// The spot checks' state; it sits next to the usage counters, under the same lock.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct SpotChecks {
    /// Legacy unused field kept for v2 `usage.json` rollback compatibility.
    #[serde(default)]
    pub credit: f64,
    pub pick: u64,
    pub sums: BTreeMap<String, Sums>,
    /// Checks spent on spot checks.
    pub checks: u64,
    /// Questions not kept because the waiting list was full or stale.
    pub dropped: u64,
    /// Questions checked since the effort table was last learned.
    #[serde(default)]
    pub since_learn: u64,
    /// Monotonic epoch bumped whenever the learned effort table changes; prevents concurrent searches
    /// or audits from contaminating a newly learned table's accuracy estimates.
    #[serde(default)]
    pub table_epoch: u64,
    /// Lagged average checks per query from prior calls, used for unbiased per-query Bernoulli sampling.
    #[serde(default)]
    pub avg_checks: f64,
    /// Total queries observed by `offer`, for updating `avg_checks`.
    #[serde(default)]
    pub seen_queries: u64,
    #[serde(skip)]
    pub pending: Vec<Sample>,
    #[serde(skip)]
    pub window: VecDeque<Checked>,
}

impl std::fmt::Debug for Sample {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sample({:?}, k {})", self.effort, self.k)
    }
}

pub fn label(e: Effort, k: usize) -> String {
    let base = match e {
        Effort::Target(t) => format!("target {t}"),
        Effort::List(l) => format!("list {l}"),
    };
    if k == 10 { base } else { format!("{base} (k={k})") }
}

/// Parse the target recall from an estimate label (`"target 0.95"` or `"target 0.95 (k=20)"`).
pub fn parse_target_label(label: &str) -> Option<f64> {
    label.strip_prefix("target ")?.split_whitespace().next()?.parse::<f64>().ok()
}

impl SpotChecks {
    /// Sample queries from a search call at a rate targeting `budget` of search checks, strictly independent of
    /// each individual query's own check count (using lagged `avg_checks` from prior calls) so hard queries are
    /// never oversampled on singleton or small-batch calls.
    #[allow(clippy::too_many_arguments)]
    pub fn offer(&mut self, budget: f64, checks: u64, items: usize, dim: usize, k: usize, effort: Effort,
                 nq: usize, generation: u64, table_epoch: u64, question: impl Fn(usize) -> Vec<f32>, found: &[i64]) {
        if budget <= 0.0 || nq == 0 || items == 0 {
            return;
        }
        // Drop target-calibrated samples produced against an outdated effort table.
        if matches!(effort, Effort::Target(_)) && table_epoch != self.table_epoch {
            return;
        }
        let cost = items as f64;
        let sample_bytes = dim.saturating_mul(4).saturating_add(k.saturating_mul(8)).max(1);
        let cap = (PENDING_BYTES / sample_bytes).max(1);
        // Use lagged average checks from prior calls so inclusion probability is independent of this query's checks.
        // For an initial multi-query batch, the batch average is uniform across all queries in the batch.
        let rate_checks = if self.seen_queries > 0 {
            self.avg_checks
        } else if nq > 1 {
            checks as f64 / nq as f64
        } else if budget >= cost {
            1.0
        } else {
            0.0
        };
        let p = (budget * rate_checks / cost).clamp(0.0, 1.0);
        let thresh = if p >= 1.0 { u64::MAX } else { (p * (u64::MAX as f64)) as u64 };
        if self.pick == 0 {
            self.pick = 0x9E37_79B9_7F4A_7C15;
        }
        let mut rng = crate::rng::Rng::new(self.pick);
        if thresh > 0 {
            for j in 0..nq {
                let take = thresh == u64::MAX || rng.next_u64() <= thresh;
                if !take {
                    continue;
                }
                if self.pending.len() >= cap {
                    self.dropped += 1;
                    continue;
                }
                self.pending.push(Sample {
                    q: question(j),
                    k,
                    effort,
                    found: found[j * k..(j + 1) * k].to_vec(),
                    generation,
                    table_epoch,
                });
            }
        }
        self.pick = rng.next_u64();
        let total_q = self.seen_queries.saturating_add(nq as u64);
        if total_q > 0 {
            self.avg_checks = (self.avg_checks * self.seen_queries as f64 + checks as f64) / total_q as f64;
            self.seen_queries = total_q;
        }
    }

    /// Record a checked sample; returns `true` if accepted, `false` if dropped as stale.
    pub fn add(&mut self, c: Checked) -> bool {
        // Ignore target-calibrated samples from an older effort table epoch (concurrent audit/relearn race).
        if matches!(c.effort, Effort::Target(_)) && c.table_epoch != self.table_epoch {
            self.dropped = self.dropped.saturating_add(1);
            return false;
        }
        let s = self.sums.entry(label(c.effort, c.k)).or_default();
        let a = c.correct as f64 / c.k.max(1) as f64;
        s.questions = s.questions.saturating_add(1);
        s.sum += a;
        s.sum_sq += a * a;
        s.answers = s.answers.saturating_add(c.k as u64);
        s.correct = s.correct.saturating_add(c.correct as u64);
        self.window.push_back(c);
        if self.window.len() > WINDOW {
            self.window.pop_front();
        }
        true
    }

    /// Record a new effort table: bump epoch, clear target sums, drop stale pending target samples.
    pub fn bump_table_epoch(&mut self) {
        self.table_epoch = self.table_epoch.wrapping_add(1);
        self.since_learn = 0;
        self.sums.retain(|l, _| !l.starts_with("target "));
        let before = self.pending.len();
        self.pending.retain(|s| !matches!(s.effort, Effort::Target(_)));
        self.dropped = self.dropped.saturating_add((before - self.pending.len()) as u64);
    }

    /// One estimate per kind of search. The margin uses the spread of every question of that kind spot-checked so
    /// far (the window), not just those counted since the last reset: a few very wrong questions carry much of the
    /// error, and a small group often misses them.
    pub fn estimates(&self) -> Vec<Estimate> {
        let mut by_label: std::collections::HashMap<String, Vec<f64>> = std::collections::HashMap::new();
        for c in &self.window {
            if matches!(c.effort, Effort::Target(_)) && c.table_epoch != self.table_epoch {
                continue;
            }
            by_label.entry(label(c.effort, c.k)).or_default().push(c.correct as f64 / c.k.max(1) as f64);
        }
        self.sums
            .iter()
            .map(|(l, s)| {
                let seen = by_label.get(l).map_or(&[][..], Vec::as_slice);
                estimate(l, s, seen)
            })
            .collect()
    }

    /// Whether a calibrated anchor (`k ∈ {1, 10, 100}`) target's estimate falls below its target by more
    /// than its margin. Interpolated non-anchor `k` values are still reported in `estimates()` without
    /// causing futile relearn loops. Above target is left alone: it can be the table's floor.
    pub fn target_missed(&self) -> bool {
        self.estimates().iter().any(|e| {
            let is_calibrated_anchor =
                !e.label.contains("(k=") || e.label.ends_with("(k=1)") || e.label.ends_with("(k=100)");
            if !is_calibrated_anchor {
                return false;
            }
            let target = parse_target_label(&e.label).filter(|t| t.is_finite() && (0.0..=1.0).contains(t));
            matches!((target, e.margin), (Some(t), Some(m)) if t - e.accuracy > m)
        })
    }

    /// Forget the counts (the checked questions in the window are kept: they are data, not counts).
    pub fn reset(&mut self) {
        self.sums.clear();
        self.checks = 0;
        self.dropped = 0;
        self.avg_checks = 0.0;
        self.seen_queries = 0;
        self.pending.clear();
    }
}

/// Mean of the per-question accuracies, with a 95% margin from their spread: the spread of `seen` (every question
/// of this kind checked so far) when there are two or more, else of the counted questions themselves. It is never
/// taken as smaller than if each answer were right or wrong on its own, so a run of perfect questions still gets a
/// margin.
pub fn estimate(label: &str, s: &Sums, seen: &[f64]) -> Estimate {
    let m = s.questions as f64;
    let mean = s.sum / m.max(1.0);
    let margin = (s.questions >= 2).then(|| {
        let spread = if seen.len() >= 2 {
            let n = seen.len() as f64;
            let avg = seen.iter().sum::<f64>() / n;
            seen.iter().map(|v| (v - avg) * (v - avg)).sum::<f64>() / (n - 1.0)
        } else {
            ((s.sum_sq - s.sum * s.sum / m) / (m - 1.0)).max(0.0)
        };
        let p = (s.correct as f64 + 1.0) / (s.answers as f64 + 2.0);
        let per_answer = p * (1.0 - p) / (s.answers as f64 / m);
        let t = match s.questions {
            2 => 12.706,
            3 => 4.303,
            4 => 3.182,
            5 => 2.776,
            _ => 1.96 + 2.5 / (m - 1.0),
        };
        t * (spread.max(per_answer) / m).sqrt()
    });
    let p10 = (seen.len() >= 10).then(|| {
        let mut v = seen.to_vec();
        v.sort_by(|a, b| a.total_cmp(b));
        v[(v.len() - 1) / 10]
    });
    Estimate { label: label.to_string(), questions: s.questions, accuracy: mean, margin, p10 }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn checked(correct: u32) -> Checked {
        Checked { q: vec![0.0], effort: Effort::Target(0.95), k: 10, correct, kth: 1.0, tenth: 1.0, generation: 0, table_epoch: 0 }
    }

    #[test]
    fn credit_keeps_about_budget_times_checks() {
        let mut s = SpotChecks::default();
        let found = vec![0i64; 10 * 100];
        // 1,000 calls of 100 questions, 500 checks each; 10,000 items; budget 2% -> expected ~100 kept
        for _ in 0..1000 {
            s.offer(0.02, 100 * 500, 10_000, 4, 10, Effort::Target(0.95), 100, 0, 0, |_| vec![0.0; 4], &found);
        }
        assert!((70..=130).contains(&s.pending.len()), "expected ~100 samples, got {}", s.pending.len());
        // a huge budget keeps every question of a call, each once
        let mut all = SpotChecks::default();
        all.offer(1e9, 1, 10, 4, 10, Effort::List(50), 100, 0, 0, |j| vec![j as f32; 4], &found);
        let mut seen: Vec<usize> = all.pending.iter().map(|p| p.q[0] as usize).collect();
        seen.sort();
        assert_eq!(seen, (0..100).collect::<Vec<_>>());
    }

    #[test]
    fn estimates_and_margins() {
        let mut s = SpotChecks::default();
        for i in 0..100 {
            s.add(checked(if i % 4 == 0 { 8 } else { 10 }));
        }
        let e = &s.estimates()[0];
        assert_eq!((e.label.as_str(), e.questions), ("target 0.95", 100));
        assert!((e.accuracy - 0.95).abs() < 1e-12);
        // per-question spread: values 0.8 and 1.0, a quarter at 0.8 -> sd 0.0870; t ~ 1.985 -> margin ~ 0.0173
        let m = e.margin.unwrap();
        assert!((m - 0.0173).abs() < 0.001, "margin {m}");
        // all perfect still has a margin
        let mut p = SpotChecks::default();
        (0..50).for_each(|_| {
            p.add(checked(10));
        });
        assert!(p.estimates()[0].margin.unwrap() > 0.0);
        assert_eq!(s.window.len(), 100);
    }

    #[test]
    fn epoch_bump_isolates_estimates_and_rejects_stale_samples() {
        let mut s = SpotChecks::default();
        for _ in 0..10 {
            assert!(s.add(checked(0)));
        }
        s.bump_table_epoch();
        // Old-epoch target sample must be rejected and return false.
        assert!(!s.add(checked(0)));
        // New-epoch perfect sample must not inherit old-epoch p10 = 0.0.
        let mut fresh = checked(10);
        fresh.table_epoch = s.table_epoch;
        assert!(s.add(fresh));
        let est = &s.estimates()[0];
        assert_eq!(est.questions, 1);
        assert_eq!(est.accuracy, 1.0);
        assert_eq!(est.p10, None, "old-epoch misses must not contaminate new-epoch p10");
    }
}
