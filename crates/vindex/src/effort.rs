//! Per-query recall-targeted early stopping (learned effort tables).
//!
//! Every search starts with a list of 10. When those are all opened, z = minus the distance of the 10th
//! alive item found so far tells how hard the question is; its group (one of 8, split at cut points learned
//! from training questions) picks how far the list grows. Per group and list size, the training questions'
//! correct answers and checks are kept, so a table for any target accuracy can be worked out at search time.

/// The first list size of every learned-effort search.
pub const L1: usize = 10;
/// Number of groups.
pub const N_BINS: usize = 8;
/// Largest `k` supported by learned `Effort::Target(...)` calibration (`k ∈ {1, 10, 100}` anchors).
pub const MAX_CALIBRATED_K: usize = 100;
/// List sizes tried while learning.
pub const L_GRID: [usize; 18] = [10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 400, 600, 800, 1000, 1500, 2000, 3000];
/// Learning stops after the first list size where the training questions reach this accuracy.
pub const ENOUGH: f64 = 0.995;
/// ULP-based tie tolerance for comparing two `f32` distances `d` and `threshold`.
/// Allows 4 ULPs of floating-point rounding difference while never collapsing genuinely distinct scores
/// (such as shifted integer inner products) or tiny-scale MIPS distances.
#[inline]
pub fn within_tie(_metric: crate::metric::Metric, d: f32, threshold: f32) -> bool {
    let tol = 4.0 * f32::EPSILON * threshold.abs();
    d <= threshold + tol
}

/// Calibrated accuracy/cost grid for an additional anchor `k` (e.g. `k = 1` or `k = 100`).
#[derive(Clone, Debug, PartialEq)]
pub struct KTable {
    /// Anchor `k` used to calibrate this grid (`1..=MAX_CALIBRATED_K`).
    pub k: usize,
    /// Number of training questions evaluated to build this grid.
    pub questions: usize,
    /// Ascending list sizes tried for this `k`.
    pub levels: Vec<usize>,
    /// Total correct answers of the training questions in each group, per list size: `[level * N_BINS + bin]`.
    pub correct: Vec<f64>,
    /// Total checks, same layout.
    pub checks: Vec<f64>,
}

/// What was learned from the training questions.
#[derive(Clone, Debug, PartialEq)]
pub struct Learned {
    /// N_BINS - 1 cut points on z, ascending.
    pub cuts: Vec<f32>,
    /// The list sizes tried for `k = 10`.
    pub levels: Vec<usize>,
    /// Total correct answers at `k = 10` of the training questions in each group, per list size: `[level * N_BINS + bin]`.
    pub correct: Vec<f64>,
    /// Total checks at `k = 10`, same layout.
    pub checks: Vec<f64>,
    /// How many training questions were used for the `k = 10` table.
    pub questions: usize,
    /// Optional `k = 1` calibration grid (reuses `k = 10` checks when effective rerank pools match, else exact `k = 1` runs).
    pub k1: Option<KTable>,
    /// Optional `k = 100` (or `n_live` when `10 < n_live < 100`) calibration grid.
    pub k100: Option<KTable>,
}

/// The group of a question with hardness `z`: how many cut points z is above.
#[inline]
pub fn bin_of(cuts: &[f32], z: f32) -> usize {
    let mut b = 0;
    while b < cuts.len() && z > cuts[b] {
        b += 1;
    }
    b
}

/// numpy's default (linear) quantile of sorted values (clamped finite so overflowed `f32` distances never produce NaN cuts).
pub fn quantile(sorted: &[f32], q: f64) -> f32 {
    let n = sorted.len();
    if n == 0 {
        return 0.0;
    }
    let clamp = |v: f32| if v.is_finite() { v } else if v.is_sign_negative() { -f32::MAX } else { f32::MAX };
    let pos = q * (n - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(n - 1);
    let w = pos - lo as f64;
    let (a, b) = (clamp(sorted[lo]), clamp(sorted[hi]));
    if w == 0.0 || a == b {
        a
    } else {
        (a as f64 * (1.0 - w) + b as f64 * w) as f32
    }
}

fn aggregate_bins(bins: &[usize], levels_len: usize, correct: &[Vec<u32>], checks: &[Vec<u64>]) -> (Vec<f64>, Vec<f64>) {
    let mut c = vec![0f64; levels_len * N_BINS];
    let mut k = vec![0f64; levels_len * N_BINS];
    for a in 0..levels_len {
        for (qi, &b) in bins.iter().enumerate() {
            c[a * N_BINS + b] += correct[a][qi] as f64;
            k[a * N_BINS + b] += checks[a][qi] as f64;
        }
    }
    (c, k)
}

fn solve_table(
    levels: &[usize],
    correct: &[f64],
    checks: &[f64],
    k_eff: usize,
    questions: usize,
    target: f64,
    floor: usize,
) -> [usize; N_BINS] {
    let nl = levels.len();
    if nl == 0 || correct.len() < nl * N_BINS || checks.len() < nl * N_BINS {
        return [floor; N_BINS];
    }
    let gc = |a: usize, b: usize| correct[a * N_BINS + b];
    let gk = |a: usize, b: usize| checks[a * N_BINS + b];
    let mut lvl = [0usize; N_BINS];
    let need = target * (k_eff.max(1) as f64) * questions as f64;
    loop {
        let have: f64 = (0..N_BINS).map(|b| gc(lvl[b], b)).sum();
        if have >= need {
            break;
        }
        let mut best: Option<(f64, usize, usize)> = None;
        for b in 0..N_BINS {
            for a in lvl[b] + 1..nl {
                let gain = gc(a, b) - gc(lvl[b], b);
                let cost = gk(a, b) - gk(lvl[b], b);
                if gain > 0.0 && cost > 0.0 && best.is_none_or(|x| gain / cost > x.0) {
                    best = Some((gain / cost, b, a));
                }
            }
        }
        match best {
            Some((_, b, a)) => lvl[b] = a,
            None => break,
        }
    }
    lvl.map(|a| levels[a].max(floor))
}

impl KTable {
    pub fn from_runs(k: usize, bins: &[usize], levels: Vec<usize>, correct: &[Vec<u32>], checks: &[Vec<u64>]) -> Self {
        let (c, chk) = aggregate_bins(bins, levels.len(), correct, checks);
        KTable { k, questions: bins.len(), levels, correct: c, checks: chk }
    }
}

impl Learned {
    /// Start from per-question `k = 10` results: `z` and `bins` from the first stage, then for each list size,
    /// the correct answers and checks of every question.
    pub fn from_runs(cuts: Vec<f32>, bins: &[usize], levels: Vec<usize>, correct: &[Vec<u32>], checks: &[Vec<u64>]) -> Self {
        let (c, k) = aggregate_bins(bins, levels.len(), correct, checks);
        Learned { cuts, levels, correct: c, checks: k, questions: bins.len(), k1: None, k100: None }
    }

    /// Whether multi-`k` calibration data (`k = 1` / `k = 100`) is attached.
    #[inline]
    pub fn has_k_calibration(&self) -> bool {
        self.k1.is_some() || self.k100.is_some()
    }

    /// Stack-allocated version of `table` for `k = 10` (zero heap allocation on the search hot path).
    pub fn table_array(&self, target: f64) -> [usize; N_BINS] {
        solve_table(&self.levels, &self.correct, &self.checks, 10, self.questions, target, L1)
    }

    /// Stack-allocated effort table for any `k` in `1..=MAX_CALIBRATED_K`, using exact calibrated anchors at
    /// `k ∈ {1, 10, 100}` and continuous log-linear interpolation in between.
    pub fn table_array_for_k(&self, target: f64, k: usize) -> [usize; N_BINS] {
        if k <= 1 {
            if let Some(kt) = &self.k1 {
                return solve_table(&kt.levels, &kt.correct, &kt.checks, 1, kt.questions, target, L1);
            }
            return self.table_array(target);
        }
        if k == 10 {
            return self.table_array(target);
        }
        let t10 = self.table_array(target);
        if k < 10 {
            let Some(kt) = &self.k1 else { return t10 };
            let t1 = solve_table(&kt.levels, &kt.correct, &kt.checks, 1, kt.questions, target, L1);
            let w = (k as f64).ln() / 10.0_f64.ln();
            let mut out = [L1; N_BINS];
            for b in 0..N_BINS {
                let v = (t1[b] as f64 * (1.0 - w) + t10[b] as f64 * w).ceil() as usize;
                out[b] = v.max(L1).max(k);
            }
            return out;
        }
        if let Some(kt) = &self.k100 {
            if kt.k > 10 {
                let tk = solve_table(&kt.levels, &kt.correct, &kt.checks, kt.k, kt.questions, target, kt.k.max(L1));
                if k == kt.k {
                    return tk;
                }
                if k < kt.k {
                    let denom = (kt.k as f64).ln() - 10.0_f64.ln();
                    let w = (((k as f64).ln() - 10.0_f64.ln()) / denom).clamp(0.0, 1.0);
                    let mut out = [k.max(L1); N_BINS];
                    for b in 0..N_BINS {
                        let lo = t10[b] as f64;
                        let hi = tk[b] as f64;
                        let v = (lo * (1.0 - w) + hi * w).ceil() as usize;
                        out[b] = v.max(k).max(L1);
                    }
                    return out;
                }
                return tk.map(|v| v.max(k).max(L1));
            }
        }
        // Legacy v1/v2 snapshots without `effort_k.bin` (or tiny <=10-item indexes): scale `k = 10` proportionally.
        t10.map(|v| v.saturating_mul(k).div_ceil(10).max(k).max(L1))
    }

    /// The cheapest list size per group so the training questions reach `target` accuracy at `k = 10`.
    #[cfg(test)]
    pub fn table(&self, target: f64) -> Vec<usize> {
        self.table_array(target).to_vec()
    }

    /// The cheapest list size per group so the training questions reach `target` accuracy at `k`.
    pub fn table_for_k(&self, target: f64, k: usize) -> Vec<usize> {
        self.table_array_for_k(target, k).to_vec()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn groups_and_quantiles_follow_numpy() {
        let cuts = [-0.5f32, 0.0, 0.5];
        assert_eq!(bin_of(&cuts, -1.0), 0);
        assert_eq!(bin_of(&cuts, -0.5), 0); // equal to a cut stays below it (searchsorted, side="left")
        assert_eq!(bin_of(&cuts, 0.1), 2);
        assert_eq!(bin_of(&cuts, 9.0), 3);
        let v = [1.0f32, 2.0, 3.0, 4.0];
        assert!((quantile(&v, 0.5) - 2.5).abs() < 1e-6);
        assert!((quantile(&v, 0.125) - 1.375).abs() < 1e-6);
    }

    #[test]
    fn the_table_upgrades_the_group_that_gains_most_per_check() {
        // two questions, both in group 0 / group 1; group 1 needs a bigger list to get its answers
        let bins = [0usize, 1];
        let levels = vec![10, 20, 40];
        let correct = vec![vec![10, 2], vec![10, 6], vec![10, 10]];
        let checks = vec![vec![100, 100], vec![200, 200], vec![400, 400]];
        let l = Learned::from_runs(vec![0.0; N_BINS - 1], &bins, levels, &correct, &checks);
        assert_eq!(l.table(0.6)[..2], [10, 10]);
        assert_eq!(l.table(0.8)[..2], [10, 20]);
        assert_eq!(l.table(1.0)[..2], [10, 40]);
        // Legacy table without k1/k100 scales proportionally for k > 10.
        assert_eq!(l.table_for_k(0.8, 50)[..2], [50, 100]);
    }

    #[test]
    fn multi_k_table_uses_exact_anchors_and_smooth_interpolation() {
        let bins = [0usize, 1];
        let levels = vec![10, 20, 40];
        let c10 = vec![vec![10, 4], vec![10, 8], vec![10, 10]];
        let c1 = vec![vec![1, 1], vec![1, 1], vec![1, 1]];
        let chk = vec![vec![100, 100], vec![200, 200], vec![400, 400]];
        let k1 = KTable::from_runs(1, &bins, levels.clone(), &c1, &chk);
        let k100 = KTable::from_runs(
            100,
            &bins,
            vec![100, 200, 400],
            &[vec![90, 50], vec![100, 80], vec![100, 100]],
            &[vec![500, 500], vec![900, 900], vec![1500, 1500]],
        );
        let mut l = Learned::from_runs(vec![0.0; N_BINS - 1], &bins, levels, &c10, &chk);
        l.k1 = Some(k1);
        l.k100 = Some(k100);
        assert!(l.has_k_calibration());
        assert_eq!(l.table_for_k(0.95, 1)[..2], [10, 10]);
        assert_eq!(l.table_for_k(0.95, 10)[..2], [10, 40]);
        assert_eq!(l.table_for_k(0.95, 100)[..2], [100, 400]); // 90 + 100 = 190 == 0.95 * 200
        assert_eq!(l.table_for_k(0.96, 100)[..2], [200, 400]); // 190 < 192 -> upgrades bin 0 to 200
        let t50 = l.table_for_k(0.96, 50);
        assert!(t50[0] > 10 && t50[0] < 200, "t50[0]={}", t50[0]);
        assert!(t50[1] > 40 && t50[1] < 400, "t50[1]={}", t50[1]);
    }
}
