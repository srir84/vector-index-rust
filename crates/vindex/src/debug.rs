//! Helpers for the step checks: run pieces of the index on inputs supplied from outside.

use rayon::prelude::*;

use crate::graph::Graph;
use crate::metric::Metric;
use crate::search::{finish_plain, seed, walk, Scratch};
use crate::store::Store;

/// Search every query on a supplied graph with full vectors and a fixed list size `l`.
/// Returns `(ids, dists, checks)` per query; ids are slots, `-1` where fewer than `k` were found.
pub fn search_full_fixed(
    x: &[f32],
    d: usize,
    nbrs: Vec<u32>,
    deg: Vec<u32>,
    slots: usize,
    metric: Metric,
    entry: u32,
    q: &[f32],
    l: usize,
    k: usize,
) -> (Vec<i64>, Vec<f32>, Vec<u64>) {
    let n = deg.len();
    let mut store = Store::ram(d, n);
    for (i, row) in x.chunks_exact(d).enumerate() {
        store.set(i, row);
    }
    let g = Graph::from_parts(nbrs, deg, slots);
    let nq = q.len() / d;
    let mut ids = vec![-1i64; nq * k];
    let mut dists = vec![f32::INFINITY; nq * k];
    let mut checks = vec![0u64; nq];
    ids.par_chunks_mut(k)
        .zip(dists.par_chunks_mut(k))
        .zip(checks.par_iter_mut())
        .enumerate()
        .for_each_init(Scratch::default, |s, (i, ((oi, od), oc))| {
            let qi = &q[i * d..(i + 1) * d];
            s.visited.begin(g.capacity());
            s.list.reset(l + 1);
            let mut dist = |j: u32| metric.distance(qi, store.row(j as usize));
            let c0 = seed(&g, &mut s.list, &mut s.visited, &[entry], &mut dist);
            let (c1, _) = walk(&g, &mut s.list, &mut s.visited, &mut dist, l + 1, None);
            finish_plain(&g, &s.list, k, oi, od);
            *oc = c0 + c1;
        });
    (ids, dists, checks)
}
