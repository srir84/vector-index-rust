//! Incremental mutations: add, delete with immediate neighbor repair, and in-place-ID updates.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use serde::Serialize;

use crate::build::{back_links, back_links_tracked, out_links_batch, out_links_one, LinkScratch};
use crate::graph::Graph;
use crate::index::{space_of, BuildHealth, Error, Index, Repair, Result, Tune, NO_ID};
use crate::metric::{normalize, Metric};
use crate::prune::{prune, BuildSpace, PruneScratch};
use crate::score::BuildScore;
use crate::search::{seed, walk};
use crate::store::Store;

/// Maximum slot count supported by 31-bit internal slot indices.
const MAX_SLOTS: usize = (1usize << 31) - 1;

/// Summary returned by [`Index::compact`].
#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct CompactReport {
    /// Live items packed contiguously into slots `0..live_items`.
    pub live_items: usize,
    /// Dead/tombstone slots reclaimed from `0..n_used` (excluding the single sentinel slot retained when `live_items == 0`).
    pub reclaimed_slots: usize,
    /// Slot capacity before compaction.
    pub old_capacity: usize,
    /// Slot capacity after compaction.
    pub new_capacity: usize,
    /// Unreachable live items remaining after BFS repair (0 on connected graphs).
    pub unreachable: usize,
    /// Whether the learned effort table was recalibrated from audited live queries (`RELEARN_MIN` or more).
    pub effort_relearned: bool,
}

/// Delete slot `u` and repair the map around it right away:
/// 1. walk to u's own numbers (build space, list size `l`), recording the opened items; then mark u dead;
/// 2. each opened item that links to u drops that link and takes up to `n_replace` of u's alive links (closest to
///    it first, not already linked): `Append` adds them, pruning back to `r` only if over the slots; `Prune` prunes
///    the merged list as a build does; `Occlude` adds each only if no link the item keeps (or has just taken)
///    already reaches that way (alpha * d(y, x) <= d(w, x)). Returns the checks made.
#[allow(clippy::too_many_arguments)]
pub fn delete_repair(
    g: &mut Graph,
    sp: &BuildSpace,
    start: u32,
    u: u32,
    l: usize,
    r: usize,
    alpha: f32,
    n_replace: usize,
    repair: Repair,
    ls: &mut LinkScratch,
) -> u64 {
    let v = sp.row(u);
    let cap = g.capacity();
    let eff_l = l.min(cap.max(1));
    ls.search.visited.begin(cap);
    ls.search.list.reset(eff_l.saturating_add(1));
    ls.search.pool.clear();
    let mut sc = BuildScore { sp: *sp, v };
    let mut checks = seed(g, &mut ls.search.list, &mut ls.search.visited, &[start], &mut sc);
    checks += walk(g, &mut ls.search.list, &mut ls.search.visited, &mut sc, eff_l.saturating_add(1), Some((&mut ls.search.pool, eff_l.saturating_mul(4).saturating_add(64)))).0;
    g.alive[u as usize] = 0;
    let ud: Vec<u32> = g.links(u as usize).to_vec();
    let pool = std::mem::take(&mut ls.search.pool);
    let mut ps = PruneScratch::default();
    for &w in &pool {
        if w == u {
            continue;
        }
        let Some(has) = g.links(w as usize).iter().position(|&x| x == u) else { continue };
        let mut lw: Vec<u32> = g.links(w as usize).to_vec();
        lw.remove(has);
        let mut cand: Vec<(f32, u32)> = Vec::new();
        for &x in &ud {
            if x == w || !g.is_alive(x as usize) || lw.contains(&x) {
                continue;
            }
            cand.push((sp.dist(w, x), x));
            checks += 1;
        }
        cand.sort_by(|a, b| a.0.total_cmp(&b.0));
        let take = n_replace.min(cand.len());
        if repair == Repair::Occlude {
            for &(dx, x) in &cand[..take] {
                if lw.len() >= g.slots {
                    break;
                }
                let mut keep = true;
                for &y in &lw {
                    if !g.is_alive(y as usize) {
                        continue;
                    }
                    checks += 1;
                    let dyx = sp.dist(y, x);
                    if crate::prune::occludes(sp.metric, alpha, dx, dyx) {
                        keep = false;
                        break;
                    }
                }
                if keep {
                    lw.push(x);
                }
            }
        } else if repair == Repair::Append && lw.len() + take <= g.slots {
            lw.extend(cand[..take].iter().map(|c| c.1));
        } else {
            let mut merged = lw.clone();
            merged.extend(cand[..take].iter().map(|c| c.1));
            let md: Vec<f32> = merged.iter().map(|&x| sp.dist(w, x)).collect();
            let mut out = Vec::with_capacity(r);
            prune(sp, &merged, &md, r, alpha, &[], &mut out, &mut ps);
            lw = out;
        }
        g.set_links(w as usize, &lw);
    }
    ls.search.pool = pool;
    g.deg[u as usize] = 0;
    checks
}

/// Remove links that point at dead slots, compacting each row in place to avoid per-node allocations.
pub fn drop_dead_links(g: &mut Graph, nodes: impl Iterator<Item = usize>) {
    let slots = g.slots;
    for w in nodes {
        let base = w * slots;
        let len = g.deg[w] as usize;
        let mut out = 0usize;
        for j in 0..len {
            let x = g.nbrs[base + j];
            if g.alive[x as usize] != 0 {
                g.nbrs[base + out] = x;
                out += 1;
            }
        }
        g.deg[w] = out as u32;
    }
    // extra links (part 3): compact in place, preserving original neighbor order
    if let Some(mut ex) = g.extra.take() {
        let mut new_flat = Vec::with_capacity(ex.flat.len());
        for u in 0..ex.n.len() {
            let k = ex.n[u] as usize;
            if k == 0 || g.alive[u] == 0 {
                ex.at[u] = 0;
                ex.n[u] = 0;
                continue;
            }
            let start = ex.at[u] as usize;
            let off = new_flat.len() as u32;
            for &x in &ex.flat[start..start + k] {
                if g.alive[x as usize] != 0 {
                    new_flat.push(x);
                }
            }
            let kept = new_flat.len() - off as usize;
            ex.at[u] = if kept > 0 { off } else { 0 };
            ex.n[u] = kept as u8;
        }
        ex.flat = new_flat;
        g.extra = Some(ex);
    }
}

impl Index {
    fn prepared_row(&self, x: &[f32]) -> Result<Vec<f32>> {
        if x.len() != self.dim {
            return Err(Error(format!("an item needs {} numbers, got {}", self.dim, x.len())));
        }
        crate::index::check_finite(x, "the item's numbers")?;
        if self.n_used == 0 {
            return Err(Error("build the index before changing it".into()));
        }
        if matches!(self.store, Store::Mapped { .. }) {
            return Err(Error("the full numbers are on SSD (read-only); load with numbers=\"ram\" to change items".into()));
        }
        let mut v = x.to_vec();
        if self.metric == Metric::Cos {
            normalize(&mut v);
        }
        Ok(v)
    }

    /// Room for more items: every per-slot array grows together.
    fn grow(&mut self, capacity: usize) {
        self.graph.grow(capacity);
        self.store.grow(capacity);
        if let Some(f) = &mut self.flipped {
            f.resize(capacity * self.dim, 0.0);
        }
        if let Some(c) = &mut self.codes {
            c.reserve_slots(capacity);
        }
        self.ext.resize(capacity, NO_ID);
    }

    /// A slot for a new item: a free one; else, when 1,000 freed slots wait (or the index is full), clear every
    /// link to a dead slot in one pass and recycle them; else a new slot (growing the index if needed).
    fn new_slot(&mut self) -> u32 {
        if let Some(u) = self.free.pop() {
            return u;
        }
        if !self.pending_free.is_empty()
            && (self.pending_free.len() >= self.s.cleanup_batch
                || self.n_used >= self.graph.capacity()
                || self.n_used >= MAX_SLOTS)
        {
            drop_dead_links(&mut self.graph, 0..self.n_used);
            self.free.append(&mut self.pending_free);
            return self.free.pop().expect("not empty");
        }
        if self.n_used >= self.graph.capacity() {
            let cap = self.graph.capacity();
            self.grow((cap + cap / 4).max(cap + 16).min(MAX_SLOTS));
        }
        self.n_used += 1;
        (self.n_used - 1) as u32
    }

    /// Put numbers `v` (already scaled) in slot `u` and link it in, as one new item of a build batch.
    fn insert_slot(&mut self, u: u32, v: &[f32]) {
        self.ensure_flipped();
        let (d, ui) = (self.dim, u as usize);
        self.store.set(ui, v);
        if let Some(f) = &mut self.flipped {
            Index::flip_into(v, &mut f[ui * d..(ui + 1) * d]);
        }
        self.graph.clear_slot_extra(ui); // a reused slot does not keep the deleted item's extra links
        // If every prior item was deleted, re-root the entry point at this newly inserted slot.
        if !self.graph.is_alive(self.start as usize) {
            self.start = u;
            self.graph.set_links(ui, &[]);
            self.graph.alive[ui] = 1;
            if let Some(c) = &mut self.codes {
                c.set(ui, v);
            }
            return;
        }
        let (r, l, alpha) = (self.s.r, self.s.l_build, self.s.alpha);
        let sp = space_of(&self.flipped, &self.store, d, self.metric);
        let mut ls = std::mem::take(&mut self.link_scratch);
        let mut out = Vec::with_capacity(r);
        let checks = out_links_one(&self.graph, &sp, self.start, u, l, r, alpha, &mut ls, &mut out);
        self.link_scratch = ls;
        self.graph.set_links(ui, &out);
        self.graph.alive[ui] = 1;
        back_links(&mut self.graph, &sp, &[u], r, alpha);
        if let Some(c) = &mut self.codes {
            c.set(ui, v);
        }
        self.change_checks += checks;
    }

    /// Count one change; every `qlinks_refresh_every` changes, redo the question links (when they are on).
    fn note_change(&mut self) {
        self.generation += 1;
        self.changes += 1;
        #[cfg(feature = "research")]
        {
            self.buckets = None;
        }
        let every = self.s.qlinks_refresh_every;
        if every > 0 && self.changes.is_multiple_of(every) && self.train_q.is_some() {
            let c = self.question_links_round();
            self.change_checks += c;
        }
    }

    /// The start moves to the deleted item's first alive neighbour (or, failing that, any alive item),
    /// preferring nonzero rows on directional metrics (`Cos`/`Ip`). When the deleted start was already
    /// zero (e.g. an all-zero directional index), skips the linear scan to avoid `O(n^2 * d)` work.
    fn move_start(&mut self, u: u32) {
        let nonzero = |w: u32| self.metric == Metric::L2 || self.store.row(w as usize).iter().any(|&v| v != 0.0);
        if let Some(&w) = self.graph.links(u as usize).iter().find(|&&w| w != u && self.graph.is_alive(w as usize) && nonzero(w)) {
            self.start = w;
            return;
        }
        if nonzero(u) {
            if let Some(w) = (0..self.n_used as u32).find(|&w| w != u && self.graph.is_alive(w as usize) && nonzero(w)) {
                self.start = w;
                return;
            }
        }
        if let Some(&w) = self.graph.links(u as usize).iter().find(|&&w| w != u && self.graph.is_alive(w as usize)) {
            self.start = w;
            return;
        }
        if let Some(w) = (0..self.n_used as u32).find(|&w| w != u && self.graph.is_alive(w as usize)) {
            self.start = w;
        }
    }

    fn delete_inner(&mut self, id: u64, count_change: bool) -> Result<u32> {
        self.delete_one(id, count_change, true, None)
    }

    fn collect_batch_dup_preds(&self, del_slots: &[u32]) -> HashMap<u32, Vec<u32>> {
        let del_set: HashSet<u32> = del_slots.iter().copied().collect();
        let mut dup_targets: HashSet<u32> = HashSet::new();
        for &u in del_slots {
            let u_row = self.store.row(u as usize);
            if self.graph.links(u as usize).iter().any(|&w| {
                w != u
                    && !del_set.contains(&w)
                    && self.graph.is_alive(w as usize)
                    && crate::index::rows_bit_equal(u_row, self.store.row(w as usize))
            }) {
                dup_targets.insert(u);
            }
        }
        let mut preds: HashMap<u32, Vec<u32>> = HashMap::new();
        if dup_targets.is_empty() {
            return preds;
        }
        for w in 0..self.n_used {
            let w32 = w as u32;
            if !self.graph.is_alive(w) || del_set.contains(&w32) {
                continue;
            }
            for &t in self.graph.links(w) {
                if dup_targets.contains(&t) {
                    preds.entry(t).or_default().push(w32);
                }
            }
        }
        preds
    }

    fn delete_one(
        &mut self,
        id: u64,
        count_change: bool,
        repair_reachability: bool,
        batch_dup_preds: Option<&HashMap<u32, Vec<u32>>>,
    ) -> Result<u32> {
        if matches!(self.store, Store::Mapped { .. }) {
            return Err(Error("the full numbers are on SSD (read-only); load with numbers=\"ram\" to change items".into()));
        }
        let Some(u) = self.slot_of.remove(&id) else {
            return Err(Error(format!("no item with id {id}")));
        };
        self.ensure_flipped();
        // If `u` belongs to an exact-duplicate group, capture its alive bit-identical neighbors and
        // direct predecessors before `delete_repair` so neither bounded-pool misses nor `0.0 <= 0.0`
        // occlusion can sever the duplicate ring. (Zero scan on clean non-duplicate graphs.)
        let dup_nbrs: Vec<u32> = {
            let u_row = self.store.row(u as usize);
            self.graph
                .links(u as usize)
                .iter()
                .copied()
                .filter(|&w| w != u && self.graph.is_alive(w as usize) && crate::index::rows_bit_equal(u_row, self.store.row(w as usize)))
                .collect()
        };
        let owned_preds: Vec<u32>;
        let dup_preds: &[u32] = if dup_nbrs.is_empty() {
            &[]
        } else if let Some(map) = batch_dup_preds {
            map.get(&u).map_or(&[], Vec::as_slice)
        } else {
            owned_preds = (0..self.n_used)
                .filter(|&w| w as u32 != u && self.graph.is_alive(w) && self.graph.links(w).contains(&u))
                .map(|w| w as u32)
                .collect();
            &owned_preds
        };
        if u == self.start {
            self.move_start(u);
        }
        let (r, l, alpha, nr) = (self.s.r, self.s.l_build, self.s.alpha, self.s.n_replace);
        let sp = space_of(&self.flipped, &self.store, self.dim, self.metric);
        let mut ls = std::mem::take(&mut self.link_scratch);
        let checks = delete_repair(&mut self.graph, &sp, self.start, u, l, r, alpha, nr, self.s.repair, &mut ls);
        self.link_scratch = ls;
        self.change_checks += checks;
        let mut repaired_unreachable: Option<usize> = None;
        if !dup_nbrs.is_empty() {
            // Splice every former predecessor of `u` to the ring successor (last duplicate neighbor) and
            // chain `u`'s duplicate neighbors together without blindly overwriting live edges, then run
            // spanning-tree-protected reachability repair (deferred to batch end during `delete_batch`).
            let ring_succ = *dup_nbrs.last().unwrap();
            let slots = self.graph.slots;
            let mut ensure_edge = |src: u32, dst: u32| {
                if src == dst || slots == 0 || !self.graph.is_alive(src as usize) || !self.graph.is_alive(dst as usize) {
                    return;
                }
                let base = src as usize * slots;
                let deg = self.graph.deg[src as usize] as usize;
                let links = &mut self.graph.nbrs[base..base + deg];
                if links.contains(&dst) {
                    return;
                }
                if let Some(pos) = links.iter().position(|&x| x == u) {
                    links[pos] = dst;
                } else if deg < slots {
                    self.graph.nbrs[base + deg] = dst;
                    self.graph.deg[src as usize] = (deg + 1) as u32;
                } else if let Some(pos) = (0..deg).find(|&j| !self.graph.is_alive(self.graph.nbrs[base + j] as usize)) {
                    self.graph.nbrs[base + pos] = dst;
                }
            };
            for &pred in dup_preds {
                ensure_edge(pred, ring_succ);
            }
            if dup_nbrs.len() >= 2 {
                for w in 0..dup_nbrs.len() {
                    ensure_edge(dup_nbrs[w], dup_nbrs[(w + 1) % dup_nbrs.len()]);
                }
            }
            if repair_reachability {
                repaired_unreachable = Some(self.repair_reachability_only());
            }
        }
        self.ext[u as usize] = NO_ID;
        self.pending_free.push(u);
        if count_change {
            self.note_change();
        }
        if let Some(remaining) = repaired_unreachable {
            // Stamp health AFTER `note_change()` increments generation (unless a qlinks refresh already stamped it).
            if self.build_health.as_ref().is_none_or(|h| h.generation != self.generation) {
                self.record_reachability_health(remaining);
            }
        }
        Ok(u)
    }

    /// Add an item. Its id must be new and within `0..=i64::MAX`.
    pub fn add(&mut self, id: u64, x: &[f32]) -> Result<()> {
        if id == NO_ID || id > i64::MAX as u64 {
            return Err(Error("id must be in 0..=i64::MAX".into()));
        }
        if self.n_used >= (1usize << 31) - 1 && self.free.is_empty() && self.pending_free.is_empty() {
            return Err(Error("index has reached maximum slot capacity (2^31 - 1)".into()));
        }
        let v = self.prepared_row(x)?;
        if self.slot_of.contains_key(&id) {
            return Err(Error(format!("id {id} is already in the index; use update")));
        }
        let u = self.new_slot();
        self.ext[u as usize] = id;
        self.slot_of.insert(id, u);
        self.insert_slot(u, &v);
        self.note_change();
        Ok(())
    }

    /// Delete an item: its neighbours are repaired right away and its slot is recycled later.
    pub fn delete(&mut self, id: u64) -> Result<()> {
        if self.n_used == 0 {
            return Err(Error("the index is empty".into()));
        }
        self.delete_inner(id, true).map(|_| ())
    }

    /// Replace an item's numbers: retire the old slot (hiding any unvisited inbound edges until batch cleanup)
    /// and link the new numbers into a clean slot. Counts as one change.
    pub fn update(&mut self, id: u64, x: &[f32]) -> Result<()> {
        let v = self.prepared_row(x)?;
        let _old = self.delete_inner(id, false)?;
        let u = self.new_slot();
        self.ext[u as usize] = id;
        self.slot_of.insert(id, u);
        self.insert_slot(u, &v);
        self.note_change();
        Ok(())
    }

    /// Record `count` mutations in `generation` and `changes`.
    /// Crossing one or more `qlinks_refresh_every` thresholds in a single batch triggers one coalesced refresh round.
    fn note_changes(&mut self, count: usize) {
        if count == 0 {
            return;
        }
        let prev = self.changes;
        self.generation = self.generation.saturating_add(count as u64);
        self.changes = self.changes.saturating_add(count as u64);
        #[cfg(feature = "research")]
        {
            self.buckets = None;
        }
        let every = self.s.qlinks_refresh_every;
        if every > 0 && (prev / every) < (self.changes / every) && self.train_q.is_some() {
            let c = self.question_links_round();
            self.change_checks += c;
        }
    }

    fn check_mutable(&self) -> Result<()> {
        if self.n_used == 0 {
            return Err(Error("build the index before changing it".into()));
        }
        if matches!(self.store, Store::Mapped { .. }) {
            return Err(Error("the full numbers are on SSD (read-only); load with numbers=\"ram\" to change items".into()));
        }
        Ok(())
    }

    fn prepare_batch_vectors<'a>(&self, count: usize, x: &'a [f32]) -> Result<Cow<'a, [f32]>> {
        let expected = count
            .checked_mul(self.dim)
            .ok_or_else(|| Error("batch size overflows vector buffer length".into()))?;
        if x.len() != expected {
            return Err(Error(format!("expected {} floats ({} x {}), got {}", expected, count, self.dim, x.len())));
        }
        crate::index::check_finite(x, "the items' numbers")?;
        if self.metric == Metric::Cos {
            let mut buf = x.to_vec();
            for row in buf.chunks_exact_mut(self.dim) {
                normalize(row);
            }
            Ok(Cow::Owned(buf))
        } else {
            Ok(Cow::Borrowed(x))
        }
    }

    /// Link a batch of prepared `(ids, flat_vecs)` into clean slots using parallel Vamana sub-batches.
    /// Caller must have validated all IDs (distinct, valid range, not present in `slot_of`) and capacity.
    fn insert_batch_slots(&mut self, ids: &[u64], vecs: &[f32], force_reachability: bool) {
        if ids.is_empty() {
            return;
        }
        let k = ids.len();
        let d = self.dim;
        // Recycle pending tombstones once up front whenever this batch needs more slots than `free`,
        // avoiding mid-loop `drop_dead_links` passes and preventing unnecessary growth past `live + k`.
        if !self.pending_free.is_empty() && k > self.free.len() {
            drop_dead_links(&mut self.graph, 0..self.n_used);
            self.free.append(&mut self.pending_free);
        }
        // Pre-grow once if the batch needs fresh slots beyond recycled ones.
        let fresh_needed = k.saturating_sub(self.free.len());
        if self.n_used.saturating_add(fresh_needed) > self.graph.capacity() {
            let need = self.n_used.saturating_add(fresh_needed);
            let cap = self.graph.capacity();
            let grown = (cap + cap / 4).max(need);
            self.grow(grown.min(MAX_SLOTS));
        }

        self.ensure_flipped();
        let mut new_slots = Vec::with_capacity(k);
        for (idx, &id) in ids.iter().enumerate() {
            let u = self.new_slot();
            let ui = u as usize;
            let row = &vecs[idx * d..(idx + 1) * d];
            self.store.set(ui, row);
            if let Some(f) = &mut self.flipped {
                Index::flip_into(row, &mut f[ui * d..(ui + 1) * d]);
            }
            self.graph.clear_slot_extra(ui);
            self.graph.set_links(ui, &[]);
            self.graph.alive[ui] = 0;
            if let Some(c) = &mut self.codes {
                c.set(ui, row);
            }
            self.ext[ui] = id;
            self.slot_of.insert(id, u);
            new_slots.push(u);
        }

        // If every prior item was deleted, seed `self.start` from the batch (preferring a nonzero row on Cos/Ip).
        let mut to_link = new_slots;
        let mut rerooted = false;
        if !self.graph.is_alive(self.start as usize) {
            rerooted = true;
            let pick = if self.metric == Metric::L2 {
                0
            } else {
                to_link
                    .iter()
                    .position(|&u| self.store.row(u as usize).iter().any(|&v| v != 0.0))
                    .unwrap_or(0)
            };
            let root = to_link.remove(pick);
            self.start = root;
            self.graph.alive[root as usize] = 1;
            self.graph.set_links(root as usize, &[]);
        }

        let live_before = self.slot_of.len().saturating_sub(to_link.len()).max(1);
        let mut any_new_unlinked = false;
        let mut any_evicted = false;
        if !to_link.is_empty() {
            let (r, l, alpha, max_batch_frac) = (self.s.r, self.s.l_build, self.s.alpha, self.s.max_batch_frac);
            let start = self.start;
            let sp = space_of(&self.flipped, &self.store, d, self.metric);
            let graph = &mut self.graph;
            let mut checks = 0u64;
            let mut pos = 0usize;
            while pos < to_link.len() {
                let live_now = live_before + pos;
                let bsz = ((max_batch_frac * live_now as f32) as usize).max(1).min(to_link.len() - pos);
                let batch = &to_link[pos..pos + bsz];
                let (outs, c) = out_links_batch(graph, &sp, start, batch, l, r, alpha);
                checks += c;
                for (&u, out) in batch.iter().zip(&outs) {
                    graph.set_links(u as usize, out);
                    graph.alive[u as usize] = 1;
                }
                any_evicted |= back_links_tracked(graph, &sp, batch, r, alpha);
                if !any_new_unlinked {
                    for &u in batch {
                        let has_back = graph.links(u as usize).iter().any(|&t| graph.links(t as usize).contains(&u));
                        if !has_back {
                            any_new_unlinked = true;
                            break;
                        }
                    }
                }
                pos += bsz;
            }
            self.change_checks += checks;
        }

        // Run reachability repair whenever root changed, deletes preceded this batch, back-link pruning
        // evicted an existing edge, or any new item received no back-link. Otherwise reachability cannot degrade.
        let run_reach = rerooted || force_reachability || any_evicted || any_new_unlinked;
        let repaired = if run_reach { Some(self.repair_reachability_only()) } else { None };
        self.note_changes(k);
        if let Some(remaining) = repaired {
            if self.build_health.as_ref().is_none_or(|h| h.generation != self.generation) {
                self.record_reachability_health(remaining);
            }
        }
    }

    /// Add a batch of new items in parallel. Validates all IDs and vectors up front so invalid input
    /// leaves the index completely unchanged.
    pub fn add_batch(&mut self, ids: &[u64], x: &[f32]) -> Result<()> {
        self.check_mutable()?;
        let vecs = self.prepare_batch_vectors(ids.len(), x)?;
        if ids.is_empty() {
            return Ok(());
        }
        if self.slot_of.len().saturating_add(ids.len()) > MAX_SLOTS {
            return Err(Error("index would exceed maximum slot capacity (2^31 - 1)".into()));
        }
        let mut seen = HashSet::with_capacity(ids.len());
        for &id in ids {
            if id == NO_ID || id > i64::MAX as u64 {
                return Err(Error("id must be in 0..=i64::MAX".into()));
            }
            if !seen.insert(id) {
                return Err(Error(format!("duplicate id {id} in batch")));
            }
            if self.slot_of.contains_key(&id) {
                return Err(Error(format!("id {id} is already in the index; use upsert_batch or update")));
            }
        }
        self.insert_batch_slots(ids, &vecs, false);
        Ok(())
    }

    /// Delete a batch of existing items with immediate neighbor repair and a single post-batch
    /// reachability repair. Validates all IDs up front so missing or duplicate IDs leave the index unchanged.
    pub fn delete_batch(&mut self, ids: &[u64]) -> Result<()> {
        self.check_mutable()?;
        if ids.is_empty() {
            return Ok(());
        }
        let mut seen = HashSet::with_capacity(ids.len());
        let mut del_slots = Vec::with_capacity(ids.len());
        for &id in ids {
            if !seen.insert(id) {
                return Err(Error(format!("duplicate id {id} in delete_batch")));
            }
            let Some(&slot) = self.slot_of.get(&id) else {
                return Err(Error(format!("no item with id {id}")));
            };
            del_slots.push(slot);
        }
        let dup_preds = self.collect_batch_dup_preds(&del_slots);
        for &id in ids {
            self.delete_one(id, false, false, Some(&dup_preds))?;
        }
        let remaining = self.repair_reachability_only();
        self.note_changes(ids.len());
        if self.build_health.as_ref().is_none_or(|h| h.generation != self.generation) {
            self.record_reachability_health(remaining);
        }
        Ok(())
    }

    /// Insert new items and replace existing items in one validated batch. Existing IDs retire their
    /// old slots (preventing phantom inbound edges) before all batch vectors are linked in parallel.
    pub fn upsert_batch(&mut self, ids: &[u64], x: &[f32]) -> Result<()> {
        self.check_mutable()?;
        let vecs = self.prepare_batch_vectors(ids.len(), x)?;
        if ids.is_empty() {
            return Ok(());
        }
        let mut seen = HashSet::with_capacity(ids.len());
        let mut existing = Vec::new();
        let mut existing_slots = Vec::new();
        for &id in ids {
            if id == NO_ID || id > i64::MAX as u64 {
                return Err(Error("id must be in 0..=i64::MAX".into()));
            }
            if !seen.insert(id) {
                return Err(Error(format!("duplicate id {id} in batch")));
            }
            if let Some(&slot) = self.slot_of.get(&id) {
                existing.push(id);
                existing_slots.push(slot);
            }
        }
        let net_new = ids.len() - existing.len();
        if self.slot_of.len().saturating_add(net_new) > MAX_SLOTS {
            return Err(Error("index would exceed maximum slot capacity (2^31 - 1)".into()));
        }
        let had_existing = !existing.is_empty();
        if had_existing {
            let dup_preds = self.collect_batch_dup_preds(&existing_slots);
            for id in existing {
                self.delete_one(id, false, false, Some(&dup_preds))?;
            }
        }
        self.insert_batch_slots(ids, &vecs, had_existing);
        Ok(())
    }

    /// Reclaim tombstone slots, strip dead links, repair reachability, renumber live items in BFS order
    /// for cache locality, shrink backing arrays, retrain compressed codes from live vectors (with codec
    /// fidelity check under `Tune::Auto`), drop any lazy Möbius build buffer, and recalibrate learned
    /// effort when audited live queries are available.
    pub fn compact(&mut self) -> Result<CompactReport> {
        self.check_mutable()?;
        let old_capacity = self.graph.capacity();
        let live = self.slot_of.len();

        if live == 0 {
            let reclaimed_slots = self.n_used.saturating_sub(1);
            self.graph.extra = None;
            self.flipped = None;
            self.free.clear();
            self.pending_free.clear();
            self.pending_free.shrink_to_fit();
            self.graph.resize_to(1);
            self.graph.nbrs.fill(0);
            self.store.resize_to(1);
            // Zero the sentinel row so deleted user floats are not retained on disk.
            let zeros = vec![0.0f32; self.dim];
            self.store.set(0, &zeros);
            if let Some(c) = &mut self.codes {
                c.resize_to(1);
                c.set(0, &zeros);
            }
            self.ext.resize(1, NO_ID);
            self.ext.shrink_to_fit();
            self.graph.alive[0] = 0;
            self.graph.deg[0] = 0;
            self.ext[0] = NO_ID;
            self.n_used = 1;
            self.start = 0;
            self.free.push(0);
            self.free.shrink_to_fit();
            *self.item_gap.lock().unwrap_or_else(|e| e.into_inner()) = None;
            self.generation = self.generation.saturating_add(1);
            // Any effort table calibrated before deleting all items is obsolete.
            if self.has_learned_effort() {
                self.publish_learned(None);
            }
            #[cfg(feature = "research")]
            {
                self.buckets = None;
            }
            self.record_reachability_health(0);
            return Ok(CompactReport {
                live_items: 0,
                reclaimed_slots,
                old_capacity,
                new_capacity: 1,
                unreachable: 0,
                effort_relearned: false,
            });
        }

        let reclaimed_slots = self.n_used.saturating_sub(live);
        // Free old compressed codes and lazy Möbius buffer BEFORE renumbering and resizing:
        // avoids permuting discarded code bytes and eliminates 2x peak Codes RAM during `make_codes()`.
        let had_codes = self.codes.take().is_some();
        self.flipped = None;
        drop_dead_links(&mut self.graph, 0..self.n_used);
        let _ = self.repair_reachability_only();
        self.renumber();

        let spare_slots = (live as f32 * self.s.spare).ceil().max(0.0) as usize;
        let new_capacity = live.saturating_add(spare_slots).max(live).min(MAX_SLOTS);

        self.n_used = live;
        self.free.clear();
        self.free.shrink_to_fit();
        self.pending_free.clear();
        self.pending_free.shrink_to_fit();

        self.graph.resize_to(new_capacity);
        self.store.resize_to(new_capacity);
        let shrinking_ext = new_capacity < self.ext.len();
        self.ext.resize(new_capacity, NO_ID);
        if shrinking_ext {
            self.ext.shrink_to_fit();
        }
        // Zero unused neighbor tails when `renumber()` skipped `n < 2`, plus all spare slots so
        // compacted snapshots always pass strict `persist::load()` bounds validation.
        let s = self.graph.slots;
        if live == 1 {
            let k = self.graph.deg[0] as usize;
            self.graph.nbrs[k..s].fill(0);
        }
        self.graph.nbrs[live * s..new_capacity * s].fill(0);
        for u in live..new_capacity {
            self.graph.alive[u] = 0;
            self.graph.deg[u] = 0;
            self.graph.clear_slot_extra(u);
            self.ext[u] = NO_ID;
        }

        // Re-wire exact-duplicate rings and verify reachability on the compacted `0..live` graph,
        // then retrain compressed codes and rerun codec fidelity self-checks under `Tune::Auto`.
        let (class_of, class_reps, unreachable) = self.repair_duplicates_and_reachability();
        if had_codes {
            self.make_codes();
        }
        *self.item_gap.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.generation = self.generation.saturating_add(1);
        #[cfg(feature = "research")]
        {
            self.buckets = None;
        }

        let (codec_probes, initial_codec_recall, initial_codec_zero_hits, codec_fallback, codec_repaired) =
            if self.s.tune == Tune::Auto && self.codes.is_some() {
                self.check_codec_fidelity(&class_of, class_reps)
            } else {
                (0, 1.0, 0.0, None, true)
            };
        if codec_fallback.is_some() {
            if let Some(t) = &mut self.tuning {
                t.chosen_code_bits = self.s.code_bits;
                t.chosen_rerank = self.s.rerank;
            }
        }
        self.build_health = Some(BuildHealth {
            generation: self.generation,
            live_items: live,
            unreachable,
            codec_probes,
            initial_codec_recall,
            initial_codec_zero_hits,
            codec_fallback,
            codec_repaired,
        });

        let effort_relearned = self.has_learned_effort() && self.relearn_effort().is_some();

        Ok(CompactReport {
            live_items: live,
            reclaimed_slots,
            old_capacity,
            new_capacity,
            unreachable,
            effort_relearned,
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::index::{Effort, Index, Settings, Switch};
    use crate::metric::Metric;
    use crate::rng::Rng;

    fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        (0..n * d).map(|_| (r.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).collect()
    }

    fn small_index(x: &[f32], d: usize) -> Index {
        let s = Settings { r: 16, l_build: 48, code_bits: 8, learned_effort: false, question_links: Switch::Off, ..Settings::default() };
        let mut idx = Index::new(d, Metric::Cos, s).unwrap();
        let ids: Vec<u64> = (0..(x.len() / d) as u64).collect();
        idx.build(x, &ids, None).unwrap();
        idx
    }

    #[test]
    fn deleted_items_are_never_returned_and_updates_use_new_numbers() {
        let d = 24;
        let x = data(3000, d, 3);
        let q = data(50, d, 4);
        let mut idx = small_index(&x, d);
        let gone: Vec<u64> = (0..400).step_by(2).collect();
        for &i in &gone {
            idx.delete(i).unwrap();
        }
        // move item 1 onto question 0: it must now come back first for question 0
        idx.update(1, &q[..d]).unwrap();
        let out = idx.search(&q, 10, Effort::List(200)).unwrap();
        assert!(out.ids.iter().all(|i| !gone.contains(&(*i as u64))));
        assert_eq!(out.ids[0], 1);
        assert!(out.dists[0].abs() < 1e-4);
        // the deleted ids can no longer be deleted or updated; a deleted id can be added again
        assert!(idx.delete(0).is_err());
        assert!(idx.update(0, &q[..d]).is_err());
        idx.add(0, &q[d..2 * d]).unwrap();
        let out = idx.search(&q[d..2 * d], 1, Effort::List(100)).unwrap();
        assert_eq!(out.ids[0], 0);
    }

    #[test]
    fn freed_slots_are_recycled_and_the_index_grows_when_full() {
        let d = 16;
        let x = data(1200, d, 5);
        let mut idx = small_index(&x, d);
        idx.s.cleanup_batch = 100;
        for i in 0..150u64 {
            idx.delete(i).unwrap();
        }
        let used = idx.n_used;
        let extra = data(150, d, 6);
        for j in 0..150usize {
            idx.add(10_000 + j as u64, &extra[j * d..(j + 1) * d]).unwrap();
        }
        assert!(idx.n_used < used + 150, "slots were recycled ({} used before, {} after)", used, idx.n_used);
        // past capacity: the index grows instead of failing
        let more = data(400, d, 7);
        for j in 0..400usize {
            idx.add(20_000 + j as u64, &more[j * d..(j + 1) * d]).unwrap();
        }
        assert_eq!(idx.stats().items, 1200 - 150 + 150 + 400);
        assert_eq!(idx.stats().unreachable, 0);
    }

    #[test]
    fn every_repair_keeps_deleted_items_out_and_finds_about_what_a_fresh_build_finds() {
        use crate::index::Repair;
        let d = 16;
        let x = data(4000, d, 8);
        let q = data(100, d, 9);
        let mut truth = Vec::new();
        for qi in q.chunks(d) {
            let mut all: Vec<(f32, u64)> = (1000..4000u64).map(|i| (Metric::Cos.distance(qi, &x[i as usize * d..(i as usize + 1) * d]), i)).collect();
            all.sort_by(|a, b| a.0.total_cmp(&b.0));
            truth.push(all[..10].iter().map(|a| a.1).collect::<Vec<_>>());
        }
        let found = |ids: &[i64], off: i64| -> usize {
            ids.chunks(10).zip(&truth).map(|(f, t)| f.iter().filter(|&&i| i >= 0 && t.contains(&((i + off) as u64))).count()).sum()
        };
        let fresh = small_index(&x[1000 * d..], d);
        let fresh_found = found(&fresh.search(&q, 10, Effort::List(100)).unwrap().ids, 1000);
        for repair in [Repair::Append, Repair::Prune, Repair::Occlude] {
            let mut idx = small_index(&x, d);
            idx.s.repair = repair;
            for i in 0..1000u64 {
                idx.delete(i).unwrap();
            }
            let out = idx.search(&q, 10, Effort::List(100)).unwrap();
            assert!(out.ids.iter().all(|&i| i >= 1000), "{repair:?}: a deleted item came back");
            let got = found(&out.ids, 0);
            assert!(got + 60 >= fresh_found, "{repair:?}: {got} of 1000, a fresh build {fresh_found}");
        }
    }

    #[test]
    fn update_retires_old_slot_preventing_phantom_inbound_edges() {
        let (n, d) = (500, 12);
        let x = data(n, d, 801);
        let mut idx = small_index(&x, d);
        idx.s.cleanup_batch = 1_000;
        let old_slot = idx.slot_of[&42];
        let far = vec![100.0f32; d];
        idx.update(42, &far).unwrap();
        let new_slot = idx.slot_of[&42];
        assert_ne!(old_slot, new_slot, "update must retire old slot instead of reviving it with uncleaned inbound edges");
        assert!(!idx.graph.is_alive(old_slot as usize), "retired slot must remain dead until batch cleanup");
        assert!(idx.graph.is_alive(new_slot as usize));
        let out = idx.search(&far, 1, Effort::List(40)).unwrap();
        assert_eq!(out.ids[0], 42);
        idx.check_invariants();
    }

    #[test]
    fn update_preserves_ip_mobius_ranking_and_invariants() {
        let (n, d) = (400, 12);
        let x = data(n, d, 802);
        let s = Settings { r: 16, l_build: 48, code_bits: 8, learned_effort: false, question_links: Switch::Off, ..Settings::default() };
        let mut idx = Index::new(d, Metric::Ip, s).unwrap();
        let ids: Vec<u64> = (0..n as u64).collect();
        idx.build(&x, &ids, None).unwrap();
        assert!(idx.flipped.is_none(), "Möbius build space must be dropped after build");

        let old_slot = idx.slot_of[&17];
        // Update ID 17 to a strong directional vector; independent IP oracle expects dist == -dot(q, new_v).
        let new_v: Vec<f32> = (0..d).map(|i| if i == 0 { 10.0 } else { 0.25 }).collect();
        let q: Vec<f32> = (0..d).map(|i| if i == 0 { 2.0 } else { 0.0 }).collect();
        let expected_dist = -20.0f32;

        idx.update(17, &new_v).unwrap();
        assert_ne!(idx.slot_of[&17], old_slot, "IP update must retire old slot");
        assert!(!idx.graph.is_alive(old_slot as usize));
        idx.check_invariants();

        let out = idx.search(&q, 5, Effort::List(80)).unwrap();
        assert_eq!(out.ids[0], 17, "updated IP item must rank #1");
        assert!((out.dists[0] - expected_dist).abs() < 1e-4, "IP dist {} != {expected_dist}", out.dists[0]);
    }

    #[test]
    fn batch_mutations_are_atomic_on_error_and_preserve_recall_and_reachability() {
        let (n, d) = (300, 16);
        let x = data(n, d, 901);
        let mut idx = small_index(&x, d);

        // Atomic validation: conflicting ID, duplicate ID in batch, or NaN must leave len/generation unchanged.
        let gen0 = idx.generation;
        assert!(idx.add_batch(&[500, 10], &data(2, d, 902)).is_err());
        assert!(idx.add_batch(&[500, 500], &data(2, d, 903)).is_err());
        let mut bad_x = data(2, d, 904);
        bad_x[d + 3] = f32::NAN;
        assert!(idx.add_batch(&[500, 501], &bad_x).is_err());
        assert!(idx.delete_batch(&[0, 999_999]).is_err());
        assert!(idx.delete_batch(&[0, 0]).is_err());
        assert!(idx.upsert_batch(&[10, 10], &data(2, d, 905)).is_err());
        assert_eq!(idx.len(), n);
        assert_eq!(idx.generation, gen0);
        idx.check_invariants();

        // Empty batches are clean no-ops.
        idx.add_batch(&[], &[]).unwrap();
        idx.delete_batch(&[]).unwrap();
        idx.upsert_batch(&[], &[]).unwrap();
        assert_eq!(idx.len(), n);

        // Add 60 new items including 10 exact duplicates; all must be reachable (0 unreachable).
        let mut extra_x = data(60, d, 906);
        let dup_row = extra_x[0..d].to_vec();
        for j in 1..10 {
            extra_x[j * d..(j + 1) * d].copy_from_slice(&dup_row);
        }
        let add_ids: Vec<u64> = (1000..1060).collect();
        idx.add_batch(&add_ids, &extra_x).unwrap();
        assert_eq!(idx.len(), n + 60);
        assert_eq!(idx.stats().unreachable, 0);
        idx.check_invariants();

        // Delete 50 items in one batch, then upsert 20 existing + 20 new items in one batch.
        let del_ids: Vec<u64> = (0..50).collect();
        idx.delete_batch(&del_ids).unwrap();
        assert_eq!(idx.len(), n + 10);
        idx.check_invariants();

        let upsert_ids: Vec<u64> = (50..70).chain(2000..2020).collect();
        let mut upsert_x = data(40, d, 907);
        let probe: Vec<f32> = (0..d).map(|j| if j == 0 { 1.0 } else { 0.0 }).collect();
        upsert_x[0..d].copy_from_slice(&probe); // ID 50 updated to exact probe
        idx.upsert_batch(&upsert_ids, &upsert_x).unwrap();
        assert_eq!(idx.len(), n + 30);
        assert_eq!(idx.stats().unreachable, 0);
        idx.check_invariants();

        let out = idx.search(&probe, 5, Effort::List(120)).unwrap();
        assert_eq!(out.ids[0], 50);
        assert!(out.ids.iter().all(|&id| !del_ids.contains(&(id as u64))));
    }

    #[test]
    fn compact_reclaims_memory_preserves_ids_and_recovers_from_delete_all() {
        let (n, d) = (600, 16);
        let x = data(n, d, 950);
        let tq = data(120, d, 951);
        for metric in [Metric::Cos, Metric::Ip, Metric::L2] {
            let s = Settings {
                r: 12,
                l_build: 32,
                code_bits: 8,
                effort_questions: 100,
                question_links: Switch::Off,
                cleanup_batch: 10_000, // hold tombstones so compact() has plenty to reclaim
                ..Settings::default()
            };
            let mut idx = Index::new(d, metric, s).unwrap();
            let ids: Vec<u64> = (0..n as u64).map(|i| i * 3 + 10).collect();
            idx.build(&x, &ids, Some(&tq)).unwrap();
            let mem_before = idx.memory().total;

            // Delete 70% of items, keeping 180 live items.
            let del: Vec<u64> = ids[..420].to_vec();
            idx.delete_batch(&del).unwrap();
            assert_eq!(idx.len(), 180);

            let rep = idx.compact().unwrap();
            idx.check_invariants();
            assert_eq!(rep.live_items, 180);
            assert_eq!(rep.reclaimed_slots, 420);
            assert!(rep.new_capacity < rep.old_capacity, "{metric:?}: expected shrink {} < {}", rep.new_capacity, rep.old_capacity);
            assert_eq!(rep.unreachable, 0);
            // No audited queries yet -> effort_relearned must stay false rather than leaking train_q.
            assert!(!rep.effort_relearned, "{metric:?}: no audited queries yet");
            assert!(idx.memory().total < mem_before, "{metric:?}: RAM should shrink after 70% delete + compact");
            assert!(idx.flipped.is_none(), "{metric:?}: compact should drop lazy Möbius buffer");

            // Snapshot saved after compaction MUST reload cleanly (trailing unused neighbor slots zeroed).
            let dir = std::env::temp_dir().join(format!("vindex-compact-test-{metric:?}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            idx.save(&dir).unwrap();
            let loaded = Index::load(&dir, crate::persist::Numbers::Ram).unwrap();
            assert_eq!(loaded.len(), 180);
            let _ = std::fs::remove_dir_all(&dir);

            // Every surviving ID remains searchable with exact match.
            let sample_id = ids[500];
            let sample_vec = &x[500 * d..501 * d];
            let out = idx.search(sample_vec, 5, Effort::Target(0.95)).unwrap();
            assert!(out.ids.iter().all(|&id| !del.contains(&(id as u64))));
            if metric != Metric::Ip {
                assert_eq!(out.ids[0], sample_id as i64);
            }

            // Delete all remaining items, compact to 1 slot, verify save/load & idempotence, then recover with 1000x shifted scale.
            let rest: Vec<u64> = ids[420..].to_vec();
            idx.delete_batch(&rest).unwrap();
            let empty_rep = idx.compact().unwrap();
            idx.check_invariants();
            assert_eq!(empty_rep.live_items, 0);
            assert_eq!(empty_rep.reclaimed_slots, 179);
            assert_eq!(empty_rep.new_capacity, 1);
            assert!(!idx.has_learned_effort(), "{metric:?}: empty compact should clear obsolete effort table");
            assert_eq!(idx.len(), 0);
            assert_eq!(idx.search(sample_vec, 5, Effort::List(20)).unwrap().hits(0).count(), 0);

            // Second compact on already-compacted empty index must be idempotent (0 reclaimed slots) and save/load cleanly.
            let empty_rep2 = idx.compact().unwrap();
            assert_eq!(empty_rep2.reclaimed_slots, 0);
            let dir_empty = std::env::temp_dir().join(format!("vindex-compact-empty-{metric:?}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir_empty);
            idx.save(&dir_empty).unwrap();
            let loaded_empty = Index::load(&dir_empty, crate::persist::Numbers::Ram).unwrap();
            assert_eq!(loaded_empty.len(), 0);
            let _ = std::fs::remove_dir_all(&dir_empty);

            let shifted: Vec<f32> = data(32, d, 952).into_iter().map(|v| v * 1000.0 + 500.0).collect();
            let new_ids: Vec<u64> = (777..777 + 32).collect();
            idx.add_batch(&new_ids, &shifted).unwrap();
            idx.compact().unwrap(); // retrains codes to the new 1000x scale
            idx.check_invariants();
            assert_eq!(idx.len(), 32);
            assert_eq!(idx.stats().unreachable, 0);
            if metric == Metric::L2 {
                let probe = &shifted[0..d];
                let out = idx.search(probe, 1, Effort::List(32)).unwrap();
                assert_eq!(out.ids[0], 777);
            }
        }
    }

    #[test]
    fn round2_regressions_codec_fidelity_r2_delete_batch_item_gap_and_sentinel() {
        // 1. Codex P0: adding a huge outlier + compact() under Tune::Auto must rerun codec fidelity
        //    check and fall back to exact walk so recall@1 stays 512/512 (not 50/512).
        let x: Vec<f32> = (0..512).map(|i| i as f32).collect();
        let ids: Vec<u64> = (0..512).collect();
        let mut idx = Index::new(1, Metric::L2, Settings::default()).unwrap();
        idx.build(&x, &ids, None).unwrap();
        idx.add_batch(&[512], &[1e8]).unwrap();
        idx.compact().unwrap();
        assert_eq!(idx.settings().code_bits, 0, "compact must fall back to exact walk on outlier collapse");
        let out = idx.search(&x, 1, Effort::List(64)).unwrap();
        let exact_hits = out.ids.iter().enumerate().filter(|&(i, &id)| id == i as i64).count();
        assert_eq!(exact_hits, 512, "expected 512/512 recall@1 after outlier add_batch + compact");

        // 2. Codex P1 #1: tight r=2 graph batch deletion must keep surviving items reachable.
        let x128: Vec<f32> = (0..128).map(|i| i as f32).collect();
        let ids128: Vec<u64> = (0..128).collect();
        let s_tight = Settings { r: 2, l_build: 8, code_bits: 0, learned_effort: false, ..Settings::default() };
        let mut idx2 = Index::new(1, Metric::L2, s_tight.clone()).unwrap();
        idx2.build(&x128, &ids128, None).unwrap();
        let del: Vec<u64> = (1..127).collect();
        idx2.delete_batch(&del).unwrap();
        idx2.check_invariants();
        assert_eq!(idx2.stats().unreachable, 0);
        let out2 = idx2.search(&[127.0], 2, Effort::List(16)).unwrap();
        assert_eq!(out2.ids[0], 127);

        // 3. Codex P1 #2: compact() invalidates cached item_gap after scale shift.
        let mut idx3 = Index::new(4, Metric::L2, Settings { r: 8, l_build: 16, code_bits: 8, learned_effort: false, ..Settings::default() }).unwrap();
        let base_x: Vec<f32> = data(32, 4, 303);
        let base_ids: Vec<u64> = (0..32).collect();
        idx3.build(&base_x, &base_ids, None).unwrap();
        let gap_before = idx3.item_gap().unwrap();
        let big_x: Vec<f32> = base_x.iter().map(|&v| v * 1000.0).collect();
        idx3.upsert_batch(&base_ids, &big_x).unwrap();
        idx3.compact().unwrap();
        let gap_after = idx3.item_gap().unwrap();
        assert!(gap_after > gap_before * 100.0, "expected refreshed L2 item_gap ({gap_after} vs {gap_before})");

        // 4. Codex P1 #3 + Gemini P1-3: compacted-empty index zeroes sentinel vector and emits no rebuild diagnostic.
        idx3.delete_batch(&base_ids).unwrap();
        idx3.compact().unwrap();
        assert!(idx3.store.row(0).iter().all(|&v| v == 0.0), "empty sentinel must not retain deleted floats");
        assert!(
            idx3.diagnostics().iter().all(|d| !d.what.contains("compact") && !d.what.contains("Rebuild")),
            "compacted-empty index must not emit tombstone diagnostic: {:?}",
            idx3.diagnostics()
        );

        // 5. Gemini P0-3: duplicate-heavy delete_batch preserves connectivity cleanly.
        let mut dup_x = Vec::with_capacity(200 * 4);
        for i in 0..200 {
            let bucket = (i / 10) as f32;
            dup_x.extend_from_slice(&[bucket, bucket + 1.0, bucket + 2.0, bucket + 3.0]);
        }
        let dup_ids: Vec<u64> = (0..200).collect();
        let mut idx4 = Index::new(4, Metric::L2, Settings { r: 8, l_build: 24, code_bits: 8, learned_effort: false, ..Settings::default() }).unwrap();
        idx4.build(&dup_x, &dup_ids, None).unwrap();
        let dup_del: Vec<u64> = (0..200).filter(|i| i % 2 == 0).collect();
        idx4.delete_batch(&dup_del).unwrap();
        idx4.check_invariants();
        assert_eq!(idx4.stats().unreachable, 0);

        // 6. Codex R2 sign-off P0: small add_batch whose back-link pruning evicts an existing edge
        //    on a tight r=2 graph must trigger reachability repair and keep 128/128 recall@1.
        let mut line2 = vec![0.0f32; 128 * 2];
        for i in 0..128 {
            line2[i * 2] = i as f32;
        }
        let mut idx5 = Index::new(2, Metric::L2, s_tight).unwrap();
        idx5.build(&line2, &ids128, None).unwrap();
        idx5.add_batch(&[128, 129], &[63.0, 0.5, 63.0, -0.5]).unwrap();
        idx5.check_invariants();
        assert_eq!(idx5.stats().unreachable, 0);
        let out5 = idx5.search(&line2, 1, Effort::List(130)).unwrap();
        let hits5 = out5.ids.iter().enumerate().filter(|&(i, &id)| id == i as i64).count();
        assert_eq!(hits5, 128, "expected 128/128 recall@1 after tight r=2 add_batch");
    }
}
