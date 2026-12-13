//! Incremental mutations: add, delete with immediate neighbor repair, and in-place-ID updates.

use crate::build::{back_links, out_links_one, LinkScratch};
use crate::graph::Graph;
use crate::index::{space_of, Error, Index, Repair, Result, NO_ID};
use crate::metric::{normalize, Metric};
use crate::prune::{prune, BuildSpace, PruneScratch};
use crate::score::BuildScore;
use crate::search::{seed, walk};
use crate::store::Store;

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
        if !self.pending_free.is_empty() && (self.pending_free.len() >= self.s.cleanup_batch || self.n_used >= self.graph.capacity()) {
            drop_dead_links(&mut self.graph, 0..self.n_used);
            self.free.append(&mut self.pending_free);
            return self.free.pop().expect("not empty");
        }
        if self.n_used >= self.graph.capacity() {
            let cap = self.graph.capacity();
            self.grow((cap + cap / 4).max(cap + 16));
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
        let dup_preds: Vec<u32> = if !dup_nbrs.is_empty() {
            (0..self.n_used)
                .filter(|&w| w as u32 != u && self.graph.is_alive(w) && self.graph.links(w).contains(&u))
                .map(|w| w as u32)
                .collect()
        } else {
            Vec::new()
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
            // spanning-tree-protected reachability repair so neither splicing nor delete_repair can
            // disconnect any surviving item on duplicate-heavy graphs.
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
            for &pred in &dup_preds {
                ensure_edge(pred, ring_succ);
            }
            if dup_nbrs.len() >= 2 {
                for w in 0..dup_nbrs.len() {
                    ensure_edge(dup_nbrs[w], dup_nbrs[(w + 1) % dup_nbrs.len()]);
                }
            }
            repaired_unreachable = Some(self.repair_reachability_only());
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
}
