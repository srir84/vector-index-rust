//! The walk (DESIGN.md section 4): a list sorted by distance; open the closest entry not yet opened,
//! add its unseen alive links, repeat until every entry within the limit is opened.

use crate::graph::Graph;
use crate::score::Score;

/// One list entry: a distance, and a slot whose top bit marks "opened". Kept together so that making room for a
/// new entry moves one array, not three.
#[derive(Clone, Copy, Default)]
struct Entry {
    d: f32,
    tag: u32,
}

const OPENED: u32 = 1 << 31;

/// The walk's list. Equal distances keep arrival order (first come, first kept) so flat-score regions
/// terminate cleanly instead of endlessly evicting earlier ties. Slots must be below 2^31 (the top bit is
/// the "opened" mark).
#[derive(Default)]
pub struct SortedList {
    e: Vec<Entry>,
    pub size: usize,
    cap: usize,
    /// Every entry before `cursor` is opened (lets us skip the prototype's rescan from the top).
    cursor: usize,
    heaps: BeamHeaps,
}

impl SortedList {
    pub fn reset(&mut self, cap: usize) {
        if self.e.len() < cap + 1 {
            self.e.resize(cap + 1, Entry::default());
        }
        self.size = 0;
        self.cap = cap;
        self.cursor = 0;
    }

    /// Slot of entry `j`.
    #[inline]
    pub fn id(&self, j: usize) -> u32 {
        self.e[j].tag & !OPENED
    }

    /// Distance of entry `j`.
    #[inline]
    pub fn dist(&self, j: usize) -> f32 {
        self.e[j].d
    }

    /// Keep at most `cap` entries from now on. Results are unchanged as long as `cap` is at least every later
    /// walk limit and every entry the answer reads: the first `cap` entries are the same either way, and an
    /// entry past them can only move further back.
    pub fn shrink_cap(&mut self, cap: usize) {
        if cap < self.cap {
            self.cap = cap;
            self.size = self.size.min(cap);
            self.cursor = self.cursor.min(self.size);
        }
    }

    /// Reclaim oversized TLS buffers after unusually large queries without thrashing ordinary searches.
    pub(crate) fn shrink_if_large(&mut self) {
        if self.e.capacity() > 4096 {
            self.cap = 0;
            self.size = 0;
            self.cursor = 0;
            self.e.clear();
            self.e.shrink_to(1024);
        }
    }

    #[inline]
    pub fn insert(&mut self, d: f32, id: u32) {
        debug_assert!(id < OPENED);
        let size = self.size;
        if d.is_nan() {
            if size < self.cap {
                self.e[size] = Entry { d, tag: id };
                self.size = size + 1;
            }
            return;
        }
        if size == self.cap && d >= self.e[size - 1].d {
            return;
        }
        let lo = upper_bound(&self.e[..size], d);
        let last = if size < self.cap { size } else { self.cap - 1 };
        if last > lo {
            self.e.copy_within(lo..last, lo + 1);
        }
        self.e[lo] = Entry { d, tag: id };
        if size < self.cap {
            self.size += 1;
        }
        if lo < self.cursor {
            self.cursor = lo;
        }
    }

    /// Position of the closest unopened entry among the first `limit`, if any.
    #[inline]
    pub fn next_to_open(&mut self, limit: usize) -> Option<usize> {
        while self.cursor < self.size && self.e[self.cursor].tag & OPENED != 0 {
            self.cursor += 1;
        }
        if self.cursor < self.size.min(limit) {
            Some(self.cursor)
        } else {
            None
        }
    }

    /// Mark entry `j` opened and return its slot.
    #[inline]
    fn open(&mut self, j: usize) -> u32 {
        self.e[j].tag |= OPENED;
        self.e[j].tag & !OPENED
    }
}

/// First position whose distance is strictly above `d`, by halving without unpredictable branches.
#[inline]
fn upper_bound(e: &[Entry], d: f32) -> usize {
    if e.is_empty() {
        return 0;
    }
    let (mut lo, mut n) = (0usize, e.len());
    while n > 1 {
        let half = n / 2;
        lo = if e[lo + half].d <= d { lo + half } else { lo };
        n -= half;
    }
    lo + (e[lo].d <= d) as usize
}

/// "Seen in this search" marks, reset by bumping a stamp instead of clearing the array.
#[derive(Default)]
pub struct Visited {
    stamp: u8,
    marks: Vec<u8>,
}

impl Visited {
    pub fn begin(&mut self, n: usize) {
        if self.marks.len() < n {
            self.marks.resize(n, 0);
        }
        self.stamp = self.stamp.wrapping_add(1);
        if self.stamp == 0 {
            self.marks.iter_mut().for_each(|m| *m = 0);
            self.stamp = 1;
        }
    }

    #[inline]
    pub fn seen(&self, i: u32) -> bool {
        self.marks[i as usize] == self.stamp
    }

    #[inline]
    pub fn mark(&mut self, i: u32) {
        self.visit(i);
    }

    /// Return whether this slot is new to the current generation.
    #[inline]
    fn visit(&mut self, i: u32) -> bool {
        std::mem::replace(&mut self.marks[i as usize], self.stamp) != self.stamp
    }
}

/// Working memory for the re-check.
#[derive(Default)]
pub struct Rerank {
    ids: Vec<u32>,
    d: Vec<f32>,
    order: Vec<u64>,
}

/// Lightweight scratch for filtered graph walks (reused per thread, shrunk when oversized).
#[derive(Default)]
pub(crate) struct FilteredScratch {
    slots: Vec<u32>,
    kept: std::collections::BinaryHeap<u64>,
    pending: std::collections::BinaryHeap<std::cmp::Reverse<u64>>,
    allowed: std::collections::BinaryHeap<u64>,
}

impl FilteredScratch {
    pub fn shrink_if_large(&mut self) {
        if self.slots.capacity() > 4096 {
            self.slots.clear();
            self.slots.shrink_to(1024);
        }
        if self.kept.capacity() > 4096 {
            self.kept.clear();
            self.kept.shrink_to(1024);
        }
        if self.pending.capacity() > 4096 {
            self.pending.clear();
            self.pending.shrink_to(1024);
        }
        if self.allowed.capacity() > 4096 {
            self.allowed.clear();
            self.allowed.shrink_to(1024);
        }
    }
}

/// Per-thread working memory, reused across searches.
#[derive(Default)]
pub struct Scratch {
    pub list: SortedList,
    pub(crate) filtered: FilteredScratch,
    pub visited: Visited,
    /// Items opened by the walk (only recorded when building or deleting).
    pub pool: Vec<u32>,
    pub prep: crate::codes::Prepared,
    pub rerank: Rerank,
}

/// Compact internal slot-indexed bitset (1 bit per slot) for filtered search.
pub(crate) struct SlotMask {
    bits: Vec<u64>,
}

impl SlotMask {
    pub fn try_new(n_slots: usize) -> Option<Self> {
        let words = n_slots.div_ceil(64);
        let mut bits = Vec::new();
        bits.try_reserve_exact(words).ok()?;
        bits.resize(words, 0);
        Some(SlotMask { bits })
    }

    /// Set `slot` in the mask; returns `true` if it was newly set (not a duplicate).
    #[inline]
    pub fn insert(&mut self, slot: u32) -> bool {
        let idx = slot as usize;
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        let prev = self.bits[word];
        self.bits[word] = prev | bit;
        (prev & bit) == 0
    }

    #[inline]
    pub fn contains(&self, slot: u32) -> bool {
        let idx = slot as usize;
        let word = idx >> 6;
        word < self.bits.len() && (self.bits[word] & (1u64 << (idx & 63))) != 0
    }

    /// Iterate all set slot indices in ascending order without allocating.
    pub fn iter_slots(&self) -> impl Iterator<Item = u32> + '_ {
        self.bits.iter().enumerate().flat_map(|(wi, &w0)| {
            let base = (wi as u32) << 6;
            let mut w = w0;
            std::iter::from_fn(move || {
                if w == 0 {
                    None
                } else {
                    let tz = w.trailing_zeros();
                    w &= w - 1;
                    Some(base + tz)
                }
            })
        })
    }
}

/// Put the start items in the list. Returns the checks made.
pub fn seed<S: Score>(g: &Graph, list: &mut SortedList, visited: &mut Visited, starts: &[u32], sc: &mut S) -> u64 {
    let mut checks = 0;
    for &s in starts {
        if visited.seen(s) {
            continue;
        }
        visited.mark(s);
        let d = sc.one(s);
        checks += 1;
        let _ = g;
        list.insert(d, s);
    }
    checks
}

/// Open entries until every entry among the first `limit` is opened. Returns (checks, hops).
/// When `pool` is given, opened items are recorded in it (at most `pool_cap`), for building links.
///
/// For each opened item, its new links are all asked to start loading (`fetch`) and then all scored (`many`)
/// before any goes into the list, so their memory reads overlap and the distance work of one does not wait on the
/// list work of another. The same items go into the list in the same order with the same distances as scoring
/// and inserting them one at a time, so results and checks are unchanged.
#[inline]
pub fn walk<S: Score>(
    g: &Graph,
    list: &mut SortedList,
    visited: &mut Visited,
    sc: &mut S,
    limit: usize,
    pool: Option<(&mut Vec<u32>, usize)>,
) -> (u64, u64) {
    walk_with::<S, true>(g, list, visited, sc, limit, pool)
}

/// `walk`, with `CHECK_ALIVE` false when no link can lead to a deleted item (no slot in use is deleted): each link
/// then costs one lookup (seen?) instead of two (seen? alive?), with the same results.
#[inline]
pub fn walk_with<S: Score, const CHECK_ALIVE: bool>(
    g: &Graph,
    list: &mut SortedList,
    visited: &mut Visited,
    sc: &mut S,
    limit: usize,
    mut pool: Option<(&mut Vec<u32>, usize)>,
) -> (u64, u64) {
    let (mut checks, mut hops) = (0u64, 0u64);
    let mut fresh = [0u32; 256];
    let mut fd = [0f32; 256];
    while let Some(pos) = list.next_to_open(limit) {
        let node = list.open(pos);
        hops += 1;
        if let Some((p, cap)) = pool.as_mut() {
            if p.len() < *cap {
                p.push(node);
            }
        }
        // its links, then its extra links (popular items only: DESIGN.md section 22)
        for links in [g.links(node as usize), g.extra_links(node as usize)] {
            let mut done = 0;
            while done < links.len() {
                // in chunks of up to 256 links (lists are at most the slot count, 41 by default)
                let chunk = &links[done..(done + fresh.len()).min(links.len())];
                done += chunk.len();
                // keep the links not seen yet and not deleted, without a branch per link so the reads overlap;
                // marking a deleted item as seen changes nothing (it is skipped either way)
                let mut m = 0;
                for &c in chunk {
                    let take = visited.visit(c) & (!CHECK_ALIVE || g.is_alive(c as usize));
                    fresh[m] = c;
                    m += take as usize;
                }
                for &c in &fresh[..m] {
                    sc.fetch(c);
                }
                sc.many(&fresh[..m], &mut fd[..m]);
                for j in 0..m {
                    list.insert(fd[j], fresh[j]);
                }
                checks += m as u64;
            }
        }
        // start loading the link lists of the next two items the walk is likely to open
        if let Some(next) = list.next_to_open(limit) {
            g.prefetch_links(list.id(next) as usize);
            let end = list.size.min(limit);
            let mut j = next + 1;
            while j < end && list.e[j].tag & OPENED != 0 {
                j += 1;
            }
            if j < end {
                g.prefetch_links(list.id(j) as usize);
            }
        }
    }
    (checks, hops)
}

/// Encode `(dist, slot_or_seq)` into a totally ordered `u64` key (smaller distance first; NaN last).
#[inline]
pub(crate) fn pack_dist_key(d: f32, tag: u32) -> u64 {
    let ord = if d.is_nan() {
        u32::MAX
    } else {
        let bits = if d == 0.0 { 0u32 } else { d.to_bits() };
        if bits >> 31 == 0 { bits ^ (1 << 31) } else { !bits }
    };
    (u64::from(ord) << 32) | u64::from(tag)
}

/// Decode a key packed with [`pack_dist_key`].
#[inline]
pub(crate) fn unpack_dist_key(key: u64) -> (f32, u32) {
    let ord = (key >> 32) as u32;
    let d = if ord == u32::MAX {
        f32::NAN
    } else {
        let bits = if ord >> 31 != 0 { ord ^ (1 << 31) } else { !ord };
        f32::from_bits(bits)
    };
    (d, key as u32)
}

/// Filtered Vamana walk using `O(log L)` heaps and rolling prefetch lookahead: traverses all alive vertices
/// (so disallowed vertices still act as navigation bridges) while collecting up to `collect_cap` best
/// allowed vertices into `out_list` (sorted ascending by distance). Returns total checks made.
#[allow(clippy::too_many_arguments)]
pub(crate) fn walk_filtered<S: Score, const CHECK_ALIVE: bool>(
    g: &Graph,
    start: u32,
    fs: &mut FilteredScratch,
    out_list: &mut SortedList,
    visited: &mut Visited,
    mask: &SlotMask,
    sc: &mut S,
    limit: usize,
    collect_cap: usize,
) -> u64 {
    fs.slots.clear();
    fs.kept.clear();
    fs.pending.clear();
    fs.allowed.clear();

    let push_nav = |fs: &mut FilteredScratch, id: u32, d: f32, limit: usize| {
        let seq = fs.slots.len() as u32;
        let key = pack_dist_key(d, seq);
        if fs.kept.len() < limit {
            fs.slots.push(id);
            fs.kept.push(key);
            fs.pending.push(std::cmp::Reverse(key));
        } else if let Some(mut worst) = fs.kept.peek_mut() {
            if key < *worst {
                fs.slots.push(id);
                *worst = key;
                fs.pending.push(std::cmp::Reverse(key));
            }
        }
    };
    let push_allowed = |allowed: &mut std::collections::BinaryHeap<u64>, id: u32, d: f32, cap: usize| {
        if cap == 0 {
            return;
        }
        let key = pack_dist_key(d, id);
        if allowed.len() < cap {
            allowed.push(key);
        } else if let Some(mut worst) = allowed.peek_mut() {
            if key < *worst {
                *worst = key;
            }
        }
    };

    let mut checks = 0u64;
    if !visited.seen(start) {
        visited.mark(start);
        let d = sc.one(start);
        checks += 1;
        push_nav(fs, start, d, limit);
        if (!CHECK_ALIVE || g.is_alive(start as usize)) && mask.contains(start) {
            push_allowed(&mut fs.allowed, start, d, collect_cap);
        }
    }

    let wide = sc.wide_row();
    let ahead = crate::prefetch::lookahead();
    let mut fresh = [0u32; 256];
    let mut fd = [0f32; 256];

    while let Some(std::cmp::Reverse(key)) = fs.pending.pop() {
        if fs.kept.len() == limit && key > *fs.kept.peek().unwrap() {
            fs.pending.clear();
            break;
        }
        let node = fs.slots[(key as u32) as usize];
        if let Some(&std::cmp::Reverse(next)) = fs.pending.peek() {
            if fs.kept.len() < limit || next <= *fs.kept.peek().unwrap() {
                g.prefetch_links(fs.slots[(next as u32) as usize] as usize);
            }
        }
        for links in [g.links(node as usize), g.extra_links(node as usize)] {
            let mut done = 0;
            while done < links.len() {
                let chunk = &links[done..(done + fresh.len()).min(links.len())];
                done += chunk.len();
                let mut m = 0;
                for &c in chunk {
                    let take = visited.visit(c) & (!CHECK_ALIVE || g.is_alive(c as usize));
                    fresh[m] = c;
                    m += take as usize;
                }
                if wide {
                    if ahead > 0 {
                        for &c in &fresh[..ahead.min(m)] {
                            sc.fetch(c);
                        }
                    }
                    let mut p = 0;
                    while p < m {
                        let end = (p + 4).min(m);
                        if ahead > 0 {
                            let pf_start = (p + ahead).min(m);
                            let pf_end = (end + ahead).min(m);
                            for &c in &fresh[pf_start..pf_end] {
                                sc.fetch(c);
                            }
                        }
                        sc.many(&fresh[p..end], &mut fd[p..end]);
                        p = end;
                    }
                } else {
                    for &c in &fresh[..m] {
                        sc.fetch(c);
                    }
                    sc.many(&fresh[..m], &mut fd[..m]);
                }
                for j in 0..m {
                    let id = fresh[j];
                    let dist = fd[j];
                    push_nav(fs, id, dist, limit);
                    if mask.contains(id) {
                        push_allowed(&mut fs.allowed, id, dist, collect_cap);
                    }
                }
                checks += m as u64;
            }
        }
    }

    let mut best = std::mem::take(&mut fs.allowed).into_vec();
    best.sort_unstable();
    out_list.reset(best.len().max(1));
    out_list.size = best.len();
    out_list.cursor = 0;
    for (dst, &key) in out_list.e.iter_mut().zip(&best) {
        let (d, id) = unpack_dist_key(key);
        *dst = Entry { d, tag: id };
    }
    best.clear();
    fs.allowed = std::collections::BinaryHeap::from(best);
    fs.shrink_if_large();
    checks
}

#[inline]
fn payload_index(key: u64) -> usize {
    (key as u32) as usize
}

// Each heap key orders by distance, then arrival order (first come, first kept). Payloads stay in one array.
#[derive(Default)]
struct BeamHeaps {
    items: Vec<Entry>,
    // The worst of the eligible beam entries is at the root.
    kept: std::collections::BinaryHeap<u64>,
    pending: std::collections::BinaryHeap<std::cmp::Reverse<u64>>,
    // Candidates to reconsider if stage two grows, or if reranking needs a wider pool.
    candidates: Vec<u64>,
    record_cap: usize,
    cutoff: u64,
}

impl BeamHeaps {
    #[inline]
    fn add<const RECORD: bool>(&mut self, id: u32, d: f32, limit: usize) {
        let bits = if d == 0.0 { 0 } else { d.to_bits() };
        let order = if bits >> 31 != 0 { !bits } else { bits ^ (1 << 31) };
        let key = (u64::from(order) << 32) | u64::from(self.items.len() as u32);
        if RECORD && key > self.cutoff {
            return;
        }
        let admit = self.kept.len() < limit || key < *self.kept.peek().unwrap();
        if !RECORD && !admit {
            return;
        }
        self.items.push(Entry { d, tag: id });
        if RECORD {
            self.candidates.push(key);
            if self.candidates.len() == self.record_cap * 2 {
                let (_, worst, _) = self.candidates.select_nth_unstable(self.record_cap - 1);
                self.cutoff = *worst;
                self.candidates.truncate(self.record_cap);
            }
        }
        if admit {
            if self.kept.len() < limit {
                self.kept.push(key);
            } else {
                *self.kept.peek_mut().unwrap() = key;
            }
            self.pending.push(std::cmp::Reverse(key));
        }
    }

    fn activate(&mut self, limit: usize) {
        self.kept.clear();
        self.pending.clear();
        if self.candidates.len() > limit {
            self.candidates.select_nth_unstable(limit);
        }
        for &key in self.candidates.iter().take(limit) {
            self.kept.push(key);
            if self.items[payload_index(key)].tag & OPENED == 0 {
                self.pending.push(std::cmp::Reverse(key));
            }
        }
    }

    fn advance<S: Score, const RECORD: bool, const CHECK_ALIVE: bool>(
        &mut self,
        g: &Graph,
        visited: &mut Visited,
        sc: &mut S,
        limit: usize,
    ) -> Option<u64> {
        let mut checks = 0;
        let mut fresh = [0u32; 256];
        let mut ds = [0f32; 256];
        let ahead = crate::prefetch::lookahead();
        let wide_row = sc.wide_row();
        while let Some(std::cmp::Reverse(key)) = self.pending.pop() {
            if self.kept.len() == limit && key > *self.kept.peek().unwrap() {
                break;
            }
            let slot = &mut self.items[payload_index(key)].tag;
            let node = *slot as usize;
            *slot |= OPENED;
            let mut n = 0;
            let mut score = |ids: &[u32]| -> Option<()> {
                // Rolling lookahead prefetch prevents MSHR overflow on wide rows (> prefetch::LINE), while narrow
                // 1-line rows keep single-call batch dispatch. `VINDEX_PREFETCH_AHEAD=0` disables walk prefetch.
                if ahead == 0 {
                    sc.many(ids, &mut ds[..ids.len()]);
                } else if !wide_row || ids.len() <= ahead {
                    for &v in ids {
                        sc.fetch(v);
                    }
                    sc.many(ids, &mut ds[..ids.len()]);
                } else {
                    for &v in &ids[..ahead] {
                        sc.fetch(v);
                    }
                    let mut pos = 0;
                    while pos < ids.len() {
                        let end = (pos + 4).min(ids.len());
                        let pf_start = pos + ahead;
                        if pf_start < ids.len() {
                            let pf_end = (pf_start + 4).min(ids.len());
                            for &v in &ids[pf_start..pf_end] {
                                sc.fetch(v);
                            }
                        }
                        sc.many(&ids[pos..end], &mut ds[pos..end]);
                        pos = end;
                    }
                }
                let worst = if RECORD {
                    Some(self.cutoff)
                } else if self.kept.len() == limit {
                    self.kept.peek().copied()
                } else {
                    None
                };
                let has_bound = matches!(worst, Some(k) if k != u64::MAX);
                let radius = match worst {
                    Some(key) if key != u64::MAX => self.items[payload_index(key)].d,
                    _ => f32::INFINITY,
                };
                for (&d, &v) in ds.iter().zip(ids) {
                    if has_bound && d >= radius {
                        continue;
                    }
                    if d.is_nan() {
                        return None;
                    }
                    self.add::<RECORD>(v, d, limit);
                }
                checks += ids.len() as u64;
                Some(())
            };
            for links in [g.links(node), g.extra_links(node)] {
                for &v in links {
                    if CHECK_ALIVE && !g.is_alive(v as usize) {
                        continue;
                    }
                    let take = visited.visit(v);
                    fresh[n] = v;
                    n += take as usize;
                    if n == fresh.len() {
                        score(&fresh)?;
                        n = 0;
                    }
                }
            }
            score(&fresh[..n])?;
            if ahead > 0 {
                if let Some(&std::cmp::Reverse(next_key)) = self.pending.peek() {
                    let next_node = (self.items[payload_index(next_key)].tag & !OPENED) as usize;
                    g.prefetch_links(next_node);
                }
            }
        }
        Some(checks)
    }
}

/// Run the same walk with ordered heaps; when `CHECK_ALIVE` is true, dead tombstones are filtered
/// out before scoring (matching `walk_with::<S, true>` bit-for-bit). `grow` receives the stage-1
/// cutoff distance and returns `(next_limit, eff_reads)`. When a distance is NaN, the caller
/// restarts with the sorted list to preserve its comparison semantics.
#[allow(clippy::too_many_arguments)]
pub(crate) fn heap_walk_with<S: Score, const CHECK_ALIVE: bool>(
    g: &Graph,
    start: u32,
    visited: &mut Visited,
    sc: &mut S,
    list: &mut SortedList,
    first: usize,
    record_stage1: bool,
    grow: impl FnOnce(f32) -> (usize, usize),
) -> Option<u64> {
    let mut heaps = std::mem::take(&mut list.heaps);
    heaps.record_cap = list.cap;
    heaps.cutoff = u64::MAX;
    heaps.items.clear();
    heaps.kept.clear();
    heaps.pending.clear();
    heaps.candidates.clear();
    let res = (|| -> Option<u64> {
        let d = sc.one(start);
        if d.is_nan() {
            return None;
        }
        visited.mark(start);
        let mut checks = if record_stage1 {
            heaps.add::<true>(start, d, first);
            1 + heaps.advance::<S, true, CHECK_ALIVE>(g, visited, sc, first)?
        } else {
            heaps.add::<false>(start, d, first);
            1 + heaps.advance::<S, false, CHECK_ALIVE>(g, visited, sc, first)?
        };
        // Learned effort stops stage 1 with at most L1+1 entries; find the L1-th (runner-up) without
        // relying on BinaryHeap's internal slice layout (kept.len() <= 11 here).
        let kth = if heaps.kept.len() == crate::effort::L1 + 1 {
            let (mut top, mut runner_up) = (0u64, 0u64);
            for &key in heaps.kept.iter() {
                if key > top {
                    runner_up = top;
                    top = key;
                } else if key > runner_up {
                    runner_up = key;
                }
            }
            runner_up
        } else {
            *heaps.kept.peek().unwrap()
        };
        let (next, eff_reads) = grow(heaps.items[payload_index(kth)].d);
        if next > first {
            debug_assert!(record_stage1, "stage growth requires stage-1 candidate recording");
            heaps.activate(next);
            checks += if eff_reads > next {
                heaps.advance::<S, true, CHECK_ALIVE>(g, visited, sc, next)?
            } else {
                heaps.advance::<S, false, CHECK_ALIVE>(g, visited, sc, next)?
            };
        }
        if eff_reads <= next || !record_stage1 {
            heaps.candidates.clear();
            heaps.candidates.extend(heaps.kept.iter().copied());
        }
        if heaps.candidates.len() > eff_reads {
            heaps.candidates.select_nth_unstable(eff_reads);
            heaps.candidates.truncate(eff_reads);
        }
        heaps.candidates.sort_unstable();
        list.size = heaps.candidates.len();
        list.cursor = 0;
        for (dst, key) in list.e.iter_mut().zip(&heaps.candidates) {
            *dst = heaps.items[payload_index(*key)];
        }
        Some(checks)
    })();
    // Clear lengths FIRST so `shrink_to` can actually reclaim excess capacity after pathological walks
    // (on both normal and NaN exit) without thrashing allocations on ordinary high-recall searches.
    heaps.items.clear();
    heaps.candidates.clear();
    heaps.kept.clear();
    heaps.pending.clear();
    let keep_cap = list.cap.saturating_mul(8).max(4096);
    if heaps.items.capacity() > 65_536 && heaps.items.capacity() > list.cap.saturating_mul(32) {
        heaps.items.shrink_to(keep_cap);
    }
    if heaps.pending.capacity() > 65_536 && heaps.pending.capacity() > list.cap.saturating_mul(32) {
        heaps.pending.shrink_to(keep_cap);
    }
    list.heaps = heaps;
    res
}

/// The answer without re-checks: the first k alive entries. Returns how many were written.
pub fn finish_plain(g: &Graph, list: &SortedList, k: usize, ids: &mut [i64], dists: &mut [f32]) -> usize {
    let mut n = 0;
    for j in 0..list.size {
        if n == k {
            break;
        }
        let i = list.id(j);
        if !g.is_alive(i as usize) {
            continue;
        }
        ids[n] = i as i64;
        dists[n] = list.dist(j);
        n += 1;
    }
    n
}

/// The answer with re-checks: the first max(rerank, k) alive entries get their full-number distance,
/// and the best k of those are returned. Returns (how many written, full checks made).
#[allow(clippy::too_many_arguments)]
pub fn finish_rerank<S: Score>(
    g: &Graph,
    all_live: bool,
    list: &SortedList,
    k: usize,
    rerank: usize,
    full: &mut S,
    buf: &mut Rerank,
    ids: &mut [i64],
    dists: &mut [f32],
    prefetch: impl FnOnce(&[u32]),
) -> (usize, u64) {
    let rr = list.size.min(rerank.max(k));
    buf.ids.clear();
    if all_live {
        buf.ids.extend(list.e[..rr].iter().map(|entry| entry.tag & !OPENED));
    } else {
        buf.ids.extend((0..list.size).map(|j| list.id(j)).filter(|&id| g.is_alive(id as usize)).take(rr));
    }
    prefetch(&buf.ids);
    buf.d.resize(buf.ids.len(), 0.0);
    full.many(&buf.ids, &mut buf.d);
    // An integer key combines total_cmp distance order with the original beam
    // position, the stable tie-break previously supplied by sort_by.
    buf.order.clear();
    buf.order.extend(buf.d.iter().enumerate().map(|(i, d)| {
        let bits = d.to_bits();
        let ordered = if bits >> 31 == 0 { bits ^ (1 << 31) } else { !bits };
        (u64::from(ordered) << 32) | i as u64
    }));
    let checks = buf.order.len() as u64;
    let n = k.min(buf.order.len());
    if n < buf.order.len() {
        buf.order.select_nth_unstable(n);
    }
    buf.order[..n].sort_unstable();
    for (j, &key) in buf.order[..n].iter().enumerate() {
        let i = key as u32 as usize;
        ids[j] = buf.ids[i] as i64;
        dists[j] = buf.d[i];
    }
    (n, checks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_keeps_order_drops_the_farthest_and_keeps_first_arrival_on_ties() {
        let mut l = SortedList::default();
        l.reset(3);
        for (d, i) in [(0.5, 1), (0.2, 2), (0.9, 3), (0.1, 4), (0.95, 5)] {
            l.insert(d, i);
        }
        let ids = |l: &SortedList| (0..l.size).map(|j| l.id(j)).collect::<Vec<_>>();
        assert_eq!(ids(&l), [4, 2, 1]);
        // Equal to an interior entry: inserts after existing equal entries (FIFO).
        l.insert(0.2, 6);
        assert_eq!(ids(&l), [4, 2, 6]);
        // Equal to the last entry of a full list: rejected so flat-score walks terminate.
        l.insert(0.2, 7);
        assert_eq!(ids(&l), [4, 2, 6]);
        l.shrink_cap(2);
        assert_eq!(ids(&l), [4, 2]);
        // NaN inserted into a non-full list must never jump ahead of finite entries at index 0.
        let mut ln = SortedList::default();
        ln.reset(4);
        ln.insert(0.5, 1);
        ln.insert(f32::NAN, 99);
        ln.insert(0.2, 2);
        assert_eq!(ln.id(0), 2);
        assert_eq!(ln.id(1), 1);
    }

    #[test]
    fn flat_score_walk_terminates_within_beam_degree_bound() {
        let n = 4_000;
        let deg = 16;
        let mut g = Graph::new(n, deg);
        for u in 0..n {
            let links: Vec<u32> = (1..=deg).map(|j| ((u + j * 13 + 7) % n) as u32).collect();
            g.set_links(u, &links);
            g.alive[u] = 1;
        }
        let limit = 32;
        let bound = 1 + (limit as u64) * (deg as u64);
        let mut score = |_i: u32| 0.0f32;
        let mut a = Scratch::default();
        a.list.reset(64);
        a.visited.begin(n);
        let c_sorted = seed(&g, &mut a.list, &mut a.visited, &[0], &mut score)
            + walk_with::<_, false>(&g, &mut a.list, &mut a.visited, &mut score, limit, None).0;
        assert!(c_sorted <= bound, "sorted flat walk did {c_sorted} checks > bound {bound}");

        let mut b = Scratch::default();
        b.list.reset(64);
        b.visited.begin(n);
        let c_heap = heap_walk_with::<_, false>(&g, 0, &mut b.visited, &mut score, &mut b.list, limit, true, |_| (limit, 10))
            .expect("finite flat walk");
        assert_eq!(c_heap, c_sorted);
        assert!(c_heap <= bound, "heap flat walk did {c_heap} checks > bound {bound}");
    }

    #[test]
    fn heap_walk_matches_sorted_walk_across_stage_changes_and_ties() {
        let n = 240;
        let mut graph = Graph::new(n, 19);
        for u in 0..n {
            let links: Vec<_> = (1..=19).map(|j| ((u + j * j + 3 * j) % n) as u32).collect();
            graph.set_links(u, &links);
            graph.alive[u] = 1;
        }
        graph.set_extra(&[(0, (1..128).collect()), (83, (50..145).collect())]);
        // Test both all-live (`CHECK_ALIVE = false`) and tombstoned (`CHECK_ALIVE = true`) graphs,
        // including >256-neighbor extra lists, ties, signed zero, and +infinity.
        for with_tombstones in [false, true] {
            let mut g = graph.clone();
            if with_tombstones {
                for u in (3..n).step_by(5) {
                    g.alive[u] = 0;
                }
            }
            for (first, next, reads) in [(11, 11, 50), (11, 31, 50), (11, 101, 10), (61, 61, 10), (11, 241, 240)] {
                let cap = next.max(reads + 1);
                for salt in 0..8 {
                    let mut score = |i: u32| match (i * 103 + salt) % 17 {
                        0 => -0.0,
                        1 => 0.0,
                        2 => f32::INFINITY,
                        j => (j as f32) - 9.0,
                    };
                    let mut a = Scratch::default();
                    a.list.reset(cap);
                    a.visited.begin(n);
                    let mut expected = seed(&g, &mut a.list, &mut a.visited, &[0], &mut score);
                    expected += if with_tombstones {
                        walk_with::<_, true>(&g, &mut a.list, &mut a.visited, &mut score, first, None).0
                    } else {
                        walk_with::<_, false>(&g, &mut a.list, &mut a.visited, &mut score, first, None).0
                    };
                    let tenth = a.list.dist(9.min(a.list.size.saturating_sub(1)));
                    expected += if with_tombstones {
                        walk_with::<_, true>(&g, &mut a.list, &mut a.visited, &mut score, next, None).0
                    } else {
                        walk_with::<_, false>(&g, &mut a.list, &mut a.visited, &mut score, next, None).0
                    };
                    let mut b = Scratch::default();
                    b.list.reset(cap);
                    b.visited.begin(n);
                    let record_stage1 = next > first || reads > first;
                    let checks = if with_tombstones {
                        heap_walk_with::<_, true>(&g, 0, &mut b.visited, &mut score, &mut b.list, first, record_stage1, |d| {
                            if first == 11 { assert_eq!(d.to_bits(), tenth.to_bits()); }
                            (next, reads)
                        })
                    } else {
                        heap_walk_with::<_, false>(&g, 0, &mut b.visited, &mut score, &mut b.list, first, record_stage1, |d| {
                            if first == 11 { assert_eq!(d.to_bits(), tenth.to_bits()); }
                            (next, reads)
                        })
                    };
                    assert_eq!(checks, Some(expected));
                    assert_eq!(b.list.size, reads.min(a.list.size));
                    for i in 0..b.list.size {
                        assert_eq!(a.list.id(i), b.list.id(i));
                        assert_eq!(a.list.dist(i).to_bits(), b.list.dist(i).to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn visited_marks_survive_growth_and_generation_wrap() {
        let mut v = Visited::default();
        v.begin(35);
        for id in [0, 31, 32, 34] {
            assert!(v.visit(id));
            assert!(!v.visit(id));
        }
        v.begin(100);
        for id in [0, 31, 32, 34, 99] { assert!(v.visit(id)); }
        v.stamp = u8::MAX;
        v.begin(100);
        for id in [0, 31, 32, 34, 99] { assert!(v.visit(id)); }
    }

    #[test]
    fn walk_on_a_line_finds_the_closest_items() {
        // items 0..20 on a line, each linked to its neighbours; question at 13.2
        let n = 20;
        let mut g = Graph::new(n, 2);
        for u in 0..n {
            let mut l = vec![];
            if u > 0 {
                l.push(u as u32 - 1);
            }
            if u + 1 < n {
                l.push(u as u32 + 1);
            }
            g.set_links(u, &l);
            g.alive[u] = 1;
        }
        let mut s = Scratch::default();
        s.visited.begin(n);
        s.list.reset(4);
        let mut dist = |i: u32| (i as f32 - 13.2).abs();
        seed(&g, &mut s.list, &mut s.visited, &[0], &mut dist);
        walk(&g, &mut s.list, &mut s.visited, &mut dist, 4, None);
        let (mut ids, mut d) = (vec![-1i64; 3], vec![0f32; 3]);
        let n_found = finish_plain(&g, &s.list, 3, &mut ids, &mut d);
        assert_eq!(n_found, 3);
        assert_eq!(ids, vec![13, 14, 12]);
        // a dead item is never returned
        g.alive[13] = 0;
        s.visited.begin(n);
        s.list.reset(4);
        seed(&g, &mut s.list, &mut s.visited, &[0], &mut dist);
        walk(&g, &mut s.list, &mut s.visited, &mut dist, 4, None);
        finish_plain(&g, &s.list, 3, &mut ids, &mut d);
        assert!(!ids.contains(&13));
    }
}
