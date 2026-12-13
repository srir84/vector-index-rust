//! The link map: a fixed number of link slots per item, a degree, and an alive mark; plus extra links for
//! popular items (part 3).

/// Extra shortcut links for popular items (DESIGN.md section 22): item `u`'s are
/// `flat[at[u]..][..n[u]]`. Held as `Option<ExtraLinks>` inside `Graph` so the three arrays
/// are always sized and swapped atomically.
#[derive(Clone, Debug)]
pub struct ExtraLinks {
    pub at: Vec<u32>,
    pub n: Vec<u8>,
    pub flat: Vec<u32>,
}

/// Links stored flat: `slots` entries per item, of which the first `deg[u]` are used.
#[derive(Clone, Debug)]
pub struct Graph {
    pub slots: usize,
    pub nbrs: Vec<u32>,
    pub deg: Vec<u32>,
    pub alive: Vec<u8>,
    pub extra: Option<ExtraLinks>,
}

impl Graph {
    pub fn new(capacity: usize, slots: usize) -> Self {
        Graph {
            slots,
            nbrs: vec![0; capacity * slots],
            deg: vec![0; capacity],
            alive: vec![0; capacity],
            extra: None,
        }
    }

    /// Fallible constructor for untrusted disk headers so impossible capacities return `None` instead of aborting.
    pub fn try_new(capacity: usize, slots: usize) -> Option<Self> {
        let total = capacity.checked_mul(slots)?;
        let mut nbrs = Vec::new();
        nbrs.try_reserve_exact(total).ok()?;
        nbrs.resize(total, 0);
        let mut deg = Vec::new();
        deg.try_reserve_exact(capacity).ok()?;
        deg.resize(capacity, 0);
        let mut alive = Vec::new();
        alive.try_reserve_exact(capacity).ok()?;
        alive.resize(capacity, 0);
        Some(Graph { slots, nbrs, deg, alive, extra: None })
    }

    /// Build from arrays (e.g. a map exported from the prototype). Every item is alive.
    #[cfg(feature = "research")]
    pub fn from_parts(nbrs: Vec<u32>, deg: Vec<u32>, slots: usize) -> Self {
        let n = deg.len();
        assert_eq!(nbrs.len(), n * slots, "nbrs must be n x slots");
        Graph { slots, nbrs, deg, alive: vec![1; n], extra: None }
    }

    /// Item u's extra links (none for most items, and for every item when the map has none).
    #[inline]
    pub fn extra_links(&self, u: usize) -> &[u32] {
        match &self.extra {
            None => &[],
            Some(ex) => {
                let a = ex.at[u] as usize;
                &ex.flat[a..a + ex.n[u] as usize]
            }
        }
    }

    #[inline]
    pub fn has_extra(&self) -> bool {
        self.extra.is_some()
    }

    pub fn popular_item_count(&self) -> usize {
        self.extra.as_ref().map_or(0, |ex| ex.n.iter().filter(|&&k| k > 0).count())
    }

    pub fn extra_link_count(&self) -> usize {
        self.extra.as_ref().map_or(0, |ex| ex.n.iter().map(|&k| k as usize).sum())
    }

    pub fn extra_bytes(&self) -> usize {
        self.extra.as_ref().map_or(0, |ex| ex.at.len() * 4 + ex.n.len() + ex.flat.len() * 4)
    }

    pub fn clear_slot_extra(&mut self, u: usize) {
        if let Some(ex) = &mut self.extra {
            ex.at[u] = 0;
            ex.n[u] = 0;
        }
    }

    /// Replace every extra link: `lists` holds (item, its extra links), at most 255 each.
    /// Guards flat-array offset against `u32::MAX` overflow.
    pub fn set_extra(&mut self, lists: &[(u32, Vec<u32>)]) {
        let cap = self.capacity();
        let mut at = vec![0u32; cap];
        let mut n = vec![0u8; cap];
        let mut flat = Vec::new();
        for (u, l) in lists {
            let l = &l[..l.len().min(255)];
            let Ok(off) = u32::try_from(flat.len()) else {
                break;
            };
            if flat.len().checked_add(l.len()).and_then(|end| u32::try_from(end).ok()).is_none() {
                break;
            }
            at[*u as usize] = off;
            n[*u as usize] = l.len() as u8;
            flat.extend_from_slice(l);
        }
        self.extra = Some(ExtraLinks { at, n, flat });
    }

    /// Drop every extra link.
    pub fn clear_extra(&mut self) {
        self.extra = None;
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.deg.len()
    }

    #[inline]
    pub fn links(&self, u: usize) -> &[u32] {
        &self.nbrs[u * self.slots..u * self.slots + self.deg[u] as usize]
    }

    /// Start loading an item's link list (and its extra links, if any).
    #[inline]
    pub fn prefetch_links(&self, u: usize) {
        let row = &self.nbrs[u * self.slots..u * self.slots + self.deg[u] as usize];
        crate::prefetch::prefetch_bytes(row.as_ptr() as *const u8, std::mem::size_of_val(row));
        let ex = self.extra_links(u);
        if !ex.is_empty() {
            crate::prefetch::prefetch_bytes(ex.as_ptr() as *const u8, std::mem::size_of_val(ex));
        }
    }

    #[inline]
    pub fn is_alive(&self, u: usize) -> bool {
        self.alive[u] != 0
    }

    pub fn set_links(&mut self, u: usize, list: &[u32]) {
        assert!(list.len() <= self.slots, "link list length {} exceeds slots {}", list.len(), self.slots);
        let base = u * self.slots;
        self.nbrs[base..base + list.len()].copy_from_slice(list);
        self.deg[u] = list.len() as u32;
    }

    pub fn grow(&mut self, capacity: usize) {
        if capacity > self.capacity() {
            self.nbrs.resize(capacity * self.slots, 0);
            self.deg.resize(capacity, 0);
            self.alive.resize(capacity, 0);
            if let Some(ex) = &mut self.extra {
                ex.at.resize(capacity, 0);
                ex.n.resize(capacity, 0);
            }
        }
    }

    /// Resize slot capacity up or down (used by `compact()` after live slots are packed into `0..live`).
    pub fn resize_to(&mut self, capacity: usize) {
        let shrinking = capacity < self.capacity();
        self.nbrs.resize(capacity * self.slots, 0);
        self.deg.resize(capacity, 0);
        self.alive.resize(capacity, 0);
        if let Some(ex) = &mut self.extra {
            ex.at.resize(capacity, 0);
            ex.n.resize(capacity, 0);
            if shrinking {
                ex.at.shrink_to_fit();
                ex.n.shrink_to_fit();
                ex.flat.shrink_to_fit();
            }
        }
        if shrinking {
            self.nbrs.shrink_to_fit();
            self.deg.shrink_to_fit();
            self.alive.shrink_to_fit();
        }
    }

    /// How many alive items link to each item.
    pub fn in_degrees(&self, n_used: usize) -> Vec<u32> {
        let mut indeg = vec![0u32; self.capacity()];
        for u in 0..n_used {
            if self.is_alive(u) {
                for &v in self.links(u) {
                    indeg[v as usize] += 1;
                }
            }
        }
        indeg
    }
}
