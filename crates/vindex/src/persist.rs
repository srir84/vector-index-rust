//! Saving to a folder and loading back (ARCHITECTURE.md, "Files on disk").
//!
//! Every file is little-endian. `meta.bin` holds a magic word, a format version, and everything that is not a
//! big array; loading checks the header and every file's size before using it. The flipped build copies are not
//! saved: they are recomputed from the full numbers.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use crate::codes::Codes;
use crate::effort::Learned;
use crate::graph::Graph;
use crate::index::{BuildSpaceKind, Effort, Error, Index, Result, Settings, Switch, NO_ID};
use crate::metric::Metric;
use crate::store::Store;
use crate::audit::SpotChecks;
use crate::usage::Usage;

const MAGIC: &[u8; 8] = b"VINDEX\0\0";
/// Version 2 appends extensible key=value metadata at the end of `meta.bin` while keeping version 1 folders readable.
const VERSION: u32 = 2;

/// Where the full numbers go when loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Numbers {
    /// Read into memory: searches and changes.
    Ram,
    /// Left in the file, read by the OS when needed: searches only.
    Ssd,
}

fn io(e: std::io::Error) -> Error {
    Error(format!("file error: {e}"))
}

// ---------------------------------------------------------------- byte writing and reading

struct W(Vec<u8>);

impl W {
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, v: f32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f64(&mut self, v: f64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }
    fn f32s(&mut self, v: &[f32]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|x| self.f32(*x));
    }
    fn f64s(&mut self, v: &[f64]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|x| self.f64(*x));
    }
    fn usizes(&mut self, v: &[usize]) {
        self.u64(v.len() as u64);
        v.iter().for_each(|x| self.u64(*x as u64));
    }
    fn text(&mut self, s: &str) {
        self.u64(s.len() as u64);
        self.0.extend_from_slice(s.as_bytes());
    }
}

struct R<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> R<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.b.len().saturating_sub(self.at) < n {
            return Err(Error("meta.bin is cut short".into()));
        }
        let end = self.at + n;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn len(&mut self, limit: usize) -> Result<usize> {
        let raw = self.u64()?;
        let n = usize::try_from(raw).map_err(|_| Error("meta.bin holds an impossible length".into()))?;
        if n > limit {
            return Err(Error("meta.bin holds an impossible length".into()));
        }
        Ok(n)
    }
    fn f32s(&mut self) -> Result<Vec<f32>> {
        let n = self.len((self.b.len() - self.at) / 4)?;
        (0..n).map(|_| self.f32()).collect()
    }
    fn f64s(&mut self) -> Result<Vec<f64>> {
        let n = self.len((self.b.len() - self.at) / 8)?;
        (0..n).map(|_| self.f64()).collect()
    }
    fn usizes(&mut self) -> Result<Vec<usize>> {
        let n = self.len((self.b.len() - self.at) / 8)?;
        (0..n).map(|_| self.u64().and_then(|v| usize::try_from(v).map_err(|_| Error("meta.bin: usize overflows platform".into())))).collect()
    }
    fn text(&mut self) -> Result<String> {
        let n = self.len((self.b.len() - self.at).min(1 << 20))?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| Error("meta.bin holds text that is not UTF-8".into()))
    }
}

/// Raw little-endian bytes of a slice of plain numbers.
fn bytes_of<T: Copy>(v: &[T]) -> &[u8] {
    // SAFETY: T is a plain number type (u8/u32/u64/f32) with no padding; reading its bytes is always valid.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// The files of one `save`. Each is written to a process-unique `.tmp` file first; only when all are written
/// do they replace the old ones, so a save that fails while writing leaves the folder's previous index whole.
struct Staged<'a> {
    dir: &'a Path,
    tag: String,
    names: Vec<&'static str>,
    gone: Vec<&'static str>,
    committed: bool,
}

/// Cap metadata/JSON files at 16 MiB so a symlink to `/dev/zero` or crafted file cannot OOM `load`.
const MAX_META_BYTES: u64 = 16 << 20;

/// Platform flags for atomic symlink/FIFO-safe read-only opens (`O_NOFOLLOW | O_NONBLOCK`).
#[cfg(unix)]
pub(crate) fn safe_open_flags() -> i32 {
    #[cfg(target_os = "macos")]
    {
        0x0100 | 0x0004 // O_NOFOLLOW | O_NONBLOCK
    }
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    {
        0x20000 | 0x0800 // O_NOFOLLOW | O_NONBLOCK
    }
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        0x8000 | 0x0800 // O_NOFOLLOW (0100000) | O_NONBLOCK (04000); 0x10000 is O_DIRECT on arm64
    }
    #[cfg(not(any(
        target_os = "macos",
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64")
    )))]
    {
        0
    }
}

/// Fallible allocation for untrusted disk headers so impossible sizes return `Err` instead of aborting.
fn try_vec_zeroed<T: Copy>(len: usize, zero: T, label: &str) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).map_err(|_| Error(format!("{label}: allocation too large ({len} items)")))?;
    v.resize(len, zero);
    Ok(v)
}

/// Open a regular file without following symlinks or blocking on FIFOs (`O_NOFOLLOW | O_NONBLOCK`),
/// returning both the opened handle and its verified metadata from the same descriptor.
fn open_regular_meta(path: &Path, label: &str) -> Result<(fs::File, fs::Metadata)> {
    let lmeta = fs::symlink_metadata(path).map_err(|e| Error(format!("{label}: {e}")))?;
    if !lmeta.file_type().is_file() {
        return Err(Error(format!("{label}: must be a regular file (not a symlink or special file)")));
    }
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        let flags = safe_open_flags();
        if flags != 0 {
            opts.custom_flags(flags);
        }
    }
    let f = opts.open(path).map_err(|e| Error(format!("{label}: {e}")))?;
    let fmeta = f.metadata().map_err(|e| Error(format!("{label}: {e}")))?;
    if !fmeta.is_file() {
        return Err(Error(format!("{label}: must be a regular file")));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if lmeta.dev() != fmeta.dev() || lmeta.ino() != fmeta.ino() {
            return Err(Error(format!("{label}: file changed while opening")));
        }
    }
    Ok((f, fmeta))
}

fn open_regular(path: &Path, label: &str) -> Result<(fs::File, usize)> {
    let (f, fmeta) = open_regular_meta(path, label)?;
    Ok((f, fmeta.len() as usize))
}

/// Read a small metadata/JSON file safely (regular file only, capped at `MAX_META_BYTES`).
fn read_bounded(path: &Path, label: &str) -> Result<Vec<u8>> {
    let (f, size) = open_regular(path, label)?;
    if size as u64 > MAX_META_BYTES {
        return Err(Error(format!("{label}: exceeds maximum size of {MAX_META_BYTES} bytes")));
    }
    let mut buf = Vec::with_capacity(size);
    f.take(MAX_META_BYTES + 1).read_to_end(&mut buf).map_err(|e| Error(format!("{label}: {e}")))?;
    if buf.len() as u64 > MAX_META_BYTES {
        return Err(Error(format!("{label}: exceeds maximum size of {MAX_META_BYTES} bytes")));
    }
    Ok(buf)
}

impl<'a> Staged<'a> {
    fn new(dir: &'a Path) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_nanos() as u64);
        let mut z = nanos ^ ((std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ seq.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let tag = format!("{}.{seq}.{z:016x}", std::process::id());
        Staged { dir, tag, names: Vec::new(), gone: Vec::new(), committed: false }
    }

    fn tmp(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.{}.tmp", self.tag))
    }

    fn write(&mut self, name: &'static str, bytes: &[u8]) -> Result<()> {
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(self.tmp(name)).map_err(io)?;
        // Register for cleanup only after `create_new` succeeds so a collision never deletes another file.
        self.names.push(name);
        f.write_all(bytes).map_err(io)?;
        f.sync_all().map_err(io)
    }

    /// Remove `name` once the new files are in place.
    fn remove(&mut self, name: &'static str) {
        self.gone.push(name);
    }

    fn commit(mut self) -> Result<()> {
        let remove = |name: &str| match fs::remove_file(self.dir.join(name)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(io(e)),
            _ => Ok(()),
        };
        remove("meta.bin")?;
        // before any new file is in place, so a new meta.bin is never read with the old index's extra files
        for name in &self.gone {
            remove(name)?;
        }
        for name in &self.names {
            fs::rename(self.tmp(name), self.dir.join(name)).map_err(io)?;
        }
        self.committed = true;
        fs::File::open(self.dir).and_then(|d| d.sync_all()).map_err(io)
    }
}

impl Drop for Staged<'_> {
    fn drop(&mut self) {
        if !self.committed {
            for name in &self.names {
                let _ = fs::remove_file(self.tmp(name));
            }
        }
    }
}

/// Read a whole file of plain numbers of type T straight into `out`, verifying regular-file status and
/// exact byte length on the same opened descriptor (no symlink following, no TOCTOU).
fn read_into<T: Copy>(dir: &Path, name: &str, out: &mut [T]) -> Result<()> {
    let path = dir.join(name);
    let (mut f, size) = open_regular(&path, name)?;
    let want = std::mem::size_of_val(out);
    if size != want {
        return Err(Error(format!("{name} has {size} bytes, expected {want}: the folder is damaged or from another index")));
    }
    // SAFETY: `out` holds exactly `want` bytes of plain numbers; any byte pattern is a valid value for them.
    let buf = unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, want) };
    f.read_exact(buf).map_err(io)
}

/// Reject huge sparse files (>= 16 MiB with < 1/64th allocated disk blocks) so a tiny crafted folder
/// cannot trigger overcommit OOM kills during load while still allowing compressed filesystems.
fn check_non_sparse(_fmeta: &fs::Metadata, _size: usize, _label: &str) -> Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if _size >= (16 << 20) && _fmeta.blocks().saturating_mul(512) < (_size as u64) / 64 {
            return Err(Error(format!("{_label}: sparse file rejected")));
        }
    }
    Ok(())
}

/// Read a whole file of `count` plain numbers of type T, validating regular-file status, non-sparse backing,
/// and expected byte length BEFORE allocating.
fn read_numbers<T: Copy + Default>(dir: &Path, name: &str, count: usize) -> Result<Vec<T>> {
    let want = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| Error(format!("{name}: expected size overflows")))?;
    let path = dir.join(name);
    let (mut f, fmeta) = open_regular_meta(&path, name)?;
    let size = fmeta.len() as usize;
    if size != want {
        return Err(Error(format!("{name} has {size} bytes, expected {want}: the folder is damaged or from another index")));
    }
    check_non_sparse(&fmeta, size, name)?;
    let mut v = Vec::new();
    v.try_reserve_exact(count).map_err(|_| Error(format!("{name}: allocation too large ({want} bytes)")))?;
    v.resize(count, T::default());
    // SAFETY: `v` holds exactly `want` bytes of plain numbers; any byte pattern is a valid value for them.
    let buf = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, want) };
    f.read_exact(buf).map_err(io)?;
    Ok(v)
}

/// usage.json: the usage counters, the spot checks' counts, and the spot-checked questions (their numbers are in
/// checked_q.f32, in the same order).
#[derive(serde::Serialize)]
struct MonitorOut<'a> {
    usage: &'a Usage,
    spot_checks: &'a SpotChecks,
    checked: Vec<CheckedRec>,
}

#[derive(serde::Deserialize)]
struct MonitorIn {
    usage: Usage,
    spot_checks: SpotChecks,
    #[serde(default)]
    checked: Vec<CheckedRec>,
}

/// A spot-checked question without its numbers. Exactly one of `target` and `list` is set.
#[derive(serde::Serialize, serde::Deserialize)]
struct CheckedRec {
    target: Option<f64>,
    list: Option<usize>,
    k: usize,
    correct: u32,
    kth: f32,
    tenth: f32,
    #[serde(default)]
    generation: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    table_epoch: Option<u64>,
}

fn metric_code(m: Metric) -> u32 {
    match m {
        Metric::Cos => 0,
        Metric::Ip => 1,
        Metric::L2 => 2,
    }
}

fn write_settings(w: &mut W, s: &Settings) {
    w.u64(s.r as u64);
    w.u64(s.l_build as u64);
    w.f32(s.alpha);
    w.f32(s.degree_slack);
    w.u32(match s.build_space {
        BuildSpaceKind::Auto => 0,
        BuildSpaceKind::Same => 1,
        BuildSpaceKind::Flipped => 2,
    });
    w.u64(s.seed);
    w.f32(s.max_batch_frac);
    w.u32(s.code_bits as u32);
    w.u64(s.rerank as u64);
    w.u32(match s.question_links {
        Switch::Auto => 0,
        Switch::On => 1,
        Switch::Off => 2,
    });
    w.f32(s.ood_ratio);
    w.u64(s.q_topk as u64);
    w.u64(s.q_links_max as u64);
    w.u64(s.q_rounds as u64);
    w.u32(s.learned_effort as u32);
    w.u64(s.effort_questions as u64);
    w.u64(s.n_replace as u64);
    w.u64(s.qlinks_refresh_every);
    w.u64(s.cleanup_batch as u64);
    w.f32(s.spare);
}

fn read_settings(r: &mut R) -> Result<Settings> {
    let bad = |what: &str| Error(format!("meta.bin: bad {what}"));
    Ok(Settings {
        r: r.u64()? as usize,
        l_build: r.u64()? as usize,
        alpha: r.f32()?,
        degree_slack: r.f32()?,
        build_space: match r.u32()? {
            0 => BuildSpaceKind::Auto,
            1 => BuildSpaceKind::Same,
            2 => BuildSpaceKind::Flipped,
            _ => return Err(bad("build space")),
        },
        seed: r.u64()?,
        max_batch_frac: r.f32()?,
        code_bits: r.u32()? as u8,
        rerank: r.u64()? as usize,
        question_links: match r.u32()? {
            0 => Switch::Auto,
            1 => Switch::On,
            2 => Switch::Off,
            _ => return Err(bad("question-link switch")),
        },
        ood_ratio: r.f32()?,
        q_topk: r.u64()? as usize,
        q_links_max: r.u64()? as usize,
        q_rounds: r.u64()? as usize,
        learned_effort: r.u32()? != 0,
        effort_questions: r.u64()? as usize,
        n_replace: r.u64()? as usize,
        qlinks_refresh_every: r.u64()?,
        cleanup_batch: r.u64()? as usize,
        spare: r.f32()?,
        // Extensible metadata pairs follow at the end of `meta.bin` (parsed in `load`).
        ..Settings::default()
    })
}

impl Index {
    /// Save to `dir` (created if needed; existing index files in it are replaced).
    pub fn save(&self, dir: &Path) -> Result<()> {
        if cfg!(target_endian = "big") {
            return Err(Error("saving needs a little-endian machine".into()));
        }
        if self.n_used == 0 {
            return Err(Error("nothing to save: the index is empty".into()));
        }
        fs::create_dir_all(dir).map_err(io)?;
        let mut st = Staged::new(dir);
        let (n, d, slots) = (self.n_used, self.dim, self.graph.slots);
        let mut w = W(Vec::new());
        w.0.extend_from_slice(MAGIC);
        w.u32(VERSION);
        w.u32(0x0102_0304); // byte-order check
        w.u64(d as u64);
        w.u32(metric_code(self.metric));
        write_settings(&mut w, &self.s);
        w.u64(n as u64);
        w.u64(slots as u64);
        w.u64(self.start as u64);
        w.u64(self.build_checks);
        w.u64(self.change_checks);
        w.u64(self.changes);
        w.f32(self.ood_ratio.unwrap_or(f32::NAN));
        w.u64(self.question_link_items as u64);
        w.u64(self.free.len() as u64);
        w.u64(self.pending_free.len() as u64);
        match &self.codes {
            Some(c) => {
                w.u32(1);
                w.f32s(&c.low);
                w.f32s(&c.step);
            }
            None => w.u32(0),
        }
        // Snapshot monitor + learned effort together so a concurrent `relearn_effort` cannot tear `meta.bin` vs `usage.json`.
        let (learned_snap, effort_gen_snap, usage, checked_q) = {
            let m = self.monitor();
            let learned_snap = self.learned();
            let effort_gen_snap = self.effort_gen.load(std::sync::atomic::Ordering::Acquire);
            // a question checked on an empty index or with a non-finite target is not worth keeping
            let kept: Vec<&crate::audit::Checked> = m
                .spot
                .window
                .iter()
                .filter(|c| {
                    c.kth.is_finite()
                        && c.tenth.is_finite()
                        && !matches!(c.effort, Effort::Target(t) if !t.is_finite())
                })
                .collect();
            let checked = kept
                .iter()
                .map(|c| {
                    let (target, list) = match c.effort {
                        Effort::Target(t) => (Some(t), None),
                        Effort::List(l) => (None, Some(l)),
                    };
                    CheckedRec {
                        target,
                        list,
                        k: c.k,
                        correct: c.correct,
                        kth: c.kth,
                        tenth: c.tenth,
                        generation: c.generation,
                        table_epoch: Some(c.table_epoch),
                    }
                })
                .collect();
            let q: Vec<f32> = kept.iter().flat_map(|c| c.q.iter().copied()).collect();
            let json = serde_json::to_vec_pretty(&MonitorOut { usage: &m.usage, spot_checks: &m.spot, checked })
                .map_err(|e| Error(format!("usage.json: {e}")))?;
            (learned_snap, effort_gen_snap, json, q)
        };
        match learned_snap.as_deref() {
            Some(e) => {
                w.u32(1);
                w.f32s(&e.cuts);
                w.usizes(&e.levels);
                w.f64s(&e.correct);
                w.f64s(&e.checks);
                w.u64(e.questions as u64);
            }
            None => w.u32(0),
        }
        w.u64(self.train_q.as_ref().map_or(0, |t| (t.len() / d) as u64));
        // Version 2: extensible settings and build facts as key=value text pairs.
        let mut extras: Vec<(&str, String)> = vec![
            ("track_usage", self.s.track_usage.to_string()),
            ("audit_budget", format!("{:?}", self.s.audit_budget)),
            ("effort_apart", self.s.effort_apart.to_string()),
            ("relearn_every", self.s.relearn_every.to_string()),
            ("tune", if self.s.tune == crate::index::Tune::Auto { "auto" } else { "off" }.to_string()),
            ("tune_target", format!("{:?}", self.s.tune_target)),
            ("max_bytes_per_item", self.s.max_bytes_per_item.to_string()),
            ("renumber", self.s.renumber.to_string()),
            ("question_bits", self.s.question_bits.to_string()),
        ];
        // part 3; left out at its default, so that a folder without extra links reads in a build before it
        if self.s.popular_links != Switch::Auto {
            extras.push(("popular_links", if self.s.popular_links == Switch::On { "on" } else { "off" }.to_string()));
        }
        // part 5; likewise left out at its default
        if self.s.repair != crate::index::Repair::Occlude {
            extras.push(("repair", match self.s.repair {
                crate::index::Repair::Prune => "prune",
                _ => "append",
            }.to_string()));
        }
        if let Some(g) = self.cached_item_gap() {
            extras.push(("item_gap", format!("{g:?}")));
        }
        if self.generation != self.changes {
            extras.push(("generation", self.generation.to_string()));
        }
        if learned_snap.is_some() && effort_gen_snap != self.generation {
            extras.push(("effort_gen", effort_gen_snap.to_string()));
        }
        {
            use std::time::{SystemTime, UNIX_EPOCH};
            let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_nanos() as u64);
            let snap = nanos ^ ((std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)) ^ self.generation;
            extras.push(("snapshot_id", format!("{snap:016x}")));
        }
        w.u64(extras.len() as u64);
        for (k, v) in &extras {
            w.text(k);
            w.text(v);
        }
        st.write("links.u32", bytes_of(&self.graph.nbrs[..n * slots]))?;
        st.write("degree.u32", bytes_of(&self.graph.deg[..n]))?;
        st.write("alive.u8", &self.graph.alive[..n])?;
        st.write("ids.u64", bytes_of(&self.ext[..n]))?;
        let mut fl: Vec<u32> = self.free.clone();
        fl.extend_from_slice(&self.pending_free);
        st.write("free.u32", bytes_of(&fl))?;
        match &self.store {
            Store::Ram { data, .. } => st.write("numbers.f32", bytes_of(&data[..n * d]))?,
            Store::Mapped { map, .. } => st.write("numbers.f32", &map[..n * d * 4])?,
        }
        if let Some(c) = &self.codes {
            st.write("codes.u8", &c.data[..n * c.row_bytes()])?;
        } else {
            st.remove("codes.u8");
        }
        if let Some(t) = &self.train_q {
            st.write("train_q.f32", bytes_of(t))?;
        } else {
            st.remove("train_q.f32");
        }
        // popular items' extra links (part 3): how many each slot has, then all of them in slot order
        if self.graph.has_extra() {
            let flat: Vec<u32> = (0..n).flat_map(|u| self.graph.extra_links(u).iter().copied()).collect();
            st.write("extra_n.u8", &self.graph.extra_n[..n])?;
            st.write("extra.u32", bytes_of(&flat))?;
        } else {
            st.remove("extra_n.u8");
            st.remove("extra.u32");
        }
        st.write("usage.json", &usage)?;
        if let Some(t) = &self.tuning {
            let json = serde_json::to_vec_pretty(t).map_err(|e| Error(format!("tuning.json: {e}")))?;
            st.write("tuning.json", &json)?;
        } else {
            st.remove("tuning.json");
        }
        st.write("checked_q.f32", bytes_of(&checked_q))?;
        // meta.bin last: a folder without it is never taken for a complete index
        st.write("meta.bin", &w.0)?;
        st.commit()
    }

    /// Load an index saved with `save`. With `Numbers::Ssd` the full numbers stay in the file (searches only).
    pub fn load(dir: &Path, numbers: Numbers) -> Result<Index> {
        if cfg!(target_endian = "big") {
            return Err(Error("loading needs a little-endian machine".into()));
        }
        let meta = read_bounded(&dir.join("meta.bin"), "meta.bin")?;
        let mut r = R { b: &meta, at: 0 };
        if r.take(8)? != MAGIC {
            return Err(Error("not a vindex folder (meta.bin has the wrong magic word)".into()));
        }
        let version = r.u32()?;
        if version != 1 && version != VERSION {
            return Err(Error(format!("saved with format version {version}; this build reads versions 1 to {VERSION}")));
        }
        if r.u32()? != 0x0102_0304 {
            return Err(Error("saved on a machine with another byte order".into()));
        }
        let d = r.u64()? as usize;
        let metric = match r.u32()? {
            0 => Metric::Cos,
            1 => Metric::Ip,
            2 => Metric::L2,
            _ => return Err(Error("meta.bin: bad metric".into())),
        };
        let mut s = read_settings(&mut r)?;
        let (n, slots) = (r.u64()? as usize, r.u64()? as usize);
        if d == 0 || n == 0 || slots != s.slots() {
            return Err(Error("meta.bin: sizes do not fit together".into()));
        }
        let start = r.u64()? as u32;
        let (build_checks, change_checks, changes) = (r.u64()?, r.u64()?, r.u64()?);
        let ood = r.f32()?;
        let question_link_items = r.u64()? as usize;
        let (n_free, n_pending) = (r.u64()? as usize, r.u64()? as usize);
        let code_params = if r.u32()? == 1 { Some((r.f32s()?, r.f32s()?)) } else { None };
        let effort = if r.u32()? == 1 {
            Some(Learned { cuts: r.f32s()?, levels: r.usizes()?, correct: r.f64s()?, checks: r.f64s()?, questions: r.u64()? as usize })
        } else {
            None
        };
        let n_train = r.u64()? as usize;
        let extras: Vec<(String, String)> = if version >= 2 {
            let m = r.len(1 << 10)?;
            (0..m).map(|_| Ok((r.text()?, r.text()?))).collect::<Result<_>>()?
        } else {
            Vec::new()
        };
        // Load extensible settings before validating codes (e.g. 4-bit codes require 16-bit queries).
        for (k, v) in extras.iter().filter(|(k, _)| !matches!(k.as_str(), "item_gap" | "generation" | "effort_gen" | "snapshot_id")) {
            s.set(k, v)?;
        }
        // Migrate legacy pre-validation settings (`degree_slack < 1.0`, `max_batch_frac == 0.0`) from older saves.
        if s.degree_slack.is_finite() && s.degree_slack > 0.0 && s.degree_slack < 1.0 {
            s.degree_slack = 1.0;
        }
        if s.max_batch_frac == 0.0 {
            s.max_batch_frac = 1e-6;
        }
        Index::validate_settings(d, &s)?;
        if slots != s.slots() || n >= (1usize << 31) {
            return Err(Error("meta.bin: slots or item count invalid".into()));
        }
        if (code_params.is_some()) != (s.code_bits != 0) {
            return Err(Error("meta.bin: code_bits does not match presence of code parameters".into()));
        }
        if start as usize >= n || n_free.checked_add(n_pending).is_none_or(|t| t > n) {
            return Err(Error("meta.bin: start or free slots out of range".into()));
        }
        if let Some(ref e) = effort {
            let nl = e.levels.len();
            let want = nl.checked_mul(crate::effort::N_BINS);
            let max_level = n.max(100_000);
            if e.cuts.len() != crate::effort::N_BINS - 1
                || nl == 0
                || nl > crate::effort::L_GRID.len()
                || e.cuts.iter().any(|c| !c.is_finite())
                || e.levels.iter().any(|&l| l == 0 || l > max_level)
                || !e.levels.windows(2).all(|w| w[0] < w[1])
                || want.is_none_or(|w| e.correct.len() != w || e.checks.len() != w)
                || e.correct.iter().any(|&v| !v.is_finite() || v < 0.0)
                || e.checks.iter().any(|&v| !v.is_finite() || v < 0.0)
            {
                return Err(Error("meta.bin: learned effort table is damaged".into()));
            }
        }
        // Check expected array file sizes (and regular-file / non-sparse status) before allocating from untrusted headers.
        let check_size = |name: &str, count: usize, elem: usize| -> Result<()> {
            let want = count.checked_mul(elem).ok_or_else(|| Error(format!("meta.bin: {name} size overflows")))?;
            let (_, fmeta) = open_regular_meta(&dir.join(name), name)?;
            let size = fmeta.len() as usize;
            if size != want {
                return Err(Error(format!("{name} has {size} bytes, expected {want}: the folder is damaged or from another index")));
            }
            check_non_sparse(&fmeta, size, name)?;
            Ok(())
        };
        let n_slots = n.checked_mul(slots).ok_or_else(|| Error("meta.bin: link size overflows".into()))?;
        check_size("links.u32", n_slots, 4)?;
        check_size("degree.u32", n, 4)?;
        check_size("alive.u8", n, 1)?;
        check_size("ids.u64", n, 8)?;
        check_size("free.u32", n_free + n_pending, 4)?;
        check_size("numbers.f32", n.checked_mul(d).ok_or_else(|| Error("meta.bin: numbers size overflows".into()))?, 4)?;
        let load_spare = (s.spare as f64).min(2.0);
        let cap = n.max((n as f64 * (1.0 + load_spare)) as usize);
        if cap.checked_mul(slots).is_none() || cap.checked_mul(d).is_none() {
            return Err(Error("meta.bin: capacity overflows".into()));
        }
        let mut graph = Graph::try_new(cap, slots).ok_or_else(|| Error("meta.bin: graph allocation too large".into()))?;
        read_into(dir, "links.u32", &mut graph.nbrs[..n * slots])?;
        read_into(dir, "degree.u32", &mut graph.deg[..n])?;
        read_into(dir, "alive.u8", &mut graph.alive[..n])?;
        if graph.deg[..n].iter().any(|&k| k as usize > slots) || graph.nbrs[..n * slots].iter().any(|&v| v as usize >= n) {
            return Err(Error("links.u32 or degree.u32 point outside the index: the folder is damaged".into()));
        }
        let any_alive = graph.alive[..n].iter().any(|&a| a != 0);
        if any_alive && graph.alive[start as usize] == 0 {
            return Err(Error("meta.bin: start slot is dead while live items exist".into()));
        }
        if dir.join("extra_n.u8").exists() {
            let counts: Vec<u8> = read_numbers(dir, "extra_n.u8", n)?;
            let total: usize = counts.iter().map(|&k| k as usize).sum();
            let flat: Vec<u32> = read_numbers(dir, "extra.u32", total)?;
            if flat.iter().any(|&v| v as usize >= n) {
                return Err(Error("extra.u32 points outside the index: the folder is damaged".into()));
            }
            let mut lists = Vec::new();
            let mut at = 0;
            for (u, &k) in counts.iter().enumerate() {
                if k > 0 {
                    lists.push((u as u32, flat[at..at + k as usize].to_vec()));
                    at += k as usize;
                }
            }
            graph.set_extra(&lists);
        }
        let mut ext = try_vec_zeroed(cap, NO_ID, "ids.u64")?;
        read_into(dir, "ids.u64", &mut ext[..n])?;
        let mut slot_of = HashMap::new();
        slot_of.try_reserve(n).map_err(|_| Error("ids.u64: slot map allocation too large".into()))?;
        for u in 0..n {
            if graph.alive[u] != 0 {
                if ext[u] == NO_ID || ext[u] > i64::MAX as u64 {
                    return Err(Error(format!("ids.u64 has invalid id {} at live slot {u}", ext[u])));
                }
                if slot_of.insert(ext[u], u as u32).is_some() {
                    return Err(Error(format!("ids.u64 lists id {} twice", ext[u])));
                }
            }
        }
        let fl: Vec<u32> = read_numbers(dir, "free.u32", n_free + n_pending)?;
        let mut seen_free = vec![false; n];
        for &slot in &fl {
            if slot as usize >= n || graph.alive[slot as usize] != 0 || std::mem::replace(&mut seen_free[slot as usize], true) {
                return Err(Error("free.u32 holds an invalid, live, or duplicate slot: the folder is damaged".into()));
            }
        }
        let store = match numbers {
            Numbers::Ram => {
                let mut data = try_vec_zeroed(cap * d, 0f32, "numbers.f32")?;
                read_into(dir, "numbers.f32", &mut data[..n * d])?;
                crate::index::check_finite(&data[..n * d], "numbers.f32")?;
                Store::Ram { dim: d, data }
            }
            Numbers::Ssd => {
                let st = Store::mapped(&dir.join("numbers.f32"), d).map_err(io)?;
                if st.rows() != n {
                    return Err(Error("numbers.f32 does not hold one row per slot".into()));
                }
                st
            }
        };
        let codes = match code_params {
            Some((low, step)) => {
                if low.len() != d
                    || step.len() != d
                    || low.iter().any(|v| !v.is_finite())
                    || step.iter().any(|v| !v.is_finite() || *v <= 0.0)
                {
                    return Err(Error("meta.bin: copy scales are damaged or do not fit the dimension".into()));
                }
                let rb = Codes::row_bytes_for(d, s.code_bits);
                check_size("codes.u8", n.checked_mul(rb).ok_or_else(|| Error("meta.bin: codes size overflows".into()))?, 1)?;
                let cap_bytes = cap.checked_mul(rb).ok_or_else(|| Error("meta.bin: codes capacity overflows".into()))?;
                let cdata = try_vec_zeroed(cap_bytes, 0u8, "codes.u8")?;
                let mut c = Codes { dim: d, metric, low, step, data: cdata, norm2: Vec::new(), qbits: 32, bits: s.code_bits };
                read_into(dir, "codes.u8", &mut c.data[..n * rb])?;
                if metric == Metric::L2 {
                    c.norm2 = try_vec_zeroed(cap, 0.0f64, "codes norm2")?;
                    for u in 0..n {
                        c.recompute_norm2(u);
                    }
                }
                Some(c)
            }
            None => None,
        };
        let train_q = if n_train > 0 {
            let count = n_train.checked_mul(d).ok_or_else(|| Error("meta.bin: train_q size overflows".into()))?;
            let tq = read_numbers::<f32>(dir, "train_q.f32", count)?;
            crate::index::check_finite(&tq, "train_q.f32")?;
            Some(tq)
        } else {
            None
        };
        let mut idx = Index::new(d, metric, s)?;
        idx.store = store;
        idx.graph = graph;
        idx.ext = ext;
        idx.slot_of = slot_of;
        idx.n_used = n;
        idx.start = start;
        idx.build_checks = build_checks;
        idx.change_checks = change_checks;
        idx.changes = changes;
        idx.generation = if let Some((_, v)) = extras.iter().find(|(k, _)| k == "generation") {
            v.parse().map_err(|_| Error(format!("meta.bin: generation {v:?} is not a number")))?
        } else {
            changes
        };
        idx.ood_ratio = if ood.is_nan() { None } else { Some(ood) };
        idx.question_link_items = question_link_items;
        idx.free = fl[..n_free].to_vec();
        idx.pending_free = fl[n_free..].to_vec();
        idx.codes = codes;
        idx.set_learned(effort);
        if let Some((_, v)) = extras.iter().find(|(k, _)| k == "effort_gen") {
            let eg: u64 = v.parse().map_err(|_| Error(format!("meta.bin: effort_gen {v:?} is not a number")))?;
            idx.effort_gen.store(eg, std::sync::atomic::Ordering::Relaxed);
        }
        idx.train_q = train_q;
        if let Some((_, v)) = extras.iter().find(|(k, _)| k == "item_gap") {
            let g: f32 = v.parse().map_err(|_| Error(format!("meta.bin: item_gap {v:?} is not a number")))?;
            if g > 0.0 && g.is_finite() {
                *idx.item_gap.lock().unwrap_or_else(|e| e.into_inner()) = Some((g, idx.generation));
            }
        }
        // Apply query-quantization setting to loaded codes now that metadata is parsed.
        let qbits = idx.s.question_bits;
        if let Some(c) = idx.codes.as_mut() {
            c.qbits = qbits;
        }
        // what the build's tuning tried, when it ran
        let tp = dir.join("tuning.json");
        if tp.exists() {
            let text = read_bounded(&tp, "tuning.json")?;
            idx.tuning = Some(serde_json::from_slice(&text).map_err(|e| Error(format!("tuning.json: {e}")))?);
        }
        // usage stats: missing in version 1 folders
        let up = dir.join("usage.json");
        if up.exists() {
            let text = read_bounded(&up, "usage.json")?;
            let mut m: MonitorIn = serde_json::from_slice(&text).map_err(|e| Error(format!("usage.json: {e}")))?;
            if m.usage.fixed > m.usage.questions {
                return Err(Error("usage.json: fixed question count exceeds total questions".into()));
            }
            if m.spot_checks.sums.len() > 10_000 {
                return Err(Error(format!("usage.json: {} effort labels exceeds limit of 10000", m.spot_checks.sums.len())));
            }
            if m.checked.len() > crate::audit::WINDOW {
                return Err(Error(format!(
                    "usage.json: {} checked questions exceeds maximum window of {}",
                    m.checked.len(),
                    crate::audit::WINDOW
                )));
            }
            let q_count = m.checked.len().checked_mul(d).ok_or_else(|| Error("usage.json: checked_q size overflows".into()))?;
            let q: Vec<f32> = read_numbers(dir, "checked_q.f32", q_count)?;
            crate::index::check_finite(&q, "checked_q.f32")?;
            let default_epoch = m.spot_checks.table_epoch;
            for (rec, row) in m.checked.iter().zip(q.chunks_exact(d)) {
                let effort = match (rec.target, rec.list) {
                    (Some(t), None) => Effort::Target(t),
                    (None, Some(l)) => Effort::List(l),
                    _ => return Err(Error("usage.json: a checked question needs a target or a list size".into())),
                };
                m.spot_checks.window.push_back(crate::audit::Checked {
                    q: row.to_vec(),
                    effort,
                    k: rec.k,
                    correct: rec.correct,
                    kth: rec.kth,
                    tenth: rec.tenth,
                    generation: rec.generation,
                    table_epoch: rec.table_epoch.unwrap_or(default_epoch),
                });
            }
            idx.set_monitor(m.usage, m.spot_checks);
        }
        // Snapshot integrity check: ensure meta.bin did not change during load (guards concurrent save/load).
        let meta_after = read_bounded(&dir.join("meta.bin"), "meta.bin")?;
        if meta_after != meta {
            return Err(Error("the index folder changed while loading; retry load".into()));
        }
        // Flipped build copies are reconstructed lazily on first mutation (search never reads them).
        Ok(idx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::index::Effort;
    use crate::rng::Rng;

    fn data(n: usize, d: usize, seed: u64) -> Vec<f32> {
        let mut r = Rng::new(seed);
        (0..n * d).map(|_| (r.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5).collect()
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let p = std::env::temp_dir().join(format!("vindex-test-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&p);
        p
    }

    #[test]
    fn a_failed_save_keeps_the_old_index() {
        let d = 8;
        let s = Settings { learned_effort: false, tune: crate::index::Tune::Off, ..Settings::default() };
        let mut a = Index::new(d, Metric::L2, s).unwrap();
        a.build(&data(800, d, 1), &(0..800u64).collect::<Vec<_>>(), None).unwrap();
        let dir = tmp("failed-save");
        a.save(&dir).unwrap();
        let alive_before = fs::read(dir.join("alive.u8")).unwrap();
        // a later save that cannot finish: the target directory refuses new temporary files
        a.delete(3).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o555)).unwrap();
            assert!(a.save(&dir).is_err());
            fs::set_permissions(&dir, fs::Permissions::from_mode(0o755)).unwrap();
        }
        #[cfg(not(unix))]
        {
            let _ = &a;
        }
        let left: Vec<String> = fs::read_dir(&dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        assert!(left.iter().all(|f| !f.ends_with(".tmp")), "{left:?}");
        assert_eq!(fs::read(dir.join("alive.u8")).unwrap(), alive_before, "the folder still holds the first save");
        let old = Index::load(&dir, Numbers::Ram).unwrap();
        assert_eq!(old.stats().items, 800, "item 3, deleted after the first save, is still there");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_loaded_index_searches_and_changes_exactly_like_the_saved_one() {
        let d = 20;
        let x = data(2000, d, 1);
        let tq = data(400, d, 2);
        let q = data(60, d, 3);
        for (metric, bits) in [(Metric::Cos, 8), (Metric::Ip, 8), (Metric::L2, 8), (Metric::Cos, 4), (Metric::L2, 4)] {
            let s = Settings {
                r: 16,
                l_build: 40,
                q_rounds: 2,
                question_links: Switch::On,
                effort_questions: 300,
                code_bits: bits,
                question_bits: if bits == 4 { 16 } else { 32 },
                ..Settings::default()
            };
            let mut a = Index::new(d, metric, s).unwrap();
            let ids: Vec<u64> = (0..2000u64).map(|i| i * 3 + 7).collect();
            a.build(&x, &ids, Some(&tq)).unwrap();
            for i in 0..50u64 {
                a.delete(i * 3 + 7).unwrap();
            }
            let dir = tmp(&format!("{}-{bits}", metric.name()));
            a.save(&dir).unwrap();
            for mode in [Numbers::Ram, Numbers::Ssd] {
                let b = Index::load(&dir, mode).unwrap();
                for effort in [Effort::Target(0.95), Effort::List(60)] {
                    let (ra, rb) = (a.search(&q, 10, effort).unwrap(), b.search(&q, 10, effort).unwrap());
                    assert_eq!(ra.ids, rb.ids, "{metric:?} {mode:?}");
                    assert_eq!(ra.checks, rb.checks);
                }
            }
            // changes after loading behave exactly like changes before saving
            let mut b = Index::load(&dir, Numbers::Ram).unwrap();
            let extra = data(30, d, 4);
            for j in 0..30usize {
                a.add(100_000 + j as u64, &extra[j * d..(j + 1) * d]).unwrap();
                b.add(100_000 + j as u64, &extra[j * d..(j + 1) * d]).unwrap();
            }
            a.update(10 * 3 + 7 + 300, &extra[..d]).unwrap();
            b.update(10 * 3 + 7 + 300, &extra[..d]).unwrap();
            assert_eq!(a.search(&q, 10, Effort::List(60)).unwrap().ids, b.search(&q, 10, Effort::List(60)).unwrap().ids);
            // an index on SSD refuses changes
            let mut c = Index::load(&dir, Numbers::Ssd).unwrap();
            assert!(c.add(999_999, &extra[..d]).is_err());
            let _ = fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn damaged_or_foreign_folders_are_refused() {
        let d = 8;
        let x = data(300, d, 9);
        let s = Settings { r: 8, l_build: 20, learned_effort: false, question_links: Switch::Off, ..Settings::default() };
        let mut a = Index::new(d, Metric::L2, s).unwrap();
        a.build(&x, &(0..300u64).collect::<Vec<_>>(), None).unwrap();
        let dir = tmp("damaged");
        a.save(&dir).unwrap();
        // a cut-short links file
        let links = fs::read(dir.join("links.u32")).unwrap();
        fs::write(dir.join("links.u32"), &links[..links.len() - 4]).unwrap();
        assert!(Index::load(&dir, Numbers::Ram).err().expect("refused").0.contains("links.u32"));
        fs::write(dir.join("links.u32"), &links).unwrap();
        // a link pointing outside the index
        let mut bad = links.clone();
        bad[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        fs::write(dir.join("links.u32"), &bad).unwrap();
        assert!(Index::load(&dir, Numbers::Ram).is_err());
        fs::write(dir.join("links.u32"), &links).unwrap();
        // another format version, and not an index at all
        let mut meta = fs::read(dir.join("meta.bin")).unwrap();
        meta[8] = 99;
        fs::write(dir.join("meta.bin"), &meta).unwrap();
        assert!(Index::load(&dir, Numbers::Ram).err().expect("refused").0.contains("version"));
        fs::write(dir.join("meta.bin"), b"hello").unwrap();
        assert!(Index::load(&dir, Numbers::Ram).is_err());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn usage_and_part_2_facts_survive_saving_and_version_1_folders_still_load() {
        let d = 12;
        let x = data(800, d, 5);
        let tq = data(200, d, 6);
        let s = Settings { r: 12, l_build: 30, effort_questions: 150, track_usage: false, ..Settings::default() };
        let mut a = Index::new(d, Metric::Cos, s).unwrap();
        a.build(&x, &(0..800u64).collect::<Vec<_>>(), Some(&tq)).unwrap();
        a.s.track_usage = true;
        a.s.audit_budget = 1e12; // spot-check every question
        a.search(&data(40, d, 7), 10, Effort::Target(0.9)).unwrap();
        a.search(&data(5, d, 8), 10, Effort::List(30)).unwrap();
        a.audit();
        let gap = a.item_gap().unwrap();
        let dir = tmp("usage");
        a.save(&dir).unwrap();
        let b = Index::load(&dir, Numbers::Ram).unwrap();
        assert_eq!(a.usage(), b.usage());
        assert_eq!((b.usage().calls, b.usage().questions, b.usage().fixed), (2, 45, 5));
        assert_eq!(b.cached_item_gap(), Some(gap));
        assert!(b.s.track_usage);
        assert_eq!(b.s.audit_budget, 1e12);
        // the spot checks, margins included (they use the checked questions' spread)
        assert_eq!(a.spot_report(), b.spot_report());
        assert_eq!(a.spot_report().estimates.len(), 2);
        let (qa, qb) = (a.checked_questions(), b.checked_questions());
        assert_eq!(qa.len(), 45);
        assert!(qa.iter().zip(&qb).all(|(x, y)| x.q == y.q && x.correct == y.correct && x.kth == y.kth));
        // a version 1 folder: no text pairs at the end of meta.bin, no usage.json
        let mut meta = fs::read(dir.join("meta.bin")).unwrap();
        let tail = 8 + 2 * 8 + "track_usage".len() + "true".len() + 2 * 8 + "audit_budget".len()
            + format!("{:?}", a.s.audit_budget).len() + 2 * 8 + "effort_apart".len() + "true".len()
            + 2 * 8 + "relearn_every".len() + a.s.relearn_every.to_string().len()
            + 2 * 8 + "tune".len() + if a.s.tune == crate::index::Tune::Auto { "auto" } else { "off" }.len() + 2 * 8 + "tune_target".len() + format!("{:?}", a.s.tune_target).len()
            + 2 * 8 + "max_bytes_per_item".len() + 1
            + 2 * 8 + "renumber".len() + "true".len()
            + 2 * 8 + "question_bits".len() + 2
            + 2 * 8 + "item_gap".len() + format!("{gap:?}").len()
            + 2 * 8 + "snapshot_id".len() + 16;
        meta.truncate(meta.len() - tail);
        meta[8..12].copy_from_slice(&1u32.to_le_bytes());
        fs::write(dir.join("meta.bin"), &meta).unwrap();
        fs::remove_file(dir.join("usage.json")).unwrap();
        let c = Index::load(&dir, Numbers::Ram).unwrap();
        assert_eq!(c.usage(), crate::usage::Usage::default());
        assert!(c.cached_item_gap().is_none());
        assert_eq!(c.search(&tq[..d * 3], 10, Effort::List(30)).unwrap().ids, a.search(&tq[..d * 3], 10, Effort::List(30)).unwrap().ids);
        let _ = fs::remove_dir_all(&dir);
    }
}
