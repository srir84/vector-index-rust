//! Saving to a folder and loading back (ARCHITECTURE.md, "Files on disk").
//!
//! Every file is little-endian. Saves write an immutable `snap-<tag>/` directory under an exclusive `LOCK`
//! file, fsync all payloads and the snapshot directory, then atomically replace a single-line `CURRENT`
//! pointer file before pruning obsolete snapshots. Legacy flat v1/v2 folders (without `CURRENT`) remain
//! readable for backward compatibility.

use std::collections::HashMap;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, RwLock};

use crate::audit::SpotChecks;
use crate::codes::Codes;
use crate::effort::{KTable, Learned, MAX_CALIBRATED_K};
use crate::graph::{ExtraLinks, Graph};
use crate::index::{
    BuildSpaceKind, Calibrated, Effort, Error, Index, Monitor, Repair, Result, Settings, Switch, Tune, NO_ID,
};
use crate::metric::Metric;
use crate::pod::{as_bytes, as_bytes_mut, Pod};
use crate::store::Store;
use crate::usage::Usage;

const MAGIC: &[u8; 8] = b"VINDEX\0\0";
const EFFORT_K_MAGIC: &[u8; 4] = b"VIXK";
/// Version 2 appends extensible key=value metadata at the end of `meta.bin` while keeping version 1 folders readable.
const VERSION: u32 = 2;

/// Cap metadata/JSON files at 16 MiB so a crafted file cannot OOM `load`.
const MAX_META_BYTES: u64 = 16 << 20;
/// Cap `effort_k.bin` at 64 KiB (real multi-k tables are < 4 KiB).
const MAX_EFFORT_K_BYTES: u64 = 64 << 10;

/// Legacy flat-folder filenames removed only AFTER a new atomic `CURRENT` snapshot is durable.
const LEGACY_FLAT_FILES: &[&str] = &[
    "meta.bin",
    "links.u32",
    "degree.u32",
    "alive.u8",
    "ids.u64",
    "free.u32",
    "numbers.f32",
    "codes.u8",
    "train_q.f32",
    "extra_n.u8",
    "extra.u32",
    "usage.json",
    "tuning.json",
    "checked_q.f32",
    "effort_k.bin",
];

/// Where the full numbers go when loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Numbers {
    /// Read into memory: searches and changes.
    Ram,
    /// Left in the file, read by the OS when needed: searches only.
    Ssd,
}

/// Options controlling [`Index::load_with_options`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct LoadOptions {
    /// Optional upper bound on estimated peak RAM bytes allocated during load (excluding memory-mapped
    /// `numbers.f32` bytes in [`Numbers::Ssd`] mode). Recommended when loading untrusted index folders.
    pub max_memory_bytes: Option<usize>,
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
    fn usize_checked(&mut self, label: &str) -> Result<usize> {
        let raw = self.u64()?;
        usize::try_from(raw).map_err(|_| Error(format!("meta.bin: {label} overflows usize")))
    }
    fn u32_from_u64(&mut self, label: &str) -> Result<u32> {
        let raw = self.u64()?;
        u32::try_from(raw).map_err(|_| Error(format!("meta.bin: {label} overflows u32")))
    }
    fn u8_from_u32(&mut self, label: &str) -> Result<u8> {
        let raw = self.u32()?;
        u8::try_from(raw).map_err(|_| Error(format!("meta.bin: {label} overflows u8")))
    }
    fn bool_u32(&mut self, label: &str) -> Result<bool> {
        match self.u32()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(Error(format!("meta.bin: invalid boolean tag for {label}"))),
        }
    }
    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn len(&mut self, limit: usize) -> Result<usize> {
        let n = self.usize_checked("length")?;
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
        (0..n).map(|_| self.usize_checked("usize entry")).collect()
    }
    fn text(&mut self) -> Result<String> {
        let n = self.len((self.b.len() - self.at).min(1 << 20))?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| Error("meta.bin holds text that is not UTF-8".into()))
    }
}

/// Platform flags for atomic symlink/FIFO-safe read-only opens (`O_NOFOLLOW | O_NONBLOCK`).
#[cfg(unix)]
pub(crate) fn safe_open_flags() -> i32 {
    libc::O_NOFOLLOW | libc::O_NONBLOCK
}

fn sync_dir(dir: &Path) -> Result<()> {
    #[cfg(unix)]
    {
        fs::File::open(dir).and_then(|d| d.sync_all()).map_err(io)?;
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
    Ok(())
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
        opts.custom_flags(safe_open_flags());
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

fn file_size(fmeta: &fs::Metadata, label: &str) -> Result<usize> {
    usize::try_from(fmeta.len()).map_err(|_| Error(format!("{label}: file size overflows usize")))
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

/// Read a small metadata/JSON file safely (regular file only, capped at `MAX_META_BYTES`).
fn read_bounded(path: &Path, label: &str) -> Result<Vec<u8>> {
    read_bounded_limit(path, label, MAX_META_BYTES)
}

fn read_bounded_limit(path: &Path, label: &str, max_bytes: u64) -> Result<Vec<u8>> {
    let (f, fmeta) = open_regular_meta(path, label)?;
    let size = file_size(&fmeta, label)?;
    if fmeta.len() > max_bytes {
        return Err(Error(format!("{label}: exceeds maximum size of {max_bytes} bytes")));
    }
    let mut buf = Vec::new();
    buf.try_reserve_exact(size).map_err(|_| Error(format!("{label}: allocation too large")))?;
    f.take(max_bytes + 1).read_to_end(&mut buf).map_err(|e| Error(format!("{label}: {e}")))?;
    if buf.len() as u64 > max_bytes {
        return Err(Error(format!("{label}: exceeds maximum size of {max_bytes} bytes")));
    }
    Ok(buf)
}

/// Validate a `CURRENT` snapshot directory name strictly (`snap-` followed by 1..=64 `[0-9a-f.]` chars),
/// preventing path traversal (`..`, `/`, NUL) when loading untrusted folders.
fn valid_snap_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("snap-") else {
        return false;
    };
    !rest.is_empty() && rest.len() <= 64 && rest.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f' | b'.'))
}

/// Resolve the active snapshot directory for `dir`.
/// - If `dir/CURRENT` exists: parse strictly, verify non-symlink directory, return `(dir/snap-..., true)`.
///   Never silently falls back to legacy flat files when `CURRENT` exists and is damaged.
/// - If `dir/CURRENT` does not exist: treat `dir` as a legacy flat v1/v2 folder `(dir, false)`.
fn resolve_snapshot_dir(dir: &Path) -> Result<(PathBuf, bool)> {
    let cur = dir.join("CURRENT");
    match fs::symlink_metadata(&cur) {
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok((dir.to_path_buf(), false)),
        Err(e) => return Err(Error(format!("CURRENT: {e}"))),
        Ok(_) => {}
    }
    let raw = read_bounded(&cur, "CURRENT")?;
    let text = std::str::from_utf8(&raw).map_err(|_| Error("CURRENT is not valid UTF-8".into()))?;
    let name = text.trim_end_matches(['\r', '\n']);
    if !valid_snap_name(name) {
        return Err(Error(format!("CURRENT points to an invalid snapshot name {name:?}")));
    }
    let snap = dir.join(name);
    let smeta = fs::symlink_metadata(&snap).map_err(|e| Error(format!("snapshot {name}: {e}")))?;
    if !smeta.file_type().is_dir() {
        return Err(Error(format!("snapshot {name} must be a regular directory (not a symlink)")));
    }
    Ok((snap, true))
}

/// Atomic snapshot writer: holds an exclusive lock on `dir/LOCK`, writes all files into a fresh
/// `dir/snap-<tag>/` directory, fsyncs payloads and directory, atomically replaces `dir/CURRENT`
/// via `CURRENT.<tag>.tmp`, and prunes old snapshots / legacy flat files only AFTER commit is durable.
struct SnapshotWriter<'a> {
    dir: &'a Path,
    _lock: fs::File,
    snap_name: String,
    snap_dir: PathBuf,
    current_tmp: PathBuf,
    created_snap_dir: bool,
    created_current_tmp: bool,
    committed: bool,
}

impl<'a> SnapshotWriter<'a> {
    fn begin(dir: &'a Path) -> Result<Self> {
        use std::sync::atomic::{AtomicU64, Ordering};
        use std::time::{SystemTime, UNIX_EPOCH};
        fs::create_dir_all(dir).map_err(io)?;
        let lock_path = dir.join("LOCK");
        let mut lopts = fs::OpenOptions::new();
        lopts.read(true).write(true).create(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            lopts.mode(0o600);
        }
        let lock = lopts.open(&lock_path).map_err(io)?;
        lock.try_lock().map_err(|e| match e {
            fs::TryLockError::WouldBlock => Error("another save is already in progress on this folder".into()),
            fs::TryLockError::Error(err) => io(err),
        })?;

        static SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_nanos() as u64);
        let mut z = nanos
            ^ ((std::process::id() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
            ^ seq.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let tag = format!("{}.{seq}.{z:016x}", std::process::id());
        let snap_name = format!("snap-{tag}");
        let snap_dir = dir.join(&snap_name);
        let current_tmp = dir.join(format!("CURRENT.{tag}.tmp"));

        let mut db = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            db.mode(0o700);
        }
        db.create(&snap_dir).map_err(io)?;
        Ok(SnapshotWriter {
            dir,
            _lock: lock,
            snap_name,
            snap_dir,
            current_tmp,
            created_snap_dir: true,
            created_current_tmp: false,
            committed: false,
        })
    }

    fn write(&mut self, name: &'static str, bytes: &[u8]) -> Result<()> {
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut f = opts.open(self.snap_dir.join(name)).map_err(io)?;
        f.write_all(bytes).map_err(io)?;
        f.sync_all().map_err(io)
    }

    fn commit(mut self) -> Result<()> {
        // 1. Make all files inside snap-<tag>/ durable before exposing it via CURRENT.
        sync_dir(&self.snap_dir)?;
        sync_dir(self.dir)?;

        // 2. Write and fsync CURRENT.<tag>.tmp, then atomically rename over CURRENT.
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut cf = opts.open(&self.current_tmp).map_err(io)?;
        self.created_current_tmp = true;
        cf.write_all(format!("{}\n", self.snap_name).as_bytes()).map_err(io)?;
        cf.sync_all().map_err(io)?;
        drop(cf);

        fs::rename(&self.current_tmp, self.dir.join("CURRENT")).map_err(io)?;
        self.created_current_tmp = false;
        self.committed = true;
        sync_dir(self.dir)?;

        // 3. Under the exclusive LOCK, prune obsolete snap-* directories and any legacy flat files.
        let live_name = fs::read_to_string(self.dir.join("CURRENT"))
            .ok()
            .map(|s| s.trim_end_matches(['\r', '\n']).to_string())
            .filter(|s| valid_snap_name(s))
            .unwrap_or_else(|| self.snap_name.clone());
        if let Ok(entries) = fs::read_dir(self.dir) {
            for entry in entries.flatten() {
                let fname = entry.file_name();
                let Some(s) = fname.to_str() else { continue };
                if s.starts_with("snap-") && s != live_name {
                    let _ = fs::remove_dir_all(entry.path());
                }
            }
        }
        for legacy in LEGACY_FLAT_FILES {
            let _ = fs::remove_file(self.dir.join(legacy));
        }
        let _ = sync_dir(self.dir);
        Ok(())
    }
}

impl Drop for SnapshotWriter<'_> {
    fn drop(&mut self) {
        if !self.committed {
            if self.created_current_tmp {
                let _ = fs::remove_file(&self.current_tmp);
            }
            if self.created_snap_dir {
                let _ = fs::remove_dir_all(&self.snap_dir);
            }
        }
    }
}

/// An already-opened and verified regular file descriptor ready to be read directly into memory.
struct OpenFile {
    file: fs::File,
    size: usize,
    label: &'static str,
}

impl OpenFile {
    fn open(dir: &Path, label: &'static str, want_count: usize, elem_size: usize) -> Result<Self> {
        let want = want_count
            .checked_mul(elem_size)
            .ok_or_else(|| Error(format!("meta.bin: {label} size overflows")))?;
        let (file, fmeta) = open_regular_meta(&dir.join(label), label)?;
        let size = file_size(&fmeta, label)?;
        if size != want {
            return Err(Error(format!("{label} has {size} bytes, expected {want}: the folder is damaged or from another index")));
        }
        check_non_sparse(&fmeta, size, label)?;
        Ok(OpenFile { file, size, label })
    }

    fn read_into<T: Pod>(mut self, out: &mut [T]) -> Result<()> {
        let want = std::mem::size_of_val(out);
        if self.size != want {
            return Err(Error(format!("{}: size mismatch ({} vs {want})", self.label, self.size)));
        }
        self.file.read_exact(as_bytes_mut(out)).map_err(io)
    }

    fn read_vec<T: Pod>(mut self, count: usize) -> Result<Vec<T>> {
        let mut v = try_vec_zeroed(count, T::default(), self.label)?;
        self.file.read_exact(as_bytes_mut(&mut v)).map_err(io)?;
        Ok(v)
    }
}

/// usage.json: the usage counters, the spot checks' counts, and the spot-checked questions (their numbers are in
/// checked_q.f32, in the same order). Optional L2 telemetry fields (`l2_gap`, `item_gap_l2`) are omitted when empty
/// so older v2 readers silently ignore them on rollback.
#[derive(serde::Serialize)]
struct MonitorOut<'a> {
    usage: &'a Usage,
    spot_checks: &'a SpotChecks,
    checked: Vec<CheckedRec>,
    #[serde(skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    l2_gap: &'a std::collections::BTreeMap<i16, u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    item_gap_l2: Option<f64>,
}

#[derive(serde::Deserialize)]
struct MonitorIn {
    usage: Usage,
    spot_checks: SpotChecks,
    #[serde(default)]
    checked: Vec<CheckedRec>,
    #[serde(default)]
    l2_gap: std::collections::BTreeMap<i16, u64>,
    #[serde(default)]
    item_gap_l2: Option<f64>,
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

fn repair_str(r: Repair) -> &'static str {
    match r {
        Repair::Occlude => "occlude",
        Repair::Prune => "prune",
        Repair::Append => "append",
    }
}

fn switch_str(s: Switch) -> &'static str {
    match s {
        Switch::Auto => "auto",
        Switch::On => "on",
        Switch::Off => "off",
    }
}

fn tune_str(t: Tune) -> &'static str {
    match t {
        Tune::Auto => "auto",
        Tune::Off => "off",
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
        r: r.usize_checked("r")?,
        l_build: r.usize_checked("l_build")?,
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
        code_bits: r.u8_from_u32("code_bits")?,
        rerank: r.usize_checked("rerank")?,
        question_links: match r.u32()? {
            0 => Switch::Auto,
            1 => Switch::On,
            2 => Switch::Off,
            _ => return Err(bad("question-link switch")),
        },
        ood_ratio: r.f32()?,
        q_topk: r.usize_checked("q_topk")?,
        q_links_max: r.usize_checked("q_links_max")?,
        q_rounds: r.usize_checked("q_rounds")?,
        learned_effort: r.bool_u32("learned_effort")?,
        effort_questions: r.usize_checked("effort_questions")?,
        n_replace: r.usize_checked("n_replace")?,
        qlinks_refresh_every: r.u64()?,
        cleanup_batch: r.usize_checked("cleanup_batch")?,
        spare: r.f32()?,
        // Extensible metadata pairs follow at the end of `meta.bin` (parsed in `load`).
        ..Settings::default()
    })
}

/// Validate deserialized `usage.json` semantics so crafted JSON cannot panic reporting or loop relearning.
fn validate_monitor(m: &MonitorIn) -> Result<()> {
    if m.usage.fixed > m.usage.questions {
        return Err(Error("usage.json: fixed question count exceeds total questions".into()));
    }
    // Every positive finite f32 squared L2 distance fits in L2_GAP_MIN_BIN..=L2_GAP_MAX_BIN (plus i16::MIN for 0.0).
    for &k in m.l2_gap.keys() {
        if k != i16::MIN && !(crate::usage::L2_GAP_MIN_BIN..=crate::usage::L2_GAP_MAX_BIN).contains(&k) {
            return Err(Error(format!("usage.json: l2_gap bucket {k} out of valid finite range")));
        }
    }
    if let Some(g) = m.item_gap_l2 {
        if !g.is_finite() || g < 0.0 {
            return Err(Error(format!("usage.json: invalid item_gap_l2 {g:?}")));
        }
    }
    if m.spot_checks.sums.len() > 10_000 {
        return Err(Error(format!("usage.json: {} effort labels exceeds limit of 10000", m.spot_checks.sums.len())));
    }
    if !m.spot_checks.avg_checks.is_finite() || m.spot_checks.avg_checks < 0.0 {
        return Err(Error("usage.json: avg_checks must be finite and non-negative".into()));
    }
    for (lbl, s) in &m.spot_checks.sums {
        if lbl.starts_with("target ") {
            let Some(t) = crate::audit::parse_target_label(lbl) else {
                return Err(Error(format!("usage.json: invalid target label {lbl:?}")));
            };
            if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                return Err(Error(format!("usage.json: target label {lbl:?} out of [0, 1]")));
            }
        }
        if !s.sum.is_finite()
            || !s.sum_sq.is_finite()
            || s.sum < 0.0
            || s.sum_sq < 0.0
            || s.sum > s.questions as f64 + 1e-6
            || s.correct > s.answers
        {
            return Err(Error(format!("usage.json: damaged sums for {lbl:?}")));
        }
    }
    if m.checked.len() > crate::audit::WINDOW {
        return Err(Error(format!(
            "usage.json: {} checked questions exceeds maximum window of {}",
            m.checked.len(),
            crate::audit::WINDOW
        )));
    }
    for rec in &m.checked {
        if rec.k == 0 || rec.k > 100_000 || rec.correct as usize > rec.k {
            return Err(Error("usage.json: checked question has invalid k or correct count".into()));
        }
        if !rec.kth.is_finite() || !rec.tenth.is_finite() {
            return Err(Error("usage.json: checked question has non-finite distance".into()));
        }
        if let Some(t) = rec.target {
            if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                return Err(Error("usage.json: checked question target out of [0, 1]".into()));
            }
        }
    }
    Ok(())
}

impl Index {
    /// Save to `dir` (created if needed) as an atomic immutable snapshot (`snap-<tag>/` + `CURRENT`).
    pub fn save(&self, dir: &Path) -> Result<()> {
        if cfg!(target_endian = "big") {
            return Err(Error("saving needs a little-endian machine".into()));
        }
        if self.n_used == 0 {
            return Err(Error("nothing to save: the index is empty".into()));
        }
        let mut st = SnapshotWriter::begin(dir)?;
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
        // Snapshot monitor + calibrated effort together under lock, then serialize JSON outside the lock
        // so searches are never stalled by pretty-printing `usage.json`.
        let (calib_snap, usage_snap, l2_gap_snap, spot_snap, checked_recs, checked_q) = {
            let m = self.monitor();
            let calib_snap = self.calibrated();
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
            let checked_recs: Vec<CheckedRec> = kept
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
            let checked_q: Vec<f32> = kept.iter().flat_map(|c| c.q.iter().copied()).collect();
            let spot_snap = SpotChecks {
                credit: 0.0,
                pick: m.spot.pick,
                sums: m.spot.sums.clone(),
                checks: m.spot.checks,
                dropped: m.spot.dropped,
                since_learn: m.spot.since_learn,
                table_epoch: m.spot.table_epoch,
                avg_checks: m.spot.avg_checks,
                seen_queries: m.spot.seen_queries,
                pending: Vec::new(),
                window: Default::default(),
            };
            (calib_snap, m.usage.clone(), m.l2_gap.clone(), spot_snap, checked_recs, checked_q)
        };
        let item_gap_l2 = (self.metric == Metric::L2).then(|| self.cached_item_gap_f64()).flatten();
        let usage_json = serde_json::to_vec_pretty(&MonitorOut {
            usage: &usage_snap,
            spot_checks: &spot_snap,
            checked: checked_recs,
            l2_gap: &l2_gap_snap,
            item_gap_l2,
        })
        .map_err(|e| Error(format!("usage.json: {e}")))?;

        match calib_snap.as_deref() {
            Some(c) => {
                w.u32(1);
                w.f32s(&c.table.cuts);
                w.usizes(&c.table.levels);
                w.f64s(&c.table.correct);
                w.f64s(&c.table.checks);
                w.u64(c.table.questions as u64);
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
            ("tune", tune_str(self.s.tune).to_string()),
            ("tune_target", format!("{:?}", self.s.tune_target)),
            ("max_bytes_per_item", self.s.max_bytes_per_item.to_string()),
            ("renumber", self.s.renumber.to_string()),
            ("question_bits", self.s.question_bits.to_string()),
        ];
        if self.s.popular_links != Switch::Auto {
            extras.push(("popular_links", switch_str(self.s.popular_links).to_string()));
        }
        if self.s.repair != Repair::Occlude {
            extras.push(("repair", repair_str(self.s.repair).to_string()));
        }
        if self.metric != Metric::L2 {
            if let Some(g) = self.cached_item_gap_f64() {
                extras.push(("item_gap", format!("{:?}", g as f32)));
            }
        }
        if self.generation != self.changes {
            extras.push(("generation", self.generation.to_string()));
        }
        if let Some(c) = calib_snap.as_deref() {
            if c.generation != self.generation {
                extras.push(("effort_gen", c.generation.to_string()));
            }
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
        st.write("links.u32", as_bytes(&self.graph.nbrs[..n * slots]))?;
        st.write("degree.u32", as_bytes(&self.graph.deg[..n]))?;
        st.write("alive.u8", &self.graph.alive[..n])?;
        st.write("ids.u64", as_bytes(&self.ext[..n]))?;
        let mut fl: Vec<u32> = self.free.clone();
        fl.extend_from_slice(&self.pending_free);
        st.write("free.u32", as_bytes(&fl))?;
        match &self.store {
            Store::Ram { data, .. } => st.write("numbers.f32", as_bytes(&data[..n * d]))?,
            Store::Mapped { map, .. } => st.write("numbers.f32", &map[..n * d * 4])?,
        }
        if let Some(c) = &self.codes {
            st.write("codes.u8", &c.data[..n * c.row_bytes()])?;
        }
        if let Some(t) = &self.train_q {
            st.write("train_q.f32", as_bytes(t))?;
        }
        if let Some(ex) = &self.graph.extra {
            let flat: Vec<u32> = (0..n).flat_map(|u| self.graph.extra_links(u).iter().copied()).collect();
            st.write("extra_n.u8", &ex.n[..n])?;
            st.write("extra.u32", as_bytes(&flat))?;
        }
        st.write("usage.json", &usage_json)?;
        if let Some(t) = &self.tuning {
            let json = serde_json::to_vec_pretty(t).map_err(|e| Error(format!("tuning.json: {e}")))?;
            st.write("tuning.json", &json)?;
        }
        st.write("checked_q.f32", as_bytes(&checked_q))?;
        if let Some(c) = calib_snap.as_deref() {
            if c.table.has_k_calibration() {
                let write_kt = |kw: &mut W, opt: &Option<KTable>| match opt {
                    Some(kt) => {
                        kw.u32(1);
                        kw.u64(kt.k as u64);
                        kw.u64(kt.questions as u64);
                        kw.usizes(&kt.levels);
                        kw.f64s(&kt.correct);
                        kw.f64s(&kt.checks);
                    }
                    None => kw.u32(0),
                };
                let mut kw = W(Vec::new());
                kw.0.extend_from_slice(EFFORT_K_MAGIC);
                kw.u32(1);
                kw.u32(0x0102_0304);
                write_kt(&mut kw, &c.table.k1);
                write_kt(&mut kw, &c.table.k100);
                st.write("effort_k.bin", &kw.0)?;
            }
        }
        st.write("meta.bin", &w.0)?;
        st.commit()
    }

    /// Load an index saved with `save`. With `Numbers::Ssd` the full numbers stay in the file (searches only).
    pub fn load(dir: &Path, numbers: Numbers) -> Result<Index> {
        Self::load_with_options(dir, numbers, LoadOptions::default())
    }

    /// Load an index saved with `save` under explicit [`LoadOptions`] (such as a peak RAM memory budget).
    pub fn load_with_options(dir: &Path, numbers: Numbers, opts: LoadOptions) -> Result<Index> {
        if cfg!(target_endian = "big") {
            return Err(Error("loading needs a little-endian machine".into()));
        }
        let (snap_dir, is_snapshot) = resolve_snapshot_dir(dir)?;
        let dir = snap_dir.as_path();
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
        let d = r.usize_checked("dim")?;
        let metric = match r.u32()? {
            0 => Metric::Cos,
            1 => Metric::Ip,
            2 => Metric::L2,
            _ => return Err(Error("meta.bin: bad metric".into())),
        };
        let mut s = read_settings(&mut r)?;
        let (n, slots) = (r.usize_checked("n")?, r.usize_checked("slots")?);
        if d == 0 || n == 0 || slots != s.slots() {
            return Err(Error("meta.bin: sizes do not fit together".into()));
        }
        let start = r.u32_from_u64("start")?;
        let (build_checks, change_checks, changes) = (r.u64()?, r.u64()?, r.u64()?);
        let ood = r.f32()?;
        let question_link_items = r.usize_checked("question_link_items")?;
        let (n_free, n_pending) = (r.usize_checked("n_free")?, r.usize_checked("n_pending")?);
        let code_params = match r.u32()? {
            0 => None,
            1 => Some((r.f32s()?, r.f32s()?)),
            _ => return Err(Error("meta.bin: invalid code presence tag".into())),
        };
        let mut effort = match r.u32()? {
            0 => None,
            1 => Some(Learned {
                cuts: r.f32s()?,
                levels: r.usizes()?,
                correct: r.f64s()?,
                checks: r.f64s()?,
                questions: r.usize_checked("effort questions")?,
                k1: None,
                k100: None,
            }),
            _ => return Err(Error("meta.bin: invalid effort presence tag".into())),
        };
        let n_train = r.usize_checked("n_train")?;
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
        // Migrate legacy pre-validation settings from older saves.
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
        if code_params.is_some() != (s.code_bits != 0) {
            return Err(Error("meta.bin: code_bits does not match presence of code parameters".into()));
        }
        if start as usize >= n || n_free.checked_add(n_pending).is_none_or(|t| t > n) {
            return Err(Error("meta.bin: start or free slots out of range".into()));
        }
        let ek_path = dir.join("effort_k.bin");
        let mut ek_size_bytes = 0usize;
        if let Some(ref mut e) = effort {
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
            match fs::symlink_metadata(&ek_path) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(Error(format!("effort_k.bin: {err}"))),
                Ok(lmeta) => {
                    let sz = file_size(&lmeta, "effort_k.bin")?;
                    if let Some(budget) = opts.max_memory_bytes {
                        if sz > budget {
                            return Err(Error(format!("effort_k.bin ({sz} bytes) exceeds max_memory_bytes ({budget})")));
                        }
                    }
                    ek_size_bytes = sz;
                    let ek_bytes = read_bounded_limit(&ek_path, "effort_k.bin", MAX_EFFORT_K_BYTES)?;
                    let mut kr = R { b: &ek_bytes, at: 0 };
                    if kr.take(4)? != EFFORT_K_MAGIC || kr.u32()? != 1 || kr.u32()? != 0x0102_0304 {
                        return Err(Error("effort_k.bin: bad header".into()));
                    }
                    let read_kt = |kr: &mut R<'_>, is_k1: bool| -> Result<Option<KTable>> {
                        match kr.u32()? {
                            0 => Ok(None),
                            1 => {
                                let k = kr.usize_checked("effort_k k")?;
                                let questions = kr.usize_checked("effort_k questions")?;
                                let levels = kr.usizes()?;
                                let correct = kr.f64s()?;
                                let checks = kr.f64s()?;
                                let kl = levels.len();
                                let kwant = kl.checked_mul(crate::effort::N_BINS);
                                let k_ok = if is_k1 { k == 1 } else { k > 10 && k <= MAX_CALIBRATED_K };
                                let max_corr = (k as f64) * (questions as f64);
                                if !k_ok
                                    || questions == 0
                                    || kl == 0
                                    || kl > crate::effort::L_GRID.len() + 1
                                    || levels.iter().any(|&l| l == 0 || l > max_level)
                                    || levels[0] < k
                                    || !levels.windows(2).all(|w| w[0] < w[1])
                                    || kwant.is_none_or(|w| correct.len() != w || checks.len() != w)
                                    || correct.iter().any(|&v| !v.is_finite() || v < 0.0 || v > max_corr + 1e-6)
                                    || checks.iter().any(|&v| !v.is_finite() || v < 0.0)
                                {
                                    return Err(Error("effort_k.bin: table is damaged".into()));
                                }
                                Ok(Some(KTable { k, questions, levels, correct, checks }))
                            }
                            _ => Err(Error("effort_k.bin: invalid presence tag".into())),
                        }
                    };
                    let k1 = read_kt(&mut kr, true)?;
                    let k100 = read_kt(&mut kr, false)?;
                    if kr.at != kr.b.len() {
                        return Err(Error("effort_k.bin: unexpected trailing bytes".into()));
                    }
                    e.k1 = k1;
                    e.k100 = k100;
                }
            }
        } else {
            match fs::symlink_metadata(&ek_path) {
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {}
                Err(err) => return Err(Error(format!("effort_k.bin: {err}"))),
                Ok(_) => return Err(Error("effort_k.bin present without an effort table in meta.bin".into())),
            }
        }

        // Open and validate every required payload descriptor ONCE before allocating memory.
        let n_slots = n.checked_mul(slots).ok_or_else(|| Error("meta.bin: link size overflows".into()))?;
        let n_dim = n.checked_mul(d).ok_or_else(|| Error("meta.bin: numbers size overflows".into()))?;
        let f_links = OpenFile::open(dir, "links.u32", n_slots, 4)?;
        let f_deg = OpenFile::open(dir, "degree.u32", n, 4)?;
        let f_alive = OpenFile::open(dir, "alive.u8", n, 1)?;
        let f_ids = OpenFile::open(dir, "ids.u64", n, 8)?;
        let f_free = OpenFile::open(dir, "free.u32", n_free + n_pending, 4)?;
        let f_numbers = match numbers {
            Numbers::Ram => Some(OpenFile::open(dir, "numbers.f32", n_dim, 4)?),
            Numbers::Ssd => {
                // Verify regular/non-sparse size on disk before mmap.
                let _ = OpenFile::open(dir, "numbers.f32", n_dim, 4)?;
                None
            }
        };
        let load_spare = (s.spare as f64).min(2.0);
        let cap = n.max((n as f64 * (1.0 + load_spare)) as usize);
        let cap_slots = cap.checked_mul(slots).ok_or_else(|| Error("meta.bin: capacity overflows".into()))?;
        let cap_dim = cap.checked_mul(d).ok_or_else(|| Error("meta.bin: capacity overflows".into()))?;

        let rb = if code_params.is_some() { Codes::row_bytes_for(d, s.code_bits) } else { 0 };
        let f_codes = if code_params.is_some() {
            let n_code_bytes = n.checked_mul(rb).ok_or_else(|| Error("meta.bin: codes size overflows".into()))?;
            Some(OpenFile::open(dir, "codes.u8", n_code_bytes, 1)?)
        } else {
            None
        };
        let f_train_q = if n_train > 0 {
            let count = n_train.checked_mul(d).ok_or_else(|| Error("meta.bin: train_q size overflows".into()))?;
            Some(OpenFile::open(dir, "train_q.f32", count, 4)?)
        } else {
            None
        };
        let f_extra_n = match fs::symlink_metadata(dir.join("extra_n.u8")) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(Error(format!("extra_n.u8: {e}"))),
            Ok(_) => Some(OpenFile::open(dir, "extra_n.u8", n, 1)?),
        };

        // Closed-form peak RAM budget check BEFORE allocating any large buffer.
        let mut mem_est = 0usize;
        if let Some(budget) = opts.max_memory_bytes {
            let mut add = |b: usize| -> Result<()> {
                mem_est = mem_est.checked_add(b).ok_or_else(|| Error("load memory estimate overflows".into()))?;
                if mem_est > budget {
                    return Err(Error(format!("load requires ~{mem_est} bytes, exceeding max_memory_bytes ({budget})")));
                }
                Ok(())
            };
            add(ek_size_bytes)?;
            add(cap_slots.checked_mul(4).ok_or_else(|| Error("graph bytes overflow".into()))?)?;
            add(cap.checked_mul(5).ok_or_else(|| Error("graph meta overflow".into()))?)?; // deg + alive
            add(cap.checked_mul(8).ok_or_else(|| Error("ids bytes overflow".into()))?)?;
            add(n.checked_mul(24).ok_or_else(|| Error("slot map overflow".into()))?)?;
            if matches!(numbers, Numbers::Ram) {
                add(cap_dim.checked_mul(4).ok_or_else(|| Error("numbers bytes overflow".into()))?)?;
            }
            if f_codes.is_some() {
                add(cap.checked_mul(rb).ok_or_else(|| Error("codes bytes overflow".into()))?)?;
                if metric == Metric::L2 {
                    add(cap.checked_mul(8).ok_or_else(|| Error("norm2 bytes overflow".into()))?)?;
                }
            }
            if let Some(ref fq) = f_train_q {
                add(fq.size)?;
            }
            if f_extra_n.is_some() {
                add(cap.checked_mul(5).ok_or_else(|| Error("extra meta overflow".into()))?)?;
            }
        }

        let mut graph = Graph::try_new(cap, slots).ok_or_else(|| Error("meta.bin: graph allocation too large".into()))?;
        f_links.read_into(&mut graph.nbrs[..n_slots])?;
        f_deg.read_into(&mut graph.deg[..n])?;
        f_alive.read_into(&mut graph.alive[..n])?;
        if graph.deg[..n].iter().any(|&k| k as usize > slots) || graph.nbrs[..n_slots].iter().any(|&v| v as usize >= n) {
            return Err(Error("links.u32 or degree.u32 point outside the index: the folder is damaged".into()));
        }
        let any_alive = graph.alive[..n].iter().any(|&a| a != 0);
        if any_alive && graph.alive[start as usize] == 0 {
            return Err(Error("meta.bin: start slot is dead while live items exist".into()));
        }
        if let Some(f_en) = f_extra_n {
            let counts: Vec<u8> = f_en.read_vec(n)?;
            let total: usize = counts.iter().map(|&k| k as usize).sum();
            if u32::try_from(total).is_err() {
                return Err(Error("extra.u32: total extra links overflow u32".into()));
            }
            if let Some(budget) = opts.max_memory_bytes {
                let extra_bytes = total.checked_mul(4).ok_or_else(|| Error("extra.u32 bytes overflow".into()))?;
                mem_est = mem_est.checked_add(extra_bytes).ok_or_else(|| Error("load memory estimate overflows".into()))?;
                if mem_est > budget {
                    return Err(Error(format!("load requires ~{mem_est} bytes (with extra.u32), exceeding max_memory_bytes ({budget})")));
                }
            }
            let flat: Vec<u32> = OpenFile::open(dir, "extra.u32", total, 4)?.read_vec(total)?;
            if flat.iter().any(|&v| v as usize >= n) {
                return Err(Error("extra.u32 points outside the index: the folder is damaged".into()));
            }
            let mut at = try_vec_zeroed(cap, 0u32, "extra_at")?;
            let mut en = try_vec_zeroed(cap, 0u8, "extra_n")?;
            let mut off = 0u32;
            for (u, &k) in counts.iter().enumerate() {
                if k > 0 {
                    at[u] = off;
                    en[u] = k;
                    off += k as u32;
                }
            }
            graph.extra = Some(ExtraLinks { at, n: en, flat });
        }
        let mut ext = try_vec_zeroed(cap, NO_ID, "ids.u64")?;
        f_ids.read_into(&mut ext[..n])?;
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
            } else {
                ext[u] = NO_ID;
            }
        }
        let fl: Vec<u32> = f_free.read_vec(n_free + n_pending)?;
        let mut seen_free = try_vec_zeroed(n, false, "free validation")?;
        let mut ready_free = try_vec_zeroed(n, false, "ready free validation")?;
        for (idx_f, &slot) in fl.iter().enumerate() {
            let si = slot as usize;
            if si >= n || graph.alive[si] != 0 || std::mem::replace(&mut seen_free[si], true) {
                return Err(Error("free.u32 holds an invalid, live, or duplicate slot: the folder is damaged".into()));
            }
            if idx_f < n_free {
                ready_free[si] = true;
            }
        }
        if n_free > 0 {
            for u in 0..n {
                if graph.alive[u] != 0
                    && (graph.links(u).iter().any(|&v| ready_free[v as usize])
                        || graph.extra_links(u).iter().any(|&v| ready_free[v as usize]))
                {
                    return Err(Error("free.u32 marks a slot as ready while live edges still point to it".into()));
                }
            }
        }
        let store = match f_numbers {
            Some(fn_ram) => {
                let mut data = try_vec_zeroed(cap_dim, 0f32, "numbers.f32")?;
                fn_ram.read_into(&mut data[..n_dim])?;
                crate::index::check_finite(&data[..n_dim], "numbers.f32")?;
                Store::Ram { dim: d, data }
            }
            None => {
                let st = Store::mapped(&dir.join("numbers.f32"), d).map_err(io)?;
                if st.rows() != n {
                    return Err(Error("numbers.f32 does not hold one row per slot".into()));
                }
                st
            }
        };
        let codes = match (code_params, f_codes) {
            (Some((low, step)), Some(fc)) => {
                if low.len() != d
                    || step.len() != d
                    || low.iter().any(|v| !v.is_finite())
                    || step.iter().any(|v| !v.is_finite() || *v <= 0.0)
                {
                    return Err(Error("meta.bin: copy scales are damaged or do not fit the dimension".into()));
                }
                let cap_bytes = cap.checked_mul(rb).ok_or_else(|| Error("meta.bin: codes capacity overflows".into()))?;
                let mut cdata = try_vec_zeroed(cap_bytes, 0u8, "codes.u8")?;
                fc.read_into(&mut cdata[..n * rb])?;
                let mut c = Codes { dim: d, metric, low, step, data: cdata, norm2: Vec::new(), qbits: s.question_bits, bits: s.code_bits };
                if metric == Metric::L2 {
                    c.norm2 = try_vec_zeroed(cap, 0.0f64, "codes norm2")?;
                    for u in 0..n {
                        c.recompute_norm2(u);
                    }
                }
                Some(c)
            }
            (None, None) => None,
            _ => unreachable!(),
        };
        let train_q = match f_train_q {
            Some(fq) => {
                let tq: Vec<f32> = fq.read_vec(n_train * d)?;
                crate::index::check_finite(&tq, "train_q.f32")?;
                Some(tq)
            }
            None => None,
        };
        let generation: u64 = if let Some((_, v)) = extras.iter().find(|(k, _)| k == "generation") {
            v.parse().map_err(|_| Error(format!("meta.bin: generation {v:?} is not a number")))?
        } else {
            changes
        };
        let effort_gen: u64 = if let Some((_, v)) = extras.iter().find(|(k, _)| k == "effort_gen") {
            v.parse().map_err(|_| Error(format!("meta.bin: effort_gen {v:?} is not a number")))?
        } else {
            generation
        };
        let item_gap_meta = if metric != Metric::L2 {
            if let Some((_, v)) = extras.iter().find(|(k, _)| k == "item_gap") {
                let g: f32 = v.parse().map_err(|_| Error(format!("meta.bin: item_gap {v:?} is not a number")))?;
                (g > 0.0 && g.is_finite()).then_some((g as f64, generation))
            } else {
                None
            }
        } else {
            None
        };
        let tuning = {
            let tp = dir.join("tuning.json");
            match fs::symlink_metadata(&tp) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(Error(format!("tuning.json: {e}"))),
                Ok(_) => {
                    let text = read_bounded(&tp, "tuning.json")?;
                    Some(serde_json::from_slice(&text).map_err(|e| Error(format!("tuning.json: {e}")))?)
                }
            }
        };
        let (monitor, table_epoch, item_gap_l2) = {
            let up = dir.join("usage.json");
            match fs::symlink_metadata(&up) {
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => (Monitor::default(), 0u64, None),
                Err(e) => return Err(Error(format!("usage.json: {e}"))),
                Ok(_) => {
                    let text = read_bounded(&up, "usage.json")?;
                    let mut m: MonitorIn = serde_json::from_slice(&text).map_err(|e| Error(format!("usage.json: {e}")))?;
                    validate_monitor(&m)?;
                    let q_count = m.checked.len().checked_mul(d).ok_or_else(|| Error("usage.json: checked_q size overflows".into()))?;
                    let q_bytes = q_count.checked_mul(4).ok_or_else(|| Error("usage.json: checked_q bytes overflow".into()))?;
                    if let Some(budget) = opts.max_memory_bytes {
                        let total = mem_est.checked_add(q_bytes).ok_or_else(|| Error("load memory estimate overflows".into()))?;
                        if total > budget {
                            return Err(Error(format!("load requires ~{total} bytes (with checked_q.f32), exceeding max_memory_bytes ({budget})")));
                        }
                    }
                    let mut f_checked = OpenFile::open(dir, "checked_q.f32", q_count, 4)?;
                    let default_epoch = m.spot_checks.table_epoch;
                    for rec in &m.checked {
                        let effort = match (rec.target, rec.list) {
                            (Some(t), None) => Effort::Target(t),
                            (None, Some(l)) => Effort::List(l),
                            _ => return Err(Error("usage.json: a checked question needs a target or a list size".into())),
                        };
                        let mut row = try_vec_zeroed(d, 0.0f32, "checked_q.f32")?;
                        f_checked.file.read_exact(as_bytes_mut(&mut row)).map_err(io)?;
                        crate::index::check_finite(&row, "checked_q.f32")?;
                        m.spot_checks.window.push_back(crate::audit::Checked {
                            q: row,
                            effort,
                            k: rec.k,
                            correct: rec.correct,
                            kth: rec.kth,
                            tenth: rec.tenth,
                            generation: rec.generation,
                            table_epoch: rec.table_epoch.unwrap_or(default_epoch),
                        });
                    }
                    let ep = m.spot_checks.table_epoch;
                    let l2_gap = if metric == Metric::L2 { m.l2_gap } else { Default::default() };
                    let gap_l2 = if metric == Metric::L2 {
                        m.item_gap_l2.filter(|&g| g > 0.0 && g.is_finite()).map(|g| (g, generation))
                    } else {
                        None
                    };
                    (Monitor { usage: m.usage, spot: m.spot_checks, l2_gap }, ep, gap_l2)
                }
            }
        };
        let item_gap_cached = if metric == Metric::L2 { item_gap_l2 } else { item_gap_meta };
        // For legacy flat folders (without immutable snap-<tag>/ directories), verify meta.bin didn't change mid-load.
        if !is_snapshot {
            let meta_after = read_bounded(&dir.join("meta.bin"), "meta.bin")?;
            if meta_after != meta {
                return Err(Error("the index folder changed while loading; retry load".into()));
            }
        }
        let calibrated = effort.map(|table| Arc::new(Calibrated { table, epoch: table_epoch, generation: effort_gen }));
        // Exhaustive struct construction: adding any field to `Index` requires wiring it here at compile time.
        Ok(Index {
            dim: d,
            metric,
            s,
            store,
            flipped: None,
            graph,
            ext,
            slot_of,
            n_used: n,
            start,
            build_checks,
            change_checks,
            effort: RwLock::new(calibrated),
            train_q,
            ood_ratio: if ood.is_nan() { None } else { Some(ood) },
            question_link_items,
            codes,
            free: fl[..n_free].to_vec(),
            pending_free: fl[n_free..].to_vec(),
            changes,
            generation,
            link_scratch: crate::build::LinkScratch::default(),
            monitor: Mutex::new(monitor),
            item_gap: Mutex::new(item_gap_cached),
            tuning,
            build_health: None,
            #[cfg(feature = "research")]
            buckets: None,
            progress: Arc::default(),
        })
    }
}

/// Resolve the active snapshot directory inside a saved folder (for tests and inspection tools).
#[doc(hidden)]
pub fn active_snapshot_dir(dir: &Path) -> PathBuf {
    resolve_snapshot_dir(dir).map(|(p, _)| p).unwrap_or_else(|_| dir.to_path_buf())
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
        let snap1 = active_snapshot_dir(&dir);
        let alive_before = fs::read(snap1.join("alive.u8")).unwrap();
        // a later save that cannot finish: the target directory refuses new snapshot creation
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
        assert_eq!(fs::read(active_snapshot_dir(&dir).join("alive.u8")).unwrap(), alive_before, "the folder still holds the first save");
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
        let snap = active_snapshot_dir(&dir);
        // a cut-short links file
        let links = fs::read(snap.join("links.u32")).unwrap();
        fs::write(snap.join("links.u32"), &links[..links.len() - 4]).unwrap();
        assert!(Index::load(&dir, Numbers::Ram).err().expect("refused").message().contains("links.u32"));
        fs::write(snap.join("links.u32"), &links).unwrap();
        // a link pointing outside the index
        let mut bad = links.clone();
        bad[0..4].copy_from_slice(&u32::MAX.to_le_bytes());
        fs::write(snap.join("links.u32"), &bad).unwrap();
        assert!(Index::load(&dir, Numbers::Ram).is_err());
        fs::write(snap.join("links.u32"), &links).unwrap();
        // another format version, and not an index at all
        let mut meta = fs::read(snap.join("meta.bin")).unwrap();
        meta[8] = 99;
        fs::write(snap.join("meta.bin"), &meta).unwrap();
        assert!(Index::load(&dir, Numbers::Ram).err().expect("refused").message().contains("version"));
        fs::write(snap.join("meta.bin"), b"hello").unwrap();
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
        assert_eq!(b.cached_item_gap_f64().map(|g| g as f32), Some(gap));
        assert!(b.s.track_usage);
        assert_eq!(b.s.audit_budget, 1e12);
        // the spot checks, margins included (they use the checked questions' spread)
        assert_eq!(a.spot_report(), b.spot_report());
        assert_eq!(a.spot_report().estimates.len(), 2);
        let (qa, qb) = (a.checked_questions(), b.checked_questions());
        assert_eq!(qa.len(), 45);
        assert!(qa.iter().zip(&qb).all(|(x, y)| x.q == y.q && x.correct == y.correct && x.kth == y.kth));
        // a version 1 flat folder: copy snapshot files to a flat folder, strip v2 tail and usage.json
        let snap = active_snapshot_dir(&dir);
        let v1_dir = tmp("usage-v1-flat");
        fs::create_dir_all(&v1_dir).unwrap();
        for entry in fs::read_dir(&snap).unwrap() {
            let entry = entry.unwrap();
            let name = entry.file_name();
            if name != "usage.json" {
                fs::copy(entry.path(), v1_dir.join(name)).unwrap();
            }
        }
        let mut meta = fs::read(v1_dir.join("meta.bin")).unwrap();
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
        fs::write(v1_dir.join("meta.bin"), &meta).unwrap();
        let c = Index::load(&v1_dir, Numbers::Ram).unwrap();
        assert_eq!(c.usage(), crate::usage::Usage::default());
        assert!(c.cached_item_gap_f64().is_none());
        assert_eq!(c.search(&tq[..d * 3], 10, Effort::List(30)).unwrap().ids, a.search(&tq[..d * 3], 10, Effort::List(30)).unwrap().ids);
        let _ = fs::remove_dir_all(&dir);
        let _ = fs::remove_dir_all(&v1_dir);
    }
}
