//! The full numbers, one row of `dim` floats per slot: in memory, or a file mapped from disk (SSD mode).

#![allow(unsafe_code)]

use std::fs::OpenOptions;
use std::path::Path;

use memmap2::Mmap;

/// Where the full numbers live.
pub enum Store {
    /// In memory, slot-major.
    Ram { dim: usize, data: Vec<f32> },
    /// A read-only file of slot-major little-endian floats, read on demand by the OS (SSD mode).
    Mapped { dim: usize, rows: usize, map: Mmap },
}

impl Store {
    pub fn ram(dim: usize, capacity: usize) -> Self {
        Store::Ram { dim, data: vec![0.0; capacity * dim] }
    }

    /// Fallible RAM store allocation (returns `None` on overflow or OOM instead of aborting).
    pub fn try_ram(dim: usize, capacity: usize) -> Option<Self> {
        let count = capacity.checked_mul(dim)?;
        if count.checked_mul(std::mem::size_of::<f32>())? > isize::MAX as usize {
            return None;
        }
        let mut data = Vec::new();
        data.try_reserve_exact(count).ok()?;
        data.resize(count, 0.0);
        Some(Store::Ram { dim, data })
    }

    /// Map `path` (written by `persist`) read-only. Rows must be complete.
    /// Rejects symlinks and non-regular files (such as `/dev/zero` or FIFOs) before mapping.
    pub fn mapped(path: &Path, dim: usize) -> std::io::Result<Self> {
        let lmeta = std::fs::symlink_metadata(path)?;
        if !lmeta.file_type().is_file() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "numbers file must be a regular file (not a symlink or special file)",
            ));
        }
        let mut opts = OpenOptions::new();
        opts.read(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            let flags = crate::persist::safe_open_flags();
            if flags != 0 {
                opts.custom_flags(flags);
            }
        }
        let f = opts.open(path)?;
        let fmeta = f.metadata()?;
        if !fmeta.is_file() {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidInput, "numbers file must be a regular file"));
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if lmeta.dev() != fmeta.dev() || lmeta.ino() != fmeta.ino() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "numbers file changed while opening",
                ));
            }
        }
        // SAFETY: the file is only read, and nothing in this process writes it while mapped.
        // Callers hosting untrusted tenants should copy into a service-owned read-only directory
        // or load with `Numbers::Ram` to prevent external truncation SIGBUS.
        let map = unsafe { Mmap::map(&f)? };
        let bytes = map.len();
        if dim == 0 || bytes % (dim * 4) != 0 {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "numbers file is not whole rows"));
        }
        if !(map.as_ptr() as usize).is_multiple_of(4) {
            return Err(std::io::Error::new(std::io::ErrorKind::InvalidData, "numbers file is not 4-byte aligned"));
        }
        Ok(Store::Mapped { dim, rows: bytes / (dim * 4), map })
    }

    pub fn rows(&self) -> usize {
        match self {
            Store::Ram { dim, data } => data.len() / dim.max(&1),
            Store::Mapped { rows, .. } => *rows,
        }
    }

    #[inline]
    pub fn row(&self, slot: usize) -> &[f32] {
        match self {
            Store::Ram { dim, data } => &data[slot * dim..(slot + 1) * dim],
            Store::Mapped { dim, map, .. } => {
                let b = &map[slot * dim * 4..(slot + 1) * dim * 4];
                // SAFETY: the map is 4-byte aligned (checked in `mapped`), rows are whole, and any bit
                // pattern is a valid f32. Little-endian is assumed (checked when saving and loading).
                unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, *dim) }
            }
        }
    }

    /// Write a row (memory mode only; changes need the numbers in memory).
    pub fn set(&mut self, slot: usize, x: &[f32]) {
        match self {
            Store::Ram { dim, data } => data[slot * *dim..(slot + 1) * *dim].copy_from_slice(x),
            Store::Mapped { .. } => panic!("the full numbers are on SSD (read-only); load with numbers=\"ram\" to change items"),
        }
    }

    pub fn grow(&mut self, capacity: usize) {
        if let Store::Ram { dim, data } = self {
            if data.len() < capacity * *dim {
                data.resize(capacity * *dim, 0.0);
            }
        }
    }

    pub fn resize_to(&mut self, capacity: usize) {
        if let Store::Ram { dim, data } = self {
            let target = capacity * *dim;
            let shrinking = target < data.len();
            data.resize(target, 0.0);
            if shrinking {
                data.shrink_to_fit();
            }
        }
    }

    pub fn is_mapped(&self) -> bool {
        matches!(self, Store::Mapped { .. })
    }

    /// Ask the OS to start reading these rows now (SSD mode), so the re-checks overlap their reads.
    pub fn prefetch_rows(&self, slots: &[u32]) {
        if let Store::Mapped { dim, map, .. } = self {
            for &s in slots {
                let start = s as usize * dim * 4;
                let _ = map.advise_range(memmap2::Advice::WillNeed, start, dim * 4);
            }
        }
    }
}
