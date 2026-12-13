//! Asking the chip to start loading memory before it is needed, so several reads overlap instead of waiting
//! one after another. Hints only: results never change.

#![allow(unsafe_code)]

use std::sync::OnceLock;

/// The chip's cache line: 128 bytes on Apple's M chips (`sysctl hw.cachelinesize`), 64 on most others.
#[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
pub const LINE: usize = 128;
#[cfg(not(all(target_arch = "aarch64", target_vendor = "apple")))]
pub const LINE: usize = 64;
/// Regions up to this long get a hint every 64 bytes; longer ones one hint per line. Measured on the M3 Max (step
/// 20): one hint per 128-byte line made 768-byte rows 14% faster (half the hints, less queueing) but 200-byte rows
/// 5% slower.
const SHORT: usize = 256;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
struct PrefetchConfig {
    wide_row_bytes: usize,
    lookahead: usize,
    rerank_cap: usize,
}

fn parse_env_usize(raw: Option<&str>, default: usize, max: usize) -> usize {
    raw.and_then(|s| s.trim().parse::<usize>().ok()).map(|v| v.min(max)).unwrap_or(default)
}

fn config() -> PrefetchConfig {
    static CFG: OnceLock<PrefetchConfig> = OnceLock::new();
    *CFG.get_or_init(|| PrefetchConfig {
        wide_row_bytes: parse_env_usize(std::env::var("VINDEX_WIDE_ROW_BYTES").ok().as_deref(), LINE, 65_536),
        lookahead: parse_env_usize(std::env::var("VINDEX_PREFETCH_AHEAD").ok().as_deref(), 8, 256),
        rerank_cap: parse_env_usize(std::env::var("VINDEX_PREFETCH_RERANK").ok().as_deref(), 256, 4096),
    })
}

/// Code-row size above which beam traversal uses rolling lookahead prefetch (`VINDEX_WIDE_ROW_BYTES`, default `LINE`).
#[inline]
pub(crate) fn wide_row_bytes() -> usize {
    config().wide_row_bytes
}

/// Rolling lookahead distance in rows during beam traversal (`VINDEX_PREFETCH_AHEAD`, default `8`; `0` disables prefetch).
#[inline]
pub(crate) fn lookahead() -> usize {
    config().lookahead
}

/// Maximum full-vector rows prefetched ahead of exact reranking (`VINDEX_PREFETCH_RERANK`, default `256`; `0` disables).
#[inline]
pub(crate) fn rerank_prefetch_cap() -> usize {
    config().rerank_cap
}

/// Start loading the memory that holds `bytes` bytes from `ptr`.
#[inline(always)]
pub fn prefetch_bytes(ptr: *const u8, bytes: usize) {
    #[cfg(all(target_arch = "aarch64", target_vendor = "apple"))]
    if bytes == LINE {
        prefetch_line(ptr);
        if (ptr as usize) & (LINE - 1) != 0 {
            prefetch_line(ptr.wrapping_add(LINE - 1));
        }
        return;
    }
    if bytes <= SHORT {
        let mut off = 0;
        while off < bytes {
            prefetch_line(ptr.wrapping_add(off));
            off += 64;
        }
        return;
    }
    // one hint per line, from the line holding the first byte to the line holding the last (rows rarely start on a
    // line boundary)
    let lead = ptr as usize & (LINE - 1);
    let first = ptr.wrapping_sub(lead);
    let mut off = 0;
    while off < lead + bytes {
        prefetch_line(first.wrapping_add(off));
        off += LINE;
    }
}

#[inline(always)]
fn prefetch_line(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: PRFM is a hint; it never faults, even on an invalid address, and touches no registers or flags.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{0}]", in(reg) p, options(nostack, readonly, preserves_flags));
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: PREFETCHT0 is a hint and never faults.
    unsafe {
        std::arch::x86_64::_mm_prefetch(p as *const i8, std::arch::x86_64::_MM_HINT_T0);
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let _ = p;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefetch_env_parsing_and_defaults_are_bounded() {
        assert_eq!(parse_env_usize(None, 8, 256), 8);
        assert_eq!(parse_env_usize(Some("0"), 8, 256), 0);
        assert_eq!(parse_env_usize(Some(" 4 "), 8, 256), 4);
        assert_eq!(parse_env_usize(Some("999999"), 8, 256), 256);
        assert_eq!(parse_env_usize(Some("bogus"), 8, 256), 8);
        assert_eq!(parse_env_usize(Some("-1"), 8, 256), 8);
        assert!(wide_row_bytes() <= 65_536);
        assert!(lookahead() <= 256);
        assert!(rerank_prefetch_cap() <= 4096);
    }
}
