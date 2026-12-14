//! `vindex`: a self-tuning embedded vector search index in pure Rust.
//!
//! Combines a Vamana/DiskANN proximity graph with SQ8/SQ4 quantized SIMD traversal
//! (ARM NEON/SDOT and runtime-dispatched x86_64 AVX-512F/BW/VNNI + AVX2+FMA),
//! Möbius-transformed build space for maximum inner product (MIPS), query-guided
//! links for out-of-distribution (OOD) workloads, per-query recall-targeted early
//! stopping, and unbiased online recall auditing.
//!
//! # Quickstart
//!
//! Build immediately on Day 0 without training queries, adapt online once real
//! queries arrive, then search with a recall target (`Effort::Target(0.95)`):
//!
//! ```
//! use vindex::{Effort, Index, Metric, Settings};
//!
//! # fn main() -> vindex::Result<()> {
//! let (n, dim) = (256, 16);
//! let mut s = 1u64;
//! let mut next_f32 = || {
//!     s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
//!     let z = (s ^ (s >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
//!     ((z ^ (z >> 31)) >> 40) as f32 / (1u64 << 24) as f32 - 0.5
//! };
//! let items: Vec<f32> = (0..n * dim).map(|_| next_f32()).collect();
//! let train_q: Vec<f32> = (0..64 * dim).map(|_| next_f32()).collect();
//! let query: Vec<f32> = items[..dim].to_vec();
//!
//! // Day 0: instant build without IDs or training queries
//! let mut idx = Index::new(dim, Metric::Cos, Settings::default())?;
//! idx.build_auto_ids(&items, None)?;
//! let cold = idx.search(&query, 5, Effort::List(40))?;
//! assert_eq!(cold.ids[0], 0);
//!
//! // Adapt online to representative query traffic and search by recall target
//! idx.adapt_queries(&train_q)?;
//! let out = idx.search(&query, 5, Effort::Target(0.95))?;
//! assert_eq!(out.ids.len(), 5);
//! assert_eq!(out.ids[0], 0);
//!
//! // Incremental mutations in place
//! idx.add(10_000, &query)?;
//! idx.delete(0)?;
//! let after = idx.search(&query, 5, Effort::Target(0.95))?;
//! assert!(after.ids.contains(&10_000));
//! assert!(!after.ids.contains(&0));
//! # Ok(())
//! # }
//! ```
//!
//! # Persistence and SSD mode
//!
//! Save an index to a folder and reload either fully in RAM (`Numbers::Ram`, mutable)
//! or with full `float32` vectors memory-mapped from disk (`Numbers::Ssd`, read-only):
//!
//! ```
//! use vindex::{Effort, Index, Metric, Numbers, Settings};
//!
//! # fn main() -> vindex::Result<()> {
//! let (n, dim) = (64, 8);
//! let items: Vec<f32> = (0..n * dim)
//!     .map(|i| (((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40) as f32) / (1u64 << 24) as f32)
//!     .collect();
//! let mut idx = Index::new(dim, Metric::L2, Settings::default())?;
//! idx.build_auto_ids(&items, None)?;
//!
//! let dir = std::env::temp_dir().join(format!("vindex-doc-{}", std::process::id()));
//! idx.save(&dir)?;
//! let ssd = Index::load(&dir, Numbers::Ssd)?;
//! let out = ssd.search(&items[..dim], 3, Effort::List(32))?;
//! assert_eq!(out.ids[0], 0);
//! std::fs::remove_dir_all(&dir).ok();
//! # Ok(())
//! # }
//! ```

#![deny(unsafe_code)]
// Index loops are kept where they follow SIMD lane order or index several arrays together, and internal
// builders take disjoint fields as separate arguments to keep borrows clean.
#![allow(clippy::needless_range_loop, clippy::too_many_arguments)]

pub(crate) mod audit;
#[cfg(feature = "research")]
#[doc(hidden)]
pub mod buckets;
pub(crate) mod build;
pub(crate) mod changes;
pub(crate) mod codes;
#[cfg(feature = "research")]
#[doc(hidden)]
pub mod debug;
pub(crate) mod effort;
pub(crate) mod graph;
pub(crate) mod index;
pub(crate) mod layout;
pub(crate) mod metric;
pub(crate) mod persist;
pub(crate) mod pod;
pub(crate) mod prefetch;
pub(crate) mod progress;
pub(crate) mod prune;
pub(crate) mod qlinks;
pub(crate) mod rng;
pub(crate) mod score;
pub(crate) mod search;
pub(crate) mod store;
pub(crate) mod suggest;
pub(crate) mod tune;
pub(crate) mod usage;

pub use audit::{Checked, Estimate};
pub use changes::CompactReport;
pub use effort::MAX_CALIBRATED_K;
pub use index::{
    AdaptReport, BuildOptions, BuildSpaceKind, Effort, Error, FilterStrategy, FilteredSearchOut, Index, Memory,
    Repair, Result, SearchOut, Settings, SpotReport, Stats, Switch, Tune,
};
pub use metric::{simd_backend, Metric};
pub use persist::{LoadOptions, Numbers};
pub use progress::{Progress, ProgressNow};
pub use suggest::Suggestion;
pub use tune::{Trial, Tuning};
pub use usage::{Usage, UsageReport};

/// Internal workspace-only exports for Python research helpers, kernel examples, and integration tests.
/// Not part of the semver-guaranteed public API.
#[doc(hidden)]
pub mod __internal {
    pub use crate::audit::{parse_target_label, SpotChecks};
    #[cfg(feature = "research")]
    pub use crate::buckets;
    pub use crate::codes::{dot_u8, dot_u8_n, Codes, Prepared};
    #[cfg(feature = "research")]
    pub use crate::debug;
    pub use crate::index::estimate_build_bytes;
    pub use crate::metric::{dot, dot_n, normalize};
    pub use crate::persist::active_snapshot_dir;

    /// IEEE 754 binary16 -> binary32 exact conversion (handles +/-0, subnormals, normals, +/-Inf, NaN).
    #[inline]
    pub fn f16_to_f32(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exp = ((bits >> 10) & 0x1F) as u32;
        let mant = (bits & 0x03FF) as u32;
        let out = if exp == 0 {
            if mant == 0 {
                sign
            } else {
                let shift = mant.leading_zeros() - 21; // 1..=10
                let norm_mant = (mant << shift) & 0x03FF;
                let f32_exp = (127 - 14 - shift) << 23;
                sign | f32_exp | (norm_mant << 13)
            }
        } else if exp == 31 {
            if mant == 0 {
                sign | 0x7F80_0000
            } else {
                sign | 0x7FC0_0000 | (mant << 13)
            }
        } else {
            let f32_exp = (exp + (127 - 15)) << 23;
            sign | f32_exp | (mant << 13)
        };
        f32::from_bits(out)
    }

    /// BFloat16 -> binary32 exact lossless conversion (preserves +/-0, subnormals, normals, +/-Inf, NaN).
    #[inline]
    pub fn bf16_to_f32(bits: u16) -> f32 {
        f32::from_bits((bits as u32) << 16)
    }

    #[cfg(test)]
    mod tests {
        use super::{bf16_to_f32, f16_to_f32};

        #[test]
        fn f16_and_bf16_conversion_covers_all_65536_bit_patterns() {
            for bits in 0u16..=u16::MAX {
                let got = f16_to_f32(bits);
                let sign = (bits >> 15) != 0;
                let exp = (bits >> 10) & 0x1F;
                let mant = bits & 0x03FF;
                if exp == 0 {
                    if mant == 0 {
                        assert_eq!(got, 0.0);
                        assert_eq!(got.is_sign_negative(), sign);
                    } else {
                        let expected = (mant as f64) * 2f64.powi(-24);
                        let expected = if sign { -expected } else { expected } as f32;
                        assert_eq!(got.to_bits(), expected.to_bits(), "f16 subnormal mismatch for 0x{bits:04X}");
                    }
                } else if exp == 31 {
                    if mant == 0 {
                        assert!(got.is_infinite() && got.is_sign_negative() == sign);
                    } else {
                        assert!(got.is_nan(), "f16 NaN mismatch for 0x{bits:04X}");
                    }
                } else {
                    let expected = (1.0 + (mant as f64) / 1024.0) * 2f64.powi(exp as i32 - 15);
                    let expected = if sign { -expected } else { expected } as f32;
                    assert_eq!(got.to_bits(), expected.to_bits(), "f16 normal mismatch for 0x{bits:04X}");
                }
            }
            for bits in 0u16..=u16::MAX {
                let got = bf16_to_f32(bits);
                assert_eq!(got.to_bits(), (bits as u32) << 16);
                let exp = (bits >> 7) & 0xFF;
                let mant = bits & 0x7F;
                if exp == 0xFF && mant != 0 {
                    assert!(got.is_nan());
                } else if exp == 0xFF {
                    assert!(got.is_infinite());
                } else {
                    assert!(got.is_finite());
                }
            }
        }
    }
}
