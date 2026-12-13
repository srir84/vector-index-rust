//! Scalar-quantized vector codes (SQ8 / SQ4): each coordinate stored as `round((x - low) / step)`.
//!
//! `low` and `step` are set per number position from the items at build time; items added later
//! reuse them (values outside the range are clipped). A search walks on these copies and
//! re-checks its best candidates with the full numbers.

#![allow(unsafe_code, unsafe_op_in_unsafe_fn)]

use crate::metric::Metric;

/// Per-position scale of the copies, plus the copies themselves (one row of `dim` bytes per slot).
#[derive(Clone, Debug)]
pub struct Codes {
    pub dim: usize,
    pub metric: Metric,
    pub low: Vec<f32>,
    pub step: Vec<f32>,
    /// `dim` bytes per slot, slot-major.
    pub data: Vec<u8>,
    /// L2 only: centered squared length `||code * step||^2` of each decoded copy, kept in f64 to avoid cancellation.
    pub norm2: Vec<f64>,
    /// Query quantization width when scoring against codes: 32 (f32), 16 (i16), or 8 (i8).
    pub qbits: u8,
    /// Bits per number: 8 (one byte each), or 4 (two per byte: in each block of 32 numbers, byte j holds number j
    /// in its low half and number j + 16 in its high half, so two vector steps unpack them in order).
    pub bits: u8,
}

/// A query prepared for distances to copies: `a = q * step`, `c = sum(q * low)`, `qn2 = |q|^2`. With whole-number
/// queries, `a` is held as `a16` or `a8` with `a ~ scale * a16`; `a8_sum` is the sum of `a8`.
#[derive(Clone, Debug, Default)]
pub struct Prepared {
    pub a: Vec<f32>,
    /// Reusable f64 scratch buffer (avoids per-query heap allocation in `prepare`).
    a64: Vec<f64>,
    pub c: f64,
    pub c_f32: f32,
    pub qn2: f64,
    pub a16: Vec<i16>,
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    planes: Vec<u8>,
    pub a8: Vec<i8>,
    pub scale: f64,
    pub scale_f32: f32,
    pub a8_sum: i64,
    /// Set when integer query quantization would underflow/overflow `lim < 1`, falling back to `a` (f32).
    pub fallback_f32: bool,
    /// Set when `f32` scale/offset would lose precision (L2 or extreme subnormal/huge scales).
    pub use_f64: bool,
}

const LEVELS: f32 = 255.0;
const LEVELS4: f32 = 15.0;
use crate::metric::LANES;

impl Codes {
    /// Work out `low` and `step` from `rows` (each `dim` long) and make room for `capacity` slots.
    pub fn train<'a>(rows: impl Iterator<Item = &'a [f32]>, dim: usize, metric: Metric, capacity: usize) -> Self {
        Self::train_bits(rows, dim, metric, capacity, 8)
    }

    /// `train` for copies of `bits` bits per number (8 or 4).
    pub fn train_bits<'a>(rows: impl Iterator<Item = &'a [f32]>, dim: usize, metric: Metric, capacity: usize, bits: u8) -> Self {
        let levels = if bits == 4 { LEVELS4 } else { LEVELS };
        let mut lo = vec![f32::INFINITY; dim];
        let mut hi = vec![f32::NEG_INFINITY; dim];
        for r in rows {
            for j in 0..dim {
                lo[j] = lo[j].min(r[j]);
                hi[j] = hi[j].max(r[j]);
            }
        }
        let step = lo
            .iter()
            .zip(&hi)
            .map(|(&l, &h)| {
                if h > l {
                    let s = ((h as f64 - l as f64) / levels as f64) as f32;
                    if s > 0.0 && s.is_finite() { s } else { 1.0 }
                } else {
                    1.0
                }
            })
            .collect();
        let low = lo.iter().map(|l| if l.is_finite() { *l } else { 0.0 }).collect();
        Codes {
            dim,
            metric,
            low,
            step,
            data: vec![0; capacity * Self::row_bytes_for(dim, bits)],
            norm2: if metric == Metric::L2 { vec![0.0; capacity] } else { Vec::new() },
            qbits: if bits == 4 { 16 } else { 32 },
            bits,
        }
    }

    /// Bytes per copy: `dim` at 8 bits; at 4 bits, 16 per block of 32 numbers (the last block padded with zeros).
    pub fn row_bytes_for(dim: usize, bits: u8) -> usize {
        if bits == 4 { dim.div_ceil(32) * 16 } else { dim }
    }

    #[inline]
    pub fn row_bytes(&self) -> usize {
        Self::row_bytes_for(self.dim, self.bits)
    }


    fn levels(&self) -> f32 {
        if self.bits == 4 { LEVELS4 } else { LEVELS }
    }

    /// The copy's value (0 to 255, or 0 to 15) for number `j` of `slot`.
    #[inline]
    fn value(&self, slot: usize, j: usize) -> u8 {
        let row = self.row(slot);
        if self.bits == 8 {
            return row[j];
        }
        let (block, w) = (j / 32, j % 32);
        let byte = row[block * 16 + w % 16];
        if w < 16 { byte & 0x0F } else { byte >> 4 }
    }

    /// Grow the slot capacity (new slots are zeros).
    pub fn reserve_slots(&mut self, capacity: usize) {
        let rb = self.row_bytes();
        if self.data.len() < capacity * rb {
            self.data.resize(capacity * rb, 0);
            if self.metric == Metric::L2 {
                self.norm2.resize(capacity, 0.0);
            }
        }
    }

    /// Resize slot capacity up or down (used by `compact()` after live slots are packed into `0..live`).
    pub fn resize_to(&mut self, capacity: usize) {
        let rb = self.row_bytes();
        let target = capacity * rb;
        let shrinking = target < self.data.len();
        self.data.resize(target, 0);
        if self.metric == Metric::L2 {
            self.norm2.resize(capacity, 0.0);
        }
        if shrinking {
            self.data.shrink_to_fit();
            self.norm2.shrink_to_fit();
        }
    }

    /// Encode `x` into slot `slot`. Rounds half to even, like numpy's `rint`.
    pub fn set(&mut self, slot: usize, x: &[f32]) {
        let (d, rb, levels, bits) = (self.dim, self.row_bytes(), self.levels(), self.bits);
        let row = &mut self.data[slot * rb..(slot + 1) * rb];
        row.fill(0);
        for j in 0..d {
            let v = (((x[j] as f64 - self.low[j] as f64) / self.step[j] as f64)
                .round_ties_even()
                .clamp(0.0, levels as f64)) as u8;
            if bits == 8 {
                row[j] = v;
            } else {
                let (block, w) = (j / 32, j % 32);
                row[block * 16 + w % 16] |= if w < 16 { v } else { v << 4 };
            }
        }
        if self.metric == Metric::L2 {
            self.recompute_norm2(slot);
        }
    }

    /// Recompute the centered squared norm `||code * step||^2` of `slot` for L2 distance.
    /// Centering at `low` and storing in `f64` avoids catastrophic cancellation on shifted coordinates.
    pub fn recompute_norm2(&mut self, slot: usize) {
        if self.metric != Metric::L2 {
            return;
        }
        let mut s = 0f64;
        for j in 0..self.dim {
            let y = self.value(slot, j) as f64 * self.step[j] as f64;
            s += y * y;
        }
        self.norm2[slot] = s;
    }

    /// The numbers a copy stands for.
    pub fn decode(&self, slot: usize) -> Vec<f32> {
        let d = self.dim;
        (0..d).map(|j| (self.low[j] as f64 + self.value(slot, j) as f64 * self.step[j] as f64) as f32).collect()
    }

    #[inline]
    pub fn row(&self, slot: usize) -> &[u8] {
        let rb = self.row_bytes();
        &self.data[slot * rb..(slot + 1) * rb]
    }

    /// Prefetch the L2 squared-norm entry for `slot` (no-op for Cos/Ip).
    #[inline(always)]
    pub fn prefetch_norm2(&self, slot: usize) {
        if let Some(p) = self.norm2.get(slot) {
            crate::prefetch::prefetch_bytes(p as *const f64 as *const u8, std::mem::size_of::<f64>());
        }
    }

    /// Prepare a query once; then `distance` is one pass over the copy's bytes.
    /// Reuses buffers inside `out` for zero heap allocations in steady state. Uses pure `f32` on the
    /// hot search loop for normal-scale `Cos`/`Ip` queries and `f64` for `L2` and extreme scales.
    pub fn prepare(&self, q: &[f32], out: &mut Prepared) {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        out.planes.clear();
        out.a.clear();
        out.a64.clear();
        out.fallback_f32 = false;
        let mut top = 0f64;
        if self.metric == Metric::L2 {
            let mut qn2 = 0f64;
            for j in 0..self.dim {
                let dq = q[j] as f64 - self.low[j] as f64;
                qn2 += dq * dq;
                let w = dq * self.step[j] as f64;
                top = top.max(w.abs());
                out.a64.push(w);
                out.a.push(w as f32);
            }
            out.c = 0.0;
            out.c_f32 = 0.0;
            out.qn2 = qn2;
            out.use_f64 = true;
        } else {
            let c32 = crate::metric::dot(q, &self.low);
            let c64 = if c32.is_finite() {
                c32 as f64
            } else {
                q.iter().zip(&self.low).map(|(&x, &l)| x as f64 * l as f64).sum::<f64>()
            };
            for j in 0..self.dim {
                let w = q[j] as f64 * self.step[j] as f64;
                top = top.max(w.abs());
                out.a64.push(w);
                out.a.push(w as f32);
            }
            out.c = c64;
            out.c_f32 = c32;
            out.qn2 = 0.0;
            out.use_f64 = !c32.is_finite();
        }
        // Guard against f32 accumulator/offset overflow across all query widths (32, 16, 8).
        let worst_sum = top * self.levels() as f64 * self.dim.max(1) as f64;
        if out.c.abs() + worst_sum > (f32::MAX as f64) * 0.5 || !worst_sum.is_finite() {
            out.use_f64 = true;
        }
        if self.qbits == 32 {
            out.scale = 1.0;
            out.scale_f32 = 1.0;
            return;
        }
        // Integer query quantization: keep worst-case `dim`-element dot sum strictly inside `i32`.
        let lim = if self.qbits == 16 {
            (i32::MAX as f64 / (self.levels() as f64 * self.dim.max(1) as f64)).floor().min(32767.0)
        } else {
            (i32::MAX as f64 / (128.0 * self.dim.max(1) as f64)).floor().min(127.0)
        };
        if lim < 1.0 {
            out.fallback_f32 = true;
            out.scale = 1.0;
            out.scale_f32 = 1.0;
            return;
        }
        let scale = if top > 0.0 && top.is_finite() { top / lim } else { 1.0 };
        let scale32 = scale as f32;
        out.scale = scale;
        out.scale_f32 = scale32;
        if !(scale32 > 0.0 && scale32.is_finite()) {
            out.use_f64 = true;
        }
        let inv = if top > 0.0 && top.is_finite() { lim / top } else { 0.0 };
        if self.qbits == 16 {
            out.a16.clear();
            out.a16.extend(out.a64.iter().map(|&v| (v * inv).round().clamp(-lim, lim) as i16));
            if self.bits == 4 {
                out.a16.resize(self.row_bytes() * 2, 0); // padded tail of the last 32-element block
            }
        } else {
            out.a8.clear();
            out.a8.extend(out.a64.iter().map(|&v| (v * inv).round().clamp(-lim, lim) as i8));
            out.a8_sum = out.a8.iter().map(|&v| v as i64).sum();
        }
    }

    #[inline(always)]
    pub(crate) fn prepare_search(&self, q: &[f32], out: &mut Prepared) {
        self.prepare(q, out);
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if self.qbits == 16
            && !out.fallback_f32
            && std::arch::is_aarch64_feature_detected!("i8mm")
            && std::arch::is_aarch64_feature_detected!("dotprod")
        {
            use std::arch::aarch64::*;
            let blocks = out.a16.len() / 16;
            out.planes.resize(32 * blocks, 0);
            // SAFETY: each complete block is exactly 32 bytes on both sides.
            unsafe {
                for b in 0..blocks {
                    let x = vld2q_u8(out.a16.as_ptr().add(16 * b).cast::<u8>());
                    let to = out.planes.as_mut_ptr().add(32 * b);
                    vst1q_u8(to, x.0);
                    vst1q_u8(to.add(16), x.1);
                }
            }
        }
    }

    #[inline]
    fn integer_dots<const N: usize>(&self, p: &Prepared, rows: [&[u8]; N]) -> [i32; N] {
        #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
        if !p.planes.is_empty() {
            let packed = self.bits == 4;
            let count = if packed { self.row_bytes() * 2 } else { self.dim };
            assert!(p.a16.len() == count && p.planes.len() == count / 16 * 32);
            // SAFETY: prepare created private planes only on CPUs supporting both byte dots.
            // Rows came from self.row and the two query-buffer lengths were checked above.
            unsafe {
                if packed {
                    return byte_dot_blocks::<N, true, 0, true>(&p.a16, rows, &p.planes);
                }
                if count == 128 {
                    return byte_dot_blocks::<N, false, 8, true>(&p.a16, rows, &p.planes);
                }
                return byte_dot_blocks::<N, false, 0, true>(&p.a16, rows, &p.planes);
            }
        }
        if self.bits == 4 {
            dot_u4_i16_n(&p.a16, rows)
        } else {
            dot_u8_i16_n(&p.a16, rows)
        }
    }

    /// Fast `f32` sums for normal-scale `Cos`/`Ip` queries.
    #[inline]
    fn sums_f32<const N: usize>(&self, p: &Prepared, rows: [&[u8]; N]) -> [f32; N] {
        if p.fallback_f32 {
            return dot_u8_n(&p.a, rows);
        }
        match self.qbits {
            16 => self.integer_dots(p, rows).map(|v| p.scale_f32 * v as f32),
            8 => dot_u8_i8_n(&p.a8, rows).map(|v| p.scale_f32 * (v as i64 + 128i64 * p.a8_sum) as f32),
            _ => dot_u8_n(&p.a, rows),
        }
    }

    /// High-precision `f64` sums used for `L2` (norm cancellation) and extreme-scale `Cos`/`Ip`.
    #[inline]
    fn sums_f64<const N: usize>(&self, p: &Prepared, rows: [&[u8]; N]) -> [f64; N] {
        let f32_or_f64 = |rows: [&[u8]; N]| -> [f64; N] {
            let mut out = dot_u8_n(&p.a, rows).map(|v| v as f64);
            for r in 0..N {
                if !out[r].is_finite() {
                    out[r] = dot_u8_f64_cold(&p.a64, rows[r]);
                }
            }
            out
        };
        if p.fallback_f32 {
            return f32_or_f64(rows);
        }
        match self.qbits {
            16 => self.integer_dots(p, rows).map(|v| p.scale * v as f64),
            8 => dot_u8_i8_n(&p.a8, rows).map(|v| p.scale * (v as i64 + 128i64 * p.a8_sum) as f64),
            _ => f32_or_f64(rows),
        }
    }

    /// Distance from a prepared query to the copy in `slot`.
    #[inline]
    pub fn distance(&self, p: &Prepared, slot: usize) -> f32 {
        if !p.use_f64 {
            let s = p.c_f32 + self.sums_f32(p, [self.row(slot)])[0];
            return match self.metric {
                Metric::Cos => 1.0 - s,
                Metric::Ip => -s,
                Metric::L2 => unreachable!(),
            };
        }
        let s = p.c + self.sums_f64(p, [self.row(slot)])[0];
        let d = match self.metric {
            Metric::Cos => 1.0 - s,
            Metric::Ip => -s,
            Metric::L2 => (p.qn2 + self.norm2[slot] - 2.0 * s).max(0.0),
        };
        d as f32
    }

    /// `distance(p, slot)` for several copies at once, each to the last bit as `distance` gives it.
    #[inline(always)]
    pub fn distance_n<const N: usize>(&self, p: &Prepared, slots: [usize; N]) -> [f32; N] {
        if !p.use_f64 {
            let dots = self.sums_f32(p, slots.map(|u| self.row(u)));
            let mut out = [0f32; N];
            for r in 0..N {
                let s = p.c_f32 + dots[r];
                out[r] = match self.metric {
                    Metric::Cos => 1.0 - s,
                    Metric::Ip => -s,
                    Metric::L2 => unreachable!(),
                };
            }
            return out;
        }
        let dots = self.sums_f64(p, slots.map(|u| self.row(u)));
        let mut out = [0f32; N];
        for r in 0..N {
            let s = p.c + dots[r];
            let d = match self.metric {
                Metric::Cos => 1.0 - s,
                Metric::Ip => -s,
                Metric::L2 => (p.qn2 + self.norm2[slots[r]] - 2.0 * s).max(0.0),
            };
            out[r] = d as f32;
        }
        out
    }

    /// A short quantized row has few instructions. Select the kernel once per neighbor group.
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    #[inline]
    pub(crate) fn short_batch(&self, p: &Prepared, ids: &[u32], out: &mut [f32]) -> bool {
        if self.dim != 128
            || self.bits != 8
            || self.qbits != 16
            || p.planes.len() != 256
            || p.a16.len() != 128
            || p.use_f64
            || p.fallback_f32
            || self.metric == Metric::L2
        {
            return false;
        }
        #[inline]
        fn group<const N: usize>(codes: &Codes, p: &Prepared, ids: [u32; N]) -> [f32; N] {
            let rows = ids.map(|id| {
                let start = id as usize * 128;
                &codes.data[start..start + 128]
            });
            // SAFETY: the caller checked the query lengths; prepare populated the private
            // planes on a byte-dot-capable CPU, and each bounded row has 128 bytes.
            let sums = unsafe { byte_dot_blocks::<N, false, 8, true>(&p.a16, rows, &p.planes) };
            sums.map(|v| {
                let s = p.c_f32 + p.scale_f32 * v as f32;
                if codes.metric == Metric::Cos {
                    1.0 - s
                } else {
                    -s
                }
            })
        }
        let mut i = 0;
        while i + 4 <= ids.len() {
            out[i..i + 4].copy_from_slice(&group(self, p, [ids[i], ids[i + 1], ids[i + 2], ids[i + 3]]));
            i += 4;
        }
        let out = &mut out[..ids.len()];
        match ids[i..] {
            [a, b, c] => out[i..].copy_from_slice(&group(self, p, [a, b, c])),
            [a, b] => out[i..].copy_from_slice(&group(self, p, [a, b])),
            [a] => out[i] = group(self, p, [a])[0],
            _ => {}
        }
        true
    }

    /// Bytes kept in memory for the copies (the scale arrays are tiny and left out, as in the prototype).
    pub fn bytes_per_item(&self) -> usize {
        self.row_bytes()
    }
}


/// Split each signed query word into an unsigned low byte and a signed high byte.
/// The two byte dots reconstruct the original dot exactly, without requantizing the query.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn byte_dot_i16<const N: usize, const FOUR: bool>(a: &[i16], rows: [&[u8]; N]) -> [i32; N] {
    if !FOUR && a.len() == 128 {
        return byte_dot_blocks::<N, FOUR, 8, false>(a, rows, &[]);
    }
    byte_dot_blocks::<N, FOUR, 0, false>(a, rows, &[])
}

// Fixed trip counts let LLVM keep the eight query blocks of short embeddings in registers.
#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
#[target_feature(enable = "dotprod,i8mm")]
unsafe fn byte_dot_blocks<const N: usize, const FOUR: bool, const BLOCKS: usize, const PACKED: bool>(
    a: &[i16],
    rows: [&[u8]; N],
    planes: &[u8],
) -> [i32; N] {
    use std::arch::aarch64::*;
    let bytes = if FOUR { a.len() / 2 } else { a.len() };
    let mut lo = [vdupq_n_u32(0); N];
    let mut hi = [vdupq_n_s32(0); N];
    let mask = vdupq_n_u8(15);
    let stride = if FOUR { 32 } else { 16 };
    let blocks = if BLOCKS == 0 { bytes / 16 } else { BLOCKS };
    for block in 0..blocks {
        let get = |i: usize| {
            if PACKED {
                let p = planes.as_ptr().add(i * 2);
                uint8x16x2_t(vld1q_u8(p), vld1q_u8(p.add(16)))
            } else {
                vld2q_u8(a.as_ptr().add(i).cast::<u8>())
            }
        };
        let first = get(block * stride);
        let second = if FOUR { get(block * stride + 16) } else { first };
        for r in 0..N {
            let packed = vld1q_u8(rows[r].as_ptr().add(block * 16));
            let code = if FOUR { vandq_u8(packed, mask) } else { packed };
            let mut add = |c: uint8x16_t, words: uint8x16x2_t| {
                std::arch::asm!(
                    "udot {low:v}.4s, {code:v}.16b, {ql:v}.16b",
                    "usdot {high:v}.4s, {code:v}.16b, {qh:v}.16b",
                    low = inout(vreg) lo[r], high = inout(vreg) hi[r],
                    code = in(vreg) c, ql = in(vreg) words.0, qh = in(vreg) words.1,
                    options(pure, nomem, nostack, preserves_flags)
                );
            };
            add(code, first);
            if FOUR {
                add(vshrq_n_u8::<4>(packed), second);
            }
        }
    }
    std::array::from_fn(|r| {
        let sum = vaddq_s32(vreinterpretq_s32_u32(lo[r]), vshlq_n_s32::<8>(hi[r]));
        let mut value = vaddvq_s32(sum);
        if !FOUR && BLOCKS == 0 {
            for i in blocks * 16..bytes {
                value = value.wrapping_add(a[i] as i32 * rows[r][i] as i32);
            }
        }
        value
    })
}

/// Overflow-safe `f64` code dot fallback used only when `dot_u8_n` overflows `f32` to `±inf` or `NaN`.
#[cold]
fn dot_u8_f64_cold(a64: &[f64], row: &[u8]) -> f64 {
    a64.iter().zip(row).map(|(&w, &c)| w * c as f64).sum()
}

/// Dot product of a prepared question with one copy (see `dot_u8_n`).
#[inline]
pub fn dot_u8(a: &[f32], c: &[u8]) -> f32 {
    dot_u8_n(a, [c])[0]
}

/// `dot_u8(a, c)` for several copies side by side. Each copy keeps 16 running sums: byte `i` (as a float) times
/// `a[i]` goes into sum `i mod 16` by a fused multiply-add; the sums are then added one after another from 0 (sum 0,
/// then 1, ..., 15); the bytes past the last full block of 16 are multiply-added onto the result one by one.
/// Every copy's number is the same to the last bit as scoring it alone.
#[inline]
pub fn dot_u8_n<const N: usize>(a: &[f32], cs: [&[u8]; N]) -> [f32; N] {
    let n = a.len();
    assert!(cs.iter().all(|c| c.len() == n), "copies must have the question's length");
    let blocks = n / LANES;
    #[cfg(target_arch = "x86_64")]
    {
        let caps = crate::metric::x86_caps();
        if caps.avx512f && caps.fma {
            // SAFETY: AVX-512F and FMA were checked via `x86_caps()`; every copy has `n` bytes.
            return unsafe { avx512f_dot_u8_n(a, cs, blocks) };
        }
        if caps.avx2 && caps.fma {
            // SAFETY: AVX2 and FMA were checked via `x86_caps()`; every copy has `n` bytes.
            return unsafe { avx2_fma_dot_u8_n(a, cs, blocks) };
        }
    }
    let mut out = [0f32; N];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every copy has n bytes (checked above) and loads stay below blocks * 16 <= n.
    unsafe {
        use std::arch::aarch64::*;
        let mut acc = [[vdupq_n_f32(0.0); 4]; N];
        let ap = a.as_ptr();
        for b in 0..blocks {
            let o = b * LANES;
            let x = [vld1q_f32(ap.add(o)), vld1q_f32(ap.add(o + 4)), vld1q_f32(ap.add(o + 8)), vld1q_f32(ap.add(o + 12))];
            for r in 0..N {
                let y = vld1q_u8(cs[r].as_ptr().add(o));
                let (lo, hi) = (vmovl_u8(vget_low_u8(y)), vmovl_high_u8(y));
                let f = [
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo))),
                    vcvtq_f32_u32(vmovl_high_u16(lo)),
                    vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi))),
                    vcvtq_f32_u32(vmovl_high_u16(hi)),
                ];
                for k in 0..4 {
                    acc[r][k] = vfmaq_f32(acc[r][k], f[k], x[k]);
                }
            }
        }
        for r in 0..N {
            let mut lanes = [0f32; LANES];
            for k in 0..4 {
                vst1q_f32(lanes.as_mut_ptr().add(4 * k), acc[r][k]);
            }
            let mut s = 0f32;
            for v in lanes {
                s += v;
            }
            out[r] = s;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for r in 0..N {
        out[r] = portable_u8_blocks(a, cs[r], blocks);
    }
    for r in 0..N {
        for i in blocks * LANES..n {
            out[r] = (cs[r][i] as f32).mul_add(a[i], out[r]);
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn avx512f_dot_u8_n<const N: usize>(a: &[f32], cs: [&[u8]; N], blocks: usize) -> [f32; N] {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut out = [0f32; N];
    let mut acc = [_mm512_setzero_ps(); N];
    let ap = a.as_ptr();
    for b in 0..blocks {
        let o = b * LANES;
        let x = _mm512_loadu_ps(ap.add(o));
        for r in 0..N {
            let y = _mm_loadu_si128(cs[r].as_ptr().add(o) as *const __m128i);
            let f = _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(y));
            acc[r] = _mm512_fmadd_ps(f, x, acc[r]);
        }
    }
    for r in 0..N {
        let mut lanes = [0f32; LANES];
        _mm512_storeu_ps(lanes.as_mut_ptr(), acc[r]);
        let mut s = 0f32;
        for v in lanes {
            s += v;
        }
        for i in blocks * LANES..n {
            s = (*cs[r].as_ptr().add(i) as f32).mul_add(*ap.add(i), s);
        }
        out[r] = s;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_fma_dot_u8_n<const N: usize>(a: &[f32], cs: [&[u8]; N], blocks: usize) -> [f32; N] {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut out = [0f32; N];
    let mut acc = [[_mm256_setzero_ps(); 2]; N];
    let ap = a.as_ptr();
    for b in 0..blocks {
        let o = b * LANES;
        let x0 = _mm256_loadu_ps(ap.add(o));
        let x1 = _mm256_loadu_ps(ap.add(o + 8));
        for r in 0..N {
            let cp = cs[r].as_ptr().add(o);
            let lo8 = _mm_loadl_epi64(cp as *const __m128i);
            let hi8 = _mm_loadl_epi64(cp.add(8) as *const __m128i);
            let f0 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo8));
            let f1 = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi8));
            acc[r][0] = _mm256_fmadd_ps(f0, x0, acc[r][0]);
            acc[r][1] = _mm256_fmadd_ps(f1, x1, acc[r][1]);
        }
    }
    for r in 0..N {
        let mut lanes = [0f32; LANES];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc[r][0]);
        _mm256_storeu_ps(lanes.as_mut_ptr().add(8), acc[r][1]);
        let mut s = 0f32;
        for v in lanes {
            s += v;
        }
        for i in blocks * LANES..n {
            s = (*cs[r].as_ptr().add(i) as f32).mul_add(*ap.add(i), s);
        }
        out[r] = s;
    }
    out
}

/// `sum(a[i] * c[i])` for a 16-bit question, for several copies side by side. Whole numbers, so the sum is exact
/// and the same in any order; `prepare` keeps it inside 32 bits.
#[inline]
pub fn dot_u8_i16_n<const N: usize>(a: &[i16], cs: [&[u8]; N]) -> [i32; N] {
    let n = a.len();
    assert!(cs.iter().all(|c| c.len() == n), "copies must have the question's length");
    let blocks = n / LANES;
    #[cfg(target_arch = "x86_64")]
    {
        let caps = crate::metric::x86_caps();
        if caps.avx512f && caps.avx512bw && caps.avx512vnni {
            // SAFETY: AVX-512F + BW + VNNI checked via `x86_caps()`; every copy has `n` bytes.
            return unsafe { avx512vnni_dot_u8_i16_n(a, cs) };
        }
        if caps.avx512f && caps.avx512bw {
            // SAFETY: AVX-512F + BW checked via `x86_caps()`; every copy has `n` bytes.
            return unsafe { avx512bw_dot_u8_i16_n(a, cs) };
        }
        if caps.avx2 {
            // SAFETY: AVX2 was checked via `x86_caps()`; every copy has `n` bytes.
            return unsafe { avx2_dot_u8_i16_n(a, cs, blocks) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: row lengths were checked above and both byte-dot features are available.
        return unsafe { byte_dot_i16::<N, false>(a, cs) };
    }
    let mut out = [0i32; N];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: every copy has n bytes (checked above) and loads stay below blocks * 16 <= n.
    unsafe {
        use std::arch::aarch64::*;
        let mut acc = [[vdupq_n_s32(0); 4]; N];
        let ap = a.as_ptr();
        for b in 0..blocks {
            let o = b * LANES;
            let (qa, qb) = (vld1q_s16(ap.add(o)), vld1q_s16(ap.add(o + 8)));
            for r in 0..N {
                let y = vld1q_u8(cs[r].as_ptr().add(o));
                let lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(y)));
                let hi = vreinterpretq_s16_u16(vmovl_high_u8(y));
                acc[r][0] = vmlal_s16(acc[r][0], vget_low_s16(lo), vget_low_s16(qa));
                acc[r][1] = vmlal_high_s16(acc[r][1], lo, qa);
                acc[r][2] = vmlal_s16(acc[r][2], vget_low_s16(hi), vget_low_s16(qb));
                acc[r][3] = vmlal_high_s16(acc[r][3], hi, qb);
            }
        }
        for r in 0..N {
            out[r] = vaddvq_s32(vaddq_s32(vaddq_s32(acc[r][0], acc[r][1]), vaddq_s32(acc[r][2], acc[r][3])));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for r in 0..N {
        out[r] = (0..blocks * LANES).map(|i| a[i] as i32 * cs[r][i] as i32).sum();
    }
    for r in 0..N {
        for i in blocks * LANES..n {
            out[r] += a[i] as i32 * cs[r][i] as i32;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn avx512vnni_dot_u8_i16_n<const N: usize>(a: &[i16], cs: [&[u8]; N]) -> [i32; N] {
    use std::arch::x86_64::*;
    let n = a.len();
    let blocks32 = n / 32;
    let mut acc = [_mm512_setzero_si512(); N];
    let ap = a.as_ptr();
    for b in 0..blocks32 {
        let o = b * 32;
        let q16 = _mm512_loadu_si512(ap.add(o) as *const _);
        for r in 0..N {
            let y = _mm256_loadu_si256(cs[r].as_ptr().add(o) as *const __m256i);
            let c16 = _mm512_cvtepu8_epi16(y);
            acc[r] = _mm512_dpwssd_epi32(acc[r], q16, c16);
        }
    }
    let mut out = [0i32; N];
    for r in 0..N {
        let mut s = hsum_i32_avx512(acc[r]);
        for i in blocks32 * 32..n {
            s += *ap.add(i) as i32 * *cs[r].as_ptr().add(i) as i32;
        }
        out[r] = s;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512bw_dot_u8_i16_n<const N: usize>(a: &[i16], cs: [&[u8]; N]) -> [i32; N] {
    use std::arch::x86_64::*;
    let n = a.len();
    let blocks32 = n / 32;
    let mut acc = [_mm512_setzero_si512(); N];
    let ap = a.as_ptr();
    for b in 0..blocks32 {
        let o = b * 32;
        let q16 = _mm512_loadu_si512(ap.add(o) as *const _);
        for r in 0..N {
            let y = _mm256_loadu_si256(cs[r].as_ptr().add(o) as *const __m256i);
            let c16 = _mm512_cvtepu8_epi16(y);
            acc[r] = _mm512_add_epi32(acc[r], _mm512_madd_epi16(q16, c16));
        }
    }
    let mut out = [0i32; N];
    for r in 0..N {
        let mut s = hsum_i32_avx512(acc[r]);
        for i in blocks32 * 32..n {
            s += *ap.add(i) as i32 * *cs[r].as_ptr().add(i) as i32;
        }
        out[r] = s;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_u8_i16_n<const N: usize>(a: &[i16], cs: [&[u8]; N], blocks: usize) -> [i32; N] {
    use std::arch::x86_64::*;
    let n = a.len();
    let mut out = [0i32; N];
    let mut acc = [_mm256_setzero_si256(); N];
    let ap = a.as_ptr();
    for b in 0..blocks {
        let o = b * LANES;
        let q16 = _mm256_loadu_si256(ap.add(o) as *const __m256i);
        for r in 0..N {
            let y = _mm_loadu_si128(cs[r].as_ptr().add(o) as *const __m128i);
            let c16 = _mm256_cvtepu8_epi16(y);
            acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(q16, c16));
        }
    }
    for r in 0..N {
        let mut s = hsum_i32_avx2(acc[r]);
        for i in blocks * LANES..n {
            s += *ap.add(i) as i32 * *cs[r].as_ptr().add(i) as i32;
        }
        out[r] = s;
    }
    out
}

/// `sum(a[i] * value i)` for a 16-bit question against 4-bit copies (see `Codes::bits` for the packing; `a` is
/// padded to whole blocks of 32), for several copies side by side. Exact whole numbers.
#[inline]
pub fn dot_u4_i16_n<const N: usize>(a: &[i16], cs: [&[u8]; N]) -> [i32; N] {
    if N == 0 {
        return [0i32; N];
    }
    let nb = cs[0].len();
    assert!(nb.is_multiple_of(16) && a.len() == nb * 2 && cs.iter().all(|c| c.len() == nb), "4-bit rows come in blocks of 16 bytes");
    #[cfg(target_arch = "x86_64")]
    {
        let caps = crate::metric::x86_caps();
        if caps.avx512f && caps.avx512bw && caps.avx512vnni {
            // SAFETY: AVX-512F + BW + VNNI checked via `x86_caps()`; every row has `nb` bytes and `a` has `2 * nb` entries.
            return unsafe { avx512vnni_dot_u4_i16_n(a, cs, nb) };
        }
        if caps.avx512f && caps.avx512bw {
            // SAFETY: AVX-512F + BW checked via `x86_caps()`; every row has `nb` bytes and `a` has `2 * nb` entries.
            return unsafe { avx512bw_dot_u4_i16_n(a, cs, nb) };
        }
        if caps.avx2 {
            // SAFETY: AVX2 was checked via `x86_caps()`; every row has `nb` bytes and `a` has `2 * nb` entries.
            return unsafe { avx2_dot_u4_i16_n(a, cs, nb) };
        }
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    if std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: row lengths were checked above and both byte-dot features are available.
        return unsafe { byte_dot_i16::<N, true>(a, cs) };
    }
    let mut out = [0i32; N];
    #[cfg(target_arch = "aarch64")]
    // SAFETY: each row has nb bytes and the question 2 * nb numbers (checked above); loads stay inside both.
    unsafe {
        use std::arch::aarch64::*;
        let low4 = vdupq_n_u8(0x0F);
        let mut acc = [[vdupq_n_s32(0); 4]; N];
        let ap = a.as_ptr();
        for b in 0..nb / 16 {
            let (o, ob) = (b * 32, b * 16);
            let q = [vld1q_s16(ap.add(o)), vld1q_s16(ap.add(o + 8)), vld1q_s16(ap.add(o + 16)), vld1q_s16(ap.add(o + 24))];
            for r in 0..N {
                let y = vld1q_u8(cs[r].as_ptr().add(ob));
                for (half, v) in [vandq_u8(y, low4), vshrq_n_u8::<4>(y)].into_iter().enumerate() {
                    let lo = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(v)));
                    let hi = vreinterpretq_s16_u16(vmovl_high_u8(v));
                    let (qa, qb) = (q[2 * half], q[2 * half + 1]);
                    acc[r][0] = vmlal_s16(acc[r][0], vget_low_s16(lo), vget_low_s16(qa));
                    acc[r][1] = vmlal_high_s16(acc[r][1], lo, qa);
                    acc[r][2] = vmlal_s16(acc[r][2], vget_low_s16(hi), vget_low_s16(qb));
                    acc[r][3] = vmlal_high_s16(acc[r][3], hi, qb);
                }
            }
        }
        for r in 0..N {
            out[r] = vaddvq_s32(vaddq_s32(vaddq_s32(acc[r][0], acc[r][1]), vaddq_s32(acc[r][2], acc[r][3])));
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for r in 0..N {
        for i in 0..nb * 2 {
            let (block, w) = (i / 32, i % 32);
            let byte = cs[r][block * 16 + w % 16];
            out[r] += a[i] as i32 * if w < 16 { byte & 0x0F } else { byte >> 4 } as i32;
        }
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn avx512vnni_dot_u4_i16_n<const N: usize>(a: &[i16], cs: [&[u8]; N], nb: usize) -> [i32; N] {
    use std::arch::x86_64::*;
    let low4 = _mm_set1_epi8(0x0F);
    let mut acc = [_mm512_setzero_si512(); N];
    let ap = a.as_ptr();
    for b in 0..nb / 16 {
        let (o, ob) = (b * 32, b * 16);
        let q16 = _mm512_loadu_si512(ap.add(o) as *const _);
        for r in 0..N {
            let y = _mm_loadu_si128(cs[r].as_ptr().add(ob) as *const __m128i);
            let lo_u8 = _mm_and_si128(y, low4);
            let hi_u8 = _mm_and_si128(_mm_srli_epi16::<4>(y), low4);
            let u8_32 = _mm256_set_m128i(hi_u8, lo_u8);
            let c16 = _mm512_cvtepu8_epi16(u8_32);
            acc[r] = _mm512_dpwssd_epi32(acc[r], q16, c16);
        }
    }
    let mut out = [0i32; N];
    for r in 0..N {
        out[r] = hsum_i32_avx512(acc[r]);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw")]
unsafe fn avx512bw_dot_u4_i16_n<const N: usize>(a: &[i16], cs: [&[u8]; N], nb: usize) -> [i32; N] {
    use std::arch::x86_64::*;
    let low4 = _mm_set1_epi8(0x0F);
    let mut acc = [_mm512_setzero_si512(); N];
    let ap = a.as_ptr();
    for b in 0..nb / 16 {
        let (o, ob) = (b * 32, b * 16);
        let q16 = _mm512_loadu_si512(ap.add(o) as *const _);
        for r in 0..N {
            let y = _mm_loadu_si128(cs[r].as_ptr().add(ob) as *const __m128i);
            let lo_u8 = _mm_and_si128(y, low4);
            let hi_u8 = _mm_and_si128(_mm_srli_epi16::<4>(y), low4);
            let u8_32 = _mm256_set_m128i(hi_u8, lo_u8);
            let c16 = _mm512_cvtepu8_epi16(u8_32);
            acc[r] = _mm512_add_epi32(acc[r], _mm512_madd_epi16(q16, c16));
        }
    }
    let mut out = [0i32; N];
    for r in 0..N {
        out[r] = hsum_i32_avx512(acc[r]);
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_u4_i16_n<const N: usize>(a: &[i16], cs: [&[u8]; N], nb: usize) -> [i32; N] {
    use std::arch::x86_64::*;
    let low4 = _mm_set1_epi8(0x0F);
    let mut acc = [_mm256_setzero_si256(); N];
    let ap = a.as_ptr();
    for b in 0..nb / 16 {
        let (o, ob) = (b * 32, b * 16);
        let q_lo = _mm256_loadu_si256(ap.add(o) as *const __m256i);
        let q_hi = _mm256_loadu_si256(ap.add(o + 16) as *const __m256i);
        for r in 0..N {
            let y = _mm_loadu_si128(cs[r].as_ptr().add(ob) as *const __m128i);
            let lo_u8 = _mm_and_si128(y, low4);
            let hi_u8 = _mm_and_si128(_mm_srli_epi16::<4>(y), low4);
            let lo16 = _mm256_cvtepu8_epi16(lo_u8);
            let hi16 = _mm256_cvtepu8_epi16(hi_u8);
            acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(q_lo, lo16));
            acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(q_hi, hi16));
        }
    }
    let mut out = [0i32; N];
    for r in 0..N {
        out[r] = hsum_i32_avx2(acc[r]);
    }
    out
}

/// `sum(a[i] * (c[i] - 128))` for an 8-bit question, for several copies side by side: uses runtime-dispatched
/// ARM `SDOT` on aarch64 or AVX2 on x86_64 so each byte is shifted by 128 first (the caller adds
/// `128 * sum(a)` back). Exact whole numbers.
#[inline]
pub fn dot_u8_i8_n<const N: usize>(a: &[i8], cs: [&[u8]; N]) -> [i32; N] {
    let n = a.len();
    assert!(cs.iter().all(|c| c.len() == n), "copies must have the question's length");
    let blocks = n / LANES;
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        // SAFETY: ARM dotprod was checked at runtime above; every copy has `n` bytes.
        return unsafe { aarch64_dotprod_dot_u8_i8_n(a, cs, blocks) };
    }
    #[cfg(target_arch = "x86_64")]
    {
        let caps = crate::metric::x86_caps();
        if n <= 65_536 && caps.avx512f && caps.avx512bw && caps.avx512vnni {
            // SAFETY: AVX-512F + BW + VNNI checked via `x86_caps()`; `n <= 65_536` guarantees no per-lane i32 overflow.
            return unsafe { avx512vnni_dot_u8_i8_n(a, cs) };
        }
        if caps.avx2 {
            // SAFETY: AVX2 was checked via `x86_caps()`; every copy has `n` bytes.
            return unsafe { avx2_dot_u8_i8_n(a, cs, blocks) };
        }
    }
    let mut out = [0i32; N];
    for r in 0..N {
        out[r] = (0..n).map(|i| a[i] as i32 * (cs[r][i] as i32 - 128)).sum();
    }
    out
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn aarch64_dotprod_dot_u8_i8_n<const N: usize>(a: &[i8], cs: [&[u8]; N], blocks: usize) -> [i32; N] {
    use std::arch::aarch64::*;
    let n = a.len();
    let flip = vdupq_n_u8(0x80);
    let mut acc = [[vdupq_n_s32(0); 2]; N];
    let ap = a.as_ptr();
    for b in 0..blocks {
        let o = b * LANES;
        let q = vld1q_s8(ap.add(o));
        for r in 0..N {
            let y = vreinterpretq_s8_u8(veorq_u8(vld1q_u8(cs[r].as_ptr().add(o)), flip));
            let k = b & 1; // two sums per copy, so one dot does not wait for the last
            std::arch::asm!(
                "sdot {acc:v}.4s, {y:v}.16b, {q:v}.16b",
                acc = inout(vreg) acc[r][k],
                y = in(vreg) y,
                q = in(vreg) q,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
    }
    let mut out = [0i32; N];
    for r in 0..N {
        let mut s = vaddvq_s32(vaddq_s32(acc[r][0], acc[r][1]));
        for i in blocks * LANES..n {
            s += *ap.add(i) as i32 * (*cs[r].as_ptr().add(i) as i32 - 128);
        }
        out[r] = s;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
unsafe fn avx512vnni_dot_u8_i8_n<const N: usize>(a: &[i8], cs: [&[u8]; N]) -> [i32; N] {
    use std::arch::x86_64::*;
    let n = a.len();
    let blocks64 = n / 64;
    let ones = _mm512_set1_epi8(1);
    let mut q_sum_acc = _mm512_setzero_si512();
    let mut acc = [_mm512_setzero_si512(); N];
    let ap = a.as_ptr();
    for b in 0..blocks64 {
        let o = b * 64;
        let q = _mm512_loadu_si512(ap.add(o) as *const _);
        q_sum_acc = _mm512_dpbusd_epi32(q_sum_acc, ones, q);
        for r in 0..N {
            let c = _mm512_loadu_si512(cs[r].as_ptr().add(o) as *const _);
            acc[r] = _mm512_dpbusd_epi32(acc[r], c, q);
        }
    }
    let bias = 128i64 * hsum_i32_avx512(q_sum_acc) as i64;
    let mut out = [0i32; N];
    for r in 0..N {
        let mut lanes = [0i32; 16];
        _mm512_storeu_si512(lanes.as_mut_ptr() as *mut _, acc[r]);
        let mut s: i64 = lanes.iter().map(|&v| v as i64).sum::<i64>() - bias;
        for i in blocks64 * 64..n {
            s += *ap.add(i) as i64 * (*cs[r].as_ptr().add(i) as i64 - 128);
        }
        out[r] = s as i32;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx2")]
#[inline]
unsafe fn hsum_i32_avx512(v: std::arch::x86_64::__m512i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm512_castsi512_si256(v);
    let hi = _mm512_extracti64x4_epi64::<1>(v);
    hsum_i32_avx2(_mm256_add_epi32(lo, hi))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn avx2_dot_u8_i8_n<const N: usize>(a: &[i8], cs: [&[u8]; N], blocks: usize) -> [i32; N] {
    use std::arch::x86_64::*;
    let n = a.len();
    let flip = _mm_set1_epi8(-128i8);
    let mut acc = [_mm256_setzero_si256(); N];
    let ap = a.as_ptr();
    for b in 0..blocks {
        let o = b * LANES;
        let q16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(ap.add(o) as *const __m128i));
        for r in 0..N {
            let y = _mm_loadu_si128(cs[r].as_ptr().add(o) as *const __m128i);
            let c16 = _mm256_cvtepi8_epi16(_mm_xor_si128(y, flip));
            acc[r] = _mm256_add_epi32(acc[r], _mm256_madd_epi16(q16, c16));
        }
    }
    let mut out = [0i32; N];
    for r in 0..N {
        let mut s = hsum_i32_avx2(acc[r]);
        for i in blocks * LANES..n {
            s += *ap.add(i) as i32 * (*cs[r].as_ptr().add(i) as i32 - 128);
        }
        out[r] = s;
    }
    out
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_i32_avx2(v: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256::<1>(v);
    let s4 = _mm_add_epi32(lo, hi);
    let s2 = _mm_add_epi32(s4, _mm_srli_si128::<8>(s4));
    let s1 = _mm_add_epi32(s2, _mm_srli_si128::<4>(s2));
    _mm_cvtsi128_si32(s1)
}

/// The same sums one number at a time: the fallback on other chips, and the tests' bit-for-bit reference.
#[cfg_attr(target_arch = "aarch64", allow(dead_code))]
pub(crate) fn portable_u8_blocks(a: &[f32], c: &[u8], blocks: usize) -> f32 {
    let mut acc = [0f32; LANES];
    for b in 0..blocks {
        for j in 0..LANES {
            acc[j] = (c[b * LANES + j] as f32).mul_add(a[b * LANES + j], acc[j]);
        }
    }
    let mut s = 0f32;
    for v in acc {
        s += v;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::metric::dot;

    #[test]
    fn four_bit_copies_pack_unpack_and_sum_exactly() {
        let mut rng = crate::rng::Rng::new(9);
        let mut f = || (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        for &d in &[1usize, 16, 31, 32, 33, 100, 200, 768] {
            let rows: Vec<Vec<f32>> = (0..9).map(|_| (0..d).map(|_| f()).collect()).collect();
            let q: Vec<f32> = (0..d).map(|_| f()).collect();
            for metric in [Metric::Cos, Metric::Ip, Metric::L2] {
                let mut c = Codes::train_bits(rows.iter().map(|r| r.as_slice()), d, metric, rows.len(), 4);
                c.qbits = 16;
                rows.iter().enumerate().for_each(|(i, r)| c.set(i, r));
                assert_eq!(c.row_bytes(), d.div_ceil(32) * 16);
                let mut p = Prepared::default();
                c.prepare(&q, &mut p);
                for i in 0..rows.len() {
                    // each number comes back within half a step, and the vector sum is the plain one
                    let back = c.decode(i);
                    assert!((0..d).all(|j| (back[j] - rows[i][j]).abs() <= 0.5 * c.step[j] + 1e-6), "d {d}");
                    let plain: i64 = (0..d).map(|j| p.a16[j] as i64 * c.value(i, j) as i64).sum();
                    assert_eq!(dot_u4_i16_n(&p.a16, [c.row(i)])[0] as i64, plain, "d {d}");
                    // and the distance is the one to the decoded copy, within the question's rounding
                    let exact: f32 = match metric {
                        Metric::Cos => 1.0 - dot(&q, &back),
                        Metric::Ip => -dot(&q, &back),
                        Metric::L2 => crate::metric::l2sq(&q, &back),
                    };
                    let bound = d as f32 * 0.5 * (p.scale as f32) * 15.0 * if metric == Metric::L2 { 2.0 } else { 1.0 } + 1e-4;
                    assert!((c.distance(&p, i) - exact).abs() <= bound, "d {d} {metric:?}");
                }
                let four = c.distance_n(&p, [0, 2, 4, 8]);
                assert_eq!(four, [0, 2, 4, 8].map(|i| c.distance(&p, i)));
            }
        }
    }

    #[test]
    fn whole_number_questions_give_exact_sums_close_to_the_float_ones() {
        let mut rng = crate::rng::Rng::new(5);
        let mut f = || (rng.next_u64() >> 40) as f32 / (1u64 << 24) as f32 - 0.5;
        for &d in &[1usize, 15, 16, 17, 33, 100, 200, 768, 1025] {
            let rows: Vec<Vec<f32>> = (0..9).map(|_| (0..d).map(|_| f()).collect()).collect();
            let q: Vec<f32> = (0..d).map(|_| f()).collect();
            for metric in [Metric::Cos, Metric::Ip, Metric::L2] {
                for qbits in [16u8, 8] {
                    let mut c = Codes::train(rows.iter().map(|r| r.as_slice()), d, metric, rows.len());
                    rows.iter().enumerate().for_each(|(i, r)| c.set(i, r));
                    let exact = c.clone();
                    c.qbits = qbits;
                    let (mut p, mut pf) = (Prepared::default(), Prepared::default());
                    c.prepare(&q, &mut p);
                    exact.prepare(&q, &mut pf);
                    for i in 0..rows.len() {
                        // the vector sum is the plain whole-number sum
                        let row = c.row(i);
                        let plain: i64 = if qbits == 16 {
                            (0..d).map(|j| p.a16[j] as i64 * row[j] as i64).sum()
                        } else {
                            (0..d).map(|j| p.a8[j] as i64 * (row[j] as i64 - 128)).sum()
                        };
                        let got = if qbits == 16 { dot_u8_i16_n(&p.a16, [row])[0] } else { dot_u8_i8_n(&p.a8, [row])[0] };
                        assert_eq!(got as i64, plain, "d {d} qbits {qbits}");
                        // close to the float distance: each of the d terms is off by at most half a step of 255
                        let bound = d as f32 * 0.5 * (p.scale as f32) * 255.0 * if metric == Metric::L2 { 2.0 } else { 1.0 } + 1e-5;
                        let (di, df) = (c.distance(&p, i), exact.distance(&pf, i));
                        assert!((di - df).abs() <= bound, "d {d} qbits {qbits} {metric:?}: {di} vs {df}");
                    }
                    // four side by side give each one's own number
                    let four = c.distance_n(&p, [0, 3, 5, 8]);
                    assert_eq!(four, [0, 3, 5, 8].map(|i| c.distance(&p, i)));
                }
            }
        }
    }

    #[test]
    fn vector_byte_sums_match_the_one_at_a_time_sums_bit_for_bit() {
        let mut r = crate::rng::Rng::new(12);
        for n in [0usize, 1, 5, 15, 16, 17, 100, 128, 200, 768, 1000] {
            let a: Vec<f32> = (0..n).map(|_| (r.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect();
            let cs: Vec<Vec<u8>> = (0..4).map(|_| (0..n).map(|_| r.below(256) as u8).collect()).collect();
            let four = dot_u8_n(&a, [&cs[0], &cs[1], &cs[2], &cs[3]]);
            for (j, c) in cs.iter().enumerate() {
                let blocks = n / LANES;
                let mut want = portable_u8_blocks(&a, c, blocks);
                for i in blocks * LANES..n {
                    want = (c[i] as f32).mul_add(a[i], want);
                }
                assert_eq!(dot_u8(&a, c).to_bits(), want.to_bits(), "n = {n}");
                assert_eq!(four[j].to_bits(), want.to_bits(), "n = {n}");
            }
        }
    }
    use crate::metric::normalize;

    fn rows(n: usize, d: usize, seed: u64) -> Vec<Vec<f32>> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                (0..d)
                    .map(|_| {
                        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
                    })
                    .collect()
            })
            .collect()
    }

    #[test]
    fn copies_decode_to_within_half_a_step() {
        let r = rows(200, 37, 3);
        let mut c = Codes::train(r.iter().map(|v| v.as_slice()), 37, Metric::L2, r.len());
        for (i, v) in r.iter().enumerate() {
            c.set(i, v);
            let back = c.decode(i);
            for j in 0..37 {
                assert!((back[j] - v[j]).abs() <= 0.5 * c.step[j] + 1e-6);
            }
        }
    }

    #[test]
    fn copy_distances_match_distances_to_the_decoded_numbers() {
        for metric in [Metric::Cos, Metric::Ip, Metric::L2] {
            let mut r = rows(100, 48, 7);
            if metric == Metric::Cos {
                r.iter_mut().for_each(|v| normalize(v));
            }
            let mut c = Codes::train(r.iter().map(|v| v.as_slice()), 48, metric, r.len());
            for (i, v) in r.iter().enumerate() {
                c.set(i, v);
            }
            let q = &r[5];
            let mut p = Prepared::default();
            c.prepare(q, &mut p);
            for i in 0..r.len() {
                let want = metric.distance(q, &c.decode(i));
                let got = c.distance(&p, i);
                assert!((want - got).abs() < 1e-4 * (1.0 + want.abs()), "{metric:?} {i}: {want} vs {got}");
            }
        }
    }

    #[test]
    fn values_outside_the_trained_range_are_clipped() {
        let r = [vec![0.0f32, 1.0], vec![1.0, 2.0]];
        let mut c = Codes::train(r.iter().map(|v| v.as_slice()), 2, Metric::Ip, 3);
        c.set(2, &[5.0, -5.0]);
        assert_eq!(c.row(2), &[255, 0]);
    }

    #[test]
    fn sq8_f32_l2_overflow_returns_exact_winner() {
        let scale = 2.0f32.powi(58);
        let pts = [0.0f32, 127.0 * scale, 255.0 * scale];
        let mut c = Codes::train(pts.iter().map(std::slice::from_ref), 1, Metric::L2, 3);
        c.qbits = 32;
        for (i, &v) in pts.iter().enumerate() {
            c.set(i, &[v]);
        }
        let q = [127.0 * scale];
        let mut p = Prepared::default();
        c.prepare(&q, &mut p);
        let d0 = c.distance(&p, 0);
        let d1 = c.distance(&p, 1);
        let d2 = c.distance(&p, 2);
        let batch = c.distance_n(&p, [0, 1, 2]);
        assert_eq!([d0.to_bits(), d1.to_bits(), d2.to_bits()], batch.map(f32::to_bits));
        assert_eq!(d1, 0.0, "exact self-match must have distance 0, got {d1}");
        assert!(d0 > 0.0 && d2 > 0.0, "non-matching huge rows must remain strictly > 0: d0={d0}, d2={d2}");
    }

    #[test]
    fn direct_simd_backends_match_scalar_oracle() {
        let mut r = crate::rng::Rng::new(77);
        for n in [0usize, 1, 5, 15, 16, 17, 31, 32, 63, 64, 128, 255] {
            let af: Vec<f32> = (0..n).map(|_| (r.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect();
            let a16: Vec<i16> = (0..n).map(|_| (r.below(65) as i16) - 32).collect();
            let a8: Vec<i8> = (0..n).map(|_| (r.below(65) as i8) - 32).collect();
            let cs: Vec<Vec<u8>> = (0..4).map(|_| (0..n).map(|_| r.below(256) as u8).collect()).collect();
            let refs = [&cs[0][..], &cs[1][..], &cs[2][..], &cs[3][..]];
            let want16: [i32; 4] = std::array::from_fn(|j| {
                a16.iter().zip(&cs[j]).map(|(&x, &y)| x as i64 * y as i64).sum::<i64>() as i32
            });
            let want8: [i32; 4] = std::array::from_fn(|j| {
                a8.iter().zip(&cs[j]).map(|(&x, &y)| x as i64 * (y as i64 - 128)).sum::<i64>() as i32
            });
            assert_eq!(dot_u8_i16_n(&a16, refs), want16, "dot_u8_i16_n n={n}");
            assert_eq!(dot_u8_i8_n(&a8, refs), want8, "dot_u8_i8_n n={n}");

            #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
            {
                if std::arch::is_aarch64_feature_detected!("dotprod") {
                    // SAFETY: dotprod checked above; slice lengths equal `n`.
                    let got8 = unsafe { aarch64_dotprod_dot_u8_i8_n(&a8, refs, n / LANES) };
                    assert_eq!(got8, want8, "aarch64_dotprod_dot_u8_i8_n n={n}");
                }
                if std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod") {
                    // SAFETY: i8mm + dotprod checked above; slice lengths equal `n`.
                    let got16 = unsafe { byte_dot_i16::<4, false>(&a16, refs) };
                    assert_eq!(got16, want16, "byte_dot_i16 n={n}");
                }
            }
            #[cfg(target_arch = "x86_64")]
            {
                if matches!(std::env::var("VINDEX_REQUIRE_AVX512").as_deref(), Ok("1" | "true")) {
                    assert!(
                        std::arch::is_x86_feature_detected!("avx512f")
                            && std::arch::is_x86_feature_detected!("avx512bw")
                            && std::arch::is_x86_feature_detected!("avx512vnni")
                            && std::arch::is_x86_feature_detected!("fma"),
                        "VINDEX_REQUIRE_AVX512 is set, but AVX-512F+BW+VNNI+FMA was not detected"
                    );
                    if matches!(std::env::var("VINDEX_X86_SIMD").ok().as_deref(), None | Some("auto")) {
                        assert_eq!(crate::simd_backend(), "avx512vnni");
                    }
                }
                let blocks = n / LANES;
                let want_f: [f32; 4] = std::array::from_fn(|j| {
                    let mut s = portable_u8_blocks(&af, &cs[j], blocks);
                    for i in blocks * LANES..n {
                        s = (cs[j][i] as f32).mul_add(af[i], s);
                    }
                    s
                });
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    // SAFETY: avx2 + fma checked above; slice lengths equal `n`.
                    assert_eq!(unsafe { avx2_fma_dot_u8_n(&af, refs, blocks) }.map(f32::to_bits), want_f.map(f32::to_bits));
                    // SAFETY: avx2 checked above; slice lengths equal `n`.
                    assert_eq!(unsafe { avx2_dot_u8_i16_n(&a16, refs, blocks) }, want16);
                    // SAFETY: avx2 checked above; slice lengths equal `n`.
                    assert_eq!(unsafe { avx2_dot_u8_i8_n(&a8, refs, blocks) }, want8);
                }
                if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma") {
                    // SAFETY: avx512f + fma checked above; slice lengths equal `n`.
                    assert_eq!(unsafe { avx512f_dot_u8_n(&af, refs, blocks) }.map(f32::to_bits), want_f.map(f32::to_bits));
                }
                if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
                    // SAFETY: avx512f + avx512bw checked above; slice lengths equal `n`.
                    assert_eq!(unsafe { avx512bw_dot_u8_i16_n(&a16, refs) }, want16);
                }
                if std::arch::is_x86_feature_detected!("avx512f")
                    && std::arch::is_x86_feature_detected!("avx512bw")
                    && std::arch::is_x86_feature_detected!("avx512vnni")
                {
                    // SAFETY: avx512f + bw + vnni checked above; slice lengths equal `n`.
                    assert_eq!(unsafe { avx512vnni_dot_u8_i16_n(&a16, refs) }, want16);
                    // SAFETY: avx512f + bw + vnni checked above; slice lengths equal `n`.
                    assert_eq!(unsafe { avx512vnni_dot_u8_i8_n(&a8, refs) }, want8);
                }
            }
            let _ = &af;
        }

        // Direct oracle checks for 4-bit (SQ4) packed kernels across all SIMD backends,
        // including wide signed i16 coefficients and max-nibble (0xFF) rows to catch saturation regressions.
        for nb in [0usize, 16, 32, 48, 64, 128] {
            for wide in [false, true] {
                let a4: Vec<i16> = if wide {
                    (0..nb * 2).map(|i| if i % 2 == 0 { 30_000 } else { -30_000 }).collect()
                } else {
                    (0..nb * 2).map(|_| (r.below(65) as i16) - 32).collect()
                };
                let cs4: Vec<Vec<u8>> = if wide {
                    vec![
                        vec![0xFFu8; nb],
                        vec![0xF0u8; nb],
                        vec![0x0Fu8; nb],
                        (0..nb).map(|_| r.below(256) as u8).collect(),
                    ]
                } else {
                    (0..4).map(|_| (0..nb).map(|_| r.below(256) as u8).collect()).collect()
                };
                let refs4 = [&cs4[0][..], &cs4[1][..], &cs4[2][..], &cs4[3][..]];
                let want4: [i32; 4] = std::array::from_fn(|j| {
                    let mut s = 0i64;
                    for i in 0..nb * 2 {
                        let (block, w) = (i / 32, i % 32);
                        let byte = cs4[j][block * 16 + w % 16];
                        let nibble = if w < 16 { byte & 0x0F } else { byte >> 4 } as i64;
                        s += a4[i] as i64 * nibble;
                    }
                    s as i32
                });
                assert_eq!(dot_u4_i16_n(&a4, refs4), want4, "dot_u4_i16_n nb={nb} wide={wide}");

                #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
                if std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod") {
                    // SAFETY: i8mm + dotprod checked above; nb is a multiple of 16 and a4.len() == 2 * nb.
                    let got = unsafe { byte_dot_i16::<4, true>(&a4, refs4) };
                    assert_eq!(got, want4, "byte_dot_i16<4,true> nb={nb} wide={wide}");
                }
                #[cfg(target_arch = "x86_64")]
                {
                    if std::arch::is_x86_feature_detected!("avx2") {
                        // SAFETY: avx2 checked above; nb is a multiple of 16 and a4.len() == 2 * nb.
                        let got = unsafe { avx2_dot_u4_i16_n(&a4, refs4, nb) };
                        assert_eq!(got, want4, "avx2_dot_u4_i16_n nb={nb} wide={wide}");
                    }
                    if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("avx512bw") {
                        // SAFETY: avx512f + bw checked above; nb is a multiple of 16 and a4.len() == 2 * nb.
                        let got = unsafe { avx512bw_dot_u4_i16_n(&a4, refs4, nb) };
                        assert_eq!(got, want4, "avx512bw_dot_u4_i16_n nb={nb} wide={wide}");
                    }
                    if std::arch::is_x86_feature_detected!("avx512f")
                        && std::arch::is_x86_feature_detected!("avx512bw")
                        && std::arch::is_x86_feature_detected!("avx512vnni")
                    {
                        // SAFETY: avx512f + bw + vnni checked above; nb is a multiple of 16 and a4.len() == 2 * nb.
                        let got = unsafe { avx512vnni_dot_u4_i16_n(&a4, refs4, nb) };
                        assert_eq!(got, want4, "avx512vnni_dot_u4_i16_n nb={nb} wide={wide}");
                    }
                }
            }
        }
    }
}
