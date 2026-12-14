//! Distances between full numbers. Smaller = closer.
//!
//! - `Cos`: `1 - dot(q, x)`; the index scales cosine data to length 1 when it comes in.
//! - `Ip` ("best score"): `-dot(q, x)`.
//! - `L2`: squared straight-line distance.

#![allow(unsafe_code, unsafe_op_in_unsafe_fn)]

/// Cached x86_64 SIMD feature mask, optionally clamped (never elevated) via `VINDEX_X86_SIMD`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[allow(dead_code)]
pub(crate) struct X86Caps {
    pub avx2: bool,
    pub fma: bool,
    pub avx512f: bool,
    pub avx512bw: bool,
    pub avx512vnni: bool,
}

#[allow(dead_code)]
impl X86Caps {
    /// Clamp hardware capabilities to an optional `VINDEX_X86_SIMD` ceiling (`auto`, `avx512vnni`,
    /// `avx512bw`, `avx512f`, `avx2`, `scalar`). Never enables a feature the CPU does not advertise.
    pub(crate) fn clamp(self, mode: Option<&str>) -> Self {
        match mode.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("scalar" | "none" | "off") => {
                Self { avx2: false, fma: false, avx512f: false, avx512bw: false, avx512vnni: false }
            }
            Some("avx2" | "avx2+fma") => Self { avx512f: false, avx512bw: false, avx512vnni: false, ..self },
            Some("avx512f") => Self { avx512bw: false, avx512vnni: false, ..self },
            Some("avx512bw") => Self { avx512vnni: false, ..self },
            Some("avx512vnni" | "auto") | None | Some(_) => self,
        }
    }

    pub(crate) fn label(self) -> &'static str {
        if self.avx512f && self.avx512bw && self.avx512vnni {
            "avx512vnni"
        } else if self.avx512f && self.avx512bw {
            "avx512bw"
        } else if self.avx512f && self.fma {
            "avx512f"
        } else if self.avx2 && self.fma {
            "avx2+fma"
        } else if self.avx2 {
            "avx2"
        } else {
            "scalar"
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(crate) fn x86_caps() -> X86Caps {
    static CAPS: std::sync::OnceLock<X86Caps> = std::sync::OnceLock::new();
    *CAPS.get_or_init(|| {
        let hw = X86Caps {
            avx2: std::arch::is_x86_feature_detected!("avx2"),
            fma: std::arch::is_x86_feature_detected!("fma"),
            avx512f: std::arch::is_x86_feature_detected!("avx512f"),
            avx512bw: std::arch::is_x86_feature_detected!("avx512bw"),
            avx512vnni: std::arch::is_x86_feature_detected!("avx512vnni"),
        };
        hw.clamp(std::env::var("VINDEX_X86_SIMD").ok().as_deref())
    })
}

/// Active runtime SIMD kernel tier for this process (respects `VINDEX_X86_SIMD` clamps on x86_64).
pub fn simd_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        x86_caps().label()
    }
    #[cfg(all(target_arch = "aarch64", target_endian = "little"))]
    {
        if std::arch::is_aarch64_feature_detected!("i8mm") && std::arch::is_aarch64_feature_detected!("dotprod") {
            "neon+i8mm+dotprod"
        } else if std::arch::is_aarch64_feature_detected!("dotprod") {
            "neon+dotprod"
        } else {
            "neon"
        }
    }
    #[cfg(not(any(target_arch = "x86_64", all(target_arch = "aarch64", target_endian = "little"))))]
    {
        "scalar"
    }
}

/// The closeness formula.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum Metric {
    Cos,
    Ip,
    L2,
}

impl Metric {
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "cos" | "cosine" | "angular" => Some(Metric::Cos),
            "ip" | "dot" | "inner_product" => Some(Metric::Ip),
            "l2" | "euclidean" => Some(Metric::L2),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Metric::Cos => "cos",
            Metric::Ip => "ip",
            Metric::L2 => "l2",
        }
    }

    /// `distance(q, x)` for several rows at once, each to the last bit as `distance` gives it.
    #[inline]
    pub fn distance_n<const N: usize>(self, q: &[f32], xs: [&[f32]; N]) -> [f32; N] {
        match self {
            Metric::Cos => dot_n(q, xs).map(|s| 1.0 - s),
            Metric::Ip => {
                let mut out = dot_n(q, xs);
                for r in 0..N {
                    let s = if out[r].is_finite() { out[r] } else { dot_f64(q, xs[r]) };
                    out[r] = -s;
                }
                out
            }
            Metric::L2 => l2sq_n(q, xs),
        }
    }

    /// Distance from `q` to `x` in this formula.
    #[inline]
    pub fn distance(self, q: &[f32], x: &[f32]) -> f32 {
        match self {
            Metric::Cos => 1.0 - dot(q, x),
            Metric::Ip => {
                let s = dot(q, x);
                -(if s.is_finite() { s } else { dot_f64(q, x) })
            }
            Metric::L2 => l2sq(q, x),
        }
    }
}

/// Overflow-safe f64 fallback used only when `f32` dot product overflows to non-finite on finite inputs.
#[cold]
fn dot_f64(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x as f64 * y as f64).sum::<f64>() as f32
}

/// Lanes per accumulator block: 16 running sums = four 4-lane vector registers on Apple chips.
pub(crate) const LANES: usize = 16;

/// Dot product, in 16 running sums (see `dot_n`).
#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    dot_n(a, [b])[0]
}

/// Squared straight-line distance, in 16 running sums (see `l2sq_n`).
#[inline]
pub fn l2sq(a: &[f32], b: &[f32]) -> f32 {
    l2sq_n(a, [b])[0]
}

/// `dot(q, x)` for several rows side by side. Each row keeps 16 running sums: number `i` goes into sum `i mod 16` by
/// a fused multiply-add, the sums are added pairwise (`sum j + sum j+8`, then `+ j+4`, `j+2`, `j+1`), and the numbers past
/// the last full block of 16 are multiply-added onto the result one by one. Several rows at once give the chip
/// independent work while each multiply-add finishes; every row's numbers are the same to the last bit.
#[inline]
pub fn dot_n<const N: usize>(q: &[f32], xs: [&[f32]; N]) -> [f32; N] {
    let n = q.len();
    assert!(xs.iter().all(|x| x.len() == n), "rows must have the question's length");
    let blocks = n / LANES;
    #[cfg(target_arch = "x86_64")]
    {
        let caps = x86_caps();
        if caps.avx512f && caps.fma {
            // SAFETY: AVX-512F and FMA were checked above (and never elevated by clamps); all rows have length `n`.
            return unsafe { avx512f_dot_or_l2_n::<N, false>(q, xs, blocks) };
        }
        if caps.avx2 && caps.fma {
            // SAFETY: AVX2 and FMA were checked above (and never elevated by clamps); all rows have length `n`.
            return unsafe { avx2_fma_dot_or_l2_n::<N, false>(q, xs, blocks) };
        }
    }
    let mut out = blocks_n(q, xs, blocks, false);
    for r in 0..N {
        for i in blocks * LANES..n {
            out[r] = q[i].mul_add(xs[r][i], out[r]);
        }
    }
    out
}

/// `l2sq(q, x)` for several rows side by side, summed exactly as `dot_n` sums (with `(q_i - x_i)^2` terms).
#[inline]
pub fn l2sq_n<const N: usize>(q: &[f32], xs: [&[f32]; N]) -> [f32; N] {
    let n = q.len();
    assert!(xs.iter().all(|x| x.len() == n), "rows must have the question's length");
    let blocks = n / LANES;
    #[cfg(target_arch = "x86_64")]
    {
        let caps = x86_caps();
        if caps.avx512f && caps.fma {
            // SAFETY: AVX-512F and FMA were checked above (and never elevated by clamps); all rows have length `n`.
            return unsafe { avx512f_dot_or_l2_n::<N, true>(q, xs, blocks) };
        }
        if caps.avx2 && caps.fma {
            // SAFETY: AVX2 and FMA were checked above (and never elevated by clamps); all rows have length `n`.
            return unsafe { avx2_fma_dot_or_l2_n::<N, true>(q, xs, blocks) };
        }
    }
    let mut out = blocks_n(q, xs, blocks, true);
    for r in 0..N {
        for i in blocks * LANES..n {
            let t = q[i] - xs[r][i];
            out[r] = t.mul_add(t, out[r]);
        }
    }
    out
}

/// Runtime-dispatched x86_64 AVX-512F + FMA kernel: processes all 16 `f32` lanes in one `__m512` register
/// and reduces pairwise in the exact order of `portable::sum_lanes` (bit-for-bit identical to NEON and AVX2).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn avx512f_dot_or_l2_n<const N: usize, const SQ: bool>(
    q: &[f32],
    xs: [&[f32]; N],
    blocks: usize,
) -> [f32; N] {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut out = [0f32; N];
    let mut acc = [_mm512_setzero_ps(); N];
    let qp = q.as_ptr();
    for c in 0..blocks {
        let o = c * LANES;
        let x = _mm512_loadu_ps(qp.add(o));
        for r in 0..N {
            let y = _mm512_loadu_ps(xs[r].as_ptr().add(o));
            if SQ {
                let t = _mm512_sub_ps(x, y);
                acc[r] = _mm512_fmadd_ps(t, t, acc[r]);
            } else {
                acc[r] = _mm512_fmadd_ps(x, y, acc[r]);
            }
        }
    }
    for r in 0..N {
        // Use pure AVX-512F `extractf64x4` instead of `extractf32x8` (which requires AVX-512DQ).
        let hi8 = _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(acc[r])));
        let v8 = _mm256_add_ps(_mm512_castps512_ps256(acc[r]), hi8);
        let v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps::<1>(v8));
        let v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
        let mut s = _mm_cvtss_f32(_mm_add_ss(v2, _mm_shuffle_ps::<1>(v2, v2)));
        for i in blocks * LANES..n {
            if SQ {
                let t = *qp.add(i) - *xs[r].as_ptr().add(i);
                s = t.mul_add(t, s);
            } else {
                s = (*qp.add(i)).mul_add(*xs[r].as_ptr().add(i), s);
            }
        }
        out[r] = s;
    }
    out
}

/// Runtime-dispatched x86_64 AVX2 + FMA kernel for both full 16-lane blocks and scalar tail.
/// Keeps the tail inside `#[target_feature(enable = "avx2,fma")]` so `mul_add` lowers to hardware `vfmadd231ss`
/// instead of `libm::fmaf`, while matching `portable::dot`/`portable::l2sq` and ARM NEON bit for bit.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn avx2_fma_dot_or_l2_n<const N: usize, const SQ: bool>(
    q: &[f32],
    xs: [&[f32]; N],
    blocks: usize,
) -> [f32; N] {
    use std::arch::x86_64::*;
    let n = q.len();
    let mut out = [0f32; N];
    let mut acc = [[_mm256_setzero_ps(); 2]; N];
    let qp = q.as_ptr();
    for c in 0..blocks {
        let o = c * LANES;
        let x0 = _mm256_loadu_ps(qp.add(o));
        let x1 = _mm256_loadu_ps(qp.add(o + 8));
        for r in 0..N {
            let yp = xs[r].as_ptr().add(o);
            let y0 = _mm256_loadu_ps(yp);
            let y1 = _mm256_loadu_ps(yp.add(8));
            if SQ {
                let t0 = _mm256_sub_ps(x0, y0);
                let t1 = _mm256_sub_ps(x1, y1);
                acc[r][0] = _mm256_fmadd_ps(t0, t0, acc[r][0]);
                acc[r][1] = _mm256_fmadd_ps(t1, t1, acc[r][1]);
            } else {
                acc[r][0] = _mm256_fmadd_ps(x0, y0, acc[r][0]);
                acc[r][1] = _mm256_fmadd_ps(x1, y1, acc[r][1]);
            }
        }
    }
    for r in 0..N {
        // Pairwise reduction matching `portable::sum_lanes`:
        // j + (j+8), then j + (j+4), then j + (j+2), then 0 + 1.
        let v8 = _mm256_add_ps(acc[r][0], acc[r][1]);
        let v4 = _mm_add_ps(_mm256_castps256_ps128(v8), _mm256_extractf128_ps::<1>(v8));
        let v2 = _mm_add_ps(v4, _mm_movehl_ps(v4, v4));
        let mut s = _mm_cvtss_f32(_mm_add_ss(v2, _mm_shuffle_ps::<1>(v2, v2)));
        for i in blocks * LANES..n {
            if SQ {
                let t = *qp.add(i) - *xs[r].as_ptr().add(i);
                s = t.mul_add(t, s);
            } else {
                s = (*qp.add(i)).mul_add(*xs[r].as_ptr().add(i), s);
            }
        }
        out[r] = s;
    }
    out
}

/// The full blocks of 16 for `dot_n` (`sq` false) or `l2sq_n` (`sq` true), with the pairwise sum of the lanes.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn blocks_n<const N: usize>(q: &[f32], xs: [&[f32]; N], blocks: usize, sq: bool) -> [f32; N] {
    use std::arch::aarch64::*;
    let mut out = [0f32; N];
    // SAFETY: every row has q.len() numbers (checked by the callers) and loads stay below blocks * 16 <= q.len().
    unsafe {
        let mut acc = [[vdupq_n_f32(0.0); 4]; N];
        let qp = q.as_ptr();
        for c in 0..blocks {
            let o = c * LANES;
            let x = [vld1q_f32(qp.add(o)), vld1q_f32(qp.add(o + 4)), vld1q_f32(qp.add(o + 8)), vld1q_f32(qp.add(o + 12))];
            for r in 0..N {
                let yp = xs[r].as_ptr().add(o);
                for k in 0..4 {
                    let y = vld1q_f32(yp.add(4 * k));
                    acc[r][k] = if sq {
                        let t = vsubq_f32(x[k], y);
                        vfmaq_f32(acc[r][k], t, t)
                    } else {
                        vfmaq_f32(acc[r][k], x[k], y)
                    };
                }
            }
        }
        for r in 0..N {
            // lanes 0-3, 4-7, 8-11, 12-15 are registers 0..3: j + (j+8), then + (j+4), then + (j+2), then 0 + 1
            let v = vaddq_f32(vaddq_f32(acc[r][0], acc[r][2]), vaddq_f32(acc[r][1], acc[r][3]));
            let p = vadd_f32(vget_low_f32(v), vget_high_f32(v));
            out[r] = vget_lane_f32::<0>(p) + vget_lane_f32::<1>(p);
        }
    }
    out
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn blocks_n<const N: usize>(q: &[f32], xs: [&[f32]; N], blocks: usize, sq: bool) -> [f32; N] {
    let mut out = [0f32; N];
    for r in 0..N {
        out[r] = portable::blocks(q, xs[r], blocks, sq);
    }
    out
}

/// The same sums written one number at a time: the fallback on other chips, and the reference the tests compare
/// the vector version with, bit for bit. Some of it is used only by the tests, or only on one kind of chip.
#[allow(dead_code)]
pub(crate) mod portable {
    use super::LANES;

    pub fn blocks(q: &[f32], x: &[f32], blocks: usize, sq: bool) -> f32 {
        let mut acc = [0f32; LANES];
        for c in 0..blocks {
            for j in 0..LANES {
                let (a, b) = (q[c * LANES + j], x[c * LANES + j]);
                acc[j] = if sq {
                    let t = a - b;
                    t.mul_add(t, acc[j])
                } else {
                    a.mul_add(b, acc[j])
                };
            }
        }
        sum_lanes(&acc)
    }

    pub fn sum_lanes(acc: &[f32; LANES]) -> f32 {
        // pairwise, so the rounding stays small
        let mut v = *acc;
        let mut w = LANES;
        while w > 1 {
            w /= 2;
            for j in 0..w {
                v[j] += v[j + w];
            }
        }
        v[0]
    }

    pub fn dot(q: &[f32], x: &[f32]) -> f32 {
        let nb = q.len() / LANES;
        let mut s = blocks(q, x, nb, false);
        for i in nb * LANES..q.len() {
            s = q[i].mul_add(x[i], s);
        }
        s
    }

    pub fn l2sq(q: &[f32], x: &[f32]) -> f32 {
        let nb = q.len() / LANES;
        let mut s = blocks(q, x, nb, true);
        for i in nb * LANES..q.len() {
            let t = q[i] - x[i];
            s = t.mul_add(t, s);
        }
        s
    }
}

/// Scale a vector to length 1 in place (left as is if it is all zeros).
/// Uses f64 accumulation so large-magnitude f32 vectors (e.g. 1e22) never overflow to infinity.
pub fn normalize(x: &mut [f32]) {
    let n = x.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>().sqrt();
    if n > 0.0 && n.is_finite() {
        let inv = 1.0 / n;
        for v in x.iter_mut() {
            *v = (*v as f64 * inv) as f32;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vector_sums_match_the_one_at_a_time_sums_bit_for_bit() {
        let mut r = crate::rng::Rng::new(11);
        for n in [0usize, 1, 5, 15, 16, 17, 31, 32, 100, 128, 200, 768, 1000] {
            let mut v = |k: usize| (0..k).map(|_| (r.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect::<Vec<f32>>();
            let (q, a, b, c, d) = (v(n), v(n), v(n), v(n), v(n));
            let four = dot_n(&q, [&a, &b, &c, &d]);
            let four_sq = l2sq_n(&q, [&a, &b, &c, &d]);
            for (j, x) in [&a, &b, &c, &d].into_iter().enumerate() {
                assert_eq!(dot(&q, x).to_bits(), portable::dot(&q, x).to_bits(), "dot, n = {n}");
                assert_eq!(l2sq(&q, x).to_bits(), portable::l2sq(&q, x).to_bits(), "l2sq, n = {n}");
                assert_eq!(four[j].to_bits(), portable::dot(&q, x).to_bits());
                assert_eq!(four_sq[j].to_bits(), portable::l2sq(&q, x).to_bits());
            }
        }
    }

    fn naive_dot(a: &[f32], b: &[f32]) -> f64 {
        a.iter().zip(b).map(|(x, y)| *x as f64 * *y as f64).sum()
    }

    fn sample(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
            })
            .collect()
    }

    #[test]
    fn dot_and_l2_match_a_plain_sum_for_every_length() {
        for n in [1, 3, 15, 16, 17, 31, 128, 200, 768] {
            let a = sample(n, 1);
            let b = sample(n, 2);
            let d = dot(&a, &b) as f64;
            assert!((d - naive_dot(&a, &b)).abs() < 1e-5 * (1.0 + n as f64), "dot n={n}");
            let l: f64 = a.iter().zip(&b).map(|(x, y)| ((*x - *y) as f64).powi(2)).sum();
            assert!((l2sq(&a, &b) as f64 - l).abs() < 1e-5 * (1.0 + n as f64), "l2 n={n}");
        }
    }

    #[test]
    fn formulas_follow_the_convention_smaller_is_closer() {
        let mut a = vec![1.0, 2.0, 2.0];
        normalize(&mut a);
        assert!((dot(&a, &a) - 1.0).abs() < 1e-6);
        assert!(Metric::Cos.distance(&a, &a).abs() < 1e-6);
        assert_eq!(Metric::Ip.distance(&[1.0, 2.0], &[3.0, 4.0]), -11.0);
        assert_eq!(Metric::L2.distance(&[1.0, 2.0], &[3.0, 5.0]), 13.0);
        assert_eq!(Metric::from_name("ip"), Some(Metric::Ip));
        assert_eq!(Metric::from_name("nope"), None);
    }

    #[test]
    fn direct_simd_backends_match_portable() {
        let mut r = crate::rng::Rng::new(78);
        for n in [0usize, 1, 7, 15, 16, 17, 31, 32, 64, 128, 255] {
            let mut v = || (0..n).map(|_| (r.next_u64() >> 40) as f32 / (1u64 << 23) as f32 - 1.0).collect::<Vec<f32>>();
            let (q, a, b, c, d) = (v(), v(), v(), v(), v());
            let xs = [&a[..], &b[..], &c[..], &d[..]];
            let want_dot: [u32; 4] = xs.map(|x| portable::dot(&q, x).to_bits());
            let want_l2: [u32; 4] = xs.map(|x| portable::l2sq(&q, x).to_bits());
            assert_eq!(dot_n(&q, xs).map(f32::to_bits), want_dot);
            assert_eq!(l2sq_n(&q, xs).map(f32::to_bits), want_l2);
            #[cfg(target_arch = "x86_64")]
            {
                if matches!(std::env::var("VINDEX_REQUIRE_AVX512").as_deref(), Ok("1" | "true")) {
                    assert!(
                        std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma"),
                        "VINDEX_REQUIRE_AVX512 is set, but AVX-512F+FMA was not detected"
                    );
                }
                let blocks = n / LANES;
                if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
                    // SAFETY: avx2 + fma checked above; all slices have length `n`.
                    assert_eq!(unsafe { avx2_fma_dot_or_l2_n::<4, false>(&q, xs, blocks) }.map(f32::to_bits), want_dot);
                    // SAFETY: avx2 + fma checked above; all slices have length `n`.
                    assert_eq!(unsafe { avx2_fma_dot_or_l2_n::<4, true>(&q, xs, blocks) }.map(f32::to_bits), want_l2);
                }
                if std::arch::is_x86_feature_detected!("avx512f") && std::arch::is_x86_feature_detected!("fma") {
                    // SAFETY: avx512f + fma checked above; all slices have length `n`.
                    assert_eq!(unsafe { avx512f_dot_or_l2_n::<4, false>(&q, xs, blocks) }.map(f32::to_bits), want_dot);
                    // SAFETY: avx512f + fma checked above; all slices have length `n`.
                    assert_eq!(unsafe { avx512f_dot_or_l2_n::<4, true>(&q, xs, blocks) }.map(f32::to_bits), want_l2);
                }
            }
        }
    }

    #[test]
    fn x86_caps_clamp_never_elevates_and_labels_accurately() {
        let full = X86Caps { avx2: true, fma: true, avx512f: true, avx512bw: true, avx512vnni: true };
        assert_eq!(full.clamp(None).label(), "avx512vnni");
        assert_eq!(full.clamp(Some("auto")).label(), "avx512vnni");
        assert_eq!(full.clamp(Some("avx512bw")).label(), "avx512bw");
        assert_eq!(full.clamp(Some("avx512f")).label(), "avx512f");
        assert_eq!(full.clamp(Some("avx2")).label(), "avx2+fma");
        assert_eq!(full.clamp(Some("scalar")).label(), "scalar");

        // Clamping a weaker CPU with a higher tier must never elevate absent flags.
        let avx2_only = X86Caps { avx2: true, fma: true, avx512f: false, avx512bw: false, avx512vnni: false };
        assert_eq!(avx2_only.clamp(Some("avx512vnni")), avx2_only);
        assert_eq!(avx2_only.clamp(Some("avx512bw")).label(), "avx2+fma");
        assert_eq!(avx2_only.clamp(Some("scalar")).label(), "scalar");

        assert!(!simd_backend().is_empty());
    }
}
