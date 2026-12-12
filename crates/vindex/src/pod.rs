//! Sealed plain-old-data (`Pod`) marker for little-endian numeric byte-slice views used by persistence.
//!
//! Isolating the `unsafe` slice-to-bytes casts here keeps `persist.rs` 100% safe Rust and guarantees
//! only padding-free numeric primitives (`u8`, `u32`, `u64`, `f32`) can ever be cast to/from raw bytes.

#![allow(unsafe_code)]

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u32 {}
    impl Sealed for u64 {}
    impl Sealed for f32 {}
}

/// A padding-free numeric primitive where every bit pattern is valid and little-endian layout matches disk.
pub(crate) trait Pod: Copy + Default + sealed::Sealed {}

impl Pod for u8 {}
impl Pod for u32 {}
impl Pod for u64 {}
impl Pod for f32 {}

/// View a slice of `Pod` values as raw bytes.
#[inline]
pub(crate) fn as_bytes<T: Pod>(v: &[T]) -> &[u8] {
    // SAFETY: `T` is sealed to `{u8, u32, u64, f32}`, which have no uninitialized padding bytes.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// View a mutable slice of `Pod` values as raw bytes for direct `Read::read_exact`.
#[inline]
pub(crate) fn as_bytes_mut<T: Pod>(v: &mut [T]) -> &mut [u8] {
    // SAFETY: `T` is sealed to `{u8, u32, u64, f32}`, where any written byte pattern is a valid value.
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) }
}
