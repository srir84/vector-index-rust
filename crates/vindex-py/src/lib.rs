//! Python bindings for `vindex`: NumPy in, NumPy out. All index logic lives in the `vindex` crate.

#![forbid(unsafe_code)]

use std::collections::HashMap;
use std::sync::{Arc, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use numpy::ndarray::Array2;
use numpy::{
    Element, IntoPyArray, PyArray2, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2,
    PyUntypedArray, PyUntypedArrayMethods,
};
#[cfg(feature = "research")]
use numpy::PyArray1;
use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use rayon::ThreadPool;
use ::vindex::Metric;

fn metric_of(name: &str) -> PyResult<Metric> {
    Metric::from_name(name).ok_or_else(|| PyValueError::new_err(format!("unknown metric {name:?}: use cos, ip or l2")))
}

fn to_py(e: ::vindex::Error) -> PyErr {
    PyValueError::new_err(e.message().to_string())
}

fn dtype_needs_swap(dtype: &Bound<'_, PyAny>) -> PyResult<bool> {
    let bo: String = dtype.getattr("byteorder")?.extract()?;
    if cfg!(target_endian = "little") {
        Ok(bo == ">")
    } else {
        Ok(bo == "<")
    }
}

fn copy_slice_fallible<T: Copy>(slice: &[T], what: &str) -> PyResult<Vec<T>> {
    let mut out = Vec::new();
    out.try_reserve_exact(slice.len())
        .map_err(|_| PyValueError::new_err(format!("{what} allocation too large")))?;
    out.extend_from_slice(slice);
    Ok(out)
}

fn convert_u16_to_f32(slice: &[u16], is_bf16: bool, swap: bool, what: &str) -> PyResult<Vec<f32>> {
    use ::vindex::__internal::{bf16_to_f32, f16_to_f32};
    let mut out = Vec::new();
    out.try_reserve_exact(slice.len())
        .map_err(|_| PyValueError::new_err(format!("{what} allocation too large")))?;
    match (is_bf16, swap) {
        (false, false) => out.extend(slice.iter().map(|&u| f16_to_f32(u))),
        (false, true) => out.extend(slice.iter().map(|&u| f16_to_f32(u.swap_bytes()))),
        (true, false) => out.extend(slice.iter().map(|&u| bf16_to_f32(u))),
        (true, true) => out.extend(slice.iter().map(|&u| bf16_to_f32(u.swap_bytes()))),
    }
    Ok(out)
}

/// Classify a NumPy array's genuine C-level descriptor (`PyArray_Descr`) for boundary conversion.
/// Reading `arr.dtype()` via `PyUntypedArray` prevents Python `ndarray` subclasses from spoofing `.dtype`.
#[derive(Clone, Copy)]
enum FloatInputKind {
    F32,
    F16 { swap: bool },
    Bf16 { swap: bool },
}

fn classify_untyped_float(arr: &Bound<'_, PyUntypedArray>, what: &str) -> PyResult<FloatInputKind> {
    let dtype = arr.dtype();
    let dt: String = dtype.getattr("name")?.extract()?;
    match dt.as_str() {
        "float32" => Ok(FloatInputKind::F32),
        "float16" | "bfloat16" => {
            let itemsize = dtype.itemsize();
            let has_fields = !dtype.getattr("fields")?.is_none();
            let has_subdtype = !dtype.getattr("subdtype")?.is_none();
            if itemsize != 2 || has_fields || has_subdtype {
                return Err(PyTypeError::new_err(format!(
                    "{what} must have scalar dtype float32, float16, or bfloat16, got {dt}"
                )));
            }
            let swap = dtype_needs_swap(dtype.as_any())?;
            if dt == "float16" {
                Ok(FloatInputKind::F16 { swap })
            } else {
                Ok(FloatInputKind::Bf16 { swap })
            }
        }
        _ => Err(PyTypeError::new_err(format!(
            "{what} must have dtype float32, float16, or bfloat16, got {dt}"
        ))),
    }
}

/// Materialize an already C-level-validated 1D or 2D `PyUntypedArray` of `float32`/`float16`/`bfloat16`
/// into a C-contiguous `Vec<f32>`. Caller has already verified `ndim` and `shape` before any allocation.
fn materialize_f32_untyped<'py>(
    py: Python<'py>,
    arr: &Bound<'py, PyUntypedArray>,
    kind: FloatInputKind,
    ndim: usize,
    what: &str,
) -> PyResult<Vec<f32>> {
    let np = py.import("numpy")?;
    let obj = arr.as_any();
    match kind {
        FloatInputKind::F32 => {
            let f32_dt = np.getattr("float32")?;
            let req = np.call_method1("require", (obj, f32_dt, ("C", "A", "E")))?;
            if ndim == 2 {
                let a: PyReadonlyArray2<'py, f32> = req.extract()?;
                let slice = a
                    .as_slice()
                    .map_err(|_| PyValueError::new_err(format!("{what} could not be materialized as C-contiguous float32")))?;
                copy_slice_fallible(slice, what)
            } else {
                let a: PyReadonlyArray1<'py, f32> = req.extract()?;
                let slice = a
                    .as_slice()
                    .map_err(|_| PyValueError::new_err(format!("{what} could not be materialized as C-contiguous float32")))?;
                copy_slice_fallible(slice, what)
            }
        }
        FloatInputKind::F16 { swap } | FloatInputKind::Bf16 { swap } => {
            let is_bf16 = matches!(kind, FloatInputKind::Bf16 { .. });
            let req = np.call_method1("require", (obj, py.None(), ("C", "A", "E")))?;
            let u16_view = req.call_method1("view", (np.getattr("uint16")?,))?;
            if ndim == 2 {
                let a: PyReadonlyArray2<'py, u16> = u16_view.extract()?;
                let slice = a
                    .as_slice()
                    .map_err(|_| PyValueError::new_err(format!("{what} could not be materialized as C-contiguous 16-bit floats")))?;
                convert_u16_to_f32(slice, is_bf16, swap, what)
            } else {
                let a: PyReadonlyArray1<'py, u16> = u16_view.extract()?;
                let slice = a
                    .as_slice()
                    .map_err(|_| PyValueError::new_err(format!("{what} could not be materialized as C-contiguous 16-bit floats")))?;
                convert_u16_to_f32(slice, is_bf16, swap, what)
            }
        }
    }
}

/// Extract a 2D NumPy `float32`, `float16`, or `bfloat16` array into an owned C-contiguous `Vec<f32>`.
/// Validates C-level dtype, `ndim == 2`, and `expected_cols` (if provided) BEFORE materializing or allocating.
fn extract_f32_2d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    expected_cols: Option<usize>,
    allow_empty_zero_cols: bool,
    what: &str,
) -> PyResult<(usize, usize, Vec<f32>)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, f32>>() {
        let shape = arr.shape();
        let (rows, cols) = (shape[0], shape[1]);
        if let Some(dim) = expected_cols {
            if cols != dim && !(allow_empty_zero_cols && rows == 0 && cols == 0) {
                return Err(PyValueError::new_err(format!("{what} has {cols} columns; this index has {dim}")));
            }
        }
        if arr.is_c_contiguous() && (arr.data() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            if let Ok(slice) = arr.as_slice() {
                return Ok((rows, cols, copy_slice_fallible(slice, what)?));
            }
        }
    }
    let Ok(untyped) = obj.cast::<PyUntypedArray>() else {
        return Err(PyTypeError::new_err(format!(
            "{what} must be a 2D numpy float32 (or float16/bfloat16) array"
        )));
    };
    let kind = classify_untyped_float(untyped, what)?;
    let ndim = untyped.ndim();
    if ndim != 2 {
        return Err(PyTypeError::new_err(format!(
            "{what} must be a 2D numpy float32 (or float16/bfloat16) array, got {ndim}D"
        )));
    }
    let shape = untyped.shape();
    let (rows, cols) = (shape[0], shape[1]);
    if let Some(dim) = expected_cols {
        if cols != dim && !(allow_empty_zero_cols && rows == 0 && cols == 0) {
            return Err(PyValueError::new_err(format!("{what} has {cols} columns; this index has {dim}")));
        }
    }
    let data = materialize_f32_untyped(py, untyped, kind, 2, what)?;
    Ok((rows, cols, data))
}

/// Extract a 1D NumPy `float32`, `float16`, or `bfloat16` array into an owned C-contiguous `Vec<f32>`.
/// Validates C-level dtype, `ndim == 1`, and `expected_len` (if provided) BEFORE materializing or allocating.
fn extract_f32_1d<'py>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    expected_len: Option<usize>,
    what: &str,
) -> PyResult<Vec<f32>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, f32>>() {
        let len = arr.shape()[0];
        if let Some(dim) = expected_len {
            if len != dim {
                return Err(PyValueError::new_err(format!("{what} has {len} elements; this index has {dim}")));
            }
        }
        if arr.is_c_contiguous() && (arr.data() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
            if let Ok(slice) = arr.as_slice() {
                return copy_slice_fallible(slice, what);
            }
        }
    }
    let Ok(untyped) = obj.cast::<PyUntypedArray>() else {
        return Err(PyTypeError::new_err(format!(
            "{what} must be a 1D numpy float32 (or float16/bfloat16) array"
        )));
    };
    let kind = classify_untyped_float(untyped, what)?;
    let ndim = untyped.ndim();
    if ndim != 1 {
        return Err(PyTypeError::new_err(format!(
            "{what} must be a 1D numpy float32 (or float16/bfloat16) array, got {ndim}D"
        )));
    }
    let len = untyped.shape()[0];
    if let Some(dim) = expected_len {
        if len != dim {
            return Err(PyValueError::new_err(format!("{what} has {len} elements; this index has {dim}")));
        }
    }
    materialize_f32_untyped(py, untyped, kind, 1, what)
}

/// Normalize a 2D NumPy array of exact dtype `dtype_name` into an owned, aligned C-order `(rows, cols, Vec<T>)`
/// before releasing the GIL.
/// - Fast path (aligned & C-contiguous): copies directly via NumPy C-API flags/pointer with zero Python calls.
/// - Slow path (Fortran, strided, or unaligned): delegates safely to `np.require(..., requirements=("C", "A"))`.
#[cfg(feature = "research")]
fn extract_c_2d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    what: &str,
) -> PyResult<(usize, usize, Vec<T>)> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray2<'py, T>>() {
        let shape = arr.shape();
        let (rows, cols) = (shape[0], shape[1]);
        if arr.is_c_contiguous() && (arr.data() as usize).is_multiple_of(std::mem::align_of::<T>()) {
            if let Ok(slice) = arr.as_slice() {
                return Ok((rows, cols, copy_slice_fallible(slice, what)?));
            }
        }
    }
    let np = py.import("numpy")?;
    let ndarray = np.getattr("ndarray")?;
    if !obj.is_instance(&ndarray)? {
        return Err(PyTypeError::new_err(format!("{what} must be a 2D numpy {dtype_name} array")));
    }
    let dt = obj.getattr("dtype")?.getattr("name")?.extract::<String>()?;
    if dt != dtype_name {
        return Err(PyTypeError::new_err(format!("{what} must have dtype {dtype_name}, got {dt}")));
    }
    let ndim: usize = obj.getattr("ndim")?.extract()?;
    if ndim != 2 {
        return Err(PyTypeError::new_err(format!("{what} must be a 2D numpy {dtype_name} array, got {ndim}D")));
    }
    let req = np.call_method1("require", (obj, py.None(), ("C", "A")))?;
    let arr: PyReadonlyArray2<'py, T> = req.extract()?;
    let shape = arr.shape();
    let (rows, cols) = (shape[0], shape[1]);
    let slice = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} could not be materialized as C-contiguous {dtype_name}")))?;
    Ok((rows, cols, copy_slice_fallible(slice, what)?))
}

/// Normalize a 1D NumPy array of exact dtype `dtype_name` into an owned, aligned C-order `Vec<T>` before releasing the GIL.
fn extract_c_1d<'py, T: Element + Copy>(
    py: Python<'py>,
    obj: &Bound<'py, PyAny>,
    dtype_name: &str,
    what: &str,
) -> PyResult<Vec<T>> {
    if let Ok(arr) = obj.extract::<PyReadonlyArray1<'py, T>>() {
        if arr.is_c_contiguous() && (arr.data() as usize).is_multiple_of(std::mem::align_of::<T>()) {
            if let Ok(slice) = arr.as_slice() {
                return copy_slice_fallible(slice, what);
            }
        }
    }
    let Ok(untyped) = obj.cast::<PyUntypedArray>() else {
        return Err(PyTypeError::new_err(format!("{what} must be a 1D numpy {dtype_name} array")));
    };
    let dt: String = untyped.dtype().getattr("name")?.extract()?;
    if dt != dtype_name {
        return Err(PyTypeError::new_err(format!("{what} must have dtype {dtype_name}, got {dt}")));
    }
    let ndim = untyped.ndim();
    if ndim != 1 {
        return Err(PyTypeError::new_err(format!("{what} must be a 1D numpy {dtype_name} array, got {ndim}D")));
    }
    let np = py.import("numpy")?;
    let target_dt = np.getattr(dtype_name)?;
    let req = np.call_method1("require", (obj, target_dt, ("C", "A", "E")))?;
    let arr: PyReadonlyArray1<'py, T> = req.extract()?;
    let slice = arr
        .as_slice()
        .map_err(|_| PyValueError::new_err(format!("{what} could not be materialized as C-contiguous {dtype_name}")))?;
    copy_slice_fallible(slice, what)
}

fn id_of(id: i64) -> PyResult<u64> {
    u64::try_from(id).map_err(|_| PyValueError::new_err("ids must be non-negative"))
}

fn extract_ids_u64_named(py: Python<'_>, ids: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<u64>> {
    let raw = extract_c_1d::<i64>(py, ids, "int64", name)?;
    let mut out = Vec::new();
    out.try_reserve_exact(raw.len())
        .map_err(|_| PyValueError::new_err(format!("{name} allocation too large")))?;
    for id in raw {
        out.push(id_of(id)?);
    }
    Ok(out)
}

/// Validate a 1D `int64` NumPy array's C-level dtype, `ndim == 1`, and expected length BEFORE materializing it.
fn precheck_1d_i64_len(obj: &Bound<'_, PyAny>, expected_len: usize, name: &str) -> PyResult<()> {
    let Ok(untyped) = obj.cast::<PyUntypedArray>() else {
        return Err(PyTypeError::new_err(format!("{name} must be a 1D numpy int64 array")));
    };
    let dt: String = untyped.dtype().getattr("name")?.extract()?;
    if dt != "int64" {
        return Err(PyTypeError::new_err(format!("{name} must have dtype int64, got {dt}")));
    }
    let ndim = untyped.ndim();
    if ndim != 1 {
        return Err(PyTypeError::new_err(format!("{name} must be a 1D numpy int64 array, got {ndim}D")));
    }
    let len = untyped.shape()[0];
    if len != expected_len {
        return Err(PyValueError::new_err(format!("{name} has {len} entries; x has {expected_len} rows")));
    }
    Ok(())
}

fn extract_ids_u64(py: Python<'_>, ids: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    extract_ids_u64_named(py, ids, "ids")
}

/// Extract an ID allowlist from a 1D numpy `int64` array or a Python sequence/set of non-negative ints.
/// Strictly rejects strings, bytes, dicts, memoryviews, booleans, floats, 2D+ arrays, negative/out-of-range
/// integers, and guards against untrusted `__len__` hints.
fn extract_allow_u64(py: Python<'_>, allow: &Bound<'_, PyAny>) -> PyResult<Vec<u64>> {
    if let Ok(arr1) = allow.extract::<PyReadonlyArray1<'_, i64>>() {
        if arr1.is_c_contiguous() && (arr1.data() as usize).is_multiple_of(std::mem::align_of::<i64>()) {
            if let Ok(slice) = arr1.as_slice() {
                let mut out = Vec::new();
                out.try_reserve_exact(slice.len())
                    .map_err(|_| PyValueError::new_err("allow allocation too large"))?;
                for &id in slice {
                    out.push(id_of(id)?);
                }
                return Ok(out);
            }
        }
        return extract_ids_u64_named(py, allow, "allow");
    }
    let np = py.import("numpy")?;
    let ndarray = np.getattr("ndarray")?;
    if allow.is_instance(&ndarray)? {
        return extract_ids_u64_named(py, allow, "allow");
    }
    if allow.is_instance_of::<pyo3::types::PyString>()
        || allow.is_instance_of::<pyo3::types::PyBytes>()
        || allow.is_instance_of::<pyo3::types::PyByteArray>()
        || allow.is_instance_of::<pyo3::types::PyDict>()
    {
        return Err(PyTypeError::new_err("allow must be a 1D int64 numpy array or sequence/set of ints"));
    }
    let builtins = py.import("builtins")?;
    let memview = builtins.getattr("memoryview")?;
    if allow.is_instance(&memview)? {
        return Err(PyTypeError::new_err("allow must be a 1D int64 numpy array or sequence/set of ints"));
    }
    const MAX_ALLOW_ITER: usize = 64_000_000;
    let range_ty = builtins.getattr("range")?;
    if allow.is_instance(&range_ty)? {
        if let Ok(rlen) = allow.len() {
            if rlen > MAX_ALLOW_ITER {
                return Err(PyValueError::new_err(format!(
                    "allow range length ({rlen}) exceeds maximum supported length ({MAX_ALLOW_ITER})"
                )));
            }
        }
    }
    // Accept plain Python iterables (list, tuple, set, frozenset, range) of exact `int` (not `bool`).
    // Use bounded, fallible reservations so malicious `__len__` hints or huge/infinite iterables raise ValueError instead of aborting.
    let iter = allow.try_iter().map_err(|_| PyTypeError::new_err("allow must be a 1D int64 numpy array or sequence/set of ints"))?;
    let mut out = Vec::new();
    let hint = allow.len().unwrap_or(0).min(1 << 16);
    out.try_reserve(hint).map_err(|_| PyValueError::new_err("allow allocation too large"))?;
    for item in iter {
        if out.len() >= MAX_ALLOW_ITER {
            return Err(PyValueError::new_err(format!(
                "allow iterable exceeds maximum supported length ({MAX_ALLOW_ITER})"
            )));
        }
        let item = item?;
        if item.is_instance_of::<pyo3::types::PyBool>() {
            return Err(PyTypeError::new_err("allow entries must be ints, not bool"));
        }
        let v: i64 = item
            .extract()
            .map_err(|_| PyValueError::new_err("allow entries must be integers in 0..=i64::MAX"))?;
        if out.len() == out.capacity() {
            let grow = out.len().clamp(64, 1 << 20);
            out.try_reserve(grow).map_err(|_| PyValueError::new_err("allow allocation too large"))?;
        }
        out.push(id_of(v)?);
    }
    Ok(out)
}

#[cfg(feature = "research")]
mod research {
    use super::*;
    use ::vindex::__internal::{Codes, Prepared};

    /// Search a supplied graph with full vectors and a fixed list size (validation helper).
    #[pyfunction]
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    pub fn debug_search_graph<'py>(
        py: Python<'py>,
        metric: &str,
        x: &Bound<'py, PyAny>,
        nbrs: &Bound<'py, PyAny>,
        deg: &Bound<'py, PyAny>,
        entry: u32,
        q: &Bound<'py, PyAny>,
        list_size: usize,
        k: usize,
    ) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<u64>>)> {
        let m = metric_of(metric)?;
        if k == 0 {
            return Err(PyValueError::new_err("k must be at least 1"));
        }
        let (n, d, xv) = extract_c_2d::<f32>(py, x, "float32", "x")?;
        let (nr, slots, nbrsv) = extract_c_2d::<u32>(py, nbrs, "uint32", "nbrs")?;
        let degv = extract_c_1d::<u32>(py, deg, "uint32", "deg")?;
        let (nq, qd, qv) = extract_c_2d::<f32>(py, q, "float32", "q")?;
        if n == 0 || d == 0 || nr != n || degv.len() != n || qd != d {
            return Err(PyValueError::new_err("x, nbrs, deg and q do not fit together"));
        }
        if (entry as usize) >= n
            || degv.iter().any(|&g| g as usize > slots)
            || nbrsv.iter().any(|&v| v as usize >= n)
        {
            return Err(PyValueError::new_err("entry, deg, or nbrs contains an out-of-range index"));
        }
        let (ids, dists, checks) = py.detach(|| {
            ::vindex::__internal::debug::search_full_fixed(&xv, d, nbrsv, degv, slots, m, entry, &qv, list_size, k)
        });
        Ok((
            Array2::from_shape_vec((nq, k), ids).expect("shape").into_pyarray(py),
            Array2::from_shape_vec((nq, k), dists).expect("shape").into_pyarray(py),
            checks.into_pyarray(py),
        ))
    }

    /// Pairwise distances from every row of `q` to every row of `x` (validation helper).
    #[pyfunction]
    pub fn debug_distances<'py>(
        py: Python<'py>,
        metric: &str,
        q: &Bound<'py, PyAny>,
        x: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let m = metric_of(metric)?;
        let (nq, qd, qv) = extract_c_2d::<f32>(py, q, "float32", "q")?;
        let (nx, xd, xv) = extract_c_2d::<f32>(py, x, "float32", "x")?;
        if qd != xd {
            return Err(PyValueError::new_err("q and x need the same number of columns"));
        }
        let mut out = Array2::<f32>::zeros((nq, nx));
        if qd > 0 {
            for i in 0..nq {
                let qs = &qv[i * qd..(i + 1) * qd];
                for j in 0..nx {
                    out[[i, j]] = m.distance(qs, &xv[j * xd..(j + 1) * xd]);
                }
            }
        }
        Ok(out.into_pyarray(py))
    }

    /// Train 8-bit codes on `x` and compute distances from `q` (validation helper).
    #[pyfunction]
    #[allow(clippy::type_complexity)]
    pub fn debug_codes<'py>(
        py: Python<'py>,
        metric: &str,
        x: &Bound<'py, PyAny>,
        q: &Bound<'py, PyAny>,
    ) -> PyResult<(
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray1<f32>>,
        Bound<'py, PyArray2<u8>>,
        Bound<'py, PyArray2<f32>>,
    )> {
        let m = metric_of(metric)?;
        let (nx, d, xv) = extract_c_2d::<f32>(py, x, "float32", "x")?;
        let (nq, qd, qv) = extract_c_2d::<f32>(py, q, "float32", "q")?;
        if d == 0 || qd != d {
            return Err(PyValueError::new_err("q and x need the same non-zero number of columns"));
        }
        let mut c = Codes::train(xv.chunks_exact(d), d, m, nx);
        for (i, r) in xv.chunks_exact(d).enumerate() {
            c.set(i, r);
        }
        let mut dist = Array2::<f32>::zeros((nq, nx));
        let mut p = Prepared::default();
        for (i, qr) in qv.chunks_exact(d).enumerate() {
            c.prepare(qr, &mut p);
            for j in 0..nx {
                dist[[i, j]] = c.distance(&p, j);
            }
        }
        let codes = Array2::from_shape_vec((nx, d), c.data.clone()).expect("shape");
        Ok((
            c.low.clone().into_pyarray(py),
            c.step.clone().into_pyarray(py),
            codes.into_pyarray(py),
            dist.into_pyarray(py),
        ))
    }
}

/// Active runtime SIMD kernel tier for this process (e.g. `"avx512vnni"`, `"avx2+fma"`, `"neon+i8mm+dotprod"`).
#[pyfunction]
fn simd_backend() -> &'static str {
    ::vindex::simd_backend()
}

#[pymodule]
#[pyo3(name = "_vindex")]
fn vindex_py(m: &Bound<'_, PyModule>) -> PyResult<()> {
    #[cfg(feature = "research")]
    {
        m.add_function(wrap_pyfunction!(research::debug_distances, m)?)?;
        m.add_function(wrap_pyfunction!(research::debug_codes, m)?)?;
        m.add_function(wrap_pyfunction!(research::debug_search_graph, m)?)?;
    }
    m.add_function(wrap_pyfunction!(simd_backend, m)?)?;
    m.add("MAX_CALIBRATED_K", ::vindex::MAX_CALIBRATED_K)?;
    m.add_class::<PyIndex>()?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

/// Embedded vector index safe to share across Python threads.
///
/// Searches and `save()` run concurrently under a shared read lock (with `save_lock`
/// serializing concurrent saves from the same `Index` handle); mutations (`build`, `add`,
/// `delete`, `update`, `adapt_queries`, `refresh_query_links`) take an exclusive write lock.
/// All locks are acquired only after releasing the GIL so Python and Rust locks cannot deadlock.
#[pyclass(name = "Index", frozen)]
struct PyIndex {
    dim: usize,
    inner: RwLock<::vindex::Index>,
    save_lock: Mutex<()>,
    pools: Mutex<HashMap<usize, Arc<ThreadPool>>>,
    /// Build progress handle kept outside the RwLock so it can be polled while `build` runs.
    progress: Arc<::vindex::Progress>,
}

fn spot_dict<'py>(py: Python<'py>, r: &::vindex::SpotReport) -> PyResult<Bound<'py, PyDict>> {
    let acc = PyDict::new(py);
    for e in &r.estimates {
        let g = PyDict::new(py);
        g.set_item("questions", e.questions)?;
        g.set_item("accuracy", e.accuracy)?;
        g.set_item("margin", e.margin)?;
        g.set_item("p10", e.p10)?;
        acc.set_item(&e.label, g)?;
    }
    let d = PyDict::new(py);
    d.set_item("accuracy", acc)?;
    d.set_item("pending", r.pending)?;
    d.set_item("dropped", r.dropped)?;
    d.set_item("checks", r.checks)?;
    d.set_item("search_checks", r.search_checks)?;
    d.set_item("share_of_search_checks", (r.search_checks > 0).then(|| r.checks as f64 / r.search_checks as f64))?;
    d.set_item("relearned", r.relearned)?;
    Ok(d)
}

fn tuning_dict<'py>(py: Python<'py>, t: &::vindex::Tuning) -> PyResult<Bound<'py, PyDict>> {
    let trials = PyList::empty(py);
    for tr in &t.trials {
        let d = PyDict::new(py);
        d.set_item("r", tr.r)?;
        d.set_item("alpha", tr.alpha)?;
        d.set_item("code_bits", tr.code_bits)?;
        d.set_item("rerank", tr.rerank)?;
        d.set_item("links", &tr.links)?;
        d.set_item("question_links", tr.question_links)?;
        d.set_item("searches_per_s", tr.searches_per_s)?;
        d.set_item("checks", tr.checks)?;
        d.set_item("bytes_per_item", tr.bytes_per_item)?;
        d.set_item("seconds", tr.seconds)?;
        trials.append(d)?;
    }
    let d = PyDict::new(py);
    d.set_item("trial_items", t.trial_items)?;
    d.set_item("timing_questions", t.timing_questions)?;
    d.set_item("target", t.target)?;
    d.set_item("trials", trials)?;
    d.set_item("chosen_r", t.chosen_r)?;
    d.set_item("chosen_alpha", t.chosen_alpha)?;
    d.set_item("chosen_code_bits", t.chosen_code_bits)?;
    d.set_item("chosen_rerank", t.chosen_rerank)?;
    d.set_item("chosen", t.chosen)?;
    d.set_item("seconds", t.seconds)?;
    Ok(d)
}

fn suggestions_list<'py>(
    py: Python<'py>,
    list: &[::vindex::Suggestion],
    trial: Option<&::vindex::Tuning>,
) -> PyResult<Bound<'py, PyList>> {
    let out = PyList::empty(py);
    for s in list {
        let d = PyDict::new(py);
        d.set_item("kind", s.kind)?;
        d.set_item("what", &s.what)?;
        d.set_item("why", &s.why)?;
        let st = PyDict::new(py);
        for (k, v) in &s.settings {
            st.set_item(k, v)?;
        }
        d.set_item("settings", st)?;
        d.set_item("use_checked_questions", s.use_checked_questions)?;
        d.set_item("now", s.now)?;
        d.set_item("after", s.after)?;
        if s.kind == "rebuild" {
            if let Some(t) = trial {
                d.set_item("trial", tuning_dict(py, t)?)?;
            }
        }
        out.append(d)?;
    }
    Ok(out)
}

fn broken() -> PyErr {
    PyRuntimeError::new_err("an earlier internal error left this index in an unknown state; load or build it again")
}

impl PyIndex {
    fn wrap(inner: ::vindex::Index) -> Self {
        PyIndex {
            dim: inner.dim(),
            progress: inner.progress(),
            inner: RwLock::new(inner),
            save_lock: Mutex::new(()),
            pools: Mutex::new(HashMap::new()),
        }
    }

    fn read(&self) -> PyResult<RwLockReadGuard<'_, ::vindex::Index>> {
        self.inner.read().map_err(|_| broken())
    }

    fn write(&self) -> PyResult<RwLockWriteGuard<'_, ::vindex::Index>> {
        self.inner.write().map_err(|_| broken())
    }

    fn pool(&self, threads: usize) -> PyResult<Arc<ThreadPool>> {
        if threads == 0 || threads > 1024 {
            return Err(PyValueError::new_err("threads must be in 1..=1024"));
        }
        let mut pools = self.pools.lock().map_err(|_| PyValueError::new_err("thread pool lock poisoned"))?;
        if let Some(p) = pools.get(&threads) {
            return Ok(p.clone());
        }
        let p = Arc::new(
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .map_err(|e| PyValueError::new_err(e.to_string()))?,
        );
        if pools.len() >= 8 {
            pools.clear();
        }
        pools.insert(threads, p.clone());
        Ok(p)
    }

    fn check_cols(&self, cols: usize, what: &str) -> PyResult<()> {
        if cols != self.dim {
            return Err(PyValueError::new_err(format!("{what} has {cols} columns; this index has {}", self.dim)));
        }
        Ok(())
    }

    fn extract_queries<'py>(&self, py: Python<'py>, q: &Bound<'py, PyAny>) -> PyResult<(bool, usize, Vec<f32>)> {
        if let Ok(arr2) = q.extract::<PyReadonlyArray2<'py, f32>>() {
            let shape = arr2.shape();
            let (rows, cols) = (shape[0], shape[1]);
            self.check_cols(cols, "q")?;
            if arr2.is_c_contiguous() && (arr2.data() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                if let Ok(slice) = arr2.as_slice() {
                    return Ok((false, rows, copy_slice_fallible(slice, "q")?));
                }
            }
        } else if let Ok(arr1) = q.extract::<PyReadonlyArray1<'py, f32>>() {
            let len = arr1.shape()[0];
            if len != self.dim {
                return Err(PyValueError::new_err(format!("q has {len} elements; this index has {}", self.dim)));
            }
            if arr1.is_c_contiguous() && (arr1.data() as usize).is_multiple_of(std::mem::align_of::<f32>()) {
                if let Ok(slice) = arr1.as_slice() {
                    return Ok((true, 1, copy_slice_fallible(slice, "q")?));
                }
            }
        }
        let Ok(untyped) = q.cast::<PyUntypedArray>() else {
            return Err(PyTypeError::new_err("q must be a 1D or 2D numpy float32 (or float16/bfloat16) array"));
        };
        let kind = classify_untyped_float(untyped, "q")?;
        let ndim = untyped.ndim();
        match ndim {
            2 => {
                let shape = untyped.shape();
                let (rows, cols) = (shape[0], shape[1]);
                self.check_cols(cols, "q")?;
                let data = materialize_f32_untyped(py, untyped, kind, 2, "q")?;
                Ok((false, rows, data))
            }
            1 => {
                let len = untyped.shape()[0];
                if len != self.dim {
                    return Err(PyValueError::new_err(format!("q has {len} elements; this index has {}", self.dim)));
                }
                let data = materialize_f32_untyped(py, untyped, kind, 1, "q")?;
                Ok((true, 1, data))
            }
            _ => Err(PyTypeError::new_err(format!(
                "q must be a 1D or 2D numpy float32 (or float16/bfloat16) array, got {ndim}D"
            ))),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_impl(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        ids: Option<&Bound<'_, PyAny>>,
        train_queries: Option<&Bound<'_, PyAny>>,
        threads: Option<usize>,
        order: Option<&Bound<'_, PyAny>>,
        train_questions: Option<&Bound<'_, PyAny>>,
        max_memory_bytes: Option<usize>,
    ) -> PyResult<()> {
        let train_q = match (train_queries, train_questions) {
            (Some(_), Some(_)) => return Err(PyValueError::new_err("pass train_queries or train_questions, not both")),
            (Some(q), None) | (None, Some(q)) => Some(q),
            (None, None) => None,
        };
        // Pre-validate C-level array shapes for `x`, `train_queries`, `ids`, and `order` BEFORE materializing any array.
        let Ok(x_u) = x.cast::<PyUntypedArray>() else {
            return Err(PyTypeError::new_err("x must be a 2D numpy float32 (or float16/bfloat16) array"));
        };
        let _ = classify_untyped_float(x_u, "x")?;
        if x_u.ndim() != 2 {
            return Err(PyTypeError::new_err(format!(
                "x must be a 2D numpy float32 (or float16/bfloat16) array, got {}D",
                x_u.ndim()
            )));
        }
        let x_shape = x_u.shape();
        let (n_pre, x_cols_pre) = (x_shape[0], x_shape[1]);
        self.check_cols(x_cols_pre, "x")?;
        let tq_floats = match train_q {
            Some(t) => {
                let Ok(t_u) = t.cast::<PyUntypedArray>() else {
                    return Err(PyTypeError::new_err(
                        "train_queries must be a 2D numpy float32 (or float16/bfloat16) array",
                    ));
                };
                let _ = classify_untyped_float(t_u, "train_queries")?;
                if t_u.ndim() != 2 {
                    return Err(PyTypeError::new_err(format!(
                        "train_queries must be a 2D numpy float32 (or float16/bfloat16) array, got {}D",
                        t_u.ndim()
                    )));
                }
                let ts = t_u.shape();
                self.check_cols(ts[1], "train_queries")?;
                ts[0]
                    .checked_mul(self.dim)
                    .ok_or_else(|| PyValueError::new_err("train_queries size overflows"))?
            }
            None => 0,
        };
        if let Some(a) = ids {
            precheck_1d_i64_len(a, n_pre, "ids")?;
        }
        if let Some(o) = order {
            precheck_1d_i64_len(o, n_pre, "order")?;
        }
        if let Some(budget) = max_memory_bytes {
            let eff_threads = match threads {
                Some(t) => {
                    if t == 0 || t > 1024 {
                        return Err(PyValueError::new_err("threads must be in 1..=1024"));
                    }
                    t
                }
                None => rayon::current_num_threads().max(1),
            };
            // Guard boundary conversion buffers (`train_queries` even when unused by settings) before materializing.
            let tq_bytes = tq_floats
                .checked_mul(4)
                .ok_or_else(|| PyValueError::new_err("train_queries size overflows"))?;
            if tq_bytes > budget {
                return Err(PyValueError::new_err(format!(
                    "train_queries buffer requires {tq_bytes} bytes, exceeding max_memory_bytes ({budget})"
                )));
            }
            if n_pre > 0 {
                let (metric, settings) = py.detach(|| {
                    let g = self.read()?;
                    Ok::<_, PyErr>((g.metric(), g.settings().clone()))
                })?;
                let est = ::vindex::__internal::estimate_build_bytes(
                    n_pre,
                    self.dim,
                    metric,
                    &settings,
                    tq_floats,
                    eff_threads,
                )
                .map_err(to_py)?;
                if est > budget {
                    return Err(PyValueError::new_err(format!(
                        "build requires ~{est} bytes, exceeding max_memory_bytes ({budget})"
                    )));
                }
            }
        }
        let (n, _x_cols, xv) = extract_f32_2d(py, x, Some(self.dim), false, "x")?;
        let tq = match train_q {
            Some(t) => {
                let (_, _, tv) = extract_f32_2d(py, t, Some(self.dim), false, "train_queries")?;
                Some(tv)
            }
            None => None,
        };
        let idv: Vec<u64> = match ids {
            Some(a) => extract_ids_u64_named(py, a, "ids")?,
            None => {
                let mut out = Vec::new();
                out.try_reserve_exact(n)
                    .map_err(|_| PyValueError::new_err("ids allocation too large"))?;
                out.extend(0..n as u64);
                out
            }
        };
        let ord: Option<Vec<u32>> = match order {
            Some(o) => {
                let raw = extract_c_1d::<i64>(py, o, "int64", "order")?;
                let mut out = Vec::new();
                out.try_reserve_exact(raw.len())
                    .map_err(|_| PyValueError::new_err("order allocation too large"))?;
                for v in raw {
                    out.push(u32::try_from(v).map_err(|_| PyValueError::new_err("order entries must fit in u32"))?);
                }
                Some(out)
            }
            None => None,
        };
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        let opts = ::vindex::BuildOptions { max_memory_bytes };
        py.detach(|| {
            let mut g = self.write()?;
            let inner: &mut ::vindex::Index = &mut g;
            match pool {
                Some(p) => p.install(|| inner.build_with_options(&xv, &idv, tq.as_deref(), ord.as_deref(), opts)),
                None => inner.build_with_options(&xv, &idv, tq.as_deref(), ord.as_deref(), opts),
            }
            .map_err(to_py)
        })
    }
}

#[pymethods]
impl PyIndex {
    #[new]
    #[pyo3(signature = (dim, metric="cos", **settings))]
    fn new(dim: usize, metric: &str, settings: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut s = ::vindex::Settings::default();
        if let Some(kw) = settings {
            for (k, v) in kw.iter() {
                let key: String = k.extract()?;
                let val = v.str()?.to_string();
                s.set(&key, &val).map_err(to_py)?;
            }
        }
        Ok(PyIndex::wrap(::vindex::Index::new(dim, metric_of(metric)?, s).map_err(to_py)?))
    }

    /// Build from `(n, dim)` `float32` (or `float16`/`bfloat16`, auto-converted to `float32`) vectors `x`.
    /// `ids` defaults to `0..n`. `train_queries` (alias: `train_questions`) is optional: when provided with
    /// `tune="auto"` (default), the index self-tunes automatically; when omitted, builds immediately for Day-0 search.
    /// Pass `max_memory_bytes` to enforce a peak RAM budget on index allocations (checked via C-level shapes before
    /// materializing inputs; note caller-owned Python arrays remain outside the index).
    #[pyo3(signature = (x, ids=None, train_queries=None, threads=None, order=None, *, train_questions=None, max_memory_bytes=None))]
    #[allow(clippy::too_many_arguments)]
    fn build(
        &self,
        py: Python<'_>,
        x: &Bound<'_, PyAny>,
        ids: Option<&Bound<'_, PyAny>>,
        train_queries: Option<&Bound<'_, PyAny>>,
        threads: Option<usize>,
        order: Option<&Bound<'_, PyAny>>,
        train_questions: Option<&Bound<'_, PyAny>>,
        max_memory_bytes: Option<usize>,
    ) -> PyResult<()> {
        let already_built = py.detach(|| self.read().map(|g| g.slots_used() > 0))?;
        if already_built {
            return Err(PyValueError::new_err("this index is already built; make a new one"));
        }
        let res = self.build_impl(py, x, ids, train_queries, threads, order, train_questions, max_memory_bytes);
        if res.is_err() {
            // Ensure a cancel arriving during Python validation/conversion on a failed attempt cannot poison the next build.
            self.progress.reset_cancel();
        }
        res
    }

    /// Request cooperative cancellation of an in-flight `build()` on this index.
    /// Safe to call from another Python thread while `build()` holds the write lock.
    fn cancel_build(&self) {
        self.progress.cancel();
    }

    /// Search for the `k` closest items. Accepts either a 2D `(nq, dim)` batch or a 1D `(dim,)` single query.
    /// When neither `list_size` nor `target` is given, uses `target=0.95` if calibrated and `k <= 100`, else `list_size=max(100, 2*k)`.
    /// Pass `allow` (1D `int64` array or iterable of IDs) for constrained allowlist filtering (incompatible with `target`).
    #[pyo3(signature = (q, k=10, list_size=None, target=None, threads=1, allow=None))]
    #[allow(clippy::too_many_arguments)]
    fn search<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'py, PyAny>,
        k: usize,
        list_size: Option<usize>,
        target: Option<f64>,
        threads: usize,
        allow: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        if threads == 0 || threads > 1024 {
            return Err(PyValueError::new_err("threads must be in 1..=1024"));
        }
        let allow_vec = match allow {
            Some(a) => {
                if target.is_some() {
                    return Err(PyValueError::new_err(
                        "filtered search (allow=...) does not support target=... because learned effort is calibrated on unfiltered queries; pass list_size=... or omit both",
                    ));
                }
                Some(extract_allow_u64(py, a)?)
            }
            None => None,
        };
        let explicit_effort = match (list_size, target) {
            (Some(l), None) => Some(::vindex::Effort::List(l)),
            (None, Some(t)) => Some(::vindex::Effort::Target(t)),
            (None, None) => None,
            _ => return Err(PyValueError::new_err("give list_size or target, not both")),
        };

        let (is_1d, nq, qv) = self.extract_queries(py, q)?;

        let pool = if threads > 1 && !is_1d { Some(self.pool(threads)?) } else { None };
        let out = py.detach(|| {
            let g = self.read()?;
            let inner: &::vindex::Index = &g;
            if let Some(ref av) = allow_vec {
                let l = list_size.unwrap_or_else(|| k.saturating_mul(2).max(100));
                let res = match pool {
                    Some(p) => p.install(|| inner.search_filtered(&qv, k, l, av)),
                    None => inner.search_filtered_here(&qv, k, l, av),
                }
                .map_err(to_py)?;
                return Ok(res.out);
            }
            let effort = explicit_effort.unwrap_or_else(|| {
                if inner.has_learned_effort() && k <= ::vindex::MAX_CALIBRATED_K {
                    ::vindex::Effort::Target(0.95)
                } else {
                    ::vindex::Effort::List(k.saturating_mul(2).max(100))
                }
            });
            match pool {
                Some(p) => p.install(|| inner.search(&qv, k, effort)),
                None => inner.search_here(&qv, k, effort),
            }
            .map_err(to_py)
        })?;

        if is_1d {
            let tup = (
                out.ids.into_pyarray(py),
                out.dists.into_pyarray(py),
                out.checks.first().copied().unwrap_or(0),
            );
            Ok(tup.into_pyobject(py)?.into_any().unbind())
        } else {
            let tup = (
                Array2::from_shape_vec((nq, k), out.ids).expect("shape").into_pyarray(py),
                Array2::from_shape_vec((nq, k), out.dists).expect("shape").into_pyarray(py),
                out.checks.into_pyarray(py),
            );
            Ok(tup.into_pyobject(py)?.into_any().unbind())
        }
    }

    /// Constrained allowlist search returning `(ids, dists, checks, info)` where `info` reports the chosen
    /// `strategy` (`"exact"` or `"graph_walk"`), `exact` (`bool`), `allowed_live`, and `selectivity`.
    #[pyo3(signature = (q, allow, k=10, list_size=None, threads=1))]
    fn search_filtered<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'py, PyAny>,
        allow: &Bound<'py, PyAny>,
        k: usize,
        list_size: Option<usize>,
        threads: usize,
    ) -> PyResult<Py<PyAny>> {
        if threads == 0 || threads > 1024 {
            return Err(PyValueError::new_err("threads must be in 1..=1024"));
        }
        let allow_vec = extract_allow_u64(py, allow)?;
        let (is_1d, nq, qv) = self.extract_queries(py, q)?;
        let l = list_size.unwrap_or_else(|| k.saturating_mul(2).max(100));
        let pool = if threads > 1 && !is_1d { Some(self.pool(threads)?) } else { None };
        let rep = py.detach(|| {
            let g = self.read()?;
            let inner: &::vindex::Index = &g;
            match pool {
                Some(p) => p.install(|| inner.search_filtered(&qv, k, l, &allow_vec)),
                None => inner.search_filtered_here(&qv, k, l, &allow_vec),
            }
            .map_err(to_py)
        })?;

        let info = PyDict::new(py);
        let strat = match rep.strategy {
            ::vindex::FilterStrategy::Exact => "exact",
            ::vindex::FilterStrategy::GraphWalk => "graph_walk",
        };
        info.set_item("strategy", strat)?;
        info.set_item("exact", rep.is_exact())?;
        info.set_item("allowed_live", rep.allowed_live)?;
        info.set_item("selectivity", rep.selectivity)?;
        info.set_item("rescued_queries", rep.rescued_queries)?;

        let out = rep.out;
        if is_1d {
            let tup = (
                out.ids.into_pyarray(py),
                out.dists.into_pyarray(py),
                out.checks.first().copied().unwrap_or(0),
                info,
            );
            Ok(tup.into_pyobject(py)?.into_any().unbind())
        } else {
            let tup = (
                Array2::from_shape_vec((nq, k), out.ids).expect("shape").into_pyarray(py),
                Array2::from_shape_vec((nq, k), out.dists).expect("shape").into_pyarray(py),
                out.checks.into_pyarray(py),
                info,
            );
            Ok(tup.into_pyobject(py)?.into_any().unbind())
        }
    }

    /// Adapt an already-built index to real query traffic without rebuilding the base graph:
    /// detects OOD shift, wires query-guided and popular-node hub links when warranted,
    /// and calibrates the per-query effort table on a disjoint slice of `queries`.
    #[pyo3(signature = (queries, threads=None))]
    fn adapt_queries<'py>(
        &self,
        py: Python<'py>,
        queries: &Bound<'py, PyAny>,
        threads: Option<usize>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (_, _, qv) = extract_f32_2d(py, queries, Some(self.dim), false, "queries")?;
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        let rep = py.detach(|| {
            let mut g = self.write()?;
            let inner: &mut ::vindex::Index = &mut g;
            match pool {
                Some(p) => p.install(|| inner.adapt_queries(&qv)),
                None => inner.adapt_queries(&qv),
            }
            .map_err(to_py)
        })?;
        let d = PyDict::new(py);
        d.set_item("ood_ratio", rep.ood_ratio)?;
        d.set_item("question_links", rep.question_links)?;
        d.set_item("question_link_items", rep.question_link_items)?;
        d.set_item("popular_items", rep.popular_items)?;
        d.set_item("effort_questions", rep.effort_questions)?;
        Ok(d)
    }

    /// Explicitly refresh query-guided links from stored training queries.
    #[pyo3(signature = (threads=None))]
    fn refresh_query_links(&self, py: Python<'_>, threads: Option<usize>) -> PyResult<u64> {
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        py.detach(|| {
            let mut g = self.write()?;
            let inner: &mut ::vindex::Index = &mut g;
            match pool {
                Some(p) => p.install(|| inner.refresh_query_links()),
                None => inner.refresh_query_links(),
            }
            .map_err(to_py)
        })
    }

    /// Group items into buckets for experimental bucket search (`research` feature only).
    #[cfg(feature = "research")]
    #[pyo3(signature = (per_bucket=300, eta=None, threads=None, rounds=10, per_centre=64))]
    fn build_buckets(
        &self,
        py: Python<'_>,
        per_bucket: usize,
        eta: Option<f32>,
        threads: Option<usize>,
        rounds: usize,
        per_centre: usize,
    ) -> PyResult<()> {
        let eta = eta.unwrap_or_else(|| ::vindex::__internal::buckets::default_eta(self.dim));
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        py.detach(|| {
            let mut g = self.write()?;
            let inner: &mut ::vindex::Index = &mut g;
            match pool {
                Some(p) => p.install(|| inner.build_buckets_with(per_bucket, eta, rounds, per_centre)),
                None => inner.build_buckets_with(per_bucket, eta, rounds, per_centre),
            }
            .map_err(to_py)
        })
    }

    /// Search with experimental buckets (`research` feature only).
    #[cfg(feature = "research")]
    #[pyo3(signature = (q, k=10, n_probe=8, pool=100, threads=1))]
    #[allow(clippy::type_complexity)]
    fn search_buckets<'py>(
        &self,
        py: Python<'py>,
        q: &Bound<'py, PyAny>,
        k: usize,
        n_probe: usize,
        pool: usize,
        threads: usize,
    ) -> PyResult<(Bound<'py, PyArray2<i64>>, Bound<'py, PyArray2<f32>>, Bound<'py, PyArray1<u64>>)> {
        if threads == 0 || threads > 1024 {
            return Err(PyValueError::new_err("threads must be in 1..=1024"));
        }
        let (nq, cols, qv) = extract_c_2d::<f32>(py, q, "float32", "q")?;
        self.check_cols(cols, "q")?;
        let pool_t = if threads > 1 { Some(self.pool(threads)?) } else { None };
        let out = py.detach(|| {
            let g = self.read()?;
            let inner: &::vindex::Index = &g;
            match pool_t {
                Some(p) => p.install(|| inner.search_buckets(&qv, k, n_probe, pool, true)),
                None => inner.search_buckets(&qv, k, n_probe, pool, false),
            }
            .map_err(to_py)
        })?;
        Ok((
            Array2::from_shape_vec((nq, k), out.ids).expect("shape").into_pyarray(py),
            Array2::from_shape_vec((nq, k), out.dists).expect("shape").into_pyarray(py),
            out.checks.into_pyarray(py),
        ))
    }

    /// Save to a folder (created if needed) as an atomic snapshot under the shared read lock.
    /// Acquires `save_lock` before `read()` so concurrent `save()` calls on this handle serialize cleanly
    /// while read-only searches can proceed concurrently and mutations wait for the snapshot to finish.
    fn save(&self, py: Python<'_>, path: std::path::PathBuf) -> PyResult<()> {
        py.detach(|| {
            let _sl = self.save_lock.lock().unwrap_or_else(|e| e.into_inner());
            self.read()?.save(&path).map_err(to_py)
        })
    }

    /// Load a saved index folder. `vectors="ram"` (default) supports search + mutation; `vectors="ssd"` maps
    /// full vectors read-only (`numbers` is accepted as an alias for `vectors`). Pass `max_memory_bytes` to
    /// enforce a peak RAM cap when loading untrusted folders.
    #[staticmethod]
    #[pyo3(signature = (path, vectors=None, *, numbers=None, max_memory_bytes=None))]
    fn load(
        py: Python<'_>,
        path: std::path::PathBuf,
        vectors: Option<&str>,
        numbers: Option<&str>,
        max_memory_bytes: Option<usize>,
    ) -> PyResult<Self> {
        let storage = match (vectors, numbers) {
            (Some(_), Some(_)) => return Err(PyValueError::new_err("pass vectors or numbers, not both")),
            (Some(v), None) | (None, Some(v)) => v,
            (None, None) => "ram",
        };
        let mode = match storage {
            "ram" => ::vindex::Numbers::Ram,
            "ssd" => ::vindex::Numbers::Ssd,
            _ => return Err(PyValueError::new_err("vectors must be \"ram\" or \"ssd\"")),
        };
        let opts = ::vindex::LoadOptions { max_memory_bytes };
        let inner = py.detach(|| ::vindex::Index::load_with_options(&path, mode, opts)).map_err(to_py)?;
        Ok(PyIndex::wrap(inner))
    }

    /// Number of live items in the index (`len(idx)`).
    fn __len__(&self) -> PyResult<usize> {
        Ok(self.read()?.len())
    }

    /// Concise string representation (`repr(idx)`).
    fn __repr__(&self) -> PyResult<String> {
        let g = self.read()?;
        Ok(format!(
            "Index(dim={}, metric={:?}, len={}, calibrated={})",
            g.dim(),
            g.metric().name(),
            g.len(),
            g.has_learned_effort()
        ))
    }

    /// Vector dimensionality.
    #[getter]
    fn dim(&self) -> usize {
        self.dim
    }

    /// Distance metric name (`"cos"`, `"ip"`, or `"l2"`).
    #[getter]
    fn metric(&self) -> PyResult<&'static str> {
        Ok(self.read()?.metric().name())
    }

    /// Whether a calibrated effort table is available for `target=...` searches.
    fn has_learned_effort(&self) -> PyResult<bool> {
        Ok(self.read()?.has_learned_effort())
    }

    /// Active settings as a dictionary (all fields of `vindex::Settings`).
    fn settings<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        use ::vindex::{BuildSpaceKind, Repair, Switch, Tune};
        let g = self.read()?;
        let s = g.settings();
        let sw = |v: Switch| match v {
            Switch::Auto => "auto",
            Switch::On => "on",
            Switch::Off => "off",
        };
        let d = PyDict::new(py);
        d.set_item("r", s.r)?;
        d.set_item("l_build", s.l_build)?;
        d.set_item("alpha", s.alpha)?;
        d.set_item("degree_slack", s.degree_slack)?;
        d.set_item(
            "build_space",
            match s.build_space {
                BuildSpaceKind::Auto => "auto",
                BuildSpaceKind::Same => "same",
                BuildSpaceKind::Flipped => "flipped",
            },
        )?;
        d.set_item("seed", s.seed)?;
        d.set_item("max_batch_frac", s.max_batch_frac)?;
        d.set_item("code_bits", s.code_bits)?;
        d.set_item("question_bits", s.question_bits)?;
        d.set_item("rerank", s.rerank)?;
        d.set_item("question_links", sw(s.question_links))?;
        d.set_item("popular_links", sw(s.popular_links))?;
        d.set_item("ood_ratio", s.ood_ratio)?;
        d.set_item("q_topk", s.q_topk)?;
        d.set_item("q_links_max", s.q_links_max)?;
        d.set_item("q_rounds", s.q_rounds)?;
        d.set_item("learned_effort", s.learned_effort)?;
        d.set_item("effort_questions", s.effort_questions)?;
        d.set_item("effort_apart", s.effort_apart)?;
        d.set_item("n_replace", s.n_replace)?;
        d.set_item(
            "repair",
            match s.repair {
                Repair::Append => "append",
                Repair::Prune => "prune",
                Repair::Occlude => "occlude",
            },
        )?;
        d.set_item("qlinks_refresh_every", s.qlinks_refresh_every)?;
        d.set_item("cleanup_batch", s.cleanup_batch)?;
        d.set_item("spare", s.spare)?;
        d.set_item("renumber", s.renumber)?;
        d.set_item("track_usage", s.track_usage)?;
        d.set_item("audit_budget", s.audit_budget)?;
        d.set_item("relearn_every", s.relearn_every)?;
        d.set_item(
            "tune",
            match s.tune {
                Tune::Auto => "auto",
                Tune::Off => "off",
            },
        )?;
        d.set_item("tune_target", s.tune_target)?;
        d.set_item("max_bytes_per_item", s.max_bytes_per_item)?;
        Ok(d)
    }

    /// Add one item (its id must be new and non-negative).
    fn add(&self, py: Python<'_>, id: i64, x: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = extract_f32_1d(py, x, Some(self.dim), "x")?;
        let id = id_of(id)?;
        py.detach(|| self.write()?.add(id, &v).map_err(to_py))
    }

    /// Delete one item; its neighbours are repaired immediately.
    fn delete(&self, py: Python<'_>, id: i64) -> PyResult<()> {
        let id = id_of(id)?;
        py.detach(|| self.write()?.delete(id).map_err(to_py))
    }

    /// Replace one item's vector (same id).
    fn update(&self, py: Python<'_>, id: i64, x: &Bound<'_, PyAny>) -> PyResult<()> {
        let v = extract_f32_1d(py, x, Some(self.dim), "x")?;
        let id = id_of(id)?;
        py.detach(|| self.write()?.update(id, &v).map_err(to_py))
    }

    /// Add a batch of new items in parallel under a single write lock.
    /// Validates all IDs and vectors up front so invalid input leaves the index unchanged.
    #[pyo3(signature = (ids, x, threads=None))]
    fn add_batch(&self, py: Python<'_>, ids: &Bound<'_, PyAny>, x: &Bound<'_, PyAny>, threads: Option<usize>) -> PyResult<()> {
        let id_vec = extract_ids_u64(py, ids)?;
        let (rows, _cols, xv) = extract_f32_2d(py, x, Some(self.dim), true, "x")?;
        if rows != id_vec.len() {
            return Err(PyValueError::new_err(format!("ids has {} entries; x has {} rows", id_vec.len(), rows)));
        }
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        py.detach(|| {
            let mut g = self.write()?;
            let inner: &mut ::vindex::Index = &mut g;
            match pool {
                Some(p) => p.install(|| inner.add_batch(&id_vec, &xv)),
                None => inner.add_batch(&id_vec, &xv),
            }
            .map_err(to_py)
        })
    }

    /// Delete a batch of existing items under a single write lock with immediate neighbor repair.
    fn delete_batch(&self, py: Python<'_>, ids: &Bound<'_, PyAny>) -> PyResult<()> {
        let id_vec = extract_ids_u64(py, ids)?;
        py.detach(|| self.write()?.delete_batch(&id_vec).map_err(to_py))
    }

    /// Insert new items and replace existing items in one validated parallel batch under a single write lock.
    #[pyo3(signature = (ids, x, threads=None))]
    fn upsert_batch(&self, py: Python<'_>, ids: &Bound<'_, PyAny>, x: &Bound<'_, PyAny>, threads: Option<usize>) -> PyResult<()> {
        let id_vec = extract_ids_u64(py, ids)?;
        let (rows, _cols, xv) = extract_f32_2d(py, x, Some(self.dim), true, "x")?;
        if rows != id_vec.len() {
            return Err(PyValueError::new_err(format!("ids has {} entries; x has {} rows", id_vec.len(), rows)));
        }
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        py.detach(|| {
            let mut g = self.write()?;
            let inner: &mut ::vindex::Index = &mut g;
            match pool {
                Some(p) => p.install(|| inner.upsert_batch(&id_vec, &xv)),
                None => inner.upsert_batch(&id_vec, &xv),
            }
            .map_err(to_py)
        })
    }

    /// Reclaim tombstone slots, strip dead links, renumber in BFS order, shrink memory, and recalibrate effort.
    #[pyo3(signature = (threads=None))]
    fn compact<'py>(&self, py: Python<'py>, threads: Option<usize>) -> PyResult<Bound<'py, PyDict>> {
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        let rep = py.detach(|| {
            let mut g = self.write()?;
            let inner: &mut ::vindex::Index = &mut g;
            match pool {
                Some(p) => p.install(|| inner.compact()),
                None => inner.compact(),
            }
            .map_err(to_py)
        })?;
        let d = PyDict::new(py);
        d.set_item("live_items", rep.live_items)?;
        d.set_item("reclaimed_slots", rep.reclaimed_slots)?;
        d.set_item("old_capacity", rep.old_capacity)?;
        d.set_item("new_capacity", rep.new_capacity)?;
        d.set_item("unreachable", rep.unreachable)?;
        d.set_item("effort_relearned", rep.effort_relearned)?;
        Ok(d)
    }

    /// Calibrate the effort table from training queries on the current live items.
    #[pyo3(signature = (train_queries=None, *, train_questions=None, threads=None))]
    fn learn_effort(
        &self,
        py: Python<'_>,
        train_queries: Option<&Bound<'_, PyAny>>,
        train_questions: Option<&Bound<'_, PyAny>>,
        threads: Option<usize>,
    ) -> PyResult<()> {
        let raw = match (train_queries, train_questions) {
            (Some(_), Some(_)) => return Err(PyValueError::new_err("pass train_queries or train_questions, not both")),
            (Some(q), None) | (None, Some(q)) => q,
            (None, None) => return Err(PyValueError::new_err("train_queries is required")),
        };
        let (_, _, tq) = extract_f32_2d(py, raw, Some(self.dim), false, "train_queries")?;
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        py.detach(|| {
            let g = self.read()?;
            let run = || g.learn_effort(&tq).map_err(to_py);
            match pool {
                Some(p) => p.install(run),
                None => run(),
            }
        })
    }

    /// List size per hardness bin (hardest first) and bin cut points for a target recall at `k` (`1..=100`).
    #[pyo3(signature = (target, k=10))]
    fn effort_table(&self, py: Python<'_>, target: f64, k: usize) -> PyResult<(Vec<usize>, Vec<f32>)> {
        py.detach(|| self.read()?.effort_table_for_k(target, k).map_err(to_py))
    }

    /// Current build progress (`phase`, `step`, `done`, `total`). Safe to poll while `build` runs.
    fn build_progress<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let p = self.progress.now();
        let d = PyDict::new(py);
        d.set_item("phase", p.phase)?;
        d.set_item("step", p.step)?;
        d.set_item("done", p.done)?;
        d.set_item("total", p.total)?;
        Ok(d)
    }

    /// Resident bytes kept in memory by component, plus full-vector bytes mapped from SSD in SSD mode.
    fn memory<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let m = py.detach(|| self.read().map(|g| g.memory()))?;
        let d = PyDict::new(py);
        d.set_item("items", m.items)?;
        d.set_item("links_bytes", m.links)?;
        d.set_item("numbers_bytes", m.numbers)?;
        d.set_item("other_bytes", m.other)?;
        d.set_item("total_bytes", m.total)?;
        d.set_item("full_numbers_on_ssd_bytes", m.full_numbers_on_ssd)?;
        Ok(d)
    }

    /// Graph and index health statistics.
    fn stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (s, changes, slots_used) = py.detach(|| self.read().map(|g| (g.stats(), g.changes(), g.slots_used())))?;
        let d = PyDict::new(py);
        d.set_item("items", s.items)?;
        d.set_item("start", s.start)?;
        d.set_item("build_checks", s.build_checks)?;
        d.set_item("change_checks", s.change_checks)?;
        d.set_item("mean_links", s.mean_links)?;
        d.set_item("no_links_in", s.no_links_in)?;
        d.set_item("unreachable", s.unreachable)?;
        d.set_item("build_space", s.build_space)?;
        d.set_item("ood_ratio", s.ood_ratio)?;
        d.set_item("question_links", s.question_links)?;
        d.set_item("question_link_items", s.question_link_items)?;
        d.set_item("popular_items", s.popular_items)?;
        d.set_item("extra_links", s.extra_links)?;
        d.set_item("changes", changes)?;
        d.set_item("slots_used", slots_used)?;
        let tombstone_frac = if s.items == 0 {
            if slots_used <= 1 {
                0.0
            } else {
                (slots_used - 1) as f64 / slots_used as f64
            }
        } else if slots_used > 0 {
            slots_used.saturating_sub(s.items) as f64 / slots_used as f64
        } else {
            0.0
        };
        d.set_item("tombstone_frac", tombstone_frac)?;
        Ok(d)
    }

    /// Live search telemetry: counts, latency percentiles, hardness distribution, drift, and spot-check status.
    fn usage<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (r, bins, ood, spot) =
            py.detach(|| self.read().map(|g| (g.usage_report(), g.usage().bins, g.ood_ratio(), g.spot_report())))?;
        let d = PyDict::new(py);
        d.set_item("calls", r.calls)?;
        d.set_item("questions", r.questions)?;
        d.set_item("checks", r.checks)?;
        d.set_item("rechecks", r.rechecks)?;
        d.set_item("checks_per_question", r.checks_per_question)?;
        d.set_item("rechecks_per_question", r.rechecks_per_question)?;
        d.set_item("seconds", r.seconds)?;
        d.set_item("typical_ms", r.typical_ms)?;
        d.set_item("slow_ms", r.slow_ms)?;
        d.set_item("learned_questions", r.learned_questions)?;
        d.set_item("fixed_questions", r.fixed_questions)?;
        d.set_item("hardness", r.hardness)?;
        d.set_item("hardness_counts", bins.to_vec())?;
        d.set_item("hard_share", r.hard_share)?;
        d.set_item("bin_drift", r.bin_drift)?;
        d.set_item("unlike_items", r.unlike_items)?;
        d.set_item("unlike_items_at_build", ood)?;
        d.set_item("spot_checks", spot_dict(py, &spot)?)?;
        Ok(d)
    }

    /// Grade queued spot-checked queries against exact brute-force search and return recall estimates.
    #[pyo3(signature = (threads=None))]
    fn audit<'py>(&self, py: Python<'py>, threads: Option<usize>) -> PyResult<Bound<'py, PyDict>> {
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        let r = py.detach(|| {
            let g = self.read()?;
            let inner: &::vindex::Index = &g;
            Ok::<_, PyErr>(match pool {
                Some(p) => p.install(|| inner.audit()),
                None => inner.audit(),
            })
        })?;
        spot_dict(py, &r)
    }

    /// Relearn the effort table from checked queries (at least 500); returns count used or None.
    #[pyo3(signature = (threads=None))]
    fn relearn_effort(&self, py: Python<'_>, threads: Option<usize>) -> PyResult<Option<usize>> {
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        py.detach(|| {
            let g = self.read()?;
            let inner: &::vindex::Index = &g;
            Ok(match pool {
                Some(p) => p.install(|| inner.relearn_effort()),
                None => inner.relearn_effort(),
            })
        })
    }

    /// Build-time tuning report, or None if `tune="off"`.
    fn tuning<'py>(&self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyDict>>> {
        let t = py.detach(|| self.read().map(|g| g.tuning().cloned()))?;
        t.map(|t| tuning_dict(py, &t)).transpose()
    }

    /// Fast O(1) health diagnostics (tombstones, OOD shift, below-target recall). Safe in production.
    fn diagnostics<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let list = py.detach(|| self.read().map(|g| g.diagnostics()))?;
        suggestions_list(py, &list, None)
    }

    /// Offline rebuild advisor: runs `diagnostics()` plus an expensive multi-trial settings search.
    #[pyo3(signature = (threads=None))]
    fn suggest<'py>(&self, py: Python<'py>, threads: Option<usize>) -> PyResult<Bound<'py, PyList>> {
        let pool = match threads {
            Some(t) => Some(self.pool(t)?),
            None => None,
        };
        let (list, trial) = py.detach(|| {
            let g = self.read()?;
            let inner: &::vindex::Index = &g;
            Ok::<_, PyErr>(match pool {
                Some(p) => p.install(|| inner.suggest()),
                None => inner.suggest(),
            })
        })?;
        suggestions_list(py, &list, trial.as_ref())
    }

    /// The most recently spot-checked queries (up to 2,000), one row each, for `adapt_queries()` or rebuilding.
    fn checked_queries<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        let (rows, flat) = py.detach(|| {
            self.read().map(|g| {
                let c = g.checked_queries();
                (c.len(), c.iter().flat_map(|x| x.q.iter().copied()).collect::<Vec<f32>>())
            })
        })?;
        Ok(Array2::from_shape_vec((rows, self.dim), flat).expect("shape").into_pyarray(py))
    }

    /// Alias of `checked_queries()` kept for backward compatibility.
    fn checked_questions<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyArray2<f32>>> {
        self.checked_queries(py)
    }

    /// Reset usage counters and spot-check tallies (checked queries in the window are kept).
    fn reset_usage(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.read().map(|g| g.reset_usage()))
    }
}
