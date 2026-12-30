//! Safe C ABI (v1.0, 100% backward-compatible with v0.1) for `native-hsl`.
//!
//! Every exported entry point:
//! - validates null pointers, negative/zero dimensions, index bounds, and NaN/Inf inputs,
//! - wraps its body in `std::panic::catch_unwind` so no Rust panic crosses the FFI boundary,
//! - records human-readable thread-local diagnostics retrievable via `native_hsl_last_error_message()`,
//! - returns standardized status codes:
//!   - `0`   (`NATIVE_HSL_OK`): success
//!   - `-1`  (`NATIVE_HSL_ERR_INVALID_ARGS`): invalid arguments, null pointer, or non-finite input
//!   - `-2`  (`NATIVE_HSL_ERR_SINGULAR`): singular matrix (zero pivot encountered)
//!   - `-3`  (`NATIVE_HSL_ERR_NUMERIC`): numerical or internal solver failure
//!   - `-4`  (`NATIVE_HSL_ERR_PATTERN_MISMATCH`): sparsity pattern differs from cached analysis
//!   - `-5`  (`NATIVE_HSL_ERR_OOM`): memory allocation failed
//!   - `-99` (`NATIVE_HSL_ERR_PANIC`): caught Rust panic

#![allow(clippy::not_unsafe_ptr_arg_deref)]

mod z;
pub use z::*;

use std::cell::RefCell;
use std::ffi::{CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::RwLock;
use std::time::Instant;

use crate::kernel::{SimdLevel, active_simd_level};
use crate::{
    FactorStats, NativeHslSolver, OrderingStrategy, PivotStrategy, PrecisionMode, SolveWorkspace,
    SolverError, SolverOptions, SymCscMatrix,
};

pub const NATIVE_HSL_OK: i32 = 0;
pub const NATIVE_HSL_ERR_INVALID_ARGS: i32 = -1;
pub const NATIVE_HSL_ERR_SINGULAR: i32 = -2;
pub const NATIVE_HSL_ERR_NUMERIC: i32 = -3;
pub const NATIVE_HSL_ERR_PATTERN_MISMATCH: i32 = -4;
pub const NATIVE_HSL_ERR_OOM: i32 = -5;
pub const NATIVE_HSL_ERR_PANIC: i32 = -99;

pub const NATIVE_HSL_ORDERING_AUTO: i32 = 0;
pub const NATIVE_HSL_ORDERING_AMD: i32 = 1;
pub const NATIVE_HSL_ORDERING_ND: i32 = 2;
pub const NATIVE_HSL_ORDERING_NATURAL: i32 = 3;
pub const NATIVE_HSL_ORDERING_AMF: i32 = 4;

pub const NATIVE_HSL_PIVOT_APTP: i32 = 0;
pub const NATIVE_HSL_PIVOT_BK: i32 = 1;
pub const NATIVE_HSL_PIVOT_ROOK: i32 = 2;

pub const NATIVE_HSL_SIMD_SCALAR: i32 = 0;
pub const NATIVE_HSL_SIMD_AVX2: i32 = 1;
pub const NATIVE_HSL_SIMD_AVX512: i32 = 2;
pub const NATIVE_HSL_SIMD_NEON: i32 = 3;

/// Upper bound on `num_threads` accepted by `native_hsl_create` to prevent OS thread exhaustion.
pub const NATIVE_HSL_MAX_THREADS: i32 = 1024;

static VERSION_CSTR: &[u8] = concat!(env!("CARGO_PKG_VERSION"), "\0").as_bytes();
static EMPTY_CSTR: &[u8] = b"\0";

thread_local! {
    static LAST_ERROR: RefCell<CString> = RefCell::new(CString::default());
    static C_SOLVE_WS: RefCell<(SolveWorkspace, Vec<f64>)> = RefCell::new((SolveWorkspace::new(),Vec::new()));
}

type FfiResult<T = ()> = Result<T, (i32, String)>;

fn set_last_error(msg: impl Into<String>) {
    let raw = msg.into();
    let sanitized = if raw.as_bytes().contains(&0) {
        raw.replace('\0', " ")
    } else {
        raw
    };
    let cstr = CString::new(sanitized).unwrap_or_default();
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            *guard = cstr;
        }
    });
}

fn clear_last_error() {
    let _ = LAST_ERROR.try_with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut()
            && !guard.as_bytes().is_empty()
        {
            *guard = CString::default();
        }
    });
}

const SOLVE_CACHE_BYTES: usize = 64 * 1024 * 1024;

fn with_thread_solve_ws<R>(f: impl FnOnce(&mut (SolveWorkspace, Vec<f64>)) -> R) -> R {
    // Limit the whole thread-local cache, including GMRES and the row-major
    // batch buffers. Run the same cleanup on early errors and unwind.
    struct Lease<'a>(&'a mut (SolveWorkspace, Vec<f64>));
    impl Drop for Lease<'_> {
        fn drop(&mut self) {
            let (ws, out) = &mut *self.0;
            let bytes = ws
                .memory_bytes()
                .saturating_add(out.capacity() * size_of::<f64>());
            if bytes > SOLVE_CACHE_BYTES || std::thread::panicking() {
                *self.0 = Default::default();
            }
        }
    }
    let mut f = Some(f);
    if let Ok(Some(res)) = C_SOLVE_WS.try_with(|cell| {
        cell.try_borrow_mut().ok().map(|mut buffers| {
            let lease = Lease(&mut buffers);
            (f.take().unwrap())(lease.0)
        })
    }) {
        return res;
    }
    let mut fallback = (SolveWorkspace::new(), Vec::new());
    (f.take().unwrap())(&mut fallback)
}

fn err_args(msg: impl Into<String>) -> (i32, String) {
    (NATIVE_HSL_ERR_INVALID_ARGS, msg.into())
}

fn err_oom(msg: impl Into<String>) -> (i32, String) {
    (NATIVE_HSL_ERR_OOM, msg.into())
}

fn err_numeric(msg: impl Into<String>) -> (i32, String) {
    (NATIVE_HSL_ERR_NUMERIC, msg.into())
}

/// C-compatible solver configuration (v0.1/v1.0 ABI-compatible).
///
/// Layout: six 32-bit integers (24 bytes) followed by four 64-bit doubles (32 bytes),
/// 56 bytes total with zero internal padding on 64-bit targets.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct NativeHslOptions {
    /// Ordering strategy: 0 = Auto, 1 = AMD, 2 = NestedDissection, 3 = Natural, 4 = AMF.
    pub ordering: i32,
    /// Pivoting strategy: 0 = APTP, 1 = BunchKaufman, 2 = Rook.
    pub pivot_strategy: i32,
    /// Ruiz equilibration scaling: 0 = disabled, non-zero = enabled.
    pub scaling: i32,
    /// Supernode amalgamation threshold (>= 1, default 32).
    pub nemin: i32,
    /// Worker thread count (0 = automatic physical cores, max 1024).
    pub num_threads: i32,
    /// Maximum steps per solve (>= 0, default 2). A positive value
    /// enables up to eight corrections per sampled inverse column.
    pub max_ir_steps: i32,
    /// Threshold pivoting parameter u in (0, 0.5] (default 0.01).
    pub pivot_threshold: f64,
    /// Tolerance below which a pivot is treated as zero (>= 0, default 1e-15).
    pub small_pivot_tol: f64,
    /// Static diagonal regularization magnitude (>= 0, default 0.0).
    pub static_reg: f64,
    /// Target scaled backward error for iterative refinement (>= 0, default 1e-12).
    pub ir_tol: f64,
}

impl Default for NativeHslOptions {
    fn default() -> Self {
        let d = SolverOptions::default();
        Self {
            ordering: ordering_to_c(d.ordering),
            pivot_strategy: pivot_to_c(d.pivot_strategy),
            scaling: if d.scaling { 1 } else { 0 },
            nemin: d.nemin as i32,
            num_threads: d.num_threads as i32,
            max_ir_steps: d.max_ir_steps as i32,
            pivot_threshold: d.pivot_threshold,
            small_pivot_tol: d.small_pivot_tol,
            static_reg: d.static_reg,
            ir_tol: d.ir_tol,
        }
    }
}

/// C-compatible factorization and solve statistics (v0.1/v1.0 ABI-compatible).
///
/// Every field is 8-byte aligned (`int64_t` / `double`), 128 bytes total with zero padding holes.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct NativeHslStats {
    pub n: i64,
    pub nnz_a: i64,
    pub nnz_l: i64,
    pub num_supernodes: i64,
    pub max_front_size: i64,
    pub num_2x2_pivots: i64,
    pub num_delayed_pivots: i64,
    pub num_zero_pivots: i64,
    pub inertia_pos: i64,
    pub inertia_neg: i64,
    pub inertia_zero: i64,
    pub symbolic_ms: f64,
    pub factor_ms: f64,
    pub solve_ms: f64,
    pub ir_steps: i64,
    pub backward_error: f64,
}

struct HandleState {
    solver: NativeHslSolver,
    n: usize,
    nnz_a: usize,
    analyzed: bool,
    factored: bool,
    last_symbolic_ms: f64,
}

/// Opaque solver handle owned across the C FFI boundary.
///
/// Synchronization:
/// - `native_hsl_analyze_*`, `native_hsl_factor_*`, and `native_hsl_refactor_values`
///   acquire an exclusive write lock on `state`.
/// - `native_hsl_solve` and `native_hsl_solve_batch` acquire a shared read lock on `state`
///   and use a thread-local `SolveWorkspace`, enabling lock-free concurrent solves across threads.
pub struct NativeHslHandle {
    state: RwLock<HandleState>,
    last_stats: RwLock<NativeHslStats>,
}

#[inline]
fn usize_to_i64_sat(v: usize) -> i64 {
    i64::try_from(v).unwrap_or(i64::MAX)
}

fn ordering_to_c(o: OrderingStrategy) -> i32 {
    match o {
        OrderingStrategy::Auto => NATIVE_HSL_ORDERING_AUTO,
        OrderingStrategy::Amd => NATIVE_HSL_ORDERING_AMD,
        OrderingStrategy::Amf => NATIVE_HSL_ORDERING_AMF,
        OrderingStrategy::NestedDissection => NATIVE_HSL_ORDERING_ND,
        OrderingStrategy::Natural => NATIVE_HSL_ORDERING_NATURAL,
    }
}

fn pivot_to_c(p: PivotStrategy) -> i32 {
    match p {
        PivotStrategy::Aptp => NATIVE_HSL_PIVOT_APTP,
        PivotStrategy::BunchKaufman => NATIVE_HSL_PIVOT_BK,
        PivotStrategy::Rook => NATIVE_HSL_PIVOT_ROOK,
    }
}

fn options_from_c(c: &NativeHslOptions) -> FfiResult<SolverOptions> {
    let ordering = match c.ordering {
        NATIVE_HSL_ORDERING_AUTO => OrderingStrategy::Auto,
        NATIVE_HSL_ORDERING_AMD => OrderingStrategy::Amd,
        NATIVE_HSL_ORDERING_AMF => OrderingStrategy::Amf,
        NATIVE_HSL_ORDERING_ND => OrderingStrategy::NestedDissection,
        NATIVE_HSL_ORDERING_NATURAL => OrderingStrategy::Natural,
        other => return Err(err_args(format!("invalid ordering enum value: {other}"))),
    };
    let pivot_strategy = match c.pivot_strategy {
        NATIVE_HSL_PIVOT_APTP => PivotStrategy::Aptp,
        NATIVE_HSL_PIVOT_BK => PivotStrategy::BunchKaufman,
        NATIVE_HSL_PIVOT_ROOK => PivotStrategy::Rook,
        other => {
            return Err(err_args(format!(
                "invalid pivot_strategy enum value: {other}"
            )));
        }
    };
    if c.nemin < 1 {
        return Err(err_args(format!("nemin must be >= 1, got {}", c.nemin)));
    }
    if c.num_threads < 0 || c.num_threads > NATIVE_HSL_MAX_THREADS {
        return Err(err_args(format!(
            "num_threads must be in 0..={NATIVE_HSL_MAX_THREADS}, got {}",
            c.num_threads
        )));
    }
    if c.max_ir_steps < 0 {
        return Err(err_args(format!(
            "max_ir_steps must be >= 0, got {}",
            c.max_ir_steps
        )));
    }
    if !c.pivot_threshold.is_finite() || c.pivot_threshold <= 0.0 || c.pivot_threshold > 0.5 {
        return Err(err_args(format!(
            "pivot_threshold must be finite and in (0, 0.5], got {}",
            c.pivot_threshold
        )));
    }
    if !c.small_pivot_tol.is_finite() || c.small_pivot_tol < 0.0 {
        return Err(err_args(format!(
            "small_pivot_tol must be finite and >= 0, got {}",
            c.small_pivot_tol
        )));
    }
    if !c.static_reg.is_finite() || c.static_reg < 0.0 {
        return Err(err_args(format!(
            "static_reg must be finite and >= 0, got {}",
            c.static_reg
        )));
    }
    if !c.ir_tol.is_finite() || c.ir_tol < 0.0 {
        return Err(err_args(format!(
            "ir_tol must be finite and >= 0, got {}",
            c.ir_tol
        )));
    }

    Ok(SolverOptions {
        ordering,
        pivot_strategy,
        pivot_threshold: c.pivot_threshold,
        small_pivot_tol: c.small_pivot_tol,
        static_reg: c.static_reg,
        scaling: c.scaling != 0,
        nemin: c.nemin as usize,
        num_threads: c.num_threads as usize,
        max_ir_steps: c.max_ir_steps as usize,
        ir_tol: c.ir_tol,
        precision_mode: PrecisionMode::Fp64,
    })
}

fn stats_from_factor(s: &FactorStats, fallback_symbolic_ms: f64) -> NativeHslStats {
    let symbolic_ms = if s.symbolic_ms > 0.0 && s.symbolic_ms.is_finite() {
        s.symbolic_ms
    } else {
        fallback_symbolic_ms
    };
    NativeHslStats {
        n: usize_to_i64_sat(s.n),
        nnz_a: usize_to_i64_sat(s.nnz_a),
        nnz_l: usize_to_i64_sat(s.nnz_l),
        num_supernodes: usize_to_i64_sat(s.num_supernodes),
        max_front_size: usize_to_i64_sat(s.max_front_size),
        num_2x2_pivots: usize_to_i64_sat(s.num_2x2_pivots),
        num_delayed_pivots: usize_to_i64_sat(s.num_delayed_pivots),
        num_zero_pivots: usize_to_i64_sat(s.num_zero_pivots),
        inertia_pos: usize_to_i64_sat(s.inertia.positive),
        inertia_neg: usize_to_i64_sat(s.inertia.negative),
        inertia_zero: usize_to_i64_sat(s.inertia.zero),
        symbolic_ms,
        factor_ms: s.factor_ms,
        solve_ms: s.solve_ms,
        ir_steps: usize_to_i64_sat(s.ir_steps),
        backward_error: s.backward_error,
    }
}

fn map_solver_error(err: &SolverError) -> i32 {
    match err {
        SolverError::InvalidDimensions(_)
        | SolverError::InvalidMatrix(_)
        | SolverError::NonFiniteInput(_) => NATIVE_HSL_ERR_INVALID_ARGS,
        SolverError::SingularMatrix { .. } => NATIVE_HSL_ERR_SINGULAR,
        SolverError::PatternMismatch { .. } => NATIVE_HSL_ERR_PATTERN_MISMATCH,
        SolverError::OutOfMemory { .. } => NATIVE_HSL_ERR_OOM,
        SolverError::NumericFailure(_)
        | SolverError::IoError(_)
        | SolverError::InternalError(_) => NATIVE_HSL_ERR_NUMERIC,
    }
}

fn ffi_guard<F: FnOnce() -> FfiResult>(f: F) -> i32 {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(())) => {
            clear_last_error();
            NATIVE_HSL_OK
        }
        Ok(Err((code, msg))) => {
            set_last_error(msg);
            code
        }
        Err(payload) => {
            let panic_msg = if let Some(s) = payload.downcast_ref::<&str>() {
                (*s).to_string()
            } else if let Some(s) = payload.downcast_ref::<String>() {
                s.clone()
            } else {
                "unknown Rust panic".to_string()
            };
            set_last_error(format!("panic: {panic_msg}"));
            NATIVE_HSL_ERR_PANIC
        }
    }
}

/// Validates and converts raw C lower-triangle CSC buffers into a [`SymCscMatrix`].
///
/// If `values` is `None`, constructs zero-filled values (for symbolic analysis only).
fn build_sym_csc_from_raw(
    n_i64: i64,
    col_ptr_raw: *const i64,
    row_idx_raw: *const i64,
    values_raw: Option<*const f64>,
) -> FfiResult<SymCscMatrix> {
    if n_i64 <= 0 || col_ptr_raw.is_null() {
        return Err(err_args("invalid n <= 0 or null col_ptr"));
    }
    let n = usize::try_from(n_i64).map_err(|_| err_args("n overflows usize"))?;
    let col_ptr_len = n
        .checked_add(1)
        .ok_or_else(|| err_args("n + 1 overflows usize"))?;

    let col_ptr_slice = unsafe { std::slice::from_raw_parts(col_ptr_raw, col_ptr_len) };
    if col_ptr_slice[0] != 0 {
        return Err(err_args(format!(
            "col_ptr[0] must be 0, got {}",
            col_ptr_slice[0]
        )));
    }

    let mut col_ptr = Vec::new();
    col_ptr
        .try_reserve_exact(col_ptr_len)
        .map_err(|_| err_oom(format!("failed to allocate col_ptr of len {col_ptr_len}")))?;
    let mut prev = 0usize;
    for (j, &p_i64) in col_ptr_slice.iter().enumerate() {
        if p_i64 < 0 {
            return Err(err_args(format!("negative col_ptr[{j}] = {p_i64}")));
        }
        let p = usize::try_from(p_i64).map_err(|_| err_args("col_ptr entry overflows usize"))?;
        if p < prev {
            return Err(err_args(format!(
                "non-monotonic col_ptr at index {j}: {p} < {prev}"
            )));
        }
        prev = p;
        col_ptr.push(p);
    }

    let nnz = prev;
    if nnz > 0 && row_idx_raw.is_null() {
        return Err(err_args("null row_idx with nnz > 0"));
    }

    let mut row_idx = Vec::new();
    row_idx
        .try_reserve_exact(nnz)
        .map_err(|_| err_oom(format!("failed to allocate row_idx of len {nnz}")))?;
    if nnz > 0 {
        let row_slice = unsafe { std::slice::from_raw_parts(row_idx_raw, nnz) };
        for j in 0..n {
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            let mut last_row: Option<usize> = None;
            for &r_i64 in &row_slice[start..end] {
                if r_i64 < 0 {
                    return Err(err_args(format!(
                        "negative row index {r_i64} in column {j}"
                    )));
                }
                let r = usize::try_from(r_i64)
                    .map_err(|_| err_args("row_idx entry overflows usize"))?;
                if r < j || r >= n {
                    return Err(err_args(format!(
                        "row index {r} out of lower-triangle bounds [{j}..{n})"
                    )));
                }
                if let Some(prev_r) = last_row
                    && r <= prev_r
                {
                    return Err(err_args(format!(
                        "unsorted or duplicate row index {r} after {prev_r} in column {j}"
                    )));
                }
                last_row = Some(r);
                row_idx.push(r);
            }
        }
    }

    let values = match values_raw {
        Some(ptr) => {
            if nnz > 0 {
                if ptr.is_null() {
                    return Err(err_args("null values pointer with nnz > 0"));
                }
                let val_slice = unsafe { std::slice::from_raw_parts(ptr, nnz) };
                if let Some((idx, &v)) = val_slice.iter().enumerate().find(|(_, v)| !v.is_finite())
                {
                    return Err(err_args(format!(
                        "non-finite matrix value {v} at index {idx}"
                    )));
                }
                let mut v = Vec::new();
                v.try_reserve_exact(nnz)
                    .map_err(|_| err_oom(format!("failed to allocate values of len {nnz}")))?;
                v.extend_from_slice(val_slice);
                v
            } else {
                Vec::new()
            }
        }
        None => {
            let mut v = Vec::new();
            v.try_reserve_exact(nnz)
                .map_err(|_| err_oom(format!("failed to allocate pattern values of len {nnz}")))?;
            // No numerical values are supplied for analysis. Treat every
            // stored diagonal as potentially nonzero, including in triplets.
            v.resize(nnz, 1.0f64);
            v
        }
    };

    Ok(SymCscMatrix {
        n,
        col_ptr,
        row_idx,
        values,
    })
}

/// Validates and converts raw 0-based symmetric triplets (any triangle, duplicates summed)
/// into a canonical lower-triangle [`SymCscMatrix`].
fn build_sym_csc_from_triplets_raw(
    n_i64: i64,
    nnz_i64: i64,
    rows_raw: *const i64,
    cols_raw: *const i64,
    values_raw: Option<*const f64>,
) -> FfiResult<SymCscMatrix> {
    if n_i64 <= 0 || nnz_i64 < 0 {
        return Err(err_args("invalid n <= 0 or nnz < 0"));
    }
    let n = usize::try_from(n_i64).map_err(|_| err_args("n overflows usize"))?;
    let nnz = usize::try_from(nnz_i64).map_err(|_| err_args("nnz overflows usize"))?;

    let col_ptr_len = n
        .checked_add(1)
        .ok_or_else(|| err_args("n + 1 overflows usize"))?;
    if nnz == 0 {
        let mut col_ptr = Vec::new();
        col_ptr
            .try_reserve_exact(col_ptr_len)
            .map_err(|_| err_oom(format!("failed to allocate col_ptr of len {col_ptr_len}")))?;
        col_ptr.resize(col_ptr_len, 0usize);
        return Ok(SymCscMatrix {
            n,
            col_ptr,
            row_idx: Vec::new(),
            values: Vec::new(),
        });
    }

    if rows_raw.is_null() || cols_raw.is_null() {
        return Err(err_args("null rows or cols pointer with nnz > 0"));
    }
    let rows_slice = unsafe { std::slice::from_raw_parts(rows_raw, nnz) };
    let cols_slice = unsafe { std::slice::from_raw_parts(cols_raw, nnz) };
    let vals_slice = match values_raw {
        Some(ptr) => {
            if ptr.is_null() {
                return Err(err_args("null values pointer with nnz > 0"));
            }
            let s = unsafe { std::slice::from_raw_parts(ptr, nnz) };
            if let Some((idx, &v)) = s.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                return Err(err_args(format!(
                    "non-finite triplet value {v} at index {idx}"
                )));
            }
            Some(s)
        }
        None => None,
    };

    // Normalize every entry into the lower triangle (row >= col) and sort per column.
    let mut entries: Vec<(usize, usize, f64)> = Vec::new();
    entries
        .try_reserve_exact(nnz)
        .map_err(|_| err_oom(format!("failed to allocate triplet buffer of len {nnz}")))?;
    for k in 0..nnz {
        let r_i64 = rows_slice[k];
        let c_i64 = cols_slice[k];
        if r_i64 < 0 || c_i64 < 0 {
            return Err(err_args(format!(
                "negative triplet index ({r_i64}, {c_i64}) at entry {k}"
            )));
        }
        let r = usize::try_from(r_i64).map_err(|_| err_args("row index overflows usize"))?;
        let c = usize::try_from(c_i64).map_err(|_| err_args("col index overflows usize"))?;
        if r >= n || c >= n {
            return Err(err_args(format!(
                "triplet index ({r}, {c}) out of bounds for n={n}"
            )));
        }
        let (lo_r, lo_c) = if r >= c { (r, c) } else { (c, r) };
        let v = vals_slice.map_or(0.0, |s| s[k]);
        entries.push((lo_c, lo_r, v));
    }

    entries.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut col_ptr = Vec::new();
    col_ptr
        .try_reserve_exact(col_ptr_len)
        .map_err(|_| err_oom(format!("failed to allocate col_ptr of len {col_ptr_len}")))?;
    col_ptr.resize(col_ptr_len, 0usize);

    let mut row_idx = Vec::new();
    row_idx.try_reserve_exact(entries.len()).map_err(|_| {
        err_oom(format!(
            "failed to allocate row_idx of len {}",
            entries.len()
        ))
    })?;
    let mut values = Vec::new();
    values.try_reserve_exact(entries.len()).map_err(|_| {
        err_oom(format!(
            "failed to allocate values of len {}",
            entries.len()
        ))
    })?;

    let mut idx = 0usize;
    while idx < entries.len() {
        let (col, row, mut sum) = entries[idx];
        idx += 1;
        while idx < entries.len() && entries[idx].0 == col && entries[idx].1 == row {
            sum += entries[idx].2;
            idx += 1;
        }
        if !sum.is_finite() {
            return Err(err_numeric(format!(
                "summed duplicate triplet entry at ({row}, {col}) overflowed to {sum}"
            )));
        }
        col_ptr[col + 1] += 1;
        row_idx.push(row);
        values.push(if vals_slice.is_some() { sum } else { 1.0 });
    }

    for j in 0..n {
        col_ptr[j + 1] += col_ptr[j];
    }

    Ok(SymCscMatrix {
        n,
        col_ptr,
        row_idx,
        values,
    })
}

fn analyze_state_locked(
    state: &mut HandleState,
    last_stats: &RwLock<NativeHslStats>,
    mat: &SymCscMatrix,
) -> FfiResult {
    let t0 = Instant::now();
    match state.solver.analyze(mat) {
        Ok(sym) => {
            let symbolic_ms = t0.elapsed().as_secs_f64() * 1e3;
            let sym_n = sym.n;
            let est_nnz_l = sym.est_nnz_l;
            let num_supernodes = sym.sn_ptr.len().saturating_sub(1);
            let max_front_size = sym.max_front_size;
            state.n = sym_n;
            state.nnz_a = mat.values.len();
            state.analyzed = true;
            state.factored = false;
            state.last_symbolic_ms = symbolic_ms;
            let stats = NativeHslStats {
                n: usize_to_i64_sat(sym_n),
                nnz_a: usize_to_i64_sat(mat.values.len()),
                nnz_l: usize_to_i64_sat(est_nnz_l),
                num_supernodes: usize_to_i64_sat(num_supernodes),
                max_front_size: usize_to_i64_sat(max_front_size),
                symbolic_ms,
                ..NativeHslStats::default()
            };
            *last_stats.write().unwrap_or_else(|e| e.into_inner()) = stats;
            Ok(())
        }
        Err(ref e) => {
            state.factored = false;
            Err((map_solver_error(e), e.to_string()))
        }
    }
}

fn analyze_matrix_on_handle(handle: &NativeHslHandle, mat: &SymCscMatrix) -> FfiResult {
    let mut state = handle.state.write().unwrap_or_else(|e| e.into_inner());
    analyze_state_locked(&mut state, &handle.last_stats, mat)
}

fn finish_factor_result(
    state: &mut HandleState,
    last_stats: &RwLock<NativeHslStats>,
    n: usize,
    nnz_a: usize,
    measured_factor_ms: f64,
    res: Result<NativeHslStats, SolverError>,
) -> FfiResult {
    match res {
        Ok(mut c_stats) => {
            if !(c_stats.factor_ms > 0.0 && c_stats.factor_ms.is_finite()) {
                c_stats.factor_ms = measured_factor_ms;
            }
            state.n = n;
            state.nnz_a = nnz_a;
            *last_stats.write().unwrap_or_else(|e| e.into_inner()) = c_stats;
            if c_stats.num_zero_pivots > 0 || c_stats.inertia_zero > 0 {
                // Disallow solve after singular factorization unless static_reg > 0 was configured.
                state.factored = state.solver.options().static_reg > 0.0;
                Err((
                    NATIVE_HSL_ERR_SINGULAR,
                    format!(
                        "singular matrix ({} zero pivot(s))",
                        c_stats.num_zero_pivots.max(c_stats.inertia_zero)
                    ),
                ))
            } else {
                state.factored = true;
                Ok(())
            }
        }
        Err(ref e) => {
            state.factored = false;
            let mut cleared = NativeHslStats {
                n: usize_to_i64_sat(n),
                nnz_a: usize_to_i64_sat(nnz_a),
                symbolic_ms: state.last_symbolic_ms,
                ..NativeHslStats::default()
            };
            if let SolverError::SingularMatrix { zero_pivots } = *e {
                let zp = usize_to_i64_sat(zero_pivots);
                cleared.num_zero_pivots = zp;
                cleared.inertia_zero = zp;
            }
            *last_stats.write().unwrap_or_else(|e| e.into_inner()) = cleared;
            Err((map_solver_error(e), e.to_string()))
        }
    }
}

fn factor_matrix_on_handle(handle: &NativeHslHandle, mat: &SymCscMatrix) -> FfiResult {
    let mut state = handle.state.write().unwrap_or_else(|e| e.into_inner());
    if !state.analyzed || state.n != mat.n {
        analyze_state_locked(&mut state, &handle.last_stats, mat)?;
    }

    state.factored = false;
    let fallback_sym_ms = state.last_symbolic_ms;
    let t0 = Instant::now();
    let res = state
        .solver
        .factor(mat)
        .map(|stats| stats_from_factor(stats, fallback_sym_ms));
    let measured_factor_ms = t0.elapsed().as_secs_f64() * 1e3;
    finish_factor_result(
        &mut state,
        &handle.last_stats,
        mat.n,
        mat.values.len(),
        measured_factor_ms,
        res,
    )
}

// =========================================================================
// Library Info, SIMD Dispatch, and Thread-Local Diagnostics (v1.0)
// =========================================================================

/// Return the package version as a static, NUL-terminated UTF-8 string. Never returns NULL.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_version_string() -> *const c_char {
    VERSION_CSTR.as_ptr() as *const c_char
}

/// Return the runtime-detected CPU SIMD level:
/// `0 = Scalar`, `1 = AVX2`, `2 = AVX-512`, `3 = NEON`.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_simd_level() -> i32 {
    match active_simd_level() {
        SimdLevel::Scalar => NATIVE_HSL_SIMD_SCALAR,
        SimdLevel::Avx2 => NATIVE_HSL_SIMD_AVX2,
        SimdLevel::Avx512 => NATIVE_HSL_SIMD_AVX512,
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => NATIVE_HSL_SIMD_NEON,
    }
}

/// Return a thread-local, NUL-terminated UTF-8 diagnostic message for the last failed
/// `native_hsl_*` call on the calling thread (`""` after `NATIVE_HSL_OK`, never NULL).
///
/// The returned pointer remains valid until the next `native_hsl_*` call on the same thread.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_last_error_message() -> *const c_char {
    LAST_ERROR
        .try_with(|cell| {
            cell.try_borrow()
                .map(|guard| guard.as_ptr())
                .unwrap_or(EMPTY_CSTR.as_ptr() as *const c_char)
        })
        .unwrap_or(EMPTY_CSTR.as_ptr() as *const c_char)
}

// =========================================================================
// Options and Handle Lifecycle (v0.1 / v1.0)
// =========================================================================

/// Populate `out_opts` with the default `native-hsl` solver options.
///
/// Returns `0` on success, `-1` if `out_opts` is null, `-99` on panic.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_default_options(out_opts: *mut NativeHslOptions) -> i32 {
    ffi_guard(|| {
        if out_opts.is_null() {
            return Err(err_args("out_opts is null"));
        }
        unsafe {
            *out_opts = NativeHslOptions::default();
        }
        Ok(())
    })
}

/// Create a new solver instance.
///
/// If `opts` is null, default options are used. On success, writes a non-null handle
/// to `*out_handle` and returns `0`. On failure, sets `*out_handle = NULL` (if non-null)
/// and returns an error code.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_create(
    opts: *const NativeHslOptions,
    out_handle: *mut *mut NativeHslHandle,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(err_args("out_handle is null"));
        }
        unsafe {
            *out_handle = std::ptr::null_mut();
        }
        let rust_opts = if opts.is_null() {
            SolverOptions::default()
        } else {
            let c_opts = unsafe { &*opts };
            options_from_c(c_opts)?
        };

        let handle = Box::new(NativeHslHandle {
            state: RwLock::new(HandleState {
                solver: NativeHslSolver::new(rust_opts),
                n: 0,
                nnz_a: 0,
                analyzed: false,
                factored: false,
                last_symbolic_ms: 0.0,
            }),
            last_stats: RwLock::new(NativeHslStats::default()),
        });
        unsafe {
            *out_handle = Box::into_raw(handle);
        }
        Ok(())
    })
}

// =========================================================================
// Symbolic Analysis and Numeric Factorization
// =========================================================================

/// Perform symbolic analysis on a 0-based lower-triangle CSC sparsity pattern.
///
/// `col_ptr` must have length `n + 1` with `col_ptr[0] == 0` and monotonic entries.
/// `row_idx` must have length `col_ptr[n]`, strictly ascending per column with `row >= col`.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_analyze_csc(
    handle: *mut NativeHslHandle,
    n: i64,
    col_ptr: *const i64,
    row_idx: *const i64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return Err(err_args("handle is null"));
        }
        let mat = build_sym_csc_from_raw(n, col_ptr, row_idx, None)?;
        let h = unsafe { &*handle };
        analyze_matrix_on_handle(h, &mat)
    })
}

/// Perform numeric LDL^T factorization on a 0-based lower-triangle CSC matrix.
///
/// If symbolic analysis has not been run for this dimension yet, it is performed automatically.
/// Returns `0` on success, `-1` on invalid/non-finite inputs, `-2` on singular matrix,
/// `-3` on numeric failure, `-4` on sparsity pattern mismatch, `-5` on OOM, `-99` on panic.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_factor_csc(
    handle: *mut NativeHslHandle,
    n: i64,
    col_ptr: *const i64,
    row_idx: *const i64,
    values: *const f64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return Err(err_args("handle is null"));
        }
        let mat = build_sym_csc_from_raw(n, col_ptr, row_idx, Some(values))?;
        let h = unsafe { &*handle };
        factor_matrix_on_handle(h, &mat)
    })
}

/// Values-only IPM fast-path refactorization reusing the analyzed CSC sparsity pattern.
///
/// Performs zero CSC index copying and zero CSC structure revalidation; requires a prior
/// successful `native_hsl_analyze_*` or `native_hsl_factor_*` call.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_refactor_values(
    handle: *mut NativeHslHandle,
    nnz: i64,
    values: *const f64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return Err(err_args("handle is null"));
        }
        if nnz < 0 {
            return Err(err_args(format!("nnz must be >= 0, got {nnz}")));
        }
        let nnz_usize = usize::try_from(nnz).map_err(|_| err_args("nnz overflows usize"))?;
        let h = unsafe { &*handle };
        let mut state = h.state.write().unwrap_or_else(|e| e.into_inner());
        if !state.analyzed {
            return Err(err_args(
                "native_hsl_refactor_values requires a prior analyze or factor call",
            ));
        }
        if nnz_usize != state.nnz_a {
            return Err(err_args(format!(
                "nnz mismatch: got {nnz_usize}, expected analyzed nnz {}",
                state.nnz_a
            )));
        }
        if nnz_usize > 0 && values.is_null() {
            return Err(err_args("null values pointer with nnz > 0"));
        }
        let val_slice: &[f64] = if nnz_usize == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(values, nnz_usize) }
        };

        state.factored = false;
        let fallback_sym_ms = state.last_symbolic_ms;
        let t0 = Instant::now();
        let res = state
            .solver
            .refactor_values(val_slice)
            .map(|stats| stats_from_factor(stats, fallback_sym_ms));
        let measured_factor_ms = t0.elapsed().as_secs_f64() * 1e3;
        let n = state.n;
        finish_factor_result(
            &mut state,
            &h.last_stats,
            n,
            nnz_usize,
            measured_factor_ms,
            res,
        )
    })
}

/// Perform symbolic analysis from 0-based symmetric triplets (any triangle, duplicates allowed).
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_analyze_triplets(
    handle: *mut NativeHslHandle,
    n: i64,
    nnz: i64,
    rows: *const i64,
    cols: *const i64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return Err(err_args("handle is null"));
        }
        let mat = build_sym_csc_from_triplets_raw(n, nnz, rows, cols, None)?;
        let h = unsafe { &*handle };
        analyze_matrix_on_handle(h, &mat)
    })
}

/// Perform numeric LDL^T factorization from 0-based symmetric triplets (any triangle, duplicates summed).
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_factor_triplets(
    handle: *mut NativeHslHandle,
    n: i64,
    nnz: i64,
    rows: *const i64,
    cols: *const i64,
    values: *const f64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return Err(err_args("handle is null"));
        }
        let mat = build_sym_csc_from_triplets_raw(n, nnz, rows, cols, Some(values))?;
        let h = unsafe { &*handle };
        factor_matrix_on_handle(h, &mat)
    })
}

fn inverse_state(
    h: &NativeHslHandle,
    n: i64,
) -> FfiResult<std::sync::RwLockWriteGuard<'_, HandleState>> {
    let mut state = h.state.write().unwrap_or_else(|e| e.into_inner());
    if n <= 0 || usize::try_from(n).ok() != Some(state.n) {
        return Err(err_args("inverse dimension differs from the handle"));
    }
    if !state.factored {
        if let Some(stats) = state.solver.stats()
            && stats.num_zero_pivots != 0
        {
            return Err((
                NATIVE_HSL_ERR_SINGULAR,
                "cannot invert a singular factor".into(),
            ));
        }
        return Err(err_args("selected inversion requires a factored handle"));
    }
    // A size query or diagonal request can replace the active factor. Keep
    // the C handle's cached statistics in sync even if inversion then fails.
    let before = state.solver.numeric().map(|f| f.factor_id);
    let result = state.solver.prepare_inverse();
    if let Some(factor) = state.solver.numeric()
        && Some(factor.factor_id) != before
    {
        let stats = stats_from_factor(&factor.stats, state.last_symbolic_ms);
        state.factored = stats.num_zero_pivots == 0 || state.solver.options().static_reg > 0.;
        *h.last_stats.write().unwrap_or_else(|e| e.into_inner()) = stats;
    }
    result.map_err(|e| (map_solver_error(&e), e.to_string()))?;
    Ok(state)
}

/// Write the inverse diagonal in the original variable order.
///
/// # Safety
/// The handle must be live. `out` must point to `n` writable doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_hsl_inv_diag(
    handle: *mut NativeHslHandle,
    n: i64,
    out: *mut f64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || out.is_null() {
            return Err(err_args("null handle or inverse diagonal"));
        }
        let mut state = inverse_state(unsafe { &*handle }, n)?;
        let diag = state
            .solver
            .inv_diag()
            .map_err(|e| (map_solver_error(&e), e.to_string()))?;
        unsafe { std::ptr::copy_nonoverlapping(diag.as_ptr(), out, diag.len()) };
        Ok(())
    })
}

/// Query the size or return the lower triangle in sorted original-order CSC.
///
/// # Safety
/// The handle must be live and `nnz` writable. For a query, set capacity to zero
/// and all three arrays to null. Otherwise provide disjoint writable arrays of
/// lengths `n + 1`, `capacity`, `capacity`, disjoint from `nnz` and the handle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_hsl_selected_inv(
    handle: *mut NativeHslHandle,
    n: i64,
    capacity: i64,
    col_ptr: *mut i64,
    row_idx: *mut i64,
    values: *mut f64,
    nnz: *mut i64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || nnz.is_null() || capacity < 0 {
            return Err(err_args("null handle, null nnz or negative capacity"));
        }
        let query = capacity == 0 && col_ptr.is_null() && row_idx.is_null() && values.is_null();
        if !query && (col_ptr.is_null() || row_idx.is_null() || values.is_null()) {
            return Err(err_args(
                "selected inverse needs all three output arrays or a size query",
            ));
        }
        let mut state = inverse_state(unsafe { &*handle }, n)?;
        let required = state.solver.numeric().unwrap().stats.nnz_l;
        let required = i64::try_from(required).map_err(|_| err_oom("nnz exceeds int64_t"))?;
        if query || capacity < required {
            unsafe { nnz.write(required) };
            if query {
                return Ok(());
            }
            return Err(err_args(format!(
                "need col_ptr[n+1], row_idx and values with capacity >= {required}"
            )));
        }
        let z = state
            .solver
            .selected_inv()
            .map_err(|e| (map_solver_error(&e), e.to_string()))?;
        if z.values.len() != required as usize
            || z.row_idx.len() != z.values.len()
            || z.col_ptr.len() != state.n + 1
        {
            return Err(err_numeric("inconsistent selected inverse dimensions"));
        }
        unsafe {
            for (p, v) in z.col_ptr.into_iter().enumerate() {
                col_ptr.add(p).write(v as i64);
            }
            for (p, v) in z.row_idx.into_iter().enumerate() {
                row_idx.add(p).write(v as i64);
            }
            std::ptr::copy_nonoverlapping(z.values.as_ptr(), values, z.values.len());
            nnz.write(required);
        }
        Ok(())
    })
}

// =========================================================================
// Triangular Solves (Single-RHS and Multi-RHS Batch)
// =========================================================================

/// Solve `A x = rhs` using the cached numeric factorization.
///
/// `rhs` and `sol` must each point to `n` `double`s and may alias (`rhs == sol` is safe).
/// Concurrent calls take a shared handle lock and use per-thread scratch.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_solve(
    handle: *mut NativeHslHandle,
    n: i64,
    rhs: *const f64,
    sol: *mut f64,
) -> i32 {
    native_hsl_solve_batch(handle, n, 1, rhs, sol)
}

/// Solve `A X = rhs` for `nrhs` right-hand sides stored in column-major `n x nrhs` layout
/// (`rhs[k * n + i]` is row `i` of right-hand side `k`).
///
/// `rhs` and `sol` may alias. Concurrent calls share a handle read lock.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_solve_batch(
    handle: *mut NativeHslHandle,
    n: i64,
    nrhs: i64,
    rhs: *const f64,
    sol: *mut f64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || n <= 0 || nrhs < 0 {
            return Err(err_args(
                "invalid handle, n <= 0, or nrhs < 0 in native_hsl_solve_batch",
            ));
        }
        let n_usize = usize::try_from(n).map_err(|_| err_args("n overflows usize"))?;
        let nrhs_usize = usize::try_from(nrhs).map_err(|_| err_args("nrhs overflows usize"))?;
        let h = unsafe { &*handle };
        let state = h.state.read().unwrap_or_else(|e| e.into_inner());
        if !state.factored || state.n != n_usize {
            return Err(err_args(format!(
                "solver not factored or dimension mismatch (factored={}, handle.n={}, got n={n_usize})",
                state.factored, state.n
            )));
        }
        if nrhs_usize == 0 {
            return Ok(());
        }
        if rhs.is_null() || sol.is_null() {
            return Err(err_args("null rhs or sol pointer with nrhs > 0"));
        }
        let total = n_usize
            .checked_mul(nrhs_usize)
            .filter(|&t| t <= isize::MAX as usize / size_of::<f64>())
            .ok_or_else(|| err_args("batch byte size overflows isize"))?;
        let t0 = Instant::now();
        let (steps, error) = with_thread_solve_ws(|(ws, out)| -> FfiResult<_> {
            out.try_reserve_exact(total.saturating_sub(out.len()))
                .map_err(|_| {
                    err_oom(format!("failed to allocate solution buffer of len {total}"))
                })?;
            out.resize(total, 0.0);
            // The input borrow ends before writing the caller's output. This
            // also supports partially overlapping arrays and preserves the
            // original input on a failed in-place solve.
            let input = unsafe { std::slice::from_raw_parts(rhs, total) };
            let result = state
                .solver
                .solve_batch_with_metrics(input, out, nrhs_usize, ws)
                .map_err(|e| (map_solver_error(&e), e.to_string()));
            if result.is_ok() {
                unsafe { std::ptr::copy_nonoverlapping(out.as_ptr(), sol, total) };
            }
            result
        })?;
        let solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut stats = h.last_stats.write().unwrap_or_else(|e| e.into_inner());
        stats.solve_ms = solve_ms;
        stats.ir_steps = usize_to_i64_sat(steps);
        stats.backward_error = error;
        Ok(())
    })
}

// =========================================================================
// Reverse-Mode Differentiable Sparse Linear Algebra (backward)
// =========================================================================

/// Reverse-mode differentiation of symmetric `A x = b`, reusing the cached `LDL^T` factor.
///
/// Given forward solution `x[n]` and upstream gradient `grad_x[n] = dL/dx`:
/// - Solves `A w = grad_x` (zero extra factorizations)
/// - Writes `grad_b[i] = w[i]` (if `grad_b` is non-NULL; may alias `grad_x` or `x`)
/// - Writes `grad_a_vals[p]` on the analyzed lower-triangle CSC pattern (if `grad_a_vals` is non-NULL):
///   - diagonal `(i, i)`: `-w[i] * x[i]`
///   - strict lower `(i, j)` (`i > j`): `-(w[i] * x[j] + w[j] * x[i])`
///
/// # Safety
/// `handle` must be live; non-null buffers must be valid for `n` or `nnz` doubles.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_hsl_backward(
    handle: *mut NativeHslHandle,
    n: i64,
    nnz: i64,
    x: *const f64,
    grad_x: *const f64,
    grad_a_vals: *mut f64,
    grad_b: *mut f64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || n <= 0 || nnz < 0 {
            return Err(err_args(
                "invalid handle, n <= 0, or nnz < 0 in native_hsl_backward",
            ));
        }
        let n_usize = usize::try_from(n).map_err(|_| err_args("n overflows usize"))?;
        let nnz_usize = usize::try_from(nnz).map_err(|_| err_args("nnz overflows usize"))?;
        let h = unsafe { &*handle };
        let state = h.state.read().unwrap_or_else(|e| e.into_inner());
        if !state.factored || state.n != n_usize {
            return Err(err_args(format!(
                "solver not factored or dimension mismatch (factored={}, handle.n={}, got n={n_usize})",
                state.factored, state.n
            )));
        }
        if !grad_a_vals.is_null() && nnz_usize != state.nnz_a {
            return Err(err_args(format!(
                "nnz mismatch in native_hsl_backward: got {nnz_usize}, expected {}",
                state.nnz_a
            )));
        }
        if grad_x.is_null() {
            return Err(err_args("null grad_x pointer in native_hsl_backward"));
        }
        if !grad_a_vals.is_null() && x.is_null() {
            return Err(err_args(
                "null x pointer with non-null grad_a_vals in native_hsl_backward",
            ));
        }
        let gx_slice = unsafe { std::slice::from_raw_parts(grad_x, n_usize) };
        let x_opt = if !grad_a_vals.is_null() {
            Some(unsafe { std::slice::from_raw_parts(x, n_usize) })
        } else {
            None
        };
        let t0 = Instant::now();
        let (steps, error) = with_thread_solve_ws(|(ws, out)| -> FfiResult<_> {
            out.try_reserve_exact(n_usize.saturating_sub(out.len()))
                .map_err(|_| {
                    err_oom(format!(
                        "failed to allocate adjoint buffer of len {n_usize}"
                    ))
                })?;
            out.resize(n_usize, 0.0);
            let mut ga_buf = Vec::new();
            if !grad_a_vals.is_null() && nnz_usize > 0 {
                ga_buf.try_reserve_exact(nnz_usize).map_err(|_| {
                    err_oom(format!(
                        "failed to allocate grad_a buffer of len {nnz_usize}"
                    ))
                })?;
                ga_buf.resize(nnz_usize, 0.0);
            }
            let ga_opt = if !grad_a_vals.is_null() {
                Some(ga_buf.as_mut_slice())
            } else {
                None
            };
            let result = state
                .solver
                .backward_with_metrics(x_opt, gx_slice, ga_opt, &mut out[..n_usize], ws)
                .map_err(|e| (map_solver_error(&e), e.to_string()));
            if result.is_ok() {
                if !grad_a_vals.is_null() && nnz_usize > 0 {
                    unsafe {
                        std::ptr::copy_nonoverlapping(ga_buf.as_ptr(), grad_a_vals, nnz_usize);
                    }
                }
                if !grad_b.is_null() {
                    unsafe {
                        std::ptr::copy_nonoverlapping(out.as_ptr(), grad_b, n_usize);
                    }
                }
            }
            result
        })?;
        let solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        let mut stats = h.last_stats.write().unwrap_or_else(|e| e.into_inner());
        stats.solve_ms = solve_ms;
        stats.ir_steps = usize_to_i64_sat(steps);
        stats.backward_error = error;
        Ok(())
    })
}

// =========================================================================
// Statistics & Destruction
// =========================================================================

/// Copy the most recent solver statistics into `*out_stats`.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_get_stats(
    handle: *const NativeHslHandle,
    out_stats: *mut NativeHslStats,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || out_stats.is_null() {
            return Err(err_args("null handle or out_stats in native_hsl_get_stats"));
        }
        let h = unsafe { &*handle };
        let stats = *h.last_stats.read().unwrap_or_else(|e| e.into_inner());
        unsafe {
            *out_stats = stats;
        }
        Ok(())
    })
}

/// Destroy a solver handle previously created by `native_hsl_create`.
///
/// Returns `0` on success, `-1` if `handle` is null, `-99` on panic.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_destroy(handle: *mut NativeHslHandle) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return Err(err_args("handle is null in native_hsl_destroy"));
        }
        unsafe {
            drop(Box::from_raw(handle));
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pattern_analysis_marks_only_structurally_missing_diagonals_as_zero() {
        let cp = [0_i64, 2, 3, 4];
        let ri = [0_i64, 1, 2, 2];
        let rows = [0_i64, 0, 1, 1, 2];
        let cols = [0_i64, 1, 0, 2, 2];
        let csc = build_sym_csc_from_raw(3, cp.as_ptr(), ri.as_ptr(), None).unwrap();
        let triplets =
            build_sym_csc_from_triplets_raw(3, 5, rows.as_ptr(), cols.as_ptr(), None).unwrap();
        assert_eq!(csc.col_ptr, triplets.col_ptr);
        assert_eq!(csc.row_idx, triplets.row_idx);
        assert_eq!(csc.values, vec![1.0; 4]);
        assert_eq!(csc.values, triplets.values);

        // A stored numerical zero still matters when values are known.
        let values = [0.0, 2.0, -2.0, -1.0, 3.0];
        let numeric = build_sym_csc_from_triplets_raw(
            3,
            5,
            rows.as_ptr(),
            cols.as_ptr(),
            Some(values.as_ptr()),
        )
        .unwrap();
        assert_eq!(numeric.values, [0.0, 0.0, -1.0, 3.0]);
    }

    #[test]
    fn solve_cache_releases_all_buffers_on_oversize_or_unwind() {
        with_thread_solve_ws(|(ws, out)| {
            // Reserve address space without touching all the pages.
            ws.y = Vec::with_capacity(SOLVE_CACHE_BYTES / size_of::<f64>());
            out.push(1.);
        });
        with_thread_solve_ws(|(ws, out)| {
            assert_eq!(ws.memory_bytes() + out.capacity(), 0);
            ws.ensure_batch(4, 4, 3);
        });
        let status = ffi_guard(|| {
            with_thread_solve_ws(|(ws, _)| {
                assert!(ws.memory_bytes() > 0);
                panic!("deliberate test of TLS cleanup")
            })
        });
        assert_eq!(status, NATIVE_HSL_ERR_PANIC);
        with_thread_solve_ws(|(ws, out)| assert_eq!(ws.memory_bytes() + out.capacity(), 0));
    }
}
