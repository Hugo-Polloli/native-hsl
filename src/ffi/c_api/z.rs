//! Safe C ABI for complex symmetric (`LDL^T`) and Hermitian (`LDL^H`) sparse
//! direct factorization, solves, selected inversion, and reverse-mode `backward`.

use std::sync::RwLock;
use std::time::Instant;

use super::{
    FfiResult, NATIVE_HSL_OK, NativeHslOptions, NativeHslStats, err_args, err_numeric, err_oom,
    ffi_guard, map_solver_error, options_from_c, usize_to_i64_sat,
};
use crate::{Complex64, ComplexCscMatrix, ComplexMatrixType, ComplexSolver, ComplexStats};

/// Interleaved double-precision complex number matching C `{ double re; double im; }`.
pub type NativeHslComplex64 = Complex64;

/// Complex symmetric matrix (`A = A^T`). Diagonal may have nonzero imaginary part.
pub const NATIVE_HSL_COMPLEX_SYMMETRIC: i32 = 6;
/// Complex Hermitian matrix (`A = A^H`). All diagonal entries must be real.
pub const NATIVE_HSL_COMPLEX_HERMITIAN: i32 = -4;

struct ComplexHandleState {
    solver: ComplexSolver,
    n: usize,
    nnz_a: usize,
    analyzed: bool,
    factored: bool,
}

/// Opaque complex solver handle owned across the C FFI boundary.
pub struct NativeHslComplexHandle {
    state: RwLock<ComplexHandleState>,
    last_stats: RwLock<NativeHslStats>,
}

fn complex_stats_to_c(
    s: &ComplexStats,
    nnz_a: usize,
    factor_ms: f64,
    solve_ms: f64,
) -> NativeHslStats {
    let (ip, ineg, iz) = s
        .inertia
        .map_or((0, 0, 0), |in_| (in_.positive, in_.negative, in_.zero));
    NativeHslStats {
        n: usize_to_i64_sat(s.n),
        nnz_a: usize_to_i64_sat(nnz_a),
        nnz_l: usize_to_i64_sat(s.nnz_l),
        num_supernodes: usize_to_i64_sat(s.num_supernodes),
        max_front_size: usize_to_i64_sat(s.max_front_size),
        num_2x2_pivots: usize_to_i64_sat(s.num_2x2_pivots),
        num_delayed_pivots: usize_to_i64_sat(s.num_delayed_pivots),
        num_zero_pivots: 0,
        inertia_pos: usize_to_i64_sat(ip),
        inertia_neg: usize_to_i64_sat(ineg),
        inertia_zero: usize_to_i64_sat(iz),
        symbolic_ms: 0.0,
        factor_ms,
        solve_ms,
        ir_steps: 0,
        backward_error: 0.0,
    }
}

fn build_complex_csc_from_raw(
    n_i64: i64,
    col_ptr_raw: *const i64,
    row_idx_raw: *const i64,
    values_raw: *const NativeHslComplex64,
) -> FfiResult<ComplexCscMatrix> {
    if n_i64 < 0 || col_ptr_raw.is_null() {
        return Err(err_args("invalid n < 0 or null col_ptr"));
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
    if nnz > 0 && (row_idx_raw.is_null() || values_raw.is_null()) {
        return Err(err_args("null row_idx or values pointer with nnz > 0"));
    }
    let mut row_idx = Vec::new();
    row_idx
        .try_reserve_exact(nnz)
        .map_err(|_| err_oom(format!("failed to allocate row_idx of len {nnz}")))?;
    let mut values = Vec::new();
    values
        .try_reserve_exact(nnz)
        .map_err(|_| err_oom(format!("failed to allocate complex values of len {nnz}")))?;
    if nnz > 0 {
        let row_slice = unsafe { std::slice::from_raw_parts(row_idx_raw, nnz) };
        for j in 0..n {
            let mut last_row: Option<usize> = None;
            for &r_i64 in &row_slice[col_ptr[j]..col_ptr[j + 1]] {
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
        let val_slice = unsafe { std::slice::from_raw_parts(values_raw, nnz) };
        if let Some((idx, v)) = val_slice.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(err_args(format!(
                "non-finite complex matrix value ({}, {}) at index {idx}",
                v.re, v.im
            )));
        }
        values.extend_from_slice(val_slice);
    }
    Ok(ComplexCscMatrix {
        n,
        col_ptr,
        row_idx,
        values,
    })
}

/// Create a new complex solver handle (`matrix_type`: `6` = Symmetric, `-4` = Hermitian).
///
/// If `opts` is null, default solver options are used.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_z_create(
    matrix_type: i32,
    opts: *const NativeHslOptions,
    out_handle: *mut *mut NativeHslComplexHandle,
) -> i32 {
    ffi_guard(|| {
        if out_handle.is_null() {
            return Err(err_args("out_handle is null"));
        }
        unsafe {
            *out_handle = std::ptr::null_mut();
        }
        let kind = ComplexMatrixType::try_from(matrix_type)
            .map_err(|e| (map_solver_error(&e), e.to_string()))?;
        let rust_opts = if opts.is_null() {
            crate::SolverOptions::default()
        } else {
            options_from_c(unsafe { &*opts })?
        };
        let solver = ComplexSolver::new(kind, rust_opts)
            .map_err(|e| (map_solver_error(&e), e.to_string()))?;
        let handle = Box::new(NativeHslComplexHandle {
            state: RwLock::new(ComplexHandleState {
                solver,
                n: 0,
                nnz_a: 0,
                analyzed: false,
                factored: false,
            }),
            last_stats: RwLock::new(NativeHslStats::default()),
        });
        unsafe {
            *out_handle = Box::into_raw(handle);
        }
        Ok(())
    })
}

/// Perform symbolic analysis (if needed) and numeric complex `LDL^T`/`LDL^H` factorization
/// on a 0-based lower-triangle CSC matrix.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_z_factor_csc(
    handle: *mut NativeHslComplexHandle,
    n: i64,
    col_ptr: *const i64,
    row_idx: *const i64,
    values: *const NativeHslComplex64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return Err(err_args("handle is null"));
        }
        let mat = build_complex_csc_from_raw(n, col_ptr, row_idx, values)?;
        let h = unsafe { &*handle };
        let mut state = h.state.write().unwrap_or_else(|e| e.into_inner());
        state.factored = false;
        let t0 = Instant::now();
        let res = state.solver.factor(&mat);
        let factor_ms = t0.elapsed().as_secs_f64() * 1e3;
        match res {
            Ok(stats) => {
                let c_stats = complex_stats_to_c(stats, mat.values.len(), factor_ms, 0.0);
                state.n = mat.n;
                state.nnz_a = mat.values.len();
                state.analyzed = true;
                state.factored = true;
                *h.last_stats.write().unwrap_or_else(|e| e.into_inner()) = c_stats;
                Ok(())
            }
            Err(ref e) => {
                // Clear prior analysis and numeric state so a subsequent call
                // cannot reuse a stale pattern of a different dimension.
                state.solver.clear_analysis();
                state.n = 0;
                state.nnz_a = 0;
                state.analyzed = false;
                state.factored = false;
                *h.last_stats.write().unwrap_or_else(|e| e.into_inner()) =
                    NativeHslStats::default();
                Err((map_solver_error(e), e.to_string()))
            }
        }
    })
}

/// Fast values-only complex refactorization reusing the analyzed CSC sparsity pattern.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_z_refactor_values(
    handle: *mut NativeHslComplexHandle,
    nnz: i64,
    values: *const NativeHslComplex64,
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
                "native_hsl_z_refactor_values requires a prior factor_csc call",
            ));
        }
        if nnz_usize != state.nnz_a {
            return Err(err_args(format!(
                "nnz mismatch: got {nnz_usize}, expected {}",
                state.nnz_a
            )));
        }
        if nnz_usize > 0 && values.is_null() {
            return Err(err_args("null values pointer with nnz > 0"));
        }
        let slice = if nnz_usize == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(values, nnz_usize) }
        };
        state.factored = false;
        let t0 = Instant::now();
        let res = state.solver.refactor_values(slice);
        let factor_ms = t0.elapsed().as_secs_f64() * 1e3;
        match res {
            Ok(stats) => {
                let c_stats = complex_stats_to_c(stats, nnz_usize, factor_ms, 0.0);
                state.factored = true;
                *h.last_stats.write().unwrap_or_else(|e| e.into_inner()) = c_stats;
                Ok(())
            }
            Err(ref e) => {
                state.factored = false;
                *h.last_stats.write().unwrap_or_else(|e| e.into_inner()) = NativeHslStats {
                    n: usize_to_i64_sat(state.n),
                    nnz_a: usize_to_i64_sat(nnz_usize),
                    ..NativeHslStats::default()
                };
                Err((map_solver_error(e), e.to_string()))
            }
        }
    })
}

/// Solve complex `A * sol = rhs` using the cached numeric factorization. `rhs == sol` is safe.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_z_solve(
    handle: *mut NativeHslComplexHandle,
    n: i64,
    rhs: *const NativeHslComplex64,
    sol: *mut NativeHslComplex64,
) -> i32 {
    native_hsl_z_solve_batch(handle, n, 1, rhs, sol)
}

/// Solve complex `A * sol = rhs` for `nrhs` column-major `(n x nrhs)` right-hand sides.
/// `rhs == sol` is safe.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_z_solve_batch(
    handle: *mut NativeHslComplexHandle,
    n: i64,
    nrhs: i64,
    rhs: *const NativeHslComplex64,
    sol: *mut NativeHslComplex64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || n < 0 || nrhs < 0 {
            return Err(err_args(
                "invalid handle, n < 0, or nrhs < 0 in native_hsl_z_solve_batch",
            ));
        }
        let n_usize = usize::try_from(n).map_err(|_| err_args("n overflows usize"))?;
        let nrhs_usize = usize::try_from(nrhs).map_err(|_| err_args("nrhs overflows usize"))?;
        let h = unsafe { &*handle };
        let state = h.state.read().unwrap_or_else(|e| e.into_inner());
        if !state.factored || state.n != n_usize {
            return Err(err_args(format!(
                "complex solver not factored or dimension mismatch (factored={}, handle.n={}, got n={n_usize})",
                state.factored, state.n
            )));
        }
        if nrhs_usize == 0 || n_usize == 0 {
            return Ok(());
        }
        if rhs.is_null() || sol.is_null() {
            return Err(err_args("null rhs or sol pointer with non-empty batch"));
        }
        let total = n_usize
            .checked_mul(nrhs_usize)
            .filter(|&t| t <= isize::MAX as usize / size_of::<NativeHslComplex64>())
            .ok_or_else(|| err_args("complex batch byte size overflows isize"))?;
        let input = unsafe { std::slice::from_raw_parts(rhs, total) };
        let t0 = Instant::now();
        let out = state
            .solver
            .solve_batch(input, nrhs_usize)
            .map_err(|e| (map_solver_error(&e), e.to_string()))?;
        let solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        if out.len() != total {
            return Err(err_numeric("inconsistent complex solve output length"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(out.as_ptr(), sol, total);
        }
        h.last_stats
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .solve_ms = solve_ms;
        Ok(())
    })
}

/// Write the complex inverse diagonal `diag(A^-1)` in original variable order into `out[n]`.
///
/// # Safety
/// `handle` must be live and `out` must point to `n` writable `NativeHslComplex64` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_hsl_z_inv_diag(
    handle: *mut NativeHslComplexHandle,
    n: i64,
    out: *mut NativeHslComplex64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || n < 0 {
            return Err(err_args(
                "null handle or negative n in native_hsl_z_inv_diag",
            ));
        }
        let n_usize = usize::try_from(n).map_err(|_| err_args("n overflows usize"))?;
        let h = unsafe { &*handle };
        let state = h.state.read().unwrap_or_else(|e| e.into_inner());
        if !state.factored || state.n != n_usize {
            return Err(err_args(
                "complex inv_diag requires a factored handle of matching n",
            ));
        }
        if n_usize == 0 {
            return Ok(());
        }
        if out.is_null() {
            return Err(err_args("null out pointer in native_hsl_z_inv_diag"));
        }
        let diag = state
            .solver
            .inv_diag()
            .map_err(|e| (map_solver_error(&e), e.to_string()))?;
        if diag.len() != n_usize {
            return Err(err_numeric("inconsistent complex inv_diag length"));
        }
        unsafe {
            std::ptr::copy_nonoverlapping(diag.as_ptr(), out, n_usize);
        }
        Ok(())
    })
}

/// Query the size or compute the complex selected inverse on the stored factor pattern
/// in sorted 0-based lower CSC (original variable order).
///
/// Query protocol matches `native_hsl_selected_inv`: pass `capacity = 0` and three NULL
/// output pointers to obtain `*nnz` without computing the inverse.
///
/// # Safety
/// `handle` must be live and `nnz` writable. For non-query calls, provide disjoint writable
/// arrays `col_ptr[n + 1]`, `row_idx[capacity]`, and `values[capacity]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_hsl_z_selected_inv(
    handle: *mut NativeHslComplexHandle,
    n: i64,
    capacity: i64,
    col_ptr: *mut i64,
    row_idx: *mut i64,
    values: *mut NativeHslComplex64,
    nnz: *mut i64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || nnz.is_null() || n < 0 || capacity < 0 {
            return Err(err_args(
                "null handle, null nnz, or negative dimension/capacity",
            ));
        }
        let n_usize = usize::try_from(n).map_err(|_| err_args("n overflows usize"))?;
        let query = capacity == 0 && col_ptr.is_null() && row_idx.is_null() && values.is_null();
        if !query
            && (col_ptr.is_null() || (capacity > 0 && (row_idx.is_null() || values.is_null())))
        {
            return Err(err_args(
                "complex selected inverse needs all three output arrays or a size query",
            ));
        }
        let h = unsafe { &*handle };
        let state = h.state.read().unwrap_or_else(|e| e.into_inner());
        if !state.factored || state.n != n_usize {
            return Err(err_args(
                "complex selected_inv requires a factored handle of matching n",
            ));
        }
        let required = state
            .solver
            .stats()
            .ok_or_else(|| err_numeric("missing complex factor stats"))?
            .nnz_l;
        let required_i64 = i64::try_from(required)
            .map_err(|_| err_oom("complex selected inverse nnz overflows i64"))?;
        if query || capacity < required_i64 {
            unsafe { nnz.write(required_i64) };
            if query {
                return Ok(());
            }
            return Err(err_args(format!(
                "need col_ptr[n+1], row_idx and values with capacity >= {required_i64}"
            )));
        }
        let z = state
            .solver
            .selected_inv()
            .map_err(|e| (map_solver_error(&e), e.to_string()))?;
        if z.values.len() != required
            || z.row_idx.len() != required
            || z.col_ptr.len() != n_usize + 1
        {
            return Err(err_numeric(
                "inconsistent complex selected inverse dimensions",
            ));
        }
        unsafe {
            for (p, v) in z.col_ptr.into_iter().enumerate() {
                col_ptr.add(p).write(v as i64);
            }
            if required > 0 {
                for (p, v) in z.row_idx.into_iter().enumerate() {
                    row_idx.add(p).write(v as i64);
                }
                std::ptr::copy_nonoverlapping(z.values.as_ptr(), values, required);
            }
            nnz.write(required_i64);
        }
        Ok(())
    })
}

/// Complex reverse-mode differentiation of `A x = b` for a real-valued loss `L(x)`,
/// reusing the cached complex factorization.
///
/// Uses the Euclidean / PyTorch Wirtinger convention (`grad_z = dL/d(Re z) + i * dL/d(Im z)`).
/// `grad_a_vals` and `grad_b` may individually be NULL if unneeded; `grad_b` may alias `grad_x` or `x`.
///
/// # Safety
/// `handle` must be live; non-null buffers must be valid for `n` or `nnz` elements.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn native_hsl_z_backward(
    handle: *mut NativeHslComplexHandle,
    n: i64,
    nnz: i64,
    x: *const NativeHslComplex64,
    grad_x: *const NativeHslComplex64,
    grad_a_vals: *mut NativeHslComplex64,
    grad_b: *mut NativeHslComplex64,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || n < 0 || nnz < 0 {
            return Err(err_args(
                "null handle or negative dimensions in native_hsl_z_backward",
            ));
        }
        let n_usize = usize::try_from(n).map_err(|_| err_args("n overflows usize"))?;
        let nnz_usize = usize::try_from(nnz).map_err(|_| err_args("nnz overflows usize"))?;
        let h = unsafe { &*handle };
        let state = h.state.read().unwrap_or_else(|e| e.into_inner());
        if !state.factored || state.n != n_usize {
            return Err(err_args(
                "complex backward requires a factored handle of matching n",
            ));
        }
        if !grad_a_vals.is_null() && nnz_usize != state.nnz_a {
            return Err(err_args(format!(
                "nnz mismatch in native_hsl_z_backward: got {nnz_usize}, expected {}",
                state.nnz_a
            )));
        }
        if n_usize == 0 {
            return Ok(());
        }
        if grad_x.is_null() || (!grad_a_vals.is_null() && x.is_null()) {
            return Err(err_args("null grad_x or null x with non-null grad_a_vals"));
        }
        let gx_slice = unsafe { std::slice::from_raw_parts(grad_x, n_usize) };
        let x_opt = if !grad_a_vals.is_null() {
            Some(unsafe { std::slice::from_raw_parts(x, n_usize) })
        } else {
            None
        };
        let mut ga_buf = Vec::new();
        if !grad_a_vals.is_null() && nnz_usize > 0 {
            ga_buf.try_reserve_exact(nnz_usize).map_err(|_| {
                err_oom(format!(
                    "failed to allocate grad_a buffer of len {nnz_usize}"
                ))
            })?;
            ga_buf.resize(nnz_usize, Complex64::ZERO);
        }
        let mut gb_buf = Vec::new();
        if !grad_b.is_null() {
            gb_buf.try_reserve_exact(n_usize).map_err(|_| {
                err_oom(format!("failed to allocate grad_b buffer of len {n_usize}"))
            })?;
            gb_buf.resize(n_usize, Complex64::ZERO);
        }
        state
            .solver
            .backward_optional(
                x_opt,
                gx_slice,
                if !grad_a_vals.is_null() {
                    Some(ga_buf.as_mut_slice())
                } else {
                    None
                },
                if !grad_b.is_null() {
                    Some(gb_buf.as_mut_slice())
                } else {
                    None
                },
            )
            .map_err(|e| (map_solver_error(&e), e.to_string()))?;
        if !grad_a_vals.is_null() && nnz_usize > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(ga_buf.as_ptr(), grad_a_vals, nnz_usize);
            }
        }
        if !grad_b.is_null() {
            unsafe {
                std::ptr::copy_nonoverlapping(gb_buf.as_ptr(), grad_b, n_usize);
            }
        }
        Ok(())
    })
}

/// Copy the latest complex solver statistics into `*out_stats`.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_z_get_stats(
    handle: *const NativeHslComplexHandle,
    out_stats: *mut NativeHslStats,
) -> i32 {
    ffi_guard(|| {
        if handle.is_null() || out_stats.is_null() {
            return Err(err_args(
                "null handle or out_stats in native_hsl_z_get_stats",
            ));
        }
        let h = unsafe { &*handle };
        let stats = *h.last_stats.read().unwrap_or_else(|e| e.into_inner());
        unsafe {
            *out_stats = stats;
        }
        Ok(())
    })
}

/// Destroy a complex solver handle previously created by `native_hsl_z_create`.
#[unsafe(no_mangle)]
pub extern "C" fn native_hsl_z_destroy(handle: *mut NativeHslComplexHandle) -> i32 {
    ffi_guard(|| {
        if handle.is_null() {
            return Err(err_args("handle is null in native_hsl_z_destroy"));
        }
        unsafe {
            drop(Box::from_raw(handle));
        }
        Ok(())
    })
}

#[allow(dead_code)]
const _OK_CHECK: i32 = NATIVE_HSL_OK;
