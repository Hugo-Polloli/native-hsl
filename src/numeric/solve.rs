//! SIMD-accelerated (AVX-512 / AVX2), zero-allocation, multi-RHS BLAS-3 triangular solve,
//! two-level `DagThreadPool` parallel solve, and hybrid Classical IR + Carson-Higham
//! DD-GMRES-IR iterative refinement for multifrontal symmetric indefinite
//! $P (D_s A D_s) P^T = L D L^T$ factorizations.
//!
//! Key capabilities:
//! 1. **Zero-allocation steady-state solves** via reusable [`SolveWorkspace`] (`y`, `front_buf`,
//!    `ax_buf`, `r_buf`, `dx_buf`, `row_sums`, plus reusable batch and lazy GMRES buffers).
//! 2. **AVX-512 / AVX2 4-col and 8-col unrolled triangular solves** (`solve_in_place`,
//!    `solve_in_place_ws`, `solve_in_place_par`) with L1 row blocking (`FWD_ROW_BLOCK = 512`),
//!    fused `D^{-1}` inside forward substitution, blocked `L11`/`L11^T` (`TRSV_NB = 64`), and
//!    zero-buffer `nelim == 1, 2` fast paths.
//! 3. **BLAS-3 multi-RHS batch solve** (`solve_batch_in_place`, `solve_batch_in_place_ws`,
//!    `solve_batch_in_place_par`) using row-major internal layout, `gemm_nt_rect_sub` forward
//!    updates, and register-blocked AVX-512 `3x8` / `4x4` `gemm_tn` backward microkernels.
//! 4. **Zero-overhead `max_ir_steps == 0` fast path** in [`solve_with_ir`] / [`solve_with_ir_ws`]:
//!    bypasses `inf_norm` and `spmv` completely and returns `(0, 0.0)` immediately (critical for
//!    IPOPT / MadNLP / IPM inner loops).
//! 5. **Carson & Higham (2018) DD-GMRES(10)-IR automatic fallback**: runs rate-based classical
//!    IR first (`0` GMRES overhead when `berr <= opts.ir_tol`), automatically engaging
//!    right-preconditioned DD-GMRES(10) with Knuth `TwoSum` + FMA `TwoProd` ~106-bit
//!    compensated residuals and Ruiz-equilibrated operator $D_s A M^{-1} D_s^{-1}$ whenever
//!    classical IR stalls with `berr > 1e-10`.

use std::cell::UnsafeCell;
use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::time::Instant;

use crate::SolverOptions;
use crate::kernel::gemm_avx512::gemm_nt_rect_sub;
use crate::kernel::{SimdLevel, active_simd_level};
use crate::matrix::SymCscMatrix;
use crate::numeric::compact::solve_compact_permuted_in_place;
use crate::numeric::multifrontal::{FrontFactorData, NumericFactor};
use crate::parallel::dag_pool::{DagThreadPool, current_worker_id};
use crate::symbolic::assembly::SymbolicAnalysis;

// ============================================================================
// Tuning Parameters
// ============================================================================

/// L1-cache row-blocking tile height for forward `L21 * x1` (`512 * 8 B = 4 KiB`).
const FWD_ROW_BLOCK: usize = 512;

/// Diagonal block size for blocked `L11` / `L11^T` triangular solves.
const TRSV_NB: usize = 64;

/// Minimum `m * nelim` panel work to engage intra-front `DagThreadPool::parallel_for`
/// on single-RHS solve.
pub const INTRA_FRONT_PAR_THRESHOLD: usize = 65_536;

/// Lower intra-front threshold for trunk fronts on the serial critical path.
const TRUNK_INTRA_PAR_THRESHOLD: usize = 24_576;

/// Minimum off-diagonal `L11` panel work to engage intra-front `parallel_for` inside a large front.
const L11_INTRA_PAR_THRESHOLD: usize = 16_384;

/// Minimum `m * nelim * nrhs` work to engage intra-front `DagThreadPool::parallel_for`
/// on multi-RHS solve.
const BATCH_INTRA_PAR_THRESHOLD: usize = 131_072;

/// Minimum total factor entries to engage tree-level subtree parallelism.
const TREE_PAR_MIN_WORK: usize = 262_144;

/// Minimum `rem * nelim` to dispatch multi-RHS forward update to BLIS `gemm_nt_rect_sub`.
const BATCH_GEMM_THRESHOLD: usize = 512;

/// K-blocking height for multi-RHS backward `gemm_tn` when `nrhs > 8` so `L` stays in L1D.
const BATCH_TN_KC: usize = 512;

/// Default backward-error threshold above which stalled classical IR triggers DD-GMRES(10)-IR.
const DEFAULT_GMRES_TRIGGER_TOL: f64 = 1e-10;

/// Dynamic row-chunk height for parallel intra-front forward GEMV (multiple of 16 for AVX-512).
#[inline]
fn choose_fwd_row_chunk(rem: usize, nthreads: usize) -> usize {
    let target = (rem / (nthreads * 2).max(1)).clamp(32, 256);
    (target + 15) & !15
}

/// Dynamic column-chunk width for parallel intra-front backward GEMV (multiple of 8 for AVX-512).
#[inline]
fn choose_bwd_col_chunk(nelim: usize, nthreads: usize) -> usize {
    let target = (nelim / (nthreads * 2).max(1)).clamp(8, 64);
    (target + 7) & !7
}

#[inline]
fn factor_max_front(factor: &NumericFactor) -> usize {
    if factor.stats.max_front_size > 0 {
        factor.stats.max_front_size
    } else {
        factor
            .fronts
            .iter()
            .map(|f| f.front_size)
            .max()
            .unwrap_or(0)
    }
}

// ============================================================================
// Send/Sync Pointer Wrappers for Disjoint Parallel Access
// ============================================================================

#[derive(Clone, Copy)]
struct SyncPtr<T>(*const T);
unsafe impl<T: Sync> Send for SyncPtr<T> {}
unsafe impl<T: Sync> Sync for SyncPtr<T> {}
impl<T> SyncPtr<T> {
    #[inline(always)]
    fn ptr(self) -> *const T {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}
impl<T> SyncMutPtr<T> {
    #[inline(always)]
    fn ptr(self) -> *mut T {
        self.0
    }
}

/// Per-task-group interior-mutable output slot for parallel forward boundary updates.
struct Slot<T>(UnsafeCell<T>);
unsafe impl<T: Send> Sync for Slot<T> {}

// ============================================================================
// Reusable Zero-Allocation `SolveWorkspace`
// ============================================================================

/// Reusable workspace for right-preconditioned GMRES(m).
/// Allocated lazily inside [`SolveWorkspace`] ONLY when classical IR stalls.
#[derive(Clone, Debug, Default)]
struct GmresWorkspace {
    m: usize,
    n: usize,
    /// Orthonormal Krylov basis $V = [v_0, \dots, v_m]$, flat `(m + 1) * n`.
    v: Vec<f64>,
    /// Preconditioned basis $Z = [z_0, \dots, z_{m-1}]$, flat `m * n`.
    z: Vec<f64>,
    /// Temporary vector for $w = D_s A z_j$.
    w: Vec<f64>,
    /// Upper Hessenberg matrix $H$ of size `(m + 1) x m`, column-major.
    h: Vec<f64>,
    /// Givens cosines and sines.
    cs: Vec<f64>,
    sn: Vec<f64>,
    /// Rotated Arnoldi right-hand side `g` of length `m + 1`.
    g: Vec<f64>,
    /// Least-squares coefficients `y_ls` of length `m`.
    y_ls: Vec<f64>,
}

impl GmresWorkspace {
    fn ensure(&mut self, n: usize, m: usize) {
        let m = m.max(1);
        self.m = m;
        self.n = n;
        let v_need = (m + 1) * n;
        let z_need = m * n;
        let h_need = (m + 1) * m;
        if self.v.len() < v_need {
            self.v.resize(v_need, 0.0);
        }
        if self.z.len() < z_need {
            self.z.resize(z_need, 0.0);
        }
        if self.w.len() < n {
            self.w.resize(n, 0.0);
        }
        if self.h.len() < h_need {
            self.h.resize(h_need, 0.0);
        }
        if self.cs.len() < m {
            self.cs.resize(m, 0.0);
        }
        if self.sn.len() < m {
            self.sn.resize(m, 0.0);
        }
        if self.g.len() < m + 1 {
            self.g.resize(m + 1, 0.0);
        }
        if self.y_ls.len() < m {
            self.y_ls.resize(m, 0.0);
        }
    }

    fn capacity_f64(&self) -> usize {
        self.v.capacity()
            + self.z.capacity()
            + self.w.capacity()
            + self.h.capacity()
            + self.cs.capacity()
            + self.sn.capacity()
            + self.g.capacity()
            + self.y_ls.capacity()
    }
}

/// Reusable, caller-owned scratch workspace for **zero-allocation** repeated solves,
/// multi-RHS batch solves, and iterative refinement (including DD-GMRES-IR).
///
/// Each worker thread can hold its own `SolveWorkspace` while sharing an immutable
/// `&NumericFactor` concurrently with zero locks.
#[derive(Clone, Debug, Default)]
pub struct SolveWorkspace {
    /// Permuted solve vector (`len >= n`).
    pub y: Vec<f64>,
    /// Frontal gather/update scratch buffer (`len >= max_front`).
    pub front_buf: Vec<f64>,
    /// Matrix-vector product buffer `A * x` (`len >= n`).
    pub ax_buf: Vec<f64>,
    /// Residual / trial iterate buffer (`len >= n`).
    pub r_buf: Vec<f64>,
    /// Refinement step buffer `dx` (`len >= n`).
    pub dx_buf: Vec<f64>,
    /// Allocation-free `||A||_inf` row-sum accumulator (`len >= n`).
    pub row_sums: Vec<f64>,
    // Internal buffers for zero-alloc multi-RHS batch solves & DD-GMRES-IR fallback.
    y_rm: Vec<f64>,
    x1_rm: Vec<f64>,
    work_cm: Vec<f64>,
    r_lo: Vec<f64>,
    r_trial_hi: Vec<f64>,
    r_trial_lo: Vec<f64>,
    x_best: Vec<f64>,
    gmres: Option<GmresWorkspace>,
    // Preallocated per-worker scratch buffers for zero-allocation two-level parallel solves.
    par_p_acc: Vec<f64>,
    par_front_buf: Vec<f64>,
}

impl SolveWorkspace {
    /// Create an empty workspace that grows lazily on first use.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Pre-size workspace for single-RHS zero-allocation solves against `factor`.
    pub fn for_factor(factor: &NumericFactor) -> Self {
        let mut ws = Self::new();
        ws.ensure_single(factor.n, factor_max_front(factor));
        ws
    }

    /// Pre-size workspace for multi-RHS (`nrhs >= 1`) zero-allocation batch solves against `factor`.
    pub fn for_batch(factor: &NumericFactor, nrhs: usize) -> Self {
        let mut ws = Self::new();
        let max_front = factor_max_front(factor);
        ws.ensure_single(factor.n, max_front);
        if nrhs > 1 {
            ws.ensure_batch(factor.n, max_front, nrhs);
        }
        ws
    }

    /// Pre-size workspace for single-RHS iterative refinement with zero heap allocations.
    pub fn for_refined(factor: &NumericFactor) -> Self {
        let mut ws = Self::new();
        ws.ensure_ir(factor.n, factor_max_front(factor));
        ws
    }

    /// Ensure buffers are sized for single-RHS triangular solve (`y`, `front_buf`).
    #[inline]
    pub fn ensure_single(&mut self, n: usize, max_front: usize) {
        if self.y.len() < n {
            self.y.resize(n, 0.0);
        }
        if self.front_buf.len() < max_front {
            self.front_buf.resize(max_front, 0.0);
        }
    }

    /// Ensure buffers are sized for iterative refinement (`y`, `front_buf`, `ax_buf`, `r_buf`,
    /// `dx_buf`, `row_sums`).
    #[inline]
    pub fn ensure_ir(&mut self, n: usize, max_front: usize) {
        self.ensure_single(n, max_front);
        if self.ax_buf.len() < n {
            self.ax_buf.resize(n, 0.0);
        }
        if self.r_buf.len() < n {
            self.r_buf.resize(n, 0.0);
        }
        if self.dx_buf.len() < n {
            self.dx_buf.resize(n, 0.0);
        }
        if self.row_sums.len() < n {
            self.row_sums.resize(n, 0.0);
        }
    }

    /// Ensure buffers are sized for multi-RHS batch solves (`y_rm`, `x1_rm`, `work_cm`).
    #[inline]
    pub fn ensure_batch(&mut self, n: usize, max_front: usize, nrhs: usize) {
        let y_need = n.saturating_mul(nrhs);
        let f_need = max_front.saturating_mul(nrhs);
        if self.y_rm.len() < y_need {
            self.y_rm.resize(y_need, 0.0);
        }
        if self.x1_rm.len() < f_need {
            self.x1_rm.resize(f_need, 0.0);
        }
        if self.work_cm.len() < f_need {
            self.work_cm.resize(f_need, 0.0);
        }
    }

    /// Ensure lazy DD-GMRES-IR fallback buffers are sized (called only when classical IR stalls).
    #[inline]
    fn ensure_gmres(&mut self, n: usize, restart: usize, use_dd: bool) {
        if self.r_trial_hi.len() < n {
            self.r_trial_hi.resize(n, 0.0);
        }
        if self.x_best.len() < n {
            self.x_best.resize(n, 0.0);
        }
        if use_dd {
            if self.r_lo.len() < n {
                self.r_lo.resize(n, 0.0);
            }
            if self.r_trial_lo.len() < n {
                self.r_trial_lo.resize(n, 0.0);
            }
        }
        let gws = self.gmres.get_or_insert_with(GmresWorkspace::default);
        gws.ensure(n, restart);
    }

    /// Total heap memory currently retained by this workspace in bytes.
    pub fn memory_bytes(&self) -> usize {
        let base = self.y.capacity()
            + self.front_buf.capacity()
            + self.ax_buf.capacity()
            + self.r_buf.capacity()
            + self.dx_buf.capacity()
            + self.row_sums.capacity()
            + self.y_rm.capacity()
            + self.x1_rm.capacity()
            + self.work_cm.capacity()
            + self.r_lo.capacity()
            + self.r_trial_hi.capacity()
            + self.r_trial_lo.capacity()
            + self.x_best.capacity()
            + self.par_p_acc.capacity()
            + self.par_front_buf.capacity();
        let gmres = self.gmres.as_ref().map_or(0, GmresWorkspace::capacity_f64);
        (base + gmres) * std::mem::size_of::<f64>()
    }
}

// ============================================================================
// Scalar Helpers: Dot Product, Allocation-Free Inf Norm, 2x2 Pivot Solver
// ============================================================================

/// Auto-vectorizable contiguous dot product using 4-way accumulator unrolling.
#[inline]
fn dot_product(a: &[f64], b: &[f64]) -> f64 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;

    let mut ac = a.chunks_exact(4);
    let mut bc = b.chunks_exact(4);
    for (ca, cb) in ac.by_ref().zip(bc.by_ref()) {
        s0 += ca[0] * cb[0];
        s1 += ca[1] * cb[1];
        s2 += ca[2] * cb[2];
        s3 += ca[3] * cb[3];
    }

    let mut sum = (s0 + s1) + (s2 + s3);
    for (&va, &vb) in ac.remainder().iter().zip(bc.remainder().iter()) {
        sum += va * vb;
    }
    sum
}

/// Allocation-free infinity norm `||A||_inf = max_i sum_j |A_ij|` using `row_sums`.
#[inline]
fn inf_norm_with_buf(mat: &SymCscMatrix, row_sums: &mut [f64]) -> f64 {
    let n = mat.n;
    if n == 0 {
        return 0.0;
    }
    debug_assert!(row_sums.len() >= n);
    let rs = &mut row_sums[..n];
    rs.fill(0.0);
    for j in 0..n {
        let mut k = mat.col_ptr[j];
        let end = mat.col_ptr[j + 1];
        let mut col_sum = 0.0f64;
        if k < end && mat.row_idx[k] == j {
            col_sum += mat.values[k].abs();
            k += 1;
        }
        for idx in k..end {
            let a = mat.values[idx].abs();
            col_sum += a;
            rs[mat.row_idx[idx]] += a;
        }
        rs[j] += col_sum;
    }
    rs.iter().copied().fold(0.0f64, f64::max)
}

#[inline]
fn vec_inf_norm(v: &[f64]) -> f64 {
    let mut m = 0.0f64;
    for &x in v {
        if !x.is_finite() {
            return f64::INFINITY;
        }
        let a = x.abs();
        if a > m {
            m = a;
        }
    }
    m
}

/// Overflow- and underflow-safe Euclidean 2-norm `||v||_2`.
#[inline]
fn l2_norm_safe(v: &[f64]) -> f64 {
    let max_abs = vec_inf_norm(v);
    if max_abs == 0.0 || !max_abs.is_finite() {
        return max_abs;
    }
    let inv = 1.0 / max_abs;
    let mut s0 = 0.0f64;
    let mut s1 = 0.0f64;
    let mut s2 = 0.0f64;
    let mut s3 = 0.0f64;
    let mut chunks = v.chunks_exact(4);
    for c in chunks.by_ref() {
        let a0 = c[0] * inv;
        let a1 = c[1] * inv;
        let a2 = c[2] * inv;
        let a3 = c[3] * inv;
        s0 += a0 * a0;
        s1 += a1 * a1;
        s2 += a2 * a2;
        s3 += a3 * a3;
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for &x in chunks.remainder() {
        let a = x * inv;
        sum += a * a;
    }
    max_abs * sum.sqrt()
}

/// Stable Givens rotation `(c, s, r)` such that `c*a + s*b = r` and `-s*a + c*b = 0`.
#[inline]
fn givens_rotation(a: f64, b: f64) -> (f64, f64, f64) {
    if b == 0.0 {
        (1.0, 0.0, a)
    } else if a == 0.0 {
        (0.0, b.signum(), b.abs())
    } else if b.abs() > a.abs() {
        let t = a / b;
        let u = b.signum() * (1.0 + t * t).sqrt();
        let s = 1.0 / u;
        let c = s * t;
        (c, s, b * u)
    } else {
        let t = b / a;
        let u = a.signum() * (1.0 + t * t).sqrt();
        let c = 1.0 / u;
        let s = c * t;
        (c, s, a * u)
    }
}

/// Overflow- and underflow-safe solver for a symmetric 2x2 pivot block:
///
/// ```text
/// [ d11  d21 ] [ w1 ] = [ z1 ]
/// [ d21  d22 ] [ w2 ]   [ z2 ]
/// ```
///
/// Scales the block and right-hand side by `s = max(|d11|, |d21|, |d22|)` before
/// computing the determinant so extreme exponents cannot spuriously overflow or underflow.
#[inline(always)]
fn solve_2x2_sym(d11: f64, d21: f64, d22: f64, z1: f64, z2: f64) -> (f64, f64) {
    let s = d11.abs().max(d21.abs()).max(d22.abs());
    if s == 0.0 || !s.is_finite() {
        return (0.0, 0.0);
    }

    let a11 = d11 / s;
    let a21 = d21 / s;
    let a22 = d22 / s;
    let det = a11 * a22 - a21 * a21;
    if det == 0.0 || !det.is_finite() {
        return (0.0, 0.0);
    }

    let b1 = z1 / s;
    let b2 = z2 / s;
    let w1 = (a22 * b1 - a21 * b2) / det;
    let w2 = (a11 * b2 - a21 * b1) / det;
    (w1, w2)
}

/// Apply `D^{-1}` to `x1[0..nelim]` in-place (fused right after forward `L11` + `L21`).
#[inline]
fn apply_diag_in_place(f: &FrontFactorData, x1: &mut [f64]) {
    let nelim = f.nelim;
    let mut k = 0;
    while k < nelim {
        match f.pivot_type[k] {
            1 => {
                let d = f.d_diag[k];
                x1[k] = if d == 0.0 { 0.0 } else { x1[k] / d };
                k += 1;
            }
            2 => {
                if k + 1 < nelim {
                    let (w1, w2) =
                        solve_2x2_sym(f.d_diag[k], f.d_sub[k], f.d_diag[k + 1], x1[k], x1[k + 1]);
                    x1[k] = w1;
                    x1[k + 1] = w2;
                    k += 2;
                } else {
                    x1[k] = 0.0;
                    k += 1;
                }
            }
            _ => {
                x1[k] = 0.0;
                k += 1;
            }
        }
    }
}

/// Apply `D^{-1}` to row-major `x1_rm[nelim x nrhs]` in-place.
#[inline]
fn apply_diag_batch_in_place(f: &FrontFactorData, x1_rm: &mut [f64], nrhs: usize) {
    let nelim = f.nelim;
    let mut k = 0;
    while k < nelim {
        match f.pivot_type[k] {
            1 => {
                let d = f.d_diag[k];
                let row = &mut x1_rm[k * nrhs..(k + 1) * nrhs];
                if d == 0.0 {
                    row.fill(0.0);
                } else {
                    for v in row.iter_mut() {
                        *v /= d;
                    }
                }
                k += 1;
            }
            2 => {
                if k + 1 < nelim {
                    let d11 = f.d_diag[k];
                    let d21 = f.d_sub[k];
                    let d22 = f.d_diag[k + 1];
                    let s = d11.abs().max(d21.abs()).max(d22.abs());
                    let (r1, r2) = x1_rm[k * nrhs..(k + 2) * nrhs].split_at_mut(nrhs);
                    if s == 0.0 || !s.is_finite() {
                        r1.fill(0.0);
                        r2.fill(0.0);
                    } else {
                        let a11 = d11 / s;
                        let a21 = d21 / s;
                        let a22 = d22 / s;
                        let det = a11 * a22 - a21 * a21;
                        if det == 0.0 || !det.is_finite() {
                            r1.fill(0.0);
                            r2.fill(0.0);
                        } else {
                            let inv_s = 1.0 / s;
                            let inv_det = 1.0 / det;
                            for r in 0..nrhs {
                                let b1 = r1[r] * inv_s;
                                let b2 = r2[r] * inv_s;
                                r1[r] = (a22 * b1 - a21 * b2) * inv_det;
                                r2[r] = (a11 * b2 - a21 * b1) * inv_det;
                            }
                        }
                    }
                    k += 2;
                } else {
                    x1_rm[k * nrhs..(k + 1) * nrhs].fill(0.0);
                    k += 1;
                }
            }
            _ => {
                x1_rm[k * nrhs..(k + 1) * nrhs].fill(0.0);
                k += 1;
            }
        }
    }
}

// ============================================================================
// AVX-512 Single-RHS & Multi-RHS Kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx512_kernels {
    use std::arch::x86_64::*;

    use super::{BATCH_TN_KC, FWD_ROW_BLOCK};

    /// Computes `dst[0..rows] += L[0..rows, 0..cols] * x[0..cols]` (or `-=` if `SUB == true`).
    /// When `ZERO_INIT == true`, initializes each L1 row block of `dst` to zero immediately
    /// before accumulating (keeping `dst` hot in L1D with zero separate `fill(0.0)` pass).
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemv_n_avx512<const SUB: bool, const ZERO_INIT: bool>(
        rows: usize,
        cols: usize,
        l_base: *const f64,
        ld: usize,
        x: *const f64,
        dst: *mut f64,
    ) {
        if rows == 0 {
            return;
        }
        if cols == 0 {
            if ZERO_INIT {
                unsafe {
                    std::ptr::write_bytes(dst, 0, rows);
                }
            }
            return;
        }
        unsafe {
            let mut i0 = 0usize;
            while i0 < rows {
                let blk = (rows - i0).min(FWD_ROW_BLOCK);
                let d_blk = dst.add(i0);
                let l_blk = l_base.add(i0);

                if ZERO_INIT {
                    let z = _mm512_setzero_pd();
                    let mut zi = 0usize;
                    while zi + 8 <= blk {
                        _mm512_storeu_pd(d_blk.add(zi), z);
                        zi += 8;
                    }
                    let ztail = blk - zi;
                    if ztail > 0 {
                        let mask: __mmask8 = (1u8 << ztail) - 1;
                        _mm512_mask_storeu_pd(d_blk.add(zi), mask, z);
                    }
                }

                let mut j = 0usize;

                // 8-column unrolled pass: loads & stores `dst` ONCE per 8 columns.
                while j + 8 <= cols {
                    let x0 = *x.add(j);
                    let x1 = *x.add(j + 1);
                    let x2 = *x.add(j + 2);
                    let x3 = *x.add(j + 3);
                    let x4 = *x.add(j + 4);
                    let x5 = *x.add(j + 5);
                    let x6 = *x.add(j + 6);
                    let x7 = *x.add(j + 7);

                    let vx0 = _mm512_set1_pd(if SUB { -x0 } else { x0 });
                    let vx1 = _mm512_set1_pd(if SUB { -x1 } else { x1 });
                    let vx2 = _mm512_set1_pd(if SUB { -x2 } else { x2 });
                    let vx3 = _mm512_set1_pd(if SUB { -x3 } else { x3 });
                    let vx4 = _mm512_set1_pd(if SUB { -x4 } else { x4 });
                    let vx5 = _mm512_set1_pd(if SUB { -x5 } else { x5 });
                    let vx6 = _mm512_set1_pd(if SUB { -x6 } else { x6 });
                    let vx7 = _mm512_set1_pd(if SUB { -x7 } else { x7 });

                    let c0 = l_blk.add(j * ld);
                    let c1 = l_blk.add((j + 1) * ld);
                    let c2 = l_blk.add((j + 2) * ld);
                    let c3 = l_blk.add((j + 3) * ld);
                    let c4 = l_blk.add((j + 4) * ld);
                    let c5 = l_blk.add((j + 5) * ld);
                    let c6 = l_blk.add((j + 6) * ld);
                    let c7 = l_blk.add((j + 7) * ld);

                    let mut i = 0usize;
                    while i + 16 <= blk {
                        let mut u0 = _mm512_loadu_pd(d_blk.add(i));
                        let mut u1 = _mm512_loadu_pd(d_blk.add(i + 8));

                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), vx0, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i + 8)), vx0, u1);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), vx1, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i + 8)), vx1, u1);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), vx2, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i + 8)), vx2, u1);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i)), vx3, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i + 8)), vx3, u1);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c4.add(i)), vx4, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c4.add(i + 8)), vx4, u1);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c5.add(i)), vx5, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c5.add(i + 8)), vx5, u1);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c6.add(i)), vx6, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c6.add(i + 8)), vx6, u1);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c7.add(i)), vx7, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c7.add(i + 8)), vx7, u1);

                        _mm512_storeu_pd(d_blk.add(i), u0);
                        _mm512_storeu_pd(d_blk.add(i + 8), u1);
                        i += 16;
                    }
                    if i + 8 <= blk {
                        let mut u0 = _mm512_loadu_pd(d_blk.add(i));
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), vx0, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), vx1, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), vx2, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i)), vx3, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c4.add(i)), vx4, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c5.add(i)), vx5, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c6.add(i)), vx6, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c7.add(i)), vx7, u0);
                        _mm512_storeu_pd(d_blk.add(i), u0);
                        i += 8;
                    }
                    let tail = blk - i;
                    if tail > 0 {
                        let mask: __mmask8 = (1u8 << tail) - 1;
                        let mut u0 = _mm512_maskz_loadu_pd(mask, d_blk.add(i));
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0.add(i)), vx0, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1.add(i)), vx1, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2.add(i)), vx2, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c3.add(i)), vx3, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c4.add(i)), vx4, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c5.add(i)), vx5, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c6.add(i)), vx6, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c7.add(i)), vx7, u0);
                        _mm512_mask_storeu_pd(d_blk.add(i), mask, u0);
                    }

                    j += 8;
                }

                // 4-column unrolled pass: loads & stores `dst` ONCE per 4 columns.
                if j + 4 <= cols {
                    let x0 = *x.add(j);
                    let x1 = *x.add(j + 1);
                    let x2 = *x.add(j + 2);
                    let x3 = *x.add(j + 3);

                    let vx0 = _mm512_set1_pd(if SUB { -x0 } else { x0 });
                    let vx1 = _mm512_set1_pd(if SUB { -x1 } else { x1 });
                    let vx2 = _mm512_set1_pd(if SUB { -x2 } else { x2 });
                    let vx3 = _mm512_set1_pd(if SUB { -x3 } else { x3 });

                    let c0 = l_blk.add(j * ld);
                    let c1 = l_blk.add((j + 1) * ld);
                    let c2 = l_blk.add((j + 2) * ld);
                    let c3 = l_blk.add((j + 3) * ld);

                    let mut i = 0usize;
                    while i + 16 <= blk {
                        let mut u0 = _mm512_loadu_pd(d_blk.add(i));
                        let mut u1 = _mm512_loadu_pd(d_blk.add(i + 8));

                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), vx0, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i + 8)), vx0, u1);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), vx1, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i + 8)), vx1, u1);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), vx2, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i + 8)), vx2, u1);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i)), vx3, u0);
                        u1 = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i + 8)), vx3, u1);

                        _mm512_storeu_pd(d_blk.add(i), u0);
                        _mm512_storeu_pd(d_blk.add(i + 8), u1);
                        i += 16;
                    }
                    if i + 8 <= blk {
                        let mut u0 = _mm512_loadu_pd(d_blk.add(i));
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), vx0, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), vx1, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), vx2, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i)), vx3, u0);
                        _mm512_storeu_pd(d_blk.add(i), u0);
                        i += 8;
                    }
                    let tail = blk - i;
                    if tail > 0 {
                        let mask: __mmask8 = (1u8 << tail) - 1;
                        let mut u0 = _mm512_maskz_loadu_pd(mask, d_blk.add(i));
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0.add(i)), vx0, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1.add(i)), vx1, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2.add(i)), vx2, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c3.add(i)), vx3, u0);
                        _mm512_mask_storeu_pd(d_blk.add(i), mask, u0);
                    }

                    j += 4;
                }

                // Remaining 1..3 columns fused in a single pass over `dst`.
                let rem_cols = cols - j;
                if rem_cols == 3 {
                    let vx0 = _mm512_set1_pd(if SUB { -*x.add(j) } else { *x.add(j) });
                    let vx1 = _mm512_set1_pd(if SUB { -*x.add(j + 1) } else { *x.add(j + 1) });
                    let vx2 = _mm512_set1_pd(if SUB { -*x.add(j + 2) } else { *x.add(j + 2) });
                    let c0 = l_blk.add(j * ld);
                    let c1 = l_blk.add((j + 1) * ld);
                    let c2 = l_blk.add((j + 2) * ld);
                    let mut i = 0usize;
                    while i + 8 <= blk {
                        let mut u0 = _mm512_loadu_pd(d_blk.add(i));
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), vx0, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), vx1, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), vx2, u0);
                        _mm512_storeu_pd(d_blk.add(i), u0);
                        i += 8;
                    }
                    let tail = blk - i;
                    if tail > 0 {
                        let mask: __mmask8 = (1u8 << tail) - 1;
                        let mut u0 = _mm512_maskz_loadu_pd(mask, d_blk.add(i));
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0.add(i)), vx0, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1.add(i)), vx1, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2.add(i)), vx2, u0);
                        _mm512_mask_storeu_pd(d_blk.add(i), mask, u0);
                    }
                } else if rem_cols == 2 {
                    let vx0 = _mm512_set1_pd(if SUB { -*x.add(j) } else { *x.add(j) });
                    let vx1 = _mm512_set1_pd(if SUB { -*x.add(j + 1) } else { *x.add(j + 1) });
                    let c0 = l_blk.add(j * ld);
                    let c1 = l_blk.add((j + 1) * ld);
                    let mut i = 0usize;
                    while i + 8 <= blk {
                        let mut u0 = _mm512_loadu_pd(d_blk.add(i));
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), vx0, u0);
                        u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), vx1, u0);
                        _mm512_storeu_pd(d_blk.add(i), u0);
                        i += 8;
                    }
                    let tail = blk - i;
                    if tail > 0 {
                        let mask: __mmask8 = (1u8 << tail) - 1;
                        let mut u0 = _mm512_maskz_loadu_pd(mask, d_blk.add(i));
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0.add(i)), vx0, u0);
                        u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1.add(i)), vx1, u0);
                        _mm512_mask_storeu_pd(d_blk.add(i), mask, u0);
                    }
                } else if rem_cols == 1 {
                    let x0 = *x.add(j);
                    if x0 != 0.0 {
                        let vx0 = _mm512_set1_pd(if SUB { -x0 } else { x0 });
                        let c0 = l_blk.add(j * ld);
                        let mut i = 0usize;
                        while i + 8 <= blk {
                            let mut u0 = _mm512_loadu_pd(d_blk.add(i));
                            u0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), vx0, u0);
                            _mm512_storeu_pd(d_blk.add(i), u0);
                            i += 8;
                        }
                        let tail = blk - i;
                        if tail > 0 {
                            let mask: __mmask8 = (1u8 << tail) - 1;
                            let mut u0 = _mm512_maskz_loadu_pd(mask, d_blk.add(i));
                            u0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0.add(i)), vx0, u0);
                            _mm512_mask_storeu_pd(d_blk.add(i), mask, u0);
                        }
                    }
                }

                i0 += blk;
            }
        }
    }

    /// Computes `dst[j] -= dot(L[0..rows, j], x[0..rows])` for `j in 0..cols`.
    /// Uses 8-column and 4-column unrolled AVX-512 dot products with dual ZMM accumulators.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemv_t_sub_avx512(
        rows: usize,
        cols: usize,
        l_base: *const f64,
        ld: usize,
        x: *const f64,
        dst: *mut f64,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        unsafe {
            let mut j = 0usize;

            while j + 8 <= cols {
                let c0 = l_base.add(j * ld);
                let c1 = l_base.add((j + 1) * ld);
                let c2 = l_base.add((j + 2) * ld);
                let c3 = l_base.add((j + 3) * ld);
                let c4 = l_base.add((j + 4) * ld);
                let c5 = l_base.add((j + 5) * ld);
                let c6 = l_base.add((j + 6) * ld);
                let c7 = l_base.add((j + 7) * ld);

                let mut a0a = _mm512_setzero_pd();
                let mut a0b = _mm512_setzero_pd();
                let mut a1a = _mm512_setzero_pd();
                let mut a1b = _mm512_setzero_pd();
                let mut a2a = _mm512_setzero_pd();
                let mut a2b = _mm512_setzero_pd();
                let mut a3a = _mm512_setzero_pd();
                let mut a3b = _mm512_setzero_pd();
                let mut a4a = _mm512_setzero_pd();
                let mut a4b = _mm512_setzero_pd();
                let mut a5a = _mm512_setzero_pd();
                let mut a5b = _mm512_setzero_pd();
                let mut a6a = _mm512_setzero_pd();
                let mut a6b = _mm512_setzero_pd();
                let mut a7a = _mm512_setzero_pd();
                let mut a7b = _mm512_setzero_pd();

                let mut i = 0usize;
                while i + 16 <= rows {
                    let xv0 = _mm512_loadu_pd(x.add(i));
                    let xv1 = _mm512_loadu_pd(x.add(i + 8));

                    a0a = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), xv0, a0a);
                    a0b = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i + 8)), xv1, a0b);
                    a1a = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), xv0, a1a);
                    a1b = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i + 8)), xv1, a1b);
                    a2a = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), xv0, a2a);
                    a2b = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i + 8)), xv1, a2b);
                    a3a = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i)), xv0, a3a);
                    a3b = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i + 8)), xv1, a3b);
                    a4a = _mm512_fmadd_pd(_mm512_loadu_pd(c4.add(i)), xv0, a4a);
                    a4b = _mm512_fmadd_pd(_mm512_loadu_pd(c4.add(i + 8)), xv1, a4b);
                    a5a = _mm512_fmadd_pd(_mm512_loadu_pd(c5.add(i)), xv0, a5a);
                    a5b = _mm512_fmadd_pd(_mm512_loadu_pd(c5.add(i + 8)), xv1, a5b);
                    a6a = _mm512_fmadd_pd(_mm512_loadu_pd(c6.add(i)), xv0, a6a);
                    a6b = _mm512_fmadd_pd(_mm512_loadu_pd(c6.add(i + 8)), xv1, a6b);
                    a7a = _mm512_fmadd_pd(_mm512_loadu_pd(c7.add(i)), xv0, a7a);
                    a7b = _mm512_fmadd_pd(_mm512_loadu_pd(c7.add(i + 8)), xv1, a7b);

                    i += 16;
                }
                if i + 8 <= rows {
                    let xv0 = _mm512_loadu_pd(x.add(i));
                    a0a = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), xv0, a0a);
                    a1a = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), xv0, a1a);
                    a2a = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), xv0, a2a);
                    a3a = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i)), xv0, a3a);
                    a4a = _mm512_fmadd_pd(_mm512_loadu_pd(c4.add(i)), xv0, a4a);
                    a5a = _mm512_fmadd_pd(_mm512_loadu_pd(c5.add(i)), xv0, a5a);
                    a6a = _mm512_fmadd_pd(_mm512_loadu_pd(c6.add(i)), xv0, a6a);
                    a7a = _mm512_fmadd_pd(_mm512_loadu_pd(c7.add(i)), xv0, a7a);
                    i += 8;
                }
                let tail = rows - i;
                if tail > 0 {
                    let mask: __mmask8 = (1u8 << tail) - 1;
                    let xv0 = _mm512_maskz_loadu_pd(mask, x.add(i));
                    a0a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0.add(i)), xv0, a0a);
                    a1a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1.add(i)), xv0, a1a);
                    a2a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2.add(i)), xv0, a2a);
                    a3a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c3.add(i)), xv0, a3a);
                    a4a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c4.add(i)), xv0, a4a);
                    a5a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c5.add(i)), xv0, a5a);
                    a6a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c6.add(i)), xv0, a6a);
                    a7a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c7.add(i)), xv0, a7a);
                }

                *dst.add(j) -= _mm512_reduce_add_pd(_mm512_add_pd(a0a, a0b));
                *dst.add(j + 1) -= _mm512_reduce_add_pd(_mm512_add_pd(a1a, a1b));
                *dst.add(j + 2) -= _mm512_reduce_add_pd(_mm512_add_pd(a2a, a2b));
                *dst.add(j + 3) -= _mm512_reduce_add_pd(_mm512_add_pd(a3a, a3b));
                *dst.add(j + 4) -= _mm512_reduce_add_pd(_mm512_add_pd(a4a, a4b));
                *dst.add(j + 5) -= _mm512_reduce_add_pd(_mm512_add_pd(a5a, a5b));
                *dst.add(j + 6) -= _mm512_reduce_add_pd(_mm512_add_pd(a6a, a6b));
                *dst.add(j + 7) -= _mm512_reduce_add_pd(_mm512_add_pd(a7a, a7b));

                j += 8;
            }

            if j + 4 <= cols {
                let c0 = l_base.add(j * ld);
                let c1 = l_base.add((j + 1) * ld);
                let c2 = l_base.add((j + 2) * ld);
                let c3 = l_base.add((j + 3) * ld);

                let mut a0a = _mm512_setzero_pd();
                let mut a0b = _mm512_setzero_pd();
                let mut a1a = _mm512_setzero_pd();
                let mut a1b = _mm512_setzero_pd();
                let mut a2a = _mm512_setzero_pd();
                let mut a2b = _mm512_setzero_pd();
                let mut a3a = _mm512_setzero_pd();
                let mut a3b = _mm512_setzero_pd();

                let mut i = 0usize;
                while i + 16 <= rows {
                    let xv0 = _mm512_loadu_pd(x.add(i));
                    let xv1 = _mm512_loadu_pd(x.add(i + 8));

                    a0a = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), xv0, a0a);
                    a0b = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i + 8)), xv1, a0b);
                    a1a = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), xv0, a1a);
                    a1b = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i + 8)), xv1, a1b);
                    a2a = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), xv0, a2a);
                    a2b = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i + 8)), xv1, a2b);
                    a3a = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i)), xv0, a3a);
                    a3b = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i + 8)), xv1, a3b);

                    i += 16;
                }
                if i + 8 <= rows {
                    let xv0 = _mm512_loadu_pd(x.add(i));
                    a0a = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), xv0, a0a);
                    a1a = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), xv0, a1a);
                    a2a = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), xv0, a2a);
                    a3a = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i)), xv0, a3a);
                    i += 8;
                }
                let tail = rows - i;
                if tail > 0 {
                    let mask: __mmask8 = (1u8 << tail) - 1;
                    let xv0 = _mm512_maskz_loadu_pd(mask, x.add(i));
                    a0a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0.add(i)), xv0, a0a);
                    a1a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1.add(i)), xv0, a1a);
                    a2a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2.add(i)), xv0, a2a);
                    a3a = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c3.add(i)), xv0, a3a);
                }

                *dst.add(j) -= _mm512_reduce_add_pd(_mm512_add_pd(a0a, a0b));
                *dst.add(j + 1) -= _mm512_reduce_add_pd(_mm512_add_pd(a1a, a1b));
                *dst.add(j + 2) -= _mm512_reduce_add_pd(_mm512_add_pd(a2a, a2b));
                *dst.add(j + 3) -= _mm512_reduce_add_pd(_mm512_add_pd(a3a, a3b));

                j += 4;
            }

            let rem_cols = cols - j;
            if rem_cols == 3 {
                let c0 = l_base.add(j * ld);
                let c1 = l_base.add((j + 1) * ld);
                let c2 = l_base.add((j + 2) * ld);
                let mut a0 = _mm512_setzero_pd();
                let mut a1 = _mm512_setzero_pd();
                let mut a2 = _mm512_setzero_pd();
                let mut i = 0usize;
                while i + 8 <= rows {
                    let xv = _mm512_loadu_pd(x.add(i));
                    a0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), xv, a0);
                    a1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), xv, a1);
                    a2 = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), xv, a2);
                    i += 8;
                }
                let tail = rows - i;
                if tail > 0 {
                    let mask: __mmask8 = (1u8 << tail) - 1;
                    let xv = _mm512_maskz_loadu_pd(mask, x.add(i));
                    a0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0.add(i)), xv, a0);
                    a1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1.add(i)), xv, a1);
                    a2 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2.add(i)), xv, a2);
                }
                *dst.add(j) -= _mm512_reduce_add_pd(a0);
                *dst.add(j + 1) -= _mm512_reduce_add_pd(a1);
                *dst.add(j + 2) -= _mm512_reduce_add_pd(a2);
            } else if rem_cols == 2 {
                let c0 = l_base.add(j * ld);
                let c1 = l_base.add((j + 1) * ld);
                let mut a0 = _mm512_setzero_pd();
                let mut a1 = _mm512_setzero_pd();
                let mut i = 0usize;
                while i + 8 <= rows {
                    let xv = _mm512_loadu_pd(x.add(i));
                    a0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), xv, a0);
                    a1 = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), xv, a1);
                    i += 8;
                }
                let tail = rows - i;
                if tail > 0 {
                    let mask: __mmask8 = (1u8 << tail) - 1;
                    let xv = _mm512_maskz_loadu_pd(mask, x.add(i));
                    a0 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0.add(i)), xv, a0);
                    a1 = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1.add(i)), xv, a1);
                }
                *dst.add(j) -= _mm512_reduce_add_pd(a0);
                *dst.add(j + 1) -= _mm512_reduce_add_pd(a1);
            } else if rem_cols == 1 {
                let c0 = l_base.add(j * ld);
                let mut a0 = _mm512_setzero_pd();
                let mut a1 = _mm512_setzero_pd();
                let mut i = 0usize;
                while i + 16 <= rows {
                    a0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), _mm512_loadu_pd(x.add(i)), a0);
                    a1 = _mm512_fmadd_pd(
                        _mm512_loadu_pd(c0.add(i + 8)),
                        _mm512_loadu_pd(x.add(i + 8)),
                        a1,
                    );
                    i += 16;
                }
                if i + 8 <= rows {
                    a0 = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), _mm512_loadu_pd(x.add(i)), a0);
                    i += 8;
                }
                let tail = rows - i;
                if tail > 0 {
                    let mask: __mmask8 = (1u8 << tail) - 1;
                    a0 = _mm512_fmadd_pd(
                        _mm512_maskz_loadu_pd(mask, c0.add(i)),
                        _mm512_maskz_loadu_pd(mask, x.add(i)),
                        a0,
                    );
                }
                *dst.add(j) -= _mm512_reduce_add_pd(_mm512_add_pd(a0, a1));
            }
        }
    }

    /// 4-column unrolled AVX-512 unit lower-triangular solve on a small diagonal block.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn trsv_lower_diag_block_avx512(
        n: usize,
        l_diag: *const f64,
        ld: usize,
        x: *mut f64,
    ) {
        unsafe {
            let mut j = 0usize;
            while j + 4 <= n {
                let c0 = l_diag.add(j * ld);
                let c1 = l_diag.add((j + 1) * ld);
                let c2 = l_diag.add((j + 2) * ld);
                let c3 = l_diag.add((j + 3) * ld);

                let x0 = *x.add(j);
                let x1 = *x.add(j + 1) - *c0.add(j + 1) * x0;
                let x2 = *x.add(j + 2) - *c0.add(j + 2) * x0 - *c1.add(j + 2) * x1;
                let x3 =
                    *x.add(j + 3) - *c0.add(j + 3) * x0 - *c1.add(j + 3) * x1 - *c2.add(j + 3) * x2;
                *x.add(j + 1) = x1;
                *x.add(j + 2) = x2;
                *x.add(j + 3) = x3;

                let start = j + 4;
                if start < n {
                    let vx0 = _mm512_set1_pd(-x0);
                    let vx1 = _mm512_set1_pd(-x1);
                    let vx2 = _mm512_set1_pd(-x2);
                    let vx3 = _mm512_set1_pd(-x3);
                    let mut i = start;
                    while i + 8 <= n {
                        let mut u = _mm512_loadu_pd(x.add(i));
                        u = _mm512_fmadd_pd(_mm512_loadu_pd(c0.add(i)), vx0, u);
                        u = _mm512_fmadd_pd(_mm512_loadu_pd(c1.add(i)), vx1, u);
                        u = _mm512_fmadd_pd(_mm512_loadu_pd(c2.add(i)), vx2, u);
                        u = _mm512_fmadd_pd(_mm512_loadu_pd(c3.add(i)), vx3, u);
                        _mm512_storeu_pd(x.add(i), u);
                        i += 8;
                    }
                    let tail = n - i;
                    if tail > 0 {
                        let mask: __mmask8 = (1u8 << tail) - 1;
                        let mut u = _mm512_maskz_loadu_pd(mask, x.add(i));
                        u = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c0.add(i)), vx0, u);
                        u = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c1.add(i)), vx1, u);
                        u = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c2.add(i)), vx2, u);
                        u = _mm512_fmadd_pd(_mm512_maskz_loadu_pd(mask, c3.add(i)), vx3, u);
                        _mm512_mask_storeu_pd(x.add(i), mask, u);
                    }
                }
                j += 4;
            }
            while j < n {
                let xj = *x.add(j);
                let cj = l_diag.add(j * ld);
                for i in (j + 1)..n {
                    *x.add(i) -= *cj.add(i) * xj;
                }
                j += 1;
            }
        }
    }

    /// 4-column unrolled AVX-512 unit upper-triangular (`L^T`) solve on a small diagonal block.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn trsv_upper_t_diag_block_avx512(
        n: usize,
        l_diag: *const f64,
        ld: usize,
        x: *mut f64,
    ) {
        unsafe {
            let mut rem = n;
            while rem >= 4 {
                let j = rem - 4;
                let start = rem;
                let tail_len = n - start;
                if tail_len > 0 {
                    gemv_t_sub_avx512(
                        tail_len,
                        4,
                        l_diag.add(j * ld + start),
                        ld,
                        x.add(start),
                        x.add(j),
                    );
                }
                let c0 = l_diag.add(j * ld);
                let c1 = l_diag.add((j + 1) * ld);
                let c2 = l_diag.add((j + 2) * ld);

                let x3 = *x.add(j + 3);
                let x2 = *x.add(j + 2) - *c2.add(j + 3) * x3;
                let x1 = *x.add(j + 1) - *c1.add(j + 2) * x2 - *c1.add(j + 3) * x3;
                let x0 =
                    *x.add(j) - *c0.add(j + 1) * x1 - *c0.add(j + 2) * x2 - *c0.add(j + 3) * x3;
                *x.add(j + 2) = x2;
                *x.add(j + 1) = x1;
                *x.add(j) = x0;
                rem -= 4;
            }
            for j in (0..rem).rev() {
                let start = j + 1;
                let tail_len = n - start;
                if tail_len > 0 {
                    gemv_t_sub_avx512(
                        tail_len,
                        1,
                        l_diag.add(j * ld + start),
                        ld,
                        x.add(start),
                        x.add(j),
                    );
                }
            }
        }
    }

    // ---- AVX-512 Multi-RHS Backward `GEMM_TN` Microkernels ----

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn tn_micro_3x8(
        k: usize,
        l0: *const f64,
        l1: *const f64,
        l2: *const f64,
        x2_base: *const f64,
        ld_x2: usize,
        dst_rm: *mut f64,
        dst_stride: usize,
    ) {
        unsafe {
            let x0 = x2_base;
            let x1 = x2_base.add(ld_x2);
            let x2 = x2_base.add(2 * ld_x2);
            let x3 = x2_base.add(3 * ld_x2);
            let x4 = x2_base.add(4 * ld_x2);
            let x5 = x2_base.add(5 * ld_x2);
            let x6 = x2_base.add(6 * ld_x2);
            let x7 = x2_base.add(7 * ld_x2);

            let mut c00 = _mm512_setzero_pd();
            let mut c01 = _mm512_setzero_pd();
            let mut c02 = _mm512_setzero_pd();
            let mut c03 = _mm512_setzero_pd();
            let mut c04 = _mm512_setzero_pd();
            let mut c05 = _mm512_setzero_pd();
            let mut c06 = _mm512_setzero_pd();
            let mut c07 = _mm512_setzero_pd();

            let mut c10 = _mm512_setzero_pd();
            let mut c11 = _mm512_setzero_pd();
            let mut c12 = _mm512_setzero_pd();
            let mut c13 = _mm512_setzero_pd();
            let mut c14 = _mm512_setzero_pd();
            let mut c15 = _mm512_setzero_pd();
            let mut c16 = _mm512_setzero_pd();
            let mut c17 = _mm512_setzero_pd();

            let mut c20 = _mm512_setzero_pd();
            let mut c21 = _mm512_setzero_pd();
            let mut c22 = _mm512_setzero_pd();
            let mut c23 = _mm512_setzero_pd();
            let mut c24 = _mm512_setzero_pd();
            let mut c25 = _mm512_setzero_pd();
            let mut c26 = _mm512_setzero_pd();
            let mut c27 = _mm512_setzero_pd();

            let mut i = 0usize;
            while i + 8 <= k {
                let vl0 = _mm512_loadu_pd(l0.add(i));
                let vl1 = _mm512_loadu_pd(l1.add(i));
                let vl2 = _mm512_loadu_pd(l2.add(i));

                let vx = _mm512_loadu_pd(x0.add(i));
                c00 = _mm512_fmadd_pd(vl0, vx, c00);
                c10 = _mm512_fmadd_pd(vl1, vx, c10);
                c20 = _mm512_fmadd_pd(vl2, vx, c20);

                let vx = _mm512_loadu_pd(x1.add(i));
                c01 = _mm512_fmadd_pd(vl0, vx, c01);
                c11 = _mm512_fmadd_pd(vl1, vx, c11);
                c21 = _mm512_fmadd_pd(vl2, vx, c21);

                let vx = _mm512_loadu_pd(x2.add(i));
                c02 = _mm512_fmadd_pd(vl0, vx, c02);
                c12 = _mm512_fmadd_pd(vl1, vx, c12);
                c22 = _mm512_fmadd_pd(vl2, vx, c22);

                let vx = _mm512_loadu_pd(x3.add(i));
                c03 = _mm512_fmadd_pd(vl0, vx, c03);
                c13 = _mm512_fmadd_pd(vl1, vx, c13);
                c23 = _mm512_fmadd_pd(vl2, vx, c23);

                let vx = _mm512_loadu_pd(x4.add(i));
                c04 = _mm512_fmadd_pd(vl0, vx, c04);
                c14 = _mm512_fmadd_pd(vl1, vx, c14);
                c24 = _mm512_fmadd_pd(vl2, vx, c24);

                let vx = _mm512_loadu_pd(x5.add(i));
                c05 = _mm512_fmadd_pd(vl0, vx, c05);
                c15 = _mm512_fmadd_pd(vl1, vx, c15);
                c25 = _mm512_fmadd_pd(vl2, vx, c25);

                let vx = _mm512_loadu_pd(x6.add(i));
                c06 = _mm512_fmadd_pd(vl0, vx, c06);
                c16 = _mm512_fmadd_pd(vl1, vx, c16);
                c26 = _mm512_fmadd_pd(vl2, vx, c26);

                let vx = _mm512_loadu_pd(x7.add(i));
                c07 = _mm512_fmadd_pd(vl0, vx, c07);
                c17 = _mm512_fmadd_pd(vl1, vx, c17);
                c27 = _mm512_fmadd_pd(vl2, vx, c27);

                i += 8;
            }
            let tail = k - i;
            if tail > 0 {
                let mask: __mmask8 = (1u8 << tail) - 1;
                let vl0 = _mm512_maskz_loadu_pd(mask, l0.add(i));
                let vl1 = _mm512_maskz_loadu_pd(mask, l1.add(i));
                let vl2 = _mm512_maskz_loadu_pd(mask, l2.add(i));

                let vx = _mm512_maskz_loadu_pd(mask, x0.add(i));
                c00 = _mm512_fmadd_pd(vl0, vx, c00);
                c10 = _mm512_fmadd_pd(vl1, vx, c10);
                c20 = _mm512_fmadd_pd(vl2, vx, c20);

                let vx = _mm512_maskz_loadu_pd(mask, x1.add(i));
                c01 = _mm512_fmadd_pd(vl0, vx, c01);
                c11 = _mm512_fmadd_pd(vl1, vx, c11);
                c21 = _mm512_fmadd_pd(vl2, vx, c21);

                let vx = _mm512_maskz_loadu_pd(mask, x2.add(i));
                c02 = _mm512_fmadd_pd(vl0, vx, c02);
                c12 = _mm512_fmadd_pd(vl1, vx, c12);
                c22 = _mm512_fmadd_pd(vl2, vx, c22);

                let vx = _mm512_maskz_loadu_pd(mask, x3.add(i));
                c03 = _mm512_fmadd_pd(vl0, vx, c03);
                c13 = _mm512_fmadd_pd(vl1, vx, c13);
                c23 = _mm512_fmadd_pd(vl2, vx, c23);

                let vx = _mm512_maskz_loadu_pd(mask, x4.add(i));
                c04 = _mm512_fmadd_pd(vl0, vx, c04);
                c14 = _mm512_fmadd_pd(vl1, vx, c14);
                c24 = _mm512_fmadd_pd(vl2, vx, c24);

                let vx = _mm512_maskz_loadu_pd(mask, x5.add(i));
                c05 = _mm512_fmadd_pd(vl0, vx, c05);
                c15 = _mm512_fmadd_pd(vl1, vx, c15);
                c25 = _mm512_fmadd_pd(vl2, vx, c25);

                let vx = _mm512_maskz_loadu_pd(mask, x6.add(i));
                c06 = _mm512_fmadd_pd(vl0, vx, c06);
                c16 = _mm512_fmadd_pd(vl1, vx, c16);
                c26 = _mm512_fmadd_pd(vl2, vx, c26);

                let vx = _mm512_maskz_loadu_pd(mask, x7.add(i));
                c07 = _mm512_fmadd_pd(vl0, vx, c07);
                c17 = _mm512_fmadd_pd(vl1, vx, c17);
                c27 = _mm512_fmadd_pd(vl2, vx, c27);
            }

            let d0 = dst_rm;
            let d1 = dst_rm.add(dst_stride);
            let d2 = dst_rm.add(2 * dst_stride);

            *d0.add(0) -= _mm512_reduce_add_pd(c00);
            *d0.add(1) -= _mm512_reduce_add_pd(c01);
            *d0.add(2) -= _mm512_reduce_add_pd(c02);
            *d0.add(3) -= _mm512_reduce_add_pd(c03);
            *d0.add(4) -= _mm512_reduce_add_pd(c04);
            *d0.add(5) -= _mm512_reduce_add_pd(c05);
            *d0.add(6) -= _mm512_reduce_add_pd(c06);
            *d0.add(7) -= _mm512_reduce_add_pd(c07);

            *d1.add(0) -= _mm512_reduce_add_pd(c10);
            *d1.add(1) -= _mm512_reduce_add_pd(c11);
            *d1.add(2) -= _mm512_reduce_add_pd(c12);
            *d1.add(3) -= _mm512_reduce_add_pd(c13);
            *d1.add(4) -= _mm512_reduce_add_pd(c14);
            *d1.add(5) -= _mm512_reduce_add_pd(c15);
            *d1.add(6) -= _mm512_reduce_add_pd(c16);
            *d1.add(7) -= _mm512_reduce_add_pd(c17);

            *d2.add(0) -= _mm512_reduce_add_pd(c20);
            *d2.add(1) -= _mm512_reduce_add_pd(c21);
            *d2.add(2) -= _mm512_reduce_add_pd(c22);
            *d2.add(3) -= _mm512_reduce_add_pd(c23);
            *d2.add(4) -= _mm512_reduce_add_pd(c24);
            *d2.add(5) -= _mm512_reduce_add_pd(c25);
            *d2.add(6) -= _mm512_reduce_add_pd(c26);
            *d2.add(7) -= _mm512_reduce_add_pd(c27);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn tn_micro_4x4(
        k: usize,
        l0: *const f64,
        l1: *const f64,
        l2: *const f64,
        l3: *const f64,
        x2_base: *const f64,
        ld_x2: usize,
        dst_rm: *mut f64,
        dst_stride: usize,
    ) {
        unsafe {
            let x0 = x2_base;
            let x1 = x2_base.add(ld_x2);
            let x2 = x2_base.add(2 * ld_x2);
            let x3 = x2_base.add(3 * ld_x2);

            let mut c00 = _mm512_setzero_pd();
            let mut c01 = _mm512_setzero_pd();
            let mut c02 = _mm512_setzero_pd();
            let mut c03 = _mm512_setzero_pd();

            let mut c10 = _mm512_setzero_pd();
            let mut c11 = _mm512_setzero_pd();
            let mut c12 = _mm512_setzero_pd();
            let mut c13 = _mm512_setzero_pd();

            let mut c20 = _mm512_setzero_pd();
            let mut c21 = _mm512_setzero_pd();
            let mut c22 = _mm512_setzero_pd();
            let mut c23 = _mm512_setzero_pd();

            let mut c30 = _mm512_setzero_pd();
            let mut c31 = _mm512_setzero_pd();
            let mut c32 = _mm512_setzero_pd();
            let mut c33 = _mm512_setzero_pd();

            let mut i = 0usize;
            while i + 8 <= k {
                let vl0 = _mm512_loadu_pd(l0.add(i));
                let vl1 = _mm512_loadu_pd(l1.add(i));
                let vl2 = _mm512_loadu_pd(l2.add(i));
                let vl3 = _mm512_loadu_pd(l3.add(i));

                let vx = _mm512_loadu_pd(x0.add(i));
                c00 = _mm512_fmadd_pd(vl0, vx, c00);
                c10 = _mm512_fmadd_pd(vl1, vx, c10);
                c20 = _mm512_fmadd_pd(vl2, vx, c20);
                c30 = _mm512_fmadd_pd(vl3, vx, c30);

                let vx = _mm512_loadu_pd(x1.add(i));
                c01 = _mm512_fmadd_pd(vl0, vx, c01);
                c11 = _mm512_fmadd_pd(vl1, vx, c11);
                c21 = _mm512_fmadd_pd(vl2, vx, c21);
                c31 = _mm512_fmadd_pd(vl3, vx, c31);

                let vx = _mm512_loadu_pd(x2.add(i));
                c02 = _mm512_fmadd_pd(vl0, vx, c02);
                c12 = _mm512_fmadd_pd(vl1, vx, c12);
                c22 = _mm512_fmadd_pd(vl2, vx, c22);
                c32 = _mm512_fmadd_pd(vl3, vx, c32);

                let vx = _mm512_loadu_pd(x3.add(i));
                c03 = _mm512_fmadd_pd(vl0, vx, c03);
                c13 = _mm512_fmadd_pd(vl1, vx, c13);
                c23 = _mm512_fmadd_pd(vl2, vx, c23);
                c33 = _mm512_fmadd_pd(vl3, vx, c33);

                i += 8;
            }
            let tail = k - i;
            if tail > 0 {
                let mask: __mmask8 = (1u8 << tail) - 1;
                let vl0 = _mm512_maskz_loadu_pd(mask, l0.add(i));
                let vl1 = _mm512_maskz_loadu_pd(mask, l1.add(i));
                let vl2 = _mm512_maskz_loadu_pd(mask, l2.add(i));
                let vl3 = _mm512_maskz_loadu_pd(mask, l3.add(i));

                let vx = _mm512_maskz_loadu_pd(mask, x0.add(i));
                c00 = _mm512_fmadd_pd(vl0, vx, c00);
                c10 = _mm512_fmadd_pd(vl1, vx, c10);
                c20 = _mm512_fmadd_pd(vl2, vx, c20);
                c30 = _mm512_fmadd_pd(vl3, vx, c30);

                let vx = _mm512_maskz_loadu_pd(mask, x1.add(i));
                c01 = _mm512_fmadd_pd(vl0, vx, c01);
                c11 = _mm512_fmadd_pd(vl1, vx, c11);
                c21 = _mm512_fmadd_pd(vl2, vx, c21);
                c31 = _mm512_fmadd_pd(vl3, vx, c31);

                let vx = _mm512_maskz_loadu_pd(mask, x2.add(i));
                c02 = _mm512_fmadd_pd(vl0, vx, c02);
                c12 = _mm512_fmadd_pd(vl1, vx, c12);
                c22 = _mm512_fmadd_pd(vl2, vx, c22);
                c32 = _mm512_fmadd_pd(vl3, vx, c32);

                let vx = _mm512_maskz_loadu_pd(mask, x3.add(i));
                c03 = _mm512_fmadd_pd(vl0, vx, c03);
                c13 = _mm512_fmadd_pd(vl1, vx, c13);
                c23 = _mm512_fmadd_pd(vl2, vx, c23);
                c33 = _mm512_fmadd_pd(vl3, vx, c33);
            }

            let d0 = dst_rm;
            let d1 = dst_rm.add(dst_stride);
            let d2 = dst_rm.add(2 * dst_stride);
            let d3 = dst_rm.add(3 * dst_stride);

            *d0.add(0) -= _mm512_reduce_add_pd(c00);
            *d0.add(1) -= _mm512_reduce_add_pd(c01);
            *d0.add(2) -= _mm512_reduce_add_pd(c02);
            *d0.add(3) -= _mm512_reduce_add_pd(c03);

            *d1.add(0) -= _mm512_reduce_add_pd(c10);
            *d1.add(1) -= _mm512_reduce_add_pd(c11);
            *d1.add(2) -= _mm512_reduce_add_pd(c12);
            *d1.add(3) -= _mm512_reduce_add_pd(c13);

            *d2.add(0) -= _mm512_reduce_add_pd(c20);
            *d2.add(1) -= _mm512_reduce_add_pd(c21);
            *d2.add(2) -= _mm512_reduce_add_pd(c22);
            *d2.add(3) -= _mm512_reduce_add_pd(c23);

            *d3.add(0) -= _mm512_reduce_add_pd(c30);
            *d3.add(1) -= _mm512_reduce_add_pd(c31);
            *d3.add(2) -= _mm512_reduce_add_pd(c32);
            *d3.add(3) -= _mm512_reduce_add_pd(c33);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn tn_micro_1x8(
        k: usize,
        l0: *const f64,
        x2_base: *const f64,
        ld_x2: usize,
        dst_rm: *mut f64,
    ) {
        unsafe {
            let x0 = x2_base;
            let x1 = x2_base.add(ld_x2);
            let x2 = x2_base.add(2 * ld_x2);
            let x3 = x2_base.add(3 * ld_x2);
            let x4 = x2_base.add(4 * ld_x2);
            let x5 = x2_base.add(5 * ld_x2);
            let x6 = x2_base.add(6 * ld_x2);
            let x7 = x2_base.add(7 * ld_x2);

            let mut c0 = _mm512_setzero_pd();
            let mut c1 = _mm512_setzero_pd();
            let mut c2 = _mm512_setzero_pd();
            let mut c3 = _mm512_setzero_pd();
            let mut c4 = _mm512_setzero_pd();
            let mut c5 = _mm512_setzero_pd();
            let mut c6 = _mm512_setzero_pd();
            let mut c7 = _mm512_setzero_pd();

            let mut i = 0usize;
            while i + 8 <= k {
                let vl = _mm512_loadu_pd(l0.add(i));
                c0 = _mm512_fmadd_pd(vl, _mm512_loadu_pd(x0.add(i)), c0);
                c1 = _mm512_fmadd_pd(vl, _mm512_loadu_pd(x1.add(i)), c1);
                c2 = _mm512_fmadd_pd(vl, _mm512_loadu_pd(x2.add(i)), c2);
                c3 = _mm512_fmadd_pd(vl, _mm512_loadu_pd(x3.add(i)), c3);
                c4 = _mm512_fmadd_pd(vl, _mm512_loadu_pd(x4.add(i)), c4);
                c5 = _mm512_fmadd_pd(vl, _mm512_loadu_pd(x5.add(i)), c5);
                c6 = _mm512_fmadd_pd(vl, _mm512_loadu_pd(x6.add(i)), c6);
                c7 = _mm512_fmadd_pd(vl, _mm512_loadu_pd(x7.add(i)), c7);
                i += 8;
            }
            let tail = k - i;
            if tail > 0 {
                let mask: __mmask8 = (1u8 << tail) - 1;
                let vl = _mm512_maskz_loadu_pd(mask, l0.add(i));
                c0 = _mm512_fmadd_pd(vl, _mm512_maskz_loadu_pd(mask, x0.add(i)), c0);
                c1 = _mm512_fmadd_pd(vl, _mm512_maskz_loadu_pd(mask, x1.add(i)), c1);
                c2 = _mm512_fmadd_pd(vl, _mm512_maskz_loadu_pd(mask, x2.add(i)), c2);
                c3 = _mm512_fmadd_pd(vl, _mm512_maskz_loadu_pd(mask, x3.add(i)), c3);
                c4 = _mm512_fmadd_pd(vl, _mm512_maskz_loadu_pd(mask, x4.add(i)), c4);
                c5 = _mm512_fmadd_pd(vl, _mm512_maskz_loadu_pd(mask, x5.add(i)), c5);
                c6 = _mm512_fmadd_pd(vl, _mm512_maskz_loadu_pd(mask, x6.add(i)), c6);
                c7 = _mm512_fmadd_pd(vl, _mm512_maskz_loadu_pd(mask, x7.add(i)), c7);
            }

            *dst_rm.add(0) -= _mm512_reduce_add_pd(c0);
            *dst_rm.add(1) -= _mm512_reduce_add_pd(c1);
            *dst_rm.add(2) -= _mm512_reduce_add_pd(c2);
            *dst_rm.add(3) -= _mm512_reduce_add_pd(c3);
            *dst_rm.add(4) -= _mm512_reduce_add_pd(c4);
            *dst_rm.add(5) -= _mm512_reduce_add_pd(c5);
            *dst_rm.add(6) -= _mm512_reduce_add_pd(c6);
            *dst_rm.add(7) -= _mm512_reduce_add_pd(c7);
        }
    }

    /// Computes `dst_rm[0..m_cols, 0..nrhs] -= L[0..k, 0..m_cols]^T * X2_cm[0..k, 0..nrhs]`.
    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_tn_sub_avx512(
        k: usize,
        m_cols: usize,
        nrhs: usize,
        l_base: *const f64,
        ld_l: usize,
        x2_cm: *const f64,
        ld_x2: usize,
        dst_rm: *mut f64,
        dst_stride: usize,
    ) {
        if k == 0 || m_cols == 0 || nrhs == 0 {
            return;
        }
        unsafe {
            let k_step = if nrhs > 8 { BATCH_TN_KC } else { k };
            let mut k0 = 0usize;
            while k0 < k {
                let kb = (k - k0).min(k_step);
                let l_k = l_base.add(k0);
                let x_k = x2_cm.add(k0);

                let mut r = 0usize;
                while r + 8 <= nrhs {
                    let xr = x_k.add(r * ld_x2);
                    let mut j = 0usize;
                    while j + 3 <= m_cols {
                        tn_micro_3x8(
                            kb,
                            l_k.add(j * ld_l),
                            l_k.add((j + 1) * ld_l),
                            l_k.add((j + 2) * ld_l),
                            xr,
                            ld_x2,
                            dst_rm.add(j * dst_stride + r),
                            dst_stride,
                        );
                        j += 3;
                    }
                    while j < m_cols {
                        tn_micro_1x8(
                            kb,
                            l_k.add(j * ld_l),
                            xr,
                            ld_x2,
                            dst_rm.add(j * dst_stride + r),
                        );
                        j += 1;
                    }
                    r += 8;
                }
                if r + 4 <= nrhs {
                    let xr = x_k.add(r * ld_x2);
                    let mut j = 0usize;
                    while j + 4 <= m_cols {
                        tn_micro_4x4(
                            kb,
                            l_k.add(j * ld_l),
                            l_k.add((j + 1) * ld_l),
                            l_k.add((j + 2) * ld_l),
                            l_k.add((j + 3) * ld_l),
                            xr,
                            ld_x2,
                            dst_rm.add(j * dst_stride + r),
                            dst_stride,
                        );
                        j += 4;
                    }
                    while j < m_cols {
                        let lj = l_k.add(j * ld_l);
                        let d_row = dst_rm.add(j * dst_stride + r);
                        for rr in 0..4 {
                            let xcol = xr.add(rr * ld_x2);
                            let mut acc = _mm512_setzero_pd();
                            let mut i = 0usize;
                            while i + 8 <= kb {
                                acc = _mm512_fmadd_pd(
                                    _mm512_loadu_pd(lj.add(i)),
                                    _mm512_loadu_pd(xcol.add(i)),
                                    acc,
                                );
                                i += 8;
                            }
                            let tail = kb - i;
                            if tail > 0 {
                                let mask: __mmask8 = (1u8 << tail) - 1;
                                acc = _mm512_fmadd_pd(
                                    _mm512_maskz_loadu_pd(mask, lj.add(i)),
                                    _mm512_maskz_loadu_pd(mask, xcol.add(i)),
                                    acc,
                                );
                            }
                            *d_row.add(rr) -= _mm512_reduce_add_pd(acc);
                        }
                        j += 1;
                    }
                    r += 4;
                }
                while r < nrhs {
                    let xcol = x_k.add(r * ld_x2);
                    for j in 0..m_cols {
                        let lj = l_k.add(j * ld_l);
                        let mut acc = _mm512_setzero_pd();
                        let mut i = 0usize;
                        while i + 8 <= kb {
                            acc = _mm512_fmadd_pd(
                                _mm512_loadu_pd(lj.add(i)),
                                _mm512_loadu_pd(xcol.add(i)),
                                acc,
                            );
                            i += 8;
                        }
                        let tail = kb - i;
                        if tail > 0 {
                            let mask: __mmask8 = (1u8 << tail) - 1;
                            acc = _mm512_fmadd_pd(
                                _mm512_maskz_loadu_pd(mask, lj.add(i)),
                                _mm512_maskz_loadu_pd(mask, xcol.add(i)),
                                acc,
                            );
                        }
                        *dst_rm.add(j * dst_stride + r) -= _mm512_reduce_add_pd(acc);
                    }
                    r += 1;
                }

                k0 += kb;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn batch_fwd_small_direct_avx512(
        rows: usize,
        cols: usize,
        nrhs: usize,
        l_base: *const f64,
        ld: usize,
        x1_rm: *const f64,
        row_indices: *const usize,
        y_rm: *mut f64,
    ) {
        unsafe {
            for i in 0..rows {
                let y_row = y_rm.add(*row_indices.add(i) * nrhs);
                let mut r = 0usize;
                while r + 8 <= nrhs {
                    let mut acc = _mm512_loadu_pd(y_row.add(r));
                    for j in 0..cols {
                        let vl = _mm512_set1_pd(*l_base.add(j * ld + i));
                        let vx = _mm512_loadu_pd(x1_rm.add(j * nrhs + r));
                        acc = _mm512_fnmadd_pd(vl, vx, acc);
                    }
                    _mm512_storeu_pd(y_row.add(r), acc);
                    r += 8;
                }
                let tail = nrhs - r;
                if tail > 0 {
                    let mask: __mmask8 = (1u8 << tail) - 1;
                    let mut acc = _mm512_maskz_loadu_pd(mask, y_row.add(r));
                    for j in 0..cols {
                        let vl = _mm512_set1_pd(*l_base.add(j * ld + i));
                        let vx = _mm512_maskz_loadu_pd(mask, x1_rm.add(j * nrhs + r));
                        acc = _mm512_fnmadd_pd(vl, vx, acc);
                    }
                    _mm512_mask_storeu_pd(y_row.add(r), mask, acc);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn trsm_lower_diag_block_avx512(
        n: usize,
        nrhs: usize,
        l_diag: *const f64,
        ld: usize,
        x_rm: *mut f64,
    ) {
        unsafe {
            for j in 0..n {
                let cj = l_diag.add(j * ld);
                let xj_row = x_rm.add(j * nrhs);
                let mut r = 0usize;
                while r + 8 <= nrhs {
                    let vxj = _mm512_loadu_pd(xj_row.add(r));
                    for i in (j + 1)..n {
                        let vl = _mm512_set1_pd(*cj.add(i));
                        let xi_ptr = x_rm.add(i * nrhs + r);
                        let vxi = _mm512_loadu_pd(xi_ptr);
                        _mm512_storeu_pd(xi_ptr, _mm512_fnmadd_pd(vl, vxj, vxi));
                    }
                    r += 8;
                }
                let tail = nrhs - r;
                if tail > 0 {
                    let mask: __mmask8 = (1u8 << tail) - 1;
                    let vxj = _mm512_maskz_loadu_pd(mask, xj_row.add(r));
                    for i in (j + 1)..n {
                        let vl = _mm512_set1_pd(*cj.add(i));
                        let xi_ptr = x_rm.add(i * nrhs + r);
                        let vxi = _mm512_maskz_loadu_pd(mask, xi_ptr);
                        _mm512_mask_storeu_pd(xi_ptr, mask, _mm512_fnmadd_pd(vl, vxj, vxi));
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn batch_nelim1_fwd_avx512(
        m: usize,
        nrhs: usize,
        l_panel: *const f64,
        rows: *const usize,
        x0: *const f64,
        y_rm: *mut f64,
    ) {
        unsafe {
            let mut r = 0usize;
            while r + 8 <= nrhs {
                let vx0 = _mm512_loadu_pd(x0.add(r));
                for k in 1..m {
                    let vl = _mm512_set1_pd(*l_panel.add(k));
                    let dst = y_rm.add(*rows.add(k) * nrhs + r);
                    let vy = _mm512_loadu_pd(dst);
                    _mm512_storeu_pd(dst, _mm512_fnmadd_pd(vl, vx0, vy));
                }
                r += 8;
            }
            let tail = nrhs - r;
            if tail > 0 {
                let mask: __mmask8 = (1u8 << tail) - 1;
                let vx0 = _mm512_maskz_loadu_pd(mask, x0.add(r));
                for k in 1..m {
                    let vl = _mm512_set1_pd(*l_panel.add(k));
                    let dst = y_rm.add(*rows.add(k) * nrhs + r);
                    let vy = _mm512_maskz_loadu_pd(mask, dst);
                    _mm512_mask_storeu_pd(dst, mask, _mm512_fnmadd_pd(vl, vx0, vy));
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn batch_nelim1_bwd_avx512(
        m: usize,
        nrhs: usize,
        l_panel: *const f64,
        rows: *const usize,
        y_rm: *mut f64,
        r0: usize,
    ) {
        unsafe {
            let y0 = y_rm.add(r0 * nrhs);
            let mut r = 0usize;
            while r + 8 <= nrhs {
                let mut acc = _mm512_loadu_pd(y0.add(r));
                for k in 1..m {
                    let vl = _mm512_set1_pd(*l_panel.add(k));
                    let vy = _mm512_loadu_pd(y_rm.add(*rows.add(k) * nrhs + r));
                    acc = _mm512_fnmadd_pd(vl, vy, acc);
                }
                _mm512_storeu_pd(y0.add(r), acc);
                r += 8;
            }
            let tail = nrhs - r;
            if tail > 0 {
                let mask: __mmask8 = (1u8 << tail) - 1;
                let mut acc = _mm512_maskz_loadu_pd(mask, y0.add(r));
                for k in 1..m {
                    let vl = _mm512_set1_pd(*l_panel.add(k));
                    let vy = _mm512_maskz_loadu_pd(mask, y_rm.add(*rows.add(k) * nrhs + r));
                    acc = _mm512_fnmadd_pd(vl, vy, acc);
                }
                _mm512_mask_storeu_pd(y0.add(r), mask, acc);
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn trsm_upper_t_diag_block_avx512(
        n: usize,
        nrhs: usize,
        l_diag: *const f64,
        ld: usize,
        x_rm: *mut f64,
    ) {
        unsafe {
            for j in (0..n).rev() {
                let cj = l_diag.add(j * ld);
                let xj_row = x_rm.add(j * nrhs);
                let mut r = 0usize;
                while r + 8 <= nrhs {
                    let mut acc = _mm512_loadu_pd(xj_row.add(r));
                    for i in (j + 1)..n {
                        let vl = _mm512_set1_pd(*cj.add(i));
                        let vxi = _mm512_loadu_pd(x_rm.add(i * nrhs + r));
                        acc = _mm512_fnmadd_pd(vl, vxi, acc);
                    }
                    _mm512_storeu_pd(xj_row.add(r), acc);
                    r += 8;
                }
                let tail = nrhs - r;
                if tail > 0 {
                    let mask: __mmask8 = (1u8 << tail) - 1;
                    let mut acc = _mm512_maskz_loadu_pd(mask, xj_row.add(r));
                    for i in (j + 1)..n {
                        let vl = _mm512_set1_pd(*cj.add(i));
                        let vxi = _mm512_maskz_loadu_pd(mask, x_rm.add(i * nrhs + r));
                        acc = _mm512_fnmadd_pd(vl, vxi, acc);
                    }
                    _mm512_mask_storeu_pd(xj_row.add(r), mask, acc);
                }
            }
        }
    }
}

// ============================================================================
// AVX2 Fallback Kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2_kernels {
    use std::arch::x86_64::*;

    use super::FWD_ROW_BLOCK;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemv_n_avx2<const SUB: bool>(
        rows: usize,
        cols: usize,
        l_base: *const f64,
        ld: usize,
        x: *const f64,
        dst: *mut f64,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        unsafe {
            let mut i0 = 0usize;
            while i0 < rows {
                let blk = (rows - i0).min(FWD_ROW_BLOCK);
                let d_blk = dst.add(i0);
                let l_blk = l_base.add(i0);

                let mut j = 0usize;
                while j + 4 <= cols {
                    let s0 = if SUB { -*x.add(j) } else { *x.add(j) };
                    let s1 = if SUB { -*x.add(j + 1) } else { *x.add(j + 1) };
                    let s2 = if SUB { -*x.add(j + 2) } else { *x.add(j + 2) };
                    let s3 = if SUB { -*x.add(j + 3) } else { *x.add(j + 3) };

                    let vx0 = _mm256_set1_pd(s0);
                    let vx1 = _mm256_set1_pd(s1);
                    let vx2 = _mm256_set1_pd(s2);
                    let vx3 = _mm256_set1_pd(s3);

                    let c0 = l_blk.add(j * ld);
                    let c1 = l_blk.add((j + 1) * ld);
                    let c2 = l_blk.add((j + 2) * ld);
                    let c3 = l_blk.add((j + 3) * ld);

                    let mut i = 0usize;
                    while i + 4 <= blk {
                        let mut u = _mm256_loadu_pd(d_blk.add(i));
                        u = _mm256_fmadd_pd(_mm256_loadu_pd(c0.add(i)), vx0, u);
                        u = _mm256_fmadd_pd(_mm256_loadu_pd(c1.add(i)), vx1, u);
                        u = _mm256_fmadd_pd(_mm256_loadu_pd(c2.add(i)), vx2, u);
                        u = _mm256_fmadd_pd(_mm256_loadu_pd(c3.add(i)), vx3, u);
                        _mm256_storeu_pd(d_blk.add(i), u);
                        i += 4;
                    }
                    while i < blk {
                        let mut u = *d_blk.add(i);
                        u = (*c0.add(i)).mul_add(s0, u);
                        u = (*c1.add(i)).mul_add(s1, u);
                        u = (*c2.add(i)).mul_add(s2, u);
                        u = (*c3.add(i)).mul_add(s3, u);
                        *d_blk.add(i) = u;
                        i += 1;
                    }
                    j += 4;
                }
                while j < cols {
                    let s0 = if SUB { -*x.add(j) } else { *x.add(j) };
                    let vx0 = _mm256_set1_pd(s0);
                    let c0 = l_blk.add(j * ld);
                    let mut i = 0usize;
                    while i + 4 <= blk {
                        let mut u = _mm256_loadu_pd(d_blk.add(i));
                        u = _mm256_fmadd_pd(_mm256_loadu_pd(c0.add(i)), vx0, u);
                        _mm256_storeu_pd(d_blk.add(i), u);
                        i += 4;
                    }
                    while i < blk {
                        *d_blk.add(i) = (*c0.add(i)).mul_add(s0, *d_blk.add(i));
                        i += 1;
                    }
                    j += 1;
                }
                i0 += blk;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum256(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd(v, 1);
        let lo = _mm256_castpd256_pd128(v);
        let sum2 = _mm_add_pd(lo, hi);
        let shuf = _mm_unpackhi_pd(sum2, sum2);
        _mm_cvtsd_f64(_mm_add_sd(sum2, shuf))
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemv_t_sub_avx2(
        rows: usize,
        cols: usize,
        l_base: *const f64,
        ld: usize,
        x: *const f64,
        dst: *mut f64,
    ) {
        if rows == 0 || cols == 0 {
            return;
        }
        unsafe {
            let mut j = 0usize;
            while j + 4 <= cols {
                let c0 = l_base.add(j * ld);
                let c1 = l_base.add((j + 1) * ld);
                let c2 = l_base.add((j + 2) * ld);
                let c3 = l_base.add((j + 3) * ld);

                let mut a0 = _mm256_setzero_pd();
                let mut a1 = _mm256_setzero_pd();
                let mut a2 = _mm256_setzero_pd();
                let mut a3 = _mm256_setzero_pd();

                let mut i = 0usize;
                while i + 4 <= rows {
                    let xv = _mm256_loadu_pd(x.add(i));
                    a0 = _mm256_fmadd_pd(_mm256_loadu_pd(c0.add(i)), xv, a0);
                    a1 = _mm256_fmadd_pd(_mm256_loadu_pd(c1.add(i)), xv, a1);
                    a2 = _mm256_fmadd_pd(_mm256_loadu_pd(c2.add(i)), xv, a2);
                    a3 = _mm256_fmadd_pd(_mm256_loadu_pd(c3.add(i)), xv, a3);
                    i += 4;
                }
                let mut s0 = hsum256(a0);
                let mut s1 = hsum256(a1);
                let mut s2 = hsum256(a2);
                let mut s3 = hsum256(a3);
                while i < rows {
                    let xv = *x.add(i);
                    s0 = (*c0.add(i)).mul_add(xv, s0);
                    s1 = (*c1.add(i)).mul_add(xv, s1);
                    s2 = (*c2.add(i)).mul_add(xv, s2);
                    s3 = (*c3.add(i)).mul_add(xv, s3);
                    i += 1;
                }
                *dst.add(j) -= s0;
                *dst.add(j + 1) -= s1;
                *dst.add(j + 2) -= s2;
                *dst.add(j + 3) -= s3;
                j += 4;
            }
            while j < cols {
                let c0 = l_base.add(j * ld);
                let mut a0 = _mm256_setzero_pd();
                let mut i = 0usize;
                while i + 4 <= rows {
                    a0 = _mm256_fmadd_pd(_mm256_loadu_pd(c0.add(i)), _mm256_loadu_pd(x.add(i)), a0);
                    i += 4;
                }
                let mut s0 = hsum256(a0);
                while i < rows {
                    s0 = (*c0.add(i)).mul_add(*x.add(i), s0);
                    i += 1;
                }
                *dst.add(j) -= s0;
                j += 1;
            }
        }
    }
}

// ============================================================================
// Scalar Fallback Kernels & Runtime Dispatchers
// ============================================================================

unsafe fn gemv_n_scalar<const SUB: bool>(
    rows: usize,
    cols: usize,
    l_base: *const f64,
    ld: usize,
    x: *const f64,
    dst: *mut f64,
) {
    unsafe {
        let mut j = 0usize;
        while j + 4 <= cols {
            let s0 = if SUB { -*x.add(j) } else { *x.add(j) };
            let s1 = if SUB { -*x.add(j + 1) } else { *x.add(j + 1) };
            let s2 = if SUB { -*x.add(j + 2) } else { *x.add(j + 2) };
            let s3 = if SUB { -*x.add(j + 3) } else { *x.add(j + 3) };
            let c0 = l_base.add(j * ld);
            let c1 = l_base.add((j + 1) * ld);
            let c2 = l_base.add((j + 2) * ld);
            let c3 = l_base.add((j + 3) * ld);
            for i in 0..rows {
                let mut u = *dst.add(i);
                u += *c0.add(i) * s0;
                u += *c1.add(i) * s1;
                u += *c2.add(i) * s2;
                u += *c3.add(i) * s3;
                *dst.add(i) = u;
            }
            j += 4;
        }
        while j < cols {
            let s0 = if SUB { -*x.add(j) } else { *x.add(j) };
            let c0 = l_base.add(j * ld);
            for i in 0..rows {
                *dst.add(i) += *c0.add(i) * s0;
            }
            j += 1;
        }
    }
}

unsafe fn gemv_t_sub_scalar(
    rows: usize,
    cols: usize,
    l_base: *const f64,
    ld: usize,
    x: *const f64,
    dst: *mut f64,
) {
    unsafe {
        for j in 0..cols {
            let c0 = l_base.add(j * ld);
            let mut sum = 0.0;
            for i in 0..rows {
                sum += *c0.add(i) * *x.add(i);
            }
            *dst.add(j) -= sum;
        }
    }
}

#[inline]
unsafe fn gemv_n_dispatch<const SUB: bool, const ZERO_INIT: bool>(
    level: SimdLevel,
    rows: usize,
    cols: usize,
    l_base: *const f64,
    ld: usize,
    x: *const f64,
    dst: *mut f64,
) {
    unsafe {
        match level {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => {
                avx512_kernels::gemv_n_avx512::<SUB, ZERO_INIT>(rows, cols, l_base, ld, x, dst)
            }
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => {
                if ZERO_INIT {
                    std::ptr::write_bytes(dst, 0, rows);
                }
                avx2_kernels::gemv_n_avx2::<SUB>(rows, cols, l_base, ld, x, dst)
            }
            _ => {
                if ZERO_INIT {
                    std::ptr::write_bytes(dst, 0, rows);
                }
                gemv_n_scalar::<SUB>(rows, cols, l_base, ld, x, dst)
            }
        }
    }
}

#[inline]
unsafe fn gemv_t_sub_dispatch(
    level: SimdLevel,
    rows: usize,
    cols: usize,
    l_base: *const f64,
    ld: usize,
    x: *const f64,
    dst: *mut f64,
) {
    unsafe {
        match level {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => avx512_kernels::gemv_t_sub_avx512(rows, cols, l_base, ld, x, dst),
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx2 => avx2_kernels::gemv_t_sub_avx2(rows, cols, l_base, ld, x, dst),
            _ => gemv_t_sub_scalar(rows, cols, l_base, ld, x, dst),
        }
    }
}

#[inline]
unsafe fn trsv_lower_diag_dispatch(
    level: SimdLevel,
    n: usize,
    l_diag: *const f64,
    ld: usize,
    x: *mut f64,
) {
    unsafe {
        match level {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => avx512_kernels::trsv_lower_diag_block_avx512(n, l_diag, ld, x),
            _ => {
                for j in 0..n {
                    let xj = *x.add(j);
                    if xj != 0.0 {
                        let cj = l_diag.add(j * ld);
                        for i in (j + 1)..n {
                            *x.add(i) -= *cj.add(i) * xj;
                        }
                    }
                }
            }
        }
    }
}

#[inline]
unsafe fn trsv_upper_t_diag_dispatch(
    level: SimdLevel,
    n: usize,
    l_diag: *const f64,
    ld: usize,
    x: *mut f64,
) {
    unsafe {
        match level {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => avx512_kernels::trsv_upper_t_diag_block_avx512(n, l_diag, ld, x),
            _ => {
                for j in (0..n).rev() {
                    let start = j + 1;
                    if start < n {
                        gemv_t_sub_dispatch(
                            level,
                            n - start,
                            1,
                            l_diag.add(j * ld + start),
                            ld,
                            x.add(start),
                            x.add(j),
                        );
                    }
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_tn_sub_dispatch(
    level: SimdLevel,
    k: usize,
    m_cols: usize,
    nrhs: usize,
    l_base: *const f64,
    ld_l: usize,
    x2_cm: *const f64,
    ld_x2: usize,
    dst_rm: *mut f64,
    dst_stride: usize,
) {
    unsafe {
        match level {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => avx512_kernels::gemm_tn_sub_avx512(
                k, m_cols, nrhs, l_base, ld_l, x2_cm, ld_x2, dst_rm, dst_stride,
            ),
            _ => {
                for j in 0..m_cols {
                    let lj = l_base.add(j * ld_l);
                    let d_row = dst_rm.add(j * dst_stride);
                    for r in 0..nrhs {
                        let xcol = x2_cm.add(r * ld_x2);
                        let mut sum = 0.0;
                        for i in 0..k {
                            sum += *lj.add(i) * *xcol.add(i);
                        }
                        *d_row.add(r) -= sum;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Blocked `L11` / `L11^T` + Single-RHS Front Drivers
// ============================================================================

fn solve_l11_forward_single(
    level: SimdLevel,
    nelim: usize,
    m: usize,
    l_panel: &[f64],
    x1: &mut [f64],
    pool: Option<&DagThreadPool>,
) {
    if nelim <= 1 {
        return;
    }
    let l_ptr = l_panel.as_ptr();
    let x_ptr = x1.as_mut_ptr();

    let mut b0 = 0usize;
    while b0 < nelim {
        let nb = (nelim - b0).min(TRSV_NB);
        let b1 = b0 + nb;
        unsafe {
            trsv_lower_diag_dispatch(level, nb, l_ptr.add(b0 * m + b0), m, x_ptr.add(b0));
        }
        let rem_rows = nelim - b1;
        if rem_rows > 0 {
            let work = rem_rows * nb;
            if let Some(p) = pool
                && p.num_threads() > 1
                && work >= L11_INTRA_PAR_THRESHOLD
                && rem_rows >= 64
            {
                let row_chunk = choose_fwd_row_chunk(rem_rows, p.num_threads());
                let nchunks = rem_rows.div_ceil(row_chunk);
                let lp = SyncPtr(unsafe { l_ptr.add(b0 * m + b1) });
                let xp = SyncPtr(unsafe { x_ptr.add(b0) as *const f64 });
                let dp = SyncMutPtr(unsafe { x_ptr.add(b1) });
                p.parallel_for(nchunks, |ci| {
                    let r0 = ci * row_chunk;
                    let rlen = (rem_rows - r0).min(row_chunk);
                    unsafe {
                        gemv_n_dispatch::<true, false>(
                            level,
                            rlen,
                            nb,
                            lp.ptr().add(r0),
                            m,
                            xp.ptr(),
                            dp.ptr().add(r0),
                        );
                    }
                });
            } else {
                unsafe {
                    gemv_n_dispatch::<true, false>(
                        level,
                        rem_rows,
                        nb,
                        l_ptr.add(b0 * m + b1),
                        m,
                        x_ptr.add(b0),
                        x_ptr.add(b1),
                    );
                }
            }
        }
        b0 = b1;
    }
}

fn solve_l11_backward_single(
    level: SimdLevel,
    nelim: usize,
    m: usize,
    l_panel: &[f64],
    x_local: &mut [f64],
    pool: Option<&DagThreadPool>,
) {
    if nelim <= 1 {
        return;
    }
    let l_ptr = l_panel.as_ptr();
    let x_ptr = x_local.as_mut_ptr();

    let mut b1 = nelim;
    while b1 > 0 {
        let nb = b1.min(TRSV_NB);
        let b0 = b1 - nb;
        let below = nelim - b1;
        if below > 0 {
            let work = below * nb;
            if let Some(p) = pool
                && p.num_threads() > 1
                && work >= L11_INTRA_PAR_THRESHOLD
                && nb >= 16
            {
                let col_chunk = choose_bwd_col_chunk(nb, p.num_threads());
                let nchunks = nb.div_ceil(col_chunk);
                let lp = SyncPtr(unsafe { l_ptr.add(b0 * m + b1) });
                let xp = SyncPtr(unsafe { x_ptr.add(b1) as *const f64 });
                let dp = SyncMutPtr(unsafe { x_ptr.add(b0) });
                p.parallel_for(nchunks, |ci| {
                    let c0 = ci * col_chunk;
                    let clen = (nb - c0).min(col_chunk);
                    unsafe {
                        gemv_t_sub_dispatch(
                            level,
                            below,
                            clen,
                            lp.ptr().add(c0 * m),
                            m,
                            xp.ptr(),
                            dp.ptr().add(c0),
                        );
                    }
                });
            } else {
                unsafe {
                    gemv_t_sub_dispatch(
                        level,
                        below,
                        nb,
                        l_ptr.add(b0 * m + b1),
                        m,
                        x_ptr.add(b1),
                        x_ptr.add(b0),
                    );
                }
            }
        }
        unsafe {
            trsv_upper_t_diag_dispatch(level, nb, l_ptr.add(b0 * m + b0), m, x_ptr.add(b0));
        }
        b1 = b0;
    }
}

/// Forward + fused diagonal step for a single front (single-RHS), writing directly into `y`.
#[inline]
fn forward_front_single(
    level: SimdLevel,
    f: &FrontFactorData,
    y: &mut [f64],
    front_buf: &mut [f64],
    pool: Option<&DagThreadPool>,
    par_threshold: usize,
) {
    let nelim = f.nelim;
    if nelim == 0 {
        return;
    }
    let m = f.front_size;
    let rows = &f.front_rows[..m];
    let l_panel = &f.l_panel[..nelim * m];

    // Zero-buffer fast path for `nelim == 1` with fused `D^{-1}`.
    if nelim == 1 {
        let r0 = rows[0];
        let x0 = y[r0];
        if x0 != 0.0 {
            for k in 1..m {
                y[rows[k]] -= l_panel[k] * x0;
            }
            y[r0] = if f.pivot_type[0] == 1 {
                let d = f.d_diag[0];
                if d == 0.0 { 0.0 } else { x0 / d }
            } else {
                0.0
            };
        } else if f.pivot_type[0] != 1 {
            y[r0] = 0.0;
        }
        return;
    }

    // Zero-buffer fast path for `nelim == 2` with register-resident `x0, x1` and fused `D^{-1}`.
    if nelim == 2 {
        let r0 = rows[0];
        let r1 = rows[1];
        let x0 = y[r0];
        let x1 = y[r1] - l_panel[1] * x0;
        if x0 != 0.0 || x1 != 0.0 {
            let c0 = &l_panel[..m];
            let c1 = &l_panel[m..2 * m];
            for k in 2..m {
                y[rows[k]] -= c0[k] * x0 + c1[k] * x1;
            }
        }
        let mut x_pair = [x0, x1];
        apply_diag_in_place(f, &mut x_pair);
        y[r0] = x_pair[0];
        y[r1] = x_pair[1];
        return;
    }

    let (x1, upd) = front_buf[..m].split_at_mut(nelim);

    for j in 0..nelim {
        x1[j] = y[rows[j]];
    }

    solve_l11_forward_single(level, nelim, m, l_panel, x1, pool);

    let rem = m - nelim;
    if rem > 0 {
        let panel_work = m * nelim;
        if let Some(p) = pool
            && p.num_threads() > 1
            && panel_work >= par_threshold
            && rem >= 64
        {
            let row_chunk = choose_fwd_row_chunk(rem, p.num_threads());
            let nchunks = rem.div_ceil(row_chunk);
            let lp = SyncPtr(unsafe { l_panel.as_ptr().add(nelim) });
            let xp = SyncPtr(x1.as_ptr());
            let up = SyncMutPtr(upd.as_mut_ptr());
            p.parallel_for(nchunks, |ci| {
                let r0 = ci * row_chunk;
                let rlen = (rem - r0).min(row_chunk);
                unsafe {
                    gemv_n_dispatch::<false, true>(
                        level,
                        rlen,
                        nelim,
                        lp.ptr().add(r0),
                        m,
                        xp.ptr(),
                        up.ptr().add(r0),
                    );
                }
            });
        } else {
            unsafe {
                gemv_n_dispatch::<false, true>(
                    level,
                    rem,
                    nelim,
                    l_panel.as_ptr().add(nelim),
                    m,
                    x1.as_ptr(),
                    upd.as_mut_ptr(),
                );
            }
        }
        for k in 0..rem {
            y[rows[nelim + k]] -= upd[k];
        }
    }

    // Fused diagonal solve `D w_1 = x_1` in L1 cache and scatter back to `y`.
    apply_diag_in_place(f, x1);
    for j in 0..nelim {
        y[rows[j]] = x1[j];
    }
}

/// Forward + fused diagonal step inside a parallel subtree owning `[col_lo, col_hi)`.
#[inline]
fn forward_front_single_subtree(
    level: SimdLevel,
    f: &FrontFactorData,
    col_lo: usize,
    col_len: usize,
    y_sub: &mut [f64],
    front_buf: &mut [f64],
    ext_updates: &mut Vec<(u32, f64)>,
) {
    let nelim = f.nelim;
    if nelim == 0 {
        return;
    }
    let m = f.front_size;
    let rows = &f.front_rows[..m];
    let l_panel = &f.l_panel[..nelim * m];

    if nelim == 1 {
        let r0 = rows[0] - col_lo;
        let x0 = y_sub[r0];
        if x0 != 0.0 {
            for k in 1..m {
                let r = rows[k];
                let delta = l_panel[k] * x0;
                let off = r.wrapping_sub(col_lo);
                if off < col_len {
                    y_sub[off] -= delta;
                } else {
                    ext_updates.push((r as u32, delta));
                }
            }
            y_sub[r0] = if f.pivot_type[0] == 1 {
                let d = f.d_diag[0];
                if d == 0.0 { 0.0 } else { x0 / d }
            } else {
                0.0
            };
        } else if f.pivot_type[0] != 1 {
            y_sub[r0] = 0.0;
        }
        return;
    }

    if nelim == 2 {
        let r0 = rows[0] - col_lo;
        let r1 = rows[1] - col_lo;
        let x0 = y_sub[r0];
        let x1 = y_sub[r1] - l_panel[1] * x0;
        if x0 != 0.0 || x1 != 0.0 {
            let c0 = &l_panel[..m];
            let c1 = &l_panel[m..2 * m];
            for k in 2..m {
                let r = rows[k];
                let delta = c0[k] * x0 + c1[k] * x1;
                let off = r.wrapping_sub(col_lo);
                if off < col_len {
                    y_sub[off] -= delta;
                } else {
                    ext_updates.push((r as u32, delta));
                }
            }
        }
        let mut x_pair = [x0, x1];
        apply_diag_in_place(f, &mut x_pair);
        y_sub[r0] = x_pair[0];
        y_sub[r1] = x_pair[1];
        return;
    }

    let (x1, upd) = front_buf[..m].split_at_mut(nelim);
    for j in 0..nelim {
        x1[j] = y_sub[rows[j] - col_lo];
    }

    solve_l11_forward_single(level, nelim, m, l_panel, x1, None);

    let rem = m - nelim;
    if rem > 0 {
        unsafe {
            gemv_n_dispatch::<false, true>(
                level,
                rem,
                nelim,
                l_panel.as_ptr().add(nelim),
                m,
                x1.as_ptr(),
                upd.as_mut_ptr(),
            );
        }
        for k in 0..rem {
            let r = rows[nelim + k];
            let off = r.wrapping_sub(col_lo);
            if off < col_len {
                y_sub[off] -= upd[k];
            } else {
                ext_updates.push((r as u32, upd[k]));
            }
        }
    }

    apply_diag_in_place(f, x1);
    for j in 0..nelim {
        y_sub[rows[j] - col_lo] = x1[j];
    }
}

/// Backward step `L^T v = w` for a single front (single-RHS).
#[inline]
unsafe fn backward_front_single_raw(
    level: SimdLevel,
    f: &FrontFactorData,
    y_ptr: *mut f64,
    front_buf: &mut [f64],
    pool: Option<&DagThreadPool>,
    par_threshold: usize,
) {
    let nelim = f.nelim;
    if nelim == 0 {
        return;
    }
    let m = f.front_size;
    let rows = &f.front_rows[..m];
    let l_panel = &f.l_panel[..nelim * m];

    unsafe {
        if nelim == 1 {
            let r0 = rows[0];
            let mut sum = *y_ptr.add(r0);
            for k in 1..m {
                sum -= l_panel[k] * *y_ptr.add(rows[k]);
            }
            *y_ptr.add(r0) = sum;
            return;
        }

        if nelim == 2 {
            let r0 = rows[0];
            let r1 = rows[1];
            let mut s0 = *y_ptr.add(r0);
            let mut s1 = *y_ptr.add(r1);
            let c0 = &l_panel[..m];
            let c1 = &l_panel[m..2 * m];
            for k in 2..m {
                let yk = *y_ptr.add(rows[k]);
                s0 -= c0[k] * yk;
                s1 -= c1[k] * yk;
            }
            s0 -= c0[1] * s1;
            *y_ptr.add(r1) = s1;
            *y_ptr.add(r0) = s0;
            return;
        }

        let x_local = &mut front_buf[..m];
        for i in 0..m {
            x_local[i] = *y_ptr.add(rows[i]);
        }

        let rem = m - nelim;
        if rem > 0 {
            let panel_work = m * nelim;
            if let Some(p) = pool
                && p.num_threads() > 1
                && panel_work >= par_threshold
                && nelim >= 16
            {
                let col_chunk = choose_bwd_col_chunk(nelim, p.num_threads());
                let nchunks = nelim.div_ceil(col_chunk);
                let lp = SyncPtr(l_panel.as_ptr().add(nelim));
                let xp = SyncPtr(x_local.as_ptr().add(nelim));
                let dp = SyncMutPtr(x_local.as_mut_ptr());
                p.parallel_for(nchunks, |ci| {
                    let c0 = ci * col_chunk;
                    let clen = (nelim - c0).min(col_chunk);
                    gemv_t_sub_dispatch(
                        level,
                        rem,
                        clen,
                        lp.ptr().add(c0 * m),
                        m,
                        xp.ptr(),
                        dp.ptr().add(c0),
                    );
                });
            } else {
                gemv_t_sub_dispatch(
                    level,
                    rem,
                    nelim,
                    l_panel.as_ptr().add(nelim),
                    m,
                    x_local.as_ptr().add(nelim),
                    x_local.as_mut_ptr(),
                );
            }
        }

        solve_l11_backward_single(level, nelim, m, l_panel, x_local, pool);

        for j in 0..nelim {
            *y_ptr.add(rows[j]) = x_local[j];
        }
    }
}

// ============================================================================
// Tree Partitioning for Two-Level Parallel Solve (`SolvePlan`)
// ============================================================================

#[derive(Clone, Debug)]
struct SubtreeRange {
    front_lo: usize,
    front_hi: usize,
    col_lo: usize,
    col_hi: usize,
    max_front: usize,
    work: usize,
}

#[derive(Clone, Debug)]
struct TaskGroup {
    subtrees: Vec<SubtreeRange>,
    max_front: usize,
    total_work: usize,
}

/// Precomputed two-level parallel execution plan (disjoint subtree groups + top trunk).
///
/// Computing a plan is `O(num_supernodes)` and can be reused across repeated solves.
/// Zero-allocation forward `L` + fused `D^{-1}` for parallel leaf subtrees and top-tree
/// depth-level waves: updates disjoint local rows in `y` directly and accumulates ancestor
/// top-tree updates into thread-private dense `my_p_acc` (indexed by `p_row_id[r]`, zero atomics).
#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn forward_front_single_pacc(
    level: SimdLevel,
    f: &FrontFactorData,
    y_ptr: *mut f64,
    front_buf: &mut [f64],
    p_row_id: &[u32],
    my_p_acc: *mut f64,
) {
    let nelim = f.nelim;
    if nelim == 0 {
        return;
    }
    let m = f.front_size;
    let rows = &f.front_rows[..m];
    let l_panel = &f.l_panel[..nelim * m];

    if nelim == 1 {
        let r0 = unsafe { *rows.get_unchecked(0) };
        let x0 = unsafe { *y_ptr.add(r0) };
        if x0 != 0.0 {
            for k in 1..m {
                let r = unsafe { *rows.get_unchecked(k) };
                let delta = unsafe { *l_panel.get_unchecked(k) } * x0;
                let pid = unsafe { *p_row_id.get_unchecked(r) };
                if pid == u32::MAX {
                    unsafe {
                        *y_ptr.add(r) -= delta;
                    }
                } else {
                    unsafe {
                        *my_p_acc.add(pid as usize) += delta;
                    }
                }
            }
            unsafe {
                *y_ptr.add(r0) = if f.pivot_type[0] == 1 {
                    let d = f.d_diag[0];
                    if d == 0.0 { 0.0 } else { x0 / d }
                } else {
                    0.0
                };
            }
        } else if f.pivot_type[0] != 1 {
            unsafe {
                *y_ptr.add(r0) = 0.0;
            }
        }
        return;
    }

    if nelim == 2 {
        let r0 = unsafe { *rows.get_unchecked(0) };
        let r1 = unsafe { *rows.get_unchecked(1) };
        let x0 = unsafe { *y_ptr.add(r0) };
        let x1 = unsafe { *y_ptr.add(r1) } - unsafe { *l_panel.get_unchecked(1) } * x0;
        if x0 != 0.0 || x1 != 0.0 {
            let c0 = &l_panel[..m];
            let c1 = &l_panel[m..2 * m];
            for k in 2..m {
                let r = unsafe { *rows.get_unchecked(k) };
                let delta =
                    unsafe { *c0.get_unchecked(k) } * x0 + unsafe { *c1.get_unchecked(k) } * x1;
                let pid = unsafe { *p_row_id.get_unchecked(r) };
                if pid == u32::MAX {
                    unsafe {
                        *y_ptr.add(r) -= delta;
                    }
                } else {
                    unsafe {
                        *my_p_acc.add(pid as usize) += delta;
                    }
                }
            }
        }
        let mut x_pair = [x0, x1];
        apply_diag_in_place(f, &mut x_pair);
        unsafe {
            *y_ptr.add(r0) = x_pair[0];
            *y_ptr.add(r1) = x_pair[1];
        }
        return;
    }

    let (x1, upd) = front_buf[..m].split_at_mut(nelim);
    for j in 0..nelim {
        x1[j] = unsafe { *y_ptr.add(*rows.get_unchecked(j)) };
    }
    solve_l11_forward_single(level, nelim, m, l_panel, x1, None);
    let rem = m - nelim;
    if rem > 0 {
        unsafe {
            gemv_n_dispatch::<false, true>(
                level,
                rem,
                nelim,
                l_panel.as_ptr().add(nelim),
                m,
                x1.as_ptr(),
                upd.as_mut_ptr(),
            );
        }
        for k in 0..rem {
            let r = unsafe { *rows.get_unchecked(nelim + k) };
            let delta = unsafe { *upd.get_unchecked(k) };
            let pid = unsafe { *p_row_id.get_unchecked(r) };
            if pid == u32::MAX {
                unsafe {
                    *y_ptr.add(r) -= delta;
                }
            } else {
                unsafe {
                    *my_p_acc.add(pid as usize) += delta;
                }
            }
        }
    }
    apply_diag_in_place(f, x1);
    for j in 0..nelim {
        unsafe {
            *y_ptr.add(*rows.get_unchecked(j)) = x1[j];
        }
    }
}

#[derive(Clone, Debug)]
pub struct SolvePlan {
    factor_id: u64,
    groups: Vec<TaskGroup>,
    sched_order: Vec<usize>,
    trunk: Vec<usize>,
    /// Top-tree (`trunk`) nodes grouped by tree depth (`0` = roots, `1` = children of roots, ...).
    /// All sibling nodes in `top_levels[d]` belong to strictly disjoint subtrees.
    top_levels: Vec<Vec<usize>>,
    /// Total panel work (`sum(front_size * nelim)`) per depth level in `top_levels`.
    top_level_work: Vec<u64>,
    /// Number of `p_orig_row` entries strictly shallower than depth `d` (`p_row_prefix[0] == 0`).
    p_row_prefix: Vec<usize>,
    /// Maps global permuted row index `r` to dense top-tree accumulator slot (`u32::MAX` for
    /// rows owned exclusively by one leaf subtree).
    p_row_id: Vec<u32>,
    /// Dense list of top-tree eliminated row indices ordered by increasing tree depth.
    p_orig_row: Vec<usize>,
    /// True when dense `par_p_acc` + `top_levels` wavefront path is valid and within L3 cap.
    use_pacc_waves: bool,
    max_front: usize,
    use_tree_par: bool,
}

impl SolvePlan {
    /// Builds a balanced two-level parallel solve plan for `(factor, sym, num_threads)`.
    pub fn build(factor: &NumericFactor, sym: &SymbolicAnalysis, num_threads: usize) -> Self {
        let factor_id = factor.factor_id;
        if factor.compact.is_some() {
            return Self {
                factor_id,
                groups: Vec::new(),
                sched_order: Vec::new(),
                trunk: Vec::new(),
                top_levels: Vec::new(),
                top_level_work: Vec::new(),
                p_row_prefix: Vec::new(),
                p_row_id: Vec::new(),
                p_orig_row: Vec::new(),
                use_pacc_waves: false,
                max_front: factor_max_front(factor),
                use_tree_par: false,
            };
        }
        let num_sn = factor.fronts.len();
        if num_threads <= 1 || num_sn <= 1 || sym.sn_parent.len() != num_sn {
            let max_front = factor_max_front(factor);
            return Self {
                factor_id,
                groups: Vec::new(),
                sched_order: Vec::new(),
                trunk: (0..num_sn).collect(),
                top_levels: Vec::new(),
                top_level_work: Vec::new(),
                p_row_prefix: Vec::new(),
                p_row_id: Vec::new(),
                p_orig_row: Vec::new(),
                use_pacc_waves: false,
                max_front,
                use_tree_par: false,
            };
        }

        #[derive(Clone, Copy)]
        struct NodeMeta {
            local_work: u64,
            sub_work: u64,
            sub_lo: u32,
            sub_count: u32,
            sub_max_f: u32,
            min_elim_row: u32,
            max_elim_row: u32,
        }

        let mut meta = Vec::with_capacity(num_sn);
        let mut total_work = 0u64;
        let mut max_front = 0usize;
        let mut valid_postorder = true;

        for s in 0..num_sn {
            let f = &factor.fronts[s];
            let m = f.front_size;
            let nelim = f.nelim;
            max_front = max_front.max(m);
            let local_work = (m * nelim) as u64;
            total_work += local_work;

            let mut min_r = u32::MAX;
            let mut max_r = 0u32;
            for &r in &f.front_rows[..nelim] {
                let ru = r as u32;
                if ru < min_r {
                    min_r = ru;
                }
                if ru > max_r {
                    max_r = ru;
                }
            }

            let mut w = local_work;
            let mut lo = s as u32;
            let mut cnt = 1u32;
            let mut mf = m as u32;

            for &c in sym.sn_children_of(s) {
                if c >= s {
                    valid_postorder = false;
                } else {
                    let cm: NodeMeta = meta[c];
                    w += cm.sub_work;
                    if cm.sub_lo < lo {
                        lo = cm.sub_lo;
                    }
                    cnt += cm.sub_count;
                    if cm.sub_max_f > mf {
                        mf = cm.sub_max_f;
                    }
                    if cm.min_elim_row < min_r {
                        min_r = cm.min_elim_row;
                    }
                    if cm.max_elim_row > max_r {
                        max_r = cm.max_elim_row;
                    }
                }
            }
            if cnt != (s as u32) - lo + 1 {
                valid_postorder = false;
            }
            meta.push(NodeMeta {
                local_work,
                sub_work: w,
                sub_lo: lo,
                sub_count: cnt,
                sub_max_f: mf,
                min_elim_row: min_r,
                max_elim_row: max_r,
            });
        }

        if !valid_postorder || (total_work as usize) < TREE_PAR_MIN_WORK {
            return Self {
                factor_id,
                groups: Vec::new(),
                sched_order: Vec::new(),
                trunk: (0..num_sn).collect(),
                top_levels: Vec::new(),
                top_level_work: Vec::new(),
                p_row_prefix: Vec::new(),
                p_row_id: Vec::new(),
                p_orig_row: Vec::new(),
                use_pacc_waves: false,
                max_front,
                use_tree_par: false,
            };
        }

        let target_work = (total_work / (num_threads as u64 * 6)).max(16_384);
        let par_thresh = INTRA_FRONT_PAR_THRESHOLD as u64;
        let mut heap: BinaryHeap<(u64, usize)> = BinaryHeap::new();
        let mut is_trunk = vec![false; num_sn];
        let mut is_sub_root = vec![false; num_sn];

        for s in 0..num_sn {
            if sym.sn_parent[s] < 0 {
                let children = sym.sn_children_of(s);
                let ms = meta[s];
                if !children.is_empty()
                    && (ms.sub_work > target_work || ms.local_work >= par_thresh)
                {
                    heap.push((ms.sub_work, s));
                } else {
                    is_sub_root[s] = true;
                }
            }
        }

        while let Some((_w, s)) = heap.pop() {
            is_trunk[s] = true;
            for &c in sym.sn_children_of(s) {
                let c_children = sym.sn_children_of(c);
                let mc = meta[c];
                if !c_children.is_empty()
                    && (mc.sub_work > target_work || mc.local_work >= par_thresh)
                {
                    heap.push((mc.sub_work, c));
                } else {
                    is_sub_root[c] = true;
                }
            }
        }

        let mut subtree_work_sum = 0u64;
        let mut num_raw_subtrees = 0usize;
        for s in 0..num_sn {
            if is_sub_root[s] {
                subtree_work_sum += meta[s].sub_work;
                num_raw_subtrees += 1;
            }
        }

        if num_raw_subtrees < 2 || subtree_work_sum * 5 < total_work {
            return Self {
                factor_id,
                groups: Vec::new(),
                sched_order: Vec::new(),
                trunk: (0..num_sn).collect(),
                top_levels: Vec::new(),
                top_level_work: Vec::new(),
                p_row_prefix: Vec::new(),
                p_row_id: Vec::new(),
                p_orig_row: Vec::new(),
                use_pacc_waves: false,
                max_front,
                use_tree_par: false,
            };
        }

        let target_groups = (num_threads * 4).max(8);
        let group_target = (subtree_work_sum / target_groups as u64).max(16_384) as usize;
        let mut groups: Vec<TaskGroup> = Vec::with_capacity(target_groups + 8);
        let mut cur_subs: Vec<SubtreeRange> = Vec::new();
        let mut cur_work = 0usize;
        let mut cur_mf = 0usize;
        let mut prev_col_hi = 0usize;

        for s in 0..num_sn {
            if !is_sub_root[s] {
                continue;
            }
            let ms = meta[s];
            let lo = ms.sub_lo as usize;
            let col_lo = sym.sn_ptr[lo];
            let col_hi = sym.sn_ptr[s + 1];
            if col_lo < prev_col_hi || col_hi > sym.n {
                return Self {
                    factor_id,
                    groups: Vec::new(),
                    sched_order: Vec::new(),
                    trunk: (0..num_sn).collect(),
                    top_levels: Vec::new(),
                    top_level_work: Vec::new(),
                    p_row_prefix: Vec::new(),
                    p_row_id: Vec::new(),
                    p_orig_row: Vec::new(),
                    use_pacc_waves: false,
                    max_front,
                    use_tree_par: false,
                };
            }
            if ms.min_elim_row != u32::MAX
                && ((ms.min_elim_row as usize) < col_lo || (ms.max_elim_row as usize) >= col_hi)
            {
                return Self {
                    factor_id,
                    groups: Vec::new(),
                    sched_order: Vec::new(),
                    trunk: (0..num_sn).collect(),
                    top_levels: Vec::new(),
                    top_level_work: Vec::new(),
                    p_row_prefix: Vec::new(),
                    p_row_id: Vec::new(),
                    p_orig_row: Vec::new(),
                    use_pacc_waves: false,
                    max_front,
                    use_tree_par: false,
                };
            }
            prev_col_hi = col_hi;

            let w = ms.sub_work as usize;
            let mf = ms.sub_max_f as usize;

            if !cur_subs.is_empty() && cur_work + w > group_target {
                groups.push(TaskGroup {
                    subtrees: std::mem::take(&mut cur_subs),
                    max_front: cur_mf,
                    total_work: cur_work,
                });
                cur_work = 0;
                cur_mf = 0;
            }

            if let Some(last) = cur_subs.last_mut()
                && last.front_hi + 1 == lo
                && last.col_hi == col_lo
            {
                last.front_hi = s;
                last.col_hi = col_hi;
                last.max_front = last.max_front.max(mf);
                last.work += w;
            } else {
                cur_subs.push(SubtreeRange {
                    front_lo: lo,
                    front_hi: s,
                    col_lo,
                    col_hi,
                    max_front: mf,
                    work: w,
                });
            }
            cur_work += w;
            cur_mf = cur_mf.max(mf);

            if cur_work >= group_target {
                groups.push(TaskGroup {
                    subtrees: std::mem::take(&mut cur_subs),
                    max_front: cur_mf,
                    total_work: cur_work,
                });
                cur_work = 0;
                cur_mf = 0;
            }
        }
        if !cur_subs.is_empty() {
            groups.push(TaskGroup {
                subtrees: cur_subs,
                max_front: cur_mf,
                total_work: cur_work,
            });
        }

        let mut sched_order: Vec<usize> = (0..groups.len()).collect();
        sched_order.sort_by_key(|&gi| Reverse(groups[gi].total_work));

        let trunk: Vec<usize> = (0..num_sn).filter(|&s| is_trunk[s]).collect();

        // Build depth-grouped `top_levels` wavefronts + dense depth-ordered `p_orig_row` / `p_row_id`
        // so sibling trunk separators execute concurrently across cores with zero heap allocation
        // and bounded L3 reduction.
        let mut depth = vec![0usize; num_sn];
        let mut max_depth = 0usize;
        for &s in trunk.iter().rev() {
            let p = sym.sn_parent[s];
            let d = if p < 0 { 0 } else { depth[p as usize] + 1 };
            depth[s] = d;
            if d > max_depth {
                max_depth = d;
            }
        }
        let mut top_levels: Vec<Vec<usize>> = if trunk.is_empty() {
            Vec::new()
        } else {
            vec![Vec::new(); max_depth + 1]
        };
        let mut top_level_work: Vec<u64> = vec![0; top_levels.len()];
        for &s in &trunk {
            let d = depth[s];
            top_levels[d].push(s);
            top_level_work[d] += meta[s].local_work;
        }
        // Order each level's fronts largest-work-first for optimal dynamic load balancing.
        for level in &mut top_levels {
            level.sort_by_key(|&s| Reverse(meta[s].local_work));
        }

        let mut p_orig_row = Vec::new();
        let mut p_row_prefix = Vec::with_capacity(top_levels.len());
        for level in &top_levels {
            p_row_prefix.push(p_orig_row.len());
            for &s in level {
                let f = &factor.fronts[s];
                p_orig_row.extend_from_slice(&f.front_rows[..f.nelim]);
            }
        }

        let has_par_top_wave = top_levels
            .iter()
            .enumerate()
            .any(|(d, lv)| lv.len() >= 2 && top_level_work[d] >= 98_304);
        // Keep dense per-thread `par_p_acc` strictly L2-hot (`<= 4096` rows => <= 256 KiB at 8T).
        // Larger top-trees use sparse `ext_slots` forward + zero-reduction `top_levels` backward!
        let mut use_pacc_waves =
            !top_levels.is_empty() && has_par_top_wave && p_orig_row.len() <= 4_096;
        let mut p_row_id = Vec::new();
        if use_pacc_waves {
            p_row_id.resize(sym.n, u32::MAX);
            for (pid, &r) in p_orig_row.iter().enumerate() {
                p_row_id[r] = pid as u32;
            }
            // Verify strict ancestor-shallower invariant for every trunk node and leaf update row.
            'verify: for (d, level) in top_levels.iter().enumerate() {
                let prefix = p_row_prefix[d];
                for &s in level {
                    let f = &factor.fronts[s];
                    for &r in &f.front_rows[f.nelim..f.front_size] {
                        let pid = p_row_id[r];
                        if pid == u32::MAX || (pid as usize) >= prefix {
                            use_pacc_waves = false;
                            break 'verify;
                        }
                    }
                }
            }
            if use_pacc_waves {
                'verify_leaves: for grp in &groups {
                    for st in &grp.subtrees {
                        for s in st.front_lo..=st.front_hi {
                            let f = &factor.fronts[s];
                            for &r in &f.front_rows[f.nelim..f.front_size] {
                                if (r < st.col_lo || r >= st.col_hi) && p_row_id[r] == u32::MAX {
                                    use_pacc_waves = false;
                                    break 'verify_leaves;
                                }
                            }
                        }
                    }
                }
            }
        }
        if !use_pacc_waves {
            p_row_prefix.clear();
            p_row_id.clear();
            p_orig_row.clear();
        }

        Self {
            factor_id,
            groups,
            sched_order,
            trunk,
            top_levels,
            top_level_work,
            p_row_prefix,
            p_row_id,
            p_orig_row,
            use_pacc_waves,
            max_front,
            use_tree_par: true,
        }
    }

    #[inline]
    pub(crate) fn matches_factor(&self, factor: &NumericFactor) -> bool {
        self.factor_id != 0 && self.factor_id == factor.factor_id
    }

    /// Diagnostic summary `(use_tree_par, num_groups, trunk_len)`.
    pub fn summary(&self) -> (bool, usize, usize) {
        (self.use_tree_par, self.groups.len(), self.trunk.len())
    }
}

// ============================================================================
// Single-RHS Solve Core & Public API
// ============================================================================

/// Slice-based core single-RHS solve supporting both full scaling (`scale_input == true`,
/// $M^{-1} b = D_s P^T L^{-T} D^{-1} L^{-1} P D_s b$) and Ruiz-equilibrated GMRES
/// preconditioning (`scale_input == false`, $M^{-1} D_s^{-1} v = D_s P^T L^{-T} D^{-1} L^{-1} P v$).
#[allow(clippy::too_many_arguments)]
fn solve_in_place_slices(
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    rhs: &mut [f64],
    y: &mut [f64],
    front_buf: &mut [f64],
    par_p_acc: &mut Vec<f64>,
    par_front_buf: &mut Vec<f64>,
    scale_input: bool,
    pool: Option<&DagThreadPool>,
    plan: Option<&SolvePlan>,
) {
    let n = sym.n;
    assert_eq!(
        factor.n, n,
        "factor dimension {} != symbolic dimension {}",
        factor.n, n
    );
    assert_eq!(rhs.len(), n, "rhs length must equal matrix dimension");
    assert!(
        y.len() >= n,
        "workspace y buffer smaller than matrix dimension"
    );
    if n == 0 {
        return;
    }

    let y = &mut y[..n];
    let level = active_simd_level();
    let has_scale = factor.scale.len() == n;
    let do_scale_in = has_scale && scale_input;
    let par_pool = pool.filter(|p| p.num_threads() > 1);

    // Step 1: Scale & Permute: y[k] = (scale[perm[k]]?) * rhs[perm[k]]
    if let Some(p) = par_pool
        && n >= 32_768
    {
        let chunk = 4096usize;
        let nchunks = n.div_ceil(chunk);
        let yp = SyncMutPtr(y.as_mut_ptr());
        let rhs_ref = &*rhs;
        let perm = &sym.perm;
        let scale = &factor.scale;
        p.parallel_for(nchunks, |ci| {
            let k0 = ci * chunk;
            let k1 = (k0 + chunk).min(n);
            unsafe {
                if do_scale_in {
                    for k in k0..k1 {
                        let pv = *perm.get_unchecked(k);
                        *yp.ptr().add(k) = *scale.get_unchecked(pv) * *rhs_ref.get_unchecked(pv);
                    }
                } else {
                    for k in k0..k1 {
                        let pv = *perm.get_unchecked(k);
                        *yp.ptr().add(k) = *rhs_ref.get_unchecked(pv);
                    }
                }
            }
        });
    } else if do_scale_in {
        let scale = &factor.scale;
        let perm = &sym.perm;
        for k in 0..n {
            let p = perm[k];
            y[k] = scale[p] * rhs[p];
        }
    } else {
        let perm = &sym.perm;
        for k in 0..n {
            y[k] = rhs[perm[k]];
        }
    }

    if let Some(ref compact) = factor.compact {
        assert_eq!(
            compact.n, n,
            "compact factor dimension {} != symbolic dimension {}",
            compact.n, n
        );
        solve_compact_permuted_in_place(compact, y, front_buf);
    } else {
        let owned_plan;
        let active_plan: Option<&SolvePlan> =
            if let Some(pl) = plan.filter(|pl| pl.matches_factor(factor)) {
                Some(pl)
            } else if let Some(p) = par_pool {
                owned_plan = SolvePlan::build(factor, sym, p.num_threads());
                Some(&owned_plan)
            } else {
                None
            };

        if let (Some(p), Some(pl)) = (par_pool, active_plan)
            && pl.use_tree_par
        {
            if pl.use_pacc_waves {
                // ---- Zero-Allocation Two-Level Parallel Solve (dense top-tree accumulator) ----
                let n_threads = p.num_threads();
                let num_p = pl.p_orig_row.len();
                let max_f = pl.max_front.max(1);
                let p_need = n_threads.saturating_mul(num_p);
                if par_p_acc.len() < p_need {
                    par_p_acc.resize(p_need, 0.0);
                }
                let f_need = n_threads.saturating_mul(max_f);
                if par_front_buf.len() < f_need {
                    par_front_buf.resize(f_need, 0.0);
                }

                // Phase F1: Parallel leaf subtrees (forward L + fused D^{-1}, dense per-thread p_acc).
                let ng = pl.groups.len();
                if ng > 0 {
                    par_p_acc[..p_need].fill(0.0);
                    let y_raw = SyncMutPtr(y.as_mut_ptr());
                    let p_acc_raw = SyncMutPtr(par_p_acc.as_mut_ptr());
                    let fb_raw = SyncMutPtr(par_front_buf.as_mut_ptr());
                    let p_row_id = &pl.p_row_id;

                    p.parallel_for(ng, |si| {
                        let tid = current_worker_id().min(n_threads - 1);
                        let gi = pl.sched_order[si];
                        let grp = &pl.groups[gi];
                        let my_p_acc = unsafe { p_acc_raw.ptr().add(tid * num_p) };
                        let my_fb = unsafe {
                            std::slice::from_raw_parts_mut(fb_raw.ptr().add(tid * max_f), max_f)
                        };
                        for st in &grp.subtrees {
                            for s in st.front_lo..=st.front_hi {
                                unsafe {
                                    forward_front_single_pacc(
                                        level,
                                        &factor.fronts[s],
                                        y_raw.ptr(),
                                        my_fb,
                                        p_row_id,
                                        my_p_acc,
                                    );
                                }
                            }
                        }
                    });

                    for t in 0..n_threads {
                        let acc = &par_p_acc[t * num_p..(t + 1) * num_p];
                        for pid in 0..num_p {
                            let v = unsafe { *acc.get_unchecked(pid) };
                            if v != 0.0 {
                                let r = unsafe { *pl.p_orig_row.get_unchecked(pid) };
                                unsafe {
                                    *y.get_unchecked_mut(r) -= v;
                                }
                            }
                        }
                    }
                }

                // Phase F2: Depth-grouped top-tree forward waves (parallel siblings + intra-front root).
                for d in (0..pl.top_levels.len()).rev() {
                    let lv = &pl.top_levels[d];
                    if lv.is_empty() {
                        continue;
                    }
                    let prefix_d = pl.p_row_prefix[d];
                    if lv.len() >= 2 && pl.top_level_work[d] >= 98_304 {
                        if prefix_d > 0 {
                            par_p_acc[..n_threads * prefix_d].fill(0.0);
                        }
                        let y_raw = SyncMutPtr(y.as_mut_ptr());
                        let p_acc_raw = SyncMutPtr(par_p_acc.as_mut_ptr());
                        let fb_raw = SyncMutPtr(par_front_buf.as_mut_ptr());
                        let p_row_id = &pl.p_row_id;

                        p.parallel_for(lv.len(), |li| {
                            let s = lv[li];
                            let tid = current_worker_id().min(n_threads - 1);
                            let my_p_acc = unsafe { p_acc_raw.ptr().add(tid * prefix_d) };
                            let my_fb = unsafe {
                                std::slice::from_raw_parts_mut(fb_raw.ptr().add(tid * max_f), max_f)
                            };
                            unsafe {
                                forward_front_single_pacc(
                                    level,
                                    &factor.fronts[s],
                                    y_raw.ptr(),
                                    my_fb,
                                    p_row_id,
                                    my_p_acc,
                                );
                            }
                        });

                        if prefix_d > 0 {
                            for t in 0..n_threads {
                                let acc = &par_p_acc[t * prefix_d..(t + 1) * prefix_d];
                                for pid in 0..prefix_d {
                                    let v = unsafe { *acc.get_unchecked(pid) };
                                    if v != 0.0 {
                                        let r = unsafe { *pl.p_orig_row.get_unchecked(pid) };
                                        unsafe {
                                            *y.get_unchecked_mut(r) -= v;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        for &s in lv {
                            forward_front_single(
                                level,
                                &factor.fronts[s],
                                y,
                                front_buf,
                                Some(p),
                                TRUNK_INTRA_PAR_THRESHOLD,
                            );
                        }
                    }
                }

                // Phase B1: Depth-grouped top-tree backward waves (ZERO reduction!).
                for d in 0..pl.top_levels.len() {
                    let lv = &pl.top_levels[d];
                    if lv.is_empty() {
                        continue;
                    }
                    if lv.len() >= 2 && pl.top_level_work[d] >= 98_304 {
                        let y_raw = SyncMutPtr(y.as_mut_ptr());
                        let fb_raw = SyncMutPtr(par_front_buf.as_mut_ptr());
                        p.parallel_for(lv.len(), |li| {
                            let s = lv[li];
                            let tid = current_worker_id().min(n_threads - 1);
                            let my_fb = unsafe {
                                std::slice::from_raw_parts_mut(fb_raw.ptr().add(tid * max_f), max_f)
                            };
                            unsafe {
                                backward_front_single_raw(
                                    level,
                                    &factor.fronts[s],
                                    y_raw.ptr(),
                                    my_fb,
                                    None,
                                    INTRA_FRONT_PAR_THRESHOLD,
                                );
                            }
                        });
                    } else {
                        let y_ptr = y.as_mut_ptr();
                        for &s in lv {
                            unsafe {
                                backward_front_single_raw(
                                    level,
                                    &factor.fronts[s],
                                    y_ptr,
                                    front_buf,
                                    Some(p),
                                    TRUNK_INTRA_PAR_THRESHOLD,
                                );
                            }
                        }
                    }
                }

                // Phase B2: Parallel leaf subtrees backward (ZERO allocation, ZERO reduction!).
                if ng > 0 {
                    let y_raw = SyncMutPtr(y.as_mut_ptr());
                    let fb_raw = SyncMutPtr(par_front_buf.as_mut_ptr());
                    p.parallel_for(ng, |si| {
                        let tid = current_worker_id().min(n_threads - 1);
                        let gi = pl.sched_order[si];
                        let grp = &pl.groups[gi];
                        let my_fb = unsafe {
                            std::slice::from_raw_parts_mut(fb_raw.ptr().add(tid * max_f), max_f)
                        };
                        for st in grp.subtrees.iter().rev() {
                            for s in (st.front_lo..=st.front_hi).rev() {
                                unsafe {
                                    backward_front_single_raw(
                                        level,
                                        &factor.fronts[s],
                                        y_raw.ptr(),
                                        my_fb,
                                        None,
                                        INTRA_FRONT_PAR_THRESHOLD,
                                    );
                                }
                            }
                        }
                    });
                }
            } else {
                // ---- Sparse-Accumulator Two-Level Parallel Forward + Depth-Grouped Backward ----
                let n_threads = p.num_threads();
                let max_f = pl.max_front.max(1);
                let f_need = n_threads.saturating_mul(max_f);
                if par_front_buf.len() < f_need {
                    par_front_buf.resize(f_need, 0.0);
                }
                let ng = pl.groups.len();
                let ext_slots: Vec<Slot<Vec<(u32, f64)>>> =
                    (0..ng).map(|_| Slot(UnsafeCell::new(Vec::new()))).collect();

                let y_raw = SyncMutPtr(y.as_mut_ptr());
                let fb_raw = SyncMutPtr(par_front_buf.as_mut_ptr());
                p.parallel_for(ng, |si| {
                    let tid = current_worker_id().min(n_threads - 1);
                    let gi = pl.sched_order[si];
                    let grp = &pl.groups[gi];
                    let my_fb = unsafe {
                        std::slice::from_raw_parts_mut(fb_raw.ptr().add(tid * max_f), max_f)
                    };
                    let mut ext_upd = Vec::<(u32, f64)>::with_capacity(1024);

                    for st in &grp.subtrees {
                        let col_len = st.col_hi - st.col_lo;
                        let y_sub = unsafe {
                            std::slice::from_raw_parts_mut(y_raw.ptr().add(st.col_lo), col_len)
                        };
                        for s in st.front_lo..=st.front_hi {
                            forward_front_single_subtree(
                                level,
                                &factor.fronts[s],
                                st.col_lo,
                                col_len,
                                y_sub,
                                my_fb,
                                &mut ext_upd,
                            );
                        }
                    }
                    unsafe {
                        *ext_slots[gi].0.get() = ext_upd;
                    }
                });

                for slot in &ext_slots {
                    let updates = unsafe { &*slot.0.get() };
                    for &(r, v) in updates {
                        y[r as usize] -= v;
                    }
                }

                for &s in &pl.trunk {
                    forward_front_single(
                        level,
                        &factor.fronts[s],
                        y,
                        front_buf,
                        Some(p),
                        TRUNK_INTRA_PAR_THRESHOLD,
                    );
                }

                // Phase B1: Depth-grouped top-tree backward waves (ZERO allocation, ZERO reduction!).
                if !pl.top_levels.is_empty() {
                    for d in 0..pl.top_levels.len() {
                        let lv = &pl.top_levels[d];
                        if lv.is_empty() {
                            continue;
                        }
                        if lv.len() >= 2 && pl.top_level_work[d] >= 98_304 {
                            let y_raw = SyncMutPtr(y.as_mut_ptr());
                            let fb_raw = SyncMutPtr(par_front_buf.as_mut_ptr());
                            p.parallel_for(lv.len(), |li| {
                                let s = lv[li];
                                let tid = current_worker_id().min(n_threads - 1);
                                let my_fb = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        fb_raw.ptr().add(tid * max_f),
                                        max_f,
                                    )
                                };
                                unsafe {
                                    backward_front_single_raw(
                                        level,
                                        &factor.fronts[s],
                                        y_raw.ptr(),
                                        my_fb,
                                        None,
                                        INTRA_FRONT_PAR_THRESHOLD,
                                    );
                                }
                            });
                        } else {
                            let y_ptr = y.as_mut_ptr();
                            for &s in lv {
                                unsafe {
                                    backward_front_single_raw(
                                        level,
                                        &factor.fronts[s],
                                        y_ptr,
                                        front_buf,
                                        Some(p),
                                        TRUNK_INTRA_PAR_THRESHOLD,
                                    );
                                }
                            }
                        }
                    }
                } else {
                    let y_ptr = y.as_mut_ptr();
                    for &s in pl.trunk.iter().rev() {
                        unsafe {
                            backward_front_single_raw(
                                level,
                                &factor.fronts[s],
                                y_ptr,
                                front_buf,
                                Some(p),
                                TRUNK_INTRA_PAR_THRESHOLD,
                            );
                        }
                    }
                }

                // Phase B2: Parallel leaf subtrees backward (ZERO per-group allocation!).
                let y_raw = SyncMutPtr(y.as_mut_ptr());
                let fb_raw = SyncMutPtr(par_front_buf.as_mut_ptr());
                p.parallel_for(ng, |si| {
                    let tid = current_worker_id().min(n_threads - 1);
                    let gi = pl.sched_order[si];
                    let grp = &pl.groups[gi];
                    let my_fb = unsafe {
                        std::slice::from_raw_parts_mut(fb_raw.ptr().add(tid * max_f), max_f)
                    };
                    for st in grp.subtrees.iter().rev() {
                        for s in (st.front_lo..=st.front_hi).rev() {
                            unsafe {
                                backward_front_single_raw(
                                    level,
                                    &factor.fronts[s],
                                    y_raw.ptr(),
                                    my_fb,
                                    None,
                                    INTRA_FRONT_PAR_THRESHOLD,
                                );
                            }
                        }
                    }
                });
            }
        } else {
            // ---- Sequential Postorder + Optional Intra-Front Parallelism ----
            for f in &factor.fronts {
                forward_front_single(level, f, y, front_buf, par_pool, INTRA_FRONT_PAR_THRESHOLD);
            }
            let y_ptr = y.as_mut_ptr();
            for f in factor.fronts.iter().rev() {
                unsafe {
                    backward_front_single_raw(
                        level,
                        f,
                        y_ptr,
                        front_buf,
                        par_pool,
                        INTRA_FRONT_PAR_THRESHOLD,
                    );
                }
            }
        }
    }

    // Step 5: Unpermute & Unscale using sequential writes when `inv_perm` is available.
    let has_inv_perm = sym.inv_perm.len() == n;
    if has_inv_perm {
        if let Some(p) = par_pool
            && n >= 32_768
        {
            let chunk = 4096usize;
            let nchunks = n.div_ceil(chunk);
            let rp = SyncMutPtr(rhs.as_mut_ptr());
            let y_ref = &*y;
            let inv_perm = &sym.inv_perm;
            let scale = &factor.scale;
            p.parallel_for(nchunks, |ci| {
                let p0 = ci * chunk;
                let p1 = (p0 + chunk).min(n);
                unsafe {
                    if has_scale {
                        for pv in p0..p1 {
                            let k = *inv_perm.get_unchecked(pv);
                            *rp.ptr().add(pv) = *scale.get_unchecked(pv) * *y_ref.get_unchecked(k);
                        }
                    } else {
                        for pv in p0..p1 {
                            let k = *inv_perm.get_unchecked(pv);
                            *rp.ptr().add(pv) = *y_ref.get_unchecked(k);
                        }
                    }
                }
            });
        } else if has_scale {
            let scale = &factor.scale;
            let inv_perm = &sym.inv_perm;
            for pv in 0..n {
                rhs[pv] = scale[pv] * y[inv_perm[pv]];
            }
        } else {
            let inv_perm = &sym.inv_perm;
            for pv in 0..n {
                rhs[pv] = y[inv_perm[pv]];
            }
        }
    } else if has_scale {
        let scale = &factor.scale;
        let perm = &sym.perm;
        for k in 0..n {
            let p = perm[k];
            rhs[p] = scale[p] * y[k];
        }
    } else {
        let perm = &sym.perm;
        for k in 0..n {
            rhs[perm[k]] = y[k];
        }
    }
}

/// Zero-allocation in-place solve $A x = b$ using caller-owned [`SolveWorkspace`]
/// (single-threaded AVX-512 / AVX2).
///
/// Performs **0 heap allocations** on repeated calls once `ws` is sized.
pub fn solve_in_place_ws(
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    rhs: &mut [f64],
    ws: &mut SolveWorkspace,
) {
    let n = sym.n;
    assert_eq!(
        factor.n, n,
        "factor dimension {} != symbolic dimension {}",
        factor.n, n
    );
    assert_eq!(rhs.len(), n, "rhs length must equal matrix dimension");
    if n == 0 {
        return;
    }
    let max_front = factor_max_front(factor);
    ws.ensure_single(n, max_front);
    solve_in_place_slices(
        factor,
        sym,
        rhs,
        &mut ws.y[..n],
        &mut ws.front_buf[..max_front],
        &mut ws.par_p_acc,
        &mut ws.par_front_buf,
        true,
        None,
        None,
    );
}

/// Zero-allocation in-place solve $A x = b$ using two-level `DagThreadPool` parallelism +
/// AVX-512 / AVX2 and caller-owned [`SolveWorkspace`].
pub fn solve_in_place_par_ws(
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    rhs: &mut [f64],
    pool: &DagThreadPool,
    plan: Option<&SolvePlan>,
    ws: &mut SolveWorkspace,
) {
    let n = sym.n;
    assert_eq!(
        factor.n, n,
        "factor dimension {} != symbolic dimension {}",
        factor.n, n
    );
    assert_eq!(rhs.len(), n, "rhs length must equal matrix dimension");
    if n == 0 {
        return;
    }
    let valid_plan = plan.filter(|p| p.matches_factor(factor));
    let max_front = valid_plan.map_or_else(|| factor_max_front(factor), |p| p.max_front);
    ws.ensure_single(n, max_front);
    solve_in_place_slices(
        factor,
        sym,
        rhs,
        &mut ws.y[..n],
        &mut ws.front_buf[..max_front],
        &mut ws.par_p_acc,
        &mut ws.par_front_buf,
        true,
        Some(pool),
        valid_plan,
    );
}

/// Solves $A x = b$ in-place (`rhs` starts as $b$, ends as $x$) using the multifrontal
/// $P (D_s A D_s) P^T = L D L^T$ factorization (AVX-512 / AVX2 accelerated).
pub fn solve_in_place(factor: &NumericFactor, sym: &SymbolicAnalysis, rhs: &mut [f64]) {
    let n = sym.n;
    assert_eq!(
        factor.n, n,
        "factor dimension {} != symbolic dimension {}",
        factor.n, n
    );
    assert_eq!(rhs.len(), n, "rhs length must equal matrix dimension");
    if n == 0 {
        return;
    }
    let mut ws = SolveWorkspace::for_factor(factor);
    solve_in_place_ws(factor, sym, rhs, &mut ws);
}

/// Solves $A x = b$ in-place using two-level `DagThreadPool` parallelism + AVX-512 / AVX2.
pub fn solve_in_place_par(
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    rhs: &mut [f64],
    pool: &DagThreadPool,
) {
    let n = sym.n;
    assert_eq!(
        factor.n, n,
        "factor dimension {} != symbolic dimension {}",
        factor.n, n
    );
    assert_eq!(rhs.len(), n, "rhs length must equal matrix dimension");
    if n == 0 {
        return;
    }
    let mut ws = SolveWorkspace::for_factor(factor);
    solve_in_place_par_ws(factor, sym, rhs, pool, None, &mut ws);
}

// ============================================================================
// Multi-RHS BLAS-3 Batch Solve
// ============================================================================

#[inline]
fn trsm_lower_diag_batch(
    level: SimdLevel,
    n: usize,
    nrhs: usize,
    l_diag: *const f64,
    ld: usize,
    x_rm: *mut f64,
) {
    unsafe {
        match level {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => {
                avx512_kernels::trsm_lower_diag_block_avx512(n, nrhs, l_diag, ld, x_rm)
            }
            _ => {
                for j in 0..n {
                    let cj = l_diag.add(j * ld);
                    let xj = x_rm.add(j * nrhs);
                    for i in (j + 1)..n {
                        let lij = *cj.add(i);
                        let xi = x_rm.add(i * nrhs);
                        for r in 0..nrhs {
                            *xi.add(r) -= lij * *xj.add(r);
                        }
                    }
                }
            }
        }
    }
}

#[inline]
fn trsm_upper_t_diag_batch(
    level: SimdLevel,
    n: usize,
    nrhs: usize,
    l_diag: *const f64,
    ld: usize,
    x_rm: *mut f64,
) {
    unsafe {
        match level {
            #[cfg(target_arch = "x86_64")]
            SimdLevel::Avx512 => {
                avx512_kernels::trsm_upper_t_diag_block_avx512(n, nrhs, l_diag, ld, x_rm)
            }
            _ => {
                for j in (0..n).rev() {
                    let cj = l_diag.add(j * ld);
                    let xj = x_rm.add(j * nrhs);
                    for i in (j + 1)..n {
                        let lij = *cj.add(i);
                        let xi = x_rm.add(i * nrhs);
                        for r in 0..nrhs {
                            *xj.add(r) -= lij * *xi.add(r);
                        }
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_l11_forward_batch(
    level: SimdLevel,
    nelim: usize,
    m: usize,
    nrhs: usize,
    l_panel: &[f64],
    x1_rm: &mut [f64],
    u_cm: &mut [f64],
    pool: Option<&DagThreadPool>,
) {
    if nelim <= 1 {
        return;
    }
    if nrhs < 4 || nelim <= TRSV_NB {
        trsm_lower_diag_batch(level, nelim, nrhs, l_panel.as_ptr(), m, x1_rm.as_mut_ptr());
        return;
    }

    let mut b0 = 0usize;
    while b0 < nelim {
        let nb = (nelim - b0).min(TRSV_NB);
        let b1 = b0 + nb;
        trsm_lower_diag_batch(
            level,
            nb,
            nrhs,
            unsafe { l_panel.as_ptr().add(b0 * m + b0) },
            m,
            unsafe { x1_rm.as_mut_ptr().add(b0 * nrhs) },
        );

        let rem_rows = nelim - b1;
        if rem_rows > 0 {
            let work = rem_rows * nb * nrhs;
            if let Some(p) = pool
                && p.num_threads() > 1
                && work >= BATCH_INTRA_PAR_THRESHOLD
            {
                let row_chunk = 128usize;
                let nchunks = rem_rows.div_ceil(row_chunk);
                let l_slice = &l_panel[b0 * m + b1..];
                let (x_head, x_bot) = x1_rm.split_at_mut(b1 * nrhs);
                let x_top = &x_head[b0 * nrhs..b1 * nrhs];
                let x_bot_ptr = SyncMutPtr(x_bot.as_mut_ptr());
                p.parallel_for(nchunks, |ci| {
                    let r0 = ci * row_chunk;
                    let rlen = (rem_rows - r0).min(row_chunk);
                    let mut tile_u = vec![0.0f64; rlen * nrhs];
                    gemm_nt_rect_sub(
                        rlen,
                        nrhs,
                        nb,
                        &l_slice[r0..],
                        m,
                        x_top,
                        nrhs,
                        &mut tile_u,
                        rlen,
                    );
                    unsafe {
                        for i in 0..rlen {
                            let dst = x_bot_ptr.ptr().add((r0 + i) * nrhs);
                            for r in 0..nrhs {
                                *dst.add(r) += *tile_u.get_unchecked(r * rlen + i);
                            }
                        }
                    }
                });
            } else {
                let u = &mut u_cm[..rem_rows * nrhs];
                u.fill(0.0);
                gemm_nt_rect_sub(
                    rem_rows,
                    nrhs,
                    nb,
                    &l_panel[b0 * m + b1..],
                    m,
                    &x1_rm[b0 * nrhs..b1 * nrhs],
                    nrhs,
                    u,
                    rem_rows,
                );
                for i in 0..rem_rows {
                    let dst = &mut x1_rm[(b1 + i) * nrhs..(b1 + i + 1) * nrhs];
                    for r in 0..nrhs {
                        dst[r] += u[r * rem_rows + i];
                    }
                }
            }
        }
        b0 = b1;
    }
}

#[allow(clippy::too_many_arguments)]
fn solve_l11_backward_batch(
    level: SimdLevel,
    nelim: usize,
    m: usize,
    nrhs: usize,
    l_panel: &[f64],
    x1_rm: &mut [f64],
    x2_cm: &mut [f64],
    pool: Option<&DagThreadPool>,
) {
    if nelim <= 1 {
        return;
    }
    if nelim <= TRSV_NB {
        trsm_upper_t_diag_batch(level, nelim, nrhs, l_panel.as_ptr(), m, x1_rm.as_mut_ptr());
        return;
    }

    let mut b1 = nelim;
    while b1 > 0 {
        let nb = b1.min(TRSV_NB);
        let b0 = b1 - nb;
        let below = nelim - b1;
        if below > 0 {
            for r in 0..nrhs {
                let col = &mut x2_cm[r * below..(r + 1) * below];
                for i in 0..below {
                    col[i] = x1_rm[(b1 + i) * nrhs + r];
                }
            }

            let work = below * nb * nrhs;
            if let Some(p) = pool
                && p.num_threads() > 1
                && work >= BATCH_INTRA_PAR_THRESHOLD
            {
                let col_chunk = 16usize;
                let nchunks = nb.div_ceil(col_chunk);
                let lp = SyncPtr(unsafe { l_panel.as_ptr().add(b0 * m + b1) });
                let xp = SyncPtr(x2_cm.as_ptr());
                let dp = SyncMutPtr(unsafe { x1_rm.as_mut_ptr().add(b0 * nrhs) });
                p.parallel_for(nchunks, |ci| {
                    let c0 = ci * col_chunk;
                    let clen = (nb - c0).min(col_chunk);
                    unsafe {
                        gemm_tn_sub_dispatch(
                            level,
                            below,
                            clen,
                            nrhs,
                            lp.ptr().add(c0 * m),
                            m,
                            xp.ptr(),
                            below,
                            dp.ptr().add(c0 * nrhs),
                            nrhs,
                        );
                    }
                });
            } else {
                unsafe {
                    gemm_tn_sub_dispatch(
                        level,
                        below,
                        nb,
                        nrhs,
                        l_panel.as_ptr().add(b0 * m + b1),
                        m,
                        x2_cm.as_ptr(),
                        below,
                        x1_rm.as_mut_ptr().add(b0 * nrhs),
                        nrhs,
                    );
                }
            }
        }
        trsm_upper_t_diag_batch(
            level,
            nb,
            nrhs,
            unsafe { l_panel.as_ptr().add(b0 * m + b0) },
            m,
            unsafe { x1_rm.as_mut_ptr().add(b0 * nrhs) },
        );
        b1 = b0;
    }
}

fn forward_front_batch(
    level: SimdLevel,
    f: &FrontFactorData,
    nrhs: usize,
    y_rm: &mut [f64],
    x1_rm: &mut [f64],
    u_cm: &mut [f64],
    pool: Option<&DagThreadPool>,
) {
    let nelim = f.nelim;
    if nelim == 0 {
        return;
    }
    let m = f.front_size;
    let rows = &f.front_rows[..m];
    let l_panel = &f.l_panel[..nelim * m];

    if nelim == 1 {
        let r0 = rows[0];
        let x0 = &mut x1_rm[..nrhs];
        x0.copy_from_slice(&y_rm[r0 * nrhs..(r0 + 1) * nrhs]);
        if m > 1 {
            match level {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512 => unsafe {
                    avx512_kernels::batch_nelim1_fwd_avx512(
                        m,
                        nrhs,
                        l_panel.as_ptr(),
                        rows.as_ptr(),
                        x0.as_ptr(),
                        y_rm.as_mut_ptr(),
                    );
                },
                _ => {
                    for k in 1..m {
                        let lk = l_panel[k];
                        let dst = &mut y_rm[rows[k] * nrhs..(rows[k] + 1) * nrhs];
                        for r in 0..nrhs {
                            dst[r] -= lk * x0[r];
                        }
                    }
                }
            }
        }
        apply_diag_batch_in_place(f, x0, nrhs);
        y_rm[r0 * nrhs..(r0 + 1) * nrhs].copy_from_slice(x0);
        return;
    }

    let x1 = &mut x1_rm[..nelim * nrhs];
    for j in 0..nelim {
        let r = rows[j];
        x1[j * nrhs..(j + 1) * nrhs].copy_from_slice(&y_rm[r * nrhs..(r + 1) * nrhs]);
    }

    solve_l11_forward_batch(level, nelim, m, nrhs, l_panel, x1, u_cm, pool);

    let rem = m - nelim;
    if rem > 0 {
        if nrhs >= 4 && rem * nelim >= BATCH_GEMM_THRESHOLD {
            let work = rem * nelim * nrhs;
            if let Some(p) = pool
                && p.num_threads() > 1
                && work >= BATCH_INTRA_PAR_THRESHOLD
                && rem >= 32
            {
                let row_chunk = (rem / (p.num_threads() * 2)).clamp(32, 128);
                let row_chunk = (row_chunk + 15) & !15;
                let nchunks = rem.div_ceil(row_chunk);
                let l21 = &l_panel[nelim..];
                let u_ptr = SyncMutPtr(u_cm.as_mut_ptr());
                p.parallel_for(nchunks, |ci| {
                    let r0 = ci * row_chunk;
                    let rlen = (rem - r0).min(row_chunk);
                    let mut tile_u = vec![0.0f64; rlen * nrhs];
                    gemm_nt_rect_sub(
                        rlen,
                        nrhs,
                        nelim,
                        &l21[r0..],
                        m,
                        x1,
                        nrhs,
                        &mut tile_u,
                        rlen,
                    );
                    unsafe {
                        let dst_base = u_ptr.ptr().add(r0 * nrhs);
                        for i in 0..rlen {
                            let dst = dst_base.add(i * nrhs);
                            for r in 0..nrhs {
                                *dst.add(r) = *tile_u.get_unchecked(r * rlen + i);
                            }
                        }
                    }
                });
                for i in 0..rem {
                    let src = &u_cm[i * nrhs..(i + 1) * nrhs];
                    let dst = &mut y_rm[rows[nelim + i] * nrhs..(rows[nelim + i] + 1) * nrhs];
                    for r in 0..nrhs {
                        dst[r] += src[r];
                    }
                }
            } else {
                let u = &mut u_cm[..rem * nrhs];
                u.fill(0.0);
                gemm_nt_rect_sub(rem, nrhs, nelim, &l_panel[nelim..], m, x1, nrhs, u, rem);
                for i in 0..rem {
                    let dst = &mut y_rm[rows[nelim + i] * nrhs..(rows[nelim + i] + 1) * nrhs];
                    for r in 0..nrhs {
                        dst[r] += u[r * rem + i];
                    }
                }
            }
        } else {
            match level {
                #[cfg(target_arch = "x86_64")]
                SimdLevel::Avx512 => unsafe {
                    avx512_kernels::batch_fwd_small_direct_avx512(
                        rem,
                        nelim,
                        nrhs,
                        l_panel.as_ptr().add(nelim),
                        m,
                        x1.as_ptr(),
                        rows.as_ptr().add(nelim),
                        y_rm.as_mut_ptr(),
                    );
                },
                _ => {
                    for i in 0..rem {
                        let dst = &mut y_rm[rows[nelim + i] * nrhs..(rows[nelim + i] + 1) * nrhs];
                        for j in 0..nelim {
                            let lij = l_panel[j * m + nelim + i];
                            let xj = &x1[j * nrhs..(j + 1) * nrhs];
                            for r in 0..nrhs {
                                dst[r] -= lij * xj[r];
                            }
                        }
                    }
                }
            }
        }
    }

    apply_diag_batch_in_place(f, x1, nrhs);
    for j in 0..nelim {
        let r = rows[j];
        y_rm[r * nrhs..(r + 1) * nrhs].copy_from_slice(&x1[j * nrhs..(j + 1) * nrhs]);
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_front_batch_subtree(
    level: SimdLevel,
    f: &FrontFactorData,
    nrhs: usize,
    col_lo: usize,
    col_len: usize,
    y_sub_rm: &mut [f64],
    x1_rm: &mut [f64],
    u_cm: &mut [f64],
    ext_rows: &mut Vec<u32>,
    ext_vals: &mut Vec<f64>,
) {
    let nelim = f.nelim;
    if nelim == 0 {
        return;
    }
    let m = f.front_size;
    let rows = &f.front_rows[..m];
    let l_panel = &f.l_panel[..nelim * m];

    if nelim == 1 {
        let r0 = rows[0] - col_lo;
        let x0 = &mut x1_rm[..nrhs];
        x0.copy_from_slice(&y_sub_rm[r0 * nrhs..(r0 + 1) * nrhs]);
        for k in 1..m {
            let lk = l_panel[k];
            let r = rows[k];
            let off = r.wrapping_sub(col_lo);
            if off < col_len {
                let dst = &mut y_sub_rm[off * nrhs..(off + 1) * nrhs];
                for c in 0..nrhs {
                    dst[c] -= lk * x0[c];
                }
            } else {
                ext_rows.push(r as u32);
                for c in 0..nrhs {
                    ext_vals.push(lk * x0[c]);
                }
            }
        }
        apply_diag_batch_in_place(f, x0, nrhs);
        y_sub_rm[r0 * nrhs..(r0 + 1) * nrhs].copy_from_slice(x0);
        return;
    }

    let x1 = &mut x1_rm[..nelim * nrhs];
    for j in 0..nelim {
        let off = rows[j] - col_lo;
        x1[j * nrhs..(j + 1) * nrhs].copy_from_slice(&y_sub_rm[off * nrhs..(off + 1) * nrhs]);
    }

    solve_l11_forward_batch(level, nelim, m, nrhs, l_panel, x1, u_cm, None);

    let rem = m - nelim;
    if rem > 0 {
        if nrhs >= 4 && rem * nelim >= BATCH_GEMM_THRESHOLD {
            let u = &mut u_cm[..rem * nrhs];
            u.fill(0.0);
            gemm_nt_rect_sub(rem, nrhs, nelim, &l_panel[nelim..], m, x1, nrhs, u, rem);
            for i in 0..rem {
                let r = rows[nelim + i];
                let off = r.wrapping_sub(col_lo);
                if off < col_len {
                    let dst = &mut y_sub_rm[off * nrhs..(off + 1) * nrhs];
                    for c in 0..nrhs {
                        dst[c] += u[c * rem + i];
                    }
                } else {
                    ext_rows.push(r as u32);
                    for c in 0..nrhs {
                        ext_vals.push(-u[c * rem + i]);
                    }
                }
            }
        } else {
            for i in 0..rem {
                let r = rows[nelim + i];
                let off = r.wrapping_sub(col_lo);
                if off < col_len {
                    let dst = &mut y_sub_rm[off * nrhs..(off + 1) * nrhs];
                    for j in 0..nelim {
                        let lij = l_panel[j * m + nelim + i];
                        let xj = &x1[j * nrhs..(j + 1) * nrhs];
                        for c in 0..nrhs {
                            dst[c] -= lij * xj[c];
                        }
                    }
                } else {
                    ext_rows.push(r as u32);
                    let base = ext_vals.len();
                    ext_vals.resize(base + nrhs, 0.0);
                    let dst = &mut ext_vals[base..base + nrhs];
                    for j in 0..nelim {
                        let lij = l_panel[j * m + nelim + i];
                        let xj = &x1[j * nrhs..(j + 1) * nrhs];
                        for c in 0..nrhs {
                            dst[c] += lij * xj[c];
                        }
                    }
                }
            }
        }
    }

    apply_diag_batch_in_place(f, x1, nrhs);
    for j in 0..nelim {
        let off = rows[j] - col_lo;
        y_sub_rm[off * nrhs..(off + 1) * nrhs].copy_from_slice(&x1[j * nrhs..(j + 1) * nrhs]);
    }
}

unsafe fn backward_front_batch_raw(
    level: SimdLevel,
    f: &FrontFactorData,
    nrhs: usize,
    y_rm_ptr: *mut f64,
    x1_rm: &mut [f64],
    x2_cm: &mut [f64],
    pool: Option<&DagThreadPool>,
) {
    let nelim = f.nelim;
    if nelim == 0 {
        return;
    }
    let m = f.front_size;
    let rows = &f.front_rows[..m];
    let l_panel = &f.l_panel[..nelim * m];

    unsafe {
        if nelim == 1 {
            let r0 = rows[0];
            if m > 1 {
                match level {
                    #[cfg(target_arch = "x86_64")]
                    SimdLevel::Avx512 => {
                        avx512_kernels::batch_nelim1_bwd_avx512(
                            m,
                            nrhs,
                            l_panel.as_ptr(),
                            rows.as_ptr(),
                            y_rm_ptr,
                            r0,
                        );
                    }
                    _ => {
                        let acc = &mut x1_rm[..nrhs];
                        std::ptr::copy_nonoverlapping(
                            y_rm_ptr.add(r0 * nrhs),
                            acc.as_mut_ptr(),
                            nrhs,
                        );
                        for k in 1..m {
                            let lk = l_panel[k];
                            let yk = y_rm_ptr.add(rows[k] * nrhs);
                            for r in 0..nrhs {
                                acc[r] -= lk * *yk.add(r);
                            }
                        }
                        std::ptr::copy_nonoverlapping(acc.as_ptr(), y_rm_ptr.add(r0 * nrhs), nrhs);
                    }
                }
            }
            return;
        }

        let x1 = &mut x1_rm[..nelim * nrhs];
        for j in 0..nelim {
            std::ptr::copy_nonoverlapping(
                y_rm_ptr.add(rows[j] * nrhs),
                x1.as_mut_ptr().add(j * nrhs),
                nrhs,
            );
        }

        let rem = m - nelim;
        if rem > 0 {
            for i in 0..rem {
                let src = y_rm_ptr.add(rows[nelim + i] * nrhs);
                for r in 0..nrhs {
                    *x2_cm.get_unchecked_mut(r * rem + i) = *src.add(r);
                }
            }

            let work = rem * nelim * nrhs;
            if let Some(p) = pool
                && p.num_threads() > 1
                && work >= BATCH_INTRA_PAR_THRESHOLD
                && nelim >= 12
            {
                let col_chunk = (nelim / (p.num_threads() * 2)).clamp(6, 24);
                let col_chunk = col_chunk.div_ceil(3) * 3;
                let nchunks = nelim.div_ceil(col_chunk);
                let lp = SyncPtr(l_panel.as_ptr().add(nelim));
                let xp = SyncPtr(x2_cm.as_ptr());
                let dp = SyncMutPtr(x1.as_mut_ptr());
                p.parallel_for(nchunks, |ci| {
                    let c0 = ci * col_chunk;
                    let clen = (nelim - c0).min(col_chunk);
                    gemm_tn_sub_dispatch(
                        level,
                        rem,
                        clen,
                        nrhs,
                        lp.ptr().add(c0 * m),
                        m,
                        xp.ptr(),
                        rem,
                        dp.ptr().add(c0 * nrhs),
                        nrhs,
                    );
                });
            } else {
                gemm_tn_sub_dispatch(
                    level,
                    rem,
                    nelim,
                    nrhs,
                    l_panel.as_ptr().add(nelim),
                    m,
                    x2_cm.as_ptr(),
                    rem,
                    x1.as_mut_ptr(),
                    nrhs,
                );
            }
        }

        solve_l11_backward_batch(level, nelim, m, nrhs, l_panel, x1, x2_cm, pool);

        for j in 0..nelim {
            std::ptr::copy_nonoverlapping(
                x1.as_ptr().add(j * nrhs),
                y_rm_ptr.add(rows[j] * nrhs),
                nrhs,
            );
        }
    }
}

fn solve_batch_in_place_impl(
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    rhs_col_major: &mut [f64],
    nrhs: usize,
    pool: Option<&DagThreadPool>,
    plan: Option<&SolvePlan>,
    ws: &mut SolveWorkspace,
) {
    let n = sym.n;
    assert_eq!(
        factor.n, n,
        "factor dimension {} != symbolic dimension {}",
        factor.n, n
    );
    assert_eq!(
        rhs_col_major.len(),
        n * nrhs,
        "rhs length {} must equal n * nrhs ({} * {})",
        rhs_col_major.len(),
        n,
        nrhs
    );
    if n == 0 || nrhs == 0 {
        return;
    }
    let valid_plan = plan.filter(|p| p.matches_factor(factor));
    if nrhs == 1 || factor.compact.is_some() {
        let max_front = valid_plan.map_or_else(|| factor_max_front(factor), |p| p.max_front);
        ws.ensure_single(n, max_front);
        for r in 0..nrhs {
            solve_in_place_slices(
                factor,
                sym,
                &mut rhs_col_major[r * n..(r + 1) * n],
                &mut ws.y[..n],
                &mut ws.front_buf[..max_front],
                &mut ws.par_p_acc,
                &mut ws.par_front_buf,
                true,
                pool,
                valid_plan,
            );
        }
        return;
    }

    let level = active_simd_level();
    let has_scale = factor.scale.len() == n;
    let par_pool = pool.filter(|p| p.num_threads() > 1);

    let owned_plan;
    let active_plan: Option<&SolvePlan> = if let Some(pl) = valid_plan {
        Some(pl)
    } else if let Some(p) = par_pool {
        owned_plan = SolvePlan::build(factor, sym, p.num_threads());
        Some(&owned_plan)
    } else {
        None
    };

    let max_front = active_plan.map_or_else(|| factor_max_front(factor), |p| p.max_front);
    ws.ensure_batch(n, max_front, nrhs);

    let y_rm = &mut ws.y_rm[..n * nrhs];
    let x1_rm = &mut ws.x1_rm[..max_front * nrhs];
    let work_cm = &mut ws.work_cm[..max_front * nrhs];

    // Step 1: Scale, Permute & Transpose col-major `rhs[r * n + p]` -> row-major `y_rm[k * nrhs + r]`.
    if let Some(p) = par_pool
        && n * nrhs >= 131_072
    {
        let chunk = 4096usize;
        let nchunks = n.div_ceil(chunk);
        let y_ptr = SyncMutPtr(y_rm.as_mut_ptr());
        let rhs_ref = &*rhs_col_major;
        let perm = &sym.perm;
        let scale = &factor.scale;
        p.parallel_for(nchunks, |ci| {
            let k0 = ci * chunk;
            let k1 = (k0 + chunk).min(n);
            unsafe {
                if has_scale {
                    for k in k0..k1 {
                        let pv = *perm.get_unchecked(k);
                        let s = *scale.get_unchecked(pv);
                        let dst = y_ptr.ptr().add(k * nrhs);
                        for r in 0..nrhs {
                            *dst.add(r) = s * *rhs_ref.get_unchecked(r * n + pv);
                        }
                    }
                } else {
                    for k in k0..k1 {
                        let pv = *perm.get_unchecked(k);
                        let dst = y_ptr.ptr().add(k * nrhs);
                        for r in 0..nrhs {
                            *dst.add(r) = *rhs_ref.get_unchecked(r * n + pv);
                        }
                    }
                }
            }
        });
    } else if has_scale {
        let perm = &sym.perm;
        let scale = &factor.scale;
        for k in 0..n {
            let pv = perm[k];
            let s = scale[pv];
            let dst = &mut y_rm[k * nrhs..(k + 1) * nrhs];
            for r in 0..nrhs {
                dst[r] = s * rhs_col_major[r * n + pv];
            }
        }
    } else {
        let perm = &sym.perm;
        for k in 0..n {
            let pv = perm[k];
            let dst = &mut y_rm[k * nrhs..(k + 1) * nrhs];
            for r in 0..nrhs {
                dst[r] = rhs_col_major[r * n + pv];
            }
        }
    }

    if let (Some(p), Some(pl)) = (par_pool, active_plan)
        && pl.use_tree_par
    {
        // ---- Two-Level Parallel Multi-RHS Forward + Fused Diagonal ----
        let ng = pl.groups.len();
        let ext_slots: Vec<Slot<(Vec<u32>, Vec<f64>)>> = (0..ng)
            .map(|_| Slot(UnsafeCell::new((Vec::new(), Vec::new()))))
            .collect();

        let y_raw = SyncMutPtr(y_rm.as_mut_ptr());
        p.parallel_for(ng, |si| {
            let gi = pl.sched_order[si];
            let grp = &pl.groups[gi];
            let mut local_x1 = vec![0.0f64; grp.max_front * nrhs];
            let mut local_u = vec![0.0f64; grp.max_front * nrhs];
            let mut ext_rows = Vec::<u32>::with_capacity(1024);
            let mut ext_vals = Vec::<f64>::with_capacity(1024 * nrhs);

            for st in &grp.subtrees {
                let col_len = st.col_hi - st.col_lo;
                let y_sub_rm = unsafe {
                    std::slice::from_raw_parts_mut(
                        y_raw.ptr().add(st.col_lo * nrhs),
                        col_len * nrhs,
                    )
                };
                for s in st.front_lo..=st.front_hi {
                    forward_front_batch_subtree(
                        level,
                        &factor.fronts[s],
                        nrhs,
                        st.col_lo,
                        col_len,
                        y_sub_rm,
                        &mut local_x1,
                        &mut local_u,
                        &mut ext_rows,
                        &mut ext_vals,
                    );
                }
            }
            unsafe {
                *ext_slots[gi].0.get() = (ext_rows, ext_vals);
            }
        });

        for slot in &ext_slots {
            let (rows_u, vals_u) = unsafe { &*slot.0.get() };
            for (idx, &r) in rows_u.iter().enumerate() {
                let dst = &mut y_rm[(r as usize) * nrhs..(r as usize + 1) * nrhs];
                let src = &vals_u[idx * nrhs..(idx + 1) * nrhs];
                for c in 0..nrhs {
                    dst[c] -= src[c];
                }
            }
        }

        for &s in &pl.trunk {
            forward_front_batch(
                level,
                &factor.fronts[s],
                nrhs,
                y_rm,
                x1_rm,
                work_cm,
                Some(p),
            );
        }

        // ---- Two-Level Parallel Multi-RHS Backward ----
        let y_ptr = y_rm.as_mut_ptr();
        for &s in pl.trunk.iter().rev() {
            unsafe {
                backward_front_batch_raw(
                    level,
                    &factor.fronts[s],
                    nrhs,
                    y_ptr,
                    x1_rm,
                    work_cm,
                    Some(p),
                );
            }
        }

        let y_raw = SyncMutPtr(y_rm.as_mut_ptr());
        p.parallel_for(ng, |si| {
            let gi = pl.sched_order[si];
            let grp = &pl.groups[gi];
            let mut local_x1 = vec![0.0f64; grp.max_front * nrhs];
            let mut local_x2 = vec![0.0f64; grp.max_front * nrhs];
            for st in grp.subtrees.iter().rev() {
                for s in (st.front_lo..=st.front_hi).rev() {
                    unsafe {
                        backward_front_batch_raw(
                            level,
                            &factor.fronts[s],
                            nrhs,
                            y_raw.ptr(),
                            &mut local_x1,
                            &mut local_x2,
                            None,
                        );
                    }
                }
            }
        });
    } else {
        for f in &factor.fronts {
            forward_front_batch(level, f, nrhs, y_rm, x1_rm, work_cm, par_pool);
        }
        let y_ptr = y_rm.as_mut_ptr();
        for f in factor.fronts.iter().rev() {
            unsafe {
                backward_front_batch_raw(level, f, nrhs, y_ptr, x1_rm, work_cm, par_pool);
            }
        }
    }

    // Step 5: Unpermute, Unscale & Transpose row-major `y_rm` -> col-major `rhs[r * n + p]`.
    if let Some(p) = par_pool
        && n * nrhs >= 131_072
    {
        let rhs_ptr = SyncMutPtr(rhs_col_major.as_mut_ptr());
        let y_ref = &*y_rm;
        let perm = &sym.perm;
        let scale = &factor.scale;
        p.parallel_for(nrhs, |r| unsafe {
            let col = rhs_ptr.ptr().add(r * n);
            if has_scale {
                for k in 0..n {
                    let pv = *perm.get_unchecked(k);
                    *col.add(pv) = *scale.get_unchecked(pv) * *y_ref.get_unchecked(k * nrhs + r);
                }
            } else {
                for k in 0..n {
                    let pv = *perm.get_unchecked(k);
                    *col.add(pv) = *y_ref.get_unchecked(k * nrhs + r);
                }
            }
        });
    } else if has_scale {
        let perm = &sym.perm;
        let scale = &factor.scale;
        for k in 0..n {
            let pv = perm[k];
            let s = scale[pv];
            let src = &y_rm[k * nrhs..(k + 1) * nrhs];
            for r in 0..nrhs {
                rhs_col_major[r * n + pv] = s * src[r];
            }
        }
    } else {
        let perm = &sym.perm;
        for k in 0..n {
            let pv = perm[k];
            let src = &y_rm[k * nrhs..(k + 1) * nrhs];
            for r in 0..nrhs {
                rhs_col_major[r * n + pv] = src[r];
            }
        }
    }
}

/// Solves $A X = B$ in-place for `nrhs` right-hand sides stored in column-major `n x nrhs`
/// layout (`rhs_col_major[r * n + i]` is row `i` of right-hand side `r`), using BLAS-3
/// `gemm_nt_rect_sub` + AVX-512 `gemm_tn`.
pub fn solve_batch_in_place(
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    rhs_col_major: &mut [f64],
    nrhs: usize,
) {
    let mut ws = SolveWorkspace::for_batch(factor, nrhs);
    solve_batch_in_place_impl(factor, sym, rhs_col_major, nrhs, None, None, &mut ws);
}

/// Zero-allocation multi-RHS BLAS-3 batch solve reusing caller-owned [`SolveWorkspace`].
pub fn solve_batch_in_place_ws(
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    rhs_col_major: &mut [f64],
    nrhs: usize,
    ws: &mut SolveWorkspace,
) {
    solve_batch_in_place_impl(factor, sym, rhs_col_major, nrhs, None, None, ws);
}

/// Multi-RHS BLAS-3 batch solve using two-level `DagThreadPool` parallelism.
pub fn solve_batch_in_place_par(
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    rhs_col_major: &mut [f64],
    nrhs: usize,
    pool: &DagThreadPool,
) {
    let mut ws = SolveWorkspace::for_batch(factor, nrhs);
    solve_batch_in_place_impl(factor, sym, rhs_col_major, nrhs, Some(pool), None, &mut ws);
}

/// Multi-RHS BLAS-3 batch solve reusing an optional `DagThreadPool`, [`SolvePlan`], and [`SolveWorkspace`].
pub fn solve_batch_in_place_with_plan(
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    rhs_col_major: &mut [f64],
    nrhs: usize,
    pool: Option<&DagThreadPool>,
    plan: Option<&SolvePlan>,
    ws: &mut SolveWorkspace,
) {
    solve_batch_in_place_impl(factor, sym, rhs_col_major, nrhs, pool, plan, ws);
}

// ============================================================================
// Backward Error & Compensated Double-Double (`f64-f64`) Residual Arithmetic
// ============================================================================

/// Knuth's exact `TwoSum`: returns `(s, e)` with `s = fl(a + b)` and `a + b == s + e` exactly.
#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bb = s - a;
    let e = (a - (s - bb)) + (b - bb);
    (s, e)
}

/// Exact `TwoProd` via IEEE-754 fused multiply-add: `a * b == p + e` exactly.
#[inline(always)]
fn two_prod(a: f64, b: f64) -> (f64, f64) {
    let p = a * b;
    let e = a.mul_add(b, -p);
    (p, e)
}

/// Hida-Li-Bailey `ieee_add`: accurate double-double addition `(a_hi + a_lo) + (b_hi + b_lo)`.
#[inline(always)]
fn dd_add_pair(a_hi: f64, a_lo: f64, b_hi: f64, b_lo: f64) -> (f64, f64) {
    let (s1, s2) = two_sum(a_hi, b_hi);
    let (t1, t2) = two_sum(a_lo, b_lo);
    let c = s2 + t1;
    let (vh, vl) = two_sum(s1, c);
    let w = t2 + vl;
    two_sum(vh, w)
}

/// Computes the exact compensated double-double residual $r = b - A x$ for symmetric CSC `mat`.
///
/// On return, `r_hi[i] + r_lo[i]` equals $(b - A x)_i$ to ~106 bits of precision.
pub fn compute_residual_dd(
    mat: &SymCscMatrix,
    x: &[f64],
    b: &[f64],
    r_hi: &mut [f64],
    r_lo: &mut [f64],
) {
    let n = mat.n;
    debug_assert_eq!(x.len(), n);
    debug_assert_eq!(b.len(), n);
    debug_assert_eq!(r_hi.len(), n);
    debug_assert_eq!(r_lo.len(), n);

    r_hi.copy_from_slice(b);
    r_lo.fill(0.0);

    for j in 0..n {
        let mut k = mat.col_ptr[j];
        let end = mat.col_ptr[j + 1];
        let xj = x[j];
        let mut acc_hi = r_hi[j];
        let mut acc_lo = r_lo[j];

        if k < end && mat.row_idx[k] == j {
            let (p_hi, p_lo) = two_prod(-mat.values[k], xj);
            (acc_hi, acc_lo) = dd_add_pair(acc_hi, acc_lo, p_hi, p_lo);
            k += 1;
        }
        for idx in k..end {
            let i = mat.row_idx[idx];
            let v = -mat.values[idx];

            let (p1_hi, p1_lo) = two_prod(v, xj);
            let (hi_i, lo_i) = dd_add_pair(r_hi[i], r_lo[i], p1_hi, p1_lo);
            r_hi[i] = hi_i;
            r_lo[i] = lo_i;

            let (p2_hi, p2_lo) = two_prod(v, x[i]);
            (acc_hi, acc_lo) = dd_add_pair(acc_hi, acc_lo, p2_hi, p2_lo);
        }
        r_hi[j] = acc_hi;
        r_lo[j] = acc_lo;
    }
}

/// Computes the exact double-double normwise scaled backward error
/// $\frac{\|\operatorname{dd}(b - A x)\|_\infty}{\|A\|_\infty \|x\|_\infty + \|b\|_\infty}$
/// and fills `r_hi` / `r_lo` with the compensated residual $b - A x$.
pub fn compute_backward_error_dd(
    mat: &SymCscMatrix,
    x: &[f64],
    b: &[f64],
    r_hi: &mut [f64],
    r_lo: &mut [f64],
    a_inf: f64,
    b_inf: f64,
) -> f64 {
    let n = mat.n;
    if n == 0 {
        return 0.0;
    }
    let x_inf = vec_inf_norm(x);
    if !x_inf.is_finite() {
        return f64::INFINITY;
    }

    compute_residual_dd(mat, x, b, r_hi, r_lo);

    let mut res_inf = 0.0f64;
    for i in 0..n {
        let r = (r_hi[i] + r_lo[i]).abs();
        if !r.is_finite() {
            return f64::INFINITY;
        }
        if r > res_inf {
            res_inf = r;
        }
    }

    let denom = a_inf * x_inf + b_inf;
    if denom == 0.0 {
        if res_inf == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        res_inf / denom
    }
}

/// Computes `f64` residual `r = b - A x` into `r_buf` and its normwise scaled backward error.
fn compute_backward_error_f64_res(
    mat: &SymCscMatrix,
    x: &[f64],
    b: &[f64],
    r_buf: &mut [f64],
    a_inf: f64,
    b_inf: f64,
) -> f64 {
    let n = mat.n;
    if n == 0 {
        return 0.0;
    }
    let x_inf = vec_inf_norm(x);
    if !x_inf.is_finite() {
        return f64::INFINITY;
    }

    mat.spmv(x, r_buf);

    let mut res_inf = 0.0f64;
    for i in 0..n {
        let ri = b[i] - r_buf[i];
        r_buf[i] = ri;
        let ar = ri.abs();
        if !ar.is_finite() {
            return f64::INFINITY;
        }
        if ar > res_inf {
            res_inf = ar;
        }
    }

    let denom = a_inf * x_inf + b_inf;
    if denom == 0.0 {
        if res_inf == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        res_inf / denom
    }
}

/// Computes the normwise scaled backward error
/// $\frac{\|A x - b\|_\infty}{\|A\|_\infty \|x\|_\infty + \|b\|_\infty}$.
///
/// Returns `0.0` if the denominator is `0.0` (and residual is zero), or `f64::INFINITY`
/// if any entry of `x` (or the residual) is non-finite.
/// On finite inputs, `ax_buf` holds $A x$ on return.
pub fn compute_backward_error(
    mat: &SymCscMatrix,
    x: &[f64],
    b: &[f64],
    ax_buf: &mut [f64],
    a_inf: f64,
) -> f64 {
    let n = mat.n;
    assert_eq!(x.len(), n, "x length must equal matrix dimension");
    assert_eq!(b.len(), n, "b length must equal matrix dimension");
    assert_eq!(ax_buf.len(), n, "ax_buf length must equal matrix dimension");
    if n == 0 {
        return 0.0;
    }

    let x_inf = vec_inf_norm(x);
    if !x_inf.is_finite() {
        return f64::INFINITY;
    }

    let b_inf = vec_inf_norm(b);
    if !b_inf.is_finite() {
        return f64::INFINITY;
    }

    mat.spmv(x, ax_buf);

    let mut res_inf = 0.0f64;
    for i in 0..n {
        let r = (ax_buf[i] - b[i]).abs();
        if !r.is_finite() {
            return f64::INFINITY;
        }
        if r > res_inf {
            res_inf = r;
        }
    }

    let denom = a_inf * x_inf + b_inf;
    if denom == 0.0 {
        if res_inf == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        res_inf / denom
    }
}

// ============================================================================
// Carson & Higham (2018) Preconditioned DD-GMRES(m)-IR Fallback
// ============================================================================

/// Configuration for hybrid Classical IR + Preconditioned DD-GMRES-IR.
#[derive(Clone, Debug)]
pub struct GmresIrOptions {
    /// Maximum stationary classical IR steps before checking stall condition (default: `5`).
    pub max_classical_ir_steps: usize,
    /// Stall ratio for classical IR: if `trial_berr >= stall_ratio * prev_berr` while still
    /// above `gmres_trigger_tol`, classical IR declares stall and hands off to DD-GMRES-IR.
    pub classical_stall_ratio: f64,
    /// Fast-path stopping tolerance: zero GMRES overhead when `berr <= ir_tol` (default: `1e-12`).
    pub ir_tol: f64,
    /// Backward error threshold above which stalled classical IR triggers GMRES-IR (default: `1e-10`).
    pub gmres_trigger_tol: f64,
    /// Target backward error once GMRES-IR has been invoked (default: `1e-14`).
    pub target_berr: f64,
    /// Inner Krylov subspace dimension `m` for restarted GMRES(`m`) (default: `10`).
    pub gmres_restart: usize,
    /// Maximum outer Carson & Higham IR iterations (default: `8`).
    pub max_gmres_outer_steps: usize,
    /// Use compensated double-double (`f64-f64`) arithmetic for outer residuals `r = b - A x`.
    pub use_dd_residual: bool,
    /// Use Ruiz-equilibrated operator `D_s A M^{-1} D_s^{-1}` inside GMRES when `factor.scale` is present.
    pub use_equilibrated_gmres: bool,
    /// Perform forward-error polishing passes while `||dx||_inf / ||x||_inf > forward_tol`.
    pub polish_forward_error: bool,
    /// Relative step tolerance for forward-error polishing termination (default: `1e-12`).
    pub forward_tol: f64,
}

impl Default for GmresIrOptions {
    fn default() -> Self {
        Self {
            max_classical_ir_steps: 5,
            classical_stall_ratio: 0.5,
            ir_tol: 1e-12,
            gmres_trigger_tol: DEFAULT_GMRES_TRIGGER_TOL,
            target_berr: 1e-14,
            gmres_restart: 10,
            max_gmres_outer_steps: 8,
            use_dd_residual: true,
            use_equilibrated_gmres: true,
            polish_forward_error: true,
            forward_tol: 1e-12,
        }
    }
}

impl GmresIrOptions {
    /// Derive `GmresIrOptions` from `SolverOptions`.
    pub fn from_solver_options(opts: &SolverOptions) -> Self {
        Self {
            max_classical_ir_steps: opts.max_ir_steps,
            ir_tol: opts.ir_tol,
            gmres_trigger_tol: opts.ir_tol.max(DEFAULT_GMRES_TRIGGER_TOL),
            target_berr: opts.ir_tol.min(1e-14),
            ..Self::default()
        }
    }
}

/// Detailed telemetry returned by [`solve_with_gmres_ir`] / [`solve_with_gmres_ir_ws`].
#[derive(Clone, Debug, Default)]
pub struct GmresIrReport {
    pub initial_berr: f64,
    pub post_classical_berr: f64,
    pub final_berr: f64,
    pub final_berr_dd: f64,
    pub classical_ir_steps: usize,
    pub gmres_invoked: bool,
    pub gmres_outer_steps: usize,
    pub gmres_total_inner_iters: usize,
    pub gmres_reorth_count: usize,
    pub direct_solve_ms: f64,
    pub classical_ir_ms: f64,
    pub gmres_ir_ms: f64,
}

/// Runs one cycle of right-preconditioned GMRES(`m`) to solve `A d = r`
/// (or equilibrated `(D_s A M^{-1} D_s^{-1}) u = D_s r`, `d = M^{-1} D_s^{-1} u`)
/// using the SIMD-accelerated multifrontal solve as preconditioner.
#[allow(clippy::too_many_arguments)]
fn gmres_cycle(
    mat: &SymCscMatrix,
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    r: &[f64],
    dx_out: &mut [f64],
    inner_rel_tol: f64,
    equilibrate: bool,
    y_ws: &mut [f64],
    front_ws: &mut [f64],
    par_p_acc: &mut Vec<f64>,
    par_front_buf: &mut Vec<f64>,
    pool: Option<&DagThreadPool>,
    plan: Option<&SolvePlan>,
    ws: &mut GmresWorkspace,
) -> (usize, usize, f64) {
    let n = ws.n;
    let m = ws.m;
    let ld_h = m + 1;
    let use_scale = equilibrate && factor.scale.len() == n;

    {
        let v0 = &mut ws.v[0..n];
        if use_scale {
            for i in 0..n {
                v0[i] = factor.scale[i] * r[i];
            }
        } else {
            v0.copy_from_slice(r);
        }
    }

    let beta = l2_norm_safe(&ws.v[0..n]);
    if beta == 0.0 || !beta.is_finite() {
        dx_out.fill(0.0);
        return (0, 0, if beta == 0.0 { 0.0 } else { f64::INFINITY });
    }

    let inv_beta = 1.0 / beta;
    for val in &mut ws.v[0..n] {
        *val *= inv_beta;
    }

    ws.h[..(m + 1) * m].fill(0.0);
    ws.g[..m + 1].fill(0.0);
    ws.g[0] = beta;

    let mut k_done = 0usize;
    let mut reorth_count = 0usize;

    for j in 0..m {
        // 1. SIMD preconditioner apply: z_j = M^{-1}(D_s^{-1} v_j) [or M^{-1} v_j if unscaled]
        {
            let vj = &ws.v[j * n..(j + 1) * n];
            let zj = &mut ws.z[j * n..(j + 1) * n];
            zj.copy_from_slice(vj);
            solve_in_place_slices(
                factor,
                sym,
                zj,
                y_ws,
                front_ws,
                par_p_acc,
                par_front_buf,
                !use_scale,
                pool,
                plan,
            );
        }

        if !ws.z[j * n..(j + 1) * n].iter().all(|v| v.is_finite()) {
            break;
        }

        // 2. Sparse matrix-vector product: w = D_s * (A * z_j)
        mat.spmv(&ws.z[j * n..(j + 1) * n], &mut ws.w[..n]);
        if use_scale {
            for i in 0..n {
                ws.w[i] *= factor.scale[i];
            }
        }

        let w_norm_before = l2_norm_safe(&ws.w[..n]);
        if !w_norm_before.is_finite() {
            break;
        }

        // 3. Modified Gram-Schmidt with DGKS reorthogonalization
        let h_col = &mut ws.h[j * ld_h..(j + 1) * ld_h];
        for i in 0..=j {
            let vi = &ws.v[i * n..(i + 1) * n];
            let hij = dot_product(vi, &ws.w[..n]);
            h_col[i] = hij;
            if hij != 0.0 {
                for (wi, &vii) in ws.w[..n].iter_mut().zip(vi.iter()) {
                    *wi -= hij * vii;
                }
            }
        }

        let mut h_next = l2_norm_safe(&ws.w[..n]);
        if h_next < 0.707_106_781_186_547_6 * w_norm_before {
            reorth_count += 1;
            for i in 0..=j {
                let vi = &ws.v[i * n..(i + 1) * n];
                let corr = dot_product(vi, &ws.w[..n]);
                h_col[i] += corr;
                if corr != 0.0 {
                    for (wi, &vii) in ws.w[..n].iter_mut().zip(vi.iter()) {
                        *wi -= corr * vii;
                    }
                }
            }
            h_next = l2_norm_safe(&ws.w[..n]);
        }

        h_col[j + 1] = h_next;

        // 4. Normalize v_{j+1} unless happy breakdown
        let happy_breakdown = h_next <= 1e-16 * w_norm_before || h_next == 0.0;
        if !happy_breakdown {
            let inv_h = 1.0 / h_next;
            let v_next = &mut ws.v[(j + 1) * n..(j + 2) * n];
            for (dst, &src) in v_next.iter_mut().zip(ws.w[..n].iter()) {
                *dst = src * inv_h;
            }
        }

        // 5. Apply previous Givens rotations to column j of H
        for i in 0..j {
            let temp = ws.cs[i] * h_col[i] + ws.sn[i] * h_col[i + 1];
            h_col[i + 1] = -ws.sn[i] * h_col[i] + ws.cs[i] * h_col[i + 1];
            h_col[i] = temp;
        }

        // 6. Compute and apply new Givens rotation for (h_col[j], h_col[j+1])
        let (c, s, r_diag) = givens_rotation(h_col[j], h_col[j + 1]);
        ws.cs[j] = c;
        ws.sn[j] = s;
        h_col[j] = r_diag;
        h_col[j + 1] = 0.0;

        let g_j = ws.g[j];
        ws.g[j] = c * g_j;
        ws.g[j + 1] = -s * g_j;

        k_done = j + 1;

        let rel_res = ws.g[j + 1].abs() / beta;
        if happy_breakdown || rel_res <= inner_rel_tol {
            break;
        }
    }

    if k_done == 0 {
        dx_out.fill(0.0);
        return (0, reorth_count, 1.0);
    }

    let mut k_eff = k_done;
    while k_eff > 0 {
        let diag = ws.h[(k_eff - 1) * ld_h + (k_eff - 1)];
        if diag.abs() > 1e-300 && diag.is_finite() {
            break;
        }
        k_eff -= 1;
    }
    if k_eff == 0 {
        dx_out.fill(0.0);
        return (k_done, reorth_count, 1.0);
    }

    for i in 0..k_eff {
        ws.y_ls[i] = ws.g[i];
    }
    for j in (0..k_eff).rev() {
        let diag = ws.h[j * ld_h + j];
        let yj = ws.y_ls[j] / diag;
        ws.y_ls[j] = yj;
        for i in 0..j {
            ws.y_ls[i] -= ws.h[j * ld_h + i] * yj;
        }
    }

    // Form correction dx = sum_{j=0..k_eff} y_j * z_j (zero extra preconditioner solve!)
    dx_out.fill(0.0);
    for j in 0..k_eff {
        let yj = ws.y_ls[j];
        if yj != 0.0 && yj.is_finite() {
            let zj = &ws.z[j * n..(j + 1) * n];
            for (dst, &zv) in dx_out.iter_mut().zip(zj.iter()) {
                *dst += yj * zv;
            }
        }
    }

    let final_rel_res = ws.g[k_eff].abs() / beta;
    (k_done, reorth_count, final_rel_res)
}

/// Core hybrid Classical IR + Carson-Higham DD-GMRES(10)-IR implementation reusing `ws`.
#[allow(clippy::too_many_arguments)]
fn solve_with_gmres_ir_core(
    mat: &SymCscMatrix,
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    b: &[f64],
    x: &mut [f64],
    opts: &GmresIrOptions,
    skip_berr_when_zero_steps: bool,
    pool: Option<&DagThreadPool>,
    plan: Option<&SolvePlan>,
    ws: &mut SolveWorkspace,
) -> (usize, f64, GmresIrReport) {
    let n = mat.n;
    assert_eq!(
        sym.n, n,
        "symbolic analysis dimension must equal matrix dimension"
    );
    assert_eq!(
        factor.n, n,
        "factor dimension {} != matrix dimension {}",
        factor.n, n
    );
    assert_eq!(b.len(), n, "rhs length must equal matrix dimension");
    assert_eq!(x.len(), n, "solution length must equal matrix dimension");

    let mut report = GmresIrReport::default();
    if n == 0 {
        return (0, 0.0, report);
    }

    let owned_plan;
    let active_plan: Option<&SolvePlan> =
        if let Some(pl) = plan.filter(|pl| pl.matches_factor(factor)) {
            Some(pl)
        } else if let Some(p) = pool.filter(|p| p.num_threads() > 1) {
            owned_plan = SolvePlan::build(factor, sym, p.num_threads());
            Some(&owned_plan)
        } else {
            None
        };

    let max_front = active_plan.map_or_else(|| factor_max_front(factor), |p| p.max_front);

    // ------------------------------------------------------------------------
    // Stage 1: Initial direct solve (zero-overhead fast path when max_ir_steps == 0)
    // ------------------------------------------------------------------------
    let t_direct = if skip_berr_when_zero_steps && opts.max_classical_ir_steps == 0 {
        None
    } else {
        Some(Instant::now())
    };

    ws.ensure_single(n, max_front);
    x.copy_from_slice(b);
    solve_in_place_slices(
        factor,
        sym,
        x,
        &mut ws.y[..n],
        &mut ws.front_buf[..max_front],
        &mut ws.par_p_acc,
        &mut ws.par_front_buf,
        true,
        pool,
        active_plan,
    );

    // CRITICAL IPOPT / MadNLP / IPM fast path: skip inf_norm() and spmv() completely!
    if skip_berr_when_zero_steps && opts.max_classical_ir_steps == 0 {
        return (0, 0.0, report);
    }

    ws.ensure_ir(n, max_front);
    let a_inf = inf_norm_with_buf(mat, &mut ws.row_sums[..n]);
    let mut best_berr = compute_backward_error(mat, x, b, &mut ws.ax_buf[..n], a_inf);

    if let Some(t0) = t_direct {
        report.direct_solve_ms = t0.elapsed().as_secs_f64() * 1e3;
    }
    report.initial_berr = best_berr;
    report.post_classical_berr = best_berr;
    report.final_berr = best_berr;
    report.final_berr_dd = best_berr;

    // ZERO-OVERHEAD FAST PATH: return immediately when berr <= ir_tol.
    if best_berr <= opts.ir_tol {
        return (0, best_berr, report);
    }

    // ------------------------------------------------------------------------
    // Stage 2: Fast Rate-Based Classical Stationary Iterative Refinement
    // ------------------------------------------------------------------------
    let t_classical = Instant::now();
    let mut classical_steps = 0usize;

    if best_berr.is_finite() && opts.max_classical_ir_steps > 0 {
        for _ in 0..opts.max_classical_ir_steps {
            let prev_berr = best_berr;
            // `ws.ax_buf[..n]` holds `A * x` from the last accepted evaluation.
            for i in 0..n {
                ws.dx_buf[i] = b[i] - ws.ax_buf[i];
            }

            solve_in_place_slices(
                factor,
                sym,
                &mut ws.dx_buf[..n],
                &mut ws.y[..n],
                &mut ws.front_buf[..max_front],
                &mut ws.par_p_acc,
                &mut ws.par_front_buf,
                true,
                pool,
                active_plan,
            );

            // Use `ws.r_buf[..n]` as `x_trial = x + dx` (zero extra allocation).
            for i in 0..n {
                ws.r_buf[i] = x[i] + ws.dx_buf[i];
            }

            let trial_berr =
                compute_backward_error(mat, &ws.r_buf[..n], b, &mut ws.ax_buf[..n], a_inf);
            classical_steps += 1;

            if trial_berr < best_berr {
                x.copy_from_slice(&ws.r_buf[..n]);
                best_berr = trial_berr;
                if best_berr <= opts.ir_tol {
                    break;
                }
                // Rate-based stall detection: if classical IR failed to cut berr by at least
                // (1 / stall_ratio)x while still above the GMRES trigger, hand off immediately.
                if trial_berr >= opts.classical_stall_ratio * prev_berr
                    && trial_berr > opts.gmres_trigger_tol
                {
                    break;
                }
            } else {
                // Classical IR stalled or diverged: keep previous best `x` and check fallback.
                break;
            }
        }
    }

    report.classical_ir_ms = t_classical.elapsed().as_secs_f64() * 1e3;
    report.classical_ir_steps = classical_steps;
    report.post_classical_berr = best_berr;
    report.final_berr = best_berr;
    report.final_berr_dd = best_berr;

    let b_inf = vec_inf_norm(b);
    // Exit if classical IR succeeded within gmres_trigger_tol (or b is non-finite).
    if best_berr <= opts.gmres_trigger_tol || opts.max_gmres_outer_steps == 0 || !b_inf.is_finite()
    {
        return (classical_steps, best_berr, report);
    }

    // ------------------------------------------------------------------------
    // Stage 3: Automatic Preconditioned DD-GMRES(10)-IR Fallback (Carson & Higham 2018)
    // ------------------------------------------------------------------------
    let t_gmres = Instant::now();
    report.gmres_invoked = true;

    let use_scale = opts.use_equilibrated_gmres && factor.scale.len() == n;

    // Safeguard: if direct solve exploded (non-finite or worse than x = 0), start from x = 0.
    if !best_berr.is_finite() || best_berr > 1.0 {
        x.fill(0.0);
    }

    // Lazily allocate / reuse GMRES(m) and double-double residual buffers inside `ws`.
    ws.ensure_gmres(n, opts.gmres_restart, opts.use_dd_residual);

    let eq_l2_norm = |r: &[f64]| -> f64 {
        if use_scale {
            let mut max_abs = 0.0f64;
            for i in 0..n {
                let a = (factor.scale[i] * r[i]).abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs == 0.0 || !max_abs.is_finite() {
                return max_abs;
            }
            let inv = 1.0 / max_abs;
            let mut sum = 0.0f64;
            for i in 0..n {
                let s = (factor.scale[i] * r[i]) * inv;
                sum += s * s;
            }
            max_abs * sum.sqrt()
        } else {
            l2_norm_safe(r)
        }
    };

    // Split-borrow fields of `ws` cleanly for zero allocations throughout GMRES-IR.
    let y_ws = &mut ws.y[..n];
    let front_ws = &mut ws.front_buf[..max_front];
    let par_p_acc = &mut ws.par_p_acc;
    let par_front_buf = &mut ws.par_front_buf;
    let ax_buf = &mut ws.ax_buf[..n];
    let dx = &mut ws.dx_buf[..n];
    let r_hi = &mut ws.r_buf[..n];
    let x_trial = &mut ws.row_sums[..n]; // `a_inf` already computed; reuse `row_sums` as `x_trial`!
    let x_best = &mut ws.x_best[..n];
    let r_trial_hi = &mut ws.r_trial_hi[..n];
    let r_lo = &mut ws.r_lo;
    let r_trial_lo = &mut ws.r_trial_lo;
    let gmres_ws = ws.gmres.as_mut().expect("gmres workspace initialized");

    // Evaluate initial exact residual `r = b - A * x`.
    let mut cur_berr = if opts.use_dd_residual {
        compute_backward_error_dd(mat, x, b, r_hi, &mut r_lo[..n], a_inf, b_inf)
    } else {
        compute_backward_error_f64_res(mat, x, b, r_hi, a_inf, b_inf)
    };
    if !cur_berr.is_finite() {
        x.fill(0.0);
        r_hi.copy_from_slice(b);
        if opts.use_dd_residual {
            r_lo[..n].fill(0.0);
        }
        cur_berr = if b_inf == 0.0 { 0.0 } else { 1.0 };
    }

    x_best.copy_from_slice(x);
    let mut best_berr_work = cur_berr;
    let mut cur_eq_norm = eq_l2_norm(r_hi);

    let mut outer_steps = 0usize;
    let mut total_inner_iters = 0usize;
    let mut total_reorth = 0usize;
    let mut prev_dx_rel = f64::INFINITY;
    let mut stale_cycles = 0usize;

    for _ in 0..opts.max_gmres_outer_steps {
        let inner_rel_tol = if best_berr_work > opts.target_berr {
            (opts.target_berr / cur_berr.max(1e-300) * 0.05).clamp(1e-14, 1e-3)
        } else {
            1e-5
        };

        let (inner_iters, reorth, _inner_res) = gmres_cycle(
            mat,
            factor,
            sym,
            r_hi,
            dx,
            inner_rel_tol,
            opts.use_equilibrated_gmres,
            y_ws,
            front_ws,
            par_p_acc,
            par_front_buf,
            pool,
            active_plan,
            gmres_ws,
        );
        total_inner_iters += inner_iters;
        total_reorth += reorth;

        if inner_iters == 0 {
            break;
        }

        let mut dx_inf = 0.0f64;
        let mut x_trial_inf = 0.0f64;
        for i in 0..n {
            let d = dx[i];
            let xt = x[i] + d;
            x_trial[i] = xt;
            let ad = d.abs();
            if ad > dx_inf {
                dx_inf = ad;
            }
            let ax = xt.abs();
            if ax > x_trial_inf {
                x_trial_inf = ax;
            }
        }
        let dx_rel = if x_trial_inf > 0.0 {
            dx_inf / x_trial_inf
        } else {
            dx_inf
        };

        let trial_berr = if opts.use_dd_residual {
            compute_backward_error_dd(
                mat,
                x_trial,
                b,
                r_trial_hi,
                &mut r_trial_lo[..n],
                a_inf,
                b_inf,
            )
        } else {
            compute_backward_error_f64_res(mat, x_trial, b, r_trial_hi, a_inf, b_inf)
        };
        let trial_eq_norm = eq_l2_norm(r_trial_hi);

        outer_steps += 1;

        let berr_improved_best = trial_berr < best_berr_work;
        let eq_improved = trial_eq_norm < 0.99 * cur_eq_norm && trial_berr.is_finite();
        let forward_polish_accept = opts.use_dd_residual
            && opts.polish_forward_error
            && trial_berr <= opts.target_berr.max(2.0 * best_berr_work)
            && trial_berr <= 1e-13
            && dx_rel < prev_dx_rel * 0.5
            && dx_rel > 0.0;

        if berr_improved_best || forward_polish_accept {
            x_best.copy_from_slice(x_trial);
            if trial_berr < best_berr_work {
                best_berr_work = trial_berr;
            }
        }

        if berr_improved_best || eq_improved || forward_polish_accept {
            x.copy_from_slice(x_trial);
            r_hi.copy_from_slice(r_trial_hi);
            if opts.use_dd_residual {
                r_lo[..n].copy_from_slice(&r_trial_lo[..n]);
            }
            cur_berr = trial_berr;
            cur_eq_norm = trial_eq_norm;
            stale_cycles = 0;

            if berr_improved_best || forward_polish_accept {
                prev_dx_rel = dx_rel;
            }

            if best_berr_work <= opts.target_berr {
                let forward_done = !opts.use_dd_residual
                    || !opts.polish_forward_error
                    || dx_rel <= opts.forward_tol;
                if forward_done {
                    break;
                }
            }
        } else {
            stale_cycles += 1;
            if stale_cycles >= 1 {
                break;
            }
        }
    }

    // Restore best iterate by backward error (monotone safety guarantee).
    x.copy_from_slice(x_best);

    // Recompute standard `f64` backward error for apples-to-apples reporting.
    let final_berr_f64 = compute_backward_error(mat, x, b, ax_buf, a_inf);

    report.gmres_ir_ms = t_gmres.elapsed().as_secs_f64() * 1e3;
    report.gmres_outer_steps = outer_steps;
    report.gmres_total_inner_iters = total_inner_iters;
    report.gmres_reorth_count = total_reorth;
    report.final_berr = final_berr_f64;
    report.final_berr_dd = best_berr_work;

    (classical_steps + outer_steps, final_berr_f64, report)
}

/// Solves $A x = b$ with full hybrid Classical IR + Carson-Higham DD-GMRES-IR telemetry,
/// reusing caller-owned [`SolveWorkspace`].
pub fn solve_with_gmres_ir_ws(
    mat: &SymCscMatrix,
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    b: &[f64],
    x: &mut [f64],
    opts: &GmresIrOptions,
    ws: &mut SolveWorkspace,
) -> (usize, f64, GmresIrReport) {
    solve_with_gmres_ir_core(mat, factor, sym, b, x, opts, false, None, None, ws)
}

/// Solves $A x = b$ with full hybrid Classical IR + Carson-Higham DD-GMRES-IR telemetry.
pub fn solve_with_gmres_ir(
    mat: &SymCscMatrix,
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    b: &[f64],
    x: &mut [f64],
    opts: &GmresIrOptions,
) -> (usize, f64, GmresIrReport) {
    let mut ws = SolveWorkspace::for_refined(factor);
    solve_with_gmres_ir_core(mat, factor, sym, b, x, opts, false, None, None, &mut ws)
}

/// Solves $A x = b$ with iterative refinement using caller-owned [`SolveWorkspace`].
///
/// - **Zero-overhead fast path**: When `opts.max_ir_steps == 0`, executes the SIMD triangular
///   solve directly via `ws` and returns `(0, 0.0)` immediately without calling `mat.inf_norm()`
///   or `mat.spmv()`.
/// - **Hybrid IR + DD-GMRES(10) fallback**: When `opts.max_ir_steps > 0`, runs rate-based
///   classical IR first (`0` GMRES overhead when `berr <= opts.ir_tol`), and automatically
///   invokes Carson-Higham right-preconditioned DD-GMRES(10) if classical IR stalls with
///   `berr > max(opts.ir_tol, 1e-10)`.
pub fn solve_with_ir_ws(
    mat: &SymCscMatrix,
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    b: &[f64],
    x: &mut [f64],
    opts: &SolverOptions,
    ws: &mut SolveWorkspace,
) -> (usize, f64) {
    let gmres_opts = GmresIrOptions::from_solver_options(opts);
    let (steps, berr, _) =
        solve_with_gmres_ir_core(mat, factor, sym, b, x, &gmres_opts, true, None, None, ws);
    (steps, berr)
}

/// Solves $A x = b$ with iterative refinement using two-level `DagThreadPool` parallelism and
/// caller-owned [`SolveWorkspace`].
#[allow(clippy::too_many_arguments)]
pub fn solve_with_ir_par_ws(
    mat: &SymCscMatrix,
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    b: &[f64],
    x: &mut [f64],
    opts: &SolverOptions,
    pool: &DagThreadPool,
    plan: Option<&SolvePlan>,
    ws: &mut SolveWorkspace,
) -> (usize, f64) {
    let gmres_opts = GmresIrOptions::from_solver_options(opts);
    let (steps, berr, _) = solve_with_gmres_ir_core(
        mat,
        factor,
        sym,
        b,
        x,
        &gmres_opts,
        true,
        Some(pool),
        plan,
        ws,
    );
    (steps, berr)
}

/// Solves $A x = b$ with up to `opts.max_ir_steps` steps of rate-based classical iterative
/// refinement and automatic Carson-Higham DD-GMRES(10) fallback on severely ill-conditioned
/// systems.
///
/// When `opts.max_ir_steps == 0`, runs the SIMD triangular solve and returns `(0, 0.0)`
/// immediately without calling `mat.inf_norm()` or `mat.spmv()`.
///
/// Returns `(steps_taken, best_backward_error)`.
pub fn solve_with_ir(
    mat: &SymCscMatrix,
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    b: &[f64],
    x: &mut [f64],
    opts: &SolverOptions,
) -> (usize, f64) {
    let n = mat.n;
    assert_eq!(
        sym.n, n,
        "symbolic analysis dimension must equal matrix dimension"
    );
    assert_eq!(
        factor.n, n,
        "factor dimension {} != matrix dimension {}",
        factor.n, n
    );
    assert_eq!(b.len(), n, "rhs length must equal matrix dimension");
    assert_eq!(x.len(), n, "solution length must equal matrix dimension");
    if n == 0 {
        return (0, 0.0);
    }

    if opts.max_ir_steps == 0 {
        let mut ws = SolveWorkspace::for_factor(factor);
        x.copy_from_slice(b);
        solve_in_place_ws(factor, sym, x, &mut ws);
        return (0, 0.0);
    }

    let mut ws = SolveWorkspace::for_refined(factor);
    solve_with_ir_ws(mat, factor, sym, b, x, opts, &mut ws)
}

/// Solves $A x = b$ with iterative refinement using two-level `DagThreadPool` parallelism + SIMD.
pub fn solve_with_ir_par(
    mat: &SymCscMatrix,
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
    b: &[f64],
    x: &mut [f64],
    opts: &SolverOptions,
    pool: &DagThreadPool,
) -> (usize, f64) {
    let n = mat.n;
    assert_eq!(
        sym.n, n,
        "symbolic analysis dimension must equal matrix dimension"
    );
    assert_eq!(
        factor.n, n,
        "factor dimension {} != matrix dimension {}",
        factor.n, n
    );
    assert_eq!(b.len(), n, "rhs length must equal matrix dimension");
    assert_eq!(x.len(), n, "solution length must equal matrix dimension");
    if n == 0 {
        return (0, 0.0);
    }

    if opts.max_ir_steps == 0 {
        let mut ws = SolveWorkspace::for_factor(factor);
        x.copy_from_slice(b);
        solve_in_place_par_ws(factor, sym, x, pool, None, &mut ws);
        return (0, 0.0);
    }

    let mut ws = SolveWorkspace::for_refined(factor);
    solve_with_ir_par_ws(mat, factor, sym, b, x, opts, pool, None, &mut ws)
}

#[cfg(test)]
mod tests {
    use super::{
        GmresIrOptions, SolveWorkspace, compute_backward_error, compute_residual_dd, dot_product,
        inf_norm_with_buf, solve_2x2_sym, solve_batch_in_place, solve_batch_in_place_ws,
        solve_in_place, solve_in_place_ws, solve_with_gmres_ir_ws, solve_with_ir, solve_with_ir_ws,
        two_prod, two_sum,
    };
    use crate::SolverOptions;
    use crate::matrix::SymCscMatrix;
    use crate::numeric::multifrontal::{FactorStats, FrontFactorData, NumericFactor};
    use crate::symbolic::assembly::SymbolicAnalysis;

    fn make_single_front_factor(
        n: usize,
        l_panel: Vec<f64>,
        d_diag: Vec<f64>,
        d_sub: Vec<f64>,
        pivot_type: Vec<i8>,
        scale: Vec<f64>,
    ) -> (NumericFactor, SymbolicAnalysis) {
        let front = FrontFactorData {
            front_rows: (0..n).collect(),
            nelim: n,
            front_size: n,
            l_panel,
            d_diag,
            d_sub,
            pivot_type,
        };
        let factor = NumericFactor {
            factor_id: crate::numeric::multifrontal::next_factor_id(),
            n,
            scale,
            fronts: vec![front],
            compact: None,
            stats: FactorStats {
                n,
                max_front_size: n,
                ..Default::default()
            },
        };
        let sym = SymbolicAnalysis {
            n,
            perm: (0..n).collect(),
            inv_perm: (0..n).collect(),
            sn_ptr: vec![0, n],
            sn_parent: vec![-1],
            sn_children_ptr: vec![0, 0],
            sn_children: Vec::new(),
            sn_row_ptr: vec![0, n],
            sn_row_idx: (0..n).collect(),
            sn_rel_map_ptr: vec![0, 0],
            sn_rel_map: Vec::new(),
            est_nnz_l: n * (n + 1) / 2,
            max_front_size: n,
            subtree_flops: vec![0.0],
            cp_weight: vec![0.0],
            pattern_hash: 0,
            nnz_lower: 0,
            perm_col_ptr: vec![0; n + 1],
            perm_row_idx: Vec::new(),
            perm_val_map: Vec::new(),
            symbolic_ms: 0.0,
        };
        (factor, sym)
    }

    /// Reconstruct dense symmetric `A = D_s^{-1} L D L^T D_s^{-1}` (lower CSC) from a single-front factor.
    fn build_dense_sym_from_ldlt(
        n: usize,
        l: &[f64],
        d_diag: &[f64],
        d_sub: &[f64],
        pivot_type: &[i8],
        scale: &[f64],
    ) -> SymCscMatrix {
        // Compute M = L * D (col-major n x n)
        let mut ld_mat = vec![0.0f64; n * n];
        let mut k = 0;
        while k < n {
            if pivot_type[k] == 1 {
                let d = d_diag[k];
                for i in k..n {
                    let lik = if i == k { 1.0 } else { l[k * n + i] };
                    ld_mat[k * n + i] = lik * d;
                }
                k += 1;
            } else {
                let d11 = d_diag[k];
                let d21 = d_sub[k];
                let d22 = d_diag[k + 1];
                for i in k..n {
                    let l0 = if i == k { 1.0 } else { l[k * n + i] };
                    let l1 = if i < k + 1 {
                        0.0
                    } else if i == k + 1 {
                        1.0
                    } else {
                        l[(k + 1) * n + i]
                    };
                    ld_mat[k * n + i] = l0 * d11 + l1 * d21;
                    ld_mat[(k + 1) * n + i] = l0 * d21 + l1 * d22;
                }
                k += 2;
            }
        }

        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for j in 0..n {
            for i in j..n {
                let mut sum = 0.0;
                for p in 0..=j {
                    let ljp = if j == p { 1.0 } else { l[p * n + j] };
                    sum += ld_mat[p * n + i] * ljp;
                }
                let aij = sum / (scale[i] * scale[j]);
                if aij != 0.0 || i == j {
                    rows.push(i);
                    cols.push(j);
                    vals.push(aij);
                }
            }
        }
        SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap()
    }

    #[test]
    fn test_dot_product_lengths() {
        for len in [0usize, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17] {
            let a: Vec<f64> = (0..len).map(|i| (i as f64) + 1.5).collect();
            let b: Vec<f64> = (0..len).map(|i| -0.5 * (i as f64) + 2.0).collect();
            let expected: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
            let got = dot_product(&a, &b);
            assert!((got - expected).abs() <= 1e-12 * expected.abs().max(1.0));
        }
    }

    #[test]
    fn test_solve_2x2_sym_indefinite_and_scaled() {
        let (w1, w2) = solve_2x2_sym(0.0, 3.0, 1.0, -3.0, 5.0);
        assert!((w1 - 2.0).abs() < 1e-14);
        assert!((w2 - (-1.0)).abs() < 1e-14);

        let s = 1e250;
        let (w1, w2) = solve_2x2_sym(0.0, s, 0.5 * s, 2.0 * s, 3.5 * s);
        assert!((w1 - 2.5).abs() < 1e-14);
        assert!((w2 - 2.0).abs() < 1e-14);

        let t = 1e-250;
        let (w1, w2) = solve_2x2_sym(0.0, t, 0.5 * t, 2.0 * t, 3.5 * t);
        assert!((w1 - 2.5).abs() < 1e-14);
        assert!((w2 - 2.0).abs() < 1e-14);

        let (w1, w2) = solve_2x2_sym(2.0, 2.0, 2.0, 1.0, 1.0);
        assert_eq!((w1, w2), (0.0, 0.0));
    }

    #[test]
    fn test_eft_and_dd_residual_cancellation() {
        let (s, e) = two_sum(1e16, 1.0);
        assert_eq!(s + e, 1e16);
        assert_eq!(e, 1.0);

        // Exact power-of-two perturbation: (1 + 2^-34) * (1 - 2^-34) = 1 - 2^-68 exactly.
        let eps = 2.0f64.powi(-34);
        let (p, pe) = two_prod(1.0 + eps, 1.0 - eps);
        assert_eq!(p, 1.0);
        assert_eq!(pe, -2.0f64.powi(-68));

        // 1x1 cancellation test with exact f64 representability: big = 2^52, b = 2^52 + 1.0.
        let mat = SymCscMatrix::from_triplets(1, &[0], &[0], &[1.0]).unwrap();
        let mut r_hi = [0.0];
        let mut r_lo = [0.0];
        let big = (1u64 << 52) as f64;
        compute_residual_dd(&mat, &[big], &[big + 1.0], &mut r_hi, &mut r_lo);
        assert_eq!(r_hi[0] + r_lo[0], 1.0);
    }

    #[test]
    fn test_simd_solve_and_batch_and_workspace_reuse() {
        // Test sizes exercising nelim == 1, nelim == 2, small, and blocked (> TRSV_NB = 64) paths.
        for n in [1usize, 2, 7, 19, 75] {
            let mut l = vec![0.0f64; n * n];
            for j in 0..n {
                l[j * n + j] = 1.0;
                for i in (j + 1)..n {
                    l[j * n + i] = (((i * 7 + j * 13) % 19) as f64 - 9.0) * 0.02;
                }
            }
            let mut d_diag = vec![0.0f64; n];
            let mut d_sub = vec![0.0f64; n];
            let mut pivot_type = vec![1i8; n];
            let mut k = 0;
            while k < n {
                if k + 1 < n && k % 5 == 1 {
                    pivot_type[k] = 2;
                    pivot_type[k + 1] = -2;
                    d_diag[k] = 0.0;
                    d_sub[k] = 2.5;
                    d_diag[k + 1] = -1.25;
                    k += 2;
                } else {
                    pivot_type[k] = 1;
                    d_diag[k] = if k % 2 == 0 {
                        3.0 + 0.1 * k as f64
                    } else {
                        -(2.0 + 0.05 * k as f64)
                    };
                    k += 1;
                }
            }
            let scale: Vec<f64> = (0..n).map(|i| 0.5 + 0.1 * (i % 7) as f64).collect();
            let mat = build_dense_sym_from_ldlt(n, &l, &d_diag, &d_sub, &pivot_type, &scale);
            let (factor, sym) = make_single_front_factor(n, l, d_diag, d_sub, pivot_type, scale);

            let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
            let mut b = vec![0.0f64; n];
            mat.spmv(&x_true, &mut b);

            // Single-RHS solve_in_place
            let mut x1 = b.clone();
            solve_in_place(&factor, &sym, &mut x1);
            let mut ax = vec![0.0; n];
            let a_inf = mat.inf_norm();
            let berr = compute_backward_error(&mat, &x1, &b, &mut ax, a_inf);
            assert!(berr < 1e-13, "n={n}: berr={berr:.3e}");

            // Zero-alloc workspace reuse check
            let mut ws = SolveWorkspace::for_refined(&factor);
            assert!(
                (inf_norm_with_buf(&mat, &mut ws.row_sums) - a_inf).abs() <= 1e-14 * a_inf.max(1.0)
            );
            let y_ptr = ws.y.as_ptr();
            let fb_ptr = ws.front_buf.as_ptr();
            let ax_ptr = ws.ax_buf.as_ptr();
            let r_ptr = ws.r_buf.as_ptr();
            let dx_ptr = ws.dx_buf.as_ptr();
            let rs_ptr = ws.row_sums.as_ptr();

            for _ in 0..3 {
                let mut x_ws = b.clone();
                solve_in_place_ws(&factor, &sym, &mut x_ws, &mut ws);
                for i in 0..n {
                    assert!((x_ws[i] - x1[i]).abs() < 1e-13);
                }
            }

            // max_ir_steps == 0 fast path returns (0, 0.0) immediately without reallocating
            let opts_ir0 = SolverOptions {
                max_ir_steps: 0,
                ..Default::default()
            };
            let mut x_ir0 = vec![0.0; n];
            let (steps0, berr0) =
                solve_with_ir_ws(&mat, &factor, &sym, &b, &mut x_ir0, &opts_ir0, &mut ws);
            assert_eq!(steps0, 0);
            assert_eq!(berr0, 0.0);
            for i in 0..n {
                assert!((x_ir0[i] - x1[i]).abs() < 1e-13);
            }

            // Standard IR with workspace performs 0 reallocations
            let opts_ir2 = SolverOptions {
                max_ir_steps: 2,
                ..Default::default()
            };
            let mut x_ir2 = vec![0.0; n];
            let (_steps2, berr2) =
                solve_with_ir_ws(&mat, &factor, &sym, &b, &mut x_ir2, &opts_ir2, &mut ws);
            assert!(berr2 < 1e-13, "n={n}: berr2={berr2:.3e}");
            assert_eq!(ws.y.as_ptr(), y_ptr);
            assert_eq!(ws.front_buf.as_ptr(), fb_ptr);
            assert_eq!(ws.ax_buf.as_ptr(), ax_ptr);
            assert_eq!(ws.r_buf.as_ptr(), r_ptr);
            assert_eq!(ws.dx_buf.as_ptr(), dx_ptr);
            assert_eq!(ws.row_sums.as_ptr(), rs_ptr);

            // Multi-RHS BLAS-3 batch solve matches single-RHS across nrhs = 1, 3, 4, 9, 16
            if n == 19 || n == 75 {
                let mut bws = SolveWorkspace::for_batch(&factor, 16);
                for nrhs in [1usize, 3, 4, 9, 16] {
                    let mut rhs_batch = vec![0.0f64; n * nrhs];
                    let mut expected_batch = vec![0.0f64; n * nrhs];
                    for r in 0..nrhs {
                        let xt: Vec<f64> = (0..n)
                            .map(|i| ((i * (r + 1)) as f64 * 0.13).cos())
                            .collect();
                        mat.spmv(&xt, &mut rhs_batch[r * n..(r + 1) * n]);
                        expected_batch[r * n..(r + 1) * n].copy_from_slice(&xt);
                    }
                    let mut rhs_copy = rhs_batch.clone();
                    solve_batch_in_place(&factor, &sym, &mut rhs_batch, nrhs);
                    solve_batch_in_place_ws(&factor, &sym, &mut rhs_copy, nrhs, &mut bws);
                    for i in 0..(n * nrhs) {
                        assert!(
                            (rhs_batch[i] - expected_batch[i]).abs() < 1e-11,
                            "n={n}, nrhs={nrhs}, idx={i}: got={}, exp={}",
                            rhs_batch[i],
                            expected_batch[i]
                        );
                        assert!((rhs_copy[i] - rhs_batch[i]).abs() < 1e-13);
                    }
                }
            }
        }
    }

    #[test]
    fn test_dd_gmres_ir_rescues_stalled_factor() {
        // Construct a severely ill-conditioned symmetric indefinite system (cond ~ 1e12,
        // Ruiz scale spanning 1e8) with an f32-quantized factor (simulating mixed-precision
        // or aggressive low-threshold factorization where classical IR stalls/diverges because
        // cond(A) * u_f32 >> 1), and verify DD-GMRES(10)-IR automatically rescues berr < 1e-14.
        let n = 20usize;
        let mut l_exact = vec![0.0f64; n * n];
        for j in 0..n {
            l_exact[j * n + j] = 1.0;
            for i in (j + 1)..n {
                l_exact[j * n + i] = ((i + j) as f64 * 0.21).sin() * 0.25;
            }
        }
        let d_diag: Vec<f64> = (0..n)
            .map(|i| {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                let exp = if i < 2 { -12.0 } else { -((i % 4) as f64) };
                sign * 10.0f64.powf(exp)
            })
            .collect();
        let d_sub = vec![0.0f64; n];
        let pivot_type = vec![1i8; n];
        let scale: Vec<f64> = (0..n)
            .map(|i| 10.0f64.powf(((i % 5) as f64 - 2.0) * 2.0))
            .collect();

        let mat = build_dense_sym_from_ldlt(n, &l_exact, &d_diag, &d_sub, &pivot_type, &scale);

        // Quantize factor to f32 precision + perturb 3 pivots so spectral radius of
        // (I - M^{-1} A) > 1 (classical stationary IR diverges/stalls, while right-preconditioned
        // DD-GMRES(10) captures the 3 outlier modes in a single cycle and rescues to < 1e-14).
        let l_noisy: Vec<f64> = l_exact.iter().map(|&v| (v as f32) as f64).collect();
        let mut d_noisy: Vec<f64> = d_diag.iter().map(|&v| (v as f32) as f64).collect();
        d_noisy[0] *= 0.2;
        d_noisy[1] *= 3.5;
        d_noisy[2] *= -0.3;

        let (noisy_factor, sym) =
            make_single_front_factor(n, l_noisy, d_noisy, d_sub, pivot_type, scale);

        let x_true: Vec<f64> = (0..n).map(|i| (i as f64 + 1.0) * 0.5).collect();
        let mut b = vec![0.0f64; n];
        mat.spmv(&x_true, &mut b);

        // Verify via solve_with_gmres_ir_ws telemetry that GMRES-IR activates and rescues.
        let mut ws = SolveWorkspace::for_refined(&noisy_factor);
        let mut x = vec![0.0f64; n];
        let gmres_opts = GmresIrOptions::default();
        let (_steps, berr, report) =
            solve_with_gmres_ir_ws(&mat, &noisy_factor, &sym, &b, &mut x, &gmres_opts, &mut ws);
        assert!(
            report.gmres_invoked,
            "expected DD-GMRES-IR fallback to activate"
        );
        assert!(
            berr < 1e-14,
            "expected DD-GMRES-IR to rescue berr to < 1e-14, got {berr:.3e}"
        );

        // Also verify automatic fallback directly through public `solve_with_ir`.
        let mut x_pub = vec![0.0f64; n];
        let opts = SolverOptions {
            max_ir_steps: 2,
            ir_tol: 1e-12,
            ..Default::default()
        };
        let (pub_steps, pub_berr) = solve_with_ir(&mat, &noisy_factor, &sym, &b, &mut x_pub, &opts);
        assert!(pub_steps >= 1);
        assert!(
            pub_berr < 1e-14,
            "expected solve_with_ir auto DD-GMRES-IR rescue < 1e-14, got {pub_berr:.3e}"
        );
    }

    #[test]
    fn test_multifrontal_kkt_simd_batch_and_parallel_solve() {
        use super::{solve_batch_in_place_par, solve_in_place_par, solve_with_ir_par};
        use crate::numeric::multifrontal::factor_multifrontal;
        use crate::parallel::dag_pool::DagThreadPool;
        use crate::symbolic::analyze;

        // Build a 12x12 2D grid saddle-point KKT matrix (n = 216, multi-front assembly tree
        // with nelim < front_size, 1x1 and 2x2 pivots, and Ruiz scaling).
        let gx = 12usize;
        let gy = 12usize;
        let np = gx * gy; // 144 primal vars
        let nc = np / 2; // 72 equality constraints
        let n = np + nc;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();

        for y in 0..gy {
            for x in 0..gx {
                let id = y * gx + x;
                rows.push(id);
                cols.push(id);
                vals.push(4.5 + 0.01 * (id as f64));
                if x + 1 < gx {
                    let nb = id + 1;
                    rows.push(nb);
                    cols.push(id);
                    vals.push(-1.0);
                }
                if y + 1 < gy {
                    let nb = id + gx;
                    rows.push(nb);
                    cols.push(id);
                    vals.push(-1.0);
                }
            }
        }
        // Saddle-point constraint block (zero diagonal on dual variables)
        for c in 0..nc {
            let r = np + c;
            let p0 = (2 * c) % np;
            let p1 = (2 * c + 1) % np;
            let p2 = (2 * c + gx) % np;
            rows.push(r);
            cols.push(p0);
            vals.push(1.0);
            rows.push(r);
            cols.push(p1);
            vals.push(-0.5);
            if p2 != p0 && p2 != p1 {
                rows.push(r);
                cols.push(p2);
                vals.push(0.25);
            }
        }

        let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
        let opts = SolverOptions {
            nemin: 4,
            num_threads: 4,
            max_ir_steps: 2,
            ..Default::default()
        };
        let pool = DagThreadPool::new(4);
        let sym = analyze(&mat, &opts).unwrap();
        let factor = factor_multifrontal(&mat, &sym, &opts, &pool).unwrap();
        assert!(factor.fronts.len() > 5, "expected multi-front tree");
        assert!(
            factor.fronts.iter().any(|f| f.front_size > f.nelim),
            "expected fronts with L21 update blocks"
        );

        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.17).sin()).collect();
        let mut b = vec![0.0f64; n];
        mat.spmv(&x_true, &mut b);
        let a_inf = mat.inf_norm();
        let mut ax = vec![0.0f64; n];

        // 1. Single-RHS sequential & parallel solves
        let mut x_seq = b.clone();
        solve_in_place(&factor, &sym, &mut x_seq);
        assert!(compute_backward_error(&mat, &x_seq, &b, &mut ax, a_inf) < 1e-13);

        let mut x_par = b.clone();
        solve_in_place_par(&factor, &sym, &mut x_par, &pool);
        assert!(compute_backward_error(&mat, &x_par, &b, &mut ax, a_inf) < 1e-13);

        // 2. solve_with_ir_par with max_ir_steps == 0 and == 2
        let opts_ir0 = SolverOptions {
            max_ir_steps: 0,
            ..opts.clone()
        };
        let mut x_ir0 = vec![0.0f64; n];
        let (st0, be0) = solve_with_ir_par(&mat, &factor, &sym, &b, &mut x_ir0, &opts_ir0, &pool);
        assert_eq!((st0, be0), (0, 0.0));
        assert!(compute_backward_error(&mat, &x_ir0, &b, &mut ax, a_inf) < 1e-13);

        let mut x_ir2 = vec![0.0f64; n];
        let (_st2, be2) = solve_with_ir_par(&mat, &factor, &sym, &b, &mut x_ir2, &opts, &pool);
        assert!(be2 < 1e-13);

        // 3. Multi-RHS batch sequential & parallel solves (nrhs = 16)
        let nrhs = 16usize;
        let mut rhs_batch = vec![0.0f64; n * nrhs];
        let mut rhs_par = vec![0.0f64; n * nrhs];
        let mut x_batch_true = vec![0.0f64; n * nrhs];
        for r in 0..nrhs {
            for i in 0..n {
                x_batch_true[r * n + i] = ((i + 1) as f64 * 0.07 * (r + 1) as f64).cos();
            }
            mat.spmv(
                &x_batch_true[r * n..(r + 1) * n],
                &mut rhs_batch[r * n..(r + 1) * n],
            );
        }
        rhs_par.copy_from_slice(&rhs_batch);

        solve_batch_in_place(&factor, &sym, &mut rhs_batch, nrhs);
        solve_batch_in_place_par(&factor, &sym, &mut rhs_par, nrhs, &pool);

        for r in 0..nrhs {
            let mut b_col = vec![0.0f64; n];
            mat.spmv(&x_batch_true[r * n..(r + 1) * n], &mut b_col);
            let berr_s = compute_backward_error(
                &mat,
                &rhs_batch[r * n..(r + 1) * n],
                &b_col,
                &mut ax,
                a_inf,
            );
            let berr_p =
                compute_backward_error(&mat, &rhs_par[r * n..(r + 1) * n], &b_col, &mut ax, a_inf);
            assert!(berr_s < 1e-13, "batch seq r={r}: berr={berr_s:.3e}");
            assert!(berr_p < 1e-13, "batch par r={r}: berr={berr_p:.3e}");
        }
    }
}
