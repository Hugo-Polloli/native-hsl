//! Dense partial symmetric indefinite $L D L^T$ frontal factorization with threshold pivoting
//! (1x1 and 2x2 Duff-Reid / Bunch-Kaufman / Rook / APTP pivots) and delayed pivots.
//!
//! Operates on column-major `front_size x front_size` frontal matrices where only the lower
//! triangle (`row >= col`) is read and maintained. Columns `0..n_elim_target` are fully summed
//! and eligible for elimination; columns `n_elim_target..front_size` are contribution-block
//! update columns and are never pivoted into `0..n_elim_target`.
//!
//! Architecture (Gen 2 fused kernel):
//! - **Scale-invariant zero-pivot tolerance & NaN safety:** `eff_tol` scales relative to the
//!   front's finite entry norm (`front_scale`), and all max-abs reductions propagate `f64::NAN`.
//! - **Local decoupled zero-column commit & O(m^2) batch Phase-3 root zero commit:** Eliminates
//!   non-root zero-column delay cascades and cubic root rescanning on singular matrices.
//! - **Optimistic 1x1 SPD/NSD/SQD fast paths (`HybridAuto`):** Zero-allocation stack path for
//!   `n_elim_target == 1`, single-pass AVX-512F fused GEMV + `W` + `L` scaling + `|L| <= 1/u`
//!   check, and zero-swap pure definite / sub-blocked SQD panel factorization with exact rollback.
//! - **2-level row-banded panel blocking (`NB_OUTER = 192..256`, `NB_INNER = 24..32`):** For
//!   large fronts (`front_size >= 512`), accumulates wide BLAS-3 outer panels in a thread-local
//!   reusable `PanelScratch` and flushes via adaptive paired-slab L3-chunked Schur updates.
//! - **KKT delay-burst fast path:** On consecutive delays (`>= 4`), adaptively flushes open panels,
//!   activates a lazy column max-abs/diagonal cache (`rem >= 32`), skips doomed columns in O(1)
//!   via the Necessary-Condition Pruning Theorem (`|d11| + col_max_act < u_thm * col_max_upd`),
//!   and uses zero-swap in-place scanning with smart partner scoring and true APTP rescue.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, Ordering as AtomicOrdering};

use super::gemm_avx512::{
    dispatch_rect_raw, gemm_nt_lower_sub, gemm_nt_lower_sub_par, gemm_nt_rect_sub,
};
use super::{SimdLevel, active_simd_level};
use crate::PivotStrategy;
use crate::parallel::dag_pool::DagThreadPool;

/// Small-front stack-backed micro-factorizer cutoff (`front_size <= SMALL_FAST_MAX`).
/// Fronts up to 32x32 stay 100% L1/stack-resident with zero TLS/FrontState overhead.
pub(crate) const SMALL_FAST_MAX: usize = 32;

/// Zero-allocation summary returned by [`factor_front_small_into`].
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct SmallFrontStats {
    pub nelim: usize,
    pub num_2x2: usize,
    pub num_delayed: usize,
    pub num_zero: usize,
    pub num_static_reg: usize,
    pub pos_eigs: usize,
    pub neg_eigs: usize,
    pub zero_eigs: usize,
}

/// Speculative pivot-sequence hint recorded from the previous IPM iteration for a supernode.
#[derive(Clone, Copy, Debug)]
pub(crate) struct PivotHintRef<'a> {
    /// Local column order (`len == 0` means identity `0..n_elim_target`, else permutation of `0..n_elim_target`).
    pub col_order: &'a [u16],
    /// Expected pivot types (`1`, `2`, `-2`) in elimination order. A zero
    /// ends replay and resumes ordinary pivoting on the remaining columns.
    pub pivot_type: &'a [i8],
}

/// Minimum `m * (active_len + 4)` work to parallelize per-column fused GEMV+scale across bands.
const PAR_COL_WORK_THRESHOLD: usize = 65_536;

/// Small-front panel width for blocked BLAS-3 trailing Schur complement updates.
const PANEL_NB: usize = 64;

/// Inner sub-block width for unpivoted BLAS-3 SPD/NSD/SQD panel factorization.
const SUB_NB_DEFAULT: usize = 16;

/// Minimum `front_size` to enable 2-level row-banded outer/inner panel blocking.
const TWO_LEVEL_MIN_M: usize = 512;

/// Row band height for the shadow outer-panel buffer `p_buf` (exact multiple of `MC = 128`).
const PBUF_BAND_ROWS: usize = 256;

/// Padded column stride within each row band (`256 + 8` doubles = +64B to kill 4KB aliasing).
const PBUF_BAND_LD: usize = PBUF_BAND_ROWS + 8;

/// Minimum trailing Schur dimension `m` to dispatch parallel updates via `DagThreadPool`.
const PARALLEL_M_THRESHOLD: usize = 256;

/// Minimum panel width `k` to dispatch parallel updates via `DagThreadPool`.
const PARALLEL_K_THRESHOLD: usize = 24;

/// Maximum column slab width for adaptive paired-slab parallel trailing Schur updates (`2 * nc_slab = 192`).
const MAX_SLAB_WIDTH: usize = 192;

/// Row chunk height inside each slab when `k > 128` so `C` tiles remain hot in L3 cache.
const L3_M_CHUNK: usize = 1024;

/// Maximum rook search hops per pivot search step.
const ROOK_MAX_STEPS: usize = 16;

/// Consecutive delay threshold to trigger adaptive panel flush and lazy KKT cache activation.
const KKT_FLUSH_ON_DELAYS: usize = 4;

/// Minimum open panel width for an early adaptive flush on a delay burst.
const KKT_MIN_FLUSH_PANEL: usize = 4;

/// Minimum remaining active columns required to activate the lazy KKT column max-abs cache.
const KKT_LAZY_CACHE_MIN_REM: usize = 32;

/// Representation of a single 1x1 or 2x2 diagonal block of $D$.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PivotBlock {
    OneByOne(f64),
    TwoByTwo { d11: f64, d21: f64, d22: f64 },
}

/// Output metadata from [`factor_front_partial`].
#[derive(Clone, Debug)]
pub struct FrontFactorResult {
    /// Actual number of eliminated columns (`<= n_elim_target`; equals `n_elim_target` when `is_root`).
    pub nelim: usize,
    /// Local row/column permutation (`len == front_size`): `local_perm[new_pos] = original_local_pos`.
    /// Update indices `n_elim_target..front_size` are never moved (`local_perm[i] == i`).
    pub local_perm: Vec<usize>,
    /// Diagonal entries of $D$ (`len == nelim`).
    pub d_diag: Vec<f64>,
    /// Subdiagonal entry $D_{k+1, k}$ when `pivot_type[k] == 2`, else `0.0` (`len == nelim`).
    pub d_sub: Vec<f64>,
    /// Pivot descriptors (`len == nelim`):
    /// `1` = 1x1 pivot, `2` = first column of 2x2 pivot, `-2` = second column of 2x2 pivot,
    /// `0` = exact zero pivot.
    pub pivot_type: Vec<i8>,
    /// Number of 2x2 pivots accepted.
    pub num_2x2: usize,
    /// Number of delayed columns (`n_elim_target - nelim`).
    pub num_delayed: usize,
    /// Number of exact zero pivots encountered (when `static_reg == 0.0`).
    pub num_zero: usize,
    /// Number of statically regularized pivots (when `static_reg > 0.0`).
    pub num_static_reg: usize,
    /// Exact count of positive eigenvalues in $D$.
    pub pos_eigs: usize,
    /// Exact count of negative eigenvalues in $D$.
    pub neg_eigs: usize,
    /// Exact count of zero eigenvalues in $D$.
    pub zero_eigs: usize,
}

/// Wrapper for a `*mut f64` pointer shared across disjoint parallel tiles.
///
/// # Safety invariant
/// Callers must guarantee that concurrent tasks access strictly disjoint memory ranges.
#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f64);

impl SyncMutPtr {
    #[inline(always)]
    fn as_ptr(self) -> *mut f64 {
        self.0
    }
}

// SAFETY: Only used by parallel Schur / band helpers where each parallel task writes strictly
// disjoint column slabs or row bands.
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

/// Wrapper for a `*const f64` pointer shared across parallel read-only tasks.
#[derive(Clone, Copy)]
struct SyncConstPtr(*const f64);

impl SyncConstPtr {
    #[inline(always)]
    fn as_ptr(self) -> *const f64 {
        self.0
    }
}

// SAFETY: Only used for immutable shared slices across parallel tasks.
unsafe impl Send for SyncConstPtr {}
unsafe impl Sync for SyncConstPtr {}

#[inline]
fn resolve_nb_outer(front_size: usize) -> usize {
    if front_size < TWO_LEVEL_MIN_M {
        PANEL_NB
    } else if front_size >= 4096 {
        384
    } else {
        192
    }
}

#[inline]
fn resolve_nb_inner(_front_size: usize) -> usize {
    32
}

/// Computes a non-aliasing padded leading dimension `>= ld` for large fronts
/// (not a multiple of 256/512 doubles = 2KB/4KB).
#[inline]
fn padded_ld(ld: usize) -> usize {
    if ld < TWO_LEVEL_MIN_M {
        return ld;
    }
    let mut p = ld.next_multiple_of(8);
    if p % 512 == 0 {
        p += 24;
    } else if p % 256 == 0 {
        p += 16;
    }
    p
}

// ============================================================================
// Reusable Thread-Local Scratch Buffers (Panic-Safe Take/Return)
// ============================================================================

#[derive(Default)]
struct PanelScratch {
    w_buf: Vec<f64>,
    l_inner: Vec<f64>,
    p_buf: Vec<f64>,
    col_k: Vec<f64>,
    col_r: Vec<f64>,
    col_s: Vec<f64>,
}

impl PanelScratch {
    #[inline]
    fn ensure_w(&mut self, len: usize) {
        if self.w_buf.len() < len {
            self.w_buf.resize(len, 0.0);
        }
    }

    #[inline]
    fn ensure_col_k(&mut self, ld: usize) {
        if self.col_k.len() < ld {
            self.col_k.resize(ld, 0.0);
        }
    }

    #[inline]
    fn ensure_partner_cols(&mut self, ld: usize) {
        if self.col_r.len() < ld {
            self.col_r.resize(ld, 0.0);
        }
        if self.col_s.len() < ld {
            self.col_s.resize(ld, 0.0);
        }
    }

    #[inline]
    fn ensure_two_level(&mut self, w_ld: usize, l_inner_cols: usize, p_len: usize) {
        let l_len = w_ld * l_inner_cols;
        if self.l_inner.len() < l_len {
            self.l_inner.resize(l_len, 0.0);
        }
        if self.p_buf.len() < p_len {
            self.p_buf.resize(p_len, 0.0);
        }
    }
}

thread_local! {
    static PANEL_SCRATCH: RefCell<PanelScratch> = RefCell::new(PanelScratch::default());
}

fn take_scratch() -> PanelScratch {
    PANEL_SCRATCH
        .try_with(|cell| {
            cell.try_borrow_mut()
                .map(|mut guard| std::mem::take(&mut *guard))
                .unwrap_or_default()
        })
        .unwrap_or_default()
}

fn return_scratch(scratch: PanelScratch) {
    let _ = PANEL_SCRATCH.try_with(|cell| {
        if let Ok(mut guard) = cell.try_borrow_mut() {
            if scratch.w_buf.capacity() >= guard.w_buf.capacity() {
                *guard = scratch;
            }
        }
    });
}

struct ScratchGuard(PanelScratch);

impl ScratchGuard {
    #[inline]
    fn take() -> Self {
        Self(take_scratch())
    }

    #[inline]
    fn into_inner(mut self) -> PanelScratch {
        std::mem::take(&mut self.0)
    }
}

impl Drop for ScratchGuard {
    fn drop(&mut self) {
        let s = std::mem::take(&mut self.0);
        if s.w_buf.capacity() > 0 || s.p_buf.capacity() > 0 || s.col_k.capacity() > 0 {
            return_scratch(s);
        }
    }
}

// ============================================================================
// Symmetric Lower-Triangle Swap
// ============================================================================

/// Symmetric row/column swap of indices `i` and `j` on a column-major `ld x ld` matrix
/// storing only its lower triangle (`row >= col`).
///
/// Updates:
/// - Rows `i` and `j` in all preceding columns `0..min(i, j)` (including already-computed $L$ columns)
/// - Diagonal entries `(i, i)` and `(j, j)`
/// - Intermediate cross-entries `(k, i)` and `(j, k)` for `min(i, j) < k < max(i, j)`
/// - Trailing rows `max(i, j) + 1 .. ld` in columns `i` and `j`
///
/// Entry `(max(i, j), min(i, j))` is invariant under symmetric swap and left unchanged.
pub fn swap_sym_lower(front: &mut [f64], ld: usize, i: usize, j: usize) {
    if i == j {
        return;
    }
    let (a, b) = if i < j { (i, j) } else { (j, i) };
    debug_assert!(b < ld);
    debug_assert!(front.len() >= ld * ld);

    // 1. Columns c < a: swap rows a and b in column c.
    for c in 0..a {
        let base = c * ld;
        front.swap(base + a, base + b);
    }

    // 2. Diagonal entries (a, a) and (b, b).
    front.swap(a * ld + a, b * ld + b);

    // 3. Entry (b, a) maps to (a, b) = (b, a) by symmetry -> unchanged.

    // 4. Intermediate indices k in (a + 1)..b: swap (k, a) and (b, k).
    let col_a = a * ld;
    for k in (a + 1)..b {
        front.swap(col_a + k, k * ld + b);
    }

    // 5. Trailing rows r in (b + 1)..ld: contiguous slice swap between col a and col b.
    let tail_start = b + 1;
    if tail_start < ld {
        let (left, right) = front.split_at_mut(b * ld);
        let col_a_tail = &mut left[col_a + tail_start..col_a + ld];
        let col_b_tail = &mut right[tail_start..ld];
        col_a_tail.swap_with_slice(col_b_tail);
    }
}

/// Symmetrically swaps `i` and `j` in `front`, swaps rows `i` and `j` in the active panel's
/// `w_buf` (`0..panel_len`, stride `w_ld`), and updates `local_perm`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn swap_sym_lower_and_w(
    front: &mut [f64],
    w_buf: &mut [f64],
    ld: usize,
    w_ld: usize,
    panel_len: usize,
    local_perm: &mut [usize],
    i: usize,
    j: usize,
) {
    if i == j {
        return;
    }
    swap_sym_lower(front, ld, i, j);
    for col in 0..panel_len {
        let base = col * w_ld;
        w_buf.swap(base + i, base + j);
    }
    local_perm.swap(i, j);
}

// ============================================================================
// Pure AVX-512F+FMA / AVX2+FMA / Scalar Panel Microkernels
// ============================================================================

/// NaN/Inf-propagating maximum of two non-negative magnitudes.
#[inline]
fn max_propagate_nan(a: f64, b: f64) -> f64 {
    if !a.is_finite() || !b.is_finite() {
        f64::NAN
    } else if a >= b {
        a
    } else {
        b
    }
}

/// NaN/Inf-safe SIMD max-abs over a contiguous slice.
/// Returns `f64::NAN` if any entry is non-finite (`NaN` or `+-Inf`).
#[inline]
fn max_abs_slice(level: SimdLevel, s: &[f64]) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 && s.len() >= 8 {
        return unsafe { max_abs_slice_avx512(s) };
    }
    let _ = level;
    let mut m = 0.0f64;
    for &x in s {
        let v = x.abs();
        if !v.is_finite() {
            return f64::NAN;
        }
        if v > m {
            m = v;
        }
    }
    m
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn max_abs_slice_avx512(s: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    unsafe {
        let ptr = s.as_ptr();
        let len = s.len();
        let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
        let v_inf = _mm512_set1_pd(f64::INFINITY);
        let mut vmax0 = _mm512_setzero_pd();
        let mut vmax1 = _mm512_setzero_pd();
        let mut bad_mask: __mmask8 = 0;

        let mut i = 0usize;
        while i + 16 <= len {
            let v0 = _mm512_loadu_pd(ptr.add(i));
            let v1 = _mm512_loadu_pd(ptr.add(i + 8));
            let a0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v0), abs_mask));
            let a1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v1), abs_mask));
            bad_mask |= _mm512_cmp_pd_mask(a0, v_inf, _CMP_NLT_UQ);
            bad_mask |= _mm512_cmp_pd_mask(a1, v_inf, _CMP_NLT_UQ);
            vmax0 = _mm512_max_pd(vmax0, a0);
            vmax1 = _mm512_max_pd(vmax1, a1);
            i += 16;
        }
        while i + 8 <= len {
            let v0 = _mm512_loadu_pd(ptr.add(i));
            let a0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v0), abs_mask));
            bad_mask |= _mm512_cmp_pd_mask(a0, v_inf, _CMP_NLT_UQ);
            vmax0 = _mm512_max_pd(vmax0, a0);
            i += 8;
        }
        if bad_mask != 0 {
            return f64::NAN;
        }

        let vmax = _mm512_max_pd(vmax0, vmax1);
        let mut buf = [0.0f64; 8];
        _mm512_storeu_pd(buf.as_mut_ptr(), vmax);
        let mut m = buf[0]
            .max(buf[1])
            .max(buf[2])
            .max(buf[3])
            .max(buf[4])
            .max(buf[5])
            .max(buf[6])
            .max(buf[7]);

        while i < len {
            let v = (*ptr.add(i)).abs();
            if !v.is_finite() {
                return f64::NAN;
            }
            if v > m {
                m = v;
            }
            i += 1;
        }
        m
    }
}

/// Computes the maximum finite `|s[i]|` over a slice, ignoring `NaN` and `+-Inf`.
/// Used solely to establish `front_scale` for relative zero-pivot tolerances so a single
/// non-finite entry in one column never poisons the tolerance for valid columns.
#[inline]
fn max_abs_finite_slice(level: SimdLevel, s: &[f64]) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 && s.len() >= 8 {
        return unsafe { max_abs_finite_slice_avx512(s) };
    }
    let _ = level;
    let mut m = 0.0f64;
    for &x in s {
        let v = x.abs();
        if v.is_finite() && v > m {
            m = v;
        }
    }
    m
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn max_abs_finite_slice_avx512(s: &[f64]) -> f64 {
    use std::arch::x86_64::*;
    unsafe {
        let ptr = s.as_ptr();
        let len = s.len();
        let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
        let v_inf = _mm512_set1_pd(f64::INFINITY);
        let mut vmax0 = _mm512_setzero_pd();
        let mut vmax1 = _mm512_setzero_pd();

        let mut i = 0usize;
        while i + 16 <= len {
            let v0 = _mm512_loadu_pd(ptr.add(i));
            let v1 = _mm512_loadu_pd(ptr.add(i + 8));
            let a0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v0), abs_mask));
            let a1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v1), abs_mask));
            let fin0 = _mm512_cmp_pd_mask(a0, v_inf, _CMP_LT_OQ);
            let fin1 = _mm512_cmp_pd_mask(a1, v_inf, _CMP_LT_OQ);
            vmax0 = _mm512_mask_max_pd(vmax0, fin0, vmax0, a0);
            vmax1 = _mm512_mask_max_pd(vmax1, fin1, vmax1, a1);
            i += 16;
        }
        while i + 8 <= len {
            let v0 = _mm512_loadu_pd(ptr.add(i));
            let a0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v0), abs_mask));
            let fin0 = _mm512_cmp_pd_mask(a0, v_inf, _CMP_LT_OQ);
            vmax0 = _mm512_mask_max_pd(vmax0, fin0, vmax0, a0);
            i += 8;
        }

        let vmax = _mm512_max_pd(vmax0, vmax1);
        let mut buf = [0.0f64; 8];
        _mm512_storeu_pd(buf.as_mut_ptr(), vmax);
        let mut m = buf[0]
            .max(buf[1])
            .max(buf[2])
            .max(buf[3])
            .max(buf[4])
            .max(buf[5])
            .max(buf[6])
            .max(buf[7]);

        while i < len {
            let v = (*ptr.add(i)).abs();
            if v.is_finite() && v > m {
                m = v;
            }
            i += 1;
        }
        m
    }
}

thread_local! {
    static SCALE_SCRATCH: RefCell<Vec<f64>> = const { RefCell::new(Vec::new()) };
}

#[inline]
fn nested_should_par(pool: &DagThreadPool, is_nested: bool, dim: usize, always_dim: usize) -> bool {
    if pool.num_threads() <= 1 {
        return false;
    }
    if !is_nested {
        true
    } else {
        dim >= always_dim || pool.has_idle_workers()
    }
}

/// Scale-invariant active-set barrier-bomb guard over `[front_min, front_max]` and `med_scale`:
/// - For normal fronts (`front_max <= front_min * 1e8`), returns `med_scale` (exact 1.0.0
///   `front_max.min(median * 1e4)` behavior, preserving `cvxqp3`/`ncvxqp3` pivot accuracy).
/// - For extreme mixed-scale fronts spanning `> 1e8` dynamic range (e.g., unscaled IPOPT KKT
///   fronts mixing `Sigma = 1e10..1e16` barrier diagonals with `O(1)` constraint rows), caps
///   the scale at `front_min * 1e4` so extreme barrier entries cannot inflate `eff_tol` and
///   annihilate healthy `O(1)` or `-1e-8` regularized pivots while remaining 100% scale-invariant.
#[inline]
fn apply_barrier_scale_guard(front_min: f64, front_max: f64, med_scale: f64) -> f64 {
    if front_max <= 0.0 || !front_min.is_finite() {
        return 0.0;
    }
    let bomb_thresh = front_min * 1e8;
    if bomb_thresh.is_finite() && front_max > bomb_thresh {
        let cap = front_min * 1e4;
        if cap.is_finite() && cap > 0.0 {
            return med_scale.min(cap);
        }
    }
    med_scale
}

#[inline]
fn finish_scale_from_norms(norms: &mut [f64]) -> f64 {
    let mut len = 0usize;
    let mut front_max = 0.0f64;
    let mut front_min = f64::INFINITY;
    for i in 0..norms.len() {
        let v = norms[i];
        if v > 0.0 && v.is_finite() {
            norms[len] = v;
            len += 1;
            if v > front_max {
                front_max = v;
            }
            if v < front_min {
                front_min = v;
            }
        }
    }
    if len == 0 {
        return 0.0;
    }
    let med_scale = if len <= 2 || front_max <= front_min * 1e4 {
        front_max
    } else {
        let active = &mut norms[..len];
        let idx = len / 2;
        let (_, median_ref, _) = active.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
        let cap = *median_ref * 1e4;
        if cap.is_finite() && cap > 0.0 {
            front_max.min(cap)
        } else {
            front_max
        }
    };
    apply_barrier_scale_guard(front_min, front_max, med_scale)
}

/// Fast zero-dispatch front scale for small fronts (`ld <= SMALL_FAST_MAX`), bit-exact with
/// [`compute_front_scale`].
#[inline]
fn compute_front_scale_small(front: &[f64], ld: usize, n_elim_target: usize) -> f64 {
    if n_elim_target == 0 || ld == 0 {
        return 0.0;
    }
    let mut stack_norms = [0.0f64; SMALL_FAST_MAX];
    let mut len = 0usize;
    let mut front_max = 0.0f64;
    let mut front_min = f64::INFINITY;
    for c in 0..n_elim_target {
        let base = c * ld;
        let mut cm = 0.0f64;
        for &x in &front[base + c..base + ld] {
            let v = x.abs();
            if v > cm && v.is_finite() {
                cm = v;
            }
        }
        if cm > 0.0 && cm.is_finite() {
            stack_norms[len] = cm;
            len += 1;
            if cm > front_max {
                front_max = cm;
            }
            if cm < front_min {
                front_min = cm;
            }
        }
    }
    if len == 0 {
        return 0.0;
    }
    let med_scale = if len <= 2 || front_max <= front_min * 1e4 {
        front_max
    } else {
        let active = &mut stack_norms[..len];
        let idx = len / 2;
        let (_, median_ref, _) = active.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
        let cap = *median_ref * 1e4;
        if cap.is_finite() && cap > 0.0 {
            front_max.min(cap)
        } else {
            front_max
        }
    };
    apply_barrier_scale_guard(front_min, front_max, med_scale)
}

/// Computes the reference front scale across the positive finite column infinity norms of
/// elimination columns `0..n_elim_target` (`row in c..ld`): `front_max.min(median * 1e4)` on
/// normal fronts, additionally guarded by `front_min * 1e4` when `front_max > front_min * 1e8`.
fn compute_front_scale(
    front: &[f64],
    ld: usize,
    n_elim_target: usize,
    level: SimdLevel,
    pool: Option<&DagThreadPool>,
    is_nested: bool,
) -> f64 {
    if n_elim_target == 0 || ld == 0 {
        return 0.0;
    }

    if n_elim_target == 1 {
        let cm = max_abs_finite_slice(level, &front[..ld]);
        return if cm > 0.0 && cm.is_finite() { cm } else { 0.0 };
    }

    let want_par = pool.is_some_and(|p| {
        n_elim_target >= 64
            && n_elim_target.saturating_mul(ld) >= 131_072
            && nested_should_par(p, is_nested, ld, 1024)
    });

    if n_elim_target <= 256 && !want_par {
        let mut stack_norms = [0.0f64; 256];
        let mut len = 0usize;
        let mut front_max = 0.0f64;
        let mut front_min = f64::INFINITY;
        for c in 0..n_elim_target {
            let cm = max_abs_finite_slice(level, &front[c * ld + c..c * ld + ld]);
            if cm > 0.0 && cm.is_finite() {
                stack_norms[len] = cm;
                len += 1;
                if cm > front_max {
                    front_max = cm;
                }
                if cm < front_min {
                    front_min = cm;
                }
            }
        }
        if len == 0 {
            return 0.0;
        }
        let med_scale = if len <= 2 || front_max <= front_min * 1e4 {
            front_max
        } else {
            let active = &mut stack_norms[..len];
            let idx = len / 2;
            let (_, median_ref, _) = active.select_nth_unstable_by(idx, |a, b| a.total_cmp(b));
            let cap = *median_ref * 1e4;
            if cap.is_finite() && cap > 0.0 {
                front_max.min(cap)
            } else {
                front_max
            }
        };
        return apply_barrier_scale_guard(front_min, front_max, med_scale);
    }

    let compute_into = |norms: &mut [f64]| -> f64 {
        if let Some(pool) = pool
            && want_par
        {
            let n_tasks = (pool.num_threads() * 2).min(n_elim_target / 16).max(2);
            let chunk = n_elim_target.div_ceil(n_tasks);
            let norms_ptr = SyncMutPtr(norms.as_mut_ptr());

            pool.parallel_for_nested(n_tasks, |t| {
                let c0 = t * chunk;
                let c1 = (c0 + chunk).min(n_elim_target);
                for c in c0..c1 {
                    let cm = max_abs_finite_slice(level, &front[c * ld + c..c * ld + ld]);
                    // SAFETY: Each task `t` owns disjoint indices `c0..c1`.
                    unsafe {
                        *norms_ptr.as_ptr().add(c) = cm;
                    }
                }
            });
            finish_scale_from_norms(norms)
        } else {
            for c in 0..n_elim_target {
                norms[c] = max_abs_finite_slice(level, &front[c * ld + c..c * ld + ld]);
            }
            finish_scale_from_norms(norms)
        }
    };

    SCALE_SCRATCH
        .try_with(|cell| {
            if let Ok(mut guard) = cell.try_borrow_mut() {
                if guard.len() < n_elim_target {
                    guard.resize(n_elim_target, 0.0);
                }
                Some(compute_into(&mut guard[..n_elim_target]))
            } else {
                None
            }
        })
        .ok()
        .flatten()
        .unwrap_or_else(|| {
            let mut fallback = vec![0.0f64; n_elim_target];
            compute_into(&mut fallback)
        })
}

/// Maximum absolute value in `col[k..ld]` excluding index `excl`.
/// Propagates `f64::NAN` if any inspected entry is non-finite (`NaN` or `+-Inf`).
#[inline]
fn max_abs_excluding_level(level: SimdLevel, col: &[f64], k: usize, ld: usize, excl: usize) -> f64 {
    let m1 = if excl > k {
        max_abs_slice(level, &col[k..excl])
    } else {
        0.0
    };
    if !m1.is_finite() {
        return f64::NAN;
    }
    let m2 = if excl + 1 < ld {
        max_abs_slice(level, &col[(excl + 1)..ld])
    } else {
        0.0
    };
    max_propagate_nan(m1, m2)
}

/// Maximum absolute value in `col[k..ld]` excluding index `excl` (NaN/Inf-propagating).
#[inline]
#[allow(dead_code)]
fn max_abs_excluding(col: &[f64], k: usize, ld: usize, excl: usize) -> f64 {
    max_abs_excluding_level(active_simd_level(), col, k, ld, excl)
}

/// Maximum absolute value in `col[k..ld]` excluding indices `excl1` and `excl2`.
/// Propagates `f64::NAN` if any inspected entry is non-finite (`NaN` or `+-Inf`).
#[inline]
fn max_abs_excluding_two_level(
    level: SimdLevel,
    col: &[f64],
    k: usize,
    ld: usize,
    excl1: usize,
    excl2: usize,
) -> f64 {
    let (lo, hi) = if excl1 < excl2 {
        (excl1, excl2)
    } else {
        (excl2, excl1)
    };
    let m1 = if lo > k {
        max_abs_slice(level, &col[k..lo])
    } else {
        0.0
    };
    if !m1.is_finite() {
        return f64::NAN;
    }
    let m2 = if hi > lo + 1 {
        max_abs_slice(level, &col[(lo + 1)..hi])
    } else {
        0.0
    };
    if !m2.is_finite() {
        return f64::NAN;
    }
    let m3 = if hi + 1 < ld {
        max_abs_slice(level, &col[(hi + 1)..ld])
    } else {
        0.0
    };
    max_propagate_nan(max_propagate_nan(m1, m2), m3)
}

/// Maximum absolute value in `col[k..ld]` excluding `excl1` and `excl2` (NaN/Inf-propagating).
#[inline]
#[allow(dead_code)]
fn max_abs_excluding_two(col: &[f64], k: usize, ld: usize, excl1: usize, excl2: usize) -> f64 {
    max_abs_excluding_two_level(active_simd_level(), col, k, ld, excl1, excl2)
}

/// Subtracts `sum_{j in j_start..j_end} L[row_start.., l_col_base + (j - j_start)] * W[col_c, j]`
/// from `out`, fusing up to 8 columns per pass over `out` on AVX-512F.
#[inline]
#[allow(clippy::too_many_arguments)]
fn sub_multi_cols(
    level: SimdLevel,
    out: &mut [f64],
    l_mat: &[f64],
    l_ld: usize,
    l_col_start: usize,
    w_buf: &[f64],
    w_ld: usize,
    j_start: usize,
    j_end: usize,
    row_start: usize,
    col_c: usize,
) {
    let len = out.len();
    if len == 0 || j_start >= j_end {
        return;
    }

    let l_ptr = l_mat.as_ptr();
    let out_ptr = out.as_mut_ptr();

    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 {
        let mut ptrs = [std::ptr::null::<f64>(); 8];
        let mut vals = [0.0f64; 8];
        let mut cnt = 0usize;

        for j in j_start..j_end {
            let w = w_buf[j * w_ld + col_c];
            if w != 0.0 {
                let l_col = l_col_start + (j - j_start);
                ptrs[cnt] = unsafe { l_ptr.add(l_col * l_ld + row_start) };
                vals[cnt] = w;
                cnt += 1;
                if cnt == 8 {
                    unsafe { axpy8_avx512(len, out_ptr, ptrs, vals) };
                    cnt = 0;
                }
            }
        }
        if cnt >= 4 {
            unsafe {
                axpy4_avx512(
                    len,
                    out_ptr,
                    [ptrs[0], ptrs[1], ptrs[2], ptrs[3]],
                    [vals[0], vals[1], vals[2], vals[3]],
                );
            }
            if cnt > 4 {
                unsafe { axpy_n_avx512(cnt - 4, len, out_ptr, &ptrs[4..cnt], &vals[4..cnt]) };
            }
        } else if cnt > 0 {
            unsafe { axpy_n_avx512(cnt, len, out_ptr, &ptrs[..cnt], &vals[..cnt]) };
        }
        return;
    }

    let mut ptrs = [std::ptr::null::<f64>(); 4];
    let mut vals = [0.0f64; 4];
    let mut cnt = 0usize;

    for j in j_start..j_end {
        let w = w_buf[j * w_ld + col_c];
        if w != 0.0 {
            let l_col = l_col_start + (j - j_start);
            ptrs[cnt] = unsafe { l_ptr.add(l_col * l_ld + row_start) };
            vals[cnt] = w;
            cnt += 1;
            if cnt == 4 {
                dispatch_axpy4(level, len, out_ptr, ptrs, vals);
                cnt = 0;
            }
        }
    }

    if cnt > 0 {
        dispatch_axpy_n(level, cnt, len, out_ptr, &ptrs[..cnt], &vals[..cnt]);
    }
}

#[inline]
fn dispatch_axpy4(
    level: SimdLevel,
    len: usize,
    out: *mut f64,
    ptrs: [*const f64; 4],
    vals: [f64; 4],
) {
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { axpy4_avx512(len, out, ptrs, vals) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { axpy4_avx2(len, out, ptrs, vals) },
        _ => unsafe { axpy4_scalar(len, out, ptrs, vals) },
    }
}

#[inline]
fn dispatch_axpy_n(
    level: SimdLevel,
    cnt: usize,
    len: usize,
    out: *mut f64,
    ptrs: &[*const f64],
    vals: &[f64],
) {
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { axpy_n_avx512(cnt, len, out, ptrs, vals) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { axpy_n_avx2(cnt, len, out, ptrs, vals) },
        _ => unsafe { axpy_n_scalar(cnt, len, out, ptrs, vals) },
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn axpy8_avx512(len: usize, out: *mut f64, ptrs: [*const f64; 8], vals: [f64; 8]) {
    use std::arch::x86_64::*;
    unsafe {
        let p0 = ptrs[0];
        let p1 = ptrs[1];
        let p2 = ptrs[2];
        let p3 = ptrs[3];
        let p4 = ptrs[4];
        let p5 = ptrs[5];
        let p6 = ptrs[6];
        let p7 = ptrs[7];
        let w0 = _mm512_set1_pd(vals[0]);
        let w1 = _mm512_set1_pd(vals[1]);
        let w2 = _mm512_set1_pd(vals[2]);
        let w3 = _mm512_set1_pd(vals[3]);
        let w4 = _mm512_set1_pd(vals[4]);
        let w5 = _mm512_set1_pd(vals[5]);
        let w6 = _mm512_set1_pd(vals[6]);
        let w7 = _mm512_set1_pd(vals[7]);

        let mut i = 0usize;
        while i + 16 <= len {
            let mut y0 = _mm512_loadu_pd(out.add(i));
            let mut y1 = _mm512_loadu_pd(out.add(i + 8));

            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i)), w0, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i + 8)), w0, y1);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i)), w1, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i + 8)), w1, y1);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i)), w2, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i + 8)), w2, y1);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p3.add(i)), w3, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p3.add(i + 8)), w3, y1);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p4.add(i)), w4, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p4.add(i + 8)), w4, y1);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p5.add(i)), w5, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p5.add(i + 8)), w5, y1);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p6.add(i)), w6, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p6.add(i + 8)), w6, y1);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p7.add(i)), w7, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p7.add(i + 8)), w7, y1);

            _mm512_storeu_pd(out.add(i), y0);
            _mm512_storeu_pd(out.add(i + 8), y1);
            i += 16;
        }
        while i + 8 <= len {
            let mut y0 = _mm512_loadu_pd(out.add(i));
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i)), w0, y0);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i)), w1, y0);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i)), w2, y0);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p3.add(i)), w3, y0);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p4.add(i)), w4, y0);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p5.add(i)), w5, y0);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p6.add(i)), w6, y0);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p7.add(i)), w7, y0);
            _mm512_storeu_pd(out.add(i), y0);
            i += 8;
        }
        while i < len {
            let mut v = *out.add(i);
            v = (-*p0.add(i)).mul_add(vals[0], v);
            v = (-*p1.add(i)).mul_add(vals[1], v);
            v = (-*p2.add(i)).mul_add(vals[2], v);
            v = (-*p3.add(i)).mul_add(vals[3], v);
            v = (-*p4.add(i)).mul_add(vals[4], v);
            v = (-*p5.add(i)).mul_add(vals[5], v);
            v = (-*p6.add(i)).mul_add(vals[6], v);
            v = (-*p7.add(i)).mul_add(vals[7], v);
            *out.add(i) = v;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn axpy4_avx512(len: usize, out: *mut f64, ptrs: [*const f64; 4], vals: [f64; 4]) {
    use std::arch::x86_64::*;
    unsafe {
        let p0 = ptrs[0];
        let p1 = ptrs[1];
        let p2 = ptrs[2];
        let p3 = ptrs[3];
        let w0 = _mm512_set1_pd(vals[0]);
        let w1 = _mm512_set1_pd(vals[1]);
        let w2 = _mm512_set1_pd(vals[2]);
        let w3 = _mm512_set1_pd(vals[3]);

        let mut i = 0usize;
        while i + 16 <= len {
            let mut y0 = _mm512_loadu_pd(out.add(i));
            let mut y1 = _mm512_loadu_pd(out.add(i + 8));

            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i)), w0, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i + 8)), w0, y1);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i)), w1, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i + 8)), w1, y1);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i)), w2, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i + 8)), w2, y1);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p3.add(i)), w3, y0);
            y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p3.add(i + 8)), w3, y1);

            _mm512_storeu_pd(out.add(i), y0);
            _mm512_storeu_pd(out.add(i + 8), y1);
            i += 16;
        }
        while i + 8 <= len {
            let mut y0 = _mm512_loadu_pd(out.add(i));
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i)), w0, y0);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i)), w1, y0);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i)), w2, y0);
            y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p3.add(i)), w3, y0);
            _mm512_storeu_pd(out.add(i), y0);
            i += 8;
        }
        while i < len {
            let mut v = *out.add(i);
            v = (-*p0.add(i)).mul_add(vals[0], v);
            v = (-*p1.add(i)).mul_add(vals[1], v);
            v = (-*p2.add(i)).mul_add(vals[2], v);
            v = (-*p3.add(i)).mul_add(vals[3], v);
            *out.add(i) = v;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn axpy_n_avx512(cnt: usize, len: usize, out: *mut f64, ptrs: &[*const f64], vals: &[f64]) {
    use std::arch::x86_64::*;
    unsafe {
        match cnt {
            1 => {
                let p0 = ptrs[0];
                let w0 = _mm512_set1_pd(vals[0]);
                let mut i = 0usize;
                while i + 16 <= len {
                    let y0 = _mm512_fnmadd_pd(
                        _mm512_loadu_pd(p0.add(i)),
                        w0,
                        _mm512_loadu_pd(out.add(i)),
                    );
                    let y1 = _mm512_fnmadd_pd(
                        _mm512_loadu_pd(p0.add(i + 8)),
                        w0,
                        _mm512_loadu_pd(out.add(i + 8)),
                    );
                    _mm512_storeu_pd(out.add(i), y0);
                    _mm512_storeu_pd(out.add(i + 8), y1);
                    i += 16;
                }
                while i + 8 <= len {
                    let y0 = _mm512_fnmadd_pd(
                        _mm512_loadu_pd(p0.add(i)),
                        w0,
                        _mm512_loadu_pd(out.add(i)),
                    );
                    _mm512_storeu_pd(out.add(i), y0);
                    i += 8;
                }
                let s0 = vals[0];
                while i < len {
                    *out.add(i) = (-*p0.add(i)).mul_add(s0, *out.add(i));
                    i += 1;
                }
            }
            2 => {
                let p0 = ptrs[0];
                let p1 = ptrs[1];
                let w0 = _mm512_set1_pd(vals[0]);
                let w1 = _mm512_set1_pd(vals[1]);
                let mut i = 0usize;
                while i + 16 <= len {
                    let mut y0 = _mm512_loadu_pd(out.add(i));
                    let mut y1 = _mm512_loadu_pd(out.add(i + 8));
                    y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i)), w0, y0);
                    y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i + 8)), w0, y1);
                    y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i)), w1, y0);
                    y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i + 8)), w1, y1);
                    _mm512_storeu_pd(out.add(i), y0);
                    _mm512_storeu_pd(out.add(i + 8), y1);
                    i += 16;
                }
                while i + 8 <= len {
                    let mut y0 = _mm512_loadu_pd(out.add(i));
                    y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i)), w0, y0);
                    y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i)), w1, y0);
                    _mm512_storeu_pd(out.add(i), y0);
                    i += 8;
                }
                let s0 = vals[0];
                let s1 = vals[1];
                while i < len {
                    let mut v = *out.add(i);
                    v = (-*p0.add(i)).mul_add(s0, v);
                    v = (-*p1.add(i)).mul_add(s1, v);
                    *out.add(i) = v;
                    i += 1;
                }
            }
            3 => {
                let p0 = ptrs[0];
                let p1 = ptrs[1];
                let p2 = ptrs[2];
                let w0 = _mm512_set1_pd(vals[0]);
                let w1 = _mm512_set1_pd(vals[1]);
                let w2 = _mm512_set1_pd(vals[2]);
                let mut i = 0usize;
                while i + 16 <= len {
                    let mut y0 = _mm512_loadu_pd(out.add(i));
                    let mut y1 = _mm512_loadu_pd(out.add(i + 8));
                    y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i)), w0, y0);
                    y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i + 8)), w0, y1);
                    y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i)), w1, y0);
                    y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i + 8)), w1, y1);
                    y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i)), w2, y0);
                    y1 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i + 8)), w2, y1);
                    _mm512_storeu_pd(out.add(i), y0);
                    _mm512_storeu_pd(out.add(i + 8), y1);
                    i += 16;
                }
                while i + 8 <= len {
                    let mut y0 = _mm512_loadu_pd(out.add(i));
                    y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i)), w0, y0);
                    y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i)), w1, y0);
                    y0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i)), w2, y0);
                    _mm512_storeu_pd(out.add(i), y0);
                    i += 8;
                }
                let s0 = vals[0];
                let s1 = vals[1];
                let s2 = vals[2];
                while i < len {
                    let mut v = *out.add(i);
                    v = (-*p0.add(i)).mul_add(s0, v);
                    v = (-*p1.add(i)).mul_add(s1, v);
                    v = (-*p2.add(i)).mul_add(s2, v);
                    *out.add(i) = v;
                    i += 1;
                }
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy4_avx2(len: usize, out: *mut f64, ptrs: [*const f64; 4], vals: [f64; 4]) {
    use std::arch::x86_64::*;
    unsafe {
        let p0 = ptrs[0];
        let p1 = ptrs[1];
        let p2 = ptrs[2];
        let p3 = ptrs[3];
        let w0 = _mm256_set1_pd(vals[0]);
        let w1 = _mm256_set1_pd(vals[1]);
        let w2 = _mm256_set1_pd(vals[2]);
        let w3 = _mm256_set1_pd(vals[3]);

        let mut i = 0usize;
        while i + 4 <= len {
            let mut y = _mm256_loadu_pd(out.add(i));
            y = _mm256_fnmadd_pd(_mm256_loadu_pd(p0.add(i)), w0, y);
            y = _mm256_fnmadd_pd(_mm256_loadu_pd(p1.add(i)), w1, y);
            y = _mm256_fnmadd_pd(_mm256_loadu_pd(p2.add(i)), w2, y);
            y = _mm256_fnmadd_pd(_mm256_loadu_pd(p3.add(i)), w3, y);
            _mm256_storeu_pd(out.add(i), y);
            i += 4;
        }
        while i < len {
            let mut v = *out.add(i);
            v -= *p0.add(i) * vals[0];
            v -= *p1.add(i) * vals[1];
            v -= *p2.add(i) * vals[2];
            v -= *p3.add(i) * vals[3];
            *out.add(i) = v;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_n_avx2(cnt: usize, len: usize, out: *mut f64, ptrs: &[*const f64], vals: &[f64]) {
    use std::arch::x86_64::*;
    unsafe {
        for c in 0..cnt {
            let p = ptrs[c];
            let w = _mm256_set1_pd(vals[c]);
            let mut i = 0usize;
            while i + 4 <= len {
                let y = _mm256_fnmadd_pd(_mm256_loadu_pd(p.add(i)), w, _mm256_loadu_pd(out.add(i)));
                _mm256_storeu_pd(out.add(i), y);
                i += 4;
            }
            while i < len {
                *out.add(i) -= *p.add(i) * vals[c];
                i += 1;
            }
        }
    }
}

unsafe fn axpy4_scalar(len: usize, out: *mut f64, ptrs: [*const f64; 4], vals: [f64; 4]) {
    unsafe {
        for i in 0..len {
            let mut v = *out.add(i);
            v -= *ptrs[0].add(i) * vals[0];
            v -= *ptrs[1].add(i) * vals[1];
            v -= *ptrs[2].add(i) * vals[2];
            v -= *ptrs[3].add(i) * vals[3];
            *out.add(i) = v;
        }
    }
}

unsafe fn axpy_n_scalar(cnt: usize, len: usize, out: *mut f64, ptrs: &[*const f64], vals: &[f64]) {
    unsafe {
        for c in 0..cnt {
            let p = ptrs[c];
            let s = vals[c];
            for i in 0..len {
                *out.add(i) -= *p.add(i) * s;
            }
        }
    }
}

/// Single-pass fused copy (`A -> W`) + scale (`L = A * inv_d`) + `|L| <= max_l` + finiteness check.
/// Returns `true` iff every `l` is finite and `|l| <= max_l`.
/// On `false`, caller restores `front_col` bit-for-bit via `front_col.copy_from_slice(w_dst)`.
#[inline]
fn fused_scale_copy_check(
    front_col: &mut [f64],
    w_dst: &mut [f64],
    inv_d: f64,
    max_l: f64,
    simd: SimdLevel,
) -> bool {
    let len = front_col.len();
    debug_assert_eq!(w_dst.len(), len);
    if len == 0 {
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    if simd == SimdLevel::Avx512 && len >= 8 {
        return unsafe {
            fused_scale_copy_check_avx512(
                front_col.as_mut_ptr(),
                w_dst.as_mut_ptr(),
                len,
                inv_d,
                max_l,
            )
        };
    }
    let _ = simd;

    let mut all_ok = true;
    for i in 0..len {
        let a = front_col[i];
        w_dst[i] = a;
        let l = a * inv_d;
        front_col[i] = l;
        let al = l.abs();
        if !al.is_finite() || al > max_l {
            all_ok = false;
        }
    }
    all_ok
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn fused_scale_copy_check_avx512(
    front_ptr: *mut f64,
    w_ptr: *mut f64,
    len: usize,
    inv_d: f64,
    max_l: f64,
) -> bool {
    use std::arch::x86_64::*;

    unsafe {
        let vinv = _mm512_set1_pd(inv_d);
        let v_max_l = _mm512_set1_pd(max_l);
        let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
        let mut bad_mask: __mmask8 = 0;

        let mut i = 0usize;
        while i + 16 <= len {
            let a0 = _mm512_loadu_pd(front_ptr.add(i));
            let a1 = _mm512_loadu_pd(front_ptr.add(i + 8));
            _mm512_storeu_pd(w_ptr.add(i), a0);
            _mm512_storeu_pd(w_ptr.add(i + 8), a1);
            let l0 = _mm512_mul_pd(a0, vinv);
            let l1 = _mm512_mul_pd(a1, vinv);
            _mm512_storeu_pd(front_ptr.add(i), l0);
            _mm512_storeu_pd(front_ptr.add(i + 8), l1);
            let al0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l0), abs_mask));
            let al1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l1), abs_mask));
            bad_mask |= _mm512_cmp_pd_mask(al0, v_max_l, _CMP_NLE_UQ);
            bad_mask |= _mm512_cmp_pd_mask(al1, v_max_l, _CMP_NLE_UQ);
            i += 16;
        }
        while i + 8 <= len {
            let a0 = _mm512_loadu_pd(front_ptr.add(i));
            _mm512_storeu_pd(w_ptr.add(i), a0);
            let l0 = _mm512_mul_pd(a0, vinv);
            _mm512_storeu_pd(front_ptr.add(i), l0);
            let al0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l0), abs_mask));
            bad_mask |= _mm512_cmp_pd_mask(al0, v_max_l, _CMP_NLE_UQ);
            i += 8;
        }

        let mut all_ok = bad_mask == 0;
        while i < len {
            let a = *front_ptr.add(i);
            *w_ptr.add(i) = a;
            let l = a * inv_d;
            *front_ptr.add(i) = l;
            let al = l.abs();
            if !al.is_finite() || al > max_l {
                all_ok = false;
            }
            i += 1;
        }
        all_ok
    }
}

/// True single-pass fused GEMV + `W` store + `L` scaling + `|L| <= max_l` + finiteness check.
/// On `false`, `w_dst[0..m]` holds the exact post-subblock updated column `A_tilde[k+1..ld, k]`.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_gemv_scale_check(
    front_col: *mut f64,
    w_dst: *mut f64,
    m: usize,
    l_ptrs: &[*const f64],
    w_scalars: &[f64],
    inv_d: f64,
    max_l: f64,
    simd: SimdLevel,
) -> bool {
    let active_len = l_ptrs.len();
    debug_assert_eq!(w_scalars.len(), active_len);
    if m == 0 {
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    if simd == SimdLevel::Avx512 && m >= 8 {
        return unsafe {
            fused_gemv_scale_check_avx512(
                front_col,
                w_dst,
                m,
                l_ptrs.as_ptr(),
                w_scalars.as_ptr(),
                active_len,
                inv_d,
                max_l,
            )
        };
    }
    let _ = simd;

    unsafe {
        let mut all_ok = true;
        for i in 0..m {
            let mut acc = *front_col.add(i);
            for j in 0..active_len {
                let lp = *l_ptrs.get_unchecked(j);
                acc -= *lp.add(i) * *w_scalars.get_unchecked(j);
            }
            *w_dst.add(i) = acc;
            let l = acc * inv_d;
            *front_col.add(i) = l;
            let al = l.abs();
            if !al.is_finite() || al > max_l {
                all_ok = false;
            }
        }
        all_ok
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_gemv_scale_check_avx512(
    front_col: *mut f64,
    w_dst: *mut f64,
    m: usize,
    l_ptrs: *const *const f64,
    w_scalars: *const f64,
    active_len: usize,
    inv_d: f64,
    max_l: f64,
) -> bool {
    use std::arch::x86_64::*;

    unsafe {
        let vinv = _mm512_set1_pd(inv_d);
        let v_max_l = _mm512_set1_pd(max_l);
        let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
        let mut bad_mask: __mmask8 = 0;

        let mut i = 0usize;
        while i + 32 <= m {
            let mut v0 = _mm512_loadu_pd(front_col.add(i));
            let mut v1 = _mm512_loadu_pd(front_col.add(i + 8));
            let mut v2 = _mm512_loadu_pd(front_col.add(i + 16));
            let mut v3 = _mm512_loadu_pd(front_col.add(i + 24));

            let mut j = 0usize;
            while j + 2 <= active_len {
                let lp0 = *l_ptrs.add(j);
                let lp1 = *l_ptrs.add(j + 1);
                let ws0 = _mm512_set1_pd(*w_scalars.add(j));
                let ws1 = _mm512_set1_pd(*w_scalars.add(j + 1));

                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i)), ws0, v0);
                v1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 8)), ws0, v1);
                v2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 16)), ws0, v2);
                v3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 24)), ws0, v3);

                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i)), ws1, v0);
                v1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i + 8)), ws1, v1);
                v2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i + 16)), ws1, v2);
                v3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i + 24)), ws1, v3);

                j += 2;
            }
            if j < active_len {
                let lp0 = *l_ptrs.add(j);
                let ws0 = _mm512_set1_pd(*w_scalars.add(j));
                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i)), ws0, v0);
                v1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 8)), ws0, v1);
                v2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 16)), ws0, v2);
                v3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 24)), ws0, v3);
            }

            _mm512_storeu_pd(w_dst.add(i), v0);
            _mm512_storeu_pd(w_dst.add(i + 8), v1);
            _mm512_storeu_pd(w_dst.add(i + 16), v2);
            _mm512_storeu_pd(w_dst.add(i + 24), v3);

            let l0 = _mm512_mul_pd(v0, vinv);
            let l1 = _mm512_mul_pd(v1, vinv);
            let l2 = _mm512_mul_pd(v2, vinv);
            let l3 = _mm512_mul_pd(v3, vinv);

            _mm512_storeu_pd(front_col.add(i), l0);
            _mm512_storeu_pd(front_col.add(i + 8), l1);
            _mm512_storeu_pd(front_col.add(i + 16), l2);
            _mm512_storeu_pd(front_col.add(i + 24), l3);

            let al0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l0), abs_mask));
            let al1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l1), abs_mask));
            let al2 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l2), abs_mask));
            let al3 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l3), abs_mask));

            bad_mask |= _mm512_cmp_pd_mask(al0, v_max_l, _CMP_NLE_UQ);
            bad_mask |= _mm512_cmp_pd_mask(al1, v_max_l, _CMP_NLE_UQ);
            bad_mask |= _mm512_cmp_pd_mask(al2, v_max_l, _CMP_NLE_UQ);
            bad_mask |= _mm512_cmp_pd_mask(al3, v_max_l, _CMP_NLE_UQ);

            i += 32;
        }

        while i + 8 <= m {
            let mut v0 = _mm512_loadu_pd(front_col.add(i));
            for j in 0..active_len {
                let lp0 = *l_ptrs.add(j);
                let ws0 = _mm512_set1_pd(*w_scalars.add(j));
                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i)), ws0, v0);
            }
            _mm512_storeu_pd(w_dst.add(i), v0);
            let l0 = _mm512_mul_pd(v0, vinv);
            _mm512_storeu_pd(front_col.add(i), l0);
            let al0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l0), abs_mask));
            bad_mask |= _mm512_cmp_pd_mask(al0, v_max_l, _CMP_NLE_UQ);
            i += 8;
        }

        let mut all_ok = bad_mask == 0;
        while i < m {
            let mut acc = *front_col.add(i);
            for j in 0..active_len {
                let lp0 = *l_ptrs.add(j);
                acc = (-*lp0.add(i)).mul_add(*w_scalars.add(j), acc);
            }
            *w_dst.add(i) = acc;
            let l = acc * inv_d;
            *front_col.add(i) = l;
            let al = l.abs();
            if !al.is_finite() || al > max_l {
                all_ok = false;
            }
            i += 1;
        }

        all_ok
    }
}

/// Single-pass fused out-of-place GEMV + `W` store + `L` scaling + `|L| <= max_l` + finiteness check:
/// reads `a_src[0..m]`, subtracts `sum_j L_j[0..m] * w_scalars[j]`, writes `w_dst[0..m]`,
/// writes `l_dst[0..m] = w_dst[0..m] * inv_d`, and returns `true` iff every `l` is finite and
/// `|l| <= max_l`. Leaves `a_src` completely untouched.
#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_src_gemv_scale_check(
    a_src: *const f64,
    w_dst: *mut f64,
    l_dst: *mut f64,
    m: usize,
    l_ptrs: &[*const f64],
    w_scalars: &[f64],
    inv_d: f64,
    max_l: f64,
    simd: SimdLevel,
) -> bool {
    let active_len = l_ptrs.len();
    debug_assert_eq!(w_scalars.len(), active_len);
    if m == 0 {
        return true;
    }

    #[cfg(target_arch = "x86_64")]
    if simd == SimdLevel::Avx512 && m >= 8 {
        return unsafe {
            fused_src_gemv_scale_check_avx512(
                a_src,
                w_dst,
                l_dst,
                m,
                l_ptrs.as_ptr(),
                w_scalars.as_ptr(),
                active_len,
                inv_d,
                max_l,
            )
        };
    }
    let _ = simd;

    unsafe {
        let mut all_ok = true;
        for i in 0..m {
            let mut acc = *a_src.add(i);
            for j in 0..active_len {
                let lp = *l_ptrs.get_unchecked(j);
                acc -= *lp.add(i) * *w_scalars.get_unchecked(j);
            }
            *w_dst.add(i) = acc;
            let l = acc * inv_d;
            *l_dst.add(i) = l;
            let al = l.abs();
            if !al.is_finite() || al > max_l {
                all_ok = false;
            }
        }
        all_ok
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_src_gemv_scale_check_avx512(
    a_src: *const f64,
    w_dst: *mut f64,
    l_dst: *mut f64,
    m: usize,
    l_ptrs: *const *const f64,
    w_scalars: *const f64,
    active_len: usize,
    inv_d: f64,
    max_l: f64,
) -> bool {
    use std::arch::x86_64::*;

    unsafe {
        let vinv = _mm512_set1_pd(inv_d);
        let v_max_l = _mm512_set1_pd(max_l);
        let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
        let mut bad_mask: __mmask8 = 0;

        let mut i = 0usize;
        while i + 32 <= m {
            let mut v0 = _mm512_loadu_pd(a_src.add(i));
            let mut v1 = _mm512_loadu_pd(a_src.add(i + 8));
            let mut v2 = _mm512_loadu_pd(a_src.add(i + 16));
            let mut v3 = _mm512_loadu_pd(a_src.add(i + 24));

            let mut j = 0usize;
            while j + 2 <= active_len {
                let lp0 = *l_ptrs.add(j);
                let lp1 = *l_ptrs.add(j + 1);
                let ws0 = _mm512_set1_pd(*w_scalars.add(j));
                let ws1 = _mm512_set1_pd(*w_scalars.add(j + 1));

                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i)), ws0, v0);
                v1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 8)), ws0, v1);
                v2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 16)), ws0, v2);
                v3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 24)), ws0, v3);

                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i)), ws1, v0);
                v1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i + 8)), ws1, v1);
                v2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i + 16)), ws1, v2);
                v3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i + 24)), ws1, v3);

                j += 2;
            }
            if j < active_len {
                let lp0 = *l_ptrs.add(j);
                let ws0 = _mm512_set1_pd(*w_scalars.add(j));
                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i)), ws0, v0);
                v1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 8)), ws0, v1);
                v2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 16)), ws0, v2);
                v3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 24)), ws0, v3);
            }

            _mm512_storeu_pd(w_dst.add(i), v0);
            _mm512_storeu_pd(w_dst.add(i + 8), v1);
            _mm512_storeu_pd(w_dst.add(i + 16), v2);
            _mm512_storeu_pd(w_dst.add(i + 24), v3);

            let l0 = _mm512_mul_pd(v0, vinv);
            let l1 = _mm512_mul_pd(v1, vinv);
            let l2 = _mm512_mul_pd(v2, vinv);
            let l3 = _mm512_mul_pd(v3, vinv);

            _mm512_storeu_pd(l_dst.add(i), l0);
            _mm512_storeu_pd(l_dst.add(i + 8), l1);
            _mm512_storeu_pd(l_dst.add(i + 16), l2);
            _mm512_storeu_pd(l_dst.add(i + 24), l3);

            let al0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l0), abs_mask));
            let al1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l1), abs_mask));
            let al2 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l2), abs_mask));
            let al3 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l3), abs_mask));

            bad_mask |= _mm512_cmp_pd_mask(al0, v_max_l, _CMP_NLE_UQ);
            bad_mask |= _mm512_cmp_pd_mask(al1, v_max_l, _CMP_NLE_UQ);
            bad_mask |= _mm512_cmp_pd_mask(al2, v_max_l, _CMP_NLE_UQ);
            bad_mask |= _mm512_cmp_pd_mask(al3, v_max_l, _CMP_NLE_UQ);

            i += 32;
        }

        while i + 8 <= m {
            let mut v0 = _mm512_loadu_pd(a_src.add(i));
            for j in 0..active_len {
                let lp0 = *l_ptrs.add(j);
                let ws0 = _mm512_set1_pd(*w_scalars.add(j));
                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i)), ws0, v0);
            }
            _mm512_storeu_pd(w_dst.add(i), v0);
            let l0 = _mm512_mul_pd(v0, vinv);
            _mm512_storeu_pd(l_dst.add(i), l0);
            let al0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(l0), abs_mask));
            bad_mask |= _mm512_cmp_pd_mask(al0, v_max_l, _CMP_NLE_UQ);
            i += 8;
        }

        let mut all_ok = bad_mask == 0;
        while i < m {
            let mut acc = *a_src.add(i);
            for j in 0..active_len {
                let lp0 = *l_ptrs.add(j);
                acc = (-*lp0.add(i)).mul_add(*w_scalars.add(j), acc);
            }
            *w_dst.add(i) = acc;
            let l = acc * inv_d;
            *l_dst.add(i) = l;
            let al = l.abs();
            if !al.is_finite() || al > max_l {
                all_ok = false;
            }
            i += 1;
        }

        all_ok
    }
}

/// Non-destructive 32-row register-blocked AVX-512F fused GEMV computing
/// `w_dst[0..m] = a_src[0..m] - sum_j L_j[0..m] * w_scalars[j]` and `(max_abs_w, all_finite)`.
#[inline]
unsafe fn fused_gemv_w_max(
    a_ptr: *const f64,
    w_dst: *mut f64,
    m: usize,
    l_ptrs: &[*const f64],
    w_scalars: &[f64],
    simd: SimdLevel,
) -> (f64, bool) {
    let active_len = l_ptrs.len();
    debug_assert_eq!(w_scalars.len(), active_len);
    if m == 0 {
        return (0.0, true);
    }

    #[cfg(target_arch = "x86_64")]
    if simd == SimdLevel::Avx512 && m >= 8 {
        return unsafe {
            fused_gemv_w_max_avx512(
                a_ptr,
                w_dst,
                m,
                l_ptrs.as_ptr(),
                w_scalars.as_ptr(),
                active_len,
            )
        };
    }
    let _ = simd;

    unsafe {
        let mut max_abs = 0.0f64;
        let mut all_ok = true;
        for i in 0..m {
            let mut acc = *a_ptr.add(i);
            for j in 0..active_len {
                let lp = *l_ptrs.get_unchecked(j);
                let ws = *w_scalars.get_unchecked(j);
                acc -= *lp.add(i) * ws;
            }
            *w_dst.add(i) = acc;
            let aa = acc.abs();
            if !aa.is_finite() {
                all_ok = false;
            } else if aa > max_abs {
                max_abs = aa;
            }
        }
        if !all_ok {
            (f64::NAN, false)
        } else {
            (max_abs, true)
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn fused_gemv_w_max_avx512(
    a_ptr: *const f64,
    w_dst: *mut f64,
    m: usize,
    l_ptrs: *const *const f64,
    w_scalars: *const f64,
    active_len: usize,
) -> (f64, bool) {
    use std::arch::x86_64::*;

    unsafe {
        let abs_mask = _mm512_set1_epi64(0x7FFF_FFFF_FFFF_FFFF_u64 as i64);
        let v_inf = _mm512_set1_pd(f64::INFINITY);
        let mut vmax0 = _mm512_setzero_pd();
        let mut vmax1 = _mm512_setzero_pd();
        let mut bad_mask: __mmask8 = 0;

        let mut i = 0usize;
        while i + 32 <= m {
            let mut v0 = _mm512_loadu_pd(a_ptr.add(i));
            let mut v1 = _mm512_loadu_pd(a_ptr.add(i + 8));
            let mut v2 = _mm512_loadu_pd(a_ptr.add(i + 16));
            let mut v3 = _mm512_loadu_pd(a_ptr.add(i + 24));

            let mut j = 0usize;
            while j + 2 <= active_len {
                let lp0 = *l_ptrs.add(j);
                let lp1 = *l_ptrs.add(j + 1);
                let ws0 = _mm512_set1_pd(*w_scalars.add(j));
                let ws1 = _mm512_set1_pd(*w_scalars.add(j + 1));

                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i)), ws0, v0);
                v1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 8)), ws0, v1);
                v2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 16)), ws0, v2);
                v3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 24)), ws0, v3);

                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i)), ws1, v0);
                v1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i + 8)), ws1, v1);
                v2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i + 16)), ws1, v2);
                v3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp1.add(i + 24)), ws1, v3);

                j += 2;
            }
            if j < active_len {
                let lp0 = *l_ptrs.add(j);
                let ws0 = _mm512_set1_pd(*w_scalars.add(j));
                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i)), ws0, v0);
                v1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 8)), ws0, v1);
                v2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 16)), ws0, v2);
                v3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i + 24)), ws0, v3);
            }

            _mm512_storeu_pd(w_dst.add(i), v0);
            _mm512_storeu_pd(w_dst.add(i + 8), v1);
            _mm512_storeu_pd(w_dst.add(i + 16), v2);
            _mm512_storeu_pd(w_dst.add(i + 24), v3);

            let a0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v0), abs_mask));
            let a1 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v1), abs_mask));
            let a2 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v2), abs_mask));
            let a3 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v3), abs_mask));

            bad_mask |= _mm512_cmp_pd_mask(a0, v_inf, _CMP_NLT_UQ);
            bad_mask |= _mm512_cmp_pd_mask(a1, v_inf, _CMP_NLT_UQ);
            bad_mask |= _mm512_cmp_pd_mask(a2, v_inf, _CMP_NLT_UQ);
            bad_mask |= _mm512_cmp_pd_mask(a3, v_inf, _CMP_NLT_UQ);

            vmax0 = _mm512_max_pd(vmax0, _mm512_max_pd(a0, a1));
            vmax1 = _mm512_max_pd(vmax1, _mm512_max_pd(a2, a3));
            i += 32;
        }

        while i + 8 <= m {
            let mut v0 = _mm512_loadu_pd(a_ptr.add(i));
            for j in 0..active_len {
                let lp0 = *l_ptrs.add(j);
                let ws0 = _mm512_set1_pd(*w_scalars.add(j));
                v0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp0.add(i)), ws0, v0);
            }
            _mm512_storeu_pd(w_dst.add(i), v0);
            let a0 = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v0), abs_mask));
            bad_mask |= _mm512_cmp_pd_mask(a0, v_inf, _CMP_NLT_UQ);
            vmax0 = _mm512_max_pd(vmax0, a0);
            i += 8;
        }

        let vmax = _mm512_max_pd(vmax0, vmax1);
        let mut buf = [0.0f64; 8];
        _mm512_storeu_pd(buf.as_mut_ptr(), vmax);
        let mut max_abs = buf[0]
            .max(buf[1])
            .max(buf[2])
            .max(buf[3])
            .max(buf[4])
            .max(buf[5])
            .max(buf[6])
            .max(buf[7]);
        let mut all_ok = bad_mask == 0;

        while i < m {
            let mut acc = *a_ptr.add(i);
            for j in 0..active_len {
                let lp0 = *l_ptrs.add(j);
                acc = (-*lp0.add(i)).mul_add(*w_scalars.add(j), acc);
            }
            *w_dst.add(i) = acc;
            let aa = acc.abs();
            if !aa.is_finite() {
                all_ok = false;
            } else if aa > max_abs {
                max_abs = aa;
            }
            i += 1;
        }

        if !all_ok {
            (f64::NAN, false)
        } else {
            (max_abs, true)
        }
    }
}

/// Scales `front_dst[i] = w_src[i] * inv_d` (AVX-512F accelerated).
#[inline]
fn scale_w_to_l(w_src: &[f64], front_dst: &mut [f64], inv_d: f64, simd: SimdLevel) {
    let len = w_src.len();
    debug_assert_eq!(front_dst.len(), len);
    if len == 0 {
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if simd == SimdLevel::Avx512 && len >= 8 {
        unsafe {
            scale_w_to_l_avx512(w_src.as_ptr(), front_dst.as_mut_ptr(), len, inv_d);
        }
        return;
    }
    let _ = simd;

    for i in 0..len {
        front_dst[i] = w_src[i] * inv_d;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn scale_w_to_l_avx512(w_ptr: *const f64, front_ptr: *mut f64, len: usize, inv_d: f64) {
    use std::arch::x86_64::*;

    unsafe {
        let vinv = _mm512_set1_pd(inv_d);
        let mut i = 0usize;
        while i + 32 <= len {
            let w0 = _mm512_loadu_pd(w_ptr.add(i));
            let w1 = _mm512_loadu_pd(w_ptr.add(i + 8));
            let w2 = _mm512_loadu_pd(w_ptr.add(i + 16));
            let w3 = _mm512_loadu_pd(w_ptr.add(i + 24));
            _mm512_storeu_pd(front_ptr.add(i), _mm512_mul_pd(w0, vinv));
            _mm512_storeu_pd(front_ptr.add(i + 8), _mm512_mul_pd(w1, vinv));
            _mm512_storeu_pd(front_ptr.add(i + 16), _mm512_mul_pd(w2, vinv));
            _mm512_storeu_pd(front_ptr.add(i + 24), _mm512_mul_pd(w3, vinv));
            i += 32;
        }
        while i + 8 <= len {
            let w0 = _mm512_loadu_pd(w_ptr.add(i));
            _mm512_storeu_pd(front_ptr.add(i), _mm512_mul_pd(w0, vinv));
            i += 8;
        }
        while i < len {
            *front_ptr.add(i) = *w_ptr.add(i) * inv_d;
            i += 1;
        }
    }
}

/// Copies `src` to `w_dst` and writes `src * inv_d` to `l_dst` and (optionally) `l_inner_dst`.
#[inline]
fn store_1x1_col(
    level: SimdLevel,
    src: &[f64],
    w_dst: &mut [f64],
    l_dst: &mut [f64],
    l_inner_dst: Option<&mut [f64]>,
    inv_d: f64,
) {
    debug_assert_eq!(src.len(), w_dst.len());
    debug_assert_eq!(src.len(), l_dst.len());
    match (level, l_inner_dst) {
        #[cfg(target_arch = "x86_64")]
        (SimdLevel::Avx512, Some(li)) => unsafe {
            store_1x1_col_with_inner_avx512(
                src.len(),
                src.as_ptr(),
                w_dst.as_mut_ptr(),
                l_dst.as_mut_ptr(),
                li.as_mut_ptr(),
                inv_d,
            );
        },
        #[cfg(target_arch = "x86_64")]
        (SimdLevel::Avx512, None) => unsafe {
            store_1x1_col_avx512(
                src.len(),
                src.as_ptr(),
                w_dst.as_mut_ptr(),
                l_dst.as_mut_ptr(),
                inv_d,
            );
        },
        (_, Some(li)) => {
            for i in 0..src.len() {
                let w = src[i];
                let l = w * inv_d;
                w_dst[i] = w;
                l_dst[i] = l;
                li[i] = l;
            }
        }
        (_, None) => {
            for i in 0..src.len() {
                let w = src[i];
                w_dst[i] = w;
                l_dst[i] = w * inv_d;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn store_1x1_col_with_inner_avx512(
    len: usize,
    src: *const f64,
    w_dst: *mut f64,
    l_dst: *mut f64,
    li_dst: *mut f64,
    inv_d: f64,
) {
    use std::arch::x86_64::*;
    unsafe {
        let vinv = _mm512_set1_pd(inv_d);
        let mut i = 0usize;
        while i + 16 <= len {
            let v0 = _mm512_loadu_pd(src.add(i));
            let v1 = _mm512_loadu_pd(src.add(i + 8));
            let l0 = _mm512_mul_pd(v0, vinv);
            let l1 = _mm512_mul_pd(v1, vinv);
            _mm512_storeu_pd(w_dst.add(i), v0);
            _mm512_storeu_pd(w_dst.add(i + 8), v1);
            _mm512_storeu_pd(l_dst.add(i), l0);
            _mm512_storeu_pd(l_dst.add(i + 8), l1);
            _mm512_storeu_pd(li_dst.add(i), l0);
            _mm512_storeu_pd(li_dst.add(i + 8), l1);
            i += 16;
        }
        while i + 8 <= len {
            let v0 = _mm512_loadu_pd(src.add(i));
            let l0 = _mm512_mul_pd(v0, vinv);
            _mm512_storeu_pd(w_dst.add(i), v0);
            _mm512_storeu_pd(l_dst.add(i), l0);
            _mm512_storeu_pd(li_dst.add(i), l0);
            i += 8;
        }
        while i < len {
            let w = *src.add(i);
            let l = w * inv_d;
            *w_dst.add(i) = w;
            *l_dst.add(i) = l;
            *li_dst.add(i) = l;
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn store_1x1_col_avx512(
    len: usize,
    src: *const f64,
    w_dst: *mut f64,
    l_dst: *mut f64,
    inv_d: f64,
) {
    use std::arch::x86_64::*;
    unsafe {
        let vinv = _mm512_set1_pd(inv_d);
        let mut i = 0usize;
        while i + 16 <= len {
            let v0 = _mm512_loadu_pd(src.add(i));
            let v1 = _mm512_loadu_pd(src.add(i + 8));
            _mm512_storeu_pd(w_dst.add(i), v0);
            _mm512_storeu_pd(w_dst.add(i + 8), v1);
            _mm512_storeu_pd(l_dst.add(i), _mm512_mul_pd(v0, vinv));
            _mm512_storeu_pd(l_dst.add(i + 8), _mm512_mul_pd(v1, vinv));
            i += 16;
        }
        while i + 8 <= len {
            let v0 = _mm512_loadu_pd(src.add(i));
            _mm512_storeu_pd(w_dst.add(i), v0);
            _mm512_storeu_pd(l_dst.add(i), _mm512_mul_pd(v0, vinv));
            i += 8;
        }
        while i < len {
            let w = *src.add(i);
            *w_dst.add(i) = w;
            *l_dst.add(i) = w * inv_d;
            i += 1;
        }
    }
}

/// Stores 2x2 pivot `W` and `L` columns (AVX-512F accelerated).
#[allow(clippy::too_many_arguments)]
#[inline]
fn store_2x2_cols(
    level: SimdLevel,
    src1: &[f64],
    src2: &[f64],
    w0: &mut [f64],
    w1: &mut [f64],
    l0: &mut [f64],
    l1: &mut [f64],
    blk: Scaled2x2,
) {
    let len = src1.len();
    if blk.delicate {
        for i in 0..len {
            w0[i] = src1[i];
            w1[i] = src2[i];
            (l0[i], l1[i]) = blk.multipliers(src1[i], src2[i]);
        }
        return;
    }
    let Scaled2x2 {
        inv_s,
        d_s11,
        d_s21,
        d_s22,
        ..
    } = blk;
    #[cfg(target_arch = "x86_64")]
    if level == SimdLevel::Avx512 && len >= 8 {
        unsafe {
            store_2x2_cols_avx512(
                len,
                src1.as_ptr(),
                src2.as_ptr(),
                w0.as_mut_ptr(),
                w1.as_mut_ptr(),
                l0.as_mut_ptr(),
                l1.as_mut_ptr(),
                inv_s,
                d_s11,
                d_s21,
                d_s22,
            );
        }
        return;
    }
    let _ = level;
    for i in 0..len {
        let v1 = src1[i];
        let v2 = src2[i];
        w0[i] = v1;
        w1[i] = v2;
        let sw1 = v1 * inv_s;
        let sw2 = v2 * inv_s;
        l0[i] = d_s22 * sw1 - d_s21 * sw2;
        l1[i] = -d_s21 * sw1 + d_s11 * sw2;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn store_2x2_cols_avx512(
    len: usize,
    src1: *const f64,
    src2: *const f64,
    w0: *mut f64,
    w1: *mut f64,
    l0: *mut f64,
    l1: *mut f64,
    inv_s: f64,
    d_s11: f64,
    d_s21: f64,
    d_s22: f64,
) {
    use std::arch::x86_64::*;
    unsafe {
        let v_invs = _mm512_set1_pd(inv_s);
        let v_ds11 = _mm512_set1_pd(d_s11);
        let v_ds21 = _mm512_set1_pd(d_s21);
        let v_ds22 = _mm512_set1_pd(d_s22);
        let mut i = 0usize;
        while i + 8 <= len {
            let v1 = _mm512_loadu_pd(src1.add(i));
            let v2 = _mm512_loadu_pd(src2.add(i));
            _mm512_storeu_pd(w0.add(i), v1);
            _mm512_storeu_pd(w1.add(i), v2);
            let sw1 = _mm512_mul_pd(v1, v_invs);
            let sw2 = _mm512_mul_pd(v2, v_invs);
            let out0 = _mm512_fnmadd_pd(v_ds21, sw2, _mm512_mul_pd(v_ds22, sw1));
            let out1 = _mm512_fnmadd_pd(v_ds21, sw1, _mm512_mul_pd(v_ds11, sw2));
            _mm512_storeu_pd(l0.add(i), out0);
            _mm512_storeu_pd(l1.add(i), out1);
            i += 8;
        }
        while i < len {
            let v1 = *src1.add(i);
            let v2 = *src2.add(i);
            *w0.add(i) = v1;
            *w1.add(i) = v2;
            let sw1 = v1 * inv_s;
            let sw2 = v2 * inv_s;
            *l0.add(i) = d_s22 * sw1 - d_s21 * sw2;
            *l1.add(i) = -d_s21 * sw1 + d_s11 * sw2;
            i += 1;
        }
    }
}

/// Direct inline AVX-512F lower-triangular rank-1 update `C -= a * b^T` for `n_elim_target == 1`.
#[inline]
fn rank1_lower_fast(m: usize, a: &[f64], b: &[f64], c: &mut [f64], ldc: usize, simd: SimdLevel) {
    if m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd == SimdLevel::Avx512 {
        unsafe {
            rank1_lower_inline_avx512(m, a.as_ptr(), b.as_ptr(), c.as_mut_ptr(), ldc);
        }
        return;
    }
    let _ = simd;
    gemm_nt_lower_sub(m, 1, a, ldc, b, m, c, ldc);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn rank1_lower_inline_avx512(
    m: usize,
    a: *const f64,
    b: *const f64,
    c: *mut f64,
    ldc: usize,
) {
    use std::arch::x86_64::*;

    unsafe {
        for j in 0..m {
            let bj = *b.add(j);
            if bj == 0.0 {
                continue;
            }
            let vb = _mm512_set1_pd(bj);
            let cj = c.add(j * ldc);
            let mut i = j;
            while i + 16 <= m {
                let a0 = _mm512_loadu_pd(a.add(i));
                let a1 = _mm512_loadu_pd(a.add(i + 8));
                let c0 = _mm512_loadu_pd(cj.add(i));
                let c1 = _mm512_loadu_pd(cj.add(i + 8));
                _mm512_storeu_pd(cj.add(i), _mm512_fnmadd_pd(a0, vb, c0));
                _mm512_storeu_pd(cj.add(i + 8), _mm512_fnmadd_pd(a1, vb, c1));
                i += 16;
            }
            while i + 8 <= m {
                let a0 = _mm512_loadu_pd(a.add(i));
                let c0 = _mm512_loadu_pd(cj.add(i));
                _mm512_storeu_pd(cj.add(i), _mm512_fnmadd_pd(a0, vb, c0));
                i += 8;
            }
            while i < m {
                *cj.add(i) = (-*a.add(i)).mul_add(bj, *cj.add(i));
                i += 1;
            }
        }
    }
}

/// Computes the exact updated symmetric column `c` (`k <= c < ld`) for rows `k..ld` by applying
/// pending rank-`(k - p0)` updates from the open panel `p0..k` (stride `w_ld` on `w_buf`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_updated_col_simd(
    front: &[f64],
    w_buf: &[f64],
    ld: usize,
    w_ld: usize,
    p0: usize,
    k: usize,
    c: usize,
    out: &mut [f64],
    simd: SimdLevel,
) {
    debug_assert!(k <= c && c < ld);
    for r in k..c {
        out[r] = front[r * ld + c];
    }
    out[c..ld].copy_from_slice(&front[c * ld + c..c * ld + ld]);

    let panel_len = k - p0;
    if panel_len == 0 {
        return;
    }

    if panel_len <= PANEL_NB + 2 && simd == SimdLevel::Avx512 && ld - k >= 8 {
        let mut l_ptrs: [*const f64; PANEL_NB + 2] = [std::ptr::null(); PANEL_NB + 2];
        let mut w_scalars: [f64; PANEL_NB + 2] = [0.0; PANEL_NB + 2];
        let mut active_len = 0usize;
        let f_ptr = front.as_ptr();
        for j in 0..panel_len {
            let w_cj = w_buf[j * w_ld + c];
            if w_cj != 0.0 {
                l_ptrs[active_len] = unsafe { f_ptr.add((p0 + j) * ld + k) };
                w_scalars[active_len] = w_cj;
                active_len += 1;
            }
        }
        if active_len == 0 {
            return;
        }
        let m = ld - k;
        unsafe {
            let out_ptr = out.as_mut_ptr().add(k);
            let _ = fused_gemv_w_max(
                out_ptr as *const f64,
                out_ptr,
                m,
                &l_ptrs[..active_len],
                &w_scalars[..active_len],
                simd,
            );
        }
        return;
    }

    sub_multi_cols(
        simd,
        &mut out[k..ld],
        front,
        ld,
        p0,
        w_buf,
        w_ld,
        0,
        panel_len,
        k,
        c,
    );
}

// ============================================================================
// Pivot Threshold Tests & 2x2 Duff-Reid / True-APTP Evaluators
// ============================================================================

/// Finds index `r` in `k..active_end` (`r != excl`) maximizing `|col[r]|`, returning `Some((r, max_val))`.
#[inline]
fn argmax_in_range_excl(
    col: &[f64],
    k: usize,
    active_end: usize,
    excl: usize,
) -> Option<(usize, f64)> {
    let mut best_idx = None;
    let mut best_val = -1.0f64;
    for r in k..active_end {
        if r == excl {
            continue;
        }
        let v = col[r].abs();
        if v.is_finite() && v > best_val {
            best_val = v;
            best_idx = Some(r);
        }
    }
    best_idx.map(|idx| (idx, best_val))
}

/// Per-pivot cancellation floor multiplier (`c * eps * gamma_k`) active when `small_pivot_tol > 0`.
/// Rejects floating-point roundoff pivots created by catastrophic cancellation (`|d_k| <= c * eps * gamma_k`)
/// without letting unrelated huge barrier columns inflate thresholds on healthy small pivots.
const CANCEL_EPS_MULT: f64 = 16.0;

#[inline(always)]
pub(crate) fn cancel_scale_from_tol(small_pivot_tol: f64) -> f64 {
    if small_pivot_tol > 0.0 {
        CANCEL_EPS_MULT * f64::EPSILON
    } else {
        0.0
    }
}

#[inline(always)]
pub(crate) fn pivot_tol_diag(eff_tol: f64, cancel_scale: f64, gamma_k: f64) -> f64 {
    let c = cancel_scale * gamma_k;
    if c > eff_tol && c.is_finite() {
        c
    } else {
        eff_tol
    }
}

#[inline(always)]
fn pivot_tol_pair(eff_tol: f64, cancel_scale: f64, gamma_p: f64, gamma_q: f64) -> f64 {
    let product = gamma_p * gamma_q;
    let c = if product.is_normal() {
        cancel_scale * product.sqrt()
    } else {
        (cancel_scale * gamma_p.sqrt()) * gamma_q.sqrt()
    };
    if c > eff_tol && c.is_finite() {
        c
    } else {
        eff_tol
    }
}

#[inline]
fn update_gamma_1x1(gamma: &mut [f64], k: usize, l_tail: &[f64], w_tail: &[f64]) {
    let g_tail = &mut gamma[k + 1..];
    debug_assert_eq!(g_tail.len(), l_tail.len());
    debug_assert_eq!(g_tail.len(), w_tail.len());
    for i in 0..g_tail.len() {
        g_tail[i] += (l_tail[i] * w_tail[i]).abs();
    }
}

#[inline]
fn update_gamma_2x2(
    gamma: &mut [f64],
    k: usize,
    l0_tail: &[f64],
    l1_tail: &[f64],
    w0_tail: &[f64],
    w1_tail: &[f64],
) {
    let g_tail = &mut gamma[k + 2..];
    debug_assert_eq!(g_tail.len(), l0_tail.len());
    debug_assert_eq!(g_tail.len(), l1_tail.len());
    debug_assert_eq!(g_tail.len(), w0_tail.len());
    debug_assert_eq!(g_tail.len(), w1_tail.len());
    for i in 0..g_tail.len() {
        g_tail[i] += (l0_tail[i] * w0_tail[i]).abs() + (l1_tail[i] * w1_tail[i]).abs();
    }
}

/// Checks whether a fully-summed column is decoupled all-zero across ALL remaining rows `k..ld`,
/// respecting both the global `eff_tol` and per-pivot/Cauchy-Schwarz cancellation floors.
#[inline]
#[allow(clippy::too_many_arguments)]
fn is_decoupled_zero_col_gamma(
    col: &[f64],
    k: usize,
    ld: usize,
    cand: usize,
    a_cc: f64,
    max_col: f64,
    eff_tol: f64,
    cancel_scale: f64,
    gamma: &[f64],
) -> bool {
    if !a_cc.is_finite() || !max_col.is_finite() {
        return false;
    }
    let tol_c = pivot_tol_diag(eff_tol, cancel_scale, gamma[cand]);
    if a_cc.abs() > tol_c {
        return false;
    }
    if max_col <= eff_tol {
        return true;
    }
    if cancel_scale == 0.0 {
        return false;
    }
    let gc = gamma[cand];
    for r in k..ld {
        if r == cand {
            continue;
        }
        if col[r].abs() > pivot_tol_pair(eff_tol, cancel_scale, gamma[r], gc) {
            return false;
        }
    }
    true
}

/// Checks whether a 1x1 pivot `a_kk` passes the threshold test against `max_col`.
#[inline]
fn passes_1x1_threshold(a_kk: f64, max_col: f64, u: f64, eff_tol: f64) -> bool {
    let abs_d = a_kk.abs();
    abs_d.is_finite()
        && max_col.is_finite()
        && abs_d > eff_tol
        && (max_col == 0.0 || abs_d >= u * max_col)
}

/// Strategy-aware 1x1 threshold + APTP multiplier finiteness/bound verification.
/// Because `max_p` is computed by NaN-propagating `max_abs_excluding`, a finite `max_p`
/// guarantees every off-diagonal entry is finite, avoiding redundant O(ld) passes whenever
/// `inv_d = 1 / a_pp` is finite and `max_p * |inv_d| <= (1/u) * (1 + 1e-12)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn passes_1x1_for_strategy(
    col: &[f64],
    k: usize,
    ld: usize,
    pivot_idx: usize,
    a_pp: f64,
    max_p: f64,
    strategy: PivotStrategy,
    u: f64,
    eff_tol: f64,
) -> bool {
    if !passes_1x1_threshold(a_pp, max_p, u, eff_tol) {
        return false;
    }
    if strategy != PivotStrategy::Aptp {
        return true;
    }
    let inv_d = 1.0 / a_pp;
    let max_l = (1.0 / u) * (1.0 + 1e-12);
    if inv_d.is_finite() {
        let prod = max_p * inv_d.abs();
        if prod.is_finite() && prod <= max_l {
            return true;
        }
        (k..ld).all(|r| {
            if r == pivot_idx {
                true
            } else {
                let v = col[r] * inv_d;
                v.is_finite() && v.abs() <= max_l
            }
        })
    } else {
        let quot = max_p / a_pp.abs();
        if quot.is_finite() && quot <= max_l {
            return true;
        }
        (k..ld).all(|r| {
            if r == pivot_idx {
                true
            } else {
                let v = col[r] / a_pp;
                v.is_finite() && v.abs() <= max_l
            }
        })
    }
}

// Test the same scaled 2x2 block in the cheap partner screen and
// the full APTP check. If two products nearly cancel, normalizing by
// an arbitrary peak already perturbs the block before forming det.
struct PairTrial {
    scale: f64,
    inv_s: f64,
    s11: f64,
    s21: f64,
    s22: f64,
    s_det: f64,
    delicate: bool,
}

impl PairTrial {
    #[inline]
    fn new(d11: f64, d21: f64, d22: f64, eff_tol: f64, tol_p: f64, tol_q: f64) -> Option<Self> {
        if !d11.is_finite() || !d21.is_finite() || !d22.is_finite() {
            return None;
        }
        let peak = d11.abs().max(d21.abs()).max(d22.abs());
        if peak == 0. {
            return None;
        }
        let mut scale = peak.max(f64::MIN_POSITIVE);
        let mut inv_s = 1. / scale;
        let (mut s11, mut s21, mut s22) = (d11 * inv_s, d21 * inv_s, d22 * inv_s);
        let mut s_det = s11 * s22 - s21 * s21;
        let delicate = s_det.abs() <= (1. / 256.) * (s21 * s21);
        if delicate {
            scale = super::pair::row_scale(peak);
            inv_s = 1. / scale;
            (s11, s21, s22) = (d11 * inv_s, d21 * inv_s, d22 * inv_s);
            s_det = super::pair::difference(s11, s22, s21, s21);
        }
        let det = s_det.abs();
        // Keep saddle blocks with a zero diagonal. Reject catastrophic
        // cancellation and respect both the absolute and row-wise floors.
        if det == 0.
            || !det.is_finite()
            || scale * det.sqrt() <= eff_tol
            || det <= 1e-13 * (s11 * s22).abs().min(s21 * s21)
        {
            return None;
        }
        let floor = (tol_p * s22.abs()).max(tol_q * s11.abs());
        if floor > 0. && scale * det <= floor {
            return None;
        }
        Some(Self {
            scale,
            inv_s,
            s11,
            s21,
            s22,
            s_det,
            delicate,
        })
    }

    /// The Duff-Reid criterion is u * required <= available. For
    /// very large or subnormal pivots compare in scaled coordinates.
    #[inline]
    fn margin(&self, gp: f64, gq: f64) -> (f64, f64) {
        let det = self.s_det.abs();
        let available = self.scale * det;
        let (p, q, available) = if available.is_normal() && gp.max(gq) < f64::MAX * 0.25 {
            (gp, gq, available)
        } else {
            (gp * self.inv_s, gq * self.inv_s, det)
        };
        let a = self.s22.abs() * p + self.s21.abs() * q;
        let b = self.s21.abs() * p + self.s11.abs() * q;
        (available, a.max(b))
    }
}

/// Scalar Duff-Reid margin estimator used for O(1) doomed-partner pruning in KKT cached mode.
#[inline]
#[allow(clippy::too_many_arguments)]
fn dr_margin_scalar(
    d11: f64,
    d21: f64,
    d22: f64,
    gamma_p: f64,
    gamma_q: f64,
    eff_tol: f64,
    tol_p: f64,
    tol_q: f64,
) -> Option<f64> {
    if !gamma_p.is_finite() || !gamma_q.is_finite() {
        return None;
    }
    let trial = PairTrial::new(d11, d21, d22, eff_tol, tol_p, tol_q)?;
    let (rhs, denom) = trial.margin(gamma_p, gamma_q);
    Some(if denom == 0. { 1. } else { rhs / denom })
}

/// Precomputed scale-invariant 2x2 pivot block parameters.
#[derive(Clone, Copy, Debug)]
struct Scaled2x2 {
    d11: f64,
    d21: f64,
    d22: f64,
    inv_s: f64,
    s_det: f64,
    d_s11: f64,
    d_s21: f64,
    d_s22: f64,
    delicate: bool,
}

impl Scaled2x2 {
    // Dividing the coefficients by det before subtracting can corrupt
    // both multipliers of an almost rank-one pair. Compute the two
    // numerators accurately, then divide. APTP and commit must agree.
    #[inline]
    fn multipliers(self, w1: f64, w2: f64) -> (f64, f64) {
        let u = w1 * self.inv_s;
        let v = w2 * self.inv_s;
        if self.delicate {
            let a = self.d11 * self.inv_s;
            let b = self.d21 * self.inv_s;
            let d = self.d22 * self.inv_s;
            (
                super::pair::difference(d, u, b, v) / self.s_det,
                super::pair::difference(a, v, b, u) / self.s_det,
            )
        } else {
            (
                self.d_s22 * u - self.d_s21 * v,
                self.d_s11 * v - self.d_s21 * u,
            )
        }
    }
}

/// Evaluates whether the 2x2 block `(p, q)` is nonsingular, free of catastrophic cancellation,
/// and (when `check_threshold` is true) satisfies the exact Duff-Reid 2x2 threshold inequality
/// (or true APTP a posteriori rescue `|L| <= 1/u` when `verify_aposteriori` is true).
#[allow(clippy::too_many_arguments)]
fn evaluate_2x2_pivot(
    level: SimdLevel,
    col_p: &[f64],
    col_q: &[f64],
    k: usize,
    ld: usize,
    p: usize,
    q: usize,
    u: f64,
    eff_tol: f64,
    tol_p: f64,
    tol_q: f64,
    check_threshold: bool,
    verify_aposteriori: bool,
) -> Option<Scaled2x2> {
    let d11 = col_p[p];
    let d21 = col_p[q].midpoint(col_q[p]);
    let d22 = col_q[q];

    let trial = PairTrial::new(d11, d21, d22, eff_tol, tol_p, tol_q)?;
    let s_det = trial.s_det;
    let blk = Scaled2x2 {
        d11,
        d21,
        d22,
        inv_s: trial.inv_s,
        s_det,
        d_s11: trial.s11 / s_det,
        d_s21: trial.s21 / s_det,
        d_s22: trial.s22 / s_det,
        delicate: trial.delicate,
    };
    if !blk.d_s11.is_finite() || !blk.d_s21.is_finite() || !blk.d_s22.is_finite() {
        return None;
    }

    if check_threshold {
        let gamma_p = max_abs_excluding_two_level(level, col_p, k, ld, p, q);
        let gamma_q = max_abs_excluding_two_level(level, col_q, k, ld, p, q);
        if !gamma_p.is_finite() || !gamma_q.is_finite() {
            return None;
        }

        let (rhs, required) = trial.margin(gamma_p, gamma_q);
        let dr_ok = u * required <= rhs;

        if verify_aposteriori {
            // True APTP: Duff-Reid implies |L| <= 1/u by triangle inequality whenever gamma_p/q
            // are finite (verified above). Only when Duff-Reid fails do we run the exact O(ld)
            // a posteriori multiplier check to rescue valid KKT 2x2 pairs.
            if !dr_ok {
                let max_l = (1.0 / u) * (1.0 + 1e-12);
                for r in k..ld {
                    if r == p || r == q {
                        continue;
                    }
                    let (l1, l2) = blk.multipliers(col_p[r], col_q[r]);
                    if !l1.is_finite() || !l2.is_finite() || l1.abs() > max_l || l2.abs() > max_l {
                        return None;
                    }
                }
            }
        } else if !dr_ok {
            return None;
        }
    }

    Some(blk)
}

// ============================================================================
// Adaptive Paired-Slab + L3-Chunked Parallel Trailing Schur Update (B01)
// ============================================================================

#[allow(clippy::too_many_arguments)]
#[inline]
unsafe fn gemm_rect_l3_chunked(
    rm: usize,
    w: usize,
    k: usize,
    a_base: &[f64],
    lda: usize,
    b_base: &[f64],
    ldb: usize,
    c_base: *mut f64,
    ldc: usize,
) {
    if k <= 128 || rm <= L3_M_CHUNK {
        let rect_len = (w - 1) * ldc + rm;
        let c_rect = unsafe { std::slice::from_raw_parts_mut(c_base, rect_len) };
        gemm_nt_rect_sub(rm, w, k, a_base, lda, b_base, ldb, c_rect, ldc);
        return;
    }

    let mut i0 = 0usize;
    while i0 < rm {
        let im = (rm - i0).min(L3_M_CHUNK);
        let rect_len = (w - 1) * ldc + im;
        let c_rect = unsafe { std::slice::from_raw_parts_mut(c_base.add(i0), rect_len) };
        gemm_nt_rect_sub(im, w, k, &a_base[i0..], lda, b_base, ldb, c_rect, ldc);
        i0 += im;
    }
}

/// Share one packed pair of panels for an entire Schur update. The pool
/// lets idle DAG workers help an inner update and runs deeper calls inline.
#[allow(clippy::too_many_arguments)]
fn trailing_schur_update_opt(
    m: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    pool: Option<&DagThreadPool>,
    is_nested: bool,
) {
    if m == 0 || k == 0 {
        return;
    }

    let work_ok = k >= PARALLEL_K_THRESHOLD || (m >= 512 && m.saturating_mul(k) >= 4096);
    if let Some(pool) = pool
        && m >= PARALLEL_M_THRESHOLD
        && work_ok
        && pool.num_threads() > 1
    {
        if !is_nested
            || m >= 1024
            || (m >= 512 && k >= PARALLEL_K_THRESHOLD)
            || pool.has_idle_workers()
        {
            gemm_nt_lower_sub_par(m, k, a, lda, b, ldb, c, ldc, pool);
            return;
        }
    }

    if k > 128 && m > L3_M_CHUNK {
        let slab_w = MAX_SLAB_WIDTH;
        let base = c.as_mut_ptr();
        let mut j0 = 0usize;
        while j0 < m {
            let j1 = (j0 + slab_w).min(m);
            let w = j1 - j0;
            unsafe {
                let diag_len = (w - 1) * ldc + w;
                let c_diag = std::slice::from_raw_parts_mut(base.add(j0 * ldc + j0), diag_len);
                gemm_nt_lower_sub(w, k, &a[j0..], lda, &b[j0..], ldb, c_diag, ldc);
                if j1 < m {
                    let rm = m - j1;
                    gemm_rect_l3_chunked(
                        rm,
                        w,
                        k,
                        &a[j1..],
                        lda,
                        &b[j0..],
                        ldb,
                        base.add(j0 * ldc + j1),
                        ldc,
                    );
                }
            }
            j0 = j1;
        }
        return;
    }

    gemm_nt_lower_sub(m, k, a, lda, b, ldb, c, ldc);
}

// ============================================================================
// Small-Front Zero-Alloc Stack-Backed Micro-Factorizer (`ld <= SMALL_FAST_MAX`)
// ============================================================================

/// Lower triangular rank-one update.
/// `C[i, j] -= l[i] * w[j]` for `0 <= j <= i < m`.
#[inline]
fn small_rank1_lower(m: usize, l: &[f64], w: &[f64], c: &mut [f64], ldc: usize, simd: SimdLevel) {
    if m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd == SimdLevel::Avx512 {
        unsafe {
            small_rank_avx512::<false>(
                m,
                l.as_ptr(),
                l.as_ptr(),
                w.as_ptr(),
                w.as_ptr(),
                c.as_mut_ptr(),
                ldc,
            );
        }
        return;
    }
    let _ = simd;
    unsafe {
        let lp = l.as_ptr();
        let wp = w.as_ptr();
        let cp = c.as_mut_ptr();
        for j in 0..m {
            let wj = *wp.add(j);
            if wj == 0.0 {
                continue;
            }
            let cj = cp.add(j * ldc);
            for i in j..m {
                *cj.add(i) = (-*lp.add(i)).mul_add(wj, *cj.add(i));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
// Share each eight-row slice of L across all columns of its strip.
// Work up from the bottom. This leaves only the small top triangle
// masked at both ends. The fixed eight diagonal masks are unrolled.
// The caller supplies m values per active input and m columns of C
// with leading dimension ldc >= m. Only the lower triangle is read
// and written. The second input pair is unused for rank one.
#[target_feature(enable = "avx512f,fma")]
unsafe fn small_rank_avx512<const TWO: bool>(
    m: usize,
    l0: *const f64,
    l1: *const f64,
    w0: *const f64,
    w1: *const f64,
    c: *mut f64,
    ldc: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut end = m;
        while end >= 8 {
            let start = end - 8;
            let x = _mm512_loadu_pd(l0.add(start));
            let y = if TWO {
                _mm512_loadu_pd(l1.add(start))
            } else {
                x
            };
            for j in 0..start {
                let p = c.add(start + j * ldc);
                let z = _mm512_fnmadd_pd(x, _mm512_set1_pd(*w0.add(j)), _mm512_loadu_pd(p));
                let out = if TWO {
                    _mm512_fnmadd_pd(y, _mm512_set1_pd(*w1.add(j)), z)
                } else {
                    z
                };
                _mm512_storeu_pd(p, out);
            }
            // Diagonal block. Mask out entries above the diagonal.
            for k in 0..8 {
                let j = start + k;
                let p = c.add(start + j * ldc);
                let valid = 255u8 << k;
                let a = _mm512_set1_pd(*w0.add(j));
                let b = if TWO { _mm512_set1_pd(*w1.add(j)) } else { a };
                let z = _mm512_fnmadd_pd(x, a, _mm512_maskz_loadu_pd(valid, p));
                let out = if TWO { _mm512_fnmadd_pd(y, b, z) } else { z };
                _mm512_mask_storeu_pd(p, valid, out);
            }
            end = start;
        }
        if end != 0 {
            let mask = (1u8 << end) - 1;
            let x = _mm512_maskz_loadu_pd(mask, l0);
            let y = if TWO {
                _mm512_maskz_loadu_pd(mask, l1)
            } else {
                x
            };
            for j in 0..end {
                let p = c.add(j * ldc);
                let valid = mask & (255u8 << j);
                let z = _mm512_fnmadd_pd(
                    x,
                    _mm512_set1_pd(*w0.add(j)),
                    _mm512_maskz_loadu_pd(valid, p),
                );
                let out = if TWO {
                    _mm512_fnmadd_pd(y, _mm512_set1_pd(*w1.add(j)), z)
                } else {
                    z
                };
                _mm512_mask_storeu_pd(p, valid, out);
            }
        }
    }
}

/// Lower triangular rank-two update.
/// `C[i, j] -= l0[i] * w0[j] + l1[i] * w1[j]` for `0 <= j <= i < m`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn small_rank2_lower(
    m: usize,
    l0: &[f64],
    l1: &[f64],
    w0: &[f64],
    w1: &[f64],
    c: &mut [f64],
    ldc: usize,
    simd: SimdLevel,
) {
    if m == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if simd == SimdLevel::Avx512 {
        unsafe {
            small_rank_avx512::<true>(
                m,
                l0.as_ptr(),
                l1.as_ptr(),
                w0.as_ptr(),
                w1.as_ptr(),
                c.as_mut_ptr(),
                ldc,
            );
        }
        return;
    }
    let _ = simd;
    unsafe {
        let lp0 = l0.as_ptr();
        let lp1 = l1.as_ptr();
        let wp0 = w0.as_ptr();
        let wp1 = w1.as_ptr();
        let cp = c.as_mut_ptr();
        for j in 0..m {
            let a0 = *wp0.add(j);
            let a1 = *wp1.add(j);
            if a0 == 0.0 && a1 == 0.0 {
                continue;
            }
            let cj = cp.add(j * ldc);
            for i in j..m {
                let v = (-*lp0.add(i)).mul_add(a0, *cj.add(i));
                *cj.add(i) = (-*lp1.add(i)).mul_add(a1, v);
            }
        }
    }
}

#[inline]
fn gather_small_col(front: &[f64], ld: usize, k: usize, c: usize, out: &mut [f64]) {
    debug_assert!(k <= c && c < ld);
    for r in k..c {
        out[r] = front[r * ld + c];
    }
    out[c..ld].copy_from_slice(&front[c * ld + c..c * ld + ld]);
}

/// Applies a local permutation `col_order` (`col_order[new_pos] = old_pos`) in-place to the
/// first `k = col_order.len()` rows/columns of lower-triangular `front` and `front_rows` in
/// `O(k)` symmetric swaps. Silently skips if `col_order` is not a valid permutation of `0..k`.
#[inline]
fn apply_local_col_order(
    front: &mut [f64],
    front_rows: &mut [usize],
    gamma: &mut [f64],
    ld: usize,
    col_order: &[u16],
) {
    let k = col_order.len();
    if k <= 1 || k > ld {
        return;
    }
    if k <= SMALL_FAST_MAX {
        let mut orig_at = [0u16; SMALL_FAST_MAX];
        let mut pos_of = [0u16; SMALL_FAST_MAX];
        let mut seen = [false; SMALL_FAST_MAX];
        for i in 0..k {
            let v = col_order[i] as usize;
            if v >= k || seen[v] {
                return;
            }
            seen[v] = true;
            orig_at[i] = i as u16;
            pos_of[i] = i as u16;
        }
        for i in 0..k {
            let want = col_order[i] as usize;
            let cur_pos = pos_of[want] as usize;
            if cur_pos != i {
                swap_sym_lower(front, ld, i, cur_pos);
                front_rows.swap(i, cur_pos);
                gamma.swap(i, cur_pos);
                let displaced = orig_at[i] as usize;
                orig_at.swap(i, cur_pos);
                pos_of[want] = i as u16;
                pos_of[displaced] = cur_pos as u16;
            }
        }
    } else {
        let mut orig_at: Vec<u16> = (0..k as u16).collect();
        let mut pos_of: Vec<u16> = (0..k as u16).collect();
        let mut seen = vec![false; k];
        for &c in col_order {
            let v = c as usize;
            if v >= k || seen[v] {
                return;
            }
            seen[v] = true;
        }
        for i in 0..k {
            let want = col_order[i] as usize;
            let cur_pos = pos_of[want] as usize;
            if cur_pos != i {
                swap_sym_lower(front, ld, i, cur_pos);
                front_rows.swap(i, cur_pos);
                gamma.swap(i, cur_pos);
                let displaced = orig_at[i] as usize;
                orig_at.swap(i, cur_pos);
                pos_of[want] = i as u16;
                pos_of[displaced] = cur_pos as u16;
            }
        }
    }
}

/// Zero-heap-allocation, stack-backed right-looking LDL^T micro-factorizer for small fronts
/// (`ld <= SMALL_FAST_MAX`), writing `d_diag`, `d_sub`, and `pivot_type` directly into
/// caller-owned slices. Supports optional speculative `1x1`/`2x2` pivot-sequence replay across
/// consecutive IPM iterations with exact threshold verification and clean in-place fallback.
#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_front_small_into(
    front: &mut [f64],
    front_rows: &mut [usize],
    gamma: &mut [f64],
    ld: usize,
    n_elim_target: usize,
    is_root: bool,
    strategy: PivotStrategy,
    u: f64,
    small_pivot_tol: f64,
    static_reg: f64,
    pivot_hint: Option<PivotHintRef<'_>>,
    out_d_diag: &mut [f64],
    out_d_sub: &mut [f64],
    out_pivot_type: &mut [i8],
) -> SmallFrontStats {
    debug_assert!(ld <= SMALL_FAST_MAX && n_elim_target <= ld);
    debug_assert!(gamma.len() >= ld);
    debug_assert!(out_d_diag.len() >= n_elim_target);
    debug_assert!(out_d_sub.len() >= n_elim_target);
    debug_assert!(out_pivot_type.len() >= n_elim_target);
    if ld == 0 || n_elim_target == 0 {
        return SmallFrontStats::default();
    }

    let u = if u.is_finite() {
        u.clamp(1e-12, 0.5)
    } else {
        0.01
    };
    let small_pivot_tol = if small_pivot_tol.is_finite() {
        small_pivot_tol.max(0.0)
    } else {
        1e-12
    };
    let static_reg = if static_reg.is_finite() {
        static_reg.max(0.0)
    } else {
        0.0
    };
    let simd = active_simd_level();
    let cancel_scale = cancel_scale_from_tol(small_pivot_tol);
    let eff_tol = if small_pivot_tol > 0.0 {
        let front_scale = compute_front_scale_small(front, ld, n_elim_target);
        if front_scale > 0.0 {
            let scaled = small_pivot_tol * front_scale;
            if scaled.is_finite() {
                scaled
            } else {
                small_pivot_tol
            }
        } else {
            small_pivot_tol
        }
    } else {
        0.0
    };

    let mut w0 = [0.0f64; SMALL_FAST_MAX];
    let mut w1 = [0.0f64; SMALL_FAST_MAX];
    let mut col_s = [0.0f64; SMALL_FAST_MAX];

    let mut k = 0usize;
    let mut num_2x2 = 0usize;
    let mut num_zero = 0usize;
    let mut num_static_reg = 0usize;
    let mut pos_eigs = 0usize;
    let mut neg_eigs = 0usize;
    let mut zero_eigs = 0usize;

    struct SmallCtx<'a> {
        front: &'a mut [f64],
        front_rows: &'a mut [usize],
        gamma: &'a mut [f64],
        ld: usize,
        simd: SimdLevel,
        cancel_scale: f64,
        d_diag: &'a mut [f64],
        d_sub: &'a mut [f64],
        pivot_type: &'a mut [i8],
        w0: &'a mut [f64; SMALL_FAST_MAX],
        w1: &'a mut [f64; SMALL_FAST_MAX],
        col_s: &'a mut [f64; SMALL_FAST_MAX],
        k: &'a mut usize,
        num_2x2: &'a mut usize,
        num_zero: &'a mut usize,
        num_static_reg: &'a mut usize,
        pos_eigs: &'a mut usize,
        neg_eigs: &'a mut usize,
        zero_eigs: &'a mut usize,
    }

    impl SmallCtx<'_> {
        #[inline]
        fn swap_pos(&mut self, i: usize, j: usize) {
            if i != j {
                swap_sym_lower(self.front, self.ld, i, j);
                self.front_rows.swap(i, j);
                self.gamma.swap(i, j);
            }
        }

        #[inline]
        fn record_1x1(&mut self, d: f64) {
            let k = *self.k;
            self.d_diag[k] = d;
            self.d_sub[k] = 0.0;
            self.pivot_type[k] = 1;
            if d > 0.0 {
                *self.pos_eigs += 1;
            } else if d < 0.0 {
                *self.neg_eigs += 1;
            } else {
                *self.zero_eigs += 1;
            }
        }

        #[inline]
        fn commit_1x1_from_w(&mut self, cand: usize, use_w1: bool) {
            let k = *self.k;
            let ld = self.ld;
            if cand != k {
                self.swap_pos(k, cand);
                if use_w1 {
                    self.w1.swap(k, cand);
                } else {
                    self.w0.swap(k, cand);
                }
            }
            let d = if use_w1 { self.w1[k] } else { self.w0[k] };
            self.record_1x1(d);

            let f0 = k * ld;
            self.front[f0 + k] = 1.0;
            let m = ld - (k + 1);
            if m > 0 {
                let src = if use_w1 {
                    &self.w1[k + 1..ld]
                } else {
                    &self.w0[k + 1..ld]
                };
                let inv_d = 1.0 / d;
                if inv_d.is_finite() {
                    scale_w_to_l(src, &mut self.front[f0 + k + 1..f0 + ld], inv_d, self.simd);
                } else {
                    for r in 0..m {
                        self.front[f0 + k + 1 + r] = src[r] / d;
                    }
                }
                update_gamma_1x1(
                    &mut self.gamma[..ld],
                    k,
                    &self.front[f0 + k + 1..f0 + ld],
                    src,
                );
                let (left, right) = self.front.split_at_mut((k + 1) * ld);
                small_rank1_lower(
                    m,
                    &left[f0 + k + 1..f0 + ld],
                    src,
                    &mut right[k + 1..],
                    ld,
                    self.simd,
                );
            }
            *self.k += 1;
        }

        #[inline]
        fn commit_2x2_from_w(&mut self, p: usize, mut q: usize, blk: Scaled2x2) {
            let k = *self.k;
            let ld = self.ld;
            if p != k {
                self.swap_pos(k, p);
                self.w0.swap(k, p);
                self.w1.swap(k, p);
                if q == k {
                    q = p;
                }
            }
            if q != k + 1 {
                self.swap_pos(k + 1, q);
                self.w0.swap(k + 1, q);
                self.w1.swap(k + 1, q);
            }

            if blk.s_det < 0.0 {
                *self.pos_eigs += 1;
                *self.neg_eigs += 1;
            } else if blk.d11 + blk.d22 > 0.0 {
                *self.pos_eigs += 2;
            } else {
                *self.neg_eigs += 2;
            }

            self.d_diag[k] = blk.d11;
            self.d_diag[k + 1] = blk.d22;
            self.d_sub[k] = blk.d21;
            self.d_sub[k + 1] = 0.0;
            self.pivot_type[k] = 2;
            self.pivot_type[k + 1] = -2;
            *self.num_2x2 += 1;

            let f0 = k * ld;
            let f1 = (k + 1) * ld;
            self.front[f0 + k] = 1.0;
            self.front[f0 + k + 1] = 0.0;
            self.front[f1 + k + 1] = 1.0;

            let m = ld - (k + 2);
            if m > 0 {
                let (fl, fr) = self.front.split_at_mut(f1);
                let l0 = &mut fl[f0 + k + 2..f0 + ld];
                let l1 = &mut fr[k + 2..ld];
                let s0 = &self.w0[k + 2..ld];
                let s1 = &self.w1[k + 2..ld];
                for i in 0..m {
                    (l0[i], l1[i]) = blk.multipliers(s0[i], s1[i]);
                }
                update_gamma_2x2(&mut self.gamma[..ld], k, l0, l1, s0, s1);
                let (left, right) = self.front.split_at_mut((k + 2) * ld);
                small_rank2_lower(
                    m,
                    &left[f0 + k + 2..f0 + ld],
                    &left[f1 + k + 2..f1 + ld],
                    &self.w0[k + 2..ld],
                    &self.w1[k + 2..ld],
                    &mut right[k + 2..],
                    ld,
                    self.simd,
                );
            }
            *self.k += 2;
        }

        #[inline]
        fn commit_zero(&mut self) {
            let k = *self.k;
            let ld = self.ld;
            self.d_diag[k] = 0.0;
            self.d_sub[k] = 0.0;
            self.pivot_type[k] = 0;
            *self.num_zero += 1;
            *self.zero_eigs += 1;
            let f0 = k * ld;
            self.front[f0 + k] = 1.0;
            if k + 1 < ld {
                self.front[f0 + k + 1..f0 + ld].fill(0.0);
            }
            *self.k += 1;
        }

        fn run_passes(
            &mut self,
            n_elim_target: usize,
            strategy: PivotStrategy,
            u: f64,
            eff_tol: f64,
            static_reg: f64,
        ) {
            let ld = self.ld;
            let cs = self.cancel_scale;
            let max_l = if strategy == PivotStrategy::Aptp {
                (1.0 / u) * (1.0 + 1e-12)
            } else {
                1.0 / u
            };

            loop {
                let pass_start_k = *self.k;
                let mut active_end = n_elim_target;

                while *self.k < active_end {
                    let k = *self.k;
                    let f0 = k * ld;
                    let d = self.front[f0 + k];
                    let tol_k = pivot_tol_diag(eff_tol, cs, self.gamma[k]);
                    let m = ld - (k + 1);

                    // Fast optimistic 1x1 path (fused copy + scale + |L| <= max_l check).
                    if d.is_finite() && d.abs() > tol_k {
                        let inv_d = 1.0 / d;
                        if inv_d.is_finite() {
                            if m == 0 {
                                self.front[f0 + k] = 1.0;
                                self.record_1x1(d);
                                *self.k += 1;
                                continue;
                            }
                            let ok = fused_scale_copy_check(
                                &mut self.front[f0 + k + 1..f0 + ld],
                                &mut self.w0[k + 1..ld],
                                inv_d,
                                max_l,
                                self.simd,
                            );
                            if ok {
                                self.front[f0 + k] = 1.0;
                                self.record_1x1(d);
                                update_gamma_1x1(
                                    &mut self.gamma[..ld],
                                    k,
                                    &self.front[f0 + k + 1..f0 + ld],
                                    &self.w0[k + 1..ld],
                                );
                                let (left, right) = self.front.split_at_mut((k + 1) * ld);
                                small_rank1_lower(
                                    m,
                                    &left[f0 + k + 1..f0 + ld],
                                    &self.w0[k + 1..ld],
                                    &mut right[k + 1..],
                                    ld,
                                    self.simd,
                                );
                                *self.k += 1;
                                continue;
                            }
                            // Exact rollback: w0[k+1..ld] holds original front[f0+k+1..f0+ld].
                            self.front[f0 + k + 1..f0 + ld].copy_from_slice(&self.w0[k + 1..ld]);
                            self.w0[k] = d;
                        } else {
                            self.w0[k..ld].copy_from_slice(&self.front[f0 + k..f0 + ld]);
                        }
                    } else {
                        self.w0[k..ld].copy_from_slice(&self.front[f0 + k..f0 + ld]);
                    }

                    let a_kk = self.w0[k];
                    let max_col = if m > 0 {
                        max_abs_slice(self.simd, &self.w0[k + 1..ld])
                    } else {
                        0.0
                    };

                    // Immediate decoupled zero-column commit.
                    if is_decoupled_zero_col_gamma(
                        self.w0, k, ld, k, a_kk, max_col, eff_tol, cs, self.gamma,
                    ) {
                        if static_reg > 0.0 {
                            let a_val = if a_kk.is_finite() { a_kk } else { 0.0 };
                            self.w0[k] = if a_val < 0.0 {
                                a_val - static_reg
                            } else {
                                a_val + static_reg
                            };
                            *self.num_static_reg += 1;
                            self.commit_1x1_from_w(k, false);
                        } else {
                            self.commit_zero();
                        }
                        continue;
                    }

                    // Exact 1x1 fallback (covers tiny d where 1/d overflowed or 1-ULP boundary).
                    if passes_1x1_for_strategy(self.w0, k, ld, k, a_kk, max_col, strategy, u, tol_k)
                    {
                        self.commit_1x1_from_w(k, false);
                        continue;
                    }

                    // 2x2 / partner search (BK / Rook / APTP).
                    let accepted = if k + 1 < active_end {
                        match strategy {
                            PivotStrategy::BunchKaufman => {
                                if let Some((r, off_kr)) =
                                    argmax_in_range_excl(self.w0, k, active_end, k)
                                    && off_kr
                                        > pivot_tol_pair(eff_tol, cs, self.gamma[k], self.gamma[r])
                                {
                                    gather_small_col(self.front, ld, k, r, self.w1);
                                    let a_rr = self.w1[r];
                                    let max_r =
                                        max_abs_excluding_level(self.simd, self.w1, k, ld, r);
                                    let tol_r = pivot_tol_diag(eff_tol, cs, self.gamma[r]);
                                    if passes_1x1_threshold(a_rr, max_r, u, tol_r) {
                                        self.commit_1x1_from_w(r, true);
                                        true
                                    } else if let Some(blk) = evaluate_2x2_pivot(
                                        self.simd, self.w0, self.w1, k, ld, k, r, u, eff_tol,
                                        tol_k, tol_r, true, false,
                                    ) {
                                        self.commit_2x2_from_w(k, r, blk);
                                        true
                                    } else {
                                        false
                                    }
                                } else {
                                    false
                                }
                            }
                            PivotStrategy::Rook => {
                                let mut i = k;
                                let max_steps = (active_end - k).min(ROOK_MAX_STEPS);
                                let mut ok = false;
                                for _ in 0..max_steps {
                                    let Some((r, off_ir)) =
                                        argmax_in_range_excl(self.w0, k, active_end, i)
                                    else {
                                        break;
                                    };
                                    if off_ir
                                        <= pivot_tol_pair(eff_tol, cs, self.gamma[i], self.gamma[r])
                                    {
                                        break;
                                    }
                                    gather_small_col(self.front, ld, k, r, self.w1);
                                    let a_rr = self.w1[r];
                                    let max_r =
                                        max_abs_excluding_level(self.simd, self.w1, k, ld, r);
                                    let tol_i = pivot_tol_diag(eff_tol, cs, self.gamma[i]);
                                    let tol_r = pivot_tol_diag(eff_tol, cs, self.gamma[r]);
                                    if passes_1x1_threshold(a_rr, max_r, u, tol_r) {
                                        self.commit_1x1_from_w(r, true);
                                        ok = true;
                                        break;
                                    }
                                    if let Some(blk) = evaluate_2x2_pivot(
                                        self.simd, self.w0, self.w1, k, ld, i, r, u, eff_tol,
                                        tol_i, tol_r, true, false,
                                    ) {
                                        self.commit_2x2_from_w(i, r, blk);
                                        ok = true;
                                        break;
                                    }
                                    if max_r.is_finite() && off_ir < max_r {
                                        std::mem::swap(self.w0, self.w1);
                                        i = r;
                                    } else {
                                        break;
                                    }
                                }
                                ok
                            }
                            PivotStrategy::Aptp => {
                                if let Some((r, off_kr)) =
                                    argmax_in_range_excl(self.w0, k, active_end, k)
                                    && off_kr
                                        > pivot_tol_pair(eff_tol, cs, self.gamma[k], self.gamma[r])
                                {
                                    gather_small_col(self.front, ld, k, r, self.w1);
                                    let tol_r = pivot_tol_diag(eff_tol, cs, self.gamma[r]);
                                    if let Some(blk) = evaluate_2x2_pivot(
                                        self.simd, self.w0, self.w1, k, ld, k, r, u, eff_tol,
                                        tol_k, tol_r, true, true,
                                    ) {
                                        self.commit_2x2_from_w(k, r, blk);
                                        true
                                    } else {
                                        let a_rr = self.w1[r];
                                        let max_r =
                                            max_abs_excluding_level(self.simd, self.w1, k, ld, r);
                                        if passes_1x1_for_strategy(
                                            self.w1,
                                            k,
                                            ld,
                                            r,
                                            a_rr,
                                            max_r,
                                            PivotStrategy::Aptp,
                                            u,
                                            tol_r,
                                        ) {
                                            self.commit_1x1_from_w(r, true);
                                            true
                                        } else if let Some((s, off_rs)) =
                                            argmax_in_range_excl(self.w1, k, active_end, r)
                                            && s != k
                                            && off_rs > off_kr
                                            && off_rs
                                                > pivot_tol_pair(
                                                    eff_tol,
                                                    cs,
                                                    self.gamma[r],
                                                    self.gamma[s],
                                                )
                                        {
                                            gather_small_col(self.front, ld, k, s, self.col_s);
                                            let a_ss = self.col_s[s];
                                            let max_s = max_abs_excluding_level(
                                                self.simd, self.col_s, k, ld, s,
                                            );
                                            let tol_s = pivot_tol_diag(eff_tol, cs, self.gamma[s]);
                                            if passes_1x1_for_strategy(
                                                self.col_s,
                                                k,
                                                ld,
                                                s,
                                                a_ss,
                                                max_s,
                                                PivotStrategy::Aptp,
                                                u,
                                                tol_s,
                                            ) {
                                                std::mem::swap(self.w1, self.col_s);
                                                self.commit_1x1_from_w(s, true);
                                                true
                                            } else if let Some(blk) = evaluate_2x2_pivot(
                                                self.simd, self.w1, self.col_s, k, ld, r, s, u,
                                                eff_tol, tol_r, tol_s, true, true,
                                            ) {
                                                std::mem::swap(self.w0, self.w1);
                                                std::mem::swap(self.w1, self.col_s);
                                                self.commit_2x2_from_w(r, s, blk);
                                                true
                                            } else {
                                                false
                                            }
                                        } else {
                                            false
                                        }
                                    }
                                } else {
                                    false
                                }
                            }
                        }
                    } else {
                        false
                    };

                    if !accepted {
                        let target = active_end - 1;
                        self.swap_pos(k, target);
                        active_end -= 1;
                    }
                }

                if *self.k >= n_elim_target || *self.k == pass_start_k {
                    break;
                }
            }
        }
        fn replay_hint(
            &mut self,
            n_elim_target: usize,
            hint: PivotHintRef<'_>,
            strategy: PivotStrategy,
            u: f64,
            eff_tol: f64,
        ) {
            if hint.pivot_type.len() != n_elim_target {
                return;
            }
            if !hint.col_order.is_empty() {
                if hint.col_order.len() != n_elim_target {
                    return;
                }
                apply_local_col_order(
                    self.front,
                    self.front_rows,
                    self.gamma,
                    self.ld,
                    hint.col_order,
                );
            }
            let ld = self.ld;
            let cs = self.cancel_scale;
            let verify_ap = strategy == PivotStrategy::Aptp;
            let max_l = if verify_ap {
                (1.0 / u) * (1.0 + 1e-12)
            } else {
                1.0 / u
            };

            while *self.k < n_elim_target {
                let k = *self.k;
                match hint.pivot_type[k] {
                    1 => {
                        let f0 = k * ld;
                        let d = self.front[f0 + k];
                        let tol_k = pivot_tol_diag(eff_tol, cs, self.gamma[k]);
                        let m = ld - (k + 1);
                        if d.is_finite() && d.abs() > tol_k {
                            let inv_d = 1.0 / d;
                            if inv_d.is_finite() {
                                if m == 0 {
                                    self.front[f0 + k] = 1.0;
                                    self.record_1x1(d);
                                    *self.k += 1;
                                    continue;
                                }
                                let ok = fused_scale_copy_check(
                                    &mut self.front[f0 + k + 1..f0 + ld],
                                    &mut self.w0[k + 1..ld],
                                    inv_d,
                                    max_l,
                                    self.simd,
                                );
                                if ok {
                                    self.front[f0 + k] = 1.0;
                                    self.record_1x1(d);
                                    update_gamma_1x1(
                                        &mut self.gamma[..ld],
                                        k,
                                        &self.front[f0 + k + 1..f0 + ld],
                                        &self.w0[k + 1..ld],
                                    );
                                    let (left, right) = self.front.split_at_mut((k + 1) * ld);
                                    small_rank1_lower(
                                        m,
                                        &left[f0 + k + 1..f0 + ld],
                                        &self.w0[k + 1..ld],
                                        &mut right[k + 1..],
                                        ld,
                                        self.simd,
                                    );
                                    *self.k += 1;
                                    continue;
                                }
                                self.front[f0 + k + 1..f0 + ld]
                                    .copy_from_slice(&self.w0[k + 1..ld]);
                            }
                        }
                        break;
                    }
                    2 if k + 1 < n_elim_target && hint.pivot_type[k + 1] == -2 => {
                        gather_small_col(self.front, ld, k, k, self.w0);
                        gather_small_col(self.front, ld, k, k + 1, self.w1);
                        let tol_k = pivot_tol_diag(eff_tol, cs, self.gamma[k]);
                        let tol_k1 = pivot_tol_diag(eff_tol, cs, self.gamma[k + 1]);
                        if let Some(blk) = evaluate_2x2_pivot(
                            self.simd,
                            self.w0,
                            self.w1,
                            k,
                            ld,
                            k,
                            k + 1,
                            u,
                            eff_tol,
                            tol_k,
                            tol_k1,
                            true,
                            verify_ap,
                        ) {
                            self.commit_2x2_from_w(k, k + 1, blk);
                            continue;
                        }
                        break;
                    }
                    _ => break,
                }
            }
        }
    }

    let mut ctx = SmallCtx {
        front,
        front_rows,
        gamma,
        ld,
        simd,
        cancel_scale,
        d_diag: out_d_diag,
        d_sub: out_d_sub,
        pivot_type: out_pivot_type,
        w0: &mut w0,
        w1: &mut w1,
        col_s: &mut col_s,
        k: &mut k,
        num_2x2: &mut num_2x2,
        num_zero: &mut num_zero,
        num_static_reg: &mut num_static_reg,
        pos_eigs: &mut pos_eigs,
        neg_eigs: &mut neg_eigs,
        zero_eigs: &mut zero_eigs,
    };

    if let Some(hint) = pivot_hint {
        ctx.replay_hint(n_elim_target, hint, strategy, u, eff_tol);
    }

    if *ctx.k < n_elim_target {
        ctx.run_passes(n_elim_target, strategy, u, eff_tol, static_reg);
    }

    // Root Phase 2 & 3 fallback (identical cascade to FrontState::finish_root_remaining).
    if is_root && *ctx.k < n_elim_target {
        let u_loose = (u * 1e-3).max(1e-10).min(u);
        ctx.run_passes(n_elim_target, strategy, u_loose, eff_tol, static_reg);

        while *ctx.k < n_elim_target {
            let cur_k = *ctx.k;
            let mut best_diag_idx = cur_k;
            let mut best_diag = -1.0f64;
            for i in cur_k..n_elim_target {
                let v = ctx.front[i * ld + i].abs();
                let tol_i = pivot_tol_diag(eff_tol, cancel_scale, ctx.gamma[i]);
                if v.is_finite() && v > tol_i && v > best_diag {
                    best_diag = v;
                    best_diag_idx = i;
                }
            }

            let mut best_p = cur_k;
            let mut best_q = cur_k;
            let mut best_off = -1.0f64;
            for p in cur_k..n_elim_target {
                let col_off = p * ld;
                let gp = ctx.gamma[p];
                for q in (p + 1)..n_elim_target {
                    let v = ctx.front[col_off + q].abs();
                    let tol_pq = pivot_tol_pair(eff_tol, cancel_scale, gp, ctx.gamma[q]);
                    if v.is_finite() && v > tol_pq && v > best_off {
                        best_off = v;
                        best_p = p;
                        best_q = q;
                    }
                }
            }

            if best_diag > 0.0 && best_diag >= best_off {
                gather_small_col(ctx.front, ld, cur_k, best_diag_idx, ctx.w0);
                ctx.commit_1x1_from_w(best_diag_idx, false);
                continue;
            }

            if best_off > 0.0 {
                gather_small_col(ctx.front, ld, cur_k, best_p, ctx.w0);
                gather_small_col(ctx.front, ld, cur_k, best_q, ctx.w1);
                let tol_p = pivot_tol_diag(eff_tol, cancel_scale, ctx.gamma[best_p]);
                let tol_q = pivot_tol_diag(eff_tol, cancel_scale, ctx.gamma[best_q]);
                if let Some(blk) = evaluate_2x2_pivot(
                    simd, ctx.w0, ctx.w1, cur_k, ld, best_p, best_q, u_loose, eff_tol, tol_p,
                    tol_q, false, false,
                ) {
                    ctx.commit_2x2_from_w(best_p, best_q, blk);
                    continue;
                }
                if best_diag > 0.0 {
                    gather_small_col(ctx.front, ld, cur_k, best_diag_idx, ctx.w0);
                    ctx.commit_1x1_from_w(best_diag_idx, false);
                    continue;
                }
            }

            if best_diag <= 0.0 && best_off <= 0.0 {
                if static_reg > 0.0 {
                    while *ctx.k < n_elim_target {
                        let c = *ctx.k;
                        gather_small_col(ctx.front, ld, c, c, ctx.w0);
                        let a_cc = if ctx.w0[c].is_finite() {
                            ctx.w0[c]
                        } else {
                            0.0
                        };
                        ctx.w0[c] = if a_cc < 0.0 {
                            a_cc - static_reg
                        } else {
                            a_cc + static_reg
                        };
                        *ctx.num_static_reg += 1;
                        ctx.commit_1x1_from_w(c, false);
                    }
                } else {
                    while *ctx.k < n_elim_target {
                        ctx.commit_zero();
                    }
                }
                break;
            }

            if static_reg > 0.0 {
                gather_small_col(ctx.front, ld, cur_k, cur_k, ctx.w0);
                let a_kk = if ctx.w0[cur_k].is_finite() {
                    ctx.w0[cur_k]
                } else {
                    0.0
                };
                ctx.w0[cur_k] = if a_kk < 0.0 {
                    a_kk - static_reg
                } else {
                    a_kk + static_reg
                };
                *ctx.num_static_reg += 1;
                ctx.commit_1x1_from_w(cur_k, false);
            } else {
                ctx.commit_zero();
            }
        }
    }

    let nelim = k;
    debug_assert_eq!(pos_eigs + neg_eigs + zero_eigs, nelim);
    debug_assert!(!is_root || nelim == n_elim_target);

    SmallFrontStats {
        nelim,
        num_2x2,
        num_delayed: n_elim_target - nelim,
        num_zero,
        num_static_reg,
        pos_eigs,
        neg_eigs,
        zero_eigs,
    }
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_front_small_buffered(
    front: &mut [f64],
    front_rows: &mut [usize],
    gamma: &mut [f64],
    ld: usize,
    n_elim_target: usize,
    is_root: bool,
    strategy: PivotStrategy,
    u: f64,
    small_pivot_tol: f64,
    static_reg: f64,
    pivot_hint: Option<PivotHintRef<'_>>,
    mut d_diag: Vec<f64>,
    mut d_sub: Vec<f64>,
    mut pivot_type: Vec<i8>,
) -> FrontFactorResult {
    d_diag.resize(n_elim_target, 0.0);
    d_sub.resize(n_elim_target, 0.0);
    pivot_type.resize(n_elim_target, 0);
    let st = factor_front_small_into(
        front,
        front_rows,
        gamma,
        ld,
        n_elim_target,
        is_root,
        strategy,
        u,
        small_pivot_tol,
        static_reg,
        pivot_hint,
        &mut d_diag[..n_elim_target],
        &mut d_sub[..n_elim_target],
        &mut pivot_type[..n_elim_target],
    );
    d_diag.truncate(st.nelim);
    d_sub.truncate(st.nelim);
    pivot_type.truncate(st.nelim);
    FrontFactorResult {
        nelim: st.nelim,
        local_perm: Vec::new(),
        d_diag,
        d_sub,
        pivot_type,
        num_2x2: st.num_2x2,
        num_delayed: st.num_delayed,
        num_zero: st.num_zero,
        num_static_reg: st.num_static_reg,
        pos_eigs: st.pos_eigs,
        neg_eigs: st.neg_eigs,
        zero_eigs: st.zero_eigs,
    }
}

// ============================================================================
// Single-Column Fast Path (`n_elim_target == 1`, B12)
// ============================================================================

/// Zero-workspace-allocation fast path when `n_elim_target == 1`.
/// Covers leaf / 1-column supernodes with stack-backed `W` for `ld <= 65`.
/// Falls back cleanly to `FrontState` on zero/tiny/NaN/violating pivots.
#[inline]
#[allow(clippy::too_many_arguments)]
fn try_single_col_fast_path(
    front: &mut [f64],
    gamma: &mut [f64],
    ld: usize,
    u: f64,
    eff_tol: f64,
    cancel_scale: f64,
    simd: SimdLevel,
) -> Option<FrontFactorResult> {
    let d = front[0];
    let tol_0 = pivot_tol_diag(eff_tol, cancel_scale, gamma[0]);
    if !d.is_finite() || d.abs() <= tol_0 {
        return None;
    }
    let inv_d = 1.0 / d;
    if !inv_d.is_finite() {
        return None;
    }

    let m = ld - 1;
    let max_l = 1.0 / u;

    if m == 0 {
        front[0] = 1.0;
        let (pos, neg) = if d > 0.0 { (1, 0) } else { (0, 1) };
        return Some(FrontFactorResult {
            nelim: 1,
            local_perm: Vec::new(),
            d_diag: vec![d],
            d_sub: vec![0.0],
            pivot_type: vec![1],
            num_2x2: 0,
            num_delayed: 0,
            num_zero: 0,
            num_static_reg: 0,
            pos_eigs: pos,
            neg_eigs: neg,
            zero_eigs: 0,
        });
    }

    if m <= 64 {
        let mut w_stack = [0.0f64; 64];
        let w_slice = &mut w_stack[..m];
        let ok = fused_scale_copy_check(&mut front[1..ld], w_slice, inv_d, max_l, simd);
        if !ok {
            front[1..ld].copy_from_slice(w_slice);
            return None;
        }
        front[0] = 1.0;
        update_gamma_1x1(&mut gamma[..ld], 0, &front[1..ld], w_slice);
        let (left, right) = front.split_at_mut(ld);
        small_rank1_lower(m, &left[1..ld], w_slice, &mut right[1..], ld, simd);
    } else {
        let mut guard = ScratchGuard::take();
        guard.0.ensure_w(m);
        let w_slice = &mut guard.0.w_buf[..m];
        let ok = fused_scale_copy_check(&mut front[1..ld], w_slice, inv_d, max_l, simd);
        if !ok {
            front[1..ld].copy_from_slice(w_slice);
            return None;
        }
        front[0] = 1.0;
        update_gamma_1x1(&mut gamma[..ld], 0, &front[1..ld], w_slice);
        let (left, right) = front.split_at_mut(ld);
        rank1_lower_fast(m, &left[1..ld], w_slice, &mut right[1..], ld, simd);
    }

    let (pos, neg) = if d > 0.0 { (1, 0) } else { (0, 1) };
    Some(FrontFactorResult {
        nelim: 1,
        local_perm: Vec::new(),
        d_diag: vec![d],
        d_sub: vec![0.0],
        pivot_type: vec![1],
        num_2x2: 0,
        num_delayed: 0,
        num_zero: 0,
        num_static_reg: 0,
        pos_eigs: pos,
        neg_eigs: neg,
        zero_eigs: 0,
    })
}

// ============================================================================
// Pure Definite (SPD / NSD) No-Swap Blocked LDL^T Fast Path (B12 + B01 NB_OUTER)
// ============================================================================

/// Checks if all `n_elim_target` initial diagonals in `front` are finite, strictly larger
/// than their per-pivot tolerance, and share the exact same sign (`+1.0` for SPD, `-1.0` for NSD).
#[inline]
fn check_all_diag_same_sign(
    front: &[f64],
    gamma: &[f64],
    ld: usize,
    n_elim_target: usize,
    tol: f64,
    cancel_scale: f64,
) -> Option<f64> {
    if n_elim_target == 0 {
        return None;
    }
    let d0 = front[0];
    if !d0.is_finite() || d0.abs() <= pivot_tol_diag(tol, cancel_scale, gamma[0]) {
        return None;
    }
    let sign = if d0 > 0.0 { 1.0 } else { -1.0 };
    for j in 1..n_elim_target {
        let dj = front[j * ld + j];
        if !dj.is_finite() || dj * sign <= pivot_tol_diag(tol, cancel_scale, gamma[j]) {
            return None;
        }
    }
    Some(sign)
}

/// Applies BLAS-3 rank-`(s1 - s0)` update from sub-block `[s0..s1)` to the remaining columns
/// `[s1..p1)` of the active panel `[p0..p1)`. Parallelizes the bottom rectangle across row bands
/// on large fronts when `pool` is provided.
#[inline]
#[allow(clippy::too_many_arguments)]
fn update_remaining_panel_blas3(
    front: &mut [f64],
    w_buf: &[f64],
    ld: usize,
    w_ld: usize,
    p0: usize,
    p1: usize,
    s0: usize,
    s1: usize,
    pool: Option<&DagThreadPool>,
    is_nested: bool,
) {
    let sub_w = s1 - s0;
    let rem_p = p1 - s1;
    let w_off = (s0 - p0) * w_ld;
    let (left, right) = front.split_at_mut(s1 * ld);

    gemm_nt_lower_sub(
        rem_p,
        sub_w,
        &left[s0 * ld + s1..],
        ld,
        &w_buf[w_off + s1..],
        w_ld,
        &mut right[s1..],
        ld,
    );

    let bot_m = ld - p1;
    if bot_m > 0 {
        if let Some(pool) = pool
            && bot_m >= 512
            && rem_p >= 16
            && bot_m.saturating_mul(rem_p) >= 16_384
            && nested_should_par(pool, is_nested, bot_m, 1024)
        {
            let level = active_simd_level();
            let a = &left[s0 * ld + p1..];
            let b = &w_buf[w_off + s1..];
            let c = SyncMutPtr(right[p1..].as_mut_ptr());
            pool.parallel_for_nested(bot_m.div_ceil(PBUF_BAND_ROWS), |i| {
                let row = i * PBUF_BAND_ROWS;
                let rows = PBUF_BAND_ROWS.min(bot_m - row);
                // SAFETY: each worker owns [row, row+rows) in the rem_p
                // columns, all below p1 in the ld by ld front. A mutable
                // slice spanning those strided columns would also borrow
                // the gaps, which belong to other workers.
                unsafe {
                    dispatch_rect_raw(
                        level,
                        rows,
                        rem_p,
                        sub_w,
                        a.as_ptr().add(row),
                        ld,
                        b.as_ptr(),
                        w_ld,
                        c.as_ptr().add(row),
                        ld,
                    );
                }
            });
            return;
        }

        gemm_nt_rect_sub(
            bot_m,
            rem_p,
            sub_w,
            &left[s0 * ld + p1..],
            ld,
            &w_buf[w_off + s1..],
            w_ld,
            &mut right[p1..],
            ld,
        );
    }
}

/// Flushes completed work `[p0..s0)` (into `[p1..ld)`) and `[s0..k)` (into `[flush_start..ld)`).
#[inline]
#[allow(clippy::too_many_arguments)]
fn flush_partial_subblock_from(
    front: &mut [f64],
    w_buf: &[f64],
    ld: usize,
    w_ld: usize,
    p0: usize,
    p1: usize,
    s0: usize,
    k: usize,
    flush_start: usize,
    pool: Option<&DagThreadPool>,
    is_nested: bool,
) {
    if s0 > p0 && p1 < ld {
        let (left, right) = front.split_at_mut(p1 * ld);
        trailing_schur_update_opt(
            ld - p1,
            s0 - p0,
            &left[p0 * ld + p1..],
            ld,
            &w_buf[p1..],
            w_ld,
            &mut right[p1..],
            ld,
            pool,
            is_nested,
        );
    }
    if k > s0 && flush_start < ld {
        let (left, right) = front.split_at_mut(flush_start * ld);
        trailing_schur_update_opt(
            ld - flush_start,
            k - s0,
            &left[s0 * ld + flush_start..],
            ld,
            &w_buf[(s0 - p0) * w_ld + flush_start..],
            w_ld,
            &mut right[flush_start..],
            ld,
            pool,
            is_nested,
        );
    }
}

// Solve four neighboring columns together. Each previously computed L
// vector contributes to all four W columns, in pivot order, before
// the four triangular pivots and their cancellation bounds are applied.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn solve_tile_avx512(
    a: *const f64,
    ld: usize,
    w_out: *mut f64,
    l_out: *mut f64,
    stride: usize,
    w: &[[f64; 24]; 24],
    inv: &[f64; 24],
    max_l: f64,
    width: usize,
    len: usize,
    gamma: *const f64,
    g_out: *mut f64,
) -> bool {
    use std::arch::x86_64::*;
    debug_assert!(width.is_multiple_of(4) && len.is_multiple_of(16));
    unsafe {
        let abs = _mm512_set1_epi64(i64::MAX);
        let limit = _mm512_set1_pd(max_l.min(f64::MAX));
        let mut bad: __mmask8 = 0;
        for r in (0..len).step_by(16) {
            let mut g0 = _mm512_loadu_pd(gamma.add(r));
            let mut g1 = _mm512_loadu_pd(gamma.add(r + 8));
            for j in (0..width).step_by(4) {
                let mut x = [_mm512_setzero_pd(); 4];
                let mut y = x;
                for c in 0..4 {
                    let p = a.add((j + c) * ld + r);
                    x[c] = _mm512_loadu_pd(p);
                    y[c] = _mm512_loadu_pd(p.add(8));
                }
                for q in 0..j {
                    let p = l_out.add(q * stride + r);
                    let prev0 = _mm512_loadu_pd(p);
                    let prev1 = _mm512_loadu_pd(p.add(8));
                    for c in 0..4 {
                        let z = _mm512_set1_pd(w[j + c][q]);
                        x[c] = _mm512_fnmadd_pd(prev0, z, x[c]);
                        y[c] = _mm512_fnmadd_pd(prev1, z, y[c]);
                    }
                }
                for c in 0..4 {
                    let off = (j + c) * stride + r;
                    let vi = _mm512_set1_pd(inv[j + c]);
                    let lx = _mm512_mul_pd(x[c], vi);
                    let ly = _mm512_mul_pd(y[c], vi);
                    _mm512_storeu_pd(w_out.add(off), x[c]);
                    _mm512_storeu_pd(w_out.add(off + 8), y[c]);
                    _mm512_storeu_pd(l_out.add(off), lx);
                    _mm512_storeu_pd(l_out.add(off + 8), ly);
                    let mag =
                        |z| _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(z), abs));
                    bad |= _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(mag(lx), limit);
                    bad |= _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(mag(ly), limit);
                    g0 = _mm512_add_pd(g0, mag(_mm512_mul_pd(x[c], lx)));
                    g1 = _mm512_add_pd(g1, mag(_mm512_mul_pd(y[c], ly)));
                    for t in c + 1..4 {
                        let z = _mm512_set1_pd(w[j + t][j + c]);
                        x[t] = _mm512_fnmadd_pd(lx, z, x[t]);
                        y[t] = _mm512_fnmadd_pd(ly, z, y[t]);
                    }
                }
            }
            _mm512_storeu_pd(g_out.add(r), g0);
            _mm512_storeu_pd(g_out.add(r + 8), g1);
        }
        bad == 0
    }
}

/// Speculate on a diagonal tile, then solve its below-diagonal rows in
/// independent bands. Stage both L and W = L D until every multiplier
/// passes the threshold. On rejection the input front and gamma are intact
/// and the ordinary column search resumes at the same pivot.
#[allow(clippy::too_many_arguments)]
fn try_diagonal_tile(
    front: &mut [f64],
    gamma: &mut [f64],
    scratch: &mut PanelScratch,
    diag: &mut Vec<f64>,
    ld: usize,
    w_ld: usize,
    p0: usize,
    start: usize,
    end: usize,
    sign: f64,
    max_l: f64,
    eff_tol: f64,
    cancel_scale: f64,
    pool: &DagThreadPool,
    simd: SimdLevel,
) -> bool {
    const TILE: usize = 24;
    let width = end - start;
    assert!(width <= TILE && end <= ld && start >= p0);
    let mut l = [[0.0_f64; TILE]; TILE];
    let mut w = [[0.0_f64; TILE]; TILE];
    let mut d = [0.0; TILE];
    let mut inv = [0.0; TILE];
    for j in 0..width {
        let k = start + j;
        let mut v = front[k * ld + k];
        let mut g = gamma[k];
        for q in 0..j {
            let term: f64 = l[j][q] * w[j][q];
            v -= term;
            g += term.abs();
        }
        let tol = pivot_tol_diag(eff_tol, cancel_scale, g);
        if !v.is_finite() || !(v * sign > tol) {
            return false;
        }
        d[j] = v;
        inv[j] = v.recip();
        if !inv[j].is_finite() {
            return false;
        }
        for i in j + 1..width {
            let mut t = front[k * ld + start + i];
            for q in 0..j {
                t = if simd == SimdLevel::Avx512 {
                    (-l[i][q]).mul_add(w[j][q], t)
                } else {
                    t - l[i][q] * w[j][q]
                };
            }
            w[i][j] = t;
            l[i][j] = t * inv[j];
            if !l[i][j].is_finite() || l[i][j].abs() > max_l {
                return false;
            }
        }
    }

    let use_simd =
        cfg!(target_arch = "x86_64") && simd == SimdLevel::Avx512 && width.is_multiple_of(4);
    let last = if use_simd { ld - (ld - end) % 16 } else { end };
    scratch.ensure_two_level(w_ld, width, if use_simd { ld } else { 0 });
    #[cfg(target_arch = "x86_64")]
    let gp = SyncMutPtr(scratch.p_buf.as_mut_ptr());
    let base = (start - p0) * w_ld;
    let w_buf = &mut scratch.w_buf[base..base + width * w_ld];
    let l_buf = &mut scratch.l_inner[..width * w_ld];
    let wp = SyncMutPtr(w_buf.as_mut_ptr());
    let lp = SyncMutPtr(l_buf.as_mut_ptr());
    let ok = AtomicBool::new(true);
    pool.parallel_for_nested((ld - end).div_ceil(PBUF_BAND_ROWS), |band| {
        let row = end + band * PBUF_BAND_ROWS;
        let len = (ld - row).min(PBUF_BAND_ROWS);
        let bulk = last.saturating_sub(row).min(len);
        // SAFETY: bulk is a multiple of 16 contained in this worker's
        // disjoint row band. L, W and the gamma scratch have independent
        // allocations. All source columns are read-only until commit.
        #[cfg(target_arch = "x86_64")]
        if bulk > 0
            && !unsafe {
                solve_tile_avx512(
                    front.as_ptr().add(start * ld + row),
                    ld,
                    wp.as_ptr().add(row),
                    lp.as_ptr().add(row),
                    w_ld,
                    &w,
                    &inv,
                    max_l,
                    width,
                    bulk,
                    gamma.as_ptr().add(row),
                    gp.as_ptr().add(row),
                )
            }
        {
            ok.store(false, AtomicOrdering::Relaxed);
            return;
        }
        if len == bulk {
            return;
        }
        let len = len - bulk;
        let row = row + bulk;
        let mut prev = [std::ptr::null(); TILE];
        for j in 0..width {
            // SAFETY: the two staging panels are distinct, with w_ld >= ld.
            // Each worker reads only its previously written rows, and writes
            // only [row,row+len) of its own column in each staging panel.
            unsafe {
                let col = lp.as_ptr().add(j * w_ld + row);
                if !fused_src_gemv_scale_check(
                    front.as_ptr().add((start + j) * ld + row),
                    wp.as_ptr().add(j * w_ld + row),
                    col,
                    len,
                    &prev[..j],
                    &w[j][..j],
                    inv[j],
                    max_l,
                    simd,
                ) {
                    ok.store(false, AtomicOrdering::Relaxed);
                    return;
                }
                prev[j] = col;
            }
        }
    });
    if !ok.load(AtomicOrdering::Relaxed) {
        return false;
    }
    for j in 0..width {
        let k = start + j;
        let col = &mut front[k * ld..(k + 1) * ld];
        let wc = &mut w_buf[j * w_ld..j * w_ld + ld];
        col[k] = 1.0;
        wc[k] = 0.0;
        for i in j + 1..width {
            col[start + i] = l[i][j];
            wc[start + i] = w[i][j];
        }
        col[end..].copy_from_slice(&l_buf[j * w_ld + end..j * w_ld + ld]);
        update_gamma_1x1(&mut gamma[..end], k, &col[k + 1..end], &wc[k + 1..end]);
        for i in last..ld {
            gamma[i] += (col[i] * wc[i]).abs();
        }
    }
    if last > end {
        gamma[end..last].copy_from_slice(&scratch.p_buf[end..last]);
    }
    diag.extend_from_slice(&d[..width]);
    true
}

/// Pure definite (SPD / NSD) no-swap sub-blocked LDL^T factorization with single-pass fused
/// AVX-512F GEMV + scaling + `|L| <= 1/u` + sign + Inf/NaN verification and wide `NB_OUTER`.
///
/// Returns `Ok(FrontFactorResult)` on complete no-swap success, or `Err((k_done, d_diag))`
/// with `[0..k_done)` cleanly flushed into `front[k_done..ld, k_done..ld]` on any violation.
#[allow(clippy::too_many_arguments)]
fn try_pure_definite_no_swap(
    front: &mut [f64],
    gamma: &mut [f64],
    scratch: &mut PanelScratch,
    ld: usize,
    n_elim_target: usize,
    sign: f64,
    u: f64,
    eff_tol: f64,
    cancel_scale: f64,
    pool: Option<&DagThreadPool>,
    is_nested: bool,
    simd: SimdLevel,
) -> Result<FrontFactorResult, (usize, Vec<f64>)> {
    let nb_outer = resolve_nb_outer(ld);
    let sub_nb = if ld >= 4096 { 24 } else { SUB_NB_DEFAULT };
    let w_ld = padded_ld(ld);
    let max_panel = n_elim_target.min(nb_outer);
    scratch.ensure_w(w_ld * (max_panel + 2));

    let mut d_diag = Vec::with_capacity(n_elim_target);
    let max_l = 1.0 / u;
    let mut l_ptrs: [*const f64; 32] = [std::ptr::null(); 32];
    let mut w_scalars: [f64; 32] = [0.0; 32];

    let mut p0 = 0usize;
    while p0 < n_elim_target {
        let p1 = (p0 + nb_outer).min(n_elim_target);

        let mut s0 = p0;
        while s0 < p1 {
            let s1 = (s0 + sub_nb).min(p1);

            let accepted = pool.is_some_and(|p| {
                s1 - s0 >= 8
                    && ld - s1 >= 1536
                    && nested_should_par(p, is_nested, ld - s1, 2048)
                    && try_diagonal_tile(
                        front,
                        gamma,
                        scratch,
                        &mut d_diag,
                        ld,
                        w_ld,
                        p0,
                        s0,
                        s1,
                        sign,
                        max_l,
                        eff_tol,
                        cancel_scale,
                        p,
                        simd,
                    )
            });
            for k in (if accepted { s1 } else { s0 })..s1 {
                let panel_col = k - p0;
                let sub_len = k - s0;
                let front_col_off = k * ld;
                let w_col_off = panel_col * w_ld;
                let m = ld - (k + 1);

                if sub_len == 0 {
                    let d = front[front_col_off + k];
                    let tol_k = pivot_tol_diag(eff_tol, cancel_scale, gamma[k]);
                    let inv_d = if d.is_finite() && d * sign > tol_k {
                        1.0 / d
                    } else {
                        f64::NAN
                    };
                    if !inv_d.is_finite() {
                        flush_partial_subblock_from(
                            front,
                            &scratch.w_buf,
                            ld,
                            w_ld,
                            p0,
                            p1,
                            s0,
                            k,
                            k,
                            pool,
                            is_nested,
                        );
                        return Err((k, d_diag));
                    }

                    let ok = if let Some(pool) = pool
                        && m >= 3072
                        && m.saturating_mul(4) >= PAR_COL_WORK_THRESHOLD
                        && nested_should_par(pool, is_nested, m, 3072)
                    {
                        let n_bands = m.div_ceil(PBUF_BAND_ROWS);
                        let all_ok = AtomicBool::new(true);
                        let f_mut =
                            SyncMutPtr(unsafe { front.as_mut_ptr().add(front_col_off + k + 1) });
                        let w_mut = SyncMutPtr(unsafe {
                            scratch.w_buf.as_mut_ptr().add(w_col_off + k + 1)
                        });
                        pool.parallel_for_nested(n_bands, |bi| {
                            let r0 = bi * PBUF_BAND_ROWS;
                            let r1 = (r0 + PBUF_BAND_ROWS).min(m);
                            let len = r1 - r0;
                            let ok_b = unsafe {
                                fused_scale_copy_check(
                                    std::slice::from_raw_parts_mut(f_mut.as_ptr().add(r0), len),
                                    std::slice::from_raw_parts_mut(w_mut.as_ptr().add(r0), len),
                                    inv_d,
                                    max_l,
                                    simd,
                                )
                            };
                            if !ok_b {
                                all_ok.store(false, AtomicOrdering::Relaxed);
                            }
                        });
                        all_ok.load(AtomicOrdering::Relaxed)
                    } else {
                        fused_scale_copy_check(
                            &mut front[front_col_off + k + 1..front_col_off + ld],
                            &mut scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                            inv_d,
                            max_l,
                            simd,
                        )
                    };
                    if !ok {
                        front[front_col_off + k + 1..front_col_off + ld]
                            .copy_from_slice(&scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
                        flush_partial_subblock_from(
                            front,
                            &scratch.w_buf,
                            ld,
                            w_ld,
                            p0,
                            p1,
                            s0,
                            k,
                            k,
                            pool,
                            is_nested,
                        );
                        return Err((k, d_diag));
                    }
                    front[front_col_off + k] = 1.0;
                    scratch.w_buf[w_col_off + k] = 0.0;
                    update_gamma_1x1(
                        &mut gamma[..ld],
                        k,
                        &front[front_col_off + k + 1..front_col_off + ld],
                        &scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                    );
                    d_diag.push(d);
                } else {
                    let mut d = front[front_col_off + k];
                    let mut active_len = 0usize;
                    let base_w_col = s0 - p0;
                    let f_ptr = front.as_ptr();
                    for j in 0..sub_len {
                        let w_kj = scratch.w_buf[(base_w_col + j) * w_ld + k];
                        if w_kj != 0.0 {
                            let l_col_off = (s0 + j) * ld;
                            d -= front[l_col_off + k] * w_kj;
                            l_ptrs[active_len] = unsafe { f_ptr.add(l_col_off + k + 1) };
                            w_scalars[active_len] = w_kj;
                            active_len += 1;
                        }
                    }

                    let tol_k = pivot_tol_diag(eff_tol, cancel_scale, gamma[k]);
                    let inv_d = if d.is_finite() && d * sign > tol_k {
                        1.0 / d
                    } else {
                        f64::NAN
                    };
                    if !inv_d.is_finite() {
                        flush_partial_subblock_from(
                            front,
                            &scratch.w_buf,
                            ld,
                            w_ld,
                            p0,
                            p1,
                            s0,
                            k,
                            k,
                            pool,
                            is_nested,
                        );
                        return Err((k, d_diag));
                    }

                    let ok = if active_len == 0 {
                        fused_scale_copy_check(
                            &mut front[front_col_off + k + 1..front_col_off + ld],
                            &mut scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                            inv_d,
                            max_l,
                            simd,
                        )
                    } else if let Some(pool) = pool
                        && m >= 2048
                        && m.saturating_mul(active_len + 4) >= PAR_COL_WORK_THRESHOLD
                        && nested_should_par(pool, is_nested, m, 2048)
                    {
                        let n_bands = m.div_ceil(PBUF_BAND_ROWS);
                        let all_ok = AtomicBool::new(true);
                        let f_mut =
                            SyncMutPtr(unsafe { front.as_mut_ptr().add(front_col_off + k + 1) });
                        let w_mut = SyncMutPtr(unsafe {
                            scratch.w_buf.as_mut_ptr().add(w_col_off + k + 1)
                        });
                        let f_base = SyncConstPtr(front.as_ptr());
                        let mut l_offs = [0usize; 32];
                        let mut active_cnt = 0usize;
                        for j in 0..sub_len {
                            let w_kj = scratch.w_buf[(base_w_col + j) * w_ld + k];
                            if w_kj != 0.0 {
                                l_offs[active_cnt] = (s0 + j) * ld + k + 1;
                                active_cnt += 1;
                            }
                        }
                        let l_offs_ref = &l_offs[..active_len];
                        let ws_ref = &w_scalars[..active_len];
                        pool.parallel_for_nested(n_bands, |bi| {
                            let r0 = bi * PBUF_BAND_ROWS;
                            let r1 = (r0 + PBUF_BAND_ROWS).min(m);
                            let len = r1 - r0;
                            let mut band_ptrs: [*const f64; 32] = [std::ptr::null(); 32];
                            for j in 0..active_len {
                                band_ptrs[j] = unsafe { f_base.as_ptr().add(l_offs_ref[j] + r0) };
                            }
                            let ok_b = unsafe {
                                fused_gemv_scale_check(
                                    f_mut.as_ptr().add(r0),
                                    w_mut.as_ptr().add(r0),
                                    len,
                                    &band_ptrs[..active_len],
                                    ws_ref,
                                    inv_d,
                                    max_l,
                                    simd,
                                )
                            };
                            if !ok_b {
                                all_ok.store(false, AtomicOrdering::Relaxed);
                            }
                        });
                        all_ok.load(AtomicOrdering::Relaxed)
                    } else {
                        unsafe {
                            fused_gemv_scale_check(
                                front.as_mut_ptr().add(front_col_off + k + 1),
                                scratch.w_buf.as_mut_ptr().add(w_col_off + k + 1),
                                m,
                                &l_ptrs[..active_len],
                                &w_scalars[..active_len],
                                inv_d,
                                max_l,
                                simd,
                            )
                        }
                    };

                    if !ok {
                        front[front_col_off + k] = d;
                        front[front_col_off + k + 1..front_col_off + ld]
                            .copy_from_slice(&scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
                        flush_partial_subblock_from(
                            front,
                            &scratch.w_buf,
                            ld,
                            w_ld,
                            p0,
                            p1,
                            s0,
                            k,
                            k + 1,
                            pool,
                            is_nested,
                        );
                        return Err((k, d_diag));
                    }

                    front[front_col_off + k] = 1.0;
                    scratch.w_buf[w_col_off + k] = 0.0;
                    update_gamma_1x1(
                        &mut gamma[..ld],
                        k,
                        &front[front_col_off + k + 1..front_col_off + ld],
                        &scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                    );
                    d_diag.push(d);
                }
            }

            if s1 < p1 {
                update_remaining_panel_blas3(
                    front,
                    &scratch.w_buf,
                    ld,
                    w_ld,
                    p0,
                    p1,
                    s0,
                    s1,
                    pool,
                    is_nested,
                );
            }
            s0 = s1;
        }

        let rem = ld - p1;
        if rem > 0 {
            let (left, right) = front.split_at_mut(p1 * ld);
            trailing_schur_update_opt(
                rem,
                p1 - p0,
                &left[p0 * ld + p1..],
                ld,
                &scratch.w_buf[p1..],
                w_ld,
                &mut right[p1..],
                ld,
                pool,
                is_nested,
            );
        }

        p0 = p1;
    }

    let (pos_eigs, neg_eigs) = if sign > 0.0 {
        (n_elim_target, 0)
    } else {
        (0, n_elim_target)
    };
    Ok(FrontFactorResult {
        nelim: n_elim_target,
        local_perm: Vec::new(),
        d_diag,
        d_sub: vec![0.0; n_elim_target],
        pivot_type: vec![1i8; n_elim_target],
        num_2x2: 0,
        num_delayed: 0,
        num_zero: 0,
        num_static_reg: 0,
        pos_eigs,
        neg_eigs,
        zero_eigs: 0,
    })
}

// ============================================================================
// Unified General FrontState (B01 2-Level + B12 SubBlocked/Fused + B07 KKT V3)
// ============================================================================

struct FrontState<'a> {
    front: &'a mut [f64],
    gamma: &'a mut [f64],
    cancel_scale: f64,
    ld: usize,
    w_ld: usize,
    n_elim_target: usize,
    simd: SimdLevel,
    is_nested: bool,
    nb_outer: usize,
    nb_inner: usize,
    use_two_level: bool,
    num_bands: usize,
    band_stride: usize,
    local_perm: &'a mut [usize],
    d_diag: Vec<f64>,
    d_sub: Vec<f64>,
    pivot_type: Vec<i8>,
    num_2x2: usize,
    num_zero: usize,
    num_static_reg: usize,
    pos_eigs: usize,
    neg_eigs: usize,
    zero_eigs: usize,
    /// Owned reusable scratch returned to thread-local `PANEL_SCRATCH` on Drop.
    scratch: PanelScratch,
    k: usize,
    p0: usize,
    s0: usize,
    p_end: usize,
    /// Columns `0..l_synced_to` are guaranteed synced in `front`; columns `l_synced_to..k`
    /// in two-level mode live in `l_inner` and are synced in bulk inside `flush_inner_panel`
    /// (or before any swap/flush/fallback).
    l_synced_to: usize,
    /// Lazy KKT column max-abs/diagonal cache (allocated ONLY on delay bursts with `rem >= 32`).
    cache_ready: bool,
    col_max: Vec<f64>,
    col_max_act: Vec<f64>,
    col_max_upd: Vec<f64>,
    col_dirty: Vec<bool>,
    col_touched: Vec<bool>,
    diag: Vec<f64>,
    tried_pass: Vec<u32>,
}

impl Drop for FrontState<'_> {
    fn drop(&mut self) {
        let scratch = std::mem::take(&mut self.scratch);
        return_scratch(scratch);
    }
}

impl<'a> FrontState<'a> {
    #[allow(clippy::too_many_arguments)]
    fn new(
        front: &'a mut [f64],
        local_perm: &'a mut [usize],
        gamma: &'a mut [f64],
        cancel_scale: f64,
        mut scratch: PanelScratch,
        ld: usize,
        n_elim_target: usize,
        simd: SimdLevel,
        is_nested: bool,
    ) -> Self {
        let nb_outer = resolve_nb_outer(ld);
        let nb_inner = resolve_nb_inner(ld);
        let use_two_level = ld >= TWO_LEVEL_MIN_M && n_elim_target > nb_inner;
        let w_ld = padded_ld(ld);
        let num_bands = ld.div_ceil(PBUF_BAND_ROWS);
        let band_stride = nb_outer * PBUF_BAND_LD;
        let w_cols = n_elim_target.min(nb_outer) + 2;

        scratch.ensure_w(w_ld * w_cols);
        if use_two_level {
            scratch.ensure_col_k(ld);
            scratch.ensure_partner_cols(ld);
            scratch.ensure_two_level(w_ld, nb_inner + 2, num_bands * band_stride);
        }

        Self {
            front,
            gamma,
            cancel_scale,
            ld,
            w_ld,
            n_elim_target,
            simd,
            is_nested,
            nb_outer,
            nb_inner,
            use_two_level,
            num_bands,
            band_stride,
            local_perm,
            d_diag: Vec::with_capacity(n_elim_target),
            d_sub: Vec::with_capacity(n_elim_target),
            pivot_type: Vec::with_capacity(n_elim_target),
            num_2x2: 0,
            num_zero: 0,
            num_static_reg: 0,
            pos_eigs: 0,
            neg_eigs: 0,
            zero_eigs: 0,
            scratch,
            k: 0,
            p0: 0,
            s0: 0,
            p_end: 0,
            l_synced_to: 0,
            cache_ready: false,
            col_max: Vec::new(),
            col_max_act: Vec::new(),
            col_max_upd: Vec::new(),
            col_dirty: Vec::new(),
            col_touched: Vec::new(),
            diag: Vec::new(),
            tried_pass: Vec::new(),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn resume_from_definite(
        front: &'a mut [f64],
        local_perm: &'a mut [usize],
        gamma: &'a mut [f64],
        cancel_scale: f64,
        mut scratch: PanelScratch,
        ld: usize,
        n_elim_target: usize,
        k_done: usize,
        mut d_diag: Vec<f64>,
        sign: f64,
        simd: SimdLevel,
        is_nested: bool,
    ) -> Self {
        let nb_outer = resolve_nb_outer(ld);
        let nb_inner = resolve_nb_inner(ld);
        let rem = n_elim_target - k_done;
        let use_two_level = ld >= TWO_LEVEL_MIN_M && rem > nb_inner;
        let w_ld = padded_ld(ld);
        let num_bands = ld.div_ceil(PBUF_BAND_ROWS);
        let band_stride = nb_outer * PBUF_BAND_LD;
        let w_cols = rem.min(nb_outer) + 2;

        scratch.ensure_w(w_ld * w_cols);
        if use_two_level {
            scratch.ensure_col_k(ld);
            scratch.ensure_partner_cols(ld);
            scratch.ensure_two_level(w_ld, nb_inner + 2, num_bands * band_stride);
        }

        d_diag.reserve(rem);
        let mut d_sub = Vec::with_capacity(n_elim_target);
        d_sub.resize(k_done, 0.0);
        let mut pivot_type = Vec::with_capacity(n_elim_target);
        pivot_type.resize(k_done, 1i8);
        let (pos_eigs, neg_eigs) = if sign > 0.0 { (k_done, 0) } else { (0, k_done) };

        Self {
            front,
            gamma,
            cancel_scale,
            ld,
            w_ld,
            n_elim_target,
            simd,
            is_nested,
            nb_outer,
            nb_inner,
            use_two_level,
            num_bands,
            band_stride,
            local_perm,
            d_diag,
            d_sub,
            pivot_type,
            num_2x2: 0,
            num_zero: 0,
            num_static_reg: 0,
            pos_eigs,
            neg_eigs,
            zero_eigs: 0,
            scratch,
            k: k_done,
            p0: k_done,
            s0: k_done,
            p_end: k_done,
            l_synced_to: k_done,
            cache_ready: false,
            col_max: Vec::new(),
            col_max_act: Vec::new(),
            col_max_upd: Vec::new(),
            col_dirty: Vec::new(),
            col_touched: Vec::new(),
            diag: Vec::new(),
            tried_pass: Vec::new(),
        }
    }

    // ------------------------------------------------------------------------
    // Row-Banded Outer/Inner Panel Management (B01)
    // ------------------------------------------------------------------------

    fn open_outer_panel(&mut self, active_end: usize, pool: Option<&DagThreadPool>) {
        debug_assert_eq!(self.k, self.p0);
        debug_assert_eq!(self.k, self.s0);
        self.l_synced_to = self.k;

        if !self.use_two_level {
            self.p_end = self.k;
            return;
        }

        let rem = active_end.saturating_sub(self.k);
        if rem <= self.nb_inner {
            self.p_end = self.k;
            return;
        }

        let w = rem.min(self.nb_outer);
        let p0 = self.k;
        let p_end = p0 + w;
        let ld = self.ld;
        let b_start = p0 / PBUF_BAND_ROWS;
        let num_bands = self.num_bands;
        let band_stride = self.band_stride;
        self.p_end = p_end;

        let active_bands = num_bands - b_start;
        if let Some(pool) = pool
            && active_bands >= 3
            && w >= 16
            && nested_should_par(pool, self.is_nested, ld - p0, 1024)
        {
            let p_ptr = SyncMutPtr(self.scratch.p_buf.as_mut_ptr());
            let front_ref: &[f64] = self.front;
            pool.parallel_for_nested(active_bands, |bi| {
                let b = b_start + bi;
                let g0 = (b * PBUF_BAND_ROWS).max(p0);
                let g1 = ((b + 1) * PBUF_BAND_ROWS).min(ld);
                let band_base = b * band_stride;
                let b_row0 = b * PBUF_BAND_ROWS;

                for j in 0..w {
                    let c = p0 + j;
                    if c >= g1 {
                        break;
                    }
                    let r_start = g0.max(c);
                    let len = g1 - r_start;
                    let r_off = r_start - b_row0;
                    unsafe {
                        let dst = p_ptr.as_ptr().add(band_base + j * PBUF_BAND_LD + r_off);
                        let src = front_ref.as_ptr().add(c * ld + r_start);
                        std::ptr::copy_nonoverlapping(src, dst, len);
                    }
                }
            });
        } else {
            for b in b_start..num_bands {
                let g0 = (b * PBUF_BAND_ROWS).max(p0);
                let g1 = ((b + 1) * PBUF_BAND_ROWS).min(ld);
                let band_base = b * band_stride;
                let b_row0 = b * PBUF_BAND_ROWS;

                for j in 0..w {
                    let c = p0 + j;
                    if c >= g1 {
                        break;
                    }
                    let r_start = g0.max(c);
                    let len = g1 - r_start;
                    let r_off = r_start - b_row0;
                    let dst_off = band_base + j * PBUF_BAND_LD + r_off;
                    self.scratch.p_buf[dst_off..dst_off + len]
                        .copy_from_slice(&self.front[c * ld + r_start..c * ld + g1]);
                }
            }
        }

        // Mirror the `w x w` diagonal block inside L2-resident `p_buf`.
        for j in 1..w {
            let c_row = p0 + j;
            let b_c = c_row / PBUF_BAND_ROWS;
            let r_c = c_row - b_c * PBUF_BAND_ROWS;
            let src_band = b_c * band_stride;
            for r_rel in 0..j {
                let g_row = p0 + r_rel;
                let b_r = g_row / PBUF_BAND_ROWS;
                let r_r = g_row - b_r * PBUF_BAND_ROWS;
                let val = self.scratch.p_buf[src_band + r_rel * PBUF_BAND_LD + r_c];
                self.scratch.p_buf[b_r * band_stride + j * PBUF_BAND_LD + r_r] = val;
            }
        }
    }

    /// Copies any deferred inner-panel `L` columns (`self.l_synced_to..self.k`) from
    /// `self.scratch.l_inner` into `self.front`. No-op when not in two-level mode or already synced.
    #[inline]
    fn sync_l_inner_to_front(&mut self, pool: Option<&DagThreadPool>) {
        if self.p_end <= self.p0 || self.l_synced_to >= self.k {
            self.l_synced_to = self.k;
            return;
        }
        let c_start = self.l_synced_to;
        let c_end = self.k;
        let s0 = self.s0;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let n_cols = c_end - c_start;

        if let Some(pool) = pool
            && n_cols >= 4
            && ld - c_start >= 1024
            && nested_should_par(pool, self.is_nested, ld - c_start, 1024)
        {
            let front_ptr = SyncMutPtr(self.front.as_mut_ptr());
            let l_ref: &[f64] = &self.scratch.l_inner;
            pool.parallel_for_nested(n_cols, |ci| {
                let c = c_start + ci;
                let li_off = (c - s0) * w_ld;
                let f_off = c * ld;
                let len = ld - c;
                // SAFETY: Distinct `ci` writes disjoint column `c` of `self.front`.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        l_ref.as_ptr().add(li_off + c),
                        front_ptr.as_ptr().add(f_off + c),
                        len,
                    );
                }
            });
        } else {
            for c in c_start..c_end {
                let li_off = (c - s0) * w_ld;
                let f_off = c * ld;
                self.front[f_off + c..f_off + ld]
                    .copy_from_slice(&self.scratch.l_inner[li_off + c..li_off + ld]);
            }
        }
        self.l_synced_to = c_end;
    }

    /// Single-pass fused banded optimistic 1x1 step in two-level mode (`k < p_end`).
    /// Reads `p_buf` directly + `l_inner[0..inner_len]`, writes `w_buf` and `l_inner`, checks
    /// `|L| <= max_l` and finiteness, and parallelizes across row bands on large fronts.
    /// Leaves `front[:, k]` completely untouched (`l_synced_to` deferred to `flush_inner_panel`),
    /// guaranteeing zero-cost exact rollback on the rare failed column (`Err(true)` with `col_k`
    /// already populated from `w_buf`).
    fn try_optimistic_1x1_two_level(
        &mut self,
        strategy: PivotStrategy,
        u: f64,
        eff_tol: f64,
        pool: Option<&DagThreadPool>,
    ) -> Result<(), bool> {
        let k = self.k;
        if k >= self.p_end {
            return Err(false);
        }
        let ld = self.ld;
        let w_ld = self.w_ld;
        let p0 = self.p0;
        let s0 = self.s0;
        let inner_len = k - s0;
        let col_rel = k - p0;
        let w_col_off = col_rel * w_ld;
        let li_col_off = inner_len * w_ld;

        // Read diagonal a_kk directly from p_buf and apply pending inner-panel rank-1 updates.
        let b_k = k / PBUF_BAND_ROWS;
        let r_k = k - b_k * PBUF_BAND_ROWS;
        let mut a_kk = self.scratch.p_buf[b_k * self.band_stride + col_rel * PBUF_BAND_LD + r_k];

        let mut li_col_offs = [0usize; 68];
        let mut w_scalars = [0.0f64; 68];
        let mut active_len = 0usize;
        let base_w = s0 - p0;
        debug_assert!(inner_len <= 68);
        for j in 0..inner_len {
            let w_kj = self.scratch.w_buf[(base_w + j) * w_ld + k];
            if w_kj != 0.0 {
                let li_off = j * w_ld;
                a_kk -= self.scratch.l_inner[li_off + k] * w_kj;
                li_col_offs[active_len] = li_off;
                w_scalars[active_len] = w_kj;
                active_len += 1;
            }
        }

        let tol_k = pivot_tol_diag(eff_tol, self.cancel_scale, self.gamma[k]);
        if !a_kk.is_finite() || a_kk.abs() <= tol_k {
            return Err(false);
        }
        let inv_d = 1.0 / a_kk;
        if !inv_d.is_finite() {
            return Err(false);
        }

        let m = ld - (k + 1);
        let max_l = if strategy == PivotStrategy::Aptp {
            (1.0 / u) * (1.0 + 1e-12)
        } else {
            1.0 / u
        };

        if m == 0 {
            self.scratch.w_buf[w_col_off + k] = 0.0;
            self.scratch.l_inner[li_col_off + k] = 1.0;
            self.record_1x1_meta(a_kk);
            self.k += 1;
            return Ok(());
        }

        let b_start = (k + 1) / PBUF_BAND_ROWS;
        let num_bands = self.num_bands;
        let active_bands = num_bands - b_start;
        let band_stride = self.band_stride;
        let col_off = col_rel * PBUF_BAND_LD;
        let simd = self.simd;

        let ok = if let Some(pool) = pool
            && active_bands >= 3
            && m >= 2048
            && m.saturating_mul(active_len + 4) >= PAR_COL_WORK_THRESHOLD
            && nested_should_par(pool, self.is_nested, m, 2048)
        {
            let all_ok = AtomicBool::new(true);
            let p_base = SyncConstPtr(self.scratch.p_buf.as_ptr());
            let li_base_c = SyncConstPtr(self.scratch.l_inner.as_ptr());
            let w_dst_base = SyncMutPtr(unsafe { self.scratch.w_buf.as_mut_ptr().add(w_col_off) });
            let l_dst_base =
                SyncMutPtr(unsafe { self.scratch.l_inner.as_mut_ptr().add(li_col_off) });
            let offs_ref = &li_col_offs[..active_len];
            let ws_ref = &w_scalars[..active_len];

            pool.parallel_for_nested(active_bands, |bi| {
                let b = b_start + bi;
                let b_row0 = b * PBUF_BAND_ROWS;
                let g0 = b_row0.max(k + 1);
                let g1 = (b_row0 + PBUF_BAND_ROWS).min(ld);
                let bh = g1 - g0;
                let r_off = g0 - b_row0;

                let mut l_ptrs: [*const f64; 68] = [std::ptr::null(); 68];
                for j in 0..active_len {
                    l_ptrs[j] = unsafe { li_base_c.as_ptr().add(offs_ref[j] + g0) };
                }

                // SAFETY: Distinct `bi` owns disjoint row ranges `[g0..g1)` in `w_buf[:, col_rel]`
                // and `l_inner[:, inner_len]`; reads from `l_inner[:, 0..inner_len]` are disjoint
                // columns from `l_inner[:, inner_len]`.
                let band_ok = unsafe {
                    fused_src_gemv_scale_check(
                        p_base.as_ptr().add(b * band_stride + col_off + r_off),
                        w_dst_base.as_ptr().add(g0),
                        l_dst_base.as_ptr().add(g0),
                        bh,
                        &l_ptrs[..active_len],
                        ws_ref,
                        inv_d,
                        max_l,
                        simd,
                    )
                };
                if !band_ok {
                    all_ok.store(false, AtomicOrdering::Relaxed);
                }
            });
            all_ok.load(AtomicOrdering::Relaxed)
        } else {
            let p_base = self.scratch.p_buf.as_ptr();
            let li_base = self.scratch.l_inner.as_ptr();
            let w_dst_base = unsafe { self.scratch.w_buf.as_mut_ptr().add(w_col_off) };
            let l_dst_base = unsafe { self.scratch.l_inner.as_mut_ptr().add(li_col_off) };
            let mut l_ptrs: [*const f64; 68] = [std::ptr::null(); 68];
            let mut all_ok = true;
            for b in b_start..num_bands {
                let b_row0 = b * PBUF_BAND_ROWS;
                let g0 = b_row0.max(k + 1);
                let g1 = (b_row0 + PBUF_BAND_ROWS).min(ld);
                let bh = g1 - g0;
                let r_off = g0 - b_row0;
                for j in 0..active_len {
                    l_ptrs[j] = unsafe { li_base.add(li_col_offs[j] + g0) };
                }
                let band_ok = unsafe {
                    fused_src_gemv_scale_check(
                        p_base.add(b * band_stride + col_off + r_off),
                        w_dst_base.add(g0),
                        l_dst_base.add(g0),
                        bh,
                        &l_ptrs[..active_len],
                        &w_scalars[..active_len],
                        inv_d,
                        max_l,
                        simd,
                    )
                };
                if !band_ok {
                    all_ok = false;
                }
            }
            all_ok
        };

        if ok {
            self.scratch.w_buf[w_col_off + k] = 0.0;
            self.scratch.l_inner[li_col_off + k] = 1.0;
            update_gamma_1x1(
                &mut self.gamma[..ld],
                k,
                &self.scratch.l_inner[li_col_off + k + 1..li_col_off + ld],
                &self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
            );
            self.record_1x1_meta(a_kk);
            self.k += 1;
            return Ok(());
        }

        // Exact zero-cost rollback: front[:, k] was untouched, and w_buf[:, col_rel] holds
        // the exact post-inner-panel updated column A_tilde[k+1..ld, k]!
        self.scratch.ensure_col_k(ld);
        self.scratch.col_k[k] = a_kk;
        self.scratch.col_k[k + 1..ld]
            .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
        Err(true)
    }

    fn flush_inner_panel(&mut self, pool: Option<&DagThreadPool>) {
        let inner_len = self.k - self.s0;
        if inner_len == 0 {
            self.l_synced_to = self.k;
            return;
        }

        let rem_cols = self.p_end.saturating_sub(self.k);
        let rem_rows = self.ld - self.k;

        if rem_cols > 0 && rem_rows > 0 {
            let ld = self.ld;
            let w_ld = self.w_ld;
            let k = self.k;
            let p0 = self.p0;
            let s0 = self.s0;
            let sync_start = self.l_synced_to;
            let b_start = k / PBUF_BAND_ROWS;
            let num_bands = self.num_bands;
            let active_bands = num_bands - b_start;
            let band_stride = self.band_stride;
            let col_off = (k - p0) * PBUF_BAND_LD;

            // Sync tiny upper triangular rows `c..k` of any deferred `l_inner` columns serially.
            if sync_start < k {
                for c in sync_start..k {
                    let li_off = (c - s0) * w_ld;
                    let f_off = c * ld;
                    self.front[f_off + c..f_off + k]
                        .copy_from_slice(&self.scratch.l_inner[li_off + c..li_off + k]);
                }
            }

            let l_ref: &[f64] = &self.scratch.l_inner;
            let b_slice = &self.scratch.w_buf[(s0 - p0) * w_ld + k..];

            if let Some(pool) = pool
                && active_bands >= 3
                && rem_rows >= 512
                && nested_should_par(pool, self.is_nested, rem_rows, 1024)
            {
                let p_ptr = SyncMutPtr(self.scratch.p_buf.as_mut_ptr());
                let f_ptr = SyncMutPtr(self.front.as_mut_ptr());
                pool.parallel_for_nested(active_bands, |bi| {
                    let b = b_start + bi;
                    let b_row0 = b * PBUF_BAND_ROWS;
                    let g0 = b_row0.max(k);
                    let g1 = (b_row0 + PBUF_BAND_ROWS).min(ld);
                    let bh = g1 - g0;
                    let r_off = g0 - b_row0;
                    let a_band = &l_ref[g0..];

                    // SAFETY: Distinct `b` maps to strictly disjoint `[b*band_stride .. (b+1)*band_stride)`
                    // and strictly disjoint row ranges `[g0..g1)` in `front[:, sync_start..k]`.
                    unsafe {
                        let clen = (rem_cols - 1) * PBUF_BAND_LD + bh;
                        let c_band = std::slice::from_raw_parts_mut(
                            p_ptr.as_ptr().add(b * band_stride + col_off + r_off),
                            clen,
                        );
                        gemm_nt_rect_sub(
                            bh,
                            rem_cols,
                            inner_len,
                            a_band,
                            w_ld,
                            b_slice,
                            w_ld,
                            c_band,
                            PBUF_BAND_LD,
                        );
                        if sync_start < k {
                            for c in sync_start..k {
                                let li_off = (c - s0) * w_ld;
                                let f_off = c * ld;
                                std::ptr::copy_nonoverlapping(
                                    l_ref.as_ptr().add(li_off + g0),
                                    f_ptr.as_ptr().add(f_off + g0),
                                    bh,
                                );
                            }
                        }
                    }
                });
            } else {
                for b in b_start..num_bands {
                    let b_row0 = b * PBUF_BAND_ROWS;
                    let g0 = b_row0.max(k);
                    let g1 = (b_row0 + PBUF_BAND_ROWS).min(ld);
                    let bh = g1 - g0;
                    let r_off = g0 - b_row0;
                    let a_band = &l_ref[g0..];
                    let start = b * band_stride + col_off + r_off;
                    let clen = (rem_cols - 1) * PBUF_BAND_LD + bh;
                    let c_band = &mut self.scratch.p_buf[start..start + clen];
                    gemm_nt_rect_sub(
                        bh,
                        rem_cols,
                        inner_len,
                        a_band,
                        w_ld,
                        b_slice,
                        w_ld,
                        c_band,
                        PBUF_BAND_LD,
                    );
                    if sync_start < k {
                        for c in sync_start..k {
                            let li_off = (c - s0) * w_ld;
                            let f_off = c * ld;
                            self.front[f_off + g0..f_off + g1]
                                .copy_from_slice(&l_ref[li_off + g0..li_off + g1]);
                        }
                    }
                }
            }
            self.l_synced_to = k;
        } else {
            self.sync_l_inner_to_front(pool);
        }

        self.s0 = self.k;
    }

    #[inline]
    fn flush_outer_panel(&mut self, pool: Option<&DagThreadPool>) {
        self.sync_l_inner_to_front(pool);
        let panel_len = self.k - self.p0;
        if panel_len == 0 {
            self.s0 = self.k;
            self.p_end = self.k;
            self.l_synced_to = self.k;
            return;
        }
        let m = self.ld - self.k;
        if m > 0 {
            let ld = self.ld;
            let w_ld = self.w_ld;
            let k = self.k;
            let p0 = self.p0;
            let is_nested = self.is_nested;
            let (left, right) = self.front.split_at_mut(k * ld);
            let a = &left[p0 * ld + k..];
            let b = &self.scratch.w_buf[k..];
            let c = &mut right[k..];
            trailing_schur_update_opt(m, panel_len, a, ld, b, w_ld, c, ld, pool, is_nested);
        }
        self.p0 = self.k;
        self.s0 = self.k;
        self.p_end = self.k;
        self.l_synced_to = self.k;
        if self.cache_ready {
            let ld = self.ld;
            for c in self.k..self.n_elim_target {
                self.diag[c] = self.front[c * ld + c];
            }
        }
    }

    #[inline]
    fn gather_pbuf_col(&self, col_rel: usize, k: usize, out: &mut [f64]) {
        let ld = self.ld;
        let b_start = k / PBUF_BAND_ROWS;
        let col_off = col_rel * PBUF_BAND_LD;
        let p_buf = &self.scratch.p_buf;
        for b in b_start..self.num_bands {
            let b_row0 = b * PBUF_BAND_ROWS;
            let g0 = b_row0.max(k);
            let g1 = (b_row0 + PBUF_BAND_ROWS).min(ld);
            let r_off = g0 - b_row0;
            let src = b * self.band_stride + col_off + r_off;
            let len = g1 - g0;
            out[g0..g1].copy_from_slice(&p_buf[src..src + len]);
        }
    }

    #[inline]
    fn compute_updated_col_into(&self, c: usize, out: &mut [f64]) {
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let p0 = self.p0;
        debug_assert!(k <= c && c < ld);

        if c < self.p_end {
            self.gather_pbuf_col(c - p0, k, out);
            sub_multi_cols(
                self.simd,
                &mut out[k..ld],
                &self.scratch.l_inner,
                w_ld,
                0,
                &self.scratch.w_buf,
                w_ld,
                self.s0 - p0,
                k - p0,
                k,
                c,
            );
        } else {
            compute_updated_col_simd(
                self.front,
                &self.scratch.w_buf,
                ld,
                w_ld,
                p0,
                k,
                c,
                out,
                self.simd,
            );
        }
    }

    #[inline]
    fn compute_col_k(&mut self, c: usize) {
        if c >= self.p_end {
            self.sync_l_inner_to_front(None);
        }
        self.scratch.ensure_col_k(self.ld);
        let mut tmp = std::mem::take(&mut self.scratch.col_k);
        self.compute_updated_col_into(c, &mut tmp);
        self.scratch.col_k = tmp;
    }

    /// Single-pass fused gather + inner-panel GEMV + NaN-propagating `max_abs` for `c == self.k`
    /// in 2-level row-banded mode. Replaces multi-pass `sub_multi_cols` + `max_abs_excluding_level`
    /// with ONE register-blocked AVX-512F pass over `col_k[k+1..ld]`.
    #[inline]
    fn compute_col_k_and_max_two_level(&mut self) -> (f64, f64) {
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let p0 = self.p0;
        let s0 = self.s0;
        let simd = self.simd;

        if k < self.p_end {
            self.scratch.ensure_col_k(ld);
            let mut tmp = std::mem::take(&mut self.scratch.col_k);
            self.gather_pbuf_col(k - p0, k, &mut tmp);

            let inner_len = k - s0;
            let m = ld - (k + 1);
            let mut a_kk = tmp[k];
            let max_col = if inner_len == 0 {
                if m > 0 {
                    max_abs_slice(simd, &tmp[k + 1..ld])
                } else {
                    0.0
                }
            } else {
                let mut l_ptrs: [*const f64; 36] = [std::ptr::null(); 36];
                let mut w_scalars: [f64; 36] = [0.0; 36];
                let mut active_len = 0usize;
                let li_ptr = self.scratch.l_inner.as_ptr();
                let base_w = s0 - p0;
                debug_assert!(inner_len <= 36);
                for j in 0..inner_len {
                    let w_kj = self.scratch.w_buf[(base_w + j) * w_ld + k];
                    if w_kj != 0.0 {
                        let li_off = j * w_ld;
                        a_kk -= self.scratch.l_inner[li_off + k] * w_kj;
                        l_ptrs[active_len] = unsafe { li_ptr.add(li_off + k + 1) };
                        w_scalars[active_len] = w_kj;
                        active_len += 1;
                    }
                }
                tmp[k] = a_kk;
                if m == 0 {
                    0.0
                } else if active_len == 0 {
                    max_abs_slice(simd, &tmp[k + 1..ld])
                } else {
                    let (mx, _) = unsafe {
                        let ptr = tmp.as_mut_ptr().add(k + 1);
                        fused_gemv_w_max(
                            ptr as *const f64,
                            ptr,
                            m,
                            &l_ptrs[..active_len],
                            &w_scalars[..active_len],
                            simd,
                        )
                    };
                    mx
                }
            };
            self.scratch.col_k = tmp;
            (a_kk, max_col)
        } else {
            self.compute_col_k(k);
            let a_kk = self.scratch.col_k[k];
            let max_col = max_abs_excluding_level(simd, &self.scratch.col_k, k, ld, k);
            (a_kk, max_col)
        }
    }

    #[inline]
    fn compute_col_r(&mut self, c: usize) {
        if c >= self.p_end {
            self.sync_l_inner_to_front(None);
        }
        self.scratch.ensure_partner_cols(self.ld);
        let mut tmp = std::mem::take(&mut self.scratch.col_r);
        self.compute_updated_col_into(c, &mut tmp);
        self.scratch.col_r = tmp;
    }

    #[inline]
    fn compute_col_s(&mut self, c: usize) {
        if c >= self.p_end {
            self.sync_l_inner_to_front(None);
        }
        self.scratch.ensure_partner_cols(self.ld);
        let mut tmp = std::mem::take(&mut self.scratch.col_s);
        self.compute_updated_col_into(c, &mut tmp);
        self.scratch.col_s = tmp;
    }

    #[inline]
    fn swap_pbuf_rows(&mut self, row_a: usize, row_b: usize, c_start: usize, c_end: usize) {
        let ba = row_a / PBUF_BAND_ROWS;
        let ra = row_a - ba * PBUF_BAND_ROWS;
        let bb = row_b / PBUF_BAND_ROWS;
        let rb = row_b - bb * PBUF_BAND_ROWS;
        let base_a = ba * self.band_stride + ra;
        let base_b = bb * self.band_stride + rb;
        for col in c_start..c_end {
            let co = col * PBUF_BAND_LD;
            self.scratch.p_buf.swap(base_a + co, base_b + co);
        }
    }

    #[inline]
    fn swap_pbuf_cols(&mut self, col_a: usize, col_b: usize, row_start: usize) {
        debug_assert!(col_a < col_b);
        let ld = self.ld;
        let b_start = row_start / PBUF_BAND_ROWS;
        let band_stride = self.band_stride;
        for b in b_start..self.num_bands {
            let b_row0 = b * PBUF_BAND_ROWS;
            let g0 = b_row0.max(row_start);
            let g1 = (b_row0 + PBUF_BAND_ROWS).min(ld);
            let r_off = g0 - b_row0;
            let len = g1 - g0;
            let band_base = b * band_stride;
            let off_a = band_base + col_a * PBUF_BAND_LD + r_off;
            let off_b = band_base + col_b * PBUF_BAND_LD + r_off;
            let (left, right) = self.scratch.p_buf.split_at_mut(off_b);
            left[off_a..off_a + len].swap_with_slice(&mut right[..len]);
        }
    }

    /// Swaps indices `pos` and `cand` (`pos <= cand < ld`) in `front`, `w_buf`, `l_inner`,
    /// `p_buf`, `local_perm`, and (if active) the lazy KKT column cache.
    #[inline]
    fn swap_for_commit(&mut self, pos: usize, cand: usize) {
        if pos == cand {
            return;
        }
        self.sync_l_inner_to_front(None);
        debug_assert!(pos < cand && cand < self.ld);

        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_len = self.k - self.p0;
        swap_sym_lower_and_w(
            self.front,
            &mut self.scratch.w_buf,
            ld,
            w_ld,
            panel_len,
            self.local_perm,
            pos,
            cand,
        );
        self.gamma.swap(pos, cand);

        if self.p_end > self.p0 {
            let inner_len = self.k - self.s0;
            for col in 0..inner_len {
                let base = col * w_ld;
                self.scratch.l_inner.swap(base + pos, base + cand);
            }
            if pos < self.p_end {
                let p0 = self.p0;
                if cand < self.p_end {
                    let c_start = pos - p0;
                    let c_end = self.p_end - p0;
                    self.swap_pbuf_rows(pos, cand, c_start, c_end);
                    self.swap_pbuf_cols(pos - p0, cand - p0, pos);
                } else {
                    let c_start = pos + 1 - p0;
                    let c_end = self.p_end - p0;
                    self.swap_pbuf_rows(pos, cand, c_start, c_end);
                }
            }
        }

        if self.cache_ready {
            self.col_max.swap(pos, cand);
            self.col_max_act.swap(pos, cand);
            self.col_max_upd.swap(pos, cand);
            self.col_dirty.swap(pos, cand);
            self.col_touched.swap(pos, cand);
            self.diag.swap(pos, cand);
            self.tried_pass.swap(pos, cand);
        }
    }

    // ------------------------------------------------------------------------
    // Lazy KKT Column Max-Abs / Diagonal Cache (B07)
    // ------------------------------------------------------------------------

    /// Builds or rebuilds exact `diag`, `col_max_act`, `col_max_upd`, `col_max` for
    /// `self.k..self.n_elim_target` in one unit-stride lower-triangle sweep.
    /// Precondition: `self.p0 == self.k`.
    fn build_or_rebuild_col_max(&mut self) {
        debug_assert_eq!(self.p0, self.k);
        let ld = self.ld;
        let ne = self.n_elim_target;
        let k = self.k;

        if self.col_max.is_empty() {
            self.col_max = vec![0.0; ne];
            self.col_max_act = vec![0.0; ne];
            self.col_max_upd = vec![0.0; ne];
            self.col_dirty = vec![false; ne];
            self.col_touched = vec![true; ne];
            self.diag = vec![0.0; ne];
            self.tried_pass = vec![0u32; ne];
        } else {
            for c in k..ne {
                self.col_max[c] = 0.0;
                self.col_max_act[c] = 0.0;
                self.col_max_upd[c] = 0.0;
                self.col_dirty[c] = false;
            }
        }

        for c in k..ne {
            let base = c * ld;
            self.diag[c] = self.front[base + c];
            let mut cm_act = self.col_max_act[c];
            for r in (c + 1)..ne {
                let v = self.front[base + r].abs();
                if !v.is_finite() {
                    cm_act = f64::NAN;
                    self.col_max_act[r] = f64::NAN;
                } else {
                    if cm_act.is_finite() && v > cm_act {
                        cm_act = v;
                    }
                    if self.col_max_act[r].is_finite() && v > self.col_max_act[r] {
                        self.col_max_act[r] = v;
                    }
                }
            }
            let cm_upd = if ne < ld {
                max_abs_slice(self.simd, &self.front[base + ne..base + ld])
            } else {
                0.0
            };
            self.col_max_act[c] = cm_act;
            self.col_max_upd[c] = cm_upd;
            self.col_max[c] = max_propagate_nan(cm_act, cm_upd);
        }
        self.cache_ready = true;
    }

    #[inline]
    fn mark_modified_1x1(&mut self, k_committed: usize, panel_col: usize) {
        if !self.cache_ready {
            return;
        }
        let ld = self.ld;
        let w_ld = self.w_ld;
        let ne = self.n_elim_target;
        let l_base = k_committed * ld;
        let w_base = panel_col * w_ld;
        for c in (k_committed + 1)..ne {
            let w_c = self.scratch.w_buf[w_base + c];
            if w_c != 0.0 {
                self.diag[c] -= self.front[l_base + c] * w_c;
                self.col_dirty[c] = true;
                self.col_touched[c] = true;
            }
        }
    }

    #[inline]
    fn mark_modified_2x2(&mut self, k_committed: usize, panel_col: usize) {
        if !self.cache_ready {
            return;
        }
        let ld = self.ld;
        let w_ld = self.w_ld;
        let ne = self.n_elim_target;
        let f0 = k_committed * ld;
        let f1 = (k_committed + 1) * ld;
        let w0 = panel_col * w_ld;
        let w1 = (panel_col + 1) * w_ld;
        for c in (k_committed + 2)..ne {
            let wc0 = self.scratch.w_buf[w0 + c];
            let wc1 = self.scratch.w_buf[w1 + c];
            if wc0 != 0.0 || wc1 != 0.0 {
                self.diag[c] -= self.front[f0 + c] * wc0 + self.front[f1 + c] * wc1;
                self.col_dirty[c] = true;
                self.col_touched[c] = true;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Pivot Commit Primitives
    // ------------------------------------------------------------------------

    #[inline]
    fn record_1x1_meta(&mut self, d: f64) {
        self.d_diag.push(d);
        self.d_sub.push(0.0);
        self.pivot_type.push(1);
        if d > 0.0 {
            self.pos_eigs += 1;
        } else if d < 0.0 {
            self.neg_eigs += 1;
        } else {
            self.zero_eigs += 1;
        }
    }

    /// Commits a 1x1 pivot directly in-place at column `k` when `panel_len == 0` (zero-copy).
    fn commit_1x1_direct_k(&mut self) {
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_col = k - self.p0;
        let f0 = k * ld;
        let w0 = panel_col * w_ld;

        let d = self.front[f0 + k];
        self.record_1x1_meta(d);

        self.front[f0 + k] = 1.0;
        self.scratch.w_buf[w0 + k] = 0.0;

        let inv_d = 1.0 / d;
        if inv_d.is_finite() {
            if k + 1 < ld {
                self.scratch.w_buf[w0 + k + 1..w0 + ld]
                    .copy_from_slice(&self.front[f0 + k + 1..f0 + ld]);
                scale_w_to_l(
                    &self.scratch.w_buf[w0 + k + 1..w0 + ld],
                    &mut self.front[f0 + k + 1..f0 + ld],
                    inv_d,
                    self.simd,
                );
            }
        } else {
            for r in (k + 1)..ld {
                let w = self.front[f0 + r];
                self.scratch.w_buf[w0 + r] = w;
                self.front[f0 + r] = w / d;
            }
        }

        if k + 1 < ld {
            update_gamma_1x1(
                &mut self.gamma[..ld],
                k,
                &self.front[f0 + k + 1..f0 + ld],
                &self.scratch.w_buf[w0 + k + 1..w0 + ld],
            );
        }
        self.mark_modified_1x1(k, panel_col);
        self.k += 1;
        self.l_synced_to = self.k;
    }

    /// Commits a 1x1 pivot at column `cand` (`k <= cand < ld`), assuming `col_k` or `col_r`
    /// holds the exact updated column `cand`.
    fn commit_1x1_from(&mut self, cand: usize, use_col_r: bool) {
        self.sync_l_inner_to_front(None);
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_col = k - self.p0;
        let has_inner = self.p_end > self.p0;
        let inner_col = k - self.s0;

        if cand != k {
            self.swap_for_commit(k, cand);
            if use_col_r {
                self.scratch.col_r.swap(k, cand);
            } else {
                self.scratch.col_k.swap(k, cand);
            }
        }

        let d = if use_col_r {
            self.scratch.col_r[k]
        } else {
            self.scratch.col_k[k]
        };
        self.record_1x1_meta(d);

        let front_col_off = k * ld;
        let w_col_off = panel_col * w_ld;
        let li_col_off = inner_col * w_ld;
        self.front[front_col_off + k] = 1.0;
        self.scratch.w_buf[w_col_off + k] = 0.0;
        if has_inner {
            self.scratch.l_inner[li_col_off + k] = 1.0;
        }

        let inv_d = 1.0 / d;
        if inv_d.is_finite() {
            let src = if use_col_r {
                &self.scratch.col_r[(k + 1)..ld]
            } else {
                &self.scratch.col_k[(k + 1)..ld]
            };
            let li_opt = if has_inner {
                Some(&mut self.scratch.l_inner[li_col_off + k + 1..li_col_off + ld])
            } else {
                None
            };
            store_1x1_col(
                self.simd,
                src,
                &mut self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                &mut self.front[front_col_off + k + 1..front_col_off + ld],
                li_opt,
                inv_d,
            );
        } else {
            for r in (k + 1)..ld {
                let w = if use_col_r {
                    self.scratch.col_r[r]
                } else {
                    self.scratch.col_k[r]
                };
                let l = w / d;
                self.scratch.w_buf[w_col_off + r] = w;
                self.front[front_col_off + r] = l;
                if has_inner {
                    self.scratch.l_inner[li_col_off + r] = l;
                }
            }
        }

        if k + 1 < ld {
            update_gamma_1x1(
                &mut self.gamma[..ld],
                k,
                &self.front[front_col_off + k + 1..front_col_off + ld],
                &self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
            );
        }
        self.mark_modified_1x1(k, panel_col);
        self.k += 1;
        self.l_synced_to = self.k;
    }

    /// Commits a 2x2 pivot at columns `(p, q)` whose exact updated columns are stored in
    /// `self.scratch.col_k` (`p`) and `self.scratch.col_r` (`q`).
    fn commit_2x2_kr(&mut self, p: usize, mut q: usize, blk: Scaled2x2) {
        self.sync_l_inner_to_front(None);
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_col = k - self.p0;
        let has_inner = self.p_end > self.p0;
        let inner_col = k - self.s0;
        debug_assert!(p >= k && q >= k && p != q);

        if p != k {
            self.swap_for_commit(k, p);
            self.scratch.col_k.swap(k, p);
            self.scratch.col_r.swap(k, p);
            if q == k {
                q = p;
            }
        }

        if q != k + 1 {
            self.swap_for_commit(k + 1, q);
            self.scratch.col_k.swap(k + 1, q);
            self.scratch.col_r.swap(k + 1, q);
        }

        if blk.s_det < 0.0 {
            self.pos_eigs += 1;
            self.neg_eigs += 1;
        } else if blk.d11 + blk.d22 > 0.0 {
            self.pos_eigs += 2;
        } else {
            self.neg_eigs += 2;
        }

        self.d_diag.push(blk.d11);
        self.d_diag.push(blk.d22);
        self.d_sub.push(blk.d21);
        self.d_sub.push(0.0);
        self.pivot_type.push(2);
        self.pivot_type.push(-2);
        self.num_2x2 += 1;

        let f0 = k * ld;
        let f1 = (k + 1) * ld;
        let w0 = panel_col * w_ld;
        let w1 = (panel_col + 1) * w_ld;

        self.front[f0 + k] = 1.0;
        self.front[f0 + k + 1] = 0.0;
        self.front[f1 + k + 1] = 1.0;
        self.scratch.w_buf[w0 + k] = 0.0;
        self.scratch.w_buf[w0 + k + 1] = 0.0;
        self.scratch.w_buf[w1 + k] = 0.0;
        self.scratch.w_buf[w1 + k + 1] = 0.0;

        if k + 2 < ld {
            let (front_left, front_right) = self.front.split_at_mut(f1);
            let (w_left, w_right) = self.scratch.w_buf.split_at_mut(w1);
            store_2x2_cols(
                self.simd,
                &self.scratch.col_k[(k + 2)..ld],
                &self.scratch.col_r[(k + 2)..ld],
                &mut w_left[w0 + k + 2..w0 + ld],
                &mut w_right[k + 2..ld],
                &mut front_left[f0 + k + 2..f0 + ld],
                &mut front_right[k + 2..ld],
                blk,
            );
            update_gamma_2x2(
                &mut self.gamma[..ld],
                k,
                &front_left[f0 + k + 2..f0 + ld],
                &front_right[k + 2..ld],
                &w_left[w0 + k + 2..w0 + ld],
                &w_right[k + 2..ld],
            );
        }

        if has_inner {
            let li0 = inner_col * w_ld;
            let li1 = (inner_col + 1) * w_ld;
            self.scratch.l_inner[li0 + k] = 1.0;
            self.scratch.l_inner[li0 + k + 1] = 0.0;
            self.scratch.l_inner[li1 + k + 1] = 1.0;
            if k + 2 < ld {
                self.scratch.l_inner[li0 + k + 2..li0 + ld]
                    .copy_from_slice(&self.front[f0 + k + 2..f0 + ld]);
                self.scratch.l_inner[li1 + k + 2..li1 + ld]
                    .copy_from_slice(&self.front[f1 + k + 2..f1 + ld]);
            }
        }

        self.mark_modified_2x2(k, panel_col);
        self.k += 2;
        self.l_synced_to = self.k;
    }

    /// Commits an exact zero pivot at column `k` (zeroes out `L[:, k]` and `W[:, panel_col]`).
    fn commit_zero_pivot(&mut self) {
        self.sync_l_inner_to_front(None);
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_col = k - self.p0;
        let has_inner = self.p_end > self.p0;
        let inner_col = k - self.s0;

        self.d_diag.push(0.0);
        self.d_sub.push(0.0);
        self.pivot_type.push(0);
        self.num_zero += 1;
        self.zero_eigs += 1;

        let f0 = k * ld;
        let w0 = panel_col * w_ld;
        self.front[f0 + k] = 1.0;
        self.scratch.w_buf[w0 + k] = 0.0;
        if k + 1 < ld {
            self.front[f0 + k + 1..f0 + ld].fill(0.0);
            self.scratch.w_buf[w0 + k + 1..w0 + ld].fill(0.0);
        }
        if has_inner {
            let li0 = inner_col * w_ld;
            self.scratch.l_inner[li0 + k] = 1.0;
            if k + 1 < ld {
                self.scratch.l_inner[li0 + k + 1..li0 + ld].fill(0.0);
            }
        }

        self.k += 1;
        self.l_synced_to = self.k;
    }

    /// Immediately commits a decoupled all-zero fully-summed column `cand` in-place
    /// (`static_reg` if `> 0.0`, else `commit_zero_pivot`).
    /// When `col_k_valid` is true, `self.scratch.col_k[k..ld]` already holds updated column `cand`.
    fn commit_decoupled_zero_col(&mut self, cand: usize, col_k_valid: bool, static_reg: f64) {
        if static_reg > 0.0 {
            if !col_k_valid {
                self.compute_col_k(cand);
            }
            let a_cc = if self.scratch.col_k[cand].is_finite() {
                self.scratch.col_k[cand]
            } else {
                0.0
            };
            self.scratch.col_k[cand] = if a_cc < 0.0 {
                a_cc - static_reg
            } else {
                a_cc + static_reg
            };
            self.num_static_reg += 1;
            self.commit_1x1_from(cand, false);
        } else {
            if cand != self.k {
                self.swap_for_commit(self.k, cand);
            }
            self.commit_zero_pivot();
        }
    }

    /// Delays column `k` by swapping it to `active_end - 1` and decrementing `active_end`.
    #[inline]
    fn delay_current(&mut self, active_end: &mut usize) {
        self.sync_l_inner_to_front(None);
        let k = self.k;
        let target = *active_end - 1;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_len = k - self.p0;

        if k != target {
            swap_sym_lower_and_w(
                self.front,
                &mut self.scratch.w_buf,
                ld,
                w_ld,
                panel_len,
                self.local_perm,
                k,
                target,
            );
            self.gamma.swap(k, target);
            if self.p_end > self.p0 {
                let inner_len = k - self.s0;
                for col in 0..inner_len {
                    let base = col * w_ld;
                    self.scratch.l_inner.swap(base + k, base + target);
                }
                if k < self.p_end {
                    let p0 = self.p0;
                    if target < self.p_end {
                        let c_start = k - p0;
                        let c_end = self.p_end - p0;
                        self.swap_pbuf_rows(k, target, c_start, c_end);
                        self.swap_pbuf_cols(k - p0, target - p0, k);
                    } else {
                        let c_start = k + 1 - p0;
                        let c_end = self.p_end - p0;
                        self.swap_pbuf_rows(k, target, c_start, c_end);

                        // Refresh column `k - p0` of `p_buf` (old `target` at state `p0`) to state `s0`.
                        self.scratch.ensure_partner_cols(ld);
                        let mut tmp = std::mem::take(&mut self.scratch.col_s);
                        tmp[k..ld].copy_from_slice(&self.front[k * ld + k..k * ld + ld]);
                        sub_multi_cols(
                            self.simd,
                            &mut tmp[k..ld],
                            self.front,
                            ld,
                            p0,
                            &self.scratch.w_buf,
                            w_ld,
                            0,
                            self.s0 - p0,
                            k,
                            k,
                        );
                        let col_rel = k - p0;
                        let col_off = col_rel * PBUF_BAND_LD;
                        let b_start = k / PBUF_BAND_ROWS;
                        for b in b_start..self.num_bands {
                            let b_row0 = b * PBUF_BAND_ROWS;
                            let g0 = b_row0.max(k);
                            let g1 = (b_row0 + PBUF_BAND_ROWS).min(ld);
                            let r_off = g0 - b_row0;
                            let dst = b * self.band_stride + col_off + r_off;
                            let len = g1 - g0;
                            self.scratch.p_buf[dst..dst + len].copy_from_slice(&tmp[g0..g1]);
                        }
                        self.scratch.col_s = tmp;
                    }
                }
            }
            if self.cache_ready {
                self.col_max.swap(k, target);
                self.col_max_act.swap(k, target);
                self.col_max_upd.swap(k, target);
                self.col_dirty.swap(k, target);
                self.col_touched.swap(k, target);
                self.diag.swap(k, target);
                self.tried_pass.swap(k, target);
            }
        }

        *active_end -= 1;
        if self.p_end > *active_end {
            self.p_end = *active_end;
        }
    }

    // ------------------------------------------------------------------------
    // B12 Single-Pass Optimistic 1x1 & Sub-Blocked SQD Steps
    // ------------------------------------------------------------------------

    /// Single-pass optimistic 1x1 step inside `SubBlockedSqd` (`!use_two_level`).
    /// Returns `Ok(())` on commit, or `Err(col_k_already_updated)` with `self.scratch.col_k[k..ld]`
    /// populated with exact post-subblock `A_tilde[:, k]`.
    fn try_subblock_1x1_col(
        &mut self,
        strategy: PivotStrategy,
        u: f64,
        eff_tol: f64,
        s0: usize,
    ) -> Result<(), bool> {
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_col = k - self.p0;
        let sub_len = k - s0;
        let front_col_off = k * ld;
        let w_col_off = panel_col * w_ld;
        let m = ld - (k + 1);
        let max_l = if strategy == PivotStrategy::Aptp {
            (1.0 / u) * (1.0 + 1e-12)
        } else {
            1.0 / u
        };

        let tol_k = pivot_tol_diag(eff_tol, self.cancel_scale, self.gamma[k]);
        if sub_len == 0 {
            let d = self.front[front_col_off + k];
            if d.is_finite() && d.abs() > tol_k {
                let inv_d = 1.0 / d;
                if inv_d.is_finite() {
                    let ok = fused_scale_copy_check(
                        &mut self.front[front_col_off + k + 1..front_col_off + ld],
                        &mut self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                        inv_d,
                        max_l,
                        self.simd,
                    );
                    if ok {
                        self.front[front_col_off + k] = 1.0;
                        self.scratch.w_buf[w_col_off + k] = 0.0;
                        update_gamma_1x1(
                            &mut self.gamma[..ld],
                            k,
                            &self.front[front_col_off + k + 1..front_col_off + ld],
                            &self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                        );
                        self.record_1x1_meta(d);
                        self.k += 1;
                        return Ok(());
                    }
                    self.front[front_col_off + k + 1..front_col_off + ld]
                        .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
                    self.scratch.ensure_col_k(ld);
                    self.scratch.col_k[k] = d;
                    self.scratch.col_k[k + 1..ld]
                        .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
                    return Err(false);
                }
            }
            self.scratch.ensure_col_k(ld);
            self.scratch.col_k[k..ld]
                .copy_from_slice(&self.front[front_col_off + k..front_col_off + ld]);
            return Err(false);
        }

        let mut l_ptrs: [*const f64; SUB_NB_DEFAULT + 2] = [std::ptr::null(); SUB_NB_DEFAULT + 2];
        let mut w_scalars: [f64; SUB_NB_DEFAULT + 2] = [0.0; SUB_NB_DEFAULT + 2];
        let mut d = self.front[front_col_off + k];
        let mut active_len = 0usize;
        let base_w_col = s0 - self.p0;
        let f_ptr = self.front.as_ptr();
        for j in 0..sub_len {
            let w_kj = self.scratch.w_buf[(base_w_col + j) * w_ld + k];
            if w_kj != 0.0 {
                let l_col_off = (s0 + j) * ld;
                d -= self.front[l_col_off + k] * w_kj;
                l_ptrs[active_len] = unsafe { f_ptr.add(l_col_off + k + 1) };
                w_scalars[active_len] = w_kj;
                active_len += 1;
            }
        }

        let inv_d = if d.is_finite() && d.abs() > tol_k {
            1.0 / d
        } else {
            f64::NAN
        };

        if !inv_d.is_finite() {
            self.scratch.ensure_col_k(ld);
            self.scratch.col_k[k] = d;
            if active_len == 0 {
                self.scratch.col_k[k + 1..ld]
                    .copy_from_slice(&self.front[front_col_off + k + 1..front_col_off + ld]);
            } else {
                unsafe {
                    let _ = fused_gemv_w_max(
                        self.front.as_ptr().add(front_col_off + k + 1),
                        self.scratch.col_k.as_mut_ptr().add(k + 1),
                        m,
                        &l_ptrs[..active_len],
                        &w_scalars[..active_len],
                        self.simd,
                    );
                }
            }
            return Err(false);
        }

        let ok = if active_len == 0 {
            fused_scale_copy_check(
                &mut self.front[front_col_off + k + 1..front_col_off + ld],
                &mut self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                inv_d,
                max_l,
                self.simd,
            )
        } else {
            unsafe {
                fused_gemv_scale_check(
                    self.front.as_mut_ptr().add(front_col_off + k + 1),
                    self.scratch.w_buf.as_mut_ptr().add(w_col_off + k + 1),
                    m,
                    &l_ptrs[..active_len],
                    &w_scalars[..active_len],
                    inv_d,
                    max_l,
                    self.simd,
                )
            }
        };

        if ok {
            self.front[front_col_off + k] = 1.0;
            self.scratch.w_buf[w_col_off + k] = 0.0;
            update_gamma_1x1(
                &mut self.gamma[..ld],
                k,
                &self.front[front_col_off + k + 1..front_col_off + ld],
                &self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
            );
            self.record_1x1_meta(d);
            self.k += 1;
            return Ok(());
        }

        // Exact rollback: restore front[:, k] to post-[s0..k) exact A_tilde[:, k].
        self.front[front_col_off + k] = d;
        self.front[front_col_off + k + 1..front_col_off + ld]
            .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
        self.scratch.ensure_col_k(ld);
        self.scratch.col_k[k] = d;
        self.scratch.col_k[k + 1..ld]
            .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
        Err(true)
    }

    /// Non-destructive optimistic 1x1 step (`!use_two_level`, `panel_len <= PANEL_NB`).
    /// On `false`, leaves `front[:, k]` untouched and populates `self.scratch.col_k[k..ld]`.
    fn try_optimistic_1x1_col(&mut self, strategy: PivotStrategy, u: f64, eff_tol: f64) -> bool {
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_col = k - self.p0;
        let front_col_off = k * ld;
        let w_col_off = panel_col * w_ld;
        let m = ld - (k + 1);
        let max_l = if strategy == PivotStrategy::Aptp {
            (1.0 / u) * (1.0 + 1e-12)
        } else {
            1.0 / u
        };

        let tol_k = pivot_tol_diag(eff_tol, self.cancel_scale, self.gamma[k]);
        if panel_col == 0 {
            let d = self.front[front_col_off + k];
            if d.is_finite() && d.abs() > tol_k {
                let inv_d = 1.0 / d;
                if inv_d.is_finite() {
                    let ok = fused_scale_copy_check(
                        &mut self.front[front_col_off + k + 1..front_col_off + ld],
                        &mut self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                        inv_d,
                        max_l,
                        self.simd,
                    );
                    if ok {
                        self.front[front_col_off + k] = 1.0;
                        self.scratch.w_buf[w_col_off + k] = 0.0;
                        update_gamma_1x1(
                            &mut self.gamma[..ld],
                            k,
                            &self.front[front_col_off + k + 1..front_col_off + ld],
                            &self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                        );
                        self.record_1x1_meta(d);
                        self.k += 1;
                        return true;
                    }
                    self.front[front_col_off + k + 1..front_col_off + ld]
                        .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
                    self.scratch.ensure_col_k(ld);
                    self.scratch.col_k[k] = d;
                    self.scratch.col_k[k + 1..ld]
                        .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
                    return false;
                }
            }
            self.scratch.ensure_col_k(ld);
            self.scratch.col_k[k..ld]
                .copy_from_slice(&self.front[front_col_off + k..front_col_off + ld]);
            return false;
        }

        let mut l_ptrs: [*const f64; PANEL_NB + 2] = [std::ptr::null(); PANEL_NB + 2];
        let mut w_scalars: [f64; PANEL_NB + 2] = [0.0; PANEL_NB + 2];
        let mut d = self.front[front_col_off + k];
        let mut active_len = 0usize;
        let f_ptr = self.front.as_ptr();
        for j in 0..panel_col {
            let w_kj = self.scratch.w_buf[j * w_ld + k];
            if w_kj != 0.0 {
                let l_col_off = (self.p0 + j) * ld;
                d -= self.front[l_col_off + k] * w_kj;
                l_ptrs[active_len] = unsafe { f_ptr.add(l_col_off + k + 1) };
                w_scalars[active_len] = w_kj;
                active_len += 1;
            }
        }

        let diag_ok = d.is_finite() && d.abs() > tol_k;
        let inv_d = if diag_ok { 1.0 / d } else { f64::NAN };

        if active_len == 0 {
            if diag_ok && inv_d.is_finite() {
                let ok = fused_scale_copy_check(
                    &mut self.front[front_col_off + k + 1..front_col_off + ld],
                    &mut self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                    inv_d,
                    max_l,
                    self.simd,
                );
                if ok {
                    self.front[front_col_off + k] = 1.0;
                    self.scratch.w_buf[w_col_off + k] = 0.0;
                    update_gamma_1x1(
                        &mut self.gamma[..ld],
                        k,
                        &self.front[front_col_off + k + 1..front_col_off + ld],
                        &self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                    );
                    self.record_1x1_meta(d);
                    self.k += 1;
                    return true;
                }
                self.front[front_col_off + k + 1..front_col_off + ld]
                    .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
                self.scratch.ensure_col_k(ld);
                self.scratch.col_k[k] = d;
                self.scratch.col_k[k + 1..ld]
                    .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
                return false;
            }
            self.scratch.ensure_col_k(ld);
            self.scratch.col_k[k..ld]
                .copy_from_slice(&self.front[front_col_off + k..front_col_off + ld]);
            return false;
        }

        let (max_abs_w, all_ok) = unsafe {
            fused_gemv_w_max(
                self.front.as_ptr().add(front_col_off + k + 1),
                self.scratch.w_buf.as_mut_ptr().add(w_col_off + k + 1),
                m,
                &l_ptrs[..active_len],
                &w_scalars[..active_len],
                self.simd,
            )
        };

        if diag_ok && all_ok && passes_1x1_threshold(d, max_abs_w, u, tol_k) {
            let aptp_ok = if strategy == PivotStrategy::Aptp {
                if inv_d.is_finite() {
                    let prod = max_abs_w * inv_d.abs();
                    prod.is_finite() && prod <= max_l
                } else {
                    let quot = max_abs_w / d.abs();
                    quot.is_finite() && quot <= max_l
                }
            } else {
                true
            };

            if aptp_ok {
                if inv_d.is_finite() {
                    scale_w_to_l(
                        &self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                        &mut self.front[front_col_off + k + 1..front_col_off + ld],
                        inv_d,
                        self.simd,
                    );
                } else {
                    for r in (k + 1)..ld {
                        self.front[front_col_off + r] = self.scratch.w_buf[w_col_off + r] / d;
                    }
                }
                self.front[front_col_off + k] = 1.0;
                self.scratch.w_buf[w_col_off + k] = 0.0;
                update_gamma_1x1(
                    &mut self.gamma[..ld],
                    k,
                    &self.front[front_col_off + k + 1..front_col_off + ld],
                    &self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld],
                );
                self.record_1x1_meta(d);
                self.k += 1;
                return true;
            }
        }

        self.scratch.ensure_col_k(ld);
        self.scratch.col_k[k] = d;
        self.scratch.col_k[k + 1..ld]
            .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
        false
    }

    // ------------------------------------------------------------------------
    // Speculative 1x1 / 2x2 Pivot-Sequence Replay Across IPM Iterations
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn replay_pivot_hint(
        &mut self,
        n_elim_target: usize,
        hint_piv: &[i8],
        strategy: PivotStrategy,
        u: f64,
        eff_tol: f64,
        pool: Option<&DagThreadPool>,
    ) {
        if hint_piv.len() != n_elim_target {
            return;
        }
        let ld = self.ld;
        let verify_ap = strategy == PivotStrategy::Aptp;

        while self.k < n_elim_target {
            let k = self.k;
            match hint_piv[k] {
                1 => {
                    if self.use_two_level {
                        if self.k >= self.p_end {
                            if self.k > self.p0 {
                                self.flush_outer_panel(pool);
                            }
                            self.open_outer_panel(n_elim_target, pool);
                        } else if self.k - self.s0 >= self.nb_inner {
                            self.flush_inner_panel(pool);
                        }
                        if self
                            .try_optimistic_1x1_two_level(strategy, u, eff_tol, pool)
                            .is_ok()
                        {
                            continue;
                        }
                        break;
                    } else {
                        if self.k - self.p0 >= PANEL_NB {
                            self.flush_outer_panel(pool);
                        }
                        if self.try_optimistic_1x1_col(strategy, u, eff_tol) {
                            continue;
                        }
                        break;
                    }
                }
                2 if k + 1 < n_elim_target && hint_piv[k + 1] == -2 => {
                    if self.use_two_level {
                        if self.k + 2 > self.p_end {
                            if self.k > self.p0 {
                                self.flush_outer_panel(pool);
                            }
                            self.open_outer_panel(n_elim_target, pool);
                        } else if self.k - self.s0 + 2 > self.nb_inner {
                            self.flush_inner_panel(pool);
                        }
                    } else if self.k - self.p0 + 2 > PANEL_NB {
                        self.flush_outer_panel(pool);
                    }
                    self.compute_col_k(k);
                    self.compute_col_r(k + 1);
                    let tol_k = pivot_tol_diag(eff_tol, self.cancel_scale, self.gamma[k]);
                    let tol_k1 = pivot_tol_diag(eff_tol, self.cancel_scale, self.gamma[k + 1]);
                    if let Some(blk) = evaluate_2x2_pivot(
                        self.simd,
                        &self.scratch.col_k,
                        &self.scratch.col_r,
                        k,
                        ld,
                        k,
                        k + 1,
                        u,
                        eff_tol,
                        tol_k,
                        tol_k1,
                        true,
                        verify_ap,
                    ) {
                        self.commit_2x2_kr(k, k + 1, blk);
                        continue;
                    }
                    break;
                }
                _ => break,
            }
        }
    }

    // ------------------------------------------------------------------------
    // Main Threshold Pivoting Passes (Fused B01 + B12 + B07 + Fix #1)
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn run_threshold_passes(
        &mut self,
        n_elim_target: usize,
        strategy: PivotStrategy,
        u: f64,
        eff_tol: f64,
        static_reg: f64,
        pool: Option<&DagThreadPool>,
        allow_subblocked: bool,
    ) {
        let ld = self.ld;
        let verify_ap = strategy == PivotStrategy::Aptp;
        let u_thm = if verify_ap { 0.5 * u } else { u };
        let mut pivot_failures = 0usize;
        let mut pass_id = 0u32;

        loop {
            pass_id += 1;
            let pass_start_k = self.k;

            // Phase A: Uncached mode (B01 2-level for large fronts, or B12 SubBlockedSqd / Fused1x1).
            // Transitions seamlessly into Phase B (B07 V3 cached zero-swap scan) ONLY if a front
            // with `active_end - k >= 32` hits `consec_delays >= 4`.
            if !self.cache_ready {
                let mut active_end = n_elim_target;
                let mut consec_delays = 0usize;
                let mut switched_to_cache = false;

                while self.k < active_end {
                    // Check KKT delay-burst transition (works from BOTH B01 2-level AND B12!).
                    if consec_delays >= KKT_FLUSH_ON_DELAYS {
                        if self.use_two_level {
                            self.flush_outer_panel(pool);
                            self.use_two_level = false;
                        } else {
                            let plen = self.k - self.p0;
                            if plen >= KKT_MIN_FLUSH_PANEL
                                || (consec_delays >= KKT_FLUSH_ON_DELAYS * 4 && plen > 0)
                            {
                                self.flush_outer_panel(pool);
                            }
                        }

                        if active_end - self.k >= KKT_LAZY_CACHE_MIN_REM {
                            if self.k > self.p0 {
                                self.flush_outer_panel(pool);
                            }
                            self.build_or_rebuild_col_max();
                            for c in active_end..n_elim_target {
                                self.tried_pass[c] = pass_id;
                                self.col_touched[c] = false;
                            }
                            switched_to_cache = true;
                            break;
                        }
                    }

                    if self.use_two_level {
                        // B01 2-level row-banded outer/inner panel step.
                        if self.k >= self.p_end {
                            if self.k > self.p0 {
                                self.flush_outer_panel(pool);
                            }
                            self.open_outer_panel(active_end, pool);
                        } else if self.k - self.s0 >= self.nb_inner {
                            self.flush_inner_panel(pool);
                        }

                        // Fast fused & band-parallel optimistic 1x1 step (~98% hit rate on giant fronts).
                        let (a_kk, max_col) =
                            match self.try_optimistic_1x1_two_level(strategy, u, eff_tol, pool) {
                                Ok(()) => {
                                    consec_delays = 0;
                                    continue;
                                }
                                Err(true) => {
                                    let k = self.k;
                                    let a_kk = self.scratch.col_k[k];
                                    let max_col = max_abs_excluding_level(
                                        self.simd,
                                        &self.scratch.col_k,
                                        k,
                                        ld,
                                        k,
                                    );
                                    (a_kk, max_col)
                                }
                                Err(false) => self.compute_col_k_and_max_two_level(),
                            };

                        let k = self.k;
                        let tol_k = pivot_tol_diag(eff_tol, self.cancel_scale, self.gamma[k]);

                        // Fix #1: Immediate local commit for decoupled all-zero columns!
                        if is_decoupled_zero_col_gamma(
                            &self.scratch.col_k,
                            k,
                            ld,
                            k,
                            a_kk,
                            max_col,
                            eff_tol,
                            self.cancel_scale,
                            self.gamma,
                        ) {
                            self.commit_decoupled_zero_col(k, true, static_reg);
                            consec_delays = 0;
                            continue;
                        }

                        if passes_1x1_for_strategy(
                            &self.scratch.col_k,
                            k,
                            ld,
                            k,
                            a_kk,
                            max_col,
                            strategy,
                            u,
                            tol_k,
                        ) {
                            self.commit_1x1_from(k, false);
                            consec_delays = 0;
                            continue;
                        }

                        self.sync_l_inner_to_front(pool);
                        if self.handle_failed_col_k(&mut active_end, strategy, u, eff_tol) {
                            consec_delays = 0;
                        } else {
                            consec_delays += 1;
                        }
                        continue;
                    }

                    // Non-two-level path (`ld < 512` or transitioned out of 2-level):
                    if self.k - self.p0 >= PANEL_NB {
                        self.flush_outer_panel(pool);
                    }

                    // B12 SubBlockedSqd fast path while unpivoted (`pivot_failures < 2`).
                    if allow_subblocked
                        && self.k == self.p0
                        && active_end - self.k > SUB_NB_DEFAULT
                        && pivot_failures < 2
                        && consec_delays == 0
                    {
                        let p0 = self.p0;
                        let p1 = (p0 + PANEL_NB).min(active_end);
                        let mut s0 = p0;
                        let mut failed = false;

                        while s0 < p1 {
                            let s1 = (s0 + SUB_NB_DEFAULT).min(p1);
                            while self.k < s1 {
                                match self.try_subblock_1x1_col(strategy, u, eff_tol, s0) {
                                    Ok(()) => {}
                                    Err(col_k_updated) => {
                                        let flush_start =
                                            if col_k_updated { self.k + 1 } else { self.k };
                                        flush_partial_subblock_from(
                                            self.front,
                                            &self.scratch.w_buf,
                                            self.ld,
                                            self.w_ld,
                                            p0,
                                            p1,
                                            s0,
                                            self.k,
                                            flush_start,
                                            pool,
                                            self.is_nested,
                                        );
                                        self.p0 = self.k;
                                        self.s0 = self.k;
                                        self.p_end = self.k;
                                        failed = true;
                                        break;
                                    }
                                }
                            }
                            if failed {
                                break;
                            }
                            if s1 < p1 {
                                update_remaining_panel_blas3(
                                    self.front,
                                    &self.scratch.w_buf,
                                    self.ld,
                                    self.w_ld,
                                    p0,
                                    p1,
                                    s0,
                                    s1,
                                    pool,
                                    self.is_nested,
                                );
                            }
                            s0 = s1;
                        }

                        if !failed {
                            self.flush_outer_panel(pool);
                            continue;
                        }

                        let k = self.k;
                        let tol_k = pivot_tol_diag(eff_tol, self.cancel_scale, self.gamma[k]);
                        let a_kk = self.scratch.col_k[k];
                        let max_col =
                            max_abs_excluding_level(self.simd, &self.scratch.col_k, k, ld, k);
                        // Fix #1: Immediate local commit for decoupled all-zero columns!
                        if is_decoupled_zero_col_gamma(
                            &self.scratch.col_k,
                            k,
                            ld,
                            k,
                            a_kk,
                            max_col,
                            eff_tol,
                            self.cancel_scale,
                            self.gamma,
                        ) {
                            self.commit_decoupled_zero_col(k, true, static_reg);
                            consec_delays = 0;
                            continue;
                        }
                        pivot_failures += 1;
                        if passes_1x1_for_strategy(
                            &self.scratch.col_k,
                            k,
                            ld,
                            k,
                            a_kk,
                            max_col,
                            strategy,
                            u,
                            tol_k,
                        ) {
                            self.commit_1x1_from(k, false);
                            consec_delays = 0;
                        } else if self.handle_failed_col_k(&mut active_end, strategy, u, eff_tol) {
                            consec_delays = 0;
                        } else {
                            consec_delays += 1;
                        }
                        continue;
                    }

                    // B12 non-destructive optimistic 1x1 column step.
                    if self.try_optimistic_1x1_col(strategy, u, eff_tol) {
                        consec_delays = 0;
                        continue;
                    }

                    let k = self.k;
                    let tol_k = pivot_tol_diag(eff_tol, self.cancel_scale, self.gamma[k]);
                    let a_kk = self.scratch.col_k[k];
                    let max_col = max_abs_excluding_level(self.simd, &self.scratch.col_k, k, ld, k);
                    // Fix #1: Immediate local commit for decoupled all-zero columns!
                    if is_decoupled_zero_col_gamma(
                        &self.scratch.col_k,
                        k,
                        ld,
                        k,
                        a_kk,
                        max_col,
                        eff_tol,
                        self.cancel_scale,
                        self.gamma,
                    ) {
                        self.commit_decoupled_zero_col(k, true, static_reg);
                        consec_delays = 0;
                        continue;
                    }

                    pivot_failures += 1;
                    if passes_1x1_for_strategy(
                        &self.scratch.col_k,
                        k,
                        ld,
                        k,
                        a_kk,
                        max_col,
                        strategy,
                        u,
                        tol_k,
                    ) {
                        self.commit_1x1_from(k, false);
                        consec_delays = 0;
                    } else if self.handle_failed_col_k(&mut active_end, strategy, u, eff_tol) {
                        consec_delays = 0;
                    } else {
                        consec_delays += 1;
                    }
                }

                if !switched_to_cache {
                    self.flush_outer_panel(pool);
                    if self.k >= n_elim_target || self.k == pass_start_k {
                        break;
                    }
                    continue;
                }
            }

            // Phase B (B07 V3 Cached Zero-Swap In-Place Scan with O(1) Necessary-Condition Pruning)
            if pass_id >= 2 && self.k == self.p0 && self.k < n_elim_target {
                let rem = n_elim_target - self.k;
                let mut dirty_cnt = 0usize;
                for c in self.k..n_elim_target {
                    if self.col_dirty[c] {
                        dirty_cnt += 1;
                    }
                }
                if dirty_cnt > 0 && (dirty_cnt * 4 >= rem || dirty_cnt >= 32) {
                    self.build_or_rebuild_col_max();
                }
            }

            let mut cand = self.k;
            let mut consec_dirty_fails = 0usize;

            while cand < n_elim_target {
                let plen = self.k - self.p0;
                if plen >= PANEL_NB
                    || (plen > 0
                        && ((consec_dirty_fails >= KKT_FLUSH_ON_DELAYS
                            && plen >= KKT_MIN_FLUSH_PANEL)
                            || consec_dirty_fails >= KKT_FLUSH_ON_DELAYS * 4))
                {
                    self.flush_outer_panel(pool);
                    consec_dirty_fails = 0;
                }
                if cand < self.k {
                    cand = self.k;
                    continue;
                }
                if self.tried_pass[cand] == pass_id {
                    cand += 1;
                    continue;
                }

                // On retry passes (pass >= 2), skip untouched columns in O(1).
                if pass_id >= 2 && !self.col_touched[cand] {
                    self.tried_pass[cand] = pass_id;
                    cand += 1;
                    continue;
                }

                // O(1) fast path when cache entry for `cand` is clean!
                if !self.col_dirty[cand] {
                    let d_c = self.diag[cand];
                    let cm_c = self.col_max[cand];
                    let cm_act = self.col_max_act[cand];
                    let cm_upd = self.col_max_upd[cand];
                    let tol_c = pivot_tol_diag(eff_tol, self.cancel_scale, self.gamma[cand]);

                    // Case 0 (Fix #1): Decoupled all-zero column -> commit immediately in-place!
                    if d_c.is_finite() && cm_c.is_finite() && d_c.abs() <= tol_c && cm_c <= eff_tol
                    {
                        self.commit_decoupled_zero_col(cand, false, static_reg);
                        consec_dirty_fails = 0;
                        cand += 1;
                        continue;
                    }

                    // Case 1: Guaranteed 1x1 pivot (with finiteness guard for APTP).
                    let inv_ok =
                        !verify_ap || (1.0 / d_c).is_finite() || (cm_c == 0.0 && d_c.is_finite());
                    if inv_ok && passes_1x1_threshold(d_c, cm_c, u, tol_c) {
                        let k = self.k;
                        if cand != k {
                            self.swap_for_commit(k, cand);
                        }
                        if self.k == self.p0 {
                            self.commit_1x1_direct_k();
                        } else {
                            self.compute_col_k(k);
                            self.commit_1x1_from(k, false);
                        }
                        consec_dirty_fails = 0;
                        cand += 1;
                        continue;
                    }

                    // Case 2 (B07 O(1) Necessary-Condition Theorem):
                    // Skip O(1) prune when `|d_c| <= tol_c && cm_c > eff_tol` so refresh can test
                    // per-entry Cauchy-Schwarz cancellation zero-column detection.
                    let may_be_cancel_zero =
                        self.cancel_scale > 0.0 && d_c.is_finite() && d_c.abs() <= tol_c;
                    if !may_be_cancel_zero
                        && (!d_c.is_finite()
                            || !cm_c.is_finite()
                            || cm_act <= eff_tol
                            || d_c.abs() + cm_act < u_thm * cm_upd)
                    {
                        self.tried_pass[cand] = pass_id;
                        self.col_touched[cand] = false;
                        cand += 1;
                        continue;
                    }
                }

                // Refresh dirty or theorem-passing column `cand`.
                let k = self.k;
                let panel_empty = self.k == self.p0;
                let col_k_in_buf = if cand == k && panel_empty {
                    let f0 = k * ld;
                    let a_cc = self.front[f0 + k];
                    let m_act = if k + 1 < n_elim_target {
                        max_abs_slice(self.simd, &self.front[f0 + k + 1..f0 + n_elim_target])
                    } else {
                        0.0
                    };
                    let m_upd = if n_elim_target < ld {
                        max_abs_slice(self.simd, &self.front[f0 + n_elim_target..f0 + ld])
                    } else {
                        0.0
                    };
                    self.diag[k] = a_cc;
                    self.col_max_act[k] = m_act;
                    self.col_max_upd[k] = m_upd;
                    self.col_max[k] = max_propagate_nan(m_act, m_upd);
                    self.col_dirty[k] = false;
                    false
                } else {
                    self.compute_col_k(cand);
                    let a_cc = self.scratch.col_k[cand];
                    let m_act_lo = if cand > k {
                        max_abs_slice(self.simd, &self.scratch.col_k[k..cand])
                    } else {
                        0.0
                    };
                    let m_act_hi = if cand + 1 < n_elim_target {
                        max_abs_slice(self.simd, &self.scratch.col_k[cand + 1..n_elim_target])
                    } else {
                        0.0
                    };
                    let m_act = max_propagate_nan(m_act_lo, m_act_hi);
                    let m_upd = if n_elim_target < ld {
                        max_abs_slice(self.simd, &self.scratch.col_k[n_elim_target..ld])
                    } else {
                        0.0
                    };
                    self.diag[cand] = a_cc;
                    self.col_max_act[cand] = m_act;
                    self.col_max_upd[cand] = m_upd;
                    self.col_max[cand] = max_propagate_nan(m_act, m_upd);
                    self.col_dirty[cand] = false;
                    true
                };

                let a_cc = self.diag[cand];
                let max_col = self.col_max[cand];
                let max_act = self.col_max_act[cand];
                let max_upd = self.col_max_upd[cand];
                let tol_c = pivot_tol_diag(eff_tol, self.cancel_scale, self.gamma[cand]);

                // Fix #1 after refresh: immediate decoupled zero-column commit!
                let is_zero_col = if col_k_in_buf {
                    is_decoupled_zero_col_gamma(
                        &self.scratch.col_k,
                        k,
                        ld,
                        cand,
                        a_cc,
                        max_col,
                        eff_tol,
                        self.cancel_scale,
                        self.gamma,
                    )
                } else {
                    // cand == k && panel_empty => lower triangle column is front[k*ld + k .. k*ld + ld]
                    let f0 = k * ld;
                    is_decoupled_zero_col_gamma(
                        &self.front[f0..f0 + ld],
                        k,
                        ld,
                        k,
                        a_cc,
                        max_col,
                        eff_tol,
                        self.cancel_scale,
                        self.gamma,
                    )
                };
                if is_zero_col {
                    self.commit_decoupled_zero_col(cand, col_k_in_buf, static_reg);
                    consec_dirty_fails = 0;
                    cand += 1;
                    continue;
                }

                // 1x1 check after refresh.
                let inv_ok =
                    !verify_ap || (1.0 / a_cc).is_finite() || (max_col == 0.0 && a_cc.is_finite());
                if inv_ok && passes_1x1_threshold(a_cc, max_col, u, tol_c) {
                    if !col_k_in_buf {
                        self.commit_1x1_direct_k();
                    } else {
                        self.commit_1x1_from(cand, false);
                    }
                    consec_dirty_fails = 0;
                    cand += 1;
                    continue;
                }

                // O(1) Necessary-Condition Theorem Prune after refresh (before scanning partners).
                if !a_cc.is_finite()
                    || !max_col.is_finite()
                    || k + 1 >= n_elim_target
                    || max_act <= eff_tol
                    || a_cc.abs() + max_act < u_thm * max_upd
                {
                    self.tried_pass[cand] = pass_id;
                    self.col_touched[cand] = false;
                    consec_dirty_fails += 1;
                    cand += 1;
                    continue;
                }

                // Smart 2x2 partner search over `k..n_elim_target` with O(1) doomed-partner pruning.
                let committed = self.try_v3_partner(
                    cand,
                    a_cc,
                    max_col,
                    max_upd,
                    n_elim_target,
                    col_k_in_buf,
                    strategy,
                    u,
                    u_thm,
                    eff_tol,
                    verify_ap,
                );

                if committed {
                    consec_dirty_fails = 0;
                    if cand < self.k {
                        cand = self.k;
                    }
                } else {
                    self.tried_pass[cand] = pass_id;
                    self.col_touched[cand] = false;
                    consec_dirty_fails += 1;
                    cand += 1;
                }
            }

            self.flush_outer_panel(pool);

            if self.k >= n_elim_target || self.k == pass_start_k {
                break;
            }
        }
    }

    // ------------------------------------------------------------------------
    // Standard Uncached Partner Search Steps (BK / Rook / True-APTP)
    // ------------------------------------------------------------------------

    #[inline]
    fn handle_failed_col_k(
        &mut self,
        active_end: &mut usize,
        strategy: PivotStrategy,
        u: f64,
        eff_tol: f64,
    ) -> bool {
        if self.k + 1 >= *active_end {
            self.delay_current(active_end);
            return false;
        }
        let ok = match strategy {
            PivotStrategy::BunchKaufman => self.try_bunch_kaufman_step(*active_end, u, eff_tol),
            PivotStrategy::Rook => self.try_rook_step(*active_end, u, eff_tol),
            PivotStrategy::Aptp => self.try_aptp_step(*active_end, u, eff_tol),
        };
        if !ok {
            self.delay_current(active_end);
        }
        ok
    }

    fn try_bunch_kaufman_step(&mut self, active_end: usize, u: f64, eff_tol: f64) -> bool {
        let k = self.k;
        let ld = self.ld;
        let cs = self.cancel_scale;

        let Some((r, off_kr)) = argmax_in_range_excl(&self.scratch.col_k, k, active_end, k) else {
            return false;
        };
        if off_kr <= pivot_tol_pair(eff_tol, cs, self.gamma[k], self.gamma[r]) {
            return false;
        }

        self.compute_col_r(r);
        let a_rr = self.scratch.col_r[r];
        let max_r = max_abs_excluding_level(self.simd, &self.scratch.col_r, k, ld, r);
        let tol_k = pivot_tol_diag(eff_tol, cs, self.gamma[k]);
        let tol_r = pivot_tol_diag(eff_tol, cs, self.gamma[r]);

        if passes_1x1_threshold(a_rr, max_r, u, tol_r) {
            self.commit_1x1_from(r, true);
            return true;
        }

        if let Some(blk) = evaluate_2x2_pivot(
            self.simd,
            &self.scratch.col_k,
            &self.scratch.col_r,
            k,
            ld,
            k,
            r,
            u,
            eff_tol,
            tol_k,
            tol_r,
            true,
            false,
        ) {
            self.commit_2x2_kr(k, r, blk);
            return true;
        }

        false
    }

    fn try_rook_step(&mut self, active_end: usize, u: f64, eff_tol: f64) -> bool {
        let k = self.k;
        let ld = self.ld;
        let cs = self.cancel_scale;

        let mut i = k;
        let max_steps = (active_end - k).min(ROOK_MAX_STEPS);

        for _ in 0..max_steps {
            let Some((r, off_ir)) = argmax_in_range_excl(&self.scratch.col_k, k, active_end, i)
            else {
                return false;
            };
            if off_ir <= pivot_tol_pair(eff_tol, cs, self.gamma[i], self.gamma[r]) {
                return false;
            }

            self.compute_col_r(r);
            let a_rr = self.scratch.col_r[r];
            let max_r = max_abs_excluding_level(self.simd, &self.scratch.col_r, k, ld, r);
            let tol_i = pivot_tol_diag(eff_tol, cs, self.gamma[i]);
            let tol_r = pivot_tol_diag(eff_tol, cs, self.gamma[r]);

            if passes_1x1_threshold(a_rr, max_r, u, tol_r) {
                self.commit_1x1_from(r, true);
                return true;
            }

            if let Some(blk) = evaluate_2x2_pivot(
                self.simd,
                &self.scratch.col_k,
                &self.scratch.col_r,
                k,
                ld,
                i,
                r,
                u,
                eff_tol,
                tol_i,
                tol_r,
                true,
                false,
            ) {
                self.commit_2x2_kr(i, r, blk);
                return true;
            }

            if max_r.is_finite() && off_ir < max_r {
                std::mem::swap(&mut self.scratch.col_k, &mut self.scratch.col_r);
                i = r;
            } else {
                break;
            }
        }

        false
    }

    fn try_aptp_step(&mut self, active_end: usize, u: f64, eff_tol: f64) -> bool {
        let k = self.k;
        let ld = self.ld;
        let cs = self.cancel_scale;

        let Some((r, off_kr)) = argmax_in_range_excl(&self.scratch.col_k, k, active_end, k) else {
            return false;
        };
        if off_kr <= pivot_tol_pair(eff_tol, cs, self.gamma[k], self.gamma[r]) {
            return false;
        }

        self.compute_col_r(r);
        let tol_k = pivot_tol_diag(eff_tol, cs, self.gamma[k]);
        let tol_r = pivot_tol_diag(eff_tol, cs, self.gamma[r]);

        // 1. Test 2x2 (k, r) with Duff-Reid + true APTP rescue.
        if let Some(blk) = evaluate_2x2_pivot(
            self.simd,
            &self.scratch.col_k,
            &self.scratch.col_r,
            k,
            ld,
            k,
            r,
            u,
            eff_tol,
            tol_k,
            tol_r,
            true,
            true,
        ) {
            self.commit_2x2_kr(k, r, blk);
            return true;
        }

        // 2. Test 1x1 on partner r (with NaN-safe + a posteriori finiteness verification).
        let a_rr = self.scratch.col_r[r];
        let max_r = max_abs_excluding_level(self.simd, &self.scratch.col_r, k, ld, r);
        if passes_1x1_for_strategy(
            &self.scratch.col_r,
            k,
            ld,
            r,
            a_rr,
            max_r,
            PivotStrategy::Aptp,
            u,
            tol_r,
        ) {
            self.commit_1x1_from(r, true);
            return true;
        }

        // 3. One-hop rook refinement from r -> s within k..active_end.
        if let Some((s, off_rs)) = argmax_in_range_excl(&self.scratch.col_r, k, active_end, r)
            && s != k
            && off_rs > off_kr
            && off_rs > pivot_tol_pair(eff_tol, cs, self.gamma[r], self.gamma[s])
        {
            self.compute_col_s(s);
            let a_ss = self.scratch.col_s[s];
            let max_s = max_abs_excluding_level(self.simd, &self.scratch.col_s, k, ld, s);
            let tol_s = pivot_tol_diag(eff_tol, cs, self.gamma[s]);
            if passes_1x1_for_strategy(
                &self.scratch.col_s,
                k,
                ld,
                s,
                a_ss,
                max_s,
                PivotStrategy::Aptp,
                u,
                tol_s,
            ) {
                std::mem::swap(&mut self.scratch.col_r, &mut self.scratch.col_s);
                self.commit_1x1_from(s, true);
                return true;
            }
            if let Some(blk) = evaluate_2x2_pivot(
                self.simd,
                &self.scratch.col_r,
                &self.scratch.col_s,
                k,
                ld,
                r,
                s,
                u,
                eff_tol,
                tol_r,
                tol_s,
                true,
                true,
            ) {
                std::mem::swap(&mut self.scratch.col_k, &mut self.scratch.col_r);
                std::mem::swap(&mut self.scratch.col_r, &mut self.scratch.col_s);
                self.commit_2x2_kr(r, s, blk);
                return true;
            }
        }

        false
    }

    // ------------------------------------------------------------------------
    // B07 V3 Smart Cached Partner Search with O(1) Doomed-Partner Pruning
    // ------------------------------------------------------------------------

    #[allow(clippy::too_many_arguments)]
    fn try_v3_partner(
        &mut self,
        cand: usize,
        a_cc: f64,
        max_col_c: f64,
        max_upd_c: f64,
        n_elim_target: usize,
        mut col_k_in_buf: bool,
        strategy: PivotStrategy,
        u: f64,
        u_prune: f64,
        eff_tol: f64,
        verify_ap: bool,
    ) -> bool {
        let k = self.k;
        let ld = self.ld;
        let cs = self.cancel_scale;
        let f0 = cand * ld;
        let tol_c = pivot_tol_diag(eff_tol, cs, self.gamma[cand]);
        const TOP_K: usize = 2;

        let mut cands = [(0usize, 0.0f64, false); TOP_K];
        let mut n_cands = 0usize;

        for r in k..n_elim_target {
            if r == cand {
                continue;
            }
            let val = if col_k_in_buf {
                self.scratch.col_k[r]
            } else {
                // Only reached when cand == k && panel_empty, so r > k is in lower triangle.
                self.front[f0 + r]
            };
            let abs_d21 = val.abs();
            if !abs_d21.is_finite()
                || abs_d21 <= pivot_tol_pair(eff_tol, cs, self.gamma[cand], self.gamma[r])
            {
                continue;
            }

            // O(1) doomed-partner pruning when `r` is clean in cache.
            let mut r_known_1x1 = false;
            if !self.col_dirty[r] {
                let d22 = self.diag[r];
                let cm_r = self.col_max[r];
                if !d22.is_finite() || !cm_r.is_finite() {
                    continue;
                }
                let tol_r = pivot_tol_diag(eff_tol, cs, self.gamma[r]);
                let inv_ok = !verify_ap || (1.0 / d22).is_finite() || cm_r == 0.0;
                r_known_1x1 = inv_ok && passes_1x1_threshold(d22, cm_r, u, tol_r);
                if !r_known_1x1 {
                    let gk_lb = if abs_d21 < max_col_c {
                        max_col_c
                    } else {
                        max_upd_c
                    };
                    let gr_lb = if abs_d21 < cm_r {
                        cm_r
                    } else {
                        self.col_max_upd[r]
                    };
                    let ok_2x2 =
                        match dr_margin_scalar(a_cc, val, d22, gk_lb, gr_lb, eff_tol, tol_c, tol_r)
                        {
                            Some(margin) => margin >= u_prune,
                            None => false,
                        };
                    if !ok_2x2 {
                        continue;
                    }
                }
            }

            // RatioMax1 scoring: `|A_{rk}| / max(1.0, col_max[r])`.
            let cm = if self.col_dirty[r] || !self.col_max[r].is_finite() {
                1.0
            } else {
                self.col_max[r].max(1.0)
            };
            let score = abs_d21 / cm;

            if n_cands < TOP_K {
                cands[n_cands] = (r, score, r_known_1x1);
                n_cands += 1;
                if n_cands == 2 && cands[1].1 > cands[0].1 {
                    cands.swap(0, 1);
                }
            } else if score > cands[TOP_K - 1].1 {
                cands[TOP_K - 1] = (r, score, r_known_1x1);
                if cands[1].1 > cands[0].1 {
                    cands.swap(0, 1);
                }
            }
        }

        if n_cands == 0 {
            return false;
        }

        let prefer_2x2_first = strategy == PivotStrategy::Aptp;

        for &(r, _score, r_known_1x1) in &cands[..n_cands] {
            self.compute_col_r(r);
            let a_rr = self.scratch.col_r[r];
            let m_act_lo = if r > k {
                max_abs_slice(self.simd, &self.scratch.col_r[k..r])
            } else {
                0.0
            };
            let m_act_hi = if r + 1 < n_elim_target {
                max_abs_slice(self.simd, &self.scratch.col_r[r + 1..n_elim_target])
            } else {
                0.0
            };
            let m_act_r = max_propagate_nan(m_act_lo, m_act_hi);
            let m_upd_r = if n_elim_target < ld {
                max_abs_slice(self.simd, &self.scratch.col_r[n_elim_target..ld])
            } else {
                0.0
            };
            let max_r = max_propagate_nan(m_act_r, m_upd_r);
            self.diag[r] = a_rr;
            self.col_max_act[r] = m_act_r;
            self.col_max_upd[r] = m_upd_r;
            self.col_max[r] = max_r;
            self.col_dirty[r] = false;

            let tol_r = pivot_tol_diag(eff_tol, cs, self.gamma[r]);
            if !prefer_2x2_first
                && (r_known_1x1
                    || passes_1x1_for_strategy(
                        &self.scratch.col_r,
                        k,
                        ld,
                        r,
                        a_rr,
                        max_r,
                        strategy,
                        u,
                        tol_r,
                    ))
            {
                self.commit_1x1_from(r, true);
                return true;
            }

            if !col_k_in_buf {
                self.scratch.ensure_col_k(ld);
                self.scratch.col_k[k..ld].copy_from_slice(&self.front[f0 + k..f0 + ld]);
                col_k_in_buf = true;
            }

            if let Some(blk) = evaluate_2x2_pivot(
                self.simd,
                &self.scratch.col_k,
                &self.scratch.col_r,
                k,
                ld,
                cand,
                r,
                u,
                eff_tol,
                tol_c,
                tol_r,
                true,
                verify_ap,
            ) {
                self.commit_2x2_kr(cand, r, blk);
                return true;
            }

            if prefer_2x2_first
                && (r_known_1x1
                    || passes_1x1_for_strategy(
                        &self.scratch.col_r,
                        k,
                        ld,
                        r,
                        a_rr,
                        max_r,
                        strategy,
                        u,
                        tol_r,
                    ))
            {
                self.commit_1x1_from(r, true);
                return true;
            }
        }

        // One-hop rook refinement in APTP mode if partner `s` passes the O(1) screen.
        if strategy == PivotStrategy::Aptp {
            let r = cands[n_cands - 1].0;
            let off_kr = if col_k_in_buf {
                self.scratch.col_k[r].abs()
            } else {
                self.front[f0 + r].abs()
            };
            if let Some((s, off_rs)) =
                argmax_in_range_excl(&self.scratch.col_r, k, n_elim_target, r)
                && s != cand
                && off_rs > off_kr
                && off_rs > pivot_tol_pair(eff_tol, cs, self.gamma[r], self.gamma[s])
            {
                let tol_r = pivot_tol_diag(eff_tol, cs, self.gamma[r]);
                let tol_s = pivot_tol_diag(eff_tol, cs, self.gamma[s]);
                let mut skip_s = false;
                if !self.col_dirty[s] {
                    let d_ss = self.diag[s];
                    let cm_s = self.col_max[s];
                    if !d_ss.is_finite() || !cm_s.is_finite() {
                        skip_s = true;
                    } else if !passes_1x1_threshold(d_ss, cm_s, u, tol_s) {
                        let gr_lb = if off_rs < self.col_max[r] {
                            self.col_max[r]
                        } else {
                            self.col_max_upd[r]
                        };
                        let gs_lb = if off_rs < cm_s {
                            cm_s
                        } else {
                            self.col_max_upd[s]
                        };
                        let ok = match dr_margin_scalar(
                            self.scratch.col_r[r],
                            self.scratch.col_r[s],
                            d_ss,
                            gr_lb,
                            gs_lb,
                            eff_tol,
                            tol_r,
                            tol_s,
                        ) {
                            Some(m) => m >= u_prune,
                            None => false,
                        };
                        if !ok {
                            skip_s = true;
                        }
                    }
                }
                if !skip_s {
                    self.compute_col_s(s);
                    let a_ss = self.scratch.col_s[s];
                    let max_s = max_abs_excluding_level(self.simd, &self.scratch.col_s, k, ld, s);
                    if passes_1x1_for_strategy(
                        &self.scratch.col_s,
                        k,
                        ld,
                        s,
                        a_ss,
                        max_s,
                        PivotStrategy::Aptp,
                        u,
                        tol_s,
                    ) {
                        std::mem::swap(&mut self.scratch.col_r, &mut self.scratch.col_s);
                        self.commit_1x1_from(s, true);
                        return true;
                    }
                    if let Some(blk) = evaluate_2x2_pivot(
                        self.simd,
                        &self.scratch.col_r,
                        &self.scratch.col_s,
                        k,
                        ld,
                        r,
                        s,
                        u,
                        eff_tol,
                        tol_r,
                        tol_s,
                        true,
                        verify_ap,
                    ) {
                        std::mem::swap(&mut self.scratch.col_k, &mut self.scratch.col_r);
                        std::mem::swap(&mut self.scratch.col_r, &mut self.scratch.col_s);
                        self.commit_2x2_kr(r, s, blk);
                        return true;
                    }
                }
            }
        }

        false
    }

    // ------------------------------------------------------------------------
    // Root-Front Fallback (Phase 2 Loose Threshold + Phase 3 O(m^2) Batch Zero)
    // ------------------------------------------------------------------------

    /// Root-front fallback when remaining columns `k..n_elim_target` failed normal threshold `u`.
    ///
    /// Cascade:
    /// 1. Looser threshold `u_loose = (u * 1e-3).max(1e-10).min(u)`.
    /// 2. Largest remaining diagonal or largest nonsingular 2x2 pair in `k..n_elim_target`.
    /// 3. Once `best_diag <= eff_tol && best_off <= eff_tol`, batch-commits ALL remaining
    ///    `n_elim_target - self.k` columns in ONE O(n) loop (`O(z^3) -> O(z * ld)`!).
    #[allow(clippy::too_many_arguments)]
    fn finish_root_remaining(
        &mut self,
        n_elim_target: usize,
        strategy: PivotStrategy,
        u: f64,
        eff_tol: f64,
        static_reg: f64,
        pool: Option<&DagThreadPool>,
    ) {
        self.flush_outer_panel(pool);
        self.use_two_level = false;

        // Phase 2: retry with looser threshold `u * 1e-3`.
        let u_loose = (u * 1e-3).max(1e-10).min(u);
        if self.cache_ready {
            for t in &mut self.col_touched[self.k..n_elim_target] {
                *t = true;
            }
            for p in &mut self.tried_pass[self.k..n_elim_target] {
                *p = 0;
            }
        }
        self.run_threshold_passes(
            n_elim_target,
            strategy,
            u_loose,
            eff_tol,
            static_reg,
            pool,
            false,
        );

        // Phase 3: force remaining root columns via largest diagonal / 2x2 pair / batch reg / batch zero.
        let ld = self.ld;
        let cs = self.cancel_scale;
        self.flush_outer_panel(pool);
        self.cache_ready = false;

        while self.k < n_elim_target {
            self.flush_outer_panel(pool);
            let k = self.k;

            let mut best_diag_idx = k;
            let mut best_diag = -1.0f64;
            for i in k..n_elim_target {
                let v = self.front[i * ld + i].abs();
                let tol_i = pivot_tol_diag(eff_tol, cs, self.gamma[i]);
                if v.is_finite() && v > tol_i && v > best_diag {
                    best_diag = v;
                    best_diag_idx = i;
                }
            }

            let mut best_p = k;
            let mut best_q = k;
            let mut best_off = -1.0f64;
            for p in k..n_elim_target {
                let col_off = p * ld;
                let gp = self.gamma[p];
                for q in (p + 1)..n_elim_target {
                    let v = self.front[col_off + q].abs();
                    let tol_pq = pivot_tol_pair(eff_tol, cs, gp, self.gamma[q]);
                    if v.is_finite() && v > tol_pq && v > best_off {
                        best_off = v;
                        best_p = p;
                        best_q = q;
                    }
                }
            }

            if best_diag > 0.0 && best_diag >= best_off {
                self.compute_col_k(best_diag_idx);
                self.commit_1x1_from(best_diag_idx, false);
                self.flush_outer_panel(pool);
                continue;
            }

            if best_off > 0.0 {
                self.compute_col_k(best_p);
                self.compute_col_r(best_q);
                let tol_p = pivot_tol_diag(eff_tol, cs, self.gamma[best_p]);
                let tol_q = pivot_tol_diag(eff_tol, cs, self.gamma[best_q]);
                if let Some(blk) = evaluate_2x2_pivot(
                    self.simd,
                    &self.scratch.col_k,
                    &self.scratch.col_r,
                    k,
                    ld,
                    best_p,
                    best_q,
                    u_loose,
                    eff_tol,
                    tol_p,
                    tol_q,
                    false,
                    false,
                ) {
                    self.commit_2x2_kr(best_p, best_q, blk);
                    self.flush_outer_panel(pool);
                    continue;
                }
                if best_diag > 0.0 {
                    self.compute_col_k(best_diag_idx);
                    self.commit_1x1_from(best_diag_idx, false);
                    self.flush_outer_panel(pool);
                    continue;
                }
            }

            // Fix #2: Once all remaining entries in `(k..n_elim_target) x (k..n_elim_target)` are
            // `<= per-pivot tol` (or non-finite), batch-commit ALL remaining columns in ONE loop
            // instead of rescanning the O(m^2) triangle per zero pivot (`O(z^3) -> O(z * ld)`!).
            if best_diag <= 0.0 && best_off <= 0.0 {
                if static_reg > 0.0 {
                    while self.k < n_elim_target {
                        if self.k - self.p0 >= PANEL_NB {
                            self.flush_outer_panel(pool);
                        }
                        let cur = self.k;
                        self.compute_col_k(cur);
                        let a_kk = if self.scratch.col_k[cur].is_finite() {
                            self.scratch.col_k[cur]
                        } else {
                            0.0
                        };
                        self.scratch.col_k[cur] = if a_kk < 0.0 {
                            a_kk - static_reg
                        } else {
                            a_kk + static_reg
                        };
                        self.num_static_reg += 1;
                        self.commit_1x1_from(cur, false);
                    }
                    self.flush_outer_panel(pool);
                } else {
                    while self.k < n_elim_target {
                        let cur = self.k;
                        self.d_diag.push(0.0);
                        self.d_sub.push(0.0);
                        self.pivot_type.push(0);
                        self.num_zero += 1;
                        self.zero_eigs += 1;
                        let f0 = cur * ld;
                        self.front[f0 + cur] = 1.0;
                        if cur + 1 < ld {
                            self.front[f0 + cur + 1..f0 + ld].fill(0.0);
                        }
                        self.k += 1;
                        self.p0 = self.k;
                        self.s0 = self.k;
                        self.p_end = self.k;
                        self.l_synced_to = self.k;
                    }
                }
                break;
            }

            // Rare fallback: `best_off > eff_tol` but the 2x2 block was singular/non-finite.
            if static_reg > 0.0 {
                self.compute_col_k(k);
                let a_kk = if self.scratch.col_k[k].is_finite() {
                    self.scratch.col_k[k]
                } else {
                    0.0
                };
                self.scratch.col_k[k] = if a_kk < 0.0 {
                    a_kk - static_reg
                } else {
                    a_kk + static_reg
                };
                self.num_static_reg += 1;
                self.commit_1x1_from(k, false);
                self.flush_outer_panel(pool);
            } else {
                self.commit_zero_pivot();
                self.p0 = self.k;
                self.s0 = self.k;
                self.p_end = self.k;
                self.l_synced_to = self.k;
            }
        }
    }
}

/// Factors the first `n_elim_target` columns of a dense lower-triangular frontal matrix
/// (`front_size x front_size`, column-major) using threshold pivoting (1x1 and 2x2 Duff-Reid /
/// Bunch-Kaufman / Rook / APTP pivots) with delayed pivots and blocked BLAS-3 Schur updates.
///
/// # Layout & Postconditions
/// - On entry: `front` stores the lower triangle (`row >= col`, index `col * front_size + row`)
///   of a symmetric `front_size x front_size` frontal matrix. Columns `0..n_elim_target` are
///   fully summed; columns `n_elim_target..front_size` are update columns and are never pivoted.
/// - On exit (with `nelim = result.nelim <= n_elim_target`):
///   - Columns `0..nelim` of `front` hold the unit block-lower-triangular factor $L_{:, 0..\text{nelim}}$
///     (`front[j * ld + j] == 1.0`, and `front[j * ld + j + 1] == 0.0` when `pivot_type[j] == 2`).
///   - Columns `nelim..n_elim_target` hold the `num_delayed = n_elim_target - nelim` delayed
///     columns (always 0 when `is_root == true`).
///   - The lower triangle of `(nelim..front_size) x (nelim..front_size)` holds the exact updated
///     Schur complement $S = A_{22} - L_{21} D_{11} L_{21}^T$.
///   - `result.local_perm` maps each final front position to its original local position, with
///     `local_perm[i] == i` for all `i in n_elim_target..front_size`.
#[allow(clippy::too_many_arguments)]
pub fn factor_front_partial(
    front: &mut [f64],
    front_size: usize,
    n_elim_target: usize,
    is_root: bool,
    strategy: PivotStrategy,
    u: f64,
    small_pivot_tol: f64,
    static_reg: f64,
    pool: Option<&DagThreadPool>,
) -> FrontFactorResult {
    let min_len = front_size
        .checked_mul(front_size)
        .expect("front_size overflow");
    assert!(
        front.len() >= min_len,
        "front buffer length {} < front_size^2 ({min_len})",
        front.len(),
    );
    let mut local_perm: Vec<usize> = (0..front_size).collect();
    let mut res = factor_front_partial_in_place(
        front,
        &mut local_perm,
        front_size,
        n_elim_target,
        is_root,
        strategy,
        u,
        small_pivot_tol,
        static_reg,
        pool,
        false,
    );
    res.local_perm = local_perm;
    res
}

/// Internal zero-copy multifrontal entry point that permutes `front_rows` directly in-place
/// (avoiding per-supernode `local_perm` heap allocation and gather copy) and supports
/// deadlock-free idle-aware nested intra-front parallelism when `is_nested == true`.
///
/// The returned `FrontFactorResult` has `local_perm: Vec::new()` because `front_rows` has
/// already been permuted in place.
#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_front_partial_in_place(
    front: &mut [f64],
    front_rows: &mut [usize],
    front_size: usize,
    n_elim_target: usize,
    is_root: bool,
    strategy: PivotStrategy,
    u: f64,
    small_pivot_tol: f64,
    static_reg: f64,
    pool: Option<&DagThreadPool>,
    is_nested: bool,
) -> FrontFactorResult {
    factor_front_partial_in_place_with_hint(
        front,
        front_rows,
        front_size,
        n_elim_target,
        is_root,
        strategy,
        u,
        small_pivot_tol,
        static_reg,
        pool,
        is_nested,
        None,
    )
}

/// Same as [`factor_front_partial_in_place`] with an optional speculative `1x1`/`2x2` pivot-sequence
/// hint from the previous IPM iteration (initializes per-pivot `gamma` from the front diagonal).
#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_front_partial_in_place_with_hint(
    front: &mut [f64],
    front_rows: &mut [usize],
    front_size: usize,
    n_elim_target: usize,
    is_root: bool,
    strategy: PivotStrategy,
    u: f64,
    small_pivot_tol: f64,
    static_reg: f64,
    pool: Option<&DagThreadPool>,
    is_nested: bool,
    pivot_hint: Option<PivotHintRef<'_>>,
) -> FrontFactorResult {
    let mut gamma = vec![0.0f64; front_size];
    for i in 0..front_size {
        gamma[i] = front[i * front_size + i].abs();
    }
    factor_front_partial_in_place_with_gamma(
        front,
        front_rows,
        &mut gamma,
        front_size,
        n_elim_target,
        is_root,
        strategy,
        u,
        small_pivot_tol,
        static_reg,
        pool,
        is_nested,
        pivot_hint,
    )
}

/// Same as [`factor_front_partial_in_place_with_hint`], accepting caller-supplied per-row
/// cancellation accumulators `gamma` (`len >= front_size`) carried across contribution blocks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_front_partial_in_place_with_gamma(
    front: &mut [f64],
    front_rows: &mut [usize],
    gamma: &mut [f64],
    front_size: usize,
    n_elim_target: usize,
    is_root: bool,
    strategy: PivotStrategy,
    u: f64,
    small_pivot_tol: f64,
    static_reg: f64,
    pool: Option<&DagThreadPool>,
    is_nested: bool,
    pivot_hint: Option<PivotHintRef<'_>>,
) -> FrontFactorResult {
    let min_len = front_size
        .checked_mul(front_size)
        .expect("front_size overflow");
    assert!(
        front.len() >= min_len,
        "front buffer length {} < front_size^2 ({min_len})",
        front.len(),
    );
    debug_assert_eq!(front_rows.len(), front_size);
    debug_assert!(gamma.len() >= front_size);
    let n_elim_target = n_elim_target.min(front_size);
    if front_size == 0 || n_elim_target == 0 {
        return FrontFactorResult {
            nelim: 0,
            local_perm: Vec::new(),
            d_diag: Vec::new(),
            d_sub: Vec::new(),
            pivot_type: Vec::new(),
            num_2x2: 0,
            num_delayed: 0,
            num_zero: 0,
            num_static_reg: 0,
            pos_eigs: 0,
            neg_eigs: 0,
            zero_eigs: 0,
        };
    }

    let u = if u.is_finite() {
        u.clamp(1e-12, 0.5)
    } else {
        0.01
    };
    let small_pivot_tol = if small_pivot_tol.is_finite() {
        small_pivot_tol.max(0.0)
    } else {
        1e-12
    };
    let static_reg = if static_reg.is_finite() {
        static_reg.max(0.0)
    } else {
        0.0
    };

    let simd = active_simd_level();
    let cancel_scale = cancel_scale_from_tol(small_pivot_tol);

    // Fix #3: Scale `small_pivot_tol` relative to the front's max finite entry norm for full
    // scale invariance across tiny (`bcsstm38`, `1e-35`) and huge (`hi2010`, `1e6`) matrices.
    // Small fronts (`front_size <= SMALL_FAST_MAX`) use the zero-dispatch stack path.
    let eff_tol = if small_pivot_tol > 0.0 {
        let front_scale = if front_size <= SMALL_FAST_MAX {
            compute_front_scale_small(front, front_size, n_elim_target)
        } else {
            compute_front_scale(front, front_size, n_elim_target, simd, pool, is_nested)
        };
        if front_scale > 0.0 {
            let scaled = small_pivot_tol * front_scale;
            if scaled.is_finite() {
                scaled
            } else {
                small_pivot_tol
            }
        } else {
            small_pivot_tol
        }
    } else {
        0.0
    };

    // Speed Win #2 (B12): Stack-backed single-column fast path (`n_elim_target == 1`).
    if n_elim_target == 1 {
        if let Some(res) =
            try_single_col_fast_path(front, gamma, front_size, u, eff_tol, cancel_scale, simd)
        {
            return res;
        }
    }

    // V2-D Small-Front Zero-Alloc Stack-Backed Micro-Factorizer (`front_size <= SMALL_FAST_MAX`).
    if front_size <= SMALL_FAST_MAX {
        return factor_front_small_buffered(
            front,
            front_rows,
            gamma,
            front_size,
            n_elim_target,
            is_root,
            strategy,
            u,
            small_pivot_tol,
            static_reg,
            pivot_hint,
            Vec::new(),
            Vec::new(),
            Vec::new(),
        );
    }

    let mut guard = ScratchGuard::take();

    // Speed Win #2 + #1 (B12 PureDefinite + B01 NB_OUTER): Zero-swap definite fast path when
    // all initial diagonals in `0..n_elim_target` are finite, > per-pivot tol, and same-sign.
    let mut used_replay = false;
    let mut st = if let Some(sign) = check_all_diag_same_sign(
        front,
        gamma,
        front_size,
        n_elim_target,
        eff_tol,
        cancel_scale,
    ) {
        match try_pure_definite_no_swap(
            front,
            gamma,
            &mut guard.0,
            front_size,
            n_elim_target,
            sign,
            u,
            eff_tol,
            cancel_scale,
            pool,
            is_nested,
            simd,
        ) {
            Ok(res) => return res,
            Err((k_done, d_diag_done)) => {
                let scratch = guard.into_inner();
                FrontState::resume_from_definite(
                    front,
                    front_rows,
                    gamma,
                    cancel_scale,
                    scratch,
                    front_size,
                    n_elim_target,
                    k_done,
                    d_diag_done,
                    sign,
                    simd,
                    is_nested,
                )
            }
        }
    } else {
        if let Some(hint) = pivot_hint
            && hint.pivot_type.len() == n_elim_target
        {
            if !hint.col_order.is_empty() && hint.col_order.len() == n_elim_target {
                apply_local_col_order(front, front_rows, gamma, front_size, hint.col_order);
            }
            used_replay = true;
        }
        let scratch = guard.into_inner();
        FrontState::new(
            front,
            front_rows,
            gamma,
            cancel_scale,
            scratch,
            front_size,
            n_elim_target,
            simd,
            is_nested,
        )
    };

    if used_replay && let Some(hint) = pivot_hint {
        st.replay_pivot_hint(n_elim_target, hint.pivot_type, strategy, u, eff_tol, pool);
    }

    // Phase 1: threshold pivoting over `st.k..n_elim_target` (B01 2-level / B12 SubBlockedSqd / B07 KKT V3).
    if st.k < n_elim_target {
        let allow_subblocked = !st.use_two_level;
        st.run_threshold_passes(
            n_elim_target,
            strategy,
            u,
            eff_tol,
            static_reg,
            pool,
            allow_subblocked,
        );
    }

    // Phase 2 & 3 (root only): eliminate any remaining columns via looser threshold / batch fallback.
    if is_root && st.k < n_elim_target {
        st.finish_root_remaining(n_elim_target, strategy, u, eff_tol, static_reg, pool);
    }

    // Final flush ensures trailing Schur complement is 100% up-to-date.
    st.flush_outer_panel(pool);

    let nelim = st.k;
    debug_assert_eq!(st.d_diag.len(), nelim);
    debug_assert_eq!(st.d_sub.len(), nelim);
    debug_assert_eq!(st.pivot_type.len(), nelim);
    debug_assert_eq!(st.pos_eigs + st.neg_eigs + st.zero_eigs, nelim);
    debug_assert!(!is_root || nelim == n_elim_target);

    FrontFactorResult {
        nelim,
        local_perm: Vec::new(),
        d_diag: std::mem::take(&mut st.d_diag),
        d_sub: std::mem::take(&mut st.d_sub),
        pivot_type: std::mem::take(&mut st.pivot_type),
        num_2x2: st.num_2x2,
        num_delayed: n_elim_target - nelim,
        num_zero: st.num_zero,
        num_static_reg: st.num_static_reg,
        pos_eigs: st.pos_eigs,
        neg_eigs: st.neg_eigs,
        zero_eigs: st.zero_eigs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Simple deterministic PRNG (xorshift64*) for reproducible tests.
    struct Rng(u64);
    impl Rng {
        fn new(seed: u64) -> Self {
            Self(seed.max(1))
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            self.0 = x;
            x.wrapping_mul(0x2545_F491_4F6C_DD1D)
        }
        fn next_f64(&mut self) -> f64 {
            // Uniform in [-1, 1]
            let u = (self.next_u64() >> 11) as f64 / ((1u64 << 53) as f64);
            2.0 * u - 1.0
        }
    }

    /// Reads symmetric entry `(i, j)` from a full column-major matrix storing lower triangle.
    fn get_sym(mat: &[f64], n: usize, i: usize, j: usize) -> f64 {
        if i >= j {
            mat[j * n + i]
        } else {
            mat[i * n + j]
        }
    }

    /// Sets symmetric entry `(i, j)` in lower triangle (writes only `row >= col`).
    fn set_sym(mat: &mut [f64], n: usize, i: usize, j: usize, v: f64) {
        if i >= j {
            mat[j * n + i] = v;
        } else {
            mat[i * n + j] = v;
        }
    }

    /// Reconstructs `P A P^T` from factored `front` (containing `L` in cols `0..nelim` and
    /// trailing Schur complement `S` in `(nelim..n) x (nelim..n)`) and `res` (`D`),
    /// returning the max entrywise error `max |reconstructed - P A P^T|`.
    fn max_reconstruction_error(
        orig_lower: &[f64],
        factored: &[f64],
        n: usize,
        res: &FrontFactorResult,
    ) -> f64 {
        let nelim = res.nelim;

        // Build full L (n x nelim)
        let mut l_mat = vec![0.0f64; n * nelim];
        for j in 0..nelim {
            l_mat[j * n + j] = 1.0;
            for i in (j + 1)..n {
                l_mat[j * n + i] = factored[j * n + i];
            }
            if res.pivot_type[j] == 2 {
                assert_eq!(res.pivot_type[j + 1], -2);
                assert_eq!(l_mat[j * n + j + 1], 0.0);
            }
        }

        // Compute W = L * D (n x nelim)
        let mut w_mat = vec![0.0f64; n * nelim];
        let mut k = 0;
        while k < nelim {
            match res.pivot_type[k] {
                1 => {
                    let d = res.d_diag[k];
                    for i in 0..n {
                        w_mat[k * n + i] = l_mat[k * n + i] * d;
                    }
                    k += 1;
                }
                2 => {
                    let d11 = res.d_diag[k];
                    let d21 = res.d_sub[k];
                    let d22 = res.d_diag[k + 1];
                    for i in 0..n {
                        let l1 = l_mat[k * n + i];
                        let l2 = l_mat[(k + 1) * n + i];
                        w_mat[k * n + i] = l1 * d11 + l2 * d21;
                        w_mat[(k + 1) * n + i] = l1 * d21 + l2 * d22;
                    }
                    k += 2;
                }
                0 => {
                    k += 1;
                }
                other => panic!("unexpected pivot_type {other}"),
            }
        }

        // Reconstruct M = L * D * L^T + [[0, 0], [0, S]] and compare with P A P^T
        let mut max_err = 0.0f64;
        for j in 0..n {
            for i in j..n {
                let mut val = 0.0f64;
                for c in 0..nelim {
                    val += w_mat[c * n + i] * l_mat[c * n + j];
                }
                if i >= nelim && j >= nelim {
                    val += factored[j * n + i];
                }
                let orig = get_sym(orig_lower, n, res.local_perm[i], res.local_perm[j]);
                let err = (val - orig).abs();
                if err > max_err {
                    max_err = err;
                }
            }
        }
        max_err
    }

    /// Verifies that `perm` is a valid permutation of `0..n` and preserves `n_elim_target..n`.
    fn assert_valid_perm(perm: &[usize], n: usize, n_elim_target: usize) {
        assert_eq!(perm.len(), n);
        let mut seen = vec![false; n];
        for (pos, &orig) in perm.iter().enumerate() {
            assert!(orig < n, "perm[{pos}] = {orig} out of bounds");
            assert!(!seen[orig], "duplicate index {orig} in perm");
            seen[orig] = true;
            if pos >= n_elim_target {
                assert_eq!(
                    orig, pos,
                    "update row {pos} was illegally pivoted to {orig}"
                );
            }
        }
    }

    /// Builds a symmetric matrix `Q * diag(eigs) * Q^T` using random Householder reflections.
    fn make_known_spectrum(eigs: &[f64], seed: u64) -> Vec<f64> {
        let n = eigs.len();
        let mut a = vec![0.0f64; n * n];
        for i in 0..n {
            a[i * n + i] = eigs[i];
        }
        let mut rng = Rng::new(seed);
        for _ in 0..(n.min(8) + 2) {
            let v: Vec<f64> = (0..n).map(|_| rng.next_f64()).collect();
            let norm2: f64 = v.iter().map(|x| x * x).sum();
            if norm2 < 1e-12 {
                continue;
            }
            let beta = 2.0 / norm2;
            let mut p = vec![0.0f64; n];
            for j in 0..n {
                for i in 0..n {
                    p[i] += a[j * n + i] * v[j];
                }
            }
            for x in &mut p {
                *x *= beta;
            }
            let vtp: f64 = v.iter().zip(p.iter()).map(|(x, y)| x * y).sum();
            let alpha = 0.5 * beta * vtp;
            let mut w = vec![0.0f64; n];
            for i in 0..n {
                w[i] = p[i] - alpha * v[i];
            }
            for j in 0..n {
                for i in 0..n {
                    a[j * n + i] -= v[i] * w[j] + w[i] * v[j];
                }
            }
        }
        // Poison upper triangle to ensure dense_ldlt never reads it.
        for j in 0..n {
            for i in 0..j {
                a[j * n + i] = f64::NAN;
            }
        }
        a
    }

    #[test]
    fn small_rank_updates_preserve_the_upper_triangle_and_edges() {
        let simd = active_simd_level();
        for m in 1..=SMALL_FAST_MAX {
            for ld in [m, m + 3] {
                let x: Vec<_> = (0..m).map(|i| (i as f64 + 0.5) / 7.).collect();
                let y: Vec<_> = (0..m).map(|i| (i as f64 - 2.) / 11.).collect();
                let mut a = vec![2.; ld * m];
                let mut b = a.clone();
                let mut c = a.clone();
                let mut d = a.clone();
                small_rank1_lower(m, &x, &y, &mut a, ld, simd);
                small_rank1_lower(m, &x, &y, &mut b, ld, SimdLevel::Scalar);
                small_rank2_lower(m, &x, &y, &y, &x, &mut c, ld, simd);
                small_rank2_lower(m, &x, &y, &y, &x, &mut d, ld, SimdLevel::Scalar);
                assert_eq!(a, b, "rank one, m={m}, ld={ld}");
                assert_eq!(c, d, "rank two, m={m}, ld={ld}");
            }
        }
    }

    #[test]
    fn failed_diagonal_tile_does_not_modify_the_front() {
        let m = 547;
        let pool = DagThreadPool::new(2);
        let mut f = vec![0.0; m * m];
        for i in 0..m {
            f[i * m + i] = 4.0;
        }
        let mut scratch = PanelScratch::default();
        let w_ld = padded_ld(m);
        scratch.ensure_w(w_ld * 24);
        let mut g = vec![0.0; m];
        let mut diag = Vec::new();
        // Last pivot passes the diagonal tile but fails on a remote row.
        f[23 * m + m - 1] = 100.0;
        let initial = f.clone();
        assert!(!try_diagonal_tile(
            &mut f,
            &mut g,
            &mut scratch,
            &mut diag,
            m,
            w_ld,
            0,
            0,
            24,
            1.0,
            10.0,
            1e-15,
            0.0,
            &pool,
            active_simd_level()
        ));
        assert_eq!(f, initial);
        assert!(diag.is_empty() && g.iter().all(|&x| x == 0.0));
        f[23 * m + m - 1] = 2.0;
        assert!(try_diagonal_tile(
            &mut f,
            &mut g,
            &mut scratch,
            &mut diag,
            m,
            w_ld,
            0,
            0,
            24,
            1.0,
            10.0,
            1e-15,
            0.0,
            &pool,
            active_simd_level()
        ));
        assert_eq!(diag, [4.0; 24]);
        assert_eq!(g[m - 1], 1.0);
        assert_eq!(f[23 * m + m - 1], 0.5);
    }

    #[test]
    fn test_swap_sym_lower_all_pairs() {
        let n = 9;
        let mut full = vec![0.0f64; n * n];
        let mut rng = Rng::new(42);
        for j in 0..n {
            for i in j..n {
                let v = rng.next_f64();
                full[j * n + i] = v;
                full[i * n + j] = v;
            }
        }

        for a in 0..n {
            for b in 0..n {
                let mut lower = full.clone();
                // Poison upper triangle to guarantee swap_sym_lower never reads it.
                for j in 0..n {
                    for i in 0..j {
                        lower[j * n + i] = f64::NAN;
                    }
                }
                swap_sym_lower(&mut lower, n, a, b);

                let mut perm: Vec<usize> = (0..n).collect();
                perm.swap(a, b);
                for j in 0..n {
                    for i in j..n {
                        let expected = full[perm[j] * n + perm[i]];
                        assert_eq!(lower[j * n + i], expected);
                    }
                }
            }
        }
    }

    #[test]
    fn test_zero_diagonal_saddle_point_kkt_all_strategies() {
        let n = 7;
        let mut orig = vec![0.0f64; n * n];
        let h_diag = [4.0, 3.0, 2.0, 5.0];
        for i in 0..4 {
            set_sym(&mut orig, n, i, i, h_diag[i]);
        }
        let b = [
            [1.0, 0.5, -0.2, 0.3],
            [0.0, 1.0, 0.7, -0.4],
            [-0.5, 0.2, 1.0, 0.8],
        ];
        for r in 0..3 {
            for c in 0..4 {
                set_sym(&mut orig, n, 4 + r, c, b[r][c]);
            }
        }
        let mut orig_dual_first = vec![0.0f64; n * n];
        for i in 0..4 {
            set_sym(&mut orig_dual_first, n, 3 + i, 3 + i, h_diag[i]);
        }
        for r in 0..3 {
            for c in 0..4 {
                set_sym(&mut orig_dual_first, n, 3 + c, r, b[r][c]);
            }
        }

        for mat in [&orig, &orig_dual_first] {
            for strategy in [
                PivotStrategy::BunchKaufman,
                PivotStrategy::Rook,
                PivotStrategy::Aptp,
            ] {
                let mut front = mat.clone();
                let res =
                    factor_front_partial(&mut front, n, n, true, strategy, 0.01, 1e-12, 0.0, None);
                assert_eq!(res.nelim, n);
                assert_eq!(res.num_delayed, 0);
                assert_eq!(res.num_zero, 0);
                assert_eq!((res.pos_eigs, res.neg_eigs, res.zero_eigs), (4, 3, 0));
                assert_valid_perm(&res.local_perm, n, n);
                let err = max_reconstruction_error(mat, &front, n, &res);
                assert!(
                    err < 1e-13,
                    "KKT reconstruction error {err:e} too large for {strategy:?}"
                );
            }
        }
    }

    #[test]
    fn test_2x2_pivot_chains_small_and_multi_panel() {
        for n in [2usize, 4, 6, 12, 74] {
            let mut orig = vec![0.0f64; n * n];
            for i in 0..(n - 1) {
                let v = 1.0 + 0.1 * ((i % 5) as f64);
                set_sym(&mut orig, n, i + 1, i, v);
            }
            for strategy in [
                PivotStrategy::BunchKaufman,
                PivotStrategy::Rook,
                PivotStrategy::Aptp,
            ] {
                let mut front = orig.clone();
                let res =
                    factor_front_partial(&mut front, n, n, true, strategy, 0.01, 1e-12, 0.0, None);
                assert_eq!(res.nelim, n);
                assert_eq!(res.num_delayed, 0);
                assert_eq!(res.num_2x2, n / 2);
                assert_eq!(
                    (res.pos_eigs, res.neg_eigs, res.zero_eigs),
                    (n / 2, n / 2, 0)
                );
                let err = max_reconstruction_error(&orig, &front, n, &res);
                assert!(err < 1e-13, "2x2 chain n={n} {strategy:?} error {err:e}");
            }
        }
    }

    #[test]
    fn test_delayed_pivots_and_schur_complement_reconstruction() {
        let n = 10;
        let n_elim = 6;
        let mut orig = vec![0.0f64; n * n];
        let mut rng = Rng::new(1337);
        for j in 0..n {
            for i in j..n {
                set_sym(&mut orig, n, i, j, 0.2 * rng.next_f64());
            }
        }
        set_sym(&mut orig, n, 0, 0, 5.0);
        set_sym(&mut orig, n, 2, 2, -4.5);
        set_sym(&mut orig, n, 3, 3, 6.0);
        set_sym(&mut orig, n, 5, 5, -3.5);
        for &dcol in &[1usize, 4usize] {
            for r in 0..n_elim {
                set_sym(&mut orig, n, r, dcol, 0.0);
            }
            set_sym(&mut orig, n, dcol, dcol, 1e-8);
            set_sym(&mut orig, n, 6 + (dcol % 4), dcol, 10.0);
            set_sym(&mut orig, n, 7 + (dcol % 3), dcol, -8.0);
        }

        for strategy in [
            PivotStrategy::BunchKaufman,
            PivotStrategy::Rook,
            PivotStrategy::Aptp,
        ] {
            let mut front = orig.clone();
            let u = 0.01;
            let res =
                factor_front_partial(&mut front, n, n_elim, false, strategy, u, 1e-12, 0.0, None);
            assert_eq!(
                res.nelim, 4,
                "expected 4 eliminated and 2 delayed ({strategy:?})"
            );
            assert_eq!(res.num_delayed, 2);
            assert_eq!((res.pos_eigs, res.neg_eigs, res.zero_eigs), (2, 2, 0));
            assert_valid_perm(&res.local_perm, n, n_elim);

            for j in 0..res.nelim {
                for i in (j + 1)..n {
                    let lij = front[j * n + i].abs();
                    assert!(
                        lij <= 1.0 / u + 1e-9,
                        "L[{i},{j}] = {lij} violated threshold 1/u = {}",
                        1.0 / u
                    );
                }
            }

            let err = max_reconstruction_error(&orig, &front, n, &res);
            assert!(
                err < 1e-13,
                "delayed-pivot Schur reconstruction error {err:e} ({strategy:?})"
            );
        }
    }

    #[test]
    fn test_exact_inertia_known_spectrum_indefinite_and_singular() {
        let eigs = [
            -12.5, -5.0, -2.3, -0.7, -0.1, 0.0, 0.0, 0.25, 1.4, 3.8, 7.2, 15.0,
        ];
        let orig = make_known_spectrum(&eigs, 2026);
        let n = eigs.len();

        for strategy in [
            PivotStrategy::BunchKaufman,
            PivotStrategy::Rook,
            PivotStrategy::Aptp,
        ] {
            let mut front = orig.clone();
            let res =
                factor_front_partial(&mut front, n, n, true, strategy, 0.01, 1e-11, 0.0, None);
            assert_eq!(res.nelim, n);
            assert_eq!(res.num_delayed, 0);
            assert_eq!((res.pos_eigs, res.neg_eigs, res.zero_eigs), (5, 5, 2));
            assert_eq!(res.num_zero, 2);
            assert_eq!(res.num_static_reg, 0);
            let err = max_reconstruction_error(&orig, &front, n, &res);
            assert!(
                err < 1e-12,
                "known-spectrum singular reconstruction error {err:e} ({strategy:?})"
            );
        }
    }

    #[test]
    fn test_root_static_regularization_on_singular_matrix() {
        let n = 3;
        let mut orig = vec![0.0f64; n * n];
        for j in 0..n {
            for i in j..n {
                set_sym(&mut orig, n, i, j, 1.0);
            }
        }

        let mut f0 = orig.clone();
        let r0 = factor_front_partial(
            &mut f0,
            n,
            n,
            true,
            PivotStrategy::Aptp,
            0.01,
            1e-12,
            0.0,
            None,
        );
        assert_eq!((r0.pos_eigs, r0.neg_eigs, r0.zero_eigs), (1, 0, 2));
        assert_eq!(r0.num_zero, 2);
        assert_eq!(r0.num_static_reg, 0);
        assert!(max_reconstruction_error(&orig, &f0, n, &r0) < 1e-14);

        let mut f1 = orig.clone();
        let r1 = factor_front_partial(
            &mut f1,
            n,
            n,
            true,
            PivotStrategy::Aptp,
            0.01,
            1e-12,
            1e-8,
            None,
        );
        assert_eq!(r1.nelim, n);
        assert_eq!(r1.num_zero, 0);
        assert_eq!(r1.num_static_reg, 2);
        assert!(f1.iter().all(|v| v.is_finite()));
        assert!(r1.d_diag.iter().all(|v| v.is_finite() && *v != 0.0));
    }

    #[test]
    fn test_large_multi_panel_and_parallel_schur_update() {
        let n = 320;
        let n_elim = 200;
        let mut orig = vec![0.0f64; n * n];
        let mut rng = Rng::new(98765);
        for j in 0..n {
            for i in j..n {
                set_sym(&mut orig, n, i, j, 0.05 * rng.next_f64());
            }
        }
        for i in 0..n_elim {
            if i % 6 == 0 && i + 1 < n_elim {
                set_sym(&mut orig, n, i, i, 0.0);
                set_sym(&mut orig, n, i + 1, i + 1, 0.0);
                set_sym(&mut orig, n, i + 1, i, 3.0);
            } else if i % 6 == 1 {
                // already paired with i - 1
            } else {
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                set_sym(&mut orig, n, i, i, sign * (2.5 + 0.1 * ((i % 7) as f64)));
            }
        }
        for i in n_elim..n {
            set_sym(&mut orig, n, i, i, 4.0);
        }

        let pool = DagThreadPool::new(4);
        let mut front_par = orig.clone();
        let res_par = factor_front_partial(
            &mut front_par,
            n,
            n_elim,
            false,
            PivotStrategy::Aptp,
            0.01,
            1e-12,
            0.0,
            Some(&pool),
        );

        let mut front_seq = orig.clone();
        let res_seq = factor_front_partial(
            &mut front_seq,
            n,
            n_elim,
            false,
            PivotStrategy::Aptp,
            0.01,
            1e-12,
            0.0,
            None,
        );

        assert_eq!(res_par.nelim, res_seq.nelim);
        assert_eq!(res_par.local_perm, res_seq.local_perm);
        assert_eq!(
            (res_par.pos_eigs, res_par.neg_eigs, res_par.zero_eigs),
            (res_seq.pos_eigs, res_seq.neg_eigs, res_seq.zero_eigs)
        );
        assert!(res_par.num_2x2 > 0);
        assert_valid_perm(&res_par.local_perm, n, n_elim);

        let err_par = max_reconstruction_error(&orig, &front_par, n, &res_par);
        assert!(
            err_par < 1e-12,
            "parallel multi-panel reconstruction error {err_par:e}"
        );
    }

    #[test]
    fn nearly_rank_one_pair_preserves_accurate_aptp_multipliers() {
        let c = 1. / 3. + 1e-9;
        let x = 0.625;
        let y = x / 3. - 0.25e-9;
        let p = [3., 1., x];
        let q = [1., c, y];
        let level = crate::kernel::active_simd_level();
        let blk = evaluate_2x2_pivot(level, &p, &q, 0, 3, 0, 1, 0.5, 0., 0., 0., true, true)
            .expect("true multipliers are below one");
        // The unit off-diagonal lets each subtraction, including the
        // determinant, be evaluated exactly up to the final rounding.
        let det = 3.0_f64.mul_add(c, -1.);
        let first = c.mul_add(x, -y) / det;
        let second = 3.0_f64.mul_add(y, -x) / det;
        let (mut w0, mut w1, mut l0, mut l1) = ([0.; 16], [0.; 16], [0.; 16], [0.; 16]);
        store_2x2_cols(
            level, &[x; 16], &[y; 16], &mut w0, &mut w1, &mut l0, &mut l1, blk,
        );
        for i in 0..16 {
            assert_eq!((w0[i], w1[i]), (x, y));
            assert!((l0[i] - first).abs() < 1e-15);
            assert!((l1[i] - second).abs() < 1e-15);
        }
    }

    #[test]
    fn test_extreme_scale_2x2_no_overflow_underflow() {
        for scale in [1e200_f64, 1e-200_f64] {
            let n = 4;
            let mut orig = vec![0.0f64; n * n];
            set_sym(&mut orig, n, 1, 0, scale);
            set_sym(&mut orig, n, 2, 0, 0.25 * scale);
            set_sym(&mut orig, n, 3, 1, -0.5 * scale);
            set_sym(&mut orig, n, 2, 2, 2.0 * scale);
            set_sym(&mut orig, n, 3, 3, -3.0 * scale);

            let mut front = orig.clone();
            let res = factor_front_partial(
                &mut front,
                n,
                n,
                true,
                PivotStrategy::Aptp,
                0.01,
                0.0,
                0.0,
                None,
            );
            assert_eq!(res.nelim, n);
            assert_eq!((res.pos_eigs, res.neg_eigs, res.zero_eigs), (2, 2, 0));
            let err = max_reconstruction_error(&orig, &front, n, &res);
            assert!(
                err <= 1e-13 * scale,
                "extreme scale {scale:e} error {err:e}"
            );
        }
    }

    #[test]
    fn test_empty_and_single_column_edge_cases() {
        let mut empty: Vec<f64> = Vec::new();
        let r0 = factor_front_partial(
            &mut empty,
            0,
            0,
            true,
            PivotStrategy::Aptp,
            0.01,
            1e-12,
            0.0,
            None,
        );
        assert_eq!(r0.nelim, 0);
        assert!(r0.local_perm.is_empty());

        let mut single = vec![-7.5];
        let r1 = factor_front_partial(
            &mut single,
            1,
            1,
            true,
            PivotStrategy::BunchKaufman,
            0.01,
            1e-12,
            0.0,
            None,
        );
        assert_eq!(r1.nelim, 1);
        assert_eq!(r1.d_diag, vec![-7.5]);
        assert_eq!(r1.pivot_type, vec![1]);
        assert_eq!((r1.pos_eigs, r1.neg_eigs, r1.zero_eigs), (0, 1, 0));
    }

    #[test]
    fn test_non_root_zero_column_immediate_commit() {
        // Non-root front with 100 decoupled all-zero fully-summed columns + 20 active
        // indefinite columns + 30 update rows. Zero columns MUST be committed in-place
        // with `num_delayed == 0` instead of delayed up to the root!
        let n = 150;
        let n_elim = 120;
        let mut orig = vec![0.0f64; n * n];
        let mut rng = Rng::new(777);

        // Columns 0..20 are active indefinite (10 pos, 10 neg) coupled to update rows 120..150.
        // Columns 20..120 are 100 completely decoupled all-zero columns.
        for j in 0..20 {
            let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
            set_sym(&mut orig, n, j, j, sign * (4.0 + 0.2 * (j as f64)));
            for i in (j + 1)..20 {
                set_sym(&mut orig, n, i, j, 0.1 * rng.next_f64());
            }
            for i in n_elim..n {
                set_sym(&mut orig, n, i, j, 0.3 * rng.next_f64());
            }
        }
        // Populate update block (120..150) x (120..150).
        for j in n_elim..n {
            set_sym(&mut orig, n, j, j, 3.0);
            for i in (j + 1)..n {
                set_sym(&mut orig, n, i, j, 0.05 * rng.next_f64());
            }
        }

        for strategy in [
            PivotStrategy::BunchKaufman,
            PivotStrategy::Rook,
            PivotStrategy::Aptp,
        ] {
            // static_reg == 0.0: 100 exact zero pivots, 0 delayed!
            let mut front = orig.clone();
            let res = factor_front_partial(
                &mut front, n, n_elim, false, strategy, 0.01, 1e-12, 0.0, None,
            );
            assert_eq!(res.nelim, n_elim, "strategy={strategy:?}");
            assert_eq!(
                res.num_delayed, 0,
                "zero cols must not delay ({strategy:?})"
            );
            assert_eq!(res.num_zero, 100, "strategy={strategy:?}");
            assert_eq!(res.num_static_reg, 0, "strategy={strategy:?}");
            assert_eq!((res.pos_eigs, res.neg_eigs, res.zero_eigs), (10, 10, 100));
            assert_valid_perm(&res.local_perm, n, n_elim);
            let err = max_reconstruction_error(&orig, &front, n, &res);
            assert!(
                err < 1e-12,
                "non-root zero-col reconstruction error {err:e} ({strategy:?})"
            );

            // static_reg > 0.0: 100 statically regularized pivots, 0 zero, 0 delayed!
            let mut front_reg = orig.clone();
            let res_reg = factor_front_partial(
                &mut front_reg,
                n,
                n_elim,
                false,
                strategy,
                0.01,
                1e-12,
                1e-8,
                None,
            );
            assert_eq!(res_reg.nelim, n_elim);
            assert_eq!(res_reg.num_delayed, 0);
            assert_eq!(res_reg.num_zero, 0);
            assert_eq!(res_reg.num_static_reg, 100);
            assert!(res_reg.d_diag.iter().all(|v| v.is_finite() && *v != 0.0));
        }
    }

    #[test]
    fn test_root_phase3_batch_zero_commit() {
        // Rank-16 indefinite root matrix of size 256 (8 positive + 8 negative + 240 zero eigs),
        // exercising Phase-3 batch-commit of all remaining zero columns in ONE O(z*ld) pass.
        let n = 256;
        let rank = 16;
        let mut orig = vec![0.0f64; n * n];
        let mut rng = Rng::new(20261226);

        for r in 0..rank {
            let sign = if r % 2 == 0 { 1.0 } else { -1.0 };
            let mut v = vec![0.0f64; n];
            for x in &mut v {
                *x = rng.next_f64();
            }
            for j in 0..n {
                for i in j..n {
                    orig[j * n + i] += sign * v[i] * v[j];
                }
            }
        }
        // Poison upper triangle.
        for j in 0..n {
            for i in 0..j {
                orig[j * n + i] = f64::NAN;
            }
        }

        let mut f0 = orig.clone();
        let r0 = factor_front_partial(
            &mut f0,
            n,
            n,
            true,
            PivotStrategy::Aptp,
            0.01,
            1e-12,
            0.0,
            None,
        );
        assert_eq!(r0.nelim, n);
        assert_eq!(r0.num_delayed, 0);
        assert_eq!(r0.num_zero, n - rank);
        assert_eq!(
            (r0.pos_eigs, r0.neg_eigs, r0.zero_eigs),
            (rank / 2, rank / 2, n - rank)
        );
        let err = max_reconstruction_error(&orig, &f0, n, &r0);
        assert!(
            err < 1e-11,
            "batch Phase-3 zero reconstruction error {err:e}"
        );

        // Static regularization batch path.
        let mut f1 = orig.clone();
        let r1 = factor_front_partial(
            &mut f1,
            n,
            n,
            true,
            PivotStrategy::Aptp,
            0.01,
            1e-12,
            1e-8,
            None,
        );
        assert_eq!(r1.nelim, n);
        assert_eq!(r1.num_zero, 0);
        assert_eq!(r1.num_static_reg, n - rank);
        assert!(r1.d_diag.iter().all(|v| v.is_finite() && *v != 0.0));

        // All-zero root matrix (pure Phase-3 batch commit).
        let mut z = vec![0.0f64; 128 * 128];
        let rz = factor_front_partial(
            &mut z,
            128,
            128,
            true,
            PivotStrategy::BunchKaufman,
            0.01,
            1e-12,
            0.0,
            None,
        );
        assert_eq!(rz.nelim, 128);
        assert_eq!(rz.num_zero, 128);
        assert_eq!((rz.pos_eigs, rz.neg_eigs, rz.zero_eigs), (0, 0, 128));
    }

    #[test]
    fn test_nan_rejection_max_abs_and_pivoting() {
        // 1. Direct unit tests for B15 Hazard H2 fix in `max_abs_excluding` & `max_abs_excluding_two`
        //    across both scalar lengths (< 8) and AVX-512 lengths (>= 16).
        for len in [5usize, 24] {
            let mut v = vec![1.0f64; len];
            v[len - 1] = f64::NAN;
            assert!(max_abs_excluding(&v, 0, len, 0).is_nan());
            assert!(max_abs_excluding(&v, 0, len, len / 2).is_nan());
            // When NaN is ONLY at the excluded index, result must be finite.
            assert_eq!(max_abs_excluding(&v, 0, len, len - 1), 1.0);

            assert!(max_abs_excluding_two(&v, 0, len, 0, 1).is_nan());
            assert_eq!(max_abs_excluding_two(&v, 0, len, 0, len - 1), 1.0);

            v[0] = f64::INFINITY;
            assert!(max_abs_excluding(&v, 0, len, len - 1).is_nan());
        }

        // 2. Non-root 3x3 front with NaN in col 0 (update row) and partner col 1 (update row):
        //    NO strategy may accept a NaN-poisoned column into L!
        for poisoned_col in [0usize, 1] {
            let n = 3;
            let n_elim = 2;
            let mut orig = vec![0.0f64; n * n];
            set_sym(&mut orig, n, 0, 0, 4.0);
            set_sym(&mut orig, n, 1, 0, 1.0);
            set_sym(&mut orig, n, 1, 1, 5.0);
            set_sym(&mut orig, n, 2, 0, 0.5);
            set_sym(&mut orig, n, 2, 1, 0.5);
            set_sym(&mut orig, n, 2, 2, 6.0);
            set_sym(&mut orig, n, 2, poisoned_col, f64::NAN);

            for strategy in [
                PivotStrategy::BunchKaufman,
                PivotStrategy::Rook,
                PivotStrategy::Aptp,
            ] {
                let mut front = orig.clone();
                let res = factor_front_partial(
                    &mut front, n, n_elim, false, strategy, 0.01, 1e-12, 0.0, None,
                );
                assert!(
                    res.num_delayed >= 1,
                    "NaN-poisoned col {poisoned_col} was wrongly accepted ({strategy:?})"
                );
                for j in 0..res.nelim {
                    for i in j..n {
                        assert!(
                            front[j * n + i].is_finite(),
                            "L[{i},{j}] contains NaN/Inf ({strategy:?}, poisoned={poisoned_col})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_relative_tol_scale_invariance_tiny_and_huge() {
        let base_eigs = [-4.0, -1.5, 0.0, 0.0, 2.0, 5.0];
        let base = make_known_spectrum(&base_eigs, 31415);
        let n = base_eigs.len();

        for scale in [1e-25_f64, 1e25_f64] {
            let mut orig = base.clone();
            for j in 0..n {
                for i in j..n {
                    orig[j * n + i] *= scale;
                }
            }
            let mut front = orig.clone();
            let res = factor_front_partial(
                &mut front,
                n,
                n,
                true,
                PivotStrategy::Aptp,
                0.01,
                1e-12,
                0.0,
                None,
            );
            assert_eq!(res.nelim, n);
            assert_eq!(
                (res.pos_eigs, res.neg_eigs, res.zero_eigs),
                (2, 2, 2),
                "scale={scale:e}"
            );
            let err = max_reconstruction_error(&orig, &front, n, &res);
            assert!(err <= 1e-11 * scale, "scale={scale:e} err={err:e}");
        }
    }

    #[test]
    fn test_two_level_large_front_and_kkt_delay_burst_transition() {
        // 1. Large 540x540 indefinite front (exercises B01 2-level row-banded blocking).
        let n = 540;
        let n_elim = 520;
        let mut orig = vec![0.0f64; n * n];
        let mut rng = Rng::new(540540);
        for j in 0..n {
            for i in j..n {
                orig[j * n + i] = 0.02 * rng.next_f64();
            }
            for i in 0..j {
                orig[j * n + i] = f64::NAN;
            }
        }
        for i in 0..n_elim {
            if i % 8 == 0 && i + 1 < n_elim {
                set_sym(&mut orig, n, i, i, 0.0);
                set_sym(&mut orig, n, i + 1, i + 1, 0.0);
                set_sym(&mut orig, n, i + 1, i, 4.0);
            } else if i % 8 == 1 {
                // paired
            } else {
                let s = if i % 2 == 0 { 1.0 } else { -1.0 };
                set_sym(&mut orig, n, i, i, s * 5.0);
            }
        }
        for i in n_elim..n {
            set_sym(&mut orig, n, i, i, 5.0);
        }

        let pool = DagThreadPool::new(4);
        let mut front = orig.clone();
        let res = factor_front_partial(
            &mut front,
            n,
            n_elim,
            false,
            PivotStrategy::Aptp,
            0.01,
            1e-12,
            0.0,
            Some(&pool),
        );
        assert_eq!(res.nelim, n_elim);
        assert!(res.num_2x2 > 0);
        assert_valid_perm(&res.local_perm, n, n_elim);
        let err = max_reconstruction_error(&orig, &front, n, &res);
        assert!(err < 1e-11, "two-level 540x540 error {err:e}");

        // 2. KKT delay-burst front (exercises B07 V3 cached zero-swap + O(1) theorem pruning
        //    + local zero-column commit inside Phase B).
        let kn = 140;
        let kn_elim = 100;
        let mut korig = vec![0.0f64; kn * kn];
        // Cols 0..40: delayed (diag 0, coupled only to update rows 100..140)
        for c in 0..40 {
            set_sym(&mut korig, kn, 100 + c, c, 5.0);
        }
        // Cols 40..60: 20 decoupled all-zero columns (must commit locally even in Phase B!)
        // Cols 60..100: 40 well-conditioned indefinite columns
        for c in 60..100 {
            let s = if c % 2 == 0 { 1.0 } else { -1.0 };
            set_sym(&mut korig, kn, c, c, s * 6.0);
            set_sym(&mut korig, kn, 100 + (c % 40), c, 0.2);
        }
        for c in 100..140 {
            set_sym(&mut korig, kn, c, c, 4.0);
        }

        let mut kfront = korig.clone();
        let kres = factor_front_partial(
            &mut kfront,
            kn,
            kn_elim,
            false,
            PivotStrategy::Aptp,
            0.01,
            1e-12,
            0.0,
            None,
        );
        assert_eq!(kres.nelim, 60);
        assert_eq!(kres.num_delayed, 40);
        assert_eq!(kres.num_zero, 20);
        assert_eq!((kres.pos_eigs, kres.neg_eigs, kres.zero_eigs), (20, 20, 20));
        assert_valid_perm(&kres.local_perm, kn, kn_elim);
        let kerr = max_reconstruction_error(&korig, &kfront, kn, &kres);
        assert!(kerr < 1e-12, "KKT V3 Phase B error {kerr:e}");
    }

    #[test]
    #[should_panic(expected = "front_size overflow")]
    fn test_factor_front_partial_panics_on_front_size_overflow() {
        let mut front = vec![0.0f64; 16];
        let _ = factor_front_partial(
            &mut front,
            1usize << 32,
            1,
            true,
            PivotStrategy::Aptp,
            0.01,
            1e-15,
            0.0,
            None,
        );
    }
}
