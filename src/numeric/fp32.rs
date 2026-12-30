//! Opt-in Mixed-Precision FP32 AVX-512 Multifrontal $L D L^T$ Factorizer + FP64 IR / FGMRES(10).
//!
//! Promoted from Gen 1 Pod B (B08) behind `PrecisionMode::MixedFp32Auto` (strictly opt-in,
//! never silent default) and upgraded for v2.0 Zen 5 roofline scaling:
//! - AVX-512F FP32 BLIS-packed GEMM microkernels (`32x8` and `48x8` ZMM using `_mm512_fnmadd_ps`,
//!   strictly `avx512f,fma`, zero `avx512dq`): zero-init accumulators, 8x K-unrolling, spread
//!   `C` column prefetching, TLB-blocked strip packers, Zen 5 96 MiB L3 / 1 MiB L2 dynamic
//!   blocking (`KC_MAX_F32 = 512`), and shared-pack 2D LPT parallel execution.
//! - Deadlock-free idle-aware nested intra-front parallelism (`parallel_for_nested` + dynamic
//!   `has_idle_workers()`) with shared-pack 2D LPT on giant non-root fronts and equal-area
//!   triangular column-slab dispatch on medium non-root fronts.
//! - 2-level row-banded panel blocking (`NB_OUTER = 256..384`, `NB_INNER = 32`) with fused
//!   AVX-512F optimistic 1x1 path, multi-column GEMV, and reusable thread-local scratch.
//! - Mandatory parallel FP64 Ruiz equilibration (`ruiz_equilibrate_values_par`) before casting
//!   to `f32` and FP32-safe pivot threshold `u_fp32 >= 0.1` (`DEFAULT_FP32_PIVOT_THRESHOLD`).
//! - 4-col/8-col AVX-512F blocked FP32 triangular solve (`solve_in_place_f32`) with FP64
//!   residual normalization wrapped in two-stage FP64 IR -> equilibrated FGMRES(10).
//! - Automatic fallback to FP64 (`factor_multifrontal` + `solve_with_ir`) whenever FP32
//!   encounters overflow, non-finite entries, zero pivots, or IR/FGMRES fails to reach `1e-12`.

use std::cell::RefCell;
use std::mem::{MaybeUninit, size_of};
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use crate::kernel::{SimdLevel, active_simd_level};
use crate::matrix::{SolverError, SymCscMatrix};
use crate::numeric::multifrontal::{
    DEFAULT_MAX_FRONT_BYTES, FactorStats, INTRA_FRONT_PAR_THRESHOLD, Inertia,
    NONROOT_NESTED_PAR_THRESHOLD, NumericFactor, SMALL_MATRIX_1T_FLOP_THRESHOLD,
    factor_multifrontal,
};
use crate::numeric::solve::{compute_backward_error, solve_2x2_sym, solve_with_ir};
use crate::parallel::dag_pool::DagThreadPool;
use crate::symbolic::assembly::SymbolicAnalysis;
use crate::{PivotStrategy, PrecisionMode, SolverOptions};

/// Default FP32 pivot threshold (`|L_ij| <= 10`).
///
/// B08 proved that FP64's `u = 0.01` (`|L_ij| <= 100`) amplifies FP32 Schur roundoff by 100x
/// on wide indefinite fronts (`sparsine`), causing IR divergence; `u_fp32 = 0.1` restores
/// machine-precision `1e-12..1e-14` convergence.
pub const DEFAULT_FP32_PIVOT_THRESHOLD: f64 = 0.1;

/// Required backward error target for accepting an FP32 mixed-precision solve without FP64 fallback.
pub const FP32_IR_TARGET_TOL: f64 = 1e-12;

/// Selector between AVX-512 FP32 `32x8` (16 ZMM accumulators) and `48x8` (24 ZMM accumulators).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Fp32Microkernel {
    K32x8,
    #[default]
    K48x8,
}

/// Returns `true` when `mode` explicitly opts into mixed-precision FP32 auto mode.
#[inline]
pub fn is_mixed_fp32_auto(mode: PrecisionMode) -> bool {
    matches!(mode, PrecisionMode::MixedFp32Auto)
}

/// Heuristic pre-gate identifying matrices large enough for FP32 factorization to beat FP64
/// end-to-end (`factor + IR solve`).
#[inline]
pub fn is_fp32_worthwhile(sym: &SymbolicAnalysis) -> bool {
    sym.deficiency.is_none() && sym.max_front_size >= 256 && sym.est_nnz_l >= 500_000
}

/// Returns `true` if a mixed-precision refinement backward error satisfies the strict accuracy gate.
#[inline]
pub fn fp32_ir_converged(berr: f64, ir_tol: f64) -> bool {
    berr.is_finite() && berr <= ir_tol.min(FP32_IR_TARGET_TOL)
}

/// Stored FP32 numeric factor data for a single supernode front `s`.
#[derive(Clone, Debug)]
pub struct FrontFactorDataF32 {
    pub front_rows: Vec<usize>,
    pub nelim: usize,
    pub front_size: usize,
    pub l_panel: Vec<f32>,
    pub d_diag: Vec<f32>,
    pub d_sub: Vec<f32>,
    pub pivot_type: Vec<i8>,
}

/// Complete multifrontal FP32 numeric $L D L^T$ factorization with FP64 equilibration scaling.
#[derive(Clone, Debug)]
pub struct FactorFp32 {
    analysis_id: u64,
    pub(crate) data: FactorDataFp32,
}
impl std::ops::Deref for FactorFp32 {
    type Target = FactorDataFp32;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

/// Read-only panels of the mixed-precision factorization.
#[derive(Clone, Debug)]
pub struct FactorDataFp32 {
    pub n: usize,
    /// FP64 diagonal Ruiz equilibration scaling (`len == n`).
    pub scale: Vec<f64>,
    /// Per-supernode FP32 factor panels (`len == num_sn`).
    pub fronts: Vec<FrontFactorDataF32>,
    /// Aggregated factorization statistics and inertia.
    pub stats: FactorStats,
    /// Smallest nonzero pivot eigenvalue magnitude observed in `D`.
    pub min_abs_pivot: f64,
    /// Largest pivot eigenvalue magnitude observed in `D`.
    pub max_abs_pivot: f64,
}

impl FactorFp32 {
    /// Estimated condition ratio `max|lam(D)| / min|lam(D)|` of block-diagonal `D`.
    #[inline]
    pub fn d_cond_est(&self) -> f64 {
        if self.min_abs_pivot > 0.0 && self.min_abs_pivot.is_finite() {
            self.max_abs_pivot / self.min_abs_pivot
        } else {
            f64::INFINITY
        }
    }
}

/// Unified handle for `PrecisionMode::MixedFp32Auto` supporting transparent upgrade to FP64.
#[derive(Clone, Debug)]
pub enum MixedFactor {
    Fp64(NumericFactor),
    Fp32(FactorFp32),
}

impl MixedFactor {
    #[inline]
    pub fn stats(&self) -> &FactorStats {
        match self {
            MixedFactor::Fp64(f) => &f.stats,
            MixedFactor::Fp32(f) => &f.stats,
        }
    }

    #[inline]
    pub fn is_fp32(&self) -> bool {
        matches!(self, MixedFactor::Fp32(_))
    }
}

// ============================================================================
// 0. Sync Pointer Wrappers, Parallel Dispatch & Equal-Area Slab Partitioning
// ============================================================================

#[derive(Clone, Copy)]
struct SyncConstPtrF32(*const f32);
impl SyncConstPtrF32 {
    #[inline(always)]
    fn as_ptr(self) -> *const f32 {
        self.0
    }
}
unsafe impl Send for SyncConstPtrF32 {}
unsafe impl Sync for SyncConstPtrF32 {}

#[derive(Clone, Copy)]
struct SyncMutPtrF32(*mut f32);
impl SyncMutPtrF32 {
    #[inline(always)]
    fn as_ptr(self) -> *mut f32 {
        self.0
    }
}
unsafe impl Send for SyncMutPtrF32 {}
unsafe impl Sync for SyncMutPtrF32 {}

#[derive(Clone, Copy)]
enum ParDispatchF32<'a> {
    TopLevel(&'a DagThreadPool),
    Nested(&'a DagThreadPool),
}

impl<'a> ParDispatchF32<'a> {
    #[inline]
    fn pool(self) -> &'a DagThreadPool {
        match self {
            ParDispatchF32::TopLevel(p) | ParDispatchF32::Nested(p) => p,
        }
    }

    #[inline]
    fn num_threads(self) -> usize {
        self.pool().num_threads()
    }

    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn is_nested(self) -> bool {
        matches!(self, ParDispatchF32::Nested(_))
    }

    #[inline]
    fn should_parallelize(self, work_dim: usize, min_dim: usize) -> bool {
        let p = self.pool();
        if p.num_threads() <= 1 || work_dim < min_dim {
            return false;
        }
        match self {
            ParDispatchF32::TopLevel(_) => true,
            ParDispatchF32::Nested(_) => {
                work_dim >= NONROOT_NESTED_PAR_THRESHOLD
                    && (work_dim >= 1024 || p.has_idle_workers())
            }
        }
    }

    #[inline]
    fn should_parallelize_schur(self, m: usize, k: usize) -> bool {
        let p = self.pool();
        if p.num_threads() <= 1 || m < PARALLEL_M_THRESHOLD_F32 {
            return false;
        }
        let work_ok = k >= PARALLEL_K_THRESHOLD_F32 || (m >= 512 && m.saturating_mul(k) >= 4096);
        if !work_ok {
            return false;
        }
        match self {
            ParDispatchF32::TopLevel(_) => true,
            ParDispatchF32::Nested(_) => {
                m >= 1024 || (m >= 512 && k >= PARALLEL_K_THRESHOLD_F32) || p.has_idle_workers()
            }
        }
    }

    #[inline]
    fn parallel_for<F: Fn(usize) + Sync>(self, count: usize, f: F) {
        match self {
            ParDispatchF32::TopLevel(p) => p.parallel_for(count, f),
            ParDispatchF32::Nested(p) => p.parallel_for_nested(count, f),
        }
    }
}

/// Stack-allocated equal-area triangular column slab boundaries (zero heap allocation).
struct SlabBoundsF32 {
    data: [usize; 65],
    len: usize,
}

impl SlabBoundsF32 {
    fn compute(m: usize, target_slabs: usize) -> Self {
        let mut out = Self {
            data: [0; 65],
            len: 0,
        };
        if m == 0 {
            out.data[0] = 0;
            out.len = 1;
            return out;
        }
        let slabs = target_slabs.clamp(1, m.min(64));
        if slabs == 1 {
            out.data[0] = 0;
            out.data[1] = m;
            out.len = 2;
            return out;
        }

        let total = (m as f64) * ((m + 1) as f64) * 0.5;
        let b = (2 * m + 1) as f64;
        let b2 = b * b;

        out.data[0] = 0;
        let mut len = 1usize;
        let mut prev = 0usize;

        for t in 1..slabs {
            let target_area = total * (t as f64) / (slabs as f64);
            let disc = (b2 - 8.0 * target_area).max(0.0);
            let j = ((b - disc.sqrt()) * 0.5).round() as usize;
            let j = j.clamp(prev, m);
            if j > prev && j < m {
                out.data[len] = j;
                len += 1;
                prev = j;
            }
        }
        if out.data[len - 1] != m {
            out.data[len] = m;
            len += 1;
        }
        out.len = len;
        out
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        &self.data[..self.len]
    }
}

/// Exact packed lower-triangular element offset of column `j` in a `size x size` block.
#[inline(always)]
fn packed_col_offset_f32(size: usize, j: usize) -> usize {
    debug_assert!(j <= size);
    j * size - (j * j.saturating_sub(1)) / 2
}

/// Padded leading dimension for scratch panels (`w_buf`, `l_inner`) avoiding 4 KiB set aliasing.
#[inline]
fn padded_ld_f32(ld: usize) -> usize {
    let aligned = (ld + 15) & !15;
    if aligned & 1023 == 0 {
        aligned + 16
    } else {
        aligned
    }
}

// ============================================================================
// 1. AVX-512F FP32 GEMM Microkernels (32x8 and 48x8 ZMM + Shared-Pack 2D LPT)
//    Strictly `avx512f,fma` ONLY (zero `avx512dq` instructions!)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Align64F32([f32; 16]);

#[cfg(target_arch = "x86_64")]
const MR_32: usize = 32;
#[cfg(target_arch = "x86_64")]
const MR_48: usize = 48;
#[cfg(target_arch = "x86_64")]
const NR_8: usize = 8;

/// Cap cached shared FP32 packing workspace size (64 MiB = 1M * 64B) and pool count.
#[cfg(target_arch = "x86_64")]
const MAX_CACHED_WS_CHUNKS_F32: usize = 1_048_576;
#[cfg(target_arch = "x86_64")]
const MAX_CACHED_WS_F32: usize = 4;

/// Reusable 64-byte-aligned FP32 packing arena + tile list (zero per-call OS page faults).
#[cfg(target_arch = "x86_64")]
struct PackWorkspaceF32 {
    a: Vec<Align64F32>,
    b: Vec<Align64F32>,
    tiles: Vec<(usize, usize, usize, usize)>,
}

#[cfg(target_arch = "x86_64")]
impl PackWorkspaceF32 {
    fn new() -> Self {
        Self {
            a: Vec::new(),
            b: Vec::new(),
            tiles: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn ensure_a(&mut self, floats: usize) -> *mut f32 {
        let chunks = floats.div_ceil(16);
        if self.a.len() < chunks {
            self.a.resize(chunks, Align64F32([0.0; 16]));
        }
        self.a.as_mut_ptr() as *mut f32
    }

    #[inline]
    fn ensure_b(&mut self, floats: usize) -> *mut f32 {
        let chunks = floats.div_ceil(16);
        if self.b.len() < chunks {
            self.b.resize(chunks, Align64F32([0.0; 16]));
        }
        self.b.as_mut_ptr() as *mut f32
    }
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static TL_PACK_WS_F32: RefCell<PackWorkspaceF32> = RefCell::new(PackWorkspaceF32::new());
}

#[cfg(target_arch = "x86_64")]
static SHARED_PACK_WS_F32: Mutex<Vec<PackWorkspaceF32>> = Mutex::new(Vec::new());

/// RAII lease for a shared FP32 packing workspace (concurrent-caller-safe & panic-safe).
#[cfg(target_arch = "x86_64")]
struct SharedWorkspaceLeaseF32 {
    ws: Option<PackWorkspaceF32>,
}

#[cfg(target_arch = "x86_64")]
impl SharedWorkspaceLeaseF32 {
    fn acquire() -> Self {
        let ws = {
            let mut pool = SHARED_PACK_WS_F32.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop().unwrap_or_else(PackWorkspaceF32::new)
        };
        Self { ws: Some(ws) }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut PackWorkspaceF32 {
        self.ws.as_mut().unwrap()
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for SharedWorkspaceLeaseF32 {
    fn drop(&mut self) {
        if let Some(ws) = self.ws.take() {
            if ws.a.len() + ws.b.len() <= MAX_CACHED_WS_CHUNKS_F32 {
                let mut pool = SHARED_PACK_WS_F32.lock().unwrap_or_else(|e| e.into_inner());
                if pool.len() < MAX_CACHED_WS_F32 {
                    pool.push(ws);
                }
            }
        }
    }
}

/// Reusable per-thread frontal factorization scratch eliminating per-supernode Vec allocations.
struct FrontScratchF32 {
    w_buf: Vec<f32>,
    l_inner: Vec<f32>,
    p_buf: Vec<f32>,
    col_k: Vec<f32>,
    col_r: Vec<f32>,
    col_s: Vec<f32>,
}

impl FrontScratchF32 {
    const fn new() -> Self {
        Self {
            w_buf: Vec::new(),
            l_inner: Vec::new(),
            p_buf: Vec::new(),
            col_k: Vec::new(),
            col_r: Vec::new(),
            col_s: Vec::new(),
        }
    }

    #[inline]
    fn ensure_w(&mut self, len: usize) {
        if self.w_buf.len() < len {
            self.w_buf.resize(len, 0.0);
        }
    }

    #[inline]
    fn ensure_cols(&mut self, ld: usize) {
        if self.col_k.len() < ld {
            self.col_k.resize(ld, 0.0);
        }
        if self.col_r.len() < ld {
            self.col_r.resize(ld, 0.0);
        }
        if self.col_s.len() < ld {
            self.col_s.resize(ld, 0.0);
        }
    }

    #[inline]
    fn ensure_two_level(&mut self, l_inner_len: usize, p_buf_len: usize) {
        if self.l_inner.len() < l_inner_len {
            self.l_inner.resize(l_inner_len, 0.0);
        }
        if self.p_buf.len() < p_buf_len {
            self.p_buf.resize(p_buf_len, 0.0);
        }
    }

    fn trim_large(&mut self) {
        const CAP_FLOATS: usize = 8 * 1024 * 1024; // 32 MiB
        if self.p_buf.capacity() > CAP_FLOATS {
            self.p_buf = Vec::new();
        }
        if self.w_buf.capacity() > CAP_FLOATS {
            self.w_buf = Vec::new();
        }
        if self.l_inner.capacity() > CAP_FLOATS / 4 {
            self.l_inner = Vec::new();
        }
    }
}

thread_local! {
    static TLS_FRONT_F32: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
    static TLS_SCRATCH_F32: RefCell<FrontScratchF32> = const { RefCell::new(FrontScratchF32::new()) };
}

/// Bounded global pools for large FP32 fronts and packed CBs eliminating OS page-fault storms.
static GLOBAL_LARGE_FRONT_POOL_F32: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());
static GLOBAL_CB_POOL_F32: Mutex<Vec<Vec<f32>>> = Mutex::new(Vec::new());

const LARGE_FRONT_TLS_CAP_FLOATS: usize = 4 * 1024 * 1024; // 16 MiB per thread
const LARGE_FRONT_POOL_MAX_FLOATS: usize = 160 * 1024 * 1024; // 640 MiB max cached front
const LARGE_FRONT_LOCAL_MAX_BUFS: usize = 8;
const LARGE_FRONT_GLOBAL_MAX_BUFS: usize = 4;
const CB_POOL_MAX_FLOATS: usize = 80 * 1024 * 1024; // 320 MiB max cached CB
const CB_POOL_LOCAL_MAX_BUFS: usize = 16;
const CB_POOL_GLOBAL_MAX_BUFS: usize = 4;
const DIRECT_REUSE_THRESHOLD_F32: usize = 128;

struct LargeFrontPoolF32 {
    local: Mutex<Vec<Vec<f32>>>,
}

impl LargeFrontPoolF32 {
    fn from_global() -> Self {
        let mut init = Vec::new();
        if let Ok(mut g) = GLOBAL_LARGE_FRONT_POOL_F32.lock() {
            init.append(&mut *g);
        }
        Self {
            local: Mutex::new(init),
        }
    }

    /// Acquires a front buffer of at least `elems` floats.
    /// Returns `(buf, already_zeroed)`: when `already_zeroed == true`, callers can skip
    /// `zero_lower_triangle_par_f32` because the newly allocated buffer was already zero-filled
    /// in parallel across `dispatch`.
    fn acquire(
        &self,
        elems: usize,
        dispatch: Option<ParDispatchF32<'_>>,
    ) -> Result<(Vec<f32>, bool), SolverError> {
        if let Ok(mut pool) = self.local.lock() {
            // Best-fit selection among buffers with capacity >= elems.
            let mut best: Option<(usize, usize)> = None;
            for (idx, v) in pool.iter().enumerate() {
                let cap = v.capacity();
                if cap >= elems && best.is_none_or(|(_, bc)| cap < bc) {
                    best = Some((idx, cap));
                }
            }
            if let Some((idx, _)) = best {
                let mut v = pool.swap_remove(idx);
                if v.len() < elems {
                    let old_len = v.len();
                    let extra = elems - old_len;
                    if let Some(d) = dispatch.filter(|d| extra >= 1_048_576 && d.num_threads() > 1)
                    {
                        let spare = &mut v.spare_capacity_mut()[..extra];
                        let base = SyncMutPtrF32(spare.as_mut_ptr() as *mut f32);
                        let chunks = (d.num_threads() * 2).min(extra / 65_536).max(2);
                        let stride = extra.div_ceil(chunks);
                        d.parallel_for(chunks, |ci| {
                            let s = ci * stride;
                            let e = (s + stride).min(extra);
                            if s < e {
                                unsafe {
                                    std::ptr::write_bytes(base.as_ptr().add(s), 0, e - s);
                                }
                            }
                        });
                        unsafe { v.set_len(elems) };
                    } else {
                        v.resize(elems, 0.0);
                    }
                }
                return Ok((v, false));
            }
        }
        // Fresh allocation: initialize in parallel via `MaybeUninit<f32>` so Windows demand-zero
        // page faults scale across all active threads instead of serializing on 1 core.
        let mut raw: Vec<MaybeUninit<f32>> = Vec::new();
        raw.try_reserve(elems).map_err(|_| {
            SolverError::OutOfMemory(format!(
                "allocator OOM for FP32 front ({:.2} MiB)",
                (elems * size_of::<f32>()) as f64 / (1024.0 * 1024.0)
            ))
        })?;
        unsafe { raw.set_len(elems) };
        let base_ptr = raw.as_mut_ptr() as *mut f32;
        if let Some(d) = dispatch.filter(|d| elems >= 1_048_576 && d.num_threads() > 1) {
            let base = SyncMutPtrF32(base_ptr);
            let chunks = (d.num_threads() * 2).min(elems / 65_536).max(2);
            let stride = elems.div_ceil(chunks);
            d.parallel_for(chunks, |ci| {
                let s = ci * stride;
                let e = (s + stride).min(elems);
                if s < e {
                    unsafe {
                        std::ptr::write_bytes(base.as_ptr().add(s), 0, e - s);
                    }
                }
            });
        } else {
            unsafe {
                std::ptr::write_bytes(base_ptr, 0, elems);
            }
        }
        let v = unsafe {
            let cap = raw.capacity();
            let len = raw.len();
            let ptr = raw.as_mut_ptr() as *mut f32;
            std::mem::forget(raw);
            Vec::from_raw_parts(ptr, len, cap)
        };
        Ok((v, true))
    }

    fn release(&self, v: Vec<f32>) {
        if v.capacity() > LARGE_FRONT_TLS_CAP_FLOATS && v.capacity() <= LARGE_FRONT_POOL_MAX_FLOATS
        {
            if let Ok(mut pool) = self.local.lock() {
                if pool.len() < LARGE_FRONT_LOCAL_MAX_BUFS {
                    pool.push(v);
                }
            }
        }
    }

    fn return_to_global(self) {
        let mut bufs = self.local.into_inner().unwrap_or_else(|e| e.into_inner());
        bufs.sort_unstable_by_key(|v| std::cmp::Reverse(v.capacity()));
        if let Ok(mut g) = GLOBAL_LARGE_FRONT_POOL_F32.lock() {
            for v in bufs {
                if g.len() >= LARGE_FRONT_GLOBAL_MAX_BUFS {
                    break;
                }
                if v.capacity() <= LARGE_FRONT_POOL_MAX_FLOATS {
                    g.push(v);
                }
            }
        }
    }
}

struct CbBufferPoolF32 {
    local: Mutex<Vec<Vec<f32>>>,
}

impl CbBufferPoolF32 {
    fn from_global() -> Self {
        let mut init = Vec::new();
        if let Ok(mut g) = GLOBAL_CB_POOL_F32.lock() {
            init.append(&mut *g);
        }
        Self {
            local: Mutex::new(init),
        }
    }

    fn acquire_uninit_or_reused(&self, len: usize) -> Result<Option<Vec<f32>>, SolverError> {
        if len >= 4096 {
            if let Ok(mut pool) = self.local.lock() {
                let mut best: Option<(usize, usize)> = None;
                for (idx, v) in pool.iter().enumerate() {
                    let cap = v.capacity();
                    if cap >= len
                        && cap <= len.saturating_mul(4)
                        && best.is_none_or(|(_, bc)| cap < bc)
                    {
                        best = Some((idx, cap));
                    }
                }
                if let Some((idx, _)) = best {
                    let mut v = pool.swap_remove(idx);
                    if v.len() < len {
                        v.resize(len, 0.0);
                    } else {
                        v.truncate(len);
                    }
                    return Ok(Some(v));
                }
            }
        }
        Ok(None)
    }

    fn release(&self, v: Vec<f32>) {
        if v.capacity() >= 4096 && v.capacity() <= CB_POOL_MAX_FLOATS {
            if let Ok(mut pool) = self.local.lock() {
                if pool.len() < CB_POOL_LOCAL_MAX_BUFS {
                    pool.push(v);
                }
            }
        }
    }

    fn return_to_global(self) {
        let mut bufs = self.local.into_inner().unwrap_or_else(|e| e.into_inner());
        bufs.sort_unstable_by_key(|v| std::cmp::Reverse(v.capacity()));
        if let Ok(mut g) = GLOBAL_CB_POOL_F32.lock() {
            for v in bufs {
                if g.len() >= CB_POOL_GLOBAL_MAX_BUFS {
                    break;
                }
                if v.capacity() <= CB_POOL_MAX_FLOATS {
                    g.push(v);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct TileBuf32x8([f32; MR_32 * NR_8]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
struct TileBuf48x8([f32; MR_48 * NR_8]);

#[cfg(target_arch = "x86_64")]
mod gemm_f32_avx512 {
    use std::arch::x86_64::*;

    use super::{
        Fp32Microkernel, MR_32, MR_48, NR_8, ParDispatchF32, SharedWorkspaceLeaseF32,
        SyncConstPtrF32, SyncMutPtrF32, TL_PACK_WS_F32, TileBuf32x8, TileBuf48x8,
    };

    /// Returns a 16-bit AVX-512 mask for lanes `0..16` satisfying `lo <= base + lane < hi`.
    #[inline(always)]
    fn lane_mask16(base: usize, lo: usize, hi: usize) -> __mmask16 {
        let start = lo.saturating_sub(base).min(16);
        let end = hi.saturating_sub(base).min(16);
        if start >= end {
            0
        } else {
            let len = end - start;
            let ones: u16 = if len == 16 {
                0xFFFF
            } else {
                ((1u32 << len) - 1) as u16
            };
            ones << start
        }
    }

    // ---- Zen 5 96 MiB 3D V-Cache + 1 MiB L2 Blocking Helpers for 4-byte f32 ----

    /// Choose `kc <= 512` keeping packed `A + B` within 64 MiB of Zen 5's 96 MiB L3 and
    /// `B_strip` (`8 * 512 * 4 = 16 KiB`) cleanly inside 1/3 of Zen 5's 48 KiB L1D.
    #[inline]
    fn choose_kc_f32(m: usize, n: usize, k: usize) -> usize {
        const KC_MAX: usize = 512;
        const L3_PACK_BUDGET_FLOATS: usize = 16 * 1024 * 1024; // 64 MiB
        let mn = m.saturating_add(n).max(1);
        let l3_kc = (L3_PACK_BUDGET_FLOATS / mn).clamp(128, KC_MAX);
        let kc_cap = (l3_kc & !15).max(128);
        if k <= kc_cap {
            k
        } else {
            let chunks = k.div_ceil(kc_cap);
            k.div_ceil(chunks)
        }
    }

    /// Choose `(mc, nc_slab)` for Zen 5's 1 MiB private L2 + 96 MiB L3 with 4-byte `f32`.
    #[inline]
    fn choose_tiles_f32(m: usize, n: usize, kc: usize, nt: usize, mr: usize) -> (usize, usize) {
        if nt <= 1 {
            // 1T owns full 1 MiB L2: size A_tile <= 576 KiB (147,456 f32s) and sweep NC = 512 cols.
            let mc_l2 = ((147_456 / kc.max(1)) / mr).clamp(2, 24) * mr;
            let nc_l3 = (512usize / NR_8) * NR_8;
            return (mc_l2, nc_l3);
        }

        // Parallel: <=8T (1 thread/core) gets 576 KiB L2 for A_tile; SMT (>8T) gets 384 KiB.
        let l2_budget_f32 = if nt > 8 { 98_304usize } else { 147_456usize };
        let mc_l2 = ((l2_budget_f32 / kc.max(1)) / mr).clamp(2, 16) * mr;
        let dim = m.max(n);
        let (raw_mc, raw_nc) = if dim <= 768 {
            (96usize, 64usize)
        } else if dim <= 1536 {
            (144, 96)
        } else if dim <= 3072 {
            (mc_l2.min(192), 128)
        } else if kc <= 384 {
            (mc_l2.min(288), 160)
        } else {
            (mc_l2.min(288), 128)
        };
        let mc = (raw_mc / mr).max(1) * mr;
        let nc = (raw_nc / NR_8).max(1) * NR_8;
        (mc, nc)
    }

    /// Exact lower-triangle element count inside tile `[ic0..ic1) x [j0..j1)` for LPT sorting.
    #[inline]
    fn lower_tile_area(ic0: usize, ic1: usize, j0: usize, j1: usize) -> usize {
        if ic1 <= j0 || j1 <= j0 || ic1 <= ic0 {
            return 0;
        }
        let j1_eff = j1.min(ic1);
        if ic0 >= j1_eff {
            return (ic1 - ic0) * (j1_eff - j0);
        }
        let mut area = 0usize;
        if j0 < ic0 {
            area += (ic1 - ic0) * (ic0 - j0);
        }
        let d0 = ic0.max(j0);
        let tri = j1_eff - d0;
        area += tri * (tri + 1) / 2;
        if j1_eff < ic1 {
            area += (ic1 - j1_eff) * tri;
        }
        area
    }

    // ---- TLB- & L1D-Set-Conflict-Free Strip Packers (avx512f,fma only) ----

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_strips_48(
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        a: *const f32,
        lda: usize,
        dst_base: *mut f32,
    ) {
        let full_s1 = s1.min(m / MR_48);
        let mut s = s0;
        while s < full_s1 {
            let batch = (full_s1 - s).min(4);
            let mut p0 = 0usize;
            while p0 < kc {
                let p1 = (p0 + 16).min(kc);
                for p in p0..p1 {
                    unsafe {
                        let col = a.add(p * lda + s * MR_48);
                        if batch == 4 {
                            let d0 = dst_base.add((s * kc + p) * MR_48);
                            let d1 = dst_base.add(((s + 1) * kc + p) * MR_48);
                            let d2 = dst_base.add(((s + 2) * kc + p) * MR_48);
                            let d3 = dst_base.add(((s + 3) * kc + p) * MR_48);
                            _mm512_store_ps(d0, _mm512_loadu_ps(col));
                            _mm512_store_ps(d0.add(16), _mm512_loadu_ps(col.add(16)));
                            _mm512_store_ps(d0.add(32), _mm512_loadu_ps(col.add(32)));
                            _mm512_store_ps(d1, _mm512_loadu_ps(col.add(48)));
                            _mm512_store_ps(d1.add(16), _mm512_loadu_ps(col.add(64)));
                            _mm512_store_ps(d1.add(32), _mm512_loadu_ps(col.add(80)));
                            _mm512_store_ps(d2, _mm512_loadu_ps(col.add(96)));
                            _mm512_store_ps(d2.add(16), _mm512_loadu_ps(col.add(112)));
                            _mm512_store_ps(d2.add(32), _mm512_loadu_ps(col.add(128)));
                            _mm512_store_ps(d3, _mm512_loadu_ps(col.add(144)));
                            _mm512_store_ps(d3.add(16), _mm512_loadu_ps(col.add(160)));
                            _mm512_store_ps(d3.add(32), _mm512_loadu_ps(col.add(176)));
                        } else {
                            for bi in 0..batch {
                                let src = col.add(bi * MR_48);
                                let dst = dst_base.add(((s + bi) * kc + p) * MR_48);
                                _mm512_store_ps(dst, _mm512_loadu_ps(src));
                                _mm512_store_ps(dst.add(16), _mm512_loadu_ps(src.add(16)));
                                _mm512_store_ps(dst.add(32), _mm512_loadu_ps(src.add(32)));
                            }
                        }
                    }
                }
                p0 = p1;
            }
            s += batch;
        }

        if full_s1 < s1 {
            let st = full_s1;
            let ir = st * MR_48;
            let rem = m - ir;
            let m0 = lane_mask16(0, 0, rem);
            let m1 = lane_mask16(16, 0, rem);
            let m2 = lane_mask16(32, 0, rem);
            let z = _mm512_setzero_ps();
            let mut dst = unsafe { dst_base.add(st * kc * MR_48) };
            for p in 0..kc {
                unsafe {
                    let src = a.add(p * lda + ir);
                    let v0 = if m0 != 0 {
                        _mm512_maskz_loadu_ps(m0, src)
                    } else {
                        z
                    };
                    let v1 = if m1 != 0 {
                        _mm512_maskz_loadu_ps(m1, src.add(16))
                    } else {
                        z
                    };
                    let v2 = if m2 != 0 {
                        _mm512_maskz_loadu_ps(m2, src.add(32))
                    } else {
                        z
                    };
                    _mm512_store_ps(dst, v0);
                    _mm512_store_ps(dst.add(16), v1);
                    _mm512_store_ps(dst.add(32), v2);
                    dst = dst.add(MR_48);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_strips_32(
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        a: *const f32,
        lda: usize,
        dst_base: *mut f32,
    ) {
        let full_s1 = s1.min(m / MR_32);
        let mut s = s0;
        while s < full_s1 {
            let batch = (full_s1 - s).min(4);
            let mut p0 = 0usize;
            while p0 < kc {
                let p1 = (p0 + 16).min(kc);
                for p in p0..p1 {
                    unsafe {
                        let col = a.add(p * lda + s * MR_32);
                        for bi in 0..batch {
                            let src = col.add(bi * MR_32);
                            let dst = dst_base.add(((s + bi) * kc + p) * MR_32);
                            _mm512_store_ps(dst, _mm512_loadu_ps(src));
                            _mm512_store_ps(dst.add(16), _mm512_loadu_ps(src.add(16)));
                        }
                    }
                }
                p0 = p1;
            }
            s += batch;
        }

        if full_s1 < s1 {
            let st = full_s1;
            let ir = st * MR_32;
            let rem = m - ir;
            let m0 = lane_mask16(0, 0, rem);
            let m1 = lane_mask16(16, 0, rem);
            let z = _mm512_setzero_ps();
            let mut dst = unsafe { dst_base.add(st * kc * MR_32) };
            for p in 0..kc {
                unsafe {
                    let src = a.add(p * lda + ir);
                    let v0 = if m0 != 0 {
                        _mm512_maskz_loadu_ps(m0, src)
                    } else {
                        z
                    };
                    let v1 = if m1 != 0 {
                        _mm512_maskz_loadu_ps(m1, src.add(16))
                    } else {
                        z
                    };
                    _mm512_store_ps(dst, v0);
                    _mm512_store_ps(dst.add(16), v1);
                    dst = dst.add(MR_32);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_strips_8(
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        b: *const f32,
        ldb: usize,
        dst_base: *mut f32,
    ) {
        let full_s1 = s1.min(n / NR_8);
        let mut s = s0;
        while s < full_s1 {
            let batch = (full_s1 - s).min(8);
            let mut p0 = 0usize;
            while p0 < kc {
                let p1 = (p0 + 16).min(kc);
                for p in p0..p1 {
                    unsafe {
                        let col = b.add(p * ldb + s * NR_8);
                        if batch == 8 {
                            for bi in 0..8 {
                                let src = col.add(bi * NR_8);
                                let dst = dst_base.add(((s + bi) * kc + p) * NR_8);
                                _mm256_store_ps(dst, _mm256_loadu_ps(src));
                            }
                        } else {
                            for bi in 0..batch {
                                let src = col.add(bi * NR_8);
                                let dst = dst_base.add(((s + bi) * kc + p) * NR_8);
                                _mm256_store_ps(dst, _mm256_loadu_ps(src));
                            }
                        }
                    }
                }
                p0 = p1;
            }
            s += batch;
        }

        if full_s1 < s1 {
            let st = full_s1;
            let jr = st * NR_8;
            let rem = n - jr;
            let mut dst = unsafe { dst_base.add(st * kc * NR_8) };
            for p in 0..kc {
                unsafe {
                    let src = b.add(p * ldb + jr);
                    for r in 0..rem {
                        *dst.add(r) = *src.add(r);
                    }
                    for r in rem..NR_8 {
                        *dst.add(r) = 0.0;
                    }
                    dst = dst.add(NR_8);
                }
            }
        }
    }

    // ---- Zen 5 Zero-Init + 8x K-Unrolled + Spread C-Prefetch Microkernels ----

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn microkernel_32x8_full(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_ps();
            let (mut c00, mut c10) = (z, z);
            let (mut c01, mut c11) = (z, z);
            let (mut c02, mut c12) = (z, z);
            let (mut c03, mut c13) = (z, z);
            let (mut c04, mut c14) = (z, z);
            let (mut c05, mut c15) = (z, z);
            let (mut c06, mut c16) = (z, z);
            let (mut c07, mut c17) = (z, z);

            macro_rules! fma_step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_ps($ap);
                    let a1 = _mm512_load_ps($ap.add(16));

                    let b0 = _mm512_set1_ps(*$bp);
                    c00 = _mm512_fnmadd_ps(a0, b0, c00);
                    c10 = _mm512_fnmadd_ps(a1, b0, c10);

                    let b1 = _mm512_set1_ps(*$bp.add(1));
                    c01 = _mm512_fnmadd_ps(a0, b1, c01);
                    c11 = _mm512_fnmadd_ps(a1, b1, c11);

                    let b2 = _mm512_set1_ps(*$bp.add(2));
                    c02 = _mm512_fnmadd_ps(a0, b2, c02);
                    c12 = _mm512_fnmadd_ps(a1, b2, c12);

                    let b3 = _mm512_set1_ps(*$bp.add(3));
                    c03 = _mm512_fnmadd_ps(a0, b3, c03);
                    c13 = _mm512_fnmadd_ps(a1, b3, c13);

                    let b4 = _mm512_set1_ps(*$bp.add(4));
                    c04 = _mm512_fnmadd_ps(a0, b4, c04);
                    c14 = _mm512_fnmadd_ps(a1, b4, c14);

                    let b5 = _mm512_set1_ps(*$bp.add(5));
                    c05 = _mm512_fnmadd_ps(a0, b5, c05);
                    c15 = _mm512_fnmadd_ps(a1, b5, c15);

                    let b6 = _mm512_set1_ps(*$bp.add(6));
                    c06 = _mm512_fnmadd_ps(a0, b6, c06);
                    c16 = _mm512_fnmadd_ps(a1, b6, c16);

                    let b7 = _mm512_set1_ps(*$bp.add(7));
                    c07 = _mm512_fnmadd_ps(a0, b7, c07);
                    c17 = _mm512_fnmadd_ps(a1, b7, c17);
                }};
            }

            macro_rules! step8 {
                () => {{
                    fma_step!(ap, bp);
                    fma_step!(ap.add(32), bp.add(8));
                    fma_step!(ap.add(64), bp.add(16));
                    fma_step!(ap.add(96), bp.add(24));
                    fma_step!(ap.add(128), bp.add(32));
                    fma_step!(ap.add(160), bp.add(40));
                    fma_step!(ap.add(192), bp.add(48));
                    fma_step!(ap.add(224), bp.add(56));
                    ap = ap.add(256);
                    bp = bp.add(64);
                }};
            }

            macro_rules! pf_c_col {
                ($j:expr) => {{
                    let p = c.add($j * ldc) as *const i8;
                    _mm_prefetch::<_MM_HINT_T0>(p);
                    _mm_prefetch::<_MM_HINT_T0>(p.add(64));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(124));
                }};
            }

            if kc >= 96 {
                let mut rem = kc - 96;
                while rem >= 8 {
                    step8!();
                    rem -= 8;
                }
                while rem > 0 {
                    fma_step!(ap, bp);
                    ap = ap.add(32);
                    bp = bp.add(8);
                    rem -= 1;
                }
                pf_c_col!(0);
                step8!();
                pf_c_col!(1);
                step8!();
                pf_c_col!(2);
                step8!();
                pf_c_col!(3);
                step8!();
                pf_c_col!(4);
                step8!();
                pf_c_col!(5);
                step8!();
                pf_c_col!(6);
                step8!();
                pf_c_col!(7);
                step8!();
                step8!();
                step8!();
                step8!();
                step8!();
                let _ = (ap, bp);
            } else {
                let mut rem = kc;
                while rem >= 8 {
                    step8!();
                    rem -= 8;
                }
                while rem > 0 {
                    fma_step!(ap, bp);
                    ap = ap.add(32);
                    bp = bp.add(8);
                    rem -= 1;
                }
            }

            macro_rules! add_store {
                ($j:expr, $r0:expr, $r1:expr) => {{
                    let cp = c.add($j * ldc);
                    _mm512_storeu_ps(cp, _mm512_add_ps(_mm512_loadu_ps(cp), $r0));
                    _mm512_storeu_ps(cp.add(16), _mm512_add_ps(_mm512_loadu_ps(cp.add(16)), $r1));
                }};
            }

            add_store!(0, c00, c10);
            add_store!(1, c01, c11);
            add_store!(2, c02, c12);
            add_store!(3, c03, c13);
            add_store!(4, c04, c14);
            add_store!(5, c05, c15);
            add_store!(6, c06, c16);
            add_store!(7, c07, c17);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn microkernel_32x8_accum_buf(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        out: &mut TileBuf32x8,
    ) {
        unsafe {
            let z = _mm512_setzero_ps();
            let (mut c00, mut c10) = (z, z);
            let (mut c01, mut c11) = (z, z);
            let (mut c02, mut c12) = (z, z);
            let (mut c03, mut c13) = (z, z);
            let (mut c04, mut c14) = (z, z);
            let (mut c05, mut c15) = (z, z);
            let (mut c06, mut c16) = (z, z);
            let (mut c07, mut c17) = (z, z);

            macro_rules! fma_step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_ps($ap);
                    let a1 = _mm512_load_ps($ap.add(16));

                    let b0 = _mm512_set1_ps(*$bp);
                    c00 = _mm512_fnmadd_ps(a0, b0, c00);
                    c10 = _mm512_fnmadd_ps(a1, b0, c10);

                    let b1 = _mm512_set1_ps(*$bp.add(1));
                    c01 = _mm512_fnmadd_ps(a0, b1, c01);
                    c11 = _mm512_fnmadd_ps(a1, b1, c11);

                    let b2 = _mm512_set1_ps(*$bp.add(2));
                    c02 = _mm512_fnmadd_ps(a0, b2, c02);
                    c12 = _mm512_fnmadd_ps(a1, b2, c12);

                    let b3 = _mm512_set1_ps(*$bp.add(3));
                    c03 = _mm512_fnmadd_ps(a0, b3, c03);
                    c13 = _mm512_fnmadd_ps(a1, b3, c13);

                    let b4 = _mm512_set1_ps(*$bp.add(4));
                    c04 = _mm512_fnmadd_ps(a0, b4, c04);
                    c14 = _mm512_fnmadd_ps(a1, b4, c14);

                    let b5 = _mm512_set1_ps(*$bp.add(5));
                    c05 = _mm512_fnmadd_ps(a0, b5, c05);
                    c15 = _mm512_fnmadd_ps(a1, b5, c15);

                    let b6 = _mm512_set1_ps(*$bp.add(6));
                    c06 = _mm512_fnmadd_ps(a0, b6, c06);
                    c16 = _mm512_fnmadd_ps(a1, b6, c16);

                    let b7 = _mm512_set1_ps(*$bp.add(7));
                    c07 = _mm512_fnmadd_ps(a0, b7, c07);
                    c17 = _mm512_fnmadd_ps(a1, b7, c17);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                fma_step!(ap, bp);
                fma_step!(ap.add(32), bp.add(8));
                fma_step!(ap.add(64), bp.add(16));
                fma_step!(ap.add(96), bp.add(24));
                fma_step!(ap.add(128), bp.add(32));
                fma_step!(ap.add(160), bp.add(40));
                fma_step!(ap.add(192), bp.add(48));
                fma_step!(ap.add(224), bp.add(56));
                ap = ap.add(256);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem > 0 {
                fma_step!(ap, bp);
                ap = ap.add(32);
                bp = bp.add(8);
                rem -= 1;
            }

            let p = out.0.as_mut_ptr();
            _mm512_store_ps(p, c00);
            _mm512_store_ps(p.add(16), c10);
            _mm512_store_ps(p.add(32), c01);
            _mm512_store_ps(p.add(48), c11);
            _mm512_store_ps(p.add(64), c02);
            _mm512_store_ps(p.add(80), c12);
            _mm512_store_ps(p.add(96), c03);
            _mm512_store_ps(p.add(112), c13);
            _mm512_store_ps(p.add(128), c04);
            _mm512_store_ps(p.add(144), c14);
            _mm512_store_ps(p.add(160), c05);
            _mm512_store_ps(p.add(176), c15);
            _mm512_store_ps(p.add(192), c06);
            _mm512_store_ps(p.add(208), c16);
            _mm512_store_ps(p.add(224), c07);
            _mm512_store_ps(p.add(240), c17);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn microkernel_48x8_full(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        unsafe {
            let z = _mm512_setzero_ps();
            let (mut c00, mut c10, mut c20) = (z, z, z);
            let (mut c01, mut c11, mut c21) = (z, z, z);
            let (mut c02, mut c12, mut c22) = (z, z, z);
            let (mut c03, mut c13, mut c23) = (z, z, z);
            let (mut c04, mut c14, mut c24) = (z, z, z);
            let (mut c05, mut c15, mut c25) = (z, z, z);
            let (mut c06, mut c16, mut c26) = (z, z, z);
            let (mut c07, mut c17, mut c27) = (z, z, z);

            macro_rules! fma_step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_ps($ap);
                    let a1 = _mm512_load_ps($ap.add(16));
                    let a2 = _mm512_load_ps($ap.add(32));

                    let b0 = _mm512_set1_ps(*$bp);
                    c00 = _mm512_fnmadd_ps(a0, b0, c00);
                    c10 = _mm512_fnmadd_ps(a1, b0, c10);
                    c20 = _mm512_fnmadd_ps(a2, b0, c20);

                    let b1 = _mm512_set1_ps(*$bp.add(1));
                    c01 = _mm512_fnmadd_ps(a0, b1, c01);
                    c11 = _mm512_fnmadd_ps(a1, b1, c11);
                    c21 = _mm512_fnmadd_ps(a2, b1, c21);

                    let b2 = _mm512_set1_ps(*$bp.add(2));
                    c02 = _mm512_fnmadd_ps(a0, b2, c02);
                    c12 = _mm512_fnmadd_ps(a1, b2, c12);
                    c22 = _mm512_fnmadd_ps(a2, b2, c22);

                    let b3 = _mm512_set1_ps(*$bp.add(3));
                    c03 = _mm512_fnmadd_ps(a0, b3, c03);
                    c13 = _mm512_fnmadd_ps(a1, b3, c13);
                    c23 = _mm512_fnmadd_ps(a2, b3, c23);

                    let b4 = _mm512_set1_ps(*$bp.add(4));
                    c04 = _mm512_fnmadd_ps(a0, b4, c04);
                    c14 = _mm512_fnmadd_ps(a1, b4, c14);
                    c24 = _mm512_fnmadd_ps(a2, b4, c24);

                    let b5 = _mm512_set1_ps(*$bp.add(5));
                    c05 = _mm512_fnmadd_ps(a0, b5, c05);
                    c15 = _mm512_fnmadd_ps(a1, b5, c15);
                    c25 = _mm512_fnmadd_ps(a2, b5, c25);

                    let b6 = _mm512_set1_ps(*$bp.add(6));
                    c06 = _mm512_fnmadd_ps(a0, b6, c06);
                    c16 = _mm512_fnmadd_ps(a1, b6, c16);
                    c26 = _mm512_fnmadd_ps(a2, b6, c26);

                    let b7 = _mm512_set1_ps(*$bp.add(7));
                    c07 = _mm512_fnmadd_ps(a0, b7, c07);
                    c17 = _mm512_fnmadd_ps(a1, b7, c17);
                    c27 = _mm512_fnmadd_ps(a2, b7, c27);
                }};
            }

            macro_rules! step8 {
                () => {{
                    fma_step!(ap, bp);
                    fma_step!(ap.add(48), bp.add(8));
                    fma_step!(ap.add(96), bp.add(16));
                    fma_step!(ap.add(144), bp.add(24));
                    fma_step!(ap.add(192), bp.add(32));
                    fma_step!(ap.add(240), bp.add(40));
                    fma_step!(ap.add(288), bp.add(48));
                    fma_step!(ap.add(336), bp.add(56));
                    ap = ap.add(384);
                    bp = bp.add(64);
                }};
            }

            macro_rules! pf_c_col {
                ($j:expr) => {{
                    let p = c.add($j * ldc) as *const i8;
                    _mm_prefetch::<_MM_HINT_T0>(p);
                    _mm_prefetch::<_MM_HINT_T0>(p.add(64));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(128));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(188));
                }};
            }

            if kc >= 96 {
                let mut rem = kc - 96;
                while rem >= 8 {
                    step8!();
                    rem -= 8;
                }
                while rem > 0 {
                    fma_step!(ap, bp);
                    ap = ap.add(48);
                    bp = bp.add(8);
                    rem -= 1;
                }

                // Spread C column prefetches across 64 K-steps (1 col every 8 K-steps),
                // leaving 32 K-steps (~400 cycles) after col 7 prefetch before load+add+store.
                pf_c_col!(0);
                step8!();
                pf_c_col!(1);
                step8!();
                pf_c_col!(2);
                step8!();
                pf_c_col!(3);
                step8!();
                pf_c_col!(4);
                step8!();
                pf_c_col!(5);
                step8!();
                pf_c_col!(6);
                step8!();
                pf_c_col!(7);
                step8!();
                step8!();
                step8!();
                step8!();
                step8!();
                let _ = (ap, bp);
            } else {
                let mut rem = kc;
                while rem >= 8 {
                    step8!();
                    rem -= 8;
                }
                while rem > 0 {
                    fma_step!(ap, bp);
                    ap = ap.add(48);
                    bp = bp.add(8);
                    rem -= 1;
                }
            }

            macro_rules! add_store {
                ($j:expr, $r0:expr, $r1:expr, $r2:expr) => {{
                    let cp = c.add($j * ldc);
                    _mm512_storeu_ps(cp, _mm512_add_ps(_mm512_loadu_ps(cp), $r0));
                    _mm512_storeu_ps(cp.add(16), _mm512_add_ps(_mm512_loadu_ps(cp.add(16)), $r1));
                    _mm512_storeu_ps(cp.add(32), _mm512_add_ps(_mm512_loadu_ps(cp.add(32)), $r2));
                }};
            }

            add_store!(0, c00, c10, c20);
            add_store!(1, c01, c11, c21);
            add_store!(2, c02, c12, c22);
            add_store!(3, c03, c13, c23);
            add_store!(4, c04, c14, c24);
            add_store!(5, c05, c15, c25);
            add_store!(6, c06, c16, c26);
            add_store!(7, c07, c17, c27);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn microkernel_48x8_accum_buf(
        kc: usize,
        mut ap: *const f32,
        mut bp: *const f32,
        out: &mut TileBuf48x8,
    ) {
        unsafe {
            let z = _mm512_setzero_ps();
            let (mut c00, mut c10, mut c20) = (z, z, z);
            let (mut c01, mut c11, mut c21) = (z, z, z);
            let (mut c02, mut c12, mut c22) = (z, z, z);
            let (mut c03, mut c13, mut c23) = (z, z, z);
            let (mut c04, mut c14, mut c24) = (z, z, z);
            let (mut c05, mut c15, mut c25) = (z, z, z);
            let (mut c06, mut c16, mut c26) = (z, z, z);
            let (mut c07, mut c17, mut c27) = (z, z, z);

            macro_rules! fma_step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_ps($ap);
                    let a1 = _mm512_load_ps($ap.add(16));
                    let a2 = _mm512_load_ps($ap.add(32));

                    let b0 = _mm512_set1_ps(*$bp);
                    c00 = _mm512_fnmadd_ps(a0, b0, c00);
                    c10 = _mm512_fnmadd_ps(a1, b0, c10);
                    c20 = _mm512_fnmadd_ps(a2, b0, c20);

                    let b1 = _mm512_set1_ps(*$bp.add(1));
                    c01 = _mm512_fnmadd_ps(a0, b1, c01);
                    c11 = _mm512_fnmadd_ps(a1, b1, c11);
                    c21 = _mm512_fnmadd_ps(a2, b1, c21);

                    let b2 = _mm512_set1_ps(*$bp.add(2));
                    c02 = _mm512_fnmadd_ps(a0, b2, c02);
                    c12 = _mm512_fnmadd_ps(a1, b2, c12);
                    c22 = _mm512_fnmadd_ps(a2, b2, c22);

                    let b3 = _mm512_set1_ps(*$bp.add(3));
                    c03 = _mm512_fnmadd_ps(a0, b3, c03);
                    c13 = _mm512_fnmadd_ps(a1, b3, c13);
                    c23 = _mm512_fnmadd_ps(a2, b3, c23);

                    let b4 = _mm512_set1_ps(*$bp.add(4));
                    c04 = _mm512_fnmadd_ps(a0, b4, c04);
                    c14 = _mm512_fnmadd_ps(a1, b4, c14);
                    c24 = _mm512_fnmadd_ps(a2, b4, c24);

                    let b5 = _mm512_set1_ps(*$bp.add(5));
                    c05 = _mm512_fnmadd_ps(a0, b5, c05);
                    c15 = _mm512_fnmadd_ps(a1, b5, c15);
                    c25 = _mm512_fnmadd_ps(a2, b5, c25);

                    let b6 = _mm512_set1_ps(*$bp.add(6));
                    c06 = _mm512_fnmadd_ps(a0, b6, c06);
                    c16 = _mm512_fnmadd_ps(a1, b6, c16);
                    c26 = _mm512_fnmadd_ps(a2, b6, c26);

                    let b7 = _mm512_set1_ps(*$bp.add(7));
                    c07 = _mm512_fnmadd_ps(a0, b7, c07);
                    c17 = _mm512_fnmadd_ps(a1, b7, c17);
                    c27 = _mm512_fnmadd_ps(a2, b7, c27);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                fma_step!(ap, bp);
                fma_step!(ap.add(48), bp.add(8));
                fma_step!(ap.add(96), bp.add(16));
                fma_step!(ap.add(144), bp.add(24));
                fma_step!(ap.add(192), bp.add(32));
                fma_step!(ap.add(240), bp.add(40));
                fma_step!(ap.add(288), bp.add(48));
                fma_step!(ap.add(336), bp.add(56));
                ap = ap.add(384);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem > 0 {
                fma_step!(ap, bp);
                ap = ap.add(48);
                bp = bp.add(8);
                rem -= 1;
            }

            let p = out.0.as_mut_ptr();
            _mm512_store_ps(p, c00);
            _mm512_store_ps(p.add(16), c10);
            _mm512_store_ps(p.add(32), c20);

            _mm512_store_ps(p.add(48), c01);
            _mm512_store_ps(p.add(64), c11);
            _mm512_store_ps(p.add(80), c21);

            _mm512_store_ps(p.add(96), c02);
            _mm512_store_ps(p.add(112), c12);
            _mm512_store_ps(p.add(128), c22);

            _mm512_store_ps(p.add(144), c03);
            _mm512_store_ps(p.add(160), c13);
            _mm512_store_ps(p.add(176), c23);

            _mm512_store_ps(p.add(192), c04);
            _mm512_store_ps(p.add(208), c14);
            _mm512_store_ps(p.add(224), c24);

            _mm512_store_ps(p.add(240), c05);
            _mm512_store_ps(p.add(256), c15);
            _mm512_store_ps(p.add(272), c25);

            _mm512_store_ps(p.add(288), c06);
            _mm512_store_ps(p.add(304), c16);
            _mm512_store_ps(p.add(320), c26);

            _mm512_store_ps(p.add(336), c07);
            _mm512_store_ps(p.add(352), c17);
            _mm512_store_ps(p.add(368), c27);
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn rank1_rect_range_f32(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        unsafe {
            for j in j0..j1 {
                let bj = *b.add(j);
                let vb = _mm512_set1_ps(bj);
                let cj = c.add(j * ldc);
                let mut i = 0usize;
                while i + 32 <= m {
                    let a0 = _mm512_loadu_ps(a.add(i));
                    let a1 = _mm512_loadu_ps(a.add(i + 16));
                    let c0 = _mm512_loadu_ps(cj.add(i));
                    let c1 = _mm512_loadu_ps(cj.add(i + 16));
                    _mm512_storeu_ps(cj.add(i), _mm512_fnmadd_ps(a0, vb, c0));
                    _mm512_storeu_ps(cj.add(i + 16), _mm512_fnmadd_ps(a1, vb, c1));
                    i += 32;
                }
                while i + 16 <= m {
                    let a0 = _mm512_loadu_ps(a.add(i));
                    let c0 = _mm512_loadu_ps(cj.add(i));
                    _mm512_storeu_ps(cj.add(i), _mm512_fnmadd_ps(a0, vb, c0));
                    i += 16;
                }
                while i < m {
                    *cj.add(i) = (-*a.add(i)).mul_add(bj, *cj.add(i));
                    i += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rank2_rect_range_f32(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
    ) {
        unsafe {
            let a1p = a.add(lda);
            let b1p = b.add(ldb);
            for j in j0..j1 {
                let b0s = *b.add(j);
                let b1s = *b1p.add(j);
                let vb0 = _mm512_set1_ps(b0s);
                let vb1 = _mm512_set1_ps(b1s);
                let cj = c.add(j * ldc);
                let mut i = 0usize;
                while i + 32 <= m {
                    let c0 = _mm512_loadu_ps(cj.add(i));
                    let c1 = _mm512_loadu_ps(cj.add(i + 16));
                    let r0 = _mm512_fnmadd_ps(_mm512_loadu_ps(a.add(i)), vb0, c0);
                    let r1 = _mm512_fnmadd_ps(_mm512_loadu_ps(a.add(i + 16)), vb0, c1);
                    let r0 = _mm512_fnmadd_ps(_mm512_loadu_ps(a1p.add(i)), vb1, r0);
                    let r1 = _mm512_fnmadd_ps(_mm512_loadu_ps(a1p.add(i + 16)), vb1, r1);
                    _mm512_storeu_ps(cj.add(i), r0);
                    _mm512_storeu_ps(cj.add(i + 16), r1);
                    i += 32;
                }
                while i + 16 <= m {
                    let c0 = _mm512_loadu_ps(cj.add(i));
                    let r0 = _mm512_fnmadd_ps(_mm512_loadu_ps(a.add(i)), vb0, c0);
                    let r0 = _mm512_fnmadd_ps(_mm512_loadu_ps(a1p.add(i)), vb1, r0);
                    _mm512_storeu_ps(cj.add(i), r0);
                    i += 16;
                }
                while i < m {
                    let mut v = *cj.add(i);
                    v = (-*a.add(i)).mul_add(b0s, v);
                    v = (-*a1p.add(i)).mul_add(b1s, v);
                    *cj.add(i) = v;
                    i += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn rank1_lower_range_f32(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f32,
        b: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        unsafe {
            for j in j0..j1 {
                let bj = *b.add(j);
                let vb = _mm512_set1_ps(bj);
                let cj = c.add(j * ldc);
                let mut i = j;
                while i + 32 <= m {
                    let a0 = _mm512_loadu_ps(a.add(i));
                    let a1 = _mm512_loadu_ps(a.add(i + 16));
                    let c0 = _mm512_loadu_ps(cj.add(i));
                    let c1 = _mm512_loadu_ps(cj.add(i + 16));
                    _mm512_storeu_ps(cj.add(i), _mm512_fnmadd_ps(a0, vb, c0));
                    _mm512_storeu_ps(cj.add(i + 16), _mm512_fnmadd_ps(a1, vb, c1));
                    i += 32;
                }
                while i + 16 <= m {
                    let a0 = _mm512_loadu_ps(a.add(i));
                    let c0 = _mm512_loadu_ps(cj.add(i));
                    _mm512_storeu_ps(cj.add(i), _mm512_fnmadd_ps(a0, vb, c0));
                    i += 16;
                }
                while i < m {
                    *cj.add(i) = (-*a.add(i)).mul_add(bj, *cj.add(i));
                    i += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    #[allow(clippy::too_many_arguments)]
    unsafe fn rank2_lower_range_f32(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
    ) {
        unsafe {
            let a1p = a.add(lda);
            let b1p = b.add(ldb);
            for j in j0..j1 {
                let b0s = *b.add(j);
                let b1s = *b1p.add(j);
                let vb0 = _mm512_set1_ps(b0s);
                let vb1 = _mm512_set1_ps(b1s);
                let cj = c.add(j * ldc);
                let mut i = j;
                while i + 32 <= m {
                    let c0 = _mm512_loadu_ps(cj.add(i));
                    let c1 = _mm512_loadu_ps(cj.add(i + 16));
                    let r0 = _mm512_fnmadd_ps(_mm512_loadu_ps(a.add(i)), vb0, c0);
                    let r1 = _mm512_fnmadd_ps(_mm512_loadu_ps(a.add(i + 16)), vb0, c1);
                    let r0 = _mm512_fnmadd_ps(_mm512_loadu_ps(a1p.add(i)), vb1, r0);
                    let r1 = _mm512_fnmadd_ps(_mm512_loadu_ps(a1p.add(i + 16)), vb1, r1);
                    _mm512_storeu_ps(cj.add(i), r0);
                    _mm512_storeu_ps(cj.add(i + 16), r1);
                    i += 32;
                }
                while i + 16 <= m {
                    let c0 = _mm512_loadu_ps(cj.add(i));
                    let r0 = _mm512_fnmadd_ps(_mm512_loadu_ps(a.add(i)), vb0, c0);
                    let r0 = _mm512_fnmadd_ps(_mm512_loadu_ps(a1p.add(i)), vb1, r0);
                    _mm512_storeu_ps(cj.add(i), r0);
                    i += 16;
                }
                while i < m {
                    let mut v = *cj.add(i);
                    v = (-*a.add(i)).mul_add(b0s, v);
                    v = (-*a1p.add(i)).mul_add(b1s, v);
                    *cj.add(i) = v;
                    i += 1;
                }
            }
        }
    }

    // ---- Macro-Tile Runners Operating on Pre-Packed Strip Buffers ----

    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_rect_macro_tile_f32(
        kern: Fp32Microkernel,
        kc: usize,
        m: usize,
        n: usize,
        ic0: usize,
        ic1: usize,
        js0: usize,
        js1: usize,
        pa: *const f32,
        pb: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        match kern {
            Fp32Microkernel::K32x8 => {
                let mut tile_buf = TileBuf32x8([0.0; MR_32 * NR_8]);
                for js in js0..js1 {
                    let j_glob = js * NR_8;
                    let nr = (n - j_glob).min(NR_8);
                    let bp = unsafe { pb.add(js * NR_8 * kc) };
                    let mut i_glob = ic0;
                    while i_glob < ic1 {
                        let sa = i_glob / MR_32;
                        let mr = (m - i_glob).min(MR_32);
                        let ap = unsafe { pa.add(sa * MR_32 * kc) };
                        let c_tile = unsafe { c.add(j_glob * ldc + i_glob) };
                        if mr == MR_32 && nr == NR_8 {
                            unsafe { microkernel_32x8_full(kc, ap, bp, c_tile, ldc) };
                        } else {
                            unsafe {
                                microkernel_32x8_accum_buf(kc, ap, bp, &mut tile_buf);
                                for jj in 0..nr {
                                    let dst_col = c_tile.add(jj * ldc);
                                    let src_col = jj * MR_32;
                                    for ii in 0..mr {
                                        *dst_col.add(ii) += tile_buf.0[src_col + ii];
                                    }
                                }
                            }
                        }
                        i_glob += MR_32;
                    }
                }
            }
            Fp32Microkernel::K48x8 => {
                let mut tile_buf = TileBuf48x8([0.0; MR_48 * NR_8]);
                for js in js0..js1 {
                    let j_glob = js * NR_8;
                    let nr = (n - j_glob).min(NR_8);
                    let bp = unsafe { pb.add(js * NR_8 * kc) };
                    let mut i_glob = ic0;
                    while i_glob < ic1 {
                        let sa = i_glob / MR_48;
                        let mr = (m - i_glob).min(MR_48);
                        let ap = unsafe { pa.add(sa * MR_48 * kc) };
                        let c_tile = unsafe { c.add(j_glob * ldc + i_glob) };
                        if mr == MR_48 && nr == NR_8 {
                            unsafe { microkernel_48x8_full(kc, ap, bp, c_tile, ldc) };
                        } else {
                            unsafe {
                                microkernel_48x8_accum_buf(kc, ap, bp, &mut tile_buf);
                                for jj in 0..nr {
                                    let dst_col = c_tile.add(jj * ldc);
                                    let src_col = jj * MR_48;
                                    for ii in 0..mr {
                                        *dst_col.add(ii) += tile_buf.0[src_col + ii];
                                    }
                                }
                            }
                        }
                        i_glob += MR_48;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn run_lower_macro_tile_f32(
        kern: Fp32Microkernel,
        kc: usize,
        m: usize,
        ic0: usize,
        ic1: usize,
        js0: usize,
        js1: usize,
        pa: *const f32,
        pb: *const f32,
        c: *mut f32,
        ldc: usize,
    ) {
        let on_diag_macro = ic0 < js1 * NR_8;
        match kern {
            Fp32Microkernel::K32x8 => {
                let mut tile_buf = TileBuf32x8([0.0; MR_32 * NR_8]);
                for js in js0..js1 {
                    let j_glob = js * NR_8;
                    if j_glob >= ic1 {
                        break;
                    }
                    let nr = (m - j_glob).min(NR_8);
                    let bp = unsafe { pb.add(js * NR_8 * kc) };
                    let mut i_glob = ic0;
                    while i_glob < ic1 {
                        let mr = (m - i_glob).min(MR_32);
                        if on_diag_macro && i_glob + mr <= j_glob {
                            i_glob += MR_32;
                            continue;
                        }
                        let sa = i_glob / MR_32;
                        let ap = unsafe { pa.add(sa * MR_32 * kc) };
                        let c_tile = unsafe { c.add(j_glob * ldc + i_glob) };
                        if !on_diag_macro || i_glob >= j_glob + nr {
                            if mr == MR_32 && nr == NR_8 {
                                unsafe { microkernel_32x8_full(kc, ap, bp, c_tile, ldc) };
                            } else {
                                unsafe {
                                    microkernel_32x8_accum_buf(kc, ap, bp, &mut tile_buf);
                                    for jj in 0..nr {
                                        let dst_col = c_tile.add(jj * ldc);
                                        let src_col = jj * MR_32;
                                        for ii in 0..mr {
                                            *dst_col.add(ii) += tile_buf.0[src_col + ii];
                                        }
                                    }
                                }
                            }
                        } else {
                            unsafe {
                                microkernel_32x8_accum_buf(kc, ap, bp, &mut tile_buf);
                                for jj in 0..nr {
                                    let col_glob = j_glob + jj;
                                    let ii_start = col_glob.saturating_sub(i_glob);
                                    if ii_start < mr {
                                        let dst_col = c_tile.add(jj * ldc);
                                        let src_col = jj * MR_32;
                                        for ii in ii_start..mr {
                                            *dst_col.add(ii) += tile_buf.0[src_col + ii];
                                        }
                                    }
                                }
                            }
                        }
                        i_glob += MR_32;
                    }
                }
            }
            Fp32Microkernel::K48x8 => {
                let mut tile_buf = TileBuf48x8([0.0; MR_48 * NR_8]);
                for js in js0..js1 {
                    let j_glob = js * NR_8;
                    if j_glob >= ic1 {
                        break;
                    }
                    let nr = (m - j_glob).min(NR_8);
                    let bp = unsafe { pb.add(js * NR_8 * kc) };
                    let mut i_glob = ic0;
                    while i_glob < ic1 {
                        let mr = (m - i_glob).min(MR_48);
                        if on_diag_macro && i_glob + mr <= j_glob {
                            i_glob += MR_48;
                            continue;
                        }
                        let sa = i_glob / MR_48;
                        let ap = unsafe { pa.add(sa * MR_48 * kc) };
                        let c_tile = unsafe { c.add(j_glob * ldc + i_glob) };
                        if !on_diag_macro || i_glob >= j_glob + nr {
                            if mr == MR_48 && nr == NR_8 {
                                unsafe { microkernel_48x8_full(kc, ap, bp, c_tile, ldc) };
                            } else {
                                unsafe {
                                    microkernel_48x8_accum_buf(kc, ap, bp, &mut tile_buf);
                                    for jj in 0..nr {
                                        let dst_col = c_tile.add(jj * ldc);
                                        let src_col = jj * MR_48;
                                        for ii in 0..mr {
                                            *dst_col.add(ii) += tile_buf.0[src_col + ii];
                                        }
                                    }
                                }
                            }
                        } else {
                            unsafe {
                                microkernel_48x8_accum_buf(kc, ap, bp, &mut tile_buf);
                                for jj in 0..nr {
                                    let col_glob = j_glob + jj;
                                    let ii_start = col_glob.saturating_sub(i_glob);
                                    if ii_start < mr {
                                        let dst_col = c_tile.add(jj * ldc);
                                        let src_col = jj * MR_48;
                                        for ii in ii_start..mr {
                                            *dst_col.add(ii) += tile_buf.0[src_col + ii];
                                        }
                                    }
                                }
                            }
                        }
                        i_glob += MR_48;
                    }
                }
            }
        }
    }

    // ---- 1T Drivers ----

    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_nt_rect_sub_f32_avx512(
        kern: Fp32Microkernel,
        m: usize,
        n: usize,
        k: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
    ) {
        if m == 0 || n == 0 || k == 0 {
            return;
        }
        if k == 1 {
            unsafe { rank1_rect_range_f32(m, 0, n, a, b, c, ldc) };
            return;
        }
        if k == 2 {
            unsafe { rank2_rect_range_f32(m, 0, n, a, lda, b, ldb, c, ldc) };
            return;
        }

        let mr = match kern {
            Fp32Microkernel::K32x8 => MR_32,
            Fp32Microkernel::K48x8 => MR_48,
        };

        TL_PACK_WS_F32.with(|cell| {
            let mut ws = cell.borrow_mut();
            let kc_step = choose_kc_f32(m, n, k);
            let (mc, nc_slab) = choose_tiles_f32(m, n, kc_step, 1, mr);
            let n_a = m.div_ceil(mr);
            let n_b = n.div_ceil(NR_8);
            let slab_strips = (nc_slab / NR_8).max(1);

            let mut pc = 0usize;
            while pc < k {
                let kc = (k - pc).min(kc_step);
                let pa = ws.ensure_a(n_a * mr * kc);
                let pb = ws.ensure_b(n_b * NR_8 * kc);
                unsafe {
                    match kern {
                        Fp32Microkernel::K32x8 => {
                            pack_strips_32(m, 0, n_a, kc, a.add(pc * lda), lda, pa);
                        }
                        Fp32Microkernel::K48x8 => {
                            pack_strips_48(m, 0, n_a, kc, a.add(pc * lda), lda, pa);
                        }
                    }
                    pack_strips_8(n, 0, n_b, kc, b.add(pc * ldb), ldb, pb);

                    let mut js0 = 0usize;
                    while js0 < n_b {
                        let js1 = (js0 + slab_strips).min(n_b);
                        let mut ic = 0usize;
                        while ic < m {
                            let ic1 = (ic + mc).min(m);
                            run_rect_macro_tile_f32(
                                kern, kc, m, n, ic, ic1, js0, js1, pa, pb, c, ldc,
                            );
                            ic = ic1;
                        }
                        js0 = js1;
                    }
                }
                pc += kc;
            }
        });
    }

    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_nt_lower_sub_f32_avx512(
        kern: Fp32Microkernel,
        m: usize,
        k: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
    ) {
        if m == 0 || k == 0 {
            return;
        }
        if k == 1 {
            unsafe { rank1_lower_range_f32(m, 0, m, a, b, c, ldc) };
            return;
        }
        if k == 2 {
            unsafe { rank2_lower_range_f32(m, 0, m, a, lda, b, ldb, c, ldc) };
            return;
        }

        let mr = match kern {
            Fp32Microkernel::K32x8 => MR_32,
            Fp32Microkernel::K48x8 => MR_48,
        };

        TL_PACK_WS_F32.with(|cell| {
            let mut ws = cell.borrow_mut();
            let kc_step = choose_kc_f32(m, m, k);
            let (mc, nc_slab) = choose_tiles_f32(m, m, kc_step, 1, mr);
            let n_a = m.div_ceil(mr);
            let n_b = m.div_ceil(NR_8);
            let slab_strips = (nc_slab / NR_8).max(1);

            let mut pc = 0usize;
            while pc < k {
                let kc = (k - pc).min(kc_step);
                let pa = ws.ensure_a(n_a * mr * kc);
                let pb = ws.ensure_b(n_b * NR_8 * kc);
                unsafe {
                    match kern {
                        Fp32Microkernel::K32x8 => {
                            pack_strips_32(m, 0, n_a, kc, a.add(pc * lda), lda, pa);
                        }
                        Fp32Microkernel::K48x8 => {
                            pack_strips_48(m, 0, n_a, kc, a.add(pc * lda), lda, pa);
                        }
                    }
                    pack_strips_8(m, 0, n_b, kc, b.add(pc * ldb), ldb, pb);

                    let mut js0 = 0usize;
                    while js0 < n_b {
                        let js1 = (js0 + slab_strips).min(n_b);
                        let j0 = js0 * NR_8;
                        let mut ic = (j0 / mr) * mr;
                        while ic < m {
                            let ic1 = (ic + mc).min(m);
                            let js1_eff = js1.min(ic1.div_ceil(NR_8));
                            if js0 < js1_eff {
                                run_lower_macro_tile_f32(
                                    kern, kc, m, ic, ic1, js0, js1_eff, pa, pb, c, ldc,
                                );
                            }
                            ic = ic1;
                        }
                        js0 = js1;
                    }
                }
                pc += kc;
            }
        });
    }

    // ---- Shared-Pack 2D LPT Parallel Lower GEMM (supports TopLevel AND Nested!) ----

    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn gemm_nt_lower_sub_par_f32_avx512(
        kern: Fp32Microkernel,
        m: usize,
        k: usize,
        a: *const f32,
        lda: usize,
        b: *const f32,
        ldb: usize,
        c: *mut f32,
        ldc: usize,
        dispatch: ParDispatchF32<'_>,
    ) {
        let a_s = SyncConstPtrF32(a);
        let b_s = SyncConstPtrF32(b);
        let c_s = SyncMutPtrF32(c);

        if k == 1 || k == 2 {
            let chunk = 32usize;
            let n_chunks = m.div_ceil(chunk);
            dispatch.parallel_for(n_chunks, |ci| {
                let j0 = ci * chunk;
                let j1 = (j0 + chunk).min(m);
                unsafe {
                    if k == 1 {
                        rank1_lower_range_f32(
                            m,
                            j0,
                            j1,
                            a_s.as_ptr(),
                            b_s.as_ptr(),
                            c_s.as_ptr(),
                            ldc,
                        );
                    } else {
                        rank2_lower_range_f32(
                            m,
                            j0,
                            j1,
                            a_s.as_ptr(),
                            lda,
                            b_s.as_ptr(),
                            ldb,
                            c_s.as_ptr(),
                            ldc,
                        );
                    }
                }
            });
            return;
        }

        let mr = match kern {
            Fp32Microkernel::K32x8 => MR_32,
            Fp32Microkernel::K48x8 => MR_48,
        };
        let nt = dispatch.num_threads();
        let mut lease = SharedWorkspaceLeaseF32::acquire();
        let ws = lease.get_mut();
        let kc_step = choose_kc_f32(m, m, k);
        let (mc, nc_slab) = choose_tiles_f32(m, m, kc_step, nt, mr);
        let n_a = m.div_ceil(mr);
        let n_b = m.div_ceil(NR_8);
        let slab_strips = (nc_slab / NR_8).max(1);
        let num_jslabs = n_b.div_ceil(slab_strips);

        ws.tiles.clear();
        for jsb in 0..num_jslabs {
            let js0 = jsb * slab_strips;
            let js1 = (js0 + slab_strips).min(n_b);
            let mut ic = ((js0 * NR_8) / mr) * mr;
            while ic < m {
                let ic1 = (ic + mc).min(m);
                let js1_eff = js1.min(ic1.div_ceil(NR_8));
                if js0 < js1_eff {
                    ws.tiles.push((ic, ic1, js0, js1_eff));
                }
                ic = ic1;
            }
        }

        // LPT ordering: largest full tiles run first, smaller diagonal/edge tiles fill the tail.
        ws.tiles.sort_unstable_by(|x, y| {
            let area_x = lower_tile_area(x.0, x.1, x.2 * NR_8, (x.3 * NR_8).min(m));
            let area_y = lower_tile_area(y.0, y.1, y.2 * NR_8, (y.3 * NR_8).min(m));
            area_y.cmp(&area_x)
        });

        let pa_s = SyncMutPtrF32(ws.ensure_a(n_a * mr * kc_step));
        let pb_s = SyncMutPtrF32(ws.ensure_b(n_b * NR_8 * kc_step));
        let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
        let pack_tasks = nt.max(1);

        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(kc_step);

            // Phase 1: Shared once-only parallel TLB-free packing of A and B panels.
            dispatch.parallel_for(pack_tasks, |tid| unsafe {
                let a_s0 = tid * n_a / pack_tasks;
                let a_s1 = (tid + 1) * n_a / pack_tasks;
                if a_s0 < a_s1 {
                    match kern {
                        Fp32Microkernel::K32x8 => {
                            pack_strips_32(
                                m,
                                a_s0,
                                a_s1,
                                kc,
                                a_s.as_ptr().add(pc * lda),
                                lda,
                                pa_s.as_ptr(),
                            );
                        }
                        Fp32Microkernel::K48x8 => {
                            pack_strips_48(
                                m,
                                a_s0,
                                a_s1,
                                kc,
                                a_s.as_ptr().add(pc * lda),
                                lda,
                                pa_s.as_ptr(),
                            );
                        }
                    }
                }
                let b_s0 = tid * n_b / pack_tasks;
                let b_s1 = (tid + 1) * n_b / pack_tasks;
                if b_s0 < b_s1 {
                    pack_strips_8(
                        m,
                        b_s0,
                        b_s1,
                        kc,
                        b_s.as_ptr().add(pc * ldb),
                        ldb,
                        pb_s.as_ptr(),
                    );
                }
            });

            // Phase 2: Dynamic LPT-sorted 2D macro-tile execution.
            dispatch.parallel_for(tiles_slice.len(), |ti| {
                let (ic0, ic1, js0, js1) = tiles_slice[ti];
                unsafe {
                    run_lower_macro_tile_f32(
                        kern,
                        kc,
                        m,
                        ic0,
                        ic1,
                        js0,
                        js1,
                        pa_s.as_ptr(),
                        pb_s.as_ptr(),
                        c_s.as_ptr(),
                        ldc,
                    );
                }
            });

            pc += kc;
        }
    }

    // ---- AVX-512F Vector Micro-Ops (strictly `avx512f,fma`, ZERO `avx512dq`) ----

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn axpy_sub_f32_avx512(dst: &mut [f32], src: &[f32], alpha: f32) {
        let len = dst.len();
        let d = dst.as_mut_ptr();
        let s = src.as_ptr();
        unsafe {
            let va = _mm512_set1_ps(alpha);
            let mut i = 0usize;
            while i + 32 <= len {
                let d0 = _mm512_loadu_ps(d.add(i));
                let d1 = _mm512_loadu_ps(d.add(i + 16));
                let s0 = _mm512_loadu_ps(s.add(i));
                let s1 = _mm512_loadu_ps(s.add(i + 16));
                _mm512_storeu_ps(d.add(i), _mm512_fnmadd_ps(s0, va, d0));
                _mm512_storeu_ps(d.add(i + 16), _mm512_fnmadd_ps(s1, va, d1));
                i += 32;
            }
            while i + 16 <= len {
                let d0 = _mm512_loadu_ps(d.add(i));
                let s0 = _mm512_loadu_ps(s.add(i));
                _mm512_storeu_ps(d.add(i), _mm512_fnmadd_ps(s0, va, d0));
                i += 16;
            }
            while i < len {
                *d.add(i) = (-*s.add(i)).mul_add(alpha, *d.add(i));
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn dot_f32_avx512(a: &[f32], b: &[f32]) -> f32 {
        let len = a.len();
        let ap = a.as_ptr();
        let bp = b.as_ptr();
        unsafe {
            let mut acc0 = _mm512_setzero_ps();
            let mut acc1 = _mm512_setzero_ps();
            let mut i = 0usize;
            while i + 32 <= len {
                acc0 =
                    _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
                acc1 = _mm512_fmadd_ps(
                    _mm512_loadu_ps(ap.add(i + 16)),
                    _mm512_loadu_ps(bp.add(i + 16)),
                    acc1,
                );
                i += 32;
            }
            while i + 16 <= len {
                acc0 =
                    _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), _mm512_loadu_ps(bp.add(i)), acc0);
                i += 16;
            }
            let sum_v = _mm512_add_ps(acc0, acc1);
            let mut sum = _mm512_reduce_add_ps(sum_v);
            while i < len {
                sum += *ap.add(i) * *bp.add(i);
                i += 1;
            }
            sum
        }
    }

    /// Pure AVX-512F `abs(v)` via integer `vpandd` (zero `avx512dq`).
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn abs_ps_avx512f(v: __m512) -> __m512 {
        let mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
        _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), mask))
    }

    /// Pure AVX-512F check returning `true` if ALL 16 lanes of `v` are finite (not Inf/NaN).
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn all_finite_ps_avx512f(v: __m512) -> bool {
        let exp_mask = _mm512_set1_epi32(0x7F80_0000u32 as i32);
        let exp = _mm512_and_si512(_mm512_castps_si512(v), exp_mask);
        _mm512_cmpeq_epi32_mask(exp, exp_mask) == 0
    }

    /// Returns `true` if every element in `s` is finite, using 32-wide pure AVX-512F.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn slice_all_finite_f32_avx512(s: &[f32]) -> bool {
        let len = s.len();
        let ptr = s.as_ptr();
        let exp_mask = _mm512_set1_epi32(0x7F80_0000u32 as i32);
        let mut i = 0usize;
        unsafe {
            while i + 32 <= len {
                let v0 = _mm512_loadu_ps(ptr.add(i));
                let v1 = _mm512_loadu_ps(ptr.add(i + 16));
                let e0 = _mm512_and_si512(_mm512_castps_si512(v0), exp_mask);
                let e1 = _mm512_and_si512(_mm512_castps_si512(v1), exp_mask);
                if _mm512_cmpeq_epi32_mask(e0, exp_mask) != 0
                    || _mm512_cmpeq_epi32_mask(e1, exp_mask) != 0
                {
                    return false;
                }
                i += 32;
            }
            while i + 16 <= len {
                let v0 = _mm512_loadu_ps(ptr.add(i));
                let e0 = _mm512_and_si512(_mm512_castps_si512(v0), exp_mask);
                if _mm512_cmpeq_epi32_mask(e0, exp_mask) != 0 {
                    return false;
                }
                i += 16;
            }
            while i < len {
                if !(*ptr.add(i)).is_finite() {
                    return false;
                }
                i += 1;
            }
        }
        true
    }

    /// Pure AVX-512F NaN-safe max-abs over `s` (returns `f32::NAN` if any element is NaN/Inf?
    /// Matches scalar `v.abs() > m` when finite, propagating non-finite as `f32::INFINITY`).
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn max_abs_slice_f32_avx512(s: &[f32]) -> f32 {
        let len = s.len();
        let ptr = s.as_ptr();
        let mut i = 0usize;
        let mut vmax0 = _mm512_setzero_ps();
        let mut vmax1 = _mm512_setzero_ps();
        let exp_mask = _mm512_set1_epi32(0x7F80_0000u32 as i32);
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFFu32 as i32);
        let mut any_bad = false;
        unsafe {
            while i + 32 <= len {
                let v0 = _mm512_loadu_ps(ptr.add(i));
                let v1 = _mm512_loadu_ps(ptr.add(i + 16));
                let i0 = _mm512_castps_si512(v0);
                let i1 = _mm512_castps_si512(v1);
                if _mm512_cmpeq_epi32_mask(_mm512_and_si512(i0, exp_mask), exp_mask) != 0
                    || _mm512_cmpeq_epi32_mask(_mm512_and_si512(i1, exp_mask), exp_mask) != 0
                {
                    any_bad = true;
                }
                let a0 = _mm512_castsi512_ps(_mm512_and_si512(i0, abs_mask));
                let a1 = _mm512_castsi512_ps(_mm512_and_si512(i1, abs_mask));
                vmax0 = _mm512_max_ps(vmax0, a0);
                vmax1 = _mm512_max_ps(vmax1, a1);
                i += 32;
            }
            while i + 16 <= len {
                let v0 = _mm512_loadu_ps(ptr.add(i));
                let i0 = _mm512_castps_si512(v0);
                if _mm512_cmpeq_epi32_mask(_mm512_and_si512(i0, exp_mask), exp_mask) != 0 {
                    any_bad = true;
                }
                let a0 = _mm512_castsi512_ps(_mm512_and_si512(i0, abs_mask));
                vmax0 = _mm512_max_ps(vmax0, a0);
                i += 16;
            }
            if any_bad {
                return f32::INFINITY;
            }
            let vm = _mm512_max_ps(vmax0, vmax1);
            let mut buf = [0.0f32; 16];
            _mm512_storeu_ps(buf.as_mut_ptr(), vm);
            let mut m = 0.0f32;
            for &x in &buf {
                if x > m {
                    m = x;
                }
            }
            while i < len {
                let v = (*ptr.add(i)).abs();
                if !v.is_finite() {
                    return f32::INFINITY;
                }
                if v > m {
                    m = v;
                }
                i += 1;
            }
            m
        }
    }

    /// 4-column unrolled AVX-512F multi-AXPY: `out[0..len] -= sum_j cols[j][0..len] * alphas[j]`.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn multi_axpy_sub_f32_avx512(
        out: *mut f32,
        len: usize,
        col_ptrs: &[*const f32],
        alphas: &[f32],
    ) {
        let ncols = col_ptrs.len();
        if len == 0 || ncols == 0 {
            return;
        }
        unsafe {
            let mut j = 0usize;
            while j + 4 <= ncols {
                let p0 = col_ptrs[j];
                let p1 = col_ptrs[j + 1];
                let p2 = col_ptrs[j + 2];
                let p3 = col_ptrs[j + 3];
                let a0 = _mm512_set1_ps(alphas[j]);
                let a1 = _mm512_set1_ps(alphas[j + 1]);
                let a2 = _mm512_set1_ps(alphas[j + 2]);
                let a3 = _mm512_set1_ps(alphas[j + 3]);

                let mut i = 0usize;
                while i + 32 <= len {
                    let mut d0 = _mm512_loadu_ps(out.add(i));
                    let mut d1 = _mm512_loadu_ps(out.add(i + 16));
                    d0 = _mm512_fnmadd_ps(_mm512_loadu_ps(p0.add(i)), a0, d0);
                    d1 = _mm512_fnmadd_ps(_mm512_loadu_ps(p0.add(i + 16)), a0, d1);
                    d0 = _mm512_fnmadd_ps(_mm512_loadu_ps(p1.add(i)), a1, d0);
                    d1 = _mm512_fnmadd_ps(_mm512_loadu_ps(p1.add(i + 16)), a1, d1);
                    d0 = _mm512_fnmadd_ps(_mm512_loadu_ps(p2.add(i)), a2, d0);
                    d1 = _mm512_fnmadd_ps(_mm512_loadu_ps(p2.add(i + 16)), a2, d1);
                    d0 = _mm512_fnmadd_ps(_mm512_loadu_ps(p3.add(i)), a3, d0);
                    d1 = _mm512_fnmadd_ps(_mm512_loadu_ps(p3.add(i + 16)), a3, d1);
                    _mm512_storeu_ps(out.add(i), d0);
                    _mm512_storeu_ps(out.add(i + 16), d1);
                    i += 32;
                }
                while i + 16 <= len {
                    let mut d0 = _mm512_loadu_ps(out.add(i));
                    d0 = _mm512_fnmadd_ps(_mm512_loadu_ps(p0.add(i)), a0, d0);
                    d0 = _mm512_fnmadd_ps(_mm512_loadu_ps(p1.add(i)), a1, d0);
                    d0 = _mm512_fnmadd_ps(_mm512_loadu_ps(p2.add(i)), a2, d0);
                    d0 = _mm512_fnmadd_ps(_mm512_loadu_ps(p3.add(i)), a3, d0);
                    _mm512_storeu_ps(out.add(i), d0);
                    i += 16;
                }
                let rem = len - i;
                if rem > 0 {
                    let mask = lane_mask16(0, 0, rem);
                    let mut d0 = _mm512_maskz_loadu_ps(mask, out.add(i));
                    d0 = _mm512_fnmadd_ps(_mm512_maskz_loadu_ps(mask, p0.add(i)), a0, d0);
                    d0 = _mm512_fnmadd_ps(_mm512_maskz_loadu_ps(mask, p1.add(i)), a1, d0);
                    d0 = _mm512_fnmadd_ps(_mm512_maskz_loadu_ps(mask, p2.add(i)), a2, d0);
                    d0 = _mm512_fnmadd_ps(_mm512_maskz_loadu_ps(mask, p3.add(i)), a3, d0);
                    _mm512_mask_storeu_ps(out.add(i), mask, d0);
                }
                j += 4;
            }

            while j < ncols {
                let p0 = col_ptrs[j];
                let a0s = alphas[j];
                let a0 = _mm512_set1_ps(a0s);
                let mut i = 0usize;
                while i + 32 <= len {
                    let d0 = _mm512_loadu_ps(out.add(i));
                    let d1 = _mm512_loadu_ps(out.add(i + 16));
                    _mm512_storeu_ps(
                        out.add(i),
                        _mm512_fnmadd_ps(_mm512_loadu_ps(p0.add(i)), a0, d0),
                    );
                    _mm512_storeu_ps(
                        out.add(i + 16),
                        _mm512_fnmadd_ps(_mm512_loadu_ps(p0.add(i + 16)), a0, d1),
                    );
                    i += 32;
                }
                while i + 16 <= len {
                    let d0 = _mm512_loadu_ps(out.add(i));
                    _mm512_storeu_ps(
                        out.add(i),
                        _mm512_fnmadd_ps(_mm512_loadu_ps(p0.add(i)), a0, d0),
                    );
                    i += 16;
                }
                let rem = len - i;
                if rem > 0 {
                    let mask = lane_mask16(0, 0, rem);
                    let d0 = _mm512_maskz_loadu_ps(mask, out.add(i));
                    let r0 = _mm512_fnmadd_ps(_mm512_maskz_loadu_ps(mask, p0.add(i)), a0, d0);
                    _mm512_mask_storeu_ps(out.add(i), mask, r0);
                }
                j += 1;
            }
        }
    }

    /// Single-pass fused GEMV + `w_dst` write + `l_dst = w * inv_d` + `|L| <= max_l` + finiteness
    /// check over `0..len` for 2-level optimistic 1x1 elimination (strictly `avx512f,fma`).
    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn fused_src_gemv_scale_check_f32_avx512(
        src: *const f32,
        w_dst: *mut f32,
        l_dst: *mut f32,
        len: usize,
        l_ptrs: &[*const f32],
        w_scalars: &[f32],
        inv_d: f32,
        max_l: f32,
    ) -> bool {
        let active = l_ptrs.len();
        let v_inv_d = _mm512_set1_ps(inv_d);
        let v_max_l = _mm512_set1_ps(max_l);
        let mut all_ok = true;
        let mut i = 0usize;

        unsafe {
            while i + 16 <= len {
                let mut wv = _mm512_loadu_ps(src.add(i));
                let mut j = 0usize;
                while j + 4 <= active {
                    wv = _mm512_fnmadd_ps(
                        _mm512_loadu_ps(l_ptrs[j].add(i)),
                        _mm512_set1_ps(w_scalars[j]),
                        wv,
                    );
                    wv = _mm512_fnmadd_ps(
                        _mm512_loadu_ps(l_ptrs[j + 1].add(i)),
                        _mm512_set1_ps(w_scalars[j + 1]),
                        wv,
                    );
                    wv = _mm512_fnmadd_ps(
                        _mm512_loadu_ps(l_ptrs[j + 2].add(i)),
                        _mm512_set1_ps(w_scalars[j + 2]),
                        wv,
                    );
                    wv = _mm512_fnmadd_ps(
                        _mm512_loadu_ps(l_ptrs[j + 3].add(i)),
                        _mm512_set1_ps(w_scalars[j + 3]),
                        wv,
                    );
                    j += 4;
                }
                while j < active {
                    wv = _mm512_fnmadd_ps(
                        _mm512_loadu_ps(l_ptrs[j].add(i)),
                        _mm512_set1_ps(w_scalars[j]),
                        wv,
                    );
                    j += 1;
                }
                _mm512_storeu_ps(w_dst.add(i), wv);
                let lv = _mm512_mul_ps(wv, v_inv_d);
                _mm512_storeu_ps(l_dst.add(i), lv);
                if all_ok {
                    let av = abs_ps_avx512f(lv);
                    let gt_mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(av, v_max_l);
                    if gt_mask != 0 || !all_finite_ps_avx512f(lv) {
                        all_ok = false;
                    }
                }
                i += 16;
            }
            while i < len {
                let mut w = *src.add(i);
                for j in 0..active {
                    w = (-*l_ptrs[j].add(i)).mul_add(w_scalars[j], w);
                }
                *w_dst.add(i) = w;
                let l = w * inv_d;
                *l_dst.add(i) = l;
                if !l.is_finite() || l.abs() > max_l {
                    all_ok = false;
                }
                i += 1;
            }
        }
        all_ok
    }

    /// Pure AVX-512F contiguous vector add-assign: `dst[0..len] += src[0..len]`.
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn vec_add_assign_inline(dst: *mut f32, src: *const f32, len: usize) {
        let mut i = 0usize;
        unsafe {
            while i + 64 <= len {
                let d0 = _mm512_loadu_ps(dst.add(i));
                let d1 = _mm512_loadu_ps(dst.add(i + 16));
                let d2 = _mm512_loadu_ps(dst.add(i + 32));
                let d3 = _mm512_loadu_ps(dst.add(i + 48));
                let s0 = _mm512_loadu_ps(src.add(i));
                let s1 = _mm512_loadu_ps(src.add(i + 16));
                let s2 = _mm512_loadu_ps(src.add(i + 32));
                let s3 = _mm512_loadu_ps(src.add(i + 48));
                _mm512_storeu_ps(dst.add(i), _mm512_add_ps(d0, s0));
                _mm512_storeu_ps(dst.add(i + 16), _mm512_add_ps(d1, s1));
                _mm512_storeu_ps(dst.add(i + 32), _mm512_add_ps(d2, s2));
                _mm512_storeu_ps(dst.add(i + 48), _mm512_add_ps(d3, s3));
                i += 64;
            }
            while i + 16 <= len {
                let d0 = _mm512_loadu_ps(dst.add(i));
                let s0 = _mm512_loadu_ps(src.add(i));
                _mm512_storeu_ps(dst.add(i), _mm512_add_ps(d0, s0));
                i += 16;
            }
            while i < len {
                *dst.add(i) += *src.add(i);
                i += 1;
            }
        }
    }

    /// Entire run-encoded packed extend-add column range under `avx512f,fma` (zero per-run `vzeroupper`!).
    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn extend_add_packed_range_avx512(
        front_ptr: *mut f32,
        front_size: usize,
        cb_ptr: *const f32,
        cb_size: usize,
        rel_map: &[usize],
        runs: &[(usize, usize, usize)],
        j0: usize,
        j1: usize,
        mut off: usize,
    ) {
        let mut r_cur = runs.partition_point(|&(s0, _, len)| s0 + len <= j0);
        for j in j0..j1 {
            while r_cur < runs.len() && runs[r_cur].0 + runs[r_cur].2 <= j {
                r_cur += 1;
            }
            let c_p = rel_map[j];
            let len = cb_size - j;
            unsafe {
                let dst_col = front_ptr.add(c_p * front_size);
                let src_base = cb_ptr.add(off);
                let (s0, d0, len0) = runs[r_cur];
                let skip = j - s0;
                vec_add_assign_inline(dst_col.add(d0 + skip), src_base, len0 - skip);
                for &(rs, rd, rlen) in &runs[r_cur + 1..] {
                    vec_add_assign_inline(dst_col.add(rd), src_base.add(rs - j), rlen);
                }
            }
            off += len;
        }
    }

    /// Entire run-encoded unpacked extend-add column range under `avx512f,fma` (zero per-run `vzeroupper`!).
    #[target_feature(enable = "avx512f,fma")]
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn extend_add_unpacked_range_avx512(
        front_ptr: *mut f32,
        front_size: usize,
        child_ptr: *const f32,
        child_ld: usize,
        child_nelim: usize,
        rel_map: &[usize],
        runs: &[(usize, usize, usize)],
        j0: usize,
        j1: usize,
    ) {
        let mut r_cur = runs.partition_point(|&(s0, _, len)| s0 + len <= j0);
        for j in j0..j1 {
            while r_cur < runs.len() && runs[r_cur].0 + runs[r_cur].2 <= j {
                r_cur += 1;
            }
            let c_p = rel_map[j];
            let src_col = child_nelim + j;
            unsafe {
                let dst_col = front_ptr.add(c_p * front_size);
                let src_base = child_ptr.add(src_col * child_ld + child_nelim);
                let (s0, d0, len0) = runs[r_cur];
                let skip = j - s0;
                vec_add_assign_inline(dst_col.add(d0 + skip), src_base.add(j), len0 - skip);
                for &(rs, rd, rlen) in &runs[r_cur + 1..] {
                    vec_add_assign_inline(dst_col.add(rd), src_base.add(rs), rlen);
                }
            }
        }
    }

    /// AVX-512F lower-triangle zeroing (temporal or non-temporal streaming).
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn zero_col_range_f32_avx512(
        base: *mut f32,
        m: usize,
        j0: usize,
        j1: usize,
        use_nt: bool,
    ) {
        let z = _mm512_setzero_ps();
        unsafe {
            if use_nt {
                for j in j0..j1 {
                    let mut p = base.add(j * m + j);
                    let mut rem = m - j;
                    let mis = (p as usize) & 63;
                    if mis != 0 {
                        let head = ((64 - mis) / 4).min(rem);
                        for _ in 0..head {
                            *p = 0.0;
                            p = p.add(1);
                        }
                        rem -= head;
                    }
                    while rem >= 64 {
                        _mm512_stream_ps(p, z);
                        _mm512_stream_ps(p.add(16), z);
                        _mm512_stream_ps(p.add(32), z);
                        _mm512_stream_ps(p.add(48), z);
                        p = p.add(64);
                        rem -= 64;
                    }
                    while rem >= 16 {
                        _mm512_stream_ps(p, z);
                        p = p.add(16);
                        rem -= 16;
                    }
                    while rem > 0 {
                        *p = 0.0;
                        p = p.add(1);
                        rem -= 1;
                    }
                }
                _mm_sfence();
            } else {
                for j in j0..j1 {
                    let mut p = base.add(j * m + j);
                    let mut rem = m - j;
                    while rem >= 64 {
                        _mm512_storeu_ps(p, z);
                        _mm512_storeu_ps(p.add(16), z);
                        _mm512_storeu_ps(p.add(32), z);
                        _mm512_storeu_ps(p.add(48), z);
                        p = p.add(64);
                        rem -= 64;
                    }
                    while rem >= 16 {
                        _mm512_storeu_ps(p, z);
                        p = p.add(16);
                        rem -= 16;
                    }
                    while rem > 0 {
                        *p = 0.0;
                        p = p.add(1);
                        rem -= 1;
                    }
                }
            }
        }
    }

    // ---- 4-Col/8-Col Blocked AVX-512F Triangular Solve Microkernels ----

    /// Row-blocked 4-column unrolled AVX-512F `dst[0..rows] (+/-)= L[0..rows, 0..cols] * x[0..cols]`.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemv_n_f32_avx512<const SUB: bool>(
        rows: usize,
        cols: usize,
        l_base: *const f32,
        ld: usize,
        x: *const f32,
        dst: *mut f32,
    ) {
        const ROW_BLK: usize = 1024; // 4 KiB in L1D
        if rows == 0 || cols == 0 {
            return;
        }
        unsafe {
            let mut i0 = 0usize;
            while i0 < rows {
                let blk = (rows - i0).min(ROW_BLK);
                let d_blk = dst.add(i0);
                let l_blk = l_base.add(i0);

                let mut j = 0usize;
                while j + 4 <= cols {
                    let vx0 = _mm512_set1_ps(if SUB { -*x.add(j) } else { *x.add(j) });
                    let vx1 = _mm512_set1_ps(if SUB { -*x.add(j + 1) } else { *x.add(j + 1) });
                    let vx2 = _mm512_set1_ps(if SUB { -*x.add(j + 2) } else { *x.add(j + 2) });
                    let vx3 = _mm512_set1_ps(if SUB { -*x.add(j + 3) } else { *x.add(j + 3) });
                    let c0 = l_blk.add(j * ld);
                    let c1 = l_blk.add((j + 1) * ld);
                    let c2 = l_blk.add((j + 2) * ld);
                    let c3 = l_blk.add((j + 3) * ld);

                    let mut i = 0usize;
                    while i + 32 <= blk {
                        let mut u0 = _mm512_loadu_ps(d_blk.add(i));
                        let mut u1 = _mm512_loadu_ps(d_blk.add(i + 16));
                        u0 = _mm512_fmadd_ps(_mm512_loadu_ps(c0.add(i)), vx0, u0);
                        u1 = _mm512_fmadd_ps(_mm512_loadu_ps(c0.add(i + 16)), vx0, u1);
                        u0 = _mm512_fmadd_ps(_mm512_loadu_ps(c1.add(i)), vx1, u0);
                        u1 = _mm512_fmadd_ps(_mm512_loadu_ps(c1.add(i + 16)), vx1, u1);
                        u0 = _mm512_fmadd_ps(_mm512_loadu_ps(c2.add(i)), vx2, u0);
                        u1 = _mm512_fmadd_ps(_mm512_loadu_ps(c2.add(i + 16)), vx2, u1);
                        u0 = _mm512_fmadd_ps(_mm512_loadu_ps(c3.add(i)), vx3, u0);
                        u1 = _mm512_fmadd_ps(_mm512_loadu_ps(c3.add(i + 16)), vx3, u1);
                        _mm512_storeu_ps(d_blk.add(i), u0);
                        _mm512_storeu_ps(d_blk.add(i + 16), u1);
                        i += 32;
                    }
                    if i + 16 <= blk {
                        let mut u0 = _mm512_loadu_ps(d_blk.add(i));
                        u0 = _mm512_fmadd_ps(_mm512_loadu_ps(c0.add(i)), vx0, u0);
                        u0 = _mm512_fmadd_ps(_mm512_loadu_ps(c1.add(i)), vx1, u0);
                        u0 = _mm512_fmadd_ps(_mm512_loadu_ps(c2.add(i)), vx2, u0);
                        u0 = _mm512_fmadd_ps(_mm512_loadu_ps(c3.add(i)), vx3, u0);
                        _mm512_storeu_ps(d_blk.add(i), u0);
                        i += 16;
                    }
                    let tail = blk - i;
                    if tail > 0 {
                        let mask = lane_mask16(0, 0, tail);
                        let mut u0 = _mm512_maskz_loadu_ps(mask, d_blk.add(i));
                        u0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c0.add(i)), vx0, u0);
                        u0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c1.add(i)), vx1, u0);
                        u0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c2.add(i)), vx2, u0);
                        u0 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c3.add(i)), vx3, u0);
                        _mm512_mask_storeu_ps(d_blk.add(i), mask, u0);
                    }
                    j += 4;
                }

                while j < cols {
                    let xj = *x.add(j);
                    if xj != 0.0 {
                        let vx0 = _mm512_set1_ps(if SUB { -xj } else { xj });
                        let c0 = l_blk.add(j * ld);
                        let mut i = 0usize;
                        while i + 16 <= blk {
                            let u0 = _mm512_loadu_ps(d_blk.add(i));
                            _mm512_storeu_ps(
                                d_blk.add(i),
                                _mm512_fmadd_ps(_mm512_loadu_ps(c0.add(i)), vx0, u0),
                            );
                            i += 16;
                        }
                        let tail = blk - i;
                        if tail > 0 {
                            let mask = lane_mask16(0, 0, tail);
                            let u0 = _mm512_maskz_loadu_ps(mask, d_blk.add(i));
                            let r0 =
                                _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c0.add(i)), vx0, u0);
                            _mm512_mask_storeu_ps(d_blk.add(i), mask, r0);
                        }
                    }
                    j += 1;
                }

                i0 += blk;
            }
        }
    }

    /// 8-column / 4-column unrolled AVX-512F `dst[j] -= dot(L[0..rows, j], x[0..rows])`.
    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemv_t_sub_f32_avx512(
        rows: usize,
        cols: usize,
        l_base: *const f32,
        ld: usize,
        x: *const f32,
        dst: *mut f32,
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

                let z = _mm512_setzero_ps();
                let (mut a0a, mut a0b) = (z, z);
                let (mut a1a, mut a1b) = (z, z);
                let (mut a2a, mut a2b) = (z, z);
                let (mut a3a, mut a3b) = (z, z);
                let (mut a4a, mut a4b) = (z, z);
                let (mut a5a, mut a5b) = (z, z);
                let (mut a6a, mut a6b) = (z, z);
                let (mut a7a, mut a7b) = (z, z);

                let mut i = 0usize;
                while i + 32 <= rows {
                    let xv0 = _mm512_loadu_ps(x.add(i));
                    let xv1 = _mm512_loadu_ps(x.add(i + 16));
                    a0a = _mm512_fmadd_ps(_mm512_loadu_ps(c0.add(i)), xv0, a0a);
                    a0b = _mm512_fmadd_ps(_mm512_loadu_ps(c0.add(i + 16)), xv1, a0b);
                    a1a = _mm512_fmadd_ps(_mm512_loadu_ps(c1.add(i)), xv0, a1a);
                    a1b = _mm512_fmadd_ps(_mm512_loadu_ps(c1.add(i + 16)), xv1, a1b);
                    a2a = _mm512_fmadd_ps(_mm512_loadu_ps(c2.add(i)), xv0, a2a);
                    a2b = _mm512_fmadd_ps(_mm512_loadu_ps(c2.add(i + 16)), xv1, a2b);
                    a3a = _mm512_fmadd_ps(_mm512_loadu_ps(c3.add(i)), xv0, a3a);
                    a3b = _mm512_fmadd_ps(_mm512_loadu_ps(c3.add(i + 16)), xv1, a3b);
                    a4a = _mm512_fmadd_ps(_mm512_loadu_ps(c4.add(i)), xv0, a4a);
                    a4b = _mm512_fmadd_ps(_mm512_loadu_ps(c4.add(i + 16)), xv1, a4b);
                    a5a = _mm512_fmadd_ps(_mm512_loadu_ps(c5.add(i)), xv0, a5a);
                    a5b = _mm512_fmadd_ps(_mm512_loadu_ps(c5.add(i + 16)), xv1, a5b);
                    a6a = _mm512_fmadd_ps(_mm512_loadu_ps(c6.add(i)), xv0, a6a);
                    a6b = _mm512_fmadd_ps(_mm512_loadu_ps(c6.add(i + 16)), xv1, a6b);
                    a7a = _mm512_fmadd_ps(_mm512_loadu_ps(c7.add(i)), xv0, a7a);
                    a7b = _mm512_fmadd_ps(_mm512_loadu_ps(c7.add(i + 16)), xv1, a7b);
                    i += 32;
                }
                if i + 16 <= rows {
                    let xv0 = _mm512_loadu_ps(x.add(i));
                    a0a = _mm512_fmadd_ps(_mm512_loadu_ps(c0.add(i)), xv0, a0a);
                    a1a = _mm512_fmadd_ps(_mm512_loadu_ps(c1.add(i)), xv0, a1a);
                    a2a = _mm512_fmadd_ps(_mm512_loadu_ps(c2.add(i)), xv0, a2a);
                    a3a = _mm512_fmadd_ps(_mm512_loadu_ps(c3.add(i)), xv0, a3a);
                    a4a = _mm512_fmadd_ps(_mm512_loadu_ps(c4.add(i)), xv0, a4a);
                    a5a = _mm512_fmadd_ps(_mm512_loadu_ps(c5.add(i)), xv0, a5a);
                    a6a = _mm512_fmadd_ps(_mm512_loadu_ps(c6.add(i)), xv0, a6a);
                    a7a = _mm512_fmadd_ps(_mm512_loadu_ps(c7.add(i)), xv0, a7a);
                    i += 16;
                }
                let tail = rows - i;
                if tail > 0 {
                    let mask = lane_mask16(0, 0, tail);
                    let xv0 = _mm512_maskz_loadu_ps(mask, x.add(i));
                    a0a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c0.add(i)), xv0, a0a);
                    a1a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c1.add(i)), xv0, a1a);
                    a2a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c2.add(i)), xv0, a2a);
                    a3a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c3.add(i)), xv0, a3a);
                    a4a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c4.add(i)), xv0, a4a);
                    a5a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c5.add(i)), xv0, a5a);
                    a6a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c6.add(i)), xv0, a6a);
                    a7a = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(mask, c7.add(i)), xv0, a7a);
                }

                *dst.add(j) -= _mm512_reduce_add_ps(_mm512_add_ps(a0a, a0b));
                *dst.add(j + 1) -= _mm512_reduce_add_ps(_mm512_add_ps(a1a, a1b));
                *dst.add(j + 2) -= _mm512_reduce_add_ps(_mm512_add_ps(a2a, a2b));
                *dst.add(j + 3) -= _mm512_reduce_add_ps(_mm512_add_ps(a3a, a3b));
                *dst.add(j + 4) -= _mm512_reduce_add_ps(_mm512_add_ps(a4a, a4b));
                *dst.add(j + 5) -= _mm512_reduce_add_ps(_mm512_add_ps(a5a, a5b));
                *dst.add(j + 6) -= _mm512_reduce_add_ps(_mm512_add_ps(a6a, a6b));
                *dst.add(j + 7) -= _mm512_reduce_add_ps(_mm512_add_ps(a7a, a7b));
                j += 8;
            }

            while j < cols {
                let s = dot_f32_avx512(
                    std::slice::from_raw_parts(l_base.add(j * ld), rows),
                    std::slice::from_raw_parts(x, rows),
                );
                *dst.add(j) -= s;
                j += 1;
            }
        }
    }
}

#[inline]
fn required_col_major_len_f32(rows: usize, cols: usize, ld: usize) -> usize {
    if rows == 0 || cols == 0 {
        return 0;
    }
    (cols - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(rows))
        .expect("FP32 matrix stride/dimension overflow")
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn check_rect_bounds_f32(
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &[f32],
    ldc: usize,
) {
    assert!(lda >= m, "lda ({lda}) < m ({m})");
    assert!(ldb >= n, "ldb ({ldb}) < n ({n})");
    assert!(ldc >= m, "ldc ({ldc}) < m ({m})");

    let req_a = required_col_major_len_f32(m, k, lda);
    let req_b = required_col_major_len_f32(n, k, ldb);
    let req_c = required_col_major_len_f32(m, n, ldc);

    assert!(
        a.len() >= req_a,
        "a.len() ({}) < required ({req_a}) for m={m}, k={k}, lda={lda}",
        a.len()
    );
    assert!(
        b.len() >= req_b,
        "b.len() ({}) < required ({req_b}) for n={n}, k={k}, ldb={ldb}",
        b.len()
    );
    assert!(
        c.len() >= req_c,
        "c.len() ({}) < required ({req_c}) for m={m}, n={n}, ldc={ldc}",
        c.len()
    );
}

/// Rectangular FP32 GEMM update `C -= A * B^T` (`m x n`), runtime-dispatched to AVX-512.
#[allow(clippy::too_many_arguments)]
pub fn gemm_nt_rect_sub_f32(
    kern: Fp32Microkernel,
    m: usize,
    n: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    check_rect_bounds_f32(m, n, k, a, lda, b, ldb, c, ldc);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kern;
    #[cfg(target_arch = "aarch64")]
    if active_simd_level() == SimdLevel::Neon {
        unsafe {
            crate::kernel::gemm_neon::update32::<false>(
                m,
                n,
                k,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                c.as_mut_ptr(),
                ldc,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if active_simd_level() == SimdLevel::Avx512 {
        unsafe {
            gemm_f32_avx512::gemm_nt_rect_sub_f32_avx512(
                kern,
                m,
                n,
                k,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                c.as_mut_ptr(),
                ldc,
            );
        }
        return;
    }
    for j in 0..n {
        for p in 0..k {
            let bp = b[p * ldb + j];
            for i in 0..m {
                c[j * ldc + i] -= a[p * lda + i] * bp;
            }
        }
    }
}

/// Lower-triangular FP32 GEMM update `C_lower -= A * B^T` (`m x m`), runtime-dispatched to AVX-512.
#[allow(clippy::too_many_arguments)]
pub fn gemm_nt_lower_sub_f32(
    kern: Fp32Microkernel,
    m: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
) {
    if m == 0 || k == 0 {
        return;
    }
    check_rect_bounds_f32(m, m, k, a, lda, b, ldb, c, ldc);
    #[cfg(not(target_arch = "x86_64"))]
    let _ = kern;
    #[cfg(target_arch = "aarch64")]
    if active_simd_level() == SimdLevel::Neon {
        unsafe {
            crate::kernel::gemm_neon::update32::<true>(
                m,
                m,
                k,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                c.as_mut_ptr(),
                ldc,
            );
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if active_simd_level() == SimdLevel::Avx512 {
        unsafe {
            gemm_f32_avx512::gemm_nt_lower_sub_f32_avx512(
                kern,
                m,
                k,
                a.as_ptr(),
                lda,
                b.as_ptr(),
                ldb,
                c.as_mut_ptr(),
                ldc,
            );
        }
        return;
    }
    for j in 0..m {
        for p in 0..k {
            let bp = b[p * ldb + j];
            for i in j..m {
                c[j * ldc + i] -= a[p * lda + i] * bp;
            }
        }
    }
}

#[inline]
fn axpy_sub_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if dst.len() >= 16 && active_simd_level() == SimdLevel::Avx512 {
        unsafe { gemm_f32_avx512::axpy_sub_f32_avx512(dst, src, alpha) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if dst.len() >= 4 && active_simd_level() == SimdLevel::Neon {
        unsafe {
            crate::kernel::gemm_neon::axpy32(dst.as_mut_ptr(), src.as_ptr(), dst.len(), alpha)
        };
        return;
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d -= alpha * s;
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "x86_64")]
    if a.len() >= 16 && active_simd_level() == SimdLevel::Avx512 {
        return unsafe { gemm_f32_avx512::dot_f32_avx512(a, b) };
    }
    let mut s = 0.0f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        s += x * y;
    }
    s
}

#[inline]
fn slice_all_finite_f32(s: &[f32]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if s.len() >= 16 && active_simd_level() == SimdLevel::Avx512 {
        return unsafe { gemm_f32_avx512::slice_all_finite_f32_avx512(s) };
    }
    s.iter().all(|v| v.is_finite())
}

#[inline]
fn max_abs_slice_f32(s: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    if s.len() >= 16 && active_simd_level() == SimdLevel::Avx512 {
        return unsafe { gemm_f32_avx512::max_abs_slice_f32_avx512(s) };
    }
    let mut m = 0.0f32;
    for &x in s {
        let v = x.abs();
        if !v.is_finite() {
            return f32::INFINITY;
        }
        if v > m {
            m = v;
        }
    }
    m
}

#[inline]
unsafe fn multi_axpy_sub_f32(
    out: *mut f32,
    len: usize,
    col_ptrs: &[*const f32],
    alphas: &[f32],
    is_avx512: bool,
) {
    #[cfg(target_arch = "x86_64")]
    if is_avx512 && len >= 16 {
        unsafe { gemm_f32_avx512::multi_axpy_sub_f32_avx512(out, len, col_ptrs, alphas) };
        return;
    }
    let _ = is_avx512;
    unsafe {
        for (j, &cp) in col_ptrs.iter().enumerate() {
            let a = alphas[j];
            for i in 0..len {
                *out.add(i) = (-*cp.add(i)).mul_add(a, *out.add(i));
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn fused_src_gemv_scale_check_f32(
    src: *const f32,
    w_dst: *mut f32,
    l_dst: *mut f32,
    len: usize,
    l_ptrs: &[*const f32],
    w_scalars: &[f32],
    inv_d: f32,
    max_l: f32,
    is_avx512: bool,
) -> bool {
    #[cfg(target_arch = "x86_64")]
    if is_avx512 && len >= 16 {
        return unsafe {
            gemm_f32_avx512::fused_src_gemv_scale_check_f32_avx512(
                src, w_dst, l_dst, len, l_ptrs, w_scalars, inv_d, max_l,
            )
        };
    }
    let _ = is_avx512;
    let active = l_ptrs.len();
    let mut all_ok = true;
    unsafe {
        for i in 0..len {
            let mut w = *src.add(i);
            for j in 0..active {
                w = (-*l_ptrs[j].add(i)).mul_add(w_scalars[j], w);
            }
            *w_dst.add(i) = w;
            let l = w * inv_d;
            *l_dst.add(i) = l;
            if !l.is_finite() || l.abs() > max_l {
                all_ok = false;
            }
        }
    }
    all_ok
}

// ============================================================================
// 2. Dense FP32 Partial Symmetric Indefinite LDL^T Frontal Factorizer
//    (2-Level Row-Banded Panel Blocking + Nested Idle-Aware Shared-Pack/Slab Schur)
// ============================================================================

const PANEL_NB_F32: usize = 64;
const TWO_LEVEL_MIN_M_F32: usize = 512;
const NB_INNER_F32: usize = 32;
/// Row band height for FP32 shadow outer-panel buffer `p_buf` (512 f32 = 2 KiB/col, multiple of 16).
const PBUF_BAND_ROWS_F32: usize = 512;
/// Padded column stride within each FP32 row band (+64B to kill 4 KiB aliasing).
const PBUF_BAND_LD_F32: usize = PBUF_BAND_ROWS_F32 + 16;

const PARALLEL_M_THRESHOLD_F32: usize = 256;
const PARALLEL_K_THRESHOLD_F32: usize = 24;
/// Maximum column slab width for nested equal-area triangular slabs (2x FP64's 192 -> 256).
const MAX_SLAB_WIDTH_F32: usize = 256;
/// Row chunk height inside each slab when `k > 128` so `C` tiles stay hot in L3 (2x FP64's 1024).
const L3_M_CHUNK_F32: usize = 2048;
const ROOK_MAX_STEPS_F32: usize = 16;

/// Outer panel width tuned for Zen 5's 96 MiB 3D V-Cache & 1 MiB L2 with 4-byte `f32`.
/// With 4-byte `f32`, `512` columns has the exact byte footprint of `256` FP64 columns and
/// matches `KC_MAX_F32 = 512` (single `pc` pass per outer Schur flush, 8x fewer `C` sweeps than 64!).
#[inline]
fn resolve_nb_outer_f32(front_size: usize) -> usize {
    if front_size < TWO_LEVEL_MIN_M_F32 {
        PANEL_NB_F32
    } else if front_size >= 4096 {
        512
    } else if front_size >= 2048 {
        384
    } else {
        256
    }
}

struct FrontFactorResultF32 {
    nelim: usize,
    local_perm: Vec<usize>,
    d_diag: Vec<f32>,
    d_sub: Vec<f32>,
    pivot_type: Vec<i8>,
    num_static_reg: usize,
}

fn swap_sym_lower_f32(front: &mut [f32], ld: usize, i: usize, j: usize) {
    if i == j {
        return;
    }
    let (a, b) = if i < j { (i, j) } else { (j, i) };
    for c in 0..a {
        let base = c * ld;
        front.swap(base + a, base + b);
    }
    front.swap(a * ld + a, b * ld + b);
    let col_a = a * ld;
    for k in (a + 1)..b {
        front.swap(col_a + k, k * ld + b);
    }
    let tail_start = b + 1;
    if tail_start < ld {
        let (left, right) = front.split_at_mut(b * ld);
        let col_a_tail = &mut left[col_a + tail_start..col_a + ld];
        let col_b_tail = &mut right[tail_start..ld];
        col_a_tail.swap_with_slice(col_b_tail);
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn swap_sym_lower_and_w_f32(
    front: &mut [f32],
    w_buf: &mut [f32],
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
    swap_sym_lower_f32(front, ld, i, j);
    for col in 0..panel_len {
        let base = col * w_ld;
        w_buf.swap(base + i, base + j);
    }
    local_perm.swap(i, j);
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn compute_updated_col_f32(
    front: &[f32],
    w_buf: &[f32],
    ld: usize,
    w_ld: usize,
    p0: usize,
    k: usize,
    c: usize,
    out: &mut [f32],
    is_avx512: bool,
) {
    for r in k..c {
        out[r] = front[r * ld + c];
    }
    out[c..ld].copy_from_slice(&front[c * ld + c..c * ld + ld]);

    let panel_len = k - p0;
    if panel_len == 0 {
        return;
    }
    let len = ld - k;
    let out_ptr = unsafe { out.as_mut_ptr().add(k) };
    let mut ptrs: [*const f32; 64] = [std::ptr::null(); 64];
    let mut alphas: [f32; 64] = [0.0; 64];
    let mut cnt = 0usize;

    for j in 0..panel_len {
        let w_cj = w_buf[j * w_ld + c];
        if w_cj != 0.0 {
            ptrs[cnt] = unsafe { front.as_ptr().add((p0 + j) * ld + k) };
            alphas[cnt] = w_cj;
            cnt += 1;
            if cnt == 64 {
                unsafe {
                    multi_axpy_sub_f32(out_ptr, len, &ptrs[..cnt], &alphas[..cnt], is_avx512);
                }
                cnt = 0;
            }
        }
    }
    if cnt > 0 {
        unsafe {
            multi_axpy_sub_f32(out_ptr, len, &ptrs[..cnt], &alphas[..cnt], is_avx512);
        }
    }
}

#[inline]
fn max_abs_excluding_f32(col: &[f32], k: usize, ld: usize, excl: usize) -> f32 {
    let m1 = if excl > k {
        max_abs_slice_f32(&col[k..excl])
    } else {
        0.0
    };
    let m2 = if excl + 1 < ld {
        max_abs_slice_f32(&col[excl + 1..ld])
    } else {
        0.0
    };
    if m1 > m2 { m1 } else { m2 }
}

#[inline]
fn max_abs_excluding_two_f32(col: &[f32], k: usize, ld: usize, excl1: usize, excl2: usize) -> f32 {
    let (lo, hi) = if excl1 < excl2 {
        (excl1, excl2)
    } else {
        (excl2, excl1)
    };
    let mut m = if lo > k {
        max_abs_slice_f32(&col[k..lo])
    } else {
        0.0
    };
    if hi > lo + 1 {
        let v = max_abs_slice_f32(&col[lo + 1..hi]);
        if v > m {
            m = v;
        }
    }
    if hi + 1 < ld {
        let v = max_abs_slice_f32(&col[hi + 1..ld]);
        if v > m {
            m = v;
        }
    }
    m
}

#[inline]
fn argmax_in_range_excl_f32(
    col: &[f32],
    k: usize,
    active_end: usize,
    excl: usize,
) -> Option<(usize, f32)> {
    let mut best_idx = None;
    let mut best_val = -1.0f32;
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

#[inline]
fn passes_1x1_threshold_f32(a_kk: f32, max_col: f32, u: f32, small_pivot_tol: f32) -> bool {
    let abs_d = a_kk.abs();
    abs_d.is_finite()
        && max_col.is_finite()
        && abs_d > small_pivot_tol
        && (max_col == 0.0 || abs_d >= u * max_col)
}

#[derive(Clone, Copy, Debug)]
struct Scaled2x2F32 {
    d11: f32,
    d21: f32,
    d22: f32,
    inv_s: f64,
    d_s11: f64,
    d_s21: f64,
    d_s22: f64,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_2x2_pivot_f32(
    col_p: &[f32],
    col_q: &[f32],
    k: usize,
    ld: usize,
    p: usize,
    q: usize,
    u: f32,
    small_pivot_tol: f32,
    check_threshold: bool,
    verify_aposteriori: bool,
) -> Option<Scaled2x2F32> {
    let d11 = col_p[p];
    let d21 = 0.5 * (col_p[q] + col_q[p]);
    let d22 = col_q[q];

    if !d11.is_finite() || !d21.is_finite() || !d22.is_finite() {
        return None;
    }

    let d11_64 = d11 as f64;
    let d21_64 = d21 as f64;
    let d22_64 = d22 as f64;

    let scale = d11_64.abs().max(d21_64.abs()).max(d22_64.abs());
    if scale == 0.0 || !scale.is_finite() {
        return None;
    }

    let inv_s = 1.0 / scale;
    let s11 = d11_64 * inv_s;
    let s21 = d21_64 * inv_s;
    let s22 = d22_64 * inv_s;
    let s_det = s11 * s22 - s21 * s21;
    let abs_s_det = s_det.abs();

    if abs_s_det == 0.0 || !abs_s_det.is_finite() {
        return None;
    }
    if scale * abs_s_det.sqrt() <= small_pivot_tol as f64 {
        return None;
    }

    // FP32 cancellation guard.
    let cancel_ref = (s11 * s22).abs().min(s21 * s21);
    if abs_s_det <= 1e-6 * cancel_ref {
        return None;
    }

    let d_s11 = s11 / s_det;
    let d_s21 = s21 / s_det;
    let d_s22 = s22 / s_det;
    if !d_s11.is_finite() || !d_s21.is_finite() || !d_s22.is_finite() {
        return None;
    }

    if check_threshold {
        let gamma_p = max_abs_excluding_two_f32(col_p, k, ld, p, q) as f64;
        let gamma_q = max_abs_excluding_two_f32(col_q, k, ld, p, q) as f64;
        if !gamma_p.is_finite() || !gamma_q.is_finite() {
            return None;
        }

        let u64 = u as f64;
        let rhs = scale * abs_s_det;
        let lhs1 = u64 * (s22.abs() * gamma_p + s21.abs() * gamma_q);
        let lhs2 = u64 * (s21.abs() * gamma_p + s11.abs() * gamma_q);
        if lhs1 > rhs || lhs2 > rhs {
            return None;
        }

        if verify_aposteriori {
            let max_l = (1.0 / u64) * (1.0 + 1e-5);
            for r in k..ld {
                if r == p || r == q {
                    continue;
                }
                let sw1 = (col_p[r] as f64) * inv_s;
                let sw2 = (col_q[r] as f64) * inv_s;
                let l1 = (d_s22 * sw1 - d_s21 * sw2) as f32;
                let l2 = (-d_s21 * sw1 + d_s11 * sw2) as f32;
                if !l1.is_finite()
                    || !l2.is_finite()
                    || (l1.abs() as f64) > max_l
                    || (l2.abs() as f64) > max_l
                {
                    return None;
                }
            }
        }
    }

    Some(Scaled2x2F32 {
        d11,
        d21,
        d22,
        inv_s,
        d_s11,
        d_s21,
        d_s22,
    })
}

#[inline]
#[allow(clippy::too_many_arguments)]
unsafe fn gemm_rect_l3_chunked_f32(
    kern: Fp32Microkernel,
    rm: usize,
    w: usize,
    k: usize,
    a_base: &[f32],
    lda: usize,
    b_base: &[f32],
    ldb: usize,
    c_base: *mut f32,
    ldc: usize,
) {
    if k <= 128 || rm <= L3_M_CHUNK_F32 {
        let rect_len = (w - 1) * ldc + rm;
        let c_rect = unsafe { std::slice::from_raw_parts_mut(c_base, rect_len) };
        gemm_nt_rect_sub_f32(kern, rm, w, k, a_base, lda, b_base, ldb, c_rect, ldc);
        return;
    }

    let mut i0 = 0usize;
    while i0 < rm {
        let im = (rm - i0).min(L3_M_CHUNK_F32);
        let rect_len = (w - 1) * ldc + im;
        let c_rect = unsafe { std::slice::from_raw_parts_mut(c_base.add(i0), rect_len) };
        gemm_nt_rect_sub_f32(kern, im, w, k, &a_base[i0..], lda, b_base, ldb, c_rect, ldc);
        i0 += im;
    }
}

/// Applies the trailing lower-triangular FP32 Schur complement update `C_lower -= A * B^T`:
/// - `TopLevel` (deferred roots): shared-pack 2D LPT AVX-512F parallel GEMM via `parallel_for`.
/// - `Nested` (non-root fronts inside `execute_dag`): dynamic `has_idle_workers()` check ->
///   shared-pack 2D LPT via `parallel_for_nested` for giant fronts (`m >= 1024 && k >= 64`) or
///   equal-area triangular column slabs (`SlabBoundsF32`) via `parallel_for_nested` for medium fronts.
#[allow(clippy::too_many_arguments)]
fn trailing_schur_update_f32(
    kern: Fp32Microkernel,
    m: usize,
    k: usize,
    a: &[f32],
    lda: usize,
    b: &[f32],
    ldb: usize,
    c: &mut [f32],
    ldc: usize,
    dispatch: Option<ParDispatchF32<'_>>,
) {
    if m == 0 || k == 0 {
        return;
    }

    if let Some(d) = dispatch.filter(|d| d.should_parallelize_schur(m, k)) {
        // Shared-pack 2D LPT parallel GEMM on TopLevel OR giant Nested fronts (packs A+B once!).
        #[cfg(target_arch = "x86_64")]
        if active_simd_level() == SimdLevel::Avx512 && (!d.is_nested() || (m >= 1024 && k >= 64)) {
            unsafe {
                gemm_f32_avx512::gemm_nt_lower_sub_par_f32_avx512(
                    kern,
                    m,
                    k,
                    a.as_ptr(),
                    lda,
                    b.as_ptr(),
                    ldb,
                    c.as_mut_ptr(),
                    ldc,
                    d,
                );
            }
            return;
        }

        // Equal-area triangular column-slab dispatch (for medium Nested fronts & non-AVX512).
        let slabs_mult = if m >= 3072 { 4 } else { 2 };
        let target_slabs = (d.num_threads() * slabs_mult).min(m / 48).clamp(2, 64);
        let bounds = SlabBoundsF32::compute(m, target_slabs);
        let num_tasks = bounds.len - 1;
        if num_tasks >= 2 {
            let c_ptr = SyncMutPtrF32(c.as_mut_ptr());
            d.parallel_for(num_tasks, |t| {
                let j0 = bounds.data[t];
                let j1 = bounds.data[t + 1];
                let mut s0 = j0;
                while s0 < j1 {
                    let s1 = (s0 + MAX_SLAB_WIDTH_F32).min(j1);
                    let w = s1 - s0;
                    // SAFETY: Distinct `t` owns strictly disjoint column ranges `[j0..j1)` in C.
                    unsafe {
                        let base = c_ptr.as_ptr();
                        let diag_len = (w - 1) * ldc + w;
                        let c_diag =
                            std::slice::from_raw_parts_mut(base.add(s0 * ldc + s0), diag_len);
                        gemm_nt_lower_sub_f32(
                            kern,
                            w,
                            k,
                            &a[s0..],
                            lda,
                            &b[s0..],
                            ldb,
                            c_diag,
                            ldc,
                        );
                        if s1 < m {
                            let rm = m - s1;
                            gemm_rect_l3_chunked_f32(
                                kern,
                                rm,
                                w,
                                k,
                                &a[s1..],
                                lda,
                                &b[s0..],
                                ldb,
                                base.add(s0 * ldc + s1),
                                ldc,
                            );
                        }
                    }
                    s0 = s1;
                }
            });
            return;
        }
    }

    if k > 128 && m > L3_M_CHUNK_F32 {
        let base = c.as_mut_ptr();
        let mut j0 = 0usize;
        while j0 < m {
            let j1 = (j0 + MAX_SLAB_WIDTH_F32).min(m);
            let w = j1 - j0;
            unsafe {
                let diag_len = (w - 1) * ldc + w;
                let c_diag = std::slice::from_raw_parts_mut(base.add(j0 * ldc + j0), diag_len);
                gemm_nt_lower_sub_f32(kern, w, k, &a[j0..], lda, &b[j0..], ldb, c_diag, ldc);
                if j1 < m {
                    let rm = m - j1;
                    gemm_rect_l3_chunked_f32(
                        kern,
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

    gemm_nt_lower_sub_f32(kern, m, k, a, lda, b, ldb, c, ldc);
}

struct FrontStateF32<'a> {
    kern: Fp32Microkernel,
    front: &'a mut [f32],
    ld: usize,
    w_ld: usize,
    is_avx512: bool,
    nb_outer: usize,
    nb_inner: usize,
    use_two_level: bool,
    num_bands: usize,
    band_stride: usize,
    local_perm: Vec<usize>,
    d_diag: Vec<f32>,
    d_sub: Vec<f32>,
    pivot_type: Vec<i8>,
    num_static_reg: usize,
    scratch: &'a mut FrontScratchF32,
    k: usize,
    p0: usize,
    s0: usize,
    p_end: usize,
    l_synced_to: usize,
}

impl<'a> FrontStateF32<'a> {
    fn new(
        kern: Fp32Microkernel,
        front: &'a mut [f32],
        scratch: &'a mut FrontScratchF32,
        ld: usize,
        n_elim_target: usize,
    ) -> Self {
        let nb_outer = resolve_nb_outer_f32(ld);
        let nb_inner = NB_INNER_F32;
        let use_two_level = ld >= TWO_LEVEL_MIN_M_F32 && n_elim_target > nb_inner;
        let w_ld = padded_ld_f32(ld);
        let num_bands = ld.div_ceil(PBUF_BAND_ROWS_F32);
        let band_stride = nb_outer * PBUF_BAND_LD_F32;
        let w_cols = n_elim_target.min(nb_outer) + 2;

        scratch.ensure_w(w_ld * w_cols);
        scratch.ensure_cols(ld);
        if use_two_level {
            scratch.ensure_two_level(w_ld * (nb_inner + 2), num_bands * band_stride);
        }

        let is_avx512 = active_simd_level() == SimdLevel::Avx512;

        Self {
            kern,
            front,
            ld,
            w_ld,
            is_avx512,
            nb_outer,
            nb_inner,
            use_two_level,
            num_bands,
            band_stride,
            local_perm: (0..ld).collect(),
            d_diag: Vec::with_capacity(n_elim_target),
            d_sub: Vec::with_capacity(n_elim_target),
            pivot_type: Vec::with_capacity(n_elim_target),
            num_static_reg: 0,
            scratch,
            k: 0,
            p0: 0,
            s0: 0,
            p_end: 0,
            l_synced_to: 0,
        }
    }

    // ---- Row-Banded 2-Level Outer/Inner Panel Management ----

    fn open_outer_panel(&mut self, active_end: usize, dispatch: Option<ParDispatchF32<'_>>) {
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
        let b_start = p0 / PBUF_BAND_ROWS_F32;
        let num_bands = self.num_bands;
        let band_stride = self.band_stride;
        self.p_end = p_end;

        let active_bands = num_bands - b_start;
        if let Some(d) =
            dispatch.filter(|d| active_bands >= 3 && w >= 16 && d.should_parallelize(ld - p0, 1024))
        {
            let p_ptr = SyncMutPtrF32(self.scratch.p_buf.as_mut_ptr());
            let front_ref: &[f32] = self.front;
            d.parallel_for(active_bands, |bi| {
                let b = b_start + bi;
                let g0 = (b * PBUF_BAND_ROWS_F32).max(p0);
                let g1 = ((b + 1) * PBUF_BAND_ROWS_F32).min(ld);
                let band_base = b * band_stride;
                let b_row0 = b * PBUF_BAND_ROWS_F32;

                for j in 0..w {
                    let c = p0 + j;
                    if c >= g1 {
                        break;
                    }
                    let r_start = g0.max(c);
                    let len = g1 - r_start;
                    let r_off = r_start - b_row0;
                    unsafe {
                        let dst = p_ptr.as_ptr().add(band_base + j * PBUF_BAND_LD_F32 + r_off);
                        let src = front_ref.as_ptr().add(c * ld + r_start);
                        std::ptr::copy_nonoverlapping(src, dst, len);
                    }
                }
            });
        } else {
            for b in b_start..num_bands {
                let g0 = (b * PBUF_BAND_ROWS_F32).max(p0);
                let g1 = ((b + 1) * PBUF_BAND_ROWS_F32).min(ld);
                let band_base = b * band_stride;
                let b_row0 = b * PBUF_BAND_ROWS_F32;

                for j in 0..w {
                    let c = p0 + j;
                    if c >= g1 {
                        break;
                    }
                    let r_start = g0.max(c);
                    let len = g1 - r_start;
                    let r_off = r_start - b_row0;
                    let dst_off = band_base + j * PBUF_BAND_LD_F32 + r_off;
                    self.scratch.p_buf[dst_off..dst_off + len]
                        .copy_from_slice(&self.front[c * ld + r_start..c * ld + g1]);
                }
            }
        }

        // Mirror the `w x w` diagonal block inside `p_buf`.
        for j in 1..w {
            let c_row = p0 + j;
            let b_c = c_row / PBUF_BAND_ROWS_F32;
            let r_c = c_row - b_c * PBUF_BAND_ROWS_F32;
            let src_band = b_c * band_stride;
            for r_rel in 0..j {
                let g_row = p0 + r_rel;
                let b_r = g_row / PBUF_BAND_ROWS_F32;
                let r_r = g_row - b_r * PBUF_BAND_ROWS_F32;
                let val = self.scratch.p_buf[src_band + r_rel * PBUF_BAND_LD_F32 + r_c];
                self.scratch.p_buf[b_r * band_stride + j * PBUF_BAND_LD_F32 + r_r] = val;
            }
        }
    }

    #[inline]
    fn sync_l_inner_to_front(&mut self, dispatch: Option<ParDispatchF32<'_>>) {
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

        if let Some(d) = dispatch.filter(|d| {
            n_cols >= 4 && ld - c_start >= 1024 && d.should_parallelize(ld - c_start, 1024)
        }) {
            let front_ptr = SyncMutPtrF32(self.front.as_mut_ptr());
            let l_ref: &[f32] = &self.scratch.l_inner;
            d.parallel_for(n_cols, |ci| {
                let c = c_start + ci;
                let li_off = (c - s0) * w_ld;
                let f_off = c * ld;
                let len = ld - c;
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

    fn flush_inner_panel(&mut self, dispatch: Option<ParDispatchF32<'_>>) {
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
            let kern = self.kern;
            let sync_start = self.l_synced_to;
            let b_start = k / PBUF_BAND_ROWS_F32;
            let num_bands = self.num_bands;
            let active_bands = num_bands - b_start;
            let band_stride = self.band_stride;
            let col_off = (k - p0) * PBUF_BAND_LD_F32;

            if sync_start < k {
                for c in sync_start..k {
                    let li_off = (c - s0) * w_ld;
                    let f_off = c * ld;
                    self.front[f_off + c..f_off + k]
                        .copy_from_slice(&self.scratch.l_inner[li_off + c..li_off + k]);
                }
            }

            let l_ref: &[f32] = &self.scratch.l_inner;
            let b_slice = &self.scratch.w_buf[(s0 - p0) * w_ld + k..];

            if let Some(d) = dispatch.filter(|d| {
                active_bands >= 3 && rem_rows >= 1024 && d.should_parallelize(rem_rows, 1024)
            }) {
                let p_ptr = SyncMutPtrF32(self.scratch.p_buf.as_mut_ptr());
                let f_ptr = SyncMutPtrF32(self.front.as_mut_ptr());
                d.parallel_for(active_bands, |bi| {
                    let b = b_start + bi;
                    let b_row0 = b * PBUF_BAND_ROWS_F32;
                    let g0 = b_row0.max(k);
                    let g1 = (b_row0 + PBUF_BAND_ROWS_F32).min(ld);
                    let bh = g1 - g0;
                    let r_off = g0 - b_row0;
                    let a_band = &l_ref[g0..];
                    unsafe {
                        let clen = (rem_cols - 1) * PBUF_BAND_LD_F32 + bh;
                        let c_band = std::slice::from_raw_parts_mut(
                            p_ptr.as_ptr().add(b * band_stride + col_off + r_off),
                            clen,
                        );
                        gemm_nt_rect_sub_f32(
                            kern,
                            bh,
                            rem_cols,
                            inner_len,
                            a_band,
                            w_ld,
                            b_slice,
                            w_ld,
                            c_band,
                            PBUF_BAND_LD_F32,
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
                    let b_row0 = b * PBUF_BAND_ROWS_F32;
                    let g0 = b_row0.max(k);
                    let g1 = (b_row0 + PBUF_BAND_ROWS_F32).min(ld);
                    let bh = g1 - g0;
                    let r_off = g0 - b_row0;
                    let a_band = &l_ref[g0..];
                    let start = b * band_stride + col_off + r_off;
                    let clen = (rem_cols - 1) * PBUF_BAND_LD_F32 + bh;
                    let c_band = &mut self.scratch.p_buf[start..start + clen];
                    gemm_nt_rect_sub_f32(
                        kern,
                        bh,
                        rem_cols,
                        inner_len,
                        a_band,
                        w_ld,
                        b_slice,
                        w_ld,
                        c_band,
                        PBUF_BAND_LD_F32,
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
            self.sync_l_inner_to_front(dispatch);
        }

        self.s0 = self.k;
    }

    #[inline]
    fn flush_panel(&mut self, dispatch: Option<ParDispatchF32<'_>>) {
        self.sync_l_inner_to_front(dispatch);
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
            let (left, right) = self.front.split_at_mut(k * ld);
            let a = &left[p0 * ld + k..];
            let b = &self.scratch.w_buf[k..];
            let c = &mut right[k..];
            trailing_schur_update_f32(self.kern, m, panel_len, a, ld, b, w_ld, c, ld, dispatch);
        }
        self.p0 = self.k;
        self.s0 = self.k;
        self.p_end = self.k;
        self.l_synced_to = self.k;
    }

    #[inline]
    fn gather_pbuf_col(&self, col_rel: usize, k: usize, out: &mut [f32]) {
        let ld = self.ld;
        let b_start = k / PBUF_BAND_ROWS_F32;
        let col_off = col_rel * PBUF_BAND_LD_F32;
        let p_buf = &self.scratch.p_buf;
        for b in b_start..self.num_bands {
            let b_row0 = b * PBUF_BAND_ROWS_F32;
            let g0 = b_row0.max(k);
            let g1 = (b_row0 + PBUF_BAND_ROWS_F32).min(ld);
            let r_off = g0 - b_row0;
            let src = b * self.band_stride + col_off + r_off;
            let len = g1 - g0;
            out[g0..g1].copy_from_slice(&p_buf[src..src + len]);
        }
    }

    #[inline]
    fn compute_updated_col_into(&self, c: usize, out: &mut [f32]) {
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let p0 = self.p0;
        if c < self.p_end {
            self.gather_pbuf_col(c - p0, k, out);
            let inner_len = k - self.s0;
            if inner_len > 0 {
                let len = ld - k;
                let base_w = self.s0 - p0;
                let mut ptrs: [*const f32; 64] = [std::ptr::null(); 64];
                let mut alphas: [f32; 64] = [0.0; 64];
                let mut cnt = 0usize;
                for j in 0..inner_len {
                    let w_cj = self.scratch.w_buf[(base_w + j) * w_ld + c];
                    if w_cj != 0.0 {
                        ptrs[cnt] = unsafe { self.scratch.l_inner.as_ptr().add(j * w_ld + k) };
                        alphas[cnt] = w_cj;
                        cnt += 1;
                    }
                }
                if cnt > 0 {
                    unsafe {
                        multi_axpy_sub_f32(
                            out.as_mut_ptr().add(k),
                            len,
                            &ptrs[..cnt],
                            &alphas[..cnt],
                            self.is_avx512,
                        );
                    }
                }
            }
        } else {
            compute_updated_col_f32(
                self.front,
                &self.scratch.w_buf,
                ld,
                w_ld,
                p0,
                k,
                c,
                out,
                self.is_avx512,
            );
        }
    }

    #[inline]
    fn compute_col_k(&mut self, c: usize) {
        if c >= self.p_end {
            self.sync_l_inner_to_front(None);
        }
        let mut tmp = std::mem::take(&mut self.scratch.col_k);
        self.compute_updated_col_into(c, &mut tmp);
        self.scratch.col_k = tmp;
    }

    #[inline]
    fn compute_col_r(&mut self, c: usize) {
        if c >= self.p_end {
            self.sync_l_inner_to_front(None);
        }
        let mut tmp = std::mem::take(&mut self.scratch.col_r);
        self.compute_updated_col_into(c, &mut tmp);
        self.scratch.col_r = tmp;
    }

    #[inline]
    fn compute_col_s(&mut self, c: usize) {
        if c >= self.p_end {
            self.sync_l_inner_to_front(None);
        }
        let mut tmp = std::mem::take(&mut self.scratch.col_s);
        self.compute_updated_col_into(c, &mut tmp);
        self.scratch.col_s = tmp;
    }

    #[inline]
    fn swap_pbuf_rows(&mut self, row_a: usize, row_b: usize, c_start: usize, c_end: usize) {
        let ba = row_a / PBUF_BAND_ROWS_F32;
        let ra = row_a - ba * PBUF_BAND_ROWS_F32;
        let bb = row_b / PBUF_BAND_ROWS_F32;
        let rb = row_b - bb * PBUF_BAND_ROWS_F32;
        let base_a = ba * self.band_stride + ra;
        let base_b = bb * self.band_stride + rb;
        for col in c_start..c_end {
            let co = col * PBUF_BAND_LD_F32;
            self.scratch.p_buf.swap(base_a + co, base_b + co);
        }
    }

    #[inline]
    fn swap_pbuf_cols(&mut self, col_a: usize, col_b: usize, row_start: usize) {
        debug_assert!(col_a < col_b);
        let ld = self.ld;
        let b_start = row_start / PBUF_BAND_ROWS_F32;
        let band_stride = self.band_stride;
        for b in b_start..self.num_bands {
            let b_row0 = b * PBUF_BAND_ROWS_F32;
            let g0 = b_row0.max(row_start);
            let g1 = (b_row0 + PBUF_BAND_ROWS_F32).min(ld);
            let r_off = g0 - b_row0;
            let len = g1 - g0;
            let band_base = b * band_stride;
            let off_a = band_base + col_a * PBUF_BAND_LD_F32 + r_off;
            let off_b = band_base + col_b * PBUF_BAND_LD_F32 + r_off;
            let (left, right) = self.scratch.p_buf.split_at_mut(off_b);
            left[off_a..off_a + len].swap_with_slice(&mut right[..len]);
        }
    }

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
        swap_sym_lower_and_w_f32(
            self.front,
            &mut self.scratch.w_buf,
            ld,
            w_ld,
            panel_len,
            &mut self.local_perm,
            pos,
            cand,
        );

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
    }

    /// Single-pass fused banded optimistic 1x1 step in two-level mode (`k < p_end`).
    /// Leaves `front[:, k]` untouched (`l_synced_to` deferred to `flush_inner_panel`), guaranteeing
    /// exact zero-cost rollback on failed columns (`Err(true)` with `col_k` already populated).
    fn try_optimistic_1x1_two_level(
        &mut self,
        strategy: PivotStrategy,
        u: f32,
        small_pivot_tol: f32,
        dispatch: Option<ParDispatchF32<'_>>,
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

        let b_k = k / PBUF_BAND_ROWS_F32;
        let r_k = k - b_k * PBUF_BAND_ROWS_F32;
        let mut a_kk =
            self.scratch.p_buf[b_k * self.band_stride + col_rel * PBUF_BAND_LD_F32 + r_k];

        let mut li_col_offs = [0usize; 64];
        let mut w_scalars = [0.0f32; 64];
        let mut active_len = 0usize;
        let base_w = s0 - p0;
        debug_assert!(inner_len <= 64);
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

        if !a_kk.is_finite() || a_kk.abs() <= small_pivot_tol {
            return Err(false);
        }
        let inv_d = 1.0f32 / a_kk;
        if !inv_d.is_finite() {
            return Err(false);
        }

        let m = ld - (k + 1);
        let max_l = if strategy == PivotStrategy::Aptp {
            (1.0f32 / u) * (1.0f32 + 1e-5f32)
        } else {
            1.0f32 / u
        };

        if m == 0 {
            self.scratch.w_buf[w_col_off + k] = 0.0;
            self.scratch.l_inner[li_col_off + k] = 1.0;
            self.d_diag.push(a_kk);
            self.d_sub.push(0.0);
            self.pivot_type.push(1);
            self.k += 1;
            return Ok(());
        }

        let b_start = (k + 1) / PBUF_BAND_ROWS_F32;
        let num_bands = self.num_bands;
        let active_bands = num_bands - b_start;
        let band_stride = self.band_stride;
        let col_off = col_rel * PBUF_BAND_LD_F32;
        let is_avx512 = self.is_avx512;

        let ok = if let Some(d) = dispatch.filter(|d| {
            active_bands >= 3
                && m >= 2048
                && m.saturating_mul(active_len + 4) >= 65_536
                && d.should_parallelize(m, 2048)
        }) {
            let all_ok = AtomicBool::new(true);
            let p_base = SyncConstPtrF32(self.scratch.p_buf.as_ptr());
            let li_base_c = SyncConstPtrF32(self.scratch.l_inner.as_ptr());
            let w_dst_base =
                SyncMutPtrF32(unsafe { self.scratch.w_buf.as_mut_ptr().add(w_col_off) });
            let l_dst_base =
                SyncMutPtrF32(unsafe { self.scratch.l_inner.as_mut_ptr().add(li_col_off) });
            let offs_ref = &li_col_offs[..active_len];
            let ws_ref = &w_scalars[..active_len];

            d.parallel_for(active_bands, |bi| {
                let b = b_start + bi;
                let b_row0 = b * PBUF_BAND_ROWS_F32;
                let g0 = b_row0.max(k + 1);
                let g1 = (b_row0 + PBUF_BAND_ROWS_F32).min(ld);
                let bh = g1 - g0;
                let r_off = g0 - b_row0;

                let mut l_ptrs: [*const f32; 64] = [std::ptr::null(); 64];
                for j in 0..active_len {
                    l_ptrs[j] = unsafe { li_base_c.as_ptr().add(offs_ref[j] + g0) };
                }

                let band_ok = unsafe {
                    fused_src_gemv_scale_check_f32(
                        p_base.as_ptr().add(b * band_stride + col_off + r_off),
                        w_dst_base.as_ptr().add(g0),
                        l_dst_base.as_ptr().add(g0),
                        bh,
                        &l_ptrs[..active_len],
                        ws_ref,
                        inv_d,
                        max_l,
                        is_avx512,
                    )
                };
                if !band_ok {
                    all_ok.store(false, Ordering::Relaxed);
                }
            });
            all_ok.load(Ordering::Relaxed)
        } else {
            let p_base = self.scratch.p_buf.as_ptr();
            let li_base = self.scratch.l_inner.as_ptr();
            let w_dst_base = unsafe { self.scratch.w_buf.as_mut_ptr().add(w_col_off) };
            let l_dst_base = unsafe { self.scratch.l_inner.as_mut_ptr().add(li_col_off) };
            let mut l_ptrs: [*const f32; 64] = [std::ptr::null(); 64];
            let mut all_ok = true;
            for b in b_start..num_bands {
                let b_row0 = b * PBUF_BAND_ROWS_F32;
                let g0 = b_row0.max(k + 1);
                let g1 = (b_row0 + PBUF_BAND_ROWS_F32).min(ld);
                let bh = g1 - g0;
                let r_off = g0 - b_row0;
                for j in 0..active_len {
                    l_ptrs[j] = unsafe { li_base.add(li_col_offs[j] + g0) };
                }
                let band_ok = unsafe {
                    fused_src_gemv_scale_check_f32(
                        p_base.add(b * band_stride + col_off + r_off),
                        w_dst_base.add(g0),
                        l_dst_base.add(g0),
                        bh,
                        &l_ptrs[..active_len],
                        &w_scalars[..active_len],
                        inv_d,
                        max_l,
                        is_avx512,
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
            self.d_diag.push(a_kk);
            self.d_sub.push(0.0);
            self.pivot_type.push(1);
            self.k += 1;
            return Ok(());
        }

        // Exact zero-cost rollback: w_buf[:, col_rel] holds the exact updated col_k[k+1..ld]!
        self.scratch.col_k[k] = a_kk;
        self.scratch.col_k[k + 1..ld]
            .copy_from_slice(&self.scratch.w_buf[w_col_off + k + 1..w_col_off + ld]);
        Err(true)
    }

    fn commit_1x1_from(&mut self, cand: usize, use_col_r: bool) {
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_col = k - self.p0;

        if cand != k {
            self.swap_for_commit(k, cand);
            if use_col_r {
                self.scratch.col_r.swap(k, cand);
            } else {
                self.scratch.col_k.swap(k, cand);
            }
        } else {
            self.sync_l_inner_to_front(None);
        }

        let col_buf: &[f32] = if use_col_r {
            &self.scratch.col_r
        } else {
            &self.scratch.col_k
        };

        let d = col_buf[k];
        self.d_diag.push(d);
        self.d_sub.push(0.0);
        self.pivot_type.push(1);

        let front_col_off = k * ld;
        let w_col_off = panel_col * w_ld;
        let in_two_level = self.p_end > self.p0;
        let li_col_off = if in_two_level {
            (k - self.s0) * w_ld
        } else {
            0
        };

        self.front[front_col_off + k] = 1.0;
        self.scratch.w_buf[w_col_off + k] = 0.0;
        if in_two_level {
            self.scratch.l_inner[li_col_off + k] = 1.0;
        }

        let inv_d = 1.0f32 / d;
        if inv_d.is_finite() {
            for r in (k + 1)..ld {
                let w = col_buf[r];
                let l = w * inv_d;
                self.scratch.w_buf[w_col_off + r] = w;
                self.front[front_col_off + r] = l;
                if in_two_level {
                    self.scratch.l_inner[li_col_off + r] = l;
                }
            }
        } else {
            for r in (k + 1)..ld {
                let w = col_buf[r];
                let l = w / d;
                self.scratch.w_buf[w_col_off + r] = w;
                self.front[front_col_off + r] = l;
                if in_two_level {
                    self.scratch.l_inner[li_col_off + r] = l;
                }
            }
        }
        self.k += 1;
        self.l_synced_to = self.k;
    }

    fn commit_2x2_kr(&mut self, p: usize, mut q: usize, blk: Scaled2x2F32) {
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_col = k - self.p0;

        if p != k {
            self.swap_for_commit(k, p);
            self.scratch.col_k.swap(k, p);
            self.scratch.col_r.swap(k, p);
            if q == k {
                q = p;
            }
        } else {
            self.sync_l_inner_to_front(None);
        }

        if q != k + 1 {
            self.swap_for_commit(k + 1, q);
            self.scratch.col_k.swap(k + 1, q);
            self.scratch.col_r.swap(k + 1, q);
        }

        self.d_diag.push(blk.d11);
        self.d_diag.push(blk.d22);
        self.d_sub.push(blk.d21);
        self.d_sub.push(0.0);
        self.pivot_type.push(2);
        self.pivot_type.push(-2);

        let f0 = k * ld;
        let f1 = (k + 1) * ld;
        let w0 = panel_col * w_ld;
        let w1 = (panel_col + 1) * w_ld;
        let in_two_level = self.p_end > self.p0;
        let li0 = if in_two_level {
            (k - self.s0) * w_ld
        } else {
            0
        };
        let li1 = if in_two_level {
            (k + 1 - self.s0) * w_ld
        } else {
            0
        };

        self.front[f0 + k] = 1.0;
        self.front[f0 + k + 1] = 0.0;
        self.front[f1 + k + 1] = 1.0;
        self.scratch.w_buf[w0 + k] = 0.0;
        self.scratch.w_buf[w0 + k + 1] = 0.0;
        self.scratch.w_buf[w1 + k] = 0.0;
        self.scratch.w_buf[w1 + k + 1] = 0.0;
        if in_two_level {
            self.scratch.l_inner[li0 + k] = 1.0;
            self.scratch.l_inner[li0 + k + 1] = 0.0;
            self.scratch.l_inner[li1 + k + 1] = 1.0;
        }

        let inv_s = blk.inv_s;
        let d_s11 = blk.d_s11;
        let d_s21 = blk.d_s21;
        let d_s22 = blk.d_s22;

        for r in (k + 2)..ld {
            let v1 = self.scratch.col_k[r];
            let v2 = self.scratch.col_r[r];
            self.scratch.w_buf[w0 + r] = v1;
            self.scratch.w_buf[w1 + r] = v2;
            let sw1 = (v1 as f64) * inv_s;
            let sw2 = (v2 as f64) * inv_s;
            let l1 = (d_s22 * sw1 - d_s21 * sw2) as f32;
            let l2 = (-d_s21 * sw1 + d_s11 * sw2) as f32;
            self.front[f0 + r] = l1;
            self.front[f1 + r] = l2;
            if in_two_level {
                self.scratch.l_inner[li0 + r] = l1;
                self.scratch.l_inner[li1 + r] = l2;
            }
        }

        self.k += 2;
        self.l_synced_to = self.k;
    }

    fn commit_zero_pivot(&mut self) {
        self.sync_l_inner_to_front(None);
        let k = self.k;
        let ld = self.ld;
        let w_ld = self.w_ld;
        let panel_col = k - self.p0;

        self.d_diag.push(0.0);
        self.d_sub.push(0.0);
        self.pivot_type.push(0);

        let f0 = k * ld;
        let w0 = panel_col * w_ld;
        self.front[f0 + k] = 1.0;
        self.scratch.w_buf[w0 + k] = 0.0;
        for r in (k + 1)..ld {
            self.front[f0 + r] = 0.0;
            self.scratch.w_buf[w0 + r] = 0.0;
        }
        self.k += 1;
        self.l_synced_to = self.k;
    }

    /// Delays column `self.k` to `active_end - 1` while preserving the 2-level shadow `p_buf`
    /// invariant without forcing an expensive early outer panel flush.
    #[inline]
    fn delay_current(&mut self, active_end: &mut usize) {
        let target = *active_end - 1;
        if self.k == target {
            *active_end -= 1;
            if self.p_end > *active_end {
                self.p_end = *active_end;
            }
            return;
        }

        if self.p_end > self.p0 && self.k < self.p_end {
            if target < self.p_end {
                // Both inside active outer panel: swap normally and shrink p_end if needed.
                self.swap_for_commit(self.k, target);
                self.p_end = target;
            } else {
                // Move delayed column `k` to last column of `p_buf` (`last = p_end - 1`),
                // drop `last` from `p_buf` (`p_end -= 1`), then swap `last` with `target`.
                let last = self.p_end - 1;
                if self.k < last {
                    self.swap_for_commit(self.k, last);
                } else {
                    self.sync_l_inner_to_front(None);
                }
                self.p_end = last;
                // Now `last >= self.p_end` and `target >= self.p_end`.
                let ld = self.ld;
                let w_ld = self.w_ld;
                let panel_len = self.k - self.p0;
                swap_sym_lower_and_w_f32(
                    self.front,
                    &mut self.scratch.w_buf,
                    ld,
                    w_ld,
                    panel_len,
                    &mut self.local_perm,
                    last,
                    target,
                );
                let inner_len = self.k - self.s0;
                for col in 0..inner_len {
                    let base = col * w_ld;
                    self.scratch.l_inner.swap(base + last, base + target);
                }
                if self.k < self.p_end {
                    let c_start = self.k - self.p0;
                    let c_end = self.p_end - self.p0;
                    self.swap_pbuf_rows(last, target, c_start, c_end);
                }
            }
        } else {
            self.swap_for_commit(self.k, target);
        }
        *active_end -= 1;
    }

    fn run_threshold_passes(
        &mut self,
        n_elim_target: usize,
        strategy: PivotStrategy,
        u: f32,
        small_pivot_tol: f32,
        dispatch: Option<ParDispatchF32<'_>>,
    ) {
        let ld = self.ld;

        loop {
            let pass_start_k = self.k;
            let mut active_end = n_elim_target;

            while self.k < active_end {
                if self.use_two_level {
                    if self.p_end > self.p0 {
                        if self.k >= self.p_end || self.k - self.p0 >= self.nb_outer {
                            self.flush_panel(dispatch);
                        } else if self.k - self.s0 >= self.nb_inner {
                            self.flush_inner_panel(dispatch);
                        }
                    } else if self.k - self.p0 >= PANEL_NB_F32 {
                        self.flush_panel(dispatch);
                    }
                    if self.k == self.p0 && self.p_end == self.p0 {
                        self.open_outer_panel(active_end, dispatch);
                    }
                } else if self.k - self.p0 >= PANEL_NB_F32 {
                    self.flush_panel(dispatch);
                }

                // Fast path: fused single-pass optimistic 1x1 step in 2-level mode!
                let mut col_k_ready = false;
                if self.p_end > self.p0 && self.k < self.p_end {
                    match self.try_optimistic_1x1_two_level(strategy, u, small_pivot_tol, dispatch)
                    {
                        Ok(()) => continue,
                        Err(ready) => col_k_ready = ready,
                    }
                }

                let k = self.k;
                if !col_k_ready {
                    self.compute_col_k(k);
                    let a_kk = self.scratch.col_k[k];
                    let max_col = max_abs_excluding_f32(&self.scratch.col_k, k, ld, k);

                    if passes_1x1_threshold_f32(a_kk, max_col, u, small_pivot_tol) {
                        if strategy == PivotStrategy::Aptp {
                            let inv_d = 1.0f32 / a_kk;
                            let max_l = (1.0f32 / u) * (1.0f32 + 1e-5f32);
                            let ok = if inv_d.is_finite() {
                                ((k + 1)..ld).all(|r| {
                                    let v = self.scratch.col_k[r] * inv_d;
                                    v.is_finite() && v.abs() <= max_l
                                })
                            } else {
                                ((k + 1)..ld).all(|r| {
                                    let v = self.scratch.col_k[r] / a_kk;
                                    v.is_finite() && v.abs() <= max_l
                                })
                            };
                            if ok {
                                self.commit_1x1_from(k, false);
                                continue;
                            }
                        } else {
                            self.commit_1x1_from(k, false);
                            continue;
                        }
                    }
                }

                if k + 1 >= active_end {
                    self.delay_current(&mut active_end);
                    continue;
                }

                match strategy {
                    PivotStrategy::BunchKaufman => {
                        if !self.try_bunch_kaufman_step(active_end, u, small_pivot_tol) {
                            self.delay_current(&mut active_end);
                        }
                    }
                    PivotStrategy::Rook => {
                        if !self.try_rook_step(active_end, u, small_pivot_tol) {
                            self.delay_current(&mut active_end);
                        }
                    }
                    PivotStrategy::Aptp => {
                        if !self.try_aptp_step(active_end, u, small_pivot_tol) {
                            self.delay_current(&mut active_end);
                        }
                    }
                }
            }

            self.flush_panel(dispatch);

            if self.k >= n_elim_target || self.k == pass_start_k {
                break;
            }
        }
    }

    fn try_bunch_kaufman_step(&mut self, active_end: usize, u: f32, small_pivot_tol: f32) -> bool {
        let k = self.k;
        let ld = self.ld;
        let Some((r, off_kr)) = argmax_in_range_excl_f32(&self.scratch.col_k, k, active_end, k)
        else {
            return false;
        };
        if off_kr <= small_pivot_tol {
            return false;
        }
        self.compute_col_r(r);
        let a_rr = self.scratch.col_r[r];
        let max_r = max_abs_excluding_f32(&self.scratch.col_r, k, ld, r);
        if passes_1x1_threshold_f32(a_rr, max_r, u, small_pivot_tol) {
            self.commit_1x1_from(r, true);
            return true;
        }
        if let Some(blk) = evaluate_2x2_pivot_f32(
            &self.scratch.col_k,
            &self.scratch.col_r,
            k,
            ld,
            k,
            r,
            u,
            small_pivot_tol,
            true,
            false,
        ) {
            self.commit_2x2_kr(k, r, blk);
            return true;
        }
        false
    }

    fn try_rook_step(&mut self, active_end: usize, u: f32, small_pivot_tol: f32) -> bool {
        let k = self.k;
        let ld = self.ld;
        let mut i = k;
        let max_steps = (active_end - k).min(ROOK_MAX_STEPS_F32);

        for _ in 0..max_steps {
            let Some((r, off_ir)) = argmax_in_range_excl_f32(&self.scratch.col_k, k, active_end, i)
            else {
                return false;
            };
            if off_ir <= small_pivot_tol {
                return false;
            }
            self.compute_col_r(r);
            let a_rr = self.scratch.col_r[r];
            let max_r = max_abs_excluding_f32(&self.scratch.col_r, k, ld, r);
            if passes_1x1_threshold_f32(a_rr, max_r, u, small_pivot_tol) {
                self.commit_1x1_from(r, true);
                return true;
            }
            if let Some(blk) = evaluate_2x2_pivot_f32(
                &self.scratch.col_k,
                &self.scratch.col_r,
                k,
                ld,
                i,
                r,
                u,
                small_pivot_tol,
                true,
                false,
            ) {
                self.commit_2x2_kr(i, r, blk);
                return true;
            }
            if off_ir < max_r {
                std::mem::swap(&mut self.scratch.col_k, &mut self.scratch.col_r);
                i = r;
            } else {
                break;
            }
        }
        false
    }

    fn try_aptp_step(&mut self, active_end: usize, u: f32, small_pivot_tol: f32) -> bool {
        let k = self.k;
        let ld = self.ld;
        let Some((r, off_kr)) = argmax_in_range_excl_f32(&self.scratch.col_k, k, active_end, k)
        else {
            return false;
        };
        if off_kr <= small_pivot_tol {
            return false;
        }
        self.compute_col_r(r);
        if let Some(blk) = evaluate_2x2_pivot_f32(
            &self.scratch.col_k,
            &self.scratch.col_r,
            k,
            ld,
            k,
            r,
            u,
            small_pivot_tol,
            true,
            true,
        ) {
            self.commit_2x2_kr(k, r, blk);
            return true;
        }
        let a_rr = self.scratch.col_r[r];
        let max_r = max_abs_excluding_f32(&self.scratch.col_r, k, ld, r);
        if passes_1x1_threshold_f32(a_rr, max_r, u, small_pivot_tol) {
            self.commit_1x1_from(r, true);
            return true;
        }
        if let Some((s, off_rs)) = argmax_in_range_excl_f32(&self.scratch.col_r, k, active_end, r)
            && s != k
            && off_rs > off_kr
            && off_rs > small_pivot_tol
        {
            self.compute_col_s(s);
            let a_ss = self.scratch.col_s[s];
            let max_s = max_abs_excluding_f32(&self.scratch.col_s, k, ld, s);
            if passes_1x1_threshold_f32(a_ss, max_s, u, small_pivot_tol) {
                std::mem::swap(&mut self.scratch.col_r, &mut self.scratch.col_s);
                self.commit_1x1_from(s, true);
                return true;
            }
            if let Some(blk) = evaluate_2x2_pivot_f32(
                &self.scratch.col_r,
                &self.scratch.col_s,
                k,
                ld,
                r,
                s,
                u,
                small_pivot_tol,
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

    fn finish_root_remaining(
        &mut self,
        n_elim_target: usize,
        strategy: PivotStrategy,
        u: f32,
        small_pivot_tol: f32,
        static_reg: f32,
        dispatch: Option<ParDispatchF32<'_>>,
    ) {
        let u_loose = (u * 1e-3f32).max(1e-6f32).min(u);
        self.run_threshold_passes(n_elim_target, strategy, u_loose, small_pivot_tol, dispatch);

        let ld = self.ld;
        while self.k < n_elim_target {
            self.flush_panel(dispatch);
            let k = self.k;

            let mut best_diag_idx = k;
            let mut best_diag = -1.0f32;
            for i in k..n_elim_target {
                let v = self.front[i * ld + i].abs();
                if v.is_finite() && v > best_diag {
                    best_diag = v;
                    best_diag_idx = i;
                }
            }

            let mut best_p = k;
            let mut best_q = k;
            let mut best_off = -1.0f32;
            for p in k..n_elim_target {
                let col_off = p * ld;
                for q in (p + 1)..n_elim_target {
                    let v = self.front[col_off + q].abs();
                    if v.is_finite() && v > best_off {
                        best_off = v;
                        best_p = p;
                        best_q = q;
                    }
                }
            }

            if best_diag > small_pivot_tol && best_diag >= best_off {
                self.compute_col_k(best_diag_idx);
                self.commit_1x1_from(best_diag_idx, false);
                self.flush_panel(dispatch);
                continue;
            }

            if best_off > small_pivot_tol {
                self.compute_col_k(best_p);
                self.compute_col_r(best_q);
                if let Some(blk) = evaluate_2x2_pivot_f32(
                    &self.scratch.col_k,
                    &self.scratch.col_r,
                    k,
                    ld,
                    best_p,
                    best_q,
                    u_loose,
                    small_pivot_tol,
                    false,
                    false,
                ) {
                    self.commit_2x2_kr(best_p, best_q, blk);
                    self.flush_panel(dispatch);
                    continue;
                }
                if best_diag > small_pivot_tol {
                    self.compute_col_k(best_diag_idx);
                    self.commit_1x1_from(best_diag_idx, false);
                    self.flush_panel(dispatch);
                    continue;
                }
            }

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
                self.flush_panel(dispatch);
            } else {
                self.commit_zero_pivot();
                self.p0 = self.k;
                self.s0 = self.k;
                self.p_end = self.k;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn factor_front_partial_f32(
    kern: Fp32Microkernel,
    front: &mut [f32],
    front_size: usize,
    n_elim_target: usize,
    is_root: bool,
    strategy: PivotStrategy,
    u: f32,
    small_pivot_tol: f32,
    static_reg: f32,
    dispatch: Option<ParDispatchF32<'_>>,
) -> FrontFactorResultF32 {
    let n_elim_target = n_elim_target.min(front_size);
    if front_size == 0 || n_elim_target == 0 {
        return FrontFactorResultF32 {
            nelim: 0,
            local_perm: (0..front_size).collect(),
            d_diag: Vec::new(),
            d_sub: Vec::new(),
            pivot_type: Vec::new(),
            num_static_reg: 0,
        };
    }

    let u = if u.is_finite() {
        u.clamp(1e-6, 0.5)
    } else {
        DEFAULT_FP32_PIVOT_THRESHOLD as f32
    };
    let small_pivot_tol = if small_pivot_tol.is_finite() {
        small_pivot_tol.max(0.0)
    } else {
        1e-15
    };
    let static_reg = if static_reg.is_finite() {
        static_reg.max(0.0)
    } else {
        0.0
    };

    TLS_SCRATCH_F32.with(|cell| {
        let mut scratch = cell.borrow_mut();
        let res = {
            let mut st = FrontStateF32::new(kern, front, &mut scratch, front_size, n_elim_target);
            st.run_threshold_passes(n_elim_target, strategy, u, small_pivot_tol, dispatch);
            if is_root && st.k < n_elim_target {
                st.finish_root_remaining(
                    n_elim_target,
                    strategy,
                    u,
                    small_pivot_tol,
                    static_reg,
                    dispatch,
                );
            }
            st.flush_panel(dispatch);

            FrontFactorResultF32 {
                nelim: st.k,
                local_perm: st.local_perm,
                d_diag: st.d_diag,
                d_sub: st.d_sub,
                pivot_type: st.pivot_type,
                num_static_reg: st.num_static_reg,
            }
        };
        scratch.trim_large();
        res
    })
}

// ============================================================================
// 3. Parallel Multifrontal FP32 Factorization & Parallel Frontal Memory Ops
// ============================================================================

enum ChildHandoffF32 {
    Packed {
        row_idx: Vec<usize>,
        data: Vec<f32>,
        size: usize,
        num_delayed: usize,
        update_order_preserved: bool,
    },
    DirectDense {
        buf: Vec<f32>,
        ld: usize,
        nelim: usize,
        size: usize,
    },
}

#[derive(Clone, Copy, Debug)]
struct LocalFrontStatsF32 {
    nnz_l: usize,
    front_size: usize,
    nelim: usize,
    num_2x2_pivots: usize,
    num_delayed_pivots: usize,
    num_zero_pivots: usize,
    num_static_reg: usize,
    inertia: Inertia,
    min_abs_pivot: f64,
    max_abs_pivot: f64,
    has_non_finite: bool,
}

impl Default for LocalFrontStatsF32 {
    fn default() -> Self {
        Self {
            nnz_l: 0,
            front_size: 0,
            nelim: 0,
            num_2x2_pivots: 0,
            num_delayed_pivots: 0,
            num_zero_pivots: 0,
            num_static_reg: 0,
            inertia: Inertia::default(),
            min_abs_pivot: f64::INFINITY,
            max_abs_pivot: 0.0,
            has_non_finite: false,
        }
    }
}

struct AbortGuardF32 {
    aborted: AtomicBool,
    first_error: Mutex<Option<SolverError>>,
}

impl AbortGuardF32 {
    fn new() -> Self {
        Self {
            aborted: AtomicBool::new(false),
            first_error: Mutex::new(None),
        }
    }

    #[inline]
    fn is_aborted(&self) -> bool {
        self.aborted.load(Ordering::Acquire)
    }

    fn record_error(&self, err: SolverError) {
        self.aborted.store(true, Ordering::Release);
        let mut slot = self.first_error.lock().unwrap_or_else(|e| e.into_inner());
        if slot.is_none() {
            *slot = Some(err);
        }
    }

    fn take_error(&self) -> Option<SolverError> {
        self.first_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

const NT_ZERO_THRESHOLD_BYTES_F32: usize = 80 * 1024 * 1024;

fn zero_lower_triangle_par_f32(front: &mut [f32], m: usize, dispatch: Option<ParDispatchF32<'_>>) {
    if m == 0 {
        return;
    }
    if m <= 128 {
        front[..m * m].fill(0.0);
        return;
    }

    let lower_bytes = (m * (m + 1) / 2) * size_of::<f32>();
    let use_nt = lower_bytes > NT_ZERO_THRESHOLD_BYTES_F32;
    let is_avx512 = active_simd_level() == SimdLevel::Avx512;

    let run_range = |base: *mut f32, j0: usize, j1: usize| {
        #[cfg(target_arch = "x86_64")]
        if is_avx512 {
            unsafe {
                gemm_f32_avx512::zero_col_range_f32_avx512(base, m, j0, j1, use_nt);
            }
            return;
        }
        let _ = (use_nt, is_avx512);
        for j in j0..j1 {
            let len = m - j;
            unsafe {
                std::ptr::write_bytes(base.add(j * m + j), 0, len);
            }
        }
    };

    if let Some(d) = dispatch.filter(|d| d.should_parallelize(m, 512)) {
        let slabs = (d.num_threads() * 4).clamp(2, m.min(64));
        let bounds = SlabBoundsF32::compute(m, slabs);
        let bs = bounds.as_slice();
        let num_tasks = bs.len() - 1;
        let base = SyncMutPtrF32(front.as_mut_ptr());
        d.parallel_for(num_tasks, |t| {
            run_range(base.as_ptr(), bs[t], bs[t + 1]);
        });
    } else {
        run_range(front.as_mut_ptr(), 0, m);
    }
}

/// Run-length encodes a strictly increasing `rel_map` into contiguous `(src_start, dst_start, len)` runs.
fn build_contiguous_runs(rel_map: &[usize]) -> Vec<(usize, usize, usize)> {
    let n = rel_map.len();
    let mut runs = Vec::with_capacity(64);
    let mut i = 0usize;
    while i < n {
        let s0 = i;
        let d0 = rel_map[i];
        let mut len = 1usize;
        while i + len < n && rel_map[i + len] == d0 + len {
            len += 1;
        }
        runs.push((s0, d0, len));
        i += len;
    }
    runs
}

/// Single-pass parallel compaction of a child's trailing dense submatrix `[nelim..ld, nelim..ld]`
/// directly into an exact-match parent front (skips `pack_cb`, `zero_lower_triangle`, and `extend_add`).
fn direct_compact_lower_par_f32(
    child: &[f32],
    child_ld: usize,
    child_nelim: usize,
    dst: &mut [f32],
    cb_size: usize,
    dispatch: Option<ParDispatchF32<'_>>,
) {
    if cb_size == 0 {
        return;
    }
    let run_range = |dst_ptr: *mut f32, j0: usize, j1: usize| {
        for j in j0..j1 {
            let src_col = child_nelim + j;
            let len = cb_size - j;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    child.as_ptr().add(src_col * child_ld + src_col),
                    dst_ptr.add(j * cb_size + j),
                    len,
                );
            }
        }
    };

    if let Some(d) = dispatch.filter(|d| d.should_parallelize(cb_size, 512)) {
        let slabs = (d.num_threads() * 4).clamp(2, cb_size.min(64));
        let bounds = SlabBoundsF32::compute(cb_size, slabs);
        let bs = bounds.as_slice();
        let num_tasks = bs.len() - 1;
        let dst_ptr = SyncMutPtrF32(dst.as_mut_ptr());
        d.parallel_for(num_tasks, |t| {
            run_range(dst_ptr.as_ptr(), bs[t], bs[t + 1]);
        });
    } else {
        run_range(dst.as_mut_ptr(), 0, cb_size);
    }
}

/// Run-encoded AVX-512F parallel extend-add directly from an unpacked child dense trailing submatrix.
#[allow(clippy::too_many_arguments)]
fn extend_add_unpacked_fast_par_f32(
    front: &mut [f32],
    front_size: usize,
    child: &[f32],
    child_ld: usize,
    child_nelim: usize,
    cb_size: usize,
    rel_map: &[usize],
    dispatch: Option<ParDispatchF32<'_>>,
) {
    if cb_size == 0 {
        return;
    }
    let runs = build_contiguous_runs(rel_map);
    let is_avx512 = active_simd_level() == SimdLevel::Avx512;

    let run_range = |front_ptr: *mut f32, j0: usize, j1: usize| {
        #[cfg(target_arch = "x86_64")]
        if is_avx512 {
            unsafe {
                gemm_f32_avx512::extend_add_unpacked_range_avx512(
                    front_ptr,
                    front_size,
                    child.as_ptr(),
                    child_ld,
                    child_nelim,
                    rel_map,
                    &runs,
                    j0,
                    j1,
                );
            }
            return;
        }
        let _ = is_avx512;
        let mut r_cur = runs.partition_point(|&(s0, _, len)| s0 + len <= j0);
        for j in j0..j1 {
            while r_cur < runs.len() && runs[r_cur].0 + runs[r_cur].2 <= j {
                r_cur += 1;
            }
            let c_p = rel_map[j];
            let src_col = child_nelim + j;
            unsafe {
                let dst_col = front_ptr.add(c_p * front_size);
                let src_base = child.as_ptr().add(src_col * child_ld + child_nelim);
                let (s0, d0, len0) = runs[r_cur];
                let skip = j - s0;
                for i in 0..(len0 - skip) {
                    *dst_col.add(d0 + skip + i) += *src_base.add(j + i);
                }
                for &(rs, rd, rlen) in &runs[r_cur + 1..] {
                    for i in 0..rlen {
                        *dst_col.add(rd + i) += *src_base.add(rs + i);
                    }
                }
            }
        }
    };

    if let Some(d) = dispatch.filter(|d| d.should_parallelize(cb_size, 512)) {
        let slabs = (d.num_threads() * 4).clamp(2, cb_size.min(64));
        let bounds = SlabBoundsF32::compute(cb_size, slabs);
        let bs = bounds.as_slice();
        let num_tasks = bs.len() - 1;
        let front_ptr = SyncMutPtrF32(front.as_mut_ptr());
        d.parallel_for(num_tasks, |t| {
            run_range(front_ptr.as_ptr(), bs[t], bs[t + 1]);
        });
    } else {
        run_range(front.as_mut_ptr(), 0, cb_size);
    }
}

fn extend_add_fast_par_f32(
    front: &mut [f32],
    front_size: usize,
    cb_data: &[f32],
    cb_size: usize,
    rel_map: &[usize],
    dispatch: Option<ParDispatchF32<'_>>,
) {
    if cb_size == 0 {
        return;
    }
    if cb_size < 64 {
        extend_add_fast_f32(front, front_size, cb_data, cb_size, rel_map);
        return;
    }

    let runs = build_contiguous_runs(rel_map);
    let is_avx512 = active_simd_level() == SimdLevel::Avx512;

    let run_range = |front_ptr: *mut f32, j0: usize, j1: usize| {
        let off = packed_col_offset_f32(cb_size, j0);
        #[cfg(target_arch = "x86_64")]
        if is_avx512 {
            unsafe {
                gemm_f32_avx512::extend_add_packed_range_avx512(
                    front_ptr,
                    front_size,
                    cb_data.as_ptr(),
                    cb_size,
                    rel_map,
                    &runs,
                    j0,
                    j1,
                    off,
                );
            }
            return;
        }
        let _ = is_avx512;
        let mut r_cur = runs.partition_point(|&(s0, _, len)| s0 + len <= j0);
        let mut off = off;
        for j in j0..j1 {
            while r_cur < runs.len() && runs[r_cur].0 + runs[r_cur].2 <= j {
                r_cur += 1;
            }
            let c_p = rel_map[j];
            let len = cb_size - j;
            unsafe {
                let dst_col = front_ptr.add(c_p * front_size);
                let src_base = cb_data.as_ptr().add(off);
                let (s0, d0, len0) = runs[r_cur];
                let skip = j - s0;
                for i in 0..(len0 - skip) {
                    *dst_col.add(d0 + skip + i) += *src_base.add(i);
                }
                for &(rs, rd, rlen) in &runs[r_cur + 1..] {
                    for i in 0..rlen {
                        *dst_col.add(rd + i) += *src_base.add(rs - j + i);
                    }
                }
            }
            off += len;
        }
    };

    if let Some(d) = dispatch.filter(|d| d.should_parallelize(cb_size, 512)) {
        let slabs = (d.num_threads() * 4).clamp(2, cb_size.min(64));
        let bounds = SlabBoundsF32::compute(cb_size, slabs);
        let bs = bounds.as_slice();
        let num_tasks = bs.len() - 1;
        let front_ptr = SyncMutPtrF32(front.as_mut_ptr());
        d.parallel_for(num_tasks, |t| {
            run_range(front_ptr.as_ptr(), bs[t], bs[t + 1]);
        });
    } else {
        run_range(front.as_mut_ptr(), 0, cb_size);
    }
}

fn extract_l_panel_par_f32(
    front: &[f32],
    front_size: usize,
    nelim: usize,
    pivot_type: &[i8],
    dispatch: Option<ParDispatchF32<'_>>,
) -> Result<(Vec<f32>, bool), SolverError> {
    if nelim == 0 {
        return Ok((Vec::new(), false));
    }
    let total = front_size * nelim;
    // Allocate via `MaybeUninit<f32>` to avoid single-threaded OS page-fault pre-zeroing;
    // every single element `[0..total)` is explicitly written before converting to `Vec<f32>`.
    let mut raw: Vec<MaybeUninit<f32>> = Vec::new();
    raw.try_reserve_exact(total)
        .map_err(|_| SolverError::OutOfMemory("allocator OOM for FP32 l_panel".into()))?;
    unsafe { raw.set_len(total) };
    let raw_ptr = raw.as_mut_ptr() as *mut f32;

    let has_non_finite = if let Some(d) = dispatch
        .filter(|d| nelim >= 64 && total >= 262_144 && d.should_parallelize(front_size, 512))
    {
        let nt = d.num_threads();
        let n_chunks = (nt * 2).min(nelim / 16).max(2);
        let chunk = nelim.div_ceil(n_chunks);
        let l_ptr = SyncMutPtrF32(raw_ptr);
        let has_bad = AtomicBool::new(false);

        d.parallel_for(n_chunks, |ci| {
            let j0 = ci * chunk;
            let j1 = (j0 + chunk).min(nelim);
            let mut local_bad = false;
            for j in j0..j1 {
                let col_off = j * front_size;
                unsafe {
                    let dst_col = l_ptr.as_ptr().add(col_off);
                    if j > 0 {
                        std::ptr::write_bytes(dst_col, 0, j);
                    }
                    *dst_col.add(j) = 1.0;
                    let tail_len = front_size - (j + 1);
                    if tail_len > 0 {
                        std::ptr::copy_nonoverlapping(
                            front.as_ptr().add(col_off + j + 1),
                            dst_col.add(j + 1),
                            tail_len,
                        );
                    }
                    if pivot_type[j] == 2 && j + 1 < nelim {
                        *dst_col.add(j + 1) = 0.0;
                    }
                    if !local_bad {
                        let col_slice = std::slice::from_raw_parts(dst_col.add(j), front_size - j);
                        if !slice_all_finite_f32(col_slice) {
                            local_bad = true;
                        }
                    }
                }
            }
            if local_bad {
                has_bad.store(true, Ordering::Relaxed);
            }
        });
        has_bad.load(Ordering::Relaxed)
    } else {
        let mut local_bad = false;
        for j in 0..nelim {
            let col_off = j * front_size;
            unsafe {
                let dst_col = raw_ptr.add(col_off);
                if j > 0 {
                    std::ptr::write_bytes(dst_col, 0, j);
                }
                *dst_col.add(j) = 1.0;
                let tail_len = front_size - (j + 1);
                if tail_len > 0 {
                    std::ptr::copy_nonoverlapping(
                        front.as_ptr().add(col_off + j + 1),
                        dst_col.add(j + 1),
                        tail_len,
                    );
                }
                if pivot_type[j] == 2 && j + 1 < nelim {
                    *dst_col.add(j + 1) = 0.0;
                }
                if !local_bad {
                    let col_slice = std::slice::from_raw_parts(dst_col.add(j), front_size - j);
                    if !slice_all_finite_f32(col_slice) {
                        local_bad = true;
                    }
                }
            }
        }
        local_bad
    };

    // SAFETY: Every element in `0..total` (`0..j` zeroed, `j` = 1.0, `j+1..front_size` copied)
    // has been fully initialized, and `MaybeUninit<f32>` has identical layout to `f32`.
    let l_panel = unsafe {
        let cap = raw.capacity();
        let len = raw.len();
        let ptr = raw.as_mut_ptr() as *mut f32;
        std::mem::forget(raw);
        Vec::from_raw_parts(ptr, len, cap)
    };
    Ok((l_panel, has_non_finite))
}

fn pack_cb_par_f32(
    front: &[f32],
    front_size: usize,
    nelim: usize,
    cb_pool: &CbBufferPoolF32,
    dispatch: Option<ParDispatchF32<'_>>,
) -> Result<Vec<f32>, SolverError> {
    let cb_size = front_size - nelim;
    let packed_len = cb_size * (cb_size + 1) / 2;

    if let Some(mut cb_data) = cb_pool.acquire_uninit_or_reused(packed_len)? {
        if let Some(d) = dispatch.filter(|d| d.should_parallelize(cb_size, 512)) {
            let slabs = (d.num_threads() * 4).clamp(2, cb_size.min(64));
            let bounds = SlabBoundsF32::compute(cb_size, slabs);
            let bs = bounds.as_slice();
            let num_tasks = bs.len() - 1;
            let dst_ptr = SyncMutPtrF32(cb_data.as_mut_ptr());
            d.parallel_for(num_tasks, |t| {
                let j0 = bs[t];
                let j1 = bs[t + 1];
                let mut off = packed_col_offset_f32(cb_size, j0);
                for j in j0..j1 {
                    let col = nelim + j;
                    let col_off = col * front_size;
                    let len = cb_size - j;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            front.as_ptr().add(col_off + col),
                            dst_ptr.as_ptr().add(off),
                            len,
                        );
                    }
                    off += len;
                }
            });
        } else {
            let mut off = 0usize;
            for j in 0..cb_size {
                let col = nelim + j;
                let col_off = col * front_size;
                let len = cb_size - j;
                cb_data[off..off + len]
                    .copy_from_slice(&front[col_off + col..col_off + front_size]);
                off += len;
            }
        }
        return Ok(cb_data);
    }

    let mut raw: Vec<MaybeUninit<f32>> = Vec::new();
    raw.try_reserve_exact(packed_len).map_err(|_| {
        SolverError::OutOfMemory("allocator OOM for FP32 contribution block".into())
    })?;
    unsafe { raw.set_len(packed_len) };
    let raw_ptr = raw.as_mut_ptr() as *mut f32;

    if let Some(d) = dispatch.filter(|d| d.should_parallelize(cb_size, 512)) {
        let slabs = (d.num_threads() * 4).clamp(2, cb_size.min(64));
        let bounds = SlabBoundsF32::compute(cb_size, slabs);
        let bs = bounds.as_slice();
        let num_tasks = bs.len() - 1;
        let dst_ptr = SyncMutPtrF32(raw_ptr);
        d.parallel_for(num_tasks, |t| {
            let j0 = bs[t];
            let j1 = bs[t + 1];
            let mut off = packed_col_offset_f32(cb_size, j0);
            for j in j0..j1 {
                let col = nelim + j;
                let col_off = col * front_size;
                let len = cb_size - j;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        front.as_ptr().add(col_off + col),
                        dst_ptr.as_ptr().add(off),
                        len,
                    );
                }
                off += len;
            }
        });
    } else {
        let mut off = 0usize;
        for j in 0..cb_size {
            let col = nelim + j;
            let col_off = col * front_size;
            let len = cb_size - j;
            unsafe {
                std::ptr::copy_nonoverlapping(
                    front.as_ptr().add(col_off + col),
                    raw_ptr.add(off),
                    len,
                );
            }
            off += len;
        }
    }

    // SAFETY: Every element `0..packed_len` is initialized by the disjoint column copies above.
    let cb_data = unsafe {
        let cap = raw.capacity();
        let len = raw.len();
        let ptr = raw.as_mut_ptr() as *mut f32;
        std::mem::forget(raw);
        Vec::from_raw_parts(ptr, len, cap)
    };
    Ok(cb_data)
}

/// Opt-in AVX-512 FP32 multifrontal $L D L^T$ factorization using the `48x8` microkernel
/// and FP32-safe threshold `u_fp32 = opts.pivot_threshold.max(0.1)`.
///
/// Returns `Err(SolverError::NumericFailure(...))` if any entry overflows `f32`, produces a
/// non-finite factor value, or encounters a zero pivot — signalling `PrecisionMode::MixedFp32Auto`
/// to fall back to FP64 cleanly.
pub fn factor_multifrontal_f32(
    mat: &SymCscMatrix,
    sym: &SymbolicAnalysis,
    opts: &SolverOptions,
    pool: &DagThreadPool,
) -> Result<FactorFp32, SolverError> {
    factor_multifrontal_f32_with_kernel(
        Fp32Microkernel::K48x8,
        mat,
        sym,
        opts,
        pool,
        DEFAULT_MAX_FRONT_BYTES,
    )
}

/// Opt-in AVX-512 FP32 multifrontal $L D L^T$ factorization with explicit microkernel (`32x8`/`48x8`)
/// and per-front OOM budget.
pub fn factor_multifrontal_f32_with_kernel(
    kern: Fp32Microkernel,
    mat: &SymCscMatrix,
    sym: &SymbolicAnalysis,
    opts: &SolverOptions,
    pool: &DagThreadPool,
    max_front_bytes: usize,
) -> Result<FactorFp32, SolverError> {
    let t0 = Instant::now();
    let n = mat.n;
    if n != sym.n {
        return Err(SolverError::InvalidDimensions(format!(
            "matrix dimension {} does not match symbolic analysis dimension {}",
            n, sym.n
        )));
    }
    mat.validate()?;
    if mat.values.len() != sym.nnz_lower || mat.pattern_hash() != sym.pattern_hash {
        return Err(SolverError::PatternMismatch(format!(
            "matrix sparsity pattern mismatch (expected n={}, nnz_lower={}; got n={}, nnz_lower={})",
            sym.n,
            sym.nnz_lower,
            mat.n,
            mat.values.len()
        )));
    }

    if sym.deficiency.is_some()
        || (mat.values.contains(&0.)
            && crate::symbolic::structural::Deficiency::active(
                &mat.col_ptr,
                &mat.row_idx,
                |p| mat.values[p] != 0.,
                &mut Vec::new(),
            )
            .is_some())
    {
        return Err(SolverError::NumericFailure(
            "structurally singular pattern requires FP64 pivoting".into(),
        ));
    }
    let num_sn = sym.sn_parent.len();
    if n == 0 || num_sn == 0 {
        return Ok(FactorFp32 {
            analysis_id: sym.id,
            data: FactorDataFp32 {
                n,
                scale: vec![1.0; n],
                fronts: Vec::new(),
                stats: FactorStats {
                    n,
                    nnz_a: mat.values.len(),
                    symbolic_ms: sym.symbolic_ms,
                    factor_ms: t0.elapsed().as_secs_f64() * 1e3,
                    ..Default::default()
                },
                min_abs_pivot: f64::INFINITY,
                max_abs_pivot: 0.0,
            },
        });
    }

    for (idx, &v) in mat.values.iter().enumerate() {
        if !v.is_finite() {
            return Err(SolverError::NonFiniteInput(format!(
                "non-finite matrix value at index {idx}: {v}"
            )));
        }
    }

    let sym_max_bytes = sym
        .max_front_size
        .checked_mul(sym.max_front_size)
        .and_then(|e| e.checked_mul(size_of::<f32>()))
        .ok_or_else(|| SolverError::OutOfMemory("FP32 symbolic front size overflow".into()))?;
    if sym_max_bytes > max_front_bytes {
        return Err(SolverError::OutOfMemory(format!(
            "FP32 front memory budget exceeded: symbolic max front {} requires {:.2} MiB > limit {:.2} MiB",
            sym.max_front_size,
            (sym_max_bytes as f64) / (1024.0 * 1024.0),
            (max_front_bytes as f64) / (1024.0 * 1024.0),
        )));
    }

    // Mandatory parallel zero-copy FP64 Ruiz equilibration before FP32 cast (preserves inertia).
    let (scale, scaled_vals_owned) = if opts.scaling {
        let (s, vals) = mat.ruiz_equilibrate_values_par(10, 1e-2, pool);
        (s, Some(vals))
    } else {
        (vec![1.0; n], None)
    };
    let scaled_vals: &[f64] = scaled_vals_owned.as_deref().unwrap_or(&mat.values);

    let nnz_perm = sym.perm_val_map.len();
    let mut perm_vals = Vec::new();
    perm_vals
        .try_reserve_exact(nnz_perm)
        .map_err(|_| SolverError::OutOfMemory("allocator OOM for FP32 perm_vals".into()))?;
    if nnz_perm >= 200_000 && pool.num_threads() > 1 {
        perm_vals.resize(nnz_perm, 0.0f32);
        let nt = pool.num_threads();
        let n_chunks = (nt * 2).min(nnz_perm / 16_384).max(2);
        let chunk = nnz_perm.div_ceil(n_chunks);
        let pv_ptr = SyncMutPtrF32(perm_vals.as_mut_ptr());
        let overflow_flag = AtomicBool::new(false);
        let map_ref = &sym.perm_val_map;

        pool.parallel_for(n_chunks, |ci| {
            let start = ci * chunk;
            let end = (start + chunk).min(nnz_perm);
            let mut local_overflow = false;
            unsafe {
                let dst = pv_ptr.as_ptr();
                for k in start..end {
                    let orig_idx = *map_ref.get_unchecked(k);
                    let v = (*scaled_vals.get_unchecked(orig_idx)) as f32;
                    if !v.is_finite() {
                        local_overflow = true;
                    }
                    *dst.add(k) = v;
                }
            }
            if local_overflow {
                overflow_flag.store(true, Ordering::Relaxed);
            }
        });
        if overflow_flag.load(Ordering::Relaxed) {
            for &orig_idx in &sym.perm_val_map {
                let v = scaled_vals[orig_idx] as f32;
                if !v.is_finite() {
                    return Err(SolverError::NumericFailure(format!(
                        "FP32 overflow casting scaled value {} at idx {orig_idx}",
                        scaled_vals[orig_idx]
                    )));
                }
            }
        }
    } else {
        for &orig_idx in &sym.perm_val_map {
            let v = scaled_vals[orig_idx] as f32;
            if !v.is_finite() {
                return Err(SolverError::NumericFailure(format!(
                    "FP32 overflow casting scaled value {} at idx {orig_idx}",
                    scaled_vals[orig_idx]
                )));
            }
            perm_vals.push(v);
        }
    }

    // Enforce FP32-safe pivot threshold u_fp32 >= 0.1 (B08 critical finding).
    let u_fp32 = opts
        .pivot_threshold
        .max(DEFAULT_FP32_PIVOT_THRESHOLD)
        .min(0.5) as f32;

    let total_flops: f64 = sym
        .sn_parent
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p < 0)
        .map(|(s, _)| sym.subtree_flops[s])
        .sum();

    let large_front_pool = LargeFrontPoolF32::from_global();
    let cb_pool = CbBufferPoolF32::from_global();
    let contribs: Vec<Mutex<Option<ChildHandoffF32>>> =
        (0..num_sn).map(|_| Mutex::new(None)).collect();
    let fronts_slots: Vec<Mutex<Option<FrontFactorDataF32>>> =
        (0..num_sn).map(|_| Mutex::new(None)).collect();
    let stats_slots: Vec<Mutex<LocalFrontStatsF32>> = (0..num_sn)
        .map(|_| Mutex::new(LocalFrontStatsF32::default()))
        .collect();
    let abort_guard = AbortGuardF32::new();

    if num_sn == 1 {
        let base_front_size = sym.sn_row_ptr[1] - sym.sn_row_ptr[0];
        let dispatch = if base_front_size >= INTRA_FRONT_PAR_THRESHOLD
            && total_flops >= SMALL_MATRIX_1T_FLOP_THRESHOLD
            && pool.num_threads() > 1
        {
            Some(ParDispatchF32::TopLevel(pool))
        } else {
            None
        };
        if let Err(err) = factor_supernode_f32(
            kern,
            0,
            sym,
            &perm_vals,
            opts,
            u_fp32,
            dispatch,
            max_front_bytes,
            &large_front_pool,
            &cb_pool,
            &abort_guard,
            &contribs,
            &fronts_slots,
            &stats_slots,
        ) {
            abort_guard.record_error(err);
        }
    } else if total_flops < SMALL_MATRIX_1T_FLOP_THRESHOLD || pool.num_threads() <= 1 {
        for s in 0..num_sn {
            if abort_guard.is_aborted() {
                break;
            }
            if let Err(err) = factor_supernode_f32(
                kern,
                s,
                sym,
                &perm_vals,
                opts,
                u_fp32,
                None,
                max_front_bytes,
                &large_front_pool,
                &cb_pool,
                &abort_guard,
                &contribs,
                &fronts_slots,
                &stats_slots,
            ) {
                abort_guard.record_error(err);
                break;
            }
        }
    } else {
        let mut is_deferred_root = vec![false; num_sn];
        let mut deferred_roots = Vec::new();
        for s in 0..num_sn {
            if sym.sn_parent[s] < 0 {
                let base_front_size = sym.sn_row_ptr[s + 1] - sym.sn_row_ptr[s];
                if base_front_size >= INTRA_FRONT_PAR_THRESHOLD {
                    is_deferred_root[s] = true;
                    deferred_roots.push(s);
                }
            }
        }

        let dag_weights: &[f64] = if sym.cp_weight.len() == num_sn {
            &sym.cp_weight
        } else {
            &sym.subtree_flops
        };

        let nested_dispatch = Some(ParDispatchF32::Nested(pool));
        pool.execute_dag(
            num_sn,
            &sym.sn_parent,
            &sym.sn_children_ptr,
            &sym.sn_children,
            dag_weights,
            |s| {
                if is_deferred_root[s] || abort_guard.is_aborted() {
                    return;
                }
                if let Err(err) = factor_supernode_f32(
                    kern,
                    s,
                    sym,
                    &perm_vals,
                    opts,
                    u_fp32,
                    nested_dispatch,
                    max_front_bytes,
                    &large_front_pool,
                    &cb_pool,
                    &abort_guard,
                    &contribs,
                    &fronts_slots,
                    &stats_slots,
                ) {
                    abort_guard.record_error(err);
                }
            },
        );

        if !abort_guard.is_aborted() {
            let top_dispatch = Some(ParDispatchF32::TopLevel(pool));
            for s in deferred_roots {
                if abort_guard.is_aborted() {
                    break;
                }
                if let Err(err) = factor_supernode_f32(
                    kern,
                    s,
                    sym,
                    &perm_vals,
                    opts,
                    u_fp32,
                    top_dispatch,
                    max_front_bytes,
                    &large_front_pool,
                    &cb_pool,
                    &abort_guard,
                    &contribs,
                    &fronts_slots,
                    &stats_slots,
                ) {
                    abort_guard.record_error(err);
                    break;
                }
            }
        }
    }

    drop(contribs);
    cb_pool.return_to_global();
    large_front_pool.return_to_global();
    if let Some(err) = abort_guard.take_error() {
        return Err(err);
    }

    let mut fronts = Vec::with_capacity(num_sn);
    let mut stats = FactorStats {
        n,
        nnz_a: mat.values.len(),
        num_supernodes: num_sn,
        symbolic_ms: sym.symbolic_ms,
        ..Default::default()
    };
    let mut total_eliminated = 0usize;
    let mut min_abs_pivot = f64::INFINITY;
    let mut max_abs_pivot = 0.0f64;
    let mut any_non_finite = false;

    for s in 0..num_sn {
        let front_data = fronts_slots[s].lock().unwrap().take().ok_or_else(|| {
            SolverError::InternalError(format!("FP32 supernode {s} not factored"))
        })?;
        let ls = *stats_slots[s].lock().unwrap();

        stats.nnz_l += ls.nnz_l;
        if ls.front_size > stats.max_front_size {
            stats.max_front_size = ls.front_size;
        }
        stats.num_2x2_pivots += ls.num_2x2_pivots;
        stats.num_delayed_pivots += ls.num_delayed_pivots;
        stats.num_zero_pivots += ls.num_zero_pivots;
        stats.num_static_reg += ls.num_static_reg;
        stats.inertia.positive += ls.inertia.positive;
        stats.inertia.negative += ls.inertia.negative;
        stats.inertia.zero += ls.inertia.zero;
        total_eliminated += ls.nelim;
        if ls.min_abs_pivot < min_abs_pivot {
            min_abs_pivot = ls.min_abs_pivot;
        }
        if ls.max_abs_pivot > max_abs_pivot {
            max_abs_pivot = ls.max_abs_pivot;
        }
        if ls.has_non_finite {
            any_non_finite = true;
        }
        fronts.push(front_data);
    }

    if total_eliminated != n {
        return Err(SolverError::InternalError(format!(
            "FP32 eliminated column count mismatch: {total_eliminated} != {n}"
        )));
    }

    // Strict auto-fallback triggers: non-finite entries or zero pivots in FP32 must fall back to FP64.
    if any_non_finite {
        return Err(SolverError::NumericFailure(
            "non-finite entries produced during FP32 factorization; FP64 fallback required".into(),
        ));
    }
    if stats.num_zero_pivots > 0 {
        return Err(SolverError::NumericFailure(format!(
            "FP32 factorization encountered {} zero pivot(s); FP64 fallback required",
            stats.num_zero_pivots
        )));
    }

    stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;

    Ok(FactorFp32 {
        analysis_id: sym.id,
        data: FactorDataFp32 {
            n,
            scale,
            fronts,
            stats,
            min_abs_pivot,
            max_abs_pivot,
        },
    })
}

#[allow(clippy::too_many_arguments)]
fn factor_supernode_f32(
    kern: Fp32Microkernel,
    s: usize,
    sym: &SymbolicAnalysis,
    perm_vals: &[f32],
    opts: &SolverOptions,
    u_fp32: f32,
    dispatch: Option<ParDispatchF32<'_>>,
    max_front_bytes: usize,
    large_front_pool: &LargeFrontPoolF32,
    cb_pool: &CbBufferPoolF32,
    abort_guard: &AbortGuardF32,
    contribs: &[Mutex<Option<ChildHandoffF32>>],
    fronts_slots: &[Mutex<Option<FrontFactorDataF32>>],
    stats_slots: &[Mutex<LocalFrontStatsF32>],
) -> Result<(), SolverError> {
    if abort_guard.is_aborted() {
        return Ok(());
    }

    let col_start = sym.sn_ptr[s];
    let col_end = sym.sn_ptr[s + 1];
    let base_ncols = col_end - col_start;
    let base_rows = &sym.sn_row_idx[sym.sn_row_ptr[s]..sym.sn_row_ptr[s + 1]];
    let base_update_rows = &base_rows[base_ncols..];
    let children = &sym.sn_children[sym.sn_children_ptr[s]..sym.sn_children_ptr[s + 1]];
    let parent = sym.sn_parent[s];
    let is_root = parent < 0;

    let mut child_blocks: Vec<(usize, ChildHandoffF32)> = Vec::with_capacity(children.len());
    let mut num_child_delayed = 0usize;
    let mut all_fast_path = true;

    for &c in children {
        if let Some(cb) = contribs[c].lock().unwrap().take() {
            match &cb {
                ChildHandoffF32::Packed {
                    num_delayed,
                    update_order_preserved,
                    ..
                } => {
                    if *num_delayed > 0 || !*update_order_preserved {
                        all_fast_path = false;
                    }
                    num_child_delayed += *num_delayed;
                }
                ChildHandoffF32::DirectDense { .. } => {}
            }
            child_blocks.push((c, cb));
        }
    }

    let n_elim_target = base_ncols + num_child_delayed;
    let front_size = base_rows.len() + num_child_delayed;
    let front_elems = front_size.checked_mul(front_size).ok_or_else(|| {
        SolverError::OutOfMemory(format!("FP32 front_size={front_size} overflow"))
    })?;
    let front_bytes = front_elems.checked_mul(size_of::<f32>()).ok_or_else(|| {
        SolverError::OutOfMemory(format!("FP32 front_size={front_size} byte overflow"))
    })?;
    if front_bytes > max_front_bytes {
        return Err(SolverError::OutOfMemory(format!(
            "FP32 front memory budget exceeded: front_size={front_size} requires {:.2} MiB > limit {:.2} MiB",
            (front_bytes as f64) / (1024.0 * 1024.0),
            (max_front_bytes as f64) / (1024.0 * 1024.0),
        )));
    }

    let mut front_rows = Vec::with_capacity(front_size);
    let mut child_delayed_offsets = Vec::new();
    if all_fast_path {
        front_rows.extend_from_slice(base_rows);
    } else {
        front_rows.extend_from_slice(&base_rows[..base_ncols]);
        child_delayed_offsets.reserve(child_blocks.len());
        let mut cursor = base_ncols;
        for &(_, ref cb) in &child_blocks {
            child_delayed_offsets.push(cursor);
            if let ChildHandoffF32::Packed {
                row_idx,
                num_delayed,
                ..
            } = cb
            {
                front_rows.extend_from_slice(&row_idx[..*num_delayed]);
                cursor += *num_delayed;
            }
        }
        front_rows.extend_from_slice(base_update_rows);
    }

    // Acquire owned front buffer (either via B04 TrueZeroCopyTight, LargeFrontPoolF32, or TLS).
    let mut front_buf_owned: Vec<f32> = Vec::new();
    let mut from_tls = false;

    let acquire_buf =
        |front_buf_owned: &mut Vec<f32>, from_tls: &mut bool| -> Result<bool, SolverError> {
            if front_elems > LARGE_FRONT_TLS_CAP_FLOATS {
                let (buf, already_zeroed) = large_front_pool.acquire(front_elems, dispatch)?;
                *front_buf_owned = buf;
                *from_tls = false;
                Ok(already_zeroed)
            } else {
                TLS_FRONT_F32.with(|cell| -> Result<bool, SolverError> {
                    let mut v = cell.borrow_mut();
                    let mut owned = std::mem::take(&mut *v);
                    if owned.capacity() < front_elems {
                        owned.clear();
                        owned.try_reserve(front_elems).map_err(|_| {
                            SolverError::OutOfMemory(format!(
                                "allocator OOM for FP32 front ({:.2} MiB)",
                                (front_bytes as f64) / (1024.0 * 1024.0)
                            ))
                        })?;
                    }
                    if owned.len() < front_elems {
                        owned.resize(front_elems, 0.0);
                    }
                    *front_buf_owned = owned;
                    *from_tls = true;
                    Ok(false)
                })
            }
        };

    // Check B04 single-child DirectDense fast paths!
    let used_direct_dense = if child_blocks.len() == 1
        && matches!(child_blocks[0].1, ChildHandoffF32::DirectDense { .. })
    {
        let (c, handoff) = child_blocks.pop().unwrap();
        let ChildHandoffF32::DirectDense {
            buf: child_buf,
            ld: child_ld,
            nelim: child_nelim,
            size: cb_size,
        } = handoff
        else {
            unreachable!()
        };
        let rel_map = &sym.sn_rel_map[sym.sn_rel_map_ptr[c]..sym.sn_rel_map_ptr[c + 1]];
        let exact_match = cb_size == front_size
            && cb_size > 0
            && rel_map[0] == 0
            && rel_map[cb_size - 1] == cb_size - 1;

        if exact_match && child_nelim == 0 {
            // TrueZeroCopyTight: child's dense buffer IS already the exact parent front!
            front_buf_owned = child_buf;
            from_tls = front_buf_owned.capacity() <= LARGE_FRONT_TLS_CAP_FLOATS;
        } else if exact_match {
            // ExactMatchSubmatrix: single-pass parallel compaction directly into parent front.
            let _ = acquire_buf(&mut front_buf_owned, &mut from_tls)?;
            direct_compact_lower_par_f32(
                &child_buf,
                child_ld,
                child_nelim,
                &mut front_buf_owned[..front_elems],
                cb_size,
                dispatch,
            );
            large_front_pool.release(child_buf);
        } else {
            // UnpackedDirectExtAdd: skips pack_cb, run-encoded AVX-512F extend-add from child dense buf.
            let already_zeroed = acquire_buf(&mut front_buf_owned, &mut from_tls)?;
            if !already_zeroed {
                zero_lower_triangle_par_f32(
                    &mut front_buf_owned[..front_elems],
                    front_size,
                    dispatch,
                );
            }
            extend_add_unpacked_fast_par_f32(
                &mut front_buf_owned[..front_elems],
                front_size,
                &child_buf,
                child_ld,
                child_nelim,
                cb_size,
                rel_map,
                dispatch,
            );
            large_front_pool.release(child_buf);
        }
        true
    } else {
        let already_zeroed = acquire_buf(&mut front_buf_owned, &mut from_tls)?;
        if !already_zeroed {
            zero_lower_triangle_par_f32(&mut front_buf_owned[..front_elems], front_size, dispatch);
        }
        false
    };

    {
        let front = &mut front_buf_owned[..front_elems];
        for col in col_start..col_end {
            let local_col = col - col_start;
            let col_base = local_col * front_size;
            let mut upd_pos = 0usize;

            for k in sym.perm_col_ptr[col]..sym.perm_col_ptr[col + 1] {
                let row = sym.perm_row_idx[k];
                let val = perm_vals[k];
                let local_row = if row < col_end {
                    row - col_start
                } else {
                    if upd_pos < base_update_rows.len() && base_update_rows[upd_pos] > row {
                        upd_pos = 0;
                    }
                    let slice = &base_update_rows[upd_pos..];
                    let rel = if !slice.is_empty() && slice[0] == row {
                        0
                    } else {
                        slice
                            .binary_search(&row)
                            .expect("symbolic pattern missing original matrix row")
                    };
                    upd_pos += rel;
                    let lr = n_elim_target + upd_pos;
                    upd_pos += 1;
                    lr
                };

                if local_row >= local_col {
                    front[col_base + local_row] += val;
                } else {
                    front[local_row * front_size + local_col] += val;
                }
            }
        }

        if !used_direct_dense {
            if all_fast_path {
                for (c, handoff) in child_blocks {
                    let rel_map = &sym.sn_rel_map[sym.sn_rel_map_ptr[c]..sym.sn_rel_map_ptr[c + 1]];
                    match handoff {
                        ChildHandoffF32::Packed { data, size, .. } => {
                            extend_add_fast_par_f32(
                                front, front_size, &data, size, rel_map, dispatch,
                            );
                            cb_pool.release(data);
                        }
                        ChildHandoffF32::DirectDense {
                            buf,
                            ld,
                            nelim,
                            size,
                        } => {
                            extend_add_unpacked_fast_par_f32(
                                front, front_size, &buf, ld, nelim, size, rel_map, dispatch,
                            );
                            large_front_pool.release(buf);
                        }
                    }
                }
            } else {
                let mut map_buf = Vec::new();
                for ((c, handoff), delayed_start) in child_blocks
                    .into_iter()
                    .zip(child_delayed_offsets.into_iter())
                {
                    let ChildHandoffF32::Packed {
                        row_idx,
                        data,
                        size,
                        num_delayed,
                        update_order_preserved,
                    } = handoff
                    else {
                        unreachable!("DirectDense only emitted on fast path")
                    };
                    map_buf.clear();
                    map_buf.reserve(size);
                    for k in 0..num_delayed {
                        map_buf.push(delayed_start + k);
                    }
                    if update_order_preserved {
                        let rel_map =
                            &sym.sn_rel_map[sym.sn_rel_map_ptr[c]..sym.sn_rel_map_ptr[c + 1]];
                        for &p in rel_map {
                            if p < base_ncols {
                                map_buf.push(p);
                            } else {
                                map_buf.push(p + num_child_delayed);
                            }
                        }
                    } else {
                        for &r in &row_idx[num_delayed..] {
                            let pos = if r >= col_start && r < col_end {
                                r - col_start
                            } else {
                                let rel = base_update_rows.binary_search(&r).expect(
                                    "child update row missing from parent symbolic pattern",
                                );
                                n_elim_target + rel
                            };
                            map_buf.push(pos);
                        }
                    }
                    extend_add_general_par_f32(front, front_size, &data, size, &map_buf, dispatch);
                    cb_pool.release(data);
                }
            }
        }
    }
    let res = factor_front_partial_f32(
        kern,
        &mut front_buf_owned[..front_elems],
        front_size,
        n_elim_target,
        is_root,
        opts.pivot_strategy,
        u_fp32,
        opts.small_pivot_tol as f32,
        opts.static_reg as f32,
        dispatch,
    );

    let nelim = res.nelim;
    let update_order_preserved = (n_elim_target..front_size).all(|i| res.local_perm[i] == i);
    let mut perm_front_rows = Vec::with_capacity(front_size);
    for &old_pos in &res.local_perm {
        perm_front_rows.push(front_rows[old_pos]);
    }
    front_rows = perm_front_rows;

    let (l_panel, mut has_non_finite) = extract_l_panel_par_f32(
        &front_buf_owned[..front_elems],
        front_size,
        nelim,
        &res.pivot_type,
        dispatch,
    )?;

    let mut handed_off_front = false;
    if !is_root && front_size > nelim {
        let cb_size = front_size - nelim;
        let num_delayed = n_elim_target - nelim;
        let pu = parent as usize;
        let parent_num_children = sym.sn_children_ptr[pu + 1] - sym.sn_children_ptr[pu];

        if cb_size >= DIRECT_REUSE_THRESHOLD_F32
            && parent_num_children == 1
            && num_delayed == 0
            && update_order_preserved
        {
            // Zero-pack ownership transfer of child's dense front buffer to its unique parent!
            let child_buf = std::mem::take(&mut front_buf_owned);
            handed_off_front = true;
            *contribs[s].lock().unwrap() = Some(ChildHandoffF32::DirectDense {
                buf: child_buf,
                ld: front_size,
                nelim,
                size: cb_size,
            });
        } else {
            let cb_data = pack_cb_par_f32(
                &front_buf_owned[..front_elems],
                front_size,
                nelim,
                cb_pool,
                dispatch,
            )?;
            let row_idx = if num_delayed == 0 && update_order_preserved {
                Vec::new()
            } else if update_order_preserved {
                front_rows[nelim..nelim + num_delayed].to_vec()
            } else {
                front_rows[nelim..].to_vec()
            };
            *contribs[s].lock().unwrap() = Some(ChildHandoffF32::Packed {
                row_idx,
                data: cb_data,
                size: cb_size,
                num_delayed,
                update_order_preserved,
            });
        }
    }

    // Recycle front buffer back to TLS or per-factorization LargeFrontPoolF32.
    if !handed_off_front {
        if from_tls && front_buf_owned.capacity() <= LARGE_FRONT_TLS_CAP_FLOATS {
            TLS_FRONT_F32.with(|cell| {
                let mut slot = cell.borrow_mut();
                if slot.capacity() < front_buf_owned.capacity() {
                    *slot = front_buf_owned;
                }
            });
        } else {
            large_front_pool.release(front_buf_owned);
        }
    }

    let (inertia, num_2x2_pivots, num_zero_pivots, min_p, max_p, d_non_finite) =
        compute_inertia_and_pivot_range_f32(&res.d_diag, &res.d_sub, &res.pivot_type);
    has_non_finite |= d_non_finite;

    let nnz_l = if nelim > 0 {
        nelim * front_size - nelim * (nelim - 1) / 2
    } else {
        0
    };

    *stats_slots[s].lock().unwrap() = LocalFrontStatsF32 {
        nnz_l,
        front_size,
        nelim,
        num_2x2_pivots,
        num_delayed_pivots: n_elim_target - nelim,
        num_zero_pivots,
        num_static_reg: res.num_static_reg,
        inertia,
        min_abs_pivot: min_p,
        max_abs_pivot: max_p,
        has_non_finite,
    };

    *fronts_slots[s].lock().unwrap() = Some(FrontFactorDataF32 {
        front_rows,
        nelim,
        front_size,
        l_panel,
        d_diag: res.d_diag,
        d_sub: res.d_sub,
        pivot_type: res.pivot_type,
    });

    Ok(())
}

#[inline]
fn extend_add_fast_f32(
    front: &mut [f32],
    front_size: usize,
    cb_data: &[f32],
    cb_size: usize,
    rel_map: &[usize],
) {
    let mut off = 0usize;
    for j in 0..cb_size {
        let c_p = rel_map[j];
        let col_base = c_p * front_size;
        let len = cb_size - j;
        let src = &cb_data[off..off + len];
        let dst_rows = &rel_map[j..cb_size];
        for k in 0..len {
            front[col_base + dst_rows[k]] += src[k];
        }
        off += len;
    }
}

fn extend_add_general_par_f32(
    front: &mut [f32],
    front_size: usize,
    cb_data: &[f32],
    cb_size: usize,
    map: &[usize],
    dispatch: Option<ParDispatchF32<'_>>,
) {
    if cb_size == 0 {
        return;
    }
    let mut asc_start = cb_size.saturating_sub(1);
    while asc_start > 0 && map[asc_start - 1] < map[asc_start] {
        asc_start -= 1;
    }
    if asc_start == 0 {
        extend_add_fast_par_f32(front, front_size, cb_data, cb_size, map, dispatch);
        return;
    }

    // Handle the tiny non-monotonic delayed prefix `0..asc_start` serially, then dispatch
    // the strictly-ascending suffix `asc_start..cb_size` to parallel run-encoded AVX-512F!
    let mut off = 0usize;
    for j in 0..asc_start {
        let c_p = map[j];
        let len = cb_size - j;
        let src = &cb_data[off..off + len];
        for k in 0..len {
            let r_p = map[j + k];
            let val = src[k];
            if r_p >= c_p {
                front[c_p * front_size + r_p] += val;
            } else {
                front[r_p * front_size + c_p] += val;
            }
        }
        off += len;
    }
    let rem = cb_size - asc_start;
    if rem > 0 {
        extend_add_fast_par_f32(
            front,
            front_size,
            &cb_data[off..],
            rem,
            &map[asc_start..],
            dispatch,
        );
    }
}

fn compute_inertia_and_pivot_range_f32(
    d_diag: &[f32],
    d_sub: &[f32],
    pivot_type: &[i8],
) -> (Inertia, usize, usize, f64, f64, bool) {
    let nelim = pivot_type.len();
    let mut inertia = Inertia::default();
    let mut num_2x2 = 0usize;
    let mut num_zero = 0usize;
    let mut min_p = f64::INFINITY;
    let mut max_p = 0.0f64;
    let mut has_non_finite = false;

    let mut k = 0usize;
    while k < nelim {
        match pivot_type[k] {
            1 => {
                let d = d_diag[k] as f64;
                if !d.is_finite() {
                    has_non_finite = true;
                }
                let ad = d.abs();
                if ad > 0.0 && ad.is_finite() {
                    if ad < min_p {
                        min_p = ad;
                    }
                    if ad > max_p {
                        max_p = ad;
                    }
                }
                if d > 0.0 {
                    inertia.positive += 1;
                } else if d < 0.0 {
                    inertia.negative += 1;
                } else {
                    inertia.zero += 1;
                    num_zero += 1;
                }
                k += 1;
            }
            2 => {
                if k + 1 >= nelim {
                    inertia.zero += 1;
                    num_zero += 1;
                    k += 1;
                    continue;
                }
                num_2x2 += 1;
                let d11 = d_diag[k] as f64;
                let d22 = d_diag[k + 1] as f64;
                let d21 = if d_sub[k] != 0.0 {
                    d_sub[k] as f64
                } else {
                    d_sub[k + 1] as f64
                };
                if !d11.is_finite() || !d22.is_finite() || !d21.is_finite() {
                    has_non_finite = true;
                }
                let s = d11.abs().max(d22.abs()).max(d21.abs());
                if s == 0.0 || !s.is_finite() {
                    inertia.zero += 2;
                    num_zero += 2;
                } else {
                    let a = d11 / s;
                    let b = d21 / s;
                    let c = d22 / s;
                    let det = a * c - b * b;
                    let tr = a + c;
                    let disc = ((a - c) * (a - c) + 4.0 * b * b).sqrt();
                    let lam1 = 0.5 * s * (tr + disc);
                    let lam2 = 0.5 * s * (tr - disc);
                    for lam in [lam1.abs(), lam2.abs()] {
                        if lam > 0.0 && lam.is_finite() {
                            if lam < min_p {
                                min_p = lam;
                            }
                            if lam > max_p {
                                max_p = lam;
                            }
                        }
                    }
                    if det < 0.0 {
                        inertia.positive += 1;
                        inertia.negative += 1;
                    } else if det > 0.0 {
                        if tr > 0.0 {
                            inertia.positive += 2;
                        } else {
                            inertia.negative += 2;
                        }
                    } else {
                        inertia.zero += 1;
                        num_zero += 1;
                        if tr > 0.0 {
                            inertia.positive += 1;
                        } else if tr < 0.0 {
                            inertia.negative += 1;
                        } else {
                            inertia.zero += 1;
                            num_zero += 1;
                        }
                    }
                }
                k += 2;
            }
            -2 => k += 1,
            _ => {
                inertia.zero += 1;
                num_zero += 1;
                k += 1;
            }
        }
    }

    (inertia, num_2x2, num_zero, min_p, max_p, has_non_finite)
}

// ============================================================================
// 4. Blocked 4-Col/8-Col AVX-512F FP32 Triangular Solve + FP64 IR + FGMRES(10)
// ============================================================================

struct SolveWsF32 {
    y64: Vec<f64>,
    y32: Vec<f32>,
    front32: Vec<f32>,
}

impl SolveWsF32 {
    fn new(n: usize, max_front: usize) -> Self {
        Self {
            y64: vec![0.0f64; n],
            y32: vec![0.0f32; n],
            front32: vec![0.0f32; max_front],
        }
    }
}

#[inline]
fn gemv_n_f32<const SUB: bool>(
    rows: usize,
    cols: usize,
    l_base: *const f32,
    ld: usize,
    x: *const f32,
    dst: *mut f32,
    is_avx512: bool,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_avx512 && rows >= 16 {
        unsafe { gemm_f32_avx512::gemv_n_f32_avx512::<SUB>(rows, cols, l_base, ld, x, dst) };
        return;
    }
    let _ = is_avx512;
    unsafe {
        for j in 0..cols {
            let xj = *x.add(j);
            if xj != 0.0 {
                let s = if SUB { -xj } else { xj };
                let col = l_base.add(j * ld);
                for i in 0..rows {
                    *dst.add(i) = (*col.add(i)).mul_add(s, *dst.add(i));
                }
            }
        }
    }
}

#[inline]
fn gemv_t_sub_f32(
    rows: usize,
    cols: usize,
    l_base: *const f32,
    ld: usize,
    x: *const f32,
    dst: *mut f32,
    is_avx512: bool,
) {
    if rows == 0 || cols == 0 {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_avx512 && rows >= 16 {
        unsafe { gemm_f32_avx512::gemv_t_sub_f32_avx512(rows, cols, l_base, ld, x, dst) };
        return;
    }
    let _ = is_avx512;
    unsafe {
        for j in 0..cols {
            let col = std::slice::from_raw_parts(l_base.add(j * ld), rows);
            let xv = std::slice::from_raw_parts(x, rows);
            *dst.add(j) -= dot_f32(col, xv);
        }
    }
}

/// Core FP32 triangular solve `P^T (L D L^T)^{-1} P`, normalizing in FP64 before casting to
/// `f32` so small refinement residuals never underflow FP32. Uses blocked 4-col/8-col AVX-512F
/// forward/backward triangular kernels (`TRSV_NB = 64`).
fn apply_ldlt_f32_core(
    factor: &FactorFp32,
    sym: &SymbolicAnalysis,
    rhs: &[f64],
    out: &mut [f64],
    apply_scale: bool,
    ws: &mut SolveWsF32,
) {
    const TRSV_NB: usize = 64;
    assert_eq!(
        factor.analysis_id, sym.id,
        "factor and symbolic dimensions or assembly trees differ"
    );
    let n = sym.n;
    if n == 0 {
        return;
    }
    let is_avx512 = active_simd_level() == SimdLevel::Avx512;

    let has_scale = apply_scale && factor.scale.len() == n;
    let mut s_y = 0.0f64;
    if has_scale {
        for k in 0..n {
            let p = sym.perm[k];
            let v = factor.scale[p] * rhs[p];
            ws.y64[k] = v;
            let av = v.abs();
            if av > s_y {
                s_y = av;
            }
        }
    } else {
        for k in 0..n {
            let v = rhs[sym.perm[k]];
            ws.y64[k] = v;
            let av = v.abs();
            if av > s_y {
                s_y = av;
            }
        }
    }

    if s_y == 0.0 || !s_y.is_finite() {
        out.fill(0.0);
        return;
    }

    let inv_s = 1.0 / s_y;
    for k in 0..n {
        ws.y32[k] = (ws.y64[k] * inv_s) as f32;
    }

    // Forward substitution: L z = y (postorder) with blocked TRSV + 4-col row-blocked GEMV.
    for f in &factor.fronts {
        let nelim = f.nelim;
        if nelim == 0 {
            continue;
        }
        let m = f.front_size;
        let rows = &f.front_rows[..m];
        let l_panel = &f.l_panel[..nelim * m];
        let (x1, upd) = ws.front32[..m].split_at_mut(nelim);

        for j in 0..nelim {
            x1[j] = ws.y32[rows[j]];
        }

        let mut b0 = 0usize;
        while b0 < nelim {
            let b1 = (b0 + TRSV_NB).min(nelim);
            for j in b0..b1 {
                let xj = x1[j];
                if xj != 0.0 {
                    let start = j + 1;
                    if start < b1 {
                        axpy_sub_f32(&mut x1[start..b1], &l_panel[j * m + start..j * m + b1], xj);
                    }
                }
            }
            if b1 < nelim {
                unsafe {
                    gemv_n_f32::<true>(
                        nelim - b1,
                        b1 - b0,
                        l_panel.as_ptr().add(b0 * m + b1),
                        m,
                        x1.as_ptr().add(b0),
                        x1.as_mut_ptr().add(b1),
                        is_avx512,
                    );
                }
            }
            b0 = b1;
        }

        for j in 0..nelim {
            ws.y32[rows[j]] = x1[j];
        }

        let rem = m - nelim;
        if rem > 0 {
            upd.fill(0.0);
            unsafe {
                gemv_n_f32::<false>(
                    rem,
                    nelim,
                    l_panel.as_ptr().add(nelim),
                    m,
                    x1.as_ptr(),
                    upd.as_mut_ptr(),
                    is_avx512,
                );
            }
            for k in 0..rem {
                ws.y32[rows[nelim + k]] -= upd[k];
            }
        }
    }

    // Diagonal solve: D w = z (safe FP64 scalar 1x1/2x2 solve)
    for f in &factor.fronts {
        let nelim = f.nelim;
        if nelim == 0 {
            continue;
        }
        let rows = &f.front_rows[..nelim];
        let mut k = 0;
        while k < nelim {
            match f.pivot_type[k] {
                1 => {
                    let r = rows[k];
                    let d = f.d_diag[k] as f64;
                    ws.y32[r] = if d == 0.0 {
                        0.0
                    } else {
                        ((ws.y32[r] as f64) / d) as f32
                    };
                    k += 1;
                }
                2 => {
                    if k + 1 < nelim {
                        let r1 = rows[k];
                        let r2 = rows[k + 1];
                        let (w1, w2) = solve_2x2_sym(
                            f.d_diag[k] as f64,
                            f.d_sub[k] as f64,
                            f.d_diag[k + 1] as f64,
                            ws.y32[r1] as f64,
                            ws.y32[r2] as f64,
                        );
                        ws.y32[r1] = w1 as f32;
                        ws.y32[r2] = w2 as f32;
                        k += 2;
                    } else {
                        ws.y32[rows[k]] = 0.0;
                        k += 1;
                    }
                }
                _ => {
                    ws.y32[rows[k]] = 0.0;
                    k += 1;
                }
            }
        }
    }

    // Backward substitution: L^T v = w (reverse postorder) with 8-col AVX-512F GEMV_T + blocked TRSV.
    for f in factor.fronts.iter().rev() {
        let nelim = f.nelim;
        if nelim == 0 {
            continue;
        }
        let m = f.front_size;
        let rows = &f.front_rows[..m];
        let l_panel = &f.l_panel[..nelim * m];
        let x_local = &mut ws.front32[..m];

        for i in 0..m {
            x_local[i] = ws.y32[rows[i]];
        }

        let rem = m - nelim;
        if rem > 0 {
            unsafe {
                gemv_t_sub_f32(
                    rem,
                    nelim,
                    l_panel.as_ptr().add(nelim),
                    m,
                    x_local.as_ptr().add(nelim),
                    x_local.as_mut_ptr(),
                    is_avx512,
                );
            }
        }

        let mut b1 = nelim;
        while b1 > 0 {
            let b0 = b1.saturating_sub(TRSV_NB);
            if b1 < nelim {
                unsafe {
                    gemv_t_sub_f32(
                        nelim - b1,
                        b1 - b0,
                        l_panel.as_ptr().add(b0 * m + b1),
                        m,
                        x_local.as_ptr().add(b1),
                        x_local.as_mut_ptr().add(b0),
                        is_avx512,
                    );
                }
            }
            for j in (b0..b1).rev() {
                let start = j + 1;
                if start < b1 {
                    x_local[j] -= dot_f32(&l_panel[j * m + start..j * m + b1], &x_local[start..b1]);
                }
            }
            b1 = b0;
        }

        for j in 0..nelim {
            ws.y32[rows[j]] = x_local[j];
        }
    }

    // Unscale & unpermute in FP64
    if has_scale {
        for k in 0..n {
            let p = sym.perm[k];
            out[p] = factor.scale[p] * ((ws.y32[k] as f64) * s_y);
        }
    } else {
        for k in 0..n {
            out[sym.perm[k]] = (ws.y32[k] as f64) * s_y;
        }
    }
}

/// Solves $A x = b$ in-place (`rhs` starts as $b$, ends as $x$) using the FP32 multifrontal factor
/// with FP64 equilibration scaling and residual normalization.
pub fn solve_in_place_f32(factor: &FactorFp32, sym: &SymbolicAnalysis, rhs: &mut [f64]) {
    let n = sym.n;
    assert_eq!(rhs.len(), n, "rhs length must equal matrix dimension");
    if n == 0 {
        return;
    }
    let max_front = factor
        .fronts
        .iter()
        .map(|f| f.front_size)
        .max()
        .unwrap_or(0);
    let mut ws = SolveWsF32::new(n, max_front);
    let mut out = vec![0.0f64; n];
    apply_ldlt_f32_core(factor, sym, rhs, &mut out, true, &mut ws);
    rhs.copy_from_slice(&out);
}

#[inline]
fn dot_f64(a: &[f64], b: &[f64]) -> f64 {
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
    for (&x, &y) in ac.remainder().iter().zip(bc.remainder().iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn norm2_f64(a: &[f64]) -> f64 {
    dot_f64(a, a).sqrt()
}

/// Two-stage FP64 refinement using the FP32 multifrontal factor:
/// - Stage 1: up to `opts.max_ir_steps.max(4)` steps of stationary FP64 IR.
/// - Stage 2: if backward error still exceeds `target_tol = opts.ir_tol.min(1e-12)`,
///   escalates to equilibrated FP64 right-preconditioned FGMRES(10) (up to 2 restart cycles).
///
/// Returns `(steps_taken, best_backward_error)`.
pub fn solve_with_ir_f32(
    mat: &SymCscMatrix,
    factor: &FactorFp32,
    sym: &SymbolicAnalysis,
    b: &[f64],
    x: &mut [f64],
    opts: &SolverOptions,
) -> (usize, f64) {
    let n = mat.n;
    assert_eq!(sym.n, n);
    assert_eq!(b.len(), n);
    assert_eq!(x.len(), n);
    if n == 0 {
        return (0, 0.0);
    }

    let target_tol = opts.ir_tol.min(FP32_IR_TARGET_TOL);
    let max_front = factor
        .fronts
        .iter()
        .map(|f| f.front_size)
        .max()
        .unwrap_or(0);
    let mut ws = SolveWsF32::new(n, max_front);
    let mut ax = vec![0.0f64; n];

    apply_ldlt_f32_core(factor, sym, b, x, true, &mut ws);
    let a_inf = mat.inf_norm();
    let mut best_berr = compute_backward_error(mat, x, b, &mut ax, a_inf);

    if best_berr <= target_tol || !best_berr.is_finite() {
        return (0, best_berr);
    }

    // Stage 1: Stationary FP64 IR (covers most matrices in 1-3 steps with zero Krylov overhead).
    let ir_budget = opts.max_ir_steps.max(4);
    let mut r = vec![0.0f64; n];
    let mut dx = vec![0.0f64; n];
    let mut x_trial = vec![0.0f64; n];
    let mut steps_taken = 0usize;

    for _ in 0..ir_budget {
        for i in 0..n {
            r[i] = b[i] - ax[i];
        }
        apply_ldlt_f32_core(factor, sym, &r, &mut dx, true, &mut ws);
        for i in 0..n {
            x_trial[i] = x[i] + dx[i];
        }
        let trial_berr = compute_backward_error(mat, &x_trial, b, &mut ax, a_inf);
        steps_taken += 1;
        if trial_berr < best_berr {
            x.copy_from_slice(&x_trial);
            best_berr = trial_berr;
            if best_berr <= target_tol {
                return (steps_taken, best_berr);
            }
        } else {
            // Restore `ax = A * x` before Stage 2 FGMRES.
            mat.spmv(x, &mut ax);
            break;
        }
    }

    if best_berr <= target_tol || !best_berr.is_finite() {
        return (steps_taken, best_berr);
    }

    // Stage 2: Equilibrated FP64 right-preconditioned FGMRES(10), up to 2 cycles (20 solves).
    let (fg_steps, fg_berr) = solve_f32_fgmres_refine(
        mat, factor, sym, b, x, &mut ax, a_inf, best_berr, 10, 2, target_tol, &mut ws,
    );
    (steps_taken + fg_steps, fg_berr)
}

#[allow(clippy::too_many_arguments)]
fn solve_f32_fgmres_refine(
    mat: &SymCscMatrix,
    factor: &FactorFp32,
    sym: &SymbolicAnalysis,
    b: &[f64],
    x: &mut [f64],
    ax: &mut [f64],
    a_inf: f64,
    mut best_berr: f64,
    restart_m: usize,
    max_cycles: usize,
    ir_tol: f64,
    ws: &mut SolveWsF32,
) -> (usize, f64) {
    let n = mat.n;
    let m = restart_m;
    let use_scale = factor.scale.len() == n;
    let scale = &factor.scale;

    let mut v_basis: Vec<Vec<f64>> = (0..=m).map(|_| vec![0.0f64; n]).collect();
    let mut z_basis: Vec<Vec<f64>> = (0..m).map(|_| vec![0.0f64; n]).collect();
    let mut w = vec![0.0f64; n];
    let mut tmp = vec![0.0f64; n];
    let mut x_trial = vec![0.0f64; n];
    let mut ax_trial = vec![0.0f64; n];

    let mut h = vec![0.0f64; (m + 1) * m];
    let mut cs = vec![0.0f64; m];
    let mut sn = vec![0.0f64; m];
    let mut g = vec![0.0f64; m + 1];
    let mut y = vec![0.0f64; m];

    let b_scaled_norm = if use_scale {
        let mut s2 = 0.0f64;
        for i in 0..n {
            let v = scale[i] * b[i];
            s2 += v * v;
        }
        s2.sqrt()
    } else {
        norm2_f64(b)
    };

    let mut total_iters = 0usize;

    for _cycle in 0..max_cycles {
        if use_scale {
            for i in 0..n {
                v_basis[0][i] = scale[i] * (b[i] - ax[i]);
            }
        } else {
            for i in 0..n {
                v_basis[0][i] = b[i] - ax[i];
            }
        }

        let beta = norm2_f64(&v_basis[0]);
        if beta == 0.0 || !beta.is_finite() {
            break;
        }
        let inv_beta = 1.0 / beta;
        for vi in &mut v_basis[0] {
            *vi *= inv_beta;
        }

        h.fill(0.0);
        g.fill(0.0);
        g[0] = beta;

        let mut converged = false;

        for j in 0..m {
            if use_scale {
                apply_ldlt_f32_core(factor, sym, &v_basis[j], &mut z_basis[j], false, ws);
                for i in 0..n {
                    tmp[i] = scale[i] * z_basis[j][i];
                }
                mat.spmv(&tmp, &mut w);
                for i in 0..n {
                    w[i] *= scale[i];
                }
            } else {
                apply_ldlt_f32_core(factor, sym, &v_basis[j], &mut z_basis[j], true, ws);
                mat.spmv(&z_basis[j], &mut w);
            }

            total_iters += 1;
            let k_done = j + 1;

            // Twice-is-enough Modified Gram-Schmidt (DGKS) in FP64.
            let col_off = j * (m + 1);
            for _pass in 0..2 {
                for i in 0..=j {
                    let hij = dot_f64(&w, &v_basis[i]);
                    h[col_off + i] += hij;
                    let vi = &v_basis[i];
                    for t in 0..n {
                        w[t] -= hij * vi[t];
                    }
                }
            }

            let h_next = norm2_f64(&w);
            h[col_off + j + 1] = h_next;

            if h_next > 0.0 && h_next.is_finite() {
                let inv_h = 1.0 / h_next;
                for t in 0..n {
                    v_basis[j + 1][t] = w[t] * inv_h;
                }
            }

            for i in 0..j {
                let h0 = h[col_off + i];
                let h1 = h[col_off + i + 1];
                h[col_off + i] = cs[i] * h0 + sn[i] * h1;
                h[col_off + i + 1] = -sn[i] * h0 + cs[i] * h1;
            }

            let a_g = h[col_off + j];
            let b_g = h[col_off + j + 1];
            let r_g = a_g.hypot(b_g);
            if r_g == 0.0 || !r_g.is_finite() {
                cs[j] = 1.0;
                sn[j] = 0.0;
            } else {
                cs[j] = a_g / r_g;
                sn[j] = b_g / r_g;
                h[col_off + j] = r_g;
                h[col_off + j + 1] = 0.0;
                let g0 = g[j];
                let g1 = g[j + 1];
                g[j] = cs[j] * g0 + sn[j] * g1;
                g[j + 1] = -sn[j] * g0 + cs[j] * g1;
            }

            let est_res = g[j + 1].abs();
            let near_tol = est_res <= (n as f64).sqrt() * ir_tol * b_scaled_norm.max(beta) * 100.0
                || est_res <= 1e-13 * beta;

            if near_tol || h_next <= 1e-15 * beta || j == m - 1 {
                for idx in (0..k_done).rev() {
                    let mut sum = g[idx];
                    for col in (idx + 1)..k_done {
                        sum -= h[col * (m + 1) + idx] * y[col];
                    }
                    let diag = h[idx * (m + 1) + idx];
                    y[idx] = if diag.abs() > 0.0 { sum / diag } else { 0.0 };
                }

                x_trial.copy_from_slice(x);
                if use_scale {
                    for i in 0..n {
                        let mut acc = 0.0f64;
                        for col in 0..k_done {
                            acc += y[col] * z_basis[col][i];
                        }
                        x_trial[i] += scale[i] * acc;
                    }
                } else {
                    for col in 0..k_done {
                        let yc = y[col];
                        let zc = &z_basis[col];
                        for i in 0..n {
                            x_trial[i] += yc * zc[i];
                        }
                    }
                }

                let trial_berr = compute_backward_error(mat, &x_trial, b, &mut ax_trial, a_inf);
                if trial_berr <= ir_tol {
                    x.copy_from_slice(&x_trial);
                    ax.copy_from_slice(&ax_trial);
                    best_berr = trial_berr;
                    converged = true;
                    break;
                }
                if j == m - 1 || h_next <= 1e-15 * beta {
                    if est_res < 0.99 * beta || trial_berr < best_berr {
                        x.copy_from_slice(&x_trial);
                        ax.copy_from_slice(&ax_trial);
                        if trial_berr < best_berr {
                            best_berr = trial_berr;
                        }
                    } else {
                        return (total_iters, best_berr);
                    }
                    break;
                }
            }
        }

        if converged {
            break;
        }
    }

    (total_iters, best_berr)
}

/// Opt-in factorization driver behind `PrecisionMode::MixedFp32Auto`:
/// - If `mode` is NOT `PrecisionMode::MixedFp32Auto`, runs pure FP64 `factor_multifrontal`.
/// - If `mode` is `PrecisionMode::MixedFp32Auto`, attempts FP32 `factor_multifrontal_f32`
///   when `is_fp32_worthwhile(sym)` holds (or when forced on small test matrices via
///   `factor_multifrontal_f32`), automatically falling back to FP64 on non-finite/zero pivots.
pub fn factor_with_precision_mode(
    mode: PrecisionMode,
    mat: &SymCscMatrix,
    sym: &SymbolicAnalysis,
    opts: &SolverOptions,
    pool: &DagThreadPool,
) -> Result<MixedFactor, SolverError> {
    if !is_mixed_fp32_auto(mode) || !is_fp32_worthwhile(sym) {
        return Ok(MixedFactor::Fp64(factor_multifrontal(
            mat, sym, opts, pool,
        )?));
    }

    match factor_multifrontal_f32(mat, sym, opts, pool) {
        Ok(f32_fac) => Ok(MixedFactor::Fp32(f32_fac)),
        Err(SolverError::NumericFailure(_)) => Ok(MixedFactor::Fp64(factor_multifrontal(
            mat, sym, opts, pool,
        )?)),
        Err(other) => Err(other),
    }
}

/// Solves $A x = b$ against a [`MixedFactor`], automatically upgrading `MixedFactor::Fp32` to
/// FP64 and re-solving if FP32+IR/FGMRES fails to reach `1e-12` backward error.
pub fn solve_mixed_auto(
    mat: &SymCscMatrix,
    factor: &mut MixedFactor,
    sym: &SymbolicAnalysis,
    b: &[f64],
    x: &mut [f64],
    opts: &SolverOptions,
    pool: &DagThreadPool,
) -> Result<(usize, f64), SolverError> {
    match factor {
        MixedFactor::Fp64(f64_fac) => {
            let (steps, berr) = solve_with_ir(mat, f64_fac, sym, b, x, opts);
            f64_fac.data.stats.ir_steps = steps;
            f64_fac.data.stats.backward_error = berr;
            Ok((steps, berr))
        }
        MixedFactor::Fp32(f32_fac) => {
            let (steps, berr) = solve_with_ir_f32(mat, f32_fac, sym, b, x, opts);
            if fp32_ir_converged(berr, opts.ir_tol) {
                f32_fac.data.stats.ir_steps = steps;
                f32_fac.data.stats.backward_error = berr;
                Ok((steps, berr))
            } else {
                // Automatic FP64 fallback when FP32 refinement fails to reach 1e-12.
                let mut f64_fac = factor_multifrontal(mat, sym, opts, pool)?;
                let (steps64, berr64) = solve_with_ir(mat, &f64_fac, sym, b, x, opts);
                f64_fac.data.stats.ir_steps = steps64;
                f64_fac.data.stats.backward_error = berr64;
                *factor = MixedFactor::Fp64(f64_fac);
                Ok((steps64, berr64))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbolic::analyze;

    #[test]
    fn test_gemm_f32_microkernels_32x8_and_48x8() {
        for kern in [Fp32Microkernel::K32x8, Fp32Microkernel::K48x8] {
            for &(m, n, k) in &[
                (7, 5, 2),
                (32, 8, 17),
                (48, 8, 19),
                (65, 23, 33),
                (96, 16, 128),
                (103, 25, 113),
            ] {
                let mut a = vec![0.0f32; m * k];
                let mut b = vec![0.0f32; n * k];
                for p in 0..k {
                    for i in 0..m {
                        a[p * m + i] = ((i * 13 + p * 7) % 19) as f32 * 0.1 - 0.9;
                    }
                    for j in 0..n {
                        b[p * n + j] = ((j * 11 + p * 5) % 17) as f32 * 0.1 - 0.8;
                    }
                }
                let mut c_got = vec![1.25f32; m * n];
                let mut c_ref = c_got.clone();
                gemm_nt_rect_sub_f32(kern, m, n, k, &a, m, &b, n, &mut c_got, m);
                for j in 0..n {
                    for p in 0..k {
                        let bp = b[p * n + j];
                        for i in 0..m {
                            c_ref[j * m + i] -= a[p * m + i] * bp;
                        }
                    }
                }
                for idx in 0..c_got.len() {
                    let err = (c_got[idx] - c_ref[idx]).abs();
                    assert!(
                        err < 1e-3,
                        "kern={kern:?} ({m},{n},{k}) idx={idx}: err={err}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_gemm_lower_sub_f32() {
        for kern in [Fp32Microkernel::K32x8, Fp32Microkernel::K48x8] {
            for &(m, k) in &[(67, 19), (149, 112)] {
                let a: Vec<f32> = (0..m * k).map(|i| ((i % 23) as f32) * 0.05 - 0.5).collect();
                let b: Vec<f32> = (0..m * k).map(|i| ((i % 19) as f32) * 0.04 - 0.3).collect();
                let mut c_got = vec![2.0f32; m * m];
                let mut c_ref = c_got.clone();
                gemm_nt_lower_sub_f32(kern, m, k, &a, m, &b, m, &mut c_got, m);
                for j in 0..m {
                    for p in 0..k {
                        let bp = b[p * m + j];
                        for i in j..m {
                            c_ref[j * m + i] -= a[p * m + i] * bp;
                        }
                    }
                }
                for j in 0..m {
                    for i in j..m {
                        let err = (c_got[j * m + i] - c_ref[j * m + i]).abs();
                        assert!(err < 1e-3, "lower ({m},{k}) ({i},{j}) err={err}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_trailing_schur_par_toplevel_and_nested_f32() {
        let pool = DagThreadPool::new(4);
        let (m, k) = (600, 110);
        let a: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17) % 29) as f32) * 0.02 - 0.25)
            .collect();
        let b: Vec<f32> = (0..m * k)
            .map(|i| (((i * 13) % 23) as f32) * 0.02 - 0.20)
            .collect();

        let mut c_ref = vec![1.5f32; m * m];
        gemm_nt_lower_sub_f32(Fp32Microkernel::K48x8, m, k, &a, m, &b, m, &mut c_ref, m);

        // TopLevel shared-pack parallel
        let mut c_top = vec![1.5f32; m * m];
        trailing_schur_update_f32(
            Fp32Microkernel::K48x8,
            m,
            k,
            &a,
            m,
            &b,
            m,
            &mut c_top,
            m,
            Some(ParDispatchF32::TopLevel(&pool)),
        );
        for j in 0..m {
            for i in j..m {
                let err = (c_top[j * m + i] - c_ref[j * m + i]).abs();
                assert!(err < 1e-3, "toplevel ({i},{j}) err={err}");
            }
        }

        // Nested inside execute_dag (equal-area slabs AND shared-pack nested)
        let c_nested = Mutex::new(vec![1.5f32; m * m]);
        let parent = [-1isize];
        let children_ptr = [0usize, 0];
        let children: [usize; 0] = [];
        let weights = [1.0f64];
        pool.execute_dag(1, &parent, &children_ptr, &children, &weights, |_| {
            let mut guard = c_nested.lock().unwrap();
            trailing_schur_update_f32(
                Fp32Microkernel::K48x8,
                m,
                k,
                &a,
                m,
                &b,
                m,
                &mut guard,
                m,
                Some(ParDispatchF32::Nested(&pool)),
            );
        });
        let c_nest = c_nested.into_inner().unwrap();
        for j in 0..m {
            for i in j..m {
                let err = (c_nest[j * m + i] - c_ref[j * m + i]).abs();
                assert!(err < 1e-3, "nested ({i},{j}) err={err}");
            }
        }
    }

    #[test]
    fn test_two_level_indefinite_front_and_ir_solve_f32() {
        // Build a 640x640 indefinite saddle-point-like sparse matrix that triggers 2-level
        // row-banded blocking (front >= 512), 2x2 pivots, delays, and FP64 IR convergence <= 1e-12.
        let n = 640usize;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            // Mix positive, negative, and tiny diagonals to force 1x1 + 2x2 + delayed pivots.
            let diag = if i % 17 == 0 {
                0.0
            } else if i % 3 == 0 {
                -4.0 - (i % 7) as f64 * 0.2
            } else {
                5.0 + (i % 11) as f64 * 0.15
            };
            if diag != 0.0 {
                rows.push(i);
                cols.push(i);
                vals.push(diag);
            }
            for step in [1usize, 3, 19, 64] {
                if i + step < n {
                    let v = if step == 1 && i % 17 == 0 {
                        2.5
                    } else {
                        0.25 / (step as f64).sqrt()
                    };
                    rows.push(i + step);
                    cols.push(i);
                    vals.push(v);
                }
            }
        }

        let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
        let opts = SolverOptions {
            num_threads: 4,
            precision_mode: PrecisionMode::MixedFp32Auto,
            ..Default::default()
        };
        let pool = DagThreadPool::new(4);
        let sym = analyze(&mat, &opts).unwrap();
        let fac32 = factor_multifrontal_f32(&mat, &sym, &opts, &pool).unwrap();
        let fac64 = factor_multifrontal(&mat, &sym, &opts, &pool).unwrap();
        assert_eq!(fac32.stats.inertia, fac64.stats.inertia);

        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let mut b = vec![0.0; n];
        mat.spmv(&x_true, &mut b);
        let mut x = vec![0.0; n];
        let (_steps, berr) = solve_with_ir_f32(&mat, &fac32, &sym, &b, &mut x, &opts);
        assert!(
            berr <= FP32_IR_TARGET_TOL,
            "expected GOLD FP64 backward error <= 1e-12, got {berr:.3e}"
        );
    }

    #[test]
    #[should_panic(expected = "c.len()")]
    fn test_gemm_nt_rect_sub_f32_panics_on_undersized_c() {
        let a = vec![1.0f32; 8];
        let b = vec![1.0f32; 8];
        let mut c = vec![0.0f32; 4]; // needs 4 * 4 = 16
        gemm_nt_rect_sub_f32(Fp32Microkernel::K48x8, 4, 4, 2, &a, 4, &b, 4, &mut c, 4);
    }

    #[test]
    #[should_panic(expected = "lda")]
    fn test_gemm_nt_lower_sub_f32_panics_on_bad_stride() {
        let a = vec![1.0f32; 16];
        let b = vec![1.0f32; 16];
        let mut c = vec![0.0f32; 16];
        gemm_nt_lower_sub_f32(Fp32Microkernel::K48x8, 4, 2, &a, 2, &b, 4, &mut c, 4);
    }
}
