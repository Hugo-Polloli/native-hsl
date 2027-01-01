//! Parallel bottom-up multifrontal symmetric indefinite $P A P^T = L D L^T$ factorization.
//!
//! Architecture:
//! - Per-thread reusable `FrontWorkspace` + `CbBufferPool` + hard OOM safety valve
//!   (`SolverError::OutOfMemory` on budget breach or fallible allocation failure, never aborting)
//!   + fast-path `cb.row_idx` elision.
//! - Equal-area triangular parallel AVX-512/AVX2 adaptive-NT lower-triangle zeroing,
//!   RLE hybrid `extend_add_fast_par` + race-free 2-pass `extend_add_general_par`, adaptive-NT
//!   `pack_cb_into_par`, and single-child `DirectDense` zero-pack / direct-compact reuse.
//! - Idle-aware nested non-root intra-front parallelism (`front_size >= 512` via
//!   `DagThreadPool::has_idle_workers` and `DagThreadPool::parallel_for_nested`) + top-down
//!   critical-path scheduling weights (`sym.cp_weight`).
//! - Small-matrix 1T gate (`total_flops < 2.0e6` executes sequentially inline with zero
//!   thread-pool wake latency).
//! - Same-`n` sparsity-pattern guard (`mat.values.len() == sym.nnz_lower &&
//!   mat.pattern_hash() == sym.pattern_hash` -> `SolverError::PatternMismatch`).

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::cell::RefCell;
use std::mem::size_of;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use super::rank::RankGuard;
use crate::SolverOptions;
use crate::kernel::dense_ldlt::{
    PivotHintRef, SMALL_FAST_MAX, factor_front_partial_in_place_with_gamma,
    factor_front_small_buffered,
};
use crate::kernel::{SimdLevel, active_simd_level};
use crate::matrix::{SolverError, SymCscMatrix};
use crate::numeric::compact::{
    CompactFactor, CompactWorkspace, PivotSequenceCache, factor_compact_reuse, is_compact_eligible,
};
use crate::parallel::dag_pool::DagThreadPool;
use crate::symbolic::assembly::SymbolicAnalysis;

/// Exact inertia (counts of positive, negative, and zero eigenvalues) of a symmetric matrix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inertia {
    pub positive: usize,
    pub negative: usize,
    pub zero: usize,
}

/// Factorization and solve statistics returned by `NativeHslSolver`.
#[derive(Clone, Debug, Default)]
pub struct FactorStats {
    pub n: usize,
    pub nnz_a: usize,
    pub nnz_l: usize,
    pub num_supernodes: usize,
    pub max_front_size: usize,
    pub num_2x2_pivots: usize,
    pub num_delayed_pivots: usize,
    pub num_zero_pivots: usize,
    pub num_static_reg: usize,
    pub inertia: Inertia,
    pub symbolic_ms: f64,
    pub factor_ms: f64,
    pub solve_ms: f64,
    pub ir_steps: usize,
    pub backward_error: f64,
}

/// Stored numeric factor data for a single supernode front `s`.
#[derive(Clone, Debug)]
pub struct FrontFactorData {
    /// Global permuted row indices of this front (`len == front_size`), AFTER `local_perm` is applied.
    /// First `nelim` entries are the eliminated permuted columns in elimination order;
    /// remaining `front_size - nelim` entries are the update + delayed rows.
    pub front_rows: Vec<usize>,
    /// Number of columns actually eliminated in this front.
    pub nelim: usize,
    /// Total dimension of this frontal matrix (eliminated + delayed + update rows).
    pub front_size: usize,
    /// Column-major `front_size x nelim` factor panel (unit lower triangular in top `nelim x nelim`,
    /// full `L21` below).
    pub l_panel: Vec<f64>,
    /// Diagonal entries of `D` (`len == nelim`).
    pub d_diag: Vec<f64>,
    /// Subdiagonal entries of 2x2 pivot blocks in `D` (`len == nelim`).
    pub d_sub: Vec<f64>,
    /// Pivot descriptors (`len == nelim`): `1` for 1x1, `2` for first col of 2x2,
    /// `-2` for second col of 2x2, `0` for zero pivot.
    pub pivot_type: Vec<i8>,
}

impl FrontFactorData {
    #[inline]
    fn empty() -> Self {
        Self {
            front_rows: Vec::new(),
            nelim: 0,
            front_size: 0,
            l_panel: Vec::new(),
            d_diag: Vec::new(),
            d_sub: Vec::new(),
            pivot_type: Vec::new(),
        }
    }
}

/// Reusable numeric factorization buffers persisted across repeated IPM `refactor_values()`
/// and same-pattern `factor()` calls to eliminate steady-state heap allocations and Windows
/// `VirtualFree` TLB shootdowns.
#[derive(Default)]
pub struct FactorBufferRecycle {
    analysis_id: u64,
    fronts: Vec<FrontFactorData>,
    compact: CompactFactor,
    compact_ws: CompactWorkspace,
    scale: Vec<f64>,
    cached_scale: Vec<f64>,
    has_cached_scale: bool,
    scale_row_inf: Vec<f64>,
    scale_coverage: crate::matrix::balance::Coverage,
    pivot_cache: PivotSequenceCache,
    prev_delayed: usize,
    perm_vals: Vec<f64>,
    perm_scale: Vec<f64>,
    contribs: Vec<Option<ChildHandoff>>,
    stats_slots: Vec<LocalFrontStats>,
    is_deferred_root: Vec<bool>,
    deferred_roots: Vec<usize>,
}

impl FactorBufferRecycle {
    /// Create an empty reusable buffer bundle.
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }

    /// Stash prior `NumericFactor` factor fronts, compact arena, and scale vector for zero-alloc reuse.
    #[inline]
    pub fn stash_numeric(&mut self, prev: NumericFactor) {
        self.bind(prev.analysis_id);
        let prev = prev.data;
        self.fronts = prev.fronts;
        if let Some(c) = prev.compact {
            self.compact = c;
        }
        self.scale = prev.scale;
    }

    // Row identities in a replay refer to the previous permuted
    // analysis. A public caller can reuse this buffer across analyses.
    fn bind(&mut self, id: u64) {
        if self.analysis_id != id {
            if self.analysis_id != 0 {
                self.clear();
            }
            self.analysis_id = id;
        }
    }

    /// Release all cached buffers (called when symbolic analysis changes or on OOM).
    pub fn clear(&mut self) {
        *self = Self::default();
    }
}

static NEXT_FACTOR_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
pub(crate) fn next_factor_id() -> u64 {
    let id = NEXT_FACTOR_ID.fetch_add(1, Ordering::Relaxed);
    if id == 0 {
        NEXT_FACTOR_ID.fetch_add(1, Ordering::Relaxed)
    } else {
        id
    }
}

/// Complete multifrontal numeric $L D L^T$ factorization.
/// The index arrays and panel dimensions are immutable after construction.
/// A cloned factor shares the same safe solve-plan identity.
///
/// ```compile_fail
/// fn corrupt(mut f: native_hsl::NumericFactor) {
///     f.fronts[0].front_rows[0] = usize::MAX;
/// }
/// ```
///
/// ```compile_fail
/// fn change_dimension(mut f: native_hsl::NumericFactor) {
///     f.n = 0;
/// }
/// ```
#[derive(Clone, Debug)]
pub struct NumericFactor {
    pub(crate) factor_id: u64,
    pub(crate) analysis_id: u64,
    pub(crate) effective_u: f64,
    pub(crate) data: NumericFactorData,
}

impl std::ops::Deref for NumericFactor {
    type Target = NumericFactorData;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl NumericFactor {
    #[inline]
    pub(crate) fn check_symbolic(&self, sym: &SymbolicAnalysis) {
        assert_eq!(self.n, sym.n, "factor and analysis dimensions differ");
        assert_eq!(
            self.analysis_id, sym.id,
            "factor and symbolic dimensions or assembly trees differ"
        );
    }
}

/// Read-only panels, scaling, and diagnostics of a numeric factor.
#[derive(Clone, Debug)]
pub struct NumericFactorData {
    /// Number of variables in this factorization.
    pub n: usize,
    /// Diagonal Ruiz equilibration scaling (`len == n`, all `1.0` if scaling disabled).
    pub scale: Vec<f64>,
    /// Per-supernode factor data (`len == num_sn`), indexed by supernode id `s`.
    /// Empty when [`Self::compact`] is `Some` (narrow-band fast path).
    pub fronts: Vec<FrontFactorData>,
    /// Flat-arena compact factor used automatically for narrow-treewidth / 1D-chain matrices.
    pub compact: Option<CompactFactor>,
    /// Aggregated factorization statistics and exact inertia.
    pub stats: FactorStats,
}

// ============================================================================
// Tuning Constants & Thresholds
// ============================================================================

/// Default hard upper limit on any single frontal matrix (`front_size^2 * 8` bytes): 4 GiB.
pub const DEFAULT_MAX_FRONT_BYTES: usize = 4 * 1024 * 1024 * 1024;

/// P3 small-matrix 1T gate: below 2.0e6 total symbolic FLOPs, execute sequentially inline
/// to eliminate 8-thread wake/join latency on tiny matrices (`< 5k`).
pub const SMALL_MATRIX_1T_FLOP_THRESHOLD: f64 = 2.0e6;

/// Minimum root front size to defer to the caller thread for full top-level intra-front parallelism.
pub const INTRA_FRONT_PAR_THRESHOLD: usize = 256;

/// Minimum non-root front size to engage idle-aware nested intra-front parallelism.
pub const NONROOT_NESTED_PAR_THRESHOLD: usize = 384;

/// Minimum front dimension `m` to parallelize lower-triangle zeroing.
const PAR_ZERO_THRESHOLD: usize = 256;

/// Minimum contribution-block dimension `cb_size` to parallelize `extend_add` and `pack_cb`.
const PAR_CB_THRESHOLD: usize = 256;

/// Minimum contiguous run length in `rel_map` to dispatch contiguous AVX-512/AVX2 `vaddpd`.
const CONTIG_RUN_MIN: usize = 8;

/// Adaptive L3-residency byte threshold (80 MiB) on Zen 5 (96 MiB L3):
/// - `<= 80 MiB`: temporal AVX-512 stores (`vmovupd`) keep front warm in L3.
/// - `> 80 MiB`: streaming non-temporal AVX-512 stores (`vmovntpd`) eliminate DRAM RFO traffic.
const DEFAULT_NT_THRESHOLD_BYTES: usize = 80 * 1024 * 1024;

/// Minimum contribution-block size to use single-child `DirectDense` zero-pack handoff.
const DIRECT_REUSE_THRESHOLD: usize = 512;

/// Start shared recycling where the per-worker free list stops.
const CB_POOL_MIN_ELEMS: usize = TLS_CB_FREELIST_MAX_BYTES / size_of::<f64>();

/// Maximum total packed capacity (512 MiB) cached during one factorization.
const CB_POOL_MAX_ELEMS: usize = 64 * 1024 * 1024;

/// Maximum small CB buffer size (128 KiB) recycled in per-thread `FrontWorkspace::cb_freelist`.
const TLS_CB_FREELIST_MAX_BYTES: usize = 128 * 1024;

/// Maximum cached buffers per thread in `FrontWorkspace::cb_freelist`.
const TLS_CB_FREELIST_CAP: usize = 8;

/// Number of consecutive small fronts before shrinking an oversized per-thread front buffer.
const SHRINK_COOLDOWN_FRONTS: usize = 12;

/// Maximum total bytes retained across `factor()` calls in global CB / large-front caches.
/// Keeps RSS strictly bounded (releasing huge fronts like `sparsine` immediately) while
/// eliminating Windows `VirtualFree` TLB shootdowns and demand-zero page faults on repeated
/// medium/large factorizations.
const GLOBAL_CB_CACHE_MAX_BYTES: usize = 128 * 1024 * 1024;
const GLOBAL_LARGE_FRONT_CACHE_MAX_BYTES: usize = 256 * 1024 * 1024;
const CALLER_ROOT_RETAIN_MAX_BYTES: usize = 64 * 1024 * 1024;

// ============================================================================
// Safe Encapsulated Disjoint-Slot Container (Zero Per-Supernode Mutexes)
// ============================================================================

/// Cached `NATIVE_HSL_PROFILE` environment flag (zero syscall per factorization call).
static PROFILE_ENABLED: OnceLock<bool> = OnceLock::new();

#[inline]
fn profile_enabled() -> bool {
    *PROFILE_ENABLED.get_or_init(|| std::env::var_os("NATIVE_HSL_PROFILE").is_some())
}

/// Minimum `nnz` to parallelize fused equilibration + permuted CSC scatter.
const PAR_SCATTER_NNZ_THRESHOLD: usize = 48_000;

/// Disjoint-index parallel vector wrapper allowing zero-allocation ownership transfer
/// into and out of parallel DAG execution without per-slot mutexes or wrapper `Vec` copies.
///
/// # Safety contract
/// In the multifrontal elimination-tree DAG, every supernode `s in 0..num_sn` is executed
/// at most once:
/// - Only task `s` writes `fronts_slots[s]` and `stats_slots[s]`. Its unique
///   parent can read the completed front after the dependency release below,
///   including its delayed row indices. The caller collects all slots after
///   `execute_dag` joins the workers.
/// - `contribs[s]` is written exclusively by task `s` before returning; `execute_dag`'s
///   `AcqRel` dependency release establishes a happens-before edge before `s`'s unique parent
///   (or a deferred root after `execute_dag` joins) takes `contribs[s]`.
struct DisjointVec<T> {
    ptr: *mut T,
    len: usize,
    cap: usize,
}

// SAFETY: `DisjointVec<T>` uniquely owns its backing `Vec<T>` allocation; callers guarantee
// strictly disjoint per-index access across threads and DAG happens-before synchronization.
unsafe impl<T: Send> Send for DisjointVec<T> {}
unsafe impl<T: Send> Sync for DisjointVec<T> {}

impl<T> DisjointVec<T> {
    #[inline]
    fn from_vec(mut vec: Vec<T>) -> Self {
        let ptr = vec.as_mut_ptr();
        let len = vec.len();
        let cap = vec.capacity();
        std::mem::forget(vec);
        Self { ptr, len, cap }
    }

    /// Returns a mutable reference to slot `idx`.
    ///
    /// # Safety
    /// Caller must guarantee `idx < self.len` and exclusive access to `idx`
    /// (no concurrent reads or writes on any thread).
    #[inline(always)]
    #[allow(clippy::mut_from_ref)]
    unsafe fn slot_mut(&self, idx: usize) -> &mut T {
        debug_assert!(idx < self.len);
        unsafe { &mut *self.ptr.add(idx) }
    }

    /// Writes `val` to slot `idx`.
    ///
    /// # Safety
    /// Caller must guarantee `idx < self.len` and exclusive access to `idx`.
    #[inline(always)]
    unsafe fn write(&self, idx: usize, val: T) {
        debug_assert!(idx < self.len);
        unsafe {
            *self.ptr.add(idx) = val;
        }
    }

    /// # Safety
    /// The indexed task must have completed. No writer may access its slot
    /// again while the returned reference is live.
    #[inline]
    unsafe fn completed(&self, idx: usize) -> &T
    where
        T: Sync,
    {
        debug_assert!(idx < self.len);
        unsafe { &*self.ptr.add(idx) }
    }

    /// Takes the value out of slot `idx`, replacing it with `T::default()`.
    ///
    /// # Safety
    /// Caller must guarantee `idx < self.len` and exclusive access to `idx`,
    /// strictly happening-after any write.
    #[inline(always)]
    unsafe fn take(&self, idx: usize) -> T
    where
        T: Default,
    {
        debug_assert!(idx < self.len);
        unsafe { std::mem::take(&mut *self.ptr.add(idx)) }
    }

    /// Reconstructs the owned `Vec<T>` after all parallel work has joined (O(1), zero alloc).
    #[inline]
    fn into_vec(self) -> Vec<T> {
        let ptr = self.ptr;
        let len = self.len;
        let cap = self.cap;
        std::mem::forget(self);
        // SAFETY: `(ptr, len, cap)` came from `from_vec`, all elements remain initialized,
        // and `self` is forgotten so `Drop` will not double-free.
        unsafe { Vec::from_raw_parts(ptr, len, cap) }
    }
}

impl<T> Drop for DisjointVec<T> {
    fn drop(&mut self) {
        // SAFETY: Panic-safe reclamation if `into_vec` was not called.
        unsafe {
            drop(Vec::from_raw_parts(self.ptr, self.len, self.cap));
        }
    }
}

// ============================================================================
// Safe Send+Sync Raw Pointer Wrappers & Parallel Dispatch Helper
// ============================================================================

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f64);

// SAFETY: Callers guarantee strictly disjoint column / packed ranges per task.
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}

impl SyncMutPtr {
    #[inline(always)]
    fn as_ptr(self) -> *mut f64 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SyncConstPtr(*const f64);

// SAFETY: Read-only shared pointer valid for the duration of synchronous `parallel_for*`.
unsafe impl Send for SyncConstPtr {}
unsafe impl Sync for SyncConstPtr {}

impl SyncConstPtr {
    #[inline(always)]
    fn as_ptr(self) -> *const f64 {
        self.0
    }
}

/// Dispatch mode distinguishing top-level (deferred root / single-sn) from nested in-DAG workers.
#[derive(Clone, Copy)]
enum ParDispatch<'a> {
    TopLevel(&'a DagThreadPool),
    Nested(&'a DagThreadPool),
}

impl<'a> ParDispatch<'a> {
    #[inline]
    fn pool(self) -> &'a DagThreadPool {
        match self {
            ParDispatch::TopLevel(p) | ParDispatch::Nested(p) => p,
        }
    }

    #[inline]
    fn num_threads(self) -> usize {
        self.pool().num_threads()
    }

    /// Idle-aware parallelism gate:
    /// - `TopLevel`: parallelizes whenever `work_dim >= min_dim && num_threads > 1`.
    /// - `Nested`: parallelizes non-root fronts with `front_size >= 512` only when
    ///   `pool.has_idle_workers()` (or `work_dim >= 1024`), preventing sync overhead on
    ///   wide saturated trees (`filter3D`) while harvesting idle cores on spine fronts.
    #[inline]
    fn should_parallelize(self, work_dim: usize, min_dim: usize) -> bool {
        let p = self.pool();
        if p.num_threads() <= 1 || work_dim < min_dim {
            return false;
        }
        match self {
            ParDispatch::TopLevel(_) => true,
            ParDispatch::Nested(_) => {
                work_dim >= NONROOT_NESTED_PAR_THRESHOLD
                    && (work_dim >= 1024 || p.has_idle_workers())
            }
        }
    }

    #[inline]
    fn is_nested(self) -> bool {
        matches!(self, ParDispatch::Nested(_))
    }

    /// Returns `Some(pool)` for `factor_front_partial_in_place` when intra-front Schur
    /// parallelism is eligible for a front of dimension `front_size`.
    ///
    /// For `Nested`, passing `Some(p)` for `front_size >= NONROOT_NESTED_PAR_THRESHOLD` allows
    /// `dense_ldlt` to re-check `p.has_idle_workers()` dynamically before each panel/Schur flush,
    /// harvesting workers that become idle midway through a large spine front.
    #[inline]
    fn dense_pool_for(self, front_size: usize) -> Option<&'a DagThreadPool> {
        let p = self.pool();
        if p.num_threads() <= 1 {
            return None;
        }
        match self {
            ParDispatch::TopLevel(_) => {
                if front_size >= INTRA_FRONT_PAR_THRESHOLD {
                    Some(p)
                } else {
                    None
                }
            }
            ParDispatch::Nested(_) => {
                if front_size >= NONROOT_NESTED_PAR_THRESHOLD {
                    Some(p)
                } else {
                    None
                }
            }
        }
    }

    #[inline]
    fn parallel_for<F: Fn(usize) + Sync>(self, count: usize, f: F) {
        match self {
            ParDispatch::TopLevel(p) => p.parallel_for(count, f),
            ParDispatch::Nested(p) => p.parallel_for_nested(count, f),
        }
    }
}

// ============================================================================
// 64-Byte Aligned Fallible Front Buffer & Recycling Pools
// ============================================================================

/// 64-byte aligned, fallible, reusable dense frontal matrix buffer.
///
/// Reusing pre-faulted allocations eliminates Windows `VirtualAlloc` demand-zero page faults
/// and `VirtualFree` cross-core TLB shootdowns, while enforcing `max_front_bytes` and returning
/// `SolverError::OutOfMemory` instead of aborting the process.
struct AlignedFrontBuffer {
    ptr: NonNull<f64>,
    len: usize,
    cap: usize,
}

// SAFETY: `AlignedFrontBuffer` uniquely owns its heap allocation of `f64`.
unsafe impl Send for AlignedFrontBuffer {}
unsafe impl Sync for AlignedFrontBuffer {}

impl AlignedFrontBuffer {
    const ALIGN: usize = 64;

    #[inline]
    fn new() -> Self {
        Self {
            ptr: NonNull::dangling(),
            len: 0,
            cap: 0,
        }
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.cap
    }

    #[inline]
    fn capacity_bytes(&self) -> usize {
        self.cap.saturating_mul(size_of::<f64>())
    }

    /// Ensures capacity for at least `needed` initialized elements (zero-initialized on initial
    /// allocation so `as_slice()` / `as_mut_slice()` never expose uninitialized memory), enforcing
    /// `max_front_bytes` and returning `SolverError::OutOfMemory` on budget breach or OS OOM.
    fn try_ensure_len(&mut self, needed: usize, max_front_bytes: usize) -> Result<(), SolverError> {
        let req_bytes = needed.checked_mul(size_of::<f64>()).ok_or_else(|| {
            SolverError::OutOfMemory(format!(
                "frontal buffer byte count overflow for {needed} f64 elements"
            ))
        })?;
        if req_bytes > max_front_bytes {
            return Err(SolverError::OutOfMemory(format!(
                "front memory budget exceeded: {:.2} MiB > limit {:.2} MiB",
                (req_bytes as f64) / (1024.0 * 1024.0),
                (max_front_bytes as f64) / (1024.0 * 1024.0),
            )));
        }

        if needed > self.cap {
            // Round up to a multiple of 8 f64s (64 bytes), capped to `max_front_bytes`.
            let max_elems = max_front_bytes / size_of::<f64>();
            let grown = self
                .cap
                .saturating_add((self.cap / 2).min(CALLER_ROOT_RETAIN_MAX_BYTES / size_of::<f64>()))
                .max(needed)
                .min(max_elems);
            let mut new_cap = (grown.saturating_add(7)) & !7;
            if new_cap > max_elems {
                new_cap = needed;
            }
            if new_cap < needed {
                new_cap = needed;
            }
            let alloc_bytes = new_cap.checked_mul(size_of::<f64>()).ok_or_else(|| {
                SolverError::OutOfMemory("frontal buffer layout size overflow".into())
            })?;
            let layout = Layout::from_size_align(alloc_bytes, Self::ALIGN).map_err(|e| {
                SolverError::OutOfMemory(format!("invalid frontal buffer layout: {e}"))
            })?;
            // The caller overwrites the active triangle. Release the old
            // scratch allocation before asking the OS to commit a larger
            // one, otherwise a single growing front can hold two GiB slabs.
            self.shrink_to(0);
            let raw = unsafe { alloc_zeroed(layout) as *mut f64 };
            let Some(new_ptr) = NonNull::new(raw) else {
                return Err(SolverError::OutOfMemory(format!(
                    "allocator OOM requesting {:.2} MiB for frontal matrix",
                    (alloc_bytes as f64) / (1024.0 * 1024.0)
                )));
            };

            self.ptr = new_ptr;
            self.cap = new_cap;
        }
        self.len = needed;
        Ok(())
    }

    fn shrink_to(&mut self, max_elems: usize) {
        if self.cap <= max_elems {
            return;
        }
        if self.cap > 0 {
            let old_layout = Layout::from_size_align(self.cap * size_of::<f64>(), Self::ALIGN)
                .expect("AlignedFrontBuffer shrink layout valid");
            unsafe {
                dealloc(self.ptr.as_ptr() as *mut u8, old_layout);
            }
        }
        self.ptr = NonNull::dangling();
        self.len = 0;
        self.cap = 0;
    }

    #[inline]
    fn as_slice(&self) -> &[f64] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [f64] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl Drop for AlignedFrontBuffer {
    fn drop(&mut self) {
        self.shrink_to(0);
    }
}

static GLOBAL_CB_POOL: Mutex<Vec<Vec<f64>>> = Mutex::new(Vec::new());
static GLOBAL_LARGE_FRONT_POOL: Mutex<Vec<AlignedFrontBuffer>> = Mutex::new(Vec::new());

/// Shared recycling for packed contribution blocks above the thread-local limit.
struct CbBufferPool {
    buffers: Mutex<Vec<Vec<f64>>>,
    max_cached: usize,
}

impl CbBufferPool {
    fn new(max_cached: usize, seed: bool) -> Self {
        let seeded = if seed {
            let mut global = GLOBAL_CB_POOL.lock().unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *global)
        } else {
            Vec::new()
        };
        Self {
            buffers: Mutex::new(seeded),
            max_cached,
        }
    }

    fn return_to_global(self) {
        let local = self.buffers.into_inner().unwrap_or_else(|e| e.into_inner());
        if local.is_empty() {
            return;
        }
        let mut global = GLOBAL_CB_POOL.lock().unwrap_or_else(|e| e.into_inner());
        let mut total_bytes: usize = global
            .iter()
            .map(|v| v.capacity().saturating_mul(size_of::<f64>()))
            .sum();
        for mut buf in local {
            let bytes = buf.capacity().saturating_mul(size_of::<f64>());
            if global.len() < self.max_cached
                && bytes <= GLOBAL_CB_CACHE_MAX_BYTES
                && total_bytes.saturating_add(bytes) <= GLOBAL_CB_CACHE_MAX_BYTES
            {
                buf.clear();
                total_bytes += bytes;
                global.push(buf);
            }
        }
    }

    fn try_acquire_with_capacity(&self, req_len: usize) -> Result<Vec<f64>, SolverError> {
        if req_len >= CB_POOL_MIN_ELEMS {
            let mut pool = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            let mut best_idx = None;
            let mut best_cap = usize::MAX;
            let max_ok = req_len.saturating_mul(5) / 2;
            for (i, v) in pool.iter().enumerate() {
                let cap = v.capacity();
                if cap >= req_len && cap <= max_ok && cap < best_cap {
                    best_cap = cap;
                    best_idx = Some(i);
                }
            }
            if let Some(i) = best_idx {
                let mut v = pool.swap_remove(i);
                v.clear();
                return Ok(v);
            }
        }

        let mut v = Vec::new();
        // Nearby separators often differ by just a handful of rows. Round
        // larger requests to 64 KiB so a slightly wider sibling can reuse one.
        let capacity = if (CB_POOL_MIN_ELEMS..=CB_POOL_MAX_ELEMS).contains(&req_len) {
            req_len.next_multiple_of(64 * 1024 / size_of::<f64>())
        } else {
            req_len
        };
        v.try_reserve_exact(capacity).map_err(|_| {
            SolverError::OutOfMemory(format!(
                "allocator OOM for contribution block ({:.2} MiB)",
                (req_len as f64 * 8.0) / (1024.0 * 1024.0)
            ))
        })?;
        Ok(v)
    }

    fn release(&self, mut buf: Vec<f64>) {
        let cap = buf.capacity();
        if (CB_POOL_MIN_ELEMS..=CB_POOL_MAX_ELEMS).contains(&cap) {
            let mut pool = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < self.max_cached
                && pool.iter().map(Vec::capacity).sum::<usize>() <= CB_POOL_MAX_ELEMS - cap
            {
                buf.clear();
                pool.push(buf);
            }
        }
    }
}

/// Small thread-safe recycling pool of `AlignedFrontBuffer`s for single-child `DirectDense`
/// ping-pong reuse across large separator spines.
struct LargeFrontPool {
    buffers: Mutex<Vec<AlignedFrontBuffer>>,
    // Keep at most one oversized scratch allocation during this call.
    // It must never escape to long-lived worker TLS or the global cache.
    large: Mutex<Option<AlignedFrontBuffer>>,
    max_cached: usize,
}

impl LargeFrontPool {
    fn new(max_cached: usize, seed: bool) -> Self {
        let seeded = if seed {
            let mut global = GLOBAL_LARGE_FRONT_POOL
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            std::mem::take(&mut *global)
        } else {
            Vec::new()
        };
        Self {
            buffers: Mutex::new(seeded),
            large: Mutex::new(None),
            max_cached,
        }
    }

    fn return_to_global(self) {
        let local = self.buffers.into_inner().unwrap_or_else(|e| e.into_inner());
        if local.is_empty() {
            return;
        }
        let mut global = GLOBAL_LARGE_FRONT_POOL
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut total_bytes: usize = global.iter().map(|b| b.capacity_bytes()).sum();
        for buf in local {
            let bytes = buf.capacity_bytes();
            if global.len() < self.max_cached
                && bytes <= GLOBAL_LARGE_FRONT_CACHE_MAX_BYTES
                && total_bytes.saturating_add(bytes) <= GLOBAL_LARGE_FRONT_CACHE_MAX_BYTES
            {
                total_bytes += bytes;
                global.push(buf);
            }
        }
    }

    fn acquire(&self, min_elems: usize) -> Option<AlignedFrontBuffer> {
        if min_elems > CALLER_ROOT_RETAIN_MAX_BYTES / size_of::<f64>() {
            // The caller grows a smaller lease after releasing its old
            // allocation. Even a growing chain needs just one large slab.
            return self.large.lock().unwrap_or_else(|e| e.into_inner()).take();
        }
        let mut pool = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
        let mut best_idx = None;
        let mut best_cap = usize::MAX;
        let max_ok = min_elems.saturating_mul(3);
        for (i, b) in pool.iter().enumerate() {
            let cap = b.capacity();
            if cap >= min_elems && cap <= max_ok && cap < best_cap {
                best_cap = cap;
                best_idx = Some(i);
            }
        }
        best_idx.map(|i| pool.swap_remove(i))
    }

    fn release(&self, buf: AlignedFrontBuffer) {
        let bytes = buf.capacity_bytes();
        if bytes > CALLER_ROOT_RETAIN_MAX_BYTES {
            let mut slot = self.large.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_none_or(|old| old.capacity_bytes() < bytes) {
                let old = slot.replace(buf);
                drop(slot);
                drop(old);
            }
        } else if bytes >= 1024 * 1024 {
            let mut pool = self.buffers.lock().unwrap_or_else(|e| e.into_inner());
            if pool.len() < self.max_cached
                && pool
                    .iter()
                    .map(AlignedFrontBuffer::capacity_bytes)
                    .sum::<usize>()
                    <= 2 * GLOBAL_LARGE_FRONT_CACHE_MAX_BYTES - bytes
            {
                pool.push(buf);
            }
        }
    }
}

/// Representation of a child's Schur complement handed off to its parent.
enum ChildHandoff {
    /// Standard packed lower-triangular contribution block.
    Packed {
        /// Packed lower triangle followed by the cancellation bounds, one per row.
        data: Vec<f64>,
        size: usize,
        num_delayed: usize,
    },
    /// Transfer the dense allocation to the parent without packing.
    DirectDense {
        buf: AlignedFrontBuffer,
        /// Per-row accumulated diagonal cancellation magnitude (`len == size`).
        gamma: Vec<f64>,
        ld: usize,
        nelim: usize,
        size: usize,
    },
}

// Resolve row identities on the worker that owns the front. Incoming
// delayed columns can change order, count or identity across refactors.
// Compact arenas and per-front storage keep the same permutation and
// pivot tags, with different index widths.
#[derive(Default)]
pub(super) struct PivotReplay {
    delayed: Vec<(usize, usize)>,
    order: Vec<u16>,
    kind: Vec<i8>,
}

impl PivotReplay {
    fn capture(
        &mut self,
        old: &FrontFactorData,
        first: usize,
        base: usize,
        target: usize,
        size: usize,
    ) {
        self.capture_rows(
            old.front_rows.iter().copied(),
            &old.pivot_type,
            first,
            base,
            target,
            size,
        );
    }

    pub(super) fn capture_rows(
        &mut self,
        rows: impl ExactSizeIterator<Item = usize>,
        pivots: &[i8],
        first: usize,
        base: usize,
        target: usize,
        size: usize,
    ) {
        self.kind.clear();
        if target < 2
            || target > u16::MAX as usize
            || rows.len() != size
            || pivots.is_empty()
            || pivots.len() > target
            || pivots.contains(&0)
        {
            return;
        }
        self.delayed.clear();
        self.order.clear();
        for (position, r) in rows.take(target).enumerate() {
            if (first..first + base).contains(&r) {
                self.order.push((r - first) as u16);
            } else {
                self.delayed.push((r, position));
                self.order.push(0);
            }
        }
        if self.delayed.len() != target - base {
            return;
        }
        self.delayed.sort_unstable_by_key(|&(r, _)| r);
        self.kind.extend_from_slice(pivots);
        // A zero marks the end of replay, never a request to repeat a
        // delay. The remaining columns go through normal threshold pivoting.
        self.kind.resize(target, 0);
    }

    pub(super) fn hint(&mut self, incoming: &[usize]) -> Option<PivotHintRef<'_>> {
        if self.kind.is_empty() || self.delayed.len() != incoming.len() {
            return None;
        }
        let base = self.kind.len() - incoming.len();
        for (j, &r) in incoming.iter().enumerate() {
            let at = self.delayed.binary_search_by_key(&r, |&(v, _)| v).ok()?;
            self.order[self.delayed[at].1] = (base + j) as u16;
        }
        let permuted = self.order.iter().enumerate().any(|(i, &r)| i != r as usize);
        Some(PivotHintRef {
            col_order: if permuted { &self.order } else { &[] },
            pivot_type: &self.kind,
        })
    }
}

/// Per-thread reusable scratch arena eliminating hot-loop heap allocations.
struct FrontWorkspace {
    assembly_error: crate::numeric::compact::AssemblyError,
    front: AlignedFrontBuffer,
    front_gamma: Vec<f64>,
    replay: PivotReplay,
    child_delayed_offsets: Vec<usize>,
    map_buf: Vec<usize>,
    child_blocks: Vec<(usize, ChildHandoff)>,
    cb_freelist: Vec<Vec<f64>>,
    soft_retain_bytes: usize,
    oversized_idle_fronts: usize,
    last_front_bytes: usize,
}

impl Default for FrontWorkspace {
    fn default() -> Self {
        Self::new(8 * 1024 * 1024)
    }
}

impl FrontWorkspace {
    fn new(soft_retain_bytes: usize) -> Self {
        Self {
            assembly_error: Default::default(),
            front: AlignedFrontBuffer::new(),
            front_gamma: Vec::new(),
            replay: PivotReplay::default(),
            child_delayed_offsets: Vec::new(),
            map_buf: Vec::new(),
            child_blocks: Vec::new(),
            cb_freelist: Vec::with_capacity(TLS_CB_FREELIST_CAP),
            soft_retain_bytes,
            oversized_idle_fronts: 0,
            last_front_bytes: 0,
        }
    }

    #[inline]
    fn configure(&mut self, soft_retain_bytes: usize) {
        self.soft_retain_bytes = soft_retain_bytes;
    }

    fn prepare_front(
        &mut self,
        front_size: usize,
        max_front_bytes: usize,
        large_front_pool: &LargeFrontPool,
    ) -> Result<bool, SolverError> {
        let front_elems = front_size.checked_mul(front_size).ok_or_else(|| {
            SolverError::OutOfMemory(format!("front_size={front_size} overflows usize"))
        })?;
        let front_bytes = front_elems.checked_mul(size_of::<f64>()).ok_or_else(|| {
            SolverError::OutOfMemory(format!("front_size={front_size} byte size overflows"))
        })?;
        if front_bytes > max_front_bytes {
            return Err(SolverError::OutOfMemory(format!(
                "front memory budget exceeded: front_size={front_size} requires {:.2} MiB > limit {:.2} MiB",
                (front_bytes as f64) / (1024.0 * 1024.0),
                (max_front_bytes as f64) / (1024.0 * 1024.0),
            )));
        }

        self.last_front_bytes = front_bytes;
        if front_bytes > self.soft_retain_bytes {
            self.oversized_idle_fronts = 0;
        }

        // If our local buffer is too small, try borrowing a pre-faulted buffer from `LargeFrontPool`.
        if self.front.capacity() < front_elems && front_bytes >= 1024 * 1024 {
            if let Some(pooled) = large_front_pool.acquire(front_elems) {
                let old = std::mem::replace(&mut self.front, pooled);
                large_front_pool.release(old);
            } else if self.front.capacity_bytes() >= 1024 * 1024 {
                // Growing a worker's slab would free it even when the next
                // ready subtree has a front of the same size.
                large_front_pool.release(std::mem::replace(
                    &mut self.front,
                    AlignedFrontBuffer::new(),
                ));
            }
        }

        // Only a fresh alloc_zeroed is known to be clean. Pooled slabs and
        // growth within retained capacity can expose old factor entries.
        let fresh = self.front.capacity() < front_elems;
        self.front.try_ensure_len(front_elems, max_front_bytes)?;
        Ok(fresh)
    }

    #[inline]
    fn acquire_cb_buf(
        &mut self,
        needed: usize,
        cb_pool: &CbBufferPool,
    ) -> Result<Vec<f64>, SolverError> {
        if needed < CB_POOL_MIN_ELEMS {
            if let Some(pos) = self
                .cb_freelist
                .iter()
                .enumerate()
                .filter(|(_, v)| {
                    v.capacity() >= needed && v.capacity() <= needed.saturating_mul(4).max(256)
                })
                .min_by_key(|(_, v)| v.capacity())
                .map(|(idx, _)| idx)
            {
                let mut buf = self.cb_freelist.swap_remove(pos);
                buf.clear();
                return Ok(buf);
            }
        }
        cb_pool.try_acquire_with_capacity(needed)
    }

    #[inline]
    fn recycle_cb_buf(&mut self, mut buf: Vec<f64>, cb_pool: &CbBufferPool) {
        let cap = buf.capacity();
        if cap == 0 {
            return;
        }
        if cap >= CB_POOL_MIN_ELEMS {
            cb_pool.release(buf);
        } else if cap * size_of::<f64>() <= TLS_CB_FREELIST_MAX_BYTES
            && self.cb_freelist.len() < TLS_CB_FREELIST_CAP
        {
            buf.clear();
            self.cb_freelist.push(buf);
        }
    }

    #[inline]
    fn trim_to_cap(&mut self, cap_bytes: usize) {
        // A failed reserve can leave child contributions here before the
        // normal assembly drain. Do not retain them in worker TLS.
        self.child_blocks.clear();
        let cap_elems = cap_bytes / size_of::<f64>();
        if self.front.capacity() > cap_elems {
            self.front.shrink_to(cap_elems);
            self.oversized_idle_fronts = 0;
        }
    }

    #[inline]
    fn release_and_trim(&mut self, pool: &LargeFrontPool) {
        self.child_blocks.clear();
        if self.front.capacity_bytes() > CALLER_ROOT_RETAIN_MAX_BYTES {
            pool.release(std::mem::replace(
                &mut self.front,
                AlignedFrontBuffer::new(),
            ));
            self.oversized_idle_fronts = 0;
            return;
        }
        let soft_elems = self.soft_retain_bytes / size_of::<f64>();
        if self.front.capacity() > soft_elems {
            if self.last_front_bytes <= self.soft_retain_bytes {
                self.oversized_idle_fronts += 1;
            }
            if self.oversized_idle_fronts >= SHRINK_COOLDOWN_FRONTS {
                pool.release(std::mem::replace(
                    &mut self.front,
                    AlignedFrontBuffer::new(),
                ));
                self.oversized_idle_fronts = 0;
            }
        }
    }
}

thread_local! {
    static TLS_WORKSPACE: RefCell<FrontWorkspace> = RefCell::new(FrontWorkspace::default());
}

/// Shared cross-thread abort guard so OOM in any worker cancels remaining DAG nodes cleanly
/// without panicking or deadlocking.
struct AbortGuard {
    aborted: AtomicBool,
    first_error: Mutex<Option<SolverError>>,
}

impl AbortGuard {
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

/// Per-supernode statistics aggregated lock-free after DAG completion.
#[derive(Clone, Copy, Debug, Default)]
struct LocalFrontStats {
    factored: bool,
    nnz_l: usize,
    front_size: usize,
    nelim: usize,
    num_2x2_pivots: usize,
    num_delayed_pivots: usize,
    num_zero_pivots: usize,
    num_static_reg: usize,
    inertia: Inertia,
}

/// Fast 8-way unrolled finiteness check for input matrix values.
pub(crate) fn validate_finite_values(vals: &[f64]) -> Result<(), SolverError> {
    let mut i = 0usize;
    while i + 8 <= vals.len() {
        let ok = vals[i].is_finite()
            & vals[i + 1].is_finite()
            & vals[i + 2].is_finite()
            & vals[i + 3].is_finite()
            & vals[i + 4].is_finite()
            & vals[i + 5].is_finite()
            & vals[i + 6].is_finite()
            & vals[i + 7].is_finite();
        if !ok {
            for (offset, &v) in vals[i..i + 8].iter().enumerate() {
                if !v.is_finite() {
                    return Err(SolverError::NonFiniteInput(format!(
                        "non-finite matrix value at index {}: {v}",
                        i + offset
                    )));
                }
            }
        }
        i += 8;
    }
    while i < vals.len() {
        if !vals[i].is_finite() {
            return Err(SolverError::NonFiniteInput(format!(
                "non-finite matrix value at index {i}: {}",
                vals[i]
            )));
        }
        i += 1;
    }
    Ok(())
}

/// Stack-allocated `nnz`-balanced column chunk bounds for parallel permuted CSC scatter.
struct ColChunkBounds {
    data: [usize; 65],
    len: usize,
}

impl ColChunkBounds {
    fn build(col_ptr: &[usize], n: usize, n_chunks: usize) -> Self {
        let mut out = Self {
            data: [0; 65],
            len: 0,
        };
        let chunks = n_chunks.clamp(1, 64);
        let total_nnz = col_ptr[n];
        out.data[0] = 0;
        if total_nnz == 0 || n == 0 || chunks == 1 {
            out.data[1] = n;
            out.len = 2;
            return out;
        }
        for ci in 1..chunks {
            let target = (total_nnz * ci) / chunks;
            out.data[ci] = col_ptr.partition_point(|&p| p < target).min(n);
        }
        out.data[chunks] = n;
        out.len = chunks + 1;
        out
    }

    #[inline]
    fn as_slice(&self) -> &[usize] {
        &self.data[..self.len]
    }
}

/// Fuses diagonal scaling `D_s A D_s` directly into the `O(nnz)` permuted CSC scatter into
/// `perm_vals`, avoiding allocating or streaming an intermediate `scaled_vals` array while
/// remaining bit-identical to `SymCscMatrix::ruiz_equilibrate_values_par`.
#[allow(clippy::too_many_arguments)]
fn scatter_scaled_perm_vals(
    raw_vals: &[f64],
    scale: &[f64],
    scaling_enabled: bool,
    sym: &SymbolicAnalysis,
    pool: &DagThreadPool,
    perm_vals: &mut Vec<f64>,
    perm_scale: &mut Vec<f64>,
) -> Result<(), SolverError> {
    let n = sym.n;
    let perm_len = sym.perm_val_map.len();
    perm_vals.clear();
    if perm_vals.capacity() < perm_len {
        perm_vals.try_reserve_exact(perm_len).map_err(|_| {
            SolverError::OutOfMemory(format!("allocator OOM for perm_vals ({perm_len} entries)"))
        })?;
    }
    if perm_len == 0 {
        return Ok(());
    }

    let (unit_scale, safe_product) = if !scaling_enabled {
        (true, true)
    } else {
        let mut s_min = f64::INFINITY;
        let mut s_max = 0.0f64;
        for &s in scale {
            if s < s_min {
                s_min = s;
            }
            if s > s_max {
                s_max = s;
            }
        }
        (
            s_min == 1.0 && s_max == 1.0,
            s_min >= 1e-100 && s_max <= 1e100,
        )
    };

    let use_par = perm_len >= PAR_SCATTER_NNZ_THRESHOLD && pool.num_threads() > 1;
    let map = &sym.perm_val_map;

    if unit_scale {
        let dst_base = perm_vals.spare_capacity_mut()[..perm_len].as_mut_ptr() as *mut f64;
        if use_par {
            let chunk = (perm_len / (pool.num_threads() * 4)).clamp(4_096, 32_768);
            let n_chunks = perm_len.div_ceil(chunk);
            let dst_p = SyncMutPtr(dst_base);
            pool.parallel_for(n_chunks, |ci| {
                let start = ci * chunk;
                let end = (start + chunk).min(perm_len);
                let dst = dst_p.as_ptr();
                for k in start..end {
                    unsafe {
                        *dst.add(k) = *raw_vals.get_unchecked(*map.get_unchecked(k));
                    }
                }
            });
        } else {
            for k in 0..perm_len {
                unsafe {
                    *dst_base.add(k) = *raw_vals.get_unchecked(*map.get_unchecked(k));
                }
            }
        }
        // SAFETY: Every element `0..perm_len` has been initialized above.
        unsafe {
            perm_vals.set_len(perm_len);
        }
        return Ok(());
    }

    // Build permuted diagonal scaling `perm_scale[new] = scale[perm[new]]` (O(n), reused).
    perm_scale.clear();
    if perm_scale.capacity() < n {
        perm_scale.try_reserve_exact(n).map_err(|_| {
            SolverError::OutOfMemory(format!("allocator OOM for perm_scale ({n} entries)"))
        })?;
    }
    {
        let ps_spare = &mut perm_scale.spare_capacity_mut()[..n];
        for new_i in 0..n {
            ps_spare[new_i].write(unsafe { *scale.get_unchecked(*sym.perm.get_unchecked(new_i)) });
        }
    }
    // SAFETY: Every element `0..n` of `perm_scale` has been initialized via `MaybeUninit::write`.
    unsafe {
        perm_scale.set_len(n);
    }

    let col_ptr = &sym.perm_col_ptr;
    assert_eq!(col_ptr[0], 0, "perm_col_ptr[0] must be 0");
    assert_eq!(
        col_ptr[n], perm_len,
        "perm_col_ptr[n] ({}) != perm_val_map.len() ({perm_len})",
        col_ptr[n]
    );
    let row_idx = &sym.perm_row_idx;
    let ps: &[f64] = perm_scale;
    let perm = &sym.perm;
    let dst_base = perm_vals.spare_capacity_mut()[..perm_len].as_mut_ptr() as *mut f64;
    let dst_p = SyncMutPtr(dst_base);

    if use_par {
        let n_chunks = (pool.num_threads() * 4).clamp(1, n.clamp(1, 64));
        let bounds_buf = ColChunkBounds::build(col_ptr, n, n_chunks);
        let bounds = bounds_buf.as_slice();
        let num_tasks = bounds.len() - 1;
        pool.parallel_for(num_tasks, |ci| {
            let c0 = bounds[ci];
            let c1 = bounds[ci + 1];
            if c0 >= c1 {
                return;
            }
            let dst = dst_p.as_ptr();
            if safe_product {
                for c in c0..c1 {
                    let sc = unsafe { *ps.get_unchecked(c) };
                    let start = col_ptr[c];
                    let end = col_ptr[c + 1];
                    for k in start..end {
                        unsafe {
                            let r = *row_idx.get_unchecked(k);
                            let orig = *map.get_unchecked(k);
                            *dst.add(k) =
                                *raw_vals.get_unchecked(orig) * (*ps.get_unchecked(r) * sc);
                        }
                    }
                }
            } else {
                for c in c0..c1 {
                    let old_c = perm[c];
                    let sc = ps[c];
                    let start = col_ptr[c];
                    let end = col_ptr[c + 1];
                    for k in start..end {
                        let r = row_idx[k];
                        let old_r = perm[r];
                        let sr = ps[r];
                        let v = raw_vals[map[k]];
                        let factor = sr * sc;
                        let scaled = if factor.is_finite() && factor > 0.0 {
                            v * factor
                        } else if old_r >= old_c {
                            (v * sr) * sc
                        } else {
                            (v * sc) * sr
                        };
                        unsafe {
                            *dst.add(k) = scaled;
                        }
                    }
                }
            }
        });
    } else {
        let dst = dst_p.as_ptr();
        if safe_product {
            for c in 0..n {
                let sc = unsafe { *ps.get_unchecked(c) };
                let start = col_ptr[c];
                let end = col_ptr[c + 1];
                for k in start..end {
                    unsafe {
                        let r = *row_idx.get_unchecked(k);
                        let orig = *map.get_unchecked(k);
                        *dst.add(k) = *raw_vals.get_unchecked(orig) * (*ps.get_unchecked(r) * sc);
                    }
                }
            }
        } else {
            for c in 0..n {
                let old_c = perm[c];
                let sc = ps[c];
                let start = col_ptr[c];
                let end = col_ptr[c + 1];
                for k in start..end {
                    let r = row_idx[k];
                    let old_r = perm[r];
                    let sr = ps[r];
                    let v = raw_vals[map[k]];
                    let factor = sr * sc;
                    let scaled = if factor.is_finite() && factor > 0.0 {
                        v * factor
                    } else if old_r >= old_c {
                        (v * sr) * sc
                    } else {
                        (v * sc) * sr
                    };
                    unsafe {
                        *dst.add(k) = scaled;
                    }
                }
            }
        }
    }

    // SAFETY: Every element `0..perm_len` has been initialized across `c in 0..n`,
    // `col_ptr[c]..col_ptr[c + 1]` covering `0..perm_len`.
    unsafe {
        perm_vals.set_len(perm_len);
    }

    Ok(())
}

// ============================================================================
// Public Entry Points
// ============================================================================

/// Perform parallel bottom-up multifrontal symmetric indefinite $P A P^T = L D L^T$ factorization.
pub fn factor_multifrontal(
    mat: &SymCscMatrix,
    sym: &SymbolicAnalysis,
    opts: &SolverOptions,
    pool: &DagThreadPool,
) -> Result<NumericFactor, SolverError> {
    factor_multifrontal_with_budget(mat, sym, opts, pool, DEFAULT_MAX_FRONT_BYTES)
}

/// Perform multifrontal $P A P^T = L D L^T$ factorization with an explicit per-front memory
/// budget (`max_front_bytes`), returning `Err(SolverError::OutOfMemory)` if exceeded.
pub fn factor_multifrontal_with_budget(
    mat: &SymCscMatrix,
    sym: &SymbolicAnalysis,
    opts: &SolverOptions,
    pool: &DagThreadPool,
    max_front_bytes: usize,
) -> Result<NumericFactor, SolverError> {
    mat.validate()?;
    let mut recycle = FactorBufferRecycle::default();
    factor_multifrontal_with_budget_reuse(
        mat,
        sym,
        opts,
        pool,
        max_front_bytes,
        &mut recycle,
        false,
        true,
    )
}

/// Recycle prior factor buffers across IPM iterations. Callers that already
/// compared the complete pattern can skip the hash. Neither hint bypasses
/// validation of public CSC fields before entering the numerical kernels.
#[allow(clippy::too_many_arguments)]
pub fn factor_multifrontal_reuse(
    mat: &SymCscMatrix,
    sym: &SymbolicAnalysis,
    opts: &SolverOptions,
    pool: &DagThreadPool,
    recycle: &mut FactorBufferRecycle,
    skip_pattern_hash: bool,
    _skip_finite_check: bool,
) -> Result<NumericFactor, SolverError> {
    mat.validate()?;
    factor_multifrontal_with_budget_reuse(
        mat,
        sym,
        opts,
        pool,
        DEFAULT_MAX_FRONT_BYTES,
        recycle,
        skip_pattern_hash,
        true,
    )
}

/// The high-level solver owns the validated pattern. It either compares
/// both index arrays to that pattern or replaces only the values.
pub(crate) fn factor_known_pattern(
    mat: &SymCscMatrix,
    sym: &SymbolicAnalysis,
    opts: &SolverOptions,
    pool: &DagThreadPool,
    recycle: &mut FactorBufferRecycle,
    skip_finite_check: bool,
) -> Result<NumericFactor, SolverError> {
    factor_multifrontal_with_budget_reuse(
        mat,
        sym,
        opts,
        pool,
        DEFAULT_MAX_FRONT_BYTES,
        recycle,
        true,
        skip_finite_check,
    )
}

/// Perform multifrontal $P A P^T = L D L^T$ factorization with explicit front memory budget
/// and reusable `FactorBufferRecycle` capacities.
#[allow(clippy::too_many_arguments)]
pub(crate) fn factor_multifrontal_with_budget_reuse(
    mat: &SymCscMatrix,
    sym: &SymbolicAnalysis,
    opts: &SolverOptions,
    pool: &DagThreadPool,
    max_front_bytes: usize,
    recycle: &mut FactorBufferRecycle,
    skip_pattern_hash: bool,
    skip_finite_check: bool,
) -> Result<NumericFactor, SolverError> {
    let t0 = Instant::now();
    let n = mat.n;
    if n != sym.n {
        return Err(SolverError::InvalidDimensions(format!(
            "matrix dimension {} does not match symbolic analysis dimension {}",
            n, sym.n
        )));
    }

    // D12 critical same-n sparsity-pattern guard: prevents OOB panic or silent corruption
    // when a cached SymbolicAnalysis is reused with a different pattern of the same dimension.
    if mat.values.len() != sym.nnz_lower
        || (!skip_pattern_hash && mat.pattern_hash() != sym.pattern_hash)
    {
        return Err(SolverError::PatternMismatch(format!(
            "matrix sparsity pattern mismatch (expected n={}, nnz_lower={}; got n={}, nnz_lower={})",
            sym.n,
            sym.nnz_lower,
            mat.n,
            mat.values.len()
        )));
    }

    recycle.bind(sym.id);
    let num_sn = sym.sn_parent.len();
    if n == 0 || num_sn == 0 {
        return Ok(NumericFactor {
            factor_id: next_factor_id(),
            analysis_id: sym.id,
            effective_u: 0.5,
            data: NumericFactorData {
                n,
                scale: vec![1.0; n],
                fronts: Vec::new(),
                compact: None,
                stats: FactorStats {
                    n,
                    nnz_a: mat.values.len(),
                    symbolic_ms: sym.symbolic_ms,
                    factor_ms: t0.elapsed().as_secs_f64() * 1e3,
                    ..Default::default()
                },
            },
        });
    }

    // Validate finite input before equilibration/factorization (8-way unrolled fast scan).
    if !skip_finite_check {
        validate_finite_values(&mat.values)?;
    }

    // Pre-flight symbolic OOM guard: reject immediately before allocating numeric buffers.
    let sym_max_front_bytes = sym
        .max_front_size
        .checked_mul(sym.max_front_size)
        .and_then(|e| e.checked_mul(size_of::<f64>()))
        .ok_or_else(|| {
            SolverError::OutOfMemory(format!(
                "symbolic max_front_size={} overflows memory budget",
                sym.max_front_size
            ))
        })?;
    if sym_max_front_bytes > max_front_bytes {
        return Err(SolverError::OutOfMemory(format!(
            "front memory budget exceeded: symbolic max front {} requires {:.2} MiB > limit {:.2} MiB",
            sym.max_front_size,
            (sym_max_front_bytes as f64) / (1024.0 * 1024.0),
            (max_front_bytes as f64) / (1024.0 * 1024.0),
        )));
    }

    let mut rank = None;
    let mut corrected_scale = None;
    loop {
        let (mut factor, used_cached_scale) = factor_validated(
            mat,
            sym,
            opts,
            pool,
            max_front_bytes,
            recycle,
            t0,
            &mut rank,
            corrected_scale.take(),
        )?;
        let deficit = if let Some(guard) = rank.as_mut() {
            if !guard.finish(&mut factor).inspect_err(|_| recycle.clear())? {
                // At most one threshold increase and one removal of
                // temporary weights. Preserve any corrected scale.
                if recycle.scale_coverage.searched {
                    corrected_scale = Some(factor.data.scale);
                }
                recycle.clear();
                recycle.bind(sym.id);
                guard.bounds.reset();
                continue;
            }
            guard.nullity
        } else {
            0
        };

        // A structural bound is a lower bound. Extra numerical zeros
        // can still be lost pivots, including in a different component.
        let stats = &factor.data.stats;
        let orig_loss = stats.num_zero_pivots + stats.num_static_reg;
        let excess_rank_loss = orig_loss > deficit;
        if !recycle.scale_coverage.searched
            && opts.scaling
            && opts.small_pivot_tol > 0.
            && excess_rank_loss
            && let Some(scale) = mat.matched_scale(deficit, Some(&factor.data.scale))
        {
            recycle.clear();
            recycle.bind(sym.id);
            if let Some(guard) = rank.as_mut() {
                guard.bounds.reset();
            }
            corrected_scale = Some(scale);
            continue;
        }

        // A matching can give the two sides of a saddle point very different
        // units. If their scales span more than one significand, an accurate
        // solve in scaled units can still lose a row of the original system.
        let can_retry_u = opts.scaling
            && opts.small_pivot_tol > 0.
            && opts.pivot_threshold < crate::matrix::balance::RETRY_THRESHOLD;
        let inspect_scale = opts.scaling
            && opts.small_pivot_tol > 0.
            && opts.pivot_threshold
                >= crate::kernel::power_of_two(-crate::matrix::balance::MATCH_BITS);
        let spread = if inspect_scale {
            crate::matrix::balance::range(factor.data.scale.iter().copied())
        } else {
            0
        };
        let rebalance = spread > f64::MANTISSA_DIGITS as i32
            && probe_original_error(mat, &factor, sym).is_some_and(|e| e > 1e-10);
        if can_retry_u || rebalance {
            let mut probe_berr = None;
            let mut need_u_retry = excess_rank_loss || rebalance;
            if !need_u_retry && inspect_scale {
                if spread > f64::MANTISSA_DIGITS as i32
                    || (spread >= 6 && factor_max_diag_growth(&factor) > 1e6)
                {
                    let berr = probe_scaled_backward_error(mat, &factor, sym);
                    if !berr.is_finite() || berr > 1e-10 {
                        probe_berr = Some(berr);
                        need_u_retry = true;
                    }
                }
            }
            if need_u_retry {
                let retry_scale = if rebalance {
                    mat.ruiz_scale_from(vec![1.; n], true, 10, 1e-2)
                } else if probe_berr.is_some()
                    && !recycle.scale_coverage.searched
                    && let Some(matched) = mat.matched_scale(deficit, Some(&factor.data.scale))
                {
                    matched
                } else {
                    factor.data.scale.clone()
                };
                let stricter = SolverOptions {
                    pivot_threshold: opts
                        .pivot_threshold
                        .max(crate::matrix::balance::RETRY_THRESHOLD),
                    ..opts.clone()
                };
                let mut retry_recycle = FactorBufferRecycle::new();
                retry_recycle.bind(sym.id);
                let mut retry_rank = None;
                if let Ok((mut retry, _)) = factor_validated(
                    mat,
                    sym,
                    &stricter,
                    pool,
                    max_front_bytes,
                    &mut retry_recycle,
                    t0,
                    &mut retry_rank,
                    Some(retry_scale),
                ) && retry_rank
                    .as_mut()
                    .map_or(Ok(true), |g| g.finish(&mut retry))
                    .unwrap_or(false)
                {
                    let fill_exploded = retry.stats.nnz_l
                        > factor
                            .stats
                            .nnz_l
                            .saturating_mul(2)
                            .max(factor.stats.nnz_l.saturating_add(4096))
                        || retry.stats.num_delayed_pivots
                            > factor
                                .stats
                                .num_delayed_pivots
                                .saturating_mul(2)
                                .saturating_add(1024);
                    let retry_loss = retry.stats.num_zero_pivots + retry.stats.num_static_reg;
                    let accept = if rebalance {
                        !fill_exploded
                            && retry_loss <= orig_loss
                            && probe_original_error(mat, &retry, sym).is_some_and(|e| e <= 1e-10)
                            && probe_scaled_backward_error(mat, &retry, sym) <= 1e-10
                    } else if let Some(orig_berr) = probe_berr {
                        if fill_exploded || retry_loss > orig_loss {
                            false
                        } else {
                            let retry_berr = probe_scaled_backward_error(mat, &retry, sym);
                            retry_berr.is_finite()
                                && (!orig_berr.is_finite()
                                    || retry_berr <= 1e-10
                                    || retry_berr < 0.1 * orig_berr)
                        }
                    } else {
                        retry_loss < orig_loss && !fill_exploded
                    };
                    if accept {
                        recycle.cached_scale.clone_from(&retry.data.scale);
                        recycle.has_cached_scale = true;
                        factor = retry;
                    }
                }
            }
        }

        // A structurally forced zero or regularization is independent
        // of the scale. Retire a reused scale only on excess rank loss
        // or a jump in delays. All future uses still recheck the values.
        let final_stats = &factor.data.stats;
        let final_excess = final_stats.num_zero_pivots + final_stats.num_static_reg > deficit;
        if used_cached_scale
            && (final_excess
                || final_stats.num_delayed_pivots > recycle.prev_delayed.saturating_add(16))
        {
            recycle.has_cached_scale = false;
        }
        recycle.prev_delayed = final_stats.num_delayed_pivots;
        // Include guard restoration and any unsuccessful search.
        factor.data.stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok(factor);
    }
}

fn factor_max_diag_growth(factor: &NumericFactor) -> f64 {
    let mut peak = 0.0_f64;
    for panel in factor.panels() {
        for &d in panel.d {
            let a = d.abs();
            if !a.is_finite() {
                return f64::INFINITY;
            }
            if a > peak {
                peak = a;
            }
        }
        for &s in panel.sub {
            let a = s.abs();
            if !a.is_finite() {
                return f64::INFINITY;
            }
            if a > peak {
                peak = a;
            }
        }
    }
    peak
}

#[inline]
fn safe_scaled_entry(v: f64, si: f64, sj: f64) -> f64 {
    let first = v * si;
    if first.is_normal() || v == 0.0 {
        first * sj
    } else if (si < 1.0) != (sj < 1.0) {
        v * (si * sj)
    } else {
        first * sj
    }
}

fn probe_original_error(
    mat: &SymCscMatrix,
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
) -> Option<f64> {
    let mut work: Vec<_> = (0..mat.n)
        .map(|i| if i % 2 == 0 { 1. } else { -0.75 })
        .collect();
    let mut rhs = vec![0.; mat.n];
    mat.spmv(&work, &mut rhs);
    if rhs.iter().any(|b| !b.is_finite()) {
        return None;
    }
    let mut x = rhs.clone();
    crate::numeric::solve::solve_in_place(factor, sym, &mut x);
    let norm = mat.inf_norm_with_buf(&mut work);
    Some(crate::numeric::solve::compute_backward_error(
        mat, &x, &rhs, &mut work, norm,
    ))
}

fn probe_scaled_backward_error(
    mat: &SymCscMatrix,
    factor: &NumericFactor,
    sym: &SymbolicAnalysis,
) -> f64 {
    let n = mat.n;
    if n == 0 {
        return 0.0;
    }
    let scale = &factor.data.scale;
    let perm = &sym.perm;
    let mut c = vec![0.0_f64; n];
    let mut row_sum = vec![0.0_f64; n];
    for j in 0..n {
        let zj = if j & 1 == 0 { 1.0 } else { -0.75 };
        let sj = scale[perm[j]];
        for p in sym.perm_col_ptr[j]..sym.perm_col_ptr[j + 1] {
            let i = sym.perm_row_idx[p];
            let v = safe_scaled_entry(mat.values[sym.perm_val_map[p]], scale[perm[i]], sj);
            let a = v.abs();
            if !a.is_finite() {
                return f64::INFINITY;
            }
            c[i] += v * zj;
            row_sum[i] += a;
            if i != j {
                let zi = if i & 1 == 0 { 1.0 } else { -0.75 };
                c[j] += v * zi;
                row_sum[j] += a;
            }
        }
    }
    let mut b_inf = 0.0_f64;
    let mut c_inf = 0.0_f64;
    for k in 0..n {
        b_inf = b_inf.max(row_sum[k]);
        c_inf = c_inf.max(c[k].abs());
    }
    let mut z = c.clone();
    let max_front = factor.stats.max_front_size.max(1);
    let mut front_buf = vec![0.0_f64; max_front];
    crate::numeric::solve::solve_permuted_in_place(factor, &mut z, &mut front_buf);
    let mut z_inf = 0.0_f64;
    for &zk in &z {
        if !zk.is_finite() {
            return f64::INFINITY;
        }
        z_inf = z_inf.max(zk.abs());
    }
    let mut bz = vec![0.0_f64; n];
    for j in 0..n {
        let zj = z[j];
        let sj = scale[perm[j]];
        for p in sym.perm_col_ptr[j]..sym.perm_col_ptr[j + 1] {
            let i = sym.perm_row_idx[p];
            let v = safe_scaled_entry(mat.values[sym.perm_val_map[p]], scale[perm[i]], sj);
            bz[i] += v * zj;
            if i != j {
                bz[j] += v * z[i];
            }
        }
    }
    let mut r_inf = 0.0_f64;
    for k in 0..n {
        let r = (bz[k] - c[k]).abs();
        if !r.is_finite() {
            return f64::INFINITY;
        }
        r_inf = r_inf.max(r);
    }
    let denom = b_inf * z_inf + c_inf;
    if denom == 0.0 {
        if r_inf == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        r_inf / denom
    }
}

#[allow(clippy::too_many_arguments)]
fn factor_validated(
    mat: &SymCscMatrix,
    sym: &SymbolicAnalysis,
    opts: &SolverOptions,
    pool: &DagThreadPool,
    max_front_bytes: usize,
    recycle: &mut FactorBufferRecycle,
    t0: Instant,
    rank: &mut Option<RankGuard>,
    corrected_scale: Option<Vec<f64>>,
) -> Result<(NumericFactor, bool), SolverError> {
    let n = mat.n;
    let num_sn = sym.num_supernodes();
    let prof = profile_enabled();

    // Optional parallel Ruiz/MC64 diagonal equilibration: D_s A D_s preserves exact inertia.
    // On consecutive IPM refactorizations with the same symbolic handle, first verify/polish
    // the cached scale and its matching in O(nnz). A lost matching may
    // require another search even if the row maxima are unchanged.
    let t_eq0 = if prof { Some(Instant::now()) } else { None };
    let mut used_cached_scale = false;
    recycle.scale_coverage.threshold = opts.pivot_threshold;
    recycle.scale_coverage.deficit = sym.deficiency.as_ref().map_or(0, |d| d.nullity_bound());
    recycle.scale_coverage.searched = corrected_scale.is_some();
    let mut scale = if let Some(scale) = corrected_scale {
        recycle.cached_scale.clone_from(&scale);
        recycle.has_cached_scale = true;
        recycle.scale_coverage.ordinary_only = false;
        scale
    } else if opts.scaling {
        if recycle.has_cached_scale
            && recycle.cached_scale.len() == n
            && mat.verify_or_polish_cached_scale(
                &mut recycle.cached_scale,
                &mut recycle.scale_row_inf,
                &mut recycle.scale_coverage,
            )
        {
            used_cached_scale = true;
            let mut s = std::mem::take(&mut recycle.scale);
            s.clear();
            s.extend_from_slice(&recycle.cached_scale);
            s
        } else {
            let computed = mat.factor_scale(10, 1e-2, Some(pool), &mut recycle.scale_coverage);
            recycle.cached_scale.clear();
            recycle.cached_scale.extend_from_slice(&computed);
            recycle.has_cached_scale = true;
            computed
        }
    } else {
        recycle.has_cached_scale = false;
        let mut s = std::mem::take(&mut recycle.scale);
        s.clear();
        s.resize(n, 1.0);
        s
    };
    // A stored zero may stand in for a live diagonal on a later
    // refactor. Use the tighter bound only for the current factor.
    if rank.is_none() {
        let active = recycle.scale_coverage.current_deficiency(mat);
        if let Some(d) = active.as_ref().or(sym.deficiency.as_ref()) {
            // An exact dependence beyond the Hall bound predicts the
            // retry below. Search before paying for the first factor.
            if opts.scaling
                && opts.small_pivot_tol > 0.
                && !recycle.scale_coverage.searched
                && d.has_couplings()
                && d.has_duplicate_pair(mat)
            {
                recycle.scale_coverage.searched = true;
                if let Some(next) = mat.matched_scale(d.nullity_bound(), Some(&scale)) {
                    scale = next;
                    recycle.cached_scale.clone_from(&scale);
                    recycle.scale_coverage.ordinary_only = false;
                    used_cached_scale = false;
                }
            }
            *rank = Some(RankGuard::new(sym, d, opts));
        }
    }
    let mut rank = rank.as_mut();
    let eq_ms = t_eq0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);

    // O(nnz) fused scaling + scatter into reusable permuted CSC value buffer.
    let t_pm0 = if prof { Some(Instant::now()) } else { None };
    scatter_scaled_perm_vals(
        &mat.values,
        &scale,
        opts.scaling,
        sym,
        pool,
        &mut recycle.perm_vals,
        &mut recycle.perm_scale,
    )?;
    if let Some(guard) = rank.as_deref_mut() {
        guard.prepare(sym, &mut recycle.perm_vals);
    }
    let perm_vals: &[f64] = &recycle.perm_vals;
    let pm_ms = t_pm0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let t_dag0 = if prof { Some(Instant::now()) } else { None };

    // Keep occasional larger fronts in the same contiguous arena on
    // serial low-width problems. Parallel multifrontal work stays parallel.
    if is_compact_eligible(sym, pool.num_threads()) {
        let mut compact = std::mem::take(&mut recycle.compact);
        let mut stats = factor_compact_reuse(
            sym,
            perm_vals,
            rank,
            opts,
            mat.values.len(),
            &mut compact,
            &mut recycle.compact_ws,
            &mut recycle.pivot_cache,
            max_front_bytes,
        )
        .inspect_err(|_| recycle.clear())?;
        let dag_ms = t_dag0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
        if prof {
            eprintln!(
                "[PROFILE-COMPACT] n={n} sn={num_sn} max_f={} nnzL={} del={} | fac={:.2}ms (eq={:.2} perm={:.2} compact={:.2})",
                stats.max_front_size,
                stats.nnz_l,
                stats.num_delayed_pivots,
                stats.factor_ms,
                eq_ms,
                pm_ms,
                dag_ms,
            );
        }
        return Ok((
            NumericFactor {
                factor_id: next_factor_id(),
                analysis_id: sym.id,
                effective_u: opts.pivot_threshold,
                data: NumericFactorData {
                    n,
                    scale,
                    fronts: Vec::new(),
                    compact: Some(compact),
                    stats,
                },
            },
            used_cached_scale,
        ));
    }

    let guard = rank.as_deref();
    // Total symbolic FLOPs across all roots in the assembly forest.
    let total_flops: f64 = sym
        .sn_parent
        .iter()
        .enumerate()
        .filter(|&(_, &p)| p < 0)
        .map(|(s, _)| sym.subtree_flops[s])
        .sum();

    // Reuse `contribs`, `fronts`, and `stats_slots` from `FactorBufferRecycle` (zero-alloc IPM).
    let contribs_vec = {
        let mut v = std::mem::take(&mut recycle.contribs);
        if v.len() != num_sn {
            v.clear();
            v.resize_with(num_sn, || None);
        }
        v
    };
    let fronts_vec = {
        let mut v = std::mem::take(&mut recycle.fronts);
        if v.len() != num_sn {
            v.clear();
            v.reserve_exact(num_sn);
            for _ in 0..num_sn {
                v.push(FrontFactorData::empty());
            }
        }
        v
    };
    let stats_vec = {
        let mut v = std::mem::take(&mut recycle.stats_slots);
        if v.len() == num_sn {
            v.fill(LocalFrontStats::default());
        } else {
            v.clear();
            v.resize(num_sn, LocalFrontStats::default());
        }
        v
    };

    let contribs: DisjointVec<Option<ChildHandoff>> = DisjointVec::from_vec(contribs_vec);
    let fronts_slots: DisjointVec<FrontFactorData> = DisjointVec::from_vec(fronts_vec);
    let stats_slots: DisjointVec<LocalFrontStats> = DisjointVec::from_vec(stats_vec);

    // Leave the global pools untouched for narrow trees. If numerical
    // delays widen a front, local recycling still starts on first release.
    let width = sym.max_front_size;
    let cb_pool = CbBufferPool::new(
        256,
        width.saturating_mul(width + 3) / 2 >= CB_POOL_MIN_ELEMS,
    );
    let large_front_pool = LargeFrontPool::new(
        48,
        width.saturating_mul(width) >= 1024 * 1024 / size_of::<f64>(),
    );
    let abort_guard = AbortGuard::new();
    let eff_threads = pool.num_threads().max(1);
    let soft_retain_bytes =
        (64 * 1024 * 1024 / eff_threads).clamp(4 * 1024 * 1024, 32 * 1024 * 1024);
    let root_retain_bytes = soft_retain_bytes.max(CALLER_ROOT_RETAIN_MAX_BYTES);

    if num_sn == 1 {
        // Single-supernode fast path: run directly on caller thread.
        let base_front_size = sym.sn_row_ptr[1] - sym.sn_row_ptr[0];
        let dispatch = if base_front_size >= INTRA_FRONT_PAR_THRESHOLD
            && total_flops >= SMALL_MATRIX_1T_FLOP_THRESHOLD
            && pool.num_threads() > 1
        {
            Some(ParDispatch::TopLevel(pool))
        } else {
            None
        };
        TLS_WORKSPACE.with(|cell| {
            let mut ws = cell.borrow_mut();
            ws.configure(soft_retain_bytes);
            if let Err(err) = factor_supernode(
                0,
                sym,
                perm_vals,
                guard,
                opts,
                dispatch,
                max_front_bytes,
                &mut ws,
                &cb_pool,
                &large_front_pool,
                &abort_guard,
                &contribs,
                &fronts_slots,
                &stats_slots,
            ) {
                abort_guard.record_error(err);
            }
            ws.trim_to_cap(root_retain_bytes);
        });
    } else if total_flops < SMALL_MATRIX_1T_FLOP_THRESHOLD || pool.num_threads() <= 1 {
        // P3 small-matrix 1T gate: execute sequentially inline in postorder with zero
        // thread-pool wake/join latency.
        TLS_WORKSPACE.with(|cell| {
            let mut ws = cell.borrow_mut();
            ws.configure(soft_retain_bytes);
            for s in 0..num_sn {
                if abort_guard.is_aborted() {
                    break;
                }
                if let Err(err) = factor_supernode(
                    s,
                    sym,
                    perm_vals,
                    guard,
                    opts,
                    None,
                    max_front_bytes,
                    &mut ws,
                    &cb_pool,
                    &large_front_pool,
                    &abort_guard,
                    &contribs,
                    &fronts_slots,
                    &stats_slots,
                ) {
                    abort_guard.record_error(err);
                    break;
                }
            }
            ws.trim_to_cap(root_retain_bytes);
        });
    } else {
        // Defer large root supernodes (`sn_parent[s] < 0` and symbolic front >= threshold)
        // to run on the caller thread right after `execute_dag` with full top-level `parallel_for`.
        // Non-root large fronts (`front_size >= 384`) inside `execute_dag` automatically use
        // idle-aware nested intra-front parallelism (`parallel_for_nested` / `has_idle_workers`).
        let is_deferred_root = &mut recycle.is_deferred_root;
        if is_deferred_root.len() == num_sn {
            is_deferred_root.fill(false);
        } else {
            is_deferred_root.clear();
            is_deferred_root.resize(num_sn, false);
        }
        let deferred_roots = &mut recycle.deferred_roots;
        deferred_roots.clear();
        for s in 0..num_sn {
            if sym.sn_parent[s] < 0 {
                let base_front_size = sym.sn_row_ptr[s + 1] - sym.sn_row_ptr[s];
                if base_front_size >= INTRA_FRONT_PAR_THRESHOLD {
                    is_deferred_root[s] = true;
                    deferred_roots.push(s);
                }
            }
        }
        let is_deferred_root_ref: &[bool] = is_deferred_root;

        // Pass top-down critical-path weights `sym.cp_weight` to `execute_dag`.
        let dag_weights: &[f64] = if sym.cp_weight.len() == num_sn {
            &sym.cp_weight
        } else {
            &sym.subtree_flops
        };

        let dag_threads = pool.num_threads();
        let nested_dispatch = Some(ParDispatch::Nested(pool));
        pool.execute_dag_with_threads(
            dag_threads,
            num_sn,
            &sym.sn_parent,
            &sym.sn_children_ptr,
            &sym.sn_children,
            dag_weights,
            |s| {
                if is_deferred_root_ref[s] || abort_guard.is_aborted() {
                    return;
                }
                TLS_WORKSPACE.with(|cell| {
                    let mut ws = cell.borrow_mut();
                    ws.configure(soft_retain_bytes);
                    if let Err(err) = factor_supernode(
                        s,
                        sym,
                        perm_vals,
                        guard,
                        opts,
                        nested_dispatch,
                        max_front_bytes,
                        &mut ws,
                        &cb_pool,
                        &large_front_pool,
                        &abort_guard,
                        &contribs,
                        &fronts_slots,
                        &stats_slots,
                    ) {
                        abort_guard.record_error(err);
                    }
                    ws.release_and_trim(&large_front_pool);
                });
            },
        );

        // Run deferred roots on caller thread with full top-level intra-front parallelism.
        if !abort_guard.is_aborted() && !deferred_roots.is_empty() {
            let top_dispatch = Some(ParDispatch::TopLevel(pool));
            TLS_WORKSPACE.with(|cell| {
                let mut ws = cell.borrow_mut();
                ws.configure(soft_retain_bytes);
                for &s in deferred_roots.iter() {
                    if abort_guard.is_aborted() {
                        break;
                    }
                    if let Err(err) = factor_supernode(
                        s,
                        sym,
                        perm_vals,
                        guard,
                        opts,
                        top_dispatch,
                        max_front_bytes,
                        &mut ws,
                        &cb_pool,
                        &large_front_pool,
                        &abort_guard,
                        &contribs,
                        &fronts_slots,
                        &stats_slots,
                    ) {
                        abort_guard.record_error(err);
                        break;
                    }
                }
                ws.trim_to_cap(root_retain_bytes);
            });
        }
    }

    let dag_ms = t_dag0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
    let t_col0 = if prof { Some(Instant::now()) } else { None };
    // Recycle bounded temporary buffers into global cache (immediately releasing >64 MiB buffers).
    cb_pool.return_to_global();
    large_front_pool.return_to_global();

    let mut contribs_done = contribs.into_vec();
    let fronts = fronts_slots.into_vec();
    let stats_done = stats_slots.into_vec();

    if let Some(err) = abort_guard.take_error() {
        // Release any unconsumed contribution blocks and clear cached buffers on error/OOM.
        drop(contribs_done);
        drop(fronts);
        drop(stats_done);
        recycle.clear();
        return Err(err);
    }

    // Reclaim empty `contribs` shell for next IPM iteration.
    debug_assert!(contribs_done.iter().all(Option::is_none));
    for slot in &mut contribs_done {
        if slot.is_some() {
            *slot = None;
        }
    }
    recycle.contribs = contribs_done;

    // Aggregate per-supernode statistics lock-free (`fronts` is already assembled in-place!).
    let mut stats = FactorStats {
        n,
        nnz_a: mat.values.len(),
        num_supernodes: num_sn,
        symbolic_ms: sym.symbolic_ms,
        ..Default::default()
    };
    let mut total_eliminated = 0usize;

    for (s, ls) in stats_done.iter().enumerate() {
        if !ls.factored {
            recycle.stats_slots = stats_done;
            return Err(SolverError::InternalError(format!(
                "supernode {s} was not factored"
            )));
        }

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
        if let Some(guard) = rank.as_deref_mut() {
            guard.bounds.record(s, ls.inertia.zero + ls.num_static_reg);
        }
        total_eliminated += ls.nelim;
    }
    recycle.stats_slots = stats_done;

    if total_eliminated != n {
        return Err(SolverError::InternalError(format!(
            "eliminated column count mismatch: {total_eliminated} != {n}"
        )));
    }

    stats.factor_ms = t0.elapsed().as_secs_f64() * 1e3;
    if prof {
        let col_ms = t_col0.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1e3);
        eprintln!(
            "[PROFILE] n={n} sn={num_sn} max_f={} nnzL={} del={} flops={total_flops:.2e} | fac={:.2}ms (eq={:.2} perm={:.2} dag+root={:.2} collect={:.2})",
            stats.max_front_size,
            stats.nnz_l,
            stats.num_delayed_pivots,
            stats.factor_ms,
            eq_ms,
            pm_ms,
            dag_ms,
            col_ms
        );
    }

    Ok((
        NumericFactor {
            factor_id: next_factor_id(),
            analysis_id: sym.id,
            effective_u: opts.pivot_threshold,
            data: NumericFactorData {
                n,
                scale,
                fronts,
                compact: None,
                stats,
            },
        },
        used_cached_scale,
    ))
}

// ============================================================================
// Supernode Assembly, Direct-Reuse, Factorization & Handoff
// ============================================================================

/// An exact final child can pass its whole allocation up a dense chain.
/// Only take this path if all earlier contributions are sparse. The last
/// child must still be added last to preserve rounding and pivot choices.
fn transfer_last_child(sym: &SymbolicAnalysis, child: usize, parent: usize, size: usize) -> bool {
    let children = sym.sn_children_of(parent);
    if children.len() == 1 {
        return true;
    }
    if children.last() != Some(&child) || size != sym.sn_front_size(parent) {
        return false;
    }
    let mut budget = (size.saturating_mul(size) / 64).min(1 << 20);
    let nnz = sym.perm_col_ptr[sym.sn_ptr[parent + 1]] - sym.perm_col_ptr[sym.sn_ptr[parent]];
    if nnz > budget {
        return false;
    }
    budget -= nnz;
    for &side in &children[..children.len() - 1] {
        let n = sym.sn_front_size(side) - sym.sn_ncols(side);
        let packed = n.saturating_mul(n + 1) / 2;
        if packed > budget {
            return false;
        }
        budget -= packed;
    }
    true
}

/// Move the trailing triangle to a tight leading dimension in the same
/// allocation. Destination offsets never exceed their source offsets,
/// so a forward sequence of overlapping column copies is sufficient.
fn compact_in_place(buf: &mut AlignedFrontBuffer, ld: usize, skip: usize) {
    let n = ld - skip;
    if skip != 0 {
        let data = buf.as_mut_slice();
        for j in 0..n {
            let from = (j + skip) * (ld + 1);
            data.copy_within(from..from + n - j, j * (n + 1));
        }
    }
    buf.len = n * n;
}

/// Temporarily set aside only those inherited entries touched by the input
/// matrix or a sibling. Repeated touches see zero until assembly starts.
struct LastContribution {
    saved: Vec<(usize, f64)>,
    gamma: Vec<f64>,
}

impl LastContribution {
    #[inline]
    fn save(&mut self, data: &mut [f64], i: usize) {
        self.saved.push((i, std::mem::take(&mut data[i])));
    }

    fn finish(self, data: &mut [f64], gamma: &mut [f64]) {
        for (i, value) in self.saved.into_iter().rev() {
            data[i] += value;
        }
        for (dst, src) in gamma.iter_mut().zip(self.gamma) {
            *dst += src;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn factor_supernode(
    s: usize,
    sym: &SymbolicAnalysis,
    perm_vals: &[f64],
    guard: Option<&RankGuard>,
    opts: &SolverOptions,
    dispatch: Option<ParDispatch<'_>>,
    max_front_bytes: usize,
    ws: &mut FrontWorkspace,
    cb_pool: &CbBufferPool,
    large_front_pool: &LargeFrontPool,
    abort_guard: &AbortGuard,
    contribs: &DisjointVec<Option<ChildHandoff>>,
    fronts_slots: &DisjointVec<FrontFactorData>,
    stats_slots: &DisjointVec<LocalFrontStats>,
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

    // 1. Collect all child handoffs (lock-free via DAG happens-before edge).
    ws.child_blocks.clear();
    let mut num_child_delayed = 0usize;
    let mut all_fast_path = true;

    for &c in children {
        // SAFETY: Child `c` completed before parent `s` was released by `execute_dag`,
        // and `s` is the unique parent of `c`.
        if let Some(cb) = unsafe { contribs.take(c) } {
            if let ChildHandoff::Packed { num_delayed, .. } = &cb {
                all_fast_path &= *num_delayed == 0;
                num_child_delayed += *num_delayed;
            }
            ws.child_blocks.push((c, cb));
        }
    }

    // 2. Construct final `front_rows` directly once, reusing recycled capacity from
    //    `fronts_slots[s]` when available (permuted in-place by `dense_ldlt`, eliminating
    //    per-supernode `local_perm` allocation and steady-state IPM `front_rows` mallocs).
    let n_elim_target = base_ncols + num_child_delayed;
    let front_size = base_rows.len() + num_child_delayed;

    // SAFETY: Each supernode `s` is executed at most once; `fronts_slots[s]` is exclusively ours.
    let front_slot: &mut FrontFactorData = unsafe { fronts_slots.slot_mut(s) };
    ws.replay
        .capture(front_slot, col_start, base_ncols, n_elim_target, front_size);
    let mut front_rows = std::mem::take(&mut front_slot.front_rows);
    front_rows.clear();
    if front_rows.capacity() > front_size.saturating_mul(4).max(1024) {
        front_rows = Vec::new();
    }
    if front_rows.capacity() < front_size {
        front_rows.try_reserve_exact(front_size).map_err(|_| {
            SolverError::OutOfMemory(format!("allocator OOM for front_rows ({front_size})"))
        })?;
    }
    ws.child_delayed_offsets.clear();

    if all_fast_path {
        front_rows.extend_from_slice(base_rows);
    } else {
        front_rows.extend_from_slice(&base_rows[..base_ncols]);
        let mut cursor = base_ncols;
        for &(c, ref cb) in &ws.child_blocks {
            ws.child_delayed_offsets.push(cursor);
            if let ChildHandoff::Packed { num_delayed, .. } = cb
                && *num_delayed != 0
            {
                // SAFETY: Each child writes its factor before this parent
                // becomes runnable. Its slot is then immutable until join.
                let child = unsafe { fronts_slots.completed(c) };
                front_rows
                    .extend_from_slice(&child.front_rows[child.nelim..child.nelim + num_delayed]);
                cursor += *num_delayed;
            }
        }
        front_rows.extend_from_slice(base_update_rows);
    }
    debug_assert_eq!(front_rows.len(), front_size);

    // 3. Prepare dense frontal matrix + per-row cancellation accumulator `front_gamma` +
    //    assemble child contribution blocks. Check single-child `DirectDense` fast paths first.
    ws.front_gamma.clear();
    ws.front_gamma.resize(front_size, 0.0);
    let mut last = None;
    if ws.child_blocks.len() > 1
        && all_fast_path
        && matches!(
            ws.child_blocks.last().unwrap().1,
            ChildHandoff::DirectDense { .. }
        )
    {
        let (c, handoff) = ws.child_blocks.pop().unwrap();
        let ChildHandoff::DirectDense {
            mut buf,
            gamma,
            ld,
            nelim,
            size,
        } = handoff
        else {
            unreachable!()
        };
        debug_assert_eq!(size, front_size);
        debug_assert!(sym.sn_rel_map_of(c).iter().copied().eq(0..size));
        compact_in_place(&mut buf, ld, nelim);
        large_front_pool.release(std::mem::replace(&mut ws.front, buf));
        ws.last_front_bytes = size * size * size_of::<f64>();
        let mut count = sym.perm_col_ptr[col_end] - sym.perm_col_ptr[col_start];
        for &(side, _) in &ws.child_blocks {
            let n = sym.sn_rel_map_of(side).len();
            count += n * (n + 1) / 2;
        }
        let mut pending = LastContribution {
            saved: Vec::new(),
            gamma,
        };
        pending.saved.try_reserve_exact(count).map_err(|_| {
            SolverError::OutOfMemory(format!("cannot stage {count} sparse contributions"))
        })?;
        let data = ws.front.as_mut_slice();
        for &(side, _) in &ws.child_blocks {
            let map = sym.sn_rel_map_of(side);
            for (j, &col) in map.iter().enumerate() {
                for &row in &map[j..] {
                    pending.save(data, col * front_size + row);
                }
            }
        }
        last = Some(pending);
    } else if ws.child_blocks.len() == 1
        && matches!(ws.child_blocks[0].1, ChildHandoff::DirectDense { .. })
    {
        let (c, handoff) = ws.child_blocks.pop().unwrap();
        let ChildHandoff::DirectDense {
            buf: child_buf,
            gamma: child_gamma,
            ld: child_ld,
            nelim: child_nelim,
            size: cb_size,
        } = handoff
        else {
            unreachable!()
        };
        let rel_map = &sym.sn_rel_map[sym.sn_rel_map_ptr[c]..sym.sn_rel_map_ptr[c + 1]];
        debug_assert_eq!(rel_map.len(), cb_size);

        let exact_match = cb_size == front_size
            && cb_size > 0
            && rel_map[0] == 0
            && rel_map[cb_size - 1] == cb_size - 1;

        if exact_match
            && (child_nelim == 0 || child_buf.capacity_bytes() > CALLER_ROOT_RETAIN_MAX_BYTES)
        {
            let mut child_buf = child_buf;
            compact_in_place(&mut child_buf, child_ld, child_nelim);
            let old = std::mem::replace(&mut ws.front, child_buf);
            large_front_pool.release(old);
            ws.last_front_bytes = front_size * front_size * size_of::<f64>();
            ws.front_gamma.copy_from_slice(&child_gamma);
        } else if exact_match {
            // ExactMatchSubmatrix: single-pass parallel adaptive-NT compaction directly into
            // `ws.front` (skips `pack_cb`, `zero_lower_triangle`, AND `extend_add` -> 3x less traffic!).
            ws.prepare_front(front_size, max_front_bytes, large_front_pool)?;
            direct_compact_lower_par(
                child_buf.as_slice(),
                child_ld,
                child_nelim,
                ws.front.as_mut_slice(),
                cb_size,
                dispatch,
            );
            large_front_pool.release(child_buf);
            ws.front_gamma.copy_from_slice(&child_gamma);
        } else {
            // UnpackedDirectExtAdd: skips `pack_cb` completely; zeroes parent lower triangle and
            // extend-adds straight from child's trailing dense submatrix.
            if !ws.prepare_front(front_size, max_front_bytes, large_front_pool)? {
                zero_lower_triangle_par(ws.front.as_mut_slice(), front_size, dispatch);
            }
            extend_add_unpacked_fast_par(
                ws.front.as_mut_slice(),
                front_size,
                child_buf.as_slice(),
                child_ld,
                child_nelim,
                cb_size,
                rel_map,
                dispatch,
            );
            large_front_pool.release(child_buf);
            for (j, &p) in rel_map.iter().enumerate() {
                ws.front_gamma[p] += child_gamma[j];
            }
        }
    } else {
        if !ws.prepare_front(front_size, max_front_bytes, large_front_pool)? {
            zero_lower_triangle_par(ws.front.as_mut_slice(), front_size, dispatch);
        }
    }

    // 4. Assemble original matrix entries for `col in col_start..col_end` into lower triangle.
    {
        let front = ws.front.as_mut_slice();
        let front_gamma = &mut ws.front_gamma[..front_size];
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

                debug_assert!(local_row >= local_col);
                let pos = col_base + local_row;
                if let Some(pending) = &mut last {
                    pending.save(front, pos);
                }
                front[pos] += val;
                if local_row == local_col {
                    front_gamma[local_row] += val.abs();
                }
            }
        }
    }

    // 5. Extend-add any remaining packed child contribution blocks into `front` lower triangle,
    //    recycling each child's buffer immediately after its extend-add finishes.
    ws.assembly_error.reset(front_size, children.len())?;
    if !ws.child_blocks.is_empty() {
        let mut blocks = std::mem::take(&mut ws.child_blocks);
        for (i, (c, block)) in blocks.drain(..).enumerate() {
            let delayed = match &block {
                ChildHandoff::Packed { num_delayed, .. } => *num_delayed,
                ChildHandoff::DirectDense { .. } => 0,
            };
            let rows = sym.sn_rel_map_of(c);
            let map = if all_fast_path {
                rows
            } else {
                // A sibling may have delayed pivots after this child was
                // handed off. Offset only the symbolic update suffix.
                let start = ws.child_delayed_offsets[i];
                ws.map_buf.clear();
                ws.map_buf.extend(start..start + delayed);
                ws.map_buf.extend(rows.iter().map(|&u| {
                    if u < base_ncols {
                        u
                    } else {
                        u + num_child_delayed
                    }
                }));
                &ws.map_buf
            };
            match block {
                ChildHandoff::Packed { data, size, .. } => {
                    let (packed, gamma) = data.split_at(data.len() - size);
                    debug_assert_eq!(map.len(), size);
                    if children.len() >= 16 && size <= SMALL_FAST_MAX {
                        crate::numeric::compact::extend_add_many(
                            &mut ws.assembly_error,
                            ws.front.as_mut_slice(),
                            &mut ws.front_gamma,
                            front_size,
                            packed,
                            map,
                        );
                    } else {
                        let extend = if delayed == 0 {
                            extend_add_fast_par
                        } else {
                            extend_add_general_par
                        };
                        extend(
                            ws.front.as_mut_slice(),
                            front_size,
                            packed,
                            size,
                            map,
                            dispatch,
                        );
                    }
                    for (j, &p) in map.iter().enumerate() {
                        ws.front_gamma[p] += gamma[j];
                    }
                    ws.recycle_cb_buf(data, cb_pool);
                }
                ChildHandoff::DirectDense {
                    buf,
                    gamma,
                    ld,
                    nelim,
                    size,
                } => {
                    debug_assert_eq!(map.len(), size);
                    extend_add_unpacked_fast_par(
                        ws.front.as_mut_slice(),
                        front_size,
                        buf.as_slice(),
                        ld,
                        nelim,
                        size,
                        map,
                        dispatch,
                    );
                    for (j, &p) in map.iter().enumerate() {
                        ws.front_gamma[p] += gamma[j];
                    }
                    large_front_pool.release(buf);
                }
            }
        }
        ws.child_blocks = blocks;
    }
    if let Some(pending) = last {
        pending.finish(ws.front.as_mut_slice(), &mut ws.front_gamma);
    }
    ws.assembly_error.apply(ws.front.as_mut_slice());

    // 6. Factor the first `n_elim_target` columns of `front` and update the trailing Schur complement,
    //    permuting `front_rows` directly in place with zero `local_perm` allocation.
    // Memory pressure must not silently loosen the user's stability threshold.
    let eff_u = guard.map_or(opts.pivot_threshold, |g| {
        g.apply(
            s,
            col_start,
            &mut ws.front_gamma[..base_ncols],
            opts.pivot_threshold,
        )
    });
    let dense_pool = dispatch.and_then(|d| d.dense_pool_for(front_size));
    let is_nested = dispatch.is_some_and(ParDispatch::is_nested);
    let hint = ws.replay.hint(&front_rows[base_ncols..n_elim_target]);
    let res = if front_size <= SMALL_FAST_MAX {
        factor_front_small_buffered(
            ws.front.as_mut_slice(),
            &mut front_rows,
            &mut ws.front_gamma[..front_size],
            front_size,
            n_elim_target,
            is_root,
            opts.pivot_strategy,
            eff_u,
            opts.small_pivot_tol,
            opts.static_reg,
            hint,
            std::mem::take(&mut front_slot.d_diag),
            std::mem::take(&mut front_slot.d_sub),
            std::mem::take(&mut front_slot.pivot_type),
        )
    } else {
        factor_front_partial_in_place_with_gamma(
            ws.front.as_mut_slice(),
            &mut front_rows,
            &mut ws.front_gamma[..front_size],
            front_size,
            n_elim_target,
            is_root,
            opts.pivot_strategy,
            eff_u,
            opts.small_pivot_tol,
            opts.static_reg,
            dense_pool,
            is_nested,
            hint,
        )
    };

    let nelim = res.nelim;
    debug_assert!(nelim <= n_elim_target);
    debug_assert!(!is_root || nelim == n_elim_target);
    // Update rows `n_elim_target..front_size` are never pivoted by `factor_front_partial_in_place`.
    debug_assert_eq!(&front_rows[n_elim_target..], base_update_rows);

    // 7. Extract `l_panel` (`front_size x nelim`, col-major) with unit diagonal & clean upper
    //    triangle, reusing `front_slot.l_panel` capacity across repeated IPM refactorizations.
    let mut l_panel = std::mem::take(&mut front_slot.l_panel);
    extract_l_panel_into_par(
        ws.front.as_slice(),
        front_size,
        nelim,
        &res.pivot_type,
        dispatch,
        &mut l_panel,
    )?;

    // 8. If non-root and trailing Schur complement is non-empty, hand off to parent:
    //    - Direct transfer for a sole child or a full final contribution with sparse siblings
    //    - Otherwise parallel adaptive-NT `pack_cb_into_par` with `CbBufferPool` + fast-path
    //      `row_idx` elision.
    if !is_root && front_size > nelim {
        let cb_size = front_size - nelim;
        let num_delayed = n_elim_target - nelim;
        let pu = parent as usize;
        if cb_size >= DIRECT_REUSE_THRESHOLD
            && num_delayed == 0
            && transfer_last_child(sym, s, pu, cb_size)
        {
            let child_buf = std::mem::replace(&mut ws.front, AlignedFrontBuffer::new());
            let cb_gamma = ws.front_gamma[nelim..front_size].to_vec();
            // SAFETY: Task `s` is the sole writer to `contribs[s]`, and returns before its parent runs.
            unsafe {
                contribs.write(
                    s,
                    Some(ChildHandoff::DirectDense {
                        buf: child_buf,
                        gamma: cb_gamma,
                        ld: front_size,
                        nelim,
                        size: cb_size,
                    }),
                );
            }
        } else {
            let packed_len = cb_size * (cb_size + 1) / 2;
            let mut cb_data = ws.acquire_cb_buf(packed_len + cb_size, cb_pool)?;
            pack_cb_into_par(
                ws.front.as_slice(),
                front_size,
                nelim,
                &mut cb_data,
                dispatch,
            );
            cb_data.extend_from_slice(&ws.front_gamma[nelim..front_size]);

            // SAFETY: Task `s` is the sole writer to `contribs[s]`, and returns before its parent runs.
            unsafe {
                contribs.write(
                    s,
                    Some(ChildHandoff::Packed {
                        data: cb_data,
                        size: cb_size,
                        num_delayed,
                    }),
                );
            }
        }
    }

    // Use exact local inertia and pivot counts already tracked by `factor_front_partial_in_place`.
    let inertia = Inertia {
        positive: res.pos_eigs,
        negative: res.neg_eigs,
        zero: res.zero_eigs,
    };
    let num_2x2_pivots = res.num_2x2;
    let num_zero_pivots = res.num_zero;
    debug_assert_eq!(
        (inertia, num_2x2_pivots, num_zero_pivots),
        compute_inertia_and_counts(&res.d_diag, &res.d_sub, &res.pivot_type)
    );
    let nnz_l = if nelim > 0 {
        nelim * front_size - nelim * (nelim - 1) / 2
    } else {
        0
    };

    // SAFETY: Each supernode `s` is executed at most once; `collect` runs only after all workers join.
    unsafe {
        stats_slots.write(
            s,
            LocalFrontStats {
                factored: true,
                nnz_l,
                front_size,
                nelim,
                num_2x2_pivots,
                num_delayed_pivots: n_elim_target - nelim,
                num_zero_pivots,
                num_static_reg: res.num_static_reg,
                inertia,
            },
        );
    }
    front_slot.front_rows = front_rows;
    front_slot.nelim = nelim;
    front_slot.front_size = front_size;
    front_slot.l_panel = l_panel;
    front_slot.d_diag = res.d_diag;
    front_slot.d_sub = res.d_sub;
    front_slot.pivot_type = res.pivot_type;

    Ok(())
}

// ============================================================================
// Equal-Area Triangular Partitioning & Packed Offset Math
// ============================================================================

/// Exact packed lower-triangular element offset of column `j` in a `size x size` block.
#[inline(always)]
pub(crate) fn packed_col_offset(size: usize, j: usize) -> usize {
    debug_assert!(j <= size);
    j * size - (j * j.saturating_sub(1)) / 2
}

/// Stack-allocated equal-area triangular column slab boundaries (zero heap allocation).
struct SlabBounds {
    data: [usize; 65],
    len: usize,
}

impl SlabBounds {
    #[inline]
    fn as_slice(&self) -> &[usize] {
        &self.data[..self.len]
    }
}

/// Computes equal-area column slab boundaries `[b[0], ..., b[k]]` partitioning `0..m`
/// so every slab owns roughly `(m * (m + 1) / 2) / target_slabs` lower-triangular elements.
fn triangular_slab_bounds(m: usize, target_slabs: usize) -> SlabBounds {
    let mut out = SlabBounds {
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

// ============================================================================
// Parallel AVX-512 Adaptive-NT Lower-Triangle Zeroing
// ============================================================================

/// Zeroes the lower triangle (`row >= col`) of a column-major `m x m` front using adaptive
/// L3-temporal vs DRAM-streaming AVX-512/AVX2 stores across equal-area triangular slabs.
fn zero_lower_triangle_par(front: &mut [f64], m: usize, dispatch: Option<ParDispatch<'_>>) {
    if m == 0 {
        return;
    }
    if m <= 64 {
        front[..m * m].fill(0.0);
        return;
    }

    let lower_bytes = (m * (m + 1) / 2) * size_of::<f64>();
    let use_nt = lower_bytes > DEFAULT_NT_THRESHOLD_BYTES;
    let simd = active_simd_level();

    let Some(d) = dispatch.filter(|d| d.should_parallelize(m, PAR_ZERO_THRESHOLD)) else {
        zero_col_range(front.as_mut_ptr(), m, 0, m, use_nt, simd);
        return;
    };

    let slabs = (d.num_threads() * 4).clamp(1, m);
    let bounds_buf = triangular_slab_bounds(m, slabs);
    let bounds = bounds_buf.as_slice();
    let num_tasks = bounds.len() - 1;
    let base = SyncMutPtr(front.as_mut_ptr());

    d.parallel_for(num_tasks, |t| {
        let j0 = bounds[t];
        let j1 = bounds[t + 1];
        zero_col_range(base.as_ptr(), m, j0, j1, use_nt, simd);
    });
}

#[inline]
fn zero_col_range(base: *mut f64, m: usize, j0: usize, j1: usize, use_nt: bool, simd: SimdLevel) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_nt;
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 if use_nt => unsafe {
            zero_col_range_avx512_nt(base, m, j0, j1);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            zero_col_range_avx512_temporal(base, m, j0, j1);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            zero_col_range_avx2(base, m, j0, j1, use_nt);
        },
        _ => {
            for j in j0..j1 {
                let len = m - j;
                unsafe {
                    std::ptr::write_bytes(base.add(j * m + j), 0, len);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn zero_col_range_avx512_temporal(base: *mut f64, m: usize, j0: usize, j1: usize) {
    use std::arch::x86_64::{_mm512_setzero_pd, _mm512_storeu_pd};

    let z = _mm512_setzero_pd();
    for j in j0..j1 {
        let mut p = unsafe { base.add(j * m + j) };
        let mut rem = m - j;

        while rem >= 32 {
            unsafe {
                _mm512_storeu_pd(p, z);
                _mm512_storeu_pd(p.add(8), z);
                _mm512_storeu_pd(p.add(16), z);
                _mm512_storeu_pd(p.add(24), z);
                p = p.add(32);
            }
            rem -= 32;
        }
        while rem >= 8 {
            unsafe {
                _mm512_storeu_pd(p, z);
                p = p.add(8);
            }
            rem -= 8;
        }
        while rem > 0 {
            unsafe {
                *p = 0.0;
                p = p.add(1);
            }
            rem -= 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn zero_col_range_avx512_nt(base: *mut f64, m: usize, j0: usize, j1: usize) {
    use std::arch::x86_64::{_mm_sfence, _mm512_setzero_pd, _mm512_stream_pd};

    let z = _mm512_setzero_pd();
    for j in j0..j1 {
        let mut p = unsafe { base.add(j * m + j) };
        let mut rem = m - j;

        let mis = (p as usize) & 63;
        if mis != 0 {
            let head = ((64 - mis) / 8).min(rem);
            for _ in 0..head {
                unsafe {
                    *p = 0.0;
                    p = p.add(1);
                }
            }
            rem -= head;
        }

        while rem >= 32 {
            unsafe {
                _mm512_stream_pd(p, z);
                _mm512_stream_pd(p.add(8), z);
                _mm512_stream_pd(p.add(16), z);
                _mm512_stream_pd(p.add(24), z);
                p = p.add(32);
            }
            rem -= 32;
        }
        while rem >= 8 {
            unsafe {
                _mm512_stream_pd(p, z);
                p = p.add(8);
            }
            rem -= 8;
        }
        while rem > 0 {
            unsafe {
                *p = 0.0;
                p = p.add(1);
            }
            rem -= 1;
        }
    }
    _mm_sfence();
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn zero_col_range_avx2(base: *mut f64, m: usize, j0: usize, j1: usize, nt: bool) {
    use std::arch::x86_64::{_mm_sfence, _mm256_setzero_pd, _mm256_storeu_pd, _mm256_stream_pd};

    let z = _mm256_setzero_pd();
    for j in j0..j1 {
        let mut p = unsafe { base.add(j * m + j) };
        let mut rem = m - j;

        if nt {
            let mis = (p as usize) & 31;
            if mis != 0 {
                let head = ((32 - mis) / 8).min(rem);
                for _ in 0..head {
                    unsafe {
                        *p = 0.0;
                        p = p.add(1);
                    }
                }
                rem -= head;
            }
            while rem >= 16 {
                unsafe {
                    _mm256_stream_pd(p, z);
                    _mm256_stream_pd(p.add(4), z);
                    _mm256_stream_pd(p.add(8), z);
                    _mm256_stream_pd(p.add(12), z);
                    p = p.add(16);
                }
                rem -= 16;
            }
            while rem >= 4 {
                unsafe {
                    _mm256_stream_pd(p, z);
                    p = p.add(4);
                }
                rem -= 4;
            }
        } else {
            while rem >= 16 {
                unsafe {
                    _mm256_storeu_pd(p, z);
                    _mm256_storeu_pd(p.add(4), z);
                    _mm256_storeu_pd(p.add(8), z);
                    _mm256_storeu_pd(p.add(12), z);
                    p = p.add(16);
                }
                rem -= 16;
            }
            while rem >= 4 {
                unsafe {
                    _mm256_storeu_pd(p, z);
                    p = p.add(4);
                }
                rem -= 4;
            }
        }
        while rem > 0 {
            unsafe {
                *p = 0.0;
                p = p.add(1);
            }
            rem -= 1;
        }
    }
    if nt {
        _mm_sfence();
    }
}

// ============================================================================
// Parallel Hybrid RLE AVX-512 Extend-Add (Fast & General)
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum MapSeg {
    Contiguous {
        src_start: usize,
        dst_start: usize,
        len: usize,
    },
    Gapped {
        src_start: usize,
        len: usize,
    },
}

enum MapSegList {
    Inline { data: [MapSeg; 32], len: usize },
    Heap(Vec<MapSeg>),
}

impl MapSegList {
    const DUMMY: MapSeg = MapSeg::Gapped {
        src_start: 0,
        len: 0,
    };

    #[inline]
    fn new() -> Self {
        Self::Inline {
            data: [Self::DUMMY; 32],
            len: 0,
        }
    }

    #[inline]
    fn as_slice(&self) -> &[MapSeg] {
        match self {
            Self::Inline { data, len } => &data[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn last_mut(&mut self) -> Option<&mut MapSeg> {
        match self {
            Self::Inline { data, len } => {
                if *len == 0 {
                    None
                } else {
                    Some(&mut data[*len - 1])
                }
            }
            Self::Heap(v) => v.last_mut(),
        }
    }

    #[inline]
    fn push(&mut self, seg: MapSeg) {
        match self {
            Self::Inline { data, len } => {
                if *len < 32 {
                    data[*len] = seg;
                    *len += 1;
                } else {
                    let mut v = Vec::with_capacity(64);
                    v.extend_from_slice(&data[..*len]);
                    v.push(seg);
                    *self = Self::Heap(v);
                }
            }
            Self::Heap(v) => v.push(seg),
        }
    }
}

struct RelMapPlan {
    segments: MapSegList,
    all_contiguous: bool,
    dst0: usize,
}

impl RelMapPlan {
    fn build(rel_map: &[usize]) -> Self {
        let n = rel_map.len();
        if n == 0 {
            return Self {
                segments: MapSegList::new(),
                all_contiguous: true,
                dst0: 0,
            };
        }

        let dst0 = rel_map[0];
        if rel_map[n - 1] == dst0 + (n - 1) {
            return Self {
                segments: MapSegList::new(),
                all_contiguous: true,
                dst0,
            };
        }

        let mut segments = MapSegList::new();
        let mut i = 0usize;
        while i < n {
            let run_start = i;
            let base = rel_map[i];
            let mut run_end = i + 1;
            while run_end < n && rel_map[run_end] == base + (run_end - run_start) {
                run_end += 1;
            }
            let run_len = run_end - run_start;
            if run_len >= CONTIG_RUN_MIN {
                segments.push(MapSeg::Contiguous {
                    src_start: run_start,
                    dst_start: base,
                    len: run_len,
                });
            } else if let Some(MapSeg::Gapped { len, .. }) = segments.last_mut() {
                *len += run_len;
            } else {
                segments.push(MapSeg::Gapped {
                    src_start: run_start,
                    len: run_len,
                });
            }
            i = run_end;
        }

        Self {
            segments,
            all_contiguous: false,
            dst0,
        }
    }
}

/// Fast-path extend-add when `rel_map` is strictly ascending (`r_p >= c_p` for all `i >= j`).
fn extend_add_fast_par(
    front: &mut [f64],
    front_size: usize,
    cb_data: &[f64],
    cb_size: usize,
    rel_map: &[usize],
    dispatch: Option<ParDispatch<'_>>,
) {
    if cb_size == 0 {
        return;
    }
    debug_assert_eq!(rel_map.len(), cb_size);
    debug_assert_eq!(cb_data.len(), cb_size * (cb_size + 1) / 2);

    // Small CB fast path avoids RLE Vec allocation completely.
    if cb_size < 32 {
        extend_add_slab_scalar_unrolled(
            front.as_mut_ptr(),
            front_size,
            cb_data,
            cb_size,
            rel_map,
            0,
            cb_size,
        );
        return;
    }

    let simd = active_simd_level();
    let plan = RelMapPlan::build(rel_map);

    if plan.all_contiguous {
        let dst0 = plan.dst0;
        dispatch_extadd_slabs(front, cb_size, dispatch, |base, j0, j1| {
            let mut off = packed_col_offset(cb_size, j0);
            for j in j0..j1 {
                let c_p = dst0 + j;
                let len = cb_size - j;
                let dst_ptr = unsafe { base.add(c_p * front_size + c_p) };
                let src_ptr = unsafe { cb_data.as_ptr().add(off) };
                add_contiguous(dst_ptr, src_ptr, len, simd);
                off += len;
            }
        });
        return;
    }

    let segs = plan.segments.as_slice();
    if segs.len() == 1 && matches!(segs[0], MapSeg::Gapped { .. }) {
        dispatch_extadd_slabs(front, cb_size, dispatch, |base, j0, j1| {
            extend_add_slab_scalar_unrolled(base, front_size, cb_data, cb_size, rel_map, j0, j1);
        });
        return;
    }

    dispatch_extadd_slabs(front, cb_size, dispatch, |base, j0, j1| {
        extend_add_slab_hybrid(
            base, front_size, cb_data, cb_size, rel_map, segs, simd, j0, j1,
        );
    });
}

#[inline]
fn dispatch_extadd_slabs<F>(
    front: &mut [f64],
    cb_size: usize,
    dispatch: Option<ParDispatch<'_>>,
    slab_fn: F,
) where
    F: Fn(*mut f64, usize, usize) + Sync,
{
    let Some(d) = dispatch.filter(|d| d.should_parallelize(cb_size, PAR_CB_THRESHOLD)) else {
        slab_fn(front.as_mut_ptr(), 0, cb_size);
        return;
    };

    let slabs = (d.num_threads() * 4).clamp(1, cb_size);
    let bounds_buf = triangular_slab_bounds(cb_size, slabs);
    let bounds = bounds_buf.as_slice();
    let num_tasks = bounds.len() - 1;
    let base = SyncMutPtr(front.as_mut_ptr());

    d.parallel_for(num_tasks, |t| {
        let j0 = bounds[t];
        let j1 = bounds[t + 1];
        slab_fn(base.as_ptr(), j0, j1);
    });
}

#[inline]
fn extend_add_slab_scalar_unrolled(
    base: *mut f64,
    front_size: usize,
    cb_data: &[f64],
    cb_size: usize,
    rel_map: &[usize],
    j0: usize,
    j1: usize,
) {
    let mut off = packed_col_offset(cb_size, j0);
    for j in j0..j1 {
        let c_p = rel_map[j];
        let col_ptr = unsafe { base.add(c_p * front_size) };
        let len = cb_size - j;
        let src = unsafe { cb_data.as_ptr().add(off) };
        let dst_rows = unsafe { rel_map.as_ptr().add(j) };
        scatter_add_scalar_4x(col_ptr, src, dst_rows, len);
        off += len;
    }
}

#[inline(always)]
fn scatter_add_scalar_4x(col_ptr: *mut f64, src: *const f64, dst_rows: *const usize, len: usize) {
    let mut k = 0usize;
    while k + 4 <= len {
        unsafe {
            let r0 = *dst_rows.add(k);
            let r1 = *dst_rows.add(k + 1);
            let r2 = *dst_rows.add(k + 2);
            let r3 = *dst_rows.add(k + 3);
            let v0 = *src.add(k);
            let v1 = *src.add(k + 1);
            let v2 = *src.add(k + 2);
            let v3 = *src.add(k + 3);
            *col_ptr.add(r0) += v0;
            *col_ptr.add(r1) += v1;
            *col_ptr.add(r2) += v2;
            *col_ptr.add(r3) += v3;
        }
        k += 4;
    }
    while k < len {
        unsafe {
            let r = *dst_rows.add(k);
            *col_ptr.add(r) += *src.add(k);
        }
        k += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn extend_add_slab_hybrid(
    base: *mut f64,
    front_size: usize,
    cb_data: &[f64],
    cb_size: usize,
    rel_map: &[usize],
    segs: &[MapSeg],
    simd: SimdLevel,
    j0: usize,
    j1: usize,
) {
    let mut off = packed_col_offset(cb_size, j0);

    let mut first_seg = 0usize;
    while first_seg < segs.len() {
        let seg_end = match segs[first_seg] {
            MapSeg::Contiguous { src_start, len, .. } | MapSeg::Gapped { src_start, len } => {
                src_start + len
            }
        };
        if seg_end > j0 {
            break;
        }
        first_seg += 1;
    }

    for j in j0..j1 {
        while first_seg < segs.len() {
            let seg_end = match segs[first_seg] {
                MapSeg::Contiguous { src_start, len, .. } | MapSeg::Gapped { src_start, len } => {
                    src_start + len
                }
            };
            if seg_end > j {
                break;
            }
            first_seg += 1;
        }

        let c_p = rel_map[j];
        let col_ptr = unsafe { base.add(c_p * front_size) };
        let col_src = unsafe { cb_data.as_ptr().add(off) };

        for &seg in &segs[first_seg..] {
            match seg {
                MapSeg::Contiguous {
                    src_start,
                    dst_start,
                    len,
                } => {
                    let skip = j.saturating_sub(src_start);
                    let eff_len = len - skip;
                    let src_off = (src_start + skip) - j;
                    let dst_off = dst_start + skip;
                    unsafe {
                        add_contiguous(col_ptr.add(dst_off), col_src.add(src_off), eff_len, simd);
                    }
                }
                MapSeg::Gapped { src_start, len } => {
                    let skip = j.saturating_sub(src_start);
                    let eff_len = len - skip;
                    let idx_start = src_start + skip;
                    let src_off = idx_start - j;
                    unsafe {
                        scatter_add_scalar_4x(
                            col_ptr,
                            col_src.add(src_off),
                            rel_map.as_ptr().add(idx_start),
                            eff_len,
                        );
                    }
                }
            }
        }

        off += cb_size - j;
    }
}

#[inline(always)]
fn add_contiguous(dst: *mut f64, src: *const f64, len: usize, simd: SimdLevel) {
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { add_contiguous_avx512(dst, src, len) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { crate::kernel::gemm_neon::axpy::<false>(dst, src, len, 1.0) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { add_contiguous_avx2(dst, src, len) },
        _ => {
            for k in 0..len {
                unsafe {
                    *dst.add(k) += *src.add(k);
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn add_contiguous_avx512(mut dst: *mut f64, mut src: *const f64, mut len: usize) {
    use std::arch::x86_64::{_mm512_add_pd, _mm512_loadu_pd, _mm512_storeu_pd};

    while len >= 32 {
        unsafe {
            let d0 = _mm512_loadu_pd(dst);
            let d1 = _mm512_loadu_pd(dst.add(8));
            let d2 = _mm512_loadu_pd(dst.add(16));
            let d3 = _mm512_loadu_pd(dst.add(24));
            let s0 = _mm512_loadu_pd(src);
            let s1 = _mm512_loadu_pd(src.add(8));
            let s2 = _mm512_loadu_pd(src.add(16));
            let s3 = _mm512_loadu_pd(src.add(24));
            _mm512_storeu_pd(dst, _mm512_add_pd(d0, s0));
            _mm512_storeu_pd(dst.add(8), _mm512_add_pd(d1, s1));
            _mm512_storeu_pd(dst.add(16), _mm512_add_pd(d2, s2));
            _mm512_storeu_pd(dst.add(24), _mm512_add_pd(d3, s3));
            dst = dst.add(32);
            src = src.add(32);
        }
        len -= 32;
    }
    while len >= 8 {
        unsafe {
            let d0 = _mm512_loadu_pd(dst);
            let s0 = _mm512_loadu_pd(src);
            _mm512_storeu_pd(dst, _mm512_add_pd(d0, s0));
            dst = dst.add(8);
            src = src.add(8);
        }
        len -= 8;
    }
    while len > 0 {
        unsafe {
            *dst += *src;
            dst = dst.add(1);
            src = src.add(1);
        }
        len -= 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_contiguous_avx2(mut dst: *mut f64, mut src: *const f64, mut len: usize) {
    use std::arch::x86_64::{_mm256_add_pd, _mm256_loadu_pd, _mm256_storeu_pd};

    while len >= 16 {
        unsafe {
            let d0 = _mm256_loadu_pd(dst);
            let d1 = _mm256_loadu_pd(dst.add(4));
            let d2 = _mm256_loadu_pd(dst.add(8));
            let d3 = _mm256_loadu_pd(dst.add(12));
            let s0 = _mm256_loadu_pd(src);
            let s1 = _mm256_loadu_pd(src.add(4));
            let s2 = _mm256_loadu_pd(src.add(8));
            let s3 = _mm256_loadu_pd(src.add(12));
            _mm256_storeu_pd(dst, _mm256_add_pd(d0, s0));
            _mm256_storeu_pd(dst.add(4), _mm256_add_pd(d1, s1));
            _mm256_storeu_pd(dst.add(8), _mm256_add_pd(d2, s2));
            _mm256_storeu_pd(dst.add(12), _mm256_add_pd(d3, s3));
            dst = dst.add(16);
            src = src.add(16);
        }
        len -= 16;
    }
    while len >= 4 {
        unsafe {
            let d0 = _mm256_loadu_pd(dst);
            let s0 = _mm256_loadu_pd(src);
            _mm256_storeu_pd(dst, _mm256_add_pd(d0, s0));
            dst = dst.add(4);
            src = src.add(4);
        }
        len -= 4;
    }
    while len > 0 {
        unsafe {
            *dst += *src;
            dst = dst.add(1);
            src = src.add(1);
        }
        len -= 1;
    }
}

/// General extend-add supporting delayed pivots and arbitrary injective row mappings.
///
/// Exploits the strictly ascending update suffix (`map[asc_start..cb_size]`) to run the
/// bulk `(update x update)` lower triangle via parallel AVX-512 `extend_add_fast_par`,
/// falling back to a race-free 2-pass parallel algorithm when `asc_start > 64`.
fn extend_add_general_par(
    front: &mut [f64],
    front_size: usize,
    cb_data: &[f64],
    cb_size: usize,
    map: &[usize],
    dispatch: Option<ParDispatch<'_>>,
) {
    if cb_size == 0 {
        return;
    }
    debug_assert_eq!(map.len(), cb_size);
    debug_assert_eq!(cb_data.len(), cb_size * (cb_size + 1) / 2);

    let mut asc_start = cb_size.saturating_sub(1);
    while asc_start > 0 && map[asc_start - 1] < map[asc_start] {
        asc_start -= 1;
    }

    if asc_start == 0 {
        extend_add_fast_par(front, front_size, cb_data, cb_size, map, dispatch);
        return;
    }

    // Fast delayed-pivot path: small non-monotonic prefix + fast RLE/SIMD ascending suffix.
    if asc_start <= 64 || dispatch.is_none_or(|d| !d.should_parallelize(cb_size, PAR_CB_THRESHOLD))
    {
        let mut off = 0usize;
        for j in 0..asc_start {
            let c_p = map[j];
            let len = cb_size - j;
            let src = &cb_data[off..off + len];
            for k in 0..len {
                let r_p = map[j + k];
                if r_p >= c_p {
                    front[c_p * front_size + r_p] += src[k];
                } else {
                    front[r_p * front_size + c_p] += src[k];
                }
            }
            off += len;
        }
        let rem_size = cb_size - asc_start;
        if rem_size > 0 {
            extend_add_fast_par(
                front,
                front_size,
                &cb_data[off..],
                rem_size,
                &map[asc_start..],
                dispatch,
            );
        }
        return;
    }

    // Large non-monotonic prefix: race-free 2-pass parallel assembly.
    let d = dispatch.unwrap();
    let base = SyncMutPtr(front.as_mut_ptr());

    // Pass 1: disjoint `j` -> disjoint parent columns `c_p = map[j]`, writing `map[i] >= c_p`.
    let slabs = (d.num_threads() * 4).clamp(1, cb_size);
    let bounds_buf = triangular_slab_bounds(cb_size, slabs);
    let bounds = bounds_buf.as_slice();
    let num_tasks = bounds.len() - 1;
    d.parallel_for(num_tasks, |t| {
        let j0 = bounds[t];
        let j1 = bounds[t + 1];
        let mut off = packed_col_offset(cb_size, j0);
        for j in j0..j1 {
            let c_p = map[j];
            let col_ptr = unsafe { base.as_ptr().add(c_p * front_size) };
            let len = cb_size - j;
            let src = &cb_data[off..off + len];
            for k in 0..len {
                let r_p = map[j + k];
                if r_p >= c_p {
                    unsafe {
                        *col_ptr.add(r_p) += src[k];
                    }
                }
            }
            off += len;
        }
    });

    // Pass 2: disjoint `i`-tiles -> disjoint parent columns `{map[i]}` by injectivity of `map`,
    // writing inverted pairs `j < min(asc_start, i)` where `map[i] < map[j]`.
    let tile_i = 64usize;
    let num_tiles = cb_size.div_ceil(tile_i);
    d.parallel_for(num_tiles, |ti| {
        let i0 = ti * tile_i;
        let i1 = (i0 + tile_i).min(cb_size);
        let j_lim = asc_start.min(i1);
        for j in 0..j_lim {
            let c_p = map[j];
            let i_start = i0.max(j + 1);
            if i_start >= i1 {
                continue;
            }
            let off_j = packed_col_offset(cb_size, j);
            let src_base = off_j - j;
            for i in i_start..i1 {
                let r_p = map[i];
                if r_p < c_p {
                    unsafe {
                        *base.as_ptr().add(r_p * front_size + c_p) += cb_data[src_base + i];
                    }
                }
            }
        }
    });
}

// ============================================================================
// Parallel Adaptive-NT Packed ContributionBlock Extraction
// ============================================================================

fn pack_cb_into_par(
    front: &[f64],
    front_size: usize,
    nelim: usize,
    dst: &mut Vec<f64>,
    dispatch: Option<ParDispatch<'_>>,
) {
    let cb_size = front_size - nelim;
    dst.clear();
    if cb_size == 0 {
        return;
    }
    let packed_len = cb_size * (cb_size + 1) / 2;
    assert!(
        dst.capacity() >= packed_len,
        "pack_cb_into_par dst.capacity() ({}) < packed_len ({packed_len})",
        dst.capacity()
    );
    let dst_base = dst.spare_capacity_mut()[..packed_len].as_mut_ptr() as *mut f64;

    let packed_bytes = packed_len * size_of::<f64>();
    let use_nt = packed_bytes > DEFAULT_NT_THRESHOLD_BYTES;
    let simd = active_simd_level();

    if let Some(d) = dispatch.filter(|d| d.should_parallelize(cb_size, PAR_CB_THRESHOLD)) {
        let slabs = (d.num_threads() * 4).clamp(1, cb_size);
        let bounds_buf = triangular_slab_bounds(cb_size, slabs);
        let bounds = bounds_buf.as_slice();
        let num_tasks = bounds.len() - 1;
        let src_p = SyncConstPtr(front.as_ptr());
        let dst_p = SyncMutPtr(dst_base);

        d.parallel_for(num_tasks, |t| {
            let j0 = bounds[t];
            let j1 = bounds[t + 1];
            pack_cb_slab(
                src_p.as_ptr(),
                front_size,
                nelim,
                cb_size,
                dst_p.as_ptr(),
                j0,
                j1,
                use_nt,
                simd,
            );
        });
    } else {
        pack_cb_slab(
            front.as_ptr(),
            front_size,
            nelim,
            cb_size,
            dst_base,
            0,
            cb_size,
            use_nt,
            simd,
        );
    }

    // SAFETY: Every element in `0..packed_len` has been initialized by `pack_cb_slab`
    // across disjoint column ranges covering `0..cb_size`.
    unsafe {
        dst.set_len(packed_len);
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn pack_cb_slab(
    front_ptr: *const f64,
    front_size: usize,
    nelim: usize,
    cb_size: usize,
    dst_ptr: *mut f64,
    j0: usize,
    j1: usize,
    use_nt: bool,
    simd: SimdLevel,
) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_nt;
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 if use_nt => unsafe {
            pack_cb_slab_avx512_nt(front_ptr, front_size, nelim, cb_size, dst_ptr, j0, j1);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            pack_cb_slab_avx512_temporal(front_ptr, front_size, nelim, cb_size, dst_ptr, j0, j1);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            pack_cb_slab_avx2(
                front_ptr, front_size, nelim, cb_size, dst_ptr, j0, j1, use_nt,
            );
        },
        _ => {
            let mut off = packed_col_offset(cb_size, j0);
            for j in j0..j1 {
                let col = nelim + j;
                let len = cb_size - j;
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        front_ptr.add(col * front_size + col),
                        dst_ptr.add(off),
                        len,
                    );
                }
                off += len;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn pack_cb_slab_avx512_temporal(
    front_ptr: *const f64,
    front_size: usize,
    nelim: usize,
    cb_size: usize,
    dst_ptr: *mut f64,
    j0: usize,
    j1: usize,
) {
    use std::arch::x86_64::{_mm512_loadu_pd, _mm512_storeu_pd};

    let mut off = packed_col_offset(cb_size, j0);
    for j in j0..j1 {
        let col = nelim + j;
        let len = cb_size - j;
        let mut s = unsafe { front_ptr.add(col * front_size + col) };
        let mut d = unsafe { dst_ptr.add(off) };
        let mut rem = len;

        while rem >= 32 {
            unsafe {
                let v0 = _mm512_loadu_pd(s);
                let v1 = _mm512_loadu_pd(s.add(8));
                let v2 = _mm512_loadu_pd(s.add(16));
                let v3 = _mm512_loadu_pd(s.add(24));
                _mm512_storeu_pd(d, v0);
                _mm512_storeu_pd(d.add(8), v1);
                _mm512_storeu_pd(d.add(16), v2);
                _mm512_storeu_pd(d.add(24), v3);
                s = s.add(32);
                d = d.add(32);
            }
            rem -= 32;
        }
        while rem >= 8 {
            unsafe {
                _mm512_storeu_pd(d, _mm512_loadu_pd(s));
                s = s.add(8);
                d = d.add(8);
            }
            rem -= 8;
        }
        while rem > 0 {
            unsafe {
                *d = *s;
                s = s.add(1);
                d = d.add(1);
            }
            rem -= 1;
        }
        off += len;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn pack_cb_slab_avx512_nt(
    front_ptr: *const f64,
    front_size: usize,
    nelim: usize,
    cb_size: usize,
    dst_ptr: *mut f64,
    j0: usize,
    j1: usize,
) {
    use std::arch::x86_64::{_mm_sfence, _mm512_loadu_pd, _mm512_stream_pd};

    let mut off = packed_col_offset(cb_size, j0);
    for j in j0..j1 {
        let col = nelim + j;
        let len = cb_size - j;
        let mut s = unsafe { front_ptr.add(col * front_size + col) };
        let mut d = unsafe { dst_ptr.add(off) };
        let mut rem = len;

        let mis = (d as usize) & 63;
        if mis != 0 {
            let head = ((64 - mis) / 8).min(rem);
            for _ in 0..head {
                unsafe {
                    *d = *s;
                    s = s.add(1);
                    d = d.add(1);
                }
            }
            rem -= head;
        }

        while rem >= 32 {
            unsafe {
                let v0 = _mm512_loadu_pd(s);
                let v1 = _mm512_loadu_pd(s.add(8));
                let v2 = _mm512_loadu_pd(s.add(16));
                let v3 = _mm512_loadu_pd(s.add(24));
                _mm512_stream_pd(d, v0);
                _mm512_stream_pd(d.add(8), v1);
                _mm512_stream_pd(d.add(16), v2);
                _mm512_stream_pd(d.add(24), v3);
                s = s.add(32);
                d = d.add(32);
            }
            rem -= 32;
        }
        while rem >= 8 {
            unsafe {
                _mm512_stream_pd(d, _mm512_loadu_pd(s));
                s = s.add(8);
                d = d.add(8);
            }
            rem -= 8;
        }
        while rem > 0 {
            unsafe {
                *d = *s;
                s = s.add(1);
                d = d.add(1);
            }
            rem -= 1;
        }
        off += len;
    }
    _mm_sfence();
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn pack_cb_slab_avx2(
    front_ptr: *const f64,
    front_size: usize,
    nelim: usize,
    cb_size: usize,
    dst_ptr: *mut f64,
    j0: usize,
    j1: usize,
    nt: bool,
) {
    use std::arch::x86_64::{_mm_sfence, _mm256_loadu_pd, _mm256_storeu_pd, _mm256_stream_pd};

    let mut off = packed_col_offset(cb_size, j0);
    for j in j0..j1 {
        let col = nelim + j;
        let len = cb_size - j;
        let mut s = unsafe { front_ptr.add(col * front_size + col) };
        let mut d = unsafe { dst_ptr.add(off) };
        let mut rem = len;

        if nt {
            let mis = (d as usize) & 31;
            if mis != 0 {
                let head = ((32 - mis) / 8).min(rem);
                for _ in 0..head {
                    unsafe {
                        *d = *s;
                        s = s.add(1);
                        d = d.add(1);
                    }
                }
                rem -= head;
            }
            while rem >= 16 {
                unsafe {
                    let v0 = _mm256_loadu_pd(s);
                    let v1 = _mm256_loadu_pd(s.add(4));
                    let v2 = _mm256_loadu_pd(s.add(8));
                    let v3 = _mm256_loadu_pd(s.add(12));
                    _mm256_stream_pd(d, v0);
                    _mm256_stream_pd(d.add(4), v1);
                    _mm256_stream_pd(d.add(8), v2);
                    _mm256_stream_pd(d.add(12), v3);
                    s = s.add(16);
                    d = d.add(16);
                }
                rem -= 16;
            }
            while rem >= 4 {
                unsafe {
                    _mm256_stream_pd(d, _mm256_loadu_pd(s));
                    s = s.add(4);
                    d = d.add(4);
                }
                rem -= 4;
            }
        } else {
            while rem >= 16 {
                unsafe {
                    let v0 = _mm256_loadu_pd(s);
                    let v1 = _mm256_loadu_pd(s.add(4));
                    let v2 = _mm256_loadu_pd(s.add(8));
                    let v3 = _mm256_loadu_pd(s.add(12));
                    _mm256_storeu_pd(d, v0);
                    _mm256_storeu_pd(d.add(4), v1);
                    _mm256_storeu_pd(d.add(8), v2);
                    _mm256_storeu_pd(d.add(12), v3);
                    s = s.add(16);
                    d = d.add(16);
                }
                rem -= 16;
            }
            while rem >= 4 {
                unsafe {
                    _mm256_storeu_pd(d, _mm256_loadu_pd(s));
                    s = s.add(4);
                    d = d.add(4);
                }
                rem -= 4;
            }
        }
        while rem > 0 {
            unsafe {
                *d = *s;
                s = s.add(1);
                d = d.add(1);
            }
            rem -= 1;
        }
        off += len;
    }
    if nt {
        _mm_sfence();
    }
}

// ============================================================================
// Single-Child Direct-Compact & Unpacked Direct Extend-Add
// ============================================================================

/// Single-pass parallel lower-triangle compaction from child's trailing `(cb_size x cb_size)`
/// submatrix directly into a tight `(cb_size x cb_size)` parent front (skips `pack_cb`,
/// `zero_lower_triangle`, and `extend_add`).
fn direct_compact_lower_par(
    child_front: &[f64],
    child_ld: usize,
    child_nelim: usize,
    parent_front: &mut [f64],
    cb_size: usize,
    dispatch: Option<ParDispatch<'_>>,
) {
    if cb_size == 0 {
        return;
    }
    let lower_bytes = (cb_size * (cb_size + 1) / 2) * size_of::<f64>();
    let use_nt = lower_bytes > DEFAULT_NT_THRESHOLD_BYTES;
    let simd = active_simd_level();

    let Some(d) = dispatch.filter(|d| d.should_parallelize(cb_size, PAR_CB_THRESHOLD)) else {
        direct_compact_slab(
            child_front.as_ptr(),
            child_ld,
            child_nelim,
            parent_front.as_mut_ptr(),
            cb_size,
            0,
            cb_size,
            use_nt,
            simd,
        );
        return;
    };

    let slabs = (d.num_threads() * 4).clamp(1, cb_size);
    let bounds_buf = triangular_slab_bounds(cb_size, slabs);
    let bounds = bounds_buf.as_slice();
    let num_tasks = bounds.len() - 1;
    let src_p = SyncConstPtr(child_front.as_ptr());
    let dst_p = SyncMutPtr(parent_front.as_mut_ptr());

    d.parallel_for(num_tasks, |t| {
        let j0 = bounds[t];
        let j1 = bounds[t + 1];
        direct_compact_slab(
            src_p.as_ptr(),
            child_ld,
            child_nelim,
            dst_p.as_ptr(),
            cb_size,
            j0,
            j1,
            use_nt,
            simd,
        );
    });
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn direct_compact_slab(
    src_base: *const f64,
    child_ld: usize,
    child_nelim: usize,
    dst_base: *mut f64,
    cb_size: usize,
    j0: usize,
    j1: usize,
    use_nt: bool,
    simd: SimdLevel,
) {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = use_nt;
    match simd {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 if use_nt => unsafe {
            direct_compact_slab_avx512_nt(
                src_base,
                child_ld,
                child_nelim,
                dst_base,
                cb_size,
                j0,
                j1,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            direct_compact_slab_avx512(src_base, child_ld, child_nelim, dst_base, cb_size, j0, j1);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            direct_compact_slab_avx2(src_base, child_ld, child_nelim, dst_base, cb_size, j0, j1);
        },
        _ => {
            for j in j0..j1 {
                let s_col = child_nelim + j;
                let len = cb_size - j;
                let s = unsafe { src_base.add(s_col * child_ld + s_col) };
                let d = unsafe { dst_base.add(j * cb_size + j) };
                for k in 0..len {
                    unsafe {
                        *d.add(k) = 0.0 + *s.add(k);
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn direct_compact_slab_avx512_nt(
    src_base: *const f64,
    child_ld: usize,
    child_nelim: usize,
    dst_base: *mut f64,
    cb_size: usize,
    j0: usize,
    j1: usize,
) {
    use std::arch::x86_64::{
        _mm_sfence, _mm512_add_pd, _mm512_loadu_pd, _mm512_setzero_pd, _mm512_stream_pd,
    };

    let zero = _mm512_setzero_pd();
    for j in j0..j1 {
        let s_col = child_nelim + j;
        let mut s = unsafe { src_base.add(s_col * child_ld + s_col) };
        let mut d = unsafe { dst_base.add(j * cb_size + j) };
        let mut rem = cb_size - j;

        let mis = (d as usize) & 63;
        if mis != 0 {
            let head = ((64 - mis) / 8).min(rem);
            for _ in 0..head {
                unsafe {
                    *d = 0.0 + *s;
                    s = s.add(1);
                    d = d.add(1);
                }
            }
            rem -= head;
        }

        while rem >= 32 {
            unsafe {
                let v0 = _mm512_add_pd(zero, _mm512_loadu_pd(s));
                let v1 = _mm512_add_pd(zero, _mm512_loadu_pd(s.add(8)));
                let v2 = _mm512_add_pd(zero, _mm512_loadu_pd(s.add(16)));
                let v3 = _mm512_add_pd(zero, _mm512_loadu_pd(s.add(24)));
                _mm512_stream_pd(d, v0);
                _mm512_stream_pd(d.add(8), v1);
                _mm512_stream_pd(d.add(16), v2);
                _mm512_stream_pd(d.add(24), v3);
                s = s.add(32);
                d = d.add(32);
            }
            rem -= 32;
        }
        while rem >= 8 {
            unsafe {
                _mm512_stream_pd(d, _mm512_add_pd(zero, _mm512_loadu_pd(s)));
                s = s.add(8);
                d = d.add(8);
            }
            rem -= 8;
        }
        while rem > 0 {
            unsafe {
                *d = 0.0 + *s;
                s = s.add(1);
                d = d.add(1);
            }
            rem -= 1;
        }
    }
    _mm_sfence();
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn direct_compact_slab_avx512(
    src_base: *const f64,
    child_ld: usize,
    child_nelim: usize,
    dst_base: *mut f64,
    cb_size: usize,
    j0: usize,
    j1: usize,
) {
    use std::arch::x86_64::{_mm512_add_pd, _mm512_loadu_pd, _mm512_setzero_pd, _mm512_storeu_pd};

    let zero = _mm512_setzero_pd();
    for j in j0..j1 {
        let s_col = child_nelim + j;
        let mut s = unsafe { src_base.add(s_col * child_ld + s_col) };
        let mut d = unsafe { dst_base.add(j * cb_size + j) };
        let mut rem = cb_size - j;

        while rem >= 32 {
            unsafe {
                let v0 = _mm512_add_pd(zero, _mm512_loadu_pd(s));
                let v1 = _mm512_add_pd(zero, _mm512_loadu_pd(s.add(8)));
                let v2 = _mm512_add_pd(zero, _mm512_loadu_pd(s.add(16)));
                let v3 = _mm512_add_pd(zero, _mm512_loadu_pd(s.add(24)));
                _mm512_storeu_pd(d, v0);
                _mm512_storeu_pd(d.add(8), v1);
                _mm512_storeu_pd(d.add(16), v2);
                _mm512_storeu_pd(d.add(24), v3);
                s = s.add(32);
                d = d.add(32);
            }
            rem -= 32;
        }
        while rem >= 8 {
            unsafe {
                _mm512_storeu_pd(d, _mm512_add_pd(zero, _mm512_loadu_pd(s)));
                s = s.add(8);
                d = d.add(8);
            }
            rem -= 8;
        }
        while rem > 0 {
            unsafe {
                *d = 0.0 + *s;
                s = s.add(1);
                d = d.add(1);
            }
            rem -= 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn direct_compact_slab_avx2(
    src_base: *const f64,
    child_ld: usize,
    child_nelim: usize,
    dst_base: *mut f64,
    cb_size: usize,
    j0: usize,
    j1: usize,
) {
    use std::arch::x86_64::{_mm256_add_pd, _mm256_loadu_pd, _mm256_setzero_pd, _mm256_storeu_pd};

    let zero = _mm256_setzero_pd();
    for j in j0..j1 {
        let s_col = child_nelim + j;
        let mut s = unsafe { src_base.add(s_col * child_ld + s_col) };
        let mut d = unsafe { dst_base.add(j * cb_size + j) };
        let mut rem = cb_size - j;

        while rem >= 16 {
            unsafe {
                let v0 = _mm256_add_pd(zero, _mm256_loadu_pd(s));
                let v1 = _mm256_add_pd(zero, _mm256_loadu_pd(s.add(4)));
                let v2 = _mm256_add_pd(zero, _mm256_loadu_pd(s.add(8)));
                let v3 = _mm256_add_pd(zero, _mm256_loadu_pd(s.add(12)));
                _mm256_storeu_pd(d, v0);
                _mm256_storeu_pd(d.add(4), v1);
                _mm256_storeu_pd(d.add(8), v2);
                _mm256_storeu_pd(d.add(12), v3);
                s = s.add(16);
                d = d.add(16);
            }
            rem -= 16;
        }
        while rem >= 4 {
            unsafe {
                _mm256_storeu_pd(d, _mm256_add_pd(zero, _mm256_loadu_pd(s)));
                s = s.add(4);
                d = d.add(4);
            }
            rem -= 4;
        }
        while rem > 0 {
            unsafe {
                *d = 0.0 + *s;
                s = s.add(1);
                d = d.add(1);
            }
            rem -= 1;
        }
    }
}

/// Parallel fast `extend_add` directly from an unpacked child dense front (skips `pack_cb`).
#[allow(clippy::too_many_arguments)]
fn extend_add_unpacked_fast_par(
    parent_front: &mut [f64],
    parent_size: usize,
    child_front: &[f64],
    child_ld: usize,
    child_nelim: usize,
    cb_size: usize,
    rel_map: &[usize],
    dispatch: Option<ParDispatch<'_>>,
) {
    if cb_size == 0 {
        return;
    }
    let simd = active_simd_level();
    let plan = RelMapPlan::build(rel_map);

    let run_slab = |dst_base: *mut f64, j0: usize, j1: usize| {
        if plan.all_contiguous {
            let dst0 = plan.dst0;
            for j in j0..j1 {
                let s_col = child_nelim + j;
                let c_p = dst0 + j;
                let len = cb_size - j;
                unsafe {
                    add_contiguous(
                        dst_base.add(c_p * parent_size + c_p),
                        child_front.as_ptr().add(s_col * child_ld + s_col),
                        len,
                        simd,
                    );
                }
            }
            return;
        }

        let segs = plan.segments.as_slice();
        let mut first_seg = 0usize;
        while first_seg < segs.len() {
            let seg_end = match segs[first_seg] {
                MapSeg::Contiguous { src_start, len, .. } | MapSeg::Gapped { src_start, len } => {
                    src_start + len
                }
            };
            if seg_end > j0 {
                break;
            }
            first_seg += 1;
        }

        for j in j0..j1 {
            while first_seg < segs.len() {
                let seg_end = match segs[first_seg] {
                    MapSeg::Contiguous { src_start, len, .. }
                    | MapSeg::Gapped { src_start, len } => src_start + len,
                };
                if seg_end > j {
                    break;
                }
                first_seg += 1;
            }
            let s_col = child_nelim + j;
            let c_p = rel_map[j];
            let col_ptr = unsafe { dst_base.add(c_p * parent_size) };
            let col_src = unsafe { child_front.as_ptr().add(s_col * child_ld + s_col) };

            for &seg in &segs[first_seg..] {
                match seg {
                    MapSeg::Contiguous {
                        src_start,
                        dst_start,
                        len,
                    } => {
                        let skip = j.saturating_sub(src_start);
                        let eff_len = len - skip;
                        let src_off = (src_start + skip) - j;
                        let dst_off = dst_start + skip;
                        unsafe {
                            add_contiguous(
                                col_ptr.add(dst_off),
                                col_src.add(src_off),
                                eff_len,
                                simd,
                            );
                        }
                    }
                    MapSeg::Gapped { src_start, len } => {
                        let skip = j.saturating_sub(src_start);
                        let eff_len = len - skip;
                        let idx_start = src_start + skip;
                        let src_off = idx_start - j;
                        unsafe {
                            scatter_add_scalar_4x(
                                col_ptr,
                                col_src.add(src_off),
                                rel_map.as_ptr().add(idx_start),
                                eff_len,
                            );
                        }
                    }
                }
            }
        }
    };

    let Some(d) = dispatch.filter(|d| d.should_parallelize(cb_size, PAR_CB_THRESHOLD)) else {
        run_slab(parent_front.as_mut_ptr(), 0, cb_size);
        return;
    };

    let slabs = (d.num_threads() * 4).clamp(1, cb_size);
    let bounds_buf = triangular_slab_bounds(cb_size, slabs);
    let bounds = bounds_buf.as_slice();
    let num_tasks = bounds.len() - 1;
    let base = SyncMutPtr(parent_front.as_mut_ptr());

    d.parallel_for(num_tasks, |t| {
        let j0 = bounds[t];
        let j1 = bounds[t + 1];
        run_slab(base.as_ptr(), j0, j1);
    });
}

// ============================================================================
// Parallel Fallible L-Panel Extraction
// ============================================================================

/// Extracts column-major `front_size x nelim` `l_panel` into a reusable `Vec<f64>` with
/// fallible allocation, parallel memcpy for large panels, unit diagonal (`1.0`), zero 2x2
/// subdiagonal, and clean upper triangle.
fn extract_l_panel_into_par(
    front: &[f64],
    front_size: usize,
    nelim: usize,
    pivot_type: &[i8],
    dispatch: Option<ParDispatch<'_>>,
    l_panel: &mut Vec<f64>,
) -> Result<(), SolverError> {
    l_panel.clear();
    if nelim == 0 {
        return Ok(());
    }
    if nelim == 1 {
        if l_panel.capacity() > front_size.saturating_mul(4).max(65_536) {
            *l_panel = Vec::new();
        }
        if l_panel.capacity() < front_size {
            l_panel.try_reserve_exact(front_size).map_err(|_| {
                SolverError::OutOfMemory(format!(
                    "allocator OOM for l_panel ({:.2} MiB)",
                    (front_size as f64 * 8.0) / (1024.0 * 1024.0)
                ))
            })?;
        }
        l_panel.extend_from_slice(&front[..front_size]);
        l_panel[0] = 1.0;
        return Ok(());
    }
    let total = front_size
        .checked_mul(nelim)
        .ok_or_else(|| SolverError::OutOfMemory("l_panel size overflow".into()))?;
    assert!(
        front.len() >= total,
        "extract_l_panel_into_par front.len() ({}) < total ({total})",
        front.len()
    );
    assert!(
        pivot_type.len() >= nelim,
        "extract_l_panel_into_par pivot_type.len() ({}) < nelim ({nelim})",
        pivot_type.len()
    );
    if l_panel.capacity() > total.saturating_mul(4).max(65_536) {
        *l_panel = Vec::new();
    }
    if l_panel.capacity() < total {
        l_panel.try_reserve_exact(total).map_err(|_| {
            SolverError::OutOfMemory(format!(
                "allocator OOM for l_panel ({:.2} MiB)",
                (total as f64 * 8.0) / (1024.0 * 1024.0)
            ))
        })?;
    }
    let dst_base = l_panel.spare_capacity_mut()[..total].as_mut_ptr() as *mut f64;

    if let Some(d) = dispatch.filter(|d| total >= 262_144 && d.should_parallelize(front_size, 256))
    {
        let src_p = SyncConstPtr(front.as_ptr());
        let dst_p = SyncMutPtr(dst_base);
        let slabs = (d.num_threads() * 2).min(nelim);
        let chunk = nelim.div_ceil(slabs);
        d.parallel_for(slabs, |t| {
            let j0 = t * chunk;
            let j1 = (j0 + chunk).min(nelim);
            for j in j0..j1 {
                let col_off = j * front_size;
                unsafe {
                    let dst_col = dst_p.as_ptr().add(col_off);
                    if j > 0 {
                        std::ptr::write_bytes(dst_col, 0, j);
                    }
                    *dst_col.add(j) = 1.0;
                    let tail = front_size - j - 1;
                    if tail > 0 {
                        std::ptr::copy_nonoverlapping(
                            src_p.as_ptr().add(col_off + j + 1),
                            dst_col.add(j + 1),
                            tail,
                        );
                    }
                    if pivot_type[j] == 2 && j + 1 < nelim {
                        *dst_col.add(j + 1) = 0.0;
                    }
                }
            }
        });
    } else {
        let src_ptr = front.as_ptr();
        for j in 0..nelim {
            let col_off = j * front_size;
            unsafe {
                let dst_col = dst_base.add(col_off);
                if j > 0 {
                    std::ptr::write_bytes(dst_col, 0, j);
                }
                *dst_col.add(j) = 1.0;
                let tail = front_size - j - 1;
                if tail > 0 {
                    std::ptr::copy_nonoverlapping(
                        src_ptr.add(col_off + j + 1),
                        dst_col.add(j + 1),
                        tail,
                    );
                }
                if pivot_type[j] == 2 && j + 1 < nelim {
                    *dst_col.add(j + 1) = 0.0;
                }
            }
        }
    }

    // SAFETY: Every element in `0..total` (`0..j` zeroed, `j` = 1.0, `j+1..front_size` copied)
    // has been initialized.
    unsafe {
        l_panel.set_len(total);
    }

    Ok(())
}

// ============================================================================
// Exact Inertia Computation
// ============================================================================

/// Compute exact inertia, 2x2 pivot count, and zero pivot count from block-diagonal `D`.
pub(crate) fn compute_inertia_and_counts(
    d_diag: &[f64],
    d_sub: &[f64],
    pivot_type: &[i8],
) -> (Inertia, usize, usize) {
    let nelim = pivot_type.len();
    let mut inertia = Inertia::default();
    let mut num_2x2 = 0usize;
    let mut num_zero = 0usize;

    let mut k = 0usize;
    while k < nelim {
        match pivot_type[k] {
            1 => {
                let d = d_diag[k];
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
                debug_assert_eq!(pivot_type[k + 1], -2);
                num_2x2 += 1;
                let d11 = d_diag[k];
                let d22 = d_diag[k + 1];
                let d21 = if d_sub[k] != 0.0 {
                    d_sub[k]
                } else {
                    d_sub[k + 1]
                };

                let det = crate::kernel::pair::Pair::new(d11, d21, d22)
                    .map_or(0., |p| p.determinant_sign());
                if det < 0. {
                    inertia.positive += 1;
                    inertia.negative += 1;
                } else {
                    if det == 0. {
                        inertia.zero += 1;
                        num_zero += 1;
                    }
                    let remaining = if det == 0. { 1 } else { 2 };
                    let trace = d11 + d22;
                    if trace > 0. {
                        inertia.positive += remaining;
                    } else if trace < 0. {
                        inertia.negative += remaining;
                    } else {
                        inertia.zero += remaining;
                        num_zero += remaining;
                    }
                }
                k += 2;
            }
            -2 => {
                k += 1;
            }
            _ => {
                inertia.zero += 1;
                num_zero += 1;
                k += 1;
            }
        }
    }

    (inertia, num_2x2, num_zero)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn medium_contributions_and_dirty_fronts_are_reused() {
        let pool = CbBufferPool {
            buffers: Mutex::new(Vec::new()),
            max_cached: 8,
        };
        let mut ws = FrontWorkspace::default();
        for bytes in [128 * 1024, 192 * 1024, 512 * 1024] {
            let count = bytes / size_of::<f64>();
            let buf = ws.acquire_cb_buf(count, &pool).unwrap();
            let ptr = buf.as_ptr();
            ws.recycle_cb_buf(buf, &pool);
            let reused = ws.acquire_cb_buf(count, &pool).unwrap();
            assert_eq!(reused.as_ptr(), ptr);
        }
        let fronts = LargeFrontPool {
            buffers: Mutex::new(Vec::new()),
            large: Mutex::new(None),
            max_cached: 4,
        };
        assert!(ws.prepare_front(512, 4 << 20, &fronts).unwrap());
        ws.front.as_mut_slice()[0] = 123.;
        fronts.release(std::mem::replace(&mut ws.front, AlignedFrontBuffer::new()));
        assert!(!ws.prepare_front(480, 4 << 20, &fronts).unwrap());
        assert_eq!(ws.front.as_slice()[0], 123.);
        assert!(!ws.prepare_front(500, 4 << 20, &fronts).unwrap());
        assert!(ws.prepare_front(512, 1 << 20, &fronts).is_err());
    }

    #[test]
    fn test_compute_inertia_and_counts_mixed() {
        let d_diag = vec![3.0, 0.0, 0.0, 2e-250, 2e-250, -4.0, 0.0];
        let d_sub = vec![0.0, 1e250, 0.0, 1e-250, 0.0, 0.0, 0.0];
        let pivot_type = vec![1i8, 2, -2, 2, -2, 1, 0];

        let (inertia, num_2x2, num_zero) = compute_inertia_and_counts(&d_diag, &d_sub, &pivot_type);
        assert_eq!(
            inertia,
            Inertia {
                positive: 4,
                negative: 2,
                zero: 1,
            }
        );
        assert_eq!(num_2x2, 2);
        assert_eq!(num_zero, 1);
    }

    #[test]
    fn test_extend_add_fast_and_general_parity() {
        let cb = vec![10.0, 20.0, 30.0];

        let mut front_fast = vec![0.0; 16];
        extend_add_fast_par(&mut front_fast, 4, &cb, 2, &[1, 3], None);
        assert_eq!(front_fast[1 * 4 + 1], 10.0);
        assert_eq!(front_fast[1 * 4 + 3], 20.0);
        assert_eq!(front_fast[3 * 4 + 3], 30.0);

        let mut front_gen = vec![0.0; 16];
        extend_add_general_par(&mut front_gen, 4, &cb, 2, &[3, 1], None);
        assert_eq!(front_gen[3 * 4 + 3], 10.0);
        assert_eq!(front_gen[1 * 4 + 3], 20.0);
        assert_eq!(front_gen[1 * 4 + 1], 30.0);
    }

    #[test]
    fn test_aligned_front_buffer_oom_guard() {
        let mut buf = AlignedFrontBuffer::new();
        let err = buf.try_ensure_len(1024 * 1024, 1024).unwrap_err();
        assert!(matches!(err, SolverError::OutOfMemory(_)));
    }

    #[test]
    fn exact_last_child_preserves_addition_order_and_survives_sibling_delays() {
        let n = DIRECT_REUSE_THRESHOLD + 2;
        let pool = DagThreadPool::new(2);
        let opts = SolverOptions {
            scaling: false,
            num_threads: 2,
            ..Default::default()
        };
        for delay in [false, true] {
            // Column zero is the small sibling. Column one updates the
            // entire separator. All three contributions touch A[2,2].
            let mut rows: Vec<_> = (0..n).collect();
            let mut cols = rows.clone();
            let mut values = vec![1.; n];
            if delay {
                values[0] = 0.;
            }
            rows.push(2);
            cols.push(0);
            values.push(0.03);
            for i in 2..n {
                rows.push(i);
                cols.push(1);
                values.push(if i == 2 { 0.23 } else { 1. / 1024. });
            }
            let a = SymCscMatrix::from_triplets(n, &rows, &cols, &values).unwrap();
            let sym = crate::symbolic::assembly::build_symbolic_analysis(
                n,
                (0..n).collect(),
                (0..n).collect(),
                vec![0, 1, 2, n],
                vec![2, 2, -1],
                a.col_ptr.clone(),
                a.row_idx.clone(),
                (0..a.values.len()).collect(),
            );
            assert_eq!(sym.pattern_hash, a.pattern_hash());
            let num = factor_multifrontal(&a, &sym, &opts, &pool).unwrap();
            assert_eq!(num.stats.num_delayed_pivots, usize::from(delay));
            if !delay {
                let first = 1.0_f64 - 0.03 * 0.03 - 0.23 * 0.23;
                assert_ne!(first, 1.0_f64 - 0.23 * 0.23 - 0.03 * 0.03);
                assert_eq!(num.fronts[2].d_diag[0], first);
            }
            let x: Vec<_> = (0..n).map(|i| (i as f64 + 0.5).sin()).collect();
            let mut rhs = vec![0.; n];
            a.spmv(&x, &mut rhs);
            crate::numeric::solve::solve_in_place(&num, &sym, &mut rhs);
            let error = x
                .iter()
                .zip(rhs)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f64::max);
            assert!(error < 1e-11, "delay={delay}, error={error}");
        }
    }

    #[test]
    fn test_direct_compact_and_zero_lower_triangle() {
        let child_ld = 6;
        let nelim = 2;
        let cb_size = 4;
        let mut child = vec![0.0; child_ld * child_ld];
        for j in 0..cb_size {
            let c = nelim + j;
            for i in j..cb_size {
                let r = nelim + i;
                child[c * child_ld + r] = ((i * 10 + j) as f64) + 0.5;
            }
        }
        let mut parent = vec![99.0; cb_size * cb_size];
        direct_compact_lower_par(&child, child_ld, nelim, &mut parent, cb_size, None);
        for j in 0..cb_size {
            for i in j..cb_size {
                assert_eq!(parent[j * cb_size + i], ((i * 10 + j) as f64) + 0.5);
            }
        }
        zero_lower_triangle_par(&mut parent, cb_size, None);
        for j in 0..cb_size {
            for i in j..cb_size {
                assert_eq!(parent[j * cb_size + i], 0.0);
            }
        }
    }

    #[test]
    fn replay_uses_row_ids_and_never_forces_a_previous_delay() {
        let mut old = FrontFactorData::empty();
        old.front_rows = vec![21, 5, 20, 3, 22, 38, 40];
        old.front_size = 7;
        old.nelim = 3;
        old.pivot_type = vec![2, -2, 1];
        let mut replay = PivotReplay::default();
        replay.capture(&old, 20, 3, 5, 7);
        let hint = replay.hint(&[3, 5]).unwrap();
        assert_eq!(hint.col_order, [1, 4, 0, 3, 2]);
        assert_eq!(hint.pivot_type, [2, -2, 1, 0, 0]);
        let hint = replay.hint(&[5, 3]).unwrap();
        assert_eq!(hint.col_order, [1, 3, 0, 4, 2]);
        assert!(replay.hint(&[3, 8]).is_none());
        replay.capture(&old, 20, 3, 4, 6);
        assert!(replay.hint(&[5]).is_none());
    }

    fn build_indefinite_grid_csc(nx: usize, ny: usize, shift: f64) -> SymCscMatrix {
        let n = nx * ny;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for y in 0..ny {
            for x in 0..nx {
                let u = y * nx + x;
                let diag = if (x + y) % 2 == 0 {
                    4.0 + shift
                } else {
                    -(3.5 + shift)
                };
                rows.push(u);
                cols.push(u);
                vals.push(diag);
                if x + 1 < nx {
                    let v = u + 1;
                    rows.push(v);
                    cols.push(u);
                    vals.push(-1.0);
                }
                if y + 1 < ny {
                    let v = u + nx;
                    rows.push(v);
                    cols.push(u);
                    vals.push(-1.0);
                }
            }
        }
        SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap()
    }

    #[test]
    fn public_reuse_rejects_malformed_indices_even_with_a_cached_scale() {
        let mut a =
            SymCscMatrix::from_lower_csc(2, vec![0, 1, 2], vec![0, 1], vec![1., 2.]).unwrap();
        let opts = SolverOptions::default();
        let sym = crate::symbolic::analyze(&a, &opts).unwrap();
        let pool = DagThreadPool::new(1);
        let mut recycle = FactorBufferRecycle::default();
        let mut factor = |a: &SymCscMatrix| {
            factor_multifrontal_reuse(a, &sym, &opts, &pool, &mut recycle, true, true)
        };
        factor(&a).unwrap();
        a.row_idx[0] = usize::MAX;
        assert!(matches!(factor(&a), Err(SolverError::InvalidMatrix(_))));
        a.row_idx[0] = 0;
        a.col_ptr[1] = usize::MAX;
        assert!(matches!(factor(&a), Err(SolverError::InvalidMatrix(_))));
        a.col_ptr[1] = 1;
        factor(&a).unwrap();
    }

    #[test]
    fn a_small_error_in_scaled_units_can_erase_a_physical_coefficient() {
        let a = SymCscMatrix::from_lower_csc(2, vec![0, 2, 2], vec![0, 1], vec![1., 1.]).unwrap();
        let opts = SolverOptions {
            num_threads: 1,
            ..Default::default()
        };
        let pool = DagThreadPool::new(1);
        let sym = crate::symbolic::analyze(&a, &opts).unwrap();
        // A unit diagonal becomes 2^-80 in the equilibrated matrix. Losing
        // that term is invisible at the scale of the off-diagonal ones.
        let mut rounded = a.clone();
        rounded.values[0] = 0.;
        let s = 2_f64.powi(40);
        let (f, _) = factor_validated(
            &rounded,
            &sym,
            &opts,
            &pool,
            DEFAULT_MAX_FRONT_BYTES,
            &mut FactorBufferRecycle::new(),
            Instant::now(),
            &mut None,
            Some(vec![s.recip(), s]),
        )
        .unwrap();
        assert!(probe_scaled_backward_error(&a, &f, &sym) < 1e-20);
        assert!(probe_original_error(&a, &f, &sym).unwrap() > 0.1);
        let accurate = factor_multifrontal(&a, &sym, &opts, &pool).unwrap();
        assert!(probe_original_error(&a, &accurate, &sym).unwrap() < 1e-15);
    }

    #[test]
    fn scale_reuse_only_tolerates_structurally_forced_zeros() {
        // Row 2 is empty, with either an explicit or an implicit zero.
        // Making the first two rows equal adds a numerical dependency.
        for explicit in [false, true] {
            let mut a = SymCscMatrix::from_lower_csc(
                3,
                vec![0, 2, 3, 3 + usize::from(explicit)],
                if explicit {
                    vec![0, 1, 1, 2]
                } else {
                    vec![0, 1, 1]
                },
                if explicit {
                    vec![1., 0.5, 1., 0.]
                } else {
                    vec![1., 0.5, 1.]
                },
            )
            .unwrap();
            let pool = DagThreadPool::new(1);
            for static_reg in [0., 1e-10] {
                let opts = SolverOptions {
                    num_threads: 1,
                    static_reg,
                    ..Default::default()
                };
                let sym = crate::symbolic::analyze(&a, &opts).unwrap();
                let mut recycle = FactorBufferRecycle::new();
                for (value, missing) in [(0.5, 1), (0.25, 1), (0.5, 1), (1., 2), (0.5, 1)] {
                    a.values[1] = value;
                    let num = factor_multifrontal_reuse(
                        &a,
                        &sym,
                        &opts,
                        &pool,
                        &mut recycle,
                        false,
                        false,
                    )
                    .unwrap();
                    assert_eq!(
                        num.stats.num_zero_pivots + num.stats.num_static_reg,
                        missing
                    );
                    assert_eq!(recycle.has_cached_scale, missing == 1);
                    recycle.stash_numeric(num);
                }
            }
        }
    }

    #[test]
    fn test_factor_buffer_recycle_zero_alloc_and_parity() {
        let mat1 = build_indefinite_grid_csc(32, 32, 0.0);
        let mat2 = build_indefinite_grid_csc(32, 32, 0.25);
        let opts = SolverOptions {
            num_threads: 2,
            ..SolverOptions::default()
        };
        let sym = crate::symbolic::analyze(&mat1, &opts).unwrap();
        let pool = DagThreadPool::new(2);
        let mut recycle = FactorBufferRecycle::default();

        let num1 = factor_multifrontal_reuse(&mat1, &sym, &opts, &pool, &mut recycle, true, false)
            .unwrap();
        let l_ptrs_1: Vec<(*const f64, usize)> = num1
            .fronts
            .iter()
            .map(|f| (f.l_panel.as_ptr(), f.l_panel.capacity()))
            .collect();
        let r_ptrs_1: Vec<(*const usize, usize)> = num1
            .fronts
            .iter()
            .map(|f| (f.front_rows.as_ptr(), f.front_rows.capacity()))
            .collect();

        recycle.stash_numeric(num1);
        let num2 =
            factor_multifrontal_reuse(&mat2, &sym, &opts, &pool, &mut recycle, true, true).unwrap();
        let fresh2 = factor_multifrontal(&mat2, &sym, &opts, &pool).unwrap();

        assert_eq!(num2.stats.inertia, fresh2.stats.inertia);
        assert_eq!(num2.fronts.len(), fresh2.fronts.len());
        // With cached equilibration scaling enabled, `num2` reuses `mat1`'s valid scaling `D_1`
        // instead of recomputing `D_2`, so `L` differs by the positive diagonal similarity while
        // solving `mat2 * x = b` to machine precision with identical inertia and zero reallocs.
        let n = mat2.n;
        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.23).sin()).collect();
        let mut b = vec![0.0f64; n];
        mat2.spmv(&x_true, &mut b);
        let mut x_rec = b.clone();
        let mut x_fresh = b.clone();
        crate::numeric::solve::solve_in_place(&num2, &sym, &mut x_rec);
        crate::numeric::solve::solve_in_place(&fresh2, &sym, &mut x_fresh);
        let max_diff = x_rec
            .iter()
            .zip(x_fresh.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff < 1e-12,
            "recycled vs fresh solve diff {max_diff:e}"
        );

        let mut reused_l = 0usize;
        let mut reused_r = 0usize;
        for (s, f_rec) in num2.fronts.iter().enumerate() {
            if f_rec.l_panel.len() <= l_ptrs_1[s].1 && l_ptrs_1[s].1 > 0 {
                assert_eq!(f_rec.l_panel.as_ptr(), l_ptrs_1[s].0);
                reused_l += 1;
            }
            if f_rec.front_rows.len() <= r_ptrs_1[s].1 && r_ptrs_1[s].1 > 0 {
                assert_eq!(f_rec.front_rows.as_ptr(), r_ptrs_1[s].0);
                reused_r += 1;
            }
        }
        assert!(reused_l > 0 && reused_r > 0);
    }

    #[test]
    fn factor_buffer_recovers_after_front_budget_rejection() {
        let mat = build_indefinite_grid_csc(32, 32, 0.0);
        for num_threads in [1, 2] {
            let opts = SolverOptions {
                num_threads,
                ..SolverOptions::default()
            };
            let sym = crate::symbolic::analyze(&mat, &opts).unwrap();
            let pool = DagThreadPool::new(num_threads);
            let mut recycle = FactorBufferRecycle::default();
            let num =
                factor_multifrontal_reuse(&mat, &sym, &opts, &pool, &mut recycle, false, false)
                    .unwrap();
            let inertia = num.stats.inertia;
            recycle.stash_numeric(num);
            let err = factor_multifrontal_with_budget_reuse(
                &mat,
                &sym,
                &opts,
                &pool,
                16,
                &mut recycle,
                false,
                false,
            )
            .unwrap_err();
            assert!(matches!(err, SolverError::OutOfMemory(_)));
            let recovered =
                factor_multifrontal_reuse(&mat, &sym, &opts, &pool, &mut recycle, false, false)
                    .unwrap();
            assert_eq!(recovered.stats.inertia, inertia);
            let mut b = vec![0.; mat.n];
            mat.spmv(&vec![1.; mat.n], &mut b);
            crate::numeric::solve::solve_in_place(&recovered, &sym, &mut b);
            assert!(b.iter().all(|v| (v - 1.).abs() < 1e-12));
        }
    }

    #[test]
    fn test_fused_equilibrate_scatter_matches_ruiz_values_par() {
        let mut mat = build_indefinite_grid_csc(10, 10, 0.1);
        // Introduce strong row/column scaling disparity (non-unit scale).
        for j in 0..mat.n {
            let factor = if j % 3 == 0 {
                1e6
            } else if j % 3 == 1 {
                1e-5
            } else {
                1.0
            };
            for k in mat.col_ptr[j]..mat.col_ptr[j + 1] {
                let i = mat.row_idx[k];
                let fi = if i % 3 == 0 {
                    1e6
                } else if i % 3 == 1 {
                    1e-5
                } else {
                    1.0
                };
                mat.values[k] *= factor * fi;
            }
        }
        let opts = SolverOptions {
            num_threads: 2,
            scaling: true,
            ..SolverOptions::default()
        };
        let sym = crate::symbolic::analyze(&mat, &opts).unwrap();
        let pool = DagThreadPool::new(2);

        let (ref_scale, ref_vals) = mat.ruiz_equilibrate_values_par(10, 1e-2, &pool);
        let ref_perm_vals: Vec<f64> = sym.perm_val_map.iter().map(|&idx| ref_vals[idx]).collect();

        let scale = mat.equilibrate_scale_only_par(10, 1e-2, &pool);
        assert_eq!(scale, ref_scale);

        let mut perm_vals = Vec::new();
        let mut perm_scale = Vec::new();
        scatter_scaled_perm_vals(
            &mat.values,
            &scale,
            true,
            &sym,
            &pool,
            &mut perm_vals,
            &mut perm_scale,
        )
        .unwrap();
        assert_eq!(perm_vals, ref_perm_vals);
    }

    #[test]
    fn test_aligned_front_buffer_zero_initialized() {
        let mut buf = AlignedFrontBuffer::new();
        buf.try_ensure_len(64, 1024 * 1024).unwrap();
        assert_eq!(buf.as_slice().len(), 64);
        assert!(buf.as_slice().iter().all(|&x| x == 0.0));
        // Grow forces a fresh zeroed allocation.
        buf.as_mut_slice()[0] = 42.0;
        buf.try_ensure_len(256, 1024 * 1024).unwrap();
        assert_eq!(buf.as_slice().len(), 256);
        assert!(buf.as_slice().iter().all(|&x| x == 0.0));
    }
}
