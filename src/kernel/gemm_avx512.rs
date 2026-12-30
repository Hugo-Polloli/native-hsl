//! High-performance BLAS-3 GEMM / SYRK update microkernels (`C <- C - A * B^T`)
//! and SIMD panel micro-ops for `native-hsl`.
//!
//! Runtime-dispatched across:
//! - AVX-512 (`avx512f,fma` only, KNL-compatible, zero `avx512dq` instructions):
//!   - 24x8 ZMM register-blocked microkernel (`KC = 256`, 24 ZMM accumulators, zero spills,
//!     tail-64 `C` software prefetch, TLB-blocked `A`/`B` packers, adaptive 2D macro-tiles)
//!   - Shared once-only parallel `A`/`B` panel packing via [`gemm_nt_lower_sub_par`] /
//!     [`gemm_nt_rect_sub_par`]
//!   - Small-front unpacked fast path (`m <= 24`) avoiding BLIS packing overhead
//! - AVX2 (`avx2,fma`):
//!   - 8x6 YMM register-blocked microkernel (`NC = 240`, 15/16 YMM registers, zero spills)
//!   - Small-front unpacked fast path (`m <= 24`) + shared parallel packing
//! - AArch64 NEON: packed 8x6 tiles and triangular edge masks
//! - Scalar fallback: 4x4 register-blocked cache-tiled microkernel
//!
//! Also exports B06's vectorized panel micro-ops (`simd_argmax_abs`, `simd_max_abs`,
//! `simd_scale_and_copy`, `simd_apply_2x2_panel`, `simd_left_looking_update`,
//! `simd_swap_slices`, and helpers) for `dense_ldlt.rs` and `solve.rs`.
//!
//! All matrices are column-major:
//! - `A` is `m x k` with leading dimension `lda` (`A[i, p] = a[p * lda + i]`)
//! - `B` is `n x k` with leading dimension `ldb` (`B[j, p] = b[p * ldb + j]`)
//! - `C` is `m x n` with leading dimension `ldc` (`C[i, j] = c[j * ldc + i]`)

#![allow(clippy::too_many_arguments)]

#[cfg(target_arch = "x86_64")]
use std::cell::RefCell;
#[cfg(target_arch = "x86_64")]
use std::sync::Mutex;

use super::{SimdLevel, active_simd_level};
use crate::parallel::dag_pool::DagThreadPool;

// ============================================================================
// Constants, Aligned Buffers & Reusable Packing Workspaces
// ============================================================================

/// AVX-512 `24x8` microkernel geometry & cache blocking (Zen 5 48 KB L1D / 1 MB L2 / 96 MB L3).
#[cfg(target_arch = "x86_64")]
const MR_AVX512: usize = 24;
#[cfg(target_arch = "x86_64")]
const NR_AVX512: usize = 8;

/// AVX2 `8x6` microkernel geometry (`NC = 240` is a multiple of `LCM(8, 6, 4) = 24`).
#[cfg(target_arch = "x86_64")]
const MR_AVX2: usize = 8;
#[cfg(target_arch = "x86_64")]
const NR_AVX2: usize = 6;
#[cfg(target_arch = "x86_64")]
const MC_AVX2: usize = 128;
#[cfg(target_arch = "x86_64")]
const NC_AVX2: usize = 240;
#[cfg(target_arch = "x86_64")]
const KC_AVX2: usize = 128;

/// Small-front threshold below which unpacked SIMD fast paths bypass BLIS packing overhead.
#[cfg(target_arch = "x86_64")]
const SMALL_FRONT_M: usize = 24;
#[cfg(target_arch = "x86_64")]
const SMALL_RECT_N: usize = 32;

/// Scalar cache-blocking and register-blocking sizes.
const MC_SCALAR: usize = 128;
const NC_SCALAR: usize = 240;
const KC_SCALAR: usize = 128;
const MR_SCALAR: usize = 4;
const NR_SCALAR: usize = 4;

/// Cap cached shared packing workspace size (~64 MB total per workspace) and pool count.
#[cfg(target_arch = "x86_64")]
const MAX_CACHED_WORKSPACE_CHUNKS: usize = 1_048_576; // 1M * 64B = 64 MB
#[cfg(target_arch = "x86_64")]
const MAX_CACHED_WORKSPACES: usize = 4;

#[cfg(target_arch = "x86_64")]
#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Align64([f64; 8]);

#[cfg(target_arch = "x86_64")]
#[repr(C, align(32))]
struct TileBuf8x6([f64; MR_AVX2 * NR_AVX2]);

#[derive(Clone, Copy)]
struct SyncConstPtr(*const f64);
unsafe impl Send for SyncConstPtr {}
unsafe impl Sync for SyncConstPtr {}
impl SyncConstPtr {
    #[inline(always)]
    fn ptr(&self) -> *const f64 {
        self.0
    }
}

#[derive(Clone, Copy)]
struct SyncMutPtr(*mut f64);
unsafe impl Send for SyncMutPtr {}
unsafe impl Sync for SyncMutPtr {}
impl SyncMutPtr {
    #[inline(always)]
    fn ptr(&self) -> *mut f64 {
        self.0
    }
}

/// Reusable 64-byte-aligned packing arena + tile scratch list (zero per-call OS page faults).
#[cfg(target_arch = "x86_64")]
struct PackWorkspace {
    a: Vec<Align64>,
    b: Vec<Align64>,
    tiles: Vec<(usize, usize, usize, usize)>,
}

#[cfg(target_arch = "x86_64")]
impl PackWorkspace {
    fn new() -> Self {
        Self {
            a: Vec::new(),
            b: Vec::new(),
            tiles: Vec::with_capacity(512),
        }
    }

    #[inline]
    fn ensure_a(&mut self, floats: usize) -> *mut f64 {
        let chunks = floats.div_ceil(8);
        if self.a.len() < chunks {
            self.a.resize(chunks, Align64([0.0; 8]));
        }
        self.a.as_mut_ptr() as *mut f64
    }

    #[inline]
    fn ensure_b(&mut self, floats: usize) -> *mut f64 {
        let chunks = floats.div_ceil(8);
        if self.b.len() < chunks {
            self.b.resize(chunks, Align64([0.0; 8]));
        }
        self.b.as_mut_ptr() as *mut f64
    }
}

#[cfg(target_arch = "x86_64")]
thread_local! {
    static TL_WORKSPACE: RefCell<PackWorkspace> = RefCell::new(PackWorkspace::new());
}

#[cfg(target_arch = "x86_64")]
static SHARED_WORKSPACES: Mutex<Vec<PackWorkspace>> = Mutex::new(Vec::new());

/// RAII lease for a shared packing workspace (panic-safe, concurrent-caller-safe, zero page faults).
#[cfg(target_arch = "x86_64")]
struct SharedWorkspaceLease {
    ws: Option<PackWorkspace>,
}

#[cfg(target_arch = "x86_64")]
impl SharedWorkspaceLease {
    fn acquire() -> Self {
        let ws = {
            let mut pool = SHARED_WORKSPACES.lock().unwrap_or_else(|e| e.into_inner());
            pool.pop().unwrap_or_else(PackWorkspace::new)
        };
        Self { ws: Some(ws) }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut PackWorkspace {
        self.ws.as_mut().unwrap()
    }
}

#[cfg(target_arch = "x86_64")]
impl Drop for SharedWorkspaceLease {
    fn drop(&mut self) {
        if let Some(ws) = self.ws.take() {
            if ws.a.len() + ws.b.len() <= MAX_CACHED_WORKSPACE_CHUNKS {
                let mut pool = SHARED_WORKSPACES.lock().unwrap_or_else(|e| e.into_inner());
                if pool.len() < MAX_CACHED_WORKSPACES {
                    pool.push(ws);
                }
            }
        }
    }
}

// ============================================================================
// Bounds Validation
// ============================================================================

#[inline]
fn required_col_major_len(rows: usize, cols: usize, ld: usize) -> usize {
    if rows == 0 || cols == 0 {
        return 0;
    }
    (cols - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(rows))
        .expect("matrix stride/dimension overflow")
}

#[inline]
fn check_rect_bounds(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &[f64],
    ldc: usize,
) {
    assert!(lda >= m, "lda ({lda}) < m ({m})");
    assert!(ldb >= n, "ldb ({ldb}) < n ({n})");
    assert!(ldc >= m, "ldc ({ldc}) < m ({m})");

    let req_a = required_col_major_len(m, k, lda);
    let req_b = required_col_major_len(n, k, ldb);
    let req_c = required_col_major_len(m, n, ldc);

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

#[inline]
fn check_lower_tile_bounds(
    i1: usize,
    j1_eff: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &[f64],
    ldc: usize,
) {
    assert!(lda >= i1, "lda ({lda}) < i1 ({i1})");
    assert!(ldb >= j1_eff, "ldb ({ldb}) < j1_eff ({j1_eff})");
    assert!(ldc >= i1, "ldc ({ldc}) < i1 ({i1})");

    let req_a = required_col_major_len(i1, k, lda);
    let req_b = required_col_major_len(j1_eff, k, ldb);
    let req_c = required_col_major_len(i1, j1_eff, ldc);

    assert!(
        a.len() >= req_a,
        "a.len() ({}) < required ({req_a}) for i1={i1}, k={k}, lda={lda}",
        a.len()
    );
    assert!(
        b.len() >= req_b,
        "b.len() ({}) < required ({req_b}) for j1_eff={j1_eff}, k={k}, ldb={ldb}",
        b.len()
    );
    assert!(
        c.len() >= req_c,
        "c.len() ({}) < required ({req_c}) for i1={i1}, j1_eff={j1_eff}, ldc={ldc}",
        c.len()
    );
}

// ============================================================================
// Public Runtime-Dispatched BLAS-3 API (1T & Parallel Shared-Pack)
// ============================================================================

/// Computes the lower triangle (`i >= j`) of `C <- C - A * B^T`, where
/// `A` is `m x k` (col-major, stride `lda`), `B` is `m x k` (col-major, stride `ldb`),
/// and `C` is `m x m` (col-major, stride `ldc`).
///
/// Never reads or writes elements in the strict upper triangle (`i < j`).
pub fn gemm_nt_lower_sub(
    m: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    gemm_nt_lower_sub_with_level(active_simd_level(), m, k, a, lda, b, ldb, c, ldc);
}

/// Computes the full rectangular update `C <- C - A * B^T`, where
/// `A` is `m x k` (col-major, stride `lda`), `B` is `n x k` (col-major, stride `ldb`),
/// and `C` is `m x n` (col-major, stride `ldc`).
pub fn gemm_nt_rect_sub(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    gemm_nt_rect_sub_with_level(active_simd_level(), m, n, k, a, lda, b, ldb, c, ldc);
}

/// Computes the 2D tile `[i0..i1) x [j0..j1)` (clipped to the lower triangle `i >= j`)
/// of `C <- C - A * B^T`, where `A` has at least `i1` rows (`k` cols, stride `lda`),
/// `B` has at least `min(j1, i1)` rows (`k` cols, stride `ldb`), and `C` has stride `ldc`.
///
/// Only reads and writes `c[j * ldc + i]` for `i in i0..i1`, `j in j0..j1`, `i >= j`.
pub fn gemm_nt_lower_sub_tile(
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    gemm_nt_lower_sub_tile_with_level(
        active_simd_level(),
        i0,
        i1,
        j0,
        j1,
        k,
        a,
        lda,
        b,
        ldb,
        c,
        ldc,
    );
}

/// Multi-threaded lower-triangular `C_lower <- C_lower - A * B^T` using B03's shared once-only
/// TLB-blocked `A`/`B` panel packing and adaptive 2D dynamic macro-tile execution on `pool`.
///
/// Never reads or writes elements in the strict upper triangle (`i < j`).
pub fn gemm_nt_lower_sub_par(
    m: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    pool: &DagThreadPool,
) {
    gemm_nt_lower_sub_par_with_level(active_simd_level(), m, k, a, lda, b, ldb, c, ldc, pool);
}

/// Multi-threaded rectangular `C <- C - A * B^T` using shared once-only TLB-blocked `A`/`B`
/// panel packing and adaptive 2D dynamic macro-tile execution on `pool`.
pub fn gemm_nt_rect_sub_par(
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    pool: &DagThreadPool,
) {
    gemm_nt_rect_sub_par_with_level(active_simd_level(), m, n, k, a, lda, b, ldb, c, ldc, pool);
}

/// Maps `SimdLevel` to a total order (`Scalar < Avx2 < Avx512`) for clamping.
#[inline]
fn simd_level_rank(level: SimdLevel) -> u8 {
    match level {
        SimdLevel::Scalar => 0,
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => 1,
        SimdLevel::Avx2 => 1,
        SimdLevel::Avx512 => 2,
    }
}

/// Clamps caller-requested `level` to `active_simd_level()` so safe public APIs can never
/// dispatch unsupported AVX-512/AVX2 instructions (`SIGILL` / UB) on narrower CPUs.
#[inline]
fn clamp_simd_level(level: SimdLevel) -> SimdLevel {
    let active = active_simd_level();
    #[cfg(target_arch = "aarch64")]
    if !matches!(level, SimdLevel::Scalar) {
        return active;
    }
    if simd_level_rank(level) <= simd_level_rank(active) {
        level
    } else {
        active
    }
}

/// Level-explicit [`gemm_nt_rect_sub`] for cross-ISA testing and benchmarking.
pub fn gemm_nt_rect_sub_with_level(
    level: SimdLevel,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    let level = clamp_simd_level(level);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    check_rect_bounds(m, n, k, a, lda, b, ldb, c, ldc);

    // SAFETY: the strided extents are checked above and C is exclusively borrowed.
    unsafe {
        dispatch_rect_raw(
            level,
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
}

/// Level-explicit [`gemm_nt_lower_sub`] for cross-ISA testing and benchmarking.
pub fn gemm_nt_lower_sub_with_level(
    level: SimdLevel,
    m: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    let level = clamp_simd_level(level);
    if m == 0 || k == 0 {
        return;
    }
    check_rect_bounds(m, m, k, a, lda, b, ldb, c, ldc);

    // SAFETY: the strided extents are checked above and C is exclusively borrowed.
    unsafe {
        dispatch_lower_raw(
            level,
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
}

/// Level-explicit [`gemm_nt_lower_sub_tile`] for cross-ISA testing and benchmarking.
pub fn gemm_nt_lower_sub_tile_with_level(
    level: SimdLevel,
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
) {
    let level = clamp_simd_level(level);
    if i0 >= i1 || j0 >= j1 || i1 <= j0 || k == 0 {
        return;
    }
    let j1_eff = j1.min(i1);
    check_lower_tile_bounds(i1, j1_eff, k, a, lda, b, ldb, c, ldc);

    let a_base = a.as_ptr();
    let b_base = b.as_ptr();
    let c_base = c.as_mut_ptr();

    // Case 1: entire effective tile is strictly below or on the diagonal (i0 >= j1_eff).
    if i0 >= j1_eff {
        let m_tile = i1 - i0;
        let n_tile = j1_eff - j0;
        unsafe {
            dispatch_rect_raw(
                level,
                m_tile,
                n_tile,
                k,
                a_base.add(i0),
                lda,
                b_base.add(j0),
                ldb,
                c_base.add(j0 * ldc + i0),
                ldc,
            );
        }
        return;
    }

    // Case 2: tile intersects the diagonal. Decompose into up to 3 disjoint regions:
    //   1. Left rect:     [i0..i1)     x [j0..d0)      (if j0 < d0)
    //   2. Diag triangle: [d0..j1_eff) x [d0..j1_eff)  (lower triangle, i >= j)
    //   3. Bottom rect:   [j1_eff..i1) x [d0..j1_eff)  (if j1_eff < i1)
    let d0 = i0.max(j0);

    if j0 < d0 {
        let m_left = i1 - i0;
        let n_left = d0 - j0;
        unsafe {
            dispatch_rect_raw(
                level,
                m_left,
                n_left,
                k,
                a_base.add(i0),
                lda,
                b_base.add(j0),
                ldb,
                c_base.add(j0 * ldc + i0),
                ldc,
            );
        }
    }

    let tri_n = j1_eff - d0;
    if tri_n > 0 {
        unsafe {
            dispatch_lower_raw(
                level,
                tri_n,
                k,
                a_base.add(d0),
                lda,
                b_base.add(d0),
                ldb,
                c_base.add(d0 * ldc + d0),
                ldc,
            );
        }
    }

    if j1_eff < i1 {
        let m_bot = i1 - j1_eff;
        let n_bot = j1_eff - d0;
        unsafe {
            dispatch_rect_raw(
                level,
                m_bot,
                n_bot,
                k,
                a_base.add(j1_eff),
                lda,
                b_base.add(d0),
                ldb,
                c_base.add(d0 * ldc + j1_eff),
                ldc,
            );
        }
    }
}

/// Level-explicit [`gemm_nt_lower_sub_par`] for cross-ISA testing and benchmarking.
pub fn gemm_nt_lower_sub_par_with_level(
    level: SimdLevel,
    m: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    pool: &DagThreadPool,
) {
    let level = clamp_simd_level(level);
    if m == 0 || k == 0 {
        return;
    }
    check_rect_bounds(m, m, k, a, lda, b, ldb, c, ldc);

    if pool.num_threads() <= 1 || m <= 48 || (k <= 2 && m < 256) || (k <= 16 && m < 96) {
        gemm_nt_lower_sub_with_level(level, m, k, a, lda, b, ldb, c, ldc);
        return;
    }

    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_mut_ptr();

    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::gemm_nt_lower_sub_par_avx512(m, k, a_ptr, lda, b_ptr, ldb, c_ptr, ldc, pool);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::gemm_nt_lower_sub_par_avx2(m, k, a_ptr, lda, b_ptr, ldb, c_ptr, ldc, pool);
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe {
            super::gemm_neon::update::<true>(
                m,
                m,
                k,
                a_ptr,
                lda,
                b_ptr,
                ldb,
                c_ptr,
                ldc,
                Some(pool),
            );
        },
        _ => unsafe {
            gemm_nt_lower_sub_par_scalar(m, k, a_ptr, lda, b_ptr, ldb, c_ptr, ldc, pool);
        },
    }
}

/// Level-explicit [`gemm_nt_rect_sub_par`] for cross-ISA testing and benchmarking.
pub fn gemm_nt_rect_sub_par_with_level(
    level: SimdLevel,
    m: usize,
    n: usize,
    k: usize,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    c: &mut [f64],
    ldc: usize,
    pool: &DagThreadPool,
) {
    let level = clamp_simd_level(level);
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    check_rect_bounds(m, n, k, a, lda, b, ldb, c, ldc);

    if pool.num_threads() <= 1
        || (m <= 48 && n <= 64)
        || (k <= 2 && m.saturating_mul(n) < 65_536)
        || (k <= 16 && m <= 96 && n <= 96)
    {
        gemm_nt_rect_sub_with_level(level, m, n, k, a, lda, b, ldb, c, ldc);
        return;
    }

    let a_ptr = a.as_ptr();
    let b_ptr = b.as_ptr();
    let c_ptr = c.as_mut_ptr();

    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::gemm_nt_rect_sub_par_avx512(m, n, k, a_ptr, lda, b_ptr, ldb, c_ptr, ldc, pool);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::gemm_nt_rect_sub_par_avx2(m, n, k, a_ptr, lda, b_ptr, ldb, c_ptr, ldc, pool);
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe {
            super::gemm_neon::update::<false>(
                m,
                n,
                k,
                a_ptr,
                lda,
                b_ptr,
                ldb,
                c_ptr,
                ldc,
                Some(pool),
            );
        },
        _ => unsafe {
            gemm_nt_rect_sub_par_scalar(m, n, k, a_ptr, lda, b_ptr, ldb, c_ptr, ldc, pool);
        },
    }
}

#[inline]
pub(super) unsafe fn dispatch_rect_raw(
    level: SimdLevel,
    m: usize,
    n: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
) {
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::gemm_nt_rect_sub_avx512(m, n, k, a, lda, b, ldb, c, ldc);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::gemm_nt_rect_sub_avx2(m, n, k, a, lda, b, ldb, c, ldc);
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe {
            super::gemm_neon::update::<false>(m, n, k, a, lda, b, ldb, c, ldc, None);
        },
        _ => unsafe {
            gemm_nt_rect_sub_scalar(m, n, k, a, lda, b, ldb, c, ldc);
        },
    }
}

#[inline]
unsafe fn dispatch_lower_raw(
    level: SimdLevel,
    m: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
) {
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            avx512::gemm_nt_lower_sub_avx512(m, k, a, lda, b, ldb, c, ldc);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            avx2::gemm_nt_lower_sub_avx2(m, k, a, lda, b, ldb, c, ldc);
        },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe {
            super::gemm_neon::update::<true>(m, m, k, a, lda, b, ldb, c, ldc, None);
        },
        _ => unsafe {
            gemm_nt_lower_sub_scalar(m, k, a, lda, b, ldb, c, ldc);
        },
    }
}

/// Adaptive 2D macro-tile sizes `(mc, nc_slab)` tuned for 1 MB L2 + multi-core load balance.
#[cfg(target_arch = "x86_64")]
#[inline]
fn choose_2d_tiles(m: usize, kc: usize, nr: usize, mr: usize, parallel: bool) -> (usize, usize) {
    if !parallel {
        let (raw_mc, raw_nc) = if kc <= 128 {
            (240usize, 192usize)
        } else {
            (168usize, 96usize)
        };
        let mc = (raw_mc / mr).max(1) * mr;
        let nc = (raw_nc / nr).max(1) * nr;
        return (mc, nc);
    }
    let (raw_mc, raw_nc) = if m <= 768 {
        (72usize, 48usize)
    } else if m <= 1536 {
        (120, 64)
    } else if m <= 3072 {
        (192, 80)
    } else if kc <= 128 {
        (240, 96)
    } else {
        (192, 96)
    };
    let mc = (raw_mc / mr).max(1) * mr;
    let nc = (raw_nc / nr).max(1) * nr;
    (mc, nc)
}

// ============================================================================
// AVX-512 Backend (B03 24x8 Microkernel + TLB-Blocked Packers + Small-Front Fast Path)
// Uses ONLY `avx512f,fma` (KNL-compatible, zero `avx512dq` instructions!)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx512 {
    use std::arch::x86_64::*;

    use super::{
        MR_AVX512, NR_AVX512, SharedWorkspaceLease, SyncConstPtr, SyncMutPtr, TL_WORKSPACE,
    };
    use crate::parallel::dag_pool::DagThreadPool;

    /// Returns an 8-bit AVX-512 mask for lanes `0..8` satisfying `lo <= base + lane < hi`.
    #[inline(always)]
    fn lane_mask(base: usize, lo: usize, hi: usize) -> __mmask8 {
        let start = lo.saturating_sub(base).min(8);
        let end = hi.saturating_sub(base).min(8);
        if start >= end {
            0
        } else {
            let len = end - start;
            let ones: u8 = if len == 8 { 0xFF } else { (1u8 << len) - 1 };
            ones << start
        }
    }

    /// TLB- & L1D-set-conflict-free `MR = 24` packer.
    ///
    /// Uses `batch = 4` (strictly below Zen 5's 12-way L1D associativity so 48 KiB strip strides
    /// never conflict-thrash L1D) and tiles `p` in chunks of 16 (`<= 16` 4 KiB pages per batch).
    /// Partial tail strip (`m % 24 != 0`) uses masked AVX-512 zero-loads (zero scalar loops).
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_strips_24(
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        a: *const f64,
        lda: usize,
        dst_base: *mut f64,
    ) {
        let full_s1 = s1.min(m / MR_AVX512);
        let mut s = s0;
        while s < full_s1 {
            let batch = (full_s1 - s).min(4);
            let mut p0 = 0usize;
            while p0 < kc {
                let p1 = (p0 + 16).min(kc);
                for p in p0..p1 {
                    unsafe {
                        let col = a.add(p * lda + s * MR_AVX512);
                        if batch == 4 {
                            let d0 = dst_base.add((s * kc + p) * MR_AVX512);
                            let d1 = dst_base.add(((s + 1) * kc + p) * MR_AVX512);
                            let d2 = dst_base.add(((s + 2) * kc + p) * MR_AVX512);
                            let d3 = dst_base.add(((s + 3) * kc + p) * MR_AVX512);
                            _mm512_store_pd(d0, _mm512_loadu_pd(col));
                            _mm512_store_pd(d0.add(8), _mm512_loadu_pd(col.add(8)));
                            _mm512_store_pd(d0.add(16), _mm512_loadu_pd(col.add(16)));
                            _mm512_store_pd(d1, _mm512_loadu_pd(col.add(24)));
                            _mm512_store_pd(d1.add(8), _mm512_loadu_pd(col.add(32)));
                            _mm512_store_pd(d1.add(16), _mm512_loadu_pd(col.add(40)));
                            _mm512_store_pd(d2, _mm512_loadu_pd(col.add(48)));
                            _mm512_store_pd(d2.add(8), _mm512_loadu_pd(col.add(56)));
                            _mm512_store_pd(d2.add(16), _mm512_loadu_pd(col.add(64)));
                            _mm512_store_pd(d3, _mm512_loadu_pd(col.add(72)));
                            _mm512_store_pd(d3.add(8), _mm512_loadu_pd(col.add(80)));
                            _mm512_store_pd(d3.add(16), _mm512_loadu_pd(col.add(88)));
                        } else {
                            for bi in 0..batch {
                                let src = col.add(bi * MR_AVX512);
                                let dst = dst_base.add(((s + bi) * kc + p) * MR_AVX512);
                                _mm512_store_pd(dst, _mm512_loadu_pd(src));
                                _mm512_store_pd(dst.add(8), _mm512_loadu_pd(src.add(8)));
                                _mm512_store_pd(dst.add(16), _mm512_loadu_pd(src.add(16)));
                            }
                        }
                    }
                }
                p0 = p1;
            }
            s += batch;
        }

        // At most one partial tail strip (1..=23 rows), packed with AVX-512 masked zero-loads.
        if full_s1 < s1 {
            let st = full_s1;
            let ir = st * MR_AVX512;
            let rem = m - ir;
            let m0 = lane_mask(0, 0, rem);
            let m1 = lane_mask(8, 0, rem);
            let m2 = lane_mask(16, 0, rem);
            let z = _mm512_setzero_pd();
            let mut dst = unsafe { dst_base.add(st * kc * MR_AVX512) };
            for p in 0..kc {
                unsafe {
                    let src = a.add(p * lda + ir);
                    let v0 = if m0 != 0 {
                        _mm512_maskz_loadu_pd(m0, src)
                    } else {
                        z
                    };
                    let v1 = if m1 != 0 {
                        _mm512_maskz_loadu_pd(m1, src.add(8))
                    } else {
                        z
                    };
                    let v2 = if m2 != 0 {
                        _mm512_maskz_loadu_pd(m2, src.add(16))
                    } else {
                        z
                    };
                    _mm512_store_pd(dst, v0);
                    _mm512_store_pd(dst.add(8), v1);
                    _mm512_store_pd(dst.add(16), v2);
                    dst = dst.add(MR_AVX512);
                }
            }
        }
    }

    /// TLB- & L1D-set-conflict-free `NR = 8` packer.
    ///
    /// Uses `batch = 8` (strictly below Zen 5's 12-way L1D associativity so 16 KiB strip strides
    /// never conflict-thrash L1D) and masked AVX-512 zero-load for the optional partial tail strip.
    #[target_feature(enable = "avx512f,fma")]
    unsafe fn pack_strips_8(
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        b: *const f64,
        ldb: usize,
        dst_base: *mut f64,
    ) {
        let full_s1 = s1.min(n / NR_AVX512);
        let mut s = s0;
        while s < full_s1 {
            let batch = (full_s1 - s).min(8);
            let mut p0 = 0usize;
            while p0 < kc {
                let p1 = (p0 + 16).min(kc);
                for p in p0..p1 {
                    unsafe {
                        let col = b.add(p * ldb + s * NR_AVX512);
                        if batch == 8 {
                            for bi in 0..8 {
                                let src = col.add(bi * NR_AVX512);
                                let dst = dst_base.add(((s + bi) * kc + p) * NR_AVX512);
                                _mm512_store_pd(dst, _mm512_loadu_pd(src));
                            }
                        } else {
                            for bi in 0..batch {
                                let src = col.add(bi * NR_AVX512);
                                let dst = dst_base.add(((s + bi) * kc + p) * NR_AVX512);
                                _mm512_store_pd(dst, _mm512_loadu_pd(src));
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
            let jr = st * NR_AVX512;
            let rem = n - jr;
            let mask = lane_mask(0, 0, rem);
            let mut dst = unsafe { dst_base.add(st * kc * NR_AVX512) };
            for p in 0..kc {
                unsafe {
                    let v = _mm512_maskz_loadu_pd(mask, b.add(p * ldb + jr));
                    _mm512_store_pd(dst, v);
                    dst = dst.add(NR_AVX512);
                }
            }
        }
    }

    /// Zen 5 `24x8` full AVX-512 microkernel: `C[0..24, 0..8] -= ap * bp^T`.
    ///
    /// - 24 ZMM accumulators + 3 A-loads + 1 B-broadcast = 28/32 ZMM (0 spills, minimal ABI saves).
    /// - 8x K-unrolled inner loop with zero `ap`/`bp` software prefetch overhead (Zen 5's L1/L2
    ///   stream prefetcher handles sequential packed panels at full speed without burning AGU slots).
    /// - Spread `C` column prefetching (`_MM_HINT_T0`, 1 column = 4 cache lines every 8 K-steps
    ///   starting 96 steps before store, leaving 32 K-steps ~400 cycles after col 7) to hide full
    ///   DRAM latency without overflowing Zen 5's L1D MABs.
    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_24x8_full(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        ap_next: *const f64,
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c00, mut c10, mut c20) = (z, z, z);
            let (mut c01, mut c11, mut c21) = (z, z, z);
            let (mut c02, mut c12, mut c22) = (z, z, z);
            let (mut c03, mut c13, mut c23) = (z, z, z);
            let (mut c04, mut c14, mut c24) = (z, z, z);
            let (mut c05, mut c15, mut c25) = (z, z, z);
            let (mut c06, mut c16, mut c26) = (z, z, z);
            let (mut c07, mut c17, mut c27) = (z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    let a1 = _mm512_load_pd($ap.add(8));
                    let a2 = _mm512_load_pd($ap.add(16));

                    let b0 = _mm512_set1_pd(*$bp);
                    c00 = _mm512_fnmadd_pd(a0, b0, c00);
                    c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    c20 = _mm512_fnmadd_pd(a2, b0, c20);

                    let b1 = _mm512_set1_pd(*$bp.add(1));
                    c01 = _mm512_fnmadd_pd(a0, b1, c01);
                    c11 = _mm512_fnmadd_pd(a1, b1, c11);
                    c21 = _mm512_fnmadd_pd(a2, b1, c21);

                    let b2 = _mm512_set1_pd(*$bp.add(2));
                    c02 = _mm512_fnmadd_pd(a0, b2, c02);
                    c12 = _mm512_fnmadd_pd(a1, b2, c12);
                    c22 = _mm512_fnmadd_pd(a2, b2, c22);

                    let b3 = _mm512_set1_pd(*$bp.add(3));
                    c03 = _mm512_fnmadd_pd(a0, b3, c03);
                    c13 = _mm512_fnmadd_pd(a1, b3, c13);
                    c23 = _mm512_fnmadd_pd(a2, b3, c23);

                    let b4 = _mm512_set1_pd(*$bp.add(4));
                    c04 = _mm512_fnmadd_pd(a0, b4, c04);
                    c14 = _mm512_fnmadd_pd(a1, b4, c14);
                    c24 = _mm512_fnmadd_pd(a2, b4, c24);

                    let b5 = _mm512_set1_pd(*$bp.add(5));
                    c05 = _mm512_fnmadd_pd(a0, b5, c05);
                    c15 = _mm512_fnmadd_pd(a1, b5, c15);
                    c25 = _mm512_fnmadd_pd(a2, b5, c25);

                    let b6 = _mm512_set1_pd(*$bp.add(6));
                    c06 = _mm512_fnmadd_pd(a0, b6, c06);
                    c16 = _mm512_fnmadd_pd(a1, b6, c16);
                    c26 = _mm512_fnmadd_pd(a2, b6, c26);

                    let b7 = _mm512_set1_pd(*$bp.add(7));
                    c07 = _mm512_fnmadd_pd(a0, b7, c07);
                    c17 = _mm512_fnmadd_pd(a1, b7, c17);
                    c27 = _mm512_fnmadd_pd(a2, b7, c27);
                }};
            }

            macro_rules! step8 {
                () => {{
                    step!(ap, bp);
                    step!(ap.add(24), bp.add(8));
                    step!(ap.add(48), bp.add(16));
                    step!(ap.add(72), bp.add(24));
                    step!(ap.add(96), bp.add(32));
                    step!(ap.add(120), bp.add(40));
                    step!(ap.add(144), bp.add(48));
                    step!(ap.add(168), bp.add(56));
                    ap = ap.add(192);
                    bp = bp.add(64);
                }};
            }

            macro_rules! pf_c_col {
                ($j:expr) => {{
                    let p = c.add($j * ldc) as *const i8;
                    _mm_prefetch::<_MM_HINT_T0>(p);
                    _mm_prefetch::<_MM_HINT_T0>(p.add(64));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(128));
                    _mm_prefetch::<_MM_HINT_T0>(p.add(184));
                }};
            }

            if kc >= 96 {
                let mut rem = kc - 96;
                while rem >= 8 {
                    step8!();
                    rem -= 8;
                }
                while rem > 0 {
                    step!(ap, bp);
                    ap = ap.add(24);
                    bp = bp.add(8);
                    rem -= 1;
                }

                // Spread C column prefetches across 64 K-steps (1 col every 8 K-steps),
                // leaving 32 K-steps (~384-480 cycles) after col 7 prefetch before store.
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

                // Final 32 K-steps while C columns 4..7 finish landing in L1D.
                for _ in 0..4 {
                    step8!();
                }
            } else {
                let mut rem = kc;
                if rem >= 32 {
                    macro_rules! step4 {
                        () => {{
                            step!(ap, bp);
                            step!(ap.add(24), bp.add(8));
                            step!(ap.add(48), bp.add(16));
                            step!(ap.add(72), bp.add(24));
                            ap = ap.add(96);
                            bp = bp.add(32);
                        }};
                    }
                    pf_c_col!(0);
                    step4!();
                    pf_c_col!(1);
                    step4!();
                    pf_c_col!(2);
                    step4!();
                    pf_c_col!(3);
                    step4!();
                    pf_c_col!(4);
                    step4!();
                    pf_c_col!(5);
                    step4!();
                    pf_c_col!(6);
                    step4!();
                    pf_c_col!(7);
                    step4!();
                    rem -= 32;
                }
                while rem >= 4 {
                    step!(ap, bp);
                    step!(ap.add(24), bp.add(8));
                    step!(ap.add(48), bp.add(16));
                    step!(ap.add(72), bp.add(24));
                    ap = ap.add(96);
                    bp = bp.add(32);
                    rem -= 4;
                }
                while rem > 0 {
                    step!(ap, bp);
                    ap = ap.add(24);
                    bp = bp.add(8);
                    rem -= 1;
                }
            }

            // Warm L1D for the next A micro-panel before writing C (3 prefetches once per tile).
            let an = ap_next as *const i8;
            _mm_prefetch::<_MM_HINT_T0>(an);
            _mm_prefetch::<_MM_HINT_T0>(an.add(64));
            _mm_prefetch::<_MM_HINT_T0>(an.add(128));

            macro_rules! store_col {
                ($j:expr, $r0:expr, $r1:expr, $r2:expr) => {{
                    let p = c.add($j * ldc);
                    _mm512_storeu_pd(p, _mm512_add_pd(_mm512_loadu_pd(p), $r0));
                    _mm512_storeu_pd(p.add(8), _mm512_add_pd(_mm512_loadu_pd(p.add(8)), $r1));
                    _mm512_storeu_pd(p.add(16), _mm512_add_pd(_mm512_loadu_pd(p.add(16)), $r2));
                }};
            }
            store_col!(0, c00, c10, c20);
            store_col!(1, c01, c11, c21);
            store_col!(2, c02, c12, c22);
            store_col!(3, c03, c13, c23);
            store_col!(4, c04, c14, c24);
            store_col!(5, c05, c15, c25);
            store_col!(6, c06, c16, c26);
            store_col!(7, c07, c17, c27);
        }
    }

    /// Direct masked `24x8` microkernel (zero stack bounce, zero scalar loop):
    /// updates `C[col_lo[jj]..mr_eff, jj]` for `jj in 0..nr_eff` (`17 <= mr_eff <= 24`, `5 <= nr_eff <= 8`).
    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_24x8_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
        col_lo: [usize; 8],
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c00, mut c10, mut c20) = (z, z, z);
            let (mut c01, mut c11, mut c21) = (z, z, z);
            let (mut c02, mut c12, mut c22) = (z, z, z);
            let (mut c03, mut c13, mut c23) = (z, z, z);
            let (mut c04, mut c14, mut c24) = (z, z, z);
            let (mut c05, mut c15, mut c25) = (z, z, z);
            let (mut c06, mut c16, mut c26) = (z, z, z);
            let (mut c07, mut c17, mut c27) = (z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    let a1 = _mm512_load_pd($ap.add(8));
                    let a2 = _mm512_load_pd($ap.add(16));
                    let mut b0 = _mm512_set1_pd(*$bp);
                    let mut b1 = _mm512_set1_pd(*$bp.add(1));
                    c00 = _mm512_fnmadd_pd(a0, b0, c00);
                    c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    c20 = _mm512_fnmadd_pd(a2, b0, c20);
                    b0 = _mm512_set1_pd(*$bp.add(2));
                    c01 = _mm512_fnmadd_pd(a0, b1, c01);
                    c11 = _mm512_fnmadd_pd(a1, b1, c11);
                    c21 = _mm512_fnmadd_pd(a2, b1, c21);
                    b1 = _mm512_set1_pd(*$bp.add(3));
                    c02 = _mm512_fnmadd_pd(a0, b0, c02);
                    c12 = _mm512_fnmadd_pd(a1, b0, c12);
                    c22 = _mm512_fnmadd_pd(a2, b0, c22);
                    b0 = _mm512_set1_pd(*$bp.add(4));
                    c03 = _mm512_fnmadd_pd(a0, b1, c03);
                    c13 = _mm512_fnmadd_pd(a1, b1, c13);
                    c23 = _mm512_fnmadd_pd(a2, b1, c23);
                    b1 = _mm512_set1_pd(*$bp.add(5));
                    c04 = _mm512_fnmadd_pd(a0, b0, c04);
                    c14 = _mm512_fnmadd_pd(a1, b0, c14);
                    c24 = _mm512_fnmadd_pd(a2, b0, c24);
                    b0 = _mm512_set1_pd(*$bp.add(6));
                    c05 = _mm512_fnmadd_pd(a0, b1, c05);
                    c15 = _mm512_fnmadd_pd(a1, b1, c15);
                    c25 = _mm512_fnmadd_pd(a2, b1, c25);
                    b1 = _mm512_set1_pd(*$bp.add(7));
                    c06 = _mm512_fnmadd_pd(a0, b0, c06);
                    c16 = _mm512_fnmadd_pd(a1, b0, c16);
                    c26 = _mm512_fnmadd_pd(a2, b0, c26);
                    c07 = _mm512_fnmadd_pd(a0, b1, c07);
                    c17 = _mm512_fnmadd_pd(a1, b1, c17);
                    c27 = _mm512_fnmadd_pd(a2, b1, c27);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            macro_rules! store_masked {
                ($j:expr, $r0:expr, $r1:expr, $r2:expr) => {{
                    if $j < nr_eff {
                        let lo = col_lo[$j];
                        let p = c.add($j * ldc);
                        let m0 = lane_mask(0, lo, mr_eff);
                        let m1 = lane_mask(8, lo, mr_eff);
                        let m2 = lane_mask(16, lo, mr_eff);
                        if m0 != 0 {
                            _mm512_mask_storeu_pd(
                                p,
                                m0,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m0, p), $r0),
                            );
                        }
                        if m1 != 0 {
                            _mm512_mask_storeu_pd(
                                p.add(8),
                                m1,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m1, p.add(8)), $r1),
                            );
                        }
                        if m2 != 0 {
                            _mm512_mask_storeu_pd(
                                p.add(16),
                                m2,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m2, p.add(16)), $r2),
                            );
                        }
                    }
                }};
            }
            store_masked!(0, c00, c10, c20);
            store_masked!(1, c01, c11, c21);
            store_masked!(2, c02, c12, c22);
            store_masked!(3, c03, c13, c23);
            store_masked!(4, c04, c14, c24);
            store_masked!(5, c05, c15, c25);
            store_masked!(6, c06, c16, c26);
            store_masked!(7, c07, c17, c27);
        }
    }

    /// Dedicated `16x8` microkernel (stride 24 on `ap`, stride 8 on `bp`): 33% fewer FMAs than
    /// `24x8` for `9 <= active_rows <= 16` (trailing `1024%24=16` strips and diagonal Case 1!).
    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_16x8_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
        col_lo: [usize; 8],
        full_unmasked: bool,
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c00, mut c10) = (z, z);
            let (mut c01, mut c11) = (z, z);
            let (mut c02, mut c12) = (z, z);
            let (mut c03, mut c13) = (z, z);
            let (mut c04, mut c14) = (z, z);
            let (mut c05, mut c15) = (z, z);
            let (mut c06, mut c16) = (z, z);
            let (mut c07, mut c17) = (z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    let a1 = _mm512_load_pd($ap.add(8));
                    let mut b0 = _mm512_set1_pd(*$bp);
                    let mut b1 = _mm512_set1_pd(*$bp.add(1));
                    c00 = _mm512_fnmadd_pd(a0, b0, c00);
                    c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    b0 = _mm512_set1_pd(*$bp.add(2));
                    c01 = _mm512_fnmadd_pd(a0, b1, c01);
                    c11 = _mm512_fnmadd_pd(a1, b1, c11);
                    b1 = _mm512_set1_pd(*$bp.add(3));
                    c02 = _mm512_fnmadd_pd(a0, b0, c02);
                    c12 = _mm512_fnmadd_pd(a1, b0, c12);
                    b0 = _mm512_set1_pd(*$bp.add(4));
                    c03 = _mm512_fnmadd_pd(a0, b1, c03);
                    c13 = _mm512_fnmadd_pd(a1, b1, c13);
                    b1 = _mm512_set1_pd(*$bp.add(5));
                    c04 = _mm512_fnmadd_pd(a0, b0, c04);
                    c14 = _mm512_fnmadd_pd(a1, b0, c14);
                    b0 = _mm512_set1_pd(*$bp.add(6));
                    c05 = _mm512_fnmadd_pd(a0, b1, c05);
                    c15 = _mm512_fnmadd_pd(a1, b1, c15);
                    b1 = _mm512_set1_pd(*$bp.add(7));
                    c06 = _mm512_fnmadd_pd(a0, b0, c06);
                    c16 = _mm512_fnmadd_pd(a1, b0, c16);
                    c07 = _mm512_fnmadd_pd(a0, b1, c07);
                    c17 = _mm512_fnmadd_pd(a1, b1, c17);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            if full_unmasked {
                macro_rules! st_full {
                    ($j:expr, $r0:expr, $r1:expr) => {{
                        let p = c.add($j * ldc);
                        _mm512_storeu_pd(p, _mm512_add_pd(_mm512_loadu_pd(p), $r0));
                        _mm512_storeu_pd(p.add(8), _mm512_add_pd(_mm512_loadu_pd(p.add(8)), $r1));
                    }};
                }
                st_full!(0, c00, c10);
                st_full!(1, c01, c11);
                st_full!(2, c02, c12);
                st_full!(3, c03, c13);
                st_full!(4, c04, c14);
                st_full!(5, c05, c15);
                st_full!(6, c06, c16);
                st_full!(7, c07, c17);
            } else {
                macro_rules! st_m {
                    ($j:expr, $r0:expr, $r1:expr) => {{
                        if $j < nr_eff {
                            let lo = col_lo[$j];
                            let p = c.add($j * ldc);
                            let m0 = lane_mask(0, lo, mr_eff);
                            let m1 = lane_mask(8, lo, mr_eff);
                            if m0 != 0 {
                                _mm512_mask_storeu_pd(
                                    p,
                                    m0,
                                    _mm512_add_pd(_mm512_maskz_loadu_pd(m0, p), $r0),
                                );
                            }
                            if m1 != 0 {
                                _mm512_mask_storeu_pd(
                                    p.add(8),
                                    m1,
                                    _mm512_add_pd(_mm512_maskz_loadu_pd(m1, p.add(8)), $r1),
                                );
                            }
                        }
                    }};
                }
                st_m!(0, c00, c10);
                st_m!(1, c01, c11);
                st_m!(2, c02, c12);
                st_m!(3, c03, c13);
                st_m!(4, c04, c14);
                st_m!(5, c05, c15);
                st_m!(6, c06, c16);
                st_m!(7, c07, c17);
            }
        }
    }

    /// Dedicated `8x8` microkernel (stride 24 on `ap`, stride 8 on `bp`): 67% fewer FMAs than
    /// `24x8` for `1 <= active_rows <= 8` (trailing strips and diagonal Case 2!).
    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_8x8_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
        col_lo: [usize; 8],
        full_unmasked: bool,
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
            let (mut c4, mut c5, mut c6, mut c7) = (z, z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    c0 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp), c0);
                    c1 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(1)), c1);
                    c2 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(2)), c2);
                    c3 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(3)), c3);
                    c4 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(4)), c4);
                    c5 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(5)), c5);
                    c6 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(6)), c6);
                    c7 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(7)), c7);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            if full_unmasked {
                macro_rules! st_full {
                    ($j:expr, $r0:expr) => {{
                        let p = c.add($j * ldc);
                        _mm512_storeu_pd(p, _mm512_add_pd(_mm512_loadu_pd(p), $r0));
                    }};
                }
                st_full!(0, c0);
                st_full!(1, c1);
                st_full!(2, c2);
                st_full!(3, c3);
                st_full!(4, c4);
                st_full!(5, c5);
                st_full!(6, c6);
                st_full!(7, c7);
            } else {
                macro_rules! st_m {
                    ($j:expr, $r0:expr) => {{
                        if $j < nr_eff {
                            let m0 = lane_mask(0, col_lo[$j], mr_eff);
                            if m0 != 0 {
                                let p = c.add($j * ldc);
                                _mm512_mask_storeu_pd(
                                    p,
                                    m0,
                                    _mm512_add_pd(_mm512_maskz_loadu_pd(m0, p), $r0),
                                );
                            }
                        }
                    }};
                }
                st_m!(0, c0);
                st_m!(1, c1);
                st_m!(2, c2);
                st_m!(3, c3);
                st_m!(4, c4);
                st_m!(5, c5);
                st_m!(6, c6);
                st_m!(7, c7);
            }
        }
    }

    /// Dedicated `24x4` edge microkernel (`1 <= nr_eff <= 4`, `17 <= mr_eff <= 24`): 50% fewer FMAs.
    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_24x4_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
        col_lo: [usize; 4],
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c00, mut c10, mut c20) = (z, z, z);
            let (mut c01, mut c11, mut c21) = (z, z, z);
            let (mut c02, mut c12, mut c22) = (z, z, z);
            let (mut c03, mut c13, mut c23) = (z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    let a1 = _mm512_load_pd($ap.add(8));
                    let a2 = _mm512_load_pd($ap.add(16));
                    let b0 = _mm512_set1_pd(*$bp);
                    let b1 = _mm512_set1_pd(*$bp.add(1));
                    c00 = _mm512_fnmadd_pd(a0, b0, c00);
                    c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    c20 = _mm512_fnmadd_pd(a2, b0, c20);
                    let b2 = _mm512_set1_pd(*$bp.add(2));
                    c01 = _mm512_fnmadd_pd(a0, b1, c01);
                    c11 = _mm512_fnmadd_pd(a1, b1, c11);
                    c21 = _mm512_fnmadd_pd(a2, b1, c21);
                    let b3 = _mm512_set1_pd(*$bp.add(3));
                    c02 = _mm512_fnmadd_pd(a0, b2, c02);
                    c12 = _mm512_fnmadd_pd(a1, b2, c12);
                    c22 = _mm512_fnmadd_pd(a2, b2, c22);
                    c03 = _mm512_fnmadd_pd(a0, b3, c03);
                    c13 = _mm512_fnmadd_pd(a1, b3, c13);
                    c23 = _mm512_fnmadd_pd(a2, b3, c23);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            macro_rules! st_m {
                ($j:expr, $r0:expr, $r1:expr, $r2:expr) => {{
                    if $j < nr_eff {
                        let lo = col_lo[$j];
                        let p = c.add($j * ldc);
                        let m0 = lane_mask(0, lo, mr_eff);
                        let m1 = lane_mask(8, lo, mr_eff);
                        let m2 = lane_mask(16, lo, mr_eff);
                        if m0 != 0 {
                            _mm512_mask_storeu_pd(
                                p,
                                m0,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m0, p), $r0),
                            );
                        }
                        if m1 != 0 {
                            _mm512_mask_storeu_pd(
                                p.add(8),
                                m1,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m1, p.add(8)), $r1),
                            );
                        }
                        if m2 != 0 {
                            _mm512_mask_storeu_pd(
                                p.add(16),
                                m2,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m2, p.add(16)), $r2),
                            );
                        }
                    }
                }};
            }
            st_m!(0, c00, c10, c20);
            st_m!(1, c01, c11, c21);
            st_m!(2, c02, c12, c22);
            st_m!(3, c03, c13, c23);
        }
    }

    /// Dedicated `16x4` edge microkernel (`1 <= nr_eff <= 4`, `9 <= mr_eff <= 16`).
    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_16x4_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
        col_lo: [usize; 4],
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c00, mut c10) = (z, z);
            let (mut c01, mut c11) = (z, z);
            let (mut c02, mut c12) = (z, z);
            let (mut c03, mut c13) = (z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    let a1 = _mm512_load_pd($ap.add(8));
                    let b0 = _mm512_set1_pd(*$bp);
                    let b1 = _mm512_set1_pd(*$bp.add(1));
                    let b2 = _mm512_set1_pd(*$bp.add(2));
                    let b3 = _mm512_set1_pd(*$bp.add(3));
                    c00 = _mm512_fnmadd_pd(a0, b0, c00);
                    c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    c01 = _mm512_fnmadd_pd(a0, b1, c01);
                    c11 = _mm512_fnmadd_pd(a1, b1, c11);
                    c02 = _mm512_fnmadd_pd(a0, b2, c02);
                    c12 = _mm512_fnmadd_pd(a1, b2, c12);
                    c03 = _mm512_fnmadd_pd(a0, b3, c03);
                    c13 = _mm512_fnmadd_pd(a1, b3, c13);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            macro_rules! st_m {
                ($j:expr, $r0:expr, $r1:expr) => {{
                    if $j < nr_eff {
                        let lo = col_lo[$j];
                        let p = c.add($j * ldc);
                        let m0 = lane_mask(0, lo, mr_eff);
                        let m1 = lane_mask(8, lo, mr_eff);
                        if m0 != 0 {
                            _mm512_mask_storeu_pd(
                                p,
                                m0,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m0, p), $r0),
                            );
                        }
                        if m1 != 0 {
                            _mm512_mask_storeu_pd(
                                p.add(8),
                                m1,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m1, p.add(8)), $r1),
                            );
                        }
                    }
                }};
            }
            st_m!(0, c00, c10);
            st_m!(1, c01, c11);
            st_m!(2, c02, c12);
            st_m!(3, c03, c13);
        }
    }

    /// Dedicated `8x4` edge microkernel (`1 <= nr_eff <= 4`, `1 <= mr_eff <= 8`).
    #[target_feature(enable = "avx512f,fma")]
    #[inline(never)]
    unsafe fn uk_8x4_masked(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
        col_lo: [usize; 4],
    ) {
        unsafe {
            let z = _mm512_setzero_pd();
            let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);

            macro_rules! step {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm512_load_pd($ap);
                    c0 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp), c0);
                    c1 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(1)), c1);
                    c2 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(2)), c2);
                    c3 = _mm512_fnmadd_pd(a0, _mm512_set1_pd(*$bp.add(3)), c3);
                }};
            }

            let mut rem = kc;
            while rem >= 8 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                step!(ap.add(96), bp.add(32));
                step!(ap.add(120), bp.add(40));
                step!(ap.add(144), bp.add(48));
                step!(ap.add(168), bp.add(56));
                ap = ap.add(192);
                bp = bp.add(64);
                rem -= 8;
            }
            while rem >= 4 {
                step!(ap, bp);
                step!(ap.add(24), bp.add(8));
                step!(ap.add(48), bp.add(16));
                step!(ap.add(72), bp.add(24));
                ap = ap.add(96);
                bp = bp.add(32);
                rem -= 4;
            }
            while rem > 0 {
                step!(ap, bp);
                ap = ap.add(24);
                bp = bp.add(8);
                rem -= 1;
            }

            macro_rules! st_m {
                ($j:expr, $r0:expr) => {{
                    if $j < nr_eff {
                        let m0 = lane_mask(0, col_lo[$j], mr_eff);
                        if m0 != 0 {
                            let p = c.add($j * ldc);
                            _mm512_mask_storeu_pd(
                                p,
                                m0,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(m0, p), $r0),
                            );
                        }
                    }
                }};
            }
            st_m!(0, c0);
            st_m!(1, c1);
            st_m!(2, c2);
            st_m!(3, c3);
        }
    }

    /// Dispatches a partial or diagonal micro-tile directly to the minimal-work AVX-512
    /// edge microkernel (`24x8`, `16x8`, `8x8`, `24x4`, `16x4`, `8x4`) with zero stack bounce.
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn dispatch_edge_uk(
        kc: usize,
        ap: *const f64,
        bp: *const f64,
        c: *mut f64,
        ldc: usize,
        mr_eff: usize,
        nr_eff: usize,
        col_lo: [usize; 8],
        all_lo_zero: bool,
    ) {
        debug_assert!(mr_eff > 0 && mr_eff <= 24);
        debug_assert!(nr_eff > 0 && nr_eff <= 8);
        unsafe {
            if nr_eff <= 4 {
                let lo4 = [col_lo[0], col_lo[1], col_lo[2], col_lo[3]];
                if mr_eff <= 8 {
                    uk_8x4_masked(kc, ap, bp, c, ldc, mr_eff, nr_eff, lo4);
                } else if mr_eff <= 16 {
                    uk_16x4_masked(kc, ap, bp, c, ldc, mr_eff, nr_eff, lo4);
                } else {
                    uk_24x4_masked(kc, ap, bp, c, ldc, mr_eff, nr_eff, lo4);
                }
            } else if mr_eff <= 8 {
                uk_8x8_masked(
                    kc,
                    ap,
                    bp,
                    c,
                    ldc,
                    mr_eff,
                    nr_eff,
                    col_lo,
                    all_lo_zero && mr_eff == 8 && nr_eff == 8,
                );
            } else if mr_eff <= 16 {
                uk_16x8_masked(
                    kc,
                    ap,
                    bp,
                    c,
                    ldc,
                    mr_eff,
                    nr_eff,
                    col_lo,
                    all_lo_zero && mr_eff == 16 && nr_eff == 8,
                );
            } else {
                uk_24x8_masked(kc, ap, bp, c, ldc, mr_eff, nr_eff, col_lo);
            }
        }
    }

    // ---- Unpacked Small-Front / Small-K Fast Paths (Zero Packing / Zero TLS Borrow) ----

    /// Unpacked rectangular update for `1 <= mr <= 24` rows across `n` columns,
    /// processing 8 columns at a time (4x K-unrolled) with 4-col and 1-col tails.
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn unpacked_rect_strip(
        mr: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        debug_assert!(mr > 0 && mr <= 24);
        unsafe {
            let mut j = 0usize;
            if mr <= 8 {
                let mask = lane_mask(0, 0, mr);
                while j + 8 <= n {
                    let z = _mm512_setzero_pd();
                    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
                    let (mut c4, mut c5, mut c6, mut c7) = (z, z, z, z);
                    macro_rules! step_8x8 {
                        ($p:expr) => {{
                            let av = _mm512_maskz_loadu_pd(mask, a.add($p * lda));
                            let bp = b.add($p * ldb + j);
                            c0 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp), c0);
                            c1 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(1)), c1);
                            c2 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(2)), c2);
                            c3 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(3)), c3);
                            c4 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(4)), c4);
                            c5 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(5)), c5);
                            c6 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(6)), c6);
                            c7 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(7)), c7);
                        }};
                    }
                    let mut p = 0usize;
                    while p + 4 <= k {
                        step_8x8!(p);
                        step_8x8!(p + 1);
                        step_8x8!(p + 2);
                        step_8x8!(p + 3);
                        p += 4;
                    }
                    while p < k {
                        step_8x8!(p);
                        p += 1;
                    }
                    macro_rules! st {
                        ($jj:expr, $r:expr) => {{
                            let cp = c.add((j + $jj) * ldc);
                            _mm512_mask_storeu_pd(
                                cp,
                                mask,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp), $r),
                            );
                        }};
                    }
                    st!(0, c0);
                    st!(1, c1);
                    st!(2, c2);
                    st!(3, c3);
                    st!(4, c4);
                    st!(5, c5);
                    st!(6, c6);
                    st!(7, c7);
                    j += 8;
                }
                if j + 4 <= n {
                    let z = _mm512_setzero_pd();
                    let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
                    macro_rules! step_8x4 {
                        ($p:expr) => {{
                            let av = _mm512_maskz_loadu_pd(mask, a.add($p * lda));
                            let bp = b.add($p * ldb + j);
                            c0 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp), c0);
                            c1 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(1)), c1);
                            c2 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(2)), c2);
                            c3 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(3)), c3);
                        }};
                    }
                    let mut p = 0usize;
                    while p + 4 <= k {
                        step_8x4!(p);
                        step_8x4!(p + 1);
                        step_8x4!(p + 2);
                        step_8x4!(p + 3);
                        p += 4;
                    }
                    while p < k {
                        step_8x4!(p);
                        p += 1;
                    }
                    for (jj, r) in [c0, c1, c2, c3].into_iter().enumerate() {
                        let cp = c.add((j + jj) * ldc);
                        _mm512_mask_storeu_pd(
                            cp,
                            mask,
                            _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp), r),
                        );
                    }
                    j += 4;
                }
                while j < n {
                    let cp = c.add(j * ldc);
                    let mut c0 = _mm512_maskz_loadu_pd(mask, cp);
                    for p in 0..k {
                        let av = _mm512_maskz_loadu_pd(mask, a.add(p * lda));
                        c0 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*b.add(p * ldb + j)), c0);
                    }
                    _mm512_mask_storeu_pd(cp, mask, c0);
                    j += 1;
                }
            } else if mr <= 16 {
                let mask = lane_mask(8, 0, mr);
                while j + 8 <= n {
                    let z = _mm512_setzero_pd();
                    let (mut c00, mut c10) = (z, z);
                    let (mut c01, mut c11) = (z, z);
                    let (mut c02, mut c12) = (z, z);
                    let (mut c03, mut c13) = (z, z);
                    let (mut c04, mut c14) = (z, z);
                    let (mut c05, mut c15) = (z, z);
                    let (mut c06, mut c16) = (z, z);
                    let (mut c07, mut c17) = (z, z);
                    macro_rules! step_16x8 {
                        ($p:expr) => {{
                            let ap = a.add($p * lda);
                            let a0 = _mm512_loadu_pd(ap);
                            let a1 = _mm512_maskz_loadu_pd(mask, ap.add(8));
                            let bp = b.add($p * ldb + j);
                            let mut b0 = _mm512_set1_pd(*bp);
                            let mut b1 = _mm512_set1_pd(*bp.add(1));
                            c00 = _mm512_fnmadd_pd(a0, b0, c00);
                            c10 = _mm512_fnmadd_pd(a1, b0, c10);
                            b0 = _mm512_set1_pd(*bp.add(2));
                            c01 = _mm512_fnmadd_pd(a0, b1, c01);
                            c11 = _mm512_fnmadd_pd(a1, b1, c11);
                            b1 = _mm512_set1_pd(*bp.add(3));
                            c02 = _mm512_fnmadd_pd(a0, b0, c02);
                            c12 = _mm512_fnmadd_pd(a1, b0, c12);
                            b0 = _mm512_set1_pd(*bp.add(4));
                            c03 = _mm512_fnmadd_pd(a0, b1, c03);
                            c13 = _mm512_fnmadd_pd(a1, b1, c13);
                            b1 = _mm512_set1_pd(*bp.add(5));
                            c04 = _mm512_fnmadd_pd(a0, b0, c04);
                            c14 = _mm512_fnmadd_pd(a1, b0, c14);
                            b0 = _mm512_set1_pd(*bp.add(6));
                            c05 = _mm512_fnmadd_pd(a0, b1, c05);
                            c15 = _mm512_fnmadd_pd(a1, b1, c15);
                            b1 = _mm512_set1_pd(*bp.add(7));
                            c06 = _mm512_fnmadd_pd(a0, b0, c06);
                            c16 = _mm512_fnmadd_pd(a1, b0, c16);
                            c07 = _mm512_fnmadd_pd(a0, b1, c07);
                            c17 = _mm512_fnmadd_pd(a1, b1, c17);
                        }};
                    }
                    let mut p = 0usize;
                    while p + 4 <= k {
                        step_16x8!(p);
                        step_16x8!(p + 1);
                        step_16x8!(p + 2);
                        step_16x8!(p + 3);
                        p += 4;
                    }
                    while p < k {
                        step_16x8!(p);
                        p += 1;
                    }
                    macro_rules! st {
                        ($jj:expr, $r0:expr, $r1:expr) => {{
                            let cp = c.add((j + $jj) * ldc);
                            _mm512_storeu_pd(cp, _mm512_add_pd(_mm512_loadu_pd(cp), $r0));
                            _mm512_mask_storeu_pd(
                                cp.add(8),
                                mask,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp.add(8)), $r1),
                            );
                        }};
                    }
                    st!(0, c00, c10);
                    st!(1, c01, c11);
                    st!(2, c02, c12);
                    st!(3, c03, c13);
                    st!(4, c04, c14);
                    st!(5, c05, c15);
                    st!(6, c06, c16);
                    st!(7, c07, c17);
                    j += 8;
                }
                if j + 4 <= n {
                    let z = _mm512_setzero_pd();
                    let (mut c00, mut c10) = (z, z);
                    let (mut c01, mut c11) = (z, z);
                    let (mut c02, mut c12) = (z, z);
                    let (mut c03, mut c13) = (z, z);
                    macro_rules! step_16x4 {
                        ($p:expr) => {{
                            let ap = a.add($p * lda);
                            let a0 = _mm512_loadu_pd(ap);
                            let a1 = _mm512_maskz_loadu_pd(mask, ap.add(8));
                            let bp = b.add($p * ldb + j);
                            let b0 = _mm512_set1_pd(*bp);
                            let b1 = _mm512_set1_pd(*bp.add(1));
                            let b2 = _mm512_set1_pd(*bp.add(2));
                            let b3 = _mm512_set1_pd(*bp.add(3));
                            c00 = _mm512_fnmadd_pd(a0, b0, c00);
                            c10 = _mm512_fnmadd_pd(a1, b0, c10);
                            c01 = _mm512_fnmadd_pd(a0, b1, c01);
                            c11 = _mm512_fnmadd_pd(a1, b1, c11);
                            c02 = _mm512_fnmadd_pd(a0, b2, c02);
                            c12 = _mm512_fnmadd_pd(a1, b2, c12);
                            c03 = _mm512_fnmadd_pd(a0, b3, c03);
                            c13 = _mm512_fnmadd_pd(a1, b3, c13);
                        }};
                    }
                    let mut p = 0usize;
                    while p + 4 <= k {
                        step_16x4!(p);
                        step_16x4!(p + 1);
                        step_16x4!(p + 2);
                        step_16x4!(p + 3);
                        p += 4;
                    }
                    while p < k {
                        step_16x4!(p);
                        p += 1;
                    }
                    for (jj, (r0, r1)) in [(c00, c10), (c01, c11), (c02, c12), (c03, c13)]
                        .into_iter()
                        .enumerate()
                    {
                        let cp = c.add((j + jj) * ldc);
                        _mm512_storeu_pd(cp, _mm512_add_pd(_mm512_loadu_pd(cp), r0));
                        _mm512_mask_storeu_pd(
                            cp.add(8),
                            mask,
                            _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp.add(8)), r1),
                        );
                    }
                    j += 4;
                }
                while j < n {
                    let cp = c.add(j * ldc);
                    let mut c00 = _mm512_loadu_pd(cp);
                    let mut c10 = _mm512_maskz_loadu_pd(mask, cp.add(8));
                    for p in 0..k {
                        let ap = a.add(p * lda);
                        let a0 = _mm512_loadu_pd(ap);
                        let a1 = _mm512_maskz_loadu_pd(mask, ap.add(8));
                        let b0 = _mm512_set1_pd(*b.add(p * ldb + j));
                        c00 = _mm512_fnmadd_pd(a0, b0, c00);
                        c10 = _mm512_fnmadd_pd(a1, b0, c10);
                    }
                    _mm512_storeu_pd(cp, c00);
                    _mm512_mask_storeu_pd(cp.add(8), mask, c10);
                    j += 1;
                }
            } else {
                let mask = lane_mask(16, 0, mr);
                while j + 8 <= n {
                    let z = _mm512_setzero_pd();
                    let (mut c00, mut c10, mut c20) = (z, z, z);
                    let (mut c01, mut c11, mut c21) = (z, z, z);
                    let (mut c02, mut c12, mut c22) = (z, z, z);
                    let (mut c03, mut c13, mut c23) = (z, z, z);
                    let (mut c04, mut c14, mut c24) = (z, z, z);
                    let (mut c05, mut c15, mut c25) = (z, z, z);
                    let (mut c06, mut c16, mut c26) = (z, z, z);
                    let (mut c07, mut c17, mut c27) = (z, z, z);
                    macro_rules! step_24x8 {
                        ($p:expr) => {{
                            let ap = a.add($p * lda);
                            let a0 = _mm512_loadu_pd(ap);
                            let a1 = _mm512_loadu_pd(ap.add(8));
                            let a2 = _mm512_maskz_loadu_pd(mask, ap.add(16));
                            let bp = b.add($p * ldb + j);
                            let mut b0 = _mm512_set1_pd(*bp);
                            let mut b1 = _mm512_set1_pd(*bp.add(1));
                            c00 = _mm512_fnmadd_pd(a0, b0, c00);
                            c10 = _mm512_fnmadd_pd(a1, b0, c10);
                            c20 = _mm512_fnmadd_pd(a2, b0, c20);
                            b0 = _mm512_set1_pd(*bp.add(2));
                            c01 = _mm512_fnmadd_pd(a0, b1, c01);
                            c11 = _mm512_fnmadd_pd(a1, b1, c11);
                            c21 = _mm512_fnmadd_pd(a2, b1, c21);
                            b1 = _mm512_set1_pd(*bp.add(3));
                            c02 = _mm512_fnmadd_pd(a0, b0, c02);
                            c12 = _mm512_fnmadd_pd(a1, b0, c12);
                            c22 = _mm512_fnmadd_pd(a2, b0, c22);
                            b0 = _mm512_set1_pd(*bp.add(4));
                            c03 = _mm512_fnmadd_pd(a0, b1, c03);
                            c13 = _mm512_fnmadd_pd(a1, b1, c13);
                            c23 = _mm512_fnmadd_pd(a2, b1, c23);
                            b1 = _mm512_set1_pd(*bp.add(5));
                            c04 = _mm512_fnmadd_pd(a0, b0, c04);
                            c14 = _mm512_fnmadd_pd(a1, b0, c14);
                            c24 = _mm512_fnmadd_pd(a2, b0, c24);
                            b0 = _mm512_set1_pd(*bp.add(6));
                            c05 = _mm512_fnmadd_pd(a0, b1, c05);
                            c15 = _mm512_fnmadd_pd(a1, b1, c15);
                            c25 = _mm512_fnmadd_pd(a2, b1, c25);
                            b1 = _mm512_set1_pd(*bp.add(7));
                            c06 = _mm512_fnmadd_pd(a0, b0, c06);
                            c16 = _mm512_fnmadd_pd(a1, b0, c16);
                            c26 = _mm512_fnmadd_pd(a2, b0, c26);
                            c07 = _mm512_fnmadd_pd(a0, b1, c07);
                            c17 = _mm512_fnmadd_pd(a1, b1, c17);
                            c27 = _mm512_fnmadd_pd(a2, b1, c27);
                        }};
                    }
                    let mut p = 0usize;
                    while p + 4 <= k {
                        step_24x8!(p);
                        step_24x8!(p + 1);
                        step_24x8!(p + 2);
                        step_24x8!(p + 3);
                        p += 4;
                    }
                    while p < k {
                        step_24x8!(p);
                        p += 1;
                    }
                    macro_rules! st {
                        ($jj:expr, $r0:expr, $r1:expr, $r2:expr) => {{
                            let cp = c.add((j + $jj) * ldc);
                            _mm512_storeu_pd(cp, _mm512_add_pd(_mm512_loadu_pd(cp), $r0));
                            _mm512_storeu_pd(
                                cp.add(8),
                                _mm512_add_pd(_mm512_loadu_pd(cp.add(8)), $r1),
                            );
                            _mm512_mask_storeu_pd(
                                cp.add(16),
                                mask,
                                _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp.add(16)), $r2),
                            );
                        }};
                    }
                    st!(0, c00, c10, c20);
                    st!(1, c01, c11, c21);
                    st!(2, c02, c12, c22);
                    st!(3, c03, c13, c23);
                    st!(4, c04, c14, c24);
                    st!(5, c05, c15, c25);
                    st!(6, c06, c16, c26);
                    st!(7, c07, c17, c27);
                    j += 8;
                }
                if j + 4 <= n {
                    let z = _mm512_setzero_pd();
                    let (mut c00, mut c10, mut c20) = (z, z, z);
                    let (mut c01, mut c11, mut c21) = (z, z, z);
                    let (mut c02, mut c12, mut c22) = (z, z, z);
                    let (mut c03, mut c13, mut c23) = (z, z, z);
                    macro_rules! step_24x4 {
                        ($p:expr) => {{
                            let ap = a.add($p * lda);
                            let a0 = _mm512_loadu_pd(ap);
                            let a1 = _mm512_loadu_pd(ap.add(8));
                            let a2 = _mm512_maskz_loadu_pd(mask, ap.add(16));
                            let bp = b.add($p * ldb + j);
                            let b0 = _mm512_set1_pd(*bp);
                            let b1 = _mm512_set1_pd(*bp.add(1));
                            let b2 = _mm512_set1_pd(*bp.add(2));
                            let b3 = _mm512_set1_pd(*bp.add(3));
                            c00 = _mm512_fnmadd_pd(a0, b0, c00);
                            c10 = _mm512_fnmadd_pd(a1, b0, c10);
                            c20 = _mm512_fnmadd_pd(a2, b0, c20);
                            c01 = _mm512_fnmadd_pd(a0, b1, c01);
                            c11 = _mm512_fnmadd_pd(a1, b1, c11);
                            c21 = _mm512_fnmadd_pd(a2, b1, c21);
                            c02 = _mm512_fnmadd_pd(a0, b2, c02);
                            c12 = _mm512_fnmadd_pd(a1, b2, c12);
                            c22 = _mm512_fnmadd_pd(a2, b2, c22);
                            c03 = _mm512_fnmadd_pd(a0, b3, c03);
                            c13 = _mm512_fnmadd_pd(a1, b3, c13);
                            c23 = _mm512_fnmadd_pd(a2, b3, c23);
                        }};
                    }
                    let mut p = 0usize;
                    while p + 4 <= k {
                        step_24x4!(p);
                        step_24x4!(p + 1);
                        step_24x4!(p + 2);
                        step_24x4!(p + 3);
                        p += 4;
                    }
                    while p < k {
                        step_24x4!(p);
                        p += 1;
                    }
                    for (jj, (r0, r1, r2)) in [
                        (c00, c10, c20),
                        (c01, c11, c21),
                        (c02, c12, c22),
                        (c03, c13, c23),
                    ]
                    .into_iter()
                    .enumerate()
                    {
                        let cp = c.add((j + jj) * ldc);
                        _mm512_storeu_pd(cp, _mm512_add_pd(_mm512_loadu_pd(cp), r0));
                        _mm512_storeu_pd(cp.add(8), _mm512_add_pd(_mm512_loadu_pd(cp.add(8)), r1));
                        _mm512_mask_storeu_pd(
                            cp.add(16),
                            mask,
                            _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp.add(16)), r2),
                        );
                    }
                    j += 4;
                }
                while j < n {
                    let cp = c.add(j * ldc);
                    let mut c00 = _mm512_loadu_pd(cp);
                    let mut c10 = _mm512_loadu_pd(cp.add(8));
                    let mut c20 = _mm512_maskz_loadu_pd(mask, cp.add(16));
                    for p in 0..k {
                        let ap = a.add(p * lda);
                        let a0 = _mm512_loadu_pd(ap);
                        let a1 = _mm512_loadu_pd(ap.add(8));
                        let a2 = _mm512_maskz_loadu_pd(mask, ap.add(16));
                        let b0 = _mm512_set1_pd(*b.add(p * ldb + j));
                        c00 = _mm512_fnmadd_pd(a0, b0, c00);
                        c10 = _mm512_fnmadd_pd(a1, b0, c10);
                        c20 = _mm512_fnmadd_pd(a2, b0, c20);
                    }
                    _mm512_storeu_pd(cp, c00);
                    _mm512_storeu_pd(cp.add(8), c10);
                    _mm512_mask_storeu_pd(cp.add(16), mask, c20);
                    j += 1;
                }
            }
        }
    }

    /// Direct unpacked rectangular AVX-512 fast path (arbitrary `m, n`, tiled in 24-row strips).
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn unpacked_rect_avx512(
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        let mut i = 0usize;
        while i < m {
            let mr = (m - i).min(24);
            unsafe {
                unpacked_rect_strip(mr, n, k, a.add(i), lda, b, ldb, c.add(i), ldc);
            }
            i += mr;
        }
    }

    /// Direct unpacked lower-triangle AVX-512 fast path: processes 8 columns at a time with
    /// masked `8x8` diagonal blocks (zero scalar corners) and `24x8`/`16x8`/`8x8` sub-diagonal
    /// rectangles, without TLS borrow or packing. Never reads or writes `i < j`.
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn unpacked_lower_avx512(
        m: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let mut j = 0usize;
            while j + 8 <= m {
                // Full 8x8 diagonal lower triangle in 8 ZMM registers, 4x K-unrolled.
                let z = _mm512_setzero_pd();
                let (mut c0, mut c1, mut c2, mut c3) = (z, z, z, z);
                let (mut c4, mut c5, mut c6, mut c7) = (z, z, z, z);
                macro_rules! step_diag8 {
                    ($p:expr) => {{
                        let av = _mm512_loadu_pd(a.add($p * lda + j));
                        let bp = b.add($p * ldb + j);
                        c0 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp), c0);
                        c1 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(1)), c1);
                        c2 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(2)), c2);
                        c3 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(3)), c3);
                        c4 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(4)), c4);
                        c5 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(5)), c5);
                        c6 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(6)), c6);
                        c7 = _mm512_fnmadd_pd(av, _mm512_set1_pd(*bp.add(7)), c7);
                    }};
                }
                let mut p = 0usize;
                while p + 4 <= k {
                    step_diag8!(p);
                    step_diag8!(p + 1);
                    step_diag8!(p + 2);
                    step_diag8!(p + 3);
                    p += 4;
                }
                while p < k {
                    step_diag8!(p);
                    p += 1;
                }

                // Store strictly i >= j via per-column lower-triangle mask (never touches i < j).
                macro_rules! st_diag {
                    ($jj:expr, $r:expr) => {{
                        let mask: __mmask8 = (0xFFu8 << $jj);
                        let cp = c.add((j + $jj) * ldc + j);
                        _mm512_mask_storeu_pd(
                            cp,
                            mask,
                            _mm512_add_pd(_mm512_maskz_loadu_pd(mask, cp), $r),
                        );
                    }};
                }
                st_diag!(0, c0);
                st_diag!(1, c1);
                st_diag!(2, c2);
                st_diag!(3, c3);
                st_diag!(4, c4);
                st_diag!(5, c5);
                st_diag!(6, c6);
                st_diag!(7, c7);

                let i_start = j + 8;
                if i_start < m {
                    unpacked_rect_avx512(
                        m - i_start,
                        8,
                        k,
                        a.add(i_start),
                        lda,
                        b.add(j),
                        ldb,
                        c.add(j * ldc + i_start),
                        ldc,
                    );
                }
                j += 8;
            }

            // Tail 1..=7 columns: vectorized masked diagonal block + no sub-diagonal left.
            let rem = m - j;
            if rem > 0 {
                let rmask = lane_mask(0, 0, rem);
                for jj in 0..rem {
                    let cmask = lane_mask(0, jj, rem);
                    let cp = c.add((j + jj) * ldc + j);
                    let mut acc = _mm512_setzero_pd();
                    for p in 0..k {
                        let av = _mm512_maskz_loadu_pd(rmask, a.add(p * lda + j));
                        acc = _mm512_fnmadd_pd(av, _mm512_set1_pd(*b.add(p * ldb + j + jj)), acc);
                    }
                    _mm512_mask_storeu_pd(
                        cp,
                        cmask,
                        _mm512_add_pd(_mm512_maskz_loadu_pd(cmask, cp), acc),
                    );
                }
            }
        }
    }

    // ---- Rank-1 & Rank-2 Fast Paths ----

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn rank1_rect_range(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f64,
        b: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            for j in j0..j1 {
                let bj = *b.add(j);
                let vb = _mm512_set1_pd(bj);
                let cj = c.add(j * ldc);
                let mut i = 0usize;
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

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn rank2_rect_range(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let a_col1 = a.add(lda);
            let b_col1 = b.add(ldb);
            for j in j0..j1 {
                let b0s = *b.add(j);
                let b1s = *b_col1.add(j);
                let vb0 = _mm512_set1_pd(b0s);
                let vb1 = _mm512_set1_pd(b1s);
                let cj = c.add(j * ldc);
                let mut i = 0usize;
                while i + 16 <= m {
                    let c0 = _mm512_loadu_pd(cj.add(i));
                    let c1 = _mm512_loadu_pd(cj.add(i + 8));
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a.add(i)), vb0, c0);
                    let r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a.add(i + 8)), vb0, c1);
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a_col1.add(i)), vb1, r0);
                    let r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a_col1.add(i + 8)), vb1, r1);
                    _mm512_storeu_pd(cj.add(i), r0);
                    _mm512_storeu_pd(cj.add(i + 8), r1);
                    i += 16;
                }
                while i + 8 <= m {
                    let c0 = _mm512_loadu_pd(cj.add(i));
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a.add(i)), vb0, c0);
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a_col1.add(i)), vb1, r0);
                    _mm512_storeu_pd(cj.add(i), r0);
                    i += 8;
                }
                while i < m {
                    let mut v = *cj.add(i);
                    v = (-*a.add(i)).mul_add(b0s, v);
                    v = (-*a_col1.add(i)).mul_add(b1s, v);
                    *cj.add(i) = v;
                    i += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn rank1_lower_range(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f64,
        b: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            for j in j0..j1 {
                let bj = *b.add(j);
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

    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn rank2_lower_range(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let a_col1 = a.add(lda);
            let b_col1 = b.add(ldb);
            for j in j0..j1 {
                let b0s = *b.add(j);
                let b1s = *b_col1.add(j);
                let vb0 = _mm512_set1_pd(b0s);
                let vb1 = _mm512_set1_pd(b1s);
                let cj = c.add(j * ldc);
                let mut i = j;
                while i + 16 <= m {
                    let c0 = _mm512_loadu_pd(cj.add(i));
                    let c1 = _mm512_loadu_pd(cj.add(i + 8));
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a.add(i)), vb0, c0);
                    let r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a.add(i + 8)), vb0, c1);
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a_col1.add(i)), vb1, r0);
                    let r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(a_col1.add(i + 8)), vb1, r1);
                    _mm512_storeu_pd(cj.add(i), r0);
                    _mm512_storeu_pd(cj.add(i + 8), r1);
                    i += 16;
                }
                while i + 8 <= m {
                    let c0 = _mm512_loadu_pd(cj.add(i));
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a.add(i)), vb0, c0);
                    let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(a_col1.add(i)), vb1, r0);
                    _mm512_storeu_pd(cj.add(i), r0);
                    i += 8;
                }
                while i < m {
                    let mut v = *cj.add(i);
                    v = (-*a.add(i)).mul_add(b0s, v);
                    v = (-*a_col1.add(i)).mul_add(b1s, v);
                    *cj.add(i) = v;
                    i += 1;
                }
            }
        }
    }

    // ---- Macro-Tile Execution Helpers ----

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn run_lower_macro_tile(
        kc: usize,
        m: usize,
        ic0: usize,
        ic1: usize,
        js0: usize,
        js1: usize,
        pa: *const f64,
        pb: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        let is0 = ic0 / MR_AVX512;
        let is1 = ic1.div_ceil(MR_AVX512);

        for js in js0..js1 {
            let jg = js * NR_AVX512;
            let nr_eff = (m - jg).min(NR_AVX512);
            let bp = unsafe { pb.add(js * NR_AVX512 * kc) };

            for is in is0..is1 {
                let ig = is * MR_AVX512;
                let mr_eff = (m - ig).min(MR_AVX512);
                if ig + mr_eff <= jg {
                    continue;
                }
                let ap = unsafe { pa.add(is * MR_AVX512 * kc) };
                let ct = unsafe { c.add(jg * ldc + ig) };

                if ig >= jg + nr_eff {
                    if mr_eff == MR_AVX512 && nr_eff == NR_AVX512 {
                        let ap_next = if is + 1 < is1 {
                            unsafe { pa.add((is + 1) * MR_AVX512 * kc) }
                        } else {
                            ap
                        };
                        unsafe { uk_24x8_full(kc, ap, bp, ct, ldc, ap_next) };
                    } else {
                        unsafe {
                            dispatch_edge_uk(kc, ap, bp, ct, ldc, mr_eff, nr_eff, [0; 8], true);
                        }
                    }
                } else {
                    // Diagonal tile: ig < jg + nr_eff and ig + mr_eff > jg.
                    // Since ig = is*24 and jg = js*8, row_start = jg.saturating_sub(ig) is
                    // guaranteed to be 0, 8, or 16 (64-byte aligned in `ap`)!
                    let row_start = jg.saturating_sub(ig);
                    debug_assert!(row_start % 8 == 0 && row_start < mr_eff);
                    let active_rows = mr_eff - row_start;
                    let base_row = ig + row_start;
                    let mut col_lo = [0usize; 8];
                    for jj in 0..nr_eff {
                        col_lo[jj] = (jg + jj).saturating_sub(base_row);
                    }
                    unsafe {
                        dispatch_edge_uk(
                            kc,
                            ap.add(row_start),
                            bp,
                            ct.add(row_start),
                            ldc,
                            active_rows,
                            nr_eff,
                            col_lo,
                            false,
                        );
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    unsafe fn run_rect_macro_tile(
        kc: usize,
        m: usize,
        n: usize,
        ic0: usize,
        ic1: usize,
        js0: usize,
        js1: usize,
        pa: *const f64,
        pb: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        let is0 = ic0 / MR_AVX512;
        let is1 = ic1.div_ceil(MR_AVX512);

        for js in js0..js1 {
            let jg = js * NR_AVX512;
            let nr_eff = (n - jg).min(NR_AVX512);
            let bp = unsafe { pb.add(js * NR_AVX512 * kc) };

            for is in is0..is1 {
                let ig = is * MR_AVX512;
                let mr_eff = (m - ig).min(MR_AVX512);
                let ap = unsafe { pa.add(is * MR_AVX512 * kc) };
                let ct = unsafe { c.add(jg * ldc + ig) };

                if mr_eff == MR_AVX512 && nr_eff == NR_AVX512 {
                    let ap_next = if is + 1 < is1 {
                        unsafe { pa.add((is + 1) * MR_AVX512 * kc) }
                    } else {
                        ap
                    };
                    unsafe { uk_24x8_full(kc, ap, bp, ct, ldc, ap_next) };
                } else {
                    unsafe {
                        dispatch_edge_uk(kc, ap, bp, ct, ldc, mr_eff, nr_eff, [0; 8], true);
                    }
                }
            }
        }
    }

    // ---- Zen 5 96 MiB 3D V-Cache Blocking Helpers ----

    /// Choose `kc <= 384` keeping packed `A + B` panels within 64 MiB of Zen 5's 96 MiB 3D V-Cache
    /// and `B_strip` (`8 * kc * 8 <= 24 KiB`) cleanly inside half of Zen 5's 48 KiB L1D.
    #[inline]
    fn choose_kc_avx512(m: usize, n: usize, k: usize) -> usize {
        const KC_MAX: usize = 384;
        const L3_PACK_BUDGET_DOUBLES: usize = 8 * 1024 * 1024; // 64 MiB
        let mn = m.saturating_add(n).max(1);
        let l3_kc = (L3_PACK_BUDGET_DOUBLES / mn).clamp(128, KC_MAX);
        let kc_cap = (l3_kc & !15).max(128);
        if k <= kc_cap {
            k
        } else {
            let chunks = k.div_ceil(kc_cap);
            k.div_ceil(chunks)
        }
    }

    /// Choose `(mc, nc_slab)` for Zen 5's 1 MiB private L2 + 96 MiB shared 3D V-Cache L3,
    /// keeping `A_tile + B_tile` cleanly inside L2 and `nc_slab` well within L2 DTLB capacity.
    #[inline]
    fn choose_tiles_avx512(m: usize, n: usize, kc: usize, nt: usize) -> (usize, usize) {
        if nt <= 1 {
            // 1T owns the full 1 MiB L2: size A_tile <= 576 KiB (73,728 f64s),
            // and sweep NC = 512 cols (<= 1.5 MiB in L3, 512 pages << 3,072 L2 DTLB entries)
            // so A_tile is reused 64x from L2 with zero L2 DTLB thrashing on C.
            let mc_l2 = ((73_728 / kc.max(1)) / MR_AVX512).clamp(2, 24) * MR_AVX512;
            let nc_l3 = (512usize / NR_AVX512) * NR_AVX512;
            return (mc_l2, nc_l3);
        }

        // Parallel: 1 thread/core (<= 8T) gets 576 KiB L2 budget for A_tile;
        // SMT (> 8T, 2 threads sharing 1 MiB L2) gets 384 KiB/thread.
        let l2_budget_f64 = if nt > 8 { 49_152usize } else { 73_728usize };
        let mc_l2 = ((l2_budget_f64 / kc.max(1)) / MR_AVX512).clamp(2, 16) * MR_AVX512;
        let dim = m.max(n);
        let (raw_mc, raw_nc) = if dim <= 768 {
            (72usize, 48usize)
        } else if dim <= 1536 {
            (96, 64)
        } else if dim <= 3072 {
            (mc_l2.min(168), 96)
        } else if kc <= 256 {
            (mc_l2, 128)
        } else {
            // Larger kc (> 256): keep B_tile <= 288 KiB so A_tile + B_tile fits in 1 MiB L2.
            (mc_l2, 96)
        };
        let mc = (raw_mc / MR_AVX512).max(1) * MR_AVX512;
        let nc = (raw_nc / NR_AVX512).max(1) * NR_AVX512;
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

    // ---- 1T Drivers ----

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemm_nt_rect_sub_avx512(
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        if k == 1 {
            unsafe { rank1_rect_range(m, 0, n, a, b, c, ldc) };
            return;
        }
        if k == 2 {
            unsafe { rank2_rect_range(m, 0, n, a, lda, b, ldb, c, ldc) };
            return;
        }
        if (m <= 48 && (n <= 64 || k <= 16)) || (k <= 16 && m <= 128 && n <= 128) {
            unsafe { unpacked_rect_avx512(m, n, k, a, lda, b, ldb, c, ldc) };
            return;
        }

        TL_WORKSPACE.with(|cell| {
            let mut ws = cell.borrow_mut();
            let kc_step = choose_kc_avx512(m, n, k);
            let (mc, nc_slab) = choose_tiles_avx512(m, n, kc_step, 1);
            let n_a = m.div_ceil(MR_AVX512);
            let n_b = n.div_ceil(NR_AVX512);
            let slab_strips = (nc_slab / NR_AVX512).max(1);

            let mut pc = 0usize;
            while pc < k {
                let kc = (k - pc).min(kc_step);
                let pa = ws.ensure_a(n_a * MR_AVX512 * kc);
                let pb = ws.ensure_b(n_b * NR_AVX512 * kc);
                unsafe {
                    pack_strips_24(m, 0, n_a, kc, a.add(pc * lda), lda, pa);
                    pack_strips_8(n, 0, n_b, kc, b.add(pc * ldb), ldb, pb);

                    let mut js0 = 0usize;
                    while js0 < n_b {
                        let js1 = (js0 + slab_strips).min(n_b);
                        let mut ic = 0usize;
                        while ic < m {
                            let ic1 = (ic + mc).min(m);
                            run_rect_macro_tile(kc, m, n, ic, ic1, js0, js1, pa, pb, c, ldc);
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
    pub unsafe fn gemm_nt_lower_sub_avx512(
        m: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        if k == 1 {
            unsafe { rank1_lower_range(m, 0, m, a, b, c, ldc) };
            return;
        }
        if k == 2 {
            unsafe { rank2_lower_range(m, 0, m, a, lda, b, ldb, c, ldc) };
            return;
        }
        if m <= 48 || (k <= 16 && m <= 128) {
            unsafe { unpacked_lower_avx512(m, k, a, lda, b, ldb, c, ldc) };
            return;
        }

        TL_WORKSPACE.with(|cell| {
            let mut ws = cell.borrow_mut();
            let kc_step = choose_kc_avx512(m, m, k);
            let (mc, nc_slab) = choose_tiles_avx512(m, m, kc_step, 1);
            let n_a = m.div_ceil(MR_AVX512);
            let n_b = m.div_ceil(NR_AVX512);
            let slab_strips = (nc_slab / NR_AVX512).max(1);

            let mut pc = 0usize;
            while pc < k {
                let kc = (k - pc).min(kc_step);
                let pa = ws.ensure_a(n_a * MR_AVX512 * kc);
                let pb = ws.ensure_b(n_b * NR_AVX512 * kc);
                unsafe {
                    pack_strips_24(m, 0, n_a, kc, a.add(pc * lda), lda, pa);
                    pack_strips_8(m, 0, n_b, kc, b.add(pc * ldb), ldb, pb);

                    let mut js0 = 0usize;
                    while js0 < n_b {
                        let js1 = (js0 + slab_strips).min(n_b);
                        let j0 = js0 * NR_AVX512;
                        let mut ic = (j0 / MR_AVX512) * MR_AVX512;
                        while ic < m {
                            let ic1 = (ic + mc).min(m);
                            let js1_eff = js1.min(ic1.div_ceil(NR_AVX512));
                            if js0 < js1_eff {
                                run_lower_macro_tile(kc, m, ic, ic1, js0, js1_eff, pa, pb, c, ldc);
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

    // ---- Multi-Threaded Shared-Pack Drivers (via DagThreadPool::parallel_for) ----

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemm_nt_lower_sub_par_avx512(
        m: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
        pool: &DagThreadPool,
    ) {
        let a_s = SyncConstPtr(a);
        let b_s = SyncConstPtr(b);
        let c_s = SyncMutPtr(c);

        if k == 1 || k == 2 {
            let chunk = 16usize;
            let n_chunks = m.div_ceil(chunk);
            pool.parallel_for_nested(n_chunks, |ci| {
                let j0 = ci * chunk;
                let j1 = (j0 + chunk).min(m);
                unsafe {
                    if k == 1 {
                        rank1_lower_range(m, j0, j1, a_s.ptr(), b_s.ptr(), c_s.ptr(), ldc);
                    } else {
                        rank2_lower_range(
                            m,
                            j0,
                            j1,
                            a_s.ptr(),
                            lda,
                            b_s.ptr(),
                            ldb,
                            c_s.ptr(),
                            ldc,
                        );
                    }
                }
            });
            return;
        }

        let nt = pool.num_threads();
        let mut lease = SharedWorkspaceLease::acquire();
        let ws = lease.get_mut();
        let kc_step = choose_kc_avx512(m, m, k);
        let (mc, nc_slab) = choose_tiles_avx512(m, m, kc_step, nt);
        let n_a = m.div_ceil(MR_AVX512);
        let n_b = m.div_ceil(NR_AVX512);
        let slab_strips = (nc_slab / NR_AVX512).max(1);
        let num_jslabs = n_b.div_ceil(slab_strips);

        ws.tiles.clear();
        for jsb in 0..num_jslabs {
            let js0 = jsb * slab_strips;
            let js1 = (js0 + slab_strips).min(n_b);
            let mut ic = ((js0 * NR_AVX512) / MR_AVX512) * MR_AVX512;
            while ic < m {
                let ic1 = (ic + mc).min(m);
                let js1_eff = js1.min(ic1.div_ceil(NR_AVX512));
                if js0 < js1_eff {
                    ws.tiles.push((ic, ic1, js0, js1_eff));
                }
                ic = ic1;
            }
        }
        // LPT ordering: largest full tiles execute first, smaller diagonal/edge tiles fill the tail.
        ws.tiles.sort_unstable_by(|a, b| {
            let area_a = lower_tile_area(a.0, a.1, a.2 * NR_AVX512, (a.3 * NR_AVX512).min(m));
            let area_b = lower_tile_area(b.0, b.1, b.2 * NR_AVX512, (b.3 * NR_AVX512).min(m));
            area_b.cmp(&area_a)
        });

        let pa_s = SyncMutPtr(ws.ensure_a(n_a * MR_AVX512 * kc_step));
        let pb_s = SyncMutPtr(ws.ensure_b(n_b * NR_AVX512 * kc_step));
        let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
        let pack_tasks = nt.max(1);

        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(kc_step);

            // Phase 1: Shared once-only parallel TLB- & L1D-conflict-free packing of A and B panels.
            pool.parallel_for_nested(pack_tasks, |tid| unsafe {
                let a_s0 = tid * n_a / pack_tasks;
                let a_s1 = (tid + 1) * n_a / pack_tasks;
                if a_s0 < a_s1 {
                    pack_strips_24(m, a_s0, a_s1, kc, a_s.ptr().add(pc * lda), lda, pa_s.ptr());
                }
                let b_s0 = tid * n_b / pack_tasks;
                let b_s1 = (tid + 1) * n_b / pack_tasks;
                if b_s0 < b_s1 {
                    pack_strips_8(m, b_s0, b_s1, kc, b_s.ptr().add(pc * ldb), ldb, pb_s.ptr());
                }
            });

            // Phase 2: Dynamic 2D macro-tile execution across all worker threads.
            pool.parallel_for_nested(tiles_slice.len(), |ti| {
                let (ic0, ic1, js0, js1) = tiles_slice[ti];
                unsafe {
                    run_lower_macro_tile(
                        kc,
                        m,
                        ic0,
                        ic1,
                        js0,
                        js1,
                        pa_s.ptr(),
                        pb_s.ptr(),
                        c_s.ptr(),
                        ldc,
                    );
                }
            });

            pc += kc;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn gemm_nt_rect_sub_par_avx512(
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
        pool: &DagThreadPool,
    ) {
        let a_s = SyncConstPtr(a);
        let b_s = SyncConstPtr(b);
        let c_s = SyncMutPtr(c);

        if k == 1 || k == 2 {
            let chunk = 16usize;
            let n_chunks = n.div_ceil(chunk);
            pool.parallel_for_nested(n_chunks, |ci| {
                let j0 = ci * chunk;
                let j1 = (j0 + chunk).min(n);
                unsafe {
                    if k == 1 {
                        rank1_rect_range(m, j0, j1, a_s.ptr(), b_s.ptr(), c_s.ptr(), ldc);
                    } else {
                        rank2_rect_range(m, j0, j1, a_s.ptr(), lda, b_s.ptr(), ldb, c_s.ptr(), ldc);
                    }
                }
            });
            return;
        }

        let nt = pool.num_threads();
        let mut lease = SharedWorkspaceLease::acquire();
        let ws = lease.get_mut();
        let kc_step = choose_kc_avx512(m, n, k);
        let (mc, nc_slab) = choose_tiles_avx512(m, n, kc_step, nt);
        let n_a = m.div_ceil(MR_AVX512);
        let n_b = n.div_ceil(NR_AVX512);
        let slab_strips = (nc_slab / NR_AVX512).max(1);
        let num_jslabs = n_b.div_ceil(slab_strips);

        ws.tiles.clear();
        for jsb in 0..num_jslabs {
            let js0 = jsb * slab_strips;
            let js1 = (js0 + slab_strips).min(n_b);
            let mut ic = 0usize;
            while ic < m {
                let ic1 = (ic + mc).min(m);
                ws.tiles.push((ic, ic1, js0, js1));
                ic = ic1;
            }
        }

        let pa_s = SyncMutPtr(ws.ensure_a(n_a * MR_AVX512 * kc_step));
        let pb_s = SyncMutPtr(ws.ensure_b(n_b * NR_AVX512 * kc_step));
        let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
        let pack_tasks = nt.max(1);

        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(kc_step);

            pool.parallel_for_nested(pack_tasks, |tid| unsafe {
                let a_s0 = tid * n_a / pack_tasks;
                let a_s1 = (tid + 1) * n_a / pack_tasks;
                if a_s0 < a_s1 {
                    pack_strips_24(m, a_s0, a_s1, kc, a_s.ptr().add(pc * lda), lda, pa_s.ptr());
                }
                let b_s0 = tid * n_b / pack_tasks;
                let b_s1 = (tid + 1) * n_b / pack_tasks;
                if b_s0 < b_s1 {
                    pack_strips_8(n, b_s0, b_s1, kc, b_s.ptr().add(pc * ldb), ldb, pb_s.ptr());
                }
            });

            pool.parallel_for_nested(tiles_slice.len(), |ti| {
                let (ic0, ic1, js0, js1) = tiles_slice[ti];
                unsafe {
                    run_rect_macro_tile(
                        kc,
                        m,
                        n,
                        ic0,
                        ic1,
                        js0,
                        js1,
                        pa_s.ptr(),
                        pb_s.ptr(),
                        c_s.ptr(),
                        ldc,
                    );
                }
            });

            pc += kc;
        }
    }
}

// ============================================================================
// AVX2 Backend (B15 8x6 YMM Microkernel, NC = 240, 15/16 YMM, 0 Spills)
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx2 {
    use std::arch::x86_64::*;

    use super::{
        KC_AVX2, MC_AVX2, MR_AVX2, NC_AVX2, NR_AVX2, SMALL_FRONT_M, SMALL_RECT_N,
        SharedWorkspaceLease, SyncConstPtr, SyncMutPtr, TL_WORKSPACE, TileBuf8x6, choose_2d_tiles,
    };
    use crate::parallel::dag_pool::DagThreadPool;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn pack_a_8(mc: usize, kc: usize, a: *const f64, lda: usize, mut dst: *mut f64) {
        let mut ir = 0usize;
        while ir + MR_AVX2 <= mc {
            for p in 0..kc {
                unsafe {
                    let src = a.add(p * lda + ir);
                    let v0 = _mm256_loadu_pd(src);
                    let v1 = _mm256_loadu_pd(src.add(4));
                    _mm256_store_pd(dst, v0);
                    _mm256_store_pd(dst.add(4), v1);
                    dst = dst.add(MR_AVX2);
                }
            }
            ir += MR_AVX2;
        }
        let rem = mc - ir;
        if rem > 0 {
            for p in 0..kc {
                unsafe {
                    let src = a.add(p * lda + ir);
                    for r in 0..rem {
                        *dst.add(r) = *src.add(r);
                    }
                    for r in rem..MR_AVX2 {
                        *dst.add(r) = 0.0;
                    }
                    dst = dst.add(MR_AVX2);
                }
            }
        }
    }

    /// Pack `nc x kc` of `B` into `NR = 6` micro-panels.
    /// Stride is `6 * 8 = 48` bytes (16B-aligned, NOT 32B-aligned), so unaligned stores are required.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn pack_b_6(nc: usize, kc: usize, b: *const f64, ldb: usize, mut dst: *mut f64) {
        let mut jr = 0usize;
        while jr + NR_AVX2 <= nc {
            for p in 0..kc {
                unsafe {
                    let src = b.add(p * ldb + jr);
                    let v0 = _mm256_loadu_pd(src);
                    let v1 = _mm_loadu_pd(src.add(4));
                    _mm256_storeu_pd(dst, v0);
                    _mm_storeu_pd(dst.add(4), v1);
                    dst = dst.add(NR_AVX2);
                }
            }
            jr += NR_AVX2;
        }
        let rem = nc - jr;
        if rem > 0 {
            for p in 0..kc {
                unsafe {
                    let src = b.add(p * ldb + jr);
                    for r in 0..rem {
                        *dst.add(r) = *src.add(r);
                    }
                    for r in rem..NR_AVX2 {
                        *dst.add(r) = 0.0;
                    }
                    dst = dst.add(NR_AVX2);
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn pack_strips_8_avx2(
        m: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        a: *const f64,
        lda: usize,
        dst_base: *mut f64,
    ) {
        for st in s0..s1 {
            let ir = st * MR_AVX2;
            let rem = (m - ir).min(MR_AVX2);
            let mut dst = unsafe { dst_base.add(st * kc * MR_AVX2) };
            if rem == MR_AVX2 {
                for p in 0..kc {
                    unsafe {
                        let src = a.add(p * lda + ir);
                        _mm256_store_pd(dst, _mm256_loadu_pd(src));
                        _mm256_store_pd(dst.add(4), _mm256_loadu_pd(src.add(4)));
                        dst = dst.add(MR_AVX2);
                    }
                }
            } else {
                for p in 0..kc {
                    unsafe {
                        let src = a.add(p * lda + ir);
                        for r in 0..rem {
                            *dst.add(r) = *src.add(r);
                        }
                        for r in rem..MR_AVX2 {
                            *dst.add(r) = 0.0;
                        }
                        dst = dst.add(MR_AVX2);
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn pack_strips_6_avx2(
        n: usize,
        s0: usize,
        s1: usize,
        kc: usize,
        b: *const f64,
        ldb: usize,
        dst_base: *mut f64,
    ) {
        for st in s0..s1 {
            let jr = st * NR_AVX2;
            let rem = (n - jr).min(NR_AVX2);
            let mut dst = unsafe { dst_base.add(st * kc * NR_AVX2) };
            if rem == NR_AVX2 {
                for p in 0..kc {
                    unsafe {
                        let src = b.add(p * ldb + jr);
                        _mm256_storeu_pd(dst, _mm256_loadu_pd(src));
                        _mm_storeu_pd(dst.add(4), _mm_loadu_pd(src.add(4)));
                        dst = dst.add(NR_AVX2);
                    }
                }
            } else {
                for p in 0..kc {
                    unsafe {
                        let src = b.add(p * ldb + jr);
                        for r in 0..rem {
                            *dst.add(r) = *src.add(r);
                        }
                        for r in rem..NR_AVX2 {
                            *dst.add(r) = 0.0;
                        }
                        dst = dst.add(NR_AVX2);
                    }
                }
            }
        }
    }

    /// B15 AVX2 8x6 microkernel: 12 YMM accumulators + 2 A-loads + 1 reused B-broadcast = 15/16 YMM,
    /// zero inner-loop spills across both `x86-64` and `x86-64-v3`.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn microkernel_8x6_full(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let mut c00 = _mm256_loadu_pd(c);
            let mut c10 = _mm256_loadu_pd(c.add(4));
            let mut c01 = _mm256_loadu_pd(c.add(ldc));
            let mut c11 = _mm256_loadu_pd(c.add(ldc + 4));
            let mut c02 = _mm256_loadu_pd(c.add(2 * ldc));
            let mut c12 = _mm256_loadu_pd(c.add(2 * ldc + 4));
            let mut c03 = _mm256_loadu_pd(c.add(3 * ldc));
            let mut c13 = _mm256_loadu_pd(c.add(3 * ldc + 4));
            let mut c04 = _mm256_loadu_pd(c.add(4 * ldc));
            let mut c14 = _mm256_loadu_pd(c.add(4 * ldc + 4));
            let mut c05 = _mm256_loadu_pd(c.add(5 * ldc));
            let mut c15 = _mm256_loadu_pd(c.add(5 * ldc + 4));

            macro_rules! fma_step_8x6 {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm256_load_pd($ap);
                    let a1 = _mm256_load_pd($ap.add(4));

                    let b = _mm256_broadcast_sd(&*$bp);
                    c00 = _mm256_fnmadd_pd(a0, b, c00);
                    c10 = _mm256_fnmadd_pd(a1, b, c10);

                    let b = _mm256_broadcast_sd(&*$bp.add(1));
                    c01 = _mm256_fnmadd_pd(a0, b, c01);
                    c11 = _mm256_fnmadd_pd(a1, b, c11);

                    let b = _mm256_broadcast_sd(&*$bp.add(2));
                    c02 = _mm256_fnmadd_pd(a0, b, c02);
                    c12 = _mm256_fnmadd_pd(a1, b, c12);

                    let b = _mm256_broadcast_sd(&*$bp.add(3));
                    c03 = _mm256_fnmadd_pd(a0, b, c03);
                    c13 = _mm256_fnmadd_pd(a1, b, c13);

                    let b = _mm256_broadcast_sd(&*$bp.add(4));
                    c04 = _mm256_fnmadd_pd(a0, b, c04);
                    c14 = _mm256_fnmadd_pd(a1, b, c14);

                    let b = _mm256_broadcast_sd(&*$bp.add(5));
                    c05 = _mm256_fnmadd_pd(a0, b, c05);
                    c15 = _mm256_fnmadd_pd(a1, b, c15);
                }};
            }

            let mut rem = kc;
            while rem >= 4 {
                fma_step_8x6!(ap, bp);
                fma_step_8x6!(ap.add(8), bp.add(6));
                fma_step_8x6!(ap.add(16), bp.add(12));
                fma_step_8x6!(ap.add(24), bp.add(18));
                ap = ap.add(32);
                bp = bp.add(24);
                rem -= 4;
            }
            while rem > 0 {
                fma_step_8x6!(ap, bp);
                ap = ap.add(8);
                bp = bp.add(6);
                rem -= 1;
            }

            _mm256_storeu_pd(c, c00);
            _mm256_storeu_pd(c.add(4), c10);
            _mm256_storeu_pd(c.add(ldc), c01);
            _mm256_storeu_pd(c.add(ldc + 4), c11);
            _mm256_storeu_pd(c.add(2 * ldc), c02);
            _mm256_storeu_pd(c.add(2 * ldc + 4), c12);
            _mm256_storeu_pd(c.add(3 * ldc), c03);
            _mm256_storeu_pd(c.add(3 * ldc + 4), c13);
            _mm256_storeu_pd(c.add(4 * ldc), c04);
            _mm256_storeu_pd(c.add(4 * ldc + 4), c14);
            _mm256_storeu_pd(c.add(5 * ldc), c05);
            _mm256_storeu_pd(c.add(5 * ldc + 4), c15);
        }
    }

    /// Computes `-ap * bp^T` into a 32-byte-aligned 8x6 stack buffer (col-major, stride 8).
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn microkernel_8x6_accum_buf(
        kc: usize,
        mut ap: *const f64,
        mut bp: *const f64,
        out: &mut TileBuf8x6,
    ) {
        unsafe {
            let z = _mm256_setzero_pd();
            let mut c00 = z;
            let mut c10 = z;
            let mut c01 = z;
            let mut c11 = z;
            let mut c02 = z;
            let mut c12 = z;
            let mut c03 = z;
            let mut c13 = z;
            let mut c04 = z;
            let mut c14 = z;
            let mut c05 = z;
            let mut c15 = z;

            macro_rules! fma_step_8x6 {
                ($ap:expr, $bp:expr) => {{
                    let a0 = _mm256_load_pd($ap);
                    let a1 = _mm256_load_pd($ap.add(4));

                    let b = _mm256_broadcast_sd(&*$bp);
                    c00 = _mm256_fnmadd_pd(a0, b, c00);
                    c10 = _mm256_fnmadd_pd(a1, b, c10);

                    let b = _mm256_broadcast_sd(&*$bp.add(1));
                    c01 = _mm256_fnmadd_pd(a0, b, c01);
                    c11 = _mm256_fnmadd_pd(a1, b, c11);

                    let b = _mm256_broadcast_sd(&*$bp.add(2));
                    c02 = _mm256_fnmadd_pd(a0, b, c02);
                    c12 = _mm256_fnmadd_pd(a1, b, c12);

                    let b = _mm256_broadcast_sd(&*$bp.add(3));
                    c03 = _mm256_fnmadd_pd(a0, b, c03);
                    c13 = _mm256_fnmadd_pd(a1, b, c13);

                    let b = _mm256_broadcast_sd(&*$bp.add(4));
                    c04 = _mm256_fnmadd_pd(a0, b, c04);
                    c14 = _mm256_fnmadd_pd(a1, b, c14);

                    let b = _mm256_broadcast_sd(&*$bp.add(5));
                    c05 = _mm256_fnmadd_pd(a0, b, c05);
                    c15 = _mm256_fnmadd_pd(a1, b, c15);
                }};
            }

            let mut rem = kc;
            while rem >= 4 {
                fma_step_8x6!(ap, bp);
                fma_step_8x6!(ap.add(8), bp.add(6));
                fma_step_8x6!(ap.add(16), bp.add(12));
                fma_step_8x6!(ap.add(24), bp.add(18));
                ap = ap.add(32);
                bp = bp.add(24);
                rem -= 4;
            }
            while rem > 0 {
                fma_step_8x6!(ap, bp);
                ap = ap.add(8);
                bp = bp.add(6);
                rem -= 1;
            }

            let p = out.0.as_mut_ptr();
            _mm256_store_pd(p, c00);
            _mm256_store_pd(p.add(4), c10);
            _mm256_store_pd(p.add(8), c01);
            _mm256_store_pd(p.add(12), c11);
            _mm256_store_pd(p.add(16), c02);
            _mm256_store_pd(p.add(20), c12);
            _mm256_store_pd(p.add(24), c03);
            _mm256_store_pd(p.add(28), c13);
            _mm256_store_pd(p.add(32), c04);
            _mm256_store_pd(p.add(36), c14);
            _mm256_store_pd(p.add(40), c05);
            _mm256_store_pd(p.add(44), c15);
        }
    }

    // ---- Unpacked Small-Front Fast Paths (AVX2, m <= 24) ----

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn unpacked_rect_small_avx2(
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let mut j = 0usize;
            while j + 4 <= n {
                let c0p = c.add(j * ldc);
                let c1p = c.add((j + 1) * ldc);
                let c2p = c.add((j + 2) * ldc);
                let c3p = c.add((j + 3) * ldc);

                let mut i = 0usize;
                while i + 4 <= m {
                    let mut v0 = _mm256_loadu_pd(c0p.add(i));
                    let mut v1 = _mm256_loadu_pd(c1p.add(i));
                    let mut v2 = _mm256_loadu_pd(c2p.add(i));
                    let mut v3 = _mm256_loadu_pd(c3p.add(i));
                    for p in 0..k {
                        let av = _mm256_loadu_pd(a.add(p * lda + i));
                        let bp = b.add(p * ldb + j);
                        v0 = _mm256_fnmadd_pd(av, _mm256_broadcast_sd(&*bp), v0);
                        v1 = _mm256_fnmadd_pd(av, _mm256_broadcast_sd(&*bp.add(1)), v1);
                        v2 = _mm256_fnmadd_pd(av, _mm256_broadcast_sd(&*bp.add(2)), v2);
                        v3 = _mm256_fnmadd_pd(av, _mm256_broadcast_sd(&*bp.add(3)), v3);
                    }
                    _mm256_storeu_pd(c0p.add(i), v0);
                    _mm256_storeu_pd(c1p.add(i), v1);
                    _mm256_storeu_pd(c2p.add(i), v2);
                    _mm256_storeu_pd(c3p.add(i), v3);
                    i += 4;
                }
                while i < m {
                    let mut s0 = *c0p.add(i);
                    let mut s1 = *c1p.add(i);
                    let mut s2 = *c2p.add(i);
                    let mut s3 = *c3p.add(i);
                    for p in 0..k {
                        let av = *a.add(p * lda + i);
                        let bp = b.add(p * ldb + j);
                        s0 = (-av).mul_add(*bp, s0);
                        s1 = (-av).mul_add(*bp.add(1), s1);
                        s2 = (-av).mul_add(*bp.add(2), s2);
                        s3 = (-av).mul_add(*bp.add(3), s3);
                    }
                    *c0p.add(i) = s0;
                    *c1p.add(i) = s1;
                    *c2p.add(i) = s2;
                    *c3p.add(i) = s3;
                    i += 1;
                }
                j += 4;
            }
            while j < n {
                let c0p = c.add(j * ldc);
                let mut i = 0usize;
                while i + 4 <= m {
                    let mut v0 = _mm256_loadu_pd(c0p.add(i));
                    for p in 0..k {
                        let av = _mm256_loadu_pd(a.add(p * lda + i));
                        v0 = _mm256_fnmadd_pd(av, _mm256_broadcast_sd(&*b.add(p * ldb + j)), v0);
                    }
                    _mm256_storeu_pd(c0p.add(i), v0);
                    i += 4;
                }
                while i < m {
                    let mut s0 = *c0p.add(i);
                    for p in 0..k {
                        s0 = (-*a.add(p * lda + i)).mul_add(*b.add(p * ldb + j), s0);
                    }
                    *c0p.add(i) = s0;
                    i += 1;
                }
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn unpacked_lower_small_avx2(
        m: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let mut j = 0usize;
            while j + 4 <= m {
                let mut s00 = *c.add(j * ldc + j);
                let mut s10 = *c.add(j * ldc + j + 1);
                let mut s20 = *c.add(j * ldc + j + 2);
                let mut s11 = *c.add((j + 1) * ldc + j + 1);
                let mut s21 = *c.add((j + 1) * ldc + j + 2);
                let mut s22 = *c.add((j + 2) * ldc + j + 2);

                for p in 0..k {
                    let ap = a.add(p * lda + j);
                    let bp = b.add(p * ldb + j);
                    let a0 = *ap;
                    let a1 = *ap.add(1);
                    let a2 = *ap.add(2);
                    let b0 = *bp;
                    let b1 = *bp.add(1);
                    let b2 = *bp.add(2);
                    s00 = (-a0).mul_add(b0, s00);
                    s10 = (-a1).mul_add(b0, s10);
                    s20 = (-a2).mul_add(b0, s20);
                    s11 = (-a1).mul_add(b1, s11);
                    s21 = (-a2).mul_add(b1, s21);
                    s22 = (-a2).mul_add(b2, s22);
                }

                *c.add(j * ldc + j) = s00;
                *c.add(j * ldc + j + 1) = s10;
                *c.add(j * ldc + j + 2) = s20;
                *c.add((j + 1) * ldc + j + 1) = s11;
                *c.add((j + 1) * ldc + j + 2) = s21;
                *c.add((j + 2) * ldc + j + 2) = s22;

                let i_start = j + 3;
                let rem_rows = m - i_start;
                unpacked_rect_small_avx2(
                    rem_rows,
                    4,
                    k,
                    a.add(i_start),
                    lda,
                    b.add(j),
                    ldb,
                    c.add(j * ldc + i_start),
                    ldc,
                );
                j += 4;
            }
            while j < m {
                let cj = c.add(j * ldc);
                for i in j..m {
                    let mut v = *cj.add(i);
                    for p in 0..k {
                        v = (-*a.add(p * lda + i)).mul_add(*b.add(p * ldb + j), v);
                    }
                    *cj.add(i) = v;
                }
                j += 1;
            }
        }
    }

    // ---- Rank-1 & Rank-2 Fast Paths ----

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn rank1_rect_range(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f64,
        b: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            for j in j0..j1 {
                let bj = *b.add(j);
                let vb = _mm256_set1_pd(bj);
                let cj = c.add(j * ldc);
                let mut i = 0usize;
                while i + 8 <= m {
                    let a0 = _mm256_loadu_pd(a.add(i));
                    let a1 = _mm256_loadu_pd(a.add(i + 4));
                    let c0 = _mm256_loadu_pd(cj.add(i));
                    let c1 = _mm256_loadu_pd(cj.add(i + 4));
                    _mm256_storeu_pd(cj.add(i), _mm256_fnmadd_pd(a0, vb, c0));
                    _mm256_storeu_pd(cj.add(i + 4), _mm256_fnmadd_pd(a1, vb, c1));
                    i += 8;
                }
                while i + 4 <= m {
                    let a0 = _mm256_loadu_pd(a.add(i));
                    let c0 = _mm256_loadu_pd(cj.add(i));
                    _mm256_storeu_pd(cj.add(i), _mm256_fnmadd_pd(a0, vb, c0));
                    i += 4;
                }
                while i < m {
                    *cj.add(i) = (-*a.add(i)).mul_add(bj, *cj.add(i));
                    i += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn rank2_rect_range(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let a_col1 = a.add(lda);
            let b_col1 = b.add(ldb);
            for j in j0..j1 {
                let b0s = *b.add(j);
                let b1s = *b_col1.add(j);
                let vb0 = _mm256_set1_pd(b0s);
                let vb1 = _mm256_set1_pd(b1s);
                let cj = c.add(j * ldc);
                let mut i = 0usize;
                while i + 8 <= m {
                    let c0 = _mm256_loadu_pd(cj.add(i));
                    let c1 = _mm256_loadu_pd(cj.add(i + 4));
                    let r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a.add(i)), vb0, c0);
                    let r1 = _mm256_fnmadd_pd(_mm256_loadu_pd(a.add(i + 4)), vb0, c1);
                    let r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a_col1.add(i)), vb1, r0);
                    let r1 = _mm256_fnmadd_pd(_mm256_loadu_pd(a_col1.add(i + 4)), vb1, r1);
                    _mm256_storeu_pd(cj.add(i), r0);
                    _mm256_storeu_pd(cj.add(i + 4), r1);
                    i += 8;
                }
                while i + 4 <= m {
                    let c0 = _mm256_loadu_pd(cj.add(i));
                    let r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a.add(i)), vb0, c0);
                    let r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a_col1.add(i)), vb1, r0);
                    _mm256_storeu_pd(cj.add(i), r0);
                    i += 4;
                }
                while i < m {
                    let mut v = *cj.add(i);
                    v = (-*a.add(i)).mul_add(b0s, v);
                    v = (-*a_col1.add(i)).mul_add(b1s, v);
                    *cj.add(i) = v;
                    i += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn rank1_lower_range(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f64,
        b: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            for j in j0..j1 {
                let bj = *b.add(j);
                let vb = _mm256_set1_pd(bj);
                let cj = c.add(j * ldc);
                let mut i = j;
                while i + 8 <= m {
                    let a0 = _mm256_loadu_pd(a.add(i));
                    let a1 = _mm256_loadu_pd(a.add(i + 4));
                    let c0 = _mm256_loadu_pd(cj.add(i));
                    let c1 = _mm256_loadu_pd(cj.add(i + 4));
                    _mm256_storeu_pd(cj.add(i), _mm256_fnmadd_pd(a0, vb, c0));
                    _mm256_storeu_pd(cj.add(i + 4), _mm256_fnmadd_pd(a1, vb, c1));
                    i += 8;
                }
                while i + 4 <= m {
                    let a0 = _mm256_loadu_pd(a.add(i));
                    let c0 = _mm256_loadu_pd(cj.add(i));
                    _mm256_storeu_pd(cj.add(i), _mm256_fnmadd_pd(a0, vb, c0));
                    i += 4;
                }
                while i < m {
                    *cj.add(i) = (-*a.add(i)).mul_add(bj, *cj.add(i));
                    i += 1;
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn rank2_lower_range(
        m: usize,
        j0: usize,
        j1: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        unsafe {
            let a_col1 = a.add(lda);
            let b_col1 = b.add(ldb);
            for j in j0..j1 {
                let b0s = *b.add(j);
                let b1s = *b_col1.add(j);
                let vb0 = _mm256_set1_pd(b0s);
                let vb1 = _mm256_set1_pd(b1s);
                let cj = c.add(j * ldc);
                let mut i = j;
                while i + 8 <= m {
                    let c0 = _mm256_loadu_pd(cj.add(i));
                    let c1 = _mm256_loadu_pd(cj.add(i + 4));
                    let r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a.add(i)), vb0, c0);
                    let r1 = _mm256_fnmadd_pd(_mm256_loadu_pd(a.add(i + 4)), vb0, c1);
                    let r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a_col1.add(i)), vb1, r0);
                    let r1 = _mm256_fnmadd_pd(_mm256_loadu_pd(a_col1.add(i + 4)), vb1, r1);
                    _mm256_storeu_pd(cj.add(i), r0);
                    _mm256_storeu_pd(cj.add(i + 4), r1);
                    i += 8;
                }
                while i + 4 <= m {
                    let c0 = _mm256_loadu_pd(cj.add(i));
                    let r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a.add(i)), vb0, c0);
                    let r0 = _mm256_fnmadd_pd(_mm256_loadu_pd(a_col1.add(i)), vb1, r0);
                    _mm256_storeu_pd(cj.add(i), r0);
                    i += 4;
                }
                while i < m {
                    let mut v = *cj.add(i);
                    v = (-*a.add(i)).mul_add(b0s, v);
                    v = (-*a_col1.add(i)).mul_add(b1s, v);
                    *cj.add(i) = v;
                    i += 1;
                }
            }
        }
    }

    // ---- 1T Drivers (B15 8x6, NC = 240) ----

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_nt_rect_sub_avx2(
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        if k == 1 {
            unsafe { rank1_rect_range(m, 0, n, a, b, c, ldc) };
            return;
        }
        if k == 2 {
            unsafe { rank2_rect_range(m, 0, n, a, lda, b, ldb, c, ldc) };
            return;
        }
        if m <= SMALL_FRONT_M && n <= SMALL_RECT_N {
            unsafe { unpacked_rect_small_avx2(m, n, k, a, lda, b, ldb, c, ldc) };
            return;
        }

        TL_WORKSPACE.with(|cell| {
            let mut ws = cell.borrow_mut();
            let packed_a = ws.ensure_a(MC_AVX2 * KC_AVX2);
            let packed_b = ws.ensure_b(NC_AVX2 * KC_AVX2);
            let mut tile_buf = TileBuf8x6([0.0; MR_AVX2 * NR_AVX2]);

            let mut jc = 0usize;
            while jc < n {
                let nc = (n - jc).min(NC_AVX2);
                let mut pc = 0usize;
                while pc < k {
                    let kc = (k - pc).min(KC_AVX2);
                    unsafe {
                        pack_b_6(nc, kc, b.add(pc * ldb + jc), ldb, packed_b);
                    }

                    let mut ic = 0usize;
                    while ic < m {
                        let mc = (m - ic).min(MC_AVX2);
                        unsafe {
                            pack_a_8(mc, kc, a.add(pc * lda + ic), lda, packed_a);
                        }

                        let mut jr = 0usize;
                        let mut bp_off = 0usize;
                        while jr < nc {
                            let nr = (nc - jr).min(NR_AVX2);
                            let bp = unsafe { packed_b.add(bp_off) };

                            let mut ir = 0usize;
                            let mut ap_off = 0usize;
                            while ir < mc {
                                let mr = (mc - ir).min(MR_AVX2);
                                let ap = unsafe { packed_a.add(ap_off) };
                                let c_tile = unsafe { c.add((jc + jr) * ldc + (ic + ir)) };

                                if mr == MR_AVX2 && nr == NR_AVX2 {
                                    unsafe {
                                        microkernel_8x6_full(kc, ap, bp, c_tile, ldc);
                                    }
                                } else {
                                    unsafe {
                                        microkernel_8x6_accum_buf(kc, ap, bp, &mut tile_buf);
                                        for jj in 0..nr {
                                            let dst_col = c_tile.add(jj * ldc);
                                            let src_col = jj * MR_AVX2;
                                            for ii in 0..mr {
                                                *dst_col.add(ii) += tile_buf.0[src_col + ii];
                                            }
                                        }
                                    }
                                }

                                ir += MR_AVX2;
                                ap_off += MR_AVX2 * kc;
                            }

                            jr += NR_AVX2;
                            bp_off += NR_AVX2 * kc;
                        }

                        ic += MC_AVX2;
                    }

                    pc += KC_AVX2;
                }
                jc += NC_AVX2;
            }
        });
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_nt_lower_sub_avx2(
        m: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
    ) {
        if k == 1 {
            unsafe { rank1_lower_range(m, 0, m, a, b, c, ldc) };
            return;
        }
        if k == 2 {
            unsafe { rank2_lower_range(m, 0, m, a, lda, b, ldb, c, ldc) };
            return;
        }
        if m <= SMALL_FRONT_M {
            unsafe { unpacked_lower_small_avx2(m, k, a, lda, b, ldb, c, ldc) };
            return;
        }

        TL_WORKSPACE.with(|cell| {
            let mut ws = cell.borrow_mut();
            let packed_a = ws.ensure_a(MC_AVX2 * KC_AVX2);
            let packed_b = ws.ensure_b(NC_AVX2 * KC_AVX2);
            let mut tile_buf = TileBuf8x6([0.0; MR_AVX2 * NR_AVX2]);

            let mut jc = 0usize;
            while jc < m {
                let nc = (m - jc).min(NC_AVX2);
                let mut pc = 0usize;
                while pc < k {
                    let kc = (k - pc).min(KC_AVX2);
                    unsafe {
                        pack_b_6(nc, kc, b.add(pc * ldb + jc), ldb, packed_b);
                    }

                    let mut ic = jc;
                    while ic < m {
                        let mc = (m - ic).min(MC_AVX2);
                        unsafe {
                            pack_a_8(mc, kc, a.add(pc * lda + ic), lda, packed_a);
                        }

                        let on_diag_macro = ic < jc + nc;
                        let jr_limit = if on_diag_macro {
                            (ic + mc - jc).min(nc)
                        } else {
                            nc
                        };

                        let mut jr = 0usize;
                        let mut bp_off = 0usize;
                        while jr < jr_limit {
                            let nr = (nc - jr).min(NR_AVX2);
                            let j_glob = jc + jr;
                            let bp = unsafe { packed_b.add(bp_off) };

                            let mut ir = 0usize;
                            let mut ap_off = 0usize;
                            while ir < mc {
                                let mr = (mc - ir).min(MR_AVX2);
                                let i_glob = ic + ir;

                                if on_diag_macro && i_glob + mr <= j_glob {
                                    ir += MR_AVX2;
                                    ap_off += MR_AVX2 * kc;
                                    continue;
                                }

                                let ap = unsafe { packed_a.add(ap_off) };
                                let c_tile = unsafe { c.add(j_glob * ldc + i_glob) };

                                if !on_diag_macro || i_glob >= j_glob + nr {
                                    if mr == MR_AVX2 && nr == NR_AVX2 {
                                        unsafe {
                                            microkernel_8x6_full(kc, ap, bp, c_tile, ldc);
                                        }
                                    } else {
                                        unsafe {
                                            microkernel_8x6_accum_buf(kc, ap, bp, &mut tile_buf);
                                            for jj in 0..nr {
                                                let dst_col = c_tile.add(jj * ldc);
                                                let src_col = jj * MR_AVX2;
                                                for ii in 0..mr {
                                                    *dst_col.add(ii) += tile_buf.0[src_col + ii];
                                                }
                                            }
                                        }
                                    }
                                } else {
                                    unsafe {
                                        microkernel_8x6_accum_buf(kc, ap, bp, &mut tile_buf);
                                        for jj in 0..nr {
                                            let col_glob = j_glob + jj;
                                            let ii_start = col_glob.saturating_sub(i_glob);
                                            if ii_start < mr {
                                                let dst_col = c_tile.add(jj * ldc);
                                                let src_col = jj * MR_AVX2;
                                                for ii in ii_start..mr {
                                                    *dst_col.add(ii) += tile_buf.0[src_col + ii];
                                                }
                                            }
                                        }
                                    }
                                }

                                ir += MR_AVX2;
                                ap_off += MR_AVX2 * kc;
                            }

                            jr += NR_AVX2;
                            bp_off += NR_AVX2 * kc;
                        }

                        ic += MC_AVX2;
                    }

                    pc += KC_AVX2;
                }
                jc += NC_AVX2;
            }
        });
    }

    // ---- Multi-Threaded Shared-Pack AVX2 Drivers ----

    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_lower_macro_tile_avx2(
        kc: usize,
        m: usize,
        ic0: usize,
        ic1: usize,
        js0: usize,
        js1: usize,
        pa: *const f64,
        pb: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        let mut tb = TileBuf8x6([0.0; MR_AVX2 * NR_AVX2]);
        let is0 = ic0 / MR_AVX2;
        let is1 = ic1.div_ceil(MR_AVX2);

        for js in js0..js1 {
            let jg = js * NR_AVX2;
            let nr_eff = (m - jg).min(NR_AVX2);
            let bp = unsafe { pb.add(js * NR_AVX2 * kc) };

            for is in is0..is1 {
                let ig = is * MR_AVX2;
                let mr_eff = (m - ig).min(MR_AVX2);
                if ig + mr_eff <= jg {
                    continue;
                }
                let ap = unsafe { pa.add(is * MR_AVX2 * kc) };
                let ct = unsafe { c.add(jg * ldc + ig) };

                if ig >= jg + nr_eff && mr_eff == MR_AVX2 && nr_eff == NR_AVX2 {
                    unsafe { microkernel_8x6_full(kc, ap, bp, ct, ldc) };
                } else {
                    unsafe {
                        microkernel_8x6_accum_buf(kc, ap, bp, &mut tb);
                        if ig >= jg + nr_eff {
                            for jj in 0..nr_eff {
                                let dc = ct.add(jj * ldc);
                                let sc = jj * MR_AVX2;
                                for ii in 0..mr_eff {
                                    *dc.add(ii) += tb.0[sc + ii];
                                }
                            }
                        } else {
                            for jj in 0..nr_eff {
                                let ii0 = (jg + jj).saturating_sub(ig);
                                if ii0 < mr_eff {
                                    let dc = ct.add(jj * ldc);
                                    let sc = jj * MR_AVX2;
                                    for ii in ii0..mr_eff {
                                        *dc.add(ii) += tb.0[sc + ii];
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn run_rect_macro_tile_avx2(
        kc: usize,
        m: usize,
        n: usize,
        ic0: usize,
        ic1: usize,
        js0: usize,
        js1: usize,
        pa: *const f64,
        pb: *const f64,
        c: *mut f64,
        ldc: usize,
    ) {
        let mut tb = TileBuf8x6([0.0; MR_AVX2 * NR_AVX2]);
        let is0 = ic0 / MR_AVX2;
        let is1 = ic1.div_ceil(MR_AVX2);

        for js in js0..js1 {
            let jg = js * NR_AVX2;
            let nr_eff = (n - jg).min(NR_AVX2);
            let bp = unsafe { pb.add(js * NR_AVX2 * kc) };

            for is in is0..is1 {
                let ig = is * MR_AVX2;
                let mr_eff = (m - ig).min(MR_AVX2);
                let ap = unsafe { pa.add(is * MR_AVX2 * kc) };
                let ct = unsafe { c.add(jg * ldc + ig) };

                if mr_eff == MR_AVX2 && nr_eff == NR_AVX2 {
                    unsafe { microkernel_8x6_full(kc, ap, bp, ct, ldc) };
                } else {
                    unsafe {
                        microkernel_8x6_accum_buf(kc, ap, bp, &mut tb);
                        for jj in 0..nr_eff {
                            let dc = ct.add(jj * ldc);
                            let sc = jj * MR_AVX2;
                            for ii in 0..mr_eff {
                                *dc.add(ii) += tb.0[sc + ii];
                            }
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_nt_lower_sub_par_avx2(
        m: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
        pool: &DagThreadPool,
    ) {
        let a_s = SyncConstPtr(a);
        let b_s = SyncConstPtr(b);
        let c_s = SyncMutPtr(c);

        if k == 1 || k == 2 {
            let chunk = 16usize;
            let n_chunks = m.div_ceil(chunk);
            pool.parallel_for_nested(n_chunks, |ci| {
                let j0 = ci * chunk;
                let j1 = (j0 + chunk).min(m);
                unsafe {
                    if k == 1 {
                        rank1_lower_range(m, j0, j1, a_s.ptr(), b_s.ptr(), c_s.ptr(), ldc);
                    } else {
                        rank2_lower_range(
                            m,
                            j0,
                            j1,
                            a_s.ptr(),
                            lda,
                            b_s.ptr(),
                            ldb,
                            c_s.ptr(),
                            ldc,
                        );
                    }
                }
            });
            return;
        }

        let nt = pool.num_threads();
        let mut lease = SharedWorkspaceLease::acquire();
        let ws = lease.get_mut();
        let kc_alloc = k.min(KC_AVX2);
        let (mc, nc_slab) = choose_2d_tiles(m, kc_alloc, NR_AVX2, MR_AVX2, true);
        let n_a = m.div_ceil(MR_AVX2);
        let n_b = m.div_ceil(NR_AVX2);
        let slab_strips = (nc_slab / NR_AVX2).max(1);
        let num_jslabs = n_b.div_ceil(slab_strips);

        ws.tiles.clear();
        for jsb in 0..num_jslabs {
            let js0 = jsb * slab_strips;
            let js1 = (js0 + slab_strips).min(n_b);
            let mut ic = ((js0 * NR_AVX2) / MR_AVX2) * MR_AVX2;
            while ic < m {
                let ic1 = (ic + mc).min(m);
                ws.tiles.push((ic, ic1, js0, js1));
                ic = ic1;
            }
        }

        let pa_s = SyncMutPtr(ws.ensure_a(n_a * MR_AVX2 * kc_alloc));
        let pb_s = SyncMutPtr(ws.ensure_b(n_b * NR_AVX2 * kc_alloc));
        let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
        let pack_tasks = nt.max(1);

        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(KC_AVX2);

            pool.parallel_for_nested(pack_tasks, |tid| unsafe {
                let a_s0 = tid * n_a / pack_tasks;
                let a_s1 = (tid + 1) * n_a / pack_tasks;
                if a_s0 < a_s1 {
                    pack_strips_8_avx2(m, a_s0, a_s1, kc, a_s.ptr().add(pc * lda), lda, pa_s.ptr());
                }
                let b_s0 = tid * n_b / pack_tasks;
                let b_s1 = (tid + 1) * n_b / pack_tasks;
                if b_s0 < b_s1 {
                    pack_strips_6_avx2(m, b_s0, b_s1, kc, b_s.ptr().add(pc * ldb), ldb, pb_s.ptr());
                }
            });

            pool.parallel_for_nested(tiles_slice.len(), |ti| {
                let (ic0, ic1, js0, js1) = tiles_slice[ti];
                unsafe {
                    run_lower_macro_tile_avx2(
                        kc,
                        m,
                        ic0,
                        ic1,
                        js0,
                        js1,
                        pa_s.ptr(),
                        pb_s.ptr(),
                        c_s.ptr(),
                        ldc,
                    );
                }
            });

            pc += kc;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn gemm_nt_rect_sub_par_avx2(
        m: usize,
        n: usize,
        k: usize,
        a: *const f64,
        lda: usize,
        b: *const f64,
        ldb: usize,
        c: *mut f64,
        ldc: usize,
        pool: &DagThreadPool,
    ) {
        let a_s = SyncConstPtr(a);
        let b_s = SyncConstPtr(b);
        let c_s = SyncMutPtr(c);

        if k == 1 || k == 2 {
            let chunk = 16usize;
            let n_chunks = n.div_ceil(chunk);
            pool.parallel_for_nested(n_chunks, |ci| {
                let j0 = ci * chunk;
                let j1 = (j0 + chunk).min(n);
                unsafe {
                    if k == 1 {
                        rank1_rect_range(m, j0, j1, a_s.ptr(), b_s.ptr(), c_s.ptr(), ldc);
                    } else {
                        rank2_rect_range(m, j0, j1, a_s.ptr(), lda, b_s.ptr(), ldb, c_s.ptr(), ldc);
                    }
                }
            });
            return;
        }

        let nt = pool.num_threads();
        let mut lease = SharedWorkspaceLease::acquire();
        let ws = lease.get_mut();
        let kc_alloc = k.min(KC_AVX2);
        let (mc, nc_slab) = choose_2d_tiles(m.max(n), kc_alloc, NR_AVX2, MR_AVX2, true);
        let n_a = m.div_ceil(MR_AVX2);
        let n_b = n.div_ceil(NR_AVX2);
        let slab_strips = (nc_slab / NR_AVX2).max(1);
        let num_jslabs = n_b.div_ceil(slab_strips);

        ws.tiles.clear();
        for jsb in 0..num_jslabs {
            let js0 = jsb * slab_strips;
            let js1 = (js0 + slab_strips).min(n_b);
            let mut ic = 0usize;
            while ic < m {
                let ic1 = (ic + mc).min(m);
                ws.tiles.push((ic, ic1, js0, js1));
                ic = ic1;
            }
        }

        let pa_s = SyncMutPtr(ws.ensure_a(n_a * MR_AVX2 * kc_alloc));
        let pb_s = SyncMutPtr(ws.ensure_b(n_b * NR_AVX2 * kc_alloc));
        let tiles_slice: &[(usize, usize, usize, usize)] = &ws.tiles;
        let pack_tasks = nt.max(1);

        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(KC_AVX2);

            pool.parallel_for_nested(pack_tasks, |tid| unsafe {
                let a_s0 = tid * n_a / pack_tasks;
                let a_s1 = (tid + 1) * n_a / pack_tasks;
                if a_s0 < a_s1 {
                    pack_strips_8_avx2(m, a_s0, a_s1, kc, a_s.ptr().add(pc * lda), lda, pa_s.ptr());
                }
                let b_s0 = tid * n_b / pack_tasks;
                let b_s1 = (tid + 1) * n_b / pack_tasks;
                if b_s0 < b_s1 {
                    pack_strips_6_avx2(n, b_s0, b_s1, kc, b_s.ptr().add(pc * ldb), ldb, pb_s.ptr());
                }
            });

            pool.parallel_for_nested(tiles_slice.len(), |ti| {
                let (ic0, ic1, js0, js1) = tiles_slice[ti];
                unsafe {
                    run_rect_macro_tile_avx2(
                        kc,
                        m,
                        n,
                        ic0,
                        ic1,
                        js0,
                        js1,
                        pa_s.ptr(),
                        pb_s.ptr(),
                        c_s.ptr(),
                        ldc,
                    );
                }
            });

            pc += kc;
        }
    }
}

// ============================================================================
// Portable Scalar Fallback (4x4 Register-Blocked + Cache-Blocked + Parallel)
// ============================================================================

#[inline]
unsafe fn microkernel_4x4_scalar(
    kc: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
) {
    unsafe {
        let mut c00 = *c;
        let mut c10 = *c.add(1);
        let mut c20 = *c.add(2);
        let mut c30 = *c.add(3);

        let mut c01 = *c.add(ldc);
        let mut c11 = *c.add(ldc + 1);
        let mut c21 = *c.add(ldc + 2);
        let mut c31 = *c.add(ldc + 3);

        let mut c02 = *c.add(2 * ldc);
        let mut c12 = *c.add(2 * ldc + 1);
        let mut c22 = *c.add(2 * ldc + 2);
        let mut c32 = *c.add(2 * ldc + 3);

        let mut c03 = *c.add(3 * ldc);
        let mut c13 = *c.add(3 * ldc + 1);
        let mut c23 = *c.add(3 * ldc + 2);
        let mut c33 = *c.add(3 * ldc + 3);

        for p in 0..kc {
            let ap = a.add(p * lda);
            let bp = b.add(p * ldb);

            let a0 = *ap;
            let a1 = *ap.add(1);
            let a2 = *ap.add(2);
            let a3 = *ap.add(3);

            let b0 = *bp;
            c00 -= a0 * b0;
            c10 -= a1 * b0;
            c20 -= a2 * b0;
            c30 -= a3 * b0;

            let b1 = *bp.add(1);
            c01 -= a0 * b1;
            c11 -= a1 * b1;
            c21 -= a2 * b1;
            c31 -= a3 * b1;

            let b2 = *bp.add(2);
            c02 -= a0 * b2;
            c12 -= a1 * b2;
            c22 -= a2 * b2;
            c32 -= a3 * b2;

            let b3 = *bp.add(3);
            c03 -= a0 * b3;
            c13 -= a1 * b3;
            c23 -= a2 * b3;
            c33 -= a3 * b3;
        }

        *c = c00;
        *c.add(1) = c10;
        *c.add(2) = c20;
        *c.add(3) = c30;

        *c.add(ldc) = c01;
        *c.add(ldc + 1) = c11;
        *c.add(ldc + 2) = c21;
        *c.add(ldc + 3) = c31;

        *c.add(2 * ldc) = c02;
        *c.add(2 * ldc + 1) = c12;
        *c.add(2 * ldc + 2) = c22;
        *c.add(2 * ldc + 3) = c32;

        *c.add(3 * ldc) = c03;
        *c.add(3 * ldc + 1) = c13;
        *c.add(3 * ldc + 2) = c23;
        *c.add(3 * ldc + 3) = c33;
    }
}

unsafe fn gemm_nt_rect_sub_scalar(
    m: usize,
    n: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
) {
    let mut jc = 0usize;
    while jc < n {
        let nc = (n - jc).min(NC_SCALAR);
        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(KC_SCALAR);
            let mut ic = 0usize;
            while ic < m {
                let mc = (m - ic).min(MC_SCALAR);

                let mut jr = 0usize;
                while jr < nc {
                    let nr = (nc - jr).min(NR_SCALAR);
                    let j_glob = jc + jr;

                    let mut ir = 0usize;
                    while ir < mc {
                        let mr = (mc - ir).min(MR_SCALAR);
                        let i_glob = ic + ir;

                        unsafe {
                            let a_tile = a.add(pc * lda + i_glob);
                            let b_tile = b.add(pc * ldb + j_glob);
                            let c_tile = c.add(j_glob * ldc + i_glob);

                            if mr == MR_SCALAR && nr == NR_SCALAR {
                                microkernel_4x4_scalar(kc, a_tile, lda, b_tile, ldb, c_tile, ldc);
                            } else {
                                for jj in 0..nr {
                                    let dst_col = c_tile.add(jj * ldc);
                                    for p in 0..kc {
                                        let bjp = *b_tile.add(p * ldb + jj);
                                        let ap = a_tile.add(p * lda);
                                        for ii in 0..mr {
                                            *dst_col.add(ii) -= *ap.add(ii) * bjp;
                                        }
                                    }
                                }
                            }
                        }

                        ir += MR_SCALAR;
                    }
                    jr += NR_SCALAR;
                }

                ic += MC_SCALAR;
            }
            pc += KC_SCALAR;
        }
        jc += NC_SCALAR;
    }
}

unsafe fn gemm_nt_lower_sub_scalar(
    m: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
) {
    let mut jc = 0usize;
    while jc < m {
        let nc = (m - jc).min(NC_SCALAR);
        let mut pc = 0usize;
        while pc < k {
            let kc = (k - pc).min(KC_SCALAR);
            let mut ic = jc;
            while ic < m {
                let mc = (m - ic).min(MC_SCALAR);
                let on_diag_macro = ic < jc + nc;

                let mut jr = 0usize;
                while jr < nc {
                    let nr = (nc - jr).min(NR_SCALAR);
                    let j_glob = jc + jr;

                    let mut ir = 0usize;
                    while ir < mc {
                        let mr = (mc - ir).min(MR_SCALAR);
                        let i_glob = ic + ir;

                        if on_diag_macro && i_glob + mr <= j_glob {
                            ir += MR_SCALAR;
                            continue;
                        }

                        unsafe {
                            let a_tile = a.add(pc * lda + i_glob);
                            let b_tile = b.add(pc * ldb + j_glob);
                            let c_tile = c.add(j_glob * ldc + i_glob);

                            if !on_diag_macro || i_glob >= j_glob + nr {
                                if mr == MR_SCALAR && nr == NR_SCALAR {
                                    microkernel_4x4_scalar(
                                        kc, a_tile, lda, b_tile, ldb, c_tile, ldc,
                                    );
                                } else {
                                    for jj in 0..nr {
                                        let dst_col = c_tile.add(jj * ldc);
                                        for p in 0..kc {
                                            let bjp = *b_tile.add(p * ldb + jj);
                                            let ap = a_tile.add(p * lda);
                                            for ii in 0..mr {
                                                *dst_col.add(ii) -= *ap.add(ii) * bjp;
                                            }
                                        }
                                    }
                                }
                            } else {
                                for jj in 0..nr {
                                    let col_glob = j_glob + jj;
                                    let ii_start = col_glob.saturating_sub(i_glob);
                                    if ii_start < mr {
                                        let dst_col = c_tile.add(jj * ldc);
                                        for p in 0..kc {
                                            let bjp = *b_tile.add(p * ldb + jj);
                                            let ap = a_tile.add(p * lda);
                                            for ii in ii_start..mr {
                                                *dst_col.add(ii) -= *ap.add(ii) * bjp;
                                            }
                                        }
                                    }
                                }
                            }
                        }

                        ir += MR_SCALAR;
                    }
                    jr += NR_SCALAR;
                }

                ic += MC_SCALAR;
            }
            pc += KC_SCALAR;
        }
        jc += NC_SCALAR;
    }
}

unsafe fn gemm_nt_lower_sub_par_scalar(
    m: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
    pool: &DagThreadPool,
) {
    let tile = 64usize;
    let mut tiles = Vec::new();
    let mut j0 = 0usize;
    while j0 < m {
        let j1 = (j0 + tile).min(m);
        let mut i0 = j0;
        while i0 < m {
            let i1 = (i0 + tile).min(m);
            tiles.push((i0, i1, j0, j1));
            i0 = i1;
        }
        j0 = j1;
    }
    let a_s = SyncConstPtr(a);
    let b_s = SyncConstPtr(b);
    let c_s = SyncMutPtr(c);
    pool.parallel_for_nested(tiles.len(), |ti| {
        let (i0, i1, j0, j1) = tiles[ti];
        unsafe {
            if i0 >= j1 {
                gemm_nt_rect_sub_scalar(
                    i1 - i0,
                    j1 - j0,
                    k,
                    a_s.ptr().add(i0),
                    lda,
                    b_s.ptr().add(j0),
                    ldb,
                    c_s.ptr().add(j0 * ldc + i0),
                    ldc,
                );
            } else {
                // Diagonal square [j0..j1) x [j0..j1), since i0 == j0 and i1 == j1 here.
                gemm_nt_lower_sub_scalar(
                    j1 - j0,
                    k,
                    a_s.ptr().add(j0),
                    lda,
                    b_s.ptr().add(j0),
                    ldb,
                    c_s.ptr().add(j0 * ldc + j0),
                    ldc,
                );
            }
        }
    });
}

unsafe fn gemm_nt_rect_sub_par_scalar(
    m: usize,
    n: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
    pool: &DagThreadPool,
) {
    let tile = 64usize;
    let mut tiles = Vec::new();
    let mut j0 = 0usize;
    while j0 < n {
        let j1 = (j0 + tile).min(n);
        let mut i0 = 0usize;
        while i0 < m {
            let i1 = (i0 + tile).min(m);
            tiles.push((i0, i1, j0, j1));
            i0 = i1;
        }
        j0 = j1;
    }
    let a_s = SyncConstPtr(a);
    let b_s = SyncConstPtr(b);
    let c_s = SyncMutPtr(c);
    pool.parallel_for_nested(tiles.len(), |ti| {
        let (i0, i1, j0, j1) = tiles[ti];
        unsafe {
            gemm_nt_rect_sub_scalar(
                i1 - i0,
                j1 - j0,
                k,
                a_s.ptr().add(i0),
                lda,
                b_s.ptr().add(j0),
                ldb,
                c_s.ptr().add(j0 * ldc + i0),
                ldc,
            );
        }
    });
}

// ============================================================================
// B06 SIMD Panel Micro-Ops (Runtime-Dispatched, Pure AVX-512F + AVX2 + Scalar)
// ============================================================================

/// Returns `(best_idx, max_abs)` maximizing `|slice[i]|` over `0..slice.len()`.
///
/// Exact semantics shared bit-for-bit across AVX-512, AVX2, and Scalar:
/// - Empty slice returns `(0, 0.0)`.
/// - `NaN` entries are ignored; if all entries are `NaN`, returns `(0, 0.0)`.
/// - Exact ties select the smallest index (strictly-greater update).
/// - `+/-inf` beats any finite value (first `+/-inf` wins).
#[inline]
pub fn simd_argmax_abs(slice: &[f64]) -> (usize, f64) {
    simd_argmax_abs_with_level(active_simd_level(), slice)
}

/// Level-explicit [`simd_argmax_abs`].
#[inline]
pub fn simd_argmax_abs_with_level(level: SimdLevel, slice: &[f64]) -> (usize, f64) {
    let level = clamp_simd_level(level);
    if slice.is_empty() {
        return (0, 0.0);
    }
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { panel_avx512::argmax_abs(slice) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { panel_avx2::argmax_abs(slice) },
        _ => panel_scalar::argmax_abs(slice),
    }
}

/// Returns `max_i |slice[i]|` over `0..slice.len()`, ignoring `NaN` (returns `0.0` if empty or all `NaN`).
#[inline]
pub fn simd_max_abs(slice: &[f64]) -> f64 {
    simd_max_abs_with_level(active_simd_level(), slice)
}

/// Level-explicit [`simd_max_abs`].
#[inline]
pub fn simd_max_abs_with_level(level: SimdLevel, slice: &[f64]) -> f64 {
    let level = clamp_simd_level(level);
    if slice.is_empty() {
        return 0.0;
    }
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { panel_avx512::max_abs(slice) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { panel_avx2::max_abs(slice) },
        _ => panel_scalar::max_abs(slice),
    }
}

/// Maximum absolute value in `col[k..ld]` excluding `excl`.
#[inline]
pub fn simd_max_abs_excluding(
    level: SimdLevel,
    col: &[f64],
    k: usize,
    ld: usize,
    excl: usize,
) -> f64 {
    let level = clamp_simd_level(level);
    let m1 = simd_max_abs_with_level(level, &col[k..excl]);
    let m2 = if excl + 1 < ld {
        simd_max_abs_with_level(level, &col[(excl + 1)..ld])
    } else {
        0.0
    };
    if m2 > m1 { m2 } else { m1 }
}

/// Maximum absolute value in `col[k..ld]` excluding `excl1` and `excl2`.
#[inline]
pub fn simd_max_abs_excluding_two(
    level: SimdLevel,
    col: &[f64],
    k: usize,
    ld: usize,
    excl1: usize,
    excl2: usize,
) -> f64 {
    let level = clamp_simd_level(level);
    let (lo, hi) = if excl1 < excl2 {
        (excl1, excl2)
    } else {
        (excl2, excl1)
    };
    let mut m = simd_max_abs_with_level(level, &col[k..lo]);
    if lo + 1 < hi {
        let m2 = simd_max_abs_with_level(level, &col[(lo + 1)..hi]);
        if m2 > m {
            m = m2;
        }
    }
    if hi + 1 < ld {
        let m3 = simd_max_abs_with_level(level, &col[(hi + 1)..ld]);
        if m3 > m {
            m = m3;
        }
    }
    m
}

/// Finds index `r` in `k..active_end` (`r != excl`) maximizing finite `|col[r]|`,
/// returning `Some((r, max_val))`.
#[inline]
pub fn simd_argmax_in_range_excl(
    level: SimdLevel,
    col: &[f64],
    k: usize,
    active_end: usize,
    excl: usize,
) -> Option<(usize, f64)> {
    let level = clamp_simd_level(level);
    let mut best: Option<(usize, f64)> = None;

    if k < excl {
        let left = &col[k..excl];
        let (idx, val) = simd_argmax_abs_with_level(level, left);
        if val.is_finite() && (val > 0.0 || left[idx].is_finite()) {
            best = Some((k + idx, val));
        } else if !val.is_finite() {
            for (offset, &x) in left.iter().enumerate() {
                let v = x.abs();
                if v.is_finite() && best.is_none_or(|(_, bv)| v > bv) {
                    best = Some((k + offset, v));
                }
            }
        }
    }

    let right_start = excl + 1;
    if right_start < active_end {
        let right = &col[right_start..active_end];
        let (idx, val) = simd_argmax_abs_with_level(level, right);
        if val.is_finite() && (val > 0.0 || right[idx].is_finite()) {
            if best.is_none_or(|(_, bv)| val > bv) {
                best = Some((right_start + idx, val));
            }
        } else if !val.is_finite() {
            for (offset, &x) in right.iter().enumerate() {
                let v = x.abs();
                if v.is_finite() && best.is_none_or(|(_, bv)| v > bv) {
                    best = Some((right_start + offset, v));
                }
            }
        }
    }

    best
}

/// Fused 1x1 panel write in a single memory pass:
/// `dst_w[i] = src[i]` and `dst_l[i] = src[i] * alpha`.
#[inline]
pub fn simd_scale_and_copy(src: &[f64], alpha: f64, dst_l: &mut [f64], dst_w: &mut [f64]) {
    simd_scale_and_copy_with_level(active_simd_level(), src, alpha, dst_l, dst_w);
}

/// Level-explicit [`simd_scale_and_copy`].
#[inline]
pub fn simd_scale_and_copy_with_level(
    level: SimdLevel,
    src: &[f64],
    alpha: f64,
    dst_l: &mut [f64],
    dst_w: &mut [f64],
) {
    let level = clamp_simd_level(level);
    let n = src.len();
    assert_eq!(dst_l.len(), n, "dst_l.len() != src.len()");
    assert_eq!(dst_w.len(), n, "dst_w.len() != src.len()");
    if n == 0 {
        return;
    }
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { panel_avx512::scale_and_copy(src, alpha, dst_l, dst_w) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { panel_avx2::scale_and_copy(src, alpha, dst_l, dst_w) },
        _ => panel_scalar::scale_and_copy(src, alpha, dst_l, dst_w),
    }
}

/// Fused 2x2 panel transformation in a single pass:
/// `w0[i] = c0[i]`, `w1[i] = c1[i]`,
/// `c0[i] = inv_d11 * v0 + inv_d21 * v1`, `c1[i] = inv_d21 * v0 + inv_d22 * v1`.
#[inline]
pub fn simd_apply_2x2_panel(
    c0: &mut [f64],
    c1: &mut [f64],
    inv_d11: f64,
    inv_d21: f64,
    inv_d22: f64,
    w0: &mut [f64],
    w1: &mut [f64],
) {
    simd_apply_2x2_panel_with_level(
        active_simd_level(),
        c0,
        c1,
        inv_d11,
        inv_d21,
        inv_d22,
        w0,
        w1,
    );
}

/// Level-explicit [`simd_apply_2x2_panel`].
#[inline]
pub fn simd_apply_2x2_panel_with_level(
    level: SimdLevel,
    c0: &mut [f64],
    c1: &mut [f64],
    inv_d11: f64,
    inv_d21: f64,
    inv_d22: f64,
    w0: &mut [f64],
    w1: &mut [f64],
) {
    let level = clamp_simd_level(level);
    let n = c0.len();
    assert_eq!(c1.len(), n, "c1.len() != c0.len()");
    assert_eq!(w0.len(), n, "w0.len() != c0.len()");
    assert_eq!(w1.len(), n, "w1.len() != c0.len()");
    if n == 0 {
        return;
    }
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            panel_avx512::apply_2x2_panel(c0, c1, inv_d11, inv_d21, inv_d22, w0, w1);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            panel_avx2::apply_2x2_panel(c0, c1, inv_d11, inv_d21, inv_d22, w0, w1);
        },
        _ => panel_scalar::apply_2x2_panel(c0, c1, inv_d11, inv_d21, inv_d22, w0, w1),
    }
}

/// Out-of-place scale-invariant 2x2 panel write matching `dense_ldlt::commit_2x2_kr`.
#[inline]
pub fn simd_apply_2x2_panel_scaled(
    src0: &[f64],
    src1: &[f64],
    inv_s: f64,
    d_s11: f64,
    d_s21: f64,
    d_s22: f64,
    dst_l0: &mut [f64],
    dst_l1: &mut [f64],
    dst_w0: &mut [f64],
    dst_w1: &mut [f64],
) {
    simd_apply_2x2_panel_scaled_with_level(
        active_simd_level(),
        src0,
        src1,
        inv_s,
        d_s11,
        d_s21,
        d_s22,
        dst_l0,
        dst_l1,
        dst_w0,
        dst_w1,
    );
}

/// Level-explicit [`simd_apply_2x2_panel_scaled`].
#[inline]
pub fn simd_apply_2x2_panel_scaled_with_level(
    level: SimdLevel,
    src0: &[f64],
    src1: &[f64],
    inv_s: f64,
    d_s11: f64,
    d_s21: f64,
    d_s22: f64,
    dst_l0: &mut [f64],
    dst_l1: &mut [f64],
    dst_w0: &mut [f64],
    dst_w1: &mut [f64],
) {
    let level = clamp_simd_level(level);
    let n = src0.len();
    assert_eq!(src1.len(), n);
    assert_eq!(dst_l0.len(), n);
    assert_eq!(dst_l1.len(), n);
    assert_eq!(dst_w0.len(), n);
    assert_eq!(dst_w1.len(), n);
    if n == 0 {
        return;
    }
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            panel_avx512::apply_2x2_panel_scaled(
                src0, src1, inv_s, d_s11, d_s21, d_s22, dst_l0, dst_l1, dst_w0, dst_w1,
            );
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            panel_avx2::apply_2x2_panel_scaled(
                src0, src1, inv_s, d_s11, d_s21, d_s22, dst_l0, dst_l1, dst_w0, dst_w1,
            );
        },
        _ => panel_scalar::apply_2x2_panel_scaled(
            src0, src1, inv_s, d_s11, d_s21, d_s22, dst_l0, dst_l1, dst_w0, dst_w1,
        ),
    }
}

/// Vectorized panel GEMV:
/// `col[i] -= sum_{j=0}^{k-1} l_panel[j * ld + i] * w_row[j]` for `i in 0..col.len()`.
#[inline]
pub fn simd_left_looking_update(
    col: &mut [f64],
    l_panel: &[f64],
    w_row: &[f64],
    ld: usize,
    k: usize,
) {
    simd_left_looking_update_with_level(active_simd_level(), col, l_panel, w_row, ld, k);
}

/// Level-explicit [`simd_left_looking_update`].
#[inline]
pub fn simd_left_looking_update_with_level(
    level: SimdLevel,
    col: &mut [f64],
    l_panel: &[f64],
    w_row: &[f64],
    ld: usize,
    k: usize,
) {
    let level = clamp_simd_level(level);
    let m = col.len();
    if m == 0 || k == 0 {
        return;
    }
    assert!(ld >= m, "ld ({ld}) < col.len() ({m})");
    assert!(w_row.len() >= k, "w_row.len() ({}) < k ({k})", w_row.len());
    let req_l = (k - 1)
        .checked_mul(ld)
        .and_then(|v| v.checked_add(m))
        .expect("l_panel stride overflow");
    assert!(
        l_panel.len() >= req_l,
        "l_panel.len() ({}) < required ({req_l})",
        l_panel.len()
    );

    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            panel_avx512::left_looking_update(col, l_panel, w_row, ld, k);
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            panel_avx2::left_looking_update(col, l_panel, w_row, ld, k);
        },
        _ => panel_scalar::left_looking_update(col, l_panel, w_row, ld, k),
    }
}

/// Convenience wrapper for `dense_ldlt::compute_updated_col`: gathers strided `w_buf[j * ld + c_row]`
/// into a stack buffer (zero heap allocation) and runs [`simd_left_looking_update_with_level`].
#[inline]
pub fn simd_left_looking_update_strided_w(
    level: SimdLevel,
    col: &mut [f64],
    l_panel: &[f64],
    w_buf: &[f64],
    ld: usize,
    k: usize,
    c_row: usize,
) {
    let level = clamp_simd_level(level);
    if col.is_empty() || k == 0 {
        return;
    }
    const CHUNK: usize = 68;
    let mut w_tmp = [0.0f64; CHUNK];
    let mut j0 = 0usize;
    while j0 < k {
        let len = (k - j0).min(CHUNK);
        for t in 0..len {
            w_tmp[t] = w_buf[(j0 + t) * ld + c_row];
        }
        simd_left_looking_update_with_level(
            level,
            col,
            &l_panel[j0 * ld..],
            &w_tmp[..len],
            ld,
            len,
        );
        j0 += len;
    }
}

/// Vectorized `dst[i] -= alpha * src[i]`.
#[inline]
pub fn simd_axpy_sub(dst: &mut [f64], src: &[f64], alpha: f64) {
    simd_axpy_sub_with_level(active_simd_level(), dst, src, alpha);
}

/// Level-explicit [`simd_axpy_sub`].
#[inline]
pub fn simd_axpy_sub_with_level(level: SimdLevel, dst: &mut [f64], src: &[f64], alpha: f64) {
    let level = clamp_simd_level(level);
    assert_eq!(dst.len(), src.len());
    if dst.is_empty() || alpha == 0.0 {
        return;
    }
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { panel_avx512::axpy_sub(dst, src, alpha) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { panel_avx2::axpy_sub(dst, src, alpha) },
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe {
            super::gemm_neon::axpy::<true>(dst.as_mut_ptr(), src.as_ptr(), dst.len(), alpha)
        },
        _ => panel_scalar::axpy_sub(dst, src, alpha),
    }
}

/// Vectorized contiguous slice swap (`a[i] <-> b[i]`), used for `swap_sym_lower` column tails.
#[inline]
pub fn simd_swap_slices(a: &mut [f64], b: &mut [f64]) {
    simd_swap_slices_with_level(active_simd_level(), a, b);
}

/// Level-explicit [`simd_swap_slices`].
#[inline]
pub fn simd_swap_slices_with_level(level: SimdLevel, a: &mut [f64], b: &mut [f64]) {
    let level = clamp_simd_level(level);
    assert_eq!(a.len(), b.len());
    if a.is_empty() {
        return;
    }
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { panel_avx512::swap_slices(a, b) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { panel_avx2::swap_slices(a, b) },
        _ => panel_scalar::swap_slices(a, b),
    }
}

/// SIMD-accelerated symmetric lower-triangle row/column swap matching `dense_ldlt::swap_sym_lower`.
#[inline]
pub fn simd_swap_sym_lower(level: SimdLevel, front: &mut [f64], ld: usize, i: usize, j: usize) {
    let level = clamp_simd_level(level);
    if i == j {
        return;
    }
    let (a, b) = if i < j { (i, j) } else { (j, i) };
    assert!(
        a < ld && b < ld,
        "simd_swap_sym_lower index out of bounds: a={a}, b={b}, ld={ld}"
    );
    let min_len = ld.checked_mul(ld).expect("ld overflow");
    assert!(
        front.len() >= min_len,
        "simd_swap_sym_lower front.len() ({}) < ld*ld ({min_len})",
        front.len()
    );

    let ptr = front.as_mut_ptr();
    unsafe {
        let mut c = 0usize;
        while c + 4 <= a {
            let b0 = c * ld;
            let b1 = (c + 1) * ld;
            let b2 = (c + 2) * ld;
            let b3 = (c + 3) * ld;
            std::ptr::swap(ptr.add(b0 + a), ptr.add(b0 + b));
            std::ptr::swap(ptr.add(b1 + a), ptr.add(b1 + b));
            std::ptr::swap(ptr.add(b2 + a), ptr.add(b2 + b));
            std::ptr::swap(ptr.add(b3 + a), ptr.add(b3 + b));
            c += 4;
        }
        while c < a {
            let base = c * ld;
            std::ptr::swap(ptr.add(base + a), ptr.add(base + b));
            c += 1;
        }
    }

    front.swap(a * ld + a, b * ld + b);

    let col_a = a * ld;
    unsafe {
        let mut k = a + 1;
        while k + 4 <= b {
            std::ptr::swap(ptr.add(col_a + k), ptr.add(k * ld + b));
            std::ptr::swap(ptr.add(col_a + k + 1), ptr.add((k + 1) * ld + b));
            std::ptr::swap(ptr.add(col_a + k + 2), ptr.add((k + 2) * ld + b));
            std::ptr::swap(ptr.add(col_a + k + 3), ptr.add((k + 3) * ld + b));
            k += 4;
        }
        while k < b {
            std::ptr::swap(ptr.add(col_a + k), ptr.add(k * ld + b));
            k += 1;
        }
    }

    let tail_start = b + 1;
    if tail_start < ld {
        let (left, right) = front.split_at_mut(b * ld);
        let col_a_tail = &mut left[col_a + tail_start..col_a + ld];
        let col_b_tail = &mut right[tail_start..ld];
        simd_swap_slices_with_level(level, col_a_tail, col_b_tail);
    }
}

/// Vectorized APTP 1x1 a-posteriori bound check: returns `true` iff every `x * inv_d` is finite
/// and has `|x * inv_d| <= max_l`.
#[inline]
pub fn simd_check_1x1_bound(level: SimdLevel, slice: &[f64], inv_d: f64, max_l: f64) -> bool {
    let level = clamp_simd_level(level);
    if slice.is_empty() {
        return true;
    }
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe { panel_avx512::check_1x1_bound(slice, inv_d, max_l) },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe { panel_avx2::check_1x1_bound(slice, inv_d, max_l) },
        _ => panel_scalar::check_1x1_bound(slice, inv_d, max_l),
    }
}

/// Vectorized APTP 2x2 a-posteriori bound check over `col_p`, `col_q`.
#[inline]
pub fn simd_check_2x2_bound(
    level: SimdLevel,
    col_p: &[f64],
    col_q: &[f64],
    inv_s: f64,
    d_s11: f64,
    d_s21: f64,
    d_s22: f64,
    max_l: f64,
) -> bool {
    let level = clamp_simd_level(level);
    assert_eq!(col_p.len(), col_q.len());
    if col_p.is_empty() {
        return true;
    }
    match level {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 => unsafe {
            panel_avx512::check_2x2_bound(col_p, col_q, inv_s, d_s11, d_s21, d_s22, max_l)
        },
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 => unsafe {
            panel_avx2::check_2x2_bound(col_p, col_q, inv_s, d_s11, d_s21, d_s22, max_l)
        },
        _ => panel_scalar::check_2x2_bound(col_p, col_q, inv_s, d_s11, d_s21, d_s22, max_l),
    }
}

// ---- B06 Scalar Panel Backend ----

mod panel_scalar {
    #[inline]
    pub fn argmax_abs(slice: &[f64]) -> (usize, f64) {
        let mut best_idx = 0usize;
        let mut best_val = -1.0f64;
        for (i, &x) in slice.iter().enumerate() {
            let v = x.abs();
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        if best_val < 0.0 {
            (0, 0.0)
        } else {
            (best_idx, best_val)
        }
    }

    #[inline]
    pub fn max_abs(slice: &[f64]) -> f64 {
        let mut m = 0.0f64;
        for &x in slice {
            let v = x.abs();
            if v > m {
                m = v;
            }
        }
        m
    }

    #[inline]
    pub fn scale_and_copy(src: &[f64], alpha: f64, dst_l: &mut [f64], dst_w: &mut [f64]) {
        for i in 0..src.len() {
            let v = src[i];
            dst_w[i] = v;
            dst_l[i] = v * alpha;
        }
    }

    #[inline]
    pub fn apply_2x2_panel(
        c0: &mut [f64],
        c1: &mut [f64],
        inv_d11: f64,
        inv_d21: f64,
        inv_d22: f64,
        w0: &mut [f64],
        w1: &mut [f64],
    ) {
        for i in 0..c0.len() {
            let v0 = c0[i];
            let v1 = c1[i];
            w0[i] = v0;
            w1[i] = v1;
            c0[i] = inv_d11 * v0 + inv_d21 * v1;
            c1[i] = inv_d21 * v0 + inv_d22 * v1;
        }
    }

    #[inline]
    pub fn apply_2x2_panel_scaled(
        src0: &[f64],
        src1: &[f64],
        inv_s: f64,
        d_s11: f64,
        d_s21: f64,
        d_s22: f64,
        dst_l0: &mut [f64],
        dst_l1: &mut [f64],
        dst_w0: &mut [f64],
        dst_w1: &mut [f64],
    ) {
        for i in 0..src0.len() {
            let v1 = src0[i];
            let v2 = src1[i];
            dst_w0[i] = v1;
            dst_w1[i] = v2;
            let sw1 = v1 * inv_s;
            let sw2 = v2 * inv_s;
            dst_l0[i] = d_s22 * sw1 - d_s21 * sw2;
            dst_l1[i] = -d_s21 * sw1 + d_s11 * sw2;
        }
    }

    #[inline]
    pub fn left_looking_update(
        col: &mut [f64],
        l_panel: &[f64],
        w_row: &[f64],
        ld: usize,
        k: usize,
    ) {
        let m = col.len();
        for j in 0..k {
            let w = w_row[j];
            if w != 0.0 {
                let l_col = &l_panel[j * ld..j * ld + m];
                axpy_sub(col, l_col, w);
            }
        }
    }

    #[inline]
    pub fn axpy_sub(dst: &mut [f64], src: &[f64], alpha: f64) {
        let mut dc = dst.chunks_exact_mut(4);
        let mut sc = src.chunks_exact(4);
        for (d, s) in dc.by_ref().zip(sc.by_ref()) {
            d[0] -= alpha * s[0];
            d[1] -= alpha * s[1];
            d[2] -= alpha * s[2];
            d[3] -= alpha * s[3];
        }
        for (d, &s) in dc.into_remainder().iter_mut().zip(sc.remainder().iter()) {
            *d -= alpha * s;
        }
    }

    #[inline]
    pub fn swap_slices(a: &mut [f64], b: &mut [f64]) {
        a.swap_with_slice(b);
    }

    #[inline]
    pub fn check_1x1_bound(slice: &[f64], inv_d: f64, max_l: f64) -> bool {
        slice.iter().all(|&x| {
            let v = x * inv_d;
            v.is_finite() && v.abs() <= max_l
        })
    }

    #[inline]
    pub fn check_2x2_bound(
        col_p: &[f64],
        col_q: &[f64],
        inv_s: f64,
        d_s11: f64,
        d_s21: f64,
        d_s22: f64,
        max_l: f64,
    ) -> bool {
        for i in 0..col_p.len() {
            let sw1 = col_p[i] * inv_s;
            let sw2 = col_q[i] * inv_s;
            let l1 = d_s22 * sw1 - d_s21 * sw2;
            let l2 = -d_s21 * sw1 + d_s11 * sw2;
            if !l1.is_finite() || !l2.is_finite() || l1.abs() > max_l || l2.abs() > max_l {
                return false;
            }
        }
        true
    }
}

// ---- B06 AVX-512F Panel Backend (Pure `avx512f,fma`, ZERO `avx512dq`!) ----

#[cfg(target_arch = "x86_64")]
mod panel_avx512 {
    use std::arch::x86_64::*;

    /// 64-bit sign-clear mask (`0x7FFF_FFFF_FFFF_FFFF`) as `i64` for pure AVX-512F `vpandq`.
    const ABS_MASK_I64: i64 = 0x7FFF_FFFF_FFFF_FFFFu64 as i64;

    /// Pure AVX-512F `abs(v)` via integer `vpandq` (avoids AVX-512DQ `vandpd`).
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn abs_pd_512(v: __m512d, abs_mask_i: __m512i) -> __m512d {
        _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(v), abs_mask_i))
    }

    /// Pure AVX-512F horizontal maximum over 8 non-NaN `f64` lanes (zero AVX-512DQ).
    #[target_feature(enable = "avx512f,fma")]
    #[inline]
    unsafe fn reduce_max_pd_512(v: __m512d) -> f64 {
        // Shuffle upper 256-bit half down into lanes 0..3 using pure AVX-512F vshuff64x2.
        let hi256 = _mm512_shuffle_f64x2::<0xEE>(v, v);
        let m4 = _mm512_max_pd(v, hi256);
        let lo256 = _mm512_castpd512_pd256(m4);
        let hi128 = _mm256_extractf128_pd::<1>(lo256);
        let lo128 = _mm256_castpd256_pd128(lo256);
        let m2 = _mm_max_pd(lo128, hi128);
        let shuf = _mm_unpackhi_pd(m2, m2);
        let m1 = _mm_max_sd(m2, shuf);
        _mm_cvtsd_f64(m1)
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn argmax_abs(slice: &[f64]) -> (usize, f64) {
        let len = slice.len();
        let ptr = slice.as_ptr();
        let abs_mask_i = _mm512_set1_epi64(ABS_MASK_I64);

        if len <= 128 {
            let max_val = unsafe { max_abs(slice) };
            let target = _mm512_set1_pd(max_val);
            let mut i = 0usize;
            while i + 32 <= len {
                let a0 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i)), abs_mask_i) };
                let a1 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i + 8)), abs_mask_i) };
                let a2 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i + 16)), abs_mask_i) };
                let a3 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i + 24)), abs_mask_i) };
                let e0 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a0, target);
                let e1 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a1, target);
                let e2 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a2, target);
                let e3 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a3, target);
                let combined: u32 =
                    (e0 as u32) | ((e1 as u32) << 8) | ((e2 as u32) << 16) | ((e3 as u32) << 24);
                if combined != 0 {
                    return (i + combined.trailing_zeros() as usize, max_val);
                }
                i += 32;
            }
            while i + 8 <= len {
                let a0 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i)), abs_mask_i) };
                let e0 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(a0, target);
                if e0 != 0 {
                    return (i + e0.trailing_zeros() as usize, max_val);
                }
                i += 8;
            }
            while i < len {
                if unsafe { (*ptr.add(i)).abs() } == max_val {
                    return (i, max_val);
                }
                i += 1;
            }
            return (0, 0.0);
        }

        let mut best_idx = 0usize;
        let mut best_val = -1.0f64;
        let mut cur_max = _mm512_set1_pd(best_val);

        let mut i = 0usize;
        while i + 32 <= len {
            let a0 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i)), abs_mask_i) };
            let a1 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i + 8)), abs_mask_i) };
            let a2 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i + 16)), abs_mask_i) };
            let a3 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i + 24)), abs_mask_i) };

            let m0 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a0, cur_max);
            let m1 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a1, cur_max);
            let m2 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a2, cur_max);
            let m3 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a3, cur_max);

            if (m0 | m1 | m2 | m3) != 0 {
                let b0 = _mm512_mask_blend_pd(m0, cur_max, a0);
                let b1 = _mm512_mask_blend_pd(m1, cur_max, a1);
                let b2 = _mm512_mask_blend_pd(m2, cur_max, a2);
                let b3 = _mm512_mask_blend_pd(m3, cur_max, a3);

                let m01 = _mm512_max_pd(b0, b1);
                let m23 = _mm512_max_pd(b2, b3);
                let new_max = unsafe { reduce_max_pd_512(_mm512_max_pd(m01, m23)) };
                let eq_v = _mm512_set1_pd(new_max);

                let e0 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(b0, eq_v) & m0;
                let e1 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(b1, eq_v) & m1;
                let e2 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(b2, eq_v) & m2;
                let e3 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(b3, eq_v) & m3;

                let combined: u32 =
                    (e0 as u32) | ((e1 as u32) << 8) | ((e2 as u32) << 16) | ((e3 as u32) << 24);
                best_idx = i + combined.trailing_zeros() as usize;
                best_val = new_max;
                cur_max = eq_v;
            }
            i += 32;
        }

        while i + 8 <= len {
            let a0 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i)), abs_mask_i) };
            let m0 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a0, cur_max);
            if m0 != 0 {
                let b0 = _mm512_mask_blend_pd(m0, cur_max, a0);
                let new_max = unsafe { reduce_max_pd_512(b0) };
                let eq_v = _mm512_set1_pd(new_max);
                let e0 = _mm512_cmp_pd_mask::<_CMP_EQ_OQ>(b0, eq_v) & m0;
                best_idx = i + e0.trailing_zeros() as usize;
                best_val = new_max;
                cur_max = eq_v;
            }
            i += 8;
        }

        while i < len {
            let v = unsafe { (*ptr.add(i)).abs() };
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
            i += 1;
        }

        if best_val < 0.0 {
            (0, 0.0)
        } else {
            (best_idx, best_val)
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn max_abs(slice: &[f64]) -> f64 {
        let len = slice.len();
        let ptr = slice.as_ptr();
        let abs_mask_i = _mm512_set1_epi64(ABS_MASK_I64);

        let mut acc0 = _mm512_setzero_pd();
        let mut acc1 = _mm512_setzero_pd();
        let mut acc2 = _mm512_setzero_pd();
        let mut acc3 = _mm512_setzero_pd();

        let mut i = 0usize;
        while i + 32 <= len {
            let a0 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i)), abs_mask_i) };
            let a1 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i + 8)), abs_mask_i) };
            let a2 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i + 16)), abs_mask_i) };
            let a3 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i + 24)), abs_mask_i) };

            let m0 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a0, acc0);
            let m1 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a1, acc1);
            let m2 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a2, acc2);
            let m3 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a3, acc3);

            acc0 = _mm512_mask_blend_pd(m0, acc0, a0);
            acc1 = _mm512_mask_blend_pd(m1, acc1, a1);
            acc2 = _mm512_mask_blend_pd(m2, acc2, a2);
            acc3 = _mm512_mask_blend_pd(m3, acc3, a3);
            i += 32;
        }

        let m01 = _mm512_max_pd(acc0, acc1);
        let m23 = _mm512_max_pd(acc2, acc3);
        let mut acc = _mm512_max_pd(m01, m23);

        while i + 8 <= len {
            let a0 = unsafe { abs_pd_512(_mm512_loadu_pd(ptr.add(i)), abs_mask_i) };
            let m0 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a0, acc);
            acc = _mm512_mask_blend_pd(m0, acc, a0);
            i += 8;
        }

        let rem = len - i;
        if rem > 0 {
            let mask: __mmask8 = (1u8 << rem) - 1;
            let a0 = unsafe { abs_pd_512(_mm512_maskz_loadu_pd(mask, ptr.add(i)), abs_mask_i) };
            let m0 = _mm512_cmp_pd_mask::<_CMP_GT_OQ>(a0, acc);
            acc = _mm512_mask_blend_pd(m0, acc, a0);
        }

        unsafe { reduce_max_pd_512(acc) }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn scale_and_copy(src: &[f64], alpha: f64, dst_l: &mut [f64], dst_w: &mut [f64]) {
        let len = src.len();
        let sp = src.as_ptr();
        let lp = dst_l.as_mut_ptr();
        let wp = dst_w.as_mut_ptr();
        let va = _mm512_set1_pd(alpha);

        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let v0 = _mm512_loadu_pd(sp.add(i));
                let v1 = _mm512_loadu_pd(sp.add(i + 8));
                let v2 = _mm512_loadu_pd(sp.add(i + 16));
                let v3 = _mm512_loadu_pd(sp.add(i + 24));

                _mm512_storeu_pd(wp.add(i), v0);
                _mm512_storeu_pd(wp.add(i + 8), v1);
                _mm512_storeu_pd(wp.add(i + 16), v2);
                _mm512_storeu_pd(wp.add(i + 24), v3);

                _mm512_storeu_pd(lp.add(i), _mm512_mul_pd(v0, va));
                _mm512_storeu_pd(lp.add(i + 8), _mm512_mul_pd(v1, va));
                _mm512_storeu_pd(lp.add(i + 16), _mm512_mul_pd(v2, va));
                _mm512_storeu_pd(lp.add(i + 24), _mm512_mul_pd(v3, va));
            }
            i += 32;
        }

        while i + 8 <= len {
            unsafe {
                let v0 = _mm512_loadu_pd(sp.add(i));
                _mm512_storeu_pd(wp.add(i), v0);
                _mm512_storeu_pd(lp.add(i), _mm512_mul_pd(v0, va));
            }
            i += 8;
        }

        let rem = len - i;
        if rem > 0 {
            let mask: __mmask8 = (1u8 << rem) - 1;
            unsafe {
                let v0 = _mm512_maskz_loadu_pd(mask, sp.add(i));
                _mm512_mask_storeu_pd(wp.add(i), mask, v0);
                _mm512_mask_storeu_pd(lp.add(i), mask, _mm512_mul_pd(v0, va));
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn apply_2x2_panel(
        c0: &mut [f64],
        c1: &mut [f64],
        inv_d11: f64,
        inv_d21: f64,
        inv_d22: f64,
        w0: &mut [f64],
        w1: &mut [f64],
    ) {
        let len = c0.len();
        let p0 = c0.as_mut_ptr();
        let p1 = c1.as_mut_ptr();
        let q0 = w0.as_mut_ptr();
        let q1 = w1.as_mut_ptr();

        let vd11 = _mm512_set1_pd(inv_d11);
        let vd21 = _mm512_set1_pd(inv_d21);
        let vd22 = _mm512_set1_pd(inv_d22);

        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let a0 = _mm512_loadu_pd(p0.add(i));
                let b0 = _mm512_loadu_pd(p1.add(i));
                let a1 = _mm512_loadu_pd(p0.add(i + 8));
                let b1 = _mm512_loadu_pd(p1.add(i + 8));

                _mm512_storeu_pd(q0.add(i), a0);
                _mm512_storeu_pd(q1.add(i), b0);
                _mm512_storeu_pd(q0.add(i + 8), a1);
                _mm512_storeu_pd(q1.add(i + 8), b1);

                let l0_0 = _mm512_fmadd_pd(a0, vd11, _mm512_mul_pd(b0, vd21));
                let l1_0 = _mm512_fmadd_pd(b0, vd22, _mm512_mul_pd(a0, vd21));
                let l0_1 = _mm512_fmadd_pd(a1, vd11, _mm512_mul_pd(b1, vd21));
                let l1_1 = _mm512_fmadd_pd(b1, vd22, _mm512_mul_pd(a1, vd21));

                _mm512_storeu_pd(p0.add(i), l0_0);
                _mm512_storeu_pd(p1.add(i), l1_0);
                _mm512_storeu_pd(p0.add(i + 8), l0_1);
                _mm512_storeu_pd(p1.add(i + 8), l1_1);
            }
            i += 16;
        }

        while i + 8 <= len {
            unsafe {
                let a0 = _mm512_loadu_pd(p0.add(i));
                let b0 = _mm512_loadu_pd(p1.add(i));
                _mm512_storeu_pd(q0.add(i), a0);
                _mm512_storeu_pd(q1.add(i), b0);
                _mm512_storeu_pd(
                    p0.add(i),
                    _mm512_fmadd_pd(a0, vd11, _mm512_mul_pd(b0, vd21)),
                );
                _mm512_storeu_pd(
                    p1.add(i),
                    _mm512_fmadd_pd(b0, vd22, _mm512_mul_pd(a0, vd21)),
                );
            }
            i += 8;
        }

        let rem = len - i;
        if rem > 0 {
            let mask: __mmask8 = (1u8 << rem) - 1;
            unsafe {
                let a0 = _mm512_maskz_loadu_pd(mask, p0.add(i));
                let b0 = _mm512_maskz_loadu_pd(mask, p1.add(i));
                _mm512_mask_storeu_pd(q0.add(i), mask, a0);
                _mm512_mask_storeu_pd(q1.add(i), mask, b0);
                _mm512_mask_storeu_pd(
                    p0.add(i),
                    mask,
                    _mm512_fmadd_pd(a0, vd11, _mm512_mul_pd(b0, vd21)),
                );
                _mm512_mask_storeu_pd(
                    p1.add(i),
                    mask,
                    _mm512_fmadd_pd(b0, vd22, _mm512_mul_pd(a0, vd21)),
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn apply_2x2_panel_scaled(
        src0: &[f64],
        src1: &[f64],
        inv_s: f64,
        d_s11: f64,
        d_s21: f64,
        d_s22: f64,
        dst_l0: &mut [f64],
        dst_l1: &mut [f64],
        dst_w0: &mut [f64],
        dst_w1: &mut [f64],
    ) {
        let len = src0.len();
        let s0 = src0.as_ptr();
        let s1 = src1.as_ptr();
        let l0 = dst_l0.as_mut_ptr();
        let l1 = dst_l1.as_mut_ptr();
        let w0 = dst_w0.as_mut_ptr();
        let w1 = dst_w1.as_mut_ptr();

        let v_inv_s = _mm512_set1_pd(inv_s);
        let v_s11 = _mm512_set1_pd(d_s11);
        let v_s21 = _mm512_set1_pd(d_s21);
        let v_s22 = _mm512_set1_pd(d_s22);

        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let a0 = _mm512_loadu_pd(s0.add(i));
                let b0 = _mm512_loadu_pd(s1.add(i));
                let a1 = _mm512_loadu_pd(s0.add(i + 8));
                let b1 = _mm512_loadu_pd(s1.add(i + 8));

                _mm512_storeu_pd(w0.add(i), a0);
                _mm512_storeu_pd(w1.add(i), b0);
                _mm512_storeu_pd(w0.add(i + 8), a1);
                _mm512_storeu_pd(w1.add(i + 8), b1);

                let sw0_0 = _mm512_mul_pd(a0, v_inv_s);
                let sw1_0 = _mm512_mul_pd(b0, v_inv_s);
                let sw0_1 = _mm512_mul_pd(a1, v_inv_s);
                let sw1_1 = _mm512_mul_pd(b1, v_inv_s);

                let r0_0 = _mm512_fnmadd_pd(v_s21, sw1_0, _mm512_mul_pd(v_s22, sw0_0));
                let r1_0 = _mm512_fnmadd_pd(v_s21, sw0_0, _mm512_mul_pd(v_s11, sw1_0));
                let r0_1 = _mm512_fnmadd_pd(v_s21, sw1_1, _mm512_mul_pd(v_s22, sw0_1));
                let r1_1 = _mm512_fnmadd_pd(v_s21, sw0_1, _mm512_mul_pd(v_s11, sw1_1));

                _mm512_storeu_pd(l0.add(i), r0_0);
                _mm512_storeu_pd(l1.add(i), r1_0);
                _mm512_storeu_pd(l0.add(i + 8), r0_1);
                _mm512_storeu_pd(l1.add(i + 8), r1_1);
            }
            i += 16;
        }

        while i + 8 <= len {
            unsafe {
                let a0 = _mm512_loadu_pd(s0.add(i));
                let b0 = _mm512_loadu_pd(s1.add(i));
                _mm512_storeu_pd(w0.add(i), a0);
                _mm512_storeu_pd(w1.add(i), b0);
                let sw0 = _mm512_mul_pd(a0, v_inv_s);
                let sw1 = _mm512_mul_pd(b0, v_inv_s);
                _mm512_storeu_pd(
                    l0.add(i),
                    _mm512_fnmadd_pd(v_s21, sw1, _mm512_mul_pd(v_s22, sw0)),
                );
                _mm512_storeu_pd(
                    l1.add(i),
                    _mm512_fnmadd_pd(v_s21, sw0, _mm512_mul_pd(v_s11, sw1)),
                );
            }
            i += 8;
        }

        let rem = len - i;
        if rem > 0 {
            let mask: __mmask8 = (1u8 << rem) - 1;
            unsafe {
                let a0 = _mm512_maskz_loadu_pd(mask, s0.add(i));
                let b0 = _mm512_maskz_loadu_pd(mask, s1.add(i));
                _mm512_mask_storeu_pd(w0.add(i), mask, a0);
                _mm512_mask_storeu_pd(w1.add(i), mask, b0);
                let sw0 = _mm512_mul_pd(a0, v_inv_s);
                let sw1 = _mm512_mul_pd(b0, v_inv_s);
                _mm512_mask_storeu_pd(
                    l0.add(i),
                    mask,
                    _mm512_fnmadd_pd(v_s21, sw1, _mm512_mul_pd(v_s22, sw0)),
                );
                _mm512_mask_storeu_pd(
                    l1.add(i),
                    mask,
                    _mm512_fnmadd_pd(v_s21, sw0, _mm512_mul_pd(v_s11, sw1)),
                );
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn left_looking_update(
        col: &mut [f64],
        l_panel: &[f64],
        w_row: &[f64],
        ld: usize,
        k: usize,
    ) {
        const MAX_K: usize = 128;
        const MB: usize = 512;

        let m = col.len();
        let col_ptr = col.as_mut_ptr();
        let l_base = l_panel.as_ptr();

        let mut ptrs = [std::ptr::null::<f64>(); MAX_K];
        let mut ws = [0.0f64; MAX_K];

        let mut j_chunk = 0usize;
        while j_chunk < k {
            let j_end = (j_chunk + MAX_K).min(k);
            let mut nnz = 0usize;
            for j in j_chunk..j_end {
                let w = unsafe { *w_row.get_unchecked(j) };
                if w != 0.0 {
                    ptrs[nnz] = unsafe { l_base.add(j * ld) };
                    ws[nnz] = w;
                    nnz += 1;
                }
            }

            if nnz > 0 {
                if m <= 256 {
                    let mut i = 0usize;
                    while i + 64 <= m {
                        unsafe {
                            let mut c0 = _mm512_loadu_pd(col_ptr.add(i));
                            let mut c1 = _mm512_loadu_pd(col_ptr.add(i + 8));
                            let mut c2 = _mm512_loadu_pd(col_ptr.add(i + 16));
                            let mut c3 = _mm512_loadu_pd(col_ptr.add(i + 24));
                            let mut c4 = _mm512_loadu_pd(col_ptr.add(i + 32));
                            let mut c5 = _mm512_loadu_pd(col_ptr.add(i + 40));
                            let mut c6 = _mm512_loadu_pd(col_ptr.add(i + 48));
                            let mut c7 = _mm512_loadu_pd(col_ptr.add(i + 56));
                            for t in 0..nnz {
                                let lp = ptrs[t].add(i);
                                let wv = _mm512_set1_pd(ws[t]);
                                c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp), wv, c0);
                                c1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp.add(8)), wv, c1);
                                c2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp.add(16)), wv, c2);
                                c3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp.add(24)), wv, c3);
                                c4 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp.add(32)), wv, c4);
                                c5 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp.add(40)), wv, c5);
                                c6 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp.add(48)), wv, c6);
                                c7 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp.add(56)), wv, c7);
                            }
                            _mm512_storeu_pd(col_ptr.add(i), c0);
                            _mm512_storeu_pd(col_ptr.add(i + 8), c1);
                            _mm512_storeu_pd(col_ptr.add(i + 16), c2);
                            _mm512_storeu_pd(col_ptr.add(i + 24), c3);
                            _mm512_storeu_pd(col_ptr.add(i + 32), c4);
                            _mm512_storeu_pd(col_ptr.add(i + 40), c5);
                            _mm512_storeu_pd(col_ptr.add(i + 48), c6);
                            _mm512_storeu_pd(col_ptr.add(i + 56), c7);
                        }
                        i += 64;
                    }
                    while i + 8 <= m {
                        unsafe {
                            let mut c0 = _mm512_loadu_pd(col_ptr.add(i));
                            for t in 0..nnz {
                                let wv = _mm512_set1_pd(ws[t]);
                                c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(ptrs[t].add(i)), wv, c0);
                            }
                            _mm512_storeu_pd(col_ptr.add(i), c0);
                        }
                        i += 8;
                    }
                    let rem = m - i;
                    if rem > 0 {
                        let mask: __mmask8 = (1u8 << rem) - 1;
                        unsafe {
                            let mut c0 = _mm512_maskz_loadu_pd(mask, col_ptr.add(i));
                            for t in 0..nnz {
                                let wv = _mm512_set1_pd(ws[t]);
                                let lv = _mm512_maskz_loadu_pd(mask, ptrs[t].add(i));
                                c0 = _mm512_fnmadd_pd(lv, wv, c0);
                            }
                            _mm512_mask_storeu_pd(col_ptr.add(i), mask, c0);
                        }
                    }
                } else {
                    let mut i0 = 0usize;
                    while i0 < m {
                        let i1 = (i0 + MB).min(m);
                        let mut t = 0usize;

                        while t + 8 <= nnz {
                            let p0 = ptrs[t];
                            let p1 = ptrs[t + 1];
                            let p2 = ptrs[t + 2];
                            let p3 = ptrs[t + 3];
                            let p4 = ptrs[t + 4];
                            let p5 = ptrs[t + 5];
                            let p6 = ptrs[t + 6];
                            let p7 = ptrs[t + 7];

                            let w0 = _mm512_set1_pd(ws[t]);
                            let w1 = _mm512_set1_pd(ws[t + 1]);
                            let w2 = _mm512_set1_pd(ws[t + 2]);
                            let w3 = _mm512_set1_pd(ws[t + 3]);
                            let w4 = _mm512_set1_pd(ws[t + 4]);
                            let w5 = _mm512_set1_pd(ws[t + 5]);
                            let w6 = _mm512_set1_pd(ws[t + 6]);
                            let w7 = _mm512_set1_pd(ws[t + 7]);

                            let mut i = i0;
                            while i + 64 <= i1 {
                                unsafe {
                                    let mut c0 = _mm512_loadu_pd(col_ptr.add(i));
                                    let mut c1 = _mm512_loadu_pd(col_ptr.add(i + 8));
                                    let mut c2 = _mm512_loadu_pd(col_ptr.add(i + 16));
                                    let mut c3 = _mm512_loadu_pd(col_ptr.add(i + 24));
                                    let mut c4 = _mm512_loadu_pd(col_ptr.add(i + 32));
                                    let mut c5 = _mm512_loadu_pd(col_ptr.add(i + 40));
                                    let mut c6 = _mm512_loadu_pd(col_ptr.add(i + 48));
                                    let mut c7 = _mm512_loadu_pd(col_ptr.add(i + 56));

                                    macro_rules! step_col {
                                        ($p:expr, $w:expr) => {
                                            c0 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i)),
                                                $w,
                                                c0,
                                            );
                                            c1 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 8)),
                                                $w,
                                                c1,
                                            );
                                            c2 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 16)),
                                                $w,
                                                c2,
                                            );
                                            c3 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 24)),
                                                $w,
                                                c3,
                                            );
                                            c4 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 32)),
                                                $w,
                                                c4,
                                            );
                                            c5 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 40)),
                                                $w,
                                                c5,
                                            );
                                            c6 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 48)),
                                                $w,
                                                c6,
                                            );
                                            c7 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 56)),
                                                $w,
                                                c7,
                                            );
                                        };
                                    }

                                    step_col!(p0, w0);
                                    step_col!(p1, w1);
                                    step_col!(p2, w2);
                                    step_col!(p3, w3);
                                    step_col!(p4, w4);
                                    step_col!(p5, w5);
                                    step_col!(p6, w6);
                                    step_col!(p7, w7);

                                    _mm512_storeu_pd(col_ptr.add(i), c0);
                                    _mm512_storeu_pd(col_ptr.add(i + 8), c1);
                                    _mm512_storeu_pd(col_ptr.add(i + 16), c2);
                                    _mm512_storeu_pd(col_ptr.add(i + 24), c3);
                                    _mm512_storeu_pd(col_ptr.add(i + 32), c4);
                                    _mm512_storeu_pd(col_ptr.add(i + 40), c5);
                                    _mm512_storeu_pd(col_ptr.add(i + 48), c6);
                                    _mm512_storeu_pd(col_ptr.add(i + 56), c7);
                                }
                                i += 64;
                            }
                            while i + 8 <= i1 {
                                unsafe {
                                    let mut c0 = _mm512_loadu_pd(col_ptr.add(i));
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i)), w0, c0);
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i)), w1, c0);
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i)), w2, c0);
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p3.add(i)), w3, c0);
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p4.add(i)), w4, c0);
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p5.add(i)), w5, c0);
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p6.add(i)), w6, c0);
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p7.add(i)), w7, c0);
                                    _mm512_storeu_pd(col_ptr.add(i), c0);
                                }
                                i += 8;
                            }
                            let rem = i1 - i;
                            if rem > 0 {
                                let mask: __mmask8 = (1u8 << rem) - 1;
                                unsafe {
                                    let mut c0 = _mm512_maskz_loadu_pd(mask, col_ptr.add(i));
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p0.add(i)),
                                        w0,
                                        c0,
                                    );
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p1.add(i)),
                                        w1,
                                        c0,
                                    );
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p2.add(i)),
                                        w2,
                                        c0,
                                    );
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p3.add(i)),
                                        w3,
                                        c0,
                                    );
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p4.add(i)),
                                        w4,
                                        c0,
                                    );
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p5.add(i)),
                                        w5,
                                        c0,
                                    );
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p6.add(i)),
                                        w6,
                                        c0,
                                    );
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p7.add(i)),
                                        w7,
                                        c0,
                                    );
                                    _mm512_mask_storeu_pd(col_ptr.add(i), mask, c0);
                                }
                            }
                            t += 8;
                        }

                        if t + 4 <= nnz {
                            let p0 = ptrs[t];
                            let p1 = ptrs[t + 1];
                            let p2 = ptrs[t + 2];
                            let p3 = ptrs[t + 3];
                            let w0 = _mm512_set1_pd(ws[t]);
                            let w1 = _mm512_set1_pd(ws[t + 1]);
                            let w2 = _mm512_set1_pd(ws[t + 2]);
                            let w3 = _mm512_set1_pd(ws[t + 3]);

                            let mut i = i0;
                            while i + 64 <= i1 {
                                unsafe {
                                    let mut c0 = _mm512_loadu_pd(col_ptr.add(i));
                                    let mut c1 = _mm512_loadu_pd(col_ptr.add(i + 8));
                                    let mut c2 = _mm512_loadu_pd(col_ptr.add(i + 16));
                                    let mut c3 = _mm512_loadu_pd(col_ptr.add(i + 24));
                                    let mut c4 = _mm512_loadu_pd(col_ptr.add(i + 32));
                                    let mut c5 = _mm512_loadu_pd(col_ptr.add(i + 40));
                                    let mut c6 = _mm512_loadu_pd(col_ptr.add(i + 48));
                                    let mut c7 = _mm512_loadu_pd(col_ptr.add(i + 56));

                                    macro_rules! step_col4 {
                                        ($p:expr, $w:expr) => {
                                            c0 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i)),
                                                $w,
                                                c0,
                                            );
                                            c1 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 8)),
                                                $w,
                                                c1,
                                            );
                                            c2 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 16)),
                                                $w,
                                                c2,
                                            );
                                            c3 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 24)),
                                                $w,
                                                c3,
                                            );
                                            c4 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 32)),
                                                $w,
                                                c4,
                                            );
                                            c5 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 40)),
                                                $w,
                                                c5,
                                            );
                                            c6 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 48)),
                                                $w,
                                                c6,
                                            );
                                            c7 = _mm512_fnmadd_pd(
                                                _mm512_loadu_pd($p.add(i + 56)),
                                                $w,
                                                c7,
                                            );
                                        };
                                    }

                                    step_col4!(p0, w0);
                                    step_col4!(p1, w1);
                                    step_col4!(p2, w2);
                                    step_col4!(p3, w3);

                                    _mm512_storeu_pd(col_ptr.add(i), c0);
                                    _mm512_storeu_pd(col_ptr.add(i + 8), c1);
                                    _mm512_storeu_pd(col_ptr.add(i + 16), c2);
                                    _mm512_storeu_pd(col_ptr.add(i + 24), c3);
                                    _mm512_storeu_pd(col_ptr.add(i + 32), c4);
                                    _mm512_storeu_pd(col_ptr.add(i + 40), c5);
                                    _mm512_storeu_pd(col_ptr.add(i + 48), c6);
                                    _mm512_storeu_pd(col_ptr.add(i + 56), c7);
                                }
                                i += 64;
                            }
                            while i + 8 <= i1 {
                                unsafe {
                                    let mut c0 = _mm512_loadu_pd(col_ptr.add(i));
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p0.add(i)), w0, c0);
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p1.add(i)), w1, c0);
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p2.add(i)), w2, c0);
                                    c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(p3.add(i)), w3, c0);
                                    _mm512_storeu_pd(col_ptr.add(i), c0);
                                }
                                i += 8;
                            }
                            let rem = i1 - i;
                            if rem > 0 {
                                let mask: __mmask8 = (1u8 << rem) - 1;
                                unsafe {
                                    let mut c0 = _mm512_maskz_loadu_pd(mask, col_ptr.add(i));
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p0.add(i)),
                                        w0,
                                        c0,
                                    );
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p1.add(i)),
                                        w1,
                                        c0,
                                    );
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p2.add(i)),
                                        w2,
                                        c0,
                                    );
                                    c0 = _mm512_fnmadd_pd(
                                        _mm512_maskz_loadu_pd(mask, p3.add(i)),
                                        w3,
                                        c0,
                                    );
                                    _mm512_mask_storeu_pd(col_ptr.add(i), mask, c0);
                                }
                            }
                            t += 4;
                        }

                        if t < nnz {
                            let rem_k = nnz - t;
                            let mut i = i0;
                            while i + 32 <= i1 {
                                unsafe {
                                    let mut c0 = _mm512_loadu_pd(col_ptr.add(i));
                                    let mut c1 = _mm512_loadu_pd(col_ptr.add(i + 8));
                                    let mut c2 = _mm512_loadu_pd(col_ptr.add(i + 16));
                                    let mut c3 = _mm512_loadu_pd(col_ptr.add(i + 24));
                                    for r in 0..rem_k {
                                        let lp = ptrs[t + r].add(i);
                                        let wv = _mm512_set1_pd(ws[t + r]);
                                        c0 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp), wv, c0);
                                        c1 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp.add(8)), wv, c1);
                                        c2 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp.add(16)), wv, c2);
                                        c3 = _mm512_fnmadd_pd(_mm512_loadu_pd(lp.add(24)), wv, c3);
                                    }
                                    _mm512_storeu_pd(col_ptr.add(i), c0);
                                    _mm512_storeu_pd(col_ptr.add(i + 8), c1);
                                    _mm512_storeu_pd(col_ptr.add(i + 16), c2);
                                    _mm512_storeu_pd(col_ptr.add(i + 24), c3);
                                }
                                i += 32;
                            }
                            while i + 8 <= i1 {
                                unsafe {
                                    let mut c0 = _mm512_loadu_pd(col_ptr.add(i));
                                    for r in 0..rem_k {
                                        let wv = _mm512_set1_pd(ws[t + r]);
                                        c0 = _mm512_fnmadd_pd(
                                            _mm512_loadu_pd(ptrs[t + r].add(i)),
                                            wv,
                                            c0,
                                        );
                                    }
                                    _mm512_storeu_pd(col_ptr.add(i), c0);
                                }
                                i += 8;
                            }
                            let rem = i1 - i;
                            if rem > 0 {
                                let mask: __mmask8 = (1u8 << rem) - 1;
                                unsafe {
                                    let mut c0 = _mm512_maskz_loadu_pd(mask, col_ptr.add(i));
                                    for r in 0..rem_k {
                                        let wv = _mm512_set1_pd(ws[t + r]);
                                        let lv = _mm512_maskz_loadu_pd(mask, ptrs[t + r].add(i));
                                        c0 = _mm512_fnmadd_pd(lv, wv, c0);
                                    }
                                    _mm512_mask_storeu_pd(col_ptr.add(i), mask, c0);
                                }
                            }
                        }

                        i0 = i1;
                    }
                }
            }
            j_chunk = j_end;
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn axpy_sub(dst: &mut [f64], src: &[f64], alpha: f64) {
        let len = dst.len();
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let va = _mm512_set1_pd(alpha);

        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let d0 = _mm512_loadu_pd(dp.add(i));
                let d1 = _mm512_loadu_pd(dp.add(i + 8));
                let d2 = _mm512_loadu_pd(dp.add(i + 16));
                let d3 = _mm512_loadu_pd(dp.add(i + 24));

                let r0 = _mm512_fnmadd_pd(_mm512_loadu_pd(sp.add(i)), va, d0);
                let r1 = _mm512_fnmadd_pd(_mm512_loadu_pd(sp.add(i + 8)), va, d1);
                let r2 = _mm512_fnmadd_pd(_mm512_loadu_pd(sp.add(i + 16)), va, d2);
                let r3 = _mm512_fnmadd_pd(_mm512_loadu_pd(sp.add(i + 24)), va, d3);

                _mm512_storeu_pd(dp.add(i), r0);
                _mm512_storeu_pd(dp.add(i + 8), r1);
                _mm512_storeu_pd(dp.add(i + 16), r2);
                _mm512_storeu_pd(dp.add(i + 24), r3);
            }
            i += 32;
        }

        while i + 8 <= len {
            unsafe {
                let d0 = _mm512_loadu_pd(dp.add(i));
                let s0 = _mm512_loadu_pd(sp.add(i));
                _mm512_storeu_pd(dp.add(i), _mm512_fnmadd_pd(s0, va, d0));
            }
            i += 8;
        }

        let rem = len - i;
        if rem > 0 {
            let mask: __mmask8 = (1u8 << rem) - 1;
            unsafe {
                let d0 = _mm512_maskz_loadu_pd(mask, dp.add(i));
                let s0 = _mm512_maskz_loadu_pd(mask, sp.add(i));
                _mm512_mask_storeu_pd(dp.add(i), mask, _mm512_fnmadd_pd(s0, va, d0));
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn swap_slices(a: &mut [f64], b: &mut [f64]) {
        let len = a.len();
        let ap = a.as_mut_ptr();
        let bp = b.as_mut_ptr();

        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let a0 = _mm512_loadu_pd(ap.add(i));
                let b0 = _mm512_loadu_pd(bp.add(i));
                let a1 = _mm512_loadu_pd(ap.add(i + 8));
                let b1 = _mm512_loadu_pd(bp.add(i + 8));
                let a2 = _mm512_loadu_pd(ap.add(i + 16));
                let b2 = _mm512_loadu_pd(bp.add(i + 16));
                let a3 = _mm512_loadu_pd(ap.add(i + 24));
                let b3 = _mm512_loadu_pd(bp.add(i + 24));

                _mm512_storeu_pd(ap.add(i), b0);
                _mm512_storeu_pd(bp.add(i), a0);
                _mm512_storeu_pd(ap.add(i + 8), b1);
                _mm512_storeu_pd(bp.add(i + 8), a1);
                _mm512_storeu_pd(ap.add(i + 16), b2);
                _mm512_storeu_pd(bp.add(i + 16), a2);
                _mm512_storeu_pd(ap.add(i + 24), b3);
                _mm512_storeu_pd(bp.add(i + 24), a3);
            }
            i += 32;
        }

        while i + 8 <= len {
            unsafe {
                let a0 = _mm512_loadu_pd(ap.add(i));
                let b0 = _mm512_loadu_pd(bp.add(i));
                _mm512_storeu_pd(ap.add(i), b0);
                _mm512_storeu_pd(bp.add(i), a0);
            }
            i += 8;
        }

        let rem = len - i;
        if rem > 0 {
            let mask: __mmask8 = (1u8 << rem) - 1;
            unsafe {
                let a0 = _mm512_maskz_loadu_pd(mask, ap.add(i));
                let b0 = _mm512_maskz_loadu_pd(mask, bp.add(i));
                _mm512_mask_storeu_pd(ap.add(i), mask, b0);
                _mm512_mask_storeu_pd(bp.add(i), mask, a0);
            }
        }
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn check_1x1_bound(slice: &[f64], inv_d: f64, max_l: f64) -> bool {
        let len = slice.len();
        let ptr = slice.as_ptr();
        let abs_mask_i = _mm512_set1_epi64(ABS_MASK_I64);
        let v_inv = _mm512_set1_pd(inv_d);
        let v_max = _mm512_set1_pd(max_l);

        let mut i = 0usize;
        while i + 32 <= len {
            unsafe {
                let l0 = abs_pd_512(
                    _mm512_mul_pd(_mm512_loadu_pd(ptr.add(i)), v_inv),
                    abs_mask_i,
                );
                let l1 = abs_pd_512(
                    _mm512_mul_pd(_mm512_loadu_pd(ptr.add(i + 8)), v_inv),
                    abs_mask_i,
                );
                let l2 = abs_pd_512(
                    _mm512_mul_pd(_mm512_loadu_pd(ptr.add(i + 16)), v_inv),
                    abs_mask_i,
                );
                let l3 = abs_pd_512(
                    _mm512_mul_pd(_mm512_loadu_pd(ptr.add(i + 24)), v_inv),
                    abs_mask_i,
                );

                let fail = _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l0, v_max)
                    | _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l1, v_max)
                    | _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l2, v_max)
                    | _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l3, v_max);
                if fail != 0 {
                    return false;
                }
            }
            i += 32;
        }

        while i + 8 <= len {
            unsafe {
                let l0 = abs_pd_512(
                    _mm512_mul_pd(_mm512_loadu_pd(ptr.add(i)), v_inv),
                    abs_mask_i,
                );
                if _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l0, v_max) != 0 {
                    return false;
                }
            }
            i += 8;
        }

        let rem = len - i;
        if rem > 0 {
            let mask: __mmask8 = (1u8 << rem) - 1;
            unsafe {
                let l0 = abs_pd_512(
                    _mm512_mul_pd(_mm512_maskz_loadu_pd(mask, ptr.add(i)), v_inv),
                    abs_mask_i,
                );
                if (_mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l0, v_max) & mask) != 0 {
                    return false;
                }
            }
        }
        true
    }

    #[target_feature(enable = "avx512f,fma")]
    pub unsafe fn check_2x2_bound(
        col_p: &[f64],
        col_q: &[f64],
        inv_s: f64,
        d_s11: f64,
        d_s21: f64,
        d_s22: f64,
        max_l: f64,
    ) -> bool {
        let len = col_p.len();
        let pp = col_p.as_ptr();
        let qp = col_q.as_ptr();
        let abs_mask_i = _mm512_set1_epi64(ABS_MASK_I64);
        let v_inv_s = _mm512_set1_pd(inv_s);
        let v_s11 = _mm512_set1_pd(d_s11);
        let v_s21 = _mm512_set1_pd(d_s21);
        let v_s22 = _mm512_set1_pd(d_s22);
        let v_max = _mm512_set1_pd(max_l);

        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let sw0_0 = _mm512_mul_pd(_mm512_loadu_pd(pp.add(i)), v_inv_s);
                let sw1_0 = _mm512_mul_pd(_mm512_loadu_pd(qp.add(i)), v_inv_s);
                let sw0_1 = _mm512_mul_pd(_mm512_loadu_pd(pp.add(i + 8)), v_inv_s);
                let sw1_1 = _mm512_mul_pd(_mm512_loadu_pd(qp.add(i + 8)), v_inv_s);

                let l0_0 = abs_pd_512(
                    _mm512_fnmadd_pd(v_s21, sw1_0, _mm512_mul_pd(v_s22, sw0_0)),
                    abs_mask_i,
                );
                let l1_0 = abs_pd_512(
                    _mm512_fnmadd_pd(v_s21, sw0_0, _mm512_mul_pd(v_s11, sw1_0)),
                    abs_mask_i,
                );
                let l0_1 = abs_pd_512(
                    _mm512_fnmadd_pd(v_s21, sw1_1, _mm512_mul_pd(v_s22, sw0_1)),
                    abs_mask_i,
                );
                let l1_1 = abs_pd_512(
                    _mm512_fnmadd_pd(v_s21, sw0_1, _mm512_mul_pd(v_s11, sw1_1)),
                    abs_mask_i,
                );

                let fail = _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l0_0, v_max)
                    | _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l1_0, v_max)
                    | _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l0_1, v_max)
                    | _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l1_1, v_max);
                if fail != 0 {
                    return false;
                }
            }
            i += 16;
        }

        while i + 8 <= len {
            unsafe {
                let sw0 = _mm512_mul_pd(_mm512_loadu_pd(pp.add(i)), v_inv_s);
                let sw1 = _mm512_mul_pd(_mm512_loadu_pd(qp.add(i)), v_inv_s);
                let l0 = abs_pd_512(
                    _mm512_fnmadd_pd(v_s21, sw1, _mm512_mul_pd(v_s22, sw0)),
                    abs_mask_i,
                );
                let l1 = abs_pd_512(
                    _mm512_fnmadd_pd(v_s21, sw0, _mm512_mul_pd(v_s11, sw1)),
                    abs_mask_i,
                );
                if (_mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l0, v_max)
                    | _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l1, v_max))
                    != 0
                {
                    return false;
                }
            }
            i += 8;
        }

        let rem = len - i;
        if rem > 0 {
            let mask: __mmask8 = (1u8 << rem) - 1;
            unsafe {
                let sw0 = _mm512_mul_pd(_mm512_maskz_loadu_pd(mask, pp.add(i)), v_inv_s);
                let sw1 = _mm512_mul_pd(_mm512_maskz_loadu_pd(mask, qp.add(i)), v_inv_s);
                let l0 = abs_pd_512(
                    _mm512_fnmadd_pd(v_s21, sw1, _mm512_mul_pd(v_s22, sw0)),
                    abs_mask_i,
                );
                let l1 = abs_pd_512(
                    _mm512_fnmadd_pd(v_s21, sw0, _mm512_mul_pd(v_s11, sw1)),
                    abs_mask_i,
                );
                if ((_mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l0, v_max)
                    | _mm512_cmp_pd_mask::<_CMP_NLE_UQ>(l1, v_max))
                    & mask)
                    != 0
                {
                    return false;
                }
            }
        }
        true
    }
}

// ---- B06 AVX2 Panel Backend ----

#[cfg(target_arch = "x86_64")]
mod panel_avx2 {
    use std::arch::x86_64::*;

    const ABS_MASK_BITS: u64 = 0x7FFF_FFFF_FFFF_FFFF;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hmax_pd(v: __m256d) -> f64 {
        let hi = _mm256_extractf128_pd::<1>(v);
        let lo = _mm256_castpd256_pd128(v);
        let m2 = _mm_max_pd(lo, hi);
        let shuf = _mm_unpackhi_pd(m2, m2);
        let m1 = _mm_max_sd(m2, shuf);
        _mm_cvtsd_f64(m1)
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn argmax_abs(slice: &[f64]) -> (usize, f64) {
        let len = slice.len();
        let ptr = slice.as_ptr();
        let abs_mask = _mm256_set1_pd(f64::from_bits(ABS_MASK_BITS));

        let mut best_idx = 0usize;
        let mut best_val = -1.0f64;
        let mut cur_max = _mm256_set1_pd(best_val);

        let mut i = 0usize;
        while i + 16 <= len {
            let a0 = _mm256_and_pd(unsafe { _mm256_loadu_pd(ptr.add(i)) }, abs_mask);
            let a1 = _mm256_and_pd(unsafe { _mm256_loadu_pd(ptr.add(i + 4)) }, abs_mask);
            let a2 = _mm256_and_pd(unsafe { _mm256_loadu_pd(ptr.add(i + 8)) }, abs_mask);
            let a3 = _mm256_and_pd(unsafe { _mm256_loadu_pd(ptr.add(i + 12)) }, abs_mask);

            let c0 = _mm256_cmp_pd::<_CMP_GT_OQ>(a0, cur_max);
            let c1 = _mm256_cmp_pd::<_CMP_GT_OQ>(a1, cur_max);
            let c2 = _mm256_cmp_pd::<_CMP_GT_OQ>(a2, cur_max);
            let c3 = _mm256_cmp_pd::<_CMP_GT_OQ>(a3, cur_max);

            let m0 = _mm256_movemask_pd(c0) as u32;
            let m1 = _mm256_movemask_pd(c1) as u32;
            let m2 = _mm256_movemask_pd(c2) as u32;
            let m3 = _mm256_movemask_pd(c3) as u32;

            if (m0 | m1 | m2 | m3) != 0 {
                let b0 = _mm256_blendv_pd(cur_max, a0, c0);
                let b1 = _mm256_blendv_pd(cur_max, a1, c1);
                let b2 = _mm256_blendv_pd(cur_max, a2, c2);
                let b3 = _mm256_blendv_pd(cur_max, a3, c3);

                let m01 = _mm256_max_pd(b0, b1);
                let m23 = _mm256_max_pd(b2, b3);
                let new_max = unsafe { hmax_pd(_mm256_max_pd(m01, m23)) };
                let eq_v = _mm256_set1_pd(new_max);

                let e0 = (_mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(b0, eq_v)) as u32) & m0;
                let e1 = (_mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(b1, eq_v)) as u32) & m1;
                let e2 = (_mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(b2, eq_v)) as u32) & m2;
                let e3 = (_mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(b3, eq_v)) as u32) & m3;

                let combined = e0 | (e1 << 4) | (e2 << 8) | (e3 << 12);
                best_idx = i + combined.trailing_zeros() as usize;
                best_val = new_max;
                cur_max = eq_v;
            }
            i += 16;
        }

        while i + 4 <= len {
            let a0 = _mm256_and_pd(unsafe { _mm256_loadu_pd(ptr.add(i)) }, abs_mask);
            let c0 = _mm256_cmp_pd::<_CMP_GT_OQ>(a0, cur_max);
            let m0 = _mm256_movemask_pd(c0) as u32;
            if m0 != 0 {
                let b0 = _mm256_blendv_pd(cur_max, a0, c0);
                let new_max = unsafe { hmax_pd(b0) };
                let eq_v = _mm256_set1_pd(new_max);
                let e0 = (_mm256_movemask_pd(_mm256_cmp_pd::<_CMP_EQ_OQ>(b0, eq_v)) as u32) & m0;
                best_idx = i + e0.trailing_zeros() as usize;
                best_val = new_max;
                cur_max = eq_v;
            }
            i += 4;
        }

        while i < len {
            let v = unsafe { (*ptr.add(i)).abs() };
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
            i += 1;
        }

        if best_val < 0.0 {
            (0, 0.0)
        } else {
            (best_idx, best_val)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn max_abs(slice: &[f64]) -> f64 {
        let len = slice.len();
        let ptr = slice.as_ptr();
        let abs_mask = _mm256_set1_pd(f64::from_bits(ABS_MASK_BITS));

        let mut acc0 = _mm256_setzero_pd();
        let mut acc1 = _mm256_setzero_pd();
        let mut acc2 = _mm256_setzero_pd();
        let mut acc3 = _mm256_setzero_pd();

        let mut i = 0usize;
        while i + 16 <= len {
            let a0 = _mm256_and_pd(unsafe { _mm256_loadu_pd(ptr.add(i)) }, abs_mask);
            let a1 = _mm256_and_pd(unsafe { _mm256_loadu_pd(ptr.add(i + 4)) }, abs_mask);
            let a2 = _mm256_and_pd(unsafe { _mm256_loadu_pd(ptr.add(i + 8)) }, abs_mask);
            let a3 = _mm256_and_pd(unsafe { _mm256_loadu_pd(ptr.add(i + 12)) }, abs_mask);

            let c0 = _mm256_cmp_pd::<_CMP_GT_OQ>(a0, acc0);
            let c1 = _mm256_cmp_pd::<_CMP_GT_OQ>(a1, acc1);
            let c2 = _mm256_cmp_pd::<_CMP_GT_OQ>(a2, acc2);
            let c3 = _mm256_cmp_pd::<_CMP_GT_OQ>(a3, acc3);

            acc0 = _mm256_blendv_pd(acc0, a0, c0);
            acc1 = _mm256_blendv_pd(acc1, a1, c1);
            acc2 = _mm256_blendv_pd(acc2, a2, c2);
            acc3 = _mm256_blendv_pd(acc3, a3, c3);
            i += 16;
        }

        let mut acc = _mm256_max_pd(_mm256_max_pd(acc0, acc1), _mm256_max_pd(acc2, acc3));
        while i + 4 <= len {
            let a0 = _mm256_and_pd(unsafe { _mm256_loadu_pd(ptr.add(i)) }, abs_mask);
            let c0 = _mm256_cmp_pd::<_CMP_GT_OQ>(a0, acc);
            acc = _mm256_blendv_pd(acc, a0, c0);
            i += 4;
        }

        let mut m = unsafe { hmax_pd(acc) };
        while i < len {
            let v = unsafe { (*ptr.add(i)).abs() };
            if v > m {
                m = v;
            }
            i += 1;
        }
        m
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn scale_and_copy(src: &[f64], alpha: f64, dst_l: &mut [f64], dst_w: &mut [f64]) {
        let len = src.len();
        let sp = src.as_ptr();
        let lp = dst_l.as_mut_ptr();
        let wp = dst_w.as_mut_ptr();
        let va = _mm256_set1_pd(alpha);

        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let v0 = _mm256_loadu_pd(sp.add(i));
                let v1 = _mm256_loadu_pd(sp.add(i + 4));
                let v2 = _mm256_loadu_pd(sp.add(i + 8));
                let v3 = _mm256_loadu_pd(sp.add(i + 12));

                _mm256_storeu_pd(wp.add(i), v0);
                _mm256_storeu_pd(wp.add(i + 4), v1);
                _mm256_storeu_pd(wp.add(i + 8), v2);
                _mm256_storeu_pd(wp.add(i + 12), v3);

                _mm256_storeu_pd(lp.add(i), _mm256_mul_pd(v0, va));
                _mm256_storeu_pd(lp.add(i + 4), _mm256_mul_pd(v1, va));
                _mm256_storeu_pd(lp.add(i + 8), _mm256_mul_pd(v2, va));
                _mm256_storeu_pd(lp.add(i + 12), _mm256_mul_pd(v3, va));
            }
            i += 16;
        }

        while i + 4 <= len {
            unsafe {
                let v0 = _mm256_loadu_pd(sp.add(i));
                _mm256_storeu_pd(wp.add(i), v0);
                _mm256_storeu_pd(lp.add(i), _mm256_mul_pd(v0, va));
            }
            i += 4;
        }

        while i < len {
            unsafe {
                let v = *sp.add(i);
                *wp.add(i) = v;
                *lp.add(i) = v * alpha;
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn apply_2x2_panel(
        c0: &mut [f64],
        c1: &mut [f64],
        inv_d11: f64,
        inv_d21: f64,
        inv_d22: f64,
        w0: &mut [f64],
        w1: &mut [f64],
    ) {
        let len = c0.len();
        let p0 = c0.as_mut_ptr();
        let p1 = c1.as_mut_ptr();
        let q0 = w0.as_mut_ptr();
        let q1 = w1.as_mut_ptr();

        let vd11 = _mm256_set1_pd(inv_d11);
        let vd21 = _mm256_set1_pd(inv_d21);
        let vd22 = _mm256_set1_pd(inv_d22);

        let mut i = 0usize;
        while i + 8 <= len {
            unsafe {
                let a0 = _mm256_loadu_pd(p0.add(i));
                let b0 = _mm256_loadu_pd(p1.add(i));
                let a1 = _mm256_loadu_pd(p0.add(i + 4));
                let b1 = _mm256_loadu_pd(p1.add(i + 4));

                _mm256_storeu_pd(q0.add(i), a0);
                _mm256_storeu_pd(q1.add(i), b0);
                _mm256_storeu_pd(q0.add(i + 4), a1);
                _mm256_storeu_pd(q1.add(i + 4), b1);

                let l0_0 = _mm256_fmadd_pd(a0, vd11, _mm256_mul_pd(b0, vd21));
                let l1_0 = _mm256_fmadd_pd(b0, vd22, _mm256_mul_pd(a0, vd21));
                let l0_1 = _mm256_fmadd_pd(a1, vd11, _mm256_mul_pd(b1, vd21));
                let l1_1 = _mm256_fmadd_pd(b1, vd22, _mm256_mul_pd(a1, vd21));

                _mm256_storeu_pd(p0.add(i), l0_0);
                _mm256_storeu_pd(p1.add(i), l1_0);
                _mm256_storeu_pd(p0.add(i + 4), l0_1);
                _mm256_storeu_pd(p1.add(i + 4), l1_1);
            }
            i += 8;
        }

        while i + 4 <= len {
            unsafe {
                let a0 = _mm256_loadu_pd(p0.add(i));
                let b0 = _mm256_loadu_pd(p1.add(i));
                _mm256_storeu_pd(q0.add(i), a0);
                _mm256_storeu_pd(q1.add(i), b0);
                _mm256_storeu_pd(
                    p0.add(i),
                    _mm256_fmadd_pd(a0, vd11, _mm256_mul_pd(b0, vd21)),
                );
                _mm256_storeu_pd(
                    p1.add(i),
                    _mm256_fmadd_pd(b0, vd22, _mm256_mul_pd(a0, vd21)),
                );
            }
            i += 4;
        }

        while i < len {
            unsafe {
                let v0 = *p0.add(i);
                let v1 = *p1.add(i);
                *q0.add(i) = v0;
                *q1.add(i) = v1;
                *p0.add(i) = v0.mul_add(inv_d11, v1 * inv_d21);
                *p1.add(i) = v1.mul_add(inv_d22, v0 * inv_d21);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn apply_2x2_panel_scaled(
        src0: &[f64],
        src1: &[f64],
        inv_s: f64,
        d_s11: f64,
        d_s21: f64,
        d_s22: f64,
        dst_l0: &mut [f64],
        dst_l1: &mut [f64],
        dst_w0: &mut [f64],
        dst_w1: &mut [f64],
    ) {
        let len = src0.len();
        let s0 = src0.as_ptr();
        let s1 = src1.as_ptr();
        let l0 = dst_l0.as_mut_ptr();
        let l1 = dst_l1.as_mut_ptr();
        let w0 = dst_w0.as_mut_ptr();
        let w1 = dst_w1.as_mut_ptr();

        let v_inv_s = _mm256_set1_pd(inv_s);
        let v_s11 = _mm256_set1_pd(d_s11);
        let v_s21 = _mm256_set1_pd(d_s21);
        let v_s22 = _mm256_set1_pd(d_s22);

        let mut i = 0usize;
        while i + 8 <= len {
            unsafe {
                let a0 = _mm256_loadu_pd(s0.add(i));
                let b0 = _mm256_loadu_pd(s1.add(i));
                let a1 = _mm256_loadu_pd(s0.add(i + 4));
                let b1 = _mm256_loadu_pd(s1.add(i + 4));

                _mm256_storeu_pd(w0.add(i), a0);
                _mm256_storeu_pd(w1.add(i), b0);
                _mm256_storeu_pd(w0.add(i + 4), a1);
                _mm256_storeu_pd(w1.add(i + 4), b1);

                let sw0_0 = _mm256_mul_pd(a0, v_inv_s);
                let sw1_0 = _mm256_mul_pd(b0, v_inv_s);
                let sw0_1 = _mm256_mul_pd(a1, v_inv_s);
                let sw1_1 = _mm256_mul_pd(b1, v_inv_s);

                _mm256_storeu_pd(
                    l0.add(i),
                    _mm256_fnmadd_pd(v_s21, sw1_0, _mm256_mul_pd(v_s22, sw0_0)),
                );
                _mm256_storeu_pd(
                    l1.add(i),
                    _mm256_fnmadd_pd(v_s21, sw0_0, _mm256_mul_pd(v_s11, sw1_0)),
                );
                _mm256_storeu_pd(
                    l0.add(i + 4),
                    _mm256_fnmadd_pd(v_s21, sw1_1, _mm256_mul_pd(v_s22, sw0_1)),
                );
                _mm256_storeu_pd(
                    l1.add(i + 4),
                    _mm256_fnmadd_pd(v_s21, sw0_1, _mm256_mul_pd(v_s11, sw1_1)),
                );
            }
            i += 8;
        }

        while i + 4 <= len {
            unsafe {
                let a0 = _mm256_loadu_pd(s0.add(i));
                let b0 = _mm256_loadu_pd(s1.add(i));
                _mm256_storeu_pd(w0.add(i), a0);
                _mm256_storeu_pd(w1.add(i), b0);
                let sw0 = _mm256_mul_pd(a0, v_inv_s);
                let sw1 = _mm256_mul_pd(b0, v_inv_s);
                _mm256_storeu_pd(
                    l0.add(i),
                    _mm256_fnmadd_pd(v_s21, sw1, _mm256_mul_pd(v_s22, sw0)),
                );
                _mm256_storeu_pd(
                    l1.add(i),
                    _mm256_fnmadd_pd(v_s21, sw0, _mm256_mul_pd(v_s11, sw1)),
                );
            }
            i += 4;
        }

        while i < len {
            unsafe {
                let v1 = *s0.add(i);
                let v2 = *s1.add(i);
                *w0.add(i) = v1;
                *w1.add(i) = v2;
                let sw1 = v1 * inv_s;
                let sw2 = v2 * inv_s;
                *l0.add(i) = (-d_s21).mul_add(sw2, d_s22 * sw1);
                *l1.add(i) = (-d_s21).mul_add(sw1, d_s11 * sw2);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn left_looking_update(
        col: &mut [f64],
        l_panel: &[f64],
        w_row: &[f64],
        ld: usize,
        k: usize,
    ) {
        const MAX_K: usize = 128;
        const MB: usize = 512;

        let m = col.len();
        let col_ptr = col.as_mut_ptr();
        let l_base = l_panel.as_ptr();

        let mut ptrs = [std::ptr::null::<f64>(); MAX_K];
        let mut ws = [0.0f64; MAX_K];

        let mut j_chunk = 0usize;
        while j_chunk < k {
            let j_end = (j_chunk + MAX_K).min(k);
            let mut nnz = 0usize;
            for j in j_chunk..j_end {
                let w = unsafe { *w_row.get_unchecked(j) };
                if w != 0.0 {
                    ptrs[nnz] = unsafe { l_base.add(j * ld) };
                    ws[nnz] = w;
                    nnz += 1;
                }
            }

            if nnz > 0 {
                let mut i0 = 0usize;
                while i0 < m {
                    let i1 = (i0 + MB).min(m);
                    let mut t = 0usize;

                    while t + 4 <= nnz {
                        let p0 = ptrs[t];
                        let p1 = ptrs[t + 1];
                        let p2 = ptrs[t + 2];
                        let p3 = ptrs[t + 3];
                        let w0 = _mm256_set1_pd(ws[t]);
                        let w1 = _mm256_set1_pd(ws[t + 1]);
                        let w2 = _mm256_set1_pd(ws[t + 2]);
                        let w3 = _mm256_set1_pd(ws[t + 3]);

                        let mut i = i0;
                        while i + 16 <= i1 {
                            unsafe {
                                let mut c0 = _mm256_loadu_pd(col_ptr.add(i));
                                let mut c1 = _mm256_loadu_pd(col_ptr.add(i + 4));
                                let mut c2 = _mm256_loadu_pd(col_ptr.add(i + 8));
                                let mut c3 = _mm256_loadu_pd(col_ptr.add(i + 12));

                                c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(p0.add(i)), w0, c0);
                                c1 = _mm256_fnmadd_pd(_mm256_loadu_pd(p0.add(i + 4)), w0, c1);
                                c2 = _mm256_fnmadd_pd(_mm256_loadu_pd(p0.add(i + 8)), w0, c2);
                                c3 = _mm256_fnmadd_pd(_mm256_loadu_pd(p0.add(i + 12)), w0, c3);

                                c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(p1.add(i)), w1, c0);
                                c1 = _mm256_fnmadd_pd(_mm256_loadu_pd(p1.add(i + 4)), w1, c1);
                                c2 = _mm256_fnmadd_pd(_mm256_loadu_pd(p1.add(i + 8)), w1, c2);
                                c3 = _mm256_fnmadd_pd(_mm256_loadu_pd(p1.add(i + 12)), w1, c3);

                                c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(p2.add(i)), w2, c0);
                                c1 = _mm256_fnmadd_pd(_mm256_loadu_pd(p2.add(i + 4)), w2, c1);
                                c2 = _mm256_fnmadd_pd(_mm256_loadu_pd(p2.add(i + 8)), w2, c2);
                                c3 = _mm256_fnmadd_pd(_mm256_loadu_pd(p2.add(i + 12)), w2, c3);

                                c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(p3.add(i)), w3, c0);
                                c1 = _mm256_fnmadd_pd(_mm256_loadu_pd(p3.add(i + 4)), w3, c1);
                                c2 = _mm256_fnmadd_pd(_mm256_loadu_pd(p3.add(i + 8)), w3, c2);
                                c3 = _mm256_fnmadd_pd(_mm256_loadu_pd(p3.add(i + 12)), w3, c3);

                                _mm256_storeu_pd(col_ptr.add(i), c0);
                                _mm256_storeu_pd(col_ptr.add(i + 4), c1);
                                _mm256_storeu_pd(col_ptr.add(i + 8), c2);
                                _mm256_storeu_pd(col_ptr.add(i + 12), c3);
                            }
                            i += 16;
                        }
                        while i + 4 <= i1 {
                            unsafe {
                                let mut c0 = _mm256_loadu_pd(col_ptr.add(i));
                                c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(p0.add(i)), w0, c0);
                                c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(p1.add(i)), w1, c0);
                                c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(p2.add(i)), w2, c0);
                                c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(p3.add(i)), w3, c0);
                                _mm256_storeu_pd(col_ptr.add(i), c0);
                            }
                            i += 4;
                        }
                        while i < i1 {
                            unsafe {
                                let mut acc = *col_ptr.add(i);
                                acc = (-ws[t]).mul_add(*p0.add(i), acc);
                                acc = (-ws[t + 1]).mul_add(*p1.add(i), acc);
                                acc = (-ws[t + 2]).mul_add(*p2.add(i), acc);
                                acc = (-ws[t + 3]).mul_add(*p3.add(i), acc);
                                *col_ptr.add(i) = acc;
                            }
                            i += 1;
                        }
                        t += 4;
                    }

                    if t < nnz {
                        let rem_k = nnz - t;
                        let mut i = i0;
                        while i + 16 <= i1 {
                            unsafe {
                                let mut c0 = _mm256_loadu_pd(col_ptr.add(i));
                                let mut c1 = _mm256_loadu_pd(col_ptr.add(i + 4));
                                let mut c2 = _mm256_loadu_pd(col_ptr.add(i + 8));
                                let mut c3 = _mm256_loadu_pd(col_ptr.add(i + 12));
                                for r in 0..rem_k {
                                    let lp = ptrs[t + r].add(i);
                                    let wv = _mm256_set1_pd(ws[t + r]);
                                    c0 = _mm256_fnmadd_pd(_mm256_loadu_pd(lp), wv, c0);
                                    c1 = _mm256_fnmadd_pd(_mm256_loadu_pd(lp.add(4)), wv, c1);
                                    c2 = _mm256_fnmadd_pd(_mm256_loadu_pd(lp.add(8)), wv, c2);
                                    c3 = _mm256_fnmadd_pd(_mm256_loadu_pd(lp.add(12)), wv, c3);
                                }
                                _mm256_storeu_pd(col_ptr.add(i), c0);
                                _mm256_storeu_pd(col_ptr.add(i + 4), c1);
                                _mm256_storeu_pd(col_ptr.add(i + 8), c2);
                                _mm256_storeu_pd(col_ptr.add(i + 12), c3);
                            }
                            i += 16;
                        }
                        while i + 4 <= i1 {
                            unsafe {
                                let mut c0 = _mm256_loadu_pd(col_ptr.add(i));
                                for r in 0..rem_k {
                                    let wv = _mm256_set1_pd(ws[t + r]);
                                    c0 = _mm256_fnmadd_pd(
                                        _mm256_loadu_pd(ptrs[t + r].add(i)),
                                        wv,
                                        c0,
                                    );
                                }
                                _mm256_storeu_pd(col_ptr.add(i), c0);
                            }
                            i += 4;
                        }
                        while i < i1 {
                            unsafe {
                                let mut acc = *col_ptr.add(i);
                                for r in 0..rem_k {
                                    acc = (-ws[t + r]).mul_add(*ptrs[t + r].add(i), acc);
                                }
                                *col_ptr.add(i) = acc;
                            }
                            i += 1;
                        }
                    }

                    i0 = i1;
                }
            }
            j_chunk = j_end;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn axpy_sub(dst: &mut [f64], src: &[f64], alpha: f64) {
        let len = dst.len();
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let va = _mm256_set1_pd(alpha);

        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let d0 = _mm256_loadu_pd(dp.add(i));
                let d1 = _mm256_loadu_pd(dp.add(i + 4));
                let d2 = _mm256_loadu_pd(dp.add(i + 8));
                let d3 = _mm256_loadu_pd(dp.add(i + 12));

                _mm256_storeu_pd(
                    dp.add(i),
                    _mm256_fnmadd_pd(_mm256_loadu_pd(sp.add(i)), va, d0),
                );
                _mm256_storeu_pd(
                    dp.add(i + 4),
                    _mm256_fnmadd_pd(_mm256_loadu_pd(sp.add(i + 4)), va, d1),
                );
                _mm256_storeu_pd(
                    dp.add(i + 8),
                    _mm256_fnmadd_pd(_mm256_loadu_pd(sp.add(i + 8)), va, d2),
                );
                _mm256_storeu_pd(
                    dp.add(i + 12),
                    _mm256_fnmadd_pd(_mm256_loadu_pd(sp.add(i + 12)), va, d3),
                );
            }
            i += 16;
        }

        while i + 4 <= len {
            unsafe {
                let d0 = _mm256_loadu_pd(dp.add(i));
                let s0 = _mm256_loadu_pd(sp.add(i));
                _mm256_storeu_pd(dp.add(i), _mm256_fnmadd_pd(s0, va, d0));
            }
            i += 4;
        }

        while i < len {
            unsafe {
                *dp.add(i) = (-alpha).mul_add(*sp.add(i), *dp.add(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn swap_slices(a: &mut [f64], b: &mut [f64]) {
        let len = a.len();
        let ap = a.as_mut_ptr();
        let bp = b.as_mut_ptr();

        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let a0 = _mm256_loadu_pd(ap.add(i));
                let b0 = _mm256_loadu_pd(bp.add(i));
                let a1 = _mm256_loadu_pd(ap.add(i + 4));
                let b1 = _mm256_loadu_pd(bp.add(i + 4));
                let a2 = _mm256_loadu_pd(ap.add(i + 8));
                let b2 = _mm256_loadu_pd(bp.add(i + 8));
                let a3 = _mm256_loadu_pd(ap.add(i + 12));
                let b3 = _mm256_loadu_pd(bp.add(i + 12));

                _mm256_storeu_pd(ap.add(i), b0);
                _mm256_storeu_pd(bp.add(i), a0);
                _mm256_storeu_pd(ap.add(i + 4), b1);
                _mm256_storeu_pd(bp.add(i + 4), a1);
                _mm256_storeu_pd(ap.add(i + 8), b2);
                _mm256_storeu_pd(bp.add(i + 8), a2);
                _mm256_storeu_pd(ap.add(i + 12), b3);
                _mm256_storeu_pd(bp.add(i + 12), a3);
            }
            i += 16;
        }

        while i + 4 <= len {
            unsafe {
                let a0 = _mm256_loadu_pd(ap.add(i));
                let b0 = _mm256_loadu_pd(bp.add(i));
                _mm256_storeu_pd(ap.add(i), b0);
                _mm256_storeu_pd(bp.add(i), a0);
            }
            i += 4;
        }

        while i < len {
            unsafe {
                std::ptr::swap(ap.add(i), bp.add(i));
            }
            i += 1;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn check_1x1_bound(slice: &[f64], inv_d: f64, max_l: f64) -> bool {
        let len = slice.len();
        let ptr = slice.as_ptr();
        let abs_mask = _mm256_set1_pd(f64::from_bits(ABS_MASK_BITS));
        let v_inv = _mm256_set1_pd(inv_d);
        let v_max = _mm256_set1_pd(max_l);

        let mut i = 0usize;
        while i + 16 <= len {
            unsafe {
                let l0 = _mm256_and_pd(_mm256_mul_pd(_mm256_loadu_pd(ptr.add(i)), v_inv), abs_mask);
                let l1 = _mm256_and_pd(
                    _mm256_mul_pd(_mm256_loadu_pd(ptr.add(i + 4)), v_inv),
                    abs_mask,
                );
                let l2 = _mm256_and_pd(
                    _mm256_mul_pd(_mm256_loadu_pd(ptr.add(i + 8)), v_inv),
                    abs_mask,
                );
                let l3 = _mm256_and_pd(
                    _mm256_mul_pd(_mm256_loadu_pd(ptr.add(i + 12)), v_inv),
                    abs_mask,
                );

                let f0 = _mm256_cmp_pd::<_CMP_NLE_UQ>(l0, v_max);
                let f1 = _mm256_cmp_pd::<_CMP_NLE_UQ>(l1, v_max);
                let f2 = _mm256_cmp_pd::<_CMP_NLE_UQ>(l2, v_max);
                let f3 = _mm256_cmp_pd::<_CMP_NLE_UQ>(l3, v_max);
                let any = _mm256_or_pd(_mm256_or_pd(f0, f1), _mm256_or_pd(f2, f3));
                if _mm256_movemask_pd(any) != 0 {
                    return false;
                }
            }
            i += 16;
        }

        while i + 4 <= len {
            unsafe {
                let l0 = _mm256_and_pd(_mm256_mul_pd(_mm256_loadu_pd(ptr.add(i)), v_inv), abs_mask);
                if _mm256_movemask_pd(_mm256_cmp_pd::<_CMP_NLE_UQ>(l0, v_max)) != 0 {
                    return false;
                }
            }
            i += 4;
        }

        while i < len {
            let v = unsafe { *ptr.add(i) } * inv_d;
            if !v.is_finite() || v.abs() > max_l {
                return false;
            }
            i += 1;
        }
        true
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn check_2x2_bound(
        col_p: &[f64],
        col_q: &[f64],
        inv_s: f64,
        d_s11: f64,
        d_s21: f64,
        d_s22: f64,
        max_l: f64,
    ) -> bool {
        let len = col_p.len();
        let pp = col_p.as_ptr();
        let qp = col_q.as_ptr();
        let abs_mask = _mm256_set1_pd(f64::from_bits(ABS_MASK_BITS));
        let v_inv_s = _mm256_set1_pd(inv_s);
        let v_s11 = _mm256_set1_pd(d_s11);
        let v_s21 = _mm256_set1_pd(d_s21);
        let v_s22 = _mm256_set1_pd(d_s22);
        let v_max = _mm256_set1_pd(max_l);

        let mut i = 0usize;
        while i + 8 <= len {
            unsafe {
                let sw0_0 = _mm256_mul_pd(_mm256_loadu_pd(pp.add(i)), v_inv_s);
                let sw1_0 = _mm256_mul_pd(_mm256_loadu_pd(qp.add(i)), v_inv_s);
                let sw0_1 = _mm256_mul_pd(_mm256_loadu_pd(pp.add(i + 4)), v_inv_s);
                let sw1_1 = _mm256_mul_pd(_mm256_loadu_pd(qp.add(i + 4)), v_inv_s);

                let l0_0 = _mm256_and_pd(
                    _mm256_fnmadd_pd(v_s21, sw1_0, _mm256_mul_pd(v_s22, sw0_0)),
                    abs_mask,
                );
                let l1_0 = _mm256_and_pd(
                    _mm256_fnmadd_pd(v_s21, sw0_0, _mm256_mul_pd(v_s11, sw1_0)),
                    abs_mask,
                );
                let l0_1 = _mm256_and_pd(
                    _mm256_fnmadd_pd(v_s21, sw1_1, _mm256_mul_pd(v_s22, sw0_1)),
                    abs_mask,
                );
                let l1_1 = _mm256_and_pd(
                    _mm256_fnmadd_pd(v_s21, sw0_1, _mm256_mul_pd(v_s11, sw1_1)),
                    abs_mask,
                );

                let f0 = _mm256_cmp_pd::<_CMP_NLE_UQ>(l0_0, v_max);
                let f1 = _mm256_cmp_pd::<_CMP_NLE_UQ>(l1_0, v_max);
                let f2 = _mm256_cmp_pd::<_CMP_NLE_UQ>(l0_1, v_max);
                let f3 = _mm256_cmp_pd::<_CMP_NLE_UQ>(l1_1, v_max);
                let any = _mm256_or_pd(_mm256_or_pd(f0, f1), _mm256_or_pd(f2, f3));
                if _mm256_movemask_pd(any) != 0 {
                    return false;
                }
            }
            i += 8;
        }

        while i + 4 <= len {
            unsafe {
                let sw0 = _mm256_mul_pd(_mm256_loadu_pd(pp.add(i)), v_inv_s);
                let sw1 = _mm256_mul_pd(_mm256_loadu_pd(qp.add(i)), v_inv_s);
                let l0 = _mm256_and_pd(
                    _mm256_fnmadd_pd(v_s21, sw1, _mm256_mul_pd(v_s22, sw0)),
                    abs_mask,
                );
                let l1 = _mm256_and_pd(
                    _mm256_fnmadd_pd(v_s21, sw0, _mm256_mul_pd(v_s11, sw1)),
                    abs_mask,
                );
                let any = _mm256_or_pd(
                    _mm256_cmp_pd::<_CMP_NLE_UQ>(l0, v_max),
                    _mm256_cmp_pd::<_CMP_NLE_UQ>(l1, v_max),
                );
                if _mm256_movemask_pd(any) != 0 {
                    return false;
                }
            }
            i += 4;
        }

        while i < len {
            unsafe {
                let sw1 = *pp.add(i) * inv_s;
                let sw2 = *qp.add(i) * inv_s;
                let l1 = (-d_s21).mul_add(sw2, d_s22 * sw1);
                let l2 = (-d_s21).mul_add(sw1, d_s11 * sw2);
                if !l1.is_finite() || !l2.is_finite() || l1.abs() > max_l || l2.abs() > max_l {
                    return false;
                }
            }
            i += 1;
        }
        true
    }
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic PRNG (xorshift64*) producing values in [-1.0, 1.0].
    fn fill_pseudo_random(len: usize, mut seed: u64) -> Vec<f64> {
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            seed ^= seed >> 12;
            seed ^= seed << 25;
            seed ^= seed >> 27;
            let v = seed.wrapping_mul(0x2545_F491_4F6C_DD1D);
            let f = ((v >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
            out.push(2.0 * f - 1.0);
        }
        out
    }

    fn naive_rect_sub(
        m: usize,
        n: usize,
        k: usize,
        a: &[f64],
        lda: usize,
        b: &[f64],
        ldb: usize,
        c: &mut [f64],
        ldc: usize,
    ) {
        for j in 0..n {
            for i in 0..m {
                let mut sum = 0.0f64;
                for p in 0..k {
                    sum += a[p * lda + i] * b[p * ldb + j];
                }
                c[j * ldc + i] -= sum;
            }
        }
    }

    fn naive_lower_sub(
        m: usize,
        k: usize,
        a: &[f64],
        lda: usize,
        b: &[f64],
        ldb: usize,
        c: &mut [f64],
        ldc: usize,
    ) {
        for j in 0..m {
            for i in j..m {
                let mut sum = 0.0f64;
                for p in 0..k {
                    sum += a[p * lda + i] * b[p * ldb + j];
                }
                c[j * ldc + i] -= sum;
            }
        }
    }

    fn naive_lower_sub_tile(
        i0: usize,
        i1: usize,
        j0: usize,
        j1: usize,
        k: usize,
        a: &[f64],
        lda: usize,
        b: &[f64],
        ldb: usize,
        c: &mut [f64],
        ldc: usize,
    ) {
        for j in j0..j1 {
            let start = i0.max(j);
            for i in start..i1 {
                let mut sum = 0.0f64;
                for p in 0..k {
                    sum += a[p * lda + i] * b[p * ldb + j];
                }
                c[j * ldc + i] -= sum;
            }
        }
    }

    fn available_levels() -> Vec<SimdLevel> {
        let mut levels = vec![SimdLevel::Scalar];
        match active_simd_level() {
            SimdLevel::Avx512 => {
                levels.push(SimdLevel::Avx2);
                levels.push(SimdLevel::Avx512);
            }
            SimdLevel::Avx2 => {
                levels.push(SimdLevel::Avx2);
            }
            #[cfg(target_arch = "aarch64")]
            SimdLevel::Neon => levels.push(SimdLevel::Neon),
            SimdLevel::Scalar => {}
        }
        levels
    }

    fn assert_close(actual: &[f64], expected: &[f64], tol: f64, ctx: &str) {
        assert_eq!(actual.len(), expected.len(), "{ctx}: len mismatch");
        let mut max_err = 0.0f64;
        let mut max_idx = 0usize;
        for (idx, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            if e.is_nan() {
                assert!(a.is_nan(), "{ctx}: expected NaN sentinel at {idx}, got {a}");
                continue;
            }
            let err = (a - e).abs();
            if err > max_err {
                max_err = err;
                max_idx = idx;
            }
        }
        assert!(
            max_err <= tol,
            "{ctx}: max abs error {max_err:.3e} > {tol:.3e} at idx {max_idx} (actual={}, expected={})",
            actual[max_idx],
            expected[max_idx]
        );
    }

    #[test]
    fn test_rect_sub_dimensions_and_strides() {
        let dims = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 65, 127,
            128, 129, 137, 240, 241, 257,
        ];
        let ks = [0, 1, 2, 3, 4, 5, 7, 15, 64, 128, 133, 256, 261];
        let levels = available_levels();

        for (di, &m) in dims.iter().enumerate() {
            let n = dims[(di * 7 + 3) % dims.len()];
            let k = ks[(di * 5 + 1) % ks.len()];

            let lda = m + (di % 5);
            let ldb = n + ((di + 2) % 5);
            let ldc = m + ((di + 3) % 7);

            let a = fill_pseudo_random(lda.saturating_mul(k).max(1), 0x1111 + di as u64);
            let b = fill_pseudo_random(ldb.saturating_mul(k).max(1), 0x2222 + di as u64);
            let c_init = fill_pseudo_random(ldc.saturating_mul(n).max(1), 0x3333 + di as u64);

            let mut c_ref = c_init.clone();
            naive_rect_sub(m, n, k, &a, lda, &b, ldb, &mut c_ref, ldc);

            for &level in &levels {
                let mut c_got = c_init.clone();
                gemm_nt_rect_sub_with_level(level, m, n, k, &a, lda, &b, ldb, &mut c_got, ldc);
                let tol = 1e-13;
                assert_close(
                    &c_got,
                    &c_ref,
                    tol,
                    &format!("rect {level:?} m={m} n={n} k={k} lda={lda} ldb={ldb} ldc={ldc}"),
                );
            }
        }

        // Exhaustive small-front unpacked fast-path + crossover check (m = 1..=26, n = 1..=10)
        for m in 1..=26 {
            for n in 1..=10 {
                for &k in &[1usize, 2, 3, 5, 17] {
                    let a = fill_pseudo_random(m * k, (m * 100 + n * 10 + k) as u64 + 7);
                    let b = fill_pseudo_random(n * k, (m * 200 + n * 20 + k) as u64 + 13);
                    let c_init = fill_pseudo_random(m * n, (m * 300 + n * 30 + k) as u64 + 19);
                    let mut c_ref = c_init.clone();
                    naive_rect_sub(m, n, k, &a, m, &b, n, &mut c_ref, m);

                    for &level in &levels {
                        let mut c_got = c_init.clone();
                        gemm_nt_rect_sub_with_level(level, m, n, k, &a, m, &b, n, &mut c_got, m);
                        assert_close(
                            &c_got,
                            &c_ref,
                            1e-13,
                            &format!("small rect {level:?} m={m} n={n} k={k}"),
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_lower_sub_and_upper_triangle_untouched() {
        let dims = [
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 23, 24, 25, 31, 32, 33, 47, 48, 49, 63, 64,
            65, 127, 128, 129, 137, 240, 241, 257,
        ];
        let ks = [0, 1, 2, 3, 4, 7, 16, 33, 128, 135, 256, 261];
        let levels = available_levels();

        for (di, &m) in dims.iter().enumerate() {
            for &k in &[ks[di % ks.len()], ks[(di + 3) % ks.len()], 1, 2, 3] {
                let lda = m + (di % 4);
                let ldb = m + ((di + 1) % 4);
                let ldc = m + ((di + 2) % 5);

                let a =
                    fill_pseudo_random(lda.saturating_mul(k).max(1), 0xAAA0 + (di * 17 + k) as u64);
                let b =
                    fill_pseudo_random(ldb.saturating_mul(k).max(1), 0xBBB0 + (di * 19 + k) as u64);
                let mut c_init =
                    fill_pseudo_random(ldc.saturating_mul(m).max(1), 0xCCC0 + (di * 23 + k) as u64);

                for j in 0..m {
                    for i in 0..j {
                        c_init[j * ldc + i] = f64::NAN;
                    }
                }

                let mut c_ref = c_init.clone();
                naive_lower_sub(m, k, &a, lda, &b, ldb, &mut c_ref, ldc);

                for &level in &levels {
                    let mut c_got = c_init.clone();
                    gemm_nt_lower_sub_with_level(level, m, k, &a, lda, &b, ldb, &mut c_got, ldc);
                    assert_close(
                        &c_got,
                        &c_ref,
                        1e-13,
                        &format!("lower {level:?} m={m} k={k} lda={lda} ldb={ldb} ldc={ldc}"),
                    );
                }
            }
        }
    }

    #[test]
    fn test_misaligned_slices_rect_and_lower() {
        let levels = available_levels();
        for &(m, n, k) in &[
            (7, 5, 9),
            (24, 24, 13),
            (25, 19, 17),
            (73, 55, 67),
            (137, 131, 129),
        ] {
            let lda = m + 1;
            let ldb = n + 1;
            let ldc = m + 1;
            let a_raw = fill_pseudo_random(lda * k + 3, 0x5100 + m as u64);
            let b_raw = fill_pseudo_random(ldb * k + 3, 0x5200 + n as u64);
            let c_raw = fill_pseudo_random(ldc * n + 3, 0x5300 + k as u64);

            // Offset by +1 f64 (8 bytes) from heap base to stress unaligned loads/stores.
            let a = &a_raw[1..];
            let b = &b_raw[1..];
            let c_init = &c_raw[1..];

            let mut c_ref = c_init.to_vec();
            naive_rect_sub(m, n, k, a, lda, b, ldb, &mut c_ref, ldc);
            for &level in &levels {
                let mut c_got = c_init.to_vec();
                gemm_nt_rect_sub_with_level(level, m, n, k, a, lda, b, ldb, &mut c_got, ldc);
                assert_close(
                    &c_got,
                    &c_ref,
                    1e-13,
                    &format!("misaligned rect {level:?} {m}x{n}x{k}"),
                );
            }

            let b_sq_raw = fill_pseudo_random(lda * k + 3, 0x5400 + m as u64);
            let mut c_sq_raw = fill_pseudo_random(ldc * m + 3, 0x5500 + m as u64);
            for j in 0..m {
                for i in 0..j {
                    c_sq_raw[1 + j * ldc + i] = f64::NAN;
                }
            }
            let b_sq = &b_sq_raw[1..];
            let c_sq_init = &c_sq_raw[1..];
            let mut c_sq_ref = c_sq_init.to_vec();
            naive_lower_sub(m, k, a, lda, b_sq, lda, &mut c_sq_ref, ldc);
            for &level in &levels {
                let mut c_sq_got = c_sq_init.to_vec();
                gemm_nt_lower_sub_with_level(level, m, k, a, lda, b_sq, lda, &mut c_sq_got, ldc);
                assert_close(
                    &c_sq_got,
                    &c_sq_ref,
                    1e-13,
                    &format!("misaligned lower {level:?} {m}x{k}"),
                );
            }
        }
    }

    #[test]
    fn test_lower_sub_tile_2d_partition_and_isolation() {
        let levels = available_levels();

        for &(m, k, tile_h, tile_w) in &[
            (137, 67, 29, 23),
            (128, 129, 32, 32),
            (65, 1, 17, 13),
            (65, 2, 19, 11),
            (37, 19, 7, 13),
            (24, 15, 8, 6),
            (17, 11, 5, 5),
            (1, 3, 1, 1),
        ] {
            let lda = m + 3;
            let ldb = m + 5;
            let ldc = m + 7;

            let a = fill_pseudo_random(lda * k, (m * 31 + k) as u64);
            let b = fill_pseudo_random(ldb * k, (m * 37 + k) as u64);
            let mut c_init = fill_pseudo_random(ldc * m, (m * 41 + k) as u64);
            for j in 0..m {
                for i in 0..j {
                    c_init[j * ldc + i] = f64::NAN;
                }
            }

            let mut c_ref = c_init.clone();
            naive_lower_sub(m, k, &a, lda, &b, ldb, &mut c_ref, ldc);

            for &level in &levels {
                let mut c_tiled = c_init.clone();
                let mut i0 = 0;
                while i0 < m {
                    let i1 = (i0 + tile_h).min(m);
                    let mut j0 = 0;
                    while j0 < m {
                        let j1 = (j0 + tile_w).min(m);
                        gemm_nt_lower_sub_tile_with_level(
                            level,
                            i0,
                            i1,
                            j0,
                            j1,
                            k,
                            &a,
                            lda,
                            &b,
                            ldb,
                            &mut c_tiled,
                            ldc,
                        );
                        j0 = j1;
                    }
                    i0 = i1;
                }

                assert_close(
                    &c_tiled,
                    &c_ref,
                    1e-13,
                    &format!("2d tiled {level:?} m={m} k={k} tile={tile_h}x{tile_w}"),
                );
            }
        }

        let m = 73;
        let k = 25;
        let lda = m + 2;
        let ldb = m + 3;
        let ldc = m + 4;
        let a = fill_pseudo_random(lda * k, 9001);
        let b = fill_pseudo_random(ldb * k, 9002);
        let c_init = fill_pseudo_random(ldc * m, 9003);

        let tile_cases = [
            (0, 73, 0, 73),
            (10, 45, 0, 10),
            (0, 10, 10, 45),
            (15, 50, 5, 40),
            (20, 40, 25, 60),
            (17, 17, 5, 20),
            (5, 20, 17, 17),
        ];

        for &(i0, i1, j0, j1) in &tile_cases {
            let mut c_ref = c_init.clone();
            naive_lower_sub_tile(i0, i1, j0, j1, k, &a, lda, &b, ldb, &mut c_ref, ldc);

            for &level in &levels {
                let mut c_got = c_init.clone();
                gemm_nt_lower_sub_tile_with_level(
                    level, i0, i1, j0, j1, k, &a, lda, &b, ldb, &mut c_got, ldc,
                );
                assert_close(
                    &c_got,
                    &c_ref,
                    1e-13,
                    &format!("single tile {level:?} [{i0}..{i1}) x [{j0}..{j1})"),
                );

                for j in 0..m {
                    for i in 0..m {
                        let in_tile = i >= i0 && i < i1 && j >= j0 && j < j1 && i >= j;
                        if !in_tile {
                            assert_eq!(
                                c_got[j * ldc + i].to_bits(),
                                c_init[j * ldc + i].to_bits(),
                                "outside tile modified at ({i}, {j}) for [{i0}..{i1}) x [{j0}..{j1})"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_parallel_lower_and_rect_sub() {
        let levels = available_levels();
        let pool1 = DagThreadPool::new(1);
        let pool4 = DagThreadPool::new(4);
        let pool8 = DagThreadPool::new(8);

        for &(m, k) in &[
            (0usize, 16usize),
            (1, 5),
            (17, 9),
            (24, 13),
            (25, 19),
            (32, 7),
            (48, 33),
            (65, 64),
            (137, 129),
            (257, 261),
            (260, 1),
            (260, 2),
        ] {
            let lda = m + 3;
            let ldb = m + 5;
            let ldc = m + 7;
            let a = fill_pseudo_random(lda.saturating_mul(k).max(1), 0x7100 + (m * 7 + k) as u64);
            let b = fill_pseudo_random(ldb.saturating_mul(k).max(1), 0x7200 + (m * 11 + k) as u64);
            let mut c_init =
                fill_pseudo_random(ldc.saturating_mul(m).max(1), 0x7300 + (m * 13 + k) as u64);
            for j in 0..m {
                for i in 0..j {
                    c_init[j * ldc + i] = f64::NAN;
                }
            }

            let mut c_ref = c_init.clone();
            naive_lower_sub(m, k, &a, lda, &b, ldb, &mut c_ref, ldc);

            for &level in &levels {
                for pool in [&pool1, &pool4, &pool8] {
                    let mut c_got = c_init.clone();
                    gemm_nt_lower_sub_par_with_level(
                        level, m, k, &a, lda, &b, ldb, &mut c_got, ldc, pool,
                    );
                    assert_close(
                        &c_got,
                        &c_ref,
                        1e-13,
                        &format!("par lower {level:?} T={} m={m} k={k}", pool.num_threads()),
                    );
                }
            }
        }

        // Parallel rectangular GEMM parity
        for &(m, n, k) in &[
            (24, 30, 13),
            (65, 53, 67),
            (137, 149, 261),
            (260, 260, 1),
            (260, 260, 2),
        ] {
            let lda = m + 2;
            let ldb = n + 3;
            let ldc = m + 4;
            let a = fill_pseudo_random(lda * k, 0x8100 + m as u64);
            let b = fill_pseudo_random(ldb * k, 0x8200 + n as u64);
            let c_init = fill_pseudo_random(ldc * n, 0x8300 + k as u64);

            let mut c_ref = c_init.clone();
            naive_rect_sub(m, n, k, &a, lda, &b, ldb, &mut c_ref, ldc);

            for &level in &levels {
                let mut c_got = c_init.clone();
                gemm_nt_rect_sub_par_with_level(
                    level, m, n, k, &a, lda, &b, ldb, &mut c_got, ldc, &pool8,
                );
                assert_close(
                    &c_got,
                    &c_ref,
                    1e-13,
                    &format!("par rect {level:?} m={m} n={n} k={k}"),
                );
            }
        }
    }

    #[test]
    fn test_public_api_matches_naive() {
        let m = 137;
        let n = 131;
        let k = 261;
        let a = fill_pseudo_random(m * k, 42);
        let b_rect = fill_pseudo_random(n * k, 43);
        let b_sq = fill_pseudo_random(m * k, 44);
        let pool = DagThreadPool::new(4);

        let c_rect_init = fill_pseudo_random(m * n, 45);
        let mut c_rect_ref = c_rect_init.clone();
        let mut c_rect_got = c_rect_init.clone();
        let mut c_rect_par = c_rect_init.clone();
        naive_rect_sub(m, n, k, &a, m, &b_rect, n, &mut c_rect_ref, m);
        gemm_nt_rect_sub(m, n, k, &a, m, &b_rect, n, &mut c_rect_got, m);
        gemm_nt_rect_sub_par(m, n, k, &a, m, &b_rect, n, &mut c_rect_par, m, &pool);
        assert_close(&c_rect_got, &c_rect_ref, 1e-13, "public gemm_nt_rect_sub");
        assert_close(
            &c_rect_par,
            &c_rect_ref,
            1e-13,
            "public gemm_nt_rect_sub_par",
        );

        let mut c_low_init = fill_pseudo_random(m * m, 46);
        for j in 0..m {
            for i in 0..j {
                c_low_init[j * m + i] = f64::NAN;
            }
        }
        let mut c_low_ref = c_low_init.clone();
        let mut c_low_got = c_low_init.clone();
        let mut c_low_par = c_low_init.clone();
        naive_lower_sub(m, k, &a, m, &b_sq, m, &mut c_low_ref, m);
        gemm_nt_lower_sub(m, k, &a, m, &b_sq, m, &mut c_low_got, m);
        gemm_nt_lower_sub_par(m, k, &a, m, &b_sq, m, &mut c_low_par, m, &pool);
        assert_close(&c_low_got, &c_low_ref, 1e-13, "public gemm_nt_lower_sub");
        assert_close(
            &c_low_par,
            &c_low_ref,
            1e-13,
            "public gemm_nt_lower_sub_par",
        );

        let mut c_tile_ref = c_low_init.clone();
        let mut c_tile_got = c_low_init.clone();
        naive_lower_sub_tile(19, 113, 11, 97, k, &a, m, &b_sq, m, &mut c_tile_ref, m);
        gemm_nt_lower_sub_tile(19, 113, 11, 97, k, &a, m, &b_sq, m, &mut c_tile_got, m);
        assert_close(
            &c_tile_got,
            &c_tile_ref,
            1e-13,
            "public gemm_nt_lower_sub_tile",
        );
    }

    #[test]
    fn test_b06_simd_panel_ops_cross_isa_parity() {
        let levels = available_levels();

        // 1. argmax_abs & max_abs: random, ties, NaN, all-NaN, +/-Inf, -0.0, len <= 128 and > 128
        for &len in &[
            0usize, 1, 3, 7, 8, 9, 15, 16, 31, 32, 33, 127, 128, 129, 257,
        ] {
            let mut v = fill_pseudo_random(len, 0x9100 + len as u64);
            if len > 10 {
                v[len / 3] = f64::NAN;
                v[len - 1] = -v[2].abs(); // tie after earlier index
                v[2] = v[len - 1].abs();
            }
            let (ref_idx, ref_val) = simd_argmax_abs_with_level(SimdLevel::Scalar, &v);
            let ref_max = simd_max_abs_with_level(SimdLevel::Scalar, &v);
            for &level in &levels {
                let (idx, val) = simd_argmax_abs_with_level(level, &v);
                assert_eq!(idx, ref_idx, "argmax idx mismatch {level:?} len={len}");
                assert_eq!(
                    val.to_bits(),
                    ref_val.to_bits(),
                    "argmax val mismatch {level:?} len={len}"
                );
                let mx = simd_max_abs_with_level(level, &v);
                assert_eq!(
                    mx.to_bits(),
                    ref_max.to_bits(),
                    "max_abs mismatch {level:?} len={len}"
                );
            }
        }

        // All-NaN and +/-Inf edge cases
        let all_nan = vec![f64::NAN; 40];
        let with_inf = vec![1.0, f64::NAN, f64::NEG_INFINITY, 5.0, f64::INFINITY, -0.0];
        for &level in &levels {
            assert_eq!(simd_argmax_abs_with_level(level, &all_nan), (0, 0.0));
            assert_eq!(simd_max_abs_with_level(level, &all_nan), 0.0);
            assert_eq!(
                simd_argmax_abs_with_level(level, &with_inf),
                (2, f64::INFINITY)
            );
            assert_eq!(simd_max_abs_with_level(level, &with_inf), f64::INFINITY);
        }

        // 2. scale_and_copy (bit-exact across all backends)
        for &len in &[0usize, 1, 7, 8, 15, 31, 32, 37, 133] {
            let src = fill_pseudo_random(len, 0x9200 + len as u64);
            let alpha = -0.375;
            let mut l_ref = vec![0.0; len];
            let mut w_ref = vec![0.0; len];
            simd_scale_and_copy_with_level(SimdLevel::Scalar, &src, alpha, &mut l_ref, &mut w_ref);
            for &level in &levels {
                let mut l_got = vec![0.0; len];
                let mut w_got = vec![0.0; len];
                simd_scale_and_copy_with_level(level, &src, alpha, &mut l_got, &mut w_got);
                for i in 0..len {
                    assert_eq!(l_got[i].to_bits(), l_ref[i].to_bits());
                    assert_eq!(w_got[i].to_bits(), w_ref[i].to_bits());
                }
            }
        }

        // 3. apply_2x2_panel & apply_2x2_panel_scaled
        for &len in &[0usize, 1, 5, 8, 16, 23, 73] {
            let c0_init = fill_pseudo_random(len, 0x9300 + len as u64);
            let c1_init = fill_pseudo_random(len, 0x9400 + len as u64);
            let (id11, id21, id22) = (0.7, -0.25, 1.3);
            let mut c0_ref = c0_init.clone();
            let mut c1_ref = c1_init.clone();
            let mut w0_ref = vec![0.0; len];
            let mut w1_ref = vec![0.0; len];
            simd_apply_2x2_panel_with_level(
                SimdLevel::Scalar,
                &mut c0_ref,
                &mut c1_ref,
                id11,
                id21,
                id22,
                &mut w0_ref,
                &mut w1_ref,
            );
            for &level in &levels {
                let mut c0_got = c0_init.clone();
                let mut c1_got = c1_init.clone();
                let mut w0_got = vec![0.0; len];
                let mut w1_got = vec![0.0; len];
                simd_apply_2x2_panel_with_level(
                    level,
                    &mut c0_got,
                    &mut c1_got,
                    id11,
                    id21,
                    id22,
                    &mut w0_got,
                    &mut w1_got,
                );
                assert_close(&c0_got, &c0_ref, 1e-14, &format!("2x2 c0 {level:?}"));
                assert_close(&c1_got, &c1_ref, 1e-14, &format!("2x2 c1 {level:?}"));
                assert_eq!(w0_got, w0_ref);
                assert_eq!(w1_got, w1_ref);
            }

            let mut l0_ref = vec![0.0; len];
            let mut l1_ref = vec![0.0; len];
            let mut sw0_ref = vec![0.0; len];
            let mut sw1_ref = vec![0.0; len];
            simd_apply_2x2_panel_scaled_with_level(
                SimdLevel::Scalar,
                &c0_init,
                &c1_init,
                0.5,
                0.8,
                -0.3,
                1.2,
                &mut l0_ref,
                &mut l1_ref,
                &mut sw0_ref,
                &mut sw1_ref,
            );
            for &level in &levels {
                let mut l0_got = vec![0.0; len];
                let mut l1_got = vec![0.0; len];
                let mut sw0_got = vec![0.0; len];
                let mut sw1_got = vec![0.0; len];
                simd_apply_2x2_panel_scaled_with_level(
                    level,
                    &c0_init,
                    &c1_init,
                    0.5,
                    0.8,
                    -0.3,
                    1.2,
                    &mut l0_got,
                    &mut l1_got,
                    &mut sw0_got,
                    &mut sw1_got,
                );
                assert_close(&l0_got, &l0_ref, 1e-14, &format!("2x2s l0 {level:?}"));
                assert_close(&l1_got, &l1_ref, 1e-14, &format!("2x2s l1 {level:?}"));
                assert_eq!(sw0_got, sw0_ref);
                assert_eq!(sw1_got, sw1_ref);
            }
        }

        // 4. left_looking_update (both m <= 256 fast path and m > 256 2D-blocked path)
        for &(m, k) in &[(13, 5), (67, 19), (256, 33), (577, 135)] {
            let ld = m + 7;
            let l_panel = fill_pseudo_random(ld * k, 0x9500 + (m + k) as u64);
            let mut w_row = fill_pseudo_random(k, 0x9600 + k as u64);
            for j in (0..k).step_by(4) {
                w_row[j] = 0.0;
            }
            let col_init = fill_pseudo_random(m, 0x9700 + m as u64);
            let mut col_ref = col_init.clone();
            simd_left_looking_update_with_level(
                SimdLevel::Scalar,
                &mut col_ref,
                &l_panel,
                &w_row,
                ld,
                k,
            );
            for &level in &levels {
                let mut col_got = col_init.clone();
                simd_left_looking_update_with_level(level, &mut col_got, &l_panel, &w_row, ld, k);
                assert_close(
                    &col_got,
                    &col_ref,
                    1e-13,
                    &format!("left_looking {level:?} m={m} k={k}"),
                );
            }
        }

        // 5. swap_slices, axpy_sub, check_1x1_bound, check_2x2_bound
        for &len in &[0usize, 1, 7, 16, 39, 73] {
            let a_init = fill_pseudo_random(len, 0x9800 + len as u64);
            let b_init = fill_pseudo_random(len, 0x9900 + len as u64);
            for &level in &levels {
                let mut a_got = a_init.clone();
                let mut b_got = b_init.clone();
                simd_swap_slices_with_level(level, &mut a_got, &mut b_got);
                assert_eq!(a_got, b_init);
                assert_eq!(b_got, a_init);

                let mut d_ref = a_init.clone();
                let mut d_got = a_init.clone();
                simd_axpy_sub_with_level(SimdLevel::Scalar, &mut d_ref, &b_init, 0.75);
                simd_axpy_sub_with_level(level, &mut d_got, &b_init, 0.75);
                assert_close(&d_got, &d_ref, 1e-14, &format!("axpy_sub {level:?}"));
            }
        }

        let good = vec![0.5; 41];
        let mut bad_val = good.clone();
        bad_val[39] = 100.0;
        let mut bad_nan = good.clone();
        bad_nan[37] = f64::NAN;
        for &level in &levels {
            assert!(simd_check_1x1_bound(level, &good, 1.0, 10.0));
            assert!(!simd_check_1x1_bound(level, &bad_val, 1.0, 10.0));
            assert!(!simd_check_1x1_bound(level, &bad_nan, 1.0, 10.0));
            assert!(simd_check_2x2_bound(
                level, &good, &good, 1.0, 1.0, 0.1, 1.0, 10.0
            ));
            assert!(!simd_check_2x2_bound(
                level, &good, &bad_nan, 1.0, 1.0, 0.1, 1.0, 10.0
            ));
        }

        // Public wrapper smoke checks
        let (idx, val) = simd_argmax_abs(&[1.0, -5.0, 3.0]);
        assert_eq!((idx, val), (1, 5.0));
        assert_eq!(simd_max_abs(&[1.0, -5.0, 3.0]), 5.0);
    }

    #[test]
    fn test_avx512_edge_microkernels_and_unpacked_crossovers() {
        let levels = available_levels();
        // Stress all edge microkernels (24x8, 16x8, 8x8, 24x4, 16x4, 8x4), diagonal cases
        // (jg == ig, ig+8, ig+16), unpacked fast-path crossovers (m = 25..=49, k = 15..=17),
        // and multi-pass K blocking (k = 95, 96, 97, 384, 385, 520).
        let rect_cases = [
            (25, 25, 16),
            (32, 32, 16),
            (48, 48, 16),
            (48, 64, 17),
            (49, 49, 16),
            (49, 49, 17),
            (64, 64, 16),
            (64, 64, 17),
            (56, 12, 33), // 24 + 24 + 8 rows, 8 + 4 cols (hits 8x8, 24x4, 8x4)
            (64, 11, 96), // 24 + 24 + 16 rows, 8 + 3 cols (hits 16x8, 24x4, 16x4)
            (73, 19, 95), // hits kc < 96 path
            (73, 19, 97), // hits kc >= 96 spread-prefetch path
            (128, 128, 16),
            (129, 129, 16),
            (72, 24, 385), // multi-pass kc > 384
            (55, 29, 520), // multi-pass kc > 512 with partial edges
        ];
        for (idx, &(m, n, k)) in rect_cases.iter().enumerate() {
            let lda = m + 3;
            let ldb = n + 5;
            let ldc = m + 7;
            let a = fill_pseudo_random(lda * k, 0xC100 + idx as u64);
            let b = fill_pseudo_random(ldb * k, 0xC200 + idx as u64);
            let c_init = fill_pseudo_random(ldc * n, 0xC300 + idx as u64);
            let mut c_ref = c_init.clone();
            naive_rect_sub(m, n, k, &a, lda, &b, ldb, &mut c_ref, ldc);
            for &level in &levels {
                let mut c_got = c_init.clone();
                gemm_nt_rect_sub_with_level(level, m, n, k, &a, lda, &b, ldb, &mut c_got, ldc);
                assert_close(
                    &c_got,
                    &c_ref,
                    1e-12,
                    &format!("edge rect {level:?} {m}x{n}x{k}"),
                );
            }
        }

        let lower_cases = [
            (25, 16),
            (31, 15),
            (32, 16),
            (47, 17),
            (48, 16),
            (48, 33),
            (49, 16),
            (49, 17),
            (56, 33), // diagonal Case 0, 1, 2 + 8x8 edge
            (64, 16),
            (64, 96), // diagonal Case 0, 1, 2 + 16x8 edge + kc=96
            (68, 95), // partial 4-col edge + kc < 96
            (72, 97), // exact 3x24 diagonal blocks + kc > 96
            (128, 16),
            (129, 16),
            (192, 256), // dense_ldlt nested slab size
            (73, 385),  // multi-pass kc > 384
            (65, 520),  // multi-pass kc > 512
        ];
        for (idx, &(m, k)) in lower_cases.iter().enumerate() {
            let lda = m + 3;
            let ldb = m + 5;
            let ldc = m + 7;
            let a = fill_pseudo_random(lda * k, 0xD100 + idx as u64);
            let b = fill_pseudo_random(ldb * k, 0xD200 + idx as u64);
            let mut c_init = fill_pseudo_random(ldc * m, 0xD300 + idx as u64);
            for j in 0..m {
                for i in 0..j {
                    c_init[j * ldc + i] = f64::NAN;
                }
            }
            let mut c_ref = c_init.clone();
            naive_lower_sub(m, k, &a, lda, &b, ldb, &mut c_ref, ldc);
            for &level in &levels {
                let mut c_got = c_init.clone();
                gemm_nt_lower_sub_with_level(level, m, k, &a, lda, &b, ldb, &mut c_got, ldc);
                assert_close(
                    &c_got,
                    &c_ref,
                    1e-12,
                    &format!("edge lower {level:?} {m}x{k}"),
                );
            }
        }
    }

    #[test]
    fn test_clamp_simd_level_never_exceeds_active() {
        let active = active_simd_level();
        assert_eq!(clamp_simd_level(SimdLevel::Scalar), SimdLevel::Scalar);
        assert!(simd_level_rank(clamp_simd_level(SimdLevel::Avx2)) <= simd_level_rank(active));
        assert!(simd_level_rank(clamp_simd_level(SimdLevel::Avx512)) <= simd_level_rank(active));
        // Safe public entry point must never SIGILL even when requesting Avx512 on any host.
        let v = [1.0, -3.5, 2.0];
        assert_eq!(simd_argmax_abs_with_level(SimdLevel::Avx512, &v), (1, 3.5));
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn test_simd_swap_sym_lower_panics_on_oob_index() {
        let mut front = vec![0.0; 16];
        simd_swap_sym_lower(SimdLevel::Scalar, &mut front, 4, 1, 4);
    }

    #[test]
    #[should_panic(expected = "ld overflow")]
    fn test_simd_swap_sym_lower_panics_on_ld_overflow() {
        let mut front = vec![0.0; 16];
        simd_swap_sym_lower(SimdLevel::Scalar, &mut front, 1usize << 32, 0, 1);
    }
}
