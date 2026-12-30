//! Unified drop-in `libcoinhsl`-compatible HSL `MA27` + `MA57` Fortran 77 ABI shared
//! library (`native_hsl_coinhsl.dll` / `libnative_hsl_coinhsl.so` / `libnative_hsl_coinhsl.dylib`)
//! backed by `native-hsl`.
//!
//! Exports both:
//! - **HSL MA27**:
//!   - Standard double-precision Fortran 77 ABI: `ma27id_`, `ma27ad_`, `ma27bd_`, `ma27cd_`
//!   - No-underscore & uppercase double-precision aliases: `ma27id`, `ma27ad`, `ma27bd`, `ma27cd`,
//!     `MA27ID`, `MA27AD`, `MA27BD`, `MA27CD`
//!   - Single-precision (`REAL`) wrappers: `ma27i_`, `ma27a_`, `ma27b_`, `ma27c_`
//!   - Diagnostic helper: `native_hsl_ma27_active_handles`
//! - **HSL MA57**:
//!   - Standard double-precision Fortran 77 ABI: `ma57id_`, `ma57ad_`, `ma57bd_`, `ma57cd_`,
//!     `ma57dd_`, `ma57ed_`
//!   - No-underscore & uppercase double-precision aliases: `ma57id`..`ma57ed`, `MA57ID`..`MA57ED`
//!
//! Existing IPOPT, MadNLP, CasADi, JuMP, Pyomo, MATLAB, and `ctypes` binaries can load
//! `native_hsl_coinhsl.dll` via `hsllib` with zero recompilation and select either
//! `linear_solver = "ma27"` or `linear_solver = "ma57"`.
//!
//! Both solvers share a single process-wide `DagThreadPool` (configurable via
//! `NATIVE_HSL_THREADS`) and guard every FFI entry point with `std::panic::catch_unwind`.

#![allow(clippy::missing_safety_doc, clippy::too_many_arguments)]

use std::sync::OnceLock;

use native_hsl::parallel::dag_pool::DagThreadPool;

/// On Windows, pin the loaded DLL so that hosts calling `FreeLibrary(hsllib)` (such as
/// IPOPT's `FreeIpoptProblem`) do not unmap code pages while process-wide worker threads exist.
#[cfg(windows)]
fn pin_current_dll_once() {
    const GET_MODULE_HANDLE_EX_FLAG_PIN: u32 = 0x0000_0001;
    const GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS: u32 = 0x0000_0004;
    unsafe extern "system" {
        fn GetModuleHandleExW(
            dw_flags: u32,
            lp_module_name: *const core::ffi::c_void,
            ph_module: *mut *mut core::ffi::c_void,
        ) -> i32;
    }
    let mut hmod: *mut core::ffi::c_void = core::ptr::null_mut();
    unsafe {
        let _ = GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_PIN | GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS,
            global_pool as *const core::ffi::c_void,
            &mut hmod,
        );
    }
}

// The recycle mutex serializes first use. Move the final layout into
// immutable storage so concurrent solves never need the mutex to read it.
fn resolve_ordering<'a>(
    ready: &'a OnceLock<native_hsl::SymbolicAnalysis>,
    pending: &mut Option<native_hsl::SymbolicAnalysis>,
    mat: &native_hsl::SymCscMatrix,
    opts: &native_hsl::SolverOptions,
) -> Result<&'a native_hsl::SymbolicAnalysis, native_hsl::SolverError> {
    if let Some(sym) = pending {
        sym.finalize_ordering(mat, opts)?;
        return Ok(ready.get_or_init(|| pending.take().unwrap()));
    }
    Ok(ready.get().unwrap())
}

/// Shared process-wide worker thread pool reused across all MA27 and MA57 handles.
pub(crate) fn global_pool() -> &'static DagThreadPool {
    static POOL: OnceLock<DagThreadPool> = OnceLock::new();
    POOL.get_or_init(|| {
        #[cfg(windows)]
        pin_current_dll_once();
        let threads = std::env::var("NATIVE_HSL_THREADS")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        DagThreadPool::new(threads)
    })
}

// ============================================================================
// HSL MA27 Fortran 77 ABI Implementation
// ============================================================================

pub mod ma27 {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::slice;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, OnceLock};

    use native_hsl::numeric::multifrontal::{
        FactorBufferRecycle, NumericFactor, factor_multifrontal_reuse,
    };
    use native_hsl::numeric::solve::{
        SolvePlan, SolveWorkspace, solve_in_place_par_ws, solve_with_ir_par_ws,
    };
    use native_hsl::symbolic::analyze;
    use native_hsl::{SolverOptions, SymCscMatrix, SymbolicAnalysis};

    use crate::global_pool;

    /// Distinctive 32-bit magic word written to `ikeep[0]` (symbolic analysis token).
    pub(crate) const HANDLE_MAGIC: i32 = 0x4E48_27AD_u32 as i32;

    /// Distinctive 32-bit magic word written to `iw[0]` (numeric factor token).
    pub(crate) const FAC_HANDLE_MAGIC: i32 = 0x4E48_27BD_u32 as i32;

    /// Maximum number of simultaneously live MA27 symbolic/numeric handles before LRU eviction.
    const MAX_LIVE_SESSIONS: usize = 4096;

    /// Exact CoinHSL MA27ID default `ICNTL(1..30)` values.
    const DEFAULT_ICNTL: [i32; 30] = [
        6,
        6,
        0,
        2_139_062_143,
        1,
        32_639,
        32_639,
        32_639,
        32_639,
        14,
        9,
        8,
        8,
        9,
        10,
        32_639,
        32_639,
        32_639,
        32_689,
        24,
        11,
        9,
        8,
        9,
        10,
        0,
        0,
        0,
        0,
        0,
    ];

    /// Exact CoinHSL MA27ID default `CNTL(1..5)` values.
    const DEFAULT_CNTL: [f64; 5] = [0.1, 1.0, 0.0, 0.0, 0.0];

    /// Status code written to `INFO(1)` if a Rust panic is ever caught at the FFI boundary.
    const MA27_ERR_PANIC: i32 = -99;

    #[derive(Default)]
    struct Ma27RecycleBundle {
        pending: Option<SymbolicAnalysis>,
        factor_recycle: FactorBufferRecycle,
        solve_ws: SolveWorkspace,
        cached_matrix: Option<SymCscMatrix>,
        cached_solve_plan: Option<SolvePlan>,
    }

    struct Ma27SymbolicState {
        pattern_n: usize,
        saved_irn: Vec<i32>,
        saved_icn: Vec<i32>,
        pattern_col_ptr: Vec<usize>,
        pattern_row_idx: Vec<usize>,
        triplet_to_csc: Vec<u32>,
        out_of_range: usize,
        symbolic: OnceLock<SymbolicAnalysis>,
        recycle: Mutex<Ma27RecycleBundle>,
    }

    struct Ma27NumericState {
        sym: Arc<Ma27SymbolicState>,
        numeric: NumericFactor,
        cached_matrix: SymCscMatrix,
        opts: SolverOptions,
        solve_plan: OnceLock<SolvePlan>,
    }

    struct RegistrySlot<T> {
        generation: u16,
        owner_addr: usize,
        owner_end: usize,
        last_used: u64,
        value: Option<Arc<T>>,
    }

    struct HandleRegistry<T> {
        magic: i32,
        slots: Vec<RegistrySlot<T>>,
        clock: AtomicU64,
    }

    impl<T> HandleRegistry<T> {
        fn new(magic: i32) -> Self {
            Self {
                magic,
                slots: Vec::with_capacity(64),
                clock: AtomicU64::new(1),
            }
        }

        fn next_tick(&self) -> u64 {
            self.clock.fetch_add(1, Ordering::Relaxed)
        }

        fn active_count(&self) -> usize {
            self.slots.iter().filter(|s| s.value.is_some()).count()
        }

        fn decode_pair(&self, pair: [i32; 2]) -> Option<(usize, u16)> {
            if pair[0] != self.magic {
                return None;
            }
            let raw = pair[1] as u32;
            let idx = (raw & 0xFFFF) as usize;
            let epoch = ((raw >> 16) & 0xFFFF) as u16;
            if epoch == 0 {
                return None;
            }
            Some((idx, epoch))
        }

        fn encode_pair(&self, idx: usize, epoch: u16) -> [i32; 2] {
            let packed = ((epoch as u32) << 16) | ((idx as u32) & 0xFFFF);
            [self.magic, packed as i32]
        }

        fn next_generation(prev: u16) -> u16 {
            let g = prev.wrapping_add(1);
            if g == 0 { 1 } else { g }
        }

        #[inline]
        fn ranges_overlap(a0: usize, a1: usize, b0: usize, b1: usize) -> bool {
            a0 < b1 && b0 < a1
        }

        fn get(&mut self, pair: [i32; 2]) -> Option<Arc<T>> {
            let (idx, epoch) = self.decode_pair(pair)?;
            let tick = self.next_tick();
            let slot = self.slots.get_mut(idx)?;
            if slot.generation != epoch {
                return None;
            }
            let val = slot.value.as_ref()?.clone();
            slot.last_used = tick;
            Some(val)
        }

        /// Remove and return the first live entry whose caller buffer range overlaps
        /// `[owner_addr, owner_addr + byte_len)` (invalidating all overlapping dead entries).
        fn take_overlapping(&mut self, owner_addr: usize, byte_len: usize) -> Option<Arc<T>> {
            let owner_end = owner_addr.saturating_add(byte_len.max(1));
            let mut first = None;
            for slot in &mut self.slots {
                if slot.value.is_some()
                    && Self::ranges_overlap(slot.owner_addr, slot.owner_end, owner_addr, owner_end)
                {
                    slot.generation = Self::next_generation(slot.generation);
                    slot.owner_addr = 0;
                    slot.owner_end = 0;
                    let old = slot.value.take();
                    if first.is_none() {
                        first = old;
                    }
                }
            }
            first
        }

        fn insert_or_replace(
            &mut self,
            reuse_hint: Option<[i32; 2]>,
            owner_addr: usize,
            byte_len: usize,
            value: Arc<T>,
        ) -> [i32; 2] {
            let tick = self.next_tick();
            let owner_end = owner_addr.saturating_add(byte_len.max(1));

            // Reclaim any live slots whose backing memory range overlaps this caller buffer
            // (same buffer being re-analyzed/re-factored or OS-reused heap memory from a prior
            // destroyed IPOPT instance whose buffer was zero-initialized).
            let mut reclaimed_idx: Option<usize> = None;
            for (idx, slot) in self.slots.iter_mut().enumerate() {
                if slot.value.is_some()
                    && Self::ranges_overlap(slot.owner_addr, slot.owner_end, owner_addr, owner_end)
                {
                    slot.generation = Self::next_generation(slot.generation);
                    slot.owner_addr = 0;
                    slot.owner_end = 0;
                    slot.value = None;
                    if reclaimed_idx.is_none() {
                        reclaimed_idx = Some(idx);
                    }
                }
            }

            if let Some(idx) = reclaimed_idx {
                let slot = &mut self.slots[idx];
                let g = Self::next_generation(slot.generation);
                slot.generation = g;
                slot.owner_addr = owner_addr;
                slot.owner_end = owner_end;
                slot.last_used = tick;
                slot.value = Some(value);
                return self.encode_pair(idx, g);
            }

            if let Some(hint) = reuse_hint
                && let Some((idx, epoch)) = self.decode_pair(hint)
                && let Some(slot) = self.slots.get_mut(idx)
                && slot.generation == epoch
                && slot.owner_addr == owner_addr
                && slot.value.is_some()
            {
                let g = Self::next_generation(slot.generation);
                slot.generation = g;
                slot.owner_end = owner_end;
                slot.value = Some(value);
                slot.last_used = tick;
                return self.encode_pair(idx, g);
            }

            if let Some(idx) = self.slots.iter().position(|s| s.value.is_none()) {
                let slot = &mut self.slots[idx];
                let g = Self::next_generation(slot.generation);
                slot.generation = g;
                slot.owner_addr = owner_addr;
                slot.owner_end = owner_end;
                slot.last_used = tick;
                slot.value = Some(value);
                return self.encode_pair(idx, g);
            }

            if self.slots.len() < MAX_LIVE_SESSIONS {
                let idx = self.slots.len();
                self.slots.push(RegistrySlot {
                    generation: 1,
                    owner_addr,
                    owner_end,
                    last_used: tick,
                    value: Some(value),
                });
                return self.encode_pair(idx, 1);
            }

            let lru_idx = self
                .slots
                .iter()
                .enumerate()
                .min_by_key(|(_, s)| s.last_used)
                .map(|(i, _)| i)
                .unwrap_or(0);
            let slot = &mut self.slots[lru_idx];
            let g = Self::next_generation(slot.generation);
            slot.generation = g;
            slot.owner_addr = owner_addr;
            slot.owner_end = owner_end;
            slot.last_used = tick;
            slot.value = Some(value);
            self.encode_pair(lru_idx, g)
        }
    }

    fn sym_registry() -> &'static Mutex<HandleRegistry<Ma27SymbolicState>> {
        static SYM_REGISTRY: OnceLock<Mutex<HandleRegistry<Ma27SymbolicState>>> = OnceLock::new();
        SYM_REGISTRY.get_or_init(|| Mutex::new(HandleRegistry::new(HANDLE_MAGIC)))
    }

    fn fac_registry() -> &'static Mutex<HandleRegistry<Ma27NumericState>> {
        static FAC_REGISTRY: OnceLock<Mutex<HandleRegistry<Ma27NumericState>>> = OnceLock::new();
        FAC_REGISTRY.get_or_init(|| Mutex::new(HandleRegistry::new(FAC_HANDLE_MAGIC)))
    }

    #[inline]
    fn sat_i32(v: usize) -> i32 {
        v.min(i32::MAX as usize) as i32
    }

    #[inline]
    fn zero_info(info: *mut i32) {
        if !info.is_null() {
            unsafe {
                slice::from_raw_parts_mut(info, 20).fill(0);
            }
        }
    }

    #[inline]
    fn set_info_err(info: *mut i32, code: i32, detail: i32) {
        if !info.is_null() {
            unsafe {
                let s = slice::from_raw_parts_mut(info, 20);
                s.fill(0);
                s[0] = code;
                s[1] = detail;
            }
        }
    }

    #[inline]
    fn set_info_err_keep_tail(info: *mut i32, code: i32, detail: i32) {
        if !info.is_null() {
            unsafe {
                let s = slice::from_raw_parts_mut(info, 2);
                s[0] = code;
                s[1] = detail;
            }
        }
    }

    fn options_from_cntl(cntl: Option<&[f64]>) -> (SolverOptions, bool) {
        let mut opts = SolverOptions {
            small_pivot_tol: 1e-15,
            max_ir_steps: 0,
            num_threads: global_pool().num_threads(),
            ..SolverOptions::default()
        };
        let mut definite_mode = false;
        if let Some(c) = cntl {
            if !c.is_empty() && c[0].is_finite() {
                let u = c[0];
                if u < 0.0 {
                    definite_mode = true;
                    opts.pivot_threshold = (-u).clamp(1e-12, 0.5);
                } else {
                    opts.pivot_threshold = u.clamp(1e-12, 0.5);
                }
            }
            if c.len() >= 3 && c[2].is_finite() && c[2] > 0.0 {
                opts.small_pivot_tol = c[2];
            }
        }
        (opts, definite_mode)
    }

    fn build_pattern_from_fortran_triplets(
        n: usize,
        irn: &[i32],
        icn: &[i32],
    ) -> (Vec<usize>, Vec<usize>, Vec<u32>, usize) {
        let nz = irn.len();
        let mut triplet_to_csc = vec![u32::MAX; nz];
        if n == 0 || nz == 0 {
            let out_of_range = if n == 0 { nz } else { 0 };
            return (vec![0; n + 1], Vec::new(), triplet_to_csc, out_of_range);
        }

        let n_i64 = n as i64;
        let mut counts = vec![0usize; n];
        let mut out_of_range = 0usize;
        let mut valid_count = 0usize;

        for k in 0..nz {
            let r1 = irn[k] as i64;
            let c1 = icn[k] as i64;
            if r1 < 1 || r1 > n_i64 || c1 < 1 || c1 > n_i64 {
                out_of_range += 1;
                continue;
            }
            let r0 = (r1 - 1) as usize;
            let c0 = (c1 - 1) as usize;
            counts[r0.min(c0)] += 1;
            valid_count += 1;
        }

        if valid_count == 0 {
            return (vec![0; n + 1], Vec::new(), triplet_to_csc, out_of_range);
        }

        let mut raw_ptr = vec![0usize; n + 1];
        for j in 0..n {
            raw_ptr[j + 1] = raw_ptr[j] + counts[j];
        }

        let mut cursor = raw_ptr[..n].to_vec();
        let mut buckets: Vec<(usize, usize)> = vec![(0, 0); valid_count];
        for k in 0..nz {
            let r1 = irn[k] as i64;
            let c1 = icn[k] as i64;
            if r1 < 1 || r1 > n_i64 || c1 < 1 || c1 > n_i64 {
                continue;
            }
            let r0 = (r1 - 1) as usize;
            let c0 = (c1 - 1) as usize;
            let (row, col) = if r0 >= c0 { (r0, c0) } else { (c0, r0) };
            let dst = cursor[col];
            buckets[dst] = (row, k);
            cursor[col] = dst + 1;
        }

        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::with_capacity(valid_count);

        for j in 0..n {
            let start = raw_ptr[j];
            let end = raw_ptr[j + 1];
            let slice = &mut buckets[start..end];
            if slice.len() > 1 {
                slice.sort_unstable_by_key(|&(r, _)| r);
            }
            let mut idx = 0;
            while idx < slice.len() {
                let r = slice[idx].0;
                let csc_pos = row_idx.len() as u32;
                row_idx.push(r);
                triplet_to_csc[slice[idx].1] = csc_pos;
                idx += 1;
                while idx < slice.len() && slice[idx].0 == r {
                    triplet_to_csc[slice[idx].1] = csc_pos;
                    idx += 1;
                }
            }
            col_ptr[j + 1] = row_idx.len();
        }

        row_idx.shrink_to_fit();
        (col_ptr, row_idx, triplet_to_csc, out_of_range)
    }

    fn build_matrix_from_fortran_triplets(
        n: usize,
        irn: &[i32],
        icn: &[i32],
        vals: Option<&[f64]>,
    ) -> Result<(SymCscMatrix, usize), i32> {
        let (col_ptr, row_idx, triplet_to_csc, out_of_range) =
            build_pattern_from_fortran_triplets(n, irn, icn);
        let nnz_lower = row_idx.len();
        let mut clean_vals = if vals.is_some() {
            vec![0.0f64; nnz_lower]
        } else {
            vec![1.0f64; nnz_lower]
        };
        if let Some(vs) = vals {
            for (k, &dst) in triplet_to_csc.iter().enumerate() {
                if dst != u32::MAX {
                    let x = vs[k];
                    if !x.is_finite() {
                        return Err(-7);
                    }
                    clean_vals[dst as usize] += x;
                }
            }
            if clean_vals.iter().any(|v| !v.is_finite()) {
                return Err(-7);
            }
        }
        let mat = SymCscMatrix::from_lower_csc(n, col_ptr, row_idx, clean_vals).map_err(|_| -7)?;
        Ok((mat, out_of_range))
    }

    #[inline]
    fn ma27_guard<F: FnOnce()>(info: *mut i32, f: F) {
        if catch_unwind(AssertUnwindSafe(f)).is_err() {
            set_info_err(info, MA27_ERR_PANIC, 0);
        }
    }

    fn core_ma27id(icntl: *mut i32, cntl: *mut f64) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if !icntl.is_null() {
                unsafe {
                    slice::from_raw_parts_mut(icntl, 30).copy_from_slice(&DEFAULT_ICNTL);
                }
            }
            if !cntl.is_null() {
                unsafe {
                    slice::from_raw_parts_mut(cntl, 5).copy_from_slice(&DEFAULT_CNTL);
                }
            }
        }));
    }

    fn core_ma27ad(
        n_ptr: *const i32,
        nz_ptr: *const i32,
        irn_ptr: *const i32,
        icn_ptr: *const i32,
        _iw_ptr: *mut i32,
        liw_ptr: *const i32,
        ikeep_ptr: *mut i32,
        _iw1_ptr: *mut i32,
        nsteps_ptr: *mut i32,
        iflag_ptr: *const i32,
        _icntl_ptr: *const i32,
        cntl_ptr: *const f64,
        info_ptr: *mut i32,
        ops_ptr: *mut f64,
    ) {
        ma27_guard(info_ptr, || {
            zero_info(info_ptr);
            if n_ptr.is_null() || nz_ptr.is_null() || ikeep_ptr.is_null() || nsteps_ptr.is_null() {
                set_info_err(info_ptr, -1, 0);
                return;
            }

            let n_i32 = unsafe { *n_ptr };
            let nz_i32 = unsafe { *nz_ptr };
            if n_i32 < 1 {
                set_info_err(info_ptr, -1, n_i32);
                return;
            }
            if nz_i32 < 0 {
                set_info_err(info_ptr, -2, nz_i32);
                return;
            }
            if !liw_ptr.is_null() && unsafe { *liw_ptr } < 1 {
                set_info_err(info_ptr, -3, 1);
                return;
            }

            let n = n_i32 as usize;
            let nz = nz_i32 as usize;
            if nz > 0 && (irn_ptr.is_null() || icn_ptr.is_null()) {
                set_info_err(info_ptr, -2, nz_i32);
                return;
            }

            let irn = if nz == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(irn_ptr, nz) }
            };
            let icn = if nz == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(icn_ptr, nz) }
            };
            let cntl = if cntl_ptr.is_null() {
                None
            } else {
                Some(unsafe { slice::from_raw_parts(cntl_ptr, 5) })
            };
            let iflag = if iflag_ptr.is_null() {
                0
            } else {
                unsafe { *iflag_ptr }
            };

            let (opts, _) = options_from_cntl(cntl);
            let (col_ptr, row_idx, triplet_to_csc, out_of_range) =
                build_pattern_from_fortran_triplets(n, irn, icn);
            let nnz_lower = row_idx.len();
            let mat = match SymCscMatrix::from_lower_csc(
                n,
                col_ptr.clone(),
                row_idx.clone(),
                vec![1.0; nnz_lower],
            ) {
                Ok(m) => m,
                Err(_) => {
                    set_info_err(info_ptr, -7, 0);
                    return;
                }
            };

            let sym = match analyze(&mat, &opts) {
                Ok(s) => s,
                Err(_) => {
                    set_info_err(info_ptr, -7, 0);
                    return;
                }
            };

            let total_flops: f64 = sym
                .sn_parent
                .iter()
                .enumerate()
                .filter(|&(_, &p)| p < 0)
                .map(|(s, _)| sym.subtree_flops[s])
                .sum();
            let num_steps = sym.num_supernodes().max(1);

            let sym_state = Arc::new(Ma27SymbolicState {
                pattern_n: mat.n,
                saved_irn: irn.to_vec(),
                saved_icn: icn.to_vec(),
                pattern_col_ptr: col_ptr,
                pattern_row_idx: row_idx,
                triplet_to_csc,
                out_of_range,
                symbolic: OnceLock::new(),
                recycle: Mutex::new(Ma27RecycleBundle {
                    pending: Some(sym),
                    ..Default::default()
                }),
            });

            let ikeep = unsafe { slice::from_raw_parts_mut(ikeep_ptr, 3 * n) };
            let reuse_hint = if iflag == 0 {
                Some([ikeep[0], ikeep[1]])
            } else {
                None
            };
            let ikeep_bytes = (3 * n).saturating_mul(std::mem::size_of::<i32>());

            let token = {
                let mut reg = sym_registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.insert_or_replace(reuse_hint, ikeep_ptr as usize, ikeep_bytes, sym_state)
            };

            ikeep[0] = token[0];
            ikeep[1] = token[1];
            if ikeep.len() >= 3 {
                ikeep[2] = n_i32;
            }

            unsafe {
                *nsteps_ptr = sat_i32(num_steps);
                if !ops_ptr.is_null() {
                    *ops_ptr = total_flops;
                }
                if !info_ptr.is_null() {
                    let info = slice::from_raw_parts_mut(info_ptr, 20);
                    info.fill(0);
                    if out_of_range > 0 {
                        info[0] = 1;
                        info[1] = sat_i32(out_of_range);
                    }
                    let rec_la = sat_i32(nz.max(n).max(16));
                    let rec_liw = sat_i32(2 * n + 16);
                    info[2] = rec_liw;
                    info[3] = rec_la;
                    info[4] = rec_la;
                    info[5] = rec_liw;
                    info[6] = 0;
                    info[7] = sat_i32(num_steps);
                }
            }
        });
    }

    fn core_ma27bd(
        n_ptr: *const i32,
        nz_ptr: *const i32,
        irn_ptr: *const i32,
        icn_ptr: *const i32,
        a_ptr: *mut f64,
        la_ptr: *const i32,
        iw_ptr: *mut i32,
        liw_ptr: *const i32,
        ikeep_ptr: *const i32,
        _nsteps_ptr: *const i32,
        maxfrt_ptr: *mut i32,
        _iw1_ptr: *mut i32,
        _icntl_ptr: *const i32,
        cntl_ptr: *const f64,
        info_ptr: *mut i32,
    ) {
        ma27_guard(info_ptr, || {
            zero_info(info_ptr);
            if n_ptr.is_null()
                || nz_ptr.is_null()
                || la_ptr.is_null()
                || iw_ptr.is_null()
                || liw_ptr.is_null()
                || ikeep_ptr.is_null()
            {
                set_info_err(info_ptr, -1, 0);
                return;
            }

            let n_i32 = unsafe { *n_ptr };
            let nz_i32 = unsafe { *nz_ptr };
            let la_i32 = unsafe { *la_ptr };
            let liw_i32 = unsafe { *liw_ptr };

            if n_i32 < 1 {
                set_info_err(info_ptr, -1, n_i32);
                return;
            }
            if nz_i32 < 0 {
                set_info_err(info_ptr, -2, nz_i32);
                return;
            }
            if liw_i32 < 2 {
                set_info_err(info_ptr, -3, 2);
                return;
            }
            if la_i32 < nz_i32 {
                set_info_err(info_ptr, -4, nz_i32.max(1));
                return;
            }

            let n = n_i32 as usize;
            let nz = nz_i32 as usize;
            if nz > 0 && (irn_ptr.is_null() || icn_ptr.is_null() || a_ptr.is_null()) {
                set_info_err(info_ptr, -2, nz_i32);
                return;
            }

            let irn = if nz == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(irn_ptr, nz) }
            };
            let icn = if nz == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(icn_ptr, nz) }
            };
            let a_vals = if nz == 0 {
                &[]
            } else {
                unsafe { slice::from_raw_parts(a_ptr, nz) }
            };
            let cntl = if cntl_ptr.is_null() {
                None
            } else {
                Some(unsafe { slice::from_raw_parts(cntl_ptr, 5) })
            };
            let (opts, definite_mode) = options_from_cntl(cntl);

            let ikeep_head = unsafe {
                let s = slice::from_raw_parts(ikeep_ptr, 2);
                [s[0], s[1]]
            };
            let iw_head = unsafe {
                let s = slice::from_raw_parts(iw_ptr, 2);
                [s[0], s[1]]
            };
            let iw_bytes = (liw_i32 as usize).saturating_mul(std::mem::size_of::<i32>());

            // Reclaim any prior numeric factor stored at this `iw` range BEFORE factoring so
            // `Arc::try_unwrap` can recycle its factor buffers & CSC storage with zero allocations.
            let prev_num = {
                let mut reg = fac_registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.take_overlapping(iw_ptr as usize, iw_bytes)
            };

            // Look up symbolic analysis from the symbolic registry without mutating it.
            let cached_sym = {
                let mut reg = sym_registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.get(ikeep_head)
            };

            let mut prev_zero_delays = false;
            if let Some(prev_arc) = prev_num
                && let Ok(prev) = Arc::try_unwrap(prev_arc)
            {
                prev_zero_delays = prev.numeric.stats.num_delayed_pivots == 0;
                if let Ok(mut bundle) = prev.sym.recycle.lock() {
                    bundle.factor_recycle.stash_numeric(prev.numeric);
                    if prev.cached_matrix.n == prev.sym.pattern_n {
                        bundle.cached_matrix = Some(prev.cached_matrix);
                    }
                    if prev_zero_delays {
                        bundle.cached_solve_plan = prev.solve_plan.into_inner();
                    } else {
                        bundle.cached_solve_plan = None;
                    }
                }
            }

            // Fast O(nz) pattern match against cached symbolic triplet-to-CSC map (avoids O(nz log nz)
            // sort/dedup on every IPOPT iteration when `(irn, icn)` is unchanged).
            let (sym_state, mat, out_of_range, pattern_verified) = if let Some(sym) = cached_sym
                && sym.pattern_n == n
                && sym.saved_irn.len() == nz
                && sym.saved_irn.as_slice() == irn
                && sym.saved_icn.as_slice() == icn
            {
                let nnz_lower = sym.pattern_row_idx.len();
                let mut mat = {
                    let mut bundle = sym.recycle.lock().unwrap_or_else(|e| e.into_inner());
                    bundle.cached_matrix.take()
                }
                .filter(|m| m.n == n && m.values.len() == nnz_lower)
                .unwrap_or_else(|| {
                    SymCscMatrix::from_lower_csc(
                        n,
                        sym.pattern_col_ptr.clone(),
                        sym.pattern_row_idx.clone(),
                        vec![0.0f64; nnz_lower],
                    )
                    .expect("cached MA27 CSC pattern is valid")
                });
                mat.values.fill(0.0);
                for (k, &dst) in sym.triplet_to_csc.iter().enumerate() {
                    if dst != u32::MAX {
                        let x = a_vals[k];
                        if !x.is_finite() {
                            set_info_err(info_ptr, -7, 0);
                            return;
                        }
                        mat.values[dst as usize] += x;
                    }
                }
                if mat.values.iter().any(|v| !v.is_finite()) {
                    set_info_err(info_ptr, -7, 0);
                    return;
                }
                let oor = sym.out_of_range;
                (sym, mat, oor, true)
            } else {
                let (mat, out_of_range) =
                    match build_matrix_from_fortran_triplets(n, irn, icn, Some(a_vals)) {
                        Ok(res) => res,
                        Err(code) => {
                            set_info_err(info_ptr, code, 0);
                            return;
                        }
                    };
                let sym_state = match analyze(&mat, &opts) {
                    Ok(sym) => Arc::new(Ma27SymbolicState {
                        pattern_n: mat.n,
                        saved_irn: irn.to_vec(),
                        saved_icn: icn.to_vec(),
                        pattern_col_ptr: mat.col_ptr.clone(),
                        pattern_row_idx: mat.row_idx.clone(),
                        triplet_to_csc: Vec::new(),
                        out_of_range,
                        symbolic: OnceLock::from(sym),
                        recycle: Mutex::new(Ma27RecycleBundle::default()),
                    }),
                    Err(_) => {
                        set_info_err(info_ptr, -7, 0);
                        return;
                    }
                };
                (sym_state, mat, out_of_range, false)
            };

            let pool = global_pool();
            let (num, recycled_plan) = {
                let mut bundle = sym_state.recycle.lock().unwrap_or_else(|e| e.into_inner());
                let Ok(symbolic) =
                    crate::resolve_ordering(&sym_state.symbolic, &mut bundle.pending, &mat, &opts)
                else {
                    set_info_err(info_ptr, -7, 0);
                    return;
                };
                let res = factor_multifrontal_reuse(
                    &mat,
                    symbolic,
                    &opts,
                    pool,
                    &mut bundle.factor_recycle,
                    pattern_verified,
                    true,
                );
                match res {
                    Ok(nf) => {
                        let plan = if prev_zero_delays && nf.stats.num_delayed_pivots == 0 {
                            // This cache belongs to one immutable symbolic
                            // analysis and only stores plans from undelayed factors.
                            bundle
                                .cached_solve_plan
                                .take()
                                .and_then(|mut plan| plan.rebind_undelayed(&nf).then_some(plan))
                        } else {
                            bundle.cached_solve_plan = None;
                            None
                        };
                        (nf, plan)
                    }
                    Err(_) => {
                        bundle.cached_solve_plan = None;
                        unsafe {
                            let iw = slice::from_raw_parts_mut(iw_ptr, liw_i32 as usize);
                            iw[0] = 0;
                            iw[1] = 0;
                        }
                        set_info_err(info_ptr, -7, 0);
                        return;
                    }
                }
            };

            let stats = num.stats.clone();
            let solve_plan = match recycled_plan {
                Some(p) => {
                    let cell = OnceLock::new();
                    let _ = cell.set(p);
                    cell
                }
                None => OnceLock::new(),
            };
            let num_state = Arc::new(Ma27NumericState {
                sym: sym_state,
                numeric: num,
                cached_matrix: mat,
                opts,
                solve_plan,
            });

            // Store numeric factor in the separate factor registry keyed by `iw` buffer range,
            // so factoring A1 into iw1 and A2 into iw2 using the same ikeep never overwrites iw1.
            let fac_token = {
                let mut reg = fac_registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.insert_or_replace(Some(iw_head), iw_ptr as usize, iw_bytes, num_state)
            };

            unsafe {
                let iw = slice::from_raw_parts_mut(iw_ptr, liw_i32 as usize);
                iw[0] = fac_token[0];
                iw[1] = fac_token[1];
                if !maxfrt_ptr.is_null() {
                    *maxfrt_ptr = sat_i32(stats.max_front_size.max(1));
                }
            }

            let n_pos = stats.inertia.positive;
            let n_neg = stats.inertia.negative;
            let n_zero = stats.inertia.zero;
            let rank = n_pos + n_neg;

            if !info_ptr.is_null() {
                unsafe {
                    let info = slice::from_raw_parts_mut(info_ptr, 20);
                    info.fill(0);
                    let nnz_l_i32 = sat_i32(stats.nnz_l);
                    info[8] = nnz_l_i32;
                    info[9] = sat_i32(2 * n + stats.num_supernodes);
                    info[10] = 0;
                    info[11] = 0;
                    info[12] = 0;
                    info[13] = sat_i32(stats.num_2x2_pivots);
                    info[14] = sat_i32(n_neg);

                    if definite_mode && ((n_pos > 0 && n_neg > 0) || n_zero > 0) {
                        info[0] = -5;
                        info[1] = sat_i32(rank);
                    } else if n_zero > 0 {
                        info[0] = 3;
                        info[1] = sat_i32(rank);
                    } else if out_of_range > 0 {
                        info[0] = 1;
                        info[1] = sat_i32(out_of_range);
                    } else {
                        info[0] = 0;
                        info[1] = 0;
                    }
                }
            }
        });
    }

    fn core_ma27cd(
        n_ptr: *const i32,
        _a_ptr: *const f64,
        _la_ptr: *const i32,
        iw_ptr: *const i32,
        liw_ptr: *const i32,
        _w_ptr: *mut f64,
        _maxfrt_ptr: *const i32,
        rhs_ptr: *mut f64,
        _iw1_ptr: *mut i32,
        _nsteps_ptr: *const i32,
        _icntl_ptr: *const i32,
        info_ptr: *mut i32,
    ) {
        ma27_guard(info_ptr, || {
            // Preserve caller's INFO(3..20) (e.g. INFO(15) = NEGEV from ma27bd_): only update
            // INFO(1) (and INFO(2) on error), matching CoinHSL MA27CD semantics.
            if n_ptr.is_null() || iw_ptr.is_null() || liw_ptr.is_null() || rhs_ptr.is_null() {
                set_info_err_keep_tail(info_ptr, -1, 0);
                return;
            }

            let n_i32 = unsafe { *n_ptr };
            let liw_i32 = unsafe { *liw_ptr };
            if n_i32 < 1 {
                set_info_err_keep_tail(info_ptr, -1, n_i32);
                return;
            }
            if liw_i32 < 2 {
                set_info_err_keep_tail(info_ptr, -3, 2);
                return;
            }

            let n = n_i32 as usize;
            let iw_head = unsafe {
                let s = slice::from_raw_parts(iw_ptr, 2);
                [s[0], s[1]]
            };

            let num_state = {
                let mut reg = fac_registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.get(iw_head)
            };
            let Some(num_state) = num_state else {
                set_info_err_keep_tail(info_ptr, -1, 0);
                return;
            };

            let sym = num_state.sym.symbolic.get().unwrap();
            let num = &num_state.numeric;
            if sym.n != n || num.n != n {
                set_info_err_keep_tail(info_ptr, -1, n_i32);
                return;
            }

            let rhs = unsafe { slice::from_raw_parts_mut(rhs_ptr, n) };
            if rhs.iter().any(|v| !v.is_finite()) {
                set_info_err_keep_tail(info_ptr, -7, 0);
                return;
            }

            let pool = global_pool();
            let plan = num_state
                .solve_plan
                .get_or_init(|| SolvePlan::build(num, sym, pool.num_threads()));

            let mut local_ws;
            let mut locked_bundle = num_state.sym.recycle.try_lock().ok();
            let ws: &mut SolveWorkspace = match locked_bundle.as_mut() {
                Some(b) => &mut b.solve_ws,
                None => {
                    local_ws = SolveWorkspace::new();
                    &mut local_ws
                }
            };

            if num_state.opts.max_ir_steps > 0 {
                let mut x = vec![0.0f64; n];
                let _ = solve_with_ir_par_ws(
                    &num_state.cached_matrix,
                    num,
                    sym,
                    rhs,
                    &mut x,
                    &num_state.opts,
                    pool,
                    Some(plan),
                    ws,
                );
                rhs.copy_from_slice(&x);
            } else {
                solve_in_place_par_ws(num, sym, rhs, pool, Some(plan), ws);
            }

            if !info_ptr.is_null() {
                unsafe {
                    *info_ptr = 0;
                }
            }
        });
    }

    // ------------------------------------------------------------------------
    // Double-Precision Fortran 77 ABI (`ma27id_`, `ma27ad_`, `ma27bd_`, `ma27cd_`)
    // ------------------------------------------------------------------------

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27id_(icntl: *mut i32, cntl: *mut f64) {
        core_ma27id(icntl, cntl);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27ad_(
        n: *const i32,
        nz: *const i32,
        irn: *const i32,
        icn: *const i32,
        iw: *mut i32,
        liw: *const i32,
        ikeep: *mut i32,
        iw1: *mut i32,
        nsteps: *mut i32,
        iflag: *const i32,
        icntl: *const i32,
        cntl: *const f64,
        info: *mut i32,
        ops: *mut f64,
    ) {
        core_ma27ad(
            n, nz, irn, icn, iw, liw, ikeep, iw1, nsteps, iflag, icntl, cntl, info, ops,
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27bd_(
        n: *const i32,
        nz: *const i32,
        irn: *const i32,
        icn: *const i32,
        a: *mut f64,
        la: *const i32,
        iw: *mut i32,
        liw: *const i32,
        ikeep: *const i32,
        nsteps: *const i32,
        maxfrt: *mut i32,
        iw1: *mut i32,
        icntl: *const i32,
        cntl: *const f64,
        info: *mut i32,
    ) {
        core_ma27bd(
            n, nz, irn, icn, a, la, iw, liw, ikeep, nsteps, maxfrt, iw1, icntl, cntl, info,
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27cd_(
        n: *const i32,
        a: *const f64,
        la: *const i32,
        iw: *const i32,
        liw: *const i32,
        w: *mut f64,
        maxfrt: *const i32,
        rhs: *mut f64,
        iw1: *mut i32,
        nsteps: *const i32,
        icntl: *const i32,
        info: *mut i32,
    ) {
        core_ma27cd(n, a, la, iw, liw, w, maxfrt, rhs, iw1, nsteps, icntl, info);
    }

    // ------------------------------------------------------------------------
    // No-Underscore & Uppercase Double-Precision Fortran ABI Aliases
    // ------------------------------------------------------------------------

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27id(icntl: *mut i32, cntl: *mut f64) {
        core_ma27id(icntl, cntl);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27ad(
        n: *const i32,
        nz: *const i32,
        irn: *const i32,
        icn: *const i32,
        iw: *mut i32,
        liw: *const i32,
        ikeep: *mut i32,
        iw1: *mut i32,
        nsteps: *mut i32,
        iflag: *const i32,
        icntl: *const i32,
        cntl: *const f64,
        info: *mut i32,
        ops: *mut f64,
    ) {
        core_ma27ad(
            n, nz, irn, icn, iw, liw, ikeep, iw1, nsteps, iflag, icntl, cntl, info, ops,
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27bd(
        n: *const i32,
        nz: *const i32,
        irn: *const i32,
        icn: *const i32,
        a: *mut f64,
        la: *const i32,
        iw: *mut i32,
        liw: *const i32,
        ikeep: *const i32,
        nsteps: *const i32,
        maxfrt: *mut i32,
        iw1: *mut i32,
        icntl: *const i32,
        cntl: *const f64,
        info: *mut i32,
    ) {
        core_ma27bd(
            n, nz, irn, icn, a, la, iw, liw, ikeep, nsteps, maxfrt, iw1, icntl, cntl, info,
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27cd(
        n: *const i32,
        a: *const f64,
        la: *const i32,
        iw: *const i32,
        liw: *const i32,
        w: *mut f64,
        maxfrt: *const i32,
        rhs: *mut f64,
        iw1: *mut i32,
        nsteps: *const i32,
        icntl: *const i32,
        info: *mut i32,
    ) {
        core_ma27cd(n, a, la, iw, liw, w, maxfrt, rhs, iw1, nsteps, icntl, info);
    }

    #[allow(non_snake_case)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn MA27ID(icntl: *mut i32, cntl: *mut f64) {
        core_ma27id(icntl, cntl);
    }

    #[allow(non_snake_case)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn MA27AD(
        n: *const i32,
        nz: *const i32,
        irn: *const i32,
        icn: *const i32,
        iw: *mut i32,
        liw: *const i32,
        ikeep: *mut i32,
        iw1: *mut i32,
        nsteps: *mut i32,
        iflag: *const i32,
        icntl: *const i32,
        cntl: *const f64,
        info: *mut i32,
        ops: *mut f64,
    ) {
        core_ma27ad(
            n, nz, irn, icn, iw, liw, ikeep, iw1, nsteps, iflag, icntl, cntl, info, ops,
        );
    }

    #[allow(non_snake_case)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn MA27BD(
        n: *const i32,
        nz: *const i32,
        irn: *const i32,
        icn: *const i32,
        a: *mut f64,
        la: *const i32,
        iw: *mut i32,
        liw: *const i32,
        ikeep: *const i32,
        nsteps: *const i32,
        maxfrt: *mut i32,
        iw1: *mut i32,
        icntl: *const i32,
        cntl: *const f64,
        info: *mut i32,
    ) {
        core_ma27bd(
            n, nz, irn, icn, a, la, iw, liw, ikeep, nsteps, maxfrt, iw1, icntl, cntl, info,
        );
    }

    #[allow(non_snake_case)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn MA27CD(
        n: *const i32,
        a: *const f64,
        la: *const i32,
        iw: *const i32,
        liw: *const i32,
        w: *mut f64,
        maxfrt: *const i32,
        rhs: *mut f64,
        iw1: *mut i32,
        nsteps: *const i32,
        icntl: *const i32,
        info: *mut i32,
    ) {
        core_ma27cd(n, a, la, iw, liw, w, maxfrt, rhs, iw1, nsteps, icntl, info);
    }

    // ------------------------------------------------------------------------
    // Single-Precision Fortran 77 ABI (`ma27i_`, `ma27a_`, `ma27b_`, `ma27c_`)
    // ------------------------------------------------------------------------

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27i_(icntl: *mut i32, cntl: *mut f32) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if !icntl.is_null() {
                unsafe {
                    slice::from_raw_parts_mut(icntl, 30).copy_from_slice(&DEFAULT_ICNTL);
                }
            }
            if !cntl.is_null() {
                unsafe {
                    let dst = slice::from_raw_parts_mut(cntl, 5);
                    for (d, &v) in dst.iter_mut().zip(DEFAULT_CNTL.iter()) {
                        *d = v as f32;
                    }
                }
            }
        }));
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27a_(
        n: *const i32,
        nz: *const i32,
        irn: *const i32,
        icn: *const i32,
        iw: *mut i32,
        liw: *const i32,
        ikeep: *mut i32,
        iw1: *mut i32,
        nsteps: *mut i32,
        iflag: *const i32,
        icntl: *const i32,
        cntl: *const f32,
        info: *mut i32,
        ops: *mut f32,
    ) {
        ma27_guard(info, || {
            let mut cntl64 = DEFAULT_CNTL;
            let cntl64_ptr = if cntl.is_null() {
                std::ptr::null()
            } else {
                unsafe {
                    let src = slice::from_raw_parts(cntl, 5);
                    for i in 0..5 {
                        cntl64[i] = src[i] as f64;
                    }
                }
                cntl64.as_ptr()
            };
            let mut ops64 = 0.0f64;
            core_ma27ad(
                n, nz, irn, icn, iw, liw, ikeep, iw1, nsteps, iflag, icntl, cntl64_ptr, info,
                &mut ops64,
            );
            if !ops.is_null() {
                unsafe {
                    *ops = ops64 as f32;
                }
            }
        });
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27b_(
        n: *const i32,
        nz: *const i32,
        irn: *const i32,
        icn: *const i32,
        a: *mut f32,
        la: *const i32,
        iw: *mut i32,
        liw: *const i32,
        ikeep: *const i32,
        nsteps: *const i32,
        maxfrt: *mut i32,
        iw1: *mut i32,
        icntl: *const i32,
        cntl: *const f32,
        info: *mut i32,
    ) {
        ma27_guard(info, || {
            if nz.is_null() || la.is_null() {
                set_info_err(info, -1, 0);
                return;
            }
            let nz_i32 = unsafe { *nz };
            let la_i32 = unsafe { *la };
            if nz_i32 < 0 {
                set_info_err(info, -2, nz_i32);
                return;
            }
            if la_i32 < nz_i32 {
                set_info_err(info, -4, nz_i32.max(1));
                return;
            }
            let nz_u = nz_i32 as usize;
            if nz_u > 0 && a.is_null() {
                set_info_err(info, -2, nz_i32);
                return;
            }

            let mut a64: Vec<f64> = if nz_u == 0 {
                Vec::new()
            } else {
                unsafe { slice::from_raw_parts(a, nz_u) }
                    .iter()
                    .map(|&v| v as f64)
                    .collect()
            };
            let la64 = a64.len() as i32;

            let mut cntl64 = DEFAULT_CNTL;
            let cntl64_ptr = if cntl.is_null() {
                std::ptr::null()
            } else {
                unsafe {
                    let src = slice::from_raw_parts(cntl, 5);
                    for i in 0..5 {
                        cntl64[i] = src[i] as f64;
                    }
                }
                cntl64.as_ptr()
            };

            core_ma27bd(
                n,
                nz,
                irn,
                icn,
                a64.as_mut_ptr(),
                &la64,
                iw,
                liw,
                ikeep,
                nsteps,
                maxfrt,
                iw1,
                icntl,
                cntl64_ptr,
                info,
            );
        });
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma27c_(
        n: *const i32,
        _a: *const f32,
        _la: *const i32,
        iw: *const i32,
        liw: *const i32,
        _w: *mut f32,
        maxfrt: *const i32,
        rhs: *mut f32,
        iw1: *mut i32,
        nsteps: *const i32,
        icntl: *const i32,
        info: *mut i32,
    ) {
        ma27_guard(info, || {
            if n.is_null() || rhs.is_null() {
                set_info_err(info, -1, 0);
                return;
            }
            let n_i32 = unsafe { *n };
            if n_i32 < 1 {
                set_info_err(info, -1, n_i32);
                return;
            }
            let n_u = n_i32 as usize;
            let rhs_f32 = unsafe { slice::from_raw_parts_mut(rhs, n_u) };
            let mut rhs64: Vec<f64> = rhs_f32.iter().map(|&v| v as f64).collect();
            let dummy_la = 0i32;

            core_ma27cd(
                n,
                std::ptr::null(),
                &dummy_la,
                iw,
                liw,
                std::ptr::null_mut(),
                maxfrt,
                rhs64.as_mut_ptr(),
                iw1,
                nsteps,
                icntl,
                info,
            );
            for (dst, &src) in rhs_f32.iter_mut().zip(rhs64.iter()) {
                *dst = src as f32;
            }
        });
    }

    /// Diagnostic helper returning the number of active MA27 handles across symbolic and numeric registries.
    #[unsafe(no_mangle)]
    pub extern "C" fn native_hsl_ma27_active_handles() -> i32 {
        catch_unwind(AssertUnwindSafe(|| {
            let sym_n = sym_registry()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .active_count();
            let fac_n = fac_registry()
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .active_count();
            sat_i32(sym_n + fac_n)
        }))
        .unwrap_or(-1)
    }
}

// ============================================================================
// HSL MA57 Fortran 77 ABI Implementation
// ============================================================================

pub mod ma57 {
    use std::ffi::c_int;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::{Arc, Mutex, OnceLock};

    use native_hsl::numeric::compact::{
        backward_sub_compact, diag_sub_compact, forward_sub_compact,
    };
    use native_hsl::numeric::multifrontal::{
        FactorBufferRecycle, NumericFactor, factor_multifrontal_reuse,
    };
    use native_hsl::numeric::solve::{
        SolvePlan, SolveWorkspace, compute_backward_error, solve_2x2_sym,
        solve_batch_in_place_with_plan, solve_in_place_par_ws, solve_with_ir_par_ws,
    };
    use native_hsl::symbolic;
    use native_hsl::symbolic::assembly::SymbolicAnalysis;
    use native_hsl::{OrderingStrategy, PivotStrategy, SolverOptions, SymCscMatrix};

    use crate::global_pool;

    const MAX_REGISTRY_SLOTS: usize = 4096;
    const SYM_MAGIC: i32 = 0x4E48_5359; // "NHSY"
    const FAC_MAGIC: i32 = 0x4E48_4641; // "NHFA"
    const CHECKSUM_MIX: u32 = 0x9E37_79B9;

    #[derive(Default)]
    struct Ma57RecycleBundle {
        pending: Option<SymbolicAnalysis>,
        factor_recycle: FactorBufferRecycle,
        solve_ws: SolveWorkspace,
        cached_matrix: Option<SymCscMatrix>,
        cached_solve_plan: Option<SolvePlan>,
    }

    struct SymbolicState {
        n: usize,
        ne: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        triplet_to_csc: Vec<u32>,
        analysis: OnceLock<SymbolicAnalysis>,
        nemin: usize,
        est_lfact: usize,
        est_lifact: usize,
        factor_flops: OnceLock<f64>,
        recycle: Mutex<Ma57RecycleBundle>,
    }

    struct NumericState {
        sym: Arc<SymbolicState>,
        factor: NumericFactor,
        matrix: SymCscMatrix,
        a_inf: f64,
        opts: SolverOptions,
        solve_plan: OnceLock<SolvePlan>,
    }

    struct RegistrySlot<T> {
        generation: u32,
        owner_addr: usize,
        owner_end: usize,
        last_used: u64,
        value: Option<Arc<T>>,
    }

    struct HandleRegistry<T> {
        magic: i32,
        next_gen: u32,
        tick: u64,
        slots: Vec<RegistrySlot<T>>,
    }

    impl<T> HandleRegistry<T> {
        fn new(magic: i32) -> Self {
            Self {
                magic,
                next_gen: 1,
                tick: 1,
                slots: Vec::with_capacity(64),
            }
        }

        #[inline]
        fn ranges_overlap(a0: usize, a1: usize, b0: usize, b1: usize) -> bool {
            a0 < b1 && b0 < a1
        }

        #[inline]
        fn compute_checksum(magic: i32, slot: i32, gen_val: i32) -> i32 {
            let m = magic as u32;
            let s = (slot as u32).rotate_left(7);
            let g = (gen_val as u32).rotate_left(13);
            (m ^ s ^ g ^ CHECKSUM_MIX) as i32
        }

        #[inline]
        fn encode_handle(&self, slot: usize, gen_val: u32) -> [i32; 4] {
            let slot_i = slot as i32;
            let gen_i = gen_val as i32;
            let cksum = Self::compute_checksum(self.magic, slot_i, gen_i);
            [self.magic, slot_i, gen_i, cksum]
        }

        #[inline]
        fn decode_handle(&self, buf: &[i32]) -> Option<(usize, u32)> {
            if buf.len() < 4 || buf[0] != self.magic {
                return None;
            }
            let slot_i = buf[1];
            let gen_i = buf[2];
            let expected = Self::compute_checksum(self.magic, slot_i, gen_i);
            if buf[3] != expected
                || slot_i < 0
                || (slot_i as usize) >= self.slots.len()
                || gen_i == 0
            {
                return None;
            }
            Some((slot_i as usize, gen_i as u32))
        }

        fn alloc_generation(&mut self) -> u32 {
            let g = self.next_gen;
            self.next_gen = self.next_gen.wrapping_add(1);
            if self.next_gen == 0 {
                self.next_gen = 1;
            }
            g
        }

        // A caller can resize a workspace in place or move it onto a
        // previously used address. Keep the handle being moved alive while
        // reclaiming every other slot that owned part of the destination.
        fn reclaim(
            &mut self,
            owner_addr: usize,
            byte_len: usize,
            keep: Option<usize>,
        ) -> Option<(usize, Arc<T>)> {
            let owner_end = owner_addr.saturating_add(byte_len.max(1));
            let mut first = None;
            for (idx, slot) in self.slots.iter_mut().enumerate() {
                if Some(idx) != keep
                    && Self::ranges_overlap(slot.owner_addr, slot.owner_end, owner_addr, owner_end)
                    && let Some(old) = slot.value.take()
                {
                    slot.generation = 0;
                    slot.owner_addr = 0;
                    slot.owner_end = 0;
                    if first.is_none() {
                        first = Some((idx, old));
                    }
                }
            }
            first
        }

        fn take_overlapping(&mut self, owner_addr: usize, byte_len: usize) -> Option<Arc<T>> {
            self.reclaim(owner_addr, byte_len, None).map(|(_, old)| old)
        }

        fn update_owner(&mut self, buf: &[i32], new_addr: usize, new_byte_len: usize) {
            if let Some((idx, gen_val)) = self.decode_handle(buf)
                && self.slots[idx].generation == gen_val
                && self.slots[idx].value.is_some()
            {
                self.reclaim(new_addr, new_byte_len, Some(idx));
                let slot = &mut self.slots[idx];
                slot.owner_addr = new_addr;
                slot.owner_end = new_addr.saturating_add(new_byte_len.max(1));
            }
        }

        fn insert(&mut self, buf: &mut [i32], owner_addr: usize, byte_len: usize, value: Arc<T>) {
            self.tick = self.tick.wrapping_add(1);
            let now = self.tick;
            let owner_end = owner_addr.saturating_add(byte_len.max(1));
            let target_slot = self.reclaim(owner_addr, byte_len, None).map(|(idx, _)| idx);

            let slot_idx = match target_slot {
                Some(idx) => idx,
                None => {
                    if let Some(free_idx) = self.slots.iter().position(|s| s.value.is_none()) {
                        free_idx
                    } else if self.slots.len() < MAX_REGISTRY_SLOTS {
                        let idx = self.slots.len();
                        self.slots.push(RegistrySlot {
                            generation: 0,
                            owner_addr: 0,
                            owner_end: 0,
                            last_used: 0,
                            value: None,
                        });
                        idx
                    } else {
                        self.slots
                            .iter()
                            .enumerate()
                            .min_by_key(|(_, s)| s.last_used)
                            .map(|(i, _)| i)
                            .unwrap_or(0)
                    }
                }
            };

            let gen_val = self.alloc_generation();
            self.slots[slot_idx] = RegistrySlot {
                generation: gen_val,
                owner_addr,
                owner_end,
                last_used: now,
                value: Some(value),
            };
            let encoded = self.encode_handle(slot_idx, gen_val);
            buf[..4].copy_from_slice(&encoded);
        }

        fn get(&mut self, buf: &[i32]) -> Option<Arc<T>> {
            let (idx, gen_val) = self.decode_handle(buf)?;
            self.tick = self.tick.wrapping_add(1);
            let now = self.tick;
            let slot = &mut self.slots[idx];
            if slot.generation == gen_val {
                slot.last_used = now;
                slot.value.clone()
            } else {
                None
            }
        }
    }

    #[test]
    fn ma57_workspace_move_reclaims_only_overlapping_owners() {
        let mut reg = HandleRegistry::new(FAC_MAGIC);
        let mut moved = [0; 4];
        let mut stale = [0; 4];
        let mut neighbor = [0; 4];
        reg.insert(&mut moved, 100, 32, Arc::new(1));
        reg.insert(&mut stale, 140, 32, Arc::new(2));
        reg.insert(&mut neighbor, 172, 32, Arc::new(3));
        reg.update_owner(&moved, 112, 60);
        assert_eq!(reg.get(&moved).as_deref(), Some(&1));
        assert!(reg.get(&stale).is_none());
        assert_eq!(reg.get(&neighbor).as_deref(), Some(&3));
        // Reusing the retired header cannot evict the live factor.
        reg.update_owner(&stale, 112, 60);
        assert_eq!(reg.take_overlapping(112, 60).as_deref(), Some(&1));
        assert!(reg.get(&moved).is_none());
    }

    static SYM_REGISTRY: OnceLock<Mutex<HandleRegistry<SymbolicState>>> = OnceLock::new();
    static FAC_REGISTRY: OnceLock<Mutex<HandleRegistry<NumericState>>> = OnceLock::new();

    fn sym_registry() -> &'static Mutex<HandleRegistry<SymbolicState>> {
        SYM_REGISTRY.get_or_init(|| Mutex::new(HandleRegistry::new(SYM_MAGIC)))
    }

    fn fac_registry() -> &'static Mutex<HandleRegistry<NumericState>> {
        FAC_REGISTRY.get_or_init(|| Mutex::new(HandleRegistry::new(FAC_MAGIC)))
    }

    #[inline]
    fn clamp_i32(v: usize) -> c_int {
        if v > c_int::MAX as usize {
            c_int::MAX
        } else {
            v as c_int
        }
    }

    #[inline]
    unsafe fn zero_info(info: *mut c_int, len: usize) {
        if !info.is_null() {
            let s = unsafe { std::slice::from_raw_parts_mut(info, len) };
            s.fill(0);
        }
    }

    #[inline]
    unsafe fn zero_rinfo(rinfo: *mut f64, len: usize) {
        if !rinfo.is_null() {
            let s = unsafe { std::slice::from_raw_parts_mut(rinfo, len) };
            s.fill(0.0);
        }
    }

    #[inline]
    unsafe fn set_info_err(info: *mut c_int, code: c_int, aux: c_int) {
        if !info.is_null() {
            let s = unsafe { std::slice::from_raw_parts_mut(info, 40) };
            s[0] = code;
            s[1] = aux;
        }
    }

    #[inline]
    fn ordering_from_icntl6(icntl6: c_int) -> OrderingStrategy {
        match icntl6 {
            0 | 2 | 3 => OrderingStrategy::Amd,
            1 => OrderingStrategy::Natural,
            4 => OrderingStrategy::NestedDissection,
            _ => OrderingStrategy::Auto,
        }
    }

    #[inline]
    fn dot_product(a: &[f64], b: &[f64]) -> f64 {
        let mut s0 = 0.0f64;
        let mut s1 = 0.0f64;
        let mut s2 = 0.0f64;
        let mut s3 = 0.0f64;
        let (a_chunks, a_rem) = a.as_chunks::<4>();
        let (b_chunks, b_rem) = b.as_chunks::<4>();
        for (ca, cb) in a_chunks.iter().zip(b_chunks.iter()) {
            s0 += ca[0] * cb[0];
            s1 += ca[1] * cb[1];
            s2 += ca[2] * cb[2];
            s3 += ca[3] * cb[3];
        }
        let mut sum = (s0 + s1) + (s2 + s3);
        for (&va, &vb) in a_rem.iter().zip(b_rem.iter()) {
            sum += va * vb;
        }
        sum
    }

    fn forward_sub(factor: &NumericFactor, y: &mut [f64], front_buf: &mut [f64]) {
        if let Some(ref compact) = factor.compact {
            forward_sub_compact(compact, y, front_buf);
            return;
        }
        for f in &factor.fronts {
            let nelim = f.nelim;
            if nelim == 0 {
                continue;
            }
            let m = f.front_size;
            let rows = &f.front_rows[..m];
            let l_panel = &f.l_panel[..nelim * m];
            let (x1, upd) = front_buf[..m].split_at_mut(nelim);

            for j in 0..nelim {
                x1[j] = y[rows[j]];
            }
            for j in 0..nelim {
                let xj = x1[j];
                if xj != 0.0 {
                    let start = j + 1;
                    if start < nelim {
                        let col = &l_panel[j * m + start..j * m + nelim];
                        let dst = &mut x1[start..nelim];
                        for (d, &l_val) in dst.iter_mut().zip(col.iter()) {
                            *d -= l_val * xj;
                        }
                    }
                }
            }
            for j in 0..nelim {
                y[rows[j]] = x1[j];
            }
            let rem = m - nelim;
            if rem > 0 {
                upd.fill(0.0);
                for j in 0..nelim {
                    let xj = x1[j];
                    if xj != 0.0 {
                        let col = &l_panel[j * m + nelim..j * m + m];
                        for (u, &l_val) in upd.iter_mut().zip(col.iter()) {
                            *u += l_val * xj;
                        }
                    }
                }
                for k in 0..rem {
                    y[rows[nelim + k]] -= upd[k];
                }
            }
        }
    }

    fn diag_sub(factor: &NumericFactor, y: &mut [f64]) {
        if let Some(ref compact) = factor.compact {
            diag_sub_compact(compact, y);
            return;
        }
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
                        let d = f.d_diag[k];
                        y[r] = if d == 0.0 { 0.0 } else { y[r] / d };
                        k += 1;
                    }
                    2 if k + 1 < nelim => {
                        let r1 = rows[k];
                        let r2 = rows[k + 1];
                        let (w1, w2) =
                            solve_2x2_sym(f.d_diag[k], f.d_sub[k], f.d_diag[k + 1], y[r1], y[r2]);
                        y[r1] = w1;
                        y[r2] = w2;
                        k += 2;
                    }
                    _ => {
                        y[rows[k]] = 0.0;
                        k += 1;
                    }
                }
            }
        }
    }

    fn backward_sub(factor: &NumericFactor, y: &mut [f64], front_buf: &mut [f64]) {
        if let Some(ref compact) = factor.compact {
            backward_sub_compact(compact, y, front_buf);
            return;
        }
        for f in factor.fronts.iter().rev() {
            let nelim = f.nelim;
            if nelim == 0 {
                continue;
            }
            let m = f.front_size;
            let rows = &f.front_rows[..m];
            let l_panel = &f.l_panel[..nelim * m];
            let x_local = &mut front_buf[..m];

            for i in 0..m {
                x_local[i] = y[rows[i]];
            }
            for j in (0..nelim).rev() {
                let start = j + 1;
                if start < m {
                    let col_tail = &l_panel[j * m + start..j * m + m];
                    let x_tail = &x_local[start..m];
                    x_local[j] -= dot_product(col_tail, x_tail);
                }
            }
            for j in 0..nelim {
                y[rows[j]] = x_local[j];
            }
        }
    }

    fn solve_job_in_place(
        job: c_int,
        factor: &NumericFactor,
        sym: &SymbolicAnalysis,
        rhs: &mut [f64],
        y: &mut [f64],
        front_buf: &mut [f64],
    ) {
        let n = sym.n;
        if n == 0 {
            return;
        }
        let has_scale = factor.scale.len() == n;
        match job {
            2 => {
                if has_scale {
                    for k in 0..n {
                        let p = sym.perm[k];
                        y[k] = factor.scale[p] * rhs[p];
                    }
                } else {
                    for k in 0..n {
                        y[k] = rhs[sym.perm[k]];
                    }
                }
                forward_sub(factor, y, front_buf);
                for k in 0..n {
                    rhs[sym.perm[k]] = y[k];
                }
            }
            3 => {
                for k in 0..n {
                    y[k] = rhs[sym.perm[k]];
                }
                diag_sub(factor, y);
                for k in 0..n {
                    rhs[sym.perm[k]] = y[k];
                }
            }
            4 => {
                for k in 0..n {
                    y[k] = rhs[sym.perm[k]];
                }
                backward_sub(factor, y, front_buf);
                if has_scale {
                    for k in 0..n {
                        let p = sym.perm[k];
                        rhs[p] = factor.scale[p] * y[k];
                    }
                } else {
                    for k in 0..n {
                        rhs[sym.perm[k]] = y[k];
                    }
                }
            }
            _ => {
                if has_scale {
                    for k in 0..n {
                        let p = sym.perm[k];
                        y[k] = factor.scale[p] * rhs[p];
                    }
                } else {
                    for k in 0..n {
                        y[k] = rhs[sym.perm[k]];
                    }
                }
                forward_sub(factor, y, front_buf);
                diag_sub(factor, y);
                backward_sub(factor, y, front_buf);
                if has_scale {
                    for k in 0..n {
                        let p = sym.perm[k];
                        rhs[p] = factor.scale[p] * y[k];
                    }
                } else {
                    for k in 0..n {
                        rhs[sym.perm[k]] = y[k];
                    }
                }
            }
        }
    }

    fn build_pattern_from_fortran_triplets(
        n: usize,
        irn: &[c_int],
        jcn: &[c_int],
    ) -> (Vec<usize>, Vec<usize>, Vec<u32>, usize, usize) {
        let ne = irn.len();
        let mut triplet_to_csc = vec![u32::MAX; ne];
        if n == 0 || ne == 0 {
            let out_of_range = if n == 0 { ne } else { 0 };
            return (vec![0; n + 1], Vec::new(), triplet_to_csc, out_of_range, 0);
        }

        let n_i32 = n as i64;
        let mut counts = vec![0usize; n];
        let mut out_of_range = 0usize;
        let mut valid_count = 0usize;

        for k in 0..ne {
            let r1 = irn[k] as i64;
            let c1 = jcn[k] as i64;
            if r1 < 1 || r1 > n_i32 || c1 < 1 || c1 > n_i32 {
                out_of_range += 1;
                continue;
            }
            let r0 = (r1 - 1) as usize;
            let c0 = (c1 - 1) as usize;
            let col = r0.min(c0);
            counts[col] += 1;
            valid_count += 1;
        }

        if valid_count == 0 {
            return (vec![0; n + 1], Vec::new(), triplet_to_csc, out_of_range, 0);
        }

        let mut raw_ptr = vec![0usize; n + 1];
        for j in 0..n {
            raw_ptr[j + 1] = raw_ptr[j] + counts[j];
        }

        let mut cursor = raw_ptr[..n].to_vec();
        let mut buckets: Vec<(usize, usize)> = vec![(0, 0); valid_count];
        for k in 0..ne {
            let r1 = irn[k] as i64;
            let c1 = jcn[k] as i64;
            if r1 < 1 || r1 > n_i32 || c1 < 1 || c1 > n_i32 {
                continue;
            }
            let r0 = (r1 - 1) as usize;
            let c0 = (c1 - 1) as usize;
            let (row, col) = if r0 >= c0 { (r0, c0) } else { (c0, r0) };
            let dst = cursor[col];
            buckets[dst] = (row, k);
            cursor[col] = dst + 1;
        }

        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::with_capacity(valid_count);
        let mut duplicates = 0usize;

        for j in 0..n {
            let start = raw_ptr[j];
            let end = raw_ptr[j + 1];
            let slice = &mut buckets[start..end];
            if slice.len() > 1 {
                slice.sort_unstable_by_key(|&(r, _)| r);
            }
            let mut idx = 0;
            while idx < slice.len() {
                let r = slice[idx].0;
                let csc_pos = row_idx.len() as u32;
                row_idx.push(r);
                triplet_to_csc[slice[idx].1] = csc_pos;
                idx += 1;
                while idx < slice.len() && slice[idx].0 == r {
                    triplet_to_csc[slice[idx].1] = csc_pos;
                    duplicates += 1;
                    idx += 1;
                }
            }
            col_ptr[j + 1] = row_idx.len();
        }

        row_idx.shrink_to_fit();
        (col_ptr, row_idx, triplet_to_csc, out_of_range, duplicates)
    }

    fn core_ma57id(cntl: *mut f64, icntl: *mut c_int) {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            if !cntl.is_null() {
                let c = unsafe { std::slice::from_raw_parts_mut(cntl, 5) };
                c[0] = 0.01;
                c[1] = 1e-15;
                c[2] = 0.5;
                c[3] = 0.0;
                c[4] = 0.0;
            }
            if !icntl.is_null() {
                let ic = unsafe { std::slice::from_raw_parts_mut(icntl, 20) };
                ic.fill(0);
                ic[0] = 6;
                ic[1] = 6;
                ic[2] = 6;
                ic[3] = -1;
                ic[4] = 0;
                ic[5] = 5;
                ic[6] = 1;
                ic[7] = 0;
                ic[8] = 1;
                ic[9] = 0;
                ic[10] = 16;
                ic[11] = 32;
                ic[12] = 16;
                ic[13] = 0;
                ic[14] = 0;
                ic[15] = 0;
            }
        }));
    }

    fn core_ma57ad(
        n: *const c_int,
        ne: *const c_int,
        irn: *const c_int,
        jcn: *const c_int,
        lkeep: *const c_int,
        keep: *mut c_int,
        _iwork: *mut c_int,
        icntl: *const c_int,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        let res = catch_unwind(AssertUnwindSafe(|| {
            unsafe {
                zero_info(info, 40);
                zero_rinfo(rinfo, 20);
            }

            if n.is_null() || ne.is_null() || lkeep.is_null() || keep.is_null() || icntl.is_null() {
                unsafe { set_info_err(info, -1, 0) };
                return;
            }

            let n_val = unsafe { *n };
            let ne_val = unsafe { *ne };
            let lkeep_val = unsafe { *lkeep };

            if n_val < 0 {
                unsafe { set_info_err(info, -1, n_val) };
                return;
            }
            if ne_val < 0 {
                unsafe { set_info_err(info, -2, ne_val) };
                return;
            }
            if lkeep_val < 4 {
                unsafe { set_info_err(info, -11, 4) };
                return;
            }
            if ne_val > 0 && (irn.is_null() || jcn.is_null()) {
                unsafe { set_info_err(info, -2, ne_val) };
                return;
            }

            let n_usize = n_val as usize;
            let ne_usize = ne_val as usize;
            let irn_slice = if ne_usize > 0 {
                unsafe { std::slice::from_raw_parts(irn, ne_usize) }
            } else {
                &[]
            };
            let jcn_slice = if ne_usize > 0 {
                unsafe { std::slice::from_raw_parts(jcn, ne_usize) }
            } else {
                &[]
            };
            let icntl_slice = unsafe { std::slice::from_raw_parts(icntl, 20) };

            let (col_ptr, row_idx, triplet_to_csc, out_of_range, duplicates) =
                build_pattern_from_fortran_triplets(n_usize, irn_slice, jcn_slice);

            let nnz_lower = row_idx.len();
            let pattern_mat = match SymCscMatrix::from_lower_csc(
                n_usize,
                col_ptr.clone(),
                row_idx.clone(),
                vec![1.0; nnz_lower],
            ) {
                Ok(m) => m,
                Err(_) => {
                    unsafe { set_info_err(info, -1, n_val) };
                    return;
                }
            };

            let ordering = ordering_from_icntl6(icntl_slice[5]);
            let nemin = if icntl_slice[11] >= 1 {
                icntl_slice[11] as usize
            } else {
                32
            };

            let opts = SolverOptions {
                ordering,
                nemin,
                num_threads: global_pool().num_threads(),
                ..Default::default()
            };

            let analysis = match symbolic::analyze(&pattern_mat, &opts) {
                Ok(a) => a,
                Err(_) => {
                    unsafe { set_info_err(info, -15, 0) };
                    return;
                }
            };

            let est_flops = estimate_flops(&analysis);

            let est_nnz_l = analysis.est_nnz_l;
            let num_sn = analysis.num_supernodes();
            let max_front = analysis.max_front_size;
            let est_lfact = est_nnz_l.max(nnz_lower).max(16);
            let est_lifact = (4 * n_usize + 2 * num_sn + 64).max(64);

            let sym_state = Arc::new(SymbolicState {
                n: n_usize,
                ne: ne_usize,
                col_ptr,
                row_idx,
                triplet_to_csc,
                analysis: OnceLock::new(),
                nemin,
                est_lfact,
                est_lifact,
                factor_flops: OnceLock::new(),
                recycle: Mutex::new(Ma57RecycleBundle {
                    pending: Some(analysis),
                    ..Default::default()
                }),
            });

            let keep_slice = unsafe { std::slice::from_raw_parts_mut(keep, lkeep_val as usize) };
            let keep_bytes = (lkeep_val as usize).saturating_mul(std::mem::size_of::<c_int>());
            {
                let mut reg = sym_registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.insert(keep_slice, keep as usize, keep_bytes, sym_state);
            }

            if !info.is_null() {
                let inf = unsafe { std::slice::from_raw_parts_mut(info, 40) };
                inf[0] = match (out_of_range > 0, duplicates > 0) {
                    (true, true) => 3,
                    (true, false) => 1,
                    (false, true) => 2,
                    (false, false) => 0,
                };
                inf[1] = 0;
                inf[2] = clamp_i32(out_of_range);
                inf[3] = clamp_i32(duplicates);
                inf[4] = clamp_i32(est_nnz_l);
                inf[5] = clamp_i32(num_sn);
                inf[6] = clamp_i32(max_front);
                inf[7] = clamp_i32(num_sn);
                inf[8] = clamp_i32(est_lfact);
                inf[9] = clamp_i32(est_lifact);
                inf[10] = clamp_i32(est_lfact);
                inf[11] = clamp_i32(est_lifact);
                inf[35] = icntl_slice[5];
            }

            if !rinfo.is_null() {
                let rinf = unsafe { std::slice::from_raw_parts_mut(rinfo, 20) };
                rinf[0] = est_flops;
                rinf[1] = est_flops;
            }
        }));

        if res.is_err() {
            unsafe { set_info_err(info, -99, 0) };
        }
    }

    fn estimate_flops(analysis: &SymbolicAnalysis) -> f64 {
        analysis
            .sn_parent
            .iter()
            .enumerate()
            .filter(|&(_, &p)| p < 0)
            .map(|(s, _)| analysis.subtree_flops[s])
            .sum()
    }

    // Existing callers may supply only token space. Request growth only
    // when the first numeric ordering exceeds the advertised estimate.
    fn workspace_growth(
        advertised: (usize, usize),
        needed: (usize, usize),
        supplied: (usize, usize),
        ma57ed: bool,
    ) -> Option<(c_int, usize)> {
        if needed.0 > advertised.0.max(supplied.0) {
            Some((if ma57ed { 10 } else { -3 }, needed.0))
        } else if needed.1 > advertised.1.max(supplied.1) {
            Some((if ma57ed { 11 } else { -4 }, needed.1))
        } else {
            None
        }
    }

    fn factor_error(info: &mut [c_int], n: usize, err: native_hsl::SolverError) {
        if let native_hsl::SolverError::SingularMatrix { zero_pivots } = err {
            // The rank guard exhausted its retry. Only a rank upper bound
            // is available. No factor token is published for a solve.
            info[0] = 4;
            info[1] = clamp_i32(n.saturating_sub(zero_pivots));
            info[24] = info[1];
        } else {
            info[0] = -15;
        }
    }

    #[test]
    fn rank_guard_failure_and_workspace_retry_codes() {
        let mut info = [0; 40];
        factor_error(
            &mut info,
            8,
            native_hsl::SolverError::SingularMatrix { zero_pivots: 2 },
        );
        assert_eq!((info[0], info[1], info[24]), (4, 6, 6));
        factor_error(
            &mut info,
            8,
            native_hsl::SolverError::NumericFailure("overflow".into()),
        );
        assert_eq!(info[0], -15);
        for (ed, real, integer) in [(false, -3, -4), (true, 10, 11)] {
            let check = |sizes| workspace_growth((20, 10), (30, 12), sizes, ed);
            assert_eq!(check((20, 10)), Some((real, 30)));
            assert_eq!(check((30, 10)), Some((integer, 12)));
            assert_eq!(check((30, 12)), None);
        }
    }

    fn core_ma57bd(
        n: *const c_int,
        ne: *const c_int,
        a: *const f64,
        fact: *mut f64,
        lfact: *const c_int,
        ifact: *mut c_int,
        lifact: *const c_int,
        lkeep: *const c_int,
        keep: *const c_int,
        _iwork: *mut c_int,
        icntl: *const c_int,
        cntl: *const f64,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        let res = catch_unwind(AssertUnwindSafe(|| {
            unsafe {
                zero_info(info, 40);
                zero_rinfo(rinfo, 20);
            }

            if n.is_null()
                || ne.is_null()
                || lfact.is_null()
                || lifact.is_null()
                || lkeep.is_null()
                || keep.is_null()
                || ifact.is_null()
                || icntl.is_null()
                || cntl.is_null()
            {
                unsafe { set_info_err(info, -1, 0) };
                return;
            }

            let n_val = unsafe { *n };
            let ne_val = unsafe { *ne };
            let lfact_val = unsafe { *lfact };
            let lifact_val = unsafe { *lifact };
            let lkeep_val = unsafe { *lkeep };

            if n_val < 0 {
                unsafe { set_info_err(info, -1, n_val) };
                return;
            }
            if ne_val < 0 {
                unsafe { set_info_err(info, -2, ne_val) };
                return;
            }
            if ne_val > 0 && a.is_null() {
                unsafe { set_info_err(info, -2, ne_val) };
                return;
            }
            if lkeep_val < 4 {
                unsafe { set_info_err(info, -11, 4) };
                return;
            }

            let icntl_slice = unsafe { std::slice::from_raw_parts(icntl, 20) };
            let cntl_slice = unsafe { std::slice::from_raw_parts(cntl, 5) };
            let keep_slice = unsafe { std::slice::from_raw_parts(keep, lkeep_val as usize) };

            let sym_state = {
                let mut reg = sym_registry().lock().unwrap_or_else(|e| e.into_inner());
                match reg.get(keep_slice) {
                    Some(s) => s,
                    None => {
                        unsafe { set_info_err(info, -1, 0) };
                        return;
                    }
                }
            };

            if sym_state.n != n_val as usize {
                unsafe { set_info_err(info, -1, n_val) };
                return;
            }
            if sym_state.ne != ne_val as usize {
                unsafe { set_info_err(info, -2, ne_val) };
                return;
            }

            let use_ma57ed_codes = icntl_slice[7] != 0;
            if n_val > 0 && (lfact_val < 1 || fact.is_null()) {
                let needed = clamp_i32(sym_state.est_lfact);
                if !info.is_null() {
                    let inf = unsafe { std::slice::from_raw_parts_mut(info, 40) };
                    inf[0] = if use_ma57ed_codes { 10 } else { -3 };
                    inf[1] = needed;
                    inf[16] = needed;
                }
                return;
            }
            if lifact_val < 4 {
                let needed = clamp_i32(sym_state.est_lifact);
                if !info.is_null() {
                    let inf = unsafe { std::slice::from_raw_parts_mut(info, 40) };
                    inf[0] = if use_ma57ed_codes { 11 } else { -4 };
                    inf[1] = needed;
                    inf[17] = needed;
                }
                return;
            }

            let ifact_bytes = (lifact_val as usize).saturating_mul(std::mem::size_of::<c_int>());
            // Reclaim any prior numeric factor stored at this `ifact` range BEFORE factoring so
            // `Arc::try_unwrap` can recycle its factor buffers & CSC storage with zero allocations.
            let prev_num = {
                let mut reg = fac_registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.take_overlapping(ifact as usize, ifact_bytes)
            };
            let mut prev_zero_delays = false;
            if let Some(prev_arc) = prev_num
                && let Ok(prev) = Arc::try_unwrap(prev_arc)
            {
                prev_zero_delays = prev.factor.stats.num_delayed_pivots == 0;
                if let Ok(mut bundle) = prev.sym.recycle.lock() {
                    bundle.factor_recycle.stash_numeric(prev.factor);
                    if prev.matrix.n == prev.sym.n {
                        bundle.cached_matrix = Some(prev.matrix);
                    }
                    if prev_zero_delays {
                        bundle.cached_solve_plan = prev.solve_plan.into_inner();
                    } else {
                        bundle.cached_solve_plan = None;
                    }
                }
            }

            let nnz_lower = sym_state.row_idx.len();
            let mut mat = {
                let mut bundle = sym_state.recycle.lock().unwrap_or_else(|e| e.into_inner());
                bundle.cached_matrix.take()
            }
            .filter(|m| m.n == sym_state.n && m.values.len() == nnz_lower)
            .unwrap_or_else(|| {
                SymCscMatrix::from_lower_csc(
                    sym_state.n,
                    sym_state.col_ptr.clone(),
                    sym_state.row_idx.clone(),
                    vec![0.0f64; nnz_lower],
                )
                .expect("cached MA57 CSC pattern is valid")
            });
            mat.values.fill(0.0);
            if ne_val > 0 {
                let a_slice = unsafe { std::slice::from_raw_parts(a, ne_val as usize) };
                for (k, &dst) in sym_state.triplet_to_csc.iter().enumerate() {
                    if dst != u32::MAX {
                        let v = a_slice[k];
                        if !v.is_finite() {
                            unsafe { set_info_err(info, -15, (k + 1) as c_int) };
                            return;
                        }
                        mat.values[dst as usize] += v;
                    }
                }
                if mat.values.iter().any(|v| !v.is_finite()) {
                    unsafe { set_info_err(info, -15, 0) };
                    return;
                }
            }

            let pivot_threshold = if cntl_slice[0].is_finite() && cntl_slice[0] >= 0.0 {
                cntl_slice[0].min(0.5)
            } else {
                0.01
            };
            let small_pivot_tol = if cntl_slice[1].is_finite() && cntl_slice[1] >= 0.0 {
                cntl_slice[1]
            } else {
                1e-15
            };
            let static_reg = if cntl_slice[3].is_finite() && cntl_slice[3] > 0.0 {
                if cntl_slice[4].is_finite() && cntl_slice[4] > 0.0 {
                    cntl_slice[4]
                } else {
                    cntl_slice[3]
                }
            } else {
                0.0
            };
            let scaling = icntl_slice[14] != 0;
            let max_ir_steps = if icntl_slice[8] > 0 {
                icntl_slice[8] as usize
            } else {
                0
            };

            let pool = global_pool();
            let opts = SolverOptions {
                ordering: ordering_from_icntl6(icntl_slice[5]),
                pivot_strategy: PivotStrategy::Aptp,
                pivot_threshold,
                small_pivot_tol,
                static_reg,
                scaling,
                nemin: sym_state.nemin,
                num_threads: pool.num_threads(),
                max_ir_steps,
                ir_tol: 1e-12,
                ..Default::default()
            };

            let (factor, recycled_plan, a_inf) = {
                let mut bundle = sym_state.recycle.lock().unwrap_or_else(|e| e.into_inner());
                // Publish one immutable layout for all numeric handles sharing KEEP,
                // including a retry after the caller grows FACT or IFACT.
                let Ok(analysis) =
                    crate::resolve_ordering(&sym_state.analysis, &mut bundle.pending, &mat, &opts)
                else {
                    unsafe { set_info_err(info, -15, 0) };
                    return;
                };
                let real = analysis.est_nnz_l.max(nnz_lower).max(16);
                let integer = 4 * mat.n + 2 * analysis.num_supernodes() + 64;
                if let Some((code, needed)) = workspace_growth(
                    (sym_state.est_lfact, sym_state.est_lifact),
                    (real, integer),
                    (lfact_val as usize, lifact_val as usize),
                    use_ma57ed_codes,
                ) {
                    if !info.is_null() {
                        let inf = unsafe { std::slice::from_raw_parts_mut(info, 40) };
                        inf[0] = code;
                        inf[1] = clamp_i32(needed);
                        inf[16] = clamp_i32(real);
                        inf[17] = clamp_i32(integer);
                    }
                    return;
                }
                let fac = match factor_multifrontal_reuse(
                    &mat,
                    analysis,
                    &opts,
                    pool,
                    &mut bundle.factor_recycle,
                    true,
                    true,
                ) {
                    Ok(f) => f,
                    Err(err) => {
                        bundle.cached_solve_plan = None;
                        if !info.is_null() {
                            let inf = unsafe { std::slice::from_raw_parts_mut(info, 40) };
                            factor_error(inf, mat.n, err);
                        }
                        return;
                    }
                };
                let plan = if prev_zero_delays && fac.stats.num_delayed_pivots == 0 {
                    // This cache belongs to one immutable symbolic
                    // analysis and only stores plans from undelayed factors.
                    bundle
                        .cached_solve_plan
                        .take()
                        .and_then(|mut plan| plan.rebind_undelayed(&fac).then_some(plan))
                } else {
                    bundle.cached_solve_plan = None;
                    None
                };
                // Compute ||A||_inf reusing `bundle.solve_ws.row_sums` with zero heap allocation.
                if bundle.solve_ws.row_sums.len() < mat.n {
                    bundle.solve_ws.row_sums.resize(mat.n, 0.0);
                }
                let a_inf = mat.inf_norm_with_buf(&mut bundle.solve_ws.row_sums);
                (fac, plan, a_inf)
            };

            let st = &factor.stats;
            let n_neg = st.inertia.negative;
            let n_pos = st.inertia.positive;
            let n_zero = st.inertia.zero;
            let rank = n_pos + n_neg;
            let nnz_l = st.nnz_l;
            let max_front = st.max_front_size;
            let num_2x2 = st.num_2x2_pivots;
            let num_delayed = st.num_delayed_pivots;
            let num_static_reg = st.num_static_reg;
            let analysis = sym_state.analysis.get().unwrap();
            let est_flops = *sym_state
                .factor_flops
                .get_or_init(|| estimate_flops(analysis));

            let solve_plan = match recycled_plan {
                Some(p) => {
                    let cell = OnceLock::new();
                    let _ = cell.set(p);
                    cell
                }
                None => OnceLock::new(),
            };
            let num_state = Arc::new(NumericState {
                sym: Arc::clone(&sym_state),
                factor,
                matrix: mat,
                a_inf,
                opts,
                solve_plan,
            });

            let ifact_slice = unsafe { std::slice::from_raw_parts_mut(ifact, lifact_val as usize) };
            {
                let mut reg = fac_registry().lock().unwrap_or_else(|e| e.into_inner());
                reg.insert(ifact_slice, ifact as usize, ifact_bytes, num_state);
            }
            if lfact_val >= 1 && !fact.is_null() {
                unsafe { *fact = a_inf };
            }

            if !info.is_null() {
                let inf = unsafe { std::slice::from_raw_parts_mut(info, 40) };
                inf[0] = if n_zero > 0 { 4 } else { 0 };
                inf[1] = if n_zero > 0 { clamp_i32(rank) } else { 0 };
                inf[13] = clamp_i32(nnz_l);
                inf[14] = clamp_i32(nnz_l);
                inf[15] = clamp_i32(4);
                inf[16] = clamp_i32(nnz_l.max(16));
                inf[17] = clamp_i32(64);
                inf[20] = clamp_i32(max_front);
                inf[21] = clamp_i32(num_2x2);
                inf[22] = clamp_i32(num_delayed);
                inf[23] = clamp_i32(n_neg);
                inf[24] = clamp_i32(rank);
                inf[25] = clamp_i32(num_static_reg);
                inf[34] = clamp_i32(num_static_reg);
            }

            if !rinfo.is_null() {
                let rinf = unsafe { std::slice::from_raw_parts_mut(rinfo, 20) };
                rinf[2] = est_flops;
                rinf[3] = est_flops;
                rinf[4] = a_inf;
            }
        }));

        if res.is_err() {
            unsafe { set_info_err(info, -99, 0) };
        }
    }

    fn core_ma57cd(
        job: *const c_int,
        n: *const c_int,
        _fact: *const f64,
        _lfact: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        nrhs: *const c_int,
        rhs: *mut f64,
        lrhs: *const c_int,
        _work: *mut f64,
        lwork: *const c_int,
        _iwork: *mut c_int,
        _icntl: *const c_int,
        info: *mut c_int,
    ) {
        let res = catch_unwind(AssertUnwindSafe(|| {
            if !info.is_null() {
                let inf = unsafe { std::slice::from_raw_parts_mut(info, 2) };
                inf[0] = 0;
                inf[1] = 0;
            }

            if job.is_null()
                || n.is_null()
                || ifact.is_null()
                || lifact.is_null()
                || nrhs.is_null()
                || lrhs.is_null()
            {
                unsafe { set_info_err(info, -1, 0) };
                return;
            }

            let job_val = unsafe { *job };
            let n_val = unsafe { *n };
            let lifact_val = unsafe { *lifact };
            let nrhs_val = unsafe { *nrhs };
            let lrhs_val = unsafe { *lrhs };
            let lwork_val = if !lwork.is_null() {
                unsafe { *lwork }
            } else {
                0
            };

            if n_val < 0 {
                unsafe { set_info_err(info, -1, n_val) };
                return;
            }
            if nrhs_val < 0 {
                unsafe { set_info_err(info, -1, nrhs_val) };
                return;
            }
            if nrhs_val == 0 {
                return;
            }
            if lrhs_val < n_val {
                unsafe { set_info_err(info, -16, lrhs_val) };
                return;
            }
            if lwork_val < 0 {
                unsafe { set_info_err(info, -17, lwork_val) };
                return;
            }
            if n_val > 0 && rhs.is_null() {
                unsafe { set_info_err(info, -1, 0) };
                return;
            }
            if lifact_val < 4 {
                unsafe { set_info_err(info, -4, lifact_val) };
                return;
            }

            let ifact_slice = unsafe { std::slice::from_raw_parts(ifact, lifact_val as usize) };
            let num_state = {
                let mut reg = fac_registry().lock().unwrap_or_else(|e| e.into_inner());
                match reg.get(ifact_slice) {
                    Some(s) => s,
                    None => {
                        unsafe { set_info_err(info, -1, 0) };
                        return;
                    }
                }
            };

            let n_usize = n_val as usize;
            if num_state.sym.n != n_usize {
                unsafe { set_info_err(info, -1, n_val) };
                return;
            }
            if n_usize == 0 {
                return;
            }

            let nrhs_usize = nrhs_val as usize;
            let lrhs_usize = lrhs_val as usize;
            let total_rhs_len = match (nrhs_usize - 1)
                .checked_mul(lrhs_usize)
                .and_then(|v| v.checked_add(n_usize))
            {
                Some(v) => v,
                None => {
                    unsafe { set_info_err(info, -16, lrhs_val) };
                    return;
                }
            };

            let rhs_all = unsafe { std::slice::from_raw_parts_mut(rhs, total_rhs_len) };

            for col in 0..nrhs_usize {
                let offset = col * lrhs_usize;
                if rhs_all[offset..offset + n_usize]
                    .iter()
                    .any(|v| !v.is_finite())
                {
                    unsafe { set_info_err(info, -7, 0) };
                    return;
                }
            }

            let pool = global_pool();
            let mut local_ws;
            let mut locked_bundle = num_state.sym.recycle.try_lock().ok();
            let ws: &mut SolveWorkspace = match locked_bundle.as_mut() {
                Some(b) => &mut b.solve_ws,
                None => {
                    local_ws = SolveWorkspace::new();
                    &mut local_ws
                }
            };

            if nrhs_usize == 1 && job_val <= 1 {
                let plan = num_state.solve_plan.get_or_init(|| {
                    SolvePlan::build(
                        &num_state.factor,
                        num_state.sym.analysis.get().unwrap(),
                        pool.num_threads(),
                    )
                });
                solve_in_place_par_ws(
                    &num_state.factor,
                    num_state.sym.analysis.get().unwrap(),
                    &mut rhs_all[..n_usize],
                    pool,
                    Some(plan),
                    ws,
                );
            } else if nrhs_usize > 1 && job_val <= 1 && lrhs_usize == n_usize {
                let plan = num_state.solve_plan.get_or_init(|| {
                    SolvePlan::build(
                        &num_state.factor,
                        num_state.sym.analysis.get().unwrap(),
                        pool.num_threads(),
                    )
                });
                solve_batch_in_place_with_plan(
                    &num_state.factor,
                    num_state.sym.analysis.get().unwrap(),
                    rhs_all,
                    nrhs_usize,
                    Some(pool),
                    Some(plan),
                    ws,
                );
            } else {
                let max_front = num_state.factor.stats.max_front_size.max(1);
                ws.ensure_single(n_usize, max_front);
                for col in 0..nrhs_usize {
                    let offset = col * lrhs_usize;
                    let col_slice = &mut rhs_all[offset..offset + n_usize];
                    solve_job_in_place(
                        job_val,
                        &num_state.factor,
                        num_state.sym.analysis.get().unwrap(),
                        col_slice,
                        &mut ws.y[..n_usize],
                        &mut ws.front_buf[..max_front],
                    );
                }
            }
        }));

        if res.is_err() {
            unsafe { set_info_err(info, -99, 0) };
        }
    }

    fn core_ma57dd(
        job: *const c_int,
        n: *const c_int,
        _ne: *const c_int,
        _a: *const f64,
        _irn: *const c_int,
        _jcn: *const c_int,
        _fact: *const f64,
        _lfact: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        rhs: *const f64,
        x: *mut f64,
        resid: *mut f64,
        _w: *mut f64,
        _iw: *mut c_int,
        icntl: *const c_int,
        _cntl: *const f64,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        let res = catch_unwind(AssertUnwindSafe(|| {
            if !info.is_null() {
                let inf = unsafe { std::slice::from_raw_parts_mut(info, 2) };
                inf[0] = 0;
                inf[1] = 0;
            }

            if job.is_null()
                || n.is_null()
                || ifact.is_null()
                || lifact.is_null()
                || rhs.is_null()
                || x.is_null()
                || resid.is_null()
                || icntl.is_null()
            {
                unsafe { set_info_err(info, -1, 0) };
                return;
            }

            let job_val = unsafe { *job };
            let n_val = unsafe { *n };
            let lifact_val = unsafe { *lifact };
            if n_val < 0 {
                unsafe { set_info_err(info, -1, n_val) };
                return;
            }
            if lifact_val < 4 {
                unsafe { set_info_err(info, -4, lifact_val) };
                return;
            }

            let ifact_slice = unsafe { std::slice::from_raw_parts(ifact, lifact_val as usize) };
            let num_state = {
                let mut reg = fac_registry().lock().unwrap_or_else(|e| e.into_inner());
                match reg.get(ifact_slice) {
                    Some(s) => s,
                    None => {
                        unsafe { set_info_err(info, -1, 0) };
                        return;
                    }
                }
            };

            let n_usize = n_val as usize;
            if num_state.sym.n != n_usize {
                unsafe { set_info_err(info, -1, n_val) };
                return;
            }
            if n_usize == 0 {
                return;
            }

            let icntl_slice = unsafe { std::slice::from_raw_parts(icntl, 20) };
            let b_slice = unsafe { std::slice::from_raw_parts(rhs, n_usize) };
            if b_slice.iter().any(|v| !v.is_finite()) {
                unsafe { set_info_err(info, -7, 0) };
                return;
            }
            let x_slice = unsafe { std::slice::from_raw_parts_mut(x, n_usize) };
            let resid_slice = unsafe { std::slice::from_raw_parts_mut(resid, n_usize) };

            let mut ir_opts = num_state.opts.clone();
            ir_opts.ir_tol = f64::EPSILON;
            ir_opts.max_ir_steps = if job_val <= 0 {
                0
            } else if icntl_slice[8] > 0 {
                icntl_slice[8] as usize
            } else {
                1
            };

            let pool = global_pool();
            let plan = num_state.solve_plan.get_or_init(|| {
                SolvePlan::build(
                    &num_state.factor,
                    num_state.sym.analysis.get().unwrap(),
                    pool.num_threads(),
                )
            });
            let mut local_ws;
            let mut locked_bundle = num_state.sym.recycle.try_lock().ok();
            let ws: &mut SolveWorkspace = match locked_bundle.as_mut() {
                Some(b) => &mut b.solve_ws,
                None => {
                    local_ws = SolveWorkspace::new();
                    &mut local_ws
                }
            };

            let (ir_steps, berr) = solve_with_ir_par_ws(
                &num_state.matrix,
                &num_state.factor,
                num_state.sym.analysis.get().unwrap(),
                b_slice,
                x_slice,
                &ir_opts,
                pool,
                Some(plan),
                ws,
            );

            ws.ensure_ir(n_usize, num_state.factor.stats.max_front_size.max(1));
            let a_inf = num_state.a_inf;
            let final_berr = compute_backward_error(
                &num_state.matrix,
                x_slice,
                b_slice,
                &mut ws.ax_buf[..n_usize],
                a_inf,
            );
            for i in 0..n_usize {
                resid_slice[i] = b_slice[i] - ws.ax_buf[i];
            }

            if !info.is_null() {
                let inf = unsafe { std::slice::from_raw_parts_mut(info, 40) };
                inf[0] = 0;
                inf[29] = clamp_i32(ir_steps);
            }
            if !rinfo.is_null() {
                let rinf = unsafe { std::slice::from_raw_parts_mut(rinfo, 20) };
                rinf[5] = berr.min(final_berr);
                rinf[6] = final_berr;
            }
        }));

        if res.is_err() {
            unsafe { set_info_err(info, -99, 0) };
        }
    }

    fn core_ma57ed(
        _n: *const c_int,
        ic: *const c_int,
        _keep: *const c_int,
        fact: *const f64,
        lfact: *const c_int,
        newfac: *mut f64,
        lnew: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        newifc: *mut c_int,
        linew: *const c_int,
        info: *mut c_int,
    ) {
        let res = catch_unwind(AssertUnwindSafe(|| {
            if !info.is_null() {
                unsafe { *info = 0 };
            }
            if ic.is_null() {
                unsafe { set_info_err(info, -1, 0) };
                return;
            }
            let ic_val = unsafe { *ic };
            if ic_val <= 0 {
                if lfact.is_null() || lnew.is_null() {
                    unsafe { set_info_err(info, -1, 0) };
                    return;
                }
                let lf = unsafe { *lfact };
                let ln = unsafe { *lnew };
                if lf < 0 || ln < lf {
                    unsafe { set_info_err(info, -3, lf) };
                    return;
                }
                if lf > 0 {
                    if fact.is_null() || newfac.is_null() {
                        unsafe { set_info_err(info, -1, 0) };
                        return;
                    }
                    // Workspaces may overlap after a resize. Avoid forming
                    // aliased slices or reading uninitialized spare capacity.
                    unsafe { std::ptr::copy(fact, newfac, lf as usize) };
                }
            } else {
                if lifact.is_null() || linew.is_null() {
                    unsafe { set_info_err(info, -1, 0) };
                    return;
                }
                let lif = unsafe { *lifact };
                let lin = unsafe { *linew };
                if lif < 0 || lin < lif {
                    unsafe { set_info_err(info, -4, lif) };
                    return;
                }
                if lif > 0 {
                    if ifact.is_null() || newifc.is_null() {
                        unsafe { set_info_err(info, -1, 0) };
                        return;
                    }
                    unsafe { std::ptr::copy(ifact, newifc, lif as usize) };
                    if lif >= 4 {
                        let new_bytes = (lin as usize).saturating_mul(std::mem::size_of::<c_int>());
                        let mut reg = fac_registry().lock().unwrap_or_else(|e| e.into_inner());
                        let header = unsafe { std::slice::from_raw_parts(newifc, 4) };
                        reg.update_owner(header, newifc as usize, new_bytes);
                    }
                }
            }
        }));

        if res.is_err() {
            unsafe { set_info_err(info, -99, 0) };
        }
    }

    // ------------------------------------------------------------------------
    // Double-Precision Fortran 77 ABI (`ma57id_`..`ma57ed_`)
    // ------------------------------------------------------------------------

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57id_(cntl: *mut f64, icntl: *mut c_int) {
        core_ma57id(cntl, icntl);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57ad_(
        n: *const c_int,
        ne: *const c_int,
        irn: *const c_int,
        jcn: *const c_int,
        lkeep: *const c_int,
        keep: *mut c_int,
        iwork: *mut c_int,
        icntl: *const c_int,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        core_ma57ad(n, ne, irn, jcn, lkeep, keep, iwork, icntl, info, rinfo);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57bd_(
        n: *const c_int,
        ne: *const c_int,
        a: *const f64,
        fact: *mut f64,
        lfact: *const c_int,
        ifact: *mut c_int,
        lifact: *const c_int,
        lkeep: *const c_int,
        keep: *const c_int,
        iwork: *mut c_int,
        icntl: *const c_int,
        cntl: *const f64,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        core_ma57bd(
            n, ne, a, fact, lfact, ifact, lifact, lkeep, keep, iwork, icntl, cntl, info, rinfo,
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57cd_(
        job: *const c_int,
        n: *const c_int,
        fact: *const f64,
        lfact: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        nrhs: *const c_int,
        rhs: *mut f64,
        lrhs: *const c_int,
        work: *mut f64,
        lwork: *const c_int,
        iwork: *mut c_int,
        icntl: *const c_int,
        info: *mut c_int,
    ) {
        core_ma57cd(
            job, n, fact, lfact, ifact, lifact, nrhs, rhs, lrhs, work, lwork, iwork, icntl, info,
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57dd_(
        job: *const c_int,
        n: *const c_int,
        ne: *const c_int,
        a: *const f64,
        irn: *const c_int,
        jcn: *const c_int,
        fact: *const f64,
        lfact: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        rhs: *const f64,
        x: *mut f64,
        resid: *mut f64,
        w: *mut f64,
        iw: *mut c_int,
        icntl: *const c_int,
        cntl: *const f64,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        core_ma57dd(
            job, n, ne, a, irn, jcn, fact, lfact, ifact, lifact, rhs, x, resid, w, iw, icntl, cntl,
            info, rinfo,
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57ed_(
        n: *const c_int,
        ic: *const c_int,
        keep: *const c_int,
        fact: *const f64,
        lfact: *const c_int,
        newfac: *mut f64,
        lnew: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        newifc: *mut c_int,
        linew: *const c_int,
        info: *mut c_int,
    ) {
        core_ma57ed(
            n, ic, keep, fact, lfact, newfac, lnew, ifact, lifact, newifc, linew, info,
        );
    }

    // ------------------------------------------------------------------------
    // No-Underscore & Uppercase Double-Precision MA57 Fortran ABI Aliases
    // ------------------------------------------------------------------------

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57id(cntl: *mut f64, icntl: *mut c_int) {
        core_ma57id(cntl, icntl);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57ad(
        n: *const c_int,
        ne: *const c_int,
        irn: *const c_int,
        jcn: *const c_int,
        lkeep: *const c_int,
        keep: *mut c_int,
        iwork: *mut c_int,
        icntl: *const c_int,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        core_ma57ad(n, ne, irn, jcn, lkeep, keep, iwork, icntl, info, rinfo);
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57bd(
        n: *const c_int,
        ne: *const c_int,
        a: *const f64,
        fact: *mut f64,
        lfact: *const c_int,
        ifact: *mut c_int,
        lifact: *const c_int,
        lkeep: *const c_int,
        keep: *const c_int,
        iwork: *mut c_int,
        icntl: *const c_int,
        cntl: *const f64,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        core_ma57bd(
            n, ne, a, fact, lfact, ifact, lifact, lkeep, keep, iwork, icntl, cntl, info, rinfo,
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57cd(
        job: *const c_int,
        n: *const c_int,
        fact: *const f64,
        lfact: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        nrhs: *const c_int,
        rhs: *mut f64,
        lrhs: *const c_int,
        work: *mut f64,
        lwork: *const c_int,
        iwork: *mut c_int,
        icntl: *const c_int,
        info: *mut c_int,
    ) {
        core_ma57cd(
            job, n, fact, lfact, ifact, lifact, nrhs, rhs, lrhs, work, lwork, iwork, icntl, info,
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57dd(
        job: *const c_int,
        n: *const c_int,
        ne: *const c_int,
        a: *const f64,
        irn: *const c_int,
        jcn: *const c_int,
        fact: *const f64,
        lfact: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        rhs: *const f64,
        x: *mut f64,
        resid: *mut f64,
        w: *mut f64,
        iw: *mut c_int,
        icntl: *const c_int,
        cntl: *const f64,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        core_ma57dd(
            job, n, ne, a, irn, jcn, fact, lfact, ifact, lifact, rhs, x, resid, w, iw, icntl, cntl,
            info, rinfo,
        );
    }

    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn ma57ed(
        n: *const c_int,
        ic: *const c_int,
        keep: *const c_int,
        fact: *const f64,
        lfact: *const c_int,
        newfac: *mut f64,
        lnew: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        newifc: *mut c_int,
        linew: *const c_int,
        info: *mut c_int,
    ) {
        core_ma57ed(
            n, ic, keep, fact, lfact, newfac, lnew, ifact, lifact, newifc, linew, info,
        );
    }

    #[allow(non_snake_case)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn MA57ID(cntl: *mut f64, icntl: *mut c_int) {
        core_ma57id(cntl, icntl);
    }

    #[allow(non_snake_case)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn MA57AD(
        n: *const c_int,
        ne: *const c_int,
        irn: *const c_int,
        jcn: *const c_int,
        lkeep: *const c_int,
        keep: *mut c_int,
        iwork: *mut c_int,
        icntl: *const c_int,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        core_ma57ad(n, ne, irn, jcn, lkeep, keep, iwork, icntl, info, rinfo);
    }

    #[allow(non_snake_case)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn MA57BD(
        n: *const c_int,
        ne: *const c_int,
        a: *const f64,
        fact: *mut f64,
        lfact: *const c_int,
        ifact: *mut c_int,
        lifact: *const c_int,
        lkeep: *const c_int,
        keep: *const c_int,
        iwork: *mut c_int,
        icntl: *const c_int,
        cntl: *const f64,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        core_ma57bd(
            n, ne, a, fact, lfact, ifact, lifact, lkeep, keep, iwork, icntl, cntl, info, rinfo,
        );
    }

    #[allow(non_snake_case)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn MA57CD(
        job: *const c_int,
        n: *const c_int,
        fact: *const f64,
        lfact: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        nrhs: *const c_int,
        rhs: *mut f64,
        lrhs: *const c_int,
        work: *mut f64,
        lwork: *const c_int,
        iwork: *mut c_int,
        icntl: *const c_int,
        info: *mut c_int,
    ) {
        core_ma57cd(
            job, n, fact, lfact, ifact, lifact, nrhs, rhs, lrhs, work, lwork, iwork, icntl, info,
        );
    }

    #[allow(non_snake_case)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn MA57DD(
        job: *const c_int,
        n: *const c_int,
        ne: *const c_int,
        a: *const f64,
        irn: *const c_int,
        jcn: *const c_int,
        fact: *const f64,
        lfact: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        rhs: *const f64,
        x: *mut f64,
        resid: *mut f64,
        w: *mut f64,
        iw: *mut c_int,
        icntl: *const c_int,
        cntl: *const f64,
        info: *mut c_int,
        rinfo: *mut f64,
    ) {
        core_ma57dd(
            job, n, ne, a, irn, jcn, fact, lfact, ifact, lifact, rhs, x, resid, w, iw, icntl, cntl,
            info, rinfo,
        );
    }

    #[allow(non_snake_case)]
    #[unsafe(no_mangle)]
    pub unsafe extern "C" fn MA57ED(
        n: *const c_int,
        ic: *const c_int,
        keep: *const c_int,
        fact: *const f64,
        lfact: *const c_int,
        newfac: *mut f64,
        lnew: *const c_int,
        ifact: *const c_int,
        lifact: *const c_int,
        newifc: *mut c_int,
        linew: *const c_int,
        info: *mut c_int,
    ) {
        core_ma57ed(
            n, ic, keep, fact, lfact, newfac, lnew, ifact, lifact, newifc, linew, info,
        );
    }
}

pub use ma27::*;
pub use ma57::*;

// ============================================================================
// Unified MA27 + MA57 Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use std::ffi::c_int;

    use super::*;

    #[test]
    fn test_ma27_kkt_5x5_full_workflow() {
        let n = 5i32;
        let irn = [1, 2, 4, 2, 3, 4, 5, 3, 5];
        let icn = [1, 1, 1, 2, 2, 2, 2, 3, 3];
        let vals = [4.0, 1.0, 1.0, 3.0, 1.0, 1.0, 1.0, 2.0, 1.0];
        let nz = irn.len() as i32;

        let mut icntl = [0i32; 30];
        let mut cntl = [0.0f64; 5];
        let mut info = [0i32; 20];
        unsafe {
            ma27id_(icntl.as_mut_ptr(), cntl.as_mut_ptr());
        }
        assert_eq!(icntl[0], 6);
        assert_eq!(cntl[0], 0.1);
        cntl[0] = 0.01;

        let liw = 256i32;
        let mut iw = vec![0i32; liw as usize];
        let mut ikeep = vec![0i32; (3 * n) as usize];
        let mut iw1_ad = vec![0i32; (2 * n) as usize];
        let mut nsteps = 0i32;
        let iflag = 0i32;
        let mut ops = 0.0f64;

        unsafe {
            ma27ad_(
                &n,
                &nz,
                irn.as_ptr(),
                icn.as_ptr(),
                iw.as_mut_ptr(),
                &liw,
                ikeep.as_mut_ptr(),
                iw1_ad.as_mut_ptr(),
                &mut nsteps,
                &iflag,
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
                &mut ops,
            );
        }
        assert_eq!(info[0], 0);
        assert!(nsteps >= 1);
        assert_eq!(ikeep[0], ma27::HANDLE_MAGIC);

        let la = 256i32;
        let mut a_work = vec![0.0f64; la as usize];
        a_work[..vals.len()].copy_from_slice(&vals);
        let mut iw_b = vec![0i32; liw as usize];
        let mut maxfrt = 0i32;
        let mut iw1_bd = vec![0i32; n as usize];

        unsafe {
            ma27bd_(
                &n,
                &nz,
                irn.as_ptr(),
                icn.as_ptr(),
                a_work.as_mut_ptr(),
                &la,
                iw_b.as_mut_ptr(),
                &liw,
                ikeep.as_ptr(),
                &nsteps,
                &mut maxfrt,
                iw1_bd.as_mut_ptr(),
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert_eq!(info[14], 2);
        assert!(info[8] >= n);
        assert!(maxfrt >= 1);

        let mut rhs = [10.0, 19.0, 13.0, 3.0, 5.0];
        let mut w_cd = vec![0.0f64; maxfrt as usize];
        let mut iw1_cd = vec![0i32; nsteps as usize];

        unsafe {
            ma27cd_(
                &n,
                a_work.as_ptr(),
                &la,
                iw_b.as_ptr(),
                &liw,
                w_cd.as_mut_ptr(),
                &maxfrt,
                rhs.as_mut_ptr(),
                iw1_cd.as_mut_ptr(),
                &nsteps,
                icntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        for (i, &got) in rhs.iter().enumerate() {
            let expected = (i + 1) as f64;
            assert!(
                (got - expected).abs() < 1e-13,
                "x[{i}] = {got}, expected {expected}"
            );
        }
    }

    #[test]
    fn test_ma27_singular_and_single_precision() {
        let n = 4i32;
        let irn = [1, 2, 4];
        let icn = [1, 2, 4];
        let vals = [2.0, -3.0, 5.0];
        let nz = 3i32;

        let mut icntl = [0i32; 30];
        let mut cntl = [0.0f64; 5];
        let mut info = [0i32; 20];
        unsafe { ma27id_(icntl.as_mut_ptr(), cntl.as_mut_ptr()) };

        let liw = 64i32;
        let mut iw = vec![0i32; liw as usize];
        let mut ikeep = vec![0i32; (3 * n) as usize];
        let mut iw1 = vec![0i32; (2 * n) as usize];
        let mut nsteps = 0i32;
        let iflag = 0i32;
        let mut ops = 0.0f64;

        unsafe {
            ma27ad_(
                &n,
                &nz,
                irn.as_ptr(),
                icn.as_ptr(),
                iw.as_mut_ptr(),
                &liw,
                ikeep.as_mut_ptr(),
                iw1.as_mut_ptr(),
                &mut nsteps,
                &iflag,
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
                &mut ops,
            );
        }
        assert_eq!(info[0], 0);

        let la = 64i32;
        let mut a = vec![0.0f64; la as usize];
        a[..3].copy_from_slice(&vals);
        let mut maxfrt = 0i32;

        unsafe {
            ma27bd_(
                &n,
                &nz,
                irn.as_ptr(),
                icn.as_ptr(),
                a.as_mut_ptr(),
                &la,
                iw.as_mut_ptr(),
                &liw,
                ikeep.as_ptr(),
                &nsteps,
                &mut maxfrt,
                iw1.as_mut_ptr(),
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 3);
        assert_eq!(info[1], 3);
        assert_eq!(info[14], 1);

        // Single-precision diagonal check
        let n2 = 2i32;
        let irn2 = [1, 2];
        let icn2 = [1, 2];
        let nz2 = 2i32;
        let mut cntl_f32 = [0.0f32; 5];
        unsafe { ma27i_(icntl.as_mut_ptr(), cntl_f32.as_mut_ptr()) };
        let mut iw2 = vec![0i32; 16];
        let mut ikeep2 = vec![0i32; 6];
        let mut iw1_2 = vec![0i32; 4];
        let mut ops_f32 = 0.0f32;
        let liw2 = 16i32;
        unsafe {
            ma27a_(
                &n2,
                &nz2,
                irn2.as_ptr(),
                icn2.as_ptr(),
                iw2.as_mut_ptr(),
                &liw2,
                ikeep2.as_mut_ptr(),
                iw1_2.as_mut_ptr(),
                &mut nsteps,
                &iflag,
                icntl.as_ptr(),
                cntl_f32.as_ptr(),
                info.as_mut_ptr(),
                &mut ops_f32,
            );
        }
        assert_eq!(info[0], 0);
        let mut a_f32 = vec![2.0f32, -4.0f32];
        let la2 = 16i32;
        unsafe {
            ma27b_(
                &n2,
                &nz2,
                irn2.as_ptr(),
                icn2.as_ptr(),
                a_f32.as_mut_ptr(),
                &la2,
                iw2.as_mut_ptr(),
                &liw2,
                ikeep2.as_ptr(),
                &nsteps,
                &mut maxfrt,
                iw1_2.as_mut_ptr(),
                icntl.as_ptr(),
                cntl_f32.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert_eq!(info[14], 1);

        let mut rhs_f32 = [6.0f32, -8.0f32];
        let mut w_f32 = vec![0.0f32; 4];
        unsafe {
            ma27c_(
                &n2,
                a_f32.as_ptr(),
                &la2,
                iw2.as_ptr(),
                &liw2,
                w_f32.as_mut_ptr(),
                &maxfrt,
                rhs_f32.as_mut_ptr(),
                iw1_2.as_mut_ptr(),
                &nsteps,
                icntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert!((rhs_f32[0] - 3.0).abs() < 1e-5);
        assert!((rhs_f32[1] - 2.0).abs() < 1e-5);
    }

    #[test]
    fn test_ma27_separate_numeric_factors_same_ikeep() {
        let n = 3i32;
        let irn = [1, 2, 3];
        let icn = [1, 2, 3];
        let nz = 3i32;

        let mut icntl = [0i32; 30];
        let mut cntl = [0.0f64; 5];
        let mut info = [0i32; 20];
        unsafe { ma27id_(icntl.as_mut_ptr(), cntl.as_mut_ptr()) };

        let liw = 64i32;
        let mut iw_ad = vec![0i32; liw as usize];
        let mut ikeep = vec![0i32; (3 * n) as usize];
        let mut iw1 = vec![0i32; (2 * n) as usize];
        let mut nsteps = 0i32;
        let iflag = 0i32;
        let mut ops = 0.0f64;

        unsafe {
            ma27ad_(
                &n,
                &nz,
                irn.as_ptr(),
                icn.as_ptr(),
                iw_ad.as_mut_ptr(),
                &liw,
                ikeep.as_mut_ptr(),
                iw1.as_mut_ptr(),
                &mut nsteps,
                &iflag,
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
                &mut ops,
            );
        }
        assert_eq!(info[0], 0);
        assert_eq!(ikeep[0], ma27::HANDLE_MAGIC);

        let la = 64i32;
        let mut a1 = vec![0.0f64; la as usize];
        a1[..3].copy_from_slice(&[2.0, -4.0, 5.0]);
        let mut iw1_fac = vec![0i32; liw as usize];
        let mut maxfrt1 = 0i32;

        unsafe {
            ma27bd_(
                &n,
                &nz,
                irn.as_ptr(),
                icn.as_ptr(),
                a1.as_mut_ptr(),
                &la,
                iw1_fac.as_mut_ptr(),
                &liw,
                ikeep.as_ptr(),
                &nsteps,
                &mut maxfrt1,
                iw1.as_mut_ptr(),
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert_eq!(iw1_fac[0], ma27::FAC_HANDLE_MAGIC);

        let mut a2 = vec![0.0f64; la as usize];
        a2[..3].copy_from_slice(&[10.0, 20.0, -25.0]);
        let mut iw2_fac = vec![0i32; liw as usize];
        let mut maxfrt2 = 0i32;

        unsafe {
            ma27bd_(
                &n,
                &nz,
                irn.as_ptr(),
                icn.as_ptr(),
                a2.as_mut_ptr(),
                &la,
                iw2_fac.as_mut_ptr(),
                &liw,
                ikeep.as_ptr(),
                &nsteps,
                &mut maxfrt2,
                iw1.as_mut_ptr(),
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert_eq!(iw2_fac[0], ma27::FAC_HANDLE_MAGIC);
        assert_ne!(
            iw1_fac[1], iw2_fac[1],
            "separate iw buffers must hold distinct numeric factor tokens"
        );

        let mut w = vec![0.0f64; 16];
        let mut rhs1 = [4.0, -12.0, 20.0]; // A1 * [2, 3, 4]
        unsafe {
            ma27cd_(
                &n,
                a1.as_ptr(),
                &la,
                iw1_fac.as_ptr(),
                &liw,
                w.as_mut_ptr(),
                &maxfrt1,
                rhs1.as_mut_ptr(),
                iw1.as_mut_ptr(),
                &nsteps,
                icntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert!((rhs1[0] - 2.0).abs() < 1e-13);
        assert!((rhs1[1] - 3.0).abs() < 1e-13);
        assert!((rhs1[2] - 4.0).abs() < 1e-13);

        let mut rhs2 = [10.0, 40.0, -75.0]; // A2 * [1, 2, 3]
        unsafe {
            ma27cd_(
                &n,
                a2.as_ptr(),
                &la,
                iw2_fac.as_ptr(),
                &liw,
                w.as_mut_ptr(),
                &maxfrt2,
                rhs2.as_mut_ptr(),
                iw1.as_mut_ptr(),
                &nsteps,
                icntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert!((rhs2[0] - 1.0).abs() < 1e-13);
        assert!((rhs2[1] - 2.0).abs() < 1e-13);
        assert!((rhs2[2] - 3.0).abs() < 1e-13);
    }

    #[test]
    fn test_ma57_kkt_5x5_multi_rhs_jobs_dd_ed() {
        let n: c_int = 5;
        let irn: [c_int; 10] = [1, 2, 2, 3, 3, 4, 4, 5, 5, 1];
        let jcn: [c_int; 10] = [1, 1, 2, 2, 3, 1, 2, 2, 3, 1];
        let vals: [f64; 10] = [3.0, 1.0, 3.0, 1.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0];
        let ne: c_int = irn.len() as c_int;

        let mut cntl = [0.0f64; 5];
        let mut icntl = [0 as c_int; 20];
        let mut info = [0 as c_int; 40];
        let mut rinfo = [0.0f64; 20];

        unsafe {
            ma57id_(cntl.as_mut_ptr(), icntl.as_mut_ptr());
        }
        assert_eq!(cntl[0], 0.01);
        assert_eq!(cntl[1], 1e-15);
        assert_eq!(icntl[5], 5);

        let lkeep: c_int = 5 * n + ne + ne.max(n) + 42;
        let mut keep = vec![0 as c_int; lkeep as usize];
        let mut iwork_ad = vec![0 as c_int; (5 * n) as usize];

        unsafe {
            ma57ad_(
                &n,
                &ne,
                irn.as_ptr(),
                jcn.as_ptr(),
                &lkeep,
                keep.as_mut_ptr(),
                iwork_ad.as_mut_ptr(),
                icntl.as_ptr(),
                info.as_mut_ptr(),
                rinfo.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 2);
        assert_eq!(info[3], 1);

        let lfact: c_int = 256;
        let lifact: c_int = 256;
        let mut fact = vec![0.0f64; lfact as usize];
        let mut ifact = vec![0 as c_int; lifact as usize];
        let mut iwork_bd = vec![0 as c_int; n as usize];

        unsafe {
            ma57bd_(
                &n,
                &ne,
                vals.as_ptr(),
                fact.as_mut_ptr(),
                &lfact,
                ifact.as_mut_ptr(),
                &lifact,
                &lkeep,
                keep.as_ptr(),
                iwork_bd.as_mut_ptr(),
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
                rinfo.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert_eq!(info[23], 2);
        assert_eq!(info[24], 5);

        let linew: c_int = 512;
        let mut newifc = vec![0 as c_int; linew as usize];
        let ic_ifact: c_int = 1;
        let lnew: c_int = 256;
        let mut newfac = vec![0.0f64; lnew as usize];
        unsafe {
            ma57ed_(
                &n,
                &ic_ifact,
                keep.as_ptr(),
                fact.as_ptr(),
                &lfact,
                newfac.as_mut_ptr(),
                &lnew,
                ifact.as_ptr(),
                &lifact,
                newifc.as_mut_ptr(),
                &linew,
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);

        let a_dense = [
            [4.0, 1.0, 0.0, 1.0, 0.0],
            [1.0, 3.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 2.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0],
        ];
        let x_true = [
            [1.0, -2.0, 3.0, -0.5, 2.5],
            [0.2, 0.4, 0.6, 0.8, 1.0],
            [-1.5, 2.0, -0.25, 4.0, -3.0],
        ];
        let nrhs: c_int = 3;
        let lrhs: c_int = 7;
        let mut rhs = vec![999.0f64; (lrhs * nrhs) as usize];
        for c in 0..3 {
            for i in 0..5 {
                let mut s = 0.0;
                for j in 0..5 {
                    s += a_dense[i][j] * x_true[c][j];
                }
                rhs[c * (lrhs as usize) + i] = s;
            }
        }

        let job1: c_int = 1;
        let lwork: c_int = n * nrhs;
        let mut work = vec![0.0f64; lwork as usize];
        unsafe {
            ma57cd_(
                &job1,
                &n,
                fact.as_ptr(),
                &lfact,
                newifc.as_ptr(),
                &linew,
                &nrhs,
                rhs.as_mut_ptr(),
                &lrhs,
                work.as_mut_ptr(),
                &lwork,
                iwork_bd.as_mut_ptr(),
                icntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert_eq!(info[23], 2);
        assert_eq!(info[24], 5);
        for c in 0..3 {
            for i in 0..5 {
                assert!((rhs[c * (lrhs as usize) + i] - x_true[c][i]).abs() < 1e-13);
            }
            assert_eq!(rhs[c * (lrhs as usize) + 5], 999.0);
            assert_eq!(rhs[c * (lrhs as usize) + 6], 999.0);
        }

        let mut b_dd = [0.0f64; 5];
        for i in 0..5 {
            for j in 0..5 {
                b_dd[i] += a_dense[i][j] * x_true[2][j];
            }
        }
        let one: c_int = 1;
        let mut x_dd = [0.0f64; 5];
        let mut resid_dd = [0.0f64; 5];
        let mut w_dd = [0.0f64; 25];
        let mut iw_dd = [0 as c_int; 5];
        icntl[8] = 2;
        unsafe {
            ma57dd_(
                &one,
                &n,
                &ne,
                vals.as_ptr(),
                irn.as_ptr(),
                jcn.as_ptr(),
                fact.as_ptr(),
                &lfact,
                newifc.as_ptr(),
                &linew,
                b_dd.as_ptr(),
                x_dd.as_mut_ptr(),
                resid_dd.as_mut_ptr(),
                w_dd.as_mut_ptr(),
                iw_dd.as_mut_ptr(),
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
                rinfo.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert!(rinfo[6] < 1e-14);
        for i in 0..5 {
            assert!((x_dd[i] - x_true[2][i]).abs() < 1e-13);
            assert!(resid_dd[i].abs() < 1e-13);
        }
    }

    #[test]
    fn test_bug1_and_bug2_unscaled_active_set_barrier_bomb_and_small_u() {
        // Strictly nonsingular 7x7 coupled active-set KKT matrix (exact inertia: 5 pos, 2 neg, rank=7)
        // tested unscaled (ICNTL(15)=0) across Sigma in {1e10, 1e14, 1e16} and u in {0.01, 1e-8}.
        for &sigma in &[1e10_f64, 1e14_f64, 1e16_f64] {
            let mut k = [[0.0f64; 7]; 7];
            for (i, row) in k.iter_mut().enumerate().take(5) {
                for cell in row.iter_mut().take(5) {
                    *cell = 0.1;
                }
                row[i] += if i < 4 { sigma } else { 1.0 };
            }
            let j_mat = [[1.0, 0.5, 0.25, 0.1, 1.0], [0.2, 1.0, -0.5, 0.5, 1.0]];
            for (r, j_row) in j_mat.iter().enumerate() {
                for (c, &val) in j_row.iter().enumerate() {
                    k[5 + r][c] = val;
                    k[c][5 + r] = val;
                }
                k[5 + r][5 + r] = -1e-8;
            }
            let mut irn = Vec::new();
            let mut jcn = Vec::new();
            let mut vals = Vec::new();
            for c in 0..7 {
                for (r, row) in k.iter().enumerate().skip(c) {
                    if row[c] != 0.0 {
                        irn.push((r + 1) as c_int);
                        jcn.push((c + 1) as c_int);
                        vals.push(row[c]);
                    }
                }
            }
            let n: c_int = 7;
            let ne: c_int = vals.len() as c_int;
            for &u in &[0.01_f64, 1e-8_f64] {
                let mut cntl = [0.0f64; 5];
                let mut icntl = [0 as c_int; 20];
                unsafe { ma57id_(cntl.as_mut_ptr(), icntl.as_mut_ptr()) };
                cntl[0] = u;
                assert_eq!(icntl[14], 0, "default MA57 must test unscaled path");

                let lkeep: c_int = 256;
                let mut keep = vec![0 as c_int; 256];
                let mut iw_ad = vec![0 as c_int; 64];
                let mut info = [0 as c_int; 40];
                let mut rinfo = [0.0f64; 20];
                unsafe {
                    ma57ad_(
                        &n,
                        &ne,
                        irn.as_ptr(),
                        jcn.as_ptr(),
                        &lkeep,
                        keep.as_mut_ptr(),
                        iw_ad.as_mut_ptr(),
                        icntl.as_ptr(),
                        info.as_mut_ptr(),
                        rinfo.as_mut_ptr(),
                    );
                }
                assert_eq!(info[0], 0);

                let lf: c_int = 256;
                let lif: c_int = 256;
                let mut fact = vec![0.0f64; 256];
                let mut ifact = vec![0 as c_int; 256];
                unsafe {
                    ma57bd_(
                        &n,
                        &ne,
                        vals.as_ptr(),
                        fact.as_mut_ptr(),
                        &lf,
                        ifact.as_mut_ptr(),
                        &lif,
                        &lkeep,
                        keep.as_ptr(),
                        iw_ad.as_mut_ptr(),
                        icntl.as_ptr(),
                        cntl.as_ptr(),
                        info.as_mut_ptr(),
                        rinfo.as_mut_ptr(),
                    );
                }
                assert_eq!(info[0], 0, "sigma={sigma:e} u={u:e} false singularity");
                assert_eq!(info[23], 2, "sigma={sigma:e} u={u:e} wrong negev");
                assert_eq!(info[24], 7, "sigma={sigma:e} u={u:e} wrong rank");
            }
        }
    }

    #[test]
    fn test_bug4_ma57_260_live_handles_no_eviction_and_overlap_reclaim() {
        let n: c_int = 2;
        let ne: c_int = 2;
        let irn: [c_int; 2] = [1, 2];
        let jcn: [c_int; 2] = [1, 2];
        let vals: [f64; 2] = [2.0, -3.0];
        let mut cntl = [0.0f64; 5];
        let mut icntl = [0 as c_int; 20];
        unsafe { ma57id_(cntl.as_mut_ptr(), icntl.as_mut_ptr()) };

        let lkeep: c_int = 64;
        let lf: c_int = 64;
        let lif: c_int = 64;
        let mut iwork = vec![0 as c_int; 16];
        let mut info = [0 as c_int; 40];
        let mut rinfo = [0.0f64; 20];

        let mut live: Vec<(Vec<c_int>, Vec<f64>, Vec<c_int>)> = Vec::with_capacity(260);
        for _ in 0..260 {
            let mut keep = vec![0 as c_int; 64];
            let mut fact = vec![0.0f64; 64];
            let mut ifact = vec![0 as c_int; 64];
            unsafe {
                ma57ad_(
                    &n,
                    &ne,
                    irn.as_ptr(),
                    jcn.as_ptr(),
                    &lkeep,
                    keep.as_mut_ptr(),
                    iwork.as_mut_ptr(),
                    icntl.as_ptr(),
                    info.as_mut_ptr(),
                    rinfo.as_mut_ptr(),
                );
                assert_eq!(info[0], 0);
                ma57bd_(
                    &n,
                    &ne,
                    vals.as_ptr(),
                    fact.as_mut_ptr(),
                    &lf,
                    ifact.as_mut_ptr(),
                    &lif,
                    &lkeep,
                    keep.as_ptr(),
                    iwork.as_mut_ptr(),
                    icntl.as_ptr(),
                    cntl.as_ptr(),
                    info.as_mut_ptr(),
                    rinfo.as_mut_ptr(),
                );
                assert_eq!(info[0], 0);
            }
            live.push((keep, fact, ifact));
        }

        // Handle #0 must STILL be alive (not LRU-evicted at 256).
        let (_, ref fact0, ref ifact0) = live[0];
        let mut rhs = [4.0f64, -9.0f64];
        let mut work = [0.0f64; 4];
        let (job, nrhs, lrhs, lwork): (c_int, c_int, c_int, c_int) = (1, 1, 2, 2);
        unsafe {
            ma57cd_(
                &job,
                &n,
                fact0.as_ptr(),
                &lf,
                ifact0.as_ptr(),
                &lif,
                &nrhs,
                rhs.as_mut_ptr(),
                &lrhs,
                work.as_mut_ptr(),
                &lwork,
                iwork.as_mut_ptr(),
                icntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert!((rhs[0] - 2.0).abs() < 1e-13);
        assert!((rhs[1] - 3.0).abs() < 1e-13);

        // Zeroing a reused buffer and re-analyzing/re-factoring at the same address must reclaim
        // the prior slot cleanly without leaking active MA27 handles.
        let mut icntl27 = [0i32; 30];
        let mut cntl27 = [0.0f64; 5];
        unsafe { ma27id_(icntl27.as_mut_ptr(), cntl27.as_mut_ptr()) };
        let liw: i32 = 64;
        let la: i32 = 64;
        let mut ikeep = vec![0i32; 6];
        let mut iw = vec![0i32; 64];
        let mut iw1 = vec![0i32; 4];
        let mut a_work = vec![0.0f64; 64];
        let mut nsteps = 0i32;
        let iflag = 0i32;
        let mut maxfrt = 0i32;
        let mut ops = 0.0f64;
        let mut info27 = [0i32; 20];
        let h_start = native_hsl_ma27_active_handles();
        for _ in 0..20 {
            ikeep.fill(0);
            iw.fill(0);
            a_work[..2].copy_from_slice(&vals);
            unsafe {
                ma27ad_(
                    &n,
                    &ne,
                    irn.as_ptr(),
                    jcn.as_ptr(),
                    iw.as_mut_ptr(),
                    &liw,
                    ikeep.as_mut_ptr(),
                    iw1.as_mut_ptr(),
                    &mut nsteps,
                    &iflag,
                    icntl27.as_ptr(),
                    cntl27.as_ptr(),
                    info27.as_mut_ptr(),
                    &mut ops,
                );
                ma27bd_(
                    &n,
                    &ne,
                    irn.as_ptr(),
                    jcn.as_ptr(),
                    a_work.as_mut_ptr(),
                    &la,
                    iw.as_mut_ptr(),
                    &liw,
                    ikeep.as_ptr(),
                    &nsteps,
                    &mut maxfrt,
                    iw1.as_mut_ptr(),
                    icntl27.as_ptr(),
                    cntl27.as_ptr(),
                    info27.as_mut_ptr(),
                );
            }
            assert_eq!(info27[0], 0);
        }
        let h_end = native_hsl_ma27_active_handles();
        assert!(
            h_end <= h_start + 2,
            "reused zeroed MA27 buffers leaked handles: {h_start} -> {h_end}"
        );
    }

    #[test]
    fn test_bug5_ma27cd_preserves_info15_negev() {
        let mut icntl = [0i32; 30];
        let mut cntl = [0.0f64; 5];
        unsafe { ma27id_(icntl.as_mut_ptr(), cntl.as_mut_ptr()) };

        let n = 2i32;
        let nz = 2i32;
        let irn = [1i32, 2];
        let icn = [1i32, 2];
        let vals = [4.0f64, -5.0];
        let liw = 64i32;
        let la = 64i32;
        let mut iw = vec![0i32; 64];
        let mut ikeep = vec![0i32; 6];
        let mut iw1 = vec![0i32; 4];
        let mut nsteps = 0i32;
        let iflag = 0i32;
        let mut maxfrt = 0i32;
        let mut ops = 0.0f64;
        let mut info = [0i32; 20];

        unsafe {
            ma27ad_(
                &n,
                &nz,
                irn.as_ptr(),
                icn.as_ptr(),
                iw.as_mut_ptr(),
                &liw,
                ikeep.as_mut_ptr(),
                iw1.as_mut_ptr(),
                &mut nsteps,
                &iflag,
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
                &mut ops,
            );
        }
        assert_eq!(info[0], 0);

        let mut a_work = vec![0.0f64; 64];
        a_work[..2].copy_from_slice(&vals);
        unsafe {
            ma27bd_(
                &n,
                &nz,
                irn.as_ptr(),
                icn.as_ptr(),
                a_work.as_mut_ptr(),
                &la,
                iw.as_mut_ptr(),
                &liw,
                ikeep.as_ptr(),
                &nsteps,
                &mut maxfrt,
                iw1.as_mut_ptr(),
                icntl.as_ptr(),
                cntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert_eq!(info[14], 1);

        let mut rhs = [8.0f64, -10.0];
        let mut w = vec![0.0f64; 16];
        unsafe {
            ma27cd_(
                &n,
                a_work.as_ptr(),
                &la,
                iw.as_ptr(),
                &liw,
                w.as_mut_ptr(),
                &maxfrt,
                rhs.as_mut_ptr(),
                iw1.as_mut_ptr(),
                &nsteps,
                icntl.as_ptr(),
                info.as_mut_ptr(),
            );
        }
        assert_eq!(info[0], 0);
        assert_eq!(info[14], 1, "ma27cd_ must not clobber INFO(15) [NEGEV]");
        assert!((rhs[0] - 2.0).abs() < 1e-13);
        assert!((rhs[1] - 2.0).abs() < 1e-13);
    }
}
