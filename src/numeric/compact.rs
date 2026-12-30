//! Automatic flat-arena narrow-band / simplicial `LDL^T` fast path for low-treewidth matrices
//! (e.g., 1D optimal-control / trajectory-optimization chains such as `dtoc5`, `trainf`,
//! `optmass`, `cops_camshape`, `cops_rocket`, `cops_glider`, `emfl100_5_5`).
//!
//! Narrow elimination trees, including serial low-width problems with
//! a small minority of larger fronts, bypass per-supernode `FrontFactorData` heap
//! allocations, `FrontWorkspace` / `CbBufferPool` / `DisjointVec` machinery, and thread-pool
//! dispatch completely:
//! 1. **Flat contiguous factor arena** (`CompactFactor`): 6 recycled `Vec`s total regardless of
//!    supernode count (`0` steady-state heap allocations across consecutive IPM iterations).
//! 2. **LIFO flat contribution-block stack** (`CompactWorkspace`): O(1) postorder push/pop
//!    directly in L1/L2 cache matching classic MA27/MA57 stack assembly.
//! 3. **Stack-resident micro-factorization** (`[f64; 32 * 32]` + `factor_front_small_into` +
//!    inline 1-col fast path) with speculative `1x1`/`2x2` pivot-sequence replay across IPM
//!    iterations and automatic exact fallback on delayed-pivot bursts (`front_size > 32`).
//! 4. **Linear-stream triangular solves** (fused forward `L` + `D^{-1}`, backward `L^T`,
//!    separate MA57CD jobs 2/3/4, and multi-RHS batch solves) with specialized `nelim == 1, 2`
//!    inner loops and zero pointer chasing.

use crate::SolverOptions;
use crate::kernel::dense_ldlt::{
    PivotHintRef, SMALL_FAST_MAX, cancel_scale_from_tol, factor_front_partial_in_place_with_gamma,
    factor_front_small_into, pivot_tol_diag,
};
use crate::matrix::SolverError;
use crate::numeric::multifrontal::{FactorStats, PivotReplay};
use crate::numeric::solve::solve_2x2_sym;
use crate::symbolic::assembly::SymbolicAnalysis;

/// Per-supernode descriptor inside [`CompactFactor`] (24 bytes, cache-friendly).
#[derive(Clone, Copy, Debug)]
pub struct CompactSnMeta {
    /// Start offset of this supernode's `front_size * nelim` column-major `L` panel in `l_vals`.
    pub(crate) l_off: usize,
    /// Start offset of this supernode's `front_size` global permuted row indices in `front_rows`.
    pub(crate) rows_off: u32,
    /// Start offset of this supernode's `nelim` diagonal pivot descriptors in `d_diag`/`d_sub`/`pivot_type`.
    pub(crate) d_off: u32,
    /// Total frontal matrix dimension (`nelim + delayed + update`).
    pub(crate) front_size: u16,
    /// Number of eliminated columns in this supernode.
    pub(crate) nelim: u16,
}

/// Flat contiguous arena holding an entire narrow-front `L D L^T` factorization with zero
/// per-supernode heap allocations.
#[derive(Clone, Debug, Default)]
pub struct CompactFactor {
    pub(super) mixed_width: bool,
    pub(crate) n: usize,
    pub(crate) sn_meta: Vec<CompactSnMeta>,
    pub(crate) front_rows: Vec<u32>,
    pub(crate) l_vals: Vec<f64>,
    pub(crate) d_diag: Vec<f64>,
    pub(crate) d_sub: Vec<f64>,
    pub(crate) pivot_type: Vec<i8>,
}

impl CompactFactor {
    pub fn clear_keep_capacity(&mut self) {
        self.n = 0;
        self.mixed_width = false;
        self.sn_meta.clear();
        self.front_rows.clear();
        self.l_vals.clear();
        self.d_diag.clear();
        self.d_sub.clear();
        self.pivot_type.clear();
    }

    pub fn release(&mut self) {
        *self = Self::default();
    }
}

/// Cached per-supernode `1x1`/`2x2` pivot sequence from the previous IPM iteration for
/// zero-allocation speculative replay on narrow (`CompactFactor`) fronts.
#[derive(Clone, Debug, Default)]
pub(crate) struct PivotSequenceCache {
    pub num_sn: usize,
    pub has_hint: Vec<bool>,
    pub has_perm: Vec<bool>,
    pub offsets: Vec<usize>,
    pub col_order: Vec<u16>,
    pub pivot_type: Vec<i8>,
}

impl PivotSequenceCache {
    pub(crate) fn clear(&mut self) {
        self.num_sn = 0;
        self.has_hint.clear();
        self.has_perm.clear();
        self.offsets.clear();
        self.col_order.clear();
        self.pivot_type.clear();
    }

    pub(crate) fn prepare_for_sym(&mut self, sym: &SymbolicAnalysis) -> Result<(), SolverError> {
        let num_sn = sym.num_supernodes();
        if self.num_sn == num_sn && self.offsets == sym.sn_ptr && self.col_order.len() == sym.n {
            return Ok(());
        }
        self.clear();
        reserve_entries(&mut self.has_hint, num_sn)?;
        reserve_entries(&mut self.has_perm, num_sn)?;
        reserve_entries(&mut self.offsets, sym.sn_ptr.len())?;
        reserve_entries(&mut self.col_order, sym.n)?;
        reserve_entries(&mut self.pivot_type, sym.n)?;
        self.num_sn = num_sn;
        self.has_hint.resize(num_sn, false);
        self.has_perm.resize(num_sn, false);
        self.offsets.extend_from_slice(&sym.sn_ptr);
        self.col_order.resize(sym.n, 0);
        self.pivot_type.resize(sym.n, 0);
        Ok(())
    }

    #[inline]
    pub(crate) fn hint_for(&self, s: usize, base_ncols: usize) -> Option<PivotHintRef<'_>> {
        if s >= self.num_sn || !self.has_hint[s] || base_ncols < 2 {
            return None;
        }
        let lo = self.offsets[s];
        let hi = self.offsets[s + 1];
        if hi - lo != base_ncols {
            return None;
        }
        let col_order = if self.has_perm[s] {
            &self.col_order[lo..hi]
        } else {
            &[]
        };
        Some(PivotHintRef {
            col_order,
            pivot_type: &self.pivot_type[lo..hi],
        })
    }

    #[inline]
    pub(crate) fn record_from_usize(
        &mut self,
        s: usize,
        col_start: usize,
        base_ncols: usize,
        nelim: usize,
        num_zero: usize,
        front_rows: &[usize],
        pivot_type: &[i8],
    ) {
        if s >= self.num_sn {
            return;
        }
        if nelim == 0
            || nelim > base_ncols
            || num_zero > 0
            || base_ncols < 2
            || base_ncols > u16::MAX as usize
        {
            self.has_hint[s] = false;
            return;
        }
        let lo = self.offsets[s];
        let hi = self.offsets[s + 1];
        if hi - lo != base_ncols {
            self.has_hint[s] = false;
            return;
        }
        let mut non_ident = false;
        let dst_ord = &mut self.col_order[lo..hi];
        for j in 0..base_ncols {
            let r = front_rows[j];
            if r < col_start || r >= col_start + base_ncols {
                self.has_hint[s] = false;
                return;
            }
            let local = (r - col_start) as u16;
            if local as usize != j {
                non_ident = true;
            }
            dst_ord[j] = local;
        }
        // A partial permutation also reorders the rejected suffix. With
        // changing barriers that suffix can be admissible on the next
        // iteration. Keep its dynamic search order intact.
        if non_ident && nelim < base_ncols {
            self.has_hint[s] = false;
            return;
        }
        self.pivot_type[lo..lo + nelim].copy_from_slice(&pivot_type[..nelim]);
        self.pivot_type[lo + nelim..hi].fill(0);
        self.has_perm[s] = non_ident;
        self.has_hint[s] = true;
    }
}

#[derive(Clone, Copy, Debug)]
struct CompactCbMeta {
    sn: u32,
    data_off: usize,
    gamma_off: usize,
    del_off: usize,
    size: u32,
    num_delayed: u32,
}

// The serial path with occasional larger fronts must reproduce the
// multifrontal replay order even with incoming delays. Rotate just the
// row identities and pivot tags. The large numeric arrays stay in place.
#[derive(Default)]
struct CompactHistory {
    nodes: Vec<CompactSnMeta>,
    rows: Vec<u32>,
    kinds: Vec<i8>,
    replay: PivotReplay,
}

impl CompactHistory {
    fn rotate(&mut self, f: &mut CompactFactor) {
        std::mem::swap(&mut self.nodes, &mut f.sn_meta);
        std::mem::swap(&mut self.rows, &mut f.front_rows);
        std::mem::swap(&mut self.kinds, &mut f.pivot_type);
    }

    fn hint(
        &mut self,
        s: usize,
        first: usize,
        base: usize,
        target: usize,
        rows: &[usize],
    ) -> Option<PivotHintRef<'_>> {
        let old = self.nodes.get(s)?;
        let r = old.rows_off as usize;
        let d = old.d_off as usize;
        self.replay.capture_rows(
            self.rows[r..r + old.front_size as usize]
                .iter()
                .map(|&v| v as usize),
            &self.kinds[d..d + old.nelim as usize],
            first,
            base,
            target,
            rows.len(),
        );
        self.replay.hint(&rows[base..target])
    }
}

/// Recycled scratch buffers for the compact narrow-front factorizer.
#[derive(Default)]
pub(crate) struct CompactWorkspace {
    history: CompactHistory,
    assembly_error: AssemblyError,
    cb_data: Vec<f64>,
    cb_gamma: Vec<f64>,
    cb_delayed_rows: Vec<u32>,
    cb_meta: Vec<CompactCbMeta>,
    popped_cbs: Vec<CompactCbMeta>,
    child_delayed_offsets: Vec<usize>,
    map_buf: Vec<usize>,
    overflow_front: Vec<f64>,
    overflow_rows: Vec<usize>,
    overflow_gamma: Vec<f64>,
}

impl CompactWorkspace {
    pub(crate) fn clear_keep_capacity(&mut self) {
        self.cb_data.clear();
        self.cb_gamma.clear();
        self.cb_delayed_rows.clear();
        self.cb_meta.clear();
        self.popped_cbs.clear();
        self.child_delayed_offsets.clear();
        self.map_buf.clear();
    }
}

/// The arena is most useful when nearly all fronts fit on the stack.
/// Bound the exceptional widths and total fill so that a few dense
/// fronts cannot force a large problem through the serial path.
#[inline]
pub(crate) fn is_compact_eligible(sym: &SymbolicAnalysis, threads: usize) -> bool {
    if sym.n < 32
        || sym.n >= u32::MAX as usize
        || sym.num_supernodes() < 8
        || sym.sn_row_idx.len() >= u32::MAX as usize
    {
        return false;
    }
    if sym.max_front_size <= SMALL_FAST_MAX {
        return sym.est_nnz_l <= sym.n.saturating_mul(20);
    }
    if threads != 1
        || sym.n < 1024
        || sym.num_supernodes() < 128
        || sym.max_front_size > 256
        || sym.est_nnz_l > sym.n.saturating_mul(32)
    {
        return false;
    }
    let limit = sym.num_supernodes() / 10;
    sym.sn_row_ptr
        .windows(2)
        .filter(|w| w[1] - w[0] > SMALL_FAST_MAX)
        .nth(limit)
        .is_none()
}

/// Compensation for high fan-in. Bound the scratch to a small front
/// and retain the original arithmetic on larger ones. The same row can
/// receive correlated contributions from thousands of leaves.
#[derive(Default)]
pub(super) struct AssemblyError(Vec<f64>);

impl AssemblyError {
    pub(super) fn reset(&mut self, ld: usize, children: usize) -> Result<(), SolverError> {
        self.0.clear();
        if children >= 16 && ld <= 128 {
            reserve_entries(&mut self.0, ld * ld)?;
            self.0.resize(ld * ld, 0.);
        }
        Ok(())
    }

    pub(super) fn apply(&self, front: &mut [f64]) {
        for (sum, &lo) in front.iter_mut().zip(&self.0) {
            if lo != 0. {
                *sum += lo;
            }
        }
    }
}

/// An error estimate for assembling many small contribution blocks. A hub
/// can lose more precision adding thousands of small terms than the usual
/// pivot tolerance allows. TwoSum isolates each actual addition error, in
/// the same order as regular extend-add. Keep the largest error per row of
/// a block, then convert it to the units used by the gamma pivot tests.
pub(super) fn extend_add_many(
    correction: &mut AssemblyError,
    front: &mut [f64],
    gamma: &mut [f64],
    ld: usize,
    cb: &[f64],
    map: &[usize],
) {
    debug_assert!(map.len() <= SMALL_FAST_MAX);
    let mut error = [0.0_f64; SMALL_FAST_MAX];
    let mut off = 0;
    for (j, &pj) in map.iter().enumerate() {
        for (i, &pi) in map.iter().enumerate().skip(j) {
            let pos = pi.min(pj) * ld + pi.max(pj);
            let a = front[pos];
            let b = cb[off];
            let sum = a + b;
            let lo = super::addition_error(a, b, sum);
            if !correction.0.is_empty() {
                correction.0[pos] += lo;
            }
            let err = lo.abs();
            error[i] = error[i].max(err);
            error[j] = error[j].max(err);
            front[pos] = sum;
            off += 1;
        }
    }
    let factor = cancel_scale_from_tol(1.0).recip();
    for (&p, &err) in map.iter().zip(&error) {
        gamma[p] += err * factor;
    }
}

/// Extend-add a packed lower-triangular child CB into `front` using `rel_map` (fast path:
/// `num_delayed == 0`, `rel_map` is strictly increasing so `pi >= pj` whenever `i >= j`).
#[inline]
fn extend_add_compact_fast(
    front: &mut [f64],
    front_size: usize,
    cb: &[f64],
    cb_size: usize,
    rel_map: &[usize],
) {
    debug_assert_eq!(rel_map.len(), cb_size);
    let mut off = 0usize;
    for j in 0..cb_size {
        let pj = unsafe { *rel_map.get_unchecked(j) };
        let col_base = pj * front_size;
        let len = cb_size - j;
        for d in 0..len {
            let pi = unsafe { *rel_map.get_unchecked(j + d) };
            unsafe {
                *front.get_unchecked_mut(col_base + pi) += *cb.get_unchecked(off + d);
            }
        }
        off += len;
    }
}

/// General extend-add when child delayed pivots make `map` non-monotonic.
#[inline]
fn extend_add_compact_general(
    front: &mut [f64],
    front_size: usize,
    cb: &[f64],
    cb_size: usize,
    map: &[usize],
) {
    debug_assert_eq!(map.len(), cb_size);
    let mut off = 0usize;
    for j in 0..cb_size {
        let pj = unsafe { *map.get_unchecked(j) };
        let len = cb_size - j;
        for d in 0..len {
            let pi = unsafe { *map.get_unchecked(j + d) };
            let v = unsafe { *cb.get_unchecked(off + d) };
            if pi >= pj {
                unsafe {
                    *front.get_unchecked_mut(pj * front_size + pi) += v;
                }
            } else {
                unsafe {
                    *front.get_unchecked_mut(pi * front_size + pj) += v;
                }
            }
        }
        off += len;
    }
}

#[inline]
fn reserve_entries<T>(data: &mut Vec<T>, count: usize) -> Result<(), SolverError> {
    data.try_reserve(count).map_err(|_| {
        SolverError::OutOfMemory(format!(
            "cannot reserve {count} additional compact entries of {} bytes",
            size_of::<T>()
        ))
    })
}

/// Perform flat-arena narrow-band / simplicial `LDL^T` factorization directly in postorder
/// with zero per-supernode heap allocations, exact Bunch-Kaufman/APTP `1x1`/`2x2` pivoting,
/// exact inertia, and speculative pivot-sequence replay.
#[allow(clippy::too_many_arguments)]
pub(super) fn factor_compact_reuse(
    sym: &SymbolicAnalysis,
    perm_vals: &[f64],
    mut guard: Option<&mut super::rank::RankGuard>,
    opts: &SolverOptions,
    nnz_a: usize,
    compact: &mut CompactFactor,
    ws: &mut CompactWorkspace,
    pivot_cache: &mut PivotSequenceCache,
    max_front_bytes: usize,
) -> Result<FactorStats, SolverError> {
    let n = sym.n;
    let num_sn = sym.num_supernodes();

    let mixed_width = sym.max_front_size > SMALL_FAST_MAX;
    if mixed_width {
        ws.history.rotate(compact);
    } else {
        pivot_cache.prepare_for_sym(sym)?;
    }
    compact.clear_keep_capacity();
    compact.n = n;
    compact.mixed_width = mixed_width;
    ws.clear_keep_capacity();

    let est_rows = sym.sn_row_idx.len().saturating_add(sym.n / 4);
    let est_l = sym.est_nnz_l.saturating_mul(2).max(n.saturating_mul(4));
    reserve_entries(&mut compact.sn_meta, num_sn)?;
    reserve_entries(&mut compact.front_rows, est_rows)?;
    reserve_entries(&mut compact.l_vals, est_l)?;
    reserve_entries(&mut compact.d_diag, n)?;
    reserve_entries(&mut compact.d_sub, n)?;
    reserve_entries(&mut compact.pivot_type, n)?;

    let mut stats = FactorStats {
        n,
        nnz_a,
        num_supernodes: num_sn,
        symbolic_ms: sym.symbolic_ms,
        ..Default::default()
    };
    let mut total_eliminated = 0usize;

    let mut stack_front = [0.0f64; SMALL_FAST_MAX * SMALL_FAST_MAX];
    let mut stack_rows = [0usize; SMALL_FAST_MAX];
    let mut stack_gamma = [0.0f64; SMALL_FAST_MAX];
    let mut stack_d_diag = [0.0f64; SMALL_FAST_MAX];
    let mut stack_d_sub = [0.0f64; SMALL_FAST_MAX];
    let mut stack_piv = [0i8; SMALL_FAST_MAX];

    let base_u = if opts.pivot_threshold.is_finite() {
        opts.pivot_threshold.clamp(1e-12, 0.5)
    } else {
        0.01
    };
    let base_small_tol = if opts.small_pivot_tol.is_finite() {
        opts.small_pivot_tol.max(0.0)
    } else {
        1e-15
    };
    let base_cancel_scale = cancel_scale_from_tol(base_small_tol);
    let base_static_reg = if opts.static_reg.is_finite() {
        opts.static_reg.max(0.0)
    } else {
        0.0
    };

    for s in 0..num_sn {
        let col_start = sym.sn_ptr[s];
        let col_end = sym.sn_ptr[s + 1];
        let base_ncols = col_end - col_start;
        let base_rows = &sym.sn_row_idx[sym.sn_row_ptr[s]..sym.sn_row_ptr[s + 1]];
        let base_update_rows = &base_rows[base_ncols..];
        let children = &sym.sn_children[sym.sn_children_ptr[s]..sym.sn_children_ptr[s + 1]];
        let parent = sym.sn_parent[s];
        let is_root = parent < 0;

        // 1. Pop child CBs from top of LIFO stack (children are ascending in postorder, so
        //    reverse child order matches the stack top).
        ws.popped_cbs.clear();
        reserve_entries(&mut ws.popped_cbs, children.len())?;
        let mut num_child_delayed = 0usize;
        let mut truncate_data_to = ws.cb_data.len();
        let mut truncate_gamma_to = ws.cb_gamma.len();
        let mut truncate_del_to = ws.cb_delayed_rows.len();

        for &c in children.iter().rev() {
            if let Some(&top) = ws.cb_meta.last()
                && top.sn == c as u32
            {
                ws.cb_meta.pop();
                num_child_delayed += top.num_delayed as usize;
                if top.data_off < truncate_data_to {
                    truncate_data_to = top.data_off;
                }
                if top.gamma_off < truncate_gamma_to {
                    truncate_gamma_to = top.gamma_off;
                }
                if top.del_off < truncate_del_to {
                    truncate_del_to = top.del_off;
                }
                ws.popped_cbs.push(top);
            }
        }

        let n_elim_target = base_ncols + num_child_delayed;
        let front_size = base_rows.len() + num_child_delayed;
        if front_size > u16::MAX as usize {
            return Err(SolverError::OutOfMemory(format!(
                "compact front_size {front_size} exceeds u16::MAX"
            )));
        }

        if front_size
            .saturating_mul(front_size)
            .saturating_mul(size_of::<f64>())
            > max_front_bytes
        {
            return Err(SolverError::OutOfMemory(format!(
                "delayed compact front {front_size} exceeds the {max_front_bytes} byte limit"
            )));
        }
        let use_stack = front_size <= SMALL_FAST_MAX;
        let (front_slice, rows_slice, gamma_slice): (&mut [f64], &mut [usize], &mut [f64]) =
            if use_stack {
                let f_len = front_size * front_size;
                let fs = &mut stack_front[..f_len];
                fs.fill(0.0);
                let gs = &mut stack_gamma[..front_size];
                gs.fill(0.0);
                (fs, &mut stack_rows[..front_size], gs)
            } else {
                let f_len = front_size * front_size;
                if ws.overflow_front.len() < f_len {
                    ws.overflow_front
                        .try_reserve_exact(f_len - ws.overflow_front.len())
                        .map_err(|_| {
                            SolverError::OutOfMemory(format!("compact front {front_size}"))
                        })?;
                    ws.overflow_front.resize(f_len, 0.0);
                }
                let fs = &mut ws.overflow_front[..f_len];
                fs.fill(0.0);
                if ws.overflow_rows.len() < front_size {
                    let extra = front_size - ws.overflow_rows.len();
                    reserve_entries(&mut ws.overflow_rows, extra)?;
                    ws.overflow_rows.resize(front_size, 0);
                }
                if ws.overflow_gamma.len() < front_size {
                    let extra = front_size - ws.overflow_gamma.len();
                    reserve_entries(&mut ws.overflow_gamma, extra)?;
                    ws.overflow_gamma.resize(front_size, 0.0);
                }
                let gs = &mut ws.overflow_gamma[..front_size];
                gs.fill(0.0);
                (fs, &mut ws.overflow_rows[..front_size], gs)
            };

        // 2. Populate `front_rows`.
        if num_child_delayed == 0 {
            rows_slice.copy_from_slice(base_rows);
        } else {
            rows_slice[..base_ncols].copy_from_slice(&base_rows[..base_ncols]);
            let mut cursor = base_ncols;
            ws.child_delayed_offsets.clear();
            reserve_entries(&mut ws.child_delayed_offsets, ws.popped_cbs.len())?;
            for cb in ws.popped_cbs.iter().rev() {
                ws.child_delayed_offsets.push(cursor);
                let nd = cb.num_delayed as usize;
                if nd > 0 {
                    let del_slice = &ws.cb_delayed_rows[cb.del_off..cb.del_off + nd];
                    for (k, &r) in del_slice.iter().enumerate() {
                        rows_slice[cursor + k] = r as usize;
                    }
                    cursor += nd;
                }
            }
            rows_slice[n_elim_target..].copy_from_slice(base_update_rows);
        }

        // 3. Assemble original matrix lower-triangle entries into `front_slice`.
        for col in col_start..col_end {
            let local_col = col - col_start;
            let col_base = local_col * front_size;
            let mut upd_pos = 0usize;
            let upd_len = base_update_rows.len();

            for k in sym.perm_col_ptr[col]..sym.perm_col_ptr[col + 1] {
                let row = unsafe { *sym.perm_row_idx.get_unchecked(k) };
                let val = unsafe { *perm_vals.get_unchecked(k) };
                let local_row = if row < col_end {
                    row - col_start
                } else {
                    if upd_pos < upd_len && base_update_rows[upd_pos] > row {
                        upd_pos = 0;
                    }
                    // Linear scan beats binary_search for tiny narrow update row lists.
                    if upd_len - upd_pos <= 16 {
                        while upd_pos < upd_len && base_update_rows[upd_pos] < row {
                            upd_pos += 1;
                        }
                    } else if base_update_rows[upd_pos] != row {
                        let rel = base_update_rows[upd_pos..]
                            .binary_search(&row)
                            .expect("symbolic pattern missing original matrix row");
                        upd_pos += rel;
                    }
                    let lr = n_elim_target + upd_pos;
                    upd_pos += 1;
                    lr
                };

                if local_row >= local_col {
                    unsafe {
                        *front_slice.get_unchecked_mut(col_base + local_row) += val;
                    }
                    if local_row == local_col {
                        unsafe {
                            *gamma_slice.get_unchecked_mut(local_row) += val.abs();
                        }
                    }
                } else {
                    unsafe {
                        *front_slice.get_unchecked_mut(local_row * front_size + local_col) += val;
                    }
                }
            }
        }

        // 4. Extend-add popped child CBs in ascending child order, then truncate LIFO stack in O(1).
        if !ws.popped_cbs.is_empty() {
            ws.assembly_error.reset(front_size, ws.popped_cbs.len())?;
            if num_child_delayed == 0 {
                for cb in ws.popped_cbs.iter().rev() {
                    let c = cb.sn as usize;
                    let cb_size = cb.size as usize;
                    let rel_map = &sym.sn_rel_map[sym.sn_rel_map_ptr[c]..sym.sn_rel_map_ptr[c + 1]];
                    let packed_len = cb_size * (cb_size + 1) / 2;
                    let cb_vals = &ws.cb_data[cb.data_off..cb.data_off + packed_len];
                    if ws.popped_cbs.len() >= 16 && cb_size <= SMALL_FAST_MAX {
                        extend_add_many(
                            &mut ws.assembly_error,
                            front_slice,
                            gamma_slice,
                            front_size,
                            cb_vals,
                            rel_map,
                        );
                    } else {
                        extend_add_compact_fast(front_slice, front_size, cb_vals, cb_size, rel_map);
                    }
                    let cb_g = &ws.cb_gamma[cb.gamma_off..cb.gamma_off + cb_size];
                    for (j, &p) in rel_map.iter().enumerate() {
                        unsafe {
                            *gamma_slice.get_unchecked_mut(p) += *cb_g.get_unchecked(j);
                        }
                    }
                }
            } else {
                for (ci, cb) in ws.popped_cbs.iter().rev().enumerate() {
                    let c = cb.sn as usize;
                    let cb_size = cb.size as usize;
                    let nd = cb.num_delayed as usize;
                    let delayed_start = ws.child_delayed_offsets[ci];
                    let rel_map = &sym.sn_rel_map[sym.sn_rel_map_ptr[c]..sym.sn_rel_map_ptr[c + 1]];
                    ws.map_buf.clear();
                    reserve_entries(&mut ws.map_buf, cb_size)?;
                    for k in 0..nd {
                        ws.map_buf.push(delayed_start + k);
                    }
                    for &p in rel_map {
                        if p < base_ncols {
                            ws.map_buf.push(p);
                        } else {
                            ws.map_buf.push(p + num_child_delayed);
                        }
                    }
                    let packed_len = cb_size * (cb_size + 1) / 2;
                    let cb_vals = &ws.cb_data[cb.data_off..cb.data_off + packed_len];
                    if ws.popped_cbs.len() >= 16 && cb_size <= SMALL_FAST_MAX {
                        extend_add_many(
                            &mut ws.assembly_error,
                            front_slice,
                            gamma_slice,
                            front_size,
                            cb_vals,
                            &ws.map_buf,
                        );
                    } else {
                        extend_add_compact_general(
                            front_slice,
                            front_size,
                            cb_vals,
                            cb_size,
                            &ws.map_buf,
                        );
                    }
                    let cb_g = &ws.cb_gamma[cb.gamma_off..cb.gamma_off + cb_size];
                    for (j, &p) in ws.map_buf.iter().enumerate() {
                        unsafe {
                            *gamma_slice.get_unchecked_mut(p) += *cb_g.get_unchecked(j);
                        }
                    }
                }
            }
            ws.assembly_error.apply(front_slice);
            ws.cb_data.truncate(truncate_data_to);
            ws.cb_gamma.truncate(truncate_gamma_to);
            ws.cb_delayed_rows.truncate(truncate_del_to);
        }

        let base_u = guard.as_deref().map_or(base_u, |g| {
            g.apply(s, col_start, &mut gamma_slice[..base_ncols], base_u)
        });
        // 5. Replay still checks every proposed pivot against this front.
        let hint = if mixed_width {
            ws.history
                .hint(s, col_start, base_ncols, n_elim_target, rows_slice)
        } else if num_child_delayed == 0 {
            pivot_cache.hint_for(s, base_ncols)
        } else {
            None
        };

        let (nelim, num_2x2, num_zero, num_static_reg, pos_eigs, neg_eigs, zero_eigs);
        let d_off = compact.d_diag.len() as u32;

        if use_stack {
            // Ultra-fast inline 1-column fast path (common on narrow 1D chains like dtoc5/camshape).
            let mut handled_inline = false;
            let mut inl_pos = 0usize;
            let mut inl_neg = 0usize;
            // Mixed-width problems retain the multifrontal kernel's
            // fused rank-one update and corresponding pivot decisions.
            if !mixed_width && n_elim_target == 1 && base_static_reg == 0.0 {
                let d = front_slice[0];
                let mut max_off = 0.0f64;
                let mut all_finite = d.is_finite();
                for r in 1..front_size {
                    let v = front_slice[r].abs();
                    if !v.is_finite() {
                        all_finite = false;
                        break;
                    }
                    if v > max_off {
                        max_off = v;
                    }
                }
                let col_max = d.abs().max(max_off);
                let eff_tol = if base_small_tol > 0.0 {
                    if col_max > 0.0 {
                        let sc = base_small_tol * col_max;
                        if sc.is_finite() { sc } else { base_small_tol }
                    } else {
                        base_small_tol
                    }
                } else {
                    0.0
                };
                let tol_0 = pivot_tol_diag(eff_tol, base_cancel_scale, gamma_slice[0]);
                if all_finite && d.abs() > tol_0 && d.abs() >= base_u * max_off {
                    let inv_d = 1.0 / d;
                    if inv_d.is_finite() {
                        front_slice[0] = 1.0;
                        let m = front_size - 1;
                        // Copy column 0's w[1..m] to stack_d_sub (temporary) and scale L[1..m]
                        for r in 0..m {
                            let w = front_slice[1 + r];
                            let l = w * inv_d;
                            stack_d_sub[r] = w;
                            front_slice[1 + r] = l;
                            gamma_slice[1 + r] += (l * w).abs();
                        }
                        // Rank-1 lower-triangle Schur update on `1..front_size`
                        for c in 1..front_size {
                            let wc = stack_d_sub[c - 1];
                            if wc != 0.0 {
                                let base_c = c * front_size;
                                for r in c..front_size {
                                    front_slice[base_c + r] -= front_slice[r] * wc;
                                }
                            }
                        }
                        compact.d_diag.push(d);
                        compact.d_sub.push(0.0);
                        compact.pivot_type.push(1);
                        if d > 0.0 {
                            inl_pos = 1;
                        } else {
                            inl_neg = 1;
                        }
                        handled_inline = true;
                    }
                }
            }

            if handled_inline {
                nelim = 1;
                num_2x2 = 0;
                num_zero = 0;
                num_static_reg = 0;
                pos_eigs = inl_pos;
                neg_eigs = inl_neg;
                zero_eigs = 0;
            } else {
                let st = factor_front_small_into(
                    front_slice,
                    rows_slice,
                    gamma_slice,
                    front_size,
                    n_elim_target,
                    is_root,
                    opts.pivot_strategy,
                    base_u,
                    base_small_tol,
                    base_static_reg,
                    hint,
                    &mut stack_d_diag[..n_elim_target],
                    &mut stack_d_sub[..n_elim_target],
                    &mut stack_piv[..n_elim_target],
                );
                nelim = st.nelim;
                num_2x2 = st.num_2x2;
                num_zero = st.num_zero;
                num_static_reg = st.num_static_reg;
                pos_eigs = st.pos_eigs;
                neg_eigs = st.neg_eigs;
                zero_eigs = st.zero_eigs;
                compact.d_diag.extend_from_slice(&stack_d_diag[..nelim]);
                compact.d_sub.extend_from_slice(&stack_d_sub[..nelim]);
                compact.pivot_type.extend_from_slice(&stack_piv[..nelim]);
            }
        } else {
            let res = factor_front_partial_in_place_with_gamma(
                front_slice,
                rows_slice,
                gamma_slice,
                front_size,
                n_elim_target,
                is_root,
                opts.pivot_strategy,
                base_u,
                base_small_tol,
                base_static_reg,
                None,
                false,
                hint,
            );
            nelim = res.nelim;
            num_2x2 = res.num_2x2;
            num_zero = res.num_zero;
            num_static_reg = res.num_static_reg;
            pos_eigs = res.pos_eigs;
            neg_eigs = res.neg_eigs;
            zero_eigs = res.zero_eigs;
            compact.d_diag.extend_from_slice(&res.d_diag);
            compact.d_sub.extend_from_slice(&res.d_sub);
            compact.pivot_type.extend_from_slice(&res.pivot_type);
        }

        // 6. The narrow cache stores only the fixed symbolic prefix.
        // Mixed-width fronts rotate the completed metadata next time.
        if !mixed_width {
            if num_child_delayed == 0 {
                let piv_slice = &compact.pivot_type[d_off as usize..d_off as usize + nelim];
                pivot_cache.record_from_usize(
                    s, col_start, base_ncols, nelim, num_zero, rows_slice, piv_slice,
                );
            } else {
                pivot_cache.has_hint[s] = false;
            }
        }

        // 7. Append `front_rows` and column-major `L` panel (`front_size x nelim`) to flat arena.
        if compact.front_rows.len().saturating_add(front_size) > u32::MAX as usize {
            return Err(SolverError::OutOfMemory(
                "compact front row offsets exceed u32".into(),
            ));
        }
        let rows_off = compact.front_rows.len() as u32;
        reserve_entries(&mut compact.front_rows, front_size)?;
        compact
            .front_rows
            .extend(rows_slice.iter().map(|&r| r as u32));

        let l_off = compact.l_vals.len();
        if nelim > 0 {
            let panel_len = front_size * nelim;
            let piv_slice = &compact.pivot_type[d_off as usize..d_off as usize + nelim];
            reserve_entries(&mut compact.l_vals, panel_len)?;
            let dst_start = compact.l_vals.len();
            // Fill panel directly column-by-column with clean upper triangle & unit diagonal.
            unsafe {
                let dst = compact.l_vals.as_mut_ptr().add(dst_start);
                for j in 0..nelim {
                    let src_col = front_slice.as_ptr().add(j * front_size);
                    let dst_col = dst.add(j * front_size);
                    for i in 0..j {
                        *dst_col.add(i) = 0.0;
                    }
                    *dst_col.add(j) = 1.0;
                    let tail = front_size - (j + 1);
                    if tail > 0 {
                        std::ptr::copy_nonoverlapping(src_col.add(j + 1), dst_col.add(j + 1), tail);
                    }
                    if piv_slice[j] == 2 && j + 1 < front_size {
                        *dst_col.add(j + 1) = 0.0;
                    }
                }
                compact.l_vals.set_len(dst_start + panel_len);
            }
        }

        compact.sn_meta.push(CompactSnMeta {
            l_off,
            rows_off,
            d_off,
            front_size: front_size as u16,
            nelim: nelim as u16,
        });

        // 8. Push trailing Schur complement onto the LIFO CB stack if non-root.
        if !is_root && front_size > nelim {
            let cb_size = front_size - nelim;
            let num_delayed = n_elim_target - nelim;
            let data_off = ws.cb_data.len();
            let gamma_off = ws.cb_gamma.len();
            let del_off = ws.cb_delayed_rows.len();
            let packed_len = cb_size * (cb_size + 1) / 2;
            reserve_entries(&mut ws.cb_data, packed_len)?;
            reserve_entries(&mut ws.cb_gamma, cb_size)?;
            reserve_entries(&mut ws.cb_delayed_rows, num_delayed)?;
            reserve_entries(&mut ws.cb_meta, 1)?;
            unsafe {
                let dst = ws.cb_data.as_mut_ptr().add(data_off);
                let mut cur = 0usize;
                for j in 0..cb_size {
                    let src_col = front_slice
                        .as_ptr()
                        .add((nelim + j) * front_size + nelim + j);
                    let len = cb_size - j;
                    std::ptr::copy_nonoverlapping(src_col, dst.add(cur), len);
                    cur += len;
                }
                debug_assert_eq!(cur, packed_len);
                ws.cb_data.set_len(data_off + packed_len);
            }
            ws.cb_gamma
                .extend_from_slice(&gamma_slice[nelim..front_size]);
            if num_delayed > 0 {
                for &r in &rows_slice[nelim..nelim + num_delayed] {
                    ws.cb_delayed_rows.push(r as u32);
                }
            }
            ws.cb_meta.push(CompactCbMeta {
                sn: s as u32,
                data_off,
                gamma_off,
                del_off,
                size: cb_size as u32,
                num_delayed: num_delayed as u32,
            });
        }

        // 9. Accumulate exact statistics & inertia.
        let nnz_l = if nelim > 0 {
            nelim * front_size - nelim * (nelim - 1) / 2
        } else {
            0
        };
        stats.nnz_l += nnz_l;
        if front_size > stats.max_front_size {
            stats.max_front_size = front_size;
        }
        stats.num_2x2_pivots += num_2x2;
        stats.num_delayed_pivots += n_elim_target - nelim;
        stats.num_zero_pivots += num_zero;
        stats.num_static_reg += num_static_reg;
        stats.inertia.positive += pos_eigs;
        stats.inertia.negative += neg_eigs;
        stats.inertia.zero += zero_eigs;
        if let Some(g) = guard.as_deref_mut() {
            g.bounds.record(s, zero_eigs + num_static_reg);
        }
        total_eliminated += nelim;
    }

    if !ws.cb_meta.is_empty() {
        return Err(SolverError::InternalError(format!(
            "compact contribution stack non-empty at end of factorization ({} unconsumed blocks)",
            ws.cb_meta.len()
        )));
    }

    if total_eliminated != n {
        return Err(SolverError::InternalError(format!(
            "compact eliminated column count mismatch: {total_eliminated} != {n}"
        )));
    }

    // On a singular system an arbitrary choice of free variables can turn
    // a consistent, bounded RHS into an unrepresentable solution. A large
    // path product alone is a poor trigger for a nonsingular KKT system:
    // other paths can cancel exactly. Keep the requested threshold there.
    if stats.inertia.zero != 0
        && opts.pivot_threshold < 0.5
        && stats.num_2x2_pivots != 0
        && long_multiplier_chain(compact, &mut ws.overflow_gamma)?
    {
        let stricter = SolverOptions {
            pivot_threshold: 0.5,
            ..opts.clone()
        };
        pivot_cache.clear();
        compact.clear_keep_capacity();
        if let Some(g) = guard.as_deref_mut() {
            g.bounds.reset();
        }
        return factor_compact_reuse(
            sym,
            perm_vals,
            guard,
            &stricter,
            nnz_a,
            compact,
            ws,
            pivot_cache,
            max_front_bytes,
        );
    }
    Ok(stats)
}

// Track the largest product along a path in the strict lower triangle.
// 2^450 leaves exponent headroom for two solves, D and equilibration.
// This is an early warning, not a condition number estimate.
fn long_multiplier_chain(f: &CompactFactor, gain: &mut Vec<f64>) -> Result<bool, SolverError> {
    const LIMIT: f64 = f64::from_bits((1023 + 450) << 52);
    gain.clear();
    reserve_entries(gain, f.n)?;
    gain.resize(f.n, 1.0);
    for meta in &f.sn_meta {
        let m = meta.front_size as usize;
        let start = meta.rows_off as usize;
        let rows = &f.front_rows[start..start + m];
        for j in 0..meta.nelim as usize {
            let g = gain[rows[j] as usize];
            if g > LIMIT {
                return Ok(true);
            }
            let col = meta.l_off + j * m;
            for (&r, &v) in rows[j + 1..].iter().zip(&f.l_vals[col + j + 1..col + m]) {
                let v = v.abs() * g;
                if v > gain[r as usize] {
                    gain[r as usize] = v;
                }
            }
        }
    }
    Ok(false)
}

// ============================================================================
// Linear-Stream Compact Triangular Solves (Full, Jobs 2/3/4, Multi-RHS)
// ============================================================================

#[inline]
fn apply_diag_compact_slice(d_diag: &[f64], d_sub: &[f64], piv: &[i8], x1: &mut [f64]) {
    let nelim = x1.len();
    let mut k = 0usize;
    while k < nelim {
        match piv[k] {
            1 => {
                let d = d_diag[k];
                x1[k] = if d == 0.0 { 0.0 } else { x1[k] / d };
                k += 1;
            }
            2 if k + 1 < nelim => {
                let (w1, w2) = solve_2x2_sym(d_diag[k], d_sub[k], d_diag[k + 1], x1[k], x1[k + 1]);
                x1[k] = w1;
                x1[k + 1] = w2;
                k += 2;
            }
            _ => {
                x1[k] = 0.0;
                k += 1;
            }
        }
    }
}

/// Zero-allocation full solve on `CompactFactor` (`y` holds permuted scaled RHS on entry and
/// permuted scaled solution on exit). Fuses `L` and `D^{-1}` in the forward pass.
pub(crate) fn solve_compact_permuted_in_place(
    compact: &CompactFactor,
    y: &mut [f64],
    front_buf: &mut [f64],
) {
    assert_eq!(
        y.len(),
        compact.n,
        "compact factor dimension {} != rhs length {}",
        compact.n,
        y.len()
    );
    let front_rows = &compact.front_rows;
    let l_vals = &compact.l_vals;
    let d_diag = &compact.d_diag;
    let d_sub = &compact.d_sub;
    let pivot_type = &compact.pivot_type;

    // 1. Forward substitution `L` + fused `D^{-1}` (ascending postorder).
    for meta in &compact.sn_meta {
        let nelim = meta.nelim as usize;
        if nelim == 0 {
            continue;
        }
        let m = meta.front_size as usize;
        let r0 = meta.rows_off as usize;
        let rows = &front_rows[r0..r0 + m];
        let l = &l_vals[meta.l_off..meta.l_off + m * nelim];
        let d0 = meta.d_off as usize;

        if nelim == 1 {
            let rr0 = unsafe { *rows.get_unchecked(0) as usize };
            let x0 = unsafe { *y.get_unchecked(rr0) };
            let diag = unsafe { *d_diag.get_unchecked(d0) };
            let piv = unsafe { *pivot_type.get_unchecked(d0) };
            unsafe {
                *y.get_unchecked_mut(rr0) = if piv == 1 && diag != 0.0 {
                    x0 / diag
                } else {
                    0.0
                };
            }
            if m > 1 && x0 != 0.0 {
                for i in 1..m {
                    let ri = unsafe { *rows.get_unchecked(i) as usize };
                    unsafe {
                        *y.get_unchecked_mut(ri) -= *l.get_unchecked(i) * x0;
                    }
                }
            }
            continue;
        }

        if nelim == 2 {
            let rr0 = unsafe { *rows.get_unchecked(0) as usize };
            let rr1 = unsafe { *rows.get_unchecked(1) as usize };
            let x0 = unsafe { *y.get_unchecked(rr0) };
            let l10 = unsafe { *l.get_unchecked(1) };
            let x1 = unsafe { *y.get_unchecked(rr1) } - l10 * x0;

            if m > 2 {
                let c0 = &l[2..m];
                let c1 = &l[m + 2..2 * m];
                for i in 0..(m - 2) {
                    let ri = unsafe { *rows.get_unchecked(2 + i) as usize };
                    unsafe {
                        *y.get_unchecked_mut(ri) -=
                            *c0.get_unchecked(i) * x0 + *c1.get_unchecked(i) * x1;
                    }
                }
            }

            let piv0 = unsafe { *pivot_type.get_unchecked(d0) };
            if piv0 == 2 {
                let (w0, w1) = solve_2x2_sym(
                    unsafe { *d_diag.get_unchecked(d0) },
                    unsafe { *d_sub.get_unchecked(d0) },
                    unsafe { *d_diag.get_unchecked(d0 + 1) },
                    x0,
                    x1,
                );
                unsafe {
                    *y.get_unchecked_mut(rr0) = w0;
                    *y.get_unchecked_mut(rr1) = w1;
                }
            } else {
                let p0 = unsafe { *d_diag.get_unchecked(d0) };
                let p1 = unsafe { *d_diag.get_unchecked(d0 + 1) };
                let piv1 = unsafe { *pivot_type.get_unchecked(d0 + 1) };
                unsafe {
                    *y.get_unchecked_mut(rr0) = if piv0 == 1 && p0 != 0.0 { x0 / p0 } else { 0.0 };
                    *y.get_unchecked_mut(rr1) = if piv1 == 1 && p1 != 0.0 { x1 / p1 } else { 0.0 };
                }
            }
            continue;
        }

        let x1 = &mut front_buf[..nelim];
        for j in 0..nelim {
            x1[j] = unsafe { *y.get_unchecked(*rows.get_unchecked(j) as usize) };
        }
        for j in 0..nelim {
            let xj = x1[j];
            if xj != 0.0 {
                let col_off = j * m;
                for i in (j + 1)..nelim {
                    x1[i] -= unsafe { *l.get_unchecked(col_off + i) } * xj;
                }
            }
        }
        let rem = m - nelim;
        if rem > 0 {
            for j in 0..nelim {
                let xj = x1[j];
                if xj != 0.0 {
                    let col_off = j * m + nelim;
                    for i in 0..rem {
                        let ri = unsafe { *rows.get_unchecked(nelim + i) as usize };
                        unsafe {
                            *y.get_unchecked_mut(ri) -= *l.get_unchecked(col_off + i) * xj;
                        }
                    }
                }
            }
        }
        apply_diag_compact_slice(
            &d_diag[d0..d0 + nelim],
            &d_sub[d0..d0 + nelim],
            &pivot_type[d0..d0 + nelim],
            x1,
        );
        for j in 0..nelim {
            unsafe {
                *y.get_unchecked_mut(*rows.get_unchecked(j) as usize) = x1[j];
            }
        }
    }

    // 2. Backward substitution `L^T` (descending postorder).
    for meta in compact.sn_meta.iter().rev() {
        let nelim = meta.nelim as usize;
        if nelim == 0 {
            continue;
        }
        let m = meta.front_size as usize;
        let r0 = meta.rows_off as usize;
        let rows = &front_rows[r0..r0 + m];
        let l = &l_vals[meta.l_off..meta.l_off + m * nelim];

        if nelim == 1 {
            if m > 1 {
                let rr0 = unsafe { *rows.get_unchecked(0) as usize };
                let mut acc = unsafe { *y.get_unchecked(rr0) };
                for i in 1..m {
                    let ri = unsafe { *rows.get_unchecked(i) as usize };
                    acc -= unsafe { *l.get_unchecked(i) * *y.get_unchecked(ri) };
                }
                unsafe {
                    *y.get_unchecked_mut(rr0) = acc;
                }
            }
            continue;
        }

        if nelim == 2 {
            let rr0 = unsafe { *rows.get_unchecked(0) as usize };
            let rr1 = unsafe { *rows.get_unchecked(1) as usize };
            let mut x0 = unsafe { *y.get_unchecked(rr0) };
            let mut x1 = unsafe { *y.get_unchecked(rr1) };
            if m > 2 {
                let c0 = &l[2..m];
                let c1 = &l[m + 2..2 * m];
                for i in 0..(m - 2) {
                    let yi = unsafe { *y.get_unchecked(*rows.get_unchecked(2 + i) as usize) };
                    x0 -= unsafe { *c0.get_unchecked(i) } * yi;
                    x1 -= unsafe { *c1.get_unchecked(i) } * yi;
                }
            }
            x0 -= unsafe { *l.get_unchecked(1) } * x1;
            unsafe {
                *y.get_unchecked_mut(rr0) = x0;
                *y.get_unchecked_mut(rr1) = x1;
            }
            continue;
        }

        let x_loc = &mut front_buf[..m];
        for i in 0..m {
            x_loc[i] = unsafe { *y.get_unchecked(*rows.get_unchecked(i) as usize) };
        }
        for j in (0..nelim).rev() {
            let col_off = j * m;
            let mut acc = x_loc[j];
            for i in (j + 1)..m {
                acc -= unsafe { *l.get_unchecked(col_off + i) } * x_loc[i];
            }
            x_loc[j] = acc;
        }
        for j in 0..nelim {
            unsafe {
                *y.get_unchecked_mut(*rows.get_unchecked(j) as usize) = x_loc[j];
            }
        }
    }
}

/// Separate `L` forward solve (`MA57CD` job 2) on `CompactFactor`.
pub fn forward_sub_compact(compact: &CompactFactor, y: &mut [f64], front_buf: &mut [f64]) {
    assert_eq!(
        y.len(),
        compact.n,
        "compact factor dimension {} != rhs length {}",
        compact.n,
        y.len()
    );
    let front_rows = &compact.front_rows;
    let l_vals = &compact.l_vals;
    for meta in &compact.sn_meta {
        let nelim = meta.nelim as usize;
        if nelim == 0 {
            continue;
        }
        let m = meta.front_size as usize;
        let r0 = meta.rows_off as usize;
        let rows = &front_rows[r0..r0 + m];
        let l = &l_vals[meta.l_off..meta.l_off + m * nelim];
        let x1 = &mut front_buf[..nelim];
        for j in 0..nelim {
            x1[j] = y[rows[j] as usize];
        }
        for j in 0..nelim {
            let xj = x1[j];
            if xj != 0.0 {
                let col_off = j * m;
                for i in (j + 1)..nelim {
                    x1[i] -= l[col_off + i] * xj;
                }
            }
        }
        for j in 0..nelim {
            y[rows[j] as usize] = x1[j];
        }
        for j in 0..nelim {
            let xj = x1[j];
            if xj != 0.0 {
                let col_off = j * m;
                for i in nelim..m {
                    y[rows[i] as usize] -= l[col_off + i] * xj;
                }
            }
        }
    }
}

/// Separate `D^{-1}` diagonal solve (`MA57CD` job 3) on `CompactFactor`.
pub fn diag_sub_compact(compact: &CompactFactor, y: &mut [f64]) {
    assert_eq!(
        y.len(),
        compact.n,
        "compact factor dimension {} != rhs length {}",
        compact.n,
        y.len()
    );
    let front_rows = &compact.front_rows;
    let d_diag = &compact.d_diag;
    let d_sub = &compact.d_sub;
    let pivot_type = &compact.pivot_type;
    for meta in &compact.sn_meta {
        let nelim = meta.nelim as usize;
        if nelim == 0 {
            continue;
        }
        let r0 = meta.rows_off as usize;
        let d0 = meta.d_off as usize;
        let rows = &front_rows[r0..r0 + nelim];
        let mut k = 0usize;
        while k < nelim {
            match pivot_type[d0 + k] {
                1 => {
                    let r = rows[k] as usize;
                    let d = d_diag[d0 + k];
                    y[r] = if d == 0.0 { 0.0 } else { y[r] / d };
                    k += 1;
                }
                2 if k + 1 < nelim => {
                    let r1 = rows[k] as usize;
                    let r2 = rows[k + 1] as usize;
                    let (w1, w2) = solve_2x2_sym(
                        d_diag[d0 + k],
                        d_sub[d0 + k],
                        d_diag[d0 + k + 1],
                        y[r1],
                        y[r2],
                    );
                    y[r1] = w1;
                    y[r2] = w2;
                    k += 2;
                }
                _ => {
                    y[rows[k] as usize] = 0.0;
                    k += 1;
                }
            }
        }
    }
}

/// Separate `L^T` backward solve (`MA57CD` job 4) on `CompactFactor`.
pub fn backward_sub_compact(compact: &CompactFactor, y: &mut [f64], front_buf: &mut [f64]) {
    assert_eq!(
        y.len(),
        compact.n,
        "compact factor dimension {} != rhs length {}",
        compact.n,
        y.len()
    );
    let front_rows = &compact.front_rows;
    let l_vals = &compact.l_vals;
    for meta in compact.sn_meta.iter().rev() {
        let nelim = meta.nelim as usize;
        if nelim == 0 {
            continue;
        }
        let m = meta.front_size as usize;
        let r0 = meta.rows_off as usize;
        let rows = &front_rows[r0..r0 + m];
        let l = &l_vals[meta.l_off..meta.l_off + m * nelim];
        let x_loc = &mut front_buf[..m];
        for i in 0..m {
            x_loc[i] = y[rows[i] as usize];
        }
        for j in (0..nelim).rev() {
            let col_off = j * m;
            let mut acc = x_loc[j];
            for i in (j + 1)..m {
                acc -= l[col_off + i] * x_loc[i];
            }
            x_loc[j] = acc;
        }
        for j in 0..nelim {
            y[rows[j] as usize] = x_loc[j];
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::matrix::SymCscMatrix;
    use crate::numeric::solve::compute_backward_error;
    use crate::{NativeHslSolver, SolverOptions};

    /// Build a 1D optimal-control KKT chain (`n_stages` stages, 2 primal + 1 dual per stage -> `n = 3 * n_stages`)
    /// with zero dual diagonals (forcing 2x2 pivots and delayed pivots) and graded active-set barrier entries.
    fn build_1d_ocp_kkt(n_stages: usize, barrier_scale: f64, shift: f64) -> SymCscMatrix {
        let n = 3 * n_stages;
        let mut rows = Vec::with_capacity(6 * n_stages);
        let mut cols = Vec::with_capacity(6 * n_stages);
        let mut vals = Vec::with_capacity(6 * n_stages);
        for k in 0..n_stages {
            let x = 3 * k;
            let u = 3 * k + 1;
            let lam = 3 * k + 2;
            let hx = if k % 5 == 0 {
                barrier_scale + shift
            } else {
                2.0 + 0.01 * ((k % 17) as f64) + shift
            };
            let hu = 1.5 + 0.02 * ((k % 11) as f64) + shift;
            rows.push(x);
            cols.push(x);
            vals.push(hx);
            rows.push(u);
            cols.push(u);
            vals.push(hu);
            // Constraint: x_k + 0.5 u_k - x_{k+1} = 0 (zero dual diagonal!)
            rows.push(lam);
            cols.push(x);
            vals.push(1.0);
            rows.push(lam);
            cols.push(u);
            vals.push(0.5);
            if k + 1 < n_stages {
                let x_next = 3 * (k + 1);
                rows.push(x_next);
                cols.push(lam);
                vals.push(-1.0);
            }
        }
        SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap()
    }

    #[test]
    fn test_compact_1d_ocp_exact_inertia_and_refactor_replay() {
        let n_stages = 400; // n = 1200 >= 512, narrow max_front <= 10
        let n = 3 * n_stages;
        let mat1 = build_1d_ocp_kkt(n_stages, 1e4, 0.0);
        let mat2 = build_1d_ocp_kkt(n_stages, 1e5, 0.05);
        let mat3 = build_1d_ocp_kkt(n_stages, 1e8, 0.1);

        let opts = SolverOptions {
            num_threads: 4,
            max_ir_steps: 0,
            ..SolverOptions::default()
        };
        let mut solver = NativeHslSolver::new(opts);
        let st1 = solver.factor(&mat1).unwrap().clone();
        assert!(
            solver.numeric().unwrap().compact.is_some(),
            "expected narrow 1D OCP chain to engage CompactFactor"
        );
        assert_eq!(st1.inertia.positive, 2 * n_stages);
        assert_eq!(st1.inertia.negative, n_stages);
        assert_eq!(st1.inertia.zero, 0);

        let x_true: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.13).sin()).collect();
        let mut b = vec![0.0f64; n];
        let mut ax = vec![0.0f64; n];
        for mat in [&mat1, &mat2, &mat3] {
            let st = solver.refactor_values(&mat.values).unwrap().clone();
            assert_eq!(st.inertia.positive, 2 * n_stages);
            assert_eq!(st.inertia.negative, n_stages);
            assert_eq!(st.inertia.zero, 0);
            mat.spmv(&x_true, &mut b);
            let x = solver.solve(&b).unwrap();
            let berr = compute_backward_error(mat, &x, &b, &mut ax, mat.inf_norm());
            assert!(
                berr < 1e-12,
                "compact refactor backward error too high: {berr:e}"
            );
        }
    }
}
