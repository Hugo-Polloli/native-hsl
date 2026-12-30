//! Supernodal assembly tree, front row patterns, child-to-parent relative maps,
//! critical-path scheduling weights, and symbolic factorization statistics.

use super::structural::Deficiency;

/// Result of symbolic analysis for multifrontal $P A P^T = L D L^T$ factorization.
///
/// Columns and rows in all permuted/supernodal structures are indexed in the combined
/// postordered permutation space (`perm[new] = old`, `inv_perm[old] = new`).
#[derive(Clone, Debug)]
pub struct SymbolicAnalysis {
    pub(crate) id: u64,
    pub(crate) data: SymbolicData,
    pub(crate) deficiency: Option<Deficiency>,
    // Structural storage and front bounds retained only for an eligible pattern-only Auto trial.
    pub(super) pending_matching: Option<(usize, usize)>,
}

/// Read-only symbolic layout. The postorder, CSC maps and subtree ownership
/// are fixed together so numeric kernels can trust disjoint row sets.
#[derive(Clone, Debug)]
pub struct SymbolicData {
    /// Matrix dimension.
    pub n: usize,
    /// Combined ordering + postorder permutation: `perm[new] = old`.
    pub perm: Vec<usize>,
    /// Inverse of `perm`: `inv_perm[old] = new`.
    pub inv_perm: Vec<usize>,
    /// Supernode column boundaries (len = `num_sn + 1`).
    /// Supernode `s` owns columns `sn_ptr[s]..sn_ptr[s + 1]`.
    pub sn_ptr: Vec<usize>,
    /// Supernode assembly tree parent (len = `num_sn`, `-1` for roots).
    pub sn_parent: Vec<isize>,
    /// CSR offsets into `sn_children` for each supernode (len = `num_sn + 1`).
    pub sn_children_ptr: Vec<usize>,
    /// Child supernode indices in ascending order per parent.
    pub sn_children: Vec<usize>,
    /// CSR offsets into `sn_row_idx` for each supernode's frontal matrix (len = `num_sn + 1`).
    pub sn_row_ptr: Vec<usize>,
    /// Sorted global (permuted) row indices of each front.
    /// For supernode `s`, the first `ncols = sn_ptr[s + 1] - sn_ptr[s]` entries are always
    /// `sn_ptr[s]..sn_ptr[s + 1]`, followed by sorted update rows `>= sn_ptr[s + 1]`.
    pub sn_row_idx: Vec<usize>,
    /// CSR offsets into `sn_rel_map` per supernode `c` (len = `num_sn + 1`).
    /// Empty for root supernodes (`sn_parent[c] < 0`).
    pub sn_rel_map_ptr: Vec<usize>,
    /// For each non-root supernode `c` with parent `p = sn_parent[c]`, maps each update row
    /// `sn_row_idx[sn_row_ptr[c] + ncols_c + i]` to its exact local row offset in parent `p`'s front.
    pub sn_rel_map: Vec<usize>,
    /// Exact predicted number of nonzeros in the lower-triangular factor `L` (including diagonal)
    /// assuming no delayed pivots.
    pub est_nnz_l: usize,
    /// Maximum frontal matrix dimension across all supernodes (before any delayed pivots).
    pub max_front_size: usize,
    /// Bottom-up subtree factorization FLOP estimates per supernode (len = `num_sn`).
    pub subtree_flops: Vec<f64>,
    /// Top-down critical-path weight per supernode (len = `num_sn`):
    /// `cp_weight[s] = front_flops[s] + cp_weight[parent[s]]` (A10).
    /// Used as scheduling priority in `DagThreadPool::execute_dag` to minimize makespan
    /// and simultaneously live contribution blocks.
    pub cp_weight: Vec<f64>,
    /// Structural sparsity pattern hash of the analyzed `SymCscMatrix` for safe symbolic reuse.
    pub pattern_hash: u64,
    /// Number of lower-triangular stored entries in the analyzed `SymCscMatrix`.
    pub nnz_lower: usize,
    /// Permuted lower-triangular CSC column pointers (len = `n + 1`).
    pub perm_col_ptr: Vec<usize>,
    /// Permuted lower-triangular CSC row indices (`row >= col`, sorted ascending per column).
    pub perm_row_idx: Vec<usize>,
    /// Map from permuted CSC position to index in the original `SymCscMatrix::values`.
    pub perm_val_map: Vec<usize>,
    /// Wall-clock duration of symbolic analysis in milliseconds.
    pub symbolic_ms: f64,
}

impl std::ops::Deref for SymbolicAnalysis {
    type Target = SymbolicData;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl SymbolicAnalysis {
    pub(crate) fn new(data: SymbolicData, deficiency: Option<Deficiency>) -> Self {
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        Self {
            id: NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed),
            deficiency,
            pending_matching: None,
            data,
        }
    }
    /// Number of supernodes in the assembly tree.
    #[inline]
    pub fn num_supernodes(&self) -> usize {
        self.sn_parent.len()
    }

    /// Number of fully summed columns owned by supernode `s`.
    #[inline]
    pub fn sn_ncols(&self, s: usize) -> usize {
        self.sn_ptr[s + 1] - self.sn_ptr[s]
    }

    /// Frontal matrix size (rows) of supernode `s` before delayed pivots.
    #[inline]
    pub fn sn_front_size(&self, s: usize) -> usize {
        self.sn_row_ptr[s + 1] - self.sn_row_ptr[s]
    }

    /// All row indices of supernode `s`'s front (own columns followed by update rows).
    #[inline]
    pub fn sn_rows(&self, s: usize) -> &[usize] {
        &self.sn_row_idx[self.sn_row_ptr[s]..self.sn_row_ptr[s + 1]]
    }

    /// Update row indices (`>= sn_ptr[s + 1]`) of supernode `s`.
    #[inline]
    pub fn sn_update_rows(&self, s: usize) -> &[usize] {
        let ncols = self.sn_ncols(s);
        &self.sn_row_idx[self.sn_row_ptr[s] + ncols..self.sn_row_ptr[s + 1]]
    }

    /// Children of supernode `s` in the assembly tree.
    #[inline]
    pub fn sn_children_of(&self, s: usize) -> &[usize] {
        &self.sn_children[self.sn_children_ptr[s]..self.sn_children_ptr[s + 1]]
    }

    /// Relative row mapping from child `c`'s update rows into its parent's front.
    #[inline]
    pub fn sn_rel_map_of(&self, c: usize) -> &[usize] {
        &self.sn_rel_map[self.sn_rel_map_ptr[c]..self.sn_rel_map_ptr[c + 1]]
    }
}

/// Fast small-slice sorting helper for compact `u32` update row lists (A13).
#[inline(always)]
fn sort_u32_small(s: &mut [u32]) {
    let len = s.len();
    if len <= 1 {
        return;
    }
    if len == 2 {
        if s[0] > s[1] {
            s.swap(0, 1);
        }
        return;
    }
    if len <= 24 {
        for i in 1..len {
            let key = s[i];
            let mut j = i;
            while j > 0 && s[j - 1] > key {
                s[j] = s[j - 1];
                j -= 1;
            }
            s[j] = key;
        }
        return;
    }
    s.sort_unstable();
}

/// Build complete supernodal assembly metadata from a postordered supernode tree and
/// postordered lower-triangular CSC pattern.
///
/// Preconditions:
/// - `sn_parent` defines a postordered forest (`c < sn_parent[c]` whenever `sn_parent[c] >= 0`).
/// - `sn_ptr` partitions `0..n` into `num_sn = sn_parent.len()` contiguous ranges.
/// - `(perm_col_ptr, perm_row_idx)` is the lower-triangular CSC pattern in the same postorder.
/// - `perm_val_map[t]` is the index of the corresponding entry in the original
///   matrix's sorted lower CSC. Its values must form a permutation.
///
/// # Panics
/// Panics if the permutation, tree or CSC maps are inconsistent.
#[allow(clippy::too_many_arguments)]
pub fn build_symbolic_analysis(
    n: usize,
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    sn_ptr: Vec<usize>,
    sn_parent: Vec<isize>,
    perm_col_ptr: Vec<usize>,
    perm_row_idx: Vec<usize>,
    perm_val_map: Vec<usize>,
) -> SymbolicAnalysis {
    // The low-level public constructor accepts arbitrary vectors. Verify
    // them before sealing the layout used by unchecked numerical kernels.
    assert_eq!(perm.len(), n);
    assert_eq!(inv_perm.len(), n);
    for (i, &p) in perm.iter().enumerate() {
        assert_eq!(inv_perm[p], i, "invalid permutation");
    }
    assert_eq!(perm_col_ptr.len(), n + 1);
    assert_eq!(perm_col_ptr[0], 0);
    assert_eq!(perm_col_ptr[n], perm_row_idx.len());
    assert_eq!(perm_row_idx.len(), perm_val_map.len());
    for (j, range) in perm_col_ptr.windows(2).enumerate() {
        let col = &perm_row_idx[range[0]..range[1]];
        assert!(
            col.first().is_none_or(|&r| r >= j)
                && col.last().is_none_or(|&r| r < n)
                && col.windows(2).all(|w| w[0] < w[1]),
            "invalid lower CSC column"
        );
    }
    // Recover the source pattern for the same validation used by analyze().
    // Also reject duplicate slots and maps inconsistent with the permutation.
    let mut orig_ptr = vec![0usize; n + 1];
    let mut orig_rows = vec![usize::MAX; perm_val_map.len()];
    for j in 0..n {
        for k in perm_col_ptr[j]..perm_col_ptr[j + 1] {
            let (a, b) = (perm[j], perm[perm_row_idx[k]]);
            orig_ptr[a.min(b) + 1] += 1;
            let row = &mut orig_rows[perm_val_map[k]];
            assert_eq!(*row, usize::MAX, "duplicate CSC value slot");
            *row = a.max(b);
        }
    }
    for j in 0..n {
        orig_ptr[j + 1] += orig_ptr[j];
        assert!(
            orig_rows[orig_ptr[j]..orig_ptr[j + 1]]
                .windows(2)
                .all(|p| p[0] < p[1]),
            "invalid original CSC row order"
        );
    }
    for j in 0..n {
        for k in perm_col_ptr[j]..perm_col_ptr[j + 1] {
            let col = perm[j].min(perm[perm_row_idx[k]]);
            assert!(
                (orig_ptr[col]..orig_ptr[col + 1]).contains(&perm_val_map[k]),
                "CSC value slot in wrong column"
            );
        }
    }
    assert!(sn_ptr.windows(2).all(|w| w[0] < w[1]), "empty supernode");
    for (c, &p) in sn_parent.iter().enumerate() {
        assert!(p == -1 || p > c as isize, "invalid supernode parent");
    }
    let tree = assemble(
        (&orig_ptr, &orig_rows),
        perm,
        inv_perm,
        sn_ptr,
        sn_parent,
        perm_col_ptr,
        perm_row_idx,
        perm_val_map,
    );
    drop((orig_ptr, orig_rows));
    let mut first = vec![0usize; tree.num_supernodes()];
    for s in 0..tree.num_supernodes() {
        let mut next = s;
        for &c in tree.sn_children_of(s).iter().rev() {
            assert_eq!(c + 1, next, "subtree is not contiguous in postorder");
            next = first[c];
        }
        first[s] = next;
        if tree.sn_parent[s] < 0 {
            assert!(
                tree.sn_update_rows(s).is_empty(),
                "dependency outside the root's subtree"
            );
        }
    }
    tree
}

// The symbolic driver already validated the CSC and generated these maps.
#[allow(clippy::too_many_arguments)]
pub(super) fn assemble(
    source: (&[usize], &[usize]),
    perm: Vec<usize>,
    inv_perm: Vec<usize>,
    sn_ptr: Vec<usize>,
    sn_parent: Vec<isize>,
    perm_col_ptr: Vec<usize>,
    perm_row_idx: Vec<usize>,
    perm_val_map: Vec<usize>,
) -> SymbolicAnalysis {
    let n = perm.len();
    let num_sn = sn_parent.len();
    assert_eq!(
        sn_ptr.len(),
        num_sn + 1,
        "sn_ptr length ({}) must equal num_sn + 1 ({})",
        sn_ptr.len(),
        num_sn + 1
    );
    assert_eq!(
        perm_col_ptr.len(),
        n + 1,
        "perm_col_ptr length ({}) must equal n + 1 ({})",
        perm_col_ptr.len(),
        n + 1
    );

    assert_eq!(sn_ptr[0], 0, "sn_ptr[0] must be 0");
    let hash = crate::SymCscMatrix::hash_pattern(n, source.0, source.1);
    let deficiency = Deficiency::analyze(source, &perm, &perm_col_ptr, &perm_row_idx);
    if num_sn == 0 {
        assert_eq!(n, 0, "num_sn == 0 requires n == 0");
        let nnz_lower = perm_val_map.len();
        return SymbolicAnalysis::new(
            SymbolicData {
                n,
                perm,
                inv_perm,
                sn_ptr,
                sn_parent,
                sn_children_ptr: vec![0],
                sn_children: Vec::new(),
                sn_row_ptr: vec![0],
                sn_row_idx: Vec::new(),
                sn_rel_map_ptr: vec![0],
                sn_rel_map: Vec::new(),
                est_nnz_l: 0,
                max_front_size: 0,
                subtree_flops: Vec::new(),
                cp_weight: Vec::new(),
                pattern_hash: hash,
                nnz_lower,
                perm_col_ptr,
                perm_row_idx,
                perm_val_map,
                symbolic_ms: 0.0,
            },
            deficiency,
        );
    }

    assert_eq!(sn_ptr[num_sn], n, "sn_ptr[num_sn] must equal n");
    assert!(
        n < u32::MAX as usize && num_sn < u32::MAX as usize,
        "matrix dimension {n} / supernodes {num_sn} exceeds u32::MAX - 1"
    );

    // 1. Build CSR children list for the supernode assembly tree (compact u32 write cursors).
    let mut sn_children_ptr = vec![0usize; num_sn + 1];
    for &p in &sn_parent {
        if p >= 0 {
            let pu = p as usize;
            assert!(pu < num_sn, "sn_parent index {pu} out of bounds ({num_sn})");
            sn_children_ptr[pu + 1] += 1;
        }
    }
    let mut child_cursor = vec![0u32; num_sn];
    let mut child_acc = 0usize;
    for s in 0..num_sn {
        child_acc += sn_children_ptr[s];
        sn_children_ptr[s] = child_acc;
        child_cursor[s] = child_acc as u32;
    }
    child_acc += sn_children_ptr[num_sn];
    sn_children_ptr[num_sn] = child_acc;

    let mut sn_children = vec![0usize; child_acc];
    for (c, &p) in sn_parent.iter().enumerate() {
        if p >= 0 {
            let pu = p as usize;
            debug_assert!(
                c < pu,
                "supernode tree must be postordered: child {c} >= parent {pu}"
            );
            let pos = child_cursor[pu] as usize;
            child_cursor[pu] = (pos + 1) as u32;
            sn_children[pos] = c;
        }
    }

    // 2. Compute exact front row patterns bottom-up in postorder using compact `u32` rows
    //    and a `u32` timestamp marker array, with 1-col leaf direct copy and largest-child
    //    first skip-checks (A13).
    let mut sn_row_ptr = vec![0usize; num_sn + 1];
    let init_row_cap = n.max(perm_row_idx.len().saturating_add(perm_row_idx.len() / 2));
    let mut sn_row_u32: Vec<u32> = Vec::with_capacity(init_row_cap);
    let mut marker = vec![0u32; n];

    let mut est_nnz_l: usize = 0;
    let mut max_front_size: usize = 0;
    let mut subtree_flops = vec![0.0f64; num_sn];
    let mut cp_weight = vec![0.0f64; num_sn];

    for s in 0..num_sn {
        let col_start = sn_ptr[s];
        let col_end = sn_ptr[s + 1];
        assert!(
            col_start <= col_end && col_end <= n,
            "invalid supernode {s} column range [{col_start}..{col_end}) for n={n}"
        );
        let ncols = col_end - col_start;
        let col_end_u32 = col_end as u32;
        let ch_start = sn_children_ptr[s];
        let ch_end = sn_children_ptr[s + 1];

        sn_row_ptr[s] = sn_row_u32.len();

        if ch_start == ch_end && ncols == 1 {
            // Fast path: 1-column leaf supernode -> direct copy from sorted CSC,
            // zero marker touches, already strictly sorted.
            sn_row_u32.push(col_start as u32);
            let mut k = perm_col_ptr[col_start];
            let a_end = perm_col_ptr[col_start + 1];
            while k < a_end && perm_row_idx[k] < col_end {
                k += 1;
            }
            debug_assert!(
                perm_row_idx[k..a_end].windows(2).all(|w| w[0] < w[1]),
                "perm_row_idx column {col_start} must be strictly ascending"
            );
            sn_row_u32.reserve(a_end - k);
            for &r in &perm_row_idx[k..a_end] {
                sn_row_u32.push(r as u32);
            }
        } else {
            // First `ncols` entries are ALWAYS the supernode's own columns in ascending order.
            sn_row_u32.reserve(ncols);
            for col in col_start..col_end {
                sn_row_u32.push(col as u32);
            }

            let mark = (s + 1) as u32;
            let upd_start = sn_row_u32.len();

            if ch_start < ch_end {
                // Largest child (last in postorder) first: its update rows are already unique,
                // so we skip the `marker[r] != mark` check.
                let c_big = sn_children[ch_end - 1];
                let c_ncols = sn_ptr[c_big + 1] - sn_ptr[c_big];
                let c_upd_start = sn_row_ptr[c_big] + c_ncols;
                let c_upd_end = sn_row_ptr[c_big + 1];
                sn_row_u32.reserve(c_upd_end - c_upd_start);
                for idx in c_upd_start..c_upd_end {
                    let r = sn_row_u32[idx];
                    if r >= col_end_u32 {
                        marker[r as usize] = mark;
                        sn_row_u32.push(r);
                    }
                }

                // Remaining children.
                for &c in &sn_children[ch_start..ch_end - 1] {
                    let c_ncols = sn_ptr[c + 1] - sn_ptr[c];
                    let c_upd_start = sn_row_ptr[c] + c_ncols;
                    let c_upd_end = sn_row_ptr[c + 1];
                    for idx in c_upd_start..c_upd_end {
                        let r = sn_row_u32[idx];
                        if r >= col_end_u32 {
                            let ru = r as usize;
                            if marker[ru] != mark {
                                marker[ru] = mark;
                                sn_row_u32.push(r);
                            }
                        }
                    }
                }

                // Off-diagonal rows from original permuted CSC columns in [col_start..col_end).
                for col in col_start..col_end {
                    let mut k = perm_col_ptr[col];
                    let a_end = perm_col_ptr[col + 1];
                    while k < a_end && perm_row_idx[k] < col_end {
                        k += 1;
                    }
                    for &r in &perm_row_idx[k..a_end] {
                        if marker[r] != mark {
                            marker[r] = mark;
                            sn_row_u32.push(r as u32);
                        }
                    }
                }
            } else if ncols > 0 {
                // Multi-column leaf supernode: first column entries are unique -> skip marker check.
                {
                    let mut k = perm_col_ptr[col_start];
                    let a_end = perm_col_ptr[col_start + 1];
                    while k < a_end && perm_row_idx[k] < col_end {
                        k += 1;
                    }
                    sn_row_u32.reserve(a_end - k);
                    for &r in &perm_row_idx[k..a_end] {
                        marker[r] = mark;
                        sn_row_u32.push(r as u32);
                    }
                }
                for col in (col_start + 1)..col_end {
                    let mut k = perm_col_ptr[col];
                    let a_end = perm_col_ptr[col + 1];
                    while k < a_end && perm_row_idx[k] < col_end {
                        k += 1;
                    }
                    for &r in &perm_row_idx[k..a_end] {
                        if marker[r] != mark {
                            marker[r] = mark;
                            sn_row_u32.push(r as u32);
                        }
                    }
                }
            }

            sort_u32_small(&mut sn_row_u32[upd_start..]);
        }

        sn_row_ptr[s + 1] = sn_row_u32.len();

        let front_size = sn_row_ptr[s + 1] - sn_row_ptr[s];
        if front_size > max_front_size {
            max_front_size = front_size;
        }

        if ncols > 0 {
            est_nnz_l += ncols * front_size - ncols * (ncols - 1) / 2;
        }

        // Front factorization FLOPs:
        // front_flops = k*m^2 - k^2*m + k^3/3 where k = ncols, m = front_size.
        let kf = ncols as f64;
        let mf = front_size as f64;
        let front_flops = kf * mf * mf - kf * kf * mf + (kf * kf * kf) / 3.0;
        cp_weight[s] = front_flops;

        let mut total_flops = front_flops;
        for &c in &sn_children[ch_start..ch_end] {
            total_flops += subtree_flops[c];
        }
        subtree_flops[s] = total_flops;
    }

    // 2b. Compute top-down critical-path weights in reverse postorder (A10):
    //     cp_weight[s] = front_flops[s] + cp_weight[parent[s]].
    for s in (0..num_sn).rev() {
        let p = sn_parent[s];
        if p >= 0 {
            cp_weight[s] += cp_weight[p as usize];
        }
    }

    // 3. Build child-to-parent relative row maps (`sn_rel_map_ptr` / `sn_rel_map`) in O(1)
    //    per update row by iterating over parents and reusing `marker` as `row_to_local` (A13).
    let mut sn_rel_map_ptr = vec![0usize; num_sn + 1];
    let mut total_rel_entries = 0usize;
    for c in 0..num_sn {
        sn_rel_map_ptr[c] = total_rel_entries;
        if sn_parent[c] >= 0 {
            let c_ncols = sn_ptr[c + 1] - sn_ptr[c];
            let c_front = sn_row_ptr[c + 1] - sn_row_ptr[c];
            total_rel_entries += c_front - c_ncols;
        }
    }
    sn_rel_map_ptr[num_sn] = total_rel_entries;
    let mut sn_rel_map = vec![0usize; total_rel_entries];

    let row_to_local = &mut marker;
    for p in 0..num_sn {
        let ch_start = sn_children_ptr[p];
        let ch_end = sn_children_ptr[p + 1];
        if ch_start == ch_end {
            continue;
        }

        let p_col_start = sn_ptr[p] as u32;
        let p_col_end = sn_ptr[p + 1] as u32;
        let p_ncols = (p_col_end - p_col_start) as usize;
        let p_upd = &sn_row_u32[sn_row_ptr[p] + p_ncols..sn_row_ptr[p + 1]];
        for (idx, &r) in p_upd.iter().enumerate() {
            row_to_local[r as usize] = (p_ncols + idx) as u32;
        }

        for &c in &sn_children[ch_start..ch_end] {
            let c_ncols = sn_ptr[c + 1] - sn_ptr[c];
            let c_upd = &sn_row_u32[sn_row_ptr[c] + c_ncols..sn_row_ptr[c + 1]];
            let dst = &mut sn_rel_map[sn_rel_map_ptr[c]..sn_rel_map_ptr[c + 1]];
            for (out, &r) in dst.iter_mut().zip(c_upd.iter()) {
                let pos = if r >= p_col_start && r < p_col_end {
                    (r - p_col_start) as usize
                } else {
                    assert!(
                        r >= p_col_end,
                        "child supernode {c} update row {r} missing from parent supernode {p} front"
                    );
                    let loc = row_to_local[r as usize] as usize;
                    debug_assert_eq!(
                        sn_row_u32[sn_row_ptr[p] + loc],
                        r,
                        "child supernode {c} update row {r} missing from parent supernode {p} front"
                    );
                    loc
                };
                *out = pos;
            }
        }
    }

    // 4. Widen compact `u32` row indices to public `Vec<usize>`.
    let sn_row_idx: Vec<usize> = sn_row_u32.into_iter().map(|v| v as usize).collect();
    let nnz_lower = perm_val_map.len();

    SymbolicAnalysis::new(
        SymbolicData {
            n,
            perm,
            inv_perm,
            sn_ptr,
            sn_parent,
            sn_children_ptr,
            sn_children,
            sn_row_ptr,
            sn_row_idx,
            sn_rel_map_ptr,
            sn_rel_map,
            est_nnz_l,
            max_front_size,
            subtree_flops,
            cp_weight,
            pattern_hash: hash,
            nnz_lower,
            perm_col_ptr,
            perm_row_idx,
            perm_val_map,
            symbolic_ms: 0.0,
        },
        deficiency,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Helper: build lower-triangular CSC pattern from symmetric undirected edges (plus diagonal).
    fn lower_csc_from_edges(
        n: usize,
        edges: &[(usize, usize)],
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let mut cols: Vec<Vec<usize>> = (0..n).map(|j| vec![j]).collect();
        for &(u, v) in edges {
            let (r, c) = if u >= v { (u, v) } else { (v, u) };
            cols[c].push(r);
        }
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for c in cols.iter_mut() {
            c.sort_unstable();
            c.dedup();
            row_idx.extend_from_slice(c);
            col_ptr.push(row_idx.len());
        }
        let val_map = (0..row_idx.len()).collect();
        (col_ptr, row_idx, val_map)
    }

    /// Check all universal invariants of `SymbolicAnalysis`.
    fn assert_invariants(sym: &SymbolicAnalysis) {
        let num_sn = sym.num_supernodes();
        assert_eq!(sym.sn_ptr.len(), num_sn + 1);
        assert_eq!(sym.sn_children_ptr.len(), num_sn + 1);
        assert_eq!(sym.sn_row_ptr.len(), num_sn + 1);
        assert_eq!(sym.sn_rel_map_ptr.len(), num_sn + 1);
        assert_eq!(sym.subtree_flops.len(), num_sn);
        assert_eq!(sym.cp_weight.len(), num_sn);
        assert_eq!(sym.nnz_lower, sym.perm_val_map.len());

        let mut recomputed_nnz = 0usize;
        let mut recomputed_max_front = 0usize;
        let mut front_flops = vec![0.0f64; num_sn];

        for s in 0..num_sn {
            let col_start = sym.sn_ptr[s];
            let col_end = sym.sn_ptr[s + 1];
            let ncols = col_end - col_start;
            let rows = sym.sn_rows(s);
            let front_size = rows.len();

            assert!(front_size >= ncols);
            // First ncols rows are exactly col_start..col_end in ascending order.
            for (i, col) in (col_start..col_end).enumerate() {
                assert_eq!(rows[i], col, "sn {s} own column mismatch at offset {i}");
            }
            // Entire front row slice is strictly ascending.
            for w in rows.windows(2) {
                assert!(w[0] < w[1], "sn {s} rows not strictly sorted: {:?}", rows);
            }
            // Update rows are strictly >= col_end.
            for &r in sym.sn_update_rows(s) {
                assert!(r >= col_end, "sn {s} update row {r} < col_end {col_end}");
            }

            if ncols > 0 {
                recomputed_nnz += ncols * front_size - ncols * (ncols - 1) / 2;
            }
            recomputed_max_front = recomputed_max_front.max(front_size);

            let kf = ncols as f64;
            let mf = front_size as f64;
            front_flops[s] = kf * mf * mf - kf * kf * mf + (kf * kf * kf) / 3.0;

            // Check sn_rel_map exactness.
            let p = sym.sn_parent[s];
            let rel = sym.sn_rel_map_of(s);
            if p < 0 {
                assert!(rel.is_empty(), "root sn {s} must have empty sn_rel_map");
            } else {
                let pu = p as usize;
                let upd = sym.sn_update_rows(s);
                let p_rows = sym.sn_rows(pu);
                assert_eq!(rel.len(), upd.len(), "sn {s} rel_map length mismatch");
                for (&r, &off) in upd.iter().zip(rel.iter()) {
                    assert_eq!(
                        p_rows[off], r,
                        "sn {s} -> parent {pu}: rel_map offset {off} gives {}, expected {r}",
                        p_rows[off]
                    );
                }
                // Relative offsets must be strictly increasing since both row lists are sorted.
                for w in rel.windows(2) {
                    assert!(
                        w[0] < w[1],
                        "sn {s} rel_map not strictly ascending: {:?}",
                        rel
                    );
                }
            }
        }

        // Verify top-down cp_weight invariant: cp_weight[s] == front_flops[s] + cp_weight[parent[s]].
        for s in (0..num_sn).rev() {
            let expected = front_flops[s]
                + if sym.sn_parent[s] >= 0 {
                    sym.cp_weight[sym.sn_parent[s] as usize]
                } else {
                    0.0
                };
            assert!(
                (sym.cp_weight[s] - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                "sn {s} cp_weight mismatch: {} vs {expected}",
                sym.cp_weight[s]
            );
        }

        assert_eq!(sym.est_nnz_l, recomputed_nnz);
        assert_eq!(sym.max_front_size, recomputed_max_front);
    }

    #[test]
    fn test_arrow_and_branching_supernodes() {
        // 7-node branching tree with cross-branch fill into separator {5, 6}:
        // Leaf branch A: {0, 1} connected to 5 and 6
        // Leaf branch B: {2, 3, 4} connected to 5 and 6 (4 connected to 5, 2 connected to 6)
        // Separator root: {5, 6}
        let n = 7;
        let edges = [
            (0, 1),
            (0, 5),
            (1, 6),
            (2, 3),
            (2, 6),
            (3, 4),
            (4, 5),
            (5, 6),
        ];
        let (col_ptr, row_idx, val_map) = lower_csc_from_edges(n, &edges);

        // Supernodes:
        // sn 0: [0..2), parent = 2
        // sn 1: [2..5), parent = 2
        // sn 2: [5..7), parent = -1
        let sn_ptr = vec![0, 2, 5, 7];
        let sn_parent = vec![2isize, 2, -1];
        let id: Vec<usize> = (0..n).collect();

        let sym = build_symbolic_analysis(
            n,
            id.clone(),
            id,
            sn_ptr,
            sn_parent,
            col_ptr,
            row_idx,
            val_map,
        );

        assert_invariants(&sym);

        assert_eq!(sym.sn_children_of(0), &[]);
        assert_eq!(sym.sn_children_of(1), &[]);
        assert_eq!(sym.sn_children_of(2), &[0, 1]);

        assert_eq!(sym.sn_rows(0), &[0, 1, 5, 6]);
        assert_eq!(sym.sn_rows(1), &[2, 3, 4, 5, 6]);
        assert_eq!(sym.sn_rows(2), &[5, 6]);

        assert_eq!(sym.sn_rel_map_of(0), &[0, 1]);
        assert_eq!(sym.sn_rel_map_of(1), &[0, 1]);
        assert_eq!(sym.sn_rel_map_of(2), &[]);

        // est_nnz_l:
        // sn 0 (k=2, m=4): 2*4 - 1 = 7
        // sn 1 (k=3, m=5): 3*5 - 3 = 12
        // sn 2 (k=2, m=2): 2*2 - 1 = 3
        assert_eq!(sym.est_nnz_l, 22);
        assert_eq!(sym.max_front_size, 5);

        // Check bottom-up subtree_flops and top-down cp_weight:
        let f0 = 2.0 * 16.0 - 4.0 * 4.0 + 8.0 / 3.0;
        let f1 = 3.0 * 25.0 - 9.0 * 5.0 + 27.0 / 3.0;
        let f2 = 2.0 * 4.0 - 4.0 * 2.0 + 8.0 / 3.0;
        assert!((sym.subtree_flops[0] - f0).abs() < 1e-12);
        assert!((sym.subtree_flops[1] - f1).abs() < 1e-12);
        assert!((sym.subtree_flops[2] - (f0 + f1 + f2)).abs() < 1e-12);
        assert!((sym.cp_weight[2] - f2).abs() < 1e-12);
        assert!((sym.cp_weight[0] - (f0 + f2)).abs() < 1e-12);
        assert!((sym.cp_weight[1] - (f1 + f2)).abs() < 1e-12);
    }

    #[test]
    fn test_multi_level_propagation_and_rel_map_into_update_rows() {
        // 3-level chain where child 0 has an edge directly to ancestor 2 (bypassing parent 1's A entries):
        // sn 0: [0..2), parent = 1, edge (0, 2) and (1, 5)
        // sn 1: [2..4), parent = 2, edge (3, 4)
        // sn 2: [4..6), parent = -1
        let n = 6;
        let edges = [(0, 1), (0, 2), (1, 5), (2, 3), (3, 4), (4, 5)];
        let (col_ptr, row_idx, val_map) = lower_csc_from_edges(n, &edges);

        let sn_ptr = vec![0, 2, 4, 6];
        let sn_parent = vec![1isize, 2, -1];
        let id: Vec<usize> = (0..n).collect();

        let sym = build_symbolic_analysis(
            n,
            id.clone(),
            id,
            sn_ptr,
            sn_parent,
            col_ptr,
            row_idx,
            val_map,
        );

        assert_invariants(&sym);
        assert_eq!(sym.sn_rows(0), &[0, 1, 2, 5]);
        assert_eq!(sym.sn_rows(1), &[2, 3, 4, 5]);
        assert_eq!(sym.sn_rows(2), &[4, 5]);
        assert_eq!(sym.sn_rel_map_of(0), &[0, 3]);
        assert_eq!(sym.sn_rel_map_of(1), &[0, 1]);
        assert_eq!(sym.sn_rel_map_of(2), &[]);
        // sn 0: 2*4 - 1 = 7, sn 1: 2*4 - 1 = 7, sn 2: 2*2 - 1 = 3 -> total 17
        assert_eq!(sym.est_nnz_l, 17);
    }

    #[test]
    fn test_one_col_leaves_and_large_update_sort() {
        // Mix of 1-column leaves (direct copy fast path), multi-column leaf, and parent
        // with >24 update rows to exercise both insertion sort and sort_unstable branches.
        let n = 40;
        let mut edges = Vec::new();
        // 1-col leaves: 0, 1, 2 -> parent sn 3 = [3..5) -> root sn 4 = [5..40)
        for r in (5..n).step_by(2) {
            edges.push((0, r));
        }
        for r in (6..n).step_by(2) {
            edges.push((1, r));
        }
        edges.push((2, 3));
        edges.push((2, 39));
        edges.push((0, 3));
        edges.push((1, 4));
        edges.push((3, 5));
        for j in 5..n {
            for i in (j + 1)..n {
                edges.push((i, j));
            }
        }
        let (col_ptr, row_idx, val_map) = lower_csc_from_edges(n, &edges);
        let sn_ptr = vec![0, 1, 2, 3, 5, n];
        let sn_parent = vec![3isize, 3, 3, 4, -1];
        let id: Vec<usize> = (0..n).collect();

        let sym = build_symbolic_analysis(
            n,
            id.clone(),
            id,
            sn_ptr,
            sn_parent,
            col_ptr,
            row_idx,
            val_map,
        );
        assert_invariants(&sym);
        // sn 3 must inherit ALL rows 5..40 from its three 1-col leaf children.
        let expected_sn3: Vec<usize> = (3..n).collect();
        assert_eq!(sym.sn_rows(3), expected_sn3.as_slice());
        // sn 0 update rows: 3 plus odd rows in 5..40
        let mut expected_sn0 = vec![0, 3];
        expected_sn0.extend((5..n).step_by(2));
        assert_eq!(sym.sn_rows(0), expected_sn0.as_slice());
    }

    #[test]
    fn public_assembly_maps_original_csc_slots_for_both_precisions() {
        use crate::numeric::{fp32, multifrontal, solve};
        use crate::parallel::dag_pool::DagThreadPool;
        use crate::{SolverError, SolverOptions, SymCscMatrix};

        let mut a = SymCscMatrix::from_lower_csc(
            3,
            vec![0, 2, 4, 5],
            vec![0, 2, 1, 2, 2],
            vec![4., 1., 3., -2., 7.],
        )
        .unwrap();
        let assemble_map = |slots| {
            build_symbolic_analysis(
                3,
                vec![2, 0, 1],
                vec![1, 2, 0],
                vec![0, 3],
                vec![-1],
                vec![0, 3, 4, 5],
                vec![0, 1, 2, 1, 2],
                slots,
            )
        };
        let sym = assemble_map(vec![4, 1, 3, 0, 2]);
        assert_eq!(sym.pattern_hash, a.pattern_hash());
        let pool = DagThreadPool::new(1);
        let opts = SolverOptions::default();
        let num = multifrontal::factor_multifrontal(&a, &sym, &opts, &pool).unwrap();
        let small = fp32::factor_multifrontal_f32(&a, &sym, &opts, &pool).unwrap();
        let mut b = [6., -7., 17.];
        let mut x = b;
        solve::solve_in_place(&num, &sym, &mut b);
        fp32::solve_in_place_f32(&small, &sym, &mut x);
        for (i, expected) in [1., -1., 2.].into_iter().enumerate() {
            assert!((b[i] - expected).abs() < 1e-14);
            assert!((x[i] - expected).abs() < 1e-5);
        }
        let mut other = a.clone();
        other.row_idx[1] = 1;
        assert!(matches!(
            multifrontal::factor_multifrontal(&other, &sym, &opts, &pool),
            Err(SolverError::PatternMismatch(_))
        ));
        a.row_idx[0] = 3;
        assert!(matches!(
            fp32::factor_multifrontal_f32(&a, &sym, &opts, &pool),
            Err(SolverError::InvalidMatrix(_))
        ));
        for bad in [
            vec![4, 1, 3, 0, 0],
            vec![4, 3, 1, 0, 2],
            vec![4, 0, 3, 1, 2],
        ] {
            assert!(std::panic::catch_unwind(|| assemble_map(bad)).is_err());
        }
    }

    #[test]
    fn test_disconnected_forest_and_empty_matrix() {
        // Two disconnected 2x2 dense blocks.
        let n = 4;
        let edges = [(0, 1), (2, 3)];
        let (col_ptr, row_idx, val_map) = lower_csc_from_edges(n, &edges);
        let sn_ptr = vec![0, 2, 4];
        let sn_parent = vec![-1isize, -1];
        let id: Vec<usize> = (0..n).collect();

        let sym = build_symbolic_analysis(
            n,
            id.clone(),
            id,
            sn_ptr,
            sn_parent,
            col_ptr,
            row_idx,
            val_map,
        );
        assert_invariants(&sym);
        assert_eq!(sym.sn_rows(0), &[0, 1]);
        assert_eq!(sym.sn_rows(1), &[2, 3]);
        assert_eq!(sym.est_nnz_l, 6);
        assert_eq!(sym.max_front_size, 2);

        // Empty 0x0 matrix.
        let empty =
            build_symbolic_analysis(0, vec![], vec![], vec![0], vec![], vec![0], vec![], vec![]);
        assert_invariants(&empty);
        assert_eq!(empty.est_nnz_l, 0);
        assert_eq!(empty.max_front_size, 0);
        assert!(empty.cp_weight.is_empty());
        assert_eq!(
            empty.pattern_hash,
            crate::SymCscMatrix::hash_pattern(0, &[0], &[])
        );
        assert_eq!(empty.nnz_lower, 0);
    }
}
