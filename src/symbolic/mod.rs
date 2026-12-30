//! Symbolic analysis: fill-reducing permutation composition, direct permuted elimination tree,
//! postordering, Brent's-Law + early-zero-diagonal `Auto` cost model, supernode amalgamation,
//! front row patterns, and child-to-parent assembly maps.

pub mod assembly;
pub mod etree;
mod matching;
pub(crate) mod structural;

use std::time::Instant;

use crate::SolverOptions;
use crate::matrix::{SolverError, SymCscMatrix};

/// Parallel Nested Dissection speedup factor relative to 1T (G2-03 parallel ND).
const ND_PAR_SPEEDUP: f64 = 6.0;

struct OrderingCost {
    col_flops: f64,
    crit_col_flops: f64,
    max_col: usize,
    zero_diag_col_flops: f64,
}

struct EvaluatedOrdering {
    final_perm: Vec<usize>,
    final_inv_perm: Vec<usize>,
    perm_col_ptr: Vec<usize>,
    perm_row_idx: Vec<usize>,
    perm_val_map: Vec<usize>,
    post_parent: Vec<isize>,
    col_counts: Vec<usize>,
}

/// Build both the elimination tree and the final lower CSC from the same
/// row buckets. Each original edge (lo, hi), lo < hi, makes hi an ancestor
/// of lo in the elimination tree. Postordering therefore never reverses it.
/// Scanning the buckets in postorder emits already sorted CSC row indices.
///
/// Source slots fit in 32 bits for typical inputs, giving 8 bytes per
/// bucket entry. Use pointer-sized slots for matrices with more entries.
fn postordered_pattern<S>(
    mat: &SymCscMatrix,
    ord_perm: Vec<usize>,
    ord_inv_perm: Vec<usize>,
) -> Result<EvaluatedOrdering, SolverError>
where
    S: Copy + Default + TryFrom<usize> + TryInto<usize>,
{
    let n = mat.n;
    if n >= i32::MAX as usize {
        return Err(SolverError::InvalidDimensions(
            "matrix dimension exceeds i32 range".into(),
        ));
    }
    let nnz = mat.row_idx.len();
    let inv: Vec<u32> = ord_inv_perm.iter().map(|&x| x as u32).collect();
    drop(ord_inv_perm);
    let mut row_ptr = vec![0usize; n + 1];
    let mut lengths = vec![0u32; n];
    for (j, p) in mat.col_ptr.windows(2).enumerate() {
        let c = inv[j];
        for &i in &mat.row_idx[p[0]..p[1]] {
            let r = inv[i];
            row_ptr[r.max(c) as usize + 1] += 1;
            lengths[r.min(c) as usize] += 1;
        }
    }

    // Prefix sums shifted one place to the right. Advancing each
    // starting offset during scatter leaves exactly the final pointers.
    let mut offset = 0;
    for x in &mut row_ptr[1..] {
        let len = *x;
        *x = offset;
        offset += len;
    }
    let mut entries = vec![(0u32, S::default()); nnz];
    for (j, p) in mat.col_ptr.windows(2).enumerate() {
        let c = inv[j];
        for (k, &i) in mat.row_idx[p[0]..p[1]].iter().enumerate() {
            let r = inv[i];
            let dst = &mut row_ptr[r.max(c) as usize + 1];
            let slot = S::try_from(p[0] + k).ok().expect("source slot fits");
            entries[*dst] = (r.min(c), slot);
            *dst += 1;
        }
    }
    drop(inv);

    let mut ord_parent = vec![-1isize; n];
    let mut ancestor = vec![u32::MAX; n];
    for (k, p) in row_ptr.windows(2).enumerate() {
        let ku = k as u32;
        for &(mut j, _) in &entries[p[0]..p[1]] {
            while j != ku {
                let i = j as usize;
                j = std::mem::replace(&mut ancestor[i], ku);
                if j == u32::MAX {
                    ord_parent[i] = k as isize;
                    break;
                }
            }
        }
    }
    drop(ancestor);
    let (post, inv_post) = etree::postorder_etree(&ord_parent);
    if post.len() != n {
        return Err(SolverError::InternalError(format!(
            "postorder_etree returned length {} for n={n}",
            post.len()
        )));
    }
    let mut final_perm = Vec::with_capacity(n);
    let mut final_inv_perm = vec![0usize; n];
    let mut post_parent = vec![-1isize; n];
    let mut perm_col_ptr = vec![0usize; n + 1];
    let mut start = 0;
    for (k, &u) in post.iter().enumerate() {
        let old = ord_perm[u];
        final_perm.push(old);
        final_inv_perm[old] = k;
        let p = ord_parent[u];
        if p >= 0 {
            post_parent[k] = inv_post[p as usize] as isize;
        }
        perm_col_ptr[k + 1] = start;
        start += lengths[u] as usize;
    }
    drop((lengths, ord_parent, ord_perm));
    let mut perm_row_idx = vec![0usize; nnz];
    let mut perm_val_map = vec![0usize; nnz];
    for (i, &hi) in post.iter().enumerate() {
        for &(lo, slot) in &entries[row_ptr[hi]..row_ptr[hi + 1]] {
            let j = inv_post[lo as usize];
            debug_assert!(j <= i);
            let dst = &mut perm_col_ptr[j + 1];
            perm_row_idx[*dst] = i;
            perm_val_map[*dst] = slot.try_into().ok().expect("slot originated as usize");
            *dst += 1;
        }
    }
    drop((entries, row_ptr, inv_post, post));
    let col_counts =
        etree::column_counts_in_order(n, &perm_col_ptr, &perm_row_idx, &post_parent, 0..n);
    Ok(EvaluatedOrdering {
        final_perm,
        final_inv_perm,
        perm_col_ptr,
        perm_row_idx,
        perm_val_map,
        post_parent,
        col_counts,
    })
}

/// Price natural elimination exactly for half-bandwidths up to 64.
/// The lowest set bit is the parent. Every later neighbor must also
/// occur in that parent's column after eliminating this one. Forwarding
/// just the remaining mask to the parent propagates the whole clique
/// inductively, even across gaps in the band.
fn band_order(mat: &SymCscMatrix) -> Option<EvaluatedOrdering> {
    let n = mat.n;
    if n < 128 || n >= i32::MAX as usize {
        return None;
    }
    let mut diagonal = true;
    let mut complete = true;
    for (j, p) in mat.col_ptr.windows(2).enumerate() {
        let col = &mat.row_idx[p[0]..p[1]];
        if let Some(&i) = col.last() {
            if i - j > 64 {
                return None;
            }
            diagonal &= i == j;
        }
        complete &= col.first() == Some(&j) && mat.values[p[0]] != 0.;
        if !diagonal && !complete {
            return None;
        }
    }
    let mut pending = [0u64; 64];
    let mut parent = Vec::with_capacity(n);
    let mut counts = Vec::with_capacity(n);
    let mut nnz = 0usize;
    let mut chain = true;
    for j in 0..n {
        let mut mask = std::mem::take(&mut pending[j % 64]);
        let col = &mat.row_idx[mat.col_ptr[j]..mat.col_ptr[j + 1]];
        // Every nonempty column of an eligible matrix starts with its diagonal.
        for &i in col.iter().skip(1) {
            mask |= 1u64 << (i - j - 1);
        }
        let count = mask.count_ones() as usize + 1;
        counts.push(count);
        nnz = nnz.checked_add(count)?;
        // Keep AMD available when a narrow original band still has
        // substantial holes. A diagonal-only input has no graph to order.
        if !diagonal && nnz > mat.row_idx.len().saturating_mul(2) {
            return None;
        }
        if mask == 0 {
            parent.push(-1);
            continue;
        }
        let offset = mask.trailing_zeros() as usize + 1;
        let p = j + offset;
        chain &= offset == 1;
        parent.push(p as isize);
        if offset < 64 {
            pending[p % 64] |= mask >> offset;
        }
    }
    let (perm, inv) = if chain {
        ((0..n).collect(), (0..n).collect())
    } else {
        etree::postorder_etree(&parent)
    };
    if chain || perm.iter().copied().eq(0..n) {
        return Some(EvaluatedOrdering {
            final_perm: perm,
            final_inv_perm: inv,
            perm_col_ptr: mat.col_ptr.clone(),
            perm_row_idx: mat.row_idx.clone(),
            perm_val_map: (0..mat.values.len()).collect(),
            post_parent: parent,
            col_counts: counts,
        });
    }
    let (cp, ri, map) = mat.permute_lower(&perm, &inv);
    let post_parent = perm
        .iter()
        .map(|&j| {
            if parent[j] < 0 {
                -1
            } else {
                inv[parent[j] as usize] as isize
            }
        })
        .collect();
    let col_counts = perm.iter().map(|&j| counts[j]).collect();
    Some(EvaluatedOrdering {
        final_perm: perm,
        final_inv_perm: inv,
        perm_col_ptr: cp,
        perm_row_idx: ri,
        perm_val_map: map,
        post_parent,
        col_counts,
    })
}

/// A validated lower CSC column stores its diagonal first, if present.
fn compute_diag_is_zero(mat: &SymCscMatrix) -> (Vec<bool>, usize, usize) {
    let mut zero = Vec::with_capacity(mat.n);
    let mut edges = mat.row_idx.len();
    let mut count = 0;
    for (j, p) in mat.col_ptr.windows(2).enumerate() {
        let diag = p[0] < p[1] && mat.row_idx[p[0]] == j;
        edges -= usize::from(diag);
        let missing = !diag || mat.values[p[0]] == 0.0;
        zero.push(missing);
        count += usize::from(missing);
    }
    (zero, count, edges)
}

/// Compute O(n) elimination-tree work, critical-path span, max column count, and zero-diagonal
/// FLOP share in postorder (`k < post_parent[k]`) for A11's Brent's-Law cost model.
fn compute_ordering_cost(
    n: usize,
    post_parent: &[isize],
    col_counts: &[usize],
    final_perm: &[usize],
    diag_is_zero: &[bool],
) -> OrderingCost {
    let mut cp = vec![0.0f64; n];
    let mut col_flops = 0.0f64;
    let mut crit_col_flops = 0.0f64;
    let mut max_col = 0usize;
    let mut zero_diag_col_flops = 0.0f64;

    for k in 0..n {
        let c = col_counts[k];
        let f = (c as f64) * (c as f64);
        col_flops += f;
        if c > max_col {
            max_col = c;
        }
        if diag_is_zero[final_perm[k]] {
            zero_diag_col_flops += f;
        }
        let my_cp = cp[k] + f;
        if my_cp > crit_col_flops {
            crit_col_flops = my_cp;
        }
        let p = post_parent[k];
        if p >= 0 {
            let pu = p as usize;
            if my_cp > cp[pu] {
                cp[pu] = my_cp;
            }
        }
    }

    OrderingCost {
        col_flops,
        crit_col_flops,
        max_col,
        zero_diag_col_flops,
    }
}

/// Predict multifrontal factorization wall time (ms) using A11's Brent's-Law + early-zero-diagonal
/// delayed-pivot cascade multiplier.
fn estimate_factor_ms(cost: &OrderingCost, n: usize, diag_zero: usize, threads: usize) -> f64 {
    const R_1T_FLOPS_PER_MS: f64 = 10.0e6; // 10 GFLOP/s effective 1T multifrontal rate
    let p = threads.clamp(1, 8) as f64;
    let p_eff = 1.0 + 0.55 * (p - 1.0);
    let work = cost.col_flops;
    let span = cost.crit_col_flops.min(work);
    let base_ms = (work - span) / (p_eff * R_1T_FLOPS_PER_MS) + span / R_1T_FLOPS_PER_MS;

    let z_frac = if n > 0 {
        diag_zero as f64 / n as f64
    } else {
        0.0
    };
    let z_flop_share = if work > 0.0 {
        cost.zero_diag_col_flops / work
    } else {
        0.0
    };
    let early_z = (z_frac - z_flop_share).max(0.0);
    let delay_mult = if early_z > 0.15 && cost.max_col >= 1_000 {
        1.0 + 12.0 * early_z
    } else if z_frac > 0.80 && cost.max_col >= 1_000 {
        // Pure zero-diagonal graph adjacency matrices (e.g. Pajek/Reuters911) trigger
        // delayed-pivot cascades proportional to the maximum front width; favor balanced
        // ND trees with smaller max_col over deep AMD chains.
        1.0 + 2.0 * (cost.max_col as f64 / 1_000.0)
    } else {
        1.0
    };
    base_ms * delay_mult
}

/// Predict Nested Dissection ordering + evaluation overhead (ms) (A11).
fn estimate_nd_overhead_ms(n: usize, nnz_edges: usize, nd_parallel_speedup: f64) -> f64 {
    let nf = n as f64;
    let ef = nnz_edges as f64;
    let ord_ms = (2.8e-3 * nf + 0.85e-3 * ef) / nd_parallel_speedup.max(1.0);
    let eval_ms = 0.25e-3 * nf + 0.05e-3 * ef;
    ord_ms + eval_ms
}

/// Run complete symbolic analysis on symmetric lower-triangular CSC matrix `mat`.
///
/// Pipeline:
/// 1. Fill-reducing ordering (`crate::ordering::compute_ordering_with_threads`), using
///    A11's Brent's-Law + early-zero-diagonal cost model for `OrderingStrategy::Auto`.
/// 2. Group the input by permuted lower row to build the elimination tree.
/// 3. Compose the ordering with the postorder and relabel the tree in O(n).
/// 4. Scatter the row buckets directly into postordered lower CSC.
/// 5. Compute exact column counts and amalgamated supernode tree (`opts.nemin`).
/// 6. Assemble frontal row patterns, O(1) `sn_rel_map`, `est_nnz_l`, `max_front_size`,
///    `subtree_flops`, top-down `cp_weight`, `pattern_hash`, and `nnz_lower`.
pub fn analyze(
    mat: &SymCscMatrix,
    opts: &SolverOptions,
) -> Result<assembly::SymbolicAnalysis, SolverError> {
    let t0 = Instant::now();
    let n = mat.n;

    mat.validate()?;

    if n == 0 {
        let mut sym = assembly::assemble(
            (&mat.col_ptr, &mat.row_idx),
            Vec::new(),
            Vec::new(),
            vec![0],
            Vec::new(),
            vec![0],
            Vec::new(),
            Vec::new(),
        );
        sym.data.symbolic_ms = t0.elapsed().as_secs_f64() * 1e3;
        return Ok(sym);
    }

    // Helper: given an ordering (ord_perm, ord_inv_perm), compute direct permuted etree,
    // postorder, single lower-CSC permutation, O(n) relabeled post_parent, and column counts.
    let eval_ordering = |ord_perm: Vec<usize>,
                         ord_inv_perm: Vec<usize>|
     -> Result<EvaluatedOrdering, SolverError> {
        if ord_perm.len() != n || ord_inv_perm.len() != n {
            return Err(SolverError::InternalError(format!(
                "ordering returned invalid permutation lengths ({}, {}) for n={n}",
                ord_perm.len(),
                ord_inv_perm.len()
            )));
        }
        if u32::try_from(mat.row_idx.len()).is_ok() {
            postordered_pattern::<u32>(mat, ord_perm, ord_inv_perm)
        } else {
            postordered_pattern::<usize>(mat, ord_perm, ord_inv_perm)
        }
    };

    // Recognize narrow bands and exact grids before building the general
    // ordering graph. Reuse that graph for AMD, matching and ND trials.
    let mut pending_matching = None;
    let evaluated = if opts.ordering == crate::OrderingStrategy::Auto
        && let Some(band) = band_order(mat)
    {
        band
    } else if opts.ordering == crate::OrderingStrategy::Auto
        && let Some(p) = crate::ordering::lattice::order(mat)
    {
        let ip = crate::ordering::invert_and_validate_perm(n, &p);
        eval_ordering(p, ip)?
    } else if opts.ordering == crate::OrderingStrategy::Auto {
        let graph = crate::ordering::OrderingGraph::for_analysis(mat, n >= 4_000);
        let (amd_p, amd_ip) = graph.order(crate::OrderingStrategy::Amd, opts.num_threads);
        let amd_res = eval_ordering(amd_p, amd_ip)?;
        if n >= 4_000 {
            let (diag_is_zero, diag_zero, nnz_edges) = compute_diag_is_zero(mat);
            let eff_threads = if opts.num_threads == 0 {
                std::thread::available_parallelism()
                    .map(|p| p.get())
                    .unwrap_or(1)
            } else {
                opts.num_threads
            };
            let nd_speedup =
                1.0 + (ND_PAR_SPEEDUP - 1.0) * ((eff_threads.clamp(1, 8) - 1) as f64 / 7.0);
            let est_nd_ovh = estimate_nd_overhead_ms(n, nnz_edges, nd_speedup);
            let amd_cost = compute_ordering_cost(
                n,
                &amd_res.post_parent,
                &amd_res.col_counts,
                &amd_res.final_perm,
                &diag_is_zero,
            );
            let amd_est_ms = estimate_factor_ms(&amd_cost, n, diag_zero, eff_threads);
            let avg_deg = (2.0 * nnz_edges as f64) / (n as f64);
            // A second ordering can pay for itself across many refactors,
            // even when a single AMD factor is inexpensive.
            let try_nd = if n >= 8_000 {
                amd_est_ms > 3.0 * est_nd_ovh || (n >= 20_000 && avg_deg >= 12.0)
            } else {
                avg_deg >= 24.0 || amd_est_ms > 2.0 * est_nd_ovh
            };
            let (best, cost) = if try_nd {
                let (nd_p, nd_ip) =
                    graph.order(crate::OrderingStrategy::NestedDissection, opts.num_threads);
                let nd_res = eval_ordering(nd_p, nd_ip)?;
                let nd_cost = compute_ordering_cost(
                    n,
                    &nd_res.post_parent,
                    &nd_res.col_counts,
                    &nd_res.final_perm,
                    &diag_is_zero,
                );
                let nd_est_ms = estimate_factor_ms(&nd_cost, n, diag_zero, eff_threads);
                if nd_est_ms < amd_est_ms {
                    (nd_res, nd_cost)
                } else {
                    (amd_res, amd_cost)
                }
            } else {
                (amd_res, amd_cost)
            };

            // Test the best structural order first. A narrow dissection can
            // already remove the large front that motivated contraction.
            if cost.max_col >= 128 && cost.col_flops >= 7_000.0 * n as f64 {
                let nnz = best.col_counts.iter().sum();
                if mat.values.iter().all(|&x| x == 1.0) {
                    pending_matching = Some((nnz, cost.max_col));
                } else if matching_diagonal(n, diag_zero)
                    && let Some(mut sym) =
                        matching::candidate(mat, opts, &graph, &diag_is_zero, nnz, cost.max_col)?
                {
                    sym.data.symbolic_ms = t0.elapsed().as_secs_f64() * 1e3;
                    return Ok(sym);
                }
            }
            best
        } else {
            amd_res
        }
    } else {
        let (ord_perm, ord_inv_perm) =
            crate::ordering::compute_ordering_with_threads(mat, opts.ordering, opts.num_threads);
        eval_ordering(ord_perm, ord_inv_perm)?
    };

    // A lower triangle with 4096 rows already occupies 64 MiB. Group
    // more columns only when repeated transfers of such large triangles
    // can dominate. On smaller separators or missing diagonals keep the
    // usual pivot groups, especially for rank-deficient systems.
    let wide = opts.nemin > 1
        && evaluated.col_counts.iter().any(|&m| m >= 4096)
        && mat
            .col_ptr
            .windows(2)
            .enumerate()
            .all(|(j, p)| p[0] < p[1] && mat.row_idx[p[0]] == j && mat.values[p[0]] != 0.0);
    let group = if wide {
        etree::build_wide_supernodes
    } else {
        etree::build_supernodes
    };
    let sn_tree = group(n, &evaluated.post_parent, &evaluated.col_counts, opts.nemin);

    // 6. Build front row structures, O(1) child-to-parent relative maps, FLOP/NNZ estimates,
    //    and top-down critical-path weights.
    let mut sym = assembly::assemble(
        (&mat.col_ptr, &mat.row_idx),
        evaluated.final_perm,
        evaluated.final_inv_perm,
        sn_tree.sn_ptr,
        sn_tree.sn_parent,
        evaluated.perm_col_ptr,
        evaluated.perm_row_idx,
        evaluated.perm_val_map,
    );
    sym.data.symbolic_ms = t0.elapsed().as_secs_f64() * 1e3;

    sym.pending_matching = pending_matching;
    Ok(sym)
}

fn matching_diagonal(n: usize, zero: usize) -> bool {
    zero >= n / 3 && zero < n - n / 20
}

impl assembly::SymbolicAnalysis {
    /// Finish an Auto analysis performed with unit placeholders. Call before the
    /// first factor only. The same matching and storage tests apply as when
    /// values are available at analysis. All later factors keep this layout.
    pub fn finalize_ordering(
        &mut self,
        mat: &SymCscMatrix,
        opts: &SolverOptions,
    ) -> Result<bool, SolverError> {
        let Some((nnz, front)) = self.pending_matching else {
            return Ok(false);
        };
        let start = Instant::now();
        mat.validate()?;
        if self.n != mat.n || self.pattern_hash != mat.pattern_hash() {
            return Err(SolverError::PatternMismatch(
                "ordering trial requires the analyzed CSC pattern".into(),
            ));
        }
        let (zero, count, _) = compute_diag_is_zero(mat);
        self.pending_matching = None;
        // The ordering strategy belongs to analysis. MA57 callers may
        // change ICNTL(6) before the numeric phase.
        if matching_diagonal(mat.n, count)
            && let Some(mut candidate) = matching::candidate(
                mat,
                opts,
                &crate::ordering::OrderingGraph::for_analysis(mat, true),
                &zero,
                nnz,
                front,
            )?
        {
            candidate.data.symbolic_ms = self.symbolic_ms + start.elapsed().as_secs_f64() * 1e3;
            *self = candidate;
            return Ok(true);
        }
        Ok(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_band_counts_match_reference_on_gaps_boundaries_and_disconnected_chains() {
        let n = 257;
        let mut seed = 89u64;
        for width in [0, 1, 7, 31, 32, 63, 64, 65] {
            for dense in [false, true] {
                let mut cp = vec![0];
                let mut ri = Vec::new();
                for j in 0..n {
                    for i in j..n.min(j + width + 1) {
                        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                        if i == j || i == j + width || (dense && seed >> 61 >= 3) {
                            ri.push(i);
                        }
                    }
                    cp.push(ri.len());
                }
                let values = vec![1.; ri.len()];
                let a = SymCscMatrix::from_lower_csc(n, cp, ri, values).unwrap();
                if width > 64 {
                    assert!(band_order(&a).is_none());
                    continue;
                }
                let got = band_order(&a).unwrap();
                let (cp, ri, map) = a.permute_lower(&got.final_perm, &got.final_inv_perm);
                let tree = etree::build_etree(n, &cp, &ri);
                let columns = etree::column_counts(n, &cp, &ri, &tree, &(0..n).collect::<Vec<_>>());
                assert_eq!(got.col_counts, columns);
                assert_eq!(got.post_parent, tree);
                assert_eq!(got.perm_col_ptr, cp);
                assert_eq!(got.perm_row_idx, ri);
                assert_eq!(got.perm_val_map, map);
            }
        }
        let mut cp = vec![0];
        let mut ri = Vec::new();
        for j in 0..n {
            ri.extend([j, j + 1, j + 64].into_iter().filter(|&i| i < n));
            cp.push(ri.len());
        }
        let values = vec![1.; ri.len()];
        let a = SymCscMatrix::from_lower_csc(n, cp, ri, values).unwrap();
        assert!(
            band_order(&a).is_none(),
            "a sparse band would cause excessive fill"
        );
    }

    #[test]
    fn postordered_buckets_match_two_explicit_permutations() {
        let mut seed = 1234u64;
        let mut next = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            (seed >> 32) as usize
        };
        for n in [0, 1, 2, 17, 47, 96, 129] {
            for density in [0, 1, 10, 65, 100] {
                let mut cp = vec![0];
                let mut ri = Vec::new();
                for j in 0..n {
                    for i in j..n {
                        if next() % 100 < density {
                            ri.push(i);
                        }
                    }
                    cp.push(ri.len());
                }
                let a =
                    SymCscMatrix::from_lower_csc(n, cp, ri.clone(), vec![1.; ri.len()]).unwrap();
                let mut perm: Vec<_> = (0..n).collect();
                for j in (1..n).rev() {
                    perm.swap(j, next() % (j + 1));
                }
                let inv = crate::ordering::invert_and_validate_perm(n, &perm);
                let (cp, ri, _) = a.permute_lower(&perm, &inv);
                let parent = etree::build_etree(n, &cp, &ri);
                let (post, _) = etree::postorder_etree(&parent);
                let p: Vec<_> = post.iter().map(|&u| perm[u]).collect();
                let ip = crate::ordering::invert_and_validate_perm(n, &p);
                let (cp, ri, slots) = a.permute_lower(&p, &ip);
                let parent = etree::build_etree(n, &cp, &ri);
                let id: Vec<usize> = (0..n).collect();
                let counts = etree::column_counts(n, &cp, &ri, &parent, &id);
                for got in [
                    postordered_pattern::<u32>(&a, perm.clone(), inv.clone()).unwrap(),
                    postordered_pattern::<usize>(&a, perm, inv).unwrap(),
                ] {
                    assert_eq!(got.final_perm, p);
                    assert_eq!(got.final_inv_perm, ip);
                    assert_eq!(got.perm_col_ptr, cp);
                    assert_eq!(got.perm_row_idx, ri);
                    assert_eq!(got.perm_val_map, slots);
                    assert_eq!(got.post_parent, parent);
                    assert_eq!(got.col_counts, counts);
                }
            }
        }
    }
}
