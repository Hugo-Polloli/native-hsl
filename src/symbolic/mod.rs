//! Symbolic analysis: fill-reducing permutation composition, direct permuted elimination tree,
//! postordering, Brent's-Law + early-zero-diagonal `Auto` cost model, supernode amalgamation,
//! front row patterns, and child-to-parent assembly maps.

pub mod assembly;
pub mod etree;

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

/// Compute the elimination tree of `P A P^T` directly from unpermuted lower-CSC `mat`
/// and `ord_inv_perm` (`ord_inv_perm[old] = new`), eliminating the redundant first
/// `mat.permute_lower` call (A13).
fn fast_build_etree_permuted(mat: &SymCscMatrix, ord_inv_perm: &[usize]) -> Vec<isize> {
    let n = mat.n;
    if n == 0 {
        return Vec::new();
    }
    assert!(
        n < u32::MAX as usize,
        "matrix dimension {n} exceeds u32::MAX - 1"
    );

    let col_ptr = &mat.col_ptr;
    let row_idx = &mat.row_idx;
    let ord_inv_u32: Vec<u32> = ord_inv_perm.iter().map(|&x| x as u32).collect();

    // Pass 1: count strictly-upper permuted entries per row `hi = max(ni, nj)`.
    let mut row_counts = vec![0u32; n];
    for old_j in 0..n {
        let mut k = col_ptr[old_j];
        let end = col_ptr[old_j + 1];
        if k < end && row_idx[k] == old_j {
            k += 1;
        }
        let nj = ord_inv_u32[old_j];
        for &old_i in &row_idx[k..end] {
            if old_i == old_j {
                continue;
            }
            let ni = ord_inv_u32[old_i];
            row_counts[ni.max(nj) as usize] += 1;
        }
    }

    let mut row_ptr = vec![0usize; n + 1];
    let mut cur = vec![0usize; n];
    let mut acc = 0usize;
    for i in 0..n {
        row_ptr[i] = acc;
        cur[i] = acc;
        acc += row_counts[i] as usize;
    }
    row_ptr[n] = acc;

    // Pass 2: scatter `lo = min(ni, nj)` into row buckets `hi`.
    let mut row_cols = vec![0u32; acc];
    for old_j in 0..n {
        let mut k = col_ptr[old_j];
        let end = col_ptr[old_j + 1];
        if k < end && row_idx[k] == old_j {
            k += 1;
        }
        let nj = ord_inv_u32[old_j];
        for &old_i in &row_idx[k..end] {
            if old_i == old_j {
                continue;
            }
            let ni = ord_inv_u32[old_i];
            let (lo, hi) = if ni > nj { (nj, ni) } else { (ni, nj) };
            let hi_u = hi as usize;
            let dst = cur[hi_u];
            cur[hi_u] = dst + 1;
            row_cols[dst] = lo;
        }
    }

    // Davis's path-compressing elimination tree with early exit (`next == ku`).
    let mut parent = vec![-1isize; n];
    let mut ancestor = vec![u32::MAX; n];
    for k in 0..n {
        let ku = k as u32;
        let start = row_ptr[k];
        let end = row_ptr[k + 1];
        for &j in &row_cols[start..end] {
            let mut i = j;
            loop {
                let iu = i as usize;
                let next = ancestor[iu];
                if next == ku {
                    break;
                }
                ancestor[iu] = ku;
                if next == u32::MAX {
                    parent[iu] = k as isize;
                    break;
                }
                i = next;
            }
        }
    }

    parent
}

/// Inspect the matrix diagonal and off-diagonal edge count in O(nnz) for the A11 `Auto` cost model.
fn compute_diag_is_zero(mat: &SymCscMatrix) -> (Vec<bool>, usize, usize) {
    let n = mat.n;
    let mut diag_is_zero = vec![true; n];
    let mut nnz_edges = 0usize;
    for j in 0..n {
        for idx in mat.col_ptr[j]..mat.col_ptr[j + 1] {
            let r = mat.row_idx[idx];
            if r == j {
                if mat.values[idx] != 0.0 {
                    diag_is_zero[j] = false;
                }
            } else {
                nnz_edges += 1;
            }
        }
    }
    let diag_zero = diag_is_zero.iter().filter(|&&z| z).count();
    (diag_is_zero, diag_zero, nnz_edges)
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
/// 2. Direct permuted elimination tree (`fast_build_etree_permuted`, skipping first `permute_lower`)
///    and postordering (`etree::postorder_etree`).
/// 3. Compose combined permutation `final_perm[k] = ord_perm[post[k]]` and relabel `post_parent`
///    in O(n) (skipping second `build_etree`).
/// 4. Permute `mat` once into postordered lower CSC `(perm_col_ptr, perm_row_idx, perm_val_map)`.
/// 5. Compute exact column counts and amalgamated supernode tree (`opts.nemin`).
/// 6. Assemble frontal row patterns, O(1) `sn_rel_map`, `est_nnz_l`, `max_front_size`,
///    `subtree_flops`, top-down `cp_weight`, `pattern_hash`, and `nnz_lower`.
pub fn analyze(
    mat: &SymCscMatrix,
    opts: &SolverOptions,
) -> Result<assembly::SymbolicAnalysis, SolverError> {
    let t0 = Instant::now();
    let n = mat.n;

    if mat.col_ptr.len() != n + 1 {
        return Err(SolverError::InvalidMatrix(format!(
            "col_ptr len {} != n + 1 ({})",
            mat.col_ptr.len(),
            n + 1
        )));
    }

    if n == 0 {
        let mut sym = assembly::build_symbolic_analysis(
            0,
            Vec::new(),
            Vec::new(),
            vec![0],
            Vec::new(),
            vec![0],
            Vec::new(),
            Vec::new(),
        );
        sym.pattern_hash = mat.pattern_hash();
        sym.nnz_lower = mat.values.len();
        sym.symbolic_ms = t0.elapsed().as_secs_f64() * 1e3;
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
        let ord_parent = fast_build_etree_permuted(mat, &ord_inv_perm);
        let (post, inv_post) = etree::postorder_etree(&ord_parent);
        if post.len() != n {
            return Err(SolverError::InternalError(format!(
                "postorder_etree returned length {} for n={n}",
                post.len()
            )));
        }
        let mut final_perm = vec![0usize; n];
        let mut final_inv_perm = vec![0usize; n];
        let mut post_parent = vec![-1isize; n];
        for k in 0..n {
            let ord_u = post[k];
            let old = ord_perm[ord_u];
            final_perm[k] = old;
            final_inv_perm[old] = k;
            let p = ord_parent[ord_u];
            if p >= 0 {
                post_parent[k] = inv_post[p as usize] as isize;
            }
        }
        let (perm_col_ptr, perm_row_idx, perm_val_map) =
            mat.permute_lower(&final_perm, &final_inv_perm);
        let id_post: Vec<usize> = (0..n).collect();
        let col_counts =
            etree::column_counts(n, &perm_col_ptr, &perm_row_idx, &post_parent, &id_post);
        Ok(EvaluatedOrdering {
            final_perm,
            final_inv_perm,
            perm_col_ptr,
            perm_row_idx,
            perm_val_map,
            post_parent,
            col_counts,
        })
    };

    // 1-5. Cost-guided ordering selection (A11 Brent's-Law + early-zero-diag model):
    // For `Auto` with `n >= 8_000`: run fast AMD first, evaluate `est_fac_ms(AMD)` with the
    // early-zero-diagonal cascade multiplier; if `est_fac_ms(AMD) > 3.0 * est_nd_ovh` OR
    // `n >= 20_000 && avg_deg >= 12.0` (`sparsine` / high-degree fast-path), run parallel ND
    // and keep whichever ordering has strictly lower predicted `est_fac_ms`.
    let evaluated = if opts.ordering == crate::OrderingStrategy::Auto {
        let (amd_p, amd_ip) = crate::ordering::compute_ordering_with_threads(
            mat,
            crate::OrderingStrategy::Amd,
            opts.num_threads,
        );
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

            let try_nd = if n >= 8_000 {
                amd_est_ms > 3.0 * est_nd_ovh || (n >= 20_000 && avg_deg >= 12.0)
            } else {
                avg_deg >= 24.0 || amd_est_ms > 2.0 * est_nd_ovh
            };

            if try_nd {
                let (nd_p, nd_ip) = crate::ordering::compute_ordering_with_threads(
                    mat,
                    crate::OrderingStrategy::NestedDissection,
                    opts.num_threads,
                );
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
                    nd_res
                } else {
                    amd_res
                }
            } else {
                amd_res
            }
        } else {
            amd_res
        }
    } else {
        let (ord_perm, ord_inv_perm) =
            crate::ordering::compute_ordering_with_threads(mat, opts.ordering, opts.num_threads);
        eval_ordering(ord_perm, ord_inv_perm)?
    };

    let sn_tree =
        etree::build_supernodes(n, &evaluated.post_parent, &evaluated.col_counts, opts.nemin);

    // 6. Build front row structures, O(1) child-to-parent relative maps, FLOP/NNZ estimates,
    //    and top-down critical-path weights.
    let mut sym = assembly::build_symbolic_analysis(
        n,
        evaluated.final_perm,
        evaluated.final_inv_perm,
        sn_tree.sn_ptr,
        sn_tree.sn_parent,
        evaluated.perm_col_ptr,
        evaluated.perm_row_idx,
        evaluated.perm_val_map,
    );
    sym.pattern_hash = mat.pattern_hash();
    sym.nnz_lower = mat.values.len();
    sym.symbolic_ms = t0.elapsed().as_secs_f64() * 1e3;

    Ok(sym)
}
