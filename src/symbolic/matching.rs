//! Candidate matching-based ordering for coupled zero-diagonal constraints.
//!
//! Contract disjoint pairs, order the quotient and expand its supernodes.
//! This follows the symmetric matching strategy discussed by Hogg and Scott
//! (ACM TOMS 40, 2013). A greedy relative-weight matching is only a hint.
//! Every pivot still has to pass the usual numerical acceptance test.

use super::assembly;
use crate::ordering::{OrderingGraph, OrderingStrategy, invert_and_validate_perm};
use crate::{SolverError, SolverOptions, SymCscMatrix, SymbolicAnalysis};

pub(super) fn candidate(
    mat: &SymCscMatrix,
    opts: &SolverOptions,
    graph: &OrderingGraph,
    zero: &[bool],
    baseline_nnz: usize,
    baseline_front: usize,
) -> Result<Option<SymbolicAnalysis>, SolverError> {
    let n = mat.n;
    let ptr = &graph.col_ptr;
    // Bipartite saddle points usually gain less from contraction than
    // they lose to extra fill. Require direct constraint couplings.
    let mut coupled = 0;
    for j in 0..n {
        if zero[j] {
            for p in mat.col_ptr[j]..mat.col_ptr[j + 1] {
                let i = mat.row_idx[p];
                if i != j && zero[i] && mat.values[p] != 0.0 {
                    coupled += 1;
                }
            }
        }
        if coupled >= n / 2 {
            break;
        }
    }
    if coupled < n / 2 {
        return Ok(None);
    }

    let rows = graph.rows();
    let mut max = vec![0.0_f64; n];
    let mut degree = vec![0_usize; n];
    let mut weights = vec![0.0; rows.len()];
    let mut cursor = ptr[..n].to_vec();
    for j in 0..n {
        for p in mat.col_ptr[j]..mat.col_ptr[j + 1] {
            let i = mat.row_idx[p];
            let v = mat.values[p].abs();
            max[j] = max[j].max(v);
            if i != j {
                max[i] = max[i].max(v);
                // Same two scatters as expand_full_pattern. Zeros remain
                // structural edges but are never selected for matching.
                for r in [i, j] {
                    weights[cursor[r]] = v;
                    cursor[r] += 1;
                    degree[r] += usize::from(v > 0.0);
                }
            }
        }
    }
    let mut order: Vec<_> = (0..n).filter(|&j| zero[j]).collect();
    order.sort_by_key(|&j| degree[j]);
    let mut mate = vec![n; n];
    let mut pairs = 0;
    for j in order {
        if mate[j] != n {
            continue;
        }
        let mut best = 0.0;
        let mut pick = n;
        for p in ptr[j]..ptr[j + 1] {
            let i = rows[p];
            let v = weights[p];
            if mate[i] != n || v == 0.0 {
                continue;
            }
            let score = (v / max[j]) * (v / max[i]);
            if score > best {
                best = score;
                pick = i;
            }
        }
        if pick != n {
            mate[j] = pick;
            mate[pick] = j;
            pairs += 1;
        }
    }
    drop(weights);
    drop(cursor);
    // A small matching cannot cover enough of the uncertain pivots.
    if pairs < n * 2 / 5 {
        return Ok(None);
    }
    let mut id = vec![n; n];
    let mut groups = Vec::with_capacity(n - pairs);
    for j in 0..n {
        if id[j] != n {
            continue;
        }
        let i = mate[j];
        id[j] = groups.len();
        if i < n {
            id[i] = groups.len();
        }
        groups.push(if i < n && zero[j] { (i, j) } else { (j, i) });
    }
    let m = groups.len();
    let mut q = SymCscMatrix {
        n: m,
        col_ptr: Vec::with_capacity(m + 1),
        row_idx: Vec::with_capacity(mat.row_idx.len()),
        values: Vec::new(),
    };
    q.col_ptr.push(0);
    let mut seen = vec![m; m];
    for (g, &(u, v)) in groups.iter().enumerate() {
        let start = q.row_idx.len();
        q.row_idx.push(g);
        for x in [u, v] {
            if x == n {
                continue;
            }
            for &y in &rows[ptr[x]..ptr[x + 1]] {
                let h = id[y];
                if h > g && seen[h] != g {
                    seen[h] = g;
                    q.row_idx.push(h);
                }
            }
        }
        q.row_idx[start + 1..].sort_unstable();
        q.col_ptr.push(q.row_idx.len());
    }
    q.values.resize(q.row_idx.len(), 1.0);
    // In a bordered system, dissection keeps repeated subdomains apart.
    // Use an explicit method so that the quotient never recurses into Auto.
    let border = degree.iter().copied().max().unwrap_or(0) >= n / 4;
    let ordering = if border {
        OrderingStrategy::NestedDissection
    } else {
        OrderingStrategy::Amd
    };
    let qs = super::analyze(
        &q,
        &SolverOptions {
            ordering,
            ..opts.clone()
        },
    )?;
    let mut perm = Vec::with_capacity(n);
    let mut sn_ptr = Vec::with_capacity(qs.sn_ptr.len());
    sn_ptr.push(0);
    for block in qs.sn_ptr.windows(2) {
        for &g in &qs.perm[block[0]..block[1]] {
            let (u, v) = groups[g];
            perm.push(u);
            if v < n {
                perm.push(v);
            }
        }
        sn_ptr.push(perm.len());
    }
    let inv_perm = invert_and_validate_perm(n, &perm);
    let (cp, ri, map) = mat.permute_lower(&perm, &inv_perm);
    let sym = assembly::assemble(
        (&mat.col_ptr, &mat.row_idx),
        perm,
        inv_perm,
        sn_ptr,
        qs.data.sn_parent,
        cp,
        ri,
        map,
    );
    // Some extra symbolic fill is acceptable if it avoids a delayed-pivot
    // cascade. Bound both storage and the square front allocation.
    if sym.est_nnz_l > baseline_nnz.saturating_mul(5) / 2
        || sym.max_front_size > baseline_front.saturating_mul(2)
    {
        return Ok(None);
    }
    Ok(Some(sym))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        numeric::{multifrontal, solve},
        parallel::dag_pool::DagThreadPool,
    };

    #[test]
    fn pairs_stay_in_one_supernode_and_numerical_pivots_remain_checked() {
        let n = 160;
        let mut a = SymCscMatrix {
            n,
            col_ptr: vec![0],
            row_idx: vec![],
            values: vec![],
        };
        for i in 0..n {
            a.row_idx.push(i);
            a.values.push(if i % 4 == 3 { 0.5 } else { 0.0 });
            if i + 1 < n {
                a.row_idx.push(i + 1);
                a.values.push(if i % 2 == 0 { 2.0 } else { 0.02 });
            }
            a.col_ptr.push(a.row_idx.len());
        }
        let opts = SolverOptions {
            num_threads: 2,
            nemin: 1,
            ..Default::default()
        };
        let g = OrderingGraph::new(&a, false);
        let (zero, _, _) = crate::symbolic::compute_diag_is_zero(&a);
        let sym = candidate(&a, &opts, &g, &zero, n * 20, n).unwrap().unwrap();
        assert_eq!(sym.pattern_hash, a.pattern_hash());
        assert_eq!(sym.nnz_lower, a.values.len());
        for block in sym.sn_ptr.windows(2) {
            for &i in &sym.perm[block[0]..block[1]] {
                assert!((block[0]..block[1]).contains(&sym.inv_perm[i ^ 1]));
            }
        }
        let pool = DagThreadPool::new(2);
        for change in [false, true] {
            if change {
                for j in (0..n).step_by(2) {
                    a.values[a.col_ptr[j]] = 3.0;
                    a.values[a.col_ptr[j + 1]] = -3.0;
                }
            }
            let f = multifrontal::factor_multifrontal(&a, &sym, &opts, &pool).unwrap();
            assert_eq!(f.stats.inertia.negative, n / 2);
            assert_eq!(f.stats.inertia.positive, n / 2);
            if change {
                assert_eq!(f.stats.num_2x2_pivots, 0);
            }
            let mut x = vec![0.0; n];
            a.spmv(&vec![1.0; n], &mut x);
            solve::solve_in_place(&f, &sym, &mut x);
            assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-12));
        }
    }
}
