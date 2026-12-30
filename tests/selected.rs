use native_hsl::{
    NativeHslSolver, OrderingStrategy, PivotStrategy, SolverError, SolverOptions, SymCscMatrix,
};

fn matrix(n: usize, mut entry: impl FnMut(usize, usize) -> Option<f64>) -> SymCscMatrix {
    let mut mat = SymCscMatrix {
        n,
        col_ptr: vec![0],
        row_idx: Vec::new(),
        values: Vec::new(),
    };
    for j in 0..n {
        for i in j..n {
            if let Some(v) = entry(i, j) {
                mat.row_idx.push(i);
                mat.values.push(v);
            }
        }
        mat.col_ptr.push(mat.values.len());
    }
    mat
}

// Independent dense Gauss-Jordan reference with partial row pivoting.
fn oracle(a: &SymCscMatrix) -> Vec<Vec<f64>> {
    let n = a.n;
    let mut aug = vec![vec![0.0; 2 * n]; n];
    for j in 0..n {
        aug[j][j + n] = 1.0;
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            aug[i][j] = a.values[p];
            aug[j][i] = a.values[p];
        }
    }
    for j in 0..n {
        let pivot = (j..n)
            .max_by(|&i, &k| aug[i][j].abs().total_cmp(&aug[k][j].abs()))
            .unwrap();
        aug.swap(j, pivot);
        let d = aug[j][j];
        assert_ne!(d, 0.0);
        for x in &mut aug[j][j..] {
            *x /= d;
        }
        let row = aug[j].clone();
        for (i, dst) in aug.iter_mut().enumerate() {
            if i == j {
                continue;
            }
            let scale = dst[j];
            for k in j..2 * n {
                dst[k] -= scale * row[k];
            }
        }
    }
    aug.into_iter().map(|row| row[n..].to_vec()).collect()
}

fn check(s: &mut NativeHslSolver, a: &SymCscMatrix, exact: &[Vec<f64>]) {
    let n = a.n;
    let rhs: Vec<_> = (0..n).map(|i| (i % 7) as f64).collect();
    let before = s.solve(&rhs).unwrap();
    let diag = s.inv_diag().unwrap();
    let z = s.selected_inv().unwrap();
    assert_eq!(s.solve(&rhs).unwrap(), before);
    assert_eq!(diag.len(), n);
    assert_eq!(z.n, n);
    assert_eq!(z.values.len(), s.stats().unwrap().nnz_l);
    assert_eq!(z.row_idx.len(), z.values.len());
    assert_eq!(z.col_ptr.len(), n + 1);
    assert_eq!(z.col_ptr[0], 0);
    assert_eq!(z.col_ptr[n], z.values.len());
    let mut max_err = 0.0f64;
    let mut diag_norm = 0.0f64;
    for j in 0..n {
        let range = z.col_ptr[j]..z.col_ptr[j + 1];
        let rows = &z.row_idx[range.clone()];
        assert_eq!(rows[0], j);
        assert!(rows.windows(2).all(|w| w[0] < w[1]));
        for &r in &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]] {
            assert!(rows.binary_search(&r).is_ok(), "missing ({r},{j})");
        }
        assert_eq!(diag[j], z.values[range.start]);
        diag_norm = diag_norm.hypot(diag[j] - exact[j][j]);
        for p in range {
            let i = z.row_idx[p];
            let err = (z.values[p] - exact[i][j]).abs();
            assert!(
                err < 1e-12,
                "({i},{j}) expected {} got {} error {err:e}",
                exact[i][j],
                z.values[p]
            );
            max_err = max_err.max(err);
        }
    }
    eprintln!(
        "n={n} two={} delayed={} diag_l2={diag_norm:e} selected_max={max_err:e}",
        s.stats().unwrap().num_2x2_pivots,
        s.stats().unwrap().num_delayed_pivots
    );
    assert!(diag_norm < 1e-12);
}

fn solver(
    ordering: OrderingStrategy,
    pivot_strategy: PivotStrategy,
    scaling: bool,
    threads: usize,
) -> NativeHslSolver {
    NativeHslSolver::new(SolverOptions {
        ordering,
        pivot_strategy,
        num_threads: threads,
        scaling,
        nemin: 1,
        ..Default::default()
    })
}

#[test]
fn indefinite_sparse_delays_and_replacement() {
    // Dual variables first, matched to a diagonally dominant primal block.
    let n = 60;
    let mut a = matrix(n, |i, j| {
        if i == j {
            Some(if i < 20 {
                0.0
            } else {
                1.0 + (i % 7) as f64 / 4.0
            })
        } else if j < 20 && i == j + 20 {
            Some(2.0)
        } else if i > 20 && (i - j == 1 || (19 * i + j * 7) % 29 == 0) {
            Some(0.1)
        } else {
            None
        }
    });
    let exact = oracle(&a);
    for order in [
        OrderingStrategy::Natural,
        OrderingStrategy::Amd,
        OrderingStrategy::Amf,
        OrderingStrategy::NestedDissection,
    ] {
        for pivot in [
            PivotStrategy::BunchKaufman,
            PivotStrategy::Rook,
            PivotStrategy::Aptp,
        ] {
            for scaling in [false, true] {
                let mut s = solver(order, pivot, scaling, 1);
                let stats = s.factor(&a).unwrap();
                assert_eq!(stats.inertia.negative, 20);
                if order == OrderingStrategy::Natural {
                    assert!(stats.num_delayed_pivots > 0);
                }
                check(&mut s, &a, &exact);
            }
        }
    }
    let mut s = solver(OrderingStrategy::Natural, PivotStrategy::Aptp, true, 1);
    s.factor(&a).unwrap();
    for j in 0..20 {
        a.values[a.col_ptr[j]] = -1.0;
    }
    assert_eq!(s.refactor_values(&a.values).unwrap().num_delayed_pivots, 0);
    check(&mut s, &a, &oracle(&a));
    assert!(s.refactor_values(&[1.0]).is_err());
    assert!(s.selected_inv().is_err());
    assert!(s.inv_diag().is_err());
}

#[test]
fn dense_pair_across_panel_boundary() {
    // Odd dimension puts a 2x2 block across each nominal 64-column split.
    let n = 137;
    let a = matrix(n, |i, j| {
        Some(if i == j && i < n - 1 {
            0.0
        } else if i == j {
            2.0
        } else if i == j + 1 && j % 2 == 0 {
            3.0
        } else {
            ((i * 137 + j * 59) % 19) as f64 * 1e-4 - 0.001
        })
    });
    let mut s = solver(OrderingStrategy::Natural, PivotStrategy::Aptp, false, 2);
    let st = s.factor(&a).unwrap();
    assert!(st.num_2x2_pivots >= 60);
    assert_eq!(st.max_front_size, n);
    check(&mut s, &a, &oracle(&a));
}

#[test]
fn compact_chain_and_extreme_blocks() {
    let mut s = solver(OrderingStrategy::Natural, PivotStrategy::Aptp, false, 1);
    for v in [1.0, 1e160, 1e-160] {
        let a = matrix(2, |i, j| (i != j).then_some(v));
        s.factor(&a).unwrap();
        let z = s.selected_inv().unwrap();
        assert_eq!(z.row_idx, [0, 1, 1]);
        assert_eq!(z.values, [0.0, 1.0 / v, 0.0]);
        assert_eq!(s.inv_diag().unwrap(), [0.0, 0.0]);
    }
    let a = matrix(1200, |i, j| {
        (i == j + 1).then_some(if j % 2 == 0 { 2.0 } else { 0.25 })
    });
    s.factor(&a).unwrap();
    assert!(s.numeric().unwrap().compact.is_some());
    let z = s.selected_inv().unwrap();
    assert!(s.inv_diag().unwrap().iter().all(|&x| x == 0.0));
    for j in (0..a.n).step_by(2) {
        assert_eq!(z.row_idx[z.col_ptr[j] + 1], j + 1);
        assert_eq!(z.values[z.col_ptr[j] + 1], 0.5);
    }
}

#[test]
fn mostly_narrow_arena_retests_changed_delays_and_dense_separator() {
    // Each small saddle block has an independent reference inverse.
    // The final dense SPD block puts the largest front over the stack
    // limit, so only a one-thread factor uses the compact arena.
    const SMALL: usize = 16;
    const SPLIT: usize = 64 * SMALL;
    const N: usize = SPLIT + 41;
    let entry = |i: usize, j: usize| match (i, j) {
        (i, j) if i == j => Some(if j < 8 { 0. } else { 3. }),
        (i, j) if j < 8 && i == j + 8 => Some(2.),
        (i, j) if j >= 8 && i == j + 1 => Some(0.125),
        _ => None,
    };
    let mut a = matrix(N, |i, j| {
        if j >= SPLIT {
            Some(if i == j { 3.125 } else { 0.125 })
        } else if i / SMALL == j / SMALL {
            entry(i % SMALL, j % SMALL)
        } else {
            None
        }
    });
    let mut serial = solver(OrderingStrategy::Natural, PivotStrategy::Aptp, false, 1);
    let mut parallel = solver(OrderingStrategy::Natural, PivotStrategy::Aptp, false, 2);
    let mut delays = Vec::new();
    for (t, mask) in [0_u8, 0b01010101, 0b10101010, 255, 0, 0]
        .into_iter()
        .enumerate()
    {
        let mut block = matrix(SMALL, entry);
        for j in 0..SPLIT {
            if j % SMALL < 8 {
                let v = if mask & (1 << (j % SMALL)) == 0 {
                    0.
                } else {
                    -2.
                };
                a.values[a.col_ptr[j]] = v;
                block.values[block.col_ptr[j % SMALL]] = v;
            }
        }
        let exact = oracle(&block);
        for (s, compact) in [(&mut serial, true), (&mut parallel, false)] {
            let stats = if t == 0 {
                s.factor(&a)
            } else {
                s.refactor_values(&a.values)
            }
            .unwrap();
            assert_eq!(stats.inertia.negative, SPLIT / 2);
            assert_eq!(stats.inertia.zero, 0);
            if compact {
                delays.push(stats.num_delayed_pivots);
            }
            assert_eq!(s.numeric().unwrap().compact.is_some(), compact);
            let z = s.selected_inv().unwrap();
            let d = s.inv_diag().unwrap();
            for j in 0..N {
                assert_eq!(d[j], z.values[z.col_ptr[j]]);
                for p in z.col_ptr[j]..z.col_ptr[j + 1] {
                    let i = z.row_idx[p];
                    let goal = if j >= SPLIT {
                        (if i == j { 1. / 3. } else { 0. }) - 1. / (3. * (24. + 41.))
                    } else if i / SMALL == j / SMALL {
                        exact[i % SMALL][j % SMALL]
                    } else {
                        0.
                    };
                    assert!(
                        (z.values[p] - goal).abs() < 1e-12,
                        "step {t} ({i},{j}) compact={compact} expected {goal} got {}",
                        z.values[p]
                    );
                }
            }
        }
        let nrhs = [1, 5, 17][t % 3];
        let x: Vec<_> = (0..N * nrhs)
            .map(|p| ((p * 17 % 103) as f64 - 28.) / 43.)
            .collect();
        let mut b = vec![0.; N * nrhs];
        for (src, dst) in x.chunks_exact(N).zip(b.chunks_exact_mut(N)) {
            a.spmv(src, dst);
        }
        let mut compact = b.clone();
        let mut wide = b.clone();
        for (s, out) in [(&serial, &mut compact), (&parallel, &mut wide)] {
            let f = s.numeric().unwrap();
            let sym = s.symbolic().unwrap();
            native_hsl::numeric::solve::solve_batch_in_place(f, sym, out, nrhs);
            assert!(out.iter().zip(&x).all(|(v, u)| (v - u).abs() < 1e-12));
        }
        // Use the sequential numeric API for both, before refinement.
        // Storage width must not change the order of subtraction.
        assert!(
            compact == wide,
            "substitution order changed at step {t}, nrhs {nrhs}"
        );
    }
    assert!(delays[0] > 0);
    assert_eq!(delays[3], 0);
    assert_eq!(delays[0], delays[4]);
}

#[test]
fn parallel_branches_and_sparse_identity() {
    let a = matrix(2048, |i, j| {
        if i == j {
            Some(if j % 3 == 0 { -5.0 } else { 5.0 })
        } else if matches!(i - j, 1 | 17 | 63 | 64) {
            Some(0.2)
        } else {
            None
        }
    });
    let mut single = solver(OrderingStrategy::Amd, PivotStrategy::Aptp, true, 1);
    let mut parallel = solver(OrderingStrategy::Amd, PivotStrategy::Aptp, true, 2);
    single.factor(&a).unwrap();
    parallel.factor(&a).unwrap();
    let sym = parallel.symbolic().unwrap();
    assert!(sym.subtree_flops.iter().copied().fold(0.0, f64::max) > 2.0e6);
    let z = parallel.selected_inv().unwrap();
    let diag = single.inv_diag().unwrap();
    let mut product = vec![0.0; a.n];
    for j in 0..a.n {
        let rows = &z.row_idx[z.col_ptr[j]..z.col_ptr[j + 1]];
        assert!((z.values[z.col_ptr[j]] - diag[j]).abs() < 1e-12);
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let v = a.values[p] * z.values[z.col_ptr[j] + rows.binary_search(&i).unwrap()];
            product[j] += v;
            if i != j {
                product[i] += v;
            }
        }
    }
    assert!(product.into_iter().all(|x| (x - 1.0).abs() < 1e-12));
}

#[test]
fn empty_singular_and_regularized() {
    let mut s = solver(OrderingStrategy::Amd, PivotStrategy::Aptp, true, 1);
    assert_eq!(s.zero_pivot_indices(), None);
    assert!(s.inv_diag().is_err());
    let empty = matrix(0, |_, _| None);
    s.factor(&empty).unwrap();
    assert!(s.zero_pivot_indices().unwrap().is_empty());
    assert_eq!(s.selected_inv().unwrap().col_ptr, [0]);
    assert!(s.inv_diag().unwrap().is_empty());
    let a = matrix(2, |i, j| (i == j).then_some(j as f64));
    s.factor(&a).unwrap();
    assert_eq!(s.zero_pivot_indices().unwrap(), [0]);
    assert!(matches!(
        s.inv_diag(),
        Err(SolverError::SingularMatrix { .. })
    ));
    assert!(matches!(
        s.selected_inv(),
        Err(SolverError::SingularMatrix { .. })
    ));
    let mut s = NativeHslSolver::new(SolverOptions {
        static_reg: 1e-4,
        num_threads: 1,
        ..Default::default()
    });
    assert!(s.factor(&a).unwrap().num_static_reg > 0);
    assert!(s.inv_diag().is_err());
    assert!(matches!(
        s.selected_inv(),
        Err(SolverError::NumericFailure(_))
    ));
    let b = matrix(2, |i, j| (i == j).then_some(-2.0));
    assert_eq!(s.factor(&b).unwrap().num_static_reg, 0);
    check(&mut s, &b, &oracle(&b));
}

#[test]
fn disjoint_dense_blocks_upgrade_mixed_factors() {
    // Enough stored entries to enable mixed precision, with a known inverse
    // on every column. Keep zeros in the structural dense blocks.
    let width = 256;
    let n = 16 * width;
    let a = matrix(n, |i, j| {
        (i / width == j / width).then_some(if i == j {
            if j % 2 == 0 { 3.1 } else { -1.7 }
        } else {
            0.0
        })
    });
    let mut s = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Natural,
        precision_mode: native_hsl::PrecisionMode::MixedFp32Auto,
        num_threads: 2,
        ..Default::default()
    });
    s.factor(&a).unwrap();
    assert!(s.numeric().is_none());
    let diag = s.inv_diag().unwrap();
    assert!(s.numeric().is_some());
    assert_eq!(
        s.symbolic()
            .unwrap()
            .sn_parent
            .iter()
            .filter(|&&p| p < 0)
            .count(),
        16
    );
    for (j, d) in diag.iter().enumerate() {
        assert!((d - a.values[a.col_ptr[j]].recip()).abs() < 1e-14);
    }
    s.refactor_values(&a.values).unwrap();
    assert!(s.numeric().is_none());
    let z = s.selected_inv().unwrap();
    assert!(s.numeric().is_some());
    assert_eq!(z.col_ptr, a.col_ptr);
    assert_eq!(z.row_idx, a.row_idx);
    for (j, &d) in diag.iter().enumerate() {
        let start = z.col_ptr[j];
        assert_eq!(z.values[start], d);
        assert!(
            z.values[start + 1..z.col_ptr[j + 1]]
                .iter()
                .all(|&x| x == 0.0)
        );
    }
}

#[test]
fn shared_batch_solve_matches_dense_inverse_and_rejects_bad_columns() {
    let a = matrix(83, |i, j| {
        if i == j {
            Some(if i % 2 == 0 { -4.0 } else { 4.0 })
        } else if (i + j * 3) % 11 == 0 || i == j + 1 {
            Some(0.125)
        } else {
            None
        }
    });
    let mut s = solver(OrderingStrategy::Amd, PivotStrategy::Aptp, true, 2);
    s.factor(&a).unwrap();
    let mut ws = native_hsl::SolveWorkspace::new();
    let exact = oracle(&a);
    for cols in [0, 1, 2, 7, 17, 31] {
        let mut b = vec![0.0; cols * a.n];
        for j in 0..cols {
            b[j * a.n + j] = 1.0;
        }
        let mut x = vec![0.0; b.len()];
        s.solve_batch_with_workspace(&b, &mut x, cols, &mut ws)
            .unwrap();
        for (j, col) in x.chunks_exact(a.n).enumerate() {
            for (i, &v) in col.iter().enumerate() {
                assert!((v - exact[i][j]).abs() < 1e-12);
            }
        }
        if cols != 0 {
            *b.last_mut().unwrap() = f64::NAN;
            assert!(matches!(
                s.solve_batch_with_workspace(&b, &mut x, cols, &mut ws),
                Err(SolverError::NonFiniteInput(_))
            ));
        }
    }
    let singular = matrix(2, |i, j| (i == j).then_some(j as f64));
    s.factor(&singular).unwrap();
    let mut x = [0.0; 4];
    assert!(matches!(
        s.solve_batch_with_workspace(&[0.0, 1.0, 1.0, 1.0], &mut x, 2, &mut ws),
        Err(SolverError::SingularMatrix { .. })
    ));
    // The pivot is well scaled but the solution is outside FP64.
    let tiny = matrix(1, |_, _| Some(0.25));
    assert_eq!(s.factor(&tiny).unwrap().num_zero_pivots, 0);
    let result = s.solve(&[f64::MAX]);
    assert!(
        matches!(&result, Err(SolverError::NumericFailure(_))),
        "{result:?} {:?}",
        s.stats()
    );
    assert!(matches!(
        s.solve_immutable(&[f64::MAX]),
        Err(SolverError::NumericFailure(_))
    ));
    assert!(matches!(
        s.solve_batch(&mut [f64::MAX, 0.0], 2),
        Err(SolverError::NumericFailure(_))
    ));
}

#[test]
fn underflow_is_an_error_for_nonzero_batch_columns() {
    let a = matrix(1, |_, _| Some(1e308));
    let mut s = solver(OrderingStrategy::Natural, PivotStrategy::Aptp, false, 1);
    s.factor(&a).unwrap();
    s.solve_batch(&mut [0.0, 1.0], 2).unwrap();
    assert!(matches!(
        s.solve_batch(&mut [0.0, 1e-308], 2),
        Err(SolverError::NumericFailure(_))
    ));
}

#[test]
fn cancelling_multiplier_paths_do_not_force_stricter_pivoting() {
    // L is block bidiagonal with B = [[4,-4],[4,-4]] below the identity
    // and D consists of exchange matrices. A single path grows as 4^k
    // but B^2 = 0, so L^-1 is bidiagonal too. All arithmetic is exact.
    let a = matrix(600, |i, j| match i / 2 - j / 2 {
        0 => Some(if j < 2 { 0.0 } else { -32.0 } + f64::from(i != j)),
        1 => Some(if j % 2 == 0 { -4.0 } else { 4.0 }),
        _ => None,
    });
    let mut s = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Natural,
        pivot_threshold: 1e-8,
        scaling: false,
        num_threads: 1,
        ..Default::default()
    });
    let st = s.factor(&a).unwrap();
    assert_eq!(st.inertia.zero, 0);
    assert_eq!(st.num_2x2_pivots, a.n / 2);
    assert_eq!(st.num_delayed_pivots, 0);
    assert!(s.numeric().unwrap().compact.is_some());
    let diag = s.inv_diag().unwrap();
    assert!(diag[..a.n - 2].iter().all(|&x| x == 32.0));
    assert_eq!(&diag[a.n - 2..], &[0.0, 0.0]);
}

#[test]
fn rejected_pivots_follow_original_rows_across_factor_layouts() {
    // Two empty diagonals coexist with an exchange pivot. The pair's
    // diagonal entries are zero but the pair is nonsingular.
    for n in [12, 400] {
        let empty = [3, n - 2];
        let a = matrix(n, |i, j| {
            if empty.contains(&i) || empty.contains(&j) {
                return (i == j).then_some(0.);
            }
            if j < 2 {
                return (i == 1 && j == 0).then_some(3.);
            }
            if i == j {
                Some(n as f64)
            } else if n > 12 || i == j + 1 {
                Some(1.)
            } else {
                None
            }
        });
        let mut s = solver(OrderingStrategy::Amd, PivotStrategy::Aptp, true, 1);
        let stats = s.factor(&a).unwrap();
        assert_eq!(stats.num_zero_pivots, 2);
        assert_eq!(stats.num_2x2_pivots, 1);
        let mut rows = s.zero_pivot_indices().unwrap();
        rows.sort_unstable();
        assert_eq!(rows, empty);
        let mut values = a.values.clone();
        for j in empty {
            values[a.col_ptr[j]] = 1.;
        }
        s.refactor_values(&values).unwrap();
        assert!(s.zero_pivot_indices().unwrap().is_empty());
    }
}

#[test]
fn consistent_singular_mixed_constraint_chain() {
    // Two unconstrained modes. Accepting weak pairs throughout this
    // chain creates products of multipliers larger than f64::MAX.
    let m = 1000;
    let a = matrix(3 * m + 2, |i, j| {
        if j < m + 2 && i >= 2 * m + 2 && (i - 2 * m - 2..=i - 2 * m).contains(&j) {
            Some(if j == i - 2 * m - 1 {
                0.666666667
            } else {
                0.166666667
            })
        } else if (m + 2..2 * m + 2).contains(&j) && i == j {
            Some(4.0)
        } else if (m + 2..2 * m + 2).contains(&j) && i == j + m {
            Some(-1.0)
        } else {
            None
        }
    });
    let mut s = NativeHslSolver::new(SolverOptions {
        num_threads: 2,
        ..Default::default()
    });
    let st = s.factor(&a).unwrap();
    assert_eq!(st.inertia.zero, 2);
    let x = (0..a.n).map(|i| (i as f64).sin()).collect::<Vec<_>>();
    let mut rhs = vec![0.0; a.n];
    a.spmv(&x, &mut rhs);
    let y = s.solve(&rhs).unwrap();
    assert!(y.iter().all(|v| v.is_finite()));
    let mut check = vec![0.0; a.n];
    a.spmv(&y, &mut check);
    assert!(check.iter().zip(rhs).all(|(x, b)| (x - b).abs() < 1e-12));
    assert!(matches!(
        s.inv_diag(),
        Err(SolverError::SingularMatrix { zero_pivots: 2 })
    ));
}

#[test]
fn delayed_pairs_cross_nested_fronts() {
    let side = 8;
    let n = 2 * side * side;
    let a = matrix(n, |i, j| {
        let v = j / 2;
        if i == j {
            Some(if j % 2 == 0 { 0.003 } else { -0.005 })
        } else if j % 2 == 0 && i == j + 1 {
            Some(1. + 0.01 * (v % 7) as f64)
        } else if v % side + 1 < side && i == j + 2 {
            Some(0.06)
        } else if i == j + 2 * side {
            Some(-0.08)
        } else {
            None
        }
    });
    let exact = oracle(&a);
    for num_threads in [1, 2] {
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads,
            pivot_threshold: 0.25,
            nemin: 4,
            max_ir_steps: 0,
            ..Default::default()
        });
        let stats = s.factor(&a).unwrap();
        assert_eq!(stats.num_2x2_pivots, n / 2);
        assert!(stats.num_delayed_pivots > 0);
        check(&mut s, &a, &exact);
        let b = SymCscMatrix::from_lower_csc(
            n,
            a.col_ptr.clone(),
            a.row_idx.clone(),
            a.values.iter().map(|x| -1.25 * x).collect(),
        )
        .unwrap();
        s.refactor_values(&b.values).unwrap();
        check(&mut s, &b, &oracle(&b));
    }
}

#[test]
fn singular_fan_in_is_rejected_before_selected_inversion() {
    // Leaf contribution is exactly 1/7. In the 2x2 case only the
    // off-diagonal entry between the two hubs is updated.
    for (width, leaves) in [(1usize, 3584usize), (2, 448)] {
        for wide in [false, true] {
            let h = leaves * width;
            // A separate dense block exercises the non-compact factor path.
            let n = h + width + if wide { 40 } else { 0 };
            let mut a = SymCscMatrix {
                n,
                col_ptr: vec![0],
                row_idx: vec![],
                values: vec![],
            };
            for j in 0..n {
                if j < h {
                    if j % width == 0 {
                        a.row_idx.push(j + width - 1);
                        a.values.push(7.);
                    }
                    a.row_idx.push(h + j % width);
                    a.values.push(1.);
                } else if j == h {
                    a.row_idx.push(h + width - 1);
                    a.values.push((leaves / 7) as f64);
                } else if j >= h + width {
                    for i in j..n {
                        a.row_idx.push(i);
                        a.values.push(if i == j { 100. } else { 1. });
                    }
                }
                a.col_ptr.push(a.values.len());
            }
            for scaling in [true, false] {
                let mut s = NativeHslSolver::new(SolverOptions {
                    scaling,
                    num_threads: 1,
                    nemin: 1,
                    ..Default::default()
                });
                let st = s.factor(&a).unwrap();
                assert_eq!(
                    st.inertia.zero, width,
                    "width={width}, wide={wide}, scaling={scaling}"
                );
                assert!(matches!(
                    s.inv_diag(),
                    Err(SolverError::SingularMatrix { .. })
                ));
                assert!(matches!(
                    s.selected_inv(),
                    Err(SolverError::SingularMatrix { .. })
                ));
                let mut vals = a.values.clone();
                vals[a.col_ptr[h]] *= 1.0 + 1e-10;
                assert_eq!(s.refactor_values(&vals).unwrap().inertia.zero, 0);
                assert!(s.inv_diag().unwrap().iter().all(|z| z.is_finite()));
            }
        }
    }
}

#[test]
fn disconnected_singular_blocks_keep_separate_nullity_bounds() {
    // The last diagonal is an explicit zero and carries no structural
    // deficiency. Its numerical zero cannot account for the two leaves
    // that share the same neighbor in the first component.
    for n in [4, 48] {
        let a = matrix(n, |i, j| match (i, j) {
            (0, 0) => Some(1.0),
            (1, 0) => Some(1.0),
            (2, 0) => Some(1.0 / 3.0),
            _ if i == j && i >= 3 => Some(if i + 1 == n { 0.0 } else { 2.0 }),
            _ => None,
        });
        for scaling in [false, true] {
            for static_reg in [0.0, 1e-12] {
                for small_pivot_tol in [0.0, 1e-15] {
                    let mut s = NativeHslSolver::new(SolverOptions {
                        num_threads: 1,
                        ordering: OrderingStrategy::Natural,
                        static_reg,
                        small_pivot_tol,
                        scaling,
                        ..Default::default()
                    });
                    for repeat in 0..2 {
                        let result = if repeat == 0 {
                            s.factor(&a)
                        } else {
                            s.refactor_values(&a.values)
                        };
                        // The numerical zero test can be disabled. Rejecting a
                        // contradictory factor is then a valid outcome.
                        if small_pivot_tol == 0.
                            && matches!(result, Err(SolverError::SingularMatrix { zero_pivots: 2 }))
                        {
                            break;
                        }
                        let st = result.unwrap();
                        assert_eq!(
                            st.inertia.zero + st.num_static_reg,
                            2,
                            "n={n} reg={static_reg} tol={small_pivot_tol}"
                        );
                        if static_reg == 0. {
                            assert_eq!(st.inertia.zero, 2);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn weighted_exchange_with_coupled_neighbors_keeps_the_original_system() {
    // The first three rows have only two neighbors. Both neighbors have
    // diagonals and touch the trailing SPD chain, so a temporary weighting
    // changes the Schur updates, the pivot blocks and the multipliers.
    for n in [8, 64] {
        let mut a = matrix(n, |i, j| match (i, j) {
            (3, 0) | (4, 1) => Some(1.0),
            (3, 2) | (4, 2) => Some(2.0),
            (3, 3) => Some(1.0),
            (4, 4) => Some(-2.0),
            (4, 3) => Some(0.5),
            (5, 3) | (6, 4) => Some(1.0),
            _ if i == j && i >= 5 => Some(4.0),
            _ if i == j + 1 && j >= 5 => Some(-1.0),
            _ => None,
        });
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            max_ir_steps: 0,
            ordering: OrderingStrategy::Natural,
            nemin: 2,
            ..Default::default()
        });
        for rep in 0..3 {
            let stats = if rep == 0 {
                s.factor(&a)
            } else {
                for v in &mut a.values {
                    *v *= 0.5;
                }
                s.refactor_values(&a.values)
            }
            .unwrap();
            assert_eq!((stats.inertia.negative, stats.inertia.zero), (2, 1));
            assert_eq!(s.numeric().unwrap().compact.is_some(), n == 64);
            let mut rhs = Vec::new();
            for mag in [1e-300, 1., 1e305] {
                let x: Vec<_> = (0..n).map(|i| mag * ((i % 5) as f64 - 2.)).collect();
                let mut b = vec![0.; n];
                a.spmv(&x, &mut b);
                rhs.extend_from_slice(&b);
            }
            let mut solved = rhs.clone();
            s.solve_batch(&mut solved, 3).unwrap();
            for (b, x) in rhs.chunks_exact(n).zip(solved.chunks_exact(n)) {
                let mut ax = vec![0.; n];
                a.spmv(x, &mut ax);
                let peak = b.iter().map(|v| v.abs()).fold(0., f64::max);
                for (u, v) in ax.iter().zip(b) {
                    assert!((u - v).abs() / peak < 1e-13, "n={n} rep={rep} {u} vs {v}");
                }
            }
        }
    }
}

#[test]
fn structurally_singular_solve_preserves_finite_extreme_rhs() {
    let a = matrix(3, |i, j| (i == 2 && j < 2).then_some(1.));
    let tiny = f64::from_bits(1);
    for max_ir_steps in [0, 2] {
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            max_ir_steps,
            ..Default::default()
        });
        assert_eq!(s.factor(&a).unwrap().inertia.zero, 1);
        let mut batch = Vec::new();
        for b in [[1e307, 1e307, tiny], [tiny, tiny, 1e307], [0., 0., 1e-322]] {
            let x = s.solve(&b).unwrap();
            let mut y = [0.; 3];
            a.spmv(&x, &mut y);
            assert_eq!(y, b);
            batch.extend_from_slice(&b);
        }
        let rhs = batch.clone();
        s.solve_batch(&mut batch, 3).unwrap();
        for (x, b) in batch.chunks_exact(3).zip(rhs.chunks_exact(3)) {
            let mut y = [0.; 3];
            a.spmv(x, &mut y);
            assert_eq!(y, b);
        }
    }
}

#[test]
fn deep_sparse_chain_and_unrepresentable_inverse() {
    // L is unit bidiagonal with -1/4 below its diagonal. The explicit
    // zeros retain a banded tree with over 5000 consecutive parents.
    let n = 5601;
    let mut a = SymCscMatrix {
        n,
        col_ptr: vec![0],
        row_idx: vec![],
        values: vec![],
    };
    let d = |j: usize| if j % 2 == 0 { 1.0 } else { -2.0 };
    for j in 0..n - 1 {
        for i in j..(n - 1).min(j + 21) {
            a.row_idx.push(i);
            a.values.push(match i - j {
                0 => d(j) + if j == 0 { 0. } else { d(j - 1) / 16. },
                1 => -d(j) / 4.,
                _ => 0.,
            });
        }
        a.col_ptr.push(a.values.len());
    }
    a.row_idx.push(n - 1);
    a.values.push(4.);
    a.col_ptr.push(a.values.len());
    let mut s = solver(OrderingStrategy::Natural, PivotStrategy::Aptp, true, 2);
    s.factor(&a).unwrap();
    let sym = s.symbolic().unwrap();
    assert!(sym.num_supernodes() > 5000);
    assert!(sym.subtree_flops.iter().copied().fold(0., f64::max) > 2e6);
    let z = s.inv_diag().unwrap();
    let mut exact = 0.;
    for j in (0..n - 1).rev() {
        exact = 1. / d(j) + exact / 16.;
        assert!((z[j] - exact).abs() < 1e-12);
    }
    assert_eq!(z[n - 1], 0.25);
    *a.values.last_mut().unwrap() = 1e-310;
    assert_eq!(s.refactor_values(&a.values).unwrap().inertia.zero, 0);
    assert!(matches!(s.inv_diag(), Err(SolverError::NumericFailure(_))));
    assert!(matches!(
        s.selected_inv(),
        Err(SolverError::NumericFailure(_))
    ));
    *a.values.last_mut().unwrap() = 2.;
    s.refactor_values(&a.values).unwrap();
    assert!((s.inv_diag().unwrap()[n - 1] - 0.5).abs() < 1e-15);
}

#[test]
fn plans_are_bound_to_the_analyzed_tree() {
    use native_hsl::numeric::solve::{SolvePlan, solve_in_place};
    let a = matrix(64, |i, j| {
        if i == j {
            Some(4.)
        } else if i - j == 1 {
            Some(0.5)
        } else {
            None
        }
    });
    let mut s = solver(OrderingStrategy::Natural, PivotStrategy::Aptp, true, 2);
    s.factor(&a).unwrap();
    let sym = s.symbolic().unwrap().clone();
    let mut plan = SolvePlan::build(s.numeric().unwrap(), &sym, 2);
    s.refactor_values(&a.values).unwrap();
    assert!(plan.rebind_undelayed(s.numeric().unwrap()));
    s.analyze(&a).unwrap();
    s.factor(&a).unwrap();
    let new_factor = s.numeric().unwrap().clone();
    assert!(!plan.rebind_undelayed(&new_factor));
    assert!(std::panic::catch_unwind(|| solve_in_place(&new_factor, &sym, &mut [1.; 64])).is_err());
    let mut rhs = [1.; 64];
    solve_in_place(&new_factor, s.symbolic().unwrap(), &mut rhs);
    let mut b = [0.; 64];
    a.spmv(&rhs, &mut b);
    assert!(b.iter().all(|&x| (x - 1.).abs() < 1e-14));
}

#[test]
fn parallel_batch_reuses_subtree_buffers_with_external_rows() {
    // All dense leaves update a common hub. Alternate tiny, BLAS-3 and
    // tail batches across a refactor, keeping the tree plan active.
    use native_hsl::numeric::solve::SolvePlan;
    let width = 160;
    let h = 12 * width;
    let n = h + 1;
    let mut a = matrix(n, |i, j| {
        if i == j {
            Some(if i == h { -20. } else { 5. })
        } else if i == h {
            Some(0.01)
        } else if i / width == j / width {
            Some(-0.02)
        } else {
            None
        }
    });
    let mut s = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Natural,
        nemin: 1,
        num_threads: 2,
        max_ir_steps: 0,
        ..Default::default()
    });
    s.factor(&a).unwrap();
    let plan = SolvePlan::build(s.numeric().unwrap(), s.symbolic().unwrap(), 2);
    let (active, groups, trunk) = plan.summary();
    assert!(
        active && groups >= 2 && trunk > 0,
        "{active} {groups} {trunk}"
    );
    for nrhs in [2, 17, 5, 17] {
        a.values[0] += 0.125;
        s.refactor_values(&a.values).unwrap();
        let mut b: Vec<_> = (0..n * nrhs)
            .map(|k| ((k * 31) % 257) as f64 / 256.)
            .collect();
        let rhs = b.clone();
        s.solve_batch(&mut b, nrhs).unwrap();
        let mut ax = vec![0.; n];
        for (x, r) in b.chunks_exact(n).zip(rhs.chunks_exact(n)) {
            a.spmv(x, &mut ax);
            assert!(ax.iter().zip(r).all(|(&y, &v)| (y - v).abs() < 5e-14));
        }
    }
}

#[test]
fn inversion_rejects_rank_loss_beyond_a_high_fan_in_pivot() {
    // Leaf contributions leave -1/2 on p. Eliminating p increases the
    // diagonal at q by 1/2 and the last triangle subtracts 1/4 there.
    // These are exact cancellations with two different leaf scalings.
    for (width, leaves, leaf, link, hub) in [
        (1, 3584, 7., 1., 511.5),
        (1, 3584, 0.875, 1. / 64., 0.5),
        (2, 448, 0.875, 1. / 16., 1.5),
    ] {
        let p = width * leaves;
        let q = p + width;
        let n = q + 4;
        let mut a = matrix(n, |i, j| {
            if j < p {
                if j % width == 0 && i == j + width - 1 {
                    Some(leaf)
                } else if i == p + j % width {
                    Some(link)
                } else {
                    None
                }
            } else if j == p && i == q - 1 {
                Some(hub)
            } else if j < p + width {
                (i == q).then_some(0.5)
            } else if j == q && i == q {
                Some(0.25 - 0.5 * width as f64)
            } else {
                Some(if i == j { 2. } else { 0.5 })
            }
        });
        for scaling in [false, true] {
            for nemin in [1, 32] {
                let mut s = NativeHslSolver::new(SolverOptions {
                    ordering: OrderingStrategy::Natural,
                    num_threads: 1,
                    scaling,
                    nemin,
                    ..Default::default()
                });
                let j = a.col_ptr[q];
                let d = a.values[j];
                s.factor(&a).unwrap();
                let rejected = |e| {
                    matches!(
                        e,
                        SolverError::SingularMatrix { .. } | SolverError::NumericFailure(_)
                    )
                };
                assert!(
                    s.inv_diag().is_err_and(rejected),
                    "width={width} leaf={leaf} scaling={scaling} nemin={nemin}"
                );
                assert!(s.selected_inv().is_err_and(rejected));
                a.values[j] = d + 1e-10;
                s.refactor_values(&a.values).unwrap();
                let z = s.inv_diag().unwrap();
                assert!((z[q] * 1e-10 - 1.).abs() < 0.01, "{}", z[q]);
                a.values[j] = d;
            }
        }
    }
}

fn check_mirrored_rank_loss(eta: f64) {
    // Replace every scalar with an off-diagonal 2x2 block. Thus the
    // diagonal of the inverse cannot reveal near-singularity.
    let p = 3584;
    let q = p + 1;
    let n = 2 * (q + 4);
    let mut a = SymCscMatrix {
        n,
        col_ptr: vec![0],
        row_idx: vec![],
        values: vec![],
    };
    for c in 0..n {
        let j = c / 2;
        if j == q + 3 && eta != 0. {
            a.row_idx.push(c);
            a.values.push(if c % 2 == 0 { eta } else { -eta });
        }
        let mut push = |i: usize, v| {
            let r = 2 * i + (1 - c % 2);
            if r >= c {
                a.row_idx.push(r);
                a.values.push(v);
            }
        };
        if j < p {
            push(j, 7.);
            push(p, 1.);
        } else if j == p {
            push(p, 511.5);
            push(q, 0.5);
        } else {
            for i in j..n / 2 {
                push(
                    i,
                    if i != j {
                        0.5
                    } else if i == q {
                        -0.25
                    } else {
                        2.
                    },
                );
            }
        }
        a.col_ptr.push(a.values.len());
    }
    let mut s = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Natural,
        num_threads: 1,
        nemin: 1,
        scaling: false,
        ..Default::default()
    });
    s.factor(&a).unwrap();
    assert!(s.inv_diag().is_err());
    assert!(s.selected_inv().is_err());
    a.values[a.col_ptr[2 * q]] += 1e-10;
    s.refactor_values(&a.values).unwrap();
    let diag = s.inv_diag().unwrap();
    if eta == 0. {
        assert!(diag.iter().all(|d| d.abs() < 1e-12));
    } else {
        // The shifted Schur complement has (B^-1)[q,k] = -1/(6*shift)
        // and (B^-1)[k,k] = 5/9 + 1/(36*shift) for k = q+3.
        let shift = a.values[a.col_ptr[2 * q]] + 0.25;
        let beta = 5. / 9. + 1. / (36. * shift);
        let d = eta / ((6. * shift).powi(2) * (1. + (eta * beta).powi(2)));
        assert!((diag[2 * q] / d - 1.).abs() < 0.01);
        assert!((diag[2 * q + 1] / d + 1.).abs() < 0.01);
    }
    let z = s.selected_inv().unwrap();
    assert!((z.values[z.col_ptr[2 * q] + 1] * 1e-10 - 1.).abs() < 0.01);
}

#[test]
fn mirrored_rank_loss_with_zero_diagonal_is_caught() {
    check_mirrored_rank_loss(0.);
}

#[test]
fn mirrored_rank_loss_with_opposite_diagonal_signs_is_caught() {
    // A tiny pair of opposite signs turns the exact singularity into
    // an unresolved double root. The inverse diagonals have opposite signs.
    check_mirrored_rank_loss(1e-20);
}

#[test]
fn scaled_rhs_can_be_solved_even_when_the_inverse_does_not_fit() {
    for d in [f64::from_bits(1), 1e-310, 1e-300, -1e308, f64::MAX] {
        let a = matrix(2, |i, j| (i != j).then_some(d));
        let mut s = NativeHslSolver::new(SolverOptions {
            scaling: false,
            max_ir_steps: 0,
            num_threads: 1,
            ..Default::default()
        });
        let st = s.factor(&a).unwrap();
        assert_eq!(st.num_2x2_pivots, 1, "d={d:e}");
        assert_eq!(s.solve(&[d, -d]).unwrap(), [-1., 1.]);
        let mut batch = [d, -d, -d, d];
        s.solve_batch(&mut batch, 2).unwrap();
        assert_eq!(batch, [-1., 1., 1., -1.]);
        if d.recip().is_finite() {
            assert_eq!(s.selected_inv().unwrap().values, [0., d.recip(), 0.]);
        } else {
            assert!(matches!(
                s.selected_inv(),
                Err(SolverError::NumericFailure(_))
            ));
        }
    }
}

#[test]
fn matching_survives_schur_products_and_alternating_paths() {
    use native_hsl::{Complex64, ComplexCscMatrix, ComplexMatrixType::*, ComplexSolver};
    // For the even path, the first weak link can be squared in a
    // scalar Schur pivot. Longer paths compound several moderate ratios.
    // The odd-size fixture has a trusted diagonal and one weakly
    // regularized exchange. Fitting the regularization alone used to
    // suppress the trusted pivot. All reference systems are in W units.
    for n in [3, 4, 8, 64] {
        let w = matrix(n, |i, j| match (i, j) {
            (0, 0) => Some(1.),
            (2, 2) if n == 3 => Some(2_f64.powi(-170)),
            (2, 0) | (2, 1) if n == 3 => Some(1.),
            _ if n != 3 && i == j + 1 => Some(1.),
            _ => None,
        });
        let exact = oracle(&w);
        let opts = SolverOptions {
            num_threads: 1,
            ordering: OrderingStrategy::Natural,
            nemin: 6,
            max_ir_steps: 0,
            ..Default::default()
        };
        let mut real = NativeHslSolver::new(opts.clone());
        let mut complex =
            [Symmetric, Hermitian].map(|kind| ComplexSolver::new(kind, opts.clone()).unwrap());
        for (step, (gap, offset)) in [
            (0, 0),
            (if n == 64 { 6 } else { 25 }, 1),
            (0, 0),
            (if n == 64 { 4 } else { 26 }, 0),
        ]
        .into_iter()
        .enumerate()
        {
            let mut powers = vec![0; n];
            if n == 3 {
                if gap != 0 {
                    powers.copy_from_slice(&[-15, -15, 15]);
                }
            } else {
                for i in 1..n {
                    let weak = i % 2 == 1 && i + 1 < n;
                    powers[i] = -powers[i - 1] - if weak { gap } else { 0 };
                }
            }
            let d = powers
                .iter()
                .map(|&x| 2_f64.powi(x + offset))
                .collect::<Vec<_>>();
            let mut a = w.clone();
            let mut b = vec![0.; n];
            for j in 0..n {
                for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                    let i = a.row_idx[p];
                    a.values[p] *= d[i] * d[j];
                    b[i] += w.values[p] * d[i];
                    if i != j {
                        b[j] += w.values[p] * d[j];
                    }
                }
            }
            let st = if step == 0 {
                real.factor(&a)
            } else {
                real.refactor_values(&a.values)
            }
            .unwrap();
            assert_eq!(
                (st.inertia.positive, st.inertia.negative, st.inertia.zero),
                (n.div_ceil(2), n / 2, 0)
            );
            let x = real.solve(&b).unwrap();
            let z = real.selected_inv().unwrap();
            for j in 0..n {
                assert!((x[j] * d[j] - 1.).abs() < 1e-12);
                for p in z.col_ptr[j]..z.col_ptr[j + 1] {
                    let i = z.row_idx[p];
                    assert!((z.values[p] * d[i] * d[j] - exact[i][j]).abs() < 1e-12);
                }
            }
            let ac = ComplexCscMatrix::from_lower_csc(
                n,
                a.col_ptr,
                a.row_idx,
                a.values.into_iter().map(Complex64::from).collect(),
            )
            .unwrap();
            let bc = b
                .iter()
                .map(|&v| Complex64::new(v, -0.5 * v))
                .collect::<Vec<_>>();
            for solver in &mut complex {
                if step == 0 {
                    solver.factor(&ac).unwrap();
                } else {
                    solver.refactor_values(&ac.values).unwrap();
                }
                let x = solver.solve(&bc).unwrap();
                for i in 0..n {
                    assert!(
                        (x[i].re * d[i] - 1.).abs() < 1e-12 && (x[i].im * d[i] + 0.5).abs() < 1e-12
                    );
                }
            }
        }
    }
}

#[test]
fn disconnected_regular_rows_do_not_mask_a_scaled_saddle() {
    // Cross both the small and large KKT scaling paths. The ordinary
    // row-norm pass alone proposes a constant half-scale on each saddle.
    for (blocks, extra) in [(1, 10), (700, 0), (1, 2050)] {
        let n = 3 * blocks + extra;
        let mut a = SymCscMatrix {
            n,
            col_ptr: vec![0],
            row_idx: Vec::new(),
            values: Vec::new(),
        };
        let mut b = Vec::with_capacity(n);
        let d = [2_f64.powi(-299), 2_f64.powi(-299), 2_f64.powi(301)];
        for j in 0..n {
            if j >= 3 * blocks {
                let v = if j + 1 == n { 2_f64.powi(24) } else { 1. };
                a.row_idx.push(j);
                a.values.push(v);
                b.push(v);
            } else {
                let k = j % 3;
                if k < 2 {
                    a.row_idx.extend([j, j + 2 - k]);
                    a.values.extend([(k + 1) as f64 * d[k] * d[k], d[k] * d[2]]);
                }
                b.push([4., 7., 3.][k] * d[k]);
            }
            a.col_ptr.push(a.values.len());
        }
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            max_ir_steps: 0,
            ordering: OrderingStrategy::Natural,
            ..Default::default()
        });
        let info = s.factor(&a).unwrap();
        assert_eq!(
            (
                info.inertia.positive,
                info.inertia.negative,
                info.inertia.zero
            ),
            (n - blocks, blocks, 0)
        );
        let x = s.solve(&b).unwrap();
        let z = s.inv_diag().unwrap();
        for j in 0..3 * blocks {
            let k = j % 3;
            assert!((x[j] * d[k] - (k + 1) as f64).abs() < 1e-12);
            assert!((z[j] * d[k] * d[k] - [1. / 3., 1. / 3., -2. / 3.][k]).abs() < 1e-12);
        }
    }
}

#[test]
fn tiny_spokes_cannot_pull_an_exchange_pair_out_of_balance() {
    // One ordinary arrow with a genuine exchange at the last two rows.
    // Append a saddle with radically different units, optionally joined by
    // a tiny edge. Fitting every small coefficient can shift the exchange
    // by 300 bits and destroy its RHS on eliminating the earlier spokes.
    for (n, e) in [(7, 300), (52, 300), (7, 32), (52, 40), (14, 300), (14, 40)] {
        let t = 2_f64.powi(-e);
        let mut s = NativeHslSolver::new(SolverOptions {
            ordering: OrderingStrategy::Natural,
            max_ir_steps: 0,
            num_threads: 1,
            ..Default::default()
        });
        for joined in [false, true] {
            let w = matrix(n + 3, |i, j| match (i, j) {
                _ if j >= n => match (i - n, j - n) {
                    (0, 0) | (2, 0) | (2, 1) => Some(1.),
                    (1, 1) => Some(2.),
                    _ => None,
                },
                _ if i == n && j == 0 => Some(if joined { t } else { 0. }),
                _ if i >= n => None,
                // A 2 by 2 bipartite core has no degree-one vertex.
                // Tiny diagonals and an odd cycle remove exact bipartiteness.
                _ if n == 14 => match (i, j) {
                    _ if i == j && i < 10 => Some(1.),
                    _ if i == j => Some(if joined { 2_f64.powi(-300) } else { 0. }),
                    (10 | 11, 0..=9) => Some(t),
                    (11, 10) => Some(if joined { 2_f64.powi(-110) } else { 0. }),
                    (12, 10) | (13, 11) => Some(1.),
                    (12, 11) | (13, 10) => Some(0.5),
                    _ => None,
                },
                _ if i == j && (i < n - 2 || (n == 52 && i == n - 1)) => Some(1. + i as f64 / 500.),
                _ if i == j => Some(if joined { 2_f64.powi(-300) } else { 0. }),
                _ if i == n - 2 && j < n - 2 => Some(t * (j + 1) as f64 / n as f64),
                _ if i == n - 1 && j == n - 2 => Some(1.02),
                _ => None,
            });
            let expected = oracle(&w);
            let mut d = vec![1.; n + 3];
            d[n..].copy_from_slice(&[2_f64.powi(-200), 2_f64.powi(-200), 2_f64.powi(200)]);
            let mut a = w.clone();
            for j in 0..a.n {
                for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                    a.values[p] *= d[a.row_idx[p]] * d[j];
                }
            }
            if joined {
                s.refactor_values(&a.values).unwrap();
            } else {
                s.factor(&a).unwrap();
            }
            let b = (0..a.n)
                .map(|k| ((k % 7 + 1) as f64) * d[k])
                .collect::<Vec<_>>();
            let x = s.solve(&b).unwrap();
            let z = s.selected_inv().unwrap();
            for j in 0..a.n {
                let xj = expected[j]
                    .iter()
                    .enumerate()
                    .map(|(k, y)| y * ((k % 7 + 1) as f64))
                    .sum::<f64>();
                assert!(
                    (x[j] * d[j] - xj).abs() < 1e-12,
                    "{n} {joined} {j} scaled solution {}",
                    x[j] * d[j]
                );
                for p in z.col_ptr[j]..z.col_ptr[j + 1] {
                    let i = z.row_idx[p];
                    assert!((z.values[p] * d[i] * d[j] - expected[i][j]).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn forced_pairs_along_a_rescaled_path_preserve_the_inverse() {
    // The tiny diagonal has no structural role. Every other endpoint
    // starting at the bottom forces a 2x2 pivot in any full matching.
    // The last pair can hit the scale limit. Its lack of exponent
    // headroom must not affect the rest of the matrix.
    let n = 66;
    let mut solver = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Natural,
        max_ir_steps: 0,
        num_threads: 1,
        ..Default::default()
    });
    for (step, span) in [300, 60, 20, 0, 150].into_iter().enumerate() {
        let w = matrix(n, |i, j| match (i, j) {
            (0, 0) => Some(2_f64.powi(-40)),
            _ if i == j + 1 && j != n - 3 => Some(1. + (i % 3) as f64 / 100.),
            _ => None,
        });
        let d = (0..n)
            .map(|k| {
                2_f64.powi(if k >= n - 2 && step % 2 == 0 {
                    -500
                } else {
                    [span, 0, -span, 0][k % 4]
                })
            })
            .collect::<Vec<_>>();
        let mut a = w.clone();
        let wanted = (0..n).map(|k| (k % 7 + 1) as f64).collect::<Vec<_>>();
        let mut rhs = vec![0.; n];
        for j in 0..n {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                let v = a.values[p];
                a.values[p] *= d[i] * d[j];
                rhs[i] += v * wanted[j];
                if i != j {
                    rhs[j] += v * wanted[i];
                }
            }
        }
        for i in 0..n {
            rhs[i] *= d[i];
        }
        let info = if step == 0 {
            solver.factor(&a)
        } else {
            solver.refactor_values(&a.values)
        }
        .unwrap();
        assert_eq!(
            (info.inertia.negative, info.inertia.positive),
            (n / 2, n / 2)
        );
        let x = solver.solve(&rhs).unwrap();
        let z = solver.selected_inv().unwrap();
        let exact = oracle(&w);
        for j in 0..n {
            assert!(
                (x[j] * d[j] - wanted[j]).abs() < 1e-12,
                "span {span} row {j} scaled solution {}",
                x[j] * d[j]
            );
            for p in z.col_ptr[j]..z.col_ptr[j + 1] {
                let i = z.row_idx[p];
                let got = z.values[p] * d[i] * d[j];
                assert!(
                    (got - exact[i][j]).abs() < 1e-12,
                    "span {span} entry {i},{j} error {}",
                    got - exact[i][j]
                );
            }
        }
    }
}

#[test]
fn strong_regularization_cannot_hide_a_weak_primal_block() {
    // All row maxima are O(1). A scalar pivot on the regularized dual
    // can still lose dozens of bits without reporting any rank loss.
    // The oracle works in the well-conditioned W coordinates, A = D W D.
    for n in [3, 16] {
        for (reg, e) in [(1., 23), (0.02, 20), (0.02, 8), (1., 300)] {
            let t = 2_f64.powi(e);
            let mut d = vec![1.; n];
            d[..3].copy_from_slice(&[t, 1. / t, 1. / t]);
            let w = matrix(n, |i, j| match (i, j) {
                (0, 0) => Some(reg / (t * t)),
                (1, 0) => Some(1.1),
                (2, 0) => Some(1.3),
                (2, 1) => Some(0.3),
                (2, 2) => Some(2.),
                _ => (i == j).then_some(1.),
            });
            let expected = oracle(&w);
            let mut a = w.clone();
            for j in 0..n {
                for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                    a.values[p] *= d[j] * d[a.row_idx[p]];
                }
            }
            let mut s = NativeHslSolver::new(SolverOptions {
                ordering: OrderingStrategy::Natural,
                num_threads: 1,
                ..Default::default()
            });
            for warm in [false, true] {
                let info = if warm {
                    s.factor(&w).unwrap();
                    s.refactor_values(&a.values).unwrap()
                } else {
                    s.factor(&a).unwrap()
                };
                assert_eq!((info.inertia.positive, info.inertia.negative), (n - 1, 1));
                let mut b = vec![0.; n];
                w.spmv(&vec![1.; n], &mut b);
                let b = b
                    .into_iter()
                    .zip(&d)
                    .map(|(x, d)| x * d)
                    .collect::<Vec<_>>();
                let x = s.solve(&b).unwrap();
                let diag = s.inv_diag().unwrap();
                let z = s.selected_inv().unwrap();
                for j in 0..n {
                    assert!(
                        (x[j] * d[j] - 1.).abs() < 1e-12,
                        "{e} {reg} {n} {warm} {j} x={:e}",
                        x[j] * d[j]
                    );
                    assert_eq!(diag[j], z.values[z.col_ptr[j]]);
                    for p in z.col_ptr[j]..z.col_ptr[j + 1] {
                        let i = z.row_idx[p];
                        assert!((z.values[p] * d[i] * d[j] - expected[i][j]).abs() < 1e-12);
                    }
                }
            }
        }
    }
}

#[test]
fn active_rank_changes_when_a_stored_zero_becomes_a_pivot() {
    // The last three rows have just two independent partners when
    // all three diagonals are inactive. A small rounded Schur pivot
    // used to give a false third negative eigenvalue in this case.
    let mut a = matrix(5, |i, j| match (i, j) {
        (0, 0) => Some(1.),
        (1, 1) => Some(-1.),
        (2..=4, 0) => Some([1.3, 0.2, 1.1][i - 2]),
        (2..=4, 1) => Some([1.7, 0.3, -0.3][i - 2]),
        _ => (i == j).then_some(0.),
    });
    let last = a.values.len() - 1;
    for ordering in [OrderingStrategy::Natural, OrderingStrategy::Amd] {
        for scaling in [false, true] {
            let mut s = NativeHslSolver::new(SolverOptions {
                ordering,
                scaling,
                nemin: 6,
                num_threads: 1,
                max_ir_steps: 0,
                ..Default::default()
            });
            for (step, d) in [0., 1., 0., 0., -1., 0.].into_iter().enumerate() {
                a.values[last] = d;
                let st = if step == 0 {
                    s.factor(&a)
                } else {
                    s.refactor_values(&a.values)
                }
                .unwrap();
                assert_eq!(
                    (st.inertia.positive, st.inertia.negative, st.inertia.zero),
                    (
                        2 + usize::from(d > 0.),
                        2 + usize::from(d < 0.),
                        usize::from(d == 0.)
                    )
                );
                let mut b = [0.; 5];
                a.spmv(&[1.; 5], &mut b);
                let x = s.solve(&b).unwrap();
                let mut y = [0.; 5];
                a.spmv(&x, &mut y);
                for i in 0..5 {
                    assert!((y[i] - b[i]).abs() < 1e-11);
                }
                if d == 0. {
                    assert!(matches!(
                        s.inv_diag(),
                        Err(SolverError::SingularMatrix { zero_pivots: 1 })
                    ));
                } else {
                    assert_eq!(s.inv_diag().unwrap().len(), 5);
                }
            }
        }
    }
}

#[test]
fn regularized_saddle_scales_even_with_redundant_constraints() {
    // The first three rows form a nonsingular saddle. Either add an
    // isolated row, or couple two copies of the same constraint to it.
    // Rank can drop by exactly one. Refactoring changes the effective
    // units without changing the stored pattern or the row maxima.
    for n in [4, 6] {
        for explicit in [false, true] {
            let at = |e| {
                let t = 2_f64.powi(e);
                let mut d = vec![1.; n];
                d[..3].copy_from_slice(&[t, 1. / t, 1. / t]);
                let a = matrix(n, |i, j| match (i, j) {
                    (0, 0) | (5, 5) | (5, 3) | (5, 4) => Some(1.),
                    (1, 0) => Some(1.1),
                    (2, 0) => Some(1.3),
                    (2, 1) => Some(0.3 / t / t),
                    (2, 2) => Some(2. / t / t),
                    (5, 0) => Some(0.5),
                    _ if explicit && i == j => Some(0.),
                    _ => None,
                });
                (a, d)
            };
            check_one_dependency(
                3,
                if n == 4 { 1 } else { 2 },
                explicit,
                &[23, 0, 30, 0, 200],
                at,
            );
        }
    }
}

#[test]
fn residual_rank_loss_on_a_path_still_retries_with_a_known_dependency() {
    // All nonempty row maxima are one. Three alternating factors of
    // 2^-10 produce a last Schur pivot -2^-60 on a nonsingular path.
    // Either an empty row or two copies of a constraint add one zero.
    for n in [9, 11] {
        for explicit in [false, true] {
            let at = |e| {
                let mut d = vec![1.; n];
                for (x, k) in d.iter_mut().zip([0, -1, 1, -2, 2, -3, 3, -3]) {
                    *x = 2_f64.powi(k * e);
                }
                let a = matrix(n, |i, j| match (i, j) {
                    (0, 0) | (10, 8) | (10, 9) | (10, 10) => Some(1.),
                    (10, 7) => Some(0.5 * d[7]),
                    _ if i == j + 1 && i < 8 => Some(d[i] * d[j]),
                    _ if explicit && i == j => Some(0.),
                    _ => None,
                });
                (a, d)
            };
            check_one_dependency(
                8,
                if n == 9 { 4 } else { 5 },
                explicit,
                &[10, 0, 11, 0, 9],
                at,
            );
        }
    }
}

#[test]
fn excess_nullity_appears_and_disappears_next_to_a_weak_path() {
    // Deleting row and column 10 leaves two isolated rows, a nonsingular
    // path with a final Schur pivot -2^-60, and a four-row block. Only
    // the latter block changes. Rows 11 and 13 agree there at steps 0, 3.
    let mut d = [1.; 15];
    for (x, k) in d.iter_mut().zip([0, -1, 1, -2, 2, -3, 3, -3]) {
        *x = 2_f64.powi(k * 10);
    }
    for ordering in [OrderingStrategy::Natural, OrderingStrategy::Amd] {
        let mut solver = NativeHslSolver::new(SolverOptions {
            ordering,
            num_threads: 1,
            max_ir_steps: 0,
            ..Default::default()
        });
        let cases = [
            (1., 0., 6, 2),
            (-1., 0., 7, 1),
            (1., 1., 6, 1),
            (1., -0., 6, 2),
        ];
        for (step, (link, diag, negative, zero)) in cases.into_iter().enumerate() {
            let a = matrix(15, |i, j| match (i, j) {
                (0, 0) | (10, 8) | (10, 9) | (12, 11) => Some(1.),
                (10, 7) => Some(0.5 * d[7]),
                (11, 10) => Some(3.),
                (13, 12) => Some(link),
                (13, 13) => Some(diag),
                (14, 11) | (14, 13) => Some(-2.),
                (14, 14) => Some(4.),
                _ if i == j + 1 && i < 8 => Some(d[i] * d[j]),
                _ => None,
            });
            let st = if step == 0 {
                solver.factor(&a)
            } else {
                solver.refactor_values(&a.values)
            }
            .unwrap();
            assert_eq!(
                (st.inertia.negative, st.inertia.zero),
                (negative, zero),
                "{ordering:?} {step}"
            );
            let mut b = [0.; 15];
            a.spmv(&d.map(f64::recip), &mut b);
            let x = solver.solve(&b).unwrap();
            // The path has a unique solution even when the last block does not.
            for i in 0..8 {
                assert!((x[i] * d[i] - 1.).abs() < 1e-11, "{ordering:?} {step} {i}");
            }
            assert!(solver.inv_diag().is_err());
        }
    }
}

#[test]
fn deactivated_rows_use_unit_scale_for_regularization() {
    // The small case becomes the zero matrix. The compact case keeps
    // two identical constraints on a separate variable in the last block.
    for n in [2, 64] {
        for (off_diagonal, coefficient) in [(false, 1e-148), (false, 1e148), (true, 1e-149)] {
            let at = |active: bool, leading: f64| {
                matrix(n, |i, j| match (i, j) {
                    (0, 0) => Some(leading),
                    (1, 0) if off_diagonal => Some(if active { coefficient } else { 0. }),
                    (1, 1) if !off_diagonal => Some(if active { coefficient } else { 0. }),
                    _ if n > 2 && i == n - 1 && j >= n - 3 => Some(1.),
                    _ if i == j && i >= 2 && i < n - 3 => Some(1.),
                    _ => None,
                })
            };
            let mut solver = NativeHslSolver::new(SolverOptions {
                num_threads: 1,
                ordering: OrderingStrategy::Natural,
                nemin: 1,
                static_reg: 1e-10,
                max_ir_steps: 0,
                ..Default::default()
            });
            let mut b = vec![0.; n];
            b[0] = 1.;
            b[1] = 2.;
            let a = at(true, 1.);
            solver.factor(&a).unwrap();
            let original = solver.solve(&b).unwrap();
            for _ in 0..2 {
                for leading in [1., 1., 0.] {
                    let st = solver.refactor_values(&at(false, leading).values).unwrap();
                    assert_eq!(
                        st.num_static_reg,
                        1 + usize::from(n > 2) + usize::from(leading == 0.),
                        "{n} {off_diagonal} {coefficient:e} {leading} {st:?}"
                    );
                    let x = solver.solve(&b).unwrap();
                    assert_eq!(x[0], if leading == 0. { 1e10 } else { 1. });
                    assert_eq!(x[1], 2e10);
                }
                solver.refactor_values(&a.values).unwrap();
                let x = solver.solve(&b).unwrap();
                assert!((x[1] / original[1] - 1.).abs() < 1e-13);
            }
        }
    }
}

fn check_one_dependency(
    active: usize,
    negative: usize,
    explicit: bool,
    exponents: &[i32],
    at: impl Fn(i32) -> (SymCscMatrix, Vec<f64>),
) {
    for static_reg in [0., 1e-10] {
        for ordering in [OrderingStrategy::Natural, OrderingStrategy::Amd] {
            let mut solver = NativeHslSolver::new(SolverOptions {
                ordering,
                static_reg,
                num_threads: 1,
                max_ir_steps: 0,
                ..Default::default()
            });
            for (step, e) in exponents.iter().copied().enumerate() {
                let (a, d) = at(e);
                let st = if step == 0 {
                    solver.factor(&a)
                } else {
                    solver.refactor_values(&a.values)
                }
                .unwrap();
                let n = a.n;
                let tag = (n, e, explicit, static_reg, ordering);
                assert_eq!(st.inertia.zero + st.num_static_reg, 1, "{tag:?}");
                if static_reg == 0. {
                    assert_eq!(st.inertia.negative, negative, "{tag:?}");
                }
                let want = d.iter().map(|d| 1. / d).collect::<Vec<_>>();
                let mut b = vec![0.; n];
                a.spmv(&want, &mut b);
                let x = solver.solve(&b).unwrap();
                for i in 0..active {
                    assert!(
                        (x[i] * d[i] - 1.).abs() < 1e-11,
                        "{tag:?} row {i} got {}",
                        x[i] * d[i]
                    );
                }
                if n == active + 3 {
                    assert!((x[active] + x[active + 1] - 2.).abs() < 1e-11, "{tag:?}");
                    assert!((x[active + 2] - 1.).abs() < 1e-11, "{tag:?}");
                }
                assert!(solver.inv_diag().is_err());
            }
        }
    }
}

#[test]
fn scaled_saddle_refactor_preserves_solves_and_selected_entries() {
    // One dual couples two primal diagonals. After congruence by D,
    // every row continues to have maximum one, even when both primal
    // diagonals disappear below the relative pivot threshold.
    let w = matrix(3, |i, j| match (i, j) {
        (0, 0) => Some(1.),
        (1, 1) => Some(2.),
        (2, 0) | (2, 1) => Some(1.),
        _ => None,
    });
    let exact = oracle(&w);
    let mut s = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Natural,
        max_ir_steps: 0,
        num_threads: 1,
        ..Default::default()
    });
    s.factor(&w).unwrap();
    for (e, k) in [
        (300, 2),
        (300, 1),
        (0, 0),
        (26, 0),
        (40, 0),
        (0, 0),
        (320, 0),
    ] {
        let d = [k - e, k - e, k + e].map(|p| 2_f64.powi(p));
        let mut a = w.clone();
        for j in 0..3 {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                a.values[p] *= d[j] * d[a.row_idx[p]];
            }
        }
        let info = s.refactor_values(&a.values).unwrap();
        assert_eq!(
            (
                info.inertia.positive,
                info.inertia.negative,
                info.inertia.zero
            ),
            (2, 1, 0)
        );
        let b = [4. * d[0], 7. * d[1], 3. * d[2]];
        let x = s.solve(&b).unwrap();
        let diagonal = s.inv_diag().unwrap();
        let z = s.selected_inv().unwrap();
        for j in 0..3 {
            assert!((d[j] * x[j] - (j + 1) as f64).abs() < 1e-12, "{e}: {x:?}");
            assert!((d[j] * diagonal[j] * d[j] - exact[j][j]).abs() < 1e-12);
            for p in z.col_ptr[j]..z.col_ptr[j + 1] {
                let i = z.row_idx[p];
                assert!((d[i] * z.values[p] * d[j] - exact[i][j]).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn exchange_cancellation_does_not_hide_an_independent_tiny_pivot() {
    // In each six-row block, rows 3 and 5 are 1/3 of row 0. A rounded
    // exchange update can make their zero Schur complement look like a
    // nonzero pivot of order eps^2. The 1e-40 diagonal really is nonzero.
    // Two stored zeros keep it in the same symbolic tree as the exchange.
    for blocks in [1, 8] {
        let n = 6 * blocks + 2;
        let a = matrix(n, |i, j| {
            if i / 6 != j / 6 {
                return None;
            }
            if j >= 6 * blocks {
                // In this separate tree a 1x1 pivot meets u=.01 but
                // would be replaced by a 2x2 pivot at u=.1.
                return match (i % 6, j % 6) {
                    (0, 0) => Some(0.05),
                    (1, 0) => Some(1.0),
                    _ => None,
                };
            }
            match (i % 6, j % 6) {
                (1, 0) => Some(6.0),
                (2, 0) => Some(3.0),
                (3 | 5, 1) => Some(2.0),
                (2 | 3 | 5, 2) => Some(1.0),
                (4, 1 | 2) => Some(0.0),
                (4, 4) => Some(1e-40),
                _ => None,
            }
        });
        for strategy in [
            PivotStrategy::Aptp,
            PivotStrategy::Rook,
            PivotStrategy::BunchKaufman,
        ] {
            let mut s = NativeHslSolver::new(SolverOptions {
                num_threads: 1,
                ordering: OrderingStrategy::Natural,
                pivot_strategy: strategy,
                scaling: false,
                ..Default::default()
            });
            for sign in [1., -1.] {
                let b: Vec<_> = a.values.iter().map(|&v| v * sign).collect();
                let stats = if sign > 0. {
                    s.factor(&a).unwrap()
                } else {
                    s.refactor_values(&b).unwrap()
                };
                let z = stats.inertia;
                let expected = if sign > 0. {
                    3 * blocks + 1
                } else {
                    blocks + 1
                };
                assert_eq!((z.positive, z.zero), (expected, 2 * blocks));
                assert_eq!(stats.num_2x2_pivots, blocks);
                assert_eq!(s.numeric().unwrap().compact.is_some(), blocks == 8);
                let mut rhs = vec![0.; n];
                for k in 0..blocks {
                    rhs[6 * k + 4] = sign * 1e-40;
                }
                let x = s.solve(&rhs).unwrap();
                for k in 0..blocks {
                    assert!((x[6 * k + 4] - 1.).abs() < 1e-14);
                }
            }
        }
    }
}

#[test]
fn structural_zero_survives_roundoff_and_changed_values() {
    // Indices [1, 2, 4, 6] couple only to [0, 3, 5]. The rectangular
    // block has rank three, so the exact inertia is (3, 3, 1). The old
    // solver returned seven nonzero pivots after cancellation in a front.
    let mut a = SymCscMatrix::from_triplets(
        7,
        &[5, 3, 4, 2, 1, 6, 3, 4, 2, 1, 6, 2, 1, 6],
        &[5, 5, 5, 5, 5, 5, 3, 3, 3, 3, 3, 0, 0, 0],
        &[
            -202., -4888., -4632., -4863., 2376., -3687., 3833., 129., 1794., -4262., 1586., 3639.,
            3217., -1239.,
        ],
    )
    .unwrap();
    let mut solver = NativeHslSolver::new(SolverOptions {
        num_threads: 1,
        ..Default::default()
    });
    let x = [2., -1., 3., 2., -3., 1., 2.];
    for step in 0..4 {
        let stats = if step == 0 {
            solver.factor(&a).unwrap()
        } else {
            for v in &mut a.values {
                *v *= -0.5;
            }
            solver.refactor_values(&a.values).unwrap()
        };
        let inertia = stats.inertia;
        assert_eq!(
            (inertia.positive, inertia.negative, inertia.zero),
            (3, 3, 1)
        );
        assert_eq!(stats.num_zero_pivots, 1);
        assert!(matches!(
            solver.inv_diag(),
            Err(SolverError::SingularMatrix { zero_pivots: 1 })
        ));
        let mut b = [0.; 7];
        a.spmv(&x, &mut b);
        let y = solver.solve(&b).unwrap();
        let mut ay = [0.; 7];
        a.spmv(&y, &mut ay);
        for (u, v) in ay.into_iter().zip(b) {
            assert!((u - v).abs() <= 1e-10);
        }
    }
}

// Eliminate the leading diagonal block and the remaining two pivots
// decouple exactly. Both inverse modes occur on the earlier rows,
// so a large correction there cannot certify the coupling of the last
// two variables. Check a second system with an exactly solved mode.
#[test]
fn overlapping_inverse_modes_preserve_decoupled_entries() {
    for exact in [false, true] {
        let d = if exact { 1. } else { 7. };
        let diag = [
            7.,
            d,
            1.,
            -1.,
            1.,
            -1.,
            1. / 7. + 2_f64.powi(-41),
            1. / d + 2_f64.powi(-31),
        ];
        let a = matrix(8, |i, j| match (i, j) {
            (i, j) if i == j => Some(diag[i]),
            (6, 0) | (7, 1) => Some(1.),
            (6, 2..=5) => Some([2., -2., 1., -1.][j - 2]),
            (7, 2..=5) => Some([1., -1., 2., -2.][j - 2]),
            _ => None,
        });
        check_decoupled_entry(a, exact);
    }
    // A positive definite LDL^T with the same cancellation. The last
    // two rows of L have orthogonal overlaps [2,1,1,1] and [1,-2,1,-1].
    let b = matrix(12, |i, j| match (i, j) {
        (i, j) if i == j => Some(match i {
            0..=3 => 16.,
            4..=5 => 7.,
            6..=9 => 17.,
            10 => 7. + 1. / 7. + 2_f64.powi(-38),
            _ => 7. + 1. / 7. + 2_f64.powi(-29),
        }),
        (6..=9, 0..=3) if i == j + 6 => Some(16.),
        (10, 4) | (11, 5) => Some(1.),
        (10, 6..=9) => Some([2., 1., 1., 1.][j - 6]),
        (11, 6..=9) => Some([1., -2., 1., -1.][j - 6]),
        _ => None,
    });
    check_decoupled_entry(b, false);
}

fn check_decoupled_entry(a: SymCscMatrix, exact: bool) {
    for exponent in [0, -65, 65] {
        let mut a = a.clone();
        let k = 2_f64.powi(exponent);
        for x in &mut a.values {
            *x *= k;
        }
        for scaling in [false, true] {
            let opts = SolverOptions {
                num_threads: 1,
                scaling,
                ordering: OrderingStrategy::Natural,
                ..Default::default()
            };
            let mut s = NativeHslSolver::new(opts.clone());
            s.factor(&a).unwrap();
            let z = s.selected_inv().unwrap();
            let d = s.inv_diag().unwrap();
            let j = a.n - 2;
            let p = z.col_ptr[j + 1] - 1;
            assert_eq!(z.row_idx[p], j + 1);
            assert!(
                (z.values[p] * k).abs() < 1e-12,
                "coupling {}, n={} exact={exact} scaling={scaling} exponent={exponent}",
                z.values[p] * k,
                a.n
            );
            if exact {
                let mut raw = NativeHslSolver::new(SolverOptions {
                    max_ir_steps: 0,
                    ..opts
                });
                raw.factor(&a).unwrap();
                let before = raw.inv_diag().unwrap()[j + 1] * k;
                let goal = 2_f64.powi(31);
                assert!(
                    (d[j + 1] * k - goal).abs() <= (before - goal).abs(),
                    "diagonal {} baseline {before} scaling={scaling} exponent={exponent}",
                    d[j + 1] * k
                );
            }
            for (i, &v) in d.iter().enumerate() {
                assert_eq!(z.values[z.col_ptr[i]], v);
            }
        }
    }
}

fn nearly_dependent_pairs(rank: usize, steps: usize) -> (SymCscMatrix, f64) {
    // All blocks are nonsingular. Alternating signs exercise both
    // signs of the energy and several separated weak directions.
    let c = |j: usize| 1. / 7. + if j % 4 == 0 { 1e-12 } else { -1e-12 };
    let a = matrix(2 * rank, |i, j| {
        if i / 2 != j / 2 {
            return None;
        }
        Some(if i != j {
            1.
        } else if i % 2 == 0 {
            7.
        } else {
            c(i - 1)
        })
    });
    let mut solver = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Natural,
        scaling: false,
        num_threads: 1,
        max_ir_steps: steps,
        ..Default::default()
    });
    solver.factor(&a).unwrap();
    let z = solver.selected_inv().unwrap();
    let d = solver.inv_diag().unwrap();
    let mut worst = 0_f64;
    for j in 0..a.n {
        assert_eq!(z.values[z.col_ptr[j]], d[j]);
        let entry = c(j & !1);
        // FMA computes the correctly rounded determinant even
        // though the two terms agree in more than 35 bits.
        let det = 7_f64.mul_add(entry, -1.);
        for p in z.col_ptr[j]..z.col_ptr[j + 1] {
            let i = z.row_idx[p];
            let expected = if i / 2 != j / 2 {
                0.
            } else if i != j {
                -1. / det
            } else if j % 2 == 0 {
                entry / det
            } else {
                7. / det
            };
            worst = worst.max((z.values[p] - expected).abs() / expected.abs().max(1.));
        }
    }
    (z, worst)
}

#[test]
fn isolated_weak_directions_are_refined_with_either_sign() {
    for rank in [1, 2, 6, 8] {
        let (_, baseline) = nearly_dependent_pairs(rank, 0);
        for steps in [1, 2] {
            let (_, error) = nearly_dependent_pairs(rank, steps);
            assert!(
                error < 1e-12 && error < 1e-4 * baseline,
                "rank {rank}, steps {steps}, baseline {baseline:e}, refined {error:e}"
            );
        }
    }
}

#[test]
fn unresolved_cluster_preserves_the_unmodified_recurrence() {
    let (a, _) = nearly_dependent_pairs(9, 0);
    let (b, _) = nearly_dependent_pairs(9, 2);
    assert_eq!(a.row_idx, b.row_idx);
    assert_eq!(a.col_ptr, b.col_ptr);
    assert_eq!(a.values, b.values);
}

#[test]
fn an_exact_small_coupling_survives_inverse_refinement() {
    // The last row of the inverse is exactly [-1, 0, 1]. A single
    // residual correction followed by energy normalization can
    // improve the ~1e14 diagonal while spoiling that zero by 4e-6.
    for eps in [1e-11, 1e-12, 1e-13, 1e-14, -1e-14] {
        let c = 1. / 7. + eps;
        let a = SymCscMatrix::from_lower_csc(
            3,
            vec![0, 3, 5, 6],
            vec![0, 1, 2, 1, 2, 2],
            vec![7., 1., 7., c, 1., 8.],
        )
        .unwrap();
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            scaling: false,
            ordering: OrderingStrategy::Natural,
            ..Default::default()
        });
        s.factor(&a).unwrap();
        let z = s.selected_inv().unwrap();
        let diag = s.inv_diag().unwrap();
        for (p, target) in [(2, -1.), (4, 0.), (5, 1.)] {
            assert!(
                (z.values[p] - target).abs() < 1e-12,
                "eps {eps:e}, p {p}, got {:e}",
                z.values[p]
            );
        }
        assert_eq!([z.values[0], z.values[3], z.values[5]], diag.as_slice());
    }
}

#[test]
fn refinement_can_restore_a_rounded_zero_in_the_schur_complement() {
    // The true trailing Schur block has off-diagonal -rho. Its
    // computed version subtracts fl(1/b) from itself, giving zero.
    // Updating only the diagonals gives |diag(AZ)-1| > 3e5 for b=7.
    for (b, k, e) in [
        (7_f64, 2_f64, 39),
        (29., 0.5, 37),
        (11., 0.5, 34),
        (13., 0.125, 38),
    ] {
        let c = 1. / b;
        let h = 2_f64.powi(-e);
        let q = 1. + k * k;
        let d = q * c + h;
        let a = matrix(5, |i, j| match (i, j) {
            (i, j) if i == j && i < 3 => Some(b),
            (3, 0) | (4, 0) => Some(1.),
            (3, 1) | (4, 2) => Some(k),
            (3, 3) | (4, 4) => Some(d),
            (4, 3) => Some(c),
            _ => None,
        });
        let mut solver = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            ordering: OrderingStrategy::Natural,
            scaling: false,
            ..Default::default()
        });
        solver.factor(&a).unwrap();
        let z = solver.selected_inv().unwrap();
        let diag = solver.inv_diag().unwrap();

        // Form b*d-q and 1-b*c without first rounding the products.
        let t = b.mul_add(d, -q) / b;
        let rho = (-b).mul_add(c, 1.) / b;
        let det = (t + rho) * (t - rho);
        let p = z.col_ptr[4] - 1;
        assert_eq!(z.row_idx[p], 4);
        let off = z.values[p];
        assert!((off / (rho / det) - 1.).abs() < 5e-8, "b={b}, off={off:e}");
        for (j, &v) in diag.iter().enumerate().skip(3) {
            assert_eq!(z.values[z.col_ptr[j]], v);
            assert!((v / (t / det) - 1.).abs() < 1e-12, "b={b}, v={v:e}");
        }
    }
}

#[test]
fn nearly_disjoint_inverse_rows_do_not_borrow_roundoff() {
    // The last two columns have exactly zero Schur coupling. The
    // raw response at (7,0) can be small but nonzero. A bound based
    // only on products of matching components misses contamination
    // in the other direction during deflation.
    let h = 2_f64.powi(-33);
    let diag = [7., 7., 4., -4., 1., -1., 1. / 7. + h, 1. / 7. - h];
    let a = matrix(8, |i, j| {
        Some(match (i, j) {
            (i, j) if i == j => diag[i],
            (6, 0) | (7, 1) => 1.,
            (6, 2) | (6, 5) | (7, 5) => 0.5,
            (6, 3) | (6, 4) | (7, 4) => -0.5,
            _ => 0.,
        })
    });
    let mut s = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Amd,
        scaling: true,
        num_threads: 1,
        ..Default::default()
    });
    s.factor(&a).unwrap();
    let z = s.selected_inv().unwrap();
    assert_eq!(z.row_idx[7], 7);
    assert!(
        z.values[7].abs() < 1e-12,
        "spurious coupling {}",
        z.values[7]
    );
}

#[test]
fn invisible_opposite_eigenvalues_keep_the_unmodified_recurrence() {
    // The squared entries of eigenvectors 1 and 2 coincide. Their
    // opposite eigenvalues cancel on the inverse diagonal even though
    // the inverse of the complement is still highly sensitive.
    let q = [
        [3., 0., 0., 3., 1., 1., 1.],
        [1., -1., 1., -1., 0., 0., 0.],
        [1., 1., -1., -1., 0., 0., 0.],
        [0., 1., 1., 0., 0., 0., 0.],
        [1., 0., 0., 1., -2., -2., -2.],
        [0., 0., 0., 0., 1., -1., 0.],
        [0., 0., 0., 0., 1., 1., -2.],
    ];
    for (a0, a1, w) in [(-42, -21, 0.1), (-43, -24, 0.005)] {
        let d = [
            2_f64.powi(a0),
            2_f64.powi(a1),
            -2_f64.powi(a1),
            w,
            10.,
            0.1,
            0.1,
        ];
        let a = matrix(8, |i, j| {
            if j == 0 {
                return Some(match i {
                    0 => 7.,
                    5 => 1.,
                    _ => 0.,
                });
            }
            let b: f64 = q
                .iter()
                .zip(d)
                .map(|(h, x)| {
                    let norm: f64 = h.iter().map(|y| y * y).sum();
                    x * h[i - 1] * h[j - 1] / norm
                })
                .sum();
            Some(if (i, j) == (5, 5) { b + 1. / 7. } else { b })
        });
        for scaling in [false, true] {
            let query = |steps| {
                let mut s = NativeHslSolver::new(SolverOptions {
                    ordering: OrderingStrategy::Natural,
                    num_threads: 1,
                    scaling,
                    max_ir_steps: steps,
                    ..Default::default()
                });
                let inertia = s.factor(&a).unwrap().inertia;
                assert_eq!(inertia.negative, 1);
                (s.inv_diag().unwrap(), s.selected_inv().unwrap().values)
            };
            let (diag, raw) = query(0);
            let (d, corrected) = query(2);
            assert_eq!(diag, d, "scaling {scaling}, lambda {w}");
            assert_eq!(raw, corrected);
        }
    }
}

fn invert_unit_lower<const N: usize>(v: [[f64; N]; N]) -> [[f64; N]; N] {
    let mut l = [[0.; N]; N];
    for i in 0..N {
        l[i][i] = 1.;
        for j in 0..i {
            l[i][j] = -(j..i).map(|k| v[i][k] * l[k][j]).sum::<f64>();
        }
    }
    l
}

#[test]
fn definite_complement_protects_small_entries_across_modes() {
    // B = V^-1 D V^-T. The leading 7s introduce rounding on two
    // separated modes, with sensitivity on different coordinates.
    // V^T D^-1 V gives the reference values of the last eight rows.
    let mut v = [[0.; 8]; 8];
    for (i, r) in v.iter_mut().enumerate() {
        r[i] = 1.;
    }
    v[1][0] = 3.;
    v[3][2] = 0.5;
    v[4][0] = 2.;
    v[6] = [9., 2., 0., 1., 1.5, 0.0625, 1., 0.];
    v[7] = [3. + 2_f64.powi(-9), 1., 2., 0., 2_f64.powi(-10), 4., 0., 1.];
    let l = invert_unit_lower(v);
    let d = [1., 1., 1., 1., 1., 1., 2_f64.powi(-24), 2_f64.powi(-40)];
    let a = matrix(10, |i, j| {
        if j < 2 {
            return Some(if i == j {
                7.
            } else if i == j + 8 {
                1.
            } else {
                0.
            });
        }
        let b: f64 = (0..8).map(|k| l[i - 2][k] * d[k] * l[j - 2][k]).sum();
        Some(if i == j && i >= 8 { b + 1. / 7. } else { b })
    });
    let mut s = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Natural,
        num_threads: 1,
        scaling: false,
        ..Default::default()
    });
    assert_eq!(s.factor(&a).unwrap().inertia.positive, 10);
    let z = s.selected_inv().unwrap();
    for (i, j, expected) in [(5, 4, 0.5), (8, 4, 0.), (9, 5, 0.), (9, 8, 0.)] {
        let p = z.col_ptr[j] + i - j;
        assert_eq!(z.row_idx[p], i);
        assert!(
            (z.values[p] - expected).abs() < 1e-12,
            "({i},{j})={}",
            z.values[p]
        );
    }
}

#[test]
fn deflating_overlapping_anchors_keeps_the_complement_entry() {
    // When the second anchor also sees the much larger first mode,
    // a one-ulp error at that anchor gets divided by the much smaller
    // pivot during deflation. Neither direction contributes to (3,2).
    let mut v = [[0.; 9]; 9];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.;
    }
    v[2][..2].fill(1.);
    v[7] = [0., 0.5, 0., 0., 0.5, 0., 0.75, 1., 0.];
    v[8] = [1., 0., 0., 0.5, 0., 0.5, 0., 1., 1.];
    let l = invert_unit_lower(v);
    let g = 1. / 256.;
    let d = [g, g, g, 1., 1., 1., 1., 2_f64.powi(-17), 2_f64.powi(-44)];
    let a = matrix(11, |i, j| {
        if j < 2 {
            return Some(match (i, j) {
                (0, 0) => 3.,
                (1, 1) => 7.,
                (6, 0) => 2.,
                (10, 1) => 1.,
                _ => 0.,
            });
        }
        let b: f64 = (0..9).map(|k| l[i - 2][k] * d[k] * l[j - 2][k]).sum();
        Some(
            b + match (i, j) {
                (6, 6) => 4. / 3.,
                (10, 10) => 1. / 7.,
                _ => 0.,
            },
        )
    });
    for max_ir_steps in [0, 2] {
        let mut s = NativeHslSolver::new(SolverOptions {
            ordering: OrderingStrategy::Natural,
            num_threads: 1,
            nemin: 32,
            scaling: false,
            max_ir_steps,
            ..Default::default()
        });
        assert_eq!(s.factor(&a).unwrap().inertia.positive, 11);
        let z = s.selected_inv().unwrap();
        let k = z.col_ptr[2] + 1;
        assert_eq!(z.row_idx[k], 3);
        assert!(
            (z.values[k] - 256.).abs() < 1e-12,
            "steps={max_ir_steps} z={}",
            z.values[k]
        );
    }
}

#[test]
fn zero_holdout_detects_cancellation_in_an_overlapping_solve() {
    // The last two inverse directions overlap at row 9. Back substitution
    // at row 2 subtracts a multiple of fl(1/3) from the original term.
    // Row 2 has zero response to a holdout for the second direction,
    // yet Z[5,2] is exactly 1 via the shared row 6. A zero holdout
    // must not conceal a proposed change to the latter entry.
    let mut l = [[0.; 10]; 10];
    for (i, row) in l.iter_mut().enumerate() {
        row[i] = 1.;
    }
    l[1][0] = 3.;
    l[2][0] = -1.;
    l[4][0] = -1.;
    l[4][3] = -1.;
    l[9][3] = -2.;
    l[8][1] = -1. / 3.;
    l[8][2] = -1.;
    l[8][5] = -1.;
    l[7][6] = 1.;
    l[8][7] = -5. / 8.;
    l[9][7] = -1.;
    let d = [
        1.,
        1.,
        1.,
        1.,
        1.,
        4.,
        10.,
        1.,
        0.875 * 2_f64.powi(-42),
        2_f64.powi(-29),
    ];
    let a = matrix(12, |i, j| {
        if j < 2 {
            return Some(match (i, j) {
                (0, 0) | (1, 1) => 7.,
                (11, 0) | (10, 1) => 1.,
                _ => 0.,
            });
        }
        let b: f64 = (0..10).map(|k| l[i - 2][k] * d[k] * l[j - 2][k]).sum();
        Some(if i == j && i >= 10 { b + 1. / 7. } else { b })
    });
    let query = |max_ir_steps| {
        let mut s = NativeHslSolver::new(SolverOptions {
            ordering: OrderingStrategy::Natural,
            num_threads: 1,
            nemin: 32,
            scaling: false,
            max_ir_steps,
            ..Default::default()
        });
        assert_eq!(s.factor(&a).unwrap().inertia.positive, 12);
        let z = s.selected_inv().unwrap();
        let k = z.col_ptr[2] + 3;
        assert_eq!(z.row_idx[k], 5);
        assert!(
            (z.values[k] - 1.).abs() < 1e-12,
            "steps={max_ir_steps} z={}",
            z.values[k]
        );
        [z.values[z.col_ptr[10]], z.values[z.col_ptr[11]]]
    };
    let raw = query(0);
    let refined = query(2);
    // Evaluate the two reciprocal Schur pivots in exact rationals on
    // the stored binary64 inputs. Their respective denominators are
    // A[10,10] - 1/7 - fl(1/3)^2 - 5 - 25/64 and A[11,11] - 1/7 - 5.
    let expected = [5_026_383_392_078.325, 536_870_802.285_736_7];
    for k in 0..2 {
        assert!(
            (refined[k] / expected[k] - 1.).abs() < 1e-10,
            "{raw:?} {refined:?}"
        );
        assert!((refined[k] - expected[k]).abs() < (raw[k] - expected[k]).abs());
    }
}

#[test]
fn inverse_refinement_declines_unverified_modes() {
    // The second pair cancels in a nearly rank-one inverse block,
    // with an additional tiny coupling on another coordinate. It
    // must not borrow a successful validation from the first block.
    let a = matrix(5, |i, j| match (i, j) {
        (0, 0) => Some(7.),
        (1, 0) => Some(1.),
        (1, 1) => Some(1. / 7. + 1e-12),
        (2, 2) => Some(1.),
        (3, 2) => Some(1.),
        (3, 3) => Some(1. + 2_f64.powi(-38)),
        (4, 3) => Some(1e-13),
        (4, 4) => Some(1.),
        _ => None,
    });
    let solve = |steps| {
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            scaling: false,
            ordering: OrderingStrategy::Natural,
            max_ir_steps: steps,
            ..Default::default()
        });
        s.factor(&a).unwrap();
        s.selected_inv().unwrap().values
    };
    assert_eq!(solve(0), solve(2));
}

#[test]
fn coupled_inverse_modes_reorthogonalize_or_decline_excessive_growth() {
    // Walsh vectors give a known inverse, including off-diagonals.
    // The powers of two keep all of A exactly representable.
    let h = |i: usize, k: usize| {
        if (i & k).count_ones() % 2 == 0 {
            0.5
        } else {
            -0.5
        }
    };
    for (ratio, stable) in [(4., true), (-4., true), (-65. / 64., false)] {
        let w = 2_f64.powi(-39);
        let eig = [w, w * ratio, 1., 2.];
        let scales = [1., 0.5, 2., 1.];
        let a = matrix(4, |i, j| {
            let z: f64 = (0..4).map(|k| h(i, k) * eig[k] * h(j, k)).sum();
            Some(z * scales[i] * scales[j])
        });
        let query = |steps| {
            let mut s = NativeHslSolver::new(SolverOptions {
                ordering: OrderingStrategy::Natural,
                num_threads: 1,
                scaling: true,
                max_ir_steps: steps,
                ..Default::default()
            });
            s.factor(&a).unwrap();
            let z = s.selected_inv().unwrap();
            let mut worst = 0_f64;
            for j in 0..4 {
                for p in z.col_ptr[j]..z.col_ptr[j + 1] {
                    let i = z.row_idx[p];
                    let expected = (0..4).map(|k| h(i, k) * h(j, k) / eig[k]).sum::<f64>()
                        / (scales[i] * scales[j]);
                    worst = worst.max((z.values[p] - expected).abs() / expected.abs().max(1.));
                }
            }
            (z.values, worst)
        };
        let (raw, before) = query(0);
        let (corrected, after) = query(2);
        if stable {
            assert!(
                after < 1e-11 && after <= before + 1e-14,
                "ratio {ratio} before {before:e} after {after:e}"
            );
        } else {
            assert_eq!(raw, corrected);
        }
    }
}

#[test]
fn inverse_with_unmeasured_zero_diagonals_keeps_the_recurrence() {
    let a = matrix(4, |i, j| match (i, j) {
        (0, 0) => Some(7.),
        (1, 0) => Some(1.),
        (1, 1) => Some(1. / 7. + 1e-12),
        (3, 2) => Some(2.),
        _ => None,
    });
    let query = |steps| {
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            scaling: false,
            ordering: OrderingStrategy::Natural,
            max_ir_steps: steps,
            ..Default::default()
        });
        s.factor(&a).unwrap();
        s.selected_inv().unwrap().values
    };
    assert_eq!(query(0), query(2));
}

#[test]
fn nonzero_diagonal_pair_handles_subnormal_and_maximal_scales() {
    for d in [1e-310, 1e-300, 1., 1e200, f64::MAX] {
        let t = -0.25 * d;
        let a = SymCscMatrix::from_lower_csc(2, vec![0, 1, 2], vec![1, 1], vec![d, t]).unwrap();
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            scaling: false,
            max_ir_steps: 0,
            pivot_threshold: 0.5,
            ordering: OrderingStrategy::Natural,
            ..Default::default()
        });
        let st = s.factor(&a).unwrap();
        assert_eq!(st.num_2x2_pivots, 1, "d={d:e}");
        assert_eq!((st.inertia.positive, st.inertia.negative), (1, 1));
        let x = s.solve(&[d, 0.]).unwrap();
        assert!((x[0] + t / d).abs() <= f64::EPSILON && x[1] == 1.);
        let mut b = [d, 0., 0., d];
        s.solve_batch(&mut b, 2).unwrap();
        assert_eq!(b, [x[0], x[1], 1., 0.]);
        if d.recip().is_finite() {
            let z = s.selected_inv().unwrap();
            assert!((z.values[0] * d + t / d).abs() < 1e-14);
            assert!((z.values[1] * d - 1.).abs() < 1e-14);
            assert_eq!(z.values[2], 0.);
        } else {
            assert!(matches!(
                s.selected_inv(),
                Err(SolverError::NumericFailure(_))
            ));
        }
    }
}

#[test]
fn moderate_spread_weak_saddle_honors_user_threshold_across_cached_and_fresh_refactors() {
    // 10-row system with >= 75% weak/zero diagonals and a 14-bit scale spread
    // across blocks. Block (0, 1) has diagonal 0.05 against off-diagonal 1.0,
    // so u = 0.01 accepts a 1x1 pivot whereas a silent bump to u = 0.2 forces a 2x2 pivot.
    let base = matrix(10, |i, j| match (i, j) {
        (0, 0) => Some(0.05),
        (1, 0) => Some(1.0),
        (1, 1) => Some(0.0),
        (2, 2) | (4, 4) | (6, 6) | (8, 8) => Some(1e-6),
        (3, 2) | (5, 4) | (7, 6) | (9, 8) => Some(1.0),
        (3, 3) | (5, 5) | (7, 7) => Some(0.0),
        (9, 9) => Some(1.0),
        _ => None,
    });
    let mut scales = [1.0; 10];
    scales[8] = 1.0 / 16384.0;
    scales[9] = 1.0 / 16384.0;
    let scaled_mat = |factor: f64| {
        let mut a = base.clone();
        for j in 0..a.n {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                a.values[p] *= scales[i] * scales[j] * (1.0 + factor * ((p % 5) as f64 - 2.0));
            }
        }
        a
    };
    let opts = SolverOptions {
        num_threads: 1,
        ordering: OrderingStrategy::Natural,
        nemin: 1,
        pivot_threshold: 0.01,
        scaling: true,
        max_ir_steps: 0,
        ..Default::default()
    };
    let a0 = scaled_mat(0.0);
    let mut cached = NativeHslSolver::new(opts.clone());
    cached.factor(&a0).unwrap();
    for eps in [0.0, 1e-3, 0.05, 0.1] {
        let a = scaled_mat(eps);
        let st_cached = cached.refactor_values(&a.values).unwrap().clone();
        let mut fresh = NativeHslSolver::new(opts.clone());
        let st_fresh = fresh.factor(&a).unwrap().clone();
        // Leading block (0, 1) stays 1x1 under u = 0.01 (4 trailing 2x2 pairs only).
        assert_eq!(
            st_cached.num_2x2_pivots, 4,
            "eps={eps} cached={st_cached:?}"
        );
        assert_eq!(st_fresh.num_2x2_pivots, 4, "eps={eps} fresh={st_fresh:?}");
        assert_eq!(st_cached.num_delayed_pivots, st_fresh.num_delayed_pivots);
        assert_eq!(st_cached.inertia, st_fresh.inertia);
        for (&sc, &sf) in cached
            .numeric()
            .unwrap()
            .scale
            .iter()
            .zip(&fresh.numeric().unwrap().scale)
        {
            let ratio = sc / sf;
            assert!(
                (0.5..=2.0).contains(&ratio),
                "eps={eps} cached scale {sc} diverged from fresh scale {sf}"
            );
        }
        let rhs: Vec<_> = (0..a.n)
            .map(|k| ((k % 3) as f64 + 1.0) * scales[k])
            .collect();
        let xc = cached.solve(&rhs).unwrap();
        let xf = fresh.solve(&rhs).unwrap();
        for k in 0..a.n {
            assert!((xc[k] - xf[k]).abs() <= 1e-12 * xf[k].abs().max(1.0));
        }
    }
}

#[test]
fn selected_inversion_upgrades_tiny_pivot_threshold_for_accuracy() {
    // Accepting the 1e-7 leading pivot at u = 1e-8 creates a 1e7 multiplier in L
    // and loses ~7 digits in the plain block Takahashi recurrence. Upgrading to
    // u >= 0.01 before inverting recovers full accuracy on both inv_diag and selected_inv.
    let a = matrix(6, |i, j| match (i, j) {
        (0, 0) => Some(1e-7),
        (1, 0) => Some(1.0),
        (1, 1) => Some(1.0),
        (2, 1) => Some(0.5),
        (2, 2) => Some(1e-7),
        (3, 2) => Some(1.0),
        (3, 3) => Some(-1.0),
        (4, 3) => Some(0.5),
        (4, 4) => Some(1e-7),
        (5, 4) => Some(1.0),
        (5, 5) => Some(2.0),
        _ => None,
    });
    let exact = oracle(&a);
    for scaling in [false, true] {
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            ordering: OrderingStrategy::Natural,
            nemin: 1,
            pivot_threshold: 1e-8,
            scaling,
            max_ir_steps: 0,
            ..Default::default()
        });
        let st = s.factor(&a).unwrap();
        assert_eq!(st.inertia.zero, 0);
        // The factor pass itself honors u = 1e-8 (no 2x2 pivots needed on 1e-7 diagonals).
        assert_eq!(st.num_2x2_pivots, 0, "scaling={scaling}");
        let diag = s.inv_diag().unwrap();
        let nnz_after_diag = s.stats().unwrap().nnz_l;
        let z = s.selected_inv().unwrap();
        assert_eq!(z.values.len(), nnz_after_diag);
        assert_eq!(z.values.len(), s.stats().unwrap().nnz_l);
        assert!(s.stats().unwrap().num_2x2_pivots > 0, "scaling={scaling}");
        for j in 0..a.n {
            assert!(
                (diag[j] - exact[j][j]).abs() < 1e-12,
                "scaling={scaling} diag[{j}] got {} expected {}",
                diag[j],
                exact[j][j]
            );
            assert_eq!(diag[j], z.values[z.col_ptr[j]]);
            for p in z.col_ptr[j]..z.col_ptr[j + 1] {
                let i = z.row_idx[p];
                assert!(
                    (z.values[p] - exact[i][j]).abs() < 1e-12,
                    "scaling={scaling} ({i},{j}) got {} expected {}",
                    z.values[p],
                    exact[i][j]
                );
            }
        }
    }
}
