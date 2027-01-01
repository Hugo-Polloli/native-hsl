use Kind::{Hermitian, Symmetric};
use native_hsl::{
    Complex64 as C, ComplexCscMatrix as Matrix, ComplexMatrixType as Kind, ComplexSolver, Inertia,
    OrderingStrategy, SolverError, SolverOptions,
};

fn make(n: usize, mut value: impl FnMut(usize, usize) -> Option<C>) -> Matrix {
    let (mut cp, mut ri, mut vals) = (vec![0], Vec::new(), Vec::new());
    for j in 0..n {
        for i in j..n {
            if let Some(z) = value(i, j) {
                ri.push(i);
                vals.push(z);
            }
        }
        cp.push(ri.len());
    }
    Matrix::from_lower_csc(n, cp, ri, vals).unwrap()
}

// Independent nonsymmetric real 2n-by-2n Gaussian elimination, using no
// complex multiplication, division or pivot logic from the solver.
fn oracle(a: &Matrix, kind: Kind, b: &[C]) -> Vec<C> {
    let n = a.n;
    let m = 2 * n;
    let mut mat = vec![vec![0.0; m + 1]; m];
    for j in 0..n {
        for t in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[t];
            let z = a.values[t];
            let w = if kind == Hermitian { -z.im } else { z.im };
            for (p, q, y) in [(i, j, z.im), (j, i, w)] {
                mat[p][q] = z.re;
                mat[p + n][q + n] = z.re;
                mat[p][q + n] = -y;
                mat[p + n][q] = y;
            }
        }
        mat[j][m] = b[j].re;
        mat[j + n][m] = b[j].im;
    }
    for k in 0..m {
        let p = (k..m)
            .max_by(|&i, &j| mat[i][k].abs().total_cmp(&mat[j][k].abs()))
            .unwrap();
        mat.swap(p, k);
        let d = mat[k][k];
        assert!(d.abs() > 1e-12);
        for j in k..=m {
            mat[k][j] /= d;
        }
        for i in 0..m {
            if i == k {
                continue;
            }
            let v = mat[i][k];
            for j in k..=m {
                mat[i][j] -= v * mat[k][j];
            }
        }
    }
    (0..n).map(|i| C::new(mat[i][m], mat[i + n][m])).collect()
}

fn check(x: &[C], expected: &[C]) -> f64 {
    assert_eq!(x.len(), expected.len());
    let mut err = 0.0_f64;
    for (a, b) in x.iter().zip(expected) {
        assert!(a.is_finite());
        err = err.max((*a - *b).norm());
    }
    assert!(err < 1e-12, "maximum absolute error {err:e}");
    err
}

#[test]
fn complex_saddle_point_with_delays_and_refactors() {
    let h = 21;
    let n = 2 * h;
    // One 8-column tile, one 4-column tile, and a scalar tail.
    let rhs: Vec<_> = (0..15 * n)
        .map(|i| C::new((i as f64).sin(), (i as f64 * 1.3).cos()))
        .collect();
    for kind in [Symmetric, Hermitian] {
        let a = make(n, |i, j| {
            if j < h {
                if i == j + h {
                    Some(C::new(1.0 + j as f64 / 20.0, 0.7))
                } else if i == j + h + 1 {
                    Some(C::new(0.1, -0.15))
                } else {
                    None
                }
            } else if i == j {
                Some(C::ZERO)
            } else if i <= j + 2 {
                Some(C::new(0.1, -0.2))
            } else {
                None
            }
        });
        let expected: Vec<_> = rhs
            .chunks_exact(n)
            .flat_map(|b| oracle(&a, kind, b))
            .collect();
        let mut worst: f64 = 0.0;
        for order in [
            OrderingStrategy::Natural,
            OrderingStrategy::Amd,
            OrderingStrategy::NestedDissection,
        ] {
            for scaling in [false, true] {
                let mut s = ComplexSolver::new(
                    kind,
                    SolverOptions {
                        ordering: order,
                        scaling,
                        nemin: 1,
                        num_threads: 1,
                        max_ir_steps: 0,
                        ..Default::default()
                    },
                )
                .unwrap();
                let st = s.factor(&a).unwrap();
                if order == OrderingStrategy::Natural {
                    assert!(st.num_delayed_pivots > 0);
                    assert!(st.num_2x2_pivots > 0);
                }
                assert_eq!(
                    st.inertia,
                    (kind == Hermitian).then_some(Inertia {
                        positive: h,
                        negative: h,
                        zero: 0
                    })
                );
                worst = worst.max(check(&s.solve_batch(&rhs, 15).unwrap(), &expected));
                let doubled: Vec<_> = a.values.iter().map(|&v| v * 2.0).collect();
                s.refactor_values(&doubled).unwrap();
                let half: Vec<_> = expected[..n].iter().map(|&v| v * 0.5).collect();
                worst = worst.max(check(&s.solve(&rhs[..n]).unwrap(), &half));
            }
        }
        eprintln!("{kind:?} max raw solve error {worst:e}");
    }
}

#[test]
fn scaled_pairs_and_imaginary_diagonal() {
    for kind in [Hermitian, Symmetric] {
        for scaling in [false, true] {
            let mut s = ComplexSolver::new(
                kind,
                SolverOptions {
                    scaling,
                    num_threads: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            for mag in [1.0, 1e-200, 1e200] {
                let b = C::new(1.0, -2.0) * mag;
                let top = if kind == Hermitian { b.conj() } else { b };
                let a = make(2, |i, j| (i != j).then_some(b));
                let st = s.factor(&a).unwrap();
                assert_eq!(st.num_2x2_pivots, 1);
                let x = [C::new(0.7, -0.5), C::new(0.1, 0.2)];
                check(&s.solve(&[top * x[1], b * x[0]]).unwrap(), &x);
            }
            let a = make(1, |_, _| Some(C::new(0.2, 0.3)));
            if kind == Hermitian {
                assert!(matches!(s.factor(&a), Err(SolverError::InvalidMatrix(_))));
                assert!(s.stats().is_none());
            } else {
                s.factor(&a).unwrap();
                check(
                    &s.solve(&[C::ONE]).unwrap(),
                    &[C::new(0.2 / 0.13, -0.3 / 0.13)],
                );
            }
        }
    }
}

#[test]
fn active_rank_rejects_redundant_rows_with_explicit_zero_diagonals() {
    for kind in [Symmetric, Hermitian] {
        let mut a = make(5, |i, j| match (i, j) {
            (0, 0) => Some(C::ONE),
            (1, 1) => Some(C::from(-1.)),
            (2..=4, 0) => Some(C::new([1.3, 0.2, 1.1][i - 2], 0.125)),
            (2..=4, 1) => Some(C::new([1.7, 0.3, -0.3][i - 2], -0.125)),
            _ => (i == j).then_some(C::ZERO),
        });
        let mut solver = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                ordering: OrderingStrategy::Natural,
                ..Default::default()
            },
        )
        .unwrap();
        let last = a.values.len() - 1;
        a.values[last] = C::ONE;
        solver.factor(&a).unwrap();
        a.values[last] = C::ZERO;
        assert!(matches!(
            solver.refactor_values(&a.values),
            Err(SolverError::SingularMatrix { zero_pivots: 1 })
                | Err(SolverError::NumericFailure(_))
        ));
        assert!(solver.stats().is_none());
        a.values[last] = C::from(-1.);
        solver.refactor_values(&a.values).unwrap();
        let b = [C::ONE; 5];
        check(&solver.solve(&b).unwrap(), &oracle(&a, kind, &b));
    }
}

#[test]
fn invalid_inputs_empty_and_singular_refactor() {
    assert_eq!(Kind::try_from(-4).unwrap(), Hermitian);
    assert_eq!(Kind::try_from(6).unwrap(), Symmetric);
    assert!(Kind::try_from(2).is_err());
    let mut s = ComplexSolver::new(
        Hermitian,
        SolverOptions {
            num_threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    s.factor(&make(0, |_, _| None)).unwrap();
    assert!(s.solve(&[]).unwrap().is_empty());
    let a = make(2, |i, j| {
        Some(if i == j {
            C::from(2.0)
        } else {
            C::new(0.0, 1.0)
        })
    });
    s.factor(&a).unwrap();
    assert!(s.solve_batch(&[], 1).is_err());
    assert!(s.solve_batch(&[], usize::MAX).is_err());
    assert!(s.solve(&[C::ONE, C::from(f64::NAN)]).is_err());
    assert!(matches!(
        s.refactor_values(&[C::ONE, C::ONE, C::ONE]),
        Err(SolverError::SingularMatrix { .. })
    ));
    assert!(s.solve(&[C::ONE; 2]).is_err());
    s.refactor_values(&a.values).unwrap();
    check(
        &s.solve(&[C::ONE; 2]).unwrap(),
        &oracle(&a, Hermitian, &[C::ONE; 2]),
    );
    assert!(s.refactor_values(&a.values[1..]).is_err());
    assert!(s.stats().is_none());
    let mut wrong = a;
    wrong.row_idx[0] = usize::MAX;
    assert!(s.factor(&wrong).is_err());
}

#[test]
fn long_hermitian_chain_retains_sparse_storage() {
    let n = 12_000;
    let mut cp = vec![0];
    let mut ri = Vec::new();
    let mut values = Vec::new();
    let x: Vec<_> = (0..n)
        .map(|i| C::new((i % 5) as f64, (i % 7) as f64))
        .collect();
    let mut rhs = vec![C::ZERO; n];
    let edge = C::new(0.25, -0.5);
    for j in 0..n {
        let d = if j % 2 == 0 { 3.0 } else { -4.0 };
        ri.push(j);
        values.push(C::from(d));
        rhs[j] += x[j] * d;
        if j + 1 < n {
            ri.push(j + 1);
            values.push(edge);
            rhs[j] += x[j + 1] * edge.conj();
            rhs[j + 1] += x[j] * edge;
        }
        cp.push(ri.len());
    }
    let a = Matrix::from_lower_csc(n, cp, ri, values).unwrap();
    let mut s = ComplexSolver::new(
        Hermitian,
        SolverOptions {
            num_threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let stats = s.factor(&a).unwrap();
    assert!(stats.nnz_l < 10 * n && stats.max_front_size < 32);
    assert_eq!(
        stats.inertia,
        Some(Inertia {
            positive: n / 2,
            negative: n / 2,
            zero: 0
        })
    );
    check(&s.solve(&rhs).unwrap(), &x);
}

#[test]
fn cancellation_across_star_children_is_singular() {
    // Hub Schur complement equals k/7 - k*(1/7) in exact arithmetic.
    // These are integers, including the hub diagonal.
    for k in [7, 42, 63, 896, 3584] {
        let a = make(k + 1, |i, j| {
            if i == k {
                Some(C::from(if j == k { k as f64 / 7. } else { 1. }))
            } else {
                (i == j).then_some(C::from(7.))
            }
        });
        for kind in [Symmetric, Hermitian] {
            for scaling in [false, true] {
                for nemin in [1, 32] {
                    let mut solver = ComplexSolver::new(
                        kind,
                        SolverOptions {
                            num_threads: 1,
                            scaling,
                            nemin,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    let result = solver.factor(&a);
                    assert!(
                        matches!(result, Err(SolverError::SingularMatrix { .. })),
                        "k={k} {kind:?} scaling={scaling} nemin={nemin} {result:?}"
                    );
                }
            }
        }
    }
}

#[test]
fn symmetric_equilibration_polishes_small_rows() {
    let a = make(2, |i, j| {
        Some(C::from(match (i, j) {
            (0, 0) => 1e20,
            (1, 1) => 1e-16,
            _ => 1.,
        }))
    });
    for kind in [Symmetric, Hermitian] {
        let mut solver = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let stats = solver.factor(&a).unwrap();
        if kind == Hermitian {
            assert_eq!(stats.inertia.unwrap().positive, 2);
        }
        let x = solver.solve(&[C::from(1.01e10), C::from(1.01e-8)]).unwrap();
        assert!(
            (x[0].re / 1e-10 - 1.).abs() < 1e-13 && (x[1].re / 1e8 - 1.).abs() < 1e-13,
            "{x:?}"
        );
    }
}

#[test]
fn complex_division_preserves_normal_components() {
    let q = C::new(0., 1e-200) / C::new(1e-100, 1e-223);
    assert!((q.re / 1e-223 - 1.).abs() < 5e-15, "{q:?}");
    assert!((q.im / 1e-100 - 1.).abs() < 5e-15);
}

#[test]
fn finite_extreme_complex_entries_and_rows() {
    for scaling in [false, true] {
        let mut solver = ComplexSolver::new(
            Symmetric,
            SolverOptions {
                num_threads: 1,
                scaling,
                ..Default::default()
            },
        )
        .unwrap();
        let z = C::new(1.5e308, -1.5e308);
        let a = make(2, |i, j| (i != j).then_some(z));
        solver.factor(&a).unwrap();
        check(&solver.solve(&[z, -z]).unwrap(), &[-C::ONE, C::ONE]);
        let a = make(2, |i, j| {
            (i == j).then_some(C::from(if i == 0 { 1e200 } else { 1e-200 }))
        });
        solver.factor(&a).unwrap();
        let x = solver.solve(&[C::from(1e200), C::from(1e-50)]).unwrap();
        assert!((x[0].re - 1.).abs() < 1e-13 && (x[1].re / 1e150 - 1.).abs() < 1e-13);
    }
}

#[test]
fn disconnected_rank_loss_and_mixed_rhs_columns() {
    for kind in [Symmetric, Hermitian] {
        let mut solver = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                pivot_threshold: 0.5,
                small_pivot_tol: 0.,
                ..Default::default()
            },
        )
        .unwrap();
        let a = make(5, |i, j| {
            (i == j).then_some(C::from(if j % 2 == 0 { 0. } else { 1. }))
        });
        assert!(matches!(
            solver.factor(&a),
            Err(SolverError::SingularMatrix { zero_pivots: 3 })
        ));
        assert!(solver.stats().is_none());
        let d = [1., -2., 4., -8., 16.].map(C::from);
        solver.refactor_values(&d).unwrap();
        assert_eq!(solver.solve_batch(&[], 0).unwrap().len(), 0);
        let mut b = [C::ZERO; 15];
        b[5..10].copy_from_slice(&d);
        let mut expected = [C::ZERO; 15];
        expected[5..10].fill(C::ONE);
        std::thread::scope(|scope| {
            let other = scope.spawn(|| solver.solve_batch(&b, 3).unwrap());
            assert_eq!(solver.solve_batch(&b, 3).unwrap(), expected);
            assert_eq!(other.join().unwrap(), expected);
        });
    }
}

#[test]
fn unsupported_complex_modes_are_explicit_errors() {
    use native_hsl::{PivotStrategy, PrecisionMode};
    for opts in [
        SolverOptions {
            static_reg: 1e-10,
            ..Default::default()
        },
        SolverOptions {
            precision_mode: PrecisionMode::MixedFp32Auto,
            ..Default::default()
        },
        SolverOptions {
            pivot_strategy: PivotStrategy::BunchKaufman,
            ..Default::default()
        },
        SolverOptions {
            pivot_strategy: PivotStrategy::Rook,
            ..Default::default()
        },
    ] {
        assert!(ComplexSolver::new(Symmetric, opts).is_err());
    }
}

#[test]
fn cancellation_across_pair_children_and_a_nearby_full_rank_matrix() {
    // Every leaf contributes 1/7 only to the coupling between the hubs.
    // The two hub diagonals and all leaf diagonals are zero.
    for k in [56, 448] {
        let h = 2 * k;
        for shift in [0., 1e-10] {
            let a = make(h + 2, |i, j| {
                if j < h && j % 2 == 0 && i == j + 1 {
                    Some(7.0.into())
                } else if j < h && i == h + j % 2 {
                    Some(C::ONE)
                } else if j == h && i == h + 1 {
                    Some(((k as f64 / 7.) * (1. + shift)).into())
                } else {
                    None
                }
            });
            for kind in [Symmetric, Hermitian] {
                for scaling in [false, true] {
                    for nemin in [1, 32] {
                        let mut solver = ComplexSolver::new(
                            kind,
                            SolverOptions {
                                num_threads: 1,
                                nemin,
                                scaling,
                                ..Default::default()
                            },
                        )
                        .unwrap();
                        let result = solver.factor(&a);
                        if shift == 0. {
                            assert!(
                                matches!(
                                    result,
                                    Err(SolverError::SingularMatrix { zero_pivots: 2 })
                                ),
                                "k={k} {kind:?} scaling={scaling} nemin={nemin} {result:?}"
                            );
                        } else {
                            result.unwrap();
                            if kind == Hermitian {
                                assert_eq!(
                                    solver.stats().unwrap().inertia,
                                    Some(Inertia {
                                        positive: k + 1,
                                        negative: k + 1,
                                        zero: 0
                                    })
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn finite_complex_solutions_despite_overflow_in_products_and_partial_sums() {
    let overflow_product = make(2, |i, j| {
        Some(C::from(if i == 1 && j == 1 { 0.75e308 } else { 1.5e308 }))
    });
    let overflow_sum = make(3, |i, j| {
        (j == 0 || i == 2 && j == 2).then_some(C::from(1.2e308))
    });
    for kind in [Symmetric, Hermitian] {
        for scaling in [true, false] {
            let mut s = ComplexSolver::new(
                kind,
                SolverOptions {
                    scaling,
                    num_threads: 1,
                    ..Default::default()
                },
            )
            .unwrap();
            s.factor(&overflow_product).unwrap();
            check(
                &s.solve(&[C::ZERO, 1.125e308.into()]).unwrap(),
                &[1.5.into(), (-1.5).into()],
            );
            s.factor(&overflow_sum).unwrap();
            check(
                &s.solve(&[(-1.2e308).into(), 1.2e308.into(), C::ZERO])
                    .unwrap(),
                &[C::ONE, -C::ONE, -C::ONE],
            );
        }
    }
}

#[test]
fn complex_equilibration_does_not_drop_the_scaled_rhs() {
    let a = make(2, |i, j| {
        (j == 0).then_some(C::from(if i == 0 { 1e200 } else { 1. }))
    });
    for kind in [Symmetric, Hermitian] {
        let mut s = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        s.factor(&a).unwrap();
        for v in [1e-250, 1e-290] {
            let b = C::new(v, -v);
            let x = s.solve(&[b, C::ZERO]).unwrap();
            assert_eq!(x[0], C::ZERO);
            assert!((x[1] / b - C::ONE).norm() < 1e-14);
        }
    }
}

#[test]
fn equally_large_real_and_imaginary_roundoff_cannot_create_a_pivot() {
    // All entries are binary fractions and every row is already equilibrated.
    // For one hub the 3584 leaves sum to 2+2i. For two hubs each of 448
    // pairs contributes (1 +/- i)/448 to the off-diagonal Schur entry.
    for (kind, width, count, hub) in [
        (Symmetric, 1, 3584, C::new(2., 2.)),
        (Symmetric, 2, 448, C::new(1., 1.)),
        (Hermitian, 2, 448, C::new(1., -1.)),
    ] {
        let h = width * count;
        let (mut cp, mut ri, mut vals) = (vec![0], Vec::new(), Vec::new());
        for j in 0..h {
            if j % width == 0 {
                ri.push(j + width - 1);
                vals.push(C::new(0.875, -0.875));
            }
            ri.push(h + j % width);
            vals.push(C::from(width as f64 / 32.));
            cp.push(ri.len());
        }
        ri.push(h + width - 1);
        vals.push(hub);
        cp.resize(h + width + 1, ri.len());
        let mut a = Matrix::from_lower_csc(h + width, cp, ri, vals).unwrap();
        for nemin in [1, 32] {
            *a.values.last_mut().unwrap() = hub;
            let mut s = ComplexSolver::new(
                kind,
                SolverOptions {
                    num_threads: 1,
                    nemin,
                    ..Default::default()
                },
            )
            .unwrap();
            let result = s.factor(&a);
            assert!(
                matches!(result, Err(SolverError::SingularMatrix { zero_pivots }) if zero_pivots == width),
                "{kind:?} width={width} nemin={nemin} {result:?}"
            );
            *a.values.last_mut().unwrap() = hub + C::from(1e-10);
            s.factor(&a).unwrap();
        }
    }
}

#[test]
fn cancellation_can_surface_beyond_the_hub_pivot() {
    // Leaf contributions leave a hub block [-1/2] or [0,-1/2;-1/2,0].
    // The final triangle has diagonal 2 and off-diagonal 1/2, so the
    // three links from q to that triangle subtract another 1/4 at q.
    // The last scalar Schur pivot is exactly zero in all three cases.
    for (width, count, leaf, edge, hub) in [
        (1, 3584, C::new(0.875, -0.875), 1. / 32., C::new(1.5, 2.)),
        (1, 3584, C::from(0.875), 1. / 64., C::from(0.5)),
        (2, 448, C::from(0.875), 1. / 16., C::from(1.5)),
    ] {
        let p = width * count;
        let q = p + width;
        let n = q + 4;
        let (mut cp, mut ri, mut vals) = (vec![0], Vec::new(), Vec::new());
        for j in 0..p {
            if j % width == 0 {
                ri.push(j + width - 1);
                vals.push(leaf);
            }
            ri.push(p + j % width);
            vals.push(C::from(edge));
            cp.push(ri.len());
        }
        ri.push(q - 1);
        vals.push(hub);
        for _ in p..q {
            ri.push(q);
            vals.push(C::from(0.5));
            cp.push(ri.len());
        }
        let diag = vals.len();
        for j in q..n {
            for i in j..n {
                ri.push(i);
                vals.push(C::from(if j == i { 2. } else { 0.5 }));
            }
            cp.push(ri.len());
        }
        let mut a = Matrix::from_lower_csc(n, cp, ri, vals).unwrap();
        for kind in [Symmetric, Hermitian] {
            if kind == Hermitian && leaf.im != 0. {
                continue;
            }
            for ordering in [OrderingStrategy::Natural, OrderingStrategy::Auto] {
                for nemin in [1, 32] {
                    let mut solver = ComplexSolver::new(
                        kind,
                        SolverOptions {
                            ordering,
                            num_threads: 1,
                            nemin,
                            ..Default::default()
                        },
                    )
                    .unwrap();
                    a.values[diag] = C::from(0.25 - 0.5 * width as f64);
                    let result = solver.factor(&a);
                    assert!(
                        matches!(result, Err(SolverError::SingularMatrix { zero_pivots: 1 })),
                        "{kind:?} {leaf:?} width={width} {ordering:?} nemin={nemin} {result:?}"
                    );
                    a.values[diag] += C::from(1e-10);
                    solver.factor(&a).unwrap();
                }
            }
        }
    }
}

#[test]
fn cancelling_multiplier_paths_do_not_trigger_false_rank_loss() {
    // D consists of [1,-1] blocks. Consecutive block subdiagonals of
    // L are B = [4,-4;4,-4], for which B^2 and B D B^T both vanish.
    // L and L^-1 have uniformly bounded norm for arbitrarily long chains.
    let n = 128;
    let a = make(n, |i, j| {
        if i == j {
            Some(C::from(if j % 2 == 0 { 1. } else { -1. }))
        } else if i / 2 == j / 2 + 1 {
            Some(C::from(4.))
        } else {
            None
        }
    });
    let b = vec![C::ONE; n];
    for kind in [Symmetric, Hermitian] {
        let mut solver = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                ordering: OrderingStrategy::Natural,
                nemin: 1,
                scaling: false,
                ..Default::default()
            },
        )
        .unwrap();
        solver.factor(&a).unwrap();
        let x = solver.solve(&b).unwrap();
        check(&x, &oracle(&a, kind, &b));
    }
}

#[test]
fn tiny_divisor_ratio_and_wide_scaled_rhs() {
    // The true ratio d/c is around 1e-320. Rounding it before multiplying
    // by the numerator needlessly loses precision in a normal component.
    let z = C::new(0., 1e305) / C::new(1e15, 1e-305);
    assert!((z.re / 1e-30 - 1.).abs() < 5e-15, "{z:?}");
    assert!((z.im / 1e290 - 1.).abs() < 5e-15, "{z:?}");

    // Leading block [[0,1,0],[1,D,D],[0,D,D]]. Both x and b are finite,
    // but the first component of S*b without a common shift overflows.
    let d = C::from(2f64.powi(80));
    let large = C::from(2f64.powi(990));
    let a = Matrix::from_lower_csc(
        4,
        vec![0, 1, 3, 4, 5],
        vec![1, 1, 2, 2, 3],
        vec![C::ONE, d, d, d, C::ONE],
    )
    .unwrap();
    for kind in [Symmetric, Hermitian] {
        let mut s = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                ordering: OrderingStrategy::Natural,
                ..Default::default()
            },
        )
        .unwrap();
        s.factor(&a).unwrap();
        for exponent in [-960, -950, -945, -900] {
            let small = C::from(2f64.powi(exponent));
            let x = s.solve(&[large, C::ZERO, C::ZERO, small]).unwrap();
            assert_eq!(x[0], C::ZERO);
            assert!((x[1] / large - C::ONE).norm() < 1e-14);
            assert!((x[2] / large + C::ONE).norm() < 1e-14);
            assert_eq!(x[3], small);
        }
        // Now only the smaller scaled endpoint exceeds the usual range.
        let mut b = Matrix::from_lower_csc(
            3,
            vec![0, 2, 2, 3],
            vec![0, 1, 2],
            vec![C::from(2f64.powi(1000)), C::ONE, C::ONE],
        )
        .unwrap();
        s.factor(&b).unwrap();
        let tiny = C::from(2f64.powi(-580));
        let large = C::from(2f64.powi(945));
        assert_eq!(
            s.solve(&[tiny, C::ZERO, large]).unwrap(),
            vec![C::ZERO, tiny, large]
        );
        // Centering only to exponent 1023 leaves no room for a pivot
        // division by 1/2, even though all results are representable.
        b.values[2] = C::from(0.5);
        s.refactor_values(&b.values).unwrap();
        let wide = C::from(2f64.powi(980));
        assert_eq!(
            s.solve(&[tiny, C::ZERO, wide]).unwrap(),
            vec![C::ZERO, tiny, wide * 2.]
        );
    }
}

#[test]
fn one_unsolved_equation_cannot_hide_behind_a_valid_column() {
    let a =
        Matrix::from_lower_csc(2, vec![0, 1, 2], vec![0, 1], vec![C::from(1e308), C::ONE]).unwrap();
    let mut s = ComplexSolver::new(
        Hermitian,
        SolverOptions {
            num_threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    s.factor(&a).unwrap();
    let b = [C::ONE, C::ONE, C::from(1e-310), C::ONE];
    assert!(matches!(
        s.solve_batch(&b, 2),
        Err(SolverError::NumericFailure(_))
    ));
    assert_eq!(s.solve(&[C::ZERO, C::ONE]).unwrap(), vec![C::ZERO, C::ONE]);
}

#[test]
fn a_redundant_constraint_reports_only_one_zero_on_a_rescaled_path() {
    // All nonempty row maxima are one. The path has determinant 2^-60,
    // yet each off-diagonal coupling is at least 2^-10 in magnitude.
    for n in [9, 11] {
        for explicit in [false, true] {
            let a = make(n, |i, j| match (i, j) {
                (0, 0) | (10, 8) | (10, 9) | (10, 10) => Some(C::ONE),
                (10, 7) => Some(C::from(0.5)),
                (1, 0) | (3, 2) | (5, 4) => Some(C::new(0., 2_f64.powi(-10))),
                _ if i == j + 1 && i < 8 => Some(C::ONE),
                _ if explicit && i == j => Some(C::ZERO),
                _ => None,
            });
            for kind in [Symmetric, Hermitian] {
                let mut solver = ComplexSolver::new(
                    kind,
                    SolverOptions {
                        ordering: OrderingStrategy::Natural,
                        num_threads: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
                let result = solver.factor(&a);
                assert!(
                    matches!(result, Err(SolverError::SingularMatrix { zero_pivots: 1 })),
                    "{n} {explicit} {kind:?} {result:?}"
                );
                assert!(solver.stats().is_none());
            }
        }
    }
}

#[test]
fn one_numerical_zero_cannot_mask_a_structural_dependency() {
    // Exact rank is two. Eliminating the hub first can leave a rounded
    // residual in the Schur complement of the two leaves. An explicit
    // zero in a separate tree must not hide that missed dependency.
    let a = make(4, |i, j| match (i, j) {
        (0, 0) => Some(C::from(1. / 3.)),
        (1, 0) => Some(C::ONE),
        (2, 0) => Some(C::from(1. / 11.)),
        (3, 3) => Some(C::ZERO),
        _ => None,
    });
    for kind in [Symmetric, Hermitian] {
        for small_pivot_tol in [0., 1e-15] {
            let mut s = ComplexSolver::new(
                kind,
                SolverOptions {
                    ordering: OrderingStrategy::Natural,
                    num_threads: 1,
                    small_pivot_tol,
                    scaling: false,
                    ..Default::default()
                },
            )
            .unwrap();
            let outcome = s.factor(&a);
            assert!(
                matches!(outcome, Err(SolverError::SingularMatrix { zero_pivots: 2 }))
                    || (small_pivot_tol == 0.
                        && matches!(outcome, Err(SolverError::NumericFailure(_)))),
                "{kind:?} tol={small_pivot_tol} {outcome:?}"
            );
            assert!(s.stats().is_none());
        }
    }
}

#[test]
fn unit_row_maxima_can_hide_a_pair_on_both_factor_and_refactor() {
    // All four maxima stay close to one when the first three variables
    // are scaled down together. They all come from the same last column,
    // leaving a second independent pair more than 500 bits smaller.
    let w = make(4, |i, j| match (i, j) {
        (1, 0) | (2, 1) => Some(C::new(0., 0.25)),
        (2, 0) => Some(C::new(1., 1.)),
        (3, 0) => Some(C::new(0., 0.5)),
        (3, 1) => Some(C::new(1., -1.)),
        (3, 2) => Some(C::new(0., -0.25)),
        _ => None,
    });
    let rhs: Vec<_> = (0..12)
        .map(|k| C::new(1. + k as f64, 1. - 0.5 * k as f64))
        .collect();
    for kind in [Symmetric, Hermitian] {
        let expected = rhs
            .chunks_exact(4)
            .flat_map(|b| oracle(&w, kind, b))
            .collect::<Vec<_>>();
        let mut solver = ComplexSolver::new(
            kind,
            SolverOptions {
                ordering: OrderingStrategy::Natural,
                pivot_threshold: 0.5,
                num_threads: 1,
                max_ir_steps: 0,
                ..Default::default()
            },
        )
        .unwrap();
        for (step, exponents) in [
            [-300, -300, -300, 300],
            [0; 4],
            [-26, -26, -26, 26],
            [-40, -40, -40, 40],
            [250, -220, 250, -220],
        ]
        .into_iter()
        .enumerate()
        {
            let d = exponents.map(|e| 2_f64.powi(e));
            let mut a = w.clone();
            for j in 0..4 {
                for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                    a.values[p] = a.values[p] * d[j] * d[a.row_idx[p]];
                }
            }
            let stats = if step == 0 {
                solver.factor(&a)
            } else {
                solver.refactor_values(&a.values)
            }
            .unwrap();
            assert_eq!(
                stats.inertia,
                (kind == Hermitian).then_some(Inertia {
                    positive: 2,
                    negative: 2,
                    zero: 0
                })
            );
            let boost = [1., 2_f64.powi(200), 2_f64.powi(-200)];
            let b = rhs
                .iter()
                .enumerate()
                .map(|(i, &r)| r * d[i % 4] * boost[i / 4])
                .collect::<Vec<_>>();
            let mut x = solver.solve_batch(&b, 3).unwrap();
            for (i, z) in x.iter_mut().enumerate() {
                *z = *z * d[i % 4] / boost[i / 4];
            }
            check(&x, &expected);
        }
    }
}

#[test]
fn scaled_saddle_preserves_pivots_at_half_the_mantissa_width() {
    // At span 26 the whole coefficient range is only 52 bits.
    // The primal Schur complement can still fall below the pivot test.
    let w = make(3, |i, j| match (i, j) {
        (0, 0) | (2, 1) => Some(C::ONE),
        (1, 1) => Some(C::new(2., 0.)),
        (2, 0) => Some(C::new(0., 1.)),
        _ => None,
    });
    let b = [C::new(2., 1.), C::new(4., -1.), C::new(3., -1.)];
    for kind in [Symmetric, Hermitian] {
        let exact = oracle(&w, kind, &b);
        let mut solver = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                max_ir_steps: 0,
                ordering: OrderingStrategy::Natural,
                ..Default::default()
            },
        )
        .unwrap();
        for (step, span) in [26, 300, 0, 26].into_iter().enumerate() {
            let d = [-span, -span, span].map(|p| 2_f64.powi(p));
            let mut a = w.clone();
            for j in 0..3 {
                for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                    a.values[p] = a.values[p] * d[j] * d[a.row_idx[p]];
                }
            }
            if step == 0 {
                solver.factor(&a).unwrap();
            } else {
                solver.refactor_values(&a.values).unwrap();
            }
            let rhs = std::array::from_fn::<_, 3, _>(|i| b[i] * d[i]);
            let mut x = solver.solve(&rhs).unwrap();
            for i in 0..3 {
                x[i] = x[i] * d[i];
            }
            check(&x, &exact);
        }
    }
}

#[test]
fn log_scaling_retains_a_full_set_of_exchange_pivots() {
    // Eleven dominant pairs with several weak links between them.
    // The smaller links matter to the fit of the logarithms. An
    // unconstrained fit can suppress a matched edge by hundreds of bits.
    let mut d = [1.; 22];
    for (i, p) in [
        (2, 200),
        (5, 100),
        (6, 300),
        (10, -100),
        (18, 200),
        (21, -200),
    ] {
        d[i] = 2_f64.powi(p);
    }
    let mut rhs = [C::ZERO; 22];
    let expected = C::new(1., 0.25);
    let a = make(22, |i, j| {
        let p = match (i, j) {
            _ if i == j => return Some(C::ZERO),
            (9, 8)
            | (10, 0)
            | (11, 1)
            | (12, 7)
            | (13, 4)
            | (16, 3)
            | (17, 5)
            | (18, 14)
            | (19, 15)
            | (20, 2)
            | (21, 6) => 0,
            (8, 6)
            | (12, 2)
            | (13, 3)
            | (13, 5)
            | (16, 6)
            | (19, 10)
            | (20, 15)
            | (20, 18)
            | (21, 0) => -5,
            (9, 1) | (9, 7) | (18, 6) => -230,
            _ => return None,
        };
        let v = 1.1 * 2_f64.powi(p);
        rhs[i] += expected * v;
        rhs[j] += expected * v;
        Some(C::from(v * d[i] * d[j]))
    });
    let mut solver = ComplexSolver::new(
        Hermitian,
        SolverOptions {
            ordering: OrderingStrategy::Amd,
            nemin: 6,
            pivot_threshold: 0.5,
            max_ir_steps: 0,
            num_threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    let st = solver.factor(&a).unwrap();
    assert_eq!(
        st.inertia,
        Some(Inertia {
            positive: 11,
            negative: 11,
            zero: 0
        })
    );
    for i in 0..22 {
        rhs[i] = rhs[i] * d[i];
    }
    let mut x = solver.solve(&rhs).unwrap();
    for i in 0..22 {
        x[i] = x[i] * d[i];
    }
    check(&x, &[expected; 22]);
}
