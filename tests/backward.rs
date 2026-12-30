use native_hsl::ffi::{
    NATIVE_HSL_COMPLEX_HERMITIAN, NATIVE_HSL_COMPLEX_SYMMETRIC, NATIVE_HSL_ERR_INVALID_ARGS,
    NATIVE_HSL_ERR_SINGULAR, NATIVE_HSL_OK, NativeHslComplexHandle, NativeHslHandle,
    NativeHslOptions, native_hsl_backward, native_hsl_create, native_hsl_default_options,
    native_hsl_destroy, native_hsl_factor_csc, native_hsl_solve, native_hsl_z_backward,
    native_hsl_z_create, native_hsl_z_destroy, native_hsl_z_factor_csc, native_hsl_z_inv_diag,
    native_hsl_z_refactor_values, native_hsl_z_selected_inv, native_hsl_z_solve,
};
use native_hsl::{
    Complex64 as C, ComplexCscMatrix, ComplexMatrixType, ComplexSolver, NativeHslSolver,
    OrderingStrategy, SolverError, SolverOptions, SymCscMatrix,
};

fn build_real_sym(n: usize, mut f: impl FnMut(usize, usize) -> Option<f64>) -> SymCscMatrix {
    let mut cp = vec![0];
    let mut ri = Vec::new();
    let mut vals = Vec::new();
    for j in 0..n {
        for i in j..n {
            if let Some(v) = f(i, j) {
                ri.push(i);
                vals.push(v);
            }
        }
        cp.push(ri.len());
    }
    SymCscMatrix::from_lower_csc(n, cp, ri, vals).unwrap()
}

fn build_complex_sym(n: usize, mut f: impl FnMut(usize, usize) -> Option<C>) -> ComplexCscMatrix {
    let mut cp = vec![0];
    let mut ri = Vec::new();
    let mut vals = Vec::new();
    for j in 0..n {
        for i in j..n {
            if let Some(v) = f(i, j) {
                ri.push(i);
                vals.push(v);
            }
        }
        cp.push(ri.len());
    }
    ComplexCscMatrix::from_lower_csc(n, cp, ri, vals).unwrap()
}

// Non-linear scalar loss L(x) = sum_i (0.5 * w_i * x_i^2 + c_i * sin(x_i))
fn real_loss_and_grad(x: &[f64]) -> (f64, Vec<f64>) {
    let mut loss = 0.0;
    let mut grad = Vec::with_capacity(x.len());
    for (i, &xi) in x.iter().enumerate() {
        let w = 0.7 + 0.13 * ((i % 7) as f64);
        let c = -0.4 + 0.19 * ((i % 5) as f64);
        loss += 0.5 * w * xi * xi + c * xi.sin();
        grad.push(w * xi + c * xi.cos());
    }
    (loss, grad)
}

fn check_real_fd(a: &SymCscMatrix, b: &[f64], opts: SolverOptions) -> (f64, f64) {
    let mut solver = NativeHslSolver::new(opts.clone());
    solver.factor(a).unwrap();
    let numeric_ptr_before = solver.numeric().unwrap() as *const _ as usize;
    let factor_ms_before = solver.stats().unwrap().factor_ms;
    let x = solver.solve(b).unwrap();
    let (_, grad_x) = real_loss_and_grad(&x);
    let (grad_a, grad_b) = solver.backward(&x, &grad_x).unwrap();
    // Verify backward reused the exact existing factorization (zero extra factorizations).
    assert_eq!(
        solver.numeric().unwrap() as *const _ as usize,
        numeric_ptr_before
    );
    assert_eq!(solver.stats().unwrap().factor_ms, factor_ms_before);

    let eps = 5e-4;
    let mut fd_solver = NativeHslSolver::new(opts);
    fd_solver.factor(a).unwrap();

    let scale_b = grad_b
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let mut max_rel_b = 0.0_f64;
    let mut b_pert = b.to_vec();
    for i in 0..b.len() {
        let orig = b_pert[i];
        let mut eval = |delta: f64| -> f64 {
            b_pert[i] = orig + delta;
            real_loss_and_grad(&fd_solver.solve(&b_pert).unwrap()).0
        };
        let fd =
            (8.0 * (eval(eps) - eval(-eps)) - (eval(2.0 * eps) - eval(-2.0 * eps))) / (12.0 * eps);
        b_pert[i] = orig;
        let denom = fd.abs().max(grad_b[i].abs()).max(1e-2 * scale_b);
        let rel = (grad_b[i] - fd).abs() / denom;
        assert!(
            rel < 1e-9,
            "grad_b[{i}] mismatch: analytic={} fd={fd} rel={rel:e}",
            grad_b[i]
        );
        max_rel_b = max_rel_b.max(rel);
    }

    let scale_a = grad_a
        .iter()
        .map(|v| v.abs())
        .fold(0.0_f64, f64::max)
        .max(1.0);
    let mut max_rel_a = 0.0_f64;
    let mut vals_pert = a.values.clone();
    for p in 0..a.values.len() {
        let orig = vals_pert[p];
        let mut eval = |delta: f64| -> f64 {
            vals_pert[p] = orig + delta;
            fd_solver.refactor_values(&vals_pert).unwrap();
            real_loss_and_grad(&fd_solver.solve(b).unwrap()).0
        };
        let fd =
            (8.0 * (eval(eps) - eval(-eps)) - (eval(2.0 * eps) - eval(-2.0 * eps))) / (12.0 * eps);
        vals_pert[p] = orig;
        let denom = fd.abs().max(grad_a[p].abs()).max(1e-2 * scale_a);
        let rel = (grad_a[p] - fd).abs() / denom;
        assert!(
            rel < 1e-9,
            "grad_a[{p}] mismatch: analytic={} fd={fd} rel={rel:e}",
            grad_a[p]
        );
        max_rel_a = max_rel_a.max(rel);
    }
    (max_rel_a, max_rel_b)
}

#[test]
fn real_symmetric_indefinite_backward_finite_differences() {
    // 1. Indefinite saddle-point matrix with zero diagonals (forces 2x2 & delayed pivots)
    let h = 10;
    let n = 2 * h;
    let saddle = build_real_sym(n, |i, j| {
        if j < h {
            if i == j {
                Some(0.0)
            } else if i == j + h {
                Some(1.5 + 0.1 * j as f64)
            } else if i == j + h + 1 {
                Some(-0.25)
            } else {
                None
            }
        } else if i == j {
            Some(2.0 + 0.15 * (j - h) as f64)
        } else if i == j + 1 {
            Some(0.3)
        } else {
            None
        }
    });
    let b_saddle: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.7 + 0.2).cos()).collect();

    // 2. General sparse indefinite symmetric matrix
    let m = 24;
    let indef = build_real_sym(m, |i, j| {
        if i == j {
            Some(if i % 3 == 0 { -3.2 } else { 4.1 } + 0.05 * i as f64)
        } else if i == j + 1 {
            Some(-0.85)
        } else if i == j + 4 {
            Some(0.42)
        } else if (i * 7 + j * 13) % 23 == 0 {
            Some(-0.18)
        } else {
            None
        }
    });
    let b_indef: Vec<f64> = (0..m).map(|i| ((i as f64) * 0.5).sin() + 0.3).collect();

    let mut worst_a = 0.0_f64;
    let mut worst_b = 0.0_f64;
    for (mat, rhs) in [(&saddle, &b_saddle), (&indef, &b_indef)] {
        for ordering in [OrderingStrategy::Natural, OrderingStrategy::Amd] {
            for scaling in [false, true] {
                let (ra, rb) = check_real_fd(
                    mat,
                    rhs,
                    SolverOptions {
                        ordering,
                        scaling,
                        num_threads: 1,
                        ..Default::default()
                    },
                );
                worst_a = worst_a.max(ra);
                worst_b = worst_b.max(rb);
            }
        }
    }
    eprintln!("native-hsl real backward FD: worst_rel_a={worst_a:e}, worst_rel_b={worst_b:e}");
}

// Real-valued loss on complex vector: L(x) = sum_i (w_i * |x_i|^2 + Re(conj(c_i) * x_i))
// Euclidean / PyTorch Wirtinger gradient: dL/d(Re x_i) + i * dL/d(Im x_i) = 2 * w_i * x_i + c_i
fn complex_loss_and_grad(x: &[C]) -> (f64, Vec<C>) {
    let mut loss = 0.0;
    let mut grad = Vec::with_capacity(x.len());
    for (i, &xi) in x.iter().enumerate() {
        let w = 0.6 + 0.11 * ((i % 5) as f64);
        let c = C::new(
            -0.3 + 0.17 * ((i % 4) as f64),
            0.25 - 0.13 * ((i % 3) as f64),
        );
        loss += w * (xi.re * xi.re + xi.im * xi.im) + (c.conj() * xi).re;
        grad.push(xi * (2.0 * w) + c);
    }
    (loss, grad)
}

#[test]
fn complex_symmetric_and_hermitian_backward_finite_differences() {
    let n = 14;
    let eps = 1e-4;
    for kind in [ComplexMatrixType::Symmetric, ComplexMatrixType::Hermitian] {
        let a = build_complex_sym(n, |i, j| {
            if i == j {
                let re = if i % 2 == 0 { 3.5 } else { -2.8 };
                let im = if kind == ComplexMatrixType::Hermitian {
                    0.0
                } else {
                    0.6 - 0.1 * ((i % 4) as f64)
                };
                Some(C::new(re, im))
            } else if i == j + 1 {
                Some(C::new(-0.4, 0.55))
            } else if i == j + 3 {
                Some(C::new(0.22, -0.31))
            } else {
                None
            }
        });
        let b: Vec<C> = (0..n)
            .map(|i| C::new((i as f64 * 0.6).cos(), (i as f64 * 0.9).sin()))
            .collect();
        let mut solver = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        solver.factor(&a).unwrap();
        let x = solver.solve(&b).unwrap();
        let (_, grad_x) = complex_loss_and_grad(&x);
        let (grad_a, grad_b) = solver.backward(&x, &grad_x).unwrap();

        let mut max_rel_b = 0.0_f64;
        let mut b_pert = b.clone();
        for i in 0..n {
            let orig = b_pert[i];
            let mut eval = |delta: C| -> f64 {
                b_pert[i] = orig + delta;
                complex_loss_and_grad(&solver.solve(&b_pert).unwrap()).0
            };
            let fd_re = (8.0 * (eval(C::new(eps, 0.0)) - eval(C::new(-eps, 0.0)))
                - (eval(C::new(2.0 * eps, 0.0)) - eval(C::new(-2.0 * eps, 0.0))))
                / (12.0 * eps);
            let fd_im = (8.0 * (eval(C::new(0.0, eps)) - eval(C::new(0.0, -eps)))
                - (eval(C::new(0.0, 2.0 * eps)) - eval(C::new(0.0, -2.0 * eps))))
                / (12.0 * eps);
            b_pert[i] = orig;

            let fd = C::new(fd_re, fd_im);
            let rel = (grad_b[i] - fd).norm() / fd.norm().max(grad_b[i].norm()).max(1e-12);
            assert!(
                rel < 1e-9,
                "{kind:?} grad_b[{i}] mismatch: analytic={:?} fd={fd:?} rel={rel:e}",
                grad_b[i]
            );
            max_rel_b = max_rel_b.max(rel);
        }

        let mut max_rel_a = 0.0_f64;
        let mut vals_pert = a.values.clone();
        let mut fd_solver = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        fd_solver.factor(&a).unwrap();
        for j in 0..n {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                let orig = vals_pert[p];
                let mut eval = |delta: C| -> f64 {
                    vals_pert[p] = orig + delta;
                    fd_solver.refactor_values(&vals_pert).unwrap();
                    complex_loss_and_grad(&fd_solver.solve(&b).unwrap()).0
                };
                let fd_re = (8.0 * (eval(C::new(eps, 0.0)) - eval(C::new(-eps, 0.0)))
                    - (eval(C::new(2.0 * eps, 0.0)) - eval(C::new(-2.0 * eps, 0.0))))
                    / (12.0 * eps);

                let fd_im = if kind == ComplexMatrixType::Hermitian && i == j {
                    assert_eq!(grad_a[p].im, 0.0);
                    0.0
                } else {
                    (8.0 * (eval(C::new(0.0, eps)) - eval(C::new(0.0, -eps)))
                        - (eval(C::new(0.0, 2.0 * eps)) - eval(C::new(0.0, -2.0 * eps))))
                        / (12.0 * eps)
                };
                vals_pert[p] = orig;

                let fd = C::new(fd_re, fd_im);
                let rel = (grad_a[p] - fd).norm() / fd.norm().max(grad_a[p].norm()).max(1e-12);
                assert!(
                    rel < 1e-9,
                    "{kind:?} grad_a[{p}] ({i},{j}) mismatch: analytic={:?} fd={fd:?} rel={rel:e}",
                    grad_a[p]
                );
                max_rel_a = max_rel_a.max(rel);
            }
        }
        eprintln!(
            "native-hsl complex {kind:?} backward FD: worst_rel_a={max_rel_a:e}, worst_rel_b={max_rel_b:e}"
        );
    }
}

#[test]
fn real_c_abi_backward_aliasing_and_optional_outputs() {
    let a = build_real_sym(6, |i, j| {
        if i == j {
            Some(if i % 2 == 0 { 3.0 } else { -2.5 })
        } else if i == j + 1 {
            Some(0.6)
        } else {
            None
        }
    });
    let n = a.n as i64;
    let nnz = a.values.len() as i64;
    let cp: Vec<i64> = a.col_ptr.iter().map(|&v| v as i64).collect();
    let ri: Vec<i64> = a.row_idx.iter().map(|&v| v as i64).collect();
    let b = [1.0, -0.5, 2.0, 0.3, -1.2, 0.8];

    // Rust reference
    let mut ref_solver = NativeHslSolver::new(SolverOptions {
        num_threads: 1,
        ..Default::default()
    });
    ref_solver.factor(&a).unwrap();
    let x_ref = ref_solver.solve(&b).unwrap();
    let (_, gx) = real_loss_and_grad(&x_ref);
    let (ga_ref, gb_ref) = ref_solver.backward(&x_ref, &gx).unwrap();

    unsafe {
        let mut opts = NativeHslOptions::default();
        assert_eq!(native_hsl_default_options(&mut opts), NATIVE_HSL_OK);
        opts.num_threads = 1;
        let mut h: *mut NativeHslHandle = std::ptr::null_mut();
        assert_eq!(native_hsl_create(&opts, &mut h), NATIVE_HSL_OK);
        assert_eq!(
            native_hsl_factor_csc(h, n, cp.as_ptr(), ri.as_ptr(), a.values.as_ptr()),
            NATIVE_HSL_OK
        );
        let mut x = vec![0.0; a.n];
        assert_eq!(
            native_hsl_solve(h, n, b.as_ptr(), x.as_mut_ptr()),
            NATIVE_HSL_OK
        );

        // 1. Both outputs, with grad_b aliasing grad_x
        let mut ga = vec![0.0; a.values.len()];
        let mut gb = gx.clone();
        assert_eq!(
            native_hsl_backward(
                h,
                n,
                nnz,
                x.as_ptr(),
                gb.as_ptr(),
                ga.as_mut_ptr(),
                gb.as_mut_ptr()
            ),
            NATIVE_HSL_OK
        );
        for (u, v) in ga.iter().zip(&ga_ref) {
            assert!((u - v).abs() < 1e-13);
        }
        for (u, v) in gb.iter().zip(&gb_ref) {
            assert!((u - v).abs() < 1e-13);
        }

        // 2. grad_b only (grad_a_vals = NULL, x = NULL allowed)
        let mut gb_only = vec![0.0; a.n];
        assert_eq!(
            native_hsl_backward(
                h,
                n,
                0,
                std::ptr::null(),
                gx.as_ptr(),
                std::ptr::null_mut(),
                gb_only.as_mut_ptr()
            ),
            NATIVE_HSL_OK
        );
        for (u, v) in gb_only.iter().zip(&gb_ref) {
            assert!((u - v).abs() < 1e-13);
        }

        // 3. grad_a_vals only (grad_b = NULL)
        let mut ga_only = vec![0.0; a.values.len()];
        assert_eq!(
            native_hsl_backward(
                h,
                n,
                nnz,
                x.as_ptr(),
                gx.as_ptr(),
                ga_only.as_mut_ptr(),
                std::ptr::null_mut()
            ),
            NATIVE_HSL_OK
        );
        for (u, v) in ga_only.iter().zip(&ga_ref) {
            assert!((u - v).abs() < 1e-13);
        }

        // 4. Invalid args rejected
        assert_eq!(
            native_hsl_backward(
                h,
                n,
                nnz - 1,
                x.as_ptr(),
                gx.as_ptr(),
                ga_only.as_mut_ptr(),
                gb_only.as_mut_ptr()
            ),
            NATIVE_HSL_ERR_INVALID_ARGS
        );
        assert_eq!(native_hsl_destroy(h), NATIVE_HSL_OK);
    }
}

#[test]
fn complex_zero_diagonal_onehot_solve_and_backward_no_false_rejection() {
    // 4x4 zero-diagonal Hermitian reproducer (cond ~ 3.7): exact solution of A w = e_1
    // has w[1] = w[3] = 0, so row 0 and row 2 have componentwise denominators at O(eps).
    let herm = build_complex_sym(4, |i, j| match (i, j) {
        (0, 0) | (1, 1) | (2, 2) | (3, 3) => Some(C::ZERO),
        (1, 0) => Some(C::new(-0.2, -0.7)),
        (3, 0) => Some(C::new(1.2, -1.9)),
        (2, 1) => Some(C::new(-1.2, 0.6)),
        (3, 1) => Some(C::new(-0.6, -1.6)),
        (3, 2) => Some(C::new(-1.2, 1.7)),
        _ => None,
    });
    let b = [C::ONE; 4];
    for kind in [ComplexMatrixType::Hermitian, ComplexMatrixType::Symmetric] {
        let mut solver = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        solver.factor(&herm).unwrap();
        let x = solver.solve(&b).unwrap();
        for k in 0..4 {
            let mut g = [C::ZERO; 4];
            g[k] = C::ONE;
            let (ga, w) = solver.backward(&x, &g).unwrap();
            assert!(ga.iter().all(|z| z.is_finite()));
            // Verify A^H w == g directly.
            let mut ah_w = [C::ZERO; 4];
            for j in 0..4 {
                for p in herm.col_ptr[j]..herm.col_ptr[j + 1] {
                    let i = herm.row_idx[p];
                    let v = herm.values[p];
                    // A^H[j, i] = conj(A[i, j]), and for i != j, A[j, i] = star(v) => A^H[i, j] = conj(star(v)).
                    ah_w[j] += v.conj() * w[i];
                    if i != j {
                        let upper = if kind == ComplexMatrixType::Hermitian {
                            v
                        } else {
                            v.conj()
                        };
                        ah_w[i] += upper * w[j];
                    }
                }
            }
            let max_res = ah_w
                .iter()
                .zip(&g)
                .map(|(u, v)| (*u - *v).norm())
                .fold(0.0_f64, f64::max);
            assert!(max_res < 1e-14, "{kind:?} k={k} residual {max_res:e}");
        }
    }

    // A genuinely unsolved decoupled row (underflowed component) must still be rejected.
    let decoupled = build_complex_sym(2, |i, j| match (i, j) {
        (0, 0) => Some(C::from(1e308)),
        (1, 1) => Some(C::ONE),
        _ => None,
    });
    let mut s = ComplexSolver::new(
        ComplexMatrixType::Hermitian,
        SolverOptions {
            num_threads: 1,
            ..Default::default()
        },
    )
    .unwrap();
    s.factor(&decoupled).unwrap();
    assert!(matches!(
        s.solve(&[C::from(1e-310), C::ONE]),
        Err(SolverError::NumericFailure(_))
    ));
}

#[test]
fn complex_c_abi_backward_skips_unrequested_grad_a_and_supports_aliasing() {
    let cp = [0_i64, 1];
    let ri = [0_i64];
    let vals = [C::ONE];
    for kind in [NATIVE_HSL_COMPLEX_SYMMETRIC, NATIVE_HSL_COMPLEX_HERMITIAN] {
        unsafe {
            let mut opts = NativeHslOptions::default();
            assert_eq!(native_hsl_default_options(&mut opts), NATIVE_HSL_OK);
            opts.num_threads = 1;
            let mut h: *mut NativeHslComplexHandle = std::ptr::null_mut();
            assert_eq!(native_hsl_z_create(kind, &opts, &mut h), NATIVE_HSL_OK);
            assert_eq!(
                native_hsl_z_factor_csc(h, 1, cp.as_ptr(), ri.as_ptr(), vals.as_ptr()),
                NATIVE_HSL_OK
            );

            // Supplying x = 1e200 with grad_x = 1e150 would overflow -w * conj(x) if grad_a were computed,
            // so grad_a_vals = NULL must skip reading x and skip the matrix gradient completely.
            let x_huge = [C::from(1e200)];
            let gx_huge = [C::from(1e150)];
            let mut gb = [C::ZERO];
            assert_eq!(
                native_hsl_z_backward(
                    h,
                    1,
                    1,
                    std::ptr::null(),
                    gx_huge.as_ptr(),
                    std::ptr::null_mut(),
                    gb.as_mut_ptr()
                ),
                NATIVE_HSL_OK
            );
            assert_eq!(gb[0], gx_huge[0]);

            gb[0] = C::ZERO;
            assert_eq!(
                native_hsl_z_backward(
                    h,
                    1,
                    1,
                    x_huge.as_ptr(),
                    gx_huge.as_ptr(),
                    std::ptr::null_mut(),
                    gb.as_mut_ptr()
                ),
                NATIVE_HSL_OK
            );
            assert_eq!(gb[0], gx_huge[0]);

            // Aliasing: grad_b == x and grad_b == grad_x
            let x_orig = C::new(3.0, 5.0);
            let gx_orig = C::new(2.0, 3.0);
            let expected_ga = if kind == NATIVE_HSL_COMPLEX_HERMITIAN {
                C::new(-(gx_orig * x_orig.conj()).re, 0.0)
            } else {
                -(gx_orig * x_orig.conj())
            };

            let mut x_alias = [x_orig];
            let mut ga = [C::ZERO];
            assert_eq!(
                native_hsl_z_backward(
                    h,
                    1,
                    1,
                    x_alias.as_ptr(),
                    [gx_orig].as_ptr(),
                    ga.as_mut_ptr(),
                    x_alias.as_mut_ptr()
                ),
                NATIVE_HSL_OK
            );
            assert!((ga[0] - expected_ga).norm() < 1e-13);
            assert!((x_alias[0] - gx_orig).norm() < 1e-13);

            let mut gx_alias = [gx_orig];
            ga[0] = C::ZERO;
            assert_eq!(
                native_hsl_z_backward(
                    h,
                    1,
                    1,
                    [x_orig].as_ptr(),
                    gx_alias.as_ptr(),
                    ga.as_mut_ptr(),
                    gx_alias.as_mut_ptr()
                ),
                NATIVE_HSL_OK
            );
            assert!((ga[0] - expected_ga).norm() < 1e-13);
            assert!((gx_alias[0] - gx_orig).norm() < 1e-13);

            assert_eq!(native_hsl_z_destroy(h), NATIVE_HSL_OK);
        }
    }
}

#[test]
fn complex_c_abi_failed_factor_clears_stale_analysis_state() {
    unsafe {
        let mut opts = NativeHslOptions::default();
        assert_eq!(native_hsl_default_options(&mut opts), NATIVE_HSL_OK);
        opts.num_threads = 1;
        let mut h: *mut NativeHslComplexHandle = std::ptr::null_mut();
        assert_eq!(
            native_hsl_z_create(NATIVE_HSL_COMPLEX_HERMITIAN, &opts, &mut h),
            NATIVE_HSL_OK
        );

        // Step 1: Factor a valid 6x6 diagonal Hermitian matrix (nnz = 6).
        let cp6 = [0_i64, 1, 2, 3, 4, 5, 6];
        let ri6 = [0_i64, 1, 2, 3, 4, 5];
        let vals6 = [C::from(2.0); 6];
        assert_eq!(
            native_hsl_z_factor_csc(h, 6, cp6.as_ptr(), ri6.as_ptr(), vals6.as_ptr()),
            NATIVE_HSL_OK
        );

        // Step 2: Call factor_csc with a failing 3x3 matrix having the same nnz = 6
        // (singular / invalid Hermitian imaginary diagonal). This must clear the prior
        // 6x6 analysis so a follow-up refactor_values(nnz=6) cannot resurrect the 6x6
        // analysis under n=3 and write 6 elements into a 3-element caller buffer.
        let cp3 = [0_i64, 3, 5, 6];
        let ri3 = [0_i64, 1, 2, 1, 2, 2];
        let bad_vals3 = [
            C::new(1.0, 1.0), // invalid imaginary diagonal for Hermitian
            C::ZERO,
            C::ZERO,
            C::ONE,
            C::ZERO,
            C::ONE,
        ];
        assert_eq!(
            native_hsl_z_factor_csc(h, 3, cp3.as_ptr(), ri3.as_ptr(), bad_vals3.as_ptr()),
            NATIVE_HSL_ERR_INVALID_ARGS
        );

        // refactor_values must now fail (no stale analysis retained).
        assert_eq!(
            native_hsl_z_refactor_values(h, 6, vals6.as_ptr()),
            NATIVE_HSL_ERR_INVALID_ARGS
        );

        // Queries with a guarded 3-element buffer must fail and leave sentinels untouched.
        let sentinel = C::new(7.25e33, -7.25e33);
        let mut guard = [sentinel; 10];
        assert_eq!(
            native_hsl_z_inv_diag(h, 3, guard[2..].as_mut_ptr()),
            NATIVE_HSL_ERR_INVALID_ARGS
        );
        assert_eq!(
            native_hsl_z_solve(h, 3, vals6.as_ptr(), guard[2..].as_mut_ptr()),
            NATIVE_HSL_ERR_INVALID_ARGS
        );
        let mut nnz_out = -1_i64;
        assert_eq!(
            native_hsl_z_selected_inv(
                h,
                3,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut nnz_out
            ),
            NATIVE_HSL_ERR_INVALID_ARGS
        );
        assert_eq!(
            native_hsl_z_backward(
                h,
                3,
                6,
                vals6.as_ptr(),
                vals6.as_ptr(),
                std::ptr::null_mut(),
                guard[2..].as_mut_ptr()
            ),
            NATIVE_HSL_ERR_INVALID_ARGS
        );
        assert!(guard.iter().all(|&z| z == sentinel));

        // Also test failing singular factor_csc clears analysis cleanly.
        assert_eq!(
            native_hsl_z_factor_csc(h, 6, cp6.as_ptr(), ri6.as_ptr(), vals6.as_ptr()),
            NATIVE_HSL_OK
        );
        let singular3 = [C::ZERO; 6];
        assert_eq!(
            native_hsl_z_factor_csc(h, 3, cp3.as_ptr(), ri3.as_ptr(), singular3.as_ptr()),
            NATIVE_HSL_ERR_SINGULAR
        );
        assert_eq!(
            native_hsl_z_refactor_values(h, 6, vals6.as_ptr()),
            NATIVE_HSL_ERR_INVALID_ARGS
        );

        // Fresh valid factorization restores the handle cleanly.
        let good3 = [
            C::from(4.0),
            C::ZERO,
            C::ZERO,
            C::from(4.0),
            C::ZERO,
            C::from(4.0),
        ];
        assert_eq!(
            native_hsl_z_factor_csc(h, 3, cp3.as_ptr(), ri3.as_ptr(), good3.as_ptr()),
            NATIVE_HSL_OK
        );
        let mut diag3 = [C::ZERO; 3];
        assert_eq!(
            native_hsl_z_inv_diag(h, 3, diag3.as_mut_ptr()),
            NATIVE_HSL_OK
        );
        for d in diag3 {
            assert!((d - C::from(0.25)).norm() < 1e-14);
        }

        assert_eq!(native_hsl_z_destroy(h), NATIVE_HSL_OK);
    }
}
