use std::time::Instant;

use ComplexMatrixType::{Hermitian, Symmetric};
use native_hsl::ffi::{
    NATIVE_HSL_COMPLEX_HERMITIAN, NATIVE_HSL_COMPLEX_SYMMETRIC, NATIVE_HSL_ERR_INVALID_ARGS,
    NATIVE_HSL_OK, NativeHslComplex64, NativeHslComplexHandle, NativeHslOptions, NativeHslStats,
    native_hsl_default_options, native_hsl_z_backward, native_hsl_z_create, native_hsl_z_destroy,
    native_hsl_z_factor_csc, native_hsl_z_get_stats, native_hsl_z_inv_diag,
    native_hsl_z_refactor_values, native_hsl_z_selected_inv, native_hsl_z_solve,
};
use native_hsl::{
    Complex64 as C, ComplexCscMatrix as Matrix, ComplexMatrixType, ComplexSolver, OrderingStrategy,
    SolverOptions,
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

// Independent dense Gauss-Jordan complex inversion via 2n x 2n real representation.
fn dense_inv_oracle(a: &Matrix, kind: ComplexMatrixType) -> Vec<Vec<C>> {
    let n = a.n;
    let m = 2 * n;
    let mut aug = vec![vec![0.0_f64; 2 * m]; m];
    for i in 0..m {
        aug[i][m + i] = 1.0;
    }
    for j in 0..n {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let z = a.values[p];
            let w_im = if kind == Hermitian { -z.im } else { z.im };
            for (r, c, im) in [(i, j, z.im), (j, i, w_im)] {
                aug[r][c] = z.re;
                aug[r + n][c + n] = z.re;
                aug[r][c + n] = -im;
                aug[r + n][c] = im;
            }
        }
    }
    for k in 0..m {
        let piv = (k..m)
            .max_by(|&i, &j| aug[i][k].abs().total_cmp(&aug[j][k].abs()))
            .unwrap();
        aug.swap(piv, k);
        let d = aug[k][k];
        assert!(d.abs() > 1e-13, "singular oracle pivot {d:e} at k={k}");
        for col in k..2 * m {
            aug[k][col] /= d;
        }
        let row = aug[k].clone();
        for (i, dst) in aug.iter_mut().enumerate() {
            if i == k {
                continue;
            }
            let f = dst[k];
            if f == 0.0 {
                continue;
            }
            for col in k..2 * m {
                dst[col] -= f * row[col];
            }
        }
    }
    let mut inv = vec![vec![C::ZERO; n]; n];
    for i in 0..n {
        for j in 0..n {
            inv[i][j] = C::new(aug[i][m + j], aug[i + n][m + j]);
        }
    }
    inv
}

fn verify_against_oracle(
    solver: &ComplexSolver,
    a: &Matrix,
    kind: ComplexMatrixType,
    exact: &[Vec<C>],
    tol: f64,
) -> (f64, f64) {
    let n = a.n;
    let diag = solver.inv_diag().unwrap();
    let z = solver.selected_inv().unwrap();
    assert_eq!(diag.len(), n);
    assert_eq!(z.n, n);
    assert_eq!(z.col_ptr.len(), n + 1);
    assert_eq!(z.col_ptr[0], 0);
    assert_eq!(z.col_ptr[n], z.values.len());
    assert_eq!(z.values.len(), solver.stats().unwrap().nnz_l);

    let mut max_diag_err = 0.0_f64;
    let mut max_sel_err = 0.0_f64;
    for j in 0..n {
        let range = z.col_ptr[j]..z.col_ptr[j + 1];
        let rows = &z.row_idx[range.clone()];
        assert_eq!(rows[0], j, "missing diagonal at column {j}");
        assert!(
            rows.windows(2).all(|w| w[0] < w[1]),
            "unsorted rows in col {j}"
        );
        for &r in &a.row_idx[a.col_ptr[j]..a.col_ptr[j + 1]] {
            assert!(rows.binary_search(&r).is_ok(), "missing A entry ({r}, {j})");
        }
        assert_eq!(diag[j], z.values[range.start]);
        if kind == Hermitian {
            assert_eq!(diag[j].im, 0.0, "Hermitian diagonal must be real");
        }
        let d_err = (diag[j] - exact[j][j]).norm() / exact[j][j].norm().max(1.0);
        max_diag_err = max_diag_err.max(d_err);
        for p in range {
            let i = z.row_idx[p];
            let err = (z.values[p] - exact[i][j]).norm() / exact[i][j].norm().max(1.0);
            assert!(
                err < tol,
                "{kind:?} ({i},{j}) expected {:?} got {:?} rel_err={err:e}",
                exact[i][j],
                z.values[p]
            );
            max_sel_err = max_sel_err.max(err);
        }
    }
    assert!(
        max_diag_err < tol,
        "{kind:?} max_diag_err={max_diag_err:e} >= {tol:e}"
    );
    (max_diag_err, max_sel_err)
}

/// Build a power-grid-like Y_bus complex symmetric (A = A^T, NOT Hermitian) matrix on a
/// `rows x cols` mesh with transmission-line admittances y = g - j*b (R/X ratio ~0.15)
/// plus shunt grounding and extra long-distance tie lines.
fn build_ybus(rows: usize, cols: usize) -> Matrix {
    let n = rows * cols;
    let mut adj: Vec<Vec<(usize, C)>> = vec![Vec::new(); n];
    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            // Shunt load / slack-bus impedance to ground (makes Y_bus nonsingular).
            let g_gnd = if u == 0 || u % 17 == 0 { 0.4 } else { 0.015 };
            let b_gnd = -0.02 - 0.005 * ((u % 5) as f64);
            adj[u].push((u, C::new(g_gnd, b_gnd)));
        }
    }
    let mut add_line = |u: usize, v: usize, r: f64, x: f64, b_shunt: f64| {
        let denom = r * r + x * x;
        let y = C::new(r / denom, -x / denom);
        let shunt = C::new(0.0, 0.5 * b_shunt);
        adj[u].push((u, y + shunt));
        adj[v].push((v, y + shunt));
        adj[u].push((v, -y));
        adj[v].push((u, -y));
    };

    for r in 0..rows {
        for c in 0..cols {
            let u = r * cols + c;
            if c + 1 < cols {
                let v = u + 1;
                let res = 0.01 + 0.003 * ((u * 7 % 11) as f64);
                let x = 0.06 + 0.01 * ((u * 13 % 9) as f64);
                add_line(u, v, res, x, 0.02);
            }
            if r + 1 < rows {
                let v = u + cols;
                let res = 0.012 + 0.002 * ((u * 5 % 13) as f64);
                let x = 0.08 + 0.012 * ((u * 3 % 7) as f64);
                add_line(u, v, res, x, 0.015);
            }
            // Diagonal tie-line every few buses to mimic meshed transmission corridors.
            if r + 1 < rows && c + 1 < cols && (r + c) % 4 == 0 {
                let v = u + cols + 1;
                add_line(u, v, 0.02, 0.14, 0.01);
            }
        }
    }

    let mut cp = vec![0];
    let mut ri = Vec::new();
    let mut vals = Vec::new();
    for j in 0..n {
        let mut col_entries: Vec<(usize, C)> =
            adj[j].iter().copied().filter(|&(i, _)| i >= j).collect();
        col_entries.sort_unstable_by_key(|&(i, _)| i);
        let mut k = 0;
        while k < col_entries.len() {
            let row = col_entries[k].0;
            let mut sum = col_entries[k].1;
            k += 1;
            while k < col_entries.len() && col_entries[k].0 == row {
                sum += col_entries[k].1;
                k += 1;
            }
            ri.push(row);
            vals.push(sum);
        }
        cp.push(ri.len());
    }
    Matrix::from_lower_csc(n, cp, ri, vals).unwrap()
}

#[test]
fn complex_ybus_driving_point_impedance_and_selected_inv() {
    let a = build_ybus(8, 9); // 72-bus AC transmission grid Y_bus
    let exact = dense_inv_oracle(&a, Symmetric);
    let mut worst_diag = 0.0_f64;
    let mut worst_sel = 0.0_f64;
    for ordering in [
        OrderingStrategy::Natural,
        OrderingStrategy::Amd,
        OrderingStrategy::Amf,
        OrderingStrategy::NestedDissection,
    ] {
        for scaling in [false, true] {
            for nemin in [1, 32] {
                let mut s = ComplexSolver::new(
                    Symmetric,
                    SolverOptions {
                        ordering,
                        scaling,
                        nemin,
                        num_threads: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
                s.factor(&a).unwrap();
                let (d_err, s_err) = verify_against_oracle(&s, &a, Symmetric, &exact, 1e-13);
                worst_diag = worst_diag.max(d_err);
                worst_sel = worst_sel.max(s_err);
            }
        }
    }
    eprintln!("Y_bus (72 buses): worst_diag={worst_diag:e}, worst_sel={worst_sel:e}");
}

#[test]
fn complex_indefinite_saddle_symmetric_and_hermitian_with_2x2_and_delays() {
    let h = 21;
    let n = 2 * h;
    for kind in [Symmetric, Hermitian] {
        let a = make(n, |i, j| {
            if j < h {
                if i == j {
                    Some(C::ZERO)
                } else if i == j + h {
                    Some(C::new(1.0 + j as f64 / 20.0, 0.7))
                } else if i == j + h + 1 {
                    Some(C::new(0.1, -0.15))
                } else {
                    None
                }
            } else if i == j {
                Some(C::ZERO)
            } else if i <= j + 2 {
                Some(C::new(0.12, -0.22))
            } else {
                None
            }
        });
        let exact = dense_inv_oracle(&a, kind);
        let mut worst_diag = 0.0_f64;
        let mut worst_sel = 0.0_f64;
        for ordering in [
            OrderingStrategy::Natural,
            OrderingStrategy::Amd,
            OrderingStrategy::NestedDissection,
        ] {
            for scaling in [false, true] {
                let mut s = ComplexSolver::new(
                    kind,
                    SolverOptions {
                        ordering,
                        scaling,
                        nemin: 1,
                        num_threads: 1,
                        ..Default::default()
                    },
                )
                .unwrap();
                let st = s.factor(&a).unwrap();
                if ordering == OrderingStrategy::Natural {
                    assert!(st.num_delayed_pivots > 0);
                    assert!(st.num_2x2_pivots > 0);
                }
                let (d_err, s_err) = verify_against_oracle(&s, &a, kind, &exact, 1e-13);
                worst_diag = worst_diag.max(d_err);
                worst_sel = worst_sel.max(s_err);

                // Refactor with scaled values and recheck
                let doubled: Vec<C> = a.values.iter().map(|&v| v * 2.0).collect();
                s.refactor_values(&doubled).unwrap();
                let half_exact: Vec<Vec<C>> = exact
                    .iter()
                    .map(|row| row.iter().map(|&v| v * 0.5).collect())
                    .collect();
                verify_against_oracle(&s, &a, kind, &half_exact, 1e-13);
            }
        }
        eprintln!("{kind:?} saddle (n={n}): worst_diag={worst_diag:e}, worst_sel={worst_sel:e}");
    }
}

#[test]
fn complex_dense_front_crosses_1m_block_and_2x2_boundaries() {
    // n = 137 triggers the blocked 1m SIMD path (m > 24, block size 64) with
    // 2x2 pivot pairs straddling the 64-column boundary for both Symmetric & Hermitian.
    let n = 137;
    for kind in [Symmetric, Hermitian] {
        let a = make(n, |i, j| {
            if i == j && i < n - 1 {
                Some(C::ZERO)
            } else if i == j {
                let im = if kind == Hermitian { 0.0 } else { -0.75 };
                Some(C::new(2.5, im))
            } else if i == j + 1 && j % 2 == 0 {
                Some(C::new(3.0, if j % 4 == 0 { 1.25 } else { -0.8 }))
            } else {
                let re = ((i * 137 + j * 59) % 19) as f64 * 1e-4 - 0.0009;
                let im = ((i * 41 + j * 83) % 17) as f64 * 1e-4 - 0.0008;
                Some(C::new(re, im))
            }
        });
        let exact = dense_inv_oracle(&a, kind);
        let mut s = ComplexSolver::new(
            kind,
            SolverOptions {
                ordering: OrderingStrategy::Natural,
                scaling: false,
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        let st = s.factor(&a).unwrap();
        assert!(st.num_2x2_pivots >= 60);
        assert_eq!(st.max_front_size, n);
        let (d_err, s_err) = verify_against_oracle(&s, &a, kind, &exact, 1e-13);
        eprintln!("{kind:?} dense 137x137 (1m GEMM + 2x2): diag={d_err:e}, sel={s_err:e}");
    }
}

#[test]
fn complex_selected_inv_empty_disconnected_and_extreme_scales() {
    for kind in [Symmetric, Hermitian] {
        let mut s = ComplexSolver::new(
            kind,
            SolverOptions {
                num_threads: 1,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(s.inv_diag().is_err());
        assert!(s.selected_inv().is_err());

        // Empty 0x0
        let empty = make(0, |_, _| None);
        s.factor(&empty).unwrap();
        assert!(s.inv_diag().unwrap().is_empty());
        let z0 = s.selected_inv().unwrap();
        assert_eq!(z0.col_ptr, [0]);
        assert!(z0.row_idx.is_empty());

        // Extreme off-diagonal 2x2 exchange block
        for mag in [1e-150, 1e150] {
            let b = C::new(1.0, -2.0) * mag;
            let a = make(2, |i, j| (i == 1 && j == 0).then_some(b));
            s.factor(&a).unwrap();
            let diag = s.inv_diag().unwrap();
            assert_eq!(diag, vec![C::ZERO, C::ZERO]);
            let z = s.selected_inv().unwrap();
            let expected = if kind == Hermitian {
                b.conj().recip()
            } else {
                b.recip()
            };
            // Verify: A * Z = I => A[1,0] * Z[0,1] = 1 => Z[0,1] = 1/b, so Z[1,0] = star(1/b).
            assert!(
                ((z.values[1] - expected) / expected).norm() < 1e-14,
                "{kind:?} mag={mag:e} got {:?} expected {:?}",
                z.values[1],
                expected
            );
        }

        // Disconnected components (multiple roots)
        let a = make(12, |i, j| {
            if i / 4 != j / 4 {
                return None;
            }
            if i == j {
                let im = if kind == Hermitian { 0.0 } else { 0.4 };
                Some(C::new(if j % 2 == 0 { 3.0 } else { -2.5 }, im))
            } else if i == j + 1 {
                Some(C::new(0.4, -0.7))
            } else {
                None
            }
        });
        s.factor(&a).unwrap();
        verify_against_oracle(&s, &a, kind, &dense_inv_oracle(&a, kind), 1e-13);
    }
}

#[test]
fn complex_ybus_large_speedup_over_repeated_rhs_solves() {
    // 50 x 50 = 2500-bus AC power grid Y_bus
    let a = build_ybus(50, 50);
    let n = a.n;
    let mut s = ComplexSolver::new(
        Symmetric,
        SolverOptions {
            ordering: OrderingStrategy::Amd,
            num_threads: 1,
            max_ir_steps: 0,
            ..Default::default()
        },
    )
    .unwrap();
    let stats = s.factor(&a).unwrap().clone();

    let t_diag = Instant::now();
    let diag = s.inv_diag().unwrap();
    let diag_ms = t_diag.elapsed().as_secs_f64() * 1e3;

    let t_sel = Instant::now();
    let z = s.selected_inv().unwrap();
    let sel_ms = t_sel.elapsed().as_secs_f64() * 1e3;

    // Verify exact algebraic identity diag(A * Z) == 1 across all 2500 buses!
    let mut prod_diag = vec![C::ZERO; n];
    for j in 0..n {
        let z_rows = &z.row_idx[z.col_ptr[j]..z.col_ptr[j + 1]];
        assert_eq!(diag[j], z.values[z.col_ptr[j]]);
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let zp = z.col_ptr[j] + z_rows.binary_search(&i).unwrap();
            let term = a.values[p] * z.values[zp];
            prod_diag[j] += term;
            if i != j {
                prod_diag[i] += term;
            }
        }
    }
    let max_id_err = prod_diag
        .iter()
        .map(|&v| (v - C::ONE).norm())
        .fold(0.0_f64, f64::max);
    assert!(
        max_id_err < 1e-13,
        "2500-bus Y_bus diag(Y*Z) error {max_id_err:e}"
    );

    // Measure repeated RHS solves on a representative sample (and verify exact match on those cols)
    let sample_cols = 200usize;
    let mut e = vec![C::ZERO; n];
    let t_rhs = Instant::now();
    let mut max_col_err = 0.0_f64;
    for k in 0..sample_cols {
        let col = (k * 13) % n;
        e[col] = C::ONE;
        let x = s.solve(&e).unwrap();
        e[col] = C::ZERO;
        max_col_err = max_col_err.max((x[col] - diag[col]).norm() / x[col].norm().max(1.0));
    }
    let rhs_sample_ms = t_rhs.elapsed().as_secs_f64() * 1e3;
    let full_rhs_est_ms = rhs_sample_ms * (n as f64 / sample_cols as f64);
    let speedup = full_rhs_est_ms / sel_ms.max(1e-6);

    assert!(
        max_col_err < 1e-13,
        "sampled column mismatch {max_col_err:e}"
    );
    assert!(
        speedup > 5.0,
        "expected selected_inv to be much faster than n RHS solves (speedup={speedup:.1}x)"
    );
    eprintln!(
        "2500-bus Y_bus (nnz_l={}): inv_diag={diag_ms:.2}ms, selected_inv={sel_ms:.2}ms, \
         {n}x RHS solve est={full_rhs_est_ms:.1}ms ({speedup:.1}x speedup), \
         max_id_err={max_id_err:e}, max_col_err={max_col_err:e}",
        stats.nnz_l
    );
}

#[test]
fn complex_c_abi_selected_inv_and_solve_lifecycle() {
    let a = build_ybus(5, 5);
    let n = a.n as i64;
    let cp: Vec<i64> = a.col_ptr.iter().map(|&v| v as i64).collect();
    let ri: Vec<i64> = a.row_idx.iter().map(|&v| v as i64).collect();
    let exact = dense_inv_oracle(&a, Symmetric);

    unsafe {
        let mut opts = NativeHslOptions::default();
        assert_eq!(native_hsl_default_options(&mut opts), NATIVE_HSL_OK);
        opts.num_threads = 1;

        let mut h: *mut NativeHslComplexHandle = std::ptr::null_mut();
        assert_eq!(
            native_hsl_z_create(NATIVE_HSL_COMPLEX_SYMMETRIC, &opts, &mut h),
            NATIVE_HSL_OK
        );
        assert!(!h.is_null());

        assert_eq!(
            native_hsl_z_factor_csc(h, n, cp.as_ptr(), ri.as_ptr(), a.values.as_ptr()),
            NATIVE_HSL_OK
        );

        let mut stats = NativeHslStats::default();
        assert_eq!(native_hsl_z_get_stats(h, &mut stats), NATIVE_HSL_OK);
        assert_eq!(stats.n, n);
        assert_eq!(stats.nnz_a, a.values.len() as i64);

        // Solve in-place aliasing test
        let rhs: Vec<NativeHslComplex64> = (0..a.n)
            .map(|i| C::new((i as f64 + 1.0).sin(), (i as f64 * 0.7).cos()))
            .collect();
        let mut sol = rhs.clone();
        assert_eq!(
            native_hsl_z_solve(h, n, sol.as_ptr(), sol.as_mut_ptr()),
            NATIVE_HSL_OK
        );

        // inv_diag
        let mut diag = vec![C::ZERO; a.n];
        assert_eq!(
            native_hsl_z_inv_diag(h, n, diag.as_mut_ptr()),
            NATIVE_HSL_OK
        );
        for j in 0..a.n {
            assert!((diag[j] - exact[j][j]).norm() < 1e-13);
        }

        // selected_inv two-step query + insufficient capacity + full retrieval
        let mut nnz = 0_i64;
        assert_eq!(
            native_hsl_z_selected_inv(
                h,
                n,
                0,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut nnz
            ),
            NATIVE_HSL_OK
        );
        assert_eq!(nnz, stats.nnz_l);

        let mut z_cp = vec![0_i64; a.n + 1];
        let mut z_ri = vec![0_i64; nnz as usize];
        let mut z_vals = vec![C::ZERO; nnz as usize];
        // Insufficient capacity returns error and writes required nnz
        let mut nnz_small = 0_i64;
        assert_eq!(
            native_hsl_z_selected_inv(
                h,
                n,
                nnz - 1,
                z_cp.as_mut_ptr(),
                z_ri.as_mut_ptr(),
                z_vals.as_mut_ptr(),
                &mut nnz_small
            ),
            NATIVE_HSL_ERR_INVALID_ARGS
        );
        assert_eq!(nnz_small, nnz);

        assert_eq!(
            native_hsl_z_selected_inv(
                h,
                n,
                nnz,
                z_cp.as_mut_ptr(),
                z_ri.as_mut_ptr(),
                z_vals.as_mut_ptr(),
                &mut nnz_small
            ),
            NATIVE_HSL_OK
        );
        for j in 0..a.n {
            for p in z_cp[j] as usize..z_cp[j + 1] as usize {
                let i = z_ri[p] as usize;
                assert!((z_vals[p] - exact[i][j]).norm() < 1e-13);
            }
        }

        // backward C ABI check
        let grad_x: Vec<C> = sol.iter().map(|&v| v * 2.0).collect();
        let mut ga = vec![C::ZERO; a.values.len()];
        let mut gb = grad_x.clone();
        assert_eq!(
            native_hsl_z_backward(
                h,
                n,
                a.values.len() as i64,
                sol.as_ptr(),
                gb.as_ptr(),
                ga.as_mut_ptr(),
                gb.as_mut_ptr()
            ),
            NATIVE_HSL_OK
        );
        assert!(ga.iter().all(|v| v.is_finite()) && gb.iter().all(|v| v.is_finite()));

        // refactor_values
        let scaled: Vec<C> = a.values.iter().map(|&v| v * 0.5).collect();
        assert_eq!(
            native_hsl_z_refactor_values(h, scaled.len() as i64, scaled.as_ptr()),
            NATIVE_HSL_OK
        );
        assert_eq!(
            native_hsl_z_inv_diag(h, n, diag.as_mut_ptr()),
            NATIVE_HSL_OK
        );
        for j in 0..a.n {
            assert!((diag[j] - exact[j][j] * 2.0).norm() < 1e-13);
        }

        assert_eq!(native_hsl_z_destroy(h), NATIVE_HSL_OK);

        // Also test Hermitian C handle creation & inv_diag
        let mut hh: *mut NativeHslComplexHandle = std::ptr::null_mut();
        assert_eq!(
            native_hsl_z_create(NATIVE_HSL_COMPLEX_HERMITIAN, &opts, &mut hh),
            NATIVE_HSL_OK
        );
        let hm = make(3, |i, j| {
            if i == j {
                Some(C::from(if i == 1 { -4.0 } else { 3.0 }))
            } else {
                Some(C::new(0.2, 0.5 * ((i - j) as f64)))
            }
        });
        let hcp: Vec<i64> = hm.col_ptr.iter().map(|&v| v as i64).collect();
        let hri: Vec<i64> = hm.row_idx.iter().map(|&v| v as i64).collect();
        assert_eq!(
            native_hsl_z_factor_csc(hh, 3, hcp.as_ptr(), hri.as_ptr(), hm.values.as_ptr()),
            NATIVE_HSL_OK
        );
        let mut hdiag = vec![C::ZERO; 3];
        assert_eq!(
            native_hsl_z_inv_diag(hh, 3, hdiag.as_mut_ptr()),
            NATIVE_HSL_OK
        );
        let hexact = dense_inv_oracle(&hm, Hermitian);
        for j in 0..3 {
            assert_eq!(hdiag[j].im, 0.0);
            assert!((hdiag[j] - hexact[j][j]).norm() < 1e-14);
        }
        assert_eq!(native_hsl_z_destroy(hh), NATIVE_HSL_OK);
    }
}
