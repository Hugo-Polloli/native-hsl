use Kind::{Hermitian, Symmetric};
use native_hsl::{
    Complex64 as C, ComplexCscMatrix as Matrix, ComplexMatrixType as Kind, ComplexSolver, Inertia,
    OrderingStrategy, SolverError, SolverOptions,
};

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn f64_signed(&mut self) -> f64 {
        let u = (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    fn complex(&mut self, scale: f64) -> C {
        let mut re = self.f64_signed();
        let mut im = self.f64_signed();
        if re.abs() < 0.15 {
            re = if re >= 0.0 { 0.35 } else { -0.35 };
        }
        if im.abs() < 0.15 {
            im = if im >= 0.0 { 0.35 } else { -0.35 };
        }
        C::new(re * scale, im * scale)
    }
}

#[test]
fn cancelled_and_untouched_entries_preserve_rank() {
    // All three arrowheads have a nonzero final Schur complement. Explicit
    // zeros keep the dense pattern without introducing artificial couplings.
    for (n, pairs, diag, tail, scale) in [
        (150, 1, 0.01, 3e-11, true),
        (129, 64, 0.05, 1e-10, true),
        (300, 0, 1.0, 1e-13, false),
    ] {
        let a = build_csc(n, |i, j| {
            let v = if pairs == 0 {
                match (n - 1 - i, n - 1 - j) {
                    (0, 0) => 2. / tail,
                    (0, 1) => 1.,
                    (1, 1) => tail,
                    (1, _) => 1e-20,
                    _ if i == j => 1.,
                    _ => 0.,
                }
            } else if i == n - 1 {
                if j == i {
                    tail
                } else if j < 2 * pairs {
                    1.
                } else {
                    1e-10
                }
            } else if i != j {
                0.
            } else if j >= 2 * pairs {
                1.
            } else if j % 2 == 0 {
                diag
            } else {
                -diag
            };
            Some(C::from(v))
        });
        for kind in [Symmetric, Hermitian] {
            let opts = SolverOptions {
                ordering: OrderingStrategy::Natural,
                scaling: scale,
                ..Default::default()
            };
            let mut solver = ComplexSolver::new(kind, opts).unwrap();
            solver
                .factor(&a)
                .unwrap_or_else(|e| panic!("n={n} {kind:?}: {e:?}"));
            if kind == Hermitian {
                let inertia = solver.stats().unwrap().inertia.unwrap();
                assert_eq!(
                    (inertia.positive, inertia.negative, inertia.zero),
                    (n - pairs, pairs, 0)
                );
            }
            verify_solve(&solver, &a, kind, 1, 123, 1e-12, 1e-11, None, "arrowhead");
        }
    }
}

#[inline]
fn star(kind: Kind, z: C) -> C {
    match kind {
        Symmetric => z,
        Hermitian => z.conj(),
    }
}

fn solver_opts(
    ordering: OrderingStrategy,
    scaling: bool,
    max_ir_steps: usize,
    nemin: usize,
    pivot_threshold: f64,
) -> SolverOptions {
    SolverOptions {
        ordering,
        scaling,
        max_ir_steps,
        nemin,
        pivot_threshold,
        num_threads: 1,
        ..Default::default()
    }
}

fn build_csc(n: usize, mut f: impl FnMut(usize, usize) -> Option<C>) -> Matrix {
    let mut col_ptr = Vec::with_capacity(n + 1);
    col_ptr.push(0);
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    for j in 0..n {
        for i in j..n {
            if let Some(z) = f(i, j) {
                row_idx.push(i);
                values.push(z);
            }
        }
        col_ptr.push(row_idx.len());
    }
    Matrix::from_lower_csc(n, col_ptr, row_idx, values).unwrap()
}

fn dense_from_slice(n: usize, lower: &[C]) -> Matrix {
    build_csc(n, |i, j| Some(lower[i * n + j]))
}

#[inline]
fn set_lower(grid: &mut [Option<C>], n: usize, i: usize, j: usize, v: C) {
    let (r, c) = if i >= j { (i, j) } else { (j, i) };
    grid[r * n + c] = Some(v);
}

fn spmv(a: &Matrix, kind: Kind, x: &[C]) -> Vec<C> {
    let n = a.n;
    let mut y = vec![C::ZERO; n];
    for j in 0..n {
        let xj = x[j];
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let z = a.values[p];
            y[i] += z * xj;
            if i != j {
                y[j] += star(kind, z) * x[i];
            }
        }
    }
    y
}

fn backward_errors(a: &Matrix, kind: Kind, x: &[C], b: &[C]) -> (f64, f64) {
    let n = a.n;
    assert_eq!(x.len(), n);
    assert_eq!(b.len(), n);
    for &z in x {
        assert!(z.is_finite(), "non-finite solution entry {z:?}");
    }
    let mut r = b.to_vec();
    let mut abs_ax_b: Vec<f64> = b.iter().map(|z| z.norm()).collect();
    let mut row_a_sum = vec![0.0_f64; n];
    for j in 0..n {
        let xj = x[j];
        let xj_n = xj.norm();
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let z = a.values[p];
            let zn = z.norm();
            r[i] -= z * xj;
            abs_ax_b[i] += zn * xj_n;
            row_a_sum[i] += zn;
            if i != j {
                r[j] -= star(kind, z) * x[i];
                abs_ax_b[j] += zn * x[i].norm();
                row_a_sum[j] += zn;
            }
        }
    }
    let norm_a = row_a_sum.into_iter().fold(0.0_f64, f64::max);
    let norm_x = x.iter().map(|z| z.norm()).fold(0.0_f64, f64::max);
    let norm_b = b.iter().map(|z| z.norm()).fold(0.0_f64, f64::max);
    let norm_r = r.iter().map(|z| z.norm()).fold(0.0_f64, f64::max);
    let norm_denom = norm_a * norm_x + norm_b;
    let normwise = if norm_r == 0.0 {
        0.0
    } else if norm_denom == 0.0 {
        f64::INFINITY
    } else {
        norm_r / norm_denom
    };

    let mut compwise = 0.0_f64;
    for i in 0..n {
        let ri = r[i].norm();
        if ri > 0.0 {
            let d = abs_ax_b[i];
            compwise = compwise.max(if d == 0.0 { f64::INFINITY } else { ri / d });
        }
    }
    (normwise, compwise)
}

fn rel_forward_err(x: &[C], x_true: &[C]) -> f64 {
    let diff = x
        .iter()
        .zip(x_true)
        .map(|(a, b)| (*a - *b).norm())
        .fold(0.0_f64, f64::max);
    let denom = x_true
        .iter()
        .map(|z| z.norm())
        .fold(0.0_f64, f64::max)
        .max(1e-300);
    diff / denom
}

fn make_rhs_batch(a: &Matrix, kind: Kind, nrhs: usize, seed: u64) -> (Vec<C>, Vec<C>) {
    let n = a.n;
    let mut rng = Rng::new(seed);
    let mut x_true = Vec::with_capacity(n * nrhs);
    let mut rhs = Vec::with_capacity(n * nrhs);
    for _ in 0..nrhs {
        let col: Vec<C> = (0..n).map(|_| rng.complex(1.0)).collect();
        rhs.extend_from_slice(&spmv(a, kind, &col));
        x_true.extend_from_slice(&col);
    }
    (x_true, rhs)
}

fn verify_solve(
    solver: &ComplexSolver,
    a: &Matrix,
    kind: Kind,
    nrhs: usize,
    seed: u64,
    norm_tol: f64,
    comp_tol: f64,
    fwd_tol: Option<f64>,
    label: &str,
) {
    let n = a.n;
    let (x_true, rhs) = make_rhs_batch(a, kind, nrhs, seed);
    let sol = if nrhs == 1 {
        solver
            .solve(&rhs)
            .unwrap_or_else(|e| panic!("{label}: solve failed: {e}"))
    } else {
        solver
            .solve_batch(&rhs, nrhs)
            .unwrap_or_else(|e| panic!("{label}: solve_batch({nrhs}) failed: {e}"))
    };
    assert_eq!(sol.len(), n * nrhs);
    for c in 0..nrhs {
        let xs = &sol[c * n..(c + 1) * n];
        let bs = &rhs[c * n..(c + 1) * n];
        let xt = &x_true[c * n..(c + 1) * n];
        let (nb, cb) = backward_errors(a, kind, xs, bs);
        assert!(
            nb <= norm_tol,
            "{label} col={c}: normwise berr {nb:e} > {norm_tol:e}"
        );
        assert!(
            cb <= comp_tol,
            "{label} col={c}: compwise berr {cb:e} > {comp_tol:e}"
        );
        if let Some(ft) = fwd_tol {
            let fe = rel_forward_err(xs, xt);
            assert!(fe <= ft, "{label} col={c}: rel fwd err {fe:e} > {ft:e}");
        }
    }
}

fn dense_indefinite_matrix(n: usize, kind: Kind, seed: u64) -> Matrix {
    let mut rng = Rng::new(seed);
    let mut lower = vec![C::ZERO; n * n];
    let scale = 1.0 / (n as f64).sqrt();
    for j in 0..n {
        for i in (j + 1)..n {
            lower[i * n + j] = rng.complex(scale);
        }
        let sign = if j % 3 == 0 { -1.0 } else { 1.0 };
        let diag_re = sign * (2.5 + 0.5 * rng.f64_signed().abs());
        let diag_im = match kind {
            Symmetric => {
                (if j % 2 == 0 { 1.0 } else { -1.0 }) * (1.2 + 0.4 * rng.f64_signed().abs())
            }
            Hermitian => 0.0,
        };
        lower[j * n + j] = C::new(diag_re, diag_im);
    }
    dense_from_slice(n, &lower)
}

#[test]
fn dense_panel_sizes_symmetric_vs_hermitian() {
    let sizes = [15, 16, 17, 31, 32, 33, 48, 63, 64, 65, 96, 128, 130];
    for &n in &sizes {
        for kind in [Symmetric, Hermitian] {
            let a = dense_indefinite_matrix(n, kind, 0x1000 + n as u64);
            for (scaling, ir) in [(false, 0), (true, 0), (true, 2)] {
                let mut solver = ComplexSolver::new(
                    kind,
                    solver_opts(OrderingStrategy::Natural, scaling, ir, 32, 0.01),
                )
                .unwrap();
                let st = solver.factor(&a).unwrap();
                assert_eq!(st.n, n);
                assert_eq!(st.max_front_size, n);
                let orig_inertia = st.inertia;
                if kind == Symmetric {
                    assert!(orig_inertia.is_none());
                } else {
                    let inr = orig_inertia.unwrap();
                    assert_eq!(inr.zero, 0);
                    assert_eq!(inr.positive + inr.negative, n);
                }
                let nrhs = if n == 65 {
                    9
                } else if n == 33 {
                    5
                } else {
                    1
                };
                verify_solve(
                    &solver,
                    &a,
                    kind,
                    nrhs,
                    0x2000 + n as u64,
                    1e-12,
                    1e-11,
                    Some(1e-10),
                    &format!("dense n={n} {kind:?} s={scaling} ir={ir}"),
                );
                if n == 65 && scaling && ir == 0 {
                    let scale_factor = match kind {
                        Symmetric => C::new(-1.25, 0.75),
                        Hermitian => C::from(-1.5),
                    };
                    let mut b_mat = a.clone();
                    for v in &mut b_mat.values {
                        *v *= scale_factor;
                    }
                    let ref_st = solver.refactor_values(&b_mat.values).unwrap();
                    if kind == Hermitian {
                        let orig = orig_inertia.unwrap();
                        assert_eq!(
                            ref_st.inertia,
                            Some(Inertia {
                                positive: orig.negative,
                                negative: orig.positive,
                                zero: 0,
                            })
                        );
                    }
                    verify_solve(
                        &solver,
                        &b_mat,
                        kind,
                        4,
                        0x2500 + n as u64,
                        1e-12,
                        1e-11,
                        Some(1e-10),
                        &format!("dense refactor n={n} {kind:?}"),
                    );
                }
            }
        }
    }

    // Same real-diagonal dense CSC solved as Symmetric vs Hermitian must diverge cleanly.
    for n in [17, 33, 65, 129] {
        let a = dense_indefinite_matrix(n, Hermitian, 0x3000 + n as u64);
        let mut rng = Rng::new(0x3100 + n as u64);
        let rhs: Vec<C> = (0..n).map(|_| rng.complex(1.0)).collect();
        let mut sols = Vec::new();
        for kind in [Symmetric, Hermitian] {
            let mut solver = ComplexSolver::new(
                kind,
                solver_opts(OrderingStrategy::Natural, false, 0, 32, 0.01),
            )
            .unwrap();
            solver.factor(&a).unwrap();
            let x = solver.solve(&rhs).unwrap();
            let (nb, cb) = backward_errors(&a, kind, &x, &rhs);
            assert!(
                nb < 1e-12 && cb < 1e-11,
                "split n={n} {kind:?} nb={nb:e} cb={cb:e}"
            );
            sols.push(x);
        }
        let diff = rel_forward_err(&sols[0], &sols[1]);
        assert!(
            diff > 1e-2,
            "n={n}: Symmetric vs Hermitian unexpectedly close ({diff:e})"
        );
    }

    // Hermitian rejects imaginary diagonal entries at panel boundaries.
    let base = dense_indefinite_matrix(96, Hermitian, 0x3500);
    let mut h_solver = ComplexSolver::new(
        Hermitian,
        solver_opts(OrderingStrategy::Natural, true, 2, 32, 0.01),
    )
    .unwrap();
    for bad_diag in [0, 15, 16, 31, 32, 63, 64, 95] {
        let mut bad = base.clone();
        let p = bad.col_ptr[bad_diag];
        assert_eq!(bad.row_idx[p], bad_diag);
        bad.values[p].im = 1e-6;
        assert!(
            matches!(h_solver.factor(&bad), Err(SolverError::InvalidMatrix(_))),
            "Hermitian accepted imaginary diagonal at {bad_diag}"
        );
        assert!(h_solver.stats().is_none());
    }
}

#[test]
fn dense_pivots_and_2x2_straddling_panel_boundaries() {
    // 1) Forced 2x2 pivots straddling k=15/16, 31/32, 47/48, 63/64, 95/96, 127/128.
    for &(n, boundaries) in &[
        (36usize, &[15usize, 31][..]),
        (70, &[15, 31, 47, 63][..]),
        (136, &[15, 31, 63, 95, 127][..]),
    ] {
        for kind in [Symmetric, Hermitian] {
            let mut rng = Rng::new(0x4000 + n as u64);
            let mut lower = vec![C::ZERO; n * n];
            let bg = 0.08 / (n as f64).sqrt();
            for j in 0..n {
                for i in (j + 1)..n {
                    lower[i * n + j] = rng.complex(bg);
                }
                let sgn = if j % 2 == 0 { 1.0 } else { -1.0 };
                lower[j * n + j] = match kind {
                    Symmetric => C::new(sgn * (3.0 + (j % 5) as f64 * 0.3), sgn * 1.1),
                    Hermitian => C::from(sgn * (3.0 + (j % 5) as f64 * 0.3)),
                };
            }
            for (idx, &k) in boundaries.iter().enumerate() {
                lower[k * n + k] = if idx % 2 == 0 {
                    C::ZERO
                } else if kind == Symmetric {
                    C::new(1e-3, -2e-3)
                } else {
                    C::from(1e-3)
                };
                lower[(k + 1) * n + (k + 1)] = if idx % 2 == 0 {
                    C::ZERO
                } else if kind == Symmetric {
                    C::new(-2e-3, 1.5e-3)
                } else {
                    C::from(-2e-3)
                };
                lower[(k + 1) * n + k] = C::new(4.5 + idx as f64 * 0.7, -3.2 - idx as f64 * 0.4);
            }
            let a = dense_from_slice(n, &lower);
            for scaling in [false, true] {
                for threshold in [0.01, 0.5] {
                    for ir in [0, 2] {
                        let mut solver = ComplexSolver::new(
                            kind,
                            solver_opts(OrderingStrategy::Natural, scaling, ir, 32, threshold),
                        )
                        .unwrap();
                        let st = solver.factor(&a).unwrap();
                        assert_eq!(st.max_front_size, n);
                        assert!(
                            st.num_2x2_pivots >= boundaries.len(),
                            "n={n} {kind:?} expected >= {} 2x2 pivots, got {}",
                            boundaries.len(),
                            st.num_2x2_pivots
                        );
                        verify_solve(
                            &solver,
                            &a,
                            kind,
                            3,
                            0x4200 + n as u64,
                            1e-12,
                            1e-11,
                            Some(1e-10),
                            &format!("straddle n={n} {kind:?} u={threshold} s={scaling} ir={ir}"),
                        );
                    }
                }
            }
        }
    }

    // 2) Long-range cross-panel permutations: partners cross 16/32/64 and growing diagonals force 1x1 swaps.
    let n = 128;
    for kind in [Symmetric, Hermitian] {
        let mut rng = Rng::new(0x4800);
        let mut lower = vec![C::ZERO; n * n];
        for j in 0..n {
            for i in (j + 1)..n {
                lower[i * n + j] = rng.complex(0.05);
            }
            let mag = if j < 14 {
                0.02 + 0.002 * j as f64
            } else {
                4.0 + 0.05 * j as f64
            };
            let sgn = if j % 2 == 0 { 1.0 } else { -1.0 };
            lower[j * n + j] = match kind {
                Symmetric => C::new(sgn * mag, 0.3 * mag),
                Hermitian => C::from(sgn * mag),
            };
        }
        for &(p, q) in &[(15usize, 50usize), (31, 68), (63, 115)] {
            lower[p * n + p] = C::ZERO;
            lower[q * n + q] = match kind {
                Symmetric => C::new(1e-4, -1e-4),
                Hermitian => C::from(1e-4),
            };
            lower[q * n + p] = C::new(12.0, -9.5);
        }
        let a = dense_from_slice(n, &lower);
        for (scaling, ir) in [(false, 0), (true, 0), (true, 2)] {
            let mut solver = ComplexSolver::new(
                kind,
                solver_opts(OrderingStrategy::Natural, scaling, ir, 32, 0.5),
            )
            .unwrap();
            let st = solver.factor(&a).unwrap();
            assert!(
                st.num_2x2_pivots >= 3,
                "{kind:?} got {} 2x2",
                st.num_2x2_pivots
            );
            verify_solve(
                &solver,
                &a,
                kind,
                4,
                0x4900,
                1e-12,
                1e-11,
                Some(1e-9),
                &format!("long-range swap {kind:?} s={scaling} ir={ir}"),
            );
        }
    }

    // 3) Reverse-ordered 2x2 swaps (q == k < p, both p == k+1 and p == k+2) at k=15, 31, 63.
    //    For k=31 and k=63, k and k+1 both prefer `bad_q` which is blocked by `blocker`,
    //    so p = k+2 selects q = k and exercises cross-diagonal swap + conjugation.
    {
        let n = 74usize;
        for kind in [Symmetric, Hermitian] {
            let mut rng = Rng::new(0x4b00);
            let mut lower = vec![C::ZERO; n * n];
            for j in 0..n {
                for i in (j + 1)..n {
                    lower[i * n + j] = rng.complex(0.01);
                }
                let sgn = if j % 2 == 0 { 1.0 } else { -1.0 };
                lower[j * n + j] = match kind {
                    Symmetric => C::new(sgn * 12.0, sgn * 2.0),
                    Hermitian => C::from(sgn * 12.0),
                };
            }
            // k=15: p=k+1=16, q=k=15.
            lower[15 * n + 15] = C::ZERO;
            lower[16 * n + 16] = C::ZERO;
            lower[17 * n + 17] = C::ZERO;
            lower[17 * n + 15] = C::new(10.0, 3.0);
            lower[18 * n + 17] = C::new(600.0, -250.0);
            lower[16 * n + 15] = C::new(8.0, -5.0);
            // k=31 and k=63: p=k+2, q=k (skipping blocked k+1).
            for &k in &[31usize, 63usize] {
                let (skip, clean_p, bad_q, blocker) = (k + 1, k + 2, k + 3, k + 4);
                lower[k * n + k] = C::ZERO;
                lower[skip * n + skip] = C::ZERO;
                lower[clean_p * n + clean_p] = C::ZERO;
                lower[bad_q * n + bad_q] = C::ZERO;
                lower[bad_q * n + k] = C::new(10.0, 3.0);
                lower[bad_q * n + skip] = C::new(18.0, -4.0);
                lower[blocker * n + bad_q] = C::new(2000.0, -800.0);
                lower[clean_p * n + k] = C::new(8.0, -5.0);
            }
            let a = dense_from_slice(n, &lower);
            for (scaling, ir) in [(false, 0), (true, 0), (true, 2)] {
                let mut solver = ComplexSolver::new(
                    kind,
                    solver_opts(OrderingStrategy::Natural, scaling, ir, 32, 0.5),
                )
                .unwrap();
                let st = solver.factor(&a).unwrap();
                assert!(
                    st.num_2x2_pivots >= 3,
                    "q==k {kind:?} got {} 2x2",
                    st.num_2x2_pivots
                );
                verify_solve(
                    &solver,
                    &a,
                    kind,
                    3,
                    0x4c00,
                    1e-12,
                    1e-11,
                    Some(1e-9),
                    &format!("q-eq-k-swap {kind:?} s={scaling} ir={ir}"),
                );
            }
        }
    }

    // 4) Pure-imaginary skew-Hermitian A = i*S (exact zero diagonal throughout factorization):
    //    n=66 => 33 consecutive 2x2 pivots, 0 1x1 pivots, inertia (33, 33, 0).
    //    n=65 => 32 consecutive 2x2 pivots (64-col panel) + SingularMatrix(1) in Hermitian,
    //            nonsingular in Symmetric mode.
    for n in [66usize, 65usize] {
        let mut rng = Rng::new(0x4e00 + n as u64);
        let mut lower = vec![C::ZERO; n * n];
        for j in 0..n {
            for i in (j + 1)..n {
                let v = rng.f64_signed();
                let s = if v.abs() < 0.2 {
                    if v >= 0.0 { 0.5 } else { -0.5 }
                } else {
                    v
                };
                lower[i * n + j] = C::new(0.0, s);
            }
        }
        let a = dense_from_slice(n, &lower);
        let mut herm = ComplexSolver::new(
            Hermitian,
            solver_opts(OrderingStrategy::Natural, false, 0, 32, 0.01),
        )
        .unwrap();
        if n % 2 == 0 {
            let st = herm.factor(&a).unwrap();
            assert_eq!(st.num_2x2_pivots, n / 2);
            assert_eq!(
                st.inertia,
                Some(Inertia {
                    positive: n / 2,
                    negative: n / 2,
                    zero: 0,
                })
            );
            verify_solve(
                &herm,
                &a,
                Hermitian,
                3,
                0x4f00,
                1e-12,
                1e-11,
                Some(1e-9),
                "skew-herm-66",
            );
        } else {
            let res = herm.factor(&a);
            assert!(
                matches!(res, Err(SolverError::SingularMatrix { zero_pivots: 1 })),
                "odd skew-Hermitian n=65 must be singular(1), got {res:?}"
            );
        }

        let mut sym = ComplexSolver::new(
            Symmetric,
            solver_opts(OrderingStrategy::Natural, false, 0, 32, 0.01),
        )
        .unwrap();
        let st_s = sym.factor(&a).unwrap();
        assert!(st_s.inertia.is_none());
        verify_solve(
            &sym,
            &a,
            Symmetric,
            2,
            0x4f50 + n as u64,
            1e-12,
            1e-11,
            Some(1e-9),
            &format!("pure-imag-sym n={n}"),
        );
    }
}

#[test]
fn hermitian_definite_and_indefinite_2x2_pivots_at_boundaries() {
    // A = L D L^H forces positive-definite 2x2 (k=15), negative-definite 2x2 (k=31),
    // and indefinite 2x2 (k=63) with exact known inertia.
    let n = 72;
    let mut rng = Rng::new(0x5000);
    let mut l = vec![C::ZERO; n * n];
    for j in 0..n {
        l[j * n + j] = C::ONE;
        for i in (j + 1)..n {
            l[i * n + j] = rng.complex(0.015);
        }
    }
    l[17 * n + 15] = C::new(1.5, 0.0);
    l[17 * n + 16] = C::new(0.0, -1.5);
    l[33 * n + 31] = C::new(1.5, 0.0);
    l[33 * n + 32] = C::new(0.0, -1.5);

    let mut d = vec![C::ZERO; n * n];
    let (mut exp_pos, mut exp_neg, mut j) = (0usize, 0usize, 0usize);
    while j < n {
        if j == 15 {
            d[15 * n + 15] = C::from(1.0);
            d[16 * n + 15] = C::new(0.0, 0.9);
            d[15 * n + 16] = C::new(0.0, -0.9);
            d[16 * n + 16] = C::from(1.0);
            exp_pos += 2;
            j += 2;
        } else if j == 17 {
            d[17 * n + 17] = C::from(10.0);
            exp_pos += 1;
            j += 1;
        } else if j == 31 {
            d[31 * n + 31] = C::from(-1.0);
            d[32 * n + 31] = C::new(0.0, -0.9);
            d[31 * n + 32] = C::new(0.0, 0.9);
            d[32 * n + 32] = C::from(-1.0);
            exp_neg += 2;
            j += 2;
        } else if j == 33 {
            d[33 * n + 33] = C::from(-10.0);
            exp_neg += 1;
            j += 1;
        } else if j == 63 {
            d[64 * n + 63] = C::new(1.5, 0.8);
            d[63 * n + 64] = C::new(1.5, -0.8);
            exp_pos += 1;
            exp_neg += 1;
            j += 2;
        } else {
            let val = if j % 3 == 0 { -5.0 } else { 5.0 };
            d[j * n + j] = C::from(val);
            if val > 0.0 {
                exp_pos += 1;
            } else {
                exp_neg += 1;
            }
            j += 1;
        }
    }

    let mut ld = vec![C::ZERO; n * n];
    for i in 0..n {
        for k in 0..=i {
            let lik = l[i * n + k];
            if lik == C::ZERO {
                continue;
            }
            for col in k.saturating_sub(1)..=(k + 1).min(n - 1) {
                let dkc = d[k * n + col];
                if dkc != C::ZERO {
                    ld[i * n + col] += lik * dkc;
                }
            }
        }
    }
    let mut lower = vec![C::ZERO; n * n];
    for i in 0..n {
        for col in 0..=i {
            let mut sum = C::ZERO;
            for k in 0..n {
                sum += ld[i * n + k] * l[col * n + k].conj();
            }
            if i == col {
                sum.im = 0.0;
            }
            lower[i * n + col] = sum;
        }
    }
    let a = dense_from_slice(n, &lower);

    for (order, scaling) in [
        (OrderingStrategy::Natural, false),
        (OrderingStrategy::Natural, true),
        (OrderingStrategy::Amd, true),
    ] {
        let mut solver =
            ComplexSolver::new(Hermitian, solver_opts(order, scaling, 0, 32, 0.5)).unwrap();
        let st = solver.factor(&a).unwrap();
        if order == OrderingStrategy::Natural && !scaling {
            assert!(
                st.num_2x2_pivots >= 3,
                "expected >= 3 2x2 pivots, got {}",
                st.num_2x2_pivots
            );
        }
        assert_eq!(
            st.inertia,
            Some(Inertia {
                positive: exp_pos,
                negative: exp_neg,
                zero: 0,
            }),
            "order={order:?} s={scaling}"
        );
        verify_solve(
            &solver,
            &a,
            Hermitian,
            3,
            0x5100,
            1e-12,
            1e-11,
            Some(1e-10),
            &format!("def-2x2 order={order:?} s={scaling}"),
        );
    }
}

fn build_two_level_delayed_tree(pb: usize, kind: Kind, seed: u64) -> (Matrix, usize, usize) {
    let s = pb + 4;
    let d_per_child = 2;
    let root_own = pb + 3; // pb-1 primal + 4 zero-diag dual partners for the 4 delayed child cols.
    let n = 2 * s + root_own;
    let r0 = 2 * s;
    let mut rng = Rng::new(seed);
    let mut lower = vec![None; n * n];
    let (mut exp_pos, mut exp_neg) = (0usize, 0usize);

    for ch in 0..2 {
        let base = ch * s;
        let active = s - d_per_child;
        for j in 0..s {
            for i in j..s {
                let (gi, gj) = (base + i, base + j);
                if i < active && j < active {
                    if i == j {
                        let diag = match kind {
                            Symmetric => C::new(8.0 + 0.1 * j as f64, 1.5),
                            Hermitian => C::from(8.0 + 0.1 * j as f64),
                        };
                        set_lower(&mut lower, n, gi, gj, diag);
                        exp_pos += 1;
                    } else {
                        set_lower(&mut lower, n, gi, gj, rng.complex(0.05));
                    }
                } else {
                    set_lower(&mut lower, n, gi, gj, C::ZERO);
                }
            }
            for k in 0..root_own {
                let v = if j < active {
                    rng.complex(0.03)
                } else {
                    rng.complex(1e-4)
                };
                set_lower(&mut lower, n, r0 + k, base + j, v);
            }
        }
        // Non-root 2x2 pivots straddling k=15/16 (and k=31/32 for pb >= 32) inside child front.
        for &ck in &[15usize, 31usize] {
            if ck + 1 < active {
                set_lower(&mut lower, n, base + ck, base + ck, C::ZERO);
                set_lower(&mut lower, n, base + ck + 1, base + ck + 1, C::ZERO);
                set_lower(
                    &mut lower,
                    n,
                    base + ck + 1,
                    base + ck,
                    C::new(7.5 + ch as f64, -4.2 - ck as f64 * 0.05),
                );
                exp_pos -= 1;
                exp_neg += 1;
            }
        }
    }

    for j in 0..root_own {
        for i in j..root_own {
            let (gi, gj) = (r0 + i, r0 + j);
            if i < pb - 1 && j < pb - 1 {
                if i == j {
                    let diag = match kind {
                        Symmetric => C::new(10.0 + 0.1 * j as f64, -1.2),
                        Hermitian => C::from(10.0 + 0.1 * j as f64),
                    };
                    set_lower(&mut lower, n, gi, gj, diag);
                    exp_pos += 1;
                } else {
                    set_lower(&mut lower, n, gi, gj, rng.complex(0.04));
                }
            } else if i == j {
                set_lower(&mut lower, n, gi, gj, C::ZERO);
            } else {
                set_lower(&mut lower, n, gi, gj, rng.complex(1e-4));
            }
        }
    }

    for (idx, &dg) in [s - 2, s - 1, 2 * s - 2, 2 * s - 1].iter().enumerate() {
        let rg = r0 + (pb - 1) + idx;
        set_lower(
            &mut lower,
            n,
            rg,
            dg,
            C::new(14.0 + idx as f64 * 1.3, -9.0 - idx as f64 * 0.8),
        );
        exp_pos += 1;
        exp_neg += 1;
    }

    (build_csc(n, |i, j| lower[i * n + j]), exp_pos, exp_neg)
}

#[test]
fn multifrontal_delayed_2x2_straddling_panel_boundaries() {
    // 1) 2-level trees at panel boundaries 16, 32, 64: non-root 2x2 straddling + delayed (own, delayed) 2x2 straddling.
    for &pb in &[16usize, 32, 64] {
        for kind in [Symmetric, Hermitian] {
            let (a, exp_pos, exp_neg) = build_two_level_delayed_tree(pb, kind, 0x6000 + pb as u64);
            for (order, nemin, scaling) in [
                (OrderingStrategy::Natural, 1, false),
                (OrderingStrategy::Natural, 1, true),
                (OrderingStrategy::Natural, pb, false),
                (OrderingStrategy::Amd, pb, true),
            ] {
                let mut solver =
                    ComplexSolver::new(kind, solver_opts(order, scaling, 0, nemin, 0.01)).unwrap();
                let st = solver.factor(&a).unwrap();
                if order == OrderingStrategy::Natural && nemin == 1 {
                    assert!(
                        st.num_supernodes >= 3,
                        "pb={pb} {kind:?}: supernodes={}",
                        st.num_supernodes
                    );
                    assert!(
                        st.num_delayed_pivots >= 4,
                        "pb={pb} {kind:?}: delayed={}",
                        st.num_delayed_pivots
                    );
                    assert!(
                        st.num_2x2_pivots >= 6,
                        "pb={pb} {kind:?}: 2x2={}",
                        st.num_2x2_pivots
                    );
                    assert!(
                        st.max_front_size >= 2 * pb,
                        "pb={pb} {kind:?}: max_front={}",
                        st.max_front_size
                    );
                }
                if kind == Hermitian {
                    assert_eq!(
                        st.inertia,
                        Some(Inertia {
                            positive: exp_pos,
                            negative: exp_neg,
                            zero: 0,
                        }),
                        "pb={pb} {order:?} nemin={nemin} s={scaling}"
                    );
                } else {
                    assert!(st.inertia.is_none());
                }
                verify_solve(
                    &solver,
                    &a,
                    kind,
                    3,
                    0x6100 + pb as u64,
                    1e-12,
                    1e-11,
                    Some(1e-10),
                    &format!("mf-delayed pb={pb} {kind:?} {order:?} nemin={nemin} s={scaling}"),
                );
            }
        }
    }

    // 2) 3-level binary tree (4 grandchildren -> 2 children -> 1 root) with double-delayed columns.
    let (gc_n, ch_n, rt_n) = (18usize, 24usize, 69usize);
    let ch0 = 4 * gc_n;
    let rt0 = ch0 + 2 * ch_n;
    let n = rt0 + rt_n;
    for kind in [Symmetric, Hermitian] {
        let mut rng = Rng::new(0x6500);
        let mut lower = vec![None; n * n];
        let (mut exp_pos, mut exp_neg) = (0usize, 0usize);

        for g in 0..4 {
            let base = g * gc_n;
            let parent_ch = ch0 + (g / 2) * ch_n;
            for j in 0..gc_n {
                for i in j..gc_n {
                    if i < gc_n - 1 && j < gc_n - 1 {
                        if i == j {
                            let d = match kind {
                                Symmetric => C::new(9.0, 1.3),
                                Hermitian => C::from(9.0),
                            };
                            set_lower(&mut lower, n, base + i, base + j, d);
                            exp_pos += 1;
                        } else {
                            set_lower(&mut lower, n, base + i, base + j, rng.complex(0.04));
                        }
                    } else {
                        set_lower(&mut lower, n, base + i, base + j, C::ZERO);
                    }
                }
                for k in 0..ch_n {
                    let v = if j < gc_n - 1 {
                        rng.complex(0.02)
                    } else {
                        C::ZERO
                    };
                    set_lower(&mut lower, n, parent_ch + k, base + j, v);
                }
                for k in 0..rt_n {
                    let v = if j < gc_n - 1 {
                        rng.complex(0.015)
                    } else {
                        rng.complex(1e-4)
                    };
                    set_lower(&mut lower, n, rt0 + k, base + j, v);
                }
            }
        }

        for c in 0..2 {
            let base = ch0 + c * ch_n;
            for j in 0..ch_n {
                for i in j..ch_n {
                    if i < ch_n - 1 && j < ch_n - 1 {
                        if i == j {
                            let d = match kind {
                                Symmetric => C::new(10.0, -1.1),
                                Hermitian => C::from(10.0),
                            };
                            set_lower(&mut lower, n, base + i, base + j, d);
                            exp_pos += 1;
                        } else {
                            set_lower(&mut lower, n, base + i, base + j, rng.complex(0.04));
                        }
                    } else {
                        set_lower(&mut lower, n, base + i, base + j, C::ZERO);
                    }
                }
                for k in 0..rt_n {
                    let v = if j < ch_n - 1 {
                        rng.complex(0.015)
                    } else {
                        rng.complex(1e-4)
                    };
                    set_lower(&mut lower, n, rt0 + k, base + j, v);
                }
            }
        }

        for j in 0..rt_n {
            for i in j..rt_n {
                if i < 63 && j < 63 {
                    if i == j {
                        let d = match kind {
                            Symmetric => C::new(11.0, 0.9),
                            Hermitian => C::from(11.0),
                        };
                        set_lower(&mut lower, n, rt0 + i, rt0 + j, d);
                        exp_pos += 1;
                    } else {
                        set_lower(&mut lower, n, rt0 + i, rt0 + j, rng.complex(0.03));
                    }
                } else if i == j {
                    set_lower(&mut lower, n, rt0 + i, rt0 + j, C::ZERO);
                } else {
                    set_lower(&mut lower, n, rt0 + i, rt0 + j, rng.complex(1e-4));
                }
            }
        }

        let delayed_globals = [
            gc_n - 1,
            2 * gc_n - 1,
            3 * gc_n - 1,
            4 * gc_n - 1,
            ch0 + ch_n - 1,
            ch0 + 2 * ch_n - 1,
        ];
        for (idx, &dg) in delayed_globals.iter().enumerate() {
            set_lower(
                &mut lower,
                n,
                rt0 + 63 + idx,
                dg,
                C::new(16.0 + idx as f64, -11.0 - idx as f64 * 0.5),
            );
            exp_pos += 1;
            exp_neg += 1;
        }

        let a = build_csc(n, |i, j| lower[i * n + j]);
        let mut solver = ComplexSolver::new(
            kind,
            solver_opts(OrderingStrategy::Natural, false, 0, 1, 0.01),
        )
        .unwrap();
        let st = solver.factor(&a).unwrap();
        assert!(
            st.num_supernodes >= 7,
            "3-level {kind:?}: supernodes={}",
            st.num_supernodes
        );
        assert!(
            st.num_delayed_pivots >= 10,
            "3-level {kind:?}: delayed={}",
            st.num_delayed_pivots
        );
        assert!(st.num_2x2_pivots >= 6);
        assert!(st.max_front_size >= 75);
        if kind == Hermitian {
            assert_eq!(
                st.inertia,
                Some(Inertia {
                    positive: exp_pos,
                    negative: exp_neg,
                    zero: 0,
                })
            );
        }
        verify_solve(
            &solver,
            &a,
            kind,
            3,
            0x6600,
            1e-12,
            1e-11,
            Some(1e-10),
            &format!("3-level double-delay {kind:?}"),
        );
    }

    // 3) Delayed-delayed 2x2 pair rejected in child by separator multiplier test (u=0.5),
    //    then landing directly at (31, 32) straddling the 32-col panel boundary in root.
    let (ch_sz, rt_sz) = (20usize, 31usize);
    let n = 2 * ch_sz + rt_sz;
    let r0 = 2 * ch_sz;
    for kind in [Symmetric, Hermitian] {
        let mut rng = Rng::new(0x6800);
        let mut lower = vec![None; n * n];
        for ch in 0..2 {
            let base = ch * ch_sz;
            let active = ch_sz - 2;
            for j in 0..ch_sz {
                for i in j..ch_sz {
                    let v = if i < active && j < active {
                        if i == j {
                            match kind {
                                Symmetric => C::new(10.0, 1.0),
                                Hermitian => C::from(10.0),
                            }
                        } else {
                            rng.complex(0.03)
                        }
                    } else {
                        C::ZERO
                    };
                    set_lower(&mut lower, n, base + i, base + j, v);
                }
                for k in 0..rt_sz {
                    let v = if j < active {
                        rng.complex(0.02)
                    } else {
                        C::ZERO
                    };
                    set_lower(&mut lower, n, r0 + k, base + j, v);
                }
            }
            set_lower(
                &mut lower,
                n,
                base + active + 1,
                base + active,
                C::new(1.0, -0.5),
            );
            let sep0 = C::new(8.0, -6.0);
            let sep1 = C::new(-4.0, 7.0);
            set_lower(&mut lower, n, r0 + 2 * ch, base + active, sep0);
            set_lower(&mut lower, n, r0 + 2 * ch + 1, base + active, sep0);
            set_lower(&mut lower, n, r0 + 2 * ch, base + active + 1, sep1);
            set_lower(&mut lower, n, r0 + 2 * ch + 1, base + active + 1, sep1);
        }
        for j in 0..rt_sz {
            for i in j..rt_sz {
                let v = if i == j {
                    let sgn = if j < 4 && j % 2 == 1 { -1.0 } else { 1.0 };
                    let mag = if j < 4 { 200.0 } else { 12.0 };
                    match kind {
                        Symmetric => C::new(sgn * mag, if j < 4 { 0.0 } else { 0.8 }),
                        Hermitian => C::from(sgn * mag),
                    }
                } else if i < 4 || j < 4 {
                    C::ZERO
                } else {
                    rng.complex(0.03)
                };
                set_lower(&mut lower, n, r0 + i, r0 + j, v);
            }
        }
        let a = build_csc(n, |i, j| lower[i * n + j]);
        let mut solver = ComplexSolver::new(
            kind,
            solver_opts(OrderingStrategy::Natural, false, 0, 1, 0.5),
        )
        .unwrap();
        let st = solver.factor(&a).unwrap();
        assert!(st.num_supernodes >= 3);
        assert!(
            st.num_delayed_pivots >= 4,
            "delayed-pair {kind:?}: delayed={}",
            st.num_delayed_pivots
        );
        assert!(
            st.num_2x2_pivots >= 2,
            "delayed-pair {kind:?}: 2x2={}",
            st.num_2x2_pivots
        );
        verify_solve(
            &solver,
            &a,
            kind,
            2,
            0x6900,
            1e-12,
            1e-11,
            Some(1e-10),
            &format!("delayed-pair-straddle {kind:?}"),
        );
    }
}

#[test]
fn multifrontal_2d_complex_grids_and_saddle_systems() {
    // 1) Complex Symmetric damped Helmholtz 2-DOF/node 9-point 2D grid (16x16x2 => n=512).
    let (gx, gy) = (16usize, 16usize);
    let n = 2 * gx * gy;
    let helmholtz = build_csc(n, |i, j| {
        let ((ni, di), (nj, dj)) = ((i / 2, i % 2), (j / 2, j % 2));
        let (dx, dy) = ((ni % gx).abs_diff(nj % gx), (ni / gx).abs_diff(nj / gx));
        if dx > 1 || dy > 1 {
            return None;
        }
        if i == j {
            let (ix, iy) = (ni % gx, ni / gx);
            let re = if di == 0 {
                2.2 - 0.15 * ((ix + iy) % 4) as f64
            } else {
                -1.8 + 0.1 * ((ix + 2 * iy) % 3) as f64
            };
            Some(C::new(re, if di == 0 { -0.65 } else { 0.45 }))
        } else if ni == nj {
            Some(C::new(0.4, -0.35))
        } else if dx + dy == 1 {
            Some(if di == dj {
                C::new(-1.0, 0.08)
            } else {
                C::new(0.12, -0.09)
            })
        } else {
            Some(if di == dj {
                C::new(-0.25, -0.04)
            } else {
                C::new(-0.05, 0.06)
            })
        }
    });
    let mut max_front_seen = 0usize;
    for order in [
        OrderingStrategy::Amd,
        OrderingStrategy::Amf,
        OrderingStrategy::NestedDissection,
        OrderingStrategy::Auto,
    ] {
        for nemin in [16, 32, 64] {
            let mut solver =
                ComplexSolver::new(Symmetric, solver_opts(order, true, 0, nemin, 0.01)).unwrap();
            let st = solver.factor(&helmholtz).unwrap();
            assert!(st.inertia.is_none());
            max_front_seen = max_front_seen.max(st.max_front_size);
            verify_solve(
                &solver,
                &helmholtz,
                Symmetric,
                4,
                0x7000,
                1e-12,
                1e-11,
                Some(1e-9),
                &format!("helmholtz {order:?} nemin={nemin}"),
            );
        }
    }
    assert!(
        max_front_seen >= 64,
        "helmholtz max_front_size={max_front_seen} < 64"
    );

    // 2) Hermitian 2D magnetic (Peierls-phase) saddle-point grid (14x14x2 => n=392, inertia (196, 196, 0)).
    let (sx, sy) = (14usize, 14usize);
    let m = sx * sy;
    let saddle = build_csc(2 * m, |i, j| {
        let ((ni, di), (nj, dj)) = ((i / 2, i % 2), (j / 2, j % 2));
        let (ix, iy) = (ni % sx, ni / sx);
        let (dx, dy) = (ix.abs_diff(nj % sx), iy.abs_diff(nj / sx));
        if dx > 1 || dy > 1 {
            return None;
        }
        match (di, dj) {
            (0, 0) if ni == nj => Some(C::from(6.0)),
            (0, 0) if dx + dy == 1 => {
                let phase = 0.25 * (ix + iy) as f64;
                Some(C::new(-phase.cos(), -phase.sin()))
            }
            (1, 0) if ni == nj => Some(C::new(2.0, 0.7)),
            (1, 0) if dx + dy == 1 => Some(C::new(0.2, -0.35)),
            (0, 1) if dx + dy == 1 => Some(C::new(0.2, 0.35)),
            (1, 1) if ni == nj => Some(C::ZERO),
            _ => None,
        }
    });

    let mut saddle_max_front = 0usize;
    for order in [
        OrderingStrategy::Amd,
        OrderingStrategy::NestedDissection,
        OrderingStrategy::Auto,
    ] {
        for nemin in [16, 32, 64] {
            for scaling in [false, true] {
                let mut solver =
                    ComplexSolver::new(Hermitian, solver_opts(order, scaling, 0, nemin, 0.01))
                        .unwrap();
                let st = solver.factor(&saddle).unwrap();
                saddle_max_front = saddle_max_front.max(st.max_front_size);
                assert_eq!(
                    st.inertia,
                    Some(Inertia {
                        positive: m,
                        negative: m,
                        zero: 0,
                    }),
                    "magnetic saddle {order:?} nemin={nemin} s={scaling}"
                );
                verify_solve(
                    &solver,
                    &saddle,
                    Hermitian,
                    3,
                    0x7200,
                    1e-12,
                    1e-11,
                    Some(1e-9),
                    &format!("magnetic saddle {order:?} nemin={nemin} s={scaling}"),
                );
            }
        }
    }
    assert!(
        saddle_max_front >= 64,
        "saddle max_front_size={saddle_max_front} < 64"
    );
}

#[test]
fn hermitian_inertia_invariance_across_dense_and_saddle_panels() {
    // 1) Dense congruence A = U D U^H with unit upper-triangular complex U.
    for &(n, pos) in &[(17usize, 17usize), (33, 0), (65, 33), (65, 19), (96, 61)] {
        let neg = n - pos;
        let mut rng = Rng::new(0x8000 + (n * 131 + pos) as u64);
        let mut u = vec![C::ZERO; n * n];
        let scale = 0.25 / (n as f64).sqrt();
        for i in 0..n {
            u[i * n + i] = C::ONE;
            for j in (i + 1)..n {
                u[i * n + j] = rng.complex(scale);
            }
        }
        let d: Vec<f64> = (0..n)
            .map(|k| {
                let is_pos = pos == n || (pos != 0 && (k * pos) / n < ((k + 1) * pos) / n);
                if is_pos {
                    1.0 + 0.5 * ((k % 5) as f64)
                } else {
                    -(1.0 + 0.5 * ((k % 7) as f64))
                }
            })
            .collect();
        assert_eq!(d.iter().filter(|&&v| v > 0.0).count(), pos);
        let mut lower = vec![C::ZERO; n * n];
        for i in 0..n {
            for j in 0..=i {
                let mut sum = C::ZERO;
                for k in i.max(j)..n {
                    sum += u[i * n + k] * (u[j * n + k].conj() * d[k]);
                }
                if i == j {
                    sum.im = 0.0;
                }
                lower[i * n + j] = sum;
            }
        }
        let a = dense_from_slice(n, &lower);
        for (order, scaling, threshold) in [
            (OrderingStrategy::Natural, false, 0.01),
            (OrderingStrategy::Natural, true, 0.5),
            (OrderingStrategy::Amd, true, 0.1),
        ] {
            let mut solver =
                ComplexSolver::new(Hermitian, solver_opts(order, scaling, 0, 32, threshold))
                    .unwrap();
            let st = solver.factor(&a).unwrap();
            assert_eq!(
                st.inertia,
                Some(Inertia {
                    positive: pos,
                    negative: neg,
                    zero: 0,
                }),
                "congruence n={n} pos={pos} {order:?} s={scaling} u={threshold}"
            );
            verify_solve(
                &solver,
                &a,
                Hermitian,
                2,
                0x8100 + n as u64,
                1e-12,
                1e-11,
                Some(1e-10),
                &format!("congruence n={n} pos={pos}"),
            );
        }
    }

    // 2) Dense saddle [[0, B^H], [B, C]] of size 2m has exact inertia (m, m, 0) for any Hermitian C.
    for m in [17usize, 33, 65] {
        let n = 2 * m;
        let mut rng = Rng::new(0x8500 + m as u64);
        let mut lower = vec![C::ZERO; n * n];
        let b_off = 0.25 / (m as f64).sqrt();
        for i in 0..m {
            for j in 0..m {
                lower[(m + i) * n + j] = if i == j {
                    C::new(3.0, if i % 2 == 0 { 1.2 } else { -1.2 })
                } else {
                    rng.complex(b_off)
                };
            }
        }
        for j in 0..m {
            lower[(m + j) * n + (m + j)] = C::from(if j % 3 == 0 { 2.5 } else { -1.7 });
            for i in (j + 1)..m {
                lower[(m + i) * n + (m + j)] = rng.complex(0.1 / (m as f64).sqrt());
            }
        }
        let a = dense_from_slice(n, &lower);
        for (kind, scaling, threshold) in [
            (Hermitian, false, 0.01),
            (Hermitian, true, 0.5),
            (Symmetric, false, 0.01),
        ] {
            let mut solver = ComplexSolver::new(
                kind,
                solver_opts(OrderingStrategy::Natural, scaling, 0, 32, threshold),
            )
            .unwrap();
            let st = solver.factor(&a).unwrap();
            assert!(st.num_2x2_pivots > 0);
            if kind == Hermitian {
                assert_eq!(
                    st.inertia,
                    Some(Inertia {
                        positive: m,
                        negative: m,
                        zero: 0
                    })
                );
            } else {
                assert!(st.inertia.is_none());
            }
            verify_solve(
                &solver,
                &a,
                kind,
                2,
                0x8600 + m as u64,
                1e-12,
                1e-11,
                Some(1e-10),
                &format!("dense-saddle m={m} {kind:?} s={scaling} u={threshold}"),
            );
        }
    }
}

#[test]
fn blocked_cancellation_and_rank_deficiency() {
    // 1) Dense non-dyadic rank-deficient A = V D V^* across panel sizes 33, 65, 97.
    for &n in &[33usize, 65, 97] {
        for nullity in [1usize, 2, 3] {
            let rank = n - nullity;
            for kind in [Symmetric, Hermitian] {
                let mut v = vec![C::ZERO; n * rank];
                for j in 0..rank {
                    v[j * rank + j] = C::ONE;
                    for i in (j + 1)..rank {
                        let re = ((i + 3 * j) % 7) as f64 / 11.0 - 0.3;
                        let im = ((5 * i + j) % 5) as f64 / 13.0 - 0.15;
                        v[i * rank + j] = C::new(re, im) * (0.15 / (n as f64).sqrt());
                    }
                    for r in 0..nullity {
                        let i = rank + r;
                        let re = (((r + 1) * (j + 2)) % 7) as f64 / 7.0 - 1.0 / 3.0;
                        let im = (((r + 2) * (j + 1)) % 11) as f64 / 11.0 - 1.0 / 7.0;
                        v[i * rank + j] = C::new(re, im) * 0.5;
                    }
                }
                let mut d = vec![C::ZERO; rank];
                let (mut exp_pos, mut exp_neg) = (0usize, 0usize);
                for j in 0..rank {
                    let sgn = if j % 2 == 0 { 1.0 } else { -1.0 };
                    if sgn > 0.0 {
                        exp_pos += 1;
                    } else {
                        exp_neg += 1;
                    }
                    d[j] = match kind {
                        Symmetric => C::new(sgn * (2.0 + (j % 3) as f64 / 7.0), sgn / 3.0),
                        Hermitian => C::from(sgn * (2.0 + (j % 3) as f64 / 7.0)),
                    };
                }
                let mut lower = vec![C::ZERO; n * n];
                for i in 0..n {
                    for j in 0..=i {
                        let mut sum = C::ZERO;
                        for k in 0..rank {
                            sum += v[i * rank + k] * d[k] * star(kind, v[j * rank + k]);
                        }
                        if kind == Hermitian && i == j {
                            sum.im = 0.0;
                        }
                        lower[i * n + j] = sum;
                    }
                }
                let a = dense_from_slice(n, &lower);
                for scaling in [false, true] {
                    let mut solver = ComplexSolver::new(
                        kind,
                        solver_opts(OrderingStrategy::Natural, scaling, 2, 32, 0.01),
                    )
                    .unwrap();
                    let res = solver.factor(&a);
                    assert!(
                        matches!(res, Err(SolverError::SingularMatrix { zero_pivots }) if zero_pivots == nullity),
                        "rank-def n={n} nullity={nullity} {kind:?} s={scaling}: got {res:?}"
                    );
                    assert!(solver.stats().is_none());

                    let mut perturbed = a.clone();
                    for r in 0..nullity {
                        let col = rank + r;
                        let p = perturbed.col_ptr[col];
                        assert_eq!(perturbed.row_idx[p], col);
                        perturbed.values[p] += C::from(1e-9);
                    }
                    let st = solver.refactor_values(&perturbed.values).unwrap();
                    if kind == Hermitian {
                        assert_eq!(
                            st.inertia,
                            Some(Inertia {
                                positive: exp_pos + nullity,
                                negative: exp_neg,
                                zero: 0,
                            })
                        );
                    }
                    verify_solve(
                        &solver,
                        &perturbed,
                        kind,
                        1,
                        0x9000 + (n * 7 + nullity) as u64,
                        1e-12,
                        1e-10,
                        None,
                        &format!("perturbed n={n} nullity={nullity} {kind:?} s={scaling}"),
                    );
                }
            }
        }
    }

    // 2) Isotropic cancellation after a 64-column dense panel (n=65):
    //    w^T w = 0 => Symmetric singular(1); w^H w > 0 => Hermitian nonsingular with inertia (64, 1, 0).
    {
        let p = 64usize;
        let n = p + 1;
        let mut l0 = vec![0.0_f64; p * p];
        for j in 0..p {
            l0[j * p + j] = 1.0;
            for i in (j + 1)..p {
                l0[i * p + j] = (((i * 7 + j * 3) % 11) as f64 / 11.0 - 0.45) * 0.04;
            }
        }
        let mut w = vec![C::ZERO; p];
        for k in 0..(p / 2) {
            let ck = C::new(1.0 + (k % 7) as f64 / 7.0, 0.25 + (k % 5) as f64 / 11.0);
            w[2 * k] = ck;
            w[2 * k + 1] = C::new(-ck.im, ck.re);
        }
        let mut lower = vec![C::ZERO; n * n];
        for i in 0..p {
            for j in 0..=i {
                let sum: f64 = (0..=j).map(|k| l0[i * p + k] * l0[j * p + k]).sum();
                lower[i * n + j] = C::from(sum);
            }
        }
        for j in 0..p {
            let mut sum = C::ZERO;
            for k in 0..=j {
                sum += w[k] * l0[j * p + k];
            }
            lower[p * n + j] = sum;
        }
        let a = dense_from_slice(n, &lower);

        for scaling in [false, true] {
            let mut sym = ComplexSolver::new(
                Symmetric,
                solver_opts(OrderingStrategy::Natural, scaling, 0, 32, 0.01),
            )
            .unwrap();
            assert!(
                matches!(
                    sym.factor(&a),
                    Err(SolverError::SingularMatrix { zero_pivots: 1 })
                ),
                "isotropic symmetric s={scaling} must be singular"
            );

            let mut herm = ComplexSolver::new(
                Hermitian,
                solver_opts(OrderingStrategy::Natural, scaling, 0, 32, 0.01),
            )
            .unwrap();
            let st = herm.factor(&a).unwrap();
            assert_eq!(
                st.inertia,
                Some(Inertia {
                    positive: p,
                    negative: 1,
                    zero: 0
                })
            );
            verify_solve(
                &herm,
                &a,
                Hermitian,
                2,
                0x9200,
                1e-12,
                1e-11,
                Some(1e-10),
                &format!("isotropic hermitian s={scaling}"),
            );
        }
    }

    // 3) 2x2 Schur complement after a 64-column dense panel:
    //    [[1, i], [i, 1]] => Hermitian singular(1), Symmetric nonsingular (det=2).
    //    [[1, i], [i, -1]] => Symmetric singular(1), Hermitian nonsingular (det=-2).
    {
        let p = 64usize;
        let n = p + 2;
        let mut l0 = vec![0.0_f64; p * p];
        for j in 0..p {
            l0[j * p + j] = 1.0;
            for i in (j + 1)..p {
                l0[i * p + j] = (((i * 5 + j * 11) % 13) as f64 / 13.0 - 0.45) * 0.04;
            }
        }
        let mut w = [[0.0_f64; 64]; 2];
        for k in 0..p {
            w[0][k] = ((k % 7) as f64 - 3.0) / 11.0;
            w[1][k] = ((k % 5) as f64 - 2.0) / 7.0;
        }
        let mut wwt = [[0.0_f64; 2]; 2];
        for r in 0..2 {
            for c in 0..=r {
                wwt[r][c] = (0..p).map(|k| w[r][k] * w[c][k]).sum();
            }
        }
        for (s11, sym_singular) in [(1.0_f64, false), (-1.0_f64, true)] {
            let mut lower = vec![C::ZERO; n * n];
            for i in 0..p {
                for j in 0..=i {
                    let sum: f64 = (0..=j).map(|k| l0[i * p + k] * l0[j * p + k]).sum();
                    lower[i * n + j] = C::from(sum);
                }
            }
            for r in 0..2 {
                for j in 0..p {
                    let sum: f64 = (0..=j).map(|k| w[r][k] * l0[j * p + k]).sum();
                    lower[(p + r) * n + j] = C::from(sum);
                }
            }
            lower[p * n + p] = C::from(1.0 + wwt[0][0]);
            lower[(p + 1) * n + p] = C::new(wwt[1][0], 1.0);
            lower[(p + 1) * n + (p + 1)] = C::from(s11 + wwt[1][1]);
            let a = dense_from_slice(n, &lower);

            for kind in [Symmetric, Hermitian] {
                let expect_singular = (kind == Symmetric) == sym_singular;
                let mut solver = ComplexSolver::new(
                    kind,
                    solver_opts(OrderingStrategy::Natural, false, 0, 32, 0.01),
                )
                .unwrap();
                let res = solver.factor(&a);
                if expect_singular {
                    assert!(
                        matches!(res, Err(SolverError::SingularMatrix { zero_pivots: 1 })),
                        "schur-split s11={s11} {kind:?}: got {res:?}"
                    );
                } else {
                    let st = res.unwrap();
                    if kind == Hermitian {
                        assert_eq!(
                            st.inertia,
                            Some(Inertia {
                                positive: p + 1,
                                negative: 1,
                                zero: 0
                            })
                        );
                    }
                    verify_solve(
                        &solver,
                        &a,
                        kind,
                        2,
                        0x9300,
                        1e-12,
                        1e-11,
                        Some(1e-10),
                        &format!("schur-split s11={s11} {kind:?}"),
                    );
                }
            }
        }
    }

    // 4) Multifrontal cancellation across 4 panel-sized children (size 18 each -> 2-node hub).
    {
        const NUM_CH: usize = 4;
        const CH_SZ: usize = 18;
        let hub = NUM_CH * CH_SZ;
        let n = hub + 2;
        for kind in [Symmetric, Hermitian] {
            let mut lower = vec![None; n * n];
            let mut hub_sum = [[C::ZERO; 2]; 2];
            for ch in 0..NUM_CH {
                let base = ch * CH_SZ;
                let mut l = vec![C::ZERO; CH_SZ * CH_SZ];
                let mut d = vec![C::ZERO; CH_SZ];
                let mut w = [[C::ZERO; CH_SZ]; 2];
                for j in 0..CH_SZ {
                    l[j * CH_SZ + j] = C::ONE;
                    for i in (j + 1)..CH_SZ {
                        let re = (((ch + 1) * i + 3 * j) % 7) as f64 / 7.0 - 1.0 / 3.0;
                        let im = ((i + 5 * j + ch) % 11) as f64 / 11.0 - 1.0 / 7.0;
                        l[i * CH_SZ + j] = C::new(re, im) * 0.08;
                    }
                    let sgn = if (j + ch) % 2 == 0 { 1.0 } else { -1.0 };
                    d[j] = match kind {
                        Symmetric => C::new(sgn * (3.0 + (j % 3) as f64 / 7.0), sgn / 3.0),
                        Hermitian => C::from(sgn * (3.0 + (j % 3) as f64 / 7.0)),
                    };
                    for r in 0..2 {
                        let re = (((r + 1) * (j + 1) + ch) % 7) as f64 / 7.0;
                        let im = (((r + 2) * (j + 3) + ch) % 11) as f64 / 11.0;
                        w[r][j] = C::new(re, im) * 0.4;
                    }
                }
                for i in 0..CH_SZ {
                    for j in 0..=i {
                        let mut sum = C::ZERO;
                        for k in 0..=j {
                            sum += l[i * CH_SZ + k] * d[k] * star(kind, l[j * CH_SZ + k]);
                        }
                        if kind == Hermitian && i == j {
                            sum.im = 0.0;
                        }
                        set_lower(&mut lower, n, base + i, base + j, sum);
                    }
                }
                for r in 0..2 {
                    for j in 0..CH_SZ {
                        let mut sum = C::ZERO;
                        for k in 0..=j {
                            sum += w[r][k] * d[k] * star(kind, l[j * CH_SZ + k]);
                        }
                        set_lower(&mut lower, n, hub + r, base + j, sum);
                    }
                }
                for r in 0..2 {
                    for c in 0..=r {
                        for k in 0..CH_SZ {
                            hub_sum[r][c] += w[r][k] * d[k] * star(kind, w[c][k]);
                        }
                    }
                }
            }
            if kind == Hermitian {
                hub_sum[0][0].im = 0.0;
                hub_sum[1][1].im = 0.0;
            }
            set_lower(&mut lower, n, hub, hub, hub_sum[0][0]);
            set_lower(&mut lower, n, hub + 1, hub, hub_sum[1][0]);
            set_lower(&mut lower, n, hub + 1, hub + 1, hub_sum[1][1]);
            let mut a = build_csc(n, |i, j| lower[i * n + j]);
            for nemin in [1, 16] {
                let mut solver = ComplexSolver::new(
                    kind,
                    solver_opts(OrderingStrategy::Natural, true, 2, nemin, 0.01),
                )
                .unwrap();
                let res = solver.factor(&a);
                assert!(
                    matches!(res, Err(SolverError::SingularMatrix { zero_pivots: 2 })),
                    "mf-cancel {kind:?} nemin={nemin}: got {res:?}"
                );
                let (p0, p1) = (a.col_ptr[hub], a.col_ptr[hub + 1]);
                a.values[p0] += C::from(1e-9);
                a.values[p1] += C::from(-1e-9);
                solver.refactor_values(&a.values).unwrap();
                verify_solve(
                    &solver,
                    &a,
                    kind,
                    1,
                    0x9400,
                    1e-12,
                    1e-10,
                    None,
                    &format!("mf-cancel-shifted {kind:?} nemin={nemin}"),
                );
                a.values[p0] -= C::from(1e-9);
                a.values[p1] -= C::from(-1e-9);
            }
        }
    }

    // 5) Cancelling multiplier paths across both multi-supernode (nemin=16, 32) and single dense front (n=96).
    {
        let n = 96usize;
        let b_val = C::new(4.0, 2.0);
        let sparse_chain = build_csc(n, |i, j| {
            if i == j {
                Some(C::from(if j % 2 == 0 { 1.0 } else { -1.0 }))
            } else if i / 2 == j / 2 + 1 {
                Some(b_val)
            } else {
                None
            }
        });
        let dense_chain = build_csc(n, |i, j| {
            if i == j {
                Some(C::from(if j % 2 == 0 { 1.0 } else { -1.0 }))
            } else if i / 2 == j / 2 + 1 {
                Some(b_val)
            } else {
                Some(C::ZERO)
            }
        });
        for kind in [Symmetric, Hermitian] {
            for (mat, nemin, expect_dense) in [
                (&sparse_chain, 16usize, false),
                (&sparse_chain, 32, false),
                (&dense_chain, 128, true),
            ] {
                let mut solver = ComplexSolver::new(
                    kind,
                    solver_opts(OrderingStrategy::Natural, false, 0, nemin, 0.01),
                )
                .unwrap();
                let st = solver.factor(mat).unwrap();
                if expect_dense {
                    assert_eq!(st.max_front_size, n);
                }
                if kind == Hermitian {
                    assert_eq!(
                        st.inertia,
                        Some(Inertia {
                            positive: n / 2,
                            negative: n / 2,
                            zero: 0
                        })
                    );
                }
                verify_solve(
                    &solver,
                    mat,
                    kind,
                    2,
                    0x9500,
                    1e-12,
                    1e-11,
                    Some(1e-10),
                    &format!("reassess-paths {kind:?} nemin={nemin} dense={expect_dense}"),
                );
            }
        }
    }
}

#[test]
fn structural_singularity_and_equilibration_at_panel_scale() {
    // 1) Structural zero columns at panel boundaries [15, 31, 63, 64] (explicit and omitted).
    let n = 68usize;
    let zero_cols = [15usize, 31, 63, 64];
    for kind in [Symmetric, Hermitian] {
        let base = dense_indefinite_matrix(n, kind, 0xa000);
        for explicit in [false, true] {
            let mut col_ptr = vec![0];
            let mut row_idx = Vec::new();
            let mut values = Vec::new();
            for j in 0..n {
                for p in base.col_ptr[j]..base.col_ptr[j + 1] {
                    let i = base.row_idx[p];
                    if zero_cols.contains(&i) || zero_cols.contains(&j) {
                        if explicit {
                            row_idx.push(i);
                            values.push(C::ZERO);
                        }
                    } else {
                        row_idx.push(i);
                        values.push(base.values[p]);
                    }
                }
                col_ptr.push(row_idx.len());
            }
            let mat = Matrix::from_lower_csc(n, col_ptr, row_idx, values).unwrap();
            let mut solver = ComplexSolver::new(
                kind,
                solver_opts(OrderingStrategy::Natural, true, 2, 32, 0.01),
            )
            .unwrap();
            let res = solver.factor(&mat);
            assert!(
                matches!(res, Err(SolverError::SingularMatrix { zero_pivots: 4 })),
                "struct-zero {kind:?} explicit={explicit}: got {res:?}"
            );
            assert!(solver.stats().is_none());
            if explicit {
                solver.refactor_values(&base.values).unwrap();
                verify_solve(
                    &solver,
                    &base,
                    kind,
                    2,
                    0xa100,
                    1e-12,
                    1e-11,
                    Some(1e-10),
                    &format!("struct-zero-recover {kind:?}"),
                );
            }
        }
    }

    // 2) Wide-scaled dense 65x65 (2^-30..2^30 across panel boundaries) + mixed-exponent solve_batch.
    let m = 65usize;
    for kind in [Symmetric, Hermitian] {
        let base = dense_indefinite_matrix(m, kind, 0xa500);
        let scales: Vec<f64> = (0..m)
            .map(|i| 2.0_f64.powi(-30 + ((i * 60) / (m - 1)) as i32))
            .collect();
        let mut scaled = base.clone();
        for j in 0..m {
            for p in scaled.col_ptr[j]..scaled.col_ptr[j + 1] {
                let i = scaled.row_idx[p];
                scaled.values[p] = scaled.values[p] * (scales[i] * scales[j]);
            }
        }
        let mut base_solver = ComplexSolver::new(
            kind,
            solver_opts(OrderingStrategy::Natural, false, 0, 32, 0.01),
        )
        .unwrap();
        let base_inertia = base_solver.factor(&base).unwrap().inertia;

        for ir in [0, 2] {
            let mut solver = ComplexSolver::new(
                kind,
                solver_opts(OrderingStrategy::Natural, true, ir, 32, 0.01),
            )
            .unwrap();
            let st = solver.factor(&scaled).unwrap();
            assert_eq!(st.inertia, base_inertia);
            let mut rng = Rng::new(0xa600);
            let x_true: Vec<C> = (0..m).map(|i| rng.complex(1.0) / scales[i]).collect();
            let b = spmv(&scaled, kind, &x_true);
            let x = solver.solve(&b).unwrap();
            let (nb, cb) = backward_errors(&scaled, kind, &x, &b);
            let tol = if ir == 0 { 1e-11 } else { 1e-13 };
            assert!(
                nb <= tol && cb <= tol,
                "wide-scale {kind:?} ir={ir}: nb={nb:e} cb={cb:e}"
            );
            for i in 0..m {
                let rel = (x[i] - x_true[i]).norm() / x_true[i].norm();
                assert!(
                    rel < 1e-10,
                    "wide-scale {kind:?} ir={ir} row={i}: rel err {rel:e}"
                );
            }
        }

        let mut batch_solver = ComplexSolver::new(
            kind,
            solver_opts(OrderingStrategy::Natural, true, 2, 32, 0.01),
        )
        .unwrap();
        batch_solver.factor(&base).unwrap();
        let mut rng = Rng::new(0xa700);
        let col_scales = [0.0, 1e150, 1e-150, 1.0, 1e-280];
        let mut x_true_batch = Vec::with_capacity(m * col_scales.len());
        let mut b_batch = Vec::with_capacity(m * col_scales.len());
        for &cs in &col_scales {
            let xt: Vec<C> = (0..m).map(|_| rng.complex(cs)).collect();
            b_batch.extend_from_slice(&spmv(&base, kind, &xt));
            x_true_batch.extend_from_slice(&xt);
        }
        let sol = batch_solver
            .solve_batch(&b_batch, col_scales.len())
            .unwrap();
        for (c, &cs) in col_scales.iter().enumerate() {
            let xs = &sol[c * m..(c + 1) * m];
            let bs = &b_batch[c * m..(c + 1) * m];
            let xt = &x_true_batch[c * m..(c + 1) * m];
            if cs == 0.0 {
                assert!(xs.iter().all(|&z| z == C::ZERO));
            } else {
                let (nb, cb) = backward_errors(&base, kind, xs, bs);
                assert!(
                    nb < 1e-12 && cb < 1e-11,
                    "mixed-batch {kind:?} col={c}: nb={nb:e} cb={cb:e}"
                );
                let fe = rel_forward_err(xs, xt);
                assert!(fe < 1e-10, "mixed-batch {kind:?} col={c}: fwd={fe:e}");
            }
        }
    }
}
