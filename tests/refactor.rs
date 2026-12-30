//! Deterministic changing-value reproductions from the independent alpha review.
//! Jacobi runs before diagonal congruence, so the oracle does not lose
//! small eigenvalues when units change by dozens of binary exponents.
use native_hsl::{NativeHslSolver, OrderingStrategy, SolverOptions, SymCscMatrix};
use std::collections::BTreeSet;

struct G(u64);
impl G {
    fn n(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn k(&mut self, k: usize) -> usize {
        ((self.n() >> 20) as usize) % k
    }
    fn f(&mut self) -> f64 {
        (self.n() >> 11) as f64 / (1u64 << 53) as f64
    }
}
fn dense(m: &SymCscMatrix) -> Vec<Vec<f64>> {
    let mut a = vec![vec![0.; m.n]; m.n];
    for j in 0..m.n {
        for p in m.col_ptr[j]..m.col_ptr[j + 1] {
            let i = m.row_idx[p];
            a[i][j] = m.values[p];
            a[j][i] = m.values[p];
        }
    }
    a
}
fn jacobi(mut a: Vec<Vec<f64>>) -> Vec<f64> {
    let n = a.len();
    for _ in 0..60 {
        let (mut off, mut dg) = (0., 0.);
        for i in 0..n {
            dg += a[i][i] * a[i][i];
            for j in 0..i {
                off += a[i][j] * a[i][j]
            }
        }
        if off <= 1e-31 * (dg + off) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                if a[p][q] == 0. {
                    continue;
                }
                let th = (a[q][q] - a[p][p]) / (2. * a[p][q]);
                let sg = if th >= 0. { 1. } else { -1. };
                let t = if th.abs() > 1e150 {
                    0.5 / th
                } else {
                    sg / (th.abs() + (th * th + 1.).sqrt())
                };
                let c = 1. / (t * t + 1.).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (x, y) = (a[k][p], a[k][q]);
                    a[k][p] = c * x - s * y;
                    a[k][q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p][k], a[q][k]);
                    a[p][k] = c * x - s * y;
                    a[q][k] = s * x + c * y;
                }
            }
        }
    }
    (0..n).map(|i| a[i][i]).collect()
}
fn pattern(g: &mut G) -> (usize, Vec<(usize, usize)>, usize) {
    let kind = g.k(6);
    let n = 4 + if g.k(4) == 0 { g.k(150) } else { g.k(45) };
    let mut e = BTreeSet::new();
    let mut np = n;
    match kind {
        0 => {
            for _ in 0..n * (1 + g.k(3)) {
                let (i, j) = (g.k(n), g.k(n));
                e.insert((i.max(j), i.min(j)));
            }
        }
        1..=3 => {
            np = (n * (5 + g.k(4))) / 10;
            for i in 0..np {
                if g.k(3) > 0 && i + 1 < np {
                    e.insert((i + 1, i));
                }
                if g.k(5) == 0 && i + 7 < np {
                    e.insert((i + 7, i));
                }
            }
            for c in np..n {
                for _ in 0..1 + g.k(4) {
                    e.insert((c, g.k(np)));
                }
            }
        }
        4 => {
            for i in 0..n - 1 {
                e.insert((i + 1, i));
                if g.k(4) == 0 {
                    let h = g.k(n);
                    e.insert((i.max(h), i.min(h)));
                }
            }
        }
        _ => {
            let hub = 1 + g.k(3);
            for h in 0..hub {
                for i in hub..n {
                    if g.k(3) > 0 {
                        e.insert((i, h));
                    }
                }
            }
            for _ in 0..n / 3 {
                let (i, j) = (g.k(n), g.k(n));
                e.insert((i.max(j), i.min(j)));
            }
        }
    }
    for i in 0..n {
        if g.k(8) > 0 {
            e.insert((i, i));
        }
    }
    (n, e.into_iter().collect(), np)
}
fn vals(g: &mut G, m: &mut SymCscMatrix, np: usize, mode: usize) {
    for j in 0..m.n {
        for p in m.col_ptr[j]..m.col_ptr[j + 1] {
            let i = m.row_idx[p];
            m.values[p] = if i == j {
                if j >= np {
                    if mode == 1 {
                        -(2f64.powi(-(g.k(30) as i32)))
                    } else {
                        0.
                    }
                } else {
                    match mode {
                        0 => [0., 1., -1., 2., 3., -2.][g.k(6)],
                        1 => 2f64.powi(g.k(30) as i32 - 10) + 4.,
                        2 => 0.,
                        _ => g.f() * 4. - 1.5,
                    }
                }
            } else {
                match mode {
                    0 | 2 => {
                        let z = if g.k(3) == 0 { 5 } else { 4 };
                        [1., -1., 2., -3., 0.][g.k(z)]
                    }
                    _ => g.f() * 2. - 1.,
                }
            }
        }
    }
}
fn sweep(seed: u64, count: usize) {
    let mut g = G(seed.wrapping_mul(0x9E3779B97F4A7C15) | 1);
    let mut checked = 0;
    for it in 0..count {
        let (n, e, np) = pattern(&mut g);
        let (rows, cols): (Vec<_>, Vec<_>) = e.into_iter().unzip();
        let mut m = SymCscMatrix::from_triplets(n, &rows, &cols, &vec![1.; rows.len()]).unwrap();
        let mode0 = g.k(4);
        let ipopt = g.k(3) == 0;
        let opts = SolverOptions {
            pivot_threshold: if ipopt {
                1e-8
            } else {
                [0.01, 0.1, 0.5, 1e-4][g.k(4)]
            },
            scaling: !ipopt || g.k(2) == 0,
            nemin: [1, 6, 16, 32][g.k(4)],
            num_threads: 1 + g.k(2),
            max_ir_steps: [0, 2][g.k(2)],
            ..Default::default()
        };
        let pattern_only = g.k(2) == 0;
        let ordering = [
            OrderingStrategy::Auto,
            OrderingStrategy::Amd,
            OrderingStrategy::Natural,
            OrderingStrategy::NestedDissection,
        ][g.k(4)];
        let unit = if opts.scaling { g.k(3) } else { 0 };
        let d: Vec<f64> = (0..n)
            .map(|_| match unit {
                0 => 1.,
                1 => 2f64.powi(g.k(24) as i32 - 12),
                _ => 2f64.powi(g.k(200) as i32 - 100),
            })
            .collect();
        let mut solver = NativeHslSolver::new(SolverOptions { ordering, ..opts });
        if pattern_only {
            solver.analyze(&m).unwrap();
        }
        for step in 0..4 {
            let mode = if g.k(3) == 0 { g.k(4) } else { mode0 };
            vals(&mut g, &mut m, np, mode);
            let ev = jacobi(dense(&m));
            for j in 0..n {
                for p in m.col_ptr[j]..m.col_ptr[j + 1] {
                    m.values[p] *= d[j] * d[m.row_idx[p]];
                }
            }
            if step == 0 && !pattern_only {
                solver.analyze(&m).unwrap();
            }
            let norm = ev.iter().fold(0f64, |x, y| x.max(y.abs()));
            // Exclude small nonzero eigenvalues the oracle cannot separate.
            if norm == 0.
                || ev
                    .iter()
                    .any(|x| x.abs() > 1e-12 * norm && x.abs() < 1e-6 * norm)
            {
                continue;
            }
            let pos = ev.iter().filter(|&&x| x > 1e-10 * norm).count();
            let neg = ev.iter().filter(|&&x| x < -1e-10 * norm).count();
            let inertia = solver.refactor_values(&m.values).unwrap().inertia;
            assert_eq!(
                (inertia.positive, inertia.negative, inertia.zero),
                (pos, neg, n - pos - neg),
                "seed {seed}, case {it}, step {step}, n={n}"
            );
            checked += 1;
        }
    }
    assert!(checked >= count);
}

#[test]
fn seeded_inertia() {
    sweep(1, 32);
}

#[test]
#[ignore = "extended dense Jacobi oracle"]
fn inertia_sweep() {
    sweep(1, 256);
}

#[test]
fn first_values_choose_matching_once() {
    // Each clique has strong pairs across its two halves. The clique
    // columns are interleaved globally so a band ordering cannot apply.
    let n = 4000;
    let mut a = SymCscMatrix {
        n,
        col_ptr: vec![0],
        row_idx: vec![],
        values: vec![],
    };
    for j in 0..n {
        for i in (j..n).step_by(25) {
            a.row_idx.push(i);
            a.values.push(if i == j {
                if j < n / 4 { 0.5 } else { 0. }
            } else if i - j == n / 2 {
                2.
            } else {
                0.0001
            });
        }
        a.col_ptr.push(a.row_idx.len());
    }
    let opts = SolverOptions {
        num_threads: 1,
        ..Default::default()
    };
    let direct = native_hsl::symbolic::analyze(&a, &opts).unwrap();
    let mut pattern = a.clone();
    pattern.values.fill(1.);
    for values_only in [true, false] {
        let mut solver = NativeHslSolver::new(opts.clone());
        assert_ne!(solver.analyze(&pattern).unwrap().perm, direct.perm);
        if values_only {
            solver.refactor_values(&a.values).unwrap();
        } else {
            solver.factor(&a).unwrap();
        }
        assert_eq!(solver.symbolic().unwrap().perm, direct.perm);
        let mut rhs = vec![0.; n];
        a.spmv(&vec![1.; n], &mut rhs);
        assert!(
            solver
                .solve(&rhs)
                .unwrap()
                .iter()
                .all(|x| (x - 1.).abs() < 1e-10)
        );
        solver.refactor_values(&pattern.values).unwrap();
        assert_eq!(solver.symbolic().unwrap().perm, direct.perm);
    }
}

#[test]
#[ignore = "set BRAINPC2_MTX to the SuiteSparse Matrix Market file"]
fn brainpc2_refactors() {
    let path = std::env::var("BRAINPC2_MTX").unwrap();
    let mut a = SymCscMatrix::from_mtx_file(std::path::Path::new(&path)).unwrap();
    // Model an IPM caller which stores all diagonal slots, including zeros.
    let mut rows: Vec<_> = (0..a.n).collect();
    let mut cols = rows.clone();
    let mut values = vec![0.; a.n];
    for j in 0..a.n {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            rows.push(a.row_idx[p]);
            cols.push(j);
            values.push(a.values[p]);
        }
    }
    a = SymCscMatrix::from_triplets(a.n, &rows, &cols, &values).unwrap();
    for eps in [0.001, 0.1] {
        let mut rng = G(77);
        let mut solver = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            ..Default::default()
        });
        solver.analyze(&a).unwrap();
        for step in 0..7 {
            let v: Vec<_> = a.values.iter().map(|x| x * (1. + eps * rng.f())).collect();
            let st = solver.refactor_values(&v).unwrap();
            eprintln!(
                "{eps} step {step}: {} delays, {} entries, {:.2} ms",
                st.num_delayed_pivots, st.nnz_l, st.factor_ms
            );
            assert!(st.num_delayed_pivots < 50000 && st.nnz_l < 600000);
        }
    }
}
