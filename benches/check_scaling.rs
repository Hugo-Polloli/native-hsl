//! Same driver for both releases. Test inertia, regularization counts and
//! identifiable solution components in known units, with refinement off.

use native_hsl::{NativeHslSolver, OrderingStrategy, SolverOptions, SymCscMatrix};

const LIMIT: f64 = 1e-10;
const ORDERS: [OrderingStrategy; 3] = [
    OrderingStrategy::Natural,
    OrderingStrategy::Amd,
    OrderingStrategy::Auto,
];

#[derive(Default)]
struct Counts {
    factor: usize,
    rank: usize,
    solve: usize,
    accuracy: usize,
    ok: usize,
    max_error: f64,
}

impl Counts {
    fn report(&self, name: &str) {
        println!(
            "{name},{},{},{},{},{},{:.17e}",
            self.factor, self.rank, self.solve, self.accuracy, self.ok, self.max_error
        );
    }
}

// Rows [0..p) form a nonsingular principal matrix with 'negative' negative
// eigenvalues. The suffix is empty, one isolated row, or two identical
// constraints on a hub followed by optional positive identity rows.
// Eliminating a constraint and its hub adds one eigenvalue of each sign,
// leaving the leading matrix unchanged and one redundant equation.
struct Case {
    a: SymCscMatrix,
    p: usize,
    negative: usize,
    units: Vec<f64>,
}

impl Case {
    fn check(&self, solver: &mut NativeHslSolver, first: bool, out: &mut Counts) {
        let a = &self.a;
        let info = if first {
            solver.factor(a)
        } else {
            solver.refactor_values(&a.values)
        };
        let Ok(stats) = info else {
            out.factor += 1;
            return;
        };
        let duplicate = a.n >= self.p + 3;
        let zero = usize::from(a.n > self.p);
        let negative = self.negative + usize::from(duplicate);
        // A perturbed zero can acquire either sign. Keep checking
        // every other sign even when regularization was requested.
        if stats.inertia.zero + stats.num_static_reg != zero
            || stats.inertia.negative < negative
            || stats.inertia.negative > negative + stats.num_static_reg
            || stats.inertia.negative + stats.inertia.positive + stats.inertia.zero != a.n
        {
            out.rank += 1;
            return;
        }

        // Assemble b = A (1 / units) independently of both solvers.
        let mut b = vec![0.; a.n];
        for j in 0..a.n {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                b[i] += a.values[p] / self.units[j];
                if i != j {
                    b[j] += a.values[p] / self.units[i];
                }
            }
        }
        let Ok(x) = solver.solve(&b) else {
            out.solve += 1;
            return;
        };
        let mut error = 0.0_f64;
        for (i, &xi) in x.iter().enumerate() {
            if i < self.p || i >= self.p + 2 {
                let v = xi * self.units[i] - 1.;
                error = error.max(v.abs());
            }
        }
        // Only the sum is identifiable in a pair of duplicate rows.
        if duplicate {
            error = error.max(((x[self.p] + x[self.p + 1]) * self.units[self.p] - 2.).abs());
        }
        if !x.iter().all(|v| v.is_finite()) || error >= LIMIT {
            out.accuracy += 1;
        } else {
            out.ok += 1;
            out.max_error = out.max_error.max(error);
        }
    }
}

fn sweep(count: &mut Counts, span: i32, nemin: usize, build: impl Fn(i32, bool) -> Case) {
    for explicit in [false, true] {
        let scaled = build(span, explicit);
        let unit = build(0, explicit);
        assert_eq!(unit.a.col_ptr, scaled.a.col_ptr);
        assert_eq!(unit.a.row_idx, scaled.a.row_idx);
        for ordering in ORDERS {
            for static_reg in [0., 1e-10] {
                let mut solver = NativeHslSolver::new(SolverOptions {
                    ordering,
                    static_reg,
                    nemin,
                    max_ir_steps: 0,
                    num_threads: 1,
                    ..Default::default()
                });
                for (i, case) in [&scaled, &unit, &scaled].into_iter().enumerate() {
                    case.check(&mut solver, i == 0, count);
                }
            }
        }
    }
}

// A unit tridiagonal path of even order with a single leading diagonal.
// Its determinant is (-1)^(p/2) before the diagonal congruence D W D.
// The final Schur pivot can be tiny even though every row maximum is one.
fn path(p: usize, span: i32, extra: usize, fixed_hub: bool, explicit: bool) -> Case {
    let n = p + extra;
    let mut units = vec![1.; n];
    let mut ptr = vec![0];
    let mut row = Vec::new();
    let mut values = Vec::new();
    for j in 0..n {
        let mut add = |i, v| {
            row.push(i);
            values.push(v);
        };
        if j == 0 || (extra == 3 && j == n - 1) {
            add(j, 1.);
        } else if explicit {
            add(j, 0.);
        }
        if j + 1 < p {
            let v = if j % 2 == 0 && j + 2 < p {
                2_f64.powi(-span)
            } else {
                1.
            };
            add(j + 1, v);
            units[j + 1] = v / units[j];
        } else if extra == 3 && j + 1 == p {
            add(n - 1, if fixed_hub { 0.5 } else { 0.5 * units[j] });
            if fixed_hub {
                // Normalize all three incident couplings. The hub's
                // diagonal in W then tends to zero as the spread grows.
                units[p] = units[j];
                units[p + 1] = units[j];
                units[n - 1] = 1. / units[j];
            }
        } else if extra == 3 && j < n - 1 {
            add(n - 1, 1.);
        }
        ptr.push(row.len());
    }
    Case {
        a: SymCscMatrix::from_lower_csc(n, ptr, row, values).unwrap(),
        p,
        negative: p / 2,
        units,
    }
}

fn regularized(n: usize, span: i32, explicit: bool) -> Case {
    // The leading minor of order two has negative determinant. The
    // order-three determinant is negative, giving inertia (2,1,0).
    let t = 2_f64.powi(span);
    let mut units = vec![1.; n];
    units[..3].copy_from_slice(&[t, 1. / t, 1. / t]);
    let mut ptr = vec![0];
    let mut row = Vec::new();
    let mut values = Vec::new();
    for j in 0..n {
        let mut add = |i, v| {
            row.push(i);
            values.push(v);
        };
        match j {
            0 => {
                add(0, 1.);
                add(1, 1.1);
                add(2, 1.3);
                if n >= 6 {
                    add(5, 0.5);
                }
            }
            1 => {
                add(1, 0.);
                add(2, 0.3 / t / t);
            }
            2 => add(2, 2. / t / t),
            3 | 4 => {
                if explicit {
                    add(j, 0.);
                }
                if n >= 6 {
                    add(5, 1.);
                }
            }
            _ => add(j, 1.),
        }
        ptr.push(row.len());
    }
    Case {
        a: SymCscMatrix::from_lower_csc(n, ptr, row, values).unwrap(),
        p: 3,
        negative: 1,
        units,
    }
}

fn main() {
    println!("case,factor_failed,wrong_rank,solve_failed,wrong_solution,ok,max_ok_error");
    for (name, extra, fixed) in [
        ("path", 0, false),
        ("path_empty", 1, false),
        ("path_fixed_hub", 3, true),
        ("path_scaled_hub", 3, false),
    ] {
        let mut count = Counts::default();
        for p in [8, 10, 16, 24, 64, 100] {
            for span in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 16, 20, 25, 30] {
                if (p / 2 - 1) * span > 405 {
                    continue;
                }
                for nemin in [1, 32] {
                    sweep(&mut count, span as i32, nemin, |e, z| {
                        path(p, e, extra, fixed, z)
                    });
                }
            }
        }
        count.report(name);
    }
    for (name, sizes) in [
        ("saddle_empty", &[4][..]),
        ("saddle_hub", &[6, 17, 256, 2051][..]),
    ] {
        let mut count = Counts::default();
        for &n in sizes {
            for span in [0, 8, 12, 15, 20, 23, 30, 42, 65, 120, 300] {
                sweep(&mut count, span, 32, |e, z| regularized(n, e, z));
            }
        }
        count.report(name);
    }
}
