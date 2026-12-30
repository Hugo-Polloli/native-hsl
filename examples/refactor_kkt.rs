//! Timed value-only refactors of a quasi-definite KKT system.
//! Compile this same source against each library you want to compare.
//! Usage: refactor_kkt [threads] [steps] [side ...]
use native_hsl::{NativeHslSolver, SolverOptions, SymCscMatrix};
use std::time::Instant;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let threads = args.next().as_deref().unwrap_or("1").parse::<usize>()?;
    let steps = args.next().as_deref().unwrap_or("40").parse::<usize>()?;
    if threads == 0 || steps == 0 {
        return Err("positive threads and steps required".into());
    }
    let mut sizes = args
        .map(|arg| arg.parse::<usize>())
        .collect::<Result<Vec<_>, _>>()?;
    if sizes.is_empty() {
        sizes = vec![16, 32, 64];
    }
    println!(
        "side,case,threads,steps,n,pivot_threshold,max_ir_steps,refactor_ms,solve_ms,pairs,delayed,backward_error"
    );
    for side in sizes {
        if !(2..=512).contains(&side) || side % 2 != 0 {
            return Err("expected even side between 2 and 512".into());
        }
        let primal = side * side;
        let dual = primal / 2;
        let n = primal + dual;
        for case in ["smooth", "barrier", "pairs"] {
            // H is strictly diagonally dominant positive definite. The
            // dual diagonal is strictly negative. Inertia is (p,d,0)
            // throughout, even on steps that change the pivot sequence.
            let paired = case == "pairs";
            let h = if paired { 0.005 } else { 1. };
            let mut cp = vec![0];
            let mut ri = Vec::new();
            let mut values = Vec::new();
            for j in 0..n {
                ri.push(j);
                values.push(0.);
                if j < primal {
                    if j % side + 1 < side {
                        ri.push(j + 1);
                        values.push(-h);
                    }
                    if j / side + 1 < side {
                        ri.push(j + side);
                        values.push(-h);
                    }
                    ri.push(primal + j / 2);
                    values.push(if j % 2 == 0 { 1. } else { -0.75 });
                }
                cp.push(ri.len());
            }
            let mut a = SymCscMatrix::from_lower_csc(n, cp, ri, values)?;
            let pivot_threshold = if paired { 0.125 } else { 0.01 };
            let max_ir_steps = 2;
            let mut solver = NativeHslSolver::new(SolverOptions {
                num_threads: threads,
                pivot_threshold,
                max_ir_steps,
                ..Default::default()
            });
            let expected: Vec<_> = (0..n).map(|i| (0.25 + i as f64).sin()).collect();
            let mut b = vec![0.; n];
            let mut x = vec![0.; n];
            let mut ax = vec![0.; n];
            let (mut tf, mut ts, mut pairs, mut delays, mut worst) =
                (0., 0., 0usize, 0usize, 0.0_f64);
            for step in 0..=steps {
                for j in 0..n {
                    let wave = (((j * 31 + step * 17) % 211) as f64) / 211.;
                    a.values[a.col_ptr[j]] = if j < primal {
                        let shift = if case == "barrier" {
                            2.0_f64.powi(((j + step * 5) % 24) as i32 - 8)
                        } else {
                            wave * h
                        };
                        4.5 * h + shift
                    } else {
                        -1e-4 * (1. + wave)
                    };
                }
                a.spmv(&expected, &mut b);
                let t = Instant::now();
                let stats = if step == 0 {
                    solver.factor(&a)?
                } else {
                    solver.refactor_values(&a.values)?
                };
                let factor = t.elapsed().as_secs_f64();
                assert_eq!(
                    (
                        stats.inertia.positive,
                        stats.inertia.negative,
                        stats.inertia.zero
                    ),
                    (primal, dual, 0)
                );
                if step != 0 {
                    tf += factor;
                    pairs += stats.num_2x2_pivots;
                    delays += stats.num_delayed_pivots;
                }
                let t = Instant::now();
                solver.solve_into(&b, &mut x)?;
                if step != 0 {
                    ts += t.elapsed().as_secs_f64();
                }
                a.spmv(&x, &mut ax);
                let norm = |u: &[f64]| u.iter().map(|x| x.abs()).fold(0., f64::max);
                let res = ax
                    .iter()
                    .zip(&b)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0., f64::max);
                let err = res / (a.inf_norm() * norm(&x) + norm(&b));
                assert!(
                    x.iter().all(|v| v.is_finite()) && err <= 1e-10,
                    "{case} step {step}, backward error {err}"
                );
                worst = worst.max(err);
            }
            println!(
                "{side},{case},{threads},{steps},{n},{pivot_threshold},{max_ir_steps},{:.6},{:.6},{pairs},{delays},{worst:.6e}",
                1000. * tf,
                1000. * ts
            );
        }
    }
    Ok(())
}
