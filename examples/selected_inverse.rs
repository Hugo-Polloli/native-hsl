//! Compare reverse selected inversion with a blocked identity solve on the
//! same factor. Usage: selected_inverse [threads] [repeats] [grid_side|path.mtx ...]
use native_hsl::{NativeHslSolver, SolverError, SolverOptions, SymCscMatrix};
use std::path::Path;
use std::time::Instant;

type Result<T> = std::result::Result<T, SolverError>;

// Each grid point has two tightly coupled variables with opposite signs.
// The weak couplings between neighbors make the inverse nonlocal.
fn grid(side: usize) -> Result<SymCscMatrix> {
    let n = 2 * side * side;
    let (mut cp, mut ri, mut values) = (vec![0], Vec::new(), Vec::new());
    for j in 0..n {
        let v = j / 2;
        ri.push(j);
        values.push(if j % 2 == 0 { 0.003 } else { -0.005 });
        if j % 2 == 0 {
            ri.push(j + 1);
            values.push(1.0 + 0.01 * (v % 7) as f64);
        }
        if v % side + 1 < side {
            ri.push(j + 2);
            values.push(0.06);
        }
        if v / side + 1 < side {
            ri.push(j + 2 * side);
            values.push(-0.08);
        }
        cp.push(ri.len());
    }
    SymCscMatrix::from_lower_csc(n, cp, ri, values)
}

// Only keep 32 dense columns at once. The optional verification runs on
// the warm-up pass, outside all timed measurements.
fn identity(
    s: &mut NativeHslSolver,
    n: usize,
    check: Option<&SymCscMatrix>,
) -> Result<(Vec<f64>, f64)> {
    const BLOCK: usize = 32;
    let mut rhs = vec![0.; n * BLOCK];
    let mut diag = vec![0.; n];
    let mut error = 0.0_f64;
    for start in (0..n).step_by(BLOCK) {
        let width = (n - start).min(BLOCK);
        let b = &mut rhs[..width * n];
        b.fill(0.);
        for (k, col) in b.chunks_exact_mut(n).enumerate() {
            col[start + k] = 1.;
        }
        s.solve_batch(b, width)?;
        for (k, col) in b.chunks_exact(n).enumerate() {
            let j = start + k;
            diag[j] = col[j];
            if let Some(z) = check {
                for q in z.col_ptr[j]..z.col_ptr[j + 1] {
                    let i = z.row_idx[q];
                    error = error.max((z.values[q] - col[i]).abs());
                }
            }
        }
    }
    Ok((diag, error))
}

// Each diagonal entry of AZ uses only positions from the input pattern.
fn product_error(a: &SymCscMatrix, z: &SymCscMatrix) -> f64 {
    let mut product = vec![0.; a.n];
    for j in 0..a.n {
        let range = z.col_ptr[j]..z.col_ptr[j + 1];
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let q = z.row_idx[range.clone()]
                .binary_search(&i)
                .expect("input entry missing");
            let term = a.values[p] * z.values[range.start + q];
            product[j] += term;
            if i != j {
                product[i] += term;
            }
        }
    }
    product
        .into_iter()
        .map(|d| (d - 1.).abs())
        .fold(0., f64::max)
}

fn measured<T>(mut f: impl FnMut() -> Result<T>, times: &mut Vec<f64>) -> Result<()> {
    let t = Instant::now();
    let value = f()?;
    times.push(t.elapsed().as_secs_f64() * 1000.);
    std::hint::black_box(value);
    Ok(())
}

fn median(mut t: Vec<f64>) -> f64 {
    t.sort_unstable_by(f64::total_cmp);
    (t[t.len() / 2] + t[(t.len() - 1) / 2]) / 2.
}

fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let threads = args.next().as_deref().unwrap_or("1").parse::<usize>()?;
    let repeats = args.next().as_deref().unwrap_or("3").parse::<usize>()?;
    if repeats == 0 || threads == 0 {
        return Err("positive threads and repeats required".into());
    }
    let mut cases: Vec<_> = args.collect();
    if cases.is_empty() {
        cases = vec!["16".into(), "32".into(), "48".into()];
    }
    println!(
        "case,n,threads,repeats,pivot_threshold,max_ir_steps,symbolic_ms,factor_ms,nnz_selected,pairs,delayed,inv_diag_ms,selected_ms,identity_ms,diag_l2,entry_max,az_diag_max"
    );
    for case in cases {
        let side = case.parse::<usize>().ok();
        let a = match side {
            Some(m) if (1..=512).contains(&m) => grid(m)?,
            Some(_) => return Err("grid side outside 1..512".into()),
            None => SymCscMatrix::from_mtx_file(Path::new(&case))?,
        };
        let pivot_threshold = if side.is_some() {
            0.25
        } else {
            SolverOptions::default().pivot_threshold
        };
        let max_ir_steps = 0;
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: threads,
            pivot_threshold,
            max_ir_steps,
            ..Default::default()
        });
        let start = Instant::now();
        s.analyze(&a)?;
        let symbolic_ms = start.elapsed().as_secs_f64() * 1e3;
        let start = Instant::now();
        s.factor(&a)?;
        let factor_ms = start.elapsed().as_secs_f64() * 1e3;
        let diag = s.inv_diag()?;
        let z = s.selected_inv()?;
        let (reference, entry) = identity(&mut s, a.n, Some(&z))?;
        let l2 = diag
            .iter()
            .zip(reference)
            .map(|(x, y)| (x - y).powi(2))
            .sum::<f64>()
            .sqrt();
        let az = product_error(&a, &z);
        if side.is_some() && !(l2 < 1e-12 && entry < 1e-12 && az < 1e-12) {
            return Err(
                format!("selected inverse verification failed: {l2}, {entry}, {az}").into(),
            );
        }
        let nnz = z.values.len();
        drop(z);
        let (mut td, mut ts, mut ti) = (vec![], vec![], vec![]);
        for r in 0..repeats {
            for j in 0..3 {
                match (r + j) % 3 {
                    0 => measured(|| s.inv_diag(), &mut td)?,
                    1 => measured(|| s.selected_inv(), &mut ts)?,
                    _ => measured(|| identity(&mut s, a.n, None), &mut ti)?,
                }
            }
        }
        let stats = s.stats().unwrap();
        let label = Path::new(&case)
            .file_stem()
            .unwrap_or_default()
            .to_string_lossy();
        println!(
            "{label},{},{threads},{repeats},{pivot_threshold},{max_ir_steps},{symbolic_ms:.6},{factor_ms:.6},{nnz},{},{},{:.6},{:.6},{:.6},{l2:.6e},{entry:.6e},{az:.6e}",
            a.n,
            stats.num_2x2_pivots,
            stats.num_delayed_pivots,
            median(td),
            median(ts),
            median(ti)
        );
    }
    Ok(())
}
