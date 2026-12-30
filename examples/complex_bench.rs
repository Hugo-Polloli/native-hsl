//! Time numerical refactorization on unmodified complex Matrix Market files.
//! Run with `cargo run --release --example complex_bench -- matrix.mtx ...`.
use native_hsl::{
    Complex64 as C, ComplexCscMatrix, ComplexMatrixType as Kind, ComplexSolver, SolverOptions,
};
use std::error::Error;
use std::time::Instant;

fn load(path: &str) -> Result<(Kind, ComplexCscMatrix), Box<dyn Error>> {
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines();
    let kind = match lines.next().unwrap_or("").to_ascii_lowercase().trim() {
        "%%matrixmarket matrix coordinate complex symmetric" => Kind::Symmetric,
        "%%matrixmarket matrix coordinate complex hermitian" => Kind::Hermitian,
        _ => return Err("expected a complex symmetric or Hermitian coordinate matrix".into()),
    };
    let mut fields = lines
        .filter(|s| !s.trim_start().starts_with('%'))
        .flat_map(str::split_whitespace);
    let mut next = || fields.next().ok_or("truncated matrix");
    let n: usize = next()?.parse()?;
    let m: usize = next()?.parse()?;
    let nz: usize = next()?.parse()?;
    if m != n || n == 0 {
        return Err("expected a nonempty square matrix".into());
    }
    let mut entries = Vec::with_capacity(nz);
    for _ in 0..nz {
        let i: usize = next()?.parse()?;
        let j: usize = next()?.parse()?;
        let value = C::new(next()?.parse()?, next()?.parse()?);
        if i > n || j == 0 || j > i {
            return Err("expected one-based lower triangle".into());
        }
        entries.push((j - 1, i - 1, value));
    }
    if fields.next().is_some() {
        return Err("unexpected trailing data".into());
    }
    entries.sort_unstable_by_key(|&(j, i, _)| (j, i));
    let mut col = vec![0; n + 1];
    let mut row = Vec::with_capacity(nz);
    let mut values = Vec::with_capacity(nz);
    for (j, i, v) in entries {
        col[j + 1] += 1;
        row.push(i);
        values.push(v);
    }
    for j in 0..n {
        col[j + 1] += col[j];
    }
    Ok((kind, ComplexCscMatrix::from_lower_csc(n, col, row, values)?))
}

// Evaluate in the input ordering without using the solver's refinement code.
fn error(a: &ComplexCscMatrix, kind: Kind, b: &[C], x: &[C]) -> f64 {
    let mut r = b.to_vec();
    let mut sums = vec![0.0; a.n];
    for j in 0..a.n {
        for p in a.col_ptr[j]..a.col_ptr[j + 1] {
            let i = a.row_idx[p];
            let z = a.values[p];
            r[i] -= z * x[j];
            sums[i] += z.norm();
            if i != j {
                r[j] -= (if kind == Kind::Hermitian { z.conj() } else { z }) * x[i];
                sums[j] += z.norm();
            }
        }
    }
    let norm = |v: &[C]| v.iter().map(|z| z.norm()).fold(0., f64::max);
    assert!(r.iter().all(|z| z.is_finite()));
    norm(&r) / (sums.into_iter().fold(0., f64::max) * norm(x) + norm(b))
}

fn run(path: &str) -> Result<(), Box<dyn Error>> {
    let (kind, a) = load(path)?;
    let b: Vec<_> = (0..a.n)
        .map(|i| C::new((i as f64).cos(), ((i + 1) as f64).sin()))
        .collect();
    let mut solver = ComplexSolver::new(
        kind,
        SolverOptions {
            num_threads: 1,
            ..Default::default()
        },
    )?;
    let start = Instant::now();
    let stats = solver.factor(&a)?.clone();
    let cold = start.elapsed().as_secs_f64() * 1000.;
    let mut times = Vec::new();
    for _ in 0..5 {
        let start = Instant::now();
        solver.refactor_values(&a.values)?;
        times.push(start.elapsed().as_secs_f64() * 1000.);
    }
    times.sort_by(f64::total_cmp);
    let start = Instant::now();
    let x = solver.solve(&b)?;
    let solve = start.elapsed().as_secs_f64() * 1000.;
    let err = error(&a, kind, &b, &x);
    println!(
        "{path},{kind:?},{},{},{},{},{cold:.4},{:.4},{solve:.4},{err:.4e}",
        a.n,
        a.values.len(),
        stats.max_front_size,
        stats.nnz_l,
        times[2]
    );
    if err > 1e-12 || !err.is_finite() {
        return Err("excessive backward error".into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    println!("file,kind,n,lower_nnz,max_front,nnz_l,cold_ms,refactor_ms,solve_ms,backward_error");
    let mut failed = false;
    for path in std::env::args().skip(1) {
        if let Err(e) = run(&path) {
            eprintln!("{path}: {e}");
            failed = true;
        }
    }
    if failed {
        return Err("one or more matrices failed".into());
    }
    Ok(())
}
