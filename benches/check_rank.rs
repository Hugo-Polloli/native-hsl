//! Rust driver for check_rank.py. Both releases use this exact source.
//! A Rust factor can solve consistent singular systems. The C API rejects
//! solves on a handle that reported a singular factorization.

use native_hsl::{NativeHslSolver, SolverOptions, SymCscMatrix};
use std::io::{self, Read, Write};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().collect();
    let a = SymCscMatrix::from_mtx_file(Path::new(&args[1]))?;
    let mut solver = NativeHslSolver::new(SolverOptions {
        num_threads: args[2].to_str().unwrap().parse()?,
        ..Default::default()
    });
    let mut raw = vec![0_u8; 8 * a.n];
    io::stdin().read_exact(&mut raw)?;
    let b: Vec<_> = raw
        .chunks_exact(8)
        .map(|w| f64::from_le_bytes(w.try_into().unwrap()))
        .collect();
    let mut output = io::BufWriter::new(io::stdout().lock());
    let stats = match solver.factor(&a) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("{e}");
            writeln!(output, "factor_failed")?;
            return Ok(());
        }
    };
    let i = &stats.inertia;
    writeln!(output, "{} {} {}", i.positive, i.negative, i.zero)?;
    match solver.solve(&b) {
        Ok(x) => {
            for v in x {
                output.write_all(&v.to_le_bytes())?;
            }
        }
        Err(e) => eprintln!("{e}"),
    }
    output.flush()?;
    Ok(())
}
