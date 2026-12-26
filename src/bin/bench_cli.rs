//! Standalone benchmark & verification CLI binary (`native-hsl-bench`).
//!
//! Usage:
//!   native-hsl-bench <path.mtx> [--threads N] [--ordering auto|amd|amf|nd|natural]
//!                    [--pivot aptp|bk|rook] [--precision fp64|fp32] [--threshold 0.01]
//!                    [--no-scale] [--repeats 3] [--json]

use std::env;
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use native_hsl::kernel::{SimdLevel, active_simd_level};
use native_hsl::{
    NativeHslSolver, OrderingStrategy, PivotStrategy, PrecisionMode, SolverOptions, SymCscMatrix,
};

struct CliArgs {
    mtx_path: PathBuf,
    threads: usize,
    ordering: OrderingStrategy,
    ordering_name: &'static str,
    pivot: PivotStrategy,
    pivot_name: &'static str,
    precision: PrecisionMode,
    precision_name: &'static str,
    threshold: f64,
    scaling: bool,
    repeats: usize,
    json: bool,
    static_reg: f64,
    max_ir_steps: usize,
    nemin: usize,
}

fn print_usage() {
    eprintln!(
        "Usage: native-hsl-bench <path.mtx> [OPTIONS]\n\
         \n\
         Options:\n\
           --threads N                        Worker thread count (0 = auto)\n\
           --ordering auto|amd|amf|nd|natural Fill-reducing ordering (default: auto)\n\
           --pivot aptp|bk|rook               Pivoting strategy (default: aptp)\n\
           --precision fp64|fp32              Precision mode (default: fp64)\n\
           --threshold U                      Pivot threshold u in (0, 0.5] (default: 0.01)\n\
           --no-scale                         Disable Ruiz equilibration scaling\n\
           --repeats R                        Timed repeats after 1 warmup pass (default: 3)\n\
           --static-reg EPS                   Static diagonal regularization (default: 0.0)\n\
           --ir-steps K                       Max iterative refinement steps (default: 2)\n\
           --nemin M                          Supernode amalgamation threshold (default: 32)\n\
           --json                             Emit single JSON object to stdout\n\
           -h, --help                         Show this help message"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        return Err("missing required <path.mtx> argument".into());
    }

    let mut mtx_path: Option<PathBuf> = None;
    let mut threads: usize = 0;
    let mut ordering = OrderingStrategy::Auto;
    let mut ordering_name: &'static str = "auto";
    let mut pivot = PivotStrategy::Aptp;
    let mut pivot_name: &'static str = "aptp";
    let mut precision = PrecisionMode::Fp64;
    let mut precision_name: &'static str = "fp64";
    let mut threshold: f64 = 0.01;
    let mut scaling: bool = true;
    let mut repeats: usize = 3;
    let mut json: bool = false;
    let mut static_reg: f64 = 0.0;
    let mut max_ir_steps: usize = 2;
    let mut nemin: usize = 32;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        match arg {
            "-h" | "--help" => {
                print_usage();
                process::exit(0);
            }
            "--threads" => {
                i += 1;
                let v = args.get(i).ok_or("--threads requires an integer value")?;
                threads = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --threads value: {v}"))?;
            }
            "--ordering" => {
                i += 1;
                let v = args.get(i).ok_or("--ordering requires a value")?;
                match v.to_ascii_lowercase().as_str() {
                    "auto" => {
                        ordering = OrderingStrategy::Auto;
                        ordering_name = "auto";
                    }
                    "amd" => {
                        ordering = OrderingStrategy::Amd;
                        ordering_name = "amd";
                    }
                    "amf" | "hybamf" => {
                        ordering = OrderingStrategy::Amf;
                        ordering_name = "amf";
                    }
                    "nd" | "nested_dissection" => {
                        ordering = OrderingStrategy::NestedDissection;
                        ordering_name = "nd";
                    }
                    "natural" => {
                        ordering = OrderingStrategy::Natural;
                        ordering_name = "natural";
                    }
                    _ => return Err(format!("invalid --ordering value: {v}")),
                }
            }
            "--pivot" => {
                i += 1;
                let v = args.get(i).ok_or("--pivot requires a value")?;
                match v.to_ascii_lowercase().as_str() {
                    "aptp" => {
                        pivot = PivotStrategy::Aptp;
                        pivot_name = "aptp";
                    }
                    "bk" | "bunch_kaufman" => {
                        pivot = PivotStrategy::BunchKaufman;
                        pivot_name = "bk";
                    }
                    "rook" => {
                        pivot = PivotStrategy::Rook;
                        pivot_name = "rook";
                    }
                    _ => return Err(format!("invalid --pivot value: {v}")),
                }
            }
            "--precision" => {
                i += 1;
                let v = args.get(i).ok_or("--precision requires a value")?;
                match v.to_ascii_lowercase().as_str() {
                    "fp64" | "f64" => {
                        precision = PrecisionMode::Fp64;
                        precision_name = "fp64";
                    }
                    "fp32" | "f32" | "mixed" | "mixed_fp32_auto" => {
                        precision = PrecisionMode::MixedFp32Auto;
                        precision_name = "fp32";
                    }
                    _ => return Err(format!("invalid --precision value: {v}")),
                }
            }
            "--threshold" => {
                i += 1;
                let v = args.get(i).ok_or("--threshold requires a float value")?;
                threshold = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --threshold value: {v}"))?;
                if !threshold.is_finite() || threshold <= 0.0 || threshold > 0.5 {
                    return Err(format!("--threshold must be in (0, 0.5], got {threshold}"));
                }
            }
            "--no-scale" => {
                scaling = false;
            }
            "--repeats" => {
                i += 1;
                let v = args.get(i).ok_or("--repeats requires an integer value")?;
                repeats = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --repeats value: {v}"))?;
                if repeats == 0 {
                    return Err("--repeats must be >= 1".into());
                }
            }
            "--static-reg" => {
                i += 1;
                let v = args.get(i).ok_or("--static-reg requires a float value")?;
                static_reg = v
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --static-reg value: {v}"))?;
                if !static_reg.is_finite() || static_reg < 0.0 {
                    return Err(format!("--static-reg must be >= 0, got {static_reg}"));
                }
            }
            "--ir-steps" => {
                i += 1;
                let v = args.get(i).ok_or("--ir-steps requires an integer value")?;
                max_ir_steps = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --ir-steps value: {v}"))?;
            }
            "--nemin" => {
                i += 1;
                let v = args.get(i).ok_or("--nemin requires an integer value")?;
                nemin = v
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --nemin value: {v}"))?;
                if nemin == 0 {
                    return Err("--nemin must be >= 1".into());
                }
            }
            "--json" => {
                json = true;
            }
            other if other.starts_with('-') => {
                return Err(format!("unknown option: {other}"));
            }
            path_str => {
                if mtx_path.is_some() {
                    return Err(format!("unexpected positional argument: {path_str}"));
                }
                mtx_path = Some(PathBuf::from(path_str));
            }
        }
        i += 1;
    }

    let mtx_path = mtx_path.ok_or("missing required <path.mtx> argument")?;
    Ok(CliArgs {
        mtx_path,
        threads,
        ordering,
        ordering_name,
        pivot,
        pivot_name,
        precision,
        precision_name,
        threshold,
        scaling,
        repeats,
        json,
        static_reg,
        max_ir_steps,
        nemin,
    })
}

fn active_simd_isa() -> &'static str {
    match active_simd_level() {
        SimdLevel::Avx512 => "avx512",
        SimdLevel::Avx2 => "avx2",
        SimdLevel::Scalar => "scalar",
    }
}

fn inf_norm_vec(v: &[f64]) -> f64 {
    let mut m = 0.0f64;
    for &x in v {
        if !x.is_finite() {
            return f64::INFINITY;
        }
        let a = x.abs();
        if a > m {
            m = a;
        }
    }
    m
}

fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.total_cmp(b));
    let len = values.len();
    if len == 0 {
        0.0
    } else if len % 2 == 1 {
        values[len / 2]
    } else {
        0.5 * (values[len / 2 - 1] + values[len / 2])
    }
}

fn json_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6e}")
    } else {
        "null".to_string()
    }
}

fn json_ms(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.3}")
    } else {
        "null".to_string()
    }
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            print_usage();
            process::exit(2);
        }
    };

    let mat = match SymCscMatrix::from_mtx_file(&cli.mtx_path) {
        Ok(m) => m,
        Err(e) => {
            eprintln!("error: failed to load {:?}: {:?}", cli.mtx_path, e);
            process::exit(1);
        }
    };

    let n = mat.n;
    let x_true: Vec<f64> = (0..n).map(|i| (0.1 * (i as f64) + 1.0).sin()).collect();
    let mut b = vec![0.0f64; n];
    mat.spmv(&x_true, &mut b);

    let a_inf = mat.inf_norm();
    let b_inf = inf_norm_vec(&b);
    let x_true_inf = inf_norm_vec(&x_true);

    let opts = SolverOptions {
        ordering: cli.ordering,
        pivot_strategy: cli.pivot,
        pivot_threshold: cli.threshold,
        static_reg: cli.static_reg,
        scaling: cli.scaling,
        nemin: cli.nemin,
        num_threads: cli.threads,
        max_ir_steps: cli.max_ir_steps,
        precision_mode: cli.precision,
        ..SolverOptions::default()
    };

    let effective_threads = if cli.threads == 0 {
        std::thread::available_parallelism()
            .map(|p| p.get())
            .unwrap_or(1)
    } else {
        cli.threads
    };

    let mut solver = NativeHslSolver::new(opts);

    // Warmup pass
    if let Err(e) = solver.analyze(&mat) {
        eprintln!("error: warmup analyze failed: {:?}", e);
        process::exit(1);
    }
    if let Err(e) = solver.factor(&mat) {
        eprintln!("error: warmup factor failed: {:?}", e);
        process::exit(1);
    }
    if let Err(e) = solver.solve(&b) {
        eprintln!("error: warmup solve failed: {:?}", e);
        process::exit(1);
    }

    // Timed repeats
    let mut sym_times = Vec::with_capacity(cli.repeats);
    let mut fac_times = Vec::with_capacity(cli.repeats);
    let mut slv_times = Vec::with_capacity(cli.repeats);
    let mut x_final = Vec::new();

    for _ in 0..cli.repeats {
        let t_sym = Instant::now();
        if let Err(e) = solver.analyze(&mat) {
            eprintln!("error: analyze failed: {:?}", e);
            process::exit(1);
        }
        sym_times.push(t_sym.elapsed().as_secs_f64() * 1e3);

        let t_fac = Instant::now();
        if let Err(e) = solver.factor(&mat) {
            eprintln!("error: factor failed: {:?}", e);
            process::exit(1);
        }
        fac_times.push(t_fac.elapsed().as_secs_f64() * 1e3);

        let t_slv = Instant::now();
        match solver.solve(&b) {
            Ok(x) => {
                slv_times.push(t_slv.elapsed().as_secs_f64() * 1e3);
                x_final = x;
            }
            Err(e) => {
                eprintln!("error: solve failed: {:?}", e);
                process::exit(1);
            }
        }
    }

    let stats = match solver.stats() {
        Some(s) => s.clone(),
        None => {
            eprintln!("error: solver stats unavailable after factorization");
            process::exit(1);
        }
    };

    // Exact normwise backward error: ||A x - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)
    let mut ax = vec![0.0f64; n];
    mat.spmv(&x_final, &mut ax);
    let mut res_inf = 0.0f64;
    for i in 0..n {
        let r = (ax[i] - b[i]).abs();
        if !r.is_finite() {
            res_inf = f64::INFINITY;
            break;
        }
        if r > res_inf {
            res_inf = r;
        }
    }
    let x_inf = inf_norm_vec(&x_final);
    let berr_denom = a_inf * x_inf + b_inf;
    let backward_error = if !res_inf.is_finite() || !x_inf.is_finite() {
        f64::INFINITY
    } else if berr_denom > 0.0 {
        res_inf / berr_denom
    } else if res_inf == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };

    // Relative solution error: ||x - x_true||_inf / ||x_true||_inf
    let mut err_inf = 0.0f64;
    for i in 0..n {
        let d = (x_final[i] - x_true[i]).abs();
        if !d.is_finite() {
            err_inf = f64::INFINITY;
            break;
        }
        if d > err_inf {
            err_inf = d;
        }
    }
    let rel_err = if !err_inf.is_finite() {
        f64::INFINITY
    } else if x_true_inf > 0.0 {
        err_inf / x_true_inf
    } else if err_inf == 0.0 {
        0.0
    } else {
        f64::INFINITY
    };

    let symbolic_ms = median(&mut sym_times);
    let factor_ms = median(&mut fac_times);
    let solve_ms = median(&mut slv_times);
    let total_ms = symbolic_ms + factor_ms + solve_ms;
    let simd = active_simd_isa();
    let report_n = if stats.n > 0 { stats.n } else { n };
    let report_nnz_a = if stats.nnz_a > 0 {
        stats.nnz_a
    } else {
        mat.values.len()
    };

    if cli.json {
        let matrix_str = cli.mtx_path.to_string_lossy();
        println!(
            "{{\
             \"matrix\":{},\
             \"n\":{},\
             \"nnz_a\":{},\
             \"nnz_l\":{},\
             \"num_supernodes\":{},\
             \"max_front_size\":{},\
             \"simd\":{},\
             \"threads\":{},\
             \"ordering\":{},\
             \"pivot\":{},\
             \"precision\":{},\
             \"scaling\":{},\
             \"repeats\":{},\
             \"symbolic_ms\":{},\
             \"factor_ms\":{},\
             \"solve_ms\":{},\
             \"total_ms\":{},\
             \"inertia\":{{\"positive\":{},\"negative\":{},\"zero\":{}}},\
             \"num_2x2\":{},\
             \"num_delayed\":{},\
             \"num_zero\":{},\
             \"ir_steps\":{},\
             \"backward_error\":{},\
             \"rel_err\":{}\
             }}",
            json_escape(&matrix_str),
            report_n,
            report_nnz_a,
            stats.nnz_l,
            stats.num_supernodes,
            stats.max_front_size,
            json_escape(simd),
            effective_threads,
            json_escape(cli.ordering_name),
            json_escape(cli.pivot_name),
            json_escape(cli.precision_name),
            cli.scaling,
            cli.repeats,
            json_ms(symbolic_ms),
            json_ms(factor_ms),
            json_ms(solve_ms),
            json_ms(total_ms),
            stats.inertia.positive,
            stats.inertia.negative,
            stats.inertia.zero,
            stats.num_2x2_pivots,
            stats.num_delayed_pivots,
            stats.num_zero_pivots,
            stats.ir_steps,
            json_f64(backward_error),
            json_f64(rel_err),
        );
    } else {
        println!("Matrix:          {}", cli.mtx_path.display());
        println!("Dimension (n):   {}", report_n);
        println!("nnz(A) lower:    {}", report_nnz_a);
        println!("nnz(L):          {}", stats.nnz_l);
        println!(
            "Supernodes:      {} (max front {})",
            stats.num_supernodes, stats.max_front_size
        );
        println!(
            "Config:          simd={} threads={} ordering={} pivot={} precision={} u={} scaling={}",
            simd,
            effective_threads,
            cli.ordering_name,
            cli.pivot_name,
            cli.precision_name,
            cli.threshold,
            cli.scaling
        );
        println!(
            "Timings (med/{}): symbolic={:.3} ms  factor={:.3} ms  solve={:.3} ms  total={:.3} ms",
            cli.repeats, symbolic_ms, factor_ms, solve_ms, total_ms
        );
        println!(
            "Inertia:         (+{} / -{} / 0:{})",
            stats.inertia.positive, stats.inertia.negative, stats.inertia.zero
        );
        println!(
            "Pivots:          2x2={}  delayed={}  zero={}  ir_steps={}",
            stats.num_2x2_pivots, stats.num_delayed_pivots, stats.num_zero_pivots, stats.ir_steps
        );
        println!("Backward error:  {:.3e}", backward_error);
        println!("Relative error:  {:.3e}", rel_err);
    }
}
