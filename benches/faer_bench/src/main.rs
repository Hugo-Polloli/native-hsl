use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::panic::{self, AssertUnwindSafe};
use std::path::Path;
use std::time::Instant;

use faer::dyn_stack::{MemBuffer, MemStack};
use faer::linalg::cholesky::lblt::factor::LbltParams;
use faer::linalg::cholesky::ldlt::factor::{LdltParams, LdltRegularization};
use faer::linalg::cholesky::llt::factor::{LltParams, LltRegularization};
use faer::sparse::linalg::SupernodalThreshold;
use faer::sparse::linalg::cholesky::{
    CholeskySymbolicParams, SymbolicCholeskyRaw, SymmetricOrdering, factorize_symbolic_cholesky,
};
use faer::sparse::{SparseColMat, SymbolicSparseColMat};
use faer::{Conj, Mat, Par, Side, Spec};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Method {
    Lblt,
    Ldlt,
    Llt,
}

impl Method {
    fn as_str(self) -> &'static str {
        match self {
            Method::Lblt => "lblt",
            Method::Ldlt => "ldlt",
            Method::Llt => "llt",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SupernodalMode {
    Default,
    Auto,
    ForceSupernodal,
    ForceSimplicial,
}

struct CliConfig {
    mtx_path: String,
    threads: Vec<usize>,
    method: Method,
    supernodal: SupernodalMode,
    repeats: usize,
    warmup: usize,
}

struct LowerSymCsc {
    n: usize,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
    values: Vec<f64>,
}

impl LowerSymCsc {
    fn nnz_lower(&self) -> usize {
        self.values.len()
    }

    fn spmv(&self, x: &[f64], y: &mut [f64]) {
        y.fill(0.0);
        for j in 0..self.n {
            let xj = x[j];
            let mut acc_j = 0.0;
            let start = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            for idx in start..end {
                let i = self.row_idx[idx];
                let v = self.values[idx];
                if i == j {
                    acc_j += v * xj;
                } else {
                    y[i] += v * xj;
                    acc_j += v * x[i];
                }
            }
            y[j] += acc_j;
        }
    }

    fn inf_norm(&self) -> f64 {
        let mut row_sums = vec![0.0f64; self.n];
        for j in 0..self.n {
            let start = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            for idx in start..end {
                let i = self.row_idx[idx];
                let av = self.values[idx].abs();
                if i == j {
                    row_sums[j] += av;
                } else {
                    row_sums[i] += av;
                    row_sums[j] += av;
                }
            }
        }
        row_sums.into_iter().fold(0.0f64, f64::max)
    }

    fn to_faer_lower(&self) -> Result<SparseColMat<usize, f64>, String> {
        let sym = SymbolicSparseColMat::new_checked(
            self.n,
            self.n,
            self.col_ptr.clone(),
            None,
            self.row_idx.clone(),
        );
        Ok(SparseColMat::new(sym, self.values.clone()))
    }
}

fn load_mtx_lower(path: &Path) -> Result<LowerSymCsc, String> {
    let file = File::open(path).map_err(|e| format!("failed to open {}: {}", path.display(), e))?;
    let mut reader = BufReader::with_capacity(1 << 20, file);
    let mut line = String::new();

    if reader
        .read_line(&mut line)
        .map_err(|e| format!("read header failed: {}", e))?
        == 0
    {
        return Err("empty mtx file".to_string());
    }

    let header_tokens: Vec<String> = line
        .split_whitespace()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    if header_tokens.len() < 5 || header_tokens[0] != "%%matrixmarket" {
        return Err(format!("invalid MatrixMarket header: {}", line.trim()));
    }
    if header_tokens[1] != "matrix" || header_tokens[2] != "coordinate" {
        return Err(format!(
            "unsupported MatrixMarket format (only matrix coordinate supported): {}",
            line.trim()
        ));
    }

    let is_pattern = header_tokens[3] == "pattern";
    if header_tokens[3] == "complex" {
        return Err("complex MatrixMarket matrices are not supported".to_string());
    }
    let is_symmetric_hdr = header_tokens[4] == "symmetric";
    let is_general_hdr = header_tokens[4] == "general";
    if !is_symmetric_hdr && !is_general_hdr {
        return Err(format!(
            "unsupported MatrixMarket symmetry '{}'",
            header_tokens[4]
        ));
    }

    // Read dimension line skipping comments and blank lines.
    let (nrows, ncols, nnz_declared) = loop {
        line.clear();
        let nread = reader
            .read_line(&mut line)
            .map_err(|e| format!("read dimensions failed: {}", e))?;
        if nread == 0 {
            return Err("unexpected EOF before matrix dimensions".to_string());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('%') {
            continue;
        }
        let mut it = trimmed.split_whitespace();
        let r: usize = it
            .next()
            .ok_or("missing nrows")?
            .parse()
            .map_err(|e| format!("bad nrows: {}", e))?;
        let c: usize = it
            .next()
            .ok_or("missing ncols")?
            .parse()
            .map_err(|e| format!("bad ncols: {}", e))?;
        let nz: usize = it
            .next()
            .ok_or("missing nnz")?
            .parse()
            .map_err(|e| format!("bad nnz: {}", e))?;
        break (r, c, nz);
    };

    if nrows != ncols {
        return Err(format!("matrix must be square, got {}x{}", nrows, ncols));
    }
    let n = nrows;

    let mut raw_entries: Vec<(usize, usize, f64)> = Vec::with_capacity(nnz_declared);
    let mut has_strict_lower = false;
    let mut has_strict_upper = false;

    loop {
        line.clear();
        let nread = reader
            .read_line(&mut line)
            .map_err(|e| format!("read entry failed: {}", e))?;
        if nread == 0 {
            break;
        }
        let bytes = line.as_bytes();
        let mut p = 0usize;
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        if p == bytes.len() || bytes[p] == b'%' {
            continue;
        }

        let mut it = line[p..].split_whitespace();
        let r_1: usize = it
            .next()
            .ok_or("missing row index")?
            .parse()
            .map_err(|e| format!("bad row index: {}", e))?;
        let c_1: usize = it
            .next()
            .ok_or("missing col index")?
            .parse()
            .map_err(|e| format!("bad col index: {}", e))?;
        if r_1 == 0 || c_1 == 0 || r_1 > n || c_1 > n {
            return Err(format!("index out of bounds: ({}, {}) for n={}", r_1, c_1, n));
        }
        let r = r_1 - 1;
        let c = c_1 - 1;
        let val = if is_pattern {
            if r == c { 4.0 } else { -1.0 }
        } else {
            let v: f64 = it
                .next()
                .ok_or("missing value")?
                .parse()
                .map_err(|e| format!("bad value: {}", e))?;
            if !v.is_finite() {
                return Err(format!("non-finite entry at ({}, {}): {}", r_1, c_1, v));
            }
            v
        };

        if r > c {
            has_strict_lower = true;
        } else if r < c {
            has_strict_upper = true;
        }
        raw_entries.push((r, c, val));
    }

    // Build lower-triangle entries (row >= col).
    // For symmetric header, fold any upper entry into lower.
    // For general header: if both strict lower and strict upper are present,
    // assume both triangles are stored and retain lower (row >= col) only;
    // if only upper is present, mirror upper to lower.
    let drop_upper_for_general = is_general_hdr && has_strict_lower && has_strict_upper;

    let mut col_counts = vec![0usize; n];
    for &(r, c, _) in &raw_entries {
        if drop_upper_for_general && r < c {
            continue;
        }
        let col = r.min(c);
        col_counts[col] += 1;
    }

    let mut col_ptr = vec![0usize; n + 1];
    for j in 0..n {
        col_ptr[j + 1] = col_ptr[j] + col_counts[j];
    }
    let total = col_ptr[n];
    let mut bucket_rows = vec![0usize; total];
    let mut bucket_vals = vec![0.0f64; total];
    let mut cursor = col_ptr[..n].to_vec();

    for &(r, c, v) in &raw_entries {
        if drop_upper_for_general && r < c {
            continue;
        }
        let (row, col) = if r >= c { (r, c) } else { (c, r) };
        let pos = cursor[col];
        bucket_rows[pos] = row;
        bucket_vals[pos] = v;
        cursor[col] = pos + 1;
    }

    // Sort each column by row index and sum duplicate coordinates.
    let mut out_col_ptr = vec![0usize; n + 1];
    let mut out_row_idx = Vec::with_capacity(total);
    let mut out_values = Vec::with_capacity(total);
    let mut col_buf: Vec<(usize, f64)> = Vec::new();

    for j in 0..n {
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        col_buf.clear();
        col_buf.reserve(end - start);
        for k in start..end {
            col_buf.push((bucket_rows[k], bucket_vals[k]));
        }
        col_buf.sort_unstable_by_key(|&(row, _)| row);

        let mut i = 0;
        while i < col_buf.len() {
            let row = col_buf[i].0;
            let mut sum = col_buf[i].1;
            i += 1;
            while i < col_buf.len() && col_buf[i].0 == row {
                sum += col_buf[i].1;
                i += 1;
            }
            out_row_idx.push(row);
            out_values.push(sum);
        }
        out_col_ptr[j + 1] = out_row_idx.len();
    }

    Ok(LowerSymCsc {
        n,
        col_ptr: out_col_ptr,
        row_idx: out_row_idx,
        values: out_values,
    })
}

fn median(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let m = vals.len();
    if m == 0 {
        0.0
    } else if m % 2 == 1 {
        vals[m / 2]
    } else {
        0.5 * (vals[m / 2 - 1] + vals[m / 2])
    }
}

struct RunResult {
    matrix: String,
    method: &'static str,
    threads: usize,
    n: usize,
    nnz_a: usize,
    nnz_l: usize,
    num_supernodes: usize,
    supernodal: bool,
    symbolic_ms: f64,
    factor_ms: f64,
    solve_ms: f64,
    total_ms: f64,
    backward_error: Option<f64>,
    rel_err: Option<f64>,
    rel_err_l2: Option<f64>,
    status: &'static str,
    error: Option<String>,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

fn fmt_opt_f64(v: Option<f64>) -> String {
    match v {
        Some(x) if x.is_finite() => format!("{:.6e}", x),
        _ => "null".to_string(),
    }
}

fn print_json(r: &RunResult) {
    let err_json = match &r.error {
        Some(msg) => format!("\"{}\"", json_escape(msg)),
        None => "null".to_string(),
    };
    println!(
        "{{\"solver\":\"faer-0.24.4\",\"method\":\"{}\",\"matrix\":\"{}\",\"threads\":{},\"n\":{},\"nnz_a\":{},\"nnz_l\":{},\"num_supernodes\":{},\"supernodal\":{},\"symbolic_ms\":{:.3},\"factor_ms\":{:.3},\"solve_ms\":{:.3},\"total_ms\":{:.3},\"backward_error\":{},\"rel_err\":{},\"rel_err_l2\":{},\"status\":\"{}\",\"error\":{}}}",
        r.method,
        json_escape(&r.matrix),
        r.threads,
        r.n,
        r.nnz_a,
        r.nnz_l,
        r.num_supernodes,
        r.supernodal,
        r.symbolic_ms,
        r.factor_ms,
        r.solve_ms,
        r.total_ms,
        fmt_opt_f64(r.backward_error),
        fmt_opt_f64(r.rel_err),
        fmt_opt_f64(r.rel_err_l2),
        r.status,
        err_json,
    );
}

fn run_single_config(
    mat: &LowerSymCsc,
    faer_mat: &SparseColMat<usize, f64>,
    matrix_name: &str,
    x_true: &[f64],
    b: &[f64],
    a_inf_norm: f64,
    b_inf_norm: f64,
    x_true_inf: f64,
    x_true_l2: f64,
    method: Method,
    supernodal_mode: SupernodalMode,
    threads: usize,
    warmup: usize,
    repeats: usize,
) -> RunResult {
    let par = if threads <= 1 {
        Par::Seq
    } else {
        Par::rayon(threads)
    };

    let supernodal_threshold = match supernodal_mode {
        SupernodalMode::Default => match method {
            // Intranodal Bunch-Kaufman pivoting in faer only runs in supernodal mode;
            // simplicial silently falls back to unpivoted LDL^T.
            Method::Lblt => SupernodalThreshold::FORCE_SUPERNODAL,
            Method::Ldlt | Method::Llt => SupernodalThreshold::AUTO,
        },
        SupernodalMode::Auto => SupernodalThreshold::AUTO,
        SupernodalMode::ForceSupernodal => SupernodalThreshold::FORCE_SUPERNODAL,
        SupernodalMode::ForceSimplicial => SupernodalThreshold::FORCE_SIMPLICIAL,
    };

    let sym_params = CholeskySymbolicParams {
        supernodal_flop_ratio_threshold: supernodal_threshold,
        ..Default::default()
    };

    let n = mat.n;
    let mut sym_times = Vec::with_capacity(repeats);
    let mut fac_times = Vec::with_capacity(repeats);
    let mut slv_times = Vec::with_capacity(repeats);
    let mut last_nnz_l = 0usize;
    let mut last_n_supernodes = 0usize;
    let mut last_supernodal = false;
    let mut last_x = vec![0.0f64; n];

    for iter_idx in 0..(warmup + repeats) {
        let iter_res = panic::catch_unwind(AssertUnwindSafe(|| -> Result<(f64, f64, f64, usize, usize, bool, Vec<f64>), String> {
            let t_sym = Instant::now();
            let symbolic = factorize_symbolic_cholesky(
                faer_mat.symbolic(),
                Side::Lower,
                SymmetricOrdering::Amd,
                sym_params,
            )
            .map_err(|e| format!("symbolic failed: {:?}", e))?;
            let sym_ms = t_sym.elapsed().as_secs_f64() * 1e3;

            let nnz_l = symbolic.len_val();
            let (is_supernodal, n_sn) = match symbolic.raw() {
                SymbolicCholeskyRaw::Supernodal(s) => (true, s.n_supernodes()),
                SymbolicCholeskyRaw::Simplicial(_) => (false, 0),
            };

            let mut rhs = Mat::<f64>::from_fn(n, 1, |i, _| b[i]);

            let (fac_ms, slv_ms) = match method {
                Method::Lblt => {
                    let t_fac = Instant::now();
                    let mut l_values = vec![0.0f64; nnz_l];
                    let mut subdiag = vec![0.0f64; n];
                    let mut perm_fwd = vec![0usize; n];
                    let mut perm_inv = vec![0usize; n];
                    let scratch_req = symbolic.factorize_numeric_intranode_lblt_scratch::<f64>(
                        par,
                        Spec::<LbltParams, f64>::default(),
                    );
                    let mut mem = MemBuffer::try_new(scratch_req)
                        .map_err(|_| "out of memory allocating LBL^T scratch".to_string())?;
                    let lblt = symbolic.factorize_numeric_intranode_lblt(
                        &mut l_values,
                        &mut subdiag,
                        &mut perm_fwd,
                        &mut perm_inv,
                        faer_mat.as_ref(),
                        Side::Lower,
                        par,
                        MemStack::new(&mut mem),
                        Spec::<LbltParams, f64>::default(),
                    );
                    let fac_ms = t_fac.elapsed().as_secs_f64() * 1e3;

                    let t_slv = Instant::now();
                    let slv_req = lblt.solve_in_place_scratch::<f64>(1, par);
                    let mut slv_mem = MemBuffer::try_new(slv_req)
                        .map_err(|_| "out of memory allocating solve scratch".to_string())?;
                    lblt.solve_in_place_with_conj(
                        Conj::No,
                        rhs.as_mut(),
                        par,
                        MemStack::new(&mut slv_mem),
                    );
                    let slv_ms = t_slv.elapsed().as_secs_f64() * 1e3;
                    (fac_ms, slv_ms)
                }
                Method::Ldlt => {
                    let t_fac = Instant::now();
                    let mut l_values = vec![0.0f64; nnz_l];
                    let scratch_req = symbolic.factorize_numeric_ldlt_scratch::<f64>(
                        par,
                        Spec::<LdltParams, f64>::default(),
                    );
                    let mut mem = MemBuffer::try_new(scratch_req)
                        .map_err(|_| "out of memory allocating LDL^T scratch".to_string())?;
                    let ldlt = symbolic
                        .factorize_numeric_ldlt(
                            &mut l_values,
                            faer_mat.as_ref(),
                            Side::Lower,
                            LdltRegularization::default(),
                            par,
                            MemStack::new(&mut mem),
                            Spec::<LdltParams, f64>::default(),
                        )
                        .map_err(|e| format!("numeric ldlt failed: {:?}", e))?;
                    let fac_ms = t_fac.elapsed().as_secs_f64() * 1e3;

                    let t_slv = Instant::now();
                    let slv_req = ldlt.solve_in_place_scratch::<f64>(1, par);
                    let mut slv_mem = MemBuffer::try_new(slv_req)
                        .map_err(|_| "out of memory allocating solve scratch".to_string())?;
                    ldlt.solve_in_place_with_conj(
                        Conj::No,
                        rhs.as_mut(),
                        par,
                        MemStack::new(&mut slv_mem),
                    );
                    let slv_ms = t_slv.elapsed().as_secs_f64() * 1e3;
                    (fac_ms, slv_ms)
                }
                Method::Llt => {
                    let t_fac = Instant::now();
                    let mut l_values = vec![0.0f64; nnz_l];
                    let scratch_req = symbolic.factorize_numeric_llt_scratch::<f64>(
                        par,
                        Spec::<LltParams, f64>::default(),
                    );
                    let mut mem = MemBuffer::try_new(scratch_req)
                        .map_err(|_| "out of memory allocating LL^T scratch".to_string())?;
                    let llt = symbolic
                        .factorize_numeric_llt(
                            &mut l_values,
                            faer_mat.as_ref(),
                            Side::Lower,
                            LltRegularization::default(),
                            par,
                            MemStack::new(&mut mem),
                            Spec::<LltParams, f64>::default(),
                        )
                        .map_err(|e| format!("numeric llt failed: {:?}", e))?;
                    let fac_ms = t_fac.elapsed().as_secs_f64() * 1e3;

                    let t_slv = Instant::now();
                    let slv_req = llt.solve_in_place_scratch::<f64>(1, par);
                    let mut slv_mem = MemBuffer::try_new(slv_req)
                        .map_err(|_| "out of memory allocating solve scratch".to_string())?;
                    llt.solve_in_place_with_conj(
                        Conj::No,
                        rhs.as_mut(),
                        par,
                        MemStack::new(&mut slv_mem),
                    );
                    let slv_ms = t_slv.elapsed().as_secs_f64() * 1e3;
                    (fac_ms, slv_ms)
                }
            };

            let x_out: Vec<f64> = (0..n).map(|i| rhs[(i, 0)]).collect();
            Ok((sym_ms, fac_ms, slv_ms, nnz_l, n_sn, is_supernodal, x_out))
        }));

        match iter_res {
            Ok(Ok((sym_ms, fac_ms, slv_ms, nnz_l, n_sn, is_sn, x_out))) => {
                if iter_idx >= warmup {
                    sym_times.push(sym_ms);
                    fac_times.push(fac_ms);
                    slv_times.push(slv_ms);
                }
                last_nnz_l = nnz_l;
                last_n_supernodes = n_sn;
                last_supernodal = is_sn;
                last_x = x_out;
            }
            Ok(Err(msg)) => {
                return RunResult {
                    matrix: matrix_name.to_string(),
                    method: method.as_str(),
                    threads,
                    n,
                    nnz_a: mat.nnz_lower(),
                    nnz_l: 0,
                    num_supernodes: 0,
                    supernodal: false,
                    symbolic_ms: 0.0,
                    factor_ms: 0.0,
                    solve_ms: 0.0,
                    total_ms: 0.0,
                    backward_error: None,
                    rel_err: None,
                    rel_err_l2: None,
                    status: "numeric_failure",
                    error: Some(msg),
                };
            }
            Err(_) => {
                return RunResult {
                    matrix: matrix_name.to_string(),
                    method: method.as_str(),
                    threads,
                    n,
                    nnz_a: mat.nnz_lower(),
                    nnz_l: 0,
                    num_supernodes: 0,
                    supernodal: false,
                    symbolic_ms: 0.0,
                    factor_ms: 0.0,
                    solve_ms: 0.0,
                    total_ms: 0.0,
                    backward_error: None,
                    rel_err: None,
                    rel_err_l2: None,
                    status: "panic",
                    error: Some("faer panicked during factorization or solve".to_string()),
                };
            }
        }
    }

    let symbolic_ms = median(&mut sym_times);
    let factor_ms = median(&mut fac_times);
    let solve_ms = median(&mut slv_times);
    let total_ms = symbolic_ms + factor_ms + solve_ms;

    if !last_x.iter().all(|v| v.is_finite()) {
        return RunResult {
            matrix: matrix_name.to_string(),
            method: method.as_str(),
            threads,
            n,
            nnz_a: mat.nnz_lower(),
            nnz_l: last_nnz_l,
            num_supernodes: last_n_supernodes,
            supernodal: last_supernodal,
            symbolic_ms,
            factor_ms,
            solve_ms,
            total_ms,
            backward_error: None,
            rel_err: None,
            rel_err_l2: None,
            status: "numeric_failure",
            error: Some("non-finite solution entries (zero or unpivoted intranodal pivot)".to_string()),
        };
    }

    let mut ax = vec![0.0f64; n];
    mat.spmv(&last_x, &mut ax);

    let mut res_inf = 0.0f64;
    let mut x_inf = 0.0f64;
    let mut err_l2_sq = 0.0f64;
    let mut err_inf = 0.0f64;

    for i in 0..n {
        let r = (ax[i] - b[i]).abs();
        if r > res_inf {
            res_inf = r;
        }
        let ax_i = last_x[i].abs();
        if ax_i > x_inf {
            x_inf = ax_i;
        }
        let diff = (last_x[i] - x_true[i]).abs();
        if diff > err_inf {
            err_inf = diff;
        }
        err_l2_sq += diff * diff;
    }

    let denom = a_inf_norm * x_inf + b_inf_norm;
    let backward_error = if denom > 0.0 { res_inf / denom } else { res_inf };
    let rel_err = if x_true_inf > 0.0 {
        err_inf / x_true_inf
    } else {
        err_inf
    };
    let rel_err_l2 = if x_true_l2 > 0.0 {
        err_l2_sq.sqrt() / x_true_l2
    } else {
        err_l2_sq.sqrt()
    };

    let status = if backward_error.is_finite() && rel_err.is_finite() {
        "ok"
    } else {
        "numeric_failure"
    };

    RunResult {
        matrix: matrix_name.to_string(),
        method: method.as_str(),
        threads,
        n,
        nnz_a: mat.nnz_lower(),
        nnz_l: last_nnz_l,
        num_supernodes: last_n_supernodes,
        supernodal: last_supernodal,
        symbolic_ms,
        factor_ms,
        solve_ms,
        total_ms,
        backward_error: Some(backward_error),
        rel_err: Some(rel_err),
        rel_err_l2: Some(rel_err_l2),
        status,
        error: None,
    }
}

fn parse_args() -> Result<CliConfig, String> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "-h" || a == "--help") {
        return Err(
            "Usage: faer_bench <matrix.mtx> [--threads 1,8] [--method lblt|ldlt|llt] [--supernodal default|auto|force|simplicial] [--repeats N] [--warmup W] [--json]"
                .to_string(),
        );
    }

    let mut mtx_path: Option<String> = None;
    let mut threads: Option<Vec<usize>> = None;
    let mut method = Method::Lblt;
    let mut supernodal = SupernodalMode::Default;
    let mut repeats = 1usize;
    let mut warmup: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mtx" | "-m" => {
                i += 1;
                mtx_path = Some(args.get(i).ok_or("missing value for --mtx")?.clone());
            }
            "--threads" | "-t" => {
                i += 1;
                let spec = args.get(i).ok_or("missing value for --threads")?;
                let mut list = Vec::new();
                for part in spec.split(',') {
                    let t: usize = part
                        .trim()
                        .parse()
                        .map_err(|e| format!("invalid thread count '{}': {}", part, e))?;
                    list.push(t.max(1));
                }
                if list.is_empty() {
                    return Err("empty --threads list".to_string());
                }
                threads = Some(list);
            }
            "--method" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("missing value for --method")?
                    .to_ascii_lowercase();
                method = match val.as_str() {
                    "lblt" | "bk" | "bunch-kaufman" => Method::Lblt,
                    "ldlt" => Method::Ldlt,
                    "llt" | "cholesky" => Method::Llt,
                    other => return Err(format!("unknown --method '{}'", other)),
                };
            }
            "--supernodal" => {
                i += 1;
                let val = args
                    .get(i)
                    .ok_or("missing value for --supernodal")?
                    .to_ascii_lowercase();
                supernodal = match val.as_str() {
                    "default" => SupernodalMode::Default,
                    "auto" => SupernodalMode::Auto,
                    "force" | "supernodal" => SupernodalMode::ForceSupernodal,
                    "simplicial" => SupernodalMode::ForceSimplicial,
                    other => return Err(format!("unknown --supernodal '{}'", other)),
                };
            }
            "--repeats" | "-r" => {
                i += 1;
                repeats = args
                    .get(i)
                    .ok_or("missing value for --repeats")?
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --repeats: {}", e))?
                    .max(1);
            }
            "--warmup" | "-w" => {
                i += 1;
                warmup = Some(
                    args.get(i)
                        .ok_or("missing value for --warmup")?
                        .parse::<usize>()
                        .map_err(|e| format!("invalid --warmup: {}", e))?,
                );
            }
            "--json" => {
                // JSON is always emitted; accepted for CLI parity with native-hsl-bench.
            }
            other if !other.starts_with('-') && mtx_path.is_none() => {
                mtx_path = Some(other.to_string());
            }
            other => {
                return Err(format!("unrecognized argument '{}'", other));
            }
        }
        i += 1;
    }

    let mtx_path = mtx_path.ok_or("missing matrix .mtx path")?;
    let threads = threads.unwrap_or_else(|| vec![1, 8]);
    let warmup = warmup.unwrap_or(if repeats > 1 { 1 } else { 0 });

    Ok(CliConfig {
        mtx_path,
        threads,
        method,
        supernodal,
        repeats,
        warmup,
    })
}

fn main() {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{}", msg);
            std::process::exit(2);
        }
    };

    let path = Path::new(&cfg.mtx_path);
    let matrix_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or(&cfg.mtx_path);

    let mat = match load_mtx_lower(path) {
        Ok(m) => m,
        Err(err) => {
            for &t in &cfg.threads {
                print_json(&RunResult {
                    matrix: matrix_name.to_string(),
                    method: cfg.method.as_str(),
                    threads: t,
                    n: 0,
                    nnz_a: 0,
                    nnz_l: 0,
                    num_supernodes: 0,
                    supernodal: false,
                    symbolic_ms: 0.0,
                    factor_ms: 0.0,
                    solve_ms: 0.0,
                    total_ms: 0.0,
                    backward_error: None,
                    rel_err: None,
                    rel_err_l2: None,
                    status: "load_error",
                    error: Some(err.clone()),
                });
            }
            std::process::exit(1);
        }
    };

    let faer_mat = match mat.to_faer_lower() {
        Ok(m) => m,
        Err(err) => {
            eprintln!("failed to build faer SparseColMat: {}", err);
            std::process::exit(1);
        }
    };

    let n = mat.n;
    let x_true: Vec<f64> = (0..n).map(|i| (0.1 * (i as f64) + 1.0).sin()).collect();
    let mut b = vec![0.0f64; n];
    mat.spmv(&x_true, &mut b);

    let a_inf_norm = mat.inf_norm();
    let b_inf_norm = b.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let x_true_inf = x_true.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
    let x_true_l2 = x_true.iter().map(|&v| v * v).sum::<f64>().sqrt();

    for &t in &cfg.threads {
        let res = run_single_config(
            &mat,
            &faer_mat,
            matrix_name,
            &x_true,
            &b,
            a_inf_norm,
            b_inf_norm,
            x_true_inf,
            x_true_l2,
            cfg.method,
            cfg.supernodal,
            t,
            cfg.warmup,
            cfg.repeats,
        );
        print_json(&res);
    }
}
