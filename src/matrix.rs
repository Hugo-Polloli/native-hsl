//! Core symmetric sparse matrix representation, Matrix Market I/O, equilibration,
//! permutation mapping, and error types for `native-hsl`.

pub(crate) mod balance;

use std::error::Error;
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::mem::MaybeUninit;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Errors returned by `native-hsl` matrix validation, symbolic analysis,
/// numeric factorization, solve, and I/O routines.
#[derive(Clone, Debug, PartialEq)]
pub enum SolverError {
    InvalidDimensions(String),
    InvalidMatrix(String),
    NonFiniteInput(String),
    SingularMatrix { zero_pivots: usize },
    NumericFailure(String),
    PatternMismatch(String),
    OutOfMemory(String),
    IoError(String),
    InternalError(String),
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SolverError::InvalidDimensions(msg) => write!(f, "invalid dimensions: {msg}"),
            SolverError::InvalidMatrix(msg) => write!(f, "invalid matrix: {msg}"),
            SolverError::NonFiniteInput(msg) => write!(f, "non-finite input: {msg}"),
            SolverError::SingularMatrix { zero_pivots } => {
                write!(f, "singular matrix ({zero_pivots} zero pivot(s))")
            }
            SolverError::NumericFailure(msg) => write!(f, "numeric failure: {msg}"),
            SolverError::PatternMismatch(msg) => write!(f, "sparsity pattern mismatch: {msg}"),
            SolverError::OutOfMemory(msg) => write!(f, "out of memory: {msg}"),
            SolverError::IoError(msg) => write!(f, "I/O error: {msg}"),
            SolverError::InternalError(msg) => write!(f, "internal error: {msg}"),
        }
    }
}

impl Error for SolverError {}

impl From<std::io::Error> for SolverError {
    fn from(err: std::io::Error) -> Self {
        SolverError::IoError(err.to_string())
    }
}

/// Symmetric `n x n` sparse matrix stored as its **lower triangle** (including
/// diagonal, `row >= col`) in 0-based Compressed Sparse Column (CSC) format,
/// with strictly ascending row indices within each column.
#[derive(Clone, Debug)]
pub struct SymCscMatrix {
    pub n: usize,
    /// Column pointers of length `n + 1`.
    pub col_ptr: Vec<usize>,
    /// Row indices of length `nnz_lower`, strictly sorted per column with `row >= col`.
    pub row_idx: Vec<usize>,
    /// Numerical values of length `nnz_lower`.
    pub values: Vec<f64>,
}

impl SymCscMatrix {
    /// Builds a lower-triangle `SymCscMatrix` from `(row, col, val)` triplets.
    ///
    /// - Validates equal slice lengths, index bounds (`< n`), and finite values.
    /// - Folds upper-triangle entries (`row < col`) into the lower triangle (`(col, row)`).
    /// - Sums duplicate `(row, col)` entries and sorts row indices strictly ascending per column.
    /// - Preserves explicit zeros in the sparsity pattern so symbolic analysis can be reused.
    pub fn from_triplets(
        n: usize,
        rows: &[usize],
        cols: &[usize],
        vals: &[f64],
    ) -> Result<Self, SolverError> {
        let len = rows.len();
        if cols.len() != len || vals.len() != len {
            return Err(SolverError::InvalidDimensions(format!(
                "triplet slice length mismatch: rows={}, cols={}, vals={}",
                rows.len(),
                cols.len(),
                vals.len()
            )));
        }

        if len == 0 {
            return Ok(Self {
                n,
                col_ptr: vec![0; n + 1],
                row_idx: Vec::new(),
                values: Vec::new(),
            });
        }

        // Pass 1: validate inputs and count raw entries per lower-triangle column.
        let mut counts = vec![0usize; n];
        for k in 0..len {
            let r = rows[k];
            let c = cols[k];
            let v = vals[k];
            if r >= n || c >= n {
                return Err(SolverError::InvalidDimensions(format!(
                    "triplet {k} index ({r}, {c}) out of bounds for n={n}"
                )));
            }
            if !v.is_finite() {
                return Err(SolverError::NonFiniteInput(format!(
                    "triplet {k} at ({r}, {c}) has non-finite value {v}"
                )));
            }
            let col = r.min(c);
            counts[col] += 1;
        }

        // Prefix sum into raw column pointers.
        let mut raw_ptr = vec![0usize; n + 1];
        for j in 0..n {
            raw_ptr[j + 1] = raw_ptr[j] + counts[j];
        }

        // Pass 2: scatter folded (row, val) into column buckets.
        let mut cursor = raw_ptr[..n].to_vec();
        let mut buckets: Vec<(usize, f64)> = vec![(0, 0.0); len];
        for k in 0..len {
            let r = rows[k];
            let c = cols[k];
            let (row, col) = if r >= c { (r, c) } else { (c, r) };
            let dst = cursor[col];
            buckets[dst] = (row, vals[k]);
            cursor[col] = dst + 1;
        }

        // Pass 3: sort each column, sum duplicates, and compact into CSC.
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::with_capacity(len);
        let mut values = Vec::with_capacity(len);

        for j in 0..n {
            let start = raw_ptr[j];
            let end = raw_ptr[j + 1];
            let slice = &mut buckets[start..end];
            if slice.len() > 1 {
                slice.sort_unstable_by_key(|&(r, _)| r);
            }
            let mut idx = 0;
            while idx < slice.len() {
                let r = slice[idx].0;
                let mut sum = slice[idx].1;
                idx += 1;
                while idx < slice.len() && slice[idx].0 == r {
                    sum += slice[idx].1;
                    idx += 1;
                }
                if !sum.is_finite() {
                    return Err(SolverError::NonFiniteInput(format!(
                        "summed duplicate entry at ({r}, {j}) overflowed to {sum}"
                    )));
                }
                row_idx.push(r);
                values.push(sum);
            }
            col_ptr[j + 1] = row_idx.len();
        }

        row_idx.shrink_to_fit();
        values.shrink_to_fit();

        Ok(Self {
            n,
            col_ptr,
            row_idx,
            values,
        })
    }

    /// Constructs a `SymCscMatrix` from existing 0-based lower-triangle CSC arrays,
    /// enforcing strict structural and numerical invariants:
    /// - `col_ptr.len() == n + 1`, `col_ptr[0] == 0`, monotonically non-decreasing.
    /// - `row_idx.len() == values.len() == col_ptr[n]`.
    /// - Every row satisfies `col <= row < n` and is strictly increasing within its column.
    /// - Every value is finite.
    pub fn from_lower_csc(
        n: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        values: Vec<f64>,
    ) -> Result<Self, SolverError> {
        let mat = Self {
            n,
            col_ptr,
            row_idx,
            values,
        };
        mat.validate()?;
        Ok(mat)
    }

    /// Check lower CSC invariants before indexing untrusted public fields.
    pub fn validate(&self) -> Result<(), SolverError> {
        let Self {
            n,
            col_ptr,
            row_idx,
            values,
        } = self;
        let n = *n;
        if Some(col_ptr.len()) != n.checked_add(1) {
            return Err(SolverError::InvalidDimensions(format!(
                "col_ptr.len() = {} != n + 1 ({})",
                col_ptr.len(),
                n.saturating_add(1)
            )));
        }
        if col_ptr[0] != 0 {
            return Err(SolverError::InvalidMatrix(format!(
                "col_ptr[0] must be 0, got {}",
                col_ptr[0]
            )));
        }
        for j in 0..n {
            if col_ptr[j] > col_ptr[j + 1] {
                return Err(SolverError::InvalidMatrix(format!(
                    "col_ptr is not monotonic at column {j}: {} > {}",
                    col_ptr[j],
                    col_ptr[j + 1]
                )));
            }
        }
        let nnz = col_ptr[n];
        if row_idx.len() != nnz || values.len() != nnz {
            return Err(SolverError::InvalidDimensions(format!(
                "nnz mismatch: col_ptr[n]={nnz}, row_idx.len()={}, values.len()={}",
                row_idx.len(),
                values.len()
            )));
        }

        for j in 0..n {
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            let mut prev_row: Option<usize> = None;
            for k in start..end {
                let r = row_idx[k];
                if r >= n {
                    return Err(SolverError::InvalidMatrix(format!(
                        "row index {r} out of bounds for n={n} in column {j}"
                    )));
                }
                if r < j {
                    return Err(SolverError::InvalidMatrix(format!(
                        "upper-triangle entry ({r}, {j}) in lower CSC"
                    )));
                }
                if let Some(pr) = prev_row
                    && r <= pr
                {
                    return Err(SolverError::InvalidMatrix(format!(
                        "non-strictly-increasing row index in column {j}: {r} after {pr}"
                    )));
                }
                prev_row = Some(r);
                let v = values[k];
                if !v.is_finite() {
                    return Err(SolverError::NonFiniteInput(format!(
                        "non-finite value {v} at ({r}, {j})"
                    )));
                }
            }
        }

        Ok(())
    }

    /// Reads a symmetric sparse matrix from a Matrix Market (`.mtx`) file using a
    /// streaming 1 MiB buffered reader with zero per-line heap allocations.
    ///
    /// Supported headers:
    /// - `coordinate real symmetric`
    /// - `coordinate real general` (extracts lower triangle if already symmetric,
    ///   or symmetrizes via `0.5 * (A + A^T)` when both triangles are present)
    /// - `coordinate integer symmetric` / `coordinate integer general`
    /// - `coordinate pattern symmetric` / `coordinate pattern general` (assigns `1.0`)
    pub fn from_mtx_file(path: &Path) -> Result<Self, SolverError> {
        let file = File::open(path)
            .map_err(|e| SolverError::IoError(format!("failed to open {}: {e}", path.display())))?;
        let reader = BufReader::with_capacity(1 << 20, file);
        Self::from_mtx_reader(reader)
    }

    /// Streaming Matrix Market reader accepting any `BufRead` source.
    pub fn from_mtx_reader<R: BufRead>(mut reader: R) -> Result<Self, SolverError> {
        let mut buf = Vec::<u8>::with_capacity(256);

        // 1. Parse header line.
        let nread = reader.read_until(b'\n', &mut buf)?;
        if nread == 0 {
            return Err(SolverError::InvalidMatrix(
                "empty Matrix Market file".into(),
            ));
        }
        let header_bytes = strip_utf8_bom(&buf);
        let mut cursor = header_bytes;
        let magic = next_token(&mut cursor)
            .ok_or_else(|| SolverError::InvalidMatrix("missing Matrix Market header".into()))?;
        if !magic.eq_ignore_ascii_case(b"%%MatrixMarket") {
            return Err(SolverError::InvalidMatrix(
                "file does not start with %%MatrixMarket header".into(),
            ));
        }
        let object = next_token(&mut cursor).ok_or_else(|| {
            SolverError::InvalidMatrix("incomplete Matrix Market header (object)".into())
        })?;
        let format = next_token(&mut cursor).ok_or_else(|| {
            SolverError::InvalidMatrix("incomplete Matrix Market header (format)".into())
        })?;
        let field = next_token(&mut cursor).ok_or_else(|| {
            SolverError::InvalidMatrix("incomplete Matrix Market header (field)".into())
        })?;
        let symmetry = next_token(&mut cursor).ok_or_else(|| {
            SolverError::InvalidMatrix("incomplete Matrix Market header (symmetry)".into())
        })?;

        if !object.eq_ignore_ascii_case(b"matrix") {
            return Err(SolverError::InvalidMatrix(format!(
                "unsupported Matrix Market object: {}",
                String::from_utf8_lossy(object)
            )));
        }
        if !format.eq_ignore_ascii_case(b"coordinate") {
            return Err(SolverError::InvalidMatrix(format!(
                "unsupported Matrix Market format (expected coordinate): {}",
                String::from_utf8_lossy(format)
            )));
        }
        let is_pattern =
            if field.eq_ignore_ascii_case(b"real") || field.eq_ignore_ascii_case(b"integer") {
                false
            } else if field.eq_ignore_ascii_case(b"pattern") {
                true
            } else {
                return Err(SolverError::InvalidMatrix(format!(
                    "unsupported Matrix Market field: {}",
                    String::from_utf8_lossy(field)
                )));
            };
        let is_general = if symmetry.eq_ignore_ascii_case(b"symmetric") {
            false
        } else if symmetry.eq_ignore_ascii_case(b"general") {
            true
        } else {
            return Err(SolverError::InvalidMatrix(format!(
                "unsupported Matrix Market symmetry: {}",
                String::from_utf8_lossy(symmetry)
            )));
        };

        // 2. Skip comments and blank lines until dimension line.
        let (nrows, ncols, declared_nnz) = loop {
            buf.clear();
            let nread = reader.read_until(b'\n', &mut buf)?;
            if nread == 0 {
                return Err(SolverError::InvalidMatrix(
                    "unexpected EOF before Matrix Market dimension line".into(),
                ));
            }
            let trimmed = trim_ascii_start(&buf);
            if trimmed.is_empty() || trimmed[0] == b'%' {
                continue;
            }
            let mut cur = trimmed;
            let t_rows = next_token(&mut cur).and_then(parse_usize_bytes);
            let t_cols = next_token(&mut cur).and_then(parse_usize_bytes);
            let t_nnz = next_token(&mut cur).and_then(parse_usize_bytes);
            match (t_rows, t_cols, t_nnz) {
                (Some(r), Some(c), Some(nz)) => break (r, c, nz),
                _ => {
                    return Err(SolverError::InvalidMatrix(format!(
                        "malformed Matrix Market dimension line: {}",
                        String::from_utf8_lossy(trimmed).trim()
                    )));
                }
            }
        };

        if nrows != ncols {
            return Err(SolverError::InvalidDimensions(format!(
                "Matrix Market matrix must be square, got {nrows} x {ncols}"
            )));
        }
        let n = nrows;

        let mut rows = Vec::<usize>::new();
        let mut cols = Vec::<usize>::new();
        let mut vals = Vec::<f64>::new();
        rows.try_reserve_exact(declared_nnz).map_err(|_| {
            SolverError::InvalidMatrix(format!(
                "cannot allocate storage for {declared_nnz} entries"
            ))
        })?;
        cols.try_reserve_exact(declared_nnz).map_err(|_| {
            SolverError::InvalidMatrix(format!(
                "cannot allocate storage for {declared_nnz} entries"
            ))
        })?;
        vals.try_reserve_exact(declared_nnz).map_err(|_| {
            SolverError::InvalidMatrix(format!(
                "cannot allocate storage for {declared_nnz} entries"
            ))
        })?;

        // 3. Stream coordinate entries.
        let mut has_upper = false;
        let mut has_lower_offdiag = false;
        let mut entry_count = 0usize;

        loop {
            buf.clear();
            let nread = reader.read_until(b'\n', &mut buf)?;
            if nread == 0 {
                break;
            }
            let trimmed = trim_ascii_start(&buf);
            if trimmed.is_empty() || trimmed[0] == b'%' {
                continue;
            }
            if entry_count >= declared_nnz {
                return Err(SolverError::InvalidMatrix(format!(
                    "Matrix Market file contains more entries than declared nnz={declared_nnz}"
                )));
            }

            let mut cur = trimmed;
            let r1 = next_token(&mut cur)
                .and_then(parse_usize_bytes)
                .ok_or_else(|| {
                    SolverError::InvalidMatrix(format!("invalid row index at entry {entry_count}"))
                })?;
            let c1 = next_token(&mut cur)
                .and_then(parse_usize_bytes)
                .ok_or_else(|| {
                    SolverError::InvalidMatrix(format!(
                        "invalid column index at entry {entry_count}"
                    ))
                })?;
            if r1 == 0 || r1 > n || c1 == 0 || c1 > n {
                return Err(SolverError::InvalidDimensions(format!(
                    "1-based index ({r1}, {c1}) out of bounds for n={n} at entry {entry_count}"
                )));
            }
            let r = r1 - 1;
            let c = c1 - 1;

            let v = if is_pattern {
                1.0
            } else {
                let vtok = next_token(&mut cur).ok_or_else(|| {
                    SolverError::InvalidMatrix(format!("missing value at entry {entry_count}"))
                })?;
                let vstr = std::str::from_utf8(vtok).map_err(|_| {
                    SolverError::InvalidMatrix(format!(
                        "non-UTF8 value token at entry {entry_count}"
                    ))
                })?;
                let parsed = vstr.parse::<f64>().map_err(|_| {
                    SolverError::InvalidMatrix(format!(
                        "invalid floating-point value '{vstr}' at entry {entry_count}"
                    ))
                })?;
                if !parsed.is_finite() {
                    return Err(SolverError::NonFiniteInput(format!(
                        "non-finite value {parsed} at entry {entry_count}"
                    )));
                }
                parsed
            };

            if r < c {
                has_upper = true;
            } else if r > c {
                has_lower_offdiag = true;
            }

            rows.push(r);
            cols.push(c);
            vals.push(v);
            entry_count += 1;
        }

        if entry_count != declared_nnz {
            return Err(SolverError::InvalidMatrix(format!(
                "Matrix Market entry count mismatch: expected {declared_nnz}, found {entry_count}"
            )));
        }

        // For `general` matrices with entries in both triangles, take the symmetric part
        // 0.5 * (A + A^T). When A is already symmetric stored in full general format,
        // 0.5 * v + 0.5 * v recovers v bit-for-bit without doubling off-diagonals.
        // When a `general` file stores only one triangle, preserve values as-is.
        if is_general && has_upper && has_lower_offdiag {
            for k in 0..vals.len() {
                if rows[k] != cols[k] {
                    vals[k] *= 0.5;
                }
            }
        }

        Self::from_triplets(n, &rows, &cols, &vals)
    }

    /// Number of stored entries in the lower triangle (including diagonal).
    #[inline]
    pub fn nnz_lower(&self) -> usize {
        self.values.len()
    }

    /// Exact symmetric sparse matrix-vector product `y = A * x`.
    ///
    /// Diagonal entries are applied once and strictly lower-triangle entries twice
    /// (once to `y[row]` and once to `y[col]`).
    ///
    /// # Panics
    /// Panics if `x.len() != self.n` or `y.len() != self.n`.
    pub fn spmv(&self, x: &[f64], y: &mut [f64]) {
        self.spmv_impl::<false>(x, y, &mut []);
    }

    /// The initial residual of an uncached solve also needs ||A||_inf.
    /// Accumulate the two products in one pass over the CSC indices.
    pub(crate) fn spmv_and_inf_norm(&self, x: &[f64], y: &mut [f64], sums: &mut [f64]) -> f64 {
        self.spmv_impl::<true>(x, y, &mut sums[..self.n])
    }

    fn spmv_impl<const NORM: bool>(&self, x: &[f64], y: &mut [f64], sums: &mut [f64]) -> f64 {
        assert_eq!(x.len(), self.n, "spmv: x.len() != n");
        assert_eq!(y.len(), self.n, "spmv: y.len() != n");

        y.fill(0.);
        if NORM {
            sums.fill(0.);
        }
        let mut norm = 0.0_f64;
        for j in 0..self.n {
            let mut k = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            let xj = x[j];
            let mut acc = 0.;
            let mut col = 0.;

            if k < end && self.row_idx[k] == j {
                acc = self.values[k] * xj;
                if NORM {
                    col = self.values[k].abs();
                }
                k += 1;
            }
            for idx in k..end {
                let i = self.row_idx[idx];
                let v = self.values[idx];
                y[i] += v * xj;
                acc += v * x[i];
                if NORM {
                    col += v.abs();
                    sums[i] += v.abs();
                }
            }
            y[j] += acc;
            if NORM {
                // In lower CSC no later column can affect row j.
                norm = norm.max(sums[j] + col);
            }
        }
        norm
    }

    /// Infinity norm `||A||_inf = max_i sum_j |A_ij|` of the full symmetric matrix,
    /// reusing a caller-provided scratch buffer `row_sums` (of length `>= self.n`)
    /// with zero heap allocations.
    ///
    /// # Panics
    /// Panics if `row_sums.len() < self.n`.
    pub fn inf_norm_with_buf(&self, row_sums: &mut [f64]) -> f64 {
        self.scaled_inf_norm(row_sums, 1.)
    }

    #[inline]
    pub(crate) fn scaled_inf_norm(&self, row_sums: &mut [f64], scale: f64) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        assert!(
            row_sums.len() >= self.n,
            "inf_norm_with_buf: row_sums.len() ({}) < n ({})",
            row_sums.len(),
            self.n
        );
        let sums = &mut row_sums[..self.n];
        sums.fill(0.0);
        for j in 0..self.n {
            let mut k = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            let mut col_sum = 0.0f64;
            if k < end && self.row_idx[k] == j {
                col_sum += self.values[k].abs() * scale;
                k += 1;
            }
            for idx in k..end {
                let a = self.values[idx].abs() * scale;
                col_sum += a;
                sums[self.row_idx[idx]] += a;
            }
            sums[j] += col_sum;
        }
        sums.iter().copied().fold(0.0f64, f64::max)
    }

    /// Infinity norm `||A||_inf = max_i sum_j |A_ij|` of the full symmetric matrix.
    pub fn inf_norm(&self) -> f64 {
        if self.n == 0 {
            return 0.0;
        }
        let mut row_sums = vec![0.0f64; self.n];
        self.inf_norm_with_buf(&mut row_sums)
    }

    /// Fast 64-bit FNV-1a hash of the matrix sparsity pattern (`n`, `col_ptr`, `row_idx`),
    /// independent of numerical values, for fast pattern-compatibility checks across
    /// symbolic-analysis reuse.
    pub fn pattern_hash(&self) -> u64 {
        Self::hash_pattern(self.n, &self.col_ptr, &self.row_idx)
    }

    pub(crate) fn hash_pattern(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> u64 {
        const FNV_OFFSET: u64 = 0xcbf29ce484222325;
        const FNV_PRIME: u64 = 0x00000100000001b3;

        let mut h = FNV_OFFSET;
        h ^= n as u64;
        h = h.wrapping_mul(FNV_PRIME);
        h ^= row_idx.len() as u64;
        h = h.wrapping_mul(FNV_PRIME);
        for &p in col_ptr {
            h ^= p as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
        for &r in row_idx {
            h ^= r as u64;
            h = h.wrapping_mul(FNV_PRIME);
        }
        // Final avalanche so differences near the tail diffuse across all 64 bits.
        h ^= h >> 33;
        h = h.wrapping_mul(0xff51afd7ed558ccd);
        h ^= h >> 33;
        h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
        h ^= h >> 33;
        h
    }

    /// Frobenius norm `||A||_F = sqrt(sum_{i,j} A_ij^2)` of the full symmetric matrix,
    /// scaled internally to prevent overflow and underflow.
    pub fn frobenius_norm(&self) -> f64 {
        let max_abs = self.values.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        if max_abs == 0.0 {
            return 0.0;
        }
        let inv = 1.0 / max_abs;
        let mut sum_sq = 0.0f64;
        for j in 0..self.n {
            let mut k = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            if k < end && self.row_idx[k] == j {
                let s = self.values[k] * inv;
                sum_sq += s * s;
                k += 1;
            }
            for idx in k..end {
                let s = self.values[idx] * inv;
                sum_sq += 2.0 * s * s;
            }
        }
        max_abs * sum_sq.sqrt()
    }

    /// Expands the lower-triangle sparsity pattern into the full symmetric adjacency
    /// CSC `(adj_col_ptr, adj_row_idx)` **without diagonal entries**, strictly sorted
    /// per column, suitable for AMD and Nested Dissection fill-reducing orderings.
    pub fn expand_full_pattern(&self) -> (Vec<usize>, Vec<usize>) {
        let n = self.n;
        let mut counts = vec![0usize; n];
        for j in 0..n {
            let mut k = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            if k < end && self.row_idx[k] == j {
                k += 1;
            }
            counts[j] += end - k;
            for idx in k..end {
                counts[self.row_idx[idx]] += 1;
            }
        }

        let mut adj_col_ptr = vec![0usize; n + 1];
        for j in 0..n {
            adj_col_ptr[j + 1] = adj_col_ptr[j] + counts[j];
            counts[j] = adj_col_ptr[j];
        }

        let rows = self.expand_rows_with_ptr(&adj_col_ptr, counts);
        (adj_col_ptr, rows)
    }

    pub(crate) fn expand_rows_with_ptr(
        &self,
        adj_col_ptr: &[usize],
        mut counts: Vec<usize>,
    ) -> Vec<usize> {
        let n = self.n;
        let total = adj_col_ptr[n];
        let mut adj_row_idx = vec![0usize; total];
        let cursor = &mut counts;

        // Visiting columns j = 0..n in order and strictly increasing i > j places all
        // upper neighbors (< j) in increasing order first, followed by all lower
        // neighbors (> j) in increasing order, yielding strictly sorted columns in O(n + nnz).
        for j in 0..n {
            let mut k = self.col_ptr[j];
            let end = self.col_ptr[j + 1];
            if k < end && self.row_idx[k] == j {
                k += 1;
            }
            let lower = &self.row_idx[k..end];
            adj_row_idx[cursor[j]..adj_col_ptr[j + 1]].copy_from_slice(lower);
            for &i in lower {
                let dst_i = cursor[i];
                adj_row_idx[dst_i] = j;
                cursor[i] = dst_i + 1;
            }
        }

        adj_row_idx
    }

    /// Symmetric equilibration returns a strictly positive diagonal
    /// scale and the congruent matrix `B = D_s * A * D_s`.
    ///
    /// The initial scale uses Ruiz equilibration for same-sign nonzero
    /// diagonals. Other patterns can use guarded KKT scaling or matching.
    /// If weak entries are needed for a full matching, the solver can
    /// fit the logarithms subject to the matching constraints. Final
    /// powers of two preserve significands within the normal range.
    pub fn equilibrate_auto(&self) -> (Vec<f64>, Self) {
        self.equilibrate_two_tier(10, 1e-2)
    }

    /// Inertia-preserving symmetric equilibration computing a strictly positive diagonal
    /// scaling `scale` (`scale[i] > 0.0`) and scaled matrix `B = D_s * A * D_s`.
    ///
    /// Uses the strategy of [`Self::equilibrate_auto`]. Positive
    /// diagonal congruence preserves inertia in exact arithmetic.
    /// Zero rows receive a unit scale.
    pub fn ruiz_equilibrate(&self, max_iters: usize, tol: f64) -> (Vec<f64>, Self) {
        self.equilibrate_two_tier(max_iters, tol)
    }

    /// Value-only variant of [`Self::ruiz_equilibrate`] returning `(scale, scaled_values)`
    /// without cloning `col_ptr` or `row_idx`.
    pub fn ruiz_equilibrate_values(&self, max_iters: usize, tol: f64) -> (Vec<f64>, Vec<f64>) {
        let scale = self.compute_equilibrate_scale_impl(max_iters, tol, None);
        let values = self.apply_symmetric_scale_values_impl(&scale, None);
        (scale, values)
    }

    /// Parallel scale-only inertia-preserving equilibration using `pool`.
    ///
    /// Computes strictly positive diagonal scaling `scale` (`scale[i] > 0.0`) without
    /// allocating or writing `scaled_values`, enabling callers such as multifrontal numeric
    /// assembly to fuse `scale[i] * A_ij * scale[j]` directly into permuted scatter.
    /// Produces bit-identical `scale` to [`Self::ruiz_equilibrate_values`].
    pub fn equilibrate_scale_only_par(
        &self,
        max_iters: usize,
        tol: f64,
        pool: &crate::parallel::dag_pool::DagThreadPool,
    ) -> Vec<f64> {
        self.validate()
            .expect("invalid CSC in parallel equilibration");
        self.compute_equilibrate_scale_impl(max_iters, tol, Some(pool))
    }

    /// Verify a cached symmetric scaling against the current numerical
    /// entries. Allow two power-of-two Ruiz updates for moderate drift.
    /// This applies to saddle points too. A successful return always
    /// follows a measured [0.25,4] norm check on every active row.
    /// The caller replaces the cache with a fresh scale on failure.
    pub(crate) fn verify_or_polish_cached_scale(
        &self,
        scale: &mut [f64],
        row_inf: &mut Vec<f64>,
        coverage: &mut balance::Coverage,
    ) -> bool {
        let n = self.n;
        if n == 0 || scale.len() != n || self.values.is_empty() {
            return false;
        }
        if row_inf.len() < n {
            row_inf.resize(n, 0.0);
        }
        let rinf = &mut row_inf[..n];
        let col_ptr = &self.col_ptr;
        let row_idx = &self.row_idx;
        let values = &self.values;

        for sweep in 0..3 {
            rinf.fill(0.0);
            let mut tiny = false;
            for j in 0..n {
                let sj = scale[j];
                if !sj.is_finite() || sj <= 0.0 {
                    return false;
                }
                let start = col_ptr[j];
                let end = col_ptr[j + 1];
                let mut col_max = rinf[j];
                for k in start..end {
                    let i = row_idx[k];
                    let si = scale[i];
                    let v = (values[k] * (si * sj)).abs();
                    if !v.is_finite() || (v == 0.0 && values[k] != 0.0) {
                        return false;
                    }
                    tiny |= v != 0. && v < crate::kernel::power_of_two(2 - balance::MATCH_BITS);
                    if v > col_max {
                        col_max = v;
                    }
                    if i != j && v > rinf[i] {
                        rinf[i] = v;
                    }
                }
                rinf[j] = col_max;
            }

            let mut min_r = f64::INFINITY;
            let mut max_r = 0.0f64;
            for (i, &r) in rinf.iter().enumerate() {
                if r > 0.0 {
                    if r < min_r {
                        min_r = r;
                    }
                    if r > max_r {
                        max_r = r;
                    }
                } else {
                    // The scan rejected underflow of nonzero entries.
                    // This row is now empty, so discard its old units
                    // before choosing pivots or applying regularization.
                    scale[i] = 1.0;
                }
            }
            if max_r == 0.0 {
                return true;
            }
            if min_r >= 0.25 && max_r <= 4.0 {
                if coverage.ordinary_only
                    && balance::needs_extreme_matching(
                        col_ptr, row_idx, values, scale, max_r, coverage,
                    )
                {
                    return false;
                }
                // A new weak edge can leave every row maximum unchanged
                // and still eliminate the last viable pivot in a saddle.
                return !tiny
                    || !balance::missing_scaled(col_ptr, row_idx, values, scale, max_r, coverage);
            }
            // Very permissive pivot tests amplify small changes in relative
            // units. If row norms have drifted, recompute the scale instead
            // of rounding the old one through multiple correction sweeps.
            if coverage.threshold < crate::kernel::power_of_two(-balance::MATCH_BITS)
                || sweep == 2
                || (sweep == 0 && (min_r < 1e-12 || max_r > 1e12))
            {
                return false;
            }
            for i in 0..n {
                let r = rinf[i];
                if r > SCALE_MIN_NORM && r.is_finite() {
                    let s_new =
                        round_pow2_scale((scale[i] / r.sqrt()).clamp(SCALE_MIN_VAL, SCALE_MAX_VAL));
                    scale[i] = if s_new.is_finite() && s_new > 0.0 {
                        s_new
                    } else {
                        1.0
                    };
                }
            }
        }
        false
    }

    /// Parallel value-only variant of [`Self::ruiz_equilibrate`] returning `(scale, scaled_values)`
    /// without cloning `col_ptr` or `row_idx`.
    ///
    /// Uses `pool` for Pass-0/Pass-1 reductions, Ruiz sweeps, auction edge construction,
    /// parallel Jacobi bidding, dual recovery, and value scaling when
    /// `self.values.len() >= 48_000 && pool.num_threads() > 1`.
    /// Produces bit-identical results to [`Self::ruiz_equilibrate_values`].
    pub fn ruiz_equilibrate_values_par(
        &self,
        max_iters: usize,
        tol: f64,
        pool: &crate::parallel::dag_pool::DagThreadPool,
    ) -> (Vec<f64>, Vec<f64>) {
        self.validate()
            .expect("invalid CSC in parallel equilibration");
        let scale = self.compute_equilibrate_scale_impl(max_iters, tol, Some(pool));
        let values = self.apply_symmetric_scale_values_impl(&scale, Some(pool));
        (scale, values)
    }

    /// Computes scaled lower-triangle values `B_ij = scale[i] * A_ij * scale[j]` directly
    /// from `self.values` and `scale` with no iterative floating-point drift and without
    /// cloning `col_ptr` or `row_idx`.
    fn apply_symmetric_scale_values(&self, scale: &[f64]) -> Vec<f64> {
        self.apply_symmetric_scale_values_impl(scale, None)
    }

    fn apply_symmetric_scale_values_impl(
        &self,
        scale: &[f64],
        pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
    ) -> Vec<f64> {
        let n = self.n;
        let nnz = self.values.len();
        if nnz == 0 {
            return Vec::new();
        }
        let col_ptr = &self.col_ptr;
        let row_idx = &self.row_idx;
        let values = &self.values;

        // Fast check: detect unit scaling (`scale == 1.0`) and normal product range `[1e-100, 1e100]`.
        let mut s_min = f64::INFINITY;
        let mut s_max = 0.0f64;
        for &s in scale {
            if s < s_min {
                s_min = s;
            }
            if s > s_max {
                s_max = s;
            }
        }

        let use_par = pool.is_some_and(|p| nnz >= PAR_NNZ_THRESH && p.num_threads() > 1);

        if s_min == 1.0 && s_max == 1.0 {
            if use_par {
                let pool = pool.unwrap();
                let mut out = Vec::<f64>::with_capacity(nnz);
                let chunk = 32_768usize;
                let n_chunks = nnz.div_ceil(chunk);
                let out_ptr = SyncMutPtr(out.spare_capacity_mut().as_mut_ptr());
                pool.parallel_for(n_chunks, |ci| {
                    let start = ci * chunk;
                    let end = (start + chunk).min(nnz);
                    let len = end - start;
                    // SAFETY: Disjoint `[start..end)` subslice of `out`'s spare capacity.
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            values.as_ptr().add(start) as *const MaybeUninit<f64>,
                            out_ptr.as_ptr().add(start),
                            len,
                        );
                    }
                });
                // SAFETY: Every element in `0..nnz` was initialized in disjoint chunks above.
                unsafe {
                    out.set_len(nnz);
                }
                return out;
            }
            return values.clone();
        }

        let safe_product = s_min >= 1e-100 && s_max <= 1e100;

        if use_par {
            let pool = pool.unwrap();
            let mut scaled_vals = Vec::<f64>::with_capacity(nnz);
            let n_chunks = (pool.num_threads() * 4).min(n.max(1));
            let bounds = nnz_balanced_col_bounds(col_ptr, n, n_chunks);
            let out_ptr = SyncMutPtr(scaled_vals.spare_capacity_mut().as_mut_ptr());
            pool.parallel_for(n_chunks, |ci| {
                let c0 = bounds[ci];
                let c1 = bounds[ci + 1];
                if c0 >= c1 {
                    return;
                }
                let base_ptr = out_ptr.as_ptr();
                if safe_product {
                    for j in c0..c1 {
                        let sj = scale[j];
                        let start = col_ptr[j];
                        let end = col_ptr[j + 1];
                        let rows = &row_idx[start..end];
                        let vals = &values[start..end];
                        // SAFETY: Disjoint `[start..end)` owned exclusively by chunk `ci`.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(base_ptr.add(start), end - start)
                        };
                        for p in 0..rows.len() {
                            out[p].write(vals[p] * (scale[rows[p]] * sj));
                        }
                    }
                } else {
                    for j in c0..c1 {
                        let sj = scale[j];
                        let start = col_ptr[j];
                        let end = col_ptr[j + 1];
                        let rows = &row_idx[start..end];
                        let vals = &values[start..end];
                        // SAFETY: Disjoint `[start..end)` owned exclusively by chunk `ci`.
                        let out = unsafe {
                            std::slice::from_raw_parts_mut(base_ptr.add(start), end - start)
                        };
                        for p in 0..rows.len() {
                            let si = scale[rows[p]];
                            let factor = si * sj;
                            out[p].write(if factor.is_finite() && factor > 0.0 {
                                vals[p] * factor
                            } else {
                                (vals[p] * si) * sj
                            });
                        }
                    }
                }
            });
            // SAFETY: Every column `j in 0..n` belongs to exactly one chunk `[c0..c1)` and
            // initialized its disjoint slice `col_ptr[j]..col_ptr[j+1]`, covering `0..nnz`.
            unsafe {
                scaled_vals.set_len(nnz);
            }
            return scaled_vals;
        }

        let mut scaled_vals = vec![0.0f64; nnz];
        if safe_product {
            for j in 0..n {
                let sj = scale[j];
                let start = col_ptr[j];
                let end = col_ptr[j + 1];
                let rows = &row_idx[start..end];
                let vals = &values[start..end];
                let out = &mut scaled_vals[start..end];
                for p in 0..rows.len() {
                    out[p] = vals[p] * (scale[rows[p]] * sj);
                }
            }
        } else {
            for j in 0..n {
                let sj = scale[j];
                let start = col_ptr[j];
                let end = col_ptr[j + 1];
                let rows = &row_idx[start..end];
                let vals = &values[start..end];
                let out = &mut scaled_vals[start..end];
                for p in 0..rows.len() {
                    let si = scale[rows[p]];
                    let factor = si * sj;
                    out[p] = if factor.is_finite() && factor > 0.0 {
                        vals[p] * factor
                    } else {
                        (vals[p] * si) * sj
                    };
                }
            }
        }
        scaled_vals
    }

    /// Recomputes `B = D_s * A * D_s` directly from `self.values` and `scale` with no
    /// iterative floating-point drift.
    fn apply_symmetric_scale(&self, scale: &[f64]) -> Self {
        let scaled_vals = self.apply_symmetric_scale_values(scale);
        Self {
            n: self.n,
            col_ptr: self.col_ptr.clone(),
            row_idx: self.row_idx.clone(),
            values: scaled_vals,
        }
    }

    /// Computes exact symmetric row/column `l_inf` norms `row_inf[i] = max_j |A_ij|`
    /// in a single pass. When parallelized, pre-seeds with `diag_seed` (when provided) and
    /// uses dirty-checked `AtomicU64::fetch_max` over IEEE-754 non-negative bit patterns:
    /// on diagonally-dominant matrices (`|A_ij| <= |A_ii|`), the parallel scan performs zero
    /// atomic RMWs, zero `O(P * n)` scratch allocations, and zero merge passes while remaining
    /// 100% bit-identical to serial execution.
    fn compute_row_inf_impl(
        &self,
        diag_seed: Option<Vec<AtomicU64>>,
        pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
    ) -> Vec<f64> {
        let n = self.n;
        if n == 0 || self.values.is_empty() {
            return vec![0.0f64; n];
        }
        let col_ptr = &self.col_ptr;
        let row_idx = &self.row_idx;
        let values = &self.values;

        if let Some(pool) = pool.filter(|p| values.len() >= PAR_NNZ_THRESH && p.num_threads() > 1) {
            let seeded = diag_seed.is_some();
            let atomic_inf: Vec<AtomicU64> =
                diag_seed.unwrap_or_else(|| (0..n).map(|_| AtomicU64::new(0)).collect());
            let n_chunks = (pool.num_threads() * 4).min(n.max(1));
            let bounds = nnz_balanced_col_bounds(col_ptr, n, n_chunks);
            let a_ref: &[AtomicU64] = &atomic_inf;
            pool.parallel_for(n_chunks, |ci| {
                let c0 = bounds[ci];
                let c1 = bounds[ci + 1];
                if c0 >= c1 {
                    return;
                }
                for j in c0..c1 {
                    let mut k = col_ptr[j];
                    let end = col_ptr[j + 1];
                    let mut col_max = if seeded {
                        f64::from_bits(a_ref[j].load(Ordering::Relaxed))
                    } else {
                        0.0f64
                    };
                    if k < end && row_idx[k] == j {
                        if !seeded {
                            col_max = values[k].abs();
                        }
                        k += 1;
                    }
                    let init_col_max = col_max;
                    let rows = &row_idx[k..end];
                    let vals = &values[k..end];
                    for p in 0..rows.len() {
                        let i = rows[p];
                        let a = vals[p].abs();
                        col_max = fmax_fast(col_max, a);
                        atomic_fmax_f64(&a_ref[i], a);
                    }
                    if !seeded || col_max > init_col_max {
                        atomic_fmax_f64(&a_ref[j], col_max);
                    }
                }
            });
            return atomic_u64_vec_into_f64(atomic_inf);
        }

        let mut row_inf = match diag_seed {
            Some(v) => atomic_u64_vec_into_f64(v),
            None => vec![0.0f64; n],
        };
        for j in 0..n {
            let mut k = col_ptr[j];
            let end = col_ptr[j + 1];
            let mut col_max = row_inf[j];
            if k < end && row_idx[k] == j {
                col_max = fmax_fast(col_max, values[k].abs());
                k += 1;
            }
            let rows = &row_idx[k..end];
            let vals = &values[k..end];
            for p in 0..rows.len() {
                let i = rows[p];
                let a = vals[p].abs();
                col_max = fmax_fast(col_max, a);
                let ri = row_inf[i];
                row_inf[i] = fmax_fast(ri, a);
            }
            row_inf[j] = col_max;
        }
        row_inf
    }

    /// Single-pass, branchless, zero-matrix-copy Ruiz `l_inf` sweeps computing the
    /// strictly positive diagonal scaling `scale` in place.
    ///
    /// If `initial_row_inf` is `Some(inf)`, reuses it as iteration 0's row infinity norms
    /// (avoiding a redundant pass over `self.values`). Returns `(scale, final_max_dev)`.
    fn ruiz_scale_from_ext_impl(
        &self,
        mut scale: Vec<f64>,
        mut scale_is_ones: bool,
        initial_row_inf: Option<Vec<f64>>,
        max_iters: usize,
        tol: f64,
        pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
    ) -> (Vec<f64>, f64) {
        let n = self.n;
        if n == 0 || max_iters == 0 || self.values.is_empty() {
            return (scale, 0.0);
        }

        let col_ptr = &self.col_ptr;
        let row_idx = &self.row_idx;
        let values = &self.values;
        let (mut row_inf, mut reuse_first) = match initial_row_inf {
            Some(inf) => (inf, true),
            None => (vec![0.0f64; n], false),
        };
        let mut last_max_dev = 0.0f64;

        // Reused lower-triangle-trimmed per-thread reduction buffers avoid all atomic
        // false sharing across multi-sweep indefinite/saddle-point Ruiz iterations.
        let par_chunks = par_scratch_chunks(n, values.len(), pool);
        let mut par_state: Option<(ChunkOffsets, Vec<f64>)> = None;

        for _ in 0..max_iters {
            if reuse_first {
                reuse_first = false;
            } else if let Some(num_chunks) = par_chunks {
                let pool = pool.unwrap();
                let (co, t_buf) = par_state.get_or_insert_with(|| {
                    let co = ChunkOffsets::new(col_ptr, n, num_chunks);
                    let buf = vec![0.0f64; co.total_len];
                    (co, buf)
                });
                let buf_ptr = SyncMutPtr(t_buf.as_mut_ptr());
                let scale_ref: &[f64] = &scale;
                let ones = scale_is_ones;
                pool.parallel_for(num_chunks, |t| {
                    let c0 = co.bounds[t];
                    let c1 = co.bounds[t + 1];
                    if c0 >= c1 {
                        return;
                    }
                    let base = co.bases[t];
                    let len = n - c0;
                    // SAFETY: Disjoint slice owned exclusively by chunk `t`.
                    let local =
                        unsafe { std::slice::from_raw_parts_mut(buf_ptr.as_ptr().add(base), len) };
                    local.fill(0.0);
                    if ones {
                        for j in c0..c1 {
                            let mut k = col_ptr[j];
                            let end = col_ptr[j + 1];
                            let mut col_max = local[j - c0];
                            if k < end && row_idx[k] == j {
                                col_max = fmax_fast(col_max, values[k].abs());
                                k += 1;
                            }
                            let rows = &row_idx[k..end];
                            let vals = &values[k..end];
                            for p in 0..rows.len() {
                                let i = rows[p];
                                let a = vals[p].abs();
                                col_max = fmax_fast(col_max, a);
                                let off = i - c0;
                                let ri = local[off];
                                local[off] = fmax_fast(ri, a);
                            }
                            local[j - c0] = col_max;
                        }
                    } else {
                        for j in c0..c1 {
                            let mut k = col_ptr[j];
                            let end = col_ptr[j + 1];
                            let sj = scale_ref[j];
                            let mut col_max = local[j - c0];
                            if k < end && row_idx[k] == j {
                                let a = (values[k].abs() * sj) * sj;
                                col_max = fmax_fast(col_max, a);
                                k += 1;
                            }
                            let rows = &row_idx[k..end];
                            let vals = &values[k..end];
                            for p in 0..rows.len() {
                                let i = rows[p];
                                let a = (vals[p].abs() * sj) * scale_ref[i];
                                col_max = fmax_fast(col_max, a);
                                let off = i - c0;
                                let ri = local[off];
                                local[off] = fmax_fast(ri, a);
                            }
                            local[j - c0] = col_max;
                        }
                    }
                });

                let blk = 4096usize;
                let n_blks = n.div_ceil(blk);
                let out_ptr = SyncMutPtr(row_inf.as_mut_ptr());
                let t_slice: &[f64] = t_buf;
                pool.parallel_for(n_blks, |bi| {
                    let r0 = bi * blk;
                    let r1 = (r0 + blk).min(n);
                    // SAFETY: Disjoint row block `[r0..r1)`.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(out_ptr.as_ptr().add(r0), r1 - r0)
                    };
                    for i in r0..r1 {
                        let mut m = 0.0f64;
                        for t in 0..num_chunks {
                            let c0 = co.bounds[t];
                            if c0 < co.bounds[t + 1] && c0 <= i {
                                m = fmax_fast(m, t_slice[co.bases[t] + (i - c0)]);
                            }
                        }
                        out[i - r0] = m;
                    }
                });
            } else {
                row_inf.fill(0.0);
                if scale_is_ones {
                    for j in 0..n {
                        let mut k = col_ptr[j];
                        let end = col_ptr[j + 1];
                        let mut col_max = row_inf[j];
                        if k < end && row_idx[k] == j {
                            col_max = fmax_fast(col_max, values[k].abs());
                            k += 1;
                        }
                        let rows = &row_idx[k..end];
                        let vals = &values[k..end];
                        for p in 0..rows.len() {
                            let i = rows[p];
                            let a = vals[p].abs();
                            col_max = fmax_fast(col_max, a);
                            let ri = row_inf[i];
                            row_inf[i] = fmax_fast(ri, a);
                        }
                        row_inf[j] = col_max;
                    }
                } else {
                    for j in 0..n {
                        let mut k = col_ptr[j];
                        let end = col_ptr[j + 1];
                        let sj = scale[j];
                        let mut col_max = row_inf[j];
                        if k < end && row_idx[k] == j {
                            let a = (values[k].abs() * sj) * sj;
                            col_max = fmax_fast(col_max, a);
                            k += 1;
                        }
                        let rows = &row_idx[k..end];
                        let vals = &values[k..end];
                        for p in 0..rows.len() {
                            let i = rows[p];
                            let a = (vals[p].abs() * sj) * scale[i];
                            col_max = fmax_fast(col_max, a);
                            let ri = row_inf[i];
                            row_inf[i] = fmax_fast(ri, a);
                        }
                        row_inf[j] = col_max;
                    }
                }
            }

            let mut max_dev = 0.0f64;
            let mut any_active = false;
            for &r in &row_inf {
                if r > SCALE_MIN_NORM && r.is_finite() {
                    any_active = true;
                    let dev = (1.0 - r).abs();
                    if dev > max_dev {
                        max_dev = dev;
                    }
                }
            }
            last_max_dev = max_dev;
            if !any_active || max_dev <= tol {
                break;
            }

            let mut any_changed = false;
            for i in 0..n {
                let r = row_inf[i];
                if r > SCALE_MIN_NORM && r.is_finite() {
                    let raw_d = (1.0 / r.sqrt()).clamp(SCALE_MIN_VAL, SCALE_MAX_VAL);
                    let prev_s = scale[i];
                    let next_s = (prev_s * raw_d).clamp(SCALE_MIN_VAL, SCALE_MAX_VAL);
                    if next_s != prev_s && next_s.is_finite() && next_s > 0.0 {
                        scale[i] = next_s;
                        any_changed = true;
                    }
                }
            }
            scale_is_ones = false;
            if !any_changed {
                break;
            }
        }

        (scale, last_max_dev)
    }

    #[inline]
    pub(crate) fn ruiz_scale_from(
        &self,
        scale: Vec<f64>,
        scale_is_ones: bool,
        max_iters: usize,
        tol: f64,
    ) -> Vec<f64> {
        self.ruiz_scale_from_ext_impl(scale, scale_is_ones, None, max_iters, tol, None)
            .0
    }

    /// Guarded KKT diagonal-first pre-scaling followed by symmetric Ruiz `l_inf` (scale only),
    /// reusing precomputed `row_inf` and `diag_abs`.
    fn guarded_kkt_ruiz_scale_precomputed_impl(
        &self,
        mut row_inf: Vec<f64>,
        diag_abs: &[f64],
        max_iters: usize,
        tol: f64,
        pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
    ) -> Vec<f64> {
        const STRONG_DIAG_RATIO: f64 = 1e-8;

        let n = self.n;
        let mut scale = vec![1.0f64; n];
        if n == 0 || max_iters == 0 {
            return scale;
        }

        let col_ptr = &self.col_ptr;
        let row_idx = &self.row_idx;
        let values = &self.values;

        let mut is_strong_diag = vec![false; n];
        let mut n_strong = 0usize;
        let mut n_active = 0usize;
        for j in 0..n {
            if row_inf[j] > SCALE_MIN_NORM {
                n_active += 1;
                if diag_abs[j] > SCALE_MIN_NORM && diag_abs[j] >= STRONG_DIAG_RATIO * row_inf[j] {
                    is_strong_diag[j] = true;
                    n_strong += 1;
                }
            }
        }

        let mut scale_is_ones = true;
        if n_strong > 0 && n_strong < n_active {
            scale_is_ones = false;
            for j in 0..n {
                if is_strong_diag[j] {
                    scale[j] = (1.0 / diag_abs[j].sqrt()).clamp(SCALE_MIN_VAL, SCALE_MAX_VAL);
                }
            }
            if let Some(pool) =
                pool.filter(|p| values.len() >= PAR_NNZ_THRESH && p.num_threads() > 1)
            {
                let atomic_inf: Vec<AtomicU64> = (0..n).map(|_| AtomicU64::new(0)).collect();
                let n_chunks = (pool.num_threads() * 4).min(n.max(1));
                let bounds = nnz_balanced_col_bounds(col_ptr, n, n_chunks);
                let a_ref: &[AtomicU64] = &atomic_inf;
                let scale_ref: &[f64] = &scale;
                let strong_ref: &[bool] = &is_strong_diag;
                pool.parallel_for(n_chunks, |ci| {
                    let c0 = bounds[ci];
                    let c1 = bounds[ci + 1];
                    if c0 >= c1 {
                        return;
                    }
                    for j in c0..c1 {
                        let mut k = col_ptr[j];
                        let end = col_ptr[j + 1];
                        if k < end && row_idx[k] == j {
                            k += 1;
                        }
                        let sj = scale_ref[j];
                        let weak_j = !strong_ref[j];
                        let rows = &row_idx[k..end];
                        let vals = &values[k..end];
                        if !weak_j {
                            for p in 0..rows.len() {
                                let i = rows[p];
                                if !strong_ref[i] {
                                    atomic_fmax_f64(&a_ref[i], vals[p].abs() * sj);
                                }
                            }
                        } else {
                            let mut rj = 0.0f64;
                            for p in 0..rows.len() {
                                let i = rows[p];
                                let v = vals[p].abs();
                                if !strong_ref[i] {
                                    atomic_fmax_f64(&a_ref[i], v * sj);
                                }
                                rj = fmax_fast(rj, v * scale_ref[i]);
                            }
                            atomic_fmax_f64(&a_ref[j], rj);
                        }
                    }
                });
                row_inf = atomic_u64_vec_into_f64(atomic_inf);
            } else {
                row_inf.fill(0.0);
                for j in 0..n {
                    let mut k = col_ptr[j];
                    let end = col_ptr[j + 1];
                    if k < end && row_idx[k] == j {
                        k += 1;
                    }
                    let sj = scale[j];
                    let weak_j = !is_strong_diag[j];
                    let rows = &row_idx[k..end];
                    let vals = &values[k..end];
                    if !weak_j {
                        for p in 0..rows.len() {
                            let i = rows[p];
                            if !is_strong_diag[i] {
                                let a = vals[p].abs() * sj;
                                let ri = row_inf[i];
                                row_inf[i] = fmax_fast(ri, a);
                            }
                        }
                    } else {
                        let mut rj = row_inf[j];
                        for p in 0..rows.len() {
                            let i = rows[p];
                            let v = vals[p].abs();
                            if !is_strong_diag[i] {
                                let a = v * sj;
                                let ri = row_inf[i];
                                row_inf[i] = fmax_fast(ri, a);
                            }
                            let a = v * scale[i];
                            rj = fmax_fast(rj, a);
                        }
                        row_inf[j] = rj;
                    }
                }
            }
            for i in 0..n {
                if !is_strong_diag[i] {
                    let r = row_inf[i];
                    if r > SCALE_MIN_NORM && r.is_finite() {
                        scale[i] = (1.0 / r).clamp(SCALE_MIN_VAL, SCALE_MAX_VAL);
                    }
                }
            }
        }

        let initial_inf = if scale_is_ones { Some(row_inf) } else { None };
        self.ruiz_scale_from_ext_impl(scale, scale_is_ones, initial_inf, max_iters, tol, pool)
            .0
    }

    /// Guarded KKT diagonal-first pre-scaling followed by symmetric Ruiz `l_inf` (scale only).
    /// Only scales diagonals that satisfy `|A_jj| >= 1e-8 * ||A_{:,j}||_inf`, preventing
    /// tiny inactive barrier/regularization diagonals (`1e-10`..`1e-21`) from blowing up.
    fn guarded_kkt_ruiz_scale_impl(
        &self,
        max_iters: usize,
        tol: f64,
        pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
    ) -> Vec<f64> {
        let n = self.n;
        if n == 0 || max_iters == 0 {
            return vec![1.0f64; n];
        }
        let col_ptr = &self.col_ptr;
        let row_idx = &self.row_idx;
        let values = &self.values;

        let row_inf = self.compute_row_inf_impl(None, pool);
        let mut diag_abs = vec![0.0f64; n];
        for j in 0..n {
            let k = col_ptr[j];
            let end = col_ptr[j + 1];
            if k < end && row_idx[k] == j {
                let d = values[k].abs();
                if d > SCALE_MIN_NORM && d.is_finite() {
                    diag_abs[j] = d;
                }
            }
        }

        self.guarded_kkt_ruiz_scale_precomputed_impl(row_inf, &diag_abs, max_iters, tol, pool)
    }

    /// Guarded KKT diagonal-first pre-scaling followed by symmetric Ruiz `l_inf`.
    #[cfg(test)]
    fn guarded_kkt_ruiz(&self, max_iters: usize, tol: f64) -> (Vec<f64>, Self) {
        let scale = self.guarded_kkt_ruiz_scale_impl(max_iters, tol, None);
        let scaled = self.apply_symmetric_scale(&scale);
        (scale, scaled)
    }

    /// Single shared O(nnz) diagnostic pass for large Tier-2 matrices: computes degrees (`counts`),
    /// row/column infinity norms (`col_max`), diagonal magnitudes (`diag_abs`), and (when run in
    /// parallel) reusable per-chunk upper-triangle counts for lock-free auction edge scatter.
    fn compute_tier2_pass1_impl(
        &self,
        diag_seed: Option<Vec<AtomicU64>>,
        pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
    ) -> (Vec<u32>, Vec<f64>, Vec<f64>, Option<ParPass1Counts>) {
        let n = self.n;
        let col_ptr = &self.col_ptr;
        let row_idx = &self.row_idx;
        let values = &self.values;

        if let Some(num_chunks) = par_scratch_chunks(n, values.len(), pool) {
            let pool = pool.unwrap();
            let co = ChunkOffsets::new(col_ptr, n, num_chunks);
            let mut t_counts = vec![0u32; co.total_len];
            let seeded = diag_seed.is_some();
            let atomic_max: Vec<AtomicU64> =
                diag_seed.unwrap_or_else(|| (0..n).map(|_| AtomicU64::new(0)).collect());
            let mut lower_cnt = vec![0u32; n];
            let mut diag_abs = vec![0.0f64; n];
            let cnt_ptr = SyncMutPtr(t_counts.as_mut_ptr());
            let lcnt_ptr = SyncMutPtr(lower_cnt.as_mut_ptr());
            let diag_ptr = SyncMutPtr(diag_abs.as_mut_ptr());
            let amax_ref: &[AtomicU64] = &atomic_max;

            pool.parallel_for(num_chunks, |t| {
                let c0 = co.bounds[t];
                let c1 = co.bounds[t + 1];
                if c0 >= c1 {
                    return;
                }
                let base = co.bases[t];
                let len = n - c0;
                // SAFETY: Disjoint slices owned exclusively by chunk `t`.
                let local_cnt =
                    unsafe { std::slice::from_raw_parts_mut(cnt_ptr.as_ptr().add(base), len) };
                let lcnt_out =
                    unsafe { std::slice::from_raw_parts_mut(lcnt_ptr.as_ptr().add(c0), c1 - c0) };
                let diag_out =
                    unsafe { std::slice::from_raw_parts_mut(diag_ptr.as_ptr().add(c0), c1 - c0) };

                for j in c0..c1 {
                    let mut k = col_ptr[j];
                    let end = col_ptr[j + 1];
                    let mut l_cnt = 0u32;
                    let mut c_max = if seeded {
                        f64::from_bits(amax_ref[j].load(Ordering::Relaxed))
                    } else {
                        0.0f64
                    };
                    if k < end && row_idx[k] == j {
                        let a = values[k].abs();
                        if a > SCALE_MIN_NORM && a.is_finite() {
                            l_cnt += 1;
                            if !seeded {
                                c_max = a;
                            }
                            diag_out[j - c0] = a;
                        }
                        k += 1;
                    }
                    let init_c_max = c_max;
                    let rows = &row_idx[k..end];
                    let vals = &values[k..end];
                    for p in 0..rows.len() {
                        let a = vals[p].abs();
                        if a > SCALE_MIN_NORM && a.is_finite() {
                            let i = rows[p];
                            l_cnt += 1;
                            local_cnt[i - c0] += 1;
                            c_max = fmax_fast(c_max, a);
                            atomic_fmax_f64(&amax_ref[i], a);
                        }
                    }
                    lcnt_out[j - c0] = l_cnt;
                    if !seeded || c_max > init_c_max {
                        atomic_fmax_f64(&amax_ref[j], c_max);
                    }
                }
            });

            let mut counts = vec![0u32; n];
            let blk = 4096usize;
            let n_blks = n.div_ceil(blk);
            let counts_out_ptr = SyncMutPtr(counts.as_mut_ptr());
            let t_cnt_ref: &[u32] = &t_counts;
            let lcnt_ref: &[u32] = &lower_cnt;

            pool.parallel_for(n_blks, |bi| {
                let r0 = bi * blk;
                let r1 = (r0 + blk).min(n);
                // SAFETY: Disjoint row block `[r0..r1)`.
                let c_out = unsafe {
                    std::slice::from_raw_parts_mut(counts_out_ptr.as_ptr().add(r0), r1 - r0)
                };
                for i in r0..r1 {
                    let mut cnt = lcnt_ref[i];
                    for t in 0..num_chunks {
                        let c0 = co.bounds[t];
                        if c0 < co.bounds[t + 1] && c0 <= i {
                            cnt += t_cnt_ref[co.bases[t] + (i - c0)];
                        }
                    }
                    c_out[i - r0] = cnt;
                }
            });

            let col_max = atomic_u64_vec_into_f64(atomic_max);
            return (
                counts,
                col_max,
                diag_abs,
                Some(ParPass1Counts {
                    co,
                    t_counts,
                    lower_cnt,
                }),
            );
        }

        let mut counts = vec![0u32; n];
        let mut col_max = vec![0.0f64; n];
        let mut diag_abs = vec![0.0f64; n];
        for j in 0..n {
            let mut k = col_ptr[j];
            let end = col_ptr[j + 1];
            let mut c_cnt = counts[j];
            let mut c_max = col_max[j];
            if k < end && row_idx[k] == j {
                let a = values[k].abs();
                if a > SCALE_MIN_NORM && a.is_finite() {
                    c_cnt += 1;
                    c_max = fmax_fast(c_max, a);
                    diag_abs[j] = a;
                }
                k += 1;
            }
            let rows = &row_idx[k..end];
            let vals = &values[k..end];
            for p in 0..rows.len() {
                let a = vals[p].abs();
                if a > SCALE_MIN_NORM && a.is_finite() {
                    let i = rows[p];
                    c_cnt += 1;
                    counts[i] += 1;
                    c_max = fmax_fast(c_max, a);
                    let cm_i = col_max[i];
                    col_max[i] = fmax_fast(cm_i, a);
                }
            }
            counts[j] = c_cnt;
            col_max[j] = c_max;
        }
        (counts, col_max, diag_abs, None)
    }

    fn compute_equilibrate_scale_impl(
        &self,
        max_iters: usize,
        tol: f64,
        pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
    ) -> Vec<f64> {
        self.factor_scale(max_iters, tol, pool, &mut balance::Coverage::default())
    }

    pub(crate) fn matched_scale(&self, deficit: usize, prior: Option<&[f64]>) -> Option<Vec<f64>> {
        balance::matched_scale(
            &self.col_ptr,
            &self.row_idx,
            &self.values,
            deficit,
            (-498, 498),
            prior,
        )
    }

    /// Check the rank available at the working precision against
    /// the analyzed pattern even in the presence of redundant rows.
    pub(crate) fn factor_scale(
        &self,
        max_iters: usize,
        tol: f64,
        pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
        coverage: &mut balance::Coverage,
    ) -> Vec<f64> {
        let n = self.n;
        if n == 0 || max_iters == 0 || self.values.is_empty() {
            return vec![1.0f64; n];
        }
        coverage.ordinary_only = false;
        let ordinary = self.ordinary_scale(max_iters, tol, pool);
        if balance::needs_matching(
            &self.col_ptr,
            &self.row_idx,
            &self.values,
            &ordinary,
            coverage,
        ) {
            coverage.searched = true;
            if let Some(scale) = self.matched_scale(coverage.deficit, None) {
                // A caller asking for close-to-unit row norms still
                // gets a continuous Ruiz polish after binary balancing.
                if tol < 1e-3 {
                    return self.ruiz_scale_from(scale, false, max_iters, tol);
                }
                return scale;
            }
        }

        coverage.ordinary_only = true;
        ordinary
    }

    fn ordinary_scale(
        &self,
        max_iters: usize,
        tol: f64,
        pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
    ) -> Vec<f64> {
        let n = self.n;
        // O(n) diagonal sign classification + diagonal magnitude capture (zero extra pass).
        let mut pos_diag = 0usize;
        let mut neg_diag = 0usize;
        let mut zero_diag = 0usize;
        let col_ptr = &self.col_ptr;
        let row_idx = &self.row_idx;
        let values = &self.values;
        let mut diag_seed: Vec<AtomicU64> = Vec::with_capacity(n);
        for j in 0..n {
            let k = col_ptr[j];
            let end = col_ptr[j + 1];
            if k < end && row_idx[k] == j {
                let d = values[k];
                if d > SCALE_MIN_NORM && d.is_finite() {
                    pos_diag += 1;
                    diag_seed.push(AtomicU64::new(d.to_bits()));
                } else if d < -SCALE_MIN_NORM && d.is_finite() {
                    neg_diag += 1;
                    diag_seed.push(AtomicU64::new((-d).to_bits()));
                } else {
                    zero_diag += 1;
                    diag_seed.push(AtomicU64::new(0));
                }
            } else {
                zero_diag += 1;
                diag_seed.push(AtomicU64::new(0));
            }
        }

        let is_definite_diag = zero_diag == 0 && !(pos_diag > 0 && neg_diag > 0);
        if is_definite_diag {
            // Tier 1: definite-diagonal matrices.
            // Pass-0 computes exact row infinity norms once, pre-seeded with `diag_seed` so
            // diagonally-dominant matrices incur zero atomic RMWs during parallel scan.
            let mut row_inf = self.compute_row_inf_impl(Some(diag_seed), pool);
            if tol >= 1e-3 {
                let mut min_rinf = f64::INFINITY;
                let mut max_rinf = 0.0f64;
                let mut min_diag_ratio = f64::INFINITY;
                for j in 0..n {
                    let r = row_inf[j];
                    if r > SCALE_MIN_NORM && r.is_finite() {
                        if r < min_rinf {
                            min_rinf = r;
                        }
                        if r > max_rinf {
                            max_rinf = r;
                        }
                        let d = values[col_ptr[j]].abs();
                        let dr = d / r;
                        if dr < min_diag_ratio {
                            min_diag_ratio = dr;
                        }
                    }
                }
                let rinf_ratio = if min_rinf > 0.0 && min_rinf.is_finite() {
                    max_rinf / min_rinf
                } else {
                    f64::INFINITY
                };

                // Ultra-fast Pass-0 skip: already well-scaled definite-diagonal matrix in O(1) range.
                if rinf_ratio <= 16.0
                    && min_rinf >= 1e-4
                    && max_rinf <= 1e4
                    && min_diag_ratio >= 1e-2
                {
                    row_inf.fill(1.0);
                    return row_inf;
                }

                // Single-pass exact power-of-2 Ruiz (mutates `row_inf` in place with zero extra alloc):
                // since |A_ii| >= 0.01 * r_i for every i, s_i = 1 / sqrt(r_i) guarantees
                // |s_i A_ij s_j| <= 1.0 and |s_i^2 A_ii| >= 0.01 in ONE pass.
                if min_diag_ratio >= 1e-2 {
                    for r in &mut row_inf {
                        let v = *r;
                        *r = if v > SCALE_MIN_NORM && v.is_finite() {
                            round_pow2_scale((1.0 / v.sqrt()).clamp(SCALE_MIN_VAL, SCALE_MAX_VAL))
                        } else {
                            1.0
                        };
                    }
                    return row_inf;
                }
            }

            // General definite-diagonal (or tight tol < 1e-3): full Ruiz reusing Pass-0 `row_inf`
            // + exact power-of-two rounding.
            let eff_tol = if tol >= 1e-3 { tol.max(0.05) } else { tol };
            let (mut scale, _) = self.ruiz_scale_from_ext_impl(
                vec![1.0f64; n],
                true,
                Some(row_inf),
                max_iters,
                eff_tol,
                pool,
            );
            for s in &mut scale {
                *s = round_pow2_scale(*s);
            }
            return scale;
        }

        // A unit scaling already satisfies the cached-scale acceptance
        // test on many small KKT and adjacency matrices. Avoid matching
        // when all active rows already lie in a narrow band around one.
        if n <= 2048 {
            if tol >= 1e-3 {
                let mut norms = self.compute_row_inf_impl(Some(diag_seed), pool);
                if norms.iter().all(|&r| r == 0.0 || (0.5..=2.0).contains(&r)) {
                    norms.fill(1.0);
                    return norms;
                }
            }
            let warm_iters = max_iters.min(4);
            let warm_tol = tol.min(1e-2);
            let s0 = self.ruiz_scale_from(vec![1.0f64; n], true, warm_iters, warm_tol);
            if let Some((s1, matched, n_active)) = scale_mc64_core_scaled(self, &s0)
                && (n_active == 0 || matched.saturating_mul(10) >= n_active.saturating_mul(7))
            {
                let mut scale = s0;
                for i in 0..n {
                    let prod = scale[i] * s1[i];
                    scale[i] = if prod.is_nan() {
                        1.0
                    } else {
                        prod.clamp(SCALE_MIN_VAL, SCALE_MAX_VAL)
                    };
                }
                return scale;
            }
            return self.guarded_kkt_ruiz_scale_impl(max_iters, tol, None);
        }

        // Early Fast-Path 2B check for convex bordered KKT systems (e.g. boyd1: 93,261 pos diag +
        // 18 zero-diag constraints): skips degree counting & `t_counts` allocation entirely!
        let seed_for_p1 = if (pos_diag == 0 || neg_diag == 0)
            && zero_diag > 0
            && zero_diag.saturating_mul(100) <= n
        {
            let diag_abs: Vec<f64> = diag_seed
                .iter()
                .map(|a| f64::from_bits(a.load(Ordering::Relaxed)))
                .collect();
            let row_inf = self.compute_row_inf_impl(Some(diag_seed), pool);
            let mut n_active = 0usize;
            let mut n_weak = 0usize;
            for j in 0..n {
                let r = row_inf[j];
                if r > SCALE_MIN_NORM {
                    n_active += 1;
                    if diag_abs[j] < 1e-8 * r {
                        n_weak += 1;
                    }
                }
            }
            if n_active == 0 {
                return vec![1.0f64; n];
            }
            if n_weak > 0 && n_weak.saturating_mul(100) <= n_active {
                let eff_iters = if tol >= 1e-3 {
                    max_iters.min(2)
                } else {
                    max_iters
                };
                let eff_tol = if tol >= 1e-3 { tol.max(0.10) } else { tol };
                return self.guarded_kkt_ruiz_scale_precomputed_impl(
                    row_inf, &diag_abs, eff_iters, eff_tol, pool,
                );
            }
            None
        } else {
            Some(diag_seed)
        };

        // Single shared O(nnz) diagnostic pass for large Tier-2 matrices (parallelized on pool).
        let (counts, col_max, diag_abs, par_pass1) =
            self.compute_tier2_pass1_impl(seed_for_p1, pool);

        let mut total_nnz = 0usize;
        let mut max_deg = 0usize;
        let mut n_active = 0usize;
        let mut min_rinf = f64::INFINITY;
        let mut max_rinf = 0.0f64;
        let mut min_diag_ratio = f64::INFINITY;
        let mut n_weak = 0usize;
        for j in 0..n {
            let deg = counts[j] as usize;
            total_nnz += deg;
            if deg > max_deg {
                max_deg = deg;
            }
            let r = col_max[j];
            if r > SCALE_MIN_NORM {
                n_active += 1;
                if r < min_rinf {
                    min_rinf = r;
                }
                if r > max_rinf {
                    max_rinf = r;
                }
                let dr = diag_abs[j] / r;
                if dr < min_diag_ratio {
                    min_diag_ratio = dr;
                }
                if diag_abs[j] < 1e-8 * r {
                    n_weak += 1;
                }
            }
        }
        if total_nnz == 0 || n_active == 0 {
            return vec![1.0f64; n];
        }

        let avg_deg = total_nnz / n.max(1);
        let is_arrow = max_deg > 64 && max_deg > 16 * avg_deg.max(1);
        let rinf_ratio = if min_rinf > 0.0 && min_rinf.is_finite() {
            max_rinf / min_rinf
        } else {
            f64::INFINITY
        };

        // Pass-0 well-scaled check for well-conditioned indefinite matrices with strong nonzero diagonals.
        if zero_diag == 0
            && tol >= 1e-3
            && !is_arrow
            && rinf_ratio <= 16.0
            && min_rinf >= 1e-4
            && max_rinf <= 1e4
            && min_diag_ratio >= 1e-2
        {
            return vec![1.0f64; n];
        }

        // Fast-Path 2A: well-scaled, non-arrow indefinite/saddle-point matrices (e.g. PDE
        // saddle points like stokes128, mario001, bratu3d, cont-201, dawson5).
        // Pure Ruiz reusing Pass-1 `col_max` converges cleanly within `max_iters` sweeps.
        // Self-verifying: if Ruiz fails to converge (max_dev > 0.25), upgrades to auction.
        if !is_arrow && rinf_ratio <= 1e3 {
            let eff_tol = if tol >= 1e-3 { tol.max(0.15) } else { tol };
            let (scale, final_dev) = self.ruiz_scale_from_ext_impl(
                vec![1.0f64; n],
                true,
                Some(col_max),
                max_iters,
                eff_tol,
                pool,
            );
            if final_dev <= 0.25 {
                return scale;
            }
            // Rare convergence fallback: run full auction cleanly.
            if let Some((auc_scale, matched, na)) =
                scale_auction_core_impl(self, max_iters, tol, pool)
                && (na == 0 || matched.saturating_mul(10) >= na.saturating_mul(7))
            {
                return auc_scale;
            }
            return scale;
        }

        // Fast-Path 2B: definite-sign diagonal block bordered by <= 1% weak/zero constraint rows.
        if (pos_diag == 0 || neg_diag == 0) && n_weak > 0 && n_weak.saturating_mul(100) <= n_active
        {
            let eff_iters = if tol >= 1e-3 {
                max_iters.min(2)
            } else {
                max_iters
            };
            let eff_tol = if tol >= 1e-3 { tol.max(0.10) } else { tol };
            return self.guarded_kkt_ruiz_scale_precomputed_impl(
                col_max, &diag_abs, eff_iters, eff_tol, pool,
            );
        }

        // Tier 2C: hard indefinite / KKT / QP / arrow systems -> Hogg-Scott compact symmetric auction
        // reusing Pass-1 `counts`, `col_max`, and per-chunk scatter offsets.
        if let Some((scale, matched, na)) = scale_auction_core_precomputed_impl(
            self, counts, col_max, max_deg, total_nnz, n_active, par_pass1, max_iters, tol, pool,
        ) && (na == 0 || matched.saturating_mul(10) >= na.saturating_mul(7))
        {
            return scale;
        }

        // Fallback when auction coverage is low (heavily singular input).
        self.guarded_kkt_ruiz_scale_impl(max_iters, tol, pool)
    }

    /// 2-tier inertia-preserving scaling dispatcher.
    fn equilibrate_two_tier(&self, max_iters: usize, tol: f64) -> (Vec<f64>, Self) {
        let n = self.n;
        if n == 0 || max_iters == 0 || self.values.is_empty() {
            return (vec![1.0f64; n], self.clone());
        }
        let scale = self.compute_equilibrate_scale_impl(max_iters, tol, None);
        let scaled = self.apply_symmetric_scale(&scale);
        (scale, scaled)
    }

    /// Permutes the lower-triangle pattern of `self` into `P * A * P^T` where
    /// `perm[new] = old` and `inv_perm[old] = new`.
    ///
    /// Returns `(p_col_ptr, p_row_idx, val_map)` where `(p_col_ptr, p_row_idx)` is the
    /// lower-triangle CSC pattern of `P * A * P^T` (strictly ascending rows per column,
    /// `row >= col`) and `val_map[k]` is the index in `self.values` corresponding to
    /// permuted position `k`, enabling O(nnz) numeric scatter without re-sorting.
    ///
    /// # Panics
    /// Panics if `perm.len() != self.n` or `inv_perm.len() != self.n`.
    pub fn permute_lower(
        &self,
        perm: &[usize],
        inv_perm: &[usize],
    ) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
        let n = self.n;
        assert_eq!(perm.len(), n, "permute_lower: perm.len() != n");
        assert_eq!(inv_perm.len(), n, "permute_lower: inv_perm.len() != n");
        #[cfg(debug_assertions)]
        for i in 0..n {
            debug_assert!(
                inv_perm[i] < n && perm[inv_perm[i]] == i,
                "permute_lower: perm and inv_perm are not valid inverses at {i}"
            );
        }

        let nnz = self.values.len();
        if n == 0 || nnz == 0 {
            return (vec![0; n + 1], Vec::new(), Vec::new());
        }

        // Fast compact u32/u64 paths:
        // - High degree (nnz / n >= 6): O(n + nnz) double-transpose counting sort (zero comparisons).
        // - Low degree  (nnz / n <  6): single-pass packed u64 scatter + inline small-column sort.
        if n < u32::MAX as usize && nnz < u32::MAX as usize {
            let inv_perm_u32: Vec<u32> = inv_perm.iter().map(|&x| x as u32).collect();
            if nnz >= n.saturating_mul(6) {
                return permute_lower_counting_sort(self, &inv_perm_u32);
            } else {
                return permute_lower_packed_u64(self, &inv_perm_u32);
            }
        }

        // Fallback for > 2^32 dimensions or nonzeros.
        let mut counts = vec![0usize; n];
        for old_j in 0..n {
            let nj = inv_perm[old_j];
            for idx in self.col_ptr[old_j]..self.col_ptr[old_j + 1] {
                let ni = inv_perm[self.row_idx[idx]];
                let p_col = ni.min(nj);
                counts[p_col] += 1;
            }
        }

        let mut p_col_ptr = vec![0usize; n + 1];
        for j in 0..n {
            p_col_ptr[j + 1] = p_col_ptr[j] + counts[j];
        }

        let mut cursor = p_col_ptr[..n].to_vec();
        let mut pairs = vec![(0usize, 0usize); nnz];
        for old_j in 0..n {
            let nj = inv_perm[old_j];
            for idx in self.col_ptr[old_j]..self.col_ptr[old_j + 1] {
                let ni = inv_perm[self.row_idx[idx]];
                let (p_row, p_col) = if ni >= nj { (ni, nj) } else { (nj, ni) };
                let dst = cursor[p_col];
                pairs[dst] = (p_row, idx);
                cursor[p_col] = dst + 1;
            }
        }

        let mut p_row_idx = Vec::with_capacity(nnz);
        let mut val_map = Vec::with_capacity(nnz);
        for j in 0..n {
            let slice = &mut pairs[p_col_ptr[j]..p_col_ptr[j + 1]];
            if slice.len() > 1 {
                slice.sort_unstable_by_key(|&(r, _)| r);
            }
            for &(r, orig_idx) in slice.iter() {
                p_row_idx.push(r);
                val_map.push(orig_idx);
            }
        }

        (p_col_ptr, p_row_idx, val_map)
    }
}

const SCALE_MIN_NORM: f64 = 1e-150;
const SCALE_MIN_VAL: f64 = 1e-150;
const SCALE_MAX_VAL: f64 = 1e150;
const SCALE_MAX_LOG: f64 = 345.0; // exp(345) ~ 6.8e149
const PAR_NNZ_THRESH: usize = 48_000;

/// Raw pointer wrapper enabling disjoint-slice writes inside `DagThreadPool::parallel_for`.
#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);

impl<T> SyncMutPtr<T> {
    #[inline(always)]
    fn as_ptr(self) -> *mut T {
        self.0
    }
}

// SAFETY: Callers exclusively partition the underlying buffer into strictly disjoint ranges
// across worker tasks, ensuring zero aliasing and zero data races.
unsafe impl<T: Send> Send for SyncMutPtr<T> {}
unsafe impl<T: Send> Sync for SyncMutPtr<T> {}

/// Returns the number of parallel column-range chunks to use for `O(P * n)` scratch reductions,
/// or `None` when serial execution should be used.
#[inline]
fn par_scratch_chunks(
    n: usize,
    nnz: usize,
    pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
) -> Option<usize> {
    let p = pool?;
    let nt = p.num_threads();
    if nnz < PAR_NNZ_THRESH || nt <= 1 || n < 2 {
        return None;
    }
    // Cap scratch footprint (~64 MiB for f64) while keeping full thread count for all n <= 1M.
    let max_chunks = (8_000_000 / n.max(1)).clamp(1, nt);
    if max_chunks <= 1 {
        None
    } else {
        Some(max_chunks)
    }
}

/// Partitions columns `0..n` into `num_chunks` contiguous ranges `[bounds[t], bounds[t+1])`
/// with approximately equal lower-triangle nonzero counts via binary search on `col_ptr`.
fn nnz_balanced_col_bounds(col_ptr: &[usize], n: usize, num_chunks: usize) -> Vec<usize> {
    let mut bounds = Vec::with_capacity(num_chunks + 1);
    bounds.push(0);
    let total = col_ptr[n];
    for t in 1..num_chunks {
        let target = (total * t) / num_chunks;
        let prev = *bounds.last().unwrap();
        let j = match col_ptr[prev..=n].binary_search(&target) {
            Ok(off) => prev + off,
            Err(off) => (prev + off).min(n),
        };
        bounds.push(j);
    }
    bounds.push(n);
    bounds
}

/// Lower-triangle-trimmed per-chunk scratch layout: since every entry `(i, j)` in chunk `t`
/// (`j in [bounds[t], bounds[t+1])`) satisfies `i >= j >= bounds[t]`, chunk `t` only requires
/// scratch length `n - bounds[t]` (~half the memory and merge work of full `P * n` buffers).
struct ChunkOffsets {
    bounds: Vec<usize>,
    bases: Vec<usize>,
    total_len: usize,
}

impl ChunkOffsets {
    fn new(col_ptr: &[usize], n: usize, num_chunks: usize) -> Self {
        let bounds = nnz_balanced_col_bounds(col_ptr, n, num_chunks);
        let mut bases = Vec::with_capacity(num_chunks);
        let mut total = 0usize;
        for t in 0..num_chunks {
            bases.push(total);
            if bounds[t] < bounds[t + 1] {
                total += n - bounds[t];
            }
        }
        Self {
            bounds,
            bases,
            total_len: total,
        }
    }
}

/// Reusable Pass-1 per-chunk upper-triangle counts enabling 100% lock-free, bit-exact
/// parallel auction edge scatter without recomputing transpose counts.
struct ParPass1Counts {
    co: ChunkOffsets,
    t_counts: Vec<u32>,
    lower_cnt: Vec<u32>,
}

/// Dirty-checked atomic maximum for non-negative finite `f64` values.
///
/// For all finite `a >= +0.0`, IEEE-754 binary64 bit ordering is strictly monotonic, so
/// `AtomicU64::fetch_max` produces bit-exact deterministic maxima regardless of thread scheduling.
/// Checking `load(Relaxed)` first avoids cache-line invalidation on non-maximal entries.
#[inline(always)]
fn atomic_fmax_f64(slot: &AtomicU64, val: f64) {
    let bits = val.to_bits();
    if bits > slot.load(Ordering::Relaxed) {
        slot.fetch_max(bits, Ordering::Relaxed);
    }
}

/// Zero-copy O(1) conversion from `Vec<AtomicU64>` (holding IEEE-754 `f64` bit patterns)
/// to `Vec<f64>`.
#[inline]
fn atomic_u64_vec_into_f64(v: Vec<AtomicU64>) -> Vec<f64> {
    const {
        assert!(std::mem::size_of::<AtomicU64>() == std::mem::size_of::<f64>());
        assert!(std::mem::align_of::<AtomicU64>() == std::mem::align_of::<f64>());
    }
    let mut md = std::mem::ManuallyDrop::new(v);
    // SAFETY: `AtomicU64` and `f64` have identical size (8) and alignment (8), `v` is uniquely
    // owned (no concurrent atomic accesses remain), and every element holds valid `f64` bits.
    unsafe { Vec::from_raw_parts(md.as_mut_ptr() as *mut f64, md.len(), md.capacity()) }
}

/// Branchless maximum of two finite `f64` values.
#[inline(always)]
fn fmax_fast(a: f64, b: f64) -> f64 {
    if a > b { a } else { b }
}

/// Branchless maximum of two `f32` values.
#[inline(always)]
fn fmax_f32(a: f32, b: f32) -> f32 {
    if a > b { a } else { b }
}

/// Fast branchless natural logarithm from full-range `f64` (`x > 1e-150`) to `f32`,
/// with zero divisions and ~1e-6 accuracy across `[1e-150, 1e150]`.
#[inline(always)]
fn fast_ln_f32(x: f64) -> f32 {
    let bits = x.to_bits();
    let mut e = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000) as f32;
    if m > std::f32::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let t = m - 1.0;
    let poly = t * (1.0 + t * (-0.5 + t * (0.333_333_34 + t * (-0.25 + t * 0.2))));
    (e as f32) * std::f32::consts::LN_2 + poly
}

#[derive(Clone, Copy, Default)]
#[repr(C)]
struct AuctionEdge {
    row: u32,
    a: f32, // ln|A_ij| - log_col_max[j] <= 0.0
}

#[derive(Clone, Copy)]
struct TightCands {
    rows: [u32; 2],
    count: u8,
    has_more: bool,
}

impl Default for TightCands {
    #[inline]
    fn default() -> Self {
        Self {
            rows: [u32::MAX; 2],
            count: 0,
            has_more: false,
        }
    }
}

/// Hogg & Scott (2014) / SPRAL-style symmetric auction scaling with packed 8-byte
/// `(u32, f32)` edges and exact Duff-Pralet dual feasibility recovery (`|B_ij| <= 1.0`).
fn scale_auction_core_impl(
    mat: &SymCscMatrix,
    max_iters: usize,
    tol: f64,
    pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
) -> Option<(Vec<f64>, usize, usize)> {
    let n = mat.n;
    if n == 0 {
        return Some((Vec::new(), 0, 0));
    }
    if n >= u32::MAX as usize || mat.values.len().saturating_mul(2) >= u32::MAX as usize {
        return None;
    }

    let (counts, col_max, _diag_abs, par_pass1) = mat.compute_tier2_pass1_impl(None, pool);

    let mut total_nnz = 0usize;
    let mut max_deg = 0usize;
    let mut n_active = 0usize;
    for j in 0..n {
        let deg = counts[j] as usize;
        total_nnz += deg;
        if deg > max_deg {
            max_deg = deg;
        }
        if col_max[j] > SCALE_MIN_NORM {
            n_active += 1;
        }
    }

    scale_auction_core_precomputed_impl(
        mat, counts, col_max, max_deg, total_nnz, n_active, par_pass1, max_iters, tol, pool,
    )
}

/// Core symmetric auction scaling reusing precomputed Pass-1 `counts`, `col_max`,
/// and (when parallel) per-chunk scatter offsets.
///
/// Parallelizes edge-list construction, Pass-1 tight-candidate extraction, Jacobi bidding
/// sweeps (`unmatched.len() >= 1024`), and dual feasibility recovery across `pool`, while
/// remaining 100% deterministic and bit-identical between serial (`pool = None`) and
/// parallel (`pool = Some(pool)`) execution.
#[allow(clippy::too_many_arguments)]
fn scale_auction_core_precomputed_impl(
    mat: &SymCscMatrix,
    counts: Vec<u32>,
    col_max: Vec<f64>,
    max_deg: usize,
    total_nnz: usize,
    n_active: usize,
    par_pass1: Option<ParPass1Counts>,
    max_iters: usize,
    tol: f64,
    pool: Option<&crate::parallel::dag_pool::DagThreadPool>,
) -> Option<(Vec<f64>, usize, usize)> {
    let n = mat.n;
    if n == 0 || total_nnz == 0 {
        return Some((vec![1.0; n], 0, 0));
    }
    if n >= u32::MAX as usize || total_nnz >= u32::MAX as usize {
        return None;
    }

    let col_ptr = &mat.col_ptr;
    let row_idx = &mat.row_idx;
    let values = &mat.values;
    let use_par = pool.is_some_and(|p| values.len() >= PAR_NNZ_THRESH && p.num_threads() > 1);

    let mut f_ptr = vec![0u32; n + 1];
    let mut acc = 0u32;
    for j in 0..n {
        f_ptr[j] = acc;
        acc += counts[j];
    }
    f_ptr[n] = acc;

    let mut log_col_max = vec![0.0f32; n];
    if use_par && n >= 32_768 {
        let pool = pool.unwrap();
        let blk = 4096usize;
        let n_blks = n.div_ceil(blk);
        let lcm_ptr = SyncMutPtr(log_col_max.as_mut_ptr());
        let cmax_ref: &[f64] = &col_max;
        pool.parallel_for(n_blks, |bi| {
            let r0 = bi * blk;
            let r1 = (r0 + blk).min(n);
            // SAFETY: Disjoint block `[r0..r1)`.
            let out = unsafe { std::slice::from_raw_parts_mut(lcm_ptr.as_ptr().add(r0), r1 - r0) };
            for j in r0..r1 {
                if cmax_ref[j] > SCALE_MIN_NORM {
                    out[j - r0] = fast_ln_f32(cmax_ref[j]);
                }
            }
        });
    } else {
        for j in 0..n {
            if col_max[j] > SCALE_MIN_NORM {
                log_col_max[j] = fast_ln_f32(col_max[j]);
            }
        }
    }

    // Scatter compact 8-byte AuctionEdge(u32, f32) into uninitialized buffer and
    // simultaneously initialize tight row prices `price[i] = max_j a_{ij}` (<= 0.0).
    let mut edges_vec: Vec<AuctionEdge> = Vec::with_capacity(total_nnz);
    let mut price = vec![f32::NEG_INFINITY; n];

    if let (Some(p1), true) = (par_pass1, use_par) {
        let pool = pool.unwrap();
        let co = p1.co;
        let mut t_offsets = p1.t_counts;
        let lower_cnt = p1.lower_cnt;
        let num_chunks = co.bases.len();

        // Convert per-chunk upper-triangle counts in-place into exact destination offsets in
        // `edges_vec` matching the exact sequential ordering (upper entries in ascending chunk
        // order, followed by diagonal + lower entries at `lower_offset[i]`).
        let mut lower_offset = vec![0u32; n];
        let blk = 4096usize;
        let n_blks = n.div_ceil(blk);
        let off_ptr = SyncMutPtr(t_offsets.as_mut_ptr());
        let loff_ptr = SyncMutPtr(lower_offset.as_mut_ptr());
        let f_ptr_ref: &[u32] = &f_ptr;
        let lcnt_ref: &[u32] = &lower_cnt;
        pool.parallel_for(n_blks, |bi| {
            let r0 = bi * blk;
            let r1 = (r0 + blk).min(n);
            // SAFETY: Disjoint block `[r0..r1)` in `lower_offset` and disjoint per-row entries
            // `co.bases[t] + (i - c0)` inside `t_offsets`.
            let loff_out =
                unsafe { std::slice::from_raw_parts_mut(loff_ptr.as_ptr().add(r0), r1 - r0) };
            let t_off_base = off_ptr.as_ptr();
            for i in r0..r1 {
                let mut off = f_ptr_ref[i];
                for t in 0..num_chunks {
                    let c0 = co.bounds[t];
                    if c0 < co.bounds[t + 1] && c0 <= i {
                        let idx = co.bases[t] + (i - c0);
                        unsafe {
                            let slot = t_off_base.add(idx);
                            let c = *slot;
                            *slot = off;
                            off += c;
                        }
                    }
                }
                debug_assert_eq!(off + lcnt_ref[i], f_ptr_ref[i + 1]);
                loff_out[i - r0] = off;
            }
        });

        let mut t_price = Box::<[f32]>::new_uninit_slice(co.total_len);
        let edges_ptr = SyncMutPtr(edges_vec.as_mut_ptr());
        let t_price_ptr = SyncMutPtr(t_price.as_mut_ptr());
        let lcm_ref: &[f32] = &log_col_max;
        let loff_ref: &[u32] = &lower_offset;

        pool.parallel_for(num_chunks, |t| {
            let c0 = co.bounds[t];
            let c1 = co.bounds[t + 1];
            if c0 >= c1 {
                return;
            }
            let base = co.bases[t];
            let len = n - c0;
            // SAFETY: Disjoint per-chunk slices in `t_offsets` and `t_price`, and disjoint
            // precomputed target sub-intervals inside `edges_vec`.
            let local_off =
                unsafe { std::slice::from_raw_parts_mut(off_ptr.as_ptr().add(base), len) };
            let local_price_uninit =
                unsafe { std::slice::from_raw_parts_mut(t_price_ptr.as_ptr().add(base), len) };
            for slot in local_price_uninit.iter_mut() {
                slot.write(f32::NEG_INFINITY);
            }
            // SAFETY: Every element in `local_price_uninit` was initialized above.
            let local_price = unsafe {
                std::slice::from_raw_parts_mut(local_price_uninit.as_mut_ptr() as *mut f32, len)
            };
            let e_base = edges_ptr.as_ptr();

            for j in c0..c1 {
                let mut k = col_ptr[j];
                let end = col_ptr[j + 1];
                let lcm_j = lcm_ref[j];
                let mut cj = loff_ref[j] as usize;
                let mut pj = local_price[j - c0];
                if k < end && row_idx[k] == j {
                    let a = values[k].abs();
                    if a > SCALE_MIN_NORM && a.is_finite() {
                        let w = (fast_ln_f32(a) - lcm_j).min(0.0);
                        unsafe {
                            e_base.add(cj).write(AuctionEdge {
                                row: j as u32,
                                a: w,
                            });
                        }
                        cj += 1;
                        pj = fmax_f32(pj, w);
                    }
                    k += 1;
                }
                let rows = &row_idx[k..end];
                let vals = &values[k..end];
                for p in 0..rows.len() {
                    let a = vals[p].abs();
                    if a > SCALE_MIN_NORM && a.is_finite() {
                        let i = rows[p];
                        let la = fast_ln_f32(a);
                        let wj = (la - lcm_j).min(0.0);
                        unsafe {
                            e_base.add(cj).write(AuctionEdge {
                                row: i as u32,
                                a: wj,
                            });
                        }
                        cj += 1;
                        let off_i = i - c0;
                        let pi = local_price[off_i];
                        local_price[off_i] = fmax_f32(pi, wj);

                        let wi = (la - lcm_ref[i]).min(0.0);
                        let ci = local_off[off_i] as usize;
                        unsafe {
                            e_base.add(ci).write(AuctionEdge {
                                row: j as u32,
                                a: wi,
                            });
                        }
                        local_off[off_i] = (ci + 1) as u32;
                        pj = fmax_f32(pj, wi);
                    }
                }
                local_price[j - c0] = pj;
                debug_assert_eq!(cj as u32, f_ptr_ref[j + 1]);
            }
        });

        // SAFETY: Every index in `0..total_nnz` was initialized exactly once by its owning chunk.
        unsafe {
            edges_vec.set_len(total_nnz);
        }

        let price_ptr = SyncMutPtr(price.as_mut_ptr());
        let tp_ref: &[MaybeUninit<f32>] = &t_price;
        pool.parallel_for(n_blks, |bi| {
            let r0 = bi * blk;
            let r1 = (r0 + blk).min(n);
            // SAFETY: Disjoint row block `[r0..r1)`.
            let out =
                unsafe { std::slice::from_raw_parts_mut(price_ptr.as_ptr().add(r0), r1 - r0) };
            for i in r0..r1 {
                let mut p = f32::NEG_INFINITY;
                for t in 0..num_chunks {
                    let c0 = co.bounds[t];
                    if c0 < co.bounds[t + 1] && c0 <= i {
                        // SAFETY: Every active chunk `t` initialized `[bases[t]..bases[t] + (n - c0))`.
                        let v = unsafe { tp_ref[co.bases[t] + (i - c0)].assume_init() };
                        p = fmax_f32(p, v);
                    }
                }
                out[i - r0] = if p.is_finite() { p } else { 0.0 };
            }
        });
    } else {
        let edges_uninit = edges_vec.spare_capacity_mut();
        let mut cursor = f_ptr[..n].to_vec();
        for j in 0..n {
            let mut k = col_ptr[j];
            let end = col_ptr[j + 1];
            let lcm_j = log_col_max[j];
            let mut cj = cursor[j] as usize;
            if k < end && row_idx[k] == j {
                let a = values[k].abs();
                if a > SCALE_MIN_NORM && a.is_finite() {
                    let w = (fast_ln_f32(a) - lcm_j).min(0.0);
                    edges_uninit[cj].write(AuctionEdge {
                        row: j as u32,
                        a: w,
                    });
                    cj += 1;
                    let pj = price[j];
                    price[j] = if w > pj { w } else { pj };
                }
                k += 1;
            }
            let rows = &row_idx[k..end];
            let vals = &values[k..end];
            for p in 0..rows.len() {
                let a = vals[p].abs();
                if a > SCALE_MIN_NORM && a.is_finite() {
                    let i = rows[p];
                    let la = fast_ln_f32(a);
                    let wj = (la - lcm_j).min(0.0);
                    edges_uninit[cj].write(AuctionEdge {
                        row: i as u32,
                        a: wj,
                    });
                    cj += 1;
                    let pi = price[i];
                    price[i] = if wj > pi { wj } else { pi };

                    let wi = (la - log_col_max[i]).min(0.0);
                    let ci = cursor[i] as usize;
                    edges_uninit[ci].write(AuctionEdge {
                        row: j as u32,
                        a: wi,
                    });
                    cursor[i] = (ci + 1) as u32;
                    let pj = price[j];
                    price[j] = if wi > pj { wi } else { pj };
                }
            }
            cursor[j] = cj as u32;
        }
        for j in 0..n {
            assert_eq!(cursor[j], f_ptr[j + 1], "auction edge scatter mismatch");
            if !price[j].is_finite() {
                price[j] = 0.0;
            }
        }
        // SAFETY: Every index in 0..total_nnz lies in exactly one [f_ptr[j]..f_ptr[j+1])
        // interval and cursor[j] == f_ptr[j+1] confirms every element was initialized.
        unsafe {
            edges_vec.set_len(total_nnz);
        }
    }
    let edges = edges_vec;

    let avg_deg = total_nnz / n.max(1);
    let is_arrow = max_deg > 64 && max_deg > 16 * avg_deg.max(1);
    let dense_thresh = (avg_deg.max(16) * 8).min(max_deg);

    let mut row_match = vec![u32::MAX; n];
    let mut col_match = vec![u32::MAX; n];
    let mut col_max_b = vec![0.0f32; n];
    let mut cands = vec![TightCands::default(); n];
    let mut unmatched = Vec::<u32>::with_capacity(n / 2);
    let mut next_unmatched = Vec::<u32>::with_capacity(n / 2);
    let mut matched = 0usize;

    // Pass 1A: single-pass extraction of per-column `col_max_b[j]` and up to 2 tight
    // candidate rows against read-only `price` (parallelized across `pool`, 100% bit-identical).
    const AUC_TIGHT: f32 = 1e-4;
    let extract_col_cands = |j: usize, price_slice: &[f32]| -> (f32, TightCands) {
        let start = f_ptr[j] as usize;
        let end = f_ptr[j + 1] as usize;
        if start == end {
            return (0.0, TightCands::default());
        }
        let slice = &edges[start..end];
        let mut max_b = f32::NEG_INFINITY;
        let mut tc = TightCands::default();
        for &e in slice {
            let b = e.a - price_slice[e.row as usize];
            if b > max_b + AUC_TIGHT {
                max_b = b;
                tc.rows[0] = e.row;
                tc.count = 1;
                tc.has_more = false;
            } else if b >= max_b - AUC_TIGHT {
                if b > max_b {
                    max_b = b;
                }
                if tc.count < 2 {
                    tc.rows[tc.count as usize] = e.row;
                    tc.count += 1;
                } else {
                    tc.has_more = true;
                }
            }
        }
        (max_b, tc)
    };

    if use_par {
        let pool = pool.unwrap();
        let blk = 1024usize;
        let n_blks = n.div_ceil(blk);
        let max_b_ptr = SyncMutPtr(col_max_b.as_mut_ptr());
        let cands_ptr = SyncMutPtr(cands.as_mut_ptr());
        let price_ref: &[f32] = &price;
        pool.parallel_for(n_blks, |bi| {
            let r0 = bi * blk;
            let r1 = (r0 + blk).min(n);
            // SAFETY: Disjoint column blocks `[r0..r1)`.
            let mb_out =
                unsafe { std::slice::from_raw_parts_mut(max_b_ptr.as_ptr().add(r0), r1 - r0) };
            let tc_out =
                unsafe { std::slice::from_raw_parts_mut(cands_ptr.as_ptr().add(r0), r1 - r0) };
            for j in r0..r1 {
                let (mb, tc) = extract_col_cands(j, price_ref);
                mb_out[j - r0] = mb;
                tc_out[j - r0] = tc;
            }
        });
    } else {
        for j in 0..n {
            let (mb, tc) = extract_col_cands(j, &price);
            col_max_b[j] = mb;
            cands[j] = tc;
        }
    }

    // Pass 1B: fast O(n) sequential greedy claim over pre-extracted tight candidates.
    let greedy_claim = |j: usize,
                        price: &[f32],
                        col_max_b: &[f32],
                        cands: &[TightCands],
                        row_match: &mut [u32],
                        col_match: &mut [u32],
                        unmatched: &mut Vec<u32>,
                        matched: &mut usize| {
        let start = f_ptr[j] as usize;
        let end = f_ptr[j + 1] as usize;
        if start == end {
            return;
        }
        let tc = cands[j];
        let mut best_free = u32::MAX;
        for c in 0..(tc.count as usize) {
            let r = tc.rows[c];
            if row_match[r as usize] == u32::MAX {
                best_free = r;
                break;
            }
        }
        if best_free == u32::MAX && tc.has_more {
            let thresh = col_max_b[j] - AUC_TIGHT;
            for &e in &edges[start..end] {
                if row_match[e.row as usize] == u32::MAX && e.a - price[e.row as usize] >= thresh {
                    best_free = e.row;
                    break;
                }
            }
        }
        if best_free != u32::MAX {
            row_match[best_free as usize] = j as u32;
            col_match[j] = best_free;
            *matched += 1;
        } else {
            unmatched.push(j as u32);
        }
    };

    if is_arrow {
        for j in 0..n {
            if (f_ptr[j + 1] - f_ptr[j]) as usize <= dense_thresh {
                greedy_claim(
                    j,
                    &price,
                    &col_max_b,
                    &cands,
                    &mut row_match,
                    &mut col_match,
                    &mut unmatched,
                    &mut matched,
                );
            }
        }
        for j in 0..n {
            if (f_ptr[j + 1] - f_ptr[j]) as usize > dense_thresh {
                greedy_claim(
                    j,
                    &price,
                    &col_max_b,
                    &cands,
                    &mut row_match,
                    &mut col_match,
                    &mut unmatched,
                    &mut matched,
                );
            }
        }
    } else {
        for j in 0..n {
            greedy_claim(
                j,
                &price,
                &col_max_b,
                &cands,
                &mut row_match,
                &mut col_match,
                &mut unmatched,
                &mut matched,
            );
        }
    }

    let arrow_bid_deg = avg_deg.max(16) * 16;

    // Pass 2: fast 1-step tight-edge augmentation (Duff-Koster style) using cached `cands` & `col_max_b`.
    if !unmatched.is_empty() {
        let mut col_scan = f_ptr[..n].to_vec();
        next_unmatched.clear();
        for &j_u32 in &unmatched {
            let j = j_u32 as usize;
            let start = f_ptr[j] as usize;
            let end = f_ptr[j + 1] as usize;
            let tc = cands[j];
            let mut aug = false;

            // Fast check over pre-extracted tight candidates first before touching `edges`.
            for c in 0..(tc.count as usize) {
                let r = tc.rows[c];
                let i = r as usize;
                let j2_u32 = row_match[i];
                if j2_u32 == u32::MAX {
                    row_match[i] = j_u32;
                    col_match[j] = r;
                    matched += 1;
                    aug = true;
                    break;
                }
                let j2 = j2_u32 as usize;
                let tc2 = cands[j2];
                for c2 in 0..(tc2.count as usize) {
                    let r2 = tc2.rows[c2];
                    if row_match[r2 as usize] == u32::MAX {
                        row_match[r2 as usize] = j2_u32;
                        col_match[j2] = r2;
                        row_match[i] = j_u32;
                        col_match[j] = r;
                        matched += 1;
                        aug = true;
                        break;
                    }
                }
                if aug {
                    break;
                }
                let e2 = f_ptr[j2 + 1] as usize;
                let mut cur = col_scan[j2] as usize;
                if tc2.has_more
                    && cur < e2
                    && !(is_arrow && (e2 - f_ptr[j2] as usize) > arrow_bid_deg)
                {
                    let t2 = col_max_b[j2] - AUC_TIGHT;
                    while cur < e2 {
                        let ed = edges[cur];
                        cur += 1;
                        if row_match[ed.row as usize] == u32::MAX
                            && ed.a - price[ed.row as usize] >= t2
                        {
                            col_scan[j2] = cur as u32;
                            row_match[ed.row as usize] = j2_u32;
                            col_match[j2] = ed.row;
                            row_match[i] = j_u32;
                            col_match[j] = r;
                            matched += 1;
                            aug = true;
                            break;
                        }
                    }
                    col_scan[j2] = cur as u32;
                    if aug {
                        break;
                    }
                }
            }

            if !aug && tc.has_more {
                let thresh = col_max_b[j] - AUC_TIGHT;
                'p2: for &e in &edges[start..end] {
                    if e.a - price[e.row as usize] < thresh {
                        continue;
                    }
                    let i = e.row as usize;
                    let j2_u32 = row_match[i];
                    if j2_u32 == u32::MAX {
                        row_match[i] = j_u32;
                        col_match[j] = e.row;
                        matched += 1;
                        aug = true;
                        break;
                    }
                    let j2 = j2_u32 as usize;
                    let e2 = f_ptr[j2 + 1] as usize;
                    let mut cur = col_scan[j2] as usize;
                    if cur >= e2 || (is_arrow && (e2 - f_ptr[j2] as usize) > arrow_bid_deg) {
                        continue;
                    }
                    let t2 = col_max_b[j2] - AUC_TIGHT;
                    while cur < e2 {
                        let ed = edges[cur];
                        cur += 1;
                        if row_match[ed.row as usize] == u32::MAX
                            && ed.a - price[ed.row as usize] >= t2
                        {
                            col_scan[j2] = cur as u32;
                            row_match[ed.row as usize] = j2_u32;
                            col_match[j2] = ed.row;
                            row_match[i] = j_u32;
                            col_match[j] = e.row;
                            matched += 1;
                            aug = true;
                            break 'p2;
                        }
                    }
                    col_scan[j2] = cur as u32;
                }
            }
            if !aug {
                next_unmatched.push(j_u32);
            }
        }
        std::mem::swap(&mut unmatched, &mut next_unmatched);
    }

    // Hybrid Deterministic Parallel-Jacobi + Tail Gauss-Seidel Auction:
    // - Phase A (Jacobi): while `unmatched.len() >= 512`, compute all bids in parallel
    //   against read-only `price` and resolve row conflicts deterministically in O(|unmatched|).
    // - Phase B (Tail Gauss-Seidel): resolve the small remaining unmatched tail via at most
    //   3 short bounded LIFO sweeps up to 98.8% matching.
    // Keeping `eps` in `[0.35, 1.0]` preserves tight dual optimality (zero extra delayed pivots
    // on ncvxqp3/c-64/c-71) while eliminating long tail churn.
    let mut eps: f32 = 0.35;
    let max_scans: u64 = (total_nnz as u64).saturating_mul(8).max(1_000_000);
    let mut edge_scans = 0u64;
    let mut sweeps = 0usize;
    let mut stall_sweeps = 0usize;
    const MAX_JACOBI_SWEEPS: usize = 24;
    const JACOBI_MIN_UNMATCHED: usize = 512;
    const BID_EXHAUSTED: u32 = u32::MAX;
    const BID_DEFERRED: u32 = u32::MAX - 1;

    if unmatched.len() >= JACOBI_MIN_UNMATCHED
        && matched.saturating_mul(1000) < n_active.saturating_mul(988)
    {
        let mut bids = Vec::<(u32, f32)>::new();
        let mut row_best_bid = vec![-1.0f32; n];
        let mut row_winner = vec![0u32; n];
        let mut touched_rows = Vec::<u32>::with_capacity(unmatched.len().min(n));
        let mut evicted = Vec::<u32>::with_capacity(unmatched.len().min(n));

        while unmatched.len() >= JACOBI_MIN_UNMATCHED
            && sweeps < MAX_JACOBI_SWEEPS
            && edge_scans < max_scans
        {
            if matched.saturating_mul(1000) >= n_active.saturating_mul(988) {
                break;
            }
            sweeps += 1;
            let u_len = unmatched.len();
            bids.resize(u_len, (BID_EXHAUSTED, 0.0));

            let compute_bid =
                |k: usize, price_slice: &[f32], cur_eps: f32, sw: usize| -> (u32, f32) {
                    let j = unmatched[k] as usize;
                    let start = f_ptr[j] as usize;
                    let end = f_ptr[j + 1] as usize;
                    let deg = end - start;
                    if is_arrow && deg > arrow_bid_deg && sw > 1 {
                        return (BID_DEFERRED, 0.0);
                    }
                    let mut best_row = BID_EXHAUSTED;
                    let mut b1 = f32::NEG_INFINITY;
                    let mut b2 = f32::NEG_INFINITY;
                    for &e in &edges[start..end] {
                        let b = e.a - price_slice[e.row as usize];
                        if b > b1 {
                            b2 = b1;
                            b1 = b;
                            best_row = e.row;
                        } else if b > b2 {
                            b2 = b;
                        }
                    }
                    if best_row == BID_EXHAUSTED
                        || !b1.is_finite()
                        || price_slice[best_row as usize] > 1000.0
                    {
                        return (BID_EXHAUSTED, 0.0);
                    }
                    let delta = if b2 > -1e30 {
                        (b1 - b2) + cur_eps
                    } else {
                        cur_eps
                    };
                    (best_row, delta)
                };

            if use_par && u_len >= 1024 {
                let pool = pool.unwrap();
                let blk = 256usize;
                let n_blks = u_len.div_ceil(blk);
                let bids_ptr = SyncMutPtr(bids.as_mut_ptr());
                let price_ref: &[f32] = &price;
                let cur_eps = eps;
                let sw = sweeps;
                pool.parallel_for(n_blks, |bi| {
                    let k0 = bi * blk;
                    let k1 = (k0 + blk).min(u_len);
                    // SAFETY: Disjoint slice `[k0..k1)` inside `bids`.
                    let out = unsafe {
                        std::slice::from_raw_parts_mut(bids_ptr.as_ptr().add(k0), k1 - k0)
                    };
                    for k in k0..k1 {
                        out[k - k0] = compute_bid(k, price_ref, cur_eps, sw);
                    }
                });
            } else {
                let cur_eps = eps;
                let sw = sweeps;
                for k in 0..u_len {
                    bids[k] = compute_bid(k, &price, cur_eps, sw);
                }
            }

            for (k, &j_u32) in unmatched.iter().enumerate() {
                if bids[k].0 != BID_DEFERRED {
                    let j = j_u32 as usize;
                    edge_scans += (f_ptr[j + 1] - f_ptr[j]) as u64;
                }
            }

            touched_rows.clear();
            for (k, &(r, bid)) in bids.iter().enumerate() {
                if r >= BID_DEFERRED {
                    continue;
                }
                let ru = r as usize;
                let prev_best = row_best_bid[ru];
                if prev_best < 0.0 {
                    touched_rows.push(r);
                    row_best_bid[ru] = bid;
                    row_winner[ru] = k as u32;
                } else if bid > prev_best {
                    row_best_bid[ru] = bid;
                    row_winner[ru] = k as u32;
                }
            }

            let mut newly_matched = 0usize;
            evicted.clear();
            for &r in &touched_rows {
                let ru = r as usize;
                let wk = row_winner[ru] as usize;
                let j_u32 = unmatched[wk];
                price[ru] += row_best_bid[ru];
                row_best_bid[ru] = -1.0;

                let prev_col = row_match[ru];
                row_match[ru] = j_u32;
                col_match[j_u32 as usize] = r;
                if prev_col == u32::MAX {
                    matched += 1;
                    newly_matched += 1;
                } else {
                    col_match[prev_col as usize] = u32::MAX;
                    evicted.push(prev_col);
                }
            }

            next_unmatched.clear();
            for (k, &j_u32) in unmatched.iter().enumerate() {
                if col_match[j_u32 as usize] == u32::MAX && bids[k].0 != BID_EXHAUSTED {
                    next_unmatched.push(j_u32);
                }
            }
            next_unmatched.extend_from_slice(&evicted);
            std::mem::swap(&mut unmatched, &mut next_unmatched);

            if matched.saturating_mul(1000) >= n_active.saturating_mul(988) {
                break;
            }
            if sweeps >= 5
                && matched.saturating_mul(1000) >= n_active.saturating_mul(982)
                && newly_matched.saturating_mul(400) < n_active
            {
                break;
            }
            if newly_matched == 0 {
                stall_sweeps += 1;
                eps = (eps * 1.6).min(1.0);
                if stall_sweeps >= 2 && matched.saturating_mul(100) >= n_active.saturating_mul(97) {
                    break;
                }
            } else {
                stall_sweeps = 0;
                if newly_matched.saturating_mul(5) < unmatched.len() {
                    eps = (eps * 1.35).min(0.95);
                }
            }
        }
    }

    // Phase B: fast bounded LIFO-chain Gauss-Seidel tail for small remaining `unmatched`.
    const MAX_GS_SWEEPS: usize = 2;
    const CHAIN_BUDGET: usize = 10;
    let mut gs_sweeps = 0usize;
    while !unmatched.is_empty() && gs_sweeps < MAX_GS_SWEEPS && edge_scans < max_scans {
        if matched.saturating_mul(1000) >= n_active.saturating_mul(988) {
            break;
        }
        gs_sweeps += 1;
        next_unmatched.clear();
        let mut newly_matched = 0usize;

        for &j0_u32 in &unmatched {
            if edge_scans >= max_scans {
                next_unmatched.push(j0_u32);
                continue;
            }
            let mut cur_j_u32 = j0_u32;
            let mut hops = 0usize;
            loop {
                let j = cur_j_u32 as usize;
                let start = f_ptr[j] as usize;
                let end = f_ptr[j + 1] as usize;
                let deg = end - start;
                if is_arrow && deg > arrow_bid_deg && hops > 0 {
                    next_unmatched.push(cur_j_u32);
                    break;
                }
                edge_scans += deg as u64;

                let mut best_row = u32::MAX;
                let mut b1 = f32::NEG_INFINITY;
                let mut b2 = f32::NEG_INFINITY;

                for &e in &edges[start..end] {
                    let b = e.a - price[e.row as usize];
                    if b > b1 {
                        b2 = b1;
                        b1 = b;
                        best_row = e.row;
                    } else if b > b2 {
                        b2 = b;
                    }
                }

                if best_row == u32::MAX || !b1.is_finite() {
                    break;
                }
                if price[best_row as usize] > 1000.0 {
                    break;
                }

                let delta = if b2 > -1e30 { (b1 - b2) + eps } else { eps };
                price[best_row as usize] += delta;

                let prev_col = row_match[best_row as usize];
                row_match[best_row as usize] = cur_j_u32;
                col_match[j] = best_row;

                if prev_col == u32::MAX {
                    matched += 1;
                    newly_matched += 1;
                    break;
                }

                col_match[prev_col as usize] = u32::MAX;
                hops += 1;
                if hops >= CHAIN_BUDGET || edge_scans >= max_scans {
                    next_unmatched.push(prev_col);
                    break;
                }
                cur_j_u32 = prev_col;
            }
        }

        std::mem::swap(&mut unmatched, &mut next_unmatched);

        if matched.saturating_mul(1000) >= n_active.saturating_mul(988) {
            break;
        }
        if gs_sweeps >= 2
            && matched.saturating_mul(1000) >= n_active.saturating_mul(982)
            && newly_matched.saturating_mul(400) < n_active
        {
            break;
        }
        if newly_matched == 0 {
            stall_sweeps += 1;
            eps = (eps * 1.6).min(1.0);
            if stall_sweeps >= 2 && matched.saturating_mul(100) >= n_active.saturating_mul(97) {
                break;
            }
        } else {
            stall_sweeps = 0;
            if newly_matched.saturating_mul(5) < unmatched.len() {
                eps = (eps * 1.35).min(0.95);
            }
        }
    }

    // Guard 1: Hall-violating / heavily singular graphs cannot achieve near-perfect matching,
    // which causes auction dual prices to run away on contested hubs. Fall back directly to
    // pure branchless Ruiz reusing precomputed `col_max`.
    let min_matched = (0.97 * n_active as f64) as usize;
    if n_active > 0 && matched < min_matched {
        let (ruiz_scale, _) = mat.ruiz_scale_from_ext_impl(
            vec![1.0f64; n],
            true,
            Some(col_max),
            max_iters,
            tol,
            pool,
        );
        return Some((ruiz_scale, n_active, n_active));
    }

    // Exact dual feasibility recovery: v[j] = max_i (a_ij - price[i]).
    // Guarantees |s_i * A_ij * s_j| <= 1.0 for ALL (i, j) regardless of early auction stop.
    // Parallelized across `pool` with zero contention and bit-identical results.
    let mut scale = vec![1.0f64; n];
    let mut log_scale = vec![0.0f64; n];
    let mut matched_both = vec![false; n];
    if use_par {
        let pool = pool.unwrap();
        let blk = 2048usize;
        let n_blks = n.div_ceil(blk);
        let scale_ptr = SyncMutPtr(scale.as_mut_ptr());
        let lscale_ptr = SyncMutPtr(log_scale.as_mut_ptr());
        let mb_ptr = SyncMutPtr(matched_both.as_mut_ptr());
        let f_ptr_ref: &[u32] = &f_ptr;
        let edges_ref: &[AuctionEdge] = &edges;
        let price_ref: &[f32] = &price;
        let cmax_ref: &[f64] = &col_max;
        let lcm_ref: &[f32] = &log_col_max;
        let rmatch_ref: &[u32] = &row_match;
        let cmatch_ref: &[u32] = &col_match;

        pool.parallel_for(n_blks, |bi| {
            let r0 = bi * blk;
            let r1 = (r0 + blk).min(n);
            // SAFETY: Disjoint column block `[r0..r1)`.
            let s_out =
                unsafe { std::slice::from_raw_parts_mut(scale_ptr.as_ptr().add(r0), r1 - r0) };
            let ls_out =
                unsafe { std::slice::from_raw_parts_mut(lscale_ptr.as_ptr().add(r0), r1 - r0) };
            let mb_out =
                unsafe { std::slice::from_raw_parts_mut(mb_ptr.as_ptr().add(r0), r1 - r0) };
            for j in r0..r1 {
                let start = f_ptr_ref[j] as usize;
                let end = f_ptr_ref[j + 1] as usize;
                if start == end || cmax_ref[j] <= SCALE_MIN_NORM {
                    continue;
                }
                let mut max_b = f32::NEG_INFINITY;
                for &e in &edges_ref[start..end] {
                    let b = e.a - price_ref[e.row as usize];
                    if b > max_b {
                        max_b = b;
                    }
                }
                if max_b.is_finite() {
                    let ls = (-0.5
                        * ((price_ref[j] as f64) + (max_b as f64) + (lcm_ref[j] as f64)))
                        .clamp(-SCALE_MAX_LOG, SCALE_MAX_LOG);
                    if ls.is_finite() {
                        ls_out[j - r0] = ls;
                        s_out[j - r0] = ls.exp();
                        if rmatch_ref[j] != u32::MAX && cmatch_ref[j] != u32::MAX {
                            mb_out[j - r0] = true;
                        }
                    }
                }
            }
        });
    } else {
        for j in 0..n {
            let start = f_ptr[j] as usize;
            let end = f_ptr[j + 1] as usize;
            if start == end || col_max[j] <= SCALE_MIN_NORM {
                continue;
            }
            let mut max_b = f32::NEG_INFINITY;
            for &e in &edges[start..end] {
                let b = e.a - price[e.row as usize];
                if b > max_b {
                    max_b = b;
                }
            }
            if max_b.is_finite() {
                let ls = (-0.5 * ((price[j] as f64) + (max_b as f64) + (log_col_max[j] as f64)))
                    .clamp(-SCALE_MAX_LOG, SCALE_MAX_LOG);
                if ls.is_finite() {
                    log_scale[j] = ls;
                    scale[j] = ls.exp();
                    if row_match[j] != u32::MAX && col_match[j] != u32::MAX {
                        matched_both[j] = true;
                    }
                }
            }
        }
    }

    // For rows not matched on both sides, rescale to exact unit l_inf norm in log-space
    // (single exp() per unmatched row instead of exp() per edge).
    if matched < n {
        for i in 0..n {
            if col_max[i] > SCALE_MIN_NORM && !matched_both[i] {
                let mut max_log = f64::NEG_INFINITY;
                let sp = f_ptr[i] as usize;
                let ep = f_ptr[i + 1] as usize;
                let lcm_i = log_col_max[i] as f64;
                for &e in &edges[sp..ep] {
                    let lv = lcm_i + (e.a as f64) + log_scale[e.row as usize];
                    if lv > max_log {
                        max_log = lv;
                    }
                }
                if max_log.is_finite() && max_log > -SCALE_MAX_LOG {
                    let ls = (-max_log).clamp(-SCALE_MAX_LOG, SCALE_MAX_LOG);
                    log_scale[i] = ls;
                    scale[i] = ls.exp();
                }
            }
        }
    }

    // Guard 2 & 3: verify no dual-price scale runaway (`max_s / min_s > 1e12` when raw
    // `rinf_ratio < 1e8`) and no Duff-Pralet feasibility violation (`|s_i * A_ij * s_j| > 4.0`).
    // Whenever triggered, fall back cleanly to pure branchless Ruiz reusing `col_max`.
    let mut min_rinf = f64::INFINITY;
    let mut max_rinf = 0.0f64;
    let mut min_s = f64::INFINITY;
    let mut max_s = 0.0f64;
    let mut fallback_ruiz = false;
    for j in 0..n {
        let r = col_max[j];
        if r > SCALE_MIN_NORM && r.is_finite() {
            if r < min_rinf {
                min_rinf = r;
            }
            if r > max_rinf {
                max_rinf = r;
            }
            let s = scale[j];
            if !s.is_finite() || s <= 0.0 {
                fallback_ruiz = true;
                break;
            }
            if s < min_s {
                min_s = s;
            }
            if s > max_s {
                max_s = s;
            }
        }
    }
    if !fallback_ruiz && min_rinf.is_finite() && min_rinf > 0.0 && min_s.is_finite() && min_s > 0.0
    {
        let rinf_ratio = max_rinf / min_rinf;
        let s_ratio = max_s / min_s;
        if !s_ratio.is_finite() || (rinf_ratio < 1e8 && s_ratio > 1e12) {
            fallback_ruiz = true;
        }
    }
    if !fallback_ruiz {
        let safe_product = min_s >= 1e-100 && max_s <= 1e100;
        if use_par {
            let pool = pool.unwrap();
            let violated = AtomicBool::new(false);
            let n_chunks = (pool.num_threads() * 4).min(n.max(1));
            let bounds = nnz_balanced_col_bounds(col_ptr, n, n_chunks);
            let scale_ref: &[f64] = &scale;
            let viol_ref: &AtomicBool = &violated;
            pool.parallel_for(n_chunks, |ci| {
                let c0 = bounds[ci];
                let c1 = bounds[ci + 1];
                if c0 >= c1 || viol_ref.load(Ordering::Relaxed) {
                    return;
                }
                for j in c0..c1 {
                    if (j & 63) == 0 && viol_ref.load(Ordering::Relaxed) {
                        return;
                    }
                    let sj = scale_ref[j];
                    let start = col_ptr[j];
                    let end = col_ptr[j + 1];
                    let rows = &row_idx[start..end];
                    let vals = &values[start..end];
                    if safe_product {
                        for p in 0..rows.len() {
                            let a = vals[p].abs();
                            if a > SCALE_MIN_NORM && a.is_finite() {
                                let scaled_abs = a * (scale_ref[rows[p]] * sj);
                                if !(scaled_abs <= 4.0) {
                                    viol_ref.store(true, Ordering::Relaxed);
                                    return;
                                }
                            }
                        }
                    } else {
                        for p in 0..rows.len() {
                            let a = vals[p].abs();
                            if a > SCALE_MIN_NORM && a.is_finite() {
                                let si = scale_ref[rows[p]];
                                let factor = si * sj;
                                let scaled_abs = if factor.is_finite() && factor > 0.0 {
                                    a * factor
                                } else {
                                    (a * si) * sj
                                };
                                if !(scaled_abs <= 4.0) {
                                    viol_ref.store(true, Ordering::Relaxed);
                                    return;
                                }
                            }
                        }
                    }
                }
            });
            fallback_ruiz = violated.load(Ordering::Relaxed);
        } else {
            'check_scaled: for j in 0..n {
                let sj = scale[j];
                let start = col_ptr[j];
                let end = col_ptr[j + 1];
                let rows = &row_idx[start..end];
                let vals = &values[start..end];
                if safe_product {
                    for p in 0..rows.len() {
                        let a = vals[p].abs();
                        if a > SCALE_MIN_NORM && a.is_finite() {
                            let scaled_abs = a * (scale[rows[p]] * sj);
                            if !(scaled_abs <= 4.0) {
                                fallback_ruiz = true;
                                break 'check_scaled;
                            }
                        }
                    }
                } else {
                    for p in 0..rows.len() {
                        let a = vals[p].abs();
                        if a > SCALE_MIN_NORM && a.is_finite() {
                            let si = scale[rows[p]];
                            let factor = si * sj;
                            let scaled_abs = if factor.is_finite() && factor > 0.0 {
                                a * factor
                            } else {
                                (a * si) * sj
                            };
                            if !(scaled_abs <= 4.0) {
                                fallback_ruiz = true;
                                break 'check_scaled;
                            }
                        }
                    }
                }
            }
        }
    }
    if fallback_ruiz {
        let (ruiz_scale, _) = mat.ruiz_scale_from_ext_impl(
            vec![1.0f64; n],
            true,
            Some(col_max),
            max_iters,
            tol,
            pool,
        );
        return Some((ruiz_scale, n_active, n_active));
    }

    Some((scale, matched, n_active))
}

/// Fast branchless natural logarithm for strictly positive finite normal `f64` values
/// (`x > 1e-150`), accurate to `< 5e-13` absolute error across `[1e-150, 1e150]`.
#[inline(always)]
fn fast_ln(x: f64) -> f64 {
    let bits = x.to_bits();
    let mut e = (((bits >> 52) & 0x7ff) as i32) - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m > std::f64::consts::SQRT_2 {
        m *= 0.5;
        e += 1;
    }
    let s = (m - 1.0) / (m + 1.0);
    let s2 = s * s;
    let poly = 1.0
        + s2 * ((1.0 / 3.0)
            + s2 * ((1.0 / 5.0)
                + s2 * ((1.0 / 7.0)
                    + s2 * ((1.0 / 9.0) + s2 * ((1.0 / 11.0) + s2 * (1.0 / 13.0))))));
    (e as f64) * std::f64::consts::LN_2 + (2.0 * s) * poly
}

/// Rounds a strictly positive scale factor to the nearest exact power of two
/// within `[2^-498, 2^498]` so `fl(D_s * A * D_s) == D_s * A * D_s` has zero
/// mantissa rounding error.
///
/// Uses exact IEEE-754 bit manipulation (zero `log2()` / `powi()` calls): for `s = m * 2^e`
/// with `m in [1, 2)`, `round(log2(s)) == e + (m >= sqrt(2))`.
#[inline(always)]
fn round_pow2_scale(s: f64) -> f64 {
    round_pow2_in_range(s, -498, 498)
}

#[inline]
pub(crate) fn round_pow2_in_range(s: f64, lo: i32, hi: i32) -> f64 {
    debug_assert!((-1022..=1023).contains(&lo) && (lo..=1023).contains(&hi));
    if !s.is_finite() || s <= 0.0 {
        return 1.0;
    }
    const SQRT2_MANT: u64 = 0x0006_a09e_667f_3bcd;
    let bits = s.to_bits();
    let be = ((bits >> 52) & 0x7ff) as i32;
    if be == 0 {
        return f64::from_bits(((lo + 1023) as u64) << 52);
    }
    let mant = bits & 0x000f_ffff_ffff_ffff;
    let exp = (be - 1023 + i32::from(mant >= SQRT2_MANT)).clamp(lo, hi);
    f64::from_bits(((exp + 1023) as u64) << 52)
}

/// Compact `u32` indexed binary min-heap for O(log |Q|) decrease-key in MC64 Dijkstra.
struct IndexedMinHeap {
    rows: Vec<u32>,
    pos: Vec<u32>, // u32::MAX if not currently in heap
}

impl IndexedMinHeap {
    fn new(n: usize) -> Self {
        Self {
            rows: Vec::with_capacity(256),
            pos: vec![u32::MAX; n],
        }
    }

    #[inline]
    fn clear_reset(&mut self) {
        for &r in &self.rows {
            self.pos[r as usize] = u32::MAX;
        }
        self.rows.clear();
    }

    #[inline]
    fn push_or_decrease(&mut self, row: u32, dist: &[f64]) {
        let p = self.pos[row as usize];
        if p == u32::MAX {
            let idx = self.rows.len();
            self.rows.push(row);
            self.pos[row as usize] = idx as u32;
            self.sift_up(idx, dist);
        } else {
            self.sift_up(p as usize, dist);
        }
    }

    #[inline]
    fn pop(&mut self, dist: &[f64]) -> Option<u32> {
        if self.rows.is_empty() {
            return None;
        }
        let top = self.rows[0];
        self.pos[top as usize] = u32::MAX;
        let last = self.rows.pop().unwrap();
        if !self.rows.is_empty() {
            self.rows[0] = last;
            self.pos[last as usize] = 0;
            self.sift_down(0, dist);
        }
        Some(top)
    }

    #[inline]
    fn sift_up(&mut self, mut idx: usize, dist: &[f64]) {
        let r = self.rows[idx];
        let dr = dist[r as usize];
        while idx > 0 {
            let parent = (idx - 1) >> 1;
            let pr = self.rows[parent];
            if dr < dist[pr as usize] {
                self.rows[idx] = pr;
                self.pos[pr as usize] = idx as u32;
                idx = parent;
            } else {
                break;
            }
        }
        self.rows[idx] = r;
        self.pos[r as usize] = idx as u32;
    }

    #[inline]
    fn sift_down(&mut self, mut idx: usize, dist: &[f64]) {
        let len = self.rows.len();
        let r = self.rows[idx];
        let dr = dist[r as usize];
        loop {
            let left = (idx << 1) + 1;
            if left >= len {
                break;
            }
            let right = left + 1;
            let mut best = left;
            let mut best_d = dist[self.rows[left] as usize];
            if right < len {
                let rd = dist[self.rows[right] as usize];
                if rd < best_d {
                    best = right;
                    best_d = rd;
                }
            }
            if best_d < dr {
                let br = self.rows[best];
                self.rows[idx] = br;
                self.pos[br as usize] = idx as u32;
                idx = best;
            } else {
                break;
            }
        }
        self.rows[idx] = r;
        self.pos[r as usize] = idx as u32;
    }
}

/// Arrow-aware Duff-Koster (2001) MC64 maximum-product matching with Duff-Pralet (2005)
/// symmetric dual scaling, operating directly on `D_0 * mat * D_0` (via `s0`) without
/// materializing an intermediate matrix.
///
/// Uses compact `u32` graph indices, fast branchless `ln`, fused dual initialization +
/// greedy matching, Hopcroft-Karp maximum tight-edge matching before Dijkstra, and
/// BFS (`q0` FIFO) shortest augmenting paths with exact Hall-set `dead_row` pruning.
fn scale_mc64_core_scaled(mat: &SymCscMatrix, s0: &[f64]) -> Option<(Vec<f64>, usize, usize)> {
    matching_scale::<false>(&mat.col_ptr, &mat.row_idx, &mat.values, s0, |_, _, _| {})
        .map(|m| (m.scale, m.matched, m.active))
}

struct Matching {
    scale: Vec<f64>,
    matched: usize,
    active: usize,
    mate: Vec<u32>,
}

// Ordinary mode returns a multiplicative scale. Log mode keeps the
// unrounded binary duals, including coefficients below SCALE_MIN_NORM.
fn matching_scale<const LOG: bool>(
    col_ptr: &[usize],
    row_idx: &[usize],
    values: &[f64],
    s0: &[f64],
    mut observe: impl FnMut(usize, usize, f64),
) -> Option<Matching> {
    let n = col_ptr.len() - 1;
    let initial = |i: usize| if LOG { 1. } else { s0[i] };
    let cutoff = if LOG { 0. } else { SCALE_MIN_NORM };
    let log = |x: f64| if LOG { x.log2() } else { fast_ln(x) };
    if n == 0 {
        return Some(Matching {
            scale: Vec::new(),
            matched: 0,
            active: 0,
            mate: Vec::new(),
        });
    }
    if n >= u32::MAX as usize || values.len().saturating_mul(2) >= u32::MAX as usize {
        return None;
    }

    let mut counts = vec![0u32; n];
    let mut col_max = vec![0.0f64; n];
    for j in 0..n {
        let mut k = col_ptr[j];
        let end = col_ptr[j + 1];
        let sj = initial(j);
        let mut c_cnt = counts[j];
        let mut c_max = col_max[j];
        if k < end && row_idx[k] == j {
            let a = (values[k].abs() * sj) * sj;
            if a > cutoff && a.is_finite() {
                c_cnt += 1;
                c_max = fmax_fast(c_max, a);
            }
            k += 1;
        }
        for idx in k..end {
            let i = row_idx[idx];
            let a = (values[idx].abs() * sj) * initial(i);
            if a > cutoff && a.is_finite() {
                c_cnt += 1;
                counts[i] += 1;
                c_max = fmax_fast(c_max, a);
                let cm_i = col_max[i];
                col_max[i] = fmax_fast(cm_i, a);
            }
        }
        counts[j] = c_cnt;
        col_max[j] = c_max;
    }

    let mut f_ptr = vec![0u32; n + 1];
    let mut acc = 0u32;
    let mut max_deg = 0usize;
    for j in 0..n {
        f_ptr[j] = acc;
        let deg = counts[j] as usize;
        if deg > max_deg {
            max_deg = deg;
        }
        acc += counts[j];
    }
    f_ptr[n] = acc;
    let total_nnz = acc as usize;
    if total_nnz == 0 {
        if LOG {
            return None;
        }
        return Some(Matching {
            scale: vec![1.; n],
            matched: 0,
            active: 0,
            mate: Vec::new(),
        });
    }

    let mut log_col_max = vec![0.0f64; n];
    let mut n_active = 0usize;
    for j in 0..n {
        if col_max[j] > cutoff {
            log_col_max[j] = log(col_max[j]);
            n_active += 1;
        }
    }

    if LOG && n_active != n {
        return None;
    }

    // Build full symmetric CSC (u32 rows, f64 log-weights) and simultaneously compute
    // initial row duals u[i] = min_j w(i, j).
    let mut f_row = vec![0u32; total_nnz];
    let mut f_w = vec![0.0f64; total_nnz];
    let mut cursor = f_ptr[..n].to_vec();
    let mut u = vec![f64::INFINITY; n];

    for j in 0..n {
        let mut k = col_ptr[j];
        let end = col_ptr[j + 1];
        let sj = initial(j);
        let lcm_j = log_col_max[j];
        let mut cj = cursor[j] as usize;
        if k < end && row_idx[k] == j {
            let a = (values[k].abs() * sj) * sj;
            if a > cutoff && a.is_finite() {
                let la = log(a);
                observe(j, j, la);
                let w = fmax_fast(lcm_j - la, 0.0);
                f_row[cj] = j as u32;
                f_w[cj] = w;
                cj += 1;
                if w < u[j] {
                    u[j] = w;
                }
            }
            k += 1;
        }
        for idx in k..end {
            let i = row_idx[idx];
            let a = (values[idx].abs() * sj) * initial(i);
            if a > cutoff && a.is_finite() {
                let la = log(a);
                observe(i, j, la);
                let wj = fmax_fast(lcm_j - la, 0.0);
                f_row[cj] = i as u32;
                f_w[cj] = wj;
                cj += 1;
                if wj < u[i] {
                    u[i] = wj;
                }

                let wi = fmax_fast(log_col_max[i] - la, 0.0);
                let ci = cursor[i] as usize;
                f_row[ci] = j as u32;
                f_w[ci] = wi;
                cursor[i] = (ci + 1) as u32;
                if wi < u[j] {
                    u[j] = wi;
                }
            }
        }
        cursor[j] = cj as u32;
    }

    for ui in &mut u {
        if !ui.is_finite() {
            *ui = 0.0;
        }
    }

    // Arrow-row sparse-first column ordering guard.
    const TIGHT_EPS: f64 = 1e-12;
    let mut row_match = vec![u32::MAX; n];
    let mut col_match = vec![u32::MAX; n];
    let avg_deg = total_nnz / n.max(1);
    let is_arrow = max_deg > 64 && max_deg > 16 * avg_deg.max(1);
    let mut col_order: Vec<u32> = (0..n as u32).collect();
    if is_arrow {
        col_order.sort_unstable_by_key(|&j| {
            let ju = j as usize;
            f_ptr[ju + 1] - f_ptr[ju]
        });
    }

    // Fused column dual v[j] = min_i (w(i, j) - u[i]) + Pass 1 greedy tight-edge matching.
    let mut v = vec![0.0f64; n];
    let mut matched = 0usize;
    for &j_u32 in &col_order {
        let j = j_u32 as usize;
        let start = f_ptr[j] as usize;
        let end = f_ptr[j + 1] as usize;
        if start == end {
            continue;
        }
        let mut min_rc = f64::INFINITY;
        let mut best_free_row = u32::MAX;
        for idx in start..end {
            let i_u32 = f_row[idx];
            let rc = f_w[idx] - u[i_u32 as usize];
            if rc < min_rc - TIGHT_EPS {
                min_rc = rc;
                best_free_row = if row_match[i_u32 as usize] == u32::MAX {
                    i_u32
                } else {
                    u32::MAX
                };
            } else if rc <= min_rc + TIGHT_EPS {
                if rc < min_rc {
                    min_rc = rc;
                }
                if best_free_row == u32::MAX && row_match[i_u32 as usize] == u32::MAX {
                    best_free_row = i_u32;
                }
            }
        }
        v[j] = if min_rc.is_finite() {
            fmax_fast(min_rc, 0.0)
        } else {
            0.0
        };
        if best_free_row != u32::MAX {
            row_match[best_free_row as usize] = j_u32;
            col_match[j] = best_free_row;
            matched += 1;
        }
    }

    // Hopcroft-Karp maximum matching on the tight-edge subgraph (`rc <= TIGHT_EPS`).
    // Matches all zero-slack-augmentable columns in O(|E_tight| * sqrt(n)) with zero dual edits.
    if matched < n_active {
        let mut t_ptr = vec![0usize; n + 1];
        let mut t_row = Vec::<u32>::with_capacity(n.saturating_mul(2));
        for j in 0..n {
            t_ptr[j] = t_row.len();
            let vj = v[j];
            let start = f_ptr[j] as usize;
            let end = f_ptr[j + 1] as usize;
            for idx in start..end {
                let i_u32 = f_row[idx];
                if (f_w[idx] - u[i_u32 as usize] - vj) <= TIGHT_EPS {
                    t_row.push(i_u32);
                }
            }
        }
        t_ptr[n] = t_row.len();

        matched += crate::symbolic::structural::augment(
            &t_ptr,
            &t_row,
            col_order.iter().copied(),
            &mut col_match,
            &mut row_match,
        )
        .0;
    }

    // Shortest Augmenting Path Dijkstra with zero-slack FIFO queue `q0` (BFS),
    // compact `u32` indexed binary min-heap, exact Hall-set `dead_row` pruning,
    // and edge-scan budget guard.
    if matched < n_active {
        let mut edge_scans = 0u64;
        let max_edge_scans: u64 = (total_nnz as u64)
            .saturating_mul(1500)
            .max(200_000_000)
            .min(1_500_000_000);

        let mut d = vec![f64::INFINITY; n];
        let mut pred_col = vec![u32::MAX; n];
        let mut visited = vec![false; n];
        let mut dead_row = vec![false; n];
        let mut touched = Vec::<u32>::with_capacity(256);
        let mut settled = Vec::<u32>::with_capacity(256);
        let mut q0 = Vec::<u32>::with_capacity(256);
        let mut heap = IndexedMinHeap::new(n);

        // In the full logarithmic assignment an infeasible column
        // terminates the search. No dead-row state survives an auction.
        let mut restarted = false;
        let mut cursor = 0;
        while cursor < col_order.len() {
            if LOG
                && !restarted
                && edge_scans > 4 * total_nnz as u64
                && n - matched >= n.div_ceil(100).max(64)
            {
                matched = balance::auction(
                    &f_ptr,
                    &f_row,
                    &f_w,
                    &col_order,
                    &mut u,
                    &mut v,
                    &mut row_match,
                    &mut col_match,
                );
                restarted = true;
                cursor = 0;
            }
            let j0_u32 = col_order[cursor];
            cursor += 1;
            let j0 = j0_u32 as usize;
            if col_match[j0] != u32::MAX || f_ptr[j0] == f_ptr[j0 + 1] {
                continue;
            }
            if edge_scans > max_edge_scans {
                return None;
            }

            let mut lsp = f64::INFINITY;
            let mut best_row = u32::MAX;
            let mut q0_head = 0usize;

            let vj0 = v[j0];
            let s0_p = f_ptr[j0] as usize;
            let e0_p = f_ptr[j0 + 1] as usize;
            edge_scans += (e0_p - s0_p) as u64;
            for idx in s0_p..e0_p {
                let i_u32 = f_row[idx];
                let i = i_u32 as usize;
                if dead_row[i] {
                    continue;
                }
                let rc = fmax_fast(f_w[idx] - u[i] - vj0, 0.0);
                if rc >= lsp {
                    continue;
                }
                if row_match[i] == u32::MAX {
                    lsp = rc;
                    best_row = i_u32;
                    pred_col[i] = j0_u32;
                    if lsp <= TIGHT_EPS {
                        lsp = 0.0;
                        break;
                    }
                } else if rc < d[i] {
                    if d[i].is_infinite() {
                        touched.push(i_u32);
                    }
                    d[i] = rc;
                    pred_col[i] = j0_u32;
                    if rc <= TIGHT_EPS && heap.pos[i] == u32::MAX {
                        q0.push(i_u32);
                    } else {
                        heap.push_or_decrease(i_u32, &d);
                    }
                }
            }

            if lsp > 0.0 {
                'dijk: loop {
                    let next_i = loop {
                        if q0_head < q0.len() {
                            let i_u32 = q0[q0_head];
                            q0_head += 1;
                            if !visited[i_u32 as usize] {
                                break Some(i_u32);
                            }
                        } else if let Some(i_u32) = heap.pop(&d) {
                            if !visited[i_u32 as usize] {
                                break Some(i_u32);
                            }
                        } else {
                            break None;
                        }
                    };
                    let Some(i_u32) = next_i else { break };
                    let i = i_u32 as usize;
                    let di = d[i];
                    if di >= lsp {
                        break;
                    }
                    visited[i] = true;
                    settled.push(i_u32);

                    let j_u32 = row_match[i];
                    let j = j_u32 as usize;
                    let vj = v[j];
                    let sp = f_ptr[j] as usize;
                    let ep = f_ptr[j + 1] as usize;
                    edge_scans += (ep - sp) as u64;
                    if edge_scans > max_edge_scans {
                        return None;
                    }
                    for idx in sp..ep {
                        let i2_u32 = f_row[idx];
                        let i2 = i2_u32 as usize;
                        if visited[i2] || dead_row[i2] {
                            continue;
                        }
                        let rc = fmax_fast(f_w[idx] - u[i2] - vj, 0.0);
                        let nd = di + rc;
                        if nd >= lsp {
                            continue;
                        }
                        if row_match[i2] == u32::MAX {
                            lsp = nd;
                            best_row = i2_u32;
                            pred_col[i2] = j_u32;
                            if rc <= TIGHT_EPS {
                                break 'dijk;
                            }
                        } else if nd < d[i2] {
                            if d[i2].is_infinite() {
                                touched.push(i2_u32);
                            }
                            d[i2] = nd;
                            pred_col[i2] = j_u32;
                            if rc <= TIGHT_EPS && heap.pos[i2] == u32::MAX {
                                q0.push(i2_u32);
                            } else {
                                heap.push_or_decrease(i2_u32, &d);
                            }
                        }
                    }
                }
            }

            if best_row != u32::MAX {
                for &i_u32 in &settled {
                    let i = i_u32 as usize;
                    let delta = lsp - d[i];
                    if delta > 0.0 {
                        u[i] -= delta;
                        let jc = row_match[i] as usize;
                        v[jc] += delta;
                    }
                }
                v[j0] += lsp;

                let mut cur_row = best_row;
                loop {
                    let jc = pred_col[cur_row as usize];
                    let prev_row = col_match[jc as usize];
                    row_match[cur_row as usize] = jc;
                    col_match[jc as usize] = cur_row;
                    if jc == j0_u32 {
                        break;
                    }
                    cur_row = prev_row;
                }
                matched += 1;
            } else if LOG {
                return None;
            } else {
                for &i_u32 in &settled {
                    dead_row[i_u32 as usize] = true;
                }
            }

            q0.clear();
            heap.clear_reset();
            for &i_u32 in &touched {
                let i = i_u32 as usize;
                d[i] = f64::INFINITY;
                visited[i] = false;
            }
            touched.clear();
            settled.clear();
        }
    }

    if LOG {
        if matched != n {
            return None;
        }
        for i in 0..n {
            u[i] = 0.5 * (u[i] + v[i] - log_col_max[i]);
        }
        return Some(Matching {
            scale: u,
            matched,
            active: n_active,
            mate: row_match,
        });
    }

    let matched_count = matched;

    let mut scale = vec![1.0f64; n];
    let mut matched_both = vec![false; n];
    for i in 0..n {
        if col_max[i] > SCALE_MIN_NORM && row_match[i] != u32::MAX && col_match[i] != u32::MAX {
            let u_out = u[i];
            let v_out = v[i] - log_col_max[i];
            let ls = 0.5 * (u_out + v_out);
            if ls.is_finite() {
                scale[i] = ls.clamp(-SCALE_MAX_LOG, SCALE_MAX_LOG).exp();
                matched_both[i] = true;
            }
        }
    }

    if matched_count < n {
        for i in 0..n {
            if col_max[i] > SCALE_MIN_NORM && !matched_both[i] {
                let mut rmax = 0.0f64;
                let sp = f_ptr[i] as usize;
                let ep = f_ptr[i + 1] as usize;
                for idx in sp..ep {
                    let j = f_row[idx] as usize;
                    let a = (log_col_max[i] - f_w[idx]).exp();
                    let val = a * scale[j];
                    rmax = fmax_fast(rmax, val);
                }
                if rmax > SCALE_MIN_NORM && rmax.is_finite() {
                    scale[i] = (1.0 / rmax).clamp(SCALE_MIN_VAL, SCALE_MAX_VAL);
                }
            }
        }
    }

    Some(Matching {
        scale,
        matched: matched_count,
        active: n_active,
        mate: row_match,
    })
}

#[inline(always)]
fn sort_u64_small(s: &mut [u64]) {
    let len = s.len();
    if len <= 1 {
        return;
    }
    if len == 2 {
        if s[0] > s[1] {
            s.swap(0, 1);
        }
        return;
    }
    if len <= 24 {
        for i in 1..len {
            let key = s[i];
            let mut j = i;
            while j > 0 && s[j - 1] > key {
                s[j] = s[j - 1];
                j -= 1;
            }
            s[j] = key;
        }
        return;
    }
    s.sort_unstable();
}

/// O(n + nnz) double-transpose counting-sort `permute_lower` (zero comparison sorting).
/// Emits strictly ascending `p_row` per column because `p_row` is scanned `0..n`.
fn permute_lower_counting_sort(
    mat: &SymCscMatrix,
    inv_perm_u32: &[u32],
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let n = mat.n;
    let nnz = mat.values.len();
    let col_ptr = &mat.col_ptr;
    let row_idx = &mat.row_idx;

    let mut row_cnt = vec![0u32; n];
    let mut col_cnt = vec![0u32; n];
    for old_j in 0..n {
        let nj = inv_perm_u32[old_j];
        for &old_i in &row_idx[col_ptr[old_j]..col_ptr[old_j + 1]] {
            let ni = inv_perm_u32[old_i];
            let (p_col, p_row) = if ni >= nj { (nj, ni) } else { (ni, nj) };
            row_cnt[p_row as usize] += 1;
            col_cnt[p_col as usize] += 1;
        }
    }

    let mut row_ptr = vec![0u32; n + 1];
    let mut p_col_ptr = vec![0usize; n + 1];
    let mut col_cur = vec![0u32; n];
    let mut r_acc = 0u32;
    let mut c_acc = 0usize;
    for j in 0..n {
        row_ptr[j] = r_acc;
        r_acc += row_cnt[j];
        p_col_ptr[j] = c_acc;
        col_cur[j] = c_acc as u32;
        c_acc += col_cnt[j] as usize;
    }
    row_ptr[n] = r_acc;
    p_col_ptr[n] = c_acc;

    let mut row_cur = row_ptr[..n].to_vec();
    let mut row_buckets = vec![0u64; nnz];
    for old_j in 0..n {
        let nj = inv_perm_u32[old_j];
        for idx in col_ptr[old_j]..col_ptr[old_j + 1] {
            let ni = inv_perm_u32[row_idx[idx]];
            let (p_col, p_row) = if ni >= nj { (nj, ni) } else { (ni, nj) };
            let dst = row_cur[p_row as usize] as usize;
            row_cur[p_row as usize] = (dst + 1) as u32;
            row_buckets[dst] = ((p_col as u64) << 32) | (idx as u64);
        }
    }

    let mut p_row_idx = vec![0usize; nnz];
    let mut val_map = vec![0usize; nnz];
    for p_row in 0..n {
        let start = row_ptr[p_row] as usize;
        let end = row_ptr[p_row + 1] as usize;
        for &packed in &row_buckets[start..end] {
            let p_col = (packed >> 32) as usize;
            let orig_idx = (packed as u32) as usize;
            let dst = col_cur[p_col] as usize;
            col_cur[p_col] = (dst + 1) as u32;
            p_row_idx[dst] = p_row;
            val_map[dst] = orig_idx;
        }
    }

    (p_col_ptr, p_row_idx, val_map)
}

/// Compact `u32`/`u64` single-pass scatter + fast inline small-column sort `permute_lower`.
fn permute_lower_packed_u64(
    mat: &SymCscMatrix,
    inv_perm_u32: &[u32],
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    let n = mat.n;
    let nnz = mat.values.len();
    let col_ptr = &mat.col_ptr;
    let row_idx = &mat.row_idx;

    let mut counts = vec![0u32; n];
    for old_j in 0..n {
        let nj = inv_perm_u32[old_j];
        for &old_i in &row_idx[col_ptr[old_j]..col_ptr[old_j + 1]] {
            let ni = inv_perm_u32[old_i];
            counts[ni.min(nj) as usize] += 1;
        }
    }

    let mut p_col_ptr = vec![0usize; n + 1];
    let mut cursor = vec![0u32; n];
    let mut acc = 0usize;
    for j in 0..n {
        p_col_ptr[j] = acc;
        cursor[j] = acc as u32;
        acc += counts[j] as usize;
    }
    p_col_ptr[n] = acc;

    let mut packed = vec![0u64; nnz];
    for old_j in 0..n {
        let nj = inv_perm_u32[old_j];
        for idx in col_ptr[old_j]..col_ptr[old_j + 1] {
            let ni = inv_perm_u32[row_idx[idx]];
            let (p_row, p_col) = if ni >= nj { (ni, nj) } else { (nj, ni) };
            let dst = cursor[p_col as usize] as usize;
            cursor[p_col as usize] = (dst + 1) as u32;
            packed[dst] = ((p_row as u64) << 32) | (idx as u64);
        }
    }

    let mut p_row_idx = Vec::with_capacity(nnz);
    let mut val_map = Vec::with_capacity(nnz);
    for j in 0..n {
        let slice = &mut packed[p_col_ptr[j]..p_col_ptr[j + 1]];
        sort_u64_small(slice);
        for &v in slice.iter() {
            p_row_idx.push((v >> 32) as usize);
            val_map.push((v as u32) as usize);
        }
    }

    (p_col_ptr, p_row_idx, val_map)
}

#[inline]
fn strip_utf8_bom(bytes: &[u8]) -> &[u8] {
    if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
        &bytes[3..]
    } else {
        bytes
    }
}

#[inline]
fn trim_ascii_start(mut bytes: &[u8]) -> &[u8] {
    while let Some(&b) = bytes.first() {
        if b.is_ascii_whitespace() {
            bytes = &bytes[1..];
        } else {
            break;
        }
    }
    bytes
}

#[inline]
fn next_token<'a>(slice: &mut &'a [u8]) -> Option<&'a [u8]> {
    let s = trim_ascii_start(slice);
    if s.is_empty() {
        *slice = s;
        return None;
    }
    let mut i = 0;
    while i < s.len() && !s[i].is_ascii_whitespace() {
        i += 1;
    }
    let tok = &s[..i];
    *slice = &s[i..];
    Some(tok)
}

#[inline]
fn parse_usize_bytes(bytes: &[u8]) -> Option<usize> {
    if bytes.is_empty() {
        return None;
    }
    let mut acc = 0usize;
    for &b in bytes {
        if !b.is_ascii_digit() {
            return None;
        }
        acc = acc.checked_mul(10)?.checked_add((b - b'0') as usize)?;
    }
    Some(acc)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn dense_from_sym(mat: &SymCscMatrix) -> Vec<Vec<f64>> {
        let mut dense = vec![vec![0.0; mat.n]; mat.n];
        for j in 0..mat.n {
            for k in mat.col_ptr[j]..mat.col_ptr[j + 1] {
                let i = mat.row_idx[k];
                let v = mat.values[k];
                dense[i][j] = v;
                dense[j][i] = v;
            }
        }
        dense
    }

    #[test]
    fn test_from_triplets_folding_duplicates_and_sorting() {
        // 4x4 symmetric matrix with upper entries, duplicates, unsorted order, and explicit zero.
        let rows = vec![0, 2, 0, 1, 3, 2, 3];
        let cols = vec![2, 0, 0, 3, 1, 2, 3];
        let vals = vec![1.5, 2.5, 4.0, -1.0, -2.0, 0.0, 5.0];

        let m = SymCscMatrix::from_triplets(4, &rows, &cols, &vals).unwrap();
        assert_eq!(m.n, 4);
        assert_eq!(m.col_ptr, vec![0, 2, 3, 4, 5]);
        assert_eq!(m.row_idx, vec![0, 2, 3, 2, 3]);
        assert_eq!(m.values, vec![4.0, 4.0, -3.0, 0.0, 5.0]);
        assert_eq!(m.nnz_lower(), 5);
    }

    #[test]
    fn test_from_triplets_validation_errors() {
        assert!(matches!(
            SymCscMatrix::from_triplets(3, &[0, 1], &[0], &[1.0, 2.0]),
            Err(SolverError::InvalidDimensions(_))
        ));
        assert!(matches!(
            SymCscMatrix::from_triplets(3, &[3], &[0], &[1.0]),
            Err(SolverError::InvalidDimensions(_))
        ));
        assert!(matches!(
            SymCscMatrix::from_triplets(3, &[0], &[0], &[f64::NAN]),
            Err(SolverError::NonFiniteInput(_))
        ));
        assert!(matches!(
            SymCscMatrix::from_triplets(3, &[0], &[0], &[f64::INFINITY]),
            Err(SolverError::NonFiniteInput(_))
        ));
        assert!(matches!(
            SymCscMatrix::from_triplets(2, &[1, 1], &[0, 0], &[f64::MAX, f64::MAX]),
            Err(SolverError::NonFiniteInput(_))
        ));
        // Empty 0x0 matrix is valid.
        let empty = SymCscMatrix::from_triplets(0, &[], &[], &[]).unwrap();
        assert_eq!(empty.n, 0);
        assert_eq!(empty.col_ptr, vec![0]);
        assert_eq!(empty.nnz_lower(), 0);
    }

    #[test]
    fn test_from_lower_csc_validation() {
        let ok = SymCscMatrix::from_lower_csc(
            3,
            vec![0, 2, 3, 4],
            vec![0, 2, 1, 2],
            vec![1.0, -2.0, 3.0, 4.0],
        )
        .unwrap();
        assert_eq!(ok.nnz_lower(), 4);

        // Wrong col_ptr len
        assert!(matches!(
            SymCscMatrix::from_lower_csc(3, vec![0, 1], vec![0], vec![1.0]),
            Err(SolverError::InvalidDimensions(_))
        ));
        // Non-zero start
        assert!(matches!(
            SymCscMatrix::from_lower_csc(2, vec![1, 1, 1], vec![0], vec![1.0]),
            Err(SolverError::InvalidMatrix(_))
        ));
        // Non-monotonic col_ptr
        assert!(matches!(
            SymCscMatrix::from_lower_csc(2, vec![0, 2, 1], vec![0], vec![1.0]),
            Err(SolverError::InvalidMatrix(_))
        ));
        // Upper triangle entry (r < c)
        assert!(matches!(
            SymCscMatrix::from_lower_csc(2, vec![0, 1, 2], vec![0, 0], vec![1.0, 2.0]),
            Err(SolverError::InvalidMatrix(_))
        ));
        // Unsorted / duplicate rows
        assert!(matches!(
            SymCscMatrix::from_lower_csc(3, vec![0, 2, 2, 2], vec![2, 1], vec![1.0, 2.0]),
            Err(SolverError::InvalidMatrix(_))
        ));
        assert!(matches!(
            SymCscMatrix::from_lower_csc(3, vec![0, 2, 2, 2], vec![1, 1], vec![1.0, 2.0]),
            Err(SolverError::InvalidMatrix(_))
        ));
        // Non-finite value
        assert!(matches!(
            SymCscMatrix::from_lower_csc(1, vec![0, 1], vec![0], vec![f64::NEG_INFINITY]),
            Err(SolverError::NonFiniteInput(_))
        ));
    }

    #[test]
    fn test_spmv_and_norms() {
        // A = [ 2  -1   0   3 ]
        //     [-1   4   5   0 ]
        //     [ 0   5  -6   2 ]
        //     [ 3   0   2   1 ]
        let m = SymCscMatrix::from_triplets(
            4,
            &[0, 1, 3, 1, 2, 2, 3, 3],
            &[0, 0, 0, 1, 1, 2, 2, 3],
            &[2.0, -1.0, 3.0, 4.0, 5.0, -6.0, 2.0, 1.0],
        )
        .unwrap();

        let x = [1.0, -2.0, 3.0, 0.5];
        let mut y = [99.0; 4];
        m.spmv(&x, &mut y);

        let dense = dense_from_sym(&m);
        for i in 0..4 {
            let expected: f64 = (0..4).map(|j| dense[i][j] * x[j]).sum();
            assert!(
                (y[i] - expected).abs() < 1e-14,
                "row {i}: {} vs {expected}",
                y[i]
            );
        }

        // Row sums of |A|: [6, 10, 13, 6] => inf_norm = 13
        assert!((m.inf_norm() - 13.0).abs() < 1e-14);

        // Frobenius norm: sqrt(diag^2 + 2*off^2)
        // diag^2 = 4 + 16 + 36 + 1 = 57
        // off^2  = 1 + 9 + 25 + 4 = 39 => 2*39 = 78 => sum = 135
        assert!((m.frobenius_norm() - 135.0f64.sqrt()).abs() < 1e-13);

        // Overflow-safe Frobenius norm on huge entries
        let huge = SymCscMatrix::from_lower_csc(
            2,
            vec![0, 2, 3],
            vec![0, 1, 1],
            vec![3e200, 2e200, 4e200],
        )
        .unwrap();
        let expected_huge = (9.0 + 2.0 * 4.0 + 16.0f64).sqrt() * 1e200;
        assert!((huge.frobenius_norm() - expected_huge).abs() / expected_huge < 1e-14);
    }

    #[test]
    fn test_expand_full_pattern() {
        // Edges: (1,0), (3,0), (2,1), (3,2) plus diagonals
        let m = SymCscMatrix::from_triplets(
            4,
            &[0, 1, 3, 1, 2, 2, 3, 3],
            &[0, 0, 0, 1, 1, 2, 2, 3],
            &[1.0; 8],
        )
        .unwrap();
        let (ptr, idx) = m.expand_full_pattern();
        assert_eq!(ptr, vec![0, 2, 4, 6, 8]);
        assert_eq!(&idx[ptr[0]..ptr[1]], &[1, 3]);
        assert_eq!(&idx[ptr[1]..ptr[2]], &[0, 2]);
        assert_eq!(&idx[ptr[2]..ptr[3]], &[1, 3]);
        assert_eq!(&idx[ptr[3]..ptr[4]], &[0, 2]);
    }

    #[test]
    fn cached_scale_checks_for_a_matching_in_scaled_units() {
        let mut a = SymCscMatrix::from_triplets(3, &[0, 2, 1, 2], &[0, 0, 1, 1], &[1., 1., 2., 1.])
            .unwrap();
        let mut rows = Vec::new();
        let mut coverage = balance::Coverage::default();
        let mut scale = vec![1.; 3];
        for (span, offset) in [(300, 2), (26, 0), (300, 0)] {
            let d = [offset - span, offset - span, offset + span].map(|p| 2_f64.powi(p));
            a.values
                .copy_from_slice(&[d[0] * d[0], d[0] * d[2], 2. * d[1] * d[1], d[1] * d[2]]);
            scale.fill(1.);
            assert!(!a.verify_or_polish_cached_scale(&mut scale, &mut rows, &mut coverage));
            scale = a.compute_equilibrate_scale_impl(10, 1e-2, None);
            let fresh = scale.clone();
            assert!(a.verify_or_polish_cached_scale(&mut scale, &mut rows, &mut coverage));
            assert_eq!(scale, fresh);
        }
    }

    #[test]
    fn refactors_revalidate_the_previous_matching_when_row_maxima_are_unchanged() {
        let t = 2_f64.powi(-70);
        let mut a =
            SymCscMatrix::from_triplets(3, &[0, 2, 1, 2], &[0, 0, 1, 1], &[1., 1., t, 1.]).unwrap();
        let mut rows = Vec::new();
        let mut coverage = balance::Coverage::default();
        for (x, y, valid) in [
            (1., t, true),
            (0.5, t, true),
            (t, 1., true),
            (t, 0., false),
            (t, t, false),
            (1., t, true),
        ] {
            a.values[0] = x;
            a.values[2] = y;
            let mut scale = [1.; 3];
            assert_eq!(
                a.verify_or_polish_cached_scale(&mut scale, &mut rows, &mut coverage),
                valid
            );
            assert_eq!(rows, [1.; 3]);
        }
    }

    #[test]
    fn cached_kkt_scaling_is_checked_after_each_polish() {
        let mut a =
            SymCscMatrix::from_triplets(4, &[0, 2, 1, 2], &[0, 0, 1, 1], &[64., 8., -16., 4.])
                .unwrap();
        let mut scale = vec![1.; 4];
        let mut rows = Vec::new();
        let mut coverage = balance::Coverage::default();
        assert!(a.verify_or_polish_cached_scale(&mut scale, &mut rows, &mut coverage));
        assert_eq!(scale[3], 1.);
        let mut actual = [0.0_f64; 4];
        for j in 0..4 {
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                let v = (a.values[p] * scale[i] * scale[j]).abs();
                actual[i] = actual[i].max(v);
                actual[j] = actual[j].max(v);
            }
        }
        assert_eq!(actual[..], rows[..]);
        assert!(actual[..3].iter().all(|v| (0.25..=4.).contains(v)));
        a.values[0] = 1e55;
        assert!(!a.verify_or_polish_cached_scale(&mut scale, &mut rows, &mut coverage));
        a.values[0] = f64::from_bits(1);
        assert!(!a.verify_or_polish_cached_scale(&mut scale, &mut rows, &mut coverage));
    }

    #[test]
    fn test_ruiz_equilibrate_kkt_and_zero_row() {
        // Ill-conditioned 4x4 matrix: 3x3 saddle-point block + 1 completely zero row/col.
        // [ 1e6   0     1e-3  0 ]
        // [ 0    -1e-4  1e2   0 ]
        // [ 1e-3  1e2   0     0 ]
        // [ 0     0     0     0 ]
        let m =
            SymCscMatrix::from_triplets(4, &[0, 2, 1, 2], &[0, 0, 1, 1], &[1e6, 1e-3, -1e-4, 1e2])
                .unwrap();

        let (scale, eq) = m.ruiz_equilibrate(50, 1e-10);
        assert_eq!(scale.len(), 4);
        for &s in &scale {
            assert!(s.is_finite() && s > 0.0, "invalid scale {s}");
        }
        // Zero row keeps scale = 1.0 and stays finite.
        assert_eq!(scale[3], 1.0);

        // Verify eq == D * A * D exactly.
        let a_dense = dense_from_sym(&m);
        let b_dense = dense_from_sym(&eq);
        for i in 0..4 {
            for j in 0..4 {
                let expected = scale[i] * a_dense[i][j] * scale[j];
                assert!(
                    (b_dense[i][j] - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                    "({i},{j}): {} vs {expected}",
                    b_dense[i][j]
                );
            }
        }

        // Nonzero rows should have l_inf norm close to 1.0.
        for i in 0..3 {
            let rinf = b_dense[i].iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            assert!((rinf - 1.0).abs() < 1e-9, "row {i} inf norm = {rinf}");
        }
        assert_eq!(b_dense[3], vec![0.0; 4]);
    }

    #[test]
    fn test_permute_lower_matches_p_a_pt() {
        // 5x5 symmetric indefinite matrix
        let m = SymCscMatrix::from_triplets(
            5,
            &[0, 1, 3, 4, 1, 2, 4, 2, 3, 3, 4],
            &[0, 0, 0, 0, 1, 1, 1, 2, 2, 3, 4],
            &[2.0, -1.5, 4.0, 0.5, -3.0, 2.5, -0.25, 1.0, 3.5, -5.0, 6.0],
        )
        .unwrap();

        let perm = vec![3, 0, 4, 1, 2]; // perm[new] = old
        let mut inv_perm = vec![0usize; 5];
        for (new_i, &old_i) in perm.iter().enumerate() {
            inv_perm[old_i] = new_i;
        }

        let (p_ptr, p_row, val_map) = m.permute_lower(&perm, &inv_perm);
        let p_vals: Vec<f64> = val_map.iter().map(|&k| m.values[k]).collect();
        let pm = SymCscMatrix::from_lower_csc(m.n, p_ptr, p_row, p_vals).unwrap();

        // Check P * (A * x) == (P * A * P^T) * (P * x)
        let x = [1.2, -0.7, 3.1, -2.4, 0.9];
        let mut ax = [0.0; 5];
        m.spmv(&x, &mut ax);

        let px: Vec<f64> = perm.iter().map(|&old| x[old]).collect();
        let mut pap_px = [0.0; 5];
        pm.spmv(&px, &mut pap_px);

        for new_i in 0..5 {
            let expected = ax[perm[new_i]];
            assert!(
                (pap_px[new_i] - expected).abs() < 1e-13,
                "new row {new_i}: {} vs {expected}",
                pap_px[new_i]
            );
        }
    }

    #[test]
    fn test_mtx_reader_symmetric_general_and_pattern() {
        let mtx_sym = "\
%%MatrixMarket matrix coordinate real symmetric
% A comment line

3 3 4
1 1 2.5
2 1 -1.0
3 2 3.0
3 3 -4.0
";
        let ms = SymCscMatrix::from_mtx_reader(Cursor::new(mtx_sym.as_bytes())).unwrap();
        assert_eq!(ms.n, 3);
        assert_eq!(ms.col_ptr, vec![0, 2, 3, 4]);
        assert_eq!(ms.row_idx, vec![0, 1, 2, 2]);
        assert_eq!(ms.values, vec![2.5, -1.0, 3.0, -4.0]);

        // General header storing full symmetric matrix (both triangles present):
        // must NOT double off-diagonals!
        let mtx_gen_sym = "\
%%MatrixMarket matrix coordinate real general
% Full symmetric stored as general
3 3 6
1 1 2.5
2 1 -1.0
1 2 -1.0
3 2 3.0
2 3 3.0
3 3 -4.0
";
        let mg = SymCscMatrix::from_mtx_reader(Cursor::new(mtx_gen_sym.as_bytes())).unwrap();
        assert_eq!(mg.col_ptr, ms.col_ptr);
        assert_eq!(mg.row_idx, ms.row_idx);
        assert_eq!(mg.values, ms.values);

        // General header with unsymmetric entries -> symmetrized via 0.5 * (A + A^T).
        let mtx_gen_unsym = "\
%%MatrixMarket matrix coordinate real general
2 2 4
1 1 5.0
2 1 2.0
1 2 6.0
2 2 7.0
";
        let mu = SymCscMatrix::from_mtx_reader(Cursor::new(mtx_gen_unsym.as_bytes())).unwrap();
        assert_eq!(mu.row_idx, vec![0, 1, 1]);
        assert_eq!(mu.values, vec![5.0, 4.0, 7.0]);

        // Pattern symmetric header.
        let mtx_pat = "\
%%MatrixMarket matrix coordinate pattern symmetric
3 3 3
1 1
3 1
2 2
";
        let mp = SymCscMatrix::from_mtx_reader(Cursor::new(mtx_pat.as_bytes())).unwrap();
        assert_eq!(mp.row_idx, vec![0, 2, 1]);
        assert_eq!(mp.values, vec![1.0, 1.0, 1.0]);
    }

    #[test]
    fn test_mtx_file_roundtrip_and_crlf() {
        let mut path = std::env::temp_dir();
        path.push(format!("native_hsl_matrix_test_{}.mtx", std::process::id()));
        let content = "%%MatrixMarket matrix coordinate real symmetric\r\n% CRLF test\r\n\r\n2 2 3\r\n1 1 10.0\r\n2 1 -2.5\r\n2 2 4.0\r\n";
        std::fs::write(&path, content).unwrap();

        let m = SymCscMatrix::from_mtx_file(&path).unwrap();
        let _ = std::fs::remove_file(&path);

        assert_eq!(m.n, 2);
        assert_eq!(m.col_ptr, vec![0, 2, 3]);
        assert_eq!(m.row_idx, vec![0, 1, 1]);
        assert_eq!(m.values, vec![10.0, -2.5, 4.0]);
    }

    #[test]
    fn test_solver_error_display() {
        let e = SolverError::SingularMatrix { zero_pivots: 2 };
        assert_eq!(e.to_string(), "singular matrix (2 zero pivot(s))");
        let io_err: SolverError = std::io::Error::other("disk full").into();
        assert!(matches!(io_err, SolverError::IoError(_)));
        let pm = SolverError::PatternMismatch("hash differs".into());
        assert_eq!(pm.to_string(), "sparsity pattern mismatch: hash differs");
        let oom = SolverError::OutOfMemory("front alloc".into());
        assert_eq!(oom.to_string(), "out of memory: front alloc");
    }

    #[test]
    fn test_inf_norm_with_buf_and_pattern_hash() {
        let m1 = SymCscMatrix::from_triplets(
            4,
            &[0, 1, 3, 1, 2, 2, 3, 3],
            &[0, 0, 0, 1, 1, 2, 2, 3],
            &[2.0, -1.0, 3.0, 4.0, 5.0, -6.0, 2.0, 1.0],
        )
        .unwrap();
        let m2 = SymCscMatrix::from_triplets(
            4,
            &[0, 1, 3, 1, 2, 2, 3, 3],
            &[0, 0, 0, 1, 1, 2, 2, 3],
            &[9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0],
        )
        .unwrap();
        let m3 = SymCscMatrix::from_triplets(
            4,
            &[0, 1, 2, 1, 2, 2, 3, 3],
            &[0, 0, 0, 1, 1, 2, 2, 3],
            &[2.0, -1.0, 3.0, 4.0, 5.0, -6.0, 2.0, 1.0],
        )
        .unwrap();

        // Dirty oversized scratch buffer must produce identical result to inf_norm().
        let mut buf = vec![12345.0; 10];
        assert!((m1.inf_norm_with_buf(&mut buf) - m1.inf_norm()).abs() < 1e-14);
        assert_eq!(buf[9], 12345.0);

        let empty = SymCscMatrix::from_triplets(0, &[], &[], &[]).unwrap();
        assert_eq!(empty.inf_norm_with_buf(&mut []), 0.0);

        // Same sparsity pattern, different values => identical pattern_hash.
        assert_eq!(m1.pattern_hash(), m2.pattern_hash());
        // Different sparsity pattern, same n and nnz => distinct pattern_hash.
        assert_ne!(m1.pattern_hash(), m3.pattern_hash());
        assert_ne!(m1.pattern_hash(), empty.pattern_hash());
    }

    #[test]
    fn test_equilibrate_definite_pow2_preserves_neumann_mode() {
        // Pure-Neumann 1D Laplacian scaled by non-uniform diagonal weights:
        // exact zero row sums on 1-vector (A * 1 = 0), definite positive diagonal.
        let n = 16;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        let weights: Vec<f64> = (0..n).map(|i| 10.0f64.powf((i as f64) * 0.4)).collect();
        for i in 0..n {
            let mut diag = 0.0;
            if i > 0 {
                let w = -(weights[i - 1] + weights[i]) * 0.5;
                rows.push(i);
                cols.push(i - 1);
                vals.push(w);
                diag -= w;
            }
            if i + 1 < n {
                let w = -(weights[i] + weights[i + 1]) * 0.5;
                diag -= w;
            }
            rows.push(i);
            cols.push(i);
            vals.push(diag);
        }
        let m = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
        let (scale, eq) = m.equilibrate_auto();

        for &s in &scale {
            assert!(s.is_finite() && s > 0.0);
            // Must be an exact power of two.
            assert_eq!(s.log2().fract(), 0.0, "expected power-of-2 scale, got {s}");
        }

        // Exact zero mantissa rounding: for v = s^{-1}, (B * v)[i] == scale[i] * (A * 1)[i]
        // bit-for-bit because multiplying by exact powers of two alters only IEEE-754 exponents.
        let ones = vec![1.0; n];
        let mut a1 = vec![0.0; n];
        m.spmv(&ones, &mut a1);

        let v: Vec<f64> = scale.iter().map(|&s| 1.0 / s).collect();
        let mut bv = vec![0.0; n];
        eq.spmv(&v, &mut bv);
        for i in 0..n {
            assert_eq!(
                bv[i],
                scale[i] * a1[i],
                "row {i} lost exact power-of-2 bit equivalence: {} vs {}",
                bv[i],
                scale[i] * a1[i]
            );
        }
    }

    #[test]
    fn test_equilibrate_ipm_barrier_tiny_diagonals_no_blowup() {
        // IPOPT-style KKT with tiny inactive barrier diagonals (1e-12, 1e-21) coupled
        // to O(1) constraints and exact 0 dual diagonals.
        // Primal 0..4: diag = [1e10, 1e-12, 1e-21, 1.0]; Dual 4..6: diag = [0, 0]
        let m = SymCscMatrix::from_triplets(
            6,
            &[0, 1, 2, 3, 4, 4, 5, 5],
            &[0, 1, 2, 3, 0, 1, 2, 3],
            &[1e10, 1e-12, 1e-21, 1.0, 1.0, 1.0, 1.0, 1.0],
        )
        .unwrap();

        let (scale, eq) = m.equilibrate_auto();
        for (i, &s) in scale.iter().enumerate() {
            assert!(s.is_finite() && s > 0.0, "bad scale[{i}]={s}");
            // Tiny barrier diagonals 1 and 2 MUST NOT blow up to 1e6 / 1e10!
            assert!(s <= 10.0, "scale[{i}]={s} blew up on tiny barrier diagonal");
        }
        let b = dense_from_sym(&eq);
        for i in 0..6 {
            let rinf = b[i].iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            assert!((rinf - 1.0).abs() < 1e-10, "row {i} inf norm = {rinf}");
        }

        // Also directly test guarded_kkt_ruiz fallback on the same matrix.
        let (g_scale, g_eq) = m.guarded_kkt_ruiz(10, 1e-2);
        for (i, &s) in g_scale.iter().enumerate() {
            assert!(s.is_finite() && s > 0.0);
            assert!(s <= 10.0, "guarded_kkt_ruiz scale[{i}]={s} blew up");
        }
        let gb = dense_from_sym(&g_eq);
        for i in 0..6 {
            let rinf = gb[i].iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            assert!(
                rinf > 0.1 && rinf < 10.0,
                "guarded row {i} inf norm = {rinf}"
            );
        }
    }

    #[test]
    fn test_equilibrate_arrow_kkt_and_heavily_singular_fallback() {
        // Dense-arrow KKT triggering sparse-first guard (max_deg = 128 > 64 && > 16 * avg_deg).
        let np = 128usize;
        let nd = 2usize;
        let n = np + nd;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..np {
            rows.push(i);
            cols.push(i);
            vals.push(if i % 2 == 0 { 1e4 } else { 1e-2 });
            // Arrow row np connects to all primal vars with huge entries
            rows.push(np);
            cols.push(i);
            vals.push(1e5 * ((i % 7) as f64 + 1.0));
            if i % 2 == 0 {
                rows.push(np + 1);
                cols.push(i);
                vals.push(1e-3 * ((i % 5) as f64 + 1.0));
            }
        }
        let m = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
        let (scale, eq) = m.equilibrate_auto();
        assert_eq!(scale.len(), n);
        for &s in &scale {
            assert!(s.is_finite() && s > 0.0);
        }
        // Every entry in equilibrated matrix must satisfy |B_ij| <= 1 + eps.
        for &v in &eq.values {
            assert!(v.abs() <= 1.0 + 1e-10, "arrow MC64 entry exceeded 1: {v}");
        }

        // Heavily structurally singular matrix (n=20, only 2 active rows connected to 18 leaves)
        // triggers clean fallback to guarded_kkt_ruiz without panic or NaN.
        let mut s_rows = Vec::new();
        let mut s_cols = Vec::new();
        let mut s_vals = Vec::new();
        for i in 2..20 {
            s_rows.push(i);
            s_cols.push(0);
            s_vals.push(1.0);
            s_rows.push(i);
            s_cols.push(1);
            s_vals.push(2.0);
        }
        // Tiny barrier diagonal on col 0 to verify guarded fallback never blows up.
        s_rows.push(0);
        s_cols.push(0);
        s_vals.push(1e-18);
        let ms = SymCscMatrix::from_triplets(20, &s_rows, &s_cols, &s_vals).unwrap();
        let (ss, eqs) = ms.equilibrate_auto();
        for (i, &s) in ss.iter().enumerate() {
            assert!(
                s.is_finite() && s > 0.0 && s < 1e4,
                "singular fallback scale[{i}]={s}"
            );
        }
        for &v in &eqs.values {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn test_permute_lower_both_fast_paths_bit_exact() {
        // Test both low-degree (packed u64, nnz < 6*n) and high-degree (counting sort, nnz >= 6*n),
        // including columns with > 24 entries to cover both insertion sort and sort_unstable.
        for &high_deg in &[false, true] {
            let n = 64usize;
            let mut rows = Vec::new();
            let mut cols = Vec::new();
            let mut vals = Vec::new();
            let mut next_v = 1.0f64;
            for j in 0..n {
                rows.push(j);
                cols.push(j);
                vals.push(next_v);
                next_v += 1.0;
                if high_deg {
                    for i in (j + 1)..n {
                        if (i + j) % 3 == 0 || j == 0 {
                            rows.push(i);
                            cols.push(j);
                            vals.push(next_v);
                            next_v += 1.0;
                        }
                    }
                } else if j == 0 {
                    // Single dense column > 24 entries while total nnz < 6*n.
                    for i in 1..40 {
                        rows.push(i);
                        cols.push(0);
                        vals.push(next_v);
                        next_v += 1.0;
                    }
                } else if j + 1 < n {
                    rows.push(j + 1);
                    cols.push(j);
                    vals.push(next_v);
                    next_v += 1.0;
                }
            }
            let m = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
            if high_deg {
                assert!(m.nnz_lower() >= 6 * n);
            } else {
                assert!(m.nnz_lower() < 6 * n);
            }

            // Deterministic pseudo-random permutation: (i * 19 + 7) % n (gcd(19, 64) == 1).
            let perm: Vec<usize> = (0..n).map(|i| (i * 19 + 7) % n).collect();
            let mut inv_perm = vec![0usize; n];
            for (new_i, &old_i) in perm.iter().enumerate() {
                inv_perm[old_i] = new_i;
            }

            let (p_ptr, p_row, val_map) = m.permute_lower(&perm, &inv_perm);
            let inv_u32: Vec<u32> = inv_perm.iter().map(|&x| x as u32).collect();
            let (c_ptr, c_row, c_map) = permute_lower_counting_sort(&m, &inv_u32);
            let (u_ptr, u_row, u_map) = permute_lower_packed_u64(&m, &inv_u32);

            // Both fast paths must be bit-exact identical to each other and to permute_lower.
            assert_eq!(p_ptr, c_ptr);
            assert_eq!(p_row, c_row);
            assert_eq!(val_map, c_map);
            assert_eq!(p_ptr, u_ptr);
            assert_eq!(p_row, u_row);
            assert_eq!(val_map, u_map);

            // Structural validity + algebraic P * A * P^T check.
            let p_vals: Vec<f64> = val_map.iter().map(|&k| m.values[k]).collect();
            let pm = SymCscMatrix::from_lower_csc(n, p_ptr, p_row, p_vals).unwrap();
            let x: Vec<f64> = (0..n).map(|i| ((i as f64) * 0.37).sin()).collect();
            let mut ax = vec![0.0; n];
            m.spmv(&x, &mut ax);
            let px: Vec<f64> = perm.iter().map(|&old| x[old]).collect();
            let mut pap_px = vec![0.0; n];
            pm.spmv(&px, &mut pap_px);
            for new_i in 0..n {
                let expected = ax[perm[new_i]];
                assert!(
                    (pap_px[new_i] - expected).abs() <= 1e-11 * expected.abs().max(1.0),
                    "high_deg={high_deg} row {new_i}: {} vs {expected}",
                    pap_px[new_i]
                );
            }
        }
    }

    #[test]
    fn test_ruiz_equilibrate_values_matches_matrix_and_large_auction() {
        // Large badly-scaled KKT matrix (n = 3000 > 2048) triggering the Hogg-Scott
        // compact symmetric auction tier (Tier 2C).
        let np = 2000usize;
        let nd = 1000usize;
        let n = np + nd;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..np {
            rows.push(i);
            cols.push(i);
            vals.push(if i % 3 == 0 {
                1e8
            } else if i % 3 == 1 {
                -1e-6
            } else {
                1e2
            });
            if i + 1 < np {
                rows.push(i + 1);
                cols.push(i);
                vals.push(1e-1);
            }
        }
        for k in 0..nd {
            let dual = np + k;
            let p0 = 2 * k;
            let p1 = 2 * k + 1;
            rows.push(dual);
            cols.push(p0);
            vals.push(1e4);
            rows.push(dual);
            cols.push(p1);
            vals.push(1e-2);
        }
        let m = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
        let (s_mat, eq_mat) = m.ruiz_equilibrate(10, 1e-2);
        let (s_val, eq_vals) = m.ruiz_equilibrate_values(10, 1e-2);

        assert_eq!(s_mat, s_val);
        assert_eq!(eq_mat.values, eq_vals);
        for &s in &s_val {
            assert!(s.is_finite() && s > 0.0, "invalid scale {s}");
        }
        // Dual feasibility recovery guarantees every scaled entry is bounded by ~1.0.
        for &v in &eq_vals {
            assert!(
                v.is_finite() && v.abs() <= 1.0 + 1e-4,
                "auction entry exceeded 1: {v}"
            );
        }
    }

    #[test]
    fn test_ruiz_equilibrate_values_par_bit_identical() {
        let pool = crate::parallel::dag_pool::DagThreadPool::new(8);

        // Helper to verify bit-exact parity across serial, parallel values, and parallel scale-only.
        let check_parity = |label: &str, m: &SymCscMatrix, max_iters: usize, tol: f64| {
            let (s_ser, v_ser) = m.ruiz_equilibrate_values(max_iters, tol);
            let (s_par, v_par) = m.ruiz_equilibrate_values_par(max_iters, tol, &pool);
            let s_only = m.equilibrate_scale_only_par(max_iters, tol, &pool);
            assert_eq!(s_ser, s_par, "{label}: scale mismatch serial vs par");
            assert_eq!(
                s_ser, s_only,
                "{label}: scale mismatch serial vs scale_only_par"
            );
            assert_eq!(
                v_ser, v_par,
                "{label}: scaled values mismatch serial vs par"
            );
            for &s in &s_par {
                assert!(s.is_finite() && s > 0.0, "{label}: invalid scale {s}");
            }
            for &v in &v_par {
                assert!(v.is_finite(), "{label}: non-finite scaled value {v}");
            }
        };

        // 1. Tier 1A (well-scaled definite, > 48k nnz): unit-scaling Pass-0 skip.
        {
            let n = 12_000usize;
            let mut rows = Vec::with_capacity(n * 5);
            let mut cols = Vec::with_capacity(n * 5);
            let mut vals = Vec::with_capacity(n * 5);
            for j in 0..n {
                rows.push(j);
                cols.push(j);
                vals.push(4.0 + ((j % 7) as f64));
                for d in 1..=4 {
                    if j + d < n {
                        rows.push(j + d);
                        cols.push(j);
                        vals.push(-0.25 / (d as f64));
                    }
                }
            }
            let m = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
            assert!(m.nnz_lower() >= PAR_NNZ_THRESH);
            check_parity("tier1a_unit_skip", &m, 10, 1e-2);
            let s = m.equilibrate_scale_only_par(10, 1e-2, &pool);
            assert!(s.iter().all(|&x| x == 1.0), "expected Pass-0 unit scaling");
        }

        // 2. Tier 1B (graded definite with strong diagonal, > 48k nnz): 1-pass pow2 Ruiz.
        // Also tests Tier 1C when tight tol = 1e-6 is requested.
        {
            let n = 12_000usize;
            let mut rows = Vec::with_capacity(n * 5);
            let mut cols = Vec::with_capacity(n * 5);
            let mut vals = Vec::with_capacity(n * 5);
            for j in 0..n {
                let w = 10.0f64.powf(((j % 12) as f64) * 0.5);
                rows.push(j);
                cols.push(j);
                vals.push(4.0 * w);
                for d in 1..=4 {
                    if j + d < n {
                        rows.push(j + d);
                        cols.push(j);
                        vals.push(-0.1 * w);
                    }
                }
            }
            let m = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
            assert!(m.nnz_lower() >= PAR_NNZ_THRESH);
            check_parity("tier1b_pow2_1pass", &m, 10, 1e-2);
            check_parity("tier1c_tight_tol", &m, 10, 1e-6);
        }

        // 3. Tier 2A (saddle-point / indefinite Ruiz, > 48k nnz).
        {
            let n = 12_000usize;
            let mut rows = Vec::with_capacity(n * 5);
            let mut cols = Vec::with_capacity(n * 5);
            let mut vals = Vec::with_capacity(n * 5);
            for j in 0..n {
                if j % 3 != 2 {
                    rows.push(j);
                    cols.push(j);
                    vals.push(if j % 2 == 0 { 10.0 } else { -2.0 });
                }
                for d in 1..=4 {
                    if j + d < n {
                        rows.push(j + d);
                        cols.push(j);
                        vals.push(0.5 + 0.1 * ((j + d) % 5) as f64);
                    }
                }
            }
            let m = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
            assert!(m.nnz_lower() >= PAR_NNZ_THRESH);
            check_parity("tier2a_ruiz_par", &m, 10, 1e-2);
        }

        // 4. Tier 2B (definite diagonal bordered by <= 1% zero-diag constraints, > 48k nnz).
        {
            let np = 12_000usize;
            let nd = 10usize;
            let n = np + nd;
            let mut rows = Vec::with_capacity(np * 5);
            let mut cols = Vec::with_capacity(np * 5);
            let mut vals = Vec::with_capacity(np * 5);
            for j in 0..np {
                rows.push(j);
                cols.push(j);
                vals.push(10.0f64.powf(((j % 9) as f64) * 0.8));
                for d in 1..=3 {
                    if j + d < np {
                        rows.push(j + d);
                        cols.push(j);
                        vals.push(1.0);
                    }
                }
                rows.push(np + (j % nd));
                cols.push(j);
                vals.push(1e3 * ((j % 5) as f64 + 1.0));
            }
            let m = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
            assert!(m.nnz_lower() >= PAR_NNZ_THRESH);
            check_parity("tier2b_guarded_kkt_par", &m, 10, 1e-2);
        }

        // 5. Tier 2C (large badly-scaled KKT triggering parallel auction + Jacobi + dual recovery, > 48k nnz).
        {
            let np = 10_000usize;
            let nd = 5_000usize;
            let n = np + nd;
            let mut rows = Vec::with_capacity(n * 5);
            let mut cols = Vec::with_capacity(n * 5);
            let mut vals = Vec::with_capacity(n * 5);
            for i in 0..np {
                rows.push(i);
                cols.push(i);
                vals.push(if i % 3 == 0 {
                    1e7
                } else if i % 3 == 1 {
                    -1e-5
                } else {
                    1e2
                });
                for d in 1..=3 {
                    if i + d < np {
                        rows.push(i + d);
                        cols.push(i);
                        vals.push(0.25 * (d as f64));
                    }
                }
            }
            for k in 0..nd {
                let dual = np + k;
                let p0 = 2 * k;
                let p1 = 2 * k + 1;
                rows.push(dual);
                cols.push(p0);
                vals.push(1e4);
                rows.push(dual);
                cols.push(p1);
                vals.push(1e-2);
                if p1 + 2 < np {
                    rows.push(dual);
                    cols.push(p1 + 2);
                    vals.push(5.0);
                }
            }
            let m = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
            assert!(m.nnz_lower() >= PAR_NNZ_THRESH);
            check_parity("tier2c_auction_par", &m, 10, 1e-2);
            let (_s, eq_vals) = m.ruiz_equilibrate_values_par(10, 1e-2, &pool);
            for &v in &eq_vals {
                assert!(
                    v.abs() <= 1.0 + 1e-4,
                    "tier2c auction entry exceeded 1: {v}"
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_flagship_equilibration_profile() {
        use std::time::Instant;
        let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let pool = crate::parallel::dag_pool::DagThreadPool::new(8);
        let matrices: &[(&str, &str)] = &[
            ("boyd1", "benches/matrices/boyd1.mtx"),
            ("c-64", "benches/matrices/c-64.mtx"),
            ("dawson5", "benches/matrices/dawson5.mtx"),
            ("stokes128", "benches/matrices/stokes128.mtx"),
            ("bcsstk17", "benches/matrices/bcsstk17.mtx"),
            ("c-59", "benches/matrices/c-59.mtx"),
            ("c-71", "benches/matrices/c-71.mtx"),
            ("filter3D", "benches/matrices/filter3D.mtx"),
            ("G2_circuit", "benches/matrices/G2_circuit.mtx"),
            ("ncvxqp3", "benches/matrices/ncvxqp3.mtx"),
            ("cvxqp3", "benches/matrices/cvxqp3.mtx"),
            ("bodyy6", "benches/matrices/bodyy6.mtx"),
            ("t2dal_a", "benches/matrices/t2dal_a.mtx"),
            (
                "thermomech_TK",
                "benches/matrices_150/shard_07/thermomech_TK.mtx",
            ),
            ("denormal", "benches/matrices_150/shard_12/denormal.mtx"),
            (
                "uni_chimera_i3",
                "benches/matrices_150/shard_01/uni_chimera_i3.mtx",
            ),
        ];

        println!(
            "{:<15} {:>7} {:>9} {:>8} {:>8} {:>8} {:>8} {:>7} {:>10} {:>10} {:>6}",
            "matrix",
            "n",
            "nnz_l",
            "ser_eq",
            "par_eq",
            "par_s",
            "bit_eq",
            "berr",
            "inertia",
            "delays",
            "nnz_l"
        );
        for &(name, rel) in matrices {
            let p = base.join(rel);
            let mat = SymCscMatrix::from_mtx_file(&p).unwrap();
            let n = mat.n;

            // Bit-exactness verification on real matrices.
            let (s_ser, v_ser) = mat.ruiz_equilibrate_values(10, 1e-2);
            let (s_par, v_par) = mat.ruiz_equilibrate_values_par(10, 1e-2, &pool);
            let s_only = mat.equilibrate_scale_only_par(10, 1e-2, &pool);
            let bit_exact = s_ser == s_par && s_ser == s_only && v_ser == v_par;
            assert!(
                bit_exact,
                "{name}: serial vs parallel equilibration not bit-exact!"
            );

            // Separate warmed benchmark loops so pool workers stay awake across parallel runs.
            let mut t_ser = Vec::new();
            let mut t_par = Vec::new();
            let mut t_spar = Vec::new();
            let _ = mat.ruiz_equilibrate_values(10, 1e-2);
            for _ in 0..7 {
                let t0 = Instant::now();
                let _ = mat.ruiz_equilibrate_values(10, 1e-2);
                t_ser.push(t0.elapsed().as_secs_f64() * 1e3);
            }
            let _ = mat.ruiz_equilibrate_values_par(10, 1e-2, &pool);
            for _ in 0..7 {
                let t1 = Instant::now();
                let _ = mat.ruiz_equilibrate_values_par(10, 1e-2, &pool);
                t_par.push(t1.elapsed().as_secs_f64() * 1e3);
            }
            let _ = mat.equilibrate_scale_only_par(10, 1e-2, &pool);
            for _ in 0..7 {
                let t2 = Instant::now();
                let _ = mat.equilibrate_scale_only_par(10, 1e-2, &pool);
                t_spar.push(t2.elapsed().as_secs_f64() * 1e3);
            }
            t_ser.sort_by(|a, b| a.total_cmp(b));
            t_par.sort_by(|a, b| a.total_cmp(b));
            t_spar.sort_by(|a, b| a.total_cmp(b));

            // End-to-end solver verification with our new equilibration!
            let opts = crate::SolverOptions::builder()
                .num_threads(8)
                .build()
                .unwrap();
            let mut solver = crate::NativeHslSolver::new(opts);
            solver.analyze(&mat).unwrap();
            let stats = solver.factor(&mat).unwrap().clone();
            let x_true: Vec<f64> = (0..n).map(|i| 1.0 + ((i % 17) as f64) * 0.1).collect();
            let mut b = vec![0.0; n];
            mat.spmv(&x_true, &mut b);
            let x_sol = solver.solve(&b).unwrap();
            let mut ax = vec![0.0; n];
            mat.spmv(&x_sol, &mut ax);
            let res_inf = ax
                .iter()
                .zip(&b)
                .fold(0.0f64, |acc, (&a, &bi)| acc.max((a - bi).abs()));
            let a_inf = mat.inf_norm();
            let x_inf = x_sol.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            let b_inf = b.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
            let berr = res_inf / (a_inf * x_inf + b_inf).max(1e-300);

            println!(
                "{:<15} {:>7} {:>9} {:>8.3} {:>8.3} {:>8.3} {:>8} {:>9.2e} ({:>6},{:>6},{:>2}) {:>6} {:>9}",
                name,
                n,
                mat.nnz_lower(),
                t_ser[3],
                t_par[3],
                t_spar[3],
                if bit_exact { "EXACT" } else { "DIFF" },
                berr,
                stats.inertia.positive,
                stats.inertia.negative,
                stats.inertia.zero,
                stats.num_delayed_pivots,
                stats.nnz_l,
            );
        }
    }

    #[test]
    fn test_auction_hall_violating_singular_graph_falls_back_to_ruiz() {
        // Construct a large (n > 2048) zero-diagonal arrow/star-heavy graph with severe Hall
        // violation (hundreds of degree-1 leaves attached to hubs) and >48k lower nonzeros so
        // both serial and parallel Tier-2C auction paths are exercised.
        let n = 4096usize;
        let hubs = 32usize;
        let mut rows = Vec::with_capacity(60_000);
        let mut cols = Vec::with_capacity(60_000);
        let mut vals = Vec::with_capacity(60_000);
        // Connect every non-hub vertex to 15 hubs (and add degree-1 leaves to hub 0) -> Hall violation.
        for i in hubs..n {
            if i < 1500 {
                // Pure degree-1 leaves all competing for hub 0 (guaranteed Hall violation).
                rows.push(i);
                cols.push(0);
                vals.push(1.0 + ((i % 7) as f64) * 0.1);
            } else {
                for h in 0..hubs {
                    if (i + h) % 2 == 0 {
                        rows.push(i);
                        cols.push(h);
                        vals.push(1.0 + ((i + h) % 11) as f64);
                    }
                }
            }
        }
        let m = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
        let pool = crate::parallel::dag_pool::DagThreadPool::new(4);

        let (s_ser, v_ser) = m.ruiz_equilibrate_values(10, 1e-2);
        let (s_par, v_par) = m.ruiz_equilibrate_values_par(10, 1e-2, &pool);
        assert_eq!(
            s_ser, s_par,
            "serial vs parallel scale must be bit-identical"
        );
        assert_eq!(
            v_ser, v_par,
            "serial vs parallel scaled values must be bit-identical"
        );

        let min_s = s_ser.iter().copied().fold(f64::INFINITY, f64::min);
        let max_s = s_ser.iter().copied().fold(0.0f64, f64::max);
        assert!(min_s > 0.0 && max_s.is_finite());
        assert!(
            max_s / min_s < 1e4,
            "scale ratio blew up on Hall-violating graph: max_s/min_s = {:.3e}",
            max_s / min_s
        );
        let max_abs = v_ser.iter().fold(0.0f64, |acc, &v| acc.max(v.abs()));
        assert!(
            max_abs <= 4.0,
            "scaled entry exceeded Duff-Pralet bound: max|B_ij| = {max_abs:.3e}"
        );
    }
}
