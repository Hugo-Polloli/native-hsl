//! `native-hsl`: Pure-Rust AVX-512 + multi-threaded multifrontal symmetric indefinite LDL^T solver.

pub mod ffi;
pub mod kernel;
pub mod matrix;
pub mod numeric;
pub mod ordering;
pub mod parallel;
pub mod symbolic;

pub use matrix::{SolverError, SymCscMatrix};
pub use numeric::multifrontal::{FactorStats, Inertia, NumericFactor};
pub use numeric::solve::SolveWorkspace;
pub use ordering::OrderingStrategy;
pub use symbolic::assembly::SymbolicAnalysis;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PivotStrategy {
    BunchKaufman,
    Rook,
    Aptp,
}

/// Arithmetic precision policy for numeric factorization and iterative refinement.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrecisionMode {
    /// Full FP64 multifrontal LDL^T factorization + FP64 iterative refinement (default).
    #[default]
    Fp64,
    /// Mixed-precision FP32 factorization + FP64 iterative refinement with automatic FP64 fallback.
    MixedFp32Auto,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SolverOptions {
    pub ordering: OrderingStrategy,
    pub pivot_strategy: PivotStrategy,
    pub pivot_threshold: f64,
    pub small_pivot_tol: f64,
    pub static_reg: f64,
    pub scaling: bool,
    pub nemin: usize,
    pub num_threads: usize,
    pub max_ir_steps: usize,
    pub ir_tol: f64,
    pub precision_mode: PrecisionMode,
}

impl Default for SolverOptions {
    fn default() -> Self {
        Self {
            ordering: OrderingStrategy::Auto,
            pivot_strategy: PivotStrategy::Aptp,
            pivot_threshold: 0.01,
            small_pivot_tol: 1e-15,
            static_reg: 0.0,
            scaling: true,
            nemin: 32,
            num_threads: 0,
            max_ir_steps: 2,
            ir_tol: 1e-12,
            precision_mode: PrecisionMode::Fp64,
        }
    }
}

impl SolverOptions {
    /// Start constructing a validated [`SolverOptions`] via a fluent builder.
    #[inline]
    pub fn builder() -> SolverOptionsBuilder {
        SolverOptionsBuilder {
            opts: Self::default(),
        }
    }

    /// Validate all numerical and structural invariants of these options.
    pub fn validate(&self) -> Result<(), SolverError> {
        if !self.pivot_threshold.is_finite()
            || self.pivot_threshold <= 0.0
            || self.pivot_threshold > 0.5
        {
            return Err(SolverError::InvalidMatrix(format!(
                "pivot_threshold must be finite and in (0.0, 0.5], got {}",
                self.pivot_threshold
            )));
        }
        if !self.small_pivot_tol.is_finite() || self.small_pivot_tol < 0.0 {
            return Err(SolverError::InvalidMatrix(format!(
                "small_pivot_tol must be finite and >= 0.0, got {}",
                self.small_pivot_tol
            )));
        }
        if !self.static_reg.is_finite() || self.static_reg < 0.0 {
            return Err(SolverError::InvalidMatrix(format!(
                "static_reg must be finite and >= 0.0, got {}",
                self.static_reg
            )));
        }
        if !self.ir_tol.is_finite() || self.ir_tol < 0.0 {
            return Err(SolverError::InvalidMatrix(format!(
                "ir_tol must be finite and >= 0.0, got {}",
                self.ir_tol
            )));
        }
        if self.nemin == 0 {
            return Err(SolverError::InvalidMatrix(
                "nemin must be >= 1, got 0".into(),
            ));
        }
        Ok(())
    }
}

/// Fluent, validating builder for [`SolverOptions`].
#[derive(Clone, Debug)]
pub struct SolverOptionsBuilder {
    opts: SolverOptions,
}

impl SolverOptionsBuilder {
    /// Fill-reducing ordering strategy (default: [`OrderingStrategy::Auto`]).
    #[inline]
    pub fn ordering(mut self, ordering: OrderingStrategy) -> Self {
        self.opts.ordering = ordering;
        self
    }

    /// Dense front pivoting strategy (default: [`PivotStrategy::Aptp`]).
    #[inline]
    pub fn pivot_strategy(mut self, pivot_strategy: PivotStrategy) -> Self {
        self.opts.pivot_strategy = pivot_strategy;
        self
    }

    /// Threshold pivoting parameter `u` in `(0.0, 0.5]` (default: `0.01`).
    #[inline]
    pub fn pivot_threshold(mut self, pivot_threshold: f64) -> Self {
        self.opts.pivot_threshold = pivot_threshold;
        self
    }

    /// Pivots with magnitude `<= tol` are treated as zero (default: `1e-15`).
    #[inline]
    pub fn small_pivot_tol(mut self, small_pivot_tol: f64) -> Self {
        self.opts.small_pivot_tol = small_pivot_tol;
        self
    }

    /// Static diagonal regularization magnitude `>= 0.0` (default: `0.0`).
    #[inline]
    pub fn static_reg(mut self, static_reg: f64) -> Self {
        self.opts.static_reg = static_reg;
        self
    }

    /// Enable or disable Ruiz diagonal equilibration (default: `true`).
    #[inline]
    pub fn scaling(mut self, scaling: bool) -> Self {
        self.opts.scaling = scaling;
        self
    }

    /// Supernode amalgamation threshold `>= 1` (default: `32`).
    #[inline]
    pub fn nemin(mut self, nemin: usize) -> Self {
        self.opts.nemin = nemin;
        self
    }

    /// Worker thread count (`0` = automatic physical-core detection, `1` = single-threaded).
    #[inline]
    pub fn num_threads(mut self, num_threads: usize) -> Self {
        self.opts.num_threads = num_threads;
        self
    }

    /// Alias for [`Self::num_threads`].
    #[inline]
    pub fn threads(mut self, threads: usize) -> Self {
        self.opts.num_threads = threads;
        self
    }

    /// Maximum iterative refinement steps (default: `2`).
    #[inline]
    pub fn max_ir_steps(mut self, max_ir_steps: usize) -> Self {
        self.opts.max_ir_steps = max_ir_steps;
        self
    }

    /// Target normwise scaled backward error for iterative refinement (default: `1e-12`).
    #[inline]
    pub fn ir_tol(mut self, ir_tol: f64) -> Self {
        self.opts.ir_tol = ir_tol;
        self
    }

    /// Arithmetic precision policy (default: [`PrecisionMode::Fp64`]).
    #[inline]
    pub fn precision_mode(mut self, precision_mode: PrecisionMode) -> Self {
        self.opts.precision_mode = precision_mode;
        self
    }

    /// Validate all invariants and construct [`SolverOptions`].
    pub fn build(self) -> Result<SolverOptions, SolverError> {
        self.opts.validate()?;
        Ok(self.opts)
    }
}

/// Largest normwise backward error at which a solution from a singular factor is still accepted.
const SINGULAR_SOLVE_BERR_MAX: f64 = 1e-6;

/// A factor with zero pivots can still solve a consistent system. Reject the solution when it does
/// not satisfy `A x = b`, so a singular matrix never yields a wrong answer reported as success.
fn check_singular_solution(
    mat: &SymCscMatrix,
    x: &[f64],
    rhs: &[f64],
    zero_pivots: usize,
) -> Result<(), SolverError> {
    let mut ax = vec![0.0f64; mat.n];
    let berr = numeric::solve::compute_backward_error(mat, x, rhs, &mut ax, mat.inf_norm());
    if berr <= SINGULAR_SOLVE_BERR_MAX {
        Ok(())
    } else {
        Err(SolverError::SingularMatrix { zero_pivots })
    }
}

/// High-level symmetric indefinite LDL^T solver with reusable symbolic analysis,
/// cached solve workspace, and two-level parallel solve plan.
pub struct NativeHslSolver {
    opts: SolverOptions,
    pool: parallel::dag_pool::DagThreadPool,
    symbolic: Option<SymbolicAnalysis>,
    numeric: Option<NumericFactor>,
    numeric_fp32: Option<numeric::fp32::FactorFp32>,
    cached_matrix: Option<SymCscMatrix>,
    solve_plan: Option<numeric::solve::SolvePlan>,
    solve_ws: SolveWorkspace,
    factor_recycle: numeric::multifrontal::FactorBufferRecycle,
}

impl NativeHslSolver {
    pub fn new(opts: SolverOptions) -> Self {
        let pool = parallel::dag_pool::DagThreadPool::new(opts.num_threads);
        Self {
            opts,
            pool,
            symbolic: None,
            numeric: None,
            numeric_fp32: None,
            cached_matrix: None,
            solve_plan: None,
            solve_ws: SolveWorkspace::new(),
            factor_recycle: numeric::multifrontal::FactorBufferRecycle::default(),
        }
    }

    /// Active solver options.
    #[inline]
    pub fn options(&self) -> &SolverOptions {
        &self.opts
    }

    /// Cached symbolic analysis, if [`Self::analyze`] or [`Self::factor`] has been called.
    #[inline]
    pub fn symbolic(&self) -> Option<&SymbolicAnalysis> {
        self.symbolic.as_ref()
    }

    /// Cached numeric factorization, if [`Self::factor`] or [`Self::refactor_values`] succeeded.
    #[inline]
    pub fn numeric(&self) -> Option<&NumericFactor> {
        self.numeric.as_ref()
    }

    pub fn analyze(&mut self, mat: &SymCscMatrix) -> Result<&SymbolicAnalysis, SolverError> {
        let sym = symbolic::analyze(mat, &self.opts)?;
        self.symbolic = Some(sym);
        self.numeric = None;
        self.numeric_fp32 = None;
        self.solve_plan = None;
        self.factor_recycle.clear();
        self.cached_matrix = Some(mat.clone());
        Ok(self.symbolic.as_ref().unwrap())
    }

    pub fn factor(&mut self, mat: &SymCscMatrix) -> Result<&FactorStats, SolverError> {
        // Clear any prior numeric factor first so a failed factorization never leaves stale stats,
        // stashing its buffers for zero-alloc reuse when the matrix dimension is unchanged.
        let mut prev_zero_delays = false;
        if let Some(prev) = self.numeric.take()
            && self.symbolic.as_ref().is_some_and(|s| s.n == mat.n)
        {
            prev_zero_delays = prev.stats.num_delayed_pivots == 0;
            self.factor_recycle.stash_numeric(prev);
        }
        self.numeric_fp32 = None;
        if !prev_zero_delays {
            self.solve_plan = None;
        }

        if self.symbolic.is_none() || self.symbolic.as_ref().unwrap().n != mat.n {
            self.analyze(mat)?;
            prev_zero_delays = false;
        } else {
            let sym = self.symbolic.as_ref().unwrap();
            let mat_hash = mat.pattern_hash();
            let pattern_ok = sym.nnz_lower == mat.values.len()
                && sym.pattern_hash == mat_hash
                && self.cached_matrix.as_ref().is_none_or(|c| {
                    c.n == mat.n && c.col_ptr == mat.col_ptr && c.row_idx == mat.row_idx
                });
            if !pattern_ok {
                self.solve_plan = None;
                return Err(SolverError::PatternMismatch(format!(
                    "sparsity pattern does not match cached symbolic analysis for n={} (expected nnz={}, got nnz={})",
                    mat.n,
                    sym.nnz_lower,
                    mat.values.len()
                )));
            }
        }

        let sym = self.symbolic.as_ref().unwrap();
        let use_fp32 = numeric::fp32::is_mixed_fp32_auto(self.opts.precision_mode)
            && numeric::fp32::is_fp32_worthwhile(sym);

        if use_fp32 {
            self.solve_plan = None;
            match numeric::fp32::factor_multifrontal_f32(mat, sym, &self.opts, &self.pool) {
                Ok(f32_fac) => {
                    self.numeric_fp32 = Some(f32_fac);
                }
                Err(SolverError::NumericFailure(_)) => {
                    let num = numeric::multifrontal::factor_multifrontal_reuse(
                        mat,
                        sym,
                        &self.opts,
                        &self.pool,
                        &mut self.factor_recycle,
                        true,
                        false,
                    )?;
                    self.numeric = Some(num);
                }
                Err(other) => return Err(other),
            }
        } else {
            let num = match numeric::multifrontal::factor_multifrontal_reuse(
                mat,
                sym,
                &self.opts,
                &self.pool,
                &mut self.factor_recycle,
                true,
                false,
            ) {
                Ok(n) => n,
                Err(e) => {
                    self.solve_plan = None;
                    return Err(e);
                }
            };
            if !(prev_zero_delays && num.stats.num_delayed_pivots == 0) {
                self.solve_plan = None;
            }
            self.numeric = Some(num);
        }

        // Update cached matrix values in-place (zero allocation on repeated IPM factorizations).
        match self.cached_matrix.as_mut() {
            Some(cached) if cached.n == mat.n && cached.values.len() == mat.values.len() => {
                cached.values.copy_from_slice(&mat.values);
            }
            _ => {
                self.cached_matrix = Some(mat.clone());
            }
        }

        Ok(self.stats().unwrap())
    }

    /// Zero-copy, zero-revalidation numeric refactorization reusing the analyzed CSC pattern.
    ///
    /// Designed for interior-point (IPM), SQP, Newton, and shift-invert eigenvalue loops where
    /// only the lower-triangle numerical values change between iterations.
    pub fn refactor_values(&mut self, values: &[f64]) -> Result<&FactorStats, SolverError> {
        // Stash prior numeric factor buffers for zero-alloc reuse while clearing `self.numeric`
        // so failures never expose stale statistics.
        let prev_zero_delays = if let Some(prev) = self.numeric.take() {
            let zero_del = prev.stats.num_delayed_pivots == 0;
            self.factor_recycle.stash_numeric(prev);
            zero_del
        } else {
            false
        };
        self.numeric_fp32 = None;
        if !prev_zero_delays {
            self.solve_plan = None;
        }

        let sym = self.symbolic.as_ref().ok_or_else(|| {
            self.solve_plan = None;
            SolverError::InternalError(
                "analyze() or factor() must be called before refactor_values()".into(),
            )
        })?;
        let cached = self.cached_matrix.as_mut().ok_or_else(|| {
            self.solve_plan = None;
            SolverError::InternalError(
                "cached CSC sparsity pattern unavailable; call analyze() first".into(),
            )
        })?;

        if values.len() != cached.values.len() {
            self.solve_plan = None;
            return Err(SolverError::InvalidDimensions(format!(
                "refactor_values len {} != analyzed nnz_lower {}",
                values.len(),
                cached.values.len()
            )));
        }
        if let Err(e) = numeric::multifrontal::validate_finite_values(values) {
            self.solve_plan = None;
            return Err(e);
        }

        // Overwrite values in-place with zero allocation and zero CSC index revalidation.
        cached.values.copy_from_slice(values);

        let use_fp32 = numeric::fp32::is_mixed_fp32_auto(self.opts.precision_mode)
            && numeric::fp32::is_fp32_worthwhile(sym);
        if use_fp32 {
            self.solve_plan = None;
            match numeric::fp32::factor_multifrontal_f32(cached, sym, &self.opts, &self.pool) {
                Ok(f32_fac) => {
                    self.numeric_fp32 = Some(f32_fac);
                }
                Err(SolverError::NumericFailure(_)) => {
                    let num = numeric::multifrontal::factor_multifrontal_reuse(
                        cached,
                        sym,
                        &self.opts,
                        &self.pool,
                        &mut self.factor_recycle,
                        true,
                        true,
                    )?;
                    self.numeric = Some(num);
                }
                Err(other) => return Err(other),
            }
        } else {
            let num = match numeric::multifrontal::factor_multifrontal_reuse(
                cached,
                sym,
                &self.opts,
                &self.pool,
                &mut self.factor_recycle,
                true,
                true,
            ) {
                Ok(n) => n,
                Err(e) => {
                    self.solve_plan = None;
                    return Err(e);
                }
            };
            if !(prev_zero_delays && num.stats.num_delayed_pivots == 0) {
                self.solve_plan = None;
            }
            self.numeric = Some(num);
        }
        Ok(self.stats().unwrap())
    }

    /// Solve `A x = rhs` directly into `out`, reusing internal [`SolveWorkspace`] and cached
    /// parallel [`numeric::solve::SolvePlan`] with zero steady-state heap allocations.
    pub fn solve_into(&mut self, rhs: &[f64], out: &mut [f64]) -> Result<(), SolverError> {
        let sym = self
            .symbolic
            .as_ref()
            .ok_or_else(|| SolverError::InternalError("analyze() not called".into()))?;
        if self.numeric.is_none() && self.numeric_fp32.is_none() {
            return Err(SolverError::InternalError("factor() not called".into()));
        }
        if rhs.len() != sym.n || out.len() != sym.n {
            return Err(SolverError::InvalidDimensions(format!(
                "solve_into length mismatch: rhs={}, out={}, n={}",
                rhs.len(),
                out.len(),
                sym.n
            )));
        }
        if let Some((idx, &v)) = rhs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(SolverError::NonFiniteInput(format!(
                "non-finite RHS entry {v} at index {idx}"
            )));
        }

        if self.numeric_fp32.is_some() {
            let t0 = std::time::Instant::now();
            let mut need_fp64_fallback = false;
            if let Some(f32_fac) = self.numeric_fp32.as_mut() {
                if self.opts.max_ir_steps > 0
                    && let Some(mat) = self.cached_matrix.as_ref()
                {
                    let (ir_steps, berr) =
                        numeric::fp32::solve_with_ir_f32(mat, f32_fac, sym, rhs, out, &self.opts);
                    if numeric::fp32::fp32_ir_converged(berr, self.opts.ir_tol) {
                        f32_fac.stats.ir_steps = ir_steps;
                        f32_fac.stats.backward_error = berr;
                        f32_fac.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
                        return Ok(());
                    } else {
                        need_fp64_fallback = true;
                    }
                } else {
                    out.copy_from_slice(rhs);
                    numeric::fp32::solve_in_place_f32(f32_fac, sym, out);
                    f32_fac.stats.ir_steps = 0;
                    f32_fac.stats.backward_error = 0.0;
                    f32_fac.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
                    return Ok(());
                }
            }
            if need_fp64_fallback {
                let mat = self.cached_matrix.as_ref().ok_or_else(|| {
                    SolverError::InternalError("cached matrix unavailable for FP64 fallback".into())
                })?;
                let num64 = numeric::multifrontal::factor_multifrontal_reuse(
                    mat,
                    sym,
                    &self.opts,
                    &self.pool,
                    &mut self.factor_recycle,
                    true,
                    true,
                )?;
                self.numeric_fp32 = None;
                self.numeric = Some(num64);
                self.solve_plan = None;
            }
        }

        let num = self
            .numeric
            .as_mut()
            .ok_or_else(|| SolverError::InternalError("factor() not called".into()))?;

        let plan: &numeric::solve::SolvePlan = self.solve_plan.get_or_insert_with(|| {
            numeric::solve::SolvePlan::build(num, sym, self.pool.num_threads())
        });

        let t0 = std::time::Instant::now();
        if self.opts.max_ir_steps > 0
            && let Some(mat) = self.cached_matrix.as_ref()
        {
            let (ir_steps, berr) = numeric::solve::solve_with_ir_par_ws(
                mat,
                num,
                sym,
                rhs,
                out,
                &self.opts,
                &self.pool,
                Some(plan),
                &mut self.solve_ws,
            );
            num.stats.ir_steps = ir_steps;
            num.stats.backward_error = berr;
        } else {
            out.copy_from_slice(rhs);
            numeric::solve::solve_in_place_par_ws(
                num,
                sym,
                out,
                &self.pool,
                Some(plan),
                &mut self.solve_ws,
            );
            num.stats.ir_steps = 0;
            num.stats.backward_error = 0.0;
        }
        num.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        let zero_pivots = num.stats.num_zero_pivots;
        if zero_pivots > 0
            && self.opts.static_reg == 0.0
            && let Some(mat) = self.cached_matrix.as_ref()
        {
            check_singular_solution(mat, out, rhs, zero_pivots)?;
        }
        Ok(())
    }

    pub fn solve(&mut self, rhs: &[f64]) -> Result<Vec<f64>, SolverError> {
        let n = self
            .symbolic
            .as_ref()
            .ok_or_else(|| SolverError::InternalError("analyze() not called".into()))?
            .n;
        if rhs.len() != n {
            return Err(SolverError::InvalidDimensions(format!(
                "rhs len {} != n {}",
                rhs.len(),
                n
            )));
        }
        let mut x = vec![0.0f64; n];
        self.solve_into(rhs, &mut x)?;
        Ok(x)
    }

    /// Lock-free, thread-safe concurrent solve taking `&self` and caller-owned [`SolveWorkspace`].
    ///
    /// Multiple threads may invoke this concurrently on a shared `&NativeHslSolver`
    /// with zero heap allocations once each thread's `ws` is warmed up.
    pub fn solve_with_workspace(
        &self,
        rhs: &[f64],
        out: &mut [f64],
        ws: &mut SolveWorkspace,
    ) -> Result<(), SolverError> {
        let sym = self
            .symbolic
            .as_ref()
            .ok_or_else(|| SolverError::InternalError("analyze() not called".into()))?;
        if rhs.len() != sym.n || out.len() != sym.n {
            return Err(SolverError::InvalidDimensions(format!(
                "solve_with_workspace length mismatch: rhs={}, out={}, n={}",
                rhs.len(),
                out.len(),
                sym.n
            )));
        }
        if let Some((idx, &v)) = rhs.iter().enumerate().find(|(_, v)| !v.is_finite()) {
            return Err(SolverError::NonFiniteInput(format!(
                "non-finite RHS entry {v} at index {idx}"
            )));
        }

        if let Some(f32_fac) = self.numeric_fp32.as_ref() {
            if self.opts.max_ir_steps > 0
                && let Some(mat) = self.cached_matrix.as_ref()
            {
                let _ = numeric::fp32::solve_with_ir_f32(mat, f32_fac, sym, rhs, out, &self.opts);
            } else {
                out.copy_from_slice(rhs);
                numeric::fp32::solve_in_place_f32(f32_fac, sym, out);
            }
            return Ok(());
        }

        let num = self
            .numeric
            .as_ref()
            .ok_or_else(|| SolverError::InternalError("factor() not called".into()))?;

        if self.opts.max_ir_steps > 0
            && let Some(mat) = self.cached_matrix.as_ref()
        {
            let _ = numeric::solve::solve_with_ir_ws(mat, num, sym, rhs, out, &self.opts, ws);
        } else {
            out.copy_from_slice(rhs);
            numeric::solve::solve_in_place_ws(num, sym, out, ws);
        }
        Ok(())
    }

    /// Lock-free, thread-safe concurrent solve taking `&self`.
    ///
    /// Multiple threads may invoke `solve_immutable` concurrently on a shared `&NativeHslSolver`
    /// (e.g. via `Arc<NativeHslSolver>`) without mutating internal solver statistics or contending
    /// on the factorization thread pool.
    pub fn solve_immutable(&self, rhs: &[f64]) -> Result<Vec<f64>, SolverError> {
        let sym = self
            .symbolic
            .as_ref()
            .ok_or_else(|| SolverError::InternalError("analyze() not called".into()))?;
        if rhs.len() != sym.n {
            return Err(SolverError::InvalidDimensions(format!(
                "rhs len {} != n {}",
                rhs.len(),
                sym.n
            )));
        }
        let mut x = vec![0.0f64; sym.n];
        let mut ws = SolveWorkspace::new();
        self.solve_with_workspace(rhs, &mut x, &mut ws)?;
        Ok(x)
    }

    /// Solve `A X = B` in-place for `nrhs` right-hand sides stored in column-major `n x nrhs`
    /// layout (`rhs_col_major[k * n + i]` is row `i` of right-hand side `k`), using the
    /// multi-RHS BLAS-3 triangular solve path with cached [`SolveWorkspace`] and [`numeric::solve::SolvePlan`].
    pub fn solve_batch(
        &mut self,
        rhs_col_major: &mut [f64],
        nrhs: usize,
    ) -> Result<(), SolverError> {
        let sym = self
            .symbolic
            .as_ref()
            .ok_or_else(|| SolverError::InternalError("analyze() not called".into()))?;
        if self.numeric.is_none() && self.numeric_fp32.is_none() {
            return Err(SolverError::InternalError("factor() not called".into()));
        }

        let expected_len = sym.n.checked_mul(nrhs).ok_or_else(|| {
            SolverError::InvalidDimensions(format!(
                "batch size overflow for n={} and nrhs={nrhs}",
                sym.n
            ))
        })?;
        if rhs_col_major.len() != expected_len {
            return Err(SolverError::InvalidDimensions(format!(
                "rhs_col_major len {} != n * nrhs ({} * {} = {expected_len})",
                rhs_col_major.len(),
                sym.n,
                nrhs
            )));
        }
        if nrhs == 0 || sym.n == 0 {
            return Ok(());
        }
        if let Some((idx, &v)) = rhs_col_major
            .iter()
            .enumerate()
            .find(|(_, v)| !v.is_finite())
        {
            return Err(SolverError::NonFiniteInput(format!(
                "non-finite batch RHS entry {v} at flat index {idx}"
            )));
        }

        if self.numeric_fp32.is_some() {
            let t0 = std::time::Instant::now();
            let n = sym.n;
            let mut need_fp64_fallback = false;
            if let Some(f32_fac) = self.numeric_fp32.as_mut() {
                if self.opts.max_ir_steps > 0
                    && let Some(mat) = self.cached_matrix.as_ref()
                {
                    let mut out_batch = vec![0.0f64; expected_len];
                    let mut max_ir_steps_used = 0usize;
                    let mut max_berr = 0.0f64;
                    for k in 0..nrhs {
                        let rhs_k = &rhs_col_major[k * n..(k + 1) * n];
                        let out_k = &mut out_batch[k * n..(k + 1) * n];
                        let (ir_steps, berr) = numeric::fp32::solve_with_ir_f32(
                            mat, f32_fac, sym, rhs_k, out_k, &self.opts,
                        );
                        if !numeric::fp32::fp32_ir_converged(berr, self.opts.ir_tol) {
                            need_fp64_fallback = true;
                            break;
                        }
                        max_ir_steps_used = max_ir_steps_used.max(ir_steps);
                        if berr > max_berr {
                            max_berr = berr;
                        }
                    }
                    if !need_fp64_fallback {
                        rhs_col_major.copy_from_slice(&out_batch);
                        f32_fac.stats.ir_steps = max_ir_steps_used;
                        f32_fac.stats.backward_error = max_berr;
                        f32_fac.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
                        return Ok(());
                    }
                } else {
                    for k in 0..nrhs {
                        let col = &mut rhs_col_major[k * n..(k + 1) * n];
                        numeric::fp32::solve_in_place_f32(f32_fac, sym, col);
                    }
                    f32_fac.stats.ir_steps = 0;
                    f32_fac.stats.backward_error = 0.0;
                    f32_fac.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
                    return Ok(());
                }
            }
            if need_fp64_fallback {
                let mat = self.cached_matrix.as_ref().ok_or_else(|| {
                    SolverError::InternalError("cached matrix unavailable for FP64 fallback".into())
                })?;
                let num64 = numeric::multifrontal::factor_multifrontal_reuse(
                    mat,
                    sym,
                    &self.opts,
                    &self.pool,
                    &mut self.factor_recycle,
                    true,
                    true,
                )?;
                self.numeric_fp32 = None;
                self.numeric = Some(num64);
                self.solve_plan = None;
            }
        }

        let num = self
            .numeric
            .as_mut()
            .ok_or_else(|| SolverError::InternalError("factor() not called".into()))?;

        let plan: &numeric::solve::SolvePlan = self.solve_plan.get_or_insert_with(|| {
            numeric::solve::SolvePlan::build(num, sym, self.pool.num_threads())
        });

        let zero_pivots = num.stats.num_zero_pivots;
        let singular_rhs =
            (zero_pivots > 0 && self.opts.static_reg == 0.0).then(|| rhs_col_major.to_vec());

        let t0 = std::time::Instant::now();
        numeric::solve::solve_batch_in_place_with_plan(
            num,
            sym,
            rhs_col_major,
            nrhs,
            Some(&self.pool),
            Some(plan),
            &mut self.solve_ws,
        );
        num.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        if let (Some(rhs), Some(mat)) = (singular_rhs, self.cached_matrix.as_ref()) {
            for (x_k, rhs_k) in rhs_col_major
                .chunks_exact(sym.n)
                .zip(rhs.chunks_exact(sym.n))
            {
                check_singular_solution(mat, x_k, rhs_k, zero_pivots)?;
            }
        }
        Ok(())
    }

    pub fn inertia(&self) -> Option<Inertia> {
        self.stats().map(|s| s.inertia)
    }

    pub fn stats(&self) -> Option<&FactorStats> {
        self.numeric
            .as_ref()
            .map(|n| &n.stats)
            .or_else(|| self.numeric_fp32.as_ref().map(|f| &f.stats))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_indef_tridiag(n: usize) -> SymCscMatrix {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            rows.push(i);
            cols.push(i);
            vals.push(if i % 2 == 0 { 4.0 } else { -3.5 });
            if i + 1 < n {
                rows.push(i + 1);
                cols.push(i);
                vals.push(0.75);
            }
        }
        SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap()
    }

    /// Rank-1 `[[1, 1], [1, 1]]`: `rhs = [2, 2]` is consistent, `rhs = [1, -1]` is not.
    fn singular_solver(max_ir_steps: usize) -> NativeHslSolver {
        let mat = SymCscMatrix::from_triplets(2, &[0, 1, 1], &[0, 0, 1], &[1.0; 3]).unwrap();
        let mut solver = NativeHslSolver::new(SolverOptions {
            max_ir_steps,
            num_threads: 1,
            ..SolverOptions::default()
        });
        solver.analyze(&mat).unwrap();
        assert_eq!(solver.factor(&mat).unwrap().num_zero_pivots, 1);
        solver
    }

    #[test]
    fn test_singular_solve_rejects_inconsistent_rhs() {
        for ir in [0, 2] {
            let err = singular_solver(ir).solve(&[1.0, -1.0]).unwrap_err();
            assert_eq!(err, SolverError::SingularMatrix { zero_pivots: 1 });
        }
    }

    #[test]
    fn test_singular_solve_accepts_consistent_rhs() {
        for ir in [0, 2] {
            let x = singular_solver(ir).solve(&[2.0, 2.0]).unwrap();
            assert!((x[0] + x[1] - 2.0).abs() < 1e-12);
        }
    }

    #[test]
    fn test_singular_solve_batch_checks_every_column() {
        let mut solver = singular_solver(2);
        let mut ok = [2.0, 2.0, 4.0, 4.0];
        solver.solve_batch(&mut ok, 2).unwrap();
        let mut bad = [2.0, 2.0, 1.0, -1.0];
        assert!(solver.solve_batch(&mut bad, 2).is_err());
    }

    #[test]
    fn test_solve_batch_fp32_ir_and_auto_fp64_upgrade() {
        let n = 64usize;
        let nrhs = 3usize;
        let mat = build_indef_tridiag(n);

        // Ground-truth solutions & RHS columns.
        let mut x_true = vec![0.0f64; n * nrhs];
        let mut b_orig = vec![0.0f64; n * nrhs];
        for k in 0..nrhs {
            for i in 0..n {
                x_true[k * n + i] = ((i + 1 + k * 7) as f64 * 0.17).sin();
            }
            mat.spmv(&x_true[k * n..(k + 1) * n], &mut b_orig[k * n..(k + 1) * n]);
        }

        // Case 1: FP32 + IR converges on all columns without triggering FP64 upgrade.
        let opts_ok = SolverOptions {
            num_threads: 2,
            precision_mode: PrecisionMode::MixedFp32Auto,
            max_ir_steps: 4,
            ir_tol: 1e-12,
            ..Default::default()
        };
        let mut solver = NativeHslSolver::new(opts_ok.clone());
        solver.analyze(&mat).unwrap();
        let sym = solver.symbolic.as_ref().unwrap();
        let fac32 =
            numeric::fp32::factor_multifrontal_f32(&mat, sym, &opts_ok, &solver.pool).unwrap();
        solver.numeric_fp32 = Some(fac32);
        solver.cached_matrix = Some(mat.clone());

        let mut rhs_ok = b_orig.clone();
        solver.solve_batch(&mut rhs_ok, nrhs).unwrap();
        assert!(
            solver.numeric_fp32.is_some() && solver.numeric.is_none(),
            "well-conditioned batch should stay in FP32 after IR convergence"
        );
        for k in 0..nrhs {
            let max_diff = (0..n)
                .map(|i| (rhs_ok[k * n + i] - x_true[k * n + i]).abs())
                .fold(0.0f64, f64::max);
            assert!(max_diff < 1e-11, "col {k} FP32+IR diff {max_diff:.3e}");
        }

        // Case 2: Impossible `ir_tol = 0.0` forces `fp32_ir_converged` to fail on a non-trivial
        // RHS, triggering automatic FP64 upgrade while preserving all RHS columns cleanly.
        let opts_upgrade = SolverOptions {
            num_threads: 2,
            precision_mode: PrecisionMode::MixedFp32Auto,
            max_ir_steps: 2,
            ir_tol: 0.0,
            ..Default::default()
        };
        let mut solver2 = NativeHslSolver::new(opts_upgrade.clone());
        solver2.analyze(&mat).unwrap();
        let sym2 = solver2.symbolic.as_ref().unwrap();
        let fac32_2 =
            numeric::fp32::factor_multifrontal_f32(&mat, sym2, &opts_upgrade, &solver2.pool)
                .unwrap();
        solver2.numeric_fp32 = Some(fac32_2);
        solver2.cached_matrix = Some(mat.clone());

        // Column 0 is zero (berr = 0.0 <= 0.0, converges!), columns 1..3 are non-zero (fail
        // `ir_tol = 0.0`), specifically exercising mid-batch FP64 fallback after col 0 passed.
        let mut rhs_upgrade = b_orig.clone();
        rhs_upgrade[0..n].fill(0.0);
        let mut x_expected = x_true.clone();
        x_expected[0..n].fill(0.0);

        solver2.solve_batch(&mut rhs_upgrade, nrhs).unwrap();
        assert!(
            solver2.numeric_fp32.is_none() && solver2.numeric.is_some(),
            "solve_batch must automatically upgrade to FP64 when any column fails fp32_ir_converged"
        );
        for k in 0..nrhs {
            let max_diff = (0..n)
                .map(|i| (rhs_upgrade[k * n + i] - x_expected[k * n + i]).abs())
                .fold(0.0f64, f64::max);
            assert!(
                max_diff < 1e-12,
                "col {k} post-upgrade FP64 diff {max_diff:.3e}"
            );
        }
    }
}
