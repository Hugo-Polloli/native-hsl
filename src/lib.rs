//! Sparse symmetric indefinite factorization, solves and selected inversion.
//!
//! The real solver handles unit lower `L` and 1x1 or 2x2 diagonal blocks.
//! Both inverse queries work in the caller's original, unscaled order.
//!
//! ```
//! use native_hsl::{NativeHslSolver, SolverOptions, SymCscMatrix};
//! let a = SymCscMatrix::from_lower_csc(2, vec![0, 1, 1], vec![1], vec![2.])?;
//! let mut s = NativeHslSolver::new(SolverOptions { num_threads: 1, ..Default::default() });
//! s.factor(&a)?;
//! assert_eq!(s.inv_diag()?, vec![0., 0.]);
//! let z = s.selected_inv()?;
//! assert_eq!(z.col_ptr, vec![0, 2, 3]);
//! assert_eq!(z.row_idx, vec![0, 1, 1]);
//! assert!((z.values[1] - 0.5).abs() < 1e-14);
//! # Ok::<(), native_hsl::SolverError>(())
//! ```
//!
//! The independent [complex] solver distinguishes transposition from
//! conjugate transposition and supports both symmetry conventions.

pub mod complex;
pub mod ffi;
pub mod kernel;
pub mod matrix;
pub mod numeric;
pub mod ordering;
pub mod parallel;
pub mod symbolic;

pub use complex::{Complex64, ComplexCscMatrix, ComplexMatrixType, ComplexSolver, ComplexStats};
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
    /// Threshold for accepting pivots. Honored on the first pass for full-rank
    /// components; with positive rank tolerance, structurally deficient
    /// components or measured failures (excess rank loss or poor scaled
    /// backward error) may use a stricter threshold.
    pub pivot_threshold: f64,
    pub small_pivot_tol: f64,
    pub static_reg: f64,
    pub scaling: bool,
    pub nemin: usize,
    pub num_threads: usize,
    /// Maximum refinement steps per ordinary solve. A positive value also
    /// enables selected inverse refinement, with a separate cap of eight
    /// corrections per sampled column. Zero disables both.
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

    /// Maximum refinement steps per solve (default `2`). A positive value
    /// allows a separate check of up to eight corrections per sampled
    /// inverse column. Zero selects the plain block inverse recurrence.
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

fn finite_solution(out: &[f64]) -> Result<(), SolverError> {
    numeric::multifrontal::validate_finite_values(out)
        .map_err(|_| SolverError::NumericFailure("non-finite solution".into()))
}

// Iterative refinement can restart at zero after an overflowing solve.
// Zero is never a solution to a nonzero right-hand side.
fn check_solution(rhs: &[f64], out: &[f64]) -> Result<(), SolverError> {
    finite_solution(out)?;
    if out.iter().all(|&x| x == 0.0) && rhs.iter().any(|&b| b != 0.0) {
        return Err(SolverError::NumericFailure(
            "zero solution for nonzero right-hand side".into(),
        ));
    }
    Ok(())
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
    scratch: &mut [f64],
) -> Result<(), SolverError> {
    // The triangular solve has already reserved n entries for its
    // permuted RHS. Its contents are dead by the time we check x.
    let ax = &mut scratch[..mat.n];
    let norm = mat.inf_norm_with_buf(ax);
    let berr = numeric::solve::compute_backward_error(mat, x, rhs, ax, norm);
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

    /// Original variable indices of zero pivots in elimination order.
    /// Returns `None` without a cached double-precision factor. The indices
    /// depend on the ordering and pivot tests. Check any inferred dependency
    /// against the original matrix before removing an equation.
    pub fn zero_pivot_indices(&self) -> Option<Vec<usize>> {
        let perm = &self.symbolic.as_ref()?.perm;
        Some(self.numeric.as_ref()?.zero_pivot_indices(perm))
    }

    /// Return the diagonal of the inverse in original variable order. This traverses
    /// the factors once, keeping the inverse entries needed by descendant fronts.
    /// A mixed-precision factor or a factor built with `pivot_threshold < 0.01` is
    /// first replaced with a fresh FP64 factor at `pivot_threshold >= 0.01`.
    /// Singular or statically perturbed factors do not define the requested inverse.
    /// With pivot tolerances enabled, an inverse that indicates rank loss
    /// within the cancellation floor of a stored symmetric entry is rejected.
    /// When refinement is enabled, isolated ill-conditioned directions
    /// can receive a correction checked against separate inverse columns
    /// when the remaining principal submatrix is definite.
    /// A positive `max_ir_steps` enables up to eight residual corrections per
    /// sampled column. Set it to zero to use only the block recurrence.
    pub fn inv_diag(&mut self) -> Result<Vec<f64>, SolverError> {
        self.prepare_inverse()?;
        numeric::selected::diagonal(
            self.numeric.as_ref().unwrap(),
            self.symbolic.as_ref().unwrap(),
            self.cached_matrix.as_ref().unwrap(),
            self.opts.small_pivot_tol,
            self.opts.max_ir_steps,
            &self.pool,
        )
    }

    /// Compute the selected entries of the inverse on the structural pattern of
    /// the numeric panels of `L + L^T`, including fill, explicit zeros and 2x2
    /// pivot partners. Returns sorted, zero-based lower CSC in original order.
    /// Entries outside the pattern are unknown. See [Self::inv_diag] for errors
    /// and the mixed-precision policy.
    pub fn selected_inv(&mut self) -> Result<SymCscMatrix, SolverError> {
        self.prepare_inverse()?;
        numeric::selected::sparse(
            self.numeric.as_ref().unwrap(),
            self.symbolic.as_ref().unwrap(),
            self.cached_matrix.as_ref().unwrap(),
            self.opts.small_pivot_tol,
            self.opts.max_ir_steps,
            &self.pool,
        )
    }

    fn prepare_inverse(&mut self) -> Result<usize, SolverError> {
        const MIN_INVERSE_THRESHOLD: f64 = 0.01;
        let need_upgrade = self.numeric_fp32.is_some()
            || self
                .numeric
                .as_ref()
                .is_some_and(|f| f.effective_u < MIN_INVERSE_THRESHOLD);
        if need_upgrade {
            let mat = self.cached_matrix.as_ref().ok_or_else(|| {
                SolverError::InternalError("missing matrix for inverse upgrade".into())
            })?;
            let sym = self.symbolic.as_ref().ok_or_else(|| {
                SolverError::InternalError("missing analysis for inverse upgrade".into())
            })?;
            let upgraded;
            let opts = if self.opts.pivot_threshold < MIN_INVERSE_THRESHOLD {
                upgraded = SolverOptions {
                    pivot_threshold: MIN_INVERSE_THRESHOLD,
                    ..self.opts.clone()
                };
                &upgraded
            } else {
                &self.opts
            };
            // Keep the ordinary refactor's scale and pivot hints intact.
            // Replaying the inverse's stronger pivots on the next IPM step
            // can otherwise change its pivot sequence even at the original u.
            let fac = numeric::multifrontal::factor_known_pattern(
                mat,
                sym,
                opts,
                &self.pool,
                &mut numeric::multifrontal::FactorBufferRecycle::new(),
                true,
            )?;
            if let Some(prev) = self.numeric.replace(fac) {
                self.factor_recycle.stash_numeric(prev);
            }
            self.numeric_fp32 = None;
            self.solve_plan = None;
        }
        let fac = self.numeric.as_ref().ok_or_else(|| {
            SolverError::InternalError("selected inversion requires a numeric factor".into())
        })?;
        let zero_pivots = fac.stats.num_zero_pivots;
        if zero_pivots != 0 {
            return Err(SolverError::SingularMatrix { zero_pivots });
        }
        if fac.stats.num_static_reg != 0 {
            return Err(SolverError::NumericFailure(
                "selected inversion requires an unperturbed factor".into(),
            ));
        }
        Ok(fac.stats.nnz_l)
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
        if let Some(prev) = self.numeric.take()
            && prev.effective_u == self.opts.pivot_threshold
            && self.symbolic.as_ref().is_some_and(|s| s.n == mat.n)
        {
            self.factor_recycle.stash_numeric(prev);
        }
        self.numeric_fp32 = None;
        if self.symbolic.is_none() || self.symbolic.as_ref().unwrap().n != mat.n {
            self.analyze(mat)?;
        } else {
            let sym = self.symbolic.as_ref().unwrap();
            // Exact slice equality avoids hashing the same CSC indices again.
            let pattern_ok = sym.nnz_lower == mat.values.len()
                && self.cached_matrix.as_ref().is_some_and(|c| {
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

        let sym = self.symbolic.as_mut().unwrap();
        sym.finalize_ordering(mat, &self.opts)?;
        let use_fp32 = numeric::fp32::is_mixed_fp32_auto(self.opts.precision_mode)
            && numeric::fp32::is_fp32_worthwhile(sym);

        if use_fp32 {
            self.solve_plan = None;
            match numeric::fp32::factor_multifrontal_f32(mat, sym, &self.opts, &self.pool) {
                Ok(f32_fac) => {
                    self.numeric_fp32 = Some(f32_fac);
                }
                Err(SolverError::NumericFailure(_)) => {
                    let num = numeric::multifrontal::factor_known_pattern(
                        mat,
                        sym,
                        &self.opts,
                        &self.pool,
                        &mut self.factor_recycle,
                        false,
                    )?;
                    self.numeric = Some(num);
                }
                Err(other) => return Err(other),
            }
        } else {
            let num = match numeric::multifrontal::factor_known_pattern(
                mat,
                sym,
                &self.opts,
                &self.pool,
                &mut self.factor_recycle,
                false,
            ) {
                Ok(n) => n,
                Err(e) => {
                    self.solve_plan = None;
                    return Err(e);
                }
            };
            if self.solve_plan.as_mut().is_some_and(|p| !p.rebind(&num)) {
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
        if let Some(prev) = self.numeric.take()
            && prev.effective_u == self.opts.pivot_threshold
        {
            self.factor_recycle.stash_numeric(prev);
        }
        self.numeric_fp32 = None;
        let sym = self.symbolic.as_mut().ok_or_else(|| {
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
        sym.finalize_ordering(cached, &self.opts)?;

        let use_fp32 = numeric::fp32::is_mixed_fp32_auto(self.opts.precision_mode)
            && numeric::fp32::is_fp32_worthwhile(sym);
        if use_fp32 {
            self.solve_plan = None;
            match numeric::fp32::factor_multifrontal_f32(cached, sym, &self.opts, &self.pool) {
                Ok(f32_fac) => {
                    self.numeric_fp32 = Some(f32_fac);
                }
                Err(SolverError::NumericFailure(_)) => {
                    let num = numeric::multifrontal::factor_known_pattern(
                        cached,
                        sym,
                        &self.opts,
                        &self.pool,
                        &mut self.factor_recycle,
                        true,
                    )?;
                    self.numeric = Some(num);
                }
                Err(other) => return Err(other),
            }
        } else {
            let num = match numeric::multifrontal::factor_known_pattern(
                cached,
                sym,
                &self.opts,
                &self.pool,
                &mut self.factor_recycle,
                true,
            ) {
                Ok(n) => n,
                Err(e) => {
                    self.solve_plan = None;
                    return Err(e);
                }
            };
            if self.solve_plan.as_mut().is_some_and(|p| !p.rebind(&num)) {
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
                    if numeric::fp32::fp32_ir_converged(berr, self.opts.ir_tol)
                        && check_solution(rhs, out).is_ok()
                    {
                        f32_fac.data.stats.ir_steps = ir_steps;
                        f32_fac.data.stats.backward_error = berr;
                        f32_fac.data.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
                        return Ok(());
                    } else {
                        need_fp64_fallback = true;
                    }
                } else {
                    out.copy_from_slice(rhs);
                    numeric::fp32::solve_in_place_f32(f32_fac, sym, out);
                    if check_solution(rhs, out).is_ok() {
                        f32_fac.data.stats.ir_steps = 0;
                        f32_fac.data.stats.backward_error = 0.0;
                        f32_fac.data.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
                        return Ok(());
                    }
                    need_fp64_fallback = true;
                }
            }
            if need_fp64_fallback {
                let mat = self.cached_matrix.as_ref().ok_or_else(|| {
                    SolverError::InternalError("cached matrix unavailable for FP64 fallback".into())
                })?;
                let num64 = numeric::multifrontal::factor_known_pattern(
                    mat,
                    sym,
                    &self.opts,
                    &self.pool,
                    &mut self.factor_recycle,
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
            let (ir_steps, berr) = numeric::solve::solve_with_ir_original(
                mat,
                num,
                sym,
                rhs,
                out,
                &self.opts,
                Some((&self.pool, plan)),
                &mut self.solve_ws,
            );
            num.data.stats.ir_steps = ir_steps;
            num.data.stats.backward_error = berr;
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
            num.data.stats.ir_steps = 0;
            num.data.stats.backward_error = 0.0;
        }
        num.data.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        let zero_pivots = num.stats.num_zero_pivots;
        if zero_pivots > 0
            && self.opts.static_reg == 0.0
            && let Some(mat) = self.cached_matrix.as_ref()
        {
            check_singular_solution(mat, out, rhs, zero_pivots, &mut self.solve_ws.y)?;
        }
        check_solution(rhs, out)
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

    /// Reverse-mode differentiation of `A x = b` reusing the cached `LDL^T` factorization.
    ///
    /// Given the forward solution `x` and upstream gradient `grad_x = dL/dx`, computes
    /// `(grad_a_vals, grad_b)` with zero extra factorizations:
    /// - `grad_b = w` solving `A w = grad_x`
    /// - `grad_a_vals` on the cached lower-triangle CSC sparsity pattern:
    ///   - diagonal `(i, i)`: `-w[i] * x[i]`
    ///   - strict lower `(i, j)` (`i > j`): `-(w[i] * x[j] + w[j] * x[i])`
    pub fn backward(
        &mut self,
        x: &[f64],
        grad_x: &[f64],
    ) -> Result<(Vec<f64>, Vec<f64>), SolverError> {
        let mat = self
            .cached_matrix
            .as_ref()
            .ok_or_else(|| SolverError::InternalError("analyze() not called".into()))?;
        let n = mat.n;
        let nnz = mat.values.len();
        let mut grad_a = vec![0.0f64; nnz];
        let mut grad_b = vec![0.0f64; n];
        self.backward_into(x, grad_x, &mut grad_a, &mut grad_b)?;
        Ok((grad_a, grad_b))
    }

    /// Preallocated reverse-mode differentiation of `A x = b` reusing the cached `LDL^T` factor.
    pub fn backward_into(
        &mut self,
        x: &[f64],
        grad_x: &[f64],
        grad_a_vals: &mut [f64],
        grad_b: &mut [f64],
    ) -> Result<(), SolverError> {
        let (n, nnz) = {
            let mat = self
                .cached_matrix
                .as_ref()
                .ok_or_else(|| SolverError::InternalError("analyze() not called".into()))?;
            (mat.n, mat.values.len())
        };
        if self.numeric.is_none() && self.numeric_fp32.is_none() {
            return Err(SolverError::InternalError("factor() not called".into()));
        }
        if x.len() != n || grad_x.len() != n || grad_b.len() != n || grad_a_vals.len() != nnz {
            return Err(SolverError::InvalidDimensions(format!(
                "backward_into length mismatch: x={}, grad_x={}, grad_a={}, grad_b={}, expected n={n}, nnz={nnz}",
                x.len(),
                grad_x.len(),
                grad_a_vals.len(),
                grad_b.len()
            )));
        }
        numeric::multifrontal::validate_finite_values(x)?;
        if n == 0 {
            return Ok(());
        }
        self.solve_into(grad_x, grad_b)?;
        let mat = self.cached_matrix.as_ref().unwrap();
        Self::accumulate_sym_grad_a(mat, x, grad_b, grad_a_vals)
    }

    fn accumulate_sym_grad_a(
        mat: &SymCscMatrix,
        x: &[f64],
        w: &[f64],
        grad_a_vals: &mut [f64],
    ) -> Result<(), SolverError> {
        for j in 0..mat.n {
            let xj = x[j];
            let wj = w[j];
            for p in mat.col_ptr[j]..mat.col_ptr[j + 1] {
                let i = mat.row_idx[p];
                let g = if i == j {
                    -(wj * xj)
                } else {
                    -(w[i] * xj + wj * x[i])
                };
                if !g.is_finite() {
                    return Err(SolverError::NumericFailure(
                        "non-finite matrix gradient in backward".into(),
                    ));
                }
                grad_a_vals[p] = g;
            }
        }
        Ok(())
    }

    /// Concurrent reverse-mode differentiation taking `&self` and caller-owned [`SolveWorkspace`].
    pub(crate) fn backward_with_metrics(
        &self,
        x: Option<&[f64]>,
        grad_x: &[f64],
        grad_a_vals: Option<&mut [f64]>,
        grad_b: &mut [f64],
        ws: &mut SolveWorkspace,
    ) -> Result<(usize, f64), SolverError> {
        let mat = self
            .cached_matrix
            .as_ref()
            .ok_or_else(|| SolverError::InternalError("analyze() not called".into()))?;
        let n = mat.n;
        let nnz = mat.values.len();
        if grad_x.len() != n || grad_b.len() != n {
            return Err(SolverError::InvalidDimensions(
                "backward vector length mismatch".into(),
            ));
        }
        if let Some(ga) = grad_a_vals.as_ref() {
            let xv = x.ok_or_else(|| {
                SolverError::InvalidMatrix(
                    "backward requires x when grad_a_vals is requested".into(),
                )
            })?;
            if xv.len() != n || ga.len() != nnz {
                return Err(SolverError::InvalidDimensions(
                    "backward x or grad_a_vals length mismatch".into(),
                ));
            }
            numeric::multifrontal::validate_finite_values(xv)?;
        }
        let metrics = self.solve_batch_with_metrics(grad_x, grad_b, 1, ws)?;
        if let Some(ga) = grad_a_vals {
            Self::accumulate_sym_grad_a(mat, x.unwrap(), grad_b, ga)?;
        }
        Ok(metrics)
    }

    /// Lock-free, thread-safe concurrent solve taking `&self` and caller-owned [`SolveWorkspace`].
    ///
    /// Multiple threads may invoke this concurrently on a shared `&NativeHslSolver`
    /// with reusable FP64 buffers. Failed mixed refinement may need a temporary
    /// FP64 factor because a shared handle cannot replace its own factor.
    pub fn solve_with_workspace(
        &self,
        rhs: &[f64],
        out: &mut [f64],
        ws: &mut SolveWorkspace,
    ) -> Result<(), SolverError> {
        self.solve_batch_with_workspace(rhs, out, 1, ws)
    }

    /// Check all columns against the original data. Refine only those
    /// that miss the requested target after batched substitution.
    fn finish_batch(
        mat: &SymCscMatrix,
        opts: &SolverOptions,
        num: &NumericFactor,
        sym: &SymbolicAnalysis,
        rhs: &[f64],
        out: &mut [f64],
        ws: &mut SolveWorkspace,
    ) -> Result<(usize, f64), SolverError> {
        let n = sym.n;
        ws.ensure_ir(n, num.stats.max_front_size);
        let norm = ws.original_matrix_norm(mat, num);
        let singular = num.stats.num_zero_pivots > 0 && opts.static_reg == 0.;
        let mut steps = 0;
        let mut worst = 0.0_f64;
        for (b, x) in rhs.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
            let mut err =
                numeric::solve::compute_backward_error(mat, x, b, &mut ws.ax_buf[..n], norm);
            if opts.max_ir_steps > 0
                && (!err.is_finite()
                    || err > opts.ir_tol
                    || (singular && err > SINGULAR_SOLVE_BERR_MAX))
            {
                let (used, berr) =
                    numeric::solve::solve_with_ir_original(mat, num, sym, b, x, opts, None, ws);
                steps = steps.max(used);
                err = if singular {
                    numeric::solve::compute_backward_error(mat, x, b, &mut ws.ax_buf[..n], norm)
                } else {
                    berr
                };
            }
            if singular && !(err <= SINGULAR_SOLVE_BERR_MAX) {
                return Err(SolverError::SingularMatrix {
                    zero_pivots: num.stats.num_zero_pivots,
                });
            }
            check_solution(b, x)?;
            worst = worst.max(err);
        }
        Ok((steps, worst))
    }

    fn solve_shared_fp64(
        &self,
        sym: &SymbolicAnalysis,
        num: &NumericFactor,
        rhs: &[f64],
        out: &mut [f64],
        ws: &mut SolveWorkspace,
    ) -> Result<(usize, f64), SolverError> {
        let metrics = if self.opts.max_ir_steps > 0
            && let Some(mat) = self.cached_matrix.as_ref()
        {
            numeric::solve::solve_with_ir_original(mat, num, sym, rhs, out, &self.opts, None, ws)
        } else {
            out.copy_from_slice(rhs);
            numeric::solve::solve_in_place_ws(num, sym, out, ws);
            (0, 0.0)
        };
        if num.stats.num_zero_pivots > 0
            && self.opts.static_reg == 0.0
            && let Some(mat) = self.cached_matrix.as_ref()
        {
            check_singular_solution(mat, out, rhs, num.stats.num_zero_pivots, &mut ws.y)?;
        }
        check_solution(rhs, out)?;
        Ok(metrics)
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

    /// Concurrent column-major batch solve with caller-owned scratch. For
    /// FP64, check a single batched triangular solve and refine only columns
    /// above the requested tolerance. The factor and its statistics stay shared.
    pub fn solve_batch_with_workspace(
        &self,
        rhs: &[f64],
        out: &mut [f64],
        nrhs: usize,
        ws: &mut SolveWorkspace,
    ) -> Result<(), SolverError> {
        self.solve_batch_with_metrics(rhs, out, nrhs, ws).map(drop)
    }

    // Shared handles publish solve metrics separately from their immutable
    // factors. Report the two maxima independently across the batch.
    fn solve_batch_with_metrics(
        &self,
        rhs: &[f64],
        out: &mut [f64],
        nrhs: usize,
        ws: &mut SolveWorkspace,
    ) -> Result<(usize, f64), SolverError> {
        let sym = self
            .symbolic
            .as_ref()
            .ok_or_else(|| SolverError::InternalError("analyze() not called".into()))?;
        let n = sym.n;
        if n.checked_mul(nrhs) != Some(rhs.len()) || out.len() != rhs.len() {
            return Err(SolverError::InvalidDimensions(
                "batch solve length mismatch".into(),
            ));
        }
        if self.numeric.is_none() && self.numeric_fp32.is_none() {
            return Err(SolverError::InternalError("factor() not called".into()));
        }
        if rhs.is_empty() {
            return Ok((0, 0.0));
        }
        // Validate the entire input before any output is written. If mixed
        // refinement stalls, retry the batch with one shared FP64 factor.
        numeric::multifrontal::validate_finite_values(rhs)?;
        let temporary;
        let num = if let Some(f32_fac) = self.numeric_fp32.as_ref() {
            let mat = self.cached_matrix.as_ref().ok_or_else(|| {
                SolverError::InternalError("missing matrix for mixed solve".into())
            })?;
            let mut steps = 0;
            let mut worst = 0.0_f64;
            let ok = rhs
                .chunks_exact(n)
                .zip(out.chunks_exact_mut(n))
                .all(|(rhs, out)| {
                    let converged = if self.opts.max_ir_steps > 0 {
                        let (used, berr) = numeric::fp32::solve_with_ir_f32(
                            mat, f32_fac, sym, rhs, out, &self.opts,
                        );
                        steps = steps.max(used);
                        worst = worst.max(berr);
                        numeric::fp32::fp32_ir_converged(berr, self.opts.ir_tol)
                    } else {
                        out.copy_from_slice(rhs);
                        numeric::fp32::solve_in_place_f32(f32_fac, sym, out);
                        true
                    };
                    converged && check_solution(rhs, out).is_ok()
                });
            if ok {
                return Ok((steps, worst));
            }
            temporary =
                numeric::multifrontal::factor_multifrontal(mat, sym, &self.opts, &self.pool)?;
            &temporary
        } else {
            self.numeric.as_ref().unwrap()
        };
        let verify = self.opts.max_ir_steps > 0
            || (num.stats.num_zero_pivots > 0 && self.opts.static_reg == 0.);
        ws.try_reserve_solve(num, nrhs, verify)?;
        if nrhs == 1 {
            return self.solve_shared_fp64(sym, num, rhs, out, ws);
        }
        out.copy_from_slice(rhs);
        numeric::solve::solve_batch_in_place_ws(num, sym, out, nrhs, ws);
        if verify {
            let mat = self.cached_matrix.as_ref().ok_or_else(|| {
                SolverError::InternalError("missing matrix for batch refinement".into())
            })?;
            return Self::finish_batch(mat, &self.opts, num, sym, rhs, out, ws);
        }
        for (b, x) in rhs.chunks_exact(n).zip(out.chunks_exact(n)) {
            check_solution(b, x)?;
        }
        Ok((0, 0.0))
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
                // Keep the original right-hand sides intact until all
                // columns converge, so a failed trial can restart in FP64.
                let trial = &mut self.solve_ws.batch_rhs;
                trial.clear();
                trial.try_reserve_exact(expected_len).map_err(|_| {
                    SolverError::OutOfMemory("allocating mixed batch workspace".into())
                })?;
                if self.opts.max_ir_steps > 0
                    && let Some(mat) = self.cached_matrix.as_ref()
                {
                    trial.resize(expected_len, 0.);
                    let mut max_ir_steps_used = 0usize;
                    let mut max_berr = 0.0f64;
                    for k in 0..nrhs {
                        let rhs_k = &rhs_col_major[k * n..(k + 1) * n];
                        let out_k = &mut trial[k * n..(k + 1) * n];
                        let (ir_steps, berr) = numeric::fp32::solve_with_ir_f32(
                            mat, f32_fac, sym, rhs_k, out_k, &self.opts,
                        );
                        if !numeric::fp32::fp32_ir_converged(berr, self.opts.ir_tol)
                            || check_solution(rhs_k, out_k).is_err()
                        {
                            need_fp64_fallback = true;
                            break;
                        }
                        max_ir_steps_used = max_ir_steps_used.max(ir_steps);
                        if berr > max_berr {
                            max_berr = berr;
                        }
                    }
                    if !need_fp64_fallback {
                        rhs_col_major.copy_from_slice(trial);
                        f32_fac.data.stats.ir_steps = max_ir_steps_used;
                        f32_fac.data.stats.backward_error = max_berr;
                        f32_fac.data.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
                        return Ok(());
                    }
                } else {
                    trial.extend_from_slice(rhs_col_major);
                    for col in trial.chunks_exact_mut(n) {
                        numeric::fp32::solve_in_place_f32(f32_fac, sym, col);
                    }
                    if rhs_col_major
                        .chunks_exact(n)
                        .zip(trial.chunks_exact(n))
                        .all(|(b, x)| check_solution(b, x).is_ok())
                    {
                        rhs_col_major.copy_from_slice(trial);
                        f32_fac.data.stats.ir_steps = 0;
                        f32_fac.data.stats.backward_error = 0.0;
                        f32_fac.data.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
                        return Ok(());
                    }
                    need_fp64_fallback = true;
                }
            }
            if need_fp64_fallback {
                let mat = self.cached_matrix.as_ref().ok_or_else(|| {
                    SolverError::InternalError("cached matrix unavailable for FP64 fallback".into())
                })?;
                let num64 = numeric::multifrontal::factor_known_pattern(
                    mat,
                    sym,
                    &self.opts,
                    &self.pool,
                    &mut self.factor_recycle,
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

        let verify = self.opts.max_ir_steps > 0
            || (num.stats.num_zero_pivots > 0 && self.opts.static_reg == 0.);
        self.solve_ws.try_reserve_solve(num, nrhs, verify)?;
        // Iterative refinement needs the original RHS. Reuse this buffer
        // between calls. With refinement off only retain a zero-column flag.
        let mut original = std::mem::take(&mut self.solve_ws.batch_rhs);
        original.clear();
        let size = if verify { expected_len } else { nrhs };
        original.try_reserve_exact(size).map_err(|_| {
            SolverError::OutOfMemory("allocating batch refinement workspace".into())
        })?;
        if verify {
            original.extend_from_slice(rhs_col_major);
        } else {
            original.extend(
                rhs_col_major
                    .chunks_exact(sym.n)
                    .map(|b| if b.iter().all(|&x| x == 0.) { 0. } else { 1. }),
            );
        }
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
        let outcome = if verify {
            let mat = self.cached_matrix.as_ref().ok_or_else(|| {
                SolverError::InternalError("missing matrix for batch refinement".into())
            })?;
            Self::finish_batch(
                mat,
                &self.opts,
                num,
                sym,
                &original,
                rhs_col_major,
                &mut self.solve_ws,
            )
        } else {
            rhs_col_major
                .chunks_exact(sym.n)
                .zip(&original)
                .try_for_each(|(x, b)| check_solution(std::slice::from_ref(b), x))
                .map(|_| (0, 0.0))
        };
        self.solve_ws.batch_rhs = original;
        num.data.stats.solve_ms = t0.elapsed().as_secs_f64() * 1e3;
        (num.data.stats.ir_steps, num.data.stats.backward_error) = outcome?;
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
            assert_eq!(
                singular_solver(ir)
                    .solve_immutable(&[1.0, -1.0])
                    .unwrap_err(),
                err
            );
        }
    }

    #[test]
    fn original_matrix_norm_follows_numeric_factor_across_shared_solves() {
        let a = SymCscMatrix::from_triplets(2, &[0], &[0], &[1e14]).unwrap();
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            ..Default::default()
        });
        let mut ws = SolveWorkspace::new();
        let mut out = [0.; 4];
        s.factor(&a).unwrap();
        s.solve_with_workspace(&[1e14, 0.], &mut out[..2], &mut ws)
            .unwrap();
        s.refactor_values(&[1.]).unwrap();
        let bad = [1., 0., 1., 1.];
        assert_eq!(
            s.solve_batch_with_workspace(&bad, &mut out, 2, &mut ws),
            Err(SolverError::SingularMatrix { zero_pivots: 1 })
        );
        // A public low-level call may deliberately use the factor as
        // a preconditioner for some other input. It cannot change the
        // original-matrix norm associated with this workspace.
        let opts = SolverOptions {
            max_ir_steps: 1,
            ir_tol: 1.0,
            ..Default::default()
        };
        let (_, err) = numeric::solve::solve_with_ir_ws(
            &a,
            s.numeric().unwrap(),
            s.symbolic().unwrap(),
            &[1., 0.],
            &mut out[..2],
            &opts,
            &mut ws,
        );
        assert!(err > 0.99 && err < 1.);
        assert_eq!(
            s.solve_batch_with_workspace(&bad, &mut out, 2, &mut ws),
            Err(SolverError::SingularMatrix { zero_pivots: 1 })
        );
    }

    #[test]
    fn large_finite_norms_do_not_hide_inconsistent_singular_rhs() {
        let mat = SymCscMatrix::from_triplets(2, &[0], &[0], &[1e308]).unwrap();
        let bad = [1e308, 1e307];
        let good = [1e308, 0.];
        let mut ax = [0.; 2];
        let mut low = [0.; 2];
        let x = [1., 0.];
        let berr = numeric::solve::compute_backward_error(&mat, &x, &bad, &mut ax, mat.inf_norm());
        let dd = numeric::solve::compute_backward_error_dd(
            &mat,
            &x,
            &bad,
            &mut ax,
            &mut low,
            mat.inf_norm(),
            1e308,
        );
        assert!((berr - 0.05).abs() < 1e-15 && (dd - 0.05).abs() < 1e-15);

        for max_ir_steps in [0, 2] {
            let mut s = NativeHslSolver::new(SolverOptions {
                num_threads: 1,
                max_ir_steps,
                ..Default::default()
            });
            assert_eq!(s.factor(&mat).unwrap().num_zero_pivots, 1);
            let err = SolverError::SingularMatrix { zero_pivots: 1 };
            assert!((s.solve(&good).unwrap()[0] - 1.).abs() < 1e-14);
            assert_eq!(s.solve(&bad).unwrap_err(), err);
            assert_eq!(s.solve_immutable(&bad).unwrap_err(), err);
            let mut batch = [good[0], good[1], bad[0], bad[1]];
            assert_eq!(s.solve_batch(&mut batch, 2).unwrap_err(), err);
        }
    }

    #[test]
    fn finite_backward_error_when_the_matrix_norm_itself_overflows() {
        let a = SymCscMatrix::from_triplets(2, &[0, 1, 1], &[0, 0, 1], &[1e308, 1e308, -1e308])
            .unwrap();
        let mut ax = [0.; 2];
        assert!(a.inf_norm().is_infinite());
        for t in [1., 1e-200, 1e-308] {
            let b = [5e307 * t, 1e308 * t];
            let x = [0.5 * t, -0.5 * t];
            let berr = numeric::solve::compute_backward_error(&a, &x, &b, &mut ax, a.inf_norm());
            assert!((berr - 0.25).abs() < 1e-14, "{t} {berr}");
        }
    }

    #[test]
    fn solve_plan_recovers_after_a_delayed_front() {
        // Dense independent subtrees share one separator. Only the first
        // pivot loses its diagonal, with no possible local partner.
        let b = 168;
        let n = 12 * b + 1;
        let mut a = SymCscMatrix {
            n,
            col_ptr: vec![0],
            row_idx: Vec::new(),
            values: Vec::new(),
        };
        for j in 0..n - 1 {
            for i in j..(j / b + 1) * b {
                a.row_idx.push(i);
                a.values.push(if j == 0 {
                    0.0
                } else if i == j {
                    4.0
                } else {
                    -0.001
                });
            }
            a.row_idx.push(n - 1);
            a.values.push(if j == 0 { 1.0 } else { 0.01 });
            a.col_ptr.push(a.values.len());
        }
        a.row_idx.push(n - 1);
        a.values.push(-2.0);
        a.col_ptr.push(a.values.len());
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 2,
            ordering: OrderingStrategy::Natural,
            scaling: false,
            ..Default::default()
        });
        let rhs = vec![1.0; n];
        assert!(s.factor(&a).unwrap().num_delayed_pivots > 0);
        s.solve(&rhs).unwrap();
        a.values[0] = 4.0;
        assert_eq!(s.refactor_values(&a.values).unwrap().num_delayed_pivots, 0);
        let x = s.solve(&rhs).unwrap();
        assert!(s.solve_plan.as_ref().unwrap().summary().0);
        let mut ax = vec![0.0; n];
        a.spmv(&x, &mut ax);
        assert!(ax.into_iter().all(|v| (v - 1.0).abs() < 1e-12));
    }

    #[test]
    fn solve_plan_survives_numeric_refactor_and_pivot_changes() {
        let mut a = build_indef_tridiag(2000);
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 2,
            ..Default::default()
        });
        let rhs = vec![1.0; a.n];
        s.factor(&a).unwrap();
        s.solve(&rhs).unwrap();
        for i in 0..a.n {
            a.values[a.col_ptr[i]] *= -1.5;
        }
        s.refactor_values(&a.values).unwrap();
        assert!(
            s.solve_plan
                .as_ref()
                .unwrap()
                .matches_factor(s.numeric().unwrap())
        );
        let x = s.solve(&rhs).unwrap();
        let mut y = vec![0.0; a.n];
        a.spmv(&x, &mut y);
        assert!(y.iter().all(|v| (v - 1.0).abs() < 1e-12));
        s.factor(&a).unwrap();
        assert!(
            s.solve_plan
                .as_ref()
                .unwrap()
                .matches_factor(s.numeric().unwrap())
        );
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
    fn batch_refines_a_cancelling_column_and_reports_the_error() {
        let a = SymCscMatrix::from_lower_csc(2, vec![0, 2, 3], vec![0, 1, 1], vec![1e-8, 1., 1.])
            .unwrap();
        let mut s = NativeHslSolver::new(SolverOptions {
            num_threads: 1,
            scaling: false,
            ordering: OrderingStrategy::Natural,
            pivot_threshold: 1e-10,
            ir_tol: 1e-14,
            ..Default::default()
        });
        s.factor(&a).unwrap();
        let rhs = [0., 0., 1.23456789012345, 0.2];
        let mut x = rhs;
        s.solve_batch(&mut x, 2).unwrap();
        let stats = s.stats().unwrap();
        assert!(stats.ir_steps > 0, "{stats:?} {x:?}");
        assert!(stats.backward_error <= 1e-14);
        assert_eq!(&x[..2], &[0., 0.]);
        let mut b = [0.; 2];
        a.spmv(&x[2..], &mut b);
        assert!((b[0] - rhs[2]).abs() < 1e-14 && (b[1] - rhs[3]).abs() < 1e-14);
        let mut ws = SolveWorkspace::new();
        assert!(matches!(
            ws.try_reserve_solve(s.numeric().unwrap(), usize::MAX, true),
            Err(SolverError::OutOfMemory(_))
        ));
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

        let mut ws = SolveWorkspace::new();
        let mut output = vec![2.0; rhs_upgrade.len()];
        let mut invalid = rhs_upgrade.clone();
        invalid[n] = f64::NAN;
        assert!(matches!(
            solver2.solve_batch_with_workspace(&invalid, &mut output, nrhs, &mut ws),
            Err(SolverError::NonFiniteInput(_))
        ));
        assert!(output.iter().all(|&x| x == 2.0));
        solver2
            .solve_batch_with_workspace(&rhs_upgrade, &mut output, nrhs, &mut ws)
            .unwrap();
        assert!(solver2.numeric_fp32.is_some() && solver2.numeric.is_none());
        assert!(
            output
                .iter()
                .zip(&x_expected)
                .all(|(x, y)| (x - y).abs() < 1e-11)
        );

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
