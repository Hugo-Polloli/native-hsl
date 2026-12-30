//! Native sparse complex symmetric `LDL^T` and Hermitian `LDL^H`.
//!
//! The real symbolic analysis orders the undirected graph. Numeric storage,
//! updates and solves operate directly on complex numbers. No real embedding
//! or global dense matrix is formed.
//!
//! ```
//! use native_hsl::{Complex64 as C, ComplexCscMatrix, ComplexMatrixType, ComplexSolver, SolverOptions};
//! let i = C::new(0., 1.);
//! let a = ComplexCscMatrix::from_lower_csc(2, vec![0, 1, 1], vec![1], vec![i])?;
//! for (kind, expected) in [(ComplexMatrixType::Symmetric, -i), (ComplexMatrixType::Hermitian, i)] {
//!     let mut s = ComplexSolver::new(kind, SolverOptions { num_threads: 1, ..Default::default() })?;
//!     s.factor(&a)?;
//!     assert_eq!(s.solve(&[C::ONE, C::ZERO])?, vec![C::ZERO, expected]);
//! }
//! # Ok::<(), native_hsl::SolverError>(())
//! ```

mod factor;
mod scalar;
mod selected;

use crate::{
    Inertia, PivotStrategy, PrecisionMode, SolverError, SolverOptions, SymCscMatrix,
    SymbolicAnalysis, symbolic,
};
use factor::Factor;
pub use scalar::Complex64;
type C = Complex64;

/// Symmetry of the matrix supplied in lower-triangular CSC form.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[repr(i32)]
pub enum ComplexMatrixType {
    /// A = A^T. The diagonal may have an imaginary component.
    Symmetric = 6,
    /// A = A^H. All diagonal values must be real.
    Hermitian = -4,
}

impl TryFrom<i32> for ComplexMatrixType {
    type Error = SolverError;
    fn try_from(value: i32) -> Result<Self, Self::Error> {
        match value {
            6 => Ok(Self::Symmetric),
            -4 => Ok(Self::Hermitian),
            _ => Err(SolverError::InvalidMatrix(format!(
                "unsupported complex matrix type {value}"
            ))),
        }
    }
}

#[inline]
fn star<const H: bool>(v: C) -> C {
    if H { v.conj() } else { v }
}

/// Zero-based lower CSC. Row indices must be strictly increasing in each column.
#[derive(Clone, Debug)]
pub struct ComplexCscMatrix {
    pub n: usize,
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<C>,
}

fn magnitudes(values: &[C]) -> Result<Vec<f64>, SolverError> {
    values
        .iter()
        .enumerate()
        .map(|(i, z)| {
            if z.is_finite() {
                Ok(z.maxabs())
            } else {
                Err(SolverError::NonFiniteInput(format!(
                    "non-finite complex entry {i}"
                )))
            }
        })
        .collect()
}

impl ComplexCscMatrix {
    pub fn from_lower_csc(
        n: usize,
        col_ptr: Vec<usize>,
        row_idx: Vec<usize>,
        values: Vec<C>,
    ) -> Result<Self, SolverError> {
        let pattern = SymCscMatrix::from_lower_csc(n, col_ptr, row_idx, magnitudes(&values)?)?;
        Ok(Self {
            n,
            col_ptr: pattern.col_ptr,
            row_idx: pattern.row_idx,
            values,
        })
    }
}

/// Inertia is defined only for the Hermitian factorization.
#[derive(Clone, Debug, Default)]
pub struct ComplexStats {
    pub n: usize,
    pub nnz_l: usize,
    pub num_supernodes: usize,
    pub max_front_size: usize,
    pub num_2x2_pivots: usize,
    pub num_delayed_pivots: usize,
    pub inertia: Option<Inertia>,
}

struct Analysis {
    symbolic: SymbolicAnalysis,
    col_ptr: Vec<usize>,
    row_idx: Vec<usize>,
}

/// Sparse direct complex solver. The numeric kernel is currently sequential;
/// the configured thread count applies to graph ordering.
pub struct ComplexSolver {
    kind: ComplexMatrixType,
    opts: SolverOptions,
    analysis: Option<Analysis>,
    numeric: Option<Factor>,
}

impl ComplexSolver {
    /// Requires FP64, `PivotStrategy::Aptp`, and zero static regularization.
    /// Checks multipliers before each update and delays unstable columns.
    /// The numeric phase runs on one thread.
    pub fn new(kind: ComplexMatrixType, opts: SolverOptions) -> Result<Self, SolverError> {
        opts.validate()?;
        if opts.precision_mode != PrecisionMode::Fp64
            || opts.static_reg != 0.0
            || opts.pivot_strategy != PivotStrategy::Aptp
        {
            return Err(SolverError::InvalidMatrix(
                "complex LDL requires FP64, Aptp and static_reg = 0".into(),
            ));
        }
        Ok(Self {
            kind,
            opts,
            analysis: None,
            numeric: None,
        })
    }

    /// Analyze a new pattern or reuse the same symbolic tree on matching CSC.
    /// A failed attempt invalidates the numeric factor (and any prior symbolic
    /// pattern if re-analysis fails). Once analysis has succeeded, a corrected
    /// value array can be supplied to `refactor_values`.
    pub fn factor(&mut self, a: &ComplexCscMatrix) -> Result<&ComplexStats, SolverError> {
        self.numeric = None;
        if !self.analysis.as_ref().is_some_and(|s| {
            s.symbolic.n == a.n && s.col_ptr == a.col_ptr && s.row_idx == a.row_idx
        }) {
            self.analysis = None;
            let pattern = SymCscMatrix::from_lower_csc(
                a.n,
                a.col_ptr.clone(),
                a.row_idx.clone(),
                magnitudes(&a.values)?,
            )?;
            let symbolic = symbolic::analyze(&pattern, &self.opts)?;
            self.analysis = Some(Analysis {
                symbolic,
                col_ptr: pattern.col_ptr,
                row_idx: pattern.row_idx,
            });
        }
        self.refactor_values(&a.values)
    }

    pub(crate) fn clear_analysis(&mut self) {
        self.analysis = None;
        self.numeric = None;
    }

    /// Recheck the new numerical values, retaining only the symbolic pattern on failure.
    pub fn refactor_values(&mut self, values: &[C]) -> Result<&ComplexStats, SolverError> {
        self.numeric = None;
        let s = self
            .analysis
            .as_ref()
            .ok_or_else(|| SolverError::InternalError("complex factor() not called".into()))?;
        if values.len() != s.row_idx.len() {
            return Err(SolverError::InvalidDimensions(
                "complex values length mismatch".into(),
            ));
        }
        let f = match self.kind {
            ComplexMatrixType::Symmetric => factor::factor::<false>(s, values, &self.opts),
            ComplexMatrixType::Hermitian => factor::factor::<true>(s, values, &self.opts),
        }?;
        Ok(&self.numeric.insert(f).stats)
    }

    pub fn stats(&self) -> Option<&ComplexStats> {
        self.numeric.as_ref().map(|f| &f.stats)
    }

    /// Return the diagonal of `A^-1` in original variable order, preserving the
    /// configured complex symmetric (`A = A^T`) or Hermitian (`A = A^H`) convention.
    ///
    /// Traverses the numeric elimination tree once via the block Takahashi recurrence.
    pub fn inv_diag(&self) -> Result<Vec<C>, SolverError> {
        let f = self.numeric.as_ref().ok_or_else(|| {
            SolverError::InternalError(
                "complex selected inversion requires a numeric factor".into(),
            )
        })?;
        let s = self.analysis.as_ref().unwrap();
        match self.kind {
            ComplexMatrixType::Symmetric => selected::diagonal::<false>(f, &s.symbolic),
            ComplexMatrixType::Hermitian => selected::diagonal::<true>(f, &s.symbolic),
        }
    }

    /// Compute the selected entries of `A^-1` on the structural pattern of the
    /// numeric panels of `L + L^*`, including fill, explicit zeros and 2x2 pivot
    /// partners. Returns sorted, zero-based lower CSC in original variable order.
    ///
    /// Entries outside the returned pattern are unknown.
    pub fn selected_inv(&self) -> Result<ComplexCscMatrix, SolverError> {
        let f = self.numeric.as_ref().ok_or_else(|| {
            SolverError::InternalError(
                "complex selected inversion requires a numeric factor".into(),
            )
        })?;
        let s = self.analysis.as_ref().unwrap();
        match self.kind {
            ComplexMatrixType::Symmetric => selected::sparse::<false>(f, &s.symbolic),
            ComplexMatrixType::Hermitian => selected::sparse::<true>(f, &s.symbolic),
        }
    }

    /// Reverse-mode differentiation of `A x = b` for a real-valued loss `L(x)`,
    /// reusing the existing complex factorization with zero extra factorizations.
    ///
    /// Uses the Euclidean / PyTorch Wirtinger gradient convention:
    /// `grad_z = dL/d(Re z) + i * dL/d(Im z)`, so `dL = Re(grad_z^H * dz)`.
    /// Returns `(grad_a_vals, grad_b)` on the analyzed lower-triangle CSC pattern.
    pub fn backward(&self, x: &[C], grad_x: &[C]) -> Result<(Vec<C>, Vec<C>), SolverError> {
        let f = self.numeric.as_ref().ok_or_else(|| {
            SolverError::InternalError("complex backward() requires a numeric factor".into())
        })?;
        let s = self.analysis.as_ref().unwrap();
        let mut grad_a = vec![C::ZERO; s.row_idx.len()];
        let mut grad_b = vec![C::ZERO; f.stats.n];
        self.backward_into(x, grad_x, &mut grad_a, &mut grad_b)?;
        Ok((grad_a, grad_b))
    }

    /// Preallocated reverse-mode differentiation of `A x = b` into `grad_a_vals` and `grad_b`.
    ///
    /// - Solves `A^H w = grad_x` reusing the cached `LDL^T` or `LDL^H` factors.
    /// - Writes `grad_b = w`.
    /// - Writes `grad_a_vals` on the analyzed lower-triangle CSC pattern:
    ///   - Symmetric (`A = A^T`): diagonal `-w_i * conj(x_i)`, strict lower `-(w_i * conj(x_j) + w_j * conj(x_i))`
    ///   - Hermitian (`A = A^H`): diagonal `Re(-w_i * conj(x_i))`, strict lower `-(w_i * conj(x_j) + conj(w_j) * x_i)`
    pub fn backward_into(
        &self,
        x: &[C],
        grad_x: &[C],
        grad_a_vals: &mut [C],
        grad_b: &mut [C],
    ) -> Result<(), SolverError> {
        self.backward_optional(Some(x), grad_x, Some(grad_a_vals), Some(grad_b))
    }

    pub(crate) fn backward_optional(
        &self,
        x: Option<&[C]>,
        grad_x: &[C],
        grad_a_vals: Option<&mut [C]>,
        grad_b: Option<&mut [C]>,
    ) -> Result<(), SolverError> {
        let f = self.numeric.as_ref().ok_or_else(|| {
            SolverError::InternalError("complex backward_into() requires a numeric factor".into())
        })?;
        let s = self.analysis.as_ref().unwrap();
        let n = f.stats.n;
        let nnz = s.row_idx.len();
        if grad_x.len() != n {
            return Err(SolverError::InvalidDimensions(format!(
                "complex backward grad_x length {} != n={n}",
                grad_x.len()
            )));
        }
        if let Some(gb) = grad_b.as_deref()
            && gb.len() != n
        {
            return Err(SolverError::InvalidDimensions(format!(
                "complex backward grad_b length {} != n={n}",
                gb.len()
            )));
        }
        if let Some(ga) = grad_a_vals.as_deref() {
            if ga.len() != nnz {
                return Err(SolverError::InvalidDimensions(format!(
                    "complex backward grad_a length {} != nnz={nnz}",
                    ga.len()
                )));
            }
            let x_slice = x.ok_or_else(|| {
                SolverError::InvalidDimensions(
                    "complex backward requires x when grad_a_vals is requested".into(),
                )
            })?;
            if x_slice.len() != n {
                return Err(SolverError::InvalidDimensions(format!(
                    "complex backward x length {} != n={n}",
                    x_slice.len()
                )));
            }
            if x_slice.iter().any(|z| !z.is_finite()) {
                return Err(SolverError::NonFiniteInput(
                    "non-finite x in complex backward".into(),
                ));
            }
        }
        if grad_x.iter().any(|z| !z.is_finite()) {
            return Err(SolverError::NonFiniteInput(
                "non-finite grad_x in complex backward".into(),
            ));
        }
        if n == 0 {
            return Ok(());
        }
        let w = match self.kind {
            ComplexMatrixType::Hermitian => self.solve(grad_x)?,
            ComplexMatrixType::Symmetric => {
                // A = A^T => A^H w = grad_x <=> A conj(w) = conj(grad_x).
                let conj_g: Vec<C> = grad_x.iter().map(|z| z.conj()).collect();
                let mut u = self.solve(&conj_g)?;
                for z in &mut u {
                    *z = z.conj();
                }
                u
            }
        };
        if let Some(ga) = grad_a_vals {
            let x_slice = x.unwrap();
            for j in 0..n {
                let xj = x_slice[j];
                let xj_conj = xj.conj();
                let wj = w[j];
                for p in s.col_ptr[j]..s.col_ptr[j + 1] {
                    let i = s.row_idx[p];
                    let g = match self.kind {
                        ComplexMatrixType::Symmetric => {
                            if i == j {
                                -(wj * xj_conj)
                            } else {
                                -(w[i] * xj_conj + wj * x_slice[i].conj())
                            }
                        }
                        ComplexMatrixType::Hermitian => {
                            if i == j {
                                C::new(-(wj * xj_conj).re, 0.0)
                            } else {
                                -(w[i] * xj_conj + wj.conj() * x_slice[i])
                            }
                        }
                    };
                    if !g.is_finite() {
                        return Err(SolverError::NumericFailure(
                            "non-finite matrix gradient in complex backward".into(),
                        ));
                    }
                    ga[p] = g;
                }
            }
        }
        if let Some(gb) = grad_b {
            gb.copy_from_slice(&w);
        }
        Ok(())
    }

    /// Solve one column. With refinement enabled, a componentwise
    /// backward error above `max(ir_tol, 1e-6)` signals numeric failure.
    pub fn solve(&self, rhs: &[C]) -> Result<Vec<C>, SolverError> {
        self.solve_batch(rhs, 1)
    }

    /// Solve a column-major n by nrhs right-hand side. Every column
    /// receives the same checks as [Self::solve].
    pub fn solve_batch(&self, rhs: &[C], nrhs: usize) -> Result<Vec<C>, SolverError> {
        let f = self.numeric.as_ref().ok_or_else(|| {
            SolverError::InternalError("complex numeric factor unavailable".into())
        })?;
        let s = self.analysis.as_ref().unwrap();
        let n = f.stats.n;
        if n.checked_mul(nrhs) != Some(rhs.len()) {
            return Err(SolverError::InvalidDimensions(
                "complex RHS length mismatch".into(),
            ));
        }
        if rhs.iter().any(|z| !z.is_finite()) {
            return Err(SolverError::NonFiniteInput("non-finite complex RHS".into()));
        }
        if rhs.is_empty() {
            return Ok(Vec::new());
        }
        match self.kind {
            ComplexMatrixType::Symmetric => f.solve::<false>(s, rhs, &self.opts),
            ComplexMatrixType::Hermitian => f.solve::<true>(s, rhs, &self.opts),
        }
    }
}
