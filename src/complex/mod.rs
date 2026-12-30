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

/// Sparse direct complex solver. The alpha numeric kernel is sequential.
/// The configured thread count applies to graph ordering.
pub struct ComplexSolver {
    kind: ComplexMatrixType,
    opts: SolverOptions,
    analysis: Option<Analysis>,
    numeric: Option<Factor>,
}

impl ComplexSolver {
    /// The alpha accepts FP64, `PivotStrategy::Aptp` and zero static
    /// regularization. It checks the multipliers before each update and
    /// delays unstable columns. The numeric phase runs on one thread.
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
    /// A failed attempt invalidates the numeric factor. Once analysis has
    /// succeeded, a corrected value array can be supplied to `refactor_values`.
    pub fn factor(&mut self, a: &ComplexCscMatrix) -> Result<&ComplexStats, SolverError> {
        self.numeric = None;
        if !self.analysis.as_ref().is_some_and(|s| {
            s.symbolic.n == a.n && s.col_ptr == a.col_ptr && s.row_idx == a.row_idx
        }) {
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
