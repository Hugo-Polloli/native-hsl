"""SciPy-compatible drop-in API for `native-hsl`.

Provides:
- `SuperLDLT`: drop-in counterpart to `scipy.sparse.linalg.SuperLU`
- `spldlt(A, ...)`: symmetric indefinite multifrontal LDL^T factorization
- `factorized_sym(A, ...)`: counterpart to `scipy.sparse.linalg.factorized`
- `spsolve_sym(A, b, ...)`: counterpart to `scipy.sparse.linalg.spsolve`
"""

from __future__ import annotations

import os
import time
import warnings
from typing import Any, Callable, Dict, Literal, Optional, Tuple, Union

import numpy as np
from numpy.typing import ArrayLike, NDArray
import scipy.sparse as sp

try:
    from .native_hsl import (
        Inertia,
        NativeHslError,
        NativeHslSolver,
        SolverStats,
    )
except ImportError:
    from native_hsl import (  # type: ignore[no-redef]
        Inertia,
        NativeHslError,
        NativeHslSolver,
        SolverStats,
    )

UploMode = Literal["auto", "L", "U"]
SparseInput = Union[sp.spmatrix, sp.sparray, NDArray[Any]]

# Map scipy.sparse.linalg.splu permc_spec strings to native-hsl ordering strategies
_PERMC_SPEC_MAP: Dict[str, str] = {
    "NATURAL": "natural",
    "MMD_ATA": "amd",
    "MMD_AT_PLUS_A": "amd",
    "COLAMD": "amd",
    "AMD": "amd",
    "ND": "nd",
    "NESTED_DISSECTION": "nd",
    "METIS": "nd",
    "AUTO": "auto",
}


def _normalize_uplo(uplo: str) -> str:
    if not isinstance(uplo, str):
        raise ValueError(f"uplo must be 'auto', 'L', or 'U', got {uplo!r}")
    key = uplo.strip().upper()
    if key == "AUTO":
        return "auto"
    if key in ("L", "LOWER"):
        return "L"
    if key in ("U", "UPPER"):
        return "U"
    raise ValueError(f"Invalid uplo={uplo!r}; expected 'auto', 'L', or 'U'")


def _extract_lower_csc(
    A: SparseInput,
    *,
    uplo: str = "auto",
    check_symmetry: bool = False,
    sym_tol: float = 1e-12,
) -> Tuple[int, NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    """Convert any SciPy sparse matrix/array (or 2D dense ndarray) into canonical
    0-based lower-triangle CSC buffers `(n, col_ptr, row_idx, values)`.

    - Accepts `csc_matrix`, `csr_matrix`, `coo_matrix`, `csc_array`, `csr_array`,
      `coo_array`, `bsr_*`, `lil_*`, `dok_*`, `dia_*`, and 2D dense arrays.
    - Sums duplicate entries before triangle extraction so COO FEM assembly
      works properly without double-counting off-diagonals of full symmetric inputs.
    - Does not mutate caller's input matrix.
    """
    uplo_norm = _normalize_uplo(uplo)

    if sp.issparse(A):
        if A.ndim != 2:
            raise ValueError(f"expected 2-D sparse matrix, got ndim={A.ndim}")
        nrows, ncols = A.shape
        if nrows != ncols:
            raise ValueError(f"expected square matrix, got shape {A.shape}")
        if nrows == 0:
            raise ValueError("matrix must be non-empty (shape (0, 0) is invalid)")
        if np.iscomplexobj(A):
            raise TypeError(
                f"native-hsl only supports real symmetric matrices, got dtype {A.dtype}"
            )
        n = int(nrows)

        # Fast path for CSR when uplo == 'U': CSR of A is CSC of A.T, so
        # reading j >= i directly gives triu(A).T without a transpose.
        if A.format == "csr" and uplo_norm == "U":
            csr = A if A.has_canonical_format else A.copy()
            if not csr.has_canonical_format:
                csr.sum_duplicates()
                csr.sort_indices()
            indptr = csr.indptr
            indices = csr.indices
            data = csr.data
            return _filter_lower_from_canonical_csc(n, indptr, indices, data)

        if A.format == "csc":
            if A.has_canonical_format:
                csc = A
            else:
                csc = A.copy()
                csc.sum_duplicates()
                csc.sort_indices()
        else:
            csc = A.tocsc()
            if not csc.has_canonical_format:
                csc.sum_duplicates()
                csc.sort_indices()
    elif isinstance(A, np.ndarray):
        if A.ndim != 2 or A.shape[0] != A.shape[1]:
            raise ValueError(f"expected square 2-D matrix, got shape {A.shape}")
        if A.shape[0] == 0:
            raise ValueError("matrix must be non-empty (shape (0, 0) is invalid)")
        if np.iscomplexobj(A):
            raise TypeError(
                f"native-hsl only supports real symmetric matrices, got dtype {A.dtype}"
            )
        n = int(A.shape[0])
        csc = sp.csc_array(A, dtype=np.float64)
        if not csc.has_canonical_format:
            csc.sum_duplicates()
            csc.sort_indices()
    else:
        raise TypeError(
            f"expected a scipy.sparse matrix/array or 2-D ndarray, got {type(A).__name__}"
        )

    indptr = csc.indptr
    indices = csc.indices
    data = csc.data
    nnz = int(indices.size)
    if nnz == 0:
        return (
            n,
            np.zeros(n + 1, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )

    col_counts = np.diff(indptr)
    col_idx = np.repeat(np.arange(n, dtype=np.int64), col_counts)
    has_strict_upper = bool(np.any(indices < col_idx))
    has_strict_lower = bool(np.any(indices > col_idx))

    if check_symmetry and has_strict_lower and has_strict_upper:
        diff = csc - csc.T
        if diff.nnz > 0:
            max_diff = float(np.max(np.abs(diff.data)))
            scale = max(1.0, float(np.max(np.abs(data))))
            if max_diff > sym_tol * scale:
                raise ValueError(
                    f"Matrix is not symmetric: max|A - A.T| = {max_diff:.3e} "
                    f"(scale={scale:.3e}, tol={sym_tol:.1e})"
                )

    use_upper = uplo_norm == "U" or (
        uplo_norm == "auto" and not has_strict_lower and has_strict_upper
    )
    if use_upper:
        if not has_strict_lower:
            # Pure upper triangle -> transpose once into lower CSC
            lower_csc = csc.T.tocsc()
            if not lower_csc.has_canonical_format:
                lower_csc.sum_duplicates()
                lower_csc.sort_indices()
            return (
                n,
                np.ascontiguousarray(lower_csc.indptr, dtype=np.int64),
                np.ascontiguousarray(lower_csc.indices, dtype=np.int64),
                np.ascontiguousarray(lower_csc.data, dtype=np.float64),
            )
        # Full matrix with explicit uplo='U': keep upper triangle and transpose
        mask = indices <= col_idx
        u_rows = indices[mask]
        u_vals = data[mask]
        u_counts = np.bincount(col_idx[mask], minlength=n)
        u_indptr = np.empty(n + 1, dtype=np.int64)
        u_indptr[0] = 0
        np.cumsum(u_counts, out=u_indptr[1:])
        upper_csc = sp.csc_array((u_vals, u_rows, u_indptr), shape=(n, n))
        lower_csc = upper_csc.T.tocsc()
        if not lower_csc.has_canonical_format:
            lower_csc.sum_duplicates()
            lower_csc.sort_indices()
        return (
            n,
            np.ascontiguousarray(lower_csc.indptr, dtype=np.int64),
            np.ascontiguousarray(lower_csc.indices, dtype=np.int64),
            np.ascontiguousarray(lower_csc.data, dtype=np.float64),
        )

    # Lower triangle path
    if not has_strict_upper:
        # Already strictly lower-triangular in canonical CSC: zero masking work
        return (
            n,
            np.ascontiguousarray(indptr, dtype=np.int64),
            np.ascontiguousarray(indices, dtype=np.int64),
            np.ascontiguousarray(data, dtype=np.float64),
        )

    mask = indices >= col_idx
    l_rows = np.ascontiguousarray(indices[mask], dtype=np.int64)
    l_vals = np.ascontiguousarray(data[mask], dtype=np.float64)
    l_counts = np.bincount(col_idx[mask], minlength=n)
    l_indptr = np.empty(n + 1, dtype=np.int64)
    l_indptr[0] = 0
    np.cumsum(l_counts, out=l_indptr[1:])
    return n, l_indptr, l_rows, l_vals


def _filter_lower_from_canonical_csc(
    n: int,
    indptr: NDArray[Any],
    indices: NDArray[Any],
    data: NDArray[Any],
) -> Tuple[int, NDArray[np.int64], NDArray[np.int64], NDArray[np.float64]]:
    if indices.size == 0:
        return (
            n,
            np.zeros(n + 1, dtype=np.int64),
            np.empty(0, dtype=np.int64),
            np.empty(0, dtype=np.float64),
        )
    col_counts = np.diff(indptr)
    col_idx = np.repeat(np.arange(n, dtype=np.int64), col_counts)
    mask = indices >= col_idx
    if bool(np.all(mask)):
        return (
            n,
            np.ascontiguousarray(indptr, dtype=np.int64),
            np.ascontiguousarray(indices, dtype=np.int64),
            np.ascontiguousarray(data, dtype=np.float64),
        )
    l_rows = np.ascontiguousarray(indices[mask], dtype=np.int64)
    l_vals = np.ascontiguousarray(data[mask], dtype=np.float64)
    l_counts = np.bincount(col_idx[mask], minlength=n)
    l_indptr = np.empty(n + 1, dtype=np.int64)
    l_indptr[0] = 0
    np.cumsum(l_counts, out=l_indptr[1:])
    return n, l_indptr, l_rows, l_vals


class SuperLDLT:
    """Factored symmetric indefinite sparse matrix `P A P^T = L D L^T`.

    Drop-in counterpart to `scipy.sparse.linalg.SuperLU`, backed by `native-hsl`.
    Supports deterministic resource release via the context manager protocol
    (`with spldlt(A) as lu:`) or `.close()`.
    """

    def __init__(
        self,
        solver: NativeHslSolver,
        n: int,
        stats: SolverStats,
        *,
        uplo: str = "auto",
        pattern_col_ptr: Optional[NDArray[np.int64]] = None,
        pattern_row_idx: Optional[NDArray[np.int64]] = None,
    ) -> None:
        self._solver = solver
        self._n = int(n)
        self._stats = stats
        self._uplo = uplo
        self._pattern_col_ptr = pattern_col_ptr
        self._pattern_row_idx = pattern_row_idx

    @property
    def shape(self) -> Tuple[int, int]:
        """Shape `(n, n)` of the factored matrix (matches `SuperLU.shape`)."""
        return (self._n, self._n)

    @property
    def nnz(self) -> int:
        """Number of nonzeros in the factor `L` (matches `SuperLU.nnz`)."""
        return int(self.stats["nnz_l"])

    @property
    def inertia(self) -> Inertia:
        """Matrix inertia `Inertia(positive, negative, zero)`."""
        return self.stats["inertia"]

    @property
    def stats(self) -> SolverStats:
        """Latest factorization/solve statistics (dict with attribute access)."""
        if self._stats is None:
            self._stats = self._solver.stats()
        return self._stats.copy()

    @property
    def closed(self) -> bool:
        """True once the underlying native handle has been released."""
        return self._solver.closed

    def close(self) -> None:
        """Release the underlying native solver handle (idempotent)."""
        self._solver.close()

    def __enter__(self) -> "SuperLDLT":
        if self.closed:
            raise RuntimeError("Cannot enter context on a closed SuperLDLT instance")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __repr__(self) -> str:
        # A failed refactor invalidates cached statistics. A repr must
        # neither consult a closed handle nor clear a native diagnostic.
        if self._stats is None:
            state = "closed" if self.closed else "unfactored"
            return f"<SuperLDLT shape={self.shape} [{state}]>"
        state = "closed" if self.closed else "open"
        return (
            f"<SuperLDLT shape={self.shape} nnz={self.nnz} "
            f"inertia={tuple(self.inertia)} [{state}]>"
        )

    def _solve_real_1d_or_2d(self, b: NDArray[np.float64]) -> NDArray[np.float64]:
        n = self._n
        if b.ndim == 1:
            if b.shape[0] != n:
                raise ValueError(
                    f"rhs has incompatible shape {b.shape} for matrix of shape {(n, n)}"
                )
            sol = np.empty(n, dtype=np.float64)
            self._solver.solve_vec_into(b, sol)
            return sol

        if b.ndim == 2:
            if b.shape[0] != n:
                raise ValueError(
                    f"rhs has incompatible shape {b.shape} for matrix of shape {(n, n)}"
                )
            sol, _ = self._solver.solve_batch(b)
            return sol

        raise ValueError(
            f"rhs must be a 1-D or 2-D array, got shape {b.shape} (ndim={b.ndim})"
        )

    def solve(
        self, rhs: ArrayLike, trans: Literal["N", "T", "H"] = "N"
    ) -> NDArray[Any]:
        """Solve `A x = rhs` for 1D `(n,)` or 2D `(n, k)` right-hand sides.

        Matches `scipy.sparse.linalg.SuperLU.solve(rhs, trans='N')`.
        Since `A` is real symmetric, `trans` in `{'N', 'T', 'H'}` solves the same
        linear system. Complex right-hand sides are supported by solving real and
        imaginary parts separately.
        """
        if self.closed:
            raise RuntimeError("SuperLDLT solver has already been closed")
        if not isinstance(trans, str) or trans.upper() not in ("N", "T", "H"):
            raise ValueError(f"trans must be 'N', 'T', or 'H', got {trans!r}")

        b_arr = np.asarray(rhs)
        if b_arr.ndim not in (1, 2):
            raise ValueError(
                f"rhs must be a 1-D or 2-D array, got shape {b_arr.shape}"
            )
        if b_arr.shape[0] != self._n:
            raise ValueError(
                f"rhs has incompatible shape {b_arr.shape} for matrix of shape {self.shape}"
            )

        t0 = time.perf_counter()
        if np.iscomplexobj(b_arr):
            # One batch keeps a single factor snapshot and reports the
            # worst refinement statistics over both components of every RHS.
            k = 1 if b_arr.ndim == 1 else b_arr.shape[1]
            parts = np.empty((self._n, 2 * k), dtype=np.float64, order="F")
            parts[:, :k] = b_arr.real.reshape(self._n, k)
            parts[:, k:] = b_arr.imag.reshape(self._n, k)
            self._solver.solve_batch(parts, out=parts)
            result: NDArray[Any] = np.empty(b_arr.shape, dtype=np.complex128, order="F")
            result.real[...] = parts[:, :k].reshape(b_arr.shape)
            result.imag[...] = parts[:, k:].reshape(b_arr.shape)
        else:
            b_real = np.asarray(b_arr, dtype=np.float64)
            result = self._solve_real_1d_or_2d(b_real)

        total_solve_ms = (time.perf_counter() - t0) * 1e3
        if b_arr.ndim == 1 or b_arr.shape[1] > 0:
            latest = self._solver.stats()
            latest["convert_ms"] = (self._stats or {}).get("convert_ms", 0.0)
            latest["solve_total_ms"] = total_solve_ms
            self._stats = latest
        return result

    def inv_diag(self) -> NDArray[np.float64]:
        """Diagonal of the inverse in original variable order."""
        return self._solver.inv_diag()

    def backward(
        self, x: ArrayLike, grad_x: ArrayLike
    ) -> Tuple[sp.csc_matrix, NDArray[np.float64]]:
        """Reverse-mode differentiation of `A x = b` reusing the cached `LDL^T` factor.

        Returns `(grad_A, grad_b)` where `grad_A` is a lower-triangle `csc_matrix`
        matching the factored pattern (with off-diagonal entries `-(w_i x_j + w_j x_i)`
        accounting for symmetric perturbation `A_ij = A_ji`).
        """
        if self.closed:
            raise RuntimeError("SuperLDLT solver has already been closed")
        grad_a_vals, grad_b = self._solver.backward(x, grad_x)
        if self._pattern_col_ptr is None or self._pattern_row_idx is None:
            raise RuntimeError("SuperLDLT pattern unavailable for backward()")
        grad_a = sp.csc_matrix(
            (grad_a_vals, self._pattern_row_idx.copy(), self._pattern_col_ptr.copy()),
            shape=self.shape,
        )
        return grad_a, grad_b

    def selected_inv(self) -> sp.csc_matrix:
        """Symmetric CSC of known inverse entries. Missing positions are unknown.

        Preserve explicit zeros on the structural pattern in both triangles.
        """
        ptr, rows, data = self._solver.selected_inv()
        lower = sp.csc_matrix((data, rows, ptr), shape=self.shape)
        upper = lower.T.tocsc()
        # Merge the two sorted triangles directly. Their diagonal slots
        # coincide, including structural zeros which sparse addition drops.
        full_ptr = ptr + upper.indptr - np.arange(self._n + 1)
        nnz = int(full_ptr[-1])
        idx_dtype = np.int32 if nnz <= np.iinfo(np.int32).max else np.int64
        full_ptr = full_ptr.astype(idx_dtype, copy=False)
        full_rows = np.empty(nnz, dtype=idx_dtype)
        full_data = np.empty(nnz, dtype=np.float64)
        for part, offset in (
            (upper, full_ptr[:-1] - upper.indptr[:-1]),
            (lower, full_ptr[1:] - ptr[1:]),
        ):
            # Bound scatter temporaries even for dense separators.
            lo = 0
            while lo < self._n:
                start = int(part.indptr[lo])
                hi = max(lo + 1, int(part.indptr.searchsorted(start + 524288)) - 1)
                stop = int(part.indptr[hi])
                dest = np.repeat(offset[lo:hi], np.diff(part.indptr[lo:hi + 1]))
                dest += np.arange(start, stop)
                full_rows[dest] = part.indices[start:stop]
                full_data[dest] = part.data[start:stop]
                lo = hi
        return sp.csc_matrix((full_data, full_rows, full_ptr), shape=self.shape)

    def refactor(
        self,
        A: SparseInput,
        *,
        uplo: Optional[UploMode] = None,
        check_symmetry: bool = False,
        reanalyze: bool = False,
    ) -> "SuperLDLT":
        """Refactor a new matrix `A` on the existing solver handle.

        When `A` shares the same lower-triangle sparsity pattern as the previous
        factorization (and `reanalyze=False`), the cached symbolic analysis and
        worker thread pool are reused directly.
        """
        if self.closed:
            raise RuntimeError("SuperLDLT solver has already been closed")

        t0 = time.perf_counter()
        eff_uplo = self._uplo if uplo is None else uplo
        n, col_ptr, row_idx, values = _extract_lower_csc(
            A, uplo=eff_uplo, check_symmetry=check_symmetry
        )
        convert_ms = (time.perf_counter() - t0) * 1e3

        same_pattern = (
            not reanalyze
            and n == self._n
            and self._pattern_col_ptr is not None
            and self._pattern_row_idx is not None
            and np.array_equal(col_ptr, self._pattern_col_ptr)
            and np.array_equal(row_idx, self._pattern_row_idx)
        )
        try:
            if same_pattern:
                stats = self._solver.refactor_values(values)
            else:
                self._solver.analyze_csc(n, col_ptr, row_idx)
                self._n = n
                stats = self._solver.factor_csc(n, col_ptr, row_idx, values)
        except (NativeHslError, ValueError):
            # Read available inertia on demand so the caller can inspect
            # the native error before our next query.
            self._stats = None
            self._pattern_col_ptr = self._pattern_row_idx = None
            raise

        self._pattern_col_ptr = col_ptr
        self._pattern_row_idx = row_idx
        self._uplo = eff_uplo
        stats["convert_ms"] = convert_ms
        self._stats = stats
        return self


def _resolve_scipy_compat_options(
    *,
    ordering: Optional[Union[str, int]],
    pivot_threshold: Optional[float],
    permc_spec: Optional[str],
    diag_pivot_thresh: Optional[float],
    options: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    resolved: Dict[str, Any] = {}
    if options:
        resolved.update(options)

    if ordering is None and permc_spec is not None:
        key = permc_spec.strip().upper()
        if key not in _PERMC_SPEC_MAP:
            raise ValueError(
                f"Unsupported permc_spec={permc_spec!r}; supported values: "
                + ", ".join(sorted(_PERMC_SPEC_MAP))
            )
        ordering = _PERMC_SPEC_MAP[key]

    if ordering is not None:
        resolved["ordering"] = ordering

    if pivot_threshold is None and diag_pivot_thresh is not None:
        val = float(diag_pivot_thresh)
        if val > 0.5:
            warnings.warn(
                f"diag_pivot_thresh={val} exceeds symmetric LDL^T pivot threshold "
                "upper bound 0.5; clamping to 0.5",
                UserWarning,
                stacklevel=3,
            )
            val = 0.5
        pivot_threshold = val

    if pivot_threshold is not None:
        resolved["pivot_threshold"] = pivot_threshold

    return resolved


def spldlt(
    A: SparseInput,
    *,
    ordering: Optional[Union[str, int]] = None,
    pivot_strategy: Optional[Union[str, int]] = None,
    pivot_threshold: Optional[float] = None,
    small_pivot_tol: Optional[float] = None,
    static_reg: Optional[float] = None,
    scaling: Optional[bool] = None,
    nemin: Optional[int] = None,
    num_threads: Optional[int] = None,
    max_ir_steps: Optional[int] = None,
    ir_tol: Optional[float] = None,
    uplo: UploMode = "auto",
    check_symmetry: bool = False,
    permc_spec: Optional[str] = None,
    diag_pivot_thresh: Optional[float] = None,
    options: Optional[Dict[str, Any]] = None,
    lib_path: Optional[Union[str, os.PathLike[str]]] = None,
) -> SuperLDLT:
    """Compute a sparse symmetric indefinite LDL^T factorization of `A`.

    Drop-in symmetric counterpart to `scipy.sparse.linalg.splu`.

    Parameters
    ----------
    A : scipy.sparse matrix/array or 2-D ndarray
        Real symmetric square sparse matrix (`csc_matrix`, `csr_matrix`,
        `coo_matrix`, `csc_array`, `csr_array`, `coo_array`, etc.). May store
        full symmetric entries, lower triangle only, or upper triangle only.
    ordering : {'auto', 'amd', 'amf', 'nd', 'natural'}, optional
        Fill-reducing ordering strategy (default: `'auto'`).
    pivot_strategy : {'aptp', 'bk', 'rook'}, optional
        Dense front pivoting strategy (default: `'aptp'`).
    pivot_threshold : float, optional
        Threshold pivoting parameter `u` in `(0, 0.5]` (default: `0.01`).
    small_pivot_tol : float, optional
        Zero-pivot tolerance (default: `1e-15`).
    static_reg : float, optional
        Optional static diagonal perturbation (default: `0.0`).
    scaling : bool, optional
        Enable Ruiz equilibration scaling (default: `True`).
    nemin : int, optional
        Supernode amalgamation threshold >= 1 (default: `32`).
    num_threads : int, optional
        Worker thread count; `0` uses physical cores (default: `0`).
    max_ir_steps : int, optional
        Maximum iterative refinement steps (default: `2`).
    ir_tol : float, optional
        Target scaled backward error for iterative refinement (default: `1e-12`).
    uplo : {'auto', 'L', 'U'}, optional
        Which triangle of `A` to read. `'auto'` (default) reads the lower
        triangle when present and falls back to the transposed upper triangle
        for upper-triangular-only inputs.
    check_symmetry : bool, optional
        If True and both triangles are present, verify `A == A.T`.
    permc_spec : str, optional
        SciPy `splu` compatibility alias for `ordering`.
    diag_pivot_thresh : float, optional
        SciPy `splu` compatibility alias for `pivot_threshold`.
    options : dict, optional
        Extra keyword options merged into solver configuration.
    lib_path : str or PathLike, optional
        Explicit path to `native_hsl.dll` / `libnative_hsl.so` / `libnative_hsl.dylib`.

    Returns
    -------
    SuperLDLT
        Factored matrix object supporting `.solve(rhs)`, `.inertia`, `.nnz`,
        `.shape`, `.stats`, `.refactor(A)`, and the context manager protocol.
    """
    t0 = time.perf_counter()
    n, col_ptr, row_idx, values = _extract_lower_csc(
        A, uplo=uplo, check_symmetry=check_symmetry
    )
    convert_ms = (time.perf_counter() - t0) * 1e3

    solver_kwargs = _resolve_scipy_compat_options(
        ordering=ordering,
        pivot_threshold=pivot_threshold,
        permc_spec=permc_spec,
        diag_pivot_thresh=diag_pivot_thresh,
        options=options,
    )
    if pivot_strategy is not None:
        solver_kwargs["pivot_strategy"] = pivot_strategy
    if small_pivot_tol is not None:
        solver_kwargs["small_pivot_tol"] = small_pivot_tol
    if static_reg is not None:
        solver_kwargs["static_reg"] = static_reg
    if scaling is not None:
        solver_kwargs["scaling"] = scaling
    if nemin is not None:
        solver_kwargs["nemin"] = nemin
    if num_threads is not None:
        solver_kwargs["num_threads"] = num_threads
    if max_ir_steps is not None:
        solver_kwargs["max_ir_steps"] = max_ir_steps
    if ir_tol is not None:
        solver_kwargs["ir_tol"] = ir_tol
    if lib_path is not None:
        solver_kwargs["lib_path"] = lib_path

    solver = NativeHslSolver(**solver_kwargs)
    try:
        stats = solver.factor_csc(n, col_ptr, row_idx, values)
    except Exception:
        solver.close()
        raise

    stats["convert_ms"] = convert_ms
    return SuperLDLT(
        solver=solver,
        n=n,
        stats=stats,
        uplo=_normalize_uplo(uplo),
        pattern_col_ptr=col_ptr,
        pattern_row_idx=row_idx,
    )


def factorized_sym(
    A: SparseInput,
    **kwargs: Any,
) -> Callable[..., NDArray[Any]]:
    """Return a callable `solve(rhs, trans='N')` for solving `A x = rhs`.

    Drop-in symmetric counterpart to `scipy.sparse.linalg.factorized(A)`.
    The returned bound method references the underlying `SuperLDLT` instance
    via `solve.__self__`.
    """
    return spldlt(A, **kwargs).solve


def spsolve_sym(
    A: SparseInput,
    b: Union[ArrayLike, sp.spmatrix, sp.sparray],
    *,
    permc_spec: Optional[str] = None,
    use_umfpack: Optional[bool] = None,
    **kwargs: Any,
) -> Union[NDArray[Any], sp.csc_matrix, sp.csc_array]:
    """Solve the sparse symmetric linear system `A x = b`.

    Drop-in symmetric counterpart to `scipy.sparse.linalg.spsolve(A, b)`.

    Parameters
    ----------
    A : scipy.sparse matrix/array or 2-D ndarray
        Real symmetric square sparse matrix.
    b : ndarray, array_like, or scipy.sparse matrix/array
        Right-hand side vector `(n,)` or matrix `(n, k)`.
    permc_spec : str, optional
        SciPy compatibility alias for `ordering`.
    use_umfpack : bool, optional
        Accepted for SciPy signature compatibility; ignored by `native-hsl`.
    **kwargs
        Forwarded to `spldlt(A, ...)`.

    Returns
    -------
    x : ndarray or sparse csc_matrix/csc_array
        Solution matching `scipy.sparse.linalg.spsolve` shape conventions:
        1D `(n,)` for 1D `(n,)` or single-column `(n, 1)` RHS; 2D `(n, k)` for
        multi-column dense RHS; `csc_array`/`csc_matrix` for multi-column sparse RHS.
    """
    del use_umfpack  # accepted for drop-in signature compatibility with scipy.spsolve

    b_is_sparse = sp.issparse(b)
    b_is_sparray = isinstance(b, sp.sparray)

    with spldlt(A, permc_spec=permc_spec, **kwargs) as lu:
        if b_is_sparse:
            b_dense = b.toarray()  # type: ignore[union-attr]
            if b_dense.ndim == 1:
                return lu.solve(b_dense)
            if b_dense.ndim == 2 and b_dense.shape[1] == 1:
                return lu.solve(b_dense[:, 0])
            sol_dense = lu.solve(b_dense)
            return sp.csc_array(sol_dense) if b_is_sparray else sp.csc_matrix(sol_dense)

        b_arr = np.asarray(b)
        if b_arr.ndim == 2 and b_arr.shape[1] == 1:
            return lu.solve(b_arr[:, 0])
        return lu.solve(b_arr)


__all__ = [
    "Inertia",
    "SolverStats",
    "SuperLDLT",
    "spldlt",
    "factorized_sym",
    "spsolve_sym",
]
