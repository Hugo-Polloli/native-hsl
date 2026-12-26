"""50-iteration interior-point (IPOPT/MadNLP) hot-loop benchmark harness for `native-hsl 1.0.0`.

Simulates a realistic 50-iteration IPM loop where symbolic analysis runs ONCE on a
fixed sparsity pattern (with explicit diagonal slots for barrier/regularization updates),
followed by 50 iterations of:
    A_k = A + delta_k * D_perturb
    numeric refactorization + triangular solve (A_k x_k = b_k)

Compares head-to-head on identical bit-for-bit perturbed matrices and right-hand sides:
  - `native_hsl_8t_scale`   : `native-hsl` 8T (`native_hsl_analyze_csc` once ->
                              50x `native_hsl_refactor_values` + `native_hsl_solve`,
                              `scaling=1`, `max_ir_steps=0` matching MadNLP/IPOPT)
  - `native_hsl_8t_noscale` : `native-hsl` 8T (same hot loop, `scaling=0`,
                              `max_ir_steps=0` to isolate factorization vs Ruiz scaling)
  - `mkl_pardiso_8t`        : Intel MKL PARDISO 8T (`phase=11` once ->
                              50x `phase=22` + `phase=33`, `mtype=-2`, preserving
                              `pardisoinit(-2)` default `iparm[1]=3` parallel OpenMP ND,
                              `iparm[7]=0` matched to `max_ir_steps`; optional `--kkt-scaling`)
  - `hsl_ma27_1t`           : HSL MA27 1T (optional, requires `hsl_baseline.py` and `HSL_DLL`;
                              `ma27ad_` once -> 50x `ma27bd_` + `ma27cd_`)

Verifies independent float64 normwise backward error
    ||A_49 x_49 - b_49||_inf / (||A_49||_inf ||x_49||_inf + ||b_49||_inf)
and exact Sylvester inertia `(pos, neg, zero)` on the final iteration (iter 50) for every
solver, cross-checking inertia across solvers.

Usage:
    # Smoke test on 1 small matrix:
    uv run --no-project --with mkl --with numpy --with scipy python benches/bench_ipm_50iter.py --matrices bcsstk17 --csv-out benches/results_ipm_50iter_smoke.csv

    # Full 10-matrix benchmark run (uncontended):
    uv run --no-project --with mkl --with numpy --with scipy python benches/bench_ipm_50iter.py --csv-out benches/results_ipm_50iter_v20.csv
"""

from __future__ import annotations

import argparse
import csv
import ctypes
import ctypes.util
import importlib.metadata
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
import scipy.sparse

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

try:
    import hsl_baseline  # noqa: E402
except ImportError:
    hsl_baseline = None  # type: ignore[assignment]

DEFAULT_MATRICES = [
    "bcsstk17",
    "tuma1",
    "aug3dcqp",
    "mario001",
    "stokes128",
    "dawson5",
    "c-59",
    "c-71",
    "boyd1",
    "filter3D",
]

DEFAULT_SOLVERS = [
    "native_hsl_8t_scale",
    "native_hsl_8t_noscale",
    "mkl_pardiso_8t",
    "hsl_ma27_1t",
]


def _default_native_lib() -> Path:
    if sys.platform.startswith("win"):
        name = "native_hsl.dll"
    elif sys.platform == "darwin":
        name = "libnative_hsl.dylib"
    else:
        name = "libnative_hsl.so"
    return ROOT / "target" / "release" / name


def _default_hsl_dll() -> Path | None:
    env_val = os.environ.get("HSL_DLL") or os.environ.get("COINHSL_LIB")
    if env_val:
        return Path(env_val)
    if hsl_baseline is not None and getattr(hsl_baseline, "DEFAULT_HSL_DLL", None) is not None:
        return hsl_baseline.DEFAULT_HSL_DLL
    return None


DEFAULT_NATIVE_DLL = _default_native_lib()
DEFAULT_CSV_OUT = BENCH_DIR / "results_ipm_50iter_v20.csv"

BWD_GOLD_TOL = 1e-12
BWD_PASS_TOL = 1e-10

c_int32_p = ctypes.POINTER(ctypes.c_int32)
c_int64_p = ctypes.POINTER(ctypes.c_int64)
c_double_p = ctypes.POINTER(ctypes.c_double)
c_void_p = ctypes.c_void_p

_DLL_DIR_HANDLES: list[Any] = []


class NativeHslOptionsC(ctypes.Structure):
    _fields_ = [
        ("ordering", ctypes.c_int32),
        ("pivot_strategy", ctypes.c_int32),
        ("scaling", ctypes.c_int32),
        ("nemin", ctypes.c_int32),
        ("num_threads", ctypes.c_int32),
        ("max_ir_steps", ctypes.c_int32),
        ("pivot_threshold", ctypes.c_double),
        ("small_pivot_tol", ctypes.c_double),
        ("static_reg", ctypes.c_double),
        ("ir_tol", ctypes.c_double),
    ]


class NativeHslStatsC(ctypes.Structure):
    _fields_ = [
        ("n", ctypes.c_int64),
        ("nnz_a", ctypes.c_int64),
        ("nnz_l", ctypes.c_int64),
        ("num_supernodes", ctypes.c_int64),
        ("max_front_size", ctypes.c_int64),
        ("num_2x2_pivots", ctypes.c_int64),
        ("num_delayed_pivots", ctypes.c_int64),
        ("num_zero_pivots", ctypes.c_int64),
        ("inertia_pos", ctypes.c_int64),
        ("inertia_neg", ctypes.c_int64),
        ("inertia_zero", ctypes.c_int64),
        ("symbolic_ms", ctypes.c_double),
        ("factor_ms", ctypes.c_double),
        ("solve_ms", ctypes.c_double),
        ("ir_steps", ctypes.c_int64),
        ("backward_error", ctypes.c_double),
    ]


def load_native_hsl_dll(dll_path: Path = DEFAULT_NATIVE_DLL) -> ctypes.CDLL:
    """Load `native_hsl.dll` and bind all C ABI functions needed for the IPM loop."""
    if not dll_path.is_file():
        raise FileNotFoundError(f"native_hsl DLL not found: {dll_path}")
    if sys.platform.startswith("win") and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(dll_path.parent.resolve())))
    lib = ctypes.CDLL(str(dll_path.resolve()))

    lib.native_hsl_version_string.argtypes = []
    lib.native_hsl_version_string.restype = ctypes.c_char_p

    lib.native_hsl_simd_level.argtypes = []
    lib.native_hsl_simd_level.restype = ctypes.c_int32

    lib.native_hsl_last_error_message.argtypes = []
    lib.native_hsl_last_error_message.restype = ctypes.c_char_p

    lib.native_hsl_default_options.argtypes = [ctypes.POINTER(NativeHslOptionsC)]
    lib.native_hsl_default_options.restype = ctypes.c_int32

    lib.native_hsl_create.argtypes = [
        ctypes.POINTER(NativeHslOptionsC),
        ctypes.POINTER(c_void_p),
    ]
    lib.native_hsl_create.restype = ctypes.c_int32

    lib.native_hsl_analyze_csc.argtypes = [
        c_void_p,
        ctypes.c_int64,
        c_int64_p,
        c_int64_p,
    ]
    lib.native_hsl_analyze_csc.restype = ctypes.c_int32

    lib.native_hsl_refactor_values.argtypes = [
        c_void_p,
        ctypes.c_int64,
        c_double_p,
    ]
    lib.native_hsl_refactor_values.restype = ctypes.c_int32

    lib.native_hsl_solve.argtypes = [
        c_void_p,
        ctypes.c_int64,
        c_double_p,
        c_double_p,
    ]
    lib.native_hsl_solve.restype = ctypes.c_int32

    lib.native_hsl_get_stats.argtypes = [
        c_void_p,
        ctypes.POINTER(NativeHslStatsC),
    ]
    lib.native_hsl_get_stats.restype = ctypes.c_int32

    lib.native_hsl_destroy.argtypes = [c_void_p]
    lib.native_hsl_destroy.restype = ctypes.c_int32

    return lib


def _is_mkl_rt_candidate(name: str) -> bool:
    low = name.lower()
    if "mkl_rt" not in low:
        return False
    if sys.platform.startswith("win"):
        return low.endswith(".dll")
    if sys.platform == "darwin":
        return low.endswith(".dylib")
    return ".so" in low


def load_mkl_rt() -> tuple[ctypes.CDLL, str]:
    """Locate and load Intel MKL runtime (`mkl_rt*.dll` / `libmkl_rt.so*` / `libmkl_rt.dylib`)."""
    candidates: list[str] = []
    env_lib = os.environ.get("MKL_RT_LIB")
    if env_lib and os.path.isfile(env_lib):
        candidates.append(env_lib)

    if not candidates:
        try:
            meta_files = importlib.metadata.files("mkl") or []
        except importlib.metadata.PackageNotFoundError:
            meta_files = []
        candidates = [
            str(f.locate())
            for f in meta_files
            if _is_mkl_rt_candidate(str(f)) and os.path.isfile(str(f.locate()))
        ]
        candidates.sort(key=lambda p: (len(os.path.basename(p)), p))

    if not candidates:
        found = ctypes.util.find_library("mkl_rt")
        if found:
            candidates.append(found)

    if not candidates:
        fallback_names = (
            ["mkl_rt.3.dll", "mkl_rt.2.dll", "mkl_rt.dll"]
            if sys.platform.startswith("win")
            else (["libmkl_rt.dylib"] if sys.platform == "darwin" else ["libmkl_rt.so.2", "libmkl_rt.so"])
        )
        for name in fallback_names:
            try:
                lib = ctypes.CDLL(name)
                candidates.append(name)
                del lib
                break
            except OSError:
                continue

    if not candidates:
        raise FileNotFoundError(
            "Could not locate Intel MKL runtime (mkl_rt*.dll / libmkl_rt.so / libmkl_rt.dylib). "
            "Run via: uv run --no-project --with mkl --with numpy --with scipy python ... or set MKL_RT_LIB."
        )
    dll_path = candidates[0]
    dll_dir = os.path.dirname(dll_path)
    if dll_dir and sys.platform.startswith("win") and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(dll_dir))
    lib = ctypes.CDLL(dll_path)

    lib.pardisoinit.argtypes = [c_void_p, c_int32_p, c_int32_p]
    lib.pardisoinit.restype = None

    lib.pardiso.argtypes = [
        c_void_p,   # pt
        c_int32_p,  # maxfct
        c_int32_p,  # mnum
        c_int32_p,  # mtype
        c_int32_p,  # phase
        c_int32_p,  # n
        c_double_p, # a
        c_int32_p,  # ia
        c_int32_p,  # ja
        c_int32_p,  # perm
        c_int32_p,  # nrhs
        c_int32_p,  # iparm
        c_int32_p,  # msglvl
        c_double_p, # b
        c_double_p, # x
        c_int32_p,  # error
    ]
    lib.pardiso.restype = None

    if hasattr(lib, "mkl_set_num_threads"):
        lib.mkl_set_num_threads.argtypes = [c_int32_p]
        lib.mkl_set_num_threads.restype = None

    return lib, dll_path


def resolve_matrix_path(name_or_path: str) -> Path:
    """Resolve a matrix name (e.g. 'bcsstk17') or file path to its `.mtx` file."""
    p = Path(name_or_path)
    if p.is_file():
        return p.resolve()
    cand = BENCH_DIR / "matrices" / f"{name_or_path}.mtx"
    if cand.is_file():
        return cand.resolve()
    for match in (BENCH_DIR / "matrices_150").rglob(f"{name_or_path}.mtx"):
        return match.resolve()
    raise FileNotFoundError(f"Matrix '{name_or_path}' not found in benches/matrices or benches/matrices_150")


def _load_mtx_symmetric(mtx_path: Path) -> scipy.sparse.csr_matrix:
    """Load a Matrix Market file as full symmetric float64 CSR (standalone fallback)."""
    if hsl_baseline is not None:
        A_full, _ = hsl_baseline.load_mtx_symmetric(mtx_path)
        return A_full
    rows, cols, _, _, _, symmetry = scipy.io.mminfo(str(mtx_path))
    if rows != cols:
        raise ValueError(f"Expected square matrix, got {rows}x{cols} in {mtx_path}")
    raw = scipy.io.mmread(str(mtx_path))
    if not scipy.sparse.issparse(raw):
        raw = scipy.sparse.coo_matrix(raw)
    A = raw.tocsr().astype(np.float64)
    A.sum_duplicates()
    A.sort_indices()
    if symmetry == "general":
        coo = A.tocoo()
        has_upper = bool(np.any(coo.row < coo.col))
        has_lower = bool(np.any(coo.row > coo.col))
        if has_lower and not has_upper:
            off = coo.row > coo.col
            A = (A + scipy.sparse.coo_matrix((coo.data[off], (coo.col[off], coo.row[off])), shape=A.shape).tocsr())
        elif has_upper and not has_lower:
            off = coo.row < coo.col
            A = (A + scipy.sparse.coo_matrix((coo.data[off], (coo.col[off], coo.row[off])), shape=A.shape).tocsr())
        else:
            A = (0.5 * (A + A.T)).tocsr()
        A.sum_duplicates()
        A.sort_indices()
    elif symmetry != "symmetric":
        raise ValueError(f"Unsupported Matrix Market symmetry '{symmetry}' in {mtx_path}")
    return A


def _matrix_inf_norm(A_full: scipy.sparse.csr_matrix) -> float:
    if hsl_baseline is not None:
        return hsl_baseline.matrix_inf_norm(A_full)
    if A_full.shape[0] == 0 or A_full.nnz == 0:
        return 0.0
    return float(np.max(np.abs(A_full).sum(axis=1)))


def _compute_external_backward_error(
    A_full: scipy.sparse.csr_matrix,
    x: np.ndarray,
    b: np.ndarray,
    x_true: np.ndarray | None = None,
    a_inf: float | None = None,
) -> tuple[float, float | None]:
    if hsl_baseline is not None:
        return hsl_baseline.compute_external_backward_error(A_full, x, b, x_true=x_true, a_inf=a_inf)
    if not np.all(np.isfinite(x)):
        return float("inf"), float("inf") if x_true is not None else None
    if a_inf is None:
        a_inf = _matrix_inf_norm(A_full)
    r = A_full @ x - b
    r_inf = float(np.max(np.abs(r))) if r.size else 0.0
    x_inf = float(np.max(np.abs(x))) if x.size else 0.0
    b_inf = float(np.max(np.abs(b))) if b.size else 0.0
    denom = a_inf * x_inf + b_inf
    bwd = (0.0 if r_inf == 0.0 else float("inf")) if denom == 0.0 else r_inf / denom
    rel_x: float | None = None
    if x_true is not None:
        xt_inf = float(np.max(np.abs(x_true))) if x_true.size else 0.0
        err_inf = float(np.max(np.abs(x - x_true))) if x.size else 0.0
        rel_x = err_inf / xt_inf if xt_inf > 0.0 else (0.0 if err_inf == 0.0 else float("inf"))
    return bwd, rel_x


def prepare_ipm_problem(mtx_path: Path, iters: int) -> dict[str, Any]:
    """Load a symmetric matrix with explicit diagonal slots and construct the deterministic
    50-iteration IPM diagonal perturbation schedule `A_k = A + delta_k * D_perturb`.

    Design of `D_perturb` and `delta_k`:
      - Every diagonal entry `(i, i)` is materialized explicitly in lower-triangle CSC
        (equivalently upper-triangle CSR for MKL PARDISO and lower-triangle COO for MA27),
        so all 50 iterations share the exact same sparsity pattern and `nnz_lower`.
      - For positive diagonals (`diag[i] > 0`): `D_perturb[i] = +diag[i]` (primal Hessian
        barrier update, positive).
      - For negative diagonals (`diag[i] < 0`): `D_perturb[i] = diag[i]` (negative update,
        preserving sign and conditioning).
      - For structural zero diagonals (`diag[i] == 0`, typical KKT dual constraints):
        `D_perturb[i] = -1e-6 * max(row_max_abs[i], 1.0)` (standard IPOPT/MadNLP dual
        regularization `-delta_c * I`, preserving KKT saddle-point inertia).
      - Across `k = 0..iters-1`, `delta_k` varies smoothly in `[0.5e-3, 2.0e-3]`, ensuring
        genuinely distinct numerical values every iteration without inducing spurious
        singularity or altering the matrix's structural conditioning class.
    """
    A_full = _load_mtx_symmetric(mtx_path)
    n = int(A_full.shape[0])

    # Build lower-triangle CSC with explicit diagonal slots (even where base diagonal is 0.0).
    A_lo_coo = scipy.sparse.tril(A_full, k=0, format="coo")
    diag_idx = np.arange(n, dtype=np.int32)
    rows_lo = np.concatenate([A_lo_coo.row.astype(np.int32), diag_idx])
    cols_lo = np.concatenate([A_lo_coo.col.astype(np.int32), diag_idx])
    vals_lo = np.concatenate([A_lo_coo.data.astype(np.float64), np.zeros(n, dtype=np.float64)])
    A_lo_csc = scipy.sparse.coo_matrix((vals_lo, (rows_lo, cols_lo)), shape=(n, n)).tocsc()
    A_lo_csc.sum_duplicates()
    A_lo_csc.sort_indices()

    col_ptr = np.ascontiguousarray(A_lo_csc.indptr, dtype=np.int64)
    row_idx = np.ascontiguousarray(A_lo_csc.indices, dtype=np.int64)
    base_vals = np.ascontiguousarray(A_lo_csc.data, dtype=np.float64)
    nnz_lower = int(base_vals.size)

    # Every column j has its diagonal entry (j, j) at col_ptr[j] because rows are sorted >= j.
    diag_pos = col_ptr[:-1]
    if n > 0 and not np.array_equal(row_idx[diag_pos], np.arange(n, dtype=np.int64)):
        raise RuntimeError(f"Internal invariant failed: diagonal not first in every CSC column for {mtx_path}")

    base_diag = base_vals[diag_pos].copy()

    # Row max-abs scale for dual zero-diagonal entries
    row_max_abs = np.asarray(np.abs(A_full).max(axis=1).toarray()).ravel()
    row_scale = np.maximum(row_max_abs, 1.0)

    d_perturb = np.where(
        base_diag > 0.0,
        base_diag,
        np.where(base_diag < 0.0, base_diag, -1e-6 * row_scale),
    )
    d_perturb = np.ascontiguousarray(d_perturb, dtype=np.float64)

    # Smooth positive schedule in [0.5e-3, 2.0e-3] with distinct value every iteration.
    ks = np.arange(iters, dtype=np.float64)
    deltas = 1e-3 * (1.0 + 0.5 * (ks + 1.0) / max(iters, 1)) * (1.0 + 0.25 * np.sin(0.7 * (ks + 1.0)))

    # Deterministic exact ground truth x_true and fast O(n) exact RHS sequence b_k = A_k @ x_true.
    x_true = np.sin(0.1 * np.arange(n, dtype=np.float64) + 1.0)
    b_base = np.ascontiguousarray(A_full @ x_true, dtype=np.float64)
    dx_perturb = np.ascontiguousarray(d_perturb * x_true, dtype=np.float64)

    # Final-iteration full symmetric matrix for exact external float64 backward error verification.
    delta_final = float(deltas[-1])
    A_final = (A_full + scipy.sparse.diags(delta_final * d_perturb, format="csr")).tocsr()
    A_final.sum_duplicates()
    A_final.sort_indices()
    a_final_inf = _matrix_inf_norm(A_final)
    b_final = np.ascontiguousarray(b_base + delta_final * dx_perturb, dtype=np.float64)

    return {
        "matrix": mtx_path.stem,
        "n": n,
        "nnz_full": int(A_full.nnz),
        "nnz_lower": nnz_lower,
        "col_ptr": col_ptr,
        "row_idx": row_idx,
        "base_vals": base_vals,
        "diag_pos": diag_pos,
        "base_diag": base_diag,
        "d_perturb": d_perturb,
        "deltas": deltas,
        "x_true": x_true,
        "b_base": b_base,
        "dx_perturb": dx_perturb,
        "A_final": A_final,
        "a_final_inf": a_final_inf,
        "b_final": b_final,
    }


def grade_bwd(bwd: float | None) -> str:
    if bwd is None or not math.isfinite(bwd):
        return "FAIL"
    if bwd <= BWD_GOLD_TOL:
        return "GOLD"
    if bwd <= BWD_PASS_TOL:
        return "PASS"
    return "FAIL"


def _warmup_native_hsl(lib: ctypes.CDLL, threads: int, scaling: bool, ir_steps: int) -> None:
    """Warm up DLL pages and thread pool on a trivial 2x2 diagonal solve."""
    opts = NativeHslOptionsC()
    lib.native_hsl_default_options(ctypes.byref(opts))
    opts.num_threads = threads
    opts.scaling = 1 if scaling else 0
    opts.max_ir_steps = ir_steps

    handle = c_void_p()
    if lib.native_hsl_create(ctypes.byref(opts), ctypes.byref(handle)) != 0:
        return
    try:
        cp = np.array([0, 1, 2], dtype=np.int64)
        ri = np.array([0, 1], dtype=np.int64)
        vals = np.array([2.0, -3.0], dtype=np.float64)
        rhs = np.array([2.0, -3.0], dtype=np.float64)
        sol = np.zeros(2, dtype=np.float64)
        lib.native_hsl_analyze_csc(handle, 2, cp.ctypes.data_as(c_int64_p), ri.ctypes.data_as(c_int64_p))
        lib.native_hsl_refactor_values(handle, 2, vals.ctypes.data_as(c_double_p))
        lib.native_hsl_solve(handle, 2, rhs.ctypes.data_as(c_double_p), sol.ctypes.data_as(c_double_p))
    finally:
        lib.native_hsl_destroy(handle)


def _warmup_mkl_pool(lib: ctypes.CDLL) -> None:
    """Warm up Intel OpenMP / MKL PARDISO runtime on a trivial 2x2 diagonal system."""
    pt = np.zeros(64, dtype=np.int64)
    iparm = np.zeros(64, dtype=np.int32)
    mtype = ctypes.c_int32(-2)
    lib.pardisoinit(pt.ctypes.data_as(c_void_p), ctypes.byref(mtype), iparm.ctypes.data_as(c_int32_p))
    iparm[34] = 1
    maxfct = ctypes.c_int32(1)
    mnum = ctypes.c_int32(1)
    n_c = ctypes.c_int32(2)
    nrhs = ctypes.c_int32(1)
    msglvl = ctypes.c_int32(0)
    ia = np.array([0, 1, 2], dtype=np.int32)
    ja = np.array([0, 1], dtype=np.int32)
    a = np.array([2.0, -3.0], dtype=np.float64)
    b = np.array([1.0, 1.0], dtype=np.float64)
    x = np.zeros(2, dtype=np.float64)
    perm = np.zeros(2, dtype=np.int32)
    err = ctypes.c_int32(0)
    for ph in (13, -1):
        phase = ctypes.c_int32(ph)
        lib.pardiso(
            pt.ctypes.data_as(c_void_p),
            ctypes.byref(maxfct),
            ctypes.byref(mnum),
            ctypes.byref(mtype),
            ctypes.byref(phase),
            ctypes.byref(n_c),
            a.ctypes.data_as(c_double_p),
            ia.ctypes.data_as(c_int32_p),
            ja.ctypes.data_as(c_int32_p),
            perm.ctypes.data_as(c_int32_p),
            ctypes.byref(nrhs),
            iparm.ctypes.data_as(c_int32_p),
            ctypes.byref(msglvl),
            b.ctypes.data_as(c_double_p),
            x.ctypes.data_as(c_double_p),
            ctypes.byref(err),
        )


def run_native_hsl_ipm(
    prob: dict[str, Any],
    *,
    solver_label: str,
    threads: int,
    scaling: bool,
    ir_steps: int,
    iters: int,
    dll_path: Path,
) -> dict[str, Any]:
    """Run 1x `native_hsl_analyze_csc` + `iters`x (`native_hsl_refactor_values` + `native_hsl_solve`)."""
    lib = load_native_hsl_dll(dll_path)
    _warmup_native_hsl(lib, threads=threads, scaling=scaling, ir_steps=ir_steps)

    opts = NativeHslOptionsC()
    rc = lib.native_hsl_default_options(ctypes.byref(opts))
    if rc != 0:
        return {"solver": solver_label, "status": "error", "error": f"default_options failed: rc={rc}"}

    opts.num_threads = threads
    opts.scaling = 1 if scaling else 0
    opts.max_ir_steps = ir_steps

    handle = c_void_p()
    rc = lib.native_hsl_create(ctypes.byref(opts), ctypes.byref(handle))
    if rc != 0:
        msg = (lib.native_hsl_last_error_message() or b"").decode("utf-8", errors="replace")
        return {"solver": solver_label, "status": "error", "error": f"create failed (rc={rc}): {msg}"}

    n = prob["n"]
    nnz_lower = prob["nnz_lower"]
    col_ptr = prob["col_ptr"]
    row_idx = prob["row_idx"]
    vals_buf = prob["base_vals"].copy()
    diag_pos = prob["diag_pos"]
    base_diag = prob["base_diag"]
    d_perturb = prob["d_perturb"]
    deltas = prob["deltas"]
    b_base = prob["b_base"]
    dx_perturb = prob["dx_perturb"]

    x_buf = np.zeros(n, dtype=np.float64)
    b_buf = np.zeros(n, dtype=np.float64)

    cp_ptr = col_ptr.ctypes.data_as(c_int64_p)
    ri_ptr = row_idx.ctypes.data_as(c_int64_p)
    v_ptr = vals_buf.ctypes.data_as(c_double_p)
    b_ptr = b_buf.ctypes.data_as(c_double_p)
    x_ptr = x_buf.ctypes.data_as(c_double_p)

    try:
        # Symbolic analysis ONCE
        t_sym0 = time.perf_counter()
        rc = lib.native_hsl_analyze_csc(handle, n, cp_ptr, ri_ptr)
        symbolic_ms = (time.perf_counter() - t_sym0) * 1e3
        if rc != 0:
            msg = (lib.native_hsl_last_error_message() or b"").decode("utf-8", errors="replace")
            return {
                "solver": solver_label,
                "threads": threads,
                "scaling": scaling,
                "ir_steps": ir_steps,
                "status": "symbolic_error",
                "error": f"analyze_csc rc={rc}: {msg}",
            }

        fac_times_ms: list[float] = []
        slv_times_ms: list[float] = []

        for k in range(iters):
            dk = float(deltas[k])
            vals_buf[diag_pos] = base_diag + dk * d_perturb
            np.multiply(dx_perturb, dk, out=b_buf)
            b_buf += b_base

            t_f0 = time.perf_counter()
            rc = lib.native_hsl_refactor_values(handle, nnz_lower, v_ptr)
            t_f1 = time.perf_counter()
            if rc != 0:
                msg = (lib.native_hsl_last_error_message() or b"").decode("utf-8", errors="replace")
                return {
                    "solver": solver_label,
                    "threads": threads,
                    "scaling": scaling,
                    "ir_steps": ir_steps,
                    "status": "factor_error",
                    "error": f"refactor_values iter={k} rc={rc}: {msg}",
                }

            t_s0 = time.perf_counter()
            rc = lib.native_hsl_solve(handle, n, b_ptr, x_ptr)
            t_s1 = time.perf_counter()
            if rc != 0:
                msg = (lib.native_hsl_last_error_message() or b"").decode("utf-8", errors="replace")
                return {
                    "solver": solver_label,
                    "threads": threads,
                    "scaling": scaling,
                    "ir_steps": ir_steps,
                    "status": "solve_error",
                    "error": f"solve iter={k} rc={rc}: {msg}",
                }

            fac_times_ms.append((t_f1 - t_f0) * 1e3)
            slv_times_ms.append((t_s1 - t_s0) * 1e3)

        stats = NativeHslStatsC()
        lib.native_hsl_get_stats(handle, ctypes.byref(stats))

        bwd, rel_x = _compute_external_backward_error(
            prob["A_final"],
            x_buf,
            prob["b_final"],
            x_true=prob["x_true"],
            a_inf=prob["a_final_inf"],
        )

        fac_sum = float(sum(fac_times_ms))
        slv_sum = float(sum(slv_times_ms))
        total_ms = symbolic_ms + fac_sum + slv_sum
        ver_bytes = lib.native_hsl_version_string()
        ver_str = ver_bytes.decode("utf-8", errors="replace") if ver_bytes else ""

        return {
            "matrix": prob["matrix"],
            "n": n,
            "nnz_full": prob["nnz_full"],
            "nnz_lower": nnz_lower,
            "solver": solver_label,
            "threads": threads,
            "scaling": "ruiz" if scaling else "none",
            "ir_steps": ir_steps,
            "iters": iters,
            "status": "ok",
            "symbolic_ms": round(symbolic_ms, 3),
            "factor_total_ms": round(fac_sum, 3),
            "solve_total_ms": round(slv_sum, 3),
            "total_ms": round(total_ms, 3),
            "factor_mean_ms": round(fac_sum / iters, 3),
            "factor_median_ms": round(float(np.median(fac_times_ms)), 3),
            "solve_mean_ms": round(slv_sum / iters, 3),
            "solve_median_ms": round(float(np.median(slv_times_ms)), 3),
            "iter_mean_ms": round((fac_sum + slv_sum) / iters, 3),
            "nnz_l": int(stats.nnz_l),
            "inertia_pos": int(stats.inertia_pos),
            "inertia_neg": int(stats.inertia_neg),
            "inertia_zero": int(stats.inertia_zero),
            "backward_error": bwd,
            "rel_err_x": rel_x,
            "version": ver_str,
            "error": "",
        }
    finally:
        lib.native_hsl_destroy(handle)


def run_mkl_pardiso_ipm(
    prob: dict[str, Any],
    *,
    solver_label: str,
    threads: int,
    ir_steps: int,
    iters: int,
    ordering: int | None = None,
    kkt_scaling: bool = False,
) -> dict[str, Any]:
    """Run 1x MKL PARDISO `phase=11` + `iters`x (`phase=22` + `phase=33`), `mtype=-2`.

    Preserves `pardisoinit(-2)`'s default `iparm[1]` (`3`, parallel OpenMP ND on oneMKL)
    unless `ordering` is explicitly specified.
    """
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_DYNAMIC"] = "FALSE"

    lib, _ = load_mkl_rt()
    if hasattr(lib, "mkl_set_num_threads"):
        t_c = ctypes.c_int32(threads)
        lib.mkl_set_num_threads(ctypes.byref(t_c))

    _warmup_mkl_pool(lib)

    n = prob["n"]
    nnz_lower = prob["nnz_lower"]
    # Lower-triangle CSC == upper-triangle CSR for symmetric matrices!
    ia = np.ascontiguousarray(prob["col_ptr"], dtype=np.int32)
    ja = np.ascontiguousarray(prob["row_idx"], dtype=np.int32)
    a_val = prob["base_vals"].copy()
    diag_pos = prob["diag_pos"]
    base_diag = prob["base_diag"]
    d_perturb = prob["d_perturb"]
    deltas = prob["deltas"]
    b_base = prob["b_base"]
    dx_perturb = prob["dx_perturb"]

    pt = np.zeros(64, dtype=np.int64)
    iparm = np.zeros(64, dtype=np.int32)
    mtype = ctypes.c_int32(-2)  # Real symmetric indefinite
    lib.pardisoinit(pt.ctypes.data_as(c_void_p), ctypes.byref(mtype), iparm.ctypes.data_as(c_int32_p))

    iparm[34] = 1         # 0-based C indexing
    if ordering is not None:
        iparm[1] = ordering
    if kkt_scaling:
        iparm[10] = 1     # scaling ON (1-based iparm(11) = 1)
        iparm[12] = 1     # weighted matching ON (1-based iparm(13) = 1)
    iparm[5] = 0          # write solution to x, preserve b
    iparm[7] = ir_steps   # max iterative refinement steps (0 matched to MadNLP/IPOPT)
    iparm[17] = -1        # report nnz(L) in iparm[17]
    scaling_label = "mkl_kkt" if kkt_scaling else "mkl_default"

    maxfct = ctypes.c_int32(1)
    mnum = ctypes.c_int32(1)
    n_c = ctypes.c_int32(n)
    nrhs = ctypes.c_int32(1)
    msglvl = ctypes.c_int32(0)
    perm = np.zeros(n, dtype=np.int32)
    error = ctypes.c_int32(0)

    b_buf = np.zeros(n, dtype=np.float64)
    x_buf = np.zeros(n, dtype=np.float64)

    pt_p = pt.ctypes.data_as(c_void_p)
    iparm_p = iparm.ctypes.data_as(c_int32_p)
    ia_p = ia.ctypes.data_as(c_int32_p)
    ja_p = ja.ctypes.data_as(c_int32_p)
    perm_p = perm.ctypes.data_as(c_int32_p)
    a_p = a_val.ctypes.data_as(c_double_p)
    b_p = b_buf.ctypes.data_as(c_double_p)
    x_p = x_buf.ctypes.data_as(c_double_p)

    try:
        # Phase 11: Symbolic analysis ONCE
        phase = ctypes.c_int32(11)
        t_sym0 = time.perf_counter()
        lib.pardiso(
            pt_p, ctypes.byref(maxfct), ctypes.byref(mnum), ctypes.byref(mtype),
            ctypes.byref(phase), ctypes.byref(n_c), a_p, ia_p, ja_p, perm_p,
            ctypes.byref(nrhs), iparm_p, ctypes.byref(msglvl), b_p, x_p, ctypes.byref(error),
        )
        symbolic_ms = (time.perf_counter() - t_sym0) * 1e3
        if error.value != 0:
            return {
                "solver": solver_label,
                "threads": threads,
                "scaling": scaling_label,
                "ir_steps": ir_steps,
                "status": f"pardiso_error_{error.value}",
                "error": f"phase=11 error={error.value}",
            }

        fac_times_ms: list[float] = []
        slv_times_ms: list[float] = []
        phase22 = ctypes.c_int32(22)
        phase33 = ctypes.c_int32(33)

        for k in range(iters):
            dk = float(deltas[k])
            a_val[diag_pos] = base_diag + dk * d_perturb
            np.multiply(dx_perturb, dk, out=b_buf)
            b_buf += b_base

            t_f0 = time.perf_counter()
            lib.pardiso(
                pt_p, ctypes.byref(maxfct), ctypes.byref(mnum), ctypes.byref(mtype),
                ctypes.byref(phase22), ctypes.byref(n_c), a_p, ia_p, ja_p, perm_p,
                ctypes.byref(nrhs), iparm_p, ctypes.byref(msglvl), b_p, x_p, ctypes.byref(error),
            )
            t_f1 = time.perf_counter()
            if error.value != 0:
                return {
                    "solver": solver_label,
                    "threads": threads,
                    "scaling": scaling_label,
                    "ir_steps": ir_steps,
                    "status": f"pardiso_error_{error.value}",
                    "error": f"phase=22 iter={k} error={error.value}",
                }

            t_s0 = time.perf_counter()
            lib.pardiso(
                pt_p, ctypes.byref(maxfct), ctypes.byref(mnum), ctypes.byref(mtype),
                ctypes.byref(phase33), ctypes.byref(n_c), a_p, ia_p, ja_p, perm_p,
                ctypes.byref(nrhs), iparm_p, ctypes.byref(msglvl), b_p, x_p, ctypes.byref(error),
            )
            t_s1 = time.perf_counter()
            if error.value != 0:
                return {
                    "solver": solver_label,
                    "threads": threads,
                    "scaling": scaling_label,
                    "ir_steps": ir_steps,
                    "status": f"pardiso_error_{error.value}",
                    "error": f"phase=33 iter={k} error={error.value}",
                }

            fac_times_ms.append((t_f1 - t_f0) * 1e3)
            slv_times_ms.append((t_s1 - t_s0) * 1e3)

        nnz_l = int(iparm[17])
        pos_eigs = int(iparm[21])
        neg_eigs = int(iparm[22])
        zero_eigs = max(0, n - pos_eigs - neg_eigs)

        bwd, rel_x = _compute_external_backward_error(
            prob["A_final"],
            x_buf,
            prob["b_final"],
            x_true=prob["x_true"],
            a_inf=prob["a_final_inf"],
        )

        fac_sum = float(sum(fac_times_ms))
        slv_sum = float(sum(slv_times_ms))
        total_ms = symbolic_ms + fac_sum + slv_sum

        return {
            "matrix": prob["matrix"],
            "n": n,
            "nnz_full": prob["nnz_full"],
            "nnz_lower": nnz_lower,
            "solver": solver_label,
            "threads": threads,
            "scaling": scaling_label,
            "ir_steps": ir_steps,
            "iters": iters,
            "status": "ok",
            "symbolic_ms": round(symbolic_ms, 3),
            "factor_total_ms": round(fac_sum, 3),
            "solve_total_ms": round(slv_sum, 3),
            "total_ms": round(total_ms, 3),
            "factor_mean_ms": round(fac_sum / iters, 3),
            "factor_median_ms": round(float(np.median(fac_times_ms)), 3),
            "solve_mean_ms": round(slv_sum / iters, 3),
            "solve_median_ms": round(float(np.median(slv_times_ms)), 3),
            "iter_mean_ms": round((fac_sum + slv_sum) / iters, 3),
            "nnz_l": nnz_l,
            "inertia_pos": pos_eigs,
            "inertia_neg": neg_eigs,
            "inertia_zero": zero_eigs,
            "backward_error": bwd,
            "rel_err_x": rel_x,
            "version": "mkl_rt",
            "error": "",
        }
    finally:
        phase_rel = ctypes.c_int32(-1)
        err_rel = ctypes.c_int32(0)
        lib.pardiso(
            pt_p, ctypes.byref(maxfct), ctypes.byref(mnum), ctypes.byref(mtype),
            ctypes.byref(phase_rel), ctypes.byref(n_c), a_p, ia_p, ja_p, perm_p,
            ctypes.byref(nrhs), iparm_p, ctypes.byref(msglvl), b_p, x_p, ctypes.byref(err_rel),
        )


def run_hsl_ma27_ipm(
    prob: dict[str, Any],
    *,
    solver_label: str,
    iters: int,
    dll_path: Path | None = None,
    pivtol: float = 0.01,
    meminc_factor: float = 2.0,
    max_reallocs: int = 16,
) -> dict[str, Any]:
    """Run 1x `ma27ad_` + `iters`x (`ma27bd_` + `ma27cd_`) on identical perturbed lower-triangle COO."""
    if hsl_baseline is None:
        return {
            "solver": solver_label,
            "threads": 1,
            "status": "unavailable",
            "error": "hsl_baseline.py not present (MA27 baseline skipped)",
        }
    resolved_dll = dll_path if dll_path is not None else _default_hsl_dll()
    if resolved_dll is None or not resolved_dll.is_file():
        return {
            "solver": solver_label,
            "threads": 1,
            "status": "unavailable",
            "error": "HSL library not configured or not found (set HSL_DLL or pass --hsl-dll)",
        }
    lib = hsl_baseline.load_hsl_library(resolved_dll)
    if not all(hasattr(lib, sym) for sym in ("ma27id_", "ma27ad_", "ma27bd_", "ma27cd_")):
        return {
            "solver": solver_label,
            "threads": 1,
            "status": "unavailable",
            "error": "MA27 symbols not exported by libhsl.dll",
        }

    n = prob["n"]
    nz = prob["nnz_lower"]
    col_ptr = prob["col_ptr"]
    row_idx = prob["row_idx"]

    # Expand CSC column pointers into 1-based COO (irn, icn) matching base_vals order bit-for-bit.
    col_counts = np.diff(col_ptr)
    col_0 = np.repeat(np.arange(n, dtype=np.int32), col_counts)
    irn = np.ascontiguousarray(row_idx.astype(np.int32) + 1, dtype=np.int32)
    icn = np.ascontiguousarray(col_0 + 1, dtype=np.int32)

    vals_buf = prob["base_vals"].copy()
    diag_pos = prob["diag_pos"]
    base_diag = prob["base_diag"]
    d_perturb = prob["d_perturb"]
    deltas = prob["deltas"]
    b_base = prob["b_base"]
    dx_perturb = prob["dx_perturb"]

    icntl = np.zeros(30, dtype=np.int32)
    cntl = np.zeros(5, dtype=np.float64)
    info = np.zeros(20, dtype=np.int32)
    lib.ma27id_(icntl.ctypes.data_as(c_int32_p), cntl.ctypes.data_as(c_double_p))
    icntl[0] = 0
    icntl[1] = 0
    icntl[2] = 0
    cntl[0] = float(pivtol)

    n_c = ctypes.c_int(n)
    nz_c = ctypes.c_int(nz)
    iflag_c = ctypes.c_int(0)
    nsteps_c = ctypes.c_int(0)
    ops_c = ctypes.c_double(0.0)

    ikeep = np.zeros(3 * n, dtype=np.int32)
    iw1_ad = np.zeros(2 * n, dtype=np.int32)
    liw = max(int(1.2 * (2 * nz + 3 * n + 1)) + 1024, 1024)
    iw = np.zeros(liw, dtype=np.int32)

    # --- Symbolic analysis ONCE: MA27AD ---
    t_sym0 = time.perf_counter()
    sym_retries = 0
    while True:
        liw_c = ctypes.c_int(liw)
        irn_ad = irn.copy()
        icn_ad = icn.copy()
        lib.ma27ad_(
            ctypes.byref(n_c), ctypes.byref(nz_c),
            irn_ad.ctypes.data_as(c_int32_p), icn_ad.ctypes.data_as(c_int32_p),
            iw.ctypes.data_as(c_int32_p), ctypes.byref(liw_c),
            ikeep.ctypes.data_as(c_int32_p), iw1_ad.ctypes.data_as(c_int32_p),
            ctypes.byref(nsteps_c), ctypes.byref(iflag_c),
            icntl.ctypes.data_as(c_int32_p), cntl.ctypes.data_as(c_double_p),
            info.ctypes.data_as(c_int32_p), ctypes.byref(ops_c),
        )
        if int(info[0]) == -3 and sym_retries < max_reallocs:
            sym_retries += 1
            liw = max(int(liw * meminc_factor), int(info[1] * 1.2) + 1024)
            iw = np.zeros(liw, dtype=np.int32)
            continue
        break
    symbolic_ms = (time.perf_counter() - t_sym0) * 1e3

    if int(info[0]) < 0:
        return {
            "solver": solver_label,
            "threads": 1,
            "scaling": "none",
            "ir_steps": 0,
            "status": "symbolic_error",
            "error": f"MA27AD INFO(1)={int(info[0])}, INFO(2)={int(info[1])}",
        }

    est_la = max(int(info[4]), nz)
    est_liw = max(int(info[5]), 2 * nz + 3 * n + 1)
    la = max(int(est_la * meminc_factor) + 1024, nz + 1024)
    liw_b = max(int(est_liw * meminc_factor) + 1024, 1024)

    a_work = np.empty(la, dtype=np.float64)
    iw_b = np.empty(liw_b, dtype=np.int32)
    iw1_bd = np.zeros(n, dtype=np.int32)
    iw1_cd = np.empty(max(int(nsteps_c.value), 1), dtype=np.int32)
    w_cd = np.empty(1, dtype=np.float64)
    rhs = np.zeros(n, dtype=np.float64)
    maxfrt_c = ctypes.c_int(0)

    fac_times_ms: list[float] = []
    slv_times_ms: list[float] = []
    total_reallocs = 0
    last_ierr = 0

    for k in range(iters):
        dk = float(deltas[k])
        vals_buf[diag_pos] = base_diag + dk * d_perturb

        # --- Numeric factorization: MA27BD ---
        iter_reallocs = 0
        t_f0 = time.perf_counter()
        while True:
            a_work[:nz] = vals_buf
            la_c = ctypes.c_int(la)
            liw_b_c = ctypes.c_int(liw_b)
            lib.ma27bd_(
                ctypes.byref(n_c), ctypes.byref(nz_c),
                irn.ctypes.data_as(c_int32_p), icn.ctypes.data_as(c_int32_p),
                a_work.ctypes.data_as(c_double_p), ctypes.byref(la_c),
                iw_b.ctypes.data_as(c_int32_p), ctypes.byref(liw_b_c),
                ikeep.ctypes.data_as(c_int32_p), ctypes.byref(nsteps_c),
                ctypes.byref(maxfrt_c), iw1_bd.ctypes.data_as(c_int32_p),
                icntl.ctypes.data_as(c_int32_p), cntl.ctypes.data_as(c_double_p),
                info.ctypes.data_as(c_int32_p),
            )
            ierr = int(info[0])
            if ierr == -3 and iter_reallocs < max_reallocs:
                iter_reallocs += 1
                total_reallocs += 1
                liw_b = max(int(liw_b * meminc_factor), int(max(int(info[1]), liw_b) * 1.5) + 1024)
                iw_b = np.empty(liw_b, dtype=np.int32)
                continue
            if ierr == -4 and iter_reallocs < max_reallocs:
                iter_reallocs += 1
                total_reallocs += 1
                la = max(int(la * meminc_factor), int(max(int(info[1]), la) * 1.5) + 1024)
                a_work = np.empty(la, dtype=np.float64)
                continue
            break
        t_f1 = time.perf_counter()
        last_ierr = int(info[0])
        if last_ierr < 0:
            return {
                "solver": solver_label,
                "threads": 1,
                "scaling": "none",
                "ir_steps": 0,
                "status": "factor_error",
                "error": f"MA27BD iter={k} INFO(1)={last_ierr}, INFO(2)={int(info[1])}",
            }

        max_front = max(int(maxfrt_c.value), 1)
        if w_cd.size < max_front:
            w_cd = np.empty(max_front, dtype=np.float64)

        np.multiply(dx_perturb, dk, out=rhs)
        rhs += b_base

        # --- Triangular solve: MA27CD ---
        t_s0 = time.perf_counter()
        lib.ma27cd_(
            ctypes.byref(n_c),
            a_work.ctypes.data_as(c_double_p), ctypes.byref(la_c),
            iw_b.ctypes.data_as(c_int32_p), ctypes.byref(liw_b_c),
            w_cd.ctypes.data_as(c_double_p), ctypes.byref(maxfrt_c),
            rhs.ctypes.data_as(c_double_p), iw1_cd.ctypes.data_as(c_int32_p),
            ctypes.byref(nsteps_c), icntl.ctypes.data_as(c_int32_p),
            info.ctypes.data_as(c_int32_p),
        )
        t_s1 = time.perf_counter()

        fac_times_ms.append((t_f1 - t_f0) * 1e3)
        slv_times_ms.append((t_s1 - t_s0) * 1e3)

    n_neg = int(info[14])
    if last_ierr == 3:
        rank = int(info[1])
        n_zero = max(n - rank, 0)
        n_pos = max(rank - n_neg, 0)
    else:
        n_zero = 0
        n_pos = n - n_neg
    nnz_l = int(info[8])

    bwd, rel_x = _compute_external_backward_error(
        prob["A_final"],
        rhs,
        prob["b_final"],
        x_true=prob["x_true"],
        a_inf=prob["a_final_inf"],
    )

    fac_sum = float(sum(fac_times_ms))
    slv_sum = float(sum(slv_times_ms))
    total_ms = symbolic_ms + fac_sum + slv_sum

    return {
        "matrix": prob["matrix"],
        "n": n,
        "nnz_full": prob["nnz_full"],
        "nnz_lower": nz,
        "solver": solver_label,
        "threads": 1,
        "scaling": "none",
        "ir_steps": 0,
        "iters": iters,
        "status": "singular" if last_ierr == 3 else "ok",
        "symbolic_ms": round(symbolic_ms, 3),
        "factor_total_ms": round(fac_sum, 3),
        "solve_total_ms": round(slv_sum, 3),
        "total_ms": round(total_ms, 3),
        "factor_mean_ms": round(fac_sum / iters, 3),
        "factor_median_ms": round(float(np.median(fac_times_ms)), 3),
        "solve_mean_ms": round(slv_sum / iters, 3),
        "solve_median_ms": round(float(np.median(slv_times_ms)), 3),
        "iter_mean_ms": round((fac_sum + slv_sum) / iters, 3),
        "nnz_l": nnz_l,
        "inertia_pos": n_pos,
        "inertia_neg": n_neg,
        "inertia_zero": n_zero,
        "backward_error": bwd,
        "rel_err_x": rel_x,
        "version": f"ma27(reallocs={total_reallocs})",
        "error": "",
    }


def run_worker_single(
    mtx_path: Path,
    solver: str,
    *,
    iters: int,
    threads: int,
    ir_steps: int,
    native_dll: Path,
    hsl_dll: Path | None,
    mkl_ordering: int | None = None,
    mkl_kkt_scaling: bool = False,
) -> dict[str, Any]:
    prob = prepare_ipm_problem(mtx_path, iters=iters)
    if solver == "native_hsl_8t_scale":
        return run_native_hsl_ipm(
            prob,
            solver_label=solver,
            threads=threads,
            scaling=True,
            ir_steps=ir_steps,
            iters=iters,
            dll_path=native_dll,
        )
    if solver == "native_hsl_8t_noscale":
        return run_native_hsl_ipm(
            prob,
            solver_label=solver,
            threads=threads,
            scaling=False,
            ir_steps=ir_steps,
            iters=iters,
            dll_path=native_dll,
        )
    if solver == "mkl_pardiso_8t":
        return run_mkl_pardiso_ipm(
            prob,
            solver_label=solver,
            threads=threads,
            ir_steps=ir_steps,
            iters=iters,
            ordering=mkl_ordering,
            kkt_scaling=mkl_kkt_scaling,
        )
    if solver == "hsl_ma27_1t":
        return run_hsl_ma27_ipm(
            prob,
            solver_label=solver,
            iters=iters,
            dll_path=hsl_dll,
        )
    raise ValueError(f"Unknown solver: {solver}")


def invoke_worker_subprocess(
    mtx_path: Path,
    solver: str,
    *,
    iters: int,
    threads: int,
    ir_steps: int,
    native_dll: Path,
    hsl_dll: Path | None,
    mkl_ordering: int | None,
    mkl_kkt_scaling: bool,
    timeout_s: float,
) -> dict[str, Any]:
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single-matrix",
        str(mtx_path),
        "--single-solver",
        solver,
        "--iters",
        str(iters),
        "--threads",
        str(threads),
        "--ir-steps",
        str(ir_steps),
        "--native-dll",
        str(native_dll),
    ]
    if hsl_dll is not None:
        cmd += ["--hsl-dll", str(hsl_dll)]
    if mkl_ordering is not None:
        cmd += ["--mkl-ordering", str(mkl_ordering)]
    if mkl_kkt_scaling:
        cmd.append("--kkt-scaling")
    env = os.environ.copy()
    env["MKL_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_DYNAMIC"] = "FALSE"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:300]
            return {"matrix": mtx_path.stem, "solver": solver, "status": "crash", "error": err}
        lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        if not lines:
            return {
                "matrix": mtx_path.stem,
                "solver": solver,
                "status": "error",
                "error": f"No JSON output: {(proc.stdout + proc.stderr).strip()[:250]}",
            }
        return json.loads(lines[-1])
    except subprocess.TimeoutExpired:
        return {
            "matrix": mtx_path.stem,
            "solver": solver,
            "status": "timeout",
            "error": f"timed out after {timeout_s:.0f}s",
        }
    except Exception as exc:
        return {"matrix": mtx_path.stem, "solver": solver, "status": "error", "error": str(exc)[:300]}


def format_summary_table(rows: list[dict[str, Any]], matrices: list[str]) -> str:
    by_mat: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_mat.setdefault(r["matrix"], {})[r["solver"]] = r

    headers = [
        "Matrix",
        "n",
        "nh8_scale 50x (ms)",
        "nh8_noscale 50x (ms)",
        "MKL8 50x (ms)",
        "MA27 50x (ms)",
        "nh_sc vs MKL",
        "nh_nosc vs MKL",
        "nh_sc bwd50",
        "Inertia50",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    def fmt_tot(r: dict[str, Any] | None) -> str:
        if not r:
            return "-"
        if r["status"] != "ok":
            return r["status"]
        return f"{float(r['total_ms']):.1f} ({float(r['iter_mean_ms']):.2f}/it)"

    for m in matrices:
        sdict = by_mat.get(m, {})
        meta_n = ""
        for r in sdict.values():
            if r.get("n"):
                meta_n = str(r["n"])
                break
        nh_sc = sdict.get("native_hsl_8t_scale")
        nh_ns = sdict.get("native_hsl_8t_noscale")
        mkl = sdict.get("mkl_pardiso_8t")
        ma27 = sdict.get("hsl_ma27_1t")

        sp_sc = "-"
        sp_ns = "-"
        if mkl and mkl["status"] == "ok":
            mkl_t = float(mkl["total_ms"])
            if nh_sc and nh_sc["status"] == "ok" and float(nh_sc["total_ms"]) > 0:
                sp_sc = f"{mkl_t / float(nh_sc['total_ms']):.2f}x"
            if nh_ns and nh_ns["status"] == "ok" and float(nh_ns["total_ms"]) > 0:
                sp_ns = f"{mkl_t / float(nh_ns['total_ms']):.2f}x"

        bwd_cell = "-"
        inert_cell = "-"
        if nh_sc and nh_sc["status"] == "ok":
            bwd_cell = f"{nh_sc['backward_error']} ({nh_sc['bwd_grade']})"
            inert_cell = nh_sc["inertia_match_ref"]

        lines.append(
            "| "
            + " | ".join(
                [
                    m,
                    meta_n,
                    fmt_tot(nh_sc),
                    fmt_tot(nh_ns),
                    fmt_tot(mkl),
                    fmt_tot(ma27),
                    sp_sc,
                    sp_ns,
                    bwd_cell,
                    inert_cell,
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="50-iteration IPM hot-loop benchmark (native-hsl vs MKL PARDISO vs HSL MA27)")
    ap.add_argument("--matrices", type=str, default=",".join(DEFAULT_MATRICES), help="Comma-separated matrix names")
    ap.add_argument("--solvers", type=str, default=",".join(DEFAULT_SOLVERS), help="Comma-separated solvers")
    ap.add_argument("--iters", type=int, default=50, help="Number of IPM refactor+solve iterations (default: 50)")
    ap.add_argument("--threads", type=int, default=8, help="Thread count for native-hsl & MKL PARDISO (default: 8)")
    ap.add_argument("--ir-steps", type=int, default=0, help="Max IR steps for native-hsl & MKL PARDISO (default: 0)")
    ap.add_argument("--timeout", type=float, default=120.0, help="Per-(matrix, solver) subprocess timeout in seconds")
    ap.add_argument("--native-dll", type=Path, default=DEFAULT_NATIVE_DLL, help="Path to native_hsl shared library")
    ap.add_argument("--hsl-dll", type=Path, default=_default_hsl_dll(), help="Optional path to libhsl shared library (or set HSL_DLL)")
    ap.add_argument(
        "--mkl-ordering",
        type=int,
        default=None,
        help="Optional override for MKL PARDISO iparm(2): 2=sequential METIS, 3=parallel ND (default: pardisoinit(-2) default = 3)",
    )
    ap.add_argument(
        "--kkt-scaling",
        action="store_true",
        help="Enable MKL documented KKT scaling & weighted matching (iparm[10]=1, iparm[12]=1)",
    )
    ap.add_argument("--csv-out", type=Path, default=DEFAULT_CSV_OUT, help="Output CSV path")
    # Internal single-worker mode
    ap.add_argument("--single-matrix", type=Path, default=None)
    ap.add_argument("--single-solver", type=str, default=None)
    args = ap.parse_args()

    if args.single_matrix is not None and args.single_solver is not None:
        res = run_worker_single(
            args.single_matrix,
            args.single_solver,
            iters=args.iters,
            threads=args.threads,
            ir_steps=args.ir_steps,
            native_dll=args.native_dll,
            hsl_dll=args.hsl_dll,
            mkl_ordering=args.mkl_ordering,
            mkl_kkt_scaling=args.kkt_scaling,
        )
        print(json.dumps(res))
        return

    matrices = [m.strip() for m in args.matrices.split(",") if m.strip()]
    solvers = [s.strip() for s in args.solvers.split(",") if s.strip()]

    fieldnames = [
        "matrix",
        "n",
        "nnz_full",
        "nnz_lower",
        "solver",
        "threads",
        "scaling",
        "ir_steps",
        "iters",
        "status",
        "symbolic_ms",
        "factor_total_ms",
        "solve_total_ms",
        "total_ms",
        "factor_mean_ms",
        "factor_median_ms",
        "solve_mean_ms",
        "solve_median_ms",
        "iter_mean_ms",
        "nnz_l",
        "inertia_pos",
        "inertia_neg",
        "inertia_zero",
        "backward_error",
        "rel_err_x",
        "bwd_grade",
        "inertia_match_ref",
        "verified",
        "version",
        "error",
    ]

    all_rows: list[dict[str, Any]] = []
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"=== 50-Iter IPM Hot-Loop Benchmark (iters={args.iters}, threads={args.threads}, ir_steps={args.ir_steps}) ===",
        flush=True,
    )

    for idx, mat_name in enumerate(matrices, start=1):
        mtx_path = resolve_matrix_path(mat_name)
        mat_results: list[dict[str, Any]] = []
        for solver in solvers:
            res = invoke_worker_subprocess(
                mtx_path,
                solver,
                iters=args.iters,
                threads=args.threads,
                ir_steps=args.ir_steps,
                native_dll=args.native_dll,
                hsl_dll=args.hsl_dll,
                mkl_ordering=args.mkl_ordering,
                mkl_kkt_scaling=args.kkt_scaling,
                timeout_s=args.timeout,
            )
            mat_results.append(res)

        # Reference inertia on iteration 50: prefer MKL PARDISO 8T, then HSL MA27 1T, then native-hsl scaled.
        ref_inertia: tuple[int, int, int] | None = None
        for pref in ("mkl_pardiso_8t", "hsl_ma27_1t", "native_hsl_8t_scale", "native_hsl_8t_noscale"):
            for r in mat_results:
                if r.get("solver") == pref and r.get("status") == "ok" and "inertia_pos" in r:
                    ref_inertia = (int(r["inertia_pos"]), int(r["inertia_neg"]), int(r["inertia_zero"]))
                    break
            if ref_inertia is not None:
                break

        for r in mat_results:
            bwd = r.get("backward_error")
            bwd_ok = isinstance(bwd, (int, float)) and math.isfinite(bwd)
            bwd_g = grade_bwd(bwd) if r.get("status") == "ok" else "FAIL"
            if r.get("status") == "ok" and ref_inertia is not None:
                got_in = (int(r["inertia_pos"]), int(r["inertia_neg"]), int(r["inertia_zero"]))
                in_match = "EXACT" if got_in == ref_inertia else f"MISMATCH({got_in}!=ref{ref_inertia})"
            else:
                in_match = "N/A"
            verified = (
                "PASS"
                if (r.get("status") == "ok" and bwd_g in ("GOLD", "PASS") and in_match in ("EXACT", "N/A"))
                else "FAIL"
            )
            row = {
                "matrix": mat_name,
                "n": r.get("n", ""),
                "nnz_full": r.get("nnz_full", ""),
                "nnz_lower": r.get("nnz_lower", ""),
                "solver": r.get("solver", ""),
                "threads": r.get("threads", ""),
                "scaling": r.get("scaling", ""),
                "ir_steps": r.get("ir_steps", ""),
                "iters": r.get("iters", args.iters),
                "status": r.get("status", "error"),
                "symbolic_ms": f"{r['symbolic_ms']:.3f}" if "symbolic_ms" in r else "",
                "factor_total_ms": f"{r['factor_total_ms']:.3f}" if "factor_total_ms" in r else "",
                "solve_total_ms": f"{r['solve_total_ms']:.3f}" if "solve_total_ms" in r else "",
                "total_ms": f"{r['total_ms']:.3f}" if "total_ms" in r else "",
                "factor_mean_ms": f"{r['factor_mean_ms']:.3f}" if "factor_mean_ms" in r else "",
                "factor_median_ms": f"{r['factor_median_ms']:.3f}" if "factor_median_ms" in r else "",
                "solve_mean_ms": f"{r['solve_mean_ms']:.3f}" if "solve_mean_ms" in r else "",
                "solve_median_ms": f"{r['solve_median_ms']:.3f}" if "solve_median_ms" in r else "",
                "iter_mean_ms": f"{r['iter_mean_ms']:.3f}" if "iter_mean_ms" in r else "",
                "nnz_l": r.get("nnz_l", ""),
                "inertia_pos": r.get("inertia_pos", ""),
                "inertia_neg": r.get("inertia_neg", ""),
                "inertia_zero": r.get("inertia_zero", ""),
                "backward_error": f"{bwd:.3e}" if bwd_ok else "",
                "rel_err_x": (
                    f"{r['rel_err_x']:.3e}"
                    if isinstance(r.get("rel_err_x"), (int, float)) and math.isfinite(r["rel_err_x"])
                    else ""
                ),
                "bwd_grade": bwd_g,
                "inertia_match_ref": in_match,
                "verified": verified,
                "version": r.get("version", ""),
                "error": r.get("error", ""),
            }
            all_rows.append(row)
            print(
                f"[{idx:2d}/{len(matrices)}] {mat_name:10s} {row['solver']:22s} "
                f"status={row['status']:7s} tot={row['total_ms']:>9s}ms "
                f"(sym={row['symbolic_ms']:>7s} fac50={row['factor_total_ms']:>9s} slv50={row['solve_total_ms']:>7s} "
                f"it={row['iter_mean_ms']:>6s}ms) bwd50={row['backward_error']:>9s} {bwd_g:4s} in={in_match}",
                flush=True,
            )

        # Flush incrementally after every matrix so partial progress is preserved.
        with args.csv_out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    print("\n" + format_summary_table(all_rows, matrices), flush=True)
    print(f"\nWrote {args.csv_out} ({len(all_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
