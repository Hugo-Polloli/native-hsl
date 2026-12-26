"""Direct ctypes interface to HSL MA27 / MA57 (and optional MC19 scaling) via libhsl.dll.

Provides exact Fortran 77 ABI bindings for double-precision HSL MA27 (`ma27id_`, `ma27ad_`,
`ma27bd_`, `ma27cd_`), HSL MA57 (`ma57id_`, `ma57ad_`, `ma57bd_`, `ma57cd_`, `ma57ed_`),
and MC19 (`mc19ad_`), with dynamic workspace growth on INFO(1) == -3 / -4, exact inertia
extraction, and independent float64 normwise backward error computation in NumPy/SciPy.

Can be imported by `verify_and_bench.py` or invoked directly as a CLI:
    uv run --no-project --with numpy --with scipy python benches/hsl_baseline.py <matrix.mtx> --solver both --json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io
import scipy.sparse

_ENV_HSL_DLL = os.environ.get("HSL_DLL") or os.environ.get("COINHSL_LIB")
DEFAULT_HSL_DLL: Path | None = Path(_ENV_HSL_DLL) if _ENV_HSL_DLL else None

# Keep Windows DLL directory handles alive for the lifetime of the process.
_DLL_DIR_HANDLES: list[Any] = []
_LOADED_LIBS: dict[str, ctypes.CDLL] = {}

c_int_p = ctypes.POINTER(ctypes.c_int)
c_float_p = ctypes.POINTER(ctypes.c_float)
c_double_p = ctypes.POINTER(ctypes.c_double)


def read_pe_exports(dll_path: Path) -> list[str]:
    """Read exported symbol names from a PE32+ (x86_64) Windows DLL without external deps."""
    data = dll_path.read_bytes()
    pe_offset = struct.unpack_from("<I", data, 0x3C)[0]
    if data[pe_offset : pe_offset + 4] != b"PE\x00\x00":
        raise ValueError(f"Not a valid PE file: {dll_path}")
    coff_off = pe_offset + 4
    _, num_sections, _, _, _, opt_size, _ = struct.unpack_from("<HHIIIHH", data, coff_off)
    opt_off = coff_off + 20
    magic = struct.unpack_from("<H", data, opt_off)[0]
    if magic != 0x20B:
        raise ValueError(f"Expected PE32+ (0x20b), got {hex(magic)} for {dll_path}")
    export_rva, export_size = struct.unpack_from("<II", data, opt_off + 112)
    if export_rva == 0 or export_size == 0:
        return []
    sec_off = opt_off + opt_size
    sections: list[tuple[int, int, int]] = []
    for i in range(num_sections):
        s = sec_off + i * 40
        vsize, vaddr, rsize, rptr = struct.unpack_from("<IIII", data, s + 8)
        sections.append((vaddr, max(vsize, rsize), rptr))

    def rva_to_off(rva: int) -> int:
        for va, sz, rp in sections:
            if va <= rva < va + sz:
                return rp + (rva - va)
        raise ValueError(f"RVA {hex(rva)} outside PE sections")

    exp_off = rva_to_off(export_rva)
    num_names = struct.unpack_from("<I", data, exp_off + 24)[0]
    names_rva = struct.unpack_from("<I", data, exp_off + 32)[0]
    names_off = rva_to_off(names_rva)
    names: list[str] = []
    for i in range(num_names):
        nrva = struct.unpack_from("<I", data, names_off + 4 * i)[0]
        noff = rva_to_off(nrva)
        end = data.index(b"\x00", noff)
        names.append(data[noff:end].decode("ascii", errors="replace"))
    return sorted(names)


def _require_hsl_dll(dll_path: Path | None) -> Path:
    if dll_path is None:
        raise FileNotFoundError(
            "HSL shared library path not configured. Pass --hsl-dll or set the HSL_DLL environment variable."
        )
    return dll_path


def discover_hsl_symbols(dll_path: Path | None = DEFAULT_HSL_DLL) -> dict[str, Any]:
    """Inspect a libhsl shared library and report exported HSL solver families."""
    dll_path = _require_hsl_dll(dll_path)
    exports = set(read_pe_exports(dll_path))
    ma27_syms = [s for s in ("ma27id_", "ma27ad_", "ma27bd_", "ma27cd_") if s in exports]
    ma57_syms = [s for s in ("ma57id_", "ma57ad_", "ma57bd_", "ma57cd_", "ma57ed_") if s in exports]
    mc19_syms = [s for s in ("mc19ad_",) if s in exports]
    ma86_syms = sorted(s for s in exports if "ma86" in s.lower())
    ma97_syms = sorted(s for s in exports if "ma97" in s.lower())
    return {
        "dll_path": str(dll_path),
        "total_exports": len(exports),
        "has_ma27": len(ma27_syms) == 4,
        "ma27_symbols": ma27_syms,
        "has_ma57": all(s in exports for s in ("ma57id_", "ma57ad_", "ma57bd_", "ma57cd_")),
        "ma57_symbols": ma57_syms,
        "has_mc19": len(mc19_syms) == 1,
        "mc19_symbols": mc19_syms,
        "has_ma86": len(ma86_syms) > 0,
        "ma86_symbols": ma86_syms,
        "has_ma97": len(ma97_syms) > 0,
        "ma97_symbols": ma97_syms,
    }


def _configure_hsl_argtypes(lib: ctypes.CDLL) -> None:
    """Attach ctypes argtypes/restype for all present Fortran HSL symbols."""
    if hasattr(lib, "ma27id_"):
        lib.ma27id_.argtypes = [c_int_p, c_double_p]
        lib.ma27id_.restype = None
    if hasattr(lib, "ma27ad_"):
        lib.ma27ad_.argtypes = [
            c_int_p,     # N
            c_int_p,     # NZ
            c_int_p,     # IRN
            c_int_p,     # ICN
            c_int_p,     # IW
            c_int_p,     # LIW
            c_int_p,     # IKEEP
            c_int_p,     # IW1
            c_int_p,     # NSTEPS
            c_int_p,     # IFLAG
            c_int_p,     # ICNTL
            c_double_p,  # CNTL
            c_int_p,     # INFO
            c_double_p,  # OPS
        ]
        lib.ma27ad_.restype = None
    if hasattr(lib, "ma27bd_"):
        lib.ma27bd_.argtypes = [
            c_int_p,     # N
            c_int_p,     # NZ
            c_int_p,     # IRN
            c_int_p,     # ICN
            c_double_p,  # A
            c_int_p,     # LA
            c_int_p,     # IW
            c_int_p,     # LIW
            c_int_p,     # IKEEP
            c_int_p,     # NSTEPS
            c_int_p,     # MAXFRT
            c_int_p,     # IW1
            c_int_p,     # ICNTL
            c_double_p,  # CNTL
            c_int_p,     # INFO
        ]
        lib.ma27bd_.restype = None
    if hasattr(lib, "ma27cd_"):
        lib.ma27cd_.argtypes = [
            c_int_p,     # N
            c_double_p,  # A
            c_int_p,     # LA
            c_int_p,     # IW
            c_int_p,     # LIW
            c_double_p,  # W
            c_int_p,     # MAXFRT
            c_double_p,  # RHS
            c_int_p,     # IW1
            c_int_p,     # NSTEPS
            c_int_p,     # ICNTL
            c_int_p,     # INFO
        ]
        lib.ma27cd_.restype = None

    if hasattr(lib, "mc19ad_"):
        # Note: in Fortran MC19AD, A is DOUBLE PRECISION, while R, C, W are REAL (float32)!
        lib.mc19ad_.argtypes = [
            c_int_p,     # N
            c_int_p,     # NZ (full matrix entries)
            c_double_p,  # A
            c_int_p,     # IRN
            c_int_p,     # ICN
            c_float_p,   # R (len N, float32)
            c_float_p,   # C (len N, float32)
            c_float_p,   # W (len 5*N, float32)
        ]
        lib.mc19ad_.restype = None

    if hasattr(lib, "ma57id_"):
        lib.ma57id_.argtypes = [c_double_p, c_int_p]  # CNTL(5), ICNTL(20)
        lib.ma57id_.restype = None
    if hasattr(lib, "ma57ad_"):
        lib.ma57ad_.argtypes = [
            c_int_p,     # N
            c_int_p,     # NE
            c_int_p,     # IRN
            c_int_p,     # JCN
            c_int_p,     # LKEEP
            c_int_p,     # KEEP
            c_int_p,     # IWORK (5*N)
            c_int_p,     # ICNTL (20)
            c_int_p,     # INFO (40)
            c_double_p,  # RINFO (20)
        ]
        lib.ma57ad_.restype = None
    if hasattr(lib, "ma57bd_"):
        lib.ma57bd_.argtypes = [
            c_int_p,     # N
            c_int_p,     # NE
            c_double_p,  # A
            c_double_p,  # FACT
            c_int_p,     # LFACT
            c_int_p,     # IFACT
            c_int_p,     # LIFACT
            c_int_p,     # LKEEP
            c_int_p,     # KEEP
            c_int_p,     # IWORK (N)
            c_int_p,     # ICNTL (20)
            c_double_p,  # CNTL (5)
            c_int_p,     # INFO (40)
            c_double_p,  # RINFO (20)
        ]
        lib.ma57bd_.restype = None
    if hasattr(lib, "ma57cd_"):
        lib.ma57cd_.argtypes = [
            c_int_p,     # JOB
            c_int_p,     # N
            c_double_p,  # FACT
            c_int_p,     # LFACT
            c_int_p,     # IFACT
            c_int_p,     # LIFACT
            c_int_p,     # NRHS
            c_double_p,  # RHS
            c_int_p,     # LRHS
            c_double_p,  # WORK
            c_int_p,     # LWORK
            c_int_p,     # IWORK (N)
            c_int_p,     # ICNTL (20)
            c_int_p,     # INFO (40)
        ]
        lib.ma57cd_.restype = None
    if hasattr(lib, "ma57ed_"):
        lib.ma57ed_.argtypes = [
            c_int_p,     # N
            c_int_p,     # IC (0=FACT, 1=IFACT)
            c_int_p,     # KEEP
            c_double_p,  # FACT
            c_int_p,     # LFACT
            c_double_p,  # NEWFAC
            c_int_p,     # LNEW
            c_int_p,     # IFACT
            c_int_p,     # LIFACT
            c_int_p,     # NEWIFC
            c_int_p,     # LINEW
            c_int_p,     # INFO
        ]
        lib.ma57ed_.restype = None


def load_hsl_library(dll_path: Path | None = DEFAULT_HSL_DLL) -> ctypes.CDLL:
    """Load libhsl shared library with proper Windows MinGW dependency search path."""
    dll_path = _require_hsl_dll(dll_path)
    key = str(dll_path.resolve())
    if key in _LOADED_LIBS:
        return _LOADED_LIBS[key]
    if not dll_path.exists():
        raise FileNotFoundError(f"HSL library not found: {dll_path}")
    if sys.platform.startswith("win") and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(str(dll_path.parent.resolve())))
    lib = ctypes.CDLL(str(dll_path.resolve()))
    _configure_hsl_argtypes(lib)
    _LOADED_LIBS[key] = lib
    return lib


def load_mtx_symmetric(
    mtx_path: Path,
) -> tuple[scipy.sparse.csr_matrix, scipy.sparse.coo_matrix]:
    """Load a Matrix Market file as full symmetric CSR and lower-triangle COO (float64).

    Duplicates are summed cleanly via canonical CSR conversion.
    """
    rows, cols, _, fmt, field, symmetry = scipy.io.mminfo(str(mtx_path))
    if rows != cols:
        raise ValueError(f"Expected square matrix, got {rows}x{cols} in {mtx_path}")
    raw = scipy.io.mmread(str(mtx_path))
    if not scipy.sparse.issparse(raw):
        raw = scipy.sparse.coo_matrix(raw)
    A = raw.tocsr().astype(np.float64)
    A.sum_duplicates()
    A.sort_indices()

    if symmetry == "general":
        # If stored as a single triangle under 'general', mirror off-diagonals.
        coo = A.tocoo()
        has_upper = bool(np.any(coo.row < coo.col))
        has_lower = bool(np.any(coo.row > coo.col))
        if has_lower and not has_upper:
            off = coo.row > coo.col
            A = (
                A
                + scipy.sparse.coo_matrix(
                    (coo.data[off], (coo.col[off], coo.row[off])), shape=A.shape
                ).tocsr()
            )
            A.sum_duplicates()
            A.sort_indices()
        elif has_upper and not has_lower:
            off = coo.row < coo.col
            A = (
                A
                + scipy.sparse.coo_matrix(
                    (coo.data[off], (coo.col[off], coo.row[off])), shape=A.shape
                ).tocsr()
            )
            A.sum_duplicates()
            A.sort_indices()
        else:
            A = 0.5 * (A + A.T)
            A = A.tocsr()
            A.sum_duplicates()
            A.sort_indices()
    elif symmetry != "symmetric":
        raise ValueError(f"Unsupported Matrix Market symmetry '{symmetry}' in {mtx_path}")

    A_lower = scipy.sparse.tril(A, format="coo")
    A_lower.sum_duplicates()
    return A, A_lower


def make_deterministic_rhs(
    A_full: scipy.sparse.csr_matrix,
) -> tuple[np.ndarray, np.ndarray]:
    """Build the benchmark's exact deterministic x_true and b = A @ x_true."""
    n = A_full.shape[0]
    x_true = np.sin(0.1 * np.arange(n, dtype=np.float64) + 1.0)
    b = np.asarray(A_full @ x_true, dtype=np.float64)
    return x_true, b


def matrix_inf_norm(A_full: scipy.sparse.csr_matrix) -> float:
    """Compute exact ||A||_inf = max_i sum_j |A_{ij}| in O(nnz) without dense allocation."""
    if A_full.shape[0] == 0 or A_full.nnz == 0:
        return 0.0
    row_sums = np.abs(A_full).sum(axis=1)
    return float(np.max(row_sums))


def compute_external_backward_error(
    A_full: scipy.sparse.csr_matrix,
    x: np.ndarray,
    b: np.ndarray,
    x_true: np.ndarray | None = None,
    a_inf: float | None = None,
) -> tuple[float, float | None]:
    """Compute exact float64 normwise backward error ||Ax - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)."""
    if not np.all(np.isfinite(x)):
        return float("inf"), float("inf") if x_true is not None else None
    if a_inf is None:
        a_inf = matrix_inf_norm(A_full)
    r = A_full @ x - b
    r_inf = float(np.max(np.abs(r))) if r.size else 0.0
    x_inf = float(np.max(np.abs(x))) if x.size else 0.0
    b_inf = float(np.max(np.abs(b))) if b.size else 0.0
    denom = a_inf * x_inf + b_inf
    if denom == 0.0:
        bwd = 0.0 if r_inf == 0.0 else float("inf")
    else:
        bwd = r_inf / denom
    rel_x: float | None = None
    if x_true is not None:
        xt_inf = float(np.max(np.abs(x_true))) if x_true.size else 0.0
        err_inf = float(np.max(np.abs(x - x_true))) if x.size else 0.0
        rel_x = err_inf / xt_inf if xt_inf > 0.0 else (0.0 if err_inf == 0.0 else float("inf"))
    return bwd, rel_x


def compute_mc19_scaling(
    lib: ctypes.CDLL,
    A_full: scipy.sparse.csr_matrix,
) -> tuple[np.ndarray, float]:
    """Compute symmetric diagonal scaling s via HSL MC19AD (D_s A D_s preserves inertia)."""
    if not hasattr(lib, "mc19ad_"):
        raise RuntimeError("mc19ad_ not exported by loaded libhsl.dll")
    n = A_full.shape[0]
    coo = A_full.tocoo()
    nz = coo.nnz
    irn = np.ascontiguousarray(coo.row + 1, dtype=np.int32)
    icn = np.ascontiguousarray(coo.col + 1, dtype=np.int32)
    a_vals = np.ascontiguousarray(coo.data, dtype=np.float64)
    r_f32 = np.zeros(n, dtype=np.float32)
    c_f32 = np.zeros(n, dtype=np.float32)
    w_f32 = np.zeros(5 * n, dtype=np.float32)

    n_c = ctypes.c_int(n)
    nz_c = ctypes.c_int(nz)
    t0 = time.perf_counter()
    lib.mc19ad_(
        ctypes.byref(n_c),
        ctypes.byref(nz_c),
        a_vals.ctypes.data_as(c_double_p),
        irn.ctypes.data_as(c_int_p),
        icn.ctypes.data_as(c_int_p),
        r_f32.ctypes.data_as(c_float_p),
        c_f32.ctypes.data_as(c_float_p),
        w_f32.ctypes.data_as(c_float_p),
    )
    elapsed_ms = (time.perf_counter() - t0) * 1e3

    # Symmetric scaling factor s_i = exp(0.5 * (R_i + C_i)), clamped to safe IEEE-754 range.
    log_s = 0.5 * (r_f32.astype(np.float64) + c_f32.astype(np.float64))
    log_s = np.where(np.isfinite(log_s), np.clip(log_s, -100.0, 100.0), 0.0)
    s = np.exp(log_s)
    return s, elapsed_ms


def solve_ma27(
    A_full: scipy.sparse.csr_matrix,
    A_lower: scipy.sparse.coo_matrix,
    b: np.ndarray,
    x_true: np.ndarray | None = None,
    *,
    dll_path: Path | None = DEFAULT_HSL_DLL,
    pivtol: float = 0.01,
    use_mc19: bool = False,
    meminc_factor: float = 2.0,
    max_reallocs: int = 16,
    a_inf: float | None = None,
) -> dict[str, Any]:
    """Factorize and solve symmetric indefinite Ax = b with HSL MA27 via libhsl.dll."""
    n = A_full.shape[0]
    nz = A_lower.nnz
    lib = load_hsl_library(dll_path)

    if not all(hasattr(lib, sym) for sym in ("ma27id_", "ma27ad_", "ma27bd_", "ma27cd_")):
        return {
            "solver": "hsl_ma27",
            "status": "unavailable",
            "error": "MA27 symbols not exported by libhsl.dll",
            "n": n,
            "nnz_full": int(A_full.nnz),
            "nnz_lower": int(nz),
        }

    # Optional MC19 symmetric equilibration (congruence D_s A D_s preserves inertia)
    scaling_ms = 0.0
    scale: np.ndarray | None = None
    if use_mc19:
        if hasattr(lib, "mc19ad_"):
            scale, scaling_ms = compute_mc19_scaling(lib, A_full)
        else:
            use_mc19 = False

    row0 = np.ascontiguousarray(A_lower.row, dtype=np.int32)
    col0 = np.ascontiguousarray(A_lower.col, dtype=np.int32)
    irn = np.ascontiguousarray(row0 + 1, dtype=np.int32)
    icn = np.ascontiguousarray(col0 + 1, dtype=np.int32)
    vals = np.ascontiguousarray(A_lower.data, dtype=np.float64)
    if scale is not None:
        vals = vals * scale[row0] * scale[col0]

    icntl = np.zeros(30, dtype=np.int32)
    cntl = np.zeros(5, dtype=np.float64)
    info = np.zeros(20, dtype=np.int32)

    lib.ma27id_(icntl.ctypes.data_as(c_int_p), cntl.ctypes.data_as(c_double_p))
    # Silence Fortran stdout/stderr diagnostic streams.
    icntl[0] = 0
    icntl[1] = 0
    icntl[2] = 0
    cntl[0] = float(pivtol)

    n_c = ctypes.c_int(n)
    nz_c = ctypes.c_int(nz)
    iflag_c = ctypes.c_int(0)  # automatic minimum degree ordering
    nsteps_c = ctypes.c_int(0)
    ops_c = ctypes.c_double(0.0)

    ikeep = np.zeros(3 * n, dtype=np.int32)
    iw1_ad = np.zeros(2 * n, dtype=np.int32)
    liw = max(int(1.2 * (2 * nz + 3 * n + 1)) + 1024, 1024)
    iw = np.zeros(liw, dtype=np.int32)

    # --- Symbolic analysis: MA27AD ---
    t_sym0 = time.perf_counter()
    sym_retries = 0
    while True:
        liw_c = ctypes.c_int(liw)
        irn_ad = irn.copy()
        icn_ad = icn.copy()
        lib.ma27ad_(
            ctypes.byref(n_c),
            ctypes.byref(nz_c),
            irn_ad.ctypes.data_as(c_int_p),
            icn_ad.ctypes.data_as(c_int_p),
            iw.ctypes.data_as(c_int_p),
            ctypes.byref(liw_c),
            ikeep.ctypes.data_as(c_int_p),
            iw1_ad.ctypes.data_as(c_int_p),
            ctypes.byref(nsteps_c),
            ctypes.byref(iflag_c),
            icntl.ctypes.data_as(c_int_p),
            cntl.ctypes.data_as(c_double_p),
            info.ctypes.data_as(c_int_p),
            ctypes.byref(ops_c),
        )
        if int(info[0]) == -3 and sym_retries < max_reallocs:
            sym_retries += 1
            min_liw = int(info[1])
            liw = max(int(liw * meminc_factor), int(min_liw * 1.2) + 1024)
            iw = np.zeros(liw, dtype=np.int32)
            continue
        break
    symbolic_ms = (time.perf_counter() - t_sym0) * 1e3

    if int(info[0]) < 0:
        return {
            "solver": "hsl_ma27_mc19" if use_mc19 else "hsl_ma27",
            "status": "symbolic_error",
            "error": f"MA27AD failed with INFO(1)={int(info[0])}, INFO(2)={int(info[1])}",
            "info1": int(info[0]),
            "info2": int(info[1]),
            "n": n,
            "nnz_full": int(A_full.nnz),
            "nnz_lower": int(nz),
            "symbolic_ms": symbolic_ms,
            "scaling_ms": scaling_ms,
            "scaling": "mc19" if use_mc19 else "none",
        }

    # --- Numerical factorization: MA27BD ---
    est_la = max(int(info[4]), nz)
    est_liw = max(int(info[5]), 2 * nz + 3 * n + 1)
    la = max(int(est_la * meminc_factor) + 1024, nz + 1024)
    liw_b = max(int(est_liw * meminc_factor) + 1024, 1024)

    maxfrt_c = ctypes.c_int(0)
    iw1_bd = np.zeros(n, dtype=np.int32)
    realloc_retries = 0

    t_fac0 = time.perf_counter()
    while True:
        a_work = np.empty(la, dtype=np.float64)
        a_work[:nz] = vals
        iw_b = np.empty(liw_b, dtype=np.int32)
        la_c = ctypes.c_int(la)
        liw_b_c = ctypes.c_int(liw_b)
        lib.ma27bd_(
            ctypes.byref(n_c),
            ctypes.byref(nz_c),
            irn.ctypes.data_as(c_int_p),
            icn.ctypes.data_as(c_int_p),
            a_work.ctypes.data_as(c_double_p),
            ctypes.byref(la_c),
            iw_b.ctypes.data_as(c_int_p),
            ctypes.byref(liw_b_c),
            ikeep.ctypes.data_as(c_int_p),
            ctypes.byref(nsteps_c),
            ctypes.byref(maxfrt_c),
            iw1_bd.ctypes.data_as(c_int_p),
            icntl.ctypes.data_as(c_int_p),
            cntl.ctypes.data_as(c_double_p),
            info.ctypes.data_as(c_int_p),
        )
        ierr = int(info[0])
        if ierr == -3 and realloc_retries < max_reallocs:
            realloc_retries += 1
            needed = max(int(info[1]), liw_b)
            liw_b = max(int(liw_b * meminc_factor), int(needed * 1.5) + 1024)
            continue
        if ierr == -4 and realloc_retries < max_reallocs:
            realloc_retries += 1
            needed = max(int(info[1]), la)
            la = max(int(la * meminc_factor), int(needed * 1.5) + 1024)
            continue
        break
    factor_ms = (time.perf_counter() - t_fac0) * 1e3

    ierr = int(info[0])
    if ierr < 0:
        return {
            "solver": "hsl_ma27_mc19" if use_mc19 else "hsl_ma27",
            "status": "factor_error",
            "error": f"MA27BD failed with INFO(1)={ierr}, INFO(2)={int(info[1])}",
            "info1": ierr,
            "info2": int(info[1]),
            "n": n,
            "nnz_full": int(A_full.nnz),
            "nnz_lower": int(nz),
            "symbolic_ms": symbolic_ms,
            "factor_ms": factor_ms,
            "scaling_ms": scaling_ms,
            "realloc_retries": realloc_retries,
            "scaling": "mc19" if use_mc19 else "none",
        }

    # Exact inertia from MA27BD:
    # INFO(15) = number of negative eigenvalues.
    # If INFO(1) == 3, matrix is rank deficient with rank = INFO(2).
    n_neg = int(info[14])
    if ierr == 3:
        rank = int(info[1])
        n_zero = max(n - rank, 0)
        n_pos = max(rank - n_neg, 0)
    else:
        n_zero = 0
        n_pos = n - n_neg

    nnz_l = int(info[8])
    num_2x2 = int(info[13])
    max_front = int(maxfrt_c.value)

    # --- Triangular solve: MA27CD ---
    rhs = np.array(b, dtype=np.float64, copy=True)
    if scale is not None:
        rhs *= scale
    w_cd = np.empty(max(max_front, 1), dtype=np.float64)
    iw1_cd = np.empty(max(int(nsteps_c.value), 1), dtype=np.int32)

    t_sol0 = time.perf_counter()
    lib.ma27cd_(
        ctypes.byref(n_c),
        a_work.ctypes.data_as(c_double_p),
        ctypes.byref(la_c),
        iw_b.ctypes.data_as(c_int_p),
        ctypes.byref(liw_b_c),
        w_cd.ctypes.data_as(c_double_p),
        ctypes.byref(maxfrt_c),
        rhs.ctypes.data_as(c_double_p),
        iw1_cd.ctypes.data_as(c_int_p),
        ctypes.byref(nsteps_c),
        icntl.ctypes.data_as(c_int_p),
        info.ctypes.data_as(c_int_p),
    )
    solve_ms = (time.perf_counter() - t_sol0) * 1e3

    x = rhs * scale if scale is not None else rhs
    bwd, rel_x = compute_external_backward_error(A_full, x, b, x_true=x_true, a_inf=a_inf)
    total_ms = scaling_ms + symbolic_ms + factor_ms + solve_ms

    return {
        "solver": "hsl_ma27_mc19" if use_mc19 else "hsl_ma27",
        "status": "singular" if ierr == 3 else "ok",
        "n": n,
        "nnz_full": int(A_full.nnz),
        "nnz_lower": int(nz),
        "nnz_l": nnz_l,
        "max_front_size": max_front,
        "num_2x2_pivots": num_2x2,
        "symbolic_ms": symbolic_ms,
        "factor_ms": factor_ms,
        "solve_ms": solve_ms,
        "scaling_ms": scaling_ms,
        "total_ms": total_ms,
        "inertia": [n_pos, n_neg, n_zero],
        "backward_error": bwd,
        "rel_err_x": rel_x,
        "info1": ierr,
        "realloc_retries": realloc_retries,
        "pivtol": float(pivtol),
        "scaling": "mc19" if use_mc19 else "none",
    }


def solve_ma57(
    A_full: scipy.sparse.csr_matrix,
    A_lower: scipy.sparse.coo_matrix,
    b: np.ndarray,
    x_true: np.ndarray | None = None,
    *,
    dll_path: Path | None = DEFAULT_HSL_DLL,
    pivtol: float = 0.01,
    use_mc64: bool = False,
    meminc_factor: float = 2.0,
    max_reallocs: int = 16,
    a_inf: float | None = None,
) -> dict[str, Any]:
    """Factorize and solve symmetric indefinite Ax = b with HSL MA57 via libhsl.

    If the loaded library is a CoinHSL-archive build (which only ships MA27 + MC19),
    returns `status="unavailable"` cleanly without raising.
    """
    n = A_full.shape[0]
    ne = A_lower.nnz
    resolved_dll = _require_hsl_dll(dll_path)
    lib = load_hsl_library(resolved_dll)

    if not all(hasattr(lib, sym) for sym in ("ma57id_", "ma57ad_", "ma57bd_", "ma57cd_")):
        return {
            "solver": "hsl_ma57",
            "status": "unavailable",
            "error": (
                "MA57 symbols (ma57id_/ma57ad_/ma57bd_/ma57cd_) are not exported by "
                f"{resolved_dll.name} (CoinHSL-archive provides MA27 + MC19)"
            ),
            "n": n,
            "nnz_full": int(A_full.nnz),
            "nnz_lower": int(ne),
        }

    irn = np.ascontiguousarray(A_lower.row + 1, dtype=np.int32)
    jcn = np.ascontiguousarray(A_lower.col + 1, dtype=np.int32)
    vals = np.ascontiguousarray(A_lower.data, dtype=np.float64)

    cntl = np.zeros(5, dtype=np.float64)
    icntl = np.zeros(20, dtype=np.int32)
    info = np.zeros(40, dtype=np.int32)
    rinfo = np.zeros(20, dtype=np.float64)

    lib.ma57id_(cntl.ctypes.data_as(c_double_p), icntl.ctypes.data_as(c_int_p))
    icntl[0] = 0
    icntl[1] = 0
    icntl[2] = 0
    icntl[4] = 0  # print level = none
    icntl[5] = 5  # automatic ordering (AMD/METIS)
    icntl[14] = 1 if use_mc64 else 0
    cntl[0] = float(pivtol)

    n_c = ctypes.c_int(n)
    ne_c = ctypes.c_int(ne)
    lkeep = 5 * n + ne + max(n, ne) + 42
    lkeep_c = ctypes.c_int(lkeep)
    keep = np.zeros(lkeep, dtype=np.int32)
    iwork_ad = np.zeros(5 * n, dtype=np.int32)

    # --- Symbolic analysis: MA57AD ---
    t_sym0 = time.perf_counter()
    lib.ma57ad_(
        ctypes.byref(n_c),
        ctypes.byref(ne_c),
        irn.ctypes.data_as(c_int_p),
        jcn.ctypes.data_as(c_int_p),
        ctypes.byref(lkeep_c),
        keep.ctypes.data_as(c_int_p),
        iwork_ad.ctypes.data_as(c_int_p),
        icntl.ctypes.data_as(c_int_p),
        info.ctypes.data_as(c_int_p),
        rinfo.ctypes.data_as(c_double_p),
    )
    symbolic_ms = (time.perf_counter() - t_sym0) * 1e3

    if int(info[0]) < 0:
        return {
            "solver": "hsl_ma57",
            "status": "symbolic_error",
            "error": f"MA57AD failed with INFO(1)={int(info[0])}, INFO(2)={int(info[1])}",
            "info1": int(info[0]),
            "n": n,
            "nnz_full": int(A_full.nnz),
            "nnz_lower": int(ne),
            "symbolic_ms": symbolic_ms,
        }

    # --- Numerical factorization: MA57BD (with workspace growth on -3/-4/10/11) ---
    lfact = max(int(max(int(info[8]), ne) * meminc_factor) + 1024, 1024)
    lifact = max(int(max(int(info[9]), 2 * n + ne) * meminc_factor) + 1024, 1024)
    iwork_bd = np.zeros(n, dtype=np.int32)
    realloc_retries = 0

    t_fac0 = time.perf_counter()
    while True:
        fact = np.empty(lfact, dtype=np.float64)
        ifact = np.empty(lifact, dtype=np.int32)
        lfact_c = ctypes.c_int(lfact)
        lifact_c = ctypes.c_int(lifact)
        lib.ma57bd_(
            ctypes.byref(n_c),
            ctypes.byref(ne_c),
            vals.ctypes.data_as(c_double_p),
            fact.ctypes.data_as(c_double_p),
            ctypes.byref(lfact_c),
            ifact.ctypes.data_as(c_int_p),
            ctypes.byref(lifact_c),
            ctypes.byref(lkeep_c),
            keep.ctypes.data_as(c_int_p),
            iwork_bd.ctypes.data_as(c_int_p),
            icntl.ctypes.data_as(c_int_p),
            cntl.ctypes.data_as(c_double_p),
            info.ctypes.data_as(c_int_p),
            rinfo.ctypes.data_as(c_double_p),
        )
        ierr = int(info[0])
        if ierr in (-3, 10) and realloc_retries < max_reallocs:
            realloc_retries += 1
            needed = max(int(info[16]), lfact)
            lfact = max(int(lfact * meminc_factor), int(needed * 1.5) + 1024)
            continue
        if ierr in (-4, 11) and realloc_retries < max_reallocs:
            realloc_retries += 1
            needed = max(int(info[17]), lifact)
            lifact = max(int(lifact * meminc_factor), int(needed * 1.5) + 1024)
            continue
        break
    factor_ms = (time.perf_counter() - t_fac0) * 1e3

    ierr = int(info[0])
    if ierr < 0:
        return {
            "solver": "hsl_ma57",
            "status": "factor_error",
            "error": f"MA57BD failed with INFO(1)={ierr}, INFO(2)={int(info[1])}",
            "info1": ierr,
            "n": n,
            "nnz_full": int(A_full.nnz),
            "nnz_lower": int(ne),
            "symbolic_ms": symbolic_ms,
            "factor_ms": factor_ms,
            "realloc_retries": realloc_retries,
        }

    # Exact inertia from MA57BD: INFO(24) = n_neg, INFO(25) = rank.
    n_neg = int(info[23])
    rank = int(info[24])
    n_zero = max(n - rank, 0)
    n_pos = max(rank - n_neg, 0)

    # --- Triangular solve: MA57CD ---
    job_c = ctypes.c_int(1)
    nrhs_c = ctypes.c_int(1)
    lrhs_c = ctypes.c_int(n)
    lwork_c = ctypes.c_int(n)
    rhs = np.array(b, dtype=np.float64, copy=True)
    work_cd = np.empty(max(n, 1), dtype=np.float64)
    iwork_cd = np.empty(max(n, 1), dtype=np.int32)

    t_sol0 = time.perf_counter()
    lib.ma57cd_(
        ctypes.byref(job_c),
        ctypes.byref(n_c),
        fact.ctypes.data_as(c_double_p),
        ctypes.byref(lfact_c),
        ifact.ctypes.data_as(c_int_p),
        ctypes.byref(lifact_c),
        ctypes.byref(nrhs_c),
        rhs.ctypes.data_as(c_double_p),
        ctypes.byref(lrhs_c),
        work_cd.ctypes.data_as(c_double_p),
        ctypes.byref(lwork_c),
        iwork_cd.ctypes.data_as(c_int_p),
        icntl.ctypes.data_as(c_int_p),
        info.ctypes.data_as(c_int_p),
    )
    solve_ms = (time.perf_counter() - t_sol0) * 1e3

    bwd, rel_x = compute_external_backward_error(A_full, rhs, b, x_true=x_true, a_inf=a_inf)
    total_ms = symbolic_ms + factor_ms + solve_ms

    return {
        "solver": "hsl_ma57",
        "status": "singular" if ierr == 4 else "ok",
        "n": n,
        "nnz_full": int(A_full.nnz),
        "nnz_lower": int(ne),
        "nnz_l": int(info[13]),
        "max_front_size": int(info[20]),
        "num_2x2_pivots": int(info[21]),
        "num_delayed_pivots": int(info[22]),
        "symbolic_ms": symbolic_ms,
        "factor_ms": factor_ms,
        "solve_ms": solve_ms,
        "scaling_ms": 0.0,
        "total_ms": total_ms,
        "inertia": [n_pos, n_neg, n_zero],
        "backward_error": bwd,
        "rel_err_x": rel_x,
        "info1": ierr,
        "realloc_retries": realloc_retries,
        "pivtol": float(pivtol),
        "scaling": "mc64" if use_mc64 else "none",
    }


def run_hsl_on_mtx(
    mtx_path: Path,
    *,
    solvers: tuple[str, ...] = ("ma27", "ma57"),
    dll_path: Path | None = DEFAULT_HSL_DLL,
    pivtol: float = 0.01,
    use_mc19: bool = False,
) -> list[dict[str, Any]]:
    """Load an `.mtx` file once and run requested HSL solvers on the exact same RHS."""
    A_full, A_lower = load_mtx_symmetric(mtx_path)
    x_true, b = make_deterministic_rhs(A_full)
    a_inf = matrix_inf_norm(A_full)
    results: list[dict[str, Any]] = []
    for s in solvers:
        key = s.lower()
        if key == "ma27":
            res = solve_ma27(
                A_full, A_lower, b, x_true,
                dll_path=dll_path, pivtol=pivtol, use_mc19=use_mc19, a_inf=a_inf,
            )
        elif key == "ma27_mc19":
            res = solve_ma27(
                A_full, A_lower, b, x_true,
                dll_path=dll_path, pivtol=pivtol, use_mc19=True, a_inf=a_inf,
            )
        elif key == "ma57":
            res = solve_ma57(
                A_full, A_lower, b, x_true,
                dll_path=dll_path, pivtol=pivtol, a_inf=a_inf,
            )
        else:
            raise ValueError(f"Unknown HSL solver '{s}' (expected ma27, ma27_mc19, ma57)")
        res["matrix"] = mtx_path.stem
        res["file"] = str(mtx_path)
        results.append(res)
    return results


def _smoke_test_5x5(dll_path: Path) -> dict[str, Any]:
    """Run a tiny 5x5 symmetric indefinite KKT smoke check against exact NumPy solve."""
    # Saddle-point 5x5 matrix: 3 positive primal vars, 2 equality constraints -> inertia (3, 2, 0).
    A_dense = np.array(
        [
            [4.0, 1.0, 0.0, 1.0, 0.0],
            [1.0, 3.0, 1.0, 1.0, 1.0],
            [0.0, 1.0, 2.0, 0.0, 1.0],
            [1.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    eigs = np.linalg.eigvalsh(A_dense)
    exact_inertia = [
        int(np.sum(eigs > 1e-12)),
        int(np.sum(eigs < -1e-12)),
        int(np.sum(np.abs(eigs) <= 1e-12)),
    ]
    A_full = scipy.sparse.csr_matrix(A_dense)
    A_lower = scipy.sparse.tril(A_full, format="coo")
    x_true, b = make_deterministic_rhs(A_full)
    a_inf = matrix_inf_norm(A_full)

    symbols = discover_hsl_symbols(dll_path)
    ma27_plain = solve_ma27(A_full, A_lower, b, x_true, dll_path=dll_path, use_mc19=False, a_inf=a_inf)
    ma27_mc19 = solve_ma27(A_full, A_lower, b, x_true, dll_path=dll_path, use_mc19=True, a_inf=a_inf)
    ma57 = solve_ma57(A_full, A_lower, b, x_true, dll_path=dll_path, a_inf=a_inf)

    assert ma27_plain["status"] == "ok", ma27_plain
    assert ma27_plain["inertia"] == exact_inertia, (ma27_plain["inertia"], exact_inertia)
    assert ma27_plain["backward_error"] < 1e-14, ma27_plain["backward_error"]
    if symbols["has_mc19"]:
        assert ma27_mc19["status"] == "ok", ma27_mc19
        assert ma27_mc19["inertia"] == exact_inertia, (ma27_mc19["inertia"], exact_inertia)
        assert ma27_mc19["backward_error"] < 1e-14, ma27_mc19["backward_error"]

    return {
        "symbols": symbols,
        "exact_inertia": exact_inertia,
        "ma27_plain": ma27_plain,
        "ma27_mc19": ma27_mc19,
        "ma57": ma57,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="HSL MA27 / MA57 ctypes baseline runner")
    parser.add_argument("mtx", nargs="?", type=Path, help="Path to Matrix Market (.mtx) file")
    parser.add_argument(
        "--solver",
        default="ma27,ma57",
        help="Comma-separated solvers: ma27, ma27_mc19, ma57 (default: ma27,ma57)",
    )
    parser.add_argument("--hsl-dll", type=Path, default=DEFAULT_HSL_DLL, help="Path to libhsl shared library (or set HSL_DLL)")
    parser.add_argument("--pivtol", type=float, default=0.01, help="Threshold pivoting u (default: 0.01)")
    parser.add_argument("--mc19", action="store_true", help="Enable MC19 symmetric scaling for MA27")
    parser.add_argument("--inspect", action="store_true", help="Inspect libhsl.dll exports and exit")
    parser.add_argument("--smoke", action="store_true", help="Run tiny 5x5 KKT smoke check and exit")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args()

    if args.inspect:
        info = discover_hsl_symbols(args.hsl_dll)
        print(json.dumps(info, indent=2))
        return 0

    if args.smoke:
        report = _smoke_test_5x5(args.hsl_dll)
        print(json.dumps(report, indent=2))
        return 0

    if args.mtx is None:
        parser.error("Provide a .mtx file path, or pass --inspect / --smoke")

    solvers = tuple(s.strip() for s in args.solver.split(",") if s.strip())
    results = run_hsl_on_mtx(
        args.mtx,
        solvers=solvers,
        dll_path=args.hsl_dll,
        pivtol=args.pivtol,
        use_mc19=args.mc19,
    )
    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2))
    else:
        for r in results:
            if r["status"] != "ok" and r["status"] != "singular":
                print(f"{r['solver']:14s}  {r['status']}  {r.get('error', '')}")
            else:
                bwd = r["backward_error"]
                bwd_str = f"{bwd:.2e}" if math.isfinite(bwd) else str(bwd)
                print(
                    f"{r['solver']:14s}  status={r['status']:8s}  "
                    f"sym={r['symbolic_ms']:7.2f}ms  fac={r['factor_ms']:8.2f}ms  "
                    f"sol={r['solve_ms']:6.2f}ms  tot={r['total_ms']:8.2f}ms  "
                    f"inertia={tuple(r['inertia'])}  bwd={bwd_str}"
                )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
