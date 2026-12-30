"""Direct ctypes benchmark harness for Intel MKL PARDISO (`mkl_rt`).

Benchmarks 1-thread and 8-thread Intel MKL PARDISO (`mtype = -2`, real symmetric
indefinite) head-to-head against `native-hsl` using the exact same Matrix Market
inputs, deterministic ground truth `x_true[i] = sin(0.1 * i + 1.0)`, independent
float64 normwise backward error `||Ax - b||_inf / (||A||_inf ||x||_inf + ||b||_inf)`,
and exact Sylvester inertia extraction (`iparm(22)` positive, `iparm(23)` negative).

By default, preserves Intel oneMKL's native `pardisoinit(-2)` ordering (`iparm[1] = 3`,
parallel OpenMP Nested Dissection) and performs 1 full target-matrix warmup pass before
the timed loop (matching `native-hsl-bench`'s warmup protocol). Pass `--kkt-scaling`
to enable Intel's documented symmetric-indefinite KKT scaling & weighted matching
(`iparm[10] = 1, iparm[12] = 1`).

Usage:
    # Single matrix (worker mode, JSON output):
    uv run --no-project --with mkl --with numpy --with scipy python benches/mkl_pardiso_baseline.py --single benches/matrices/1138_bus.mtx --threads 8 --repeats 3

    # Full 24-matrix flagship sweep (1T and 8T, per-matrix subprocess timeout):
    uv run --no-project --with mkl --with numpy --with scipy python benches/mkl_pardiso_baseline.py --suite flagship24 --threads-list 1,8 --timeout 45 --repeats 3 --csv-out benches/results_mkl_pardiso_24.csv

    # Full 24-matrix flagship sweep with KKT scaling & weighted matching (8T):
    uv run --no-project --with mkl --with numpy --with scipy python benches/mkl_pardiso_baseline.py --suite flagship24 --threads-list 8 --kkt-scaling --timeout 45 --repeats 3 --csv-out benches/results_mkl_pardiso_24_kkt.csv

    # Full 156-matrix extended sweep (8T, per-matrix subprocess timeout):
    uv run --no-project --with mkl --with numpy --with scipy python benches/mkl_pardiso_baseline.py --suite extended156 --threads-list 8 --timeout 30 --repeats 1 --csv-out benches/results_mkl_pardiso_156.csv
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
import scipy.sparse.linalg

ROOT = Path(__file__).resolve().parent.parent

c_int_p = ctypes.POINTER(ctypes.c_int32)
c_double_p = ctypes.POINTER(ctypes.c_double)
c_void_p = ctypes.c_void_p

_DLL_DIR_HANDLES: list[Any] = []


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
        # Prefer shorter / canonical library name (e.g. libmkl_rt.so.2 before debug/symlink variants)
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
            "Install `mkl` (e.g. via `uv run --no-project --with mkl ...`) or set MKL_RT_LIB."
        )

    dll_path = candidates[0]
    dll_dir = os.path.dirname(dll_path)
    if dll_dir and sys.platform.startswith("win") and hasattr(os, "add_dll_directory"):
        _DLL_DIR_HANDLES.append(os.add_dll_directory(dll_dir))
    lib = ctypes.CDLL(dll_path)

    lib.pardisoinit.argtypes = [c_void_p, c_int_p, c_int_p]
    lib.pardisoinit.restype = None

    lib.pardiso.argtypes = [
        c_void_p,  # pt
        c_int_p,   # maxfct
        c_int_p,   # mnum
        c_int_p,   # mtype
        c_int_p,   # phase
        c_int_p,   # n
        c_double_p,  # a
        c_int_p,   # ia
        c_int_p,   # ja
        c_int_p,   # perm
        c_int_p,   # nrhs
        c_int_p,   # iparm
        c_int_p,   # msglvl
        c_double_p,  # b
        c_double_p,  # x
        c_int_p,   # error
    ]
    lib.pardiso.restype = None

    if hasattr(lib, "mkl_set_num_threads"):
        lib.mkl_set_num_threads.argtypes = [c_int_p]
        lib.mkl_set_num_threads.restype = None

    return lib, dll_path


def load_mtx_symmetric(mtx_path: Path) -> tuple[scipy.sparse.csr_matrix, scipy.sparse.csr_matrix, int, int]:
    """Load a symmetric Matrix Market file and return:
    - A_full (CSR, full symmetric matrix for exact SpMV and ||A||_inf)
    - A_upper (CSR, upper triangle with explicit diagonal entries, sorted indices, int32)
    - n, nnz_lower
    """
    raw = scipy.io.mmread(str(mtx_path))
    if not scipy.sparse.issparse(raw):
        raw = scipy.sparse.coo_matrix(raw)
    coo = raw.tocoo()
    n = int(coo.shape[0])
    if coo.shape[0] != coo.shape[1]:
        raise ValueError(f"Non-square matrix: {coo.shape}")

    # Convert to float64 and ensure exact symmetry from lower triangle (matching native-hsl).
    # Matrix Market symmetric files are expanded by scipy.io.mmread into full symmetric matrices.
    a_full = coo.astype(np.float64).tocsr()
    # Extract lower triangle count for metadata parity.
    a_lower = scipy.sparse.tril(a_full, k=0, format="csr")
    nnz_lower = int(a_lower.nnz)

    # Intel MKL PARDISO requires upper triangle in CSR with explicit diagonal entries (even if 0.0).
    a_upper = scipy.sparse.triu(a_full, k=0, format="coo")
    # Append explicit 0.0 on all diagonal entries; CSR conversion sums duplicates cleanly.
    diag_idx = np.arange(n, dtype=np.int32)
    rows = np.concatenate([a_upper.row.astype(np.int32), diag_idx])
    cols = np.concatenate([a_upper.col.astype(np.int32), diag_idx])
    vals = np.concatenate([a_upper.data.astype(np.float64), np.zeros(n, dtype=np.float64)])
    a_upper_csr = scipy.sparse.coo_matrix((vals, (rows, cols)), shape=(n, n)).tocsr()
    a_upper_csr.sort_indices()
    # Keep explicit zeros on the diagonal! Do NOT call eliminate_zeros().
    return a_full, a_upper_csr, n, nnz_lower


def _warmup_mkl_pool(lib: ctypes.CDLL) -> None:
    """Warm up Intel OpenMP / MKL PARDISO runtime on a trivial 2x2 diagonal system."""
    pt = np.zeros(64, dtype=np.int64)
    iparm = np.zeros(64, dtype=np.int32)
    mtype = ctypes.c_int32(-2)
    lib.pardisoinit(pt.ctypes.data_as(c_void_p), ctypes.byref(mtype), iparm.ctypes.data_as(c_int_p))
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
            ia.ctypes.data_as(c_int_p),
            ja.ctypes.data_as(c_int_p),
            perm.ctypes.data_as(c_int_p),
            ctypes.byref(nrhs),
            iparm.ctypes.data_as(c_int_p),
            ctypes.byref(msglvl),
            b.ctypes.data_as(c_double_p),
            x.ctypes.data_as(c_double_p),
            ctypes.byref(err),
        )


def solve_single_matrix(
    mtx_path: Path,
    threads: int = 8,
    repeats: int = 3,
    ordering: int | None = None,
    kkt_scaling: bool = False,
) -> dict[str, Any]:
    """Run Intel MKL PARDISO (`mtype = -2`) on a single Matrix Market file.

    Performs 1 full target-matrix warmup pass (analyze + factor + solve + release)
    before the timed loop so `repeats=1` matches `native-hsl-bench`'s warmup protocol.
    Preserves `pardisoinit(-2)`'s default `iparm[1]` (`3`, parallel OpenMP ND on oneMKL)
    unless `ordering` is explicitly specified.
    """
    os.environ["MKL_NUM_THREADS"] = str(threads)
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_DYNAMIC"] = "FALSE"

    lib, dll_path = load_mkl_rt()
    if hasattr(lib, "mkl_set_num_threads"):
        t_c = ctypes.c_int32(threads)
        lib.mkl_set_num_threads(ctypes.byref(t_c))

    a_full, a_upper, n, nnz_lower = load_mtx_symmetric(mtx_path)
    ia = np.ascontiguousarray(a_upper.indptr, dtype=np.int32)
    ja = np.ascontiguousarray(a_upper.indices, dtype=np.int32)
    a_val = np.ascontiguousarray(a_upper.data, dtype=np.float64)

    # Exact same deterministic ground truth as native-hsl and hsl_baseline.
    idx = np.arange(n, dtype=np.float64)
    x_true = np.sin(0.1 * idx + 1.0)
    b = np.ascontiguousarray(a_full @ x_true, dtype=np.float64)
    a_inf = float(scipy.sparse.linalg.norm(a_full, np.inf))
    b_inf = float(np.max(np.abs(b))) if n > 0 else 0.0
    x_true_inf = float(np.max(np.abs(x_true))) if n > 0 else 0.0

    sym_times: list[float] = []
    fac_times: list[float] = []
    slv_times: list[float] = []
    x_final = np.zeros(n, dtype=np.float64)
    nnz_l = 0
    pos_eigs = 0
    neg_eigs = 0
    zero_eigs = 0
    last_error = 0
    ir_steps = perturbed_pivots = 0
    used_ordering = ordering if ordering is not None else 3

    maxfct = ctypes.c_int32(1)
    mnum = ctypes.c_int32(1)
    mtype = ctypes.c_int32(-2)  # Real symmetric indefinite
    n_c = ctypes.c_int32(n)
    nrhs = ctypes.c_int32(1)
    msglvl = ctypes.c_int32(0)
    perm = np.zeros(n, dtype=np.int32)

    # 1 full target-matrix warmup pass (rep = -1) followed by `repeats` timed passes.
    for rep in range(-1, max(1, repeats)):
        pt = np.zeros(64, dtype=np.int64)
        iparm = np.zeros(64, dtype=np.int32)
        error = ctypes.c_int32(0)

        lib.pardisoinit(
            pt.ctypes.data_as(c_void_p),
            ctypes.byref(mtype),
            iparm.ctypes.data_as(c_int_p),
        )
        # 0-based C indexing: iparm(35) = 1 -> iparm[34] = 1
        iparm[34] = 1
        # Preserve pardisoinit(-2) default iparm[1] (3 = parallel OpenMP ND on oneMKL)
        # unless the caller explicitly overrides --ordering.
        if ordering is not None:
            iparm[1] = ordering
        used_ordering = int(iparm[1])
        # Optional documented KKT saddle-point scaling & weighted matching:
        # iparm(11) = 1 -> iparm[10] = 1, iparm(13) = 1 -> iparm[12] = 1.
        if kkt_scaling:
            iparm[10] = 1
            iparm[12] = 1
        # Capture the actual settings returned by this oneMKL build.
        settings = {
            "scaling": bool(iparm[10]),
            "weighted_matching": bool(iparm[12]),
            "pivot": int(iparm[20]),
            "perturbation_exponent": int(iparm[9]),
        }
        # Request nnz(L) report in iparm(18) -> iparm[17] = -1
        iparm[17] = -1
        # Max iterative refinement steps = 2 (matching native-hsl default)
        iparm[7] = 2

        x = np.zeros(n, dtype=np.float64)
        b_copy = b.copy()

        try:
            # Phase 11: Analysis (symbolic ordering + elimination tree)
            phase = ctypes.c_int32(11)
            t0 = time.perf_counter()
            lib.pardiso(
                pt.ctypes.data_as(c_void_p),
                ctypes.byref(maxfct),
                ctypes.byref(mnum),
                ctypes.byref(mtype),
                ctypes.byref(phase),
                ctypes.byref(n_c),
                a_val.ctypes.data_as(c_double_p),
                ia.ctypes.data_as(c_int_p),
                ja.ctypes.data_as(c_int_p),
                perm.ctypes.data_as(c_int_p),
                ctypes.byref(nrhs),
                iparm.ctypes.data_as(c_int_p),
                ctypes.byref(msglvl),
                b_copy.ctypes.data_as(c_double_p),
                x.ctypes.data_as(c_double_p),
                ctypes.byref(error),
            )
            t1 = time.perf_counter()
            if error.value != 0:
                last_error = int(error.value)
                break

            # Phase 22: Numerical factorization
            phase = ctypes.c_int32(22)
            t2 = time.perf_counter()
            lib.pardiso(
                pt.ctypes.data_as(c_void_p),
                ctypes.byref(maxfct),
                ctypes.byref(mnum),
                ctypes.byref(mtype),
                ctypes.byref(phase),
                ctypes.byref(n_c),
                a_val.ctypes.data_as(c_double_p),
                ia.ctypes.data_as(c_int_p),
                ja.ctypes.data_as(c_int_p),
                perm.ctypes.data_as(c_int_p),
                ctypes.byref(nrhs),
                iparm.ctypes.data_as(c_int_p),
                ctypes.byref(msglvl),
                b_copy.ctypes.data_as(c_double_p),
                x.ctypes.data_as(c_double_p),
                ctypes.byref(error),
            )
            t3 = time.perf_counter()
            if error.value != 0:
                last_error = int(error.value)
                break

            # Phase 33: Solve + iterative refinement
            phase = ctypes.c_int32(33)
            t4 = time.perf_counter()
            lib.pardiso(
                pt.ctypes.data_as(c_void_p),
                ctypes.byref(maxfct),
                ctypes.byref(mnum),
                ctypes.byref(mtype),
                ctypes.byref(phase),
                ctypes.byref(n_c),
                a_val.ctypes.data_as(c_double_p),
                ia.ctypes.data_as(c_int_p),
                ja.ctypes.data_as(c_int_p),
                perm.ctypes.data_as(c_int_p),
                ctypes.byref(nrhs),
                iparm.ctypes.data_as(c_int_p),
                ctypes.byref(msglvl),
                b_copy.ctypes.data_as(c_double_p),
                x.ctypes.data_as(c_double_p),
                ctypes.byref(error),
            )
            t5 = time.perf_counter()
            if error.value != 0:
                last_error = int(error.value)
                break

            if rep >= 0:
                sym_times.append((t1 - t0) * 1e3)
                fac_times.append((t3 - t2) * 1e3)
                slv_times.append((t5 - t4) * 1e3)
                ir_steps = int(iparm[6])
                perturbed_pivots = int(iparm[13])
                nnz_l = int(iparm[17])
                pos_eigs = int(iparm[21])
                neg_eigs = int(iparm[22])
                zero_eigs = max(0, n - pos_eigs - neg_eigs)
                x_final = x
        finally:
            # Phase -1: Release all internal memory
            phase = ctypes.c_int32(-1)
            err_rel = ctypes.c_int32(0)
            lib.pardiso(
                pt.ctypes.data_as(c_void_p),
                ctypes.byref(maxfct),
                ctypes.byref(mnum),
                ctypes.byref(mtype),
                ctypes.byref(phase),
                ctypes.byref(n_c),
                a_val.ctypes.data_as(c_double_p),
                ia.ctypes.data_as(c_int_p),
                ja.ctypes.data_as(c_int_p),
                perm.ctypes.data_as(c_int_p),
                ctypes.byref(nrhs),
                iparm.ctypes.data_as(c_int_p),
                ctypes.byref(msglvl),
                b_copy.ctypes.data_as(c_double_p),
                x.ctypes.data_as(c_double_p),
                ctypes.byref(err_rel),
            )

    if last_error != 0 or not sym_times:
        return {
            "matrix": mtx_path.stem,
            "n": n,
            "nnz_full": int(a_full.nnz),
            "nnz_lower": nnz_lower,
            "threads": threads,
            "ordering": used_ordering,
            "kkt_scaling": kkt_scaling,
            **settings,
            "status": f"pardiso_error_{last_error}",
            "error": f"MKL PARDISO returned error code {last_error}",
        }

    # Exact float64 normwise backward error
    if not np.all(np.isfinite(x_final)):
        bwd = math.inf
        rel_err = math.inf
        status = "non_finite"
    else:
        ax = a_full @ x_final
        res_inf = float(np.max(np.abs(ax - b))) if n > 0 else 0.0
        x_inf = float(np.max(np.abs(x_final))) if n > 0 else 0.0
        denom = a_inf * x_inf + b_inf
        bwd = (res_inf / denom) if denom > 0.0 else (0.0 if res_inf == 0.0 else math.inf)
        err_inf = float(np.max(np.abs(x_final - x_true))) if n > 0 else 0.0
        rel_err = (err_inf / x_true_inf) if x_true_inf > 0.0 else (0.0 if err_inf == 0.0 else math.inf)
        status = "ok"

    sym_ms = float(np.median(sym_times))
    fac_ms = float(np.median(fac_times))
    slv_ms = float(np.median(slv_times))
    tot_ms = sym_ms + fac_ms + slv_ms

    return {
        "matrix": mtx_path.stem,
        "n": n,
        "nnz_full": int(a_full.nnz),
        "nnz_lower": nnz_lower,
        "threads": threads,
        "ordering": used_ordering,
        "kkt_scaling": kkt_scaling,
        **settings,
        "ir_steps": ir_steps,
        "perturbed_pivots": perturbed_pivots,
        "status": status,
        "symbolic_ms": round(sym_ms, 3),
        "factor_ms": round(fac_ms, 3),
        "solve_ms": round(slv_ms, 3),
        "total_ms": round(tot_ms, 3),
        "nnz_l": nnz_l,
        "inertia_pos": pos_eigs,
        "inertia_neg": neg_eigs,
        "inertia_zero": zero_eigs,
        "backward_error": bwd,
        "rel_err_x": rel_err,
        "dll_path": os.path.basename(dll_path),
        "error": "",
    }


def grade_bwd(bwd: float | None) -> str:
    if bwd is None or not math.isfinite(bwd):
        return "FAIL"
    if bwd <= 1e-12:
        return "GOLD"
    if bwd <= 1e-10:
        return "PASS"
    return "FAIL"


def _parse_inertia_tuple(text: str) -> tuple[int, int, int] | None:
    s = text.strip().strip("()")
    if not s:
        return None
    parts = [p.strip() for p in s.split(",")]
    if len(parts) != 3:
        return None
    try:
        return (int(parts[0]), int(parts[1]), int(parts[2]))
    except ValueError:
        return None


def load_flagship24_entries() -> list[dict[str, Any]]:
    """Read the canonical 24 flagship matrices and reference inertias from results_suitesparse_v20.csv."""
    csv_path = ROOT / "benches" / "results_suitesparse_v20.csv"
    seen: dict[str, dict[str, Any]] = {}
    if csv_path.is_file():
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                name = row["matrix"]
                if row["solver"] == "native_hsl_8t":
                    seen[name] = {
                        "matrix": name,
                        "id": row["id"],
                        "domain": row["domain"],
                        "kind": row["kind"],
                        "size_tier": row["size_tier"],
                        "path": ROOT / "benches" / "matrices" / f"{name}.mtx",
                        "ref_inertia": (
                            int(row["inertia_pos"]),
                            int(row["inertia_neg"]),
                            int(row["inertia_zero"]),
                        ),
                    }
        return list(seen.values())

    manifest_path = ROOT / "benches" / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return [
            {
                "matrix": item["name"],
                "id": item.get("id", item["name"]),
                "domain": item.get("domain", ""),
                "kind": item.get("kind", "symmetric"),
                "size_tier": item.get("size_tier", ""),
                "path": manifest_path.parent / item["file"],
                "ref_inertia": None,
            }
            for item in manifest.get("matrices", [])
        ]
    raise FileNotFoundError(f"Neither {csv_path} nor {manifest_path} found")


def load_extended156_entries() -> list[dict[str, Any]]:
    """Read the 156 extended SuiteSparse matrices from benches/manifest_150.json."""
    manifest_path = ROOT / "benches" / "manifest_150.json"
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows = data["matrices"] if isinstance(data, dict) and "matrices" in data else data
    # Also load reference inertia from results_150_v20.csv where available
    ref_map_by_id: dict[str, tuple[int, int, int]] = {}
    ref_map_by_name: dict[str, tuple[int, int, int]] = {}
    res_csv = ROOT / "benches" / "results_150_v20.csv"
    if res_csv.is_file():
        with res_csv.open("r", encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                inert = _parse_inertia_tuple(r.get("ma27_inert", ""))
                if inert is None and r.get("ma27_inertia_pos") and r.get("ma27_inertia_neg"):
                    try:
                        inert = (
                            int(r["ma27_inertia_pos"]),
                            int(r["ma27_inertia_neg"]),
                            int(r.get("ma27_inertia_zero") or 0),
                        )
                    except ValueError:
                        inert = None
                if inert is not None:
                    mid = r.get("id", "")
                    if mid:
                        ref_map_by_id[mid] = inert
                        ref_map_by_name[mid.split("/")[-1]] = inert
                    elif r.get("matrix"):
                        ref_map_by_name[r["matrix"]] = inert
    entries = []
    for item in rows:
        name = item["name"] if "name" in item else item["matrix"]
        group = item.get("group", "")
        mid = item.get("id", f"{group}/{name}" if group else name)
        p = Path(item["path"]) if "path" in item else (ROOT / "benches" / "matrices_150" / f"{name}.mtx")
        if not p.is_absolute():
            p = ROOT / p
        entries.append(
            {
                "matrix": name,
                "id": mid,
                "domain": item.get("kind", item.get("domain", "")),
                "kind": item.get("kind", "symmetric"),
                "size_tier": item.get("size_tier", ""),
                "path": p,
                "ref_inertia": ref_map_by_id.get(mid) or ref_map_by_name.get(name),
            }
        )
    return entries


def run_suite(
    entries: list[dict[str, Any]],
    threads_list: list[int],
    timeout_s: float,
    repeats: int,
    ordering: int | None,
    kkt_scaling: bool,
    csv_out: Path,
) -> None:
    fieldnames = [
        "matrix",
        "id",
        "domain",
        "kind",
        "size_tier",
        "n",
        "nnz_full",
        "nnz_lower",
        "solver",
        "threads",
        "status",
        "symbolic_ms",
        "factor_ms",
        "solve_ms",
        "total_ms",
        "nnz_l",
        "inertia_pos",
        "inertia_neg",
        "inertia_zero",
        "backward_error",
        "rel_err_x",
        "bwd_grade",
        "inertia_match_ref",
        "verified",
        "error",
    ]
    csv_out.parent.mkdir(parents=True, exist_ok=True)
    with csv_out.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        f.flush()

        for idx, entry in enumerate(entries, start=1):
            mtx_path = entry["path"]
            for threads in threads_list:
                suffix = "_kkt" if kkt_scaling else ""
                solver_label = f"mkl_pardiso_{threads}t{suffix}"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--single",
                    str(mtx_path),
                    "--threads",
                    str(threads),
                    "--repeats",
                    str(repeats),
                ]
                if ordering is not None:
                    cmd += ["--ordering", str(ordering)]
                if kkt_scaling:
                    cmd.append("--kkt-scaling")
                env = os.environ.copy()
                env["MKL_NUM_THREADS"] = str(threads)
                env["OMP_NUM_THREADS"] = str(threads)
                env["MKL_DYNAMIC"] = "FALSE"
                try:
                    proc = subprocess.run(
                        cmd,
                        capture_output=True,
                        text=True,
                        timeout=timeout_s,
                        env=env,
                    )
                    if proc.returncode != 0:
                        res = {
                            "status": "crash",
                            "error": (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:300],
                        }
                    else:
                        lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
                        res = json.loads(lines[-1])
                except subprocess.TimeoutExpired:
                    res = {"status": "timeout", "error": f"timed out after {timeout_s}s"}
                except Exception as exc:
                    res = {"status": "error", "error": str(exc)[:300]}

                bwd = res.get("backward_error")
                bwd_grade = grade_bwd(bwd) if res.get("status") == "ok" else "FAIL"

                ref_in = entry.get("ref_inertia")
                if res.get("status") == "ok" and ref_in is not None:
                    got_in = (
                        int(res["inertia_pos"]),
                        int(res["inertia_neg"]),
                        int(res["inertia_zero"]),
                    )
                    in_match = "EXACT" if got_in == ref_in else f"MISMATCH({got_in}!=ref{ref_in})"
                else:
                    in_match = "N/A"

                verified = (
                    "PASS"
                    if (
                        res.get("status") == "ok"
                        and bwd_grade in ("GOLD", "PASS")
                        and (in_match in ("EXACT", "N/A"))
                    )
                    else "FAIL"
                )

                out_row = {
                    "matrix": entry["matrix"],
                    "id": entry["id"],
                    "domain": entry["domain"],
                    "kind": entry["kind"],
                    "size_tier": entry["size_tier"],
                    "n": res.get("n", ""),
                    "nnz_full": res.get("nnz_full", ""),
                    "nnz_lower": res.get("nnz_lower", ""),
                    "solver": solver_label,
                    "threads": threads,
                    "status": res.get("status", "error"),
                    "symbolic_ms": f"{res['symbolic_ms']:.3f}" if "symbolic_ms" in res else "",
                    "factor_ms": f"{res['factor_ms']:.3f}" if "factor_ms" in res else "",
                    "solve_ms": f"{res['solve_ms']:.3f}" if "solve_ms" in res else "",
                    "total_ms": f"{res['total_ms']:.3f}" if "total_ms" in res else "",
                    "nnz_l": res.get("nnz_l", ""),
                    "inertia_pos": res.get("inertia_pos", ""),
                    "inertia_neg": res.get("inertia_neg", ""),
                    "inertia_zero": res.get("inertia_zero", ""),
                    "backward_error": f"{bwd:.3e}" if isinstance(bwd, (int, float)) and math.isfinite(bwd) else "",
                    "rel_err_x": (
                        f"{res['rel_err_x']:.3e}"
                        if isinstance(res.get("rel_err_x"), (int, float)) and math.isfinite(res["rel_err_x"])
                        else ""
                    ),
                    "bwd_grade": bwd_grade,
                    "inertia_match_ref": in_match,
                    "verified": verified,
                    "error": res.get("error", ""),
                }
                writer.writerow(out_row)
                f.flush()
                print(
                    f"[{idx:3d}/{len(entries)}] {entry['matrix']:22s} {solver_label:15s} "
                    f"status={out_row['status']:8s} tot={out_row['total_ms']:>9s}ms "
                    f"(sym={out_row['symbolic_ms']:>8s} fac={out_row['factor_ms']:>9s} slv={out_row['solve_ms']:>7s}) "
                    f"bwd={out_row['backward_error']:>9s} {bwd_grade:4s} in={in_match}",
                    flush=True,
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--single", type=Path, help="Run a single Matrix Market file and print JSON")
    ap.add_argument("--suite", choices=["flagship24", "extended156"], help="Run a full suite")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--threads-list", type=str, default="1,8")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument(
        "--ordering",
        type=int,
        default=None,
        help="Optional override for PARDISO iparm(2): 2=sequential METIS, 3=parallel OpenMP ND (default: preserve pardisoinit(-2) default = 3)",
    )
    ap.add_argument(
        "--kkt-scaling",
        action="store_true",
        help="Enable MKL documented KKT scaling & weighted matching (iparm[10]=1, iparm[12]=1)",
    )
    ap.add_argument("--timeout", type=float, default=45.0)
    ap.add_argument("--csv-out", type=Path)
    args = ap.parse_args()

    if args.single:
        res = solve_single_matrix(
            args.single,
            threads=args.threads,
            repeats=args.repeats,
            ordering=args.ordering,
            kkt_scaling=args.kkt_scaling,
        )
        print(json.dumps(res))
        return

    if args.suite:
        if not args.csv_out:
            raise SystemExit("--csv-out is required with --suite")
        entries = load_flagship24_entries() if args.suite == "flagship24" else load_extended156_entries()
        threads_list = [int(t.strip()) for t in args.threads_list.split(",") if t.strip()]
        run_suite(
            entries=entries,
            threads_list=threads_list,
            timeout_s=args.timeout,
            repeats=args.repeats,
            ordering=args.ordering,
            kkt_scaling=args.kkt_scaling,
            csv_out=args.csv_out,
        )
        return

    ap.print_help()


if __name__ == "__main__":
    main()
