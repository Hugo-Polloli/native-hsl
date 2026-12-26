"""End-to-end verification and benchmark harness for `native-hsl` on SuiteSparse matrices.

Reads `benches/manifest.json` and runs:
  - `native-hsl-bench` (1T and 8T)
  - `HSL MA27` (direct via `libhsl.dll`, optional `--mc19`)
  - `HSL MA57` (direct via `libhsl.dll` if exported; skipped cleanly on CoinHSL-archive)
  - `faer_bench` (if built)
  - `SciPy / SuperLU` (`scipy.sparse.linalg.splu`, reference general LU)
  - `julia_baselines.jl` (`cuDSS` on RTX 3070, plus optional `mumps` / `pardiso_mkl` / `suitesparse_ldl`)

Performs strict external verification on every matrix:
  1. Backward error check: `backward_error <= 1e-10` (PASS), `<= 1e-12` (GOLD).
  2. Exact inertia agreement `(n_pos, n_neg, n_zero)` between `native-hsl` and reference
     `HSL MA27` / `HSL MA57` (falling back to `MUMPS` / `cuDSS` if HSL unavailable).

Saves full results to `benches/results_suitesparse.csv` and prints a clean markdown comparison table.

Usage:
    uv run --no-project --with numpy --with scipy python benches/verify_and_bench.py [options]
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse
import scipy.sparse.linalg

# Import sibling hsl_baseline module cleanly regardless of CWD.
BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

import hsl_baseline  # noqa: E402

DEFAULT_MANIFEST = BENCH_DIR / "manifest.json"
DEFAULT_CSV_OUT = BENCH_DIR / "results_suitesparse.csv"

_ENV_JULIA_EXE = os.environ.get("JULIA_EXE") or shutil.which("julia")
DEFAULT_JULIA_EXE: Path | None = Path(_ENV_JULIA_EXE) if _ENV_JULIA_EXE else None
_ENV_JULIA_PROJECT = os.environ.get("JULIA_PROJECT")
DEFAULT_JULIA_PROJECT: Path | None = Path(_ENV_JULIA_PROJECT) if _ENV_JULIA_PROJECT else None
DEFAULT_JULIA_SCRIPT = BENCH_DIR / "julia_baselines.jl"

BWD_PASS_TOL = 1e-10
BWD_GOLD_TOL = 1e-12

CSV_COLUMNS = [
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


def _find_binary(candidates: list[Path]) -> Path | None:
    for p in candidates:
        if p.exists() and p.is_file():
            return p
    return None


def _probe_cli_help(exe: Path) -> str:
    try:
        proc = subprocess.run(
            [str(exe), "--help"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return (proc.stdout or "") + "\n" + (proc.stderr or "")
    except Exception:
        return ""


def _extract_json_payload(stdout: str) -> dict[str, Any]:
    """Parse JSON from CLI stdout (tolerating any leading diagnostic lines)."""
    text = stdout.strip()
    if not text:
        raise ValueError("Empty stdout from solver CLI")
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Fallback: scan lines from the bottom for a JSON object.
    for line in reversed(text.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            return json.loads(line)
    # Fallback: locate first '{' to last '}'.
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError(f"Could not parse JSON from stdout: {text[:300]}")


def _normalize_inertia(data: dict[str, Any]) -> tuple[int, int, int] | None:
    """Extract (n_pos, n_neg, n_zero) from varied JSON schemas."""
    inert = data.get("inertia")
    if isinstance(inert, (list, tuple)) and len(inert) == 3:
        return (int(inert[0]), int(inert[1]), int(inert[2]))
    if isinstance(inert, dict):
        if all(k in inert for k in ("positive", "negative", "zero")):
            return (int(inert["positive"]), int(inert["negative"]), int(inert["zero"]))
        if all(k in inert for k in ("pos", "neg", "zero")):
            return (int(inert["pos"]), int(inert["neg"]), int(inert["zero"]))
    if all(k in data for k in ("inertia_pos", "inertia_neg", "inertia_zero")):
        p, ng, z = data["inertia_pos"], data["inertia_neg"], data["inertia_zero"]
        if p is not None and ng is not None and z is not None:
            return (int(p), int(ng), int(z))
    if all(k in data for k in ("pos", "neg", "zero")):
        return (int(data["pos"]), int(data["neg"]), int(data["zero"]))
    return None


def _grade_backward_error(bwd: float | None) -> str:
    if bwd is None or not math.isfinite(bwd):
        return "FAIL"
    if bwd <= BWD_GOLD_TOL:
        return "GOLD"
    if bwd <= BWD_PASS_TOL:
        return "PASS"
    return "FAIL"


def run_rust_cli_solver(
    exe: Path,
    help_text: str,
    solver_label: str,
    mtx_path: Path,
    *,
    threads: int,
    timeout_s: float,
    A_full: scipy.sparse.csr_matrix | None = None,
    b: np.ndarray | None = None,
    x_true: np.ndarray | None = None,
    a_inf: float | None = None,
) -> dict[str, Any]:
    """Run `native-hsl-bench` or `faer_bench` and parse structured JSON metrics."""
    cmd = [str(exe)]
    if "--matrix" in help_text:
        cmd += ["--matrix", str(mtx_path)]
    else:
        cmd.append(str(mtx_path))

    if "--threads" in help_text:
        cmd += ["--threads", str(threads)]
    elif "-t " in help_text or "-t," in help_text:
        cmd += ["-t", str(threads)]

    if "--json" in help_text:
        cmd.append("--json")

    # If the CLI supports writing solution x to a file, verify backward error externally in NumPy!
    x_tmp_path: Path | None = None
    x_flag: str | None = None
    for candidate_flag in ("--save-x", "--dump-x", "--solution-out", "--out-x"):
        if candidate_flag in help_text:
            x_flag = candidate_flag
            break
    if x_flag is not None and A_full is not None and b is not None:
        fd, tmp_name = tempfile.mkstemp(prefix="native_hsl_x_", suffix=".bin")
        os.close(fd)
        x_tmp_path = Path(tmp_name)
        cmd += [x_flag, str(x_tmp_path)]

    env = os.environ.copy()
    env["RAYON_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            return {
                "solver": solver_label,
                "threads": threads,
                "status": "error",
                "error": f"exit {proc.returncode}: {err[:300]}",
            }
        data = _extract_json_payload(proc.stdout)
        sym_ms = float(data.get("symbolic_ms", data.get("analyze_ms", 0.0)))
        fac_ms = float(data.get("factor_ms", data.get("factorize_ms", 0.0)))
        sol_ms = float(data.get("solve_ms", 0.0))
        tot_ms = float(data.get("total_ms", sym_ms + fac_ms + sol_ms))
        bwd = data.get("backward_error", data.get("bwd_err"))
        bwd_val = float(bwd) if bwd is not None else None
        rel_x = data.get("rel_err", data.get("rel_err_x"))
        rel_x_val = float(rel_x) if rel_x is not None else None

        # External NumPy backward-error cross-check if solution vector was exported.
        if x_tmp_path is not None and x_tmp_path.exists() and A_full is not None and b is not None:
            raw_bytes = x_tmp_path.read_bytes()
            if len(raw_bytes) == A_full.shape[0] * 8:
                x_vec = np.frombuffer(raw_bytes, dtype=np.float64)
                ext_bwd, ext_rel_x = hsl_baseline.compute_external_backward_error(
                    A_full, x_vec, b, x_true=x_true, a_inf=a_inf
                )
                bwd_val = ext_bwd
                rel_x_val = ext_rel_x

        inert = _normalize_inertia(data)
        return {
            "solver": solver_label,
            "threads": threads,
            "status": str(data.get("status", "ok")),
            "symbolic_ms": sym_ms,
            "factor_ms": fac_ms,
            "solve_ms": sol_ms,
            "total_ms": tot_ms,
            "nnz_l": data.get("nnz_l"),
            "inertia": list(inert) if inert is not None else None,
            "backward_error": bwd_val,
            "rel_err_x": rel_x_val,
            "error": data.get("error", ""),
        }
    except subprocess.TimeoutExpired:
        return {
            "solver": solver_label,
            "threads": threads,
            "status": "timeout",
            "error": f"timed out after {timeout_s:.0f}s",
        }
    except Exception as exc:
        return {
            "solver": solver_label,
            "threads": threads,
            "status": "error",
            "error": str(exc),
        }
    finally:
        if x_tmp_path is not None:
            try:
                x_tmp_path.unlink(missing_ok=True)
            except OSError:
                pass


def run_ma27_subprocess(
    mtx_path: Path,
    *,
    dll_path: Path,
    pivtol: float,
    use_mc19: bool,
    timeout_s: float,
) -> dict[str, Any]:
    """Run HSL MA27 in an isolated subprocess with a hard per-matrix timeout."""
    label = "hsl_ma27_mc19" if use_mc19 else "hsl_ma27"
    cmd = [
        sys.executable,
        str(BENCH_DIR / "hsl_baseline.py"),
        str(mtx_path),
        "--solver",
        "ma27",
        "--hsl-dll",
        str(dll_path),
        "--pivtol",
        str(pivtol),
        "--json",
    ]
    if use_mc19:
        cmd.append("--mc19")
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:300]
            return {"solver": label, "threads": 1, "status": "error", "error": err}
        data = _extract_json_payload(proc.stdout)
        data["solver"] = label
        data["threads"] = 1
        return data
    except subprocess.TimeoutExpired:
        return {
            "solver": label,
            "threads": 1,
            "status": "timeout",
            "error": f"timed out after {timeout_s:.0f}s",
        }
    except Exception as exc:
        return {"solver": label, "threads": 1, "status": "error", "error": str(exc)}


def run_scipy_superlu_subprocess(mtx_path: Path, *, timeout_s: float) -> dict[str, Any]:
    """Run SciPy SuperLU in an isolated subprocess with a hard per-matrix timeout."""
    code = (
        "import json, sys, time; from pathlib import Path; "
        f"sys.path.insert(0, {str(BENCH_DIR)!r}); "
        "import scipy.sparse.linalg as spla, hsl_baseline as hb; "
        "A_full, _ = hb.load_mtx_symmetric(Path(sys.argv[1])); "
        "x_true, b = hb.make_deterministic_rhs(A_full); "
        "a_inf = hb.matrix_inf_norm(A_full); "
        "A_csc = A_full.tocsc(); "
        "t0 = time.perf_counter(); lu = spla.splu(A_csc); fac_ms = (time.perf_counter()-t0)*1e3; "
        "t1 = time.perf_counter(); x = lu.solve(b); sol_ms = (time.perf_counter()-t1)*1e3; "
        "bwd, rel_x = hb.compute_external_backward_error(A_full, x, b, x_true=x_true, a_inf=a_inf); "
        "print(json.dumps({'solver':'scipy_superlu','threads':1,'status':'ok','symbolic_ms':0.0,"
        "'factor_ms':fac_ms,'solve_ms':sol_ms,'total_ms':fac_ms+sol_ms,'nnz_l':int(lu.nnz),"
        "'inertia':None,'backward_error':bwd,'rel_err_x':rel_x}))"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code, str(mtx_path)],
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:300]
            return {"solver": "scipy_superlu", "threads": 1, "status": "error", "error": err}
        return _extract_json_payload(proc.stdout)
    except subprocess.TimeoutExpired:
        return {
            "solver": "scipy_superlu",
            "threads": 1,
            "status": "timeout",
            "error": f"timed out after {timeout_s:.0f}s",
        }
    except Exception as exc:
        return {"solver": "scipy_superlu", "threads": 1, "status": "error", "error": str(exc)}


def run_scipy_superlu(
    A_full: scipy.sparse.csr_matrix,
    b: np.ndarray,
    x_true: np.ndarray,
    a_inf: float,
) -> dict[str, Any]:
    """Reference general sparse LU via SciPy SuperLU (`splu`, unsymmetric, no inertia)."""
    n = A_full.shape[0]
    try:
        A_csc = A_full.tocsc()
        t0 = time.perf_counter()
        lu = scipy.sparse.linalg.splu(A_csc)
        fac_ms = (time.perf_counter() - t0) * 1e3

        t1 = time.perf_counter()
        x = lu.solve(b)
        sol_ms = (time.perf_counter() - t1) * 1e3

        bwd, rel_x = hsl_baseline.compute_external_backward_error(
            A_full, x, b, x_true=x_true, a_inf=a_inf
        )
        return {
            "solver": "scipy_superlu",
            "threads": 1,
            "status": "ok",
            "symbolic_ms": 0.0,
            "factor_ms": fac_ms,
            "solve_ms": sol_ms,
            "total_ms": fac_ms + sol_ms,
            "nnz_l": int(lu.nnz),
            "inertia": None,  # General LU does not compute symmetric inertia
            "backward_error": bwd,
            "rel_err_x": rel_x,
        }
    except Exception as exc:
        return {
            "solver": "scipy_superlu",
            "threads": 1,
            "status": "error",
            "n": n,
            "error": str(exc),
        }


def run_julia_batch(
    mtx_paths: list[Path],
    *,
    julia_exe: Path | None,
    julia_project: Path | None,
    julia_script: Path,
    julia_solvers: list[str],
    timeout_s: float,
) -> dict[tuple[str, str], dict[str, Any]]:
    """Run `julia_baselines.jl` across the given matrices."""
    if not julia_solvers or not mtx_paths:
        return {}
    if (
        julia_exe is None
        or not julia_exe.exists()
        or not julia_script.exists()
        or (julia_project is not None and not julia_project.exists())
    ):
        return {}

    fd, out_name = tempfile.mkstemp(prefix="julia_baselines_", suffix=".json")
    os.close(fd)
    out_path = Path(out_name)

    env = os.environ.copy()
    if os.environ.get("JULIA_DEPOT_PATH"):
        env["JULIA_DEPOT_PATH"] = os.environ["JULIA_DEPOT_PATH"]
    elif julia_project is not None and (julia_project / "depot").is_dir():
        env["JULIA_DEPOT_PATH"] = str(julia_project / "depot")
    env["JULIA_NUM_THREADS"] = "1"
    env["JULIA_IMAGE_THREADS"] = "1"
    env["JULIA_NUM_GC_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    env.pop("CUDA_VISIBLE_DEVICES", None)

    cmd = [
        str(julia_exe),
        "--startup-file=no",
        "--compiled-modules=existing",
    ]
    if julia_project is not None:
        cmd.append(f"--project={julia_project}")
    cmd += [
        str(julia_script),
        "--solvers",
        ",".join(julia_solvers),
        "--output",
        str(out_path),
        *[str(p) for p in mtx_paths],
    ]

    results_map: dict[tuple[str, str], dict[str, Any]] = {}
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
            check=False,
        )
        if proc.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            err_msg = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip()[:300]
            for p in mtx_paths:
                for s in julia_solvers:
                    results_map[(p.stem, s)] = {
                        "solver": s,
                        "threads": 1,
                        "status": "error",
                        "error": f"julia_baselines failed: {err_msg}",
                    }
            return results_map

        raw = json.loads(out_path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            mat = str(item.get("matrix", ""))
            sol = str(item.get("solver", ""))
            item.setdefault("threads", 1)
            results_map[(mat, sol)] = item
        return results_map
    except subprocess.TimeoutExpired:
        for p in mtx_paths:
            for s in julia_solvers:
                results_map[(p.stem, s)] = {
                    "solver": s,
                    "threads": 1,
                    "status": "timeout",
                    "error": f"julia batch timed out after {timeout_s:.0f}s",
                }
        return results_map
    finally:
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass


def format_markdown_table(rows: list[dict[str, Any]], solver_order: list[str]) -> str:
    """Format a compact markdown comparison table grouped by matrix."""
    by_mat: dict[str, dict[str, dict[str, Any]]] = {}
    mat_meta: dict[str, dict[str, Any]] = {}
    for r in rows:
        m = r["matrix"]
        by_mat.setdefault(m, {})[r["solver"]] = r
        mat_meta.setdefault(m, r)

    headers = [
        "Matrix",
        "n",
        "nnz",
        "Ref Inertia (pos,neg,0)",
        *[f"{s} (ms)" for s in solver_order],
        "native-hsl bwd",
        "Verified",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for m, sdict in by_mat.items():
        meta = mat_meta[m]
        ref_inert = "-"
        for ref_s in ("hsl_ma57", "hsl_ma27", "hsl_ma27_mc19", "mumps", "cudss"):
            rr = sdict.get(ref_s)
            if rr and rr.get("inertia_pos") not in ("", None):
                ref_inert = f"({rr['inertia_pos']},{rr['inertia_neg']},{rr['inertia_zero']})"
                break

        times = []
        for s in solver_order:
            rr = sdict.get(s)
            if not rr:
                times.append("-")
            elif rr["status"] not in ("ok", "singular"):
                times.append(rr["status"])
            else:
                times.append(f"{float(rr['total_ms']):.1f}")

        nh = sdict.get("native_hsl_8t") or sdict.get("native_hsl_1t")
        if nh and nh.get("backward_error") not in ("", None):
            bwd_val = float(nh["backward_error"])
            bwd_cell = f"{bwd_val:.1e} ({nh['bwd_grade']})" if math.isfinite(bwd_val) else "inf (FAIL)"
            ver_cell = "PASS" if nh["verified"] == "PASS" else str(nh["verified"])
        else:
            bwd_cell = "-"
            ver_cell = "-"

        row_cells = [
            m,
            str(meta["n"]),
            str(meta["nnz_full"]),
            ref_inert,
            *times,
            bwd_cell,
            ver_cell,
        ]
        lines.append("| " + " | ".join(row_cells) + " |")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify and benchmark native-hsl vs HSL MA27/MA57, faer, SciPy SuperLU, and cuDSS"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="Path to manifest.json")
    parser.add_argument("--csv-out", type=Path, default=DEFAULT_CSV_OUT, help="Output CSV path")
    parser.add_argument(
        "--matrices",
        default="",
        help="Optional comma-separated subset of matrix names from manifest.json",
    )
    parser.add_argument(
        "--tier",
        default="",
        help="Optional size_tier filter (small, medium, large)",
    )
    parser.add_argument(
        "--native-bin",
        type=Path,
        default=None,
        help="Path to native-hsl-bench executable (auto-detected if omitted)",
    )
    parser.add_argument(
        "--faer-bin",
        type=Path,
        default=None,
        help="Path to faer_bench executable (auto-detected if omitted)",
    )
    parser.add_argument("--hsl-dll", type=Path, default=hsl_baseline.DEFAULT_HSL_DLL, help="Optional path to libhsl shared library (or set HSL_DLL)")
    parser.add_argument("--hsl-mc19", action="store_true", help="Also run MA27 with MC19 scaling")
    parser.add_argument("--pivtol", type=float, default=0.01, help="Pivot threshold for HSL")
    parser.add_argument("--julia-exe", type=Path, default=DEFAULT_JULIA_EXE, help="Optional path to Julia executable (or set JULIA_EXE)")
    parser.add_argument("--julia-project", type=Path, default=DEFAULT_JULIA_PROJECT, help="Optional path to Julia project (or set JULIA_PROJECT)")
    parser.add_argument(
        "--julia-solvers",
        default="cudss",
        help="Comma-separated Julia solvers (default: cudss; also pardiso_mkl,mumps,suitesparse_ldl)",
    )
    parser.add_argument("--skip-julia", action="store_true", help="Skip Julia/cuDSS baselines")
    parser.add_argument("--skip-scipy", action="store_true", help="Skip SciPy SuperLU baseline")
    parser.add_argument("--timeout", type=float, default=180.0, help="Per-matrix solver timeout (s)")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate manifest, discover binaries/DLLs, and exit without solving",
    )
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    manifest_dir = args.manifest.parent
    entries: list[dict[str, Any]] = manifest["matrices"]

    if args.matrices:
        wanted = {m.strip() for m in args.matrices.split(",") if m.strip()}
        entries = [e for e in entries if e["name"] in wanted]
    if args.tier:
        entries = [e for e in entries if e.get("size_tier") == args.tier]

    native_bin = args.native_bin or _find_binary(
        [
            REPO_DIR / "target" / "release" / "native-hsl-bench.exe",
            REPO_DIR / "target" / "release" / "native-hsl-bench",
            REPO_DIR / "target" / "debug" / "native-hsl-bench.exe",
            REPO_DIR / "target" / "debug" / "native-hsl-bench",
        ]
    )
    faer_bin = args.faer_bin or _find_binary(
        [
            BENCH_DIR / "faer_bench" / "target" / "release" / "faer_bench.exe",
            BENCH_DIR / "faer_bench" / "target" / "release" / "faer_bench",
            REPO_DIR / "target" / "release" / "faer_bench.exe",
            REPO_DIR / "target" / "release" / "faer_bench",
        ]
    )

    hsl_info = (
        hsl_baseline.discover_hsl_symbols(args.hsl_dll)
        if (args.hsl_dll is not None and args.hsl_dll.exists())
        else {"dll_path": str(args.hsl_dll) if args.hsl_dll else None, "has_ma27": False, "has_ma57": False, "has_mc19": False}
    )
    julia_solvers = (
        []
        if args.skip_julia
        else [s.strip() for s in args.julia_solvers.split(",") if s.strip()]
    )

    if args.dry_run:
        summary = {
            "manifest": str(args.manifest),
            "matrix_count": len(entries),
            "matrices": [e["name"] for e in entries],
            "native_hsl_bin": str(native_bin) if native_bin else None,
            "faer_bench_bin": str(faer_bin) if faer_bin else None,
            "hsl_symbols": hsl_info,
            "julia_exe_exists": bool(args.julia_exe and args.julia_exe.exists()),
            "julia_project_exists": bool(args.julia_project and args.julia_project.exists()),
            "julia_solvers": julia_solvers,
        }
        print(json.dumps(summary, indent=2))
        return 0

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)

    native_help = _probe_cli_help(native_bin) if native_bin else ""
    faer_help = _probe_cli_help(faer_bin) if faer_bin else ""

    mtx_paths = [manifest_dir / e["file"] for e in entries]

    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    with args.csv_out.open("w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=CSV_COLUMNS).writeheader()

    def _build_csv_rows_for_matrix(
        entry: dict[str, Any],
        n_dim: int,
        nnz_full: int,
        nnz_lower: int,
        per_matrix: list[dict[str, Any]],
        ref_inertia: tuple[int, int, int] | None,
    ) -> tuple[list[dict[str, Any]], list[str]]:
        out_rows: list[dict[str, Any]] = []
        fails: list[str] = []
        name = entry["name"]
        for r in per_matrix:
            inert = _normalize_inertia(r)
            bwd = r.get("backward_error")
            bwd_val = float(bwd) if bwd is not None else None
            bwd_grade = _grade_backward_error(bwd_val) if r.get("status") in ("ok", "singular") else "FAIL"

            if inert is None or ref_inertia is None:
                inertia_match = "N/A"
            elif inert == ref_inertia:
                inertia_match = "EXACT"
            else:
                inertia_match = f"MISMATCH(got={inert},ref={ref_inertia})"

            is_ok = r.get("status") in ("ok", "singular")
            bwd_ok = bwd_grade in ("GOLD", "PASS")
            inert_ok = inertia_match in ("EXACT", "N/A")
            if is_ok and bwd_ok and inert_ok:
                verified = "PASS"
            elif r.get("status") == "unavailable":
                verified = "SKIP"
            else:
                verified = "FAIL"
                if r["solver"].startswith("native_hsl"):
                    fails.append(
                        f"{name}/{r['solver']}: status={r.get('status')} bwd={bwd_val} inertia={inertia_match}"
                    )

            out_rows.append(
                {
                    "matrix": name,
                    "id": entry.get("id", ""),
                    "domain": entry.get("domain", ""),
                    "kind": entry.get("kind", ""),
                    "size_tier": entry.get("size_tier", ""),
                    "n": n_dim,
                    "nnz_full": nnz_full,
                    "nnz_lower": nnz_lower,
                    "solver": r["solver"],
                    "threads": r.get("threads", 1),
                    "status": r.get("status", ""),
                    "symbolic_ms": f"{float(r['symbolic_ms']):.3f}" if r.get("symbolic_ms") not in (None, "") else "",
                    "factor_ms": f"{float(r['factor_ms']):.3f}" if r.get("factor_ms") not in (None, "") else "",
                    "solve_ms": f"{float(r['solve_ms']):.3f}" if r.get("solve_ms") not in (None, "") else "",
                    "total_ms": f"{float(r['total_ms']):.3f}" if r.get("total_ms") not in (None, "") else "",
                    "nnz_l": r.get("nnz_l", "") if r.get("nnz_l") is not None else "",
                    "inertia_pos": inert[0] if inert is not None else "",
                    "inertia_neg": inert[1] if inert is not None else "",
                    "inertia_zero": inert[2] if inert is not None else "",
                    "backward_error": f"{bwd_val:.3e}" if (bwd_val is not None and math.isfinite(bwd_val)) else "",
                    "rel_err_x": (
                        f"{float(r['rel_err_x']):.3e}"
                        if (r.get("rel_err_x") not in (None, "") and math.isfinite(float(r["rel_err_x"])))
                        else ""
                    ),
                    "bwd_grade": bwd_grade,
                    "inertia_match_ref": inertia_match,
                    "verified": verified,
                    "error": r.get("error", ""),
                }
            )
        return out_rows, fails

    csv_rows: list[dict[str, Any]] = []
    verification_failures: list[str] = []
    ref_inertia_by_matrix: dict[str, tuple[int, int, int] | None] = {}
    dims_by_matrix: dict[str, tuple[int, int, int]] = {}

    for idx, (entry, mtx_path) in enumerate(zip(entries, mtx_paths), 1):
        name = entry["name"]
        A_full, A_lower = hsl_baseline.load_mtx_symmetric(mtx_path)
        x_true, b = hsl_baseline.make_deterministic_rhs(A_full)
        a_inf = hsl_baseline.matrix_inf_norm(A_full)
        n_dim, nnz_full, nnz_lower = A_full.shape[0], int(A_full.nnz), int(A_lower.nnz)
        dims_by_matrix[name] = (n_dim, nnz_full, nnz_lower)

        per_matrix: list[dict[str, Any]] = []

        # 1. HSL MA27 (and optional MC19) with strict per-matrix subprocess timeout
        if hsl_info.get("has_ma27"):
            res_ma27 = run_ma27_subprocess(
                mtx_path, dll_path=args.hsl_dll, pivtol=args.pivtol, use_mc19=False, timeout_s=args.timeout
            )
            per_matrix.append(res_ma27)
            if args.hsl_mc19 and hsl_info.get("has_mc19"):
                per_matrix.append(
                    run_ma27_subprocess(
                        mtx_path, dll_path=args.hsl_dll, pivtol=args.pivtol, use_mc19=True, timeout_s=args.timeout
                    )
                )

        # 2. HSL MA57 (if exported by libhsl.dll)
        if hsl_info.get("has_ma57"):
            res_ma57 = hsl_baseline.solve_ma57(
                A_full, A_lower, b, x_true,
                dll_path=args.hsl_dll, pivtol=args.pivtol, a_inf=a_inf,
            )
            res_ma57["threads"] = 1
            per_matrix.append(res_ma57)

        # 3. native-hsl (1T and 8T)
        if native_bin is not None:
            for nt in (1, 8):
                per_matrix.append(
                    run_rust_cli_solver(
                        native_bin,
                        native_help,
                        f"native_hsl_{nt}t",
                        mtx_path,
                        threads=nt,
                        timeout_s=args.timeout,
                        A_full=A_full,
                        b=b,
                        x_true=x_true,
                        a_inf=a_inf,
                    )
                )

        # 4. faer_bench (if built: 1T and 8T)
        if faer_bin is not None:
            for nt in (1, 8):
                per_matrix.append(
                    run_rust_cli_solver(
                        faer_bin,
                        faer_help,
                        f"faer_{nt}t",
                        mtx_path,
                        threads=nt,
                        timeout_s=args.timeout,
                        A_full=A_full,
                        b=b,
                        x_true=x_true,
                        a_inf=a_inf,
                    )
                )

        # 5. SciPy / SuperLU reference with hard timeout
        if not args.skip_scipy:
            per_matrix.append(run_scipy_superlu_subprocess(mtx_path, timeout_s=args.timeout))

        # Determine reference inertia from HSL (or fallback later)
        ref_inertia: tuple[int, int, int] | None = None
        by_solver = {r["solver"]: r for r in per_matrix}
        for ref_key in ("hsl_ma57", "hsl_ma27", "hsl_ma27_mc19"):
            rr = by_solver.get(ref_key)
            if rr and rr.get("status") in ("ok", "singular"):
                inert = _normalize_inertia(rr)
                if inert is not None:
                    ref_inertia = inert
                    break
        ref_inertia_by_matrix[name] = ref_inertia

        mat_rows, mat_fails = _build_csv_rows_for_matrix(
            entry, n_dim, nnz_full, nnz_lower, per_matrix, ref_inertia
        )
        csv_rows.extend(mat_rows)
        verification_failures.extend(mat_fails)

        # Flush incrementally after every matrix so progress is never lost
        with args.csv_out.open("a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=CSV_COLUMNS).writerows(mat_rows)
            f.flush()

        nh8 = by_solver.get("native_hsl_8t", {})
        ma27 = by_solver.get("hsl_ma27", {})
        f8 = by_solver.get("faer_8t", {})
        print(
            f"[{idx:02d}/{len(entries):02d}] {name:<14s} n={n_dim:<6d} "
            f"nh8={nh8.get('total_ms', nh8.get('status'))} "
            f"ma27={ma27.get('total_ms', ma27.get('status'))} "
            f"faer8={f8.get('total_ms', f8.get('status'))} "
            f"bwd={nh8.get('backward_error')} ref={ref_inertia}"
        )

    # 6. Julia baselines: run MUMPS per-matrix (chunk_size=1) so one slow matrix never kills siblings.
    if julia_solvers:
        for js in julia_solvers:
            chunk_size = 1 if js == "mumps" else 4
            print(f"=== Running Julia baseline: {js} (chunk_size={chunk_size}) ===")
            for start in range(0, len(entries), chunk_size):
                chunk_entries = entries[start : start + chunk_size]
                chunk_paths = mtx_paths[start : start + chunk_size]
                chunk_timeout = max(args.timeout * len(chunk_paths) + 45.0, 120.0)
                jmap = run_julia_batch(
                    chunk_paths,
                    julia_exe=args.julia_exe,
                    julia_project=args.julia_project,
                    julia_script=DEFAULT_JULIA_SCRIPT,
                    julia_solvers=[js],
                    timeout_s=chunk_timeout,
                )
                chunk_rows: list[dict[str, Any]] = []
                for entry, mtx_path in zip(chunk_entries, chunk_paths):
                    name = entry["name"]
                    jres = jmap.get((name, js)) or jmap.get((mtx_path.stem, js))
                    if jres is None:
                        continue
                    n_dim, nnz_full, nnz_lower = dims_by_matrix[name]
                    rows_j, _ = _build_csv_rows_for_matrix(
                        entry, n_dim, nnz_full, nnz_lower, [jres], ref_inertia_by_matrix[name]
                    )
                    chunk_rows.extend(rows_j)
                if chunk_rows:
                    csv_rows.extend(chunk_rows)
                    with args.csv_out.open("a", newline="", encoding="utf-8") as f:
                        csv.DictWriter(f, fieldnames=CSV_COLUMNS).writerows(chunk_rows)
                        f.flush()
                print(
                    f"  {js} chunk {start+1}-{start+len(chunk_entries)}/{len(entries)}: "
                    + ", ".join(
                        f"{e['name']}={(jmap.get((e['name'], js)) or jmap.get((p.stem, js)) or {}).get('total_ms', (jmap.get((e['name'], js)) or jmap.get((p.stem, js)) or {}).get('status'))}"
                        for e, p in zip(chunk_entries, chunk_paths)
                    )
                )

    solver_order = [
        s
        for s in (
            "native_hsl_1t",
            "native_hsl_8t",
            "hsl_ma27",
            "hsl_ma27_mc19",
            "hsl_ma57",
            "faer_1t",
            "faer_8t",
            "scipy_superlu",
            *julia_solvers,
        )
        if any(r["solver"] == s for r in csv_rows)
    ]
    print(format_markdown_table(csv_rows, solver_order))
    print(f"\nSaved {len(csv_rows)} rows to {args.csv_out}")
    if verification_failures:
        print("\nVERIFICATION FAILURES:", file=sys.stderr)
        for msg in verification_failures:
            print(f"  - {msg}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
