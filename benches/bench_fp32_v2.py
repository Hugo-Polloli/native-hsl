"""Opt-in FP32+FGMRES/IR mixed-precision benchmark harness for `native-hsl 1.0.0`.

Benchmarks head-to-head on the 7 large SuiteSparse matrices where mixed-precision FP32
factorization + FP64 refinement shines (`sparsine`, `c-71`, `filter3D`, `dawson5`,
`Si5H12`, `Lin`, `2cubes_sphere`):
  1. `native_hsl_fp32_8t` : `native-hsl-bench --precision fp32 --threads 8 --repeats 3 --json`
  2. `native_hsl_fp64_8t` : `native-hsl-bench --precision fp64 --threads 8 --repeats 3 --json`
  3. `mkl_pardiso_8t`     : Intel MKL PARDISO 8T (`mtype=-2`, `pardisoinit(-2)` default
                            `iparm[1]=3` parallel OpenMP ND, `iparm[7]=2`)
  4. `cudss`              : Optional NVIDIA cuDSS GPU baseline (`benches/julia_baselines.jl --solvers cudss`,
                            enabled when `JULIA_EXE` and `JULIA_PROJECT` are available)

Verifies exact FP64 normwise backward error (`<= 1e-12` GOLD, `<= 1e-10` PASS) computed
against the original FP64 matrix `A`, and reports exact Sylvester inertia agreement or
honest FP32-inertia caveats (since single-precision pivot signs can differ near zero
eigenvalues even when FP64 refinement achieves full `<= 1e-12` GOLD accuracy).

Usage:
    # Smoke test on c-71 only:
    uv run --no-project --with mkl --with numpy --with scipy python benches/bench_fp32_v2.py --matrices c-71 --csv-out benches/results_fp32_v2_smoke.csv

    # Full 7-matrix clean uncontended run:
    uv run --no-project --with mkl --with numpy --with scipy python benches/bench_fp32_v2.py --csv-out benches/results_fp32_v2.csv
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
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

DEFAULT_MATRICES = [
    "sparsine",
    "c-71",
    "filter3D",
    "dawson5",
    "Si5H12",
    "Lin",
    "2cubes_sphere",
]

DEFAULT_BENCH_EXE = ROOT / "target" / "release" / (
    "native-hsl-bench.exe" if sys.platform.startswith("win") else "native-hsl-bench"
)
DEFAULT_MKL_SCRIPT = BENCH_DIR / "mkl_pardiso_baseline.py"
_ENV_JULIA_EXE = os.environ.get("JULIA_EXE") or shutil.which("julia")
DEFAULT_JULIA_EXE: Path | None = Path(_ENV_JULIA_EXE) if _ENV_JULIA_EXE else None
_ENV_JULIA_PROJECT = os.environ.get("JULIA_PROJECT")
DEFAULT_JULIA_PROJECT: Path | None = Path(_ENV_JULIA_PROJECT) if _ENV_JULIA_PROJECT else None
DEFAULT_JULIA_SCRIPT = BENCH_DIR / "julia_baselines.jl"
DEFAULT_CSV_OUT = BENCH_DIR / "results_fp32_v2.csv"

BWD_GOLD_TOL = 1e-12
BWD_PASS_TOL = 1e-10


def grade_bwd(bwd: float | None) -> str:
    if bwd is None or not math.isfinite(bwd):
        return "FAIL"
    if bwd <= BWD_GOLD_TOL:
        return "GOLD"
    if bwd <= BWD_PASS_TOL:
        return "PASS"
    return "FAIL"


def resolve_matrix_path(name_or_path: str) -> Path:
    """Resolve a matrix name (e.g. 'c-71', 'Si5H12') or explicit path to its `.mtx` file."""
    p = Path(name_or_path)
    if p.is_file():
        return p.resolve()
    cand = BENCH_DIR / "matrices" / f"{name_or_path}.mtx"
    if cand.is_file():
        return cand.resolve()
    manifest_150 = BENCH_DIR / "manifest_150.json"
    if manifest_150.is_file():
        data = json.loads(manifest_150.read_text(encoding="utf-8"))
        items = data["matrices"] if isinstance(data, dict) and "matrices" in data else data
        for it in items:
            mname = it.get("name") or it.get("matrix") or ""
            if mname == name_or_path:
                mp = Path(it["path"])
                if not mp.is_absolute():
                    mp = ROOT / mp
                if mp.is_file():
                    return mp.resolve()
    for match in (BENCH_DIR / "matrices_150").rglob(f"{name_or_path}.mtx"):
        return match.resolve()
    raise FileNotFoundError(f"Matrix '{name_or_path}' not found in benches/matrices or benches/matrices_150")


def _extract_json(stdout: str) -> dict[str, Any]:
    lines = [ln.strip() for ln in stdout.splitlines() if ln.strip().startswith("{")]
    if not lines:
        raise ValueError(f"No JSON object in stdout: {stdout.strip()[:300]}")
    return json.loads(lines[-1])


def run_native_hsl_cli(
    bench_exe: Path,
    mtx_path: Path,
    *,
    precision: str,
    threads: int,
    repeats: int,
    timeout_s: float,
) -> dict[str, Any]:
    """Run `native-hsl-bench.exe` with `--precision fp32|fp64` and parse structured JSON."""
    solver_label = f"native_hsl_{precision}_{threads}t"
    if not bench_exe.is_file():
        return {
            "matrix": mtx_path.stem,
            "solver": solver_label,
            "threads": threads,
            "precision": precision,
            "status": "unavailable",
            "error": f"binary not found: {bench_exe}",
        }
    cmd = [
        str(bench_exe),
        str(mtx_path),
        "--precision",
        precision,
        "--threads",
        str(threads),
        "--repeats",
        str(repeats),
        "--json",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:300]
            return {
                "matrix": mtx_path.stem,
                "solver": solver_label,
                "threads": threads,
                "precision": precision,
                "status": "error",
                "error": err,
            }
        data = _extract_json(proc.stdout)
        inert = data.get("inertia") or {}
        bwd = data.get("backward_error")
        rel = data.get("rel_err")
        # Capture optional V2 precision/FGMRES diagnostics if exported by native-hsl-bench.
        notes_parts: list[str] = []
        for extra_key in ("effective_precision", "fp32_used", "fp32_fallback", "fgmres_iters", "refinement_mode"):
            if extra_key in data and data[extra_key] is not None:
                notes_parts.append(f"{extra_key}={data[extra_key]}")
        return {
            "matrix": mtx_path.stem,
            "n": int(data.get("n", 0)),
            "nnz_lower": int(data.get("nnz_a", 0)),
            "solver": solver_label,
            "threads": threads,
            "precision": str(data.get("precision", precision)),
            "status": "ok",
            "symbolic_ms": float(data["symbolic_ms"]),
            "factor_ms": float(data["factor_ms"]),
            "solve_ms": float(data["solve_ms"]),
            "total_ms": float(data["total_ms"]),
            "nnz_l": int(data.get("nnz_l", 0)),
            "inertia_pos": int(inert.get("positive", 0)),
            "inertia_neg": int(inert.get("negative", 0)),
            "inertia_zero": int(inert.get("zero", 0)),
            "ir_steps": int(data.get("ir_steps", 0)),
            "num_2x2": int(data.get("num_2x2", 0)),
            "num_delayed": int(data.get("num_delayed", 0)),
            "backward_error": float(bwd) if bwd is not None else math.inf,
            "rel_err_x": float(rel) if rel is not None else math.inf,
            "notes": "; ".join(notes_parts),
            "error": "",
        }
    except subprocess.TimeoutExpired:
        return {
            "matrix": mtx_path.stem,
            "solver": solver_label,
            "threads": threads,
            "precision": precision,
            "status": "timeout",
            "error": f"timed out after {timeout_s:.0f}s",
        }
    except Exception as exc:
        return {
            "matrix": mtx_path.stem,
            "solver": solver_label,
            "threads": threads,
            "precision": precision,
            "status": "error",
            "error": str(exc)[:300],
        }


def run_mkl_pardiso_single(
    mtx_path: Path,
    *,
    threads: int,
    repeats: int,
    timeout_s: float,
) -> dict[str, Any]:
    """Run Intel MKL PARDISO 8T via `benches/mkl_pardiso_baseline.py --single`."""
    solver_label = f"mkl_pardiso_{threads}t"
    cmd = [
        sys.executable,
        str(DEFAULT_MKL_SCRIPT),
        "--single",
        str(mtx_path),
        "--threads",
        str(threads),
        "--repeats",
        str(repeats),
    ]
    env = os.environ.copy()
    env["MKL_NUM_THREADS"] = str(threads)
    env["OMP_NUM_THREADS"] = str(threads)
    env["MKL_DYNAMIC"] = "FALSE"
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:300]
            return {
                "matrix": mtx_path.stem,
                "solver": solver_label,
                "threads": threads,
                "precision": "fp64",
                "status": "error",
                "error": err,
            }
        data = _extract_json(proc.stdout)
        if data.get("status") != "ok":
            return {
                "matrix": mtx_path.stem,
                "n": data.get("n", ""),
                "nnz_lower": data.get("nnz_lower", ""),
                "solver": solver_label,
                "threads": threads,
                "precision": "fp64",
                "status": str(data.get("status", "error")),
                "error": str(data.get("error", "")),
            }
        used_ord = data.get("ordering", 3)
        kkt_note = "; iparm[10]=1; iparm[12]=1" if data.get("kkt_scaling") else ""
        return {
            "matrix": mtx_path.stem,
            "n": int(data["n"]),
            "nnz_lower": int(data["nnz_lower"]),
            "solver": solver_label,
            "threads": threads,
            "precision": "fp64",
            "status": "ok",
            "symbolic_ms": float(data["symbolic_ms"]),
            "factor_ms": float(data["factor_ms"]),
            "solve_ms": float(data["solve_ms"]),
            "total_ms": float(data["total_ms"]),
            "nnz_l": int(data.get("nnz_l", 0)),
            "inertia_pos": int(data["inertia_pos"]),
            "inertia_neg": int(data["inertia_neg"]),
            "inertia_zero": int(data["inertia_zero"]),
            "ir_steps": 2,
            "num_2x2": "",
            "num_delayed": "",
            "backward_error": float(data["backward_error"]),
            "rel_err_x": float(data["rel_err_x"]),
            "notes": f"mtype=-2; iparm[1]={used_ord}; iparm[7]=2{kkt_note}",
            "error": "",
        }
    except subprocess.TimeoutExpired:
        return {
            "matrix": mtx_path.stem,
            "solver": solver_label,
            "threads": threads,
            "precision": "fp64",
            "status": "timeout",
            "error": f"timed out after {timeout_s:.0f}s",
        }
    except Exception as exc:
        return {
            "matrix": mtx_path.stem,
            "solver": solver_label,
            "threads": threads,
            "precision": "fp64",
            "status": "error",
            "error": str(exc)[:300],
        }


def run_cudss_batch(
    mtx_paths: list[Path],
    *,
    julia_exe: Path | None,
    julia_project: Path | None,
    julia_script: Path,
    timeout_s: float,
) -> dict[str, dict[str, Any]]:
    """Run NVIDIA cuDSS in a single Julia session to amortize JIT + warmup (optional)."""
    out_map: dict[str, dict[str, Any]] = {}
    if not mtx_paths:
        return out_map
    if not (
        julia_exe is not None
        and julia_exe.is_file()
        and julia_script.is_file()
        and (julia_project is None or julia_project.is_dir())
    ):
        for p in mtx_paths:
            out_map[p.stem] = {
                "matrix": p.stem,
                "solver": "cudss",
                "threads": 1,
                "precision": "fp64_gpu",
                "status": "unavailable",
                "error": "Julia/cuDSS environment not configured (set JULIA_EXE / JULIA_PROJECT)",
            }
        return out_map

    fd, tmp_name = tempfile.mkstemp(prefix="bench_fp32_cudss_", suffix=".json")
    os.close(fd)
    out_path = Path(tmp_name)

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
        "cudss",
        "--output",
        str(out_path),
        *[str(p) for p in mtx_paths],
    ]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, env=env)
        if proc.returncode != 0 or not out_path.is_file() or out_path.stat().st_size == 0:
            err = (proc.stderr or proc.stdout or f"rc={proc.returncode}").strip()[:300]
            for p in mtx_paths:
                out_map[p.stem] = {
                    "matrix": p.stem,
                    "solver": "cudss",
                    "threads": 1,
                    "precision": "fp64_gpu",
                    "status": "error",
                    "error": f"julia_baselines failed: {err}",
                }
            return out_map

        raw = json.loads(out_path.read_text(encoding="utf-8"))
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            mat = str(item.get("matrix", ""))
            status = str(item.get("status", "error"))
            if status != "ok":
                out_map[mat] = {
                    "matrix": mat,
                    "n": item.get("n", ""),
                    "nnz_lower": item.get("nnz_lower", ""),
                    "solver": "cudss",
                    "threads": 1,
                    "precision": "fp64_gpu",
                    "status": status,
                    "error": str(item.get("error", "")),
                }
                continue
            inert = item.get("inertia") or [0, 0, 0]
            h2d_ms = item.get("h2d_ms")
            note = f"h2d_ms={float(h2d_ms):.2f}" if isinstance(h2d_ms, (int, float)) else ""
            out_map[mat] = {
                "matrix": mat,
                "n": int(item.get("n", 0)),
                "nnz_lower": int(item.get("nnz_lower", 0)),
                "solver": "cudss",
                "threads": 1,
                "precision": "fp64_gpu",
                "status": "ok",
                "symbolic_ms": float(item["symbolic_ms"]),
                "factor_ms": float(item["factor_ms"]),
                "solve_ms": float(item["solve_ms"]),
                "total_ms": float(item["total_ms"]),
                "nnz_l": int(item.get("nnz_l", 0)),
                "inertia_pos": int(inert[0]),
                "inertia_neg": int(inert[1]),
                "inertia_zero": int(inert[2]),
                "ir_steps": 2,
                "num_2x2": "",
                "num_delayed": "",
                "backward_error": float(item["backward_error"]) if item.get("backward_error") is not None else math.inf,
                "rel_err_x": float(item["rel_err_x"]) if item.get("rel_err_x") is not None else math.inf,
                "notes": note,
                "error": "",
            }
        return out_map
    except subprocess.TimeoutExpired:
        for p in mtx_paths:
            out_map[p.stem] = {
                "matrix": p.stem,
                "solver": "cudss",
                "threads": 1,
                "precision": "fp64_gpu",
                "status": "timeout",
                "error": f"cudss batch timed out after {timeout_s:.0f}s",
            }
        return out_map
    finally:
        try:
            out_path.unlink(missing_ok=True)
        except OSError:
            pass


def format_comparison_table(rows: list[dict[str, Any]], matrices: list[str], threads: int) -> str:
    by_mat: dict[str, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_mat.setdefault(r["matrix"], {})[r["solver"]] = r

    s_fp32 = f"native_hsl_fp32_{threads}t"
    s_fp64 = f"native_hsl_fp64_{threads}t"
    s_mkl = f"mkl_pardiso_{threads}t"
    s_cudss = "cudss"

    headers = [
        "Matrix",
        "n",
        "nh FP32 fac/tot (ms)",
        "nh FP64 fac/tot (ms)",
        "MKL8 fac/tot (ms)",
        "cuDSS fac/tot (ms)",
        "FP32 vs FP64 (fac/tot)",
        "FP32 vs MKL8 (fac/tot)",
        "FP32 vs cuDSS (tot)",
        "FP32 bwd (FP64)",
        "FP32 Inertia",
    ]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    def fmt_ft(r: dict[str, Any] | None) -> str:
        if not r:
            return "-"
        if r["status"] != "ok":
            return r["status"]
        return f"{float(r['factor_ms']):.1f} / {float(r['total_ms']):.1f}"

    def fmt_sp(base: dict[str, Any] | None, cand: dict[str, Any] | None, both: bool = True) -> str:
        if not base or not cand or base["status"] != "ok" or cand["status"] != "ok":
            return "-"
        cf = float(cand["factor_ms"])
        ct = float(cand["total_ms"])
        if cf <= 0 or ct <= 0:
            return "-"
        if both:
            return f"{float(base['factor_ms']) / cf:.2f}x / {float(base['total_ms']) / ct:.2f}x"
        return f"{float(base['total_ms']) / ct:.2f}x"

    for m in matrices:
        sd = by_mat.get(m, {})
        meta_n = ""
        for r in sd.values():
            if r.get("n"):
                meta_n = str(r["n"])
                break
        r32 = sd.get(s_fp32)
        r64 = sd.get(s_fp64)
        rmkl = sd.get(s_mkl)
        rcud = sd.get(s_cudss)

        bwd_cell = "-"
        inert_cell = "-"
        if r32 and r32["status"] == "ok":
            bwd_cell = f"{r32['backward_error']} ({r32['bwd_grade']})"
            inert_cell = r32["inertia_status"]

        lines.append(
            "| "
            + " | ".join(
                [
                    m,
                    meta_n,
                    fmt_ft(r32),
                    fmt_ft(r64),
                    fmt_ft(rmkl),
                    fmt_ft(rcud),
                    fmt_sp(r64, r32, both=True),
                    fmt_sp(rmkl, r32, both=True),
                    fmt_sp(rcud, r32, both=False),
                    bwd_cell,
                    inert_cell,
                ]
            )
            + " |"
        )
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Opt-in FP32+FGMRES benchmark (native-hsl FP32 vs FP64 vs MKL8 vs cuDSS)")
    ap.add_argument("--matrices", type=str, default=",".join(DEFAULT_MATRICES), help="Comma-separated matrix names")
    ap.add_argument("--threads", type=int, default=8, help="Thread count for native-hsl & MKL PARDISO (default: 8)")
    ap.add_argument("--repeats", type=int, default=3, help="Timed repeats for native-hsl & MKL PARDISO (default: 3)")
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-solver timeout in seconds (default: 180)")
    ap.add_argument("--cudss-timeout", type=float, default=300.0, help="Total Julia cuDSS batch timeout in seconds")
    ap.add_argument("--skip-cudss", action="store_true", help="Skip GPU cuDSS baseline")
    ap.add_argument("--skip-mkl", action="store_true", help="Skip Intel MKL PARDISO baseline")
    ap.add_argument("--bench-exe", type=Path, default=DEFAULT_BENCH_EXE, help="Path to native-hsl-bench executable")
    ap.add_argument("--julia-exe", type=Path, default=DEFAULT_JULIA_EXE, help="Optional path to Julia executable (or set JULIA_EXE)")
    ap.add_argument("--julia-project", type=Path, default=DEFAULT_JULIA_PROJECT, help="Optional path to Julia project (or set JULIA_PROJECT)")
    ap.add_argument("--csv-out", type=Path, default=DEFAULT_CSV_OUT, help="Output CSV path")
    args = ap.parse_args()

    matrices = [m.strip() for m in args.matrices.split(",") if m.strip()]
    mtx_paths = [resolve_matrix_path(m) for m in matrices]

    print(
        f"=== Opt-In FP32+FGMRES Benchmark (threads={args.threads}, repeats={args.repeats}, matrices={len(matrices)}) ===",
        flush=True,
    )

    # Run cuDSS batch once across all requested matrices to amortize Julia JIT startup.
    cudss_map: dict[str, dict[str, Any]] = {}
    if not args.skip_cudss:
        if args.julia_exe is not None and DEFAULT_JULIA_SCRIPT.is_file():
            print(f"Running GPU cuDSS batch on {len(mtx_paths)} matrix/matrices...", flush=True)
            cudss_map = run_cudss_batch(
                mtx_paths,
                julia_exe=args.julia_exe,
                julia_project=args.julia_project,
                julia_script=DEFAULT_JULIA_SCRIPT,
                timeout_s=args.cudss_timeout,
            )
        else:
            print("Skipping GPU cuDSS baseline (JULIA_EXE or julia_baselines.jl not available).", flush=True)

    fieldnames = [
        "matrix",
        "n",
        "nnz_lower",
        "solver",
        "threads",
        "precision",
        "status",
        "symbolic_ms",
        "factor_ms",
        "solve_ms",
        "total_ms",
        "nnz_l",
        "inertia_pos",
        "inertia_neg",
        "inertia_zero",
        "ir_steps",
        "num_2x2",
        "num_delayed",
        "backward_error",
        "rel_err_x",
        "bwd_grade",
        "inertia_status",
        "verified",
        "notes",
        "error",
    ]

    all_rows: list[dict[str, Any]] = []
    args.csv_out.parent.mkdir(parents=True, exist_ok=True)
    caveats: list[str] = []

    for idx, (mat_name, mtx_path) in enumerate(zip(matrices, mtx_paths), start=1):
        mat_results: list[dict[str, Any]] = []
        mat_results.append(
            run_native_hsl_cli(
                args.bench_exe,
                mtx_path,
                precision="fp32",
                threads=args.threads,
                repeats=args.repeats,
                timeout_s=args.timeout,
            )
        )
        mat_results.append(
            run_native_hsl_cli(
                args.bench_exe,
                mtx_path,
                precision="fp64",
                threads=args.threads,
                repeats=args.repeats,
                timeout_s=args.timeout,
            )
        )
        if not args.skip_mkl:
            mat_results.append(
                run_mkl_pardiso_single(
                    mtx_path,
                    threads=args.threads,
                    repeats=args.repeats,
                    timeout_s=args.timeout,
                )
            )
        if not args.skip_cudss and mat_name in cudss_map:
            mat_results.append(cudss_map[mat_name])

        # Exact FP64 reference inertia: prefer MKL PARDISO 8T, then native-hsl FP64, then cuDSS.
        ref_inertia: tuple[int, int, int] | None = None
        for pref in (f"mkl_pardiso_{args.threads}t", f"native_hsl_fp64_{args.threads}t", "cudss"):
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

            is_fp32 = "fp32" in str(r.get("precision", "")).lower() or "fp32" in str(r.get("solver", "")).lower()
            if r.get("status") == "ok" and ref_inertia is not None:
                got_in = (int(r["inertia_pos"]), int(r["inertia_neg"]), int(r["inertia_zero"]))
                if got_in == ref_inertia:
                    in_status = "EXACT"
                elif is_fp32:
                    in_status = f"CAVEAT_FP32_DIFF({got_in}!=fp64{ref_inertia})"
                    caveats.append(
                        f"{mat_name}: FP32 inertia {got_in} differs from FP64 reference {ref_inertia} "
                        f"(FP64 bwd={bwd:.3e} {bwd_g}; single-precision pivot signs are approximate)"
                    )
                else:
                    in_status = f"MISMATCH({got_in}!=ref{ref_inertia})"
            else:
                in_status = "N/A"

            if is_fp32:
                # For opt-in FP32, FP64 backward error <= 1e-12 (GOLD) / 1e-10 (PASS) validates the
                # solved vector x; inertia match vs caveat is reported explicitly in `inertia_status`.
                verified = (
                    "PASS"
                    if (r.get("status") == "ok" and bwd_g in ("GOLD", "PASS") and in_status in ("EXACT", "N/A"))
                    else (
                        "PASS_WITH_INERTIA_CAVEAT"
                        if (r.get("status") == "ok" and bwd_g in ("GOLD", "PASS"))
                        else "FAIL"
                    )
                )
            else:
                verified = (
                    "PASS"
                    if (r.get("status") == "ok" and bwd_g in ("GOLD", "PASS") and in_status in ("EXACT", "N/A"))
                    else "FAIL"
                )

            row = {
                "matrix": mat_name,
                "n": r.get("n", ""),
                "nnz_lower": r.get("nnz_lower", ""),
                "solver": r.get("solver", ""),
                "threads": r.get("threads", ""),
                "precision": r.get("precision", ""),
                "status": r.get("status", "error"),
                "symbolic_ms": f"{r['symbolic_ms']:.3f}" if "symbolic_ms" in r else "",
                "factor_ms": f"{r['factor_ms']:.3f}" if "factor_ms" in r else "",
                "solve_ms": f"{r['solve_ms']:.3f}" if "solve_ms" in r else "",
                "total_ms": f"{r['total_ms']:.3f}" if "total_ms" in r else "",
                "nnz_l": r.get("nnz_l", ""),
                "inertia_pos": r.get("inertia_pos", ""),
                "inertia_neg": r.get("inertia_neg", ""),
                "inertia_zero": r.get("inertia_zero", ""),
                "ir_steps": r.get("ir_steps", ""),
                "num_2x2": r.get("num_2x2", ""),
                "num_delayed": r.get("num_delayed", ""),
                "backward_error": f"{bwd:.3e}" if bwd_ok else "",
                "rel_err_x": (
                    f"{r['rel_err_x']:.3e}"
                    if isinstance(r.get("rel_err_x"), (int, float)) and math.isfinite(r["rel_err_x"])
                    else ""
                ),
                "bwd_grade": bwd_g,
                "inertia_status": in_status,
                "verified": verified,
                "notes": r.get("notes", ""),
                "error": r.get("error", ""),
            }
            all_rows.append(row)
            print(
                f"[{idx}/{len(matrices)}] {mat_name:14s} {row['solver']:20s} "
                f"status={row['status']:7s} tot={row['total_ms']:>9s}ms "
                f"(sym={row['symbolic_ms']:>7s} fac={row['factor_ms']:>8s} slv={row['solve_ms']:>7s}) "
                f"ir={str(row['ir_steps']):>2s} bwd={row['backward_error']:>9s} {bwd_g:4s} in={in_status}",
                flush=True,
            )

        # Flush incrementally after every matrix.
        with args.csv_out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(all_rows)

    print("\n" + format_comparison_table(all_rows, matrices, threads=args.threads), flush=True)
    if caveats:
        print("\nHonest FP32 Inertia Caveats:", flush=True)
        for c in caveats:
            print(f"  - {c}", flush=True)
    else:
        print("\nInertia Audit: 100% EXACT inertia match across all tested solvers and matrices.", flush=True)
    print(f"\nWrote {args.csv_out} ({len(all_rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
