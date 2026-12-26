"""Clean uncontended benchmark runner for native-hsl 1.1.0 across:
1. All 24 flagship SuiteSparse matrices (1T and 8T, 3-repeat medians), merged with all
   existing baselines + Intel MKL PARDISO 1T/8T into `benches/results_suitesparse_v11.csv`.
2. All 156 extended SuiteSparse matrices (8T, 30s timeout), merged with v1.0, MA27,
   and Intel MKL PARDISO 8T into `benches/results_150_v11.csv`.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BENCH_EXE = ROOT / "target" / "release" / "native-hsl-bench.exe"


def grade_bwd(bwd: float | None) -> str:
    if bwd is None or not math.isfinite(bwd):
        return "FAIL"
    if bwd <= 1e-12:
        return "GOLD"
    if bwd <= 1e-10:
        return "PASS"
    return "FAIL"


def run_nh(mtx: Path, threads: int, repeats: int, timeout_s: float) -> dict:
    cmd = [
        str(BENCH_EXE),
        str(mtx),
        "--threads",
        str(threads),
        "--repeats",
        str(repeats),
        "--json",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
        if proc.returncode != 0:
            return {"status": "error", "error": (proc.stderr or proc.stdout).strip()[:300]}
        lines = [ln for ln in proc.stdout.splitlines() if ln.strip().startswith("{")]
        data = json.loads(lines[-1])
        data["status"] = "ok"
        return data
    except subprocess.TimeoutExpired:
        return {"status": "timeout", "error": f"timed out after {timeout_s}s"}
    except Exception as exc:
        return {"status": "error", "error": str(exc)[:300]}


def run_flagship_24(tag: str = "v20") -> None:
    print(f"=== Running native-hsl {tag} on 24 Flagship SuiteSparse Matrices (1T & 8T, repeats=3) ===", flush=True)
    v10_path = ROOT / "benches" / "results_suitesparse_v10.csv"
    mkl_path = ROOT / "benches" / "results_mkl_pardiso_24.csv"
    out_path = ROOT / "benches" / f"results_suitesparse_{tag}.csv"

    with v10_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames)
        v10_rows = list(reader)

    with mkl_path.open("r", encoding="utf-8", newline="") as f:
        mkl_rows = list(csv.DictReader(f))

    # Preserve all non-native-hsl rows from v10 + all MKL PARDISO rows
    kept_rows = [r for r in v10_rows if r["solver"] not in ("native_hsl_1t", "native_hsl_8t")]
    kept_rows.extend(mkl_rows)

    meta_by_mat = {}
    order = []
    for r in v10_rows:
        m = r["matrix"]
        if r["solver"] == "native_hsl_8t" and m not in meta_by_mat:
            order.append(m)
            meta_by_mat[m] = r

    new_rows = []
    for idx, mat_name in enumerate(order, start=1):
        meta = meta_by_mat[mat_name]
        ref_in = (int(meta["inertia_pos"]), int(meta["inertia_neg"]), int(meta["inertia_zero"]))
        mtx_path = ROOT / "benches" / "matrices" / f"{mat_name}.mtx"
        for threads in (1, 8):
            solver_label = f"native_hsl_{threads}t"
            res = run_nh(mtx_path, threads=threads, repeats=3, timeout_s=60.0)
            if res["status"] == "ok":
                bwd = float(res["backward_error"]) if res.get("backward_error") is not None else math.inf
                rel = float(res["rel_err"]) if res.get("rel_err") is not None else math.inf
                bwd_g = grade_bwd(bwd)
                got_in = (
                    int(res["inertia"]["positive"]),
                    int(res["inertia"]["negative"]),
                    int(res["inertia"]["zero"]),
                )
                in_m = "EXACT" if got_in == ref_in else f"MISMATCH({got_in}!=ref{ref_in})"
                ver = "PASS" if (bwd_g in ("GOLD", "PASS") and in_m == "EXACT") else "FAIL"
                row = {
                    "matrix": mat_name,
                    "id": meta["id"],
                    "domain": meta["domain"],
                    "kind": meta["kind"],
                    "size_tier": meta["size_tier"],
                    "n": meta["n"],
                    "nnz_full": meta["nnz_full"],
                    "nnz_lower": meta["nnz_lower"],
                    "solver": solver_label,
                    "threads": threads,
                    "status": "ok",
                    "symbolic_ms": f"{res['symbolic_ms']:.3f}",
                    "factor_ms": f"{res['factor_ms']:.3f}",
                    "solve_ms": f"{res['solve_ms']:.3f}",
                    "total_ms": f"{res['total_ms']:.3f}",
                    "nnz_l": res["nnz_l"],
                    "inertia_pos": got_in[0],
                    "inertia_neg": got_in[1],
                    "inertia_zero": got_in[2],
                    "backward_error": f"{bwd:.3e}" if math.isfinite(bwd) else "",
                    "rel_err_x": f"{rel:.3e}" if math.isfinite(rel) else "",
                    "bwd_grade": bwd_g,
                    "inertia_match_ref": in_m,
                    "verified": ver,
                    "error": "",
                }
            else:
                row = {k: meta.get(k, "") for k in fieldnames}
                row.update(
                    {
                        "solver": solver_label,
                        "threads": threads,
                        "status": res["status"],
                        "symbolic_ms": "",
                        "factor_ms": "",
                        "solve_ms": "",
                        "total_ms": "",
                        "nnz_l": "",
                        "inertia_pos": "",
                        "inertia_neg": "",
                        "inertia_zero": "",
                        "backward_error": "",
                        "rel_err_x": "",
                        "bwd_grade": "FAIL",
                        "inertia_match_ref": "N/A",
                        "verified": "FAIL",
                        "error": res.get("error", ""),
                    }
                )
            new_rows.append(row)
            print(
                f"[{idx:2d}/24] {mat_name:16s} {solver_label:13s} tot={row['total_ms']:>9s}ms "
                f"(sym={row['symbolic_ms']:>7s} fac={row['factor_ms']:>9s} slv={row['solve_ms']:>7s}) "
                f"bwd={row['backward_error']:>9s} {row['bwd_grade']:4s} {row['inertia_match_ref']}",
                flush=True,
            )

    all_rows = kept_rows + new_rows
    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"Wrote {out_path} ({len(all_rows)} rows)", flush=True)


def run_extended_156(tag: str = "v20") -> None:
    print(f"\n=== Running native-hsl {tag} on 156 Extended SuiteSparse Matrices (8T, timeout=30s) ===", flush=True)
    v10_path = ROOT / "benches" / "results_150_v10.csv"
    mkl_path = ROOT / "benches" / "results_mkl_pardiso_156.csv"
    manifest_path = ROOT / "benches" / "manifest_150.json"
    out_path = ROOT / "benches" / f"results_150_{tag}.csv"

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    items = manifest["matrices"] if isinstance(manifest, dict) and "matrices" in manifest else manifest
    path_by_id = {}
    for it in items:
        mid = it.get("id", f"{it.get('group','')}/{it.get('name','')}")
        p = Path(it["path"])
        if not p.is_absolute():
            p = ROOT / p
        path_by_id[mid] = p

    with v10_path.open("r", encoding="utf-8", newline="") as f:
        v10_rows = list(csv.DictReader(f))

    mkl_by_id = {}
    with mkl_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            mkl_by_id[r["id"]] = r

    fieldnames = [
        "id",
        "n",
        "nnz",
        "posdef",
        "v11_status",
        "v11_sym_ms",
        "v11_fac_ms",
        "v11_sol_ms",
        "v11_tot_ms",
        "v11_nnz_l",
        "v11_bwd",
        "v11_bwd_grade",
        "v11_inert",
        "v10_tot_ms",
        "v10_fac_ms",
        "ma27_status",
        "ma27_tot_ms",
        "ma27_inert",
        "mkl8_status",
        "mkl8_sym_ms",
        "mkl8_fac_ms",
        "mkl8_sol_ms",
        "mkl8_tot_ms",
        "mkl8_bwd",
        "mkl8_bwd_grade",
    ]

    with out_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        f.flush()

        for idx, r10 in enumerate(v10_rows, start=1):
            mid = r10["id"]
            mtx_path = path_by_id[mid]
            res = run_nh(mtx_path, threads=8, repeats=1, timeout_s=30.0)
            mr = mkl_by_id.get(mid, {})
            if res["status"] == "ok":
                bwd = float(res["backward_error"]) if res.get("backward_error") is not None else math.inf
                bwd_g = grade_bwd(bwd)
                inert = f"({res['inertia']['positive']},{res['inertia']['negative']},{res['inertia']['zero']})"
                row = {
                    "id": mid,
                    "n": r10["n"],
                    "nnz": r10["nnz"],
                    "posdef": r10["posdef"],
                    "v11_status": "ok",
                    "v11_sym_ms": f"{res['symbolic_ms']:.3f}",
                    "v11_fac_ms": f"{res['factor_ms']:.3f}",
                    "v11_sol_ms": f"{res['solve_ms']:.3f}",
                    "v11_tot_ms": f"{res['total_ms']:.3f}",
                    "v11_nnz_l": res["nnz_l"],
                    "v11_bwd": f"{bwd:.3e}" if math.isfinite(bwd) else "",
                    "v11_bwd_grade": bwd_g,
                    "v11_inert": inert,
                    "v10_tot_ms": r10["v10_tot_ms"],
                    "v10_fac_ms": r10["v10_fac_ms"],
                    "ma27_status": r10["ma27_status"],
                    "ma27_tot_ms": r10["ma27_tot_ms"],
                    "ma27_inert": r10["ma27_inert"],
                    "mkl8_status": mr.get("status", ""),
                    "mkl8_sym_ms": mr.get("symbolic_ms", ""),
                    "mkl8_fac_ms": mr.get("factor_ms", ""),
                    "mkl8_sol_ms": mr.get("solve_ms", ""),
                    "mkl8_tot_ms": mr.get("total_ms", ""),
                    "mkl8_bwd": mr.get("backward_error", ""),
                    "mkl8_bwd_grade": mr.get("bwd_grade", ""),
                }
            else:
                row = {
                    "id": mid,
                    "n": r10["n"],
                    "nnz": r10["nnz"],
                    "posdef": r10["posdef"],
                    "v11_status": res["status"],
                    "v11_sym_ms": "",
                    "v11_fac_ms": "",
                    "v11_sol_ms": "",
                    "v11_tot_ms": "",
                    "v11_nnz_l": "",
                    "v11_bwd": "",
                    "v11_bwd_grade": "FAIL",
                    "v11_inert": "",
                    "v10_tot_ms": r10["v10_tot_ms"],
                    "v10_fac_ms": r10["v10_fac_ms"],
                    "ma27_status": r10["ma27_status"],
                    "ma27_tot_ms": r10["ma27_tot_ms"],
                    "ma27_inert": r10["ma27_inert"],
                    "mkl8_status": mr.get("status", ""),
                    "mkl8_sym_ms": mr.get("symbolic_ms", ""),
                    "mkl8_fac_ms": mr.get("factor_ms", ""),
                    "mkl8_sol_ms": mr.get("solve_ms", ""),
                    "mkl8_tot_ms": mr.get("total_ms", ""),
                    "mkl8_bwd": mr.get("backward_error", ""),
                    "mkl8_bwd_grade": mr.get("bwd_grade", ""),
                }
            w.writerow(row)
            f.flush()
            if idx % 20 == 0 or idx == len(v10_rows) or row["v11_status"] != "ok":
                print(
                    f"[{idx:3d}/{len(v10_rows)}] {mid:28s} v11={row['v11_tot_ms']:>8s}ms "
                    f"(v10={row['v10_tot_ms']:>8s} mkl8={row['mkl8_tot_ms']:>8s}) {row['v11_bwd_grade']}",
                    flush=True,
                )
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "v20"
    run_flagship_24(tag)
    run_extended_156(tag)
