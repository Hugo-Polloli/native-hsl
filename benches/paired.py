"""Compare two native-hsl-bench builds or use Intel PARDISO as the baseline."""

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARDISO = ROOT / "benches/mkl_pardiso_baseline.py"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(value):
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def mkl_config(runtime):
    # The dispatcher may load different kernels and thread runtimes at run time.
    # Fingerprint the installed set, without claiming which kernel was selected.
    try:
        version = importlib.metadata.version("mkl")
    except importlib.metadata.PackageNotFoundError:
        version = None
    libraries = {
        file.name: digest(file)
        for file in runtime.parent.iterdir()
        if file.name.lower().startswith(("mkl_", "libmkl_", "libiomp"))
        and any(s in file.name.lower() for s in (".dll", ".so", ".dylib"))
        and file.is_file()
    }
    return {"mkl_package": version, "mkl_libraries_sha256": fingerprint(libraries)}


def measure(exe, matrix, args):
    if exe == Path("mkl"):
        cmd = [sys.executable, str(PARDISO), "--single", str(matrix)]
        if args.kkt_scaling:
            cmd.append("--kkt-scaling")
    else:
        cmd = [str(exe.resolve()), str(matrix), "--json"]
    cmd.extend(["--threads", str(args.threads), "--repeats", str(args.repeats)])
    env = dict(os.environ)
    env.update(
        OMP_NUM_THREADS=str(args.threads),
        MKL_NUM_THREADS=str(args.threads),
        MKL_DYNAMIC="FALSE",
        MKL_VERBOSE="0",
        OPENBLAS_NUM_THREADS="1",
    )
    try:
        run = subprocess.run(
            cmd, capture_output=True, text=True, check=False, env=env, timeout=args.timeout
        )
    except subprocess.TimeoutExpired:
        return {"error": "timeout"}
    if run.returncode:
        return {
            "error": run.stderr.strip().splitlines()[-1]
            if run.stderr.strip()
            else str(run.returncode)
        }
    data = json.loads(run.stdout)
    del data["matrix"]
    if exe == Path("mkl"):
        data.update(nnz_a=data["nnz_lower"], repeats=args.repeats, precision="fp64")
        if "inertia_pos" in data:
            data["inertia"] = {
                "positive": data["inertia_pos"],
                "negative": data["inertia_neg"],
                "zero": data["inertia_zero"],
            }
            data["rel_err"] = data["rel_err_x"]
        if data["status"] != "ok":
            data["error"] = data["error"] or data["status"]
        # Strict JSON even if a direct solver returned nonfinite values.
        for key in ("backward_error", "rel_err_x", "rel_err"):
            if data.get(key) is not None and not math.isfinite(data[key]):
                data[key] = None
    return data


def summary(rows):
    groups = {}
    for row in rows:
        groups.setdefault(row["id"], []).append(row)
    ok = [g for g in groups.values() if all(r["paired"] for r in g)]
    matched = [g for g in ok if all(r["inertia_match"] for r in g)]
    print(f"{len(ok)}/{len(groups)} paired in every round at backward error <= 1e-10")
    for title, cases in (("Residual", ok), ("Residual and inertia", matched)):
        for metric in ("symbolic_ms", "factor_ms", "solve_ms", "total_ms"):
            medians = [
                tuple(statistics.median(r[side][metric] for r in g) for side in ("before", "after"))
                for g in cases
            ]
            pairs = [(a, b) for a, b in medians if min(a, b) > 0]
            print(
                f"{title} {metric}: excluded {len(medians) - len(pairs)} nonpositive times", end=""
            )
            if pairs:
                ratios = [a / b for a, b in pairs]
                print(
                    f", {sum(r == 1 for r in ratios)} ties, {sum(r > 1 for r in ratios)}/{len(ratios)} wins, "
                    f"geomean {statistics.geometric_mean(ratios):.4f}, "
                    f"summed {sum(a for a, _ in pairs) / sum(b for _, b in pairs):.4f}",
                    end="",
                )
            print()
    print(
        "Paired inertia differences:",
        [g[0]["id"] for g in ok if not all(r["inertia_match"] for r in g)],
    )


def write_csv(rows, path):
    """Keep failures in the export and give both builds the same columns."""
    metrics = [
        "n",
        "nnz_a",
        "nnz_l",
        "num_supernodes",
        "max_front_size",
        "simd",
        "threads",
        "ordering",
        "pivot",
        "precision",
        "scaling",
        "weighted_matching",
        "perturbation_exponent",
        "perturbed_pivots",
        "repeats",
        "symbolic_ms",
        "factor_ms",
        "solve_ms",
        "total_ms",
        "num_2x2",
        "num_delayed",
        "num_zero",
        "ir_steps",
        "backward_error",
        "rel_err",
        "error",
    ]
    fields = [
        "id",
        "sha256",
        "build",
        "round",
        "executable_sha256",
        "solver",
        "mkl_package",
        "mkl_libraries_sha256",
        "config_sha256",
        "paired",
        "inertia_match",
        *metrics,
        "positive",
        "negative",
        "zero",
    ]
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            for index, name in enumerate(("before", "after")):
                data = row[name]
                writer.writerow(
                    dict(
                        id=row["id"],
                        sha256=row["sha256"],
                        build=name,
                        round=row["round"],
                        executable_sha256=row["config"]["binaries"][index],
                        solver=row["config"]["solvers"][index],
                        **(row["config"]["mkl"] if index == 0 else {}),
                        config_sha256=fingerprint(row["config"]),
                        paired=row["paired"],
                        inertia_match=row["inertia_match"],
                        **{k: data.get(k) for k in metrics},
                        **(data.get("inertia") or {}),
                    )
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="native-hsl-bench executable or 'mkl'")
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path, help="New or resumable JSONL file")
    parser.add_argument("--csv", type=Path, help="Export both raw result rows for each matrix")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--manifest", type=Path, default=ROOT / "benches/manifest_150.json")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=600, help="Seconds per child process")
    parser.add_argument(
        "--kkt-scaling", action="store_true", help="Enable MKL scaling and matching"
    )
    parser.add_argument("--rounds", type=int, default=3, help="Independent pairs per case")
    parser.add_argument("--only", nargs="+", help="Limit to specific group/name IDs")
    args = parser.parse_args()
    if min(args.repeats, args.threads, args.rounds, args.timeout) < 1:
        parser.error("--threads, --repeats, --rounds and --timeout must be positive")
    if args.kkt_scaling and args.before != Path("mkl"):
        parser.error("--kkt-scaling requires MKL as the baseline")
    cases = json.loads(args.manifest.read_text(encoding="utf-8"))["matrices"]
    if args.only:
        cases = [m for m in cases if m["id"] in args.only]
        if {m["id"] for m in cases} != set(args.only):
            parser.error("Unknown matrix ID")
    if not cases or len({m["id"] for m in cases}) != len(cases):
        parser.error("Expected a nonempty manifest of unique matrix IDs")
    use_mkl = args.before == Path("mkl")
    if use_mkl:
        from mkl_pardiso_baseline import load_mkl_rt

        _lib, runtime = load_mkl_rt()
        if not Path(runtime).is_file():
            parser.error("Set MKL_RT_LIB to the absolute path of the Intel MKL runtime")
        os.environ["MKL_RT_LIB"] = str(Path(runtime).resolve())
        before = Path(runtime)
    else:
        before = args.before
    config = {
        "binaries": [digest(before), digest(args.after)],
        "solvers": ["mkl_pardiso" if use_mkl else "native_hsl", "native_hsl"],
        "cases": fingerprint([(m["id"], m["sha256"]) for m in cases]),
        "threads": args.threads,
        "rounds": args.rounds,
        "repeats": args.repeats,
        "timeout": args.timeout,
        "harness": digest(Path(__file__)),
        "mkl": mkl_config(before.resolve()) if use_mkl else {},
        "helper": digest(PARDISO) if use_mkl else None,
        "kkt_scaling": args.kkt_scaling,
    }
    # Each round covers the entire manifest. Switch the order on a
    # per-matrix basis, including for an even number of cases.
    schedule = [(i, j, m) for i in range(args.rounds) for j, m in enumerate(cases)]
    rows = []
    if args.output.exists():
        rows = [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines()]
        if len(rows) > len(schedule) or any(
            r["config"] != config
            or r["round"] != i + 1
            or r["id"] != case["id"]
            or r["sha256"] != case["sha256"]
            for r, (i, _, case) in zip(rows, schedule)
        ):
            parser.error("Resume requires identical binaries, cases and settings")
    with args.output.open("a", encoding="utf-8", newline="\n") as out:
        for i, j, m in schedule[len(rows) :]:
            path = args.root / "benches" / m["file"]
            if digest(path) != m["sha256"]:
                raise ValueError(f"{path}: matrix checksum mismatch")
            row = {"id": m["id"], "sha256": m["sha256"], "config": config, "round": i + 1}
            runs = [("before", args.before), ("after", args.after)]
            for name, exe in runs[:: -1 if (i + j) % 2 else 1]:
                row[name] = measure(exe, path, args)
            row["inertia_match"] = row["before"].get("inertia") is not None and row["before"][
                "inertia"
            ] == row["after"].get("inertia")
            row["paired"] = all(
                not row[key].get("error")
                and (err := row[key].get("backward_error")) is not None
                and math.isfinite(err)
                and 0 <= err <= 1e-10
                for key, _ in runs
            )
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            rows.append(row)
            print(
                f"{len(rows)}/{len(schedule)} {m['id']} {row['before'].get('total_ms')} "
                f"{row['after'].get('total_ms')} paired={row['paired']}",
                flush=True,
            )
    if args.csv:
        write_csv(rows, args.csv)
    summary(rows)


if __name__ == "__main__":
    main()
