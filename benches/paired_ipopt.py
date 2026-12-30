"""Pair native MA57 and optionally native and CoinHSL MA27 in fresh IPOPT processes."""

import argparse
import csv
import json
import math
import sys
import tempfile
from pathlib import Path

from paired import digest, fingerprint

METRICS = (
    "n_vars",
    "n_cons",
    "iters",
    "obj",
    "primal_inf",
    "dual_inf",
    "overall_nlp_error",
    "return_status",
    "ipopt_version",
    "detected_linear_solver",
    "aug_system_s",
    "lin_scaling_s",
    "lin_sym_s",
    "lin_fact_s",
    "lin_solve_s",
    "lin_converter_s",
    "func_eval_wall_s",
    "wall_s",
    "ipopt_wall_s",
    "overall_alg_wall_s",
)
TIMEOUT = 240


def run(problem, config, directory):
    from harness.ipopt_runner import (
        CONVERGED_STATUSES,
        _check_anti_cheat,
        parse_ipopt_stdout,
        run_single_nlp,
    )

    # Different Windows CRTs can bypass os.dup2. Collect IPOPT's own log.
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / "ipopt.log"
        result = run_single_nlp(
            problem,
            config,
            timeout_s=TIMEOUT,
            subprocess_mode=True,
            ipopt_overrides={"ipopt.output_file": str(path), "ipopt.file_print_level": 5},
        )
        log = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    actual = result.get("verified_hsllib_path")
    loaded = bool(actual) and Path(actual).is_file() and Path(actual).samefile(config["hsllib"])
    parsed = parse_ipopt_stdout(log)
    verified, reason = _check_anti_cheat(parsed, config, log, loaded, actual)
    verified = verified and loaded
    same_iters = parsed["iters"] is not None and parsed["iters"] == result.get("iters")
    result.update({k: v for k, v in parsed.items() if v is not None})
    if parsed["overall_alg_wall_s"] is not None and parsed["func_eval_wall_s"] is not None:
        result["ipopt_wall_s"] = max(0.0, parsed["overall_alg_wall_s"] - parsed["func_eval_wall_s"])
    status = result.get("status")
    if status in {"crash", "timeout", "error", "build_error"}:
        verified = False
    elif not verified:
        status = "unverified"
    elif result.get("return_status") not in CONVERGED_STATUSES:
        status = "non_converged"
    elif not same_iters or any(
        result.get(k) is None
        for k in ("obj", "aug_system_s", "lin_fact_s", "lin_solve_s", "wall_s")
    ):
        status = "incomplete"
    else:
        status = "ok"
    values = {k: result.get(k) for k in METRICS}
    for key, value in values.items():
        if isinstance(value, float) and not math.isfinite(value):
            if status == "ok":
                status = "nonfinite"
            values[key] = None
    if status == "unverified":
        failure = reason or "DLL path verification failed"
    elif status != "ok":
        failure = result.get("return_status") or status
    else:
        failure = ""
    return dict(values, status=status, verified=verified, reason=failure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "harness", type=Path, help="directory containing gauntlet-hsl-cutest's run_gauntlet.py"
    )
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--native-ma27", action="store_true", help="Also test both native MA27 builds"
    )
    parser.add_argument("--coinhsl-ma27", type=Path, help="Optional external MA27 DLL")
    parser.add_argument("--repeats", type=int, help="Default is one full rotation")
    parser.add_argument("--csv", type=Path, help="Export one row per problem, build and repetition")
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    sys.path.insert(0, str(args.harness.resolve()))
    from harness.ipopt_runner import SOLVER_CONFIGS
    from run_gauntlet import discover_problems

    problems, warnings = discover_problems(problem_filter=args.only, strict_suites=True)
    names = [p["name"] for p in problems]
    if warnings or not problems or len(set(names)) != len(names):
        parser.error("problem discovery failed: " + repr(warnings))
    builds = {"before": ("native_ma57_1t", args.before), "after": ("native_ma57_1t", args.after)}
    if args.native_ma27:
        builds.update(
            before_ma27=("native_ma27_1t", args.before), after_ma27=("native_ma27_1t", args.after)
        )
    if args.coinhsl_ma27:
        builds["coinhsl"] = ("coinhsl_ma27", args.coinhsl_ma27)
    repeats = len(builds) if args.repeats is None else args.repeats
    if repeats < 1:
        parser.error("--repeats must be positive")
    configs, hashes = {}, {}
    for which, (key, file) in builds.items():
        lib = file.resolve(strict=True)
        hashes[which] = digest(lib)
        config = dict(SOLVER_CONFIGS[key], hsllib=str(lib))
        config["env"] = dict(
            config["env"],
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OMP_NUM_THREADS="1",
            BLIS_NUM_THREADS="1",
            MKL_DYNAMIC="FALSE",
        )
        if which == "coinhsl":
            config["extra_dll_dirs"] = [str(lib.parent)]
        configs[which] = config

    # Include the ordered set of libraries, inputs and timing settings in the
    # fingerprint. Adding a third library to a completed run would lose pairing.
    files = [
        Path(__file__),
        Path(__file__).with_name("paired.py"),
        args.harness / "harness/ipopt_runner.py",
        args.harness / "run_gauntlet.py",
    ]
    files.extend(
        args.harness / "suites" / (suite + ".py")
        for suite in sorted({p["suite"] for p in problems})
    )
    signature = fingerprint(
        {
            "builds": list(builds),
            "configs": configs,
            "hashes": hashes,
            "problems": names,
            "repeats": repeats,
            "timeout": TIMEOUT,
            "scripts": [digest(file) for file in files],
        }
    )
    schedule = []
    for rep in range(repeats):
        for i, problem in enumerate(problems):
            order = list(builds)[:: (-1) ** i]
            offset = rep % len(order)
            for which in order[offset:] + order[:offset]:
                schedule.append((rep, problem, which))

    rows = []
    if args.output.exists():
        rows = [json.loads(line) for line in args.output.read_text(encoding="utf-8").splitlines()]
        if len(rows) > len(schedule) or any(
            row.get("config_sha256") != signature
            or row["sha256"] != hashes[which]
            or (row["rep"], row["name"], row["build"]) != (rep, p["name"], which)
            for row, (rep, p, which) in zip(rows, schedule)
        ):
            parser.error("Resume requires identical libraries, problems, settings and order")

    with args.output.open("a", encoding="utf-8", newline="\n") as out:
        for rep, problem, which in schedule[len(rows) :]:
            config = configs[which]
            row = {
                "name": problem["name"],
                "suite": problem["suite"],
                "build": which,
                "rep": rep,
                "sha256": hashes[which],
                "config_sha256": signature,
                "threads": config["threads"],
                "requested_linear_solver": config["linear_solver"],
                "ma57_automatic_scaling": config["ipopt_options"].get(
                    "ipopt.ma57_automatic_scaling"
                ),
            }
            row.update(run(problem, config, args.output.resolve().parent))
            rows.append(row)
            print(json.dumps(row, allow_nan=False), file=out, flush=True)
            print(
                f"{len(rows)}/{len(schedule)}",
                problem["name"],
                which,
                row["status"],
                row["iters"],
                row["aug_system_s"],
                flush=True,
            )

    if args.csv:
        with args.csv.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    count = sum(r["verified"] and r["status"] == "ok" for r in rows)
    print(f"{count}/{len(rows)} runs verified and converged")
    by_key = {(r["rep"], r["name"], r["build"]): r for r in rows}
    for which in builds:
        if which == "after":
            continue
        target = (
            "after_ma27" if which in ("before_ma27", "coinhsl") and args.native_ma27 else "after"
        )
        if target == which:
            continue
        pairs = [(r, by_key[r["rep"], r["name"], target]) for r in rows if r["build"] == which]
        ok = [(a, b) for a, b in pairs if a["status"] == b["status"] == "ok"]
        delta = [abs(a["obj"] - b["obj"]) / max(1.0, abs(a["obj"]), abs(b["obj"])) for a, b in ok]
        print(
            which,
            "vs",
            target,
            "objective gap >1e-6",
            sum(d > 1e-6 for d in delta),
            "iteration changes",
            sum(a["iters"] != b["iters"] for a, b in ok),
            "of",
            len(ok),
        )
    for k in ("aug_system_s", "lin_fact_s", "lin_solve_s"):
        print(k, "rounded zero", sum(r[k] == 0 for r in rows))
    if any(not r["verified"] or r["status"] in ("incomplete", "nonfinite") for r in rows):
        raise SystemExit("Some runs lack verified, complete results. See recorded statuses.")


if __name__ == "__main__":
    main()
