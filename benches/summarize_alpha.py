"""Reproduce the 2.0.0-alpha.1 timing summaries from the shipped CSVs."""

import csv
import json
import math
import re
import statistics
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def groups(rows, key, builds, reps, count, column="rep"):
    data = defaultdict(dict)
    for row in rows:
        case = key(row)
        slot = (row["build"], int(row[column]))
        if slot in data[case]:
            raise ValueError(f"{case} duplicate {slot}")
        data[case][slot] = row
    if len(data) != count:
        raise ValueError(f"expected {count} cases, found {len(data)}")
    expected = {(b, i) for b in builds for i in reps}
    for case, group in data.items():
        if group.keys() != expected:
            raise ValueError(f"{case} unexpected or missing rows: {group.keys() ^ expected}")
    return data


def ratios(title, pairs):
    valid = [(a, b) for a, b in pairs if a > 0 and b > 0]
    if not valid:
        print(f"{title:36} no positive time pairs")
        return
    wins = sum(a > b for a, b in valid)
    gm = statistics.geometric_mean(a / b for a, b in valid)
    total = sum(a for a, _ in valid) / sum(b for _, b in valid)
    ties = sum(a == b for a, b in valid)
    print(
        f"{title:36} {wins:3}/{len(valid):3}  {gm:8.4f}  {total:8.4f} {ties:4} {len(pairs) - len(valid):6}"
    )


def compare(title, cases, metrics, baseline="before", target="after"):
    for metric in metrics:
        pairs = []
        for rows in cases:
            times = [
                [r[metric] for (b, _), r in rows.items() if b == build]
                for build in (baseline, target)
            ]
            if any(x in (None, "") for side in times for x in side):
                raise ValueError(f"{title} missing {metric}")
            pair = tuple(statistics.median(map(float, side)) for side in times)
            if not all(math.isfinite(x) and x >= 0 for x in pair):
                raise ValueError(f"{title} invalid {metric}")
            pairs.append(pair)
        ratios(f"{title} {metric}", pairs)


def historical():
    rows = read("results_150_v20.csv")
    pairs = {
        r["id"]: (float(r["mkl8_tot_ms"]), float(r["v11_tot_ms"]))
        for r in rows
        if all(r[k + "_status"] == "ok" and float(r[k + "_bwd"]) <= 1e-10 for k in ("v11", "mkl8"))
    }
    ratios("Historical PARDISO / native, 8T", pairs.values())
    return pairs.keys()


def unique_digest(values, name):
    hashes = set(values)
    if len(hashes) != 1 or not re.fullmatch(r"[a-f0-9]{64}", next(iter(hashes))):
        raise ValueError(f"{name} inconsistent or missing SHA-256")
    return next(iter(hashes))


def matrices(name, manifest, old, signatures):
    cases = json.loads((HERE / manifest).read_text(encoding="utf-8"))["matrices"]
    hashes = {x["id"]: x["sha256"] for x in cases}
    rows = read(f"paired_{name}_alpha.csv")
    data = groups(rows, lambda r: r["id"], ("before", "after"), range(1, 4), len(cases), "round")
    unique_digest((r["config_sha256"] for r in rows), name + " settings")
    for r in rows:
        mkl = name.startswith("mkl_") and r["build"] == "before"
        signatures["mkl" if mkl else r["build"]].add(r["executable_sha256"])
        if mkl:
            signatures["mkl_libraries"].add(r["mkl_libraries_sha256"])
        if r["solver"] != ("mkl_pardiso" if mkl else "native_hsl"):
            raise ValueError(f"{name} incorrect solver label")
        if mkl and not r["error"]:
            expected = str(name == "mkl_kkt_24")
            if r["weighted_matching"] != expected or r["scaling"] != expected:
                raise ValueError(f"{name} unexpected MKL scaling or matching")
    valid, matched, clean, overlap = [], [], [], []
    for case, group in data.items():
        for rep in range(1, 4):
            both = [group[b, rep] for b in ("before", "after")]
            ok = all(
                not r["error"] and r["backward_error"] and 0 <= float(r["backward_error"]) <= 1e-10
                for r in both
            )
            inertia = [tuple(r[k] for k in ("positive", "negative", "zero")) for r in both]
            same = all(inertia[0]) and inertia[0] == inertia[1]
            if any(
                r["sha256"] != hashes[case]
                or r["paired"] != str(ok)
                or r["inertia_match"] != str(same)
                for r in both
            ):
                raise ValueError(f"{case} inconsistent hash or paired status")
        if not all(r["paired"] == "True" for r in group.values()):
            continue
        valid.append(group)
        if all(r["inertia_match"] == "True" for r in group.values()):
            matched.append(group)
        inertia = {(r["positive"], r["negative"], r["zero"]) for r in group.values()}
        if len(inertia) == 1 and all(
            r["zero"] == "0" and r["rel_err"] and 0 <= float(r["rel_err"]) < 1e-5
            for r in group.values()
        ):
            clean.append(group)
        if case in old:
            overlap.append(group)
    compare(name, valid, ("symbolic_ms", "factor_ms", "solve_ms", "total_ms"))
    compare(name + " inertia", matched, ("total_ms",))
    compare(name + " forward error subset", clean, ("total_ms",))
    if len(cases) == 156:
        compare(name + " historical subset", overlap, ("total_ms",))
    return {group["before", 1]["id"]: group for group in valid}


def ipopt():
    rows = read("paired_ipopt_alpha.csv")
    builds = ("before", "after", "before_ma27", "after_ma27", "coinhsl")
    data = groups(rows, lambda r: r["name"], builds, range(5), 42)
    unique_digest((r["config_sha256"] for r in rows), "IPOPT settings")
    libraries = {
        unique_digest(
            (r["sha256"] for r in rows if r["build"].removesuffix("_ma27") == name),
            f"IPOPT {name} library",
        )
        for name in ("before", "after", "coinhsl")
    }
    if len(libraries) != 3:
        raise ValueError("IPOPT comparisons require three distinct libraries")
    for title, ref, target in (
        ("Native MA57", "before", "after"),
        ("Native MA27", "before_ma27", "after_ma27"),
        ("CoinHSL MA27", "coinhsl", "after_ma27"),
        ("CoinHSL MA27 / MA57", "coinhsl", "after"),
    ):
        valid, equal = [], []
        for g in data.values():
            runs = [r for (b, _), r in g.items() if b in (ref, target)]
            if not all(r["verified"] == "True" and r["status"] == "ok" for r in runs):
                continue
            valid.append(g)
            objectives = [float(r["obj"]) for r in runs]
            if max(objectives) - min(objectives) <= 1e-6 * max(1.0, *map(abs, objectives)):
                equal.append(g)
        compare(title, valid, ("wall_s", "aug_system_s", "lin_fact_s", "lin_solve_s"), ref, target)
        compare(title + " objective", equal, ("wall_s", "aug_system_s"), ref, target)


def refactors():
    rows = read("paired_refactor_alpha.csv")
    for r in rows:
        if int(r["steps"]) != 50 or not 0 <= float(r["backward_error"]) <= 1e-10:
            raise ValueError("invalid KKT sequence")
        r["total_ms"] = float(r["refactor_ms"]) + float(r["solve_ms"])
    data = groups(rows, lambda r: (r["case"], r["side"]), ("before", "after"), range(1, 6), 9)
    compare("KKT", data.values(), ("refactor_ms", "solve_ms", "total_ms"))
    for kind in sorted({r["case"] for r in rows}):
        compare("KKT " + kind, [g for (k, _), g in data.items() if k == kind], ("total_ms",))


def check_libraries():
    archives = (
        read("paired_refactor_alpha.csv") + read("rank_checks_alpha.csv")
        + read("scaling_checks_alpha.csv")
    )
    selected = read("selected_inverse_alpha.csv")
    libraries = set()
    for build in ("before", "after"):
        hashes = {r["library_sha256"] for r in archives if r["build"] == build}
        if build == "after":
            hashes.update(r["library_sha256"] for r in selected)
        libraries.add(unique_digest(hashes, f"{build} Rust libraries"))
    if len(libraries) != 2:
        raise ValueError("identical Rust libraries for both builds")
    shared = read("selected_checks_alpha.csv") + read("flagship_checks_alpha.csv")
    unique_digest((r["library_sha256"] for r in shared), "numerical check library")


def flagship():
    cases = json.loads((HERE / "manifest.json").read_text(encoding="utf-8"))["matrices"]
    expected = {m["id"]: m for m in cases}
    rows = read("flagship_checks_alpha.csv")
    if len(rows) != len(expected) or {r["id"] for r in rows} != set(expected):
        raise ValueError("missing or duplicate flagship checks")
    bounds = {}
    for r in rows:
        case = expected[r["id"]]
        n, count, internal = (int(r[k]) for k in ("n", "zero_rows", "zero_block_nnz"))
        if (r["sha256"], n, count) != (case["sha256"], case["n"], case["diag_zero"]):
            raise ValueError("inconsistent flagship inputs")
        condition = r["condition_lower_bound"]
        if condition != "infinite" and int(condition) < 1:
            raise ValueError("invalid flagship condition bound")
        inertia = tuple(int(r[k]) for k in ("positive", "negative", "zero"))
        if sum(inertia) != n or min(inertia) < 0:
            raise ValueError("invalid flagship inertia")
        if internal:
            if (
                not 0 < internal <= count * (count - 1)
                or internal % 2 or r["rank_lower"] or r["rank_upper"]
            ):
                raise ValueError("invalid zero-diagonal submatrix")
            continue
        lo, hi = int(r["rank_lower"]), int(r["rank_upper"])
        if not 0 <= lo <= hi <= min(count, n - count):
            raise ValueError("invalid coupling rank bounds")
        if min(inertia[:2]) < lo or inertia[2] < count - hi:
            raise ValueError("single-thread inertia outside exact bounds")
        bounds[r["id"]] = lo, count - hi

    for tag in matrix_tables(("24", "mkl_24", "mkl_kkt_24")):
        outside = set()
        for r in read(f"paired_{tag}_alpha.csv"):
            if r["id"] not in bounds or r["error"]:
                continue
            lo, nullity = bounds[r["id"]]
            if min(int(r[k]) for k in ("positive", "negative")) < lo or int(r["zero"]) < nullity:
                outside.add((r["build"], r["id"]))
        print("Outside unperturbed inertia bounds", tag, sorted(outside))
        if any(build == "after" for build, _ in outside):
            raise ValueError("two-thread alpha inertia outside exact bounds")


def scaling():
    expected = {
        "path": 6480, "path_empty": 6480, "path_fixed_hub": 6480, "path_scaled_hub": 6480,
        "saddle_empty": 396, "saddle_hub": 1584,
    }
    rows = read("scaling_checks_alpha.csv")
    if Counter((r["case"], r["build"]) for r in rows) != Counter(
        product(expected, ("before", "after"))
    ):
        raise ValueError("missing or duplicate scaling checks")
    fields = ("factor_failed", "wrong_rank", "solve_failed", "wrong_solution", "ok")
    for r in rows:
        counts = [int(r[k]) for k in fields]
        if min(counts) < 0 or sum(counts) != expected[r["case"]]:
            raise ValueError("incorrect scaling check counts")
        if not 0 <= float(r["max_ok_error"]) < 1e-10:
            raise ValueError("incorrect scaling error bound")
        if r["build"] == "after" and counts[-1] != sum(counts):
            raise ValueError(f"{r['case']} failed the alpha scaling check")
    for build in ("before", "after"):
        totals = {k: sum(int(r[k]) for r in rows if r["build"] == build) for k in fields}
        print("Scaling checks", build, totals)


def inverse():
    cases = json.loads((HERE / "manifest_150.json").read_text(encoding="utf-8"))["matrices"]
    hashes = {m["id"]: m["sha256"] for m in cases}
    small = {m["id"] for m in cases if m["n"] <= 5000}
    timed = read("selected_inverse_alpha.csv")
    if len(timed) != 6 or {(int(r["n"]), int(r["threads"])) for r in timed} != set(
        product((512, 2048, 4608), (1, 2))
    ):
        raise ValueError("unexpected timed inverse cases")
    for row in timed:
        if not all(0 <= float(row[k]) < 1e-12 for k in ("diag_l2", "entry_max", "az_diag_max")):
            raise ValueError("selected inversion check failed")
        speed = [float(row["identity_ms"]) / float(row[k]) for k in ("inv_diag_ms", "selected_ms")]
        print(
            f"n={row['n']:>4} {row['threads']}T identity / diag {speed[0]:7.2f}, "
            f"identity / selected {speed[1]:7.2f}"
        )
    rows = read("selected_checks_alpha.csv")
    if len(rows) != 8 * len(small) or any(r["sha256"] != hashes[r["id"]] for r in rows):
        raise ValueError("inconsistent inverse check inputs")
    bounds = defaultdict(set)
    for r in rows:
        bound = r["condition_lower_bound"]
        if bound == "infinite":
            if r["status"] == "checked":
                raise ValueError("inverse on a matrix with a known null vector")
        elif int(bound) < 1:
            raise ValueError("invalid condition bound")
        bounds[r["id"]].add(bound)
    if any(len(values) != 1 for values in bounds.values()):
        raise ValueError("inconsistent condition bounds")
    expected = set(product(small, ("0", "2")))
    for threads, threshold in product(("1", "2"), ("0.01", "0.5")):
        subset = [r for r in rows if r["threshold"] == threshold and r["threads"] == threads]
        if {(r["id"], r["max_ir_steps"]) for r in subset} != expected:
            raise ValueError("incorrect number of inverse checks")
        for r in subset:
            if r["status"] not in ("singular", "numeric_failure", "checked"):
                raise ValueError("unresolved inverse check")
            if r["status"] != "checked":
                continue
            if not 0 <= float(r["ref_residual_inf"]) <= 1e-25:
                raise ValueError("insufficient reference accuracy")
            cols = list(map(int, r["columns"].split()))
            n = int(r["n"])
            distinct = int(r["distinct_entries"])
            overlap = int(r["entries"]) - distinct
            if (
                len(set(cols)) != len(cols)
                or not 1 <= len(cols) <= min(5, n)
                or min(cols) < 0
                or max(cols) >= n
                or not len(cols) <= distinct <= int(r["stored_entries"])
                or not 0 <= overlap <= len(cols) * (len(cols) - 1) // 2
            ):
                raise ValueError("invalid sampled entries")
            for key in ("az_diag_max", "az_scaled_max", "diag_scaled_max", "column_relative_max"):
                if not 0 <= float(r[key]) < math.inf:
                    raise ValueError(f"invalid inverse metric {key}")
        for steps in ("2", "0"):
            group = [r for r in subset if r["max_ir_steps"] == steps]
            checked = [r for r in group if r["status"] == "checked"]
            errors = [float(r["column_relative_max"]) for r in checked]
            if not errors:
                raise ValueError("no checked inverses")
            print(
                f"{threads}T u={threshold} IR={steps} {dict(Counter(r['status'] for r in group))}, "
                f"pairs on {sum(int(r['pairs']) > 0 for r in checked)}, "
                f"delays on {sum(int(r['delayed']) > 0 for r in checked)}, "
                f"entries {sum(int(r['entries']) for r in checked)}, "
                f"distinct {sum(int(r['distinct_entries']) for r in checked)}, "
                f"column error median {statistics.median(errors):.3g}, max {max(errors):.3g}, "
                f"max scaled product error {max(float(r['az_scaled_max']) for r in checked):.3g}"
            )
    records = defaultdict(dict)
    for r in rows:
        key = (r["id"], r["threshold"], r["max_ir_steps"])
        records[key][r["threads"]] = {k: v for k, v in r.items() if k != "threads"}
    same = sum(pair["1"] == pair["2"] for pair in records.values())
    print(f"Identical inverse records across thread counts {same}/{len(records)}")

    dimensions = {m["id"]: m["n"] for m in cases}
    rows = read("rank_checks_alpha.csv")
    cases = {r["id"] for r in rows}
    expected = Counter(product(cases, ("before", "after")))
    if len(cases) != 21 or Counter((r["id"], r["build"]) for r in rows) != expected:
        raise ValueError("missing or duplicate rank checks")
    metadata = {}
    for r in rows:
        case = r["id"]
        info = tuple(r[k] for k in ("stored_nullity", "active_nullity", "exact_lower_bound"))
        if (
            r["sha256"] != hashes[case]
            or int(r["n"]) != dimensions[case]
            or metadata.setdefault(case, info) != info
        ):
            raise ValueError("rank check input mismatch")
        bound = max(int(r["active_nullity"]), int(r["exact_lower_bound"] or 0))
        if not 0 <= int(r["stored_nullity"]) <= int(r["active_nullity"]) <= bound <= dimensions[case]:
            raise ValueError("invalid nullity bounds")
        if not r["zero"]:
            status = "factor_failed"
        else:
            inertia = [int(r[k]) for k in ("positive", "negative", "zero")]
            if min(inertia) < 0 or sum(inertia) != dimensions[case]:
                raise ValueError("invalid rank check inertia")
            if not r["solution_inf"]:
                status = "solve_failed"
            elif inertia[-1] < bound:
                status = "rank_overestimate"
            elif not 0 <= float(r["solution_inf"]) < math.inf or not all(
                0 <= float(r[k]) <= 1e-10 for k in ("relative_residual", "backward_error")
            ):
                status = "residual_failed"
            else:
                status = "ok"
        if r["status"] != status or (r["build"] == "after" and status != "ok"):
            raise ValueError(f"{case} inconsistent or failed rank check")
    for build in ("before", "after"):
        print("Rank checks", build, dict(Counter(r["status"] for r in rows if r["build"] == build)))


def matrix_tables(tags):
    # The native flagship comparison is required. Validate the optional
    # extended and PARDISO runs when their CSVs have also been supplied.
    return [t for t in tags if t == "24" or (HERE / f"paired_{t}_alpha.csv").is_file()]


if __name__ == "__main__":
    print(f"{'Comparison':36}  Wins/N   Geomean    Summed Ties Zeros")
    check_libraries()
    old_ids = historical()
    signatures = defaultdict(set)
    for manifest, tags in (
        ("manifest_150.json", ("156", "mkl_156")),
        ("manifest.json", ("24", "mkl_24", "mkl_kkt_24")),
    ):
        eligible = {name: matrices(name, manifest, old_ids, signatures) for name in matrix_tables(tags)}
        if len(eligible) < 2:
            continue
        shared = sorted(set.intersection(*(set(data) for data in eligible.values())))
        for name, data in eligible.items():
            compare(name + " shared cases", [data[key] for key in shared], ("total_ms",))
    for name, hashes in signatures.items():
        unique_digest(hashes, name)
    if signatures["before"] == signatures["after"]:
        raise ValueError("identical native executables for both builds")
    if (HERE / "paired_ipopt_alpha.csv").is_file():
        ipopt()
    refactors()
    flagship()
    scaling()
    inverse()
