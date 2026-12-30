"""Check singular solves against independent matching and a consistent RHS."""

import argparse
import csv
import hashlib
import heapq
import json
import subprocess
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
from check_selected import matrix
from paired_examples import compile_driver
from scipy import sparse
from scipy.sparse.csgraph import structural_rank

FIELDS = (
    "id",
    "sha256",
    "build",
    "library_sha256",
    "threads",
    "n",
    "stored_nullity",
    "active_nullity",
    "exact_lower_bound",
    "positive",
    "negative",
    "zero",
    "status",
    "solution_inf",
    "relative_residual",
    "backward_error",
)


def exact_rank_bounds(a):
    """Bracket the rank of a canonical CSR matrix using exact rational pivots."""
    n, m = a.shape
    if not n or not m:
        return 0, 0
    # A full-column-rank row sample proves the same rank for a very tall
    # constraint block. This avoids applying the fill limit to dense columns
    # with thousands of neighbors. Sample at most four rows per column.
    sample_rank = 0
    if m <= 32 and n > 4 * m:
        sample = np.linspace(0, n - 1, num=4 * m, dtype=np.intp)
        sample_rank, _ = exact_rank_bounds(a[sample])
        if sample_rank == m:
            return m, m
    rows = []
    cols = [set() for _ in range(m)]
    for i in range(n):
        p, q = a.indptr[i : i + 2]
        row = {
            int(j): Fraction.from_float(float(v))
            for j, v in zip(a.indices[p:q], a.data[p:q])
            if v != 0
        }
        rows.append(row)
        for j in row:
            cols[j].add(i)

    # Every nonzero pivot removes one independent row and column. The
    # size cutoffs bound work only. Retained rows enter the final matching.
    steps = 0
    for degree in (2, 3, 4, 6, 9, 12):
        queue = [(len(row), i) for i, row in enumerate(rows) if 0 < len(row) <= degree]
        heapq.heapify(queue)
        while queue:
            size, i = heapq.heappop(queue)
            pivot_row = rows[i]
            if len(pivot_row) != size:
                continue
            c = min(pivot_row, key=lambda j: len(cols[j]))
            if len(cols[c]) * max(1, size - 1) > 96:
                continue
            if any(
                max(v.numerator.bit_length(), v.denominator.bit_length()) > 768
                for v in pivot_row.values()
            ):
                continue
            for j in pivot_row:
                cols[j].remove(i)
            for k in cols[c]:
                row = rows[k]
                multiplier = row.pop(c) / pivot_row[c]
                for j, v in pivot_row.items():
                    if j == c:
                        continue
                    entry = row.get(j, 0) - multiplier * v
                    if entry:
                        row[j] = entry
                        cols[j].add(k)
                    else:
                        del row[j]
                        cols[j].remove(k)
                if 0 < len(row) <= degree:
                    heapq.heappush(queue, (len(row), k))
            cols[c].clear()
            rows[i] = {}
            steps += 1

    # Empty rows and columns stand for pivots already removed. The rank
    # of the uneliminated part is at most its maximum matching size.
    idx = np.array([j for row in rows for j in row], dtype=np.int32)
    ptr = np.cumsum([0] + [len(row) for row in rows])
    residual = sparse.csr_matrix((np.ones(len(idx)), idx, ptr), shape=a.shape)
    return max(steps, sample_rank), steps + int(structural_rank(residual))


def audit(file, a, binary, threads, row):
    n = a.shape[0]
    rhs = a @ np.sin(np.arange(n) * 0.1 + 1.0)
    run = subprocess.run(
        [binary, file, str(threads)],
        input=rhs.astype("<f8").tobytes(),
        stdout=subprocess.PIPE,
        check=True,
    )
    header, separator, raw = run.stdout.partition(b"\n")
    if not separator:
        raise ValueError(f"{file}: missing driver header")
    if header == b"factor_failed":
        return dict(row, status="factor_failed")
    pos, neg, zero = map(int, header.split())
    if pos + neg + zero != n:
        raise ValueError(f"{file}: inconsistent inertia")
    row.update(positive=pos, negative=neg, zero=zero)
    if not raw:
        return dict(row, status="solve_failed")
    x = np.frombuffer(raw, dtype="<f8")
    if len(x) != n:
        raise ValueError(f"{file}: invalid solution length")
    x_norm = np.max(abs(x))
    rhs_norm = np.max(abs(rhs))
    residual = np.max(abs(a @ x - rhs))
    scale = np.max(abs(a).sum(axis=1)) * x_norm + rhs_norm
    rel = residual / rhs_norm if rhs_norm else residual
    berr = residual / scale if scale else residual
    status = "ok"
    if zero < max(row["active_nullity"], row["exact_lower_bound"] or 0):
        status = "rank_overestimate"
    elif not np.isfinite([x_norm, rel, berr]).all() or rel > 1e-10 or berr > 1e-10:
        status = "residual_failed"
    return dict(row, status=status, solution_inf=x_norm, relative_residual=rel, backward_error=berr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    cases = json.loads(Path(__file__).with_name("manifest_150.json").read_text(encoding="utf-8"))[
        "matrices"
    ]
    with tempfile.TemporaryDirectory() as tmp:
        run_checks(args, cases, Path(tmp))


def run_checks(args, cases, tmp):
    builds = []
    for side, lib in (("before", args.before), ("after", args.after)):
        if lib.suffix != ".rlib":
            raise ValueError(f"{lib}: expected a Rust .rlib, built with the same rustc")
        digest = hashlib.sha256(lib.read_bytes()).hexdigest()
        builds.append(
            (side, compile_driver(Path(__file__).with_suffix(".rs"), lib, tmp / side), digest)
        )

    failures = 0
    with args.csv.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for case in cases:
            file = args.corpus / "benches" / case["file"]
            lo = matrix(file, case)
            if np.all(lo.diagonal() != 0):
                continue
            n = case["n"]
            a = (lo + sparse.tril(lo, k=-1).T).tocsr()
            a.eliminate_zeros()
            active = n - structural_rank(a)
            if not active:
                continue
            # Explicitly stored zeros are potential edges after refactor.
            pattern = lo.copy()
            pattern.data.fill(1)
            stored = n - structural_rank(pattern + sparse.tril(pattern, k=-1).T)
            bound = n - exact_rank_bounds(a)[1] if n <= 50_000 else None
            for side, binary, digest in builds:
                row = {
                    "id": case["id"],
                    "sha256": case["sha256"],
                    "n": n,
                    "threads": args.threads,
                    "stored_nullity": stored,
                    "active_nullity": active,
                    "exact_lower_bound": bound,
                    "build": side,
                    "library_sha256": digest,
                }
                result = audit(file, a, binary, args.threads, row)
                writer.writerow(result)
                out.flush()
                print(case["id"], side, result["status"], flush=True)
                failures += int(side == "after" and result["status"] != "ok")
    if failures:
        raise SystemExit(f"{failures} checks failed on the after build")


if __name__ == "__main__":
    main()
