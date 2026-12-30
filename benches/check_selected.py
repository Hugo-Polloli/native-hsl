"""Cross-check selected entries with independently refined SuperLU columns."""

import argparse
import csv
import hashlib
import json
import os
import sys
from decimal import Decimal, getcontext
from itertools import product
from pathlib import Path

for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from native_hsl import NativeHslNumericError, NativeHslSingularError, NativeHslSolver

getcontext().prec = 65


def matrix(file, case):
    if hashlib.sha256(file.read_bytes()).hexdigest() != case["sha256"]:
        raise ValueError(f"{file}: checksum mismatch")
    with file.open(encoding="latin-1") as f:
        header = next(f).lower().split()
        if header[2:] not in (["coordinate", t, "symmetric"] for t in ("integer", "real")):
            raise ValueError(f"{file}: expected real symmetric coordinate data")
        n, m, nnz = map(int, next(line for line in f if not line.startswith("%")).split())
        rows, cols, data = np.loadtxt(f, comments="%", unpack=True)
    if n != case["n"] or n != m or nnz != len(data) or (rows < cols).any():
        raise ValueError(f"{file}: inconsistent lower triangle")
    return sparse.coo_matrix(
        (data, (rows.astype(int) - 1, cols.astype(int) - 1)), shape=(n, n)
    ).tocsc()


def condition_lower_bound(a, solve):
    """Floor of the best observed infinity-norm condition bound.

    Scaling the binary64 coefficients and the probe vector separately
    to integers does not change ||A|| ||x|| / ||Ax||. The solve callback
    only proposes the second vector. All products and sums here are exact.
    """
    def integers(values):
        ratios = [float(v).as_integer_ratio() for v in values]
        shift = max((d.bit_length() for _, d in ratios), default=1)
        return [v << (shift - d.bit_length()) for v, d in ratios]

    data = integers(a.data)
    rows, cols = a.indptr.tolist(), a.indices.tolist()
    norm = max(sum(map(abs, data[p:q])) for p, q in zip(rows, rows[1:]))

    def measure(vector):
        x = integers(vector)
        residual = max(
            abs(sum(data[k] * x[cols[k]] for k in range(p, q)))
            for p, q in zip(rows, rows[1:])
        )
        return norm * max(map(abs, x)) // residual if residual else None

    x = np.ones(a.shape[0])
    bound = measure(x)
    if bound is None:
        return "infinite"
    if solve is None:
        return bound
    for _ in range(8):
        x = solve(x)
        peak = np.max(np.abs(x))
        if not np.isfinite(peak) or peak == 0:
            return bound
        x /= peak
    other = measure(x)
    return max(bound, other) if other is not None else "infinite"


def reference(a, lu):
    vals = [Decimal.from_float(float(v)) for v in a.data]
    idx, cp = a.indices, a.indptr
    columns = {}

    def column(j):
        if j not in columns:
            b = np.zeros(a.shape[0])
            b[j] = 1.0
            x = [Decimal.from_float(float(v)) for v in lu.solve(b)]
            # Keep x in decimal. Only the correction solves use FP64.
            for k in range(26):
                r = [
                    Decimal(int(i == j)) - sum(vals[p] * x[idx[p]] for p in range(cp[i], cp[i + 1]))
                    for i in range(len(x))
                ]
                err = max(map(abs, r))
                if err < Decimal("1e-40") or k == 25:
                    break
                dx = lu.solve(np.asarray(r, dtype=float))
                x = [v + Decimal.from_float(float(t)) for v, t in zip(x, dx, strict=True)]
            columns[j] = np.asarray(x, dtype=float), float(err)
        return columns[j]

    return column


def check(case, lo, lib, digest, thread_counts):
    n = lo.shape[0]
    a = (lo + sparse.tril(lo, k=-1).T).tocsr()
    try:
        lu = splu(a.tocsc())
    except RuntimeError:
        lu = None
    bound = condition_lower_bound(a, lu.solve if lu is not None else None)
    column = reference(a, lu) if lu is not None else None
    pattern = lo.copy()
    pattern.data.fill(1.0)
    for threads, threshold in product(thread_counts, (0.01, 0.5)):
        probes = None
        # Choose the worst residuals after refinement. Reuse those columns
        # for the raw recurrence so a comparison samples the same entries.
        for steps in (2, 0):
            row = dict.fromkeys(FIELDS, "")
            row.update(
                id=case["id"],
                sha256=case["sha256"],
                library_sha256=digest,
                threads=threads,
                n=n,
                condition_lower_bound=bound,
                threshold=threshold,
                max_ir_steps=steps,
            )
            try:
                with NativeHslSolver(
                    lib_path=lib, num_threads=threads, pivot_threshold=threshold, max_ir_steps=steps
                ) as solver:
                    if not Path(solver._lib._name).samefile(lib):
                        raise RuntimeError("loaded a different library")
                    solver.factor_csc(n, lo.indptr, lo.indices, lo.data)
                    st = solver.stats()
                    row.update(pairs=st.num_2x2_pivots, delayed=st.num_delayed_pivots)
                    diag = solver.inv_diag()
                    cp, ri, vals = solver.selected_inv()
            except NativeHslSingularError:
                row["status"] = "singular"
                yield row
                continue
            except NativeHslNumericError:
                row["status"] = "numeric_failure"
                yield row
                continue
            if not np.all(np.isfinite(vals)) or not np.array_equal(diag, vals[cp[:-1]]):
                raise ValueError(f"{case['id']}: the two inverse queries disagree")
            z = sparse.csc_matrix((vals, ri, cp), shape=(n, n))
            if not z.has_canonical_format or np.any(ri[cp[:-1]] != np.arange(n)):
                raise ValueError(
                    f"{case['id']}: expected sorted lower columns including each diagonal"
                )
            selected_pattern = z.copy()
            selected_pattern.data.fill(1.0)
            if pattern.multiply(selected_pattern).nnz != pattern.nnz:
                raise ValueError(f"{case['id']}: missing input entries in the selected pattern")
            row["stored_entries"] = z.nnz
            zr = z.tocsr()
            products = a.multiply(z + sparse.tril(z, k=-1).T)
            err_az = abs(np.asarray(products.sum(axis=0)).ravel() - 1.0)
            scaled_az = err_az / (1.0 + np.asarray(abs(products).sum(axis=0)).ravel())
            if not np.all(np.isfinite(scaled_az)):
                raise ValueError(f"{case['id']}: nonfinite diagonal residual")
            row["az_diag_max"] = float(max(err_az))
            row["az_scaled_max"] = float(max(scaled_az))
            if column is None:
                row["status"] = "superlu_failure"
                yield row
                continue
            if probes is None:
                probes = list(
                    dict.fromkeys(
                        [
                            int(np.argmax(abs(diag))),
                            n // 3,
                            2 * n // 3,
                            int(np.argmax(err_az)),
                            int(np.argmax(scaled_az)),
                        ]
                    )
                )
            row["columns"] = " ".join(map(str, probes))
            residual, diag_error, selected_error = 0.0, 0.0, 0.0
            count = overlap = 0
            for j in probes:
                ref, err = column(j)
                residual = max(residual, err)
                diag_error = max(diag_error, abs(diag[j] - ref[j]) / max(1.0, abs(ref[j])))
                ids = np.r_[
                    zr.indices[zr.indptr[j] : zr.indptr[j + 1] - 1],
                    ri[cp[j] : cp[j + 1]],
                ]
                got = np.r_[
                    zr.data[zr.indptr[j] : zr.indptr[j + 1] - 1],
                    vals[cp[j] : cp[j + 1]],
                ]
                target = ref[ids]
                if not np.all(np.isfinite(target)) or not np.isfinite(err) or not np.any(target):
                    raise ValueError(f"{case['id']}: invalid reference column {j}")
                selected_error = max(selected_error, max(abs(got - target)) / max(abs(target)))
                count += len(ids)
                # A pair of probed columns can visit the same stored
                # off-diagonal entry twice. Count one of its orientations.
                overlap += sum(i < j and i in ids for i in probes)
            row.update(
                status="checked" if residual <= 1e-25 else "unresolved_reference",
                entries=count,
                distinct_entries=count - overlap,
                ref_residual_inf=residual,
                diag_scaled_max=diag_error,
                column_relative_max=selected_error,
            )
            yield row


FIELDS = (
    "id",
    "sha256",
    "library_sha256",
    "threads",
    "n",
    "condition_lower_bound",
    "threshold",
    "max_ir_steps",
    "pairs",
    "delayed",
    "status",
    "az_diag_max",
    "az_scaled_max",
    "columns",
    "entries",
    "distinct_entries",
    "stored_entries",
    "ref_residual_inf",
    "diag_scaled_max",
    "column_relative_max",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--lib", type=Path, default=os.environ.get("NATIVE_HSL_LIB"))
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2])
    args = parser.parse_args()
    if args.lib is None or not args.lib.is_file():
        parser.error("set --lib or NATIVE_HSL_LIB to the shared library")
    if min(args.threads) < 1 or len(set(args.threads)) != len(args.threads):
        parser.error("expected distinct positive thread counts")
    lib = args.lib.resolve()
    digest = hashlib.sha256(lib.read_bytes()).hexdigest()
    failures = 0
    cases = json.loads(Path(__file__).with_name("manifest_150.json").read_text(encoding="utf-8"))[
        "matrices"
    ]
    with args.csv.open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for case in cases:
            if case["n"] <= 5000:
                lo = matrix(args.corpus / "benches" / case["file"], case)
                for row in check(case, lo, lib, digest, args.threads):
                    failures += int(row["status"] in ("unresolved_reference", "superlu_failure"))
                    writer.writerow(row)
                    out.flush()
                    print(
                        row["id"],
                        row["threads"],
                        row["threshold"],
                        row["max_ir_steps"],
                        row["status"],
                        row["column_relative_max"],
                        flush=True,
                    )
    if failures:
        raise SystemExit(f"{failures} independent reference checks failed")


if __name__ == "__main__":
    main()
