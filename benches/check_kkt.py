"""Bound inertia from independent zero-diagonal rows and probe conditioning on the flagship set."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from check_selected import NativeHslSolver, condition_lower_bound, matrix
from check_rank import exact_rank_bounds
from scipy import sparse


def signs(a):
    """If A = [H, B; B', 0], both sign counts are at least rank(B).

    A nonsingular r by r minor of B selects a 2r by 2r principal
    submatrix congruent to [0, I; I, 0]. Apply interlacing. An edge
    within the zero-diagonal rows invalidates this particular split.
    """
    zeros = a.diagonal() == 0
    count = int(zeros.sum())
    if not count:
        return 0, 0, 0, 0
    columns = a[:, zeros]
    internal = columns[zeros].nnz
    if internal:
        return count, internal, None, None
    lower, upper = exact_rank_bounds(columns[~zeros].tocsr())
    return count, 0, lower, upper


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--lib", type=Path, required=True)
    args = parser.parse_args()
    lib = args.lib.resolve(strict=True)
    digest = hashlib.sha256(lib.read_bytes()).hexdigest()
    cases = json.loads(Path(__file__).with_name("manifest.json").read_text(encoding="utf-8"))
    with args.csv.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow([
            "id", "sha256", "library_sha256", "n", "zero_rows", "zero_block_nnz",
            "rank_lower", "rank_upper", "positive", "negative", "zero", "condition_lower_bound",
        ])
        for case in cases["matrices"]:
            lo = matrix(args.corpus / "benches" / case["file"], case)
            a = (lo + sparse.tril(lo, k=-1).T).tocsr()
            a.eliminate_zeros()
            n = a.shape[0]
            count, internal, lower, upper = signs(a)
            with NativeHslSolver(lib_path=lib, num_threads=1, max_ir_steps=0) as solver:
                if not Path(solver._lib._name).samefile(lib):
                    raise RuntimeError("loaded a different library")
                st = solver.factor_csc(n, lo.indptr, lo.indices, lo.data)
                inertia = st["inertia_pos"], st["inertia_neg"], st["inertia_zero"]
                bound = condition_lower_bound(a, lambda x: solver.solve(x)[0])
            writer.writerow([
                case["id"], case["sha256"], digest, n, count, internal, lower, upper,
                *inertia, bound,
            ])
            out.flush()
            print(case["id"], count, lower, upper, inertia, bound, flush=True)
            if (
                sum(inertia) != n or min(inertia) < 0 or min(inertia[:2]) < (lower or 0)
                or (upper is not None and inertia[2] < count - upper)
            ):
                raise ValueError(f"{case['id']}: inertia contradicts the exact sign bound")


if __name__ == "__main__":
    main()
