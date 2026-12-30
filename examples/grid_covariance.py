"""Marginal variances and covariances of a spatial field with a sum constraint.

Run with NATIVE_HSL_LIB pointing to the release library. Only Python's standard
library is required. The weighted grid is periodic so a separate Fourier
calculation can check all returned entries without a dense matrix.
"""

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from native_hsl import NativeHslSolver


def precision(side, wx, wy):
    """Lower CSC of [Q e; e' 0] for the grid Laplacian Q and unit constant e."""
    if side < 3:
        raise ValueError("the grid needs at least three points per direction")
    n = side * side
    ptr, rows, values = [0], [], []
    for j in range(n):
        y, x = divmod(j, side)
        col = {j: 2 * (wx + wy), n: 1 / side}
        for step in (-1, 1):
            col[y * side + (x + step) % side] = -wx
            col[((y + step) % side) * side + x] = -wy
        for i in sorted(col):
            if i >= j:
                rows.append(i)
                values.append(col[i])
        ptr.append(len(rows))
    ptr.append(len(rows))  # The multiplier column has no lower entries.
    return ptr, rows, values


def covariance(side, wx, wy):
    """Green's function of Q on the mean-zero subspace, indexed by (dy, dx)."""
    freq = range(side)
    lap = [4 * math.sin(math.pi * min(kx, side - kx) / side) ** 2 for kx in freq]
    phases = [math.cos(math.tau * min(k, side - k) / side) for k in freq]
    cosine = [[phases[(kx * d) % side] for kx in freq] for d in freq]
    # Drop the constant mode. Evenness in each direction leaves cosine terms.
    along_x = [
        [
            math.fsum(cosine[dx][kx] / (wx * lap[kx] + wy * lap[ky]) for kx in freq if kx or ky)
            for dx in freq
        ]
        for ky in freq
    ]
    return [
        [math.fsum(cosine[dy][ky] * along_x[ky][dx] for ky in freq) / side**2 for dx in freq]
        for dy in freq
    ]


def check(side, threads):
    n = side**2
    with NativeHslSolver(num_threads=threads) as solver:
        for step, (wx, wy) in enumerate(((1.0, 1.0), (0.25, 3.0))):
            ptr, rows, values = precision(side, wx, wy)
            if step == 0:
                stats = solver.factor_csc(n + 1, ptr, rows, values)
            else:
                stats = solver.refactor_values(values)
            if (stats.inertia_pos, stats.inertia_neg, stats.inertia_zero) != (n, 1, 0):
                raise ArithmeticError(f"unexpected inertia {stats.inertia}")

            diag = solver.inv_diag()
            z = solver.selected_inv()
            ref = covariance(side, wx, wy)
            diag_l2 = math.sqrt(math.fsum((d - ref[0][0]) ** 2 for d in diag[:n]) + diag[n] ** 2)
            largest = 0.0
            for j in range(n + 1):
                y, x = divmod(j, side)
                missing = set(rows[ptr[j] : ptr[j + 1]]) | {j}
                for p in range(z.col_ptr[j], z.col_ptr[j + 1]):
                    i = int(z.row_idx[p])
                    missing.discard(i)
                    # The inverse is [Q^+ e; e' 0]. Only Q^+ is a covariance.
                    if i == n:
                        exact = 0.0 if j == n else 1 / side
                    else:
                        exact = ref[(i // side - y) % side][(i % side - x) % side]
                    if not math.isfinite(z.values[p]):
                        raise ArithmeticError(f"nonfinite entry ({i}, {j})")
                    largest = max(largest, abs(z.values[p] - exact))
                if missing:
                    raise ArithmeticError(f"missing inverse entries in column {j}")
            yield wx, wy, diag[0], len(z.values), diag_l2, largest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--side", type=int, default=32)
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    for wx, wy, var, count, l2, worst in check(args.side, args.threads):
        print(
            f"weights=({wx}, {wy}) variance={var:.12g} selected={count} "
            f"diagonal_l2={l2:.3g} max_entry_error={worst:.3g}"
        )
