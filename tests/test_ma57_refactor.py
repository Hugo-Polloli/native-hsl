"""Exercise the actual MA57 exports and compare each refactor with the C solver.

With no inputs, run a small analytic case in CI. Pass Matrix Market files for
the larger changing-value benchmark. Timing excludes analysis and two warmups.
"""

import argparse
import ctypes as c
import os
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from python.native_hsl import NativeHslSolver


def matrix(path):
    if path is None:
        # Two saddle pairs with a weak coupling between them.
        return 4, [(1, 1, 2.), (2, 1, 0.1), (2, 2, 3.), (3, 1, 1.), (4, 2, -1.)]
    with path.open() as f:
        header = f.readline().lower().split()
        assert header[-1] == "symmetric" and header[3] in ("real", "integer", "pattern")
        rows = (line.split() for line in f if line.strip() and not line.startswith("%"))
        n, m, ne = map(int, next(rows))
        entries = [(int(v[0]), int(v[1]), float(v[2]) if len(v) == 3 else 1.) for v in rows]
        assert n == m and len(entries) == ne
        return n, entries


def integer(x):
    return c.byref(c.c_int(x))


def check_rank_warning(lib):
    # Leaves 2 and 3 share one neighbor. The isolated fourth variable
    # supplies a separate zero. At tolerance zero the guard must reject a
    # spurious rounded pivot even after a stricter retry.
    ir = (c.c_int * 4)(1, 2, 3, 4)
    jc = (c.c_int * 4)(1, 1, 1, 4)
    a = (c.c_double * 4)(1., 1., 1. / 3., 0.)
    cntl, icntl = (c.c_double * 5)(), (c.c_int * 20)()
    lib.ma57id_(cntl, icntl)
    cntl[1], icntl[5], icntl[14] = 0., 1, 0
    info, rinfo = (c.c_int * 40)(), (c.c_double * 20)()
    keep, iw = (c.c_int * 128)(), (c.c_int * 20)()
    lib.ma57ad_(integer(4), integer(4), ir, jc, integer(128), keep, iw, icntl, info, rinfo)
    assert info[0] == 0, info[:4]
    fact, ifact = (c.c_double * 128)(), (c.c_int * 128)()
    lib.ma57bd_(integer(4), integer(4), a, fact, integer(128), ifact, integer(128),
                integer(128), keep, iw, icntl, cntl, info, rinfo)
    assert (info[0], info[1], info[24]) == (4, 2, 2), info[:26]


def check(lib, path, eps, repeats):
    n, entries = matrix(path)
    entries.extend((i, i, 0.) for i in range(1, n + 1))
    ne = len(entries)
    ia, ja, values = zip(*entries)
    rows, cols = [i - 1 for i in ia], [j - 1 for j in ja]
    ir, jc = (c.c_int * ne)(*ia), (c.c_int * ne)(*ja)
    cntl, icntl = (c.c_double * 5)(), (c.c_int * 20)()
    lib.ma57id_(cntl, icntl)
    cntl[0] = 1e-8
    icntl[4], icntl[5], icntl[10], icntl[11], icntl[14], icntl[15] = 0, 5, 16, 16, 1, 0
    info, rinfo = (c.c_int * 40)(), (c.c_double * 20)()
    lk = 5 * n + ne + max(n, ne) + 42
    keep, iw = (c.c_int * lk)(), (c.c_int * (5 * n))()
    lib.ma57ad_(integer(n), integer(ne), ir, jc, integer(lk), keep, iw, icntl, info, rinfo)
    assert info[0] >= 0, info[:4]
    fact, ifact = (c.c_double * info[8])(), (c.c_int * info[9])()
    rng, times = random.Random(3), []
    with NativeHslSolver(num_threads=1, pivot_threshold=1e-8, nemin=16, scaling=True) as solver:
        solver.analyze_triplets(n, rows, cols)
        for step in range(repeats + 2):
            v = [x * (1 + eps * rng.random()) for x in values]
            a = (c.c_double * ne)(*v)
            for _ in range(3):
                start = time.perf_counter()
                lib.ma57bd_(integer(n), integer(ne), a, fact, integer(len(fact)), ifact,
                            integer(len(ifact)), integer(lk), keep, iw, icntl, cntl, info, rinfo)
                elapsed = (time.perf_counter() - start) * 1000
                if info[0] in (-3, 10):
                    assert info[16] > len(fact)
                    fact = (c.c_double * info[16])()
                elif info[0] in (-4, 11):
                    assert info[17] > len(ifact)
                    ifact = (c.c_int * info[17])()
                else:
                    break
            assert info[0] == 0, (path, step, info[:26])
            if step >= 2:
                times.append(elapsed)
            stats = solver.factor_triplets(n, rows, cols, v)
            assert (info[23], info[24], info[13], info[20]) == (
                stats["inertia_neg"], n - stats["inertia_zero"], stats["nnz_l"],
                stats["max_front_size"],
            ), (path, step, info[:26], stats)
            if path is None:
                assert info[23] == 2
                rhs, work = (c.c_double * n)(), (c.c_double * n)()
                for i, j, x in zip(rows, cols, v):
                    rhs[i] += x
                    if i != j:
                        rhs[j] += x
                lib.ma57cd_(integer(1), integer(n), fact, integer(len(fact)), ifact,
                            integer(len(ifact)), integer(1), rhs, integer(n), work,
                            integer(n), iw, icntl, info)
                assert info[0] == 0 and max(abs(x - 1) for x in rhs) < 1e-12
            elif path.stem == "TSOPF_FS_b162_c1":
                assert info[13] < 2_000_000 and info[20] < 600, info[:26]
    print(path or "saddle", eps, f"{statistics.median(times):.3f} ms", info[13], "entries", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    os.environ["NATIVE_HSL_THREADS"] = "1"
    dll = c.CDLL(os.path.abspath(os.environ["NATIVE_HSL_COINHSL_LIB"]))
    for name in ("ma57id_", "ma57ad_", "ma57bd_", "ma57cd_"):
        getattr(dll, name).restype = None
    check_rank_warning(dll)
    for source in args.inputs or [None]:
        for change in (0.001, 0.1):
            check(dll, source, change, args.repeats)
