"""Python tests for complex selected inversion and reverse-mode backward() in native-hsl."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from native_hsl import (
    NATIVE_HSL_COMPLEX_HERMITIAN,
    NATIVE_HSL_COMPLEX_SYMMETRIC,
    NativeHslComplexSolver,
    NativeHslSolver,
)


class ComplexSelectedAndBackwardTests(unittest.TestCase):
    def test_real_backward_finite_diff_ctypes_and_scipy(self):
        try:
            import numpy as np
            import scipy.sparse as sp
        except ImportError:
            self.skipTest("NumPy/SciPy optional")
        from scipy_compat import spldlt

        n = 12
        rng = np.random.default_rng(7)
        dense = rng.standard_normal((n, n)) * 0.2
        dense = 0.5 * (dense + dense.T)
        for i in range(n):
            dense[i, i] = 3.5 if i % 2 == 0 else -2.7
        a_lower = sp.tril(sp.csc_matrix(dense), format="csc")
        a_lower.sort_indices()
        b = rng.standard_normal(n)

        w = np.linspace(0.5, 1.5, n)
        c = np.linspace(-0.4, 0.6, n)

        def loss_and_grad(x):
            return float(0.5 * np.sum(w * x * x) + np.sum(c * np.sin(x))), w * x + c * np.cos(x)

        with NativeHslSolver(num_threads=1) as solver:
            solver.factor_csc(n, a_lower.indptr, a_lower.indices, a_lower.data)
            x, _ = solver.solve(b)
            _, gx = loss_and_grad(x)
            ga, gb = solver.backward(x, gx)

            eps = 1e-4

            def fd4(f):
                return (8.0 * (f(eps) - f(-eps)) - (f(2 * eps) - f(-2 * eps))) / (12.0 * eps)

            scale_b = max(float(np.max(np.abs(gb))), 1.0)
            for i in range(n):
                def eval_b(d, i=i):
                    bp = b.copy()
                    bp[i] += d
                    return loss_and_grad(solver.solve(bp)[0])[0]

                fd = fd4(eval_b)
                self.assertLess(abs(gb[i] - fd) / max(abs(fd), abs(gb[i]), 1e-2 * scale_b), 1e-9)

            scale_a = max(float(np.max(np.abs(ga))), 1.0)
            vals = a_lower.data.copy()
            for p in range(len(vals)):
                orig = vals[p]

                def eval_a(d, p=p, orig=orig):
                    vals[p] = orig + d
                    solver.refactor_values(vals)
                    return loss_and_grad(solver.solve(b)[0])[0]

                fd = fd4(eval_a)
                vals[p] = orig
                self.assertLess(abs(ga[p] - fd) / max(abs(fd), abs(ga[p]), 1e-2 * scale_a), 1e-9)

        with spldlt(sp.csc_matrix(dense), num_threads=1) as lu:
            x_sp = lu.solve(b)
            _, gx_sp = loss_and_grad(x_sp)
            ga_csc, gb_sp = lu.backward(x_sp, gx_sp)
            np.testing.assert_allclose(ga_csc.data, ga, rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(gb_sp, gb, rtol=1e-12, atol=1e-13)

    def test_complex_selected_inv_and_backward(self):
        try:
            import numpy as np
            import scipy.sparse as sp
        except ImportError:
            self.skipTest("NumPy/SciPy optional")

        n = 16
        rng = np.random.default_rng(123)
        for kind_name, kind_code in (
            ("symmetric", NATIVE_HSL_COMPLEX_SYMMETRIC),
            ("hermitian", NATIVE_HSL_COMPLEX_HERMITIAN),
        ):
            m = (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))) * 0.15
            if kind_code == NATIVE_HSL_COMPLEX_SYMMETRIC:
                a = 0.5 * (m + m.T)
                a += np.diag(np.where(np.arange(n) % 2 == 0, 3.0 + 0.5j, -2.5 - 0.3j))
            else:
                a = 0.5 * (m + m.conj().T)
                a += np.diag(np.where(np.arange(n) % 2 == 0, 3.0, -2.5))
            a_lower = sp.tril(sp.csc_matrix(a), format="csc")
            a_lower.sort_indices()
            exact = np.linalg.inv(a)

            with NativeHslComplexSolver(kind_name, num_threads=1) as solver:
                solver.factor_csc(n, a_lower.indptr, a_lower.indices, a_lower.data)
                diag = solver.inv_diag()
                z = solver.selected_inv()
                np.testing.assert_allclose(diag, np.diag(exact), rtol=1e-13, atol=1e-13)
                for j in range(n):
                    for p in range(z.col_ptr[j], z.col_ptr[j + 1]):
                        i = z.row_idx[p]
                        self.assertLess(abs(z.values[p] - exact[i, j]), 1e-13)

                # Finite-difference check on backward()
                b = rng.standard_normal(n) + 1j * rng.standard_normal(n)
                x, _ = solver.solve(b)
                w = np.linspace(0.5, 1.5, n)
                c = rng.standard_normal(n) + 1j * rng.standard_normal(n)

                def closs(v):
                    return float(np.sum(w * (v.real**2 + v.imag**2)) + np.sum((c.conj() * v).real))

                gx = 2.0 * w * x + c
                ga, gb = solver.backward(x, gx)

                eps = 1e-4

                def fd4(f):
                    return (8.0 * (f(eps) - f(-eps)) - (f(2 * eps) - f(-2 * eps))) / (12.0 * eps)

                scale_b = max(float(np.max(np.abs(gb))), 1.0)
                for i in range(n):
                    def eval_b_re(d, i=i):
                        bp = b.copy()
                        bp[i] += d
                        return closs(solver.solve(bp)[0])

                    def eval_b_im(d, i=i):
                        bp = b.copy()
                        bp[i] += 1j * d
                        return closs(solver.solve(bp)[0])

                    fd = fd4(eval_b_re) + 1j * fd4(eval_b_im)
                    self.assertLess(abs(gb[i] - fd) / max(abs(fd), abs(gb[i]), 1e-2 * scale_b), 1e-9)

                scale_a = max(float(np.max(np.abs(ga))), 1.0)
                vals = a_lower.data.copy()
                for j in range(n):
                    for p in range(a_lower.indptr[j], a_lower.indptr[j + 1]):
                        i = a_lower.indices[p]
                        orig = vals[p]

                        def eval_a(d, p=p, orig=orig):
                            vals[p] = orig + d
                            solver.refactor_values(vals)
                            return closs(solver.solve(b)[0])

                        fd_re = fd4(eval_a)
                        fd_im = (
                            0.0
                            if kind_code == NATIVE_HSL_COMPLEX_HERMITIAN and i == j
                            else fd4(lambda d: eval_a(1j * d))
                        )
                        vals[p] = orig
                        fd = fd_re + 1j * fd_im
                        self.assertLess(abs(ga[p] - fd) / max(abs(fd), abs(ga[p]), 1e-2 * scale_a), 1e-9)


if __name__ == "__main__":
    unittest.main()
