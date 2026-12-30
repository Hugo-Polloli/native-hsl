"""Run with NATIVE_HSL_LIB set or a local release build. NumPy and SciPy are optional."""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "examples"))
from grid_covariance import check as check_grid
from native_hsl import (
    NATIVE_HSL_ERR_OOM,
    NativeHslInvalidArgsError,
    NativeHslOutOfMemoryError,
    NativeHslSingularError,
    NativeHslSolver,
)


class SelectedTests(unittest.TestCase):
    def test_inverse_upgrade_publishes_new_pivot_counts(self):
        for method in ("inv_diag", "selected_inv"):
            with NativeHslSolver(
                ordering="natural", scaling=False, num_threads=1, pivot_threshold=1e-8
            ) as solver:
                values = [1e-7, 1.0, 0.0]
                first = solver.factor_csc(2, [0, 2, 3], [0, 1, 1], values)
                self.assertEqual(first["num_2x2_pivots"], 0)
                getattr(solver, method)()
                self.assertEqual(solver.stats()["num_2x2_pivots"], 1)
                self.assertEqual(solver.refactor_values(values)["num_2x2_pivots"], 0)

    def test_numeric_failure_after_dimension_change(self):
        # Inject a failure after successful native analysis without actually
        # exhausting the machine's memory.
        with NativeHslSolver(num_threads=1) as solver:
            for kind in ("csc", "triplets"):
                solver.factor_csc(2, [0, 1, 2], [0, 1], [1.0, -2.0])

                def fail(handle, n, *args, kind=kind):
                    analyze = getattr(solver._lib, "native_hsl_analyze_" + kind)
                    self.assertEqual(analyze(handle, n, *args[:-1]), 0)
                    self.assertNotEqual(solver._lib.native_hsl_get_stats(None, None), 0)
                    return NATIVE_HSL_ERR_OOM

                with (
                    patch.object(solver._lib, "native_hsl_factor_" + kind, side_effect=fail),
                    self.assertRaises(NativeHslOutOfMemoryError),
                ):
                    if kind == "csc":
                        solver.factor_csc(3, [0, 1, 2, 3], [0, 1, 2], [1.0] * 3)
                    else:
                        solver.factor_triplets(3, [0, 1, 2], [0, 1, 2], [1.0] * 3)
                self.assertIn("native_hsl_get_stats", solver.last_error_message())
                with self.assertRaisesRegex(ValueError, "matrix dimension 3"):
                    solver.solve([1.0, 2.0])
                with self.assertRaises(RuntimeError):
                    solver.refactor_values([2.0, -4.0])

    def test_singular_first_factor_and_changed_dimension(self):
        with NativeHslSolver(num_threads=1) as solver:
            with self.assertRaises(NativeHslSingularError):
                solver.factor_csc(2, [0, 1, 2], [0, 1], [1.0, 0.0])
            for fn in (solver.inv_diag, solver.selected_inv):
                with self.assertRaises(NativeHslSingularError):
                    fn()
            solver.refactor_values([2.0, -4.0])
            self.assertEqual(list(solver.inv_diag()), [0.5, -0.25])
            with self.assertRaises(NativeHslSingularError):
                solver.factor_triplets(3, [0, 1], [0, 1], [1.0, -2.0])
            for fn in (solver.inv_diag, solver.selected_inv):
                with self.assertRaises(NativeHslSingularError):
                    fn()
            with self.assertRaises(RuntimeError):
                solver.refactor_values([2.0, -4.0])

    def test_constrained_covariance_against_fourier_modes(self):
        for side in (8, 15):
            rows = list(check_grid(side, 1))
            self.assertEqual(len(rows), 2)
            for wx, wy, variance, nnz, l2, largest in rows:
                with self.subTest(side=side, wx=wx, wy=wy):
                    self.assertGreater(variance, 0)
                    self.assertGreater(nnz, side**2)
                    self.assertLess(l2, 1e-12)
                    self.assertLess(largest, 1e-12)

    def test_ctypes(self):
        with NativeHslSolver(num_threads=1) as solver:
            with self.assertRaises(NativeHslInvalidArgsError):
                solver.inv_diag()
            with self.assertRaises(ValueError):
                solver.factor_csc(2, [0, 4, 4], [1], [1.0])
            solver.factor_csc(2, [0, 1, 1], [1], [2.0])
            self.assertEqual(list(solver.inv_diag()), [0.0, 0.0])
            z = solver.selected_inv()
            if hasattr(z.values, "flags"):
                for buf in (*z, solver.inv_diag()):
                    self.assertTrue(buf.flags.owndata)
            self.assertEqual(list(z.col_ptr), [0, 2, 3])
            self.assertEqual(list(z.row_idx), [0, 1, 1])
            self.assertAlmostEqual(z.values[1], 0.5, places=14)
            solver.refactor_values([-4.0])
            self.assertAlmostEqual(solver.selected_inv().values[1], -0.25, places=14)
            with self.assertRaises(NativeHslSingularError):
                solver.refactor_values([0.0])
            with self.assertRaises(NativeHslSingularError):
                solver.selected_inv()
        self.assertAlmostEqual(z.values[1], 0.5, places=14)
        with self.assertRaises(RuntimeError):
            solver.inv_diag()

    def test_concurrent_batch_and_inverse_share_one_handle(self):
        import ctypes
        from concurrent.futures import ThreadPoolExecutor
        from threading import Barrier

        with NativeHslSolver(num_threads=1) as solver:
            solver.factor_csc(2, [0, 1, 1], [1], [2.0])
            ready = Barrier(2)

            def inverse():
                ready.wait()
                for _ in range(50):
                    self.assertEqual(list(solver.selected_inv().values), [0.0, 0.5, 0.0])
                    self.assertEqual(list(solver.inv_diag()), [0.0, 0.0])

            def solve():
                ready.wait()
                for _ in range(50):
                    data = (ctypes.c_double * 5)(2.0, 4.0, -8.0, -2.0, 0.0)
                    shifted = ctypes.cast(ctypes.byref(data, 8), ctypes.POINTER(ctypes.c_double))
                    status = solver._lib.native_hsl_solve_batch(solver._handle, 2, 2, data, shifted)
                    self.assertEqual(status, 0)
                    self.assertEqual(list(data), [2.0, 2.0, 1.0, -1.0, -4.0])

            with ThreadPoolExecutor(max_workers=2) as workers:
                tasks = [workers.submit(inverse), workers.submit(solve)]
                for job in tasks:
                    job.result()

    def test_shared_solve_statistics(self):
        with NativeHslSolver(
            num_threads=1, ordering="natural", scaling=False, pivot_threshold=1e-10, ir_tol=1e-14
        ) as solver:
            solver.factor_csc(2, [0, 2, 3], [0, 1, 1], [1e-8, 1.0, 1.0])
            b = [1.23456789012345, 0.2]
            _, single = solver.solve(b)
            # The second row sums nearly cancelling numbers. The final
            # residual cannot be zero for this right-hand side.
            self.assertGreater(single["ir_steps"], 0)
            self.assertGreater(single["backward_error"], 0.0)
            self.assertLessEqual(single["backward_error"], 1e-14)
            try:
                import numpy as np
            except ImportError:
                batch = [[0.0, 0.0], b, [0.0, 0.0]]
            else:
                batch = np.array([[0.0, 0.0], b, [0.0, 0.0]]).T
            _, many = solver.solve_batch(batch)
            self.assertEqual(many["ir_steps"], single["ir_steps"])
            self.assertEqual(many["backward_error"], single["backward_error"])
            _, exact = solver.solve([0.0, 0.0])
            self.assertEqual(exact["ir_steps"], 0)
            self.assertEqual(exact["backward_error"], 0.0)

    def test_empty_batch_validates_the_handle(self):
        try:
            import numpy as np
        except ImportError:
            empty = []
        else:
            empty = np.empty((2, 0))
        from contextlib import nullcontext
        from unittest.mock import patch

        for legacy in (False, True):
            with self.subTest(legacy=legacy), NativeHslSolver(num_threads=1) as solver:
                stub = patch.object(solver._lib, "native_hsl_solve_batch", None)
                with stub if legacy else nullcontext():
                    with self.assertRaises(NativeHslInvalidArgsError):
                        solver.solve_batch(empty)
                    solver.factor_csc(2, [0, 1, 2], [0, 1], [2.0, -4.0])
                    result, _ = solver.solve_batch(empty)
                    self.assertEqual(getattr(result, "shape", len(result)), getattr(empty, "shape", 0))
                    with self.assertRaises(NativeHslSingularError):
                        solver.refactor_values([0.0, 0.0])
                    with self.assertRaises(NativeHslInvalidArgsError):
                        solver.solve_batch(empty)

    def test_scipy_complex_batch_reports_both_parts(self):
        try:
            import numpy as np
            import scipy.sparse as sp
        except ImportError:
            self.skipTest("SciPy is optional")
        from scipy_compat import spldlt

        a = np.array([[1e-8, 1.0], [1.0, 1.0]])
        with spldlt(
            sp.csc_matrix(a), num_threads=1, ordering="natural", scaling=False,
            pivot_threshold=1e-10, ir_tol=1e-14,
        ) as solver:
            b = np.array([1.23456789012345, 0.2])
            for rhs in (b + 0j, b * 1j, np.column_stack((b + 0j, b * (1 - 2j)))):
                sol = solver.solve(rhs)
                self.assertEqual(sol.shape, rhs.shape)
                np.testing.assert_allclose(a @ sol, rhs, rtol=2e-14)
                self.assertGreater(solver.stats["ir_steps"], 0)
                self.assertGreater(solver.stats["backward_error"], 0.0)
                self.assertLessEqual(solver.stats["backward_error"], 1e-14)
            self.assertEqual(solver.solve(np.empty((2, 0), dtype=complex)).shape, (2, 0))

    def test_batch_and_aliases(self):
        with NativeHslSolver(num_threads=1) as solver:
            solver.factor_csc(2, [0, 1, 2], [0, 1], [2.0, -4.0])
            try:
                import numpy as np
            except ImportError:
                x, _ = solver.solve_batch([[2.0, 4.0], [6.0, 8.0], [0.0, 0.0]])
                self.assertEqual(x, [[1.0, -1.0], [3.0, -2.0], [0.0, 0.0]])
                with self.assertRaises(ValueError):
                    solver.solve_batch([[2.0]])
                return
            for order in ["F", "C"]:
                buf = np.array([[2.0, 6.0, 0.0, 99.0], [4.0, 8.0, 0.0, 99.0]], order=order)
                # The first column of output aliases the next input.
                out = buf[:, 1:]
                x, _ = solver.solve_batch(buf[:, :3], out=out)
                self.assertIs(x, out)
                np.testing.assert_array_equal(x, [[1.0, 3.0, 0.0], [-1.0, -2.0, 0.0]])
                buf[1, -1] = np.nan
                saved = buf.copy()
                with self.assertRaises(NativeHslInvalidArgsError):
                    solver.solve_batch(buf, out=buf)
                np.testing.assert_array_equal(buf, saved)
                out.flags.writeable = False
                with self.assertRaises(ValueError):
                    solver.solve_batch(out, out=out)

    def test_scipy_singular_refactor_keeps_stats_consistent(self):
        try:
            import numpy as np
            import scipy.sparse as sp
        except ImportError:
            self.skipTest("SciPy is optional")
        from scipy_compat import spldlt

        with spldlt(sp.csc_matrix([[2.0, 1.0], [1.0, 2.0]]), num_threads=1) as solver:
            for a in [np.ones((2, 2)), np.diag([1.0, 0.0, 1.0])]:
                with self.assertRaises(NativeHslSingularError):
                    solver.refactor(sp.csc_matrix(a))
                self.assertEqual(solver.shape, a.shape)
                self.assertEqual(solver.stats["n"], len(a))
                self.assertEqual(solver.inertia.zero, 1)
                with self.assertRaises(NativeHslSingularError):
                    solver.inv_diag()
                with self.assertRaises(NativeHslSingularError):
                    solver.selected_inv()
            solver.refactor(sp.eye(3, format="csc"))
            self.assertEqual(solver.inertia.zero, 0)
            np.testing.assert_array_equal(solver.inv_diag(), np.ones(3))

        with spldlt(sp.eye(2, format="csc"), num_threads=1) as solver:
            with self.assertRaises(NativeHslSingularError):
                solver.refactor(sp.diags([0.0, 1.0], format="csc"))
            self.assertIn("unfactored", repr(solver))
        self.assertIn("closed", repr(solver))

    def test_scipy(self):
        try:
            import numpy as np
            import scipy.sparse as sp
        except ImportError:
            self.skipTest("SciPy is optional")
        from scipy_compat import spldlt

        rng = np.random.default_rng(42)
        for n in (2, 13, 65, 138):
            m = n // 2
            constraint = 0.01 * rng.standard_normal((m, n - m))
            constraint[:, :m] += np.eye(m)
            a = np.zeros((n, n))
            a[m:, :m] = constraint.T
            a[:m, m:] = constraint
            a[m:, m:] = np.diag(np.linspace(1.0, 2.0, n - m))
            if n == 2:
                a[1, 1] = 0.0
            exact = np.linalg.inv(a)
            with spldlt(sp.csc_matrix(a), num_threads=2) as solver:
                z = solver.selected_inv()
                self.assertTrue(z.has_canonical_format)
                self.assertEqual(z.nnz, 2 * solver.nnz - n)
                self.assertEqual((z - z.T).nnz, 0)
                c = z.tocoo()
                np.testing.assert_allclose(c.data, exact[c.row, c.col], rtol=0, atol=1e-12)
                self.assertLess(np.linalg.norm(solver.inv_diag() - np.diag(exact)), 1e-12)
                solver.refactor(sp.csc_matrix(-2.0 * a))
                zz = solver.selected_inv().tocoo()
                np.testing.assert_allclose(
                    zz.data, -0.5 * exact[zz.row, zz.col], rtol=0, atol=1e-12
                )
            with self.assertRaises(RuntimeError):
                solver.selected_inv()


if __name__ == "__main__":
    unittest.main()
