# C ABI Reference

The public C header is [include/native_hsl.h](../include/native_hsl.h). All functions return `NATIVE_HSL_OK` (`0`) on success or a negative status code on failure. Call `native_hsl_last_error_message()` for thread-local UTF-8 diagnostics.

## Status Codes

| Constant | Value | Meaning |
|---|---:|---|
| `NATIVE_HSL_OK` | `0` | Success |
| `NATIVE_HSL_ERR_INVALID_ARGS` | `-1` | Null pointer, out-of-range dimensions/indices, unsorted CSC, or NaN/Inf input |
| `NATIVE_HSL_ERR_SINGULAR` | `-2` | Numerically singular matrix (zero pivot encountered) |
| `NATIVE_HSL_ERR_NUMERIC` | `-3` | Numeric or internal failure |
| `NATIVE_HSL_ERR_PATTERN_MISMATCH` | `-4` | Sparsity pattern does not match the analyzed pattern |
| `NATIVE_HSL_ERR_OOM` | `-5` | Memory allocation failure |
| `NATIVE_HSL_ERR_PANIC` | `-99` | Rust panic caught at FFI boundary |

## `NativeHslOptions` Defaults (56 bytes)

Initialize with `native_hsl_default_options(&opts)` before modifying fields.

| Field | Type | Default | Range / Values |
|---|---|---|---|
| `ordering` | `int32_t` | `0` (`AUTO`) | `0` AUTO, `1` AMD, `2` ND, `3` NATURAL, `4` AMF |
| `pivot_strategy` | `int32_t` | `0` (`APTP`) | `0` APTP, `1` BK, `2` ROOK |
| `scaling` | `int32_t` | `1` | `0` off, non-zero equilibration |
| `nemin` | `int32_t` | `32` | `>= 1` |
| `num_threads` | `int32_t` | `0` | `0` physical cores, or explicit count `1..1024` |
| `max_ir_steps` | `int32_t` | `2` | `>= 0` |
| `pivot_threshold` | `double` | `0.01` | `(0.0, 0.5]` |
| `small_pivot_tol` | `double` | `1e-15` | `>= 0.0` |
| `static_reg` | `double` | `0.0` | `>= 0.0` (`0.0` disables regularization) |
| `ir_tol` | `double` | `1e-12` | `>= 0.0` |

## Runtime Info and Semantics

- **SIMD level (`native_hsl_simd_level()`):** `0` Scalar, `1` AVX2, `2` AVX-512, `3` AArch64 NEON.
- **Statistics (`NativeHslStats`, 128 bytes):** `native_hsl_get_stats()` reports inertia counts, factor nonzeros, delayed pivots, elapsed times, and the backward error / refinement step count from the most recent successful nonempty solve (for a multi-RHS batch, the maximum across columns).
- **Concurrency:** Read-only solves on a factored handle may run concurrently; factorization, refactorization, destruction, and real inverse queries (`native_hsl_inv_diag`, `native_hsl_selected_inv`) take exclusive access to the handle.
- **Singularity:** The C interface reports zero pivots at factorization with `NATIVE_HSL_ERR_SINGULAR`.
- **Reverse-mode differentiation (`native_hsl_backward` / `native_hsl_z_backward`):** Computes `(grad_a_vals, grad_b)` for `A * x = b` reusing the cached `LDL^T` or `LDL^H` factorization with zero extra factorizations. Solves `A * w = grad_x` (real) or `A^H * w = grad_x` (complex, Euclidean / PyTorch Wirtinger convention `grad_z = dL/d(Re z) + i * dL/d(Im z)`). `grad_a_vals` and `grad_b` may individually be `NULL`; when `grad_a_vals` is `NULL`, `x` is not read and the matrix gradient is not computed. When `grad_a_vals` is non-`NULL`, `nnz` must equal `stats.nnz_a` and entries follow the analyzed lower-triangle CSC pattern (symmetric: diagonal `-w_i * conj(x_i)`, strict lower `-(w_i * conj(x_j) + w_j * conj(x_i))`; Hermitian: diagonal `Re(-w_i * conj(x_i))`, strict lower `-(w_i * conj(x_j) + conj(w_j) * x_i)`). `grad_b` may alias `grad_x` or `x`.
- **Complex symmetric / Hermitian API (`native_hsl_z_*`):** Uses a separate `NativeHslComplexHandle` created with `NATIVE_HSL_COMPLEX_SYMMETRIC` (`6`, `A = A^T`) or `NATIVE_HSL_COMPLEX_HERMITIAN` (`-4`, `A = A^H`, real diagonal required) and interleaved `{ double re; double im; }` buffers (`NativeHslComplex64`). A failed `native_hsl_z_factor_csc` clears any prior analysis and numeric state on the handle.
- **Complex selected inversion (`native_hsl_z_inv_diag`, `native_hsl_z_selected_inv`):** `native_hsl_z_inv_diag` writes `diag(A^-1)` in original variable order into `out[n]` (exact zero imaginary part for Hermitian handles). `native_hsl_z_selected_inv` returns the lower triangle of `A^-1` on the stored factor pattern (sorted 0-based lower CSC in original order) using the same two-step query protocol as `native_hsl_selected_inv`: pass `capacity = 0` and three `NULL` output pointers to retrieve `*nnz` without computing the inverse, then allocate `col_ptr[n + 1]`, `row_idx[*nnz]`, and `values[*nnz]`. Re-query `*nnz` after `native_hsl_z_refactor_values` because dynamic pivoting can change `nnz_l`.

## Complete C Example

```c
#include <stdio.h>
#include "native_hsl.h"

int main(void) {
    NativeHslOptions opts;
    native_hsl_default_options(&opts);

    NativeHslHandle *solver = NULL;
    if (native_hsl_create(&opts, &solver) != NATIVE_HSL_OK) {
        fprintf(stderr, "create failed: %s\n", native_hsl_last_error_message());
        return 1;
    }

    /* Lower-triangle 0-based CSC for [[2, 0, 1], [0, 2, 1], [1, 1, 0]] */
    const int64_t n = 3;
    const int64_t col_ptr[4] = {0, 2, 4, 4};
    const int64_t row_idx[4] = {0, 2, 1, 2};
    const double values[4]   = {2.0, 1.0, 2.0, 1.0};
    const double rhs[3]      = {3.0, 3.0, 2.0};
    double sol[3]            = {0.0, 0.0, 0.0};

    if (native_hsl_analyze_csc(solver, n, col_ptr, row_idx) != NATIVE_HSL_OK ||
        native_hsl_factor_csc(solver, n, col_ptr, row_idx, values) != NATIVE_HSL_OK ||
        native_hsl_solve(solver, n, rhs, sol) != NATIVE_HSL_OK) {
        fprintf(stderr, "solve failed: %s\n", native_hsl_last_error_message());
        native_hsl_destroy(solver);
        return 2;
    }

    NativeHslStats st;
    native_hsl_get_stats(solver, &st);
    printf("version=%s simd=%d x=[%.6f, %.6f, %.6f] inertia=(%lld,%lld,%lld) berr=%.3e\n",
           native_hsl_version_string(), native_hsl_simd_level(),
           sol[0], sol[1], sol[2],
           (long long)st.inertia_pos, (long long)st.inertia_neg, (long long)st.inertia_zero,
           st.backward_error);

    native_hsl_destroy(solver);
    return 0;
}
```

Compile and link from the repository root after `cargo build --release --offline`:

```sh
# Linux
cc -O3 -Iinclude example.c -Ltarget/release -lnative_hsl -Wl,-rpath,'$ORIGIN/target/release' -o example

# macOS
cc -O3 -Iinclude example.c -Ltarget/release -lnative_hsl -Wl,-rpath,@executable_path/target/release -o example

# Windows (MSVC Developer Prompt)
cl /O2 /Iinclude example.c target\release\native_hsl.dll.lib /Fe:example.exe
```

Additional C/C++ integrations live in [adapters/](../adapters/): C++20 RAII (`native_hsl.hpp`), Eigen3 (`eigen_native_hsl.hpp`), CMake (`CMakeLists.txt`), PETSc (`petsc_native_hsl.c`), IPOPT C++ (`ipopt_native_hsl.cpp`), and CasADi (`casadi_native_hsl_plugin.cpp`).
