# Selected Inversion

After a real `LDL^T` factorization, Native HSL can extract entries of $A^{-1}$ in the caller's original unscaled order without computing the full dense inverse:

- `inv_diag()` returns the diagonal of $A^{-1}$.
- `selected_inv()` computes all entries on the numeric factor pattern, including fill, explicitly stored zeros, and both partners of each 2x2 pivot.

**An omitted entry is unknown, not zero.** Treating omitted positions as numerical zeros can produce incorrect covariances or matrix-vector products.

## Interfaces

| Interface | Diagonal | Selected entries |
|---|---|---|
| Rust | `solver.inv_diag()?` | `solver.selected_inv()?` returns a sorted lower `SymCscMatrix` |
| C | `native_hsl_inv_diag` | Two-call pattern: query `native_hsl_selected_inv` with zero capacity and null arrays to get entry count, allocate disjoint buffers, then call again ([example](../tests/selected_abi.c)) |
| Python | `solver.inv_diag()` | `solver.selected_inv()` returns lower CSC arrays `(col_ptr, row_idx, values)` |
| SciPy | `lu.inv_diag()` | `lu.selected_inv()` returns a CSC matrix with both triangles and explicit zeros |

All indices are zero-based. Re-query sizes and patterns after each refactor because numeric pivoting can change the factor pattern.

## Factor Upgrade and Precision Behavior

- Singular and statically perturbed (`static_reg > 0`) factors are rejected.
- If the active factor uses mixed FP32 precision or a pivot threshold below `0.01`, the first inverse request (including a C capacity query) computes a fresh FP64 factor at a threshold of at least `0.01`. Subsequent solves reuse this factor until the next ordinary factorization or refactor, which restores the caller's original options.
- By default (`max_ir_steps > 0`), both queries can refine up to eight isolated sensitive directions when the remaining principal submatrix is definite, validating each correction against separate columns. Set `max_ir_steps = 0` for the unrefined block recurrence.
- Ill-conditioned matrices can still have large forward errors in individual inverse entries. See [docs/ALPHA.md#accuracy-and-rank](ALPHA.md#accuracy-and-rank) for the recurrence, cancellation screen, and independent checks.

## Examples

- **Blocked identity verification (Rust):** [examples/selected_inverse.rs](../examples/selected_inverse.rs) verifies every returned entry against blocked identity solves and reports timings across grid sizes:
  ```sh
  cargo run --release --offline --example selected_inverse -- 2 5 16 32 48
  ```
- **Periodic-grid spatial covariance (Python):** [examples/grid_covariance.py](../examples/grid_covariance.py) constrains a periodic grid field to zero mean and checks every returned entry against an independent Fourier calculation before and after changing grid weights:
  ```sh
  NATIVE_HSL_LIB=target/release/libnative_hsl.so uv run --no-project python -S examples/grid_covariance.py --side 32 --threads 2
  ```
