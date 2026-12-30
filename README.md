# Native HSL

Native HSL computes sparse `LDL^T` factorizations of symmetric indefinite matrices in pure Rust with no external dependencies. Its drop-in CoinHSL library lets IPOPT and CasADi use the solver through the `MA27` or `MA57` interface.

[IPOPT and CasADi](#ipopt-and-casadi) · [Rust](#rust) · [C](#c) · [Python](#python) · [Julia](#julia) · [Benchmarks](#benchmarks) · [PolyForm Noncommercial 1.0.0](LICENSE)

## Local 2.0.0-alpha.1

The initial alpha's [two-thread SuiteSparse comparison](docs/ALPHA.md#paired-measurements) against 1.0.1 shows a 1.22x geometric mean speedup for analysis, factorization and one solve on a Ryzen 7 9800X3D. Total time falls on 23 of 24 matrices. Factorization alone is faster on 14 and slower on 10. On one thread, repeated refactorization and solves average a 1.70x speedup over nine KKT sequences of order 384, 1,536 and 6,144.

Automatic ordering uses the first numerical values to pair strongly coupled zero-diagonal rows when analysis has only the sparsity pattern. This applies to Rust, the C handle and its Python, SciPy, Julia and MadNLP adapters, and to MA27 and MA57 callers including IPOPT and CasADi. Explicit orderings stay fixed.

[Selected inversion](#selected-inversion) is available in Rust, C, Python and SciPy. The experimental [complex symmetric and Hermitian solver](src/complex/) is Rust-only. Its FP64 numeric kernels are unblocked and single-threaded. The real solver also includes AArch64 NEON kernels.

## Quickstart

With stable Rust installed, run the bundled [KKT example](benches/sample_kkt_6x6.mtx) from the repository root.

```sh
cargo run --release --offline --bin native-hsl-bench -- benches/sample_kkt_6x6.mtx --threads 1 --repeats 1 --json
```

Check `inertia` in the JSON output. The matrix has four positive and two negative eigenvalues, with no zero eigenvalues. Substitute your own symmetric Matrix Market file to try another system.

## Performance of the 1.0.x releases

Native HSL used eight threads. Each ratio is the geometric mean of baseline time divided by Native HSL time on paired cases. Above 1 favors Native HSL.

| Workload | CPU | Baseline | Pairs | Total time | Native HSL wins |
|---|---|---|---:|---:|---:|
| IPOPT 3.14, 42 NLPs | Ryzen | MUMPS 5.8.2, 1 thread | 42 | [1.93x](CHANGELOG.md#101---2026-12-27) | 42 |
| IPOPT 3.14, 42 NLPs | Ryzen | CoinHSL MA27, 1 thread | 42 | [1.09x](CHANGELOG.md#101---2026-12-27) | 19 |
| SuiteSparse, 24 matrices | Ryzen | MKL PARDISO, 8 threads | 18 | [1.62x](benches/results_suitesparse_v20.csv) | 13 |
| SuiteSparse, 24 matrices | Xeon | [MKL PARDISO](benches/intel_xeon_8581c/hsl_mkl_24_intel.csv), 8 threads | 17 | [1.78x](benches/intel_xeon_8581c/hsl_native_24_intel.csv) | 13 |
| SuiteSparse, 156 matrices | Ryzen | MKL PARDISO, 8 threads | 124 | [1.58x](benches/results_150_v20.csv) | 102 |

IPOPT wall time covers the whole optimization. Native HSL 1.0.1 used the MA57 interface and converged on all 42 problems. Against CoinHSL MA27, the largest average wall-time gain was on COPS physics problems (1.39x).

SuiteSparse time covers analysis, factorization and one solve. On the 24-matrix set, factorization alone measured 0.93x on the AMD Ryzen 7 9800X3D and 1.00x on the Intel Xeon Platinum 8581C. Analysis and triangular solves account for the overall gains.

[Benchmark scripts](benches/README.md) · [Numerical limits](#numerical-limits) · [Changelog](CHANGELOG.md) · [Provenance](THIRD_PARTY_NOTICES.md)

Authorship: the solver, tests, scripts and documentation were written by AI coding agents.

## IPOPT and CasADi

Build the shared library from the repository root.

```sh
cargo build --release --offline --manifest-path crates/native-hsl-coinhsl/Cargo.toml
```

For an IPOPT build with runtime HSL loading, set `hsllib` to the absolute path of the library in `crates/native-hsl-coinhsl/target/release/`. Use `libnative_hsl_coinhsl.so` on Linux, `native_hsl_coinhsl.dll` on Windows or `libnative_hsl_coinhsl.dylib` on macOS. Set `NATIVE_HSL_THREADS` to control the worker count.

In CasADi, pass the options when creating the solver for your existing `nlp`. Enable MA57 scaling for ill-scaled problems such as AC optimal power flow.

```python
import casadi as ca

opts = {
    "ipopt.hsllib": "/absolute/path/to/libnative_hsl_coinhsl.so",
    "ipopt.linear_solver": "ma57",
    "ipopt.ma57_automatic_scaling": "yes",
}
solver = ca.nlpsol("solver", "ipopt", nlp, opts)
```

For MA27, select `"ma27"` and omit the MA57 scaling option. With Ipopt.jl, set the same options directly on the problem.

```julia
using Ipopt

Ipopt.AddIpoptStrOption(prob, "hsllib", "/absolute/path/to/libnative_hsl_coinhsl.so")
Ipopt.AddIpoptStrOption(prob, "linear_solver", "ma57")
Ipopt.AddIpoptStrOption(prob, "ma57_automatic_scaling", "yes")
```

The [IPOPT C++ adapter](adapters/ipopt_native_hsl.cpp) and [CasADi plugin](adapters/casadi_native_hsl_plugin.cpp) build against their respective headers.

## Selected inversion

After a real factorization, `inv_diag()` returns the inverse diagonal in original order. `selected_inv()` computes all entries on the factor pattern, including fill, stored zeros and both partners of each 2x2 pivot. **An omitted entry is unknown.** Treating it as a numerical zero can give a wrong covariance or matrix-vector product.

| Interface | Diagonal | Selected entries |
|---|---|---|
| Rust | `solver.inv_diag()?` | `solver.selected_inv()?` returns sorted lower `SymCscMatrix` |
| C | `native_hsl_inv_diag` | Query `native_hsl_selected_inv` with zero capacity and null arrays, allocate, then call again. [Example](tests/selected_abi.c) |
| Python | `solver.inv_diag()` | `solver.selected_inv()` returns lower CSC arrays `(col_ptr, row_idx, values)` |
| SciPy | `lu.inv_diag()` | `lu.selected_inv()` returns a CSC matrix with both triangles and explicit zeros |

All indices are zero-based. Query again after each refactor because the numeric pattern can change. Each call computes the requested subset using the current factors. The first inverse request, including a C size query, replaces mixed-precision factors or factors built below a pivot threshold of 0.01 with FP64 factors at a threshold of at least 0.01. Later solves use the replacement. The next refactor uses the caller's original options. Singular or statically perturbed factors are rejected. The [selected inversion example](examples/selected_inverse.rs) checks every returned value against blocked identity solves.

The [spatial covariance example](examples/grid_covariance.py) constrains a field on a periodic grid to have zero mean. It compares all returned entries to an independent Fourier calculation before and after a change to the grid weights. With `NATIVE_HSL_LIB` pointing to the release library, run `uv run --no-project python -S examples/grid_covariance.py --side 32 --threads 2`. It only needs standard Python and the shared library.

By default both queries can refine a small set of sensitive directions if the remaining principal submatrix is definite. A positive `max_ir_steps` allows up to eight corrections per sampled inverse column. Separate columns check the predicted improvement. Set `max_ir_steps = 0` for the unrefined block recurrence. Ill-conditioned matrices can still have large forward errors. See the [accuracy checks and limits](docs/ALPHA.md#accuracy-and-rank).

## How it works

$$P \, (D_s A D_s) \, P^T = L \, D \, L^T$$

The solver scales the symmetric matrix $A$ with a positive diagonal $D_s$ and combines fill reduction and pivoting in the permutation $P$. The unit lower triangular factor $L$ and the 1x1 and 2x2 blocks of $D$ support both indefinite and positive definite systems. The signs of the eigenvalues of those blocks give the inertia.

When only the values change, `refactor_values` reuses the symbolic analysis. The solver checks cached scaling and pivot choices against the new values. Narrow problems such as optimal control chains can use a compact factorization.

<details>
<summary>Architecture diagram and module map</summary>

```mermaid
flowchart TD
    A["Lower triangle in CSC"] --> B["Scaling and ordering"]
    B --> C["Symbolic analysis"]
    C --> D["Multifrontal factorization"]
    C --> E["Compact factorization for narrow fronts"]
    D --> F["Triangular and block diagonal solves"]
    E --> F
    F --> G["Iterative refinement"]
```

| Module | Role |
|---|---|
| [Matrix](src/matrix.rs) | CSC and triplet input, Matrix Market reader, symmetric scaling |
| [Ordering](src/ordering/) | Approximate minimum degree, approximate minimum fill and nested dissection |
| [Symbolic](src/symbolic/) | Elimination tree, column counts, supernodes and assembly maps |
| [Kernels](src/kernel/) | Pivot selection and Schur updates with AVX-512, AVX2, AArch64 NEON or scalar kernels |
| [Numeric](src/numeric/) | Factorization, delayed pivots, batched solves and refinement |
| [Selected inversion](src/numeric/selected.rs) | Reverse numeric tree traversal for real inverse subsets |
| [Complex](src/complex/) | Experimental unblocked FP64 symmetric `LDL^T` and Hermitian `LDL^H` factors and solves |
| [Parallel](src/parallel/) | Assembly tree scheduling and parallel updates within a front |
| [C ABI](src/ffi/) | Solver handles, error reporting and statistics |
| [CoinHSL](crates/native-hsl-coinhsl/) | Fortran entry points for MA27 and MA57 |

</details>

## Build and test

Use current stable Rust. This build was tested with Rust 1.100.0. The [core crate](Cargo.toml) uses the standard library. The [CoinHSL crate](crates/native-hsl-coinhsl/Cargo.toml) depends only on the local core crate.

```sh
cargo build --release --offline
cargo test --release --offline
cargo test --release --offline --manifest-path crates/native-hsl-coinhsl/Cargo.toml
```

The root build puts the Rust library, C shared library and `native-hsl-bench` in `target/release/`. The CLI accepts `--threads`, `--ordering`, `--pivot`, `--threshold`, `--repeats` and `--precision`.

## Language bindings

### Rust

```rust
use native_hsl::{NativeHslSolver, SolverOptions, SymCscMatrix};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Indefinite 3x3 KKT saddle-point matrix:
    //   [ 2  0  1 ]
    //   [ 0  2  1 ]
    //   [ 1  1  0 ]
    let rows = [0, 2, 1, 2];
    let cols = [0, 0, 1, 1];
    let vals = [2.0, 1.0, 2.0, 1.0];
    let mat = SymCscMatrix::from_triplets(3, &rows, &cols, &vals)?;

    let mut solver = NativeHslSolver::new(SolverOptions::default());
    solver.analyze(&mat)?;
    let stats = solver.factor(&mat)?;
    println!("inertia = {:?}, nnz(L) = {}", stats.inertia, stats.nnz_l);

    let x = solver.solve(&[3.0, 3.0, 2.0])?;
    println!("x = {:?}", x); // [1.0, 1.0, 1.0]

    let diag = solver.inv_diag()?;
    assert!((diag[2] + 1.0).abs() < 1e-14);

    // Reuse the pattern after checking the new values.
    let new_vals = [4.0, 1.0, 4.0, 1.0];
    solver.refactor_values(&new_vals)?;
    let x2 = solver.solve(&[5.0, 5.0, 2.0])?;
    println!("x2 = {:?}", x2);
    Ok(())
}
```

### C

The [C header](include/native_hsl.h) defines the solver handles and status codes. For a negative status, call `native_hsl_last_error_message()` for thread-local diagnostics.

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

Compile the example from the repository root.

```bash
# Linux
cc -O3 -Iinclude example.c -Ltarget/release -lnative_hsl -Wl,-rpath,'$ORIGIN/target/release' -o example

# macOS
cc -O3 -Iinclude example.c -Ltarget/release -lnative_hsl -Wl,-rpath,@executable_path/target/release -o example

# Windows (MSVC Developer Prompt)
cl /O2 /Iinclude example.c target\release\native_hsl.dll.lib /Fe:example.exe
```

C++20 RAII (`adapters/native_hsl.hpp`), Eigen3 (`adapters/eigen_native_hsl.hpp`, `Eigen::NativeHslLDLT`), CMake (`adapters/CMakeLists.txt`), and PETSc (`adapters/petsc_native_hsl.c`) adapters are included in `adapters/`.

### Python

`python/native_hsl.py` uses `ctypes`. `python/scipy_compat.py` provides SciPy-compatible helpers (`spldlt`, `spsolve_sym`, `factorized_sym`, `SuperLDLT`). Set `NATIVE_HSL_LIB` if the shared library is outside `target/release/`.

```python
import numpy as np
import scipy.sparse as sp
from python.scipy_compat import spldlt, spsolve_sym

A = sp.csc_matrix(
    ([2.0, 1.0, 2.0, 1.0, 1.0, 1.0], ([0, 2, 1, 2, 0, 1], [0, 0, 1, 1, 2, 2])),
    shape=(3, 3),
)
b = np.array([3.0, 3.0, 2.0])

with spldlt(A) as lu:
    x = lu.solve(b)
    print("inverse diagonal =", lu.inv_diag())
    print("x =", x, "inertia =", lu.inertia, "berr =", lu.stats["backward_error"])

# One-shot solve
x2 = spsolve_sym(A, b)
```

### Julia

The [Julia adapter](adapters/NativeHSL.jl) extends `LinearAlgebra.ldlt` for sparse symmetric input.

```julia
include("adapters/NativeHSL.jl")
using .NativeHSL, LinearAlgebra, SparseArrays

A = sparse([1, 3, 2, 3], [1, 1, 2, 2], [2.0, 1.0, 2.0, 1.0], 3, 3)
b = [3.0, 3.0, 2.0]

F = ldlt(Symmetric(A, :L); num_threads = 0)
x = F \ b
println("x = ", x, ", inertia = ", inertia(F), ", berr = ", stats(F).backward_error)
close(F)
```

The [MadNLP plugin](adapters/MadNLPNativeHSL.jl) refactors directly from `csc.nzval`.

```julia
include("adapters/MadNLPNativeHSL.jl")
using MadNLP, .MadNLPNativeHSL

# Pass NativeHslSolver directly to a MadNLP model
# result = MadNLP.madnlp(model; linear_solver = MadNLPNativeHSL.NativeHslSolver)
```

The [Julia integration tests](tests/adapters.jl) run in a project containing MadNLP and ExaModels. Point `NATIVE_HSL_LIB` at the absolute path of the new shared library, then run `julia --project=path/to/project --threads=1 tests/adapters.jl`. The tests cover repeated numeric factorizations with 32-bit and 64-bit sparse indices, matrix right-hand sides, inertia conventions and a nonlinear problem with a known solution.

## Benchmarks

The tables below describe the historical releases. See the [paired alpha measurements](docs/ALPHA.md) for the current working tree.

### IPOPT 3.14 and CasADi

The [1.0.1 release results](CHANGELOG.md#101---2026-12-27) cover 42 nonlinear programs on Ryzen in one session. All three Native HSL configurations returned `Solve_Succeeded` on 41 problems and `Solved_To_Acceptable_Level` on `ext_arki_0016`. The run recorded no objective mismatches. The repository includes aggregate results only for this run.

Each cell gives **wall time / linear solver time** as geometric mean ratios. Both baselines used one thread.

| Native HSL interface | MUMPS 5.8.2 | CoinHSL MA27 |
|---|---:|---:|
| MA57, 8 threads | 1.93x / 2.86x | 1.09x / 1.02x |
| MA57, 1 thread | 1.62x / 2.18x | 0.92x / 0.78x |
| MA27, 1 thread | 1.64x / 2.21x | 0.93x / 0.79x |

With eight threads, MA57 spent less time in the linear solver on 41 of 42 problems against MUMPS and 20 of 42 against CoinHSL MA27.

<details>
<summary>MA57 with eight threads by problem family</summary>

| Family | MUMPS, wall / linear | CoinHSL MA27, wall / linear |
|---|---:|---:|
| COPS control | 2.25x / 2.73x | 1.13x / 1.13x |
| COPS physics | 2.48x / 3.58x | 1.39x / 1.61x |
| Industrial | 1.91x / 2.64x | 1.15x / 1.12x |
| External CUTEst, MINLPLib and ARKI | 1.39x / 2.62x | 0.83x / 0.59x |

</details>

### SuiteSparse, 24 matrices

The [Ryzen run](benches/results_suitesparse_v20.csv) used Native HSL 1.0.0. At eight threads all 24 solutions reached a normwise backward error of at most `1e-12` (GOLD) and matched the reference inertia. On [Xeon](benches/intel_xeon_8581c/hsl_native_24_intel.csv), 23 reached GOLD and `sparsine` exceeded the 45-second limit. The Xeon Native HSL rows report inertia counts but mark the reference comparison as unavailable.

The 24-matrix tables use rows marked `PASS` for both solvers. This requires backward error at most `1e-10` and matching inertia where checked. Wins count lower total time. Ratios use the recorded milliseconds for each phase.

| CPU | MKL PARDISO mode | Threads each | Wins / pairs | Total | Analysis | Factor | Solve |
|---|---|---:|---:|---:|---:|---:|---:|
| Ryzen | [Default](benches/results_suitesparse_v20.csv) | 8 | 13/18 | 1.62x | 1.68x | 0.93x | 3.26x |
| Ryzen | [KKT scaling](benches/results_mkl_pardiso_24_kkt.csv) | 8 | 19/21 | 2.40x | 2.41x | 1.22x | 3.12x |
| Ryzen | Default | 1 | 16/17 | 2.36x | 3.03x | 1.43x | 3.74x |
| Xeon | [Default](benches/intel_xeon_8581c/hsl_mkl_24_intel.csv) | 8 | 13/17 | 1.78x | 2.09x | 1.00x | 2.61x |
| Xeon | [KKT scaling](benches/intel_xeon_8581c/hsl_mkl_24_kkt_intel.csv) | 8 | 17/20 | 2.33x | 2.57x | 1.30x | 2.62x |
| Xeon | Default | 1 | 14/17 | 2.65x | 3.71x | 1.55x | 3.45x |

The [PARDISO harness](benches/mkl_pardiso_baseline.py) uses `mtype=-2` and parallel nested dissection (`iparm[1]=3`). KKT mode switches scaling and matching (`iparm[10]` and `iparm[12]`) from 0 to 1. The Ryzen measurements suggest MKL used AVX2 while Native HSL used AVX-512. The [Xeon MKL log](benches/intel_xeon_8581c/mkl_verbose.txt) confirms AVX-512 for DGEMM.

On Ryzen, seven pairs with at least 50,000 rows averaged 1.15x total and 1.11x factor against default MKL at eight threads. Excluding `sparsine` brings those ratios to 1.03x and 0.97x.

<details>
<summary>Other Ryzen baselines and thread scaling</summary>

| Baseline | Native HSL threads | Wins / pairs | Total | Analysis | Factor | Solve |
|---|---:|---:|---:|---:|---:|---:|
| CoinHSL MA27, 1 thread | 8 | 16/18 | 3.32x | 0.89x | 7.34x | 1.88x |
| CoinHSL MA27, 1 thread | 1 | 14/18 | 2.24x | 0.73x | 3.77x | 1.53x |
| MUMPS, 1 thread | 8 | 16/16 | 3.20x | 0.83x | 5.26x | 3.92x |
| MUMPS, 1 thread | 1 | 11/15 | 1.82x | 0.67x | 2.44x | 3.29x |
| faer, 8 threads | 8 | 11/11 | 11.74x | 0.61x | 46.17x | 2.37x |
| faer, 1 thread | 8 | 7/11 | 1.17x | 0.63x | 2.58x | 2.08x |
| cuDSS, RTX 3070 | 8 | 19/19 | 5.33x | 6.46x | 2.17x | 3.80x |
| SciPy SuperLU, 1 thread | 8 | 21/21 | 11.71x | combined | combined | 5.09x |
| Native HSL, 1 thread | 8 | 21/23 | 1.57x | 1.32x | 2.02x | 1.29x |

The [Julia harness](benches/julia_baselines.jl) times host-to-device transfer separately from cuDSS. SuperLU combines analysis and factorization. The [faer benchmark](benches/faer_bench/) forces supernodal factorization.

</details>

<details>
<summary>Ryzen timings by matrix in milliseconds</summary>

| Matrix | Rows | 1 thread | 8 threads | Factor, 8 | Solve, 8 | Backward error, 8 |
|---|---:|---:|---:|---:|---:|---:|
| `1138_bus` | 1,138 | 0.67 | 0.64 | 0.17 | 0.04 | `6.041e-17` |
| `Chem97ZtZ` | 2,541 | 0.91 | 0.87 | 0.27 | 0.06 | `1.311e-16` |
| `t2dal_a` | 4,257 | 3.16 | 2.72 | 0.68 | 0.18 | `7.476e-17` |
| `bcsstk17` | 10,974 | 18.40 | 13.12 | 3.92 | 0.55 | `1.095e-16` |
| `ncvxqp1` | 12,111 | 131.86 | 71.22 | 38.07 | 1.22 | `5.835e-17` |
| `tuma2` | 12,992 | 9.01 | 5.79 | 2.46 | 0.27 | `6.850e-15` |
| `cvxqp3` | 17,500 | 162.33 | 79.97 | 32.87 | 2.53 | `1.559e-16` |
| `bodyy6` | 19,366 | 14.26 | 10.06 | 2.35 | 0.43 | `9.894e-17` |
| `tuma1` | 22,967 | 16.95 | 11.36 | 5.47 | 0.50 | `2.139e-14` |
| `brainpc2` | 27,607 | 12.72 | 13.60 | 6.87 | 0.78 | `3.786e-15` |
| `bratu3d` | 27,792 | 353.60 | 146.65 | 83.67 | 6.61 | `1.328e-16` |
| `aug3dcqp` | 35,543 | 23.56 | 17.92 | 7.34 | 0.72 | `1.190e-16` |
| `mario001` | 38,434 | 21.64 | 16.33 | 3.55 | 0.80 | `4.011e-15` |
| `c-59` | 41,282 | 96.48 | 150.95 | 30.21 | 2.35 | `2.451e-15` |
| `stokes128` | 49,666 | 47.14 | 29.32 | 11.00 | 1.32 | `7.761e-15` |
| `sparsine` | 50,000 | timeout | 4,960.49 | 4,358.83 | 113.76 | `1.181e-16` |
| `c-64` | 51,035 | 157.77 | 74.42 | 11.83 | 1.29 | `1.715e-14` |
| `dawson5` | 51,537 | 285.87 | 103.06 | 12.27 | 1.69 | `1.040e-13` |
| `ncvxqp3` | 75,000 | 925.53 | 406.71 | 201.09 | 16.00 | `1.432e-16` |
| `c-71` | 76,638 | 867.36 | 376.77 | 126.56 | 7.10 | `4.341e-16` |
| `cont-201` | 80,595 | 102.99 | 47.85 | 15.53 | 2.49 | `5.459e-15` |
| `boyd1` | 93,279 | 55.97 | 46.52 | 11.23 | 3.77 | `2.704e-17` |
| `filter3D` | 106,437 | 1,301.59 | 457.60 | 41.58 | 9.83 | `2.765e-16` |
| `G2_circuit` | 150,102 | 170.86 | 104.50 | 33.40 | 6.93 | `4.885e-16` |

</details>

### SuiteSparse, 156 matrices

The [extended Ryzen run](benches/results_150_v20.csv) compares backward error only for MKL. Native HSL reached GOLD on 155 matrices without a timeout. MKL passed 125, including `GHS_indef/laser`, where Native HSL recorded backward error `1.0`. Excluding that row leaves 124 common passes. The [1.0.0 summary](CHANGELOG.md#100---2026-12-26) uses all 125 MKL passes and reports 1.57x total and 0.76x factor.

| Default MKL, 8 threads each | Wins / pairs | Total | Analysis | Factor | Solve |
|---|---:|---:|---:|---:|---:|
| All common passes | 102/124 | 1.58x | 1.81x | 0.77x | 3.20x |
| At least 50,000 rows | 14/20 | 1.28x | 1.03x | 1.16x | 2.78x |

Of the 155 GOLD solutions, 116 matched MA27 inertia, 24 differed and 15 had no comparison because MA27 timed out. The [benchmark notes](benches/README.md) identify the `v11_*` columns as the 1.0.0 measurements.

### Repeated factorization

The [synthetic loop](benches/bench_ipm_50iter.py) runs one analysis and 50 cycles of refactorization and solve with refinement disabled. Only diagonal entries change. The IPOPT results above measure actual barrier updates.

In [1.0.1](CHANGELOG.md#101---2026-12-27), scaled Native HSL passed all ten matrices. On the six also verified for MKL, the ratios were 1.45x total, 1.43x factor and 1.07x solve at eight threads each.

The [1.0.0 CSV](benches/results_ipm_50iter_v20.csv) records nine scaled passes and eight unscaled passes. The following ratios use that earlier run.

| Native HSL, 8 threads | Baseline | Wins / pairs | Total | Per iteration | Factor | Solve |
|---|---|---:|---:|---:|---:|---:|
| Scaled | MKL, 8 threads | 6/6 | 1.78x | 1.82x | 1.62x | 2.67x |
| Unscaled | MKL, 8 threads | 4/5 | 1.62x | 1.68x | 1.48x | 2.37x |
| Scaled | MA27, 1 thread | 8/8 | 9.89x | 10.71x | 11.77x | 2.48x |
| Unscaled | MA27, 1 thread | 7/7 | 10.45x | 11.50x | 12.93x | 2.29x |

<details>
<summary>1.0.0 mean iteration time in milliseconds, including failed checks</summary>

| Matrix | Scaled | Unscaled | MKL | MA27 |
|---|---:|---:|---:|---:|
| `bcsstk17` | 2.74 | 2.56 | 6.40 | 23.12 |
| `tuma1` | 3.87 | 3.16 | 5.35 | 21.20 |
| `aug3dcqp` | 4.70 | factor_error | 11.48 | 37.58 |
| `mario001` | 2.29 | 1.99 | 3.23 (fail) | 7.94 |
| `stokes128` | 9.89 | 22.39 | 13.50 | 158.55 |
| `dawson5` | 10.54 | 6.98 | 18.53 | 151.07 |
| `c-59` | 29.68 | 25.01 | 33.45 (fail) | 351.44 |
| `c-71` | 133.25 | 122.72 | 140.74 (fail) | timeout |
| `boyd1` | 15.94 (fail) | factor_error | 8.72 (fail) | timeout |
| `filter3D` | 41.47 | 40.39 | 80.80 | 2,060.54 |

</details>

### Mixed precision

With `--precision fp32`, Native HSL factors in FP32 and refines with FP64 FGMRES, with fallback to FP64. All [seven test matrices](benches/results_fp32_v2.csv) reached GOLD and matched the reference inertia.

| Baseline | Total wins | Total | Factor | Solve |
|---|---:|---:|---:|---:|
| Native HSL FP64, 8 threads | 6/7 | 1.30x | 1.62x | 0.40x |
| MKL PARDISO, 8 threads | 4/7 | 1.37x | 2.41x | 0.90x |
| cuDSS | 7/7 | 2.49x | 3.29x | 0.36x |

<details>
<summary>FP32 timings and refinement by matrix</summary>

| Matrix | Factor (ms) | Total (ms) | Refinement steps | Backward error |
|---|---:|---:|---:|---:|
| `sparsine` | 2,625.27 | 3,440.71 | 10 | `5.835e-13` |
| `c-71` | 78.85 | 303.47 | 1 | `5.226e-14` |
| `filter3D` | 40.68 | 471.30 | 2 | `1.583e-13` |
| `dawson5` | 13.01 | 107.89 | 3 | `1.098e-14` |
| `Si5H12` | 262.31 | 459.59 | 2 | `2.118e-15` |
| `Lin` | 521.83 | 1,135.11 | 2 | `8.872e-14` |
| `2cubes_sphere` | 155.24 | 512.37 | 1 | `2.490e-14` |

</details>

## Numerical limits

- **Inertia.** Use default FP64 with `static_reg = 0` when the optimizer relies on inertia. Near zero, rounding and pivot tolerances can change the sign or rank reported for a pivot. The [1.0.0 tests](CHANGELOG.md#100---2026-12-26) found three FP32 inertia mismatches in 17 indefinite cases after fallback, even with small backward errors.
- **Singular systems.** With regularization off, the Rust solver and CLI return `SingularMatrix` if a factor has zero pivots and the solution's backward error exceeds `1e-6`. The alpha solves the consistent `laser` benchmark RHS, while inversion still rejects it. The C ABI and Python report zero pivots at factorization. The extended CSV records zero pivots on 31 matrices, so the 155 GOLD count applies to the Rust benchmark.
- **Accuracy.** Backward error measures how closely the computed solution satisfies the equations. Ill-conditioned systems can have small backward error and large solution error.

## C ABI reference

### Status Codes (`include/native_hsl.h`)

| Constant | Value | Meaning |
|---|---:|---|
| `NATIVE_HSL_OK` | `0` | Success |
| `NATIVE_HSL_ERR_INVALID_ARGS` | `-1` | Null pointer, out-of-range dimensions/indices, unsorted CSC, or NaN/Inf input |
| `NATIVE_HSL_ERR_SINGULAR` | `-2` | Numerically singular matrix (zero pivot encountered) |
| `NATIVE_HSL_ERR_NUMERIC` | `-3` | Numeric or internal failure |
| `NATIVE_HSL_ERR_PATTERN_MISMATCH` | `-4` | Sparsity pattern does not match the analyzed pattern |
| `NATIVE_HSL_ERR_OOM` | `-5` | Memory allocation failure |
| `NATIVE_HSL_ERR_PANIC` | `-99` | Rust panic caught at FFI boundary |

### `NativeHslOptions` Defaults (56 bytes)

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

## License and provenance

Native HSL is available under [PolyForm Noncommercial 1.0.0](LICENSE). Contact Hugo Polloli for commercial licensing.

Native HSL is an independent Rust implementation based on [published algorithms](THIRD_PARTY_NOTICES.md). It has no affiliation with STFC or the Harwell Subroutine Library and includes no HSL code or binaries.
