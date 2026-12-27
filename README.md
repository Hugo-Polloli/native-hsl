# native-hsl 1.0.1

`native-hsl` is a multi-threaded multifrontal direct solver for sparse symmetric indefinite (and positive definite) linear systems, written in Rust with no external crate dependencies. It computes an `LDL^T` factorization with 1x1/2x2 pivoting and exposes a Rust API, a C ABI and a CoinHSL `MA27`/`MA57` compatible library.

License: **PolyForm Noncommercial License 1.0.0** (source-available, noncommercial; not OSI open-source; commercial use requires a separate license). `native-hsl` is an independent project and is not affiliated with, endorsed by, or derived from STFC or the Harwell Subroutine Library (HSL).

Authorship: the solver, tests, scripts and documentation were written by AI coding agents under Hugo Polloli's direction. No code was written by hand, and there is no independent external reproduction yet.

## Results against Intel MKL PARDISO

`native-hsl` 8 threads against MKL PARDISO 8 threads, FP64. Ratios are geometric means of MKL time / `native-hsl` time over the matrices MKL passes, so values above `1.00x` mean `native-hsl` is faster. Total time is symbolic analysis + numeric factorization + triangular solve.

| Corpus and MKL mode | Matrices | Total time | Numeric factorization |
|---|---:|---:|---:|
| 24-matrix flagship, MKL default | 18 | **1.62x** | **0.93x** |
| Same, `n >= 50,000` | 7 | 1.15x | 1.11x |
| Same, `n >= 50,000` without `sparsine` | 6 | 1.03x | 0.97x |
| 156-matrix corpus, MKL default | 125 | **1.57x** | **0.76x** |
| Same, indefinite | 83 | 1.51x | 0.64x |
| Same, SPD | 42 | 1.70x | 1.08x |
| Same, `n >= 50,000` | 20 | 1.28x | 1.16x |
| 24-matrix flagship, MKL KKT-scaled | 21 | 2.40x | 1.22x |
| Synthetic repeated-refactorization loop, MKL default | 10 | 1.43x | 1.29x |

### Intel Xeon Platinum 8581C (Unthrottled Intel oneMKL 2026.3 AVX-512)

To address MKL's AVX2 dispatch on AMD CPUs, the 24-matrix flagship was also run on an Intel Xeon Platinum 8581C (`c4-standard-16`, 5th Gen Emerald Rapids, 8C/16T, 60 GB RAM, Ubuntu 24.04) where `MKL_VERBOSE=1` confirms Intel AVX-512 + AMX (`2048^3` DGEMM `110.2 GFLOP/s` 1T / `787.4 GFLOP/s` 8T). Raw CSVs and `MKL_VERBOSE` output are in `benches/intel_xeon_8581c/`.

| Comparison (24-matrix flagship, 45s cap) | `native-hsl` PASS | MKL PASS | Common | Total time | Numeric factorization | Solve |
|---|---:|---:|---:|---:|---:|---:|
| `native-hsl 8T` vs MKL 8T default (`mtype=-2`) | 23/24 | 17/24 | 17 | **1.78x** | **1.00x** | 2.61x |
| `native-hsl 8T` vs MKL 8T KKT-scaled (`iparm[10]=1,12=1`) | 23/24 | 20/24 | 20 | **2.33x** | **1.30x** | 2.62x |
| `native-hsl 1T` vs MKL 1T default (`mtype=-2`) | 23/24 | 17/24 | 17 | **2.66x** | **1.55x** | 3.45x |

On the 2.30 GHz Xeon, `native-hsl` had 0 accuracy or inertia failures (`sparsine` timed out at the 45s cap); MKL default had 4 backward-error failures, 2 inertia mismatches, and 1 timeout.

Main caveats:

1. On the AMD host against MKL default, numeric factorization is slower overall (`0.93x` flagship, `0.76x` on the 156 corpus), with total-time gains coming from symbolic analysis and triangular solve. On the Intel Xeon Platinum 8581C flagship run above, 8T factorization is at parity (`1.00x` default, `1.30x` KKT-scaled).
2. The full 156-matrix corpus was run on AMD Ryzen 7 9800X3D, where MKL's `dgemm` measures about 79 GFLOP/s on 1T and 460-520 GFLOP/s on 8T (AVX2 code path) while `native-hsl` uses AVX-512. The 24-matrix Intel Xeon 8581C run above verifies unthrottled Intel AVX-512 MKL (`787.4 GFLOP/s` 8T DGEMM); the full 156-matrix corpus has not yet been re-run on Intel.
3. The flagship `n >= 50,000` result depends on one matrix, `sparsine`: `1.15x` total / `1.11x` factor with it, `1.03x` / `0.97x` without it, and a median total ratio of `1.00x` over the 7 matrices. The 156 corpus is a broader sample at that size (`1.28x` / `1.16x` over 20 matrices).
4. The synthetic loop changes only the matrix diagonal between iterations, by about 0.05% to 0.2%. Real interior-point barrier terms vary far more. The interior-point evidence is the live `MadNLP.jl` run: `1.30x` geomean against single-threaded `MA27`.
5. On the 156-matrix corpus `native-hsl` solves **155/156** with 0 timeouts. `GHS_indef/laser` is singular and the measured solution has backward error `1.0`; `solve()` and the CLI now return `SingularMatrix` for it. The count is for the Rust API and CLI: 31 of the 156 matrices have zero pivots, and the C ABI and Python return `NATIVE_HSL_ERR_SINGULAR` for those at factor time unless `static_reg > 0`.

Other baselines, per-matrix timings and the remaining limitations are under [Benchmarks](#benchmarks) and [Known Caveats and Limitations](#known-caveats-and-limitations).

## Formulation

$$P \, (D_s A D_s) \, P^T = L \, D \, L^T$$

where $A \in \mathbb{R}^{n \times n}$ is symmetric (positive definite, indefinite, or zero-diagonal KKT saddle-point), $D_s > 0$ is an optional symmetric equilibration diagonal matrix, $P$ combines static fill-reducing ordering with dynamic numerical pivoting, $L$ is unit lower triangular in supernodal frontal panels, and $D$ is symmetric block diagonal with 1x1 and 2x2 pivot blocks.

When `static_reg == 0.0` (in default FP64 precision), congruence preserves the exact eigenvalue signature $(n_+, n_-, n_0)$ of $A$ by Sylvester's Law of Inertia, as required by interior-point optimization solvers (IPOPT, MadNLP, CasADi).

## Architecture Overview

```mermaid
flowchart LR
    A["SymCscMatrix (lower 0-based CSC)"] --> B["Equilibration (Ruiz / Auction / MC64)"]
    B --> C["Fill Ordering (AMD / AMF / Multilevel ND)"]
    C --> D["Symbolic Analysis (etree, col counts, supernodes)"]
    D --> E["Lock-Free DAG Thread Pool (bottom-up assembly tree)"]
    E --> F["Frontal Assembly + Delayed Pivots"]
    F --> G["Dense Partial LDL^T (APTP / BK / Rook, 1x1 and 2x2)"]
    G --> H["SIMD Schur Update (AVX-512 / AVX2 / Scalar)"]
    H --> I["Contribution Block to Parent"]
    I --> E
    E --> J["Parallel Triangular Solve + IR / DD-GMRES-IR"]
```

| Module | Role |
|---|---|
| `src/matrix.rs` | Lower-triangle 0-based CSC (`SymCscMatrix`), triplet assembly, Matrix Market reader, parallel Pass-0 fast-path and branchless power-of-2 Ruiz equilibration, Hogg-Scott / SPRAL-style compact symmetric auction, exact two-tier MC64 equilibration, SpMV, error types. |
| `src/ordering/` | Approximate Minimum Degree (`amd.rs`), Approximate Minimum Fill (`amf.rs`), multilevel Nested Dissection with ancestor-separator Halo-MD leaves, non-jamming balance-feasible FM, and coarsest edge-cut FM (`nd.rs`), and automatic graph-based selector (`mod.rs`). |
| `src/symbolic/` | Liu elimination tree, postordering, Gilbert-Ng-Peyton exact column counts, density-adaptive relaxed supernode amalgamation (`nemin = 32`), and child-to-parent relative row maps (`etree.rs`, `assembly.rs`). |
| `src/kernel/` | Dense partial frontal $LDL^T$ with 1x1/2x2 APTP, Bunch-Kaufman, and Rook threshold pivoting, zero-alloc stack-backed small-front micro-factorizer (`front_size <= 32`), band-parallel fused two-level AVX-512F panel updates, zero-alloc `compute_front_scale`, idle-aware nested intra-front Schur parallelism, and delayed-pivot propagation (`dense_ldlt.rs`); runtime-dispatched BLIS-packed `C -= A B^T` Schur complement microkernels with L1D-conflict-free strip packers, 8x K-unrolled `24x8` AVX-512F (`avx512f,fma`), AVX2 (`avx2,fma`), and portable scalar kernels (`gemm_avx512.rs`). |
| `src/numeric/` | Parallel bottom-up multifrontal factorization with panel blocking, lock-free `DisjointSlots<T>` / `DisjointVec<T>` DAG storage, zero-allocation `FactorBufferRecycle`, cached equilibration, speculative `1x1`/`2x2` pivot-sequence replay, and nested non-root intra-front parallelism (`multifrontal.rs`); automatic flat-arena narrow-band / simplicial `LDL^T` fast path for 1D chains (`compact.rs`); packed-factor two-level parallel forward/diagonal/backward solve with depth-grouped top-tree wavefronts, multi-RHS batch solve, classical IR, and DD-GMRES-IR (`solve.rs`); opt-in mixed-precision FP32 factorization with 8x K-unrolled `48x8`/`32x8` AVX-512F kernels, nested parallelism, blocked AVX-512F FP32 triangular solves, FP64 FGMRES refinement, and automatic FP64 fallback (`fp32.rs`). |
| `src/parallel/` | Panic-safe, fork-safe bottom-up assembly-tree DAG thread pool with lock-free packed `AtomicU64` job dispatch, hybrid spin-wait, top-down `cp_weight` leaf-subtree coarsening, and intra-front tiled Schur parallelism (`dag_pool.rs`). |
| `src/ffi/` | Stable C ABI v1.0 (`c_api.rs`, `include/native_hsl.h`) with `catch_unwind` panic guards, thread-local error messages, values-only `native_hsl_refactor_values`, and `native_hsl_solve_batch`. |
| `crates/native-hsl-coinhsl/` | Unified drop-in CoinHSL Fortran 77 ABI shared library exporting both `MA27` (`ma27*`) and `MA57` (`ma57*`) entry points for IPOPT and CasADi. |

## Zero-Dependency Build

Root `Cargo.toml` declares no external crates (`[dependencies]` is empty). `crates/native-hsl-coinhsl` depends solely on the local `native-hsl` path crate. Only a Rust 2024 toolchain is required; builds and tests run offline without network access or external BLAS/LAPACK/METIS installations. The release has 165 passing tests (134 unit + 24 adversarial + 7 CoinHSL).

```bash
# Portable release build (runtime CPUID selects AVX-512 or AVX2 automatically on x86_64)
cargo build --release --offline

# Run core library, adversarial, and C-ABI test suite
cargo test --release --offline

# Build the unified CoinHSL MA27/MA57 drop-in shared library
cargo build --release --offline --manifest-path crates/native-hsl-coinhsl/Cargo.toml
```

Optional ISA tuning for non-kernel loops (symbolic scatter, triangular solve, scaling):

```bash
# Modern x86-64 servers and workstations (AVX2 + FMA + BMI2)
RUSTFLAGS="-C target-cpu=x86-64-v3" cargo build --release --offline

# Current host CPU (including Zen 5 / Sapphire Rapids AVX-512 or Apple Silicon / ARM64)
RUSTFLAGS="-C target-cpu=native" cargo build --release --offline
```

Build outputs:

| Artifact | Purpose |
|---|---|
| `target/release/libnative_hsl.rlib` | Rust library crate |
| `target/release/libnative_hsl.so` / `native_hsl.dll` (+ `native_hsl.dll.lib`) / `libnative_hsl.dylib` | C-ABI v1.0 shared library |
| `target/release/native-hsl-bench` (`native-hsl-bench.exe`) | Standalone Matrix Market benchmark and verification CLI |
| `crates/native-hsl-coinhsl/target/release/libnative_hsl_coinhsl.so` / `native_hsl_coinhsl.dll` / `libnative_hsl_coinhsl.dylib` | Drop-in CoinHSL `MA27` + `MA57` shared library for IPOPT / CasADi |

## Quickstarts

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

    // Fast same-pattern refactorization (skips CSC validation and pattern hashing)
    let new_vals = [4.0, 1.0, 4.0, 1.0];
    solver.refactor_values(&new_vals)?;
    let x2 = solver.solve(&[5.0, 5.0, 2.0])?;
    println!("x2 = {:?}", x2);
    Ok(())
}
```

### C

Header: `include/native_hsl.h`. All entry points return `NATIVE_HSL_OK` (`0`) on success or a negative error code; call `native_hsl_last_error_message()` for thread-local diagnostics.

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

Compile and link:

```bash
# Linux
cc -O3 -Iinclude example.c -Ltarget/release -lnative_hsl -Wl,-rpath,'$ORIGIN/target/release' -o example

# macOS
cc -O3 -Iinclude example.c -Ltarget/release -lnative_hsl -Wl,-rpath,@executable_path/target/release -o example

# Windows (MSVC Developer Prompt)
cl /O2 /Iinclude example.c target\release\native_hsl.dll.lib /Fe:example.exe
```

C++20 RAII (`adapters/native_hsl.hpp`), Eigen3 (`adapters/eigen_native_hsl.hpp`, `Eigen::NativeHslLDLT`), CMake (`adapters/CMakeLists.txt`), and PETSc (`adapters/petsc_native_hsl.c`) adapters are included in `adapters/`.

### Python / SciPy

`python/native_hsl.py` uses only standard-library `ctypes` (optional NumPy interoperability). `python/scipy_compat.py` provides drop-in `scipy.sparse.linalg` equivalents (`spldlt`, `spsolve_sym`, `factorized_sym`, `SuperLDLT`). Set `NATIVE_HSL_LIB` if the shared library is outside `target/release/`.

```python
import numpy as np
import scipy.sparse as sp
from python.scipy_compat import spldlt, spsolve_sym

A = sp.csc_matrix(
    ([2.0, 1.0, 2.0, 1.0, 1.0, 1.0], ([0, 2, 1, 2, 0, 1], [0, 0, 1, 1, 2, 2])),
    shape=(3, 3),
)
b = np.array([3.0, 3.0, 2.0])

# Drop-in replacement for scipy.sparse.linalg.splu on symmetric indefinite matrices
lu = spldlt(A, ordering="auto", pivot_strategy="aptp", num_threads=0)
x = lu.solve(b)
print("x =", x, "inertia =", lu.inertia, "berr =", lu.stats["backward_error"])

# One-shot solve
x2 = spsolve_sym(A, b)
```

### Julia (`NativeHSL.jl` and `MadNLPNativeHSL.jl`)

Idiomatic `SparseArrays` / `LinearAlgebra` factorization via `adapters/NativeHSL.jl`:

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

Zero-allocation `MadNLP.jl` linear solver plugin via `adapters/MadNLPNativeHSL.jl` (calls `native_hsl_refactor_values` directly on `csc.nzval`):

```julia
include("adapters/MadNLPNativeHSL.jl")
using MadNLP, .MadNLPNativeHSL

# Pass NativeHslSolver directly to any MadNLP / ExaModels problem:
# result = MadNLP.madnlp(model; linear_solver = MadNLPNativeHSL.NativeHslSolver)
```

### CoinHSL `MA27` / `MA57` Drop-In (`Ipopt` and `CasADi`)

Build `crates/native-hsl-coinhsl` to produce `native_hsl_coinhsl.dll` / `libnative_hsl_coinhsl.so` / `libnative_hsl_coinhsl.dylib`, which exports standard Fortran 77 `ma27*` and `ma57*` symbols (`NATIVE_HSL_THREADS` controls worker count, defaulting to physical cores).

**Ipopt.jl (Julia):**

```julia
using Ipopt

# Point Ipopt's hsllib option at native_hsl_coinhsl and select "ma57" or "ma27":
AddIpoptStrOption(prob, "hsllib", "/path/to/libnative_hsl_coinhsl.so")
AddIpoptStrOption(prob, "linear_solver", "ma57")
# Recommended for ill-scaled AC-OPF / saddle-point NLPs (IPOPT defaults this to "no"):
AddIpoptStrOption(prob, "ma57_automatic_scaling", "yes")
```

**CasADi (Python):**

```python
import casadi as ca

opts = {
    "ipopt.linear_solver": "ma57",
    "ipopt.hsllib": "/path/to/libnative_hsl_coinhsl.so",
    "ipopt.ma57_automatic_scaling": "yes",
}
solver = ca.nlpsol("solver", "ipopt", nlp, opts)
```

A native C++ `Ipopt::SymLinearSolverInterface` adapter (`adapters/ipopt_native_hsl.cpp`) and CasADi plugin (`adapters/casadi_native_hsl_plugin.cpp`) are also available when compiling directly against Ipopt or CasADi headers.

## Benchmark CLI

`native-hsl-bench` loads any symmetric Matrix Market (`.mtx`) file, runs 1 warmup pass plus `--repeats` timed solves, verifies normwise scaled backward error, and optionally emits JSON. A tiny 6x6 symmetric indefinite KKT sample (`benches/sample_kkt_6x6.mtx`, exact inertia `(4, 2, 0)`) is bundled so the quickstart works out of the box:

```bash
./target/release/native-hsl-bench benches/sample_kkt_6x6.mtx \
    --threads 8 \
    --ordering auto \
    --pivot aptp \
    --threshold 0.01 \
    --repeats 3 \
    --json
```

Pass `--precision fp32` to enable opt-in mixed-precision FP32 factorization with FP64 FGMRES iterative refinement (see caveats below regarding exact inertia).

## Benchmarks

All numbers below are computed directly from the sealed 1.0.0 benchmark CSVs (`benches/results_suitesparse_v20.csv`, `benches/results_mkl_pardiso_24_kkt.csv`, `benches/results_150_v20.csv`, `benches/results_ipm_50iter_v20.csv`, `benches/results_fp32_v2.csv`) and live ecosystem integration runs. Speedup is defined as `baseline_ms / native_hsl_ms` (`> 1.00x` means `native-hsl` is faster). The baseline scripts (`verify_and_bench.py`, `hsl_baseline.py`, `julia_baselines.jl`, `suitesparse_fetch.py`, `faer_bench/`) are in `benches/`; see [benches/README.md](benches/README.md).

### Summary Against Other Baselines and Workloads

- **24-matrix flagship, 8T, common verified pairs** ([results_suitesparse_v20.csv](benches/results_suitesparse_v20.csv)): vs NVIDIA `cuDSS` (`repeats = 1`, 1T host symbolic, `h2d_ms` excluded) `5.33x` total / `2.17x` factor (`19/19`); vs `HSL MA27` (8T vs 1T) `3.32x` / `7.34x`; vs `MUMPS` (8T vs 1T, `ICNTL(7) = 0` AMD) `3.20x` / `5.26x` (`16/16`); vs `faer` 8T `11.74x` total (`11/11`); vs `faer` 1T `1.17x` / `2.58x` (`7/11` total, `10/11` factor); vs `SciPy/SuperLU` (8T vs 1T) `11.71x` total (`21/21`, factor `N/A` because symbolic analysis is folded into it).
- **156-matrix corpus** ([results_150_v20.csv](benches/results_150_v20.csv)): `155/156` solved, `155/156` GOLD, 0 timeouts; `3.36x` total vs `HSL MA27` (8T vs 1T).
- **Synthetic repeated-refactorization loop** ([results_ipm_50iter_v20.csv](benches/results_ipm_50iter_v20.csv)): vs `HSL MA27` (8T vs 1T) `9.89x` scaled and `10.45x` unscaled.
- **Opt-in FP32+FGMRES** ([results_fp32_v2.csv](benches/results_fp32_v2.csv), 7 matrices): `1.62x` factor / `1.30x` total vs FP64.

### Test Environment

- **Host**: AMD Ryzen 7 9800X3D (8C/16T, Zen 5 with AVX-512 and 96 MiB 3D V-Cache), 64 GB RAM, native Windows 11.
- **GPU Baseline Hardware**: NVIDIA GeForce RTX 3070 (8 GB VRAM).
- **Toolchain**: `rustc 1.100.0` (Rust edition 2024), `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, runtime AVX-512 dispatch (`native_hsl_simd_level() = 2`).
- **Reference Solvers**: **Intel MKL PARDISO** (`mkl_rt.3.dll`, `mtype = -2` real symmetric indefinite, `iparm[1] = 3` parallel OpenMP nested dissection, `iparm[7] = 2` max IR steps, matched 1-pass target warmup, 1T and 8T in default `iparm[10] = 0, iparm[12] = 0` and KKT-scaled `iparm[10] = 1, iparm[12] = 1` modes via `benches/mkl_pardiso_baseline.py`), CoinHSL `MA27` (`CoinHSL-archive.v2023.11.17`, 1T), `MUMPS` (`MUMPS_seq_jll` v5.9.2, 1T, `ICNTL(7) = 0` AMD ordering), `faer` 0.24.4 (1T and 8T with `SupernodalThreshold::FORCE_SUPERNODAL`), NVIDIA `cuDSS` 1.1.0 (RTX 3070, `repeats = 1`, 1T host symbolic analysis, `h2d_ms` excluded), `SciPy` 1.18.1 `splu`/SuperLU (1T), `MadNLP.jl` v0.12.1 + `ExaModelsPower` v0.4.8 (Julia 1.12.7), `Ipopt.jl` 1.17.3 (IPOPT 3.14.20), `CasADi` 3.8.2 (IPOPT 3.14.19).

### 24-Matrix Flagship SuiteSparse Corpus

24 real symmetric matrices (5 SPD, 19 indefinite including 2 negative-definite) spanning canonical dimension tiers `<5k` (3), `5k-50k` (12), and `>=50k` (9). Verification requires finite solution, scaled backward error `<= 1e-10` (GOLD `<= 1e-12`), and exact inertia match where supported.

#### Solver Reliability and Accuracy (24 Matrices)

| Solver | Threads | Solved (`ok`) | Timeout | Numeric Fail | Verified PASS | GOLD (Verified) | Inertia Exact / Mismatch / N/A | Max Bwd (Verified) |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `native-hsl 1.0.0` | 8 | 24/24 | 0 | 0 | **24/24** | **24** | **24 / 0 / 0** | `1.04e-13` |
| `native-hsl 1.0.0` | 1 | 23/24 | 1 | 0 | **23/24** | 23 | 23 / 0 / 1 | `1.24e-13` |
| `Intel MKL PARDISO` (default, `iparm[1]=3`) | 8 | 24/24 | 0 | 0 | 18/24 | 18 | 20 / 4 / 0 | `8.18e-14` |
| `Intel MKL PARDISO` (KKT-scaled, `iparm[1]=3,10=1,12=1`) | 8 | 24/24 | 0 | 0 | 21/24 | 20 | 23 / 1 / 0 | `3.26e-12` |
| `Intel MKL PARDISO` (default, `iparm[1]=3`) | 1 | 23/24 | 1 | 0 | 17/24 | 17 | 19 / 4 / 1 | `8.20e-14` |
| `HSL MA27` | 1 | 20/24 | 4 | 0 | 18/24 | 18 | 20 / 0 / 4 | `7.42e-13` |
| `MUMPS` (`ICNTL(7)=0` AMD) | 1 | 23/24 | 1 | 0 | 16/24 | 13 | 19 / 1 / 4 | `8.44e-11` |
| `faer 0.24.4` (`FORCE_SUPERNODAL`) | 1 | 14/24 | 1 | 9 | 11/24 | 9 | 0 / 0 / 24 | `2.28e-12` |
| `faer 0.24.4` (`FORCE_SUPERNODAL`) | 8 | 14/24 | 1 | 9 | 11/24 | 9 | 0 / 0 / 24 | `2.28e-12` |
| `NVIDIA cuDSS` (`repeats=1`, 1T sym, `h2d_ms` excl.) | GPU | 24/24 | 0 | 0 | 19/24 | 19 | 19 / 1 / 4 | `4.90e-14` |
| `SciPy / SuperLU` | 1 | 21/24 | 3 | 0 | 21/24 | 21 | 0 / 0 / 24 | `1.76e-14` |

Median scaled backward error for `native-hsl 1.0.0` is `2.16e-16` (8T) and `1.77e-16` (1T). Default `Intel MKL PARDISO (8T)` (`iparm[1] = 3`) reaches 20 raw GOLD backward errors at 8T (19 at 1T), but fails 6 flagship matrices under strict verification (4 static-pivoting inertia mismatches on `ncvxqp1`, `cvxqp3`, `bratu3d`, `ncvxqp3`, plus 2 backward-error failures on `brainpc2` and `cont-201`). Enabling KKT weighted matching and scaling (`iparm[1] = 3, iparm[10] = 1, iparm[12] = 1`) raises MKL PARDISO 8T to `21/24` PASS, still failing `cvxqp3` (`bwd = 1.74e-10`), `ncvxqp3` (`bwd = 7.06e-10`), and regressing `stokes128` (`bwd = 2.91e-3`, inertia mismatch).

#### Head-to-Head Geomean Speedups (Common Verified PASS Pairs)

| native-hsl Config | Baseline | Common `n` | Asym. Wins | Total Wins | Total Geomean | Symbolic Geomean | Factor Geomean | Solve Geomean | `n >= 50k` Total Geomean |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `native-hsl (8T)` | `Intel MKL PARDISO (8T, default)` | 18 | +6 | **13/18** | **1.62x** | **1.68x** | 0.93x | **3.26x** | **1.15x** (**1.11x** factor) |
| `native-hsl (8T)` | `Intel MKL PARDISO (8T, KKT-scaled)` | 21 | +3 | **19/21** | **2.40x** | **2.41x** | **1.22x** | **3.12x** | **2.57x** (**1.62x** factor) |
| `native-hsl (1T)` | `Intel MKL PARDISO (1T, default)` | 17 | +6 | **16/17** | **2.36x** | **3.03x** | **1.43x** | **3.74x** | **1.42x** (**1.50x** factor) |
| `native-hsl (8T)` | `HSL MA27 (1T)` (8T vs 1T) | 18 | +6 | **16/18** | **3.32x** | 0.89x | **7.34x** | **1.88x** | **6.92x** (**29.17x** factor) |
| `native-hsl (1T)` | `HSL MA27 (1T)` (1T vs 1T) | 18 | +5 | 14/18 | **2.24x** | 0.73x | **3.77x** | **1.53x** | **3.02x** (**11.13x** factor) |
| `native-hsl (8T)` | `MUMPS (1T, AMD)` (8T vs 1T) | 16 | +8 | **16/16** | **3.20x** | 0.83x | **5.26x** | **3.92x** | **3.84x** (**13.08x** factor) |
| `native-hsl (1T)` | `MUMPS (1T, AMD)` (1T vs 1T) | 15 | +8/-1 | 11/15 | **1.82x** | 0.67x | **2.44x** | **3.29x** | 0.81x (**2.99x** factor) |
| `native-hsl (8T)` | `faer 0.24.4 (8T, FORCE_SUPERNODAL)` | 11 | +13 | **11/11** | **11.74x** | 0.61x | **46.17x** | **2.37x** | **8.57x** (**52.65x** factor) |
| `native-hsl (8T)` | `faer 0.24.4 (1T, FORCE_SUPERNODAL)` | 11 | +13 | 7/11 | **1.17x** | 0.63x | **2.58x** | **2.08x** | **1.16x** (**4.15x** factor) |
| `native-hsl (8T)` | `NVIDIA cuDSS` (`repeats=1`, 1T sym, `h2d_ms` excl.) | 19 | +5 | **19/19** | **5.33x** | **6.46x** | **2.17x** | **3.80x** | **4.22x** (**2.40x** factor) |
| `native-hsl (8T)` | `SciPy / SuperLU (1T)` (8T vs 1T) | 21 | +3 | **21/21** | **11.71x** | N/A | N/A (symbolic folded) | **5.09x** | **17.13x** (Total only) |

#### Per-Matrix Flagship Timings (24 Matrices)

| Matrix | Domain | `n` | `nnz(L_A)` | `nnz(L)` | 1T Total (ms) | 8T Total (ms) | 8T Factor (ms) | 8T Solve (ms) | 8T Bwd Err | Inertia | 8T vs MKL 8T | 8T vs MA27 | 8T vs cuDSS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| `1138_bus` | power_grid | 1,138 | 2,596 | 5,840 | 0.67 | 0.64 | 0.17 | 0.04 | `6.04e-17` | Exact | 2.61x | 0.51x | 30.05x |
| `Chem97ZtZ` | statistics_reference | 2,541 | 4,951 | 10,701 | 0.91 | 0.87 | 0.27 | 0.06 | `1.31e-16` | Exact | 2.22x | 0.33x | 19.84x |
| `t2dal_a` | circuits_microsystems | 4,257 | 20,861 | 153,850 | 3.16 | 2.72 | 0.68 | 0.18 | `7.48e-17` | Exact | 2.01x | 1.24x | 11.24x |
| `bcsstk17` | structural_fem | 10,974 | 219,812 | 1,223,933 | 18.40 | 13.12 | 3.92 | 0.55 | `1.10e-16` | Exact | 2.13x | 2.54x | 4.90x |
| `ncvxqp1` | optimization_kkt | 12,111 | 40,537 | 3,397,627 | 131.86 | 71.22 | 38.07 | 1.22 | `5.84e-17` | Exact | MKL FAIL | **199.63x** | 2.81x |
| `tuma2` | geomechanics_saddle_point | 12,992 | 28,440 | 382,590 | 9.01 | 5.79 | 2.46 | 0.27 | `6.85e-15` | Exact | 2.09x | 1.98x | 7.91x |
| `cvxqp3` | optimization_kkt | 17,500 | 69,981 | 4,775,926 | 162.33 | 79.97 | 32.87 | 2.53 | `1.56e-16` | Exact | MKL FAIL | MA27 TO | cuDSS FAIL |
| `bodyy6` | structural_fem | 19,366 | 77,057 | 851,383 | 14.26 | 10.06 | 2.35 | 0.43 | `9.89e-17` | Exact | 2.08x | 1.79x | 7.40x |
| `tuma1` | geomechanics_saddle_point | 22,967 | 50,560 | 1,027,382 | 16.95 | 11.36 | 5.47 | 0.50 | `2.14e-14` | Exact | 1.98x | 3.63x | cuDSS FAIL |
| `brainpc2` | optimal_control_kkt | 27,607 | 96,601 | 314,078 | 12.72 | 13.60 | 6.87 | 0.78 | `3.79e-15` | Exact | MKL FAIL | 1.86x | 3.55x |
| `bratu3d` | pde_saddle_point | 27,792 | 88,627 | 11,863,169 | 353.60 | 146.65 | 83.67 | 6.61 | `1.33e-16` | Exact | MKL FAIL | MA27 FAIL | 1.31x |
| `aug3dcqp` | optimization_kkt | 35,543 | 77,829 | 1,173,616 | 23.56 | 17.92 | 7.34 | 0.72 | `1.19e-16` | Exact | **2.86x** | 3.43x | 9.01x |
| `mario001` | cfd_saddle_point | 38,434 | 114,643 | 673,743 | 21.64 | 16.33 | 3.55 | 0.80 | `4.01e-15` | Exact | 2.51x | 1.03x | cuDSS FAIL |
| `c-59` | optimization_kkt | 41,282 | 260,909 | 4,209,655 | 96.48 | 150.95 | 30.21 | 2.35 | `2.45e-15` | Exact | 0.79x | 3.26x | 2.82x |
| `stokes128` | cfd_saddle_point | 49,666 | 295,938 | 3,620,107 | 47.14 | 29.32 | 11.00 | 1.32 | `7.76e-15` | Exact | 1.77x | 5.18x | cuDSS FAIL |
| `sparsine` | structural_optimization | 50,000 | 799,494 | 184,048,479 | TO (>60s) | **4,960.49** | 4,358.83 | 113.76 | `1.18e-16` | Exact | **2.27x** | MA27 TO | **1.44x** |
| `c-64` | optimization_kkt | 51,035 | 384,438 | 1,243,605 | 157.77 | 74.42 | 11.83 | 1.29 | `1.72e-14` | Exact | 1.00x | 8.78x | 4.69x |
| `dawson5` | structural_fem_indef | 51,537 | 531,157 | 4,403,846 | 285.87 | 103.06 | 12.27 | 1.69 | `1.04e-13` | Exact | 0.89x | 2.36x | 3.00x |
| `ncvxqp3` | optimization_kkt | 75,000 | 274,982 | 25,046,301 | 925.53 | 406.71 | 201.09 | 16.00 | `1.43e-16` | Exact | MKL FAIL | MA27 TO | cuDSS FAIL |
| `c-71` | optimization_kkt | 76,638 | 468,096 | 14,112,464 | 867.36 | 376.77 | 126.56 | 7.10 | `4.34e-16` | Exact | 0.75x | **16.92x** | 2.99x |
| `cont-201` | optimal_control_kkt | 80,595 | 239,596 | 4,981,992 | 102.99 | 47.85 | 15.53 | 2.49 | `5.46e-15` | Exact | MKL FAIL | MA27 FAIL | 3.88x |
| `boyd1` | optimization_kkt | 93,279 | 652,246 | 1,067,643 | 55.97 | 46.52 | 11.23 | 3.77 | `2.70e-17` | Exact | 1.67x | MA27 TO | **30.30x** |
| `filter3D` | electromagnetics | 106,437 | 1,406,808 | 19,148,472 | 1,301.59 | 457.60 | 41.58 | 9.83 | `2.77e-16` | Exact | 0.71x | 5.24x | 2.48x |
| `G2_circuit` | circuits_simulation | 150,102 | 438,388 | 11,176,751 | 170.86 | 104.50 | 33.40 | 6.93 | `4.89e-16` | Exact | 1.49x | 8.64x | 5.67x |

### 1T to 8T Thread Scaling (Flagship Corpus)

Across the 23 flagship matrices completed at 1T within the 60s harness cap, 8T delivers **1.57x** geomean total speedup (**2.02x** factor, **1.29x** solve) over 1T, rising to **2.09x** total (**2.57x** factor) on the 8 completed `n >= 50,000` matrices (plus `sparsine` solving in `4.96 s` at 8T vs >60s 1T timeout). Representative scaling on larger fronts:

| Matrix | 1T Factor (ms) | 8T Factor (ms) | Factor Speedup | 1T Total (ms) | 8T Total (ms) | Total Speedup |
|---|---:|---:|---:|---:|---:|---:|
| `filter3D` | 150.01 | 41.58 | **3.61x** | 1,301.59 | 457.60 | **2.84x** |
| `cont-201` | 54.36 | 15.53 | **3.50x** | 102.99 | 47.85 | **2.15x** |
| `dawson5` | 36.10 | 12.27 | **2.94x** | 285.87 | 103.06 | **2.77x** |
| `G2_circuit` | 95.54 | 33.40 | **2.86x** | 170.86 | 104.50 | 1.64x |
| `bodyy6` | 6.36 | 2.35 | **2.70x** | 14.26 | 10.06 | 1.42x |
| `stokes128` | 27.81 | 11.00 | **2.53x** | 47.14 | 29.32 | 1.61x |
| `bratu3d` | 199.22 | 83.67 | **2.38x** | 353.60 | 146.65 | **2.41x** |
| `c-71` | 276.12 | 126.56 | **2.18x** | 867.36 | 376.77 | **2.30x** |
| `ncvxqp3` | 429.39 | 201.09 | **2.14x** | 925.53 | 406.71 | **2.28x** |

### 156-Matrix Extended SuiteSparse Corpus

Across 156 real symmetric SuiteSparse matrices (`<5k`: 60, `5k-50k`: 75, `>=50k`: 21; 46 SPD, 110 indefinite; 30s harness timeout; [results_150_v20.csv](benches/results_150_v20.csv)):

- **Reliability and Inertia Parity**: `native-hsl (8T)` solves **155/156** with **0 timeouts** (**155/156 GOLD** `<= 7.40e-13`, median `2.50e-16`, including `Newman/cond-mat-2003` at `bwd = 4.38e-18` and `Newman/cond-mat-2005` at `bwd = 1.26e-15`). The remaining matrix, `GHS_indef/laser`, is singular (2 zero pivots) and its measured solution has backward error `1.0`; `HSL MA27` also fails on it (`nonfinite_bwd`). Under strict MA27-inertia comparison, `native-hsl (8T)` achieves **131/156** strict bwd-PASS + MA27-inertia-compatible (`116/141` exact MA27 inertia match + `15` GOLD on MA27 timeouts; `117/141` total exact MA27 inertia including `laser`'s `(2000, 1000, 2)` nullity), plus **24** rank-threshold/near-singular inertia divergences (`15` structurally singular + `9` near-singular/ill-conditioned matrices where `native-hsl` still reaches GOLD backward error `<= 7.40e-13` while differing from MA27's zero-pivot cutoff). Solves `FlowIPM22/uni_chimera_i5` in **10.69 s** (`bwd = 4.90e-16`, exact SPD inertia `(100000, 0, 0)`) where both `HSL MA27` and `Intel MKL PARDISO 8T` time out, and solves **15/15** matrices where `HSL MA27` timed out.
- **Speedup vs `Intel MKL PARDISO (8T)` (`iparm[1] = 3`, matched 1-pass target warmup)**: Across the 125 matrices where `Intel MKL PARDISO 8T` passes backward error (`122 GOLD + 3 PASS`; MKL fails backward error on 30 matrices (27 indefinite, 3 SPD) and times out on `uni_chimera_i5`), `native-hsl (8T)` is faster in total time on **103/125** at **1.57x** total geomean (**1.81x** symbolic, `0.76x` numeric factor with `48/125` wins, **3.19x** solve; `0.64x` factor on the 83 indefinite, `1.08x` on the 42 SPD; this set includes `laser`; on the 124 mutually bwd-PASS pairs: **102/124** wins, **1.58x** total, `0.77x` factor with `48/124` wins). On `n >= 50,000`, `native-hsl (8T)` wins **14/20** total (**1.28x** total geomean) and **16/20** pure numeric factor (**1.16x** factor geomean) across the 20 MKL-solved matrices, plus an asymmetric win on `uni_chimera_i5`.
- **Speedup vs `HSL MA27 (1T)` (8T vs 1T)**: **3.36x** total geomean (median **2.30x**, **117/141** wins) across all 141 matrices with finite MA27 timing (**3.06x** across the 119 matrices `HSL MA27` reports `ok`), rising to **9.06x** total (median **5.79x**, **13/13** wins) on `n >= 50,000`.

### Synthetic Repeated-Refactorization Loop (`refactor_values + solve`, 50 Iterations)

Interior-point optimization runs one symbolic analysis followed by dozens of same-pattern numerical refactorizations and solves. This benchmark imitates that call pattern but not its numerics: only the diagonal changes, by about 0.05% to 0.2% (zero diagonals receive the same factor on a `-1e-6` scale), whereas real interior-point barrier terms vary far more. The interior-point evidence is the live `MadNLP.jl` run below (`1.30x` geomean against single-threaded `MA27`). Script and data: (`benches/bench_ipm_50iter.py`, [results_ipm_50iter_v20.csv](benches/results_ipm_50iter_v20.csv), 50 iterations, `ir_steps = 0`, 8T vs Intel MKL PARDISO 8T with `iparm[1] = 3` and HSL MA27 1T).

- **Scaled (default equilibration, `10/10` ok, `9/10` verified PASS)**: On the **6 mutually verified PASS matrices** (`6/6` faster; MKL fails backward error on 4/10 matrices with `ir_steps = 0`), `native-hsl (8T)` achieves **1.78x** total wall / **1.62x** 50x factor (**1.82x** per-iteration, **2.67x** 50x solve) vs Intel MKL PARDISO 8T. Across all 10 ok matrices: **1.43x** total wall (`9/10` wins) and **1.42x** mean per-iteration loop (`9/10` wins; `1.29x` 50x factor, `1.98x` 50x solve) vs Intel MKL PARDISO 8T. **9.89x** total / **10.71x** per-iteration (`8/8` wins) vs `HSL MA27 (1T)` (8T vs 1T; `c-71` and `boyd1` time out on MA27 at 120s).
- **Unscaled (`8/10` ok, `8/8` GOLD; `aug3dcqp` and `boyd1` require scaling)**: **1.52x** total wall (`7/8` wins) and **1.55x** per-iteration (`7/8` wins; `1.43x` 50x factor; **1.62x** total / **1.68x** iter `4/5` on mutually verified PASS) vs Intel MKL PARDISO 8T; **10.45x** total / **11.50x** per-iteration (`7/7` wins) vs `HSL MA27 (1T)` (8T vs 1T).

| Matrix | `n` | `native-hsl` Scaled Iter (ms) | `native-hsl` Unscaled Iter (ms) | MKL PARDISO 8T Iter (ms) | HSL MA27 1T Iter (ms) | Scaled vs MKL 8T | Unscaled vs MKL 8T | Scaled vs MA27 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `bcsstk17` | 10,974 | 2.74 (GOLD) | 2.56 (GOLD) | 6.40 (GOLD) | 23.12 (GOLD) | **2.33x** | **2.50x** | **8.44x** |
| `tuma1` | 22,967 | 3.87 (GOLD) | 3.16 (GOLD) | 5.35 (PASS) | 21.20 (GOLD) | 1.38x | 1.69x | **5.48x** |
| `aug3dcqp` | 35,543 | 4.70 (GOLD) | FAIL (needs scale) | 11.48 (GOLD) | 37.58 (GOLD) | **2.44x** | N/A | **7.99x** |
| `mario001` | 38,434 | 2.29 (GOLD) | 1.99 (GOLD) | 3.23 (FAIL) | 7.94 (GOLD) | 1.41x | 1.63x | **3.46x** |
| `stokes128` | 49,666 | 9.89 (PASS) | 22.39 (GOLD) | 13.50 (GOLD) | 158.55 (GOLD) | 1.36x | 0.60x | **16.03x** |
| `dawson5` | 51,537 | 10.54 (GOLD) | 6.98 (GOLD) | 18.53 (PASS) | 151.07 (GOLD) | **1.76x** | **2.65x** | **14.34x** |
| `c-59` | 41,282 | 29.68 (GOLD) | 25.01 (GOLD) | 33.45 (FAIL) | 351.44 (GOLD) | 1.13x | 1.34x | **11.84x** |
| `c-71` | 76,638 | 133.25 (GOLD) | 122.72 (GOLD) | 140.74 (FAIL) | TO (>120s) | 1.06x | 1.15x | MA27 TO |
| `boyd1` | 93,279 | 15.94 (FAIL, `1.89e-10`) | FAIL (needs scale) | 8.72 (FAIL, `4.12e-10`) | TO (>120s) | 0.55x | N/A | MA27 TO |
| `filter3D` | 106,437 | 41.47 (GOLD) | 40.39 (GOLD) | 80.80 (GOLD) | 2,060.54 (GOLD) | **1.95x** | **2.00x** | **49.69x** |

### Opt-In Mixed-Precision FP32 + FGMRES (`--precision fp32`)

Benchmarked across 7 large SuiteSparse matrices at 8T (`benches/bench_fp32_v2.py`, [results_fp32_v2.csv](benches/results_fp32_v2.csv), `PrecisionMode::MixedFp32Auto` vs default FP64 8T, Intel MKL PARDISO 8T with `iparm[1] = 3`, and GPU `cuDSS`). All **7/7** reach **GOLD** (`<= 5.83e-13`) with exact inertia on this 7-matrix suite, delivering **1.62x** factor (`6/7`) / **1.30x** total (`6/7`) over FP64, **2.41x** factor (**7/7**) / **1.37x** total (`4/7` wins) over Intel MKL PARDISO 8T (`sparsine` **2.63 s** factor vs `11.77 s` = **4.48x** factor), and **3.29x** factor (`7/7`) / **2.49x** total (`7/7`) over GPU `cuDSS` (see caveat 5 regarding the 24-matrix flagship `4/17` raw / `3/17` post-fallback indefinite inertia mismatches):

| Matrix | `n` | FP32 Factor (ms) | FP32 Total (ms) | IR Steps | Bwd Err | Factor vs FP64 | Factor vs MKL 8T | Total vs MKL 8T | Factor vs `cuDSS` | Total vs `cuDSS` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `sparsine` | 50,000 | **2,625.27** | **3,440.71** | 10 | `5.83e-13` | **1.74x** | **4.48x** | **3.58x** | **2.11x** | **1.86x** |
| `c-71` | 76,638 | **78.85** | 303.47 | 1 | `5.23e-14` | **1.62x** | **1.75x** | 0.95x | **9.21x** | **3.93x** |
| `filter3D` | 106,437 | 40.68 | 471.30 | 2 | `1.58e-13` | 1.03x | **1.83x** | 0.70x | **3.19x** | **2.36x** |
| `dawson5` | 51,537 | 13.01 | 107.89 | 3 | `1.10e-14` | 0.95x | **1.48x** | 0.84x | **3.35x** | **2.47x** |
| `Si5H12` | 19,896 | **262.31** | **459.59** | 2 | `2.12e-15` | **2.32x** | **3.34x** | **2.21x** | **3.23x** | **2.52x** |
| `Lin` | 256,000 | **521.83** | **1,135.11** | 2 | `8.87e-14` | **2.11x** | **2.52x** | **1.53x** | **2.33x** | **2.35x** |
| `2cubes_sphere` | 101,492 | **155.24** | **512.37** | 1 | `2.49e-14` | **2.19x** | **2.66x** | **1.33x** | **2.68x** | **2.37x** |

### End-to-End Interior-Point and Ecosystem Benchmarks

| Ecosystem / Workload | Scale | `native-hsl` (8T) | Reference Solver | Speedup | Accuracy / Parity |
|---|---|---:|---:|---:|---|
| `MadNLP.jl` PGLib AC-OPF (6 grids `case300`..`case9241`) | KKT `n = 7k..265k` | `39.6 ms` .. `6,607.3 ms` (`6,066.1 ms` w/ `refactor_values`) | `Ma27Solver`: `50.1 ms` .. `6,821.6 ms`; `MumpsSolver`: `97.3 ms` .. `17,172.5 ms` | **1.30x** geomean vs MA27 (**1.12x** on `case9241` w/ `refactor_values`); **2.81x** vs MUMPS | 9/9 `SOLVE_SUCCEEDED`, exact iters & inertia, rel obj diff `<= 1.50e-14` |
| `Ipopt.jl` (`native_hsl_coinhsl` `ma57` ABI) `pde_2d_100x100` | KKT `n = 50,000` | `150.36 ms` | `CoinHSL MA27`: `215.04 ms`; `MUMPS`: `406.56 ms` | **1.43x** vs CoinHSL MA27; **2.70x** vs MUMPS | 8/8 NLPs `Solve_Succeeded`, exact iters, rel obj diff `<= 5.55e-15` |
| IPOPT 3.14 / CasADi 42-NLP Gauntlet (`1.0.1`, COPS control/physics, industrial, CUTEst/MINLPLib/ARKI, same-session) | 42 NLPs, `kkt_n` up to `150k` | `native_ma57_8t` (8T) / `native_ma57_1t` (1T) / `native_ma27_1t` (1T) | `MUMPS 5.8.2` (1T), `CoinHSL MA27` (1T) | `8T` vs MUMPS: **1.93x** wall / **2.86x** lin (`1T` MA57 **1.62x**/**2.18x**, `1T` MA27 **1.64x**/**2.21x`); `8T` vs CoinHSL MA27: **1.09x** wall / **1.02x** lin (`cops_control` **1.13x**/**1.13x**, `cops_physics` **1.39x**/**1.61x**, `industrial_nlps` **1.15x**/**1.12x**, `external_cutest` `0.83x`/`0.59x`; `1T` MA57 `0.92x`/`0.78x`, `1T` MA27 `0.93x`/`0.79x`) | 42/42 converged (41 `Solve_Succeeded` + 1 `Solved_To_Acceptable_Level` on `ext_arki_0016`, matching CoinHSL `MA27`), 0 obj mismatches, 37/37 ABI torture PASS |
| `CasADi 3.8.2` (`native_hsl_coinhsl` `ma57`) `quadrotor_rk4_N1000` | KKT `n = 30,034` | `2,137.7 ms` (non-eval `709.0 ms`) | `IPOPT+MUMPS`: `2,258.3 ms` (non-eval `863.5 ms`) | **1.06x** wall (**1.22x** non-eval); standalone KKT **52.2x** vs unscaled MA27 | Identical 21 iters, rel `df = 1.39e-17` |
| `SciPy` (`python/scipy_compat.py` `spldlt`, 6 SuiteSparse) | `n = 1.1k..93.3k` | `1.99 ms` .. `170.09 ms` | `scipy.sparse.linalg.splu`: `1.35 ms` .. `18,101.42 ms` | **2.88x-106.42x** on 5/6 (`0.68x` on `1138_bus`) | `1.87x-34.33x` less fill, bwd `3.21e-18..1.03e-13` |
| Python IPM-QP (`portfolio`, `optimal_control`, `network_flow`) | KKT `n = 5k..116.6k` | `1,473.5 ms` (`portfolio_50k`), `1,749.2 ms` (`optctrl_50k`) | `HSL MA27`: `12,809.3 ms` (`portfolio_50k`), `1,813.3 ms` (`optctrl_50k`) | **4.1x-8.7x** (`portfolio`), **1.04x-2.65x** (`optctrl`), `0.71x-1.00x` (`netflow`) | 9/9 exact iters, `0.0` rel obj diff, KKT `<= 4.03e-12` |
| Native Adapters (`NativeHSL.jl`, C++20/Eigen3, PETSc 32/64-bit) | SuiteSparse + KKT | All live suites green | C ABI v1.0 (`sizeof(Options)=56`, `sizeof(Stats)=128`) | 0 B hot-path Julia allocs; 0 warnings `/W4 /WX` | 240/240 Julia, 240/240 C++20/23+Eigen, 10/10 PETSc |

## Known Caveats and Limitations

1. **Intel MKL PARDISO 8T baseline settings and static pivoting**: MKL PARDISO is benchmarked using `mkl_rt.3.dll` with `mtype = -2`, `iparm[1] = 3` (parallel OpenMP nested dissection), `iparm[7] = 2` max IR steps, `iparm[34] = 1` 0-based C indexing (`0` IR steps in the 50-iteration IPM loop), and matched 1-pass target warmup. Both default (`iparm[10] = 0, iparm[12] = 0`) and KKT-scaled (`iparm[10] = 1, iparm[12] = 1`) modes are reported. Against default MKL 8T, numeric factorization is slower overall; the total-time advantage comes from symbolic analysis and triangular solve. Across the 18 flagship PASS pairs, `native-hsl (8T)` is **1.62x** total (`13/18` wins) and `0.93x` pure numeric factor (**1.15x** total / **1.11x** factor on `n >= 50,000`); across the 125 extended MKL-PASS matrices it is **1.57x** total (`103/125`) and `0.76x` pure factor (**1.28x** total / **1.16x** factor on `n >= 50,000`). Against KKT-scaled MKL 8T (`21/24` PASS), `native-hsl (8T)` wins `19/21` at **2.40x** total / **1.22x** factor (**2.57x** / **1.62x** on `n >= 50,000`). The `n >= 50,000` flagship figure depends on `sparsine` (`1.03x` total / `0.97x` factor without it; median total ratio `1.00x` with it). All runs used an AMD CPU, where MKL appears to take an AVX2 path (`dgemm` about 79 GFLOP/s on one core and 460 on 8 threads, `MKL_VERBOSE` reports "Intel(R) Architecture processors") while `native-hsl` uses AVX-512. No Intel CPU has been tested and MKL may do better there. A build forced to AVX2, measured on a machine that was not idle, moved from `1.42x` to `1.37x` total and from `0.78x` to `0.67x` factor on 17 flagship matrices (`sparsine` excluded); indicative only. MKL PARDISO gains speed on small/medium fronts via static 1x1/2x2 pivoting with small-pivot perturbation (no inter-nodal delayed pivots), which causes 6/24 flagship verification failures in default mode (4 inertia mismatches + 2 backward-error failures), 3/24 failures in KKT-scaled mode (`cvxqp3`, `ncvxqp3`, and `stokes128` regression), and 30/156 extended backward-error failures.
2. **Small-matrix overhead and single-thread `faer`**: On small matrices (`n < 5,000`), symbolic/dispatch overhead makes `native-hsl` slower than sequential `HSL MA27` (`0.59x` geomean on the 3 flagship matrices with `n < 5,000`, though **2.26x** faster than `Intel MKL PARDISO 8T` on those same 3 matrices). `faer 0.24.4` is benchmarked with `SupernodalThreshold::FORCE_SUPERNODAL`; on the 11/24 flagship matrices where `faer` succeeds, `native-hsl (8T)` is **1.17x** total (**2.58x** factor, `0.63x` symbolic) vs `faer (1T)` and **11.74x** faster than `faer (8T)`. `faer (1T)` wins total time on 4/11 matrices (`Chem97ZtZ`, `brainpc2`, `c-64`, `dawson5`) due to lower single-thread symbolic/dispatch overhead, while failing 13/24 flagship matrices (9 numeric failures on saddle-point systems lacking inter-nodal delayed pivots).
3. **HSL MA57 availability, baseline settings, and thread-count asymmetry**: Licensed `HSL MA57`/`MA86`/`MA97` binaries are not locally available on the test host, so local HSL comparisons use `CoinHSL MA27 (1T)`. `Intel MKL PARDISO` and `faer` are compared at matching 1T and 8T thread counts; `HSL MA27`, `MUMPS` (`MUMPS_seq_jll`, `ICNTL(7) = 0` AMD), and `SciPy/SuperLU` (whose symbolic phase is folded into factorization, so numeric-only factor ratios are reported as `N/A (symbolic folded)`) are 1-thread CPU baselines (both 1T-vs-1T and 8T-vs-1T speedups are reported above). `cuDSS` runs with `repeats = 1`, 1T host symbolic analysis, and `h2d_ms` excluded. At 1T, `sparsine` exceeded the 60s single-thread harness timeout (`4.96 s` at 8T; `MKL PARDISO 1T` also timed out at 90s).
4. **Structurally singular and rank-threshold outliers in the 156-matrix corpus**: Under default APTP (`u = 0.01`), `155/156` matrices are solved and reach GOLD (`<= 7.40e-13`), including `Newman/cond-mat-2003` (`bwd = 4.38e-18`) and `Newman/cond-mat-2005` (`bwd = 1.26e-15`). The exception is singular `GHS_indef/laser` (2 zero pivots): in the measured run it reported exact nullity but returned a solution with backward error `1.0` (a 1000-stage 2x2 chain with `|L| = 4.0` overflows `L^{-1}`; `HSL MA27` also fails with `nonfinite_bwd`; `--threshold 0.26` or `--pivot rook`/`bk` achieves `<= 4.66e-17`). The library now returns an error there: `solve()` in the Rust API and the CLI return `SingularMatrix` when the factor has zero pivots, `static_reg` is `0`, and the backward error of the solution exceeds `1e-6`. The C ABI and Python already rejected singular factors at factor time. The benchmark CSVs keep the originally measured `laser` row (status `ok`, backward error `1.0`). Across the 156-matrix corpus, strict MA27-inertia-compatible PASS is `131/156` (`116/141` exact MA27 inertia match + `15` GOLD on MA27 timeouts), with `24` rank-threshold/near-singular inertia divergences (`15` structurally singular + `9` near-singular/ill-conditioned matrices) that still reach GOLD backward error.
5. **Opt-in FP32 (`MixedFp32Auto`) inertia caveat**: While default `PrecisionMode::Fp64` (`static_reg = 0.0`) strictly preserves exact Sylvester inertia (`24/24` flagship), opt-in `--precision fp32` can flip the sign of near-zero pivots on nearly singular indefinite systems: across the 24-matrix flagship corpus, FP32 shows `4/17` raw (`3/17` post-fallback) indefinite inertia mismatches (such as `stokes128`, reporting `(+33281, -16385, 0)` vs exact `(+33280, -16386, 0)`) even while FGMRES-IR achieves `<= 1e-12` backward error. Do not use `MixedFp32Auto` when exact Sylvester inertia is required (e.g., interior-point optimization); use default `PrecisionMode::Fp64`.
6. **IPOPT `MA57` scaling**: IPOPT defaults `ma57_automatic_scaling` to `"no"`. On ill-scaled AC-OPF NLPs via `native_hsl_coinhsl`, set `ma57_automatic_scaling = "yes"`.
7. **Licensing**: `native-hsl` is licensed under the **PolyForm Noncommercial License 1.0.0** (source-available, noncommercial; not OSI open-source; commercial use requires a separate commercial license).

## C ABI Reference Summary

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
| `static_reg` | `double` | `0.0` | `>= 0.0` (`0.0` preserves exact inertia) |
| `ir_tol` | `double` | `1e-12` | `>= 0.0` |

## Licensing and Provenance

- **Noncommercial use**: Licensed under the **PolyForm Noncommercial License 1.0.0** (source-available, noncommercial; not OSI open-source; see `LICENSE`). This permits personal research, academic institutions, public research organizations, charitable organizations, and government institutions without fee.
- **Commercial use**: Separate commercial licensing is available; contact Hugo Polloli via the repository for commercial licensing inquiries.
- **Trademark notice**: `native-hsl` is an independent project and is not affiliated with, endorsed by, or derived from STFC or the Harwell Subroutine Library (HSL).
- **Provenance and literature citations**: `native-hsl` is an independent from-scratch Rust implementation written from published numerical linear algebra literature without referencing or bundling third-party source repositories. See `THIRD_PARTY_NOTICES.md` for full bibliographic citations of all published algorithms independently implemented in `native-hsl`.
