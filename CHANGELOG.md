# Changelog

All notable changes to `native-hsl` are documented in this file.

## [1.0.0] - 2026-12-26

Initial public release of `native-hsl`, a pure-Rust, zero-dependency, multi-threaded multifrontal sparse symmetric indefinite `LDL^T` direct linear solver with exact Sylvester inertia.

### Solver Architecture

- **Matrix & Inertia-Preserving Equilibration (`src/matrix.rs`):**
  - Lower-triangle 0-based CSC (`SymCscMatrix`), triplet assembly, Matrix Market reader, and SpMV.
  - Parallel Pass-0 well-scaled fast path, 1-pass branchless power-of-2 Ruiz equilibration, Hogg-Scott / SPRAL-style compact symmetric auction (`AuctionEdge(u32, f32)`), and exact two-tier MC64 scaling fused directly into parallel permuted value scatter.
- **Fill-Reducing Orderings (`src/ordering/`):**
  - Approximate Minimum Degree (`amd.rs`), Approximate Minimum Fill (`amf.rs`), multilevel Nested Dissection with ancestor-separator Halo-MD leaves, non-jamming balance-feasible FM refinement, and coarsest edge-cut FM (`nd.rs`), plus an automatic graph-based selector (`mod.rs`).
- **Symbolic Analysis (`src/symbolic/`):**
  - Liu elimination tree, postordering, Gilbert-Ng-Peyton exact column counts, density-adaptive relaxed supernode amalgamation (`nemin = 32`), and child-to-parent relative row assembly maps (`etree.rs`, `assembly.rs`).
- **Dense Frontal Kernels & SIMD Microkernels (`src/kernel/`):**
  - Dense partial frontal `LDL^T` (`dense_ldlt.rs`) with 1x1/2x2 APTP, Bunch-Kaufman, and Rook threshold pivoting, inter-nodal delayed-pivot propagation, zero-allocation stack-backed small-front micro-factorizer (`front_size <= 32`), band-parallel fused optimistic two-level AVX-512F panel updates, scale-invariant `compute_front_scale` protecting unscaled interior-point KKT fronts with large primal barrier diagonals, and idle-aware nested intra-front Schur parallelism.
  - Runtime-dispatched BLIS-packed `C -= A B^T` Schur complement microkernels (`gemm_avx512.rs`) featuring L1D-set-conflict-free AVX-512 strip packers, 8x K-unrolled `24x8` and masked edge/diagonal AVX-512F (`avx512f,fma`) microkernels, direct unpacked small-front AVX-512 path, AVX2 (`avx2,fma`) microkernels, and portable scalar fallback.
- **Parallel Multifrontal Engine & Solves (`src/numeric/`, `src/parallel/`):**
  - Panic-safe, fork-safe bottom-up assembly-tree DAG thread pool (`dag_pool.rs`) with lock-free packed `AtomicU64` job dispatch, hybrid spin-wait, top-down `cp_weight` leaf-subtree coarsening, lock-free `DisjointSlots<T>` / `DisjointVec<T>` storage, and zero-allocation `FactorBufferRecycle` across repeated `refactor_values()` calls (`multifrontal.rs`).
  - Packed strict-lower factor storage, parallel assembly-tree `SolvePlan` with `avx512f,fma` triangular solve kernels, multi-RHS batch solve, classical iterative refinement, and double-double GMRES-IR (`solve.rs`).
  - Opt-in mixed-precision FP32 factorization (`PrecisionMode::MixedFp32Auto`, `fp32.rs`) with 8x K-unrolled `48x8`/`32x8` AVX-512F FP32 microkernels, nested parallelism, blocked AVX-512F FP32 triangular solves, FP64 FGMRES iterative refinement, and automatic FP64 fallback.

### Stable C ABI, CoinHSL Drop-In & Ecosystem Adapters

- **C ABI v1.0 (`src/ffi/c_api.rs`, `include/native_hsl.h`):**
  - 14 exported C symbols (`sizeof(NativeHslOptions) == 56`, `sizeof(NativeHslStats) == 128`) with `catch_unwind` panic guards, thread-local diagnostics (`native_hsl_last_error_message`), runtime metadata (`native_hsl_version_string`, `native_hsl_simd_level`), fast same-pattern `native_hsl_refactor_values`, and multi-RHS `native_hsl_solve_batch`.
- **Unified CoinHSL `MA27` / `MA57` Drop-In (`crates/native-hsl-coinhsl/`):**
  - Zero-external-dependency Fortran 77 ABI shared library exporting both `ma27*` and `ma57*` entry points for IPOPT and CasADi, with Windows DLL pinning for safe library teardown and finite-RHS validation.
- **Language & Solver Adapters:**
  - Standalone Matrix Market CLI (`native-hsl-bench`), C++20 RAII (`adapters/native_hsl.hpp`), Eigen3 (`adapters/eigen_native_hsl.hpp`), CMake package (`adapters/CMakeLists.txt`), PETSc (`adapters/petsc_native_hsl.c`), Python `ctypes` (`python/native_hsl.py`), SciPy drop-in (`python/scipy_compat.py`), Julia `LinearAlgebra`/`SparseArrays` (`adapters/NativeHSL.jl`), zero-allocation `MadNLP.jl` plugin (`adapters/MadNLPNativeHSL.jl`), IPOPT C++ (`adapters/ipopt_native_hsl.cpp`), and CasADi plugin (`adapters/casadi_native_hsl_plugin.cpp`).

### Singular Systems

- `solve()` in the Rust API and the CLI return `SingularMatrix` when the factor has zero pivots, `static_reg` is `0`, and the backward error of the solution exceeds `1e-6`. The C ABI and Python reject singular factors at factor time. This covers `GHS_indef/laser`, whose solution in the benchmark run had backward error `1.0`.

### Verified Benchmark Highlights (Ryzen 7 9800X3D + RTX 3070)

Against Intel MKL PARDISO 8T default, numeric factorization is slower overall (`0.93x` on the 18 common flagship matrices, `0.76x` on the 125 common matrices of the 156 corpus, `0.64x` on the 83 indefinite ones, `1.08x` on the 42 SPD ones). The total-time advantage (`1.62x` and `1.57x`) comes from symbolic analysis and triangular solve. All runs were on an AMD CPU, where MKL appears to use an AVX2 path while `native-hsl` uses AVX-512; no Intel CPU has been tested.


- **24-Matrix Flagship SuiteSparse (FP64 default, `24/24` GOLD + exact inertia, `benches/results_suitesparse_v20.csv`, `benches/results_mkl_pardiso_24_kkt.csv`):**
  - **1.62x** total (`13/18` wins; `0.93x` factor overall; **1.15x** total / **1.11x** factor on `n >= 50,000`, which depends on `sparsine`: `1.03x` / `0.97x` without it) vs Intel MKL PARDISO 8T default (`mtype = -2`, `iparm[1] = 3` parallel OpenMP ND, `18/24` PASS); **2.40x** total / **1.22x** factor (`19/21` wins; **2.57x** total / **1.62x** factor on `n >= 50,000`) vs Intel MKL PARDISO 8T KKT-scaled (`iparm[1] = 3, iparm[10] = 1, iparm[12] = 1`, `21/24` PASS, still failing `cvxqp3`, `ncvxqp3`, and regressing `stokes128`).
  - **5.33x** total / **2.17x** factor (`19/19`) vs NVIDIA `cuDSS` (`repeats = 1`, 1T host symbolic, `h2d_ms` excluded), **3.32x** total / **7.34x** factor vs `HSL MA27` (8T vs 1T), **3.20x** total / **5.26x** factor (`16/16`, **3.84x** on `n >= 50,000`) vs `MUMPS` (8T vs 1T, `ICNTL(7) = 0` AMD, `16/24` PASS, 1 timeout `boyd1`), **11.74x** (`11/11`) vs `faer 8T` (`FORCE_SUPERNODAL`), **1.17x** total / **2.58x** factor vs `faer 1T` (`FORCE_SUPERNODAL`), and **11.71x** total (`21/21`, factor `N/A (symbolic folded)`) vs `SciPy/SuperLU` (8T vs 1T).
  - `sparsine` solves in **4.96 s** total (**4.36 s** factor, `bwd = 1.18e-16`, exact inertia) at 8T, compared with `7.16 s` for GPU `cuDSS` (**1.44x**) and `11.27 s` for Intel MKL PARDISO 8T (**2.27x**).
- **156-Matrix Extended SuiteSparse (FP64 default, `155/156` solved, `155/156` GOLD, 0 timeouts, `benches/results_150_v20.csv`):**
  - Solves `Newman/cond-mat-2003` (`bwd = 4.38e-18`) and `Newman/cond-mat-2005` (`bwd = 1.26e-15`). The one unsolved matrix is singular `GHS_indef/laser` (backward error `1.0` under default APTP, `u = 0.01`). Strict MA27-inertia-compatible PASS is `131/156` (`116/141` exact MA27 inertia match + `15` GOLD on MA27 timeouts), with `24` rank-threshold/near-singular inertia divergences that still reach GOLD backward error (`<= 7.40e-13`).
  - **1.57x** total (`103/125` wins) and `0.76x` pure numeric factor (`48/125` wins) vs Intel MKL PARDISO 8T (`iparm[1] = 3`, matched 1-pass target warmup, `125` MKL bwd-PASS; **1.28x** total `14/20` and **1.16x** pure factor `16/20` on `n >= 50,000`); **3.36x** total vs `HSL MA27` (8T vs 1T; **9.06x** on `n >= 50,000`).
- **Synthetic repeated-refactorization loop (50 iterations of `refactor_values + solve`, `benches/results_ipm_50iter_v20.csv`):**
  - Only the diagonal changes between iterations, by about 0.05% to 0.2%; real interior-point barrier terms vary far more. The interior-point evidence is the live `MadNLP.jl` run (`1.30x` geomean against single-threaded `MA27`).
  - **1.78x** total / **1.62x** 50x factor (`1.82x` per-iteration, `6/6` faster on mutually verified PASS pairs; **1.43x** total / **1.42x** per-iteration `9/10` across all scaled runs, **1.52x** total / **1.55x** per-iteration `7/8` unscaled) faster than Intel MKL PARDISO 8T (`iparm[1] = 3`); **9.89x** (scaled) and **10.45x** (unscaled) faster than `HSL MA27` (8T vs 1T).
- **7-Matrix Opt-In FP32+FGMRES (`7/7` GOLD + exact inertia, `benches/results_fp32_v2.csv`):**
  - **1.62x** factor / **1.30x** total vs FP64, **2.41x** factor (`7/7`) / **1.37x** total (`4/7` total wins) vs Intel MKL PARDISO 8T (`iparm[1] = 3`), **3.29x** factor / **2.49x** total vs GPU `cuDSS` (`sparsine` **2.63 s** factor vs `11.77 s` = `4.48x` factor vs MKL 8T, `2.11x` factor vs `cuDSS`; `Si5H12` **262.31 ms** factor, `3.34x` vs MKL 8T; `Lin` **521.83 ms** factor, `2.52x` vs MKL 8T; `c-71` **78.85 ms** factor, `1.75x` vs MKL 8T). Across the 24-matrix flagship corpus, opt-in FP32 shows `4/17` raw (`3/17` post-fallback) indefinite inertia mismatches despite `<= 1e-12` backward error; use default FP64 whenever exact Sylvester inertia is required.
- **Tests:**
  - 158 passing tests (133 unit + 21 adversarial + 4 CoinHSL), 0 external crate dependencies.
