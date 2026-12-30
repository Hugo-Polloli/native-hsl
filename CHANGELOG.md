# Changelog

All notable changes to `native-hsl` are documented in this file.

## [2.0.0-alpha.1] (local, unreleased)

### Inverse subsets and complex solves

- Added `inv_diag` and `selected_inv` to Rust, the C handle API and Python. The implementation traverses actual numeric panels in reverse and handles both pivot sizes, delayed columns and compact factors. Rust, C and plain Python return lower CSC. The SciPy adapter mirrors the stored pattern, including explicit zeros.
- Added Rust `Complex64`, `ComplexCscMatrix` and `ComplexSolver` for complex symmetric and Hermitian indefinite systems. The experimental numeric phase uses unblocked, single-threaded FP64 kernels. Only the Hermitian mode returns inertia.
- Real inverse queries reject singular or statically perturbed factors. The first inverse query upgrades a mixed factor or a threshold below 0.01 to FP64 at a threshold of at least 0.01. The queries also check for rank loss under a small relative perturbation of a single stored coefficient. With refinement enabled, the solver can correct isolated sensitive directions when the complement is definite. Separate columns check the correction.

### Factorization and repeated solves

- Added a logarithmic scaling pass for saddle systems in heterogeneous units. It keeps a matching during the continuous fit and rechecks it after coefficient changes. The scaling calculation can handle isolated rows and redundant constraints. This corrects false singularity and loss of precision on regularized systems with nearly identical row norms. Weak diagonals and moderate scale spread alone no longer raise the pivot threshold. Excess rank loss or a failed scaled residual check can trigger a stricter retry with limits on fill and delays.
- Scaled delicate 2x2 pivots by powers of two and compensated the products in determinants and multipliers. Extreme ranges use separate product exponents. Pure off-diagonal pivots can solve finite scaled right-hand sides even when the inverse would overflow.
- Fixed a backward-error overflow that allowed inconsistent singular right-hand sides through the Rust solve APIs. The ordinary singular check also reuses the triangular solve workspace.
- The stored pattern now supplies a lower bound on nullity for each component, including for complex factors. In coupled deficient components the real solver tests pivots more strictly and accounts for cancellation after exchange pivots. A real factorization that still contradicts the bound after a retry returns a singularity error. MA57 reports warning 4 and the structural rank upper bound. The numerical phase also checks the active pattern after removing stored zeros. An inactive diagonal can become a pivot on the next refactor. Structurally forced zeros preserve the verified scale cache. Rows that become empty recover unit scale so previous coefficients cannot distort a static perturbation.
- Added AArch64 NEON microkernels for real FP64 and FP32 frontal products, triangular updates and solve operations. The C SIMD identifier for NEON is 3.
- Reduced the work for ordinary 2x2 solves, kept AVX-512 forward substitution in register strips and grouped the transpose dot products. The backward-error calculation now obtains all three norms in one pass.
- Added narrow-band symbolic elimination, a checked regular-grid ordering and a matching-based candidate for strongly coupled indefinite systems. Auto restores the 1.0.1 nested-dissection trial. Pattern-only analysis defers matching to the first numeric call in Rust, C, MA27 and MA57.
- Reduced copying on large frontal assemblies and added a checked AVX-512 diagonal tile. A serial problem with mostly narrow fronts can store occasional larger fronts in the same compact arena. It reuses the wide solve kernels and matches delayed rows by identity. Pivot hints and cached scaling are rechecked during refactorization. The solver can reuse a solve plan when the symbolic tree and eliminated row sets permit it.
- C and Python report the actual backward error and refinement step count from the most recent successful nonempty solve. A batch reports the maximum of each metric over its columns. The SciPy adapter combines both halves of a complex right-hand side in the same real batch. Empty Python batches now check that the handle is factored, including with a legacy vector-only library. A failed SciPy refactor can be inspected with `repr` after closing.
- Pattern-only C analysis now treats each stored diagonal as potentially nonzero. An analysis with values can also recognize explicit numerical zeros. Public symbolic assembly checks the mapping back to the original lower CSC. It sets the same pattern fingerprint as ordinary analysis. FP32 factorization validates the input structure before reading it. Compact buffers report allocation failures for panel and contribution growth.
- MA57 workspace expansion supports overlapping buffers and reclaims stale registrations at the destination.
- Reworked multi-RHS refinement, rejection of non-finite solutions and failed-refactor state in the C and Python wrappers. Added compensation for high fan-in and a stricter pivot retry for singular compact chains with extreme multiplier growth.

### Compatibility

- Existing MA27 and MA57 exports and C structure layouts are unchanged. The two real inverse queries are additive.
- Low-level Rust symbolic and numeric storage is now read-only through the factor handles. Code that constructed those records by struct literal, modified a panel or called `MixedFactor::stats_mut` must use the solver or checked constructors. Low-level solves require the analysis that produced the factor or a clone of that analysis.
- [Design, verification and measurements](docs/ALPHA.md) cover the numerical limitations and scope of this alpha.

## [1.0.1] - 2026-12-27

Real-world IPOPT 3.14 reliability fixes, automatic narrow-band `LDL^T` fast path for 1D optimal-control chains, two-level parallel triangular solve improvements, and cached scaling + speculative `1x1`/`2x2` pivot-sequence replay across consecutive interior-point iterations.

### Fixed (CoinHSL `MA27`/`MA57` Drop-In & Frontal Scaling)

- **Per-pivot cancellation floor (`gamma_k`) + active-set barrier guard (`src/kernel/dense_ldlt.rs`, `src/numeric/multifrontal.rs`, `src/numeric/compact.rs`):** Added per-row diagonal cancellation accumulators `gamma_k = |a_kk| + sum |l_kj * w_kj|` propagated through contribution blocks and `DirectDense` handoffs, flagging cancelled roundoff pivots whenever `|d_k| <= 16 * eps * gamma_k` (with Cauchy-Schwarz off-diagonal and 2x2 determinant guards) alongside `apply_barrier_scale_guard`. Fixes `ext_arki_0016` and unscaled active-set barrier bombs (`Sigma = 1e10..1e16` mixed with `O(1)` constraint rows and `-1e-8` regularization) while recovering `100%` LICQ duplicate-constraint rank-deficiency detection and exact inertia on ill-scaled rank-deficient blocks.
- **Rust soundness & API hardening (`src/numeric/compact.rs`, `src/numeric/solve.rs`, `src/numeric/multifrontal.rs`, `src/parallel/dag_pool.rs`):** Made invariant-bearing `CompactFactor` and `CompactSnMeta` fields `pub(crate)`, added unique `factor_id: u64` validation between `NumericFactor` and `SolvePlan` (falling back safely on mismatch instead of unchecked indexing), added non-empty contribution-stack error checking in `factor_compact_reuse`, and tightened `current_worker_id()` documentation to `ParallelForJob`.
- **Zero-overhead CoinHSL `MA27`/`MA57` IPM hot loop (`crates/native-hsl-coinhsl/src/lib.rs`):** Disabled default iterative refinement in `ma27` (`max_ir_steps = 0`, matching CoinHSL), cached triplet-to-CSC scatter maps in `Ma27SymbolicState`, reused `FactorBufferRecycle` + `SolveWorkspace` + `SolvePlan` + `SymCscMatrix` per symbolic handle, passed real `num_threads` into `symbolic::analyze`, switched `ma27cd`/`ma57cd`/`ma57dd` to cached-plan parallel `solve_in_place_par_ws`/`solve_batch_in_place_with_plan`, and eliminated per-factor `a_inf` heap allocation in `ma57bd`.
- **Handle-table lifecycle & overlap reclamation (`crates/native-hsl-coinhsl/src/lib.rs`):** Upgraded both `ma27` and `ma57` `HandleRegistry` tables to track caller buffer `(owner_addr, owner_end)` byte ranges and reclaim overlapping slots on reuse, grew the `ma57` registry dynamically up to 4,096 slots (removing silent 256-slot LRU eviction), and transferred slot ownership in `ma57ed`.
- **Preserved `INFO(15)` in `ma27cd` (`crates/native-hsl-coinhsl/src/lib.rs`):** Stopped zeroing `INFO(1..20)` inside `core_ma27cd` so callers reusing the `INFO` array keep `INFO(15)` (`negev`) intact.

### Added & Improved

- **Automatic Compact Narrow-Band / Simplicial `LDL^T` Fast Path (`src/numeric/compact.rs`):** Flat contiguous 6-`Vec` factor arena (`CompactFactor`), LIFO contribution-block stack (`CompactWorkspace`), zero-allocation stack-resident micro-factorization (`front_size <= 32`) with exact fallback on delayed bursts, and linear-stream forward/diagonal/backward/batch solves. Automatically selected for narrow-treewidth / 1D optimal-control chains (`n >= 512`, `num_sn >= 32`, `max_front_size <= 24`, `est_nnz_l <= 10 * n`), preserving exact Sylvester inertia and `1x1`/`2x2` stability.
- **Two-Level Parallel Triangular Solve (`src/numeric/solve.rs`, `src/parallel/dag_pool.rs`):** Added lock-free `current_worker_id()` tracking, preallocated per-worker `par_front_buf` and L2-bounded (`<= 4,096` top rows) dense `par_p_acc` buffers in `SolveWorkspace`, and depth-grouped `top_levels` wavefront scheduling for zero-reduction parallel backward top-tree sweeps and concurrent sibling forward waves.
- **Cached Equilibration & Speculative `1x1`/`2x2` Pivot-Sequence Replay (`src/matrix.rs`, `src/kernel/dense_ldlt.rs`, `src/numeric/multifrontal.rs`, `src/numeric/compact.rs`):** Added `verify_or_polish_cached_scale` (O(nnz) `[0.25, 4.0]` verification on indefinite/KKT systems and power-of-2 Ruiz polish on definite-diagonal systems, invalidating on zero pivots or delayed-pivot jumps) and flat `PivotSequenceCache` + `replay_pivot_hint` for both compact and general fronts with exact in-place threshold verification and clean fallback.

### Verified Benchmark Highlights (Ryzen 7 9800X3D, Same-Session Quiet-Box Physical-Core Pinned)

- **42-NLP IPOPT 3.14 / CasADi Gauntlet (`COPS` control/physics, industrial NLPs, external CUTEst/MINLPLib/ARKI):**
  - **42/42 converged (41 `Solve_Succeeded` + 1 `Solved_To_Acceptable_Level` on `ext_arki_0016`, matching CoinHSL `MA27`)** across `native_ma57_8t`, `native_ma57_1t`, and `native_ma27_1t` (up from `41/42` in `1.0.0`), `0` objective mismatches, `37/37` PASS on the CoinHSL ABI torture suite (up from `32/37`).
  - **Same-session `1.0.1` vs `1.0.0` spot-check (9 narrow-band/control NLPs):** `native_ma57_8t` **1.48x** wall / **2.01x** linear-solver (`ext_cutest_dtoc5` `3.05x` lin / `1.17x` wall, `ext_cutest_trainf` `2.40x` lin / `1.29x` wall, `cops_rocket` `1.96x` lin / `1.57x` wall, `cops_camshape` `1.94x` lin / `1.63x` wall, `cops_glider` `1.89x` lin / `1.60x` wall, `cops_methanol` `1.89x` lin / `1.63x` wall, `cops_pinene` `1.88x` lin / `1.67x` wall, `ext_cutest_optmass` `1.80x` lin / `1.33x` wall, `cops_marine` `1.61x` lin / `1.53x` wall); `native_ma57_1t` **1.40x** wall / **1.88x** lin; `native_ma27_1t` **1.62x** wall / **2.29x** lin.
  - **vs `MUMPS 5.8.2` (42/42 common, same-session):** `native_ma57_8t` (8T vs 1T) **1.93x** wall (`42/42` wins) / **2.86x** linear-solver (`41/42` wins; `cops_control` `2.25x`/`2.73x`, `cops_physics` `2.48x`/`3.58x`, `industrial_nlps` `1.91x`/`2.64x`, `external_cutest` `1.39x`/`2.62x`); `native_ma57_1t` (1T vs 1T) **1.62x** wall / **2.18x** linear-solver; `native_ma27_1t` (1T vs 1T) **1.64x** wall / **2.21x** linear-solver.
  - **vs `CoinHSL MA27` (42/42 common, same-session):** `native_ma57_8t` (8T vs 1T) **1.09x** wall (`19/42` wins) / **1.02x** linear-solver (`20/42` wins) overall (`cops_control` **1.13x** wall / **1.13x** lin, `cops_physics` **1.39x** wall / **1.61x** lin, `industrial_nlps` **1.15x** wall / **1.12x** lin, `external_cutest` `0.83x` wall / `0.59x` lin); `native_ma57_1t` (1T vs 1T) `0.92x` wall / `0.78x` lin; `native_ma27_1t` (1T vs 1T) `0.93x` wall / `0.79x` lin.
- **50-Iteration IPM Repeated-Refactorization Loop (10 matrices, 8T, same-session vs Intel MKL PARDISO 8T):** `10/10` verified PASS scaled (`8 GOLD + 2 PASS`, `10/10` exact inertia; `boyd1` now PASS at `6.32 ms/it`; `aug3dcqp` unscaled now GOLD `5.94e-17`); **1.45x** total / **1.46x** per-iter / **1.43x** 50x factor / **1.07x** 50x solve on the `6/10` mutually verified PASS pairs (**1.19x** total / **1.17x** per-iter / **1.19x** 50x factor / `0.81x` 50x solve across all 10 ok matrices).
- **Tests:** 166 passing tests (134 unit + 25 adversarial + 7 CoinHSL), 0 warnings across `x86-64`, `x86-64-v3`, and `native`, `cargo fmt --check` clean, 0 external crate dependencies.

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
