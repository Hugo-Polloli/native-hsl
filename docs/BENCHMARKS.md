# Benchmarks

All speedup ratios below are geometric means of `baseline_time / native_hsl_time` on mutually passing pairs unless stated otherwise. Values above `1.0x` favor Native HSL. Reproduction scripts, manifests, and SHA-256 verification live in [benches/README.md](../benches/README.md). Deep numerical verification (exact rational rank bounds, condition bounds, unit-change stress tests, and inverse column checks) is documented in [docs/ALPHA.md](ALPHA.md).

## IPOPT 3.14 and CasADi (42 NLPs)

Measured across 42 nonlinear programs (COPS control, COPS physics, industrial NLPs, and external CUTEst, MINLPLib, and ARKI models) in a single session on an AMD Ryzen 7 9800X3D. All three Native HSL configurations converged on all 42 problems (41 `Solve_Succeeded` and `Solved_To_Acceptable_Level` on `ext_arki_0016`, matching CoinHSL MA27) with zero objective mismatches. Both baselines ran on one thread.

Each cell reports **total wall time / linear solver time** geometric mean ratio:

| Native HSL interface | vs MUMPS 5.8.2 (1T) | vs CoinHSL MA27 (1T) |
|---|---:|---:|
| MA57, 8 threads | **1.93x** / **2.86x** | **1.09x** / **1.02x** |
| MA57, 1 thread | 1.62x / 2.18x | 0.92x / 0.78x |
| MA27, 1 thread | 1.64x / 2.21x | 0.93x / 0.79x |

At eight threads, Native HSL MA57 won linear solver time on 41 of 42 problems against MUMPS (42/42 on total wall time) and 20 of 42 against CoinHSL MA27.

<details>
<summary>MA57 (8 threads) breakdown by problem family</summary>

| Family | vs MUMPS (wall / linear) | vs CoinHSL MA27 (wall / linear) |
|---|---:|---:|
| COPS control | 2.25x / 2.73x | 1.13x / 1.13x |
| COPS physics | 2.48x / 3.58x | 1.39x / 1.61x |
| Industrial NLPs | 1.91x / 2.64x | 1.15x / 1.12x |
| External CUTEst, MINLPLib, and ARKI | 1.39x / 2.62x | 0.83x / 0.59x |

</details>

## SuiteSparse Flagship (24 Matrices, Ryzen and Intel Xeon)

All 24 matrices on Ryzen (8 threads) reached GOLD (`<= 1e-12` normwise backward error) and matched reference inertia. On Intel Xeon Platinum 8581C (8 threads), 23 reached GOLD and `sparsine` exceeded the 45-second timeout. Paired rows require `PASS` (`<= 1e-10` backward error and matching inertia where available) for both solvers.

| CPU | MKL PARDISO mode | Threads each | Wins / pairs | Total | Analysis | Factor | Solve |
|---|---|---:|---:|---:|---:|---:|---:|
| Intel Xeon 8581C | [Default](../benches/intel_xeon_8581c/hsl_mkl_24_intel.csv) | 8 | 13/17 | **1.78x** | 2.09x | 1.00x | 2.61x |
| Intel Xeon 8581C | [KKT scaling](../benches/intel_xeon_8581c/hsl_mkl_24_kkt_intel.csv) | 8 | 17/20 | **2.33x** | 2.57x | 1.30x | 2.62x |
| Intel Xeon 8581C | Default | 1 | 14/17 | **2.65x** | 3.71x | 1.55x | 3.45x |
| AMD Ryzen 7 9800X3D | [Default](../benches/results_suitesparse_v20.csv) | 8 | 13/18 | **1.62x** | 1.68x | 0.93x | 3.26x |
| AMD Ryzen 7 9800X3D | [KKT scaling](../benches/results_mkl_pardiso_24_kkt.csv) | 8 | 19/21 | **2.40x** | 2.41x | 1.22x | 3.12x |
| AMD Ryzen 7 9800X3D | Default | 1 | 16/17 | **2.36x** | 3.03x | 1.43x | 3.74x |

The [PARDISO harness](../benches/mkl_pardiso_baseline.py) runs `mtype=-2` with parallel nested dissection (`iparm[1]=3`). KKT mode enables matching and scaling (`iparm[10]=1`, `iparm[12]=1`). On Intel Xeon, [mkl_verbose.txt](../benches/intel_xeon_8581c/mkl_verbose.txt) confirms AVX-512 DGEMM dispatch; on AMD Ryzen, MKL dispatches AVX2 while Native HSL runs native Zen 5 AVX-512.

On Ryzen, the seven pairs with at least 50,000 rows averaged 1.15x total and 1.11x factor against default MKL at eight threads (1.03x total and 0.97x factor excluding `sparsine`).

<details>
<summary>Other Ryzen baselines and thread scaling (24-matrix flagship)</summary>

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

The [Julia harness](../benches/julia_baselines.jl) times host-to-device transfer separately from cuDSS. SuperLU combines analysis and factorization. The [faer benchmark](../benches/faer_bench/) forces supernodal factorization.

</details>

<details>
<summary>Ryzen timings by matrix (milliseconds, 24-matrix flagship)</summary>

| Matrix | Rows | 1 thread | 8 threads | Factor, 8T | Solve, 8T | Backward error, 8T |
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

## SuiteSparse Extended (156 Matrices)

In the [extended Ryzen run](../benches/results_150_v20.csv) at eight threads, Native HSL reached GOLD (`<= 1e-12`) on 155 of 156 matrices with zero timeouts, while MKL PARDISO passed 125 (124 common passes excluding `GHS_indef/laser`, which the current solver now handles cleanly with relative residual `1.40e-16`; see [docs/ALPHA.md](ALPHA.md#independent-rank-and-residual-checks)).

| Default MKL PARDISO, 8 threads each | Wins / pairs | Total | Analysis | Factor | Solve |
|---|---:|---:|---:|---:|---:|
| All common passes | 102/124 | **1.58x** | 1.81x | 0.77x | 3.20x |
| At least 50,000 rows | 14/20 | **1.28x** | 1.03x | 1.16x | 2.78x |

## Repeated Refactorization and Power-Flow KKT Updates

### Deferred matching and KKT refactor gains (2.0 vs 1.0.1)

When analysis receives only the sparsity pattern (as in MA27/MA57 and C callers), automatic ordering defers matched-quotient ordering until the first numerical values arrive:

- **OPF MA57 refactor (`TSOPF_FS_b162_c1`):** Across 51 pinned refactors ([ma57_b162_alpha.csv](../benches/ma57_b162_alpha.csv)), median MA57 refactor time drops from `103.90 ms` to **`12.27 ms` (8.47x)** at 0.1% perturbation and from `101.89 ms` to **`12.62 ms` (8.07x)** at 10% perturbation. On `TSC_OPF_1047` ([changing_values_alpha.csv](../benches/changing_values_alpha.csv)), five-step medians drop from `643.26 ms` to **`168.45 ms` (3.82x)**.
- **Repeated KKT sequences (1 thread, 9 sequences x 50 updates):** Orders 384, 1,536, and 6,144 ([paired_refactor_alpha.csv](../benches/paired_refactor_alpha.csv)) average **1.70x** faster total time (**1.79x** refactor, **1.20x** solve, 9/9 faster).
- **SuiteSparse 24 matrices (2 threads):** Paired comparison against 1.0.1 ([paired_24_alpha.csv](../benches/paired_24_alpha.csv)) measures **1.22x** total geometric mean speedup (**1.37x** analysis, **1.02x** factor, **1.09x** solve; faster on 23 of 24 matrices).

### 50-iteration synthetic IPM loop (10 matrices, 8 threads)

The [synthetic loop](../benches/bench_ipm_50iter.py) runs one analysis followed by 50 diagonal-update refactorizations and solves with refinement disabled.

- With scaled Native HSL 1.0.1, all 10 matrices passed (`10/10` exact inertia); on the 6 matrices also verified for MKL PARDISO, Native HSL measured **1.45x** total, **1.43x** factor, and **1.07x** solve at eight threads each.
- In the [1.0.0 multi-baseline CSV](../benches/results_ipm_50iter_v20.csv):

| Native HSL (8 threads) | Baseline | Wins / pairs | Total | Per iteration | Factor | Solve |
|---|---|---:|---:|---:|---:|---:|
| Scaled | MKL PARDISO, 8 threads | 6/6 | 1.78x | 1.82x | 1.62x | 2.67x |
| Unscaled | MKL PARDISO, 8 threads | 4/5 | 1.62x | 1.68x | 1.48x | 2.37x |
| Scaled | CoinHSL MA27, 1 thread | 8/8 | 9.89x | 10.71x | 11.77x | 2.48x |
| Unscaled | CoinHSL MA27, 1 thread | 7/7 | 10.45x | 11.50x | 12.93x | 2.29x |

<details>
<summary>1.0.0 mean iteration time in milliseconds (including failed checks)</summary>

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

## Selected Inversion

Measured on the same FP64 factors with refinement disabled ([selected_inverse_alpha.csv](../benches/selected_inverse_alpha.csv)), comparing `inv_diag()` and `selected_inv()` against blocked identity solves across all columns:

| Order | Threads | Lower entries | Diagonal (ms) | Selected (ms) | Identity solves (ms) | Speedup (diag / selected) |
|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 19,262 | 0.257 | 0.621 | 3.769 | 14.7x / 6.1x |
| 2,048 | 1 | 119,192 | 1.399 | 3.211 | 68.042 | 48.6x / 21.2x |
| 4,608 | 1 | 322,910 | 2.917 | 7.650 | 314.511 | **107.8x** / **41.1x** |
| 512 | 2 | 19,262 | 0.208 | 0.506 | 3.053 | 14.6x / 6.0x |
| 2,048 | 2 | 119,192 | 0.950 | 2.257 | 60.534 | 63.7x / 26.8x |
| 4,608 | 2 | 322,910 | 3.993 | 7.183 | 247.048 | 61.9x / 34.4x |

## Mixed Precision (`--precision fp32`)

Opt-in FP32 factorization with FP64 FGMRES iterative refinement and automatic FP64 fallback ([results_fp32_v2.csv](../benches/results_fp32_v2.csv)). All seven test matrices reached GOLD (`<= 1e-12`) and matched reference inertia.

| Baseline | Total wins | Total | Factor | Solve |
|---|---:|---:|---:|---:|
| Native HSL FP64, 8 threads | 6/7 | 1.30x | 1.62x | 0.40x |
| MKL PARDISO, 8 threads | 4/7 | 1.37x | 2.41x | 0.90x |
| cuDSS, RTX 3070 | 7/7 | 2.49x | 3.29x | 0.36x |

<details>
<summary>FP32 timings and refinement steps by matrix</summary>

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
