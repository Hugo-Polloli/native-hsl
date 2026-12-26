# Benchmark data and scripts

These are the scripts behind the published CSVs, as they were run. The matrices are not bundled: `manifest.json` (24 flagship matrices) and `manifest_150.json` (156-matrix corpus) list SuiteSparse URLs and SHA-256 hashes, and `suitesparse_fetch.py` downloads the flagship set.

| Script | Role |
|---|---|
| `verify_and_bench.py` | Flagship runs of `native-hsl`, MA27, faer, SuperLU, MUMPS and cuDSS |
| `hsl_baseline.py` | MA27 through a user-supplied CoinHSL library (`HSL_DLL`) |
| `julia_baselines.jl` | MUMPS and cuDSS through Julia (`JULIA_EXE`, `JULIA_PROJECT`) |
| `faer_bench/` | faer 0.24.4 benchmark binary. A separate crate with third-party dependencies, not part of the solver build |
| `mkl_pardiso_baseline.py` | MKL PARDISO, 24 and 156 matrices: `results_mkl_pardiso_*.csv` |
| `run_v11_benchmarks.py` | Final `native-hsl` runs, merged with the baselines: `results_suitesparse_v20.csv`, `results_150_v20.csv` |
| `corpus_150/aggregate_150.py` | Corpus manifest and the first merge with MA27 on the 156 matrices |
| `bench_ipm_50iter.py` | Synthetic repeated-refactorization loop |
| `bench_fp32_v2.py` | FP32 runs |

- `v10`, `v11` and `v20` in file and column names are internal build labels. The `v11_*` columns of `results_150_v20.csv` hold the 1.0.0 measurements. The `v10` files are earlier-build results that `run_v11_benchmarks.py` reads for the non-MKL baselines.
- Runs that need CoinHSL, Julia packages or a CUDA GPU require separate installation. No HSL code or binary is included.
- `GHS_indef/laser` is recorded as `ok` with backward error `1.0`, as measured. The released solver returns `SingularMatrix` there.
