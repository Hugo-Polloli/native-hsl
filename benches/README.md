# Benchmark data and scripts

## 2.0.0-alpha.1

The [alpha report](../docs/ALPHA.md) gives hardware, comparisons and numerical limits. Each table includes all attempted cases. The timing comparison uses version 1.0.1 at `5102176` as `before`. The PARDISO and extended timing commands below are optional comparisons. The changing-value and IPOPT runs use the revised automatic ordering and pivot thresholds.

| Raw data | Comparison |
|---|---|
| [24 matrices](paired_24_alpha.csv) | Two native builds, flagship manifest |
| [Changing values](changing_values_alpha.csv) | One thread, Rust and MA57 on 24 matrices plus 10 power flow matrices at two perturbation levels |
| [MA57 on TSOPF_FS_b162_c1](ma57_b162_alpha.csv) | 51 timed refactors per build and perturbation level on the same logical processor |
| [IPOPT](ipopt_alpha.csv) | One pair per problem with automatic MA57 scaling and one thread |
| [KKT refactors](paired_refactor_alpha.csv) | Both libraries on the same sequences of 50 changes |
| [Inverse subsets](selected_inverse_alpha.csv) | Diagonal, selected CSC and blocked solves of the identity on the same factor |
| [Independent inverse checks](selected_checks_alpha.csv) | SuperLU columns refined with decimal residuals on the 60 extended inputs of order at most 5,000 |
| [Changes of units](scaling_checks_alpha.csv) | Inertia and identifiable solution entries on generated paths and saddle systems |
| [Flagship numerical checks](flagship_checks_alpha.csv) | Inertia constraints from exact rational elimination and condition number lower bounds on the 24 matrices |
| [Singular systems](rank_checks_alpha.csv) | Independent structural nullity bounds and consistent solves on both builds |

Run `uv run --no-project python benches/summarize_alpha.py` from the repository root to reproduce the timing ratios from the CSVs with the Python standard library. The [summary script](summarize_alpha.py) checks for duplicate or missing repetitions, matches matrix hashes to the manifests and recomputes timing eligibility. It checks executable and library hashes across the tables, validates the selected-inverse reference residuals and checks the alpha factors against the reported nullity bounds. The inertia subset requires matching counts in each round. The nonsingular subset requires identical inertia in all runs, zero nullity and relative solution error below `1e-5` on both builds. The historical subset intersects the new pairs with the 124 eligible pairs in [the earlier eight-thread comparison](results_150_v20.csv).

### Changing-value regressions

The release suite includes a seeded dense Jacobi inertia check across four sets of values per pattern and a comparison of immediate and deferred ordering. CI also runs [MA57 through ctypes](../tests/test_ma57_refactor.py) against the C solver with 0.1% and 10% changes. The test compares inertia, factor entries and maximum front size and solves the small system for a known solution.

For the larger [Rust regressions](../tests/refactor.rs), set `BRAINPC2_MTX` to the SuiteSparse `GHS_indef/brainpc2.mtx` file. For DLL checks set `NATIVE_HSL_LIB` and `NATIVE_HSL_COINHSL_LIB` to the two release libraries. The driver accepts symmetric Matrix Market files, stores all diagonal positions and reports the median of five MA57 refactors after two warmups. On `TSOPF_FS_b162_c1` it checks the factor size and front width so a performance regression fails independently of CPU speed.

```text
cargo test --release --test refactor -- --ignored --nocapture
uv run --no-project python -S tests/test_ma57_refactor.py path/to/TSOPF_FS_b162_c1.mtx
```

### Matrix runs

Build both versions with the same stable Rust toolchain, release profile and target settings. Use separate target directories. The scripts need Python 3.11 or newer. In the example commands, `before` and `after` are the two `native-hsl-bench` executables and `corpus` contains `benches/matrices/` and `benches/matrices_150/`. Use the platform's executable suffix if needed.

```text
cargo build --offline --release -j 2
cargo build --offline --release -j 2 --manifest-path crates/native-hsl-coinhsl/Cargo.toml
uv run --no-project python benches/paired.py before after extended.jsonl --root corpus --csv extended.csv
uv run --no-project python benches/paired.py before after flagship.jsonl --root corpus --manifest benches/manifest.json --csv flagship.csv
uv run --no-project --with mkl==2026.3.0 --with numpy --with scipy python benches/paired.py mkl after pardiso.jsonl --root corpus --csv pardiso.csv
uv run --no-project --with mkl==2026.3.0 --with numpy --with scipy python benches/paired.py mkl after mk24.jsonl --root corpus --manifest benches/manifest.json --csv mk24.csv
uv run --no-project --with mkl==2026.3.0 --with numpy --with scipy python benches/paired.py mkl after mk24s.jsonl --root corpus --manifest benches/manifest.json --kkt-scaling --csv mk24s.csv
```

[paired.py](paired.py) verifies the SHA-256 of every input before starting the pair. Each of three rounds covers every matrix in the manifest. Each pair uses fresh processes, alternating which executable runs first by matrix and by round. Each process uses two threads, one warmup on the actual matrix and three measured repetitions. Set `--rounds`, `--threads` and `--repeats` to change those defaults. Each phase uses its own median. The reported process total is the sum of those medians before rounding. The aggregate takes the median across rounds for each build and metric, then compares the two builds. Factor and solve errors remain in the output. The timeout is 600 seconds per process, configurable with `--timeout`. Each executable checks the last measured solution. Reported milliseconds are rounded to the nearest microsecond. A phase with a median rounded to zero is excluded from that phase ratio. A tie contributes a ratio of one and counts as a pair without a win. Both backward errors must be finite and at most `1e-10` in every round to enter the paired timing summary. Singular problems can admit many valid solutions.

The script can resume a JSONL prefix if the harness and executable hashes, matrix IDs and hashes, thread count, rounds and repetitions match. For `mkl`, the before executable hash identifies the runtime library. The fingerprint also covers the complete ordered list of inputs, timeout, PARDISO helper, installed MKL package version when available, adjacent MKL and Intel OpenMP libraries and the scaling option. The PARDISO helper uses `mtype=-2` and the default ordering from `pardisoinit`. It records the actual scaling, matching and pivot settings and the numbers of perturbed pivots and refinement steps. See Intel's [parameter reference](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/pardiso-iparm-parameter.html). Both solvers use the same formula for the reference vector. Differences in the order of operations during the sparse matrix-vector products can change the last bits of the right-hand side.

### Repeated solves and inverse subsets

[paired_examples.py](paired_examples.py) compiles the same [KKT driver](../examples/refactor_kkt.rs) and [scaling checks](check_scaling.rs) against each release `rlib` with `rustc` from the same toolchain. It compiles the [inverse driver](../examples/selected_inverse.rs) against the new library. All three use optimization level 3, ThinLTO and one code generation unit. The script accepts the directory for the three output files as its third argument.

```text
uv run --no-project python benches/paired_examples.py before/libnative_hsl.rlib after/libnative_hsl.rlib output
uv run --no-project --with numpy --with scipy python benches/check_selected.py corpus checks.csv --lib after/native_hsl.dll --threads 1 2
uv run --no-project --with numpy --with scipy python benches/check_kkt.py corpus flagship.csv --lib after/native_hsl.dll
uv run --no-project --with numpy --with scipy python benches/check_rank.py corpus before/libnative_hsl.rlib after/libnative_hsl.rlib rank.csv --threads 2
```

The refactor CSV retains five repetitions per build with alternating execution order. Each repetition checks every step against the known inertia and the original matrix. It excludes the first analysis, factorization and solve. The 50 steps start at the first refactor. The grid sides are 16, 32 and 64, at one thread. The threshold is 0.125 on the paired-pivot family and 0.01 otherwise. Solve time includes the backward error check with `max_ir_steps=2`.

The scaling checks cover 25,920 path cases and 1,980 saddle cases per build. Each sequence factors a scaled matrix, refactors in ordinary units and then refactors at the original scale. With one thread and no refinement, it checks the first failing stage and counts successful calls. The error limit is `1e-10` in the known units. A redundant constraint makes only the sum of the two coordinates identifiable. The rows report the largest error among successful calls. The [alpha report](../docs/ALPHA.md#checks-under-changes-of-units) gives the rank and sign criteria.

The inverse driver uses grid sides 16, 32 and 48 with two variables per grid point. Each row gives the initial analysis and factorization times and the medians of five queries per method with rotating order, after a separate verification. The threshold is 0.25 on generated grids. All queries use `max_ir_steps=0` so they compare the block recurrence with blocked identity solves on the same factors. The two solver thread counts are one and two. The command `cargo run --release --offline -j 2 --example selected_inverse -- 2 5 16 32 48` runs only the inverse example.

Use the platform's shared library filename for [check_selected.py](check_selected.py). An explicit `--lib` or `NATIVE_HSL_LIB` is required. The script checks the loaded path, records the library hash and requested solver thread count and sets the BLAS thread count to one before importing NumPy. The two pivot thresholds are 0.01 and 0.5. Each run compares the raw recurrence and the default refinement against the same set of up to five columns. The refined result determines the index with the largest absolute diagonal and the two indices with the largest absolute and scaled residuals. The other indices are one third and two thirds of the order, rounded down. Duplicates are removed. The checker verifies that every stored input slot occurs in the selected pattern, including explicit zeros. `stored_entries` counts all slots in the lower CSC. `entries` counts the comparisons across the sampled symmetric columns. `distinct_entries` counts each lower-triangular slot just once even when both endpoints of a pair are sampled. A reference is checked only if its absolute residual is at most `1e-25` in 65-digit decimal arithmetic. The diagonal error divides by `max(1, abs(reference))`. The column error divides the maximum absolute difference by the largest reference magnitude on the stored subset. Both report the worst of the probes. The `az_diag_max` column uses ordinary FP64 sparse arithmetic on all rows, which can lose accuracy through cancellation. The `az_scaled_max` column reports the worst absolute diagonal residual divided row by row by `1 + sum_j abs(A[i,j] * Z[i,j])`.

The `condition_lower_bound` column is the floor of a lower bound on the infinity-norm condition number. The checker uses a constant vector and, if SuperLU can generate one, an inverse-iteration vector. It evaluates both bounds by exact integer arithmetic on the binary64 inputs. A known nonzero null vector gives `infinite`. A finite bound alone establishes neither rank nor a small condition number.

[check_kkt.py](check_kkt.py) applies the same condition bound to the 24 flagship matrices. It uses the alpha DLL with one thread and no refinement to propose the second vector. The bound is evaluated against the original coefficients. `zero_rows` counts zero diagonal entries. `zero_block_nnz` counts all numerically nonzero entries in the submatrix induced by those indices. When that count is zero, `rank_lower` and `rank_upper` bound the rank of the rectangular coupling to the other rows. For a tall block with at most 32 columns and more than four times as many rows, the checker first tries exact elimination on four evenly spaced rows per column. A full-column-rank sample proves full column rank of the block. Otherwise the checker keeps that lower bound and runs its ordinary elimination on the full block. The [inertia check](../docs/ALPHA.md#inertia-and-forward-error) explains why this gives a lower bound on each sign count. A missing rank interval means this particular zero block test does not apply.

For [check_rank.py](check_rank.py), supply both release `rlib` files. The script compiles the same [Rust driver](check_rank.rs) against each with `rustc`. Rust can solve consistent singular systems. The C interface normally rejects a solve after reporting a singular factorization.

SciPy computes structural rank with and without explicit zero entries. The script keeps all matrices whose active pattern guarantees a nonzero nullity. For zero-based indices it forms `b = A @ sin(0.1 * arange(n) + 1)` and checks a solve on the original, unscaled matrix. The relative residual divides the infinity norm of `A @ x - b` by that of `b`. The backward error uses `norm(A) * norm(x) + norm(b)` in the denominator, also in the infinity norm. A zero denominator uses the absolute residual. The output retains failed solves. The after build must meet both error limits of `1e-10` and meet both lower bounds on nullity.

For order at most 50,000, a second check uses exact rational arithmetic on the stored binary64 values. Each elimination removes an independent pivot row and column. The script limits row degree, fill and operand bit length to contain the cost. It then uses a maximum matching to bound the rank of the remaining matrix. The `exact_lower_bound` column gives the resulting lower bound on nullity. The bound can be strict. A blank means this check was omitted. A structurally full-rank matrix can still be numerically singular. Such matrices are outside this audit.

### Optimization problems

[paired_ipopt.py](paired_ipopt.py) requires a separate `gauntlet-hsl-cutest` checkout with the four problem suites, CasADi and IPOPT. Use its Python environment. The two library arguments identify the absolute paths of the before and after `native_hsl_coinhsl` libraries.

```text
uv run --no-project --python path/to/harness/python benches/paired_ipopt.py path/to/gauntlet-hsl-cutest old-library new-library ipopt.jsonl --native-ma27 --coinhsl-ma27 reference-library --repeats 5 --csv ipopt.csv
```

The script interleaves all five configurations. Each library and interface combination runs once in each position over five repetitions. Every run starts a fresh process with one solver thread and single-threaded BLAS. The MA57 configurations request IPOPT's automatic MA57 scaling. Both native MA27 configurations and CoinHSL MA27 use identical MA27 options. Omit `--coinhsl-ma27` for the native libraries alone or omit `--native-ma27` to skip both native MA27 runs. The default repeat count covers one full rotation.

The harness checks the loaded DLL path on Windows, the IPOPT solver log and the iteration count. It uses the solver's own output file because C runtimes can have independent standard streams. A changed schedule, binary, configuration or solver script invalidates the resume file. Failures are retained. The summary distinguishes verified convergence from comparisons where the objective values agree across all runs within `1e-6 * max(1, max(abs(objective)))`. IPOPT timing fields use millisecond resolution. The separate `wall_s` is measured around the solve by the harness. Problem definitions and third-party solver binaries are external to this repository.

## Historical measurements

The two manifests list SuiteSparse URLs and SHA-256 hashes. The matrices are distributed separately. `suitesparse_fetch.py` downloads the flagship set.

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
- `GHS_indef/laser` is recorded as `ok` with backward error `1.0`, as measured. Version 1.0.1 returns `SingularMatrix` there. The alpha can solve this consistent right-hand side and still reports two zero pivots.
