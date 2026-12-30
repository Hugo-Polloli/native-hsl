# Native HSL

A zero-dependency pure-Rust sparse symmetric indefinite `LDL^T` solver and drop-in `libcoinhsl` (`MA27` / `MA57`) library for IPOPT, CasADi, JuMP, and MadNLP.

No Fortran compiler, no external BLAS, and no HSL source or binaries required. Native HSL compiles with `std` alone and dispatches handwritten AVX-512, AVX2, or ARM64 NEON kernels at runtime.

- **IPOPT 3.14 (42 NLPs):** 1.93x faster total wall time (2.86x linear solve) than MUMPS across 42/42 problems, and 1.09x faster than CoinHSL MA27 (1.39x on COPS physics). Deferred matched ordering cuts MA57 refactor time by up to 8.5x on AC-OPF KKT systems (`TSOPF_FS_b162_c1`: 103.9 ms to 12.3 ms).
- **SuiteSparse (8 threads):** 1.78x geomean faster than Intel oneMKL PARDISO on Intel Xeon (AVX-512 verified; 2.33x with KKT scaling) and 1.58x across 156 SuiteSparse matrices on Ryzen (102/124 wins).
- **Beyond IPOPT:** Exact Sylvester inertia, fast same-pattern `refactor_values()`, real and complex selected inversion (`inv_diag` / `selected_inv`, 100x-185x faster than repeated RHS solves on 2,500-bus complex `Y_bus`), reverse-mode `backward()` (exact sparse `dL/dA` and `dL/db` reusing existing factors, real and complex), and blocked SIMD complex `LDL^T` / `LDL^H` (5-7x faster than the prior scalar kernel on large fronts, `berr <= 1.4e-16`, single-threaded).

[IPOPT & CasADi](#quickstart-drop-in-for-ipopt-casadi-and-jump) · [Benchmarks](#benchmarks) · [Native APIs](#native-apis) · [Selected Inversion](docs/selected-inversion.md) · [C ABI](docs/c-abi.md) · [License](LICENSE)

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/benchmarks-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/benchmarks-light.svg">
    <img alt="Native HSL geometric mean speedup benchmarks vs MUMPS, CoinHSL MA27, and Intel MKL PARDISO" src="assets/benchmarks-light.svg">
  </picture>
</p>

## Quickstart: Drop-In for IPOPT, CasADi, and JuMP

Build the drop-in CoinHSL shared library from the repository root:

```sh
cargo build --release --offline --manifest-path crates/native-hsl-coinhsl/Cargo.toml
```

Point IPOPT's `hsllib` option at the built library in `crates/native-hsl-coinhsl/target/release/` (`libnative_hsl_coinhsl.so` on Linux, `native_hsl_coinhsl.dll` on Windows, or `libnative_hsl_coinhsl.dylib` on macOS). Set `NATIVE_HSL_THREADS` to control worker count.

**CasADi (Python):**

```python
import casadi as ca

opts = {
    "ipopt.hsllib": "/absolute/path/to/libnative_hsl_coinhsl.so",
    "ipopt.linear_solver": "ma57",
    "ipopt.ma57_automatic_scaling": "yes",  # recommended for ill-scaled NLPs / AC-OPF
}
solver = ca.nlpsol("solver", "ipopt", nlp, opts)
```

**Ipopt.jl / JuMP (Julia):**

```julia
using Ipopt

Ipopt.AddIpoptStrOption(prob, "hsllib", "/absolute/path/to/libnative_hsl_coinhsl.so")
Ipopt.AddIpoptStrOption(prob, "linear_solver", "ma57")
Ipopt.AddIpoptStrOption(prob, "ma57_automatic_scaling", "yes")
```

For MA27, set `"ma27"` and omit `ma57_automatic_scaling`. For **MadNLP.jl**, use the native plugin in [adapters/MadNLPNativeHSL.jl](adapters/MadNLPNativeHSL.jl) (`MadNLP.madnlp(model; linear_solver = MadNLPNativeHSL.NativeHslSolver)`). Direct C++ adapters for IPOPT and CasADi live in [adapters/](adapters/).

## Benchmarks

Geometric mean speedups (`baseline / native_hsl`, higher is faster) on mutually passing pairs at 8 threads:

| Workload | CPU | Baseline | Pairs | Speedup | Wins |
|---|---|---|---:|---:|---:|
| IPOPT 3.14, 42 NLPs | Ryzen 7 9800X3D | MUMPS 5.8.2 (1T) | 42 | **1.93x** wall / **2.86x** linear | 42/42 |
| IPOPT 3.14, 42 NLPs | Ryzen 7 9800X3D | CoinHSL MA27 (1T) | 42 | **1.09x** wall (1.39x COPS) | 19/42 |
| SuiteSparse, 24 matrices | Intel Xeon 8581C | MKL PARDISO (8T, AVX-512) | 17 | **1.78x** (2.33x KKT mode) | 13/17 |
| SuiteSparse, 24 matrices | Ryzen 7 9800X3D | MKL PARDISO (8T) | 18 | **1.62x** (2.40x KKT mode) | 13/18 |
| SuiteSparse, 156 matrices | Ryzen 7 9800X3D | MKL PARDISO (8T) | 124 | **1.58x** | 102/124 |

Repeated value-only KKT updates average 1.70x faster across nine KKT sequences (50 updates each, 1 thread), and up to 8.5x faster on AC-OPF MA57 refactors (`TSOPF_FS_b162_c1`, 51 pinned refactors). On Intel Xeon, MKL AVX-512 DGEMM dispatch is verified via `MKL_VERBOSE=1`; on AMD Ryzen, MKL dispatches AVX2 while Native HSL uses native Zen 5 AVX-512. Full breakdowns, per-matrix timings, mixed-precision FP32 results, and selected-inversion timings are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md), [docs/ALPHA.md](docs/ALPHA.md), and [benches/README.md](benches/README.md).

## Native APIs

### Rust

```rust
use native_hsl::{NativeHslSolver, SolverOptions, SymCscMatrix};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Indefinite 3x3 KKT matrix: [[2, 0, 1], [0, 2, 1], [1, 1, 0]] (lower triangle)
    let mat = SymCscMatrix::from_triplets(3, &[0, 2, 1, 2], &[0, 0, 1, 1], &[2.0, 1.0, 2.0, 1.0])?;

    let mut solver = NativeHslSolver::new(SolverOptions::default());
    solver.analyze(&mat)?;
    let stats = solver.factor(&mat)?;
    let x = solver.solve(&[3.0, 3.0, 2.0])?;  // [1.0, 1.0, 1.0]
    let diag = solver.inv_diag()?;            // diagonal of A^-1

    // Same-pattern refactorization reuses symbolic analysis and workspaces
    solver.refactor_values(&[4.0, 1.0, 4.0, 1.0])?;
    let x2 = solver.solve(&[5.0, 5.0, 2.0])?;
    println!("inertia = {:?}, x2 = {:?}, diag[2] = {}", stats.inertia, x2, diag[2]);
    Ok(())
}
```

### Python (SciPy Drop-In)

After `cargo build --release --offline`, `python/scipy_compat.py` provides `spldlt`, `spsolve_sym`, and `factorized_sym` over `ctypes` (set `NATIVE_HSL_LIB` if the shared library is outside `target/release/`):

```python
import numpy as np
import scipy.sparse as sp
from python.scipy_compat import spldlt, spsolve_sym

A = sp.csc_matrix(([2., 1., 2., 1., 1., 1.], ([0, 2, 1, 2, 0, 1], [0, 0, 1, 1, 2, 2])), shape=(3, 3))
with spldlt(A) as lu:
    x = lu.solve(np.array([3.0, 3.0, 2.0]))
    print("x =", x, "inertia =", lu.inertia, "inv_diag =", lu.inv_diag())
```

### Julia and C / C++

- **Julia:** [adapters/NativeHSL.jl](adapters/NativeHSL.jl) extends `LinearAlgebra.ldlt(Symmetric(A, :L))` (`x = F \ b`, `inertia(F)`); [adapters/MadNLPNativeHSL.jl](adapters/MadNLPNativeHSL.jl) integrates directly with MadNLP.
- **C and C++:** See [docs/c-abi.md](docs/c-abi.md) and [include/native_hsl.h](include/native_hsl.h) for the C ABI, status codes, options struct, and C++20/Eigen3/PETSc/CMake adapters in [adapters/](adapters/).
- **Selected inversion, complex factors & reverse-mode `backward()`:** `inv_diag()` and `selected_inv()` extract inverse entries on the numeric factor pattern for real systems (Rust, C, Python, SciPy; [docs/selected-inversion.md](docs/selected-inversion.md)) and complex symmetric/Hermitian systems in Rust (`ComplexSolver`, 100x-185x faster than repeated RHS solves on 2,500-bus `Y_bus`, alongside blocked SIMD trailing updates 5-7x faster than the prior scalar kernel on large SuiteSparse fronts in single-threaded self-comparisons, `berr <= 1.4e-16`; [src/complex/](src/complex/), [docs/ALPHA.md](docs/ALPHA.md#complex-factors)). Reverse-mode `backward()` computes exact sparse `dL/dA` and `dL/db` reusing cached factors across Rust, C, and Python for both real and complex solves.

## How It Works

$$P \, (D_s A D_s) \, P^T = L \, D \, L^T$$

Native HSL scales the symmetric matrix $A$ by a positive diagonal $D_s$, computes a fill-reducing ordering (AMD, AMF, nested dissection, or automatic selection with deferred matching on zero-diagonal KKT blocks), and factors into unit lower triangular $L$ and 1x1/2x2 block diagonal $D$ using APTP, Bunch-Kaufman, or Rook threshold pivoting. Narrow-treewidth chains automatically use a compact simplicial path; repeated `refactor_values()` calls reuse symbolic analysis, scaling caches, and solve plans.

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
    F --> G["Iterative refinement / selected inversion"]
```

| Module | Role |
|---|---|
| [src/matrix.rs](src/matrix.rs), [src/matrix/](src/matrix/) | CSC and triplet input, Matrix Market I/O, Ruiz and logarithmic saddle-point scaling |
| [src/ordering/](src/ordering/) | AMD, AMF, multilevel nested dissection, and automatic selector |
| [src/symbolic/](src/symbolic/) | Elimination tree, column counts, supernode amalgamation, and assembly maps |
| [src/kernel/](src/kernel/) | Frontal `LDL^T` pivoting and AVX-512, AVX2, AArch64 NEON, and scalar Schur kernels |
| [src/numeric/](src/numeric/) | Multifrontal and compact factorization, selected inversion, batched solves, and refinement |
| [src/complex/](src/complex/) | Blocked FP64 complex symmetric `LDL^T` and Hermitian `LDL^H` solver with SIMD trailing updates |
| [src/parallel/](src/parallel/) | Work-stealing assembly-tree DAG pool with idle-aware nested intra-front parallelism |
| [src/ffi/](src/ffi/), [crates/native-hsl-coinhsl/](crates/native-hsl-coinhsl/) | C ABI handles and CoinHSL Fortran `MA27` / `MA57` drop-in entry points |

</details>

## Build and Test

Requires stable Rust (zero external crate dependencies):

```sh
cargo build --release --offline
cargo test --release --offline
cargo test --release --offline --manifest-path crates/native-hsl-coinhsl/Cargo.toml
```

Run the bundled Matrix Market CLI on the included 6x6 KKT example:

```sh
cargo run --release --offline --bin native-hsl-bench -- benches/sample_kkt_6x6.mtx --threads 1 --repeats 1 --json
```

## Limitations

- **Inertia:** Use default FP64 with `static_reg = 0` when an optimizer relies on exact inertia; mixed precision (`--precision fp32`) and static regularization can alter pivot signs near zero.
- **Singular systems:** With regularization off, the C ABI and Python reject zero pivots at factorization, while the Rust solver and CLI solve consistent singular systems when backward error stays below `1e-6`. Selected inversion requires a nonsingular, unperturbed factor.
- **Conditioning:** Normwise backward error checks how well $x$ satisfies $Ax = b$, not forward error on severely ill-conditioned matrices. Complex numeric kernels are currently Rust-only and single-threaded.

## License and Provenance

Native HSL is source-available under [PolyForm Noncommercial 1.0.0](LICENSE). Contact Hugo Polloli for commercial licensing.

Independent clean-room Rust implementation based on [published algorithms](THIRD_PARTY_NOTICES.md), with no affiliation with STFC or the Harwell Subroutine Library and no HSL code or binaries. The solver, tests, scripts, and documentation were written with AI coding agents.
