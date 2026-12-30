# Third-Party Notices and Algorithmic Citations

## Provenance Statement

`native-hsl` is an independent from-scratch Rust implementation written from published numerical linear algebra literature without referencing or bundling third-party source repositories.

- **Zero third-party source code copied**: No source code, headers, lookup tables, or binary artifacts are copied, translated, or derived from HSL (MA27, MA57, MA97), SPRAL / SSIDS, SuiteSparse (AMD, LDL, CHOLMOD, UMFPACK), METIS / ParMETIS, MUMPS, Intel MKL PARDISO, PARDISO, BLIS, OpenBLAS, Eigen, faer, cuDSS, Ipopt, MadNLP, CasADi, or PETSc.
- **Zero external crate dependencies**: `[dependencies]` in root `Cargo.toml` is empty. The core library (`native_hsl`) and CLI (`native-hsl-bench`) depend solely on the Rust standard library (`std`) and architecture intrinsics (`core::arch`). The companion crate `crates/native-hsl-coinhsl` depends solely on the local path crate `native-hsl`.
- **Interface adapters**:
  - `crates/native-hsl-coinhsl` implements the published Fortran 77 calling conventions of `MA27` and `MA57` cleanly from public documentation, backed exclusively by `native-hsl`. No HSL source code, headers, or libraries are bundled.
  - `adapters/ipopt_native_hsl.cpp` and `adapters/casadi_native_hsl_plugin.cpp` target the public C++ base interfaces of Ipopt (`Ipopt::SymLinearSolverInterface`) and CasADi. No Ipopt or CasADi headers or sources are bundled.
  - `adapters/native_hsl.hpp`, `adapters/eigen_native_hsl.hpp`, and `adapters/petsc_native_hsl.c` target standard C++20/Eigen3 and PETSc public APIs. No Eigen or PETSc source files are bundled.
  - `adapters/NativeHSL.jl` and `adapters/MadNLPNativeHSL.jl` bind the C ABI of `native-hsl` via Julia `ccall` against standard Julia `SparseArrays`/`LinearAlgebra` and `MadNLP.MadCore` interfaces.
  - `python/native_hsl.py` uses only the Python standard library `ctypes` module (with optional runtime interoperability with user-installed `numpy`). `python/scipy_compat.py` wraps `python/native_hsl.py` against user-installed `numpy` and `scipy.sparse`.
- **External benchmark data**: Sparse test matrices from the SuiteSparse Matrix Collection and PGLib-OPF (used for external validation and benchmarking) are not bundled in the `native-hsl` release archive and remain subject to their respective authors' terms.
- **Trademarks**: "HSL" refers to the Harwell Subroutine Library (Science and Technology Facilities Council). `native-hsl` is an independent project and is not affiliated with, endorsed by, or derived from STFC or HSL.

The ARM64 microkernels, complex scalar arithmetic and parts of nested dissection adapt work in the same author's `native-lu` project. This source tree contains the implementations needed to build the solver offline.

## Published Algorithms Implemented

Every algorithmic component in `native-hsl` is an independent implementation based on the peer-reviewed literature listed below.

| Module | Algorithm | Primary Citation(s) |
|---|---|---|
| `src/ordering/amd.rs` | Approximate Minimum Degree (AMD) quotient-graph ordering with element absorption, supervariable detection, and dense-row handling | Amestoy, Davis, Duff (1996, 2004) |
| `src/ordering/amf.rs` | Approximate Minimum Fill (AMF) ordering heuristic | Rothberg, Eisenstat (1998); Amestoy, Davis, Duff (1996) |
| `src/ordering/nd.rs` | Multilevel Nested Dissection with heavy-edge matching and Fiduccia-Mattheyses vertex-separator refinement | George (1973); Karypis, Kumar (1998); Fiduccia, Mattheyses (1982) |
| `src/symbolic/etree.rs` | Disjoint-set elimination tree construction and DFS postordering | Liu (1990) |
| `src/symbolic/etree.rs` | Exact symbolic column counts for Cholesky / LDL^T factors | Gilbert, Ng, Peyton (1994) |
| `src/symbolic/etree.rs`, `src/symbolic/assembly.rs`, `src/numeric/multifrontal.rs` | Multifrontal symmetric indefinite factorization, Duff-Reid 1x1/2x2 threshold pivoting, delayed-pivot propagation, and relaxed supernode amalgamation | Duff, Reid (1983); Duff (2004) |
| `src/kernel/dense_ldlt.rs` | Symmetric indefinite 1x1/2x2 pivoting (Bunch-Kaufman, Rook, and A Posteriori Threshold Pivoting) | Bunch, Kaufman (1977); Ashcraft, Grimes, Lewis (1998); Hogg, Ovtchinnikov, Scott (2016) |
| `src/kernel/gemm_avx512.rs` | Cache-tiled and register-blocked BLAS-3 GEMM / SYRK packing and microkernel structure | Goto, van de Geijn (2008); Van Zee, van de Geijn (2015) |
| `src/numeric/solve.rs`, `src/numeric/fp32.rs` | Iterative refinement, GMRES-IR, mixed-precision FP32/FP64 refinement, and normwise scaled backward error stopping criteria | Carson, Higham (2018); Arioli, Demmel, Duff (1989) |
| `src/matrix.rs` | Symmetric infinity-norm Ruiz equilibration and matching-based scaling preserving matrix inertia | Ruiz (2001); Knight, Ruiz, Ucar (2014); Duff, Koster (2001) |
| `src/matrix/balance.rs` | Logarithmic least squares with matching constraints, expressed as shortest paths on signed variables | Curtis and Reid (1972), Duff and Pralet (2005), Miné, Bertsekas |
| `src/numeric/selected.rs` | Sparse inverse subset recurrence on the numeric assembly tree, with local 1x1 and 2x2 pivot blocks | Takahashi, Fagan and Chin (1973), Erisman and Tinney (1975), SelInv and PSelInv |
| `src/symbolic/matching.rs` | Grouping strongly coupled entries before ordering the quotient graph | Hogg, Scott and Thorne (2017) |
| `src/complex/` | Symmetric and Hermitian pivoted factorization, scaled complex division | Bunch and Kaufman (1977), Baudin and Smith (2012) |
| `src/kernel/gemm_neon.rs` | Blocked FP32 and FP64 rank updates with ARM64 FMLS instructions | ARM ACLE, BLIS |

## Full Bibliography

1. **Amestoy-Davis-Duff AMD (1996, 2004) and AMF (1998)**
   - P. R. Amestoy, T. A. Davis, and I. S. Duff, "An Approximate Minimum Degree Ordering Algorithm," *SIAM Journal on Matrix Analysis and Applications*, vol. 17, no. 4, pp. 886-905, 1996. DOI: `10.1137/S0895479894278952`.
   - P. R. Amestoy, T. A. Davis, and I. S. Duff, "Algorithm 837: AMD, an Approximate Minimum Degree Ordering Algorithm," *ACM Transactions on Mathematical Software*, vol. 30, no. 3, pp. 381-388, 2004. DOI: `10.1145/1024074.1024081`.
   - E. Rothberg and S. C. Eisenstat, "Node Selection Strategies for Bottom-Up Sparse Matrix Ordering," *SIAM Journal on Matrix Analysis and Applications*, vol. 19, no. 3, pp. 682-695, 1998. DOI: `10.1137/S0895479896302692`.

2. **Nested Dissection, Multilevel Partitioning, and FM Refinement (1973, 1982, 1998)**
   - A. George, "Nested Dissection of a Regular Finite Element Mesh," *SIAM Journal on Numerical Analysis*, vol. 10, no. 2, pp. 345-363, 1973. DOI: `10.1137/0710032`.
   - C. M. Fiduccia and R. M. Mattheyses, "A Linear-Time Heuristic for Improving Network Partitions," *Proceedings of the 19th Design Automation Conference (DAC)*, pp. 175-181, 1982. DOI: `10.1109/DAC.1982.1585498`.
   - G. Karypis and V. Kumar, "A Fast and High Quality Multilevel Scheme for Partitioning Irregular Graphs," *SIAM Journal on Scientific Computing*, vol. 20, no. 1, pp. 359-392, 1998. DOI: `10.1137/S1064827595287997`.

3. **Liu Elimination Trees (1990)**
   - J. W. H. Liu, "The Role of Elimination Trees in Sparse Factorization," *SIAM Journal on Matrix Analysis and Applications*, vol. 11, no. 1, pp. 134-172, 1990. DOI: `10.1137/0611010`.

4. **Gilbert-Ng-Peyton Column Counts (1994)**
   - J. R. Gilbert, E. G. Ng, and B. W. Peyton, "An Efficient Algorithm to Compute Row and Column Counts for Sparse Cholesky Factorization," *SIAM Journal on Matrix Analysis and Applications*, vol. 15, no. 4, pp. 1075-1091, 1994. DOI: `10.1137/S0895479892236921`.

5. **Duff-Reid Multifrontal Symmetric Indefinite Factorization (1983, 2004)**
   - I. S. Duff and J. K. Reid, "The Multifrontal Solution of Indefinite Sparse Symmetric Linear Equations," *ACM Transactions on Mathematical Software*, vol. 9, no. 3, pp. 302-325, 1983. DOI: `10.1145/356044.356047`.
   - I. S. Duff, "MA57 - A Code for the Solution of Sparse Symmetric Definite and Indefinite Systems," *ACM Transactions on Mathematical Software*, vol. 30, no. 2, pp. 118-144, 2004. DOI: `10.1145/992200.992202`.

6. **Symmetric Indefinite Dense Pivoting: Bunch-Kaufman (1977), Rook (1998), and Hogg-Ovtchinnikov-Scott APTP (2016)**
   - J. R. Bunch and L. Kaufman, "Some Stable Methods for Calculating Inertia and Solving Symmetric Linear Systems," *Mathematics of Computation*, vol. 31, no. 137, pp. 163-179, 1977. DOI: `10.1090/S0025-5718-1977-0428694-0`.
   - C. Ashcraft, R. G. Grimes, and J. G. Lewis, "Accurate Symmetric Indefinite Linear Equation Solvers," *SIAM Journal on Matrix Analysis and Applications*, vol. 20, no. 2, pp. 513-561, 1998. DOI: `10.1137/S0895479896296921`.
   - J. D. Hogg, E. Ovtchinnikov, and J. A. Scott, "A Sparse Symmetric Indefinite Direct Solver for GPU Architectures," *ACM Transactions on Mathematical Software*, vol. 42, no. 1, Article 1, pp. 1-25, 2016. DOI: `10.1145/2756548`.

7. **Carson-Higham GMRES-IR and Sparse Backward Error (1989, 2018)**
   - E. Carson and N. J. Higham, "Accelerating the Solution of Linear Systems by Iterative Refinement in Three Precisions," *SIAM Journal on Scientific Computing*, vol. 40, no. 2, pp. A817-A847, 2018. DOI: `10.1137/17M1140819`.
   - M. Arioli, J. W. Demmel, and I. S. Duff, "Solving Sparse Linear Systems with Sparse Backward Error," *SIAM Journal on Matrix Analysis and Applications*, vol. 10, no. 2, pp. 165-190, 1989. DOI: `10.1137/0610013`.

8. **Equilibration and matching**
   - A. R. Curtis and J. K. Reid, [On the Automatic Scaling of Matrices for Gaussian Elimination](https://academic.oup.com/imamat/article-abstract/10/1/118/724229), 1972.
   - I. S. Duff and S. Pralet, [Strategies for Scaling and Pivoting for Sparse Symmetric Indefinite Problems](https://epubs.siam.org/doi/10.1137/04061043X), 2005.
   - D. P. Bertsekas, [The Auction Algorithm for Assignment and Other Network Flow Problems](https://web.mit.edu/dimitrib/www/Auction_Interfaces_Published.pdf). Bounded bidding provides initial duals for a shortest-path assignment.
   - A. Miné, [The Octagon Abstract Domain](https://arxiv.org/abs/cs/0703084). The signed-variable constraints give a graph of difference bounds.
   - D. Ruiz, "A Scaling Algorithm to Equilibrate Both Rows and Columns Norms in Matrices," Technical Report RAL-TR-2001-034, Rutherford Appleton Laboratory, 2001.
   - I. S. Duff and J. Koster, "On Algorithms for Permuting Large Entries to the Diagonal of a Sparse Matrix," *SIAM Journal on Matrix Analysis and Applications*, vol. 22, no. 4, pp. 973-996, 2001. DOI: `10.1137/S0895479899358443`.
   - P. A. Knight, D. Ruiz, and B. Ucar, "A Symmetry Preserving Algorithm for Matrix Scaling," *SIAM Journal on Matrix Analysis and Applications*, vol. 35, no. 3, pp. 931-955, 2014. DOI: `10.1137/110825753`.

9. **Cache-Blocked GEMM / SYRK Architecture (2008, 2015)**
   - K. Goto and R. A. van de Geijn, "Anatomy of High-Performance Matrix Multiplication," *ACM Transactions on Mathematical Software*, vol. 34, no. 3, Article 12, 2008. DOI: `10.1145/1356052.1356053`.
   - F. G. Van Zee and R. A. van de Geijn, "BLIS: A Framework for Rapidly Instantiating BLAS Functionality," *ACM Transactions on Mathematical Software*, vol. 41, no. 3, Article 14, 2015. DOI: `10.1145/2764454`.

10. **Sparse inverse subsets**
    - K. Takahashi, J. Fagan and M. Chin, "Formation of a Sparse Bus Impedance Matrix and Its Application to Short Circuit Study," 8th PICA Conference, 1973. The [PSelInv bibliography](https://math.berkeley.edu/~linlin/publications/PSelInvSym.pdf#page=28) records the original proceedings reference.
    - A. M. Erisman and W. F. Tinney, [On Computing Certain Elements of the Inverse of a Sparse Matrix](https://doi.org/10.1145/360680.360704), 1975.
    - [SelInv](https://web.stanford.edu/~lexing/diagex.pdf) develops the supernodal recurrence. [PSelInv for symmetric matrices](https://math.berkeley.edu/~linlin/publications/PSelInvSym.pdf) describes the dependencies between supernodes. The [tree communication study](https://math.berkeley.edu/~linlin/publications/PSelInvTree.pdf) considers a distributed-memory implementation.

11. **Matching and pivoting**
    - A. L. Dulmage and N. S. Mendelsohn, [Coverings of Bipartite Graphs](https://doi.org/10.4153/CJM-1958-052-0), 1958. [HSL MC79](https://www.hsl.rl.ac.uk/catalogue/hsl_mc79.html) documents this decomposition for sparse matrices.
    - J. E. Hopcroft and R. M. Karp, [An $n^{5/2}$ Algorithm for Maximum Matchings in Bipartite Graphs](https://doi.org/10.1137/0202019), 1973.
    - [Numerically Aware Orderings for Sparse Symmetric Indefinite Linear Systems](https://www.numerical.rl.ac.uk/media/people/jennifer-scott/HoggScottThorne_TOMS_2017.pdf) and [Pivoting Strategies for Tough Sparse Indefinite Systems](https://www.numerical.rl.ac.uk/media/people/jennifer-scott/HoggScot2013_TOMS.pdf) discuss ordering and delayed pivots.
    - [A New Sparse Symmetric Indefinite Solver Using A Posteriori Threshold Pivoting](https://epubs.stfc.ac.uk/manifestation/40018271/RAL-TR-2018-012.pdf) describes checking a candidate panel after factorization.

12. **Implementation references**
    - M. Baudin and R. L. Smith, [A Robust Complex Division in Scilab](https://arxiv.org/abs/1210.4539), 2012. The complex scalar division path treats extreme exponents separately.
    - [Arm NEON intrinsics reference](https://documentation-service.arm.com/static/5f22a92af3ce30357bc292f9) documents the fused multiply-subtract operations used by the AArch64 kernels.
