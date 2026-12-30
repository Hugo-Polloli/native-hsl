# Native HSL 2.0 Technical Notes

Technical design, paired measurements against 1.0.1, and numerical verification for selected inversion, saddle-point scaling, structural rank guards, complex factors, and AArch64 NEON kernels. The [benchmark guide](../benches/README.md) lists all inputs, reproduction scripts, and CSV tables.

## Paired measurements

Both builds used the Windows MSVC release profile with Rust 1.100.0 on a Windows 11 Pro desktop (Ryzen 7 9800X3D, 64 GB RAM, AVX-512). Each ratio divides the 1.0.1 time by the 2.0 time (above `1.0x` favors 2.0); geometric means weight cases equally, while summed ratios divide summed case medians.

### SuiteSparse

The [24-matrix comparison](../benches/paired_24_alpha.csv) measures the core 2.0 kernel improvements prior to deferred matching and pivot-threshold updates, using two solver threads. In each of three rounds, the two executables ran in alternating order per matrix (one warmup, three measured repetitions per phase). Both builds had to reach finite backward error `<= 1e-10` in every round.

| Operation | 1.0.1 sum (ms) | Alpha sum (ms) | Geometric mean | Summed ratio | Alpha faster |
|---|---:|---:|---:|---:|---:|
| Analysis | 3141.97 | 2436.87 | 1.374x | 1.289x | 22/24 |
| Factorization | 13297.09 | 9688.69 | 1.024x | 1.372x | 14/24 |
| One solve | 215.60 | 211.19 | 1.086x | 1.021x | 13/24 |
| Total | 16692.01 | 12342.32 | 1.222x | 1.352x | 23/24 |

Requiring equal inertia in each pair retains 24 cases with a 1.222x geometric mean for total time. Requiring a single inertia across all six runs, zero nullity and relative solution error below `1e-5` on each run retains 19 cases with a 1.256x geometric mean.

Analysis accounts for much of the improvement. On `c-64` it fell from 100.34 to 16.54 ms. On `bratu3d` delayed pivots fell from 23,408 to zero and the total fell from 289.30 to 115.66 ms. The slower case was `Chem97ZtZ` at 0.889 ms, up from 0.762 ms. The summed ratio is sensitive to `sparsine`, which accounts for 12.42 of the original 16.69 seconds.

Factorization alone was slower on ten matrices. On `dawson5` the new automatic order increased factor storage from 4,403,846 to 5,703,703 entries. Analysis fell from 184.62 to 36.78 ms, but factorization rose from 29.86 to 42.04 ms. A workload that analyzes once and factors many times can therefore favor a different order.

The eight-thread [124-pair comparison](../benches/results_150_v20.csv) against Intel MKL PARDISO gives 1.575x under that protocol; the paired table above compares the two native builds directly.

#### Inertia and forward error

The [independent check](../benches/check_kkt.py) partitions the indices into those with nonzero diagonal and the remaining $q$ indices. When the second block has no internal edges,

$$
 A=\begin{pmatrix}H&B\\ B^T&0\end{pmatrix}.
$$

Let $r$ be the rank of $B$. A nonsingular $r$ by $r$ minor selects a principal submatrix of order $2r$. A change of basis reduces its coupling to the identity, and a shear removes the remaining diagonal block. The reduced matrix has $r$ positive and $r$ negative eigenvalues. By interlacing, each sign count of $A$ is at least $r$. The null space of $B$ gives at least $q-r$ zeros. Lower and upper bounds on $r$ therefore bound the signs and nullity respectively.

[Exact elimination](../benches/flagship_checks_alpha.csv) proves full column rank on all 11 applicable nonempty blocks. On `boyd1`, a 72-row sample proves rank 18 of the 93,261 by 18 coupling. On `bratu3d` the second block has 163,990 nonzeros and this argument does not apply. The other 12 matrices have no zero diagonal entries. The sign counts satisfy the bounds in single-thread and two-thread runs. The bounds cannot certify all the counts.

A small backward error need not imply a small forward error. The exact integer evaluation of $\|A\|_\infty\|x\|_\infty/\|Ax\|_\infty$ on a test vector gives a lower bound of $4.40\times10^{27}$ on the condition number of `ncvxqp1`. The relative solution error exceeded the cutoff for `t2dal_a`, `ncvxqp1`, `cvxqp3`, `stokes128` and `ncvxqp3`. On `ncvxqp1` the largest relative error across rounds fell from 1,139 to 19.6. Both are too large for a reliable forward solution.

### Repeated KKT solves

The [refactor driver](../benches/paired_refactor_alpha.csv) measures the initial alpha on one thread. Its nine sequences cover three KKT families at orders 384, 1,536 and 6,144 with 50 coefficient changes each. It excludes the first analysis, factorization and solve. Each build has five repetitions per sequence with alternating execution order. Each step checks the inertia and backward error. Total time is the sum of refactor and solve times within a repetition.

| Operation | 1.0.1 sum (ms) | Alpha sum (ms) | Geometric mean | Summed ratio | Alpha faster |
|---|---:|---:|---:|---:|---:|
| Refactor | 309.54 | 183.00 | 1.787x | 1.691x | 9/9 |
| Solve | 38.41 | 33.76 | 1.200x | 1.138x | 9/9 |
| Total | 347.89 | 216.69 | 1.697x | 1.605x | 9/9 |

### Changing values and IPOPT

The [one-thread refactor comparison](../benches/changing_values_alpha.csv) tests the revised ordering and scaling on the same 24 matrices plus ten power flow matrices. Each step multiplies each original coefficient by an independent uniform factor in $[1,1+e]$ for $e=0.001$ or $0.1$. Both drivers store all diagonal positions. Rust analyzes the original values and uses a pivot threshold of 0.01. The MA57 DLL analyzes the pattern and uses $10^{-8}$ with automatic scaling. Each driver gives the same inputs to both builds. Times are medians of five refactors after two warmups, except for `sparsine` with one warmup and one timed step. Entry and delay counts describe the last step. MA57 histograms count each combination of status, negative pivots and rank across all steps.

On `brainpc2`, Rust refactor time goes from 8.65 to 8.04 ms at 0.1% and from 8.23 to 8.15 ms at 10%. On the original unperturbed inputs, both builds store 4,403,846 entries for `dawson5` and 1,594,303 for `TSOPF_FS_b39_c7` at one and two threads. With changing values the Rust factors for `dawson5` grow by 33 and 84 entries. For `TSOPF_FS_b39_c7`, Rust saves 1,630 and 5,853 entries while MA57 adds 2,332 and 314. MA57 reports identical status, negative count and rank histograms on all 68 pairs.

On `TSOPF_FS_b162_c1`, the five-step MA57 medians fall from 130.28 to 22.68 ms at 0.1% and from 111.24 to 15.45 ms at 10%. A [longer run](../benches/ma57_b162_alpha.csv) pins each DLL to the same logical processor and times 51 refactors after two warmups. The medians fall from 103.90 to 12.27 ms and from 101.89 to 12.62 ms. On `TSC_OPF_1047` the five-step medians fall from 643.26 to 168.45 ms and from 640.76 to 191.41 ms.

In the [42-problem IPOPT run](../benches/ipopt_alpha.csv), both builds converge on every problem with one MA57 thread and automatic scaling. The largest objective difference divided by the larger of one and the two absolute objectives is $2.06\times10^{-9}$. Iteration counts fall on three problems and stay the same on 39. The geometric mean wall-time ratio is 1.006x with 19 wins. Summed wall time rises from 49.34 to 56.61 seconds. This single paired run overlaps other CPU work.

### Inverse queries

The [inverse driver](../benches/selected_inverse_alpha.csv) rotates three queries on the same FP64 factor with refinement off. Times are medians of five queries. Blocked identity solves provide the reference. The diagonal and selected queries return only the requested entries. The reference computes every column.

| Order | Threads | Lower entries | Diagonal (ms) | Selected (ms) | Identity solves (ms) | Identity / diagonal | Identity / selected |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 19,262 | 0.257 | 0.621 | 3.769 | 14.66x | 6.07x |
| 2,048 | 1 | 119,192 | 1.399 | 3.211 | 68.042 | 48.64x | 21.19x |
| 4,608 | 1 | 322,910 | 2.917 | 7.650 | 314.511 | 107.81x | 41.11x |
| 512 | 2 | 19,262 | 0.208 | 0.506 | 3.053 | 14.64x | 6.04x |
| 2,048 | 2 | 119,192 | 0.950 | 2.257 | 60.534 | 63.71x | 26.81x |
| 4,608 | 2 | 322,910 | 3.993 | 7.183 | 247.048 | 61.87x | 34.40x |

The largest grid favored one thread for the diagonal. On two threads, the diagonal took 3.99 ms and the full selected subset took 7.18 ms. The identity reference took 247.05 ms. This comparison measures the cost of computing only the requested entries on the same factors.

## Selected inversion

The real solver stores a factorization of $P S A S P^T = L D L^T$. The permutation $P$ includes the symbolic order, local interchanges and delayed pivots. $S$ is a positive diagonal scale. Write $Z=(P S A S P^T)^{-1}$. The code returns entries of $S P^T Z P S$.

A numeric panel has pivot columns $P_0$ and a trailing row set $T$. Use $B=L_{P_0P_0}$ and $C=L_{TP_0}$. Once $Z_{TT}$ is known, the block equations are

$$
 X B = -Z_{TT} C,\qquad
 Z_{P_0P_0} = B^{-T}D_{P_0}^{-1}B^{-1} - X^T C B^{-1},
 \qquad X=Z_{TP_0}.
$$

The implementation never forms a general triangular inverse. It multiplies the trailing block by $C$, solves from the right, and seeds the lower triangle with $D_{P_0}^{-1}-X^T C$. A backward substitution follows from the lower triangle of $ZL=L^{-T}D^{-1}$. The off-diagonal of an inverse 2x2 pivot belongs in that seed even though the corresponding multiplier in $L$ is zero. For 2x2 solves and inversions the common scale is an exact power of two, including one. If an entry or scaled right-hand side would make a product lose range, the two products carry separate binary exponents until their difference is formed. A compensated difference handles cancellation in the determinant and in each solution numerator. A tile boundary moves to keep a pair together.

The elimination tree is traversed from roots to leaves. A child receives the submatrix indexed by its actual trailing rows. This step uses both the final row order and columns delayed into its parent. A missing row is an error. Subtrees can run independently once their parent inverse front is available. The final consumer can recycle the parent's allocation. Large individual updates also use parallel matrix products. Both storage formats use the same recurrence.

Each query is a separate traversal. The diagonal path retains no sparse output. It still computes the off-diagonal terms needed by the recurrence. The sparse path counts entries and writes directly into lower CSC columns before sorting. Working storage depends on the active inverse fronts, with a square buffer for each live clique. Dense separators can therefore make diagonal extraction expensive. A dense root can require quadratic space.

### Accuracy and rank

The recurrence is exact in exact arithmetic. The implementation uses FP64. Selected entries can have substantial forward error on ill-conditioned systems, even when solving one particular right-hand side gives small backward error. The solver rejects detected zero pivots, static perturbations and nonfinite inverse entries. If the factor uses mixed precision or a pivot threshold below 0.01, the first inverse request performs a fresh FP64 factorization at a threshold of at least 0.01. This also applies to a C size query. Solves and statistics use the new factor until the next ordinary factorization, which uses the original options. The pivot order and selected pattern can change.

With the cancellation test enabled, the implementation also screens for sensitivity to a single input coefficient. Perturbing one entry $a_{ij}$ by $t$ gives a determinant ratio $1+tZ_{ij}$ in scaled coordinates. Perturbing both positions of a mirrored pair gives $(1+tZ_{ij})^2-t^2Z_{ii}Z_{jj}$. A real root of either expression within 16 machine epsilons of that coefficient in relative terms gives a numerical failure at the default tolerance. The single-entry check remains active for opposite diagonal signs, where a small perturbation can split a double root. The check sees intermediate off-diagonal values even during a diagonal request. This is a local sensitivity test. It cannot certify the numerical rank of every matrix. Disabling the pivot tolerance also disables this screen.

The [Rust tests](../tests/selected.rs) compare with an independent pivoted dense Gauss-Jordan implementation, including mixed 1x1 and 2x2 panels, delays, changes of order and refactoring. The [example](../examples/selected_inverse.rs) checks every stored entry against blocked identity solves using the same factors. This tests the inverse traversal and output mapping. It cannot detect all errors in the factors.

#### Independent checks

The dense oracle ran in the Windows release build. Errors below are absolute, with the Euclidean norm for the full inverse diagonal and the maximum for individual entries.

| Cases | Comparisons | Largest diagonal error | Largest selected entry error |
|---|---:|---:|---:|
| All dense comparisons | 31 | 2.083e-15 | 1.333e-15 |
| Order 128, 64 pairs and 118 delayed pivots | 4 | 2.515e-17 | 1.111e-15 |
| Order 137, 68 pairs with a panel boundary | 1 | 1.111e-16 | 4.441e-16 |

The [constrained spatial example](../examples/grid_covariance.py) uses a periodic grid with $s^2$ sites. Let $Q$ be its weighted Laplacian and $e$ the constant vector with entries $1/s$. The intrinsic field has an unpenalized constant mode. Imposing $e^T x=0$ gives

$$
A = \begin{pmatrix} Q & e \\ e^T & 0 \end{pmatrix},
\qquad
A^{-1}=\begin{pmatrix} Q^+ & e \\ e^T & 0 \end{pmatrix}.
$$

The covariance is $Q^+$ on the constrained subspace. The last row and column refer to the multiplier. An independent cosine sum uses the reciprocal of each nonzero eigenvalue $4w_x\sin^2(\pi k/s)+4w_y\sin^2(\pi l/s)$. The example verifies every stored entry and the entire diagonal after a factorization with equal weights and a value-only refactor with weights $0.25,3$. It also checks the returned pattern contains every original edge.

On two threads the following errors include the multiplier. The entries column counts the stored lower triangle after the value-only refactor. The diagonal norm is absolute and unnormalized.

| Grid side | Order | Equal weights, diagonal L2 | Unequal weights, diagonal L2 | Unequal weights, maximum entry error | Entries |
|---:|---:|---:|---:|---:|---:|
| 32 | 1,025 | 4.74e-15 | 9.66e-14 | 4.44e-15 | 28,147 |
| 64 | 4,097 | 1.78e-14 | 1.01e-12 | 1.87e-14 | 151,177 |
| 96 | 9,217 | 3.99e-14 | 3.14e-12 | 3.71e-14 | 395,507 |
| 128 | 16,385 | 7.18e-14 | 7.54e-12 | 6.33e-14 | 780,878 |

On the largest unequal-weight grid most diagonal errors have the same sign. The diagonal L2 error grows past `1e-12` even though every entry is within `6.4e-14` of the cosine sum. The small dense-oracle result applies to those test matrices. Accuracy on a new problem depends on conditioning and scale.

The [sparse checks](../benches/selected_checks_alpha.csv) cover the 60 inputs of order at most 5,000 in the extended manifest. These are counts of files. The different headers of `Oberwolfach/t2dal` and `Oberwolfach/t2dal_a` describe identical numerical matrices. The one-thread and two-thread runs returned identical recorded errors, counts and statuses on all 240 paired checks. The table counts each input once per threshold. For each successful inverse, [the checker](../benches/check_selected.py) compares up to five columns with SuperLU solves refined using 65-digit decimal residuals. Every reference column used here had absolute residual below `1e-40`. The two methods within each pivot threshold use the same columns. Two indices target the largest absolute and scaled errors in the diagonal of the product of the original matrix and the refined inverse.

| Pivot threshold | Inverses checked | With 2x2 pivots | With delays | Distinct entries checked | Median column error | Worst column error | Worst scaled product error |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.01 | 53 | 30 | 27 | 40,274 | 5.48e-13 | 7.61e-7 | 1.23e-10 |
| 0.5 | 53 | 43 | 41 | 42,897 | 1.33e-13 | 9.47e-7 | 7.67e-12 |

The checker verifies that each stored lower input slot is in the inverse pattern, including explicit zeros. At threshold 0.01 the 53 inverses store 7,553,877 lower entries. The 40,331 column comparisons cover 40,274 distinct lower entries because a symmetric pair can appear in two sampled columns. At 0.5 there are 8,334,459 stored entries and 42,944 comparisons covering 42,897 distinct entries.

Column error is the largest absolute difference divided by the largest reference magnitude on the stored subset of that column. The table uses the worst sampled column per matrix with default refinement. Product error covers every row, dividing the absolute diagonal residual by one plus the sum of absolute products for that row. The largest column error at both thresholds occurred on `FIDAP/ex33`. The largest scaled product error occurred on `TSOPF/TSOPF_FS_b9_c1`. The six cases reported singular at both thresholds were `saylr3`, `ex32`, `netscience`, `bcsstm13`, `laser` and `ex12`. The solver declined `t2dal_bci` with numerical failure at 0.01 and singularity at 0.5.

For each file the checker also reports a lower bound on the infinity-norm condition number. For any nonzero vector $x$,

$$
\kappa_\infty(A) \ge \frac{\lVert A\rVert_\infty \lVert x\rVert_\infty}{\lVert Ax\rVert_\infty}.
$$

It tries a constant vector and, when possible, the result of eight inverse iterations with SuperLU. The input coefficients and each trial vector are separately multiplied by a common power of two to give exact integers. The ratio is unchanged. The numerator and denominator are accumulated as integers before rounding the quotient down. A solver error in the choice of vector can weaken the bound, but the bound still applies to that vector. The resulting lower bounds are $9.60\times10^{12}$ for `FIDAP/ex33`, $8.85\times10^{15}$ for `Boeing/crystk01` and $2.20\times10^{16}$ for `Oberwolfach/t2dal_bci`. The last bound follows from the constant vector alone. These bounds concern the full matrix in its original units. They do not predict the relative error of an individual entry.

On `Boeing/crystk01`, the maximum sampled column error fell from 8.04e-3 to 1.46e-11 at 0.01 and from 8.80e-3 to 2.38e-13 at 0.5. At 0.5 the largest absolute product error was 3.56e-3, with scaled error below 2.66e-15. The distinction matters because a single row can contain products of opposite signs above 1e11.

#### Optional refinement of a separated contribution

A low backward error of the original solve can coexist with poor accuracy in a few inverse columns. When `max_ir_steps` is positive, either real inverse query can check for this case. Zero selects the plain recurrence. The step count still limits ordinary solve refinement. The inverse check has its own fixed work limits.

Write $M$ for the matrix represented by the factors in the original coordinates. For a small set of indices $C$, let $F$ be the complement, $W=M^{-1}[:,C]$ and $H=W[C,:]$. Whenever the blocks are invertible, the Schur complement identity is

$$
 M^{-1} = W H^{-1} W^T + \operatorname{embed}_{FF}((M_{FF})^{-1}).
$$

The implementation factors the first term into signed outer products $\sum_k s_k u_k u_k^T$. It recomputes those directions from separately refined solves of $A v = e_j$, using two passes of signed orthogonalization in the bilinear form of $A$. With normalized columns $v_k$ the entry update is $\sum_k s_k(v_{ik}v_{jk}-u_{ik}u_{jk})$. It is zero for exact factors in exact arithmetic. The complementary inverse is left as computed by the recurrence. This is a finite-precision correction, with no global guarantee on forward error.

The trigger is $2^{30} \le \max_i |A_{ii} Z_{ii}| < 2^{45}$, where $Z$ is now the original-order inverse estimate. Every input diagonal must be nonzero. Put $R_{ii} = 1/\sqrt{|A_{ii}|}$, independent of the scaling used for the factorization. The pass is disabled if any $|(R A R)_{ij}|>1024$, so it also skips dual diagonals that are tiny compared with their couplings. The score on the remaining diagonal must fall below $2^{16}$ after at most eight directions, without excessive growth. Further checks reject disagreement on a pivot, a sign change, or a large change in energy.

Before refining any direction, the solver checks the signs on the complement. In exact arithmetic $H$ is the inverse of the Schur complement of $M_{FF}$. The congruence underlying block elimination gives

$$
 \operatorname{inertia}(M) = \operatorname{inertia}(M_{FF}) + \operatorname{inertia}(H).
$$

The implementation subtracts the signs of the deflated anchor pivots from the factor inertia. Inconsistent counts or both signs remaining cause it to skip refinement. For a definite complement every inverse entry is bounded in magnitude by the geometric mean of the corresponding diagonal magnitudes. This is why the diagonal screen can be useful there. In an indefinite complement, large contributions from eigenvalues of opposite sign can cancel on the diagonal. The test uses computed signs and cannot certify the rank of the original matrix.

Each direction needs a distinct validation column outside $C$ with appreciable support relative to its own anchor and the other directions. A two-part iterate and compensated residuals check both sets of columns. Each must reach $\lVert R(e_j-Ax)\rVert_\infty/R_{jj} \le 128\epsilon$ within eight corrections. Predicted changes must improve the maximum error of every validation column by a factor of four up to a rounding allowance. A separate test checks whether removing the individual direction would hurt at least one entry of that column. This avoids crediting one direction with an improvement that belongs to another. A failed column check discards the correction. The algorithm also skips this optional pass when its vector storage estimate exceeds 128 MiB.

An entry can be small even if its two rows carry large contributions. Rounding in an earlier direction can also leak into a later direction when the anchors have overlapping support. Define the strictly lower triangular matrix $C_{\mathrm{abs}}$ by

$$
 c_{kl}=\max\left(\left|\frac{u_{q_k l}}{u_{q_k k}}\right|,\left|\frac{v_{q_k l}}{v_{q_k k}}\right|\right),\qquad l<k.
$$

Here $q_k$ is the anchor of direction $k$. For coordinate $i$ let $w_k=\operatorname{hypot}(u_{ik},v_{ik})$ and $b_i=\|w\|_2$. Forward substitution gives an estimate of the additional rounding amplification,

$$
 e_i=\left\|\left((I-C_{\mathrm{abs}})^{-1}(I+C_{\mathrm{abs}})-I\right)w\right\|_2 .
$$

This estimates propagation through the triangular deflation. It cannot bound the initial solve error. The solver declines the entire change if any $e_i\sqrt{\epsilon}> b_i$. Otherwise put $B_{ij}=b_i b_j+e_i b_j+b_i e_j$. It retains $Z_{ij}$ if the proposed change is at most $128\epsilon\, B_{ij}$ in magnitude. This heuristic includes a rounding allowance for the eight signed differences of products. Validation also checks a proposed change on a zero in a validation column. Spurious changes there can signal an error on the same row of another column.

The magnitude of the original entry alone is a poor test. For instance, take a leading block $b I_3$ and two columns $(1,k,0)^T$ and $(1,0,k)^T$. Give the trailing block off-diagonal $c=\operatorname{fl}(1/b)$. Its Schur complement has off-diagonal $c-1/b$, which can round to zero in elimination. A tiny nonzero Schur coupling can determine a large inverse entry. The [regression test](../tests/selected.rs) evaluates the two-by-two Schur complement by fused multiply-add before inversion. It includes a case where leaving only the off-diagonal unchanged gave $|\operatorname{diag}(AZ)-1|$ above 300,000.

The triangular solve itself can lose a component through cancellation. Rows whose total squared mode amplitudes, scaled by the absolute input diagonal, are at most $64\epsilon$ keep their original entries. The only exception is a single direction with a resolved fourfold improvement on that particular row of its validation column. One regression uses a 12 by 12 positive definite matrix with two overlapping directions. Both large diagonal values must improve, while a known off-diagonal entry must stay at 1. Without this guard the off-diagonal changed by about $9.77 \times 10^{-4}$.

Even for a definite complement a bound on the largest diagonal can underestimate the spectral norm by a factor of the matrix order. The holdouts sample columns and do not test every entry. A small component can still be lost to cancellation even when the largest entries and all diagonal products agree closely. For a critical off-diagonal entry on an ill-conditioned matrix, check the corresponding column with an independent, higher-precision residual.

### Method comparisons

| Method | Use in this project | Limitation |
|---|---|---|
| [Takahashi recurrence and Erisman-Tinney](https://doi.org/10.1145/360680.360704) | Backward dependencies on the filled graph | A scalar implementation misses dense matrix products |
| [SelInv](https://web.stanford.edu/~lexing/diagex.pdf) and [PSelInv](https://math.berkeley.edu/~linlin/publications/PSelInvSym.pdf) | Supernode updates and dependencies between panels | This implementation uses a shared-memory pool and no MPI |
| [Sparse inverse entries via solves](https://epubs.stfc.ac.uk/manifestation/8692/RAL-P-2012-008.pdf) | Blocked identity solves are a useful check and a practical option for a few arbitrary columns | Full diagonal recovery this way requires all columns |
| Stochastic diagonal estimation | Outside the alpha API | A sampled estimate has sampling error and does not provide the requested exact subset |

### Sparse direct solvers

These are algorithm and interface comparisons. The timing tables identify the libraries actually run.

| Solver | Relevant design | Decision for this alpha |
|---|---|---|
| [HSL MA57](https://www.hsl.rl.ac.uk/catalogue/ma57.html) | Multifrontal elimination, optional symmetric MC64 scaling and a static pivot option that bounds fill | Retain the real MA57 entry points. Retest numerical pivot choices on each factorization. Reject inverse queries for statically perturbed factors. |
| [HSL MA86](https://www.hsl.rl.ac.uk/catalogue/hsl_ma86.html) | OpenMP, an externally supplied ordering, 1x1 and 2x2 blocks for symmetric and Hermitian problems | Share ordering and symbolic analysis across real and complex modes. The complex numeric phase in this build is serial. |
| [HSL MA97](https://www.hsl.rl.ac.uk/catalogue/hsl_ma97.html) | Separate definite and indefinite forms and a design goal of bitwise agreement across thread counts | Compare single-thread and multithread results directly. The observed agreement on the inverse checks is specific to those inputs and builds. |
| [SPRAL SSIDS](https://ralna.github.io/spral/_build/html/C/ssids.html) | A failed speculative pivot can force a node restart in aggressive mode. Block mode confines recomputation to a block column. | Stage a checked tile on eligible fronts, then commit it or run the ordinary pivot search on untouched data. |
| [MUMPS](https://mumps-solver.org/index.php?page=home) | Distributed multifrontal solver with symmetric 2x2 pivots. The [inverse interface](https://mumps-solver.org/doc/userguide_5.8.2.pdf#page=56) takes requested coordinates. | Use the actual filled pattern for the complete inverse subset. A few unrelated positions can be obtained from ordinary solves. |
| [Intel oneMKL PARDISO](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-c/2026-0/pardiso-iparm-parameter.html) | Matching, scaling, pivot perturbation and refinement affect the interpretation of residuals and inertia | Record the settings and perturbed pivot counts. Compare both defaults and matching with scaling on the 24-matrix corpus. |

## Ordering, pivots and workspaces

The default real solver keeps dynamic threshold tests for both pivot sizes. A successful previous iteration supplies hints. Neither matching nor unchanged inertia authorizes a pivot without a new test. For a symbolic tree with no delays on either factor, a solve plan can retain the same eliminated row sets across local interchanges. When a delay invalidates those sets the solver rebuilds the plan.

| Candidate | Decision | Evidence or guard |
|---|---|---|
| Natural ordering for narrow bands | Use when the fill screen passes | A 64-bit mask tracks the later neighbors of each column and passes the induced clique to its first later neighbor. Reject large predicted fill. |
| Geometric cuts on complete rectangular grids | Use only after checking every edge | A missing edge or an extra coupling invalidates the geometric model. The generated order still goes through ordinary symbolic analysis. |
| [Numerically aware ordering](https://www.numerical.rl.ac.uk/media/people/jennifer-scott/HoggScottThorne_TOMS_2017.pdf) | Compare a matched quotient ordering on strongly coupled zero-diagonal rows | The candidate must meet the fill and front limits. The numerical phase can change the pairs. |
| Larger nested-dissection leaves | Retain the existing cutoff | A trial with 768 vertices per leaf reduced analysis time but increased predicted arithmetic on `case39` by about 165%. |
| [Relaxation-based edge ratings](https://arxiv.org/abs/1004.1220) in the first coarsening step | Keep the current matching rule | In an exploratory variant with four vectors and five relaxation sweeps, the estimated work on `uni_chimera_i2` fell from 30.9 to 26.8 GFLOP but rose from 911 to 1,183 GFLOP on `uni_chimera_i4`. |
| [Flow refinement of vertex separators](https://arxiv.org/abs/1509.01190) | Keep the current refinement | A local flow trial with up to 4,096 vertices reduced predicted work on `2cubes_sphere` from 63.6 to 58.4 GFLOP. It cost extra analysis time on all ten trial inputs, with little benefit on the two most expensive. |
| Fixed pivot sequences and numerical reordering based on previous factors | Reject blind reuse | Replaying captured IPOPT steps changed the negative count at a small pivot threshold even after two steps with matching inertia. A stricter threshold also increased delays on some problems. |
| [A posteriori panel tests](https://epubs.stfc.ac.uk/manifestation/40018271/RAL-TR-2018-012.pdf) | Stage same-sign diagonal tiles on large fronts | Commit only after the whole candidate passes the multiplier tests. A failed trial preserves the input for the ordinary pivot search. |
| Lower triangular updates | Use masked or clipped diagonal tiles and full kernels below them | Products of two different panels need only the lower output in these updates. The upper half remains untouched. Rectangular subproblems still use complete products. |

For general graphs of order at least 4,000, Auto compares the predicted cost of AMD and nested dissection whenever the 1.0.1 trial condition holds. The matching trial uses the better structural order as its baseline. It requires a front of at least 128, at least 7,000 estimated column operations per variable and a coupled zero-diagonal block. The candidate must pair at least 80% of the variables. Its estimated storage and largest front cannot exceed 2.5 and 2 times the baseline respectively.

A pattern-only analysis uses unit placeholders. The Rust solver, C handle, MA27 and MA57 save the structural bounds and run the matching trial once when the first values arrive. Subsequent refactors share the resulting layout. A larger MA57 workspace estimate can trigger `-3` or `-4` with the new sizes in `INFO(17)` and `INFO(18)` (codes 10 and 11 in MA57ED mode). Retrying with the resized buffers reuses the chosen order.

For a validated lower triangle, the auto-ordering path counts neighbors and hashes each closed neighborhood in one pass. The count of distinct occupied bits is a lower bound on the number of equivalence classes. It can rule out a useful compression ratio. A collision can only trigger more work. The exact pass compares neighbor sets before merging. When no compression is possible, AMD can write both halves of the adjacency directly into its 16-bit or 32-bit workspace. A subsequent matching or nested dissection trial can request the full graph on demand.

Postordering places contiguous child subtrees backwards from their parent, preserving subtree-size and index ties. The column-count pass propagates the final contribution as soon as it links a vertex to its parent. In nested dissection, a Jaccard upper bound avoids intersection work for a losing edge. A fully rolled back separator pass restores the original boundary degrees. After a partial rollback a single scan recomputes them on the accepted boundary.

On a tree with a column of at least 4,096 entries, all original diagonal entries present and nonzero, and amalgamation enabled, the non-root panel cap rises to at least 3,072 columns. If a child would pass an update of order $r \ge 1024$, joining it to its parent can save a large triangular transfer. An extra merge is allowed when it adds at most $8r^2$ floating-point operations and the resulting panel contains at most 25% structural zeros. The work estimate uses the change in the sum of squared column lengths. This limit applies to the extra merge rule. Existing exact and small-panel rules remain in effect.

Large fronts can accept a dense contribution directly from the dominant child. When earlier children also contribute, the implementation saves their affected entries to preserve addition order. Delayed columns still follow the numeric row map. Storage for the packed triangular contribution and its cancellation bounds shares an allocation. Dense slab retention is bounded. The compact path handles narrow panels and can grow into a larger temporary buffer if delays increase the actual front.

For one thread a matrix with at least 1,024 rows and 128 supernodes can use the same arena when at least 90% of the symbolic fronts fit the 32-row stack buffer, the largest has at most 256 rows, and estimated storage is at most 32 entries per column on average. For these additional cases the solver rotates previous row and pivot metadata without copying the numeric panels. It checks delayed row identities and reuses the same triangular solve kernels as the per-front layout. On 50 captured KKT steps the two layouts then agreed bit for bit on the factor panels and single-vector solutions. Using the original narrow substitution instead changed some answers materially on highly ill-conditioned steps.

A single right-hand side can use the same determinant and numerator formulas without scaling when every nonzero input to a coupled pair has a binary exponent in $[-127,128]$. Each product has magnitude below $2^{258}$ and is an integer multiple of $2^{-358}$. Normalizing both operands by an exact power of two changes the product exponent by at most 256. Neither path loses exponent range in the products, the cancellation check or the compensated difference. The solver still uses the general scaled path outside this interval. A pure exchange uses two divisions.

For one right-hand side, the AVX-512 forward update keeps strips of up to 128 rows in registers. Taller panels use 64-column tiles. The transpose update reduces four or eight columns together, preserving the previous pairwise reduction order. The backward-error calculation scans the solution, right-hand side and residual together. It compares unsigned binary64 magnitudes after removing the sign bit. A nonfinite operand or overflowed residual still returns infinite error.

Many small contributions to the same entry can leave a rounding residue after cancellation. For high fan-in the solver tracks actual addition error row by row. It also accumulates a signed correction on small fronts. A compact singular chain with 2x2 pivots and unusually large accumulated multiplier growth can retry once at a higher pivot threshold. Applying this retry to all long chains produced false positives on cancelling multiplier paths and poor IPOPT performance, so it is limited to the singular case.

### Scaling a saddle point

For $W$ with lower entries $w_{00}=1$, $w_{11}=2$, $w_{20}=w_{21}=1$, take $A=DWD$ with $D=\operatorname{diag}(2^{-300},2^{-300},2^{300})$. Every row maximum of $A$ is one. Keeping only entries near those maxima leaves two rows competing for the last column. Stopping at unit row norms alone can give inertia $(1,1,1)$ for a matrix congruent to one with inertia $(2,1,0)$.

The [extra equilibration](../src/matrix/balance.rs) starts with a maximum-product assignment on the nonzero magnitudes, including subnormals. The symmetric dual $m$ satisfies $\ell_{ij}+m_i+m_j\leq 0$ for $\ell_{ij}=\log_2 |a_{ij}|$, with equality on the matched entries. Complex factors use the larger absolute component. [Duff and Pralet](https://epubs.stfc.ac.uk/manifestation/473/raltr-2004020.pdf) discuss symmetric matching scales and the difficulty of extending the constraints to a structurally singular matrix.

With redundant constraints, both real and complex solvers can use a maximum matching of the numerically nonzero pattern. For the scale computation only, it removes rows left unmatched and the same columns. To see why the principal submatrix has a full matching, let $R$ be the rows reachable by alternating paths from unmatched rows and $C$ their neighbors. Every column in $C$ has a mate in $R$. These edges and their transposes cover $C$ and the retained part of $R$. The complement has its own full matching. The removed vertices have no edges between them, so their scales can then be determined independently from their neighbors. An isolated row keeps unit scale. All original rows enter the numerical factorization.

A sparse shortest-path assignment can repeatedly traverse a large alternating tree. After four graph scans with at least 64 columns and at least 1% of the matrix still unmatched, the logarithmic solver can restart once with [auction prices](https://web.mit.edu/dimitrib/www/Auction_Interfaces_Published.pdf). Bids use increments of 1, 1/4 and 1/16 in base-two log units. The final pass discards the approximate matching and uses zero increment. Each successful bid raises a row price to make the chosen edge tie its next-best alternative. Unmatched columns still update their duals when the bid budget runs out. The exact shortest-path phase then resumes from a feasible dual with tight matched edges, subject to FP64 rounding.

A bipartite block permits opposite shifts of its two sides without changing any interior entry. The code chooses a target by fitting logarithms, following the least-squares approach of [Curtis and Reid](https://academic.oup.com/imamat/article-abstract/10/1/118/724229). The incidence matrix $B$ has a one at each endpoint of an edge, or a two for a diagonal. Jacobi-preconditioned conjugate gradients solve for corrections using $B^T W B+0.05 I$. Four reweightings bound the influence of very small entries. A final fit omits coefficients below relative roundoff. Self-matched variables keep their scale. On a component with two sizable off-diagonal choices per vertex, each correction is limited to four bits. All input entries participate in the final norm check and numerical assembly.

The unconstrained fit can erase a matched pivot. For a correction $x$, set $s_{ij}=-(\ell_{ij}+m_i+m_j)$. Use two signed labels per variable, initially $d_{+i}=x_i$ and $d_{-i}=-x_i$. Add arcs from $-i$ to $+j$ and from $-j$ to $+i$, both of length $s_{ij}$. Matched entries also have zero-length reverse arcs. A multi-source shortest-path pass enforces the difference constraints. Adding the two inequalities gives

$$
\frac{d_{+i}-d_{-i}}{2}+\frac{d_{+j}-d_{-j}}{2}\le s_{ij}.
$$

The reverse arcs give equality on the matching. For a perfect assignment $\pi$, labels $+i$ and $-\pi(i)$ agree. Alternating signs around a cycle of $\pi$ reduces it to two labels. Closing an odd cycle joins those two by zero-length arcs. The solver starts each label at the minimum of its members, relaxes each constraint once and queues only labels that decreased. The [projection tests](../src/matrix/balance.rs) compare with Bellman-Ford on the uncontracted graph. This is the signed-variable representation used for [octagonal constraints](https://arxiv.org/abs/cs/0703084). The guarantee applies to the continuous dual, before rounding and exponent limits. A final power-of-two pass checks the row maxima. Successively peeling zero-diagonal leaves also identifies forced pairs. Reciprocal shifts on each connected set of such pairs preserve leaf couplings and reduce competing scalar pivots.

A cached scale must pass a row-norm check. For moderate changes it can take two power-of-two corrections before fresh equilibration. At a requested pivot threshold below $2^{-12}$, a scale outside the accepted row-norm range is recomputed directly. Each row that has become entirely zero gets unit scale again. This keeps the original units of a subsequent static perturbation independent of that row's previous coefficients. The [deactivation test](../tests/selected.rs) checks repeated zeroing and reactivation on two-row and compact factors. A reused scale expires on excess rank loss or an increase of more than 16 delayed pivots. A structurally forced zero alone would otherwise cause a fresh equilibration on every second refactor.

Positive diagonals throughout can still hide a weak block. When magnitudes span at least 12 bits, the solver can check the matching above a cutoff near $2^{-12}$ in scaled coordinates. It rechecks a retained matching against current entries. The check concerns the pattern at that cutoff. It cannot certify numerical rank.

If the strong diagonals already attain the structural rank, no further search is needed. With a structurally full pattern the solver tries disjoint pairs between weak diagonals first. This leaves strong diagonals available to partner any remaining weak ones. It then tries to repair the partial matching along disjoint alternating paths. Each new pair uses a stored lower entry. Existing pairs can be followed in either direction. A complete cover gives a bipartite matching by using both directions of each pair and retaining the remaining strong diagonals. If this search fails or the stored pattern has a deficit, the solver tries a full bipartite search. This step also handles odd cycles.

A caller can request a low threshold to reduce delayed pivots. Below $2^{-12}$ the real solver allows smaller exchange edges away from weak nonzero diagonals. The cutoff stays at or above $2^{-26}$ times the reference magnitude. Permitting large multipliers can increase forward error even on a matrix with a small backward error.

For example, set $t=2^{-13}$, $S=\operatorname{diag}(t,1/t,1/t)$ and

$$
 A=\begin{pmatrix}1&1.1&1.3\\1.1&t^2&0.3t^2\\1.3&0.3t^2&2t^2\end{pmatrix}.
$$

With natural ordering, one thread and `nemin=6`, factor $A$, refactor the same values and solve with $b=(19660.800122070315, 0.00029296875, 0.000439453125)^T$. This is $A S \mathbf{1}$ to rounding. At the default threshold of 0.01, the alpha takes one 2x2 pivot. Its $\|S^{-1}\widehat{x}-\mathbf{1}\|_\infty$ is $2.22\times10^{-16}$ compared with $1.45\times10^{-8}$ for 1.0.1. At a requested threshold of $10^{-8}$ both builds use three scalar pivots and give $1.45\times10^{-8}$. Neither runs an extra refinement step with the default stopping test.

Full-rank components start at the requested pivot threshold. With scaling and a positive pivot tolerance, excess rank loss can trigger a retry at 0.2. For thresholds of at least $2^{-12}$, extreme scale spread or large pivot growth also triggers a solve in scaled coordinates. The solver tries the stricter threshold if that probe gives a nonfinite backward error or one above `1e-10`.

When the scaling exponents span more than 53 bits, the solver also checks a known right-hand side in the original units. A poor result triggers a fresh Ruiz equilibration from unit scales. The replacement must meet the `1e-10` backward error bound in both coordinate systems. A retry that loses more rank or incurs excessive fill or delays is discarded. Structurally deficient components have separate bounds.

At extreme scale spreads ($2^{80}$ to $2^{120}$) on general indefinite saddle-point systems, recovering a small backward error relies on iterative refinement being enabled (`max_ir_steps > 0`, the default). With default options, randomized saddle-point sweeps across spreads from $2^0$ to $2^{120}$ pass 9,000/9,000 solves with backward error $\le 10^{-12}$. Disabling iterative refinement (`max_ir_steps = 0`) can leave unflagged large backward errors at extreme scale spreads ($2^{80}$ to $2^{120}$).

If the zero or regularized pivot count exceeds the nullity bound of the active pattern, the solver can try a weighted assignment once. A change of at least 20 bits in relative scales on retained rows triggers a refactor. This catches alternating paths whose individual edges look harmless. In an eight-row test, three couplings of $2^{-10}$ yield a last Schur pivot of $-2^{-60}$ while all row maxima are one. Adding an empty row or two copies of a constraint accounts for one zero pivot. The path still needs its own rank check. Numerical singularity can consequently cost an extra matching search. If two rows in the remaining principal submatrix are provably dependent after eliminating the deficient part, the solver can do that search before the first factorization. These checks do not modify input coefficients. Static regularization and mixed precision are disabled by default.

### Structurally singular systems

The real symbolic analysis first checks for a full stored diagonal, then tries disjoint pairs in the permuted lower triangle. If every unmatched vertex is isolated, the partial matching is maximum. This test checks both row indices and column lengths because only one triangle is stored. Otherwise the solver tries the same greedy pass in the original order. A stencil may already pair nearby indices before ordering, while a KKT permutation can bring distant partners together. The solver completes the larger partial matching with a single search for a bipartite maximum matching using [Hopcroft and Karp](https://doi.org/10.1137/0202019). An explicit stack handles long alternating paths. The analysis maps the deficient row set $R$ reachable from unmatched rows and its neighborhood $C$ to the original coordinates and retains only those sets, as in the [Dulmage-Mendelsohn decomposition](https://www.hsl.rl.ac.uk/catalogue/hsl_mc79.html). The symbolic pass counts stored zeros as edges because a refactor can activate them.

Rows in $R$ have entries only in columns $C$. Symmetry makes the two index sets disjoint. In order $R,C,F$, with $F$ the remaining indices, the matrix has the form

$$
\begin{pmatrix}
0 & B & 0 \\
B^T & E & G \\
0 & G^T & H
\end{pmatrix}.
$$

Every vector in $\ker B^T$, extended by zeros outside $R$, lies in $\ker A$. Thus $|R|-|C|$ is a lower bound on nullity for every set of values on the pattern. Numerical cancellations can create further dependencies. Mixed precision falls back to FP64 when there is a structural deficiency.

For each factorization the solver can tighten the bound by omitting entries that are currently zero. A retained matching avoids a new search if it still attains the structural rank and every matched entry remains nonzero. The stricter bound expires when the values change. In the [five-row regression](../tests/selected.rs), three rows have just two independent partners, despite a full stored diagonal. Activating the last diagonal changes the inertia from $(2,2,1)$ to $(3,2,0)$ or $(2,3,0)$ according to its sign. Resetting that diagonal to zero must restore the nullity.

The real solver checks these counts separately for each tree. A numerical zero in one disconnected block cannot account for a missing zero in another. With a positive small-pivot tolerance the pivot threshold is at least 0.2 in a tree with a coupled deficiency. Other trees use the ordinary threshold, including any adjustment for scale ratios. This applies with or without static regularization.

When scaling is enabled and no static perturbation is requested, the factorization can also use a temporary diagonal weight $T$ in the scaled coordinates. The weights on $R$ and $C$ are 32 and its reciprocal. The rest are one. This preserves $B$ and shrinks $E$ and $G$, favoring exchange pivots between $R$ and $C$. The solver skips this step if an input would lose significant bits. The pivot tests apply to the weighted matrix. No pair is compulsory.

For $T A_s T = L_w D_w L_w^T$, the stored factors of $A_s$ are $T^{-1} L_w T$ and $T^{-1} D_w T^{-1}$ in the final numeric order. A paired off-diagonal uses both weights. The weights are powers of two. If restoring the factors would lose range the solver retries without this weighting. Carrying the weights into the solve had made some finite right-hand sides overflow or underflow, including a three-row exchange system with entries near $10^{307}$ and $10^{-322}$.

A pure exchange pivot can give multiplier and update rows $(l,0)$ and $(0,w)$. The diagonal update then vanishes, but a rounded off-diagonal cancellation can later produce a false pivot of order $\epsilon^2$. For a row with an originally zero diagonal the solver seeds the cancellation test with $\max_{j:a_{ij}\ne0}|a_{ij}|^2/\max_k |a_{jk}|$, evaluated on the scaled matrix. A nonzero diagonal retains its own scale, even when it is very small.

Each real component must have at least $|R|-|C|$ zero or statically regularized pivots. Each diagonal perturbation can increase the rank by at most one. A shortfall triggers a new factorization with fresh pivot decisions and a threshold of at least 0.5 in the affected trees. A second shortfall returns `SingularMatrix` with the structural nullity bound. MA57 reports `INFO(1) = 4` and the rank upper bound in `INFO(2)` and `INFO(25)`. This path discards the inconsistent factor, so a caller must change the system before solving. Complex factorization checks the same per-tree bound and returns a numerical error on a shortfall. Both checks remain active when the small-pivot tolerance is zero. The solver never adjusts counts independently of the factors.

#### Independent rank and residual checks

Of the 156 extended inputs, 21 have a structural rank deficit after removing explicit zeros. The [singular-system check](../benches/check_rank.py) uses SciPy matching on the active pattern. For the 20 of order at most 50,000 it also eliminates sparse rows in exact rational arithmetic and bounds the remaining rank by matching. It uses the same binary64 right-hand side for [both builds](../benches/rank_checks_alpha.csv) and recomputes both errors from the returned solution. Each error must be at most `1e-10`.

| Result | 1.0.1 | Alpha |
|---|---:|---:|
| Meets nullity bounds and both residual checks | 7 | 21 |
| Fewer zero pivots than a proven lower bound | 12 | 0 |
| Large relative residual | 1 | 0 |
| Solve failed | 1 | 0 |

Seven of the 12 rank overestimates contradict matching alone. The extra five become visible after exact elimination. These checks only bound rank from above. On `ak2010` the alpha finds 3,531 zeros, matching the lower bound. On `Reuters911` it finds 2,650 zeros against a lower bound of 2,648. A small nonzero eigenvalue can fall below the numerical tolerance.

On `Newman/astro-ph`, the 1.0.1 solution has infinity norm `1.05e17`. The normwise backward error is `8.11e-19`, yet `norm(Ax-b, inf) / norm(b, inf)` is 0.355. The alpha solution has norm 9.36 and a relative residual of `2.67e-13`. On `GHS_indef/laser`, the previously failed solve now has a relative residual of `1.40e-16`. The worst relative residual across all 21 alpha solves is `1.16e-11` on `Newman/cond-mat-2005`.

#### Checks under changes of units

The [scaling driver](../benches/check_scaling.rs) constructs right-hand sides directly from the lower triangle. It checks each factor and two subsequent refactors as units change. The tests use natural, AMD and automatic ordering, absent or explicitly stored zeros, and static regularization of zero or `1e-10`. Refinement is off. The path lengths range from 8 to 100. The saddle systems include identity extensions up to order 2,051. Each build receives the same [27,900 calls](../benches/scaling_checks_alpha.csv).

An even path with a single leading diagonal is nonsingular and has equal positive and negative counts. The leading three-row saddle has two positive and one negative eigenvalue. An isolated row adds one zero. Two identical constraints on a hub add a zero and a pair of opposite signs. Eliminating either constraint with the hub leaves the leading matrix unchanged. Positive identity rows only add positive eigenvalues.

The driver checks that the inertia counts sum to the order and that zero plus regularized pivots equal the known nullity. If the true negative count is $q$ and the solver regularized $r$ pivots, it must report between $q$ and $q+r$ negative pivots inclusive. A regularized zero can take either sign. It then checks the solution in the known units. For $A = D W D$ the test forms $b = A D^{-1} \mathbf{1}$ and compares $D x$ against ones on the identifiable coordinates. A duplicate pair determines only the sum of its two coordinates. The maximum absolute error must be below `1e-10`.

| First failing check | 1.0.1 | Alpha |
|---|---:|---:|
| Pivot counts | 2,964 | 0 |
| Identifiable solution | 182 | 0 |
| Passed both checks | 24,754 | 27,900 |

The largest alpha error was `1.33e-15`. These are structured tests of pivoting and scaling. They do not bound componentwise errors on arbitrary ill-conditioned systems.

## Complex factors

The Rust `ComplexSolver` accepts lower CSC, FP64 values, `PivotStrategy::Aptp` and zero static regularization. It stores a packed lower triangle for each active front. Numeric elimination and solve use one thread. All separator rows participate in the multiplier tests. Rejected columns can move to the parent. The complex path has no C or Python interface or inverse-subset method.

The solver factors panels of up to 32 columns. It updates the next pivot column immediately and batches the trailing triangle. Writing `W = L D`, the update subtracts `L W^T` for symmetric matrices and `L W^H` for Hermitian matrices. The 1m packing scheme maps each complex column to two real columns and calls the existing AVX-512, AVX2, NEON or scalar matrix product. A rejected pivot flushes the pending triangle before any exchange. Small fronts retain the scalar update.

| `ComplexMatrixType` | Implied upper entry | Factorization | Inertia |
|---|---|---|---|
| `Symmetric` (6) | Same value | `LDL^T` | Unavailable |
| `Hermitian` (-4) | Complex conjugate | `LDL^H` | Positive, negative and zero counts |

The type codes follow the [PARDISO matrix type convention](https://www.intel.com/content/www/us/en/docs/onemkl/developer-reference-fortran/2025-2/pardiso.html). The implementation uses native complex panels. A Hermitian input needs a real diagonal. For example, the same lower entry `i` and zero diagonal define two different 2x2 systems. The [Rust example in the module](../src/complex/mod.rs) solves both.

The solver scales with powers of two. It compares each scalar magnitude or smaller block singular value to a numerical cancellation bound, accumulating the rounding error of child contributions. Uncertainty can travel through stable pivots. A conservative estimate can also grow too quickly when several paths cancel. If that estimate alone prevents elimination, the solver projects the local bounds through a signed triangular solve before rejecting the candidate. This is a numerical rank heuristic. When refinement is enabled, a componentwise residual above `max(ir_tol, 1e-6)` after refinement is an error.

The [tests](../tests/complex.rs) use a separate dense real representation of twice the dimension as an oracle. In the Windows release run the largest unrefined solve errors were 7.60e-15 for the symmetric case and 1.14e-14 for the Hermitian case. They also cover rank loss through scalar and paired hubs, nearby full-rank shifts, multiplier cancellation, Hermitian orientation changes and right-hand sides spanning the FP64 exponent range.

The [panel tests](../tests/complex_panels.rs) check backward errors before refinement, 2x2 exchanges at panel boundaries, delayed pivots and inertia under congruence. The [Matrix Market benchmark](../examples/complex_bench.rs) reads unmodified complex symmetric or Hermitian files and times five numerical refactors after the initial factorization.

On a Ryzen 7 9800X3D, three paired release runs pinned to one logical CPU gave the following median refactor times. The last column is `||b - Ax||∞ / (||A||∞ ||x||∞ + ||b||∞)` in the input ordering.

| SuiteSparse input | Largest front | Scalar (ms) | Blocked (ms) | Ratio | Backward error |
|---|---:|---:|---:|---:|---:|
| Bai/mhd1280b | 24 | 1.98 | 1.74 | 1.14x | 1.42e-25 |
| Bai/qc2534 | 271 | 637.64 | 127.12 | 5.02x | 1.36e-16 |
| Cote/mplate | 1,122 | 9,059.20 | 1,248.97 | 7.25x | 1.28e-22 |

The sum of these medians falls from 9.70 s to 1.38 s. The largest front in mhd1280b stays below the blocking threshold. A suspected numerical rank loss beyond the structural bound triggers an entrywise scalar check. Both solvers report six zero pivots for Oberwolfach/windscreen, so it has no successful solve time.

```sh
cargo run --release --example complex_bench -- mhd1280b.mtx qc2534.mtx mplate.mtx
```

## Compatibility and architecture

The runtime SIMD identifiers remain 0 (scalar), 1 (AVX2) and 2 (AVX-512), with 3 added for AArch64 NEON. NEON uses 8 by 6 FP64 and 12 by 8 FP32 register kernels. The tests cover remainder tiles, lower masks, padding, strided operands and multiple packing depths.

The existing real C options, statistics layouts and Fortran entry points are unchanged. The new C functions take exclusive access to a handle. The selected-output capacity is a count of entries. Use disjoint buffers and query again after changing the factor. The C interface reports singularity at factorization. The Rust solve path can still solve compatible singular systems after checking the backward error, while inversion requires a nonsingular factor.

A pattern-only C analysis treats stored diagonals as potentially nonzero, including when input triplets coalesce. A missing diagonal is structurally zero. Direct factorization without a separate analysis also sees numerical zeros, so it can choose a different ordering and panel grouping.

A successful nonempty C solve updates the elapsed time, refinement steps and backward error under one lock. Each metric describes the last completed update on the handle. Concurrent callers may read a different solve's metrics. The step count and backward error are independent maxima over right-hand sides. Zero refinement steps requested means no error computation during regular nonsingular solves, so the two fields are then zero. The SciPy adapter solves both parts of a complex right-hand side in one real batch. Its statistics cover both parts. If an old library exposes only vector solves, Python validates an empty batch with a zero-vector solve. That compatibility path replaces the previous solve statistics. Current libraries check an empty batch without changing them.

Low-level Rust analysis and factor records expose read access to panel metadata. Construct them through the checked APIs. Do not mix a factor with a freshly created analysis, even for an identical dimension and pattern. A clone of the original analysis is valid. In a user-supplied tree, the value map must be a permutation of the original sorted lower CSC slots. The public constructor recovers that pattern for checked factorization. These changes prevent external mutation of indices, offsets and workspace bounds used by the numerical kernels.

The Windows checks ran one C++ executable built against the 1.0.1 headers and import library with both versions of the core DLL. It exercised analysis, repeated factorization, inertia, in-place solves and two right-hand sides. The options and statistics structures were 56 and 128 bytes respectively. A case-sensitive export comparison found all 14 original names in the core DLL and all 49 in the CoinHSL DLL, including the uppercase and lowercase Fortran aliases. Both libraries added only `native_hsl_inv_diag` and `native_hsl_selected_inv`.

The [Julia tests](../tests/adapters.jl) passed all 29 assertions with Julia 1.12.7, MadNLP 0.12.1 and ExaModels 0.15.0. They exercise the sparse factorization interface, 32-bit and 64-bit sparse indices, refactorization and a ten-variable equality-constrained model. MadNLP took three iterations on this model. The largest absolute error in the solution was `2.44e-14`.

### Platform checks

The Windows runs used the MSVC Rust target. The Linux tests used the release profile with link-time optimization off and two code generation units. The reduced suites include the library, adversarial, selected-inverse and complex tests. Counts omit one ignored profiling test. The complete suite adds two integration checks and two documentation tests.

| Target and mode | Core tests passed | CoinHSL tests passed | Additional checks |
|---|---:|---:|---|
| Windows x86-64, debug and release | 285 each | 8 each | C and C++ clients, Python with and without NumPy, Julia |
| Windows x86-64, AddressSanitizer | 281 | 8 | Nightly with test optimization level 1, leak detection disabled |
| Linux x86-64 GNU, WSL | 281 | 8 | C client against each shared library |
| Linux AArch64 GNU, QEMU 6.2.0 | 282 | 8 | NEON kernel test and C client against each shared library |
| Linux x86-64 musl, QEMU 8.2.2 | 281 each | Not run | AVX2 with FMA, then scalar |
| macOS AArch64 | Not run | Not run | Release `cargo check --all-targets` for both crates |

An instruction set probe found AVX2 and FMA without AVX-512 on the `max` x86 CPU model. `Nehalem` exposed none of the three. QEMU checks functional behavior. The timing tables use native Windows execution. The static musl compiler emitted a warning about omitting the unsupported shared library output. The macOS check type-checks and compiles metadata without linking or executing the binaries.
