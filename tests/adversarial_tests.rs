//! Comprehensive adversarial integration test suite for `native_hsl`.
//!
//! Covers:
//! 1. Zero-diagonal saddle-point / KKT matrices (`n = 10, 50, 200, 1000`) + dual-first KKT.
//! 2. Delayed-pivot cascade stress tests (2-5 levels up the elimination tree).
//! 3. 2x2 pivot chains (zero-diagonal tridiagonal/pentadiagonal) & mixed 1x1/2x2 fronts.
//! 4. Disconnected components, isolated zero rows/columns, and rank-deficient singular blocks.
//! 5. Ill-conditioned / poorly scaled matrices spanning `1e-8` to `1e+8` (Ruiz + IR).
//! 6. Ordering x PivotStrategy x thread-count parity on 2D and 3D grid KKT matrices.
//! 7. Reusable symbolic analysis across IPOPT-like interior-point factorizations.
//! 8. Input validation & edge cases (NaN/Inf, OOB, unsorted CSC, bad RHS len, n=0, n=1, neg 1x1).
//! 9. C-ABI smoke tests (`native_hsl::ffi::c_api::*`) including null pointers and NaN RHS.

use native_hsl::{
    FactorStats, Inertia, NativeHslSolver, OrderingStrategy, PivotStrategy, SolverError,
    SolverOptions, SymCscMatrix,
};

// ============================================================================
// Deterministic PRNG & Verification Helpers
// ============================================================================

struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9E37_79B9_7F4A_7C15),
        }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform float in [0.0, 1.0).
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn uniform(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.next_f64()
    }

    fn nonzero_uniform(&mut self, min_abs: f64, max_abs: f64) -> f64 {
        let sign = if (self.next_u64() & 1) == 0 {
            1.0
        } else {
            -1.0
        };
        sign * self.uniform(min_abs, max_abs)
    }
}

fn vec_inf_norm(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |acc, &x| acc.max(x.abs()))
}

/// Normwise scaled backward error:
/// `||A x - b||_inf / (||A||_inf * ||x||_inf + ||b||_inf)`.
fn scaled_backward_error(mat: &SymCscMatrix, x: &[f64], b: &[f64]) -> f64 {
    assert_eq!(x.len(), mat.n);
    assert_eq!(b.len(), mat.n);
    let mut ax = vec![0.0f64; mat.n];
    mat.spmv(x, &mut ax);
    let res_inf = ax
        .iter()
        .zip(b.iter())
        .fold(0.0f64, |acc, (&ai, &bi)| acc.max((ai - bi).abs()));
    let denom = mat.inf_norm() * vec_inf_norm(x) + vec_inf_norm(b);
    if denom == 0.0 {
        if res_inf == 0.0 { 0.0 } else { f64::INFINITY }
    } else {
        res_inf / denom
    }
}

fn relative_error(x: &[f64], x_ref: &[f64]) -> f64 {
    assert_eq!(x.len(), x_ref.len());
    let diff_inf = x
        .iter()
        .zip(x_ref.iter())
        .fold(0.0f64, |acc, (&a, &b)| acc.max((a - b).abs()));
    let ref_inf = vec_inf_norm(x_ref).max(1e-30);
    diff_inf / ref_inf
}

fn make_rhs(mat: &SymCscMatrix, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = SplitMix64::new(seed);
    let x_true: Vec<f64> = (0..mat.n).map(|_| rng.uniform(-2.0, 2.0)).collect();
    let mut b = vec![0.0f64; mat.n];
    mat.spmv(&x_true, &mut b);
    (x_true, b)
}

fn assert_all_finite(v: &[f64], context: &str) {
    for (i, &val) in v.iter().enumerate() {
        assert!(
            val.is_finite(),
            "{context}: non-finite value {val} at index {i}"
        );
    }
}

fn solve_and_check(
    mat: &SymCscMatrix,
    opts: SolverOptions,
    expected_inertia: Inertia,
    berr_tol: f64,
    sol_tol: Option<f64>,
    seed: u64,
    label: &str,
) -> (Vec<f64>, FactorStats) {
    let (x_true, b) = make_rhs(mat, seed);
    let mut solver = NativeHslSolver::new(opts);
    solver
        .analyze(mat)
        .unwrap_or_else(|e| panic!("{label}: analyze failed: {e:?}"));
    let stats = solver
        .factor(mat)
        .unwrap_or_else(|e| panic!("{label}: factor failed: {e:?}"))
        .clone();
    assert_eq!(
        stats.inertia, expected_inertia,
        "{label}: inertia mismatch (stats={stats:?})"
    );
    assert_eq!(
        solver.inertia(),
        Some(expected_inertia),
        "{label}: solver.inertia() mismatch"
    );
    let x = solver
        .solve(&b)
        .unwrap_or_else(|e| panic!("{label}: solve failed: {e:?}"));
    assert_all_finite(&x, label);
    let berr = scaled_backward_error(mat, &x, &b);
    assert!(
        berr < berr_tol,
        "{label}: backward error {berr:.3e} >= {berr_tol:.3e}"
    );
    if let Some(tol) = sol_tol {
        let rerr = relative_error(&x, &x_true);
        assert!(
            rerr < tol,
            "{label}: relative solution error {rerr:.3e} >= {tol:.3e}"
        );
    }
    let final_stats = solver
        .stats()
        .expect("stats must exist after solve")
        .clone();
    (x, final_stats)
}

/// Checks a singular matrix: accepts either `Ok(stats)` with exact zero_pivots/inertia
/// (and verifies `solve` produces no NaN/panic) or `Err(SolverError::SingularMatrix { zero_pivots })`.
fn check_singular_matrix(
    mat: &SymCscMatrix,
    opts: SolverOptions,
    expected_inertia: Inertia,
    label: &str,
) {
    let mut solver = NativeHslSolver::new(opts);
    solver
        .analyze(mat)
        .unwrap_or_else(|e| panic!("{label}: analyze failed on singular matrix: {e:?}"));
    let b = vec![1.0f64; mat.n];
    match solver.factor(mat) {
        Ok(stats) => {
            assert_eq!(
                stats.num_zero_pivots, expected_inertia.zero,
                "{label}: wrong num_zero_pivots (stats={stats:?})"
            );
            assert_eq!(
                stats.inertia, expected_inertia,
                "{label}: wrong inertia on singular matrix (stats={stats:?})"
            );
            if let Ok(x) = solver.solve(&b) {
                for (i, &v) in x.iter().enumerate() {
                    assert!(!v.is_nan(), "{label}: NaN in singular solve at index {i}");
                }
            }
        }
        Err(SolverError::SingularMatrix { zero_pivots }) => {
            assert_eq!(
                zero_pivots, expected_inertia.zero,
                "{label}: SingularMatrix reported zero_pivots={zero_pivots}, expected {}",
                expected_inertia.zero
            );
        }
        Err(other) => {
            panic!("{label}: unexpected error on singular matrix: {other:?}");
        }
    }
}

// ============================================================================
// Matrix Generators
// ============================================================================

/// Builds a sparse zero-diagonal saddle-point KKT matrix:
/// `[ H  B^T ; B  0 ]` (or `[ 0  B ; B^T  H ]` if `dual_first` is true).
/// - `H` (`n_h x n_h`) is strictly diagonally dominant SPD.
/// - `B` (`n_b x n_h`, `n_b <= n_h`) has strictly diagonally dominant leading `n_b x n_b` block,
///   guaranteeing full row rank `n_b`.
/// Exact inertia is always `(n_h, n_b, 0)` by Sylvester's law of inertia.
fn build_kkt_matrix(
    n_h: usize,
    n_b: usize,
    dual_first: bool,
    explicit_zero_diag: bool,
    seed: u64,
) -> SymCscMatrix {
    assert!(n_b <= n_h);
    let n = n_h + n_b;
    let mut rng = SplitMix64::new(seed);
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();

    let h_idx = |i: usize| if dual_first { n_b + i } else { i };
    let b_idx = |i: usize| if dual_first { i } else { n_h + i };

    // Sparse SPD block H
    let mut off_abs_sum = vec![0.0f64; n_h];
    for i in 0..n_h {
        if i + 1 < n_h {
            let v = rng.uniform(-0.6, 0.6);
            rows.push(h_idx(i + 1));
            cols.push(h_idx(i));
            vals.push(v);
            off_abs_sum[i] += v.abs();
            off_abs_sum[i + 1] += v.abs();
        }
        // Up to 2 sparse random chords per column
        if n_h > 4 {
            for _ in 0..2 {
                let j = (rng.next_u64() as usize) % n_h;
                if j > i + 1 {
                    let v = rng.uniform(-0.35, 0.35);
                    rows.push(h_idx(j));
                    cols.push(h_idx(i));
                    vals.push(v);
                    off_abs_sum[i] += v.abs();
                    off_abs_sum[j] += v.abs();
                }
            }
        }
    }
    for i in 0..n_h {
        let diag = off_abs_sum[i] + 2.0 + rng.uniform(0.0, 2.5);
        rows.push(h_idx(i));
        cols.push(h_idx(i));
        vals.push(diag);
    }

    // Sparse full-row-rank constraint block B
    for r in 0..n_b {
        // Strong diagonal anchor on column r guarantees leading n_b x n_b block is nonsingular
        let anchor = rng.nonzero_uniform(2.5, 4.5);
        rows.push(b_idx(r));
        cols.push(h_idx(r));
        vals.push(anchor);

        // Additional sparse couplings with bounded row sum (< 1.2 < 2.5)
        let extra_couplings = 3.min(n_h.saturating_sub(1));
        for k in 0..extra_couplings {
            let c = (r + 1 + ((rng.next_u64() as usize + k * 7) % (n_h - 1))) % n_h;
            if c != r {
                let v = rng.uniform(-0.25, 0.25);
                rows.push(b_idx(r));
                cols.push(h_idx(c));
                vals.push(v);
            }
        }

        if explicit_zero_diag {
            rows.push(b_idx(r));
            cols.push(b_idx(r));
            vals.push(0.0);
        }
    }

    SymCscMatrix::from_triplets(n, &rows, &cols, &vals).expect("valid KKT triplets")
}

/// Builds a binary-tree delayed-pivot cascade matrix of size `2 * K`, where `K = (1 << depth) - 1`.
///
/// Variables `0..K` form a complete binary elimination tree (bottom-up indexed so `parent(u) > u`)
/// with tiny/zero diagonals `tiny_diag` and tiny tree-edge couplings `tree_edge_eps` (`~1e-14`),
/// while every node `u in 0..K` has a large `5.0` off-diagonal entry coupling directly to its
/// partner `K + u` in the root block `K..2K`.
///
/// With `OrderingStrategy::Natural` and `nemin = 1`, child fronts `0..K` cannot satisfy threshold
/// pivoting locally and MUST delay up `depth` levels of the elimination tree before pairing in
/// the root chain.
///
/// Exact inertia is guaranteed `(K, K, 0)`.
fn build_delayed_cascade_matrix(
    depth: usize,
    tiny_diag: f64,
    tree_edge_eps: f64,
    seed: u64,
) -> (SymCscMatrix, usize) {
    assert!(depth >= 2);
    let k = (1usize << depth) - 1;
    let n = 2 * k;
    let mut rng = SplitMix64::new(seed);
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();

    // Reverse heap numbering: heap v in 1..=k -> idx = k - v in 0..k.
    // Parent of heap v (> 1) is v / 2, which has idx = k - (v / 2) > k - v.
    for u in 0..k {
        if tiny_diag != 0.0 {
            rows.push(u);
            cols.push(u);
            vals.push(tiny_diag * if u % 2 == 0 { 1.0 } else { -1.0 });
        } else {
            rows.push(u);
            cols.push(u);
            vals.push(0.0);
        }

        let heap_v = k - u;
        if heap_v > 1 {
            let parent_heap = heap_v / 2;
            let parent_u = k - parent_heap;
            debug_assert!(parent_u > u);
            rows.push(parent_u);
            cols.push(u);
            vals.push(tree_edge_eps);
        } else {
            // Root of delayed tree (u = k - 1) links structurally into start of root block k
            rows.push(k);
            cols.push(u);
            vals.push(tree_edge_eps);
        }

        // Large coupling to dedicated partner in root block K..2K
        let partner = k + u;
        let weight = if (rng.next_u64() & 1) == 0 { 5.0 } else { -5.0 };
        rows.push(partner);
        cols.push(u);
        vals.push(weight);
    }

    // Root block K..2K: connected well-conditioned SPD block H_r
    for i in 0..k {
        let gi = k + i;
        rows.push(gi);
        cols.push(gi);
        vals.push(4.0 + rng.uniform(0.0, 1.5));
        if i + 1 < k {
            rows.push(gi + 1);
            cols.push(gi);
            vals.push(0.4);
        }
        if i + 2 < k {
            rows.push(gi + 2);
            cols.push(gi);
            vals.push(-0.15);
        }
    }

    let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals)
        .expect("valid delayed-cascade triplets");
    (mat, k)
}

/// Builds a 2D grid KKT matrix: `nx * ny` primal Laplacian+mass variables + `n_b` local patch
/// constraints. Guaranteed exact inertia `(nx * ny, n_b, 0)`.
fn build_2d_grid_kkt(nx: usize, ny: usize, n_b: usize, seed: u64) -> (SymCscMatrix, usize, usize) {
    let n_h = nx * ny;
    assert!(n_b <= n_h);
    let n = n_h + n_b;
    let mut rng = SplitMix64::new(seed);
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();

    let node = |ix: usize, iy: usize| iy * nx + ix;

    for iy in 0..ny {
        for ix in 0..nx {
            let u = node(ix, iy);
            let mut deg = 0.0;
            if ix + 1 < nx {
                let v = node(ix + 1, iy);
                rows.push(v);
                cols.push(u);
                vals.push(-1.0);
                deg += 1.0;
            }
            if ix > 0 {
                deg += 1.0;
            }
            if iy + 1 < ny {
                let v = node(ix, iy + 1);
                rows.push(v);
                cols.push(u);
                vals.push(-1.0);
                deg += 1.0;
            }
            if iy > 0 {
                deg += 1.0;
            }
            // Diagonal = Laplacian degree + positive mass term -> strictly SPD
            rows.push(u);
            cols.push(u);
            vals.push(deg + 1.5 + rng.uniform(0.0, 0.5));
        }
    }

    // Spread dual anchors uniformly across the 2D grid with local neighbor couplings
    let stride = n_h / n_b;
    let mut anchors = Vec::with_capacity(n_b);
    for r in 0..n_b {
        anchors.push(r * stride);
    }
    for (r, &a) in anchors.iter().enumerate() {
        let dual = n_h + r;
        rows.push(dual);
        cols.push(a);
        vals.push(3.0); // dominant anchor -> full row rank
        let ix = a % nx;
        let iy = a / nx;
        if ix + 1 < nx {
            rows.push(dual);
            cols.push(node(ix + 1, iy));
            vals.push(-0.25);
        }
        if iy + 1 < ny {
            rows.push(dual);
            cols.push(node(ix, iy + 1));
            vals.push(-0.25);
        }
    }

    let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).expect("valid 2D grid KKT");
    (mat, n_h, n_b)
}

/// Builds a 3D grid KKT matrix: `nx * ny * nz` primal 7-point Laplacian+mass variables + `n_b`
/// local constraints. Guaranteed exact inertia `(nx * ny * nz, n_b, 0)`.
fn build_3d_grid_kkt(
    nx: usize,
    ny: usize,
    nz: usize,
    n_b: usize,
    seed: u64,
) -> (SymCscMatrix, usize, usize) {
    let n_h = nx * ny * nz;
    assert!(n_b <= n_h);
    let n = n_h + n_b;
    let mut rng = SplitMix64::new(seed);
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();

    let node = |ix: usize, iy: usize, iz: usize| (iz * ny + iy) * nx + ix;

    for iz in 0..nz {
        for iy in 0..ny {
            for ix in 0..nx {
                let u = node(ix, iy, iz);
                let mut deg = 0.0;
                if ix + 1 < nx {
                    rows.push(node(ix + 1, iy, iz));
                    cols.push(u);
                    vals.push(-1.0);
                    deg += 1.0;
                }
                if ix > 0 {
                    deg += 1.0;
                }
                if iy + 1 < ny {
                    rows.push(node(ix, iy + 1, iz));
                    cols.push(u);
                    vals.push(-1.0);
                    deg += 1.0;
                }
                if iy > 0 {
                    deg += 1.0;
                }
                if iz + 1 < nz {
                    rows.push(node(ix, iy, iz + 1));
                    cols.push(u);
                    vals.push(-1.0);
                    deg += 1.0;
                }
                if iz > 0 {
                    deg += 1.0;
                }
                rows.push(u);
                cols.push(u);
                vals.push(deg + 2.0 + rng.uniform(0.0, 0.5));
            }
        }
    }

    let stride = n_h / n_b;
    for r in 0..n_b {
        let a = r * stride;
        let dual = n_h + r;
        rows.push(dual);
        cols.push(a);
        vals.push(3.5);
        let ix = a % nx;
        let iy = (a / nx) % ny;
        let iz = a / (nx * ny);
        if ix + 1 < nx {
            rows.push(dual);
            cols.push(node(ix + 1, iy, iz));
            vals.push(-0.2);
        }
        if iy + 1 < ny {
            rows.push(dual);
            cols.push(node(ix, iy + 1, iz));
            vals.push(-0.2);
        }
        if iz + 1 < nz {
            rows.push(dual);
            cols.push(node(ix, iy, iz + 1));
            vals.push(-0.2);
        }
    }

    let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).expect("valid 3D grid KKT");
    (mat, n_h, n_b)
}

// ============================================================================
// 1. Zero-diagonal saddle-point / KKT matrices
// ============================================================================

#[test]
fn test_kkt_zero_diagonal_sizes() {
    for &n in &[10usize, 50, 200, 1000] {
        let n_b = n / 3;
        let n_h = n - n_b;
        let expected = Inertia {
            positive: n_h,
            negative: n_b,
            zero: 0,
        };

        for &explicit_zero_diag in &[false, true] {
            let mat = build_kkt_matrix(n_h, n_b, false, explicit_zero_diag, 1000 + n as u64);
            let opts = SolverOptions {
                ordering: OrderingStrategy::Auto,
                pivot_strategy: PivotStrategy::Aptp,
                max_ir_steps: 4,
                ir_tol: 1e-14,
                ..Default::default()
            };
            let label = format!("KKT n={n} explicit_zero={explicit_zero_diag}");
            solve_and_check(
                &mat,
                opts,
                expected,
                1e-13,
                Some(1e-10),
                42 + n as u64,
                &label,
            );
        }
    }
}

#[test]
fn test_kkt_dual_first_forces_indefinite_2x2_or_delay() {
    for &n in &[12usize, 60, 240] {
        let n_b = n / 3;
        let n_h = n - n_b;
        let expected = Inertia {
            positive: n_h,
            negative: n_b,
            zero: 0,
        };
        let mat = build_kkt_matrix(n_h, n_b, true, true, 2000 + n as u64);
        let opts = SolverOptions {
            ordering: OrderingStrategy::Natural,
            pivot_strategy: PivotStrategy::BunchKaufman,
            nemin: 1,
            max_ir_steps: 4,
            ir_tol: 1e-14,
            ..Default::default()
        };
        let label = format!("KKT dual-first n={n}");
        let (_x, stats) = solve_and_check(
            &mat,
            opts,
            expected,
            1e-13,
            Some(1e-10),
            99 + n as u64,
            &label,
        );
        assert!(
            stats.num_2x2_pivots > 0 || stats.num_delayed_pivots > 0,
            "{label}: expected 2x2 or delayed pivots on leading zero-diagonal block, stats={stats:?}"
        );
    }
}

// ============================================================================
// 2. Delayed-pivot cascade stress tests (2-5 levels up etree)
// ============================================================================

#[test]
fn test_delayed_pivot_cascade_multi_level() {
    for &depth in &[3usize, 4, 5] {
        for &tiny_diag in &[0.0f64, 1e-13] {
            let (mat, k) =
                build_delayed_cascade_matrix(depth, tiny_diag, 1e-14, 3000 + depth as u64);
            let expected = Inertia {
                positive: k,
                negative: k,
                zero: 0,
            };

            for &pivot_strategy in &[
                PivotStrategy::BunchKaufman,
                PivotStrategy::Rook,
                PivotStrategy::Aptp,
            ] {
                for &scaling in &[false, true] {
                    let opts = SolverOptions {
                        ordering: OrderingStrategy::Natural,
                        pivot_strategy,
                        pivot_threshold: 0.05,
                        nemin: 1, // prevent supernode amalgamation so every level is its own front
                        scaling,
                        num_threads: 1,
                        max_ir_steps: 4,
                        ir_tol: 1e-14,
                        ..Default::default()
                    };
                    let label = format!(
                        "delayed-cascade depth={depth} tiny_diag={tiny_diag:.0e} pivot={pivot_strategy:?} scaling={scaling}"
                    );
                    let (_x, stats) = solve_and_check(
                        &mat,
                        opts,
                        expected,
                        1e-13,
                        Some(1e-11),
                        777 + depth as u64,
                        &label,
                    );
                    assert!(
                        stats.num_delayed_pivots > 0,
                        "{label}: expected delayed pivots cascading up tree, got 0 (stats={stats:?})"
                    );
                }
            }
        }
    }
}

// ============================================================================
// 3. 2x2 pivot chains & mixed 1x1/2x2 fronts
// ============================================================================

#[test]
fn test_zero_diagonal_tridiagonal_2x2_chains() {
    for &n in &[2usize, 4, 20, 100, 500] {
        assert_eq!(n % 2, 0);
        // Variant A: unit alternating off-diagonal (cond = O(n))
        // Variant B: strong even pairs (cond = O(1))
        for variant in 0..2 {
            let mut rows = Vec::with_capacity(n - 1);
            let mut cols = Vec::with_capacity(n - 1);
            let mut vals = Vec::with_capacity(n - 1);
            for i in 0..(n - 1) {
                let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
                let mag = if variant == 0 {
                    1.0
                } else if i % 2 == 0 {
                    3.0 + (i % 5) as f64 * 0.25
                } else {
                    0.7 + (i % 3) as f64 * 0.15
                };
                rows.push(i + 1);
                cols.push(i);
                vals.push(sign * mag);
            }
            let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
            let expected = Inertia {
                positive: n / 2,
                negative: n / 2,
                zero: 0,
            };
            let opts = SolverOptions {
                ordering: OrderingStrategy::Natural,
                pivot_strategy: PivotStrategy::Rook,
                max_ir_steps: 4,
                ir_tol: 1e-14,
                ..Default::default()
            };
            let label = format!("zero-diag tridiag n={n} variant={variant}");
            let (_x, stats) = solve_and_check(
                &mat,
                opts,
                expected,
                1e-13,
                Some(1e-9),
                500 + n as u64,
                &label,
            );
            assert!(
                stats.num_2x2_pivots > 0,
                "{label}: expected 2x2 pivots on zero-diagonal tridiagonal, stats={stats:?}"
            );
        }
    }
}

#[test]
fn test_zero_diagonal_pentadiagonal_2x2_chains() {
    for &n in &[50usize, 200] {
        assert_eq!(n % 2, 0);
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..n {
            // Explicit 0.0 on diagonal
            rows.push(i);
            cols.push(i);
            vals.push(0.0);
            if i + 1 < n {
                let v = if i % 2 == 0 {
                    if (i / 2) % 2 == 0 { 5.0 } else { -5.0 }
                } else {
                    0.5
                };
                rows.push(i + 1);
                cols.push(i);
                vals.push(v);
            }
            if i + 2 < n {
                let v = if i % 2 == 0 { 0.25 } else { -0.25 };
                rows.push(i + 2);
                cols.push(i);
                vals.push(v);
            }
        }
        let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
        let expected = Inertia {
            positive: n / 2,
            negative: n / 2,
            zero: 0,
        };
        for &pivot_strategy in &[
            PivotStrategy::BunchKaufman,
            PivotStrategy::Rook,
            PivotStrategy::Aptp,
        ] {
            let opts = SolverOptions {
                ordering: OrderingStrategy::Natural,
                pivot_strategy,
                max_ir_steps: 4,
                ir_tol: 1e-14,
                ..Default::default()
            };
            let label = format!("zero-diag pentadiag n={n} pivot={pivot_strategy:?}");
            let (_x, stats) = solve_and_check(
                &mat,
                opts,
                expected,
                1e-13,
                Some(1e-11),
                600 + n as u64,
                &label,
            );
            assert!(
                stats.num_2x2_pivots > 0,
                "{label}: expected 2x2 pivots, stats={stats:?}"
            );
        }
    }
}

#[test]
fn test_mixed_1x1_and_2x2_fronts() {
    // Repeats a 6-variable pattern:
    // [ +4.0 ] (1x1 pos)
    // [ -4.0 ] (1x1 neg)
    // [ 0, 4 ; 4, 0 ] (2x2 zero-diag -> 1 pos, 1 neg)
    // [ 1e-10, 4 ; 4, -1e-10 ] (2x2 tiny-diag -> 1 pos, 1 neg)
    // Weak couplings between consecutive variables connect all blocks into amalgamated fronts.
    for &num_blocks in &[10usize, 30] {
        let n = num_blocks * 6;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();

        for b in 0..num_blocks {
            let base = b * 6;
            // 1x1 positive
            rows.push(base);
            cols.push(base);
            vals.push(4.0);
            // 1x1 negative
            rows.push(base + 1);
            cols.push(base + 1);
            vals.push(-4.0);
            // 2x2 zero diagonal
            rows.push(base + 2);
            cols.push(base + 2);
            vals.push(0.0);
            rows.push(base + 3);
            cols.push(base + 3);
            vals.push(0.0);
            rows.push(base + 3);
            cols.push(base + 2);
            vals.push(4.0);
            // 2x2 tiny diagonal
            rows.push(base + 4);
            cols.push(base + 4);
            vals.push(1e-10);
            rows.push(base + 5);
            cols.push(base + 5);
            vals.push(-1e-10);
            rows.push(base + 5);
            cols.push(base + 4);
            vals.push(-4.0);

            // Weak banded couplings (total off-block row sum <= 0.6 < 4.0 -> Weyl guarantees exact inertia)
            for off in 0..6 {
                let u = base + off;
                if u + 1 < n && !(off == 2 || off == 4) {
                    rows.push(u + 1);
                    cols.push(u);
                    vals.push(0.15);
                }
                if u + 2 < n {
                    rows.push(u + 2);
                    cols.push(u);
                    vals.push(-0.1);
                }
            }
        }

        let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
        let expected = Inertia {
            positive: num_blocks * 3,
            negative: num_blocks * 3,
            zero: 0,
        };
        let opts = SolverOptions {
            ordering: OrderingStrategy::Natural,
            pivot_strategy: PivotStrategy::Aptp,
            nemin: 32,
            max_ir_steps: 4,
            ir_tol: 1e-14,
            ..Default::default()
        };
        let label = format!("mixed 1x1/2x2 fronts n={n}");
        let (_x, stats) = solve_and_check(&mat, opts, expected, 1e-13, Some(1e-11), 650, &label);
        assert!(
            stats.num_2x2_pivots > 0,
            "{label}: expected mixed 2x2 pivots inside amalgamated fronts, stats={stats:?}"
        );
    }
}

// ============================================================================
// 4. Disconnected components, isolated rows/columns, and singular blocks
// ============================================================================

#[test]
fn test_disconnected_nonsingular_components_all_orderings() {
    // 5 disconnected components:
    // [0]:        +7.5 (1x1 pos) -> (1, 0, 0)
    // [1]:        -3.25 (1x1 neg) -> (0, 1, 0)
    // [2..4]:     [[0, 2.5], [2.5, 0]] -> (1, 1, 0)
    // [4..16]:    12x12 SPD tridiagonal -> (12, 0, 0)
    // [16..31]:   15x15 KKT (10 primal, 5 dual) -> (10, 5, 0)
    let n = 31usize;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();

    // Component 1: isolated positive 1x1
    rows.push(0);
    cols.push(0);
    vals.push(7.5);

    // Component 2: isolated negative 1x1
    rows.push(1);
    cols.push(1);
    vals.push(-3.25);

    // Component 3: isolated 2x2 zero-diagonal block
    rows.push(3);
    cols.push(2);
    vals.push(2.5);

    // Component 4: 12x12 SPD tridiagonal
    for i in 0..12 {
        let g = 4 + i;
        rows.push(g);
        cols.push(g);
        vals.push(4.0);
        if i + 1 < 12 {
            rows.push(g + 1);
            cols.push(g);
            vals.push(-1.0);
        }
    }

    // Component 5: 15x15 KKT (10 primal + 5 dual)
    let kkt = build_kkt_matrix(10, 5, false, false, 4040);
    for col in 0..kkt.n {
        for idx in kkt.col_ptr[col]..kkt.col_ptr[col + 1] {
            rows.push(16 + kkt.row_idx[idx]);
            cols.push(16 + col);
            vals.push(kkt.values[idx]);
        }
    }

    let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
    let expected = Inertia {
        positive: 24,
        negative: 7,
        zero: 0,
    };

    for &ordering in &[
        OrderingStrategy::Natural,
        OrderingStrategy::Amd,
        OrderingStrategy::NestedDissection,
        OrderingStrategy::Auto,
    ] {
        let opts = SolverOptions {
            ordering,
            pivot_strategy: PivotStrategy::Aptp,
            max_ir_steps: 4,
            ir_tol: 1e-14,
            ..Default::default()
        };
        let label = format!("disconnected nonsingular ordering={ordering:?}");
        solve_and_check(&mat, opts, expected, 1e-13, Some(1e-11), 4041, &label);
    }
}

#[test]
fn test_isolated_zero_rows_and_cols() {
    // 10x10 matrix:
    // indices 0, 4, 9 are isolated zero rows/cols (3 zero pivots)
    // indices 1, 2, 3: 3x3 SPD -> (3, 0, 0)
    // indices 5, 6: [[0, 3], [3, 0]] -> (1, 1, 0)
    // indices 7, 8: diag(-2, -5) -> (0, 2, 0)
    // Total exact inertia: (4, 3, 3)
    for &explicit_zeros in &[false, true] {
        let n = 10usize;
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();

        if explicit_zeros {
            for &z in &[0usize, 4, 9] {
                rows.push(z);
                cols.push(z);
                vals.push(0.0);
            }
        }

        // 3x3 SPD on 1..=3
        for i in 1..=3 {
            rows.push(i);
            cols.push(i);
            vals.push(5.0);
            if i < 3 {
                rows.push(i + 1);
                cols.push(i);
                vals.push(-1.0);
            }
        }
        // 2x2 zero-diag on 5, 6
        rows.push(6);
        cols.push(5);
        vals.push(3.0);
        // 2 negative 1x1s on 7, 8
        rows.push(7);
        cols.push(7);
        vals.push(-2.0);
        rows.push(8);
        cols.push(8);
        vals.push(-5.0);

        let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
        let expected = Inertia {
            positive: 4,
            negative: 3,
            zero: 3,
        };
        for &ordering in &[OrderingStrategy::Natural, OrderingStrategy::Amd] {
            let opts = SolverOptions {
                ordering,
                static_reg: 0.0,
                ..Default::default()
            };
            let label = format!("isolated-zero explicit={explicit_zeros} ordering={ordering:?}");
            check_singular_matrix(&mat, opts, expected, &label);
        }
    }
}

#[test]
fn test_singular_rank_deficient_blocks_and_odd_tridiag() {
    // 9x9 matrix:
    // [0..4]: 4x4 SPD -> (4, 0, 0)
    // [4..7]: rank-1 outer product v * v^T with v = [1, 2, -1] -> (1, 0, 2)
    // [7..9]: explicit 2x2 zero block -> (0, 0, 2)
    // Exact inertia: (5, 0, 4)
    let n = 9usize;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();

    for i in 0..4 {
        rows.push(i);
        cols.push(i);
        vals.push(4.0);
        if i + 1 < 4 {
            rows.push(i + 1);
            cols.push(i);
            vals.push(-0.5);
        }
    }
    let v = [1.0f64, 2.0, -1.0];
    for j in 0..3 {
        for i in j..3 {
            rows.push(4 + i);
            cols.push(4 + j);
            vals.push(v[i] * v[j]);
        }
    }
    rows.push(7);
    cols.push(7);
    vals.push(0.0);
    rows.push(8);
    cols.push(8);
    vals.push(0.0);

    let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
    let expected = Inertia {
        positive: 5,
        negative: 0,
        zero: 4,
    };
    check_singular_matrix(
        &mat,
        SolverOptions {
            ordering: OrderingStrategy::Natural,
            static_reg: 0.0,
            ..Default::default()
        },
        expected,
        "rank-deficient blocks",
    );

    // Verify static regularization allows non-failing finite solve on the same singular matrix
    let mut reg_solver = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Natural,
        static_reg: 1e-8,
        ..Default::default()
    });
    reg_solver.analyze(&mat).unwrap();
    reg_solver.factor(&mat).unwrap();
    let x = reg_solver.solve(&vec![1.0; n]).unwrap();
    assert_all_finite(&x, "rank-deficient with static_reg");

    // Odd-length (n = 21) zero-diagonal tridiagonal has exact inertia (10, 10, 1)
    let m = 21usize;
    let t_rows: Vec<usize> = (1..m).collect();
    let t_cols: Vec<usize> = (0..(m - 1)).collect();
    let t_vals = vec![1.0f64; m - 1];
    let odd_tridiag = SymCscMatrix::from_triplets(m, &t_rows, &t_cols, &t_vals).unwrap();
    check_singular_matrix(
        &odd_tridiag,
        SolverOptions {
            ordering: OrderingStrategy::Natural,
            static_reg: 0.0,
            ..Default::default()
        },
        Inertia {
            positive: 10,
            negative: 10,
            zero: 1,
        },
        "odd zero-diag tridiag n=21",
    );
}

// ============================================================================
// 5. Ill-conditioned scaled matrices (1e-8 to 1e+8)
// ============================================================================

#[test]
fn test_ill_scaled_entries_1e_minus8_to_1e_plus8_ruiz_and_ir() {
    let n_h = 80usize;
    let n_b = 40usize;
    let n = n_h + n_b;
    let base = build_kkt_matrix(n_h, n_b, false, false, 5050);

    // Diagonal congruence S * base * S with s_i in [1e-4, 1e+4] spread across both
    // primal and dual blocks -> nonzero entries span [< 1e-7, > 1e+7].
    // Preserves exact inertia (80, 40, 0).
    let scales: Vec<f64> = (0..n)
        .map(|i| {
            let frac = if i < n_h {
                (i as f64) / ((n_h - 1) as f64)
            } else {
                ((i - n_h) as f64) / ((n_b - 1) as f64)
            };
            let exp = -4.0 + 8.0 * frac;
            10.0f64.powf(exp)
        })
        .collect();

    let mut scaled_vals = Vec::with_capacity(base.values.len());
    for col in 0..n {
        for idx in base.col_ptr[col]..base.col_ptr[col + 1] {
            let row = base.row_idx[idx];
            scaled_vals.push(base.values[idx] * scales[row] * scales[col]);
        }
    }
    let min_abs = scaled_vals
        .iter()
        .copied()
        .map(f64::abs)
        .filter(|&v| v > 0.0)
        .fold(f64::INFINITY, f64::min);
    let max_abs = scaled_vals
        .iter()
        .copied()
        .map(f64::abs)
        .fold(0.0f64, f64::max);
    assert!(
        min_abs < 1e-7 && max_abs > 1e7,
        "test setup must span 1e-8..1e+8, got [{min_abs:.2e}, {max_abs:.2e}]"
    );

    let scaled_mat =
        SymCscMatrix::from_lower_csc(n, base.col_ptr.clone(), base.row_idx.clone(), scaled_vals)
            .expect("valid scaled CSC");

    let expected = Inertia {
        positive: n_h,
        negative: n_b,
        zero: 0,
    };

    let opts = SolverOptions {
        ordering: OrderingStrategy::Amd,
        pivot_strategy: PivotStrategy::Aptp,
        scaling: true,
        max_ir_steps: 5,
        ir_tol: 1e-13,
        ..Default::default()
    };

    // Case A: Balanced solution x_true[i] = u_i / s_i
    let mut rng = SplitMix64::new(5051);
    let x_balanced: Vec<f64> = (0..n).map(|i| rng.uniform(-1.0, 1.0) / scales[i]).collect();
    let mut b_balanced = vec![0.0f64; n];
    scaled_mat.spmv(&x_balanced, &mut b_balanced);

    let mut solver = NativeHslSolver::new(opts.clone());
    solver.analyze(&scaled_mat).unwrap();
    let stats = solver.factor(&scaled_mat).unwrap().clone();
    assert_eq!(stats.inertia, expected, "ill-scaled inertia mismatch");
    let x_sol = solver.solve(&b_balanced).unwrap();
    assert_all_finite(&x_sol, "ill-scaled balanced solve");
    let berr_bal = scaled_backward_error(&scaled_mat, &x_sol, &b_balanced);
    assert!(
        berr_bal < 1e-12,
        "ill-scaled balanced backward error {berr_bal:.3e} >= 1e-12"
    );

    // Case B: O(1) solution x_true[i] in [-2, 2]
    solve_and_check(
        &scaled_mat,
        opts,
        expected,
        1e-12,
        None,
        5052,
        "ill-scaled O(1) x_true",
    );
}

#[test]
fn test_ill_scaled_plus_graded_spectrum_ir() {
    // Indefinite banded matrix whose diagonal eigenvalues span [1e-5, 1.0] (both signs),
    // THEN conjugated by S with s_i in [1e-4, 1e+4] -> both extreme scaling and ill-conditioning.
    let n = 80usize;
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut vals = Vec::new();

    let scales: Vec<f64> = (0..n)
        .map(|i| 10.0f64.powf(-4.0 + 8.0 * (i as f64) / ((n - 1) as f64)))
        .collect();

    let mut pos = 0usize;
    let mut neg = 0usize;
    for i in 0..n {
        let sign = if i % 2 == 0 {
            pos += 1;
            1.0
        } else {
            neg += 1;
            -1.0
        };
        // Graded eigenvalue magnitude in [1e-5, 1.0]
        let mag = 10.0f64.powf(-5.0 * (i as f64) / ((n - 1) as f64));
        rows.push(i);
        cols.push(i);
        vals.push(sign * mag * scales[i] * scales[i]);
        if i + 1 < n {
            let next_mag = 10.0f64.powf(-5.0 * ((i + 1) as f64) / ((n - 1) as f64));
            let off = 0.2 * mag.min(next_mag);
            rows.push(i + 1);
            cols.push(i);
            vals.push(off * scales[i + 1] * scales[i]);
        }
    }

    let mat = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();
    let opts = SolverOptions {
        ordering: OrderingStrategy::Amd,
        pivot_strategy: PivotStrategy::Rook,
        scaling: true,
        max_ir_steps: 6,
        ir_tol: 1e-13,
        ..Default::default()
    };
    solve_and_check(
        &mat,
        opts,
        Inertia {
            positive: pos,
            negative: neg,
            zero: 0,
        },
        1e-12,
        None,
        5099,
        "ill-scaled + graded spectrum",
    );
}

// ============================================================================
// 6. Ordering x PivotStrategy x Thread-Count Parity (2D & 3D Grid KKT)
// ============================================================================

fn run_parity_matrix_sweep(mat: &SymCscMatrix, expected_inertia: Inertia, seed: u64, label: &str) {
    let (x_true, b) = make_rhs(mat, seed);
    let orderings = [
        OrderingStrategy::Natural,
        OrderingStrategy::Amd,
        OrderingStrategy::NestedDissection,
        OrderingStrategy::Auto,
    ];
    let pivots = [
        PivotStrategy::BunchKaufman,
        PivotStrategy::Rook,
        PivotStrategy::Aptp,
    ];
    let thread_counts = [1usize, 4, 8];

    let mut x_ref: Option<Vec<f64>> = None;

    for &ordering in &orderings {
        for &pivot_strategy in &pivots {
            for &num_threads in &thread_counts {
                let opts = SolverOptions {
                    ordering,
                    pivot_strategy,
                    num_threads,
                    nemin: 16,
                    max_ir_steps: 4,
                    ir_tol: 1e-13,
                    ..Default::default()
                };
                let cfg = format!(
                    "{label} [ordering={ordering:?}, pivot={pivot_strategy:?}, threads={num_threads}]"
                );
                let mut solver = NativeHslSolver::new(opts);
                solver
                    .analyze(mat)
                    .unwrap_or_else(|e| panic!("{cfg}: analyze failed: {e:?}"));
                let stats = solver
                    .factor(mat)
                    .unwrap_or_else(|e| panic!("{cfg}: factor failed: {e:?}"))
                    .clone();
                assert_eq!(
                    stats.inertia, expected_inertia,
                    "{cfg}: inertia mismatch (got {:?}, expected {:?})",
                    stats.inertia, expected_inertia
                );
                let x = solver
                    .solve(&b)
                    .unwrap_or_else(|e| panic!("{cfg}: solve failed: {e:?}"));
                assert_all_finite(&x, &cfg);

                let berr = scaled_backward_error(mat, &x, &b);
                assert!(berr < 1e-12, "{cfg}: backward error {berr:.3e} >= 1e-12");

                let err_true = relative_error(&x, &x_true);
                assert!(
                    err_true < 1e-10,
                    "{cfg}: error vs x_true {err_true:.3e} >= 1e-10"
                );

                if let Some(ref xref) = x_ref {
                    let agree = relative_error(&x, xref);
                    assert!(
                        agree < 1e-10,
                        "{cfg}: solution disagreement vs reference {agree:.3e} >= 1e-10"
                    );
                } else {
                    x_ref = Some(x);
                }
            }
        }
    }
}

#[test]
fn test_parity_2d_grid_kkt_all_combinations() {
    let (mat, n_h, n_b) = build_2d_grid_kkt(10, 10, 40, 6001);
    run_parity_matrix_sweep(
        &mat,
        Inertia {
            positive: n_h,
            negative: n_b,
            zero: 0,
        },
        6002,
        "2D-grid-KKT(10x10)",
    );
}

#[test]
fn test_parity_3d_grid_kkt_all_combinations() {
    let (mat, n_h, n_b) = build_3d_grid_kkt(5, 5, 4, 35, 6101);
    run_parity_matrix_sweep(
        &mat,
        Inertia {
            positive: n_h,
            negative: n_b,
            zero: 0,
        },
        6102,
        "3D-grid-KKT(5x5x4)",
    );
}

#[test]
fn test_multithreaded_larger_2d_grid_kkt() {
    let (mat, n_h, n_b) = build_2d_grid_kkt(16, 16, 96, 6201);
    let expected = Inertia {
        positive: n_h,
        negative: n_b,
        zero: 0,
    };
    let (_x_true, b) = make_rhs(&mat, 6202);
    let mut x_ref: Option<Vec<f64>> = None;

    for &num_threads in &[1usize, 4, 8] {
        let opts = SolverOptions {
            ordering: OrderingStrategy::NestedDissection,
            pivot_strategy: PivotStrategy::Aptp,
            nemin: 8,
            num_threads,
            max_ir_steps: 4,
            ir_tol: 1e-13,
            ..Default::default()
        };
        let mut solver = NativeHslSolver::new(opts);
        solver.analyze(&mat).unwrap();
        let stats = solver.factor(&mat).unwrap().clone();
        assert_eq!(stats.inertia, expected);
        let x = solver.solve(&b).unwrap();
        let berr = scaled_backward_error(&mat, &x, &b);
        assert!(berr < 1e-12, "threads={num_threads}: berr={berr:.3e}");
        if let Some(ref xref) = x_ref {
            assert!(relative_error(&x, xref) < 1e-10);
        } else {
            x_ref = Some(x);
        }
    }
}

// ============================================================================
// 7. Reuse symbolic analysis across IPOPT-like interior-point iterations
// ============================================================================

#[test]
fn test_reuse_symbolic_analysis_ipopt_iterations() {
    let n_h = 100usize;
    let n_b = 50usize;
    let n = n_h + n_b;

    // 12 IPOPT-like scenarios on a fixed lower-CSC sparsity pattern:
    // (label, num_neg_hessian_diags, delta_w, delta_c, barrier_spike, hess_scale)
    let scenarios: &[(&str, usize, f64, f64, f64, f64)] = &[
        ("iter0_initial_spd", 0, 0.0, 0.0, 1.0, 1.0),
        ("iter1_nonconvex_10neg", 10, 0.0, 0.0, 1.0, 1.0),
        ("iter2_primal_reg_restores_inertia", 10, 40.0, 0.0, 1.0, 1.0),
        ("iter3_primal_and_dual_reg", 10, 50.0, 1e-6, 1.0, 1.2),
        ("iter4_nonconvex_5neg", 5, 0.0, 1e-8, 1.0, 0.8),
        ("iter5_mild_barrier", 0, 0.0, 1e-8, 1e2, 1.5),
        ("iter6_strong_barrier", 0, 0.0, 1e-9, 1e5, 0.9),
        ("iter7_extreme_active_bounds", 0, 0.0, 1e-10, 1e7, 1.1),
        ("iter8_mixed_small_and_large_diag", 0, 0.0, 0.0, 1e6, 0.5),
        ("iter9_dual_reg_larger", 0, 1e-4, 1e-3, 1e3, 2.0),
        ("iter10_nonconvex_15neg_dual_reg", 15, 0.0, 1e-5, 1.0, 1.0),
        ("iter11_final_clean_zero_dual_diag", 0, 0.0, 0.0, 1.0, 1.0),
    ];

    // Build fixed sparsity pattern with explicit diagonals on ALL n columns (both primal & dual).
    // Constraint block B couples duals `n_h..n` to primal `0..n_b`, leaving primal `n_b..n_h`
    // free of B so negative Hessian curvature on `n_b..n_b+neg_count` shifts inertia deterministically
    // to `(n_h - neg_count, n_b + neg_count, 0)` until primal regularization `delta_w` restores SPD.
    let mut rows = Vec::new();
    let mut cols = Vec::new();
    let mut base_vals = Vec::new();
    let mut rng0 = SplitMix64::new(7200);

    // Primal block H: tridiagonal + positive diagonal
    for i in 0..n_h {
        rows.push(i);
        cols.push(i);
        base_vals.push(6.0 + rng0.uniform(0.0, 2.0));
        if i + 1 < n_h {
            rows.push(i + 1);
            cols.push(i);
            base_vals.push(-0.2);
        }
    }
    // Constraint block B + explicit zero dual diagonals
    for r in 0..n_b {
        let dual = n_h + r;
        rows.push(dual);
        cols.push(r);
        base_vals.push(3.0);
        if r + 1 < n_b {
            rows.push(dual);
            cols.push(r + 1);
            base_vals.push(0.25);
        }
        rows.push(dual);
        cols.push(dual);
        base_vals.push(0.0);
    }

    let ipopt_base = SymCscMatrix::from_triplets(n, &rows, &cols, &base_vals).unwrap();
    let cp = ipopt_base.col_ptr.clone();
    let ri = ipopt_base.row_idx.clone();

    let mut ipopt_solver = NativeHslSolver::new(SolverOptions {
        ordering: OrderingStrategy::Auto,
        pivot_strategy: PivotStrategy::Aptp,
        scaling: true,
        max_ir_steps: 4,
        ir_tol: 1e-13,
        ..Default::default()
    });
    // Analyze EXACTLY ONCE for the entire IPOPT trajectory
    ipopt_solver
        .analyze(&ipopt_base)
        .expect("IPOPT symbolic analyze");

    for (iter_idx, &(name, neg_count, delta_w, delta_c, barrier_spike, hess_scale)) in
        scenarios.iter().enumerate()
    {
        let mut rng = SplitMix64::new(7300 + iter_idx as u64);
        let mut vals = ipopt_base.values.clone();
        for col in 0..n {
            for p in cp[col]..cp[col + 1] {
                let row = ri[p];
                if row < n_h && col < n_h {
                    if row == col {
                        if neg_count > 0 && col >= n_b && col < n_b + neg_count {
                            vals[p] = -15.0 + delta_w;
                        } else {
                            let barrier = if col % 4 == 0 {
                                barrier_spike
                            } else if barrier_spike > 1e3 && col % 4 == 1 {
                                1.0
                            } else {
                                1.0
                            };
                            vals[p] = ipopt_base.values[p] * hess_scale * barrier + delta_w;
                        }
                    } else {
                        vals[p] = ipopt_base.values[p] * rng.uniform(0.8, 1.0);
                    }
                } else if row >= n_h && col < n_h {
                    vals[p] = ipopt_base.values[p] * rng.uniform(0.9, 1.1);
                } else if row == col && row >= n_h {
                    vals[p] = -delta_c;
                }
            }
        }

        let mat_k = SymCscMatrix::from_lower_csc(n, cp.clone(), ri.clone(), vals).unwrap();
        let expected_neg_from_h = if neg_count > 0 && (-15.0 + delta_w) < 0.0 {
            neg_count
        } else {
            0
        };
        let expected_inertia = Inertia {
            positive: n_h - expected_neg_from_h,
            negative: n_b + expected_neg_from_h,
            zero: 0,
        };

        let stats = ipopt_solver
            .factor(&mat_k)
            .unwrap_or_else(|e| panic!("IPOPT {name}: factor failed: {e:?}"))
            .clone();
        assert_eq!(
            stats.inertia, expected_inertia,
            "IPOPT {name}: inertia mismatch (got {:?}, expected {:?})",
            stats.inertia, expected_inertia
        );

        // Two solves per factorization (predictor + corrector RHS)
        for rhs_k in 0..2u64 {
            let (_x_true, b) = make_rhs(&mat_k, 7400 + iter_idx as u64 * 10 + rhs_k);
            let x = ipopt_solver
                .solve(&b)
                .unwrap_or_else(|e| panic!("IPOPT {name} rhs={rhs_k}: solve failed: {e:?}"));
            assert_all_finite(&x, name);
            let berr = scaled_backward_error(&mat_k, &x, &b);
            assert!(
                berr < 1e-12,
                "IPOPT {name} rhs={rhs_k}: backward error {berr:.3e} >= 1e-12"
            );
        }
    }
}

// ============================================================================
// 8. Input validation & edge cases
// ============================================================================

#[test]
fn test_validation_nan_and_inf_inputs() {
    for &bad in &[f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let res_t = SymCscMatrix::from_triplets(2, &[0, 1], &[0, 1], &[1.0, bad]);
        assert!(
            matches!(res_t, Err(SolverError::NonFiniteInput(_))),
            "from_triplets should reject {bad} with NonFiniteInput, got {res_t:?}"
        );

        let res_c = SymCscMatrix::from_lower_csc(2, vec![0, 1, 2], vec![0, 1], vec![bad, 1.0]);
        assert!(
            matches!(res_c, Err(SolverError::NonFiniteInput(_))),
            "from_lower_csc should reject {bad} with NonFiniteInput, got {res_c:?}"
        );
    }
}

#[test]
fn test_validation_out_of_bounds_and_malformed_csc() {
    // Out-of-bounds row/col in triplets
    assert!(SymCscMatrix::from_triplets(3, &[3], &[0], &[1.0]).is_err());
    assert!(SymCscMatrix::from_triplets(3, &[0], &[3], &[1.0]).is_err());
    // Mismatched triplet slice lengths
    assert!(SymCscMatrix::from_triplets(3, &[0, 1], &[0], &[1.0, 2.0]).is_err());
    assert!(SymCscMatrix::from_triplets(3, &[0], &[0], &[1.0, 2.0]).is_err());

    // Wrong col_ptr length
    assert!(SymCscMatrix::from_lower_csc(2, vec![0, 1], vec![0], vec![1.0]).is_err());
    // col_ptr[0] != 0
    assert!(SymCscMatrix::from_lower_csc(1, vec![1, 1], vec![], vec![]).is_err());
    // Non-monotonic col_ptr
    assert!(SymCscMatrix::from_lower_csc(2, vec![0, 2, 1], vec![0, 1], vec![1.0, 1.0]).is_err());
    // col_ptr[n] != row_idx.len()
    assert!(SymCscMatrix::from_lower_csc(2, vec![0, 1, 3], vec![0, 1], vec![1.0, 1.0]).is_err());
    // row_idx.len() != values.len()
    assert!(SymCscMatrix::from_lower_csc(2, vec![0, 1, 2], vec![0, 1], vec![1.0]).is_err());
    // Out-of-bounds row index in CSC
    assert!(SymCscMatrix::from_lower_csc(2, vec![0, 1, 2], vec![2, 1], vec![1.0, 1.0]).is_err());
    // Upper-triangle entry (row < col) in lower CSC
    assert!(
        SymCscMatrix::from_lower_csc(2, vec![0, 1, 2], vec![0, 0], vec![2.0, 1.0]).is_err(),
        "from_lower_csc must reject row < col"
    );
}

#[test]
fn test_validation_unsorted_and_duplicate_csc() {
    // Unsorted row indices within column 0: [2, 1]
    let unsorted = SymCscMatrix::from_lower_csc(
        3,
        vec![0, 2, 3, 4],
        vec![2, 1, 1, 2],
        vec![1.0, 1.0, 4.0, 4.0],
    );
    assert!(
        matches!(unsorted, Err(SolverError::InvalidMatrix(_))),
        "unsorted CSC must return InvalidMatrix, got {unsorted:?}"
    );

    // Duplicate row indices within column 0: [0, 1, 1]
    let duplicate = SymCscMatrix::from_lower_csc(
        3,
        vec![0, 3, 4, 5],
        vec![0, 1, 1, 1, 2],
        vec![4.0, 0.5, 0.5, 4.0, 4.0],
    );
    assert!(
        matches!(duplicate, Err(SolverError::InvalidMatrix(_))),
        "duplicate CSC row indices must return InvalidMatrix, got {duplicate:?}"
    );

    // Contrast: from_triplets MUST accept unsorted, upper-triangle, and duplicate triplets
    let mat = SymCscMatrix::from_triplets(
        3,
        &[0, 2, 0, 1, 2, 1, 0],
        &[2, 2, 0, 1, 0, 0, 0],
        &[0.5, 5.0, 2.0, 4.0, 0.5, -1.0, 2.0],
    )
    .expect("from_triplets should sort, mirror upper->lower, and sum duplicates");
    // Expected matrix:
    // [[ 4, -1, 1 ],
    //  [-1,  4, 0 ],
    //  [ 1,  0, 5 ]]
    let mut y = vec![0.0; 3];
    mat.spmv(&[1.0, 2.0, 3.0], &mut y);
    assert!((y[0] - (4.0 - 2.0 + 3.0)).abs() < 1e-14);
    assert!((y[1] - (-1.0 + 8.0)).abs() < 1e-14);
    assert!((y[2] - (1.0 + 15.0)).abs() < 1e-14);
}

#[test]
fn test_validation_rhs_length_and_call_order() {
    let mat = SymCscMatrix::from_triplets(3, &[0, 1, 2], &[0, 1, 2], &[2.0, -3.0, 4.0]).unwrap();
    let mut solver = NativeHslSolver::new(SolverOptions::default());

    // Solve before analyze/factor
    assert!(solver.solve(&[1.0, 2.0, 3.0]).is_err());

    // Solve after analyze but before factor
    solver.analyze(&mat).unwrap();
    assert!(solver.solve(&[1.0, 2.0, 3.0]).is_err());

    // Wrong RHS lengths after factor
    solver.factor(&mat).unwrap();
    for bad_rhs in [&[][..], &[1.0, 2.0][..], &[1.0, 2.0, 3.0, 4.0][..]] {
        let res = solver.solve(bad_rhs);
        assert!(
            matches!(res, Err(SolverError::InvalidDimensions(_))),
            "expected InvalidDimensions for rhs len {}, got {res:?}",
            bad_rhs.len()
        );
    }
}

#[test]
fn test_edge_cases_n0_and_n1_positive_negative_zero() {
    // n = 0: must not panic (either clean Ok empty solve or clean Err)
    if let Ok(mat0) = SymCscMatrix::from_lower_csc(0, vec![0], vec![], vec![]) {
        let mut solver = NativeHslSolver::new(SolverOptions::default());
        if solver.analyze(&mat0).is_ok() && solver.factor(&mat0).is_ok() {
            assert_eq!(solver.inertia(), Some(Inertia::default()));
            let x = solver.solve(&[]).expect("0x0 solve should succeed");
            assert!(x.is_empty());
        }
    }
    let _ = SymCscMatrix::from_triplets(0, &[], &[], &[]);

    // n = 1 positive: [[5.0]] * x = [15.0] => x = [3.0]
    let mat1_pos = SymCscMatrix::from_triplets(1, &[0], &[0], &[5.0]).unwrap();
    let mut s_pos = NativeHslSolver::new(SolverOptions::default());
    s_pos.analyze(&mat1_pos).unwrap();
    let st_pos = s_pos.factor(&mat1_pos).unwrap().clone();
    assert_eq!(
        st_pos.inertia,
        Inertia {
            positive: 1,
            negative: 0,
            zero: 0
        }
    );
    let x_pos = s_pos.solve(&[15.0]).unwrap();
    assert!((x_pos[0] - 3.0).abs() < 1e-14);

    // n = 1 negative: [[-4.0]] * x = [10.0] => x = [-2.5] across all orderings & pivot strategies
    let mat1_neg = SymCscMatrix::from_triplets(1, &[0], &[0], &[-4.0]).unwrap();
    for &ordering in &[
        OrderingStrategy::Natural,
        OrderingStrategy::Amd,
        OrderingStrategy::NestedDissection,
        OrderingStrategy::Auto,
    ] {
        for &pivot_strategy in &[
            PivotStrategy::BunchKaufman,
            PivotStrategy::Rook,
            PivotStrategy::Aptp,
        ] {
            let mut s_neg = NativeHslSolver::new(SolverOptions {
                ordering,
                pivot_strategy,
                ..Default::default()
            });
            s_neg.analyze(&mat1_neg).unwrap();
            let st_neg = s_neg.factor(&mat1_neg).unwrap().clone();
            assert_eq!(
                st_neg.inertia,
                Inertia {
                    positive: 0,
                    negative: 1,
                    zero: 0
                },
                "1x1 negative inertia mismatch ({ordering:?}, {pivot_strategy:?})"
            );
            let x_neg = s_neg.solve(&[10.0]).unwrap();
            assert!(
                (x_neg[0] - (-2.5)).abs() < 1e-14,
                "1x1 negative solve got {}, expected -2.5",
                x_neg[0]
            );
        }
    }

    // n = 1 zero: [[0.0]] -> singular with zero_pivots == 1, no NaN/panic
    let mat1_zero = SymCscMatrix::from_triplets(1, &[0], &[0], &[0.0]).unwrap();
    check_singular_matrix(
        &mat1_zero,
        SolverOptions {
            static_reg: 0.0,
            ..Default::default()
        },
        Inertia {
            positive: 0,
            negative: 0,
            zero: 1,
        },
        "1x1 zero",
    );
}

// ============================================================================
// 9. C-ABI Smoke Tests (`native_hsl::ffi::c_api::*`)
// ============================================================================

#[test]
fn test_c_abi_smoke_valid_null_and_nan() {
    use native_hsl::ffi::c_api::{
        NATIVE_HSL_ERR_INVALID_ARGS, NATIVE_HSL_OK, NativeHslHandle, NativeHslOptions,
        NativeHslStats, native_hsl_analyze_csc, native_hsl_analyze_triplets, native_hsl_create,
        native_hsl_default_options, native_hsl_destroy, native_hsl_factor_csc,
        native_hsl_factor_triplets, native_hsl_get_stats, native_hsl_solve,
    };
    use std::ptr;

    // 4x4 zero-diagonal KKT matrix:
    // H = [[4, 1], [1, 3]], B = [[2, 0], [0, 2]], zero dual block
    // Lower CSC (0-based):
    // col 0: rows [0, 1, 2], vals [4.0, 1.0, 2.0]
    // col 1: rows [1, 3],    vals [3.0, 2.0]
    // col 2: rows [],        vals []
    // col 3: rows [],        vals []
    let n: i64 = 4;
    let col_ptr: [i64; 5] = [0, 3, 5, 5, 5];
    let row_idx: [i64; 5] = [0, 1, 2, 1, 3];
    let values: [f64; 5] = [4.0, 1.0, 2.0, 3.0, 2.0];

    // True solution x = [1.0, -2.0, 0.5, 3.0]
    // b = A * x = [3.0, 1.0, 2.0, -4.0]
    let rhs: [f64; 4] = [3.0, 1.0, 2.0, -4.0];
    let x_true: [f64; 4] = [1.0, -2.0, 0.5, 3.0];
    let mut sol: [f64; 4] = [0.0; 4];

    // Default options & null pointer rejection
    assert_eq!(
        native_hsl_default_options(ptr::null_mut()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    let mut c_opts = NativeHslOptions::default();
    assert_eq!(native_hsl_default_options(&mut c_opts), NATIVE_HSL_OK);

    // Null handle / out-pointer checks must return NATIVE_HSL_ERR_INVALID_ARGS without panicking
    assert_eq!(
        native_hsl_create(ptr::null(), ptr::null_mut()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    assert_eq!(
        native_hsl_destroy(ptr::null_mut()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    assert_eq!(
        native_hsl_analyze_csc(ptr::null_mut(), n, col_ptr.as_ptr(), row_idx.as_ptr()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    assert_eq!(
        native_hsl_factor_csc(
            ptr::null_mut(),
            n,
            col_ptr.as_ptr(),
            row_idx.as_ptr(),
            values.as_ptr()
        ),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    assert_eq!(
        native_hsl_solve(ptr::null_mut(), n, rhs.as_ptr(), sol.as_mut_ptr()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    let mut stats = NativeHslStats::default();
    assert_eq!(
        native_hsl_get_stats(ptr::null(), &mut stats),
        NATIVE_HSL_ERR_INVALID_ARGS
    );

    // Create handle with default options (null options pointer)
    let mut handle: *mut NativeHslHandle = ptr::null_mut();
    assert_eq!(native_hsl_create(ptr::null(), &mut handle), NATIVE_HSL_OK);
    assert!(!handle.is_null(), "native_hsl_create yielded null handle");

    // Null array pointer checks with valid handle
    assert_eq!(
        native_hsl_analyze_csc(handle, n, ptr::null(), row_idx.as_ptr()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    assert_eq!(
        native_hsl_analyze_csc(handle, n, col_ptr.as_ptr(), ptr::null()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    assert_eq!(
        native_hsl_factor_csc(handle, n, col_ptr.as_ptr(), row_idx.as_ptr(), ptr::null()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    assert_eq!(
        native_hsl_solve(handle, n, ptr::null(), sol.as_mut_ptr()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    assert_eq!(
        native_hsl_solve(handle, n, rhs.as_ptr(), ptr::null_mut()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );
    assert_eq!(
        native_hsl_get_stats(handle, ptr::null_mut()),
        NATIVE_HSL_ERR_INVALID_ARGS
    );

    // Valid analyze -> reject NaN factor -> valid factor -> stats/inertia -> solve
    assert_eq!(
        native_hsl_analyze_csc(handle, n, col_ptr.as_ptr(), row_idx.as_ptr()),
        NATIVE_HSL_OK,
        "C-ABI analyze_csc failed"
    );

    let nan_values: [f64; 5] = [4.0, f64::NAN, 2.0, 3.0, 2.0];
    assert_eq!(
        native_hsl_factor_csc(
            handle,
            n,
            col_ptr.as_ptr(),
            row_idx.as_ptr(),
            nan_values.as_ptr()
        ),
        NATIVE_HSL_ERR_INVALID_ARGS,
        "C-ABI factor_csc must reject NaN values"
    );

    assert_eq!(
        native_hsl_factor_csc(
            handle,
            n,
            col_ptr.as_ptr(),
            row_idx.as_ptr(),
            values.as_ptr()
        ),
        NATIVE_HSL_OK,
        "C-ABI factor_csc failed"
    );

    assert_eq!(
        native_hsl_get_stats(handle, &mut stats),
        NATIVE_HSL_OK,
        "C-ABI get_stats failed"
    );
    assert_eq!(
        (stats.inertia_pos, stats.inertia_neg, stats.inertia_zero),
        (2, 2, 0),
        "C-ABI inertia mismatch"
    );

    // Valid out-of-place solve
    assert_eq!(
        native_hsl_solve(handle, n, rhs.as_ptr(), sol.as_mut_ptr()),
        NATIVE_HSL_OK,
        "C-ABI solve failed"
    );
    for i in 0..4 {
        assert!(
            (sol[i] - x_true[i]).abs() < 1e-12,
            "C-ABI sol[{i}] = {}, expected {}",
            sol[i],
            x_true[i]
        );
    }

    // Valid in-place aliased solve (rhs == sol)
    let mut inplace = rhs;
    assert_eq!(
        native_hsl_solve(handle, n, inplace.as_ptr(), inplace.as_mut_ptr()),
        NATIVE_HSL_OK,
        "C-ABI aliased solve failed"
    );
    for i in 0..4 {
        assert!((inplace[i] - x_true[i]).abs() < 1e-12);
    }

    // NaN and Inf RHS must be rejected cleanly
    let nan_rhs: [f64; 4] = [3.0, f64::NAN, 2.0, -4.0];
    assert_eq!(
        native_hsl_solve(handle, n, nan_rhs.as_ptr(), sol.as_mut_ptr()),
        NATIVE_HSL_ERR_INVALID_ARGS,
        "C-ABI solve must reject NaN RHS"
    );
    let inf_rhs: [f64; 4] = [3.0, 1.0, f64::INFINITY, -4.0];
    assert_eq!(
        native_hsl_solve(handle, n, inf_rhs.as_ptr(), sol.as_mut_ptr()),
        NATIVE_HSL_ERR_INVALID_ARGS,
        "C-ABI solve must reject Inf RHS"
    );

    // Triplet C-ABI smoke test on the same 4x4 KKT system (with upper-triangle entry & duplicate)
    let t_rows: [i64; 6] = [0, 0, 2, 1, 3, 0];
    let t_cols: [i64; 6] = [0, 1, 0, 1, 1, 0];
    let t_vals: [f64; 6] = [2.0, 1.0, 2.0, 3.0, 2.0, 2.0];
    assert_eq!(
        native_hsl_analyze_triplets(handle, n, 6, t_rows.as_ptr(), t_cols.as_ptr()),
        NATIVE_HSL_OK
    );
    assert_eq!(
        native_hsl_factor_triplets(
            handle,
            n,
            6,
            t_rows.as_ptr(),
            t_cols.as_ptr(),
            t_vals.as_ptr()
        ),
        NATIVE_HSL_OK
    );
    assert_eq!(
        native_hsl_solve(handle, n, rhs.as_ptr(), sol.as_mut_ptr()),
        NATIVE_HSL_OK
    );
    for i in 0..4 {
        assert!((sol[i] - x_true[i]).abs() < 1e-12);
    }

    assert_eq!(native_hsl_destroy(handle), NATIVE_HSL_OK);
}

// ============================================================================
// 10. Per-Pivot Cancellation Floor & Soundness Regression Tests (v1.0.1)
// ============================================================================

#[test]
fn test_per_pivot_cancellation_floor_3x3_and_171_block_compact() {
    let t = (2.0f64).powi(-13);
    // Rank-2 3x3 block: [[9, 3, 3t], [3, 1, t], [3t, t, 2t^2]]
    // Exact inertia: (2, 0, 1). A global front_min guard drops eff_tol below 1e-16 roundoff;
    // the per-pivot cancellation floor gamma_k cleanly flags the cancelled pivot as zero.
    let single = SymCscMatrix::from_triplets(
        3,
        &[0, 1, 2, 1, 2, 2],
        &[0, 0, 0, 1, 1, 2],
        &[9.0, 3.0, 3.0 * t, 1.0, t, 2.0 * t * t],
    )
    .unwrap();

    for scaling in [false, true] {
        for ord in [OrderingStrategy::Natural, OrderingStrategy::Auto] {
            let mut solver = NativeHslSolver::new(SolverOptions {
                small_pivot_tol: 1e-15,
                scaling,
                ordering: ord,
                num_threads: 1,
                max_ir_steps: 0,
                ..Default::default()
            });
            let st = solver.factor(&single).unwrap();
            assert_eq!(
                st.inertia,
                Inertia {
                    positive: 2,
                    negative: 0,
                    zero: 1,
                },
                "3x3 cancellation block failed (scaling={scaling}, ord={ord:?})"
            );
            let st_ref = solver.refactor_values(&single.values).unwrap();
            assert_eq!(
                st_ref.inertia,
                Inertia {
                    positive: 2,
                    negative: 0,
                    zero: 1,
                },
                "3x3 refactor failed (scaling={scaling}, ord={ord:?})"
            );
        }
    }

    // 171 independent 3x3 blocks (n = 513) exercises the compact narrow-band path + refactor replay.
    let nblocks = 171usize;
    let n = 3 * nblocks;
    let mut rows = Vec::with_capacity(6 * nblocks);
    let mut cols = Vec::with_capacity(6 * nblocks);
    let mut vals = Vec::with_capacity(6 * nblocks);
    for b in 0..nblocks {
        let o = 3 * b;
        rows.extend_from_slice(&[o, o + 1, o + 2, o + 1, o + 2, o + 2]);
        cols.extend_from_slice(&[o, o, o, o + 1, o + 1, o + 2]);
        vals.extend_from_slice(&[9.0, 3.0, 3.0 * t, 1.0, t, 2.0 * t * t]);
    }
    let big = SymCscMatrix::from_triplets(n, &rows, &cols, &vals).unwrap();

    for scaling in [false, true] {
        let mut solver = NativeHslSolver::new(SolverOptions {
            small_pivot_tol: 1e-15,
            scaling,
            ordering: OrderingStrategy::Natural,
            num_threads: 1,
            max_ir_steps: 0,
            ..Default::default()
        });
        let st = solver.factor(&big).unwrap();
        assert_eq!(
            st.inertia,
            Inertia {
                positive: 2 * nblocks,
                negative: 0,
                zero: nblocks,
            },
            "171-block compact factor failed (scaling={scaling})"
        );
        let st_ref = solver.refactor_values(&big.values).unwrap();
        assert_eq!(
            st_ref.inertia,
            Inertia {
                positive: 2 * nblocks,
                negative: 0,
                zero: nblocks,
            },
            "171-block compact refactor failed (scaling={scaling})"
        );
    }
}

#[test]
fn test_licq_duplicate_constraint_kkt_rank_deficiency_suite() {
    struct XorShift64(u64);
    impl XorShift64 {
        fn u(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }
        fn s(&mut self) -> f64 {
            2.0 * self.u() - 1.0
        }
        fn i(&mut self, n: usize) -> usize {
            (self.u() * n as f64) as usize % n
        }
    }

    let make_licq =
        |r: &mut XorShift64, n: usize, m: usize, small: f64, big: f64| -> SymCscMatrix {
            let (mut ri, mut ci, mut v) = (Vec::new(), Vec::new(), Vec::new());
            for i in 0..n {
                ri.push(i);
                ci.push(i);
                v.push(if i == 0 { big } else { 1.0 + r.u() });
            }
            let mut j = vec![vec![0.0; n]; m];
            for a in 0..m - 1 {
                for b in 0..n {
                    j[a][b] = r.s();
                }
            }
            j[m - 1] = j[0].clone();
            for a in 0..m {
                for b in 0..n {
                    ri.push(n + a);
                    ci.push(b);
                    v.push(j[a][b]);
                }
            }
            let s = n + m;
            ri.push(s);
            ci.push(s);
            v.push(small);
            ri.push(s);
            ci.push(n + 1);
            v.push(-1.0);
            SymCscMatrix::from_triplets(s + 1, &ri, &ci, &v).unwrap()
        };

    let mut total = 0usize;
    let mut detected = 0usize;
    for ord in [OrderingStrategy::Natural, OrderingStrategy::Auto] {
        for scaling in [false, true] {
            for big in [1.0, 1e10] {
                for small in [1.0, 1e-6, 1e-9, 1e-10, 1e-12] {
                    let mut r = XorShift64(88172645463325252);
                    for _ in 0..50 {
                        let n = 6 + r.i(10);
                        let m = 3 + r.i(3);
                        let a = make_licq(&mut r, n, m, small, big);
                        let mut solver = NativeHslSolver::new(SolverOptions {
                            small_pivot_tol: 1e-15,
                            scaling,
                            ordering: ord,
                            num_threads: 1,
                            max_ir_steps: 0,
                            ..Default::default()
                        });
                        let st = solver.factor(&a).unwrap();
                        total += 1;
                        if st.inertia.zero == 1
                            && st.inertia.positive == n + 1
                            && st.inertia.negative == m - 1
                        {
                            detected += 1;
                        }
                    }
                }
            }
        }
    }
    assert_eq!(
        detected,
        total,
        "LICQ rank-deficiency detection rate {detected}/{total} ({:.2}%) < 100%",
        (detected as f64 / total as f64) * 100.0
    );
}

#[test]
fn test_solve_plan_factor_id_mismatch_safe_fallback() {
    use native_hsl::numeric::multifrontal::factor_multifrontal;
    use native_hsl::numeric::solve::{SolvePlan, SolveWorkspace, solve_in_place_par_ws};
    use native_hsl::parallel::dag_pool::DagThreadPool;
    use native_hsl::symbolic::analyze;

    let mat_a = build_kkt_matrix(20, 10, false, false, 9101);
    let mat_b = build_kkt_matrix(40, 20, false, false, 9102);
    let opts = SolverOptions {
        num_threads: 2,
        ..Default::default()
    };

    let pool = DagThreadPool::new(2);
    let sym_a = analyze(&mat_a, &opts).unwrap();
    let fac_a = factor_multifrontal(&mat_a, &sym_a, &opts, &pool).unwrap();
    let sym_b = analyze(&mat_b, &opts).unwrap();
    let fac_b = factor_multifrontal(&mat_b, &sym_b, &opts, &pool).unwrap();

    // Build a SolvePlan for `fac_b` (n=60) and pass it with `fac_a` (n=30).
    let wrong_plan = SolvePlan::build(&fac_b, &sym_b, 2);
    let mut ws = SolveWorkspace::for_factor(&fac_a);

    let x_true: Vec<f64> = (0..mat_a.n).map(|i| (i as f64 * 0.17).sin()).collect();
    let mut rhs = vec![0.0; mat_a.n];
    mat_a.spmv(&x_true, &mut rhs);

    solve_in_place_par_ws(&fac_a, &sym_a, &mut rhs, &pool, Some(&wrong_plan), &mut ws);
    let berr = scaled_backward_error(&mat_a, &rhs, &{
        let mut b = vec![0.0; mat_a.n];
        mat_a.spmv(&x_true, &mut b);
        b
    });
    assert!(
        berr < 1e-12,
        "mismatched SolvePlan fallback failed: berr={berr:.3e}"
    );
}

#[test]
#[should_panic(expected = "dimension")]
fn test_compact_factor_smaller_sym_panics_instead_of_oob() {
    use native_hsl::numeric::multifrontal::factor_multifrontal;
    use native_hsl::numeric::solve::{SolveWorkspace, solve_in_place_ws};
    use native_hsl::parallel::dag_pool::DagThreadPool;
    use native_hsl::symbolic::analyze;

    // Build a narrow-band 1D chain (n = 600) that triggers the CompactFactor path,
    // and pair it with a smaller SymbolicAnalysis (n = 16) + mutated factor.n = 16.
    // Must panic cleanly via compact.n / factor.n assertions rather than indexing OOB.
    let n_big = 600usize;
    let mut rows = Vec::with_capacity(2 * n_big);
    let mut cols = Vec::with_capacity(2 * n_big);
    let mut vals = Vec::with_capacity(2 * n_big);
    for i in 0..n_big {
        rows.push(i);
        cols.push(i);
        vals.push(4.0);
        if i + 1 < n_big {
            rows.push(i + 1);
            cols.push(i);
            vals.push(-1.0);
        }
    }
    let mat_big = SymCscMatrix::from_triplets(n_big, &rows, &cols, &vals).unwrap();
    let mat_small = SymCscMatrix::from_triplets(
        16,
        &(0..16).collect::<Vec<_>>(),
        &(0..16).collect::<Vec<_>>(),
        &vec![2.0; 16],
    )
    .unwrap();

    let opts = SolverOptions {
        ordering: OrderingStrategy::Natural,
        num_threads: 1,
        ..Default::default()
    };
    let pool = DagThreadPool::new(1);
    let sym_big = analyze(&mat_big, &opts).unwrap();
    let mut fac_big = factor_multifrontal(&mat_big, &sym_big, &opts, &pool).unwrap();
    assert!(
        fac_big.compact.is_some(),
        "expected compact fast path for n={n_big} tridiagonal"
    );

    let sym_small = analyze(&mat_small, &opts).unwrap();
    // Even if a safe Rust caller mutates public `fac_big.n` to match `sym_small.n`,
    // `compact.n` is `pub(crate)` and MUST catch the mismatch before any unchecked indexing!
    fac_big.n = sym_small.n;
    let mut rhs = vec![1.0; sym_small.n];
    let mut ws = SolveWorkspace::for_factor(&fac_big);
    solve_in_place_ws(&fac_big, &sym_small, &mut rhs, &mut ws);
}
