//! Elimination tree, postordering, exact column counts, and supernode detection/amalgamation.
//!
//! Algorithms implemented:
//! - [`build_etree`]: Davis's path-compressing elimination tree algorithm (CSparse `cs_etree`).
//! - [`postorder_etree`]: Non-recursive DFS postordering with children ordered by ascending
//!   subtree size (`AscSubtree`: smallest child first, largest child last).
//! - [`column_counts`]: Exact Gilbert-Ng-Peyton (1994) column counts of the Cholesky / $LDL^T$
//!   factor $L$ (including diagonal entries) using Davis's directed postorder DSU in compact
//!   32-bit working arrays.
//! - [`build_supernodes`]: Fundamental supernode detection followed by contiguous-preserving
//!   density-adaptive v2 amalgamation (zero-fill structural merges, density-adaptive `eff_nemin`
//!   with local explicit-zero guard on sparse trees, FLOP-guarded relaxed multi-child absorption,
//!   large-front anti-fragmentation amalgamation at `fp >= 512` with `<= 5%` explicit zeros,
//!   bounded width-adaptive small-sibling leaf packing) and $O(n)$ invariant-preserving
//!   width-aware non-root supernode splitting (keeping roots unsplit).

/// Supernode assembly tree over postordered columns `0..n`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupernodeTree {
    pub num_sn: usize,
    /// Length `num_sn + 1`; supernode `s` owns contiguous columns `sn_ptr[s]..sn_ptr[s + 1]`.
    pub sn_ptr: Vec<usize>,
    /// Length `n`; maps each column `j` to its supernode `s`.
    pub col_to_sn: Vec<usize>,
    /// Length `num_sn`; parent supernode index, or `-1` for roots.
    pub sn_parent: Vec<isize>,
}

/// Iterative path-compressing disjoint-set `find` over `usize` indices.
#[inline]
fn dsu_find(parent: &mut [usize], mut x: usize) -> usize {
    let mut r = x;
    while parent[r] != r {
        r = parent[r];
    }
    while parent[x] != r {
        let next = parent[x];
        parent[x] = r;
        x = next;
    }
    r
}

/// Iterative path-compressing disjoint-set `find` over compact `u32` indices.
#[inline]
pub(crate) fn dsu_find_u32(parent: &mut [u32], mut x: u32) -> u32 {
    let mut r = x;
    while parent[r as usize] != r {
        r = parent[r as usize];
    }
    while parent[x as usize] != r {
        let next = parent[x as usize];
        parent[x as usize] = r;
        x = next;
    }
    r
}

/// Exact trapezoidal dense factorization FLOP count for a front with `k` columns and `m` rows:
/// `k * m^2 - k^2 * m + k^3 / 3`.
#[inline]
fn front_flops(k: usize, m: usize) -> f64 {
    let kf = k as f64;
    let mf = m as f64;
    kf * mf * mf - kf * kf * mf + (kf * kf * kf) / 3.0
}

/// Compute the elimination forest of a symmetric matrix from its lower-triangular CSC pattern
/// `(n, col_ptr, row_idx)` where `row >= col`.
///
/// Uses Davis's path-compressing elimination tree algorithm (CSparse `cs_etree`).
/// Returns `parent` of length `n` with `-1` for roots.
pub fn build_etree(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Vec<isize> {
    if n == 0 {
        return Vec::new();
    }
    assert!(
        col_ptr.len() >= n + 1,
        "col_ptr length {} < n + 1 ({})",
        col_ptr.len(),
        n + 1
    );

    // Transpose strictly-lower CSC into row-major adjacency (for each k, all j < k with A_{k,j} != 0).
    // Handling both i > j and i < j symmetrically makes this robust even if an upper entry appears.
    let mut row_counts = vec![0usize; n];
    for j in 0..n {
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            debug_assert!(i < n, "row index {i} out of bounds for n = {n}");
            if i > j {
                row_counts[i] += 1;
            } else if i < j {
                row_counts[j] += 1;
            }
        }
    }

    let mut row_ptr = vec![0usize; n + 1];
    for i in 0..n {
        row_ptr[i + 1] = row_ptr[i] + row_counts[i];
    }
    let total_strict = row_ptr[n];
    let mut row_cols = vec![0usize; total_strict];
    let mut write_pos = row_ptr[..n].to_vec();

    for j in 0..n {
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            if i > j {
                row_cols[write_pos[i]] = j;
                write_pos[i] += 1;
            } else if i < j {
                row_cols[write_pos[j]] = i;
                write_pos[j] += 1;
            }
        }
    }

    // Davis's path-compressing etree with early exit (`next == k`) avoiding dirty writes.
    const UNSET: usize = usize::MAX;
    let mut parent = vec![-1isize; n];
    let mut ancestor = vec![UNSET; n];

    for k in 0..n {
        for &j in &row_cols[row_ptr[k]..row_ptr[k + 1]] {
            let mut i = j;
            loop {
                let next = ancestor[i];
                if next == k {
                    break;
                }
                ancestor[i] = k;
                if next == UNSET {
                    parent[i] = k as isize;
                    break;
                }
                i = next;
            }
        }
    }

    parent
}

/// Non-recursive DFS postordering of an elimination forest.
///
/// Children of each node are visited in ascending order of subtree size (`AscSubtree`:
/// smallest child first, largest child last, tie-broken by ascending node index).
/// Keeping `AscSubtree` places heavy separator-spine children immediately adjacent to their
/// parent for zero-fill amalgamation while grouping small sibling leaves together.
///
/// Returns `(post, inv_post)` where `post[new] = old` and `inv_post[old] = new`.
pub fn postorder_etree(parent: &[isize]) -> (Vec<usize>, Vec<usize>) {
    const END: usize = usize::MAX;
    let n = parent.len();
    let mut head = vec![END; n];
    let mut inv = Vec::with_capacity(n);
    let mut size = vec![1usize; n];
    let mut end = 0;
    let mut topological = true;
    // Use the output arrays for a linked child list. An elimination
    // tree already orders descendants before their ancestors.
    for (j, &p) in parent.iter().enumerate() {
        if p < 0 {
            end += size[j];
            inv.push(end - 1);
        } else {
            let p = p as usize;
            topological &= p > j;
            inv.push(std::mem::replace(&mut head[p], j));
            size[p] += size[j];
        }
    }

    // The public helper also supports forests with arbitrary labels.
    // Only those need a separate parent-first traversal.
    let mut order = Vec::new();
    if !topological {
        order.reserve(n);
        order.extend((0..n).filter(|&j| parent[j] < 0));
        let roots = order.len();
        let mut start = 0;
        while start < order.len() {
            let mut c = head[order[start]];
            while c != END {
                order.push(c);
                c = inv[c];
            }
            start += 1;
        }
        assert_eq!(order.len(), n, "parent array does not form a forest");
        size.fill(1);
        for &c in order[roots..].iter().rev() {
            size[parent[c] as usize] += size[c];
        }
        end = 0;
        for &j in &order[..roots] {
            end += size[j];
            inv[j] = end - 1;
        }
    }

    // Each parent owns a contiguous postorder interval ending at its
    // own position. Place the largest child's interval immediately
    // before it, then the next largest and so on. Every sibling link
    // can now be overwritten with the child's final position.
    let mut siblings = Vec::new();
    let mut place = |j: usize| {
        let a = head[j];
        if a == END {
            return;
        }
        let mut hi = inv[j];
        let b = inv[a];
        if b == END {
            inv[a] = hi - 1;
        } else if inv[b] == END {
            // Children were prepended, hence a > b in a tie.
            let (last, first) = if size[a] >= size[b] { (a, b) } else { (b, a) };
            inv[last] = hi - 1;
            inv[first] = hi - 1 - size[last];
        } else {
            siblings.clear();
            let mut c = a;
            while c != END {
                siblings.push((size[c], c));
                c = inv[c];
            }
            siblings.sort_unstable();
            for &(width, c) in siblings.iter().rev() {
                inv[c] = hi - 1;
                hi -= width;
            }
        }
    };
    if topological {
        for j in (0..n).rev() {
            place(j);
        }
    } else {
        for j in order {
            place(j);
        }
    }
    for (j, &k) in inv.iter().enumerate() {
        head[k] = j;
    }
    (head, inv)
}

/// Exact Gilbert-Ng-Peyton (1994) column counts of the Cholesky / $LDL^T$ factor $L$
/// (including the diagonal entry in every column), accelerated with Davis's directed
/// postorder DSU (CSparse `cs_counts`) in compact 32-bit working arrays (20 B/node).
///
/// Inputs `col_ptr`, `row_idx`, and `parent` use the same vertex numbering `0..n`
/// (lower-triangular CSC with `row >= col`), and `post[k] = j` is a postordering of `parent`.
/// Returns `col_counts` of length `n` indexed by the same vertex numbering as `parent`.
pub fn column_counts(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    parent: &[isize],
    post: &[usize],
) -> Vec<usize> {
    column_counts_in_order(n, col_ptr, row_idx, parent, post.iter().copied())
}

pub(super) fn column_counts_in_order(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    parent: &[isize],
    post: impl ExactSizeIterator<Item = usize>,
) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    assert!(
        col_ptr.len() >= n + 1,
        "col_ptr length {} < n + 1 ({})",
        col_ptr.len(),
        n + 1
    );
    assert_eq!(parent.len(), n);
    assert_eq!(post.len(), n);
    assert!(
        n < i32::MAX as usize,
        "n = {n} exceeds supported i32 index range"
    );

    const UNSET: u32 = u32::MAX;
    let mut first = vec![UNSET; n];
    let mut delta = vec![0i32; n];

    // Davis's directed postorder DSU: because vertices are visited in postorder, setting
    // `dsu_parent[j] = parent[j]` after finishing `j` guarantees that `dsu_find(prev)`
    // returns the lowest unfinished ancestor of `prev`, which is the exact LCA(prev, j).
    // This eliminates `dsu_rank`, `ancestor`, `dsu_union`, and both union-time `find` calls.
    let mut dsu_parent: Vec<u32> = (0..n as u32).collect();
    let mut maxfirst = vec![-1i32; n];
    let mut prevleaf = vec![UNSET; n];

    for (k, j) in post.enumerate() {
        // A postorder completes the first child before any later
        // sibling. The first child's earliest descendant is also
        // the parent's earliest descendant. Only a leaf is unset.
        if first[j] == UNSET {
            first[j] = k as u32;
            delta[j] = 1;
        }
        let ju = j as u32;
        let ki = k as i32;
        let j_first = first[j] as i32;
        for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
            debug_assert!(i < n, "row index {i} out of bounds for n = {n}");
            if i <= j {
                continue;
            }
            // j is a leaf of row subtree T_r(i) iff no previously seen vertex for row i lies in
            // j's subtree (i.e. maxfirst[i] < first[j]).
            if j_first > maxfirst[i] {
                delta[j] += 1;
                maxfirst[i] = ki;
                let prev = prevleaf[i];
                if prev != UNSET {
                    let lca = dsu_find_u32(&mut dsu_parent, prev) as usize;
                    delta[lca] -= 1;
                }
                prevleaf[i] = ju;
            }
        }

        // Once linked, j can no longer be the lowest unfinished
        // ancestor of a previous leaf. Its delta is final. Pass it
        // up immediately, including the per-child subtraction.
        let p = parent[j];
        if p >= 0 {
            let p = p as usize;
            dsu_parent[j] = p as u32;
            first[p] = first[p].min(first[j]);
            delta[p] += delta[j] - 1;
        }
    }

    delta
        .into_iter()
        .map(|c| {
            debug_assert!(c >= 1, "column count must be >= 1, got {c}");
            c as usize
        })
        .collect()
}

/// Configuration for internal v2 supernode amalgamation and giant-supernode splitting.
#[derive(Clone, Copy, Debug)]
struct AmalgConfig {
    /// Effective minimum supernode column count target (`eff_nemin`). `<= 1` = fundamental only.
    nemin: usize,
    /// Small-front bypass ceiling on `new_fp` for parent-child merges with `new_nc <= nemin`.
    small_front_bypass: usize,
    /// Maximum cumulative explicit-zero fraction allowed inside the small-front bypass (`<= 1.0`).
    small_max_zero_frac: f64,
    /// Small-front bypass ceiling on `new_f_ub` for bounded sibling leaf packing.
    sibling_front_bypass: usize,
    /// Merge child `c` into parent `p` whenever `extra_zeros == 0` (up to `max_amalg_ncols`).
    merge_zero_fill: bool,
    /// Allow absorbing small children (`nc < nemin`) into parents with `np >= nemin`
    /// bounded jointly by `max_zero_frac` and exact `max_flop_overhead`.
    relaxed_multi_child: bool,
    /// Allow coalescing contiguous children on large fronts (`fp >= large_front_min`)
    /// when `nc < large_front_max_ncols`, `np < large_front_max_ncols`, and cumulative
    /// explicit zeros stay `<= large_front_max_zero_frac * new_entries`.
    large_front_min: usize,
    large_front_max_ncols: usize,
    large_front_max_zero_frac: f64,
    /// Allow a limited number of extra operations per entry of a large
    /// quadratic update that can be removed by joining adjacent panels.
    fuse_wide_updates: bool,
    /// Allow packing consecutive small sibling supernodes sharing the same parent
    /// up to `sibling_max_ncols` columns.
    merge_small_siblings: bool,
    sibling_max_ncols: usize,
    /// Maximum cumulative explicit zero fraction on standard/relaxed merges.
    max_zero_frac: f64,
    /// Maximum cumulative FLOP overhead fraction during relaxed multi-child absorption.
    max_flop_overhead: f64,
    /// Maximum amalgamated column count (`0` = unlimited).
    max_amalg_ncols: usize,
    /// Split non-root giant supernodes with `ncols > split_max_ncols` (`0` = disabled).
    split_max_ncols: usize,
    /// Keep root supernodes unsplit so intra-front parallelism operates on the full root front.
    keep_roots_unsplit: bool,
}

impl AmalgConfig {
    fn recommended_for_tree(n: usize, col_counts: &[usize], nemin: usize) -> Self {
        if nemin <= 1 || n == 0 {
            return Self {
                nemin,
                small_front_bypass: 0,
                small_max_zero_frac: 0.0,
                sibling_front_bypass: 0,
                merge_zero_fill: false,
                relaxed_multi_child: false,
                large_front_min: 0,
                large_front_max_ncols: 0,
                large_front_max_zero_frac: 0.0,
                fuse_wide_updates: false,
                merge_small_siblings: false,
                sibling_max_ncols: 0,
                max_zero_frac: 0.0,
                max_flop_overhead: 0.0,
                max_amalg_ncols: 0,
                split_max_ncols: 0,
                keep_roots_unsplit: true,
            };
        }

        let total_col_nnz: usize = col_counts.iter().sum();
        let avg_col_nnz = (total_col_nnz as f64) / (n as f64);
        let panel_cap = nemin.max(256);

        // Density-adaptive amalgamation:
        // Amalgamating `k` columns of width `w` adds ~`k*(k-1)/2` explicit zeros
        // (fill ratio `~ 1 + (k - 1) / (2 * w)`).
        // - Dense / 3D / expander trees (`avg_col_nnz >= 75`): preserve full `nemin` (32)
        //   so BLAS-3 fronts stay large and DAG task counts stay minimal.
        // - Sparse / 2D / circuit / KKT trees (`avg_col_nnz < 75`): tighten `eff_nemin`,
        //   cap local small-front zero fraction (`<= 45%`, bounding per-front bloat to <= 1.82x),
        //   and bound sibling packing proportionally to tree width.
        let (
            eff_nemin,
            small_front_bypass,
            small_max_zero_frac,
            sibling_max_ncols,
            sibling_front_bypass,
        ) = if avg_col_nnz >= 75.0 {
            (nemin, 2 * nemin, 1.0, nemin.min(16), 2 * nemin)
        } else {
            let floor = nemin.min(6);
            let target = (0.38 * avg_col_nnz + 3.5).round() as usize;
            let eff = target.clamp(floor, nemin);
            let sib_target = (0.95 * avg_col_nnz + 1.0).round() as usize;
            let sib_cap = sib_target.clamp(floor, nemin.min(12));
            (eff, (4 * eff).min(64), 0.50, sib_cap, (4 * sib_cap).min(48))
        };

        Self {
            nemin: eff_nemin,
            small_front_bypass,
            small_max_zero_frac,
            sibling_front_bypass,
            merge_zero_fill: true,
            relaxed_multi_child: true,
            large_front_min: 512,
            large_front_max_ncols: panel_cap,
            large_front_max_zero_frac: 0.05,
            fuse_wide_updates: false,
            merge_small_siblings: true,
            sibling_max_ncols,
            max_zero_frac: 0.25,
            max_flop_overhead: 0.10,
            max_amalg_ncols: panel_cap,
            split_max_ncols: panel_cap,
            keep_roots_unsplit: true,
        }
    }
}

/// Detect fundamental supernodes on a postordered elimination tree and perform
/// contiguous-preserving density-adaptive v2 supernode amalgamation + non-root
/// giant-supernode splitting.
///
/// For `nemin > 1`, the default panel cap is `max(nemin, 256)`.
/// 0. Density adaptation: compute `avg_col_nnz = sum(col_counts) / n`. Dense/3D trees
///    (`avg_col_nnz >= 75`) preserve full `eff_nemin = nemin`; sparse/2D/circuit/KKT trees
///    (`avg_col_nnz < 75`) tighten `eff_nemin` smoothly (`clamp(round(0.38 * w + 3.5), min(nemin, 6), nemin)`),
///    enforce a local `<= 50%` explicit-zero guard on small-pair merges, and scale sibling
///    leaf packing proportionally to tree width.
/// 1. Zero-fill structural merges (`extra_zeros == 0`, up to `panel_cap` cols).
/// 2. Classic Duff-Reid small-pair merges (`nc < eff_nemin && np < eff_nemin`, bounded by
///    `<= 25%` explicit zeros or small-front bypass guarded against overshooting `eff_nemin`).
/// 3. Large-front anti-fragmentation merges (`fp >= 512`, `nc < panel_cap`, `np < panel_cap`,
///    cumulative explicit zeros `<= 5%` of merged entries) to eliminate giant-front churn.
/// 4. FLOP-guarded relaxed multi-child absorption (`nc < eff_nemin`, always enforcing both
///    `<= 25%` explicit zeros and `<= 10%` exact cumulative FLOP overhead).
/// 5. Bounded small-sibling leaf packing (`<= sibling_max_ncols` cols) for star/arrow graphs.
/// 6. $O(n)$ invariant-preserving splitting of non-root supernodes with `ncols > panel_cap`
///    (keeping root supernodes unsplit for full intra-front parallelism).
///
/// Expects `parent` and `col_counts` to be in postorder (`0..n`).
/// Guarantees that `[sn_ptr[s]..sn_ptr[s + 1])` is a valid contiguous partition of `0..n`,
/// `col_to_sn[j]` matches `sn_ptr`, and every non-root `sn_parent[s] > s`.
pub fn build_supernodes(
    n: usize,
    parent: &[isize],
    col_counts: &[usize],
    nemin: usize,
) -> SupernodeTree {
    let cfg = AmalgConfig::recommended_for_tree(n, col_counts, nemin);
    build_supernodes_with_config(n, parent, col_counts, cfg)
}

/// Group up to eight 384-column panels on a wide separator to avoid writing
/// nearly the same quadratic contribution block at every boundary.
pub(super) fn build_wide_supernodes(
    n: usize,
    parent: &[isize],
    col_counts: &[usize],
    nemin: usize,
) -> SupernodeTree {
    let mut cfg = AmalgConfig::recommended_for_tree(n, col_counts, nemin);
    let cap = nemin.max(3072);
    cfg.fuse_wide_updates = true;
    cfg.max_amalg_ncols = cap;
    cfg.large_front_max_ncols = cap;
    cfg.split_max_ncols = cap;
    build_supernodes_with_config(n, parent, col_counts, cfg)
}

fn build_supernodes_with_config(
    n: usize,
    parent: &[isize],
    col_counts: &[usize],
    cfg: AmalgConfig,
) -> SupernodeTree {
    if n == 0 {
        return SupernodeTree {
            num_sn: 0,
            sn_ptr: vec![0],
            col_to_sn: Vec::new(),
            sn_parent: Vec::new(),
        };
    }
    assert_eq!(parent.len(), n);
    assert_eq!(col_counts.len(), n);

    // Count children of every column in the elimination forest.
    let mut num_children = vec![0usize; n];
    for &p in parent {
        if p >= 0 {
            let pu = p as usize;
            debug_assert!(pu < n);
            num_children[pu] += 1;
        }
    }

    // Step 1: Fundamental supernode detection (zero explicit fill).
    // Column j+1 joins j's fundamental supernode iff:
    //   parent[j] == j + 1, num_children[j + 1] == 1, and col_counts[j] == col_counts[j + 1] + 1.
    let mut fund_start = Vec::new();
    let mut fund_end = Vec::new();
    let mut col_to_fund = vec![0usize; n];

    let mut j = 0;
    while j < n {
        let s = fund_start.len();
        let start = j;
        col_to_fund[j] = s;
        while j + 1 < n
            && parent[j] == (j + 1) as isize
            && num_children[j + 1] == 1
            && col_counts[j] == col_counts[j + 1] + 1
        {
            j += 1;
            col_to_fund[j] = s;
        }
        fund_start.push(start);
        fund_end.push(j + 1);
        j += 1;
    }

    let num_fund = fund_start.len();
    let mut fund_parent = vec![-1isize; num_fund];
    let mut sn_front = vec![0usize; num_fund];
    let mut sn_flops = vec![0.0f64; num_fund];
    for s in 0..num_fund {
        let last_col = fund_end[s] - 1;
        let p = parent[last_col];
        if p >= 0 {
            fund_parent[s] = col_to_fund[p as usize] as isize;
        }
        let nc = fund_end[s] - fund_start[s];
        let fc = col_counts[fund_start[s]];
        sn_front[s] = fc;
        sn_flops[s] = front_flops(nc, fc);
    }

    // Step 2: Bottom-up contiguous-preserving supernode amalgamation.
    let mut sn_start = fund_start;
    let sn_end = fund_end;
    let mut sn_zeros = vec![0usize; num_fund];
    let mut sn_extra_flops = vec![0.0f64; num_fund];
    let mut alive = vec![true; num_fund];
    let mut merged_into: Vec<usize> = (0..num_fund).collect();

    if cfg.nemin > 1 {
        for p in 0..num_fund {
            // 2a. Absorb contiguous children ending at `sn_start[p]` into parent `p`.
            while sn_start[p] > 0 {
                let prev_fund = col_to_fund[sn_start[p] - 1];
                let c = dsu_find(&mut merged_into, prev_fund);
                let cp = fund_parent[c];
                if cp < 0 || dsu_find(&mut merged_into, cp as usize) != p {
                    break;
                }

                let nc = sn_end[c] - sn_start[c];
                let np = sn_end[p] - sn_start[p];
                let new_nc = nc + np;

                if cfg.max_amalg_ncols > 0 && new_nc > cfg.max_amalg_ncols {
                    break;
                }

                let fc = sn_front[c];
                let fp = sn_front[p];
                let new_fp = fp + nc;
                let extra_zeros = nc * new_fp.saturating_sub(fc);
                let new_zeros = sn_zeros[p] + sn_zeros[c] + extra_zeros;
                let new_entries = (new_nc * new_fp).saturating_sub(new_nc * (new_nc - 1) / 2);

                // Exact incremental FLOP identity:
                // flops(c U p) - flops(c) - flops(p) == extra_zeros * (fp + fc).
                let inc_extra_flops = (extra_zeros as f64) * ((fp + fc) as f64);
                let new_extra_flops = sn_extra_flops[p] + sn_extra_flops[c] + inc_extra_flops;
                let new_flops = sn_flops[p] + sn_flops[c] + inc_extra_flops;

                let large_anti_frag = cfg.large_front_min > 0
                    && fp >= cfg.large_front_min
                    && nc < cfg.large_front_max_ncols
                    && np < cfg.large_front_max_ncols
                    && (new_zeros as f64) <= cfg.large_front_max_zero_frac * (new_entries as f64);

                // The eliminated child would pack and scatter almost r²/2
                // doubles. Allow up to 8 r² extra FP64 operations to save
                // those transfers, with the usual cumulative fill limit.
                let r = fc.saturating_sub(nc);
                let fuse_update = cfg.fuse_wide_updates
                    && r >= 1024
                    && inc_extra_flops <= 8.0 * r as f64 * r as f64
                    && new_zeros as f64 <= cfg.max_zero_frac * new_entries as f64;

                let should_merge = if extra_zeros == 0 && cfg.merge_zero_fill {
                    // Exact structural match: zero fill, zero extra FLOPs, eliminates an extend-add.
                    true
                } else if nc < cfg.nemin && np < cfg.nemin {
                    // Classic Duff-Reid / MA57 small-pair rule, guarded against overshooting
                    // `eff_nemin` and bounded by `small_max_zero_frac` on sparse trees.
                    let zero_frac_ok =
                        (new_zeros as f64) <= cfg.max_zero_frac * (new_entries as f64);
                    let small_bypass_ok = new_nc <= cfg.nemin
                        && new_fp <= cfg.small_front_bypass
                        && (cfg.small_max_zero_frac >= 1.0
                            || (new_zeros as f64)
                                <= cfg.small_max_zero_frac * (new_entries as f64));
                    extra_zeros == 0 || small_bypass_ok || zero_frac_ok
                } else if large_anti_frag || fuse_update {
                    true
                } else if cfg.relaxed_multi_child && nc < cfg.nemin {
                    // Relaxed multi-child absorption: small child `c` into already-sized parent `p`.
                    // Always enforce both explicit-zero and exact FLOP-overhead guards.
                    let zero_ok = (new_zeros as f64) <= cfg.max_zero_frac * (new_entries as f64);
                    let flop_ok = cfg.max_flop_overhead <= 0.0
                        || new_extra_flops <= cfg.max_flop_overhead * new_flops;
                    zero_ok && flop_ok
                } else {
                    false
                };

                if !should_merge {
                    break;
                }

                sn_start[p] = sn_start[c];
                sn_front[p] = new_fp;
                sn_zeros[p] = new_zeros;
                sn_extra_flops[p] = new_extra_flops;
                sn_flops[p] = new_flops;
                alive[c] = false;
                merged_into[c] = p;
            }

            // 2b. Bounded small-sibling leaf packing: merge consecutive small sibling supernodes
            // sharing the exact same parent when parent absorption is blocked.
            if cfg.merge_small_siblings {
                let sib_cap = if cfg.sibling_max_ncols > 0 {
                    cfg.sibling_max_ncols
                } else {
                    cfg.nemin
                };
                let my_par_raw = fund_parent[p];
                if my_par_raw >= 0 {
                    let my_par = dsu_find(&mut merged_into, my_par_raw as usize);
                    while sn_start[p] > 0 {
                        let np = sn_end[p] - sn_start[p];
                        if np >= sib_cap {
                            break;
                        }
                        let prev_fund = col_to_fund[sn_start[p] - 1];
                        let sib = dsu_find(&mut merged_into, prev_fund);
                        let sib_par_raw = fund_parent[sib];
                        if sib_par_raw < 0 {
                            break;
                        }
                        let sib_par = dsu_find(&mut merged_into, sib_par_raw as usize);
                        if sib_par != my_par {
                            break;
                        }

                        let ns = sn_end[sib] - sn_start[sib];
                        let new_nc = ns + np;
                        if ns >= sib_cap || new_nc > sib_cap {
                            break;
                        }
                        if cfg.max_amalg_ncols > 0 && new_nc > cfg.max_amalg_ncols {
                            break;
                        }

                        let fs = sn_front[sib];
                        let fp = sn_front[p];
                        let upd_s = fs.saturating_sub(ns);
                        let upd_p = fp.saturating_sub(np);
                        let par_front = sn_front[my_par];
                        // Conservative upper bound on |update(sib) U update(p)| <= rows(my_par).
                        let upd_ub = (upd_s + upd_p).min(par_front);
                        let new_f_ub = new_nc + upd_ub;

                        let nnz_s = (ns * fs).saturating_sub(ns * (ns - 1) / 2);
                        let nnz_p = (np * fp).saturating_sub(np * (np - 1) / 2);
                        let new_entries_ub =
                            (new_nc * new_f_ub).saturating_sub(new_nc * (new_nc - 1) / 2);
                        let extra_zeros_ub = new_entries_ub.saturating_sub(nnz_s + nnz_p);
                        let new_zeros_ub = sn_zeros[p] + sn_zeros[sib] + extra_zeros_ub;

                        let new_flops_ub = front_flops(new_nc, new_f_ub);
                        let inc_extra_flops_ub =
                            (new_flops_ub - (sn_flops[p] + sn_flops[sib])).max(0.0);
                        let new_extra_flops_ub =
                            sn_extra_flops[p] + sn_extra_flops[sib] + inc_extra_flops_ub;

                        let zero_ok = new_f_ub <= cfg.sibling_front_bypass
                            || (new_zeros_ub as f64) <= cfg.max_zero_frac * (new_entries_ub as f64);
                        let flop_ok = cfg.max_flop_overhead <= 0.0
                            || new_f_ub <= cfg.sibling_front_bypass
                            || new_extra_flops_ub <= cfg.max_flop_overhead * new_flops_ub;

                        if !(zero_ok && flop_ok) {
                            break;
                        }

                        sn_start[p] = sn_start[sib];
                        sn_front[p] = new_f_ub;
                        sn_zeros[p] = new_zeros_ub;
                        sn_extra_flops[p] = new_extra_flops_ub;
                        sn_flops[p] = new_flops_ub;
                        alive[sib] = false;
                        merged_into[sib] = p;
                    }
                }
            }
        }
    }

    // Compact surviving supernodes in ascending postorder.
    let mut old_to_new = vec![0usize; num_fund];
    let mut sn_ptr = Vec::with_capacity(num_fund + 1);
    sn_ptr.push(0);
    let mut num_sn = 0usize;

    for s in 0..num_fund {
        if alive[s] {
            debug_assert_eq!(sn_start[s], *sn_ptr.last().unwrap());
            old_to_new[s] = num_sn;
            sn_ptr.push(sn_end[s]);
            num_sn += 1;
        }
    }
    debug_assert_eq!(*sn_ptr.last().unwrap(), n);

    let mut col_to_sn = vec![0usize; n];
    for s in 0..num_sn {
        for slot in &mut col_to_sn[sn_ptr[s]..sn_ptr[s + 1]] {
            *slot = s;
        }
    }

    let mut sn_parent = vec![-1isize; num_sn];
    for s in 0..num_fund {
        if alive[s] {
            let new_s = old_to_new[s];
            let p = fund_parent[s];
            if p >= 0 {
                let rep = dsu_find(&mut merged_into, p as usize);
                debug_assert!(alive[rep]);
                let new_p = old_to_new[rep];
                debug_assert!(new_p > new_s);
                sn_parent[new_s] = new_p as isize;
            }
        }
    }

    let mut tree = SupernodeTree {
        num_sn,
        sn_ptr,
        col_to_sn,
        sn_parent,
    };

    // Step 3: Split non-root giant supernodes (`ncols > split_max_ncols`) into balanced panels
    // while strictly preserving every elimination-tree and postorder supernode invariant.
    if cfg.split_max_ncols > 0 {
        tree = split_giant_supernodes(n, parent, tree, cfg.split_max_ncols, cfg.keep_roots_unsplit);
    }

    tree
}

/// Split giant supernodes (`ncols > max_ncols`) into balanced cache/BLAS-3-friendly panels in
/// $O(n)$ time while strictly preserving every elimination-tree and postorder invariant.
///
/// Split-safety rules enforced via an $O(n)$ difference array:
/// 1. Internal edge `j -> p` inside `s` blocks cuts in `(j + 1)..p`.
/// 2. Escaping column `j` (`parent[j] < 0` or `parent[j] >= b`) blocks cuts in `(j + 1)..b`.
/// 3. External child `ch` of `s` blocks cuts in `(min_p[ch] + 1)..=max_p[ch]` inside `s`,
///    guaranteeing every external child attaches cleanly to a single panel of `s`.
fn split_giant_supernodes(
    n: usize,
    parent: &[isize],
    tree: SupernodeTree,
    max_ncols: usize,
    keep_roots_unsplit: bool,
) -> SupernodeTree {
    let num_sn = tree.num_sn;
    if num_sn == 0 || max_ncols == 0 {
        return tree;
    }

    // Fast path: return unchanged if no eligible supernode exceeds `max_ncols`.
    let mut any_giant = false;
    for s in 0..num_sn {
        if keep_roots_unsplit && tree.sn_parent[s] < 0 {
            continue;
        }
        if tree.sn_ptr[s + 1] - tree.sn_ptr[s] > max_ncols {
            any_giant = true;
            break;
        }
    }
    if !any_giant {
        return tree;
    }

    // O(n) cut-blocking difference array over columns `0..=n`.
    // `blocked[c] == true` forbids placing a split boundary immediately before column `c`.
    let mut blocked_diff = vec![0isize; n + 1];
    let mut child_min_p = vec![usize::MAX; num_sn];
    let mut child_max_p = vec![0usize; num_sn];

    for j in 0..n {
        let sj = tree.col_to_sn[j];
        let b = tree.sn_ptr[sj + 1];
        let pj = parent[j];
        if pj < 0 {
            // Rule 2: escaping root column stays in the final panel of `sj`.
            if j + 1 < b {
                blocked_diff[j + 1] += 1;
                blocked_diff[b] -= 1;
            }
        } else {
            let p = pj as usize;
            let sp = tree.col_to_sn[p];
            if sp == sj {
                // Rule 1: internal edge (j -> p) forbids cuts strictly inside (j + 1)..p.
                if p > j + 1 {
                    blocked_diff[j + 1] += 1;
                    blocked_diff[p] -= 1;
                }
            } else {
                // Rule 2: escaping column stays in the final panel of `sj`.
                if j + 1 < b {
                    blocked_diff[j + 1] += 1;
                    blocked_diff[b] -= 1;
                }
                if p < child_min_p[sj] {
                    child_min_p[sj] = p;
                }
                if p > child_max_p[sj] {
                    child_max_p[sj] = p;
                }
            }
        }
    }

    // Rule 3: keep all escaping edges of each external child landing inside one panel.
    for ch in 0..num_sn {
        if child_min_p[ch] < child_max_p[ch] {
            let lo = child_min_p[ch] + 1;
            let hi = child_max_p[ch] + 1;
            blocked_diff[lo] += 1;
            blocked_diff[hi] -= 1;
        }
    }

    let mut blocked = vec![false; n];
    let mut acc = 0isize;
    for c in 0..n {
        acc += blocked_diff[c];
        blocked[c] = acc > 0;
    }

    let mut new_sn_ptr = Vec::with_capacity(num_sn + 64);
    new_sn_ptr.push(0);
    let mut panel_orig_sn = Vec::with_capacity(num_sn + 64);

    for s in 0..num_sn {
        let a = tree.sn_ptr[s];
        let b = tree.sn_ptr[s + 1];
        let ncols = b - a;
        let is_root = tree.sn_parent[s] < 0;

        if (keep_roots_unsplit && is_root) || ncols <= max_ncols {
            new_sn_ptr.push(b);
            panel_orig_sn.push(s);
            continue;
        }

        let num_panels = ncols.div_ceil(max_ncols);
        let base_w = ncols / num_panels;
        let rem = ncols % num_panels;

        let mut cur = a;
        for p_idx in 0..num_panels {
            let desired_end = if p_idx + 1 == num_panels {
                b
            } else {
                let w = base_w + usize::from(p_idx < rem);
                (cur + w).min(b)
            };
            if desired_end >= b {
                break;
            }

            let mut chosen = None;
            let max_delta = (b - cur).max(1);
            for d in 0..max_delta {
                let right = desired_end.saturating_add(d);
                if right < b && right > cur && !blocked[right] {
                    chosen = Some(right);
                    break;
                }
                if d > 0 && desired_end >= cur + 1 + d {
                    let left = desired_end - d;
                    if left > cur && !blocked[left] {
                        chosen = Some(left);
                        break;
                    }
                }
            }

            if let Some(cut) = chosen {
                new_sn_ptr.push(cut);
                panel_orig_sn.push(s);
                cur = cut;
            } else {
                break;
            }
        }

        new_sn_ptr.push(b);
        panel_orig_sn.push(s);
    }

    let new_num_sn = new_sn_ptr.len() - 1;
    let mut new_col_to_sn = vec![0usize; n];
    for s in 0..new_num_sn {
        for slot in &mut new_col_to_sn[new_sn_ptr[s]..new_sn_ptr[s + 1]] {
            *slot = s;
        }
    }

    let mut new_sn_parent = vec![-1isize; new_num_sn];
    for ns in 0..new_num_sn {
        if ns + 1 < new_num_sn && panel_orig_sn[ns + 1] == panel_orig_sn[ns] {
            new_sn_parent[ns] = (ns + 1) as isize;
        } else {
            let orig_s = panel_orig_sn[ns];
            if tree.sn_parent[orig_s] >= 0 {
                let p_col = child_min_p[orig_s];
                debug_assert!(
                    p_col < n,
                    "non-root supernode {orig_s} has no escaping edge"
                );
                let target_panel = new_col_to_sn[p_col];
                debug_assert!(target_panel > ns);
                new_sn_parent[ns] = target_panel as isize;
            }
        }
    }

    SupernodeTree {
        num_sn: new_num_sn,
        sn_ptr: new_sn_ptr,
        col_to_sn: new_col_to_sn,
        sn_parent: new_sn_parent,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Build a lower-triangular CSC matrix from undirected edges (plus optional diagonals).
    fn lower_csc_from_edges(
        n: usize,
        edges: &[(usize, usize)],
        include_diag: bool,
    ) -> (Vec<usize>, Vec<usize>) {
        let mut cols: Vec<Vec<usize>> = vec![Vec::new(); n];
        if include_diag {
            for j in 0..n {
                cols[j].push(j);
            }
        }
        for &(u, v) in edges {
            let (lo, hi) = if u <= v { (u, v) } else { (v, u) };
            cols[lo].push(hi);
        }
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::new();
        col_ptr.push(0);
        for mut c in cols {
            c.sort_unstable();
            c.dedup();
            row_idx.extend_from_slice(&c);
            col_ptr.push(row_idx.len());
        }
        (col_ptr, row_idx)
    }

    /// Dense symbolic Cholesky / LDL^T oracle: returns exact `(parent, col_counts)`.
    fn dense_symbolic_oracle(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
    ) -> (Vec<isize>, Vec<usize>) {
        // Fill lower triangle of dense boolean matrix L (diagonal always true).
        let mut l = vec![vec![false; n]; n];
        for j in 0..n {
            l[j][j] = true;
            for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
                if i >= j {
                    l[i][j] = true;
                } else {
                    l[j][i] = true;
                }
            }
        }

        // Standard symbolic elimination: for k = 0..n, rows i > k with L[i][k] form a clique.
        for k in 0..n {
            let mut rows = Vec::new();
            for i in (k + 1)..n {
                if l[i][k] {
                    rows.push(i);
                }
            }
            for idx1 in 0..rows.len() {
                let c = rows[idx1];
                for &r in &rows[(idx1 + 1)..] {
                    l[r][c] = true;
                }
            }
        }

        let mut parent = vec![-1isize; n];
        let mut counts = vec![0usize; n];
        for j in 0..n {
            let mut cnt = 0;
            for i in j..n {
                if l[i][j] {
                    cnt += 1;
                    if i > j && parent[j] == -1 {
                        parent[j] = i as isize;
                    }
                }
            }
            counts[j] = cnt;
        }

        (parent, counts)
    }

    /// Permute a lower-triangular CSC matrix by `perm` (`perm[new] = old`, `inv_perm[old] = new`).
    fn permute_lower_csc(
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
        inv_perm: &[usize],
    ) -> (Vec<usize>, Vec<usize>) {
        let mut edges = Vec::new();
        for j in 0..n {
            for &i in &row_idx[col_ptr[j]..col_ptr[j + 1]] {
                edges.push((inv_perm[i], inv_perm[j]));
            }
        }
        lower_csc_from_edges(n, &edges, false)
    }

    /// Check all structural invariants of `postorder_etree`.
    fn verify_postorder(parent: &[isize], post: &[usize], inv_post: &[usize]) {
        let n = parent.len();
        assert_eq!(post.len(), n);
        assert_eq!(inv_post.len(), n);

        let mut seen = vec![false; n];
        for (k, &u) in post.iter().enumerate() {
            assert!(u < n);
            assert!(!seen[u], "duplicate node {u} in postorder");
            seen[u] = true;
            assert_eq!(inv_post[u], k);
        }

        // Every child must appear before its parent.
        for (j, &p) in parent.iter().enumerate() {
            if p >= 0 {
                assert!(
                    inv_post[j] < inv_post[p as usize],
                    "child {j} (pos {}) appears after parent {p} (pos {})",
                    inv_post[j],
                    inv_post[p as usize]
                );
            }
        }

        // Subtrees must be contiguous intervals in postorder, and siblings must be ordered by
        // ascending subtree size.
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (j, &p) in parent.iter().enumerate() {
            if p >= 0 {
                children[p as usize].push(j);
            }
        }
        let mut sub_size = vec![1usize; n];
        let mut sub_min = vec![0usize; n];
        for &u in post {
            let mut min_pos = inv_post[u];
            for &c in &children[u] {
                sub_size[u] += sub_size[c];
                min_pos = min_pos.min(sub_min[c]);
            }
            sub_min[u] = min_pos;
            assert_eq!(
                inv_post[u] - min_pos + 1,
                sub_size[u],
                "subtree of {u} is not contiguous in postorder"
            );

            // Check sibling ordering by ascending subtree size.
            let mut ch_ordered = children[u].clone();
            ch_ordered.sort_by_key(|&c| inv_post[c]);
            for w in ch_ordered.windows(2) {
                assert!(
                    sub_size[w[0]] <= sub_size[w[1]],
                    "children of {u} not ordered by ascending subtree size: {} (size {}) before {} (size {})",
                    w[0],
                    sub_size[w[0]],
                    w[1],
                    sub_size[w[1]]
                );
            }
        }
    }

    /// Check all structural invariants of `SupernodeTree`.
    fn verify_supernodes(n: usize, parent: &[isize], sn: &SupernodeTree) {
        assert_eq!(sn.sn_ptr.len(), sn.num_sn + 1);
        assert_eq!(sn.col_to_sn.len(), n);
        assert_eq!(sn.sn_parent.len(), sn.num_sn);
        assert_eq!(sn.sn_ptr[0], 0);
        assert_eq!(sn.sn_ptr[sn.num_sn], n);

        for s in 0..sn.num_sn {
            assert!(
                sn.sn_ptr[s] < sn.sn_ptr[s + 1],
                "empty supernode {s}: {}..{}",
                sn.sn_ptr[s],
                sn.sn_ptr[s + 1]
            );
            for j in sn.sn_ptr[s]..sn.sn_ptr[s + 1] {
                assert_eq!(sn.col_to_sn[j], s, "col_to_sn[{j}] mismatch");
            }
            if sn.sn_parent[s] >= 0 {
                let ps = sn.sn_parent[s] as usize;
                assert!(ps > s && ps < sn.num_sn, "invalid sn_parent[{s}] = {ps}");
            }
        }

        // Exact column-parent consistency with supernode tree.
        for j in 0..n {
            let sj = sn.col_to_sn[j];
            if parent[j] < 0 {
                assert_eq!(sn.sn_parent[sj], -1);
            } else {
                let sp = sn.col_to_sn[parent[j] as usize];
                assert!(
                    sj == sp || sn.sn_parent[sj] == sp as isize,
                    "col {j} (sn {sj}) has parent {} (sn {sp}), but sn_parent[{sj}] = {}",
                    parent[j],
                    sn.sn_parent[sj]
                );
            }
        }
    }

    /// Run full pipeline verification against dense symbolic oracle for a matrix.
    fn verify_full_pipeline(n: usize, col_ptr: &[usize], row_idx: &[usize]) {
        let (oracle_parent, oracle_counts) = dense_symbolic_oracle(n, col_ptr, row_idx);

        let parent = build_etree(n, col_ptr, row_idx);
        assert_eq!(parent, oracle_parent, "etree mismatch");

        let (post, inv_post) = postorder_etree(&parent);
        verify_postorder(&parent, &post, &inv_post);

        let counts = column_counts(n, col_ptr, row_idx, &parent, &post);
        assert_eq!(counts, oracle_counts, "column_counts mismatch");

        // Also test on the postordered matrix and verify build_supernodes for multiple nemin values.
        let (p_col_ptr, p_row_idx) = permute_lower_csc(n, col_ptr, row_idx, &inv_post);
        let p_parent = build_etree(n, &p_col_ptr, &p_row_idx);
        let (p_oracle_parent, p_oracle_counts) = dense_symbolic_oracle(n, &p_col_ptr, &p_row_idx);
        assert_eq!(p_parent, p_oracle_parent, "postordered etree mismatch");

        let id_post: Vec<usize> = (0..n).collect();
        let p_counts = column_counts(n, &p_col_ptr, &p_row_idx, &p_parent, &id_post);
        assert_eq!(
            p_counts, p_oracle_counts,
            "postordered column_counts mismatch"
        );

        // Counts must be invariant under postordering: p_counts[k] == counts[post[k]].
        for k in 0..n {
            assert_eq!(p_counts[k], counts[post[k]]);
        }

        for &nemin in &[1usize, 2, 4, 8, 32] {
            let sn = build_supernodes(n, &p_parent, &p_counts, nemin);
            verify_supernodes(n, &p_parent, &sn);
        }
    }

    #[test]
    fn test_empty_and_singleton() {
        assert_eq!(build_etree(0, &[0], &[]), Vec::<isize>::new());
        assert_eq!(postorder_etree(&[]), (Vec::new(), Vec::new()));
        assert_eq!(column_counts(0, &[0], &[], &[], &[]), Vec::<usize>::new());
        let sn0 = build_supernodes(0, &[], &[], 32);
        verify_supernodes(0, &[], &sn0);
        assert_eq!(sn0.num_sn, 0);

        verify_full_pipeline(1, &[0, 1], &[0]);
        verify_full_pipeline(1, &[0, 0], &[]);
    }

    #[test]
    fn test_diagonal_and_disconnected_forest() {
        // Pure diagonal matrix (5 isolated roots).
        let (cp, ri) = lower_csc_from_edges(5, &[], true);
        verify_full_pipeline(5, &cp, &ri);
        let parent = build_etree(5, &cp, &ri);
        assert_eq!(parent, vec![-1; 5]);
        let counts = column_counts(5, &cp, &ri, &parent, &[0, 1, 2, 3, 4]);
        assert_eq!(counts, vec![1; 5]);
        let sn = build_supernodes(5, &parent, &counts, 32);
        assert_eq!(sn.num_sn, 5);
        assert_eq!(sn.sn_parent, vec![-1; 5]);

        // 3 disconnected components of different topologies.
        let edges = vec![
            (0, 2),
            (1, 2), // component A: V-tree {0,1,2}
            (3, 4),
            (4, 5),
            (5, 6), // component B: chain {3,4,5,6}
            (7, 9),
            (8, 9),
            (7, 8), // component C: triangle {7,8,9}
        ];
        let (cp, ri) = lower_csc_from_edges(10, &edges, true);
        verify_full_pipeline(10, &cp, &ri);
    }

    #[test]
    fn test_dense_matrix_single_fundamental_supernode() {
        let n = 12;
        let mut edges = Vec::new();
        for j in 0..n {
            for i in (j + 1)..n {
                edges.push((i, j));
            }
        }
        let (cp, ri) = lower_csc_from_edges(n, &edges, true);
        verify_full_pipeline(n, &cp, &ri);

        let parent = build_etree(n, &cp, &ri);
        let (post, _) = postorder_etree(&parent);
        let counts = column_counts(n, &cp, &ri, &parent, &post);
        let expected_counts: Vec<usize> = (1..=n).rev().collect();
        assert_eq!(counts, expected_counts);

        // Even with nemin = 1, dense matrix is 1 fundamental supernode.
        let sn = build_supernodes(n, &parent, &counts, 1);
        assert_eq!(sn.num_sn, 1);
        assert_eq!(sn.sn_ptr, vec![0, n]);
        assert_eq!(sn.sn_parent, vec![-1]);
    }

    #[test]
    fn test_arrow_matrices_both_directions() {
        // Outward arrow: hub at node 0 (causes dense fill-in!).
        let n = 25;
        let edges_out: Vec<(usize, usize)> = (1..n).map(|i| (i, 0)).collect();
        let (cp, ri) = lower_csc_from_edges(n, &edges_out, true);
        verify_full_pipeline(n, &cp, &ri);

        // Inward arrow: hub at node n-1 (zero fill-in, star etree).
        let edges_in: Vec<(usize, usize)> = (0..(n - 1)).map(|j| (n - 1, j)).collect();
        let (cp, ri) = lower_csc_from_edges(n, &edges_in, true);
        verify_full_pipeline(n, &cp, &ri);

        let parent = build_etree(n, &cp, &ri);
        let (post, _) = postorder_etree(&parent);
        let counts = column_counts(n, &cp, &ri, &parent, &post);
        let mut expected = vec![2usize; n];
        expected[n - 1] = 1;
        assert_eq!(counts, expected);

        // With nemin = 8, bounded sibling packing packs the 24 leaves into 3 sibling groups
        // of 8 and the hub absorbs the last contiguous sibling group with zero fill -> 3 supernodes.
        let sn = build_supernodes(n, &parent, &counts, 8);
        verify_supernodes(n, &parent, &sn);
        assert!(
            sn.num_sn <= 4,
            "expected packed star <= 4 supernodes, got {}",
            sn.num_sn
        );
    }

    #[test]
    fn test_2d_grids_and_missing_diagonals() {
        for &(nx, ny) in &[(3usize, 3usize), (5, 4), (6, 6), (8, 5)] {
            let n = nx * ny;
            let mut edges = Vec::new();
            for y in 0..ny {
                for x in 0..nx {
                    let u = y * nx + x;
                    if x + 1 < nx {
                        edges.push((u, u + 1));
                    }
                    if y + 1 < ny {
                        edges.push((u, u + nx));
                    }
                }
            }
            // With diagonal entries present.
            let (cp, ri) = lower_csc_from_edges(n, &edges, true);
            verify_full_pipeline(n, &cp, &ri);

            // Without diagonal entries (e.g. saddle-point / KKT pattern with zero diagonals).
            let (cp_no_diag, ri_no_diag) = lower_csc_from_edges(n, &edges, false);
            verify_full_pipeline(n, &cp_no_diag, &ri_no_diag);
        }
    }

    #[test]
    fn test_random_sparse_matrices_against_oracle() {
        // Deterministic xorshift64 PRNG (zero external dependencies).
        let mut state: u64 = 0xDEAD_BEEF_CAFE_BABE;
        let mut next_u64 = || -> u64 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };

        for trial in 0..40 {
            let n = 5 + (next_u64() as usize % 55); // n in 5..60
            let avg_deg = 1 + (trial % 6);
            let num_edges = (n * avg_deg) / 2;
            let mut edges = Vec::with_capacity(num_edges);
            for _ in 0..num_edges {
                let u = next_u64() as usize % n;
                let v = next_u64() as usize % n;
                if u != v {
                    edges.push((u, v));
                }
            }
            let include_diag = trial % 2 == 0;
            let (cp, ri) = lower_csc_from_edges(n, &edges, include_diag);
            verify_full_pipeline(n, &cp, &ri);
        }
    }

    #[test]
    fn test_postorder_ascending_subtree_size() {
        // Construct a tree where root 9 has 4 children with subtree sizes:
        // child 0: size 1 ({0})
        // child 4: size 4 ({1,2,3,4})
        // child 6: size 2 ({5,6})
        // child 8: size 2 ({7,8})
        // Ascending subtree size order must place {0} first, then {5,6} and {7,8}, then {1,2,3,4} last!
        let parent = vec![
            9,  // 0 -> 9 (size 1)
            4,  // 1 -> 4
            4,  // 2 -> 4
            4,  // 3 -> 4
            9,  // 4 -> 9 (size 4)
            6,  // 5 -> 6
            9,  // 6 -> 9 (size 2)
            8,  // 7 -> 8
            9,  // 8 -> 9 (size 2)
            -1, // 9 root
        ];
        let (post, inv_post) = postorder_etree(&parent);
        verify_postorder(&parent, &post, &inv_post);
        // Smallest child 0 must come first; largest child 4 must come right before root 9.
        assert_eq!(post[0], 0);
        assert_eq!(post[8], 4);
        assert_eq!(post[9], 9);

        // Also test a non-topological forest numbering (where parent[j] < j) to exercise the BFS path.
        let parent_rev = vec![
            -1, // 0 root
            0,  // 1 -> 0 (size 4: {1, 2, 3, 4})
            1,  // 2 -> 1
            1,  // 3 -> 1
            1,  // 4 -> 1
            0,  // 5 -> 0 (size 1)
            0,  // 6 -> 0 (size 2: {6, 7})
            6,  // 7 -> 6
        ];
        let (post_r, inv_post_r) = postorder_etree(&parent_rev);
        verify_postorder(&parent_rev, &post_r, &inv_post_r);
        assert_eq!(post_r, [5, 7, 6, 2, 3, 4, 1, 0]);

        // Interleaved trees with non-topological labels and ties. Roots
        // stay in index order regardless of their respective sizes.
        let forest = [2, 0, -1, 2, -1, 0, 4, 2, 3, 7];
        let (post, inv) = postorder_etree(&forest);
        verify_postorder(&forest, &post, &inv);
        assert_eq!(post, [8, 3, 9, 7, 1, 5, 0, 2, 6, 4]);
    }

    #[test]
    fn test_deep_chain_no_stack_overflow() {
        let n = 50_000;
        let mut col_ptr = Vec::with_capacity(n + 1);
        let mut row_idx = Vec::with_capacity(2 * n);
        col_ptr.push(0);
        for j in 0..n {
            row_idx.push(j);
            if j + 1 < n {
                row_idx.push(j + 1);
            }
            col_ptr.push(row_idx.len());
        }

        let parent = build_etree(n, &col_ptr, &row_idx);
        for j in 0..(n - 1) {
            assert_eq!(parent[j], (j + 1) as isize);
        }
        assert_eq!(parent[n - 1], -1);

        let (post, inv_post) = postorder_etree(&parent);
        assert_eq!(post[0], 0);
        assert_eq!(post[n - 1], n - 1);
        assert_eq!(inv_post[n - 1], n - 1);

        let counts = column_counts(n, &col_ptr, &row_idx, &parent, &post);
        for j in 0..(n - 1) {
            assert_eq!(counts[j], 2);
        }
        assert_eq!(counts[n - 1], 1);

        let sn = build_supernodes(n, &parent, &counts, 32);
        verify_supernodes(n, &parent, &sn);
        // Density-adaptive amalgamation coalesces the 50,000-column tridiagonal chain
        // while preventing the ~8x explicit-zero bloat of fixed nemin = 32 on width-2 trees.
        assert!(
            sn.num_sn <= n / 4,
            "expected amalgamation, got {} supernodes",
            sn.num_sn
        );
        let max_ncols = (0..sn.num_sn)
            .map(|s| sn.sn_ptr[s + 1] - sn.sn_ptr[s])
            .max()
            .unwrap_or(0);
        assert!(
            max_ncols <= 6,
            "expected sparse-chain fill guard to cap supernode width <= 6, got {max_ncols}"
        );
    }

    #[test]
    fn test_davis_csparse_textbook_example() {
        // Classic Davis (2006) Figure 4.2 / Gilbert-Ng-Peyton (1994) 11x11 symmetric matrix.
        let edges = vec![
            (0, 5),
            (0, 6),
            (1, 2),
            (1, 7),
            (2, 9),
            (2, 10),
            (3, 5),
            (3, 9),
            (4, 7),
            (4, 10),
            (5, 8),
            (5, 9),
            (6, 10),
            (7, 9),
            (7, 10),
            (8, 10),
            (9, 10),
        ];
        let (cp, ri) = lower_csc_from_edges(11, &edges, true);
        verify_full_pipeline(11, &cp, &ri);
    }

    #[test]
    fn test_fundamental_supernode_branching_and_fill_guard() {
        // 3-node V-tree: 0 -> 2, 1 -> 2, counts = [2, 2, 1].
        // Node 2 has TWO children (0 and 1), so even though parent[1] == 2 and
        // col_counts[1] == col_counts[2] + 1, node 2 MUST start its own fundamental supernode.
        let parent = vec![2isize, 2, -1];
        let counts = vec![2usize, 2, 1];
        let sn_fund = build_supernodes(3, &parent, &counts, 1);
        verify_supernodes(3, &parent, &sn_fund);
        assert_eq!(sn_fund.num_sn, 3);
        assert_eq!(sn_fund.sn_ptr, vec![0, 1, 2, 3]);
        assert_eq!(sn_fund.sn_parent, vec![2, 2, -1]);

        // With nemin = 4, all 3 merge into 1 contiguous supernode [0..3).
        let sn_amalg = build_supernodes(3, &parent, &counts, 4);
        verify_supernodes(3, &parent, &sn_amalg);
        assert_eq!(sn_amalg.num_sn, 1);
        assert_eq!(sn_amalg.sn_ptr, vec![0, 3]);
        assert_eq!(sn_amalg.sn_parent, vec![-1]);

        // Fill-guard test: col 0 is a tiny leaf (count 2) whose parent is col 1 (count 200,
        // 1-col fundamental supernode). Both nc = 1 < 32 and np = 1 < 32, but merging col 0
        // into col 1 adds 199 explicit zeros into a 2x201 panel (~49.6% zeros > 25% cap), so
        // the fill guard must reject it.
        // Cols 2..302 form a 300-col sibling chain attached to root 302 so col 1 stays separate.
        let n = 303usize;
        let mut p_syn = vec![-1isize; n];
        let mut cc_syn = vec![0usize; n];
        p_syn[0] = 1;
        cc_syn[0] = 2;
        p_syn[1] = 302;
        cc_syn[1] = 200;
        for j in 2..302 {
            p_syn[j] = (j + 1) as isize;
            cc_syn[j] = n - j;
        }
        p_syn[302] = -1;
        cc_syn[302] = 1;

        let sn = build_supernodes(n, &p_syn, &cc_syn, 32);
        verify_supernodes(n, &p_syn, &sn);
        assert_ne!(
            sn.col_to_sn[0], sn.col_to_sn[1],
            "fill guard must prevent merging tiny leaf into narrow 200-row front"
        );
    }

    #[test]
    fn test_exact_flop_delta_identity() {
        for nc in 1..=8 {
            for np in 1..=8 {
                for fp in np..=(np + 12) {
                    for fc in nc..=(fp + nc) {
                        let extra_zeros = nc * (fp + nc - fc);
                        let f_merged = front_flops(nc + np, fp + nc);
                        let f_parts = front_flops(nc, fc) + front_flops(np, fp);
                        let expected = (extra_zeros as f64) * ((fp + fc) as f64);
                        assert!(
                            ((f_merged - f_parts) - expected).abs() < 1e-9,
                            "mismatch for nc={nc} np={np} fc={fc} fp={fp}: got {}, expected {expected}",
                            f_merged - f_parts
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_arrow_star_sibling_packing() {
        // 100 independent leaves attached to a 10-column dense root (`boyd1`-like arrow graph).
        let n_leaves = 100;
        let n_root = 10;
        let n = n_leaves + n_root;
        let mut parent = vec![-1isize; n];
        let mut col_counts = vec![0usize; n];
        for j in 0..n_leaves {
            parent[j] = n_leaves as isize;
            col_counts[j] = 1 + n_root;
        }
        for k in 0..n_root {
            let j = n_leaves + k;
            parent[j] = if k + 1 < n_root { (j + 1) as isize } else { -1 };
            col_counts[j] = n_root - k;
        }

        let sn = build_supernodes(n, &parent, &col_counts, 32);
        verify_supernodes(n, &parent, &sn);
        // Bounded sibling packing (<= 16 cols/pack) collapses 100 leaves into <= 10 supernodes.
        assert!(
            sn.num_sn <= 10,
            "expected <= 10 supernodes, got {}",
            sn.num_sn
        );
    }

    #[test]
    fn test_giant_supernode_splitting_non_root_and_root_preserved() {
        // Non-root 600-col separator chain [8..608) with two external children [0..4) -> 108
        // and [4..8) -> 358, attached to a 400-col root separator [608..1008) plus an extra
        // leaf [1008..1009)? Keep postorder: put extra child [608..610) -> 610, root [610..1010).
        let n = 1010;
        let mut parent = vec![-1isize; n];
        let mut col_counts = vec![0usize; n];

        // Child A: [0..4) -> 108
        for j in 0..3 {
            parent[j] = (j + 1) as isize;
            col_counts[j] = 20 - j;
        }
        parent[3] = 108;
        col_counts[3] = 17;

        // Child B: [4..8) -> 358
        for j in 4..7 {
            parent[j] = (j + 1) as isize;
            col_counts[j] = 20 - (j - 4);
        }
        parent[7] = 358;
        col_counts[7] = 17;

        // Giant non-root separator: [8..608) -> 610 (600 cols)
        for j in 8..607 {
            parent[j] = (j + 1) as isize;
            col_counts[j] = (608 - j) + 400;
        }
        parent[607] = 610;
        col_counts[607] = 401;

        // Small sibling child [608..610) -> 610 (creates branching at 610 so root is separate)
        parent[608] = 609;
        col_counts[608] = 402;
        parent[609] = 610;
        col_counts[609] = 401;

        // Giant root separator: [610..1010) -> -1 (400 cols)
        for j in 610..1010 {
            parent[j] = if j + 1 < 1010 { (j + 1) as isize } else { -1 };
            col_counts[j] = 1010 - j;
        }

        let sn = build_supernodes(n, &parent, &col_counts, 32);
        verify_supernodes(n, &parent, &sn);

        // Every non-root supernode must be split to <= 256 cols.
        for s in 0..sn.num_sn {
            let ncols = sn.sn_ptr[s + 1] - sn.sn_ptr[s];
            if sn.sn_parent[s] >= 0 {
                assert!(
                    ncols <= 256,
                    "non-root supernode {s} has {ncols} > 256 cols"
                );
            } else {
                // Root supernode stays unsplit (>= 400 cols).
                assert!(
                    ncols >= 400,
                    "root supernode {s} should remain unsplit (>= 400 cols), got {ncols}"
                );
            }
        }

        // Child A and Child B must route to distinct split panels of the non-root separator.
        let sn_a = sn.col_to_sn[0];
        let sn_b = sn.col_to_sn[4];
        assert_eq!(sn.sn_parent[sn_a], sn.col_to_sn[108] as isize);
        assert_eq!(sn.sn_parent[sn_b], sn.col_to_sn[358] as isize);
        assert_ne!(sn.sn_parent[sn_a], sn.sn_parent[sn_b]);
    }

    #[test]
    fn wide_amalgamation_bounds_extra_flops_per_saved_update() {
        // The first two fundamental supernodes both see the same dense
        // root. Their combined explicit fill exceeds the normal 5% cap.
        // Vary the number of missing rows in the first block.
        let n = 32 + 16 + 5000;
        let mut parent: Vec<_> = (1..=n as isize).collect();
        parent[n - 1] = -1;
        for gap in [380, 640] {
            let counts: Vec<usize> = (0..n)
                .map(|j| match j {
                    0..32 => 4096 + 32 - j,
                    32..48 => 4096 + gap + 32 - j,
                    _ => n - j,
                })
                .collect();
            let normal = build_supernodes(n, &parent, &counts, 32);
            assert_eq!(normal.sn_ptr, [0, 32, 48, n]);
            let wide = build_wide_supernodes(n, &parent, &counts, 32);
            verify_supernodes(n, &parent, &wide);
            if gap == 380 {
                assert_eq!(wide.sn_ptr, [0, 48, n]);
            } else {
                assert_eq!(wide.sn_ptr, normal.sn_ptr);
            }
        }
    }

    #[test]
    fn test_large_front_anti_fragmentation_and_zero_cap() {
        // Synthetic `sparsine`-like upper spine: 8 consecutive 40-column supernodes on a
        // front >= 1000, separated by tiny 1-row front drops (extra_zeros ~ 0.1% <= 5%).
        // Both nc = 40 >= nemin (32) and np = 40 >= nemin (32), so baseline and small-child-only
        // amalgamation leave all 8 fragmented, whereas A15 large-front amalgamation merges them
        // into <= 2 panels of <= 256 cols!
        let num_blocks = 8usize;
        let blk = 40usize;
        let root_cols = 700usize;
        let n = num_blocks * blk + root_cols;
        let mut parent = vec![-1isize; n];
        let mut col_counts = vec![0usize; n];

        for b in 0..num_blocks {
            let start = b * blk;
            // Slightly smaller front on each block so extra_zeros > 0 (~5 rows missing -> ~0.5% zeros).
            let base_front = root_cols + (num_blocks - b) * blk - 5 * (num_blocks - 1 - b);
            for k in 0..blk {
                let j = start + k;
                parent[j] = (j + 1) as isize;
                col_counts[j] = base_front - k;
            }
        }
        let root_start = num_blocks * blk;
        for k in 0..root_cols {
            let j = root_start + k;
            parent[j] = if j + 1 < n { (j + 1) as isize } else { -1 };
            col_counts[j] = root_cols - k;
        }

        let sn = build_supernodes(n, &parent, &col_counts, 32);
        verify_supernodes(n, &parent, &sn);
        // 8 blocks of 40 cols (= 320 cols) + 1 root should coalesce into at most 3 supernodes total.
        assert!(
            sn.num_sn <= 3,
            "expected large-front amalgamation to coalesce 8 spine blocks into <= 3 supernodes, got {}",
            sn.num_sn
        );

        // Boundary check: two separate 40-col fundamental supernodes `[0..40)` -> `[40..80)`
        // with `fp = 1000` (col 80 is a 1-col sibling leaf so `[40..80)` does not merge into
        // fundamental root `[81..1041)`):
        // - Case A (`fc = 800`): `extra_zeros = 40 * (1040 - 800) = 9,600` / `80,040` (~12.0% > 5%) -> rejected.
        // - Case B (`fc = 1000`): `extra_zeros = 40 * (1040 - 1000) = 1,600` / `80,040` (~2.0% <= 5%) -> merged.
        let build_case = |fc_child: usize| -> SupernodeTree {
            let n2 = 40 + 40 + 1 + 960;
            let mut p2 = vec![-1isize; n2];
            let mut cc2 = vec![0usize; n2];
            for k in 0..40 {
                p2[k] = (k + 1) as isize;
                cc2[k] = fc_child - k;
            }
            for k in 0..40 {
                let j = 40 + k;
                p2[j] = if k + 1 < 40 { (j + 1) as isize } else { 81 };
                cc2[j] = 1000 - k;
            }
            p2[80] = 81;
            cc2[80] = 2;
            for k in 0..960 {
                let j = 81 + k;
                p2[j] = if j + 1 < n2 { (j + 1) as isize } else { -1 };
                cc2[j] = 960 - k;
            }
            let sn = build_supernodes(n2, &p2, &cc2, 32);
            verify_supernodes(n2, &p2, &sn);
            sn
        };

        let sn_reject = build_case(800);
        assert_ne!(
            sn_reject.col_to_sn[0], sn_reject.col_to_sn[40],
            "large-front >5% explicit-zero merge must be rejected"
        );
        let sn_accept = build_case(1000);
        assert_eq!(
            sn_accept.col_to_sn[0], sn_accept.col_to_sn[40],
            "large-front <=5% explicit-zero merge must be accepted"
        );
    }

    #[test]
    fn test_density_adaptive_sparse_vs_dense_amalgamation() {
        // 1. Sparse chain (width 4): density-adaptive amalgamation must prevent >2x fill bloat
        //    even when called with default nemin = 32, while still reducing supernode count.
        let n_sparse = 400usize;
        let mut p_sp = vec![-1isize; n_sparse];
        let mut cc_sp = vec![0usize; n_sparse];
        for j in 0..n_sparse {
            p_sp[j] = if j + 1 < n_sparse {
                (j + 1) as isize
            } else {
                -1
            };
            cc_sp[j] = (n_sparse - j).min(4);
        }
        let fund_nnz: usize = cc_sp.iter().sum();
        let sn_sp = build_supernodes(n_sparse, &p_sp, &cc_sp, 32);
        verify_supernodes(n_sparse, &p_sp, &sn_sp);
        assert!(
            sn_sp.num_sn <= n_sparse / 4,
            "sparse chain should still coalesce (>=4 cols/sn), got {} supernodes",
            sn_sp.num_sn
        );
        let mut amalg_nnz = 0usize;
        for s in 0..sn_sp.num_sn {
            let a = sn_sp.sn_ptr[s];
            let b = sn_sp.sn_ptr[s + 1];
            let nc = b - a;
            let front = (cc_sp[b - 1] + nc - 1).min(n_sparse - a);
            amalg_nnz += nc * front - nc * (nc - 1) / 2;
        }
        assert!(
            (amalg_nnz as f64) <= 2.0 * (fund_nnz as f64),
            "sparse chain fill bloat too high: {amalg_nnz} vs fundamental {fund_nnz} ({:.2}x)",
            (amalg_nnz as f64) / (fund_nnz as f64)
        );

        // Explicit nemin = 1 must still return exact fundamental supernodes.
        let sn_sp_1 = build_supernodes(n_sparse, &p_sp, &cc_sp, 1);
        verify_supernodes(n_sparse, &p_sp, &sn_sp_1);
        assert_eq!(sn_sp_1.num_sn, n_sparse - 3);

        // 2. Dense tree (avg_col_nnz >= 75): full nemin = 32 amalgamation must be preserved.
        let n_dense = 512usize;
        let mut p_dn = vec![-1isize; n_dense];
        let mut cc_dn = vec![0usize; n_dense];
        for j in 0..n_dense {
            p_dn[j] = if j + 1 < n_dense {
                (j + 1) as isize
            } else {
                -1
            };
            // Create 1-col fundamental supernodes along a wide 120-row front (no exact zero-fill merges).
            let rem = n_dense - j;
            cc_dn[j] = rem.min(120 + (j % 2));
        }
        let sn_dn = build_supernodes(n_dense, &p_dn, &cc_dn, 32);
        verify_supernodes(n_dense, &p_dn, &sn_dn);
        assert!(
            sn_dn.num_sn <= n_dense / 24,
            "dense tree (avg_col_nnz >= 75) must preserve strong nemin = 32 amalgamation, got {} supernodes",
            sn_dn.num_sn
        );
    }
}
