//! Fill-reducing symmetric matrix orderings: AMD, AMF, Nested Dissection, Natural, Auto,
//! exact identical-adjacency graph compression, and BBD-aware dense-row threshold detection.

pub mod amd;
pub mod amf;
pub(crate) mod lattice;
pub mod nd;

use crate::matrix::SymCscMatrix;

const EMPTY_U32: u32 = u32::MAX;

/// Minimum compression ratio (`n_orig / n_comp`) required to run AMD or AMF on the
/// compressed quotient graph.
const COMPRESS_MIN_RATIO_AMD_AMF: f64 = 1.20;

/// Minimum compression ratio (`n_orig / n_comp`) required to run Nested Dissection on
/// the compressed quotient graph.
const COMPRESS_MIN_RATIO_ND: f64 = 1.05;

/// Fill-reducing ordering strategy for symmetric sparse factorization `P A P^T = L D L^T`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OrderingStrategy {
    /// Automatically select AMD for small/very-sparse graphs and Nested Dissection for large
    /// moderate-degree graphs.
    Auto,
    /// Approximate Minimum Degree (Amestoy, Davis, Duff 1996 / 2004).
    Amd,
    /// Hybrid Mass-Amortized Approximate Minimum Fill (`HybAMF-Bitset`).
    Amf,
    /// Multilevel Nested Dissection with AMD on leaf subgraphs.
    NestedDissection,
    /// Identity (natural) ordering, no permutation.
    Natural,
}

/// Computes a fill-reducing symmetric permutation `(perm, inv_perm)` for `mat` using
/// `num_threads` worker threads (`0` = automatic), where `perm[new] = old` and
/// `inv_perm[old] = new`.
///
/// Applies exact closed-neighborhood graph compression when the achieved compression ratio
/// exceeds the strategy gate (`1.20` for AMD/AMF, `1.05` for Nested Dissection).
/// The returned permutation is always validated to be a bijection on `0..mat.n`.
pub fn compute_ordering_with_threads(
    mat: &SymCscMatrix,
    strategy: OrderingStrategy,
    num_threads: usize,
) -> (Vec<usize>, Vec<usize>) {
    let n = mat.n;
    if n == 0 {
        return (Vec::new(), Vec::new());
    }
    if n == 1 {
        return (vec![0], vec![0]);
    }

    if strategy == OrderingStrategy::Natural {
        return ((0..n).collect(), (0..n).collect());
    }
    let graph = OrderingGraph::new(
        mat,
        matches!(
            strategy,
            OrderingStrategy::Auto | OrderingStrategy::NestedDissection
        ),
    );
    graph.order(strategy, num_threads)
}

// Equal closed neighborhoods imply the same degree and the same
// sum of member hashes. Collisions can only prompt an extra exact
// comparison. This never uses fingerprints to merge vertices.
fn lower_offsets(mat: &SymCscMatrix, ratio: f64) -> (Vec<usize>, Option<Vec<u64>>) {
    let n = mat.n;
    // The low word counts off-diagonal neighbors. The high word
    // accumulates a hash of the closed neighborhood modulo 2^32.
    let token = |i: usize| (mix64(i as u64) << 32) | 1;
    let mut tag = vec![0u64; n];
    for (j, p) in mat.col_ptr.windows(2).enumerate() {
        let mut start = p[0];
        if start < p[1] && mat.row_idx[start] == j {
            start += 1;
        }
        let own = token(j);
        let mut sum = own - 1;
        for &i in &mat.row_idx[start..p[1]] {
            tag[i] = tag[i].wrapping_add(own);
            sum = sum.wrapping_add(token(i));
        }
        tag[j] = tag[j].wrapping_add(sum);
    }
    let mut ptr = Vec::with_capacity(n + 1);
    ptr.push(0);
    let mut offset = 0;
    let mut occupied = vec![0u64; n.div_ceil(2).next_power_of_two()];
    let mask = occupied.len() - 1;
    let mut distinct = 0;
    for value in &mut tag {
        offset += *value as u32 as usize;
        ptr.push(offset);
        let h = mix64(*value);
        *value = h;
        let w = &mut occupied[h as usize & mask];
        let b = 1u64 << (h >> 58);
        distinct += usize::from(*w & b == 0);
        *w |= b;
    }
    (ptr, (n as f64 >= distinct as f64 * ratio).then_some(tag))
}

/// Share exact twin detection and, when needed, the expanded pattern
/// between ordering trials. A quotient small enough for ND may fall
/// short of the AMD/AMF ratio gate.
pub(crate) struct OrderingGraph<'a> {
    pub(crate) col_ptr: Vec<usize>,
    row_idx: std::cell::OnceCell<Vec<usize>>,
    mat: &'a SymCscMatrix,
    quotient: Option<CompressedGraph>,
}

impl<'a> OrderingGraph<'a> {
    pub(crate) fn rows(&self) -> &[usize] {
        self.row_idx.get_or_init(|| {
            self.mat
                .expand_rows_with_ptr(&self.col_ptr, self.col_ptr[..self.mat.n].to_vec())
        })
    }

    /// Called only after SymCscMatrix::validate. If the exact quotient
    /// cannot pass either compression gate, AMD can write the original
    /// graph directly to its compact workspace. Expand lazily for
    /// subsequent matching or ND trials.
    pub(crate) fn for_analysis(mat: &'a SymCscMatrix, may_try_nd: bool) -> Self {
        if mat.n >= i32::MAX as usize - 2
            || mat.n < 128
            || mat.row_idx.len() > i32::MAX as usize / 4
        {
            return Self::new(mat, may_try_nd);
        }
        let ratio = if may_try_nd {
            COMPRESS_MIN_RATIO_ND
        } else {
            COMPRESS_MIN_RATIO_AMD_AMF
        };
        let (col_ptr, maybe) = lower_offsets(mat, ratio);
        let mut this = Self {
            col_ptr,
            mat,
            row_idx: std::cell::OnceCell::new(),
            quotient: None,
        };
        if let Some(hashes) = maybe {
            let deg: Vec<_> = this
                .col_ptr
                .windows(2)
                .map(|p| (p[1] - p[0]) as u32)
                .collect();
            this.quotient =
                compress_hashed(mat.n, &this.col_ptr, this.rows(), ratio, &hashes, &deg);
        }
        this
    }

    pub(crate) fn new(mat: &'a SymCscMatrix, may_try_nd: bool) -> Self {
        let (col_ptr, row_idx) = mat.expand_full_pattern();
        let min_ratio = if may_try_nd {
            COMPRESS_MIN_RATIO_ND
        } else {
            COMPRESS_MIN_RATIO_AMD_AMF
        };
        let quotient = if may_compress(mat.n, &col_ptr, &row_idx, min_ratio) {
            try_compress_graph(mat.n, &col_ptr, &row_idx, min_ratio)
        } else {
            None
        };
        Self {
            col_ptr,
            mat,
            row_idx: row_idx.into(),
            quotient,
        }
    }

    pub(crate) fn order(
        &self,
        strategy: OrderingStrategy,
        num_threads: usize,
    ) -> (Vec<usize>, Vec<usize>) {
        let n = self.col_ptr.len() - 1;
        let method = if strategy == OrderingStrategy::Auto {
            let avg_deg = self.col_ptr[n] as f64 / n.max(1) as f64;
            let use_nd = n >= 4_000
                && if n < 8_000 {
                    (24.0..=128.0).contains(&avg_deg)
                } else {
                    (2.5..=128.0).contains(&avg_deg)
                };
            if use_nd {
                OrderingStrategy::NestedDissection
            } else {
                OrderingStrategy::Amd
            }
        } else {
            strategy
        };
        let order = |m, p: &[usize], i: &[usize]| match method {
            OrderingStrategy::Amd => amd::compute_amd(m, p, i),
            OrderingStrategy::Amf => amf::compute_amf(m, p, i),
            OrderingStrategy::NestedDissection => {
                nd::compute_nested_dissection_par(m, p, i, num_threads)
            }
            _ => unreachable!("identity ordering does not need a graph"),
        };
        let perm = match &self.quotient {
            Some(q)
                if method == OrderingStrategy::NestedDissection
                    || q.compression_ratio() >= COMPRESS_MIN_RATIO_AMD_AMF =>
            {
                q.expand_perm(&order(q.n_comp, &q.col_ptr, &q.row_idx))
            }
            _ if method == OrderingStrategy::Amd && self.row_idx.get().is_none() => {
                amd::from_lower(self.mat, &self.col_ptr)
                    .unwrap_or_else(|| order(n, &self.col_ptr, self.rows()))
            }
            _ => order(n, &self.col_ptr, self.rows()),
        };
        let inv_perm = invert_and_validate_perm(n, &perm);
        (perm, inv_perm)
    }
}

/// Computes a fill-reducing symmetric permutation `(perm, inv_perm)` for `mat`, where
/// `perm[new] = old` and `inv_perm[old] = new` (defaults to `num_threads = 0`, automatic).
///
/// The returned permutation is always validated to be a bijection on `0..mat.n`.
pub fn compute_ordering(
    mat: &SymCscMatrix,
    strategy: OrderingStrategy,
) -> (Vec<usize>, Vec<usize>) {
    compute_ordering_with_threads(mat, strategy, 0)
}

/// Validates that `perm` is a bijection on `0..n` and returns its inverse `inv_perm`
/// satisfying `inv_perm[perm[k]] == k` for all `k in 0..n`.
pub fn invert_and_validate_perm(n: usize, perm: &[usize]) -> Vec<usize> {
    assert_eq!(
        perm.len(),
        n,
        "ordering permutation length {} != matrix dimension {}",
        perm.len(),
        n
    );

    let mut inv_perm = vec![usize::MAX; n];
    for (new_idx, &old_idx) in perm.iter().enumerate() {
        assert!(
            old_idx < n,
            "ordering permutation entry perm[{new_idx}] = {old_idx} out of bounds for n = {n}"
        );
        assert_eq!(
            inv_perm[old_idx],
            usize::MAX,
            "ordering permutation is not a bijection: duplicate index {old_idx}"
        );
        inv_perm[old_idx] = new_idx;
    }

    inv_perm
}

/// Computes a BBD-aware `P99Hybrid` dense-row stripping threshold in $O(n + \text{cap\_thr})$
/// time using a capped L1-resident counting histogram (zero sorting, zero allocation when
/// `max_deg <= min_floor`).
#[allow(dead_code)]
pub(crate) fn compute_dense_threshold(
    deg: &[usize],
    k_cap: f64,
    min_floor: usize,
    alpha_cap: f64,
) -> usize {
    let n = deg.len();
    if n == 0 {
        return 0;
    }
    let sqrt_thr = ((k_cap * (n as f64).sqrt()) as usize).max(min_floor).min(n);
    let cap_thr = if alpha_cap > 0.0 && alpha_cap < 1.0 {
        ((alpha_cap * (n as f64)) as usize).min(sqrt_thr)
    } else {
        sqrt_thr
    };

    let max_deg = deg.iter().copied().max().unwrap_or(0);
    if max_deg <= min_floor {
        return cap_thr;
    }

    let p99_rank = ((n - 1) * 99) / 100;
    let mut hist = vec![0usize; cap_thr + 2];
    for &d in deg {
        hist[d.min(cap_thr + 1)] += 1;
    }
    let mut acc = 0usize;
    let mut p99 = cap_thr + 1;
    for (d, &cnt) in hist.iter().enumerate() {
        acc += cnt;
        if acc > p99_rank {
            p99 = d;
            break;
        }
    }

    let bbd_thr = ((3.5 * (p99.max(1) as f64)) as usize).max(min_floor);
    cap_thr.min(bbd_thr).min(n)
}

// =============================================================================
// Exact Closed-Neighborhood Graph Compression (O(n + nnz))
// =============================================================================

/// Fast bijective 64-bit integer mixer (SplitMix64 finalizer).
#[inline(always)]
fn mix64(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Each occupied bit certifies at least one distinct closed neighborhood.
/// Equal sorted neighborhoods have identical size, endpoints and median.
/// Hash collisions can only make us try full compression unnecessarily.
/// This is only used on the sorted, diagonal-free expansion of a valid CSC.
fn may_compress(n: usize, ptr: &[usize], rows: &[usize], ratio: f64) -> bool {
    if n < 128 {
        return true;
    }
    let words = n.div_ceil(4).next_power_of_two();
    let mut occupied = vec![0u64; words];
    let mut distinct = 0usize;
    for (u, p) in ptr.windows(2).enumerate() {
        let row = &rows[p[0]..p[1]];
        let d = row.len();
        let k = d / 2;
        // Read the middle element after conceptually inserting u.
        let mid = if k < d && row[k] < u {
            row[k]
        } else if k > 0 && row[k - 1] > u {
            row[k - 1]
        } else {
            u
        };
        let lo = row.first().copied().unwrap_or(u).min(u);
        let hi = row.last().copied().unwrap_or(u).max(u);
        let hash = mix64(
            (lo as u64)
                ^ (hi as u64).rotate_left(32)
                ^ (mid as u64).rotate_left(17)
                ^ (d as u64).rotate_left(51),
        );
        let word = &mut occupied[hash as usize & (words - 1)];
        let bit = 1u64 << (hash >> 58);
        distinct += usize::from(*word & bit == 0);
        *word |= bit;
    }
    n as f64 >= distinct as f64 * ratio
}

/// Lossless vertex-weighted compressed graph and expansion map.
#[derive(Clone, Debug)]
pub struct CompressedGraph {
    /// Number of vertices in the original graph.
    pub n_orig: usize,
    /// Number of supervertices in the compressed graph (`n_comp <= n_orig`).
    pub n_comp: usize,
    /// Compressed symmetric adjacency CSC/CSR column pointers (length `n_comp + 1`),
    /// with no self-loops and no duplicate edges.
    pub col_ptr: Vec<usize>,
    /// Compressed symmetric adjacency neighbor indices (length `col_ptr[n_comp]`).
    pub row_idx: Vec<usize>,
    /// Vertex weight of each supervertex (`vwgt[c] == members(c).len() >= 1`).
    pub vwgt: Vec<u32>,
    /// Map from original vertex `u in 0..n_orig` to compressed supervertex `c in 0..n_comp`.
    pub orig_to_comp: Vec<usize>,
    /// CSR offsets into `comp_members` (length `n_comp + 1`).
    pub comp_ptr: Vec<usize>,
    /// Original vertex IDs grouped by supervertex, strictly ascending within each group.
    pub comp_members: Vec<usize>,
}

impl CompressedGraph {
    /// Vertex compression ratio `n_orig / n_comp` (`1.0` when `n_orig == 0`).
    #[inline]
    pub fn compression_ratio(&self) -> f64 {
        if self.n_comp == 0 {
            1.0
        } else {
            self.n_orig as f64 / self.n_comp as f64
        }
    }

    /// Number of directed off-diagonal edges in the compressed graph (`col_ptr[n_comp]`).
    #[inline]
    pub fn nnz(&self) -> usize {
        self.row_idx.len()
    }

    /// Original vertex IDs represented by compressed supervertex `c`.
    #[inline]
    pub fn members(&self, c: usize) -> &[usize] {
        &self.comp_members[self.comp_ptr[c]..self.comp_ptr[c + 1]]
    }

    /// Expands a permutation `comp_perm` (`comp_perm[new_c] = old_c`) on `0..n_comp`
    /// into a full permutation `perm` (`perm[new] = old`) on `0..n_orig`.
    ///
    /// Indistinguishable vertices within the same supervertex are emitted contiguously
    /// in ascending index order, maximizing fundamental supernode size and cache locality.
    pub fn expand_perm(&self, comp_perm: &[usize]) -> Vec<usize> {
        assert_eq!(
            comp_perm.len(),
            self.n_comp,
            "expand_perm: comp_perm length {} != n_comp {}",
            comp_perm.len(),
            self.n_comp
        );
        let mut perm = Vec::with_capacity(self.n_orig);
        for &c in comp_perm {
            debug_assert!(c < self.n_comp, "expand_perm: invalid compressed id {c}");
            perm.extend_from_slice(self.members(c));
        }
        debug_assert_eq!(perm.len(), self.n_orig);
        perm
    }

    /// Verifies mathematically that this compressed graph is a 100% lossless
    /// identical-closed-neighborhood compression of `(n, col_ptr, row_idx)`.
    pub fn verify_exactness(
        &self,
        n: usize,
        col_ptr: &[usize],
        row_idx: &[usize],
    ) -> Result<(), String> {
        if self.n_orig != n {
            return Err(format!("n_orig {} != {n}", self.n_orig));
        }
        if self.n_comp > n {
            return Err(format!("n_comp {} > n {n}", self.n_comp));
        }
        if self.orig_to_comp.len() != n || self.comp_members.len() != n {
            return Err("expansion map length mismatch".into());
        }
        if self.comp_ptr.len() != self.n_comp + 1 || self.vwgt.len() != self.n_comp {
            return Err("compressed metadata length mismatch".into());
        }

        let mut seen = vec![false; n];
        let mut total_w = 0usize;
        for c in 0..self.n_comp {
            let mems = self.members(c);
            if mems.is_empty() {
                return Err(format!("empty supervertex {c}"));
            }
            if mems.len() != self.vwgt[c] as usize {
                return Err(format!(
                    "vwgt[{c}]={} != members.len()={}",
                    self.vwgt[c],
                    mems.len()
                ));
            }
            total_w += mems.len();
            for &u in mems {
                if u >= n {
                    return Err(format!("member {u} out of bounds"));
                }
                if seen[u] {
                    return Err(format!("duplicate member {u}"));
                }
                seen[u] = true;
                if self.orig_to_comp[u] != c {
                    return Err(format!("orig_to_comp[{u}]={} != {c}", self.orig_to_comp[u]));
                }
            }
        }
        if total_w != n {
            return Err(format!("sum(vwgt)={total_w} != n={n}"));
        }

        let mut marker = vec![0u32; n];
        let mut stamp = 0u32;
        for c in 0..self.n_comp {
            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                marker.fill(0);
                stamp = 1;
            }
            let mut expected_closed_size = 0usize;
            for &u in self.members(c) {
                marker[u] = stamp;
                expected_closed_size += 1;
            }
            for &nc in &self.row_idx[self.col_ptr[c]..self.col_ptr[c + 1]] {
                if nc == c || nc >= self.n_comp {
                    return Err(format!("invalid compressed neighbor {nc} of {c}"));
                }
                for &v in self.members(nc) {
                    if marker[v] == stamp {
                        return Err(format!("duplicate compressed neighbor {nc} of {c}"));
                    }
                    marker[v] = stamp;
                    expected_closed_size += 1;
                }
            }

            for &u in self.members(c) {
                let mut count = 1usize;
                for &v in &row_idx[col_ptr[u]..col_ptr[u + 1]] {
                    if v == u {
                        continue;
                    }
                    if marker[v] != stamp {
                        return Err(format!(
                            "edge ({u}, {v}) present in original graph but missing from compressed supervertex {c}"
                        ));
                    }
                    count += 1;
                }
                if count != expected_closed_size {
                    return Err(format!(
                        "vertex {u} in supervertex {c}: |N[u]|={count} != compressed |N[c]|={expected_closed_size}"
                    ));
                }
            }
        }
        Ok(())
    }
}

/// Compresses a symmetric graph given as full symmetric adjacency CSC `(col_ptr, row_idx)`
/// by merging all vertices with identical closed neighborhoods `N[u] = N[v]`.
pub fn compress_graph(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> CompressedGraph {
    compress_graph_inner(n, col_ptr, row_idx, 0.0).expect("min_ratio=0.0 always returns Some")
}

/// Attempts exact identical-adjacency compression on full symmetric CSC `(col_ptr, row_idx)`,
/// aborting early before building the compressed adjacency lists if the achieved compression
/// ratio `n / n_comp` is strictly below `min_ratio` (e.g. `1.20` for AMD/AMF, `1.05` for ND).
///
/// Returns `None` if compression does not meet `min_ratio`, avoiding compressed CSR allocation.
pub fn try_compress_graph(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    min_ratio: f64,
) -> Option<CompressedGraph> {
    compress_graph_inner(n, col_ptr, row_idx, min_ratio)
}

fn compress_graph_inner(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    min_ratio: f64,
) -> Option<CompressedGraph> {
    assert!(
        col_ptr.len() >= n + 1,
        "compress_graph: col_ptr length {} < n + 1 ({})",
        col_ptr.len(),
        n + 1
    );

    if n == 0 {
        return Some(CompressedGraph {
            n_orig: 0,
            n_comp: 0,
            col_ptr: vec![0],
            row_idx: Vec::new(),
            vwgt: Vec::new(),
            orig_to_comp: Vec::new(),
            comp_ptr: vec![0],
            comp_members: Vec::new(),
        });
    }

    if n == 1 {
        if min_ratio > 1.0 {
            return None;
        }
        return Some(CompressedGraph {
            n_orig: 1,
            n_comp: 1,
            col_ptr: vec![0, 0],
            row_idx: Vec::new(),
            vwgt: vec![1],
            orig_to_comp: vec![0],
            comp_ptr: vec![0, 1],
            comp_members: vec![0],
        });
    }

    // Pass 1: Compute order-independent closed-neighborhood hash h[u] and degree deg[u].
    let mut hashes = vec![0u64; n];
    let mut deg = vec![0u32; n];

    for u in 0..n {
        let mut h = mix64(u as u64);
        let mut d = 0u32;
        let start = col_ptr[u];
        let end = col_ptr[u + 1];
        for &v in &row_idx[start..end] {
            if v != u {
                h = h.wrapping_add(mix64(v as u64));
                d += 1;
            }
        }
        hashes[u] = h;
        deg[u] = d;
    }

    compress_hashed(n, col_ptr, row_idx, min_ratio, &hashes, &deg)
}

fn compress_hashed(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    min_ratio: f64,
    hashes: &[u64],
    deg: &[u32],
) -> Option<CompressedGraph> {
    // Pass 2: Power-of-two hash table (load factor <= 0.5), tracking multi-occupant buckets.
    let table_size = (n.saturating_mul(2)).next_power_of_two().max(4);
    let mask = table_size - 1;
    let mut head = vec![EMPTY_U32; table_size];
    let mut next = vec![EMPTY_U32; n];
    let mut multi_buckets: Vec<u32> = Vec::with_capacity(n / 4);

    for u in (0..n).rev() {
        let b = (hashes[u] as usize) & mask;
        let prev_head = head[b];
        if prev_head != EMPTY_U32 && next[prev_head as usize] == EMPTY_U32 {
            multi_buckets.push(b as u32);
        }
        next[u] = prev_head;
        head[b] = u as u32;
    }

    // Pass 3: Exact adjacency verification inside each multi-occupant bucket.
    let mut parent_rep: Vec<u32> = (0..n as u32).collect();
    let mut marker = vec![0u32; n];
    let mut stamp = 0u32;
    let mut num_merged = 0usize;

    for &b_u32 in &multi_buckets {
        let mut cur = head[b_u32 as usize];
        while cur != EMPTY_U32 {
            let rep = cur as usize;
            let nxt = next[rep];
            if nxt == EMPTY_U32 {
                break;
            }

            let h_rep = hashes[rep];
            let d_rep = deg[rep];

            let mut has_candidate = false;
            let mut probe = nxt;
            while probe != EMPTY_U32 {
                let v = probe as usize;
                if hashes[v] == h_rep && deg[v] == d_rep {
                    has_candidate = true;
                    break;
                }
                probe = next[v];
            }

            if !has_candidate {
                cur = nxt;
                continue;
            }

            stamp = stamp.wrapping_add(1);
            if stamp == 0 {
                marker.fill(0);
                stamp = 1;
            }
            marker[rep] = stamp;
            let mut distinct_rep = 1u32;
            for &w in &row_idx[col_ptr[rep]..col_ptr[rep + 1]] {
                if marker[w] != stamp {
                    marker[w] = stamp;
                    distinct_rep += 1;
                }
            }
            let rep_has_dups = distinct_rep != d_rep + 1;

            let mut prev = rep;
            let mut v_cur = nxt;
            while v_cur != EMPTY_U32 {
                let v = v_cur as usize;
                let v_next = next[v];

                let mut matched = false;
                if hashes[v] == h_rep && deg[v] == d_rep && marker[v] == stamp && !rep_has_dups {
                    let mut all_in = true;
                    for &w in &row_idx[col_ptr[v]..col_ptr[v + 1]] {
                        if marker[w] != stamp {
                            all_in = false;
                            break;
                        }
                    }
                    matched = all_in;
                }

                if matched {
                    parent_rep[v] = rep as u32;
                    num_merged += 1;
                    next[prev] = v_next;
                } else {
                    prev = v;
                }
                v_cur = v_next;
            }

            cur = next[rep];
        }
    }

    let n_comp = n - num_merged;

    // Early abort if compression ratio falls below caller's `min_ratio`.
    if min_ratio > 0.0 && (n as f64) < (n_comp as f64) * min_ratio {
        return None;
    }

    // Pass 4: Assign compressed IDs 0..n_comp, weights `vwgt`, and expansion CSR.
    let mut orig_to_comp = vec![0usize; n];
    let mut orig_to_comp_u32 = vec![0u32; n];
    let mut rep_of_comp = Vec::with_capacity(n_comp);
    let mut vwgt = vec![0u32; n_comp];

    let mut next_cid = 0usize;
    for u in 0..n {
        let r = parent_rep[u] as usize;
        if r == u {
            orig_to_comp[u] = next_cid;
            orig_to_comp_u32[u] = next_cid as u32;
            rep_of_comp.push(u);
            vwgt[next_cid] = 1;
            next_cid += 1;
        } else {
            let cid = orig_to_comp[r];
            orig_to_comp[u] = cid;
            orig_to_comp_u32[u] = cid as u32;
            vwgt[cid] += 1;
        }
    }
    debug_assert_eq!(next_cid, n_comp);

    let mut comp_ptr = vec![0usize; n_comp + 1];
    for c in 0..n_comp {
        comp_ptr[c + 1] = comp_ptr[c] + vwgt[c] as usize;
    }
    let mut comp_cursor = comp_ptr[..n_comp].to_vec();
    let mut comp_members = vec![0usize; n];
    for u in 0..n {
        let c = orig_to_comp[u];
        let pos = comp_cursor[c];
        comp_members[pos] = u;
        comp_cursor[c] = pos + 1;
    }

    // Pass 5: Build compressed adjacency CSC scanning ONLY each supervertex's representative.
    if num_merged == 0 {
        let mut c_col_ptr = Vec::with_capacity(n + 1);
        c_col_ptr.push(0);
        let mut c_row_idx = Vec::with_capacity(row_idx.len());
        for u in 0..n {
            for &v in &row_idx[col_ptr[u]..col_ptr[u + 1]] {
                if v != u {
                    c_row_idx.push(v);
                }
            }
            c_col_ptr.push(c_row_idx.len());
        }
        return Some(CompressedGraph {
            n_orig: n,
            n_comp,
            col_ptr: c_col_ptr,
            row_idx: c_row_idx,
            vwgt,
            orig_to_comp,
            comp_ptr,
            comp_members,
        });
    }

    let mut c_col_ptr = vec![0usize; n_comp + 1];
    let ratio = (n as f64) / (n_comp as f64);
    let est_c_nnz = ((row_idx.len() as f64) / (ratio * ratio) * 1.25) as usize + n_comp;
    let mut c_row_idx = Vec::with_capacity(est_c_nnz.min(row_idx.len()));

    for c in 0..n_comp {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            marker[..n_comp].fill(0);
            stamp = 1;
        }
        marker[c] = stamp;

        let col_start = c_row_idx.len();
        let rep = rep_of_comp[c];
        for &v in &row_idx[col_ptr[rep]..col_ptr[rep + 1]] {
            let cv = orig_to_comp_u32[v] as usize;
            if marker[cv] != stamp {
                marker[cv] = stamp;
                c_row_idx.push(cv);
            }
        }
        // Keep compressed columns strictly sorted so downstream AMD hits its clean fast path.
        c_row_idx[col_start..].sort_unstable();
        c_col_ptr[c + 1] = c_row_idx.len();
    }

    Some(CompressedGraph {
        n_orig: n,
        n_comp,
        col_ptr: c_col_ptr,
        row_idx: c_row_idx,
        vwgt,
        orig_to_comp,
        comp_ptr,
        comp_members,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_full_adj(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
        let mut adj = vec![Vec::new(); n];
        for &(u, v) in edges {
            if u != v {
                adj[u].push(v);
                adj[v].push(u);
            }
        }
        let mut col_ptr = vec![0usize; n + 1];
        let mut row_idx = Vec::new();
        for i in 0..n {
            adj[i].sort_unstable();
            adj[i].dedup();
            row_idx.extend_from_slice(&adj[i]);
            col_ptr[i + 1] = row_idx.len();
        }
        (col_ptr, row_idx)
    }

    #[test]
    fn prefilter_keeps_twins_at_both_compression_thresholds() {
        let n = 420usize;
        for (pairs, ratio) in [
            (20, COMPRESS_MIN_RATIO_ND),
            (70, COMPRESS_MIN_RATIO_AMD_AMF),
        ] {
            // Path of 1- and 2-vertex cliques. Permute the IDs so that the
            // implicit diagonal appears at different points in each row.
            let groups = n - pairs;
            let ids = |j| (j * 137 + 19) % n;
            let mut edges = Vec::new();
            for j in 0..n {
                for k in 0..j {
                    if (j % groups).abs_diff(k % groups) <= 1 {
                        edges.push((ids(j), ids(k)));
                    }
                }
            }
            let (ptr, rows) = build_full_adj(n, &edges);
            assert_eq!(
                try_compress_graph(n, &ptr, &rows, ratio).unwrap().n_comp,
                groups
            );
            assert!(may_compress(n, &ptr, &rows, ratio));
            let (ri, ci): (Vec<_>, Vec<_>) = edges.into_iter().unzip();
            let a = SymCscMatrix::from_triplets(n, &ri, &ci, &vec![1.; ri.len()]).unwrap();
            let graph = OrderingGraph::for_analysis(&a, ratio == COMPRESS_MIN_RATIO_ND);
            let q = graph.quotient.as_ref().unwrap();
            assert_eq!(q.n_comp, groups);
            q.verify_exactness(n, &ptr, &rows).unwrap();
        }
    }

    #[test]
    fn lower_amd_preserves_the_full_graph_permutation() {
        // Cross the vertex-width boundary. Include isolated variables,
        // missing diagonals and dense rows at both ends of a band.
        for n in [137, 811, 65_534, 65_535] {
            for band in [false, true] {
                let mut ptr = vec![0];
                let mut rows = Vec::new();
                for j in 0..n {
                    if j % 3 == 0 {
                        rows.push(j);
                    }
                    if j == 0 {
                        rows.extend(1..n - 2);
                    } else if j < n - 3 {
                        if band {
                            rows.extend(j + 1..(j + 4).min(n - 3));
                        }
                        rows.push(n - 3);
                    }
                    ptr.push(rows.len());
                }
                let values = vec![1.; rows.len()];
                let a = SymCscMatrix::from_lower_csc(n, ptr, rows, values).unwrap();
                let (p, r) = a.expand_full_pattern();
                let expected = amd::compute_amd(n, &p, &r);
                let graph = OrderingGraph::for_analysis(&a, true);
                assert_eq!(graph.col_ptr, p);
                assert_eq!(amd::from_lower(&a, &p).unwrap(), expected);
                assert_eq!(graph.order(OrderingStrategy::Amd, 1).0, expected);
                assert_eq!(graph.rows(), r);
                assert_eq!(graph.order(OrderingStrategy::Amd, 1).0, expected);
            }
        }
    }

    #[test]
    fn test_fem_3dof_grid_exact_3x_compression() {
        let nx = 4;
        let ny = 4;
        let n_nodes = nx * ny;
        let dof = 3;
        let n = n_nodes * dof;
        let mut edges = Vec::new();

        for node in 0..n_nodes {
            for a in 0..dof {
                for b in (a + 1)..dof {
                    edges.push((node * dof + a, node * dof + b));
                }
            }
            let x = node % nx;
            let y = node / nx;
            let mut add_block = |other: usize| {
                for a in 0..dof {
                    for b in 0..dof {
                        edges.push((node * dof + a, other * dof + b));
                    }
                }
            };
            if x + 1 < nx {
                add_block(node + 1);
            }
            if y + 1 < ny {
                add_block(node + nx);
            }
        }

        let (cp, ri) = build_full_adj(n, &edges);
        let cg = try_compress_graph(n, &cp, &ri, 1.20).expect("3x ratio >= 1.20");
        assert_eq!(cg.n_orig, 48);
        assert_eq!(cg.n_comp, 16);
        assert!((cg.compression_ratio() - 3.0).abs() < 1e-12);
        assert!(cg.vwgt.iter().all(|&w| w == 3));
        cg.verify_exactness(n, &cp, &ri).unwrap();
        assert!(cg.nnz() * 9 < ri.len());

        let c_perm = amd::compute_amd(cg.n_comp, &cg.col_ptr, &cg.row_idx);
        let full_perm = cg.expand_perm(&c_perm);
        let _inv = invert_and_validate_perm(n, &full_perm);

        let c_perm_amf = amf::compute_amf(cg.n_comp, &cg.col_ptr, &cg.row_idx);
        let full_perm_amf = cg.expand_perm(&c_perm_amf);
        let _inv_amf = invert_and_validate_perm(n, &full_perm_amf);
    }

    #[test]
    fn test_false_twins_not_merged_and_ratio_gating() {
        let edges = [(0, 2), (0, 3), (1, 2), (1, 3), (2, 3)];
        let (cp, ri) = build_full_adj(4, &edges);
        let cg = compress_graph(4, &cp, &ri);
        cg.verify_exactness(4, &cp, &ri).unwrap();
        assert_eq!(cg.n_comp, 3);
        assert_ne!(cg.orig_to_comp[0], cg.orig_to_comp[1]);
        assert_eq!(cg.orig_to_comp[2], cg.orig_to_comp[3]);

        // Ratio is 4/3 = 1.333: passes 1.20 gate, fails 1.50 gate.
        assert!(try_compress_graph(4, &cp, &ri, 1.20).is_some());
        assert!(try_compress_graph(4, &cp, &ri, 1.50).is_none());
    }
}
