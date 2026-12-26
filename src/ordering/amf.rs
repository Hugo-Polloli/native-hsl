//! Approximate Minimum Fill (AMF) & Hybrid AMD-MinFill (`HybAMF-Bitset`) ordering algorithm
//! over a compact quotient graph, with BBD-aware `P99Hybrid` dense-row detection.
//!
//! Pure Rust, zero external dependencies.
//! Public entry point: `compute_amf(n, col_ptr, row_idx) -> Vec<usize>`.
//!
//! Core algorithm (Hybrid Mass-Amortized AMF + AMD):
//! - Uses a flat quotient-graph workspace `iw`, aggressive element absorption,
//!   order-independent supervariable hashing, `P99Hybrid` dense-row exclusion, and
//!   non-recursive assembly-tree postordering.
//! - Computes an O(1)-per-element upper bound on elimination fill-in inside Phase 4:
//!     `fill_all`   = disjoint-complement clique-union fill (100% exact for |E_i| <= 2, A_i = 0)
//!     `fill_tight` = C(d, 2) - C(d_me, 2) - max_{e != me} (C(diff_e, 2) + diff_e * o_e)
//!     `fill`       = min(fill_all, fill_tight)
//! - Scores each live supervariable `i` (mass `m = nv[i]`, external degree `d`) by
//!   amortized total factor-NNZ + graph-fill cost per eliminated column:
//!     `score(i) = fill / m + d + (m - 1) / 2`
//! - Uses an exact O(1) 2-level 64-bit hierarchical bitset bucket queue (4096 buckets,
//!   3-instruction min lookup via `trailing_zeros`) backed by a 4-ary indexed overflow
//!   min-heap for scores >= 4096.

const EMPTY: isize = -1;
const HASH_MUL: usize = 0x9E37_79B9_7F4A_7C15;
const NOT_IN_HEAP: u32 = u32::MAX;
const BITSET_BUCKETS: usize = 4096; // 64 words * 64 bits

#[inline(always)]
fn flip(x: usize) -> isize {
    -(x as isize) - 2
}

#[inline(always)]
fn unflip(x: isize) -> usize {
    (-x - 2) as usize
}

/// Computes the `P99Hybrid` dense-row threshold in $O(n + \text{cap\_thr})$ time
/// using a capped L1-resident counting histogram (zero sorting, zero allocation when
/// `max_deg <= min_floor`).
///
/// Formula:
///   `cap_thr = min(n, max(min_floor, floor(k_cap * sqrt(n))))`
///   `thr     = min(cap_thr, max(min_floor, floor(3.5 * max(1, p99(deg)))))`
#[inline]
fn compute_p99_dense_threshold(deg: &[usize], k_cap: f64, min_floor: usize) -> usize {
    let n = deg.len();
    if n == 0 {
        return 0;
    }
    let cap_thr = ((k_cap * (n as f64).sqrt()) as usize).max(min_floor).min(n);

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

/// Fill approximation model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillModel {
    /// Tightest O(1)-per-element bound: `min(fill_all, fill_tight)`.
    MinAllTight,
    /// Disjoint-complement `fill_all` only.
    AllOnly,
    /// Degree-capped 2-clique `fill_tight` only.
    TightOnly,
    /// Textbook Rothberg & Eisenstat (1998) single-clique AMF: `C(d,2) - C(d_me,2)`.
    RothbergSingleClique,
}

/// Priority queue backend.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QueueKind {
    /// 4-ary indexed min-heap (exact `u64` score, tie-broken by degree then node id).
    Heap4,
    /// O(1) 2-level bitset bucket queue (`0..4096`, LIFO within bucket) + 4-ary overflow heap.
    BitsetBucket,
}

/// Configuration for `compute_amf_with_config`.
#[derive(Clone, Copy, Debug)]
pub struct AmfConfig {
    /// Weight `c` on external degree `d` in quarter-units (`c = c_q4 / 4.0`).
    pub c_q4: u64,
    /// Weight `b` on supervariable internal diagonal block `(m - 1) / 2` in quarter-units.
    pub m_diag_q4: u64,
    /// Integer quantization scale factor (e.g. 1, 2 or 4 for bitset buckets, 16 for heap).
    pub scale: u64,
    /// Whether to divide fill by supervariable mass `m = nv[i]`.
    pub amortize_by_mass: bool,
    /// Fill approximation model.
    pub fill_model: FillModel,
    /// Exact initial triangle counting for `active_deg <= init_tri_max_deg` (neighbor len <= cap).
    pub init_tri_max_deg: usize,
    /// Priority queue backend.
    pub queue: QueueKind,
}

impl Default for AmfConfig {
    fn default() -> Self {
        Self {
            c_q4: 4,      // 1.0 * d
            m_diag_q4: 4, // 1.0 * (m - 1) / 2
            scale: 1,
            amortize_by_mass: true,
            fill_model: FillModel::MinAllTight,
            init_tri_max_deg: 32,
            queue: QueueKind::BitsetBucket,
        }
    }
}

/// 4-ary indexed min-heap keyed by `(key_hi: u64, key_lo: u32, node: u32)`.
struct IndexedMinHeap {
    heap: Vec<u32>,
    pos: Vec<u32>,
    key_hi: Vec<u64>,
    key_lo: Vec<u32>,
}

impl IndexedMinHeap {
    fn new(n: usize) -> Self {
        Self {
            heap: Vec::with_capacity(n),
            pos: vec![NOT_IN_HEAP; n],
            key_hi: vec![0; n],
            key_lo: vec![0; n],
        }
    }

    #[inline(always)]
    fn less(&self, u: usize, v: usize) -> bool {
        let hu = self.key_hi[u];
        let hv = self.key_hi[v];
        if hu != hv {
            hu < hv
        } else {
            let lu = self.key_lo[u];
            let lv = self.key_lo[v];
            if lu != lv { lu < lv } else { u < v }
        }
    }

    #[inline(always)]
    fn sift_up(&mut self, mut idx: usize) {
        let u = self.heap[idx] as usize;
        while idx > 0 {
            let parent = (idx - 1) >> 2;
            let p = self.heap[parent] as usize;
            if self.less(u, p) {
                self.heap[idx] = p as u32;
                self.pos[p] = idx as u32;
                idx = parent;
            } else {
                break;
            }
        }
        self.heap[idx] = u as u32;
        self.pos[u] = idx as u32;
    }

    #[inline(always)]
    fn sift_down(&mut self, mut idx: usize) {
        let len = self.heap.len();
        let u = self.heap[idx] as usize;
        loop {
            let c0 = (idx << 2) + 1;
            if c0 >= len {
                break;
            }
            let end = (c0 + 4).min(len);
            let mut best = c0;
            let mut best_node = self.heap[c0] as usize;
            for c in (c0 + 1)..end {
                let cn = self.heap[c] as usize;
                if self.less(cn, best_node) {
                    best = c;
                    best_node = cn;
                }
            }
            if self.less(best_node, u) {
                self.heap[idx] = best_node as u32;
                self.pos[best_node] = idx as u32;
                idx = best;
            } else {
                break;
            }
        }
        self.heap[idx] = u as u32;
        self.pos[u] = idx as u32;
    }

    #[inline(always)]
    fn push(&mut self, u: usize, hi: u64, lo: u32) {
        debug_assert_eq!(self.pos[u], NOT_IN_HEAP);
        self.key_hi[u] = hi;
        self.key_lo[u] = lo;
        let idx = self.heap.len();
        self.heap.push(u as u32);
        self.pos[u] = idx as u32;
        self.sift_up(idx);
    }

    #[inline(always)]
    fn pop_min(&mut self) -> usize {
        let min_u = self.heap[0] as usize;
        self.pos[min_u] = NOT_IN_HEAP;
        let last_u = self.heap.pop().unwrap() as usize;
        if !self.heap.is_empty() {
            self.heap[0] = last_u as u32;
            self.pos[last_u] = 0;
            self.sift_down(0);
        }
        min_u
    }

    #[inline(always)]
    fn remove(&mut self, u: usize) {
        let idx = self.pos[u] as usize;
        if idx == NOT_IN_HEAP as usize {
            return;
        }
        self.pos[u] = NOT_IN_HEAP;
        let last_u = self.heap.pop().unwrap() as usize;
        if idx < self.heap.len() {
            self.heap[idx] = last_u as u32;
            self.pos[last_u] = idx as u32;
            if idx > 0 && self.less(last_u, self.heap[(idx - 1) >> 2] as usize) {
                self.sift_up(idx);
            } else {
                self.sift_down(idx);
            }
        }
    }
}

/// Exact O(1) 2-level hierarchical bitset bucket queue (4096 buckets, 512 bytes L1 bitset)
/// with 4-ary indexed overflow min-heap for scores >= 4096.
struct BitsetPriorityQueue {
    use_buckets: bool,
    level0: u64,
    level1: [u64; 64],
    head: Vec<isize>,
    next: Vec<isize>,
    prev: Vec<isize>,
    node_bucket: Vec<u16>,
    heap: IndexedMinHeap,
}

const NOT_IN_BUCKET: u16 = u16::MAX;

impl BitsetPriorityQueue {
    fn new(n: usize, kind: QueueKind) -> Self {
        match kind {
            QueueKind::Heap4 => Self {
                use_buckets: false,
                level0: 0,
                level1: [0u64; 64],
                head: Vec::new(),
                next: Vec::new(),
                prev: Vec::new(),
                node_bucket: Vec::new(),
                heap: IndexedMinHeap::new(n),
            },
            QueueKind::BitsetBucket => Self {
                use_buckets: true,
                level0: 0,
                level1: [0u64; 64],
                head: vec![EMPTY; BITSET_BUCKETS],
                next: vec![EMPTY; n],
                prev: vec![EMPTY; n],
                node_bucket: vec![NOT_IN_BUCKET; n],
                heap: IndexedMinHeap::new(n),
            },
        }
    }

    #[inline(always)]
    fn push(&mut self, u: usize, hi: u64, lo: u32) {
        if self.use_buckets && hi < BITSET_BUCKETS as u64 {
            let b = hi as usize;
            let old = self.head[b];
            self.next[u] = old;
            self.prev[u] = EMPTY;
            if old != EMPTY {
                self.prev[old as usize] = u as isize;
            } else {
                let w = b >> 6;
                self.level1[w] |= 1u64 << (b & 63);
                self.level0 |= 1u64 << w;
            }
            self.head[b] = u as isize;
            self.node_bucket[u] = b as u16;
        } else {
            self.heap.push(u, hi, lo);
        }
    }

    #[inline(always)]
    fn remove(&mut self, u: usize) {
        if self.use_buckets {
            let b = self.node_bucket[u];
            if b != NOT_IN_BUCKET {
                let bu = b as usize;
                let p = self.prev[u];
                let n = self.next[u];
                if p != EMPTY {
                    self.next[p as usize] = n;
                } else {
                    self.head[bu] = n;
                    if n == EMPTY {
                        let w = bu >> 6;
                        let new_mask = self.level1[w] & !(1u64 << (bu & 63));
                        self.level1[w] = new_mask;
                        if new_mask == 0 {
                            self.level0 &= !(1u64 << w);
                        }
                    }
                }
                if n != EMPTY {
                    self.prev[n as usize] = p;
                }
                self.node_bucket[u] = NOT_IN_BUCKET;
                return;
            }
        }
        self.heap.remove(u);
    }

    #[inline(always)]
    fn pop_min(&mut self) -> usize {
        if self.use_buckets && self.level0 != 0 {
            let w = self.level0.trailing_zeros() as usize;
            let bit = self.level1[w].trailing_zeros() as usize;
            let b = (w << 6) | bit;
            let u = self.head[b] as usize;
            let n = self.next[u];
            self.head[b] = n;
            if n != EMPTY {
                self.prev[n as usize] = EMPTY;
            } else {
                let new_mask = self.level1[w] & !(1u64 << bit);
                self.level1[w] = new_mask;
                if new_mask == 0 {
                    self.level0 &= !(1u64 << w);
                }
            }
            self.node_bucket[u] = NOT_IN_BUCKET;
            return u;
        }
        self.heap.pop_min()
    }
}

#[inline(always)]
fn compute_score(cfg: &AmfConfig, d: usize, nvi: usize, fill: u64) -> (u64, u32) {
    let d64 = d as u64;
    let m = nvi.max(1) as u64;
    let sc = cfg.scale;
    let fill_term = if cfg.amortize_by_mass {
        (fill.saturating_mul(sc) + (m >> 1)) / m
    } else {
        fill.saturating_mul(sc)
    };
    let deg_term = (d64.saturating_mul(cfg.c_q4).saturating_mul(sc)) >> 2;
    let diag_term = if cfg.m_diag_q4 > 0 {
        ((m - 1).saturating_mul(cfg.m_diag_q4).saturating_mul(sc)) >> 3
    } else {
        0
    };
    (
        fill_term.saturating_add(deg_term).saturating_add(diag_term),
        d as u32,
    )
}

/// Default recommended Hybrid Mass-Amortized AMF + AMD (`HybAMF-Bitset`) fill-reducing ordering.
pub fn compute_amf(n: usize, col_ptr: &[usize], row_idx: &[usize]) -> Vec<usize> {
    compute_amf_with_config(n, col_ptr, row_idx, AmfConfig::default())
}

/// Computes a fill-reducing permutation `perm` (`perm[new] = old`) with full configuration.
pub fn compute_amf_with_config(
    n: usize,
    col_ptr: &[usize],
    row_idx: &[usize],
    cfg: AmfConfig,
) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![0];
    }
    assert!(
        col_ptr.len() >= n + 1,
        "compute_amf: col_ptr length {} < n + 1 ({})",
        col_ptr.len(),
        n + 1
    );

    // -------------------------------------------------------------------------
    // 1. Preprocess: deduplicate/strip diagonals, detect dense rows (P99Hybrid), build iw
    // -------------------------------------------------------------------------
    let mut raw_deg = vec![0usize; n];
    let mut last_seen = vec![usize::MAX; n];

    for j in 0..n {
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        let mut deg = 0usize;
        for &r in &row_idx[start..end] {
            if r != j && r < n && last_seen[r] != j {
                last_seen[r] = j;
                deg += 1;
            }
        }
        raw_deg[j] = deg;
    }

    let min_floor = if n < 256 { 16 } else { 32 };
    let dense_threshold = compute_p99_dense_threshold(&raw_deg, 10.0, min_floor);

    let mut is_dense = vec![false; n];
    let mut dense_nodes = Vec::new();
    for j in 0..n {
        if raw_deg[j] > dense_threshold {
            is_dense[j] = true;
            dense_nodes.push(j);
        }
    }

    let n_dense = dense_nodes.len();
    let n_active = n - n_dense;

    if n_active == 0 {
        dense_nodes.sort_unstable_by_key(|&v| (raw_deg[v], v));
        return dense_nodes;
    }

    let active_deg = if n_dense == 0 {
        raw_deg.clone()
    } else {
        let mut adeg = vec![0usize; n];
        for j in 0..n {
            if is_dense[j] {
                continue;
            }
            let tag = j + n;
            let start = col_ptr[j];
            let end = col_ptr[j + 1];
            let mut deg = 0usize;
            for &r in &row_idx[start..end] {
                if r != j && r < n && !is_dense[r] && last_seen[r] != tag {
                    last_seen[r] = tag;
                    deg += 1;
                }
            }
            adeg[j] = deg;
        }
        adeg
    };

    let nnz_active: usize = active_deg.iter().sum();

    // Immediate early exit if removing dense rows isolates every remaining vertex (e.g. boyd1).
    if nnz_active == 0 {
        let mut perm = Vec::with_capacity(n);
        for j in 0..n {
            if !is_dense[j] {
                perm.push(j);
            }
        }
        dense_nodes.sort_unstable_by_key(|&v| (raw_deg[v], v));
        perm.extend_from_slice(&dense_nodes);
        return perm;
    }

    let mut pe = vec![EMPTY; n];
    let mut len = vec![0usize; n];
    let mut elen = vec![0isize; n];
    let mut nv = vec![1isize; n];
    let mut degree = vec![0usize; n];
    let mut w = vec![0isize; n];

    let mut fill_all_arr = vec![0u64; n];
    let mut best_other_clique = vec![0u64; n];
    let mut best_other_diff = vec![0u64; n];
    let mut var_mass_arr = vec![0u64; n];
    let mut pre_merge_nv = vec![0usize; n];

    let mut hhead = vec![EMPTY; n];
    let mut hnext = vec![EMPTY; n];
    let mut touched_hashes: Vec<usize> = Vec::with_capacity(64);
    let mut elim_order: Vec<usize> = Vec::with_capacity(n_active);

    let iw_init_cap = nnz_active + nnz_active / 5 + 2 * n + 64;
    let mut iw = vec![0isize; iw_init_cap];
    let mut pfree = 0usize;
    let mut nel = 0usize;

    for j in 0..n {
        if is_dense[j] {
            nv[j] = 0;
            pe[j] = EMPTY;
            elen[j] = EMPTY;
            continue;
        }
        let d = active_deg[j];
        if d == 0 {
            pe[j] = EMPTY;
            len[j] = 0;
            elen[j] = flip(nel);
            nv[j] = -1;
            nel += 1;
            elim_order.push(j);
            continue;
        }

        pe[j] = pfree as isize;
        len[j] = d;
        degree[j] = d;

        let tag = j + 2 * n;
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        for &r in &row_idx[start..end] {
            if r != j && r < n && !is_dense[r] && last_seen[r] != tag {
                last_seen[r] = tag;
                iw[pfree] = r as isize;
                pfree += 1;
            }
        }
        debug_assert_eq!(pfree - pe[j] as usize, d);
    }

    // Build initial priority queue (reverse insertion keeps lower indices at bucket head).
    let mut pq = BitsetPriorityQueue::new(n, cfg.queue);
    let mut mark_tri = if cfg.init_tri_max_deg > 0 {
        vec![0u32; n]
    } else {
        Vec::new()
    };
    let mut tri_stamp: u32 = 0;

    for j in (0..n).rev() {
        if is_dense[j] || active_deg[j] == 0 {
            continue;
        }
        let d = degree[j];
        let d64 = d as u64;
        let mut init_fill = d64 * d64.saturating_sub(1) / 2;
        if cfg.init_tri_max_deg > 0 && d >= 2 && d <= cfg.init_tri_max_deg {
            tri_stamp += 1;
            let pj = pe[j] as usize;
            for q in pj..(pj + d) {
                mark_tri[iw[q] as usize] = tri_stamp;
            }
            let mut edges_in_nb = 0u64;
            for q in pj..(pj + d) {
                let u = iw[q] as usize;
                let lu = len[u];
                if lu <= cfg.init_tri_max_deg {
                    let pu = pe[u] as usize;
                    for r in pu..(pu + lu) {
                        if mark_tri[iw[r] as usize] == tri_stamp {
                            edges_in_nb += 1;
                        }
                    }
                }
            }
            init_fill = init_fill.saturating_sub(edges_in_nb / 2);
        }
        let (hi, lo) = compute_score(&cfg, d, 1, init_fill);
        pq.push(j, hi, lo);
    }

    drop(mark_tri);
    drop(last_seen);
    drop(active_deg);
    drop(is_dense);

    // -------------------------------------------------------------------------
    // 2. Main Elimination Loop
    // -------------------------------------------------------------------------
    let mut wflg: isize = 2;
    let mut lemax: usize = 0;

    while nel < n_active {
        let me = pq.pop_min();

        let k = nel;
        let nvk = nv[me] as usize;
        nel += nvk;
        elim_order.push(me);

        let eln = elen[me] as usize;
        let ln = len[me];

        elen[me] = flip(k);
        nv[me] = -(nvk as isize);
        w[me] = 0;

        if ln == 0 {
            pe[me] = EMPTY;
            len[me] = 0;
            degree[me] = 0;
            continue;
        }

        let n_rem = n_active - nel;
        let pme1: usize;
        let mut pme2: usize;
        let mut dk = 0usize;

        if eln == 0 {
            let pme = pe[me] as usize;
            pme1 = pme;
            pme2 = pme;
            for p in pme..(pme + ln) {
                let i = iw[p] as usize;
                let nvi = nv[i];
                if nvi > 0 {
                    dk += nvi as usize;
                    nv[i] = -nvi;
                    iw[pme2] = i as isize;
                    pme2 += 1;
                    pq.remove(i);
                }
            }
            len[me] = pme2 - pme1;
            degree[me] = dk;
        } else {
            if pfree + n_rem > iw.len() {
                compress_iw(&mut iw, &mut pe, &len, &mut pfree);
                if pfree + n_rem > iw.len() || pfree * 4 > iw.len() * 3 {
                    let new_cap = (iw.len() * 2).max(pfree + n_rem + n + 64);
                    iw.resize(new_cap, 0);
                }
            }

            let pme = pe[me] as usize;
            pme1 = pfree;
            pme2 = pfree;

            for p in pme..(pme + eln) {
                let e = iw[p] as usize;
                let pe_e = pe[e];
                if pe_e >= 0 {
                    let e_start = pe_e as usize;
                    let e_end = e_start + len[e];
                    for q in e_start..e_end {
                        let i = iw[q] as usize;
                        let nvi = nv[i];
                        if nvi > 0 {
                            dk += nvi as usize;
                            nv[i] = -nvi;
                            iw[pme2] = i as isize;
                            pme2 += 1;
                            pq.remove(i);
                        }
                    }
                    pe[e] = flip(me);
                    w[e] = 0;
                    len[e] = 0;
                }
            }

            for p in (pme + eln)..(pme + ln) {
                let i = iw[p] as usize;
                let nvi = nv[i];
                if nvi > 0 {
                    dk += nvi as usize;
                    nv[i] = -nvi;
                    iw[pme2] = i as isize;
                    pme2 += 1;
                    pq.remove(i);
                }
            }

            pfree = pme2;
            pe[me] = pme1 as isize;
            len[me] = pme2 - pme1;
            degree[me] = dk;
        }

        if pme1 == pme2 {
            pe[me] = EMPTY;
            len[me] = 0;
            degree[me] = 0;
            w[me] = 0;
            continue;
        }

        // Phase 3: Compute external element weights |L_e \ L_me| via `w`.
        if wflg > isize::MAX - (n as isize) - 2 {
            reset_weights(&mut w, &mut wflg);
        }

        for p in pme1..pme2 {
            let i = iw[p] as usize;
            let nvi = -nv[i];
            let eln_i = elen[i] as usize;
            if eln_i > 0 {
                let pi = pe[i] as usize;
                for q in pi..(pi + eln_i) {
                    let e = iw[q] as usize;
                    let we = w[e];
                    if we >= wflg {
                        w[e] = we - nvi;
                    } else if we != 0 {
                        w[e] = (degree[e] as isize) + wflg - nvi;
                    }
                }
            }
        }

        // Phase 4: Update degrees, compute O(1)-per-element fill bounds, prune, hash.
        for p in pme1..pme2 {
            let i = iw[p] as usize;
            let nvi = (-nv[i]) as usize;
            let d_me = dk - nvi;

            let pi = pe[i] as usize;
            let eln_i = elen[i] as usize;
            let len_i = len[i];
            let end_e = pi + eln_i;
            let end_all = pi + len_i;

            let mut dst = pi;
            let mut new_eln = 0usize;
            let mut d_ext = 0usize;
            let mut var_mass = 0usize;
            let mut sum_clique_pairs: u64 = 0;
            let mut sum_overlap_pairs: u64 = 0;
            let mut max_other_clique: u64 = 0;
            let mut max_other_diff: u64 = 0;
            let mut hash = 0usize;

            for q in pi..end_e {
                let e = iw[q] as usize;
                let we = w[e];
                if we == 0 {
                    continue;
                }
                let diff = (we - wflg) as usize;
                if diff == 0 {
                    pe[e] = flip(me);
                    w[e] = 0;
                    len[e] = 0;
                } else {
                    iw[dst] = e as isize;
                    dst += 1;
                    new_eln += 1;
                    d_ext += diff;
                    hash = hash.wrapping_add(e.wrapping_mul(HASH_MUL));

                    let diff64 = diff as u64;
                    let deg_e = degree[e];
                    let o_e = deg_e.saturating_sub(diff).saturating_sub(nvi).min(d_me) as u64;
                    let internal_diff_pairs = diff64 * diff64.saturating_sub(1) / 2;
                    let ov_pairs = diff64 * o_e;
                    sum_clique_pairs += internal_diff_pairs;
                    sum_overlap_pairs += ov_pairs;
                    let c_contrib = internal_diff_pairs + ov_pairs;
                    if c_contrib > max_other_clique {
                        max_other_clique = c_contrib;
                        max_other_diff = diff64;
                    }
                }
            }

            for q in end_e..end_all {
                let j = iw[q] as usize;
                let nvj = nv[j];
                if nvj > 0 {
                    let mv = nvj as usize;
                    iw[dst] = j as isize;
                    dst += 1;
                    d_ext += mv;
                    var_mass += mv;
                    if mv > 1 {
                        let mv64 = mv as u64;
                        sum_clique_pairs += mv64 * (mv64 - 1) / 2;
                    }
                    hash = hash.wrapping_add(j.wrapping_mul(HASH_MUL));
                }
            }

            if dst < end_all {
                let insert_pos = pi + new_eln;
                if insert_pos < dst {
                    iw[dst] = iw[insert_pos];
                }
                iw[insert_pos] = me as isize;
                new_eln += 1;
                dst += 1;
                elen[i] = new_eln as isize;
                len[i] = dst - pi;
            } else {
                let new_len = (dst - pi) + 1;
                if pfree + new_len > iw.len() {
                    let new_cap = (iw.len() * 2).max(pfree + new_len + n + 64);
                    iw.resize(new_cap, 0);
                }
                let new_pi = pfree;
                for off in 0..new_eln {
                    iw[new_pi + off] = iw[pi + off];
                }
                iw[new_pi + new_eln] = me as isize;
                let var_count = (dst - pi) - new_eln;
                for off in 0..var_count {
                    iw[new_pi + new_eln + 1 + off] = iw[pi + new_eln + off];
                }
                pe[i] = new_pi as isize;
                elen[i] = (new_eln + 1) as isize;
                len[i] = new_len;
                pfree += new_len;
                new_eln += 1;
            }

            let d_bound = d_ext + d_me;
            let d = if new_eln == 1 {
                d_bound.min(n_rem - nvi)
            } else {
                d_bound.min(degree[i].saturating_add(d_me)).min(n_rem - nvi)
            };
            degree[i] = d;

            let d_ext64 = d_ext as u64;
            let d_me64 = d_me as u64;
            let ext_cross =
                (d_ext64 * d_ext64.saturating_sub(1) / 2).saturating_sub(sum_clique_pairs);
            let me_cross = (d_ext64 * d_me64).saturating_sub(sum_overlap_pairs);
            fill_all_arr[i] = ext_cross + me_cross;
            best_other_clique[i] = max_other_clique;
            best_other_diff[i] = max_other_diff;
            var_mass_arr[i] = var_mass as u64;
            pre_merge_nv[i] = nvi;

            let h = hash % n;
            if hhead[h] == EMPTY {
                touched_hashes.push(h);
            }
            hnext[i] = hhead[h];
            hhead[h] = i as isize;
        }

        lemax = lemax.max(dk);
        wflg += (lemax as isize) + 1;
        if wflg > isize::MAX - (n as isize) - 2 {
            reset_weights(&mut w, &mut wflg);
        }

        // Phase 5: Supervariable detection.
        for &h in &touched_hashes {
            let mut cur = hhead[h];
            hhead[h] = EMPTY;

            while cur != EMPTY {
                let i = cur as usize;
                let nxt = hnext[i];
                if nxt == EMPTY {
                    break;
                }

                let len_i = len[i];
                let elen_i = elen[i];
                let pi = pe[i] as usize;

                if wflg > isize::MAX - (n as isize) - 2 {
                    reset_weights(&mut w, &mut wflg);
                }

                for q in pi..(pi + len_i) {
                    w[iw[q] as usize] = wflg;
                }

                let mut jlast = i;
                let mut jcur = nxt;
                while jcur != EMPTY {
                    let j = jcur as usize;
                    let jnext = hnext[j];
                    let indistinguishable = len[j] == len_i && elen[j] == elen_i && {
                        let pj = pe[j] as usize;
                        iw[pj..(pj + len_i)].iter().all(|&x| w[x as usize] == wflg)
                    };

                    if indistinguishable {
                        let nvi = (-nv[i]) as usize;
                        let nvj = (-nv[j]) as usize;
                        pe[j] = flip(i);
                        nv[i] += nv[j];
                        nv[j] = 0;
                        elen[j] = EMPTY;
                        len[j] = 0;
                        degree[i] = degree[i]
                            .saturating_sub(nvj)
                            .min(degree[j].saturating_sub(nvi));
                        hnext[jlast] = jnext;
                    } else {
                        jlast = j;
                    }
                    jcur = jnext;
                }

                wflg += 1;
                cur = hnext[i];
            }
        }
        touched_hashes.clear();

        // Phase 6: Finalize element `me` and re-insert surviving L_me into queue.
        let mut dst = pme1;
        for p in pme1..pme2 {
            let i = iw[p] as usize;
            if nv[i] == 0 {
                continue;
            }
            let nvi = (-nv[i]) as usize;
            nv[i] = nvi as isize;
            iw[dst] = i as isize;
            dst += 1;

            let d = degree[i].min(n_rem - nvi);
            degree[i] = d;

            let d_me_new = dk.saturating_sub(nvi);
            let merged_mass = nvi.saturating_sub(pre_merge_nv[i]) as u64;
            let fill_all = fill_all_arr[i].saturating_sub(merged_mass * var_mass_arr[i]);
            let adj_best_other =
                best_other_clique[i].saturating_sub(merged_mass * best_other_diff[i]);

            let d64 = d as u64;
            let d_me64 = (d_me_new.min(d)) as u64;
            let total_pairs = d64 * d64.saturating_sub(1) / 2;
            let me_pairs = d_me64 * d_me64.saturating_sub(1) / 2;
            let fill_re = total_pairs.saturating_sub(me_pairs);
            let fill_tight = fill_re.saturating_sub(adj_best_other);

            let fill = match cfg.fill_model {
                FillModel::MinAllTight => fill_all.min(fill_tight),
                FillModel::AllOnly => fill_all,
                FillModel::TightOnly => fill_tight,
                FillModel::RothbergSingleClique => fill_re,
            };

            let (hi, lo) = compute_score(&cfg, d, nvi, fill);
            pq.push(i, hi, lo);
        }

        if pme2 == pfree {
            pfree = dst;
        }
        len[me] = dst - pme1;
        if len[me] == 0 {
            pe[me] = EMPTY;
            w[me] = 0;
        } else {
            w[me] = 1;
        }
    }

    // -------------------------------------------------------------------------
    // 3. Phase 7: Path-compress merged variables & postorder assembly tree
    // -------------------------------------------------------------------------
    let mut merged_head = vec![EMPTY; n];
    let mut merged_next = vec![EMPTY; n];

    for j in 0..n {
        if nv[j] == 0 && pe[j] != EMPTY {
            let mut p = unflip(pe[j]);
            while nv[p] == 0 {
                p = unflip(pe[p]);
            }
            let mut x = j;
            while x != p {
                let next_x = unflip(pe[x]);
                pe[x] = flip(p);
                x = next_x;
            }
            merged_next[j] = merged_head[p];
            merged_head[p] = j as isize;
        }
    }

    let mut child_head = vec![EMPTY; n];
    let mut child_next = vec![EMPTY; n];
    let mut roots = Vec::new();

    for &u in elim_order.iter().rev() {
        let p = pe[u];
        if p == EMPTY {
            roots.push(u);
        } else {
            let parent = unflip(p);
            child_next[u] = child_head[parent];
            child_head[parent] = u as isize;
        }
    }
    roots.reverse();

    let mut perm = Vec::with_capacity(n);
    let mut stack = Vec::with_capacity(64);

    for root in roots {
        stack.push(root);
        while let Some(&u) = stack.last() {
            let c = child_head[u];
            if c != EMPTY {
                child_head[u] = child_next[c as usize];
                stack.push(c as usize);
            } else {
                stack.pop();
                perm.push(u);
                let mut m = merged_head[u];
                while m != EMPTY {
                    perm.push(m as usize);
                    m = merged_next[m as usize];
                }
            }
        }
    }

    if !dense_nodes.is_empty() {
        dense_nodes.sort_unstable_by_key(|&v| (raw_deg[v], v));
        perm.extend_from_slice(&dense_nodes);
    }

    debug_assert_eq!(perm.len(), n);
    perm
}

#[cold]
fn reset_weights(w: &mut [isize], wflg: &mut isize) {
    for val in w.iter_mut() {
        if *val != 0 {
            *val = 1;
        }
    }
    *wflg = 2;
}

fn compress_iw(iw: &mut [isize], pe: &mut [isize], len: &[usize], pfree: &mut usize) {
    let n = pe.len();
    for j in 0..n {
        let p = pe[j];
        if p >= 0 {
            if len[j] == 0 {
                pe[j] = EMPTY;
            } else {
                let pu = p as usize;
                pe[j] = iw[pu];
                iw[pu] = flip(j);
            }
        }
    }

    let old_pfree = *pfree;
    let mut p1 = 0usize;
    let mut p2 = 0usize;
    while p1 < old_pfree {
        let val = iw[p1];
        if val < 0 {
            let j = unflip(val);
            let first_entry = pe[j];
            pe[j] = p2 as isize;
            iw[p2] = first_entry;
            let rem = len[j] - 1;
            p1 += 1;
            p2 += 1;
            if rem > 0 {
                if p1 != p2 {
                    iw.copy_within(p1..(p1 + rem), p2);
                }
                p1 += rem;
                p2 += rem;
            }
        } else {
            p1 += 1;
        }
    }
    *pfree = p2;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build_adj(n: usize, edges: &[(usize, usize)]) -> (Vec<usize>, Vec<usize>) {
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

    fn assert_bijection(n: usize, perm: &[usize]) {
        assert_eq!(perm.len(), n);
        let mut seen = vec![false; n];
        for &v in perm {
            assert!(v < n, "out of bounds vertex {v} for n={n}");
            assert!(!seen[v], "duplicate vertex {v}");
            seen[v] = true;
        }
    }

    #[test]
    fn test_edge_cases() {
        assert_eq!(compute_amf(0, &[0], &[]), Vec::<usize>::new());
        assert_eq!(compute_amf(1, &[0, 0], &[]), vec![0]);

        // Disconnected + isolated vertices
        let (cp, ri) = build_adj(8, &[(0, 1), (1, 2), (4, 5), (5, 6), (4, 6)]);
        assert_bijection(8, &compute_amf(8, &cp, &ri));

        // Arrow / dense hub graph
        let n_arrow = 150;
        let mut edges = Vec::new();
        for i in 1..n_arrow {
            edges.push((0, i));
            if i + 1 < n_arrow {
                edges.push((i, i + 1));
            }
        }
        let (cp, ri) = build_adj(n_arrow, &edges);
        let perm = compute_amf(n_arrow, &cp, &ri);
        assert_bijection(n_arrow, &perm);
        assert_eq!(*perm.last().unwrap(), 0, "dense hub should be ordered last");

        // All-dense complete graph K_30
        let n_k = 30;
        let mut k_edges = Vec::new();
        for i in 0..n_k {
            for j in (i + 1)..n_k {
                k_edges.push((i, j));
            }
        }
        let (cp, ri) = build_adj(n_k, &k_edges);
        assert_bijection(n_k, &compute_amf(n_k, &cp, &ri));
    }

    #[test]
    fn test_3d_grid_both_queues() {
        let (nx, ny, nz) = (8, 8, 8);
        let n = nx * ny * nz;
        let mut edges = Vec::new();
        for z in 0..nz {
            for y in 0..ny {
                for x in 0..nx {
                    let u = (z * ny + y) * nx + x;
                    if x + 1 < nx {
                        edges.push((u, u + 1));
                    }
                    if y + 1 < ny {
                        edges.push((u, u + nx));
                    }
                    if z + 1 < nz {
                        edges.push((u, u + nx * ny));
                    }
                }
            }
        }
        let (cp, ri) = build_adj(n, &edges);
        assert_bijection(n, &compute_amf(n, &cp, &ri));
        let heap_cfg = AmfConfig {
            queue: QueueKind::Heap4,
            ..AmfConfig::default()
        };
        assert_bijection(n, &compute_amf_with_config(n, &cp, &ri, heap_cfg));
    }

    #[test]
    fn test_p99_hybrid_graded_bbd_and_pure_arrowhead() {
        // Graded BBD graph: border rows well below 10*sqrt(n) caught by P99Hybrid.
        let n = 4000;
        let n_border = 12;
        let mut edges = Vec::new();
        for b in 0..n_border {
            let span = 100 + b * 6;
            let base = n_border + b * 250;
            for k in 0..span {
                edges.push((b, base + (k % (n - base))));
            }
        }
        for v in n_border..(n - 1) {
            edges.push((v, v + 1));
        }
        let (cp, ri) = build_adj(n, &edges);
        let perm = compute_amf(n, &cp, &ri);
        assert_bijection(n, &perm);
        let tail = &perm[(n - n_border)..n];
        for b in 0..n_border {
            assert!(
                tail.contains(&b),
                "expected graded BBD border row {b} in tail {tail:?}"
            );
        }

        // Pure arrowhead (boyd1-like: removing dense rows isolates all remaining vertices).
        let n_arr = 500;
        let mut arr_edges = Vec::new();
        for b in 0..3 {
            for v in 3..n_arr {
                arr_edges.push((b, v));
            }
        }
        let (cp2, ri2) = build_adj(n_arr, &arr_edges);
        let perm2 = compute_amf(n_arr, &cp2, &ri2);
        assert_bijection(n_arr, &perm2);
        let tail2 = &perm2[(n_arr - 3)..n_arr];
        for b in 0..3 {
            assert!(tail2.contains(&b), "expected arrowhead row {b} in tail");
        }
    }

    #[test]
    fn test_dirty_input_with_duplicates_and_diagonals() {
        let n = 6;
        let col_ptr = vec![0, 4, 8, 12, 16, 20, 23];
        let row_idx = vec![
            0, 1, 1, 2, // col 0
            0, 1, 2, 0, // col 1
            0, 1, 3, 2, // col 2
            2, 3, 4, 4, // col 3
            3, 5, 4, 3, // col 4
            4, 5, 4, // col 5
        ];
        let perm = compute_amf(n, &col_ptr, &row_idx);
        assert_bijection(n, &perm);
    }
}
