//! Extra equilibration for heterogeneous units on saddle-point systems.
//!
//! A large coefficient can be the maximum in many different rows. Unit
//! row maxima then conceal an entire set of numerically missing pivots.
//! A maximum-product matching supplies a feasible dual with a full pivot
//! pattern. Its dual need not be unique, so we reduce the remaining spread
//! of the log magnitudes before snapping the scales to powers of two.

use super::matching_scale;
use crate::kernel::{exponent, power_of_two};
use crate::symbolic::structural::Deficiency;

const BITS: i32 = f64::MANTISSA_DIGITS as i32;
// A scalar Schur pivot can contain a weak coupling squared. A
// regularized saddle may lose precision well before a pivot rounds
// to zero. Leave about half of the significand after the squaring.
pub(crate) const MATCH_BITS: i32 = 12;

/// Binary range of the nonzero magnitudes. Shift out the sign and wrap
/// both zeros to the largest key for the minimum. The loop vectorizes.
pub(crate) fn range(values: impl Iterator<Item = f64>) -> i32 {
    let (mut lo, mut hi) = (u64::MAX, 0);
    for v in values {
        let key = v.to_bits() << 1;
        lo = lo.min(key.wrapping_sub(1));
        hi = hi.max(key);
    }
    if hi == 0 {
        return 0;
    }
    exponent(f64::from_bits(hi >> 1)) - exponent(f64::from_bits((lo + 1) >> 1))
}

/// A small residual in the input units may hide large errors after
/// undoing a congruence. Restrict multiplier growth for extreme scale
/// ratios and for rescaled systems controlled by off-diagonal pivots:
/// nearly all diagonals weak, or a zero block as large as its complement.
pub(crate) fn pivot_threshold(
    opts: &crate::SolverOptions,
    scale: &[f64],
    ptr: &[usize],
    row: &[usize],
    value: impl Fn(usize) -> f64,
) -> f64 {
    let u = opts.pivot_threshold;
    if !opts.scaling || opts.small_pivot_tol <= 0. || u >= 0.2 {
        return u;
    }
    let spread = range(scale.iter().copied());
    if spread > 2 * BITS {
        return 0.2;
    }
    if u < power_of_two(-MATCH_BITS) || spread < 6 {
        return u;
    }
    if spread > BITS {
        return 0.2;
    }
    let diagonal = |j: usize| {
        let p = ptr[j];
        if p < ptr[j + 1] && row[p] == j {
            value(p).abs()
        } else {
            0.
        }
    };
    let n = scale.len();
    let mut zeros = 0;
    let mut weak = 0;
    let (mut lo, mut hi) = (i32::MAX, i32::MIN);
    for (j, &s) in scale.iter().enumerate() {
        let d = diagonal(j);
        zeros += usize::from(d == 0.);
        let e = exponent(s);
        if exponent(d) + 2 * e < -MATCH_BITS {
            weak += 1;
            lo = lo.min(e);
            hi = hi.max(e);
        }
    }
    // A few strong diagonals may account for the whole scale range.
    // A common exponent on the weak rows preserves their relative
    // scales. For moderate spreads retain the requested bound there
    // to avoid propagating delays through many small fronts.
    if weak >= n - n / 4 && (spread >= MATCH_BITS || lo != hi) {
        return 0.2;
    }
    if zeros >= n.div_ceil(2) {
        // A zero-diagonal set of this size with no interior edges
        // requires a distinct partner for every one of its rows.
        for j in 0..n {
            if diagonal(j) == 0.
                && (ptr[j]..ptr[j + 1]).any(|p| value(p) != 0. && diagonal(row[p]) == 0.)
            {
                return u;
            }
        }
        return 0.2;
    }
    u
}

// Look for a full matching of entries whose squares retain a safety margin.
// A lack of such a matching only triggers a scaling attempt. It never
// determines the rank. If nothing is discarded, a weighted matching
// cannot improve the cardinality either.
fn missing(
    ptr: &[usize],
    row: &[usize],
    values: &[f64],
    mate: &mut Vec<u32>,
    deficit: usize,
    strong: impl Fn(usize, usize, f64) -> bool,
) -> bool {
    let n = ptr.len() - 1;
    let mut starts = Vec::with_capacity(n + 1);
    let mut edges = Vec::with_capacity(row.len());
    let mut discarded = false;
    for j in 0..n {
        starts.push(edges.len());
        for p in ptr[j]..ptr[j + 1] {
            let i = row[p];
            let v = values[p];
            if v != 0. {
                if strong(i, j, v) {
                    edges.push(i)
                } else {
                    discarded = true;
                }
            }
        }
    }
    starts.push(edges.len());
    mate.clear();

    // A strong matching with the structural rank preserves all
    // potentially independent rows, even in a deficient component.
    discarded
        && Deficiency::lacks_matching(&starts, &edges, mate)
        && mate.iter().filter(|&&m| m == u32::MAX).count() > deficit
}

/// A strong matching certifies structural coverage at the chosen cutoff.
/// It says nothing about cancellation. Its entries are rechecked with
/// the current values and scale on the same symbolic analysis.
pub(crate) struct Coverage {
    pub(crate) threshold: f64,
    pub(crate) deficit: usize,
    pub(crate) searched: bool,
    mate: Vec<u32>,
    slots: Vec<usize>,
}

impl Default for Coverage {
    fn default() -> Self {
        Self {
            mate: Vec::new(),
            slots: Vec::new(),
            threshold: 1.,
            deficit: 0,
            searched: false,
        }
    }
}
impl Coverage {
    // A witness for the symbolic rank also certifies the current
    // pattern if no chosen entry has become zero. An assignment of
    // smaller size is never cached, since an inactive coefficient
    // might become nonzero in the very next factorization.
    pub(crate) fn current_deficiency(&mut self, mat: &super::SymCscMatrix) -> Option<Deficiency> {
        if !mat.values.contains(&0.)
            || (self.slots.len() == mat.n
                && self
                    .slots
                    .iter()
                    .all(|&p| p == usize::MAX || mat.values[p] != 0.))
        {
            return None;
        }
        self.slots.clear();
        let active = Deficiency::active(
            &mat.col_ptr,
            &mat.row_idx,
            |p| mat.values[p] != 0.,
            &mut self.mate,
        );
        if active.is_none() {
            self.locate(&mat.col_ptr, &mat.row_idx);
        }
        active
    }

    fn locate(&mut self, ptr: &[usize], row: &[usize]) {
        debug_assert!(self.slots.is_empty());
        for (j, &i) in self.mate.iter().enumerate() {
            if i == u32::MAX {
                self.slots.push(usize::MAX);
                continue;
            }
            let i = i as usize;
            if i == j {
                self.slots.push(ptr[j]);
                continue;
            }
            let col = i.min(j);
            let r = i.max(j);
            let start = ptr[col];
            let Ok(k) = row[start..ptr[col + 1]].binary_search(&r) else {
                self.slots.clear();
                break;
            };
            self.slots.push(start + k);
        }
    }

    // A witness found in the stored triangle avoids constructing the
    // full filtered graph. Start with a maximal set of weak-weak
    // pairs. Only then give up strong diagonals to cover remaining rows.
    fn cover(
        &mut self,
        ptr: &[usize],
        row: &[usize],
        strong: impl Fn(usize, usize, usize) -> bool,
        diagonal: impl Fn(usize) -> bool,
    ) -> bool {
        const FREE: u32 = u32::MAX;
        let n = ptr.len() - 1;
        self.mate.clear();
        self.slots.clear();
        let mut left = 0;
        for j in 0..n {
            self.mate.push(if diagonal(j) {
                j as u32
            } else {
                left += 1;
                FREE
            });
            self.slots.push(ptr[j]);
        }
        for j in (0..n).rev() {
            if self.mate[j] != FREE {
                continue;
            }
            for p in (ptr[j]..ptr[j + 1]).rev() {
                let i = row[p];
                if i != j && self.mate[i] == FREE && strong(i, j, p) {
                    left -= 2;
                    self.link(i, j, p);
                    break;
                }
            }
        }
        for j in 0..n {
            if left == 0 {
                return true;
            }
            let free = self.mate[j] == FREE;
            if !free && self.mate[j] != j as u32 {
                continue;
            }
            for p in ptr[j]..ptr[j + 1] {
                let i = row[p];
                let available = if free {
                    self.mate[i] == i as u32
                } else {
                    self.mate[i] == FREE
                };
                if available && strong(i, j, p) {
                    left -= 1;
                    self.link(i, j, p);
                    break;
                }
            }
        }
        if left == 0 {
            return true;
        }

        // Try disjoint alternating paths before paying for the general
        // bipartite search. Use only lower entries for new pairs. Follow
        // existing pairs in either direction. A vertex is visited at most
        // once, so the extra scan is linear even for very long paths.
        let mut seen = vec![false; n];
        let mut path = Vec::new();
        for root in 0..n {
            let free = self.mate[root] == FREE;
            if seen[root] || (!free && self.mate[root] != root as u32) {
                continue;
            }
            seen[root] = true;
            path.clear();
            path.push((root, ptr[root]));
            while let Some(&mut (j, ref mut slot)) = path.last_mut() {
                if *slot == ptr[j + 1] {
                    path.pop();
                    continue;
                }
                let p = *slot;
                *slot += 1;
                let i = row[p];
                let k = self.mate[i];
                if seen[i] || (k == i as u32 && !free) || !strong(i, j, p) {
                    continue;
                }
                if k == FREE || k == i as u32 {
                    // At least one endpoint is uncovered. Each internal
                    // vertex trades its previous pair for one new pair.
                    left -= usize::from(free) + usize::from(k == FREE);
                    for &(v, end) in &path {
                        self.link(v, row[end - 1], end - 1);
                    }
                    if left == 0 {
                        return true;
                    }
                    break;
                }
                if !seen[k as usize] {
                    seen[i] = true;
                    seen[k as usize] = true;
                    path.push((k as usize, ptr[k as usize]));
                }
            }
        }
        false
    }

    fn link(&mut self, i: usize, j: usize, p: usize) {
        self.mate[i] = j as u32;
        self.mate[j] = i as u32;
        self.slots[i] = p;
        self.slots[j] = p;
    }

    // Sparse IPM solves can deliberately request a smaller pivot
    // threshold. Respect it down to the square-root roundoff limit.
    pub(super) fn bits(&self) -> i32 {
        (-exponent(self.threshold)).clamp(MATCH_BITS, BITS / 2)
    }
}
pub(super) fn missing_scaled(
    ptr: &[usize],
    row: &[usize],
    values: &[f64],
    scale: &[f64],
    peak: f64,
    c: &mut Coverage,
) -> bool {
    let cutoff = peak * power_of_two(-MATCH_BITS);
    let loose = peak * power_of_two(-c.bits());
    let n = scale.len();
    let diagonal = |j: usize| {
        let p = ptr[j];
        p < ptr[j + 1] && row[p] == j && values[p].abs() * (scale[j] * scale[j]) >= cutoff
    };
    // A weak but nonzero primal diagonal may carry the last
    // significant bits of a Schur pivot. A low requested threshold
    // permits smaller exchange edges only away from such diagonals.
    let weak_finite = |j: usize| {
        let p = ptr[j];
        p < ptr[j + 1] && row[p] == j && values[p] != 0. && !diagonal(j)
    };
    let strong = |i: usize, j: usize, v: f64| {
        let x = v.abs() * (scale[i] * scale[j]);
        x >= cutoff || (x >= loose && !weak_finite(i) && !weak_finite(j))
    };
    if c.slots.len() == n
        && c.slots
            .iter()
            .enumerate()
            .all(|(i, &p)| p == usize::MAX || strong(i, c.mate[i] as usize, values[p]))
    {
        return false;
    }
    // Even a single weak block can lose precision before a zero
    // pivot is detected. Require coverage of every row.
    // Each strong diagonal supplies its own matched edge. Once these
    // attain the structural rank no off-diagonal search can improve it.
    if (0..n).filter(|&j| !diagonal(j)).nth(c.deficit).is_none() {
        return false;
    }
    if c.deficit == 0
        && n < u32::MAX as usize
        && c.cover(ptr, row, |i, j, p| strong(i, j, values[p]), diagonal)
    {
        return false;
    }
    c.slots.clear();
    if missing(ptr, row, values, &mut c.mate, c.deficit, strong) {
        // Explicit zeros may make the true structural rank smaller
        // than the stored pattern suggests. If the strong edges
        // already attain it, skip the logarithmic search. Such a
        // witness cannot be reused when the zero pattern changes.
        let deficit = c.mate.iter().filter(|&&m| m == u32::MAX).count();
        return active_deficiency(ptr, row, values)
            .is_none_or(|m| m.iter().filter(|&&v| v == u32::MAX).count() < deficit);
    }
    c.locate(ptr, row);
    false
}

// A short prefix often suffices for heterogeneous units. A narrow
// prefix still requires the full range, including any late outlier.
fn spans_cutoff(values: &[f64]) -> bool {
    (values.len() > 256 && range(values[..256].iter().copied()) >= MATCH_BITS)
        || range(values.iter().copied()) >= MATCH_BITS
}

pub(super) fn needs_matching(
    ptr: &[usize],
    row: &[usize],
    values: &[f64],
    scale: &[f64],
    coverage: &mut Coverage,
) -> bool {
    let n = scale.len();
    let bits = coverage.bits();
    let weak = (0..n)
        .filter(|&j| {
            let p = ptr[j];
            p == ptr[j + 1]
                || row[p] != j
                || values[p].abs() * (scale[j] * scale[j]) < power_of_two(-MATCH_BITS)
        })
        .count();
    if weak == 0 {
        return false;
    }
    let spread = range(scale.iter().copied());
    spread > 2 * BITS
        || (bits == MATCH_BITS && spread > BITS)
        || (spans_cutoff(values)
            && ((bits == MATCH_BITS && spread >= 12 && weak >= n - n / 4)
                || missing_scaled(ptr, row, values, scale, 1., coverage)))
}

// Complex inputs have no prior matching. Use the actual row peaks from
// the validation pass to measure strength in the original coordinates.
pub(crate) fn needs_initial_matching(
    ptr: &[usize],
    row: &[usize],
    values: &[f64],
    peak: &[f64],
) -> bool {
    let n = peak.len();
    if peak.contains(&0.) {
        return false;
    }
    let weak = (0..n)
        .filter(|&j| {
            let p = ptr[j];
            p == ptr[j + 1] || row[p] != j || exponent(values[p]) < exponent(peak[j]) - 12
        })
        .count();
    if weak == 0 {
        return false;
    }
    let spread = range(peak.iter().copied());
    spread > BITS
        || (spread >= 12 && weak >= n - n / 4)
        || missing(ptr, row, values, &mut Vec::new(), 0, |i, j, v| {
            exponent(v) >= exponent(peak[i].max(peak[j])) - MATCH_BITS
        })
}

#[derive(Clone, Copy)]
struct Edge {
    i: u32,
    j: u32,
    log: f64,
    weight: f64,
}

impl Edge {
    fn endpoints(&self) -> (usize, usize) {
        (self.i as usize, self.j as usize)
    }
}

// In a bipartite block, opposite shifts on the two sides leave all
// interior entries unchanged. Even tiny diagonals or a single odd
// cycle can then dominate the unconstrained fit. When every vertex
// already has two sizable off-diagonal choices, retain that coverage.
// A four-bit movement at each endpoint can cost at most eight bits
// on an edge, limiting the deficit to 20 bits before the norm polish.
// Apply the limit to a whole connected component, never just one end
// of a long alternating path which needs a substantial correction.
fn limit_drift(edges: &[Edge], matched: &[f64], u: &mut [f64]) {
    use crate::symbolic::etree::dsu_find_u32;
    let n = u.len();
    let mut parent: Vec<_> = (0..n as u32).collect();
    let mut degree = vec![0u8; n];
    for edge in edges {
        let (i, j) = edge.endpoints();
        if i == j {
            continue;
        }
        if edge.log + matched[i] + matched[j] >= -12. {
            degree[i] = degree[i].saturating_add(1);
            degree[j] = degree[j].saturating_add(1);
        }
        let a = dsu_find_u32(&mut parent, edge.i);
        let b = dsu_find_u32(&mut parent, edge.j);
        parent[b as usize] = a;
    }
    let mut covered = vec![true; n];
    for (i, &count) in degree.iter().enumerate() {
        let root = dsu_find_u32(&mut parent, i as u32);
        if count < 2 {
            covered[root as usize] = false;
        }
    }
    for i in 0..n {
        if covered[parent[i] as usize] {
            u[i] = u[i].clamp(matched[i] - 4., matched[i] + 4.);
        }
    }
}

// Endpoints of the stored triangle, shared between dual feasibility
// and leaf elimination. Each loop contributes twice to the degree.
struct Incidence {
    offsets: Vec<usize>,
    ids: Vec<u32>,
}

impl Incidence {
    fn new(n: usize, edges: &[Edge]) -> Self {
        let mut offsets = vec![0usize; n + 1];
        for e in edges {
            let (i, j) = e.endpoints();
            offsets[i + 1] += 1;
            offsets[j + 1] += 1;
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        let mut ids = vec![0; offsets[n]];
        for (k, e) in edges.iter().enumerate() {
            let (i, j) = e.endpoints();
            for v in [i, j] {
                offsets[v + 1] -= 1;
                ids[offsets[v + 1]] = k as u32;
            }
        }
        offsets.copy_within(1..=n, 0);
        offsets[n] = ids.len();
        Self { offsets, ids }
    }
    fn incident<'a>(
        &'a self,
        edges: &'a [Edge],
        i: usize,
    ) -> impl Iterator<Item = (usize, &'a Edge)> {
        self.ids[self.offsets[i]..self.offsets[i + 1]]
            .iter()
            .map(move |&id| {
                let e = &edges[id as usize];
                let j = if i == e.i as usize { e.j } else { e.i };
                (j as usize, e)
            })
    }
}

// Restore the matching inequalities after fitting the logarithms.
// Relative to the matching dual m, every correction must satisfy
// x_i + x_j <= slack_ij, with equality at zero on matched edges.
// Use two labels (+i,-i) per variable, initially x_i and -x_i. The
// arcs -i -> +j and -j -> +i each have length slack_ij. Matched
// edges also supply both reverse arcs of length zero. All lengths are
// nonnegative, so one multi-source Dijkstra pass enforces all the
// difference bounds. The two labels need no longer be opposites.
// Averaging the paired inequalities shows (d[+i]-d[-i])/2 is feasible
// and preserves the matched sums. The same construction bounds each
// exponent when m itself is representable. More extreme inputs still
// go through the clamped row-maximum pass.
fn project(
    graph: &Incidence,
    edges: &mut [Edge],
    matched: &[f64],
    mate: &[u32],
    u: &mut [f64],
    lo: i32,
    hi: i32,
) {
    use super::IndexedMinHeap;
    #[inline]
    fn relax(d: &mut [f64], heap: &mut IndexedMinHeap, src: usize, dst: usize, cost: f64) {
        let v = d[src] + cost;
        if v < d[dst] {
            d[dst] = v;
            heap.push_or_decrease(dst as u32, d);
        }
    }

    let n = u.len();
    let mut d = vec![f64::INFINITY; 2 * n];
    let mut label = vec![u32::MAX; n];
    let mut heap = IndexedMinHeap::new(2 * n);

    // Every matched edge identifies +i with -mate[i]. The assignment
    // is a permutation. Alternating signs around a cycle contracts it
    // to two labels. An odd cycle also identifies these two labels.
    for root in 0..n {
        if label[root] != u32::MAX {
            continue;
        }
        let mut room = [f64::INFINITY; 2];
        let mut i = root;
        let mut k = 2 * root;
        loop {
            let change = u[i] - matched[i];
            label[i] = k as u32;
            d[k] = d[k].min(change);
            d[k ^ 1] = d[k ^ 1].min(-change);
            room[k & 1] = room[k & 1].min(matched[i] - lo as f64);
            room[(k ^ 1) & 1] = room[(k ^ 1) & 1].min(hi as f64 - matched[i]);
            k ^= 1;
            i = mate[i] as usize;
            if i == root {
                break;
            }
        }
        if k & 1 != 0 {
            room = [0.; 2];
        }
        // These two arcs have nonnegative costs. One pass closes both
        // bounds before any outgoing edges are checked.
        for (s, r) in room.into_iter().enumerate() {
            let src = 2 * root + s;
            d[src ^ 1] = d[src ^ 1].min(d[src] + 2. * r.max(0.));
        }
    }

    // Relax each arc once. Only a source whose label decreased can
    // violate a previously checked constraint, so only those sources
    // need heap entries.
    for e in &mut *edges {
        let (i, j) = e.endpoints();
        if mate[i] == e.j || mate[j] == e.i {
            e.weight = 0.;
            continue;
        }
        e.weight = (-e.log - matched[i] - matched[j]).max(0.);
        let a = label[i] as usize;
        let b = label[j] as usize;
        relax(&mut d, &mut heap, a ^ 1, b, e.weight);
        relax(&mut d, &mut heap, b ^ 1, a, e.weight);
    }

    // Traverse a cycle in place, without storing another adjacency list.
    while let Some(k) = heap.pop(&d) {
        let k = k as usize;
        let root = k / 2;
        let mut i = root;
        let mut positive = k % 2 == 0;
        let mut crossing = f64::INFINITY;
        loop {
            let room = if positive {
                matched[i] - lo as f64
            } else {
                hi as f64 - matched[i]
            };
            crossing = crossing.min(2. * room.max(0.));
            if !positive {
                for (j, e) in graph.incident(edges, i) {
                    relax(&mut d, &mut heap, k, label[j] as usize, e.weight);
                }
            }
            positive = !positive;
            i = mate[i] as usize;
            if i == root {
                break;
            }
        }
        if positive != (k % 2 == 0) {
            crossing = 0.;
        }
        relax(&mut d, &mut heap, k, k ^ 1, crossing);
    }
    for i in 0..n {
        let k = label[i] as usize;
        u[i] = matched[i] + 0.5 * (d[k] - d[k ^ 1]);
    }
}

// Peeling a zero-diagonal leaf z forces its sole remaining neighbor p
// to be its partner. Earlier leaves have edges only to earlier partners,
// so every neighbor of a peeled leaf belongs to the partner set. Scale
// all leaves up and all partners down by the same binary shift. This
// preserves every edge incident to a leaf and can only reduce other
// entries. In particular a tiny diagonal at the end of a long path
// cannot become the preferred scalar pivot solely through balancing.
fn protect_leaves(graph: &Incidence, edges: &[Edge], shift: &mut [i32], lo: i32, hi: i32) {
    let n = shift.len();
    let mut degree = graph
        .offsets
        .windows(2)
        .map(|p| p[1] - p[0])
        .collect::<Vec<_>>();
    let mut queue: Vec<_> = (0..n).filter(|&i| degree[i] == 1).collect();
    if queue.is_empty() {
        return;
    }
    let neighbors = |i: usize| graph.incident(edges, i).map(|(j, _)| j);
    let mut side = vec![0_i8; n];

    while let Some(z) = queue.pop() {
        if side[z] != 0 || degree[z] != 1 {
            continue;
        }
        let Some(p) = neighbors(z).find(|&j| side[j] == 0) else {
            continue;
        };
        side[z] = 1;
        side[p] = -1;
        for i in neighbors(p) {
            if side[i] == 0 {
                degree[i] -= 1;
                if degree[i] == 1 {
                    queue.push(i);
                }
            }
        }
    }
    // A clamped exponent only limits shifts on its own component of
    // the leaf-partner graph. A partner-partner edge may shrink freely.
    degree.fill(0);
    for root in 0..n {
        if side[root] != 1 || degree[root] != 0 {
            continue;
        }
        let mut amount = 5;
        degree[root] = 1;
        queue.push(root);
        let mut head = 0;
        while head < queue.len() {
            let i = queue[head];
            head += 1;
            let room = if side[i] == 1 {
                hi - shift[i]
            } else {
                shift[i] - lo
            };
            amount = amount.min(room);
            for j in neighbors(i) {
                if degree[j] == 0 && side[j] == -side[i] {
                    degree[j] = 1;
                    queue.push(j);
                }
            }
        }
        for i in queue.drain(..) {
            shift[i] += i32::from(side[i]) * amount;
        }
    }
}

/// Weighted Curtis-Reid least squares on the stored triangle, with a
/// bounded influence for very small entries during the first four passes.
/// Each incidence row b has a 1 at each end (a single 2 for a diagonal).
/// Solve (B' W B + damping I) du = -B' W (log2|A| + B u) by Jacobi-PCG.
/// The damping bounds each PCG correction even on singular incidence graphs.
fn center(edges: &mut [Edge], u: &mut [f64]) {
    const DAMPING: f64 = 0.05;
    let n = u.len();
    let mut d = vec![0.; n];
    let mut r = vec![0.; n];
    let mut p = vec![0.; n];
    let mut hp = vec![0.; n];
    for sweep in 0..5 {
        d.fill(DAMPING);
        r.fill(0.);
        for edge in &mut *edges {
            let (i, j) = (edge.i as usize, edge.j as usize);
            let gap = edge.log + u[i] + u[j];
            // One-sided Huber loss. Once centered, discard only entries
            // below relative roundoff from the final fit. All coefficients
            // remain in both the final norm measurement and the factors.
            let w = if sweep == 4 {
                if gap < -(BITS as f64) { 0. } else { 1. }
            } else if gap < -2. {
                -2. / gap
            } else {
                1.
            };
            edge.weight = w;
            d[i] += w;
            d[j] += w;
            if i == j {
                d[i] += 2. * w;
            }
            r[i] -= w * gap;
            r[j] -= w * gap;
        }
        let mut rho = 0.;
        for i in 0..n {
            p[i] = r[i] / d[i].max(1.);
            rho += r[i] * p[i];
        }
        for _ in 0..16 {
            if rho <= n as f64 * 1e-12 {
                break;
            }
            let mut curvature = 0.;
            for i in 0..n {
                hp[i] = DAMPING * p[i];
                curvature += hp[i] * p[i];
            }
            for edge in &*edges {
                let (i, j) = (edge.i as usize, edge.j as usize);
                let x = p[i] + p[j];
                let v = edge.weight * x;
                curvature += v * x;
                hp[i] += v;
                hp[j] += v;
            }
            let alpha = rho / curvature;
            let mut next = 0.;
            for i in 0..n {
                u[i] += alpha * p[i];
                r[i] -= alpha * hp[i];
                next += r[i] * r[i] / d[i].max(1.);
            }
            for i in 0..n {
                p[i] = r[i] / d[i].max(1.) + (next / rho) * p[i];
            }
            rho = next;
        }
    }
}

// Polish entirely in exponent space. An unconstrained CG iterate need
// never be exponentiated and cannot overflow a temporary matrix value.
fn polish(
    ptr: &[usize],
    row: &[usize],
    values: &[f64],
    u: &[f64],
    lo: i32,
    hi: i32,
) -> Option<Vec<i32>> {
    if u.iter().any(|v| !v.is_finite()) {
        return None;
    }
    let mut shift = u
        .iter()
        .map(|x| (x.round() as i32).clamp(lo, hi))
        .collect::<Vec<_>>();
    let mut peak = vec![i32::MIN; u.len()];
    for _ in 0..12 {
        peak.fill(i32::MIN);
        for j in 0..u.len() {
            for p in ptr[j]..ptr[j + 1] {
                let i = row[p];
                if values[p] == 0. {
                    continue;
                }
                let e = exponent(values[p]) + shift[i] + shift[j];
                peak[i] = peak[i].max(e);
                peak[j] = peak[j].max(e);
            }
        }
        let mut changed = false;
        for (x, &e) in shift.iter_mut().zip(&peak) {
            let next = (*x - (e + 1).div_euclid(2)).clamp(lo, hi);
            changed |= *x != next;
            *x = next;
        }
        if !changed {
            break;
        }
    }
    Some(shift)
}

/// Called only after the cheap range test. If matching is incomplete
/// or over budget, preserve the normal singular and delayed-pivot path.
fn logarithmic(ptr: &[usize], row: &[usize], values: &[f64], lo: i32, hi: i32) -> Option<Vec<f64>> {
    if ptr.len() - 1 > (u32::MAX as usize) / 2 {
        return None;
    }
    // The full symmetric assignment already visits the stored triangle
    // and computes the exact logarithm of each nonzero magnitude.
    let mut edges = Vec::with_capacity(values.len());
    let assignment = matching_scale::<true>(ptr, row, values, &[], |i, j, log| {
        edges.push(Edge {
            i: i as u32,
            j: j as u32,
            log,
            weight: 0.,
        });
    })?;
    let mut u = assignment.scale;
    let mate = assignment.mate;
    // A matched diagonal already fixes this variable's units. Keep all
    // spokes for polishing and leaf detection. Only the residual graph
    // participates in the least squares.
    let mut core = 0;
    for k in 0..edges.len() {
        let (i, j) = edges[k].endpoints();
        if mate[i] as usize != i && mate[j] as usize != j {
            edges.swap(core, k);
            core += 1;
        }
    }
    let graph = Incidence::new(u.len(), &edges);
    if core > 0 {
        let core = &mut edges[..core];
        let matched = u.clone();
        center(core, &mut u);
        limit_drift(core, &matched, &mut u);
        project(&graph, &mut edges, &matched, &mate, &mut u, lo, hi);
    }
    let mut shift = polish(ptr, row, values, &u, lo, hi)?;
    protect_leaves(&graph, &edges, &mut shift, lo, hi);
    Some(shift.into_iter().map(power_of_two).collect())
}

// The structural analysis includes stored zeros. An active graph can
// have fewer edges, and therefore a greater rank deficit.
fn active_deficiency(ptr: &[usize], row: &[usize], values: &[f64]) -> Option<Vec<u32>> {
    let mut mate = Vec::new();
    if values.contains(&0.) {
        Deficiency::active(ptr, row, |p| values[p] != 0., &mut mate)?;
    } else if !Deficiency::lacks_matching(ptr, row, &mut mate) {
        return None;
    }
    Some(mate)
}

/// A redundant equation should not disable equilibration elsewhere.
/// Remove the unmatched rows of a maximum matching and the same columns,
/// for the scaling calculation only. In the symmetric pattern, reachable
/// rows R are adjacent only to their matched neighbors C. The matched
/// R-to-C edges and their reverses cover the retained part of R and C.
/// The complement has a perfect matching of its own. Removed vertices
/// are independent, so each remaining row norm can be set separately.
pub(crate) fn matched_scale(
    ptr: &[usize],
    row: &[usize],
    values: &[f64],
    deficit: usize,
    (lo, hi): (i32, i32),
    prior: Option<&[f64]>,
) -> Option<Vec<f64>> {
    // Long alternating paths can amplify even moderate ratios. There is
    // no local magnitude cutoff that identifies them all. On unexpected
    // rank loss, search once and retry only for a substantial change of
    // relative units on the retained rows.
    if let Some(old) = prior
        && (0..old.len()).all(|i| {
            let p = ptr[i];
            p < ptr[i + 1] && row[p] == i && exponent(values[p]) + 2 * exponent(old[i]) >= -12
        })
    {
        return None;
    }
    let changed = |next: &[f64], map: &[u32]| {
        let Some(old) = prior else { return true };
        let mut low = i32::MAX;
        let mut high = i32::MIN;
        for (i, &s) in old.iter().enumerate() {
            let k = if map.is_empty() { i as u32 } else { map[i] };
            if k != u32::MAX {
                let e = exponent(next[k as usize]) - exponent(s);
                low = low.min(e);
                high = high.max(e);
            }
        }
        high.saturating_sub(low) >= BITS / 2 - 6
    };
    if deficit == 0
        && let Some(s) = logarithmic(ptr, row, values, lo, hi)
    {
        return changed(&s, &[]).then_some(s);
    }
    let n = ptr.len() - 1;
    let mut mate = active_deficiency(ptr, row, values)?;
    let mut kept = 0;
    for m in &mut mate {
        if *m != u32::MAX {
            *m = kept;
            kept += 1;
        }
    }
    if kept == 0 {
        return None;
    }
    let mut start = Vec::with_capacity(kept as usize + 1);
    let mut index = Vec::new();
    let mut a = Vec::new();
    for j in 0..n {
        if mate[j] == u32::MAX {
            continue;
        }
        start.push(index.len());
        for p in ptr[j]..ptr[j + 1] {
            let i = mate[row[p]];
            if i != u32::MAX && values[p] != 0. {
                index.push(i as usize);
                a.push(values[p]);
            }
        }
    }
    start.push(index.len());
    let core = logarithmic(&start, &index, &a, lo, hi)?;
    if !changed(&core, &mate) {
        return None;
    }
    let mut shift = mate
        .iter()
        .map(|&m| {
            if m == u32::MAX {
                i32::MAX
            } else {
                exponent(core[m as usize])
            }
        })
        .collect::<Vec<_>>();
    for j in 0..n {
        for p in ptr[j]..ptr[j + 1] {
            let i = row[p];
            if values[p] == 0. {
                continue;
            }
            let e = exponent(values[p]);
            if mate[j] == u32::MAX {
                debug_assert_ne!(mate[i], u32::MAX);
                shift[j] = shift[j].min(-e - shift[i]);
            } else if mate[i] == u32::MAX {
                shift[i] = shift[i].min(-e - shift[j]);
            }
        }
    }
    Some(
        shift
            .into_iter()
            .map(|e| {
                if e == i32::MAX {
                    1.
                } else {
                    power_of_two(e.clamp(lo, hi))
                }
            })
            .collect(),
    )
}

// A large alternating tree can cause the shortest-path matcher to
// rescan the same edges many times. A bounded auction gives it better
// initial prices. Positive epsilon passes are hints only. The last pass
// clears all assignments, keeps the prices, and bids with epsilon zero.
// A bid raises the price -u[i] until the chosen edge ties the next best.
// Other columns' reduced costs can only increase at i. If the previous
// owner is displaced we revisit that column even after the budget runs
// out, restoring its feasible potential v[j] without making another bid.
// Thus on return all reduced costs are nonnegative and every retained
// assignment is tight. Ordinary shortest paths finish the matching.
#[allow(clippy::too_many_arguments)]
pub(super) fn auction(
    ptr: &[u32],
    row: &[u32],
    cost: &[f64],
    order: &[u32],
    u: &mut [f64],
    v: &mut [f64],
    row_match: &mut [u32],
    col_match: &mut [u32],
) -> usize {
    const FREE: u32 = u32::MAX;
    let mut pending = Vec::with_capacity(order.len());
    let mut matched = 0;
    for eps in [1., 0.25, 0.0625, 0.] {
        let mut budget = row.len().saturating_mul(if eps == 0. { 2 } else { 4 });
        pending.extend_from_slice(order);
        matched = 0;
        row_match.fill(FREE);
        col_match.fill(FREE);
        while let Some(column) = pending.pop() {
            let j = column as usize;
            let col = ptr[j] as usize..ptr[j + 1] as usize;
            budget = budget.saturating_sub(col.len());
            let mut first = f64::INFINITY;
            let mut second = f64::INFINITY;
            let mut pick = FREE;
            for k in col {
                let i = row[k] as usize;
                let price = cost[k] - u[i];
                if price < first || (price == first && row_match[i] == FREE) {
                    second = first;
                    first = price;
                    pick = row[k];
                } else if price < second {
                    second = price;
                }
            }
            // The full-matching path has no empty rows or columns.
            v[j] = first;
            if budget == 0 {
                continue;
            }
            let i = pick as usize;
            let previous = row_match[i];
            let bid = if second.is_finite() {
                second + eps
            } else {
                first + eps
            };
            if eps == 0. && bid <= first + 1e-12 && previous != FREE {
                continue;
            }
            u[i] -= bid - first;
            v[j] = bid;
            col_match[j] = pick;
            row_match[i] = column;
            if previous == FREE {
                matched += 1;
            } else {
                col_match[previous as usize] = FREE;
                pending.push(previous);
            }
        }
    }
    matched
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coverage_matches_exact_rank_on_changing_four_row_systems() {
        // A maximum partial assignment can be extended to a permutation
        // using zero-weight entries. Check all 24 permutations directly.
        fn rank(a: &[[u8; 4]; 4], used: u8, min: u8) -> u8 {
            let i = used.count_ones() as usize;
            (0..4)
                .filter(|&j| used & (1 << j) == 0)
                .map(|j| u8::from(a[i][j] >= min) + rank(a, used | (1 << j), min))
                .max()
                .unwrap_or(0)
        }

        let ptr = [0, 4, 7, 9, 10];
        let row = [0, 1, 2, 3, 1, 2, 3, 2, 3, 3];
        let mut c = Coverage::default();
        for code in 0..3_usize.pow(10) {
            let mut k = code;
            let mut a = [[0u8; 4]; 4];
            let mut values = [0.; 10];
            for j in 0..4 {
                for p in ptr[j]..ptr[j + 1] {
                    let i = row[p];
                    a[j][i] = (k % 3) as u8;
                    a[i][j] = a[j][i];
                    values[p] = [0., power_of_two(-16), 1.][k % 3];
                    k /= 3;
                }
            }
            // Keep the witness across calls. Its old edge slots may have
            // become weak or zero while an alternative matching appeared.
            let expected = rank(&a, 0, 2) < rank(&a, 0, 1);
            assert_eq!(
                missing_scaled(&ptr, &row, &values, &[1.; 4], 1., &mut c),
                expected,
                "{code}"
            );
        }
    }

    #[test]
    fn matching_repair_can_span_the_entire_constraint_block() {
        // Greedy assignment puts constraint i on diagonal i until the
        // last row. To cover it, shift every earlier partner by one.
        let m = 20_000;
        let mut ptr = vec![0];
        let mut row = Vec::new();
        for j in 0..m {
            row.push(j);
            if j > 0 {
                row.push(m + j - 1);
            }
            if j + 1 < m {
                row.push(m + j);
            }
            if j == 0 {
                row.push(2 * m - 1);
            }
            ptr.push(row.len());
        }
        ptr.resize(2 * m + 1, row.len());
        let mut c = Coverage::default();
        let mut values = vec![1.; row.len()];
        let scale = vec![1.; 2 * m];
        assert!(!missing_scaled(&ptr, &row, &values, &scale, 1., &mut c));
        // Weakening the only edge incident to the last row destroys
        // coverage. An explicit zero then reduces the active rank too.
        values[2] = power_of_two(-20);
        assert!(missing_scaled(&ptr, &row, &values, &scale, 1., &mut c));
        values[2] = 0.;
        assert!(!missing_scaled(&ptr, &row, &values, &scale, 1., &mut c));
    }

    #[test]
    fn signed_projection_matches_uncontracted_shortest_paths() {
        // Use exact dyadic lengths to check the actual projected labels.
        // Include self matches, pairs, odd cycles, even cycles, and paths
        // through a mix of cycles. Some exponents exceed the box bounds.
        for n in 1..=15 {
            for case in 0..2 * n {
                let mut mate = (0..n).map(|i| ((i + case) % n) as u32).collect::<Vec<_>>();
                if case >= n {
                    for i in 0..n {
                        mate.swap(i, (13 * i * i + case) % n);
                    }
                }
                let m = (0..n)
                    .map(|i| ((i * 3 + case) % 17) as f64 - 7.)
                    .collect::<Vec<_>>();
                let mut u = (0..n)
                    .map(|i| ((i * 7 + case) % 23) as f64 - 10.)
                    .collect::<Vec<_>>();
                let mut d = Vec::new();
                let mut arcs = Vec::new();
                let mut edges = Vec::new();
                for i in 0..n {
                    d.extend([u[i] - m[i], m[i] - u[i]]);
                    arcs.push((2 * i, 2 * i + 1, 2. * (m[i] + 5.).max(0.)));
                    arcs.push((2 * i + 1, 2 * i, 2. * (4. - m[i]).max(0.)));
                    for j in 0..=i {
                        let matched = mate[i] as usize == j || mate[j] as usize == i;
                        let code = (i * 13 + j * 7 + case) % 29;
                        if !matched && code > 9 {
                            continue;
                        }
                        let cost = if matched { 0. } else { code as f64 * 0.25 };
                        edges.push(Edge {
                            i: i as u32,
                            j: j as u32,
                            log: -m[i] - m[j] - cost,
                            weight: 0.,
                        });
                        arcs.extend([(2 * i + 1, 2 * j, cost), (2 * j + 1, 2 * i, cost)]);
                        if matched {
                            arcs.extend([(2 * i, 2 * j + 1, 0.), (2 * j, 2 * i + 1, 0.)]);
                        }
                    }
                }
                // Bellman-Ford on all 2n vertices, without contraction.
                for _ in 1..2 * n {
                    for &(i, j, c) in &arcs {
                        d[j] = d[j].min(d[i] + c);
                    }
                }
                let graph = Incidence::new(n, &edges);
                project(&graph, &mut edges, &m, &mate, &mut u, -5, 4);
                for i in 0..n {
                    assert_eq!(
                        u[i],
                        m[i] + 0.5 * (d[2 * i] - d[2 * i + 1]),
                        "{n} {case} {i}"
                    );
                }
            }
        }
    }

    #[test]
    fn strong_diagonal_outlier_does_not_tighten_a_uniform_weak_block() {
        let opts = crate::SolverOptions::default();
        let ptr = [0, 2, 4, 6, 7];
        let row = [0, 1, 1, 2, 2, 3, 3];
        let value = [0., 1., 1e-6, 1., 1e-6, 1. / 128., 1. / 16384.];
        let threshold = |s: [f64; 4]| pivot_threshold(&opts, &s, &ptr, &row, |p| value[p]);
        assert_eq!(threshold([1., 1., 1., 128.]), opts.pivot_threshold);
        assert_eq!(threshold([1., 0.5, 1., 128.]), 0.2);
        assert_eq!(threshold([1., 1., 1., 4096.]), 0.2);
    }

    #[test]
    fn bounded_auction_keeps_a_feasible_dual_and_tight_partial_matching() {
        const FREE: u32 = u32::MAX;
        for n in [3_usize, 9, 37, 120] {
            for kind in 0..5 {
                let mut ptr = vec![0];
                let mut row = Vec::new();
                let mut cost = Vec::new();
                for j in 0..n {
                    for i in 0..n {
                        let key = (3 * i + 5 * j + 13 * i * j + kind * 37) % 113;
                        let present = match kind {
                            0 => i == 0 || j == 0, // A deficient star never finishes.
                            1 => i == j || i == 0,
                            _ => i == j || key % 5 == 1,
                        };
                        if present {
                            row.push(i as u32);
                            cost.push(if kind == 2 { 0. } else { (key as f64) * 3.125 });
                        }
                    }
                    ptr.push(row.len() as u32);
                }
                let mut u = vec![0.; n];
                let mut v = vec![0.; n];
                let order = (0..n as u32).rev().collect::<Vec<_>>();
                let mut left = vec![FREE; n];
                let mut right = vec![FREE; n];
                let count = auction(
                    &ptr, &row, &cost, &order, &mut u, &mut v, &mut left, &mut right,
                );
                assert_eq!(count, left.iter().filter(|&&m| m != FREE).count());
                assert_eq!(count, right.iter().filter(|&&m| m != FREE).count());
                if kind == 0 {
                    assert!(count <= 2);
                }
                for j in 0..n {
                    let mut tight = false;
                    for p in ptr[j] as usize..ptr[j + 1] as usize {
                        let i = row[p] as usize;
                        let gap = cost[p] - u[i] - v[j];
                        assert!(gap >= -1e-12);
                        if right[j] == row[p] {
                            assert_eq!(left[i], j as u32);
                            assert!(gap.abs() <= 1e-12);
                            tight = true;
                        }
                    }
                    assert_eq!(tight, right[j] != FREE);
                }
            }
        }
    }
}
