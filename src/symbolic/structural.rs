//! Structural rank and alternating paths shared with the scaling algorithm.
//!
//! The bipartite graph has one vertex per row on the left and one per
//! column on the right, even for symmetric matrices. Edges include loops
//! and explicitly stored zeros so a certificate survives value refactors.

const FREE: u32 = u32::MAX;

/// Extend a partial matching by shortest augmenting paths (Hopcroft-Karp).
/// Return the number of additions and the left vertices reachable from the
/// final unmatched roots. The latter are the deficient Dulmage-Mendelsohn
/// set. The stack is explicit because a path can span the entire matrix.
pub(crate) fn augment(
    ptr: &[usize],
    edges: &[u32],
    order: impl Iterator<Item = u32> + Clone,
    left: &mut [u32],
    right: &mut [u32],
) -> (usize, Vec<u32>) {
    let n = left.len();
    let mut dist = vec![FREE; n];
    let mut next = vec![0usize; n];
    let mut queue = Vec::with_capacity(n.min(4096));
    let mut path = Vec::with_capacity(64);
    let mut added = 0;
    loop {
        queue.clear();
        for j in order.clone() {
            if left[j as usize] == FREE {
                dist[j as usize] = 0;
                queue.push(j);
            }
        }
        let roots = queue.len();
        let mut head = 0;
        let mut shortest = FREE;
        while head < queue.len() {
            let j = queue[head] as usize;
            head += 1;
            let layer = dist[j];
            if layer >= shortest {
                break;
            }
            next[j] = ptr[j];
            for &i in &edges[ptr[j]..ptr[j + 1]] {
                let k = right[i as usize];
                if k == FREE {
                    shortest = layer + 1;
                } else if dist[k as usize] == FREE {
                    dist[k as usize] = layer + 1;
                    queue.push(k);
                }
            }
        }
        if shortest == FREE {
            return (added, queue);
        }

        for &root in &queue[..roots] {
            path.clear();
            path.push(root);
            'search: while let Some(&j) = path.last() {
                let j = j as usize;
                while next[j] < ptr[j + 1] {
                    let i = edges[next[j]];
                    next[j] += 1;
                    let k = right[i as usize];
                    if k == FREE {
                        // Each preceding edge on this path is already
                        // recorded by the old mate of its successor.
                        let mut free = i;
                        for &v in path.iter().rev() {
                            right[free as usize] = v;
                            free = std::mem::replace(&mut left[v as usize], free);
                            dist[v as usize] = FREE;
                        }
                        debug_assert_eq!(free, FREE);
                        added += 1;
                        break 'search;
                    }
                    if dist[j] + 1 < shortest && dist[k as usize] == dist[j] + 1 {
                        path.push(k);
                        continue 'search;
                    }
                }
                dist[j] = FREE;
                path.pop();
            }
        }
        for &j in &queue {
            dist[j as usize] = FREE;
        }
    }
}

/// A Hall-deficient set R and its entire neighborhood C in original
/// coordinates. Symmetry implies R and C are disjoint. In the ordering
/// R, C, rest, only the R x C block B of the first block row can be nonzero.
/// Thus dim ker(A) >= |R| - |C|, regardless of the stored values.
#[derive(Clone, Debug)]
pub(crate) struct Deficiency {
    rows: Vec<u32>,
    neighbors: Vec<u32>,
}

impl Deficiency {
    /// A matching order can cover every row in the first pass, whereas
    /// a fill-reducing permutation can disrupt almost all the pairs in
    /// a stencil. Use the larger greedy matching to seed a single exact
    /// search. The certificate always names the original rows.
    pub(crate) fn analyze(
        source: (&[usize], &[usize]),
        perm: &[usize],
        ptr: &[usize],
        rows: &[usize],
    ) -> Option<Self> {
        let mut left = Vec::new();
        let k = Self::greedy(ptr, rows, &mut left);
        if k == perm.len() {
            return None;
        }
        // If every unmatched vertex is isolated, no alternating path
        // can start. Check both halves of the stored triangle before
        // accepting this certificate, even when every free column is empty.
        if (0..perm.len()).all(|j| left[j] != FREE || ptr[j] == ptr[j + 1])
            && rows.iter().all(|&i| left[i] != FREE)
        {
            return Some(Self {
                rows: (0..perm.len())
                    .filter(|&j| left[j] == FREE)
                    .map(|j| perm[j] as u32)
                    .collect(),
                neighbors: Vec::new(),
            });
        }
        let (original_ptr, original_rows) = source;
        let mut original = Vec::new();
        let m = Self::greedy(original_ptr, original_rows, &mut original);
        if m > k {
            drop(left);
            let reachable = Self::finish(original_ptr, original_rows, &mut original, m)?;
            return Some(Self::from_reachable(reachable, &original));
        }
        drop(original);
        let reachable = Self::finish(ptr, rows, &mut left, k)?;
        let mut bound = Self::from_reachable(reachable, &left);
        for j in bound.rows.iter_mut().chain(&mut bound.neighbors) {
            *j = perm[*j as usize] as u32;
        }
        Some(bound)
    }

    /// Build the same certificate in original coordinates after dropping
    /// entries which are zero for this particular factorization. The
    /// caller may retain the assignment but must recheck it on refactor.
    pub(crate) fn active(
        ptr: &[usize],
        rows: &[usize],
        present: impl Fn(usize) -> bool,
        left: &mut Vec<u32>,
    ) -> Option<Self> {
        left.clear();
        let n = ptr.len() - 1;
        if (0..n).all(|j| ptr[j] < ptr[j + 1] && rows[ptr[j]] == j && present(ptr[j])) {
            return None;
        }
        let mut active = Vec::with_capacity(n + 1);
        let mut edges = Vec::with_capacity(rows.len());
        for j in 0..n {
            active.push(edges.len());
            for p in ptr[j]..ptr[j + 1] {
                if present(p) {
                    edges.push(rows[p]);
                }
            }
        }
        active.push(edges.len());
        let reachable = Self::unmatched(&active, &edges, left)?;
        Some(Self::from_reachable(reachable, left))
    }

    fn from_reachable(rows: Vec<u32>, left: &[u32]) -> Self {
        // Every neighbor of a reachable vertex is matched to another
        // reachable vertex, or there would still be an augmenting path.
        let neighbors = rows
            .iter()
            .map(|&j| left[j as usize])
            .filter(|&i| i != FREE)
            .collect();
        Self { rows, neighbors }
    }

    /// On a numerically filtered graph, retain a matching for reuse
    /// on the next refactor. A full diagonal needs no explicit storage.
    pub(crate) fn lacks_matching(ptr: &[usize], rows: &[usize], left: &mut Vec<u32>) -> bool {
        Self::unmatched(ptr, rows, left).is_some()
    }

    fn unmatched(ptr: &[usize], rows: &[usize], left: &mut Vec<u32>) -> Option<Vec<u32>> {
        let matched = Self::greedy(ptr, rows, left);
        Self::finish(ptr, rows, left, matched)
    }

    fn greedy(ptr: &[usize], rows: &[usize], left: &mut Vec<u32>) -> usize {
        left.clear();
        let n = ptr.len() - 1;
        // A stored diagonal is already a matching. This is the entire
        // cost on matrices with a full diagonal, including most IPM steps.
        if (0..n).all(|j| ptr[j] < ptr[j + 1] && rows[ptr[j]] == j) || n >= FREE as usize {
            return n;
        }
        // Try disjoint 2x2 edges to cover missing diagonals directly in
        // the lower triangle before allocating a full bipartite graph.
        let has_diagonal = |j: usize| ptr[j] < ptr[j + 1] && rows[ptr[j]] == j;
        left.resize(n, FREE);
        let mut matched = 0;
        for j in 0..n {
            if left[j] != FREE {
                continue;
            }
            let diagonal = has_diagonal(j);
            let mut mate = None;
            for &i in &rows[ptr[j] + usize::from(diagonal)..ptr[j + 1]] {
                if left[i] == FREE {
                    if !has_diagonal(i) {
                        mate = Some(i);
                        break;
                    }
                    if !diagonal && mate.is_none() {
                        mate = Some(i);
                    }
                }
            }
            if let Some(i) = mate {
                left[j] = i as u32;
                left[i] = j as u32;
                matched += 2;
            } else if diagonal {
                left[j] = j as u32;
                matched += 1;
            }
        }
        matched
    }

    fn finish(
        ptr: &[usize],
        rows: &[usize],
        left: &mut [u32],
        mut matched: usize,
    ) -> Option<Vec<u32>> {
        let n = ptr.len() - 1;
        if matched == n {
            return None;
        }
        let mut offsets = vec![0usize; n + 1];
        for j in 0..n {
            offsets[j + 1] += ptr[j + 1] - ptr[j];
            for &i in &rows[ptr[j]..ptr[j + 1]] {
                if i != j {
                    offsets[i + 1] += 1;
                }
            }
        }
        for j in 0..n {
            offsets[j + 1] += offsets[j];
        }
        let mut edges = vec![0u32; offsets[n]];
        // Fill columns backwards. The endpoints become the new starting
        // offsets, avoiding an extra array of cursors.
        for j in (0..n).rev() {
            for &i in rows[ptr[j]..ptr[j + 1]].iter().rev() {
                offsets[j + 1] -= 1;
                edges[offsets[j + 1]] = i as u32;
                if i != j {
                    offsets[i + 1] -= 1;
                    edges[offsets[i + 1]] = j as u32;
                }
            }
        }
        offsets.copy_within(1..=n, 0);
        offsets[n] = edges.len();

        let mut right = left.to_vec();
        for j in 0..n {
            if left[j] != FREE {
                continue;
            }
            for &i in &edges[offsets[j]..offsets[j + 1]] {
                if right[i as usize] == FREE {
                    right[i as usize] = j as u32;
                    left[j] = i;
                    matched += 1;
                    break;
                }
            }
        }
        if matched == n {
            return None;
        }
        let (_, reachable) = augment(&offsets, &edges, 0..n as u32, left, &mut right);
        if reachable.is_empty() {
            return None;
        }
        Some(reachable)
    }

    pub(crate) fn nullity_bound(&self) -> usize {
        self.rows.len() - self.neighbors.len()
    }

    pub(crate) fn has_couplings(&self) -> bool {
        !self.neighbors.is_empty()
    }

    /// Deleting C leaves zero rows R and a principal submatrix W. Restoring
    /// |C| rows and columns raises rank by at most 2|C|. Equal rows in W
    /// therefore prove an extra null vector beyond |R|-|C|. Look for the
    /// common two-entry case, using the current values, including signs.
    /// This only schedules a scale search early. It never sets a pivot.
    pub(crate) fn has_duplicate_pair(&self, a: &crate::SymCscMatrix) -> bool {
        const EXCLUDED: u8 = u8::MAX;
        let mut degree = vec![0_u8; a.n];
        for &j in self.rows.iter().chain(&self.neighbors) {
            degree[j as usize] = EXCLUDED;
        }
        let mut columns = vec![[0_u32; 2]; a.n];
        let mut add = |degree: &mut [u8], i: usize, j: usize| {
            let k = degree[i] as usize;
            if k < 2 {
                columns[i][k] = j as u32;
            }
            degree[i] = (k + 1).min(3) as u8;
        };
        // Lower CSC visits both halves of every row in increasing order.
        for j in 0..a.n {
            if degree[j] == EXCLUDED {
                continue;
            }
            for p in a.col_ptr[j]..a.col_ptr[j + 1] {
                let i = a.row_idx[p];
                if degree[i] != EXCLUDED && a.values[p] != 0. {
                    add(&mut degree, j, i);
                    if i != j {
                        add(&mut degree, i, j);
                    }
                }
            }
        }

        let mut seen = std::collections::HashSet::new();
        for (i, pair) in columns.into_iter().enumerate() {
            if degree[i] != 2 {
                continue;
            }
            let values = pair.map(|j| {
                let j = j as usize;
                let c = i.min(j);
                let p = a.col_ptr[c];
                let k = a.row_idx[p..a.col_ptr[c + 1]]
                    .binary_search(&i.max(j))
                    .unwrap();
                a.values[p + k].to_bits()
            });
            if !seen.insert((pair, values)) {
                return true;
            }
        }
        false
    }

    /// Temporary power-of-two weights in permuted order. All edges from
    /// the deficient rows to their neighbors keep exactly the same weight.
    pub(crate) fn pivot_weights(&self, sym: &crate::SymbolicAnalysis, weight: f64) -> Vec<f64> {
        let mut t = vec![1.0; sym.n];
        for &j in &self.rows {
            t[sym.inv_perm[j as usize]] = weight;
        }
        for &j in &self.neighbors {
            t[sym.inv_perm[j as usize]] = 1.0 / weight;
        }
        t
    }

    /// Split the Hall certificate across the assembly forest. Numerical
    /// cancellations in one tree cannot pay for missing zeros in another.
    pub(crate) fn components(&self, sym: &crate::SymbolicAnalysis) -> ComponentRank {
        let mut tree = vec![0_u32; sym.num_supernodes()];
        let mut roots = 0;
        for (s, &parent) in sym.sn_parent.iter().enumerate().rev() {
            if parent < 0 {
                tree[s] = roots;
                roots += 1;
            } else {
                tree[s] = tree[parent as usize];
            }
        }
        let owner = |j: u32| {
            let p = sym.inv_perm[j as usize];
            let sn = sym.sn_ptr.partition_point(|&v| v <= p) - 1;
            tree[sn] as usize
        };
        let mut required = vec![0_u32; roots as usize];
        let mut coupled = vec![false; roots as usize];
        for &j in &self.rows {
            required[owner(j)] += 1;
        }
        for &j in &self.neighbors {
            let t = owner(j);
            required[t] -= 1;
            coupled[t] = true;
        }
        debug_assert_eq!(required.iter().sum::<u32>() as usize, self.nullity_bound());
        ComponentRank {
            tree,
            required,
            coupled,
            observed: vec![0; roots as usize],
        }
    }
}

/// Counts are reduced serially after parallel factorization. Each
/// regularized diagonal can increase the rank by at most one.
pub(crate) struct ComponentRank {
    tree: Vec<u32>,
    required: Vec<u32>,
    coupled: Vec<bool>,
    observed: Vec<u32>,
}

impl ComponentRank {
    pub(crate) fn coupled(&self, sn: usize) -> bool {
        self.coupled[self.tree[sn] as usize]
    }

    pub(crate) fn reset(&mut self) {
        self.observed.fill(0);
    }

    pub(crate) fn record(&mut self, sn: usize, count: usize) {
        let slot = &mut self.observed[self.tree[sn] as usize];
        *slot = slot.saturating_add(count as u32);
    }

    pub(crate) fn check(&self) -> Result<(), crate::SolverError> {
        for (&seen, &bound) in self.observed.iter().zip(&self.required) {
            if seen < bound {
                return Err(crate::SolverError::NumericFailure(format!(
                    "a component has {seen} zero or regularized pivots, structural nullity is at least {bound}"
                )));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_rank(pattern: &[u32], available: u32) -> usize {
        let Some((&col, rest)) = pattern.split_first() else {
            return 0;
        };
        let mut rank = brute_rank(rest, available);
        let mut choices = col & available;
        while choices != 0 {
            let bit = choices & choices.wrapping_neg();
            rank = rank.max(1 + brute_rank(rest, available ^ bit));
            choices ^= bit;
        }
        rank
    }

    #[test]
    fn duplicate_rows_in_the_remaining_block_use_current_values() {
        // Rows 0 and 1 see only 2. In the rest, rows 3 and 5 both see
        // 4 and 6, even though only 3 has an entry in column 2.
        let mut a = crate::SymCscMatrix::from_triplets(
            7,
            &[2, 2, 3, 4, 5, 6, 6, 5, 6],
            &[0, 1, 2, 3, 4, 3, 5, 5, 6],
            &[1., 2., 3., 1., 1., -2., -2., 0., 4.],
        )
        .unwrap();
        let d = Deficiency {
            rows: vec![0, 1],
            neighbors: vec![2],
        };
        assert_eq!(d.nullity_bound(), 1);
        assert!(d.has_duplicate_pair(&a));
        a.values[5] = -1.;
        assert!(!d.has_duplicate_pair(&a));
        a.values[5] = 1.;
        a.values[6] = 1.;
        assert!(!d.has_duplicate_pair(&a));
        a.values[6] = -0.;
        assert!(d.has_duplicate_pair(&a));
    }

    #[test]
    fn every_symmetric_pattern_up_to_order_five() {
        for n in 0..=5 {
            for mut mask in 0u32..1 << (n * (n + 1) / 2) {
                let mut pattern = vec![0u32; n];
                let mut ptr = vec![0];
                let mut rows = Vec::new();
                for j in 0..n {
                    for i in j..n {
                        if mask & 1 != 0 {
                            rows.push(i);
                            pattern[i] |= 1 << j;
                            pattern[j] |= 1 << i;
                        }
                        mask >>= 1;
                    }
                    ptr.push(rows.len());
                }
                let rank = brute_rank(&pattern, (1 << n) - 1);
                let perm: Vec<_> = (0..n).rev().collect();
                let mut rev_ptr = vec![0];
                let mut rev_rows = Vec::new();
                for j in 0..n {
                    rev_rows.extend((j..n).filter(|&i| pattern[perm[j]] & (1 << perm[i]) != 0));
                    rev_ptr.push(rev_rows.len());
                }
                let Some(d) = Deficiency::analyze((&ptr, &rows), &perm, &rev_ptr, &rev_rows) else {
                    assert_eq!(rank, n);
                    continue;
                };
                assert_eq!(d.nullity_bound(), n - rank);
                let mask = |s: &[u32]| s.iter().fold(0u32, |b, i| b | (1 << i));
                let r = mask(&d.rows);
                let c = mask(&d.neighbors);
                assert_eq!(r & c, 0);
                assert_eq!(d.rows.iter().fold(0, |b, &i| b | pattern[i as usize]), c);
            }
        }
    }

    #[test]
    fn augmenting_path_can_span_the_entire_graph() {
        let n = 100_000u32;
        let mut ptr = vec![0];
        let mut edges = Vec::new();
        let mut left = vec![FREE; n as usize];
        let mut right = left.clone();
        for j in 0..n {
            if j != 0 {
                edges.push(j - 1);
                left[j as usize] = j - 1;
                right[(j - 1) as usize] = j;
            }
            edges.push(j);
            ptr.push(edges.len());
        }
        let (added, reachable) = augment(&ptr, &edges, 0..n, &mut left, &mut right);
        assert_eq!(added, 1);
        assert!(reachable.is_empty());
        assert_eq!(left, right);
        assert!(left.into_iter().eq(0..n));
    }
}
