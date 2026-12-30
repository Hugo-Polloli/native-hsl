//! Refine a small, well-separated contribution to the inverse.
//!
//! For columns C, let W = M^-1[:, C] and F = complement(C). The block
//! inverse identity gives
//!
//!   M^-1 = W (W[C, :])^-1 W^T + embed((M[F, F])^-1).
//!
//! Take M to be the matrix represented by the factors. Deflating one
//! column at a time gives a signed outer product expansion of the first
//! term. Rebuild just that term with residual-corrected columns V and
//! their Gram matrix V^T A V. The difference vanishes in exact arithmetic.
//! This is an accuracy heuristic. Keep the unmodified recurrence if the
//! complement is still sensitive or independent columns disagree.

use crate::kernel::pair::difference;
use crate::numeric::addition_error;
use crate::numeric::solve::{SolveWorkspace, compute_residual_dd, solve_in_place_ws};
use crate::{NumericFactor, SymCscMatrix, SymbolicAnalysis};

const MAX_RANK: usize = 8;
const SCRATCH_LIMIT: usize = 128 << 20;
// |Aii Zii| measures sensitivity to a relative diagonal perturbation.
// Only attempt this for isolated modes losing about 30 or more bits.
// The complement must be below 2^16 and the anchors well clear of the
// rank-loss test. Never divide by a zero or nearly cancelled energy.
const TRIGGER: f64 = (1_u64 << 30) as f64;
const CEILING: f64 = (1_u64 << 45) as f64;
const REMAINDER: f64 = (1_u64 << 16) as f64;

struct Mode {
    anchor: usize,
    sign: f64,
    raw: Vec<f64>,
    corrected: Vec<f64>,
}

impl Mode {
    fn delta(&self, i: usize, j: usize) -> f64 {
        self.sign
            * difference(
                self.corrected[i],
                self.corrected[j],
                self.raw[i],
                self.raw[j],
            )
    }
}

pub(super) struct Correction {
    modes: Vec<Mode>,
    magnitude: Vec<f64>,
    leakage: Vec<f64>,
}

fn zeros(n: usize) -> Option<Vec<f64>> {
    let mut v = Vec::new();
    super::resized(&mut v, n).ok()?;
    Some(v)
}

fn weight(a: &SymCscMatrix, j: usize) -> f64 {
    let p = a.col_ptr[j];
    if p < a.col_ptr[j + 1] && a.row_idx[p] == j {
        a.values[p].abs()
    } else {
        0.
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    let (mut hi, mut lo) = (0., 0.);
    for (&a, &b) in x.iter().zip(y) {
        let p = a * b;
        let s = hi + p;
        lo += a.mul_add(b, -p) + addition_error(hi, p, s);
        hi = s;
    }
    hi + lo
}

struct Workspace<'a> {
    a: &'a SymCscMatrix,
    factor: &'a NumericFactor,
    sym: &'a SymbolicAnalysis,
    roots: Vec<f64>,
    solve: SolveWorkspace,
    rhs: Vec<f64>,
    hi: Vec<f64>,
    lo: Vec<f64>,
    tail: Vec<f64>,
    product_tail: Vec<f64>,
}

impl Workspace<'_> {
    fn column(&mut self, q: usize, x: &mut [f64]) {
        x.fill(0.);
        x[q] = 1.;
        solve_in_place_ws(self.factor, self.sym, x, &mut self.solve);
    }

    // A small relative forward error on a huge column can still
    // change an O(1) coupling. Keep the iterate in two parts and
    // require a small absolute residual for the equilibrated unit RHS.
    fn certify(&mut self, q: usize, x: &mut [f64]) -> Option<()> {
        self.tail.fill(0.);
        for pass in 0..=8 {
            self.rhs[q] = 1.;
            compute_residual_dd(self.a, x, &self.rhs, &mut self.hi, &mut self.lo);
            self.rhs[q] = 0.;
            if pass != 0 {
                self.a.spmv(&self.tail, &mut self.product_tail);
            }
            let mut norm = 0_f64;
            for i in 0..x.len() {
                let r = if pass == 0 {
                    self.hi[i]
                } else {
                    (self.hi[i] - self.product_tail[i]) + self.lo[i]
                };
                self.hi[i] = r;
                let scaled = r.abs() * self.roots[q] / self.roots[i];
                if !scaled.is_finite() || (r != 0. && scaled == 0.) {
                    return None;
                }
                norm = norm.max(scaled);
            }
            if norm <= 128. * f64::EPSILON {
                return Some(());
            }
            if pass == 8 {
                break;
            }
            solve_in_place_ws(self.factor, self.sym, &mut self.hi, &mut self.solve);
            for (i, v) in x.iter_mut().enumerate() {
                let s = *v + self.hi[i];
                let t = self.tail[i] + addition_error(*v, self.hi[i], s);
                *v = s + t;
                self.tail[i] = addition_error(s, t, *v);
            }
        }
        None
    }

    // Product in original, unscaled coordinates. For the columns of
    // interest even one ordinary SpMV can erase the entire signal.
    fn product(&mut self, x: &[f64]) {
        compute_residual_dd(self.a, x, &self.rhs, &mut self.hi, &mut self.lo);
        for v in &mut self.hi {
            *v = -*v;
        }
    }

    fn rebuild(&mut self, mode: &mut Mode, previous: &[Mode]) -> Option<()> {
        let v = &mut mode.corrected;
        self.certify(mode.anchor, v)?;
        // Reorthogonalize once when the basis has multiple columns.
        for _ in 0..if previous.is_empty() { 0 } else { 2 } {
            self.product(v);
            for m in previous {
                let t = -m.sign * dot(&self.hi, &m.corrected);
                for (x, &y) in v.iter_mut().zip(&m.corrected) {
                    *x = t.mul_add(y, *x);
                }
            }
        }
        self.product(v);
        let energy = dot(v, &self.hi);
        let pivot = mode.raw[mode.anchor];
        let ratio = mode.sign * energy / (pivot * pivot);
        if !(0.875..=1.125).contains(&ratio) {
            return None;
        }
        let norm = energy.abs().sqrt().recip();
        for x in &mut *v {
            *x *= norm;
        }
        // Even a sum of MAX_RANK differences of two such products
        // cannot overflow on addition to any finite selected entry.
        if v.iter()
            .chain(&mode.raw)
            .any(|x| !x.is_finite() || x.abs() > 1e144)
        {
            return None;
        }
        Some(())
    }
}

impl Correction {
    // Even when two endpoint diagonals have high leverage, two large
    // contributions to the inverse can cancel on an edge.
    fn envelope(&self, i: usize, j: usize) -> f64 {
        // Bound amplification with both row norms. Summing only
        // |u_ik u_jk| misses contamination between disjoint components
        // when an earlier direction leaks into a deflated column.
        let mi = self.magnitude[i];
        let mj = self.magnitude[j];
        mi * mj + self.leakage[i] * mj + mi * self.leakage[j]
    }

    pub(super) fn delta(&self, i: usize, j: usize) -> f64 {
        // Test the difference, not the size of the starting entry. An
        // accurately resolved update can restore a nonzero coupling that
        // rounded to zero when forming the original Schur complement.
        let change: f64 = self.modes.iter().map(|m| m.delta(i, j)).sum();
        if change.abs() <= 128. * f64::EPSILON * self.envelope(i, j) {
            0.
        } else {
            change
        }
    }

    pub(super) fn build(
        factor: &NumericFactor,
        sym: &SymbolicAnalysis,
        a: &SymCscMatrix,
        steps: usize,
        diag: impl Fn(usize) -> f64,
    ) -> Option<Self> {
        let n = a.n;
        let inertia = factor.stats.inertia;
        // Two vectors per mode, the solve buffer, the residual and
        // validation scratch. No allocation along the common path.
        if steps == 0
            || inertia.positive.min(inertia.negative) > MAX_RANK
            || n > SCRATCH_LIMIT / ((2 * MAX_RANK + 13) * size_of::<f64>())
        {
            return None;
        }
        let (mut q, mut score) = (0, 0.);
        for i in 0..n {
            let w = weight(a, i);
            // Diagonal leverage cannot see a zero-diagonal dual block.
            // Retain the plain recurrence on such systems.
            if w == 0. {
                return None;
            }
            let s = w * diag(i).abs();
            if s > score {
                (q, score) = (i, s);
            }
        }
        if !(TRIGGER..CEILING).contains(&score) {
            return None;
        }
        // Use the diagonal of the original matrix even when factor
        // scaling is off. Test for tiny regularized dual diagonals in
        // these same units, invariant under diagonal congruence.
        let mut roots = zeros(n)?;
        for (i, d) in roots.iter_mut().enumerate() {
            *d = weight(a, i).sqrt();
        }
        for (j, &d) in roots.iter().enumerate() {
            for p in a.col_ptr[j] + 1..a.col_ptr[j + 1] {
                let t = roots[a.row_idx[p]];
                if a.values[p].abs() / t.max(d) / t.min(d) > 1024. {
                    return None;
                }
            }
        }
        let mut solve = SolveWorkspace::new();
        solve.try_reserve_solve(factor, 1, false).ok()?;
        let mut ws = Workspace {
            a,
            factor,
            sym,
            roots,
            solve,
            rhs: zeros(n)?,
            hi: zeros(n)?,
            lo: zeros(n)?,
            tail: zeros(n)?,
            product_tail: zeros(n)?,
        };
        let mut modes: Vec<Mode> = Vec::new();
        super::reserve(&mut modes, MAX_RANK).ok()?;
        let mut remaining = zeros(n)?;
        for (i, d) in remaining.iter_mut().enumerate() {
            *d = diag(i);
        }
        // First establish the rank and separation using only ordinary
        // solves. Avoid spending any extended precision work on a
        // large cluster or on disagreeing estimates of a pivot.
        let growth_limit = score * 16.;
        while score >= REMAINDER {
            if modes.len() == MAX_RANK || score >= CEILING || score > growth_limit {
                return None;
            }
            let mut raw = zeros(n)?;
            ws.column(q, &mut raw);
            let mut corrected = zeros(n)?;
            corrected.copy_from_slice(&raw);
            for mode in &modes {
                let t = -mode.sign * mode.raw[q];
                for (x, &y) in raw.iter_mut().zip(&mode.raw) {
                    *x = t.mul_add(y, *x);
                }
            }
            let pivot = raw[q];
            if !(0.999..=1.001).contains(&(pivot / remaining[q])) {
                return None;
            }
            let sign = pivot.signum();
            let norm = pivot.abs().sqrt().recip();
            let local_limit = score * 16.;
            let mut next = 0;
            score = 0.;
            for (i, v) in raw.iter_mut().enumerate() {
                *v *= norm;
                remaining[i] = (-sign * *v).mul_add(*v, remaining[i]);
                if !remaining[i].is_finite() {
                    return None;
                }
                let s = weight(a, i) * remaining[i].abs();
                if i != q && s > score {
                    (next, score) = (i, s);
                }
            }
            if score > local_limit {
                return None;
            }
            remaining[q] = 0.;
            modes.push(Mode {
                anchor: q,
                sign,
                raw,
                corrected,
            });
            q = next;
        }
        drop(remaining);
        // H = (M^-1)[C,C] is the inverse Schur complement of M[F,F].
        // By inertia additivity, subtracting its pivot signs leaves
        // the inertia of M[F,F]. For a definite complement every
        // off-diagonal of its inverse is bounded by the geometric
        // mean of its diagonal magnitudes. If both signs remain, an
        // arbitrarily large pair can be invisible on the diagonal.
        let neg = modes.iter().filter(|m| m.sign < 0.).count();
        let pos = modes.len() - neg;
        let left_pos = inertia.positive.checked_sub(pos)?;
        let left_neg = inertia.negative.checked_sub(neg)?;
        if left_neg != 0 && left_pos != 0 {
            return None;
        }
        for k in 0..modes.len() {
            let (previous, current) = modes.split_at_mut(k);
            ws.rebuild(&mut current[0], previous)?;
        }
        // At fixed i, deflation solves a triangular system for the
        // coefficients u_k[i]. After row normalization its strict
        // lower triangle has magnitudes |u_l[q_k] / u_k[q_k]|, l < k.
        // Overlapping anchors can amplify rounding by many orders of
        // magnitude even when every diagonal pivot agrees.
        let mut coupling = [[0.; MAX_RANK]; MAX_RANK];
        for (k, m) in modes.iter().enumerate() {
            let q = m.anchor;
            if m.raw[q] == 0. || m.corrected[q] == 0. {
                return None;
            }
            for (l, previous) in modes[..k].iter().enumerate() {
                let t = (previous.raw[q] / m.raw[q])
                    .abs()
                    .max((previous.corrected[q] / m.corrected[q]).abs());
                if !t.is_finite() {
                    return None;
                }
                coupling[k][l] = t;
            }
        }
        let mut magnitude = zeros(n)?;
        let mut leakage = zeros(n)?;
        for i in 0..n {
            // With C the strictly lower triangular majorant of both
            // bases' coupling magnitudes, estimate the extra error
            // weight ((I-C)^-1 (I+C) - I) |u| by substitution.
            // Retain a row norm for the resulting cross terms in
            // delta(). Disjoint anchors contribute exactly zero.
            let mut work = [0.; MAX_RANK];
            for (k, m) in modes.iter().enumerate() {
                let base = m.raw[i].hypot(m.corrected[i]);
                let mut extra = 0.;
                for l in 0..k {
                    extra += coupling[k][l] * work[l];
                }
                work[k] = 2. * base + extra;
                magnitude[i] = magnitude[i].hypot(base);
                leakage[i] = leakage[i].hypot(extra);
            }
            if !leakage[i].is_finite() || leakage[i] * f64::EPSILON.sqrt() > magnitude[i] {
                return None;
            }
        }
        let mut correction = Self {
            modes,
            magnitude,
            leakage,
        };
        correction.validate(&mut ws)?;
        Some(correction)
    }

    // Predict separately refined columns at high-leverage coordinates
    // excluded from the basis. Check the entire response, including
    // entries outside the returned pattern. Every mode must pass.
    fn validate(&mut self, ws: &mut Workspace<'_>) -> Option<()> {
        let n = ws.a.n;
        let mut raw = zeros(n)?;
        let mut check = zeros(n)?;
        // A triangular solve can cancel at a nearly inactive row.
        // Keep that row unless a single direction accounts for the
        // entire update and the held-out column independently verifies
        // an improvement on the same row. Mixed directions can cancel
        // one another in this check. Account for the original error in
        // every holdout so later exclusions cannot invalidate a check.
        let mut omit = Vec::<bool>::new();
        super::resized(&mut omit, n).ok()?;
        let mut seen = [usize::MAX; MAX_RANK];
        // Later modes have already been deflated against earlier
        // ones. Give them first choice of the remaining coordinates.
        for (k, m) in self.modes.iter().rev().enumerate() {
            let (mut q, mut peak) = (0, 0.);
            for (j, &v) in m.raw.iter().enumerate() {
                let score = weight(ws.a, j) * v.abs() * v.abs();
                if score > peak
                    && !seen[..k].contains(&j)
                    && self.modes.iter().all(|other| other.anchor != j)
                {
                    // Favor a holdout where this mode carries an appreciable
                    // part of the leverage. A large but shared coordinate
                    // can hide loss of the much smaller direction.
                    let total = self.modes.iter().fold(0_f64, |s, x| s.hypot(x.raw[j]));
                    if 4. * v.abs() >= total {
                        (q, peak) = (j, score);
                    }
                }
            }
            let pivot = m.raw[m.anchor].abs();
            let anchor = weight(ws.a, m.anchor) * pivot * pivot;
            if peak < (1e-4 * anchor).max(REMAINDER / 64.) {
                return None;
            }
            seen[k] = q;
            ws.column(q, &mut raw);
            check.copy_from_slice(&raw);
            ws.certify(q, &mut check)?;
            let mut independent = false;
            let (mut before, mut after, mut scale) = (0_f64, 0_f64, 0_f64);
            for (i, (&x, &y)) in raw.iter().zip(&check).enumerate() {
                let err = y - x;
                if !err.is_finite() {
                    return None;
                }
                // Validate the proposal even if this particular inverse
                // entry is zero. Cancellation in a triangular solve can
                // leave a spurious coefficient on an otherwise inactive
                // row. The same coefficient would also appear in other
                // columns where a nonzero entry would let it through.
                let change = self.delta(i, q);
                let error = (err - change).abs();
                let local = (ws.roots[i].recip() / ws.roots[q])
                    .max(x.abs())
                    .max(y.abs());
                if !local.is_finite() {
                    return None;
                }
                let leverage: f64 = self
                    .modes
                    .iter()
                    .map(|m| {
                        let v = ws.roots[i] * m.raw[i].abs().max(m.corrected[i].abs());
                        v * v
                    })
                    .sum();
                let worse = error > err.abs() + 2048. * f64::EPSILON * local;
                if leverage <= 64. * f64::EPSILON {
                    let resolved = self.modes.len() == 1
                        && err.abs() > 4096. * f64::EPSILON * local
                        && error <= 0.25 * err.abs();
                    omit[i] |= !resolved;
                    after = after.max(err.abs());
                } else if worse {
                    return None;
                } else if change != 0. {
                    // A second mode may only appear to help because
                    // the first dominates their shared holdout. Require
                    // an entry where omitting this mode alone hurts.
                    let without = ((err - change) + m.delta(i, q)).abs();
                    independent |= without > 4. * error + 4096. * f64::EPSILON * local;
                }
                before = before.max(err.abs());
                if !omit[i] {
                    after = after.max(error);
                }
                scale = scale.max(y.abs());
            }
            let floor = 512. * f64::EPSILON * scale;
            if !independent
                || before <= 4. * floor
                || before > 0.125 * scale
                || after > 0.25 * before + floor
            {
                return None;
            }
        }
        for (i, &skip) in omit.iter().enumerate() {
            if skip {
                for m in &mut self.modes {
                    m.raw[i] = 0.;
                    m.corrected[i] = 0.;
                }
            }
        }
        Some(())
    }
}
