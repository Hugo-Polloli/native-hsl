//! Threshold-pivoted multifrontal complex factorization.
//! Every panel stores the lower triangle in column-major order.

use super::{
    Analysis, C, ComplexStats, Inertia, SolverError, SolverOptions, SymbolicAnalysis, star,
};
use crate::kernel::{exponent, power_of_two};
use crate::matrix::balance;
use crate::numeric::multifrontal::packed_col_offset;
use crate::symbolic::structural::Deficiency;

mod panel;
use panel::Panel;

#[derive(Clone, Copy)]
pub(super) struct Pair {
    // The lower entry is b. The upper entry is star(b).
    a: C,
    b: C,
    c: C,
    det: C,
    scale: f64,
}

impl Pair {
    fn new<const H: bool>(a: C, b: C, c: C, ta: f64, tc: f64) -> Option<Self> {
        let scale = a.maxabs().max(b.maxabs()).max(c.maxabs());
        if scale == 0.0 || !scale.is_finite() {
            return None;
        }
        let (a, b, c) = (a / scale, b / scale, c / scale);
        let det = a * c - b * star::<H>(b);
        // Test the smaller singular value against the same Euclidean
        // error bound as a scalar pivot. For the normalized block,
        // s1*s2 = |det| and s1^2+s2^2 = ||D||_F^2. The entries are at
        // most one in each component, so these squares cannot overflow.
        // Forming s2 by subtraction would lose it near rank deficiency.
        let d = det.norm();
        let square = |z: C| z.re * z.re + z.im * z.im;
        let f = square(a) + square(c) + 2. * square(b);
        let disc = ((f - 2. * d).max(0.) * (f + 2. * d)).sqrt();
        let s1 = (0.5 * (f + disc)).sqrt();
        let tol = ta.sqrt() * tc.sqrt();
        // Unequal diagonal errors can dominate the determinant even if
        // their geometric mean is small, e.g. after a high fan-in update.
        let diagonal =
            c.norm() * (ta / scale).min(f64::MAX) + a.norm() * (tc / scale).min(f64::MAX);
        if !det.is_finite() || d <= (tol / scale) * s1 || d <= diagonal {
            return None;
        }
        Some(Self {
            a,
            b,
            c,
            det,
            scale,
        })
    }

    // Right solve for panel rows. A column solve instead uses D^-1 on the
    // left, which exchanges the off-diagonal entries in these formulas.
    #[inline]
    pub(super) fn solve<const H: bool, const ROW: bool>(self, x: C, y: C) -> (C, C) {
        let b = if ROW { self.b } else { star::<H>(self.b) };
        let eval = |u: C, v: C| {
            (
                (u * self.c - v * b) / self.det,
                (v * self.a - u * star::<H>(b)) / self.det,
            )
        };
        let mag = x.maxabs().max(y.maxabs());
        if mag == 0.0 {
            return (C::ZERO, C::ZERO);
        }
        let ratio = mag / self.scale;
        if (1e-140..=1e140).contains(&ratio) {
            return eval(x / self.scale, y / self.scale);
        }
        // Normalize the right-hand side separately. Dividing by the
        // pivot scale before a small determinant can round a recoverable
        // result to zero. Try the two products in a safe order.
        let (u, v) = eval(x / mag, y / mag);
        let restore = |a: f64| {
            let am = a * mag;
            if am.is_normal() || a == 0.0 {
                am / self.scale
            } else {
                let t = a / self.scale;
                if t.is_normal() { t * mag } else { a * ratio }
            }
        };
        let recover = |z: C| C::new(restore(z.re), restore(z.im));
        (recover(u), recover(v))
    }
}

#[derive(Clone, Copy)]
pub(super) enum Block {
    One(C),
    Two(Pair),
}

impl Block {
    pub(super) fn width(self) -> usize {
        match self {
            Self::One(_) => 1,
            Self::Two(_) => 2,
        }
    }

    fn count(self, inertia: &mut Inertia) {
        match self {
            Self::One(d) => {
                if d.re > 0.0 {
                    inertia.positive += 1;
                } else {
                    inertia.negative += 1;
                }
            }
            Self::Two(p) if p.det.re < 0.0 => {
                inertia.positive += 1;
                inertia.negative += 1;
            }
            Self::Two(p) if p.a.re + p.c.re > 0.0 => inertia.positive += 2,
            Self::Two(_) => inertia.negative += 2,
        }
    }
}

pub(super) struct Front {
    pub(super) rows: Vec<usize>,
    pub(super) panel: Vec<C>,
    pub(super) blocks: Vec<Block>,
    pub(super) nelim: usize,
    delayed: usize,
}

pub(super) struct Factor {
    pub(super) stats: ComplexStats,
    pub(super) fronts: Vec<Front>,
    pub(super) scale: Vec<f64>,
    values: Vec<C>,
    comp: Vec<usize>,
    num_comps: usize,
    eq_row_norm: Vec<ScaledMag>,
    row_deg: Vec<usize>,
}

/// Exact nonnegative `(mantissa, exponent)` magnitude (`m * 2^e`, with `m == 0` or `m in [1, 2)`)
/// used to evaluate equilibrated row-normwise bounds without overflow or underflow.
#[derive(Clone, Copy, Default)]
struct ScaledMag {
    m: f64,
    e: i32,
}

impl ScaledMag {
    const ZERO: Self = Self { m: 0.0, e: 0 };

    #[inline]
    fn from_pos(v: f64) -> Self {
        if v == 0.0 {
            return Self::ZERO;
        }
        let e = exponent(v);
        let m = if e >= 1022 {
            (v * 0.25) * power_of_two(2 - e)
        } else if e >= -1021 {
            v * power_of_two(-e)
        } else {
            (v * power_of_two(512)) * power_of_two(-e - 512)
        };
        Self { m, e }
    }

    #[inline]
    fn shift(self, delta_e: i32) -> Self {
        if self.m == 0.0 {
            Self::ZERO
        } else {
            Self {
                m: self.m,
                e: self.e + delta_e,
            }
        }
    }

    #[inline]
    fn add(self, other: Self) -> Self {
        if other.m == 0.0 {
            return self;
        }
        if self.m == 0.0 {
            return other;
        }
        let (hi, lo) = if self.e >= other.e {
            (self, other)
        } else {
            (other, self)
        };
        let diff = lo.e - hi.e;
        let sum = if diff < -60 {
            hi.m
        } else {
            hi.m + lo.m * power_of_two(diff)
        };
        let de = exponent(sum);
        Self {
            m: sum * power_of_two(-de),
            e: hi.e + de,
        }
    }

    #[inline]
    fn mul(self, other: Self) -> Self {
        if self.m == 0.0 || other.m == 0.0 {
            return Self::ZERO;
        }
        let prod = self.m * other.m;
        let de = exponent(prod);
        Self {
            m: prod * power_of_two(-de),
            e: self.e + other.e + de,
        }
    }

    #[inline]
    fn max(self, other: Self) -> Self {
        if other.m == 0.0 {
            self
        } else if self.m == 0.0 || other.e > self.e || (other.e == self.e && other.m > self.m) {
            other
        } else {
            self
        }
    }

    #[inline]
    fn ratio(self, denom: Self) -> f64 {
        if self.m == 0.0 {
            return 0.0;
        }
        if denom.m == 0.0 {
            return f64::INFINITY;
        }
        let de = self.e - denom.e;
        let q = self.m / denom.m;
        if de > 1020 {
            f64::INFINITY
        } else if de < -1074 {
            0.0
        } else {
            q * power_of_two(de)
        }
    }
}

fn build_row_metadata(
    s: &Analysis,
    values: &[C],
    scale: &[f64],
) -> (Vec<usize>, usize, Vec<ScaledMag>, Vec<usize>) {
    let n = s.symbolic.n;
    let mut parent: Vec<usize> = (0..n).collect();
    let find = |parent: &mut [usize], mut x: usize| -> usize {
        while parent[x] != x {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        x
    };
    let mut eq_row_norm = vec![ScaledMag::ZERO; n];
    let mut row_deg = vec![0usize; n];
    for j in 0..n {
        let esj = exponent(scale[j]);
        for p in s.col_ptr[j]..s.col_ptr[j + 1] {
            let z = values[p];
            if z == C::ZERO {
                continue;
            }
            let i = s.row_idx[p];
            let mag = ScaledMag::from_pos(z.maxabs()).shift(exponent(scale[i]) + esj);
            eq_row_norm[i] = eq_row_norm[i].add(mag);
            row_deg[i] += 1;
            if i != j {
                eq_row_norm[j] = eq_row_norm[j].add(mag);
                row_deg[j] += 1;
                let ri = find(&mut parent, i);
                let rj = find(&mut parent, j);
                if ri != rj {
                    parent[ri] = rj;
                }
            }
        }
    }
    let mut comp = vec![0usize; n];
    let mut root_id = vec![usize::MAX; n];
    let mut num_comps = 0usize;
    for i in 0..n {
        let r = find(&mut parent, i);
        let id = root_id[r];
        if id == usize::MAX {
            root_id[r] = num_comps;
            comp[i] = num_comps;
            num_comps += 1;
        } else {
            comp[i] = id;
        }
    }
    (comp, num_comps, eq_row_norm, row_deg)
}

fn workspace(size: usize) -> Result<Vec<C>, SolverError> {
    let mut v = Vec::new();
    if size > crate::numeric::multifrontal::DEFAULT_MAX_FRONT_BYTES / size_of::<C>()
        || v.try_reserve_exact(size).is_err()
    {
        return Err(SolverError::OutOfMemory(format!(
            "complex front requires {size} entries"
        )));
    }
    v.resize(size, C::ZERO);
    Ok(v)
}

fn numerical() -> SolverError {
    SolverError::NumericFailure("non-finite complex factor or solution".into())
}

/// Index in a lower triangle with columns of lengths m, m-1, ..., 1.
#[inline]
pub(super) fn at(m: usize, i: usize, j: usize) -> usize {
    debug_assert!(j <= i && i < m);
    packed_col_offset(m, j) + (i - j)
}

#[inline]
fn entry<const H: bool>(f: &[C], m: usize, i: usize, j: usize) -> C {
    if i >= j {
        f[at(m, i, j)]
    } else {
        star::<H>(f[at(m, j, i)])
    }
}

#[inline]
fn add<const H: bool>(
    f: &mut [C],
    m: usize,
    i: usize,
    j: usize,
    value: C,
) -> Result<f64, SolverError> {
    let (a, b) = if i >= j {
        (&mut f[at(m, i, j)], value)
    } else {
        (&mut f[at(m, j, i)], star::<H>(value))
    };
    let sum = *a + b;
    if !sum.is_finite() {
        return Err(numerical());
    }
    // FastTwoSum recovers the rounding error at the scale of the running
    // sum, even when the child contribution is much smaller.
    let err = C::new(
        crate::numeric::addition_error(a.re, b.re, sum.re),
        crate::numeric::addition_error(a.im, b.im, sum.im),
    );
    *a = sum;
    // Both components may round in the same direction. Charge their
    // Euclidean norm to the bound used by both pivot sizes.
    Ok(err.norm())
}

// Permute the active lower triangle and the corresponding two rows of
// the previous L columns. Only entries crossing the diagonal change side.
fn swap<const H: bool>(f: &mut [C], rows: &mut [usize], i: usize, j: usize) {
    if i == j {
        return;
    }
    let (a, b) = (i.min(j), i.max(j));
    let m = rows.len();
    rows.swap(a, b);
    for c in 0..a {
        f.swap(at(m, a, c), at(m, b, c));
    }
    f.swap(at(m, a, a), at(m, b, b));
    f[at(m, b, a)] = star::<H>(f[at(m, b, a)]);
    for c in a + 1..b {
        let x = f[at(m, c, a)];
        f[at(m, c, a)] = star::<H>(f[at(m, b, c)]);
        f[at(m, b, c)] = star::<H>(x);
    }
    for r in b + 1..m {
        f.swap(at(m, r, a), at(m, r, b));
    }
}

/// Try a scalar or the strongest local pair in every fully summed
/// column. All separator rows participate in each multiplier test.
fn choose<const H: bool>(
    f: &[C],
    rows: &[usize],
    k: usize,
    end: usize,
    u: f64,
    tol: &[f64],
    root: bool,
) -> Result<Option<(usize, usize, Block)>, SolverError> {
    let m = rows.len();
    let scaled_limit = 1.0 + 8.0 * f64::EPSILON;
    let try_pair = |p: usize, q: usize| -> Option<Block> {
        let b = entry::<H>(f, m, q, p);
        if b == C::ZERO {
            return None;
        }
        let pair = Pair::new::<H>(
            f[at(m, p, p)],
            b,
            f[at(m, q, q)],
            tol[rows[p]],
            tol[rows[q]],
        )?;
        for i in k..m {
            if i == p || i == q {
                continue;
            }
            let (x, y) = pair.solve::<H, true>(entry::<H>(f, m, i, p), entry::<H>(f, m, i, q));
            if !x.is_finite() || !y.is_finite() || (x * u).norm().max((y * u).norm()) > scaled_limit
            {
                return None;
            }
        }
        Some(Block::Two(pair))
    };
    for p in k..end {
        let d = f[at(m, p, p)];
        if !d.is_finite() {
            return Err(numerical());
        }
        let mut threshold = 0.0_f64;
        let mut local = 0.0;
        let mut partner = p;
        for i in k..m {
            if i == p {
                continue;
            }
            let z = entry::<H>(f, m, i, p);
            if !z.is_finite() {
                return Err(numerical());
            }
            // u <= 1/2. Scale before hypot so finite components near
            // f64::MAX still give a representable threshold.
            threshold = threshold.max((z * u).norm());
            if i < end {
                let mag = z.norm();
                if mag > local {
                    local = mag;
                    partner = i;
                }
            }
        }
        if d.norm() > tol[rows[p]] && d.norm() >= threshold {
            return Ok(Some((p, p, Block::One(d))));
        }
        if partner != p
            && let Some(block) = try_pair(p, partner)
        {
            return Ok(Some((p, partner, block)));
        }
    }
    // A weaker coupling can pass when the largest one is unstable.
    // Always exhaust alternatives before declaring numerical rank loss.
    if root || end - k <= 32 {
        for p in k..end {
            for q in p + 1..end {
                if let Some(block) = try_pair(p, q) {
                    return Ok(Some((p, q, block)));
                }
            }
        }
    }
    Ok(None)
}

fn eliminate<const H: bool>(
    f: &mut [C],
    m: usize,
    k: usize,
    block: Block,
    saved: &mut [[C; 2]],
    rows: &[usize],
    stability: &mut Stability,
    panel: &mut Panel,
) -> Result<(), SolverError> {
    let next = k + block.width();
    let (left, trailing) = f.split_at_mut(packed_col_offset(m, next));
    let stride = m - k - 1;
    let col = &mut left[packed_col_offset(m, k) - k..];
    col[k] = C::ONE;
    if matches!(block, Block::Two(_)) {
        col[k + 1] = C::ZERO;
        col[stride + k + 1] = C::ONE;
    }
    let sigma0 = stability.tol[rows[k]].sqrt();
    let sigma1 = if block.width() == 2 {
        stability.tol[rows[k + 1]].sqrt()
    } else {
        0.
    };
    for i in next..m {
        let x = col[i];
        let (l0, l1) = match block {
            Block::One(d) => {
                saved[i] = [x, C::ZERO];
                (x / d, C::ZERO)
            }
            Block::Two(pair) => {
                let y = col[stride + i];
                saved[i] = [x, y];
                pair.solve::<H, true>(x, y)
            }
        };
        if !l0.is_finite() || !l1.is_finite() {
            return Err(numerical());
        }
        // To first order, a perturbation of a pivot D contributes
        // L_i * delta(D) * L_j^* to the trailing Schur entry. Keep a
        // diagonal envelope. Cauchy-Schwarz bounds the (i,j) entry by
        // the geometric mean of the corresponding diagonal bounds.
        if stability.roundoff != 0. {
            let weighted = |z: C, s: f64| z.norm().min(f64::MAX) * s;
            let influence = weighted(l0, sigma0) + weighted(l1, sigma1);
            let r = rows[i];
            // Several paths can carry the same perturbation. Add their
            // amplitudes before squaring to include coherent terms.
            if influence != 0. {
                stability.tol[r] = (stability.tol[r].sqrt() + influence).powi(2).min(f64::MAX);
            }
        }
        col[i] = l0;
        if matches!(block, Block::Two(_)) {
            col[stride + i] = l1;
        }
    }
    let blocked = panel.end < m;
    if blocked {
        panel.push::<H>(col, stride, block, next, saved, rows, stability);
    }
    let mut off = 0;
    for j in next..panel.end {
        let c = &mut trailing[off..off + m - j];
        off += m - j;
        let w0 = star::<H>(saved[j][0]);
        let w1 = star::<H>(saved[j][1]);
        if blocked && matches!(block, Block::One(_)) {
            for (v, &l) in c.iter_mut().zip(&col[j..m]) {
                *v -= l * w0;
            }
            if H {
                if !c[0].is_finite() {
                    return Err(numerical());
                }
                c[0].im = 0.;
            }
            continue;
        }
        for i in j..m {
            let t0 = col[i] * w0;
            let t1 = if matches!(block, Block::Two(_)) {
                col[stride + i] * w1
            } else {
                C::ZERO
            };
            let v = &mut c[i - j];
            let old = *v;
            *v -= t0 + t1;
            if !v.is_finite() {
                // A same-sign sum can overflow before cancelling with old.
                *v = (old - t0) - t1;
            }
            if !v.is_finite() {
                return Err(numerical());
            }
            // A purely off-diagonal 2x2 pivot can update the coupling
            // between two rows without changing either diagonal.
            let magnitude = t0.maxabs() + t1.maxabs();
            if !blocked && magnitude > 0. {
                let error =
                    stability.roundoff * magnitude.min(f64::MAX) + f64::EPSILON * old.maxabs();
                stability.note(rows[i], rows[j], error);
            }
        }
        // The Hermitian Schur diagonal is real in exact arithmetic.
        if H {
            c[0].im = 0.0;
        }
    }
    stability.flush(&rows[next..]);
    Ok(())
}

/// Track a pivot rejection threshold by permuted row across the entire
/// tree. A root can contain only a rounding residue after contributions
/// have cancelled. Its own norm then gives no useful singularity test.
struct Stability {
    local: Vec<f64>,
    tol: Vec<f64>,
    roundoff: f64,
    pending: Vec<f64>,
}

// Apply the adjoint of the unit lower solve, including an optional
// partially eliminated front. The 2x2 partners have a zero within L.
fn backward<const H: bool>(panel: &[C], rows: &[usize], nelim: usize, y: &mut [C]) {
    let m = rows.len();
    for j in (0..nelim).rev() {
        let mut v = y[rows[j]];
        for i in j + 1..m {
            v -= star::<H>(panel[at(m, i, j)]) * y[rows[i]];
        }
        y[rows[j]] = v;
    }
}

impl Stability {
    // When only a propagated bound prevents progress, account for
    // cancellation between different paths through L. For each candidate
    // r, z = L^{-*} e_r through the columns eliminated so far. The
    // diagonal perturbation model then gives sum_i local[i] |z_i|^2.
    // No inverse is stored. This extra solve is skipped on the usual path.
    fn reassess<const H: bool>(
        &mut self,
        fronts: &[Front],
        panel: &[C],
        rows: &[usize],
        k: usize,
        end: usize,
    ) -> Result<(), SolverError> {
        // Adjacent right-hand sides share a traversal of L. A completed
        // subtree with an all-zero separator makes no contribution.
        const LANES: usize = 8;
        let candidates: Vec<_> = rows[k..end]
            .iter()
            .copied()
            .filter(|&r| self.tol[r] > self.local[r])
            .collect();
        if candidates.is_empty() {
            return Ok(());
        }
        let mut scratch = if candidates.len() == 1 {
            None
        } else {
            workspace(self.local.len().saturating_mul(LANES)).ok()
        };
        let Some(scratch) = scratch.as_mut() else {
            let mut z = workspace(self.local.len())?;
            for &r in &candidates {
                z.fill(C::ZERO);
                z[r] = C::ONE;
                backward::<H>(panel, rows, k, &mut z);
                for f in fronts.iter().rev() {
                    if f.rows[f.nelim..].iter().any(|&i| z[i] != C::ZERO) {
                        backward::<H>(&f.panel, &f.rows, f.nelim, &mut z);
                    }
                }
                let v = z
                    .iter()
                    .zip(&self.local)
                    .filter(|(zi, _)| **zi != C::ZERO)
                    .map(|(zi, e)| (zi.norm() * e.sqrt()).powi(2))
                    .sum::<f64>();
                if v.is_finite() {
                    self.tol[r] = v.max(self.local[r]);
                }
            }
            return Ok(());
        };
        let (z, _) = scratch.as_chunks_mut::<LANES>();
        for batch in candidates.chunks(LANES) {
            z.fill([C::ZERO; LANES]);
            for (lane, &r) in batch.iter().enumerate() {
                z[r][lane] = C::ONE;
            }
            panel::project::<H>(z, panel, rows, k);
            for f in fronts.iter().rev() {
                panel::project::<H>(z, &f.panel, &f.rows, f.nelim);
            }
            let mut projected = [0.; LANES];
            for (zi, &e) in z.iter().zip(&self.local) {
                for lane in 0..batch.len() {
                    if zi[lane] != C::ZERO {
                        let a = zi[lane].norm() * e.sqrt();
                        projected[lane] += a * a;
                    }
                }
            }
            for (&r, &v) in batch.iter().zip(&projected) {
                if v.is_finite() {
                    self.tol[r] = v.max(self.local[r]);
                }
            }
        }
        Ok(())
    }
    // Charge each affected row once per Schur update or child assembly.
    // Taking the maximum over columns avoids counting a dense row m times.
    #[inline]
    fn note(&mut self, i: usize, j: usize, err: f64) {
        self.pending[i] = self.pending[i].max(err);
        self.pending[j] = self.pending[j].max(err);
    }
    fn flush(&mut self, rows: &[usize]) {
        if self.roundoff != 0.0 {
            for &i in rows {
                let error = std::mem::take(&mut self.pending[i]);
                self.tol[i] = (self.tol[i] + error).min(f64::MAX);
                self.local[i] = (self.local[i] + error).min(f64::MAX);
            }
        }
    }
}

fn equilibrate<const H: bool>(
    s: &Analysis,
    values: &[C],
    opts: &SolverOptions,
    corrected: Option<Vec<f64>>,
    deficit: usize,
) -> Result<(Vec<f64>, Stability, bool), SolverError> {
    let n = s.symbolic.n;
    let mut balanced = corrected.is_some();
    let mut searched = balanced;
    let mut scale = corrected.unwrap_or_else(|| vec![1.; n]);
    let mut peak = vec![0.0_f64; n];
    // Symmetric infinity-norm equilibration. Recompute the actual row
    // maxima after applying both scales, including for a one-sided star.
    for pass in usize::from(balanced)..=12 {
        peak.fill(0.);
        for j in 0..n {
            for p in s.col_ptr[j]..s.col_ptr[j + 1] {
                let i = s.row_idx[p];
                let z = values[p];
                if pass == 0 {
                    if !z.is_finite() {
                        return Err(SolverError::NonFiniteInput(format!(
                            "non-finite complex entry {p}"
                        )));
                    }
                    if H && i == j && z.im != 0.0 {
                        return Err(SolverError::InvalidMatrix(format!(
                            "Hermitian diagonal {i} must be real"
                        )));
                    }
                }
                let v = if pass == 0 {
                    z.maxabs()
                } else {
                    z.scale(scale[i], scale[j]).maxabs()
                };
                peak[i] = peak[i].max(v);
                peak[j] = peak[j].max(v);
            }
        }
        if pass == 0
            && opts.scaling
            && balance::range(values.iter().map(|z| z.maxabs())) >= balance::MATCH_BITS
        {
            let magnitudes = values.iter().map(|z| z.maxabs()).collect::<Vec<_>>();
            searched = balance::needs_initial_matching(&s.col_ptr, &s.row_idx, &magnitudes, &peak);
            if searched
                && let Some(candidate) = balance::matched_scale(
                    &s.col_ptr,
                    &s.row_idx,
                    &magnitudes,
                    deficit,
                    (-512, 537),
                    None,
                )
            {
                scale = candidate;
                balanced = true;
                // Measure the actual scaled magnitudes before deriving the
                // pivot tolerances, even if the unscaled maxima were one.
                continue;
            }
        }
        if balanced
            || !opts.scaling
            || pass == 12
            || peak.iter().all(|&x| x == 0. || (0.5..=2.).contains(&x))
        {
            break;
        }
        for (f, &v) in scale.iter_mut().zip(&peak) {
            if v > 0. {
                // Preserve exact cancellations on binary inputs. The
                // endpoints cover reciprocal square roots from the
                // largest finite number down to the smallest subnormal.
                let next = (*f / v.sqrt()).min(power_of_two(537));
                *f = crate::matrix::round_pow2_in_range(next, -512, 537);
            }
        }
    }
    let roundoff = crate::kernel::dense_ldlt::cancel_scale_from_tol(opts.small_pivot_tol);
    let tol = s
        .symbolic
        .perm
        .iter()
        .map(|&i| opts.small_pivot_tol * peak[i])
        .collect::<Vec<_>>();
    if tol.iter().any(|v| !v.is_finite()) {
        return Err(SolverError::InvalidMatrix(
            "complex pivot tolerance exceeds FP64 range".into(),
        ));
    }
    Ok((
        scale,
        Stability {
            local: tol.clone(),
            tol,
            roundoff,
            pending: vec![0.; n],
        },
        searched,
    ))
}

pub(super) fn factor<const H: bool>(
    s: &Analysis,
    values: &[C],
    opts: &SolverOptions,
) -> Result<Factor, SolverError> {
    let active = if values.iter().any(|z| z.maxabs() == 0.) {
        Deficiency::active(
            &s.col_ptr,
            &s.row_idx,
            |p| values[p].maxabs() != 0.,
            &mut Vec::new(),
        )
    } else {
        None
    };
    let deficiency = active.as_ref().or(s.symbolic.deficiency.as_ref());
    let deficit = deficiency.map_or(0, Deficiency::nullity_bound);
    let mut corrected = None;
    let mut retried_threshold = false;
    let mut panel = Panel::default();
    loop {
        let (scale, stability, searched) =
            equilibrate::<H>(s, values, opts, corrected.take(), deficit)?;
        let active_opts;
        let step_opts = if retried_threshold {
            active_opts = SolverOptions {
                pivot_threshold: balance::RETRY_THRESHOLD,
                ..opts.clone()
            };
            &active_opts
        } else {
            opts
        };
        match factor_scaled::<H>(
            s, values, step_opts, &scale, stability, deficiency, &mut panel,
        ) {
            Ok((stats, fronts)) => {
                let (comp, num_comps, eq_row_norm, row_deg) = build_row_metadata(s, values, &scale);
                return Ok(Factor {
                    stats,
                    fronts,
                    scale,
                    values: values.to_vec(),
                    comp,
                    num_comps,
                    eq_row_norm,
                    row_deg,
                });
            }
            // A panel bounds each incident product by row maxima. This
            // can charge rounding error on a large entry that a pivot
            // never touches. Confirm numerical rank loss with the entrywise
            // scalar bounds before changing the scale or rejecting a pivot.
            Err(SolverError::SingularMatrix { zero_pivots })
                if panel.used && zero_pivots > deficit && opts.small_pivot_tol > 0. =>
            {
                panel = Panel::scalar_only();
                continue;
            }
            Err(e @ SolverError::SingularMatrix { zero_pivots })
                if opts.scaling && opts.small_pivot_tol > 0. && zero_pivots > deficit =>
            {
                if !searched {
                    let magnitudes = values.iter().map(|z| z.maxabs()).collect::<Vec<_>>();
                    corrected = balance::matched_scale(
                        &s.col_ptr,
                        &s.row_idx,
                        &magnitudes,
                        deficit,
                        (-512, 537),
                        Some(&scale),
                    );
                    if corrected.is_some() {
                        continue;
                    }
                }
                if !retried_threshold && opts.pivot_threshold < balance::RETRY_THRESHOLD {
                    retried_threshold = true;
                    corrected = Some(scale);
                    continue;
                }
                return Err(e);
            }
            Err(e) => return Err(e),
        }
    }
}

fn factor_scaled<const H: bool>(
    s: &Analysis,
    values: &[C],
    opts: &SolverOptions,
    scale: &[f64],
    mut stability: Stability,
    deficiency: Option<&Deficiency>,
    panel: &mut Panel,
) -> Result<(ComplexStats, Vec<Front>), SolverError> {
    let sym = &s.symbolic;
    let n = sym.n;
    let ns = sym.num_supernodes();
    let threshold = opts.pivot_threshold;
    let mut zero_pivots = 0;
    let mut bounds = deficiency.map(|d| d.components(sym));
    let mut stats = ComplexStats {
        n,
        num_supernodes: ns,
        inertia: H.then(Inertia::default),
        ..Default::default()
    };
    let mut fronts: Vec<Front> = Vec::with_capacity(ns);
    let mut position = vec![0; n];
    let mut saved = Vec::new();

    for node in 0..ns {
        let start = sym.sn_ptr[node];
        let stop = sym.sn_ptr[node + 1];
        let children = sym.sn_children_of(node);
        let root = sym.sn_parent[node] < 0;
        let mut rows = Vec::with_capacity(sym.sn_front_size(node));
        rows.extend(start..stop);
        for &c in children {
            let child = &fronts[c];
            rows.extend_from_slice(&child.rows[child.nelim..child.nelim + child.delayed]);
        }
        let eligible = rows.len();
        rows.extend_from_slice(sym.sn_update_rows(node));
        let m = rows.len();
        for (i, &r) in rows.iter().enumerate() {
            position[r] = i;
        }
        stats.max_front_size = stats.max_front_size.max(m);
        let mut f = workspace(m.saturating_mul(m + 1) / 2)?;

        // P A P^* may reverse an edge. In Hermitian storage reversing
        // the edge also conjugates its value.
        for j in start..stop {
            let oj = sym.perm[j];
            for p in sym.perm_col_ptr[j]..sym.perm_col_ptr[j + 1] {
                let r = sym.perm_row_idx[p];
                let oi = sym.perm[r];
                let z = values[sym.perm_val_map[p]].scale(scale[oi], scale[oj]);
                if j == r {
                    let error = stability.roundoff * z.maxabs();
                    stability.tol[j] = (stability.tol[j] + error).min(f64::MAX);
                    stability.local[j] = (stability.local[j] + error).min(f64::MAX);
                }
                f[at(m, position[r], j - start)] = if oi < oj { star::<H>(z) } else { z };
            }
        }
        for &c in children {
            // The child's packed trailing triangle is already contiguous
            // after its L panel. Consume it once, then retain only L.
            let child = &mut fronts[c];
            let tail = &child.rows[child.nelim..];
            let len = packed_col_offset(child.rows.len(), child.nelim);
            let mut off = len;
            for (j, &col) in tail.iter().enumerate() {
                for &row in &tail[j..] {
                    let err = add::<H>(&mut f, m, position[row], position[col], child.panel[off])?;
                    stability.note(row, col, err);
                    off += 1;
                }
            }
            stability.flush(tail);
            debug_assert_eq!(off, child.panel.len());
            child.panel.truncate(len);
            child.panel.shrink_to_fit();
        }
        if !f[..packed_col_offset(m, eligible)]
            .iter()
            .all(|v| v.is_finite())
        {
            return Err(numerical());
        }
        let mut blocks = Vec::with_capacity(eligible);
        let mut k = 0;
        saved.resize(m, [C::ZERO; 2]);
        panel.begin(&f, &rows, 0, eligible, n)?;
        while k < eligible {
            // Inside a panel the leading column is current down to the
            // last separator. A rejected pivot needs the whole front:
            // finish the deferred triangle before searching for a pair.
            let first = if k < panel.end {
                panel::scalar(&f, m, k, threshold, stability.tol[rows[k]])?
            } else {
                None
            };
            let pivot = if let Some(d) = first {
                Some((k, k, Block::One(d)))
            } else {
                if panel.width() != 0 {
                    panel.finish::<H>(&mut f, &rows)?;
                    panel.begin(&f, &rows, k, eligible, n)?;
                }
                let pick = |tol: &[f64]| choose::<H>(&f, &rows, k, eligible, threshold, tol, root);
                let mut candidate = pick(&stability.tol)?;
                if candidate.is_none()
                    && rows[k..eligible]
                        .iter()
                        .any(|&r| stability.tol[r] > stability.local[r])
                    && pick(&stability.local)?.is_some()
                {
                    stability.reassess::<H>(&fronts, &f, &rows, k, eligible)?;
                    candidate = pick(&stability.tol)?;
                }
                candidate
            };
            let Some((p, q, block)) = pivot else {
                if root {
                    zero_pivots += eligible - k;
                    if let Some(r) = &mut bounds {
                        r.record(node, eligible - k);
                    }
                }
                break;
            };
            swap::<H>(&mut f, &mut rows, k, p);
            if matches!(block, Block::Two(_)) {
                swap::<H>(&mut f, &mut rows, k + 1, if q == k { p } else { q });
                stats.num_2x2_pivots += 1;
            }
            eliminate::<H>(
                &mut f,
                m,
                k,
                block,
                &mut saved,
                &rows,
                &mut stability,
                panel,
            )?;
            if let Some(inertia) = stats.inertia.as_mut() {
                block.count(inertia);
            }
            blocks.push(block);
            k += block.width();
        }
        panel.finish::<H>(&mut f, &rows)?;
        stats.num_delayed_pivots += eligible - k;
        stats.nnz_l += packed_col_offset(m, k);
        fronts.push(Front {
            rows,
            panel: f,
            blocks,
            nelim: k,
            delayed: eligible - k,
        });
    }
    if let Some(r) = bounds {
        r.check()?;
    }
    if zero_pivots != 0 {
        return Err(SolverError::SingularMatrix { zero_pivots });
    }
    Ok((stats, fronts))
}

// Use one exact power of two for the RHS. The factor and pivot tests stay
// unchanged. Include the equilibration factors in the exponent range so
// that S b can be represented even when b alone is a normal FP64 vector.
fn rhs_scale(b: &[C], scale: &[f64]) -> f64 {
    let (mut low, mut high) = (4096, -4096);
    for (&z, &s) in b.iter().zip(scale) {
        for component in [z.re.abs(), z.im.abs()] {
            if component == 0. {
                continue;
            }
            let e = exponent(component) + exponent(s);
            low = low.min(e);
            high = high.max(e);
        }
    }
    let shift = if low < -950 || high > 950 {
        // Center the full exponent span when either end needs shifting.
        // Reserve headroom for division by a small pivot and growth
        // during substitution. Only the negative end has subnormals.
        (-(low + high) / 2).min(1000 - high).clamp(-900, 900)
    } else {
        0
    };
    power_of_two(shift)
}

// A residual product may overflow even though the row sum, RHS and
// solution are all finite. On that exceptional path, represent each row
// by (mantissa, exponent), sharing one exponent with its error bound.
#[derive(Clone, Copy, Default)]
struct ScaledRow {
    value: C,
    bound: f64,
    exponent: i32,
}
impl ScaledRow {
    fn split(z: C) -> (C, i32) {
        let e = exponent(z.maxabs()).max(-1022);
        (z * power_of_two(-e), e)
    }
    fn add(&mut self, mut term: C, e: i32) {
        if term == C::ZERO {
            return;
        }
        if self.bound == 0. {
            self.exponent = e
        } else if e > self.exponent {
            let factor = power_of_two(self.exponent - e);
            self.value = self.value * factor;
            self.bound *= factor;
            self.exponent = e;
        } else {
            term = term * power_of_two(e - self.exponent);
        }
        self.value += term;
        self.bound += term.maxabs();
    }
    fn subtract_product(&mut self, a: C, b: C) {
        let (a, ea) = Self::split(a);
        let (b, eb) = Self::split(b);
        self.add(-(a * b), ea + eb);
    }
}

#[derive(Clone, Copy)]
struct ResidualError {
    comp: f64,
    norm: f64,
}

impl ResidualError {
    const INFINITY: Self = Self {
        comp: f64::INFINITY,
        norm: f64::INFINITY,
    };
}

impl Factor {
    fn comp_x_max(&self, x: &[C], comp_x: &mut Vec<ScaledMag>) {
        comp_x.clear();
        comp_x.resize(self.num_comps, ScaledMag::ZERO);
        for (k, &xk) in x.iter().enumerate() {
            if xk != C::ZERO {
                let mag = ScaledMag::from_pos(xk.maxabs()).shift(-exponent(self.scale[k]));
                let c = self.comp[k];
                comp_x[c] = comp_x[c].max(mag);
            }
        }
    }

    // Arioli-Demmel-Duff hybrid row bound: when a row's componentwise
    // denominator `d` is negligible relative to its connected-component
    // equilibrated normwise scale `norm_d`, evaluate `|r_i| / norm_d` instead
    // of dividing roundoff noise by roundoff noise. Disconnected rows keep
    // their own component max, so an underflowed decoupled equation is still
    // rejected.
    #[inline]
    fn row_error(
        &self,
        i: usize,
        b_i: C,
        v_mag: ScaledMag,
        d_mag: ScaledMag,
        comp_x: &[ScaledMag],
    ) -> (f64, f64) {
        let comp_e = v_mag.ratio(d_mag);
        let norm_term = self.eq_row_norm[i]
            .mul(comp_x[self.comp[i]])
            .shift(-exponent(self.scale[i]));
        let norm_d = ScaledMag::from_pos(b_i.maxabs()).add(norm_term);
        let norm_e = v_mag.ratio(norm_d);
        let tau = 1000.0 * (self.row_deg[i].max(1) as f64) * f64::EPSILON;
        let row_e = if d_mag.ratio(norm_d) <= tau {
            norm_e
        } else {
            comp_e
        };
        (row_e, norm_e)
    }

    fn scaled_residual<const H: bool>(
        &self,
        s: &Analysis,
        b: &[C],
        x: &[C],
        r: &mut [C],
        comp_x: &mut Vec<ScaledMag>,
    ) -> ResidualError {
        let mut rows = vec![ScaledRow::default(); b.len()];
        for (row, &bi) in rows.iter_mut().zip(b) {
            let (z, e) = ScaledRow::split(bi);
            row.add(z, e);
        }
        for j in 0..s.symbolic.n {
            for p in s.col_ptr[j]..s.col_ptr[j + 1] {
                let i = s.row_idx[p];
                let z = self.values[p];
                rows[i].subtract_product(z, x[j]);
                if i != j {
                    rows[j].subtract_product(star::<H>(z), x[i]);
                }
            }
        }
        self.comp_x_max(x, comp_x);
        let mut err = ResidualError {
            comp: 0.0,
            norm: 0.0,
        };
        for (i, (ri, row)) in r.iter_mut().zip(rows).enumerate() {
            if row.value != C::ZERO {
                let v_mag = ScaledMag::from_pos(row.value.maxabs()).shift(row.exponent);
                let d_mag = ScaledMag::from_pos(row.bound).shift(row.exponent);
                let (row_e, norm_e) = self.row_error(i, b[i], v_mag, d_mag, comp_x);
                err.comp = err.comp.max(row_e);
                err.norm = err.norm.max(norm_e);
            }
            let e = row.exponent / 2;
            *ri = row
                .value
                .scale(power_of_two(e), power_of_two(row.exponent - e));
        }
        err
    }

    // Each row carries the same unknown from W independent right-hand sides.
    // Load the scattered row id and the panel coefficient once for all lanes.
    fn substitute<const H: bool, const W: usize>(
        &self,
        sym: &SymbolicAnalysis,
        b: &[C],
        x: &mut [C],
        y: &mut [[C; W]],
    ) {
        let n = self.stats.n;
        let boost: [f64; W] =
            std::array::from_fn(|k| rhs_scale(&b[k * n..(k + 1) * n], &self.scale));
        for (j, &i) in sym.perm.iter().enumerate() {
            y[j] = std::array::from_fn(|k| b[k * n + i].scale(self.scale[i], boost[k]));
        }
        for f in &self.fronts {
            let m = f.rows.len();
            for j in 0..f.nelim {
                let v = y[f.rows[j]];
                for i in j + 1..m {
                    let a = f.panel[at(m, i, j)];
                    let dst = &mut y[f.rows[i]];
                    for k in 0..W {
                        dst[k] -= a * v[k];
                    }
                }
            }
            // No later front reads an eliminated row during the forward pass.
            let mut j = 0;
            for &block in &f.blocks {
                let p = f.rows[j];
                match block {
                    Block::One(d) => {
                        for z in &mut y[p] {
                            *z /= d;
                        }
                    }
                    Block::Two(pair) => {
                        let q = f.rows[j + 1];
                        for k in 0..W {
                            (y[p][k], y[q][k]) = pair.solve::<H, false>(y[p][k], y[q][k]);
                        }
                    }
                }
                j += block.width();
            }
        }
        for f in self.fronts.iter().rev() {
            let m = f.rows.len();
            for j in (0..f.nelim).rev() {
                let mut v = y[f.rows[j]];
                for i in j + 1..m {
                    let a = star::<H>(f.panel[at(m, i, j)]);
                    let src = &y[f.rows[i]];
                    for k in 0..W {
                        v[k] -= a * src[k];
                    }
                }
                y[f.rows[j]] = v;
            }
        }
        for (j, &i) in sym.perm.iter().enumerate() {
            for k in 0..W {
                x[k * n + i] = y[j][k].scale(self.scale[i], boost[k].recip());
            }
        }
    }

    fn solve_blocks<const H: bool, const W: usize>(
        &self,
        sym: &SymbolicAnalysis,
        b: &[C],
        x: &mut [C],
    ) -> usize {
        let stride = W * self.stats.n;
        if b.len() < stride {
            return 0;
        }
        let mut y = vec![[C::ZERO; W]; self.stats.n];
        for (rhs, dst) in b.chunks_exact(stride).zip(x.chunks_exact_mut(stride)) {
            self.substitute::<H, W>(sym, rhs, dst, &mut y);
        }
        b.len() / stride * stride
    }

    // Componentwise backward error in the original coordinates with a
    // connected-component equilibrated normwise fallback on negligible rows.
    fn residual<const H: bool>(
        &self,
        s: &Analysis,
        b: &[C],
        x: &[C],
        r: &mut [C],
        bounds: &mut [f64],
        comp_x: &mut Vec<ScaledMag>,
        ir_tol: f64,
    ) -> ResidualError {
        if x.iter().any(|z| !z.is_finite()) {
            return ResidualError::INFINITY;
        }
        r.copy_from_slice(b);
        for (d, z) in bounds.iter_mut().zip(b) {
            *d = z.maxabs();
        }
        let mut subtract = |i: usize, term: C| {
            r[i] -= term;
            bounds[i] += term.maxabs();
        };
        for j in 0..s.symbolic.n {
            for p in s.col_ptr[j]..s.col_ptr[j + 1] {
                let i = s.row_idx[p];
                let z = self.values[p];
                subtract(i, z * x[j]);
                if i != j {
                    subtract(j, star::<H>(z) * x[i]);
                }
            }
        }
        let mut comp_err = 0.0_f64;
        let mut needs_fallback = false;
        for (&v, &d) in r.iter().zip(bounds.iter()) {
            if !v.is_finite() || !d.is_finite() {
                return self.scaled_residual::<H>(s, b, x, r, comp_x);
            }
            if v != C::ZERO {
                let ratio = v.maxabs() / d;
                comp_err = comp_err.max(ratio);
                if ratio > ir_tol {
                    needs_fallback = true;
                }
            }
        }
        if !needs_fallback {
            return ResidualError {
                comp: comp_err,
                norm: comp_err,
            };
        }
        self.comp_x_max(x, comp_x);
        let mut err = ResidualError {
            comp: 0.0,
            norm: 0.0,
        };
        for (i, (&v, &d)) in r.iter().zip(bounds.iter()).enumerate() {
            if v != C::ZERO {
                let v_mag = ScaledMag::from_pos(v.maxabs());
                let d_mag = ScaledMag::from_pos(d);
                let (row_e, norm_e) = self.row_error(i, b[i], v_mag, d_mag, comp_x);
                err.comp = err.comp.max(row_e);
                err.norm = err.norm.max(norm_e);
            }
        }
        err
    }

    pub(super) fn solve<const H: bool>(
        &self,
        s: &Analysis,
        rhs: &[C],
        opts: &SolverOptions,
    ) -> Result<Vec<C>, SolverError> {
        let n = self.stats.n;
        let mut result = vec![C::ZERO; rhs.len()];
        let mut done = self.solve_blocks::<H, 8>(&s.symbolic, rhs, &mut result);
        done += self.solve_blocks::<H, 4>(&s.symbolic, &rhs[done..], &mut result[done..]);
        let mut y = Vec::new();
        let mut residual = Vec::new();
        let mut bounds = Vec::new();
        let mut candidate = Vec::new();
        let mut comp_x = Vec::new();
        for (col, (b, x)) in rhs
            .chunks_exact(n)
            .zip(result.chunks_exact_mut(n))
            .enumerate()
        {
            if col * n >= done {
                y.resize(n, [C::ZERO]);
                self.substitute::<H, 1>(&s.symbolic, b, x, &mut y);
            }
            if opts.max_ir_steps > 0 {
                residual.resize(n, C::ZERO);
                bounds.resize(n, 0.);
                let mut err = self.residual::<H>(
                    s,
                    b,
                    x,
                    &mut residual,
                    &mut bounds,
                    &mut comp_x,
                    opts.ir_tol,
                );
                for _ in 0..opts.max_ir_steps {
                    if !err.comp.is_finite()
                        || err.comp <= opts.ir_tol
                        || residual.iter().any(|z| !z.is_finite())
                    {
                        break;
                    }
                    candidate.resize(n, C::ZERO);
                    y.resize(n, [C::ZERO]);
                    self.substitute::<H, 1>(&s.symbolic, &residual, &mut candidate, &mut y);
                    for (t, &xj) in candidate.iter_mut().zip(x.iter()) {
                        *t += xj;
                    }
                    let next = self.residual::<H>(
                        s,
                        b,
                        &candidate,
                        &mut residual,
                        &mut bounds,
                        &mut comp_x,
                        opts.ir_tol,
                    );
                    let improved = next.comp.is_finite()
                        && (next.comp < err.comp
                            || (err.comp > 1e-3 && next.norm < 0.5 * err.norm));
                    if !improved {
                        break;
                    }
                    x.copy_from_slice(&candidate);
                    err = next;
                }
                if !err.comp.is_finite() {
                    return Err(numerical());
                }
                // A finite vector can still leave a complete equation
                // unsolved, e.g. if just one component underflowed.
                if err.comp > opts.ir_tol.max(1e-6) {
                    return Err(SolverError::NumericFailure(format!(
                        "complex backward error after refinement is {:e}",
                        err.comp
                    )));
                }
            }
            if x.iter().any(|z| !z.is_finite()) {
                return Err(numerical());
            }
            if x.iter().all(|&z| z == C::ZERO) && b.iter().any(|&z| z != C::ZERO) {
                return Err(SolverError::NumericFailure(
                    "complex solution underflow".into(),
                ));
            }
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_pair_determinant_recovers_subnormal_intermediate() {
        let scale = 2.0_f64.powi(830);
        let b = scale * (1. - 2.0_f64.powi(-46));
        let pair = Pair::new::<true>(C::from(scale), C::from(b), C::from(scale), 0., 0.).unwrap();
        let rhs = 1.00625 * 2.0_f64.powi(-238);
        let exact = rhs / (scale - b);
        let (x, y) = pair.solve::<true, false>(C::from(rhs), C::from(-rhs));
        assert!(exact.is_normal());
        assert!((x.re / exact - 1.).abs() < 2e-14 && (y.re / exact + 1.).abs() < 2e-14);
    }
}
