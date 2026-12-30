//! A packed trailing update for a fully summed panel. Write W = L D.
//! The lower triangle receives L W^T or L W^H. Each complex column of
//! L becomes two real columns (re, im) and (-im, re). The 1m product
//! then uses the same AVX-512, AVX2, NEON and scalar kernels as real LDL.
use super::{Block, C, SolverError, Stability, at, numerical, star};
use crate::kernel::gemm_avx512::gemm_nt_rect_sub;

// Keep the order of the scalar substitution in every lane. The vector
// width only controls how many candidate pivots share a load from L.
#[inline(always)]
fn apply<const H: bool>(z: &mut [[C; 8]], l: &[C], idx: &[usize], width: usize) {
    for j in (0..width).rev() {
        let mut v = z[idx[j]];
        for i in j + 1..idx.len() {
            let coeff = star::<H>(l[at(idx.len(), i, j)]);
            let x = &z[idx[i]];
            for lane in 0..8 {
                v[lane] -= coeff * x[lane];
            }
        }
        z[idx[j]] = v;
    }
}

pub(super) fn project<const H: bool>(z: &mut [[C; 8]], l: &[C], idx: &[usize], width: usize) {
    if idx[width..].iter().all(|&r| z[r] == [C::ZERO; 8]) {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        use crate::kernel::{SimdLevel, active_simd_level};
        #[target_feature(enable = "avx512f")]
        unsafe fn wide<const H: bool>(z: &mut [[C; 8]], l: &[C], idx: &[usize], width: usize) {
            apply::<H>(z, l, idx, width);
        }
        #[target_feature(enable = "avx2")]
        unsafe fn half<const H: bool>(z: &mut [[C; 8]], l: &[C], idx: &[usize], width: usize) {
            apply::<H>(z, l, idx, width);
        }
        // SAFETY: active_simd_level checks the instruction set at runtime.
        match active_simd_level() {
            SimdLevel::Avx512 => return unsafe { wide::<H>(z, l, idx, width) },
            SimdLevel::Avx2 => return unsafe { half::<H>(z, l, idx, width) },
            SimdLevel::Scalar => {}
        }
    }
    apply::<H>(z, l, idx, width);
}

// A provisional scalar must pass the full multiplier test. A pair
// search always observes the completed trailing matrix.
pub(super) fn scalar(
    f: &[C],
    m: usize,
    k: usize,
    u: f64,
    tol: f64,
) -> Result<Option<C>, SolverError> {
    let col = &f[at(m, k, k)..][..m - k];
    let d = col[0];
    if !d.is_finite() {
        return Err(numerical());
    }
    let mag = d.norm();
    if mag <= tol {
        return Ok(None);
    }
    for &z in &col[1..] {
        if !z.is_finite() {
            return Err(numerical());
        }
        if z.maxabs() * (2. * u) > mag && (z * u).norm() > mag {
            return Ok(None);
        }
    }
    Ok(Some(d))
}

const WIDTH: usize = 32;
const TILE: usize = 96;

#[derive(Default)]
pub(super) struct Panel {
    pub(super) end: usize,
    count: usize,
    a: Vec<f64>,
    b: Vec<f64>,
    c: Vec<f64>,
    pairs: u64,
    peak: Vec<f64>,
    refreshed: usize,
    pub(super) used: bool,
    scalar_only: bool,
}

fn resize(v: &mut Vec<f64>, n: usize) -> Result<(), SolverError> {
    v.try_reserve(n.saturating_sub(v.len()))
        .map_err(|_| SolverError::OutOfMemory("complex panel workspace".into()))?;
    v.resize(n, 0.);
    Ok(())
}

impl Panel {
    pub(super) fn scalar_only() -> Self {
        Self {
            scalar_only: true,
            ..Self::default()
        }
    }

    // Rebase the subtraction bound on materialized entries at most once
    // per panel width. A sequence of cancelling updates must not inflate
    // the bound on every subsequent pivot for the rest of the front.
    fn refresh(&mut self, f: &[C], rows: &[usize], k: usize) {
        let m = rows.len();
        for &r in &rows[k..] {
            self.peak[r] = 0.;
        }
        for j in k..m {
            let r = rows[j];
            let mut peak = self.peak[r];
            for (&z, &i) in f[at(m, j, j)..].iter().zip(&rows[j..]) {
                let a = z.maxabs();
                peak = peak.max(a);
                self.peak[i] = self.peak[i].max(a);
            }
            self.peak[r] = peak;
        }
        self.refreshed = k;
    }

    pub(super) fn width(&self) -> usize {
        self.count
    }

    pub(super) fn begin(
        &mut self,
        f: &[C],
        rows: &[usize],
        k: usize,
        eligible: usize,
        size: usize,
    ) -> Result<(), SolverError> {
        let m = rows.len();
        self.end = m;
        self.count = 0;
        self.pairs = 0;
        if self.scalar_only || m - k < 40 || eligible - k < 2 {
            return Ok(());
        }
        self.used = true;
        if k == 0 {
            resize(&mut self.peak, size)?;
        }
        if k == 0 || k >= self.refreshed + WIDTH {
            self.refresh(f, rows, k);
        }
        self.end = (k + WIDTH).min(eligible);
        let n = m - self.end;
        let width = self.end - k;
        resize(&mut self.a, 4 * n * width)?;
        resize(&mut self.b, 2 * n * width)?;
        resize(&mut self.c, 2 * n * TILE.min(n))?;
        Ok(())
    }

    pub(super) fn push<const H: bool>(
        &mut self,
        col: &[C],
        stride: usize,
        block: Block,
        next: usize,
        saved: &[[C; 2]],
        rows: &[usize],
        stability: &mut Stability,
    ) {
        let n = rows.len() - self.end;
        let width = block.width();
        if width == 2 {
            self.pairs |= 1 << self.count;
        }
        for p in 0..width {
            let a = &mut self.a[self.count * 4 * n..][..4 * n];
            let b = &mut self.b[self.count * 2 * n..][..2 * n];
            let mut lmax = 0.0_f64;
            let mut wmax = 0.0_f64;
            for i in next..self.end {
                lmax = lmax.max(col[p * stride + i].maxabs());
                wmax = wmax.max(saved[i][p].maxabs());
            }
            for i in 0..n {
                let l = col[p * stride + self.end + i];
                let w = star::<H>(saved[self.end + i][p]);
                lmax = lmax.max(l.maxabs());
                wmax = wmax.max(w.maxabs());
                a[2 * i] = l.re;
                a[2 * i + 1] = l.im;
                a[2 * (n + i)] = -l.im;
                a[2 * (n + i) + 1] = l.re;
                b[i] = w.re;
                b[n + i] = w.im;
            }
            // Bound every incident product using the larger of the two
            // orientations. Include both legs of a pair even if their
            // sum cancels or neither diagonal changes.
            if stability.roundoff != 0. {
                for i in next..rows.len() {
                    let r = rows[i];
                    let l = col[p * stride + i].maxabs();
                    let w = saved[i][p].maxabs();
                    let bound = 2. * (l * wmax).max(w * lmax);
                    if bound > 0. {
                        let e =
                            stability.roundoff * bound.min(f64::MAX) + f64::EPSILON * self.peak[r];
                        self.peak[r] = (self.peak[r] + bound).min(f64::MAX);
                        stability.pending[r] = (stability.pending[r] + e).min(f64::MAX);
                    }
                }
            }
            self.count += 1;
        }
    }

    // Re-evaluate the rare overflowing dot product in pivot order, with
    // the same cancellation fallback as a scalar pair update.
    fn recover(&self, n: usize, i: usize, j: usize, mut v: C) -> Result<C, SolverError> {
        let term = |p: usize| {
            let a = 4 * n * p + 2 * i;
            let b = 2 * n * p + j;
            C::new(self.a[a], self.a[a + 1]) * C::new(self.b[b], self.b[b + n])
        };
        let mut p = 0;
        while p < self.count {
            let t0 = term(p);
            let pair = self.pairs & (1 << p) != 0;
            let t1 = if pair { term(p + 1) } else { C::ZERO };
            let old = v;
            v -= t0 + t1;
            if !v.is_finite() {
                v = (old - t0) - t1;
            }
            if !v.is_finite() {
                return Err(numerical());
            }
            p += 1 + usize::from(pair);
        }
        Ok(v)
    }

    pub(super) fn finish<const H: bool>(
        &mut self,
        f: &mut [C],
        rows: &[usize],
    ) -> Result<(), SolverError> {
        if self.count == 0 {
            return Ok(());
        }
        let m = rows.len();
        let n = m - self.end;
        for start in (0..n).step_by(TILE) {
            let cols = TILE.min(n - start);
            let ld = 2 * (n - start);
            for j in start..start + cols {
                let off = at(m, self.end + j, self.end + j);
                let dst = &mut self.c[(j - start) * (ld + 2)..][..2 * (n - j)];
                for (z, v) in dst.chunks_exact_mut(2).zip(&f[off..]) {
                    z[0] = v.re;
                    z[1] = v.im;
                }
            }
            gemm_nt_rect_sub(
                ld,
                cols,
                2 * self.count,
                &self.a[2 * start..],
                2 * n,
                &self.b[start..],
                n,
                &mut self.c,
                ld,
            );
            for j in start..start + cols {
                let off = at(m, self.end + j, self.end + j);
                let src = &self.c[(j - start) * (ld + 2)..][..2 * (n - j)];
                let dst = &mut f[off..][..n - j];
                if src.iter().map(|x| x.abs().to_bits()).max().unwrap() < f64::INFINITY.to_bits() {
                    for (v, z) in dst.iter_mut().zip(src.chunks_exact(2)) {
                        *v = C::new(z[0], z[1]);
                    }
                } else {
                    for (d, (v, z)) in dst.iter_mut().zip(src.chunks_exact(2)).enumerate() {
                        let value = C::new(z[0], z[1]);
                        *v = if value.is_finite() {
                            value
                        } else {
                            self.recover(n, j + d, j, *v)?
                        };
                    }
                }
                if H {
                    dst[0].im = 0.;
                }
            }
        }
        self.count = 0;
        self.pairs = 0;
        Ok(())
    }
}
