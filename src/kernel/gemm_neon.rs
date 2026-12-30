//! AArch64 packed NT kernels for real frontal updates. The register
//! microkernels are shared in design with Hugo Polloli's native-lu.
//! Here the second operand is always transposed and lower updates must
//! leave every upper-triangular entry (including padding) untouched.

#![allow(clippy::too_many_arguments)]

use crate::parallel::dag_pool::DagThreadPool;
use std::arch::aarch64::*;
use std::cell::Cell;

const MR_NEON_F64: usize = 8;
const NR_NEON_F64: usize = 6;
const MR_NEON_F32: usize = 12;
const NR_NEON_F32: usize = 8;

type Packs<T> = (Vec<T>, Vec<T>);
thread_local! {
    static PACK64: Cell<Packs<f64>> = const { Cell::new((Vec::new(),Vec::new())) };
    static PACK32: Cell<Packs<f32>> = const { Cell::new((Vec::new(),Vec::new())) };
}

// Only shared for a synchronous parallel_for over disjoint output tiles.
struct Output<T>(*mut T);
unsafe impl<T: Send> Sync for Output<T> {}
impl<T> Output<T> {
    fn ptr(&self) -> *mut T {
        self.0
    }
}

type Micro<T> = unsafe fn(usize, *const T, *const T, *mut T, usize);

unsafe fn pack<T: Default + Copy, const W: usize>(
    dst: &mut Vec<T>,
    src: *const T,
    ld: usize,
    rows: usize,
    kc: usize,
) {
    let len = rows
        .next_multiple_of(W)
        .checked_mul(kc)
        .expect("NEON pack size");
    dst.resize(len, T::default());
    for (b, strip) in dst.chunks_exact_mut(W * kc).enumerate() {
        let start = b * W;
        let width = W.min(rows - start);
        for (p, dest) in strip.chunks_exact_mut(W).enumerate() {
            unsafe {
                std::ptr::copy_nonoverlapping(src.add(p * ld + start), dest.as_mut_ptr(), width)
            };
            dest[width..].fill(T::default());
        }
    }
}

// Read and write only the live part of a diagonal or partial tile.
// Rust arrays have no padding between elements, so the temporary is a
// regular column-major MR-by-NR panel for the register kernel.
unsafe fn edge<T: Default + Copy, const MR: usize, const NR: usize, const LOWER: bool>(
    i: usize,
    j: usize,
    h: usize,
    w: usize,
    kc: usize,
    ap: *const T,
    bp: *const T,
    c: *mut T,
    ldc: usize,
    micro: Micro<T>,
) {
    let mut tile = [[T::default(); MR]; NR];
    unsafe {
        for (q, col) in tile[..w].iter_mut().enumerate() {
            let from = if LOWER { (j + q).saturating_sub(i) } else { 0 };
            if from < h {
                std::ptr::copy_nonoverlapping(
                    c.add(q * ldc + from),
                    col.as_mut_ptr().add(from),
                    h - from,
                );
            }
        }
        micro(kc, ap, bp, tile.as_mut_ptr().cast(), MR);
        for (q, col) in tile[..w].iter().enumerate() {
            let from = if LOWER { (j + q).saturating_sub(i) } else { 0 };
            if from < h {
                std::ptr::copy_nonoverlapping(
                    col.as_ptr().add(from),
                    c.add(q * ldc + from),
                    h - from,
                );
            }
        }
    }
}

unsafe fn packed<
    T: Default + Copy + Send + Sync,
    const MR: usize,
    const NR: usize,
    const LOWER: bool,
>(
    m: usize,
    n: usize,
    k: usize,
    a: *const T,
    lda: usize,
    b: *const T,
    ldb: usize,
    c: *mut T,
    ldc: usize,
    pool: Option<&DagThreadPool>,
    store: &Cell<Packs<T>>,
    kc_max: usize,
    micro: Micro<T>,
) {
    let (mut aa, mut bb) = store.take();
    let dst = Output(c);
    // A caller owns both packs up to the join. C tiles never overlap.
    // Small updates have just one task and need no queue or task array.
    let mc = 16 * MR;
    let nc = 16 * NR;
    let ni = m.div_ceil(mc);
    let nj = n.div_ceil(nc);
    for pc in (0..k).step_by(kc_max) {
        let kc = kc_max.min(k - pc);
        unsafe {
            pack::<T, MR>(&mut aa, a.add(pc * lda), lda, m, kc);
            pack::<T, NR>(&mut bb, b.add(pc * ldb), ldb, n, kc);
        }
        let run = |t: usize| {
            let i0 = t % ni * mc;
            let j0 = t / ni * nc;
            let i1 = (i0 + mc).min(m);
            if LOWER && i1 <= j0 {
                return;
            }
            for j in (j0..(j0 + nc).min(n)).step_by(NR) {
                let w = NR.min(n - j);
                let start = if LOWER { i0.max(j / MR * MR) } else { i0 };
                for i in (start..i1).step_by(MR) {
                    let h = MR.min(m - i);
                    unsafe {
                        let ap = aa.as_ptr().add(i * kc);
                        let bp = bb.as_ptr().add(j * kc);
                        let out = dst.ptr().add(j * ldc + i);
                        if h == MR && w == NR && (!LOWER || i >= j + NR - 1) {
                            micro(kc, ap, bp, out, ldc);
                        } else {
                            edge::<T, MR, NR, LOWER>(i, j, h, w, kc, ap, bp, out, ldc, micro);
                        }
                    }
                }
            }
        };
        if let Some(p) = pool.filter(|_| ni * nj > 1) {
            p.parallel_for_nested(ni * nj, run);
        } else {
            for t in 0..ni * nj {
                run(t);
            }
        }
    }
    if (aa.capacity() + bb.capacity()).saturating_mul(size_of::<T>()) <= 16 * 1024 * 1024 {
        store.set((aa, bb));
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn axpy<const SUB: bool>(dst: *mut f64, src: *const f64, n: usize, x: f64) {
    unsafe {
        let mut i = 0;
        while i + 2 <= n {
            let d = vld1q_f64(dst.add(i));
            let a = vld1q_f64(src.add(i));
            let v = if SUB {
                vfmsq_n_f64(d, a, x)
            } else {
                vfmaq_n_f64(d, a, x)
            };
            vst1q_f64(dst.add(i), v);
            i += 2;
        }
        if i < n {
            *dst.add(i) += *src.add(i) * if SUB { -x } else { x };
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn axpy32(dst: *mut f32, src: *const f32, n: usize, x: f32) {
    unsafe {
        let mut i = 0;
        while i + 4 <= n {
            let d = vld1q_f32(dst.add(i));
            let a = vld1q_f32(src.add(i));
            vst1q_f32(dst.add(i), vfmsq_n_f32(d, a, x));
            i += 4;
        }
        while i < n {
            *dst.add(i) -= *src.add(i) * x;
            i += 1;
        }
    }
}

#[target_feature(enable = "neon")]
pub(crate) unsafe fn dot(a: *const f64, b: *const f64, n: usize) -> f64 {
    unsafe {
        let mut x = vdupq_n_f64(0.0);
        let mut y = x;
        let mut i = 0;
        while i + 4 <= n {
            x = vfmaq_f64(x, vld1q_f64(a.add(i)), vld1q_f64(b.add(i)));
            y = vfmaq_f64(y, vld1q_f64(a.add(i + 2)), vld1q_f64(b.add(i + 2)));
            i += 4;
        }
        let mut v = vaddvq_f64(vaddq_f64(x, y));
        while i < n {
            v += *a.add(i) * *b.add(i);
            i += 1;
        }
        v
    }
}

/// Caller has checked strides and spans and established NEON support.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn update<const LOWER: bool>(
    m: usize,
    n: usize,
    k: usize,
    a: *const f64,
    lda: usize,
    b: *const f64,
    ldb: usize,
    c: *mut f64,
    ldc: usize,
    pool: Option<&DagThreadPool>,
) {
    if k <= 2 || m < 8 || n < 4 || (m <= 24 && n <= 24) {
        for j in 0..n {
            let i = if LOWER { j } else { 0 };
            for p in 0..k {
                unsafe {
                    axpy::<true>(
                        c.add(j * ldc + i),
                        a.add(p * lda + i),
                        m - i,
                        *b.add(p * ldb + j),
                    );
                }
            }
        }
        return;
    }
    PACK64.with(|ws| unsafe {
        packed::<f64, MR_NEON_F64, NR_NEON_F64, LOWER>(
            m,
            n,
            k,
            a,
            lda,
            b,
            ldb,
            c,
            ldc,
            pool,
            ws,
            128,
            uk_8x6_full_f64,
        );
    });
}

/// F32 parallelism is supplied by the existing disjoint column slabs.
#[target_feature(enable = "neon")]
pub(crate) unsafe fn update32<const LOWER: bool>(
    m: usize,
    n: usize,
    k: usize,
    a: *const f32,
    lda: usize,
    b: *const f32,
    ldb: usize,
    c: *mut f32,
    ldc: usize,
) {
    if k <= 2 || m < 12 || n < 4 || (m <= 24 && n <= 24) {
        for j in 0..n {
            let i = if LOWER { j } else { 0 };
            for p in 0..k {
                unsafe {
                    axpy32(
                        c.add(j * ldc + i),
                        a.add(p * lda + i),
                        m - i,
                        *b.add(p * ldb + j),
                    );
                }
            }
        }
        return;
    }
    PACK32.with(|ws| unsafe {
        packed::<f32, MR_NEON_F32, NR_NEON_F32, LOWER>(
            m,
            n,
            k,
            a,
            lda,
            b,
            ldb,
            c,
            ldc,
            None,
            ws,
            256,
            uk_12x8_full_f32,
        );
    });
}

#[target_feature(enable = "neon")]
unsafe fn uk_8x6_full_f64(
    kc: usize,
    mut ap: *const f64,
    mut bp: *const f64,
    c: *mut f64,
    ldc: usize,
) {
    unsafe {
        let c0 = c;
        let c1 = c.add(ldc);
        let c2 = c.add(2 * ldc);
        let c3 = c.add(3 * ldc);
        let c4 = c.add(4 * ldc);
        let c5 = c.add(5 * ldc);

        let mut c00 = vld1q_f64(c0);
        let mut c10 = vld1q_f64(c0.add(2));
        let mut c20 = vld1q_f64(c0.add(4));
        let mut c30 = vld1q_f64(c0.add(6));

        let mut c01 = vld1q_f64(c1);
        let mut c11 = vld1q_f64(c1.add(2));
        let mut c21 = vld1q_f64(c1.add(4));
        let mut c31 = vld1q_f64(c1.add(6));

        let mut c02 = vld1q_f64(c2);
        let mut c12 = vld1q_f64(c2.add(2));
        let mut c22 = vld1q_f64(c2.add(4));
        let mut c32 = vld1q_f64(c2.add(6));

        let mut c03 = vld1q_f64(c3);
        let mut c13 = vld1q_f64(c3.add(2));
        let mut c23 = vld1q_f64(c3.add(4));
        let mut c33 = vld1q_f64(c3.add(6));

        let mut c04 = vld1q_f64(c4);
        let mut c14 = vld1q_f64(c4.add(2));
        let mut c24 = vld1q_f64(c4.add(4));
        let mut c34 = vld1q_f64(c4.add(6));

        let mut c05 = vld1q_f64(c5);
        let mut c15 = vld1q_f64(c5.add(2));
        let mut c25 = vld1q_f64(c5.add(4));
        let mut c35 = vld1q_f64(c5.add(6));

        macro_rules! step_f64 {
            () => {{
                let a0 = vld1q_f64(ap);
                let a1 = vld1q_f64(ap.add(2));
                let a2 = vld1q_f64(ap.add(4));
                let a3 = vld1q_f64(ap.add(6));

                let b01 = vld1q_f64(bp);
                c00 = vfmsq_laneq_f64::<0>(c00, a0, b01);
                c10 = vfmsq_laneq_f64::<0>(c10, a1, b01);
                c20 = vfmsq_laneq_f64::<0>(c20, a2, b01);
                c30 = vfmsq_laneq_f64::<0>(c30, a3, b01);
                c01 = vfmsq_laneq_f64::<1>(c01, a0, b01);
                c11 = vfmsq_laneq_f64::<1>(c11, a1, b01);
                c21 = vfmsq_laneq_f64::<1>(c21, a2, b01);
                c31 = vfmsq_laneq_f64::<1>(c31, a3, b01);

                let b23 = vld1q_f64(bp.add(2));
                c02 = vfmsq_laneq_f64::<0>(c02, a0, b23);
                c12 = vfmsq_laneq_f64::<0>(c12, a1, b23);
                c22 = vfmsq_laneq_f64::<0>(c22, a2, b23);
                c32 = vfmsq_laneq_f64::<0>(c32, a3, b23);
                c03 = vfmsq_laneq_f64::<1>(c03, a0, b23);
                c13 = vfmsq_laneq_f64::<1>(c13, a1, b23);
                c23 = vfmsq_laneq_f64::<1>(c23, a2, b23);
                c33 = vfmsq_laneq_f64::<1>(c33, a3, b23);

                let b45 = vld1q_f64(bp.add(4));
                c04 = vfmsq_laneq_f64::<0>(c04, a0, b45);
                c14 = vfmsq_laneq_f64::<0>(c14, a1, b45);
                c24 = vfmsq_laneq_f64::<0>(c24, a2, b45);
                c34 = vfmsq_laneq_f64::<0>(c34, a3, b45);
                c05 = vfmsq_laneq_f64::<1>(c05, a0, b45);
                c15 = vfmsq_laneq_f64::<1>(c15, a1, b45);
                c25 = vfmsq_laneq_f64::<1>(c25, a2, b45);
                c35 = vfmsq_laneq_f64::<1>(c35, a3, b45);

                ap = ap.add(MR_NEON_F64);
                bp = bp.add(NR_NEON_F64);
            }};
        }

        let mut p = kc;
        while p >= 4 {
            step_f64!();
            step_f64!();
            step_f64!();
            step_f64!();
            p -= 4;
        }
        while p > 0 {
            step_f64!();
            p -= 1;
        }

        vst1q_f64(c0, c00);
        vst1q_f64(c0.add(2), c10);
        vst1q_f64(c0.add(4), c20);
        vst1q_f64(c0.add(6), c30);

        vst1q_f64(c1, c01);
        vst1q_f64(c1.add(2), c11);
        vst1q_f64(c1.add(4), c21);
        vst1q_f64(c1.add(6), c31);

        vst1q_f64(c2, c02);
        vst1q_f64(c2.add(2), c12);
        vst1q_f64(c2.add(4), c22);
        vst1q_f64(c2.add(6), c32);

        vst1q_f64(c3, c03);
        vst1q_f64(c3.add(2), c13);
        vst1q_f64(c3.add(4), c23);
        vst1q_f64(c3.add(6), c33);

        vst1q_f64(c4, c04);
        vst1q_f64(c4.add(2), c14);
        vst1q_f64(c4.add(4), c24);
        vst1q_f64(c4.add(6), c34);

        vst1q_f64(c5, c05);
        vst1q_f64(c5.add(2), c15);
        vst1q_f64(c5.add(4), c25);
        vst1q_f64(c5.add(6), c35);
    }
}

#[target_feature(enable = "neon")]
unsafe fn uk_12x8_full_f32(
    kc: usize,
    mut ap: *const f32,
    mut bp: *const f32,
    c: *mut f32,
    ldc: usize,
) {
    unsafe {
        let c0 = c;
        let c1 = c.add(ldc);
        let c2 = c.add(2 * ldc);
        let c3 = c.add(3 * ldc);
        let c4 = c.add(4 * ldc);
        let c5 = c.add(5 * ldc);
        let c6 = c.add(6 * ldc);
        let c7 = c.add(7 * ldc);

        let mut c00 = vld1q_f32(c0);
        let mut c10 = vld1q_f32(c0.add(4));
        let mut c20 = vld1q_f32(c0.add(8));

        let mut c01 = vld1q_f32(c1);
        let mut c11 = vld1q_f32(c1.add(4));
        let mut c21 = vld1q_f32(c1.add(8));

        let mut c02 = vld1q_f32(c2);
        let mut c12 = vld1q_f32(c2.add(4));
        let mut c22 = vld1q_f32(c2.add(8));

        let mut c03 = vld1q_f32(c3);
        let mut c13 = vld1q_f32(c3.add(4));
        let mut c23 = vld1q_f32(c3.add(8));

        let mut c04 = vld1q_f32(c4);
        let mut c14 = vld1q_f32(c4.add(4));
        let mut c24 = vld1q_f32(c4.add(8));

        let mut c05 = vld1q_f32(c5);
        let mut c15 = vld1q_f32(c5.add(4));
        let mut c25 = vld1q_f32(c5.add(8));

        let mut c06 = vld1q_f32(c6);
        let mut c16 = vld1q_f32(c6.add(4));
        let mut c26 = vld1q_f32(c6.add(8));

        let mut c07 = vld1q_f32(c7);
        let mut c17 = vld1q_f32(c7.add(4));
        let mut c27 = vld1q_f32(c7.add(8));

        macro_rules! step_f32 {
            () => {{
                let a0 = vld1q_f32(ap);
                let a1 = vld1q_f32(ap.add(4));
                let a2 = vld1q_f32(ap.add(8));

                let b03 = vld1q_f32(bp);
                c00 = vfmsq_laneq_f32::<0>(c00, a0, b03);
                c10 = vfmsq_laneq_f32::<0>(c10, a1, b03);
                c20 = vfmsq_laneq_f32::<0>(c20, a2, b03);
                c01 = vfmsq_laneq_f32::<1>(c01, a0, b03);
                c11 = vfmsq_laneq_f32::<1>(c11, a1, b03);
                c21 = vfmsq_laneq_f32::<1>(c21, a2, b03);
                c02 = vfmsq_laneq_f32::<2>(c02, a0, b03);
                c12 = vfmsq_laneq_f32::<2>(c12, a1, b03);
                c22 = vfmsq_laneq_f32::<2>(c22, a2, b03);
                c03 = vfmsq_laneq_f32::<3>(c03, a0, b03);
                c13 = vfmsq_laneq_f32::<3>(c13, a1, b03);
                c23 = vfmsq_laneq_f32::<3>(c23, a2, b03);

                let b47 = vld1q_f32(bp.add(4));
                c04 = vfmsq_laneq_f32::<0>(c04, a0, b47);
                c14 = vfmsq_laneq_f32::<0>(c14, a1, b47);
                c24 = vfmsq_laneq_f32::<0>(c24, a2, b47);
                c05 = vfmsq_laneq_f32::<1>(c05, a0, b47);
                c15 = vfmsq_laneq_f32::<1>(c15, a1, b47);
                c25 = vfmsq_laneq_f32::<1>(c25, a2, b47);
                c06 = vfmsq_laneq_f32::<2>(c06, a0, b47);
                c16 = vfmsq_laneq_f32::<2>(c16, a1, b47);
                c26 = vfmsq_laneq_f32::<2>(c26, a2, b47);
                c07 = vfmsq_laneq_f32::<3>(c07, a0, b47);
                c17 = vfmsq_laneq_f32::<3>(c17, a1, b47);
                c27 = vfmsq_laneq_f32::<3>(c27, a2, b47);

                ap = ap.add(MR_NEON_F32);
                bp = bp.add(NR_NEON_F32);
            }};
        }

        let mut p = kc;
        while p >= 4 {
            step_f32!();
            step_f32!();
            step_f32!();
            step_f32!();
            p -= 4;
        }
        while p > 0 {
            step_f32!();
            p -= 1;
        }

        vst1q_f32(c0, c00);
        vst1q_f32(c0.add(4), c10);
        vst1q_f32(c0.add(8), c20);

        vst1q_f32(c1, c01);
        vst1q_f32(c1.add(4), c11);
        vst1q_f32(c1.add(8), c21);

        vst1q_f32(c2, c02);
        vst1q_f32(c2.add(4), c12);
        vst1q_f32(c2.add(8), c22);

        vst1q_f32(c3, c03);
        vst1q_f32(c3.add(4), c13);
        vst1q_f32(c3.add(8), c23);

        vst1q_f32(c4, c04);
        vst1q_f32(c4.add(4), c14);
        vst1q_f32(c4.add(8), c24);

        vst1q_f32(c5, c05);
        vst1q_f32(c5.add(4), c15);
        vst1q_f32(c5.add(8), c25);

        vst1q_f32(c6, c06);
        vst1q_f32(c6.add(4), c16);
        vst1q_f32(c6.add(8), c26);

        vst1q_f32(c7, c07);
        vst1q_f32(c7.add(4), c17);
        vst1q_f32(c7.add(8), c27);
    }
}

#[cfg(test)]
mod tests {
    use crate::kernel::{SimdLevel, active_simd_level};

    #[test]
    fn neon_fp32_strided_tails_and_lower_mask() {
        if !std::arch::is_aarch64_feature_detected!("neon") {
            return;
        }
        assert_eq!(active_simd_level(), SimdLevel::Neon);
        for (m, n, k, lower) in [(7, 7, 2, true), (31, 39, 257, false), (199, 199, 263, true)] {
            let (lda, ldb, ldc) = (m + 3, n + 5, m + 7);
            let make = |n: usize| {
                (0..n + 1)
                    .map(|p| ((p * 17) % 19) as f32 - 9.)
                    .collect::<Vec<_>>()
            };
            let a = make(k * lda);
            let b = make(k * ldb);
            let mut c = make(n * ldc);
            let mut want = c.clone();
            for j in 0..n {
                for i in (if lower { j } else { 0 })..m {
                    for p in 0..k {
                        want[1 + i + j * ldc] -= a[1 + i + p * lda] * b[1 + j + p * ldb];
                    }
                }
            }
            // SAFETY: NEON availability was checked above, inputs have
            // complete strides and the exclusive output includes padding.
            unsafe {
                let update = if lower {
                    super::update32::<true>
                } else {
                    super::update32::<false>
                };
                update(
                    m,
                    n,
                    k,
                    a[1..].as_ptr(),
                    lda,
                    b[1..].as_ptr(),
                    ldb,
                    c[1..].as_mut_ptr(),
                    ldc,
                );
            }
            // Integral products and sums are exact. Include every padding
            // cell and every untouched upper entry in the comparison.
            assert_eq!(c, want);
        }
    }
}
