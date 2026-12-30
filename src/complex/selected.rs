//! Block Takahashi selected inversion for complex symmetric (`LDL^T`) and
//! Hermitian (`LDL^H`) multifrontal factorizations.
//!
//! Traverses the numeric elimination tree top-down, passing only the child's
//! separator clique (update rows + delayed columns) down from its parent's
//! inverse front. Dense block updates use the real 1m representation over the
//! crate's AVX-512 / AVX2 / NEON / scalar GEMM kernel.

use super::factor::{Block, Factor, Front, at};
use super::{C, ComplexCscMatrix, star};
use crate::kernel::gemm_avx512::gemm_nt_rect_sub;
use crate::numeric::multifrontal::packed_col_offset;
use crate::{SolverError, SymbolicAnalysis};

const BLOCK: usize = 96;
const KB: usize = 64;

type Result<T> = std::result::Result<T, SolverError>;

fn numerical_error() -> SolverError {
    SolverError::NumericFailure(
        "non-finite complex selected inverse or invalid diagonal block".into(),
    )
}

fn reserve<T>(v: &mut Vec<T>, count: usize) -> Result<()> {
    v.try_reserve(count)
        .map_err(|_| SolverError::OutOfMemory("allocating complex selected inverse storage".into()))
}

fn resized<T: Default + Clone>(v: &mut Vec<T>, len: usize) -> Result<()> {
    if len > v.capacity() && len.saturating_mul(size_of::<T>()) >= 1024 * 1024 {
        *v = Vec::new();
        v.try_reserve_exact(len).map_err(|_| {
            SolverError::OutOfMemory("allocating complex selected inverse front".into())
        })?;
    } else {
        reserve(v, len.saturating_sub(v.len()))?;
    }
    v.resize(len, T::default());
    Ok(())
}

// Compute C[0..m, 0..n] -= A[0..m, 0..k] * B[0..k, 0..n] in place, where C is
// column-major with complex column stride `ldc`. Uses the real 1m formulation
// over `gemm_nt_rect_sub` for larger products to engage AVX-512/AVX2/NEON.
fn cgemm_sub(
    m: usize,
    n: usize,
    k: usize,
    a_fn: impl Fn(usize, usize) -> C,
    b_fn: impl Fn(usize, usize) -> C,
    c: &mut [C],
    ldc: usize,
    a_1m: &mut Vec<f64>,
    b_1m: &mut Vec<f64>,
) -> Result<()> {
    if m == 0 || n == 0 || k == 0 {
        return Ok(());
    }
    debug_assert!(c.len() >= (n - 1) * ldc + m);
    if m.saturating_mul(n).saturating_mul(k) < 1024 {
        for j in 0..n {
            let col = &mut c[j * ldc..j * ldc + m];
            for p in 0..k {
                let bpj = b_fn(p, j);
                if bpj == C::ZERO {
                    continue;
                }
                for (i, dst) in col.iter_mut().enumerate() {
                    *dst -= a_fn(i, p) * bpj;
                }
            }
        }
        for j in 0..n {
            if c[j * ldc..j * ldc + m].iter().any(|v| !v.is_finite()) {
                return Err(numerical_error());
            }
        }
        return Ok(());
    }

    let kb_max = KB.min(k);
    let a_len = 4usize
        .checked_mul(m)
        .and_then(|v| v.checked_mul(kb_max))
        .ok_or_else(|| SolverError::OutOfMemory("complex 1m panel size overflow".into()))?;
    let b_len = 2usize
        .checked_mul(n)
        .and_then(|v| v.checked_mul(kb_max))
        .ok_or_else(|| SolverError::OutOfMemory("complex 1m panel size overflow".into()))?;
    if a_1m.len() < a_len {
        resized(a_1m, a_len)?;
    }
    if b_1m.len() < b_len {
        resized(b_1m, b_len)?;
    }

    // SAFETY: Complex64 is #[repr(C)] { re: f64, im: f64 } with size 16 and align 8.
    let c_real = unsafe { std::slice::from_raw_parts_mut(c.as_mut_ptr().cast::<f64>(), 2 * c.len()) };
    let lda_real = 2 * m;
    let ldc_real = 2 * ldc;

    for p0 in (0..k).step_by(KB) {
        let kb = (k - p0).min(KB);
        for p in 0..kb {
            let a_re_col = &mut a_1m[(2 * p) * lda_real..(2 * p + 1) * lda_real];
            for i in 0..m {
                let z = a_fn(i, p0 + p);
                a_re_col[2 * i] = z.re;
                a_re_col[2 * i + 1] = z.im;
            }
            let a_im_col = &mut a_1m[(2 * p + 1) * lda_real..(2 * p + 2) * lda_real];
            for i in 0..m {
                let z = a_fn(i, p0 + p);
                a_im_col[2 * i] = -z.im;
                a_im_col[2 * i + 1] = z.re;
            }
            let (b_re_col, b_im_col) =
                b_1m[(2 * p) * n..(2 * p + 2) * n].split_at_mut(n);
            for j in 0..n {
                let z = b_fn(p0 + p, j);
                b_re_col[j] = z.re;
                b_im_col[j] = z.im;
            }
        }
        gemm_nt_rect_sub(
            lda_real,
            n,
            2 * kb,
            &a_1m[..lda_real * 2 * kb],
            lda_real,
            &b_1m[..n * 2 * kb],
            n,
            c_real,
            ldc_real,
        );
    }

    for j in 0..n {
        if c[j * ldc..j * ldc + m].iter().any(|v| !v.is_finite()) {
            return Err(numerical_error());
        }
    }
    Ok(())
}

// Seed the lower triangle of each 1x1 or 2x2 pivot block with D_P^-1.
fn init_diagonal<const H: bool>(f: &Front, z: &mut [C]) -> Result<()> {
    let m = f.rows.len();
    let mut j = 0;
    for &block in &f.blocks {
        let start = j * (m + 1);
        match block {
            Block::One(d) => {
                let mut inv = d.recip();
                if H {
                    inv.im = 0.0;
                }
                if !inv.is_finite() {
                    return Err(numerical_error());
                }
                z[start] = inv;
                j += 1;
            }
            Block::Two(pair) => {
                let (mut d00, d10) = pair.solve::<H, false>(C::ONE, C::ZERO);
                let (_d01, mut d11) = pair.solve::<H, false>(C::ZERO, C::ONE);
                if H {
                    d00.im = 0.0;
                    d11.im = 0.0;
                }
                if !d00.is_finite() || !d10.is_finite() || !d11.is_finite() {
                    return Err(numerical_error());
                }
                z[start] = d00;
                z[start + 1] = d10;
                z[start + m + 1] = d11;
                j += 2;
            }
        }
    }
    debug_assert_eq!(j, f.nelim);
    Ok(())
}

#[derive(Default)]
struct Workspace {
    inverse: Vec<C>,
    a_1m: Vec<f64>,
    b_1m: Vec<f64>,
    position: Vec<usize>,
    gather: Vec<usize>,
    second: Vec<bool>,
    mapped: Option<usize>,
}

// For P = lo..hi and T = hi..m with Z_TT already computed:
// 1. Z_TP = -Z_TT * L_TP * L_PP^-1
// 2. Z_PP -= Z_TP^* * L_TP  (where ^* is ^T for symmetric, ^H for Hermitian)
// 3. Z_PT = Z_TP^*
fn block_update<const H: bool>(
    f: &Front,
    z: &mut [C],
    lo: usize,
    hi: usize,
    a_1m: &mut Vec<f64>,
    b_1m: &mut Vec<f64>,
) -> Result<()> {
    let m = f.rows.len();
    let r = m - hi;
    let b = hi - lo;
    if r == 0 || b == 0 {
        return Ok(());
    }
    let (left, trailing) = z.split_at_mut(hi * m);
    let block = &mut left[lo * m..];

    // Z_TP = -Z_TT * L_TP
    cgemm_sub(
        r,
        b,
        r,
        |i, p| trailing[p * m + hi + i],
        |p, j| f.panel[at(m, hi + p, lo + j)],
        &mut block[hi..],
        m,
        a_1m,
        b_1m,
    )?;

    // Solve Z_TP * L_PP = -Z_TT * L_TP from right to left.
    let mut end = b;
    while end > 0 {
        let start = end.saturating_sub(if b <= 32 { b } else { 32 });
        let width = end - start;
        if end < b {
            let rem = b - end;
            let (left_b, right_b) = block.split_at_mut(end * m);
            cgemm_sub(
                r,
                width,
                rem,
                |i, p| right_b[p * m + hi + i],
                |p, j| f.panel[at(m, lo + end + p, lo + start + j)],
                &mut left_b[start * m + hi..],
                m,
                a_1m,
                b_1m,
            )?;
        }
        for j in (start..end).rev() {
            let (left_j, right_j) = block.split_at_mut((j + 1) * m);
            let dst = &mut left_j[j * m + hi..j * m + m];
            let lcol = &f.panel[packed_col_offset(m, lo + j)..];
            for q in j + 1..end {
                let coeff = lcol[q - j];
                if coeff == C::ZERO {
                    continue;
                }
                let src = &right_j[(q - j - 1) * m + hi..(q - j - 1) * m + m];
                for (d, &s) in dst.iter_mut().zip(src) {
                    *d -= s * coeff;
                }
            }
            if dst.iter().any(|v| !v.is_finite()) {
                return Err(numerical_error());
            }
        }
        end = start;
    }

    // Mirror Z_PT = Z_TP^* into trailing columns first so Z_PP update reads
    // Z_PT with unit stride from a disjoint slice.
    for t in 0..r {
        let dst = &mut trailing[t * m + lo..t * m + hi];
        for (p, v) in dst.iter_mut().enumerate() {
            *v = star::<H>(block[p * m + hi + t]);
        }
    }

    // Z_PP -= Z_PT * L_TP = Z_TP^* * L_TP (lower triangle is read by finish_block;
    // upper triangle is overwritten by finish_block's mirror pass).
    cgemm_sub(
        b,
        b,
        r,
        |i, p| trailing[p * m + lo + i],
        |p, j| f.panel[at(m, hi + p, lo + j)],
        &mut block[lo..],
        m,
        a_1m,
        b_1m,
    )?;
    Ok(())
}

// Backward recurrence for Z * L = L^{-*} * D^{-1} on columns lo..stop within lo..hi.
// Every entry i >= j satisfies:
//   Z[i, j] = seed[i, j] - sum_{q=j+1..hi} Z[i, q] * L[q, j]
// For i = j, Z[j, q] = star(Z[q, j]), so:
//   Z[j, j] = seed[j, j] - sum_{i=j+1..hi} star(Z[i, j]) * L[i, j].
fn finish_block<const H: bool>(
    f: &Front,
    z: &mut [C],
    lo: usize,
    hi: usize,
    stop: usize,
) -> Result<()> {
    let m = f.rows.len();
    for j in (lo..stop).rev() {
        let (cols, tail) = z.split_at_mut((j + 1) * m);
        let col = &mut cols[j * m..];
        let lcol = &f.panel[packed_col_offset(m, j)..];
        for q in j + 1..hi {
            let x = lcol[q - j];
            if x == C::ZERO {
                continue;
            }
            let src = &tail[(q - j - 1) * m..];
            for i in j + 1..hi {
                col[i] -= src[i] * x;
            }
        }
        let mut d = col[j];
        for i in j + 1..hi {
            d -= star::<H>(col[i]) * lcol[i - j];
        }
        if H {
            d.im = 0.0;
        }
        if !d.is_finite() {
            return Err(numerical_error());
        }
        col[j] = d;
        for i in j + 1..hi {
            let v = col[i];
            if !v.is_finite() {
                return Err(numerical_error());
            }
            tail[(i - j - 1) * m + j] = star::<H>(v);
        }
    }
    Ok(())
}

struct Task {
    node: usize,
    parent: Option<std::rc::Rc<Vec<C>>>,
}

fn traverse<const H: bool>(
    fac: &Factor,
    sym: &SymbolicAnalysis,
    mut emit: impl FnMut(&Front, &[C]) -> Result<()>,
) -> Result<()> {
    use std::rc::Rc;

    let ns = sym.num_supernodes();
    if ns == 0 {
        return Ok(());
    }
    let mut work: Vec<f64> = Vec::new();
    resized(&mut work, ns)?;
    for (s, &p) in sym.sn_parent.iter().enumerate() {
        let f = &fac.fronts[s];
        let m = f.rows.len() as f64;
        let k = f.nelim as f64;
        let u = m - k;
        work[s] += k * (m * m + m * u + u * u) / 3.0 + u * u;
        if p >= 0 {
            work[p as usize] += work[s];
        }
    }

    let mut stack: Vec<Task> = sym
        .sn_parent
        .iter()
        .enumerate()
        .filter(|&(_, p)| *p < 0)
        .map(|(node, _)| Task { node, parent: None })
        .collect();
    let mut ws = Workspace::default();

    while let Some(task) = stack.pop() {
        let s = task.node;
        let f = &fac.fronts[s];
        let m = f.rows.len();
        let k = f.nelim;
        let size = m
            .checked_mul(m)
            .ok_or_else(|| SolverError::OutOfMemory("complex inverse front size overflow".into()))?;
        resized(&mut ws.inverse, size)?;
        let z = &mut ws.inverse;
        z[..k * m].fill(C::ZERO);

        if k < m {
            let parent = task.parent.as_ref().ok_or_else(|| {
                SolverError::InternalError("complex root front has uneliminated columns".into())
            })?;
            let p = sym.sn_parent[s] as usize;
            let pf = &fac.fronts[p];
            let pm = pf.rows.len();
            if ws.mapped != Some(p) {
                resized(&mut ws.position, fac.stats.n)?;
                for (i, &r) in pf.rows.iter().enumerate() {
                    ws.position[r] = i;
                }
                ws.mapped = Some(p);
            }
            resized(&mut ws.gather, m - k)?;
            for i in k..m {
                let r = f.rows[i];
                let pos = ws.position[r];
                if pos >= pm || pf.rows[pos] != r {
                    return Err(SolverError::InternalError(
                        "complex inverse clique missing from parent".into(),
                    ));
                }
                ws.gather[i - k] = pos;
            }
            let contiguous = ws.gather.windows(2).all(|w| w[0] + 1 == w[1]);
            for (j, &pj) in ws.gather.iter().enumerate() {
                let src = &parent[pj * pm..(pj + 1) * pm];
                let dst = &mut z[(k + j) * m + k..(k + j + 1) * m];
                if contiguous {
                    let first = ws.gather[0];
                    dst.copy_from_slice(&src[first..first + (m - k)]);
                } else {
                    for (v, &i) in dst.iter_mut().zip(&ws.gather) {
                        *v = src[i];
                    }
                }
            }
        }

        // Release parent inverse front as soon as its last child finishes gathering.
        let spare = task.parent.and_then(Rc::into_inner);
        init_diagonal::<H>(f, z)?;
        if m <= 24 {
            finish_block::<H>(f, z, 0, m, k)?;
        } else {
            ws.second.clear();
            ws.second.resize(k, false);
            let mut col = 0;
            for &blk in &f.blocks {
                if matches!(blk, Block::Two(_)) {
                    ws.second[col + 1] = true;
                }
                col += blk.width();
            }
            let mut hi = k;
            while hi > 0 {
                let mut lo = hi.saturating_sub(if m < 512 { 64 } else { BLOCK });
                if ws.second[lo] {
                    lo -= 1;
                }
                block_update::<H>(f, z, lo, hi, &mut ws.a_1m, &mut ws.b_1m)?;
                finish_block::<H>(f, z, lo, hi, hi)?;
                hi = lo;
            }
        }
        if k != 0 {
            emit(f, z)?;
        }

        let children = sym.sn_children_of(s);
        if !children.is_empty() {
            let parent = Rc::new(std::mem::replace(z, spare.unwrap_or_default()));
            let start = stack.len();
            for &node in children {
                stack.push(Task {
                    node,
                    parent: Some(Rc::clone(&parent)),
                });
            }
            // Process smaller branches first so the largest child reuses parent storage.
            if children.len() > 1 {
                let largest = (start..stack.len())
                    .max_by(|&i, &j| work[stack[i].node].total_cmp(&work[stack[j].node]))
                    .unwrap();
                stack.swap(start, largest);
            }
        }
    }
    Ok(())
}

fn scaled_complex(v: C, r: f64, c: f64) -> Result<C> {
    let out = v.scale(r, c);
    if out.is_finite() {
        Ok(out)
    } else {
        Err(numerical_error())
    }
}

pub(super) fn diagonal<const H: bool>(fac: &Factor, sym: &SymbolicAnalysis) -> Result<Vec<C>> {
    let n = fac.stats.n;
    let mut diag = Vec::new();
    resized(&mut diag, n)?;
    if n == 0 {
        return Ok(diag);
    }
    traverse::<H>(fac, sym, |f, z| {
        let m = f.rows.len();
        for j in 0..f.nelim {
            let c = sym.perm[f.rows[j]];
            let mut value = scaled_complex(z[j * m + j], fac.scale[c], fac.scale[c])?;
            if H {
                value.im = 0.0;
            }
            diag[c] = value;
        }
        Ok(())
    })?;
    Ok(diag)
}

pub(super) fn sparse<const H: bool>(
    fac: &Factor,
    sym: &SymbolicAnalysis,
) -> Result<ComplexCscMatrix> {
    let n = fac.stats.n;
    let mut col_ptr = Vec::<usize>::new();
    resized(&mut col_ptr, n + 1)?;
    if n == 0 {
        return Ok(ComplexCscMatrix {
            n: 0,
            col_ptr,
            row_idx: Vec::new(),
            values: Vec::new(),
        });
    }
    for f in &fac.fronts {
        let m = f.rows.len();
        for j in 0..f.nelim {
            let c = sym.perm[f.rows[j]];
            for i in j..m {
                col_ptr[c.min(sym.perm[f.rows[i]]) + 1] += 1;
            }
        }
    }
    for j in 0..n {
        col_ptr[j + 1] += col_ptr[j];
    }
    let nnz = col_ptr[n];
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    let mut cursor = Vec::new();
    resized(&mut row_idx, nnz)?;
    resized(&mut values, nnz)?;
    reserve(&mut cursor, n)?;
    cursor.extend_from_slice(&col_ptr[..n]);

    traverse::<H>(fac, sym, |f, z| {
        let m = f.rows.len();
        let k = f.nelim;
        for i in 0..m {
            let c = sym.perm[f.rows[i]];
            let stop = if i < k { m } else { k };
            let mut p = cursor[c];
            for (j, &v) in z[i * m..i * m + stop].iter().enumerate() {
                let r = sym.perm[f.rows[j]];
                if r >= c {
                    let mut val = scaled_complex(v, fac.scale[r], fac.scale[c])?;
                    if H && r == c {
                        val.im = 0.0;
                    }
                    row_idx[p] = r;
                    values[p] = val;
                    p += 1;
                }
            }
            cursor[c] = p;
        }
        Ok(())
    })?;

    let mut scratch: Vec<(usize, C)> = Vec::new();
    for j in 0..n {
        let start = col_ptr[j];
        let end = col_ptr[j + 1];
        if cursor[j] != end {
            return Err(SolverError::InternalError(
                "incomplete complex inverse column".into(),
            ));
        }
        let rows = &mut row_idx[start..end];
        let vals = &mut values[start..end];
        if !rows.is_sorted() {
            scratch.clear();
            reserve(&mut scratch, end - start)?;
            scratch.extend(rows.iter().copied().zip(vals.iter().copied()));
            scratch.sort_unstable_by_key(|&(r, _)| r);
            for (idx, &(r, v)) in scratch.iter().enumerate() {
                rows[idx] = r;
                vals[idx] = v;
            }
        }
    }

    Ok(ComplexCscMatrix {
        n,
        col_ptr,
        row_idx,
        values,
    })
}
