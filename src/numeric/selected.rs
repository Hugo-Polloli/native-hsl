//! Block Takahashi recurrence on the *numeric* elimination tree.
//!
//! The update rows of a child, including delayed columns, form a clique in
//! its parent's inverse front. Only this clique travels down the tree. Each
//! pivot column is emitted once, in the front where it was actually eliminated.

mod refine;

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use super::Panel;
use crate::kernel::gemm_avx512::{
    gemm_nt_lower_sub, gemm_nt_lower_sub_par, gemm_nt_rect_sub, gemm_nt_rect_sub_par, simd_axpy_sub,
};
use crate::parallel::dag_pool::DagThreadPool;
use crate::{NumericFactor, SolverError, SymCscMatrix, SymbolicAnalysis};

const BLOCK: usize = 128;
const PAR_WORK: f64 = 2.0e6;

type Result<T> = std::result::Result<T, SolverError>;

fn reserve<T>(v: &mut Vec<T>, count: usize) -> Result<()> {
    v.try_reserve(count)
        .map_err(|_| SolverError::OutOfMemory("allocating selected inverse storage".into()))
}

fn resized<T: Default + Clone>(v: &mut Vec<T>, len: usize) -> Result<()> {
    if len > v.capacity() && len.saturating_mul(size_of::<T>()) >= 1024 * 1024 {
        // No contents survive resizing these scratch arrays. Avoid
        // geometric over-allocation and copying a discarded old front.
        *v = Vec::new();
        v.try_reserve_exact(len)
            .map_err(|_| SolverError::OutOfMemory("allocating selected inverse front".into()))?;
    } else {
        reserve(v, len.saturating_sub(v.len()))?;
    }
    v.resize(len, T::default());
    Ok(())
}

fn numerical_error() -> SolverError {
    SolverError::NumericFailure("non-finite selected inverse or invalid diagonal block".into())
}

fn inverse_pair(x: f64, y: f64, t: f64) -> Result<(f64, f64, f64)> {
    crate::kernel::pair::Pair::new(x, y, t)
        .and_then(|block| block.inverse())
        .ok_or_else(numerical_error)
}

// A pivot partner is structurally in the lower panel even though L[j+1,j]
// is zero. Scale the block before forming the determinant, including when
// the diagonal is zero or both off-diagonal entries are near f64::MAX.
fn init_diagonal(a: &Panel<'_>, z: &mut [f64]) -> Result<()> {
    let mut j = 0;
    while j < a.d.len() {
        let start = j * (a.m + 1);
        match a.kind[j] {
            1 => {
                z[start] = a.d[j].recip();
                if !z[start].is_finite() {
                    return Err(numerical_error());
                }
                j += 1;
            }
            2 if a.kind.get(j + 1) == Some(&-2) => {
                let (x, y, t) = (a.d[j], a.sub[j], a.d[j + 1]);
                let (aa, ab, bb) = inverse_pair(x, y, t)?;
                z[start] = aa;
                z[start + 1] = ab;
                z[start + a.m + 1] = bb;
                j += 2;
            }
            0 => return Err(SolverError::SingularMatrix { zero_pivots: 1 }),
            _ => return Err(numerical_error()),
        }
    }
    Ok(())
}

// Pack a block of b columns into b-by-r column-major form. Keep a small
// group of source columns live to avoid conflict misses at power-of-two strides.
fn transpose_panel(src: &[f64], stride: usize, r: usize, b: usize, dst: &mut [f64]) {
    for jj in (0..b).step_by(8) {
        let end = (jj + 8).min(b);
        for i in 0..r {
            for j in jj..end {
                dst[i * b + j] = src[j * stride + i];
            }
        }
    }
}

// For P = lo..hi, T = hi..m the trailing inverse Z_TT is already known.
// Form Z_TP = -Z_TT L_TP inv(L_PP), then seed the lower triangle of
// the small recurrence with D_P^-1 - Z_TP^T L_TP.
fn block_update(
    a: &Panel<'_>,
    z: &mut [f64],
    lo: usize,
    hi: usize,
    lt: &mut Vec<f64>,
    zt: &mut Vec<f64>,
    pool: Option<&DagThreadPool>,
) -> Result<()> {
    let m = a.m;
    let r = m - hi;
    let b = hi - lo;
    if r == 0 {
        return Ok(());
    }
    if lt.len() < r * b {
        resized(lt, m * b)?;
    }
    if zt.len() < (r * b).max(b * b) {
        resized(zt, m * b)?;
    }
    let (left, trailing) = z.split_at_mut(hi * m);
    let block = &mut left[lo * m..];
    transpose_panel(&a.l[lo * m + hi..], m, r, b, lt);
    if let Some(pool) = pool.filter(|_| r.saturating_mul(r).saturating_mul(b) >= 2_000_000) {
        gemm_nt_rect_sub_par(
            r,
            b,
            r,
            &trailing[hi..],
            m,
            lt,
            b,
            &mut block[hi..],
            m,
            pool,
        );
    } else {
        gemm_nt_rect_sub(r, b, r, &trailing[hi..], m, lt, b, &mut block[hi..], m);
    }
    // Solve X L_PP = -Z_TT L_TP from the right. Reduce the known
    // columns with one matrix product, then finish the small diagonal
    // tile in row strips that fit comfortably in private cache.
    let mut end = b;
    while end > 0 {
        let start = end.saturating_sub(if b <= 64 { b } else { 32 });
        let width = end - start;
        if end < b {
            let rem = b - end;
            let (left, right) = block.split_at_mut(end * m);
            let dst = &mut left[start * m + hi..];
            let sub = &a.l[(lo + start) * m + lo + end..];
            transpose_panel(sub, m, rem, width, zt);
            if let Some(pool) = pool.filter(|_| r * rem * width >= 2_000_000) {
                gemm_nt_rect_sub_par(r, width, rem, &right[hi..], m, zt, width, dst, m, pool);
            } else {
                gemm_nt_rect_sub(r, width, rem, &right[hi..], m, zt, width, dst, m);
            }
        }
        let strip = if r <= 512 || width <= 8 { r } else { 128 };
        for i in (0..r).step_by(strip) {
            let rows = (r - i).min(strip);
            for j in (start..end).rev() {
                let (left, right) = block.split_at_mut((j + 1) * m);
                let from = j * m + hi + i;
                let dst = &mut left[from..from + rows];
                for q in j + 1..end {
                    let src = (q - j - 1) * m + hi + i;
                    simd_axpy_sub(dst, &right[src..src + rows], a.l[(lo + j) * m + lo + q]);
                }
            }
        }
        end = start;
    }
    transpose_panel(&block[hi..], m, r, b, zt);
    if let Some(pool) = pool.filter(|_| r * b * b >= 2_000_000) {
        gemm_nt_lower_sub_par(b, r, zt, b, lt, b, &mut block[lo..], m, pool);
    } else {
        gemm_nt_lower_sub(b, r, zt, b, lt, b, &mut block[lo..], m);
    }
    // The product above already needed Z_TP transposed. Reuse those
    // contiguous rows instead of walking the entire front at stride m.
    for j in 0..r {
        trailing[j * m + lo..j * m + hi].copy_from_slice(&zt[j * b..(j + 1) * b]);
    }
    Ok(())
}

// Below and on the block diagonal, Z L = L^-T D^-1 reduces to a
// backward recurrence. A 2x2 pivot has L[j+1,j] = 0, so its lower
// off-diagonal follows the same recurrence with the seed from D^-1.
fn finish_block(a: &Panel<'_>, z: &mut [f64], lo: usize, hi: usize, stop: usize) {
    let m = a.m;
    for j in (lo..stop).rev() {
        let (cols, tail) = z.split_at_mut((j + 1) * m);
        let col = &mut cols[j * m..];
        let l = &a.l[j * m..(j + 1) * m];
        for q in j + 1..hi {
            let src = (q - j - 1) * m;
            let x = l[q];
            if hi - j > 12 {
                simd_axpy_sub(&mut col[j + 1..hi], &tail[src + j + 1..src + hi], x);
            } else {
                for i in j + 1..hi {
                    col[i] -= tail[src + i] * x;
                }
            }
        }
        let mut d = col[j];
        for i in j + 1..hi {
            d -= col[i] * l[i];
        }
        col[j] = d;
        for i in j + 1..hi {
            tail[(i - j - 1) * m + j] = col[i];
        }
    }
}

#[derive(Default)]
struct Workspace {
    inverse: Vec<f64>,
    lt: Vec<f64>,
    zt: Vec<f64>,
    position: Vec<usize>,
    gather: Vec<usize>,
    mapped: Option<usize>,
}

struct Task {
    node: usize,
    parent: Option<Arc<Vec<f64>>>,
}

// The determinant lemma gives the distance to singularity under a
// perturbation of one entry as 1/|Zij|. Perturbing its mirror as well
// gives the determinant ratio (1+t Zij)^2 - t^2 Zii Zjj. Its nearest
// real root can be closer when Zii Zjj >= 0. Keep the single-entry
// bound even for opposite signs, as roundoff can split a double root.
// Work in scaled coordinates since diagonal congruence leaves the
// relative distances unchanged. This catches a rounding residue that
// propagates past an otherwise stable pivot into a later Schur update.
struct Sensitivity<'a> {
    matrix: &'a SymCscMatrix,
    limit: f64,
    screen: f64,
}

impl<'a> Sensitivity<'a> {
    fn new(matrix: &'a SymCscMatrix, fac: &NumericFactor, tol: f64) -> Self {
        let limit = crate::kernel::dense_ldlt::cancel_scale_from_tol(tol).recip();
        // Both terms of the response are bounded by the largest
        // magnitude on the current inverse panel. Avoid looking up
        // entries in the original matrix unless rank could be lost.
        let mut peak = 0.0_f64;
        if limit.is_finite() {
            for j in 0..matrix.n {
                for p in matrix.col_ptr[j]..matrix.col_ptr[j + 1] {
                    let i = matrix.row_idx[p];
                    let v = scaled(matrix.values[p].abs(), fac.scale[i], fac.scale[j])
                        .unwrap_or(f64::INFINITY);
                    peak = peak.max(v);
                }
            }
        }
        Self {
            matrix,
            limit,
            screen: 0.25 * limit / peak,
        }
    }

    fn verify(&self, tree: &Tree<'_>, panel: &Panel<'_>, z: &[f64]) -> Result<()> {
        let m = panel.m;
        let k = panel.d.len();
        if z[..k * m].iter().all(|v| v.abs() < self.screen)
            && (k..m).all(|i| z[i * (m + 1)].abs() < self.screen)
        {
            return Ok(());
        }
        let a = self.matrix;
        let scale = &tree.fac.scale;
        for j in 0..k {
            let d = z[j * (m + 1)];
            let c = tree.sym.perm[panel.row(j)];
            for i in j..m {
                let v = z[j * m + i];
                if !v.is_finite() {
                    return Err(numerical_error());
                }
                let e = z[i * (m + 1)];
                if d.abs().max(e.abs()).max(v.abs()) < self.screen {
                    continue;
                }
                let r = tree.sym.perm[panel.row(i)];
                let (u, w) = (c.min(r), c.max(r));
                let start = a.col_ptr[u];
                let Ok(p) = a.row_idx[start..a.col_ptr[u + 1]].binary_search(&w) else {
                    continue;
                };
                let coeff = scaled(a.values[start + p], scale[u], scale[w])?.abs();
                let mut response = coeff * v.abs();
                if i != j && (d == 0. || e == 0. || d.is_sign_positive() == e.is_sign_positive()) {
                    response += coeff * (d.abs().sqrt() * e.abs().sqrt());
                }
                if response >= self.limit {
                    return Err(SolverError::NumericFailure(format!(
                        "inverse unresolved within coefficient roundoff at ({u}, {w})"
                    )));
                }
            }
        }
        Ok(())
    }
}

struct Tree<'a> {
    sensitivity: Sensitivity<'a>,
    fac: &'a NumericFactor,
    sym: &'a SymbolicAnalysis,
    work: std::borrow::Cow<'a, [f64]>,
}

impl<'a> Tree<'a> {
    fn new(
        fac: &'a NumericFactor,
        sym: &'a SymbolicAnalysis,
        matrix: &'a SymCscMatrix,
        tol: f64,
    ) -> Result<Self> {
        use std::borrow::Cow;
        let work = if fac.stats.num_delayed_pivots == 0 {
            Cow::Borrowed(sym.subtree_flops.as_slice())
        } else {
            // Moving pivots to ancestors changes both the panel widths
            // and the cliques. Use the actual cubic work of each panel.
            let mut work = Vec::new();
            resized(&mut work, sym.num_supernodes())?;
            for (s, &p) in sym.sn_parent.iter().enumerate() {
                let a = Panel::new(fac, s);
                let m = a.m as f64;
                let k = a.d.len() as f64;
                let u = m - k;
                work[s] += k * (m * m + m * u + u * u) / 3. + u * u;
                if p >= 0 {
                    work[p as usize] += work[s];
                }
            }
            Cow::Owned(work)
        };
        Ok(Self {
            fac,
            sym,
            work,
            sensitivity: Sensitivity::new(matrix, fac, tol),
        })
    }

    fn visit(
        &self,
        task: Task,
        stack: &mut Vec<Task>,
        ws: &mut Workspace,
        emit: &impl Fn(&Panel<'_>, &[f64]) -> Result<()>,
        pool: Option<&DagThreadPool>,
    ) -> Result<()> {
        let s = task.node;
        let a = Panel::new(self.fac, s);
        let m = a.m;
        let k = a.d.len();
        let size = m
            .checked_mul(m)
            .ok_or_else(|| SolverError::OutOfMemory("inverse front size overflow".into()))?;
        resized(&mut ws.inverse, size)?;
        let z = &mut ws.inverse;
        z[..k * m].fill(0.0);
        if k < m {
            let parent = task.parent.as_ref().ok_or_else(|| {
                SolverError::InternalError("root has uneliminated columns".into())
            })?;
            let p = self.sym.sn_parent[s] as usize;
            let f = Panel::new(self.fac, p);
            if ws.mapped != Some(p) {
                resized(&mut ws.position, self.fac.n)?;
                for i in 0..f.m {
                    ws.position[f.row(i)] = i;
                }
                ws.mapped = Some(p);
            }
            resized(&mut ws.gather, m - k)?;
            for i in k..m {
                let r = a.row(i);
                let pos = ws.position[r];
                if pos >= f.m || f.row(pos) != r {
                    return Err(SolverError::InternalError(
                        "inverse clique missing from parent".into(),
                    ));
                }
                ws.gather[i - k] = pos;
            }
            let contiguous = ws.gather.windows(2).all(|p| p[0] + 1 == p[1]);
            for (j, &pj) in ws.gather.iter().enumerate() {
                let src = &parent[pj * f.m..(pj + 1) * f.m];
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
        // Release the incoming front as soon as the last child has gathered.
        let spare = task.parent.and_then(Arc::into_inner);
        init_diagonal(&a, z)?;
        if m <= 24 {
            finish_block(&a, z, 0, m, k);
        } else {
            let mut hi = k;
            while hi > 0 {
                let mut lo = hi.saturating_sub(if m < 512 { 64 } else { BLOCK });
                if a.kind[lo] == -2 {
                    lo -= 1;
                }
                block_update(&a, z, lo, hi, &mut ws.lt, &mut ws.zt, pool)?;
                finish_block(&a, z, lo, hi, hi);
                hi = lo;
            }
        }
        if k != 0 {
            self.sensitivity.verify(self, &a, z)?;
            emit(&a, z)?;
        }
        let children = self.sym.sn_children_of(s);
        if !children.is_empty() {
            let parent = Arc::new(std::mem::replace(z, spare.unwrap_or_default()));
            // Process smaller branches first, so that the last child of a
            // long spine can reuse the parent's allocation immediately.
            let start = stack.len();
            for &node in children {
                stack.push(Task {
                    node,
                    parent: Some(Arc::clone(&parent)),
                });
            }
            if children.len() > 1 {
                let largest = (start..stack.len())
                    .max_by(|&i, &j| self.work[stack[i].node].total_cmp(&self.work[stack[j].node]))
                    .unwrap();
                stack.swap(start, largest);
            }
        }
        Ok(())
    }

    fn traverse(
        &self,
        pool: &DagThreadPool,
        emit: impl Fn(&Panel<'_>, &[f64]) -> Result<()> + Sync,
    ) -> Result<()> {
        let mut stack: Vec<Task> = self
            .sym
            .sn_parent
            .iter()
            .enumerate()
            .filter(|&(_, p)| *p < 0)
            .map(|(node, _)| Task { node, parent: None })
            .collect();
        let mut ws = Workspace::default();
        let threads = pool.num_threads();
        let cost = |t: &Task| self.work[t.node];
        let work: f64 = stack.iter().map(cost).sum();
        if threads <= 1 || work < PAR_WORK {
            while let Some(task) = stack.pop() {
                self.visit(task, &mut stack, &mut ws, &emit, None)?;
            }
            return Ok(());
        }
        // Split every branch larger than one worker's share, even when a
        // separator has many tiny children. Use the pool for large ancestors.
        let mut ready: Vec<Task> = Vec::new();
        // A deep separator chain can flush once per level. Reuse the
        // O(n) row-index maps across flushes, but release local dense
        // buffers when a worker finishes its branch.
        let positions: Vec<_> = (0..threads).map(|_| Mutex::new(Vec::new())).collect();
        let mut queued_bytes = 0usize;
        let budget = work / threads as f64;
        while let Some(task) = stack.pop() {
            if cost(&task) > budget {
                // Smaller siblings precede each large child on the DFS
                // stack. Consume them now. Queuing them across levels
                // would pin a full inverse front for every ancestor.
                if queued_bytes >= 8 * 1024 * 1024 {
                    self.run_branches(&mut ready, pool, &emit, &mut ws, &positions)?;
                    queued_bytes = 0;
                }
                self.visit(task, &mut stack, &mut ws, &emit, Some(pool))?;
            } else {
                if let Some(parent) = &task.parent
                    && !ready
                        .last()
                        .and_then(|t| t.parent.as_ref())
                        .is_some_and(|last| Arc::ptr_eq(last, parent))
                {
                    queued_bytes =
                        queued_bytes.saturating_add(parent.capacity() * size_of::<f64>());
                }
                ready.push(task);
            }
        }
        self.run_branches(&mut ready, pool, &emit, &mut ws, &positions)
    }

    fn run_branches(
        &self,
        ready: &mut Vec<Task>,
        pool: &DagThreadPool,
        emit: &(impl Fn(&Panel<'_>, &[f64]) -> Result<()> + Sync),
        ws: &mut Workspace,
        positions: &[Mutex<Vec<usize>>],
    ) -> Result<()> {
        if ready.is_empty() {
            return Ok(());
        }
        let cost = |t: &Task| self.work[t.node];
        if ready.len() == 1 || ready.iter().map(cost).sum::<f64>() < PAR_WORK / 8. {
            while let Some(t) = ready.pop() {
                self.visit(t, ready, ws, emit, Some(pool))?;
            }
            return Ok(());
        }
        let workers = pool.num_threads().min(ready.len());
        ready.sort_unstable_by(|a, b| cost(a).total_cmp(&cost(b)));
        // Move each task into its worker. No scheduler reference may keep a
        // parent separator live after the last child's gather.
        let queue = Mutex::new(ready);
        let error = OnceLock::new();
        let cancelled = AtomicBool::new(false);
        // The large-ancestor scratch is idle while the workers run.
        // Recycle its map for worker zero and avoid retaining a second
        // large front at the same time as all the branch workspaces.
        *positions[0].lock().unwrap() = std::mem::take(&mut ws.position);
        *ws = Workspace::default();
        pool.parallel_for(workers, |worker| {
            let mut map = positions[worker].lock().unwrap();
            let mut ws = Workspace {
                position: std::mem::take(&mut *map),
                ..Workspace::default()
            };
            let mut pending = Vec::new();
            while !cancelled.load(Ordering::Relaxed) {
                let task = pending.pop().or_else(|| queue.lock().unwrap().pop());
                let Some(task) = task else { break };
                if let Err(e) = self.visit(task, &mut pending, &mut ws, emit, None) {
                    let _ = error.set(e);
                    cancelled.store(true, Ordering::Relaxed);
                    break;
                }
            }
            *map = ws.position;
        });
        ws.position = std::mem::take(&mut *positions[0].lock().unwrap());
        error.into_inner().map_or(Ok(()), Err)
    }
}

fn scaled(v: f64, a: f64, b: f64) -> Result<f64> {
    let first = v * a;
    // With opposing scales, the first product alone can overflow or lose
    // precision to gradual underflow. Group the opposing factors instead.
    let x = if first.is_normal() || v == 0.0 {
        first * b
    } else if (a < 1.0) != (b < 1.0) {
        v * (a * b)
    } else {
        first * b
    };
    if x.is_finite() {
        Ok(x)
    } else {
        Err(numerical_error())
    }
}

pub(crate) fn diagonal(
    fac: &NumericFactor,
    sym: &SymbolicAnalysis,
    matrix: &SymCscMatrix,
    tol: f64,
    steps: usize,
    pool: &DagThreadPool,
) -> Result<Vec<f64>> {
    let tree = Tree::new(fac, sym, matrix, tol)?;
    let mut diag = Vec::new();
    reserve(&mut diag, fac.n)?;
    diag.resize_with(fac.n, || AtomicU64::new(0));
    tree.traverse(pool, |a, z| {
        for j in 0..a.d.len() {
            let col = &z[j * a.m..(j + 1) * a.m];
            let c = sym.perm[a.row(j)];
            let value = scaled(col[j], fac.scale[c], fac.scale[c])?;
            diag[c].store(value.to_bits(), Ordering::Relaxed);
        }
        Ok(())
    })?;
    drop(tree);
    let mut result: Vec<f64> = diag
        .into_iter()
        .map(|d| f64::from_bits(d.into_inner()))
        .collect();
    if let Some(update) = refine::Correction::build(fac, sym, matrix, steps, |i| result[i]) {
        for (i, d) in result.iter_mut().enumerate() {
            *d += update.delta(i, i);
        }
    }
    Ok(result)
}

// Each numeric panel owns different entries, but many panels may contribute
// to one original-order column. Lock once per contributing panel row. This
// writes directly to the result without staging another nnz(L) doubles.
struct Column<'a> {
    rows: &'a mut [usize],
    values: &'a mut [f64],
    len: usize,
}

impl Column<'_> {
    fn sort(&mut self, scratch: &mut Vec<(usize, f64)>) -> Result<()> {
        if self.len != self.rows.len() {
            return Err(SolverError::InternalError(
                "incomplete inverse column".into(),
            ));
        }
        if self.rows.is_sorted() {
            return Ok(());
        }
        scratch.clear();
        reserve(scratch, self.len)?;
        scratch.extend(self.rows.iter().copied().zip(self.values.iter().copied()));
        scratch.sort_unstable_by_key(|&(r, _)| r);
        for (i, &(r, v)) in scratch.iter().enumerate() {
            self.rows[i] = r;
            self.values[i] = v;
        }
        Ok(())
    }
}

pub(crate) fn sparse(
    fac: &NumericFactor,
    sym: &SymbolicAnalysis,
    matrix: &SymCscMatrix,
    tol: f64,
    steps: usize,
    pool: &DagThreadPool,
) -> Result<SymCscMatrix> {
    let tree = Tree::new(fac, sym, matrix, tol)?;
    let mut col_ptr = Vec::<usize>::new();
    resized(&mut col_ptr, fac.n + 1)?;
    for s in 0..sym.num_supernodes() {
        let a = Panel::new(fac, s);
        for j in 0..a.d.len() {
            let c = sym.perm[a.row(j)];
            for i in j..a.m {
                col_ptr[c.min(sym.perm[a.row(i)]) + 1] += 1;
            }
        }
    }
    for j in 0..fac.n {
        col_ptr[j + 1] += col_ptr[j];
    }
    let nnz = col_ptr[fac.n];
    let mut row_idx = Vec::new();
    let mut values = Vec::new();
    resized(&mut row_idx, nnz)?;
    resized(&mut values, nnz)?;
    let mut columns = Vec::new();
    reserve(&mut columns, fac.n)?;
    let mut rows = row_idx.as_mut_slice();
    let mut data = values.as_mut_slice();
    for p in col_ptr.windows(2) {
        let count = p[1] - p[0];
        let (r, remaining_rows) = rows.split_at_mut(count);
        let (v, remaining_data) = data.split_at_mut(count);
        columns.push(Mutex::new(Column {
            rows: r,
            values: v,
            len: 0,
        }));
        rows = remaining_rows;
        data = remaining_data;
    }
    tree.traverse(pool, |a, z| {
        let k = a.d.len();
        for i in 0..a.m {
            let c = sym.perm[a.row(i)];
            // A pivot is incident to the whole front. An update row
            // contributes only its edges to this front's pivots.
            let stop = if i < k { a.m } else { k };
            let mut col = columns[c].lock().unwrap();
            let mut p = col.len;
            for (j, &v) in z[i * a.m..i * a.m + stop].iter().enumerate() {
                let r = sym.perm[a.row(j)];
                if r >= c {
                    col.rows[p] = r;
                    col.values[p] = scaled(v, fac.scale[c], fac.scale[r])?;
                    p += 1;
                }
            }
            col.len = p;
        }
        Ok(())
    })?;
    if nnz >= 64 * 1024 && pool.num_threads() > 1 {
        let workers = pool.num_threads().min(fac.n);
        let error = OnceLock::new();
        pool.parallel_for(workers, |w| {
            let mut scratch = Vec::new();
            for c in (w..fac.n).step_by(workers) {
                if let Err(e) = columns[c].lock().unwrap().sort(&mut scratch) {
                    let _ = error.set(e);
                    break;
                }
            }
        });
        if let Some(e) = error.into_inner() {
            return Err(e);
        }
    } else {
        let mut scratch = Vec::new();
        for column in &mut columns {
            column.get_mut().unwrap().sort(&mut scratch)?;
        }
    }
    drop(columns);
    drop(tree);
    if let Some(update) = refine::Correction::build(fac, sym, matrix, steps, |i| values[col_ptr[i]])
    {
        for j in 0..fac.n {
            for p in col_ptr[j]..col_ptr[j + 1] {
                values[p] += update.delta(row_idx[p], j);
            }
        }
    }
    Ok(SymCscMatrix {
        n: fac.n,
        col_ptr,
        row_idx,
        values,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn independent_row_scales_protect_extreme_pair_determinants() {
        for (x, y, t) in [
            (1e-200, 1e-50, 1e200),
            (1e200, 1e-50, 1e-200),
            (1e-280, 0., 1e280),
        ] {
            let (a, b, c) = inverse_pair(x, y, t).unwrap();
            assert!((a / t - 1.).abs() < 1e-14);
            assert!((c / x - 1.).abs() < 1e-14);
            if y != 0. {
                assert!((b / y + 1.).abs() < 1e-14);
            } else {
                assert_eq!(b, 0.);
            }
        }
    }
    #[test]
    fn opposing_equilibration_scales_preserve_entries() {
        for v in [1.0e-200, 1.0e200] {
            for (a, b) in [(1.0e-150, 1.0e150), (1.0e150, 1.0e-150)] {
                assert!((scaled(v, a, b).unwrap() / v - 1.0).abs() <= 2.0 * f64::EPSILON);
            }
        }
    }
}
