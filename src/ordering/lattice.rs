//! Geometric dissection for complete Cartesian 5-point and 7-point stencils.
//!
//! The signed sum of coordinates changes by exactly one on every edge.
//! Removing one integer level therefore separates the two open half-spaces.
//! Oblique cuts also shrink the interfaces inherited from earlier cuts.

use crate::SymCscMatrix;

#[derive(Clone, Copy, Default)]
struct Point {
    id: usize,
    x: i32,
    y: i32,
    z: i32,
}

impl Point {
    #[inline]
    fn level(self, dir: usize, bias: i32) -> usize {
        let y = if dir & 2 == 0 { self.y } else { -self.y };
        let z = if dir & 1 == 0 { self.z } else { -self.z };
        (bias + self.x + y + z) as usize
    }
}

// Infer strides from the corner, then verify every edge including row
// boundaries. A long-range coupling must send the whole graph to general ND.
fn shape(mat: &SymCscMatrix) -> Option<(usize, usize, usize)> {
    let n = mat.n;
    if !(4096..=i32::MAX as usize / 2).contains(&n) {
        return None;
    }
    let first = &mat.row_idx[..mat.col_ptr[1]];
    let strides = first.strip_prefix(&[0]).unwrap_or(first);
    let (nx, plane) = match *strides {
        [1, nx] => (nx, n),
        [1, nx, plane] => (nx, plane),
        _ => return None,
    };
    if nx < 2 || !plane.is_multiple_of(nx) || !n.is_multiple_of(plane) {
        return None;
    }
    let ny = plane / nx;
    let nz = n / plane;
    if ny < 2 {
        return None;
    }
    for j in 0..n {
        let mut p = mat.col_ptr[j];
        let end = mat.col_ptr[j + 1];
        if p < end && mat.row_idx[p] == j {
            p += 1;
        }
        for (step, present) in [
            (1, j % nx + 1 < nx),
            (nx, j % plane + nx < plane),
            (plane, j + plane < n),
        ] {
            if present {
                if p == end || mat.row_idx[p] != j + step {
                    return None;
                }
                p += 1;
            }
        }
        if p != end {
            return None;
        }
    }
    Some((nx, ny, nz))
}

pub(crate) fn order(mat: &SymCscMatrix) -> Option<Vec<usize>> {
    let (nx, ny, nz) = shape(mat)?;
    let mut pts: Vec<_> = (0..mat.n)
        .map(|id| Point {
            id,
            x: (id % nx) as i32,
            y: (id / nx % ny) as i32,
            z: (id / (nx * ny)) as i32,
        })
        .collect();
    let mut scratch = vec![Point::default(); mat.n];
    let mut perm = Vec::with_capacity(mat.n);
    let mut hist = vec![0; nx + 2 * (ny + nz)];
    let step = if nz == 1 { 2 } else { 1 };
    split(
        &mut pts,
        &mut scratch,
        &mut hist,
        (ny + nz) as i32,
        step,
        &mut perm,
    );
    Some(perm)
}

fn split(
    pts: &mut [Point],
    scratch: &mut [Point],
    hist: &mut [usize],
    bias: i32,
    step: usize,
    perm: &mut Vec<usize>,
) {
    let n = pts.len();
    if n <= 32 {
        perm.extend(pts.iter().map(|p| p.id));
        return;
    }
    let mut best = f64::INFINITY;
    let mut cut = None;
    for dir in (0..4).step_by(step) {
        let mut lo = hist.len();
        let mut hi = 0;
        for &p in pts.iter() {
            let t = p.level(dir, bias);
            hist[t] += 1;
            lo = lo.min(t);
            hi = hi.max(t);
        }
        let mut left = 0;
        for (i, c) in hist[lo..=hi].iter_mut().enumerate() {
            let width = std::mem::take(c);
            let right = n - left - width;
            if width > 0 && left > 0 && right > 0 {
                let imbalance = left.abs_diff(right) as f64 / n as f64;
                let score = width as f64 * (1.0 + 1.8 * imbalance * imbalance);
                if imbalance <= 0.45 && score < best {
                    best = score;
                    cut = Some((dir, lo + i, left, right));
                }
            }
            left += width;
        }
    }
    let Some((dir, t, left, right)) = cut else {
        perm.extend(pts.iter().map(|p| p.id));
        return;
    };
    // Stable distribution lets leaves use the original order. Alternate
    // source and scratch slices at each level, with no subtree allocation.
    let mut cursor = [0, left, left + right];
    for &p in pts.iter() {
        let level = p.level(dir, bias);
        let side = if level < t {
            0
        } else if level > t {
            1
        } else {
            2
        };
        scratch[cursor[side]] = p;
        cursor[side] += 1;
    }
    split(
        &mut scratch[..left],
        &mut pts[..left],
        hist,
        bias,
        step,
        perm,
    );
    split(
        &mut scratch[left..left + right],
        &mut pts[left..left + right],
        hist,
        bias,
        step,
        perm,
    );
    perm.extend(scratch[left + right..].iter().map(|p| p.id));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{NativeHslSolver, SolverOptions};

    #[test]
    fn complete_and_irregular_stencils() {
        for (nx, ny, nz) in [(83usize, 51usize, 1usize), (22, 19, 11)] {
            let n = nx * ny * nz;
            let mut a = SymCscMatrix {
                n,
                col_ptr: vec![0],
                row_idx: Vec::new(),
                values: Vec::new(),
            };
            for i in 0..n {
                a.row_idx.push(i);
                a.values.push(7.0);
                for (d, edge) in [
                    (1, i % nx + 1 < nx),
                    (nx, (i / nx) % ny + 1 < ny),
                    (nx * ny, i + nx * ny < n),
                ] {
                    if edge {
                        a.row_idx.push(i + d);
                        a.values.push(-1.0);
                    }
                }
                a.col_ptr.push(a.values.len());
            }
            assert_eq!(shape(&a), Some((nx, ny, nz)));
            let p = order(&a).unwrap();
            let ip = crate::ordering::invert_and_validate_perm(n, &p);
            assert_eq!(ip.len(), n);
            let mut solver = NativeHslSolver::new(SolverOptions {
                num_threads: 2,
                ..Default::default()
            });
            solver.factor(&a).unwrap();
            let mut rhs = vec![0.0; n];
            a.spmv(&vec![1.0; n], &mut rhs);
            let x = solver.solve(&rhs).unwrap();
            assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-12));
            let p = a.col_ptr[13] + 1;
            a.row_idx[p] += 1;
            a.validate().unwrap();
            assert!(order(&a).is_none());
        }
    }
}
