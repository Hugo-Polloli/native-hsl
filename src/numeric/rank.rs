//! Cancellation scales for structurally deficient components.
//!
//! A pure exchange pivot can give L[i,:] = (l, 0), W[i,:] = (0, w).
//! The diagonal-update sum |L[i,:]| |W[i,:]|^T then vanishes even
//! though this row participates in off-diagonal cancellation. A later
//! 1x1 pivot can square a residual of order eps into a spurious pivot.

use super::{NumericFactor, Rows};
use crate::symbolic::structural::{ComponentRank, Deficiency};
use crate::{SolverError, SolverOptions, SymbolicAnalysis};

const WEIGHT: f64 = 32.0;

pub(super) struct RankGuard {
    pub(super) bounds: ComponentRank,
    pub(super) nullity: usize,
    reference: Vec<f64>,
    weights: Vec<f64>,
    threshold: f64,
}

impl RankGuard {
    pub(super) fn new(
        sym: &SymbolicAnalysis,
        deficiency: &Deficiency,
        opts: &SolverOptions,
    ) -> Self {
        Self {
            bounds: deficiency.components(sym),
            nullity: deficiency.nullity_bound(),
            reference: Vec::new(),
            weights: if opts.scaling && opts.static_reg == 0.0 && deficiency.has_couplings() {
                deficiency.pivot_weights(sym, WEIGHT)
            } else {
                Vec::new()
            },
            threshold: if opts.small_pivot_tol > 0.0 && deficiency.has_couplings() {
                0.2
            } else {
                0.0
            },
        }
    }

    pub(super) fn prepare(&mut self, sym: &SymbolicAnalysis, values: &mut [f64]) {
        if self.threshold == 0.0 {
            return;
        }

        // Factor T A T, where A is the ordinary equilibrated matrix. This
        // favors pairs joining R to C. Leave the stored solve scales alone.
        // In the rare subnormal case check the affected entries before
        // modifying anything. Tiny entries elsewhere need no special case.
        let ptr = &sym.perm_col_ptr;
        let rows = &sym.perm_row_idx;
        if !self.weights.is_empty() {
            let t = &self.weights;
            let near_limit = values
                .iter()
                .any(|&v| v != 0.0 && v.abs() < f64::MIN_POSITIVE * WEIGHT * WEIGHT);
            if near_limit
                && (0..sym.n).any(|j| {
                    (ptr[j]..ptr[j + 1]).any(|p| {
                        let mut v = values[p];
                        !shift(&mut v, t[rows[p]] * t[j])
                    })
                })
            {
                self.weights.clear();
            } else {
                for j in 0..sym.n {
                    for p in ptr[j]..ptr[j + 1] {
                        values[p] *= t[rows[p]] * t[j];
                    }
                }
            }
        }

        // At an originally zero diagonal, use the largest squared
        // incident coefficient divided by the neighboring row norm.
        // This is the scale of a Schur update against that row. Divide
        // before multiplying to keep the result bounded by |a_ij|.
        let mut peak = vec![0.0_f64; sym.n];
        for j in 0..sym.n {
            for p in ptr[j]..ptr[j + 1] {
                let v = values[p].abs();
                let i = rows[p];
                peak[i] = peak[i].max(v);
                peak[j] = peak[j].max(v);
            }
        }
        self.reference.clear();
        self.reference.resize(sym.n, 0.0);
        let reference = &mut self.reference;
        for j in 0..sym.n {
            for p in ptr[j]..ptr[j + 1] {
                let i = rows[p];
                let v = values[p].abs();
                if i != j && v > 0.0 {
                    reference[i] = reference[i].max(v * (v / peak[j]));
                    reference[j] = reference[j].max(v * (v / peak[i]));
                }
            }
            // All incident entries have been seen. A supplied nonzero
            // diagonal, however small, keeps its own cancellation scale.
            let p = ptr[j];
            if p < ptr[j + 1] && rows[p] == j && values[p] != 0.0 {
                reference[j] = 0.0;
            }
        }
    }

    /// Convert T A T = L D L^T back to A, leaving the solve workspace
    /// and all right-hand sides in the original equilibration. Otherwise
    /// even a finite compatible RHS could overflow or round to zero.
    /// A false return discards the factor and changes one retry setting.
    pub(super) fn finish(&mut self, f: &mut NumericFactor) -> Result<bool, SolverError> {
        if self.bounds.check().is_err() {
            if self.threshold == 0.5 {
                // Both attempts contradicted a proven structural bound. Never
                // expose the rejected factor or its unreliable inertia.
                return Err(SolverError::SingularMatrix {
                    zero_pivots: self.nullity,
                });
            }
            self.threshold = 0.5;
            return Ok(false);
        }
        if self.threshold == 0.0 || self.weights.is_empty() {
            return Ok(true);
        }
        let t = &self.weights;
        let inv = &mut self.reference; // reuse the cancellation workspace
        let mut restore = |rows: Rows<'_>, l: &mut [f64], d: &mut [f64], sub: &mut [f64]| {
            if d.is_empty() {
                return true;
            }
            let m = l.len() / d.len();
            for (i, w) in inv[..m].iter_mut().enumerate() {
                *w = t[rows.at(i)].recip();
            }
            let Some(last) = inv[..m].iter().rposition(|&w| w != 1.) else {
                return true;
            };
            // L <- T^-1 L T and D <- T^-1 D T^-1. A pivot pair may
            // straddle the two sets. Scale its off-diagonal only once.
            for j in 0..d.len().min(last + 1) {
                if !shift(&mut d[j], inv[j] * inv[j])
                    || (sub[j] != 0.0 && !shift(&mut sub[j], inv[j] * inv[j + 1]))
                {
                    return false;
                }
                let tj = t[rows.at(j)];
                let col = &mut l[j * m..(j + 1) * m];
                let end = if tj == 1.0 { last + 1 } else { m };
                for (v, &w) in col[j + 1..end].iter_mut().zip(&inv[j + 1..end]) {
                    if !shift(v, w * tj) {
                        return false;
                    }
                }
            }
            true
        };
        let ok = if let Some(c) = &mut f.data.compact {
            c.sn_meta.iter().all(|sn| {
                let m = sn.front_size as usize;
                let k = sn.nelim as usize;
                let r = sn.rows_off as usize;
                let d = sn.d_off as usize;
                restore(
                    Rows::Compact(&c.front_rows[r..r + m]),
                    &mut c.l_vals[sn.l_off..sn.l_off + m * k],
                    &mut c.d_diag[d..d + k],
                    &mut c.d_sub[d..d + k],
                )
            })
        } else {
            f.data.fronts.iter_mut().all(|p| {
                restore(
                    Rows::Wide(&p.front_rows),
                    &mut p.l_panel,
                    &mut p.d_diag,
                    &mut p.d_sub,
                )
            })
        };
        if !ok {
            // A rounded or overflowing conversion is never exposed.
            self.weights.clear();
        }
        Ok(ok)
    }

    /// Initialize once per original column. Delayed columns carry their
    /// accumulators to the parent as part of the contribution block.
    #[inline]
    pub(super) fn apply(&self, s: usize, start: usize, gamma: &mut [f64], u: f64) -> f64 {
        if self.reference.is_empty() || !self.bounds.coupled(s) {
            return u;
        }
        for (g, &scale) in gamma.iter_mut().zip(&self.reference[start..]) {
            *g = g.max(scale);
        }
        u.max(self.threshold)
    }
}

// Multiplication by a power of two is exact in the normal range. Check
// the round trip in the subnormal range and retry without T on loss.
#[inline]
fn shift(x: &mut f64, scale: f64) -> bool {
    let v = *x * scale;
    if !v.is_finite() || (v.abs() < f64::MIN_POSITIVE && *x != 0.0 && v / scale != *x) {
        return false;
    }
    *x = v;
    true
}
