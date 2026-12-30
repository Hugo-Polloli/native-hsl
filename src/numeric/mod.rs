pub mod compact;
pub mod fp32;
pub mod multifrontal;
mod rank;
pub(crate) mod selected;
pub mod solve;

use multifrontal::{FrontFactorData, NumericFactor};

/// Common read-only view over the two factor layouts. The row-index
/// width can vary without changing a triangular solve's arithmetic.
#[derive(Clone, Copy)]
enum Rows<'a> {
    Wide(&'a [usize]),
    Compact(&'a [u32]),
}

impl Rows<'_> {
    #[inline]
    fn at(self, i: usize) -> usize {
        match self {
            Self::Wide(r) => r[i],
            Self::Compact(r) => r[i] as usize,
        }
    }
}

#[derive(Clone, Copy)]
struct Panel<'a> {
    rows: Rows<'a>,
    m: usize,
    l: &'a [f64],
    d: &'a [f64],
    sub: &'a [f64],
    kind: &'a [i8],
}

impl<'a> From<&'a FrontFactorData> for Panel<'a> {
    #[inline]
    fn from(f: &'a FrontFactorData) -> Self {
        Self {
            rows: Rows::Wide(&f.front_rows),
            m: f.front_size,
            l: &f.l_panel,
            d: &f.d_diag,
            sub: &f.d_sub,
            kind: &f.pivot_type,
        }
    }
}

impl<'a> Panel<'a> {
    #[inline]
    fn new(fac: &'a NumericFactor, s: usize) -> Self {
        if let Some(c) = &fac.compact {
            let meta = c.sn_meta[s];
            let m = meta.front_size as usize;
            let k = meta.nelim as usize;
            let r = meta.rows_off as usize;
            let d = meta.d_off as usize;
            Self {
                rows: Rows::Compact(&c.front_rows[r..r + m]),
                m,
                l: &c.l_vals[meta.l_off..meta.l_off + m * k],
                d: &c.d_diag[d..d + k],
                sub: &c.d_sub[d..d + k],
                kind: &c.pivot_type[d..d + k],
            }
        } else {
            (&fac.fronts[s]).into()
        }
    }

    #[inline]
    fn row(&self, i: usize) -> usize {
        self.rows.at(i)
    }
}

impl NumericFactor {
    pub(crate) fn zero_pivot_indices(&self, perm: &[usize]) -> Vec<usize> {
        let mut indices = Vec::with_capacity(self.stats.num_zero_pivots);
        if self.stats.num_zero_pivots != 0 {
            for panel in self.panels() {
                for (j, &kind) in panel.kind.iter().enumerate() {
                    if kind == 0 {
                        indices.push(perm[panel.row(j)]);
                    }
                }
            }
        }
        indices
    }

    fn panels(&self) -> impl DoubleEndedIterator<Item = Panel<'_>> {
        let n = self
            .compact
            .as_ref()
            .map_or_else(|| self.fronts.len(), |c| c.sn_meta.len());
        (0..n).map(|s| Panel::new(self, s))
    }

    fn narrow_solves(&self) -> bool {
        self.compact.as_ref().is_some_and(|c| !c.mixed_width)
    }
}

/// FastTwoSum with the larger component first. For a finite rounded sum,
/// subtracting the larger operand first also avoids intermediate overflow.
#[inline]
pub(crate) fn addition_error(a: f64, b: f64, sum: f64) -> f64 {
    if a.abs() >= b.abs() {
        b - (sum - a)
    } else {
        a - (sum - b)
    }
}
