//! Arithmetic shared by nonsingular 2x2 solves and inverse blocks.

use super::{exponent, power_of_two};

/// Power-of-two row scaling is exact for normal results. For a row
/// containing only subnormals keep the reciprocal finite.
#[inline]
pub(crate) fn row_scale(peak: f64) -> f64 {
    f64::from_bits(peak.to_bits() & (0x7ff_u64 << 52)).max(f64::MIN_POSITIVE)
}

/// Kahan's difference of products. Include the rounding error in c*d
/// when two almost equal products would lose most of the numerator.
#[inline]
pub(crate) fn difference(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let cross = c * d;
    a.mul_add(b, -cross) + (-c).mul_add(d, cross)
}

// A well-conditioned block can still have a nearly cancelling
// numerator. Test the actual difference for every Cramer ratio.
#[inline]
fn checked_difference(a: f64, b: f64, c: f64, d: f64) -> f64 {
    let cross = c * d;
    let plain = a * b - cross;
    if plain.abs() < cross.abs() * (1. / 256.) {
        difference(a, b, c, d)
    } else {
        plain
    }
}

// A regular block uses one common exact power of two. If a
// normalized nonzero entry is below 2^-400, two rounded products
// and their difference may no longer fit in the normal range.
const SMALL: f64 = f64::from_bits((1023 - 400) << 52);

#[derive(Clone, Copy)]
pub(crate) enum Pair {
    Exchange(f64),
    Scaled {
        a: f64,
        b: f64,
        d: f64,
        inv_scale: f64,
        det: f64,
    },
    Wide {
        a: f64,
        b: f64,
        d: f64,
        det: (f64, i32),
    },
}

// Align the products by exponent before taking their difference.
// This path is rare. The two products can overflow or underflow
// independently even when the ratio to the determinant is normal.
fn wide_difference(a: f64, b: f64, c: f64, d: f64) -> (f64, i32) {
    fn product(x: f64, y: f64) -> (f64, f64, i32) {
        if x == 0. || y == 0. {
            return (0., 0., -4096);
        }
        let (p, q) = (exponent(x), exponent(y));
        (x / power_of_two(p), y / power_of_two(q), p + q)
    }
    let (a, b, e) = product(a, b);
    let (c, d, f) = product(c, d);
    let hi = e.max(f);
    (
        difference(a * power_of_two(e - hi), b, c * power_of_two(f - hi), d),
        hi,
    )
}

fn quotient((n, e): (f64, i32), (d, f): (f64, i32)) -> f64 {
    if n == 0. {
        return 0.;
    }
    // Normalize single coefficients as well as product differences.
    let p = exponent(n);
    let q = exponent(d);
    let v = (n / power_of_two(p)) / (d / power_of_two(q));
    let (v, shift) = if v.abs() < 1. {
        (2. * v, e - f + p - q - 1)
    } else {
        (v, e - f + p - q)
    };
    if shift > 1023 {
        f64::INFINITY.copysign(v)
    } else if shift < -1022 {
        // Keep the last bit for ties at and below the normal boundary.
        (v * power_of_two(shift + 1022)) * f64::MIN_POSITIVE
    } else {
        v * power_of_two(shift)
    }
}

#[cold]
fn solve_wide(a: f64, b: f64, d: f64, det: (f64, i32), x: f64, y: f64) -> (f64, f64) {
    if !x.is_finite() || !y.is_finite() {
        return (f64::NAN, f64::NAN);
    }
    (
        quotient(wide_difference(d, x, b, y), det),
        quotient(wide_difference(a, y, b, x), det),
    )
}

/// Single RHS shortcut for ordinary coefficients and RHS entries.
/// A common scale of one then gives the same rounded Cramer ratios as
/// normalizing by an exact power of two, including near cancellation.
#[inline(always)]
pub(crate) fn solve_single(a: f64, b: f64, d: f64, x: f64, y: f64) -> (f64, f64) {
    // A pure exchange takes two divisions, including for subnormals.
    if (a.to_bits() | d.to_bits()) << 1 == 0 {
        return if b != 0. && b.is_finite() {
            (y / b, x / b)
        } else {
            (0., 0.)
        };
    }

    // For nonzero values check the biased exponents are in 896..1152.
    // Products have exponents between -254 and 257. Even a difference
    // of two of them is an exact multiple of 2^-358, so it stays normal
    // or is zero. Multiplying both operands by the ordinary block's
    // power-of-two normalization changes that bound by at most 256 bits.
    // The mask ignores the sign bit. A zero b takes the general path.
    #[inline(always)]
    fn tag(v: f64) -> u64 {
        v.to_bits().wrapping_sub(896 << 52)
    }
    #[inline(always)]
    fn tag_or_zero(v: f64) -> u64 {
        if v == 0.0 { 0 } else { tag(v) }
    }
    let exponents = tag_or_zero(a) | tag(b) | tag_or_zero(d) | tag_or_zero(x) | tag_or_zero(y);
    if exponents & (0x700 << 52) != 0 {
        return solve_general(a, b, d, x, y);
    }
    let det = checked_difference(a, d, b, b);
    if det == 0. {
        return (0., 0.);
    }
    (
        checked_difference(d, x, b, y) / det,
        checked_difference(a, y, b, x) / det,
    )
}

#[inline(never)]
fn solve_general(a: f64, b: f64, d: f64, x: f64, y: f64) -> (f64, f64) {
    Pair::new(a, b, d).map_or((0., 0.), |pair| pair.solve(x, y))
}

impl Pair {
    #[inline]
    pub(crate) fn new(x: f64, y: f64, t: f64) -> Option<Self> {
        if !x.is_finite() || !y.is_finite() || !t.is_finite() {
            return None;
        }
        if x == 0. && t == 0. {
            return (y != 0.).then_some(Self::Exchange(y));
        }
        let inv_scale = row_scale(x.abs().max(y.abs()).max(t.abs())).recip();
        let (a, b, d) = (x * inv_scale, y * inv_scale, t * inv_scale);
        if (x != 0. && a.abs() < SMALL)
            || (y != 0. && b.abs() < SMALL)
            || (t != 0. && d.abs() < SMALL)
        {
            let det = wide_difference(x, t, y, y);
            return (det.0 != 0.).then_some(Self::Wide {
                a: x,
                b: y,
                d: t,
                det,
            });
        }
        let det = checked_difference(a, d, b, b);
        (det != 0.).then_some(Self::Scaled {
            a,
            b,
            d,
            inv_scale,
            det,
        })
    }

    #[inline]
    pub(crate) fn solve(&self, x: f64, y: f64) -> (f64, f64) {
        match *self {
            Self::Exchange(off) => (y / off, x / off),
            Self::Wide { a, b, d, det } => solve_wide(a, b, d, det, x, y),
            Self::Scaled {
                a,
                b,
                d,
                inv_scale,
                det,
            } => {
                let (u, v) = (x * inv_scale, y * inv_scale);
                if (x != 0. && u.abs() < SMALL)
                    || (y != 0. && v.abs() < SMALL)
                    || u.abs().max(v.abs()) > f64::MAX * 0.25
                {
                    // With unscaled RHS values the two numerators
                    // carry just one power of inv_scale.
                    return solve_wide(a, b, d, (det, -exponent(inv_scale)), x, y);
                }
                let (p, q) = (
                    checked_difference(d, u, b, v),
                    checked_difference(a, v, b, u),
                );
                (p / det, q / det)
            }
        }
    }

    pub(crate) fn determinant_sign(&self) -> f64 {
        match *self {
            Self::Exchange(_) => -1.,
            Self::Wide { det, .. } => det.0.signum(),
            Self::Scaled { det, .. } => det.signum(),
        }
    }

    pub(crate) fn inverse(&self) -> Option<(f64, f64, f64)> {
        let (p, q, r) = match *self {
            Self::Exchange(off) => (0., off.recip(), 0.),
            Self::Wide { a, b, d, det } => (
                quotient((d, 0), det),
                quotient((-b, 0), det),
                quotient((a, 0), det),
            ),
            Self::Scaled {
                a,
                b,
                d,
                inv_scale,
                det,
                ..
            } => (
                (d / det) * inv_scale,
                (-b / det) * inv_scale,
                (a / det) * inv_scale,
            ),
        };
        (p.is_finite() && q.is_finite() && r.is_finite()).then_some((p, q, r))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_rhs_matches_scaled_pairs_across_exponent_boundaries() {
        fn check([a, b, d, x, y]: [f64; 5]) {
            let got = solve_single(a, b, d, x, y);
            let want = Pair::new(a, b, d).map_or((0., 0.), |pair| pair.solve(x, y));
            for (p, q) in [(got.0, want.0), (got.1, want.1)] {
                assert!(
                    p.to_bits() == q.to_bits() || p.is_nan() && q.is_nan(),
                    "D=({a:e}, {b:e}, {d:e}) x=({x:e}, {y:e}) got {p:e} expected {q:e}"
                );
            }
        }

        let t = power_of_two(-40);
        let tiny = f64::from_bits(1);
        for values in [
            [1. - t, 1., 1. + t, 1. - t, 1.],
            [-1., 1., 1. + t, 1. - t, 1.],
            [0., tiny, -0., -tiny, tiny],
            [0., -0., 0., 1., 2.],
            [1., 0., tiny, 1., tiny],
            [1., 1., 2., tiny, 1.],
            [2., 2., 2., 1., 1.],
            [1e-310, 1e-310, 1e20, 1e-10, 0.],
            [f64::MAX, 0.5, -1e-308, 1., 0.],
            [0., f64::INFINITY, 0., 1., 2.],
            [0., 1., -0., f64::INFINITY, f64::NAN],
            [1., f64::NAN, -1., 1., 2.],
        ] {
            check(values);
        }

        // Straddle both fast-path cutoffs, including zero and signed zero
        // in each position. The mantissas exercise non-exact products.
        let mut state = 0x9e3779b97f4a7c15u64;
        for i in 0..8192 {
            let mut values = [0.; 5];
            for v in &mut values {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let e = [895, 896, 897, 1023, 1150, 1151, 1152, 1024][(state >> 60) as usize & 7];
                *v = f64::from_bits((state & !(2047 << 52)) | (e << 52));
            }
            if i % 3 == 0 {
                values[i % 5] = if i % 2 == 0 { 0. } else { -0. };
            }
            check(values);
        }
    }

    #[test]
    fn product_difference_resolves_cancellation_at_the_switch() {
        // (1+t)(1-t) rounds to 1. The exact difference t²-delta is
        // representable on both sides of the compensation threshold.
        let t = power_of_two(-29);
        let step = power_of_two(-20);
        for delta in [1. / 256. - step, 1. / 256., 1. / 256. + step] {
            let got = checked_difference(1. - delta, 1., 1. + t, 1. - t);
            let want = t * t - delta;
            if delta < 1. / 256. {
                assert_eq!(got, want);
            }
            assert!((got - want).abs() <= 8. * f64::EPSILON * want.abs());
        }
    }

    #[test]
    fn separate_product_scales_protect_opposite_extreme_exponents() {
        let pair = Pair::new(1e200, 2., 1e-200).unwrap();
        let (a, b, d) = pair.inverse().unwrap();
        assert!((a * 1e200 + 1. / 3.).abs() < 1e-15);
        assert!((d * 1e-200 + 1. / 3.).abs() < 1e-15);
        assert!((b - 2. / 3.).abs() < 1e-15);
        assert_eq!(pair.solve(1., 0.), (a, b));
        assert_eq!(pair.solve(0., 1.), (b, d));
    }

    #[test]
    fn solve_keeps_small_components_when_the_inverse_does_not_fit() {
        let r = power_of_two(60);
        let t = 3. / r * (1. + power_of_two(-38));
        assert_eq!(
            Pair::new(3. * r, 3., t).unwrap().solve(r, 1.),
            (1. / 3., 0.)
        );
        for (a, b, d, x, y, u, v) in [
            (1e200, 1e100, 1e-150, 1e300, 0., -1e-50, 1e200),
            (1e200, 1e-150, 1e-310, 0., 1e-20, -1e-60, 1e290),
            (1e-310, 1e-310, 1e20, 1e-10, 0., 1e300, -1e-30),
            (1e308, 1e-100, 1., 1e308, 0., 1., -1e-100),
            (0., 1e10, 1e-320, 1e308, 0., -1e-320 * 1e298 / 1e10, 1e298),
        ] {
            let pair = Pair::new(a, b, d).unwrap();
            let (z, w) = pair.solve(x, y);
            assert!(
                (z / u - 1.).abs() < 1e-14 && (w / v - 1.).abs() < 1e-14,
                "D=({a:e}, {b:e}, {d:e}) got {z:e}, {w:e}"
            );
        }
    }

    #[test]
    fn solve_keeps_resolved_digits_of_a_nearly_cancelled_numerator() {
        let t = power_of_two(-40);
        let pair = Pair::new(-1., 1., 1. + t).unwrap();
        // (1+t)(1-t) - 1 = -t^2. The rounded products both equal 1.
        let (u, _) = pair.solve(1. - t, 1.);
        assert_eq!(u, t * t / (2. + t));
    }

    #[test]
    fn diagonal_congruence_preserves_signed_pair_solutions() {
        // A = S [[3, 5], [5, -2]] S, b = S [22, -9].
        // Both equations and the answer are exact powers of two
        // times small integers, even with 2,000 bits of variation.
        for r in [-534, -504, -300, -201, 0, 120, 350, 505, 510] {
            for s in [-534, -504, -300, -201, 0, 120, 350, 505, 510] {
                let x = power_of_two(r);
                let y = power_of_two(s);
                let p = Pair::new(3. * x * x, 5. * x * y, -2. * y * y).unwrap();
                let (u, v) = p.solve(22. * x, -9. * y);
                // [[3,5],[5,-2]] [-1/31,137/31] = [22,-9].
                assert!((u * x + 1. / 31.).abs() < 1e-15, "r={r} s={s} got {u:e}");
                assert!((v * y - 137. / 31.).abs() < 1e-14, "r={r} s={s} got {v:e}");
            }
        }
    }
}
