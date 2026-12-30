//! High-performance dense linear algebra and SIMD microkernels for `native-hsl`.

pub mod dense_ldlt;
pub mod gemm_avx512;
#[cfg(target_arch = "aarch64")]
pub(crate) mod gemm_neon;
pub(crate) mod pair;

use std::sync::OnceLock;

/// Unbiased exponent of a finite value, including subnormals.
/// A zero returns a sentinel smaller than any nonzero product exponent.
#[inline]
pub(crate) fn exponent(x: f64) -> i32 {
    // The subnormal mantissa can have up to 52 additional leading zeros.
    let bits = x.abs().to_bits();
    let raw = ((bits >> 52) & 0x7ff) as i32;
    if raw != 0 {
        raw - 1023
    } else if bits == 0 {
        -4096
    } else {
        bits.ilog2() as i32 - 1074
    }
}

#[inline]
pub(crate) fn power_of_two(e: i32) -> f64 {
    debug_assert!(e <= 1023);
    if e >= -1022 {
        f64::from_bits(((e + 1023) as u64) << 52)
    } else if e >= -1074 {
        f64::from_bits(1u64 << (e + 1074))
    } else {
        0.0
    }
}

/// Active SIMD instruction set level detected at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    Avx512,
    Avx2,
    #[cfg(target_arch = "aarch64")]
    Neon,
    Scalar,
}

static DETECTED_SIMD: OnceLock<SimdLevel> = OnceLock::new();

/// Returns the highest supported SIMD level on the current CPU, cached once per process.
#[inline]
pub fn active_simd_level() -> SimdLevel {
    *DETECTED_SIMD.get_or_init(detect_simd_level)
}

fn detect_simd_level() -> SimdLevel {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("fma")
        {
            SimdLevel::Avx512
        } else if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            SimdLevel::Avx2
        } else {
            SimdLevel::Scalar
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        #[cfg(target_arch = "aarch64")]
        if std::arch::is_aarch64_feature_detected!("neon") {
            return SimdLevel::Neon;
        }
        SimdLevel::Scalar
    }
}
