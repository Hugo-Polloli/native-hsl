//! High-performance dense linear algebra and SIMD microkernels for `native-hsl`.

pub mod dense_ldlt;
pub mod gemm_avx512;

use std::sync::OnceLock;

/// Active SIMD instruction set level detected at runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdLevel {
    Avx512,
    Avx2,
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
        SimdLevel::Scalar
    }
}
