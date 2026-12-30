//! C FFI layer for `native-hsl`.
//!
//! Exposes a panic-safe, null-checked, C99-compatible ABI in [`c_api`].

pub mod c_api;

pub use c_api::{
    NATIVE_HSL_COMPLEX_HERMITIAN, NATIVE_HSL_COMPLEX_SYMMETRIC, NATIVE_HSL_ERR_INVALID_ARGS,
    NATIVE_HSL_ERR_NUMERIC, NATIVE_HSL_ERR_OOM, NATIVE_HSL_ERR_PANIC,
    NATIVE_HSL_ERR_PATTERN_MISMATCH, NATIVE_HSL_ERR_SINGULAR, NATIVE_HSL_OK,
    NATIVE_HSL_ORDERING_AMD, NATIVE_HSL_ORDERING_AMF, NATIVE_HSL_ORDERING_AUTO,
    NATIVE_HSL_ORDERING_NATURAL, NATIVE_HSL_ORDERING_ND, NATIVE_HSL_PIVOT_APTP,
    NATIVE_HSL_PIVOT_BK, NATIVE_HSL_PIVOT_ROOK, NATIVE_HSL_SIMD_AVX2, NATIVE_HSL_SIMD_AVX512,
    NATIVE_HSL_SIMD_NEON, NATIVE_HSL_SIMD_SCALAR, NativeHslComplex64, NativeHslComplexHandle,
    NativeHslHandle, NativeHslOptions, NativeHslStats, native_hsl_analyze_csc,
    native_hsl_analyze_triplets, native_hsl_backward, native_hsl_create,
    native_hsl_default_options, native_hsl_destroy, native_hsl_factor_csc,
    native_hsl_factor_triplets, native_hsl_get_stats, native_hsl_inv_diag,
    native_hsl_last_error_message, native_hsl_refactor_values, native_hsl_selected_inv,
    native_hsl_simd_level, native_hsl_solve, native_hsl_solve_batch, native_hsl_version_string,
    native_hsl_z_backward, native_hsl_z_create, native_hsl_z_destroy, native_hsl_z_factor_csc,
    native_hsl_z_get_stats, native_hsl_z_inv_diag, native_hsl_z_refactor_values,
    native_hsl_z_selected_inv, native_hsl_z_solve, native_hsl_z_solve_batch,
};
