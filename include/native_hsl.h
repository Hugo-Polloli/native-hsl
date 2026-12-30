#ifndef NATIVE_HSL_H
#define NATIVE_HSL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status / error codes */
#define NATIVE_HSL_OK                    0
#define NATIVE_HSL_ERR_INVALID_ARGS     -1
#define NATIVE_HSL_ERR_SINGULAR         -2
#define NATIVE_HSL_ERR_NUMERIC          -3
#define NATIVE_HSL_ERR_PATTERN_MISMATCH -4
#define NATIVE_HSL_ERR_OOM              -5
#define NATIVE_HSL_ERR_PANIC            -99

/* Ordering strategies */
#define NATIVE_HSL_ORDERING_AUTO         0
#define NATIVE_HSL_ORDERING_AMD          1
#define NATIVE_HSL_ORDERING_ND           2
#define NATIVE_HSL_ORDERING_NATURAL      3
#define NATIVE_HSL_ORDERING_AMF          4

/* Pivoting strategies */
#define NATIVE_HSL_PIVOT_APTP            0
#define NATIVE_HSL_PIVOT_BK              1
#define NATIVE_HSL_PIVOT_ROOK            2

/* Active SIMD levels returned by native_hsl_simd_level() */
#define NATIVE_HSL_SIMD_SCALAR           0
#define NATIVE_HSL_SIMD_AVX2             1
#define NATIVE_HSL_SIMD_AVX512           2
#define NATIVE_HSL_SIMD_NEON             3

/* Opaque solver handle */
typedef struct NativeHslHandle NativeHslHandle;

/* Solver configuration (56 bytes, zero internal padding on 64-bit platforms) */
typedef struct NativeHslOptions {
    int32_t ordering;        /* NATIVE_HSL_ORDERING_* (default: AUTO) */
    int32_t pivot_strategy;  /* NATIVE_HSL_PIVOT_*    (default: APTP) */
    int32_t scaling;         /* 0 = off, non-zero = Ruiz equilibration (default: 1) */
    int32_t nemin;           /* Supernode amalgamation threshold >= 1 (default: 32) */
    int32_t num_threads;     /* 0 = physical cores, 1..1024 (default: 0) */
    int32_t max_ir_steps;    /* Steps per solve >= 0 (default 2). See inverse queries. */
    double  pivot_threshold; /* Threshold pivoting u in (0, 0.5] (default: 0.01) */
    double  small_pivot_tol; /* Zero-pivot tolerance >= 0 (default: 1e-15) */
    double  static_reg;      /* Static diagonal perturbation >= 0 (default: 0.0) */
    double  ir_tol;          /* Target scaled backward error >= 0 (default: 1e-12) */
} NativeHslOptions;

/* Factorization and solve statistics (128 bytes, zero internal padding on 64-bit platforms) */
typedef struct NativeHslStats {
    int64_t n;
    int64_t nnz_a;
    int64_t nnz_l;
    int64_t num_supernodes;
    int64_t max_front_size;
    int64_t num_2x2_pivots;
    int64_t num_delayed_pivots;
    int64_t num_zero_pivots;
    int64_t inertia_pos;
    int64_t inertia_neg;
    int64_t inertia_zero;
    double  symbolic_ms;
    double  factor_ms;
    double  solve_ms;
    /* Last successful nonempty solve. Each metric is the maximum over
       all right-hand sides. Both are zero when refinement is disabled. */
    int64_t ir_steps;
    double  backward_error;
} NativeHslStats;

/* Return a static NUL-terminated SemVer string, including any prerelease suffix. Never returns NULL. */
const char *native_hsl_version_string(void);

/* Return runtime-detected CPU SIMD level: 0 = Scalar, 1 = AVX2, 2 = AVX-512, 3 = NEON. */
int32_t native_hsl_simd_level(void);

/* Return thread-local NUL-terminated UTF-8 error message for the last failed call ("" on OK). */
const char *native_hsl_last_error_message(void);

/* Fill *out_opts with default solver options. */
int32_t native_hsl_default_options(NativeHslOptions *out_opts);

/* Create a new solver handle. If opts is NULL, default options are used. */
int32_t native_hsl_create(
    const NativeHslOptions *opts,
    NativeHslHandle **out_handle
);

/* Symbolic analysis on a 0-based lower-triangle CSC matrix pattern.
   Both pattern-only interfaces treat stored diagonals as potentially nonzero.
   Direct factorization can also use numerical zeros in ordering decisions. */
int32_t native_hsl_analyze_csc(
    NativeHslHandle *handle,
    int64_t n,
    const int64_t *col_ptr,
    const int64_t *row_idx
);

/* Numeric LDL^T factorization on a 0-based lower-triangle CSC matrix. */
int32_t native_hsl_factor_csc(
    NativeHslHandle *handle,
    int64_t n,
    const int64_t *col_ptr,
    const int64_t *row_idx,
    const double *values
);

/* Fast values-only numeric refactorization reusing the analyzed CSC sparsity pattern. */
int32_t native_hsl_refactor_values(
    NativeHslHandle *handle,
    int64_t nnz,
    const double *values
);

/* Symbolic analysis from 0-based symmetric triplets (any triangle, duplicates allowed). */
int32_t native_hsl_analyze_triplets(
    NativeHslHandle *handle,
    int64_t n,
    int64_t nnz,
    const int64_t *rows,
    const int64_t *cols
);

/* Numeric LDL^T factorization from 0-based symmetric triplets (duplicates summed). */
int32_t native_hsl_factor_triplets(
    NativeHslHandle *handle,
    int64_t n,
    int64_t nnz,
    const int64_t *rows,
    const int64_t *cols,
    const double *values
);

/* Solve A * sol = rhs using the current numeric factorization. rhs == sol is allowed. */
int32_t native_hsl_solve(
    NativeHslHandle *handle,
    int64_t n,
    const double *rhs,
    double *sol
);

/* Solve A * sol = rhs for nrhs column-major (n x nrhs) right-hand sides. rhs == sol is allowed. */
int32_t native_hsl_solve_batch(
    NativeHslHandle *handle,
    int64_t n,
    int64_t nrhs,
    const double *rhs,
    double *sol
);

/* Positive max_ir_steps allows up to eight corrections per sampled inverse
   column when the remaining principal submatrix is definite. Zero selects
   the plain block recurrence. C handles use FP64 throughout. */

/* Inverse diagonal in original order. out must hold n doubles. Inversion
   rejects singular and statically perturbed factors. This call takes
   exclusive access to the handle. */
int32_t native_hsl_inv_diag(NativeHslHandle *handle, int64_t n, double *out);

/* Selected inverse on the stored factor pattern, including fill and 2x2
   partners. Sorted lower CSC, original order, zero-based. Missing entries
   are unknown. This call takes exclusive access to the handle.
   Query with capacity=0 and three NULL arrays to get *nnz without computing
   the inverse. Otherwise provide disjoint col_ptr[n+1], row_idx[capacity],
   values[capacity] and nnz. On insufficient capacity only *nnz is written.
   Re-query after refactoring as the numeric pivot sequence can change. */
int32_t native_hsl_selected_inv(
    NativeHslHandle *handle, int64_t n, int64_t capacity,
    int64_t *col_ptr, int64_t *row_idx, double *values, int64_t *nnz
);

/* Retrieve latest factorization/solve statistics. */
int32_t native_hsl_get_stats(
    const NativeHslHandle *handle,
    NativeHslStats *out_stats
);

/* Destroy a solver handle previously created by native_hsl_create. */
int32_t native_hsl_destroy(NativeHslHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* NATIVE_HSL_H */
