/*
 * PETSc External Direct Solver Backend: MATSOLVERNATIVEHSL
 *
 * Implements symmetric indefinite multifrontal P A P^T = L D L^T direct
 * factorization for PETSc MATSEQSBAIJ (block size bs >= 1) and symmetric
 * MATSEQAIJ matrices via the C99 `native_hsl.h` ABI.
 *
 * Key Storage Identity:
 *   PETSc MATSEQSBAIJ stores the UPPER triangle in CSR format (row r has
 *   sorted columns c >= r). By symmetry (A^T = A), upper-triangle CSR is
 *   mathematically identical to lower-triangle CSC (column r has sorted rows
 *   i >= r). Therefore:
 *     - For bs == 1 and 64-bit PetscInt (double): ZERO-COPY pointers!
 *     - For bs == 1 and 32-bit PetscInt (double): index arrays widened once
 *       in Symbolic; numeric values passed ZERO-COPY on every Numeric call!
 *     - For bs > 1: deterministic O(nnz_lower) scan expands column-major
 *       bs x bs upper blocks directly into sorted lower-triangle CSC without
 *       any sorting.
 *     - For MATSEQAIJ: upper triangle (c >= r) is extracted once in Symbolic
 *       with an index gather map for O(nnz_lower) numeric updates.
 */

#include "petsc_native_hsl.h"
#include "native_hsl.h"

#ifndef NATIVE_HSL_PETSC_MOCK
#include <petsc/private/matimpl.h>
#include <../src/mat/impls/sbaij/seq/sbaij.h>
#include <../src/mat/impls/aij/seq/aij.h>
#endif

#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef enum NativeHslSourceFormat {
    NATIVE_HSL_SRC_NONE          = 0,
    NATIVE_HSL_SRC_SBAIJ_BS1     = 1,
    NATIVE_HSL_SRC_SBAIJ_BLOCKED = 2,
    NATIVE_HSL_SRC_AIJ_SYMMETRIC = 3
} NativeHslSourceFormat;

typedef struct Mat_NativeHSL {
    NativeHslHandle      *handle;
    NativeHslOptions      opts;
    NativeHslStats        last_stats;

    NativeHslSourceFormat src_format;
    int64_t               n;
    int64_t               bs;
    int64_t               mbs;
    int64_t               nnz_lower;
    int64_t               nnz_src;

    /* Cached 0-based lower-triangle CSC buffers (allocated only when needed) */
    int64_t              *col_ptr;      /* NULL on 64-bit PetscInt SBAIJ bs=1 zero-copy path */
    int64_t              *row_idx;      /* NULL on 64-bit PetscInt SBAIJ bs=1 zero-copy path */
    double               *csc_vals;     /* NULL on SBAIJ bs=1 real-double zero-copy path     */
    size_t               *aij_val_map;  /* MATSEQAIJ upper-triangle gather indices           */

    PetscBool             zero_copy_idx;
    PetscBool             zero_copy_val;
    PetscBool             have_symbolic;
    PetscBool             have_factor;
    PetscBool             have_inertia;
    PetscBool             static_reg_from_opts;
    PetscBool             small_piv_from_opts;
} Mat_NativeHSL;

/* ---- Internal helpers ---- */

static inline int NativeHslTypesSameSize(size_t a, size_t b)
{
    return a == b;
}

static const char *NativeHslOrderingName(int32_t ordering)
{
    switch (ordering) {
        case NATIVE_HSL_ORDERING_AUTO:    return "auto";
        case NATIVE_HSL_ORDERING_AMD:     return "amd";
        case NATIVE_HSL_ORDERING_ND:      return "nd";
        case NATIVE_HSL_ORDERING_NATURAL: return "natural";
        default:                          return "unknown";
    }
}

static const char *NativeHslPivotName(int32_t pivot)
{
    switch (pivot) {
        case NATIVE_HSL_PIVOT_APTP: return "aptp";
        case NATIVE_HSL_PIVOT_BK:   return "bk";
        case NATIVE_HSL_PIVOT_ROOK: return "rook";
        default:                    return "unknown";
    }
}

static const char *NativeHslStatusMessage(int32_t rc)
{
    switch (rc) {
        case NATIVE_HSL_OK:                   return "OK";
        case NATIVE_HSL_ERR_INVALID_ARGS:     return "invalid arguments or non-finite input";
        case NATIVE_HSL_ERR_SINGULAR:         return "singular matrix (zero pivot encountered)";
        case NATIVE_HSL_ERR_NUMERIC:          return "numeric or internal solver failure";
        case NATIVE_HSL_ERR_PATTERN_MISMATCH: return "sparsity pattern differs from cached symbolic analysis";
        case NATIVE_HSL_ERR_OOM:              return "memory allocation failed";
        case NATIVE_HSL_ERR_PANIC:            return "caught Rust panic across FFI boundary";
        default:                              return "unknown native-hsl error code";
    }
}

static PetscErrorCode NativeHslFreePatternCache(Mat_NativeHSL *ctx)
{
    PetscFunctionBegin;
    PetscCall(PetscFree(ctx->col_ptr));
    PetscCall(PetscFree(ctx->row_idx));
    PetscCall(PetscFree(ctx->csc_vals));
    PetscCall(PetscFree(ctx->aij_val_map));
    ctx->zero_copy_idx = PETSC_FALSE;
    ctx->zero_copy_val = PETSC_FALSE;
    ctx->nnz_lower     = 0;
    ctx->nnz_src       = 0;
    ctx->src_format    = NATIVE_HSL_SRC_NONE;
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode NativeHslParseOptions(Mat A, Mat_NativeHSL *ctx)
{
    static const char *const orderings[] = {"auto", "amd", "nd", "natural"};
    static const char *const pivots[]    = {"aptp", "bk", "rook"};
    PetscInt                 ival        = 0;
    PetscReal                rval        = 0.0;
    PetscBool                bval        = PETSC_FALSE;
    PetscBool                set         = PETSC_FALSE;
    const char              *prefix      = ((PetscObject)A)->prefix;

    PetscFunctionBegin;
    ctx->static_reg_from_opts = PETSC_FALSE;
    ctx->small_piv_from_opts  = PETSC_FALSE;

    PetscOptionsBegin(PetscObjectComm((PetscObject)A), prefix, "native-hsl Solver Options", "Mat");

    ival = (PetscInt)ctx->opts.ordering;
    PetscCall(PetscOptionsEList(
        "-mat_nativehsl_ordering", "Fill-reducing ordering strategy", "MatGetFactor",
        orderings, 4, orderings[ctx->opts.ordering], &ival, &set
    ));
    if (set) ctx->opts.ordering = (int32_t)ival;

    ival = (PetscInt)ctx->opts.pivot_strategy;
    PetscCall(PetscOptionsEList(
        "-mat_nativehsl_pivot_strategy", "Frontal pivoting strategy", "MatGetFactor",
        pivots, 3, pivots[ctx->opts.pivot_strategy], &ival, &set
    ));
    if (set) ctx->opts.pivot_strategy = (int32_t)ival;

    bval = ctx->opts.scaling ? PETSC_TRUE : PETSC_FALSE;
    PetscCall(PetscOptionsBool(
        "-mat_nativehsl_scaling", "Enable Ruiz symmetric equilibration scaling", "MatGetFactor",
        bval, &bval, &set
    ));
    if (set) ctx->opts.scaling = bval ? 1 : 0;

    ival = (PetscInt)ctx->opts.nemin;
    PetscCall(PetscOptionsInt(
        "-mat_nativehsl_nemin", "Supernode amalgamation threshold (>= 1)", "MatGetFactor",
        ival, &ival, &set
    ));
    if (set) {
        PetscCheck(ival >= 1 && ival <= INT32_MAX, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
                   "-mat_nativehsl_nemin must be >= 1");
        ctx->opts.nemin = (int32_t)ival;
    }

    ival = (PetscInt)ctx->opts.num_threads;
    PetscCall(PetscOptionsInt(
        "-mat_nativehsl_threads", "Worker thread count (0 = automatic physical cores)", "MatGetFactor",
        ival, &ival, &set
    ));
    if (set) {
        PetscCheck(ival >= 0 && ival <= INT32_MAX, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
                   "-mat_nativehsl_threads must be >= 0");
        ctx->opts.num_threads = (int32_t)ival;
    }

    ival = (PetscInt)ctx->opts.max_ir_steps;
    PetscCall(PetscOptionsInt(
        "-mat_nativehsl_max_ir_steps", "Maximum iterative refinement steps (>= 0)", "MatGetFactor",
        ival, &ival, &set
    ));
    if (set) {
        PetscCheck(ival >= 0 && ival <= INT32_MAX, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
                   "-mat_nativehsl_max_ir_steps must be >= 0");
        ctx->opts.max_ir_steps = (int32_t)ival;
    }

    rval = (PetscReal)ctx->opts.pivot_threshold;
    PetscCall(PetscOptionsReal(
        "-mat_nativehsl_pivot_threshold", "Threshold pivoting u in (0, 0.5]", "MatGetFactor",
        rval, &rval, &set
    ));
    if (set) {
        PetscCheck(rval > 0.0 && rval <= 0.5, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
                   "-mat_nativehsl_pivot_threshold must be in (0, 0.5]");
        ctx->opts.pivot_threshold = (double)rval;
    }

    rval = (PetscReal)ctx->opts.small_pivot_tol;
    PetscCall(PetscOptionsReal(
        "-mat_nativehsl_small_pivot_tol", "Zero-pivot tolerance (>= 0)", "MatGetFactor",
        rval, &rval, &set
    ));
    if (set) {
        PetscCheck(rval >= 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
                   "-mat_nativehsl_small_pivot_tol must be >= 0");
        ctx->opts.small_pivot_tol = (double)rval;
        ctx->small_piv_from_opts  = PETSC_TRUE;
    }

    rval = (PetscReal)ctx->opts.static_reg;
    PetscCall(PetscOptionsReal(
        "-mat_nativehsl_static_reg", "Static diagonal regularization (>= 0)", "MatGetFactor",
        rval, &rval, &set
    ));
    if (set) {
        PetscCheck(rval >= 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
                   "-mat_nativehsl_static_reg must be >= 0");
        ctx->opts.static_reg      = (double)rval;
        ctx->static_reg_from_opts = PETSC_TRUE;
    }

    rval = (PetscReal)ctx->opts.ir_tol;
    PetscCall(PetscOptionsReal(
        "-mat_nativehsl_ir_tol", "Iterative refinement target scaled backward error (>= 0)", "MatGetFactor",
        rval, &rval, &set
    ));
    if (set) {
        PetscCheck(rval >= 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
                   "-mat_nativehsl_ir_tol must be >= 0");
        ctx->opts.ir_tol = (double)rval;
    }

    PetscOptionsEnd();
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode NativeHslRecreateHandle(Mat_NativeHSL *ctx)
{
    NativeHslHandle *new_handle = NULL;
    int32_t          rc;

    PetscFunctionBegin;
    rc = native_hsl_create(&ctx->opts, &new_handle);
    PetscCheck(rc == NATIVE_HSL_OK && new_handle != NULL, PETSC_COMM_SELF, PETSC_ERR_LIB,
               "native_hsl_create failed (%d: %s)", (int)rc, NativeHslStatusMessage(rc));
    if (ctx->handle != NULL) {
        (void)native_hsl_destroy(ctx->handle);
    }
    ctx->handle        = new_handle;
    ctx->have_symbolic = PETSC_FALSE;
    ctx->have_factor   = PETSC_FALSE;
    ctx->have_inertia  = PETSC_FALSE;
    PetscFunctionReturn(PETSC_SUCCESS);
}

/*
 * Expand a MATSEQSBAIJ matrix with block size bs > 1 (upper-triangle block CSR,
 * column-major bs x bs blocks) into 0-based lower-triangle scalar CSC pattern.
 *
 * Because block columns bc = j[p] >= br are strictly ascending within block row br,
 * iterating lc in [bc == br ? lr : 0, bs) produces strictly ascending scalar row
 * indices row = bc * bs + lc >= col = br * bs + lr with ZERO sorting.
 */
static PetscErrorCode NativeHslBuildBlockedSbAIJPattern(Mat A, Mat_NativeHSL *ctx)
{
    const Mat_SeqSBAIJ *a   = (const Mat_SeqSBAIJ *)A->data;
    const int64_t       bs  = (int64_t)A->rmap->bs;
    const int64_t       mbs = (int64_t)a->mbs;
    const int64_t       n   = mbs * bs;
    int64_t             nnz_lower = 0;
    int64_t             br, lr, p, bc, lc;
    int64_t             pos = 0;

    PetscFunctionBegin;
    PetscCheck(n == (int64_t)A->rmap->n && mbs == (int64_t)a->nbs, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG,
               "MATSEQSBAIJ block dimensions inconsistent (mbs=%lld, nbs=%lld, bs=%lld, n=%lld)",
               (long long)mbs, (long long)a->nbs, (long long)bs, (long long)A->rmap->n);

    /* Pass 1: count scalar lower-triangle nonzeros */
    for (br = 0; br < mbs; ++br) {
        const PetscInt row_start = a->i[br];
        const PetscInt row_end   = a->i[br + 1];
        for (p = (int64_t)row_start; p < (int64_t)row_end; ++p) {
            bc = (int64_t)a->j[p];
            PetscCheck(bc >= br && bc < mbs, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE,
                       "MATSEQSBAIJ block column index %lld out of upper-triangle range [%lld, %lld)",
                       (long long)bc, (long long)br, (long long)mbs);
            if (bc == br) {
                nnz_lower += (bs * (bs + 1)) / 2;
            } else {
                nnz_lower += bs * bs;
            }
        }
    }

    PetscCall(PetscMalloc1((size_t)(n + 1), &ctx->col_ptr));
    if (nnz_lower > 0) {
        PetscCall(PetscMalloc1((size_t)nnz_lower, &ctx->row_idx));
        PetscCall(PetscMalloc1((size_t)nnz_lower, &ctx->csc_vals));
    }

    /* Pass 2: populate col_ptr and strictly ascending row_idx */
    ctx->col_ptr[0] = 0;
    for (br = 0; br < mbs; ++br) {
        const PetscInt row_start = a->i[br];
        const PetscInt row_end   = a->i[br + 1];
        for (lr = 0; lr < bs; ++lr) {
            const int64_t col = br * bs + lr;
            for (p = (int64_t)row_start; p < (int64_t)row_end; ++p) {
                bc = (int64_t)a->j[p];
                lc = (bc == br) ? lr : 0;
                for (; lc < bs; ++lc) {
                    ctx->row_idx[pos++] = bc * bs + lc;
                }
            }
            ctx->col_ptr[col + 1] = pos;
        }
    }

    PetscCheck(pos == nnz_lower, PETSC_COMM_SELF, PETSC_ERR_PLIB,
               "Blocked SBAIJ expansion mismatch (%lld vs %lld)", (long long)pos, (long long)nnz_lower);

    ctx->src_format    = NATIVE_HSL_SRC_SBAIJ_BLOCKED;
    ctx->n             = n;
    ctx->bs            = bs;
    ctx->mbs           = mbs;
    ctx->nnz_lower     = nnz_lower;
    ctx->nnz_src       = (int64_t)a->i[mbs];
    ctx->zero_copy_idx = PETSC_FALSE;
    ctx->zero_copy_val = PETSC_FALSE;
    PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode NativeHslFillBlockedSbAIJValues(Mat A, Mat_NativeHSL *ctx)
{
    const Mat_SeqSBAIJ *a   = (const Mat_SeqSBAIJ *)A->data;
    const int64_t       bs  = ctx->bs;
    const int64_t       bs2 = bs * bs;
    const int64_t       mbs = ctx->mbs;
    int64_t             br, lr, p, bc, lc;
    int64_t             pos = 0;

    PetscFunctionBegin;
    PetscCheck((int64_t)a->i[mbs] == ctx->nnz_src, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
               "MATSEQSBAIJ block count changed between Symbolic (%lld) and Numeric (%lld)",
               (long long)ctx->nnz_src, (long long)a->i[mbs]);

    for (br = 0; br < mbs; ++br) {
        const PetscInt row_start = a->i[br];
        const PetscInt row_end   = a->i[br + 1];
        for (lr = 0; lr < bs; ++lr) {
            for (p = (int64_t)row_start; p < (int64_t)row_end; ++p) {
                const MatScalar *blk = a->a + (size_t)p * (size_t)bs2;
                bc = (int64_t)a->j[p];
                lc = (bc == br) ? lr : 0;
                for (; lc < bs; ++lc) {
                    /* PETSc SeqSBAIJ stores each bs x bs block in column-major order:
                     * entry (lr, lc) is at blk[lc * bs + lr]. */
                    ctx->csc_vals[pos++] = (double)blk[lc * bs + lr];
                }
            }
        }
    }

    PetscCheck(pos == ctx->nnz_lower, PETSC_COMM_SELF, PETSC_ERR_PLIB,
               "Blocked SBAIJ value fill mismatch (%lld vs %lld)", (long long)pos, (long long)ctx->nnz_lower);
    PetscFunctionReturn(PETSC_SUCCESS);
}

/*
 * Extract the upper triangle (c >= r) from a symmetric MATSEQAIJ (full CSR)
 * as a 0-based lower-triangle CSC structure + O(nnz_lower) gather map.
 */
static PetscErrorCode NativeHslBuildSeqAIJPattern(Mat A, Mat_NativeHSL *ctx)
{
    const Mat_SeqAIJ *a         = (const Mat_SeqAIJ *)A->data;
    const int64_t     n         = (int64_t)A->rmap->n;
    int64_t           nnz_lower = 0;
    int64_t           r, p, pos = 0;

    PetscFunctionBegin;
    for (r = 0; r < n; ++r) {
        for (p = (int64_t)a->i[r]; p < (int64_t)a->i[r + 1]; ++p) {
            if ((int64_t)a->j[p] >= r) {
                nnz_lower++;
            }
        }
    }

    PetscCall(PetscMalloc1((size_t)(n + 1), &ctx->col_ptr));
    if (nnz_lower > 0) {
        PetscCall(PetscMalloc1((size_t)nnz_lower, &ctx->row_idx));
        PetscCall(PetscMalloc1((size_t)nnz_lower, &ctx->csc_vals));
        PetscCall(PetscMalloc1((size_t)nnz_lower, &ctx->aij_val_map));
    }

    ctx->col_ptr[0] = 0;
    for (r = 0; r < n; ++r) {
        for (p = (int64_t)a->i[r]; p < (int64_t)a->i[r + 1]; ++p) {
            const int64_t c = (int64_t)a->j[p];
            if (c >= r) {
                ctx->row_idx[pos]     = c;
                ctx->aij_val_map[pos] = (size_t)p;
                pos++;
            }
        }
        ctx->col_ptr[r + 1] = pos;
    }

    ctx->src_format    = NATIVE_HSL_SRC_AIJ_SYMMETRIC;
    ctx->n             = n;
    ctx->bs            = 1;
    ctx->mbs           = n;
    ctx->nnz_lower     = nnz_lower;
    ctx->nnz_src       = (int64_t)a->i[n];
    ctx->zero_copy_idx = PETSC_FALSE;
    ctx->zero_copy_val = PETSC_FALSE;
    PetscFunctionReturn(PETSC_SUCCESS);
}

/* ---- Core PETSc Factor / Solve / Inertia / Lifecycle Methods ---- */

PETSC_EXTERN PetscErrorCode MatFactorGetSolverType_NativeHSL(Mat F, MatSolverType *type)
{
    PetscFunctionBegin;
    PetscCheck(F != NULL && type != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_NULL, "Null argument");
    *type = MATSOLVERNATIVEHSL;
    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatCholeskyFactorSymbolic_NativeHSL(
    Mat F, Mat A, IS r, const MatFactorInfo *info
)
{
    Mat_NativeHSL *ctx = (Mat_NativeHSL *)F->data;
    PetscBool      is_sbaij = PETSC_FALSE;
    PetscBool      is_aij   = PETSC_FALSE;
    int64_t        n;
    const int64_t *col_ptr  = NULL;
    const int64_t *row_idx  = NULL;
    int32_t        rc;

    PetscFunctionBegin;
    (void)r; /* native-hsl computes its own fill-reducing ordering (AUTO/AMD/ND/NATURAL) */
    PetscCheck(ctx != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Mat_NativeHSL context is NULL");
    PetscCheck(A != NULL && A->assembled, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
               "Input matrix A must be assembled before symbolic factorization");
    PetscCheck(A->rmap->n == A->cmap->n && A->rmap->n > 0, PETSC_COMM_SELF, PETSC_ERR_ARG_SIZ,
               "MATSOLVERNATIVEHSL requires a non-empty square sequential matrix");

#if defined(PETSC_USE_COMPLEX)
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "MATSOLVERNATIVEHSL only supports real double precision matrices");
#endif

    /* Honor MatFactorInfo shiftamount if user requested MAT_SHIFT_NONZERO without CLI override */
    if (info != NULL && !ctx->static_reg_from_opts) {
        const MatFactorShiftType stype = (MatFactorShiftType)(int)info->shifttype;
        double desired_reg = 0.0;
        if ((stype == MAT_SHIFT_NONZERO || stype == MAT_SHIFT_POSITIVE_DEFINITE) && info->shiftamount > 0.0) {
            desired_reg = (double)info->shiftamount;
        }
        if (desired_reg != ctx->opts.static_reg) {
            ctx->opts.static_reg = desired_reg;
            PetscCall(NativeHslRecreateHandle(ctx));
        }
    }

    if (ctx->handle == NULL) {
        PetscCall(NativeHslRecreateHandle(ctx));
    }

    /* Reset any previous cached sparsity structure (safe on repeated Symbolic calls) */
    PetscCall(NativeHslFreePatternCache(ctx));
    ctx->have_symbolic = PETSC_FALSE;
    ctx->have_factor   = PETSC_FALSE;
    ctx->have_inertia  = PETSC_FALSE;
    F->factorerrortype = MAT_FACTOR_NOERROR;

    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQSBAIJ, &is_sbaij));
    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJ, &is_aij));
    PetscCheck(is_sbaij || is_aij, PETSC_COMM_SELF, PETSC_ERR_SUP,
               "MATSOLVERNATIVEHSL supports MATSEQSBAIJ and MATSEQAIJ (got '%s')",
               ((PetscObject)A)->type_name ? ((PetscObject)A)->type_name : "(null)");

    n = (int64_t)A->rmap->n;

    if (is_sbaij) {
        const Mat_SeqSBAIJ *a  = (const Mat_SeqSBAIJ *)A->data;
        const int64_t       bs = (int64_t)A->rmap->bs;
        PetscCheck(a != NULL && bs >= 1, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Invalid MATSEQSBAIJ data");

        if (bs == 1) {
            const int64_t nnz = (int64_t)a->i[n];
            ctx->src_format = NATIVE_HSL_SRC_SBAIJ_BS1;
            ctx->n          = n;
            ctx->bs         = 1;
            ctx->mbs        = n;
            ctx->nnz_lower  = nnz;
            ctx->nnz_src    = nnz;

            if (NativeHslTypesSameSize(sizeof(PetscInt), sizeof(int64_t))) {
                /* Zero-copy index path: upper-triangle CSR == lower-triangle CSC */
                ctx->zero_copy_idx = PETSC_TRUE;
                col_ptr            = (const int64_t *)a->i;
                row_idx            = (const int64_t *)a->j;
            } else {
                /* 32-bit PetscInt: widen once in Symbolic, reuse across all Numeric calls */
                int64_t k;
                ctx->zero_copy_idx = PETSC_FALSE;
                PetscCall(PetscMalloc1((size_t)(n + 1), &ctx->col_ptr));
                for (k = 0; k <= n; ++k) {
                    ctx->col_ptr[k] = (int64_t)a->i[k];
                }
                if (nnz > 0) {
                    PetscCall(PetscMalloc1((size_t)nnz, &ctx->row_idx));
                    for (k = 0; k < nnz; ++k) {
                        ctx->row_idx[k] = (int64_t)a->j[k];
                    }
                }
                col_ptr = ctx->col_ptr;
                row_idx = ctx->row_idx;
            }

            if (NativeHslTypesSameSize(sizeof(MatScalar), sizeof(double))) {
                ctx->zero_copy_val = PETSC_TRUE;
            } else {
                ctx->zero_copy_val = PETSC_FALSE;
                if (nnz > 0) {
                    PetscCall(PetscMalloc1((size_t)nnz, &ctx->csc_vals));
                }
            }
        } else {
            PetscCall(NativeHslBuildBlockedSbAIJPattern(A, ctx));
            col_ptr = ctx->col_ptr;
            row_idx = ctx->row_idx;
        }
    } else {
        PetscCall(NativeHslBuildSeqAIJPattern(A, ctx));
        col_ptr = ctx->col_ptr;
        row_idx = ctx->row_idx;
    }

    rc = native_hsl_analyze_csc(ctx->handle, ctx->n, col_ptr, row_idx);
    PetscCheck(rc == NATIVE_HSL_OK, PETSC_COMM_SELF, PETSC_ERR_LIB,
               "native_hsl_analyze_csc failed (%d: %s)", (int)rc, NativeHslStatusMessage(rc));

    (void)native_hsl_get_stats(ctx->handle, &ctx->last_stats);
    ctx->have_symbolic = PETSC_TRUE;

    /* Wire numeric/solve operations onto factor matrix F.
     * Note: MatGetInertia is dispatched via "MatGetInertia_C" composed in MatGetFactor. */
    F->ops->choleskyfactornumeric = MatCholeskyFactorNumeric_NativeHSL;
    F->ops->solve                 = MatSolve_NativeHSL;
    F->ops->solvetranspose        = MatSolve_NativeHSL;     /* Symmetric: A^T = A */
    F->ops->matsolve              = MatMatSolve_NativeHSL;
    F->ops->matsolvetranspose     = MatMatSolve_NativeHSL;  /* Symmetric: A^T = A */

    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatCholeskyFactorNumeric_NativeHSL(
    Mat F, Mat A, const MatFactorInfo *info
)
{
    Mat_NativeHSL *ctx     = (Mat_NativeHSL *)F->data;
    const int64_t *col_ptr = NULL;
    const int64_t *row_idx = NULL;
    const double  *values  = NULL;
    int32_t        rc;

    PetscFunctionBegin;
    PetscCheck(ctx != NULL && ctx->handle != NULL && ctx->have_symbolic, PETSC_COMM_SELF,
               PETSC_ERR_ARG_WRONGSTATE, "MatCholeskyFactorSymbolic must be called before Numeric");
    PetscCheck(A != NULL && A->assembled, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
               "Input matrix A must be assembled before numeric factorization");
    PetscCheck((int64_t)A->rmap->n == ctx->n && (int64_t)A->cmap->n == ctx->n, PETSC_COMM_SELF,
               PETSC_ERR_ARG_INCOMP, "Matrix dimension changed between Symbolic (%lld) and Numeric (%lld)",
               (long long)ctx->n, (long long)A->rmap->n);

    /* If info->shiftamount changed dynamically between numeric calls, update & re-analyze */
    if (info != NULL && !ctx->static_reg_from_opts) {
        const MatFactorShiftType stype = (MatFactorShiftType)(int)info->shifttype;
        double desired_reg = 0.0;
        if ((stype == MAT_SHIFT_NONZERO || stype == MAT_SHIFT_POSITIVE_DEFINITE) && info->shiftamount > 0.0) {
            desired_reg = (double)info->shiftamount;
        }
        if (desired_reg != ctx->opts.static_reg) {
            PetscCall(MatCholeskyFactorSymbolic_NativeHSL(F, A, NULL, info));
        }
    }

    ctx->have_factor   = PETSC_FALSE;
    ctx->have_inertia  = PETSC_FALSE;
    F->factorerrortype = MAT_FACTOR_NOERROR;

    if (ctx->src_format == NATIVE_HSL_SRC_SBAIJ_BS1) {
        const Mat_SeqSBAIJ *a = (const Mat_SeqSBAIJ *)A->data;
        PetscCheck((int64_t)a->i[ctx->n] == ctx->nnz_lower, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
                   "MATSEQSBAIJ nnz changed between Symbolic (%lld) and Numeric (%lld)",
                   (long long)ctx->nnz_lower, (long long)a->i[ctx->n]);

        col_ptr = ctx->zero_copy_idx ? (const int64_t *)a->i : ctx->col_ptr;
        row_idx = ctx->zero_copy_idx ? (const int64_t *)a->j : ctx->row_idx;

        if (ctx->zero_copy_val) {
            values = (const double *)a->a;
        } else {
            int64_t k;
            for (k = 0; k < ctx->nnz_lower; ++k) {
                ctx->csc_vals[k] = (double)a->a[k];
            }
            values = ctx->csc_vals;
        }
    } else if (ctx->src_format == NATIVE_HSL_SRC_SBAIJ_BLOCKED) {
        PetscCall(NativeHslFillBlockedSbAIJValues(A, ctx));
        col_ptr = ctx->col_ptr;
        row_idx = ctx->row_idx;
        values  = ctx->csc_vals;
    } else if (ctx->src_format == NATIVE_HSL_SRC_AIJ_SYMMETRIC) {
        const Mat_SeqAIJ *a = (const Mat_SeqAIJ *)A->data;
        int64_t           k;
        PetscCheck((int64_t)a->i[ctx->n] == ctx->nnz_src, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
                   "MATSEQAIJ nnz changed between Symbolic (%lld) and Numeric (%lld)",
                   (long long)ctx->nnz_src, (long long)a->i[ctx->n]);
        for (k = 0; k < ctx->nnz_lower; ++k) {
            ctx->csc_vals[k] = (double)a->a[ctx->aij_val_map[k]];
        }
        col_ptr = ctx->col_ptr;
        row_idx = ctx->row_idx;
        values  = ctx->csc_vals;
    } else {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "Unsupported cached source matrix format");
    }

    rc = native_hsl_factor_csc(ctx->handle, ctx->n, col_ptr, row_idx, values);
    (void)native_hsl_get_stats(ctx->handle, &ctx->last_stats);

    if (rc == NATIVE_HSL_ERR_SINGULAR || ctx->last_stats.inertia_zero > 0) {
        F->factorerrortype             = MAT_FACTOR_NUMERIC_ZEROPIVOT;
        F->factorerror_zeropivot_value = 0.0;
        F->factorerror_zeropivot_row   = -1;
        ctx->have_factor               = PETSC_FALSE;
        ctx->have_inertia              = PETSC_TRUE;
        if (F->erroriffailure) {
            SETERRQ(PETSC_COMM_SELF, PETSC_ERR_MAT_CH_ZRPVT,
                    "MATSOLVERNATIVEHSL detected singular matrix (%lld zero pivot(s))",
                    (long long)ctx->last_stats.inertia_zero);
        }
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    if (rc == NATIVE_HSL_ERR_INVALID_ARGS) {
        F->factorerrortype = MAT_FACTOR_OTHER;
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG,
                "native_hsl_factor_csc rejected input (%d: %s)", (int)rc, NativeHslStatusMessage(rc));
    }

    if (rc == NATIVE_HSL_ERR_PATTERN_MISMATCH) {
        F->factorerrortype = MAT_FACTOR_OTHER;
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
                "native_hsl_factor_csc pattern mismatch (%d: %s)", (int)rc, NativeHslStatusMessage(rc));
    }

    if (rc == NATIVE_HSL_ERR_OOM) {
        F->factorerrortype = MAT_FACTOR_OUTMEMORY;
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_MEM,
                "native_hsl_factor_csc out of memory (%d: %s)", (int)rc, NativeHslStatusMessage(rc));
    }

    if (rc != NATIVE_HSL_OK) {
        F->factorerrortype = MAT_FACTOR_OTHER;
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB,
                "native_hsl_factor_csc failed (%d: %s)", (int)rc, NativeHslStatusMessage(rc));
    }

    F->factorerrortype = MAT_FACTOR_NOERROR;
    F->assembled       = PETSC_TRUE;
    ctx->have_factor   = PETSC_TRUE;
    ctx->have_inertia  = PETSC_TRUE;
    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatSolve_NativeHSL(Mat F, Vec b, Vec x)
{
    Mat_NativeHSL     *ctx = (Mat_NativeHSL *)F->data;
    PetscInt           nb = 0, nx = 0;
    const PetscScalar *barray = NULL;
    PetscScalar       *xarray = NULL;
    int32_t            rc;

    PetscFunctionBegin;
    PetscCheck(ctx != NULL && ctx->handle != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
               "Mat_NativeHSL context is not initialized");
    if (F->factorerrortype == MAT_FACTOR_NUMERIC_ZEROPIVOT) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_MAT_CH_ZRPVT,
                "Cannot solve: numeric factorization encountered a zero pivot");
    }
    PetscCheck(ctx->have_factor, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
               "MatCholeskyFactorNumeric must succeed before MatSolve");

    PetscCall(VecGetLocalSize(b, &nb));
    PetscCall(VecGetLocalSize(x, &nx));
    PetscCheck((int64_t)nb == ctx->n && (int64_t)nx == ctx->n, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP,
               "Vector sizes (%lld, %lld) do not match factor dimension (%lld)",
               (long long)nb, (long long)nx, (long long)ctx->n);

    if (b == x) {
        /* In-place solve: avoid double-locking the same Vec; native_hsl_solve is alias-safe */
        PetscCall(VecGetArray(x, &xarray));
        barray = (const PetscScalar *)xarray;
    } else {
        PetscCall(VecGetArrayRead(b, &barray));
        PetscCall(VecGetArrayWrite(x, &xarray));
    }

    if (NativeHslTypesSameSize(sizeof(PetscScalar), sizeof(double))) {
        rc = native_hsl_solve(ctx->handle, ctx->n, (const double *)barray, (double *)xarray);
    } else {
        double *tmp_b = NULL;
        double *tmp_x = NULL;
        int64_t i;
        PetscCall(PetscMalloc1((size_t)ctx->n, &tmp_b));
        PetscCall(PetscMalloc1((size_t)ctx->n, &tmp_x));
        for (i = 0; i < ctx->n; ++i) tmp_b[i] = (double)barray[i];
        rc = native_hsl_solve(ctx->handle, ctx->n, tmp_b, tmp_x);
        if (rc == NATIVE_HSL_OK) {
            for (i = 0; i < ctx->n; ++i) xarray[i] = (PetscScalar)tmp_x[i];
        }
        PetscCall(PetscFree(tmp_b));
        PetscCall(PetscFree(tmp_x));
    }

    if (b == x) {
        PetscCall(VecRestoreArray(x, &xarray));
    } else {
        PetscCall(VecRestoreArrayRead(b, &barray));
        PetscCall(VecRestoreArrayWrite(x, &xarray));
    }

    PetscCheck(rc == NATIVE_HSL_OK, PETSC_COMM_SELF, PETSC_ERR_LIB,
               "native_hsl_solve failed (%d: %s)", (int)rc, NativeHslStatusMessage(rc));

    (void)native_hsl_get_stats(ctx->handle, &ctx->last_stats);
    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatMatSolve_NativeHSL(Mat F, Mat B, Mat X)
{
    Mat_NativeHSL     *ctx = (Mat_NativeHSL *)F->data;
    PetscInt           bm = 0, bn = 0, xm = 0, xn = 0;
    PetscInt           ldb = 0, ldx = 0;
    const PetscScalar *barray = NULL;
    PetscScalar       *xarray = NULL;
    PetscInt           j;
    int32_t            rc = NATIVE_HSL_OK;

    PetscFunctionBegin;
    PetscCheck(ctx != NULL && ctx->handle != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
               "Mat_NativeHSL context is not initialized");
    if (F->factorerrortype == MAT_FACTOR_NUMERIC_ZEROPIVOT) {
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_MAT_CH_ZRPVT,
                "Cannot solve: numeric factorization encountered a zero pivot");
    }
    PetscCheck(ctx->have_factor, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
               "MatCholeskyFactorNumeric must succeed before MatMatSolve");

    PetscCall(MatGetSize(B, &bm, &bn));
    PetscCall(MatGetSize(X, &xm, &xn));
    PetscCheck((int64_t)bm == ctx->n && (int64_t)xm == ctx->n && bn == xn, PETSC_COMM_SELF,
               PETSC_ERR_ARG_INCOMP, "Incompatible MatMatSolve dimensions: F(%lld) B(%lldx%lld) X(%lldx%lld)",
               (long long)ctx->n, (long long)bm, (long long)bn, (long long)xm, (long long)xn);

    if (bn == 0) {
        PetscFunctionReturn(PETSC_SUCCESS);
    }

    if (B == X) {
        PetscCall(MatDenseGetArray(X, &xarray));
        PetscCall(MatDenseGetLDA(X, &ldx));
        barray = (const PetscScalar *)xarray;
        ldb    = ldx;
    } else {
        PetscCall(MatDenseGetArrayRead(B, &barray));
        PetscCall(MatDenseGetLDA(B, &ldb));
        PetscCall(MatDenseGetArrayWrite(X, &xarray));
        PetscCall(MatDenseGetLDA(X, &ldx));
    }

    PetscCheck(ldb >= bm && ldx >= xm, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG,
               "Invalid dense leading dimensions (ldb=%lld, ldx=%lld, m=%lld)",
               (long long)ldb, (long long)ldx, (long long)bm);

    if (NativeHslTypesSameSize(sizeof(PetscScalar), sizeof(double))) {
        for (j = 0; j < bn; ++j) {
            const double *rhs_col = (const double *)(barray + (size_t)j * (size_t)ldb);
            double       *sol_col = (double *)(xarray + (size_t)j * (size_t)ldx);
            rc = native_hsl_solve(ctx->handle, ctx->n, rhs_col, sol_col);
            if (rc != NATIVE_HSL_OK) break;
        }
    } else {
        double *tmp_b = NULL;
        double *tmp_x = NULL;
        int64_t i;
        PetscCall(PetscMalloc1((size_t)ctx->n, &tmp_b));
        PetscCall(PetscMalloc1((size_t)ctx->n, &tmp_x));
        for (j = 0; j < bn; ++j) {
            const PetscScalar *rhs_col = barray + (size_t)j * (size_t)ldb;
            PetscScalar       *sol_col = xarray + (size_t)j * (size_t)ldx;
            for (i = 0; i < ctx->n; ++i) tmp_b[i] = (double)rhs_col[i];
            rc = native_hsl_solve(ctx->handle, ctx->n, tmp_b, tmp_x);
            if (rc != NATIVE_HSL_OK) break;
            for (i = 0; i < ctx->n; ++i) sol_col[i] = (PetscScalar)tmp_x[i];
        }
        PetscCall(PetscFree(tmp_b));
        PetscCall(PetscFree(tmp_x));
    }

    if (B == X) {
        PetscCall(MatDenseRestoreArray(X, &xarray));
    } else {
        PetscCall(MatDenseRestoreArrayRead(B, &barray));
        PetscCall(MatDenseRestoreArrayWrite(X, &xarray));
    }

    PetscCheck(rc == NATIVE_HSL_OK, PETSC_COMM_SELF, PETSC_ERR_LIB,
               "native_hsl_solve failed in MatMatSolve (%d: %s)", (int)rc, NativeHslStatusMessage(rc));

    (void)native_hsl_get_stats(ctx->handle, &ctx->last_stats);
    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatGetInertia_NativeHSL(
    Mat F, PetscInt *nneg, PetscInt *nzero, PetscInt *npos
)
{
    Mat_NativeHSL *ctx = (Mat_NativeHSL *)F->data;
    NativeHslStats stats;

    PetscFunctionBegin;
    PetscCheck(ctx != NULL && ctx->handle != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
               "Mat_NativeHSL context is not initialized");
    PetscCheck(ctx->have_factor || ctx->have_inertia, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE,
               "MatCholeskyFactorNumeric must be called before MatGetInertia");

    if (native_hsl_get_stats(ctx->handle, &stats) != NATIVE_HSL_OK) {
        stats = ctx->last_stats;
    } else {
        ctx->last_stats = stats;
    }

    /* PETSc parameter order is (nneg, nzero, npos) — any pointer may be NULL */
    if (nneg)  *nneg  = (PetscInt)stats.inertia_neg;
    if (nzero) *nzero = (PetscInt)stats.inertia_zero;
    if (npos)  *npos  = (PetscInt)stats.inertia_pos;

    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatGetInfo_NativeHSL(Mat F, MatInfoType flag, MatInfo *info)
{
    Mat_NativeHSL *ctx = (Mat_NativeHSL *)F->data;

    PetscFunctionBegin;
    (void)flag;
    PetscCheck(ctx != NULL && info != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_NULL, "Null argument");
    memset(info, 0, sizeof(*info));
    info->block_size   = (double)(ctx->bs > 0 ? ctx->bs : 1);
    info->nz_allocated = (double)ctx->last_stats.nnz_l;
    info->nz_used      = (double)ctx->last_stats.nnz_l;
    if (ctx->last_stats.nnz_a > 0) {
        info->fill_ratio_needed = (double)ctx->last_stats.nnz_l / (double)ctx->last_stats.nnz_a;
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatView_NativeHSL(Mat F, PetscViewer viewer)
{
    Mat_NativeHSL *ctx     = (Mat_NativeHSL *)F->data;
    PetscBool      isascii = PETSC_FALSE;

    PetscFunctionBegin;
    if (!viewer || !ctx) PetscFunctionReturn(PETSC_SUCCESS);
    PetscCall(PetscObjectTypeCompare((PetscObject)viewer, PETSCVIEWERASCII, &isascii));
    if (!isascii) PetscFunctionReturn(PETSC_SUCCESS);

    PetscCall(PetscViewerASCIIPrintf(viewer, "native-hsl run parameters:\n"));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  ordering: %s\n", NativeHslOrderingName(ctx->opts.ordering)));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  pivot_strategy: %s (u = %g, small_pivot_tol = %g, static_reg = %g)\n",
                                     NativeHslPivotName(ctx->opts.pivot_strategy),
                                     ctx->opts.pivot_threshold,
                                     ctx->opts.small_pivot_tol,
                                     ctx->opts.static_reg));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  scaling: %s, nemin: %d, threads: %d, max_ir_steps: %d (ir_tol = %g)\n",
                                     ctx->opts.scaling ? "ruiz" : "off",
                                     (int)ctx->opts.nemin,
                                     (int)ctx->opts.num_threads,
                                     (int)ctx->opts.max_ir_steps,
                                     ctx->opts.ir_tol));
    PetscCall(PetscViewerASCIIPrintf(viewer, "  zero_copy_idx: %s, zero_copy_val: %s\n",
                                     ctx->zero_copy_idx ? "yes" : "no",
                                     ctx->zero_copy_val ? "yes" : "no"));

    if (ctx->have_symbolic) {
        const NativeHslStats *s = &ctx->last_stats;
        PetscCall(PetscViewerASCIIPrintf(viewer, "  n: %lld, nnz_a: %lld, nnz_l: %lld, supernodes: %lld, max_front: %lld\n",
                                         (long long)s->n, (long long)s->nnz_a, (long long)s->nnz_l,
                                         (long long)s->num_supernodes, (long long)s->max_front_size));
    }
    if (ctx->have_factor || ctx->have_inertia) {
        const NativeHslStats *s = &ctx->last_stats;
        PetscCall(PetscViewerASCIIPrintf(viewer, "  pivots_2x2: %lld, delayed: %lld, zero: %lld\n",
                                         (long long)s->num_2x2_pivots,
                                         (long long)s->num_delayed_pivots,
                                         (long long)s->num_zero_pivots));
        PetscCall(PetscViewerASCIIPrintf(viewer, "  inertia (neg, zero, pos): (%lld, %lld, %lld)\n",
                                         (long long)s->inertia_neg,
                                         (long long)s->inertia_zero,
                                         (long long)s->inertia_pos));
        PetscCall(PetscViewerASCIIPrintf(viewer, "  timing ms (sym/fac/sol): %.3f / %.3f / %.3f, ir_steps: %lld, berr: %.3e\n",
                                         s->symbolic_ms, s->factor_ms, s->solve_ms,
                                         (long long)s->ir_steps, s->backward_error));
    }
    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatDestroy_NativeHSL(Mat F)
{
    Mat_NativeHSL *ctx = (Mat_NativeHSL *)F->data;

    PetscFunctionBegin;
    if (ctx != NULL) {
        if (ctx->handle != NULL) {
            (void)native_hsl_destroy(ctx->handle);
            ctx->handle = NULL;
        }
        PetscCall(NativeHslFreePatternCache(ctx));
        PetscCall(PetscFree(F->data));
    }

    PetscCall(PetscObjectComposeFunction((PetscObject)F, "MatFactorGetSolverType_C", NULL));
    PetscCall(PetscObjectComposeFunction((PetscObject)F, "MatGetInertia_C", NULL));
    PetscFunctionReturn(PETSC_SUCCESS);
}

/* ---- Shared Factor Factory + Type-Specific MatGetFactor Entry Points ---- */

static PetscErrorCode MatGetFactor_Common_NativeHSL(Mat A, MatFactorType ftype, Mat *F)
{
    Mat            B   = NULL;
    Mat_NativeHSL *ctx = NULL;
    int32_t        rc;

    PetscFunctionBegin;
    PetscCheck(A != NULL && F != NULL, PETSC_COMM_SELF, PETSC_ERR_ARG_NULL, "Null argument");
    PetscCheck(ftype == MAT_FACTOR_CHOLESKY, PETSC_COMM_SELF, PETSC_ERR_SUP,
               "MATSOLVERNATIVEHSL only supports MAT_FACTOR_CHOLESKY (symmetric indefinite LDL^T)");
    PetscCheck(A->rmap->N == A->cmap->N && A->rmap->n == A->cmap->n, PETSC_COMM_SELF,
               PETSC_ERR_ARG_WRONG, "MATSOLVERNATIVEHSL requires a square matrix");

#if defined(PETSC_USE_COMPLEX)
    SETERRQ(PETSC_COMM_SELF, PETSC_ERR_SUP, "MATSOLVERNATIVEHSL only supports real double precision matrices");
#endif

    PetscCall(MatCreate(PetscObjectComm((PetscObject)A), &B));
    PetscCall(MatSetSizes(B, A->rmap->n, A->cmap->n, A->rmap->N, A->cmap->N));
    PetscCall(PetscStrallocpy(MATSOLVERNATIVEHSL, &((PetscObject)B)->type_name));
    PetscCall(PetscStrallocpy(MATSOLVERNATIVEHSL, &B->solvertype));
    PetscCall(MatSetUp(B));

    PetscCall(PetscNew(&ctx));
    rc = native_hsl_default_options(&ctx->opts);
    if (rc != NATIVE_HSL_OK) {
        PetscCall(PetscFree(ctx));
        PetscCall(MatDestroy(&B));
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB,
                "native_hsl_default_options failed (%d: %s)", (int)rc, NativeHslStatusMessage(rc));
    }

    if (NativeHslParseOptions(A, ctx) != PETSC_SUCCESS) {
        PetscCall(PetscFree(ctx));
        PetscCall(MatDestroy(&B));
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "Invalid -mat_nativehsl_* PETSc option");
    }

    rc = native_hsl_create(&ctx->opts, &ctx->handle);
    if (rc != NATIVE_HSL_OK || ctx->handle == NULL) {
        PetscCall(PetscFree(ctx));
        PetscCall(MatDestroy(&B));
        SETERRQ(PETSC_COMM_SELF, PETSC_ERR_LIB,
                "native_hsl_create failed (%d: %s)", (int)rc, NativeHslStatusMessage(rc));
    }

    B->data                        = ctx;
    B->factortype                  = ftype;
    B->factorerrortype             = MAT_FACTOR_NOERROR;
    B->assembled                   = PETSC_TRUE;
    B->preallocated                = PETSC_TRUE;
    B->trivialsymbolic             = PETSC_FALSE;
    B->ops->choleskyfactorsymbolic = MatCholeskyFactorSymbolic_NativeHSL;
    B->ops->destroy                = MatDestroy_NativeHSL;
    B->ops->view                   = MatView_NativeHSL;
    B->ops->getinfo                = MatGetInfo_NativeHSL;

    PetscCall(PetscObjectComposeFunction((PetscObject)B, "MatFactorGetSolverType_C", MatFactorGetSolverType_NativeHSL));
    PetscCall(PetscObjectComposeFunction((PetscObject)B, "MatGetInertia_C", MatGetInertia_NativeHSL));

    *F = B;
    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatGetFactor_seqsbaij_nativehsl(Mat A, MatFactorType ftype, Mat *F)
{
    PetscBool is_sbaij = PETSC_FALSE;

    PetscFunctionBegin;
    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQSBAIJ, &is_sbaij));
    PetscCheck(is_sbaij, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG,
               "MatGetFactor_seqsbaij_nativehsl requires MATSEQSBAIJ");
    PetscCall(MatGetFactor_Common_NativeHSL(A, ftype, F));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatGetFactor_seqaij_nativehsl(Mat A, MatFactorType ftype, Mat *F)
{
    PetscBool is_aij = PETSC_FALSE;

    PetscFunctionBegin;
    PetscCall(PetscObjectTypeCompare((PetscObject)A, MATSEQAIJ, &is_aij));
    PetscCheck(is_aij, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG,
               "MatGetFactor_seqaij_nativehsl requires MATSEQAIJ");
    PetscCall(MatGetFactor_Common_NativeHSL(A, ftype, F));
    PetscFunctionReturn(PETSC_SUCCESS);
}

PETSC_EXTERN PetscErrorCode MatSolverTypeRegister_NativeHSL(void)
{
    PetscFunctionBegin;
    PetscCall(MatSolverTypeRegister(MATSOLVERNATIVEHSL, MATSEQSBAIJ, MAT_FACTOR_CHOLESKY,
                                    MatGetFactor_seqsbaij_nativehsl));
    PetscCall(MatSolverTypeRegister(MATSOLVERNATIVEHSL, MATSEQAIJ, MAT_FACTOR_CHOLESKY,
                                    MatGetFactor_seqaij_nativehsl));
    PetscFunctionReturn(PETSC_SUCCESS);
}
