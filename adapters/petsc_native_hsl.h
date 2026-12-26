/*
 * PETSc External Direct Solver Backend: MATSOLVERNATIVEHSL
 *
 * Drop-in symmetric indefinite LDL^T solver package backed by `native-hsl`.
 *
 * Build against real PETSc:
 *   cc -O3 -std=c99 -I<native_hsl>/include -I<petsc>/include -I<petsc>/<arch>/include \
 *      -c petsc_native_hsl.c
 *
 * Build against standalone mock PETSc harness:
 *   cc -O3 -std=c99 -DNATIVE_HSL_PETSC_MOCK -I<native_hsl>/include -c petsc_native_hsl.c
 */
#ifndef PETSC_NATIVE_HSL_H
#define PETSC_NATIVE_HSL_H

#ifdef NATIVE_HSL_PETSC_MOCK
#include "mock_petsc.h"
#else
#include <petscmat.h>
#endif

#ifdef __cplusplus
extern "C" {
#endif

#ifndef MATSOLVERNATIVEHSL
#define MATSOLVERNATIVEHSL "nativehsl"
#endif

/* Register MATSOLVERNATIVEHSL for MATSEQSBAIJ and MATSEQAIJ (MAT_FACTOR_CHOLESKY). */
PETSC_EXTERN PetscErrorCode MatSolverTypeRegister_NativeHSL(void);

/* MatGetFactor entry points */
PETSC_EXTERN PetscErrorCode MatGetFactor_seqsbaij_nativehsl(Mat A, MatFactorType ftype, Mat *F);
PETSC_EXTERN PetscErrorCode MatGetFactor_seqaij_nativehsl(Mat A, MatFactorType ftype, Mat *F);

/* Core factor / solve / inertia / lifecycle operations */
PETSC_EXTERN PetscErrorCode MatCholeskyFactorSymbolic_NativeHSL(Mat F, Mat A, IS r, const MatFactorInfo *info);
PETSC_EXTERN PetscErrorCode MatCholeskyFactorNumeric_NativeHSL(Mat F, Mat A, const MatFactorInfo *info);
PETSC_EXTERN PetscErrorCode MatSolve_NativeHSL(Mat F, Vec b, Vec x);
PETSC_EXTERN PetscErrorCode MatMatSolve_NativeHSL(Mat F, Mat B, Mat X);
PETSC_EXTERN PetscErrorCode MatGetInertia_NativeHSL(Mat F, PetscInt *nneg, PetscInt *nzero, PetscInt *npos);
PETSC_EXTERN PetscErrorCode MatDestroy_NativeHSL(Mat F);
PETSC_EXTERN PetscErrorCode MatFactorGetSolverType_NativeHSL(Mat F, MatSolverType *type);
PETSC_EXTERN PetscErrorCode MatView_NativeHSL(Mat F, PetscViewer viewer);
PETSC_EXTERN PetscErrorCode MatGetInfo_NativeHSL(Mat F, MatInfoType flag, MatInfo *info);

#ifdef __cplusplus
}
#endif

#endif /* PETSC_NATIVE_HSL_H */
