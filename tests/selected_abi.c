/* C99 client for the selected-inverse size query and fill protocol. */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include "native_hsl.h"

int main(void) {
    NativeHslOptions opts;
    NativeHslHandle *h = NULL;
    int64_t p[] = {0, 1, 1}, i[] = {1};
    double x[] = {2.0}, d[] = {-9.0, -9.0};
    int64_t zp[3] = {-9, -9, -9}, zi[3] = {-9, -9, -9}, nz = -1;
    double zx[3] = {-9.0, -9.0, -9.0};
    assert(sizeof(NativeHslOptions) == 56 && sizeof(NativeHslStats) == 128);
    assert(native_hsl_default_options(&opts) == 0);
    opts.num_threads = 2;
    assert(native_hsl_create(&opts, &h) == 0);
    assert(native_hsl_inv_diag(h, 2, d) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(native_hsl_analyze_csc(h, 2, p, i) == 0);
    assert(native_hsl_selected_inv(h, 2, 0, NULL, NULL, NULL, &nz) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(native_hsl_inv_diag(h, 2, d) == NATIVE_HSL_ERR_INVALID_ARGS);
    x[0] = 0.0;
    assert(native_hsl_factor_csc(h, 2, p, i, x) == NATIVE_HSL_ERR_SINGULAR);
    assert(native_hsl_inv_diag(h, 2, d) == NATIVE_HSL_ERR_SINGULAR);
    assert(native_hsl_selected_inv(h, 2, 0, NULL, NULL, NULL, &nz) == NATIVE_HSL_ERR_SINGULAR);
    assert(nz == -1);
    x[0] = 2.0;
    assert(native_hsl_factor_csc(h, 2, p, i, x) == 0);
    {
        double rhs[] = {2,4,0,0,-8,-2,99};
        assert(native_hsl_solve_batch(h, 2, 3, rhs, rhs+1) == 0);
        assert(rhs[1] == 2 && rhs[2] == 1 && rhs[3] == 0 && rhs[4] == 0);
        assert(rhs[5] == -1 && rhs[6] == -4);
        assert(native_hsl_solve(h, 2, rhs+5, rhs+5) == 0);
        assert(rhs[5] == -2 && rhs[6] == -0.5);
        assert(native_hsl_solve_batch(h, 2, 0, NULL, NULL) == 0);
        rhs[3] = NAN;
        assert(native_hsl_solve_batch(h, 2, 3, rhs, rhs) == NATIVE_HSL_ERR_INVALID_ARGS);
        assert(rhs[0] == 2 && rhs[1] == 2 && isnan(rhs[3]));
    }
    assert(native_hsl_inv_diag(NULL, 2, d) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(native_hsl_inv_diag(h, 0, d) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(native_hsl_selected_inv(h, -1, 0, NULL, NULL, NULL, &nz) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(native_hsl_inv_diag(h, 3, d) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(native_hsl_inv_diag(h, 2, NULL) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(d[0] == -9.0 && d[1] == -9.0);
    assert(native_hsl_inv_diag(h, 2, d) == 0 && d[0] == 0.0 && d[1] == 0.0);
    assert(native_hsl_selected_inv(h, 2, 0, zp, NULL, NULL, &nz) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(native_hsl_selected_inv(h, 2, 0, zp, zi, zx, &nz) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(nz == 3 && zp[0] == -9 && zi[0] == -9 && zx[0] == -9.0);
    nz = -1;
    assert(native_hsl_selected_inv(h, 2, -1, zp, zi, zx, &nz) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(nz == -1 && zp[0] == -9 && zi[0] == -9 && zx[0] == -9.0);
    assert(native_hsl_selected_inv(h, 2, 0, NULL, NULL, NULL, &nz) == 0 && nz == 3);
    nz = -1;
    assert(native_hsl_selected_inv(h, 2, 2, zp, zi, zx, &nz) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(nz == 3 && zp[0] == -9 && zi[0] == -9 && zx[0] == -9.0);
    assert(native_hsl_selected_inv(h, 2, 3, zp, zi, NULL, &nz) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(native_hsl_selected_inv(h, 2, 3, zp, zi, zx, NULL) == NATIVE_HSL_ERR_INVALID_ARGS);
    assert(native_hsl_selected_inv(h, 2, 3, zp, zi, zx, &nz) == 0);
    assert(nz == 3 && zp[0] == 0 && zp[1] == 2 && zp[2] == 3);
    assert(zi[0] == 0 && zi[1] == 1 && zi[2] == 1);
    assert(zx[0] == 0.0 && fabs(zx[1] - 0.5) < 1e-14 && zx[2] == 0.0);
    x[0] = 0.0;
    assert(native_hsl_refactor_values(h, 1, x) == NATIVE_HSL_ERR_SINGULAR);
    assert(native_hsl_selected_inv(h, 2, 0, NULL, NULL, NULL, &nz) == NATIVE_HSL_ERR_SINGULAR);
    assert(native_hsl_inv_diag(h, 2, d) == NATIVE_HSL_ERR_SINGULAR);
    assert(native_hsl_destroy(h) == 0);
    opts.static_reg = 1e-4;
    assert(native_hsl_create(&opts, &h) == 0);
    assert(native_hsl_factor_csc(h, 2, p, i, x) == 0);
    nz = -1;
    assert(native_hsl_inv_diag(h, 2, d) == NATIVE_HSL_ERR_NUMERIC);
    assert(native_hsl_selected_inv(h, 2, 0, NULL, NULL, NULL, &nz) == NATIVE_HSL_ERR_NUMERIC);
    assert(nz == -1);
    assert(native_hsl_destroy(h) == 0);
    {
        NativeHslStats stats;
        int64_t ap[] = {0, 2, 3}, ai[] = {0, 1, 1};
        double ax[] = {1e-8, 1.0, 1.0}, b[] = {0, 0, 1.23456789012345, 0.2, 0, 0};
        double y[6];
        assert(native_hsl_default_options(&opts) == 0);
        opts.num_threads = 1;
        opts.ordering = NATIVE_HSL_ORDERING_NATURAL;
        opts.scaling = 0;
        opts.pivot_threshold = 1e-10;
        opts.ir_tol = 1e-14;
        assert(native_hsl_create(&opts, &h) == 0);
        assert(native_hsl_factor_csc(h, 2, ap, ai, ax) == 0);
        assert(native_hsl_solve_batch(h, 2, 3, b, y) == 0);
        assert(native_hsl_get_stats(h, &stats) == 0);
        assert(stats.ir_steps > 0 && stats.backward_error > 0 && stats.backward_error <= opts.ir_tol);
        assert(native_hsl_solve(h, 2, b, y) == 0);
        assert(native_hsl_get_stats(h, &stats) == 0);
        assert(stats.ir_steps == 0 && stats.backward_error == 0);
        assert(native_hsl_destroy(h) == 0);
    }
    printf("%s selected inverse C ABI passed\n", native_hsl_version_string());
    return 0;
}
