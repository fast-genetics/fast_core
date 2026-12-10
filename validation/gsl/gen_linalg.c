// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_gsl::v26::linalg: the LU and Cholesky routines of GSL 2.6 as the
// pinned GEMMA binary holds them, over its OpenBLAS 0.3.9 (validation/pinned_gemma/inject.sh
// runs this file inside the binary). The error handler is off, so a routine that reports an
// error returns its code and leaves its arguments as they are at that point.
//
// Parts: lu (orders 1 to 24, where the library takes its level 2 code), lu_l3 (larger orders,
// the recursion with level 3 BLAS), chol and chol_l3 likewise. A case of lu is one matrix:
// gsl_linalg_LU_decomp, then LU_invert, LU_solve, LU_lndet, LU_det and LU_sgndet on its
// result. A case of chol is one matrix through cholesky_decomp1 and through cholesky_decomp.
// crates/gsl/tests/linalg.rs repeats the inputs.
#include "key.h"
typedef struct { size_t size; double *data; } gsl_block;
typedef struct { size_t size1, size2, tda; double *data; gsl_block *block; int owner; } gsl_matrix;
typedef struct { size_t size, stride; double *data; gsl_block *block; int owner; } gsl_vector;
typedef struct { size_t size; size_t *data; } gsl_permutation;
extern void *gsl_set_error_handler_off(void);
extern int gsl_linalg_LU_decomp(gsl_matrix *, gsl_permutation *, int *);
extern int gsl_linalg_LU_invert(const gsl_matrix *, const gsl_permutation *, gsl_matrix *);
extern int gsl_linalg_LU_solve(const gsl_matrix *, const gsl_permutation *, const gsl_vector *, gsl_vector *);
extern double gsl_linalg_LU_lndet(gsl_matrix *), gsl_linalg_LU_det(gsl_matrix *, int);
extern int gsl_linalg_LU_sgndet(gsl_matrix *, int);
extern int gsl_linalg_cholesky_decomp1(gsl_matrix *), gsl_linalg_cholesky_decomp(gsl_matrix *);

// a small whole number from -2 to 2
static double small(void) { return (double)((long)(next() % 5) - 2); }
// The n x n matrix of a case, by rows with the step tda (the words between the rows are
// drawn too). kind 0: any doubles. 1: small whole numbers, so that pivots tie and vanish.
// 2: small whole numbers with the last row a copy of the first (singular; from order 2 on).
static double *mat(int n, int tda, int kind) {
    double *a = malloc((size_t)n * tda * 8 + 8);
    for (long i = 0; i < (long)n * tda; i++) a[i] = kind == 0 ? rd() : small();
    if (kind == 2 && n > 1) for (int j = 0; j < n; j++) a[(long)(n - 1) * tda + j] = a[j];
    return a;
}
static void wm(const double *a, int n, int tda) { for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) wd(a[(long)i * tda + j]); }

static void lu(const int *NN, int count, int reps) {
    for (int a = 0; a < count; a++) for (int kind = 0; kind < 3; kind++) for (int pad = 0; pad < 2; pad++) for (int r = 0; r < reps; r++) {
        int n = NN[a], tda = n + 2 * pad, signum = 0;
        u64 s = fresh();
        double *A = mat(n, tda, kind), *b = dv(n), *x = malloc(n * 8 + 8), *I = malloc((size_t)n * tda * 8 + 8);
        size_t *pd_ = malloc(n * 8 + 8);
        for (int i = 0; i < n; i++) x[i] = 0.0;
        for (long i = 0; i < (long)n * tda; i++) I[i] = 0.0;
        gsl_matrix m = {n, n, tda, A, 0, 0}, mi = {n, n, tda, I, 0, 0};
        gsl_vector vb = {n, 1, b, 0, 0}, vx = {n, 1, x, 0, 0};
        gsl_permutation p = {n, pd_};
        int st = gsl_linalg_LU_decomp(&m, &p, &signum);
        fprintf(OUT, "lu n=%d tda=%d kind=%d seed=%llu |", n, tda, kind, s);
        wi(st); wm(A, n, tda); for (int i = 0; i < n; i++) wi((long)pd_[i]); wi(signum);
        wi(gsl_linalg_LU_invert(&m, &p, &mi)); wm(I, n, tda);
        wi(gsl_linalg_LU_solve(&m, &p, &vb, &vx)); for (int i = 0; i < n; i++) wd(x[i]);
        wd(gsl_linalg_LU_lndet(&m)); wd(gsl_linalg_LU_det(&m, signum)); wi(gsl_linalg_LU_sgndet(&m, signum));
        emit();
        free(A); free(b); free(x); free(I); free(pd_);
    }
}

// A symmetric matrix for the Cholesky routines. kind 0: B B' plus n on the diagonal, B of
// any doubles scaled by 2^-4 (positive definite). 1: B B' with B of small whole numbers and
// one column fewer than rows (positive semi-definite: the factorisation stops, or runs into
// rounding). 2: any symmetric matrix.
static double *sym(int n, int tda, int kind) {
    double *a = malloc((size_t)n * tda * 8 + 8), *B = malloc((size_t)n * n * 8 + 8);
    for (long i = 0; i < (long)n * tda; i++) a[i] = rd();
    for (long i = 0; i < (long)n * n; i++) B[i] = kind == 1 ? small() : rd() * 0.0625;
    int k = kind == 1 ? n - 1 : n;
    for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
        double v;
        if (kind == 2) v = B[(long)i * n + j];
        else { v = 0.0; for (int l = 0; l < k; l++) v += B[(long)i * n + l] * B[(long)j * n + l]; if (kind == 0 && i == j) v += (double)n; }
        a[(long)i * tda + j] = v; a[(long)j * tda + i] = v;
    }
    free(B);
    return a;
}

static void chol(const int *NN, int count, int reps) {
    for (int a = 0; a < count; a++) for (int kind = 0; kind < 3; kind++) for (int pad = 0; pad < 2; pad++) for (int r = 0; r < reps; r++) {
        int n = NN[a], tda = n + 2 * pad;
        u64 s = fresh();
        double *A = sym(n, tda, kind), *C = malloc((size_t)n * tda * 8 + 8);
        for (long i = 0; i < (long)n * tda; i++) C[i] = A[i];
        gsl_matrix m = {n, n, tda, A, 0, 0}, mc = {n, n, tda, C, 0, 0};
        fprintf(OUT, "chol n=%d tda=%d kind=%d seed=%llu |", n, tda, kind, s);
        wi(gsl_linalg_cholesky_decomp1(&m)); wm(A, n, tda);
        wi(gsl_linalg_cholesky_decomp(&mc)); wm(C, n, tda);
        emit();
        free(A); free(C);
    }
}

void entry(void) __attribute__((section(".text.entry")));
void entry(void) {
    key_open();
    gsl_set_error_handler_off();
    fprintf(OUT, "# GSL 2.6 linalg in GEMMA 0.98.5, OpenBLAS core %s, %d thread(s); part %s\n", openblas_get_corename(), openblas_get_num_threads(), PART);
    static const int L2[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24};
    static const int L3[] = {25, 26, 27, 28, 31, 32, 33, 40, 47, 48, 49, 56, 57, 64, 65, 72, 96, 97, 100, 129, 200, 257, 400};
    if (streq(PART, "lu")) lu(L2, 24, 6);
    else if (streq(PART, "lu_l3")) lu(L3, 23, 2);
    else if (streq(PART, "chol")) chol(L2, 24, 6);
    else if (streq(PART, "chol_l3")) chol(L3, 23, 2);
    inj_close();
}
