// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_gsl::v26::blas: the gsl_blas_* calls GEMMA makes, as the pinned
// binary runs them (GSL 2.6 hands its row-major matrices to the CBLAS interface of OpenBLAS
// 0.3.9). validation/pinned_gemma/inject.sh runs this file inside the binary.
//
// Parts: blas_ddot, blas_daxpy, blas_dgemv, blas_dgemm, blas_dger, blas_dsyr, blas_dsyr2,
// blas_dsyrk. crates/gsl/tests/blas.rs
// repeats the inputs.
#include "key.h"
typedef struct { size_t size; double *data; } gsl_block;
typedef struct { size_t size1, size2, tda; double *data; gsl_block *block; int owner; } gsl_matrix;
typedef struct { size_t size, stride; double *data; gsl_block *block; int owner; } gsl_vector;
extern void *gsl_set_error_handler_off(void);
extern int gsl_blas_ddot(const gsl_vector *, const gsl_vector *, double *);
extern int gsl_blas_daxpy(double, const gsl_vector *, gsl_vector *);
extern int gsl_blas_dgemv(int, double, const gsl_matrix *, const gsl_vector *, double, gsl_vector *);
extern int gsl_blas_dgemm(int, int, double, const gsl_matrix *, const gsl_matrix *, double, gsl_matrix *);
extern int gsl_blas_dsyr(int, double, const gsl_vector *, gsl_matrix *);
extern int gsl_blas_dsyr2(int, double, const gsl_vector *, const gsl_vector *, gsl_matrix *);
extern int gsl_blas_dsyrk(int, int, double, const gsl_matrix *, double, gsl_matrix *);
extern int gsl_blas_dger(double, const gsl_vector *, const gsl_vector *, gsl_matrix *);
enum { NoTrans = 111, Trans = 112, Upper = 121, Lower = 122 };

// the words a vector of n elements with the step inc spans
static long sp(int n, int inc) { return n > 0 ? (long)(n - 1) * inc + 1 : 1; }
// the steps of the two vectors of a case: (1, 1), (1, 3), (5, 1), (2, 7)
static const int IX[] = {1, 1, 5, 2}, IY[] = {1, 3, 1, 7};
// a factor: 1, -1, 0 or any double
static double fac(int v) { return v == 0 ? 1.0 : (v == 1 ? -1.0 : (v == 2 ? 0.0 : rd())); }
static void wv(const double *x, long n) { for (long i = 0; i < n; i++) wd(x[i]); }

static const int NV[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 31, 32, 33, 34, 63, 64, 65, 100, 257, 1000, 4099};
#define NNV (int)(sizeof(NV) / 4)

static void dot(void) {
    for (int a = 0; a < NNV; a++) for (int st = 0; st < 4; st++) for (int r = 0; r < 4; r++) {
        int n = NV[a], ix = IX[st], iy = IY[st];
        u64 s = fresh();
        double *x = dv(sp(n, ix)), *y = dv(sp(n, iy)), res = 0.0;
        gsl_vector vx = {n, ix, x, 0, 0}, vy = {n, iy, y, 0, 0};
        gsl_blas_ddot(&vx, &vy, &res);
        fprintf(OUT, "ddot n=%d incx=%d incy=%d seed=%llu |", n, ix, iy, s); wd(res); emit();
        free(x); free(y);
    }
}

static void axpy(void) {
    for (int a = 0; a < NNV; a++) for (int st = 0; st < 4; st++) for (int v = 0; v < 4; v++) {
        int n = NV[a], ix = IX[st], iy = IY[st];
        u64 s = fresh();
        double *x = dv(sp(n, ix)), *y = dv(sp(n, iy)), al = fac(v);
        gsl_vector vx = {n, ix, x, 0, 0}, vy = {n, iy, y, 0, 0};
        gsl_blas_daxpy(al, &vx, &vy);
        fprintf(OUT, "daxpy n=%d incx=%d incy=%d variant=%d seed=%llu |", n, ix, iy, v, s); wv(y, sp(n, iy)); emit();
        free(x); free(y);
    }
}

static void gemv(void) {
    static const int MS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 31, 33, 64, 65, 100, 257, 1000};
    static const int KS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 27, 31, 70};
    for (unsigned a = 0; a < sizeof(MS) / 4; a++) for (unsigned b = 0; b < sizeof(KS) / 4; b++) for (int t = 0; t < 2; t++) for (int st = 0; st < 4; st++) {
        // the matrix is m x n by rows; half of the cases have the long side as rows
        int m = (a + b) & 1 ? MS[a] : KS[b], n = (a + b) & 1 ? KS[b] : MS[a];
        int v = (a + b + t + st) % 4, tda = n + (st == 3 ? 3 : 0), ix = IX[st], iy = IY[st];
        int lx = t ? m : n, ly = t ? n : m;
        u64 s = fresh();
        double *A = dv((long)m * tda), *x = dv(sp(lx, ix)), *y = dv(sp(ly, iy));
        double al = fac(v), be = fac((v + st + 1) % 4);
        gsl_matrix mA = {m, n, tda, A, 0, 0}; gsl_vector vx = {lx, ix, x, 0, 0}, vy = {ly, iy, y, 0, 0};
        gsl_blas_dgemv(t ? Trans : NoTrans, al, &mA, &vx, be, &vy);
        fprintf(OUT, "dgemv trans=%c m=%d n=%d tda=%d incx=%d incy=%d variant=%d seed=%llu |", t ? 'T' : 'N', m, n, tda, ix, iy, v, s); wv(y, sp(ly, iy)); emit();
        free(A); free(x); free(y);
    }
}

static void gemm_case(int ta, int tb, int m, int n, int k, int v) {
    // C (m x n) = alpha op(A) op(B) + beta C
    int ar = ta ? k : m, ac = ta ? m : k, br = tb ? n : k, bc = tb ? k : n, pad = v == 3 ? 2 : 0;
    u64 s = fresh();
    double *A = dv((long)ar * (ac + pad)), *B = dv((long)br * (bc + pad)), *C = dv((long)m * (n + pad));
    double al = fac(v), be = fac((v + m + n) % 4);
    gsl_matrix mA = {ar, ac, ac + pad, A, 0, 0}, mB = {br, bc, bc + pad, B, 0, 0}, mC = {m, n, n + pad, C, 0, 0};
    gsl_blas_dgemm(ta ? Trans : NoTrans, tb ? Trans : NoTrans, al, &mA, &mB, be, &mC);
    fprintf(OUT, "dgemm ta=%c tb=%c m=%d n=%d k=%d pad=%d variant=%d seed=%llu |", ta ? 'T' : 'N', tb ? 'T' : 'N', m, n, k, pad, v, s); wv(C, (long)m * (n + pad)); emit();
    free(A); free(B); free(C);
}

static void gemm(void) {
    static const int S[] = {1, 2, 3, 5, 8, 9, 17, 33, 70};
    // the three forms GEMMA calls: (N, N), (N, T), (T, N)
    static const int TA[] = {0, 0, 1}, TB[] = {0, 1, 0};
    for (int f = 0; f < 3; f++) for (int a = 0; a < 9; a++) for (int b = 0; b < 9; b++) for (int c = 0; c < 9; c++)
        gemm_case(TA[f], TB[f], S[a], S[b], S[c], (f + a + b + c) % 4);
    static const int BIG[][3] = {{300, 7, 300}, {7, 300, 520}, {600, 600, 5}, {520, 300, 257}, {1030, 9, 33}, {33, 1030, 300}};
    for (int f = 0; f < 3; f++) for (int i = 0; i < 6; i++) gemm_case(TA[f], TB[f], BIG[i][0], BIG[i][1], BIG[i][2], 3);
}

static void ger(void) {
    static const int S[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 70, 257};
    for (int a = 0; a < 16; a++) for (int b = 0; b < 16; b++) for (int st = 0; st < 4; st++) {
        int m = S[a], n = S[b], v = (a + b + st) % 4, tda = n + (st == 2 ? 3 : 0), ix = IX[st], iy = IY[st];
        u64 s = fresh();
        double *A = dv((long)m * tda), *x = dv(sp(m, ix)), *y = dv(sp(n, iy)), al = fac(v);
        gsl_matrix mA = {m, n, tda, A, 0, 0}; gsl_vector vx = {m, ix, x, 0, 0}, vy = {n, iy, y, 0, 0};
        gsl_blas_dger(al, &vx, &vy, &mA);
        fprintf(OUT, "dger m=%d n=%d tda=%d incx=%d incy=%d variant=%d seed=%llu |", m, n, tda, ix, iy, v, s); wv(A, (long)m * tda); emit();
        free(A); free(x); free(y);
    }
}

// dsyr (two = 0) and dsyr2 (two = 1) on the n x n matrix
static void syr(int two) {
    static const int S[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 64, 65, 100, 257};
    for (int a = 0; a < 21; a++) for (int u = 0; u < 2; u++) for (int st = 0; st < 4; st++) for (int v = 0; v < 4; v++) {
        int n = S[a], tda = n + (st == 3 ? 2 : 0), ix = IX[st], iy = IY[st];
        u64 s = fresh();
        double *A = dv((long)n * tda), *x = dv(sp(n, ix)), *y = dv(sp(n, iy)), al = fac(v);
        if (v == 1 && n > 2) { x[0] = 0.0; x[(long)(n - 1) * ix] = -0.0; }
        gsl_matrix mA = {n, n, tda, A, 0, 0}; gsl_vector vx = {n, ix, x, 0, 0}, vy = {n, iy, y, 0, 0};
        if (two) gsl_blas_dsyr2(u ? Upper : Lower, al, &vx, &vy, &mA); else gsl_blas_dsyr(u ? Upper : Lower, al, &vx, &mA);
        fprintf(OUT, "%s uplo=%c n=%d tda=%d incx=%d incy=%d variant=%d seed=%llu |", two ? "dsyr2" : "dsyr", u ? 'U' : 'L', n, tda, ix, iy, v, s); wv(A, (long)n * tda); emit();
        free(A); free(x); free(y);
    }
}

static void syrk(void) {
    static const int NS[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64, 65, 100, 257, 520};
    static const int KS[] = {1, 2, 3, 4, 5, 8, 9, 17, 33, 100, 300};
    for (int a = 0; a < 19; a++) for (int b = 0; b < 11; b++) for (int u = 0; u < 2; u++) for (int t = 0; t < 2; t++) {
        int n = NS[a], k = KS[b], v = (a + b + u + t) % 4, pad = v == 3 ? 2 : 0;
        if (n > 100 && k > 33 && (u ^ t)) continue;
        int ar = t ? k : n, ac = t ? n : k;
        u64 s = fresh();
        double *A = dv((long)ar * (ac + pad)), *C = dv((long)n * (n + pad)), al = fac(v), be = fac((v + n) % 4);
        gsl_matrix mA = {ar, ac, ac + pad, A, 0, 0}, mC = {n, n, n + pad, C, 0, 0};
        gsl_blas_dsyrk(u ? Upper : Lower, t ? Trans : NoTrans, al, &mA, be, &mC);
        fprintf(OUT, "dsyrk uplo=%c trans=%c n=%d k=%d pad=%d variant=%d seed=%llu |", u ? 'U' : 'L', t ? 'T' : 'N', n, k, pad, v, s); wv(C, (long)n * (n + pad)); emit();
        free(A); free(C);
    }
}

void entry(void) __attribute__((section(".text.entry")));
void entry(void) {
    key_open();
    gsl_set_error_handler_off();
    fprintf(OUT, "# GSL 2.6 blas in GEMMA 0.98.5, OpenBLAS core %s, %d thread(s); part %s\n", openblas_get_corename(), openblas_get_num_threads(), PART);
    if (streq(PART, "blas_ddot")) dot();
    else if (streq(PART, "blas_daxpy")) axpy();
    else if (streq(PART, "blas_dgemv")) gemv();
    else if (streq(PART, "blas_dgemm")) gemm();
    else if (streq(PART, "blas_dger")) ger();
    else if (streq(PART, "blas_dsyr")) syr(0);
    else if (streq(PART, "blas_dsyr2")) syr(1);
    else if (streq(PART, "blas_dsyrk")) syrk();
    inj_close();
}
