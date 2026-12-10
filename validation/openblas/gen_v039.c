// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_openblas::v039: routines of OpenBLAS 0.3.9 as the pinned GEMMA
// binary holds them (validation/pinned_gemma/inject.sh runs this file inside it), with the
// Haswell kernels and one thread. The cases of the routines that v0334 also has are those
// of gen_v0334.c, line for line, so that the two versions can be compared.
//
//   <routine> <name=value ...> | <output words in hexadecimal>     or     | h:<hash> for long outputs
#include "../pinned_gemma/inj.h"
extern double ddot_(int *, double *, int *, double *, int *);
extern void daxpy_(int *, double *, double *, int *, double *, int *);
extern void dscal_(int *, double *, double *, int *);
extern double dnrm2_(int *, double *, int *);
extern void dgemv_(char *, int *, int *, double *, double *, int *, double *, int *, double *, double *, int *);
extern void dgemm_(char *, char *, int *, int *, int *, double *, double *, int *, double *, int *, double *, double *, int *);
extern void dtrsm_(char *, char *, char *, char *, int *, int *, double *, double *, int *, double *, int *);
extern void dsymv_(char *, int *, double *, double *, int *, double *, int *, double *, double *, int *);
extern void dsyr2_(char *, int *, double *, double *, int *, double *, int *, double *, int *);
extern void dger_(int *, int *, double *, double *, int *, double *, int *, double *, int *);
extern void dsyr2k_(char *, char *, int *, int *, double *, double *, int *, double *, int *, double *, double *, int *);
extern void dtrmm_(char *, char *, char *, char *, int *, int *, double *, double *, int *, double *, int *);
extern void dtrmv_(char *, char *, char *, int *, double *, int *, double *, int *);
extern void *gotoblas;
#define strcmp(a, b) (!streq(a, b))
static const int NS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 31, 32, 33, 34, 35, 47, 48, 49, 63, 64, 65, 66, 67, 95, 96, 97, 100, 127, 128, 129, 255, 256, 257, 1000, 1023, 1024, 1025, 4099, 10007};
#define NNS (int)(sizeof(NS) / sizeof(NS[0]))

static void level1(const char *which) {
    int incs[][2] = {{1, 1}, {2, 1}, {1, 3}, {2, 2}};
    for (int a = 0; a < NNS; a++) for (int c = 0; c < 4; c++) {
        int n = NS[a], ix = incs[c][0], iy = incs[c][1];
        if (c > 0 && n > 300) continue;
        if (streq(which, "ddot")) { u64 s = fresh(); double *x = dv((long)n * ix), *y = dv((long)n * iy); double r = ddot_(&n, x, &ix, y, &iy); fprintf(OUT, "ddot n=%d incx=%d incy=%d seed=%llu |", n, ix, iy, s); pd(&r, 1); fprintf(OUT, "\n"); free(x); free(y); }
        if (streq(which, "daxpy")) { u64 s = fresh(); double *x = dv((long)n * ix), *y = dv((long)n * iy); double al = rd(); daxpy_(&n, &al, x, &ix, y, &iy); fprintf(OUT, "daxpy n=%d incx=%d incy=%d seed=%llu |", n, ix, iy, s); pd(y, (long)n * iy); fprintf(OUT, "\n"); free(x); free(y); }
        if (iy != 1) continue;
        if (streq(which, "dnrm2")) { u64 s = fresh(); double *x = dv((long)n * ix); double r = dnrm2_(&n, x, &ix); fprintf(OUT, "dnrm2 n=%d incx=%d seed=%llu |", n, ix, s); pd(&r, 1); fprintf(OUT, "\n"); free(x); }
        if (streq(which, "dscal")) for (int z = 0; z < 2; z++) { u64 s = fresh(); double *x = dv((long)n * ix); double al = z ? 0.0 : rd(); if (z && n > 2) { x[1] = -x[1]; } dscal_(&n, &al, x, &ix); fprintf(OUT, "dscal n=%d incx=%d zero=%d seed=%llu |", n, ix, z, s); pd(x, (long)n * ix); fprintf(OUT, "\n"); free(x); }
    }
}

static void gemv(int dbl) {
    static const int MS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 1000, 2047, 2048, 2049, 2051, 4100, 5003};
    static const int KS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 16, 17, 23, 64, 65, 130};
    for (unsigned a = 0; a < sizeof(MS) / 4; a++) for (unsigned b = 0; b < sizeof(KS) / 4; b++) for (int t = 0; t < 2; t++) for (int v = 0; v < 3; v++) {
        int m = MS[a], n = KS[b], one = 1, lda = m + (v == 2 ? 3 : 0);
        if (m > 300 && n > 17) continue;
        char tr = t ? 'T' : 'N';
        int lx = t ? m : n, ly = t ? n : m;
        u64 s = fresh();
        if (dbl) {
            double *A = dv((long)lda * n), *x = dv(lx), *y = dv(ly);
            double al = v == 0 ? 1.0 : (v == 1 ? -1.0 : rd()), be = v == 0 ? 0.0 : (v == 1 ? 1.0 : rd());
            dgemv_(&tr, &m, &n, &al, A, &lda, x, &one, &be, y, &one);
            fprintf(OUT, "dgemv trans=%c m=%d n=%d lda=%d variant=%d seed=%llu |", tr, m, n, lda, v, s); pd(y, ly); fprintf(OUT, "\n");
            free(A); free(x); free(y);
        }
    }
}

static void gemm(int dbl) {
    // (m, n, k): small ones in every combination, and shapes with one long side
    int shapes[400][3]; int ns = 0;
    static const int S[] = {1, 2, 3, 4, 5, 7, 8, 9, 13, 16, 17};
    for (unsigned a = 0; a < 11; a++) for (unsigned b = 0; b < 11; b += 2) for (unsigned c = 0; c < 11; c += 3) { shapes[ns][0] = S[a]; shapes[ns][1] = S[(b + a) % 11]; shapes[ns][2] = S[(c + a + b) % 11]; ns++; }
    int big[][3] = {{1000, 7, 7}, {7, 7, 1000}, {7, 1000, 7}, {1, 1, 5000}, {5000, 1, 1}, {3, 3, 257}, {5, 2, 513}, {300, 5, 5}, {64, 64, 64}, {100, 3, 100}, {130, 70, 90}, {7, 7, 3000}, {1000, 1, 7}, {2000, 9, 9}, {9, 9, 2000}, {33, 1, 12}, {24, 1, 24}, {40, 1, 9}, {12, 12, 12}, {48, 48, 48}, {25, 25, 600}};
    for (unsigned i = 0; i < sizeof(big) / 12; i++) { shapes[ns][0] = big[i][0]; shapes[ns][1] = big[i][1]; shapes[ns][2] = big[i][2]; ns++; }
    const char *tt[] = {"NN", "TN", "NT", "TT"};
    for (int i = 0; i < ns; i++) for (int t = 0; t < 4; t++) for (int v = 0; v < 3; v++) {
        int m = shapes[i][0], n = shapes[i][1], k = shapes[i][2];
        if ((long)m * n * k > 100000 && v == 2) continue;
        char ta = tt[t][0], tb = tt[t][1];
        int ar = ta == 'N' ? m : k, ac = ta == 'N' ? k : m, br = tb == 'N' ? k : n, bc = tb == 'N' ? n : k;
        u64 s = fresh();
        if (dbl) {
            double *A = dv((long)ar * ac), *B = dv((long)br * bc), *C = dv((long)m * n);
            double al = v == 0 ? 1.0 : (v == 1 ? -1.0 : rd()), be = v == 0 ? 0.0 : (v == 1 ? 1.0 : rd());
            dgemm_(&ta, &tb, &m, &n, &k, &al, A, &ar, B, &br, &be, C, &m);
            fprintf(OUT, "dgemm ta=%c tb=%c m=%d n=%d k=%d variant=%d seed=%llu |", ta, tb, m, n, k, v, s); pd(C, (long)m * n); fprintf(OUT, "\n");
            free(A); free(B); free(C);
        }
    }
}

// the last rows of dgemv with 'T' (a file of the library compiled with contraction): every small shape, several times
static void gemv_t_tail(void) {
    for (int m = 1; m <= 7; m++) for (int n = 1; n <= 48; n++) for (int w = 0; w < 2; w++) for (int rep = 0; rep < 6; rep++) {
        if (m > 3 && rep > 2) continue;
        int lda = m + (w ? 2 : 0), one = 1; char tr = 'T';
        u64 s = fresh();
        double *A = dv((long)lda * n), *x = dv(m), *y = dv(n);
        double al = rd(), be = rd();
        dgemv_(&tr, &m, &n, &al, A, &lda, x, &one, &be, y, &one);
        fprintf(OUT, "dgemvtail trans=%c m=%d n=%d lda=%d variant=2 seed=%llu |", tr, m, n, lda, s); pd(y, n); fprintf(OUT, "\n");
        free(A); free(x); free(y);
    }
}

// a triangular matrix that is well conditioned: random entries, diagonal pushed away from zero
static void tri(double *A, int n) { for (int i = 0; i < n; i++) { double d = A[i + (long)i * n]; A[i + (long)i * n] = (d < 0 ? -1 : 1) * (4.0 + (d < 0 ? -d : d)); } }


static void trsm(void) {
    static const int S[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 20, 24, 31, 32, 33, 50, 64, 65, 100, 130};
    static const int R[] = {1, 2, 3, 5, 8, 9};
    for (unsigned a = 0; a < sizeof(S) / 4; a++) for (unsigned b = 0; b < sizeof(R) / 4; b++) for (int u = 0; u < 2; u++) for (int d = 0; d < 2; d++) for (int t = 0; t < 2; t++) {
        int m = S[a], n = R[b]; char sd = 'L', ul = u ? 'U' : 'L', tr = t ? 'T' : 'N', di = d ? 'U' : 'N';
        if (t && n > 2) continue;
        u64 s = fresh();
        double *A = dv((long)m * m), *B = dv((long)m * n), al = 1.0; tri(A, m);
        if (d) for (long i = 0; i < (long)m * m; i++) if (i % (m + 1) != 0) A[i] /= 64.0 * m;
        dtrsm_(&sd, &ul, &tr, &di, &m, &n, &al, A, &m, B, &m);
        fprintf(OUT, "dtrsm side=L uplo=%c trans=%c diag=%c m=%d n=%d seed=%llu |", ul, tr, di, m, n, s); pd(B, (long)m * n); fprintf(OUT, "\n");
        free(A); free(B);
    }
}




// dgemm at sizes where the driver cuts rows (512), the inner dimension (256) and columns (13824)
static void gemm_big(void) {
    int big[][3] = {{1030, 9, 530}, {530, 7, 1030}, {600, 14000, 2}, {3, 13830, 5}, {1100, 1100, 300}, {2100, 5, 3}, {1025, 17, 513}, {515, 33, 770}, {40, 27700, 3}};
    const char *tt[] = {"NN", "TN", "NT", "TT"};
    for (unsigned i = 0; i < sizeof(big) / 12; i++) for (int t = 0; t < 4; t++) {
        int m = big[i][0], n = big[i][1], k = big[i][2];
        char ta = tt[t][0], tb = tt[t][1];
        int ar = ta == 'N' ? m : k, ac = ta == 'N' ? k : m, br = tb == 'N' ? k : n, bc = tb == 'N' ? n : k;
        u64 s = fresh();
        double *A = dv((long)ar * ac), *B = dv((long)br * bc), *C = dv((long)m * n);
        double al = t & 1 ? rd() : 1.0, be = t & 1 ? rd() : 0.0;
        dgemm_(&ta, &tb, &m, &n, &k, &al, A, &ar, B, &br, &be, C, &m);
        fprintf(OUT, "dgemmbig ta=%c tb=%c m=%d n=%d k=%d variant=%d seed=%llu |", ta, tb, m, n, k, t & 1 ? 2 : 0, s); pd(C, (long)m * n); fprintf(OUT, "\n");
        free(A); free(B); free(C);
    }
}

static const int SY[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 28, 31, 32, 33, 34, 35, 36, 37, 47, 48, 49, 63, 64, 65, 100, 127, 128, 129, 257, 1000};
#define NSY (int)(sizeof(SY) / sizeof(SY[0]))

static void symv(void) {
    for (int a = 0; a < NSY; a++) for (int v = 0; v < 4; v++) {
        int n = SY[a], one = 1, lda = n + (v == 2 ? 3 : 0); char ul = 'L';
        u64 s = fresh();
        double *A = dv((long)lda * n), *x = dv(n), *y = dv(n);
        double al = v == 0 ? 1.0 : (v == 1 ? -1.0 : rd()), be = v == 0 ? 0.0 : (v == 1 ? 1.0 : rd());
        if (v == 3) al = 0.0;
        dsymv_(&ul, &n, &al, A, &lda, x, &one, &be, y, &one);
        fprintf(OUT, "dsymv uplo=%c n=%d lda=%d variant=%d seed=%llu |", ul, n, lda, v, s); pd(y, n); fprintf(OUT, "\n");
        free(A); free(x); free(y);
    }
}

static void syr2(void) {
    for (int a = 0; a < NSY; a++) for (int v = 0; v < 2; v++) {
        int n = SY[a], one = 1, lda = n + (v ? 2 : 0); char ul = 'L';
        if (n > 300) continue;
        u64 s = fresh();
        double *A = dv((long)lda * n), *x = dv(n), *y = dv(n);
        double al = v == 0 ? -1.0 : rd();
        dsyr2_(&ul, &n, &al, x, &one, y, &one, A, &lda);
        fprintf(OUT, "dsyr2 uplo=%c n=%d lda=%d variant=%d seed=%llu |", ul, n, lda, v, s); pd(A, (long)lda * n); fprintf(OUT, "\n");
        free(A); free(x); free(y);
    }
}

static void ger(void) {
    static const int R[] = {1, 2, 3, 5, 9};
    for (int a = 0; a < NSY; a++) for (int b = 0; b < 5; b++) for (int v = 0; v < 2; v++) {
        int m = SY[a], n = R[b], one = 1, lda = m + (v ? 2 : 0);
        if ((m > 300 && n > 2) || (v && m > 40)) continue;
        u64 s = fresh();
        double *A = dv((long)lda * n), *x = dv(m), *y = dv(n);
        double al = v == 0 ? -1.0 : rd();
        dger_(&m, &n, &al, x, &one, y, &one, A, &lda);
        fprintf(OUT, "dger m=%d n=%d lda=%d variant=%d seed=%llu |", m, n, lda, v, s); pd(A, (long)lda * n); fprintf(OUT, "\n");
        free(A); free(x); free(y);
    }
}

static void trmm(void) {
    static const int NN[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 20, 23, 24, 25, 31, 32, 33, 40, 63, 64, 65, 100, 255, 257, 300, 520};
    static const int MM[] = {1, 2, 3, 4, 5, 7, 8, 9, 13, 64, 515, 1030};
    for (unsigned a = 0; a < sizeof(NN) / 4; a++) for (unsigned b = 0; b < sizeof(MM) / 4; b++) for (int u = 0; u < 2; u++) for (int t = 0; t < 2; t++) for (int d = 0; d < 2; d++) {
        int n = NN[a], m = MM[b]; char sd = 'R', ul = u ? 'U' : 'L', tr = t ? 'T' : 'N', di = d ? 'U' : 'N';
        if (m > 100 && n > 33 && n != 300 && n != 520) continue;
        if ((long)m * n > 20000 && d != u) continue;
        int v = (a + b + u + t + d) % 3;
        u64 s = fresh();
        double *A = dv((long)n * n), *B = dv((long)m * n);
        double al = v == 0 ? 1.0 : (v == 1 ? -1.0 : rd());
        dtrmm_(&sd, &ul, &tr, &di, &m, &n, &al, A, &n, B, &m);
        fprintf(OUT, "dtrmm side=%c uplo=%c trans=%c diag=%c m=%d n=%d variant=%d seed=%llu |", sd, ul, tr, di, m, n, v, s); pd(B, (long)m * n); fprintf(OUT, "\n");
        free(A); free(B);
    }
}

static void trmv(void) {
    static const int NN[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 20, 31, 32, 33, 40, 63, 64, 65, 66, 100, 127, 128, 129, 130, 200, 257, 300};
    for (unsigned a = 0; a < sizeof(NN) / 4; a++) for (int u = 0; u < 2; u++) for (int t = 0; t < 2; t++) for (int d = 0; d < 2; d++) {
        int n = NN[a], one = 1; char ul = u ? 'U' : 'L', tr = t ? 'T' : 'N', di = d ? 'U' : 'N';
        u64 s = fresh();
        double *A = dv((long)n * n), *x = dv(n);
        dtrmv_(&ul, &tr, &di, &n, A, &n, x, &one);
        fprintf(OUT, "dtrmv uplo=%c trans=%c diag=%c n=%d seed=%llu |", ul, tr, di, n, s); pd(x, n); fprintf(OUT, "\n");
        free(A); free(x);
    }
}

static void syr2k(void) {
    static const int NN[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 34, 35, 47, 63, 64, 65, 66, 67, 97, 100, 129, 200, 513, 520, 600, 1023, 1024, 1100};
    static const int KK[] = {1, 2, 3, 5, 8, 9, 28, 32, 33, 300, 520};
    for (unsigned a = 0; a < sizeof(NN) / 4; a++) for (unsigned b = 0; b < sizeof(KK) / 4; b++) for (int t = 0; t < 2; t++) {
        int n = NN[a], k = KK[b]; char ul = 'L', tr = t ? 'T' : 'N';
        if (n > 300 && (k > 33 || k == 2 || k == 5 || k == 9) && !(n == 600 && k == 300) && !(n == 1100 && k == 520)) continue;
        if (n > 300 && t && k != 28) continue;
        int v = (a + b + t) % 3;
        int ar = t ? k : n, ac = t ? n : k, ldc = n + (v == 2 ? 1 : 0);
        u64 s = fresh();
        double *A = dv((long)ar * ac), *B = dv((long)ar * ac), *C = dv((long)ldc * n);
        double al = v == 0 ? -1.0 : rd(), be = v == 0 ? 1.0 : (v == 1 ? 0.0 : rd());
        dsyr2k_(&ul, &tr, &n, &k, &al, A, &ar, B, &ar, &be, C, &ldc);
        fprintf(OUT, "dsyr2k uplo=%c trans=%c n=%d k=%d ldc=%d variant=%d seed=%llu |", ul, tr, n, k, ldc, v, s); pd(C, (long)ldc * n); fprintf(OUT, "\n");
        free(A); free(B); free(C);
    }
}

// dgemv with steps other than 1 in x or y (as dlatrd calls it, and GSL on the columns of a matrix)
static void gemv_strided(void) {
    static const int MS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 16, 17, 31, 33, 64, 65, 100, 257, 1000, 4100};
    static const int KS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 27, 31};
    for (unsigned a = 0; a < sizeof(MS) / 4; a++) for (unsigned b = 0; b < sizeof(KS) / 4; b++) for (int t = 0; t < 2; t++) for (int v = 0; v < 4; v++) {
        int m = MS[a], n = KS[b], lda = m + (v == 2 ? 3 : 0); char tr = t ? 'T' : 'N';
        int lx = t ? m : n, ly = t ? n : m;
        // steps: (x, y) = (long, 1), (2, 1), (1, 3), (3, 2)
        int incx = v == 0 ? lx + 5 : (v == 1 ? 2 : (v == 2 ? 1 : 3)), incy = v < 2 ? 1 : (v == 2 ? 3 : 2);
        if (m > 300 && v == 0 && t) incx = 7;
        u64 s = fresh();
        double *A = dv((long)lda * n), *x = dv((long)lx * incx), *y = dv((long)ly * incy);
        double al = v == 0 ? -1.0 : rd(), be = v == 0 ? 1.0 : rd();
        dgemv_(&tr, &m, &n, &al, A, &lda, x, &incx, &be, y, &incy);
        fprintf(OUT, "dgemvx trans=%c m=%d n=%d lda=%d incx=%d incy=%d variant=%d seed=%llu |", tr, m, n, lda, incx, incy, v, s); pd(y, (long)ly * incy); fprintf(OUT, "\n");
        free(A); free(x); free(y);
    }
}

void entry(void) {
    const char *w = inj_open();
    fprintf(OUT, "# OpenBLAS core %s, one thread, DTB_ENTRIES %d\n", openblas_get_corename(), *(int *)gotoblas);
    if (streq(w, "ddot") || streq(w, "daxpy") || streq(w, "dnrm2") || streq(w, "dscal")) level1(w);
    else if (streq(w, "dgemv")) gemv(1);
    else if (streq(w, "dgemvtail")) gemv_t_tail();
    else if (streq(w, "dgemm")) gemm(1);
    else if (streq(w, "dtrsm")) trsm();
    else if (streq(w, "dgemmbig")) gemm_big();
    else if (streq(w, "dsymv")) symv();
    else if (streq(w, "dsyr2")) syr2();
    else if (streq(w, "dger")) ger();
    else if (streq(w, "dtrmm")) trmm();
    else if (streq(w, "dtrmv")) trmv();
    else if (streq(w, "dsyr2k")) syr2k();
    else if (streq(w, "dgemvx")) gemv_strided();
    inj_close();
}
