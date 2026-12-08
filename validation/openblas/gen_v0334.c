// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_openblas::v0334: routines of OpenBLAS 0.3.34 called through their
// Fortran entries, on inputs both sides make from a seed (the generator below is repeated in
// crates/openblas/tests/v0334.rs), with one thread. A line of the key:
//
//   <routine> <name=value ...> | <output words in hexadecimal, 16 digits for double, 8 for float>
//
//   cc -O1 gen_v0334.c -o gen_v0334 -lopenblas && OPENBLAS_CORETYPE=Haswell ./gen_v0334 <routine> > key_<routine>.txt
//
// The first line of the output names the core OpenBLAS ran with.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

extern char *openblas_get_corename(void);
extern void openblas_set_num_threads(int);
extern double ddot_(int *, double *, int *, double *, int *);
extern void daxpy_(int *, double *, double *, int *, double *, int *);
extern void dscal_(int *, double *, double *, int *);
extern double dnrm2_(int *, double *, int *);
extern float sdot_(int *, float *, int *, float *, int *);
extern void saxpy_(int *, float *, float *, int *, float *, int *);
extern void sscal_(int *, float *, float *, int *);
extern float snrm2_(int *, float *, int *);
extern void dgemv_(char *, int *, int *, double *, double *, int *, double *, int *, double *, double *, int *);
extern void sgemv_(char *, int *, int *, float *, float *, int *, float *, int *, float *, float *, int *);
extern void dgemm_(char *, char *, int *, int *, int *, double *, double *, int *, double *, int *, double *, double *, int *);
extern void sgemm_(char *, char *, int *, int *, int *, float *, float *, int *, float *, int *, float *, float *, int *);
extern void dtrsv_(char *, char *, char *, int *, double *, int *, double *, int *);
extern void dtrsm_(char *, char *, char *, char *, int *, int *, double *, double *, int *, double *, int *);
extern void dgesv_(int *, int *, double *, int *, int *, double *, int *, int *);
extern void sgesv_(int *, int *, float *, int *, int *, float *, int *, int *);
extern void dgetrf_(int *, int *, double *, int *, int *, int *);
extern void sgetrf_(int *, int *, float *, int *, int *, int *);
extern void dpotrf_(char *, int *, double *, int *, int *);
extern void spotrf_(char *, int *, float *, int *, int *);
extern void dpotri_(char *, int *, double *, int *, int *);
extern void spotri_(char *, int *, float *, int *, int *);
extern void dsyrk_(char *, char *, int *, int *, double *, double *, int *, double *, double *, int *);

// splitmix64
static uint64_t st;
static uint64_t next(void) {
    uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
// a double with a random sign, 52 random bits and a binary exponent from -8 to 8
static double rd(void) {
    uint64_t u = next();
    uint64_t e = 1023 + ((u >> 52) & 0x7ff) % 17 - 8;
    uint64_t b = (u & 0x800FFFFFFFFFFFFFULL) | (e << 52);
    double x; memcpy(&x, &b, 8); return x;
}
// a float with a random sign, 23 random bits and a binary exponent from -6 to 6
static float rf(void) {
    uint64_t u = next();
    uint32_t e = 127 + ((u >> 40) & 0xff) % 13 - 6;
    uint32_t b = ((uint32_t)(u >> 63) << 31) | (e << 23) | (uint32_t)(u & 0x7FFFFF);
    float x; memcpy(&x, &b, 4); return x;
}
static double *dv(long n) { double *p = malloc((n > 0 ? n : 1) * 8); for (long i = 0; i < n; i++) p[i] = rd(); return p; }
static float *fv(long n) { float *p = malloc((n > 0 ? n : 1) * 4); for (long i = 0; i < n; i++) p[i] = rf(); return p; }
static void pd(const double *x, long n) { for (long i = 0; i < n; i++) { uint64_t b; memcpy(&b, &x[i], 8); printf(" %016llx", (unsigned long long)b); } }
static void pf(const float *x, long n) { for (long i = 0; i < n; i++) { uint32_t b; memcpy(&b, &x[i], 4); printf(" %08x", b); } }
static uint64_t seed_no = 0;
static uint64_t fresh(void) { st = 0x1234567ULL + 7919ULL * (++seed_no); return seed_no; }

static const int NS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 31, 32, 33, 34, 35, 47, 48, 49, 63, 64, 65, 66, 67, 95, 96, 97, 100, 127, 128, 129, 255, 256, 257, 1000, 1023, 1024, 1025, 4099, 10007};
#define NNS (int)(sizeof(NS) / sizeof(NS[0]))

static void level1(const char *which) {
    int incs[][2] = {{1, 1}, {2, 1}, {1, 3}, {2, 2}};
    for (int a = 0; a < NNS; a++) for (int c = 0; c < 4; c++) {
        int n = NS[a], ix = incs[c][0], iy = incs[c][1];
        if (c > 0 && n > 300) continue;
        if (!strcmp(which, "ddot")) { uint64_t s = fresh(); double *x = dv((long)n * ix), *y = dv((long)n * iy); double r = ddot_(&n, x, &ix, y, &iy); printf("ddot n=%d incx=%d incy=%d seed=%llu |", n, ix, iy, (unsigned long long)s); pd(&r, 1); printf("\n"); free(x); free(y); }
        if (!strcmp(which, "sdot")) { uint64_t s = fresh(); float *x = fv((long)n * ix), *y = fv((long)n * iy); float r = sdot_(&n, x, &ix, y, &iy); printf("sdot n=%d incx=%d incy=%d seed=%llu |", n, ix, iy, (unsigned long long)s); pf(&r, 1); printf("\n"); free(x); free(y); }
        if (!strcmp(which, "daxpy")) { uint64_t s = fresh(); double *x = dv((long)n * ix), *y = dv((long)n * iy); double al = rd(); daxpy_(&n, &al, x, &ix, y, &iy); printf("daxpy n=%d incx=%d incy=%d seed=%llu |", n, ix, iy, (unsigned long long)s); pd(y, (long)n * iy); printf("\n"); free(x); free(y); }
        if (!strcmp(which, "saxpy")) { uint64_t s = fresh(); float *x = fv((long)n * ix), *y = fv((long)n * iy); float al = rf(); saxpy_(&n, &al, x, &ix, y, &iy); printf("saxpy n=%d incx=%d incy=%d seed=%llu |", n, ix, iy, (unsigned long long)s); pf(y, (long)n * iy); printf("\n"); free(x); free(y); }
        if (iy != 1) continue;
        if (!strcmp(which, "dnrm2")) { uint64_t s = fresh(); double *x = dv((long)n * ix); double r = dnrm2_(&n, x, &ix); printf("dnrm2 n=%d incx=%d seed=%llu |", n, ix, (unsigned long long)s); pd(&r, 1); printf("\n"); free(x); }
        if (!strcmp(which, "snrm2")) { uint64_t s = fresh(); float *x = fv((long)n * ix); float r = snrm2_(&n, x, &ix); printf("snrm2 n=%d incx=%d seed=%llu |", n, ix, (unsigned long long)s); pf(&r, 1); printf("\n"); free(x); }
        if (!strcmp(which, "dscal")) for (int z = 0; z < 2; z++) { uint64_t s = fresh(); double *x = dv((long)n * ix); double al = z ? 0.0 : rd(); if (z && n > 2) { x[1] = -x[1]; } dscal_(&n, &al, x, &ix); printf("dscal n=%d incx=%d zero=%d seed=%llu |", n, ix, z, (unsigned long long)s); pd(x, (long)n * ix); printf("\n"); free(x); }
        if (!strcmp(which, "sscal")) for (int z = 0; z < 2; z++) { uint64_t s = fresh(); float *x = fv((long)n * ix); float al = z ? 0.0f : rf(); sscal_(&n, &al, x, &ix); printf("sscal n=%d incx=%d zero=%d seed=%llu |", n, ix, z, (unsigned long long)s); pf(x, (long)n * ix); printf("\n"); free(x); }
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
        uint64_t s = fresh();
        if (dbl) {
            double *A = dv((long)lda * n), *x = dv(lx), *y = dv(ly);
            double al = v == 0 ? 1.0 : (v == 1 ? -1.0 : rd()), be = v == 0 ? 0.0 : (v == 1 ? 1.0 : rd());
            dgemv_(&tr, &m, &n, &al, A, &lda, x, &one, &be, y, &one);
            printf("dgemv trans=%c m=%d n=%d lda=%d variant=%d seed=%llu |", tr, m, n, lda, v, (unsigned long long)s); pd(y, ly); printf("\n");
            free(A); free(x); free(y);
        } else {
            float *A = fv((long)lda * n), *x = fv(lx), *y = fv(ly);
            float al = v == 0 ? 1.0f : (v == 1 ? -1.0f : rf()), be = v == 0 ? 0.0f : (v == 1 ? 1.0f : rf());
            sgemv_(&tr, &m, &n, &al, A, &lda, x, &one, &be, y, &one);
            printf("sgemv trans=%c m=%d n=%d lda=%d variant=%d seed=%llu |", tr, m, n, lda, v, (unsigned long long)s); pf(y, ly); printf("\n");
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
        uint64_t s = fresh();
        if (dbl) {
            double *A = dv((long)ar * ac), *B = dv((long)br * bc), *C = dv((long)m * n);
            double al = v == 0 ? 1.0 : (v == 1 ? -1.0 : rd()), be = v == 0 ? 0.0 : (v == 1 ? 1.0 : rd());
            dgemm_(&ta, &tb, &m, &n, &k, &al, A, &ar, B, &br, &be, C, &m);
            printf("dgemm ta=%c tb=%c m=%d n=%d k=%d variant=%d seed=%llu |", ta, tb, m, n, k, v, (unsigned long long)s); pd(C, (long)m * n); printf("\n");
            free(A); free(B); free(C);
        } else {
            float *A = fv((long)ar * ac), *B = fv((long)br * bc), *C = fv((long)m * n);
            float al = v == 0 ? 1.0f : (v == 1 ? -1.0f : rf()), be = v == 0 ? 0.0f : (v == 1 ? 1.0f : rf());
            sgemm_(&ta, &tb, &m, &n, &k, &al, A, &ar, B, &br, &be, C, &m);
            printf("sgemm ta=%c tb=%c m=%d n=%d k=%d variant=%d seed=%llu |", ta, tb, m, n, k, v, (unsigned long long)s); pf(C, (long)m * n); printf("\n");
            free(A); free(B); free(C);
        }
    }
}

// the last rows of dgemv with 'T' (a file of the library compiled with contraction): every small shape, several times
static void gemv_t_tail(void) {
    for (int m = 1; m <= 7; m++) for (int n = 1; n <= 48; n++) for (int w = 0; w < 2; w++) for (int rep = 0; rep < 6; rep++) {
        if (m > 3 && rep > 2) continue;
        int lda = m + (w ? 2 : 0), one = 1; char tr = 'T';
        uint64_t s = fresh();
        double *A = dv((long)lda * n), *x = dv(m), *y = dv(n);
        double al = rd(), be = rd();
        dgemv_(&tr, &m, &n, &al, A, &lda, x, &one, &be, y, &one);
        printf("dgemvtail trans=%c m=%d n=%d lda=%d variant=2 seed=%llu |", tr, m, n, lda, (unsigned long long)s); pd(y, n); printf("\n");
        free(A); free(x); free(y);
    }
}

// a triangular matrix that is well conditioned: random entries, diagonal pushed away from zero
static void tri(double *A, int n) { for (int i = 0; i < n; i++) { double d = A[i + (long)i * n]; A[i + (long)i * n] = (d < 0 ? -1 : 1) * (4.0 + (d < 0 ? -d : d)); } }

static void trsv(void) {
    static const int S[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 20, 31, 32, 33, 47, 63, 64, 65, 66, 100, 127, 128, 129, 200, 300};
    for (unsigned a = 0; a < sizeof(S) / 4; a++) for (int u = 0; u < 2; u++) for (int t = 0; t < 2; t++) for (int d = 0; d < 2; d++) {
        int n = S[a], one = 1; char ul = u ? 'U' : 'L', tr = t ? 'T' : 'N', di = d ? 'U' : 'N';
        uint64_t s = fresh();
        double *A = dv((long)n * n), *x = dv(n); tri(A, n);
        // keep the solution small for a unit diagonal: scale the off-diagonal part down
        if (d) for (long i = 0; i < (long)n * n; i++) if (i % (n + 1) != 0) A[i] /= 64.0 * n;
        dtrsv_(&ul, &tr, &di, &n, A, &n, x, &one);
        printf("dtrsv uplo=%c trans=%c diag=%c n=%d seed=%llu |", ul, tr, di, n, (unsigned long long)s); pd(x, n); printf("\n");
        free(A); free(x);
    }
}

static void trsm(void) {
    static const int S[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 20, 24, 31, 32, 33, 50, 64, 65, 100, 130};
    static const int R[] = {1, 2, 3, 5, 8, 9};
    for (unsigned a = 0; a < sizeof(S) / 4; a++) for (unsigned b = 0; b < sizeof(R) / 4; b++) for (int u = 0; u < 2; u++) for (int d = 0; d < 2; d++) for (int t = 0; t < 2; t++) {
        int m = S[a], n = R[b]; char sd = 'L', ul = u ? 'U' : 'L', tr = t ? 'T' : 'N', di = d ? 'U' : 'N';
        if (t && n > 2) continue;
        uint64_t s = fresh();
        double *A = dv((long)m * m), *B = dv((long)m * n), al = 1.0; tri(A, m);
        if (d) for (long i = 0; i < (long)m * m; i++) if (i % (m + 1) != 0) A[i] /= 64.0 * m;
        dtrsm_(&sd, &ul, &tr, &di, &m, &n, &al, A, &m, B, &m);
        printf("dtrsm side=L uplo=%c trans=%c diag=%c m=%d n=%d seed=%llu |", ul, tr, di, m, n, (unsigned long long)s); pd(B, (long)m * n); printf("\n");
        free(A); free(B);
    }
}

static void gesv(int dbl) {
    static const int S[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 20, 24, 25, 31, 32, 33, 40, 48, 50, 63, 64, 65, 70, 96, 100, 128, 130, 200, 260};
    for (unsigned a = 0; a < sizeof(S) / 4; a++) for (int r = 0; r < 2; r++) {
        int n = S[a], nrhs = r ? n : 1, info = 0;
        if (r && n > 70) continue;
        int *ipiv = malloc(4 * n);
        uint64_t s = fresh();
        if (dbl) {
            double *A = dv((long)n * n), *B = dv((long)n * nrhs);
            if (r) { for (long i = 0; i < (long)n * n; i++) B[i] = 0.0; for (int i = 0; i < n; i++) B[i + (long)i * n] = 1.0; }
            dgesv_(&n, &nrhs, A, &n, ipiv, B, &n, &info);
            printf("dgesv n=%d nrhs=%d identity=%d info=%d seed=%llu |", n, nrhs, r, info, (unsigned long long)s); pd(A, (long)n * n); pd(B, (long)n * nrhs); for (int i = 0; i < n; i++) printf(" %08x", ipiv[i]); printf("\n");
            free(A); free(B);
        } else {
            float *A = fv((long)n * n), *B = fv((long)n * nrhs);
            if (r) { for (long i = 0; i < (long)n * n; i++) B[i] = 0.0f; for (int i = 0; i < n; i++) B[i + (long)i * n] = 1.0f; }
            sgesv_(&n, &nrhs, A, &n, ipiv, B, &n, &info);
            printf("sgesv n=%d nrhs=%d identity=%d info=%d seed=%llu |", n, nrhs, r, info, (unsigned long long)s); pf(A, (long)n * n); pf(B, (long)n * nrhs); for (int i = 0; i < n; i++) printf(" %08x", ipiv[i]); printf("\n");
            free(A); free(B);
        }
        free(ipiv);
    }
}

// a symmetric positive definite matrix: G'G / k plus the identity, from random G (n by n), in plain loops
static void potrf(int dbl) {
    static const int S[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 20, 24, 31, 32, 33, 48, 50, 64, 65, 100, 130};
    for (unsigned a = 0; a < sizeof(S) / 4; a++) for (int u = 0; u < 2; u++) for (int inv = 0; inv < 2; inv++) {
        int n = S[a], info = 0, info2 = 0; char ul = u ? 'U' : 'L';
        uint64_t s = fresh();
        double *G = dv((long)n * n), *A = malloc(8 * (long)n * n + 8);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) { double v = 0; for (int k = 0; k < n; k++) v += G[k + (long)i * n] / 256.0 * (G[k + (long)j * n] / 256.0); A[i + (long)j * n] = v / n + (i == j ? 1.0 : 0.0); }
        if (dbl) {
            dpotrf_(&ul, &n, A, &n, &info);
            if (inv) dpotri_(&ul, &n, A, &n, &info2);
            printf("dpotrf uplo=%c n=%d inverse=%d info=%d seed=%llu |", ul, n, inv, info + info2, (unsigned long long)s); pd(A, (long)n * n); printf("\n");
        } else {
            float *F = malloc(4 * (long)n * n + 4);
            for (long i = 0; i < (long)n * n; i++) F[i] = (float)A[i];
            spotrf_(&ul, &n, F, &n, &info);
            if (inv) spotri_(&ul, &n, F, &n, &info2);
            printf("spotrf uplo=%c n=%d inverse=%d info=%d seed=%llu |", ul, n, inv, info + info2, (unsigned long long)s); pf(F, (long)n * n); printf("\n");
            free(F);
        }
        free(G); free(A);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gen_v0334 <routine>\n"); return 2; }
    openblas_set_num_threads(1);
    printf("# OpenBLAS core %s, one thread\n", openblas_get_corename());
    const char *w = argv[1];
    if (!strcmp(w, "ddot") || !strcmp(w, "sdot") || !strcmp(w, "daxpy") || !strcmp(w, "saxpy") || !strcmp(w, "dnrm2") || !strcmp(w, "snrm2") || !strcmp(w, "dscal") || !strcmp(w, "sscal")) level1(w);
    else if (!strcmp(w, "dgemv")) gemv(1);
    else if (!strcmp(w, "sgemv")) gemv(0);
    else if (!strcmp(w, "dgemvtail")) gemv_t_tail();
    else if (!strcmp(w, "dgemm")) gemm(1);
    else if (!strcmp(w, "sgemm")) gemm(0);
    else if (!strcmp(w, "dtrsv")) trsv();
    else if (!strcmp(w, "dtrsm")) trsm();
    else if (!strcmp(w, "dgesv")) gesv(1);
    else if (!strcmp(w, "sgesv")) gesv(0);
    else if (!strcmp(w, "dpotrf")) potrf(1);
    else if (!strcmp(w, "spotrf")) potrf(0);
    else { fprintf(stderr, "unknown routine %s\n", w); return 2; }
    return 0;
}
