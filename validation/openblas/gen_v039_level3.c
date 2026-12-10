// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_openblas::v039::level3: further routines of OpenBLAS 0.3.9 as the
// pinned GEMMA binary holds them (validation/pinned_gemma/inject.sh runs this file inside it),
// with the Haswell kernels and one thread: the triangular solves and products of level 3 on
// both sides, dsyrk, dsyr and dsyr2, dtrsv, and level 1 with steps.
//
//   <routine> <name=value ...> | <output words in hexadecimal>     or     | h:<hash> for long outputs
#include "../pinned_gemma/inj.h"
extern double ddot_(int *, double *, int *, double *, int *);
extern void daxpy_(int *, double *, double *, int *, double *, int *);
extern void dscal_(int *, double *, double *, int *);
extern void dswap_(int *, double *, int *, double *, int *);
extern int idamax_(int *, double *, int *);
extern void dtrsm_(char *, char *, char *, char *, int *, int *, double *, double *, int *, double *, int *);
extern void dtrmm_(char *, char *, char *, char *, int *, int *, double *, double *, int *, double *, int *);
extern void dsyr2_(char *, int *, double *, double *, int *, double *, int *, double *, int *);
// these three are in the binary through their C interface only (column major is 102)
extern void cblas_dsyrk(int, int, int, int, int, double, double *, int, double, double *, int);
extern void cblas_dsyr(int, int, int, double, double *, int, double *, int);
extern void cblas_dtrsv(int, int, int, int, int, double *, int, double *, int);
#define COLMAJOR 102
#define CB_UPLO(u) ((u) ? 121 : 122)
#define CB_TRANS(t) ((t) ? 112 : 111)
#define CB_DIAG(d) ((d) ? 132 : 131)

// an output: every word when there are at most 12, else (with ":h") its hash
static void pk(const double *x, long n) {
    if (hash_long && n > 12) { fnv_reset(); fnv_d(x, n); fprintf(OUT, " h:%016llx", fnv_h); return; }
    for (long i = 0; i < n; i++) fprintf(OUT, " %016llx", d_bits(x[i]));
}

// a triangular matrix of order n (leading dimension lda) that is well conditioned: the diagonal
// is pushed away from zero, and with `small` everything else is divided by 64 n
static void tri(double *A, int n, int lda, int small) {
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
        double *p = &A[i + (long)j * lda];
        if (i == j) { double d = *p; *p = (d < 0 ? -1 : 1) * (4.0 + (d < 0 ? -d : d)); }
        else if (small) *p /= 64.0 * n;
    }
}

static const int NA[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 24, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 511, 512, 513, 520, 1030};
#define NNA (int)(sizeof(NA) / sizeof(NA[0]))

// dtrsm and dtrmm with the triangular matrix on the right (order n) or on the left (order m)
static void tr3(int solve, char sd) {
    static const int OT[] = {1, 2, 3, 4, 5, 7, 8, 9, 13, 17, 25, 33, 64, 515, 1030};
    for (int a = 0; a < NNA; a++) for (unsigned b = 0; b < sizeof(OT) / 4; b++) for (int u = 0; u < 2; u++) for (int t = 0; t < 2; t++) for (int d = 0; d < 2; d++) {
        int na = NA[a], ot = OT[b];
        char ul = u ? 'U' : 'L', tr = t ? 'T' : 'N', di = d ? 'U' : 'N';
        // large with large: a few shapes only, and not every combination
        if (na > 100 && ot > 13) {
            int keep = (ot == 33 && (na == 257 || na == 513)) || (ot == 515 && (na == 256 || na == 520)) || (ot == 1030 && na == 257) || (ot == 64 && na == 1030);
            if (!keep || d != u) continue;
        }
        if (na > 33 && ot > 33 && na <= 100 && d != t) continue;
        if (na <= 17 && (ot == 25 || ot == 64 || ot == 5 || ot == 17) && d != u) continue;
        if (na > 100 && (ot == 2 || ot == 4 || ot == 7) && d != u) continue;
        int m = sd == 'R' ? ot : na, n = sd == 'R' ? na : ot;
        int v = (a + b + u + t + d) % 3;
        int lda = na + (v == 2 ? 2 : 0), ldb = m + (v == 2 ? 3 : 0);
        u64 s = fresh();
        double *A = dv((long)lda * na), *B = dv((long)ldb * n);
        double al = v == 0 ? 1.0 : (v == 1 ? -1.0 : rd());
        if (na == 12 && ot == 5) al = 0.0;
        if (solve) tri(A, na, lda, d || na > 40);
        if (solve) dtrsm_(&sd, &ul, &tr, &di, &m, &n, &al, A, &lda, B, &ldb);
        else dtrmm_(&sd, &ul, &tr, &di, &m, &n, &al, A, &lda, B, &ldb);
        fprintf(OUT, "%s%c uplo=%c trans=%c diag=%c m=%d n=%d lda=%d ldb=%d variant=%d zero=%d seed=%llu |", solve ? "dtrsm" : "dtrmm", sd == 'R' ? 'r' : 'l', ul, tr, di, m, n, lda, ldb, v, al == 0.0, s);
        pk(B, (long)ldb * n); fprintf(OUT, "\n");
        free(A); free(B);
    }
}

static void syrk(void) {
    static const int NN[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 15, 16, 17, 31, 32, 33, 34, 35, 36, 47, 63, 64, 65, 66, 67, 68, 96, 97, 100, 129, 200, 255, 256, 257, 511, 512, 513, 520, 600, 1023, 1024, 1030, 1100};
    static const int KK[] = {1, 2, 3, 5, 8, 9, 16, 17, 28, 32, 33, 255, 256, 257, 300, 511, 512, 513, 520};
    for (unsigned a = 0; a < sizeof(NN) / 4; a++) for (unsigned b = 0; b < sizeof(KK) / 4; b++) for (int u = 0; u < 2; u++) for (int t = 0; t < 2; t++) {
        int n = NN[a], k = KK[b];
        if (n > 100 && k > 33 && !(n == 600 && k == 300) && !(n == 1100 && k == 520) && !(n == 257 && k == 513) && !(n == 520 && k == 257)) continue;
        if (n > 100 && (k == 2 || k == 5 || k == 16 || k == 32)) continue;
        if (n > 300 && (u + t + a + b) % 2) continue;
        if (n <= 100 && k > 33 && (a + b + u + t) % 4) continue;
        int v = (a + b + t + u) % 4;
        int ar = t ? k : n, ac = t ? n : k, lda = ar + (v == 2 ? 2 : 0), ldc = n + (v == 2 ? 1 : 0);
        u64 s = fresh();
        double *A = dv((long)lda * ac), *C = dv((long)ldc * n);
        double al = v == 0 ? -1.0 : (v == 3 ? 1.0 : rd()), be = v == 0 ? 1.0 : (v == 1 ? 0.0 : rd());
        if (n == 9 && k == 9) al = 0.0;
        cblas_dsyrk(COLMAJOR, CB_UPLO(u), CB_TRANS(t), n, k, al, A, lda, be, C, ldc);
        fprintf(OUT, "dsyrk uplo=%c trans=%c n=%d k=%d lda=%d ldc=%d variant=%d zero=%d seed=%llu |", u ? 'U' : 'L', t ? 'T' : 'N', n, k, lda, ldc, v, al == 0.0, s);
        pk(C, (long)ldc * n); fprintf(OUT, "\n");
        free(A); free(C);
    }
}

static const int SY[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 23, 24, 25, 31, 32, 33, 34, 35, 47, 48, 49, 63, 64, 65, 100, 127, 128, 129, 257};
#define NSY (int)(sizeof(SY) / sizeof(SY[0]))

// dsyr, and dsyr2 on both triangles, with steps
static void syr(int two) {
    static const int INC[][2] = {{1, 1}, {2, 1}, {1, 3}, {3, 2}};
    for (int a = 0; a < NSY; a++) for (int u = 0; u < 2; u++) for (int c = 0; c < (two ? 4 : 3); c++) {
        int n = SY[a], ix = INC[c][0], iy = INC[c][1], v = (a + u + c) % 3, lda = n + (v == 2 ? 2 : 0);
        char ul = u ? 'U' : 'L';
        u64 s = fresh();
        double *A = dv((long)lda * n), *x = dv((long)n * ix), *y = two ? dv((long)n * iy) : 0;
        double al = v == 0 ? -1.0 : (v == 1 ? 1.0 : rd());
        // some zeros in x: dsyr skips their columns
        if (!two && n > 2 && v == 1) { x[0] = 0.0; x[(long)(n - 1) * ix] = -0.0; }
        if (two) { dsyr2_(&ul, &n, &al, x, &ix, y, &iy, A, &lda); fprintf(OUT, "dsyr2x uplo=%c n=%d incx=%d incy=%d lda=%d variant=%d seed=%llu |", ul, n, ix, iy, lda, v, s); }
        else { cblas_dsyr(COLMAJOR, CB_UPLO(u), n, al, x, ix, A, lda); fprintf(OUT, "dsyr uplo=%c n=%d incx=%d lda=%d variant=%d seed=%llu |", ul, n, ix, lda, v, s); }
        pk(A, (long)lda * n); fprintf(OUT, "\n");
        free(A); free(x); if (two) free(y);
    }
}

static void trsv(void) {
    for (int n = 1; n <= 260; n++) for (int u = 0; u < 2; u++) for (int t = 0; t < 2; t++) for (int d = 0; d < 2; d++) {
        if (n > 72 && !(n >= 126 && n <= 131) && !(n >= 190 && n <= 194) && n != 100 && n != 200 && n != 257) continue;
        int v = (n + u + t + d) % 3, incx = v == 2 ? 2 + n % 2 : 1, lda = n + (v == 1 ? 3 : 0);
        u64 s = fresh();
        double *A = dv((long)lda * n), *x = dv((long)n * incx);
        tri(A, n, lda, d || n > 40);
        cblas_dtrsv(COLMAJOR, CB_UPLO(u), CB_TRANS(t), CB_DIAG(d), n, A, lda, x, incx);
        fprintf(OUT, "dtrsv uplo=%c trans=%c diag=%c n=%d lda=%d incx=%d seed=%llu |", u ? 'U' : 'L', t ? 'T' : 'N', d ? 'U' : 'N', n, lda, incx, s);
        pk(x, (long)n * incx); fprintf(OUT, "\n");
        free(A); free(x);
    }
}

static const int NS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 23, 24, 25, 31, 32, 33, 34, 35, 47, 48, 49, 63, 64, 65, 66, 67, 95, 96, 97, 100, 127, 128, 129, 255, 256, 257, 1000, 1023, 1024, 1025, 4099};
#define NNS (int)(sizeof(NS) / sizeof(NS[0]))

// level 1 with steps other than those of gen_v039.c, and dswap
static void level1(const char *which) {
    static const int INC[][2] = {{3, 1}, {1, 2}, {3, 5}, {4, 4}, {7, 2}, {1, 1}};
    for (int a = 0; a < NNS; a++) for (int c = 0; c < 6; c++) {
        int n = NS[a], ix = INC[c][0], iy = INC[c][1];
        if (streq(which, "ddotx") && c < 5) { u64 s = fresh(); double *x = dv((long)n * ix), *y = dv((long)n * iy); double r = ddot_(&n, x, &ix, y, &iy); fprintf(OUT, "ddotx n=%d incx=%d incy=%d seed=%llu |", n, ix, iy, s); pk(&r, 1); fprintf(OUT, "\n"); free(x); free(y); }
        if (streq(which, "daxpyx") && c < 5) { u64 s = fresh(); double *x = dv((long)n * ix), *y = dv((long)n * iy); double al = rd(); daxpy_(&n, &al, x, &ix, y, &iy); fprintf(OUT, "daxpyx n=%d incx=%d incy=%d seed=%llu |", n, ix, iy, s); pk(y, (long)n * iy); fprintf(OUT, "\n"); free(x); free(y); }
        if (streq(which, "dswap")) { u64 s = fresh(); double *x = dv((long)n * ix), *y = dv((long)n * iy); dswap_(&n, x, &ix, y, &iy); fprintf(OUT, "dswap n=%d incx=%d incy=%d seed=%llu |", n, ix, iy, s); fnv_reset(); fnv_d(x, (long)n * ix); fnv_d(y, (long)n * iy); fprintf(OUT, " h:%016llx\n", fnv_h); free(x); free(y); }
        if (streq(which, "dscalx") && c < 5 && c != 1) for (int z = 0; z < 3; z++) {
            // zero: 0 a random factor, 1 the factor 0 (with a NaN and an infinity in x), 2 the factor 1
            u64 s = fresh(); double *x = dv((long)n * ix); double al = z == 1 ? 0.0 : (z == 2 ? 1.0 : rd());
            if (z == 1 && n > 2) { x[(long)ix] = bits_d(0x7ff8000000000000ULL); x[2L * ix] = bits_d(0xfff0000000000000ULL); x[0] = -x[0]; }
            dscal_(&n, &al, x, &ix); fprintf(OUT, "dscalx n=%d incx=%d zero=%d seed=%llu |", n, ix, z, s); pk(x, (long)n * ix); fprintf(OUT, "\n"); free(x);
        }
    }
}

// idamax: random vectors at both alignments of the array, then ties, zeros and signed zeros
static void iamax(void) {
    static const int INC[] = {1, 2, 3, 5};
    for (int a = 0; a < NNS; a++) for (int c = 0; c < 4; c++) for (int k = 0; k < 6; k++) for (int off = 0; off < 2; off++) {
        int n = NS[a], ix = INC[c];
        if (n > 300 && (c > 1 || k > 3)) continue;
        if ((off && c > 1) || (c == 3 && k > 1)) continue;
        u64 s = fresh();
        double *x0 = dv((long)n * ix + 1), *x = x0 + off;
        // kind 0: random; 1: the largest value twice more, with either sign; 2: all zeros of
        // both signs; 3: all the same magnitude; 4: few different magnitudes; 5: one value
        // that is not zero among zeros
        long p = (long)(next() % (u64)n), q = (long)(next() % (u64)n), r = (long)(next() % (u64)n);
        if (k == 1) { double big = 0x1p12 * (1.0 + ru()); x[p * ix] = big; x[q * ix] = -big; x[r * ix] = big; }
        if (k == 2) for (long i = 0; i < n; i++) x[i * ix] = (next() & 1) ? 0.0 : -0.0;
        if (k == 3) for (long i = 0; i < n; i++) x[i * ix] = (next() & 1) ? 1.5 : -1.5;
        if (k == 4) for (long i = 0; i < n; i++) { double v = (double)(long)(next() % 5); x[i * ix] = (next() & 1) ? v : -v; }
        if (k == 5) { for (long i = 0; i < n; i++) x[i * ix] = (next() & 1) ? 0.0 : -0.0; x[p * ix] = -0x1p-1060; }
        int r1 = idamax_(&n, x, &ix);
        fprintf(OUT, "idamax n=%d incx=%d kind=%d off=%d seed=%llu | %016llx\n", n, ix, k, off, s, (u64)r1);
        free(x0);
    }
}

void entry(void) {
    const char *w = inj_open();
    fprintf(OUT, "# OpenBLAS core %s, one thread\n", openblas_get_corename());
    if (streq(w, "dtrsmr")) tr3(1, 'R');
    else if (streq(w, "dtrsml")) tr3(1, 'L');
    else if (streq(w, "dtrmml")) tr3(0, 'L');
    else if (streq(w, "dtrmmr")) tr3(0, 'R');   // not among the committed keys: the right side is keyed as dtrmm by gen_v039.c
    else if (streq(w, "dsyrk")) syrk();
    else if (streq(w, "dsyr")) syr(0);
    else if (streq(w, "dsyr2x")) syr(1);
    else if (streq(w, "dtrsv")) trsv();
    else if (streq(w, "idamax")) iamax();
    else level1(w);
    inj_close();
}
