// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_openblas::v039::dense: the dense LAPACK routines behind dsyevr, as
// the pinned GEMMA binary holds them (LAPACK 3.9.0 in OpenBLAS 0.3.9, Haswell kernels, one
// thread). Run inside that binary by validation/pinned_gemma/inject.sh.
#include "../pinned_gemma/inj.h"
extern void dlarfg_(int *, double *, double *, int *, double *);
extern void dsytrd_(char *, int *, double *, int *, double *, double *, double *, double *, int *, int *);
extern void dsyevr_(char *, char *, char *, int *, double *, int *, double *, double *, int *, int *, double *, int *, double *, double *, int *, int *, double *, int *, int *, int *, int *);
extern void dormtr_(char *, char *, char *, int *, int *, double *, int *, double *, double *, int *, double *, int *, int *);

static void larfg(void) {
    static const int NN[] = {1, 2, 3, 4, 5, 8, 9, 17, 33, 100, 1000};
    for (unsigned a = 0; a < sizeof(NN) / 4; a++) for (int v = 0; v < 4; v++) {
        int n = NN[a], one = 1;
        u64 s = fresh();
        double *x = dv(n + 1);
        // variant 1: tiny numbers, so that the routine rescales; 2: a zero vector; 3: a negative first element
        if (v == 1) for (int i = 0; i < n; i++) x[i] *= 0x1p-1000;
        if (v == 2) for (int i = 1; i < n; i++) x[i] = 0.0;
        if (v == 3) x[0] = -(x[0] < 0 ? -x[0] : x[0]);
        dlarfg_(&n, x, x + 1, &one, x + n);   // tau after the vector
        fprintf(OUT, "dlarfg n=%d variant=%d seed=%llu |", n, v, s); pd(x, n + 1); fprintf(OUT, "\n");
        free(x);
    }
}

static const int NS[] = {1, 2, 3, 4, 5, 8, 16, 31, 32, 33, 34, 40, 60, 61, 64, 65, 90, 100, 129, 144, 150, 200, 300, 600};
#define NNS (int)(sizeof(NS) / sizeof(NS[0]))

// lwork of dsytrd: 28 n (what dsyevr passes on from 33 n), 32 n (the optimum), n, 5 n
static void sytrd(void) {
    static const int LW[] = {28, 32, 1, 5};
    for (int a = 0; a < NNS; a++) for (int w = 0; w < 4; w++) {
        int n = NS[a], lda = n + (w == 3 ? 2 : 0), lwork = LW[w] * n, info = 0; char ul = 'L';
        if (n > 300 && w > 1) continue;
        u64 s = fresh();
        double *A = dv((long)lda * n), *d = dv(n), *e = dv(n), *tau = dv(n), *work = malloc(8L * lwork + 8);
        dsytrd_(&ul, &n, A, &lda, d, e, tau, work, &lwork, &info);
        fprintf(OUT, "dsytrd uplo=%c n=%d lda=%d lwork=%d info=%d seed=%llu |", ul, n, lda, lwork, info, s);
        fnv_reset(); fnv_d(A, (long)lda * n); fnv_d(d, n); fnv_d(e, n - 1); fnv_d(tau, n - 1);
        if (hash_long && (long)lda * n + 3L * n > 48) fprintf(OUT, " h:%016llx", fnv_h); else { pd(A, (long)lda * n); pd(d, n); pd(e, n - 1); pd(tau, n - 1); }
        fprintf(OUT, "\n");
        free(A); free(d); free(e); free(tau); free(work);
    }
}

// lwork of dormtr: 31 n (what dsyevr passes on), the optimum, n
static void ormtr(void) {
    for (int a = 0; a < NNS; a++) for (int w = 0; w < 3; w++) for (int c = 0; c < 2; c++) {
        int n = NS[a], nc = c ? 3 : n, lda = n, info = 0, lw0 = 32 * n; char ul = 'L', sd = 'L', tr = 'N';
        int lwork = w == 0 ? 31 * n : (w == 1 ? 64 * nc + 4160 : nc);
        if (w == 0 && c) lwork = 31 * n;
        if (n > 300 && (w == 2 || c)) continue;
        u64 s = fresh();
        double *A = dv((long)lda * n), *d = dv(n), *e = dv(n), *tau = dv(n), *work = malloc(8L * (lw0 > lwork ? lw0 : lwork) + 8);
        double *C = dv((long)n * nc);
        dsytrd_(&ul, &n, A, &lda, d, e, tau, work, &lw0, &info);
        dormtr_(&sd, &ul, &tr, &n, &nc, A, &lda, tau, C, &n, work, &lwork, &info);
        fprintf(OUT, "dormtr n=%d nc=%d lwork=%d info=%d seed=%llu |", n, nc, lwork, info, s); pd(C, (long)n * nc); fprintf(OUT, "\n");
        free(A); free(d); free(e); free(tau); free(work); free(C);
    }
}

// The symmetric matrix of a dsyevr case, n x n by columns with the leading dimension lda
// (crates/openblas/tests/v039.rs repeats it). kind 0: any doubles. 1: B B' / k with B of
// n x (n + 3) doubles (a relationship matrix). 2: 3 I + u u' with u of small whole numbers
// (n - 1 equal eigenvalues). 3: two blocks of any doubles and zeros between them. 4: kind 0
// times 2^-600. 5: kind 0 times 2^600 (both make dsyevr scale the matrix). 6: a diagonal
// matrix (even n) or the zero matrix (odd n).
static double *symm(int n, int lda, int kind) {
    double *a = dv((long)lda * n);
    if (kind == 1) {
        int k = n + 3; double *B = dv((long)n * k);
        for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
            double v = 0.0;
            for (int l = 0; l < k; l++) v += B[(long)i * k + l] * B[(long)j * k + l];
            v = v / (double)k;
            a[i + (long)j * lda] = v; a[j + (long)i * lda] = v;
        }
        free(B);
        return a;
    }
    if (kind == 2) {
        double *u = malloc(8L * n + 8);
        for (int i = 0; i < n; i++) u[i] = (double)((long)(next() % 5) - 2);
        for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
            double v = u[i] * u[j]; if (i == j) v += 3.0;
            a[i + (long)j * lda] = v; a[j + (long)i * lda] = v;
        }
        free(u);
        return a;
    }
    for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
        double v = rd();
        if (kind == 3 && j < n / 2 && i >= n / 2) v = 0.0;
        if (kind == 4) v = v * 0x1p-600;
        if (kind == 5) v = v * 0x1p600;
        if (kind == 6 && (i != j || (n & 1))) v = 0.0;
        a[i + (long)j * lda] = v; a[j + (long)i * lda] = v;
    }
    return a;
}

// dsyevr as GEMMA calls it (lapack_eigen_symmv of its lapack.cpp): all eigenvalues and
// vectors from the lower triangle, ABSTOL 1e-7, the sizes of the workspaces from the
// routine's own answer to a query. The output is W, ISUPPZ (as doubles) and Z.
static void syevr(void) {
    static const int NN[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 24, 31, 32, 33, 34, 40, 50, 64, 65, 100, 128, 143, 144, 145, 150, 200, 257, 300, 400, 520};
    for (unsigned a = 0; a < sizeof(NN) / 4; a++) for (int kind = 0; kind < 7; kind++) for (int pad = 0; pad < 2; pad++) {
        int n = NN[a], lda = n + 2 * pad, ldz = n, info = 0, lwork = -1, liwork = -1, m = 0, il = 0, iu = 0;
        if (pad && (n > 150 || kind > 1)) continue;
        char jobz = 'V', range = 'A', uplo = 'L';
        double abstol = 1.0E-7, vl = 0.0, vu = 0.0, wq[1]; int iq[1];
        u64 s = fresh();
        double *A = symm(n, lda, kind);
        double *out = malloc(8L * ((long)n * n + 3L * n) + 8);
        int *isuppz = malloc(8L * n + 8);
        for (long i = 0; i < (long)n * n + 3L * n; i++) out[i] = 0.0;
        for (int i = 0; i < 2 * n; i++) isuppz[i] = 0;
        dsyevr_(&jobz, &range, &uplo, &n, A, &lda, &vl, &vu, &il, &iu, &abstol, &m, out, out + 3 * n, &ldz, isuppz, wq, &lwork, iq, &liwork, &info);
        lwork = (int)wq[0]; liwork = iq[0];
        double *work = malloc(8L * lwork + 8); int *iwork = malloc(4L * liwork + 8);
        dsyevr_(&jobz, &range, &uplo, &n, A, &lda, &vl, &vu, &il, &iu, &abstol, &m, out, out + 3 * n, &ldz, isuppz, work, &lwork, iwork, &liwork, &info);
        for (int i = 0; i < 2 * n; i++) out[n + i] = (double)isuppz[i];
        fprintf(OUT, "dsyevr n=%d lda=%d kind=%d lwork=%d liwork=%d info=%d m=%d seed=%llu |", n, lda, kind, lwork, liwork, info, m, s); pd(out, (long)n * n + 3L * n); fprintf(OUT, "\n");
        free(A); free(out); free(isuppz); free(work); free(iwork);
    }
}

void entry(void) {
    const char *w = inj_open();
    fprintf(OUT, "# OpenBLAS core %s, one thread\n", openblas_get_corename());
    if (streq(w, "dlarfg")) larfg();
    else if (streq(w, "dsytrd")) sytrd();
    else if (streq(w, "dormtr")) ormtr();
    else if (streq(w, "dsyevr")) syevr();
    inj_close();
}
