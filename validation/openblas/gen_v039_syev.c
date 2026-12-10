// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_openblas::v039::syev: dsyev and the routines under it that the
// module adds (dlartg, dlaev2, dlasr, dsteqr, dorgtr), as the pinned GEMMA binary holds them (LAPACK 3.9.0
// in OpenBLAS 0.3.9, Haswell kernels, one thread). Run inside that binary by
// validation/pinned_gemma/inject.sh; crates/openblas/tests/v039_syev.rs repeats the inputs.
#include "../pinned_gemma/inj.h"
extern void dsyev_(char *, char *, int *, double *, int *, double *, double *, int *, int *);
extern void dsytrd_(char *, int *, double *, int *, double *, double *, double *, double *, int *, int *);
extern void dorgtr_(char *, int *, double *, int *, double *, double *, int *, int *);
extern void dsteqr_(char *, int *, double *, double *, double *, int *, double *, int *);
extern void dlartg_(double *, double *, double *, double *, double *);
extern void dlaev2_(double *, double *, double *, double *, double *, double *, double *);
extern void dlasr_(char *, char *, char *, int *, int *, double *, double *, double *, int *);

// the output of a case: words, written in full or (the generator's argument ends in ":h",
// more than 48 words) as a hash, with a second hash without the sign of NaNs where there is one
static u64 *ob; static long on, ocap;
static void o_reset(void) { on = 0; }
static void o_w(u64 w) { if (on == ocap) { long nc = ocap ? 2 * ocap : 1024; u64 *nb = malloc(nc * 8); for (long i = 0; i < on; i++) nb[i] = ob[i]; if (ob) free(ob); ob = nb; ocap = nc; } ob[on++] = w; }
static void o_d(const double *x, long n) { for (long i = 0; i < n; i++) o_w(d_bits(x[i])); }
static void o_end(void) {
    if (hash_long && on > 48) {
        u64 h = 0xcbf29ce484222325ULL, c = 0xcbf29ce484222325ULL; int nan = 0;
        for (long i = 0; i < on; i++) {
            u64 x = ob[i];
            u64 y = ((x >> 52) & 0x7ff) == 0x7ff && (x & 0xfffffffffffffULL) ? (nan = 1, x & 0x7fffffffffffffffULL) : x;
            for (int k = 0; k < 8; k++) { h ^= (x >> (8 * k)) & 0xff; h *= 0x100000001b3ULL; c ^= (y >> (8 * k)) & 0xff; c *= 0x100000001b3ULL; }
        }
        if (nan) fprintf(OUT, " h:%016llx n:%016llx\n", h, c); else fprintf(OUT, " h:%016llx\n", h);
    } else { for (long i = 0; i < on; i++) fprintf(OUT, " %016llx", ob[i]); fprintf(OUT, "\n"); }
}
static double pw2(int k) { double x = 1.0; while (k > 0) { x *= 2.0; k--; } while (k < 0) { x *= 0.5; k++; } return x; }
// the NaN of the inputs: the one an invalid operation makes on x86-64
#define NANV bits_d(0xfff8000000000000ULL)

// The symmetric matrix of a dsyev case, n x n by columns with the leading dimension lda,
// both triangles (the padding rows hold any doubles).
//  0: any doubles.
//  1: X X' / p with X of n x p doubles, p = max(1, n / 3): of rank p, n - p eigenvalues of zero.
//  2: a relationship matrix: n x p genotypes 0, 1, 2 with p = 2 n + 1, each column less its
//     mean, then X X' / p (one eigenvalue of zero).
//  3: kind 0 times 2^-600.  4: kind 0 times 2^600 (dsyev scales both).
//  5: a diagonal matrix.  6: the unit matrix.  8: the zero matrix.
//  7: kind 0 with one NaN below the diagonal.  12: kind 0 with a NaN as its first element.
//  9: 3 I + u u' with u of small whole numbers (n - 1 equal eigenvalues).
// 10: two blocks of any doubles and zeros between them.
// 11: kind 1 times 2^-1040 (subnormal numbers).
static double *symm(int n, int lda, int kind) {
    double *a = dv((long)lda * n);
    if (kind == 1 || kind == 11) {
        int p = n / 3 > 1 ? n / 3 : 1; double *B = dv((long)n * p), sc = pw2(-1040);
        for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
            double v = 0.0;
            for (int l = 0; l < p; l++) v += B[(long)i * p + l] * B[(long)j * p + l];
            v = v / (double)p;
            if (kind == 11) v = v * sc;
            a[i + (long)j * lda] = v; a[j + (long)i * lda] = v;
        }
        free(B);
        return a;
    }
    if (kind == 2) {
        int p = 2 * n + 1; double *B = malloc(8L * n * p + 8);
        for (long i = 0; i < (long)n * p; i++) B[i] = (double)(next() % 3);
        for (int l = 0; l < p; l++) {
            double s = 0.0;
            for (int i = 0; i < n; i++) s += B[(long)i * p + l];
            s = s / (double)n;
            for (int i = 0; i < n; i++) B[(long)i * p + l] -= s;
        }
        for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) {
            double v = 0.0;
            for (int l = 0; l < p; l++) v += B[(long)i * p + l] * B[(long)j * p + l];
            v = v / (double)p;
            a[i + (long)j * lda] = v; a[j + (long)i * lda] = v;
        }
        free(B);
        return a;
    }
    if (kind == 9) {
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
        if (kind == 10 && j < n / 2 && i >= n / 2) v = 0.0;
        if (kind == 3) v = v * 0x1p-600;
        if (kind == 4) v = v * 0x1p600;
        if ((kind == 5 || kind == 6 || kind == 8) && i != j) v = 0.0;
        if (kind == 6) v = 1.0;
        if (kind == 6 && i != j) v = 0.0;
        if (kind == 8) v = 0.0;
        a[i + (long)j * lda] = v; a[j + (long)i * lda] = v;
    }
    if (kind == 7) { int i = n / 2, j = n / 3; a[i + (long)j * lda] = NANV; a[j + (long)i * lda] = NANV; }
    if (kind == 12) a[0] = NANV;
    return a;
}

static void one_syev(int n, int lda, int kind, int lwork) {
    int info = 0; char jobz = 'V', uplo = 'L';
    u64 s = fresh();
    double *A = symm(n, lda, kind);
    double *w = malloc(8L * n + 8), *work = malloc(8L * lwork + 8);
    for (int i = 0; i < n; i++) w[i] = 0.0;
    dsyev_(&jobz, &uplo, &n, A, &lda, w, work, &lwork, &info);
    fprintf(OUT, "dsyev n=%d lda=%d kind=%d lwork=%d info=%d seed=%llu |", n, lda, kind, lwork, info, s);
    o_reset(); o_d(w, n); o_d(A, (long)lda * n); o_end();
    free(A); free(w); free(work);
}

// dsyev for all eigenvalues and vectors from the lower triangle. LWORK is 3 N (what GEMMA
// gives: dsytrd and dorgtr unblocked) for every kind and size; 34 N (the routine's answer to
// a query: both blocked), 10 N (blocks of 8) and 3 N - 1 (the least) for some. The output is
// W and the whole of A.
static void syev(void) {
    static const int NN[] = {1, 2, 3, 4, 5, 8, 16, 31, 32, 33, 34, 50, 64, 65, 100, 128, 129, 130, 131, 150, 161, 162, 200, 257, 300};
    static const int KK[] = {0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 7, 12};
    for (unsigned a = 0; a < sizeof(NN) / 4; a++) {
        int n = NN[a];
        for (unsigned b = 0; b < sizeof(KK) / 4; b++) {
            int kind = KK[b];
            if ((kind == 7 || kind == 12) && n > 65) continue;
            one_syev(n, n, kind, 3 * n);
        }
        for (int kind = 0; kind < 2; kind++) if (n <= 150) one_syev(n, n + 2, kind, 3 * n);
        if (n >= 33) for (int kind = 0; kind < 3; kind++) one_syev(n, n, kind, 34 * n);
        if (n >= 130) for (int kind = 0; kind < 2; kind++) one_syev(n, n, kind, 10 * n);
        if (n <= 34) one_syev(n, n, 0, 3 * n - 1 > 1 ? 3 * n - 1 : 1);
    }
}

// dlartg on doubles of every size: variant 0 any two doubles; 1 to 8 each times a power of
// two from a list that crosses 2^-484 and 2^484; 9 a zero g; 10 a zero f; 11 and 12 a NaN.
static void lartg(void) {
    static const int EX[] = {0, 400, 478, 484, 490, 500, 900, 1000};
    for (int v = 0; v < 13; v++) for (int r = 0; r < 40; r++) {
        u64 s = fresh();
        double f = rd(), g = rd(), o[3];
        if (v >= 1 && v <= 8) {
            int ef = EX[next() % 8], eg = EX[next() % 8];
            f = f * pw2(v & 1 ? ef : -ef); g = g * pw2(v & 2 ? eg : -eg);
            if (v > 4) g = f * (1.0 + ru());
        }
        if (v == 9) g = 0.0;
        if (v == 10) f = 0.0;
        if (v == 11) g = NANV;
        if (v == 12) f = NANV;
        dlartg_(&f, &g, o, o + 1, o + 2);
        fprintf(OUT, "dlartg variant=%d seed=%llu |", v, s); o_reset(); o_d(o, 3); o_end();
    }
}

// a NaN of either sign
static double rnan(void) { return bits_d(next() & 1 ? 0xfff8000000000000ULL : 0x7ff8000000000000ULL); }

// dlaev2 on [a b; b c]. variant 0: any doubles. 1: a and c equal. 2: b zero. 3: a and c of
// opposite sign and equal size. 4: b far larger. 5: b far smaller. 6 to 12: a NaN of either
// sign in a (bit 0 of variant - 5), b (bit 1), c (bit 2).
static void laev2(void) {
    for (int v = 0; v < 13; v++) for (int r = 0; r < 30; r++) {
        u64 s = fresh();
        double a = rd(), b = rd(), c = rd(), o[4];
        if (v == 1) c = a;
        if (v == 2) b = 0.0;
        if (v == 3) c = -a;
        if (v == 4) b = b * pw2(200);
        if (v == 5) b = b * pw2(-200);
        if (v >= 6) { int m = v - 5; if (m & 1) a = rnan(); if (m & 2) b = rnan(); if (m & 4) c = rnan(); }
        dlaev2_(&a, &b, &c, o, o + 1, o + 2, o + 3);
        fprintf(OUT, "dlaev2 variant=%d seed=%llu |", v, s); o_reset(); o_d(o, 4); o_end();
    }
}

// dlasr from the right with a variable pivot, forward (direct 0) or backward (1), on a
// matrix of m rows and n columns of any doubles. variant 0: rotations of any doubles. 1:
// every third rotation the identity. 2: as 0, and a tenth of the elements of the matrix and
// of the rotations are NaNs of either sign.
static void lasr(void) {
    static const int MM[] = {1, 3, 8, 130, 300}, NN[] = {1, 2, 5, 20};
    for (int a = 0; a < 5; a++) for (int b = 0; b < 4; b++) for (int dir = 0; dir < 2; dir++) for (int v = 0; v < 3; v++) {
        int m = MM[a], n = NN[b], lda = m + (v == 1 ? 2 : 0); char sd = 'R', pv = 'V', dr = dir ? 'B' : 'F';
        u64 s = fresh();
        double *A = dv((long)lda * n), *c = dv(n), *sn = dv(n);
        if (v == 1) for (int j = 0; j < n; j += 3) { c[j] = 1.0; sn[j] = 0.0; }
        if (v == 2) {
            for (long i = 0; i < (long)lda * n; i++) if (next() % 10 == 0) A[i] = rnan();
            for (int j = 0; j < n; j++) { if (next() % 10 == 0) c[j] = rnan(); if (next() % 10 == 0) sn[j] = rnan(); }
        }
        dlasr_(&sd, &pv, &dr, &m, &n, c, sn, A, &lda);
        fprintf(OUT, "dlasr m=%d n=%d lda=%d direct=%d variant=%d seed=%llu |", m, n, lda, dir, v, s); o_reset(); o_d(A, (long)lda * n); o_end();
        free(A); free(c); free(sn);
    }
}

// The tridiagonal matrix of a dsteqr case. 0: any doubles. 1: times 2^-500. 2: times 2^600
// (dsteqr scales both). 3: with every fifth off-diagonal element zero. 4: the second
// difference (2 on the diagonal, -1 beside it). 5: graded, element i times 2^-i. 6: kind 0 with
// a NaN of either sign on the diagonal. 7: kind 0 with one beside it.
static void tri(int kind, int n, double *d, double *e) {
    for (int i = 0; i < n; i++) { d[i] = rd(); e[i] = rd(); }
    for (int i = 0; i < n; i++) {
        if (kind == 1) { d[i] *= pw2(-500); e[i] *= pw2(-500); }
        if (kind == 2) { d[i] *= pw2(600); e[i] *= pw2(600); }
        if (kind == 3 && i % 5 == 4) e[i] = 0.0;
        if (kind == 4) { d[i] = 2.0; e[i] = -1.0; }
        if (kind == 5) { d[i] *= pw2(-(i % 200)); e[i] *= pw2(-(i % 200)); }
    }
    if (kind == 6) d[n / 2] = rnan();
    if (kind == 7) e[n / 3] = rnan();
}

// dsteqr with COMPZ = 'V' on a matrix Z of any doubles. The output is D, E and Z.
static void steqr(void) {
    static const int NN[] = {1, 2, 3, 4, 5, 9, 10, 33, 64, 100, 200};
    for (unsigned a = 0; a < sizeof(NN) / 4; a++) for (int kind = 0; kind < 8; kind++) for (int pad = 0; pad < 2; pad++) {
        int n = NN[a], ldz = n + pad, info = 0; char cz = 'V';
        if (kind >= 6 && n > 100) continue;
        u64 s = fresh();
        double *d = malloc(8L * n + 8), *e = malloc(8L * n + 8), *work = malloc(16L * n + 8);
        tri(kind, n, d, e);
        double *Z = dv((long)ldz * n);
        dsteqr_(&cz, &n, d, e, Z, &ldz, work, &info);
        fprintf(OUT, "dsteqr n=%d ldz=%d kind=%d info=%d seed=%llu |", n, ldz, kind, info, s);
        o_reset(); o_d(d, n); o_d(e, n - 1); o_d(Z, (long)ldz * n); o_end();
        free(d); free(e); free(work); free(Z);
    }
}

// dorgtr on the reflectors dsytrd leaves (with the workspace 32 n) of a matrix of any
// doubles. LWORK: n (what dsyev passes on from 3 N), 32 n, 8 n, n - 1. The output is A.
static void orgtr(void) {
    static const int NN[] = {1, 2, 3, 4, 5, 8, 16, 32, 33, 64, 100, 129, 130, 131, 150, 161, 162, 163, 200, 300};
    for (unsigned a = 0; a < sizeof(NN) / 4; a++) for (int w = 0; w < 4; w++) {
        int n = NN[a], lda = n + (w == 1 ? 3 : 0), info = 0, lw0 = 32 * n; char ul = 'L';
        int lwork = w == 0 ? n : (w == 1 ? 32 * n : (w == 2 ? 8 * n : n - 1));
        if (lwork < 1) lwork = 1;
        u64 s = fresh();
        double *A = dv((long)lda * n), *d = dv(n), *e = dv(n), *tau = dv(n), *work = malloc(8L * lw0 + 8);
        dsytrd_(&ul, &n, A, &lda, d, e, tau, work, &lw0, &info);
        dorgtr_(&ul, &n, A, &lda, tau, work, &lwork, &info);
        fprintf(OUT, "dorgtr n=%d lda=%d lwork=%d info=%d seed=%llu |", n, lda, lwork, info, s);
        o_reset(); o_d(A, (long)lda * n); o_end();
        free(A); free(d); free(e); free(tau); free(work);
    }
}

void entry(void) {
    const char *w = inj_open();
    fprintf(OUT, "# OpenBLAS core %s, one thread\n", openblas_get_corename());
    if (streq(w, "dsyev")) syev();
    else if (streq(w, "dlartg")) lartg();
    else if (streq(w, "dlaev2")) laev2();
    else if (streq(w, "dlasr")) lasr();
    else if (streq(w, "dsteqr")) steqr();
    else if (streq(w, "dorgtr")) orgtr();
    inj_close();
}
