// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_openblas::v039::syevr::dsyevr_lower_v2: dsyevr of the pinned GEMMA
// binary (LAPACK 3.9.0 in OpenBLAS 0.3.9, Haswell kernels, one thread) on matrices that hold
// NaNs and infinities. Run inside that binary by validation/pinned_gemma/inject.sh, through
// make_key_v039_syevr_nan.sh, which starts it again after a case the library does not finish.
//
// The argument is "first,last": the numbers of the first and the last case to run ("0,0"
// writes the head line and how many cases there are). Before a case its head is written and
// flushed and a timer of LIMIT seconds is set; a case the library ends gets its result on the
// same line, and a case it does not end leaves the head alone on the last line (the timer or
// a fault ends the process), which the script completes with ": unfinished".
#include "../pinned_gemma/inj.h"
extern void dsyevr_(char *, char *, char *, int *, double *, int *, double *, double *, int *, int *, double *, int *, double *, double *, int *, int *, double *, int *, int *, int *, int *);
struct itv { long isec, iusec, vsec, vusec; };
extern int setitimer(int, const struct itv *, struct itv *);
#define LIMIT 3

#define PNAN 0x7ff8000000000000ULL
#define NNAN 0xfff8000000000000ULL
#define PINF 0x7ff0000000000000ULL
#define NINF 0xfff0000000000000ULL

// The matrix of a case (crates/openblas/tests/v039_syevr_v2.rs repeats it): n x n by columns,
// symmetric, from the seed. First the doubles of a symmetric matrix are drawn (as kind 0 of
// gen_v039_dense.c), then by kind:
//   0 every element +NaN.  1 every element -NaN.  2 every element a quiet NaN of a random sign
//   and payload.  3 +NaN at the place `pos` of the lower triangle (counted by columns) and its
//   mirror.  4 there a -NaN with a random payload.  5 there +Inf.  6 there -Inf.
//   7 every element +Inf.  8 every element -Inf.  9 every element an infinity of a random sign.
//   10 each element of the triangle with probability 1/4 a NaN (random sign, half of them with
//   a payload), 1/4 an infinity of a random sign.  11 each with probability 1/6 a NaN.
//   12 each with probability 1/6 an infinity.  13 the diagonal +NaN.  14 everything but the
//   diagonal +NaN.  15 the diagonal +Inf.  16 everything but the diagonal +Inf.
//   17 zeros, and +NaN at `pos`.  18 zeros, and +Inf at `pos`.  19 a signalling NaN at `pos`.
//   20 zeros, and -NaN at `pos`.  21 zeros, and -Inf at `pos`.
// Kinds 22 to 31 (`matrix2`) keep a part of the doubles, put zeros elsewhere, and then set
// NaNs and infinities, so that the matrix falls into blocks:
//   22 the diagonal, and +NaN at the diagonal place `pos`.  23 the diagonal, and +NaN below
//   the diagonal place `pos`.  24 as 23, and -Inf at the diagonal place `pos`.
//   25 blocks of order 2 on the diagonal, and +NaN at one of the three places of block
//   `pos / 3`.  26 the same blocks, and three NaNs of random signs and payloads in block
//   `pos / 2`.  27 a tridiagonal matrix, and +NaN at a place of the diagonal (`pos < n`) or
//   below it.  28 blocks of order 3, and +NaN at a random place of one.  29 half of the
//   elements zero, an eighth NaNs of random signs and payloads, a sixteenth infinities.
//   30 the diagonal, and three NaNs of random signs and payloads in the block of order 2 at
//   `pos`.  31 every double, one NaN at a random place and one infinity at another.
static double rnan(void) { u64 u = next(); return bits_d(PNAN | (u & 0x8000000000000000ULL) | ((u & 1) ? ((u >> 8) & 0x7ffffffffffffULL) : 0)); }
static double rinf(void) { return bits_d(next() & 1 ? NINF : PINF); }
static void set(double *a, int n, int i, int j, double v) { a[i + j * n] = v; a[j + i * n] = v; }
static double pnan(void) { return bits_d(PNAN | (next() & 0x8007ffffffffffffULL)); }
static void matrix2(double *a, int n, int kind, int pos) {
    for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) {
        int keep = 0;
        if (kind == 25 || kind == 26) keep = i == j + 1 && j % 2 == 0;
        if (kind == 27) keep = i == j + 1;
        if (kind == 28) keep = i / 3 == j / 3;
        if (kind == 29 || kind == 31) keep = 1;
        if (!keep) set(a, n, i, j, 0.0);
    }
    switch (kind) {
    case 22: set(a, n, pos, pos, bits_d(PNAN)); break;
    case 23: set(a, n, pos + 1, pos, bits_d(PNAN)); break;
    case 24: set(a, n, pos + 1, pos, bits_d(PNAN)); set(a, n, pos, pos, bits_d(NINF)); break;
    case 25: { int b = pos / 3, e = pos % 3; set(a, n, 2 * b + (e > 0), 2 * b + (e == 2), bits_d(PNAN)); } break;
    case 26: { int b = pos / 2; set(a, n, 2 * b, 2 * b, pnan()); set(a, n, 2 * b + 1, 2 * b, pnan()); set(a, n, 2 * b + 1, 2 * b + 1, pnan()); } break;
    case 27: if (pos < n) set(a, n, pos, pos, bits_d(PNAN)); else set(a, n, pos - n + 1, pos - n, bits_d(PNAN)); break;
    case 28: { u64 u = next(); int b = (int)(u % (u64)(n / 3)), i = 3 * b + (int)((u >> 8) % 3), j = 3 * b + (int)((u >> 16) % 3);
               if (j > i) { int t = i; i = j; j = t; } set(a, n, i, j, bits_d(PNAN)); } break;
    case 29: for (int j = 0; j < n; j++) for (int i = j; i < n; i++) {
                 u64 u = next() % 16;
                 if (u < 8) set(a, n, i, j, 0.0); else if (u < 10) set(a, n, i, j, pnan()); else if (u == 10) set(a, n, i, j, rinf());
             } break;
    case 30: set(a, n, pos, pos, pnan()); set(a, n, pos + 1, pos, pnan()); set(a, n, pos + 1, pos + 1, pnan()); break;
    case 31: { u64 u = next(); int i1 = (int)(u % (u64)n), j1 = (int)((u >> 8) % (u64)(i1 + 1));
               set(a, n, i1, j1, bits_d((u >> 20) & 1 ? PNAN : NNAN));
               u = next(); int i2 = (int)(u % (u64)n), j2 = (int)((u >> 8) % (u64)(i2 + 1));
               if (i2 != i1 || j2 != j1) set(a, n, i2, j2, rinf()); } break;
    }
}
static void matrix(double *a, int n, int kind, int pos) {
    int p = 0;
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) a[i + j * n] = 0.0;
    for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) { double v = rd(); a[i + j * n] = v; a[j + i * n] = v; }
    if (kind >= 22) { matrix2(a, n, kind, pos); return; }
    for (int j = 0; j < n; j++) for (int i = j; i < n; i++, p++) {
        double v = a[i + j * n];
        int here = p == pos;
        switch (kind) {
        case 0: v = bits_d(PNAN); break;
        case 1: v = bits_d(NNAN); break;
        case 2: v = bits_d(PNAN | (next() & 0x8007ffffffffffffULL)); break;
        case 3: if (here) v = bits_d(PNAN); break;
        case 4: if (here) v = bits_d(NNAN | (next() & 0x7ffffffffffffULL)); break;
        case 5: if (here) v = bits_d(PINF); break;
        case 6: if (here) v = bits_d(NINF); break;
        case 7: v = bits_d(PINF); break;
        case 8: v = bits_d(NINF); break;
        case 9: v = rinf(); break;
        case 10: { u64 u = next() & 3; if (u == 0) v = rnan(); else if (u == 1) v = rinf(); } break;
        case 11: if (next() % 6 == 0) v = rnan(); break;
        case 12: if (next() % 6 == 0) v = rinf(); break;
        case 13: if (i == j) v = bits_d(PNAN); break;
        case 14: if (i != j) v = bits_d(PNAN); break;
        case 15: if (i == j) v = bits_d(PINF); break;
        case 16: if (i != j) v = bits_d(PINF); break;
        case 17: v = here ? bits_d(PNAN) : 0.0; break;
        case 18: v = here ? bits_d(PINF) : 0.0; break;
        case 19: if (here) v = bits_d(0x7ff0000000000000ULL | (next() & 0x8007ffffffffffffULL) | 1); break;
        case 20: v = here ? bits_d(NNAN) : 0.0; break;
        case 21: v = here ? bits_d(NINF) : 0.0; break;
        }
        a[i + j * n] = v; a[j + i * n] = v;
    }
}

static long first, last, id;
// dsyevr as GEMMA calls it (lapack_eigen_symmv of its lapack.cpp), as in gen_v039_dense.c.
// The output is W, ISUPPZ (as doubles) and Z, which are zero before the call.
static void one(int n, int kind, int pos) {
    static double A[64 * 64], out[64 * 64 + 3 * 64], work[33 * 64 + 64];
    static int isuppz[2 * 64], iwork[10 * 64 + 64];
    id++;
    if (id < first || id > last) return;
    st = 0x1234567ULL + 7919ULL * (u64)(100000 + id);
    matrix(A, n, kind, pos);
    int lda = n, ldz = n, info = 0, lwork = -1, liwork = -1, m = 0, il = 0, iu = 0;
    char jobz = 'V', range = 'A', uplo = 'L';
    double abstol = 1.0E-7, vl = 0.0, vu = 0.0, wq[1]; int iq[1];
    long words = (long)n * n + 3L * n;
    for (long i = 0; i < words; i++) out[i] = 0.0;
    for (int i = 0; i < 2 * n; i++) isuppz[i] = 0;
    fprintf(OUT, "dsyevr_nan id=%ld n=%d kind=%d pos=%d seed=%ld :", id, n, kind, pos, 100000 + id); fflush(OUT);
    struct itv on = {0, 0, LIMIT, 0}, off = {0, 0, 0, 0};
    setitimer(0, &on, 0);
    dsyevr_(&jobz, &range, &uplo, &n, A, &lda, &vl, &vu, &il, &iu, &abstol, &m, out, out + 3 * n, &ldz, isuppz, wq, &lwork, iq, &liwork, &info);
    lwork = (int)wq[0]; liwork = iq[0];
    dsyevr_(&jobz, &range, &uplo, &n, A, &lda, &vl, &vu, &il, &iu, &abstol, &m, out, out + 3 * n, &ldz, isuppz, work, &lwork, iwork, &liwork, &info);
    setitimer(0, &off, 0);
    for (int i = 0; i < 2 * n; i++) out[n + i] = (double)isuppz[i];
    fprintf(OUT, " info=%d m=%d |", info, m);
    for (long i = 0; i < words; i++) fprintf(OUT, " %016llx", d_bits(out[i]));
    fprintf(OUT, "\n"); fflush(OUT);
}

void entry(void) {
    const char *w = inj_open();
    const char *c = w;
    first = 0; for (; *c >= '0' && *c <= '9'; c++) first = first * 10 + (*c - '0');
    last = 0; for (c += *c == ','; *c >= '0' && *c <= '9'; c++) last = last * 10 + (*c - '0');
    id = 0;
    for (int n = 1; n <= 8; n++) {
        int tri = n * (n + 1) / 2;
        static const int WHOLE[] = {0, 1, 2, 7, 8, 9, 13, 14, 15, 16};
        for (unsigned k = 0; k < sizeof(WHOLE) / 4; k++) one(n, WHOLE[k], 0);
        for (int kind = 3; kind <= 6; kind++) for (int pos = 0; pos < tri; pos++) one(n, kind, pos);
        if (n <= 5) for (int kind = 17; kind <= 21; kind++) for (int pos = 0; pos < tri; pos++) one(n, kind, pos);
        for (int kind = 10; kind <= 12; kind++) for (int rep = 0; rep < 6; rep++) one(n, kind, -1 - rep);
    }
    // larger orders: the blocked reduction starts above 32
    static const int BIG[] = {9, 12, 16, 24};
    for (unsigned b = 0; b < sizeof(BIG) / 4; b++) {
        int n = BIG[b], tri = n * (n + 1) / 2;
        static const int WHOLE[] = {0, 2, 7, 13, 14};
        for (unsigned k = 0; k < sizeof(WHOLE) / 4; k++) one(n, WHOLE[k], 0);
        static const int AT[] = {0, 1, 2, -2, -1};   // the first places of the triangle and the last
        for (int kind = 3; kind <= 6; kind++) for (int t = 0; t < 5; t++) one(n, kind, AT[t] < 0 ? tri + AT[t] : AT[t]);
        for (int kind = 10; kind <= 12; kind++) for (int rep = 0; rep < 2; rep++) one(n, kind, -1 - rep);
    }
    // matrices that fall into blocks
    for (int n = 2; n <= 8; n++) {
        for (int pos = 0; pos < n; pos++) one(n, 22, pos);
        for (int pos = 0; pos < n - 1; pos++) one(n, 23, pos);
        for (int pos = 0; pos < n - 1; pos++) one(n, 24, pos);
        for (int pos = 0; pos < 3 * (n / 2); pos++) one(n, 25, pos);
        for (int pos = 0; pos < 2 * (n / 2); pos++) one(n, 26, pos);
        for (int pos = 0; pos < 2 * n - 1; pos++) one(n, 27, pos);
        if (n >= 3) for (int rep = 0; rep < 3; rep++) one(n, 28, rep);
        for (int rep = 0; rep < 8; rep++) one(n, 29, rep);
        for (int pos = 0; pos < n - 1; pos++) one(n, 30, pos);
        for (int rep = 0; rep < 4; rep++) one(n, 31, rep);
    }
    if (last == 0) fprintf(OUT, "# OpenBLAS core %s, one thread; %ld cases, each given %d seconds\n", openblas_get_corename(), id, LIMIT);
    inj_close();
}
