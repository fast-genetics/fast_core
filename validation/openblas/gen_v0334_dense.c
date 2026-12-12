// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of the dense routines of fast_openblas::v0334::lapack that Armadillo calls in
// SAIGE 1.5.3: routines of OpenBLAS 0.3.34 and of the LAPACK it bundles, called through their
// Fortran entries as Armadillo calls them, on inputs both sides make from a seed (the
// generator and the matrices below are repeated in crates/openblas/tests/v0334_dense.rs),
// with one thread. A line of the key:
//
//   <routine> <name=value ...> | <every output word in hexadecimal>
//   <routine> <name=value ...> | h:<hash of the words> [n:<hash with the sign of every NaN cleared>]
//
// Outputs of more than 24 words are kept as a 64-bit FNV-1a hash of their bytes; the second
// hash is written when the output holds a NaN (the sign of a NaN that an invalid operation
// makes is the processor's). With the argument `full` every word is written.
//
//   cc -O1 gen_v0334_dense.c -o gen -lopenblas -lm
//   OPENBLAS_CORETYPE=Haswell OPENBLAS_NUM_THREADS=1 ./gen <routine> [full] > v0334_<routine>.txt
//
// The first line of the output names the core OpenBLAS ran with.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <math.h>

extern char *openblas_get_corename(void);
extern char *openblas_get_config(void);
extern void openblas_set_num_threads(int);
extern void dgeqrf_(int *, int *, double *, int *, double *, double *, int *, int *);
extern void dorgqr_(int *, int *, int *, double *, int *, double *, double *, int *, int *);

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
static double *dv(long n) { double *p = malloc((n > 0 ? n : 1) * 8); for (long i = 0; i < n; i++) p[i] = rd(); return p; }
static uint64_t seed_no = 0;
static uint64_t fresh(void) { st = 0x1234567ULL + 7919ULL * (++seed_no); return seed_no; }
static double from_bits(uint64_t b) { double x; memcpy(&x, &b, 8); return x; }
static uint64_t bits(double x) { uint64_t b; memcpy(&b, &x, 8); return b; }

// the output of a case, collected and then written whole or as hashes
static int full = 0;
static uint64_t *ow = NULL; static long on = 0, ocap = 0;
static void out_reset(void) { on = 0; }
static void out_d(const double *x, long n) {
    if (on + n > ocap) { ocap = 2 * (on + n) + 64; ow = realloc(ow, 8 * ocap); }
    for (long i = 0; i < n; i++) ow[on++] = bits(x[i]);
}
static uint64_t fnv(int canon) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (long i = 0; i < on; i++) {
        uint64_t w = ow[i];
        if (canon && isnan(from_bits(w))) w &= ~(1ULL << 63);
        for (int b = 0; b < 8; b++) { h ^= (w >> (8 * b)) & 0xff; h *= 0x100000001b3ULL; }
    }
    return h;
}
static void out_write(void) {
    if (full || on <= 24) { for (long i = 0; i < on; i++) printf(" %016llx", (unsigned long long)ow[i]); }
    else {
        int nan = 0;
        for (long i = 0; i < on; i++) if (isnan(from_bits(ow[i]))) nan = 1;
        printf(" h:%016llx", (unsigned long long)fnv(0));
        if (nan) printf(" n:%016llx", (unsigned long long)fnv(1));
    }
    printf("\n");
}

static const uint64_t QNAN = 0x7ff8000000000000ULL;

// The m x n matrix of a case (leading dimension lda, the rows below m random too), by kind:
//  0 random; 1 as Firth's weighted design: column 0 positive, the others column 0 times 0, 1
//  or 2; 2 one column of zeros; 3 column 1 three times column 0; 4 the last column the sum of
//  the first two (with two columns: half of the first); 5 times 2^-1000 (subnormal numbers);
//  6 times 2^1000; 7 times 2^1015 (norms above the largest double); 8 the lower half of the
//  rows zero; 9 one NaN; 10 one +Inf and one -Inf; 11 zero but the diagonal; 12 whole numbers
//  from -2 to 2.
static double *matrix(int m, int n, int lda, int kind) {
    double *a = dv((long)lda * n);
    long mn = (long)m * n;
    switch (kind) {
    case 1:
        for (int i = 0; i < m; i++) {
            double w = fabs(a[i]) * 0x1p-9;
            a[i] = w;
            for (int j = 1; j < n; j++) a[i + (long)j * lda] = w * (double)(next() % 3);
        }
        break;
    case 2: { int j0 = (int)(next() % n); for (int i = 0; i < m; i++) a[i + (long)j0 * lda] = 0.0; break; }
    case 3: if (n >= 2) for (int i = 0; i < m; i++) a[i + lda] = 3.0 * a[i]; break;
    case 4:
        if (n >= 3) for (int i = 0; i < m; i++) a[i + (long)(n - 1) * lda] = a[i] + a[i + lda];
        else if (n == 2) for (int i = 0; i < m; i++) a[i + lda] = a[i] * 0.5;
        break;
    case 5: case 6: case 7: {
        double s = kind == 5 ? 0x1p-1000 : (kind == 6 ? 0x1p1000 : 0x1p1015);
        for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) a[i + (long)j * lda] *= s;
        break;
    }
    case 8: for (int j = 0; j < n; j++) for (int i = (m + 1) / 2; i < m; i++) a[i + (long)j * lda] = 0.0; break;
    case 9: { long p = (long)(next() % mn); a[p % m + (p / m) * lda] = from_bits(QNAN); break; }
    case 10: {
        long p = (long)(next() % mn); a[p % m + (p / m) * lda] = INFINITY;
        long q = (long)(next() % mn); a[q % m + (q / m) * lda] = -INFINITY;
        break;
    }
    case 11: for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) if (i != j) a[i + (long)j * lda] = 0.0; break;
    case 12: for (int j = 0; j < n; j++) for (int i = 0; i < m; i++) a[i + (long)j * lda] = (double)((long)(next() % 5) - 2); break;
    }
    return a;
}

// dgeqrf and dorgqr as Armadillo's qr_econ calls them: a workspace query, then the
// factorisation with max(answer, max(m, n)), then the first min(m, n) columns of Q in place
// (k = n <= m; for m < n, as Armadillo's qr, the m x m Q). Output: A after dgeqrf (lda x n),
// tau, and the columns of Q (m rows each).
static void qr_case(int m, int n, int lda, int kind) {
    uint64_t s = fresh();
    double *A = matrix(m, n, lda, kind);
    int k = m < n ? m : n, info = 0, lq = -1, info2 = 0;
    double wq[2];
    double *tau = malloc(8L * (k > 0 ? k : 1));
    dgeqrf_(&m, &n, A, &lda, tau, wq, &lq, &info);
    int lw = (int)wq[0]; if (lw < m) lw = m; if (lw < n) lw = n; if (lw < 1) lw = 1;
    double *work = malloc(8L * lw);
    dgeqrf_(&m, &n, A, &lda, tau, work, &lw, &info);
    out_reset(); out_d(A, (long)lda * n); out_d(tau, k);
    int qn = k;
    dorgqr_(&m, &qn, &k, A, &lda, tau, work, &lw, &info2);
    for (int j = 0; j < qn; j++) out_d(A + (long)j * lda, m);
    printf("qr m=%d n=%d lda=%d kind=%d lwork=%d info=%d seed=%llu |", m, n, lda, kind, lw, info + info2, (unsigned long long)s);
    out_write();
    free(A); free(tau); free(work);
}

static void qr(void) {
    static const int MS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 31, 32, 33, 64, 65, 100, 257};
    static const int BIG[] = {1000, 2047, 2048, 2049, 4099, 10007, 100003};
    for (unsigned a = 0; a < sizeof(MS) / 4; a++) for (int n = 1; n <= 8; n++) for (int kind = 0; kind <= 12; kind++) {
        int m = MS[a];
        if (kind >= 5 && kind <= 7 && !(n <= 3 || n == 8)) continue;
        qr_case(m, n, m, kind);
        if (kind <= 1) qr_case(m, n, m + 3, kind);
    }
    for (unsigned a = 0; a < sizeof(BIG) / 4; a++) for (int n = 1; n <= 8; n++) for (int kind = 0; kind <= 9; kind++) {
        if (kind >= 4 && kind <= 7) continue;
        if (BIG[a] > 10007 && n > 2 && kind > 1) continue;
        qr_case(BIG[a], n, BIG[a], kind);
    }
    static const int NW[] = {9, 12, 16, 31, 32};
    static const int MW[] = {1, 5, 9, 16, 31, 32, 33, 64, 100, 1000};
    for (unsigned b = 0; b < sizeof(NW) / 4; b++) for (unsigned a = 0; a < sizeof(MW) / 4; a++) for (int kind = 0; kind <= 12; kind += 3) {
        qr_case(MW[a], NW[b], MW[a], kind);
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: gen_v0334_dense <routine> [full]\n"); return 2; }
    full = argc > 2 && !strcmp(argv[2], "full");
    openblas_set_num_threads(1);
    fprintf(stderr, "%s\n", openblas_get_config());
    printf("# OpenBLAS core %s, one thread\n", openblas_get_corename());
    const char *w = argv[1];
    if (!strcmp(w, "qr")) qr();
    else { fprintf(stderr, "unknown routine %s\n", w); return 2; }
    return 0;
}
