// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of the dense routines of fast_openblas::v0334::lapack that Armadillo calls in
// SAIGE 1.5.3 (qr, syrk, potrf, svd): routines of OpenBLAS 0.3.34 and of the LAPACK it
// bundles, called through their Fortran entries as Armadillo calls them, on inputs both
// sides make from a seed (the generator and the matrices below are repeated in
// crates/openblas/tests/v0334_dense.rs), with one thread. A line of the key:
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
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

extern char *openblas_get_corename(void);
extern char *openblas_get_config(void);
extern void openblas_set_num_threads(int);
extern void dgeqrf_(int *, int *, double *, int *, double *, double *, int *, int *);
extern void dorgqr_(int *, int *, int *, double *, int *, double *, double *, int *, int *);
extern void dsyrk_(char *, char *, int *, int *, double *, double *, int *, double *, double *, int *);
extern void dgemm_(char *, char *, int *, int *, int *, double *, double *, int *, double *, int *, double *, double *, int *);
extern void dpotrf_(char *, int *, double *, int *, int *);
extern void dpotri_(char *, int *, double *, int *, int *);
extern void dgesdd_(char *, int *, int *, double *, int *, double *, double *, int *, double *, int *, double *, int *, int *, int *);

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

// dsyrk(uplo, trans, n, k, alpha, A, lda, beta, C, ldc): A is the k x n matrix of the data
// (trans T, as Armadillo's A.t() * A calls it: alpha 1, beta 0) or n x k (trans N), made by
// `matrix` above; C starts random. Output: C (ldc x n). For Armadillo's call the upper
// triangle is also compared with dgemm('T', 'N') of the same data, and the count written to
// stderr.
static int gemm_same = 0, gemm_cases = 0;
static void syrk_case(char ul, char tr, int n, int k, int pad, int kind, int v) {
    uint64_t s = fresh();
    int ar = tr == 'T' ? k : n, ac = tr == 'T' ? n : k, lda = ar + pad, ldc = n + pad;
    double *A = matrix(ar, ac, lda, kind), *C = dv((long)ldc * n);
    double al = v == 0 ? 1.0 : (v == 1 ? -1.0 : rd()), be = v == 0 ? 0.0 : (v == 1 ? 1.0 : rd());
    dsyrk_(&ul, &tr, &n, &k, &al, A, &lda, &be, C, &ldc);
    printf("syrk uplo=%c trans=%c n=%d k=%d lda=%d ldc=%d kind=%d variant=%d seed=%llu |", ul, tr, n, k, lda, ldc, kind, v, (unsigned long long)s);
    out_reset(); out_d(C, (long)ldc * n); out_write();
    if (ul == 'U' && tr == 'T' && v == 0) {
        double *D = malloc(8L * n * n), one = 1.0, zero = 0.0; char t = 'T', nn = 'N';
        dgemm_(&t, &nn, &n, &n, &k, &one, A, &lda, A, &lda, &zero, D, &n);
        int same = 1;
        for (int j = 0; j < n; j++) for (int i = 0; i <= j; i++) if (bits(D[i + (long)j * n]) != bits(C[i + (long)j * ldc])) same = 0;
        gemm_cases++; gemm_same += same;
        if (!same && kind != 9 && kind != 10) fprintf(stderr, "syrk U T differs from dgemm T N: n=%d k=%d kind=%d\n", n, k, kind);
        free(D);
    }
    free(A); free(C);
}

static void syrk(void) {
    static const int NN[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 33};
    static const int KK[] = {1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 100, 255, 256, 257, 300, 301, 511, 512, 513, 514, 767, 768, 769, 1000, 1002, 1023, 1024, 1025, 2049, 4099, 10007, 100003, 400009};
    static const int KS[] = {1, 2, 3, 7, 8, 9, 33, 257, 301, 1002, 10007};
    static const int NS[] = {1, 2, 3, 5, 8};
    // Armadillo's call on random data, every order and length
    for (unsigned a = 0; a < sizeof(NN) / 4; a++) for (unsigned b = 0; b < sizeof(KK) / 4; b++) syrk_case('U', 'T', NN[a], KK[b], 0, 0, 0);
    // the other kinds of data
    for (unsigned a = 0; a < sizeof(NS) / 4; a++) for (unsigned b = 0; b < sizeof(KS) / 4; b++) for (int kind = 1; kind <= 12; kind++) syrk_case('U', 'T', NS[a], KS[b], 0, kind, 0);
    // other alpha and beta, leading dimensions, and the other three forms
    const char *forms[] = {"UT", "UN", "LT", "LN"};
    for (int f = 0; f < 4; f++) for (int n = 1; n <= 8; n++) for (unsigned b = 0; b < sizeof(KS) / 4; b++) for (int v = 0; v < 3; v++) {
        if (f == 0 && v == 0) continue;
        syrk_case(forms[f][0], forms[f][1], n, KS[b], (n + b + v) % 3 == 0 ? 3 : 0, 0, v);
    }
    fprintf(stderr, "syrk U T, alpha 1, beta 0: the upper triangle is that of dgemm T N in %d of %d cases\n", gemm_same, gemm_cases);
}

// A symmetric matrix of order n (leading dimension lda; the rows below n stay random), by
// kind: 0 B'B of a random n x n B (positive definite); 1 the same with two equal columns of B
// (singular); 2 B'B of a 50 x n B whose columns are the first one plus 2^-26 of noise (a
// determinant near zero, as Firth's information of a marker that is nearly constant); 3 B'B
// times 2^-1000; 4 B'B with B times 2^14 (a 2 x 2 determinant above 1 / eps); 5 random
// (indefinite); 6 diagonal with positive elements; 7 zero; 8 as 0 with one NaN, in both
// triangles. B'B is summed in plain double, in the order of the loops.
static double *sym(int n, int lda, int kind) {
    double *A = dv((long)lda * n);
    if (kind == 5) { for (int j = 0; j < n; j++) for (int i = j; i < n; i++) A[i + (long)j * lda] = A[j + (long)i * lda] = rd(); return A; }
    if (kind == 6) { for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) A[i + (long)j * lda] = i == j ? fabs(rd()) : 0.0; return A; }
    if (kind == 7) { for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) A[i + (long)j * lda] = 0.0; return A; }
    int k = kind == 2 ? 50 : n;
    double *B = dv((long)k * n);
    if (kind == 1 && n >= 2) for (int i = 0; i < k; i++) B[i + (long)(n - 1) * k] = B[i];
    if (kind == 2) for (int j = 1; j < n; j++) for (int i = 0; i < k; i++) B[i + (long)j * k] = B[i] + B[i + (long)j * k] * 0x1p-26;
    if (kind == 3 || kind == 4) for (long i = 0; i < (long)k * n; i++) B[i] *= kind == 3 ? 0x1p-500 : 0x1p14;
    for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
        double s = 0.0;
        for (int l = 0; l < k; l++) s += B[l + (long)i * k] * B[l + (long)j * k];
        A[i + (long)j * lda] = s;
    }
    if (kind == 8) {
        int i = (int)(next() % n), j = (int)(next() % n);
        A[i + (long)j * lda] = from_bits(QNAN); A[j + (long)i * lda] = from_bits(QNAN);
    }
    free(B);
    return A;
}

// dpotrf('L') and, when it succeeds, dpotri('L') (call=potrf), as Armadillo's inv_sympd calls
// them. Output: A after dpotrf, then A after dpotri (lda x n each).
static void potrf_case(int n, int lda, int kind) {
    uint64_t s = fresh();
    double *A = sym(n, lda, kind);
    char l = 'L'; int info = 0, info2 = -1;
    dpotrf_(&l, &n, A, &lda, &info);
    out_reset(); out_d(A, (long)lda * n);
    if (info == 0) { dpotri_(&l, &n, A, &lda, &info2); out_d(A, (long)lda * n); }
    printf("potrf call=potrf n=%d lda=%d kind=%d info=%d info2=%d seed=%llu |", n, lda, kind, info, info2, (unsigned long long)s);
    out_write();
    free(A);
}

// dpotri('L') alone (call=potri) of any lower triangle (the upper part random and left
// alone), by kind: 0 random;
// 1 a zero on the diagonal; 2 times 2^-1000; 3 one NaN in the triangle. Output: A (lda x n).
static void potri_case(int n, int lda, int kind) {
    uint64_t s = fresh();
    double *A = dv((long)lda * n);
    if (kind == 1) { int i = (int)(next() % n); A[i + (long)i * lda] = 0.0; }
    if (kind == 2) for (int j = 0; j < n; j++) for (int i = j; i < n; i++) A[i + (long)j * lda] *= 0x1p-1000;
    if (kind == 3) { int j = (int)(next() % n); int i = j + (int)(next() % (n - j)); A[i + (long)j * lda] = from_bits(QNAN); }
    char l = 'L'; int info = 0;
    dpotri_(&l, &n, A, &lda, &info);
    printf("potrf call=potri n=%d lda=%d kind=%d info=%d seed=%llu |", n, lda, kind, info, (unsigned long long)s);
    out_reset(); out_d(A, (long)lda * n); out_write();
    free(A);
}

static void potrf(void) {
    static const int NS[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 16, 17, 31, 32};
    for (unsigned a = 0; a < sizeof(NS) / 4; a++) for (int kind = 0; kind <= 8; kind++) for (int rep = 0; rep < (NS[a] <= 4 ? 12 : 3); rep++) {
        int n = NS[a];
        potrf_case(n, n + (rep % 3 == 2 ? 3 : 0), kind);
    }
    for (unsigned a = 0; a < sizeof(NS) / 4; a++) for (int kind = 0; kind <= 3; kind++) for (int rep = 0; rep < (NS[a] <= 4 ? 6 : 2); rep++) {
        int n = NS[a];
        potri_case(n, n + (rep % 2 ? 2 : 0), kind);
    }
}

// The n x n matrix of a case of dgesdd (leading dimension lda), by kind: 0 to 12 `matrix`
// above; 13 to 21 `sym` above (kinds 0 to 8); 22 random with A(i, j) times 2^(3 (i + j))
// (graded, growing down the diagonal) and 23 times 2^(-3 (i + j)); 24 the product of random
// n x r and r x n matrices, r = max(1, n / 2), summed in plain double (rank r); 25 a signed
// permutation (row i has +1 or -1 in column i + 1 mod n); 26 upper bidiagonal (random on
// the diagonal and above it); 27 random with the last row zero and row 1 equal to row 0.
static double *svd_matrix(int n, int lda, int kind) {
    if (kind <= 12) return matrix(n, n, lda, kind);
    if (kind <= 21) return sym(n, lda, kind - 13);
    double *a = dv((long)lda * n);
    if (kind == 22 || kind == 23) {
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) a[i + (long)j * lda] = ldexp(a[i + (long)j * lda], (kind == 22 ? 3 : -3) * (i + j));
    } else if (kind == 24) {
        int r = n / 2 > 1 ? n / 2 : 1;
        double *b = dv((long)n * r), *c = dv((long)r * n);
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) {
            double s = 0.0;
            for (int l = 0; l < r; l++) s += b[i + (long)l * n] * c[l + (long)j * r];
            a[i + (long)j * lda] = s;
        }
        free(b); free(c);
    } else if (kind == 25) {
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) a[i + (long)j * lda] = 0.0;
        for (int i = 0; i < n; i++) a[i + (long)((i + 1) % n) * lda] = (next() & 1) ? -1.0 : 1.0;
    } else if (kind == 26) {
        for (int j = 0; j < n; j++) for (int i = 0; i < n; i++) if (i != j && i + 1 != j) a[i + (long)j * lda] = 0.0;
    } else if (kind == 27) {
        for (int j = 0; j < n; j++) {
            a[n - 1 + (long)j * lda] = 0.0;
            if (n >= 3) a[1 + (long)j * lda] = a[(long)j * lda];
        }
    }
    return a;
}

// dgesdd('S') of an n x n matrix as Armadillo's svd_dc_econ calls it (pinv): lwork =
// 4 n^2 + 7 n, without a query below 1024 elements; ldu = ldvt = ld. s, U and VT start
// random. Output: A after the call (lda x n), s, U and VT (ld x n each).
static void svd_case(int n, int lda, int ld, int kind) {
    uint64_t s = fresh();
    double *A = svd_matrix(n, lda, kind);
    double *S = dv(n), *U = dv((long)ld * n), *VT = dv((long)ld * n);
    int lwork = 4 * n * n + 7 * n, info = 0;
    double *work = malloc(8L * lwork);
    int *iwork = malloc(4L * 8 * n);
    char jz = 'S';
    dgesdd_(&jz, &n, &n, A, &lda, S, U, &ld, VT, &ld, work, &lwork, iwork, &info);
    out_reset(); out_d(A, (long)lda * n); out_d(S, n); out_d(U, (long)ld * n); out_d(VT, (long)ld * n);
    printf("svd n=%d lda=%d ld=%d kind=%d info=%d seed=%llu |", n, lda, ld, kind, info, (unsigned long long)s);
    out_write();
    free(A); free(S); free(U); free(VT); free(work); free(iwork);
}

// Kind 10 (an infinity) is not in the key: dgesdd scales A by zero, which makes NaNs, and its
// dbdsqr can then loop for ever (svd_inf below shows where). The port refuses an infinity.
static void svd(void) {
    for (int n = 1; n <= 25; n++) for (int kind = 0; kind <= 27; kind++) {
        if (kind == 10) continue;
        int reps = n <= 6 ? 4 : (n <= 12 ? 2 : 1);
        for (int rep = 0; rep < reps; rep++) {
            int pad = rep % 3 == 2;
            svd_case(n, n + 2 * pad, n + pad, kind);
        }
        if (n >= 13 && (kind == 0 || kind == 13)) svd_case(n, n + 2, n + 1, kind);
    }
}

// Not a key: matrices of kind 10 (+Inf and -Inf among random numbers), each in a child
// process given 10 seconds; a line for each, the case's own or one that says it did not return.
static void svd_inf(void) {
    for (int n = 1; n <= 25; n++) for (int rep = 0; rep < 4; rep++) {
        fflush(stdout);
        pid_t pid = fork();
        if (pid == 0) { alarm(10); svd_case(n, n, n, 10); fflush(stdout); _exit(0); }
        fresh();
        int st = 0;
        waitpid(pid, &st, 0);
        if (WIFSIGNALED(st)) printf("svd n=%d lda=%d ld=%d kind=10 seed=%llu | did not return in 10 s (signal %d)\n", n, n, n, (unsigned long long)seed_no, WTERMSIG(st));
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
    else if (!strcmp(w, "syrk")) syrk();
    else if (!strcmp(w, "potrf")) potrf();
    else if (!strcmp(w, "svd")) svd();
    else if (!strcmp(w, "svd_inf")) svd_inf();
    else { fprintf(stderr, "unknown routine %s\n", w); return 2; }
    return 0;
}
