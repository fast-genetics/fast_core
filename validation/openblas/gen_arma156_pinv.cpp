// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_openblas::v0334::arma156::pinv: Armadillo's pinv() of a q x q
// matrix, compiled with the headers of RcppArmadillo 15.6.2 and linked to OpenBLAS 0.3.34 as
// the image of SAIGE 1.5.3 holds them, with the Haswell kernels on one thread. The matrices
// are made from a seed by the generator of gen_v0334_dense.c (repeated in
// crates/openblas/tests/v0334_dense.rs). A line of the key:
//
//   arma156_pinv q=<q> kind=<kind> ok=<1, or 0 for Armadillo's "pinv(): svd failed"> seed=<s> | <words>
//
// with every word of the result in hexadecimal, or a 64-bit FNV-1a hash of them (h:) for
// more than 24 words (every word with the argument `full`). Made by make_key_arma156_pinv.sh.
#include <armadillo>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static uint64_t st;
static uint64_t next() {
    uint64_t z = (st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
// a double with a random sign, 52 random bits and a binary exponent from -8 to 8
static double rd() {
    uint64_t u = next();
    uint64_t e = 1023 + ((u >> 52) & 0x7ff) % 17 - 8;
    uint64_t b = (u & 0x800FFFFFFFFFFFFFULL) | (e << 52);
    double x; std::memcpy(&x, &b, 8); return x;
}
static uint64_t seed_no = 0;
static uint64_t fresh() { st = 0x1234567ULL + 7919ULL * (++seed_no); return seed_no; }
static uint64_t bits(double x) { uint64_t b; std::memcpy(&b, &x, 8); return b; }
static double from_bits(uint64_t b) { double x; std::memcpy(&x, &b, 8); return x; }
static const double QNAN = from_bits(0x7ff8000000000000ULL);

// The q x q matrix of a case, by kind: 0 random; 1 P P' of a random q x 60 P, summed in plain
// double (a covariance, as SAIGE's VarMat); 2 the same with the last row of P equal to the
// first (singular); 3 P P' of a random q x max(1, q / 2) P (rank q / 2); 4 diagonal, every
// third element 0, the others positive; 5 diagonal, one element 2^-60 times another (below
// the tolerance); 6 zero; 7 random with a NaN off the diagonal (q = 1: the NaN); 8 random with
// +Inf off the diagonal (q = 1: +Inf); 9 diagonal with a NaN on it; 10 diagonal with +Inf and
// -Inf on it (q = 1: -Inf); 11 random times 2^-1000; 12 random times 2^1000; 13 B'B of a
// 50 x q B whose columns are the first one plus 2^-26 of noise (nearly singular); 14 P P' of
// a random q x q P whose column j is times 2^(-8 j) (singular values on both sides of the
// tolerance); 15 random symmetric.
static std::vector<double> pinv_matrix(int q, int kind) {
    std::vector<double> a(q * q);
    for (auto &v : a) v = rd();
    auto at = [&](int i, int j) -> double & { return a[i + j * q]; };
    auto diag = [&]() { for (int j = 0; j < q; j++) for (int i = 0; i < q; i++) if (i != j) at(i, j) = 0.0; };
    auto gram = [&](int k, const std::vector<double> &p) {
        for (int j = 0; j < q; j++) for (int i = 0; i < q; i++) {
            double s = 0.0;
            for (int l = 0; l < k; l++) s += p[i + l * q] * p[j + l * q];
            at(i, j) = s;
        }
    };
    switch (kind) {
    case 1: case 2: case 3: case 14: {
        int k = kind == 3 ? (q / 2 > 1 ? q / 2 : 1) : (kind == 14 ? q : 60);
        std::vector<double> p(q * k);
        for (auto &v : p) v = rd();
        if (kind == 2) for (int l = 0; l < k; l++) p[q - 1 + l * q] = p[l * q];
        if (kind == 14) for (int l = 0; l < k; l++) for (int i = 0; i < q; i++) p[i + l * q] = std::ldexp(p[i + l * q], -8 * l);
        gram(k, p);
        break;
    }
    case 4: diag(); for (int i = 0; i < q; i++) at(i, i) = i % 3 == 2 ? 0.0 : std::fabs(at(i, i)); break;
    case 5: diag(); if (q >= 2) at(q - 1, q - 1) = std::ldexp(at(0, 0), -60); break;
    case 6: for (auto &v : a) v = 0.0; break;
    case 7: { int i = (int)(next() % q), j = q > 1 ? (i + 1 + (int)(next() % (q - 1))) % q : i; at(i, j) = QNAN; break; }
    case 8: { int i = (int)(next() % q), j = q > 1 ? (i + 1 + (int)(next() % (q - 1))) % q : i; at(i, j) = INFINITY; break; }
    case 9: { diag(); int i = (int)(next() % q); at(i, i) = QNAN; break; }
    case 10: { diag(); int i = (int)(next() % q); at(i, i) = -INFINITY; if (q > 1) at((i + 1) % q, (i + 1) % q) = INFINITY; break; }
    case 11: for (auto &v : a) v = std::ldexp(v, -1000); break;
    case 12: for (auto &v : a) v = std::ldexp(v, 1000); break;
    case 13: {
        std::vector<double> b(50 * q);
        for (auto &v : b) v = rd();
        for (int j = 1; j < q; j++) for (int i = 0; i < 50; i++) b[i + j * 50] = b[i] + b[i + j * 50] * 0x1p-26;
        for (int j = 0; j < q; j++) for (int i = 0; i < q; i++) {
            double s = 0.0;
            for (int l = 0; l < 50; l++) s += b[l + i * 50] * b[l + j * 50];
            at(i, j) = s;
        }
        break;
    }
    case 15: for (int j = 0; j < q; j++) for (int i = j; i < q; i++) { double v = rd(); at(i, j) = v; at(j, i) = v; } break;
    }
    return a;
}

static int full = 0;

static void pinv_case(int q, int kind) {
    uint64_t s = fresh();
    std::vector<double> a = pinv_matrix(q, kind);
    arma::mat A(a.data(), q, q);
    arma::mat P;
    int ok = 1;
    try { P = arma::pinv(A); } catch (const std::runtime_error &) { ok = 0; }
    std::printf("arma156_pinv q=%d kind=%d ok=%d seed=%llu |", q, kind, ok, (unsigned long long)s);
    if (ok) {
        std::vector<uint64_t> w(P.n_elem);
        for (arma::uword i = 0; i < P.n_elem; i++) w[i] = bits(P[i]);
        if (full || w.size() <= 24) { for (auto x : w) std::printf(" %016llx", (unsigned long long)x); }
        else {
            uint64_t h = 0xcbf29ce484222325ULL;
            for (auto x : w) for (int b = 0; b < 8; b++) { h ^= (x >> (8 * b)) & 0xff; h *= 0x100000001b3ULL; }
            std::printf(" h:%016llx", (unsigned long long)h);
        }
    }
    std::printf("\n");
}

extern "C" char *openblas_get_corename(void);
extern "C" void openblas_set_num_threads(int);

int main(int argc, char **argv) {
    full = argc > 1 && !std::strcmp(argv[1], "full");
    openblas_set_num_threads(1);
    std::printf("# Armadillo %d.%d.%d, OpenBLAS core %s, one thread\n", ARMA_VERSION_MAJOR, ARMA_VERSION_MINOR, ARMA_VERSION_PATCH, openblas_get_corename());
    for (int q = 1; q <= 25; q++) for (int kind = 0; kind <= 15; kind++) {
        int reps = q <= 4 ? 6 : (q <= 12 ? 3 : 2);
        for (int rep = 0; rep < reps; rep++) pinv_case(q, kind);
    }
    // the diagonal route at orders where the SVD is not ported
    static const int QS[] = {26, 30, 41, 64};
    static const int KS[] = {4, 5, 6, 9, 10};
    for (int q : QS) for (int kind : KS) pinv_case(q, kind);
    return 0;
}
