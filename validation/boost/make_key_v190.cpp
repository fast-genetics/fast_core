// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// The answer key of fast_boost::v190: Boost 1.90 as the R package BH 1.90 holds it, compiled
// as R compiles a package in the image of SAIGE 1.5.3 (container/original/saige_1.5.3.def),
// with Boost's default policy (errors are thrown). make_key_v190.sh compiles and runs it.
//
//   beta_pdf    boost::math::pdf(boost::math::beta_distribution<>(a, b), x): in long double,
//               through glibc 2.31's x87 functions, so the result is the processor's; the
//               file is named after the processor (crates/boost/tests/fixtures/beta_pdf_<processor>.tsv)
//   cauchy_cdf  boost::math::cdf(boost::math::cauchy_distribution<>(location, scale), x) and
//               cdf(complement(...)): in double (crates/boost/tests/fixtures/cauchy_cdf.tsv)
//
//   ./key beta [cases] > beta_pdf_<processor>.tsv;  ./key cauchy [cases] > cauchy_cdf.tsv
//
// A line is the function, its arguments as the bits of doubles in hexadecimal, and the result,
// or E and the message of the exception Boost throws.
#include <boost/math/distributions/beta.hpp>
#include <boost/math/distributions/cauchy.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

typedef unsigned long long u64;
static u64 st = 0xB0057190ULL;
static u64 next() {
    u64 z = (st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double unif() { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
static double lu(double lo, double hi) { return std::pow(10.0, lo + (hi - lo) * unif()); }
static u64 bits(double x) { u64 b; std::memcpy(&b, &x, 8); return b; }
static double from_bits(u64 b) { double x; std::memcpy(&x, &b, 8); return x; }

static void beta(double a, double b, double x) {
    std::printf("beta_pdf\t%016llx\t%016llx\t%016llx\t", bits(a), bits(b), bits(x));
    try {
        boost::math::beta_distribution<> d(a, b);
        double r = boost::math::pdf(d, x);
        std::printf("%016llx\n", bits(r));
    } catch (const std::exception &e) {
        std::printf("E\t%s\n", e.what());
    }
}

static void cauchy(double loc, double scale, double x, bool complement) {
    std::printf("%s\t%016llx\t%016llx\t%016llx\t", complement ? "cauchy_ccdf" : "cauchy_cdf", bits(loc), bits(scale), bits(x));
    try {
        boost::math::cauchy_distribution<> d(loc, scale);
        double r = complement ? boost::math::cdf(boost::math::complement(d, x)) : boost::math::cdf(d, x);
        std::printf("%016llx\n", bits(r));
    } catch (const std::exception &e) {
        std::printf("E\t%s\n", e.what());
    }
}

int main(int argc, char **argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: key beta|cauchy [cases]\n"); return 2; }
    long n = argc > 2 ? std::atol(argv[2]) : 1;
    const double inf = std::numeric_limits<double>::infinity(), nan = std::numeric_limits<double>::quiet_NaN();
    if (!std::strcmp(argv[1], "beta")) {
        // the shapes SAIGE takes (1, 25 by default), and others
        double shapes[][2] = {{1, 25}, {1, 1}, {0.5, 0.5}, {2, 30}, {1.5, 7.25}, {1, 30}, {0.5, 1}, {25, 1}, {3, 3}, {0.1, 0.1}, {100, 2}, {1, 0.75}};
        long ns[] = {240, 5000, 100000};
        for (auto &s : shapes) {
            for (long m : ns) {
                long k2 = 2 * m;
                for (long k = 1; k < k2; k++) {
                    // every count up to 60, then a sample: x = k / (2 m), as a frequency is
                    if (k <= 60 || (long)(next() % (u64)(k2 / (60 * n) + 1)) == 0) beta(s[0], s[1], (double)k / (double)k2);
                }
            }
            for (double x : {0.0, 1.0, -0.0, 0.5, 4.9406564584124654e-324, 1e-300, 1e-30, 1 - 1.1102230246251565e-16, 0.99999, 1e-5})
                beta(s[0], s[1], x);
        }
        // random shapes and arguments
        for (long i = 0; i < 1500 * n; i++) {
            double a = (next() % 5 == 0) ? (double)(next() % 8 + 1) / 2 : lu(-2, 2.5), b = (next() % 5 == 0) ? (double)(next() % 60 + 1) / 2 : lu(-2, 2.5);
            double x = (next() % 2) ? unif() : lu(-12, 0);
            beta(a, b, x);
        }
        for (long i = 0; i < 200 * n; i++) beta(lu(-3, 4), lu(-3, 4), unif());
        // the ends, and the errors
        for (double a : {1.0, 0.5, 2.0, 1e-300})
            for (double b : {1.0, 0.5, 2.0, 25.0}) { beta(a, b, 0.0); beta(a, b, 1.0); }
        for (double a : {0.0, -1.0, nan, inf, -inf, 1.0})
            for (double b : {0.0, -0.5, nan, inf, 25.0}) beta(a, b, 0.25);
        for (double x : {-0.0, -1e-300, 1.0000000000000002, nan, inf, -inf, 2.0, -0.5}) beta(1.0, 25.0, x);
        for (double x : {4.9406564584124654e-324, 1e-320, 1e-310}) { beta(0.01, 2.0, x); beta(0.001, 1.0, x); beta(0.5, 0.5, x); }
        beta(1e-300, 1.0, 0.5); beta(2.0, 1e-300, 0.5); beta(1e300, 1e300, 0.5); beta(1e15, 3.0, 1e-15);
        // two densities that the AMD processors measured give otherwise than correctly rounded x87
        // instructions would (found on a key made with 20 cases), so that the key holds them
        beta(from_bits(0x3ff8000000000000ULL), from_bits(0x401d000000000000ULL), from_bits(0x3fe20d1b71758e22ULL));
        beta(from_bits(0x40a0af259c0bbbe4ULL), from_bits(0x40bed51333f9b665ULL), from_bits(0x3fbe43d0588ba1d0ULL));
    } else {
        double locs[] = {0.0, 1.5, -2.0, 1e10, -1e-10};
        double scales[] = {1.0, 0.5, 3.0, 1e-8, 1e8};
        for (double l : locs)
            for (double s : scales)
                for (double x : {0.0, -0.0, 1.0, -1.0, 0.5, 1e-20, -1e-20, 1e20, -1e20, 1e300, -1e300, inf, -inf, 4.9406564584124654e-324, 2.0, -3.5}) {
                    cauchy(l, s, x, false); cauchy(l, s, x, true);
                }
        for (long i = 0; i < 1000 * n; i++) {
            double x = (next() % 2 ? 1.0 : -1.0) * lu(-8, 8);
            cauchy(0.0, 1.0, x, true); cauchy(0.0, 1.0, x, false);
            double l = (next() % 2 ? 1.0 : -1.0) * lu(-3, 3), s = lu(-3, 3);
            cauchy(l, s, x, next() % 2 == 0);
        }
        // the statistic of SAIGE's Cauchy combination: mostly large
        for (long i = 0; i < 300 * n; i++) cauchy(0.0, 1.0, lu(0, 16), true);
        for (double l : {nan, inf, -inf}) cauchy(l, 1.0, 0.5, true);
        for (double s : {0.0, -1.0, nan, inf}) cauchy(0.0, s, 0.5, false);
        cauchy(0.0, 1.0, nan, true); cauchy(0.0, 1.0, nan, false);
    }
    return 0;
}
