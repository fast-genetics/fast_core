// SPDX-License-Identifier: GPL-3.0-or-later
// Part of fast_core (https://github.com/fast-genetics/fast_core). See LICENSE.
//
// For a key generator that runs inside the pinned GEMMA binary (see inject.sh): the
// declarations of what the binary holds, a seeded input generator, and hexadecimal output.
// A generator is free-standing C: it defines `void entry(void)`, includes this file, and
// calls only what the binary has (its static glibc 2.31, GSL 2.6, OpenBLAS 0.3.9). It must
// not call memcpy, memset, strlen and the like (in a static glibc they are resolved at
// start-up, and their symbols are the resolvers): the ones below are used instead.
#ifndef INJ_H
#define INJ_H
#ifdef INJ_PLAIN
// The same generator as an ordinary program linked to a shared OpenBLAS (another version of
// the library: validation/openblas/make_key_v0334_lapack.sh), with the C library's own headers.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef unsigned long long u64;
typedef unsigned int u32;
#define fopen64 fopen
extern char *openblas_get_corename(void);
extern int openblas_get_num_threads(void);
void entry(void);
int main(void) { entry(); return 0; }
#else
typedef unsigned long long u64;
typedef unsigned int u32;
typedef unsigned long size_t;
typedef struct FILE FILE;
extern FILE *fopen64(const char *, const char *);
extern int fprintf(FILE *, const char *, ...);
extern int fclose(FILE *);
extern int fflush(FILE *);
extern void *malloc(size_t);
extern void free(void *);
extern char *getenv(const char *);
extern char *openblas_get_corename(void);
extern int openblas_get_num_threads(void);

void *memcpy(void *d, const void *s, size_t n) { char *a = d; const char *b = s; while (n--) *a++ = *b++; return d; }
void *memset(void *d, int c, size_t n) { char *a = d; while (n--) *a++ = (char)c; return d; }
#endif
static int streq(const char *a, const char *b) { while (*a && *a == *b) { a++; b++; } return *a == *b; }

static FILE *OUT;
static int hash_long = 0;
// The key file is $INJ_OUT; $INJ_ARG is the generator's argument (which routine).
static const char *inj_open(void) {
    OUT = fopen64(getenv("INJ_OUT"), "w");
    const char *a = getenv("INJ_ARG");
    static char arg[64];
    int n = 0;
    if (a) while (a[n] && n < 63) { arg[n] = a[n]; n++; }
    arg[n] = 0;
    if (n > 2 && arg[n - 2] == ':' && arg[n - 1] == 'h') { hash_long = 1; arg[n - 2] = 0; }
    return arg;
}
static void inj_close(void) { fclose(OUT); }

// splitmix64, and the doubles of validation/openblas/gen_v0334.c
static u64 st;
static u64 next(void) {
    u64 z = (st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}
static double bits_d(u64 b) { union { u64 u; double d; } v; v.u = b; return v.d; }
static u64 d_bits(double d) { union { u64 u; double d; } v; v.d = d; return v.u; }
// a double with a random sign, 52 random bits and a binary exponent from -8 to 8
static double rd(void) {
    u64 u = next();
    u64 e = 1023 + ((u >> 52) & 0x7ff) % 17 - 8;
    return bits_d((u & 0x800FFFFFFFFFFFFFULL) | (e << 52));
}
// uniform in [0, 1) with 53 bits
static double ru(void) { return (double)(next() >> 11) * (1.0 / 9007199254740992.0); }
static double *dv(long n) { double *p = malloc((n > 0 ? n : 1) * 8); for (long i = 0; i < n; i++) p[i] = rd(); return p; }
// FNV-1a over the words of an output, for keys too long to commit (written as h:<hash>)
static u64 fnv_h = 0xcbf29ce484222325ULL;
static void fnv_reset(void) { fnv_h = 0xcbf29ce484222325ULL; }
static void fnv_d(const double *x, long n) { for (long i = 0; i < n; i++) { u64 b = d_bits(x[i]); for (int k = 0; k < 8; k++) { fnv_h ^= (b >> (8 * k)) & 0xff; fnv_h *= 0x100000001b3ULL; } } }
// An output: every word, or, when the generator's argument ends in ":h" and the output is
// longer than 48 words, its hash.
static void pd(const double *x, long n) {
    if (hash_long && n > 48) { fnv_reset(); fnv_d(x, n); fprintf(OUT, " h:%016llx", fnv_h); return; }
    for (long i = 0; i < n; i++) fprintf(OUT, " %016llx", d_bits(x[i]));
}
static u64 seed_no = 0;
static u64 fresh(void) { st = 0x1234567ULL + 7919ULL * (++seed_no); return seed_no; }
#endif
