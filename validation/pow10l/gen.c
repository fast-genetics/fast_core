/* The table of crates/rstats/src/pow10l.rs: powl(10, k) of glibc 2.39 on x86-64, k = -360..330,
   as the 64-bit significand and the exponent of its leading bit. On the pinned platform:
     cc -O0 -o gen gen.c -lm && ./gen        (each line: k, significand in hexadecimal, exponent) */
#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
int main(void) { for (int k = -360; k <= 330; k++) { long double v = powl(10.0L, (long double) k); uint64_t m; uint16_t se; memcpy(&m, &v, 8); memcpy(&se, (char *) &v + 8, 2); printf("%d\t%016llx\t%d\n", k, (unsigned long long) m, (int) (se & 0x7fff) - 16383); } return 0; }
