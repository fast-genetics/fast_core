/* Does PWCoCo 1.1.1's copy of DCDFLIB, built as PWCoCo builds it (no -O, -std=c++17 -fopenmp),
   give the bits of the key of crates/dcdflib (GCTA's copy, -O3)? Reads the key on standard input
   and prints the number of lines and of lines that differ, and every line that differs.
   pchisq() is PWCoCo's own (src/helper_funcs.cpp), copied unchanged. Run by
   validation/dcdflib/check_pwcoco.sh in the image of PWCoCo 1.1.1. */
#include "dcdflib.cpp"
#include <cinttypes>
#include <cstdio>
#include <cstring>

double pchisq(double x, double df)
{
	double p, q;
	int st = 0; // Error variable
	int w = 1; // Function variable
	double bnd = 1; // Boundary function

	if (x < 0)
		return -9;

	// NCP is set to 0
	cdfchi(&w, &p, &q, &x, &df, &st, &bnd);

	if (st != 0)
		return -9;

	return q;
}

int main() {
  unsigned long long a, b; long n = 0, bad = 0;
  while (std::scanf("%llx %llx", &a, &b) == 2) {
    double x, want; std::memcpy(&x, &a, 8); std::memcpy(&want, &b, 8);
    double got = pchisq(x, 1);
    uint64_t g; std::memcpy(&g, &got, 8);
    n++;
    if (g != b) { bad++; std::printf("differs\t%016llx\t%016llx\t%016" PRIx64 "\n", a, b, g); }
  }
  std::printf("lines\t%ld\tdiffer\t%ld\n", n, bad);
  return 0;
}
