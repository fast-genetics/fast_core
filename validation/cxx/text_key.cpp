// The answer key of fast_cxx: numbers as text and text as numbers, as a C++ program built with
// g++ 13 against libstdc++ and glibc 2.39 gives them, and as fmt 7.0.3 (bundled in spdlog 1.8.1)
// writes them. Built with PWCoCo 1.1.1's flags (-std=c++17 -fopenmp, no -O) against its bundled
// spdlog, in the image of PWCoCo 1.1.1 (make_key.sh). Two files, both on standard output, told
// apart by the first field:
//
//   num  <bits>  <ostream <<>  <ostream << at precision 17>  <fmt {}>  <fmt {:.2f}>  <fmt {:.2e}>
//   int  <kind>  <decimal value>  <fmt {}>
//   str  <text>  then one field per conversion of that text:
//        strtod  "<bits> <characters consumed> <errno is ERANGE: 1/0>"
//        stod    "<bits>" | "invalid_argument" | "out_of_range"
//        stoi    "<value>" | "invalid_argument" | "out_of_range"
//        atof    "<bits>"
//        atoi    "<value>"
//        >> double, >> int, >> unsigned short:  "<value> <state> <characters consumed>"
//        >> string:                            "<text> <state> <characters consumed>"
//        (text: t:<text> if every byte is printable ASCII and not a blank, else h:<bytes in hexadecimal>;
//        each from a fresh istringstream of the text, the variable holding 777 before; state: g = good,
//        else the letters e, f, b for eofbit, failbit, badbit)
//   seq  <text>  <pattern>  then per extraction "<value> <state>" ; pattern bim = string string
//        double int string string, fam = string string string string ushort ushort, repeated
//        while the stream is good, as PWCoCo reads its .bim and .fam files
#include <spdlog/fmt/fmt.h>
#include <cerrno>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static std::mt19937_64 gen(20261214);
static std::uniform_real_distribution<double> uni(0, 1);
static uint64_t bits(double x) { uint64_t b; std::memcpy(&b, &x, 8); return b; }
static double from_bits(uint64_t b) { double x; std::memcpy(&x, &b, 8); return x; }
static std::string hx(double x) { char s[20]; std::snprintf(s, sizeof s, "%016llx", (unsigned long long)bits(x)); return s; }
// text as "t:<text>" when every byte is printable ASCII other than a blank, else "h:<bytes in hexadecimal>"
static std::string bytes(const std::string& s) {
  bool plain = true;
  for (unsigned char c : s) if (c <= 0x20 || c >= 0x7f) plain = false;
  if (plain) return "t:" + s;
  std::string o = "h:"; char b[4];
  for (unsigned char c : s) { std::snprintf(b, sizeof b, "%02x", c); o += b; }
  return o;
}

static void num(double x) {
  std::ostringstream a, b;
  a << x;
  b.precision(17); b << x;
  std::printf("num\t%s\t%s\t%s\t%s\t%s\t%s\n", hx(x).c_str(), a.str().c_str(), b.str().c_str(),
              fmt::format("{}", x).c_str(), fmt::format("{:.2f}", x).c_str(), fmt::format("{:.2e}", x).c_str());
}

static std::string state(const std::istream& s) {
  if (s.good()) return "g";
  std::string r;
  if (s.eof()) r += 'e';
  if (s.fail() && !s.bad()) r += 'f';
  if (s.bad()) r += 'b';
  return r;
}
static long consumed(std::istringstream& s) { return (long)s.rdbuf()->pubseekoff(0, std::ios_base::cur, std::ios_base::in); }

static void str(const std::string& t) {
  std::printf("str\t%s", bytes(t).c_str());
  { errno = 0; char* end; double v = std::strtod(t.c_str(), &end); int e = errno == ERANGE;
    std::printf("\t%s %ld %d", hx(v).c_str(), (long)(end - t.c_str()), e); }
  try { double v = std::stod(t); std::printf("\t%s", hx(v).c_str()); }
  catch (const std::invalid_argument&) { std::printf("\tinvalid_argument"); }
  catch (const std::out_of_range&) { std::printf("\tout_of_range"); }
  try { int v = std::stoi(t); std::printf("\t%d", v); }
  catch (const std::invalid_argument&) { std::printf("\tinvalid_argument"); }
  catch (const std::out_of_range&) { std::printf("\tout_of_range"); }
  std::printf("\t%s\t%d", hx(std::atof(t.c_str())).c_str(), std::atoi(t.c_str()));
  { std::istringstream s(t); double v = 777; s >> v; std::printf("\t%s %s %ld", hx(v).c_str(), state(s).c_str(), consumed(s)); }
  { std::istringstream s(t); int v = 777; s >> v; std::printf("\t%d %s %ld", v, state(s).c_str(), consumed(s)); }
  { std::istringstream s(t); unsigned short v = 777; s >> v; std::printf("\t%u %s %ld", (unsigned)v, state(s).c_str(), consumed(s)); }
  { std::istringstream s(t); std::string v; s >> v; std::printf("\t%s %s %ld", bytes(v).c_str(), state(s).c_str(), consumed(s)); }
  std::printf("\n");
}

static void seq(const std::string& t, bool bim) {
  std::printf("seq\t%s\t%s", bytes(t).c_str(), bim ? "bim" : "fam");
  std::istringstream s(t);
  std::string a = "x", b = "x", c = "x", d = "x"; double g = 777; int bp = 777; unsigned short u1 = 777, u2 = 777;
  for (int round = 0; round < 6 && s.good(); round++) {
    if (bim) {
      s >> a; std::printf("\t%s %s", bytes(a).c_str(), state(s).c_str());
      s >> b; std::printf("\t%s %s", bytes(b).c_str(), state(s).c_str());
      s >> g; std::printf("\t%s %s", hx(g).c_str(), state(s).c_str());
      s >> bp; std::printf("\t%d %s", bp, state(s).c_str());
      s >> c; std::printf("\t%s %s", bytes(c).c_str(), state(s).c_str());
      s >> d; std::printf("\t%s %s", bytes(d).c_str(), state(s).c_str());
    } else {
      s >> a; std::printf("\t%s %s", bytes(a).c_str(), state(s).c_str());
      s >> b; std::printf("\t%s %s", bytes(b).c_str(), state(s).c_str());
      s >> c; std::printf("\t%s %s", bytes(c).c_str(), state(s).c_str());
      s >> d; std::printf("\t%s %s", bytes(d).c_str(), state(s).c_str());
      s >> u1; std::printf("\t%u %s", (unsigned)u1, state(s).c_str());
      s >> u2; std::printf("\t%u %s", (unsigned)u2, state(s).c_str());
    }
  }
  std::printf("\n");
}

static std::string fmtc(const char* f, double x) { char b[2000]; std::snprintf(b, sizeof b, f, x); return b; }
static std::string fmtl(const char* f, int p, long double x) { char b[2000]; std::snprintf(b, sizeof b, f, p, x); return b; }

int main() {
  // ---- numbers to text
  std::vector<double> xs;
  const double sp[] = {0.0, -0.0, INFINITY, -INFINITY, NAN, -NAN, DBL_MAX, -DBL_MAX, DBL_MIN, DBL_TRUE_MIN, -DBL_TRUE_MIN,
                       1.0, -1.0, 0.1, 0.5, 1.5, 2.5, 0.125, 0.375, 0.625, 0.875, 1.125, 2.675, 1.005, 0.015, 0.025,
                       1e15, 1e16, 1e17, 9007199254740992.0, 9007199254740993.0, 123456789012345680.0, 1e21, 1e22, 1e23,
                       1e-4, 1e-5, 0.0001234, 0.00001234, 999999.5, 9999995.0, 1234565.0, 1234575.0, 100000.0, 1000000.0,
                       5e-324, 1e-320, 2.2250738585072009e-308, 1.7976931348623157e308, 4.35, 0.3, 2.0 / 3.0, 1e100, 1e-100,
                       0.05, 0.95, 5e-8, 1e-3, 30.0, 0.9, 0.99, 1e6, 1.0 / 3.0, 3.14159, 1e-7, 1e-6, 0.000999, 5.0};
  for (double x : sp) xs.push_back(x);
  for (int e = -330; e <= 310; e++) { double p = std::pow(10.0, e); if (p == 0 || std::isinf(p)) continue;
    xs.push_back(p); xs.push_back(std::nextafter(p, 0.0)); xs.push_back(std::nextafter(p, INFINITY)); }
  for (int e = -1074; e <= 1023; e += 7) xs.push_back(std::ldexp(1.0, e));
  for (int i = 0; i < 3000; i++) { double x; do x = from_bits(gen()); while (std::isnan(x) && uni(gen) < 0.9); xs.push_back(x); }
  for (int i = 0; i < 1500; i++) xs.push_back((double)(gen() % 2000001) / 1000000.0 - 1.0);
  for (int i = 0; i < 1500; i++) xs.push_back(((double)(gen() % 1000000) + 0.5) * std::pow(10.0, (int)(gen() % 24) - 12));
  for (int i = 0; i < 1000; i++) xs.push_back((double)(gen() % 100000) / 8.0 * ((gen() & 1) ? 1 : -1));                // ties at 2 decimals
  for (int i = 0; i < 1000; i++) xs.push_back(std::ldexp((double)(gen() % 2001) + 0.5, (int)(gen() % 40) - 20));       // ties of %.2e and %g
  for (int i = 0; i < 1000; i++) xs.push_back((double)(gen() % 10000000) * ((gen() & 1) ? 1 : -1));                    // integers of 7 digits
  for (int i = 0; i < 1000; i++) xs.push_back(std::ldexp(uni(gen), -1022 - (int)(gen() % 52)));                        // subnormal
  for (int i = 0; i < 800; i++) { double p = std::exp(-uni(gen) * 700); xs.push_back(p); }                               // p-values
  for (double x : xs) num(x);
  // integers as fmt writes them
  const long long is[] = {0, 1, -1, 7, 10, 42, 99, 100, 1000, 65535, 2147483647LL, -2147483647LL - 1, 4294967295LL};
  for (long long v : is) std::printf("int\tll\t%lld\t%s\n", v, fmt::format("{}", v).c_str());
  for (int i = 0; i < 200; i++) { int v = (int)gen(); std::printf("int\ti\t%d\t%s\n", v, fmt::format("{}", v).c_str()); }
  for (int i = 0; i < 200; i++) { size_t v = (size_t)(gen() >> (gen() % 64)); std::printf("int\tz\t%zu\t%s\n", v, fmt::format("{}", v).c_str()); }
  for (int i = 0; i < 100; i++) { unsigned v = (unsigned)gen(); std::printf("int\tu\t%u\t%s\n", v, fmt::format("{}", v).c_str()); }
  { size_t v = std::numeric_limits<size_t>::max(); std::printf("int\tz\t%zu\t%s\n", v, fmt::format("{}", v).c_str()); }

  // ---- text to numbers
  std::vector<std::string> ts = {
    "", " ", "\t", ".", "-", "+", "e5", ".e1", "-.", "+.5", "-.5", "5.", "5.e3", "1e", "1e+", "1e-", "1E5", "1e+05", "1.5abc",
    "1.2.3", "--1", "+-1", "-+1", "1,5", "1_000", "0x", "0X", "0x1p3", "0x.8", "0x1.8p1", "0X1P-1074", "0x1p-1075", "0x1p-1076",
    "0x1.0000000000000801p0", "0x1.00000000000008p0", "0x1.00000000000018p0", "0x1.fffffffffffff8p1023", "0x1p1024", "0x10",
    "0x1g", "0xp1", "0x.p1", "0x1p", "0x1p+", "inf", "INF", "Inf", "-inf", "infinity", "INFINITY", "infinit", "infx", "+inf",
    "nan", "NaN", "-nan", "NAN(123)", "nan(0x10)", "nan(abc_9)", "nan(", "nan()", "nan(1 2)", "nanx", "na", "NA", "n",
    "1e309", "-1e309", "1.8e308", "1.7976931348623157e308", "1.7976931348623158e308", "1.79769313486231580793e308",
    "1.7976931348623159e308", "1e-400", "-1e-400", "1e-320", "4.9406564584124654e-324", "2.4703282292062327e-324",
    "2.4703282292062328e-324", "2.2250738585072011e-308", "2.2250738585072012e-308", "2.2250738585072014e-308",
    "2.225073858507201e-308", "2.2250738585072013e-308", "0e5000", "0e-5000", "1e5000", "1e-5000", "1e2147483648",
    "00012", "-00012", "0000.000", "0.000000000000000000000000000000000000000000001", "  12abc", "\n7", "\v8", "\f9", "\r10",
    "12 13", "2147483647", "2147483648", "-2147483648", "-2147483649", "9223372036854775807", "9223372036854775808",
    "99999999999999999999", "65535", "65536", "-9", "-65535", "-65536", "+7", "0", "-0", "+0", "-0.0", "0.0", "1", "22",
    "0.1", "3.14", "1e-5", "5E-8", "123456789012345678901234567890", "0.30000000000000004", "1.0000000000000002",
    "9007199254740993", "9007199254740993.0000000001", "rs123", "A", "T", "1.5e", "1.5e+", ".5e-3x", "1..5", "1e1.5",
    "\xd9\xa1", "1\xc2\xa0", "chr1", "23", "X", "MT", "0.5\t0.6", "1e0001", "-1e-0001", "1e00000000000000000000000001",
  };
  // decimal forms of random doubles, of midpoints between neighbours and their neighbourhood
  for (int i = 0; i < 1500; i++) {
    double x = from_bits(gen()); if (!std::isfinite(x)) continue;
    const char* f[] = {"%.17g", "%.16g", "%.15g", "%.6g", "%.3e", "%.25e", "%a", "%.0f", "%g"};
    ts.push_back(fmtc(f[i % 9], x));
  }
  for (int i = 0; i < 200; i++) {
    double x = i % 3 ? std::ldexp(1 + uni(gen), (int)(gen() % 2000) - 1000) : std::ldexp(uni(gen), -1022 - (int)(gen() % 3));
    long double mid = ((long double)x + (long double)std::nextafter(x, INFINITY)) / 2;   // exact in long double
    std::string m = fmtl("%.*Le", 800, mid);
    size_t e = m.find('e'); std::string mant = m.substr(0, e), ex = m.substr(e);
    while (mant.size() > 3 && mant.back() == '0') mant.pop_back();
    ts.push_back(mant + ex);                                        // the exact midpoint: ties to even
    ts.push_back(mant + "1" + ex);                                  // just above it
    std::string lo = mant; ts.push_back(lo.substr(0, std::min<size_t>(lo.size(), 40)) + ex);   // cut: below it
  }
  for (int i = 0; i < 300; i++) ts.push_back(fmtc("%.17g", std::ldexp(uni(gen), -1022 - (int)(gen() % 60))));     // subnormal
  for (int i = 0; i < 200; i++) { std::string s = fmtc("%.9g", (double)(gen() % 100000) / 1000.0); const char* junk[] = {"x", " 5", "e", "e-", ".", "abc", "\t", ",3"}; ts.push_back(s + junk[i % 8]); }
  for (int i = 0; i < 200; i++) ts.push_back(std::to_string((long long)(gen() >> (gen() % 64)) * ((gen() & 1) ? 1 : -1)));
  for (const auto& t : ts) str(t);

  // ---- lines of .bim and .fam files
  const char* bims[] = {"1\trs1\t0\t12345\tA\tG\n1\trs2\t0.5\t12346\tC\tT\n", "1 rs1 0 12345 A G", "1\trs1\t0\t12345\tA\tG",
                        "1 rs1 x 1 A G\n2 rs2 0 2 C T\n", "1 rs1 1e 5 A G\n", "1 rs1 0 99999999999 A G\n", "1 rs1 0 -5 A G\n",
                        "1 rs1 0 5.5 A G\n", "1 rs1 0 5", "", "\n\n", "1 rs1 0 12 A G\n\n", "X rs1 0 7 A G\n1 rs2 0 8 C T\n"};
  for (const char* b : bims) seq(b, true);
  const char* fams[] = {"f1 i1 0 0 1 -9\nf2 i2 0 0 2 1\n", "f1 i1 0 0 1 2", "f1 i1 0 0 0 -9", "f1 i1 0 0 x 1\n", "f1 i1 0 0 1 70000\n",
                        "f1 i1 0 0 -70000 1\n", "f1 i1 0 0 1 1.5\n", "f1 i1 0 0 1 -1\n", "", "f1 i1 0 0 1 2\n\n"};
  for (const char* f : fams) seq(f, false);
  return 0;
}
