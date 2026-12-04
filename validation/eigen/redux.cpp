// The answer key of crates/eigen, part 1: reductions and the vector exp of Eigen 3.3.9, compiled
// as R compiles RcppEigen 0.3.3.9.4 (see make_key.sh). A line: kernel, operands as the 16
// hexadecimal digits of each double (blank-separated), then the result.
#include <Eigen/Dense>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
using namespace Eigen;
static std::mt19937_64 gen(20261204);
static double rnd(int kind) {
  std::normal_distribution<double> n(0, 1); std::uniform_real_distribution<double> u(0, 1);
  switch (kind) {
    case 0: return n(gen);
    case 1: return -800 * u(gen);                         // arguments of exp below the maximum
    case 2: return n(gen) * std::pow(10.0, std::floor(u(gen) * 40) - 20);
    case 3: { double v[] = {0.0, -0.0, 1.0, -1.0, INFINITY, -INFINITY, NAN, 709.437, -709.436139303, 709.5, 710, -710, -745.2, 1e-320, -1e-320, 0.5, 5e-324, 1e308, -1e308, 0.6931471805599453, -708.4, 708.4};
              return v[(size_t)(u(gen) * (sizeof v / sizeof *v))]; }
    case 4: return 0.01 + u(gen);                          // positive, for products
    default: return 700 * (u(gen) - 0.5) * 2.03;
  }
}
static void put(const char* name) { std::printf("%s\t", name); }
static void hex(double x) { uint64_t b; std::memcpy(&b, &x, 8); std::printf("%016llx", (unsigned long long)b); }
static void vec(const VectorXd& v) { for (Index i = 0; i < v.size(); i++) { if (i) std::printf(" "); hex(v(i)); } std::printf("\t"); }
int main() {
  for (int rep = 0; rep < 6; rep++) for (int n = 1; n <= 41; n += (n < 14 ? 1 : 3)) for (int kind = 0; kind < 6; kind++) {
    if (rep > 3 && kind != 3 && n > 9) continue;
    VectorXd a(n), b(n);
    for (int i = 0; i < n; i++) { a(i) = rnd(kind); b(i) = rnd(kind == 3 && rep % 2 ? 0 : kind); }
    if (kind == 3 && rep % 3 == 0) for (int i = 0; i < n; i++) if (a(i) != a(i) && i % 2) a(i) = rnd(0);   // fewer NaN
    put("sum"); vec(a); hex(a.sum()); std::printf("\n");
    put("prod"); vec(a); hex(a.prod()); std::printf("\n");
    put("max"); vec(a); hex(a.maxCoeff()); std::printf("\n");
    { Index at; double m = a.maxCoeff(&at); put("max_index"); vec(a); hex(m); std::printf(" %ld\n", (long)at); }
    put("dot"); vec(a); vec(b); hex(a.dot(b)); std::printf("\n");
    { ArrayXd e(n); e = a.array().exp(); put("exp"); vec(a); for (int i = 0; i < n; i++) { if (i) std::printf(" "); hex(e(i)); } std::printf("\n"); }
    put("exp_sum"); vec(a); hex(a.array().exp().sum()); std::printf("\n");
    { double c = a.maxCoeff(); ArrayXd e(n); e = (a - c * VectorXd::Ones(n)).array().exp(); double s = e.sum();   // as hyprcoloc normalises its scores
      put("scores"); vec(a); hex(c); std::printf(" "); hex(s); std::printf(" "); VectorXd q = e / s; for (int i = 0; i < n; i++) { std::printf(" "); hex(q(i)); } std::printf("\n");
      put("exp_shift_sum"); vec(a); hex((a - c * VectorXd::Ones(n)).array().exp().sum()); std::printf("\n"); }
    // the same reductions of a row of a column-major matrix, and of a diagonal: no packets
    { MatrixXd M(3, n), W(3, n); for (int i = 0; i < n; i++) { M(1, i) = a(i); W(1, i) = b(i); M(0, i) = M(2, i) = W(0, i) = W(2, i) = 7; }
      put("row_sum"); vec(a); hex(M.row(1).sum()); std::printf("\n");
      put("row_prod"); vec(a); hex(M.row(1).prod()); std::printf("\n");
      put("row_dot"); vec(a); vec(b); hex(M.row(1).dot(W.row(1))); std::printf("\n");
      put("row_sqnorm"); vec(a); hex(M.row(1).squaredNorm()); std::printf("\n");
      MatrixXd T(1, n); T.row(0) = a.transpose(); put("row1_prod"); vec(a); hex(T.row(0).prod()); std::printf("\n");
      MatrixXd D = a.asDiagonal(); put("diag_prod"); vec(a); hex(D.diagonal().prod()); std::printf("\n"); }
  }
  return 0;
}
