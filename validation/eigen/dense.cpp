// The answer key of crates/eigen, part 2: the dense kernels of Eigen 3.3.9 that the C++ of
// hyprcoloc uses for correlated traits, in the expression shapes it uses them in. Compiled as
// R compiles RcppEigen 0.3.3.9.4 (see make_key.sh). A line: kernel, size, operands, results;
// a matrix is written column by column, a double as the 16 hexadecimal digits of its bits.
#include <Eigen/Dense>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <cstdlib>
using namespace Eigen;
static std::mt19937_64 gen(20261205);
static std::normal_distribution<double> nrm(0, 1);
static std::uniform_real_distribution<double> uni(0, 1);
static void hex(double x) { uint64_t b; std::memcpy(&b, &x, 8); std::printf("%016llx", (unsigned long long)b); }
static void mat(const MatrixXd& m) { for (Index j = 0; j < m.cols(); j++) for (Index i = 0; i < m.rows(); i++) { if (i || j) std::printf(" "); hex(m(i, j)); } std::printf("\t"); }
static MatrixXd rnd(int r, int c, int kind) {
  MatrixXd m(r, c);
  for (int j = 0; j < c; j++) for (int i = 0; i < r; i++) {
    double v = nrm(gen);
    if (kind == 1 && uni(gen) < 0.3) v = (uni(gen) < 0.5 ? 0.0 : -0.0);        // zeros of both signs
    if (kind == 2) v *= std::pow(10.0, std::floor(uni(gen) * 12) - 6);
    m(i, j) = v;
  }
  return m;
}
// a correlation-like matrix: positive definite (kind 0), nearly singular (1), not positive definite (2), with NaN (3)
static MatrixXd spd(int n, int kind) {
  MatrixXd a = rnd(n, n + 2, 0);
  MatrixXd s = a * a.transpose();
  VectorXd d = s.diagonal().array().sqrt();
  for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) s(i, j) = s(i, j) / (d(i) * d(j));
  s = (0.5 * (s + s.transpose())).eval();
  for (int i = 0; i < n; i++) s(i, i) = 1.0;
  if (kind == 1 && n > 1) { s.col(n - 1) = s.col(0); s.row(n - 1) = s.row(0); s(n - 1, n - 1) = 1.0; s(0, n - 1) = s(n - 1, 0) = 1.0 - 1e-13 * uni(gen); }
  if (kind == 2 && n > 1) { int k = (int)(uni(gen) * (n - 1)) + 1; s(k, 0) = s(0, k) = 1.3; }
  if (kind == 3 && n > 1) { int k = (int)(uni(gen) * n); s(k, k) = NAN; }
  return s;
}
// the exponent of the Bayes factor of one variant, as regional1 and align1 of hyprcoloc compute it
static double bf(const MatrixXd& sigZ, const MatrixXd& Z, const MatrixXd& W, int row, MatrixXd& adjZ, MatrixXd& ZLo, MatrixXd& ZALo, MatrixXd& SIGINV) {
  int m = sigZ.rows();
  MatrixXd I = (VectorXd::Ones(m)).asDiagonal();
  MatrixXd Wdiag(m, m);
  Wdiag = W.row(row).asDiagonal();
  adjZ = Wdiag * sigZ * Wdiag;
  MatrixXd ZL(sigZ.llt().matrixL().solve(I));
  MatrixXd ZAL((sigZ + adjZ).llt().matrixL().solve(I));
  SIGINV = 0.5 * (ZAL.transpose() * ZAL) * adjZ * (ZL.transpose() * ZL);
  ZLo = ZL; ZALo = ZAL;
  return -log(ZL.diagonal().prod() / ZAL.diagonal().prod()) + ((Z.row(row)) * (SIGINV) * Z.row(row).transpose());
}
// Without arguments: sizes 1 to 40. With arguments: those sizes, once each (for sizes where
// Eigen's blocking by cache size comes into play; the lines are long).
int main(int argc, char** argv) {
  std::vector<int> sizes;
  if (argc > 1) for (int i = 1; i < argc; i++) sizes.push_back(std::atoi(argv[i])); else for (int n = 1; n <= 40; n++) sizes.push_back(n);
  for (int n : sizes) {
    int reps = argc > 1 ? 1 : (n <= 12 ? 6 : (n <= 33 ? 3 : 2));
    for (int rep = 0; rep < reps; rep++) {
      for (int kind = 0; kind < 4; kind++) {
        if (kind > 0 && rep > 1) continue;
        MatrixXd s = spd(n, kind);
        LLT<MatrixXd> llt(s);
        std::printf("llt\t%d\t", n); mat(s); mat(llt.matrixLLT()); std::printf("%d\n", llt.info() == Success ? 1 : 0);
        MatrixXd I = (VectorXd::Ones(n)).asDiagonal();
        MatrixXd X(s.llt().matrixL().solve(I));
        std::printf("solve\t%d\t", n); mat(llt.matrixLLT()); mat(X); std::printf("\n");
      }
      for (int kind = 0; kind < 3; kind++) {
        MatrixXd a = rnd(n, n, kind), b = rnd(n, n, kind == 1 ? 1 : 0);
        MatrixXd c = a * b;
        std::printf("mm\t%d\t", n); mat(a); mat(b); mat(c); std::printf("\n");
        MatrixXd d = a * b * a;
        std::printf("mmm\t%d\t", n); mat(a); mat(b); mat(d); std::printf("\n");
        MatrixXd t = a.transpose() * a;
        std::printf("tmm\t%d\t", n); mat(a); mat(t); std::printf("\n");
        MatrixXd h = 0.5 * (a.transpose() * a) * b;
        std::printf("htmm\t%d\t", n); mat(a); mat(b); mat(h); std::printf("\n");
        MatrixXd g = 0.5 * (a.transpose() * a) * b * (b.transpose() * b);
        std::printf("chain\t%d\t", n); mat(a); mat(b); mat(g); std::printf("\n");
        // a row of a matrix with more rows, times a matrix, times the row: a number
        int rows = 3 + (rep % 3), row = rep % rows;
        MatrixXd Z = rnd(rows, n, kind);
        double q = (Z.row(row)) * (c) * Z.row(row).transpose();
        std::printf("rowquad\t%d\t", n); mat(Z.row(row)); mat(c); hex(q); std::printf("\n");
      }
      for (int kind = 0; kind < 4; kind++) {
        if (kind > 1 && rep > 1) continue;
        MatrixXd s = spd(n, kind == 1 ? 0 : kind);
        int rows = 2 + (rep % 4), row = rep % rows;
        MatrixXd Z = rnd(rows, n, 0) * (kind == 1 ? 30.0 : 3.0);
        MatrixXd W = rnd(rows, n, 0).cwiseAbs() * 2.0;
        if (kind == 1) for (int j = 0; j < n; j += 2) W(row, j) = 0.0;       // traits left out: their W is zero
        MatrixXd adjZ, ZL, ZAL, SIGINV;
        double v = bf(s, Z, W, row, adjZ, ZL, ZAL, SIGINV);
        std::printf("bf\t%d\t", n); mat(s); mat(Z.row(row)); mat(W.row(row)); mat(adjZ); mat(ZL); mat(ZAL); mat(SIGINV); hex(v); std::printf("\n");
      }
    }
  }
  return 0;
}
