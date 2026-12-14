// The answer key of fast_eigen::v340 and fast_eigen::v3390: the Eigen operations that GCTA-COJO
// (Eigen 3.4.0) and PWCoCo 1.1.1 (its bundled Eigen 3.3.90) compute, in the expression shapes
// they use. make_key_v340_v3390.sh compiles this file twice: against Eigen 3.4.0 with GCTA's
// release flags (-O3 -DNDEBUG) and against PWCoCo's Eigen 3.3.90 with PWCoCo's flags
// (-std=c++17 -fopenmp, no -O, assertions on). Neither uses -march: SSE2, no fused multiply-add.
//
// A line: kind, then tab-separated fields; a double is the 16 hexadecimal digits of its bits,
// the numbers of a vector are separated by blanks. Kinds:
//   sum, sqnorm, min, max        a                     a.sum(), a.squaredNorm(), a.minCoeff(), a.maxCoeff()
//   dot                          a b                   a.dot(b)
//   cwdot                        a b c                 a.cwiseProduct(b).dot(c)
//   collin                       d s                   (1 - Constant(n, 1).array() / (d.array() * S.diagonal().array())).maxCoeff(),
//                                                      S sparse with the diagonal s (an entry +0 is not stored)
//   msx                          f                     2.0 * f.array() * (1.0 - f.array())
//   pdot, psq                    n codes lut_a [codes_b lut_b]   x.dot(y) / x.squaredNorm() of x(k) = lut_a[code k]
//                                (codes: 2 bits per sample, four to a byte, low bits first, as hexadecimal bytes)
//   ldlt                         see ldlt() below
#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
using namespace Eigen;
typedef SparseMatrix<double, ColMajor, long long> SpMat;   // PWCoCo's and GCTA's eigenSparseMat

static std::mt19937_64 gen(20261214);
static std::normal_distribution<double> nrm(0, 1);
static std::uniform_real_distribution<double> uni(0, 1);

static uint64_t bits(double x) { uint64_t b; std::memcpy(&b, &x, 8); return b; }
static double from_bits(uint64_t b) { double x; std::memcpy(&x, &b, 8); return x; }
static void hex(double x) { std::printf("%016llx", (unsigned long long)bits(x)); }
static void vec(const VectorXd& v) { for (Index i = 0; i < v.size(); i++) { if (i) std::printf(" "); hex(v(i)); } }
static void tab() { std::printf("\t"); }
static void ints(const std::vector<long long>& v) { for (size_t i = 0; i < v.size(); i++) std::printf(i ? " %lld" : "%lld", v[i]); }

static double special() {
  static const double v[] = {0.0, -0.0, 1.0, -1.0, INFINITY, -INFINITY, NAN, -NAN, 1e-320, -1e-320, 5e-324,
                             1e308, -1e308, 0.5, 2.0, 3.0, -2.5, 1e-300, 7.0};
  return v[(size_t)(uni(gen) * (sizeof v / sizeof *v))];
}
// a value of one of several kinds
static double rnd(int kind) {
  switch (kind) {
    case 0: return nrm(gen);
    case 1: return special();
    case 2: return nrm(gen) * std::pow(10.0, std::floor(uni(gen) * 40) - 20);
    case 3: { double v = std::floor(uni(gen) * 5) - 2; return v == 0 && uni(gen) < 0.5 ? -0.0 : v; }   // ties and signed zeros
    case 4: return uni(gen) < 0.15 ? (uni(gen) < 0.5 ? NAN : -NAN) : nrm(gen);                        // some NaN of both signs
    case 5: { double s[] = {0.0, -0.0, 1.0, -1.0}; return s[(int)(uni(gen) * 4)]; }
    case 6: { uint64_t b = gen(); return from_bits(b); }                                              // any bits
    default: return 1e-3 + uni(gen);
  }
}
static VectorXd rvec(int n, int kind) { VectorXd v(n); for (int i = 0; i < n; i++) v(i) = rnd(kind); return v; }

static void dense(int n, int kind) {
  VectorXd a = rvec(n, kind), b = rvec(n, kind == 6 ? 0 : kind), c = rvec(n, kind == 1 ? 0 : kind);
  std::printf("sum\t"); vec(a); tab(); hex(a.sum()); std::printf("\n");
  std::printf("sqnorm\t"); vec(a); tab(); hex(a.squaredNorm()); std::printf("\n");
  std::printf("min\t"); vec(a); tab(); hex(a.minCoeff()); std::printf("\n");
  std::printf("max\t"); vec(a); tab(); hex(a.maxCoeff()); std::printf("\n");
  std::printf("dot\t"); vec(a); tab(); vec(b); tab(); hex(a.dot(b)); std::printf("\n");
  std::printf("cwdot\t"); vec(a); tab(); vec(b); tab(); vec(c); tab(); hex(a.cwiseProduct(b).dot(c)); std::printf("\n");
  {
    SpMat S(n, n);
    for (int i = 0; i < n; i++) if (bits(b(i)) != 0) S.insert(i, i) = b(i);
    S.makeCompressed();
    double r = (1 - VectorXd::Constant(n, 1).array() / (a.array() * S.diagonal().array())).maxCoeff();
    std::printf("collin\t"); vec(a); tab(); vec(b); tab(); hex(r); std::printf("\n");
  }
  if (kind == 7) {
    VectorXd f = a; VectorXd m(n);
    m = 2.0 * f.array() * (1.0 - f.array());
    std::printf("msx\t"); vec(f); tab(); vec(m); std::printf("\n");
  }
}

// x(k) = lut[code k] for packed 2-bit codes
static VectorXd unpack(const std::vector<unsigned char>& codes, const double* lut, int n) {
  VectorXd x(n);
  for (int k = 0; k < n; k++) x(k) = lut[(codes[k >> 2] >> ((k & 3) * 2)) & 3];
  return x;
}
static void bytes(const std::vector<unsigned char>& c) { for (size_t i = 0; i < c.size(); i++) std::printf("%02x", c[i]); }
static void packed(int n) {
  int nb = (n + 3) / 4;
  std::vector<unsigned char> a(nb), b(nb);
  for (int i = 0; i < nb; i++) { a[i] = (unsigned char)gen(); b[i] = (unsigned char)gen(); }
  if (n % 4) { unsigned char m = (unsigned char)((1u << (2 * (n % 4))) - 1); a[nb - 1] &= m; b[nb - 1] &= m; }
  // centred genotypes as PWCoCo and GCTA make them: (count) - mu, "missing" = mu - mu
  double mua = std::floor(uni(gen) * 2000) / 1000.0 + 1e-7, mub = uni(gen) * 2;
  double la[4] = {(0.0 + 0.0) - mua, mua - mua, (0.0 + 1.0) - mua, (1.0 + 1.0) - mua};
  double lb[4] = {2.0 - (0.0 + 0.0) - mub, mub - mub, 2.0 - (0.0 + 1.0) - mub, 2.0 - (1.0 + 1.0) - mub};
  if (uni(gen) < 0.2) for (int i = 0; i < 4; i++) la[i] = rnd(2);
  VectorXd x = unpack(a, la, n), y = unpack(b, lb, n);
  std::printf("psq\t%d\t", n); bytes(a); tab(); for (int i = 0; i < 4; i++) { if (i) std::printf(" "); hex(la[i]); } tab(); hex(x.squaredNorm()); std::printf("\n");
  std::printf("pdot\t%d\t", n); bytes(a); tab(); for (int i = 0; i < 4; i++) { if (i) std::printf(" "); hex(la[i]); } tab();
  bytes(b); tab(); for (int i = 0; i < 4; i++) { if (i) std::printf(" "); hex(lb[i]); } tab(); hex(x.dot(y)); std::printf("\n");
}

// FNV-1a over 64-bit words, little endian
static uint64_t fnv(uint64_t h, uint64_t w) { for (int i = 0; i < 8; i++) { h ^= (w >> (8 * i)) & 0xff; h *= 0x100000001b3ULL; } return h; }

// A matrix given by its lower triangle (row >= col), columns in order, rows ascending in a column.
struct LowerTri { int n; std::vector<long long> colptr, row; std::vector<double> val; };
static SpMat to_sparse(const LowerTri& m) {
  SpMat B(m.n, m.n);
  for (int j = 0; j < m.n; j++) { B.startVec(j); for (long long p = m.colptr[j]; p < m.colptr[j + 1]; p++) B.insertBack(m.row[p], j) = m.val[p]; }
  B.finalize();
  return B;
}

// One matrix: the factorisation as PWCoCo and GCTA use it, then what they do with the inverse.
//   ldlt n colptr rows vals | info P D | inverse diag(inverse) minD maxD collin | zrows zvals rowprod zdot | d b joint
// info 0 = Success, 1 = NumericalIssue. After a failed factorisation only D up to the zero pivot
// is defined, and the rest of the line is "-". The inverse is "colptr|rows|values" for n <= 12,
// else "h:" and the FNV-1a hash of (entries of column, then row and value bits of each entry) per column.
static void ldlt(const LowerTri& m) {
  int n = m.n;
  std::printf("ldlt\t%d\t", n); ints(m.colptr); tab(); ints(m.row); tab();
  for (size_t i = 0; i < m.val.size(); i++) { if (i) std::printf(" "); hex(m.val[i]); }
  SpMat B = to_sparse(m);
  SimplicialLDLT<SpMat> f(B);
  int info = f.info() == Success ? 0 : 1;
  std::printf("\t%d\t", info);
  for (int i = 0; i < n; i++) std::printf(i ? " %d" : "%d", (int)f.permutationP().indices()(i));
  tab();
  VectorXd D = f.vectorD();
  for (int i = 0; i < n; i++) { if (i) std::printf(" "); hex(D(i)); if (D(i) == 0) break; }
  if (info != 0) { std::printf("\t-\n"); return; }
  // as PWCoCo (conditional.cpp:326-328): B_i.setIdentity(); B_i = ldlt.solve(B_i).eval();
  SpMat Bi(n, n);
  Bi.setIdentity();
  Bi = f.solve(Bi).eval();
  tab();
  if (n <= 12) {
    std::vector<long long> cp(n + 1), rw; std::vector<double> vl;
    for (int j = 0; j < n; j++) { for (SpMat::InnerIterator it(Bi, j); it; ++it) { rw.push_back(it.index()); vl.push_back(it.value()); } cp[j + 1] = rw.size(); }
    ints(cp); std::printf("|"); ints(rw); std::printf("|");
    for (size_t i = 0; i < vl.size(); i++) { if (i) std::printf(" "); hex(vl[i]); }
  } else {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int j = 0; j < n; j++) {
      long long cnt = 0; for (SpMat::InnerIterator it(Bi, j); it; ++it) cnt++;
      h = fnv(h, (uint64_t)cnt);
      for (SpMat::InnerIterator it(Bi, j); it; ++it) { h = fnv(h, (uint64_t)it.index()); h = fnv(h, bits(it.value())); }
    }
    std::printf("h:%016llx", (unsigned long long)h);
  }
  VectorXd dg = Bi.diagonal();
  tab(); vec(dg);
  tab(); hex(f.vectorD().minCoeff()); std::printf(" "); hex(f.vectorD().maxCoeff());
  VectorXd diagB(n); for (int i = 0; i < n; i++) diagB(i) = B.coeff(i, i);
  tab(); hex((1 - VectorXd::Constant(n, 1).array() / (diagB.array() * Bi.diagonal().array())).maxCoeff());
  // Z: a sparse n x 3 matrix whose column 1 is used, as massoc_conditional uses Z.col(j)
  SpMat Z(n, 3);
  std::vector<long long> zr; std::vector<double> zv;
  int zkind = (int)(uni(gen) * 4);
  for (int j = 0; j < 3; j++) {
    Z.startVec(j);
    for (int i = 0; i < n; i++) {
      if (uni(gen) < 0.35) continue;
      double v = zkind == 3 && uni(gen) < 0.3 ? (uni(gen) < 0.5 ? 0.0 : -0.0) : nrm(gen) * 0.3;
      Z.insertBack(i, j) = v;
      if (j == 1) { zr.push_back(i); zv.push_back(v); }
    }
  }
  Z.finalize();
  VectorXd zb(n);
  zb = Z.col(1).transpose() * Bi;                       // conditional.cpp:554-555
  double zd = Z.col(1).dot(zb);                         // conditional.cpp:556
  tab(); ints(zr); tab(); for (size_t i = 0; i < zv.size(); i++) { if (i) std::printf(" "); hex(zv[i]); }
  tab(); vec(zb); tab(); hex(zd);
  // massoc_joint (conditional.cpp:718): B_N_i * D_N.asDiagonal() * b
  VectorXd d(n), b(n);
  for (int i = 0; i < n; i++) { d(i) = (0.05 + uni(gen)) * (1000 + 1e5 * uni(gen)); b(i) = nrm(gen) * 0.05; }
  VectorXd jb(n);
  jb = Bi * d.asDiagonal() * b;
  double cw = zb.cwiseProduct(d).dot(b);                // conditional.cpp:557
  tab(); vec(d); tab(); vec(b); tab(); vec(jb); tab(); hex(cw);
  std::printf("\n");
}

static LowerTri from_dense(const MatrixXd& a, int window, double keep) {
  LowerTri m; m.n = (int)a.rows(); m.colptr.push_back(0);
  for (int j = 0; j < m.n; j++) {
    for (int i = j; i < m.n; i++) {
      if (i > j && (i - j > window || uni(gen) > keep)) continue;
      m.row.push_back(i); m.val.push_back(a(i, j));
    }
    m.colptr.push_back((long long)m.row.size());
  }
  return m;
}

// The matrix B of COJO: x_i.dot(x_j) / N for centred genotypes of N people, variants in LD with
// their neighbour (each copied from the last with a fraction p of the codes redrawn).
static MatrixXd geno_B(int k, int N, double p, bool scale_like_BN) {
  std::vector<std::vector<int>> g(k, std::vector<int>(N));
  for (int s = 0; s < N; s++) g[0][s] = (int)(uni(gen) * 3);
  for (int j = 1; j < k; j++) for (int s = 0; s < N; s++) g[j][s] = uni(gen) < p ? (int)(uni(gen) * 3) : g[j - 1][s];
  std::vector<VectorXd> x(k, VectorXd(N));
  for (int j = 0; j < k; j++) {
    double mu = 0; for (int s = 0; s < N; s++) mu += g[j][s]; mu /= N;
    for (int s = 0; s < N; s++) x[j](s) = (double)g[j][s] - mu;
  }
  MatrixXd B(k, k);
  for (int i = 0; i < k; i++) for (int j = 0; j < k; j++) B(i, j) = x[i].dot(x[j]) / (double)N;
  if (scale_like_BN) {   // B_N: min(nD_i, nD_j) * sqrt(msx_i msx_j / (msx_b_i msx_b_j)) times B; diagonal msx * nD
    VectorXd nD(k), msx(k);
    for (int i = 0; i < k; i++) { nD(i) = 5000 + 1e5 * uni(gen); msx(i) = B(i, i) * (0.9 + 0.2 * uni(gen)); }
    MatrixXd C(k, k);
    for (int i = 0; i < k; i++) for (int j = 0; j < k; j++)
      C(i, j) = i == j ? msx(i) * nD(i) : B(i, j) * std::min(nD(i), nD(j)) * std::sqrt(msx(i) * msx(j) / (B(i, i) * B(j, j)));
    return C;
  }
  return B;
}

static MatrixXd random_spd(int n, int kind) {
  MatrixXd a(n, n + 3);
  for (int i = 0; i < n; i++) for (int j = 0; j < n + 3; j++) a(i, j) = nrm(gen);
  MatrixXd s = a * a.transpose() / (double)(n + 3);
  if (kind == 1) s.diagonal().array() += n;                     // well conditioned
  if (kind == 2) for (int i = 0; i < n; i++) s(i, i) -= 1.5;     // indefinite: negative pivots
  return s;
}

static LowerTri hand(int n, std::initializer_list<double> lower_by_cols) {
  LowerTri m; m.n = n; m.colptr.push_back(0);
  auto it = lower_by_cols.begin();
  for (int j = 0; j < n; j++) { for (int i = j; i < n; i++) { m.row.push_back(i); m.val.push_back(*it++); } m.colptr.push_back((long long)m.row.size()); }
  return m;
}

int main() {
  // dense reductions
  for (int rep = 0; rep < 4; rep++)
    for (int n = 1; n <= 41; n += (n < 14 ? 1 : 3))
      for (int kind = 0; kind <= 7; kind++) {
        if (rep > 1 && n > 9 && kind != 1 && kind != 3 && kind != 4 && kind != 5) continue;
        dense(n, kind);
      }
  for (int n : {64, 100, 257}) for (int kind : {0, 4}) dense(n, kind);
  // packed genotypes
  for (int rep = 0; rep < 3; rep++)
    for (int n : {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 31, 32, 33, 34, 35, 63, 64, 65, 633, 1000, 1001, 1002, 1003, 3202}) packed(n);
  // hand-made matrices: exact zero pivots, signed zeros, no diagonal entry, NaN, infinity, overflow
  ldlt(hand(1, {1.0}));
  ldlt(hand(1, {0.0}));
  ldlt(hand(1, {-0.0}));
  ldlt(hand(1, {-2.0}));
  ldlt(hand(1, {NAN}));
  ldlt(hand(1, {INFINITY}));
  ldlt(hand(2, {1.0, 1.0, 1.0}));
  ldlt(hand(2, {2.0, 1.0, 0.5}));
  ldlt(hand(2, {4.0, 0.0, 9.0}));
  ldlt(hand(2, {4.0, -0.0, 9.0}));
  ldlt(hand(2, {1.0, NAN, 1.0}));
  ldlt(hand(2, {1e-300, 1e-300, 1e300}));
  ldlt(hand(2, {1e300, 1e300, 1e300}));
  ldlt(hand(3, {1.0, 0.5, 0.5, 1.0, 1.0, 1.0}));
  ldlt(hand(3, {2.0, 1.0, 1.0, 2.0, 1.0, 2.0}));
  ldlt(hand(3, {1.0, 1.0, 0.0, 1.0, 0.0, 1.0}));
  ldlt(hand(3, {1.0, 0.0, 0.0, 0.0, 0.0, 1.0}));
  ldlt(hand(4, {1.0, 0.9, 0.9, 0.9, 1.0, 0.9, 0.9, 1.0, 0.9, 1.0}));
  ldlt(hand(4, {1.0, 0.2, -0.0, 0.1, 1.0, 0.0, -INFINITY, 1.0, 0.3, 1.0}));
  { LowerTri m; m.n = 3; m.colptr = {0, 1, 2, 3}; m.row = {1, 2, 2}; m.val = {0.5, 0.25, 1.0}; ldlt(m); }   // no entry at (0,0) or (1,1)
  { LowerTri m; m.n = 4; m.colptr = {0, 2, 3, 3, 4}; m.row = {0, 3, 1, 3}; m.val = {2.0, 0.5, 1.0, 3.0}; ldlt(m); }   // column 2 empty
  // random matrices of the sizes COJO meets (1 to ~60 selected variants)
  const int sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 15, 16, 17, 20, 25, 31, 32, 33, 40, 50, 60};
  for (int rep = 0; rep < 2; rep++)
    for (int n : sizes) {
      bool big = n > 25;
      if (rep == 1 && big) continue;
      int N = 50 + (int)(uni(gen) * 600);
      ldlt(from_dense(geno_B(n, N, 0.3, false), n, 1.0));          // dense, as within the LD window
      ldlt(from_dense(geno_B(n, N, 0.02, false), n, 1.0));         // strong LD, near collinear
      ldlt(from_dense(geno_B(n, N, 0.3, true), n, 1.0));           // B_N
      ldlt(from_dense(geno_B(n, N, 0.2, false), 3, 1.0));          // a window of 3 variants
      if (!big || rep == 0) {
        ldlt(from_dense(random_spd(n, 1), n, 0.6));                // sparse pattern
        ldlt(from_dense(random_spd(n, 2), n, 1.0));                // indefinite
        MatrixXd s = random_spd(n, 0);                             // explicit zeros of both signs
        for (int i = 0; i < n; i++) for (int j = 0; j < i; j++) if (uni(gen) < 0.25) s(i, j) = uni(gen) < 0.5 ? 0.0 : -0.0;
        ldlt(from_dense(s, n, 0.9));
      }
      if (n >= 2) {                                                // two identical variants: exactly singular, or nearly
        MatrixXd g = geno_B(n, N, 0.3, false);
        int a = (int)(uni(gen) * (n - 1));
        for (int i = 0; i < n; i++) { g(i, a + 1) = g(i, a); g(a + 1, i) = g(a, i); }
        g(a + 1, a + 1) = g(a, a); g(a + 1, a) = g(a, a); g(a, a + 1) = g(a, a);
        ldlt(from_dense(g, n, 1.0));
      }
      if (n <= 10) {                                               // a NaN or an infinity inside
        MatrixXd s = random_spd(n, 1);
        int i = (int)(uni(gen) * n), j = (int)(uni(gen) * (i + 1));
        s(i, j) = rep ? INFINITY : NAN;
        ldlt(from_dense(s, n, 1.0));
      }
    }
  return 0;
}
