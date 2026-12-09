//! R-302 3(a): host unit test of fixred's limb arithmetic (src/utils/fix_reduce.hpp: SplitAdd, Normalize,
//! ToReal) over its full range, against an exact big-integer reference (fixred_unit_check.py).
//! Cases (each a column or a histogram, scaled as FixSum/FixHist do: e = exponent(max |row|) + 14):
//!   A  2^20 rows all equal to +max          (a sum = 2^20 x the largest row: the c334 overflow regime)
//!   B  2^20 rows, random sign, |row| log-uniform over 1e-30..1 x max (negative and positive limbs)
//!   C  2^18 rows, -max and +max alternating plus one tiny row (cancellation down to the resolution)
//!   D  a histogram: 1e5 bins, 2^20 (bin, weight) pairs, random sign weights over 12 decades
//! For each column the rows are accumulated twice, in order and in a shuffled order: the normalised limbs must be
//! identical (order independence). The program writes, per case, the rows (%a) and the limbs + ToReal value; the
//! Python checker computes sum trunc(x 2^128) exactly and compares (limbs exact; ToReal within 1 ulp of the exact).
//!   build: see fixred_build.sh;  run: fixred_unit_test OUTDIR && fixred_unit_check.py OUTDIR
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "utils/fix_reduce.hpp"

namespace {
int ScaleExp(const std::vector<double> &w) {
  double mx = 0.0;
  for (double x : w) mx = std::max(mx, std::fabs(x));
  int ex = 0;
  if (mx > 0.0) std::frexp(mx, &ex);
  return ex + 14;
}

void Accumulate(const std::vector<int> &bin, const std::vector<double> &w, const std::vector<size_t> &ord,
                int nbin, int e, std::vector<int64_t> &limbs) {
  fixred::LimbView lb("lb", 1, nbin, 3);
  const double sc = std::ldexp(1.0, -e);
  for (size_t k : ord) fixred::SplitAdd(lb, 0, bin[k], w[k]*sc);
  auto h = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), lb);
  limbs.assign(3*nbin, 0);
  for (int n = 0; n < nbin; ++n) {
    int64_t l[3] = {h(0, n, 0), h(0, n, 1), h(0, n, 2)};
    fixred::Normalize(l);
    for (int q = 0; q < 3; ++q) limbs[3*n + q] = l[q];
  }
}

int RunCase(const std::string &dir, const char *name, const std::vector<int> &bin, const std::vector<double> &w,
            int nbin, std::mt19937_64 &rng) {
  const int e = ScaleExp(w);
  std::vector<size_t> ord(w.size());
  for (size_t k = 0; k < ord.size(); ++k) ord[k] = k;
  std::vector<int64_t> a, b;
  Accumulate(bin, w, ord, nbin, e, a);
  std::shuffle(ord.begin(), ord.end(), rng);
  Accumulate(bin, w, ord, nbin, e, b);
  const bool same = (a == b);
  FILE *f = std::fopen((dir + "/" + name + ".rows").c_str(), "w");
  std::fprintf(f, "%d %d %zu\n", e, nbin, w.size());
  for (size_t k = 0; k < w.size(); ++k) std::fprintf(f, "%d %a\n", bin[k], w[k]);
  std::fclose(f);
  f = std::fopen((dir + "/" + name + ".limbs").c_str(), "w");
  for (int n = 0; n < nbin; ++n) {
    int64_t l[3] = {a[3*n], a[3*n + 1], a[3*n + 2]};
    const double v = fixred::ToReal(l, e);
    std::fprintf(f, "%lld %lld %lld %a\n", static_cast<long long>(a[3*n]), static_cast<long long>(a[3*n + 1]),
                 static_cast<long long>(a[3*n + 2]), v);
  }
  std::fclose(f);
  std::printf("%s: e=%d nbin=%d rows=%zu order-independent=%s\n", name, e, nbin, w.size(), same ? "YES" : "NO");
  return same ? 0 : 1;
}
}  // namespace

int main(int argc, char **argv) {
  Kokkos::initialize(argc, argv);
  int bad = 0;
  {
    const std::string dir = argc > 1 ? argv[1] : ".";
    std::mt19937_64 rng(20261204);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    const double mx = 3.24e-4*0.15*1.0e-3;   // a typical largest row (rho_c x dx^3-ish), any positive value works
    const size_t N = size_t(1) << 20;
    {  // A
      std::vector<int> bin(N, 0); std::vector<double> w(N, mx);
      bad += RunCase(dir, "A_all_max", bin, w, 1, rng);
    }
    {  // B
      std::vector<int> bin(N, 0); std::vector<double> w(N);
      for (auto &x : w) x = (U(rng) < 0.5 ? -1.0 : 1.0)*mx*std::pow(10.0, -30.0*U(rng));
      w[0] = mx;
      bad += RunCase(dir, "B_mixed_sign", bin, w, 1, rng);
    }
    {  // C
      const size_t M = size_t(1) << 18;
      std::vector<int> bin(M + 1, 0); std::vector<double> w(M + 1);
      for (size_t k = 0; k < M; ++k) w[k] = (k % 2 ? -mx : mx);
      w[M] = mx*std::ldexp(1.0, -100);
      bad += RunCase(dir, "C_cancel", bin, w, 1, rng);
    }
    {  // D
      const int nb = 100000;
      std::vector<int> bin(N); std::vector<double> w(N);
      for (size_t k = 0; k < N; ++k) {
        bin[k] = static_cast<int>(U(rng)*nb) % nb;
        w[k] = (U(rng) < 0.3 ? -1.0 : 1.0)*mx*std::pow(10.0, -12.0*U(rng));
      }
      bad += RunCase(dir, "D_hist", bin, w, nb, rng);
    }
  }
  Kokkos::finalize();
  return bad;
}
