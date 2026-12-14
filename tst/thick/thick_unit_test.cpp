//! amr_thick (R-321): host unit test of the per-block thickness estimator
//! (src/pgen/dyn_grmhd/tde_thick_estimator.hpp) against the offline emulator
//! (code/results/r321/r321_emulate.py block_stats + req_level), driven by thick_unit_check.py.
//! Input (binary): int32 nblk, nx; double dx, dx0, nw, cal; int32 top; then per block nx^3
//! doubles rho(k, j, i), i fastest. The per-cell accumulation is the device kernel's
//! (TDEThickMoments: the same Quant/AddCell, rows in any order: exact integer sums).
//! Output (text, one line per block): idx ok sig sigm spans touch1 ax fwhm req
//!   build: thick_build.sh OUT;  run: thick_unit_check.py (writes the input, runs, compares)
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include "pgen/dyn_grmhd/tde_thick_estimator.hpp"

int main(int argc, char **argv) {
  if (argc < 2) { std::fprintf(stderr, "usage: %s blocks.bin\n", argv[0]); return 2; }
  std::FILE *fp = std::fopen(argv[1], "rb");
  if (fp == nullptr) return 2;
  int32_t nblk, nx, top;
  double dx, dx0, nw, cal;
  if (std::fread(&nblk, 4, 1, fp) != 1 || std::fread(&nx, 4, 1, fp) != 1 ||
      std::fread(&dx, 8, 1, fp) != 1 || std::fread(&dx0, 8, 1, fp) != 1 ||
      std::fread(&nw, 8, 1, fp) != 1 || std::fread(&cal, 8, 1, fp) != 1 ||
      std::fread(&top, 4, 1, fp) != 1) return 2;
  const int B = tdethick::ScaleBits(nx, nx, nx);
  const double scale = std::ldexp(1.0, B);
  const int nxa[3] = {nx, nx, nx};
  const double dxa[3] = {dx, dx, dx};
  std::vector<double> rho(static_cast<size_t>(nx)*nx*nx);
  for (int b = 0; b < nblk; ++b) {
    if (std::fread(rho.data(), 8, rho.size(), fp) != rho.size()) return 2;
    double bmax = -1.0e300;
    for (double r : rho) bmax = std::fmax(bmax, r);
    int64_t acc[tdethick::kNAcc] = {0};
    for (int a = 0; a < 3; ++a) { acc[10 + a] = 1 << 30; acc[13 + a] = -1; }
    // rows in reverse order: the integer sums do not depend on it
    for (int k = nx - 1; k >= 0; --k) for (int j = nx - 1; j >= 0; --j) {
      int64_t s[tdethick::kNSum] = {0};
      int imn = nx, imx = -1;
      for (int i = 0; i < nx; ++i) {
        const double r = rho[(static_cast<size_t>(k)*nx + j)*nx + i];
        if (!(r > 0.5*bmax)) continue;
        tdethick::AddCell(s, tdethick::Quant(r, bmax, scale), i, j, k);
        imn = (i < imn) ? i : imn;
        imx = i;
      }
      if (imx < 0) continue;
      for (int n = 0; n < tdethick::kNSum; ++n) acc[n] += s[n];
      const int lo[3] = {imn, j, k}, hi[3] = {imx, j, k};
      for (int a = 0; a < 3; ++a) {
        if (lo[a] < acc[10 + a]) acc[10 + a] = lo[a];
        if (hi[a] > acc[13 + a]) acc[13 + a] = hi[a];
      }
    }
    tdethick::Est e;
    tdethick::Estimate(acc, nxa, dxa, cal, e);
    const int req = tdethick::ReqLevel(e.fwhm, dx0, nw, top);
    std::printf("%d %d %.17g %.17g %d %d %d %.17g %d\n", b, e.ok ? 1 : 0, e.sig, e.sigm,
                e.spans ? 1 : 0, (e.tlo != e.thi) ? 1 : 0, e.ax, e.fwhm, req);
  }
  std::fclose(fp);
  return 0;
}
