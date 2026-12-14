#ifndef PGEN_DYN_GRMHD_TDE_THICK_ESTIMATOR_HPP_
#define PGEN_DYN_GRMHD_TDE_THICK_ESTIMATOR_HPP_
//========================================================================================
// amr_thick (R-321): the per-block layer-thickness estimator of tde_thick_refine.hpp, kept
// free of Kokkos/AthenaK so the host unit test (tst/thick) compiles it as is. Semantics of
// code/results/r321/r321_emulate.py block_stats + req_level (variant 'cal').
//
// Per block (owned cells only), over the cells with rho > rho_blk,max/2:
//   weight  wq = round(rho/rho_blk,max 2^B)  (an integer <= 2^B; B from ScaleBits)
//   coords  u_a = 2 i_a + 1 (i_a the 0-based owned-cell index: the cell centre in units of
//           half a cell from the block's low face)
//   sums    s = {W, S_a, S_ab} = {sum wq, sum wq u_a, sum wq u_a u_b} in int64: exact, so the
//           result is independent of the reduction order (no rounding anywhere in the sums)
//   extents imin_a, imax_a of the selected cells' indices
// Host, double, fixed algorithm: the covariance C_ab = (W S_ab - S_a S_b)/W^2 dx_a dx_b/4 (the
// numerator exact in __int128) + dx_a^2/12 on the diagonal (the intra-cell variance), its
// smallest eigenpair by cyclic Jacobi (fixed sweeps), the contained / mirror rules and the
// calibrated FWHM = 2.35 (sigma_m/cal).
//========================================================================================
#include <cmath>
#include <cstdint>

#ifndef KOKKOS_INLINE_FUNCTION
#define KOKKOS_INLINE_FUNCTION inline
#endif

namespace tdethick {

constexpr int kNSum = 10;   // W, S0, S1, S2, S00, S01, S02, S11, S12, S22
constexpr int kNAcc = 16;   // + imin[3], imax[3]

//! weight bits B: every sum stays below 2^62 (W <= n 2^B, S_ab < n 2^B (2 nx_max)^2, n the
//! cells per block), capped at 40. 32^3 blocks: B = 62 - 15 - 12 = 35; 16^3: 40 (cap).
inline int ScaleBits(const int nx1, const int nx2, const int nx3) {
  auto clog2 = [](int64_t n) { int b = 0; while ((static_cast<int64_t>(1) << b) < n) ++b; return b; };
  int nmax = nx1;
  if (nx2 > nmax) nmax = nx2;
  if (nx3 > nmax) nmax = nx3;
  const int b = 62 - clog2(static_cast<int64_t>(nx1)*nx2*nx3) - 2*clog2(2*static_cast<int64_t>(nmax));
  return (b < 40) ? b : 40;
}

//! the quantized weight of a selected cell (0.5 < rho/bmax <= 1; scale = 2^B: exact product)
KOKKOS_INLINE_FUNCTION int64_t Quant(const double rho, const double bmax, const double scale) {
  return static_cast<int64_t>((rho/bmax)*scale + 0.5);
}

//! one selected cell's terms, added to s[0..9] (i, j, k: 0-based owned-cell indices)
KOKKOS_INLINE_FUNCTION void AddCell(int64_t *s, const int64_t wq, const int i, const int j,
                                    const int k) {
  const int64_t a = 2*i + 1, b = 2*j + 1, c = 2*k + 1;
  s[0] += wq;
  s[1] += wq*a; s[2] += wq*b; s[3] += wq*c;
  s[4] += wq*a*a; s[5] += wq*a*b; s[6] += wq*a*c;
  s[7] += wq*b*b; s[8] += wq*b*c; s[9] += wq*c*c;
}

//! eigenvalues (ascending) and eigenvectors (columns of V) of a symmetric 3x3 matrix: cyclic
//! Jacobi with a fixed sweep count (the same bits from the same input on every rank)
inline void Eig3(const double A0[3][3], double lam[3], double V[3][3]) {
  double A[3][3];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    A[i][j] = A0[i][j]; V[i][j] = (i == j) ? 1.0 : 0.0;
  }
  for (int sweep = 0; sweep < 30; ++sweep) {
    for (int p = 0; p < 2; ++p) for (int q = p + 1; q < 3; ++q) {
      if (A[p][q] == 0.0) continue;
      const double th = 0.5*(A[q][q] - A[p][p])/A[p][q];
      const double t = (th >= 0.0 ? 1.0 : -1.0)/(std::fabs(th) + std::sqrt(th*th + 1.0));
      const double c = 1.0/std::sqrt(t*t + 1.0), s = t*c;
      for (int k = 0; k < 3; ++k) {   // A <- J^T A J
        const double akp = A[k][p], akq = A[k][q];
        A[k][p] = c*akp - s*akq; A[k][q] = s*akp + c*akq;
      }
      for (int k = 0; k < 3; ++k) {
        const double apk = A[p][k], aqk = A[q][k];
        A[p][k] = c*apk - s*aqk; A[q][k] = s*apk + c*aqk;
      }
      for (int k = 0; k < 3; ++k) {
        const double vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c*vkp - s*vkq; V[k][q] = s*vkp + c*vkq;
      }
    }
  }
  int o[3] = {0, 1, 2};
  for (int i = 0; i < 2; ++i) for (int j = i + 1; j < 3; ++j) {
    if (A[o[j]][o[j]] < A[o[i]][o[i]]) { const int t = o[i]; o[i] = o[j]; o[j] = t; }
  }
  double W[3][3];
  for (int k = 0; k < 3; ++k) {
    lam[k] = A[o[k]][o[k]];
    for (int i = 0; i < 3; ++i) W[i][k] = V[i][o[k]];
  }
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) V[i][k] = W[i][k];
}

struct Est {
  bool ok = false;          // any selected cell
  double sig = 0.0;         // sigma_min (code length)
  double sigm = 0.0;        // after the mirror rule
  double fwhm = 0.0;        // 2.35 (sigm/cal)
  double e[3] = {0.0, 0.0, 0.0};   // e_min
  int ax = 0;               // argmax |e_min| (first on ties)
  bool tlo = false, thi = false, spans = false;
};

//! acc[0..15] = {W, S_a, S_ab, imin[3], imax[3]}; nx the owned cells per axis, dx the cell widths
inline void Estimate(const int64_t *acc, const int nx[3], const double dx[3], const double cal,
                     Est &o) {
  o = Est();
  const int64_t W = acc[0];
  if (W <= 0) return;
  o.ok = true;
  static const int ip[3][3] = {{4, 5, 6}, {5, 7, 8}, {6, 8, 9}};
  const double w2 = static_cast<double>(W)*static_cast<double>(W);
  double C[3][3];
  for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) {
    const __int128 num = static_cast<__int128>(W)*acc[ip[a][b]] -
                         static_cast<__int128>(acc[1 + a])*acc[1 + b];
    C[a][b] = static_cast<double>(num)/w2*(0.25*dx[a]*dx[b]);
  }
  for (int a = 0; a < 3; ++a) C[a][a] += dx[a]*dx[a]/12.0;
  double lam[3], V[3][3];
  Eig3(C, lam, V);
  o.sig = std::sqrt(std::fmax(lam[0], 0.0));
  for (int a = 0; a < 3; ++a) o.e[a] = V[a][0];
  o.ax = 0;
  for (int a = 1; a < 3; ++a) if (std::fabs(o.e[a]) > std::fabs(o.e[o.ax])) o.ax = a;
  o.tlo = (acc[10 + o.ax] == 0);
  o.thi = (acc[13 + o.ax] == nx[o.ax] - 1);
  o.spans = o.tlo && o.thi;
  o.sigm = (o.tlo != o.thi) ? 2.0*o.sig : o.sig;
  o.fwhm = 2.35*(o.sigm/cal);
}

//! the coarsest level l with fwhm/dx(l) >= nw, dx(l) = dx0 2^-l: ceil(log2(dx0 nw/fwhm)),
//! capped at top (fwhm 0: top)
inline int ReqLevel(const double fwhm, const double dx0, const double nw, const int top) {
  if (!(fwhm > 0.0)) return top;
  const double l = std::ceil(std::log2(dx0*nw/fwhm));
  if (!(l < static_cast<double>(top))) return top;
  if (l < -1000.0) return -1000;
  return static_cast<int>(l);
}

}  // namespace tdethick

#endif  // PGEN_DYN_GRMHD_TDE_THICK_ESTIMATOR_HPP_
