#ifndef UTILS_FIX_REDUCE_HPP_
#define UTILS_FIX_REDUCE_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file fix_reduce.hpp
//! \brief Exact, order-independent sums of N per-cell terms over the interior cells of
//! every MeshBlock (research R-297 item 1 / R-298: "deterministic reductions"; diagnostic
//! outputs only, nothing here writes the solution).
//!
//! FixSum<N>(pmbp, f, out): f(m, k, j, i, t) fills t[0..N-1] for one interior cell (zeros
//! for cells it excludes). Per row (m, k, j) the nx1 terms are summed in double in i order
//! (a fixed order: deterministic, and independent of the decomposition since a row lies in
//! one MeshBlock). Each row sum is then split exactly into a fixed-point number, as
//! mclose::Fix (eos/mass_closure.hpp): value = (l2 2^76 + l1 2^38 + l0) 2^(e_n - 128),
//! with a power-of-two scale 2^e_n per column chosen so that every row sum fits the top
//! limb (|row sum| 2^-e_n <= 2^-14). Integer sums are exact and order-independent, so the
//! atomics (per MeshBlock), the sum over MeshBlocks and the int64 MPI_Allreduce over ranks
//! give the same bits whatever the reduction tree, the rank count or the fp model.
//! e_n comes from a first pass: the global maximum over rows of sum_i |t_n| (exact: a max),
//! so the result is a deterministic function of the state. Resolution 2^(e_n - 128), i.e.
//! ~2^-114 of the largest row's absolute sum. Limb headroom: <= 2^24 rows per rank between
//! normalizations (a rank holds ~1e5 rows), as mclose::Fix.
//!
//! ArgMax(pmbp, v, ...): the global maximum of v(m, k, j, i) over the cells where it is
//! finite (an exact max), and its location as the smallest key (gid, k, j, i) among the
//! cells holding it (an exact min): deterministic. The caller reads values at that cell
//! with a FixSum masked to the key (one term per column: exact).

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "athena.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"

#if MPI_PARALLEL_ENABLED
#include <mpi.h>
#endif

namespace fixred {

using LimbView = Kokkos::View<int64_t***, DevMemSpace>;

//! split x (already scaled: |x| < 2^-13) exactly into the limbs lb(m, n, 0..2)
//! (mclose::Fix::Add). Indexed, not by pointer: the device View's default layout is
//! LayoutLeft on GPUs, so lb(m, n, q) and lb(m, n, q+1) are not adjacent (c331 try2).
KOKKOS_INLINE_FUNCTION void SplitAdd(const LimbView &lb, const int m, const int n,
                                     const Real x) {
  const Real y = x*0x1p128;
  const Real q2 = Kokkos::trunc(y*0x1p-76);
  const Real r1 = y - q2*0x1p76;
  const Real q1 = Kokkos::trunc(r1*0x1p-38);
  const Real r0 = r1 - q1*0x1p38;
  Kokkos::atomic_add(&lb(m, n, 2), static_cast<int64_t>(q2));
  Kokkos::atomic_add(&lb(m, n, 1), static_cast<int64_t>(q1));
  Kokkos::atomic_add(&lb(m, n, 0), static_cast<int64_t>(Kokkos::trunc(r0)));
}

//! carry each limb's excess into the next (arithmetic shifts: exact for negative limbs)
inline void Normalize(int64_t *l) {
  for (int q = 0; q < 2; ++q) {
    const int64_t carry = l[q] >> 38;
    l[q] -= carry*(static_cast<int64_t>(1) << 38);
    l[q+1] += carry;
  }
}

//! the limbs' value times 2^(e - 128) as a double. After Normalize, |l0|, |l1| < 2^38 and l2
//! carries the rest (up to ~2^62: many rows). The value is assembled limb by limb in double
//! (deterministic: the same limbs give the same bits). An earlier version built (l2 << 76) in an
//! __int128, which overflows once l2 >= 2^51, i.e. a column sum >= ~2^13 times its largest row
//! (c334: region volumes over ~1e5 rows came out negative).
inline Real ToReal(int64_t *l, const int e) {
  Normalize(l);
  const Real hi = std::ldexp(static_cast<Real>(l[2]), e - 128 + 76);
  const Real mid = std::ldexp(static_cast<Real>(l[1]), e - 128 + 38);
  const Real lo = std::ldexp(static_cast<Real>(l[0]), e - 128);
  return hi + (mid + lo);
}

//! the cell key (gid, k, j, i) as one int64 (gid < 2^31, k, j, i < 2^10 with ghosts)
KOKKOS_INLINE_FUNCTION int64_t CellKey(const int gid, const int k, const int j, const int i) {
  return (((static_cast<int64_t>(gid)*1024 + k)*1024 + j)*1024) + i;
}

template <int N, class F>
void FixSum(MeshBlockPack *pmbp, const F &f, Real out[N], int *overflow = nullptr) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pmbp->nmb_thispack;
  const int nrow = nmb*nx3*nx2;
  // pass 1: per column, the largest row sum of |t| (an exact max)
  DvceArray1D<Real> gmax("fixred_gmax", N);
  Kokkos::deep_copy(gmax, 0.0);
  Kokkos::parallel_for("fixred_max", Kokkos::RangePolicy<>(DevExeSpace(), 0, nrow),
  KOKKOS_LAMBDA(const int r) {
    const int m = r/(nx3*nx2);
    const int k = (r - m*nx3*nx2)/nx2 + ks;
    const int j = r - m*nx3*nx2 - (k - ks)*nx2 + js;
    Real a[N], t[N];
    for (int n = 0; n < N; ++n) a[n] = 0.0;
    for (int i = is; i < is + nx1; ++i) {
      f(m, k, j, i, t);
      for (int n = 0; n < N; ++n) a[n] += Kokkos::fabs(t[n]);
    }
    for (int n = 0; n < N; ++n) {
      if (a[n] > 0.0) Kokkos::atomic_max(&gmax(n), a[n]);
    }
  });
  Real hmax[N];
  {
    auto h = Kokkos::create_mirror_view_and_copy(HostMemSpace(), gmax);
    for (int n = 0; n < N; ++n) hmax[n] = h(n);
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, hmax, N, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  int ebits[N];
  bool bad = false;
  for (int n = 0; n < N; ++n) {
    if (!std::isfinite(hmax[n])) { bad = true; hmax[n] = 0.0; }
    int ex = 0;
    if (hmax[n] > 0.0) std::frexp(hmax[n], &ex);   // hmax < 2^ex
    ebits[n] = ex + 14;                             // row sum * 2^-e < 2^-14
  }
  DvceArray1D<Real> esc("fixred_scale", N);   // 2^-e (exact powers of two)
  {
    auto h = Kokkos::create_mirror_view(esc);
    for (int n = 0; n < N; ++n) h(n) = std::ldexp(1.0, -ebits[n]);
    Kokkos::deep_copy(esc, h);
  }
  // pass 2: the row sums, split exactly into per-MeshBlock limbs
  LimbView lb("fixred_limbs", nmb, N, 3);
  Kokkos::parallel_for("fixred_sum", Kokkos::RangePolicy<>(DevExeSpace(), 0, nrow),
  KOKKOS_LAMBDA(const int r) {
    const int m = r/(nx3*nx2);
    const int k = (r - m*nx3*nx2)/nx2 + ks;
    const int j = r - m*nx3*nx2 - (k - ks)*nx2 + js;
    Real a[N], t[N];
    for (int n = 0; n < N; ++n) a[n] = 0.0;
    for (int i = is; i < is + nx1; ++i) {
      f(m, k, j, i, t);
      for (int n = 0; n < N; ++n) a[n] += t[n];
    }
    for (int n = 0; n < N; ++n) {
      if (a[n] != 0.0 && Kokkos::isfinite(a[n])) {
        SplitAdd(lb, m, n, a[n]*esc(n));
      }
    }
  });
  // sum over MeshBlocks (integers: exact), then over ranks
  auto hl = Kokkos::create_mirror_view_and_copy(HostMemSpace(), lb);
  int64_t tot[3*N];
  for (int n = 0; n < N; ++n) {
    int64_t l[3] = {0, 0, 0};
    for (int m = 0; m < nmb; ++m) {
      for (int q = 0; q < 3; ++q) l[q] += hl(m, n, q);
    }
    Normalize(l);
    for (int q = 0; q < 3; ++q) tot[3*n + q] = l[q];
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, tot, 3*N, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
  for (int n = 0; n < N; ++n) out[n] = ToReal(&tot[3*n], ebits[n]);
  if (overflow != nullptr) *overflow = bad ? 1 : 0;
}

//! exact, order-independent weighted histograms (the same limbs as FixSum): f(m, k, j, i,
//! bin, w) fills K (bin, weight) pairs for one cell (bin < 0: none); out[b] = sum of the
//! weights in bin b over all cells and ranks. One scale for all bins, from the global max
//! of |w| over cells (each term < 2^-14 after scaling; a bin holds <= 2^24 terms per block).
template <int K, class F>
void FixHist(MeshBlockPack *pmbp, const int nbin, const F &f, std::vector<Real> &out) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pmbp->nmb_thispack;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  Real wmax = 0.0;
  Kokkos::parallel_reduce("fixhist_max", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &a) {
    const int m = idx/nkji;
    const int k = (idx - m*nkji)/nji + ks;
    const int j = (idx - m*nkji - (k - ks)*nji)/nx1 + js;
    const int i = idx - m*nkji - (k - ks)*nji - (j - js)*nx1 + is;
    int b[K]; Real w[K];
    f(m, k, j, i, b, w);
    for (int q = 0; q < K; ++q) {
      if (b[q] >= 0 && Kokkos::isfinite(w[q]) && Kokkos::fabs(w[q]) > a) a = Kokkos::fabs(w[q]);
    }
  }, Kokkos::Max<Real>(wmax));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &wmax, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  int ex = 0;
  if (wmax > 0.0) std::frexp(wmax, &ex);
  const int e = ex + 14;
  const Real sc = std::ldexp(1.0, -e);
  LimbView lb("fixhist_limbs", nmb, nbin, 3);
  Kokkos::parallel_for("fixhist_sum", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx) {
    const int m = idx/nkji;
    const int k = (idx - m*nkji)/nji + ks;
    const int j = (idx - m*nkji - (k - ks)*nji)/nx1 + js;
    const int i = idx - m*nkji - (k - ks)*nji - (j - js)*nx1 + is;
    int b[K]; Real w[K];
    f(m, k, j, i, b, w);
    for (int q = 0; q < K; ++q) {
      if (b[q] >= 0 && b[q] < nbin && w[q] != 0.0 && Kokkos::isfinite(w[q])) {
        SplitAdd(lb, m, b[q], w[q]*sc);
      }
    }
  });
  auto hl = Kokkos::create_mirror_view_and_copy(HostMemSpace(), lb);
  std::vector<int64_t> tot(3*static_cast<size_t>(nbin), 0);
  for (int n = 0; n < nbin; ++n) {
    int64_t l[3] = {0, 0, 0};
    for (int m = 0; m < nmb; ++m) {
      for (int q = 0; q < 3; ++q) l[q] += hl(m, n, q);
    }
    Normalize(l);
    for (int q = 0; q < 3; ++q) tot[3*n + q] = l[q];
  }
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, tot.data(), 3*nbin, MPI_INT64_T, MPI_SUM, MPI_COMM_WORLD);
#endif
  out.assign(nbin, 0.0);
  for (int n = 0; n < nbin; ++n) out[n] = ToReal(&tot[3*n], e);
}

//! the global max of v over the cells where v is finite, and the smallest key holding it;
//! returns false (vmax = -inf, key = -1) when no cell qualifies
template <class V>
bool ArgMax(MeshBlockPack *pmbp, const V &v, Real &vmax, int64_t &key) {
  auto &indcs = pmbp->pmesh->mb_indcs;
  const int is = indcs.is, js = indcs.js, ks = indcs.ks;
  const int nx1 = indcs.nx1, nx2 = indcs.nx2, nx3 = indcs.nx3;
  const int nmb = pmbp->nmb_thispack;
  const int nkji = nx3*nx2*nx1, nji = nx2*nx1;
  Real mx = -std::numeric_limits<Real>::infinity();
  Kokkos::parallel_reduce("fixred_vmax", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, Real &a) {
    const int m = idx/nkji;
    const int k = (idx - m*nkji)/nji + ks;
    const int j = (idx - m*nkji - (k - ks)*nji)/nx1 + js;
    const int i = idx - m*nkji - (k - ks)*nji - (j - js)*nx1 + is;
    const Real x = v(m, k, j, i);
    if (Kokkos::isfinite(x) && x > a) a = x;
  }, Kokkos::Max<Real>(mx));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &mx, 1, MPI_ATHENA_REAL, MPI_MAX, MPI_COMM_WORLD);
#endif
  vmax = mx;
  key = -1;
  if (!(mx > -std::numeric_limits<Real>::infinity())) return false;
  auto &gid = pmbp->pmb->mb_gid;
  int64_t kmin = std::numeric_limits<int64_t>::max();
  Kokkos::parallel_reduce("fixred_argmax", Kokkos::RangePolicy<>(DevExeSpace(), 0, nmb*nkji),
  KOKKOS_LAMBDA(const int idx, int64_t &a) {
    const int m = idx/nkji;
    const int k = (idx - m*nkji)/nji + ks;
    const int j = (idx - m*nkji - (k - ks)*nji)/nx1 + js;
    const int i = idx - m*nkji - (k - ks)*nji - (j - js)*nx1 + is;
    if (v(m, k, j, i) == mx) {
      const int64_t c = CellKey(gid.d_view(m), k, j, i);
      if (c < a) a = c;
    }
  }, Kokkos::Min<int64_t>(kmin));
#if MPI_PARALLEL_ENABLED
  MPI_Allreduce(MPI_IN_PLACE, &kmin, 1, MPI_INT64_T, MPI_MIN, MPI_COMM_WORLD);
#endif
  key = kmin;
  return true;
}

}  // namespace fixred

#endif  // UTILS_FIX_REDUCE_HPP_
