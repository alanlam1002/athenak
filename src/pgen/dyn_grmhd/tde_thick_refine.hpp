#ifndef PGEN_DYN_GRMHD_TDE_THICK_REFINE_HPP_
#define PGEN_DYN_GRMHD_TDE_THICK_REFINE_HPP_
//========================================================================================
// amr_thick (R-312/R-314/R-317, user 2026-12-12; athenak_tde_project code/notes/THICKNESS_REFINEMENT.md
// criterion (A); C-328, C-331): thickness-based refinement of the core's thinnest axis, for
// tde_track (TDERefineTracker). Default off: no keys are read or added, the tracker unchanged.
// Included only by dyngr_tov.cpp, after tde_reductions.hpp (it uses TDEAccess, TDERhoMaxCell,
// fixred::FixSum: exact, rank-independent global sums).
//
// At every AMR check, for each region R_f = {rho > f rho_max, |x - x_m| < amr_thick_r} about the
// rho_max cell x_m, f = amr_thick_frac1 (0.1) and amr_thick_frac2 (0.5) [C-331: the 0.5 region
// follows R50's post-pericentre sheet, the 0.1 region the bulk compression]:
//   pass 1: M, sum D (x - x_m), sum D (v - v_m) -> centroid c_f, mean velocity v_c;
//   pass 2: I = sum D Y Y^T, Idot = sum D (Y u^T + u Y^T), Y = x - c_f, u = v - v_c
//           (v the hole-frame coordinate velocity, TDECell::v);
//   host:   lambda_1 <= lambda_2 <= lambda_3 of I/M (Jacobi, deterministic), axes a_k = sqrt(5 lambda_k),
//           a_min = a_1, adot_min = 5 e_1^T (Idot/M) e_1 / (2 a_min), a_lead = min(a_min, a_min + adot tlead);
//           the needed level: the smallest l with c_F 2 a_lead / dx(l) >= N_w (c_F = amr_thick_cf 0.8,
//           N_w = amr_thick_ncells 8), dx(l) = root dx / 2^l, capped at base + amr_thick_cap
//           (base = amr_level_debris_fine if on, else amr_level_debris).
//   hold:   per region the level L_f is raised at once; it is lowered (to the need) only when
//           t - t_raise >= amr_thick_thold AND a_min / dx(L_f - 1) >= 2 N_w / c_F.
//   apply:  only when L_f > base: every block whose AABB overlaps the AABB of the region's
//           ellipsoid with axes 1.5 a_k (centroid c_f) wants at least L_f.
// The regions' a_min, adot, a_lead, need and L_f are logged at every check (rank 0, "tde_thick").
// State in the restart: <problem> amr_thick_state = "L_1 t_raise_1 L_2 t_raise_2" (a key no deck sets).
//========================================================================================
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace {
struct TDEThickParams {
  bool on = false;
  Real frac[2] = {0.1, 0.5};
  Real r = 4.0, ncells = 8.0, cf = 0.8, tlead = 1.0, thold = 5.0, tmin = -1.0e300, tmax = 1.0e300;
  int cap = 3;
};
TDEThickParams tde_thk;
int tde_thk_level[2] = {-1, -1};          // the held level per region (-1: none)
Real tde_thk_traise[2] = {-1.0e300, -1.0e300};
// the last check's footprint per region (AABB lo/hi) and its level (-1: not applied)
Real tde_thk_box[2][6];
int tde_thk_apply[2] = {-1, -1};

void TDEThickReadParams(ParameterInput *pin) {
  tde_thk.on = pin->DoesParameterExist("problem", "amr_thick") &&
               pin->GetBoolean("problem", "amr_thick");
  if (!tde_thk.on) return;
  auto rd = [&](const char *k, Real d) {
    return pin->DoesParameterExist("problem", k) ? pin->GetReal("problem", k) : d;
  };
  tde_thk.frac[0] = rd("amr_thick_frac1", 0.1);
  tde_thk.frac[1] = rd("amr_thick_frac2", 0.5);
  tde_thk.r = rd("amr_thick_r", 4.0);
  tde_thk.ncells = rd("amr_thick_ncells", 8.0);
  tde_thk.cf = rd("amr_thick_cf", 0.8);
  tde_thk.tlead = rd("amr_thick_tlead", 1.0);
  tde_thk.thold = rd("amr_thick_thold", 5.0);
  tde_thk.tmin = rd("amr_thick_tmin", -1.0e300);
  tde_thk.tmax = rd("amr_thick_tmax", 1.0e300);
  tde_thk.cap = pin->DoesParameterExist("problem", "amr_thick_cap") ?
                pin->GetInteger("problem", "amr_thick_cap") : 3;
  if (!(tde_thk.r > 0.0) || !(tde_thk.ncells > 0.0) || !(tde_thk.cf > 0.0) || tde_thk.cap < 0 ||
      !(tde_thk.frac[0] > 0.0) || !(tde_thk.frac[1] > 0.0)) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "amr_thick needs amr_thick_r, _ncells, _cf, _frac1, _frac2 > 0 and _cap >= 0"
              << std::endl;
    std::exit(EXIT_FAILURE);
  }
}

void TDEThickSave(ParameterInput *pin) {
  if (!tde_thk.on) return;
  std::ostringstream os;
  os << std::setprecision(17) << tde_thk_level[0] << " " << tde_thk_traise[0] << " "
     << tde_thk_level[1] << " " << tde_thk_traise[1];
  pin->SetString("problem", "amr_thick_state", os.str());
}

void TDEThickStage(ParameterInput *pin, bool restart) {
  if (!(restart && tde_thk.on && pin->DoesParameterExist("problem", "amr_thick_state"))) return;
  std::istringstream is(pin->GetString("problem", "amr_thick_state"));
  is >> tde_thk_level[0] >> tde_thk_traise[0] >> tde_thk_level[1] >> tde_thk_traise[1];
  if (global_variable::my_rank == 0) {
    std::cout << "tde_thick restored from the restart: L = " << tde_thk_level[0] << " "
              << tde_thk_level[1] << " t_raise = " << tde_thk_traise[0] << " "
              << tde_thk_traise[1] << std::endl;
  }
}

//! eigenvalues (ascending) and eigenvectors (columns of V) of a symmetric 3x3 matrix: cyclic
//! Jacobi with a fixed sweep count (deterministic: the same bits from the same input on every rank)
void TDEThickEig3(const Real A0[3][3], Real lam[3], Real V[3][3]) {
  Real A[3][3];
  for (int i = 0; i < 3; ++i) for (int j = 0; j < 3; ++j) {
    A[i][j] = A0[i][j]; V[i][j] = (i == j) ? 1.0 : 0.0;
  }
  for (int sweep = 0; sweep < 30; ++sweep) {
    for (int p = 0; p < 2; ++p) for (int q = p + 1; q < 3; ++q) {
      if (A[p][q] == 0.0) continue;
      const Real th = 0.5*(A[q][q] - A[p][p])/A[p][q];
      const Real t = (th >= 0.0 ? 1.0 : -1.0)/(std::fabs(th) + std::sqrt(th*th + 1.0));
      const Real c = 1.0/std::sqrt(t*t + 1.0), s = t*c;
      for (int k = 0; k < 3; ++k) {   // A <- J^T A J
        const Real akp = A[k][p], akq = A[k][q];
        A[k][p] = c*akp - s*akq; A[k][q] = s*akp + c*akq;
      }
      for (int k = 0; k < 3; ++k) {
        const Real apk = A[p][k], aqk = A[q][k];
        A[p][k] = c*apk - s*aqk; A[q][k] = s*apk + c*aqk;
      }
      for (int k = 0; k < 3; ++k) {
        const Real vkp = V[k][p], vkq = V[k][q];
        V[k][p] = c*vkp - s*vkq; V[k][q] = s*vkp + c*vkq;
      }
    }
  }
  int o[3] = {0, 1, 2};
  for (int i = 0; i < 2; ++i) for (int j = i + 1; j < 3; ++j) {
    if (A[o[j]][o[j]] < A[o[i]][o[i]]) { const int t = o[i]; o[i] = o[j]; o[j] = t; }
  }
  Real W[3][3];
  for (int k = 0; k < 3; ++k) {
    lam[k] = A[o[k]][o[k]];
    for (int i = 0; i < 3; ++i) W[i][k] = V[i][o[k]];
  }
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) V[i][k] = W[i][k];
}

//! the per-check update: sums, levels, hold, footprints (all ranks; identical results)
void TDEThickUpdate(Mesh *pm, const int base) {
  for (int f = 0; f < 2; ++f) tde_thk_apply[f] = -1;
  if (!tde_thk.on) return;
  const Real t = pm->time;
  if (t < tde_thk.tmin || t > tde_thk.tmax) return;
  MeshBlockPack *pmbp = pm->pmb_pack;
  const TDECellAccess A = TDEAccess(pm);
  Real rmax, cm[7];
  if (!TDERhoMaxCell(pmbp, A, rmax, cm)) return;
  const Real xm[3] = {cm[0], cm[1], cm[2]}, vm[3] = {cm[3], cm[4], cm[5]};
  const Real r2 = tde_thk.r*tde_thk.r;
  const Real cut0 = tde_thk.frac[0]*rmax, cut1 = tde_thk.frac[1]*rmax;
  // pass 1: per region M, sum dm (x - x_m), sum dm (v - v_m)
  Real p1[14];
  fixred::FixSum<14>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *s) {
    for (int n = 0; n < 14; ++n) s[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    if (!c.ok) return;
    Real Y[3], d2 = 0.0;
    for (int a = 0; a < 3; ++a) { Y[a] = c.x[a] - xm[a]; d2 += Y[a]*Y[a]; }
    if (!(d2 < r2)) return;
    const Real dm = c.D*c.dV;
    for (int f = 0; f < 2; ++f) {
      if (!(c.rho > (f == 0 ? cut0 : cut1))) continue;
      s[7*f] = dm;
      for (int a = 0; a < 3; ++a) { s[7*f + 1 + a] = dm*Y[a]; s[7*f + 4 + a] = dm*(c.v[a] - vm[a]); }
    }
  }, p1);
  Real xc[2][3], vc[2][3];
  for (int f = 0; f < 2; ++f) for (int a = 0; a < 3; ++a) {
    const Real M = p1[7*f];
    xc[f][a] = xm[a] + (M > 0.0 ? p1[7*f + 1 + a]/M : 0.0);
    vc[f][a] = vm[a] + (M > 0.0 ? p1[7*f + 4 + a]/M : 0.0);
  }
  const Real c00 = xc[0][0], c01 = xc[0][1], c02 = xc[0][2], c10 = xc[1][0], c11 = xc[1][1],
             c12 = xc[1][2];
  const Real u00 = vc[0][0], u01 = vc[0][1], u02 = vc[0][2], u10 = vc[1][0], u11 = vc[1][1],
             u12 = vc[1][2];
  // pass 2: per region I (6) and Idot (6), about its own centroid and mean velocity
  Real p2[24];
  fixred::FixSum<24>(pmbp, KOKKOS_LAMBDA(int m, int k, int j, int i, Real *s) {
    for (int n = 0; n < 24; ++n) s[n] = 0.0;
    TDECell c; A.Get(m, k, j, i, c);
    if (!c.ok) return;
    Real d2 = 0.0;
    for (int a = 0; a < 3; ++a) d2 += (c.x[a] - xm[a])*(c.x[a] - xm[a]);
    if (!(d2 < r2)) return;
    const Real dm = c.D*c.dV;
    for (int f = 0; f < 2; ++f) {
      if (!(c.rho > (f == 0 ? cut0 : cut1))) continue;
      const Real Y[3] = {c.x[0] - (f == 0 ? c00 : c10), c.x[1] - (f == 0 ? c01 : c11),
                         c.x[2] - (f == 0 ? c02 : c12)};
      const Real u[3] = {c.v[0] - (f == 0 ? u00 : u10), c.v[1] - (f == 0 ? u01 : u11),
                         c.v[2] - (f == 0 ? u02 : u12)};
      const int o = 12*f;
      s[o + 0] = dm*Y[0]*Y[0]; s[o + 1] = dm*Y[0]*Y[1]; s[o + 2] = dm*Y[0]*Y[2];
      s[o + 3] = dm*Y[1]*Y[1]; s[o + 4] = dm*Y[1]*Y[2]; s[o + 5] = dm*Y[2]*Y[2];
      s[o + 6] = dm*2.0*Y[0]*u[0]; s[o + 7] = dm*(Y[0]*u[1] + u[0]*Y[1]);
      s[o + 8] = dm*(Y[0]*u[2] + u[0]*Y[2]); s[o + 9] = dm*2.0*Y[1]*u[1];
      s[o + 10] = dm*(Y[1]*u[2] + u[1]*Y[2]); s[o + 11] = dm*2.0*Y[2]*u[2];
    }
  }, p2);
  const Real dx0 = pm->mesh_size.dx1;
  const int top = base + tde_thk.cap;
  std::ostringstream log;
  log << std::setprecision(6) << "tde_thick cycle=" << pm->ncycle << " time=" << std::setprecision(10)
      << t << std::setprecision(6) << " rho_max=" << rmax << " base=" << base;
  for (int f = 0; f < 2; ++f) {
    const Real M = p1[7*f];
    if (!(M > 0.0)) { log << " | f" << tde_thk.frac[f] << " M=0"; continue; }
    const Real *s = p2 + 12*f;
    const Real I[3][3] = {{s[0]/M, s[1]/M, s[2]/M}, {s[1]/M, s[3]/M, s[4]/M},
                          {s[2]/M, s[4]/M, s[5]/M}};
    const Real Id[3][3] = {{s[6]/M, s[7]/M, s[8]/M}, {s[7]/M, s[9]/M, s[10]/M},
                           {s[8]/M, s[10]/M, s[11]/M}};
    Real lam[3], V[3][3];
    TDEThickEig3(I, lam, V);
    Real ax[3];
    for (int k = 0; k < 3; ++k) ax[k] = std::sqrt(5.0*std::fmax(lam[k], 0.0));
    const Real amin = ax[0];
    Real e1Ie1 = 0.0;
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) e1Ie1 += V[a][0]*Id[a][b]*V[b][0];
    const Real adot = (amin > 0.0) ? 5.0*e1Ie1/(2.0*amin) : 0.0;
    const Real alead = std::fmin(amin, amin + adot*tde_thk.tlead);
    // the needed level: smallest l with cf 2 alead / (dx0/2^l) >= ncells
    int need = 0;
    if (alead > 0.0) {
      const Real x = tde_thk.ncells*dx0/(tde_thk.cf*2.0*alead);
      need = (x > 1.0) ? static_cast<int>(std::ceil(std::log2(x) - 1.0e-12)) : 0;
      while (need > 0 && tde_thk.cf*2.0*alead*std::ldexp(1.0, need - 1)/dx0 >= tde_thk.ncells) {
        --need;   // guard the log2 rounding (exact power-of-two edges)
      }
    } else {
      need = top;
    }
    if (need > top) need = top;
    // hold
    int &L = tde_thk_level[f];
    if (need > L) {
      L = need; tde_thk_traise[f] = t;
    } else if (need < L) {
      const bool coarse_ok = amin*std::ldexp(1.0, L - 1)/dx0 >= 2.0*tde_thk.ncells/tde_thk.cf;
      if (t - tde_thk_traise[f] >= tde_thk.thold && coarse_ok) L = need;
    }
    // footprint: the AABB of the ellipsoid with axes 1.5 a_k about c_f
    for (int a = 0; a < 3; ++a) {
      Real h = 0.0;
      for (int k = 0; k < 3; ++k) h += std::fabs(V[a][k])*1.5*ax[k];
      tde_thk_box[f][2*a] = xc[f][a] - h; tde_thk_box[f][2*a + 1] = xc[f][a] + h;
    }
    if (L > base) tde_thk_apply[f] = L;
    log << " | f" << tde_thk.frac[f] << " M=" << M << " c=(" << xc[f][0] << "," << xc[f][1] << ","
        << xc[f][2] << ") a=(" << ax[0] << "," << ax[1] << "," << ax[2] << ") e1=(" << V[0][0]
        << "," << V[1][0] << "," << V[2][0] << ") adot=" << adot << " alead=" << alead
        << " need=" << need << " L=" << L << " cells=" << tde_thk.cf*2.0*amin*std::ldexp(1.0, L)/dx0
        << (tde_thk_apply[f] >= 0 ? " APPLY" : "");
  }
  if (global_variable::my_rank == 0) std::cout << log.str() << std::endl;
}

//! the level a block wants from amr_thick (-1: none)
int TDEThickWant(const Real x1min, const Real x1max, const Real x2min, const Real x2max,
                 const Real x3min, const Real x3max) {
  int w = -1;
  for (int f = 0; f < 2; ++f) {
    if (tde_thk_apply[f] < 0) continue;
    const Real *b = tde_thk_box[f];
    if (x1max > b[0] && x1min < b[1] && x2max > b[2] && x2min < b[3] && x3max > b[4] &&
        x3min < b[5]) {
      w = std::max(w, tde_thk_apply[f]);
    }
  }
  return w;
}
}  // namespace
#endif  // PGEN_DYN_GRMHD_TDE_THICK_REFINE_HPP_
