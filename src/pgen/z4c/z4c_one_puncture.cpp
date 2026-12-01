//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file z4c_one_puncture.cpp
//  \brief Problem generator for a single puncture, or Brill-Lindquist data for N
//  punctures (M2e B1): psi = 1 + sum_n m_n/(2 r_n), K_ij = 0, pre-collapsed lapse.
//  <problem> keys: punc_number N (default 1). N = 1 uses punc_ADM_mass and
//  punc_center_x1..x3 (unchanged). N > 1 uses punc_mass_<n> (the bare mass m_n; the
//  total ADM mass is sum_n m_n) and punc_center_x1_<n>..x3_<n>, n = 0..N-1, in mesh
//  coordinates. Under 2D Cartoon every puncture must lie on the mesh x2 axis.

#include <algorithm>
#include <cmath>
#include <sstream>
#include <iomanip>
#include <iostream>   // endl
#include <limits>     // numeric_limits::max()
#include <memory>
#include <string>     // c_str(), string
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "globals.hpp"
#include "mesh/mesh.hpp"
#include "z4c/z4c.hpp"
#include "z4c/z4c_amr.hpp"
#include "coordinates/adm.hpp"
#include "coordinates/cell_locations.hpp"
#include "z4c/z4c_pos.hpp"


void ADMOnePuncture(MeshBlockPack *pmbp, ParameterInput *pin);
void RefinementCondition(MeshBlockPack* pmbp);

//----------------------------------------------------------------------------------------
//! \fn ProblemGenerator::UserProblem_()
//! \brief Problem Generator for single puncture
void ProblemGenerator::UserProblem(ParameterInput *pin, const bool restart) {
  user_ref_func  = RefinementCondition;
  MeshBlockPack *pmbp = pmy_mesh_->pmb_pack;
  auto &indcs = pmy_mesh_->mb_indcs;

  if (pmbp->pz4c == nullptr) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "One Puncture test can only be run in Z4c, but no <z4c> block "
              << "in input file" << std::endl;
    exit(EXIT_FAILURE);
  }

  // 2D Cartoon (D-017): every puncture must sit on the symmetry axis, mesh x2
  if (pmbp->pz4c->IsCartoon()) {
    const int npunc = pin->DoesParameterExist("problem", "punc_number")
                      ? pin->GetInteger("problem", "punc_number") : 1;
    for (int n = 0; n < npunc; ++n) {
      const std::string sfx = (npunc == 1) ? "" : "_" + std::to_string(n);
      if (pin->GetOrAddReal("problem", "punc_center_x1" + sfx, 0.) != 0.0 ||
          pin->GetOrAddReal("problem", "punc_center_x3" + sfx, 0.) != 0.0) {
        std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__
                  << std::endl << "z4c_one_puncture under 2D Cartoon needs "
                  << "punc_center_x1" << sfx << " = punc_center_x3" << sfx << " = 0 "
                  << "(every puncture on the mesh x2 axis, D-017)" << std::endl;
        exit(EXIT_FAILURE);
      }
    }
  }
  // the evolved data come from the restart file
  if (restart) return;

  ADMOnePuncture(pmbp, pin);
  pmbp->pz4c->GaugePreCollapsedLapse(pmbp, pin);
  switch (indcs.ng) {
    case 2: pmbp->pz4c->ADMToZ4c<2>(pmbp, pin);
            break;
    case 3: pmbp->pz4c->ADMToZ4c<3>(pmbp, pin);
            break;
    case 4: pmbp->pz4c->ADMToZ4c<4>(pmbp, pin);
            break;
  }
  pmbp->pz4c->Z4cToADM(pmbp);
  switch (indcs.ng) {
    case 2: pmbp->pz4c->ADMConstraints<2>(pmbp);
            break;
    case 3: pmbp->pz4c->ADMConstraints<3>(pmbp);
            break;
    case 4: pmbp->pz4c->ADMConstraints<4>(pmbp);
            break;
  }
  std::cout<<"OnePuncture initialized."<<std::endl;

  return;
}

//----------------------------------------------------------------------------------------
//! \fn void ADMOnePuncture(MeshBlockPack *pmbp, ParameterInput *pin)
//! \brief Initialize ADM vars to N non-spinning punctures (Brill-Lindquist)

void ADMOnePuncture(MeshBlockPack *pmbp, ParameterInput *pin) {
  // capture variables for the kernel
  auto &indcs = pmbp->pmesh->mb_indcs;
  auto &size = pmbp->pmb->mb_size;
  int &is = indcs.is; int &ie = indcs.ie;
  int &js = indcs.js; int &je = indcs.je;
  int &ks = indcs.ks; int &ke = indcs.ke;
  // For GLOOPS
  int isg = is-indcs.ng; int ieg = ie+indcs.ng;
  int jsg = js-indcs.ng; int jeg = je+indcs.ng;
  // A direction with one cell (nx = 1, e.g. 2D Cartoon) has no ghosts: u_adm has
  // extent 1 there.
  int ng3 = (indcs.nx3 > 1) ? indcs.ng : 0;
  int ksg = ks-ng3; int keg = ke+ng3;
  int nmb = pmbp->nmb_thispack;

  // Puncture list (N = 1: the original keys, so the deck syntax is unchanged)
  constexpr int kMaxPunc = 8;
  struct PunctureList {
    int n;
    Real m[kMaxPunc], c1[kMaxPunc], c2[kMaxPunc], c3[kMaxPunc];
  } pl;
  // read without adding a default, so N = 1 decks keep their parameter dump unchanged
  pl.n = pin->DoesParameterExist("problem", "punc_number")
         ? pin->GetInteger("problem", "punc_number") : 1;
  if (pl.n < 1 || pl.n > kMaxPunc) {
    std::cout << "### FATAL ERROR in " << __FILE__ << " at line " << __LINE__ << std::endl
              << "punc_number = " << pl.n << " must be in [1, " << kMaxPunc << "]"
              << std::endl;
    exit(EXIT_FAILURE);
  }
  for (int n = 0; n < pl.n; ++n) {
    const std::string sfx = (pl.n == 1) ? "" : "_" + std::to_string(n);
    pl.m[n] = (pl.n == 1) ? pin->GetOrAddReal("problem", "punc_ADM_mass", 1.)
                          : pin->GetReal("problem", "punc_mass" + sfx);
    pl.c1[n] = pin->GetOrAddReal("problem", "punc_center_x1" + sfx, 0.);
    pl.c2[n] = pin->GetOrAddReal("problem", "punc_center_x2" + sfx, 0.);
    pl.c3[n] = pin->GetOrAddReal("problem", "punc_center_x3" + sfx, 0.);
  }

  adm::ADM::ADM_vars &adm = pmbp->padm->adm;
  // Z4c position mode (D-017); none when there is no <z4c>
  const z4c::Z4c::CartoonMode cmode = (pmbp->pz4c != nullptr)
                                          ? pmbp->pz4c->opt.cartoon
                                          : z4c::Z4c::CartoonMode::none;

  par_for("pgen one puncture",
  DevExeSpace(),0,nmb-1,ksg,keg,jsg,jeg,isg,ieg,
  KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
    // position in mesh component order (D-017)
    Real x1v, x2v, x3v;
    z4c::Z4cCartesianPos(cmode, size.d_view(m), indcs, k, j, i, x1v, x2v, x3v);

    // Brill-Lindquist conformal factor (for N = 1 the same arithmetic as before)
    Real psi = 1.0;
    for (int n = 0; n < pl.n; ++n) {
      Real dx1 = x1v - pl.c1[n];
      Real dx2 = x2v - pl.c2[n];
      Real dx3 = x3v - pl.c3[n];
      Real r = std::sqrt(std::pow(dx3,2) + std::pow(dx2,2) + std::pow(dx1,2));
      psi += 0.5*pl.m[n]/r;
    }

    // Minkowski spacetime
    for(int a = 0; a < 3; ++a)
    for(int b = a; b < 3; ++b) {
      adm.g_dd(m,a,b,k,j,i) = (a == b ? 1. : 0.);
    }
    // admK_dd is automatically set to 0 when is initialized as Kokkos View

    adm.psi4(m,k,j,i) = std::pow(psi,4); // adm.psi4

    for(int a = 0; a < 3; ++a)
    for(int b = a; b < 3; ++b) {
      adm.g_dd(m,a,b,k,j,i) *= adm.psi4(m,k,j,i);
    }
  });
}

// how decide the refinement
void RefinementCondition(MeshBlockPack* pmbp) {
  pmbp->pz4c->pamr->Refine(pmbp);
}
