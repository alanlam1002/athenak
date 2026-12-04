//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file calculate_weyl_scalars.cpp
//  \brief implementation of functions in the Z4c class to interpolate weyl scalar
//  and output the waveform

// C++ standard headers
#include <unistd.h>
#include <cstdio>
#include <stdexcept>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <algorithm>
#include <string>

#ifdef MPI_PARALLEL
#include <mpi.h>
#endif

#include "globals.hpp"
#include "athena.hpp"
#include "mesh/mesh.hpp"
#include "z4c/z4c.hpp"
#include "coordinates/cell_locations.hpp"
#include "geodesic-grid/geodesic_grid.hpp"
#include "geodesic-grid/spherical_grid.hpp"
#include "geodesic-grid/gauss_legendre.hpp"
#include "z4c/fastflow_cartoon.hpp"

namespace z4c {

//Factorial
Real fac(int n) {
  Real result = 1.0;
  while (n > 1) {
    result *= n;
    n--;
  }
  return result;
}

// Calculate spin weighted spherical harmonics sw=-2 using Wigner-d matrix notation
// see e.g. Eq II.7, II.8 in 0709.0093
void swsh(Real * ylmR, Real * ylmI, int l, int m, Real theta, Real phi) {
  Real wignerd = 0;
  int k1,k2,k;
  k1 = (m-2 > 0) ? m-2 : 0;
  k2 = (l+m < l-2) ? l+m : l-2;
  for (k = k1; k<k2+1; ++k) {
    wignerd += pow((-1),k)*sqrt(fac(l+m)*fac(l-m)*fac(l+2)*fac(l-2))
      *pow(Kokkos::cos(theta/2.0),2*l+m-2-2*k)*pow(Kokkos::sin(theta/2.0),2*k+2-m)
      /(fac(l+m-k)*fac(l-2-k)*fac(k)*fac(k+2-m));
  }
  *ylmR = sqrt((2*l+1)/(4*M_PI))*wignerd*Kokkos::cos(m*phi);
  *ylmI = sqrt((2*l+1)/(4*M_PI))*wignerd*Kokkos::sin(m*phi);
}
int LmIndex(int l,int m) {
    return l*l+m+l-4;
}

//----------------------------------------------------------------------------------------
//! \fn void Z4c::CartoonWeylToSphere()
//! \brief 2D Cartoon (M2e B3): interpolate u_weyl (re, im r psi4) to the physical-frame
//! sphere. 0 at points on other ranks. u_weyl's axis ghosts must be filled.

template <int NGHOST>
void Z4c::CartoonWeylToSphere(MeshBlockPack *pmbp, GaussLegendreGrid *grid,
                              DvceArray2D<Real> vals) {
  const RegionIndcs indcs = pmbp->pmesh->mb_indcs;
  auto size = pmbp->pmb->mb_size;
  const int nmb = pmbp->nmb_thispack;
  const Real x3plane = 0.5*(pmbp->pmesh->mesh_size.x3min + pmbp->pmesh->mesh_size.x3max);
  auto u = u_weyl;
  auto pos = grid->cart_pos;
  par_for("cartoon_weyl2sph", DevExeSpace(), 0, grid->nangles-1,
  KOKKOS_LAMBDA(const int p) {
    Real v[2] = {0.0, 0.0};
    CartoonScalarPoint<NGHOST>(u, 2, indcs, size, nmb, x3plane, pos.d_view(p,0),
                               pos.d_view(p,1), pos.d_view(p,2), v);
    vals(p,0) = v[0];
    vals(p,1) = v[1];
  });
}

//----------------------------------------------------------------------------------------
//! \fn void Z4c::CartoonWaveModes()
//! \brief 2D Cartoon (M2e B3): r psi4 modes on sphere g. Z4cWeyl's tetrad and the
//! harmonics share the polar axis physical z = mesh x2, so psi4 is an axisymmetric
//! scalar. ntheta Gauss-Legendre x 2 ntheta uniform phi points integrate products of
//! l <= 8 harmonics exactly, so the m != 0 modes vanish to round-off.

void Z4c::CartoonWaveModes(MeshBlockPack *pmbp, int g, int lmax, Real *modes) {
  GaussLegendreGrid *grid = cartoon_spheres[g].get();
  const int nang = grid->nangles;
  const int nmodes = LmIndex(lmax, lmax) + 1;
  if (cartoon_ylm.empty()) {
    cartoon_ylm.resize(2*static_cast<size_t>(nmodes)*nang);
    size_t c = 0;
    for (int l = 2; l <= lmax; ++l) {
      for (int m = -l; m <= l; ++m) {
        for (int p = 0; p < nang; ++p) {
          Real yr, yi;
          swsh(&yr, &yi, l, m, grid->polar_pos.h_view(p,0), grid->polar_pos.h_view(p,1));
          cartoon_ylm[c++] = grid->int_weights.h_view(p)*yr;
          cartoon_ylm[c++] = -grid->int_weights.h_view(p)*yi;
        }
      }
    }
  }

  DvceArray2D<Real> vals("cartoon_weyl_sphere", nang, 2);
  switch (pmbp->pmesh->mb_indcs.ng) {
    case 2: CartoonWeylToSphere<2>(pmbp, grid, vals); break;
    case 3: CartoonWeylToSphere<3>(pmbp, grid, vals); break;
    case 4: CartoonWeylToSphere<4>(pmbp, grid, vals); break;
  }
  auto hv = Kokkos::create_mirror_view_and_copy(HostMemSpace(), vals);

  size_t c = 0;
  for (int n = 0; n < nmodes; ++n) {
    Real re = 0.0, im = 0.0;
    for (int p = 0; p < nang; ++p) {
      const Real yr = cartoon_ylm[c++], yi = cartoon_ylm[c++];
      re += hv(p,0)*yr - hv(p,1)*yi;
      im += hv(p,0)*yi + hv(p,1)*yr;
    }
    modes[2*n] = re;
    modes[2*n+1] = im;
  }
}

//----------------------------------------------------------------------------------------
// \!fn void Z4c::Z4cWeyl(MeshBlockPack *pmbp)
// \brief compute the weyl scalars given the adm variables and matter state
//
// This function operates only on the interior points of the MeshBlock
void Z4c::WaveExtr(MeshBlockPack *pmbp) {
  // Spherical Grid for user-defined history
  auto &grids = pmbp->pz4c->spherical_grids;
  auto &u_weyl = pmbp->pz4c->u_weyl;
  auto &psi_out = pmbp->pz4c->psi_out;

  // 2D Cartoon (M2e B3): Gauss-Legendre spheres
  const bool cartoon = IsCartoon();

  // number of radii
  int nradii = cartoon ? cartoon_spheres.size() : grids.size();

  // maximum l; TODO(@hzhu): read in from input file
  int lmax = 8;
  // bool bitant = false;

  Real ylmR,ylmI;
  int count = 0;
  if (cartoon) {
    // m = 0, spin weight -2: psi4 = rho^2 F(rho^2, z) is even across the axis (both
    // parts). The other ghosts come from the u_weyl exchange.
    CartoonParity even;
    for (int n = 0; n < kCartoonMaxVar; ++n) even.p[n] = 1;
    CartoonAxisBC(pmbp, u_weyl, even);
  }
  for (int g=0; g<nradii; ++g) {
    if (cartoon) {
      CartoonWaveModes(pmbp, g, lmax, &psi_out[count]);
      count += 2*(LmIndex(lmax, lmax) + 1);
      continue;
    }
    // Interpolate Weyl scalars to the surface
    grids[g]->InterpolateToSphere(2, u_weyl);
    for (int l = 2; l < lmax+1; ++l) {
      for (int m = -l; m < l+1 ; ++m) {
        Real psilmR = 0.0;
        Real psilmI = 0.0;
          for (int ip = 0; ip < grids[g]->nangles; ++ip) {
            Real theta = grids[g]->polar_pos.h_view(ip,0);
            Real phi = grids[g]->polar_pos.h_view(ip,1);
            Real datareal = grids[g]->interp_vals.h_view(ip,0);
            Real dataim = grids[g]->interp_vals.h_view(ip,1);
            Real weight = grids[g]->solid_angles.h_view(ip);
            swsh(&ylmR,&ylmI,l,m,theta,phi);
            // The spherical harmonics transform as
            // Y^s_{l m}( Pi-th, ph ) = (-1)^{l+s} Y^s_{l -m}(th, ph)
            // but the PoisitionPolar function returns theta \in [0,\pi],
            // so these are correct for bitant.
            // With bitant, under reflection the imaginary part of
            // the weyl scalar should pick a - sign,
            // which is accounted for here.
            // Real bitant_z_fac = (bitant && theta > M_PI/2) ? -1 : 1;
            psilmR += weight*(datareal*ylmR + dataim*ylmI);
            psilmI += weight*(dataim*ylmR - datareal*ylmI);
          }
        psi_out[count++] = psilmR;
        psi_out[count++] = psilmI;
      }
    }
  }

  // write output
  #if MPI_PARALLEL_ENABLED
  if (0 == global_variable::my_rank) {
    MPI_Reduce(MPI_IN_PLACE, psi_out, count, MPI_ATHENA_REAL, MPI_SUM, 0, MPI_COMM_WORLD);
  } else {
    MPI_Reduce(psi_out, psi_out, count, MPI_ATHENA_REAL, MPI_SUM, 0, MPI_COMM_WORLD);
  }
  #endif

  if (0 == global_variable::my_rank) {
    int idx = 0;
    for (int g=0; g<nradii; ++g) {
      // Output file names
      std::string filename = "waveforms/rpsi4_real_";
      std::string filename2 = "waveforms/rpsi4_imag_";
      std::stringstream strObj;
      strObj << std::setfill('0') << std::setw(4)
             << (cartoon ? cartoon_spheres[g]->radius : grids[g]->radius);
      filename += strObj.str();
      filename += ".txt";
      filename2 += strObj.str();
      filename2 += ".txt";

      // Check if the file already exists
      std::ifstream fileCheck(filename);
      bool fileExists = fileCheck.good();
      fileCheck.close();
      std::ifstream fileCheck2(filename2);
      bool fileExists2 = fileCheck2.good();
      fileCheck2.close();


      // If the file doesn't exist, create it
      if (!fileExists) {
        std::ofstream createFile(filename);
        createFile.close();

        // Open a file stream for writing header
        std::ofstream outFile;
        // append mode
        outFile.open(filename, std::ios::out | std::ios::app);
        // first append time
        outFile << "# 1:time" << "\t";
        // append waveform
        int a = 2;
        for (int l = 2; l < lmax+1; ++l) {
          for (int m = -l; m < l+1 ; ++m) {
            outFile << std::to_string(a)+":"+std::to_string(l)+std::to_string(m) << '\t';
            a++;
          }
        }
        outFile << '\n';

        // Close the file stream
        outFile.close();
      }
      if (!fileExists2) {
        std::ofstream createFile(filename2);
        createFile.close();

        // Open a file stream for writing header
        std::ofstream outFile;
        // append mode
        outFile.open(filename2, std::ios::out | std::ios::app);
        // first append time
        outFile << "# 1:time" << "\t";
        // append waveform
        int a = 2;
        for (int l = 2; l < lmax+1; ++l) {
          for (int m = -l; m < l+1 ; ++m) {
            outFile << std::to_string(a)+":"+std::to_string(l)+std::to_string(m) << '\t';
            a++;
          }
        }
        outFile << '\n';

        // Close the file stream
        outFile.close();
      }
      // Open a file stream for writing header
      std::ofstream outFile;
      std::ofstream outFile2;

      // append mode
      outFile.open(filename, std::ios::out | std::ios::app);
      outFile2.open(filename2, std::ios::out | std::ios::app);

      // first append time, at full double precision (D-034, %.17g)
      outFile << std::setprecision(17) << pmbp->pmesh->time << "\t";
      outFile2 << std::setprecision(17) << pmbp->pmesh->time << "\t";

      // append waveform
      for (int l = 2; l < lmax+1; ++l) {
        for (int m = -l; m < l+1 ; ++m) {
          outFile << std::setprecision(15) << psi_out[idx++] << '\t';
          outFile2 << std::setprecision(15) << psi_out[idx++] << '\t';
        }
      }
      outFile << '\n';
      outFile2 << '\n';

      // Close the file stream
      outFile.close();
      outFile2.close();
    }
  }
}


}  // namespace z4c
