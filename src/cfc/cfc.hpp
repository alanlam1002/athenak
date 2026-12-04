#ifndef CFC_CFC_HPP_
#define CFC_CFC_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file cfc.hpp
//! \brief CFC: conformally-flat-condition (XCFC) metric solver (Cheong et al. 2021,
//! arXiv:2012.07322, sec. 2.6).
//!
//! Unlike gravity::Gravity, CFC queues its steps into the shared NumericalRelativity
//! task graph (QueueCFCTasks()) instead of calling Driver::Execute() directly, since
//! its solve must interleave with dyn_grmhd's hydro update and share a single con2prim
//! call with it. Matter sources are built from MeshBlockPack::pmhd->u0/w0 directly, not
//! MeshBlockPack::ptmunu (only populated when z4c is active). Output metric is written
//! into MeshBlockPack::padm->u_adm.
//!
//! Fields differentiated by cfc_reconstruct.cpp need a full mesh-NGHOST-deep ghost
//! exchange after each multigrid solve, since a solver's own ghost width (ngh_) is
//! generally shallower -- each gets one MeshBoundaryValuesCC Rest->Send->Recv->Prolong
//! round (mirrors z4c::Z4c::pbval_u/coarse_u0).

// Athenak headers
#include "../athena.hpp"
#include "../athena_tensor.hpp"
#include "../mesh/meshblock_pack.hpp"
#include "../parameter_input.hpp"
#include "../tasklist/task_list.hpp"
#include "../bvals/bvals.hpp"
#include "mg_cfc_vector_poisson.hpp"
#include "mg_cfc_conformal_factor.hpp"
#include "mg_cfc_lapse.hpp"
#include <memory>
#include <vector>

class MeshBlockPack;
class ParameterInput;
class Driver;
class MeshBoundaryValuesCC;

namespace cfc {
// <cfc> si_jump_diag (R-287): the solve-time jump reductions. Fields f: 0 psi, 1 alpha psi,
// 2 |beta|, 3 |K| = |Ahat_solved|/psi^2; variants v: 0 extrapolated, 1 held. Sums: per (v,f)
// w|J| in the nested bands rho >= 0.5 / 0.1 / 0.01 si_jump_rhoc, then the band weights w = rho dV,
// then w|H_new| per f in the widest band (scale). Max: per (v,f) over the widest band and over
// r_BH < si_jump_rhole. Jumps are >= 0, so a Sum reducer whose += is max works with identity 0.
constexpr int kSjNF = 4, kSjNV = 2, kSjNB = 3;
constexpr int kSjNS = kSjNV*kSjNF*kSjNB + kSjNB + kSjNF, kSjNM = kSjNV*kSjNF*2;
struct SjMax {
  Real a[kSjNM];
  KOKKOS_INLINE_FUNCTION SjMax() { for (int i = 0; i < kSjNM; ++i) a[i] = 0.0; }
  KOKKOS_INLINE_FUNCTION SjMax(const SjMax &r) { for (int i = 0; i < kSjNM; ++i) a[i] = r.a[i]; }
  KOKKOS_INLINE_FUNCTION SjMax& operator+=(const SjMax &r) {
    for (int i = 0; i < kSjNM; ++i) a[i] = (r.a[i] > a[i]) ? r.a[i] : a[i];
    return *this;
  }
  KOKKOS_INLINE_FUNCTION void operator+=(const volatile SjMax &r) volatile {
    for (int i = 0; i < kSjNM; ++i) a[i] = (r.a[i] > a[i]) ? r.a[i] : a[i];
  }
};
}  // namespace cfc
namespace array_sum { typedef array_type<Real, cfc::kSjNS> SjSum; }
namespace Kokkos {
template<> struct reduction_identity<array_sum::SjSum> {
  KOKKOS_FORCEINLINE_FUNCTION static array_sum::SjSum sum() { return array_sum::SjSum(); }
};
template<> struct reduction_identity<cfc::SjMax> {
  KOKKOS_FORCEINLINE_FUNCTION static cfc::SjMax sum() { return cfc::SjMax(); }
};
}  // namespace Kokkos
namespace cfc {

struct KerrTable;  // kerr_background.hpp
class MGKerrScalarDriver;  // mg_kerr_scalar.hpp
class MGKerrVectorDriver;  // mg_kerr_vector.hpp
class KerrShibCommon;      // kerr_shibata.hpp (K-019)
class KerrShibataSolver;   // kerr_shibata.hpp (K-019)

class CFC {
 public:
  CFC(MeshBlockPack *pmbp, ParameterInput *pin);
  ~CFC();

  MeshBlockPack *pmy_pack;

  // Intermediate fields on the finest mesh grid. Vector/tensor quantities are
  // AthenaTensor views (as in z4c/adm) shallow-sliced from an underlying "u_*"
  // storage array; scalars are plain DvceArray5D<Real>. All sized at mesh-NGHOST
  // depth (nmb, ncomp, nx3+2*ng, nx2+2*ng, nx1+2*ng).

  DvceArray5D<Real> u_beta;
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> beta_u;   // beta^i, shift vector

  DvceArray5D<Real> u_adual;
  AthenaTensor<Real, TensorSymm::SYM2, 3, 2> a_dd;     // Adual^ij (eq. 76)

  DvceArray5D<Real> a_sq;   // Ahat^2 = f_ik f_jl Adual^kl Adual^ij

  // Analytic stationary BH "trumpet" background (CFC_PUNCTURE_TDE_PLAN.md Sec 3.2/3.6,
  // cfc_puncture.hpp). Time-independent (puncture fixed at x=0) -- populated once by
  // FillPunctureBackground(), at construction and again after every AMR regrid (mirrors
  // cfc_puncture arrays, same "analytic, cheap to just recompute" treatment
  // ReinitializeMetricForAMR already gives every other CFC-owned field); never touched
  // in the per-stage solve. Gated by <cfc> puncture_enabled_ (default false), but
  // u_psi0/u_alpha0_psi0/u_a0dual/a0_sq are always allocated (same AMR headroom as
  // every other CFC array) and filled with the exact flat-space values (psi0=1,
  // alpha0*psi0=1, Ahat0_ij=0, Ahat0^2=0) when disabled, since cfc_reconstruct.cpp/
  // cfc.cpp/mg_cfc_lapse.cpp/mg_cfc_conformal_factor.cpp now read them unconditionally
  // (Sec 5 Phase A items 3, 5, 6) -- every existing non-TDE run is a bit-for-bit no-op.
  // beta0_u/grad_ap6_0, like psi0/alpha0_psi0/a0_dd/a0_sq above, are always allocated
  // and read unconditionally every stage (AssembleLapseShiftK, BuildShiftSourceImpl --
  // Sec 5 Phase A item 7), filled with the flat-space defaults (beta0=0, grad_ap6_0=0)
  // when puncture_enabled_ is false.
  DvceArray5D<Real> u_psi0;          // psi0
  DvceArray5D<Real> u_alpha0_psi0;   // alpha0*psi0 (the product, matching how
                                     // delta_alpha_psi stores alpha*psi -- see Sec 3.3)
  DvceArray5D<Real> u_beta0;
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> beta0_u;   // beta0^i

  DvceArray5D<Real> u_a0dual;
  AthenaTensor<Real, TensorSymm::SYM2, 3, 2> a0_dd;     // Ahat0_ij, packed like a_dd

  DvceArray5D<Real> a0_sq;   // Ahat0_ij*Ahat0^ij

  // Shift-source ingredient grad_ap6_0^i = D_i(alpha0*psi0^-6) (Sec 3.9), the *bare*
  // closed-form gradient from TrumpetBackground's dpsi0/dalpha0 outputs (NOT contracted
  // with Ahat0^ij -- that contraction cancels out of the final shift residual, Sec 3.9).
  // Consumed by BuildShiftSourceImpl's "2*Ahats^ij*D_j(alpha0*psi0^-6)" term (Sec 5
  // Phase A item 7).
  DvceArray5D<Real> u_grad_ap6_0;
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> grad_ap6_0;

  // <cfc> puncture_enabled (default false): opt-in switch for the trumpet background
  // above. <cfc> puncture_mass (default 1.0): the BH mass M_BH the background is built
  // for -- see cfc.cpp's constructor for both.
  bool puncture_enabled_;
  Real puncture_mass_;
  // x_BH of the last FillPunctureBackground (u_psi0/u_alpha0_psi0/beta0_u are centred on
  // it): <dyn_grmhd> metric_terms evaluates the face background about the same point
  Real bg_xbh_[3] = {0.0, 0.0, 0.0};
  // <cfc> alpha_floor (default 0.0): lower clamp on adm.alpha (AssembleLapseShiftK)
  // so the fluid update never sees a negative lapse. See DEVELOPMENT.md item 59.
  Real alpha_floor_;

  // <cfc> residual_scale (R-140 item 6, D7): the hydro sees psi0 + f*delta_psi etc., the
  // solves are unchanged. f = residual_scale (constant), or a C^1 smoothstep from
  // residual_scale_f0 (default 1) at residual_scale_t0 to residual_scale_f1 at
  // residual_scale_t1. No key = off (f = 1, bitwise-neutral: the scaled kernels never
  // run while f == 1). f == 0 skips the four multigrid solves: background only.
  bool rs_on_ = false;
  // <cfc> mg_regrid_norm = max (R-218 item 1; default off = absent): the post-regrid re-solve
  // (ReinitializeMetricForAMR: X, psi, alpha_psi, beta) converges on the max norm to
  // <cfc> mg_regrid_threshold (default 1e-7, absolute); every other solve keeps the run's setting
  bool regrid_max_ = false;
  bool shock_flags_off_ = false;   // <mhd> dual_energy_shock_flags = false (R-260)
  Real regrid_thr_ = 1.0e-7;
  bool rs_ramp_ = false;
  Real rs_const_ = 1.0, rs_f0_ = 1.0, rs_f1_ = 1.0, rs_t0_ = 0.0, rs_t1_ = 0.0;
  int rs_log_ = 0;           // <cfc> residual_scale_log_interval (cycles; 0 = no log)
  Real rs_f_ = 1.0;          // f of the state the current stage's CFC tasks see
  bool rs_bg_only_ = false;  // rs_f_ == 0: skip the MG solves
  // S5 (R-255 item 1, C-217): the automatic CFC phase-out. <cfc> phaseout_time T_ph > 0
  // (needs frame_track_rel > 0 and frame_lost_lambda > 0; exclusive with residual_scale*):
  // armed once the lost-star switch has fired AND its ramp is complete (fc_mode_ == 2 and
  // t >= t_sw + frame_ramp_time), so a self-bound remnant never phases out. Optional guard
  // <cfc> phaseout_selfgrav_frac F > 0: the mass share of gas (rho > frame_track_rel_floor,
  // r_BH >= 6) with rho > rho_tid(r_BH) = 3 M_BH/(4 pi r_BH^3) must stay below F
  // continuously for phaseout_guard_time (default 20) -- a global reduction (MPI_Allreduce
  // SUM + MPI_Bcast from rank 0), evaluated only while armed and not fired. On firing at
  // t_f: the residual_scale ramp f: 1 -> 0 (C^1) over [t_f, t_f + T_ph]; f = 0 afterwards
  // (the multigrid solves are skipped: background only). State (fired, t_f, the guard's
  // start) is stored in restarts when the option is on.
  Real ph_T_ = 0.0, ph_sg_frac_ = 0.0, ph_guard_T_ = 20.0, ph_guard_t0_ = -1.0;
  bool ph_fired_ = false;
  Real ph_sg_share_ = 0.0;   // the last guard measurement
  void MeasureSelfGravShare(Real *share);
  Real ResidualScale(Real t) const;
  void SetResidualScale(Real t, int stage, bool last_stage);
  void AssemblePsiMetric(bool with_ghosts);

  // Running totals of what excision has removed from the grid over the whole run.
  // accreted_mass_ is ADM-weighted (int psi^5 E dV) and is what Step 3 hands to
  // puncture_mass_; accreted_mom_ is a DIAGNOSTIC only -- the puncture is fixed at
  // the origin and non-spinning by design, so the swallowed momentum is discarded,
  // and this records how much recoil that neglects.
  Real accreted_mass_ = 0.0;
  Real accreted_mom_[3] = {0.0, 0.0, 0.0};
  // Per-RK-stage excision removals, [stage][{dM_adm, dPx, dPy, dPz, dM_raw}].  Drained
  // once per stage and combined on the last stage with the RK propagation weights
  // w_s = prod_{j>s} gam0_j -- summing them raw over-counts by ~2x, because the SSP-RK
  // u1 register re-injects matter a previous stage already excised.  See
  // AccreteExcisedMass and item 60.  Sized for Driver::gam0[4], the max stage count.
  Real stage_tally_[4][5] = {};
  // <cfc> accrete_to_puncture (default true when puncture_enabled): actually grow
  // M_BH by the swallowed energy.  Set false to keep the tally as a pure diagnostic,
  // which is how the psi^5-vs-psi^6 weighting A/B is run.
  bool accrete_to_puncture_;
  bool freeze_puncture_mass_ = false;   // <cfc> freeze_puncture_mass (R-155 item 2)
  Real puncture_mass_init_ = 0.0;  // for reporting M_BH growth

  // ADM-mass surface integral (<cfc> adm_mass_r0, adm_mass_r1, ... ; adm_mass_dr,
  // adm_mass_nlev).  The INDEPENDENT check that mass handed to the puncture actually
  // shows up in the spacetime: everything else (the excision tally, M_BH itself) is
  // internal bookkeeping that could be self-consistently wrong.
  std::vector<Real> adm_mass_radii_;
  Real adm_mass_dr_ = 1.0;
  int  adm_mass_nlev_ = 3;
  // <cfc> adm_mass_center = origin (default) | com.  With "com" the extraction spheres
  // are centered on r_com_mass_, the SAME centroid SolveConformalFactor() already hands
  // to MultigridDriver::SetRobinCenter() -- so the diagnostic and the solver agree on
  // where the residual's 1/r falloff is anchored.  Requires puncture_enabled_, since
  // r_com_mass_ is only ever filled on that path.  See ComputeADMMass() for what this
  // does and does not change.
  bool adm_mass_center_com_ = false;
  void ComputeADMMass();
  // Volume-integral counterparts of the ADM surface integral, split into the two
  // sources the Hamiltonian constraint actually has.  Exact identity being tested:
  //     M_res = int(psi^5 E) dV + (1/16pi) int[psi^-7 Ahat^2 - psi0^-7 Ahat0^2] dV
  // The first term is what AccreteExcisedMass hands to the puncture; the second is
  // the extrinsic-curvature energy, which changes when excision removes the matter
  // momentum that sources Ahat and which is currently NOT transferred.  Comparing
  // the sum against M_res both quantifies that omission and validates the surface
  // integral against an independent volume integral.
  void ComputeResidualMassVolume(Real *i_e, Real *i_a);
  void AccreteExcisedMass(Driver *pdriver, int stage);

  // Mass-weighted centroid of pmy_pack->pmhd->u0(IDN), recomputed every
  // SolveConformalFactor() call and reused by SolveLapse() the same stage (Sec 3.10
  // item 1/Sec 5 Phase A item 8a) -- psi and alpha*psi share this one centroid since
  // both have the same mass-like leading source. Feeds MultigridDriver::
  // SetRobinCenter() so the mg_robin outer BC falls off around the matter, not the
  // fixed coordinate origin the BH puncture sits at. Zero (its constructor default)
  // whenever puncture_enabled_ is false -- ComputeMassCentroid()/SetRobinCenter() are
  // simply never called then, a bit-for-bit no-op.
  Real r_com_mass_[3];

  // Physical-S-squared-weighted centroid of X^i's own source (Sec 3.10 item 2/Sec 5
  // Phase A item 8b), recomputed every SolveVectorPotential() call from cons(IM1+a)
  // undensitized by psi^12 (raw S-tilde_a = psi^6*S_a; squaring it directly would
  // spuriously bias toward the puncture -- must divide out psi^12 before squaring).
  // Feeds MGCFCVectorPoissonDriver::SetMultipoleOrigin() for pmgd_pietax AND the
  // AssembleVectorSource(!for_shift) eta-source xk offset AND
  // ComputeADualFromPotentials's reconstruction cross-term offset -- all three MUST
  // use this same value (Sec 3.10 item 3: shifting only one silently reconstructs
  // the wrong vector field). Deliberately NOT forced equal to r_com_beta_/r_com_mass_
  // -- logged each call as a cheap sanity check only. Zero (constructor default)
  // whenever puncture_enabled_ is false -- ComputeVectorCentroidX()/
  // SetMultipoleOrigin() are simply never called then, a bit-for-bit no-op.
  Real r_com_X_[3];

  // Same idea as r_com_X_, for beta^i's own source -- but weighted by p_src_ as
  // assembled (16*pi*alpha*psi^-6*S-tilde_a + BuildShiftSource's Ahat-gradient term),
  // squared directly with NO psi^12 correction: the matter term's alpha*psi^-6
  // already exactly cancels S-tilde's psi^6 (Sec 3.10 item 2). Computed inside
  // AssembleVectorSource(/*for_shift=*/true), immediately after BuildShiftSource()
  // finishes (not before -- needs the fully-assembled source). Feeds
  // MGCFCVectorPoissonDriver::SetMultipoleOrigin() for pmgd_pietabeta AND that same
  // branch's eta-source xk offset AND ReconstructVectorFromPotentials's cross-term
  // offset. Independent from r_com_X_ by design (item 2: NOT a shared "momentum"
  // proxy) -- do not conflate. Zero whenever puncture_enabled_ is false, same
  // reasoning as r_com_X_.
  Real r_com_beta_[3];

  // Store psi-1 / alpha*psi-1, not the physical field -- this is exactly what the
  // multigrid solve iterates on internally, and avoids losing precision far from
  // the star where the physical value is ~1+tiny. Consumers add 1.0 back at the
  // point of use (AssembleConformalMetric/AssembleLapseShiftK,
  // AssembleVectorSource's for_shift branch, BuildShiftSource,
  // MGCFCLapseDriver::LoadReactionCoefficient).
  DvceArray5D<Real> delta_psi;         // psi - 1
  DvceArray5D<Real> delta_alpha_psi;   // alpha*psi - 1

  // U-tilde = psi^6*U: built directly from the evolved conserved state
  // (pmy_pack->pmhd->u0), not MeshBlockPack::ptmunu -- Tmunu is only populated when
  // z4c is active, but CFC's primary use case has no z4c free evolution.
  DvceArray5D<Real> u_tilde;

  // Persistent scratch (avoids a fresh device allocation every stage).
  DvceArray5D<Real> u_plus_2s;     // SolveLapse: u_tilde + 2*s_tilde
  DvceArray5D<Real> u_alpha_psi6;  // BuildShiftSource: Delta(alpha*psi^-6),
                                   // cancellation-free (Sec 3.7/3.9)

  // Undensitized U = Utilde/sqrt(detg), computed alongside u_tilde using the same
  // g_dd that built the conserved state -- feeds the alternate psi^5 Newton
  // formulation used only by InitializeMetric() (see mg_cfc_conformal_factor.cpp's
  // ConformalFactorRHS). Cheap, so computed unconditionally.
  DvceArray5D<Real> u_raw;

  DvceArray5D<Real> u_stilde;
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> s_tilde_d;  // S-tilde_i = psi^6 S_i

  DvceArray5D<Real> s_tilde;       // S-tilde = psi^6 S (trace of S_ij)

  // Shibata (1999) sec. 3: each vector equation (X^i, beta^i) decomposes into a
  // vector potential P_i (eq. 3.10: Delta P_i = S_i) and scalar eta (eq. 3.11:
  // Delta eta = -S_i x^i). Both are packed into one nvar_=4 array (P_i at channels
  // 0-2, eta at channel 3) and solved together by one MGCFCVectorPoissonDriver::
  // Solve() call -- eta has no dedicated view, read/written as channel 3 of
  // u_p_x/u_p_beta directly. beta^i is reconstructed into beta_u by
  // cfc::ReconstructVectorFromPotentials; X^i is never materialized at all --
  // Adual^ij is computed directly from (P_i, eta) via
  // cfc::ComputeADualFromPotentials (X^i's own definition substituted into and
  // expanded through Adual's formula), which needs no ghost exchange of its own.
  //
  // Unlike u_p_src below, these are solve OUTPUTS that cfc_reconstruct.cpp then
  // differentiates -- sized at mesh-NGHOST depth (not this solver's own shallower
  // ngh_), with their own post-solve MeshBoundaryValuesCC round (pbval_pietax
  // below) before being differentiated. MGCFCVectorPoissonDriver::RetrieveSolution
  // accounts for the size mismatch internally.
  DvceArray5D<Real> u_p_x;                        // ch. 0-2 = P_i, ch. 3 = eta
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> p_x; // P_i view (ch. 0-2 of u_p_x)

  DvceArray5D<Real> u_p_beta;                     // ch. 0-2 = P_i, ch. 3 = eta
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> p_beta;  // P_i view (ch. 0-2 of u_p_beta)

  // P_i/eta's packed right-hand side (S_i at channels 0-2, -S_i.x^i at channel 3),
  // built by AssembleVectorSource() and consumed by LoadPoissonSource(). Read
  // pointwise only (never differentiated or ghost-exchanged), so this stays at
  // this solver's own (shallower) ngh_ depth, unlike u_p_x/u_p_beta above. A raw
  // DvceArray5D<Real>, not an AthenaTensor, since an AthenaTensor's backing
  // storage is a Kokkos::subview result that doesn't bind to
  // MGCFCVectorPoissonDriver::LoadPoissonSource()'s parameter type. Shared
  // sequentially by the X^i and beta^i solves (never needed simultaneously).
  DvceArray5D<Real> u_p_src;
  AthenaTensor<Real, TensorSymm::NONE, 3, 1> p_src; // S_i view (ch. 0-2 of u_p_src)
  int mg_nghost_;  // this solver's own ghost width, cached for index translation

  // Multigrid solvers, one per elliptic equation. pmgd_pietax/pmgd_pietabeta each
  // solve the packed (P_i, eta) system for their Shibata pair in one call.
  MGCFCVectorPoissonDriver *pmgd_pietax;      // solves X^i's packed (P_i, eta)
  MGCFCVectorPoissonDriver *pmgd_pietabeta;   // solves beta^i's packed (P_i, eta)
  MGCFCConformalFactorDriver *pmgd_psi;
  MGCFCLapseDriver *pmgd_alpha;

  // One-shot: seed the very first SolveConformalFactor/SolveLapse call's V-cycle
  // from the pgen's/restart's own ADM data (padm->adm.psi4/alpha) instead of a cold
  // zero start. Left false thereafter (natural multigrid warm start from the
  // previous stage/cycle).
  bool psi_seeded_ = false;
  bool alpha_psi_seeded_ = false;
  // restart_state: the seed flags as the restarted run left them (AccreteExcisedMass
  // clears them at the end of a step that accreted, so the next step's first solves
  // re-seed from adm); read in the constructor, applied by LoadRestartState
  bool rst_psi_seeded_ = true, rst_alpha_psi_seeded_ = true;
  // K-005 B2: the restart carries the Kerr drivers' finest u (restart_kerr_mg)
  bool rst_kerr_mg_ = false;

  // InitializeMetric()'s X^i/psi fixed-point-iteration controls.
  int cfc_init_iter_max_;
  int cfc_init_mg_max_vcycles_;   // <cfc> init_mg_max_vcycles (R-275 item 6; default 40)
  Real cfc_init_tol_;
  bool cfc_init_verbose_;
  // Under-relaxation for InitializeMetric()'s outer Picard loop (1.0 = none).
  // Needed when that loop itself oscillates/diverges for compact stars -- a
  // separate failure mode from cfc_init_use_psi5_'s own divergence below.
  Real cfc_init_omega_;

  // <cfc> init_use_psi5_source (default true): InitializeMetric()'s
  // SolveConformalFactor() uses the self-consistent U_raw*psi^5 Newton
  // formulation instead of Utilde*psi^-1 (see mg_cfc_conformal_factor.cpp's
  // ConformalFactorRHS). Converges much faster for most stars but diverges to
  // NaN for very compact ones, which must set this false explicitly. Never
  // affects the per-stage CFC_SolvePsi task (always Utilde*psi^-1). Mutually
  // incompatible with cfc_init_freeze_conserved_ below -- see cfc.cpp's
  // constructor for the mutual-exclusivity enforcement.
  bool cfc_init_use_psi5_;

  // <cfc> init_freeze_conserved (default false): InitializeMetric() calls
  // RunXPsiSolvePass() once instead of Picard-iterating it -- Utilde/S-tilde_i
  // built once from the pgen's initial guess and held fixed ("one CFC step",
  // no outer loop). Its resulting metric's implied primitives may not exactly
  // match the pgen's originals, the same tradeoff every per-stage CFC_SolvePsi
  // call already lives with.
  bool cfc_init_freeze_conserved_;

  // <cfc> solve_interval (default 0 = every substage every cycle). >=1 solves
  // only on the last substage of every Nth cycle, reusing the previous solve
  // otherwise (padm->adm/psi/alpha_psi/beta are read-only downstream). Ported
  // from ~/athenak_cfc; see DEVELOPMENT.md item 6.
  int cfc_solve_interval_;
  // <cfc> solve_interval_refill_bg (default false = the stages without a solve keep the
  // whole metric: background, puncture position and solved residual). true (LTS K0, K3's
  // design): on every RK stage that skips the solves (stage >= 1, solve_interval >= 1)
  // the analytic background, the moving puncture included, is refilled at StageTime(stage)
  // and adm is re-assembled from it plus the HELD solved residual: delta_psi,
  // delta_alpha_psi, beta_u (the solved shift, from the beta potentials) and
  // a_dd - a0_dd (Ahat's solved part, re-anchored on the new Ahat0), at the residual_scale
  // f of the last solve; then u_adm's ghost exchange, as after a solve. Before the first
  // assembly of a run segment (restart, solve_interval > 1) the held fields are not set:
  // the stage falls back to the old behaviour.
  bool si_refill_bg_ = false;
  bool si_refill_ready_ = false;     // a solve/assembly has set the held fields
  // true on a stage >= 1 that skips the solves and refills (the option on and ready)
  // R-282 / C-274 (wip/trace-held): the cadence gate, read-only, for <dyn_grmhd> trace_diag_held's
  // per-stage solve flag (the rank-0 cadence notice may print from here first; no state change)
  bool SolveThisStage(Driver *pdriver, int stage) const { return DoSolveThisStage(pdriver, stage); }
  bool RefillThisStage(Driver *pdriver, int stage) const {
    return si_refill_bg_ && si_refill_ready_ && stage >= 1 &&
           !DoSolveThisStage(pdriver, stage);
  }
  // the refill itself: background at t, Ahat re-anchored, the conformal metric (ghosts
  // included, from the held, exchanged delta_psi) -- before this stage's C2P
  void RefillHeldResidual(Real t);
  // <cfc> solve_interval_extrap (RL-045 / K0'; default 0 = the plain hold above; read only
  // if present; needs solve_interval_refill_bg): 1 = on the refill stages the held residual
  // H = (delta_psi, delta_alpha_psi, beta_u, a_dd - a0_dd) is extrapolated linearly in time,
  // H(t) = H_anc + (t - t_anc) Hdot, from the anchor H_anc (the last solve, at t_anc) and the
  // rate Hdot = (H_anc - H_prev)/(t_anc - t_prev) of the last two regular solves. A regrid's
  // re-solve (RunLapseShiftAssemblePass) becomes the new anchor and keeps Hdot, which the
  // AMR transfer carries (u_hdot, prolonged/restricted like padm->u_adm). Until a rate
  // exists (the run's or segment's first two solves; no restart state) the plain hold.
  int si_extrap_ = 0;
  // C-288 (user 2026-11-27): MeshBlocks a regrid creates (refined or derefined) get Hdot = 0, so they
  // use the plain hold until their next regular solve rate (anchored on the regrid's re-solve on the
  // new mesh); a rate prolonged from the parent next to the puncture made |K| jumps of 2e-3..8e-3.
  // <cfc> solve_interval_extrap_carry = true (read only if present) keeps the old carry-over.
  bool si_extrap_carry_ = false;
  int si_n_zeroed_ = 0;   // blocks whose rate a regrid reset (rank-local; SIEXTRAP lines)
  bool si_hanc_ok_ = false, si_hdot_ok_ = false;
  // <cfc> solve_interval_extrap_restart (R-289/C-292, user 2026-11-28; port of the LTS pair's K3-4,
  // L-046/L-051; default false, read only if present; needs solve_interval_extrap = 1): the restart
  // carries the extrapolation's anchor and rate (u_hanc, u_hdot, t_anc, the flags) and the live
  // u_beta/u_adual, so a restarted run continues bitwise and skips C-284's all-stage first cycle.
  // Not loaded (the first-cycle rule then applies) from a restart without them, or with an R1 embed
  // pending (<job> restart_embed_fill without restart_embed_done: the embed re-solves on a new mesh).
  bool si_rst_hist_ = false, si_hist_loaded_ = false;
  bool rst_si_hanc_ok_ = false, rst_si_hdot_ok_ = false;
  Real rst_si_t_anc_ = 0.0;
  // the background's last fill position (bg_xbh_): the end-of-cycle mass update refills the
  // background at pmesh->time (the step's start; the puncture-mass update at the end of the last stage), which the next
  // cycle's stage 1 reads; a restart refills it there (C-292 c326) instead of at the restart time
  Real rst_si_bgx_[3] = {0.0, 0.0, 0.0};
  bool rst_si_bg_ok_ = false;
  int si_n_apply_ = 0, si_n_rate_ = 0, si_n_anchor_ = 0;   // counts (rank-0 SIEXTRAP lines)
  Real si_t_anc_ = 0.0;
  static constexpr int kSiH = 11;   // 0 dpsi, 1 dalpha_psi, 2-4 beta_u, 5-10 adual - a0dual
  DvceArray5D<Real> u_hanc, u_hdot, coarse_u_hdot;
  void SiExtrapOnSolve(Real t, bool keep_rate);   // after a solve: rate (unless keep_rate), anchor
  void SiExtrapApply(Real t);                     // a refill stage: H(t) into the live fields
  // <cfc> si_jump_diag (R-287; default false, read only if present; diagnostic, reads only): at
  // each regular solve with a rate, before the anchor moves, the jump between the freshly solved
  // residual and (v=0) the extrapolation H_anc + (t - t_anc) Hdot, (v=1) the hold H_anc; rank-0
  // SIJUMP lines. si_jump_rhoc (3.24e-4) sets the bands, si_jump_rhole (10) the hole's radius.
  bool si_jump_ = false;
  Real si_jump_rhoc_ = 3.24e-4, si_jump_rhole_ = 10.0;
  void SiJumpDiag(Real t);

  // Comoving gauge (DEVELOPMENT.md item 68): x' = x - xi(t) with the slicing
  // unchanged, i.e. a spatially uniform xidot^i(t) added to the shift that the fluid
  // sees (adm.beta_u), never to the solved beta_u. <cfc> frame_vel1/2/3 and
  // frame_accel1/2/3 (default 0): xidot(t) = frame_vel + frame_accel*t, so
  // xi(t) = frame_vel*t + frame_accel*t^2/2 (xi(0) = 0). The value currently inside
  // adm.beta_u is padm->frame_vel_u.
  Real frame_vel0_[3], frame_accel_[3];
  bool puncture_moving_ = false;    // <cfc> puncture_moving (Phase 2 M1)
  Real xbh0_[3] = {0.0, 0.0, 0.0};  // <cfc> puncture_x1/2/3: x_BH at t = 0
  bool frame_enabled_;
  bool frame_assembled_;   // padm->frame_vel_u reflects adm.beta_u (false until the
                           // first assembly; on a restart the rst's adm.beta_u is
                           // taken to hold xidot(time), see ApplyFrameShiftUpdate)

  // Phase 2 M2 (research R-039/R-040 item 4; COMOVING_GAUGE_DESIGN.md §2.3):
  // <cfc> frame_controller = true replaces the analytic xidot(t) with a per-step
  // controller. xidot is held fixed over each step and xi is integrated,
  // xi(t) = fc_xi_ + fc_xd_*(t - fc_t_), so the moving puncture and every other
  // FrameDisp/FrameVel user see a continuous xi. Once per step (last RK stage) the
  // tracked gas -- rest mass with rho > frame_track_rho within frame_track_radius of the
  // target point x'_tgt on the grid -- gives its grid velocity V' = alpha u^i/W - beta^i
  // and centroid x'_c, and
  //   xidot_new = V_BH + a*dt + (x'_c - x'_tgt)/frame_tau_x,  V_BH = V' + xidot_old,
  // where a is V_BH's finite-difference rate low-passed over frame_tau_a (the
  // feed-forward). Tracking within a radius of the target keeps the controller on the
  // clump pinned there (the remnant after periapsis), not on the debris centroid.
  // xidot(0) = V_BH of the tracked gas after InitializeMetric (= alpha v - beta). State
  // is written to the restart's parameter copy (SaveFrameState).
  bool frame_ctrl_ = false;
  Real fc_t_ = 0.0;                       // time at which fc_xi_ holds
  Real fc_xi_[3] = {0.0, 0.0, 0.0};
  Real fc_xd_[3] = {0.0, 0.0, 0.0};       // xidot over the current step
  Real fc_tgt_[3] = {0.0, 0.0, 0.0};      // x'_tgt
  bool fc_tgt_given_ = false;             // <cfc> frame_target_x* set
  Real fc_vprev_[3] = {0.0, 0.0, 0.0};    // previous V_BH (for the feed-forward)
  Real fc_acc_[3] = {0.0, 0.0, 0.0};      // low-passed dV_BH/dt
  bool fc_init_ = false;                  // controller state valid (set or restored)
  Real fc_rho_thr_, fc_rtrk_, fc_tau_x_, fc_tau_a_;
  Real fc_atm_rho_ = 0.0, fc_atm_gate_ = 0.0;  // initial comoving atmosphere
  Real fc_meas_[5] = {0.0, 0.0, 0.0, 0.0, 0.0};  // last V'(3), tracked mass, |x'_c-tgt|
  // tracked-gas reduction: out = {m, m x', m y', m z', m V'x, m V'y, m V'z}
  void MeasureTracked(Real out[7]);
  // Research R-050 B2 (DEBRIS_REFINEMENT_DESIGN §4): what the controller follows.
  // <cfc> frame_target_mode = remnant (default: the tracked clump, as above) |
  // bound_centroid (mass-weighted centroid and grid velocity of gas with BH-frame
  // E = -u_t - 1 < 0, rho > frame_bound_rho, |x' - x_BH| >= frame_bound_rmin (default 6 M,
  // R-054: both gates must cover the near-BH atmosphere zone's rho_thr and r_s); the
  // commanded xidot is low-passed over frame_tau_a) | ramp (xidot -> 0 linearly over
  // frame_ramp_time from its value at the switch). Automatic switch: in remnant mode,
  // when the tracked mass falls below frame_switch_mass_frac * m_ref (m_ref = the t = 0
  // tracked mass, or <cfc> frame_switch_mref), switch to frame_switch_mode. Default
  // frame_switch_mass_frac = 0 (off), so existing decks are unchanged. Mode, switch time,
  // switch xidot and m_ref are stored in restarts.
  int fc_mode_ = 0;                       // 0 remnant, 1 bound_centroid, 2 ramp
  int fc_switch_mode_ = 1;
  Real fc_switch_frac_ = 0.0;
  Real fc_m0_ = 0.0;                      // m_ref (0: unknown -> no automatic switch)
  Real fc_tsw_ = 0.0;                     // switch time
  Real fc_xdsw_[3] = {0.0, 0.0, 0.0};     // xidot at the switch (ramp start)
  // K-017b (user ruling 2026-11-18): <cfc> frame_floor_follow (default off; read with
  // DoesParameterExist). In ramp mode the tracked measurement keeps running about a target
  // that follows the tracked centroid, and the floors' Eulerian velocity (padm->floor_vel_u,
  // read by the C2P's atmosphere_frame_velocity and the CFL) is the star's BH-frame
  // coordinate velocity <alpha u/W - beta'>_D + xidot; with nothing tracked the last value is
  // held. So the atmosphere keeps moving with the star after the grid stops. State in
  // restarts (frame_ctrl_fvel1..3) only when on. Off: padm->floor_vel_on stays false.
  bool fc_floor_follow_ = false;
  Real fc_fvel_[3] = {0.0, 0.0, 0.0};
  Real fc_ramp_T_ = 50.0;
  Real fc_bound_rho_ = 0.0, fc_bound_rmin_ = 6.0;
  // bound-gas reduction, same layout as MeasureTracked
  void MeasureBound(Real out[7]);
  // R-112 item 4 (the comoving-gauge exit; all default off, so existing decks are
  // unchanged). <cfc> frame_ramp_shape = linear (default) | smoothstep (C^1: xidot =
  // xidot_sw (1 - 3s^2 + 2s^3), s = (t - t_sw)/frame_ramp_time; no jump in xi'' at the
  // ends). Two more switches to ramp mode, checked in remnant and bound_centroid modes
  // (the first to fire wins, with the tracked-mass switch above):
  //   debris approach, <cfc> frame_switch_approach_radius R_trig > 0: the bound gas (the
  //     MeasureBound gates) has min over cells of (r - max(v_in, 0) T_ramp) <= R_trig,
  //     i.e. d_min - v_in T_ramp at each cell (v_in the inward speed relative to the BH),
  //     so the ramp completes before returning gas nears the hole;
  //   accretion onset, <cfc> frame_switch_accretion_rate > 0 (per unit time, in units of
  //     m_ref): the net inflow of gas with rho > frame_bound_rho through the shell
  //     frame_switch_accretion_radius (R_acc, default 6 M) <= r < R_acc +
  //     frame_switch_accretion_shell (default 2 M), sum(D dV v_in)/shell, exceeds it.
  int fc_ramp_shape_ = 0;                 // 0 linear, 1 smoothstep
  Real fc_app_r_ = 0.0, fc_acc_rate_ = 0.0, fc_acc_r_ = 6.0, fc_acc_w_ = 2.0;
  Real fc_exit_[2] = {0.0, 0.0};          // last MeasureExit: approach measure, inflow
  // out = {min (r - max(v_in, 0) T_ramp) over the bound gas, the shell inflow rate}
  void MeasureExit(Real out[2]);
  // R-252 (R-250's proposal, user-approved 2026-11-09): relative tracking and an automatic
  // roll-back to the BH frame. All default off (frame_track_rel = 0: the remnant-mode path
  // above, bitwise; no extra reduction, no extra restart key).
  // <cfc> frame_track_rel f_rel > 0: in remnant mode the tracked set is the interior cells
  //   within fc_rdyn_ of x'_tgt with rho > f_rel rho_max,loc, rho_max,loc = the peak rho
  //   within fc_rdyn_ (MPI_MAX), provided rho_max,loc > frame_track_rel_floor (code units;
  //   else nothing is tracked and xidot is kept, as before). The radius adapts:
  //   fc_rdyn_ = max(frame_track_radius_min (default 3), 2 r_enc), r_enc = the largest
  //   |x' - x'_tgt| over the tracked cells (MPI_MAX), applied from the next step; it starts
  //   at frame_track_radius. frame_track_rho is not used for the tracked set then.
  // <cfc> frame_lost_lambda L > 0 (needs frame_track_rel > 0): Lambda = rho_bar/rho_tid,
  //   rho_bar = sum(rho dV)/sum(dV) over the tracked set (coordinate dV), rho_tid =
  //   3 M_BH/(4 pi r^3), r = |x'_c - x_BH|. When Lambda < L (or nothing is tracked)
  //   continuously for frame_lost_time (default 20), switch to ramp mode (FrameSwitch;
  //   frame_ramp_shape/frame_ramp_time as for the other exits).
  //   Arming (R-252 1(a): near pericentre Lambda ~ beta^-3 dips below 1 in a normal passage):
  //   the switch is armed (latched) once t >= frame_lost_arm_time (default 0) and, with
  //   <cfc> frame_lost_arm_rfac > 0, r >= rfac x the smallest r seen so far (past pericentre);
  //   until then lost_t0 stays reset. Once switched, ramp mode is final (latched).
  // Every input is a global reduction made identical on all ranks (sums: MPI_Allreduce then
  // MPI_Bcast from rank 0, as MeasureTracked; maxima: MPI_Allreduce MPI_MAX, exact), so every
  // rank takes the same decision. fc_rdyn_, fc_lost_t0_, fc_rlo_, fc_armed_ are stored in restarts.
  Real fc_rel_ = 0.0, fc_rel_floor_ = 0.0, fc_rmin_ = 3.0, fc_rdyn_ = 0.0;
  Real fc_lost_lam_ = 0.0, fc_lost_T_ = 20.0, fc_lost_t0_ = -1.0;
  Real fc_arm_t_ = 0.0, fc_arm_rfac_ = 0.0, fc_rlo_ = -1.0;
  bool fc_armed_ = false;
  Real fc_rel_diag_[5] = {0.0, 0.0, 0.0, 0.0, 0.0};   // rho_max,loc, rho_bar, r_enc, r, Lambda
  int fc_rel_log_ = 10, fc_rel_n_ = 0;
  // out = MeasureTracked's 7 sums over the relative set; diag = {rho_max,loc, rho_bar, r_enc}
  void MeasureTrackedRel(Real out[7], Real diag[3]);
  void FrameSwitch(Real t_new, int mode, const char *why);
  void FrameControlStep(Real t_new);

  // Post-multigrid ghost exchange: one MeshBoundaryValuesCC + coarse shadow array
  // per field cfc_reconstruct.cpp differentiates (mirrors z4c::Z4c::pbval_u/
  // coarse_u0; is_z4c=true throughout, reusing z4c's higher-order Lagrange
  // restrict/prolong path -- see cfc.cpp's constructor comment). coarse_* arrays
  // are only sized under SMR/AMR (RestrictCC/ProlongateCC are no-ops otherwise).
  // u_p_x/u_p_beta each get one round covering all 4 packed channels at once.
  MeshBoundaryValuesCC *pbval_pietax;
  MeshBoundaryValuesCC *pbval_psi, *pbval_alpha_psi;
  MeshBoundaryValuesCC *pbval_pietabeta;
  DvceArray5D<Real> coarse_u_pietax;
  DvceArray5D<Real> coarse_psi, coarse_alpha_psi;
  DvceArray5D<Real> coarse_u_pietabeta;

  // AssembleConformalMetric/AssembleLapseShiftK only write padm->u_adm's interior
  // (unlike z4c's Z4cToADM, which fills the full ghost-inclusive extent) -- without
  // this round, u_adm's ghosts stay at their t=0 pgen value forever, silently wrong
  // at inter-MeshBlock boundaries in any multi-MeshBlock run. One combined round
  // for the whole u_adm array (g_dd, vK_dd, psi4, alpha, beta_u -- CFC never runs
  // with z4c active, so no channel aliases into a z4c-owned array), run once per
  // stage right after CFC_AssembleFinal. Unlike the coarse_* buffers above, this
  // reuses padm->coarse_u_adm directly (same nmb/nccells sizing, adm.cpp:57-67)
  // rather than keeping a second, redundant CFC-owned copy -- padm->coarse_u_adm
  // is already the buffer the generic AMR regrid pipeline (mesh_refinement.cpp/
  // load_balance.cpp) expects, and RestADMTask fully refreshes it via RestrictCC
  // at the start of every stage, so there's no staleness risk from the two use
  // sites (per-stage ghost exchange vs. regrid transfer) sharing one array.
  MeshBoundaryValuesCC *pbval_adm;

  // Queues this module's tasks into the shared NumericalRelativity task graph
  // (mirrors dyngr::DynGRMHD::QueueDynGRMHDTasks()/z4c::Z4c::QueueZ4cTasks()).
  // Called once, from NumericalRelativity::AssembleNumericalRelativityTasks(), not
  // from Driver::Execute() directly (unlike gravity::Gravity), since CFC's steps
  // must interleave with dyn_grmhd's hydro/con2prim tasks -- see cfc.cpp for the
  // full per-stage dependency chain. dyn_grmhd's MHD_C2P/MHD_Newdt take
  // CFC_SolvePsi/CFC_AssembleFinal as *optional* dependencies, so a single con2prim
  // per stage serves both dyn_grmhd's own needs and CFC's.
  void QueueCFCTasks();

  // One-time metric initialization: the problem generator sets padm->adm directly
  // (e.g. a TOV profile), never through CFC's own solve, so this Picard-iterates
  // X^i/psi (holding primitives fixed at the pgen's values) until psi converges.
  // Called once from Driver::Initialize() (skipped on restart -- already
  // self-consistent); non-convergence is a warning, not fatal. <cfc>
  // init_freeze_conserved selects a one-shot variant instead (see
  // cfc_init_freeze_conserved_ above). Re-runs
  // Driver::InitBoundaryValuesAndPrimitives() at the end so ghost cells stay
  // consistent with the newly-solved metric.
  void InitializeMetric(Driver *pdriver);
  void SetInitSolves(bool on);   // R-275 item 6

  // Regrid counterpart to InitializeMetric(), called once per regrid event from
  // Driver::InitBoundaryValuesAndPrimitives (is_amr_regrid-gated), mirroring
  // z4c::Z4c::ConvertZ4cToADM's placement. Does NOT call InitializeMetric() --
  // that would rebuild conserved variables from primitives (PrimToConInit),
  // discarding the already-evolved, mass-conserving pmhd->u0. Instead runs one
  // plain CFC step holding conserved variables fixed, with its own
  // interior-then-ghost con2prim split standing in for the driver-level
  // ConToPrim this replaces.
  //
  // Resets psi_seeded_/alpha_psi_seeded_ so the two Newton solves re-seed from
  // adm.psi4/alpha -- safe even across a cross-rank regrid move since this
  // re-solve unconditionally overwrites every u_adm field every call.
  // padm->u_adm itself transfers correctly across regrid moves regardless
  // (adm::ADM owns it directly, wired into the generic AMR pipeline the same
  // way pz4c->u0 is); mesh_refinement.cpp also skips the generic
  // padm->SetADMVariables regrid callback for CFC runs (it would otherwise
  // re-derive the metric from the pgen's static t=0 ID, discarding CFC's own
  // dynamical evolution).
  void ReinitializeMetricForAMR(Driver *pdriver);
  // K-029: <cfc> kerr_regrid_residual_prolong (default false: returns at once). Called by
  // MeshRefinement around RedistAndRefineMeshBlocks: pre = true turns padm->u_adm's interior
  // into residuals against the analytic Kerr background (kbg_ of the old layout), then fills
  // the ghosts by the ADM exchange of those residuals (the prolongated full metric in fine-
  // coarse ghosts beside the puncture is not usable, K-024; G3 failed with ghost residuals):
  // psi4 -> dpsi = psi4^(1/4) - psi0, alpha -> dchi = alpha psi - alpha0 psi0,
  // beta^i -> beta^i - beta0^i, g_ij -> g_ij/psi4 - gt_ij, K_ij -> K_ij - K0_ij; the regrid
  // then restricts/prolongates/moves residuals. pre = false (after the regrid) refills kbg_
  // on the new layout and rebuilds the metric from background + residuals, so the new
  // blocks beside the puncture never see a prolongated singular background (K-024).
  void KerrRegridResidual(Driver *pdriver, bool pre);
  // R1 embedding at load (restart_state::EmbedFill): set padm->adm in the blocks with
  // newmb(m) = 1 (ghosts included) to the zero-residual metric, i.e. what AssembleADM gives
  // there with delta_psi = delta_alpha_psi = 0, b = 0 and Ahat = Ahat0: psi = psi0,
  // alpha = (alpha psi)0/psi0 (alpha_floor), beta = beta0 + xidot, K_ij = psi0^-2 Ahat0_ij.
  // Provisional: ReinitializeMetricForAMR re-solves it.
  void FillEmbedADM(const DvceArray1D<int> &newmb, Real time);

  // Task-graph entry points (TaskStatus(Driver*, int), required by
  // NumericalRelativity::QueueTask). Each wraps the like-named private Step method
  // below; kept separate so the "Step N" structure stays visible.
  TaskStatus SolveVecXTask(Driver *pdriver, int stage);       // step 1 (CFC_BuildSrcX)
  TaskStatus ComputeADualTask(Driver *pdriver, int stage);    // step 2 (CFC_ComputeADual)
  TaskStatus SolvePsiTask(Driver *pdriver, int stage);        // step 3
  TaskStatus RescaleSrcTask(Driver *pdriver, int stage);      // step 4
  TaskStatus SolveLapseTask(Driver *pdriver, int stage);      // step 5
  TaskStatus SolveShiftTask(Driver *pdriver, int stage);      // step 6 (CFC_BuildSrcBeta)
  TaskStatus ReconstructBetaTask(Driver *pdriver, int stage); // CFC_ReconstructBeta
  TaskStatus AssembleFinalTask(Driver *pdriver, int stage);   // final assembly

  // Ghost-exchange task-graph entry points, one Rest/Send/Recv/Prolong quartet per
  // field above (mirrors z4c::Z4c::RestrictU/SendU/RecvU/Prolongate).
  TaskStatus RestPiEtaXTask(Driver *pdriver, int stage);
  TaskStatus SendPiEtaXTask(Driver *pdriver, int stage);
  TaskStatus RecvPiEtaXTask(Driver *pdriver, int stage);
  TaskStatus ProlongPiEtaXTask(Driver *pdriver, int stage);
  TaskStatus BCSPiEtaXTask(Driver *pdriver, int stage);
  TaskStatus RestPsiTask(Driver *pdriver, int stage);
  TaskStatus SendPsiTask(Driver *pdriver, int stage);
  TaskStatus RecvPsiTask(Driver *pdriver, int stage);
  TaskStatus ProlongPsiTask(Driver *pdriver, int stage);
  TaskStatus BCSPsiTask(Driver *pdriver, int stage);
  TaskStatus AssemblePsiGhostsTask(Driver *pdriver, int stage);   // R-072 M1
  TaskStatus RestAlphaPsiTask(Driver *pdriver, int stage);
  TaskStatus SendAlphaPsiTask(Driver *pdriver, int stage);
  TaskStatus RecvAlphaPsiTask(Driver *pdriver, int stage);
  TaskStatus ProlongAlphaPsiTask(Driver *pdriver, int stage);
  TaskStatus BCSAlphaPsiTask(Driver *pdriver, int stage);
  TaskStatus RestPiEtaBetaTask(Driver *pdriver, int stage);
  TaskStatus SendPiEtaBetaTask(Driver *pdriver, int stage);
  TaskStatus RecvPiEtaBetaTask(Driver *pdriver, int stage);
  TaskStatus ProlongPiEtaBetaTask(Driver *pdriver, int stage);
  TaskStatus BCSPiEtaBetaTask(Driver *pdriver, int stage);
  // Ghost-exchanges padm->u_adm after AssembleFinalTask -- see pbval_adm's comment.
  TaskStatus RestADMTask(Driver *pdriver, int stage);
  TaskStatus SendADMTask(Driver *pdriver, int stage);
  TaskStatus RecvADMTask(Driver *pdriver, int stage);
  TaskStatus ProlongADMTask(Driver *pdriver, int stage);
  TaskStatus BCSADMTask(Driver *pdriver, int stage);

  // Post all fields' non-blocking MPI receives up front (Task_Start) and wait on
  // outstanding sends/receives at the very end (Task_End) -- mirrors
  // z4c::Z4c::InitRecv/ClearSend/ClearRecv. Without this, RecvAndUnpackCC's
  // completion check would test an MPI_Request that was never posted (stuck at
  // MPI_REQUEST_NULL, which MPI_Test/MPI_Wait always report complete on), silently
  // unpacking garbage instead of the neighbor's real data.
  TaskStatus InitRecvTask(Driver *pdriver, int stage);
  TaskStatus ClearSendTask(Driver *pdriver, int stage);
  TaskStatus ClearRecvTask(Driver *pdriver, int stage);

 private:
  // <cfc> src_nan_check: when >0, scan the elliptic solves' SOURCES and OUTPUTS for
  // non-finite values after every solve and report the first offender's location.
  // Purpose (NANCASCADE_HANDOFF.md §13.5/§14): the cascade begins with the VECTOR
  // Poisson solve returning an all-NaN beta^i while psi/alpha/K and every primitive
  // are still clean, and while the multigrid reports convergence. This distinguishes
  // "the source handed to the solver was already bad" from "the solver produced NaN
  // from a finite source" -- which no existing diagnostic separates. 0 = off (default,
  // zero cost: the checks are behind this branch).
  int src_nan_check_;

  // Mesh ghost depth, cached for CheckFinite's interior restriction.
  int indcs_ng_;

  // <cfc> psi_floor: lower clamp on the conformal factor psi, applied to the psi
  // solve's OUTPUT (see ApplyPsiFloor). <=0 (default) disables it, leaving every
  // existing fixture bitwise unchanged. See cfc.cpp for why the clamp belongs at the
  // solve rather than at the ADM write.
  Real psi_floor_;

  // Clamp psi >= psi_floor_ / alpha >= alpha_floor_ on the SOLVE OUTPUT, before that
  // field's ghost exchange, so no non-positive value reaches a downstream solver.
  // Both operate on the RESIDUAL arrays (psi = delta_psi + psi0), so the clamp is
  // applied to the sum and rearranged onto the residual.
  void ApplyPsiFloor();
  void ApplyAlphaFloor();

  // Scan `a`'s first `nchan` channels over interior+ghost cells for NaN/Inf. Returns
  // the global count; rank 0 prints a one-line report naming the first offending
  // cell (globally lowest flat index, MPI_MINLOC) with its coordinates and value.
  // Collective: every rank must call it.
  // `ngh` is the array's own ghost depth: cells shallower than that are skipped, so
  // never-written ghost zones (u_p_src's, for one -- it is pure solver input, never
  // ghost-exchanged) cannot register as false positives.
  int CheckFinite(const char *label, const DvceArray5D<Real> &a, int nchan,
                  int stage, int ngh) const;

  // cfc_solve_interval_ gate: every CFC task calls this first and early-returns
  // TaskStatus::complete when false (a skipped task satisfies the task graph the
  // same as a completed one). stage<1 (direct calls from InitializeMetric()/
  // ReinitializeMetricForAMR) always returns true -- see cfc.cpp, this avoids a
  // real deadlock.
  bool DoSolveThisStage(Driver *pdriver, int stage) const;
  // solve_interval >= 1 engages only while the frame is static (C-231 item 2): the
  // moving-puncture background is refilled only on solve stages, so a moving frame
  // would see it lag (the C-041 heating). Static = no frame and no moving puncture, a
  // constant zero frame velocity, or the controller's ramp to xidot = 0 complete at
  // pmesh->time (constant over the cycle, so every task of a cycle agrees; the frame
  // state is identical on all ranks). Otherwise every stage solves, as solve_interval 0.
  bool FrameStaticForCadence() const;
  mutable int cad_state_ = -1;   // last reported FrameStaticForCadence (rank-0 notice)
  // C-284 (user 2026-11-26): with solve_interval_refill_bg, the first cycle this process runs
  // (a fresh start or a restart) solves every stage: the held residual is not in the restart, and
  // the old fallback (the whole metric frozen, the moving puncture included, until the first solve)
  // put a step into the star near pericentre. Latched on the first normal-stage call, so constant
  // over that cycle for every task.
  mutable int si_cyc0_ = -1;

  // Builds Shibata eq. 3.10-3.11's packed source (P_i's RHS S_i at channels 0-2,
  // eta's RHS -S_i.x^i at channel 3) into u_p_src/p_src -- for_shift selects X^i's
  // source (eq. 72, from pmhd->u0) or beta^i's (eq. 75, from alpha/psi/Adual^ij/
  // S-tilde_i). When puncture_enabled_, the for_shift=true branch also calls
  // ComputeVectorCentroidBeta() right after BuildShiftSource() finishes assembling
  // p_src_ (Sec 3.10 item 2/Sec 5 Phase A item 8b) -- this is the one place a
  // puncture-gated side effect lives inside an otherwise puncture-agnostic function.
  void AssembleVectorSource(bool for_shift);

  // Fills r_com_mass_ from a mass-weighted reduction over pmhd->u0(IDN) (Sec 3.10
  // item 1) -- mirrors MultigridDriver::CalculateCenterOfMass()'s reduction shape,
  // but reads u0 directly instead of src_ (psi/alpha_psi's matter lives in coeff_,
  // Finding B, so their src_ is always zero -- CalculateCenterOfMass() would divide
  // by zero if reused as-is). Called from SolveConformalFactor() only; SolveLapse()
  // reuses that same call's result (u0 is unchanged in between -- RescaleMatterSources
  // only rewrites s_tilde_).
  void ComputeMassCentroid();

  // Fills r_com_X_ from a physical-S-squared-weighted reduction over
  // pmy_pack->pmhd->u0(IM1..IM3), undensitized by psi^12 (Sec 3.10 item 2). Mirrors
  // ComputeMassCentroid()'s reduction shape but with a different weight, and reads
  // delta_psi_/u_psi0_ for the psi^12 correction -- NOT this stage's freshly-solved
  // psi (X^i solves before psi does, steps 1 vs 3), just whatever psi this solver
  // currently holds (last stage's converged value, or the analytic/zero seed before
  // the very first-ever solve -- always well-defined, no bootstrap NaN risk). Called
  // from SolveVectorPotential() only, before AssembleVectorSource(/*for_shift=*/
  // false) and before pmgd_pietax->Solve().
  void ComputeVectorCentroidX();

  // Fills r_com_beta_ from a p_src_-squared-weighted reduction (Sec 3.10 item 2), no
  // psi^12 correction needed (see r_com_beta_'s own doc comment). Called from
  // AssembleVectorSource(/*for_shift=*/true) only, immediately after
  // BuildShiftSource() returns and before that branch's eta-source loop.
  void ComputeVectorCentroidBeta();

  // Shared reflecting-mesh-boundary override, factored out of
  // ComputeMassCentroid()'s original inline logic -- identical correction applies to
  // any centroid computed from a reduction over the (possibly octant-symmetric)
  // stored domain: force each axis to its own reflecting plane's coordinate rather
  // than trusting the raw (spuriously off-center) integral. Called by
  // ComputeMassCentroid(), ComputeVectorCentroidX(), and ComputeVectorCentroidBeta().
  void ApplyReflectingBoundaryCorrection(Real center[3]);

  // Steps 1-6 of the per-stage/per-Picard-iteration solve pipeline; see the
  // like-named TaskStatus wrapper functions in cfc.cpp for the full per-step
  // rationale (equation references, dependency reasons, use_psi5_source, etc).
  void SolveVectorPotential(Driver *pdriver, int stage);        // step 1: eq. 72 -> u_p_x
  void ComputeADual();                                    // step 2: eq. 76, from u_p_x
  void SolveConformalFactor(Driver *pdriver, int stage,         // step 3: eq. 73, psi
                            bool use_psi5_source = false);
  void RescaleMatterSources(Driver *pdriver, int stage);      // step 4: rebuild S-tilde
  void SolveLapse(Driver *pdriver, int stage);           // step 5: eq. 74, alpha*psi
  void SolveShift(Driver *pdriver, int stage);            // step 6: eq. 75 -> u_p_beta
  // <cfc> mg_log_vcycles (default false; diagnostics only, R-201): after the shift solve, rank
  // 0 prints "MGV" with each CFC solve's V-cycle count and initial / final defect since the
  // last MGV line (n = -1: that solver did not run in between)
  bool mg_log_vcycles_ = false;
  int64_t mglog_ns_[4] = {0, 0, 0, 0};
  void LogVcycles(int stage);

  void ReconstructShift();  // CFC_ReconstructBeta: beta_u from u_p_beta

  // Final assembly: vK_dd, alpha, beta_u -> padm->u_adm (psi4/g_dd already written
  // by SolveConformalFactor).
  void AssembleADM(Real time);

  // Time of the state that this stage's CFC tasks see (the state just updated by
  // the MHD tasks): pmesh->time + tau_stage*dt for the SSP-RK integrators; stage < 1
  // (InitializeMetric/ReinitializeMetricForAMR) is pmesh->time.
  Real StageTime(Driver *pdriver, int stage) const;
  // Non-solve stages (solve_interval > 1): shift adm.beta_u (all cells, ghosts
  // included) by xidot(time) - padm->frame_vel_u, so the gauge part is current every
  // stage even while the solved part is reused.
  void ApplyFrameShiftUpdate(Real time);

 public:
  bool FrameShiftEnabled() const { return frame_enabled_; }
  void FrameVel(Real t, Real xd[3]) const {
    if (frame_ctrl_) { for (int a = 0; a < 3; ++a) xd[a] = fc_xd_[a]; return; }
    for (int a = 0; a < 3; ++a) xd[a] = frame_vel0_[a] + frame_accel_[a]*t;
  }
  void FrameDisp(Real t, Real x[3]) const {
    if (frame_ctrl_) {
      for (int a = 0; a < 3; ++a) x[a] = fc_xi_[a] + fc_xd_[a]*(t - fc_t_);
      return;
    }
    for (int a = 0; a < 3; ++a) x[a] = frame_vel0_[a]*t + 0.5*frame_accel_[a]*t*t;
  }
  bool FrameController() const { return frame_ctrl_; }
  // last controller measurement: V'(3) of the tracked gas, its mass, |x'_c - x'_tgt|
  const Real *FrameMeasurement() const { return fc_meas_; }
  // write xi, xidot and the controller state into pin (restart files carry pin)
  void SaveFrameState(ParameterInput *pin) const;
  // restart_state (outputs/restart_state.hpp): delta_psi, delta_alpha_psi and the four
  // MG solvers' finest-level solutions (warm starts); loading marks the one-shot seeding
  // (SolveConformalFactor/SolveLapse) done
  int RestartStateVars() const;
  std::string RestartStateLayout() const;   // named groups (restart_state.hpp)
  void SaveRestartState(DvceArray5D<Real> &dst, int ns);
  void LoadRestartState(const DvceArray5D<Real> &src, int ns);
  void SaveRestartScalars(ParameterInput *pin) const;   // the seed flags
  std::string KerrRestartLayout() const;
  // after InitializeMetric (fresh start): xidot(0) from the tracked gas, target, and
  // the comoving initial atmosphere
  void InitFrameControl(Driver *pdriver);
  // Phase 2 M1 (design §2.1): puncture position on the grid at time t,
  // x_BH(t) = x_BH(0) - xi(t) when <cfc> puncture_moving, else x_BH(0) (origin default).
  bool PunctureMoving() const { return puncture_moving_; }
  void BHPosition(Real t, Real x[3]) const {
    Real d[3] = {0.0, 0.0, 0.0};
    if (puncture_moving_) { FrameDisp(t, d); }
    for (int a = 0; a < 3; ++a) x[a] = xbh0_[a] - d[a];
  }
  // refill the analytic background at x_BH(t) and point the ADM outer-BC falloff there
  void RefillMovingPuncture(Real t);
  // W4 (cfc_kerr.cpp): <cfc> kerr_background is on, and the W1 background (kKbg* channels,
  // ghosts included) about the hole position the current metric was assembled with --
  // filled on first use (e.g. a restart's first sources) or after a regrid
  bool KerrOn() const { return kerr_background_; }
  // K-033 (RK-059): the spin axis (default +z, kerr_tilt_ false); s = kerr_shat_
  bool KerrTilt() const { return kerr_tilt_; }
  const Real *KerrSpinHat() const { return kerr_shat_; }
  const DvceArray5D<Real> &KerrBgForSources();
  // K-034: tde_ham's Kerr form (tde_reductions.hpp TDEHam). Per interior cell into
  // q(m, n, k-ks, j-js, i-is): n = 0..8 the flat TDEHam quantities with the Kerr conformal
  // metric (H_X, H_Lb, H_Lbbg, matter, |dAhat_Lb|^2, |dAhat_Lbbg|^2, |Ahat_X|^2,
  // |Ahat_Lbbg|^2, H_bg), n = 9 = 1 (not excised) or 0. Read-only on the solution.
  static constexpr int kKerrHamN = 10;
  void KerrHamCells(DvceArray5D<Real> &q);

  // <problem> star_vel_mode = coordinate (RK-034/K-012; default eulerian = never
  // called, nothing allocated). The problem generator calls EnableCoordVel with the
  // star's BH-frame coordinate velocity V^i before InitializeMetric, then sets
  // cv_mask = 1 on the cells of its boost gate. InitializeMetric then holds
  // alpha v^i - beta_BH^i = V^i on those cells through its passes
  // (beta_BH = adm.beta_u - padm->frame_vel_u), see CoordVelUpdate.
  void EnableCoordVel(const Real V[3], Real tol, int iter_max);
  bool CoordVelEnabled() const { return cv_on_; }
  DvceArray4D<Real> cv_mask;   // allocated by EnableCoordVel only
  // the stored background (alpha0, beta0^i, psi0) in the cell containing x on the
  // finest MeshBlock that holds x (u_alpha0_psi0, u_beta0, u_psi0); collective
  void BackgroundAtPoint(const Real x[3], Real &alpha0, Real beta0[3], Real &psi0);

 private:
  bool cv_on_ = false;
  Real cv_V_[3] = {0.0, 0.0, 0.0};
  Real cv_tol_ = 1.0e-12;
  int cv_iter_max_ = 20;
  // the X^i/psi part of InitializeMetric (frozen one-shot or iterated), unchanged
  void InitXPsiSolve(Driver *pdriver);
  // u~^i = W v^i, v^i = (V^i + beta_BH^i)/alpha on cv_mask cells with the current
  // metric; returns max |du~|/|u~| and max |alpha v_old - beta_BH - V|/|V| (old u~)
  void CoordVelUpdate(Real &du_max, Real &res_max);

  // One pass of "solve X^i, ghost-exchange, compute Adual^ij/Ahat^2, solve psi" --
  // extracted from InitializeMetric()'s Picard-loop body so it can be called either
  // repeatedly (the iterative default) or exactly once (<cfc>
  // init_freeze_conserved=true). Callers are responsible for refreshing conserved
  // variables from primitives (PrimToConInit) before calling this when
  // appropriate -- see InitializeMetric()'s and ReinitializeMetricForAMR's own call
  // sites for which do and don't.
  void RunXPsiSolvePass(Driver *pdriver);

  // Tail of InitializeMetric()/ReinitializeMetricForAMR: RescaleMatterSources/
  // SolveLapse/SolveShift/AssembleADM. Callers must reconcile primitives vs.
  // conserved variables themselves before calling this, in whichever direction
  // matches what was held fixed during the solve just completed (PrimToConInit if
  // primitives were fixed, ConToPrim if conserved variables were fixed --
  // mirroring the per-stage task graph's own MHD_C2P, which runs right after
  // CFC_SolvePsi for the same reason).
  void RunLapseShiftAssemblePass(Driver *pdriver);

  // InitializeMetric() runs its X^i/psi loop outside the normal per-stage task
  // graph, so it can't use the all-field InitRecvTask/ClearSendTask/ClearRecvTask
  // above -- those would post MPI_Irecv's for fields not sent this iteration, and
  // the matching ClearRecv would hang waiting on them. These four scope
  // Init/Clear to exactly the fields each of InitializeMetric's two phases
  // actually exercises.
  void InitRecvXFields();
  void ClearXFields();
  void InitRecvTailFields();
  void ClearTailFields();

  // Kerr background (Paper II, wip/kerr, K-001 W2). <cfc> kerr_background (default
  // false; the key is only read if present, so default runs are untouched). When on, the
  // CFC step runs the Kerr path (W4, below).
  bool kerr_background_ = false;
  // K-024 (a3): <cfc> kerr_regrid_seed_guard (default false = the old behaviour). The regrid
  // seed delta_psi = psi4^(1/4) - psi0 (ReinitializeMetricForAMR) takes the prolongated ADM
  // psi4; where that is not a finite positive number the seed is non-finite. On: those cells
  // seed delta_psi = delta_alpha_psi = 0 (the analytic Kerr background).
  bool kerr_seed_guard_ = false;
  bool kerr_resid_prolong_ = false;   // K-029 <cfc> kerr_regrid_residual_prolong
  bool kerr_resid_pending_ = false;   // K-029: u_adm holds residuals (between pre and post)
  std::shared_ptr<KerrTable> kerr_table_;
  bool kerr_tilt_ = false;                 // K-033 <cfc> kerr_spin_axis_theta/phi
  Real kerr_shat_[3] = {0.0, 0.0, 1.0};
  // D3 (K-004 A1): gt blended to flat between kerr_blend_r1_ and kerr_blend_r2_ (mesh
  // units about the hole; 0 = off), for W1 and the Kerr MG coefficients alike.
  // kerr_r_ah_{min,max}_: min/max over theta of the horizon r_f (F1), times M.
  Real kerr_blend_r1_ = 0.0, kerr_blend_r2_ = 0.0;
  Real kerr_r_ah_min_ = 0.0, kerr_r_ah_max_ = 0.0;

  // W4 (K-004 Part B; cfc_kerr.cpp, kerr_methods sec. 8): the Kerr path of the CFC step.
  // Every flat-path solver function branches here at its top when kerr_background_; the
  // task graph and its ghost exchanges are unchanged. Storage on the Kerr path:
  //   a_dd, a0_dd: Ahat^ij, Ahat0^ij (upper; the flat path's Adual = Ahat_ij);
  //   a_sq, a0_sq: gt_ik gt_jl Ahat^ij Ahat^kl;   u_p_x, u_p_beta ch. 0-2: X^i, beta_res^i;
  //   beta0_u, u_psi0, u_alpha0_psi0, grad_ap6_0: from kbg_ (grad_ap6_0 analytic).
  DvceArray5D<Real> kbg_;            // W1 background, kKbgN channels, ghosts included
  Real kbg_xbh_[3] = {0.0, 0.0, 0.0};   // the hole position kbg_ is filled about
  bool kbg_valid_ = false;
  MGKerrVectorDriver *pkx_ = nullptr, *pkbeta_ = nullptr;   // <cfc_kerr_x>, <cfc_kerr_beta>
  MGKerrScalarDriver *pkpsi_ = nullptr, *pkchi_ = nullptr;  // <cfc_kerr_psi>, <cfc_kerr_chi>
  // K-019 (RK-041): Option C for X / beta_res (<cfc_kerr_x|beta> vec_solver = shibata);
  // nullptr (the default, direct) leaves the vector drivers in charge, bitwise as before
  KerrShibCommon *kshib_com_ = nullptr;
  KerrShibataSolver *kshib_x_ = nullptr, *kshib_beta_ = nullptr;
  double kerr_fill_sec_ = 0.0;       // B1: wall time in KerrRefill (kbg_ + derived), summed
  long kerr_fill_n_ = 0;
  int kerr_log_ = 0;                 // <cfc> kerr_log: every n-th cycle, the fill timing
  DvceArray5D<Real> kerr_da2_;       // Ahat^2 - Ahat0^2 (cancellation-free), the psi/chi DA2
  // the Kerr scalar drivers hold their own finest u (warm start); false: load it from
  // delta_psi / delta_alpha_psi before the next solve (first call, regrid, restart)
  bool kerr_psi_warm_ = false, kerr_chi_warm_ = false;
  // true until the first Kerr psi / chi solve of a fresh start: adm then still holds the
  // pgen's star on flat space (no hole), so the seeds superpose it on the Kerr background
  // instead of differencing against psi0 / alpha0 (false on restart; regrids see the
  // assembled Kerr metric)
  bool kerr_pgen_psi_ = true, kerr_pgen_chi_ = true;
  void KerrSetup(ParameterInput *pin);
  void KerrRefill(const Real xbh[3]);
  void KerrVectorSourceX();
  void KerrShiftPointSource();
  void KerrSolveX(Driver *pdriver, int stage);
  void KerrComputeAhat();
  void KerrSolvePsi(Driver *pdriver, int stage);
  void KerrSolveLapse(Driver *pdriver, int stage);
  void KerrSolveShift(Driver *pdriver, int stage);
  void KerrReconstructShift();
  void KerrAssemblePsiMetric(bool with_ghosts);
  void KerrAssembleADM(Real time);
  void KerrLogCorrections();
  int kerr_corr_cycle_ = -1;         // last cycle KerrLogCorrections printed
  void KerrFillEmbedADM(const DvceArray1D<int> &newmb, Real time);
};

}  // namespace cfc

#endif  // CFC_CFC_HPP_
