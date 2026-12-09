#ifndef MULTIGRID_MULTIGRID_HPP_
#define MULTIGRID_MULTIGRID_HPP_
//========================================================================================
// Athena++ astrophysical MHD code
// Copyright(C) 2014 James M. Stone <jmstone@princeton.edu> and other code contributors
// Licensed under the 3-clause BSD License, see LICENSE file for details
//========================================================================================
//! \file multigrid.hpp
//  \brief defines the Multigrid base class

// C headers

// C++ headers
#include <chrono>   // high_resolution_clock
#include <cstdint>  // std::int64_t
#include <cstdio> // std::size_t
#include <cstring> // memcpy
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <array>
#include <vector>

// AthenaK headers
#include "../athena.hpp"
#include "../globals.hpp"
#include "../mesh/mesh.hpp"
#include "../coordinates/coordinates.hpp"
#include "../mesh/meshblock_pack.hpp"
#include "../tasklist/task_list.hpp"
#include "../bvals/bvals.hpp"

class Mesh;
class MeshBlockPack;
class ParameterInput;
class Coordinates;
class MultigridDriver;
class MultigridBoundaryValues;

enum class MGVariable {src, u, coeff};
enum class MGNormType {max, l1, l2};
// legacy: today's convergence-norm reduction is missing a per-cell volume
// weight, so it grows as the mesh refines -- a fixed threshold demands
// progressively more accuracy at higher resolution. rms: the fixed,
// volume-weighted, mesh-resolution-invariant norm. See DEVELOPMENT.md's R3
// entry (ported from ~/athenak_cfc's R3 fix) for the full derivation.
// max (<cfc> mg_norm = max; the cfc branch's a0bd94a4 + 67af832e, R-058, adopted per R-213
// in place of C-160's 65317471, whose arithmetic it shares): convergence on the per-channel
// max |defect| over every MeshBlock cell (all refinement levels; the octet and root coarse
// levels are not included), MPI-reduced, channels combined by max, no volume normalisation.
enum class MGNormScaling {legacy, rms, max};

//----------------------------------------------------------------------------------------
// LogicalLocation hash and equality for std::unordered_map

inline bool operator==(const LogicalLocation &l1, const LogicalLocation &l2) {
  return (l1.level == l2.level) && (l1.lx1 == l2.lx1)
      && (l1.lx2 == l2.lx2) && (l1.lx3 == l2.lx3);
}

inline std::int64_t rotl64(std::int64_t i, int s) {
  return (i << s) | (i >> (64 - s));
}

struct LogicalLocationHash {
  std::size_t operator()(const LogicalLocation &l) const {
    return static_cast<std::size_t>(l.lx1 ^ rotl64(l.lx2, 21) ^ rotl64(l.lx3, 42));
  }
};

//----------------------------------------------------------------------------------------
// Precomputed neighbor info for each of 27 directions (center unused).
// Indexed by (ox3+1)*9 + (ox2+1)*3 + (ox1+1).

struct OctetNeighborInfo {
  int same_id;    // same-level neighbor octet ID, or -1 if coarser/absent
  int coarse_id;  // coarser-level neighbor octet ID, or -1 if from root
};

//----------------------------------------------------------------------------------------
//! \class MGOctet
//  \brief structure containing 2x2x2 interior cells (+ ghost) for mesh refinement
//  Each octet represents a "parent cell" that has children at a finer level.
//  Arrays are stored as flat std::vector<Real> with 4D indexing (v, k, j, i).

class MGOctet {
 public:
  LogicalLocation loc;
  bool fleaf;
  int nc, nvar;  // nc = 2 + 2*ngh
  int ncoeff;    // 0 for every current user except cfc::MGCFCConformalFactor/
                 // MGCFCLapse -- 0 makes Coeff() unreachable/unsized,
                 // matching Multigrid::ncoeff_'s own "0 = unused" convention.
  OctetNeighborInfo neighbors[27];

  // Raw pointers into contiguous per-level buffers managed by MultigridDriver.
  Real *u, *def, *src, *uold;
  // Optional per-point coefficient storage -- unlike u/def/src/uold,
  // never restricted every V-cycle iteration (coeff_ is static for the whole
  // solve) and never needs cross-octet ghost exchange (every SmoothOctet/
  // CalculateDefectOctet/CalculateFASRHSOctet reads Coeff() only at the exact
  // point being updated, never at a neighbor offset -- see MultigridDriver::
  // RestrictCoeffOctets's doc comment). nullptr/size 0 when ncoeff == 0.
  Real *coeff;

  void Init(int nv, int ngh, int nco = 0) {
    nc = 2 + 2*ngh;
    nvar = nv;
    ncoeff = nco;
    u = def = src = uold = coeff = nullptr;
  }

  int size() const { return nvar * nc * nc * nc; }
  int coeffsize() const { return ncoeff * nc * nc * nc; }
  void ZeroClearU() { std::memset(u, 0, size() * sizeof(Real)); }
  void ZeroClearSrc() { std::memset(src, 0, size() * sizeof(Real)); }
  void StoreOld() { std::memcpy(uold, u, size() * sizeof(Real)); }

  inline Real& U(int v, int k, int j, int i) {
    return u[((v*nc + k)*nc + j)*nc + i];
  }
  inline Real& Def(int v, int k, int j, int i) {
    return def[((v*nc + k)*nc + j)*nc + i];
  }
  inline Real& Src(int v, int k, int j, int i) {
    return src[((v*nc + k)*nc + j)*nc + i];
  }
  inline Real& Uold(int v, int k, int j, int i) {
    return uold[((v*nc + k)*nc + j)*nc + i];
  }
  inline Real& Coeff(int c, int k, int j, int i) {
    return coeff[((c*nc + k)*nc + j)*nc + i];
  }
  inline const Real& U(int v, int k, int j, int i) const {
    return u[((v*nc + k)*nc + j)*nc + i];
  }
  inline const Real& Def(int v, int k, int j, int i) const {
    return def[((v*nc + k)*nc + j)*nc + i];
  }
  inline const Real& Src(int v, int k, int j, int i) const {
    return src[((v*nc + k)*nc + j)*nc + i];
  }
  inline const Real& Uold(int v, int k, int j, int i) const {
    return uold[((v*nc + k)*nc + j)*nc + i];
  }
  inline const Real& Coeff(int c, int k, int j, int i) const {
    return coeff[((c*nc + k)*nc + j)*nc + i];
  }
};

struct MultigridTaskIDs {
      TaskID send0;
      TaskID ircv0;
      TaskID recv0;
      TaskID physb0;
      TaskID send1;
      TaskID ircv1;
      TaskID recv1;
      TaskID physb1;
      TaskID sendR;
      TaskID ircvR;
      TaskID recvR;
      TaskID physbR;
      TaskID smoothR;
      TaskID clearR;
      TaskID sendB;
      TaskID ircvB;
      TaskID recvB;
      TaskID physbB;
      TaskID smoothB;
      TaskID sendR2;
      TaskID ircvR2;
      TaskID recvR2;
      TaskID physbR2;
      TaskID smoothR2;
      TaskID sendB2;
      TaskID ircvB2;
      TaskID recvB2;
      TaskID physbB2;
      TaskID smoothB2;
      TaskID restrict_;
      TaskID prolongate;
      TaskID fmg_prolongate;
      TaskID calc_rhs;
      TaskID apply_mask;
      TaskID zero_clear;
      TaskID store_old;
      TaskID smooth;
      TaskID clear_recv0;
      TaskID clear_send0;
      TaskID clear_recv1;
      TaskID clear_send1;
      TaskID clear_recvR;
      TaskID clear_sendR;
      TaskID clear_recvB;
      TaskID clear_sendB;
      TaskID clear_recvR2;
      TaskID clear_sendR2;
      TaskID clear_recvB2;
      TaskID clear_sendB2;
      TaskID fc_ghosts0;
      TaskID fc_ghostsR;
      TaskID fc_ghostsB;
      TaskID fc_ghostsR2;
      TaskID fc_ghostsB2;
      TaskID fc_ghosts_prol;
      TaskID fill_coarse0;
      TaskID fill_coarse1;
      TaskID fill_coarseR;
      TaskID fill_coarseB;
      TaskID fill_coarseR2;
      TaskID fill_coarseB2;
};

struct MGTimers {
  using Clock = std::chrono::high_resolution_clock;

  // Wall-clock accumulators (seconds) partitioning the time spent inside
  // SolveVCycle.  Only accumulated when <cfc>/mg_verbose > 0; see MGScopedTimer.
  // The DEVICE/HOST labels say where the work actually runs on a GPU build.
  double vcycle_sec        = 0.0;  // total, all of SolveVCycle
  double blk_device_sec    = 0.0;  // DEVICE: per-MeshBlock levels (mg_to_* lists)
  double root_device_sec   = 0.0;  // DEVICE: root grid, incl. SolveCoarsestGrid
  double octet_smooth_sec  = 0.0;  // HOST serial: SmoothOctets
  double octet_other_sec   = 0.0;  // HOST serial: octet bvals/restrict/prolongate/FAS
  double xfer_d2h_sec      = 0.0;  // TransferFromBlocksToRoot (D->H + global scatter)
  double xfer_h2d_sec      = 0.0;  // TransferFromRootToBlocks (scatter + H->D)
  double defect_sec        = 0.0;  // defect norm reduction + MPI_Allreduce
  int    msg_count         = 0;
  int64_t bytes_sent       = 0;
  int    vcycle_count      = 0;
  int    solve_count       = 0;    // number of SolveMG() calls

  void Reset() {
    vcycle_sec = blk_device_sec = root_device_sec = 0.0;
    octet_smooth_sec = octet_other_sec = 0.0;
    xfer_d2h_sec = xfer_h2d_sec = defect_sec = 0.0;
    msg_count = 0; bytes_sent = 0; vcycle_count = 0; solve_count = 0;
  }

  void Print(int rank, const std::string &label, double wall_sec) {
    const double host = octet_smooth_sec + octet_other_sec
                      + xfer_d2h_sec + xfer_h2d_sec;
    const double dev  = blk_device_sec + root_device_sec;
    auto pct = [wall_sec](double t) {
      return (wall_sec > 0.0) ? 100.0*t/wall_sec : 0.0;
    };
    std::cout << "[MGTimers rank " << rank << "] " << label
              << " solves=" << solve_count
              << " vcycles=" << vcycle_count << "\n"
              << "    vcycle_total    = " << vcycle_sec << " s ("
              << pct(vcycle_sec) << "% of wall)\n"
              << "    DEVICE blocks   = " << blk_device_sec << " s ("
              << pct(blk_device_sec) << "%)\n"
              << "    DEVICE root     = " << root_device_sec << " s ("
              << pct(root_device_sec) << "%)\n"
              << "    HOST octet smth = " << octet_smooth_sec << " s ("
              << pct(octet_smooth_sec) << "%)\n"
              << "    HOST octet othr = " << octet_other_sec << " s ("
              << pct(octet_other_sec) << "%)\n"
              << "    XFER blk->root  = " << xfer_d2h_sec << " s ("
              << pct(xfer_d2h_sec) << "%)\n"
              << "    XFER root->blk  = " << xfer_h2d_sec << " s ("
              << pct(xfer_h2d_sec) << "%)\n"
              << "    defect+allred   = " << defect_sec << " s ("
              << pct(defect_sec) << "%)\n"
              << "    => device " << dev << " s (" << pct(dev)
              << "%)  host-serial " << host << " s (" << pct(host) << "%)"
              << std::endl;
  }
};

//----------------------------------------------------------------------------------------
//! \class MGScopedTimer
//  \brief Accumulates the wall time of an enclosing scope into a MGTimers field.
//
//  Fences on both entry and exit so that device-asynchronous work is charged to
//  the phase that launched it rather than to whichever phase happens to fence
//  next.  Entirely inert (no fence, no clock read) when `on` is false, which is
//  the default -- timing is enabled only by <cfc>/mg_verbose > 0.

class MGScopedTimer {
 public:
  MGScopedTimer(bool on, double &acc) : on_(on), acc_(acc) {
    if (on_) {
      Kokkos::fence();
      t0_ = MGTimers::Clock::now();
    }
  }
  ~MGScopedTimer() {
    if (on_) {
      Kokkos::fence();
      acc_ += std::chrono::duration<double>(MGTimers::Clock::now() - t0_).count();
    }
  }
  MGScopedTimer(const MGScopedTimer &) = delete;
  MGScopedTimer &operator=(const MGScopedTimer &) = delete;

 private:
  bool on_;
  double &acc_;
  MGTimers::Clock::time_point t0_;
};

//! \class Multigrid
//  \brief Multigrid object containing each MeshBlock and/or the root block

class Multigrid {
 public:
  Multigrid(MultigridDriver *pmd, MeshBlockPack *pmbp, int nghost,
            bool on_host = false);
  virtual ~Multigrid();

  MultigridBoundaryValues *pbval = nullptr;
  void ReallocateForAMR();
  void UpdateBlockDx();
  void LoadFinestData(const DvceArray5D<Real> &src, int ns, int ngh);
  void LoadSource(const DvceArray5D<Real> &src, int ns, int ngh, Real fac);
  void LoadCoefficients(const DvceArray5D<Real> &coeff, int ngh);
  void ApplyMask();
  void RetrieveResult(DvceArray5D<Real> &dst, int ns, int ngh);
  void RetrieveDefect(DvceArray5D<Real> &dst, int ns, int ngh);
  void ZeroClearData();
  void CopySourceToData();
  void RestrictPack();
  void RestrictSourcePack();
  void RestrictCoefficients();
  void FMGProlongatePack();
  void ProlongateAndCorrectPack(bool skip_correction = false);
  virtual void SmoothPack(int color) = 0;
  virtual void CalculateDefectPack() = 0;
  virtual void CalculateFASRHSPack() = 0;
  void ComputeCorrection();
  void CalculateMatrixPack(Real dt);
  void SetFromRootGrid(bool folddata);
  // compute_defect = false reuses def_ from the previous call (cfc_opt item D)
  Real CalculateDefectNorm(MGNormType nrm, int n, bool compute_defect = true);
  Real CalculateAverage(MGVariable type);
  Real CalculateTotal(MGVariable type, int n);
  void SubtractAverage(MGVariable type, int n, Real ave);
  void StoreOldData();
  Real GetCoarsestData(MGVariable type, int m, int n);
  void SetData(MGVariable type, int n, int k, int j, int i, Real v);
  void PrintActiveRegion(const DvceArray5D<Real> &data);
  void PrintAll(const DvceArray5D<Real> &data);

  // small functions
  int GetCurrentNumberOfCells() { return 1<<current_level_; }
  int GetNumberOfLevels() { return nlevel_; }
  int GetCurrentLevel() { return current_level_; }
  int GetLevelShift() { return nlevel_ - 1 - current_level_; }
  int GetSize() { return indcs_.nx1; }
  int GetGhostCells() { return ngh_; }
  Real GetRootDx() { return rdx_; }
  auto GetCurrentData() { return u_[current_level_].d_view; }
  auto GetCurrentSource() { return src_[current_level_].d_view; }
  auto GetCurrentOldData() { return uold_[current_level_].d_view; }
  auto GetCurrentCoefficient() { return coeff_[current_level_].d_view; }
  // Level-indexed sibling of GetCurrentCoefficient(), for callers (e.g. cfc/) that
  // need the finest (or any specific) level's coeff_ array without depending on
  // current_level_'s transient state (which V-cycle progress mutates).
  DualArray5D<Real>& CoeffAtLevel(int lev) { return coeff_[lev]; }
  // Temporary diagnostic support (see cfc::MGCFCConformalFactorDriver::
  // DebugReportDefectByLevel, mg_cfc_conformal_factor.cpp) -- mirrors
  // GetCurrentData()/GetCurrentData_h() exactly, just for def_ instead of u_.
  auto GetCurrentDefect() { return def_[current_level_].d_view; }
  auto GetCurrentDefect_h() { return def_[current_level_].h_view; }
  auto GetCurrentData_h() { return u_[current_level_].h_view; }
  auto GetCurrentSource_h() { return src_[current_level_].h_view; }
  auto GetCurrentOldData_h() { return uold_[current_level_].h_view; }
  bool OnHost() const { return on_host_; }


  // actual implementations of Multigrid operations (templated on view type)
  template <typename ViewType>
  void Restrict(ViewType &dst, const ViewType &src,
                int nvar, int il, int iu, int jl, int ju, int kl, int ku, bool th);
  template <typename ViewType>
  void ProlongateAndCorrect(ViewType &dst, const ViewType &src,
    int il, int iu, int jl, int ju, int kl, int ku, int fil, int fjl, int fkl, bool th);
  template <typename ViewType>
  void FMGProlongate(ViewType &dst, const ViewType &src,
    int il, int iu, int jl, int ju, int kl, int ku, int fil, int fjl, int fkl);

  // Physics-dependent operations templated on view type and stencil.
  // The stencil functor must provide:
  //   Real Apply(const ViewType&, const ViewType&, int m, int v, int k, int j, int i)
  //   Real omega_over_diag
  // Declared here, defined out-of-line below (after MultigridDriver's full
  // definition): the body calls MultigridDriver::GetCoffset() through pmy_driver_,
  // whose type (MultigridDriver*) doesn't depend on this method's template
  // parameters, so two-phase lookup requires MultigridDriver to be complete at the
  // point of definition, not merely at instantiation.
  template <typename ViewType, typename StencilOp>
  void Smooth(ViewType &u, const ViewType &src, const ViewType &coeff,
              const ViewType &matrix, const StencilOp &stencil, int rlev,
              int il, int iu, int jl, int ju, int kl, int ku, int color, bool th);

  template <typename ViewType, typename StencilOp>
  void CalculateDefect(ViewType &def, const ViewType &u, const ViewType &src,
                       const ViewType &coeff, const ViewType &matrix,
                       const StencilOp &stencil, int rlev,
                       int il, int iu, int jl, int ju, int kl, int ku, bool th) {
    using ExeSpace = typename ViewType::execution_space;
    auto brdx = [this]() {
      if constexpr (std::is_same_v<ExeSpace, HostExeSpace>)
        return block_rdx_.h_view;
      else
        return block_rdx_.d_view;
    }();
    int rlev_l = rlev;
    par_for("Multigrid::CalculateDefect", ExeSpace(), 0, nmmb_-1, kl, ku, jl, ju, il, iu,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real dx = (rlev_l <= 0) ? brdx(m) * static_cast<Real>(1<<(-rlev_l))
                              : brdx(m) / static_cast<Real>(1<<rlev_l);
      Real idx2 = 1.0 / (dx * dx);
      def(m,0,k,j,i) = src(m,0,k,j,i) - stencil.Apply(u, coeff, m, 0, k, j, i) * idx2;
    });
  }

  template <typename ViewType, typename StencilOp>
  void CalculateFASRHS(ViewType &src, const ViewType &u, const ViewType &coeff,
                       const ViewType &matrix, const StencilOp &stencil, int rlev,
                       int il, int iu, int jl, int ju, int kl, int ku, bool th) {
    using ExeSpace = typename ViewType::execution_space;
    auto brdx = [this]() {
      if constexpr (std::is_same_v<ExeSpace, HostExeSpace>)
        return block_rdx_.h_view;
      else
        return block_rdx_.d_view;
    }();
    int rlev_l = rlev;
    par_for("Multigrid::CalculateFASRHS", ExeSpace(), 0, nmmb_-1, kl, ku, jl, ju, il, iu,
    KOKKOS_LAMBDA(const int m, const int k, const int j, const int i) {
      Real dx = (rlev_l <= 0) ? brdx(m) * static_cast<Real>(1<<(-rlev_l))
                              : brdx(m) / static_cast<Real>(1<<rlev_l);
      Real idx2 = 1.0 / (dx * dx);
      src(m,0,k,j,i) += stencil.Apply(u, coeff, m, 0, k, j, i) * idx2;
    });
  }

  friend class MultigridDriver;
  friend class MultigridBoundaryValues;

 protected:
  MultigridDriver *pmy_driver_;
  MeshBlock *pmy_block_;
  MeshBlockPack *pmy_pack_;
  Mesh *pmy_mesh_;
  LogicalLocation loc_;
  RegionSize size_;
  RegionIndcs indcs_;
  BoundaryFlag mg_block_bcs_[6];
  int nlevel_, ngh_, nvar_, ncoeff_, nmatrix_, current_level_;
  int nmmbx1_, nmmbx2_, nmmbx3_;
  int nmmb_;
  bool on_host_;

  Real rdx_, rdy_, rdz_;
  Real defscale_;
  DualArray1D<Real> block_rdx_;
  DvceArray1D<int> fc_childx_, fc_childy_, fc_childz_;
  DualArray5D<Real> *u_, *def_, *src_, *uold_, *coeff_, *matrix_;
  // never allocated, but ~Multigrid delete[]s them: must start as nullptr (an
  // uninitialised value made the destructor run ~Coordinates on garbage -- the teardown
  // segfault in SharedAllocationRecord::decrement seen at the end of every CFC run)
  Coordinates *coord_ = nullptr, *ccoord_ = nullptr;
};


//! \class MultigridDriver
//  \brief Multigrid driver

class MultigridDriver {
 public:
  MultigridDriver(MeshBlockPack *pmbp, int invar);
  virtual ~MultigridDriver();

  auto GetRootData_h() { return mgroot_->GetCurrentData_h(); }
  auto GetRootOldData_h() { return mgroot_->GetCurrentOldData_h(); }
  auto GetRootSource_h() { return mgroot_->GetCurrentSource_h(); }
  // pure virtual function
  virtual void Solve(Driver *pdriver, int step, Real dt = 0.0) = 0;
  void PrepareForAMR();
  int GetCoffset() const { return coffset_; }
  MGNormScaling GetNormScaling() const { return norm_mode_; }
  // restart_state (outputs/restart_state.hpp): the finest level's u (the next solve's
  // warm start), MG ghosts included, to/from a(m, ns + v, ...) padded to ngh >= its ngh_
  int NumVars() const { return nvar_; }
  // R-273 item 3: the finest-state save/load may skip a stale block count only while the
  // owner (CFC) runs with residual_scale f = 0 (no solve, so no ReallocateForAMR since the
  // last regrid; C-230). With f > 0 a count mismatch means a regrid the multigrid did not
  // see: FATAL. Set by CFC::SetResidualScale every stage; default false (counts must match).
  void SetStaleStateAllowed(bool a) { stale_state_ok_ = a; }
  // R-275 item 6: CFC::InitializeMetric's solves (on = true) use their own V-cycle cap
  // (<cfc> init_mg_max_vcycles, default 40 = the evolution cap, bitwise); reaching it there is
  // a WARNING, not the evolution's FATAL, and a non-finite defect there stops the run.
  // Off restores the evolution cap of 40.
  void SetInitSolve(bool on, int cap) { init_solve_ = on; max_vcycles_ = on ? cap : 40; }
  void SaveFinestState(DvceArray5D<Real> &dst, int ns, int ngh);
  // zero the finest level's solution (the next solve's initial guess): the regrid
  // re-solve's cold start for solvers without a seed (C-102)
  void ZeroFinestSolution();
  void LoadFinestState(const DvceArray5D<Real> &src, int ns, int ngh);
  Real TotalDefectNorm();
  // Same channel combination as TotalDefectNorm, applied to the source (max norm for
  // mg_norm = max, volume-weighted L2 otherwise). Reference for mg_rtol_ref = source.
  Real TotalSourceNorm();
  // Name used in the <cfc>/mg_log lines (the two vector-Poisson instances differ).
  void SetLogName(const std::string &name) { mg_log_name_ = name; }
  // <cfc> mg_regrid_norm (R-218 item 1): a temporary convergence override, used only around
  // the post-regrid re-solve (CFC::ReinitializeMetricForAMR). Begin saves norm_mode_, eps_ and
  // rtol_ and sets (mode, eps, rtol 0: an absolute target); End restores them. Nothing else
  // changes (mg_min_vcycles, the stall rule for eps_ > 0, the 40-cycle limit).
  void BeginConvergenceOverride(MGNormScaling mode, Real eps) {
    ovr_norm_ = norm_mode_; ovr_eps_ = eps_; ovr_rtol_ = rtol_;
    norm_mode_ = mode; eps_ = eps; rtol_ = 0.0;
  }
  void EndConvergenceOverride() { norm_mode_ = ovr_norm_; eps_ = ovr_eps_; rtol_ = ovr_rtol_; }
  // the last SolveMG()'s V-cycle count and its initial / final defect (TotalDefectNorm),
  // and the number of SolveMG() calls so far (<cfc> mg_log_vcycles, R-201): diagnostics only
  int LastNVcycle() const { return last_nvcycle_; }
  Real LastDef0() const { return last_def0_; }
  Real LastDef() const { return last_def_; }
  int64_t NSolve() const { return nsolve_; }
  // Damping factor applied to the FAS coarse-grid correction (u - uold) before
  // it's prolongated back onto the next-finer level, in ComputeCorrection() and
  // ProlongateAndCorrectOctets() alike. Default 1.0 = undamped (every existing
  // caller -- gravity, the CFC vector-Poisson solvers -- gets byte-identical
  // behavior). Note: this knob does NOT explain psi's outer Picard loop
  // converging to the wrong answer for a compact migration-test star (already
  // ruled out -- see src/cfc/DEVELOPMENT.md item 24), so don't re-try it there.
  virtual Real CorrectionOmega() const { return 1.0; }
  void MGRootBoundary();
  void TransferFromBlocksToRoot(bool initflag);
  void TransferFromRootToBlocks(bool folddata);

  // per-cell octet operations (Athena++ style)
  void InitializeOctets();
  void SmoothOctets(int color);
  void RestrictOctets();
  void ProlongateAndCorrectOctets();
  void FMGProlongateOctets();
  void SetBoundariesOctets(bool fprolong, bool folddata);
  void ProlongateOctetBoundaries(MGOctet &oct,
       std::vector<Real> &cbuf, std::vector<Real> &cbufold,
       int nvar, const std::vector<bool> &ncoarse, bool folddata);
  void StoreOldDataOctets();
  void CalculateFASRHSOctets();
  void ZeroClearOctets();
  void RestrictFMGSourceOctets();
  void PreRestrictOctetU();
  void RestrictCoeffOctets();
  void RestrictOctetsBeforeTransfer();
  void SetOctetBoundariesBeforeTransfer(bool folddata);
  void SetOctetBoundarySameLevel(MGOctet &dst, const MGOctet &src,
       std::vector<Real> &cbuf, std::vector<Real> &cbufold,
       int nvar, int ox1, int ox2, int ox3, bool folddata);
  void SetOctetBoundaryFromCoarser(const Real *un,
       const Real *unold,
       std::vector<Real> &cbuf, std::vector<Real> &cbufold,
       int nvar, int un_nc, const LogicalLocation &loc,
       int ox1, int ox2, int ox3, bool folddata);
  void ApplyPhysicalBoundariesOctet(MGOctet &oct, bool fcbuf, Real *alt = nullptr);

  // physics-dependent octet operations (virtual, overridden in derived drivers)
  virtual void SmoothOctet(MGOctet &oct, int rlev, int color) = 0;
  virtual void CalculateDefectOctet(MGOctet &oct, int rlev) = 0;
  virtual void CalculateFASRHSOctet(MGOctet &oct, int rlev) = 0;
  virtual void ProlongateOctetBoundariesFluxCons(MGOctet &oct,
       std::vector<Real> &cbuf, const std::vector<bool> &ncoarse);

  DualArray2D<Real> rootbuf_;

  TaskStatus PhysicalBoundary(Driver *pdrive, int stag);

  void AllocateMultipoleCoefficients();
  void CalculateMultipoleCoefficients();
  // <job> checksum_cycles (utils/chksum.hpp; R-087 item 10 follow-up): this rank's exact
  // checksums of the MG state (block levels, root, octets, multipole moments) at one point
  // of the solve; x (e.g. a defect norm) is written as its bit pattern
  void MGChk(const char *where, Real x = 0.0, bool task = false);
  // MG task-list tasks wrapped so a completed task records MGChk("<task>") (a no-op
  // unless <job> checksum_cycles is active)
  template <typename F>
  auto MGT(F f, const char *name) {
    return [this, f, name](Driver *d, int s) -> TaskStatus {
      TaskStatus st = (this->*f)(d, s);
      if (st == TaskStatus::complete) MGChk(name, 0.0, true);
      return st;
    };
  }
  void ScaleMultipoleCoefficients();
  void CalculateCenterOfMass();

  // Settable center for the mg_robin BC (default (0,0,0), matching every existing
  // caller's assumption that the source sits at the coordinate origin -- see
  // robin_center_'s own doc comment below). Needed because a composing (not
  // inheriting) owner like cfc::CFC cannot write the protected robin_center_
  // directly; unlike mpo_ (written straight from within a MultigridDriver
  // subclass's own constructor), this is a genuine cross-class setter.
  void SetRobinCenter(Real x, Real y, Real z);

  friend class Multigrid;

 protected:
  void CheckBoundaryFunctions();
  void SubtractAverage(MGVariable type);
  void SetupMultigrid(Real dt, bool ftrivial);
  void FMGProlongate(Driver *pdriver);
  void OneStepToFiner(Driver *pdriver,int nsmooth);
  void OneStepToCoarser(Driver *pdriver,int nsmooth);
  void SolveVCycle(Driver *pdriver,int npresmooth, int npostsmooth);
  void SolveFMG(Driver *pdriver);
  void SolveMG(Driver *pdriver);
  // <job> mg_zero_hierarchy (debug, C-102 restart-at-regrid): zero every MG array but the
  // finest level's u (initial guess) and src at the start of each solve
 public:
  static inline bool zero_hierarchy_ = false;
 protected:
  void ZeroHierarchy();
  void SolveFMGCoarser();
  void SolveIterative(Driver *pdriver);
  void SolveIterativeFixedTimes(Driver *pdriver);
  void AssembleTasks(std::map<std::string, std::shared_ptr<TaskList>> tl);
  TaskStatus SendBoundary(Driver *pdrive, int stag);
  TaskStatus RecvBoundary(Driver *pdrive, int stag);
  TaskStatus StartReceive(Driver *pdrive, int stag);
  TaskStatus StartReceiveFluxCons(Driver *pdrive, int stag);
  TaskStatus StartReceiveForProlongation(Driver *pdrive, int stag);
  TaskStatus ClearBoundary(Driver *pdrive, int stag);
  TaskStatus ClearBoundaryFluxCons(Driver *pdrive, int stag);
  TaskStatus SendBoundaryFluxCons(Driver *pdrive, int stag);
  TaskStatus SendBoundaryForProlongation(Driver *pdrive, int stag);
  TaskStatus ReceiveBoundaryFluxCons(Driver *pdrive, int stag);
  TaskStatus ReceiveBoundaryForProlongation(Driver *pdrive, int stag);
  TaskStatus SmoothRed(Driver *pdrive, int stag);
  TaskStatus SmoothBlack(Driver *pdrive, int stag);
  TaskStatus Smooth(Driver *pdrive, int stag);
  TaskStatus Restrict(Driver *pdrive, int stag);
  TaskStatus Prolongate(Driver *pdrive, int stag);
  TaskStatus ComputeCorrectionTask(Driver *pdrive, int stag);   // K-028 mg_correction_refill
  TaskStatus FMGProlongateTask(Driver *pdrive, int stag);
  TaskStatus ProlongateBoundary(Driver *pdrive, int stag);
  TaskStatus ProlongateBoundaryForProlongation(Driver *pdrive, int stag);
  TaskStatus FillCoarseBoundary(Driver *pdrive, int stag);
  TaskStatus ProlongateFCBoundary(Driver *pdrive, int stag);
  TaskStatus CalculateFASRHS(Driver *pdrive, int stag);
  TaskStatus StoreOldData(Driver *pdrive, int stag);
  TaskStatus ClearRecv(Driver *pdrive, int stag);
  TaskStatus ClearSend(Driver *pdrive, int stag);
  void SetMGTaskListToFiner(int nsmooth, int ngh, int flag=0);
  void SetMGTaskListFMGProlongate(int ngh);
  void SetMGTaskListToCoarser(int nsmooth, int ngh);
  void DoTaskListOneStage();

  virtual void SolveCoarsestGrid();
  // compute_defect = false reuses def_ from the previous call (cfc_opt item D); default as before
  Real CalculateDefectNorm(MGNormType nrm, int n, bool compute_defect = true);
  Real CalculateSourceNorm(MGNormType nrm, int n);
  void CalculateMatrix(Real dt);
  // Reads <block>/mg_rtol_ref, mg_log and mg_stall_cycles (R-058); defaults keep today's
  // behavior.
  void ReadConvergenceOptions(ParameterInput *pin, const std::string &block);
  // One mg_log line per SolveIterative call (rank 0 prints; all ranks take part).
  void LogSolve(int niter, Real def0, Real def, Real ref, Real target, double wall);
  Multigrid* FindMultigrid(int tgid);
  // container to hold names of TaskIDs
  MultigridTaskIDs id;

  // small functions
  int GetNumMultigrids() { return nblist_[global_variable::my_rank]; }

  int nranks_, nthreads_, nbtotal_, nvar_, ncoeff_, nmatrix_, mode_;
  int locrootlevel_, nrootlevel_, nmblevel_, ntotallevel_, nreflevel_, maxreflevel_;
  int current_level_, fmglevel_;
  int *nslist_, *nblist_, *nvlist_, *nvslist_, *nvlisti_, *nvslisti_,
                          *nclist_, *ncslist_, *ranklist_;
  int nrbx1_, nrbx2_, nrbx3_;
  BoundaryFlag mg_mesh_bcs_[6];
  Mesh *pmy_mesh_;
  MeshBlockPack *pmy_pack_;
  Multigrid *mgroot_;
  Multigrid *mglevels_;
  Multigrid *pmg;
  bool fsubtract_average_, needinit_;
  int amr_seq_;  // tracks cumulative AMR events to detect mesh changes
  Real last_ave_;
  Real eps_;
  MGNormScaling norm_mode_;   // legacy = today's unweighted, summed norm
  // <cfc> mg_norm_ref_volume (CFC drivers only; <= 0 = the default, the root-grid volume):
  // the volume the l1/l2 defect integral is divided by. With the root volume, the rms
  // defect of the same local error falls as 1/sqrt(V_root), so a bigger box converges
  // less (Q6 vs Q1, C-040); a fixed reference volume makes the threshold box-independent.
  Real norm_ref_vol_ = 0.0;
  Real rtol_;                 // <= 0 disables the relative criterion
  // R-058 (cfc a0bd94a4 + 67af832e). rtol_source_: the relative target is rtol_ x the
  // source norm ||F(u=0)|| (TotalSourceNorm) instead of rtol_ x the initial defect.
  // mg_log_: 0 off; 1 one MGLOG line per solve (V-cycles, wall, initial/final convergence
  // norm, reference, target, final volume-weighted L2 and max |defect|, source norms);
  // 2 also the position and refinement level of max |defect|. Off by default, and when off
  // nothing of it is evaluated, so production arithmetic is unchanged.
  // mg_stall_cycles_ (mg_norm = max only): a stall is this many consecutive V-cycles that
  // fail to cut the best defect so far by 10%. In-class initialisers, so every driver
  // (gravity included) gets the defaults without depending on its constructor.
  bool rtol_source_ = false;
  int mg_log_ = 0;
  int mg_stall_cycles_ = 3;
  // K-028 (wip/kerr): <block> mg_physbc_after_fc (default false). On: ProlongateFCBoundary
  // re-applies PhysicalBoundary after ProlongateFCMG, so physical-face edge ghosts beside a
  // coarser face neighbour reflect the current fine-coarse ghosts, not the previous fill's.
  bool physbc_after_fc_ = false;
  // K-028 (wip/kerr): <block> mg_octet_cbuf_center (default false). On: SetBoundariesOctets
  // fills the coarse buffer's centre (this octet's restricted value) BEFORE the physical BC
  // reflects the buffer, so the buffer cell across a physical face is -centre (zerofixed)
  // rather than -0 (the centre was filled only later, in ProlongateOctetBoundaries).
  bool octet_cbuf_center_ = false;
  // K-028l (wip/kerr): <block> mg_root_buf_refresh (default false). On: every root-grid
  // modification (MarkRootDeviceModified) also marks the octets' flat copy of the root
  // (root_u_buf_/root_uold_buf_, BuildRootFlatBuffers) stale. Off: the copy is rebuilt only
  // after TransferFromBlocksToRoot, so level-0 octets beside root-level (coarser) cells read
  // the root as it was before the root's own smoothing/correction in this V-cycle.
  bool root_buf_refresh_ = false;
  // K-028l (wip/kerr): <block> mg_octet_xfer_oldbc (default false). On: in
  // SetOctetBoundariesBeforeTransfer (the octets' ghosts that SetFromRootGrid copies into the
  // coarsest block level, u AND uold, before the first block-level Prolongate forms u - uold
  // there), (1) the coarse buffers' centres (cbuf_, and cbufold_ with folddata) are filled
  // before the physical BC reflects them, and (2) the physical BC is applied to cbufold_ and
  // oct.uold as well as to cbuf_ and oct.u. Off: cbufold_'s cells across a physical face stay
  // 0 while cbuf_'s are reflections, so where a coarser neighbour sits beside a physical face
  // the prolongated u and uold ghosts differ by a term in u itself, a correction that does not
  // vanish at convergence (the K-028 junction floor).
  bool octet_xfer_oldbc_ = false;
  // K-028 (wip/kerr): <block> mg_correction_refill (default false). On: in the block levels'
  // to-finer step the correction u - uold is formed on the coarse level BEFORE its boundary
  // fill, and the fill (exchange, PhysicalBoundary, FC ghosts) then acts on the correction, so
  // the prolongated correction's ghosts are a fill of the correction itself rather than the
  // difference of two fills made at different times.
  bool correction_refill_ = false;
  bool correction_first_step_ = false;
  std::string mg_log_name_ = "mg";
  MGNormScaling ovr_norm_ = MGNormScaling::legacy;   // BeginConvergenceOverride's saved state
  Real ovr_eps_ = -1.0, ovr_rtol_ = 0.0;
  int niter_, npresmooth_, npostsmooth_;
  // <cfc> mg_min_vcycles (CFC drivers; default 0 = off, bitwise): SolveIterative does at
  // least this many V-cycles even when the warm start's defect is already <= the target
  // (R-201: with 0, such a solve does none and the metric lags the matter)
  int min_vcycles_ = 0;
  int max_vcycles_ = 40;      // SolveIterative's V-cycle cap (R-275 item 6: see SetInitSolve)
  bool init_solve_ = false;   // inside CFC::InitializeMetric (see SetInitSolve)
  int last_nvcycle_ = 0;
  Real last_def0_ = 0.0, last_def_ = 0.0;
  int64_t nsolve_ = 0;
  int os_, oe_;
  int coffset_;
  int fprolongation_;
  int fshowdef_;
  int mg_verbose_;

  bool full_multigrid_;
  int fmg_ncycle_;

 public:
  MGTimers mg_timers_;
  // Human-readable name of this solver instance (psi / alpha_psi / X^i / beta^i),
  // used only to label MGTimers output. Set by the subclass constructor.
  std::string mg_label_ = "mg";
  // True when <cfc>/mg_verbose > 0, i.e. when MGScopedTimer should do anything.
  // Gating on this keeps the extra Kokkos::fence()es out of production runs.
  bool MGTimingOn() const { return mg_verbose_ > 0; }
  // Every constructed driver registers here so Driver::Finalize() can print all
  // four CFC solvers' timers without reaching into cfc:: internals.
  static std::vector<MultigridDriver*> mg_all_drivers_;
  static void PrintAllTimers(double wall_sec);
  static void ResetAllTimers();
  // Driver phase timers (<time> phase_timers, R-062 item 2): wall time of the CFC
  // multigrid Solve() calls, fenced (MGScopedTimer); also counts solves during a regrid.
  static bool phase_on;
  static double phase_solve_sec;

 protected:
  // Source masking (zero source outside mask_radius_)
  Real mask_radius_;
  Real mask_origin_[3];

  // Multipole expansion boundary conditions
  int mporder_;     // -1: disabled, 0: detected but not yet configured, 2 or 4: active
  int nmpcoeff_;    // number of multipole coefficients (per channel)
  // Per-channel moments, flat-indexed mpcoeff_[v*25+c] (fixed stride of 25 = the
  // l=4 max regardless of nmpcoeff_'s actual value, matching the pre-existing
  // single-channel convention). kMaxMultipoleChannels caps nvar_ for any driver
  // that enables multipole BCs (gravity: 1; CFC's vector Poisson solver: 3).
  static constexpr int kMaxMultipoleChannels = 4;
  Real mpcoeff_[kMaxMultipoleChannels*25];
  // Device copy, flat/1D (not 2D) so a raw v*25 pointer offset into it is always
  // contiguous regardless of Kokkos layout -- mirrors MGOctet's own manual flat
  // indexing for the same reason.
  DvceArray1D<Real> d_mpcoeff_;
  Real mpo_[3];     // multipole expansion origin
  bool autompo_;    // automatically compute center of mass as origin
  bool nodipole_;   // suppress dipole moment (assume origin = center of mass)
  void SyncMultipoleToDevice();

  // Robin (ghost = interior_anchor * (r_anchor/r_ghost)^robin_order_) boundary
  // conditions -- an isolated 1/r^n falloff enforced locally, with no multipole-
  // moment integral (and hence no dependence on src_/coeff_ or MPI reductions).
  // Only active on faces a subclass sets to BoundaryFlag::mg_robin.
  int robin_order_;

  // Center subtracted from r_anchor/r_ghost before the Robin falloff is evaluated
  // (CFC_PUNCTURE_TDE_PLAN.md Sec 3.10/Sec 5 Phase A item 8) -- default (0,0,0), the
  // exact behavior every caller had before this existed (a bit-for-bit no-op unless
  // SetRobinCenter() is called). Same shape as mask_origin_ above, a cleaner template
  // here than mpo_ since it carries no multipole-expansion baggage.
  Real robin_center_[3];

  // per-cell octets (Athena++ style)
  std::vector<MGOctet> *octets_;
  std::unordered_map<LogicalLocation, int, LogicalLocationHash> *octetmap_;
  std::vector<bool> *octetbflag_;
  int *noctets_;
  std::vector<Real> cbuf_, cbufold_;  // scratch buffers for boundary exchange
  std::vector<bool> ncoarse_;         // 3x3x3 flags for coarser neighbors

  // Contiguous per-level buffers backing MGOctet raw pointers.
  // Layout: octet_stride_ consecutive Reals per octet (nvar*nc*nc*nc).
  std::vector<Real> *oct_u_buf_, *oct_def_buf_, *oct_src_buf_, *oct_uold_buf_;
  int octet_stride_;  // elements per octet = nvar * nc^3

  // Optional per-point coefficient storage, same contiguous-per-level-
  // buffer pattern as oct_u_buf_ above. Zero-sized (harmless) unless a subclass
  // sets ncoeff_ > 0 -- see MGOctet::coeff's doc comment.
  std::vector<Real> *oct_coeff_buf_;
  int octet_coeff_stride_;  // elements per octet = ncoeff_ * nc^3

  std::vector<Real> root_u_buf_, root_uold_buf_;
  int root_buf_nc_;
  bool root_flat_buf_stale_;
  bool stale_state_ok_ = false;   // see SetStaleStateAllowed
  // cfc_opt item D (cfc 1203e091, ported to proj/tde without cfc's mgprof hooks): the zero-guess
  // source norms ||F(u=0)|| of every channel, computed once per solve by ComputeSourceNorms (one
  // save/zero/defect/restore of u) and read by TotalSourceNorm and LogSolve, which formerly redid
  // that evaluation per channel and per norm. Valid only inside one SolveIterative call (cleared
  // at its start; both consumers run only there). src_l2mode_ is filled only when norm_mode_ is
  // neither max nor rms (TotalSourceNorm, legacy).
  bool src_norms_valid_ = false;
  std::vector<Real> src_max_, src_l2rms_, src_l2mode_;
  void ComputeSourceNorms();
  // ATHENAK_MG_SRCNORM_CHECK=1 (environment, read once; off by default): also run the former
  // per-call path and require every value to be == (MGSRCNORM ... OK lines, or FATAL).
  int srcnorm_check_ = -1;
  void BuildRootFlatBuffers();
  void SyncRootToHost();
  void SyncRootToDevice();

  enum class RootSyncState { SYNCED, HOST_MODIFIED, DEVICE_MODIFIED };
  RootSyncState root_sync_state_;
  void MarkRootDeviceModified();

 private:
  int nb_rank_;
};

// Out-of-line definition of Multigrid::Smooth -- see the declaration's
// comment above for why.
template <typename ViewType, typename StencilOp>
void Multigrid::Smooth(ViewType &u, const ViewType &src, const ViewType &coeff,
                        const ViewType &matrix, const StencilOp &stencil, int rlev,
                        int il, int iu, int jl, int ju, int kl, int ku, int color,
                        bool th) {
  using ExeSpace = typename ViewType::execution_space;
  auto brdx = [this]() {
    if constexpr (std::is_same_v<ExeSpace, HostExeSpace>)
      return block_rdx_.h_view;
    else
      return block_rdx_.d_view;
  }();
  int rlev_l = rlev;
  Real odiag = stencil.omega_over_diag;
  color ^= pmy_driver_->GetCoffset();
  par_for("Multigrid::Smooth", ExeSpace(), 0, nmmb_-1, kl, ku, jl, ju,
  KOKKOS_LAMBDA(const int m, const int k, const int j) {
    Real dx = (rlev_l <= 0) ? brdx(m) * static_cast<Real>(1<<(-rlev_l))
                            : brdx(m) / static_cast<Real>(1<<rlev_l);
    Real dx2 = dx * dx;
    const int c = (color + k + j) & 1;
    for (int i = il + c; i <= iu; i += 2) {
      Real lap = stencil.Apply(u, coeff, m, 0, k, j, i);
      u(m,0,k,j,i) -= (lap - src(m,0,k,j,i)*dx2) * odiag;
    }
  });
}

struct MGPerLevelIndcs {
  MeshBufferIndcs isame, icoar, ifine;
  // zero for the slots compute_send/compute_recv leave unset (isame on fine sub-slots):
  // ComputePerLevelIndices sizes the buffers from the max over all three (C-077)
  int isame_ndat = 0, icoar_ndat = 0, ifine_ndat = 0;
};

// cfc_opt item A: one active (MeshBlock, neighbour) pair of a PackMG or UnpackMG round at one
// MG level. The box is copied verbatim from send_mg_indcs_/recv_mg_indcs_; buf points at the
// start of the pair's payload (pack: where to write, unpack: where to read), element bi of the
// payload being the same bi the per-slot kernels used. POD, so a View of it is device-safe.
struct MGPackPair {
  int m;          // local MeshBlock index
  int n;          // neighbour slot (self-check and diagnostics only)
  int use_cbuf;   // pack: read coarse_buf_ (send to coarser); unpack: write coarse_buf_
  int off_rank;   // neighbour on another rank (self-check of has_cross_rank)
  int il, ni, jl, nj, kl, nk;
  Real *buf;
};

class MultigridBoundaryValues : public MeshBoundaryValuesCC {
 public:
  static constexpr int kMaxMGLevels = 20;

  MultigridBoundaryValues(MeshBlockPack *pmbp, ParameterInput *pin,
                          bool coarse, Multigrid *pmg);
  ~MultigridBoundaryValues();

  void RemapIndicesForMG();
  void ComputePerLevelIndices();

  // pack/restrict fluxes at fine/coarse boundaries into boundary buffers and send
  TaskStatus PackAndSendMG(const DvceArray5D<Real> &u);
  TaskStatus RecvAndUnpackMG(DvceArray5D<Real> &u);
  // InitRecvMG switches to this level's rank-packed state (StartReceive); PostRecvMG posts
  // the receives, called by SendBoundary right after PackAndSendMG (see unpack_unfenced_)
  TaskStatus InitRecvMG(const int nvars);
  TaskStatus PostRecvMG();
  TaskStatus ClearSendMG();
  TaskStatus ClearRecvMG();

  // New FC communication via pack/send/recv/unpack infrastructure
  void FillCoarseMG(const DvceArray5D<Real> &u);
  TaskStatus ProlongateFCMG(DvceArray5D<Real> &u);

  DvceArray5D<Real> coarse_buf_;
  // <job> checksum_cycles (MultigridDriver::MGChk): this rank's boundary buffers
  void ChkBuffers(int cycle, int stage, const std::string &name, int k);

  MGPerLevelIndcs send_mg_indcs_[56][kMaxMGLevels];
  MGPerLevelIndcs recv_mg_indcs_[56][kMaxMGLevels];

 private:
  Multigrid *pmy_mg;
  // The aggregate recv buffer is read by UnpackMG, which RecvAndUnpackMG only launches
  // (asynchronous); re-posting MPI_Irecv into it while that kernel may still run lets MPI
  // overwrite it mid-read (the C-091 write-after-read race behind the run-to-run
  // non-determinism). The receives are therefore posted after PackAndSendMG's pre-send
  // fence, which completes every earlier kernel (C-092). unpack_unfenced_ records an
  // UnpackMG launch not yet followed by a fence; PostRecvMG fences itself (and counts it)
  // if a fence is ever missing, e.g. receives without a cross-rank send.
  bool unpack_unfenced_ = false;
  long fallback_fences_ = 0;

  // cfc_opt item A: per-MG-level cached lists of the active (MeshBlock, neighbour) pairs that
  // PackMG/UnpackMG act on (formerly one team per nmb*nnghbr*nvar slot, empty ones included).
  // A slot is rebuilt when its key changes: mesh AMR/load-balance sequence number, nmb, nvar,
  // the fine/coarse skip, and the data pointers of every buffer a list entry can point into
  // (the level's aggregate send/recv buffers and offset maps, sendbuf[n].vars, recvbuf[n].vars).
  // Incremented wherever a buffer a list entry can point into is (re)allocated
  // (BuildRankPackedMGMetadata, RemapIndicesForMG, ComputePerLevelIndices), so a list is
  // rebuilt even if a new allocation happens to reuse an old address.
  long mg_buf_gen_ = 0;
  struct MGPackListLevel {
    bool built = false;
    long buf_gen = -1;
    int seq = -1, nmb = -1, nvar = -1;
    bool skip_fc = false;
    const void *agg_send = nullptr, *agg_recv = nullptr;
    const void *soff = nullptr, *roff = nullptr;
    std::array<const void*, 112> buf_ptrs{};   // sendbuf[0..55].vars, recvbuf[0..55].vars
    int npairs = 0;
    bool has_cross_rank = false;
    Kokkos::View<MGPackPair*, DevMemSpace> pack, unpack;
  };
  std::vector<MGPackListLevel> mg_pl_cache_;
  // MG levels with at most this many cells per direction use a RangePolicy over (pair, variable)
  // with serial cell loops ("PackMGFlat"/"UnpackMGFlat"); larger levels use one team per (pair,
  // variable). Both forms copy the same elements. 8 measured fastest with 16 equal (cfc_opt T2a,
  // T2a': warm set 2.74 -> 1.79 s at 8, 1.93 s with teams everywhere, 2.14 s flat everywhere).
  static constexpr int kMGPackFlatMaxCells = 8;
  // ATHENAK_MG_PACKLIST_CHECK=1 (environment, read once): verify every (re)built list against the
  // former per-slot selection on the host, and print the functor sizes. Off by default; see
  // src/cfc/DEVELOPMENT.md item 64.
  int mg_packlist_check_ = -1;
  bool mg_packlist_sizes_printed_ = false;
  MGPackListLevel &GetPackList(const int nvar, const int lev, const bool skip_fc);
  void CheckPackList(const MGPackListLevel &L, const int nvar, const int lev,
                     const bool skip_fc);
  std::vector<RankPackedVarEntry> mg_send_var_entries_;
  std::vector<RankPackedVarEntry> mg_recv_var_entries_;
  std::vector<RankPackedVarMessage> mg_send_var_msgs_;
  std::vector<RankPackedVarMessage> mg_recv_var_msgs_;
#if MPI_PARALLEL_ENABLED
  std::vector<MPI_Request> mg_send_var_reqs_;
  std::vector<MPI_Request> mg_recv_var_reqs_;
  std::vector<MPI_Request> mg_send_var_hdr_reqs_;
  std::vector<MPI_Request> mg_recv_var_hdr_reqs_;
#endif
  DvceArray1D<Real> mg_rank_sendbuf_vars_;
  DvceArray1D<Real> mg_rank_recvbuf_vars_;
  DvceArray1D<int> mg_rank_sendhdr_vars_;
  DvceArray1D<int> mg_rank_recvhdr_vars_;
  // Per-(MeshBlock,neighbour) base offsets into the rank-packed aggregate
  // buffers, dimensioned (nmb*nnghbr). For off-rank neighbours these hold the
  // entry's offset in mg_rank_{send,recv}buf_vars_; on-rank/non-existent/skipped
  // entries are -1. Built in BuildRankPackedMGMetadata so PackMG/UnpackMG can
  // read/write the aggregate buffer directly (fusing the former MGRankPackAgg /
  // MGRankUnpackScatter kernels). Send/recv entries are sorted so both ranks of
  // a pair agree on payload order with no header exchange (recv (m,n) == send
  // (lid,dn) for the same face exchange).
  DvceArray1D<int> mg_send_agg_offset_;
  DvceArray1D<int> mg_recv_agg_offset_;
  // Device-resident mirrors of the entry tables, used by fused pack/unpack kernels
  // to avoid issuing one Kokkos::deep_copy per entry. Rebuilt alongside the buffer
  // allocations in BuildRankPackedMGMetadata.
  DvceArray1D<RankPackedVarEntry> mg_send_var_entries_d_;
  DvceArray1D<RankPackedVarEntry> mg_recv_var_entries_d_;
  int mg_rankpack_level_cache_ = -1;
  int mg_rankpack_nvars_cache_ = -1;
  bool mg_rankpack_skipfc_cache_ = false;
  int mg_rankpack_mesh_seq_cache_ = -1;

#if MPI_PARALLEL_ENABLED
  void BuildRankPackedMGMetadata(const int nvars, const int lev, const bool skip_fc);
  // Per-level cache of rank-packed comm state. The single-slot cache (the
  // mg_rankpack_*_cache_ ints above) rebuilt metadata on every MG level
  // transition (~85x/cycle at 1 mb/GPU), each rebuild doing several device
  // allocations + H2D deep_copies that dominate when the payload is tiny. This
  // caches each level's state, built once and persisted across the many level
  // revisits in a V-cycle via write-back on level switch.
  struct MGRankPackLevelState {
    bool built = false;
    int nvars = -1;
    bool skip_fc = false;
    std::vector<RankPackedVarMessage> send_msgs, recv_msgs;
    std::vector<MPI_Request> send_reqs, recv_reqs;
    DvceArray1D<Real> sendbuf, recvbuf;
    DvceArray1D<int> send_off, recv_off;
  };
  std::vector<MGRankPackLevelState> mg_rp_cache_;
  int mg_rp_cache_seq_ = -1;     // mesh_seq the cache was built for (AMR invalidation)
  int mg_rp_active_level_ = -1;  // level whose state currently lives in the bare members
  long mg_req_completed_ = 0;    // in-flight requests completed before a drop (item 76)
  void SaveRankPackState(MGRankPackLevelState &s);
  void LoadRankPackState(const MGRankPackLevelState &s);
#endif
};

inline Real RestrictOne(const MGOctet &oct, int v, int fi, int fj, int fk) {
  return 0.125*(oct.U(v, fk,   fj,   fi)   + oct.U(v, fk,   fj,   fi+1)
               +oct.U(v, fk,   fj+1, fi)   + oct.U(v, fk,   fj+1, fi+1)
               +oct.U(v, fk+1, fj,   fi)   + oct.U(v, fk+1, fj,   fi+1)
               +oct.U(v, fk+1, fj+1, fi)   + oct.U(v, fk+1, fj+1, fi+1));
}

inline Real RestrictOneSrc(const MGOctet &oct, int v, int fi, int fj, int fk) {
  return 0.125*(oct.Src(v, fk,   fj,   fi)   + oct.Src(v, fk,   fj,   fi+1)
               +oct.Src(v, fk,   fj+1, fi)   + oct.Src(v, fk,   fj+1, fi+1)
               +oct.Src(v, fk+1, fj,   fi)   + oct.Src(v, fk+1, fj,   fi+1)
               +oct.Src(v, fk+1, fj+1, fi)   + oct.Src(v, fk+1, fj+1, fi+1));
}

inline Real RestrictOneDef(const MGOctet &oct, int v, int fi, int fj, int fk) {
  return 0.125*(oct.Def(v, fk,   fj,   fi)   + oct.Def(v, fk,   fj,   fi+1)
               +oct.Def(v, fk,   fj+1, fi)   + oct.Def(v, fk,   fj+1, fi+1)
               +oct.Def(v, fk+1, fj,   fi)   + oct.Def(v, fk+1, fj,   fi+1)
               +oct.Def(v, fk+1, fj+1, fi)   + oct.Def(v, fk+1, fj+1, fi+1));
}

// coeff_-flavored counterpart of RestrictOne/RestrictOneSrc/RestrictOneDef
// above, used by MultigridDriver::RestrictCoeffOctets() for a one-time (not
// per-V-cycle) coefficient restriction through the octet hierarchy --
// coeff_ is static for the whole solve, unlike u_/src_.
inline Real RestrictOneCoeff(const MGOctet &oct, int c, int fi, int fj, int fk) {
  return 0.125*(oct.Coeff(c, fk,   fj,   fi)   + oct.Coeff(c, fk,   fj,   fi+1)
               +oct.Coeff(c, fk,   fj+1, fi)   + oct.Coeff(c, fk,   fj+1, fi+1)
               +oct.Coeff(c, fk+1, fj,   fi)   + oct.Coeff(c, fk+1, fj,   fi+1)
               +oct.Coeff(c, fk+1, fj+1, fi)   + oct.Coeff(c, fk+1, fj+1, fi+1));
}

// access flat buffer of size (nvar, nc, nc, nc)
inline Real& BufRef(std::vector<Real> &buf, int nc, int v, int k, int j, int i) {
  return buf[((v*nc + k)*nc + j)*nc + i];
}
inline const Real& BufRef(const std::vector<Real> &buf, int nc,
                          int v, int k, int j, int i) {
  return buf[((v*nc + k)*nc + j)*nc + i];
}

KOKKOS_INLINE_FUNCTION
Real EvalMultipolePhi(Real x, Real y, Real z,
                      const Real *mpc, int order) {
  Real x2 = x*x, y2 = y*y, z2 = z*z;
  Real xy = x*y, yz = y*z, zx = z*x;
  Real r2 = x2 + y2 + z2;
  Real ir2 = 1.0/(r2+1.0e-30), ir1 = Kokkos::sqrt(ir2);
  Real ir3 = ir2*ir1, ir5 = ir3*ir2;
  Real hx2my2 = 0.5*(x2-y2);
  Real phis = ir1*mpc[0]
    + ir3*(mpc[1]*y + mpc[2]*z + mpc[3]*x)
    + ir5*(mpc[4]*xy + mpc[5]*yz + (3.0*z2-r2)*mpc[6]
         + mpc[7]*zx + mpc[8]*hx2my2);
  if (order == 4) {
    Real ir7 = ir5*ir2, ir9 = ir7*ir2;
    Real x2mty2 = x2-3.0*y2;
    Real tx2my2 = 3.0*x2-y2;
    phis += ir7*(y*tx2my2*mpc[9] + x*x2mty2*mpc[15]
               + xy*z*mpc[10] + z*hx2my2*mpc[14]
               + (5.0*z2-r2)*(y*mpc[11] + x*mpc[13])
               + z*(z2-3.0*r2)*mpc[12])
         + ir9*(xy*hx2my2*mpc[16]
               + 0.125*(x2*x2mty2-y2*tx2my2)*mpc[24]
               + yz*tx2my2*mpc[17] + zx*x2mty2*mpc[23]
               + (7.0*z2-r2)*(xy*mpc[18] + hx2my2*mpc[22])
               + (7.0*z2-3.0*r2)*(yz*mpc[19] + zx*mpc[21])
               + (35.0*z2*z2-30.0*z2*r2+3.0*r2*r2)*mpc[20]);
  }
  return phis;
}


#endif // MULTIGRID_MULTIGRID_HPP_
