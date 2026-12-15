#ifndef DYN_GRMHD_RESISTIVE_RESISTIVE_DYNGR_HPP_
#define DYN_GRMHD_RESISTIVE_RESISTIVE_DYNGR_HPP_
//========================================================================================
// AthenaXXX astrophysical plasma code
// Copyright(C) 2020 James M. Stone <jmstone@ias.edu> and the Athena code team
// Licensed under the 3-clause BSD License (the "LICENSE")
//========================================================================================
//! \file resistive_dyngr.hpp
//! \brief State and EOS-independent tasks of resistive GRMHD on the dyngr path
//!        (07_scoping_v2 §2.2, §2.3, §3.3, D2-D5).
//!
//! Owned data:
//!  * e0, e1  : face-centred densitised E~^i = sqrt(gamma) E^i on x_i faces
//!              (e1 holds E~^n for the RK register combination, like b1).
//!  * hfld    : edge fluxes h* of E~ (Ampere), updated by the CT kernel with e -> h.
//!  * qflx    : explicit convective charge current through each face (07 §2.3).
//!  * emc     : cell-centred undensitised Eulerian (E^x,E^y,E^z,B^x,B^y,B^z), set by c2p.
//!  * cwork   : cell work array of the implicit step: u^i, R_e^i, B^i, sdt.
//!  * doff    : resistive_d4 = offset|offset_emc only: persistent cell offset dE_c.
//! The Ohmic stiff sources of E~ are stored in Driver::impl_src_e.
//!
//! SMR (static refinement, 07 D3): E~ is restricted (face-area average) before and
//! prolongated (shared-face minmod + Toth-Roe internal, the B~ operators) after every
//! E~ ghost exchange; h* uses the FC edge flux correction; and after every update of
//! E~ the coarse face shared with finer blocks is overwritten by the area average of
//! the fine faces (fine->coarse message, CC flux-correction machinery on an alias of
//! E~), so the face flux of E~ is single valued and charge is conserved to roundoff.
//!
//! Scope (Step 3, 07 v2.19 §4.1): static ADM metric (coordinate source terms of the
//! total fluid + EM stress when it is not uniform), excision inside the horizon (A2),
//! static refinement only (no AMR), imex2/imex3. Unsupported configurations stop with a
//! fatal error.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "athena.hpp"
#include "parameter_input.hpp"
#include "tasklist/task_list.hpp"
#include "bvals/bvals.hpp"
#include "dyn_grmhd/resistive/resistive_params.hpp"
#include "dyn_grmhd/resistive/conductivity.hpp"
#include "dyn_grmhd/resistive/resistive_diagnostics.hpp"

class MeshBlockPack;
class Driver;

namespace resistive {

// cell layout of emc
enum {kEX = 0, kEY = 1, kEZ = 2, kBX = 3, kBY = 4, kBZ = 5, kNEMC = 6};
// cell layout of cwork; kWF/kWE (07 v2.8 §3.2.3(d)): flag bits of the last implicit solve
// (consumed and cleared by ResistiveC2P) and the cell E it returned (R if it failed)
enum {kWU = 0, kWR = 3, kWB = 6, kWS = 9, kWF = 10, kWE = 11, kNWORK = 14};
// kFlagFailed (resistive_d4 = offset|offset_emc|resplit only): the solve hard-failed
enum {kFlagSolved = 1, kFlagFallback = 2, kFlagFailed = 4};
// test-only probe (07 v2.9 §3.2.4(e), resistive_probe.hpp): per-cell implicit-solve
// record (reason, CellSolveResult flag bits, iterations, W of the ideal c2p on the
// pre-solve totals and its error code, W and E of the returned state) and the EdgeSolve
// split of the E~ edge EMF (unsloped four-cell average, sloped average, full value)
enum {kPReason = 0, kPFlags = 1, kPIter = 2, kPWIL = 3, kPILErr = 4, kPWSol = 5,
      kPE = 6, kNPST = 9};
enum {kPEdgeAvg = 0, kPEdgeSlope = 1, kPEdgeFull = 2, kNPEDGE = 9};
// Error-policy diagnostic (resistive_errdiag.cpp; <mhd> resistive_errdiag_dt > 0, single
// rank, output only). Per active cell, accumulated since the last dump: implicit-solve
// outcome counts (kE*), c2p outcome counts, conserved corrections (u0 change x dV); last
// c2p call: code bits, solver bits, p2c residuals |dD|, |dS|_g, |dtau| with E_split and
// E_avg, scales (tau + D of u0; fluid D + tau), W, b^2/(rho h), E^2 - B^2, E.B, B^2.
enum {kESolve = 0, kEConv, kERetry, kECont, kEPrestep, kEFloor, kEFA, kEFARej, kEBlend,
      kEIL, kEILFloor, kEFailed, kEKeep, kEFallback,
      kEC2P, kEErr, kEConsFloor, kEPrimFloor, kECeil, kEKeepst, kEErrNoCons, kEExc,
      kEDD, kEDS, kEDT = kEDS + 3,
      kECode, kESBits, kEPS, kEPA = kEPS + 3, kEEtot = kEPA + 3, kEFsc,
      kEW, kESigb, kEE2B2, kEEdB, kEB2,
      // maxima over the interval's c2p calls: |dtau|/F and |dtau|/(tau + D) (E_split),
      // over keepst calls and over all calls; keepst |dtau|/F with E_avg; keepst sum
      // |dtau| sqrt(gamma) dV
      kEKmT, kEKmE, kEKmTa, kEKsT, kEAmT, kEAmE, kNED};
// c2p code bits (kECode)
enum {kECKeepst = 1, kECErr = 2, kECConsFloor = 4, kECPrimFloor = 8, kECCeil = 16,
      kECExcised = 32};
// global per-call accumulators: per p2c class (kGN classes x kGStat), then per class the
// log10(|dtau|/fluid scale) histogram (E_split), then corrections and counts
enum {kGNormal = 0, kGOver = 1, kGKeepFA = 2, kGKeepIL = 3, kGKeepOther = 4, kGErr = 5,
      kGN = 6};
enum {kGSn = 0, kGSvol, kGSdD, kGSdS, kGSdT, kGSdTa, kGSmTe, kGSmT, kGSmD, kGSmS, kGSmTa,
      kGSmSa, kGStat};
enum {kGHBins = 20};
enum {kGCFloor = 0, kGCCeil = 1, kGCExc = 2, kGCN = 3};
enum {kGCn = 0, kGCdD, kGCdS, kGCdT = kGCdS + 3, kGCStat};
enum {kGOffHist = kGN*kGStat, kGOffCorr = kGOffHist + kGN*kGHBins,
      kGOffCnt = kGOffCorr + kGCN*kGCStat};
enum {kGCntErr = 0, kGCntErrNoCons, kGCntErrOver, kGCntKeepst, kGCntPrimFloor, kGCntD,
      kGCntT, kGCntN};
enum {kNEDG = kGOffCnt + kGCntN};

class ResistiveDynGR {
 public:
  ResistiveDynGR(MeshBlockPack *ppack, ParameterInput *pin);
  ~ResistiveDynGR();

  ResistiveParams params;
  Conductivity cond;
  NewtonStats newton;
  SigmaMHist hist;        // K5-run histogram, written to <basename>.rhist.txt
  ProtoLog plog;          // 07 v2.8 prototype eps_D4/FA-deficit, <basename>.rlog.txt
  RFailCount rfail;       // 07 v2.8 failure reasons, <basename>.rfail.txt
  // rfail radius origin, set by the pgen (e.g. the rotor centre); else a single bin
  bool rfail_center_set = false;
  Real rfail_center[3] = {0.0, 0.0, 0.0};

  DvceFaceFld4D<Real> e0, e1, coarse_e0;
  DvceFaceFld4D<Real> qflx;
  DvceEdgeFld4D<Real> hfld;
  DvceArray5D<Real> emc;
  DvceArray5D<Real> cwork;
  // resistive_d4 = offset|offset_emc only (07 v2.10 §3.2.5): persistent cell offset
  // dE_c = E_solve - FaceAvg(E~)/sqrt(gamma) (undensitised), set at the c2p after each
  // cell solve, restarted; (nmb, 3, n3, n2, n1)
  DvceArray5D<Real> doff;
  // 07 v2.15 §3.2.5(d') F-A: dE_c is set on active cells only and the ghosts are filled
  // by a same-level/SMR exchange (+ physical BCs) before each c2p. One boundary object
  // per round: the stage-1 pre-implicit c2p and the per-stage c2p (also used blocking at
  // the stage-0 initialisation, outside the task list).
  enum DoffRound {kDoffPre = 0, kDoffStage = 1, kNDoff = 2};
  MeshBoundaryValuesCC *pbval_doff[kNDoff] = {nullptr, nullptr};
  DvceArray5D<Real> coarse_doff = DvceArray5D<Real>("resist_cdoff", 1, 1, 1, 1, 1);
  bool DoffActive(int r, int stage) const;
  TaskStatus SendDoff(int r);  // (SMR restrict) + pack and send
  TaskStatus RecvDoff(int r);  // unpack, SMR prolongation, physical BCs
  void ExchangeDoffBlocking();
  // 07 v2.15 §3.2.5(d') F-B: after each cell solve, every ghost cell with a same-level
  // neighbour receives the neighbour's complete post-solve tuple (cwork, w0 incl.
  // scalars, temperature) before the face solve. Coarse/fine and physical-boundary
  // ghosts keep their own solve tuple (nothing is restricted or prolongated into them;
  // kWF holds bit flags). One boundary object per solve round: the two stage-1
  // pre-implicit solves and the per-stage solve.
  enum FBRound {kFBPre1 = 0, kFBPre2 = 1, kFBStage = 2, kNFB = 3};
  MeshBoundaryValuesCC *pbval_fb[kNFB] = {nullptr, nullptr, nullptr};
  DvceArray5D<Real> fbbuf = DvceArray5D<Real>("resist_fbbuf", 1, 1, 1, 1, 1);
  DvceArray5D<Real> coarse_fbbuf = DvceArray5D<Real>("resist_cfbbuf", 1, 1, 1, 1, 1);
  // item G duplicated-face exchange (own boundary object: also used inside the task
  // list by the drift diagnostic)
  MeshBoundaryValuesCC *pbval_dup = nullptr;
  DvceArray5D<Real> dupbuf = DvceArray5D<Real>("resist_dupbuf", 1, 1, 1, 1, 1);
  DvceArray5D<Real> coarse_dupbuf = DvceArray5D<Real>("resist_cdupbuf", 1, 1, 1, 1, 1);
  static bool FBActive(int r, int stage, int nexp_stages);
  TaskStatus SendFB(int r);  // pack the tuple and send
  TaskStatus RecvFB(int r);  // receive; unpack into same-level ghost cells only
  // resistive_d4 = resplit only: cumulative volume-integrated EM energy change of the
  // re-split (interior cells, this rank; reduced when written to the rlog)
  Real resplit_de = 0.0;
  // resistive_freeze_background only: -(initial discrete dE~/dt), added in CTE
  DvceFaceFld4D<Real> esrc;
  // A2: E~ on faces between two excised cells, saved before CTE and restored after it
  DvceFaceFld4D<Real> esav;
  void ExcFreeze(bool restore);
  // A2: B on faces between two excised cells, saved once at init (after the mask) and
  // restored after every MHD::CT (task MHD_RExcB), so the excised interior is frozen
  DvceFaceFld4D<Real> bsav;
  void ExcCopy(const DvceFaceFld4D<Real> &src, const DvceFaceFld4D<Real> &dst);
  bool esrc_set = false;
  // test-only probe: first probe_cycles cycles (0 = off); arrays allocated only if on
  int probe_cycles = 0;
  std::string probe_base;
  DvceArray5D<Real> pst;    // (nmb, kNPST, n3, n2, n1)
  DvceArray5D<Real> pedge;  // (nmb, 3*kk + part, n3+1, n2+1, n1+1)
  bool Probing() const;
  // error-policy diagnostic (resistive_errdiag.cpp), off unless resistive_errdiag_dt > 0
  Real ed_dt = 0.0, ed_next = 0.0;
  int ed_ndump = 0;
  bool ed_header = false;
  DvceArray5D<Real> ed;   // (nmb, kNED, n3, n2, n1)
  DvceArray1D<Real> edg;  // (kNEDG)
  bool EDOn() const { return ed_dt > 0.0; }

  // Separate boundary objects, one per E~ exchange round within a stage (each owns its
  // own MPI communicators and buffers): explicit round (+ h* edge sync), post-implicit
  // round, and the two stage-1 pre-implicit rounds of the ImEx scheme.
  MeshBoundaryValuesFC *pbval_e;
  MeshBoundaryValuesFC *pbval_ei;
  MeshBoundaryValuesFC *pbval_ep;
  MeshBoundaryValuesFC *pbval_ep2;
  // SMR only: fine->coarse shared-face sync of E~, one object per E~ update round.
  enum SyncRound {kSyncEP = 0, kSyncEP2 = 1, kSyncE = 2, kSyncEI = 3, kNSync = 4};
  MeshBoundaryValuesCC *psync[kNSync];
  DvceFaceFld5D<Real> e0_alias;  // unmanaged (nmb,1,...) view of e0 for psync

  // task functions (EOS independent)
  TaskStatus InitRecv(Driver *d, int stage);
  TaskStatus CopyE(Driver *d, int stage);
  TaskStatus EdgeSolve(Driver *d, int stage);
  TaskStatus SendH(Driver *d, int stage);
  TaskStatus RecvH(Driver *d, int stage);
  TaskStatus CTE(Driver *d, int stage);
  TaskStatus ExcFreezeB(Driver *d, int stage);
  TaskStatus SendE(Driver *d, int stage);
  TaskStatus RecvE(Driver *d, int stage);
  TaskStatus SendEI(Driver *d, int stage);
  TaskStatus RecvEI(Driver *d, int stage);
  TaskStatus SendEP(Driver *d, int stage);
  TaskStatus RecvEP(Driver *d, int stage);
  TaskStatus SendEP2(Driver *d, int stage);
  TaskStatus RecvEP2(Driver *d, int stage);
  TaskStatus SyncSendEP(Driver *d, int stage);
  TaskStatus SyncRecvEP(Driver *d, int stage);
  TaskStatus SyncSendEP2(Driver *d, int stage);
  TaskStatus SyncRecvEP2(Driver *d, int stage);
  TaskStatus SyncSendE(Driver *d, int stage);
  TaskStatus SyncRecvE(Driver *d, int stage);
  TaskStatus SyncSendEI(Driver *d, int stage);
  TaskStatus SyncRecvEI(Driver *d, int stage);
  TaskStatus ApplyBCsE(Driver *d, int stage);
  TaskStatus ApplyBCsEP(Driver *d, int stage);
  // F-B rounds (item F; no-ops where the round has no cell solve)
  TaskStatus SendFB1(Driver *d, int stage);
  TaskStatus RecvFB1(Driver *d, int stage);
  TaskStatus SendFB2(Driver *d, int stage);
  TaskStatus RecvFB2(Driver *d, int stage);
  TaskStatus SendFBS(Driver *d, int stage);
  TaskStatus RecvFBS(Driver *d, int stage);
  // F-A receive rounds (the sends follow the dE_c split in the c2p tasks)
  TaskStatus RecvDoffPre(Driver *d, int stage);
  TaskStatus RecvDoffStage(Driver *d, int stage);
  TaskStatus ClearSend(Driver *d, int stage);
  TaskStatus ClearRecv(Driver *d, int stage);

  // Blocking exchange of E~ ghost faces + physical BCs (initialisation and restart).
  void ExchangeEBlocking();
  // Item G (07 v2.17 §4.1): a face shared by two same-level blocks (internal or periodic
  // wrap) is stored twice; the canonical copy is the low face (is/js/ks) of the block on
  // its high side. Blocking and collective. kDupInit (after the pgen): sets E~ and B to
  // the canonical copies (aborts if a B mismatch exceeds 1e-12 max|B|), returns true if
  // B changed. kDupRestart: counts and warns, never overwrites. kDupDiag: counts into
  // cnt/mx (E~, B).
  enum DupMode {kDupInit = 0, kDupRestart = 1, kDupDiag = 2};
  bool SyncDuplicated(DupMode mode, int64_t cnt[2] = nullptr, Real mx[2] = nullptr);
  bool restarted = false;  // set by UnpackRestartState
  // c2p state at the restart dump (u0, w0 + temperature, with ghosts): the dyngr c2p
  // rewrites u0 in floored/ceiling cells and is not idempotent, so the initial c2p after
  // a restart read is overwritten with these (bitwise continuation); then released
  DvceArray5D<Real> rst_u0, rst_wt;
  bool rst_prims = false;
  void RestoreRestartPrims();
  // Adds sum_s a_twid[istage-2][s] dt R_s to E~ (all faces), as in IonNeutral.
  void AddImexSources(Driver *d, int istage);
  // Requires a static ADM metric; sets uniform_metric (true: no coordinate source
  // terms, the Step 1a/2 path unchanged). Called once at initialisation.
  void CheckConstantMetric();
  void BuildExcisionMask();
  bool uniform_metric = true;
  // Step 3 A2 (07 v2.19 §4.1, D6): cells whose centre has r_KS <= rexc are excised
  // (<coord> excise with a non-Minkowski metric; <mhd> resistive_rexcise, default the
  // <coord> excision radius). exc: 1 = excised, all cells incl. ghosts (static).
  bool excise = false;
  Real rexc = 0.0;
  DvceArray4D<int> exc = DvceArray4D<int>("resist_exc", 1, 1, 1, 1);
  // Step 3 A4: opt-in Dirichlet boundary. With <mesh> *_bc = user the pgen's user BC
  // sets the fluid and B~ ghosts and registers this hook for the E~ ghost faces (called
  // at the end of every E~ physical-BC application; must not touch the boundary faces).
  void (*user_bc_e)(MeshBlockPack *pmbp) = nullptr;
  // Step 3 GR2a(iii) charge balance (excising runs only; rank-local, not restarted).
  // S_0 / S_1 = sum of outward E~ dA over the outer mesh boundary / the excision surface
  // (faces between an active cell of this block and an excised cell). qacc follows the
  // E~ updates of those faces: CTE adds beta dt S(qflx) with the RK weights, the face
  // solves subtract their change of S, so Q_active(E~) + qacc_0 + qacc_1 is conserved
  // (curl h* cancels over each closed surface).
  Real qacc[2] = {0.0, 0.0}, qacc_n[2] = {0.0, 0.0};
  Real qsurf_pre[2] = {0.0, 0.0};
  void SurfaceSums(const DvceFaceFld4D<Real> &f, Real s[2]) const;
  void QaccFaceSolve(bool after);
  // Over non-excised interior cells: Q_active = sum dV div E~, sum dV |div E~| and
  // max |div E~| (MPI-reduced).
  void ActiveCharge(Real *q, Real *qabs, Real *qmax) const;
  // S3-Q local charge balance and GR2a(iii) current budget (07 v2.21 §4.1, DECISIONS
  // 28; <mhd> resistive_qcheck = budget|full, off by default; no effect on the state).
  // Face currents as applied: qc_jc[e] = qflx of explicit stage e (PR stage e+1),
  // qc_jo[s] = Ohmic current of implicit stage s+1 from Ohm's law at the one-sided face
  // solutions. Weighted with the published Pareschi-Russo tableaux (qc_at/qc_a/qc_bt/
  // qc_b, independent of the Driver arrays), restricted fine->coarse like E~, and
  // compared per active cell with the change of q~ (full) after every stage that is
  // followed by a c2p and at the step end; the step-end weights give the time-
  // integrated outer/excision fluxes (budget and full).
  int qc_mode = 0;  // 0 none, 1 budget, 2 full
  bool qc_ready = false;
  int qc_m = 0;     // implicit stages of the tableau
  Real qc_at[4][4], qc_a[4][4], qc_bt[4], qc_b[4];
  // qc_joa[s]: magnitudes of the Ohm terms before cancellation, for the term-magnitude
  // scale S' (reported next to the registered S; see resistive_qcheck.cpp)
  std::vector<DvceFaceFld4D<Real>> qc_jc, qc_jo, qc_joa;
  DvceFaceFld4D<Real> qc_ac{"resist_qc_ac", 1, 1, 1, 1};
  DvceFaceFld4D<Real> qc_ao{"resist_qc_ao", 1, 1, 1, 1};
  DvceFaceFld4D<Real> qc_aa{"resist_qc_aa", 1, 1, 1, 1};
  DvceFaceFld4D<Real> qc_snap{"resist_qc_snap", 1, 1, 1, 1};
  DvceFaceFld5D<Real> qc_ac_alias{"resist_qc_aca", 1, 1, 1, 1, 1};
  DvceFaceFld5D<Real> qc_ao_alias{"resist_qc_aoa", 1, 1, 1, 1, 1};
  DvceFaceFld5D<Real> qc_aa_alias{"resist_qc_aaa", 1, 1, 1, 1, 1};
  MeshBoundaryValuesCC *qc_sync[3] = {nullptr, nullptr, nullptr};
  DvceArray4D<int> qc_excl;  // 1: an active face was written outside CT/implicit
  DvceArray5D<Real> qc_cv;   // per-cell S, S', |dQ - Pc - Po|, r, r' (DR-20 worst cell)
  bool qc_snapped = false, qc_q0_set = false;
  Real qc_q0 = 0.0, qc_phi_int[2] = {0.0, 0.0}, qc_phi_abs[2] = {0.0, 0.0};
  Real qc_run_max[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, qc_run_cur[2] = {0.0, 0.0};
  std::string qc_fname, qc_xname;
  bool qc_header = false, qc_xheader = false;
  void QCAllocate(ParameterInput *pin);
  void QCInit(Driver *d);
  void QCStepStart();
  void QCStoreConv(Driver *d, int stage);
  void QCOhm(Driver *d, int s);
  void QCSnap();
  void QCDetect();
  void QCCheck(Driver *d, int pr_stage, bool step_end);
  void QCListExcluded();
  Real QCBudget(Real q, Real qabs);  // GR2a(iii) history column
  // resistive_freeze_background (test only), called from CTE
  void FreezeBackground(Real gam0, Real gam1, Real beta_dt, int mode);
  // esrc sidecar <basename>.esrc.r<rank> (written at capture, read on restart)
  void FreezeFile(bool write);
  // Writes and resets the K5-run histogram when t_end reaches the next output time.
  void MaybeWriteHist(Real t_end, int cycle);
  // Appends the failure-reason counts of one implicit stage to <basename>.rfail.txt and
  // resets them (collective).
  void WriteRFail(int cycle, int stage);
  // Writes and resets the prototype log histograms (called with the rhist output).
  void MaybeWriteRLog(Real t_end, int cycle);
  // Restart-file state (07 v2.5 §4.1): Newton counters, pending histogram counts and the
  // next histogram time, MPI-reduced, so counters accumulate across restart links.
  // Pack is collective; the restart file stores the blob after the root-process state.
  // The blob starts with a format header (07 v2.6 R1): 8-byte magic, uint32 version,
  // uint32 payload size. Bump kRestartVersion whenever the payload layout changes.
  static constexpr char kRestartMagic[9] = "ATKRESIS";
  // 2: rhist columns of 07 v2.8; 3: + uint32 dE_c flag and pad (07 v2.10 §3.2.5(e)),
  // the dE_c cell data follow e0 in the MeshBlock data. Version 2 is still read (no
  // dE_c), except under resistive_d4 = offset|offset_emc. 4: same payload; the
  // MeshBlock data end with w0 (+ scalars) and temperature (bitwise restart; versions
  // 2 and 3 are still read, without the c2p-state restore).
  static constexpr uint32_t kRestartVersion = 4;
  static uint32_t RestartFileVersion(const char *hdr);
  static constexpr std::size_t RestartHeaderSize() { return 8 + 2*sizeof(uint32_t); }
  static constexpr std::size_t RestartStateSize(uint32_t ver = kRestartVersion) {
    return 2*sizeof(Real) + sizeof(int64_t)*(kNewtonNCounters +
                                             kHistBinnings*kHistBins*kHNCounters) +
           ((ver >= 3) ? 2*sizeof(uint32_t) : 0);
  }
  // header + payload, as written to the restart file
  static constexpr std::size_t RestartBlockSize() {
    return RestartHeaderSize() + RestartStateSize();
  }
  // Aborts with a clear message unless the header is a format this binary reads;
  // returns the payload size.
  static std::size_t CheckRestartHeader(const char *hdr);
  void PackRestartState(char *buf) const;      // writes header + payload
  // reads the payload of the given size (header checked first); aborts if the file's
  // dE_c presence does not match resistive_d4
  void UnpackRestartState(const char *buf, std::size_t size);

 private:
  MeshBlockPack *pmy_pack;
  bool multilevel;
  Real hist_dt = -1.0, hist_next = 0.0;
  bool hist_header = false;
  std::string hist_fname;
  std::string rlog_fname, rfail_fname;
  bool rlog_header = false, rfail_header = false;
  std::string esrc_fname;
  std::string dup_fname, pgen_label;
  bool dup_header = false;
  TaskStatus SyncSend(int r);
  TaskStatus SyncRecv(int r);
  void RestrictE();
  void ProlongE();
  void DoffBCs(const DvceArray5D<Real> &a, bool coarse);
  // F-B: 1 on ghost cells covered by a same-level neighbour's buffer (built once; the
  // mesh is static)
  DvceArray4D<int> fbmask;
  bool fbmask_set = false;
  void BuildFBMask();
};

}  // namespace resistive

#endif  // DYN_GRMHD_RESISTIVE_RESISTIVE_DYNGR_HPP_
