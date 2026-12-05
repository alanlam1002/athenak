# fix/c2p_parallel: deterministic con2prim on Intel PVC

> Reviewer/PR note. This file is a separate commit on the branch. Drop it
> before merging (or paste it into the PR description); the fix itself is the
> single commit that changes `src/eos/primitive_solver_hyd.hpp`.

## Summary

`PrimitiveSolverHydro::ConsToPrim` (`src/eos/primitive_solver_hyd.hpp`)
launched its per-cell conserved-to-primitive kernel (`"pshyd_c2p"`) as a
`Kokkos::parallel_reduce`. The only reduced quantity was the number of C2P
failures, which is used to limit the diagnostic printout. On Aurora (Intel
PVC, Kokkos-SYCL) that launch was **non-deterministic**: occasionally a single
cell came back with a different pressure/temperature from bitwise-identical
inputs. That breaks run-to-run reproducibility and occasionally injects a
cell-level outlier into the evolution.

The fix launches the same lambda as a `Kokkos::parallel_for` and counts
failures with an atomic add into a one-element device View. The per-cell
arithmetic is untouched, results are bitwise identical to the deterministic
path of the old code, and the kernel is slightly faster.

## The problem

### Symptom

Identical DynGRMHD runs (same binary, same deck, same rank count, same
node) diverged from each other: roughly half of 12-rank 250-cycle CFC +
GRMHD (dyngr_grass, C4-NR deck) runs departed from the majority path, at a
random cycle.

### Localisation

1. **Per-MeshBlock state checksums** at every task stage put every first
   departure at the post-con2prim checkpoint: identical `u0`/`b0`/ADM going
   in, different `w0`/temperature coming out, in one cell of one MeshBlock.
2. **Replay test.** A diagnostic re-ran every con2prim call 8 times on the
   same inputs and compared the outputs bitwise. Repeated launches of the same
   kernel on the same data disagreed at **~7e-5 per rank-level call**:
   22 events on two fresh nodes, so it is not a bad node.
   - About half were round-off-level differences.
   - The other half were cell-level outliers, with pressure/temperature off
     by +4 % up to a factor of ~30.
3. **Code read.** No uninitialised read, no cross-cell write and no race in
   the per-cell code: each cell reads only its own inputs and writes only its
   own outputs. Register spilling was ruled out (see the variant test below).

### Mechanism (what the variant test shows)

The lambda captures the primitive solver, the EOS (with its table views)
and the ADM views by value. The functor is **2448 bytes**. Kokkos-SYCL
launches functors at or above ~1800 bytes *indirectly*: it copies the functor
into a USM buffer and the kernel reads it through a pointer, because PVC's
kernel-argument space is limited (~2 kB).

Four launch variants, each with the 8x replay, 2 nodes, 129,792 rank-level
replays per variant:

| variant | functor | launch | pattern | replay events |
|---|---|---|---|---|
| v0 original | 2448 B | indirect | `parallel_reduce` | **10** (7.7e-5) |
| v1 | 1096 B (solver copied to device, captured by pointer) | direct | `parallel_reduce` | 0 |
| v2 (this fix) | 2448 B | indirect | `parallel_for` + atomic count | 0 |
| v3 | 1096 B | direct | `parallel_for` | 0 |

If a variant had the control's rate, P(0 events) ≈ e^-10 ≈ 5e-5.

- The faults need **both** the indirect launch **and** `parallel_reduce`.
  Removing either removes them.
- The most likely explanation is a defect in how the Kokkos-SYCL
  `parallel_reduce` path uses an indirectly stored functor, for example
  across the passes of its reduction. This has **not** been confirmed in
  the Kokkos sources. It is an inference from the variant test.
- Toolchain: Aurora, oneAPI 2025.3.1 (PE 26.26.0) `icpx`, in-tree Kokkos
  4.7.04, SYCL backend, `Kokkos_ARCH_INTEL_PVC=ON`, RDC off.
- **v2** reproduced the reference arithmetic bit for bit.
- **v1/v3** are also deterministic, but shrinking the functor changes the
  generated code, so their results differ from the old binary in the last bits.

## The fix

One function, `src/eos/primitive_solver_hyd.hpp`, `ConsToPrim`:

```cpp
// before
int count_errs=0;
Kokkos::parallel_reduce("pshyd_c2p",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
KOKKOS_LAMBDA(const int &idx, int &sumerrs) {
  ...
  if (result.error != Primitive::Error::SUCCESS && (nerrs_ + sumerrs < errcap_)) {
    sumerrs++;
    ... Kokkos::printf(diagnostics) ...
    if (nerrs_ + sumerrs == errcap_) { ... suppression notice ... }
  }
  ...
}, Kokkos::Sum<int>(count_errs));
```

```cpp
// after
int count_errs=0;
DvceArray1D<int> c2p_errs("pshyd_c2p_errs", 1);
Kokkos::parallel_for("pshyd_c2p",Kokkos::RangePolicy<>(DevExeSpace(), 0, nmkji),
KOKKOS_LAMBDA(const int &idx) {
  ...
  const int nprev = (result.error != Primitive::Error::SUCCESS) ?
                    Kokkos::atomic_fetch_add(&c2p_errs(0), 1) : 0;
  if (result.error != Primitive::Error::SUCCESS && (nerrs_ + nprev < errcap_)) {
    const int sumerrs = nprev + 1;
    ... unchanged printf / suppression notice ...
  }
  ...
});
auto h_c2p_errs = Kokkos::create_mirror_view_and_copy(HostMemSpace(), c2p_errs);
count_errs = std::min(h_c2p_errs(0), std::max(errcap_ - nerrs_, 0));
```

**Why the results are unchanged.** Every cell executes the same instructions
on the same inputs, and no cell depends on another. The error count was the
only cross-cell quantity. An integer atomic add gives the same total in any
order.

**Behaviour preserved:**
- **Printout cap.** `atomic_fetch_add` returns the number of failures before
  this cell, so exactly the first `c2perrs` failures on a rank are printed,
  followed by the suppression notice. Under the old reduction this was only
  approximate, because each work-item saw a partial sum.
- **`nerrs` saturation.** The host count is clamped so that `nerrs`
  saturates at `errcap`, as with the reduction.
- **Blocking.** The copy back of the counter waits for the kernel, as the
  blocking `parallel_reduce` did. This also holds on the `floors_only` path,
  where the count is unused.
- **No other changes.** The `floors_only` / FOFC path, excision and the
  per-cell code are untouched. The functor size is unchanged, apart from one
  captured View.

## Validation

All on Aurora, 12 ranks per node, C4-NR dyngr_grass deck (CFC + GRMHD,
PrimitiveSolver EOS), 250 cycles. The fix was built on the project branch
used for the investigation, which has the same `primitive_solver_hyd.hpp` as
`main`.

Gate job (Aurora job 9167241, 2026-12-04, two nodes, ten 250-cycle runs):

| check | runs | result |
|---|---|---|
| Determinism: 8x replay of every con2prim call | patched, 2 nodes | **0 events in 129,792 replays** (the unpatched code gave 10 in 129,792 on the same test) |
| Bitwise against a reference run of the old code that took the deterministic path (history files, binary outputs, diagnostics) | 6 patched runs | **6/6 identical** |
| Same, unpatched code | 4 runs | 1/4 identical, 3/4 diverged (the bug) |
| C2P failures / completion | all 10 | 0 failures, all reached the cycle limit |

The patched runs are bitwise identical to each other and to the reference.
The unpatched runs in the same job diverged in 3 of 4 cases.

## Performance

Total CPU time of the 250-cycle run (`cpu time used`), same node, interleaved
ABBA order, replay off:

| node | patched (2 runs) | original (2 runs) | saving |
|---|---|---|---|
| 1 | 194.1, 193.4 s | 199.6, 196.7 s | 2.2 % |
| 2 | 194.2, 193.0 s | 198.3, 193.7 s | 1.2 % |

- **Overall:** the fix is slightly faster, about 1-2 % of the whole step on
  this CFC+GRMHD problem, and never slower.
- **Where the saving comes from:** in an earlier variant test, the
  parallel_for launch cut roughly 3-5 ms from a ~34 ms con2prim launch
  (about 10 % of the kernel). The saving comes from dropping the reduction
  (and its blocking result copy), not from the functor size. Variant
  timings: small functor + reduce ≈ original; large functor + for ≈ small
  functor + for.
- **Caveat on the original runs:** these follow different paths when they
  diverge, so their work is not exactly identical. The spread between runs of
  the same build is ~1-2 %.

## Notes for review / follow-ups

- **Untested paths.**
  - The failure-printout path was not exercised: no C2P failures occurred
    in the test deck. The logic was reviewed but not run on device.
  - A hand-made failing state, or a deck with a tiny `c2perrs`, would
    exercise it.
- **Other backends.** CUDA/HIP/OpenMP/Serial are not expected to change
  behaviour: `parallel_for` + atomic is portable. They were not re-run for
  this branch.
- **Other kernels.** Other large-functor `parallel_reduce` kernels on SYCL
  may deserve the same scrutiny. This branch changes only the con2prim
  kernel, where the fault was demonstrated.
