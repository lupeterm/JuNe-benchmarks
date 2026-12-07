# Silent data loss in large device-to-host copies on the Intel Data Center GPU Max 1100

*JuNe/NeoN on the Intel PVC node, 7 December 2026*

## Summary

At 300³ cells the cavity benchmark's correctness check failed on the Intel Data Center GPU Max 1100:
60,000 right-hand-side entries of the reference system read as zero. At first this looked like a bug
in JuNe's batched assembly. It is not. Both the assembly and the device data are correct. What fails
is the **copy from device to host memory used by the check**.

After a device-to-host copy of 1.5 GB, the next copy larger than about 512 MB returns **without
error, but its first ~434 MB were never written**. A small program using only Kokkos and SYCL
reproduces it, and plain `sycl::queue::memcpy` fails the same way. The bug therefore lies below
Kokkos, in the Intel SYCL/Level Zero runtime or driver stack.

The fix is a workaround in NeoN: on SYCL builds, `detail::deepCopyVisitor` copies in pieces of at
most 256 MiB. With it, the 300³ cavity passes all 15 checks. Timings were never affected, because
only the host-side checks copy data back.

## System

| | |
|---|---|
| GPU | Intel Data Center GPU Max 1100 (48 GB), node `gpu-intel-pvc` |
| Kernel driver | i915 backport `I915_25.2.57_PSB_250224.65` (`intel-i915-dkms 1.25.2.57`), kernel 5.14.0-570.60.1 (EL 9.6), THP `always` |
| User-space driver | NEO / `intel-level-zero-gpu` 1.6.33578.95 (25.18), Level Zero loader 1.24.0 |
| Compiler and runtime | oneAPI icpx 2025.3.2 (`libsycl.so.8`, Unified Runtime Level Zero adapters v1 and v2) |
| Kokkos | 5.0.2, SYCL backend, `Kokkos_ARCH_INTEL_PVC` (ahead-of-time compiled), in-order queues |
| NeoN | feat/amd-gpu worktree with SYCL support, default `KokkosAllocator` (Umpire not used) |

## Symptom

Test: `test_cavity` at 300³ (27 M cells), scalar matrix, operators div + lap. The run compares every
strategy against a reference system with `LinearSystem::matrixEquals`. That function copies to the
host:
1. the matrix values of both systems: 188,460,000 doubles, 1.508 GB each;
2. then their right-hand sides: 27 M Vec3, 648 MB each.

At 100³ and 200³ every check passed. At 300³ the right-hand-side comparison failed for every
strategy.

## Localisation in the application

The diagnostic mode `CAVITY_DIFF` produced each of the following findings.

- **The device data are correct.** The reference's right-hand side gives the same `sum |rhs|`
  (0.600000006) and the same number of nonzeros (90,000) as every strategy. This holds for a
  checksum computed on the GPU (`Kokkos::parallel_reduce`) both before and after the comparison.
- **The host copy is wrong only after the matrix copies.** The reference's right-hand side copied
  *before* the two 1.5 GB matrix copies is correct. Copied *after* them, its first 432,013,120 bytes
  (cells 0 to 17,999,999) are zero, and all 60,000 lost nonzeros lie in that range. The strategy's
  right-hand side, copied immediately afterwards, is correct.
- **The result is deterministic and does not change over time.** The same 60,000 entries were wrong
  in every run, and reading the host buffer again 2 s later gives the same values. A pending
  asynchronous copy would have finished by then.
- **JuNe is not involved.** With the reference assembled by NeoN alone (`CAVITY_REFERENCE_NEON=1`)
  the failure is identical.
- **Host memory is not the cause.** Peak RSS was 22 GiB with 160 GB or 480 GB requested. The job's
  memory cgroup recorded no limit or OOM events.
- **These driver and runtime settings have no effect:**
  - `NEOReadDebugKeys=1` with `EnableHostPtrTracking=0`, `SplitBcsCopy=0` or
    `EnableCopyWithStagingBuffers=0`;
  - `UR_L0_USE_COPY_ENGINE=0`;
  - glibc settings that prevent `munmap`.

## Minimal reproducer

`copy_repro.cpp` (this directory) uses no NeoN, OpenFOAM or Julia. It allocates device buffers with
`kokkos_malloc<SYCLDeviceUSMSpace>` and fills them with a known pattern. Each copy goes into a new,
zero-filled host buffer from `kokkos_malloc<HostSpace>`, exactly as NeoN's `Vector::copyToHost`
does, via `Kokkos::deep_copy` of unmanaged views. Every host element is then checked. Build and
run: `sbatch copy_repro.job`. The program needs a few seconds per run.

The sequence of the cavity check, reduced (`copy_repro seq A:648 M:1508 A:648`):

```
A (#1)  648 MB: ok
M (#2) 1508 MB: ok
A (#3)  648 MB: 54263784 WRONG (17320424 zero), entries 0..54263783 (bytes 0..434110272)
```

### Trigger conditions

Each row is a fresh process:

| Earlier copy | Later copy | Later copy |
|---|---|---|
| 1508 MB | 64, 128, 256, 400, 512 MB | correct |
| 1508 MB | 540, 600, 648, 1000 MB | **first 434,110,272 bytes wrong** |
| 128, 256, 512, 540, 600, 800, 1024 MB | 648 MB | correct |
| 2100 MB | 648 MB | correct |

- **The amount lost is fixed.** It does not depend on the size of the later copy. It is close to
  the earlier copy's size minus 1 GiB: 1,508,000,000 − 2³⁰ = 434,258,176.
- **Only the first large copy afterwards is affected,** whichever source buffer it reads.
  `seq A M B A` loses data in B and A is correct; `seq A M A A A` loses data only in the first A
  after M.

### Ruled out

| Hypothesis | Test | Result |
|---|---|---|
| Kokkos' `DeepCopy` | `sycl::queue::memcpy(...).wait()` on Kokkos' queue | same loss |
| Host address reuse or a stale host mapping | host buffers never freed (`nofree`); one host buffer reused for every copy (`reuse`); matrix buffers kept alive (`keep`) | same loss, the lost range all zeros |
| glibc returning memory (`munmap`) | `MALLOC_MMAP_MAX_=0`, `MALLOC_TRIM_THRESHOLD_=10¹²` | same loss |
| Unified Runtime adapter | `SYCL_UR_USE_LEVEL_ZERO_V2=0` and `=1` | same loss |
| Copy engine or copy offload | `UR_L0_USE_COPY_ENGINE=0`; `UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1` | same loss |
| Host-pointer tracking in NEO | `EnableHostPtrTracking=0` | same loss |

### What avoids it

- **Pinned host memory:** host buffers from `SYCLHostUSMSpace` are always correct.
- **Smaller copies:** splitting every copy into pieces of 64, 128, 256, 384, 432 or 512 MB is
  always correct.

### Interpretation

The root cause inside the driver is not known. These observations are consistent with it:
- it affects only copies to *pageable* host memory, never to USM host memory;
- it affects only copies above roughly 512 MB, where the driver evidently switches to a different
  transfer path;
- the size lost equals the remainder of the earlier copy beyond 1 GiB, so state left behind by that
  remainder is apparently applied to the next large transfer.

In the default mode, where the host buffer is freshly allocated, the lost range also contains
correct source elements at wrong positions (offsets of tens to hundreds of MB). The transfer
therefore writes somewhere, just not through the new buffer's current page mapping.

Not explained: a 2100 MB earlier copy does not trigger the loss. The cross-check on the Arc A770 of
node `gpu-intel`, which has the same NEO 25.18, was not completed. That GPU needs fp64 emulation,
and the first attempt was killed during setup.

## Fix

The fix is in NeoN, in `include/NeoN/core/containerFreeFunctions.hpp`, `detail::deepCopyVisitor`.
That function is the single place where all of NeoN's executor-to-executor copies happen:
`Vector::copyToExecutor`, `copyToHost` and `Array`.

```cpp
#if defined(NEON_ENABLE_SYCL)
        const sizeType piece = std::max<sizeType>(1, (sizeType(256) << 20) / sizeof(ValueType));
        for (sizeType start = 0; start < size; start += piece)
        {
            const sizeType n = std::min(piece, size - start);
            Kokkos::deep_copy(
                dstExec.createKokkosView(dstPtr + start, n),
                srcExec.createKokkosView(srcPtr + start, n)
            );
        }
#else
        Kokkos::deep_copy(dstExec.createKokkosView(dstPtr, size), srcExec.createKokkosView(srcPtr, size));
#endif
```

- **Piece size:** 256 MiB is half the largest size that was never affected, leaving a margin.
- **Cost:** a 1.5 GB copy becomes 6 copies, each fenced by `deep_copy`. The overhead is
  milliseconds, and it matters only for host transfers, never for assembly timings.
- **Other builds:** CUDA, HIP and CPU builds keep the original single `deep_copy`.
  `NEON_ENABLE_SYCL` is set by NeoN's CMake when `Kokkos_ENABLE_SYCL` is on.
- **Copy direction:** only device-to-host copies were tested. Host-to-device and device-to-device
  copies are split too, as a precaution.

Pinned host memory, through `SYCLHostUSMSpace` for host Vectors on SYCL builds, would also avoid the
bug. It was not chosen because it would change every host allocation of NeoN.

## Verification

| Job | Setting | Result |
|---|---|---|
| 674669, 674713 | before the fix: 300³, all variants | rhs check fails, 60,000 entries |
| 674747 | with the fix: 300³, all 15 strategies against the reference | **All tests passed (15 assertions)** |
| 674733, 674743 | reproducer, chunked or pinned host memory | always correct |

## Consequences for the benchmarks

- **Timings:** assembly runs entirely on the device, and host copies happen only in the
  correctness checks. Measured timings are unaffected, before and after the fix.
- **Earlier results:** the 100³ and 200³ results passed their checks without the fix and remain
  valid.
- **Checks at 300³ and above:** these are now meaningful on the Max 1100. The Intel sweep (100–400³)
  and the DrivAer run should be repeated with the fixed build.

## Open points

1. Report to Intel (compute-runtime or the PVC driver) with `copy_repro.cpp` and the sequence
   `seq A:648 M:1508 A:648`, then test a newer driver stack.
2. Repeat on another Intel GPU with the same driver (Arc A770, `gpu-intel`, with fp64 emulation)
   to see whether the bug is specific to PVC.
3. Test host-to-device copies with the reproducer.

## Files

- **Reproducer and this report:** this folder, copied from `nobackup/intel/copyrepro/` where it ran
  (`copy_repro.job` still points there and at the Kokkos build of NeoFOAM's SYCL build directory):
  `copy_repro.cpp`, `CMakeLists.txt`, `copy_repro.job`. Outputs:
  - `intel-copyrepro-674733.out`: modes kokkos, sycl, chunk, usm;
  - `intel-copyrepro-674738.out`: value decoding, keep, runtime switches;
  - `intel-copyrepro-674743.out`: nofree, reuse, glibc settings, chunk-size sweep, kernel and driver versions;
  - `intel-copyrepro-674746.out`: the `seq` size sweep (trigger conditions).
- **Diagnostics in the application:** `NeoFOAM/test/test_cavity.cpp` (`CAVITY_DIFF`,
  `CAVITY_REFERENCE_NEON`); logs in `benchmarks/june/intel/results/{diff,verify}/`.
- **Fix:** `nobackup/amd/NeoN` (feat/amd-gpu, uncommitted),
  `include/NeoN/core/containerFreeFunctions.hpp`.
