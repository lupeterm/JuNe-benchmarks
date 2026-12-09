# Compile time of NeoN: how much would JuNe's assembly save?

Hypothesis: if JuNe assembled NeoN's matrices, NeoN would compile much faster, because its C++
assembly kernels would no longer be built. SCOPE.md defines what JuNe would replace (step 1). This
folder measures how much of NeoN's build time that code takes today (step 2). A NeoN variant without
the code (step 3) was not built: the measurement already bounds the saving, and a variant whose solvers
still run would first need JuNe to assemble scalar equations, BDF2, bounded div, source terms,
non-orthogonal correction and processor boundaries.

## Method

`profile_build.job` (job 677734, gpu-nvidia-h200-2, exclusive, 2x AMD EPYC 9555; NeoN d600d82d17,
NeoFOAM 1b7184419) builds NeoFOAM with NeoN as a subproject, as `xbuild.sh` does, with clang 19 in a
CPU (Serial + OpenMP) and a CUDA (H200) configuration. Each in a build directory of its own:
1. a clean full build at -j32, every compile through `timeit.py` (wall and CPU time, peak memory per
   object) and with `-ftime-trace`;
2. the NeoN library's 69 objects deleted and rebuilt one at a time, so that no other compile competes.

`analyze.py` sums the times per part. "NeoN assembly" are the seven operator files whose implicit
part JuNe would replace (gaussGreenDiv, gaussGreenLaplacian, gaussGreenDivLaplacian,
gaussGreenDdtDivLaplacian, ddtOperator, boundedDiv, sourceTerm). Only NeoN is of interest: NeoFOAM,
its tests and NeoN's dependencies (Ginkgo, Kokkos, Umpire, ...) are left out below; they are in the csv.

## Result

NeoN library, one object at a time (CPU seconds):

| | CPU build | share | CUDA build | share |
|---|---|---|---|---|
| NeoN without the assembly files (62 objects) | 194 | 80.4% | 423 | 82.3% |
| NeoN assembly files (7 objects) | 47 | 19.6% | 91 | 17.7% |
| NeoN library (69 objects) | 241 | | 514 | |
| saving, assembly files above an average NeoN file | 34 | 14% | 55 | 11% |

- **Upper bound 18-20%:** the assembly files also hold the explicit operators, which stay.
- **Realistic saving 11-14%:** every NeoN object costs about 2 s (CPU) or 5 s (CUDA, median) for
  its headers alone; the assembly files take 7-9 s and 14-17 s, little more than the gradient and
  interpolation files that stay (7-8 s and 13-15 s). Counted is the time above the median object.
- **The kernels are not what is expensive:** in the assembly files the Kokkos kernels
  (`NeoN::parallelFor`, 702 instantiations) take 2.2 s of template instantiation; NeoN's runtime
  selection (`RuntimeSelectionFactory`, `RegisterDocumentation`), `std::unique_ptr` and `std::tuple`
  take as much or more.
- **The full parallel build agrees:** NeoN assembly 50 of 254 s (CPU) and 96 of 541 s (CUDA) of the
  NeoN library.

The hypothesis does not hold in its strong form: JuNe replacing NeoN's assembly would shorten the
NeoN library build by about a tenth, at most a fifth.

## Files

- `profile_build.job`, `timeit.py` (compiler launcher), `analyze.py`, `SCOPE.md` (step 1)
- `results/<node>-<mode>-full_tu.csv`, `-serial_tu.csv`: one row per object: part, wall and CPU
  seconds, peak memory, the `-ftime-trace` totals (front end, back end, template instantiation).
  For CUDA the traces cover the host compilation only; the CPU times include the device compilation.
- `results/<node>-<mode>-{full,serial}_instantiations.csv`: template instantiations of NeoN and the
  NeoFOAM solvers by template, inclusive times
- `results/<node>-<mode>-{build,serial}.log`, `<node>-cpu.txt`, `<node>-versions.txt`,
  `compile-profile-*.out`
