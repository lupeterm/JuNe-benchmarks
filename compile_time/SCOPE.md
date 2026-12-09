# Compile time of NeoN with JuNe's assembly: what would be replaced

Hypothesis: NeoN compiles much faster if JuNe assembles its matrices, because NeoN's C++ assembly
kernels would no longer be compiled. This file is step 1 of the study: it defines which code JuNe
would replace. Step 2 (`profile_build.job`, `analyze.py`, results in README.md) measures how much
build time that code takes today, as an upper bound for the saving.

## How NeoN's assembly multiplies at compile time

Each operator's implicit (matrix) part is compiled for every combination of:
- **value type:** `scalar` and `Vec3`, plus `Vec3` fields with a scalar matrix (`<Vec3, scalar>`) for
  div, laplacian and bounded div;
- **assembly strategy:** face-based, global face-based, cell-based and batched face-based
  (`linearAlgebra/meshIterationStrategies.hpp`), each with its own kernels, plus processor and
  physical boundaries;
- **backend:** host (Serial, OpenMP) and device (CUDA, HIP or SYCL); every Kokkos kernel is compiled
  once per enabled execution space.

The fused operators (`GaussGreenDivLaplacian`, `GaussGreenDdtDivLaplacian`) are hand-written classes
with their own kernels for the same combinations. `dsl::DivLapOptimizer` (`dsl/optimizer.hpp`)
swaps them into an expression. The DSL's expression templates (`dsl/expression.hpp`, 682 lines) are
header code: they are compiled in every solver that builds an equation, not in the library.

## Replaced by JuNe

Implicit assembly in `src/finiteVolume/cellCentred/operators/`. Lines are approximate: a top-level
function counts as implicit if it touches the linear system.

| File | Implicit lines | Explicit lines | What goes |
|---|---|---|---|
| `gaussGreenDiv.cpp` | ~570 | ~150 | interior (face, cell, batched, global face), boundary, processor boundary, `addDivCorrectionToRhs` |
| `gaussGreenLaplacian.cpp` | ~570 | ~120 | the same kernels for the laplacian, non-orthogonal correction |
| `gaussGreenDivLaplacian.cpp` | ~740 | – | the whole fused operator |
| `gaussGreenDdtDivLaplacian.cpp` | ~130 | – | the whole fused operator |
| `ddtOperator.cpp` | ~310 | ~20 | BDF1/BDF2 kernels, block and scalar matrix |
| `boundedDiv.cpp` | ~160 | ~130 | the diagonal correction of the implicit part |
| `sourceTerm.cpp` | ~60 | ~30 | `implicitOperation` |

Also replaced: the fusion step for implicit expressions in `dsl/optimizer.hpp`, and the dispatch of
an implicit expression to the operators' `implicitOperation`.

## Kept

- **Explicit operators and the explicit parts of the files above:** JuNe assembles matrices only.
- **Gradients, limiters, interpolation, boundary-condition evaluation, `surfaceIntegrate`,
  `reconstruct`:** not assembly.
- **Matrix structure:** the sparsity pattern and face-to-matrix addressing
  (`linearAlgebra/faceToMatrixAddress.cpp`, `csrSparsityPattern.cpp`, `cooSparsityPattern.cpp`).
  JuNe reads the row, diagonal, owner and neighbour offsets from them.
- **Mesh iteration strategies** (`meshIterationStrategies.cpp`): NeoN uses them for its own
  explicit kernels, and they supply the cell-based data of JuNe's cell-based strategy.
- **The JuNe bridge** (`dsl/june.hpp`), **linear algebra and solvers (Ginkgo), the time integration,
  fields and mesh.**

## What a fair comparison has to include

JuNe does not remove compilation; it moves it to run time. The other side of the comparison:
- the first assembly of each expression and value type in a process (run 0 in the benchmarks: about
  0.3 s on the H200, up to 1.2 s on the CPU);
- the precompilation of the JuNe package;
- and, as options, PrecompileTools or a PackageCompiler system image, which move part of it ahead of
  time.

NeoN pays at build time for every combination listed above, whether a solver uses it or not; JuNe
pays at run time for the combinations a run uses.

## Result

Measured in step 2, see README.md: the seven operator files take 18-20% of the NeoN library's compile
time; removing their implicit parts would save about 11-14%.
