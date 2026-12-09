# Integration benchmark: momentum assembly on the occDrivAer mesh

Assembly of the whole momentum equation ddt(U) + div(phi,U) - laplacian(nu,U) as the scalar matrix of
the segregated equation (Vec3 rhs) on the 65,334,765 cell occDrivAer mesh of the OpenFOAM HPC
Challenge (460,041,233 non-zeros), every NeoN, fused NeoN and JuNe strategy on one H200 GPU.

- Case: nobackup/driveAerLukas/occDrivAerStaticMesh with div(phi,U) switched to Gauss upwind (JuNe has
  no linearUpwind), Euler ddt, uncorrected laplacian, nu = 1.507e-5.
- Run: NeoFOAM benchmarks/june/drivaer_assembly.job (test/test_cavity.cpp with CAVITY_DDT=1
  CAVITY_MATRIX=scalar), job 630461 on gpu-nvidia-h200-3, log in h200/. JuNe from a
  rerun with the relaxed REDG atomics of JuNe.jl src/types.jl (face-based, cell-based, batched; job
  638987 on gpu-nvidia-h200-3, h200/drivaer_june.log); plot_integration.py takes JuNe's strategies from
  it, NeoN's from drivaer.log. The figure leaves out global face-based.
- Timing: five assemblies per strategy, the first dropped; each includes the reset of the system and is
  fenced before and after, NeoN assembles the operators only, i.e. both sides do the same work. Every
  strategy's matrix and rhs equal the JuNe batched reference.
- Throughput: nnz * 8 bytes / median time. `python3 ../plot_integration.py drivaer` (from the repository
  root: `python3 plot_integration.py drivaer`) -> drivaer.csv, drivaer_h200.pdf.
- icoFoam reference: OpenFOAM's assembly of the same equation on the same case, 64 MPI ranks of the H200
  node's CPUs (2x AMD EPYC 9555), one rank per physical core, 32 per socket (`--report-bindings` in
  h200-icofoam-64/icofoam.log): ../icofoam/drivaer_icofoam.job, job 677339 on gpu-nvidia-h200-2.
  Five assemblies, the slowest rank per run, the first dropped: median 401.6 ms, 9.2 GB/s, drawn as
  the dashed line.
- JuNe unfused: h200/drivaer_june_unfused.log, job 677712 on gpu-nvidia-h200-3 (JuNe.jl 592bf0f), the
  three operators assembled one after another into the same system, against the same run's fused
  JuNe (CAVITY_ONLY="JuNe unfused,JuNe face-based,JuNe cell-based,JuNe batched KA"); batched with the
  KernelAbstractions kernels on both sides, since the CUDA.jl batched kernels cannot assemble one
  operator after another. All checks passed. Median of four, not in drivaer.csv or the figure:

  | strategy   | JuNe fused         | JuNe unfused       | unfused / fused |
  |------------|--------------------|--------------------|-----------------|
  | face-based | 18.2 ms, 203 GB/s  | 28.3 ms, 130 GB/s  | 1.56            |
  | cell-based | 33.5 ms, 110 GB/s  | 44.2 ms, 83 GB/s   | 1.32            |
  | batched KA | 39.8 ms, 92 GB/s   | 70.6 ms, 52 GB/s   | 1.77            |
