# Nsight Compute profiles: JuNe face-based and cell-based in fp64, fp32, fp16 and bf16, 400^3 cavity

Job 717059 (29 Dec 2026, gpu-nvidia-h200-3, one H200), `../profile_ncu_n100.job` with N=400: the momentum
equation ddt + div - laplacian on the 400^3 lid-driven cavity (64M cells), scalar matrix, JuNe
face-based and cell-based, every operator, the matrix and the rhs in the same precision (the
"whole" configurations of the precision study, see `../README.md`). Driver: NeoFOAM
`test/test_cavity.cpp` with `CAVITY_PRECISION=1 CAVITY_DDT=1` -> `JuNe.benchmark_precision`
(JuNe.jl `src/precision.jl`, JuNe ef07ef3), five timed runs per configuration, then one reset and one
assembly in the NVTX range `precision <strategy> <precision>`, which ncu profiles (`--set full`,
Nsight Compute 2024.2.1 of CUDA 12.5.1). All checks against the fp64 reference passed.

| file | content |
|---|---|
| `ncu_full_400.ncu-rep` | the report (Nsight Compute GUI or `ncu --import`) |
| `ncu_full_400_details.txt` | every section of every kernel as text, with the NVTX range |
| `ncu_full_400_details.csv` | the same as csv |
| `ncu_full_400_raw.csv` | all raw metrics, one row per kernel |
| `ncu_full_400_kernels.csv` | NVTX range, kernel, duration, DRAM bytes read and written per kernel |
| `ncu_400.log` | output of the profiled run |
| `gpu.txt` | GPU, driver, ncu version, JuNe commit |
| `june-ncu-precision-*.out` | job output (build and profiling) |

Profiled kernels per range (36 in all): face-based `gpu_ddt_kernel`, `gpu_innerFace_kernel`,
`gpu_face_boundaryKernel`; cell-based `gpu_cellbased_kernel`, `gpu_face_boundaryKernel`. In fp64
and bf16 the range also holds four `gpu_fill_kernel_` launches (the reset of matrix and rhs); in fp32
and fp16 the reset launches no kernel that ncu records.

ncu could not read six `ctc__*` metrics (chip-to-chip link traffic) on this GPU.
