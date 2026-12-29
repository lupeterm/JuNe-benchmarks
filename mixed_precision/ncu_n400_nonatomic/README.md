# Nsight Compute profiles: JuNe face-based without atomics, fp64, fp32, fp16 and bf16, 400^3 cavity

Job 717060 (29 Dec 2026, gpu-nvidia-h200-3, one H200), `../profile_ncu_n100_nonatomic.job` with N=400: the
profiles of `../ncu_n400` (same case, configurations and ncu `--set full`) for JuNe face-based only,
with every atomic update of the GPU kernels (matrix and rhs) replaced by a plain read-modify-write:
a copy of JuNe ef07ef3 whose `relaxed_add!` in `src/types.jl` is changed (`types_diff.txt`), loaded
through the atomics build of the cavity test (`nobackup/june-atomics-v2/nonatomic-ef07ef3`). The
assembly is racy and its result wrong: the check against the reference fails after the profiled
runs (`ncu_400.log`), as it should. `ncu_full_nonatomic_400.ncu-rep` is the report, the other files
are its exports, as in `../ncu_n400/README.md`.

Profiled kernels per range (20 in all): `gpu_ddt_kernel`, `gpu_innerFace_kernel`,
`gpu_face_boundaryKernel`, and in fp64 and bf16 four `gpu_fill_kernel_` launches (the reset).
