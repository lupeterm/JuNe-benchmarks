# The SASS JuNe's relaxed_add! compiles to in the variant loaded (fp64, CuDeviceVector as in the
# face kernels), and whether contended adds are exact: run with --project=<variant>.
using CUDA, JuNe
using JuNe: relaxed_add!
k(a, v) = (relaxed_add!(a, 1, v); nothing)
io = IOBuffer(); CUDA.code_sass(io, k, Tuple{CuDeviceVector{Float64,1}, Float64}); s = String(take!(io))
ops = unique(m.match for m in eachmatch(r"\b(MEMBAR\S*|REDG?\S*|ATOMG?\S*|CCTL\S*)", s))
a = CUDA.zeros(Float64, 1); @cuda threads=256 blocks=64 k(a, 1.0)
println(basename(dirname(Base.active_project())), ": ", join(ops, " "), "  sum of 16384 adds ", Array(a)[1])
