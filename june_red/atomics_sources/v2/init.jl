# init.jl compiled into the atomics build of the cavity test (NeoFOAM build/julia-<node>-atomics):
# loads the JuNe variant named by JUNE_ATOMICS_VARIANT (red, atom, original, nonatomic), each a copy of
# JuNe main 762dc4c (0.2.0) that differs only in src/types.jl.
include(joinpath(@__DIR__, ENV["JUNE_ATOMICS_VARIANT"], "init.jl"))
