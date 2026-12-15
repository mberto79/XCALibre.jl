# The fast gate as a runtests.jl tier: every theme on the CPU and 2-rank MPI, and on CUDA when the
# test environment has it (test/gate/gate.jl, one process per backend). XCAL_GATE_BACKENDS=cpu,mpi overrides.
using Test
default = Base.find_package("CUDA") === nothing ? "cpu,mpi" : "cpu,cuda,mpi"
backends = split(get(ENV, "XCAL_GATE_BACKENDS", default), ',', keepempty=false)
gate = `$(Base.julia_cmd()) --project=$(Base.active_project()) --startup-file=no $(joinpath(@__DIR__, "gate.jl")) $backends`
@test success(pipeline(gate; stdout, stderr))
