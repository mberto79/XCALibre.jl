# One mpiexec session for the two-rank gate: each file runs in its own module on the
# same ranks, so Julia startup, package load and compilation are paid once instead of per file.
# Files stay runnable standalone (runtests_mpi.jl); file names in ARGS replace the default list.
using XCALibre, MPI, Test

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

# test_halo_subcomm: halos on a sub-communicator; test_les_wale: nut on owned and ghost cells; test_godunov: one smoke case
# (full set: test_godunov_full.jl); test_failure last: errors on all ranks, most likely to hang
const FILES = !isempty(ARGS) ? ARGS : ["test_partition.jl", "test_halo.jl", "test_halo_subcomm.jl",
    "test_psimple.jl", "test_perf.jl", "test_forces.jl",
    "test_bound.jl", "test_godunov.jl", "test_unsupported.jl",
    "test_les_wale.jl", "test_integrals.jl", "test_postprocess.jl",
    "test_stops.jl", "test_failure.jl"]

timings = Pair{String,Float64}[]
@testset "gate session (rank $rank)" begin
    for file ∈ FILES
        t = @elapsed @testset "$file" begin
            m = Module(Symbol(file))
            Core.eval(m, :(include(p) = Base.include($m, p)))
            Base.include(m, joinpath(@__DIR__, file))
            MPI.Barrier(comm)
        end
        push!(timings, file => t)
    end
end
rank == 0 && foreach(((f, t),) -> println("GATE_TIME ", rpad(f, 32), round(t; digits=1), " s"), timings)
