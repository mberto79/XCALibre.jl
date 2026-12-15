# Release-tier MPI files, each at its rank counts (GPU ranks, 3 ranks, scaling, the full godunov set); the fast gate
# (test/gate, 2-rank MPI) holds the rest.
#   julia --project=<env> test/distributed/runtests_mpi.jl [file...]
# The env needs XCALibre, MPI, PETSc and Test, and CUDA for the test_gpu* files (they skip if CUDA is
# loaded but has no working GPU; without CUDA in the env they fail at load: pass the other files by name).
using MPI, Test

# rank counts per file; test_scaling spawns its own ranks (1 2 4 8)
const RELEASE = Dict("test_godunov_full.jl" => [2, 3], "test_gpu.jl" => [2], "test_gpu_godunov.jl" => [2],
    "test_halo_subcomm.jl" => [3], "test_scaling.jl" => [0])
files = isempty(ARGS) ? sort!(collect(keys(RELEASE))) : ARGS
julia = `$(Base.julia_cmd()) --project=$(dirname(Base.active_project())) --startup-file=no`
run(`$julia -e "using XCALibre, MPI, PETSc"`) # precompile once: parallel first use of one cache races

@testset "release MPI" begin
    @testset "$file n=$n" for file ∈ files, n ∈ RELEASE[file]
        path = joinpath(@__DIR__, file)
        proc = run(pipeline(n == 0 ? `$julia $path` : `$(MPI.mpiexec()) -n $n $julia $path`; stdout, stderr); wait=false)
        # a rank left in a collective fails the file instead of hanging the run
        timedwait(() -> process_exited(proc), 3600) == :ok || (kill(proc); println("TIMEOUT $file n=$n"))
        wait(proc)
        @test success(proc)
    end
end
