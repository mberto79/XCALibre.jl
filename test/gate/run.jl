# Fast gate on one backend, one process: compile once, run every theme file in its own module.
#   julia -t 8 --project=<env> test/gate/run.jl cpu|cuda [theme files...]
#   mpiexec -n 2 julia -t 4 --project=<env> test/gate/run.jl mpi [theme files...]
# The env needs XCALibre, Test, MPI and PETSc, and CUDA for `cuda`; test/gate/gate.jl runs all backends.
using XCALibre, KernelAbstractions, Test, LinearAlgebra, Printf
using XCALibre.Testing

const BK = Symbol(ARGS[1])
BK ∈ (:cpu, :cuda, :mpi) || error("backend must be cpu, cuda or mpi, got $BK")
if BK === :cuda
    using CUDA
    CUDA.functional() || error("CUDA not functional")
end
BK === :mpi && (using MPI, PETSc; MPI.Init())

const THEMES = length(ARGS) > 1 ? ARGS[2:end] : ["fingerprints.jl"]

const TB = BK === :cuda ? TestBackend(:cuda, Hardware(backend=CUDABackend(), workgroup=32)) :
    BK === :mpi ? TestBackend(:mpi; comm=MPI.COMM_WORLD) : TestBackend(:cpu)
const DEVICE_VERSION = BK === :cuda ? string(CUDA.runtime_version(), " ", CUDA.name(CUDA.device())) : nothing
BLAS.set_num_threads(BK === :mpi ? 4 : 8)

# kernel launches of f() on the GPU; nothing elsewhere (the CPU paths launch the same kernels)
if BK === :cuda
    @eval count_kernels(f) = count(s -> !startswith(s, "["), CUDA.@profile(trace=false, f()).device.name)
else
    count_kernels(f) = (f(); nothing)
end

const RANK = BK === :mpi ? MPI.Comm_rank(MPI.COMM_WORLD) : 0
results = Tuple{String,Int,Int,Float64}[]
@testset "fast gate ($BK)" begin
    for file ∈ THEMES
        m = Module(Symbol(file))
        Core.eval(m, quote
            using XCALibre, KernelAbstractions, Test, LinearAlgebra, StaticArrays
            using XCALibre.Testing
            import Main: TB, DEVICE_VERSION, count_kernels
            include(p) = Base.include($m, p)
        end)
        t = @elapsed ts = @testset "$file" begin
            Base.include(m, isabspath(file) ? file : joinpath(@__DIR__, file))
        end
        c = Test.get_test_counts(ts)
        push!(results, (file, c.passes + c.cumulative_passes, c.fails + c.errors + c.cumulative_fails + c.cumulative_errors, t))
        BK === :mpi && MPI.Barrier(MPI.COMM_WORLD)
    end
end
RANK == 0 && foreach(r -> @printf("GATE %-5s %-28s %6d pass %4d fail %8.1f s\n", BK, r...), results)
