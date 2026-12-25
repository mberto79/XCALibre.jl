# Fast gate on one backend, one process, each theme file in its own module (also run in a module by dev's persistent session); env: XCALibre, Test, MPI, PETSc (CUDA for cuda).
#   julia -t 8 --project=<env> test/gate/run.jl cpu|cuda [theme files...]
#   mpiexec -n 2 julia -t 4 --project=<env> test/gate/run.jl mpi [theme files...]
using XCALibre, KernelAbstractions, Test, LinearAlgebra, Printf
using XCALibre.Testing

const BK = Symbol(ARGS[1])
BK ∈ (:cpu, :cuda, :mpi) || error("backend must be cpu, cuda or mpi, got $BK")
if BK === :cuda
    using CUDA
    CUDA.functional() || error("CUDA not functional")
end
BK === :mpi && (using MPI, PETSc; MPI.Initialized() || MPI.Init()) # a persistent mpi session has initialised it

# theme files in run order; one per theme, each runs on every backend
const ALL_THEMES = ["gradients.jl", "bcs.jl", "mesh.jl", "fields_launch.jl", "operators.jl", "time.jl", "linear_solvers.jl", "algorithms.jl", "driver.jl", "models.jl", "io_postprocess.jl", "fingerprints.jl", "restart.jl", "regions.jl", "components.jl", "melting.jl", "derivatives.jl", "adjoint.jl", "conventions.jl", "distributed.jl"]
const THEMES = length(ARGS) > 1 ? ARGS[2:end] : ALL_THEMES

const TB = BK === :cuda ? TestBackend(:cuda, CUDABackend()) :
    BK === :mpi ? TestBackend(:mpi; comm=MPI.COMM_WORLD) : TestBackend(:cpu)
const DEVICE_VERSION = BK === :cuda ? string(CUDA.runtime_version(), " ", CUDA.name(CUDA.device())) : nothing
BLAS.set_num_threads(BK === :mpi ? 4 : 8)

# kernel launches of f() on the GPU; nothing elsewhere (the CPU paths launch the same kernels)
if BK === :cuda
    @eval count_kernels(f) = count(s -> !startswith(s, "["), CUDA.@profile(trace=false, f()).device.name)
else
    count_kernels(f) = (f(); nothing)
end

# passes and failures (errors included) of a test set and its children, on every Julia version
function tally(ts)
    p, f = ts.n_passed, 0
    for r ∈ ts.results
        r isa Test.DefaultTestSet ? ((a, b) = tally(r); p += a; f += b) : r isa Union{Test.Fail,Test.Error} && (f += 1)
    end
    p, f
end

const RANK = BK === :mpi ? MPI.Comm_rank(MPI.COMM_WORLD) : 0
results = Tuple{String,Int,Int,Float64}[]
compile = Float64[] # s of compilation per file: most of a cold file's time
Base.cumulative_compile_timing(true)
@testset "fast gate ($BK)" begin
    for file ∈ THEMES
        m = Module(Symbol(file))
        Core.eval(m, quote
            using XCALibre, KernelAbstractions, Test, LinearAlgebra, StaticArrays
            using XCALibre.Testing
            const TB, DEVICE_VERSION, count_kernels = $TB, $DEVICE_VERSION, $count_kernels
            include(p) = Base.include($m, p)
        end)
        c0 = Base.cumulative_compile_time_ns()[1]
        t = @elapsed ts = @testset "$file" begin
            Base.include(m, isabspath(file) ? file : joinpath(@__DIR__, file))
        end
        push!(results, (file, tally(ts)..., t))
        push!(compile, (Base.cumulative_compile_time_ns()[1] - c0)/1e9)
        for r ∈ ts.results # where a file's time goes, for its budget
            r isa Test.DefaultTestSet && r.time_end !== nothing && (d = r.time_end - r.time_start) > 2 &&
                RANK == 0 && @printf("TIME %-28s %6.1f s  %s\n", file, d, r.description)
        end
        BK === :mpi && MPI.Barrier(MPI.COMM_WORLD)
    end
end
RANK == 0 && foreach(r -> @printf("GATE %-5s %-28s %6d pass %4d fail %8.1f s\n", BK, r...), results)
RANK == 0 && foreach((r, c) -> @printf("COMPILE %-28s %6.1f s of %6.1f s\n", r[1], c, r[4]), results, compile)
