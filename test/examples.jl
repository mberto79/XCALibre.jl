# Runs every script of examples/ for one iteration on the CPU: a change of the API that leaves an example behind fails here.
# XCAL_EXAMPLES=part,of,names selects some.
using XCALibre, Test

const EXAMPLES = pkgdir(XCALibre, "examples")
# need a GPU, several ranks or a package the tests do not have
const ELSEWHERE = r"mpi|numa_threads|neural_network|sensitivity|adjoint"
const PARTS = ("laser_ray_tracer.jl", "nacelle_mesh.jl") # included by other examples

one_iteration!(sim) = run!(sim; iterations=1)

# the script on the CPU, without its plots
function cpu_script(src)
    src = replace(src, r"^using (Plots|CUDA).*$"m => "", r"^( *)backend *= *CUDABackend\(\).*$"m => s"\1backend = CPU(); workgroup = 1024")
    src
end

function run_example(file)
    m = Module(Symbol(splitext(file)[1]))
    Core.eval(m, quote
        using XCALibre
        run!(sim; kwargs...) = $one_iteration!(sim)
        plot(args...; kwargs...) = nothing
        plot!(args...; kwargs...) = nothing
        scatter!(args...; kwargs...) = nothing
        include(f) = Base.include($m, joinpath($EXAMPLES, f))
        eval(x) = Core.eval($m, x)
    end)
    cd(() -> include_string(m, cpu_script(read(joinpath(EXAMPLES, file), String)), joinpath(EXAMPLES, file)), mktempdir())
    true
end

scripts(names) = [f for f ∈ [readdir(EXAMPLES); joinpath.("transient_verification", readdir(joinpath(EXAMPLES, "transient_verification")))] if endswith(f, ".jl") && f ∉ PARTS && !occursin(ELSEWHERE, f) &&
    (isempty(names) || any(n -> occursin(n, f), names))]

@testset "examples run" verbose=true begin
    for file ∈ scripts(split(get(ENV, "XCAL_EXAMPLES", ""), ','; keepempty=false))
        @testset "$file" begin
            t = @elapsed @test run_example(file)
            println(rpad(file, 50), round(t; digits=1), " s"); flush(stdout)
        end
    end
end
