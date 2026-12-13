# launch!, foreach_cell and field broadcast on the GPU, against the CPU (not in a runtests.jl tier).
#   julia --project=<env with XCALibre and CUDA> test/gpu/test_launch.jl
using XCALibre, Test, CUDA, KernelAbstractions, StaticArrays, LinearAlgebra
const Adapt = XCALibre.Multithread.Adapt

@kernel function _gpu_test_scale!(U, ∇p, rD)
    i = @index(Global)
    @inbounds U[i] = rD[i]*∇p[i]
end

host = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "backwardFacingStep_5mm.unv"), scale=0.001)

function exercise(backend)
    mesh = adapt(backend, host)
    n = length(host.cells)
    p, rD, k = ScalarField(mesh), ScalarField(mesh), ScalarField(mesh)
    U, Hv = VectorField(mesh), VectorField(mesh)
    ∇p = Grad(p; mesh, bcs=nothing)
    copyto!(rD.values, collect(range(0.1, 2.0, length=n)))
    copyto!(Hv.x.values, collect(1.0:n)); copyto!(Hv.y.values, collect(n:-1.0:1))
    copyto!(∇p.result.x.values, sin.(1.0:n)); copyto!(∇p.result.y.values, cos.(1.0:n))
    @. U = Hv - rD*∇p
    foreach_cell(k) do i
        u = U[i]
        k[i] = rD[i]*(u⋅u)
    end
    V = VectorField(mesh)
    launch!(_gpu_test_scale!, n, V, ∇p, rD)
    Array.((U.x.values, U.y.values, k.values, V.x.values))
end

@testset "launch layer: GPU equals CPU" begin
    # ptxas contracts a*b + c into fma by default, so the GPU agrees to rounding, not bitwise
    @test all(map((g, c) -> isapprox(g, c; rtol=1e-13), exercise(CUDABackend()), exercise(CPU())))
    s = ScalarField(adapt(CUDABackend(), host))
    argbytes(x) = sizeof(typeof(CUDA.cudaconvert(x))) # kernel-parameter bytes of the argument
    @test argbytes(Adapt.adapt(KernelView(), s)) == argbytes(s.values)
    @test argbytes(s) > argbytes(s.values)
end

@testset "initialise! from a function on the GPU" begin
    g = ScalarField(adapt(CUDABackend(), host)); c = ScalarField(host)
    gv = VectorField(adapt(CUDABackend(), host)); cv = VectorField(host)
    for (s, v) ∈ ((g, gv), (c, cv))
        initialise!(s, (x, y, z) -> 2x + y)
        initialise!(v, (x, y, z) -> SVector(x, y, z))
    end
    @test Array(g.values) == c.values
    @test Array(gv.x.values) == cv.x.values && Array(gv.y.values) == cv.y.values
end
