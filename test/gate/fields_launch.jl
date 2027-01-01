# Fields and the launch layer: broadcast, foreach_cell, launch! and initialise! from a function run on every backend,
# initial-value regions (Box, Sphere) and volume integrals on cpu and mpi, against host values; KernelView, capture check, allocations,
# launch settings and value types are host properties; Float32 fields are the gradients theme's.
include(joinpath(@__DIR__, "common.jl"))
using XCALibre.Multithread: LAUNCH, launch_settings, check_kernel_args, dot2
using XCALibre.Multithread: _bad_type, with, Adapt

@kernel function _scale!(U, ∇p, rD)
    i = @index(Global)
    @inbounds U[i] = rD[i]*∇p[i]
end

@kernel function _shift!(x0, U)
    i = @index(Global)
    @inbounds U[i] = U[i] + x0
end

@kernel function _axpy!(y, a, x)
    i = @index(Global)
    @inbounds y[i] = a*x[i] + y[i]
end

const M = test_mesh_2d(8, 8)
const NC = length(M.cells)
const C = [c.centre for c ∈ M.cells]
const VOL = [c.volume for c ∈ M.cells]

fr(x, y, z) = 0.1 + x*y
fh(x, y, z) = SVector(1 + x, 2 - y, 0.0)
fg(x, y, z) = SVector(sin(3x), cos(2y), 0.0)
near(a, b; rtol=1e-12) = maxdiff(a, b) <= rtol*scale(b)

# NEW SECTION: launch layer and initialise! on every backend
function launch_layer(tb)
    m = backend_mesh(tb, M)
    p, rD, k = ScalarField(m), ScalarField(m), ScalarField(m)
    U, Hv, W, V = VectorField(m), VectorField(m), VectorField(m), VectorField(m)
    ∇p = Grad(p; mesh=m, bcs=Prefilled())
    initialise!(m, rD, fr); initialise!(m, Hv, fh); initialise!(m, ∇p.result, fg)
    @. U = Hv - rD*∇p
    foreach_cell(k) do i
        u = U[i]
        k[i] = rD[i]*(u⋅u)
    end
    foreach_cell(W) do i
        W[i] = SVector(k[i], -k[i], 0.0)
    end
    @. p = convert(Float64, rD)*2 + 1 # a type argument
    launch!(_scale!, length(m.cells), V, ∇p, rD)
    launch!(_shift!, length(m.cells), SVector(1.0, 0.0, 0.0), W) # backend from W, not the SVector
    W .= W .- Ref(SVector(1.0, 0.0, 0.0)) # a constant vector
    tb.name === :cuda && @test_throws "different backends" launch!(_axpy!, NC, k, 1.0, zeros(NC))
    @test all(dot2(k.values, p.values, rD.values) .≈ (dot(k.values, p.values), dot(p.values, rD.values)))
    map(f -> host_cells(tb, m, f), (rD, Hv, U, k, W, V, p))
end

@testset "launch layer" begin
    rD, Hv, U, k, W, V, p = on_backend(launch_layer; rtol=1e-13) # GPU contracts a*b + c into fma
    @test near(rD, [fr(c...) for c ∈ C]) && near(Hv, [fh(c...) for c ∈ C]) # initialise! from a function
    Ue = [fh(c...) - fr(c...)*fg(c...) for c ∈ C]
    ke = [fr(c...)*(u⋅u) for (c, u) ∈ zip(C, Ue)]
    @test near(U, Ue) && near(k, ke) && near(W, [SVector(x, -x, 0.0) for x ∈ ke])
    @test near(V, [fr(c...)*fg(c...) for c ∈ C]) && near(p, [2fr(c...) + 1 for c ∈ C])
end

# NEW SECTION: initial-value regions and volume integrals
# cell centres at (i - 1/2)/8; around corner (1, 1): distances 0.088, 0.198 (x2), 0.265
function regions(tb)
    m = backend_mesh(tb, M)
    shapes = (Box([0.75, 0.75, -1.0], [1.0, 1.0, 1.0]; inside=1.0), Sphere([1.0, 1.0], 0.23; inside=1.0),
        Sphere([1.0, 1.0, 0.1], 0.25; inside=1.0))
    map(x -> (g = ScalarField(m); XCALibre.Preprocess.initial_value!(m, g, x); host_cells(tb, m, g)), shapes)
end

function integrals(tb)
    m = backend_mesh(tb, M)
    p, U = ScalarField(m), VectorField(m)
    initialise!(m, p, fr); initialise!(m, U, fh)
    (total_volume(m), volume_integral(m, p), volume_average(m, p), weighted_volume_integral(m, p, fr),
        volume_integral(m, U), volume_average(m, U), volume_integral(m, @field(p*(U ⋅ U)/2)))
end

# not on cuda (time); last in the file: skipped on_backend calls would shift later serial keys
TB.name === :cuda || @testset "initial-value regions and volume integrals" begin
    for (f, n) ∈ zip(on_backend(regions; rtol=0.0), (4, 3, 3))
        @test count(==(1.0), f) == n && count(iszero, f) == NC - n && f[end] == 1.0
    end
    V, ∫p, p̄, ∫wp, ∫U, Ū, ∫pk = on_backend(integrals; rtol=1e-12)
    pe, Ue = fr.(first.(C), getindex.(C, 2), 0.0), [fh(c...) for c ∈ C]
    ≅(a, b) = isapprox(a, b; rtol=1e-12)
    @test V ≅ sum(VOL) && ∫p ≅ sum(pe .* VOL) && p̄ ≅ ∫p/V && ∫wp ≅ sum(pe .^ 2 .* VOL)
    @test ∫U ≅ sum(Ue .* VOL) && Ū ≅ ∫U/V && ∫pk ≅ sum(pe .* dot.(Ue, Ue)/2 .* VOL)
end

# NEW SECTION: host properties of fields and the launch layer
bind_face(m, φ) = FaceView(φ; mesh=m).result
TB.name === :cpu && @testset "@field: the value of the formula, each field held once, no allocation" begin
    a, U, b = ScalarField(M), VectorField(M), ScalarField(M)
    initialise!(M, a, fr); initialise!(M, U, fh)
    g, c = SVector(0.0, -9.81, 0.0), 0.5
    f = @field c*a^2 + (g ⋅ U)/3 + a
    @test all(i -> f[i] ≈ c*a[i]^2 + (g ⋅ U[i])/3 + a[i], 1:NC) && length(f.fields) == 2
    w = @field 2f + a # of a formula
    @test w[3] ≈ 2f[3] + a[3] && length(w.fields) == 2
    v = @field a*g
    @test v[2] ≈ a[2]*g
    @. b = f - a
    @test b[2] ≈ f[2] - a[2]
    at(f, i) = f[i]
    allocations(f) = (at(f, 1); @allocated at(f, 1))
    allocations(f)
    @test allocations(f) == 0
    @test @inferred(at(f, 1)) isa Float64
    @test @inferred(at(foldl((φ, k) -> map((x, y) -> (x + y)/k, φ, a), 1:5; init=f), 1)) isa Float64 # formulas made of formulas
    f32 = @field 0.1*$(ScalarField(test_mesh_2d(2, 2; float_type=Float32, integer_type=Int32))) # constants in the precision of the fields
    @test f32[1] isa Float32
    m32 = test_mesh_2d(2, 2; float_type=Float32, integer_type=Int32)
    x, half = ScalarField(m32), ConstantScalar(0.5f0)
    initialise!(m32, x, (x, y, z) -> 1 + x/3)
    @test (@field 0.1*half) === ConstantScalar(0.05f0) # and of the constant fields where there is no other
    @test (@field $(Int32[1, 2, 3, 4]) + 0.5)[2] === 2.5 # an index field has no precision to give
    @test isbits((@field SVector(x, x, 0)).f) && (@field SVector(x, x, 0))[1] isa SVector{3,Float32}
    y = zero(x)
    @. y = x*0.1 + 0.7
    @test y.values == x.values .* 0.1f0 .+ 0.7f0 # a stored formula too
    @test bind_face(m32, @field x*$(SVector(1.0, 0.0, 0.0))) isa FaceVectorField
end

if TB.name === :cpu
    @testset "value types; fields hold no mesh; KernelView keeps them, a Grad becomes its result" begin
        s, v, t, fs = ScalarField(M), VectorField(M), TensorField(M), FaceScalarField(M)
        @test value_type(M) === value_type(s) === value_type(fs) === value_type(t) === value_type(ConstantScalar(M)) ===
            value_type(s.values) === @inferred(value_type(v)) === Float64
        @test !any(φ -> any(T -> T <: XCALibre.Mesh.AbstractMesh, fieldtypes(typeof(φ))), (s, v, t, fs))
        kv(x) = Adapt.adapt(KernelView(), x)
        @test kv(s).values === s.values && kv(t).zz.values === t.zz.values && kv(v).x.values === v.x.values
        g = Grad(s; mesh=M, bcs=Prefilled())
        @test kv(g).x.values === g.result.x.values
        z = zero(SymmetricTensorField(M))
        @test z.yx === z.xy && length(z) == length(M.cells)
    end

    @testset "foreach_face, launch settings, argument errors" begin
        a, b = ScalarField(M), ScalarField(M)
        initialise!(M, a, fr)
        ff = FaceScalarField(M)
        foreach_face(ff) do f
            ff[f] = f
        end
        @test ff.values == 1:length(M.faces)
        cp!(b, a) = foreach_cell(i -> (b[i] = a[i]), b)
        for settings ∈ (LaunchSettings(cpu=0), LaunchSettings(cpu=7), LaunchSettings(static=true))
            b.values .= 0
            with(() -> cp!(b, a), LAUNCH => settings)
            @test b.values == a.values
        end
        b.values .= 2
        launch!(_axpy!, NC, b, 3.0, a)
        @test b.values ≈ 3a.values .+ 2
        @test_throws ArgumentError launch!(_axpy!, NC, 1.0, 2.0)
        @test_throws DimensionMismatch b .= FaceScalarField(M)
        @test LAUNCH[] == LaunchSettings()
        with_launch(CPU(static=true), AutoTune()) do
            @test LAUNCH[] == LaunchSettings(0, LaunchSettings().gpu, true)
        end
        @test launch_settings(CPU(), 64) == LaunchSettings(64, LaunchSettings().gpu, false)
        @test LAUNCH[] == LaunchSettings()
        # a loop that fails in one thread has ended in the others when it returns
        b.values .= 0
        with(LAUNCH => LaunchSettings(cpu=1)) do
            @test_throws Exception foreach_cell(b) do i
                i == 1 && error("stop")
                until = time_ns() + 50_000
                while time_ns() < until end
                b[i] = i
            end
        end
        kept = copy(b.values)
        sleep(0.02)
        @test b.values == kept
    end

    @testset "capture check" begin
        b = ScalarField(M)
        function boxed(b)
            x = 1.0
            x = 2.0
            foreach_cell(i -> (b[i] = x), b)
        end
        meshcap(b, mesh) = foreach_cell(i -> (b[i] = mesh.cells[i].volume), b)
        @test_throws "Core.Box" boxed(b)
        @test_throws "captures `mesh`" meshcap(b, M)
        @test_throws "Mesh2" launch!(_axpy!, NC, b, 1.0, M)
        @test !_bad_type(typeof(Adapt.adapt(KernelView(), (b, 1.0))), 0)
        good(b) = check_kernel_args((Adapt.adapt(KernelView(), b),))
        good(b)
        @test @allocated(good(b)) == 0
    end

    @testset "allocations no higher than the bare loop" begin
        a, b, rD = ScalarField(M), ScalarField(M), ScalarField(M)
        U, Hv = VectorField(M), VectorField(M)
        ∇p = Grad(a; mesh=M, bcs=Prefilled())
        bare(a, b) = (av = a.values; bv = b.values; XCALibre.Multithread._foreach_launch(i -> (bv[i] = av[i]), bv, CPU(), LaunchSettings()))
        new(a, b) = foreach_cell(i -> (b[i] = a[i]), b)
        bc!(U, Hv, rD, ∇p) = (@. U = Hv - rD*∇p; nothing)
        bare(a, b); new(a, b); bc!(U, Hv, rD, ∇p)
        @test @allocated(new(a, b)) <= @allocated(bare(a, b))
        @test @allocated(bc!(U, Hv, rD, ∇p)) <= 1024 # Julia 1.10 boxes a few arguments of a launch, whatever the mesh
    end
end
