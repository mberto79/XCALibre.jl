# Gradient schemes and limiters: exactness, boundary values, convergence, limiter bounds, float types.
# Every row runs on this backend and, off the CPU, matches the serial host result.
include(joinpath(@__DIR__, "common.jl"))
import XCALibre: limit! # CUDA also exports limit!

lin(x, y, z) = 1.3 + 2.0x - 0.7y + 0.4z
const LIN_GRAD = SVector(2.0, -0.7, 0.4)
lin2d(x, y, z) = 1.3 + 2.0x - 0.7y
lin_face(c, t, i) = lin(c...)
lin2d_face(c, t, i) = lin2d(c...)
const A = SMatrix{3,3}(0.5, -1.0, 0.0, 2.0, 0.3, 0.0, 0.0, 0.0, 0.0) # A[a,b] = d u_a / d x_b
u_lin(x, y, z) = SVector(1.0, -2.0, 0.0) + A*SVector(x, y, z)
u_face(c, t, i) = u_lin(c...)
wave(x, y, z) = sin(2x)*cos(1.5y)
wave_grad(c) = SVector(2cos(2c[1])*cos(1.5c[2]), -1.5sin(2c[1])*sin(1.5c[2]), 0.0)
wave_face(c, t, i) = wave(c...)

# gradient of the field init(x, y, z) with one BC per patch from bc(name); raw and limited results
function gradient(tb, mesh, init, bc; scheme=LeastSquares(), limiter=NoLimiter(), set=nothing)
    m = backend_mesh(tb, mesh)
    phi = init(0.0, 0.0, 0.0) isa Number ? ScalarField(m) : VectorField(m)
    initialise!(m, phi, init)
    bcs = bind_patches((phi=patch_bcs(mesh, bc),), m).phi
    r = Grad(phi; mesh=m, scheme, bcs)
    g = Grad(phi; mesh=m, scheme, limiter, bcs, raw=r) # beside r
    set === nothing ? (grad!(r); grad!(g)) : (initialise!(m, r.result, set); initialise!(m, g.result, set); limit!(g)) # set: by hand
    host_cells(tb, m, r.result), host_cells(tb, m, g.result)
end
cellerror(mesh, g, exact) = maximum(norm(g[i] - exact(c)) for (i, c) ∈ enumerate(mesh.cells.centre))

const QUAD = test_mesh_2d(12, 10; skew=0.2)
const TRI = test_mesh_2d(12, 10; jitter=0.2, cells=:tri)
const TET = test_mesh_3d(5, 4, 4; jitter=0.15, cells=:tet)
const SLAB = test_mesh_3d(6, 5, 1; jitter=0.15) # one cell thick, front and back empty

# limiter fields on a 1000-unit square: Venkatakrishnan's ε² = (K h)³ is dimensional (h ≈ 25 here)
stepf(x, y, z) = x < 500 ? 1.0 : 0.0
ramp(x, y, z) = clamp((x - 400)/200, 0.0, 1.0) # a step smeared over a few cells
swave(x, y, z) = sin(x/90)*cos(y/130)
tiny(x, y, z) = x < 20 && y < 20 ? 1e-170 : 0.0 # 10 eps(φ) guard sub-normal at the corner cell
const LQUAD = test_mesh_2d(40, 40; lengths=(1000.0, 1000.0))
const LTRI = test_mesh_2d(40, 40; lengths=(1000.0, 1000.0), jitter=0.2, cells=:tri)

# a limiter of a user: the factor of one face
struct Smooth <: GradientLimiter end
@inline function XCALibre.limiter_ratio(::Smooth, Δmax, Δmin, Δface, cell)
    y = (Δface > 0 ? Δmax : Δmin)/Δface
    y < 1.5 ? y - 4*y^3/27 : one(y)
end

@testset "gradients" begin
    @testset "LeastSquares and LsqMidpoint exact on linear fields: $name" for (name, mesh, f, face) ∈ (
            ("skewed quads", QUAD, lin2d, lin2d_face), ("triangles", TRI, lin2d, lin2d_face),
            ("tetrahedra", TET, lin, lin_face))
        exact = c -> f === lin ? LIN_GRAD : SVector(2.0, -0.7, 0.0)
        g, _ = on_backend(tb -> gradient(tb, mesh, f, n -> DirichletFunction(n, face)); rtol=1e-10)
        @test cellerror(mesh, g, exact) < 1e-9*norm(LIN_GRAD)
        s, _ = on_backend(tb -> gradient(tb, mesh, f, n -> DirichletFunction(n, face); scheme=LsqMidpoint()); rtol=1e-10)
        @test cellerror(mesh, s, exact) < 1e-9*norm(LIN_GRAD)
        mesh === QUAD && continue # Green-Gauss with interpolated faces is not exact on skewed cells
        gg, _ = on_backend(tb -> gradient(tb, mesh, f, n -> DirichletFunction(n, face); scheme=Gauss()); rtol=1e-10)
        @test cellerror(mesh, gg, exact) > 1e-3*norm(LIN_GRAD)
    end

    @testset "$scheme of a vector field: tensor exact, rows equal the component gradients" for scheme ∈ (LeastSquares(), LsqMidpoint())
        g, _ = on_backend(tb -> gradient(tb, TRI, u_lin, n -> DirichletFunction(n, u_face); scheme); rtol=1e-10)
        @test cellerror(TRI, g, _ -> A) < 1e-9
        gx, _ = on_backend(tb -> gradient(tb, TRI, (x, y, z) -> u_lin(x, y, z)[1],
            n -> DirichletFunction(n, (c, t, i) -> u_lin(c...)[1]); scheme); rtol=1e-10)
        @test all(g[i][1, :] ≈ gx[i] for i ∈ eachindex(gx))
    end

    @testset "LeastSquares uses the boundary values" begin
        g, _ = on_backend(tb -> gradient(tb, TRI, lin2d, n -> Dirichlet(n, 0.0)); rtol=1e-10)
        @test cellerror(TRI, g, _ -> SVector(2.0, -0.7, 0.0)) > 1e-3
    end

    # quads: the cell of a corner has two neighbours, enough for an exact fit of the cells alone
    @testset "$scheme without conditions takes the value of the cell on the boundary; CellsOnly leaves it out" for scheme ∈ on_device((LeastSquares(), LsqMidpoint()), 1)
        function fit(tb, bcs)
            m = backend_mesh(tb, QUAD)
            φ = ScalarField(m); initialise!(m, φ, lin2d)
            ∇φ = Grad(φ; mesh=m, scheme, bcs=bcs isa Type ? bind_patches((phi=patch_bcs(QUAD, bcs),), m).phi : bcs)
            grad!(∇φ)
            host_cells(tb, m, ∇φ.result)
        end
        @test on_backend(tb -> fit(tb, ()); rtol=1e-10) ≈ fit(SERIAL, Extrapolated)
        @test cellerror(QUAD, on_backend(tb -> fit(tb, XCALibre.Calculate.CellsOnly()); rtol=1e-10), _ -> SVector(2.0, -0.7, 0.0)) < 1e-9
    end

    @testset "$scheme with empty patches adds no z-variation" for scheme ∈ on_device((LeastSquares(), LsqMidpoint()), 1)
        bc = n -> n ∈ (:back, :front) ? Empty(n) : Zerogradient(n)
        g, _ = on_backend(tb -> gradient(tb, SLAB, lin2d, bc; scheme); rtol=1e-10)
        @test all(v -> all(isfinite, v), g)
        @test maximum(v -> abs(v[3]), g) < 1e-9
        G, _ = on_backend(tb -> gradient(tb, SLAB, (x, y, z) -> SVector(lin2d(x, y, z), -lin2d(x, y, z), 0.0), bc; scheme); rtol=1e-10)
        @test all(i -> G[i][1, :] ≈ g[i] && G[i][2, :] ≈ -g[i], eachindex(g))
    end

    @testset "LeastSquares converges, Gauss does not beat it on triangles" begin
        meshes = [test_mesh_2d(n, n; lengths=(2.0, 2.0), jitter=0.2, cells=:tri) for n ∈ (8, 16, 32)]
        h = [sqrt(sum(m.cells.volume)/length(m.cells)) for m ∈ meshes]
        errs = map(meshes) do m
            g, _ = on_backend(tb -> gradient(tb, m, wave, n -> DirichletFunction(n, wave_face)); rtol=1e-10)
            gg, _ = on_backend(tb -> gradient(tb, m, wave, n -> DirichletFunction(n, wave_face); scheme=Gauss()); rtol=1e-10)
            e = cellerror(m, g, wave_grad)
            @test e < 2cellerror(m, gg, wave_grad)
            e
        end
        @test issorted(errs, rev=true)
        @test log(errs[1]/errs[3])/log(h[1]/h[3]) > 0.8 # boundary cells keep the maximum error first order
    end

    @testset "the normal derivative of a corrected jump is exact on skewed faces for a linear field" begin
        a = ScalarField(QUAD)
        initialise!(QUAD, a, lin2d)
        ∇a = Grad(a; mesh=QUAD, scheme=LeastSquares(), bcs=bind_patches((phi=patch_bcs(QUAD, n -> DirichletFunction(n, lin2d_face)),), QUAD).phi)
        grad!(∇a)
        fc, fo = map(J -> (f = FaceScalarField(QUAD); f .= NormalGradient(J, QUAD); f.values), (corrected(∇a), FaceJump(∇a)))
        inner = length(QUAD.boundary_cellsID)+1:length(QUAD.faces)
        exact = [QUAD.faces.area[f]*(SVector(2.0, -0.7, 0.0)⋅QUAD.faces.normal[f]) for f ∈ inner]
        @test maximum(abs, fc[inner] .- exact) < 1e-10*maximum(abs, exact)
        @test maximum(abs, fo[inner] .- exact) > 1e-2*maximum(abs, exact)
    end

    @testset "$TF mesh keeps $TF results" for (TF, TI) ∈ ((Float32, Int32), (Float64, Int64))
        mesh = test_mesh_2d(12, 10; jitter=0.2, cells=:tri, float_type=TF, integer_type=TI)
        for (scheme, limiter) ∈ ((LeastSquares(), NoLimiter()), (LsqMidpoint(), NoLimiter()), (Gauss(), Venkatakrishnan(5.0)))
            _, g = on_backend(tb -> gradient(tb, mesh, wave, Zerogradient; scheme, limiter); rtol=TF === Float32 ? 1e-4 : 1e-10)
            @test eltype(eltype(g)) == TF
            @test all(v -> all(isfinite, v), g)
        end
    end
end

# NEW SECTION: limiters
interior(mesh) = setdiff(eachindex(mesh.cells), mesh.boundary_cellsID)

# |limited| / |raw| per cell; 1 where the raw gradient is zero
function factors(mesh, init, limiter; set=nothing)
    raw, lim = on_backend(tb -> gradient(tb, mesh, init, Zerogradient; scheme=Gauss(), limiter, set); rtol=1e-12)
    [norm(r) > 0 ? norm(l)/norm(r) : 1.0 for (r, l) ∈ zip(raw, lim)], lim
end
const SLOPE = SVector(0.3e-3, -0.7e-3, 0.0)
linear_factors(mesh, limiter) = [l ⋅ SLOPE/(SLOPE ⋅ SLOPE) for l ∈ factors(mesh,
    (x, y, z) -> SLOPE ⋅ SVector(x, y, z) + 2.0, limiter; set=(x, y, z) -> SLOPE)[2]]

# grad! of a limited gradient over a raw one gives both
@testset "limited copy of a raw gradient: $scheme" for scheme ∈ (Gauss(), LsqMidpoint())
    m = backend_mesh(TB, LQUAD)
    phi = ScalarField(m)
    initialise!(m, phi, ramp)
    bcs = bind_patches((phi=patch_bcs(LQUAD, Zerogradient),), m).phi
    raw = Grad(phi; mesh=m, scheme, bcs)
    lim = Grad(phi; mesh=m, scheme, limiter=MFaceBased(), bcs, raw)
    alone = Grad(phi; mesh=m, scheme, limiter=MFaceBased(), bcs)
    host(g) = map(c -> Array(getfield(g.result, c).values), (:x, :y, :z))
    grad!(raw); grad!(lim); grad!(alone)
    @test host(lim) == host(alone)
    @test host(raw) != host(lim)
    phi.values .*= 2
    grad!(lim); grad!(alone)
    @test host(lim) == host(alone)
end

@testset "limiters" begin
    if TB.name === :cpu
        @testset "the constructors check their number" begin
            @test Venkatakrishnan().K == 5.0
            @test Venkatakrishnan(1).K === 1.0
            @test Venkatakrishnan(0.5f0).K === 0.5f0
            @test_throws ErrorException Venkatakrishnan(-1.0)
            @test_throws ErrorException CellBased(2.0)
        end
    end

    TB.name === :cpu && @testset "the cells across a periodic pair bound a gradient as those inside do: $limiter" for limiter ∈ (CellBased(), FaceBased(), MFaceBased())
        mesh = connect(test_mesh_2d(8, 3), [(:left, :right)])
        values = [sin(3i) + 0.2j for i ∈ 1:8, j ∈ 1:3]
        function limited(shift)
            φ = ScalarField(mesh)
            φ.values .= vec(circshift(values, (shift, 0)))
            g = Grad(φ; mesh, limiter, bcs=bind_patches((φ=[Periodic(:left, :right), Zerogradient(:bottom), Zerogradient(:top)],), mesh).φ)
            grad!(g)
            reshape([g[i] for i ∈ 1:24], 8, 3)
        end
        @test limited(3) ≈ circshift(limited(0), (3, 0)) rtol=1e-12
    end

    @testset "factor in [0, 1]: $limiter" for limiter ∈ (Venkatakrishnan(0.0), Venkatakrishnan(5.0), CellBased(), FaceBased(), MFaceBased(), Smooth())
        for mesh ∈ (LQUAD, LTRI), f ∈ (stepf, swave)
            psi, _ = factors(mesh, f, limiter)
            @test all(p -> 0 ≤ p ≤ 1 + 1e-12, psi)
        end
    end

    @testset "Venkatakrishnan: no 0/0 with a sub-normal gradient (K = 0)" for mesh ∈ (LQUAD, LTRI)
        psi, lim = factors(mesh, tiny, Venkatakrishnan(0.0))
        @test all(v -> all(isfinite, v), lim)
        @test all(p -> 0 ≤ p ≤ 1, psi)
    end

    @testset "linear field" begin
        # uniform quads: every allowed/extrapolated ratio is at least 2, so no K limits
        for K ∈ (0.0, 5.0)
            @test all(isapprox.(linear_factors(LQUAD, Venkatakrishnan(K))[interior(LQUAD)], 1; atol=1e-12))
        end
        # triangles: K = 0 limits a linear field (Barth-Jespersen does not); ε lifts it, monotonically in K
        @test all(isapprox.(linear_factors(LTRI, CellBased())[interior(LTRI)], 1; atol=1e-12))
        mins = [minimum(linear_factors(LTRI, Venkatakrishnan(K))[interior(LTRI)]) for K ∈ (0.0, 0.01, 0.1, 1.0)]
        @test mins[1] < 0.95
        @test issorted(mins)
        @test mins[end] > 1 - 1e-6
    end

    @testset "Venkatakrishnan vs Barth-Jespersen on a step" for mesh ∈ (LQUAD, LTRI)
        for f ∈ (stepf, ramp) # ε = 0: never less limiting than BJ
            @test all(factors(mesh, f, Venkatakrishnan(0.0))[1] .≤ factors(mesh, f, CellBased())[1] .+ 1e-12)
        end
        @test count(factors(mesh, ramp, Venkatakrishnan(0.0))[1] .< factors(mesh, ramp, CellBased())[1] .- 1e-3) > 0
        bj = factors(mesh, stepf, CellBased())[1]
        ext = findall(p -> p < 1e-12, bj) # BJ zeroes the gradient of local extrema; ε² ≈ 16 against a jump of 1 keeps part
        @test !isempty(ext)
        @test all(factors(mesh, stepf, Venkatakrishnan(0.1))[1][ext] .> 0.5)
    end

    @testset "vector field limited per component like the scalar: $limiter" for limiter ∈ (Venkatakrishnan(), MFaceBased())
        _, gU = on_backend(tb -> gradient(tb, LTRI, (x, y, z) -> SVector(stepf(x, y, z), swave(x, y, z), 0.0),
            Zerogradient; scheme=Gauss(), limiter); rtol=1e-12)
        limiter isa MFaceBased && continue # multidimensional: one factor for all components
        _, lx = factors(LTRI, stepf, limiter)
        _, ly = factors(LTRI, swave, limiter)
        @test all(i -> gU[i][1, :] ≈ lx[i] && gU[i][2, :] ≈ ly[i], eachindex(lx))
    end
end
