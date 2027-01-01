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
    bcs = assign(region=m, (phi=patch_bcs(mesh, bc),)).phi
    r = Grad(phi; mesh=m, scheme, bcs)
    g = Grad(phi; mesh=m, scheme, limiter, bcs, raw=r) # limits a copy of r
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

@testset "gradients" begin
    @testset "LeastSquares exact on linear fields: $name" for (name, mesh, f, face) ∈ (
            ("skewed quads", QUAD, lin2d, lin2d_face), ("triangles", TRI, lin2d, lin2d_face),
            ("tetrahedra", TET, lin, lin_face))
        exact = c -> f === lin ? LIN_GRAD : SVector(2.0, -0.7, 0.0)
        g, _ = on_backend(tb -> gradient(tb, mesh, f, n -> DirichletFunction(n, face)); rtol=1e-10)
        @test cellerror(mesh, g, exact) < 1e-9*norm(LIN_GRAD)
        mesh === QUAD && continue # Green-Gauss with interpolated faces is not exact on skewed cells
        gg, _ = on_backend(tb -> gradient(tb, mesh, f, n -> DirichletFunction(n, face); scheme=Gauss()); rtol=1e-10)
        @test cellerror(mesh, gg, exact) > 1e-3*norm(LIN_GRAD)
    end

    @testset "LeastSquares vector field: tensor exact, rows equal the component gradients" begin
        g, _ = on_backend(tb -> gradient(tb, TRI, u_lin, n -> DirichletFunction(n, u_face)); rtol=1e-10)
        @test cellerror(TRI, g, _ -> A) < 1e-9
        gx, _ = on_backend(tb -> gradient(tb, TRI, (x, y, z) -> u_lin(x, y, z)[1],
            n -> DirichletFunction(n, (c, t, i) -> u_lin(c...)[1])); rtol=1e-10)
        @test all(g[i][1, :] ≈ gx[i] for i ∈ eachindex(gx))
    end

    @testset "LeastSquares uses the boundary values" begin
        g, _ = on_backend(tb -> gradient(tb, TRI, lin2d, n -> Dirichlet(n, 0.0)); rtol=1e-10)
        @test cellerror(TRI, g, _ -> SVector(2.0, -0.7, 0.0)) > 1e-3
    end

    @testset "LeastSquares with empty patches adds no z-variation" begin
        bc = n -> n ∈ (:back, :front) ? Empty(n) : Zerogradient(n)
        g, _ = on_backend(tb -> gradient(tb, SLAB, lin2d, bc); rtol=1e-10)
        @test all(v -> all(isfinite, v), g)
        @test maximum(v -> abs(v[3]), g) < 1e-9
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

    # the gradient of a jump is linear in its jumps; a corrected jump_flux is A ∂φ/∂n exactly for a linear field
    @testset "LeastSquares of face jumps: linear in the jumps; corrected jump_flux exact on skewed faces" begin
        function jumps(tb; fluxes=false)
            m = backend_mesh(tb, QUAD)
            a, b, gh = ScalarField(m), ScalarField(m), FaceScalarField(m)
            initialise!(m, a, lin2d); initialise!(m, b, wave); fill!(gh.values, 0.3)
            bcs(f) = assign(region=m, (phi=patch_bcs(QUAD, n -> DirichletFunction(n, f)),)).phi
            ∇a = Grad(a; mesh=m, scheme=LeastSquares(), bcs=bcs(lin2d_face))
            ∇b = Grad(b; mesh=m, scheme=LeastSquares(), bcs=bcs(wave_face))
            Ψ = Grad(FaceJump(∇a) + 2.0*(gh*FaceJump(∇b)); mesh=m, scheme=LeastSquares(), bcs=())
            grad!(Ψ) # refreshes the face values of ∇a and ∇b
            grad!(∇a); grad!(∇b)
            fluxes && return map(J -> (f = FaceScalarField(m); XCALibre.Calculate.face_term!(m, f, jump_flux, (), J); Array(f.values)),
                (corrected(∇a), FaceJump(∇a)))
            host_cells(tb, m, Ψ.result), host_cells(tb, m, ∇a.result) .+ 0.6 .* host_cells(tb, m, ∇b.result)
        end
        Ψ, combo = on_backend(jumps; rtol=1e-10)
        @test maxdiff(Ψ, combo) < 1e-12*scale(combo)
        fc, fo = jumps(SERIAL; fluxes=true) # exactness is CPU maths, on the whole mesh
        inner = length(QUAD.boundary_cellsID)+1:length(QUAD.faces)
        exact = [QUAD.faces.area[f]*(SVector(2.0, -0.7, 0.0)⋅QUAD.faces.normal[f]) for f ∈ inner]
        @test maximum(abs, fc[inner] .- exact) < 1e-10*maximum(abs, exact)
        @test maximum(abs, fo[inner] .- exact) > 1e-2*maximum(abs, exact)
    end

    @testset "$TF mesh keeps $TF results" for (TF, TI) ∈ ((Float32, Int32), (Float64, Int64))
        mesh = test_mesh_2d(12, 10; jitter=0.2, cells=:tri, float_type=TF, integer_type=TI)
        for (scheme, limiter) ∈ ((LeastSquares(), NoLimiter()), (Gauss(), Venkatakrishnan(5.0)))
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

# grad! of a limited gradient over a raw one limits a copy of the raw one as its caller refreshed it
@testset "limited copy of a raw gradient" begin
    m = backend_mesh(TB, LQUAD)
    phi = ScalarField(m)
    initialise!(m, phi, ramp)
    bcs = assign(region=m, (phi=patch_bcs(LQUAD, Zerogradient),)).phi
    raw = Grad(phi; mesh=m, bcs)
    lim = Grad(phi; mesh=m, limiter=MFaceBased(), bcs, raw)
    alone = Grad(phi; mesh=m, limiter=MFaceBased(), bcs)
    host(g) = map(c -> Array(getfield(g.result, c).values), (:x, :y, :z))
    grad!(raw); grad!(lim); grad!(alone)
    @test host(lim) == host(alone)
    @test host(raw) != host(lim)
    before = host(raw)
    phi.values .*= 2
    grad!(lim)
    @test host(raw) == before # not recomputed
    grad!(raw); grad!(lim); grad!(alone)
    @test host(lim) == host(alone)
end

@testset "limiters" begin
    if TB.name === :cpu
        @testset "Venkatakrishnan constructor" begin
            @test Venkatakrishnan().K == 5.0
            @test Venkatakrishnan(1).K === 1.0
            @test Venkatakrishnan(0.5f0).K === 0.5f0
            @test_throws ErrorException Venkatakrishnan(-1.0)
        end
    end

    @testset "factor in [0, 1]: $limiter" for limiter ∈ (Venkatakrishnan(0.0), Venkatakrishnan(5.0), CellBased(), FaceBased(), MFaceBased())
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
            Extrapolated; scheme=Gauss(), limiter); rtol=1e-12)
        limiter isa MFaceBased && continue # multidimensional: one factor for all components
        _, lx = factors(LTRI, stepf, limiter)
        _, ly = factors(LTRI, swave, limiter)
        @test all(i -> gU[i][1, :] ≈ lx[i] && gU[i][2, :] ≈ ly[i], eachindex(lx))
    end
end

# NEW SECTION: deprecated forms (host API until 0.8.0)
if TB.name === :cpu
    @testset "old gradient, limiter and divergence forms" begin
        mesh = test_mesh_2d(6, 5; skew=0.2, jitter=0.1)
        config = Configuration(solvers=nothing, schemes=nothing, boundaries=nothing,
            hardware=Hardware(backend=CPU(), workgroup=4), runtime=Runtime(iterations=1, write_interval=-1, time_step=1))
        BCs = assign(region=mesh, (phi=[Dirichlet(:left, 1.0), Zerogradient(:right), Zerogradient(:bottom), Dirichlet(:top, 0.0)],))
        phi = ScalarField(mesh)
        phi.values .= [sin(3c[1]) + c[2]^2 for c ∈ mesh.cell_centre]
        phif, d_old = FaceScalarField(mesh), ScalarField(mesh)
        XCALibre.ModelPhysics.remember_mesh!(mesh, (phi, phif, d_old)) # as the Physics constructor does
        for S ∈ (Gauss, LeastSquares)
            old = Grad{S}(phi)
            grad!(old, FaceScalarField(mesh), phi, BCs.phi, 0.0, config)
            limit_gradient!(FaceBased(mesh), old, phi, config)
            new = Grad(phi; mesh, scheme=S(), limiter=FaceBased(), bcs=BCs.phi)
            grad!(new)
            @test old.result.x.values == new.result.x.values && old.result.y.values == new.result.y.values
            @test limit_gradient!(nothing, old, phi, config) === nothing
        end
        interpolate!(mesh, phif, phi)
        old = Grad{Gauss}(phif)
        grad!(old, phif, config)
        new = Grad(phi; mesh, bcs=Prefilled(), buffer=phif)
        grad!(new)
        @test old.result.x.values == new.result.x.values
        psif = FaceScalarField(mesh)
        psif.values .= mesh.face_area
        div!(d_old, psif, config)
        d_new = Div(psif; mesh)
        div!(d_new)
        @test d_old.values == d_new.result.values
    end
end
