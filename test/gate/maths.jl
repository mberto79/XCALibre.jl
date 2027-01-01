# Functions written as their maths (`@maths`): formulas follow the fields, `.=` stores, each operator against its definition, the loops against
# the formulas, what is refused and why. On cuda and mpi one row per kernel family.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.ModelFramework as MF
import XCALibre.ModelFramework: fields, update!, derived!
import XCALibre.Maths as MA
import XCALibre.Simulate as SI
import XCALibre.Fields: wrote!

struct Probed <: AbstractModel end
const MESH = test_mesh_2d(7, 5; jitter=0.15)
const SIDES = (:left, :right, :bottom, :top)
p_of(x) = 1 + 2x[1] - x[2]
u_of(x) = SVector(x[1] + 2x[2], 3x[1] - x[2], 0.0)
# p and U linear, with their values on every patch
function linear_region(tb; mesh=MESH, gradient=LeastSquares(), laplacian=Corrected(), interpolation=Linear(), p_wall=n -> DirichletFunction(n, (x, t, i) -> p_of(x)))
    m = backend_mesh(tb, mesh)
    p, U, a, phif = ScalarField(m), VectorField(m), ScalarField(m), FaceScalarField(m)
    initialise!(m, p, (x, y, z) -> p_of((x, y)))
    initialise!(m, U, (x, y, z) -> u_of((x, y)))
    s = Schemes(; gradient, laplacian, divergence=LinearUpwind(), interpolation)
    bcs = bind_patches((p=[p_wall(n) for n ∈ SIDES], U=[DirichletFunction(n, (x, t, i) -> u_of(x)) for n ∈ SIDES],
        a=[Zerogradient(n) for n ∈ SIDES]), m)
    Region(:main, m, Clock(Float64; dt=0.1), (; p, U, a, phif), (; schemes=(p=s, U=s, a=s), boundaries=bcs))
end
bound_on(r, c=Probed()) = MA.bound_to(r, c)
read(m, f) = (MA.define!(f, m); f(m))
values_of(tb, r, φ) = host_cells(tb, r.domain, φ)
centres = [c for c ∈ MESH.cell_centre]

# NEW SECTION: operators

@maths function stored_operators!((; p, U, phif, centre, normal, area, volume)::Probed, a, v, w)
    a .= magsqr(symm(grad(U))) + div((u_of.(centre) ⋅ normal)*area) # 1 + 1 + 2(5/2)², and U has no divergence
    v .= grad(p) + reconstruct(normal_gradient(p))
    phif .= convected(p, flux(U))
    w .= div(phif*normal*area)
end
@testset "gradients, fluxes, divergences and what a flux carries: exact for linear fields" begin
    function of(tb)
        r = linear_region(tb)
        a, v, w = ScalarField(r.domain), VectorField(r.domain), VectorField(r.domain)
        read(bound_on(r), m -> stored_operators!(m, a, v, w))
        [SVector(x, y..., z...) for (x, y, z) ∈ zip(values_of(tb, r, a), values_of(tb, r, v), values_of(tb, r, w))]
    end
    s = on_backend(of; rtol=1e-12)
    @test all(x -> x[1] ≈ 14.5, s)
    inside = setdiff(eachindex(MESH.cells), MESH.boundary_cellsID) # the correction of a normal gradient stops at the boundary
    @test all(x -> x[2:4] ≈ [4, -2, 0], s[inside])
    @test all(x -> isapprox(x[5:7], [2, -1, 0]; atol=1e-10), s) # ∇⋅(p n)
end

@maths stored_divergence!((; U)::Probed, a) = a .= 1 + div(flux(U))
@maths gradient_of_formula!((; p)::Probed, v) = v .= grad(2p + 1; like=p)
@testset "the gradient of a formula with the schemes of a field: $gradient" for gradient ∈ on_device((LeastSquares(), LsqMidpoint()), 1)
    v = on_backend(tb -> (r = linear_region(tb; gradient); v = VectorField(r.domain); read(bound_on(r), m -> gradient_of_formula!(m, v)); values_of(tb, r, v)); rtol=1e-11)
    @test all(≈(SVector(4.0, -2.0, 0.0); atol=1e-10), v)
end
@testset "SkewCorrected() takes the velocity to the centre of a face: ∇⋅U of a linear U is zero on a distorted mesh, which Linear() misses" begin
    of(interpolation) = tb -> (r = linear_region(tb; interpolation); a = ScalarField(r.domain); read(bound_on(r), m -> stored_divergence!(m, a)); values_of(tb, r, a))
    @test all(≈(1; atol=1e-11), on_backend(of(SkewCorrected()); rtol=1e-11))
    TB.name === :cpu && @test !all(≈(1; atol=1e-3), of(Linear())(TB))
    if TB.name === :cpu # a gradient of the velocity for its boundary values alone would be one more in every iteration
        r = linear_region(TB; interpolation=SkewCorrected()); U = XCALibre.Maths.at_faces(r, r.fields.U)
        @test XCALibre.Fields.track(U.gradient) ∉ XCALibre.Fields.maker(U.boundary).inputs
    end
end

# a flux carries h + K as one: with K = 5 - h both sides of ∇⋅(ϕ(h + K)) = ∇⋅(5ϕ) agree on every face, limited gradients and a periodic seam included
@maths carried_together!((; h, K, phif)::Probed) = solve!(Divergence(phif, h; with=K) + Si(1.0, h) == div(5*phif) + h)
TB.name === :cpu && @testset "two scalars convected as one, $(nameof(typeof(scheme))), $name" for scheme ∈ (Upwind(), LinearUpwind(), Limited(LinearUpwind()), LUSTLU()),
        (name, m, sides) ∈ (("walls", MESH, zg), ("periodic", connect(test_mesh_2d(12, 10), [(:left, :right)]), (n...) -> [Periodic(:left, :right), zg(:bottom, :top)...]))
    h, K, phif = ScalarField(m), ScalarField(m), FaceScalarField(m)
    K.values .= [2 + 100sum(abs2, c - SVector(0.4, 0.6, 0.0)) for c ∈ m.cells.centre]
    h.values .= 5 .- K.values
    phif.values .= cos.(5.0 .* eachindex(m.faces))
    foreach(((f, p),) -> phif.values[p] = -phif.values[f], zip(m.connections.face, m.connections.partner))
    r = Region(:main, m, Clock(Float64), (; h, K, phif), (; schemes=(h=Schemes(divergence=scheme, limiter=CellBased()), K=Schemes()), solvers=(h=SolverSetup(solver=Bicgstab()),),
        boundaries=bind_patches((h=sides(SIDES...), K=sides(SIDES...)), m)))
    read(bound_on(r), carried_together!)
    @test only(r.equations).stats[1].initial_residual < 1e-12
end

@maths function face_values!((; p, U, phif)::Probed, weighted, upwinded)
    phif .= flux(U)
    weighted .= mean(p; scheme=Harmonic())
    upwinded .= upwind(p, phif)
end
@maths total((; volume)::Probed) = volume_integral(1/volume)
@maths flow((; phif)::Probed, patch) = surface_integral(phif, patch) - surface_integral(phif, patch)
TB.name === :cpu && @testset "means of two cells, the cell a flux comes from, integrals" begin
    r = linear_region(TB)
    a, b = FaceScalarField(r.domain), FaceScalarField(r.domain)
    m = bound_on(r)
    read(m, m -> face_values!(m, a, b))
    (; phif, p) = r.fields
    @test all(length(MESH.boundary_cellsID)+1:length(MESH.faces)) do f
        P, N = MESH.face_ownerCells[f]
        minmax(p[P], p[N])[1] - 1e-14 <= a[f] <= minmax(p[P], p[N])[2] + 1e-14 && b[f] == (phif[f] >= 0 ? p[P] : p[N])
    end
    @test all(f -> a[f] ≈ p_of(MESH.faces.centre[f]), eachindex(MESH.boundary_cellsID)) # the condition there
    @test read(m, total) ≈ length(MESH.cells) && read(m, m -> flow(m, :left)) == 0
end

# a fluid at rest in its hydrostatic pressure, of a density that varies in the cells: the force and the pressure gradient cancel on every face
@maths function at_rest!((; p, a)::Probed, ϕ, ψ)
    F = driving_force(-ψ*normal_gradient(a), p)
    ϕ .= F - normal_gradient(p)
end
TB.name === :cpu && @testset "a force and the pressure it is balanced by leave no flux, $(nameof(typeof(L)))" for L ∈ (Corrected(), Orthogonal())
    r = linear_region(TB; laplacian=L, p_wall=Zerogradient)
    (; p, a) = r.fields
    initialise!(MESH, a, (x, y, z) -> sin(3x)*y)
    p .= -2.0 .* a
    ϕ = FaceScalarField(MESH)
    read(bound_on(r), m -> at_rest!(m, ϕ, 2.0))
    @test maximum(abs, ϕ.values) < 1e-12
end

# NEW SECTION: formulas and stored values

@maths function twice!((; p, a)::Probed, first_x, second_x)
    slope = grad(p)
    a .= 0
    first_x .= slope ⋅ $(SVector(1.0, 0, 0))
    p .+= p
    second_x .= slope ⋅ $(SVector(1.0, 0, 0))
end
@maths swapped!((; p, a)::Probed) = (p, a) .= flipped.(p, a)
flipped(x, y) = (y, x)
TB.name === :cpu && @testset "a formula is that of the present fields; several fields from one function" begin
    r = linear_region(TB)
    a, b = ScalarField(MESH), ScalarField(MESH)
    m = bound_on(r)
    read(m, m -> twice!(m, a, b))
    inner = [i for i ∈ eachindex(a.values) if i ∉ MESH.boundary_cellsID]
    @test all(i -> a[i] ≈ 2 && b[i] ≈ 4, inner)
    p = copy(r.fields.p.values)
    read(m, swapped!)
    @test r.fields.a.values == p && all(iszero, r.fields.p.values)
end

@maths renamed((; p)::Probed) = (a = p^2; a)
@maths wrong_kind!((; p, U)::Probed) = p .= U
@maths at_the_wrong_place!((; p, U)::Probed) = p .= flux(U)
@maths nowhere((; viscocity)::Probed) = viscocity
@maths gradient_of!((; p, U)::Probed) = U .= grad(p)
TB.name === :cpu && @testset "what is refused, and a stale value found" begin
    r = linear_region(TB)
    m = bound_on(r)
    @test_throws "`a = ...` names a formula, and `a` is a field" MA.define!(renamed, m)
    @test_throws "`p` is a scalar field, and what is stored in it is a vector" MA.define!(wrong_kind!, m)
    @test_throws "is of the faces" MA.define!(at_the_wrong_place!, m)
    @test_throws "reads `viscocity`, which is no field of the region" MA.define!(nowhere, m)
    @test_throws "is given in the signature" macroexpand(@__MODULE__, :(@maths f((; p)::Probed) = p = 1))
    read(m, gradient_of!)
    r.fields.p.values .*= 2 # behind the framework's back
    MA.CHECKING[] = true
    @test_throws "was read stale" try gradient_of!(m) finally MA.CHECKING[] = false end
    wrote!(r.fields.p)
    gradient_of!(m)
    @test any(u -> u ≈ [4, -2, 0], [r.fields.U[i] for i ∈ eachindex(MESH.cells)])
end

# NEW SECTION: loops

@maths function with_loops!((; p, U, a, volume)::Probed, b)
    total, most = 0.0, $(SVector(0.0, 0.0, 0.0))
    @cells i begin
        S = symm(grad(U)[i])
        a[i] = p[i] > 1 ? p[i]*tr(S*S) : 0.0
        x = a[i]
        for _ ∈ 1:3
            x = (x + p[i]^2/x)/2
        end
        b[i] = a[i] > 0 ? x : p[i]
        total += p[i]*volume[i]
        most += U[i]
    end
    total, most
end
weighed(p, s) = p > 1 ? p*s : zero(p)
root(a, p) = a > 0 ? foldl((x, _) -> (x + p^2/x)/2, 1:3; init=a) : p
@maths function over_faces!((; U, phif, normal, area)::Probed)
    out, all_of_it = 0.0, 0.0
    @faces f begin
        phif[f] = U[f] ⋅ normal[f]*area[f]
        all_of_it += area[f]
    end
    @faces f ∈ :right begin
        out += phif[f]
    end
    out, all_of_it
end
@testset "loops: several results of one pass, sums, iterations in a cell, faces and patches" begin
    function of(tb)
        r = linear_region(tb)
        b = ScalarField(r.domain)
        m = bound_on(r)
        total, most = read(m, m -> with_loops!(m, b))
        out, faces = read(m, over_faces!)
        [SVector.(values_of(tb, r, r.fields.a), values_of(tb, r, b)); [SVector(total, out), SVector(most[1], most[2]), SVector(faces, 0.0)]]
    end
    s = on_backend(of; rtol=1e-12)
    n, V = length(MESH.cells), MESH.cell_volume
    p = p_of.(centres)
    @test first.(s[1:n]) ≈ weighed.(p, 14.5) && last.(s[1:n]) ≈ root.(weighed.(p, 14.5), p)
    @test s[n+1] ≈ [sum(p .* V), 2.0] && s[n+2] ≈ sum(u_of.(centres))[1:2] && s[n+3][1] ≈ sum(MESH.faces.area)
end

# NEW SECTION: one model written both ways, as the contributor guide shows

const BOTH_WAYS = Module(:k_omega_both_ways)
Base.include(BOTH_WAYS, pkgdir(XCALibre, "docs", "templates", "k_omega_both_ways.jl"))
@testset "k-ω as formulas and with loops: the same fields" begin
    fields_of(tb, model) = (sim = run!(bound(incompressible(tb; iterations=5, turbulence=model))); map(n -> host_cells(tb, sim.region.domain, sim[n]), (:k, :omega, :nut)))
    a, b, c = fields_of(TB, KOmega()), fields_of(TB, BOTH_WAYS.FormulaKOmega()), fields_of(TB, BOTH_WAYS.LoopKOmega())
    @test all(map((x, y) -> isapprox(x, y; rtol=1e-12), a, b)) && all(map((x, y) -> isapprox(x, y; rtol=1e-10), a, c))
end
