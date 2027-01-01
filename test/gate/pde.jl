# Equations of your own: coefficients and stored quantities that are functions of the unknown, Newton's method, unknowns of every
# kind solved together (phase field, elasticity, consolidation), tensors. On cuda and mpi one row per kernel family.
include(joinpath(@__DIR__, "common.jl"))
import XCALibre.ModelFramework: fields, update!
import XCALibre: boundary_law, state_flux, conditions, conserved, physical_flux, wave_speed
import Adapt
import XCALibre.Simulate as SI

const SIDES = (:left, :right, :bottom, :top)
values_of(sim, name) = host_cells(TB, sim.region.domain, sim[name])
settings(solver=nothing; preconditioner=Jacobi(), kw...) = SolverSetup(; solver, preconditioner, rtol=1e-2, atol=1e-14, itmax=500, kw...)
# a case of one model `m`: its conditions by field, and its fields' initial values
run_model(m, mesh; time, boundaries, initial=(;), solvers=map(_ -> settings(), boundaries), schemes=map(_ -> Schemes(), boundaries)) =
    run!(Simulation(Physics(domain=backend_mesh(TB, mesh), models=(m,)), Configuration(; schemes, solvers, boundaries, initial); time, output=nothing))
centres(mesh) = mesh.cells.centre

# NEW SECTION: the faces of the boundary

# a uniform flow carries φ, which diffuses; it crosses the patches that give the value: what it carries out elsewhere is the value of the cell
struct Carried <: AbstractModel end
fields(::Carried) = (phi=FieldSpec(ScalarField), U=FieldSpec(VectorField; solved=false), phif=work_field(FaceScalarField))
@maths function update!((; phi, U, phif)::Carried)
    phif .= flux(U)
    solve!(Divergence(phif, phi) - Laplacian(0.5, phi) == 1.0*2.0)
end

# φ + 0.3 ∂φ/∂n is given
struct Both{P,V} <: AbstractBoundary
    patch::P
    value::V
end
@maths boundary_law((; value)::Both) = Mixed(1.0, 0.3, value)

@testset "a linear field is the solution on cells of any shape, by its value, its normal gradient or both on the patches: $name" for (name, mesh) ∈ on_device((
        ("skewed quads", test_mesh_2d(8, 8; skew=0.4, jitter=0.2)), ("triangles", test_mesh_2d(8, 8; skew=0.3, jitter=0.2, cells=:tri)),
        ("tetrahedra", test_mesh_3d(4, 4, 4; skew=0.2, jitter=0.1, cells=:tet))), 1)
    φ(x) = 1 + 2x[1] - 0.7x[2]
    ∇φ = SVector(2.0, -0.7, 0.0)
    slope(n) = only(∇φ ⋅ mesh.faces.normal[first(p.IDs_range)] for p ∈ mesh.boundaries if p.name === n)
    condition(n, g=slope(n)) = n ∈ (:left, :right) ? DirichletFunction(n, (x, t, i) -> φ(x)) : n === :bottom ? Both(n, (x, t, i) -> φ(x) + 0.3g) : NeumannFunction(n, (x, t, i) -> g)
    sim = run_model(Carried(), mesh; time=Steady(iterations=300, stop_when=Converged(1e-13)), initial=(U=[1.0, 0.0, 0.0], phi=1.0),
        boundaries=(phi=patch_bcs(mesh, condition), U=patch_bcs(mesh, n -> Dirichlet(n, [1.0, 0.0, 0.0]))),
        solvers=(phi=SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), rtol=1e-10, atol=1e-13),),
        schemes=(phi=Schemes(divergence=LinearUpwind(), laplacian=Corrected(), gradient=LeastSquares()),))
    @test values_of(sim, :phi) ≈ φ.(centres(mesh)) rtol=1e-8
    @test maximum(g -> norm(g - ∇φ), host_cells(TB, sim.region.domain, sim[grad(:phi)])) < 1e-6
end

TB.name === :cpu && @testset "the explicit corrections converge on cells sheared by $skew, the sides open or given" for skew ∈ (1.0, 3.0), open ∈ (true, false)
    mesh = test_mesh_2d(8, 8; skew)
    φ = ScalarField(mesh)
    bcs = bind_patches((; φ=[open && n !== :bottom ? Zerogradient(n) : Dirichlet(n, Float64(n === :bottom)) for n ∈ SIDES]), mesh).φ
    e = Equation(-Laplacian(1.0, φ) == Source(1.0); name=:φ, mesh, bcs, schemes=Schemes(gradient=LeastSquares()), relaxation=nothing, solver=settings(Cg(); rtol=1e-12))
    change(n) = (φ₀ = zeros(length(φ)); foreach(_ -> (φ₀ .= φ.values; solve!(e)), 1:n); maximum(abs, φ.values .- φ₀))
    first_change = change(15)
    @test change(15) < 0.7first_change
end

# the rate may stand on either side of an equation
struct Growth{S,I} <: AbstractModel
    sign::S
    integrator::I
end
fields(::Growth) = (phi=FieldSpec(ScalarField),)
@maths function update!((; phi, sign, integrator)::Growth)
    eqn = sign > 0 ? (Time(phi) - Laplacian(0.5, phi) == 1.0*2.0) : (-Time(phi) + Laplacian(0.5, phi) == -(1.0*2.0))
    isnothing(integrator) ? solve!(eqn) : advance!(eqn; integrator)
end
TB.name === :cpu && @testset "-∂φ/∂t + ... == -S is ∂φ/∂t - ... == S, $(nameof(typeof(integrator)))" for integrator ∈ (nothing, SSPRK3())
    of(sign) = values_of(run_model(Growth(sign, integrator), test_mesh_2d(4, 3); time=Transient(dt=1e-3, iterations=3), initial=(phi=1.0,),
        boundaries=(phi=[Dirichlet(:left, 0.0), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)],), solvers=(phi=settings(Cg(); rtol=1e-12),)), :phi)
    @test of(-1) ≈ of(1) rtol=1e-10
    @test maximum(of(1)) ≈ 1.006 rtol=1e-6
end

# a value kept from a field whose condition alone changes
struct Slope <: AbstractModel end
fields(::Slope) = (phi=FieldSpec(ScalarField; solved=false), g=work_field(VectorField))
@maths update!((; phi, g)::Slope) = g .= grad(phi)
TB.name === :cpu && @testset "a condition that is a function of time is taken at the time" begin
    sim = run_model(Slope(), test_mesh_2d(2, 1; lengths=(1.0, 1.0)); time=Transient(dt=1.0, iterations=3), initial=(phi=0.0,), solvers=(;), schemes=(phi=Schemes(),),
        boundaries=(phi=[DirichletFunction(:left, (x, t, i) -> t), Dirichlet(:right, 0.0), Zerogradient(:bottom), Zerogradient(:top)],))
    @test first(values_of(sim, :g))[1] ≈ -3.0/0.5
end

TB.name === :cpu && @testset "what comes back through an Outlet has the value of the cell: a uniform φ stays uniform" begin
    mesh = test_mesh_2d(4, 2)
    φ, U, F = ScalarField(mesh), VectorField(mesh), FaceScalarField(mesh)
    φ .= 300.0
    F .= (-1.0) .* getindex.(mesh.faces.normal, 1) .* mesh.faces.area
    bcs = bind_patches((; φ=[Dirichlet(:left, 300.0), Outlet(:right), Zerogradient(:bottom), Zerogradient(:top)]), mesh).φ
    e = Equation(Divergence(F, φ) - Laplacian(0.1, φ) == Source(0.0); name=:φ, mesh, bcs, schemes=Schemes(divergence=Upwind()), relaxation=nothing, solver=settings(Bicgstab(); rtol=1e-10))
    solve!(e)
    @test φ.values ≈ fill(300.0, length(φ))
end

# NEW SECTION: functions of the unknown

# ∇⋅((1 + φ²)∇φ) = 0
struct Steepening <: AbstractModel end
fields(::Steepening) = (phi=FieldSpec(ScalarField), steps=ScalarSpec(Int), converged=ScalarSpec(false))
@maths function update!((; phi, steps, converged)::Steepening)
    taken = newton!(-Laplacian(1 + phi^2, phi) == 0; rtol=1e-10)
    steps .= taken.iterations
    converged .= taken.converged
end
# ∂(φ + φ³)/∂t = 2
struct Storing <: AbstractModel end
fields(::Storing) = (phi=FieldSpec(ScalarField),)
@maths update!((; phi)::Storing) = newton!(Time(phi + phi^3) - Laplacian(1.0, phi) == 2; rtol=1e-10)

@testset "∇⋅((1 + φ²)∇φ) = 0: second order, in a few steps of Newton's method" begin
    # φ + φ³/3 is linear from 0 to 2 + 8/3
    exact(x) = (y = (2 + 8/3)*x; r = 2.0; foreach(_ -> r -= (r + r^3/3 - y)/(1 + r^2), 1:50); r)
    errors = map(on_device((10, 20), 1)) do n
        mesh = test_mesh_2d(n, 2)
        sim = run_model(Steepening(), mesh; time=Steady(iterations=1),
            boundaries=(phi=[Dirichlet(:left, 0.0), Dirichlet(:right, 2.0), Zerogradient(:bottom), Zerogradient(:top)],))
        @test sim[:converged][] && sim[:steps][] <= 8
        maximum(abs, values_of(sim, :phi) .- [exact(c[1]) for c ∈ centres(mesh)])
    end
    @test errors[1] < 6e-3 && (length(errors) == 1 || 3 < errors[1]/errors[2] < 5)
end

@testset "∂θ(φ)/∂t stores what the source gives, $(nameof(typeof(scheme)))" for scheme ∈ on_device((Euler(), BDF2()), 2)
    θ(φ) = φ + φ^3
    sim = run_model(Storing(), test_mesh_2d(3, 3); time=Transient(scheme; dt=0.1, iterations=10), initial=(phi=0.5,),
        boundaries=(phi=[Zerogradient(n) for n ∈ SIDES],))
    @test all(φ -> isapprox(θ(φ), θ(0.5) + 2.0; rtol=1e-9), values_of(sim, :phi))
end

# one linear solve a step: K follows φ along the line through its last values, as the scheme asks of what a term reads explicitly
struct SolvedOnce{I} <: AbstractModel
    integrator::I
end
fields(::SolvedOnce) = (phi=FieldSpec(ScalarField),)
@maths function update!((; phi, integrator)::SolvedOnce)
    phi_eqn = Time(phi) - Laplacian(1 + phi^2, phi) == 0
    isnothing(integrator) ? solve!(phi_eqn) : advance!(phi_eqn; integrator)
end
TB.name === :cpu && @testset "a coefficient that follows the unknown keeps the order of the scheme" begin
    mesh = test_mesh_2d(8, 1)
    solved(n; scheme=BDF2(), integrator=nothing) = values_of(run_model(SolvedOnce(integrator), mesh; time=Transient(scheme; dt=0.02/n, iterations=n), initial=(phi=x -> 1 + cos(π*x[1]),),
        solvers=isnothing(integrator) ? (phi=SolverSetup(solver=Cg(), rtol=1e-12, atol=1e-14),) : (;), boundaries=(phi=[Zerogradient(n) for n ∈ SIDES],)), :phi)
    φ = solved(640)
    e = [maximum(abs, solved(n) - φ) for n ∈ (20, 40)]
    @test e[1]/e[2] > 3.4
    @test maximum(abs, solved(400; scheme=Euler(), integrator=RK2()) - φ) < 1e-4
end

# NEW SECTION: a conservation law of your own, that of the contributor guide

struct ShallowWater{H,V,T} <: StateFlux # W = (h, hU)
    h::H
    U::V
    g::T
end
Adapt.@adapt_structure ShallowWater
conserved(::ShallowWater, (h, U)) = (h, h*U)
physical_flux(F::ShallowWater, (h, U), n) = (h*(U⋅n), h*(U⋅n)*U + F.g*h^2/2*n)
wave_speed(F::ShallowWater, (h, U), n) = abs(U⋅n) + sqrt(F.g*h)
conditions(::ShallowWater) = (:h, :U)
function state_flux(F::ShallowWater, face, scheme)
    hs, Us = face_states(scheme, F.h, nothing, face), face_states(scheme, F.U, nothing, face)
    riemann_flux(Rusanov(), F, (hs[1], Us[1]), (hs[2], Us[2]), face.normal, face.area)
end
function state_flux(F::ShallowWater, face, c, laws)
    P = face.cell
    hb, Ub = face_value(c.h, laws.h, F.h, face), face_value(c.U, laws.U, F.U, face)
    riemann_flux(Rusanov(), F, (F.h[P], F.U[P]), (hb, 2Ub - F.U[P]), face.normal, face.area)
end
struct Water <: AbstractModel end
fields(::Water) = (h=FieldSpec(ScalarField), U=FieldSpec(VectorField), hU=FieldSpec(VectorField))
@maths function update!((; h, U, hU)::Water)
    hU .= h*U
    W = StateField((; h, hU))
    advance!(Time(W) + Divergence(ShallowWater(h, U, 9.81), W; scheme=Upwind()) == 0; integrator=RK2()) do
        U .= hU/h
    end
    U .= hU/h
end

# 2 m of water beside 1 m: Stoker's plateau, 1.4538 m deep at 1.3058 m/s, between the bore and the rarefaction
@testset "a dam breaks: a conservation law of three functions" begin
    mesh = test_mesh_2d(200, 1; lengths=(40.0, 0.2))
    sim = run_model(Water(), mesh; time=Transient(dt=0.01, iterations=200), solvers=(;), schemes=(;), initial=(h=x -> x[1] < 20 ? 2.0 : 1.0, U=[0.0, 0.0, 0.0]),
        boundaries=(h=[Zerogradient(n) for n ∈ SIDES], U=[Slip(n) for n ∈ SIDES]))
    h, U = values_of(sim, :h), values_of(sim, :U)
    at = argmin(i -> abs(mesh.cell_centre[i][1] - 24.0), eachindex(h))
    @test h[at] ≈ 1.4538 rtol=5e-3
    @test U[at][1] ≈ 1.3058 rtol=1e-2
    @test sum(h)*0.2 ≈ 60.0 rtol=1e-12
end

# NEW SECTION: scalars solved together: the Cahn-Hilliard equation

struct CahnHilliard{S} <: AbstractModel
    M::Float64
    κ::Float64
    solver::S
end
fields(::CahnHilliard) = (phi=FieldSpec(ScalarField), mu=FieldSpec(ScalarField))
@maths function update!((; phi, mu, M, κ, solver)::CahnHilliard)
    phi_eqn = Time(phi) - Laplacian(M, mu) == 0
    mu_eqn = Si(1, mu) + Laplacian(κ, phi) == phi^3 - phi
    newton!(phi_eqn, mu_eqn; solver, rtol=1e-9)
end
@testset "Cahn-Hilliard: the mass stays, the block matrix and the split solves give one solution" begin
    mesh = test_mesh_2d(12, 12)
    φ₀(x) = 0.1 + 0.2cos(2π*x[1])*cos(π*x[2])
    solved(solver) = run_model(CahnHilliard(1e-2, 1e-2, solver), mesh; time=Transient(dt=0.05, iterations=20), initial=(phi=φ₀, mu=0.0),
        boundaries=(phi=[Zerogradient(n) for n ∈ SIDES], mu=[Zerogradient(n) for n ∈ SIDES]))
    φ = [values_of(solved(s), :phi) for s ∈ on_device((SolverSetup(solver=Gmres(), rtol=1e-4, itmax=500), FieldSplit(itmax=400)), 2)]
    @test all(φ -> isapprox(sum(φ), sum(φ₀, centres(mesh)); rtol=1e-8), φ)
    @test φ[1] ≈ φ[end] rtol=1e-6
    @test maximum(abs, φ[1]) > 0.3 # the phases part
end

# NEW SECTION: elasticity and consolidation

const E, ν = 1e9, 0.3
lame(E, ν) = (E*ν/((1 + ν)*(1 - 2ν)), E/(2*(1 + ν)))
struct Elastic{T} <: AbstractModel
    λ::T
    μ::T
end
fields(::Elastic) = (u=FieldSpec(VectorField), converged=ScalarSpec(false))
@maths function update!((; u, λ, μ, converged)::Elastic)
    taken = newton!(-ElasticStress(λ, μ, u) == 0; solver=FieldSplit(itmax=300, memory=60), rtol=1e-9)
    converged .= taken.converged
end
elastic(m, mesh, u; gradient=LeastSquares()) = run_model(m, mesh; time=Steady(iterations=1), boundaries=(; u), solvers=(u=settings(Cg(); rtol=1e-1),), schemes=(u=Schemes(; gradient),))
@testset "elasticity: a uniform strain is exact on an orthogonal mesh and close to it on others ($name)" for (name, ν, tol, mesh) ∈ on_device((
        ("ν = 0.3", 0.3, 1e-8, test_mesh_2d(6, 5)), ("ν = 0.49", 0.49, 1e-8, test_mesh_2d(6, 5)),
        ("jittered", 0.3, 1e-2, test_mesh_2d(8, 8; jitter=0.2)), ("triangles", 0.3, 3e-2, test_mesh_2d(8, 8; cells=:tri))), 1)
    G = SMatrix{3,3}(1.0, -0.2, 0.0, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0)*1e-4 # isbits, read on a device
    sim = elastic(Elastic(lame(E, ν)...), mesh, [DirichletFunction(n, (x, t, i) -> G*x) for n ∈ SIDES])
    @test sim[:converged][]
    @test maximum(((u, x),) -> norm(u - G*x), zip(values_of(sim, :u), centres(mesh))) < 1e-4*tol
end
@testset "elasticity: a bar pulled by a Traction, its sides free: $gradient" for gradient ∈ on_device((LeastSquares(), LsqMidpoint()), 1)
    mesh, σ = test_mesh_2d(8, 4; lengths=(2.0, 1.0)), 1e6
    sim = elastic(Elastic(lame(E, ν)...), mesh, [Symmetry(:left), Symmetry(:bottom), Traction(:right, (σ, 0, 0)), Traction(:top, (0, 0, 0))]; gradient)
    ε = SVector((1 - ν^2)*σ/E, -ν*(1 + ν)*σ/E, 0) # plane strain
    @test maximum(((u, x),) -> norm(u - ε .* x), zip(values_of(sim, :u), centres(mesh))) < 1e-6*norm(ε)
end

# Biot: ∇⋅σ(u) = ∇p, ∂(p/M + ∇⋅u)/∂t = ∇⋅(k∇p)
struct Consolidation <: AbstractModel
    λ::Float64
    μ::Float64
    M::Float64
    k::Float64
    β::Float64 # of the Schur complement
end
fields(::Consolidation) = (u=FieldSpec(VectorField), p=FieldSpec(ScalarField), converged=ScalarSpec(false))
@maths function update!((; u, p, λ, μ, M, k, β, converged)::Consolidation)
    strain = tr(grad(u))
    u_eqn = -ElasticStress(λ, μ, u) == -grad(p)
    p_eqn = Time(1/M, p) - Laplacian(k, p) + Si(β, p) - Explicit(Si(β, p)) == -ddt(strain)
    taken = newton!(u_eqn, p_eqn; solver=FieldSplit(itmax=300), rtol=1e-8)
    converged .= taken.converged
end
@testset "Terzaghi's column: a load carried by the water passes to the solid as it drains" begin
    λ, μ = lame(E, 0.2)
    σ, M, k, K = 1e6, 5e9, 1e-10, λ + 2μ
    S, dt = 1/M + 1/K, 1/16
    mesh = test_mesh_2d(1, 20; lengths=(0.05, 1.0))
    zg(names...) = [Zerogradient(n) for n ∈ names]
    sim = run_model(Consolidation(λ, μ, M, k, 1/(K*dt)), mesh; time=Transient(BDF2(); dt, iterations=64), solvers=(u=settings(Cg(); rtol=1e-1), p=settings(Cg(); rtol=1e-1)),
        schemes=(u=Schemes(gradient=LeastSquares()), p=Schemes()), boundaries=(p=[Dirichlet(:top, 0.0); zg(:left, :right, :bottom)],
            u=[Symmetry(:left), Symmetry(:right), Symmetry(:bottom), Traction(:top, (0, -σ, 0))]))
    t, p₀ = 64dt, σ/(K*S)
    exact(y) = sum(m -> 4p₀/(π*(2m + 1))*sin((2m + 1)*π*(1 - y)/2)*exp(-((2m + 1)*π/2)^2*k/S*t), 0:200)
    @test sim[:converged][]
    @test maximum(abs, values_of(sim, :p) .- [exact(c[2]) for c ∈ centres(mesh)]) < 0.02p₀
end

# NEW SECTION: tensors

struct Tensors <: AbstractModel end
fields(::Tensors) = (tau=FieldSpec(SymmetricTensorField),)
# a source of 2 for τ_yy, given in all nine components
@maths function update!((; tau, self)::Tensors)
    S = once(yy_source, self.region)
    solve!(-Laplacian(1, tau) == S)
end
yy_source(region) = (S = TensorField(region); S.yy.values .= 2; S)
@testset "a tensor unknown: each component by the conditions of its own" begin
    A, B = [1.0 2 3; 2 4 5; 3 5 6], [0.0 1 0; 1 0 0; 0 0 1]
    mesh = test_mesh_2d(4, 2)
    sim = run_model(Tensors(), mesh; time=Steady(iterations=1), solvers=(tau=SolverSetup(solver=Cg(), rtol=1e-12),),
        boundaries=(tau=[Dirichlet(:left, SMatrix{3,3}(A)), Dirichlet(:right, SMatrix{3,3}(B)), NeumannFunction(:bottom, (x, t, i) -> zero(SMatrix{3,3,Float64})),
            NeumannFunction(:top, (x, t, i) -> 0.0)],))
    exact(x) = A + x[1]*(B - A) + x[1]*(1 - x[1])*Diagonal([0, 1, 0])
    @test all(((τ, x),) -> isapprox(τ, exact(x); atol=1.01/64), zip(values_of(sim, :tau), centres(mesh)))
end
