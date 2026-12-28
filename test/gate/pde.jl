# Equations of your own: coefficients and stored quantities that are functions of the unknown, Newton's method, unknowns of every
# kind solved together (phase field, elasticity, consolidation), tensors. On cuda and mpi one row per kernel family.
include(joinpath(@__DIR__, "common.jl"))
import XCALibre.ModelFramework: fields, setup, update!
import XCALibre: state_flux, conditions, conserved, physical_flux, wave_speed
import Adapt
import XCALibre.Simulate as SI

const SIDES = (:left, :right, :bottom, :top)
values_of(sim, name) = host_cells(TB, sim.region.domain, sim[name])
settings(solver=nothing; preconditioner=Jacobi(), kw...) = SolverSetup(; solver, preconditioner, rtol=1e-2, atol=1e-14, itmax=500, kw...)
# a case of one model `m`: its conditions by field, and its fields' initial values
run_model(m, mesh; time, boundaries, initial=(;), solvers=map(_ -> settings(), boundaries), schemes=map(_ -> Schemes(), boundaries)) =
    run!(Simulation(Physics(domain=backend_mesh(TB, mesh), models=(m,)), Configuration(; schemes, solvers, boundaries, initial); time, output=nothing))
centres(mesh) = mesh.cells.centre

# NEW SECTION: functions of the unknown

# ∂θ(φ)/∂t - ∇⋅(k(φ)∇φ) = s
struct Nonlinear{Θ,K} <: AbstractModel
    θ::Θ
    k::K
    s::Float64
end
fields(::Nonlinear) = (phi=FieldSpec(ScalarField),)
function setup(m::Nonlinear, (; phi, region))
    diffusion = -Laplacian(m.k, phi)
    (; system=System(Equation((isnothing(m.θ) ? diffusion : Time(m.θ, phi) + diffusion) == Source(m.s); region)), taken=Ref{Any}(nothing))
end
update!(m::Bound{<:Nonlinear}) = (m.taken[] = newton!(m.system; rtol=1e-10))

@testset "∇⋅((1 + φ²)∇φ) = 0: second order, in a few steps of Newton's method" begin
    # φ + φ³/3 is linear from 0 to 2 + 8/3
    exact(x) = (y = (2 + 8/3)*x; r = 2.0; foreach(_ -> r -= (r + r^3/3 - y)/(1 + r^2), 1:50); r)
    errors = map(on_device((10, 20), 1)) do n
        mesh = test_mesh_2d(n, 2)
        sim = run_model(Nonlinear(nothing, φ -> 1 + φ^2, 0.0), mesh; time=Steady(iterations=1),
            boundaries=(phi=[Dirichlet(:left, 0.0), Dirichlet(:right, 2.0), Zerogradient(:bottom), Zerogradient(:top)],))
        taken = only(sim.algorithm.models).taken[]
        @test taken.converged && taken.iterations <= 8
        maximum(abs, values_of(sim, :phi) .- [exact(c[1]) for c ∈ centres(mesh)])
    end
    @test errors[1] < 5e-3 && (length(errors) == 1 || 3 < errors[1]/errors[2] < 5)
end

@testset "∂θ(φ)/∂t stores what the source gives, $(nameof(typeof(scheme)))" for scheme ∈ on_device((Euler(), BDF2()), 2)
    θ(φ) = φ + φ^3
    sim = run_model(Nonlinear(θ, 1.0, 2.0), test_mesh_2d(3, 3); time=Transient(scheme; dt=0.1, iterations=10), initial=(phi=0.5,),
        boundaries=(phi=[Zerogradient(n) for n ∈ SIDES],))
    @test all(φ -> isapprox(θ(φ), θ(0.5) + 2.0; rtol=1e-9), values_of(sim, :phi))
    TB.name === :cpu && @test newton!(only(sim.algorithm.models).system).converged # already solved: to round-off
end

# one linear solve a step: K follows φ along the line through its last values, as the scheme asks of what a term reads explicitly
struct SolvedOnce{I} <: AbstractModel
    integrator::I
end
fields(::SolvedOnce) = (phi=FieldSpec(ScalarField),)
setup(m::SolvedOnce, (; phi, region)) = (; eqn=(e = Time(phi) - Laplacian(φ -> 1 + φ^2, phi) == 0; isnothing(m.integrator) ? Equation(e; region) : Equation(e; region, m.integrator)))
update!(m::Bound{<:SolvedOnce{Nothing}}) = solve!(m.eqn)
update!(m::Bound{<:SolvedOnce}) = advance!(m.eqn)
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
function setup(::Water, (; h, U, hU, region))
    W = StateField((; h, hU))
    (; W, W_eqn=Equation(Time(W) + Divergence(ShallowWater(h, U, 9.81), W; scheme=Upwind()) == 0; region, integrator=RK2()))
end
update!((; h, U, hU, W_eqn)::Bound{<:Water}) = (@. hU = h*U; advance!(() -> (@. U = hU/h), W_eqn); @. U = hU/h)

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
function setup((; M, κ, solver)::CahnHilliard, (; phi, mu, region))
    phi_eqn = Equation(Time(phi) - Implicit(Laplacian(M, mu)) == 0; region)
    mu_eqn = Equation(Si(1, mu) + Implicit(Laplacian(κ, phi)) == Source(map(φ -> φ^3 - φ, phi)); region)
    (; system=System(phi_eqn, mu_eqn; solver))
end
update!(m::Bound{<:CahnHilliard}) = newton!(m.system; rtol=1e-9)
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
fields(::Elastic) = (u=FieldSpec(VectorField),)
setup((; λ, μ)::Elastic, (; u, region)) = (; taken=Ref{Any}(nothing), system=System(Equation(-ElasticStress(λ, μ, u) == 0; region); solver=FieldSplit(itmax=300, memory=60)))
update!(m::Bound{<:Elastic}) = (m.taken[] = newton!(m.system; rtol=1e-9))
elastic(m, mesh, u) = run_model(m, mesh; time=Steady(iterations=1), boundaries=(; u), solvers=(u=settings(Cg(); rtol=1e-1),), schemes=(u=Schemes(gradient=LeastSquares()),))
@testset "elasticity: a uniform strain is exact on an orthogonal mesh and close to it on others ($name)" for (name, ν, tol, mesh) ∈ on_device((
        ("ν = 0.3", 0.3, 1e-8, test_mesh_2d(6, 5)), ("ν = 0.49", 0.49, 1e-8, test_mesh_2d(6, 5)),
        ("jittered", 0.3, 1e-2, test_mesh_2d(8, 8; jitter=0.2)), ("triangles", 0.3, 3e-2, test_mesh_2d(8, 8; cells=:tri))), 1)
    G = SMatrix{3,3}(1.0, -0.2, 0.0, 0.5, 0.3, 0.0, 0.0, 0.0, 0.0)*1e-4 # isbits, read on a device
    sim = elastic(Elastic(lame(E, ν)...), mesh, [DirichletFunction(n, (x, t, i) -> G*x) for n ∈ SIDES])
    @test only(sim.algorithm.models).taken[].converged
    @test maximum(((u, x),) -> norm(u - G*x), zip(values_of(sim, :u), centres(mesh))) < 1e-4*tol
end
@testset "elasticity: a bar pulled by a Traction, its sides free" begin
    mesh, σ = test_mesh_2d(8, 4; lengths=(2.0, 1.0)), 1e6
    sim = elastic(Elastic(lame(E, ν)...), mesh, [Symmetry(:left), Symmetry(:bottom), Traction(:right, (σ, 0, 0)), Traction(:top, (0, 0, 0))])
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
fields(::Consolidation) = (u=FieldSpec(VectorField), p=FieldSpec(ScalarField))
function setup((; λ, μ, M, k, β)::Consolidation, (; u, p, region))
    ∇p, ∇u = bind!(region, grad(p)), kept!(bind!(region, grad(u)))
    strain = ScalarField(region)
    strain_rate = rate(strain; region, result=ScalarField(region))
    u_eqn = Equation(-ElasticStress(λ, μ, u) == -Source(∇p.result); region)
    p_eqn = Equation(Time(1/M, p) - Laplacian(k, p) + Si(β, p) - Explicit(Si(β, p)) == -Source(strain_rate.result); region)
    (; ∇p, ∇u, strain, strain_rate, taken=Ref{Any}(nothing), system=System(u_eqn, p_eqn; solver=FieldSplit(itmax=300)))
end
function update!(m::Bound{<:Consolidation})
    (; ∇p, ∇u, strain) = m
    m.taken[] = newton!(m.system; rtol=1e-8) do
        grad!(∇p)
        grad!(∇u)
        foreach_cell(i -> strain[i] = tr(∇u[i]), strain)
        ddt!(m.strain_rate)
    end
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
    @test only(sim.algorithm.models).taken[].converged
    @test maximum(abs, values_of(sim, :p) .- [exact(c[2]) for c ∈ centres(mesh)]) < 0.02p₀
end

# NEW SECTION: tensors

struct Tensors <: AbstractModel end
fields(::Tensors) = (tau=FieldSpec(SymmetricTensorField),)
# a source of 2 for τ_yy, given in all nine components
function setup(::Tensors, (; tau, region))
    S = TensorField(region)
    S.yy.values .= 2
    (; eqn=Equation(-Laplacian(1, tau) == Source(S); region))
end
update!(m::Bound{<:Tensors}) = solve!(m.eqn)
@testset "a tensor unknown: each component by the conditions of its own" begin
    A, B = [1.0 2 3; 2 4 5; 3 5 6], [0.0 1 0; 1 0 0; 0 0 1]
    mesh = test_mesh_2d(4, 2)
    sim = run_model(Tensors(), mesh; time=Steady(iterations=1), solvers=(tau=SolverSetup(solver=Cg(), rtol=1e-12),),
        boundaries=(tau=[Dirichlet(:left, SMatrix{3,3}(A)), Dirichlet(:right, SMatrix{3,3}(B)), Zerogradient(:bottom), Zerogradient(:top)],))
    exact(x) = A + x[1]*(B - A) + x[1]*(1 - x[1])*Diagonal([0, 1, 0])
    @test all(((τ, x),) -> isapprox(τ, exact(x); atol=1.01/64), zip(values_of(sim, :tau), centres(mesh)))
end
