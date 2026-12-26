# the scalar transport that derivatives.jl and adjoint.jl differentiate, and differences to compare with
include(joinpath(@__DIR__, "common.jl"))
using ForwardDiff
import XCALibre.ModelFramework as MF
import XCALibre.Simulate as SI

on(m) = backend_mesh(TB, m)
# one tag for every row: that of a closure would compile the case again for each
seeded(p) = [ForwardDiff.Dual{:p}(x, ntuple(j -> 1.0*(j == k), length(p))) for (k, x) ∈ enumerate(p)]
gradient(f, p) = collect(ForwardDiff.partials(f(seeded(p))))
errmsg(f) = try (f(); "") catch e sprint(showerror, e) end
central(f, p; h=1e-5) = [(f(p .+ h .* (1:length(p) .== k)) - f(p .- h .* (1:length(p) .== k)))/2h for k ∈ eachindex(p)]

# NEW SECTION: steady transport of a scalar, D and the inlet value its parameters

struct Transport{T,I,R} <: AbstractModel
    D::T
    u::T
    integrator::I
    relaxation::R
end
MF.fields(::Transport) = (phi=FieldSpec(ScalarField), mdotf=FieldSpec(FaceScalarField))
function MF.setup(m::Transport, state)
    (; phi, mdotf, region) = state
    (; face_normal, face_area) = SI.mesh(region)
    u = SVector(m.u, 0.0, 0.0)
    mdotf.values .= dot.(Ref(u), face_normal) .* face_area
    flux = Divergence(mdotf, phi) - Laplacian(ConstantScalar(m.D), phi)
    (; eqn=isnothing(m.integrator) ? Equation(flux == 0; region, m.relaxation) : Equation(Time(phi) + flux == 0; region, m.integrator))
end
MF.update!(m::MF.Bound{<:Transport{<:Any,Nothing}}) = (solve!(m.eqn); m.eqn.method.relaxation isa FieldRelaxation && relax!(m.eqn))
MF.update!(m::MF.Bound{<:Transport}) = advance!(m.eqn)

tight(; solver=Bicgstab(), preconditioner=Jacobi(), kw...) =
    SolverSetup(; solver, preconditioner, convergence=1e-13, relax=1.0, rtol=1e-13, atol=1e-15, kw...)
function transport(p, m; setup=tight(), output=nothing, u=1.0, integrator=nothing, right=0.0, initial=(;), schemes=Schemes(), runtime=Runtime(iterations=2),
        relaxation=DiagonalDominance(), boundaries=(phi=[Dirichlet(:left, p[2]), Dirichlet(:right, right), Zerogradient(:bottom), Zerogradient(:top)],), kw...)
    D = p[1]
    explicit = !isnothing(integrator)
    Simulation(Physics(time=explicit ? Transient() : Steady(), domain=m, sources=explicit ? (phi=(x, t) -> D*x[1],) : (;), models=(Transport(promote(D, u)..., integrator, relaxation),)),
        Configuration(; solvers=(phi=setup,), schemes=(phi=schemes,), initial, boundaries);
        runtime, output, value_type=eltype(p), kw...)
end
energy(φ, cell, p) = p[1]*φ^2*cell.volume
function J(p, m; kw...)
    sim = run!(transport(p, m; kw...))
    V = m.cells.volume
    SV = XCALibre.Solve
    SV.global_sum(p[1]*sum(SV.owned(m, sim[:phi].values .^ 2 .* V)), m)
end
const P0 = [0.2, 1.5]
