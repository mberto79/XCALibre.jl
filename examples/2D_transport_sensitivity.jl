using XCALibre, ForwardDiff
using LinearAlgebra, StaticArrays
import XCALibre.ModelFramework: fields, units, setup, update!
import XCALibre.Simulate: mesh

# How the steady distribution of a scalar carried by a uniform stream depends on its diffusivity and on its value at
# the inlet: the gradient of one result by dual numbers through the run, by the discrete adjoint and by differences

# ∇·(Uφ) − ∇·(D∇φ) = 0
struct ScalarTransport{T,V} <: AbstractModel
    D::T
    U::V
end

fields(::ScalarTransport) = (phi=FieldSpec(ScalarField), mdotf=FieldSpec(FaceScalarField))
units(::Type{<:ScalarTransport}) = (D=SI.kinematic_viscosity, U=SI.velocity)

function setup(m::ScalarTransport, state)
    (; phi, mdotf, region) = state
    (; face_normal, face_area) = mesh(region)
    U = m.U
    foreach_face(f -> mdotf[f] = (U ⋅ face_normal[f])*face_area[f], mdotf)
    eqn = Equation(Divergence(mdotf, phi) - Laplacian(ConstantScalar(m.D), phi) == 0; region)
    (; eqn)
end

update!(m::Bound{<:ScalarTransport}) = solve!(m.eqn)

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
domain = adapt(CPU(), UNV2D_mesh(joinpath(grids_dir, "laplace_2d_mesh.unv"), scale=0.001))

# the case as a function of its parameters; `value_type` is their number type, so dual numbers go through the run
function transport(p)
    D, φ_inlet = p
    model = Physics(time=Steady(), models=(ScalarTransport(D, SVector(1.0, 0.0, 0.0)),); domain)
    config = Configuration(
        solvers=(phi=SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-12, relax=1.0, rtol=1e-12, atol=1e-14),),
        schemes=(phi=Schemes(divergence=Upwind(), laplacian=Orthogonal()),),
        boundaries=(phi=[Dirichlet(:left_wall, φ_inlet), Dirichlet(:right_wall, 0.0), Zerogradient(:bottom_wall), Zerogradient(:upper_wall)],))
    Simulation(model, config; runtime=Runtime(iterations=2), output=nothing, value_type=eltype(p))
end

# J = ∫ φ² dV, and as a function of one cell for the adjoint
J(p) = sum(run!(transport(p))[:phi].values .^ 2 .* domain.cell_volume)
objective(φ, cell, p) = φ^2*cell.volume

p = [5e-3, 2.0] # diffusivity (m²/s), inlet value

forward = ForwardDiff.gradient(J, p)                 # one linear solve more per parameter
adjoint = adjoint_gradient(transport, objective, p)  # one transposed solve for any number of parameters
differences = map(eachindex(p)) do k
    h = 1e-4*p[k]
    (J(p + h*(eachindex(p) .== k)) - J(p - h*(eachindex(p) .== k)))/2h
end
@info "dJ/d(D, φ_inlet)" forward adjoint differences
