# A new model: copy this file, rename PassiveScalar, replace fields, setup and update!, run it.
# The whole contract is in `?AbstractModel`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: fields, dependencies, units, setup, update!

# a scalar c carried by the flow and diffused: ∂(ρc)/∂t + ∇·(ṁc) − ∇·(ρD∇c) = 0
@kwdef struct PassiveScalar{T} <: AbstractModel
    D::T = 1e-3
end

# what it owns: allocated by the simulation, given conditions, written, restarted from checkpoints
fields(::PassiveScalar) = (c=FieldSpec(ScalarField; units=SI.dimensionless),)
# what it reads, by name: fields of the flow, the material or other models; here the density and the mass flux
dependencies(::Type{<:PassiveScalar}) = (:rho, :rhof, :mdotf)
# the dimensions of its parameters
units(::Type{<:PassiveScalar}) = (D=SI.kinematic_viscosity,)

# once, when the simulation is built: equations and operators, never fields; `state` holds its fields and reads
function setup(m::PassiveScalar, state)
    (; c, rho, rhof, mdotf, region) = state
    c_eqn = Equation(Time(rho, c) + Divergence(mdotf, c) - Laplacian(Pointwise(ρ -> ρ*m.D, rhof), c) == 0; region)
    (; c_eqn)
end

# each pass of the algorithm, at the model's slot (AfterFlow unless given At(slot, model))
update!(m::Bound{<:PassiveScalar}) = solve!(m.c_eqn)

# binds, runs, and restarts from a snapshot after setup is rebuilt with the same fields
test_model(PassiveScalar(), () -> cavity_case(transient=true, iterations=4, models=(PassiveScalar(),)))

# in a case: Physics(...; models=(PassiveScalar(D=1e-4),)), with conditions, a solver and schemes for :c
