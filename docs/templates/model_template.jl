# A new model: copy this file, rename PassiveScalar, replace fields and update!, run it.
# The whole contract is in `?AbstractModel`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: fields, units, update!

# a scalar c carried by the flow and diffused: ∂(ρc)/∂t + ∇·(ṁc) − ∇·(ρD∇c) = 0
@kwdef struct PassiveScalar{T} <: AbstractModel
    D::T = 1e-3
end

# what it owns: allocated by the simulation, given conditions, written, restarted from checkpoints
fields(::PassiveScalar) = (c=FieldSpec(ScalarField; units=SI.dimensionless),)
# the dimensions of its parameters
units(::Type{<:PassiveScalar}) = (D=SI.kinematic_viscosity,)

# each pass of the algorithm, at the model's slot (AfterFlow unless given At(slot, model)). The signature names what it uses: its own fields and
# parameters, and those of the flow, the material or other models; here the density and the mass flux
@maths update!((; c, D, rho, mdotf)::PassiveScalar) = solve!(Time(rho, c) + Divergence(mdotf, c) - Laplacian(rho*D, c) == 0)

# binds, runs, and restarts from a snapshot after it is bound again with the same fields
test_model(PassiveScalar(), () -> cavity_case(transient=true, iterations=4, models=(PassiveScalar(),)))

# in a case: Physics(...; models=(PassiveScalar(D=1e-4),)), with conditions, a solver and schemes for :c
