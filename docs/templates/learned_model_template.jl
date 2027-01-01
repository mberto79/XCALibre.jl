# A learned model: copy this file, rename LearnedViscosity, give it your network and features, run it.
# The whole contract is in `?AbstractModel`; XCALibre's CI runs this file (test/gate/models.jl, on 1 and 2 ranks).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: fields, setup, update!

# an eddy viscosity inferred from cell features; it owns `nut_ml` (`nut` when given as `turbulence=` in place of a model)
struct LearnedViscosity{N,F} <: AbstractModel
    network::N  # Flux, Lux, ONNX: any callable on a matrix on the device of the mesh (move it there: `gpu(net)`)
    features::F # the names it reads, the list `Sample` writes for its training
end

fields(::LearnedViscosity) = (nut_ml=FieldSpec(ScalarField; units=SI.kinematic_viscosity),)

# once: the feature matrix, a row per feature and a column per owned cell, on the device of the mesh
setup(m::LearnedViscosity, state) = (; X=FeatureBuffer(state.region, m.features))

# each pass: gather the features, infer on the owned cells, then fill the ghost cells (a broadcast exchanges nothing)
function update!(m::Bound{<:LearnedViscosity})
    (; X, nut_ml, region) = m
    pack!(X)
    owned(region, nut_ml) .= vec(m.params.network(X.data))
    exchange!(region, nut_ml)
end

# a stand-in for a trained network: Prandtl's mixing length (κy)²√(2S:S) from the rows (S:S, W:W, y)
struct MixingLength{T}
    kappa::T
end
(n::MixingLength)(X) = (eltype(X)(n.kappa) .* X[3:3, :]).^2 .* sqrt.(2 .* X[1:1, :])

const FEATURES = (invariants(:gradU), :wall_distance)

# binds, runs, and restarts from a snapshot after setup is rebuilt with the same fields
test_model(LearnedViscosity(MixingLength(0.41), FEATURES),
    () -> cavity_case(transient=true, iterations=4, models=(LearnedViscosity(MixingLength(0.41), FEATURES),)))

# in a case: Physics(...; models=(LearnedViscosity(net, FEATURES),)); its training data, the same list:
# monitors=(Sample(FEATURES; targets=(:nut,), every=Iterations(100)),)
