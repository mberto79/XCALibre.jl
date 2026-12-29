# A learned model: copy this file, rename LearnedViscosity, give it your network and features, run it.
# The whole contract is in `?AbstractModel`; XCALibre's CI runs this file (test/gate/models.jl, on 1 and 2 ranks).
using XCALibre
using XCALibre.Testing
import XCALibre.ModelFramework: fields, update!

# an eddy viscosity inferred from cell features; it owns `nut_ml` (`nut` when given as `turbulence=` in place of a model)
struct LearnedViscosity{N,F} <: AbstractModel
    network::N  # Flux, Lux, ONNX: any callable on a matrix on the device of the mesh (move it there: `gpu(net)`)
    features::F # the names it reads, the list `Sample` writes for its training
end

fields(::LearnedViscosity) = (nut_ml=FieldSpec(ScalarField; units=SI.kinematic_viscosity),)

# each pass: the features, a row each and a column per cell on the device of the mesh, and what the network makes of them
@maths function update!((; nut_ml, network, features)::LearnedViscosity)
    X = feature_matrix(features)
    nut_ml .= $(vec(network(X)))
end

# a stand-in for a trained network: Prandtl's mixing length (κy)²√(2S:S) from the rows (S:S, W:W, y)
struct MixingLength{T}
    kappa::T
end
(n::MixingLength)(X) = (eltype(X)(n.kappa) .* X[3:3, :]).^2 .* sqrt.(2 .* X[1:1, :])

const FEATURES = (invariants(grad(:U)), :wall_distance)

# binds, runs, and restarts from a snapshot after it is bound again with the same fields
test_model(LearnedViscosity(MixingLength(0.41), FEATURES),
    () -> cavity_case(transient=true, iterations=4, models=(LearnedViscosity(MixingLength(0.41), FEATURES),)))

# in a case: Physics(...; models=(LearnedViscosity(net, FEATURES),)); its training data, the same list:
# monitors=(Sample(FEATURES; targets=(:nut,), every=Iterations(100)),)
