# A new boundary condition: copy this file, rename TotalPressure, replace the law, run it.
# The whole contract is in `?check_bc`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
using LinearAlgebra
import XCALibre: boundary_law

# total kinematic pressure p0 at an inlet: the face pressure is p0 - |U|²/2, U the velocity of the face's cell
struct TotalPressure{P,V} <: AbstractBoundary
    patch::P    # the patch name; bind swaps it for the patch
    value::V    # p0, in the element type of the field once bound
end

# the signature names what the law uses, each the value at a face of the patch: a parameter (`value`, evaluated there when it is a function of position and
# time), a field of the region (`U` in the cell of the face, `Uf` on it), the geometry (`normal`, `centre`, `area`, `delta`), `time`. One response (Value,
# Gradient, Mixed, DiffusiveFlux, Tangential, Directed, LaggedValue): the framework lowers it for every term and scheme, and takes face values, normal gradients and
# boundary fluxes from it
@maths boundary_law((; U, value)::TotalPressure) = Value(value - (U⋅U)/2)

# contract, law (inferred, allocation-free), lowerings and the constant solution on an in-memory mesh
test_bc(TotalPressure(:left, 1e5))

# in a case: boundaries = (p = [TotalPressure(:inlet, 1e5), ...], ...)
