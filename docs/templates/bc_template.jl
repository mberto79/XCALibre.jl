# A new boundary condition: copy this file, rename TotalPressure, replace the law, run it.
# The whole contract is in `?check_bc`; XCALibre's CI runs this file (test/gate/conventions.jl).
using XCALibre
using XCALibre.Testing
using LinearAlgebra
import XCALibre: boundary_law, dependencies

# total kinematic pressure p0 at an inlet: the face pressure is p0 - |U|²/2, U the velocity of the face's cell
struct TotalPressure{P,V} <: AbstractBoundary
    patch::P    # the patch name; bind swaps it for the patch
    value::V    # p0, in the element type of the field once bound
end

# the fields the law reads, by name; bind passes them in `data`
dependencies(::Type{<:TotalPressure}) = (U=:U,)

# one response per face (Value, Gradient, Mixed, DiffusiveFlux, Tangential, LaggedValue): the framework lowers it
# for every term and scheme, and takes face values, normal gradients and boundary fluxes from it
@inline function boundary_law(bc::TotalPressure, face, data, step)
    U = data.U[face.cell]
    Value(bc.value - (U⋅U)/2)
end

# contract, law (inferred, allocation-free), lowerings and the constant solution on an in-memory mesh
test_bc(TotalPressure(:left, 1e5))

# in a case: boundaries = (p = [TotalPressure(:inlet, 1e5), ...], ...)
