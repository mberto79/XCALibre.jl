export Traction

"""
    Traction(patch, t)

A condition of the displacement of a solid (`ElasticStress`) where the force per unit area `t` (N/m²) acts on the patch, a vector or a
function `(x, t, i) -> SVector`. The displacement there follows from the solution, for which the gradient scheme is `LeastSquares()`.

# Example
    Traction(:right, (1e6, 0, 0))
"""
struct Traction{P,V} <: AbstractNeumann
    patch::P
    value::V
end
units(::Type{<:Traction}) = (value=SI.pressure,)
@inline boundary_law(bc::Traction, face, data, step) = DiffusiveFlux(at_face(bc.value, face, step))
leaves_value(::Traction) = true
