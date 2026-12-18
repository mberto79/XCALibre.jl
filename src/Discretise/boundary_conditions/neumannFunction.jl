export NeumannFunction

"""
    NeumannFunction(ID, value) <: AbstractNeumann

Neumann boundary condition with a face-normal gradient given by a user-provided function.

# Input
- `ID` Name of the boundary given as a symbol (e.g. :outlet). Internally it gets replaced with the boundary index ID
- `value` Function, or struct subtyping `XCALibreUserFunctor`, that gives the face-normal gradient

# Function requirements

The function is called as `value(coords, time, index)`. For a scalar field it must return the
normal derivative as a plain number; for a vector field it must return an `SVector{3}` whose
components are the normal derivatives of the corresponding
vector component. `coords` is the coordinate vector of the face centre, `time` is the current
time (or iteration counter in steady simulations), and `index` is the local face index from `1`
to `N`, where `N` is the number of faces on the boundary. The calling convention is the one of
[`DirichletFunction`](@ref).

The gradient is taken along the outward unit normal of the boundary face, `g = ∇φ⋅n`. The face
value is `φ_f = φ_P + g δ`, where `φ_P` is the owner-cell value and `δ` the distance from the
cell centre to the face, and the diffusive flux into the domain through the face is `Γ g A`.
A function that returns zero gives the same results as `Zerogradient`, and a constant scalar `g` the
same results as `Neumann(ID, g)`.

# Example

    # scalar: gradient varying along the patch
    T_bc = NeumannFunction(:right, (x, t, i) -> -2.0*x[2])
    # vector: prescribed normal derivative of each velocity component
    U_bc = NeumannFunction(:top, (x, t, i) -> SVector(0.1, 0.0, 0.0))
"""
struct NeumannFunction{I,V,R<:UnitRange} <: AbstractNeumann
    ID::I
    value::V
    IDs_range::R
end
Adapt.@adapt_structure NeumannFunction

# face-normal gradient g of patch face `fID` (local index `i`) at `time`

@inline boundary_law(bc::NeumannFunction, face, data, step) = Gradient(bc.value(face.centre, step.time, face.patch_index))
