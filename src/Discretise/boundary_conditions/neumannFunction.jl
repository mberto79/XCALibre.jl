export NeumannFunction

"""
    NeumannFunction(ID, value) <: AbstractNeumann

Neumann boundary condition with a face-normal gradient given by a user-provided function.

# Input
- `ID` Name of the boundary given as a symbol (e.g. :outlet). Internally it gets replaced with the boundary index ID
- `value` Function or struct (<:XCALibreUserFunctor) returning the face-normal gradient

# Function requirements

The function passed to this boundary condition must have the signature

    g(coords, time, index) = dphi_dn::Number

for a scalar field, or

    g(coords, time, index) = SVector{3}(dux_dn, duy_dn, duz_dn)

for a vector field, where each component is the normal derivative of the corresponding
vector component. `coords` is the coordinate vector of the face centre, `time` is the current
time (or iteration counter in steady simulations), and `index` is the local face index from `1`
to `N`, where `N` is the number of faces on the boundary. The calling convention is the one of
[`DirichletFunction`](@ref).

The gradient is taken along the outward unit normal of the boundary face, `g = ∇φ⋅n`. The face
value is `φ_f = φ_P + g δ`, where `φ_P` is the owner-cell value and `δ` the distance from the
cell centre to the face, and the diffusive flux into the domain through the face is `Γ g A`. A
function returning zero gives the same results as `Zerogradient`, and a constant scalar `g` the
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
@inline _neumann_gradient(bc::NeumannFunction, faces, fID, time, i) =
    bc.value(faces.centre[fID], time, i)
@inline _neumann_gradient(bc::NeumannFunction, faces, fID, time, i, component) =
    bc.value(faces.centre[fID], time, i)[component.value]

# Laplacian: the boundary flux Γ g A is known, so it goes to the source with no diagonal part
@define_boundary NeumannFunction Laplacian{Linear} VectorField begin
    J = term.flux[fID]
    g = _neumann_gradient(bc, faces, fID, time, i, component)
    0.0, -term.sign*J*faces.area[fID]*g
end

@define_boundary NeumannFunction Laplacian{Linear} begin
    J = term.flux[fID]
    g = _neumann_gradient(bc, faces, fID, time, i)
    0.0, -term.sign*J*faces.area[fID]*g
end

# Convection: face value φ_P + g δ, implicit in φ_P and explicit in g δ
@define_boundary NeumannFunction Divergence{Linear} VectorField begin
    ap = term.sign*(term.flux[fID])
    g = _neumann_gradient(bc, faces, fID, time, i, component)
    ap, -g*ap*faces.delta[fID]
end

@define_boundary NeumannFunction Divergence{Upwind} VectorField begin
    ap = term.sign*(term.flux[fID])
    g = _neumann_gradient(bc, faces, fID, time, i, component)
    ap, -g*ap*faces.delta[fID]
end

@define_boundary NeumannFunction Divergence{LUST} VectorField begin
    ap = term.sign*(term.flux[fID])
    g = _neumann_gradient(bc, faces, fID, time, i, component)
    ap, -g*ap*faces.delta[fID]
end

# Bounded = upwind boundary with -Sp(div phi): subtract ap from the diagonal
@define_boundary NeumannFunction Divergence{BoundedUpwind} VectorField begin
    ap = term.sign*(term.flux[fID])
    g = _neumann_gradient(bc, faces, fID, time, i, component)
    0.0, -g*ap*faces.delta[fID]
end

@define_boundary NeumannFunction Divergence{Linear} begin
    ap = term.sign*(term.flux[fID])
    g = _neumann_gradient(bc, faces, fID, time, i)
    ap, -g*ap*faces.delta[fID]
end

@define_boundary NeumannFunction Divergence{Upwind} begin
    ap = term.sign*(term.flux[fID])
    g = _neumann_gradient(bc, faces, fID, time, i)
    ap, -g*ap*faces.delta[fID]
end

@define_boundary NeumannFunction Divergence{LUST} begin
    ap = term.sign*(term.flux[fID])
    g = _neumann_gradient(bc, faces, fID, time, i)
    ap, -g*ap*faces.delta[fID]
end

# Bounded = upwind boundary with -Sp(div phi): subtract ap from the diagonal
@define_boundary NeumannFunction Divergence{BoundedUpwind} begin
    ap = term.sign*(term.flux[fID])
    g = _neumann_gradient(bc, faces, fID, time, i)
    0.0, -g*ap*faces.delta[fID]
end

@define_boundary NeumannFunction Si begin
    0.0, 0.0
end
