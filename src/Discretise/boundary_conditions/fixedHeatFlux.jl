export FixedHeatFlux


"""
    FixedHeatFlux <: AbstractNeumann

Fixed wall heat flux boundary condition for a temperature field.

# Inputs
- `ID` Name of the boundary given as a symbol (e.g. `:tankWall`). Internally it
  gets replaced with the boundary index ID.
- `value` Heat flux in W/m^2, **positive into the domain**.

# Example
    FixedHeatFlux(:tankWall, 3.5)

# Implementation

For a temperature equation containing `- Laplacian{scheme}(keff, T)`, the
diffusive term integrated over a boundary cell contributes

    -sum_f keff * area * (dT/dn)_out

and a prescribed inward flux `q` fixes `keff * (dT/dn)_out = q` on that face
(the conductive flux vector is `-keff*grad(T)`, so heat flowing *in* means the
outward normal gradient is positive). The face contribution is therefore the
known constant `-q*area` on the left-hand side, i.e. `+q*area` on the right.

The coefficient is independent of `keff`: prescribing the flux prescribes the
whole term. That also means `q = 0` reduces exactly to `Zerogradient`, which
returns `(0, 0)` — a useful cross-check on the sign.
"""
struct FixedHeatFlux{I,V,R<:UnitRange} <: AbstractNeumann
    ID::I
    value::V
    IDs_range::R
end
Adapt.@adapt_structure FixedHeatFlux

@inline boundary_law(bc::FixedHeatFlux, face, data, step) = DiffusiveFlux(bc.value)
