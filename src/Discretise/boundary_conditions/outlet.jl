export Outlet


"""
    Outlet <: AbstractNeumann

Outlet boundary condition with backflow prevention.

For the **density-based solver**, this behaves as a zero-gradient (extrapolated)
outlet when flow is leaving the domain. When backflow is detected (interior normal
velocity directed into the domain), an impermeable wall flux is applied to prevent
spurious mass ingestion. This is equivalent to a one-way valve at the boundary.

For **pressure-based solvers** (SIMPLE/PISO), this behaves identically to
`Zerogradient` and applies to both scalar and vector fields.

# Example
    Outlet(:outlet)
"""
struct Outlet{I,V,R<:UnitRange} <: AbstractNeumann
    ID::I
    value::V
    IDs_range::R
end
Adapt.@adapt_structure Outlet

Outlet(name::Symbol) = Outlet(name, 0)

@inline boundary_law(bc::Outlet, face, data, step) = Gradient(0)
# reversed flow is clipped for upwind-biased schemes only
@inline lower(::Divergence, scheme, ::Outlet, r, face, ϕ, φ, i) =
    upwind_biased(scheme) ? (max(ϕ, zero(ϕ)), zero(ϕ)) : (ϕ, zero(ϕ))
