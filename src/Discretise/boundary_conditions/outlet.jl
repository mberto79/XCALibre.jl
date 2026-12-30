export Outlet


"""
    Outlet <: AbstractNeumann

Outlet boundary condition with backflow prevention: the flow leaves with the values of the cell.

For the **density-based solver**, this behaves as a zero-gradient (extrapolated)
outlet when flow is leaving the domain. When backflow is detected (interior normal
velocity directed into the domain), the flux is taken against fluid at rest at the pressure and
temperature of their conditions, which prevents spurious mass ingestion.

For **pressure-based solvers** (SIMPLE/PISO), this behaves identically to
`Zerogradient` and applies to both scalar and vector fields.

# Example
    Outlet(:outlet)
"""
struct Outlet{P,V} <: AbstractNeumann
    patch::P
    value::V
end

Outlet(name::Symbol) = Outlet(name, 0)

@maths boundary_law(::Outlet) = Gradient(0)
@inline share(::Outlet, r, face) = zero(face.delta)
# reversed flow is clipped for upwind-biased schemes only
@inline lower(::Divergence, scheme, ::Outlet, r, face, ϕ, φ, i) =
    upwind_biased(scheme) ? (max(ϕ, zero(ϕ)), zero(ϕ)) : (ϕ, zero(ϕ))
outflow(::Outlet) = true
