export Outlet


"""
    Outlet <: AbstractNeumann

Outlet boundary condition with backflow prevention.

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
# reversed flow is clipped for upwind-biased schemes only
@inline carrying(scheme, ::Outlet, ϕ) = upwind_biased(scheme) ? max(ϕ, zero(ϕ)) : ϕ
@inline lower(::Divergence, scheme, bc::Outlet, r, face, ϕ, φ, i) = (carrying(scheme, bc, ϕ), zero(ϕ))
outflow(::Outlet) = true
