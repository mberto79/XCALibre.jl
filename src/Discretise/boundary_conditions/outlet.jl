export Outlet


"""
    Outlet <: AbstractNeumann

Outlet boundary condition with backflow prevention: the flow leaves with the values of the cell.

For the **density-based solver**, this behaves as a zero-gradient (extrapolated)
outlet when flow is leaving the domain. When backflow is detected (interior normal
velocity directed into the domain), the flux is taken against fluid at rest at the pressure and
temperature of their conditions, which prevents spurious mass ingestion.

For **pressure-based solvers** (SIMPLE/PISO), this is the `Zerogradient` of scalar and vector fields, with one difference: a
flow that turns back brings no velocity with an upwind-biased scheme, and the value of the cell of a scalar.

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
# fluid at rest enters: the velocity alone is clipped, a scalar such as T at 0 would not be that of any fluid
@inline lower(::Divergence, scheme, ::Outlet, r, face, ϕ, φ::AbstractVectorField) =
    upwind_biased(scheme) ? (max(ϕ, zero(ϕ)), zero(ϕ)) : (ϕ, zero(ϕ))
outflow(::Outlet) = true
