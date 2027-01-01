export FixedHeatFlux

"""
    FixedHeatFlux(patch, value)

A wall that takes the heat flux `value` (W/m², positive into the domain). A condition of the temperature, or of the energy
variable of a compressible flow; the wall temperature follows from the flux and the conductivity.

# Example
    FixedHeatFlux(:tankWall, 3.5)
"""
struct FixedHeatFlux{P,V,S} <: AbstractNeumann
    patch::P
    value::V
    own::S # how the region conducts, set when the condition binds
end
FixedHeatFlux(patch, value) = FixedHeatFlux(patch, value, nothing)
units(::Type{<:FixedHeatFlux}) = (value=SI.heat_flux,)

@maths boundary_law((; value, own, here)::FixedHeatFlux) = heat_exchange(own, zero(value), zero(value), value, here)
@inline heat_exchange(::Nothing, h, T, q, here) = DiffusiveFlux(q) # of a scalar whose diffusivity is not known
@inline explicit_flux(::CrossDiffusion, t, ::FixedHeatFlux, ::Mixed, face) = nothing # the flux is the whole of it
