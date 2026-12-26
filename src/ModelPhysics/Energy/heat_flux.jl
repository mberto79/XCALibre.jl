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

dependencies(bc::FixedHeatFlux) = conducting_fields(bc.own)
@inline boundary_law(bc::FixedHeatFlux, face, data, step) = heat_exchange(bc.own, face, data, zero(bc.value), zero(bc.value), bc.value)
@inline heat_exchange(::Nothing, face, data, h, T, q) = DiffusiveFlux(q) # of a scalar whose diffusivity is not known
@inline explicit_flux(::CrossDiffusion, t, ::FixedHeatFlux, ::Mixed, face) = nothing # the flux is the whole of it
