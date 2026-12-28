export ConjugateHeat

"""
    ConjugateHeat(; extra_flux=nothing, dT_ref=1e-3)

Heat conducted across an `Interface`: the two sides take one face temperature and one heat flux, `q = H (T₂ - T₁)`,
from the temperatures of the two cells and the conductance `1/H = δ₁/k₁ + δ₂/k₂` between them, `k` with its turbulent
part in a flow. A region is a solid (`Conduction()`) or a flow: compressible (`SensibleEnthalpy`,
`InternalEnergy`, `TotalEnergy`), incompressible or two-phase (`SensibleEnthalpy`).
`extra_flux=:q_rad` adds the heat a component gives on one of the two patches or on both (`SurfaceRadiation`), absorbed by
the surface they share; the balance of the interface is that of the conducted heat less what each patch absorbs.
At the port of a component the patch reads the conductance `h` (W/m²/K) and temperature `T` the component sets, and the port
the heat flow `Q` (W).
`dT_ref` (K) sets the flux `H dT_ref` below which the imbalance does not count: that of an isothermal start.
"""
struct ConjugateHeat{X,T,S} <: AbstractInterfaceLaw
    extra_flux::X # the name in a Val
    dT_ref::T
    own::S # how the region of a side conducts, set when the side binds
end
ConjugateHeat(; extra_flux=nothing, dT_ref=1e-3) = ConjugateHeat(_named(extra_flux), dT_ref, nothing)
units(::Type{<:ConjugateHeat}) = (dT_ref=SI.temperature_difference,)
const PlainConjugateHeat = ConjugateHeat{Nothing}

coupled_fields(::ConjugateHeat) = (:T,)
sends(::ConjugateHeat) = (:h, :T)
sends(::ConjugateHeat, ::Side) = (:h, :T, :q, :dq)
sends(::PlainConjugateHeat, ::Side) = (:h, :T)
flux_name(::ConjugateHeat, side) = :Q
dependencies(law::ConjugateHeat, side) = (; conducting_fields(law.own)..., absorbed_fields(law.extra_flux; optional=true)...)
@inline sent(law::PlainConjugateHeat, side, face, data) = (h=cell_conductance(law.own, face, data), T=data.T[face.cell])
@inline function sent(law::ConjugateHeat, side, face, data)
    T = data.T[face.cell]
    q, dq = absorbed(law.extra_flux, face, data, T)
    (h=cell_conductance(law.own, face, data), T, q, dq)
end
@inline function boundary_laws(law::ConjugateHeat, side, face, data)
    h, T = data.other.h[face.patch_index], data.other.T[face.patch_index]
    q, dq = absorbed_by_both(law, face, data, T)
    heat_exchange(law.own, face, data, h - dq, T, q)
end
@inline coupled_flux(law::PlainConjugateHeat, side, face, data) =
    conductance(law, face, data)*(data.other.T[face.patch_index] - data.T[face.cell])
# conducted into the region less what its own patch absorbs, at the surface temperature that balances the two sides
@inline function coupled_flux(law::ConjugateHeat, side, face, data)
    h₁, T₁ = cell_conductance(law.own, face, data), data.T[face.cell]
    h₂, T₂ = data.other.h[face.patch_index], data.other.T[face.patch_index]
    q, dq = absorbed_by_both(law, face, data, T₂)
    T = T₂ + (h₁*(T₁ - T₂) + q)/(h₁ + h₂ - dq)
    h₁*(T - T₁) - first(absorbed(law.extra_flux, face, data, T))
end
@inline implicit_exchange(law::ConjugateHeat, side, face, data) =
    (slope=in_equation(law.own, exchange_slope(law, face, data)), response=temperature_slope(law.own, data, face.cell))
# ∂q₁/∂T₂ = h₁h₂/(h₁ + h₂ - dq), dq the slope of the heat absorbed between the two sides
@inline exchange_slope(law::PlainConjugateHeat, face, data) = conductance(law, face, data)
@inline function exchange_slope(law, face, data)
    h₁, h₂, T = cell_conductance(law.own, face, data), data.other.h[face.patch_index], data.other.T[face.patch_index]
    h₁*(h₂/(h₁ + h₂ - last(absorbed_by_both(law, face, data, T))))
end
@inline in_equation(own, q) = q # a heat flux as the equation of the side has it
@inline flux_scale(law::ConjugateHeat, side, face, data) = (H = conductance(law, face, data); H*oftype(H, law.dT_ref))
@inline conductance(law, face, data) = harmonic(cell_conductance(law.own, face, data), data.other.h[face.patch_index])
# of two conductances in series, the first infinite where a surface has a given temperature
@inline harmonic(a, b) = isinf(a) ? b : iszero(a + b) ? zero(a) : a*b/(a + b)

# NEW SECTION: the heat a component gives a surface, `on_patch(name)`: a number (W/m²), or `SVector(q, dq/dT, T)`, linear
# about the temperature T

_named(::Nothing) = nothing
_named(name::Symbol) = Val(name)
absorbed_fields(::Nothing; optional=false) = (;)
absorbed_fields(::Val{name}; optional=false) where name = (; extra=on_patch(name; optional))
# (q, dq/dT) at the surface temperature T
@inline absorbed(::Nothing, face, data, T) = (zero(T), zero(T))
@inline absorbed(::Val, face, data, T) = isnothing(data.extra) ? (zero(T), zero(T)) : heat_at(data.extra[face.patch_index], T)
@inline heat_at(q::Number, T) = (q, zero(q))
@inline heat_at((q, dq, T₀)::SVector{3}, T) = (q + dq*(T - T₀), dq)
# by the patches of both sides of an interface, the other known at its cell temperature T
@inline function absorbed_by_both(law, face, data, T)
    q, dq = absorbed(law.extra_flux, face, data, T)
    haskey(data.other, :q) ? (q + data.other.q[face.patch_index], dq + data.other.dq[face.patch_index]) : (q, dq)
end

# NEW SECTION: a side in a solid

struct ConductionSide{K}
    kappa::K # an Orthotropic tensor; `nothing` where the region holds the face conductivity
end
conducting_fields(::Nothing) = (;)
conducting_fields(::ConductionSide{Nothing}) = (T=:T, k=:kappaf)
conducting_fields(::ConductionSide) = (T=:T,)
@inline cell_conductance(s::ConductionSide, face, data) = normal_conductivity(s.kappa, face, data)/face.delta
@inline normal_conductivity(::Nothing, face, data) = (k = data.k[face.index]; max(k, floatmin(k))) # zero before the first update
@inline normal_conductivity(kappa, face, data) = (n = face.normal; n⋅(kappa(face.centre)*n))
@inline temperature_slope(::ConductionSide, data, cell) = one(data.T[cell])
# the flux q at the surface temperature T that falls by h per degree
@inline heat_exchange(s::ConductionSide, face, data, h, T, q) = Mixed(h, normal_conductivity(s.kappa, face, data), h*T + q)

# NEW SECTION: a side in a flow, on the energy variable e with c = ∂e/∂T

struct EnthalpySide{E,M}
    energy::E
    material::M
end
conducting_fields(::EnthalpySide) = (T=:T, e=:he, keff=:keff)
@inline specific_capacity(s::EnthalpySide, T) = oftype(T, value_at(capacity(s.energy, s.material), (T,), 1))
# keff is zero before the first viscosity
@inline cell_conductance(s::EnthalpySide, face, data) =
    (Γ = data.keff[face.index]; max(Γ, floatmin(Γ))*specific_capacity(s, data.T[face.cell])/face.delta)
@inline temperature_slope(s::EnthalpySide, data, cell) = inv(specific_capacity(s, data.T[cell]))
# T linear in e about the cell
@inline function heat_exchange(s::EnthalpySide, face, data, h, T, q)
    Tc, Γ = data.T[face.cell], data.keff[face.index]
    a = h/specific_capacity(s, Tc)
    iszero(Γ + a) && return Mixed(a, one(Γ), a) # nothing fixes the surface yet: that of the cell
    Mixed(a, max(Γ, floatmin(Γ)), h*(T - Tc) + q + a*data.e[face.cell])
end

bind_side(law::ConjugateHeat, side, model, patch) =
    ConjugateHeat(law.extra_flux, law.dT_ref, conducting_side(ModelFramework.params(model.energy), model, patch))
conducting_side(e::HeEnergy, model, patch) = EnthalpySide(e, ModelFramework.params(model.material))
conducting_side(::Union{MixtureEnthalpy,ConvectedHeat,TotalEnergy}, model, patch) = ConductionSide(nothing)
conducting_side(::Conduction, model, patch) = ConductionSide(_tensor(ModelFramework.params(model.material).kappa, patch))
conducting_side(e, model, patch) = throw(ArgumentError("ConjugateHeat() and ExternalWall() take a solid (Conduction()), a compressible " *
    "flow (SensibleEnthalpy, InternalEnergy, TotalEnergy) or an incompressible or two-phase flow (SensibleEnthalpy); this region has energy = $(nameof(typeof(e)))()"))
conducts(energy) = energy isa Union{HeEnergy,TotalEnergy,ConvectedHeat,MixtureEnthalpy,Conduction}
_tensor(kappa, patch) = nothing
_tensor(kappa::Orthotropic, ::Nothing) = kappa
# the tangential flux of a tensor inclined to the patch is not in the balance of the two cells
function _tensor(kappa::Orthotropic, patch)
    aligned(n, x) = (Kn = kappa(x)*n; norm(Kn - (n⋅Kn)*n) <= 1e-3*norm(Kn))
    all(aligned.(Array(patch.normals), Array(patch.centres))) || throw(ArgumentError("ConjugateHeat() and ExternalWall(): the axes of an " *
        "Orthotropic conductivity must be aligned with the normal of the patch"))
    kappa
end
@inline explicit_flux(::CrossDiffusion, t, ::InterfaceCondition{<:Any,<:ConjugateHeat}, r, face) = nothing
