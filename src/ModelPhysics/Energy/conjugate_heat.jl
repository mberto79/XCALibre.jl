export ConjugateHeat

"""
    ConjugateHeat(; dT_ref=1e-3)

Heat conducted across an `Interface`: the two sides take one face temperature and one heat flux, `q = H (T₂ - T₁)`,
from the temperatures of the two cells and the conductance `1/H = δ₁/k₁ + δ₂/k₂` between them, `k` with its turbulent
part in a flow. A region is a solid (`Conduction()`) or a flow: compressible (`SensibleEnthalpy`,
`InternalEnergy`) or two-phase (`SensibleEnthalpy`).
`dT_ref` (K) sets the flux `H dT_ref` below which the imbalance does not count: that of an isothermal start.
"""
struct ConjugateHeat{T,S} <: AbstractInterfaceLaw
    dT_ref::T
    own::S # how the region of a side conducts, set when the side binds
end
ConjugateHeat(; dT_ref=1e-3) = ConjugateHeat(dT_ref, nothing)
units(::Type{<:ConjugateHeat}) = (dT_ref=SI.temperature_difference,)

coupled_fields(::ConjugateHeat) = (:T,)
sends(::ConjugateHeat) = (:h, :T)
@inline sent(law::ConjugateHeat, side, face, data) = (h=cell_conductance(law.own, face, data), T=data.T[face.cell])
@inline boundary_laws(law::ConjugateHeat, side, face, data) =
    (i = face.patch_index; heat_exchange(law.own, face, data, data.other.h[i], data.other.T[i]))
@inline coupled_flux(law::ConjugateHeat, side, face, data) =
    conductance(law, face, data)*(data.other.T[face.patch_index] - data.T[face.cell])
@inline flux_scale(law::ConjugateHeat, side, face, data) = (H = conductance(law, face, data); H*oftype(H, law.dT_ref))
@inline conductance(law, face, data) = harmonic(cell_conductance(law.own, face, data), data.other.h[face.patch_index])
@inline harmonic(a, b) = iszero(a + b) ? zero(a) : a*b/(a + b)

# NEW SECTION: a side in a solid

struct ConductionSide{K}
    kappa::K # an Orthotropic tensor; `nothing` where the region holds the face conductivity
end
dependencies(law::ConjugateHeat{<:Any,ConductionSide{Nothing}}, side) = (T=:T, k=:kf)
dependencies(law::ConjugateHeat{<:Any,<:ConductionSide}, side) = (T=:T,)
@inline cell_conductance(s::ConductionSide, face, data) = normal_conductivity(s.kappa, face, data)/face.delta
@inline normal_conductivity(::Nothing, face, data) = (k = data.k[face.index]; max(k, floatmin(k))) # zero before the first update
@inline normal_conductivity(kappa, face, data) = (n = face.normal; n⋅(kappa(face.centre)*n))
@inline heat_exchange(s::ConductionSide, face, data, h, T) = Mixed(h, normal_conductivity(s.kappa, face, data), h*T)

# NEW SECTION: a side in a flow, on the energy variable e with c = ∂e/∂T

struct EnthalpySide{E,M}
    energy::E
    material::M
end
dependencies(law::ConjugateHeat{<:Any,<:EnthalpySide}, side) = (T=:T, e=:he, keff=:keff)
@inline specific_capacity(s::EnthalpySide, T) = oftype(T, value_at(capacity(s.energy, s.material), (T,), 1))
@inline cell_conductance(s::EnthalpySide, face, data) = data.keff[face.index]*specific_capacity(s, data.T[face.cell])/face.delta
# T linear in e about the cell
@inline function heat_exchange(s::EnthalpySide, face, data, h, T)
    Tc, Γ = data.T[face.cell], data.keff[face.index]
    a = h/specific_capacity(s, Tc)
    Mixed(a, max(Γ, floatmin(Γ)), h*(T - Tc) + a*data.e[face.cell]) # keff is zero before the first viscosity
end

bind_side(law::ConjugateHeat, side, model, patch) =
    ConjugateHeat(law.dT_ref, conducting_side(ModelFramework.params(model.energy), ModelFramework.params(model.material), patch))
conducting_side(e::HeEnergy, material, patch) = EnthalpySide(e, material)
conducting_side(::MixtureEnthalpy, material, patch) = ConductionSide(nothing)
conducting_side(::Conduction, material, patch) = ConductionSide(_tensor(material.kappa, patch))
conducting_side(e, material, patch) = throw(ArgumentError("ConjugateHeat() couples a solid (Conduction()), a compressible " *
    "flow (SensibleEnthalpy, InternalEnergy) or a two-phase flow (SensibleEnthalpy); this region has energy = $(nameof(typeof(e)))()"))
_tensor(kappa, patch) = nothing
# the tangential flux of a tensor inclined to the patch is not in the balance of the two cells
function _tensor(kappa::Orthotropic, patch)
    aligned(n, x) = (Kn = kappa(x)*n; norm(Kn - (n⋅Kn)*n) <= 1e-3*norm(Kn))
    all(aligned.(Array(patch.normals), Array(patch.centres))) || throw(ArgumentError("ConjugateHeat(): the axes of an " *
        "Orthotropic conductivity must be aligned with the normal of the interface patch"))
    kappa
end
@inline explicit_flux(::CrossDiffusion, t, ::InterfaceCondition{<:Any,<:ConjugateHeat}, r, face) = nothing
