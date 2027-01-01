export FlowPort

"""
    FlowPort(; control=:pressure, axis=nothing, origin=(0, 0, 0))

The flow through a patch joined to the port of a component, with `map=Averaged()`: it gives every condition the patch needs
(pressure, velocity, energy, the solved turbulence fields and `nut`), so the case has none for them there. The order of the
`Interface` is that of the flow:

- `Interface(:fluid => :intake, :core => :inlet; law=FlowPort(), ...)`: the flow leaves the region. The component sets the
  static pressure `p`, or with `control=:mass_flow` the mass flow `mdot`, uniform over the patch. Where the flow turns back it
  enters at rest, with the total temperature and turbulence the component sets, or else those of the patch.
- `Interface(:core => :outlet, :fluid => :nozzle; law=FlowPort(), ...)`: the flow enters the region. The component sets the
  total pressure `p0`, or with `control=:mass_flow` the mass flow `mdot`; the total temperature `T0`; `k`, `omega` and what
  else the turbulence model solves; and with the rotation `axis` through `origin`, `swirl`, the circumferential velocity over
  the normal one (`0` until set), so that the flow enters normal to the patch but for its swirl.

The port reads the averages `p`, `p0`, `T`, `T0` and those of the turbulence fields, and the flows `mdot` (kg/s) and `H`, of
total enthalpy (W, from the `Tref` of the energy model), positive from the first side to the second. An `Incompressible()` flow
has no temperature, its pressures are kinematic (`p0 = p + U²/2`, m²/s²) and `mdot` is the volume flow (m³/s). The inflow
is subsonic: a total pressure and a mass flow are not given together.
"""
struct FlowPort{C,X,G,T} <: AbstractInterfaceLaw
    control::Val{C}
    axis::X
    origin::X
    gas::G # the EnergyOf of a compressible flow, set when the side binds
    area::T # of the patch
end
function FlowPort(; control=:pressure, axis=nothing, origin=(0, 0, 0))
    control ∈ (:pressure, :mass_flow) || throw(ArgumentError("FlowPort: `control` is :pressure or :mass_flow, got $(repr(control))"))
    FlowPort(Val(control), _vector(axis, 0.0), isnothing(axis) ? nothing : _vector(origin, 0.0), nothing, 0.0)
end
_vector(::Nothing, area) = nothing
_vector(x, area) = SVector{3,typeof(area)}(x)
units(::Type{<:FlowPort}) = (axis=SI.dimensionless, origin=SI.distance)
const PressurePort = FlowPort{:pressure}
const MassFlowPort = FlowPort{:mass_flow}

maps(::FlowPort) = (Averaged,)
coupled_fields(::FlowPort, model) = (:U, :p, _energy_name(ModelFramework.params(model.energy))..., _turbulence_names(model.turbulence)...)
_energy_name(::HeEnergy) = (:he,)
_energy_name(e) = ()
_turbulence_names(::Nothing) = ()
_turbulence_names(t) = Tuple(n for (n, s) ∈ pairs(fields(ModelFramework.params(t))) if s.solved || n === :nut && !(s isa FieldSpec{<:ConstantScalar}))

function bind_side(law::FlowPort, side, model, patch)
    flow, e = ModelFramework.params(model.flow), ModelFramework.params(model.energy)
    flow isa Union{Incompressible,WeaklyCompressible,Compressible} && (e isa HeEnergy || flow isa Incompressible) ||
        throw(ArgumentError("FlowPort() joins an Incompressible(), WeaklyCompressible() or Compressible() flow (SensibleEnthalpy, " *
            "InternalEnergy) to a component; this region has flow = $(nameof(typeof(flow)))"))
    area = allreduce(getfield(patch, :mesh), +, sum(patch.areas; init=zero(eltype(patch.areas))))
    axis = isnothing(law.axis) ? nothing : normalize(_vector(law.axis, area))
    FlowPort(law.control, axis, _vector(law.origin, area), flow isa Incompressible ? nothing : EnergyOf(e, ModelFramework.params(model.material)), area)
end

# NEW SECTION: what crosses the port

const Outflow = Side{1} # the patch is the first side: the flow leaves its region
const Inflow = Side{2}

# what the component sets, by the condition that reads it
sends(law::FlowPort, ::PortSide{K,:nut}) where K = ()
sends(law::FlowPort, ::PortSide{K,name}) where {K,name} = (name,)
sends(law::PressurePort, ::PortSide{2,:p}) = (:p,)
sends(law::MassFlowPort, ::PortSide{K,:p}) where K = ()
sends(law::PressurePort, ::PortSide{2,:U}) = ()
sends(law::MassFlowPort, ::PortSide{2,:U}) = (:mdot,)
sends(law::FlowPort, ::PortSide{K,:he}) where K = (:T0,)
sends(law::PressurePort, ::PortSide{1,:p}) = isnothing(law.gas) ? (:p0,) : (:p0, :T0)
sends(law::PressurePort, ::PortSide{1,:U}) = _swirl(law)
sends(law::MassFlowPort, ::PortSide{1,:U}) = (:mdot, _swirl(law)...)
_swirl(law) = isnothing(law.axis) ? () : (:swirl,)
needs(law::FlowPort, side::PortSide{1}) = filter(!=(:swirl), sends(law, side))
needs(law::FlowPort, side::PortSide{2}) = sends(law, side) ∩ (:p, :mdot)
starts_from(::FlowPort, name) = get((p0=:p, T0=:T), name, name)

# what the patch gives the port
sends(::FlowPort, ::Side{K,:U}) where K = ()
sends(::FlowPort, ::Side{K,:nut}) where K = ()
sends(::FlowPort, ::Side{K,:p}) where K = (:p, :p0)
sends(::FlowPort, ::Side{K,:he}) where K = (:T, :T0)
sends(::FlowPort, ::Side{K,name}) where {K,name} = (name,)
flux_name(::FlowPort, side) = nothing
flux_name(::FlowPort, ::Side{K,:p}) where K = :mdot
flux_name(::FlowPort, ::Side{K,:he}) where K = :H

dependencies(law::FlowPort, ::Side{K,:U}) where K = (mdotf=:mdotf, _gas(law, (rhof=:rhof,))...)
dependencies(law::FlowPort, ::Side{K,:p}) where K = (Uf=:Uf, pf=:pf, mdotf=:mdotf, _gas(law, (T=:T, rhof=:rhof))...)
dependencies(::FlowPort, ::Side{K,:he}) where K = (Uf=:Uf, T=:T, he=:he, mdotf=:mdotf)
dependencies(::FlowPort, ::Side{K,:nut}) where K = ()
dependencies(::FlowPort, ::Side{K,name}) where {K,name} = (φ=name, mdotf=:mdotf)
_gas(law, names) = isnothing(law.gas) ? (;) : names

@inline sent(law::FlowPort, ::Side{K,name}, face, data) where {K,name} = NamedTuple{(name,)}((data.φ[face.cell],))
@inline sent(::FlowPort, ::Side{K,:U}, face, data) where K = (;)
@inline sent(::FlowPort, ::Side{K,:nut}, face, data) where K = (;)
@inline function sent(law::FlowPort, ::Side{K,:p}, face, data) where K
    p = data.pf[face.index]
    (; p, p0=first(isentropic(law.gas, p, _temperature(law.gas, data, face), _kinetic(data.Uf[face.index]))))
end
@inline function sent(law::FlowPort, side::Side{K,:he}, face, data) where K
    T = _surface_temperature(law, side, face, data)
    (; T, T0=adiabatic(law.gas, T, _kinetic(data.Uf[face.index])))
end

# into the region
@inline coupled_flux(::FlowPort, side, face, data) = zero(face.area)
@inline coupled_flux(::FlowPort, ::Side{K,:p}, face, data) where K = -data.mdotf[face.index]/face.area
@inline function coupled_flux(law::FlowPort, side::Side{K,:he}, face, data) where K
    h = enthalpy(law.gas, _surface_temperature(law, side, face, data))
    -data.mdotf[face.index]/face.area*(h + _kinetic(data.Uf[face.index]))
end
@inline _surface_temperature(law, side, face, data) = temperature(law.gas.energy, law.gas.material,
    face_value(boundary_laws(law, side, face, data), data.he[face.cell], face), data.T[face.cell])
# the enthalpy from 0 K: the imbalance does not hang on Tref
@inline flux_scale(law::FlowPort, ::Side{K,:he}, face, data) where K =
    (T = data.T[face.cell]; abs(data.mdotf[face.index])/face.area*specific_heat(law.gas, T)*T)
# as the component has it: the mass flow it set, and at an outlet that with the total temperature it set
port_flux(::FlowPort, ::PortSide{K,:p}, given, taken) where K = something(get(given, :mdot, nothing), taken.mdot)
port_flux(law::FlowPort, ::PortSide{1,:he}, given, taken) = something(get(given, :mdot, nothing), taken.mdot)*enthalpy(law.gas, given.T0)

# NEW SECTION: the conditions of the patch

@inline boundary_laws(::FlowPort, ::Union{Outflow{:nut},Inflow{:nut}}, face, data) = Gradient(zero(face.area))
@inline boundary_laws(::FlowPort, ::Outflow{name}, face, data) where name =
    inlet_outlet(data.mdotf[face.index], getproperty(data.other, name)[face.patch_index])
@inline boundary_laws(::FlowPort, ::Inflow{name}, face, data) where name = Value(getproperty(data.other, name)[face.patch_index])

@inline boundary_laws(::PressurePort, ::Outflow{:p}, face, data) = Value(data.other.p[face.patch_index])
@inline boundary_laws(::MassFlowPort, ::Outflow{:p}, face, data) = Gradient(zero(face.area))
@inline boundary_laws(::MassFlowPort, ::Inflow{:p}, face, data) = Gradient(zero(face.area))
# the total pressure less what the flow that enters carries as kinetic energy
@inline function boundary_laws(law::PressurePort, ::Inflow{:p}, face, data)
    p0, T0, U = data.other.p0[face.patch_index], _total_temperature(law.gas, data, face), data.Uf[face.index]
    Value(first(isentropic(law.gas, p0, T0, U⋅face.normal < 0 ? -subsonic(law.gas, T0, _kinetic(U)) : zero(p0))))
end

@inline boundary_laws(::PressurePort, ::Outflow{:U}, face, data) = inlet_outlet(data.mdotf[face.index], zero(face.normal))
@inline boundary_laws(law::MassFlowPort, ::Outflow{:U}, face, data) = Tangential(mean_velocity(law, face, data))
@inline boundary_laws(law::PressurePort, ::Inflow{:U}, face, data) = Directed(direction(law, face, data))
@inline function boundary_laws(law::MassFlowPort, ::Inflow{:U}, face, data)
    d = direction(law, face, data)
    Value(mean_velocity(law, face, data)*d)
end
# normal to the patch, that of the mass flow the component set
@inline mean_velocity(law, face, data) = data.other.mdot[face.patch_index]/(law.area*_density(law.gas, data, face))
# of the flow that enters
@inline direction(::FlowPort{<:Any,Nothing}, face, data) = -face.normal
@inline function direction(law::FlowPort, face, data)
    θ = circumferential_direction(face.centre - law.origin, law.axis)
    data.other.swirl[face.patch_index]*tangential(θ, face.normal) - face.normal
end

@inline boundary_laws(law::FlowPort, ::Outflow{:he}, face, data) =
    inlet_outlet(data.mdotf[face.index], _energy_at(law.gas, data.other.T0[face.patch_index], zero(face.area)))
@inline boundary_laws(law::FlowPort, ::Inflow{:he}, face, data) =
    (T0 = data.other.T0[face.patch_index]; Value(_energy_at(law.gas, T0, subsonic(law.gas, T0, _kinetic(data.Uf[face.index])))))
# the energy variable of a gas of total temperature T0 that moves with the kinetic energy K
@inline _energy_at(gas, T0, K) = gas(adiabatic(gas, T0, -K))

# the gas of the law; `nothing` for a fluid of constant density
@inline _temperature(::Nothing, data, face) = nothing
@inline _temperature(gas, data, face) = data.T[face.cell]
@inline _total_temperature(::Nothing, data, face) = nothing
@inline _total_temperature(gas, data, face) = data.other.T0[face.patch_index]
@inline _density(::Nothing, data, face) = one(face.area)
@inline _density(gas, data, face) = data.rhof[face.index]
