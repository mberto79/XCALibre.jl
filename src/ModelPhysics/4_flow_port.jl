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
has the temperature `T` in place of `T0`, with an energy model, and its pressures are kinematic (`p0 = p + U²/2`, m²/s²). The inflow is subsonic: a total pressure and a mass flow are not given together.
"""
struct FlowPort{C,X,G,T} <: AbstractInterfaceLaw
    control::Val{C}
    axis::X
    origin::X
    gas::G # the EnergyOf of a compressible flow, set when the side binds
    area_of_patch::T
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
const LiquidPort = FlowPort{<:Any,<:Any,Nothing}
const GasPort = FlowPort{<:Any,<:Any,<:EnergyOf}

maps(::FlowPort) = (Averaged,)
coupled_fields(::FlowPort, model) = (:U, :p, _energy_name(ModelFramework.params(model.energy))..., _turbulence_names(model.turbulence)...)
_energy_name(::HeEnergy) = (:he,)
_energy_name(::ConvectedHeat) = (:T,)
_energy_name(e) = ()
_turbulence_names(::Nothing) = ()
_turbulence_names(t) = Tuple(n for (n, s) ∈ pairs(fields(ModelFramework.params(t))) if s.solved || n === :nut && !(s isa FieldSpec{<:ConstantScalar}))

function bind_side(law::FlowPort, side, model, patch)
    flow, e = ModelFramework.params(model.flow), ModelFramework.params(model.energy)
    flow isa Union{Incompressible,WeaklyCompressible,Compressible} && (e isa HeEnergy || flow isa Incompressible) ||
        throw(ArgumentError("FlowPort() joins an Incompressible(), WeaklyCompressible() or Compressible() flow (SensibleEnthalpy, " *
            "InternalEnergy) to a component; this region has flow = $(nameof(typeof(flow)))"))
    area = patch_area(patch)
    axis = isnothing(law.axis) ? nothing : normalize(_vector(law.axis, area))
    FlowPort(law.control, axis, _vector(law.origin, area), flow isa Incompressible ? nothing : EnergyOf(e, ModelFramework.params(model.material)), area)
end

patch_area(patch) = allreduce(getfield(patch, :mesh), +, sum(patch.areas; init=zero(eltype(patch.areas))))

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

sent(::FlowPort, ::Union{Side{K,:U},Side{K,:nut}}, here) where K = (;)
@maths sent((; self, here)::FlowPort, side::Side{K,name}) where {K,name} = NamedTuple{(name,)}((at(self, here, Val(name)),))
@maths sent((; pf, Uf)::LiquidPort, ::Side{K,:p}) where K = (p=pf, p0=first(isentropic(nothing, pf, nothing, _kinetic(Uf))))
@maths sent((; gas, pf, Uf, T)::GasPort, ::Side{K,:p}) where K = (p=pf, p0=first(isentropic(gas, pf, T, _kinetic(Uf))))
@maths function sent((; gas, Uf, self, here)::GasPort, side::Side{K,:he}) where K
    T = _surface_temperature(self, side, here)
    (; T, T0=adiabatic(gas, T, _kinetic(Uf)))
end

# into the region
@maths coupled_flux((; area)::FlowPort, side) = zero(area)
@maths coupled_flux((; mdotf, area)::FlowPort, ::Side{K,:p}) where K = -mdotf/area
@maths coupled_flux((; gas, mdotf, Uf, area, self, here)::FlowPort, side::Side{K,:he}) where K =
    -mdotf/area*(enthalpy(gas, _surface_temperature(self, side, here)) + _kinetic(Uf))
@maths _surface_temperature((; gas, he, T, face, self)::FlowPort, side::Side{K,:he}, here) where K =
    temperature(gas.energy, gas.material, face_value(boundary_law(self, side, here), he, face), T)
# the enthalpy from 0 K: the imbalance does not hang on Tref
@maths flux_scale((; area)::FlowPort, side) = zero(area)
@maths flux_scale((; gas, T, mdotf, area)::FlowPort, ::Side{K,:he}) where K = abs(mdotf)/area*specific_heat(gas, T)*T
# as the component has it: the mass flow it set, and at an outlet that with the total temperature it set
port_flux(::FlowPort, ::PortSide{K,:p}, given, taken) where K = something(get(given, :mdot, nothing), taken.mdot)
port_flux(law::FlowPort, ::PortSide{1,:he}, given, taken) = something(get(given, :mdot, nothing), taken.mdot)*enthalpy(law.gas, given.T0)

# NEW SECTION: the conditions of the patch

# the flow crosses the patch with the values of the cell
@inline Discretise.share(::FlowPort, side, r, face) = zero(face.delta)
Simulate.gives_value(::PressurePort, ::Union{Outflow{:p},Inflow{:p}}) = true

@maths boundary_law((; area)::FlowPort, ::Union{Outflow{:nut},Inflow{:nut}}) = Gradient(zero(area))
@maths boundary_law((; mdotf, other)::FlowPort, ::Outflow{name}) where name = inlet_outlet(mdotf, getproperty(other, name))
@maths boundary_law((; other)::FlowPort, ::Inflow{name}) where name = Value(getproperty(other, name))

@maths boundary_law((; other)::PressurePort, ::Outflow{:p}) = Value(other.p)
@maths boundary_law((; area)::MassFlowPort, ::Union{Outflow{:p},Inflow{:p}}) = Gradient(zero(area))
@maths boundary_law((; gas, other, Uf, normal)::PressurePort, ::Inflow{:p}) = Value(static_pressure(gas, other.p0, get(other, :T0, nothing), Uf, normal))

@maths boundary_law((; mdotf, normal)::PressurePort, ::Outflow{:U}) = inlet_outlet(mdotf, zero(normal))
@maths boundary_law((; other, area_of_patch, rhof)::MassFlowPort, ::Outflow{:U}) = Tangential(mean_speed(other.mdot, area_of_patch, rhof))
@maths boundary_law((; other, axis, origin, normal, centre)::PressurePort, ::Inflow{:U}) = Directed(direction(other, axis, origin, centre, normal))
@maths boundary_law((; other, area_of_patch, rhof, axis, origin, normal, centre)::MassFlowPort, ::Inflow{:U}) =
    Value(inflow_velocity(mean_speed(other.mdot, area_of_patch, rhof), direction(other, axis, origin, centre, normal), normal))
# of the flow that enters
@inline direction(other, ::Nothing, origin, x, n) = -n
@inline direction(other, axis, origin, x, n) = other.swirl*tangential(circumferential_direction(x - origin, axis), n) - n

@maths boundary_law((; gas, other, mdotf, area)::FlowPort, ::Outflow{:he}) = inlet_outlet(mdotf, static_energy(gas, other.T0, zero(area)))
@maths boundary_law((; gas, other, Uf)::FlowPort, ::Inflow{:he}) = Value(static_energy(gas, other.T0, subsonic(gas, other.T0, _kinetic(Uf))))
