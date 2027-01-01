export TotalPressure, TotalTemperature, FlowDirection, MassFlowInlet

# NEW SECTION: what a flow of given total state or mass flow brings through a face

# the static pressure where a flow of total state (p0, T0) enters with the velocity U; one that leaves meets p0
@inline static_pressure(gas, p0, T0, U, n) = first(isentropic(gas, p0, T0, U⋅n < 0 ? -subsonic(gas, T0, _kinetic(U)) : zero(p0)))
# the variable of the energy model where a gas of total temperature T0 moves with the kinetic energy K
@inline static_energy(gas, T0, K) = gas(adiabatic(gas, T0, -K))
# the mean speed of the mass flow ṁ through an area
@inline mean_speed(ṁ, area, ρ) = ṁ/(area*ρ)
# the velocity along d, whose component into the region is u
@inline inflow_velocity(u, d, n) = -u/(d⋅n)*d

# NEW SECTION: the conditions of an inlet

"""
    TotalPressure(patch, p0)

A condition of `p` where the flow comes from a reservoir at the total pressure `p0`, a number or a function
`(x, t, i) -> p0`: the static pressure is `p0` less the dynamic pressure of the flow that enters, `p0 - U²/2` (kinematic) in an
`Incompressible()` flow and along an isentrope in a gas. Give `FlowDirection` for `U`, whose magnitude follows from the flow inside,
and `TotalTemperature` or `Dirichlet` for `T` in a gas. The inflow is subsonic.

# Example
    p = [TotalPressure(:inlet, 2e5), ...], U = [FlowDirection(:inlet), ...], T = [TotalTemperature(:inlet, 400.0), ...]
"""
struct TotalPressure{P,V,G,T} <: AbstractBoundary
    patch::P
    value::V
    gas::G         # the EnergyOf of a gas and the condition of its temperature on the patch, set when the condition binds
    temperature::T
end
TotalPressure(patch, p0) = TotalPressure(patch, p0, nothing, nothing)
units(::Type{<:TotalPressure}) = (value=SI.of_field,)
specialise(bc::TotalPressure, E) = TotalPressure(bc.patch, convert_value(E, bc.value), bc.gas, isnothing(bc.temperature) ? nothing : specialise(bc.temperature, E))

@maths boundary_law((; Uf, value, gas, temperature, normal, here)::TotalPressure) =
    Value(static_pressure(gas, value, total_temperature(temperature, gas, Uf, here), Uf, normal))

"""
    TotalTemperature(patch, T0)

A condition of `T` where a gas enters with the total temperature `T0`, a number or a function `(x, t, i) -> T0`: the static
temperature is `T0` less that of its kinetic energy.
"""
struct TotalTemperature{P,V,G} <: AbstractBoundary
    patch::P
    value::V
    gas::G # the EnergyOf of the flow, set when the condition binds
end
TotalTemperature(patch, T0) = TotalTemperature(patch, T0, nothing)
units(::Type{<:TotalTemperature}) = (value=SI.of_field,)

@maths boundary_law((; Uf, value, gas)::TotalTemperature) = Value(static_energy(gas, value, subsonic(gas, value, _kinetic(Uf))))

@inline total_temperature(::Nothing, gas, U, here) = nothing # a fluid of constant density
@inline total_temperature(bc::TotalTemperature, gas, U, here) = at_face(bc.value, here)
@inline total_temperature(bc::Union{Dirichlet,DirichletFunction}, gas, U, here) = adiabatic(gas, at_face(bc.value, here), _kinetic(U))

"""
    FlowDirection(patch, direction=nothing)

A condition of `U` on a patch whose pressure drives the flow (`TotalPressure`): the velocity is along `direction`, a vector or a
function `(x, t, i) -> SVector`, by default normal to the patch, and its normal component is that of the flow inside.
"""
struct FlowDirection{P,V} <: AbstractBoundary
    patch::P
    value::V
end
FlowDirection(patch) = FlowDirection(patch, nothing)
units(::Type{<:FlowDirection}) = (value=SI.dimensionless,)
@maths boundary_law((; value, normal)::FlowDirection) = Directed(something(value, -normal))
fixes_value(::FlowDirection) = false
gives_value(::TotalPressure) = true

"""
    MassFlowInlet(patch, mdot; direction=nothing)

A condition of `U` where the mass flow `mdot` (kg/s, a number or a function of time) enters, uniform over the patch, along
`direction` (a vector or a function `(x, t, i) -> SVector`; default normal to the patch). The density is that of the patch, so the velocity
follows the pressure and temperature of a gas, and the area that of the mesh when the case is made; the volume flow of an incompressible flow is `mdot` over the density of its material.

# Example
    U = [MassFlowInlet(:inlet, 0.2), ...], p = [Zerogradient(:inlet), ...]
"""
struct MassFlowInlet{P,V,D,A} <: AbstractBoundary
    patch::P
    mdot::V
    direction::D
    area_of_patch::A # set when the condition binds
end
MassFlowInlet(patch, mdot; direction=nothing) = MassFlowInlet(patch, mdot, direction, nothing)
units(::Type{<:MassFlowInlet}) = (mdot=SI.mass_flux, direction=SI.dimensionless)
specialise(bc::MassFlowInlet, E) = MassFlowInlet(bc.patch, convert_value(eltype(E), bc.mdot), convert_value(E, bc.direction), bc.area_of_patch)

@maths boundary_law((; rhof, area_of_patch, direction, normal, time, self)::MassFlowInlet) =
    Value(inflow_velocity(mean_speed(at_time(self.mdot, time), area_of_patch, rhof), something(direction, -normal), normal))
@inline at_time(ṁ::Number, time) = ṁ
@inline at_time(ṁ, time) = ṁ(time)
