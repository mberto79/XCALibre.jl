# NEW SECTION: the conditions of the temperature on the variable an energy model solves

"""
    energy_condition(bc, energy)

The condition of the variable of an energy model that the condition `bc` of the temperature is; `energy`, an
[`EnergyOf`](@ref), gives the energy of a temperature. A condition without a temperature of its own (no gradient, a heat flux, a
wall that exchanges heat) is the same for both.
"""
energy_condition(bc, energy) = bc
energy_condition(bc::Union{Dirichlet,DirichletFunction,InletOutlet}, energy) = @set bc.value = energy_value(energy, bc.value)
energy_condition(bc::Neumann, energy) = iszero(bc.value) ? bc : @set bc.value = _capacity(bc, energy)*bc.value
energy_condition(bc::NeumannFunction, energy) = (c = _capacity(bc, energy); @set bc.value = EnergyOfFunction(g -> oftype(g, c)*g, bc.value))
# with e = c T + e₀, a T + b ∂T/∂n = v is a/c e + b/c ∂e/∂n = v + a/c e₀
function energy_condition(bc::Robin, energy)
    (; a, b, value) = bc.value
    c = _capacity(bc, energy)
    @set bc.value = RobinValue(a/c, b/c, value + a/c*energy(zero(c)))
end
energy_condition(bc::AbstractDirichlet, energy) = throw(ArgumentError(
    "$(nameof(typeof(bc))) on $(repr(bc.patch)) is no condition of a temperature: give Dirichlet, DirichletFunction or InletOutlet"))

_capacity(bc, energy) = _same_everywhere(capacity(energy.energy, energy.material), bc)
_same_everywhere(c::Real, bc) = c
_same_everywhere(c, bc) = throw(ArgumentError("the gradient on $(repr(bc.patch)) needs a constant heat capacity: give FixedHeatFlux($(repr(bc.patch)), q)"))

energy_value(energy, T::Real) = energy(float(T))
energy_value(energy, f) = EnergyOfFunction(energy, f)
# the energy of a temperature given as a function
struct EnergyOfFunction{E,F} <: XCALibreUserFunctor
    energy::E
    temperature::F
end
@inline (f::EnergyOfFunction)(args...) = f.energy(f.temperature(args...))
