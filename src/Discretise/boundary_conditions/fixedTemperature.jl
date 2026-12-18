export FixedTemperature
export Enthalpy
export IEnergy

"""
    FixedTemperature(name::Symbol, model::Enthalpy; T::Number)

Fixed temperature boundary condition model, which allows the user to specify wall
temperature that can be translated to the energy specific model, such as sensible enthalpy.

# Inputs
- `name`: Name of the boundary given as a symbol (e.g. :inlet). Internally it gets replaced with the boundary index ID
- `T`: keyword argument use to define the boundary temperature 
- `model`: defines the underlying `Energy` model to be used (currently only `Enthalpy` is available)

# Example
    FixedTemperature(:inlet, T=300.0, Enthalpy(cp=cp, Tref=288.15))
"""
struct FixedTemperature{I,V,R<:UnitRange} <: AbstractDirichlet
    ID::I 
    value::V
    IDs_range::R 
end
Adapt.@adapt_structure FixedTemperature

@kwdef struct FixedTemperatureValue{F,M}
    T::F
    energy_model::M 
end
Adapt.@adapt_structure FixedTemperatureValue

# Temperature models
@kwdef struct Enthalpy{C,F}
    cp::C
    Tref::F
end

"""
    IEnergy{C,F}

BC converter for internal energy formulation: `e = cv*(T - Tref)` where `cv` is
the specific heat at constant volume.

# Fields
- `cv`: Specific heat at constant volume.
- `Tref`: Reference temperature.

# Example
    FixedTemperature(:inlet, T=300.0, IEnergy(cv=718.0, Tref=288.15))
"""
@kwdef struct IEnergy{C,F}
    cv::C
    Tref::F
end

# API-Level constructors for FixedTemperature
FixedTemperature(name, model::Enthalpy; T) = begin
    FixedTemperature(name, FixedTemperatureValue(T=T, energy_model=model))
end

FixedTemperature(name, model::IEnergy; T) = begin
    FixedTemperature(name, FixedTemperatureValue(T=T, energy_model=model))
end

# Conversion temperature to sensible enthalpy
@inline (model::Enthalpy)(T) = begin
    cp = model.cp
    Tref = model.Tref
    h = cp*(T - Tref)
    return h
end

# Conversion temperature to internal energy
@inline (model::IEnergy)(T) = begin
    cv = model.cv
    Tref = model.Tref
    e = cv*(T - Tref)
    return e
end

adapt_value(value::FixedTemperatureValue, mesh) = begin
    F = value_type(mesh)
    FixedTemperatureValue(F(value.T), value.energy_model)
end

# DEFINITION OF BOUNDARY CONDITIONS FOR AVAILABLE SCHEMES

@inline boundary_law(bc::FixedTemperature, face, data, step) = Value(bc.value.energy_model(bc.value.T))
