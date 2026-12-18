export Extrapolated


"""
    Extrapolated <: AbstractNeumann

This boundary condition extrapolates the face value using the interior cell value. Equivalent to setting a zero gradient boundary condition (semi-implicitly). It applies to both scalar and vector fields.

# Example
    Extrapolated(:outlet)
"""
struct Extrapolated{I,V,R<:UnitRange} <: AbstractNeumann
    ID::I 
    value::V
    IDs_range::R
end
Adapt.@adapt_structure Extrapolated

Extrapolated(name::Symbol) = Extrapolated(name , 0)

@inline boundary_law(bc::Extrapolated, face, data, step) = LaggedValue()
