export Conduction

"""
    Conduction()

Heat conduction in a solid, `ρ cₚ ∂T/∂t = ∇·(k∇T)`: owns `T`, solved by `HeatConduction()`.
"""
struct Conduction <: AbstractEnergyModel end

fields(::Conduction) = (T=FieldSpec(ScalarField; units=SI.temperature, predicted=false),)

slot(::Conduction) = AfterFlow()

update!(::Bound{<:Conduction}) = nothing
