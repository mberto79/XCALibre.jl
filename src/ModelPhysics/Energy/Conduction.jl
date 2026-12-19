export Conduction

"""
    Conduction()

Heat conduction in a solid, `ρ cₚ ∂T/∂t = ∇·(k∇T)`: owns `T` (solved by `HeatConduction()`) and its
face values `Tf`.
"""
struct Conduction <: AbstractEnergyModel end

Energy{Conduction}() = Energy{Conduction,Conduction}(Conduction())

fields(::Conduction) = (T=FieldSpec(ScalarField; units=SI.temperature, predicted=false), Tf=FieldSpec(FaceScalarField; units=SI.temperature, output=false, predicted=false))

slot(::Conduction) = AfterFlow()

update!(::Bound{<:Conduction}) = nothing
