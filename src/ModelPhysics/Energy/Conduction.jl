export Conduction

"""
    Conduction()

Heat conduction in a solid, `ρ cₚ ∂T/∂t = ∇·(k∇T)`: owns `T` (solved by `HeatConduction()`) and its
face values `Tf`. Until 0.8.0 a case gives it as `Energy{Conduction}()`.
"""
struct Conduction <: AbstractEnergyModel end

Energy{Conduction}() = Energy{Conduction,Conduction}(Conduction())

fields(::Conduction) = (T=FieldSpec(ScalarField; predicted=false), Tf=FieldSpec(FaceScalarField; output=false, predicted=false))

slot(::Conduction) = AfterFlow()

# a NonUniform solid recomputes k and cₚ from T (moves to the material's property laws, stage 9)
derived!(m::Bound{<:Conduction}) = thermal_properties!(m.region.models.solid, m.T, m.region.numerics)
update!(m::Bound{<:Conduction}) = derived!(m)
