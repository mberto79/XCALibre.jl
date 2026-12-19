export Conduction

"""
    Conduction()

Heat conduction in a solid, `ρ cₚ ∂T/∂t = ∇·(k∇T)`: owns `T` (solved by `HeatConduction()`) and its
face values `Tf`. Until 0.8.0 a case gives it as `Energy{Conduction}()`.
"""
struct Conduction <: AbstractEnergyModel end

Energy{Conduction}() = Energy{Conduction,Conduction}(Conduction())

fields(::Conduction) = (T=FieldSpec(ScalarField; units=SI.temperature, predicted=false), Tf=FieldSpec(FaceScalarField; units=SI.temperature, output=false, predicted=false))

slot(::Conduction) = AfterFlow()

# a NonUniform solid recomputes k and cₚ from T (moves to the material's property laws, stage 9)
derived!(m::Bound{<:Conduction}) = thermal_properties!(mesh(m.region), m.region.models.solid, m.T)
update!(m::Bound{<:Conduction}) = derived!(m)
