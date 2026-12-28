export FieldAverage, AbstractAccumulator, add_sample!

# NEW SECTION. Accumulators: running means of the samples taken in their window, weighted by time

"""
    AbstractAccumulator

Supertype of the monitors that average samples (`FieldAverage`, `FieldRMS`, `ReynoldsStress`), each weighted by its time step. One of your own names
what it samples as `field` (a name or a formula of names), declares its means in `fields`, and moves them by the weight `α` of a sample, `source`:

```julia
struct Flatness <: AbstractAccumulator
    field::Symbol
end
fields(::Flatness) = (m4=FieldSpec(ScalarField), m2=FieldSpec(ScalarField)) # of a fluctuation with no mean
add_sample!((; m4, m2, source)::Bound{Flatness}, α) = (@. m4 += α*(source^4 - m4); @. m2 += α*(source^2 - m2))
```

The window, the time weights and the checkpoint are the framework's.
"""
abstract type AbstractAccumulator <: AbstractMonitor end
function add_sample! end
# the names of the means in `add_sample!`, where the fields are named by the user
roles(m::AbstractAccumulator) = keys(fields(m))

accumulates(::Type{<:AbstractAccumulator}) = true

# the field or formula a monitor names, its values in the cells
dependencies(m::AbstractAccumulator) = (source=m.field,)
_vector(m, φ) = value_like(φ) isa StaticVector ? φ : throw(ArgumentError("$(nameof(typeof(m))) reads a vector field; $(m.field) is a scalar"))
# a new simulation starts a new average; its arrays are carried from step to step
setup(m::AbstractAccumulator, state) = (; NamedTuple{roles(m)}(values(state[keys(fields(m))]))..., weight=NamedValue(0.0))

# each sample weighs the step it closes (one per iteration of a steady run); W accumulates on the host in Float64
function update!(m::Bound{<:AbstractAccumulator})
    w = Float64(m.region.clock.dt)
    w > 0 || return nothing # a clock without a step (dt 0) would divide 0 by 0
    W = set!(m.weight, m.weight[] + w)[]
    refresh!(m.source)
    add_sample!(m, float_type(mesh(m.region))(w/W))
    nothing
end

# the field a monitor writes: its name, or the field's name and the suffix of its kind
_default_name(name, field, suffix) = String(name)
_default_name(::Nothing, field::Symbol, suffix) = string(field, suffix)
_default_name(::Nothing, formula, suffix) = throw(ArgumentError("give the `name` of the field a monitor makes of a formula"))
# the field a monitor reads: a name, or a formula of names
_by_name(M, field::Union{Symbol,Pointwise}) = field
_by_name(M, field) = throw(Removed08("$M(field object)", "give the field by name, `$M(:U)`"))

# NEW SECTION. Field average

struct FieldAverage{F} <: AbstractAccumulator
    field::F
    name::String
end

"""
    FieldAverage(field; name="<field>_mean", start=nothing, stop=nothing, every=Iterations(1))

Time average of the field `field`, by name (`:U`), or of a formula of names (`@field(:U ⋅ grad(:T))`, which needs a `name`), each time step weighted by its length (each iteration by one in
steady runs), over the window `start` to `stop` (`AtIteration(n)`, `AtTime(t)` or `nothing`). It is written with
the results as the field `name`; `every` sets when it is updated outside the results, and has no effect on
the average, which takes every step of its window. Given to `Simulation(model, config; monitors=...)`.
"""
FieldAverage(field::Union{Symbol,AbstractField}; name=nothing, schedule...) =
    Recorded(FieldAverage(_by_name(:FieldAverage, field), _default_name(name, field, "_mean")); schedule...)

fields(m::FieldAverage) = NamedTuple{(Symbol(m.name),)}((FieldSpec(Like{:source}),))
roles(::FieldAverage) = (:mean,)
add_sample!((; mean, source)::Bound{<:FieldAverage}, α) = @. mean += α*(source - mean)
