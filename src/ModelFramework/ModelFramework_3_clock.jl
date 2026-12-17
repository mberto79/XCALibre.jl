export Clock, StepData

"""
    Clock(T=Float64; time=0, dt=0, step=0)

Host-side owner of the step data of a run: `time`, `dt` and `dt_prev`; `step`, the time step
or the outer iteration of a steady run (it continues after a restart); `taken`, the steps taken
in this run (0 before the first); `history`, the valid old levels the driver keeps (a new run
continues them); `pass`, the outer pass within the step, of `passes`.
"""
mutable struct Clock{T<:Real}
    time::T
    dt::T
    dt_prev::T
    step::Int
    taken::Int
    history::Int
    pass::Int
    passes::Int
end
Clock(::Type{T}=Float64; time=zero(T), dt=zero(T), step=0) where T<:Real =
    Clock{T}(T(time), T(dt), T(dt), step, 0, 0, 1, 1)

"""
    first_pass(clock), last_pass(clock)
    first_pass(solver), last_pass(solver)

Whether the current outer pass is the first or the last of the time step (both with one pass); a
bound algorithm reads its region's clock.
"""
first_pass(c::Clock) = c.pass == 1
last_pass(c::Clock) = c.pass == c.passes

"""
    StepData(clock::Clock)

The isbits copy of a `Clock` that kernels receive; `rdt` is `1/dt` (zero when `dt` is zero);
`history`, the valid old levels; `t_eval`, the time at which the time scheme solves (tⁿ⁺¹ for
every scheme of this release).
A new time or time step changes values only, so nothing recompiles.
"""
struct StepData{T<:Real}
    time::T
    dt::T
    rdt::T
    dt_prev::T
    step::Int
    taken::Int
    history::Int
    t_eval::T
end
StepData(c::Clock{T}) where T = StepData{T}(c.time, c.dt,
    iszero(c.dt) ? zero(T) : one(T)/c.dt, c.dt_prev, c.step, c.taken, c.history, c.time)

# NEW SECTION. State a component carries from one step to the next, besides its fields

"""
    checkpoint_state(x)

State of `x` that is not a field, as a `NamedTuple` of numbers and small arrays, put back by
`restore_state!(x, data)`; `nothing` (the default) when `x` has none. A snapshot and a checkpoint hold
it; field-sized state is registered as restart data of the region instead.
"""
checkpoint_state(x) = nothing

"""
    restore_state!(x, data)

Puts back the state `checkpoint_state(x)` returned. Required with `checkpoint_state`.
"""
restore_state!(x, ::Nothing) = nothing
restore_state!(x, data) = throw(ArgumentError(
    "$(nameof(typeof(x))) has state (`checkpoint_state`) but no `restore_state!` method to put it back"))

"""
    BinaryState(x)

Marks `x`, an entry of what `checkpoint_state` returns, as state a file checkpoint writes through
the binary hook rather than as TOML: a history, an AMG hierarchy, a matrix-sized array. `b[]` is `x`,
a copy that the component does not change afterwards (a snapshot does not copy it again).
A snapshot keeps it in memory; a checkpoint writes it with `write_binary(io, x)` and reads it back
with `read_binary(io, x)`, where `x` is the value of a newly bound component.
"""
struct BinaryState{T}
    value::T
end
Base.getindex(b::BinaryState) = b.value
Base.deepcopy_internal(b::BinaryState, ::IdDict) = b # checkpoint_state made it a copy

"""
    write_binary(io, x)

Writes `x`, state marked with `BinaryState`, to the checkpoint file `io`. The default uses the
`Serialization` standard library, whose files are read by the same Julia version.
"""
write_binary(io::IO, x) = serialize(io, x)

"""
    read_binary(io, like)

Reads the state `write_binary` wrote; `like` is the value of a newly bound component (its device).
"""
read_binary(io::IO, like) = deserialize(io)
