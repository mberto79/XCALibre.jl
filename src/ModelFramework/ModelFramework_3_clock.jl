export Clock, StepData

"""
    Clock(T=Float64; time=0, dt=0, step=0)

Host-side owner of the step data of a run: `time`, `dt` and `dt_prev`; `step`, the time step
or the outer iteration of a steady run (it continues after a restart); `taken`, the steps taken
in this run (0 before the first); `history`, the valid old levels the driver keeps (a new run
continues them); `pass`, the outer pass within the step, of `passes`; `land`, a time an adaptive step lands
on (the next write time, `Inf` for none), set by the driver before each step; `t_start` and `t_end`, the ends tⁿ and
tⁿ⁺¹ of the step while `time` is where the time scheme solves it; `interval`, the time from the solve before to this one
under a midpoint scheme.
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
    land::T
    t_start::T
    t_end::T
    interval::T
end
Clock(::Type{T}=Float64; time=zero(T), dt=zero(T), step=0) where T<:Real =
    Clock{T}(T(time), T(dt), T(dt), step, 0, 0, 1, 1, T(Inf), T(time), T(time), T(dt))

# the step `dt` from clock.time shortened to land on clock.land: the rest of the way when `dt` reaches it, half of
# it when two steps would (no sliver step); a per-cell array of steps is kept
function landed(dt::Real, c::Clock)
    r = c.land - c.time
    r > 0 || return dt
    r <= dt*(1 + sqrt(eps(typeof(dt)))) ? oftype(dt, r) : r < 2dt ? oftype(dt, r/2) : dt
end
landed(dt::AbstractArray, c::Clock) = dt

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
the binary hook rather than as TOML: an AMG hierarchy, a matrix-sized array. `b[]` is `x`,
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

"""
    History(x)

Marks `x`, state a component only appends to (a log, a force history), as an entry of what
`checkpoint_state` returns: a snapshot holds `x` itself and its lengths, not a copy; `h[]` is a copy of
the entries up to them, which a checkpoint writes through the binary hook. `restore_history!(x, data)`
puts it back.
"""
struct History{T,L}
    value::T
    lengths::L
end
History(x) = History(x, _lengths(x))
Base.getindex(h::History) = _head(h.value, h.lengths)
Base.deepcopy_internal(h::History, ::IdDict) = h

"""
    restore_history!(x, data)

Puts back the `History(x)` a snapshot holds (cuts `x` back to its lengths, dropping what was added
since), or the entries a checkpoint read (`x` takes them).
"""
function restore_history!(x, h::History)
    h.value === x || throw(ArgumentError("restore: the snapshot holds the history of another component"))
    _cut!(x, h.lengths)
end
restore_history!(x, data) = (_fill!(x, data); nothing)

# vectors, nested in tuples, dictionaries and structs, of which only the length changes
# the last entry tells a restore whether the vector was cut back and appended to since
_lengths(v::AbstractVector) = (length(v), isempty(v) ? nothing : deepcopy(last(v)))
_lengths(t::Union{Tuple,NamedTuple}) = map(_lengths, t)
_lengths(d::AbstractDict) = Dict(k => _lengths(v) for (k, v) ∈ d)
_lengths(x) = ntuple(i -> _lengths(getfield(x, i)), nfields(x))

_head(v::AbstractVector, (n, _)) = v[1:n]
_head(t::Union{Tuple,NamedTuple}, n) = map(_head, t, n)
_head(d::AbstractDict, n) = typeof(d)(k => _head(d[k], m) for (k, m) ∈ n)
_head(x, n) = nfields(x) == 0 ? x : typeof(x)((_head(getfield(x, i), n[i]) for i ∈ 1:nfields(x))...)

function _cut!(v::AbstractVector, (n, e))
    length(v) >= n && (n == 0 || isequal(v[n], e)) || throw(ArgumentError("restore: the history no longer " *
        "holds the snapshot's $n entries; it was cut back to an earlier snapshot since"))
    resize!(v, n)
    nothing
end
_cut!(t::Union{Tuple,NamedTuple}, n) = foreach(_cut!, t, n)
function _cut!(d::AbstractDict, n)
    filter!(p -> haskey(n, p.first), d)
    for (k, m) ∈ n
        haskey(d, k) || throw(ArgumentError("restore: the history lost its entry $k; it was cut back to an earlier snapshot since"))
        _cut!(d[k], m)
    end
end
_cut!(x, n) = foreach(i -> _cut!(getfield(x, i), n[i]), 1:nfields(x))

_fill!(v::AbstractVector, d) = copy!(v, d)
_fill!(t::Union{Tuple,NamedTuple}, d) = foreach(_fill!, t, d)
_fill!(d::AbstractDict, s) = merge!(empty!(d), s)
_fill!(x, d) = foreach(i -> _fill!(getfield(x, i), getfield(d, i)), 1:nfields(x))
