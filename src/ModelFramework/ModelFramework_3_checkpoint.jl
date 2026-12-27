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
