# NEW SECTION: what is made from fields, and made again when they change

const RECORDING = ScopedValue(false) # the first reading of a function: it binds what the function names, and computes nothing
const CHECKING = Ref(false)          # makes every value again where it is read as current, and compares the numbers

# makes the values of `result` by `make()`; `inputs`: the tracks of all it reads
mutable struct Maker
    const make::Any
    const result::Any
    const region::Region
    const inputs::Vector{Track}
    const across::Any # what it reads in the two cells of a face, whose ghost cells it needs
    const timed::Bool # reads the time
    const checked::Bool
    seen::Tuple{Int,Int,Float64}
end
_state(m::Maker) = (sum(t -> t.writes, m.inputs; init=0), (m.timed ? (Int(m.region.clock.step), Float64(m.region.clock.time)) : (0, 0.0))...)
Calculate.is_current(m::Maker) = (_inputs_current!(m); m.seen == _state(m))
stamp!(m::Maker) = (m.seen = _state(m); nothing)
forget!(m::Maker) = (m.seen = (-1, 0, NaN); nothing)

current!(::Nothing) = nothing
function current!(m::Maker)
    RECORDING[] && return nothing
    _inputs_current!(m)
    if m.seen != _state(m)
        _make!(m)
    elseif CHECKING[] && m.checked
        kept = map(Array, arrays(m.result))
        _make!(m)
        all(map(isequal, kept, map(Array, arrays(m.result)))) || error("$(label(m.region, m.result)), made from " *
            "$(made_from(m)), was read stale: one of them changed without a counted write (`wrote!`)")
    end
    nothing
end
_inputs_current!(m) = foreach(t -> isnothing(t.maker) || t.maker === m || current!(t.maker), m.inputs)
# the gradients among them that are to be made, in one loop over the faces and one over the cells; then the others
function current!(tracks::Vector{Track})
    RECORDING[] || CHECKING[] || _gradients_together!(Maker[t.maker for t ∈ tracks if !isnothing(t.maker) && in_one_loop(t.maker.make)])
    foreach(t -> current!(t.maker), tracks)
end
function _gradients_together!(ms)
    length(ms) > 1 || return
    foreach(_inputs_current!, ms)
    filter!(m -> m.seen != _state(m), ms)
    unique!(m -> objectid(m.make.buffer), ms)
    length(ms) > 1 || return
    foreach(m -> read_ghosts!(mesh(m.region), m.across), ms)
    grad!(Tuple(m.make for m ∈ ms))
end
function _make!(m)
    read_ghosts!(mesh(m.region), m.across)
    writes = track(m.result).writes
    m.make()
    track(m.result).writes == writes && wrote!(m.result; ghosts=_at_the_faces(m.result)) # of owned cells alone
    stamp!(m)
end

"""
    made_by!(make, region, result, reads...; across=true, checked=true)

Declares that `make()` gives the values of the field `result` from `reads`, anything that holds fields. The framework calls it where `result` is
read after one of them changed, and never otherwise; `across=false`: it reads each cell alone, and gives ghost cells what theirs have; `checked=false`: it also reads what it keeps from an
earlier moment on purpose, which the check mode leaves. Returns `result`.
"""
function made_by!(@nospecialize(make), region::Region, @nospecialize(result), @nospecialize(reads...); across=true, checked=true)
    t = track(result)
    isnothing(t.maker) || return result
    (; tracks, timed) = visit(Reads(region), reads)
    m = Maker(make, result, region, filter!(k -> k !== t, tracks), across ? reads : nothing, timed[], checked, (-1, 0, NaN))
    t.maker = m
    push!(region.refresh, () -> forget!(m)) # the geometry changed
    result
end
made_from(m::Maker) = join(("`$n`" for (n, φ) ∈ pairs(m.region.fields) if φ isa AbstractField && any(t -> t === track(φ), m.inputs)), ", ", " and ")
function label(region, φ)
    n = Simulate.registered_name(region, φ)
    isnothing(n) ? "a $(nameof(typeof(φ))) without a name" : "`$n`"
end

# the tracks of all that something reads, down to the fields, and whether it reads the time
struct Reads
    region::Region
    tracks::Vector{Track}
    timed::Base.RefValue{Bool}
end
Reads(r::Region) = Reads(r, Track[], Ref(false))
_read!(v::Reads, t::Track) = (any(k -> k === t, v.tracks) || push!(v.tracks, t); nothing)
reads(r::Region, x) = visit(Reads(r), x)

# reads are found once: this is not compiled for each kind of formula
visit(v, @nospecialize(x)) = (_visit(v, x); v)
_visit(v, ::Union{Number,Symbol,AbstractArray,AbstractMesh,Nothing,Type,AbstractString,Track,UnitRange,Region}) = nothing
_visit(v, ::Union{Function,XCALibreUserFunctor}) = (v.timed[] = true; nothing) # a value given as a function of position and time
_visit(v, @nospecialize(x::Union{Tuple,NamedTuple})) = for k ∈ 1:nfields(x) _visit(v, getfield(x, k)) end
_visit(v, p::Formula) = _visit(v, p.fields)
_visit(v, x::NamedValue) = _read!(v, x.track)
_visit(v, φ::AbstractField) = (t = track(φ); isnothing(t) ? _visit_parts(v, φ) : _read!(v, t))
_visit(v, W::StateField) = _visit(v, W.fields)
_visit(v, x::Grad) = _read!(v, track(x.result))
_visit(v, x::FaceView) = isnothing(maker(x.result)) ? _visit(v, (x.field, x.flux, x.scheme, x.grad, x.bcs)) : _read!(v, track(x.result))
_visit(v, e::Equation) = _read!(v, e.state.track)
_visit(v, bc::AbstractBoundary) = (prepares(bc) && _read!(v, v.region.prepared); _visit_fields(v, bc)) # a function it is given may be isbits
_visit(v, @nospecialize(x)) = _visit_parts(v, x)
_visit_parts(v, @nospecialize(x)) = isbits(x) || _visit_fields(v, x)
_visit_fields(v, @nospecialize(x)) = for k ∈ 1:nfields(x) isdefined(x, k) && _visit(v, getfield(x, k)) end

# what x reads, made current, with the ghost cells of what it reads across faces
function refresh_reads!(r::Region, x)
    RECORDING[] && return x
    current!(reads(r, x).tracks)
    read_ghosts!(mesh(r), x)
    x
end
