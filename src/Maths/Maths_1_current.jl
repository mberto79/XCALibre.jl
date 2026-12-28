# NEW SECTION: what is made from fields, and when it is made again

const RECORDING = ScopedValue(false) # the first reading of a function: it binds, and computes nothing
const CHECKING = Ref(false)          # makes every value again where it is read as current, and compares the numbers

# makes the values of `result` by `make()`; `inputs`: the tracks of every field it reads
mutable struct Maker
    const make::Any
    const result::Any
    const inputs::Vector{Track}
    const fields::Vector{Any}
    const clock::Any # that of values that change with time, else nothing
    seen::Tuple{Int,Float64}
end
_state(m::Maker) = (sum(t -> t.writes, m.inputs; init=0), isnothing(m.clock) ? 0.0 : Float64(m.clock.time) + m.clock.step)
_values(φ) = map(Array, Fields.arrays(φ))
function stamp!(m::Maker)
    m.seen = _state(m)
    nothing
end
function current!(m::Maker)
    RECORDING[] && return nothing
    for t ∈ m.inputs
        isnothing(t.maker) || t.maker === m || current!(t.maker)
    end
    if m.seen != _state(m)
        m.make()
        wrote!(m.result)
        stamp!(m)
    elseif CHECKING[]
        kept = _values(m.result)
        m.make(); stamp!(m)
        all(map(isequal, kept, _values(m.result))) || error("$(_label(m.result)) was read stale: one of $(join(map(_label, m.fields), ", ")), or something else it is made from, changed without a counted write")
    end
    nothing
end

# the maker of `result`, made once; `reads`: what `make` reads, anything that holds fields
function made_by!(make, result, reads...; clock=nothing)
    t = track(result)
    isnothing(t.maker) || return result
    fields, timed = Any[], Ref(false)
    foreach(x -> visit(φ -> push!(fields, φ), x, timed), reads)
    filter!(φ -> root(φ) !== root(result), fields)
    unique!(objectid ∘ root, fields) # not by content: fields are equal while they are zero
    t.maker = Maker(make, result, Track[track(φ) for φ ∈ fields], fields, timed[] && isnothing(clock) ? CLOCK[] : clock, (-1, NaN))
    result
end
const CLOCK = Ref{Any}(nothing) # the clock of the region being recorded
const REGION = Ref{Any}(nothing)
function _label(φ)
    n = isnothing(REGION[]) ? nothing : Simulate.registered_name(REGION[], φ)
    isnothing(n) ? "a $(nameof(typeof(φ))) without a name" : "`$n`"
end

# `f(φ)` for every stored field that x reads
visit(f, x) = visit(f, x, Ref(false))
visit(f, x::Union{Number,Symbol,AbstractArray,AbstractMesh,Nothing,Type,AbstractString}, timed) = nothing
visit(f, x::Function, timed) = (timed[] = true; nothing) # a value given as a function of position and time
visit(f, x::Tuple, timed) = foreach(y -> visit(f, y, timed), x)
visit(f, x::NamedTuple, timed) = foreach(y -> visit(f, y, timed), values(x))
visit(f, p::Pointwise, timed) = foreach(y -> visit(f, y, timed), p.fields)
visit(f, ::Union{ConstantScalar,ConstantVector}, timed) = nothing
visit(f, φ::AbstractField, timed) = isnothing(root(φ)) ? _visit_parts(f, φ, timed) : f(φ)
visit(f, x::Union{Grad,FaceView,Div}, timed) = f(x.result)
visit(f, x, timed) = _visit_parts(f, x, timed)
_visit_parts(f, x::T, timed) where T = isbitstype(T) ? nothing : foreach(n -> isdefined(x, n) && visit(f, getfield(x, n), timed), fieldnames(T))

# every value that x reads, made current
function refresh_reads!(x)
    RECORDING[] && return x
    visit(x) do φ
        m = maker(φ)
        isnothing(m) || current!(m)
    end
    x
end
