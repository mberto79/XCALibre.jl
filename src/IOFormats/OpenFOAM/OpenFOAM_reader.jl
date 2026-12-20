# NEW SECTION. Field files written by this writer or by OpenFOAM: binary or ASCII, uniform or nonuniform

const _SPACE = (UInt8(' '), UInt8('\t'), UInt8('\n'), UInt8('\r'))
_skip(b, i) = (while i <= length(b) && b[i] ∈ _SPACE; i += 1; end; i)

# binary or not, and the scalar type of its binary lists, from the header
function _foam_format(b)
    head = String(b[1:min(end, 2048)])
    binary = occursin(r"format\s+binary", head)
    m = match(r"scalar=(\d+)", head)
    binary, isnothing(m) || m[1] == "64" ? Float64 : Float32
end

# `m` values of element type `E` (an SVector) of the entry from byte i: `uniform v`, or `nonuniform List<..> k (...)`
# binary or ASCII, or `k{v}`; the byte after it
function _foam_entry(b, i, ::Type{E}, m, binary, ::Type{S}) where {E,S}
    i = _skip(b, i)
    if _at(b, i, "uniform")
        j = findnext(==(UInt8(';')), b, i)
        v = _ascii_values(String(b[i+7:j-1]), E)
        return fill(only(v), m), j
    end
    _at(b, i, "nonuniform") && (i = findnext(==(UInt8('>')), b, i) + 1)
    i = _skip(b, i)
    k = i
    while isdigit(Char(b[k])); k += 1; end
    n = parse(Int, String(b[i:k-1]))
    n == m || error("$n values where the mesh has $m")
    k = _skip(b, k)
    if b[k] == UInt8('{')
        j = findnext(==(UInt8('}')), b, k)
        return fill(only(_ascii_values(String(b[k+1:j-1]), E)), m), j + 1
    end
    if binary
        raw = Vector{SVector{length(E),S}}(undef, n)
        copyto!(reinterpret(UInt8, raw), 1, b, k + 1, n * sizeof(eltype(raw)))
        return E.(raw), k + 1 + n * sizeof(eltype(raw)) + 1
    end
    j, depth = k, 0
    while true
        c = b[j]
        depth += (c == UInt8('(')) - (c == UInt8(')'))
        depth == 0 && break
        j += 1
    end
    _ascii_values(String(b[k+1:j-1]), E), j + 1
end
_at(b, i, word) = i + ncodeunits(word) - 1 <= length(b) && String(b[i:i+ncodeunits(word)-1]) == word

# elements written as numbers or `(x y z ...)` groups
function _ascii_values(s, ::Type{E}) where E
    x = parse.(eltype(E), split(replace(s, '(' => ' ', ')' => ' ')))
    length(x) % length(E) == 0 || error("$(length(x)) numbers are not elements of $(length(E)) components")
    [E(ntuple(c -> x[length(E)*(k - 1) + c], length(E))) for k ∈ 1:length(x) ÷ length(E)]
end

# the byte just after the keyword `key` (a whole word) from byte i
function _after(b, key, i=1)
    k = Vector{UInt8}(key)
    while (r = findnext(k, b, i)) !== nothing
        before = first(r) == 1 || b[first(r)-1] ∈ _SPACE
        after = last(r) == length(b) || b[last(r)+1] ∈ (_SPACE..., UInt8('{'), UInt8(';'))
        before && after && return last(r) + 1
        i = last(r) + 1
    end
    nothing
end

# the `n` component arrays of a field file in `l`: the written cells, or every mesh face (a flipped face negated when
# `oriented`), with values in the type `T`
function read_foam_field(path, ::Type{T}, n, l::FoamLayout; cell=true, oriented=false) where T
    b = read(path)
    binary, S = _foam_format(b)
    E = SVector{n,T}
    i = _after(b, "internalField")
    isnothing(i) && error("$path has no internalField")
    vals, _ = try
        _foam_entry(b, i, E, cell ? l.n_cells : l.n_internal, binary, S)
    catch e
        error("$path: internalField: ", e isa ErrorException ? e.msg : e, " ($(cell ? "cells" : "internal faces"))")
    end
    if !cell
        start = _after(b, "boundaryField")
        for p ∈ l.patches
            p.type == "empty" && continue
            at = _after(b, p.name, start)
            v = isnothing(at) ? nothing : _after(b, "value", at)
            isnothing(v) && error("$path has no value of patch $(p.name)")
            pv, _ = _foam_entry(b, v, E, length(p.faces), binary, S)
            append!(vals, pv)
        end
    end
    comps = [Vector{T}(undef, cell ? l.n_cells : length(l.host.face_area)) for _ ∈ 1:n]
    for (k, x) ∈ enumerate(vals), c ∈ 1:n
        cell ? (comps[c][k] = x[c]) : (comps[c][l.faces[k]] = oriented && l.flip[k] ? -x[c] : x[c])
    end
    comps
end

# step, time and dt of an output time directory (uniform/time)
function read_foam_time(dir)
    txt = read(joinpath(dir, "uniform", "time"), String)
    get(key) = parse(Float64, match(Regex("\\b$key\\s+([^;\\s]+);"), txt)[1])
    (step=Int(get("index")), time=get("value"), dt=get("deltaT"))
end

# the fields of `fields` (`name => field` pairs) the time directory `dir` holds as files, read in `l`: cell fields or
# face fields (fluxes); the pairs read
function read_foam_fields!(dir, fields, l::FoamLayout; cell)
    filter(fields) do (name, f)
        path = joinpath(dir, String(name))
        isfile(path) && (cell ? location(f) isa AtCell : isnothing(location(f))) || return false
        vals = read_foam_field(path, Float64, length(Fields.parts(f)), l; cell, oriented=!cell)
        foreach((c, v) -> copyto!(view(c.values, 1:length(v)), v), Fields.parts(f), vals)
        true
    end
end
