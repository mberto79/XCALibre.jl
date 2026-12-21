# NEW SECTION. OpenFOAM dictionaries: the files this writer or OpenFOAM writes, binary or ASCII

# white space and comments
function _skip(b, i)
    while i <= length(b)
        c = b[i]
        if c ∈ (UInt8(' '), UInt8('\t'), UInt8('\n'), UInt8('\r'))
            i += 1
        elseif c == UInt8('/') && i < length(b) && b[i+1] == UInt8('/')
            i = something(findnext(==(UInt8('\n')), b, i), length(b)) + 1
        elseif c == UInt8('/') && i < length(b) && b[i+1] == UInt8('*')
            r = findnext(b"*/", b, i + 2)
            i = r === nothing ? length(b) + 1 : last(r) + 1
        else
            return i
        end
    end
    i
end

const _DELIMS = (UInt8(' '), UInt8('\t'), UInt8('\n'), UInt8('\r'), UInt8('{'), UInt8('}'), UInt8(';'), UInt8('('), UInt8(')'))

# the next byte `c` from byte i
_find(b, c, i) = (j = findnext(==(UInt8(c)), b, i); j === nothing ? error("no closing `$c`") : j)

# a keyword or quoted pattern from byte i, and the byte after it
function _word(b, i)
    b[i] == UInt8('"') && (j = _find(b, '"', i + 1); return String(b[i:j]), j + 1)
    j = i
    while j <= length(b) && b[j] ∉ _DELIMS; j += 1; end
    j == i && error("`$(Char(b[i]))` where a keyword was expected")
    String(b[i:j-1]), j
end

_unsupported(b, i, what) = error("$what (`$(String(b[i:min(end, i+20)]))`) is not read: give the values in the file")

# a binary `List<t> n (...)` from byte i (at `List<`): its type, count, the byte of `(` and the byte after `)`
function _binary_list(b, i, S, I)
    j = _find(b, '>', i)
    t = String(b[i+5:j-1])
    n, k = _count(b, _skip(b, j + 1))
    k = _skip(b, k)
    isnothing(n) && error("a binary List<$t> without its size")
    k <= length(b) && b[k] == UInt8('(') || return t, n, nothing, k # `n{v}`
    e = k + n*_element_size(t, S, I) + 1
    e <= length(b) && b[e] == UInt8(')') || error("a binary list of $n elements does not fit the file")
    t, n, k, e + 1
end

# the bytes of one entry's value from byte i to its `;` (binary lists stepped over by their size), and the byte after
function _value_end(b, i, binary, S, I)
    depth = 0
    while (i = _skip(b, i)) <= length(b)
        c = b[i]
        c == UInt8('$') && _unsupported(b, i, "a macro")
        c == UInt8('#') && _unsupported(b, i, "a directive")
        if c == UInt8(';')
            depth == 0 && return i + 1
            i += 1
        elseif c == UInt8('(')
            depth += 1; i += 1
        elseif c == UInt8(')')
            depth -= 1; i += 1
        elseif c == UInt8('{')
            i = _find(b, '}', i) + 1
        elseif c == UInt8('}')
            break
        elseif binary && depth == 0 && _at(b, i, "List<")
            i = last(_binary_list(b, i, S, I))
        else
            _, i = _word(b, i)
        end
    end
    error("an entry has no closing `;`")
end
_at(b, i, word) = i + ncodeunits(word) - 1 <= length(b) && view(b, i:i+ncodeunits(word)-1) == codeunits(word)
_ncomponents(t) = t == "scalar" || t == "label" ? 1 : t == "vector" ? 3 : t == "symmTensor" ? 6 : t == "tensor" ? 9 :
    error("a List<$t> is not read")
_element_size(t, S, I) = _ncomponents(t) * (t == "label" ? sizeof(I) : sizeof(S))
function _count(b, k)
    j = k
    while j <= length(b) && isdigit(Char(b[j])); j += 1; end
    j == k ? (nothing, k) : (parse(Int, String(b[k:j-1])), j)
end

# a dictionary: key => sub-dictionary or the byte range of a value, and the keys in file order
struct FoamDict
    entries::Dict{String,Union{FoamDict,UnitRange{Int}}}
    keys::Vector{String}
end
Base.haskey(d::FoamDict, k) = haskey(d.entries, k)
Base.getindex(d::FoamDict, k) = d.entries[k]

# the dictionary from byte i to its closing `}` or the end, and the byte after it
function _foam_dict(b, i, binary, S, I)
    d = FoamDict(Dict{String,Union{FoamDict,UnitRange{Int}}}(), String[])
    while (i = _skip(b, i)) <= length(b)
        b[i] == UInt8('}') && return d, i + 1
        b[i] == UInt8('#') && _unsupported(b, i, "a directive")
        key, i = _word(b, i)
        push!(d.keys, key)
        i = _skip(b, i)
        i <= length(b) || error("`$key` has no value")
        if b[i] == UInt8('{')
            d.entries[key], i = _foam_dict(b, i + 1, binary, S, I)
        else
            j = _value_end(b, i, binary, S, I)
            d.entries[key] = i:j-2
            i = j
        end
    end
    d, i
end

# a file's top dictionary: binary or not, and the scalar and label types of its binary lists from the header
function foam_file(path)
    b = read(path)
    head = String(b[1:something(findfirst(==(UInt8('}')), b), 0)])
    binary = occursin(r"format\s+binary", head)
    s, l = match(r"scalar=(\d+)", head), match(r"label=(\d+)", head)
    S = isnothing(s) || s[1] == "64" ? Float64 : Float32
    I = isnothing(l) || l[1] == "32" ? Int32 : Int64
    d, _ = _foam_dict(b, 1, binary, S, I)
    (; b, d, binary, S, I)
end

# a patch's dictionary: by name, else the last regular-expression key that matches it (OpenFOAM's rule)
function _patch_entry(bf, name)
    haskey(bf, name) && return bf[name]
    i = findlast(k -> startswith(k, '"') && occursin(Regex("^(" * strip(k, '"') * ")\$"), name), bf.keys)
    i === nothing ? nothing : bf[bf.keys[i]]
end

# NEW SECTION. Values of an entry

# `m` values of element type `E` (an SVector) of the entry in `r`: `uniform v`, or `nonuniform List<..> [k] (...)` binary or
# ASCII, or `k{v}`; `m = nothing`, a binary list of any length
function _entry_values(f, r, ::Type{E}, m) where E
    b, i = f.b, _skip(f.b, first(r))
    _at(b, i, "uniform") && return fill(only(_ascii_values(String(b[i+7:last(r)]), E)), m)
    if _at(b, i, "nonuniform")
        i = _skip(b, i + 10)
        if f.binary
            t, n, k, _ = _binary_list(b, i, f.S, f.I)
            _ncomponents(t) == length(E) || error("a List<$t> where elements of $(length(E)) components were expected")
            m = something(m, n)
            n == m || error("$n values where the mesh has $m")
            k === nothing && return _entry_values(f, i+6+ncodeunits(t):last(r), E, m) # `n{v}`
            raw = Vector{SVector{length(E),f.S}}(undef, m)
            copyto!(reinterpret(UInt8, raw), 1, b, k + 1, m * sizeof(eltype(raw)))
            return E.(raw)
        end
        i = _find(b, '>', i) + 1
    end
    n, k = _count(b, _skip(b, i))
    k = _skip(b, k)
    isnothing(n) || n == m || error("$n values where the mesh has $m")
    b[k] == UInt8('{') && return fill(only(_ascii_values(String(b[k+1:_find(b, '}', k)-1]), E)), m)
    b[k] == UInt8('(') || error("no list of values")
    v = _ascii_values(String(b[k+1:last(r)]), E)
    length(v) == m || error("$(length(v)) values where the mesh has $m")
    v
end

# elements written as numbers or `(x y z ...)` groups
function _ascii_values(s, ::Type{E}) where E
    x = map(split(replace(s, '(' => ' ', ')' => ' '))) do w
        v = tryparse(eltype(E), w)
        isnothing(v) ? error("`$w` is not a number: give the values in the file") : v
    end
    length(x) % length(E) == 0 || error("$(length(x)) numbers are not elements of $(length(E)) components")
    [E(ntuple(c -> x[length(E)*(k - 1) + c], length(E))) for k ∈ 1:length(x) ÷ length(E)]
end

# the `n` component arrays (in type `T`) of a field file in `l`: the written cells, or every mesh face (a flipped face
# negated when `oriented`)
function read_foam_field(path, ::Type{T}, n, l::FoamLayout; cell=true, oriented=false) where T
    E = SVector{n,T}
    comps = [Vector{T}(undef, cell ? l.n_cells : length(l.host.face_area)) for _ ∈ 1:n]
    store!(ks, vals) = for (k, x) ∈ zip(ks, vals), c ∈ 1:n
        cell ? (comps[c][k] = x[c]) : (comps[c][l.faces[k]] = oriented && l.flip[k] ? -x[c] : x[c])
    end
    try
        f = foam_file(path)
        haskey(f.d, "internalField") || error("no internalField")
        store!(1:(cell ? l.n_cells : l.n_internal), _entry_values(f, f.d["internalField"], E, cell ? l.n_cells : l.n_internal))
        cell && return comps
        haskey(f.d, "boundaryField") || error("no boundaryField")
        bf = f.d["boundaryField"]
        for p ∈ l.patches
            p.type == "empty" && continue
            e = _patch_entry(bf, p.name)
            e isa FoamDict && haskey(e, "value") || error("no value of patch $(p.name)")
            store!(p.faces, _entry_values(f, e["value"], E, length(p.faces)))
        end
    catch e
        e isa ErrorException ? error("$path: ", e.msg) : rethrow()
    end
    comps
end

# NEW SECTION. A case written in parts, read by global number

# a field file's values in written order: its cells, or its internal faces and then those of each patch with values
function _written_values(path, ::Type{E}; cell) where E
    f = foam_file(path)
    v = _entry_values(f, f.d["internalField"], E, nothing)
    cell && return v
    bf = f.d["boundaryField"]
    for k ∈ bf.keys
        e = bf[k]
        e isa FoamDict && haskey(e, "value") && append!(v, _entry_values(f, e["value"], E, nothing))
    end
    v
end

# the `n` component arrays (type `T`) of the field files `paths` of a case written in parts, at the cells or faces of
# global numbers `here`: `parts[i]` the global numbers of part i in written order (`cells`, the `owned` first; `faces`,
# negative where written flipped, as OpenFOAM's procAddressing); an `oriented` value is negated on a flipped face
function read_foam_parts(paths, ::Type{T}, n, parts, here; cell, oriented) where T
    at = zeros(Int, maximum(here; init=0))
    at[here] = eachindex(here)
    comps = [Vector{T}(undef, length(here)) for _ ∈ 1:n]
    found = falses(length(here))
    for (path, p) ∈ zip(paths, parts)
        g = cell ? view(p.cells, 1:p.owned) : p.faces
        vals = _written_values(path, SVector{n,T}; cell)
        length(vals) == length(cell ? p.cells : p.faces) || error("$path: $(length(vals)) values where its part numbers " *
            "$(length(cell ? p.cells : p.faces))")
        for k ∈ eachindex(g)
            j = abs(g[k])
            i = j <= length(at) ? at[j] : 0
            i == 0 && continue
            s = oriented && g[k] < 0 ? -one(T) : one(T)
            foreach(c -> comps[c][i] = s*vals[k][c], 1:n)
            found[i] = true
        end
    end
    all(found) || error("$(count(!, found)) of the $(cell ? "cells" : "faces") here are in no part of $(dirname(first(paths)))")
    comps
end

# a labelList file written by write_foam_labels
read_foam_labels(path) = Int.(only(FoamMesh._foam_binary(path, :label)))

# NEW SECTION. Time directories

# step, time and dt of an output time directory (uniform/time)
function read_foam_time(dir)
    f = foam_file(joinpath(dir, "uniform", "time"))
    get(key) = parse(Float64, strip(String(f.b[f.d[key]])))
    (step=Int(get("index")), time=get("value"), dt=get("deltaT"))
end

# the cell fields (or face fields: fluxes) of `fields` (`name => field` pairs) the time directory `dir` holds, read in
# `l`; the pairs read
function read_foam_fields!(dir, fields, l::FoamLayout; cell)
    filter(fields) do (name, f)
        path = joinpath(dir, String(name))
        isfile(path) && f isa (cell ? Union{ScalarField,VectorField,TensorField,SymmetricTensorField} :
            Union{FaceScalarField,FaceVectorField}) || return false
        parts = Fields.parts(f)
        vals = read_foam_field(path, eltype(first(parts).values), length(parts), l; cell, oriented=!cell)
        foreach((c, v) -> copyto!(view(c.values, 1:length(v)), v), parts, vals)
        true
    end
end

# NEW SECTION. polyMesh files

# the count opening the list of an OpenFOAM list file (points, owner, zones), or nothing
function _foam_declared_count(path)
    b = read(path)
    i = _skip(b, 1)
    while i <= length(b)
        if b[i] == UInt8('{') # the FoamFile header
            i = _find(b, '}', i) + 1
        else
            n, j = _count(b, i)
            isnothing(n) || return _skip(b, j) <= length(b) && b[_skip(b, j)] == UInt8('(') ? n : nothing
            i = b[i] ∈ _DELIMS ? i + 1 : last(_word(b, i))
        end
        i = _skip(b, i)
    end
    nothing
end

# the counts of points and faces of the polyMesh in `dir` against `mesh`'s nodes and faces; a message or nothing
function _polyMesh_mismatch(dir, mesh)
    npoints, nfaces = _foam_declared_count(joinpath(dir, "points")), _foam_declared_count(joinpath(dir, "owner"))
    !isnothing(npoints) && npoints != length(mesh.nodes) && return "points declares $npoints points, the mesh has $(length(mesh.nodes)) nodes"
    !isnothing(nfaces) && nfaces != length(mesh.faces) && return "owner declares $nfaces faces, the mesh has $(length(mesh.faces)) faces"
    nothing
end

# whether `dir` holds the polyMesh of `l`: point count, face connectivity and patches (coordinates may be scaled; other
# entries, such as patch types or zones, are the user's)
function _foam_mesh_matches(dir, l::FoamLayout)
    all(n -> isfile(joinpath(dir, n)), ("points", "faces", "owner", "neighbour", "boundary")) || return false
    try
        _foam_declared_count(joinpath(dir, "points")) == length(_point_values(l, l.host.node_coords)) || return false
        owner, neighbour, patches = redirect_stdout(devnull) do
            FoamMesh.read_owner(joinpath(dir, "owner"), Int, Float64), FoamMesh.read_neighbour(joinpath(dir, "neighbour"), Int, Float64),
                FoamMesh.read_boundary(joinpath(dir, "boundary"), Int, Float64)
        end
        owner == _foam_owner(l) && filter(>(0), neighbour) == _foam_neighbour(l) && # padded entries (-1) are not faces
            [(String(p.name), p.startFace, p.nFaces) for p ∈ patches] == [(p.name, first(p.faces), length(p.faces)) for p ∈ l.patches] # read_boundary counts from 1
    catch
        false
    end
end
