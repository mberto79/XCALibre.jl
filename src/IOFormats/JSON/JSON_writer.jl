# NEW SECTION: JSON of plain data (NamedTuple, Dict, Tuple, Vector, String, Symbol, number, Bool, nothing)

# writes `x` as indented JSON; a NamedTuple keeps its order, a Dict is sorted by key
function write_json(io::IO, x)
    _json(io, x, 0)
    println(io)
end

_json(io, x::Union{NamedTuple,AbstractDict}, n) = _json_list(io, '{', '}', n,
    x isa AbstractDict ? sort!(collect(pairs(x)); by=p -> string(first(p))) : pairs(x)) do (k, v)
    _json(io, string(k), n + 1)
    print(io, ": ")
    _json(io, v, n + 1)
end
_json(io, x::Union{Tuple,AbstractVector}, n) = _json_list(v -> _json(io, v, n + 1), io, '[', ']', n, x)
_json(io, x::Union{AbstractString,Symbol}, n) = (print(io, '"'); foreach(c -> _json_char(io, c), string(x)); print(io, '"'))
_json(io, ::Nothing, n) = print(io, "null")
_json(io, x::Bool, n) = print(io, x)
_json(io, x::Integer, n) = print(io, x)
_json(io, x::AbstractFloat, n) = isfinite(x) ? print(io, replace(string(x), 'f' => 'e')) : print(io, "null") # 1.0f-5 -> 1.0e-5
_json(io, x, n) = _json(io, string(x), n)

function _json_list(f, io, open, close, n, items)
    print(io, open)
    first = true
    for x ∈ items
        print(io, first ? "\n" : ",\n", "  "^(n + 1))
        f(x)
        first = false
    end
    first || print(io, "\n", "  "^n)
    print(io, close)
end

function _json_char(io, c::Char)
    c == '"' ? print(io, "\\\"") : c == '\\' ? print(io, "\\\\") : c == '\n' ? print(io, "\\n") :
        c == '\t' ? print(io, "\\t") : c < ' ' ? print(io, "\\u", string(UInt32(c); base=16, pad=4)) : print(io, c)
end
