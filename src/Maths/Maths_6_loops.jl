# NEW SECTION: loops over cells and faces

# what a loop computes at an index from the values it reads there
struct LoopBody{G,R}
    g::G
    reads::R
end
Adapt.adapt_structure(to, b::LoopBody) = LoopBody(adapt(to, b.g), map(x -> adapt(to, x), b.reads))
@inline (b::LoopBody)(i) = b.g(i, b.reads...)

"""
    @cells i begin ... end
    @faces f begin ... end
    @faces f ∈ patch begin ... end

A loop in a function marked [`@maths`](@ref), one kernel on the device. `x[i]` is the value there of a field, a formula or an operator (`grad(U)[i]`), on a face that of its
two cells; `φ[i] = ...` stores in a field of the signature or one made with `similar`; `s += ...` adds to the number or vector `s` over the loop and the ranks. In the package a formula is
preferred: a loop stores numbers, which do not follow the fields when these change.
"""
macro cells(args...) error("@cells is written in a function marked @maths") end
macro faces(args...) error("@faces is written in a function marked @maths") end
@doc (@doc var"@cells") var"@faces"

# runs the loop: `dests` take the first values of the body, the sums of the others are returned
function loop!(self, where::Val, patch, names, dests, sums, g, reads)
    r = self.region
    foreach((n, φ) -> _check_place(where, n, φ), names, dests)
    reads = map(x -> _there(r, where, _of_values(_done(x))), reads)
    body = LoopBody(g, reads)
    RECORDING[] && return sums
    foreach(x -> refresh_reads!(r, x), reads)
    total = _run_loop(body, dests, _range(r, where, patch), r, sums)
    ghosts = all(ghosts_current, reads)
    foreach(φ -> (wrote!(φ; ghosts); _after_store!(r, φ)), dests)
    map(+, sums, total)
end
_there(r, ::Val{:cells}, x) = x
_there(r, ::Val{:faces}, x) = at_faces(r, x)
_check_place(::Val{:cells}, n, φ) = φ isa Union{ScalarField,VectorField,AbstractTensorField,StateField} || throw(ArgumentError("a loop over the cells stores in a cell field: `$n` is $(_kind_of(φ))"))
_check_place(::Val{:faces}, n, φ) = _at_the_faces(φ) || throw(ArgumentError("a loop over the faces stores in a face field: `$n` is $(_kind_of(φ)); make one with `similar`"))
_range(r, ::Val{:cells}, ::Nothing) = 1:length(mesh(r).cells)
_range(r, ::Val{:faces}, ::Nothing) = 1:length(mesh(r).faces)
_range(r, ::Val{:faces}, patch::Symbol) = Calculate.patch_faces(r, patch)

function _run_loop(body::B, dests::D, range, r, ::Tuple{}) where {B,D}
    launch!(_loop!, length(range), body, dests, first(range) - 1)
    ()
end
@kernel inbounds=true function _loop!(body, dests, i0)
    i = @index(Global) + i0
    _put!(dests, i, first(body(i)))
end
@kernel inbounds=true function _summing_loop!(body, dests, vals, i0)
    k = @index(Global)
    stored, added = body(k + i0)
    _put!(dests, k + i0, stored)
    vals[k] = _as(eltype(vals), added)
end
@inline _as(::Type{T}, added) where T<:Tuple = map((t, x) -> convert(t, x), fieldtypes(T), added)
# the values to add go through a work array of the device
function _run_loop(body::B, dests::D, range, r, sums) where {B,D}
    m, i0 = mesh(r), first(range) - 1
    owned = length(range) == length(m.cells) ? Discretise.n_owned_cells(m) : length(range)
    T = map(typeof, sums)
    vals = pooled(() -> KernelAbstractions.allocate(KernelAbstractions.get_backend(m.boundary_cellsID), Tuple{T...}, length(range)), r, (:loop_sums, T, length(range)))
    launch!(_summing_loop!, length(range), body, dests, vals, i0)
    zeros = map(zero, sums)
    s = isempty(range) ? zeros : reduce((a, b) -> map(+, a, b), view(vals, 1:owned); init=zeros)
    map(x -> Calculate._global_sum(x, m), s)
end
@inline _put!(::Tuple{}, i, ::Tuple{}) = nothing
@inline _put!(out::Tuple, i, v::Tuple) = (first(out)[i] = first(v); _put!(Base.tail(out), i, Base.tail(v)))
