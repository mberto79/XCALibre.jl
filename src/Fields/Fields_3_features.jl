export FeatureBuffer, pack!

# NEW SECTION: the feature matrix

"""
    FeatureBuffer

The inputs of a learned model or boundary condition, one row per feature and one column per owned cell (or per face
of a patch), in the mesh float type on the device of the mesh: `X.data` is what a network reads, `X.labels` names the
rows. Made once at bind with `FeatureBuffer(region, names; location=AtCell())`; [`pack!`](@ref) fills it.
"""
struct FeatureBuffer{D,S,C}
    data::D
    sources::S
    cells::C
    labels::Vector{String}
end

# `entries`: label => what gives its value in a cell (a cell field or a lazy one); `cells`: the cell of each column
function FeatureBuffer(entries::Tuple, cells, mesh)
    data = KA.zeros(_get_backend(mesh), value_type(mesh), length(entries), length(cells))
    FeatureBuffer(data, map(last, entries), cells, String[first(e) for e ∈ entries])
end

"""
    pack!(X::FeatureBuffer)

Gathers the features of `X` into `X.data` in one pass on the device of the mesh, and returns `X`.
"""
function pack!(X::FeatureBuffer)
    (; data, sources, cells) = X
    foreach_cell(view(data, 1, :)) do j
        _column!(data, sources, cells[j], j, 1)
    end
    X
end
@inline _column!(data, s::Tuple, c, j, r) = (@inbounds data[r, j] = first(s)[c]; _column!(data, Base.tail(s), c, j, r + 1))
@inline _column!(data, ::Tuple{}, c, j, r) = nothing

# the rows of the cell field named `n`: itself, or each component of a vector or tensor
feature_rows(n, φ::Union{ScalarField,ConstantScalar,Pointwise}) = (String(n) => φ,)
feature_rows(n, U::VectorField) = map(c -> "$n$c" => getfield(U, c), (:x, :y, :z))
feature_rows(n, G::TensorField) = map(c -> "$n$c" => getfield(G, c), fieldnames(TensorField))
feature_rows(n, φ) = throw(ArgumentError("the feature `$n` is a $(nameof(typeof(φ))): give a cell scalar, vector or tensor field"))
