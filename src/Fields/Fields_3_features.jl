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

# `rows(name)`: the label => source pairs of a feature (a source: a cell field or a lazy one); `cells`: the cell of each column
function FeatureBuffer(rows, names, cells, mesh::AbstractMesh)
    entries = mapreduce(rows, (a, b) -> (a..., b...), names; init=())
    isempty(entries) && throw(ArgumentError("FeatureBuffer: give at least one feature"))
    data = KA.zeros(_get_backend(mesh), value_type(mesh), length(entries), length(cells))
    FeatureBuffer(data, map(last, entries), cells, String[first(e) for e ∈ entries])
end

# a kernel reads the matrix only (a boundary condition's data holds the buffer its prepare! packs)
Adapt.adapt_structure(to::KernelView, X::FeatureBuffer) = adapt(to, X.data)

"""
    pack!(X::FeatureBuffer)

Gathers the features of `X` into `X.data` in one pass on the device of the mesh, and returns `X`.
"""
function pack!(X::FeatureBuffer)
    (; data, sources, cells) = X
    foreach_cell(view(data, 1, :)) do j
        _column!(data, sources, @inbounds(cells[j]), j, 1)
    end
    X
end
@inline _column!(data, s::Tuple, c, j, r) = (@inbounds data[r, j] = first(s)[c]; _column!(data, Base.tail(s), c, j, r + 1))
@inline _column!(data, ::Tuple{}, c, j, r) = nothing

# the rows of the cell field named `n`: itself, or each component of a vector or tensor
feature_rows(m::AbstractMesh, ::Val{:cell_volume}) = ("cell_volume" => m.cell_volume,)
feature_rows(n::Symbol, φ::Union{ScalarField,ConstantScalar,Pointwise}) = (String(n) => φ,)
feature_rows(n::Symbol, φ::Union{VectorField,TensorField,SymmetricTensorField}) = map((c, f) -> "$n$c" => f, part_names(φ), parts(φ))
feature_rows(n::Symbol, φ) = throw(ArgumentError("the feature `$n` is a $(nameof(typeof(φ))): give a cell scalar, vector or tensor field"))
