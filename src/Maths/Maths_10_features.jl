export invariants

# NEW SECTION: features of a region by name

struct Invariants{G}
    of::G
end

"""
    invariants(grad(:U))

A feature of a [`FeatureBuffer`](@ref): the invariants `S:S` and `W:W` of a velocity gradient or another tensor (of its
symmetric part `S` and antisymmetric part `W`), two rows.
"""
invariants(of) = Invariants(of)

"""
    FeatureBuffer(region, names; location=AtCell())

The features `names` of `region`, found once: a field of the region (one row, or one per component of a vector or
tensor), `:wall_distance`, `:cell_volume`, `grad(:U)`, `invariants(grad(:U))` or a formula of names with a label,
`:production => @field(:nut*magsqr(symm(grad(:U))))`. `location`: `AtCell()`, a column per owned cell, or `AtPatch(:name)`, a column per face
of the patch with the values of its cell.
"""
FeatureBuffer(r::Region, names; location=AtCell()) =
    FeatureBuffer(n -> feature_rows(r, n), names, feature_cells(r, location), mesh(r))

feature_rows(r::Region, n::Symbol) = feature_rows(r, Val(n))
feature_rows(r::Region, v::Val{:cell_volume}) = feature_rows(mesh(r), v)
feature_rows(r::Region, ::Val{:wall_distance}) = ("wall_distance" => distance_to_walls((; region=r)),)
feature_rows(r::Region, ::Val{n}) where n = feature_rows(n, _of_cells(r, n))
feature_rows(r::Region, (label, x)::Pair{Symbol}) = feature_rows(label, _of_cells(r, x))
feature_rows(r::Region, d::Equations.GradDescription{Symbol}) = feature_rows(Symbol(:grad, d.field), _of_cells(r, d))
feature_rows(r::Region, x) = throw(ArgumentError("FeatureBuffer: a feature is a name, `grad(:U)`, invariants(grad(:U)) or `:label => formula`, got $(repr(x))"))
function feature_rows(r::Region, i::Invariants)
    G, n = _of_cells(r, i.of), i.of isa Symbol ? i.of : Symbol(:grad, i.of.field)
    G isa Union{TensorField,SymmetricTensorField} || throw(ArgumentError("invariants: `$n` is not a tensor field of the region"))
    ("S:S($n)" => Pointwise(magsqr ∘ symm, G), "W:W($n)" => Pointwise(magsqr ∘ skew, G))
end
_of_cells(r, x) = (φ = quantity_of(r, x); of_faces(φ) ? throw(ArgumentError("a feature is of the cells, and `$x` of the faces")) : φ)
function Calculate.refresh!(X::FeatureBuffer, r::Region)
    refresh_reads!(r, X.sources)
    pack!(X)
end

feature_cells(r, ::AtCell) = Base.OneTo(n_owned_cells(mesh(r)))
feature_cells(r, p::AtPatch) = owner_cells(mesh(r), Discretise.patch_faces(r, p.patch))
feature_cells(r, l) = throw(ArgumentError("FeatureBuffer: the location is AtCell() or AtPatch(:name), got $l"))
