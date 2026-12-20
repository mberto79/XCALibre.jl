export invariants

# NEW SECTION: features of a region by name

struct Invariants
    name::Symbol
end

"""
    invariants(:gradU)

A feature of a [`FeatureBuffer`](@ref): the invariants `S:S` and `W:W` of the velocity gradient `gradU` (of its
symmetric part `S` and antisymmetric part `W`), two rows.
"""
invariants(name::Symbol) = Invariants(name)

"""
    FeatureBuffer(region, names; location=AtCell())

The features `names` of `region`, resolved once: a field of the region (one row, or one per component of a vector or
tensor), `:wall_distance`, `:cell_volume` or `invariants(:gradU)`; an unknown name is an error listing the known ones.
`location`: `AtCell()`, a column per owned cell, or `AtPatch(:name)`, a column per face of the patch with the values of
its cell.
"""
function FeatureBuffer(r::Region, names; location=AtCell())
    entries = mapreduce(n -> feature_rows(r, n), (a, b) -> (a..., b...), names; init=())
    isempty(entries) && throw(ArgumentError("FeatureBuffer: give at least one feature"))
    FeatureBuffer(entries, feature_cells(r, location), region_mesh(r))
end

feature_rows(r::Region, n::Symbol) = feature_rows(r, Val(n))
feature_rows(r::Region, ::Val{:cell_volume}) = ("cell_volume" => region_mesh(r).cell_volume,)
feature_rows(r::Region, ::Val{:wall_distance}) = ("wall_distance" => wall_distance(r),)
function feature_rows(r::Region, ::Val{n}) where n
    φ = lookup(r, n)
    isnothing(φ) && throw(ArgumentError("FeatureBuffer: `$n` is neither a field of the region nor a derived feature; " *
        "the region has $(join(registry_names(r), ", ")), and :wall_distance, :cell_volume, invariants(:gradU)"))
    feature_rows(n, φ)
end
function feature_rows(r::Region, i::Invariants)
    G = lookup(r, i.name)
    G isa TensorField || throw(ArgumentError("invariants(:$(i.name)): `$(i.name)` is not a tensor field of the region"))
    ("S:S($(i.name))" => Pointwise(magsqr ∘ symm, G), "W:W($(i.name))" => Pointwise(magsqr ∘ skew, G))
end

feature_cells(r, ::AtCell) = Base.OneTo(n_owned_cells(region_mesh(r)))
feature_cells(r, p::AtPatch) = view(region_mesh(r).boundary_cellsID, patch_faces(r, p.patch))
feature_cells(r, l) = throw(ArgumentError("FeatureBuffer: the location is AtCell() or AtPatch(:name), got $l"))

# the wall distance of the region: the field `y` a turbulence model keeps, else one computed here
function wall_distance(r::Region)
    y = lookup(r, :y)
    y isa ScalarField && field_units(r, :y) == SI.distance && return y
    y = ScalarField(region_mesh(r))
    wall_distance!(r, y)
    y
end
