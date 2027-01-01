export Periodic

"""
    Periodic(patch1, patch2; tol=1e-7)
    Periodic(patch1, patch2; axis, origin=(0, 0, 0), tol=1e-7)

Couples two patches with the same faces, given in the conditions of every field,
`boundaries = (U = [Periodic(:top, :bottom), ...], ...)`: the flow that leaves through one enters through the other. `patch2`
is `patch1` translated or, with an `axis`, turned about it through `origin`: the two sides of a sector of a machine or a
pipe. The shift or the angle is taken from the patches, whose faces are matched to `tol`.
"""
struct Periodic{P} <: AbstractPhysicalConstraint
    patch::P
end
Periodic(patch1::Symbol, patch2::Symbol; kwargs...) = PatchPair(patch1, patch2; kwargs...)

# a pair as given; bind replaces it with the marker of each patch, whose faces the mesh connects
function patch_conditions(p::PatchPair, mesh)
    any(q -> minmax(q...) == minmax(p.patch1, p.patch2), connected_patches(mesh)) || throw(ArgumentError("the mesh does not connect the periodic " *
        "patches $(repr(p.patch1)) and $(repr(p.patch2)): `mesh = connect(mesh, [Periodic($(repr(p.patch1)), $(repr(p.patch2)))])`"))
    Periodic(p.patch1), Periodic(p.patch2)
end
to_si(p::PatchPair, field, name) = p

connects(::Periodic) = true
contract(::Type{<:Periodic}) = (required=(connects,), optional=(foam_patch_type,))
carries_shear(::Periodic) = false
