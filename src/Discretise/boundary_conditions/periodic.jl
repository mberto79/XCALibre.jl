export Periodic

"""
    Periodic(patch1, patch2; tol=1e-7)

Couples two conformal patches, given in the conditions of every field,
`boundaries = (U = [Periodic(:top, :bottom), ...], ...)`: the faces of `patch1` translated onto those of
`patch2` (matched to `tol`) take the values of the cells across the pair.
"""
struct Periodic{P} <: AbstractPhysicalConstraint
    patch::P
end
Periodic(patch1::Symbol, patch2::Symbol; tol=1e-7) = PeriodicPair(patch1, patch2, tol)

# a pair as given; bind replaces it with the marker of each patch, whose faces the mesh connects
struct PeriodicPair{T}
    patch1::Symbol
    patch2::Symbol
    tol::T
end
function patch_conditions(p::PeriodicPair, mesh)
    any(q -> minmax(q...) == minmax(p.patch1, p.patch2), connected_patches(mesh)) || throw(ArgumentError("the mesh does not connect the periodic " *
        "patches $(repr(p.patch1)) and $(repr(p.patch2)): `mesh = connect(mesh, [($(repr(p.patch1)), $(repr(p.patch2)))])`"))
    Periodic(p.patch1), Periodic(p.patch2)
end
to_si(p::PeriodicPair, field, name) = p

connects(::Periodic) = true
contract(::Type{<:Periodic}) = (required=(connects,), optional=(foam_patch_type,))
carries_shear(::Periodic) = false
