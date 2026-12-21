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
    (p.patch1, p.patch2) ∈ connected_patches(mesh) || throw(ArgumentError("the mesh does not connect the periodic " *
        "patches $(repr(p.patch1)) and $(repr(p.patch2)): `mesh = connect(mesh, [($(repr(p.patch1)), $(repr(p.patch2)))])`"))
    Periodic(p.patch1), Periodic(p.patch2)
end
to_si(p::PeriodicPair, field, name) = p

# a connected patch: the operators treat its faces as the pairs of `mesh.connections`
connects(::Periodic) = true
@inline boundary_law(::Periodic, face, data, step) = nothing
@inline _face_rows!(::Periodic, args...) = nothing
@inline boundary_interpolation!(::Periodic, args...) = nothing
carries_shear(::Periodic) = false
