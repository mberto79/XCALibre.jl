# NEW SECTION: viscous work

"""
    viscous_work!(mesh, Phi, stress, gradU, Uf, mdotf, U_BCs, time)

Viscous work ∇·(τ·U) per cell as Σ_f U_f⋅F_f/V, `F_f` the face flux of `stress` without its sign, the momentum stress term as the
momentum equation binds it (`bind_term`), and `U_f` upwinded by `mdotf`. Boundary faces use the velocity condition's
`boundary_gradient` at `time`; slip, symmetry and empty faces do
no work.
"""
function viscous_work!(mesh, Phi::ScalarField, stress, gradU, Uf, mdotf, U_BCs, time)
    (; cells, faces, face_gDiff) = mesh
    U, ∇U, z = stress.phi, gradU.result, zero(eltype(faces.area)) # a captured type is not isbits
    laws = unconnected(U_BCs)
    # through a face between two cells, out of its owner
    work(face) = stress.sign*((mdotf[face.id] >= z ? U[face.P] : U[face.N])⋅face_flux(stress, face, face_gDiff))
    pair(side) = side.owning ? work(side.face) : -work(side.face)
    boundary(f, s, i, j) =
        something(with_condition((bc, _) -> boundary_work(bc, stress, ∇U, Uf, faces, i, f, time), laws, f), z)
    surface_sum!((f, s, i, j) -> s*work(OrientedFace(faces, cells, f, Int8(1))), Phi, mesh; boundary, pair)
    V = cells.volume
    @. Phi = Phi/V
    nothing
end

# U_f⋅F_f A_f through boundary face f of cell c by the velocity condition of its patch;
# slip, symmetry and empty faces do no work
@inline boundary_work(::Union{Slip,Symmetry,Empty}, stress, ∇U, Uf, faces, c, f, time) =
    zero(eltype(faces.area))
@inline boundary_work(bc, stress, ∇U, Uf, faces, c, f, time) =
    (Uf[f]⋅(stress.flux[f]*boundary_stress(bc, stress.phi[c], ∇U[c], faces, f, time)))*faces.area[f]
