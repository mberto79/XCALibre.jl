# NEW SECTION: viscous work

"""
    viscous_work!(mesh, Phi, stress, gradU, Uf, mdotf, U_BCs, time)

Viscous work ∇·(τ·U) per cell as Σ_f U_f⋅F_f/V, `F_f` the face flux of `stress` without its sign, the momentum stress term as the
momentum equation binds it (`bind_term`), and `U_f` upwinded by `mdotf`. Boundary faces use the velocity condition's
`boundary_gradient` at `time`, periodic faces the interior-face flux of the pair; slip, symmetry and empty faces do
no work.
"""
function viscous_work!(mesh, Phi::ScalarField, stress, gradU, Uf, mdotf, U_BCs, time)
    (; cells, faces, face_gDiff) = mesh
    U, ∇U, z = stress.phi, gradU.result, zero(eltype(faces.area)) # a captured type is not isbits
    laws = unconnected(U_BCs)
    pair(side) = pair_work(stress, mdotf, side, cells, faces)
    boundary(f, s, i, j) =
        something(with_condition((bc, _) -> boundary_work(bc, stress, ∇U, Uf, faces, i, f, time), laws, f), z)
    surface_sum!(Phi, mesh; boundary, pair) do f, s, i, j
        o, n = s > 0 ? (i, j) : (j, i)
        s*stress.sign*((mdotf[f] >= z ? U[o] : U[n])⋅face_flux(stress, OrientedFace(faces, cells, f, Int8(1)), face_gDiff))
    end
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
# a pair: the interior-face flux, its velocity upwind by the owning face's mass flux (at zero flux the owning cell),
# so both faces of a pair use the same velocity and opposite forces
@inline function pair_work(stress, mdotf, s, cells, faces)
    F = mdotf[s.face.id]
    out = s.owning ? F >= zero(F) : -F > zero(F)
    (out ? stress.phi[own_cell(s)] : stress.phi[other_cell(s)])⋅face_flux(stress, s, cells, faces)
end
