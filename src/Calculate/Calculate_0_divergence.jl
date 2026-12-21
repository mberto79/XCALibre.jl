export Div
export div!

"""
    Div(flux; mesh, result=ScalarField(mesh))

The divergence of the face field `flux` (a face flux, or face vectors dotted with the face area),
bound to its result: `div!(d)` computes `d.result` = Σ_f flux_f / V (or Σ_f flux_f⋅S_f / V).
`result` may be an existing cell field the caller reads.
"""
struct Div{F,R,M} <: AbstractField
    flux::F
    result::R
    mesh::M
end
Div(flux; mesh, result=ScalarField(mesh)) = Div(flux, result, mesh)
Adapt.adapt_structure(a::KernelView, d::Div) = Adapt.adapt(a, d.result)
Base.broadcastable(d::Div) = d.result
Base.@propagate_inbounds Base.getindex(d::Div, i::Integer) = d.result[i]

"""
    div!(d::Div)

Computes the bound divergence `d` from its face field. There is no halo exchange.
"""
div!(d::Div) = (_div!(d.result, d.flux, d.mesh); nothing)

# a face operation reading a divergence first gives its ghost cells their owners' values (div! fills owned cells only)
read_ghosts!(mesh, d::Div) = exchange!(mesh, d.result)
read_ghosts!(mesh, p::Pointwise) = foreach(a -> read_ghosts!(mesh, a), p.fields)
read_ghosts!(mesh, x) = nothing

# Σ_f s ψ_f / V over the faces of each cell (ψ_f⋅S_f for face vectors)
function _div!(φ, ψf, mesh)
    (; face_area, face_normal) = mesh
    surface_sum!((f, s, i, j) -> s*surface_flux(ψf, f, face_area, face_normal), φ, mesh)
    V = mesh.cells.volume
    @. φ = φ/V
end
@inline surface_flux(ψf::FaceScalarField, f, area, normal) = ψf[f]
@inline surface_flux(ψf::FaceVectorField, f, area, normal) = ψf[f]⋅(area[f]*normal[f])

# NEW SECTION: viscous work

"""
    viscous_work!(mesh, Phi, stress, gradU, Uf, mdotf, U_BCs, time)

Viscous work ∇·(τ·U) per cell as Σ_f U_f⋅F_f/V, `F_f` the face flux of `stress`, the momentum stress term as the
momentum equation binds it (`bind_term`), and `U_f` upwinded by `mdotf`. Boundary faces use the velocity condition's
`boundary_gradient` at `time`, periodic faces the interior-face flux of the pair; slip, symmetry and empty faces do
no work.
"""
function viscous_work!(mesh, Phi::ScalarField, stress, gradU, Uf, mdotf, U_BCs, time)
    (; cells, faces, face_gDiff, boundary_cellsID, connections) = mesh
    U, ∇U, z = stress.phi, gradU.result, zero(eltype(faces.area)) # a captured type is not isbits
    boundary(f, s, i, j) = is_paired(connections.pair, f) ?
        pair_work(stress, mdotf, pair_side(connections, faces, cells, boundary_cellsID, f), cells, faces) :
        something(on_patch((bc, k) -> boundary_work(bc, stress, ∇U, Uf, mdotf, cells, faces, i, f, k, time), U_BCs, f), z)
    surface_sum!(Phi, mesh; boundary) do f, s, i, j
        o, n = s > 0 ? (i, j) : (j, i)
        s*((mdotf[f] >= z ? U[o] : U[n])⋅face_flux(stress, cells, faces, face_gDiff, f))
    end
    V = cells.volume
    @. Phi = Phi/V
    nothing
end

# U_f⋅F_f A_f through boundary face f of cell c by the velocity condition of its patch (k the face of the patch);
# slip, symmetry and empty faces do no work
@inline boundary_work(::Union{Slip,Symmetry,Empty,Periodic}, stress, ∇U, Uf, mdotf, cells, faces, c, f, k, time) =
    zero(eltype(faces.area))
@inline boundary_work(bc, stress, ∇U, Uf, mdotf, cells, faces, c, f, k, time) =
    (Uf[f]⋅(stress.flux[f]*boundary_stress(bc, stress.phi[c], ∇U[c], faces, f, time)))*faces.area[f]
# a pair: the interior-face flux, its velocity upwind by the owning face's mass flux (at zero flux the owning cell),
# so both faces of a pair use the same velocity and opposite forces
@inline function pair_work(stress, mdotf, s, cells, faces)
    F = mdotf[s.face.id]
    out = s.owning ? F >= zero(F) : -F > zero(F)
    (out ? stress.phi[own_cell(s)] : stress.phi[other_cell(s)])⋅face_flux(stress, s, cells, faces)
end
