export NormalGradient, add_flux!

# NEW SECTION: normal gradient

"""
    NormalGradient(φf::FaceView)

`(φ_N - φ_P) gDiff`, `|S_f|` times the normal derivative of `φ` at each face along the cell centres: interior
faces from their two cells, boundary faces from the face values of `φf` (filled by `interpolate!(φf)`). Lazy.
"""
struct NormalGradient{F,FF,O,G,I} <: AbstractScalarField
    field::F
    faces::FF
    owners::O
    gDiff::G
    n_bfaces::I
end
NormalGradient(v::FaceView) = (m = v.mesh; NormalGradient(v.field, v.result, m.faces.ownerCells, m.face_gDiff, length(m.boundary_cellsID)))
Adapt.@adapt_structure NormalGradient
Base.@propagate_inbounds function Base.getindex(g::NormalGradient, f::Integer)
    P, N = g.owners[f]
    (f <= g.n_bfaces ? g.faces[f] - g.field[P] : g.field[N] - g.field[P])*g.gDiff[f]
end
Base.length(g::NormalGradient) = length(g.gDiff)

# NEW SECTION: face flux of a bound term

"""
    add_flux!(flux, term, mesh, bcs, time; previous=nothing, fixed=())
    add_flux!(flux, term, φf)

Adds to the face field `flux` the face flux of the bound `term` at the current values of its field, sign included,
as its matrix balances it: per cell, Σ_f of the outward fluxes is the row's `A φ - b`.

- A Laplacian `term`: interior faces with their explicit parts as last assembled (the non-orthogonal correction), the face
  pairs of the connections in `bcs`, and boundary faces by the laws of `bcs` at `time`. A lagged boundary
  value reads the cell values `previous` before the solve, and only on patches whose condition in `fixed` does
  not fix the face flux (`fixes_value`).
- A `Divergence` term: the flux times the scheme's face value on interior faces and the connections of `φf`'s
  conditions, times the face values of `φf` (filled by `interpolate!(φf)`) on other boundary faces.
"""
function add_flux!(flux, term::Operator{F,P,S,<:Laplacian}, mesh, bcs, time; previous=nothing, fixed=()) where {F,P,S}
    (; cells, faces, face_gDiff, boundary_cellsID) = mesh
    launch!(_add_flux!, length(flux), flux, term, bcs, mesh.connections, fixed, previous, cells, faces, face_gDiff,
        boundary_cellsID, time)
end

@kernel inbounds=true function _add_flux!(flux, term, bcs, connections, fixed, previous, cells, faces, gDiff, bcells, time)
    f = @index(Global)
    if f <= length(bcells)
        c = bcells[f]
        is_paired(connections.pair, f) ? add_pair_flux!(flux, term, connections, cells, faces, bcells, f) :
        on_patch(bcs, f) do bc, i
            _face_flux!(bc, flux, term, cells, faces, c, f, i) do bc
                face = BoundaryFace(faces, f, c, i)
                r = boundary_law(bc, face, patch_data(bc), (; time))
                boundary_flux(r, face, term.sign, term.flux[f], term.phi[c], previous, !_fixes_value(fixed, f))
            end
        end
    else
        P, N = faces.ownerCells[f]
        σ = term.sign
        flux[f] += σ*(term.flux[f]*gDiff[f]*(term.phi[N] - term.phi[P]))
        _add!(flux, f, _times(σ, _assembled_sum(term.grad, term, cells, faces, f)))
    end
end
@inline _add!(flux, f, ::Nothing) = nothing
@inline _add!(flux, f, v) = (@inbounds flux[f] += v; nothing)
@inline _times(σ, ::Nothing) = nothing
@inline _times(σ, v) = σ*v

# g(bc, i) for the condition in `bcs` whose patch holds boundary face f, i the face's index in the patch
@inline on_patch(g, ::Tuple{}, f) = nothing
@inline function on_patch(g, bcs::Tuple, f)
    (; start, stop) = patch_faces(first(bcs))
    start <= f <= stop ? g(first(bcs), f - start + 1) : on_patch(g, Base.tail(bcs), f)
end

# `law(bc)`, the face's flux or nothing; a connected patch's faces take their pair's flux (add_pair_flux!)
@inline _face_flux!(law, bc::Periodic, flux, term, cells, faces, c, f, i) = nothing
@inline _face_flux!(law, bc, flux, term, cells, faces, c, f, i) = _add!(flux, f, law(bc))

# fixes_value of the condition in `bcs` on face f; true where there is none
@inline _fixes_value(bcs, f) = something(on_patch((bc, _) -> fixes_value(bc), bcs, f), true)

function add_flux!(flux, term::Operator{F,P,S,<:Divergence}, φf) where {F,P,S}
    isempty(requires(term.type.scheme)) || throw(ArgumentError("the face flux of a $(typeof(term.type.scheme)) " *
        "divergence needs the cell gradient its matrix was assembled with"))
    isnothing(φf.bcs) && throw(ArgumentError("add_flux! of a divergence needs the face values bound with their conditions"))
    m = φf.mesh
    launch!(_add_convective_flux!, length(flux), flux, term, φf.result, φf.bcs, m.connections, m.cells, m.faces,
        m.boundary_cellsID)
end

@kernel inbounds=true function _add_convective_flux!(flux, term, φf, bcs, connections, cells, faces, bcells)
    f = @index(Global)
    F = term.flux[f]
    σF = term.sign*F
    if f <= length(bcells)
        is_paired(connections.pair, f) ? add_pair_flux!(flux, term, connections, cells, faces, bcells, f) :
        on_patch(bcs, f) do bc, i
            _face_flux!(_ -> σF*φf[f], bc, flux, term, cells, faces, bcells[f], f, i)
        end
    else
        P, N = faces.ownerCells[f]
        flux[f] += σF*convected_value(term, cells, faces, f, P, N)
    end
end

# the scheme's face value of the field of the divergence `term` at interior face f of owner P and neighbour N, or at `face`
@inline convected_value(term, cells, faces, f, P, N) = convected_value(term, OrientedFace(faces, cells, f, Int8(1)))
@inline convected_value(term, face) =
    face_value(term.type.scheme, face, term.flux[face.id], CellPair(term.phi, nothing, face.P, face.N))
