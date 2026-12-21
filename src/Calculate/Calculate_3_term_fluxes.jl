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

Adds to the face field `flux` the face flux of the bound `term` at the current values of its field, as its
matrix balances it.

- A Laplacian `term`: interior faces with their explicit parts as last assembled (the non-orthogonal correction), the face
  pairs of the connections in `bcs`, and boundary faces by the laws of `bcs` at `time`. A lagged boundary
  value reads the cell values `previous` before the solve, and only on patches whose condition in `fixed` does
  not fix the face flux (`fixes_value`).
- A `Divergence` term: the flux times the scheme's face value on interior faces, times the face values of
  `φf` (filled by `interpolate!(φf)`) on boundary faces.
"""
function add_flux!(flux, term::Operator{F,P,S,<:Laplacian}, mesh, bcs, time; previous=nothing, fixed=()) where {F,P,S}
    (; cells, faces, face_gDiff, boundary_cellsID) = mesh
    launch!(_add_flux!, length(flux), flux, term, bcs, fixed, previous, cells, faces, face_gDiff, boundary_cellsID, time)
end

@kernel inbounds=true function _add_flux!(flux, term, bcs, fixed, previous, cells, faces, gDiff, bcells, time)
    f = @index(Global)
    if f <= length(bcells)
        _patch_flux!(bcs, flux, term, fixed, previous, cells, faces, bcells, time, f)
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

# the condition of boundary face f: a connection's parent face sets the pair, a law changes the face's flux
@inline _patch_flux!(::Tuple{}, args...) = nothing
@inline function _patch_flux!(bcs::Tuple, flux, term, fixed, previous, cells, faces, bcells, time, f)
    bc = first(bcs)
    (; start, stop) = patch_faces(bc)
    start <= f <= stop || return _patch_flux!(Base.tail(bcs), flux, term, fixed, previous, cells, faces, bcells, time, f)
    @inbounds _condition_flux!(bc, flux, term, fixed, previous, cells, faces, bcells[f], time, f, f - start + 1)
    nothing
end

@inline _condition_flux!(bc::AbstractPeriodic, flux, term, fixed, previous, cells, faces, c, time, f, i) = nothing
@inline function _condition_flux!(bc::PeriodicParent, flux, term, fixed, previous, cells, faces, c, time, f, i)
    @inbounds flux[f] += term.sign*face_flux(term, bc, cells, faces, c, f, i)
    @inbounds flux[bc.value.face_map[i]] = -flux[f]
    nothing
end
@inline function _condition_flux!(bc, flux, term, fixed, previous, cells, faces, c, time, f, i)
    face = BoundaryFace(faces, f, c, i)
    r = boundary_law(bc, face, patch_data(bc), (; time))
    @inbounds _add!(flux, f, boundary_flux(r, face, term.sign, term.flux[f], term.phi[c], previous, !_fixes_value(fixed, f)))
end

# fixes_value of the condition in `bcs` on face f; true where there is none
@inline _fixes_value(::Tuple{}, f) = true
@inline _fixes_value(bcs::Tuple, f) =
    patch_faces(first(bcs)).start <= f <= patch_faces(first(bcs)).stop ? fixes_value(first(bcs)) : _fixes_value(Base.tail(bcs), f)

function add_flux!(flux, term::Operator{F,P,S,<:Divergence}, φf) where {F,P,S}
    isempty(requires(term.type.scheme)) || throw(ArgumentError("the face flux of a $(typeof(term.type.scheme)) " *
        "divergence needs the cell gradient its matrix was assembled with"))
    m = φf.mesh
    launch!(_add_convective_flux!, length(flux), flux, term, φf.result, m.cells, m.faces, length(m.boundary_cellsID))
end

@kernel inbounds=true function _add_convective_flux!(flux, term, φf, cells, faces, n_bfaces)
    f = @index(Global)
    F = term.flux[f]
    if f <= n_bfaces
        flux[f] += F*φf[f]
    else
        P, N = faces.ownerCells[f]
        flux[f] += F*face_value(term.type.scheme, OrientedFace(faces, cells, f, Int8(1)), F, CellPair(term.phi, nothing, P, N))
    end
end
