# export correct_boundaries!
export interpolate!, Harmonic, Weighted, Smallest, face_flux!, flux!
export FaceView, BoundaryCell, boundary_values!

## BOUND FACE VALUES

"""
    FaceView(φ, scheme=Linear(); region, bcs=nothing, flux=nothing, grad=nothing, buffer)
    FaceView(φ, scheme; mesh, clock=Clock(F), kwargs...)

The face values of the cell field `φ`: `interpolate!(φf)` fills `φf.result`. All they need is given once, here:

- `scheme`: of the two cells (`Linear()`, `Midpoint()`, [`Harmonic`](@ref), [`Weighted`](@ref), [`Smallest`](@ref)) or a convection scheme (`Upwind()`,
  `TVD(VanLeer())`, ...) for the face flux `flux`; `grad` is the bound gradient of `φ` for a scheme that `requires` it, refreshed
  before it is read.
- `bcs`: the boundary conditions, often those of another field (`bcs=boundaries.U` for `Hv`), or a `Formula` expression or a
  constant field the boundary faces take. Without `bcs` boundary faces take the cell value.
- `buffer`: the face field written (a new one if not given).

With `region=` it takes the region's mesh and clock, whose time the time-dependent boundary values read, and for a vector its
`frame_flux`, which `flux!` subtracts; outside a simulation give `mesh` (and `clock`).
"""
struct FaceView{S,F,R,Q,G,M,C,FR} <: AbstractField
    scheme::S
    field::F
    result::R
    flux::Q
    grad::G
    bcs # untyped, as Configuration.boundaries
    mesh::M
    clock::C
    frame::FR
end
function FaceView(φ, scheme=Linear(); region=nothing, mesh=region_mesh(region), bcs=nothing, flux=nothing, grad=nothing,
        buffer=_face_buffer(φ, mesh), clock=region_clock(region, mesh))
    isnothing(grad) && !isempty(requires(scheme)) && throw(ArgumentError(
        "$(typeof(scheme)) requires the cell gradient of the interpolated field: give `grad`"))
    FaceView(scheme, φ, buffer, flux, grad, specialise(bcs, φ, mesh), mesh, clock, _frame(φ, region))
end
_frame(::VectorField, region) = frame_flux(region)
_frame(φ, region) = nothing
_face_buffer(::AbstractScalarField, mesh) = FaceScalarField(mesh)
_face_buffer(::VectorField, mesh) = FaceVectorField(mesh)
_face_buffer(φ::Grad, mesh) = _face_buffer(φ.result, mesh)
_face_buffer(φ::Formula, mesh) = value_like(φ) isa Number ? FaceScalarField(mesh) : FaceVectorField(mesh)
_face_buffer(W::StateField, mesh) = StateField(map(f -> _face_buffer(f, mesh), W.fields))

# cell and face values like φ written and read inside one call (`grad!`, `flux!`): the region's pooled fields of their kind
cell_work(region, φ) = pooled(() -> zero(φ), region, (cell_work, field_kind(φ)))
Fields.field_kind(φ::Formula) = value_like(φ) isa Number ? (:ScalarField, 1) : (:VectorField, 3)
face_work(region, φ, mesh=region_mesh(region)) = pooled(() -> _face_buffer(φ, mesh), region, (face_work, field_kind(φ)))
Adapt.adapt_structure(a::KernelView, v::FaceView) = Adapt.adapt(a, v.result)
its_values(v::FaceView) = v.result
value_type(v::FaceView) = value_type(v.result)
Base.length(v::FaceView) = length(v.result)
Base.@propagate_inbounds Base.getindex(v::FaceView, i::Integer) = v.result[i]

"""
    interpolate!(φf::FaceView)

Fills the bound face values `φf` from its cell field, scheme and boundary conditions.
"""
interpolate!(v::FaceView{<:Any,<:ConstantScalar,<:ConstantScalar}) = nothing # one value, set when it was made
function interpolate!((; mesh, result, field, scheme, flux, grad, bcs, clock)::FaceView)
    grad isa Grad && refresh!(grad) # a field given as the gradient is read as it is
    face_values!(mesh, result, field, bcs, clock.time, scheme, flux; grad)
    made!(result)
end
refresh!(v::FaceView) = interpolate!(v)

"""
    boundary_values!(φf::FaceView)
    boundary_values!(φf::FaceView, patch)

Sets the boundary faces of the bound face values `φf` alone, or those of `patch`, from the boundary conditions.
"""
boundary_values!(v::FaceView) = correct_boundaries!(v.mesh, v.result, v.field, v.bcs, v.clock.time; foot=foot_of(v))
boundary_values!(v::FaceView, patch::Symbol) = _patch_values!(v, v.bcs, patch)
_patch_values!(v, bcs, patch) = interpolate!(v)
function _patch_values!(v, bcs::Tuple, patch)
    k = boundary_index(v.mesh.boundaries, patch)
    of_patch = filter(bc -> patch_index(bc) == k, unconnected(bcs)) # none on a connection, whose faces are interior ones
    isempty(of_patch) ? interpolate!(v) : patch_face_values!(v.mesh, v.result, v.field, of_patch, v.clock.time; foot=foot_of(v))
end
# a formula, and what else is read where it stands
boundary_values!(p::Formula, patch) = foreach(φ -> boundary_values!(φ, patch), p.fields)
boundary_values!(v::FaceView, patches::Tuple) = foreach(p -> boundary_values!(v, p), patches)
boundary_values!(φ, patch) = refresh!(φ)
refresh!(p::Formula) = foreach(refresh!, p.fields)
refresh!(φ) = nothing

# the boundary values of a field derived from a solved one, T of the enthalpy: value(φ_f, cell) of those of `solved`
struct FromSolved{V,F}
    solved::V
    value::F
end
specialise(b::FromSolved, φ, mesh, name=:field) = b
_unfitted_faces(::Union{Nothing,FromSolved}, mesh) = ()
function Discretise.correct_boundaries!(mesh, φf, φ, b::FromSolved, time; foot=nothing)
    boundary_values!(b.solved)
    (; value, solved), cells = b, mesh.boundary_cellsID
    ef = solved.result
    foreach_face(f -> (@inbounds φf[f] = value(ef[f], cells[f])), cells)
    correct_boundaries!(mesh, φf, φ, nothing, time)
end
FaceJump(v::FaceView) = FaceJump(v.field, v.result, v; laws=PatchLaws(v.bcs, v.clock))

Discretise.cell_values!(v::FaceView) = cell_values!(v.mesh, v.field, v.bcs, v.clock.time)

# the boundary faces of φf from a boundary expression, or left as they are (nothing); a pair takes its interior value
Discretise.correct_boundaries!(mesh, φf, φ, ::Nothing, time; foot=nothing) =
    isempty(mesh.connections) ? nothing : correct_boundaries!(mesh, φf, φ, (), time)
function Discretise.correct_boundaries!(mesh, φf, φ, b::Union{Formula,ConstantScalar,ConstantVector,FaceScalarField,FaceVectorField}, time; foot=nothing)
    foreach_face(mesh.boundary_cellsID) do f
        @inbounds φf[f] = b[f]
    end
    correct_boundaries!(mesh, φf, φ, nothing, time)
end

"""
    BoundaryCell(φ, mesh)

The value of the cell field `φ` in the cell of each boundary face, indexed by boundary face.
"""
struct BoundaryCell{F,C} <: AbstractScalarField
    field::F
    cells::C
end
Adapt.@adapt_structure BoundaryCell
BoundaryCell(φ, mesh::AbstractMesh) = BoundaryCell(φ, mesh.boundary_cellsID)
Base.@propagate_inbounds Base.getindex(b::BoundaryCell, f::Integer) = b.field[b.cells[f]]
Base.length(b::BoundaryCell) = length(b.cells)
value_type(b::BoundaryCell) = value_type(b.field)

## FACE VALUES BY A SCHEME

# φf of the scalar or vector field φ, or of a tuple of them: `scheme` between two cells and on connections, `bcs` at `time` on the boundary, or the
# cell value without them
function face_values!(mesh, phif, phi, bcs, time, scheme=Linear(), flux=nothing; grad=nothing)
    _face_values!(mesh, phif, phi, scheme, flux, grad)
    correct_boundaries!(mesh, phif, phi, bcs, time; foot=foot_of(scheme, flux, grad))
    scheme isa Linear || connection_loop!(_scheme_pair!, mesh, phif, phi, scheme, flux, grad) # those of `correct_boundaries!` are linear
end

# what a flux carries through a boundary face takes the gradient that its scheme takes between two cells
foot_of(scheme, ::Nothing, grad) = nothing
foot_of(scheme, flux, grad) = CellGradient() ∈ requires(scheme) ? grad : Discretise.CellAlone()
foot_of(v::FaceView) = foot_of(v.scheme, v.flux, v.grad)

# the boundary faces of φf alone, linear on connections
function patch_values!(mesh, φf, φ, bcs, time; foot=nothing)
    cells = mesh.boundary_cellsID
    foreach_face(f -> (@inbounds φf[f] = φ[cells[f]]; nothing), cells)
    correct_boundaries!(mesh, φf, φ, bcs, time; foot)
end
# those that the framework keeps for a field of the region are made only where they are not current
kept_patch_values!(mesh, φf, φ, bcs, time) = (m = Fields.maker(φf); isnothing(m) ? patch_values!(mesh, φf, φ, bcs, time) : current!(m))

# `from`: the first faces left out, those of the boundary
function _face_values!(mesh, phif, phi, scheme, flux, grad; from=0)
    (; faces, cells) = mesh
    read_ghosts!(mesh, phi)
    read_ghosts!(mesh, scheme)
    launch!(_interpolate_faces!, length(faces) - from, phif, phi, scheme, flux, grad, faces, cells, from)
end

@kernel inbounds=true function _interpolate_faces!(phif, phi, scheme, flux, grad, faces, cells, from) # one field or a tuple
    i = @index(Global)
    fID = i + from
    c1, c2 = faces.ownerCells[fID]
    face = OrientedFace(faces, cells, fID, 1)
    _store!(phif, fID, c1 == c2 ? _value(phi, c1) : _each(φ -> face_value(scheme, face, _face_flux(flux, fID), CellPair(φ, grad, c1, c2)), phi))
end

@inline _scheme_pair!(face, phif, phi, scheme, flux, grad) =
    _both_faces!(phif, face, face_value(scheme, face, _face_flux(flux, face.id), CellPair(phi, grad, face.P, face.N)))
# the index of the partner face stores the value in the axes there
@inline _both_faces!(φf, face, v) = (φf[face.id] = v; φf[face.partner] = v; nothing)

"""
    interior_face_values!(f, mesh, φf)

Sets `φf` on each face between two cells of `mesh` to `f(face, fID, P, N)`: `face` the face oriented from its owner `P`
to `N`, or the pair of a connection, whose two faces take the value. Other boundary faces are left as they are.
"""
function interior_face_values!(f::F, mesh, φf) where F
    (; faces, cells, boundary_cellsID) = mesh
    nb = length(boundary_cellsID)
    launch!(_interior_face_values!, length(faces) - nb, f, φf, faces, cells, nb)
    connection_loop!(_pair_face_values!, mesh, φf, f)
end
@inline _pair_face_values!(face, φf, f) = _both_faces!(φf, face, f(face, face.id, face.P, face.N))

@kernel inbounds=true function _interior_face_values!(f, φf, faces, cells, nb)
    i = @index(Global)
    fID = i + nb
    P, N = faces.ownerCells[fID]
    φf[fID] = f(OrientedFace(faces, cells, fID, Int8(1)), fID, P, N)
end

@inline _face_flux(flux, fID) = flux[fID]
@inline _face_flux(::Nothing, fID) = nothing

## MEANS OF TWO CELLS

"""
    Harmonic()

The harmonic mean of two cells over their distances to the face, the conductivity of two layers in series.
"""
struct Harmonic end

"""
    Weighted(w)

The mean of two cells with the cell weights `w`, `(w_P φ_P + w_N φ_N)/(w_P + w_N)`; zero where the weights vanish.
"""
struct Weighted{W}
    weight::W
end
Adapt.@adapt_structure Weighted
read_ghosts!(mesh, s::Weighted) = read_ghosts!(mesh, s.weight)
"""
    Smallest()

The smaller value of the two cells.
"""
struct Smallest end
Discretise.requires(::Union{Harmonic,Weighted,Smallest,Midpoint}) = ()
@inline Discretise.face_value(::Midpoint, face, flux, c) = (c.φ_owner + c.φ_neighbour)/2
@inline Discretise.face_value(::Smallest, face, flux, c) = min(c.φ_owner, c.φ_neighbour)
@inline function Discretise.face_value(::Harmonic, face, flux, c)
    a, b, w = c.φ_owner, c.φ_neighbour, face.weight
    d = w*a + (1 - w)*b
    iszero(d) ? zero(d) : a*b/d # two insulators
end
@inline function Discretise.face_value(s::Weighted, face, flux, c)
    wP, wN = s.weight[face.P], s.weight[face.N]
    (wP*c.φ_owner + wN*c.φ_neighbour)/(wP + wN + eps(typeof(wP)))
end

# NEW SECTION: the flux of face values

"""
    flux!(ϕ, φf::FaceView[, rhof])

The face flux `ϕ = φf⋅S_f` of the bound face values (times `rhof` when given), in one loop: of `φf.result` only the
boundary faces are filled for a linear scheme. A reader of the others calls `interpolate!(φf)`.
"""
flux!(ϕ::FaceScalarField, v::FaceView, rhof=nothing) = (interpolate!(v); _flux!(ϕ, v, rhof))
_flux!(ϕ, (; mesh, result, frame)::FaceView, rhof) = flux!(mesh, ϕ, result, rhof, frame)
function flux!(ϕ::FaceScalarField, v::FaceView{Linear}, rhof=nothing)
    (; mesh, field, result, bcs, clock, frame) = v
    (; faces, cells, boundary_cellsID) = mesh
    foreach_face(f -> (@inbounds result[f] = field[boundary_cellsID[f]]; nothing), boundary_cellsID)
    correct_boundaries!(mesh, result, field, bcs, clock.time)
    read_ghosts!(mesh, field)
    nb = length(boundary_cellsID)
    foreach_face(ϕ) do f
        @inbounds begin
            face = OrientedFace(faces, cells, f, Int8(1))
            φf = f <= nb ? result[f] : face_value(Linear(), face, nothing, CellPair(field, nothing, face.P, face.N))
            ϕ[f] = _times(_relative(φf ⋅ (face.area*face.normal), frame, f), rhof, f)
        end
    end
end

# (ψ_f⋅S_f - frame_f) ρ_f: relative to the frame flux when given, times ρ_f when given
function flux!(mesh::AbstractMesh, phif::FaceScalarField, psif::FaceVectorField, rhof=nothing, frame=nothing)
    (; face_area, face_normal) = mesh
    v = phif.values
    foreach_face(phif) do i
        @inbounds v[i] = _times(_relative(psif[i] ⋅ (face_area[i]*face_normal[i]), frame, i), rhof, i)
    end
end
@inline _relative(ϕ, ::Nothing, i) = ϕ
Base.@propagate_inbounds _relative(ϕ, frame, i) = ϕ - frame[i]
@inline _times(ϕ, ::Nothing, i) = ϕ
Base.@propagate_inbounds _times(ϕ, rhof, i) = ϕ*rhof[i]

# NEW SECTION: the flux of a velocity given pointwise

"""
    face_flux!(ϕ, mesh, u, selected=Returns(true))

The face flux `ϕ_f = u(x_f)⋅S_f` of the velocity `u(x)` given at any point (a rigid motion), on the faces `f` of `mesh`
where `selected(f)`; the others keep their values.
"""
function face_flux!(ϕ::FaceScalarField, mesh::AbstractMesh, u, selected=Returns(true))
    (; face_centre, face_area, face_normal) = mesh
    v = ϕ.values
    foreach_face(ϕ) do f
        @inbounds selected(f) && (v[f] = u(face_centre[f]) ⋅ (face_area[f]*face_normal[f]))
    end
end
