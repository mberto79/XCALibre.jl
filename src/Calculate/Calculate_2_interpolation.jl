# export correct_boundaries!
export interpolate!, Harmonic, Weighted, face_flux!, flux!
export FaceView, BoundaryCell

## BOUND FACE VALUES

"""
    FaceView(φ; region, bcs=nothing, buffer)
    FaceView(φ; mesh, clock=Clock(F), kwargs...)

The face values of the cell field `φ`, bound to the boundary conditions `bcs` (often those of
another field, e.g. `bcs=boundaries.U` for `Hv`): `interpolate!(φf)` fills `φf.result` with the
linear interpolation and then the boundary values. `bcs` may instead be a `Pointwise` expression of face
values, which the boundary faces take. Without `bcs` boundary faces take the cell value.
`buffer` is the face field written (a new one if not given). With `region=` it takes the region's
mesh and clock, whose time the time-dependent boundary values read, and for a vector its `frame_flux`, which
`flux!` subtracts; outside a simulation give `mesh` (and `clock`).
"""
struct FaceView{F,R,M,C,FR} <: AbstractField
    field::F
    result::R
    bcs # untyped, as Configuration.boundaries
    mesh::M
    clock::C
    frame::FR
end
FaceView(φ; region=nothing, mesh=region_mesh(region), bcs=nothing, buffer=_face_buffer(φ, mesh),
    clock=region_clock(region, mesh)) = FaceView(φ, buffer, specialise(bcs, φ, mesh), mesh, clock, _frame(φ, region))
_frame(::VectorField, region) = frame_flux(region)
_frame(φ, region) = nothing
_face_buffer(::AbstractScalarField, mesh) = FaceScalarField(mesh)
_face_buffer(::VectorField, mesh) = FaceVectorField(mesh)
_face_buffer(W::StateField, mesh) = StateField(map(f -> _face_buffer(f, mesh), W.fields))

# cell and face values like φ written and read inside one call (`grad!`, `flux!`): the region's pooled fields of their kind
cell_work(region, φ) = pooled(() -> zero(φ), region, (cell_work, field_kind(φ)))
face_work(region, φ, mesh=region_mesh(region)) = pooled(() -> _face_buffer(φ, mesh), region, (face_work, field_kind(φ)))
Adapt.adapt_structure(a::KernelView, v::FaceView) = Adapt.adapt(a, v.result)
Base.broadcastable(v::FaceView) = v.result
Base.@propagate_inbounds Base.getindex(v::FaceView, i::Integer) = v.result[i]

"""
    interpolate!(φf::FaceView)

Fills the bound face values `φf` from its cell field and boundary conditions.
"""
interpolate!(v::FaceView) = interpolate!(v.mesh, v.result, v.field, v.bcs, v.clock.time)
refresh!(v::FaceView) = interpolate!(v)
FaceJump(v::FaceView) = FaceJump(v.field, v.result, v)

Discretise.cell_values!(v::FaceView) = cell_values!(v.mesh, v.field, v.bcs)

# the boundary faces of φf from a boundary expression, or left as they are (nothing); a pair takes its interior value
Discretise.correct_boundaries!(mesh, φf, φ, ::Nothing, time) =
    isempty(mesh.connections) ? nothing : correct_boundaries!(mesh, φf, φ, (), time)
function Discretise.correct_boundaries!(mesh, φf, φ, b::Pointwise, time)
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

"""
    correct_boundaries!(region, φf, φ)

Sets the boundary faces of `φf` from the boundary conditions of the field `φ` of `region` at its clock's time.
"""
function Discretise.correct_boundaries!(r::Region, phif, phi)
    name = findfirst(f -> f === phi, r.fields)
    isnothing(name) && throw(ArgumentError("correct_boundaries!: the field is none of the region's fields"))
    correct_boundaries!(mesh(r), phif, phi, region_boundaries(r)[name], r.clock.time)
end

## FACE VALUES OF A CONVECTION SCHEME

"""
    interpolate!(region, φf, φ, scheme=Linear(), flux=nothing; grad=nothing)

The face values `φf` of the cell field `φ` of `region` by `scheme`: a convection scheme (`Upwind()`, `TVD(VanLeer())`, ...) for the
face flux `flux`, or a mean of the two cells (`Linear()`, [`Harmonic`](@ref), [`Weighted`](@ref)). The boundary faces take the
conditions of `φ` at the time of the region, or the cell value where it has none. `grad` is the cell gradient of `φ`, for a scheme that
`requires` it.
"""
interpolate!(r::Region, φf::ConstantScalar, φ::ConstantScalar, args...) = nothing # set at bind
function interpolate!(r::Region, φf, φ, scheme=Linear(), flux=nothing; grad=nothing)
    name, bcs = findfirst(f -> f === φ, r.fields), region_boundaries(r)
    given = isnothing(name) || isnothing(bcs) ? nothing : get(bcs, name, nothing)
    isnothing(given) ? interpolate!(mesh(r), φf, φ, scheme, flux; grad) : interpolate!(mesh(r), φf, φ, scheme, flux, given, r.clock.time; grad)
end

"""
    interpolate!(mesh, φf, φ)
    interpolate!(mesh, φf, φ, bcs, time)
    interpolate!(mesh, φf, φ, scheme, flux=nothing; grad=nothing)
    interpolate!(mesh, φf, φ, scheme, flux, bcs, time; grad=nothing)

Fills `φf` on `mesh` with the face values of the scalar or vector field `φ` given by the convection scheme
`scheme` (`Linear()`, `Upwind()`, `TVD(VanLeer())`, ...) for the face flux `flux` (`nothing` when
the scheme does not read it). `grad` is the cell gradient of `φ`, needed by a scheme that
`requires` it. Interior faces and the face pairs of `mesh.connections` take the scheme's value. Boundary
faces take the values of `bcs` at `time`, or the cell value without them. Without a scheme it is linear.
"""
interpolate!(mesh::AbstractMesh, phif, phi) = interpolate!(mesh, phif, phi, Linear(), nothing)
function interpolate!(mesh::AbstractMesh, phif, phi, bcs::Union{Tuple,Nothing,Pointwise}, time)
    _face_values!(mesh, phif, phi, Linear(), nothing, nothing)
    correct_boundaries!(mesh, phif, phi, bcs, time)
end
# the face value of a constant is the constant, set at bind
interpolate!(mesh::AbstractMesh, phif::ConstantScalar, phi::ConstantScalar) = nothing

function interpolate!(mesh::AbstractMesh, phif, phi, scheme, flux=nothing; grad=nothing)
    _face_values!(mesh, phif, phi, scheme, flux, grad)
    connection_loop!(_scheme_pair!, mesh, phif, phi, scheme, flux, grad)
end

# the pairs take the scheme's value in place of the linear one of `correct_boundaries!`
function interpolate!(mesh::AbstractMesh, phif, phi, scheme, flux, bcs, time; grad=nothing)
    _face_values!(mesh, phif, phi, scheme, flux, grad)
    correct_boundaries!(mesh, phif, phi, bcs, time)
    connection_loop!(_scheme_pair!, mesh, phif, phi, scheme, flux, grad)
end

function _face_values!(mesh, phif, phi, scheme, flux, grad)
    isnothing(grad) && !isempty(requires(scheme)) && throw(ArgumentError(
        "$(typeof(scheme)) requires the cell gradient of the interpolated field: pass `grad`"))
    (; faces, cells) = mesh
    read_ghosts!(mesh, phi)
    launch!(_interpolate_faces!, length(faces), phif, phi, scheme, flux, grad, faces, cells)
end

@kernel inbounds=true function _interpolate_faces!(phif, phi, scheme, flux, grad, faces, cells) # one field or a tuple
    fID = @index(Global)
    c1, c2 = faces.ownerCells[fID]
    face = OrientedFace(faces, cells, fID, 1)
    _store!(phif, fID, c1 == c2 ? _value(phi, c1) : _each(φ -> face_value(scheme, face, _face_flux(flux, fID), CellPair(φ, grad, c1, c2)), phi))
end

@inline _scheme_pair!(face, phif, phi, scheme, flux, grad) =
    _both_faces!(phif, face, face_value(scheme, face, _face_flux(flux, face.id), CellPair(phi, grad, face.P, face.N)))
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
Discretise.requires(::Union{Harmonic,Weighted}) = ()
@inline Discretise.face_value(::Harmonic, face, flux, c) = (a = c.φ_owner; b = c.φ_neighbour; w = face.weight; (a*b)/(w*a + (1 - w)*b))
@inline function Discretise.face_value(s::Weighted, face, flux, c)
    wP, wN = s.weight[face.P], s.weight[face.N]
    (wP*c.φ_owner + wN*c.φ_neighbour)/(wP + wN + eps(typeof(wP)))
end

# NEW SECTION: the flux of face values

"""
    flux!(ϕ, φf::FaceView[, rhof])

The face flux `ϕ = φf⋅S_f` of the bound face values (times `rhof` when given), in one loop: of `φf.result` only the
boundary faces are filled. A reader of the others calls `interpolate!(φf)`.
"""
function flux!(ϕ::FaceScalarField, v::FaceView, rhof=nothing)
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
