# export correct_boundaries!
export interpolate!, interpolate_harmonic!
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
mesh and clock, whose time the time-dependent boundary values read; outside a simulation give
`mesh` (and `clock`).
"""
struct FaceView{F,R,B,M,C} <: AbstractField
    field::F
    result::R
    bcs::B
    mesh::M
    clock::C
end
FaceView(φ; region=nothing, mesh=region_mesh(region), bcs=nothing, buffer=_face_buffer(φ, mesh),
    clock=region_clock(region, mesh)) = FaceView(φ, buffer, specialise(bcs, φ, mesh), mesh, clock)
_face_buffer(::AbstractScalarField, mesh) = FaceScalarField(mesh)
_face_buffer(::VectorField, mesh) = FaceVectorField(mesh)
Adapt.adapt_structure(a::KernelView, v::FaceView) = Adapt.adapt(a, v.result)
Base.broadcastable(v::FaceView) = v.result
Base.@propagate_inbounds Base.getindex(v::FaceView, i::Integer) = v.result[i]

"""
    interpolate!(φf::FaceView)

Fills the bound face values `φf` from its cell field and boundary conditions.
"""
function interpolate!(v::FaceView)
    _face_values!(v.result, v.field, Linear(), nothing, nothing)
    boundary_values!(v.result, v.field, v.bcs, v.clock.time)
    nothing
end

# the boundary faces of φf from boundary conditions, a boundary expression or (nothing) the cell values
boundary_values!(φf, φ, ::Nothing, time) = nothing
boundary_values!(φf, φ, bcs, time) = correct_boundaries!(φf, φ, bcs, time, launch_config(φf))
function boundary_values!(φf, φ, b::Pointwise, time)
    foreach_face(φf.mesh.boundary_cellsID) do f
        @inbounds φf[f] = b[f]
    end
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
    correct_boundaries!(φf, φ, region)

Sets the boundary faces of `φf` from the boundary conditions of the field `φ` of `region` at its clock's time.
"""
function Discretise.correct_boundaries!(phif, phi, r::Region)
    name = findfirst(f -> f === phi, r.fields)
    isnothing(name) && throw(ArgumentError("correct_boundaries!: the field is none of the region's fields"))
    correct_boundaries!(phif, phi, region_boundaries(r)[name], r.clock.time, launch_config(phif))
end

## FACE VALUES OF A CONVECTION SCHEME

"""
    interpolate!(φf, φ)
    interpolate!(φf, φ, scheme, flux, bcs; grad=nothing)
    interpolate!(φf, φ, scheme, flux, bcs, time; grad=nothing)

Fills `φf` with the face values of the scalar or vector field `φ` given by the convection scheme
`scheme` (`Linear()`, `Upwind()`, `TVD(VanLeer())`, ...) for the face flux `flux` (`nothing` when
the scheme does not read it). `grad` is the cell gradient of `φ`, needed by a scheme that
`requires` it. Interior faces and the face pairs of the periodic patches in `bcs` take the
scheme's value. Boundary faces take the values of `bcs` at `time`; without `time` they take the
cell value. `interpolate!(φf, φ)` is linear, with cell values on boundary faces.
"""
interpolate!(phif, phi) = interpolate!(phif, phi, Linear(), nothing, ())

function interpolate!(phif, phi, scheme, flux, bcs; grad=nothing)
    _face_values!(phif, phi, scheme, flux, grad)
    connection_loop!(_scheme_pair!, bcs, phif, phi, scheme, flux, grad)
end

# the periodic boundary values are overwritten by the connections' values
function interpolate!(phif, phi, scheme, flux, bcs, time; grad=nothing)
    _face_values!(phif, phi, scheme, flux, grad)
    correct_boundaries!(phif, phi, bcs, time, launch_config(phif))
    connection_loop!(_scheme_pair!, bcs, phif, phi, scheme, flux, grad)
end

function _face_values!(phif, phi, scheme, flux, grad)
    isnothing(grad) && !isempty(requires(scheme)) && throw(ArgumentError(
        "$(typeof(scheme)) requires the cell gradient of the interpolated field: pass `grad`"))
    (; faces, cells) = phif.mesh
    launch!(_face_values_kernel!, length(phif), phif, phi, scheme, flux, grad, faces, cells)
end

@kernel inbounds=true function _face_values_kernel!(phif, phi, scheme, flux, grad, faces, cells)
    fID = @index(Global)
    c1, c2 = faces.ownerCells[fID]
    phif[fID] = c1 == c2 ? phi[c1] :
        face_value(scheme, OrientedFace(faces, cells, fID, 1), _face_flux(flux, fID), CellPair(phi, grad, c1, c2))
end

@inline function _scheme_pair!(fID, pfID, cID, pcID, transform, faces, cells, phif, phi, scheme, flux, grad)
    face = ConnectionFace(faces, cells, fID, cID, pcID, transform)
    phif[fID] = phif[pfID] = face_value(scheme, face, _face_flux(flux, fID), CellPair(phi, grad, cID, pcID))
end

@inline _face_flux(flux, fID) = flux[fID]
@inline _face_flux(::Nothing, fID) = nothing

## HARMONIC SCALAR INTERPOLATION

function interpolate_harmonic!(phif::FaceScalarField, phi::ScalarField)
    # Extract values arrays from scalar fields 
    vals = phi.values
    fvals = phif.values

    # Extract faces from mesh
    mesh = phif.mesh
    (; cells, faces) = mesh

    launch!(interpolate_harmonic_Scalar!, length(faces), fvals, vals, cells, faces)
end

@kernel function interpolate_harmonic_Scalar!(fvals, vals, cells, faces)
    # Define index for thread
    i = @index(Global)

    @inbounds begin
        # Deconstruct faces to use weight and ownerCells in calculations
        ownerCells = faces.ownerCells[i]

        # Calculate initial values based on index queried from ownerCells
        owner1 = ownerCells[1]
        owner2 = ownerCells[2]
        phi1 = vals[owner1]
        phi2 = vals[owner2]

        fvals[i] = 2*((phi1*phi2)/(phi1+phi2))
    end
end

# GRADIENT INTERPOLATION (from Moukalled book)

function interpolate!(
    gradf::FaceVectorField, grad::Grad, phi
    )
    (; mesh, x, y, z) = gradf
    (; cells, faces) = mesh
    (; values) = phi
    nbfaces = total_boundary_faces(mesh)
    start = nbfaces + 1
    @inbounds for fID ∈ start:length(faces)
        delta, ownerCells, e = faces.delta[fID], faces.ownerCells[fID], faces.e[fID]
        cID1 = ownerCells[1]
        cID2 = ownerCells[2]
        grad1 = grad(cID1)
        grad2 = grad(cID2)

        # get weight for current scheme
        w, df = weight(get_scheme(grad), cells, faces, fID)
        one_minus_weight = one(w) - w
        # calculate interpolated value
        grad_ave = w*grad1 + one_minus_weight*grad2

        # correct interpolation
        grad_corr = grad_ave + ((values[cID2] - values[cID1])/delta - (grad_ave⋅e))*e
        x[fID] = grad_corr[1]
        y[fID] = grad_corr[2]
        z[fID] = grad_corr[3]
    end
end

function weight(::Type{Linear}, cells, faces, fi)
    ownerCells, centre = faces.ownerCells[fi], faces.centre[fi]
    cID1 = ownerCells[1]
    cID2 = ownerCells[2]
    c1 = cells.centre[cID1]
    c2 = cells.centre[cID2]
    c1_f = centre - c1
    c1_c2 = c2 - c1
    q = (c1_f⋅c1_c2)/(c1_c2⋅c1_c2)
    f_prime = c1 - q*(c1 - c2)
    w = norm(c2 - f_prime)/norm(c2 - c1)
    df = centre - f_prime
    return w, df
end
