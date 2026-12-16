export Grad, Prefilled
export grad!, current!, source!
export get_scheme

"""
    Grad(φ; region, scheme=Gauss(), limiter=NoLimiter(), bcs, buffer, raw=nothing)
    Grad(φ; mesh, clock=Clock(F), kwargs...)

The gradient of the cell field `φ`, bound to its scheme, limiter and boundary conditions: `grad!(∇φ)`
computes and limits it. A raw gradient has `limiter=NoLimiter()`; a limited gradient bound over the
raw gradient `raw` of the same field limits a copy of it, so both are computed once. `buffer` is the
face field the boundary values are written to (a new one if not given); with `bcs=Prefilled()` the
caller fills it and `grad!` uses it as it is. With `region=` (inside a simulation) the gradient takes
the region's mesh and clock, whose time the time-dependent boundary values read, and its mesh-derived
data is refreshed by `update_geometry!`; outside one give `mesh` (and `clock`). `∇φ.result` holds the
gradient. Inside a region the gradient records when it was computed, so `current!` skips it while current.
"""
struct Grad{S<:AbstractScheme,F,R,I,M,L,B,FB,W,C,G,T} <: AbstractField
    field::F
    result::R
    correctors::I
    mesh::M
    limiter::L
    bcs::B
    buffer::FB
    work::W
    clock::C
    raw::G
    stamp::T
end
function Adapt.adapt_structure(to, g::Grad{S}) where {S}
    a(x) = Adapt.adapt_structure(to, x)
    args = (a(g.field), a(g.result), a(g.correctors), a(g.mesh), a(g.limiter), a(g.bcs), a(g.buffer),
        a(g.work), g.clock, a(g.raw), g.stamp)
    Grad{S,map(typeof, args)...}(args...)
end
Adapt.adapt_structure(a::KernelView, g::Grad) = Adapt.adapt(a, g.result)
Base.broadcastable(g::Grad) = g.result

"""
    Prefilled()

Boundary conditions of a gradient whose face buffer the caller fills: `grad!` uses the buffer as it is.
"""
struct Prefilled end

# `correctors` holds the mesh-only data a scheme needs: nothing for Gauss and Midpoint, the
# inverse normal matrices for the least-squares schemes (built in Calculate_1_least_squares.jl)
_grad_correctors(::Type{S}, mesh, region) where S = one(_get_int(mesh))
function _grad_correctors(::Type{LeastSquares}, mesh, region)
    g = _lsq_geometry(mesh)
    on_geometry!(region, () -> _lsq_geometry!(g.Ginv, mesh))
    g
end

_grad_result(::AbstractScalarField, mesh) = VectorField(mesh)
_grad_result(::VectorField, mesh) = TensorField(mesh)
_grad_buffer(::ScalarField, mesh) = FaceScalarField(mesh)
_grad_buffer(::VectorField, mesh) = FaceVectorField(mesh)

function Grad(φ; region=nothing, mesh=region_mesh(region), scheme::GradientScheme=Gauss(),
        limiter::GradientLimiter=NoLimiter(), bcs, raw=nothing, buffer=_raw_buffer(raw, φ, mesh),
        clock=region_clock(region, mesh))
    S = typeof(scheme)
    correctors = isnothing(raw) ? _grad_correctors(S, mesh, region) : raw.correctors
    Grad{S}(φ, _grad_result(φ, mesh), correctors, mesh, limiter, bcs, buffer, limiter_work(limiter, mesh), clock, raw,
        _stamp(region, clock, bcs))
end
Grad{S}(args...) where S = Grad{S,map(typeof, args)...}(args...)

_raw_buffer(::Nothing, φ, mesh) = _grad_buffer(φ, mesh)
_raw_buffer(raw, φ, mesh) = raw.buffer

# the gradient scheme and limiter of a field's `Schemes`, until gradients bind by field name
Grad(φ, schemes::Schemes; bcs, kw...) =
    Grad(φ; scheme=schemes.gradient, limiter=schemes.limiter, bcs, kw...)

"""
    grad!(∇φ::Grad)

Computes the bound gradient `∇φ` from its field, boundary conditions and clock, then limits it. A
limited gradient bound over a raw one computes the raw one and limits a copy. The gradient is
exchanged in parallel runs.
"""
function grad!(∇φ::Grad)
    _compute!(∇φ, ∇φ.raw, ∇φ.bcs)
    limit!(∇φ.limiter, ∇φ, ∇φ.field, ∇φ.work)
    _stamped!(∇φ.stamp, ∇φ)
end

"""
    current!(∇φ)

Computes the bound gradient `∇φ` unless it is current: computed at the clock's time, its field not
`written!` since, and for a limited gradient its raw gradient not recomputed since; a limited gradient
whose raw one is current only limits a copy. A gradient bound outside a region or with `Prefilled()`
boundary values is never current. Other gradient objects are always computed.
"""
current!(∇φ) = grad!(∇φ)
current!(∇φ::Grad) = (is_current(∇φ) || _make_current!(∇φ, ∇φ.raw); nothing)

_make_current!(∇φ, ::Nothing) = grad!(∇φ)
function _make_current!(∇φ, raw)
    current!(raw)
    _copy!(∇φ.result, raw.result)
    limit!(∇φ.limiter, ∇φ, ∇φ.field, ∇φ.work)
    _stamped!(∇φ.stamp, ∇φ)
end

# NEW SECTION: when a bound gradient was computed

# clock time, write count of the field and compute count of the raw gradient at the last computation
mutable struct GradStamp{T}
    valid::Bool
    time::T
    writes::Int
    raw::Int
    count::Int
end

# outside a region nothing marks writes, and a Prefilled buffer changes with its caller: never current
_stamp(region, clock, bcs) = nothing
_stamp(region::Region, clock::Clock, ::Prefilled) = nothing
function _stamp(region::Region, clock::Clock{T}, bcs) where T
    s = GradStamp{T}(false, zero(T), 0, 0, 0)
    on_geometry!(region, () -> (s.valid = false))
    s
end

is_current(∇φ::Grad) = _is_current(∇φ.stamp, ∇φ)
_is_current(::Nothing, ∇φ) = false
_is_current(s::GradStamp, ∇φ) = s.valid && s.time == ∇φ.clock.time &&
    s.writes == write_count(∇φ.clock, ∇φ.field) && _raw_unchanged(s, ∇φ.raw)
_raw_unchanged(s, ::Nothing) = true
_raw_unchanged(s, raw::Grad) = s.raw == _count(raw.stamp) && is_current(raw)

_count(::Nothing) = 0
_count(s::GradStamp) = s.count
_raw_count(::Nothing) = 0
_raw_count(raw::Grad) = _count(raw.stamp)

_stamped!(::Nothing, ∇φ) = nothing
function _stamped!(s::GradStamp, ∇φ)
    s.valid = true
    s.time = ∇φ.clock.time
    s.writes = write_count(∇φ.clock, ∇φ.field)
    s.raw = _raw_count(∇φ.raw)
    s.count += 1
    nothing
end

_compute!(∇φ, ::Nothing, ::Prefilled) =
    _grad!(∇φ, ∇φ.buffer, ∇φ.field, ∇φ.clock.time, launch_config(∇φ.result))
_compute!(∇φ, ::Nothing, bcs) =
    _grad!(∇φ, ∇φ.buffer, ∇φ.field, bcs, ∇φ.clock.time, launch_config(∇φ.result))
_compute!(∇φ, raw::Grad, bcs) = (grad!(raw); _copy!(∇φ.result, raw.result))

_copy!(a::VectorField, b::VectorField) = (copyto!(a.x.values, b.x.values); copyto!(a.y.values, b.y.values);
    copyto!(a.z.values, b.z.values))
_copy!(a::TensorField, b::TensorField) = foreach(n -> copyto!(getfield(a, n).values, getfield(b, n).values),
    (:xx, :xy, :xz, :yx, :yy, :yz, :zx, :zy, :zz))

"""
    limit!(∇φ::Grad)

Limits the bound gradient `∇φ` in place with its limiter.
"""
limit!(∇φ::Grad) = (limit!(∇φ.limiter, ∇φ, ∇φ.field, ∇φ.work); nothing)

Base.getindex(grad::Grad{S,F,R,I,M}, i::Integer) where {S,F,R<:VectorField,I,M} = begin
    @inbounds SVector{3}(
        grad.result.x[i], 
        grad.result.y[i], 
        grad.result.z[i]
        )
end

Base.@propagate_inbounds Base.getindex(grad::Grad{S,F,R,I,M}, i::Integer) where {S,F,R<:AbstractTensorField,I,M} = begin
    Tf = eltype(grad.result.xx.values)
    tensor = grad.result
    SMatrix{3,3,Tf,9}(
        tensor.xx[i],
        tensor.yx[i],
        tensor.zx[i],
        tensor.xy[i],
        tensor.yy[i],
        tensor.zy[i],
        tensor.xz[i],
        tensor.yz[i],
        tensor.zz[i],
        )
end

Base.@propagate_inbounds Base.getindex(t::T{<:Grad{S,F,R,I,M}}, i::Integer) where {S,F,R<:AbstractTensorField,I,M} = begin
    tensor = t.parent.result
    return tensor[i]'
end

# GRADIENT CALCULATION FUNCTIONS


## Gauss (uncorrected) gradient calculation

function _grad!(grad::Grad{Gauss,F,R,I,M}, phif, phi, BCs, time, config) where {F,R<:VectorField,I,M}
    interpolate!(phif, phi)
    correct_boundaries!(phif, phi, BCs, time, config)
    green_gauss!(grad, phif, config)
    exchange!(grad.result)
end

# Tensor field function definition

function _grad!(grad::Grad{Gauss,F,R,I,M}, psif, psi, BCs, time, config) where {F,R<:TensorField,I,M}
    interpolate!(psif, psi)
    correct_boundaries!(psif, psi, BCs, time, config)
    green_gauss!(grad, psif, config)
    exchange!(grad.result)
end

## Mid-point gradient calculation

# Scalar field calculation definition

function interpolate_midpoint!(phif::FaceScalarField, phi::ScalarField, config)
    (; faces) = phi.mesh
    launch!(interpolate_midpoint_scalar!, length(faces), faces, phif, phi)
end

# Interpolate kernel for scalar field definition

@kernel function interpolate_midpoint_scalar!(
    faces, phif::FaceScalarField, phi::ScalarField)
    i = @index(Global)

    @inbounds begin
        # Extract required fields from work item face and define ownerCell variables
        ownerCells = faces.ownerCells[i]
        c1 = ownerCells[1]
        c2 = ownerCells[2]

        # Interpolate calculation
        phi1 = phi[c1]
        half = typeof(phi1)(0.5)
        phif[i] = half*(phi1 + phi[c2])
    end
end

# Scalar field calculation definition

function interpolate_midpoint!(phif::FaceVectorField, phi::VectorField, config)
    (; faces) = phi.mesh
    launch!(interpolate_midpoint_vector!, length(faces), faces, phif, phi)
end

@kernel function interpolate_midpoint_vector!(
    faces, psif::FaceVectorField, psi::VectorField)
    fID = @index(Global)

    @uniform begin
        # Extract individual value vectors from vector field
        (; x, y, z) = psif
    end

    @inbounds begin
        # Retrieve face, weight and ownerCells for loop iteration
        ownerCells = faces.ownerCells[fID]
        c1 = ownerCells[1]; c2 = ownerCells[2]
        
        # Set values to interpolate between
        psi1 = psi[c1]
        psi2 = psi[c2]
        weight = typeof(psi1[1])(0.5)
        midpoint = weight*(psi1 + psi2)

        # Interpolate calculation
        x[fID] = midpoint[1]
        y[fID] = midpoint[2]
        z[fID] = midpoint[3]
    end
end

# Correct interpolation function definition

function correct_interpolation!(grad, phif, phi, config)
    # Define required variables for function
    (; mesh) = phif
    (; faces, cells) = mesh
    nbfaces = length(mesh.boundary_cellsID)

    # Set initial weight using the field storage type.
    weight = value_type(phif)(0.5)

    launch!(correct_interpolation_kernel!, length(faces) - nbfaces, faces, cells, nbfaces, phi, weight, grad, phif)
end

# Correct interpolation kernel definition

@kernel inbounds=true function correct_interpolation_kernel!(faces, cells, nbfaces, phi, weight, grad, phif::Field) where {Field}
    i = @index(Global)
    i += nbfaces # Set i such that it does not index boundary faces

    # Retrieve fields from work item face
    ownerCells, centre = faces.ownerCells[i], faces.centre[i]
    centre_face = centre
    owner1 = ownerCells[1]
    owner2 = ownerCells[2]

    # Retrieve centre from work item cells and redefine variable name 
    centre = cells.centre[owner1]
    centre_cell1 = centre
    centre = cells.centre[owner2]
    centre_cell2 = centre

    # Retrieve values between which to correct interpolation
    phi1 = phi[owner1]
    phi2 = phi[owner2]

    ∇phi1 = grad[owner1]
    ∇phi2 = grad[owner2]

    # Define variables as per interpolation mathematics convention
    rf = centre_face
    rP = centre_cell1 
    rN = centre_cell2

    # Interpolate calculation
    phifᵖ = weight*(phi1 + phi2)
    ∇phi = weight*(∇phi1 + ∇phi2)
    Ri = rf - weight*(rP + rN)

    if Field <: AbstractScalarField
        phif[i] = phifᵖ + ∇phi⋅Ri   # vector/vector => returns scalar
    else
        phif[i] = phifᵖ + ∇phi*Ri  # tensor/vector => returns vector
    end
      
end

function _grad!(grad::Grad{Midpoint,F,R,I,M}, phif, phi, BCs, time, config) where {F,R,I,M}
    interpolate_midpoint!(phif, phi, config)
    correct_boundaries!(phif, phi, BCs, time, config)
    green_gauss!(grad, phif, config)

    # Loop to run correction and green-gauss required number of times over all dimensions
    for i ∈ 1:2
        correct_interpolation!(grad, phif, phi, config)
        green_gauss!(grad, phif, config)
    end
    exchange!(grad.result)
end

# This is a gradient method that does not take BCs as arguments (implicitly assuming the the gradient at boundaries is 0)
function _grad!(grad::Grad{Gauss,F,R,I,M}, phif, phi, time, config) where {F,R<:VectorField,I,M}
    green_gauss!(grad, phif, config)
    exchange!(grad.result)
end

function _grad!(grad::Grad{Gauss,F,R,I,M}, psif, psi, time, config) where {F,R<:TensorField,I,M}
    green_gauss!(grad, psif, config)
    exchange!(grad.result)
end

## Least-squares gradients (LeastSquares). See Calculate_1_least_squares.jl

function _grad!(grad::Grad{LeastSquares,F,R,I,M}, phif, phi, BCs, time, config) where {F,R,I,M}
    interpolate!(phif, phi)
    correct_boundaries!(phif, phi, BCs, time, config)
    _lsq_empty_faces!(phif, phi, BCs, config)
    least_squares!(grad, phif, phi, config)
end

# Without BCs: boundary faces use the values already stored in the face field
function _grad!(grad::Grad{LeastSquares,F,R,I,M}, phif, phi, time, config) where {F,R,I,M}
    least_squares!(grad, phif, phi, config)
end
