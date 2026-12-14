export Grad
export grad!, source!
export get_scheme

"""
    Grad(φ; region, scheme=Gauss(), limiter=NoLimiter(), bcs, limited=true, buffer)
    Grad(φ; mesh, clock=Clock(F), kwargs...)

The gradient of the cell field `φ`, bound to its scheme, limiter and boundary conditions: `grad!(∇φ)`
computes it (and limits it unless `limited=false`), `limit!(∇φ)` limits it. `buffer` is the face field the
boundary values are written to (a new one if not given); with `bcs=nothing` the caller fills it and
`grad!` uses it as it is. With `region=` (inside a simulation) the gradient takes the region's mesh and
clock, whose time the time-dependent boundary values read, and its mesh-derived data is refreshed by
`update_geometry!`; outside one give `mesh` (and `clock`). `∇φ.result` holds the gradient.
"""
struct Grad{S<:AbstractScheme,F,R,I,M,L,B,FB,W,C} <: AbstractField
    field::F
    result::R
    correctors::I
    mesh::M
    limiter::L
    limited::Bool
    bcs::B
    buffer::FB
    work::W
    clock::C
end
function Adapt.adapt_structure(to, g::Grad{S}) where {S}
    a(x) = Adapt.adapt_structure(to, x)
    args = (a(g.field), a(g.result), a(g.correctors), a(g.mesh), a(g.limiter), g.limited,
        a(g.bcs), a(g.buffer), a(g.work), g.clock)
    Grad{S,map(typeof, args[1:5])...,map(typeof, args[7:10])...}(args...)
end
Adapt.adapt_structure(a::KernelView, g::Grad) = Adapt.adapt(a, g.result)
Base.broadcastable(g::Grad) = g.result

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
        limiter::GradientLimiter=NoLimiter(), bcs, limited::Bool=true, buffer=_grad_buffer(φ, mesh),
        clock=region_clock(region, mesh))
    S = typeof(scheme)
    Grad{S}(φ, _grad_result(φ, mesh), _grad_correctors(S, mesh, region), mesh, limiter, limited, bcs, buffer,
        limiter_work(limiter, mesh), clock)
end
Grad{S}(φ, result, correctors, mesh, limiter, limited, bcs, buffer, work, clock) where S =
    Grad{S,typeof(φ),typeof(result),typeof(correctors),typeof(mesh),typeof(limiter),typeof(bcs),
        typeof(buffer),typeof(work),typeof(clock)}(φ, result, correctors, mesh, limiter, limited, bcs, buffer, work, clock)

# the gradient scheme and limiter of a field's `Schemes`, until gradients bind by field name
Grad(φ, schemes::Schemes; bcs, kw...) =
    Grad(φ; scheme=schemes.gradient, limiter=schemes.limiter, bcs, kw...)

refresh_gradient!(g::Grad) = grad!(g)
_kernel_field(g::Grad, m=()) = _kernel_field(g.result)

# the convection term of φ; a gradient its scheme requires is made here and refreshed by the term
Divergence(s::Schemes, flux, φ; mesh, bcs) = isempty(requires(s.divergence)) ?
    Divergence(s.divergence, flux, φ) : Divergence(s.divergence, flux, φ, Grad(φ, s; mesh, bcs))

"""
    grad!(∇φ::Grad)

Computes the bound gradient `∇φ` from its field, boundary conditions and clock, then limits it
(unless bound with `limited=false`). The gradient is exchanged in parallel runs.
"""
function grad!(∇φ::Grad)
    time, config = ∇φ.clock.time, launch_config(∇φ.result)
    if isnothing(∇φ.bcs)
        _grad!(∇φ, ∇φ.buffer, ∇φ.field, time, config)
    else
        _grad!(∇φ, ∇φ.buffer, ∇φ.field, ∇φ.bcs, time, config)
    end
    ∇φ.limited && limit!(∇φ)
    nothing
end

"""
    limit!(∇φ::Grad)

Limits the bound gradient `∇φ` with its limiter (also when bound with `limited=false`).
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
    weight = eltype(phif)(0.5)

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
