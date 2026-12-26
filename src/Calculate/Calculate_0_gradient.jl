export Grad, Prefilled
export grad!, source!

"""
    Grad(φ; region, scheme=Gauss(), limiter=NoLimiter(), bcs, buffer, raw=nothing)
    Grad(φ; mesh, clock=Clock(F), kwargs...)

The gradient of the cell field `φ`, bound to its scheme, limiter and boundary conditions: `grad!(∇φ)`
computes and limits it. A raw gradient has `limiter=NoLimiter()`; a limited gradient bound over the
raw gradient `raw` of the same field limits a copy of it, so the field's gradient is computed once. `buffer` is the
face field the boundary values are written to (if not given, the region's face work array, whose values
last only until `grad!` returns); with `bcs=Prefilled()` the caller fills it and `grad!` uses it as it is.
With `region=` (inside a simulation) the gradient takes the region's mesh and clock, whose time the
time-dependent boundary values read, and its mesh-derived data is refreshed by `update_geometry!`; outside one give `mesh` (and `clock`). `∇φ.result` holds the
gradient.
"""
struct Grad{S<:AbstractScheme,F,R,I,M,L,FB,W,C,G} <: AbstractField
    field::F
    result::R
    correctors::I
    mesh::M
    limiter::L
    bcs # untyped, as Configuration.boundaries
    buffer::FB
    work::W
    clock::C
    raw::G
end
function Adapt.adapt_structure(to, g::Grad{S}) where {S}
    a(x) = Adapt.adapt_structure(to, x)
    args = (a(g.field), a(g.result), a(g.correctors), a(g.mesh), a(g.limiter), a(g.bcs), a(g.buffer),
        a(g.work), g.clock, a(g.raw))
    Grad{S}(args...)
end
Adapt.adapt_structure(a::KernelView, g::Grad) = Adapt.adapt(a, g.result)
Base.transpose(g::Grad) = T(g)
Base.broadcastable(g::Grad) = g.result

"""
    Prefilled()

Boundary conditions of a gradient whose face buffer the caller fills: `grad!` uses the buffer as it is.
"""
struct Prefilled end

# `correctors` holds the mesh-only data a scheme needs: nothing for Gauss and Midpoint, the
# inverse normal matrices for the least-squares schemes (built in Calculate_1_least_squares.jl)
_grad_correctors(::Type{S}, mesh, region) where S = one(_get_int(mesh))
# G⁻¹ is of the mesh only: one per region, refreshed with its geometry
_grad_correctors(::Type{LeastSquares}, mesh, region::Region) =
    LSQGeometry(get!(() -> _lsq_geometry(mesh, region).Ginv, region.bound, (LSQGeometry,)))
_grad_correctors(::Type{LeastSquares}, mesh, ::Nothing) = _lsq_geometry(mesh, nothing)

_grad_result(::AbstractScalarField, mesh) = VectorField(mesh)
_grad_result(::VectorField, mesh) = TensorField(mesh)

function Grad(φ; region=nothing, mesh=region_mesh(region), scheme::GradientScheme=Gauss(),
        limiter::GradientLimiter=NoLimiter(), bcs, raw=nothing, buffer=_raw_buffer(raw, φ, region, mesh),
        clock=region_clock(region, mesh))
    S = typeof(scheme)
    correctors = isnothing(raw) ? _grad_correctors(S, mesh, region) : raw.correctors
    Grad{S}(φ, _grad_result(φ, mesh), correctors, mesh, limiter, specialise(bcs, φ, mesh), buffer,
        _limiter_work(limiter, φ, region), clock, raw)
end
Grad{S}(args...) where S = Grad{S,map(typeof, args[[1:5; 7:10]])...}(args...)

_limiter_work(::NoLimiter, φ, region) = nothing # φ may be no field: a sum of jumps
_limiter_work(l, φ, region) = pooled(() -> limiter_work(l, φ), region, (limiter_work, typeof(l), field_kind(φ)))
_raw_buffer(::Nothing, φ, region, mesh) = face_work(region, φ, mesh)
_raw_buffer(raw, φ, region, mesh) = raw.buffer

# the gradient scheme and limiter of a field's `Schemes`, until gradients bind by field name
Grad(φ, schemes::Schemes; bcs, kw...) =
    Grad(φ; scheme=schemes.gradient, limiter=schemes.limiter, bcs, kw...)

"""
    grad!(∇φ::Grad)

Computes the bound gradient `∇φ` from its field, boundary conditions and clock, then limits it. A
limited gradient bound over a raw one copies the raw one and limits the copy, without computing the
raw one: the caller refreshes the raw gradient first. The gradient is exchanged in parallel runs.
"""
grad!(∇φ::Grad) = grad!(∇φ, ∇φ.bcs)
function grad!(∇φ::Grad, bcs)
    _compute!(∇φ, ∇φ.raw, bcs)
    limit!(∇φ.limiter, ∇φ, ∇φ.field, ∇φ.work)
    nothing
end

_compute!(∇φ, ::Nothing, ::Prefilled) =
    _grad!(∇φ, ∇φ.buffer, ∇φ.field, ∇φ.clock.time)
_compute!(∇φ, ::Nothing, bcs) =
    _grad!(∇φ, ∇φ.buffer, ∇φ.field, bcs, ∇φ.clock.time)
_compute!(∇φ, raw::Grad, bcs) = _copy!(∇φ.result, raw.result)

_copy!(a::VectorField, b::VectorField) = (copyto!(a.x.values, b.x.values); copyto!(a.y.values, b.y.values);
    copyto!(a.z.values, b.z.values))
_copy!(a::TensorField, b::TensorField) = foreach(n -> copyto!(getfield(a, n).values, getfield(b, n).values),
    (:xx, :xy, :xz, :yx, :yy, :yz, :zx, :zy, :zz))

"""
    limit!(∇φ::Grad)

Limits the bound gradient `∇φ` in place with its limiter.
"""
limit!(∇φ::Grad) = (limit!(∇φ.limiter, ∇φ, ∇φ.field, ∇φ.work); nothing)

# the gradient whose change over d is J|d|²: J dᵀ, G[a, b] = ∂φ_a/∂x_b
@inline along(J::Number, d) = J*d
@inline along(J::AbstractVector, d) = J*d'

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

function _grad!(grad::Grad{Gauss,F,R,I,M}, phif, phi, BCs, time) where {F,R<:VectorField,I,M}
    interpolate!(grad.mesh, phif, phi)
    correct_boundaries!(grad.mesh, phif, phi, BCs, time)
    green_gauss!(grad, phif)
    exchange!(grad.mesh, grad.result)
end

# Tensor field function definition

function _grad!(grad::Grad{Gauss,F,R,I,M}, psif, psi, BCs, time) where {F,R<:TensorField,I,M}
    interpolate!(grad.mesh, psif, psi)
    correct_boundaries!(grad.mesh, psif, psi, BCs, time)
    green_gauss!(grad, psif)
    exchange!(grad.mesh, grad.result)
end

## Mid-point gradient calculation

# ½(φ_P + φ_N), then twice corrected to the face centre with the mean of the two cell gradients
function _grad!(grad::Grad{Midpoint}, phif, phi, BCs, time)
    (; mesh, result) = grad
    half = value_type(phif)(0.5)
    interpolate!(mesh, phif, phi)
    correct_boundaries!(mesh, phif, phi, BCs, time)
    interior_face_values!((face, f, P, N) -> half*(phi[P] + phi[N]), mesh, phif)
    green_gauss!(grad, phif)
    for _ ∈ 1:2
        exchange!(mesh, result)
        interior_face_values!(mesh, phif) do face, f, P, N
            half*(phi[P] + phi[N]) + reconstruct(half*(result[P] + result[N]), half*(face.dP + face.dN))
        end
        green_gauss!(grad, phif)
    end
    exchange!(mesh, result)
end

# This is a gradient method that does not take BCs as arguments (implicitly assuming the the gradient at boundaries is 0)
function _grad!(grad::Grad{Gauss,F,R,I,M}, phif, phi, time) where {F,R<:VectorField,I,M}
    green_gauss!(grad, phif)
    exchange!(grad.mesh, grad.result)
end

function _grad!(grad::Grad{Gauss,F,R,I,M}, psif, psi, time) where {F,R<:TensorField,I,M}
    green_gauss!(grad, psif)
    exchange!(grad.mesh, grad.result)
end

## Least-squares gradients (LeastSquares). See Calculate_1_least_squares.jl

function _grad!(grad::Grad{LeastSquares,F,R,I,M}, phif, phi, BCs, time) where {F,R,I,M}
    interpolate!(grad.mesh, phif, phi)
    correct_boundaries!(grad.mesh, phif, phi, BCs, time)
    least_squares!(grad, phif, phi, _empty_faces(BCs)) # empty patches carry no information
end

# Without BCs: boundary faces use the values already stored in the face field
function _grad!(grad::Grad{LeastSquares,F,R,I,M}, phif, phi, time) where {F,R,I,M}
    least_squares!(grad, phif, phi)
end
