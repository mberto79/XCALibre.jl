export Grad, Prefilled, CellsOnly
export grad!, refresh!, kept!

"""
    Grad(φ; region, scheme=Gauss(), limiter=NoLimiter(), bcs, buffer, raw=nothing)
    Grad(φ; mesh, clock=Clock(F), kwargs...)

The gradient of the cell field `φ`, bound to its scheme, limiter and boundary conditions: `grad!(∇φ)`
computes and limits it, `refresh!(∇φ)` unless its owner keeps it current ([`kept!`](@ref)). A raw gradient has
`limiter=NoLimiter()`; a limited gradient bound over the raw gradient `raw` of the same field limits a copy of it. `buffer` is the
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
    kept::Base.RefValue{Bool} # its owner computes it each time it changes the field
end
mesh(∇::Grad) = ∇.mesh
function Adapt.adapt_structure(to, g::Grad{S}) where {S}
    a(x) = Adapt.adapt_structure(to, x)
    args = (a(g.field), a(g.result), a(g.correctors), a(g.mesh), a(g.limiter), a(g.bcs), a(g.buffer),
        a(g.work), g.clock, a(g.raw), g.kept)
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

"""
    CellsOnly()

Boundary conditions of a `LeastSquares()` gradient that fits the cells alone: the field has no value on the boundary, where `bcs=()`
takes that of the cell.
"""
struct CellsOnly end

# `correctors` holds the mesh-only data a scheme needs: nothing for Gauss and Midpoint, the
# inverse normal matrices for the least-squares schemes (built in Calculate_1_least_squares.jl)
_grad_correctors(::Type{S}, mesh, region, bcs) where S = one(_get_int(mesh))
# G⁻¹ is of the mesh and its open patches only: one per region, refreshed with its geometry
function _grad_correctors(::Type{LeastSquares}, mesh, region::Region, bcs)
    open = _open_faces(bcs, mesh)
    LSQGeometry(get!(() -> _lsq_geometry(mesh, region, open).Ginv, region.cache, (LSQGeometry, open...)))
end
_grad_correctors(::Type{LeastSquares}, mesh, ::Nothing, bcs) = _lsq_geometry(mesh, nothing, _open_faces(bcs, mesh))

_grad_result(::AbstractScalarField, mesh) = VectorField(mesh)
_grad_result(::VectorField, mesh) = TensorField(mesh)
_grad_result(φ::Pointwise, mesh) = value_like(φ) isa Number ? VectorField(mesh) : TensorField(mesh)

function Grad(φ; region=nothing, mesh=region_mesh(region), scheme::GradientScheme=Gauss(),
        limiter::GradientLimiter=NoLimiter(), bcs, raw=nothing, buffer=_raw_buffer(raw, φ, region, mesh),
        clock=region_clock(region, mesh))
    S, bcs = typeof(scheme), specialise(bcs, φ, mesh)
    correctors = isnothing(raw) ? _grad_correctors(S, mesh, region, bcs) : raw.correctors
    Grad{S}(φ, _grad_result(φ, mesh), correctors, mesh, limiter, bcs, buffer,
        _limiter_work(limiter, φ, region), clock, raw, Ref(false))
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
limited gradient bound over a raw one refreshes the raw one, copies it and limits the copy. The gradient is exchanged in
parallel runs.
"""
grad!(∇φ::Grad) = grad!(∇φ, ∇φ.bcs)
"""
    grad!((∇φ, ∇ψ, ...))

Several bound gradients of one mesh: with the scheme `Gauss()` and a face buffer each, in one loop over the faces and one over
the cells.
"""
function grad!(∇s::Tuple)
    all(∇ -> ∇ isa Grad{Gauss} && isnothing(∇.raw) && !(∇.bcs isa Prefilled), ∇s) && allunique(map(∇ -> objectid(∇.buffer), ∇s)) ||
        return foreach(grad!, ∇s)
    _gauss!(∇s, map(∇ -> ∇.bcs, ∇s))
    foreach(limit!, ∇s)
end
function grad!(∇φ::Grad, bcs)
    _compute!(∇φ, ∇φ.raw, bcs)
    limit!(∇φ.limiter, ∇φ, ∇φ.field, ∇φ.work)
    made!(∇φ.result)
end

_compute!(∇φ, ::Nothing, ::Prefilled) =
    _grad!(∇φ, ∇φ.buffer, ∇φ.field, ∇φ.clock.time)
_compute!(∇φ, ::Nothing, bcs) =
    _grad!(∇φ, ∇φ.buffer, ∇φ.field, bcs, ∇φ.clock.time)
_compute!(∇φ, raw::Grad, bcs) = (refresh!(raw); ∇φ.result .= raw.result)


"""
    refresh!(∇φ::Grad)

Computes `∇φ` before it is read, but for a gradient its owner keeps current ([`kept!`](@ref)). Every reader calls it: an
equation for the gradients of its terms, a model or a source for those it depends on.
"""
refresh!(∇φ::Grad) = ∇φ.kept[] ? nothing : (m = Fields.maker(∇φ.result); isnothing(m) ? grad!(∇φ) : current!(m))
# what a tracked value is made by is made again when what it reads changed (Maths)
function current! end
made!(φ; ghosts=true) = (Fields.wrote!(φ; ghosts); m = Fields.maker(φ); isnothing(m) || stamp!(m); nothing)
function stamp! end

"""
    kept!(∇φ::Grad)

Declares that the caller, the one that changes the field, computes `∇φ` after each change, so no reader has to. Returns `∇φ`.
"""
kept!(∇φ::Grad) = (∇φ.kept[] = true; ∇φ)
"""
    kept!(f, ∇s...)

Runs `f` with the gradients `∇s` kept: the caller has just computed them, and their fields do not change before `f` reads them.
"""
function kept!(f::F, ∇s::Grad...) where F
    before = map(∇ -> ∇.kept[], ∇s)
    foreach(kept!, ∇s)
    try
        f()
    finally
        foreach((∇, k) -> ∇.kept[] = k, ∇s, before)
    end
end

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

_grad!(grad::Grad{Gauss}, phif, phi, BCs, time) = _gauss!((grad,), (BCs,))
function _gauss!(∇s, bcs)
    (; mesh, clock) = first(∇s)
    φ, φf = map(∇ -> ∇.field, ∇s), map(∇ -> ∇.buffer, ∇s)
    _face_values!(mesh, φf, φ, Linear(), nothing, nothing)
    foreach((φf, φ, b) -> correct_boundaries!(mesh, φf, φ, b, clock.time), φf, φ, bcs)
    green_gauss!(∇s, φf)
    foreach(∇ -> exchange!(mesh, ∇.result), ∇s)
end
# from face values the caller filled
_grad!(grad::Grad{Gauss}, phif, phi, time) = (green_gauss!(grad, phif); exchange!(grad.mesh, grad.result))

## Mid-point gradient calculation

# ½(φ_P + φ_N), then twice corrected to the face centre with the mean of the two cell gradients
function _grad!(grad::Grad{Midpoint}, phif, phi, BCs, time)
    (; mesh, result) = grad
    half = value_type(phif)(0.5)
    face_values!(mesh, phif, phi, BCs, time, Midpoint())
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

## Least-squares gradients (LeastSquares). See Calculate_1_least_squares.jl

function _grad!(grad::Grad{LeastSquares}, phif, phi, BCs, time)
    (; mesh) = grad
    face_values!(mesh, phif, phi, _given(BCs), time)
    least_squares!(grad, phif, phi, _unfitted_faces(BCs, mesh))
end

# Without BCs: boundary faces use the values already stored in the face field
function _grad!(grad::Grad{LeastSquares,F,R,I,M}, phif, phi, time) where {F,R,I,M}
    least_squares!(grad, phif, phi)
end
