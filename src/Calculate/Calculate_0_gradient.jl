export Grad, Prefilled, CellsOnly
export grad!, refresh!

"""
    Grad(φ; region, scheme=Gauss(), limiter=NoLimiter(), bcs, buffer, raw=nothing)
    Grad(φ; mesh, clock=Clock(F), kwargs...)

The gradient of the cell field `φ`, bound to its scheme, limiter and boundary conditions: `grad!(∇φ)`
computes and limits it, `refresh!(∇φ)` where its field may have changed since. A raw gradient has
`limiter=NoLimiter()`; a limited gradient bound over the raw gradient `raw` of the same field stores the values of that one too, in the same loop. `buffer` is the
face field the boundary values are written to (if not given, the region's face work array, whose values
last only until `grad!` returns); with `bcs=Prefilled()` the caller fills it and `grad!` uses it as it is.
With `region=` (inside a simulation) the gradient takes the region's mesh and clock, whose time the
time-dependent boundary values read, and its mesh-derived data is refreshed by `update_geometry!`; outside one give `mesh` (and `clock`). `∇φ.result` holds the
gradient.
"""
struct Grad{S<:AbstractScheme,F,R,I,M,L,FB,C,G} <: AbstractField
    field::F
    result::R
    correctors::I
    mesh::M
    limiter::L
    bcs # untyped, as Configuration.boundaries
    buffer::FB
    clock::C
    raw::G
end
mesh(∇::Grad) = ∇.mesh
function Adapt.adapt_structure(to, g::Grad{S}) where {S}
    a(x) = Adapt.adapt_structure(to, x)
    args = (a(g.field), a(g.result), a(g.correctors), a(g.mesh), a(g.limiter), a(g.bcs), a(g.buffer), g.clock, a(g.raw))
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

Boundary conditions of a `LeastSquares()` or `LsqMidpoint()` gradient that fits the cells alone: the field has no value on the boundary, where `bcs=()`
takes that of the cell.
"""
struct CellsOnly end

# `correctors` holds the mesh-only data a scheme needs: nothing for Gauss and Midpoint, the
# inverse normal matrices for those with a least-squares fit (built in Calculate_1_least_squares.jl)
const Fitted = Union{LeastSquares,LsqMidpoint}
_grad_correctors(::Type{S}, mesh, region, bcs) where S = one(_get_int(mesh))
# G⁻¹ is of the mesh and the patches it does not fit only: one per region, refreshed with its geometry
function _grad_correctors(::Type{<:Fitted}, mesh, region::Region, bcs)
    skip = _unfitted_faces(bcs, mesh)
    LSQGeometry(get!(() -> _lsq_geometry(mesh, region, skip).Ginv, region.cache, (LSQGeometry, skip...)))
end
_grad_correctors(::Type{<:Fitted}, mesh, ::Nothing, bcs) = _lsq_geometry(mesh, nothing, _unfitted_faces(bcs, mesh))

_grad_result(::AbstractScalarField, mesh) = VectorField(mesh)
_grad_result(::VectorField, mesh) = TensorField(mesh)
_grad_result(φ::Formula, mesh) = value_like(φ) isa Number ? VectorField(mesh) : TensorField(mesh)

function Grad(φ; region=nothing, mesh=region_mesh(region), scheme::GradientScheme=Gauss(),
        limiter::GradientLimiter=NoLimiter(), bcs, raw=nothing, buffer=_raw_buffer(raw, φ, region, mesh),
        clock=region_clock(region, mesh))
    S, bcs = typeof(scheme), specialise(bcs, φ, mesh)
    correctors = isnothing(raw) ? _grad_correctors(S, mesh, region, bcs) : raw.correctors
    Grad{S}(φ, _grad_result(φ, mesh), correctors, mesh, limiter, bcs, buffer, clock, raw)
end
Grad{S}(args...) where S = Grad{S,map(typeof, args[[1:5; 7:9]])...}(args...)

_raw_buffer(::Nothing, φ, region, mesh) = face_work(region, φ, mesh)
_raw_buffer(raw, φ, region, mesh) = raw.buffer

# the gradient scheme and limiter of a field's `Schemes`, until gradients bind by field name
Grad(φ, schemes::Schemes; bcs, kw...) =
    Grad(φ; scheme=schemes.gradient, limiter=schemes.limiter, bcs, kw...)

"""
    grad!(∇φ::Grad)

Computes the bound gradient `∇φ` from its field, boundary conditions and clock, then limits it. A
limited gradient bound over a raw one gives the raw one its values too. The gradient is exchanged in
parallel runs.
"""
grad!(∇φ::Grad) = grad!(∇φ, ∇φ.bcs)
"""
    grad!((∇φ, ∇ψ, ...))

Several bound gradients of one mesh: with the scheme `Gauss()` and a face buffer each, in one loop over the faces and one over
the cells.
"""
function grad!(∇s::Tuple)
    all(in_one_loop, ∇s) && allunique(map(∇ -> objectid(∇.buffer), ∇s)) || return foreach(grad!, ∇s)
    _gauss!(∇s, map(∇ -> ∇.bcs, ∇s), kept_patch_values!) # a condition of one may read the face values of another
    foreach(made!, ∇s)
end
in_one_loop(∇::Grad) = ∇ isa Grad{Gauss} && ∇.limiter isa NoLimiter && isnothing(∇.raw) && !(∇.bcs isa Prefilled)
in_one_loop(x) = false
(∇φ::Grad)() = grad!(∇φ) # what makes its result
function grad!(∇φ::Grad, bcs)
    _compute!(∇φ, bcs)
    made!(∇φ)
end
_compute!(∇φ, ::Prefilled) = _grad!(∇φ, ∇φ.buffer, ∇φ.field, ∇φ.clock.time)
_compute!(∇φ, bcs) = _grad!(∇φ, ∇φ.buffer, ∇φ.field, bcs, ∇φ.clock.time)

# where a loop over the cells stores a gradient: its limited values, beside those of its raw gradient, in the same loop
unlimited(∇φ) = isnothing(∇φ.raw) ? ∇φ.result : ∇φ.raw.result
destination(∇φ::Grad) = ∇φ.limiter isa NoLimiter && isnothing(∇φ.raw) ? ∇φ.result :
    LimitedGradient(∇φ.limiter, ∇φ.result, isnothing(∇φ.raw) ? nothing : ∇φ.raw.result, ∇φ.field, Around(∇φ.mesh))
struct LimitedGradient{L,R,G,F,A}
    limiter::L
    result::R
    raw::G
    field::F
    around::A
end
Adapt.@adapt_structure LimitedGradient
_first(∇::LimitedGradient) = ∇.result
@inline _value(∇::LimitedGradient, i) = ∇.result[i]
@inline _store!((; limiter, result, raw, field, around)::LimitedGradient, i, G) = (_keep_raw!(raw, i, G); result[i] = @inline limited(limiter, G, i, field, around); nothing)
@inline _keep_raw!(::Nothing, i, G) = nothing
@inline _keep_raw!(raw, i, G) = (raw[i] = G; nothing)
Fields.exchange!(∇φ::Grad) = foreach(φ -> exchange!(∇φ.mesh, φ), _values(∇φ))
_values(∇φ) = isnothing(∇φ.raw) ? (∇φ.result,) : (∇φ.raw.result, ∇φ.result)
# the raw one is stored again also where it is current: the last digit of a limited gradient hangs on the loop that makes it, which is always this one
made!(∇φ::Grad) = (isnothing(∇φ.raw) || is_current(∇φ.raw) || made!(∇φ.raw.result); made!(∇φ.result))

"""
    refresh!(∇φ::Grad)

Computes `∇φ` before it is read; in a region only when what it is made from has changed. Every reader calls it: an
equation for the gradients of its terms, a formula for those it names.
"""
refresh!(∇φ::Grad) = (m = Fields.maker(∇φ.result); isnothing(m) ? grad!(∇φ) : current!(m))
refresh!(φ::AbstractField) = (m = Fields.maker(φ); isnothing(m) || current!(m); φ) # a value made from others
# what a tracked value is made by is made again when what it reads changed (Maths)
function current! end
made!(φ; ghosts=true) = (Fields.wrote!(φ; ghosts); m = Fields.maker(φ); isnothing(m) || stamp!(m); nothing)
function stamp! end
# whether a raw gradient holds the values of its field: one that no region tracks is made with its limited gradient
is_current(∇φ::Grad) = (m = Fields.maker(∇φ.result); !isnothing(m) && is_current(m))


"""
    limit!(∇φ::Grad)

Limits the bound gradient `∇φ` with its limiter: its own values, or those of its raw gradient `∇φ.raw`.
"""
limit!(∇φ::Grad) = limit!(∇φ.limiter, ∇φ, ∇φ.field)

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

_grad!(grad::Grad{Gauss}, phif, phi, BCs, time) = _gauss!((grad,), (BCs,), patch_values!)
function _gauss!(∇s, bcs, boundary!::B) where B
    (; mesh, clock) = first(∇s)
    φ, φf = map(∇ -> ∇.field, ∇s), map(∇ -> ∇.buffer, ∇s)
    _face_values!(mesh, φf, φ, Linear(), nothing, nothing; from=length(mesh.boundary_cellsID))
    foreach((φf, φ, b) -> boundary!(mesh, φf, φ, b, clock.time), φf, φ, bcs)
    green_gauss!(∇s, φf)
    foreach(exchange!, ∇s)
end
# from face values the caller filled
_grad!(grad::Grad{Gauss}, phif, phi, time) = (green_gauss!(grad, phif); exchange!(grad))

## Mid-point gradient calculation

# from ½(φ_P + φ_N)
function _grad!(grad::Grad{Midpoint}, phif, phi, BCs, time)
    m = mesh(grad)
    face_values!(m, phif, phi, BCs, time, Midpoint())
    green_gauss!((unlimited(grad),), (phif,), m)
    midpoint_passes!(grad, phif, phi, (unlimited(grad), destination(grad))) # limited in the last pass
end
# from the least-squares fit
function _grad!(grad::Grad{LsqMidpoint}, phif, phi, BCs, time)
    m = mesh(grad)
    patch_values!(m, phif, phi, _given(BCs), time)
    _fit!(unlimited(grad), grad, FaceJump(phi, phif), _unfitted_faces(BCs, m))
    extrapolate!(phif, phi, unlimited(grad), m, _open_faces(BCs, m))
    midpoint_passes!(grad, phif, phi, (destination(grad),))
end
# on boundary faces where no value is given, that of the cell with its gradient
extrapolate!(phif, phi, ∇φ, mesh, ::Tuple{}) = nothing
extrapolate!(phif, phi, ∇φ, (; cells, faces, boundary_cellsID), open) = foreach_face(boundary_cellsID) do f
    P = boundary_cellsID[f]
    _in(f, open) && (phif[f] = phi[P] + reconstruct(∇φ[P], faces.centre[f] - cells.centre[P]))
    nothing
end
# ½(φ_P + φ_N) taken to the face centre with the mean of the two cell gradients, and Gauss' theorem, for each of `passes`
function midpoint_passes!(grad, phif, phi, passes)
    (; mesh) = grad
    half, result = value_type(phif)(0.5), unlimited(grad)
    for made ∈ passes
        exchange!(mesh, result)
        interior_face_values!(mesh, phif) do face, f, P, N
            half*(phi[P] + phi[N]) + reconstruct(half*(result[P] + result[N]), half*(face.dP + face.dN))
        end
        green_gauss!((made,), (phif,), mesh)
    end
    exchange!(grad)
end

## Least-squares gradients (LeastSquares). See Calculate_1_least_squares.jl

function _grad!(grad::Grad{LeastSquares}, phif, phi, BCs, time)
    (; mesh) = grad
    patch_values!(mesh, phif, phi, _given(BCs), time)
    least_squares!(grad, phif, phi, _unfitted_faces(BCs, mesh))
end

# Without BCs: boundary faces use the values already stored in the face field
function _grad!(grad::Grad{LeastSquares,F,R,I,M}, phif, phi, time) where {F,R,I,M}
    least_squares!(grad, phif, phi)
end
