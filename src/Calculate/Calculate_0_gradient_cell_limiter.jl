# Cell-based gradient limiters (Barth-Jespersen family): one factor in [0,1] per cell and component, the minimum over
# its faces of a ratio keeping the extrapolated face value within the min/max of the cell and its neighbours.

export limit!, limiter_ratio, limiter_work
export CellBased

"""
    CellBased(level=1.0)

Barth-Jespersen cell limiter, selected with `Schemes(limiter=CellBased())`: the gradient is scaled so the values
extrapolated to the faces stay within the minimum and maximum of the cell and its face neighbours. `level` (0-1)
sets the strength: 1 limits fully, 0 not at all.
"""
struct CellBased{T<:Real} <: GradientLimiter
    level::T
    CellBased{T}(level) where T = new{T}(level)
end
function CellBased(level::Real=1.0)
    0 ≤ level ≤ 1 || error("CellBased limiter: `level` must be between 0 and 1, got $level")
    CellBased{typeof(float(level))}(level)
end
Adapt.adapt_structure(to, l::CellBased) = (level = adapt(to, l.level); CellBased{typeof(level)}(level))

"""
    limit!(limiter::GradientLimiter, ∇φ::Grad, φ, work)

Limits the gradient `∇φ` of `φ` in place and exchanges it in parallel runs. `work` is what
`limiter_work(limiter, φ)` returned. A limiter of the neighbour min/max kind implements `limiter_ratio`
only and inherits this pass; others (`FaceBased`, `MFaceBased`) implement `limit!` itself.
"""
limit!(::NoLimiter, ∇φ, φ, work) = nothing
function limit!(lim::GradientLimiter, ∇φ, φ, (hi, lo, λ))
    (; mesh, result) = ∇φ
    (; cells) = mesh
    foreach(x -> x .= φ, (hi, lo))
    neighbour_sum!((d, i, j) -> (φ[j], φ[j]), (hi, lo), mesh; op=(_max, _min), init=identity)
    dims = Val(_mesh_dim(mesh))
    neighbour_sum!(λ, mesh; op=_min, init=_one) do d, i, j
        cell = LimiterCell(cells.volume[i], dims)
        map((Δmax, Δmin, Δface, x) -> limiter_ratio(lim, Δmax, Δmin, Δface, cell, x), hi[i] - φ[i], lo[i] - φ[i], reconstruct(result[i], d), φ[i])
    end
    scale_gradient!(result, λ, mesh)
end
_max(a, b) = max.(a, b)
_min(a, b) = min.(a, b)
_one(a) = one.(a)

# each component's gradient times its factor; a ghost's face list is partial, so it takes its owner's gradient
function scale_gradient!(∇φ, λ, mesh)
    foreach_cell(i -> ∇φ[i] = λ[i] .* ∇φ[i], ∇φ)
    exchange!(mesh, ∇φ)
end

"""
    limiter_work(limiter::GradientLimiter, φ)

Work fields that `limit!(limiter, ...)` needs for a field like `φ`, made when the gradient is bound: by default the
largest and smallest neighbour value and the factor of a limiter of the neighbour min/max kind.
"""
limiter_work(::GradientLimiter, φ) = (zero(φ), zero(φ), zero(φ))

"""
    limiter_ratio(limiter::GradientLimiter, Δmax, Δmin, Δface, cell)

The limiting factor one face asks of its cell, for limiters that inherit the neighbour min/max pass of
`limit!`. `Δmax` and `Δmin` are the largest and smallest neighbour value minus the cell value, `Δface` the
change extrapolated from the cell centre to the face centre with the unlimited gradient (non-zero), and `cell`
gives `cell.volume` and `cell.h`, the cell length scale (cube root of the volume, square root of the area on 2D
meshes). The cell keeps the smallest factor over its faces, and at most 1.
"""
@inline function limiter_ratio(l::CellBased, Δmax, Δmin, Δface, cell)
    r = (Δface > zero(Δface) ? Δmax : Δmin)/Δface
    one(r) - oftype(r, l.level)*(one(r) - r)
end
# 1 where the extrapolated change is round-off of the cell value
@inline limiter_ratio(l, Δmax, Δmin, Δface, cell, φ) =
    abs(Δface) > 10*eps(φ) ? limiter_ratio(l, Δmax, Δmin, Δface, cell) : one(φ)

# length scale computed only by the limiters that read it
struct LimiterCell{V,D}
    volume::V
    dims::Val{D}
end
@inline Base.getproperty(c::LimiterCell, s::Symbol) =
    s === :h ? _length_scale(getfield(c, :volume), getfield(c, :dims)) : getfield(c, s)
@inline _length_scale(V, ::Val{2}) = sqrt(V) # 2D meshes store the cell area as volume
@inline _length_scale(V, ::Val{3}) = cbrt(V)
