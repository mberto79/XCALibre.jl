# Cell-based gradient limiters (Barth-Jespersen family): one factor in [0,1] per cell and component, the minimum over
# its faces of a ratio keeping the extrapolated face value within the min/max of the cell and its neighbours.

export limit!, limited, limiter_ratio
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
    limited(limiter::GradientLimiter, G, i, φ, around)

The gradient `G` of `φ` in cell `i`, limited. A limiter that scales `G` by the smallest factor any face asks for within the largest and smallest value of the cells
around needs [`limiter_ratio`](@ref) only; another has a method of its own, with `fold_neighbours` over the cells `around`.
"""
@inline function limited(lim::GradientLimiter, G, i, φ, around)
    φP, cell = φ[i], LimiterCell(around.cells.volume[i], dimensions(around))
    hi, lo = fold_neighbours(((hi, lo), d, j) -> (φN = φ[j]; (max.(hi, φN), min.(lo, φN))), (φP, φP), i, around)
    λ = fold_neighbours(one.(φP), i, around) do λ, d, j
        min.(λ, map((Δmax, Δmin, Δface, x) -> limiter_ratio(lim, Δmax, Δmin, Δface, cell, x), hi - φP, lo - φP, reconstruct(G, d), φP))
    end
    λ .* G
end
@inline limited(::NoLimiter, G, i, φ, around) = G

"""
    limit!(limiter, ∇φ::Grad, φ)

Sets `∇φ.result` to the limited values of `∇φ`, or of its raw gradient, with the bounds of `φ`; the ghost cells take those of their owners.
"""
function limit!(lim, ∇φ, φ)
    (; mesh, result), G, around = ∇φ, unlimited(∇φ), Around(∇φ.mesh)
    lim isa NoLimiter && G === result && return nothing
    foreach_cell(i -> result[i] = (@inline limited(lim, G[i], i, φ, around)), result)
    exchange!(mesh, result) # the faces of a ghost cell are not all here
end

"""
    limiter_ratio(limiter::GradientLimiter, Δmax, Δmin, Δface, cell)

The limiting factor one face asks of its cell, for limiters that take [`limited`](@ref) as it is. `Δmax` and `Δmin` are the largest and smallest neighbour value minus the cell value, `Δface` the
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
