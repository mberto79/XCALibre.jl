# Same neighbourhood bounds as CellBased (Barth-Jespersen), with the smooth per-face function of Venkatakrishnan
# (1995) in place of min(1, ratio); ε² = (K h)³, h = volume^(1/3) (area^(1/2) on 2D meshes).

export Venkatakrishnan

"""
    Venkatakrishnan(K=5.0)

Cell-based gradient limiter with the smooth limiter function of Venkatakrishnan (1995), selected with
`Schemes(limiter=Venkatakrishnan(K))`. Like `CellBased` it scales the cell gradient by one factor in
[0, 1] so that the values extrapolated to the faces stay within the minimum and maximum of the cell and its
face neighbours, but the factor is a smooth function of the ratio of allowed to extrapolated change instead of
`min(1, ratio)`. Limiting therefore starts gradually (the factor is 1 only from a ratio of 2) and does not
switch on and off from one iteration to the next.

`K ≥ 0` controls the threshold ε² = (K h)³ below which differences are not limited, with `h` the cell length
scale (cube root of the volume, square root of the area on 2D meshes). ε² is compared with squared differences of
the limited field, so its effect depends on the units of the field: for velocities and pressures in SI units
and cell sizes well below 1 m it is negligible unless `K` is large. `K = 0` limits all differences.
"""
struct Venkatakrishnan{T<:Real} <: GradientLimiter
    K::T
    Venkatakrishnan{T}(K) where T = new{T}(K)
end
function Venkatakrishnan(K::Real=5.0)
    K ≥ 0 || error("Venkatakrishnan limiter: `K` must be non-negative, got $K")
    Venkatakrishnan{typeof(float(K))}(K)
end
Adapt.adapt_structure(to, l::Venkatakrishnan) = (K = adapt(to, l.K); Venkatakrishnan{typeof(K)}(K))

@inline function limiter_ratio(l::Venkatakrishnan, Δmax, Δmin, Δface, cell)
    Δ = ifelse(Δface > zero(Δface), Δmax, Δmin)
    Kh = oftype(Δ, l.K)*cell.h
    eps2 = Kh*Kh*Kh
    two = one(Δ) + one(Δ)
    ΔΔ = Δ*Δ
    # floatmin: with ε = 0 and φ_P = 0 the guard ϵ underflows and δϕ² can be 0 (0/0)
    den = max(ΔΔ + two*Δface*Δface + Δface*Δ + eps2, floatmin(Δ))
    # the smooth function exceeds 1 for ratios above 2; the pass clips it at 1
    (ΔΔ + eps2 + two*Δface*Δ)/den
end
