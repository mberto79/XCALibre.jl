export mules!, LocalExtrema

"""
    LocalExtrema(lo, hi)

Bounds of a [`mules!`](@ref) transport: the extrema of the old values over each cell and its neighbours, within
`[lo, hi]`, so no new extremum appears. Fixed bounds are given as a tuple `(lo, hi)`.
"""
struct LocalExtrema{T}
    lo::T
    hi::T
end

"""
    mules!(ψ, ψϕ, ψ⁰, ϕ, ϕL, ϕA, bounds, sources, dt, mesh, bcs, work)

Bounded explicit transport (MULES, Zalesak's flux limiter): `ψ = ψ⁰ - Δt(∇·ψϕ - ψ⁰∇·ϕ)` with the sources `Su + Sp ψ`
(`Sp` implicit) of `sources` (or `nothing`). The face flux `ψϕ = ϕL + λϕA` is the low-order flux `ϕL` plus the
anti-diffusive flux `ϕA` limited face by face (`λ ∈ [0, 1]`, written back to `ϕA`) so that `ψ` stays within `bounds`
(a [`LocalExtrema`](@ref) or `(lo, hi)`). Boundary faces carry no `ϕA` but across a connection. `work` holds the
cell fields `divϕ`, `divψϕ`, `ψstar`, `Pplus`, `Pminus`, `Rplus`, `Rminus`, `ψmax`, `ψmin`. On a distributed mesh the
ghost cells take their owners' `ψ`.
"""
function mules!(ψ, ψϕ, ψ⁰, ϕ, ϕL, ϕA, bounds, sources, dt, mesh, bcs, work)
    (; divϕ, divψϕ) = work
    zero_boundary_faces!(ϕA, bcs)
    div!(Div(ϕ; mesh, result=divϕ))
    mules_limit!(ϕA, ψ⁰, ϕL, divϕ, bounds, sources, dt, mesh, bcs, work)
    @. ψϕ = ϕL + ϕA
    div!(Div(ψϕ; mesh, result=divψϕ))
    @. ψ = ψ⁰ - dt*(divψϕ - ψ⁰*divϕ) # ψ⁰∇·ϕ keeps a uniform ψ uniform where ∇·ϕ ≠ 0
    implicit_sources!(ψ, sources, dt)
    exchange!(mesh, ψ)
end

# ψ = (ψ + Δt Su)/(1 - Δt Sp)
implicit_sources!(ψ, ::Nothing, dt) = nothing
implicit_sources!(ψ, s, dt) = (@. ψ = (ψ + dt*s.Su)/(1 - dt*s.Sp); nothing)

# R± the fractions of the in/out anti-diffusive fluxes P± that the room of the predicted ψ* to its bounds allows
function mules_limit!(ϕA, ψ⁰, ϕL, divϕ, bounds, sources, dt, mesh, bcs, work)
    (; ψstar, Pplus, Pminus, Rplus, Rminus, ψmax, ψmin) = work
    bounds!(ψmax, ψmin, bounds, ψ⁰, mesh, bcs)
    surface_sum!((ψstar, Pplus, Pminus), mesh) do f, s, i, j
        a = s*ϕA[f]
        (s*ϕL[f], max(-a, zero(a)), max(a, zero(a)))
    end
    V = mesh.cell_volume
    foreach_cell(i -> ψstar[i] = ψ⁰[i] - dt/V[i]*ψstar[i], ψstar)
    @. ψstar += dt*ψ⁰*divϕ
    implicit_sources!(ψstar, sources, dt)
    Sp = _implicit_part(sources)
    foreach_cell(ψstar) do i
        Rplus[i] = _fraction(_room(max(zero(dt), ψmax[i] - ψstar[i])*V[i]/dt, Sp, i, dt), Pplus[i])
        Rminus[i] = _fraction(_room(max(zero(dt), ψstar[i] - ψmin[i])*V[i]/dt, Sp, i, dt), Pminus[i])
    end
    exchange!(mesh, (Rplus, Rminus)) # a face reads the cell across it
    face_term!(mesh, ϕA, _limited, bcs, ϕA, Rplus, Rminus)
end

bounds!(ψmax, ψmin, (lo, hi)::Tuple, ψ, mesh, bcs) = (fill!(ψmax.values, hi); fill!(ψmin.values, lo))

function bounds!(ψmax, ψmin, b::LocalExtrema, ψ, mesh, bcs)
    @. ψmax = ψ
    @. ψmin = ψ
    surface_sum!((f, s, i, j) -> (ψ[j], ψ[j]), (ψmax, ψmin), mesh; op=(max, min), init=identity, boundary=nothing)
    @. ψmax = min(b.hi, ψmax)
    @. ψmin = max(b.lo, ψmin)
    connection_loop!(_widen_bounds!, mesh, bcs, ψ, ψmax, ψmin, b)
end

# a connection widens the bounds of each of its cells with the cell across
@inline function _widen_bounds!(fID, pfID, cID, pcID, transform, faces, cells, ψ, ψmax, ψmin, b)
    _widen!(ψmax, ψmin, cID, ψ[pcID], b)
    _widen!(ψmax, ψmin, pcID, ψ[cID], b)
end

@inline function _widen!(ψmax, ψmin, cID, a, b)
    atomic_max!(ψmax.values, cID, min(b.hi, a))
    atomic_min!(ψmin.values, cID, max(b.lo, a))
end

_implicit_part(::Nothing) = nothing
_implicit_part(s) = s.Sp
# an implicit Sp scales the room ψ* leaves to its bounds by 1 - Δt Sp
@inline _room(q, ::Nothing, i, dt) = q
@inline _room(q, Sp, i, dt) = q*(1 - dt*Sp[i])
# the fraction of the flux P the room Q allows
@inline _fraction(Q, P) = P > eps(P) ? clamp(Q/P, zero(P), one(P)) : one(P)

# boundary faces (c1 = c2) unlimited: only connections carry anti-diffusive flux there
@inline function _limited(fID, c1, c2, delta, faces, ϕA, Rplus, Rminus)
    fA = ϕA[fID]
    c1 == c2 && return fA
    fA * (fA > 0 ? min(Rplus[c2], Rminus[c1]) : min(Rplus[c1], Rminus[c2]))
end
