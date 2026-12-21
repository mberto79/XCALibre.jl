export MULES, mules!, LocalExtrema

"""
    LocalExtrema(lo, hi)

Bounds of a [`mules!`](@ref) transport: the extrema of the old values over each cell and its neighbours, within
`[lo, hi]`, so no new extremum appears. Fixed bounds are given as a tuple `(lo, hi)`.
"""
struct LocalExtrema{T}
    lo::T
    hi::T
end
LocalExtrema(lo::Real, hi::Real) = LocalExtrema{promote_type(typeof(lo), typeof(hi))}(lo, hi)

"""
    MULES(ψ; region, bcs, bounds, sources=nothing)

Bounded explicit transport of the cell field `ψ` (MULES, Zalesak's flux limiter), from its old level
`old(ψ)`, run by [`mules!`](@ref): `bounds` is a [`LocalExtrema`](@ref) or `(lo, hi)`, `sources` the
`Su + Sp ψ` of `ψ` (`Sp` implicit) or `nothing`. `flux` holds the limited face flux of the last step.
"""
struct MULES{F,O,Φ,B,S,BC,W,M,C}
    ψ::F
    old::O
    flux::Φ
    bounds::B
    sources::S
    bcs::BC
    work::W
    mesh::M
    clock::C
end
function MULES(ψ; region, bcs, bounds, sources=nothing)
    m = region_mesh(region)
    work = NamedTuple(k => ScalarField(m) for k ∈ (:divϕ, :divψϕ, :ψstar, :Pplus, :Pminus, :Rplus, :Rminus, :ψmax, :ψmin))
    MULES(ψ, old(region, ψ), FaceScalarField(m), _in(eltype(ψ.values), bounds), sources, bcs, work, m, region.clock)
end
# bounds in the precision of ψ
_in(T, b::LocalExtrema) = LocalExtrema(T(b.lo), T(b.hi))
_in(T, (lo, hi)::Tuple) = (T(lo), T(hi))

"""
    mules!(m::MULES, ϕ, ϕL, ϕA)

One step of `∂ψ/∂t + ∇·(ψϕ) - ψ∇·ϕ = Su + Sp ψ`: `ψ = ψ⁰ - Δt(∇·ψϕ - ψ⁰∇·ϕ)` with the face flux
`ψϕ = ϕL + λϕA` (`m.flux`), the low-order flux `ϕL` plus the anti-diffusive flux `ϕA` limited face by face
(`λ ∈ [0, 1]`, written back to `ϕA`) so that `ψ` stays within the bounds. Boundary faces carry no `ϕA` but
across a connection. On a distributed mesh the ghost cells take their owners' `ψ`.
"""
function mules!(m::MULES, ϕ, ϕL, ϕA)
    (; ψ, flux, sources, bcs, mesh) = m
    ψ⁰, dt = m.old, m.clock.dt
    (; divϕ, divψϕ) = m.work
    zero_boundary_faces!(ϕA, bcs)
    div!(Div(ϕ; mesh, result=divϕ))
    limit!(m, mesh, ϕA, ϕL)
    @. flux = ϕL + ϕA
    div!(Div(flux; mesh, result=divψϕ))
    @. ψ = ψ⁰ - dt*(divψϕ - ψ⁰*divϕ) # ψ⁰∇·ϕ keeps a uniform ψ uniform where ∇·ϕ ≠ 0
    implicit_sources!(ψ, sources, dt)
    exchange!(mesh, ψ)
end

# ψ = (ψ + Δt Su)/(1 - Δt Sp)
implicit_sources!(ψ, ::Nothing, dt) = nothing
implicit_sources!(ψ, s, dt) = (@. ψ = (ψ + dt*s.Su)/(1 - dt*s.Sp); nothing)

# R± the fractions of the in/out anti-diffusive fluxes P± that the room of the predicted ψ* to its bounds allows
function limit!(m::MULES, mesh, ϕA, ϕL)
    (; sources, bcs) = m
    ψ⁰, dt = m.old, m.clock.dt
    (; divϕ, ψstar, Pplus, Pminus, Rplus, Rminus, ψmax, ψmin) = m.work
    bounds!(ψmax, ψmin, m.bounds, ψ⁰, mesh, bcs)
    surface_sum!((ψstar, Pplus, Pminus), mesh) do f, s, i, j
        a = s*ϕA[f]
        (s*ϕL[f], max(-a, zero(a)), max(a, zero(a)))
    end
    V = mesh.cell_volume
    foreach_cell(i -> ψstar[i] = ψ⁰[i] - dt/V[i]*ψstar[i] + dt*ψ⁰[i]*divϕ[i], ψstar)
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
