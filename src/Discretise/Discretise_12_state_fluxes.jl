export Rusanov, HLLC, Flux, ViscousFlux

# NEW SECTION: Riemann solvers a user picks

"""Rusanov (Local Lax-Friedrichs) flux scheme."""
struct Rusanov end

"""HLLC (Harten-Lax-van Leer Contact) flux scheme."""
struct HLLC end

# NEW SECTION: An ideal gas in conserved variables

# the floor that keeps density, pressure and temperature positive in strong expansions
@inline positive(x) = max(x, oftype(x, 1e-10))
@inline sound_speed(γ, p, ρ) = sqrt(γ*p/ρ)
@inline gas_density(p, T, R) = p/(R*T)
@inline total_energy(ρ, U, p, γ) = p/(γ - one(γ)) + ρ*(U⋅U/2)

# velocity, pressure and temperature of the conserved state (ρ, ρU, ρE)
@inline function primitive(ρ, ρU, ρE, γ, R)
    U = ρU/ρ
    p = positive((γ - one(γ))*(ρE - ρ*(U⋅U/2)))
    U, p, positive(p/(ρ*R))
end

# NEW SECTION: Riemann solvers: the flux (ρ, ρU, ρE)·n A between a left and a right state

# the conserved state W = (ρ, ρU, ρE) of the primitives, and its Euler flux F(W)·n through the unit normal n
@inline conserved(ρ, U, p, γ) = (ρ, ρ*U, total_energy(ρ, U, p, γ))
@inline euler_flux(ρ, U, p, ρE, n) = (un = U ⋅ n; (ρ*un, ρ*un*U + p*n, (ρE + p)*un))
@inline scaled(a, F) = a*F
@inline scaled(a, F::Tuple) = map(f -> a*f, F)

# F = (F_L + F_R)/2 - λ(W_R - W_L)/2, λ the largest wave speed |u_n| + a
@inline function riemann_flux(::Rusanov, UL, UR, pL, pR, ρL, ρR, n, area, γ)
    WL, WR = conserved(ρL, UL, pL, γ), conserved(ρR, UR, pR, γ)
    FL, FR = euler_flux(ρL, UL, pL, WL[3], n), euler_flux(ρR, UR, pR, WR[3], n)
    λ = max(abs(UL ⋅ n) + sound_speed(γ, pL, ρL), abs(UR ⋅ n) + sound_speed(γ, pR, ρR))
    half = oftype(area, 0.5)
    map((fl, fr, wl, wr) -> area*(half*(fl + fr) - half*λ*(wr - wl)), FL, FR, WL, WR)
end

# Harten-Lax-van Leer Contact, Einfeldt wave speeds; the flux of the region the face is in (Toro 10.4)
@inline function riemann_flux(::HLLC, UL, UR, pL, pR, ρL, ρR, n, area, γ)
    unL, unR = UL ⋅ n, UR ⋅ n
    aL, aR = sound_speed(γ, pL, ρL), sound_speed(γ, pR, ρR)
    WL, WR = conserved(ρL, UL, pL, γ), conserved(ρR, UR, pR, γ)
    SL, SR = min(unL - aL, unR - aR), max(unL + aL, unR + aR)
    S = (pR - pL + ρL*unL*(SL - unL) - ρR*unR*(SR - unR))/(ρL*(SL - unL) - ρR*(SR - unR)) # contact speed
    z = zero(area)
    SL >= z && return scaled(area, euler_flux(ρL, UL, pL, WL[3], n))
    S >= z && return star_flux(SL, S, ρL, UL, pL, WL, n, area)
    SR >= z && return star_flux(SR, S, ρR, UR, pR, WR, n, area)
    scaled(area, euler_flux(ρR, UR, pR, WR[3], n))
end

# F_K + S_K(W*_K - W_K) of side K, wave speed S_K, contact speed S
@inline function star_flux(SK, S, ρ, U, p, W, n, area)
    un = U ⋅ n
    c = ρ*(SK - un)/(SK - S)
    Wstar = (c, c*(U + (S - un)*n), c*(W[3]/ρ + (S - un)*(S + p/(ρ*(SK - un)))))
    map((f, ws, w) -> area*(f + SK*(ws - w)), euler_flux(ρ, U, p, W[3], n), Wstar, W)
end

# NEW SECTION: the terms of the equation of a gas state: inviscid and viscous flux

# a flux of a `StateField`: `state_flux` between two cells and at a boundary face
abstract type StateFlux end

struct Flux{S,R} <: StateFlux
    scheme::S
    reconstruction::R
end
struct ViscousFlux <: StateFlux end

"""
    Flux(scheme, reconstruction, W, gas)

The divergence of the inviscid flux of the conserved state `W = (ρ, ρU, ρE)`, a `StateField`, in an explicit equation:
the Riemann solver `scheme` (`Rusanov()`, `HLLC()`) between the values that the convection scheme `reconstruction`
(`Upwind()`, `MUSCL(VanLeer())`) gives for a flux out of and into the cell. `gas` holds the primitives `rho`, `U`, `p`,
`T`, the gradients `gradRho`, `gradU`, `gradP` and the constants `gamma` and `R`. The equation takes the boundary
conditions of `U`, `p` and `T`, which each patch reads together.
"""
Flux(scheme, reconstruction, W::StateField, gas) =
    (check_scheme(reconstruction); Operator(nothing, W, 1, Flux(scheme, reconstruction), gas))

"""
    ViscousFlux(μ, κ, W, gas)

The divergence of the viscous flux `(0, τ·n, U·τ·n + κ ∂T/∂n)` of the state `W`, with the face viscosity `μ` and
conductivity `κ`; `gas` holds `U`, `T`, `gradU`, `gradT` and the face velocity `Uf`.
"""
ViscousFlux(μ, κ, W::StateField, gas) = Operator((; μ, κ), W, 1, ViscousFlux(), gas)

# the flux of a term through a face between two cells, and through a boundary face by the conditions `c` of its patch
@inline face_flux(t::Operator{<:Any,<:Any,<:Any,<:StateFlux}, face, gDiff) = scaled(t.sign, state_flux(t.type, t.flux, t.grad, face))
@inline function patch_flux(t::Operator{<:Any,<:Any,<:Any,<:StateFlux}, c, face, step)
    laws = map(bc -> boundary_law(bc, face, patch_data(bc), (; step.time)), c)
    scaled(t.sign, state_flux(t.type, t.flux, t.grad, face, c, laws))
end

# the values of a scheme either side of a face: for a flux out of its owner, and into it
@inline function face_states(s, φ, ∇φ, face)
    c, out = CellPair(φ, ∇φ, face.P, face.N), one(face.area)
    face_value(s, face, out, c), face_value(s, face, -out, c)
end
# the value a condition and its law give at boundary face `face`
@inline face_value(bc, law, φ::AbstractField, face) = (φP = φ[face.cell]; convert(typeof(φP), face_value(bc, law, φP, face)))

@inline function state_flux(s::Flux, _, g, face)
    UL, UR = face_states(s.reconstruction, g.U, g.gradU, face)
    pL, pR = map(positive, face_states(s.reconstruction, g.p, g.gradP, face))
    ρL, ρR = map(positive, face_states(s.reconstruction, g.rho, g.gradRho, face))
    riemann_flux(s.scheme, UL, UR, pL, pR, ρL, ρR, face.normal, face.area, g.gamma)
end

const FarField = NamedTuple{(:U,:p,:T),<:Tuple{Value,Value,Value}}

@inline function state_flux(s::Flux, _, g, face, c, laws)
    n, U = face.normal, g.U[face.cell]
    # a stagnant ghost in backflow: the wall flux p n A would lock the pressure up
    c.U isa Outlet && return ghost_flux(s.scheme, g, face, c, laws, U ⋅ n <= zero(face.area) ? zero(U) : U)
    # the exact flux of an impermeable face: a mirrored ghost injects tangential momentum ∝ a ρ |U_t| at supersonic walls
    (impermeable(c.U) || laws.U isa Tangential) && return pressure_flux(g.p[face.cell], n, face.area)
    laws isa FarField && return far_field_flux(g, face, c, laws)
    Ub = face_value(c.U, laws.U, g.U, face)
    abs(Ub ⋅ n) <= oftype(face.area, 1e-10) && return pressure_flux(g.p[face.cell], n, face.area)
    ghost_flux(s.scheme, g, face, c, laws, 2*Ub - U)
end
@inline pressure_flux(p, n, area) = (zero(p), p*area*n, zero(p))

# the Riemann flux against a ghost state: velocity UR, the pressure mirrored about its face value, the temperature the face
# value itself (its mirror is unstable at high Mach, where the stagnation temperature of the cell far exceeds T_b)
@inline function ghost_flux(scheme, g, face, c, laws, UR)
    P = face.cell
    pR = positive(2*face_value(c.p, laws.p, g.p, face) - g.p[P])
    TR = positive(face_value(c.T, laws.T, g.T, face))
    riemann_flux(scheme, g.U[P], UR, g.p[P], pR, g.rho[P], positive(gas_density(pR, TR, g.R)), face.normal, face.area, g.gamma)
end

# the exact flux of the state that the normal Riemann invariants of the cell and of the free stream (U, p, T given) meet in
@inline function far_field_flux(g, face, c, laws)
    P, n, γ = face.cell, face.normal, g.gamma
    U, p, ρ = g.U[P], g.p[P], g.rho[P]
    U∞ = face_value(c.U, laws.U, g.U, face)
    p∞ = positive(face_value(c.p, laws.p, g.p, face))
    ρ∞ = gas_density(p∞, positive(face_value(c.T, laws.T, g.T, face)), g.R)
    un, un∞, a, a∞ = U ⋅ n, U∞ ⋅ n, sound_speed(γ, p, ρ), sound_speed(γ, p∞, ρ∞)
    if un∞ >= a∞ || un >= a # supersonic outflow
        Ub, pb, ρb = U, p, ρ
    elseif un∞ <= -a∞ || un <= -a # supersonic inflow
        Ub, pb, ρb = U∞, p∞, ρ∞
    else
        m = γ - one(γ)
        R⁺, R⁻ = un + 2a/m, un∞ - 2a∞/m
        unb, ab = (R⁺ + R⁻)/2, positive(m*(R⁺ - R⁻)/4)
        # entropy and tangential velocity from the side the flow comes from
        Us, uns, ρs, as = unb >= zero(unb) ? (U, un, ρ, a) : (U∞, un∞, ρ∞, a∞)
        ρb = ρs*(ab/as)^(2/m)
        Ub, pb = Us + (unb - uns)*n, ρb*ab^2/γ
    end
    scaled(face.area, euler_flux(ρb, Ub, pb, total_energy(ρb, Ub, pb, γ), n))
end

# the viscous flux of the traction τ·n, the face velocity it works on and the heat flow Q through the face
@inline viscous_flux(τn, Uf, Q, area) = (zero(area), τn*area, (Uf ⋅ τn)*area + Q)
@inline traction(μ, ∇Un, ∇U, n) = μ*(∇Un + dev2(∇U')*n)

# ∇φ·n of a face between two cells: their difference along e, the rest of n from the mean gradient ∇φf
@inline function normal_gradient(φ::AbstractField, ∇φf, face)
    (; e, normal) = face
    en = e ⋅ normal
    (φ[face.N] - φ[face.P])/face.delta*en + reconstruct(∇φf, normal - en*e)
end
@inline mean_value(φ, face) = (φ[face.P] + φ[face.N])/2

@inline function state_flux(::ViscousFlux, (; μ, κ), g, face)
    f, area = face.id, face.area
    ∇U = mean_value(g.gradU, face)
    τn = traction(μ[f], normal_gradient(g.U, ∇U, face), ∇U, face.normal)
    viscous_flux(τn, mean_value(g.U, face), κ[f]*normal_gradient(g.T, mean_value(g.gradT, face), face)*area, area)
end

@inline function state_flux(::ViscousFlux, (; μ, κ), g, face, c, laws)
    f, P, n, area = face.index, face.cell, face.normal, face.area
    # the law's gradient at a wall only: elsewhere its 1/δ amplifies the stress of a thin cell
    ∇U = iswall(c.U) ? normal_gradient(laws.U, g.U[P], face)*n' : g.gradU[P]
    τn = carries_shear(c.U) ? traction(μ[f], ∇U*n, ∇U, n) : zero(n)
    Q = something(boundary_flux(laws.T, face, one(area), κ[f], g.T[P], nothing, false), zero(area))
    viscous_flux(τn, g.Uf[f], oftype(area, Q), area)
end
