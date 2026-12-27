export Rusanov, HLLC, InviscidFlux, ViscousFlux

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
@inline total_energy(ρ, U, p, γ) = p*inv(γ - one(γ)) + ρ*(U⋅U/2)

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

struct InviscidFlux{S,R} <: StateFlux
    scheme::S
    reconstruction::R
end
struct ViscousFlux <: StateFlux end

"""
    InviscidFlux(scheme, reconstruction, W, gas)

The divergence of the inviscid flux of the conserved state `W = (ρ, ρU, ρE)`, a `StateField`, in an explicit equation:
the Riemann solver `scheme` (`Rusanov()`, `HLLC()`) between the values that the convection scheme `reconstruction`
(`Upwind()`, `MUSCL(VanLeer())`) gives for a flux out of and into the cell. `gas` holds the primitives `rho`, `U`, `p`,
`T`, the gradients `gradRho`, `gradU`, `gradP` and the constants `gamma` and `R`. The equation takes the boundary
conditions of `U`, `p` and `T`, which each patch reads together.
"""
InviscidFlux(scheme, reconstruction, W::StateField, gas) =
    (check_scheme(reconstruction); Operator(nothing, W, 1, InviscidFlux(scheme, reconstruction), gas))

"""
    ViscousFlux(μ, κ, W, gas)

The divergence of the viscous flux `(0, τ·n, U·τ·n + κ ∂T/∂n)` of the state `W`, with the face viscosity `μ` and
conductivity `κ`; `gas` holds `U`, `T`, `gradU`, `gradT` and the face velocity `Uf`.
"""
ViscousFlux(μ, κ, W::StateField, gas) = Operator((; μ, κ), W, 1, ViscousFlux(), gas)

@inline function state_flux(s::InviscidFlux, _, g, face)
    UL, UR = face_states(s.reconstruction, g.U, g.gradU, face)
    pL, pR = map(positive, face_states(s.reconstruction, g.p, g.gradP, face))
    ρL, ρR = map(positive, face_states(s.reconstruction, g.rho, g.gradRho, face))
    riemann_flux(s.scheme, UL, UR, pL, pR, ρL, ρR, face.normal, face.area, g.gamma)
end

const FarField = NamedTuple{(:U,:p,:T),<:Tuple{Value,Value,Value}}

@inline function state_flux(s::InviscidFlux, _, g, face, c, laws)
    n, U = face.normal, g.U[face.cell]
    c.U isa Empty && return pressure_flux(zero(face.area), n, face.area) # none
    # a stagnant ghost in backflow: the wall flux p n A would lock the pressure up
    c.U isa Outlet && return ghost_flux(s.scheme, g, face, c, laws, U ⋅ n <= zero(face.area) ? zero(U) : U)
    # the exact flux of an impermeable face: a mirrored ghost injects tangential momentum ∝ a ρ |U_t| at supersonic walls
    (impermeable(c.U) || impermeable(laws.U)) && return pressure_flux(g.p[face.cell], n, face.area)
    laws isa FarField && return far_field_flux(g, face, c, laws)
    Ub = face_value(c.U, laws.U, g.U, face)
    laws.U isa Value && abs(Ub ⋅ n) <= oftype(face.area, 1e-10) && return pressure_flux(g.p[face.cell], n, face.area)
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

# NEW SECTION: the Jacobians of the implicit equation, of the first-order inviscid flux and the thin-layer viscous flux

# f(A) of the Jacobian A = ∂(F·n)/∂W of the Euler flux, by its eigenvalues: u_n, and u_n ± a of the sound waves (R±, L±)
@inline pressure_jacobian(U, γ) = (γ - one(γ))*vcat(SVector(U⋅U/2), -U, SVector(one(γ))) # ∂p/∂W
@inline function euler_jacobian(f, (ρ, U, p), n, γ)
    un, a, H, o = U ⋅ n, sound_speed(γ, p, ρ), (total_energy(ρ, U, p, γ) + p)/ρ, one(p)
    dp, dm = pressure_jacobian(U, γ), a*vcat(SVector(-un), n, SVector(zero(p)))
    sound(s) = (f(un + s*a) - f(un))/(2a^2)*vcat(SVector(o), U + s*a*n, SVector(H + s*a*un))*(dp + s*dm)'
    f(un)*one(SMatrix{5,5,typeof(p),25}) + sound(o) + sound(-o)
end
# the matrix of the dissipation of a Riemann solver between two states: λI, and |A| where the contact is resolved
@inline dissipation(::Rusanov, (ρ, U, p), n, γ) = (abs(U ⋅ n) + sound_speed(γ, p, ρ))*one(SMatrix{5,5,typeof(p),25})
@inline dissipation(::HLLC, w, n, γ) = euler_jacobian(abs, w, n, γ)
@inline gas_state(g, i) = (positive(g.rho[i]), g.U[i], positive(g.p[i]))
@inline function state_jacobian(s::InviscidFlux, _, g, face)
    n, γ, wP, wN = face.normal, g.gamma, gas_state(g, face.P), gas_state(g, face.N)
    half, D = face.area/2, dissipation(s.scheme, map((a, b) -> (a + b)/2, wP, wN), n, γ)
    half*(euler_jacobian(identity, wP, n, γ) + D), half*(euler_jacobian(identity, wN, n, γ) - D)
end
# the pressure on an impermeable face, elsewhere the part of the flux that leaves the cell
@inline function state_jacobian(::InviscidFlux, _, g, face, c, laws)
    P, n, area = face.cell, face.normal, face.area
    o = zero(area)
    c.U isa Empty && return zero(SMatrix{5,5,typeof(area),25})
    impermeable(c.U) || impermeable(laws.U) || return area*euler_jacobian(λ -> max(λ, o), gas_state(g, P), n, g.gamma)
    vcat(SVector(o), area*n, SVector(o))*pressure_jacobian(g.U[P], g.gamma)'
end

# ∂/∂W of the viscous flux out of a cell whose U and T fall to a fixed value, with the conductances M and H (viscosity and
# conductivity times area over distance) of the face
@inline function thin_layer_jacobian(g, i, n, M, H)
    ρ, U = g.rho[i], g.U[i]
    o = zero(SVector{3,typeof(ρ)})
    dU = hcat(-U, one(SMatrix{3,3,typeof(ρ),9}), o)/ρ
    dT = vcat(SVector(U⋅U/2 - g.p[i]/((g.gamma - one(ρ))*ρ)), -U, SVector(one(ρ)))*((g.gamma - one(ρ))/(g.R*ρ))
    dτ = M*(dU + n*(n'*dU)/3)
    -vcat(zero(dT'), dτ, (dτ'*U + H*dT)') # a sum of vectors: that of two adjoints does not compile on a GPU
end
@inline function state_jacobian(::ViscousFlux, (; μ, κ), g, face)
    (; P, N, id, normal, delta, area) = face
    M, H = μ[id]*area/delta, κ[id]*area/delta
    thin_layer_jacobian(g, P, normal, M, H), -thin_layer_jacobian(g, N, normal, M, H)
end
@inline function state_jacobian(::ViscousFlux, (; μ, κ), g, face, c, laws)
    f, area = face.index, face.area
    M = iswall(c.U) && laws.U isa Value ? μ[f]*area/face.delta : zero(area)
    thin_layer_jacobian(g, face.cell, face.normal, M, wall_conductance(laws.T, κ[f], face))
end
# H of the heat flow H(T_w - T_P) by the condition of the temperature
@inline wall_conductance(::Value, κ, face) = κ*face.area/face.delta
@inline wall_conductance((; a, b)::Mixed, κ, face) = κ*face.area*a/(a*face.delta + b)
@inline wall_conductance(law, κ, face) = zero(face.area)

# the viscous flux of the traction τ·n, the face velocity it works on and the heat flow Q through the face
@inline viscous_flux(τn, Uf, Q, area) = (zero(area), τn*area, (Uf ⋅ τn)*area + Q)

@inline function state_flux(::ViscousFlux, (; μ, κ), g, face)
    f, area = face.id, face.area
    ∇U = mean_value(g.gradU, face)
    τn = μ[f]*traction(normal_gradient(g.U, ∇U, face), ∇U, face.normal)
    viscous_flux(τn, mean_value(g.U, face), κ[f]*normal_gradient(g.T, mean_value(g.gradT, face), face)*area, area)
end

@inline function state_flux(::ViscousFlux, (; μ, κ), g, face, c, laws)
    f, P, n, area = face.index, face.cell, face.normal, face.area
    # the law's gradient at a wall only: elsewhere its 1/δ amplifies the stress of a thin cell
    ∇U = iswall(c.U) ? normal_gradient(laws.U, g.U[P], face)*n' : g.gradU[P]
    τn = carries_shear(c.U) ? μ[f]*traction(∇U*n, ∇U, n) : zero(n)
    Q = something(boundary_flux(laws.T, face, one(area), κ[f], g.T[P], nothing, false), zero(area))
    viscous_flux(τn, g.Uf[f], oftype(area, Q), area)
end
