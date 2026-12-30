export Rusanov, HLLC, InviscidFlux, ViscousFlux, riemann_flux, conserved, physical_flux, wave_speed

# NEW SECTION: the flux between two states of a conservation law

"""
    Rusanov()

The local Lax-Friedrichs flux, `(F_L + F_R)/2 - λ(W_R - W_L)/2` with `λ` the larger `wave_speed` of the two states; of any
conservation law.
"""
struct Rusanov end

"""
    HLLC()

The Harten-Lax-van Leer flux that resolves the contact between two states of a gas, for shear layers and boundary layers.
"""
struct HLLC end

"""
    riemann_flux(solver, law, L, R, n, area)

The flux of a conservation law through a face of unit normal `n` between the states `L` and `R`. `Rusanov()` takes any `law` with
the methods

- `conserved(law, w)`: the conserved state `W` of `w`, a tuple;
- `physical_flux(law, w, n)`: the flux `F(W)⋅n`, a tuple;
- `wave_speed(law, w, n)`: the largest speed of its waves along `n`, relative to the face.
"""
function riemann_flux end
function conserved end
function physical_flux end
function wave_speed end

@inline function riemann_flux(::Rusanov, law, L, R, n, area)
    λ = max(wave_speed(law, L, n), wave_speed(law, R, n))
    map((fl, fr, wl, wr) -> area/2*(fl + fr - λ*(wr - wl)),
        physical_flux(law, L, n), physical_flux(law, R, n), conserved(law, L), conserved(law, R))
end

# NEW SECTION: an ideal gas in conserved variables

# its equations of state in the precision T of a mesh, p = ρRT and e = ∫cᵥ dT from T0
struct PerfectGas{C,T}
    cv::C
    R::T
    T0::T
end
Base.broadcastable(gas::PerfectGas) = Ref(gas)
PerfectGas(T, m::IdealGas) = PerfectGas(in_precision(T, cv(m)), T(_R(m)), _reference(m.cp, zero(T)))
@inline internal_energy(gas::PerfectGas, T) = integral(gas.cv, gas.T0, T)
@inline temperature(gas::PerfectGas, e, guess) = inverse_integral(gas.cv, gas.T0, e, guess)
@inline heat_ratio((; cv, R)::PerfectGas, T) = 1 + R/value_at(cv, T)
@inline density(gas::PerfectGas, p, T) = p/(gas.R*T)
@inline sound_speed(gas::PerfectGas, T) = sqrt(heat_ratio(gas, T)*gas.R*T)

# a state of the gas, its conserved form (ρ, ρU, ρE) and Euler flux
@inline gas_state(gas, ρ, U, p) = (; ρ, U, p, T=p/(ρ*gas.R))
@inline total_energy(gas, (; ρ, U, T)) = ρ*(internal_energy(gas, T) + U⋅U/2)
@inline conserved(gas::PerfectGas, ρ, U, p) = conserved(gas, gas_state(gas, ρ, U, p))
@inline conserved(gas::PerfectGas, w) = (w.ρ, w.ρ*w.U, total_energy(gas, w))
@inline wave_speed(gas::PerfectGas, (; U, T), n) = abs(U ⋅ n) + sound_speed(gas, T)
@inline function physical_flux(gas::PerfectGas, w, n)
    (; ρ, U, p) = w
    un = U ⋅ n
    (ρ*un, ρ*un*U + p*n, (total_energy(gas, w) + p)*un)
end

# velocity, pressure and temperature of the conserved state (ρ, ρU, ρE); an expansion leaves at least a tenth of the temperature
# `T` before it, so that the state stays one of a gas
@inline primitive(gas, W::Tuple, T) = primitive(gas, W..., T)
@inline function primitive(gas, ρ, ρU, ρE, T)
    U = ρU/ρ
    e = max(ρE/ρ - U⋅U/2, internal_energy(gas, T/10))
    T = temperature(gas, e, T)
    U, ρ*gas.R*T, T
end

# Harten-Lax-van Leer Contact, Einfeldt wave speeds; the flux of the region the face is in (Toro 10.4)
@inline function riemann_flux(::HLLC, gas, L, R, n, area)
    unL, unR, aL, aR = L.U ⋅ n, R.U ⋅ n, sound_speed(gas, L.T), sound_speed(gas, R.T)
    SL, SR = min(unL - aL, unR - aR), max(unL + aL, unR + aR)
    S = (R.p - L.p + L.ρ*unL*(SL - unL) - R.ρ*unR*(SR - unR))/(L.ρ*(SL - unL) - R.ρ*(SR - unR)) # contact speed
    z = zero(area)
    SL >= z && return scaled(area, physical_flux(gas, L, n))
    S >= z && return star_flux(gas, SL, S, L, n, area)
    SR >= z && return star_flux(gas, SR, S, R, n, area)
    scaled(area, physical_flux(gas, R, n))
end

# F_K + S_K(W*_K - W_K) of side K, wave speed S_K, contact speed S
@inline function star_flux(gas, SK, S, w, n, area)
    (; ρ, U, p) = w
    un, W = U ⋅ n, conserved(gas, w)
    c = ρ*(SK - un)/(SK - S)
    Wstar = (c, c*(U + (S - un)*n), c*(W[3]/ρ + (S - un)*(S + p/(ρ*(SK - un)))))
    map((f, ws, w) -> area*(f + SK*(ws - w)), physical_flux(gas, w, n), Wstar, W)
end

# NEW SECTION: the fluxes of the equation of a gas state

"""
    InviscidFlux(solver, gas)

The inviscid flux `(ρU, ρU⊗U + pI, (ρE + p)U)` of the conserved state `W = (ρ, ρU, ρE)` of a gas, in `Divergence(F, W; scheme)`:
the Riemann `solver` (`Rusanov()`, `HLLC()`) between the values that the convection `scheme` (`Upwind()`, `MUSCL(VanLeer())`)
gives of density, velocity and pressure either side of a face. `gas` names what it reads: the primitives `rho`, `U`, `p`, `T`, their
gradients `gradRho`, `gradU`, `gradP` (`nothing` where the scheme reads none), the equations of state `law`, and `gravity` with the
cell centres `centre`, or `nothing`.
"""
struct InviscidFlux{S,G} <: StateFlux
    solver::S
    gas::G
end
Adapt.@adapt_structure InviscidFlux

"""
    ViscousFlux(μ, κ, gas)

The viscous flux `(0, τ, τU + κ∇T)` of the state of a gas, with the face viscosity `μ` and conductivity `κ`; `gas` names `U`, `T`,
their gradients `gradU`, `gradT` and the face velocity `Uf`.
"""
struct ViscousFlux{M,K,G} <: StateFlux
    μ::M
    κ::K
    gas::G
end
Adapt.@adapt_structure ViscousFlux
conditions(::Union{InviscidFlux,ViscousFlux}) = (:U, :p, :T)
foot_gradient((; gas)::ViscousFlux, φ) = φ === gas.T ? gas.gradT : φ === gas.U ? gas.gradU : nothing

@inline function state_flux((; solver, gas)::InviscidFlux, face, scheme)
    UL, UR = face_states(scheme, gas.U, gas.gradU, face)
    pL, pR = positive_states(scheme, gas.p, gas.gradP, gas, face)
    ρL, ρR = positive_states(scheme, gas.rho, gas.gradRho, gas, face)
    riemann_flux(solver, gas.law, gas_state(gas.law, ρL, UL, pL), gas_state(gas.law, ρR, UR, pR), face.normal, face.area)
end
# the values of p or ρ either side of a face, those of the cells where the scheme gives none that is positive
@inline function positive_states(scheme, φ, ∇φ, gas, face)
    c = cell_pair(gas.gravity, φ, ∇φ, gas, face)
    map((φf, φc) -> ifelse(φf > zero(φf), φf, φc), face_states(scheme, c, face), (φ[face.P], φ[face.N]))
end
# With gravity p and ρ of the cells are taken to the face as those of a gas at rest at the temperature of the cell, ∇φ = φ g/(RT)
# for both: the two sides of a face are then equal in a gas at rest, which stays at rest
@inline cell_pair(::Nothing, φ, ∇φ, gas, face) = CellPair(φ, ∇φ, face.P, face.N)
@inline function cell_pair(g, φ, ∇φ, gas, face)
    φP, φN = φ[face.P], φ[face.N]
    sP, sN = φP*rest_slope(gas, face.P), φN*rest_slope(gas, face.N)
    (; φ_owner=φP + sP⋅face.dP, φ_neighbour=φN + sN⋅face.dN, ∇φ_owner=_less(∇φ, face.P, sP), ∇φ_neighbour=_less(∇φ, face.N, sN))
end
@inline rest_slope((; gravity, T, law), i) = gravity/(law.R*T[i])
@inline _less(::Nothing, i, slope) = nothing
@inline _less(∇φ, i, slope) = ∇φ[i] - slope
# the state of the cell at its boundary face
@inline state_beside(gas, face) = (r = rest_ratio(gas.gravity, gas, face); P = face.cell; gas_state(gas.law, r*gas.rho[P], gas.U[P], r*gas.p[P]))
@inline rest_ratio(::Nothing, gas, face) = one(face.area)
@inline rest_ratio(g, gas, face) = (r = 1 + rest_slope(gas, face.cell)⋅(face.centre - gas.centre[face.cell]); ifelse(r > 0, r, one(r)))

const GivenState = NamedTuple{<:Any,<:Tuple{Vararg{Value}}} # each of the conditions gives a value
@inline function state_flux((; solver, gas)::InviscidFlux, face, c, laws)
    w, n, area = state_beside(gas, face), face.normal, face.area
    out_of_plane(c.U) && return pressure_flux(zero(area), n, area) # none
    # a stagnant ghost in backflow: the wall flux p n A would lock the pressure up
    outflow(c.U) && return ghost_flux(solver, gas.law, w, face, c, laws, w.U ⋅ n <= zero(area) ? zero(w.U) : w.U)
    # the exact flux of an impermeable face: a mirrored ghost injects tangential momentum ∝ a ρ |U_t| at supersonic walls
    (impermeable(c.U) || impermeable(laws.U)) && return pressure_flux(w.p, n, area)
    laws isa GivenState && return far_field_flux(gas.law, w, face, c, laws)
    Ub = patch_value(c.U, laws.U, w.U, face)
    laws.U isa Value && abs(Ub ⋅ n) <= sqrt(eps(one(area)))*norm(Ub) && return pressure_flux(w.p, n, area) # along the face
    ghost_flux(solver, gas.law, w, face, c, laws, 2*Ub - w.U)
end
@inline pressure_flux(p, n, area) = (zero(p), p*area*n, zero(p))

# the state (ρ, U, p) whose pressure and temperature the conditions give, those of the cell where they give none that is positive
@inline patch_state(gas, U, p, T, w) = (p = ifelse(p > zero(p), p, w.p); T = ifelse(T > zero(T), T, w.T); (; ρ=density(gas, p, T), U, p, T))
# the Riemann flux against a ghost state: velocity UR, the pressure mirrored about its face value, the temperature the face
# value itself (its mirror is unstable at high Mach, where the stagnation temperature of the cell far exceeds T_b)
@inline ghost_flux(solver, gas, w, face, c, laws, UR) = riemann_flux(solver, gas, w,
    patch_state(gas, UR, 2*patch_value(c.p, laws.p, w.p, face) - w.p, patch_value(c.T, laws.T, w.T, face), w), face.normal, face.area)

# the exact flux of the state that the normal Riemann invariants of the cell and of the free stream (U, p, T given) meet in, γ that of the cell
@inline function far_field_flux(gas, w, face, c, laws)
    n, γ = face.normal, heat_ratio(gas, w.T)
    w∞ = patch_state(gas, map((bc, law, φ) -> patch_value(bc, law, φ, face), (c.U, c.p, c.T), (laws.U, laws.p, laws.T), (w.U, w.p, w.T))..., w)
    un, un∞, a, a∞ = w.U ⋅ n, w∞.U ⋅ n, sound_speed(gas, w.T), sound_speed(gas, w∞.T)
    if un∞ >= a∞ || un >= a # supersonic outflow
        wb = w
    elseif un∞ <= -a∞ || un <= -a # supersonic inflow
        wb = w∞
    else
        m = γ - one(γ)
        R⁺, R⁻ = un + 2a/m, un∞ - 2a∞/m
        unb, ab = (R⁺ + R⁻)/2, m*(R⁺ - R⁻)/4 # positive, |un| < a and |un∞| < a∞
        # entropy and tangential velocity from the side the flow comes from
        s, uns, as = unb >= zero(unb) ? (w, un, a) : (w∞, un∞, a∞)
        r = (ab/as)^2 # of the temperatures
        wb = gas_state(gas, s.ρ*r^(1/m), s.U + (unb - uns)*n, s.p*r^(γ/m))
    end
    scaled(face.area, physical_flux(gas, wb, n))
end

# NEW SECTION: the Jacobians of the implicit equation, of the first-order inviscid flux and the thin-layer viscous flux

# f(A) of the Jacobian A = ∂(F·n)/∂W of the Euler flux, by its eigenvalues: u_n, and u_n ± a of the sound waves (R±, L±)
@inline function pressure_jacobian(gas, (; U, T)) # ∂p/∂W
    m = heat_ratio(gas, T) - 1
    vcat(SVector(m*(U⋅U/2 - internal_energy(gas, T)) + gas.R*T), -m*U, SVector(m))
end
@inline function euler_jacobian(f, gas, w, n)
    (; U) = w
    un, a, H, o = U ⋅ n, sound_speed(gas, w.T), (total_energy(gas, w) + w.p)/w.ρ, one(w.p)
    dp, dm = pressure_jacobian(gas, w), a*vcat(SVector(-un), n, SVector(zero(o)))
    sound(s) = (f(un + s*a) - f(un))/(2a^2)*vcat(SVector(o), U + s*a*n, SVector(H + s*a*un))*(dp + s*dm)'
    f(un)*one(SMatrix{5,5,typeof(o),25}) + sound(o) + sound(-o)
end
# the matrix of the dissipation of a Riemann solver between two states: λI, and |A| where the contact is resolved
@inline dissipation(::Rusanov, gas, w, n) = wave_speed(gas, w, n)*one(SMatrix{5,5,typeof(w.p),25})
@inline dissipation(::HLLC, gas, w, n) = euler_jacobian(abs, gas, w, n)
@inline cell_state(gas, i) = gas_state(gas.law, gas.rho[i], gas.U[i], gas.p[i])
@inline function state_jacobian((; solver, gas)::InviscidFlux, face)
    (; law), n = gas, face.normal
    P, N = cell_state(gas, face.P), cell_state(gas, face.N)
    half, D = face.area/2, dissipation(solver, law, gas_state(law, (P.ρ + N.ρ)/2, (P.U + N.U)/2, (P.p + N.p)/2), n)
    half*(euler_jacobian(identity, law, P, n) + D), half*(euler_jacobian(identity, law, N, n) - D)
end
# the pressure on an impermeable face, elsewhere the part of the flux that leaves the cell
@inline function state_jacobian((; gas)::InviscidFlux, face, c, laws)
    w, n, area = cell_state(gas, face.cell), face.normal, face.area
    o = zero(area)
    out_of_plane(c.U) && return zero(SMatrix{5,5,typeof(area),25})
    impermeable(c.U) || impermeable(laws.U) || return area*euler_jacobian(λ -> max(λ, o), gas.law, w, n)
    vcat(SVector(o), area*n, SVector(o))*pressure_jacobian(gas.law, w)'
end

# ∂/∂W of the viscous flux out of a cell whose U and T fall to a fixed value, with the conductances M and H (viscosity and
# conductivity times area over distance) of the face
@inline function thin_layer_jacobian((; law, rho, U, T), i, n, M, H)
    ρ, U, T = rho[i], U[i], T[i]
    o = zero(SVector{3,typeof(ρ)})
    dU = hcat(-U, one(SMatrix{3,3,typeof(ρ),9}), o)/ρ
    dT = vcat(SVector(U⋅U/2 - internal_energy(law, T)), -U, SVector(one(ρ)))*((heat_ratio(law, T) - 1)/(law.R*ρ)) # de/cᵥ
    dτ = M*(dU + n*(n'*dU)/3)
    -vcat(zero(dT'), dτ, (dτ'*U + H*dT)') # a sum of vectors: that of two adjoints does not compile on a GPU
end
@inline function state_jacobian((; μ, κ, gas)::ViscousFlux, face)
    (; P, N, id, normal, delta, area) = face
    M, H = μ[id]*area/delta, κ[id]*area/delta
    thin_layer_jacobian(gas, P, normal, M, H), -thin_layer_jacobian(gas, N, normal, M, H)
end
@inline function state_jacobian((; μ, κ, gas)::ViscousFlux, face, c, laws)
    f, area = face.index, face.area
    M = iswall(c.U) && laws.U isa Value ? μ[f]*area/face.delta : zero(area)
    thin_layer_jacobian(gas, face.cell, face.normal, M, wall_conductance(laws.T, κ[f], face))
end
# H of the heat flow H(T_w - T_P) by the condition of the temperature
@inline wall_conductance(::Value, κ, face) = κ*face.area/face.delta
@inline wall_conductance((; a, b)::Mixed, κ, face) = κ*face.area*a/(a*face.delta + b)
@inline wall_conductance(law, κ, face) = zero(face.area)

# NEW SECTION: the viscous flux

# of the traction τ·n, the face velocity it works on and the heat flow Q through the face
@inline viscous_flux(τn, Uf, Q, area) = (zero(area), τn*area, (Uf ⋅ τn)*area + Q)

@inline function state_flux((; μ, κ, gas)::ViscousFlux, face, scheme)
    f, area = face.id, face.area
    ∇U = mean_value(gas.gradU, face)
    τn = μ[f]*traction(normal_gradient(gas.U, ∇U, face), ∇U, face.normal)
    viscous_flux(τn, mean_value(gas.U, face), κ[f]*normal_gradient(gas.T, mean_value(gas.gradT, face), face)*area, area)
end

@inline function state_flux((; μ, κ, gas)::ViscousFlux, face, c, laws)
    f, P, n, area = face.index, face.cell, face.normal, face.area
    # the law's gradient at a wall only: elsewhere its 1/δ amplifies the stress of a thin cell
    ∇U = iswall(c.U) ? normal_gradient(c.U, laws.U, at_foot(gas.U[P], gas.gradU[P], face), face)*n' : gas.gradU[P]
    τn = carries_shear(c.U) ? μ[f]*traction(∇U*n, ∇U, n) : zero(n)
    Q = something(boundary_flux(laws.T, face, one(area), κ[f], at_foot(gas.T[P], gas.gradT[P], face), nothing, false), zero(area))
    viscous_flux(τn, gas.Uf[f], oftype(area, Q), area)
end
