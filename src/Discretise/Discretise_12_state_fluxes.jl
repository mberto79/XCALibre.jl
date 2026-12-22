export Rusanov, HLLC, MUSCL, Flux, ViscousFlux

# BC dispatch keys on bc_U: inviscid Wall/Slip/Symmetry use the exact Euler wall flux F=(0, p·n·A, 0), Dirichlet ghost UR=2*U_bc-UL,
# Outlet backflow a stagnant ghost; the viscous wall heat flux is κ ∂T/∂n of the law of bc_T.
# NEW SECTION: Flux scheme selector types

"""Rusanov (Local Lax-Friedrichs) flux scheme."""
struct Rusanov end

"""HLLC (Harten-Lax-van Leer Contact) flux scheme."""
struct HLLC end

# NEW SECTION: Spatial reconstruction types

"""
    MUSCL{L}()

2nd-order MUSCL reconstruction with slope limiter `L` (a `FluxLimiter`: VanLeer, MinMod, or Superbee).
Set via `Godunov(reconstruction=MUSCL{VanLeer}())`.
"""
struct MUSCL{L}
    MUSCL{L}() where L = new{L}()
end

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

# NEW SECTION: MUSCL reconstruction of the face states

# Scalar MUSCL reconstruction using pre-computed gradient projections onto dLR = delta*e.
# Returns reconstructed face values (left, right) with TVD slope limiter.
@inline function _muscl_scalar(lim, φL::TF, φR::TF, projL::TF, projR::TF) where TF
    Δ = φR - φL
    abs(Δ) < TF(1e-30) && return φL, φR
    rL   = TF(2) * projL / Δ - one(TF)
    rR   = TF(2) * projR / Δ - one(TF)
    half = TF(0.5)
    return φL + half * limiter_value(lim, rL) * Δ,
           φR - half * limiter_value(lim, rR) * Δ
end

"""1st-order reconstruction — returns cell-centred values unchanged."""
@inline face_states(::Upwind, rhoL, rhoR, UL, UR, pL, pR, args...) = rhoL, rhoR, UL, UR, pL, pR

"""
2nd-order MUSCL reconstruction with slope limiter `L`.
Slope ratio (Darwish & Moukalled): r = 2*(∇φ·dLR)/Δ − 1.
Velocity components reconstructed via gradU * dLR (matrix–vector product).
ρ and p clamped to positive floor to prevent NaN in sqrt(γp/ρ).
"""
@inline function face_states(
    ::MUSCL{L},
    rhoL::TF, rhoR::TF,
    UL::SV,   UR::SV,
    pL::TF,   pR::TF,
    gradRhoL, gradRhoR,
    gradUL,   gradUR,
    gradPL,   gradPR,
    dLR
) where {TF, SV<:SVector{3,TF}, L}
    lim = L()
    rhoLf, rhoRf = _muscl_scalar(lim, rhoL, rhoR, gradRhoL ⋅ dLR, gradRhoR ⋅ dLR)
    pLf, pRf = _muscl_scalar(lim, pL, pR, gradPL ⋅ dLR, gradPR ⋅ dLR)
    # gradU is SMatrix{3,3} (M[i,j]=∂U_i/∂x_j); M*dLR projects each component
    projUL = gradUL * dLR
    projUR = gradUR * dLR
    UxLf, UxRf = _muscl_scalar(lim, UL[1], UR[1], projUL[1], projUR[1])
    UyLf, UyRf = _muscl_scalar(lim, UL[2], UR[2], projUL[2], projUR[2])
    UzLf, UzRf = _muscl_scalar(lim, UL[3], UR[3], projUL[3], projUR[3])
    return positive(rhoLf), positive(rhoRf),
           SVector{3,TF}(UxLf, UyLf, UzLf), SVector{3,TF}(UxRf, UyRf, UzRf),
           positive(pLf), positive(pRf)
end

# NEW SECTION: Ghost states of the boundary conditions

# velocity: the image 2U_b - U of a fixed value, the mirror of a symmetry plane, else the cell value
@inline ghost_velocity(bc::Union{Wall,AbstractDirichlet}, U::SV, n) where SV = 2*SV(bc.value) - U
@inline ghost_velocity(bc::Union{Symmetry,Slip}, U, n) = U - 2*(U ⋅ n)*n
@inline ghost_velocity(bc::AbstractBoundary, U, n) = U

# pressure: the image of a fixed value, else the cell value
@inline ghost_pressure(bc::Dirichlet, p::TF, n) where TF = 2*TF(bc.value) - p
@inline ghost_pressure(bc::AbstractBoundary, p, n) = p

# temperature: a fixed value itself, not its image (unstable at high Mach, where the stagnation temperature of the cell
# far exceeds T_b), else the cell value
@inline ghost_temperature(bc::Union{Dirichlet,FixedTemperature}, T::TF) where TF = TF(bc.value)
@inline ghost_temperature(bc::AbstractBoundary, T) = T

# at face i and `time`: conditions given as functions of position and time; a prescribed normal gradient g mirrors
# velocity and pressure about the face (face value φ + gδ), the temperature ghost is that face value
@inline ghost_velocity(bc, face, U, n, time, i) = ghost_velocity(bc, U, n)
@inline ghost_pressure(bc, face, p, n, time, i) = ghost_pressure(bc, p, n)
@inline ghost_temperature(bc, face, T, time, i) = ghost_temperature(bc, T)
@inline at_face(bc, face, time, i, ::Type{TF}) where TF = bc.value(face.centre, TF(time), i)
@inline ghost_velocity(bc::DirichletFunction, face, U::SV, n, time, i) where SV = 2*SV(at_face(bc, face, time, i, eltype(SV))) - U
@inline ghost_pressure(bc::DirichletFunction, face, p::TF, n, time, i) where TF = 2*TF(at_face(bc, face, time, i, TF)) - p
@inline ghost_temperature(bc::DirichletFunction, face, T::TF, time, i) where TF = TF(at_face(bc, face, time, i, TF))
@inline ghost_velocity(bc::NeumannFunction, face, U::SV, n, time, i) where SV =
    U + 2*eltype(SV)(face.delta)*SV(at_face(bc, face, time, i, eltype(SV)))
@inline ghost_pressure(bc::NeumannFunction, face, p::TF, n, time, i) where TF = p + 2*TF(face.delta)*TF(at_face(bc, face, time, i, TF))
@inline ghost_temperature(bc::NeumannFunction, face, T::TF, time, i) where TF = T + TF(face.delta)*TF(at_face(bc, face, time, i, TF))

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

struct Flux{S,R}
    scheme::S
    reconstruction::R
end
struct ViscousFlux end

"""
    Flux(scheme, reconstruction, W, gas)

The divergence of the inviscid flux of the conserved state `W = (ρ, ρU, ρE)`, a `StateField`, in an explicit equation:
the Riemann solver `scheme` (`Rusanov()`, `HLLC()`) between the face states that `reconstruction` gives. `gas` holds
the primitives `rho`, `U`, `p`, `T`, the gradients `gradRho`, `gradU`, `gradP` and the constants `gamma` and `R`. The
equation takes the boundary conditions of `U`, `p` and `T`, which each patch reads together.
"""
Flux(scheme, reconstruction, W::StateField, gas) = Operator(nothing, W, 1, Flux(scheme, reconstruction), gas)

"""
    ViscousFlux(μ, κ, W, gas)

The divergence of the viscous flux `(0, τ·n, U·τ·n + κ ∂T/∂n)` of the state `W`, with the face viscosity `μ` and
conductivity `κ`; `gas` holds `U`, `T`, `gradU`, `gradT` and the face velocity `Uf`.
"""
ViscousFlux(μ, κ, W::StateField, gas) = Operator((; μ, κ), W, 1, ViscousFlux(), gas)

const StateFlux = Union{Flux,ViscousFlux}

# the flux of a term through a face between two cells, and through a boundary face by the conditions `c` of its patch
@inline face_flux(t::Operator{<:Any,<:Any,<:Any,<:StateFlux}, face, gDiff) = scaled(t.sign, state_flux(t.type, t, t.grad, face))
@inline patch_flux(t::Operator{<:Any,<:Any,<:Any,<:StateFlux}, c, face, step) =
    scaled(t.sign, state_flux(t.type, t, (; t.grad..., step.time), c, face))

@inline _no_flux(a) = (zero(a), zero(SVector{3,typeof(a)}), zero(a))
@inline _wall_flux(p, area, normal) = (zero(p), p*area*normal, zero(p))

# the Riemann flux between the reconstructed states either side of an interior face
@inline function state_flux(s::Flux, t, g, face)
    (; area, normal, e, delta) = face
    L, R = face.P, face.N
    rhoL, rhoR, UL, UR, pL, pR = face_states(s.reconstruction, g.rho[L], g.rho[R], g.U[L], g.U[R], g.p[L], g.p[R],
        g.gradRho[L], g.gradRho[R], g.gradU[L], g.gradU[R], g.gradP[L], g.gradP[R], delta*e)
    riemann_flux(s.scheme, UL, UR, pL, pR, rhoL, rhoR, normal, area, g.gamma)
end

@inline state_flux(s::Flux, t, g, c, face) = inviscid_flux(s.scheme, c.U, c.p, c.T, g, face, face.cell, face.patch_index)

# Impermeable walls (Wall, Slip, Symmetry): exact Euler wall flux, U·n=0 → F=(0, p*n*A, 0). A Riemann solve with a
# mirror ghost (U_R=-U_L) injects spurious tangential momentum ∝ a*ρ*|U_tang|, causing velocity blow-up at supersonic walls.
@inline inviscid_flux(scheme, bc_U::Union{Wall,Slip,Symmetry}, bc_p, bc_T, g, face, c, i) =
    _wall_flux(g.p[c], face.area, face.normal)

# Outlet: outflow (un_L > 0) UR=UL, so with Zerogradient bc_p/bc_T L=R and the flux is exact. Backflow (un_L ≤ 0): stagnant
# ghost UR=0 at the bc_p/bc_T thermodynamic state, which avoids the wall-flux pressure lock-up (p*n*A feedback loop).
@inline function inviscid_flux(scheme, bc_U::Outlet, bc_p, bc_T, g, face, c, i)
    UL = g.U[c]
    ghost_flux(scheme, bc_p, bc_T, g, face, c, i, UL ⋅ face.normal <= zero(face.area) ? zero(UL) : UL)
end

# Characteristic far field (U, p and T all Dirichlet: free stream): boundary state from the normal Riemann invariants,
# with the exact physical flux of that state
@inline function inviscid_flux(scheme, bc_U::AbstractDirichlet,
        bc_p::Union{Dirichlet,DirichletFunction}, bc_T::Union{Dirichlet,FixedTemperature,DirichletFunction}, g, face, c, i)
    (; area, normal) = face
    TF = typeof(area)
    gamma = g.gamma
    gm1 = gamma - one(TF)
    UL, pL, rhoL = g.U[c], g.p[c], g.rho[c]

    # free stream from the BCs (ghost = 2 q_bc - q_L for U and p; T ghost is T_bc)
    U_inf = TF(0.5) * (UL + ghost_velocity(bc_U, face, UL, normal, g.time, i))
    p_inf = positive(TF(0.5) * (pL + ghost_pressure(bc_p, face, pL, normal, g.time, i)))
    T_inf = positive(ghost_temperature(bc_T, face, g.T[c], g.time, i))
    rho_inf = gas_density(p_inf, T_inf, g.R)
    a_inf   = sound_speed(gamma, p_inf, rho_inf)

    un_i = UL ⋅ normal
    a_i  = sound_speed(gamma, pL, rhoL)
    un_inf = U_inf ⋅ normal

    if un_inf >= a_inf || un_i >= a_i       # supersonic outflow
        Ub, pb, rhob = UL, pL, rhoL
    elseif un_inf <= -a_inf || un_i <= -a_i # supersonic inflow
        Ub, pb, rhob = U_inf, p_inf, rho_inf
    else
        Rp = un_i + 2 * a_i / gm1
        Rm = un_inf - 2 * a_inf / gm1
        un_b = TF(0.5) * (Rp + Rm)
        a_b  = positive(TF(0.25) * gm1 * (Rp - Rm))
        if un_b >= zero(TF)                 # outflow: entropy and tangential velocity from the interior
            Ut   = UL - un_i * normal
            rhob = rhoL * (a_b / a_i)^(2 / gm1)
        else                                # inflow: from the free stream
            Ut   = U_inf - un_inf * normal
            rhob = rho_inf * (a_b / a_inf)^(2 / gm1)
        end
        Ub = Ut + un_b * normal
        pb = rhob * a_b^2 / gamma
    end
    scaled(area, euler_flux(rhob, Ub, pb, total_energy(rhob, Ub, pb, gamma), normal))
end

# any other condition (a Dirichlet ghost UR = 2U_b - UL makes the face mean U_b): the exact wall flux where the face is
# impermeable (|un_face| ≤ 1e-10, a tangential prescription), else a Riemann solve against the ghost state
@inline function inviscid_flux(scheme, bc_U, bc_p, bc_T, g, face, c, i)
    UL, TF = g.U[c], typeof(face.area)
    UR = ghost_velocity(bc_U, face, UL, face.normal, g.time, i)
    abs(TF(0.5) * ((UL + UR) ⋅ face.normal)) <= TF(1e-10) && return _wall_flux(g.p[c], face.area, face.normal)
    ghost_flux(scheme, bc_p, bc_T, g, face, c, i, UR)
end

# the Riemann flux between cell c and the ghost state of velocity UR and the pressure and temperature ghosts
@inline function ghost_flux(scheme, bc_p, bc_T, g, face, c, i, UR)
    pL = g.p[c]
    pR = positive(ghost_pressure(bc_p, face, pL, face.normal, g.time, i))
    TR = positive(ghost_temperature(bc_T, face, g.T[c], g.time, i))
    riemann_flux(scheme, g.U[c], UR, pL, pR, g.rho[c], positive(gas_density(pR, TR, g.R)), face.normal, face.area, g.gamma)
end

# τ·n of the face velocity gradient ∇U, and the viscous flux (0, τ·n A, (U·τ·n + q) A) it carries with the heat flux q
@inline shear_stress(μ, ∇U, n) = μ*((∇U + ∇U')*n - (2*one(μ))/3*tr(∇U)*n)
@inline viscous_flux(τn, Uf, q, area) = (zero(area), τn*area, (Uf ⋅ τn + q)*area)

# interior face: ∇φ·n ≈ (φ_R-φ_L)/δ*(e·n) + ∇φ_f·(n-(e·n)*e), ∇φ_f the mean of the two cells
@inline function state_flux(::ViscousFlux, t, g, face)
    (; area, normal, e) = face
    f, L, R, δ = face.id, face.P, face.N, face.delta
    TF = typeof(area)
    ∇U = TF(0.5) * (g.gradU[L] + g.gradU[R])
    ∇T = TF(0.5) * (g.gradT[L] + g.gradT[R])
    en = e ⋅ normal
    d = normal - en * e
    ∇Un = (g.U[R] - g.U[L]) / δ * en + ∇U * d
    τn = t.flux.μ[f] * (∇Un + ∇U' * normal - (2*one(TF))/3 * tr(∇U) * normal)
    ∇Tn = (g.T[R] - g.T[L]) / δ * en + ∇T ⋅ d
    viscous_flux(τn, TF(0.5) * (g.U[L] + g.U[R]), t.flux.κ[f] * ∇Tn, area)
end

@inline state_flux(::ViscousFlux, t, g, c, face) = (f = face.index; viscous_flux(c.U, c.T, t.flux.μ[f], t.flux.κ[f], g, face, f, face.cell))

# boundary face: the cell gradient (a two-point 1/δ correction amplifies stresses at thin cells); heat flux by bc_T
@inline function viscous_flux(bc_U, bc_T, μ, κ, g, face, f, c)
    viscous_flux(shear_stress(μ, g.gradU[c], face.normal), g.Uf[f],
        wall_heat_flux(bc_T, κ, g.T, face, g.time), face.area)
end

# no-slip wall: two-point gradient (U_wall-U_cell)/δ⊗n, orthogonal, avoids thin-cell amplification
@inline function viscous_flux(bc_U::Wall, bc_T, μ, κ, g, face, f, c)
    (; area, normal, delta) = face
    TF = typeof(area)
    U_wall = SVector{3,TF}(bc_U.value)
    τn = shear_stress(μ, (U_wall - g.U[c]) / delta * normal', normal)
    viscous_flux(τn, U_wall, wall_heat_flux(bc_T, κ, g.T, face, g.time), area)
end

# Slip/Symmetry: zero shear + adiabatic → no viscous flux
@inline viscous_flux(bc_U::Union{Slip,Symmetry}, bc_T, μ, κ, g, face, f, c) = _no_flux(face.area)

# NEW SECTION: Wall heat flux, by the energy condition

# κ ∂T/∂n (positive into the domain) that the law of the energy condition gives at boundary face `face`
@inline wall_heat_flux(bc_T, kf, T, face, time) =
    heat_flux(bc_T, boundary_law(bc_T, face, patch_data(bc_T), (; time)), kf, T[face.cell], face)
@inline heat_flux(bc, r::DiffusiveFlux, kf, TP, face) = oftype(kf, r.q)
@inline heat_flux(bc, r, kf, TP, face) = kf*oftype(kf, something(normal_gradient(bc, r, TP, face), zero(kf)))
