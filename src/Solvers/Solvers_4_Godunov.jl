export Godunov, Rusanov, HLLC, FEuler, RK2, RK3, RK4, RK5, MUSCL

# BC dispatch keys on bc_U: inviscid Wall/Slip/Symmetry use the exact Euler wall flux F=(0, p·n·A, 0), Dirichlet ghost UR=2*U_bc-UL,
# Outlet backflow a stagnant ghost; viscous Wall heat flux is selected by bc_T (Dirichlet isothermal, Neumann/physical adiabatic).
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

# NEW SECTION: Explicit time stepping: the stages of each scheme

"""Forward Euler (1st order) explicit time stepping."""
struct FEuler end

"""
SSP-RK2 / Heun's method (2nd order) explicit time stepping.
  W^(1)   = W^n   - (dt/V)*R(W^n)
  W^(2)   = W^(1) - (dt/V)*R(W^(1))
  W^{n+1} = 0.5*(W^n + W^(2))
"""
struct RK2 end

"""
Multistage Runge-Kutta schemes of Jameson (low storage, optimised for steady-state convergence):
  W^(0) = W^n,  W^(k) = W^n - α_k*(dt/V)*R(W^(k-1)),  W^{n+1} = W^(N)
with `RK3()` α = (0.1481, 0.4, 1), `RK4()` α = (1/4, 1/3, 1/2, 1) and `RK5()`
α = (1/4, 1/6, 3/8, 1/2, 1). They extend the stability limit (CFL up to ≈ N-1) and are meant for
steady problems together with `LocalTimeStepping`; they are not time accurate. Viscous fluxes and
turbulence are evaluated with the fields at the start of the step in every stage.
"""
struct RKJST{N} end
const RK3 = RKJST{3}
const RK4 = RKJST{4}
const RK5 = RKJST{5}
_rk_alpha(::RKJST{3}) = (0.1481, 0.4, 1.0)
_rk_alpha(::RKJST{4}) = (1/4, 1/3, 1/2, 1.0)
_rk_alpha(::RKJST{5}) = (1/4, 1/6, 3/8, 1/2, 1.0)

stages(::FEuler) = 1
stages(::RK2) = 2
stages(::RKJST{N}) where N = N

# W^(k) of a cell from W^n (w0), W^(k-1) (w) and R(W^(k-1)) (r), with time step dt and volume V
@inline stage(::FEuler, k, w0, w, r, dt, V) = w - dt/V*r
@inline stage(::RK2, k, w0, w, r, dt, V) = k == 1 ? w - dt/V*r : (w0 + (w - dt/V*r))/2
@inline stage(s::RKJST, k, w0, w, r, dt, V) = w0 - oftype(dt, _rk_alpha(s)[k])*dt/V*r

# time step of cell i: a scalar (global dt) or a per-cell array (local time stepping)
@inline _dt_at(dt::Number, i) = dt
@inline _dt_at(dt::AbstractArray, i) = @inbounds dt[i]

# the conserved state W = (ρ, ρU, ρE) at stage k of `scheme` in every cell; the density stays positive
function stage!(scheme, k, W, W0, R, dt, V)
    (ρ, ρU, ρE), (ρ0, ρU0, ρE0), (Rρ, RρU, RρE) = W, W0, R
    foreach_cell(ρ) do i
        Δt, Vi = _dt_at(dt, i), V[i]
        ρ[i] = positive(stage(scheme, k, ρ0[i], ρ[i], Rρ[i], Δt, Vi))
        ρU[i] = stage(scheme, k, ρU0[i], ρU[i], RρU[i], Δt, Vi)
        ρE[i] = stage(scheme, k, ρE0[i], ρE[i], RρE[i], Δt, Vi)
    end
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

# NEW SECTION: Ghost state functions for boundary flux computation

# --- Velocity ghost state ---

@inline function ghost_velocity(bc::Wall, U_int::SV, n::SV) where {TF, SV<:SVector{3,TF}}
    U_wall = SV(TF(bc.value[1]), TF(bc.value[2]), TF(bc.value[3]))
    2*U_wall - U_int
end

# reflect the normal component
@inline ghost_velocity(bc::Union{Symmetry,Slip}, U_int::SV, n::SV) where {TF, SV<:SVector{3,TF}} = U_int - 2*(U_int ⋅ n)*n

@inline function ghost_velocity(bc::AbstractDirichlet, U_int::SV, n::SV) where {TF, SV<:SVector{3,TF}}
    U_bc = SV(TF(bc.value[1]), TF(bc.value[2]), TF(bc.value[3]))
    2*U_bc - U_int
end

@inline ghost_velocity(bc::AbstractNeumann, U_int::SV, n::SV) where {TF, SV<:SVector{3,TF}} = U_int
@inline ghost_velocity(bc::AbstractBoundary, U_int::SV, n::SV) where {TF, SV<:SVector{3,TF}} = U_int

# Extended versions with face/time/index context; fallbacks delegate to 3-arg versions.
@inline ghost_velocity(bc, face, U_int::SV, n::SV, time, i) where {TF, SV<:SVector{3,TF}} =
    ghost_velocity(bc, U_int, n)

@inline function ghost_velocity(
    bc::DirichletFunction, face, U_int::SV, n::SV, time, i
) where {TF, SV<:SVector{3,TF}}
    U_bc = bc.value(face.centre, TF(time), i)
    SV(TF(U_bc[1]), TF(U_bc[2]), TF(U_bc[3])) * 2 - U_int
end

@inline ghost_pressure(bc, face, p_int::TF, n, time, i) where TF =
    ghost_pressure(bc, p_int, n)

@inline function ghost_pressure(bc::DirichletFunction, face, p_int::TF, n, time, i) where TF
    2*TF(bc.value(face.centre, TF(time), i)) - p_int
end

@inline ghost_temperature(bc, face, T_int::TF, time, i) where TF = ghost_temperature(bc, T_int)

# Prescribed normal gradient g: velocity and pressure ghosts mirror about the face (face value
# φ_P + g δ), the temperature ghost is the face value itself, as for fixed temperatures
@inline function ghost_velocity(
    bc::NeumannFunction, face, U_int::SV, n::SV, time, i
) where {TF, SV<:SVector{3,TF}}
    g = bc.value(face.centre, TF(time), i)
    U_int + 2*TF(face.delta)*SV(TF(g[1]), TF(g[2]), TF(g[3]))
end

@inline ghost_pressure(bc::NeumannFunction, face, p_int::TF, n, time, i) where TF =
    p_int + 2*TF(face.delta)*TF(bc.value(face.centre, TF(time), i))

@inline ghost_temperature(bc::NeumannFunction, face, T_int::TF, time, i) where TF =
    T_int + TF(face.delta)*TF(bc.value(face.centre, TF(time), i))

@inline function ghost_temperature(bc::DirichletFunction, face, T_int::TF, time, i) where TF
    TF(bc.value(face.centre, TF(time), i))
end

# --- Pressure ghost state ---

@inline ghost_pressure(bc::Dirichlet, p_int::TF, n) where TF = 2*TF(bc.value) - p_int
@inline ghost_pressure(bc::AbstractBoundary, p_int::TF, n) where TF = p_int

# --- Temperature ghost state ---
# FixedTemperature/Dirichlet: ghost = T_bc (not 2*T_bc-T_int) for stability at high Mach,
# where stagnation T_int >> T_bc near the stagnation point.
@inline ghost_temperature(bc::Union{Dirichlet,FixedTemperature}, T_int::TF) where TF = TF(bc.value)

@inline ghost_temperature(bc::AbstractBoundary, T_int::TF) where TF = T_int

# NEW SECTION: Riemann solvers: the flux (ρ, ρU, ρE)·n A between a left and a right state

@inline function riemann_flux(
    ::Rusanov,
    UL::SV, UR::SV,
    pL::TF, pR::TF,
    rhoL::TF, rhoR::TF,
    normal::SV, area::TF, gamma::TF
) where {TF, SV<:SVector{3,TF}}
    unL = UL ⋅ normal
    unR = UR ⋅ normal

    aL = sound_speed(gamma, pL, rhoL)
    aR = sound_speed(gamma, pR, rhoR)

    # Rusanov dissipation coefficient λ = max(|u|+a)
    lambda = max(abs(unL) + aL, abs(unR) + aR)

    rhoEL = total_energy(rhoL, UL, pL, gamma)
    rhoER = total_energy(rhoR, UR, pR, gamma)
    HL = (rhoEL + pL) / rhoL
    HR = (rhoER + pR) / rhoR

    rhoUL = rhoL * UL
    rhoUR = rhoR * UR

    # Physical fluxes F(W)·n
    FL_rho  = rhoL*unL
    FR_rho  = rhoR*unR
    FL_rhoU = rhoUL*unL + pL*normal
    FR_rhoU = rhoUR*unR + pR*normal
    FL_rhoE = rhoL*HL*unL
    FR_rhoE = rhoR*HR*unR

    # F_Rusanov = 0.5*(F_L+F_R) - 0.5*λ*(W_R-W_L)
    half   = TF(0.5)
    F_rho  = area*(half*(FL_rho  + FR_rho)  - half*lambda*(rhoR  - rhoL))
    F_rhoU = area*(half*(FL_rhoU + FR_rhoU) - half*lambda*(rhoUR - rhoUL))
    F_rhoE = area*(half*(FL_rhoE + FR_rhoE) - half*lambda*(rhoER - rhoEL))

    return F_rho, F_rhoU, F_rhoE
end

# Harten-Lax-van Leer Contact
@inline function riemann_flux(
    ::HLLC,
    UL::SV, UR::SV,
    pL::TF, pR::TF,
    rhoL::TF, rhoR::TF,
    normal::SV, area::TF, gamma::TF
) where {TF, SV<:SVector{3,TF}}
    unL = UL ⋅ normal
    unR = UR ⋅ normal

    aL = sound_speed(gamma, pL, rhoL)
    aR = sound_speed(gamma, pR, rhoR)

    rhoEL = total_energy(rhoL, UL, pL, gamma)
    rhoER = total_energy(rhoR, UR, pR, gamma)

    # Wave speed estimates (Einfeldt bounds)
    SL = min(unL - aL, unR - aR)
    SR = max(unL + aL, unR + aR)

    # Contact wave speed S* (Rankine-Hugoniot)
    Sstar = (pR - pL + rhoL*unL*(SL - unL) - rhoR*unR*(SR - unR)) /
            (rhoL*(SL - unL) - rhoR*(SR - unR))

    # Physical fluxes F(W)·n
    HL = (rhoEL + pL) / rhoL
    HR = (rhoER + pR) / rhoR

    FL_rho  = rhoL*unL
    FL_rhoU = rhoL*unL*UL + pL*normal
    FL_rhoE = rhoL*HL*unL

    FR_rho  = rhoR*unR
    FR_rhoU = rhoR*unR*UR + pR*normal
    FR_rhoE = rhoR*HR*unR

    # HLLC star states (contact-preserving)
    coefL   = rhoL * (SL - unL) / (SL - Sstar)
    WL_rho  = coefL
    WL_rhoU = coefL * (UL + (Sstar - unL)*normal)
    WL_rhoE = coefL * (rhoEL/rhoL + (Sstar - unL)*(Sstar + pL/(rhoL*(SL - unL))))

    coefR   = rhoR * (SR - unR) / (SR - Sstar)
    WR_rho  = coefR
    WR_rhoU = coefR * (UR + (Sstar - unR)*normal)
    WR_rhoE = coefR * (rhoER/rhoR + (Sstar - unR)*(Sstar + pR/(rhoR*(SR - unR))))

    # Flux region selection (Toro §10.4)
    if SL >= zero(TF)           # supersonic left
        F_rho  = area*FL_rho;  F_rhoU = area*FL_rhoU;  F_rhoE = area*FL_rhoE
    elseif Sstar >= zero(TF)    # left star region
        F_rho  = area*(FL_rho  + SL*(WL_rho  - rhoL))
        F_rhoU = area*(FL_rhoU + SL*(WL_rhoU - rhoL*UL))
        F_rhoE = area*(FL_rhoE + SL*(WL_rhoE - rhoEL))
    elseif SR >= zero(TF)       # right star region
        F_rho  = area*(FR_rho  + SR*(WR_rho  - rhoR))
        F_rhoU = area*(FR_rhoU + SR*(WR_rhoU - rhoR*UR))
        F_rhoE = area*(FR_rhoE + SR*(WR_rhoE - rhoER))
    else                        # supersonic right
        F_rho  = area*FR_rho;  F_rhoU = area*FR_rhoU;  F_rhoE = area*FR_rhoE
    end

    return F_rho, F_rhoU, F_rhoE
end

# NEW SECTION: The numerical flux of a face: inviscid minus viscous

# F_f of face f between cells L and R at distance δ (L == R: a boundary face, by the conditions of its patch);
# `g` holds the gas state, its gradients and the conditions of each patch
@inline function numerical_flux(f, L, R, δ, faces, g)
    face = faces[f]
    L == R || return map(-, inviscid_flux(g, face, L, R, δ), viscous_flux(g, face, f, L, R, δ))
    F = on_patch(g.patches, f) do c, i
        map(-, inviscid_flux(g.flux, c.U, c.p, c.T, g, face, L, i), viscous_flux(c.U, c.T, g, face, f, L, i))
    end
    something(F, _no_flux(face.area))
end

@inline _no_flux(a) = (zero(a), zero(SVector{3,typeof(a)}), zero(a))
@inline _wall_flux(p, area, normal) = (zero(p), p*area*normal, zero(p))

# the Riemann flux between the reconstructed states either side of an interior face
@inline function inviscid_flux(g, face, L, R, δ)
    (; area, normal, e) = face
    rhoL, rhoR, UL, UR, pL, pR = face_states(g.recon, g.rho[L], g.rho[R], g.U[L], g.U[R], g.p[L], g.p[R],
        g.gradRho[L], g.gradRho[R], g.gradU[L], g.gradU[R], g.gradP[L], g.gradP[R], δ*e)
    riemann_flux(g.flux, UL, UR, pL, pR, rhoL, rhoR, normal, area, g.gamma)
end

# Impermeable walls (Wall, Slip, Symmetry): exact Euler wall flux, U·n=0 → F=(0, p*n*A, 0). A Riemann solve with a
# mirror ghost (U_R=-U_L) injects spurious tangential momentum ∝ a*ρ*|U_tang|, causing velocity blow-up at supersonic walls.
@inline inviscid_flux(scheme, bc_U::Union{Wall,Slip,Symmetry}, bc_p, bc_T, g, face, c, i) =
    _wall_flux(g.p[c], face.area, face.normal)

# Outlet: outflow (un_L > 0) UR=UL, so with Zerogradient bc_p/bc_T L=R and the flux is exact. Backflow (un_L ≤ 0): stagnant
# ghost UR=0 at the bc_p/bc_T thermodynamic state, which avoids the wall-flux pressure lock-up (p*n*A feedback loop).
@inline function inviscid_flux(scheme, bc_U::Outlet, bc_p, bc_T, g, face, c, i)
    (; area, normal) = face
    UL, pL = g.U[c], g.p[c]
    pR = positive(ghost_pressure(bc_p, face, pL, normal, g.time, i))
    TR = positive(ghost_temperature(bc_T, face, g.T[c], g.time, i))
    UR = UL ⋅ normal <= zero(pL) ? zero(UL) : UL
    riemann_flux(scheme, UL, UR, pL, pR, g.rho[c], positive(gas_density(pR, TR, g.R)), normal, area, g.gamma)
end

# AbstractDirichlet: ghost UR = 2*U_bc - UL (method of images); face-average = U_bc exactly, Rusanov dissipation ∝ |UL-U_bc|
# damps reversed flow. A tangential prescription (|un_bc| ≤ 1e-10) takes the exact wall flux instead of a Riemann solve.
@inline function inviscid_flux(scheme, bc_U::AbstractDirichlet, bc_p, bc_T, g, face, c, i)
    (; area, normal) = face
    TF = typeof(area)
    UL, pL = g.U[c], g.p[c]
    UR = ghost_velocity(bc_U, face, UL, normal, g.time, i)
    abs((TF(0.5)*(UL + UR)) ⋅ normal) <= TF(1e-10) && return _wall_flux(pL, area, normal)
    pR = positive(ghost_pressure(bc_p, face, pL, normal, g.time, i))
    TR = positive(ghost_temperature(bc_T, face, g.T[c], g.time, i))
    riemann_flux(scheme, UL, UR, pL, pR, g.rho[c], positive(gas_density(pR, TR, g.R)), normal, area, g.gamma)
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
    riemann_flux(scheme, Ub, Ub, pb, pb, rhob, rhob, normal, area, gamma)
end

# Neumann, Zerogradient, Extrapolated, ...: the exact wall flux where the face is impermeable (|un_face| ≤ 1e-10), else a
# Riemann solve against the ghost state
@inline function inviscid_flux(scheme, bc_U, bc_p, bc_T, g, face, c, i)
    (; area, normal) = face
    TF = typeof(area)
    UL, pL = g.U[c], g.p[c]
    UR = ghost_velocity(bc_U, face, UL, normal, g.time, i)
    abs(TF(0.5) * ((UL + UR) ⋅ normal)) <= TF(1e-10) && return _wall_flux(pL, area, normal)
    pR = positive(ghost_pressure(bc_p, face, pL, normal, g.time, i))
    TR = positive(ghost_temperature(bc_T, face, g.T[c], g.time, i))
    riemann_flux(scheme, UL, UR, pL, pR, g.rho[c], positive(gas_density(pR, TR, g.R)), normal, area, g.gamma)
end

# τ·n of the face velocity gradient ∇U, and the viscous flux (0, τ·n A, (U·τ·n + q) A) it carries with the heat flux q
@inline shear_stress(μ, ∇U, n) = μ*((∇U + ∇U')*n - (2*one(μ))/3*tr(∇U)*n)
@inline viscous_flux(τn, Uf, q, area) = (zero(area), τn*area, (Uf ⋅ τn + q)*area)

# interior face: ∇φ·n ≈ (φ_R-φ_L)/δ*(e·n) + ∇φ_f·(n-(e·n)*e), ∇φ_f the mean of the two cells
@inline function viscous_flux(g, face, f, L, R, δ)
    (; area, normal, e) = face
    TF = typeof(area)
    ∇U = TF(0.5) * (g.gradU[L] + g.gradU[R])
    ∇T = TF(0.5) * (g.gradT[L] + g.gradT[R])
    en = e ⋅ normal
    t = normal - en * e
    ∇Un = (g.U[R] - g.U[L]) / δ * en + ∇U * t
    τn = g.mueff[f] * (∇Un + ∇U' * normal - (2*one(TF))/3 * tr(∇U) * normal)
    ∇Tn = (g.T[R] - g.T[L]) / δ * en + ∇T ⋅ t
    viscous_flux(τn, TF(0.5) * (g.U[L] + g.U[R]), g.kappa_eff[f] * ∇Tn, area)
end

# boundary face: the cell gradient (a two-point 1/δ correction amplifies stresses at thin cells); heat flux by bc_T
@inline function viscous_flux(bc_U, bc_T, g, face, f, c, i)
    kf = g.kappa_eff[f]
    viscous_flux(shear_stress(g.mueff[f], g.gradU[c], face.normal), g.Uf[f],
        wall_heat_flux(bc_T, kf, g.gradT, g.T, face, c, i, g.time), face.area)
end

# no-slip wall: two-point gradient (U_wall-U_cell)/δ⊗n, orthogonal, avoids thin-cell amplification
@inline function viscous_flux(bc_U::Wall, bc_T, g, face, f, c, i)
    (; area, normal, delta) = face
    TF = typeof(area)
    U_wall = SVector{3,TF}(TF(bc_U.value[1]), TF(bc_U.value[2]), TF(bc_U.value[3]))
    τn = shear_stress(g.mueff[f], (U_wall - g.U[c]) / delta * normal', normal)
    viscous_flux(τn, U_wall, wall_heat_flux(bc_T, g.kappa_eff[f], g.gradT, g.T, face, c, i, g.time), area)
end

# Slip/Symmetry: zero shear + adiabatic → no viscous flux
@inline viscous_flux(bc_U::Union{Slip,Symmetry}, bc_T, g, face, f, c, i) = _no_flux(face.area)

# NEW SECTION: Wall heat flux, by the energy condition

@inline wall_heat_flux(::Union{AbstractNeumann,AbstractPhysicalConstraint}, kf, gradT, T, face, c, i, time) = zero(kf)

# Prescribed normal temperature gradient g (outward normal): κ g at the face centre and `time`
@inline wall_heat_flux(bc_T::NeumannFunction, kf, gradT, T, face, c, i, time) =
    kf * typeof(kf)(bc_T.value(face.centre, time, i))

# Isothermal (FixedTemperature or Dirichlet on T): κ*(T_wall-T_cell)/δ
@inline wall_heat_flux(bc_T::Union{Dirichlet,FixedTemperature}, kf, gradT, T, face, c, i, time) =
    kf * (typeof(kf)(bc_T.value) - T[c]) / face.delta

# Fallback: κ*(∇T·n) from cell-centred gradient
@inline wall_heat_flux(bc_T, kf, gradT, T, face, c, i, time) = kf * (gradT[c] ⋅ face.normal)

# NEW SECTION: acoustic Courant number

# spectral radius of the cell: convective (|U·n| + a) face sum and diffusive ν_eff Σ A²/V²
# (= 2 d ν/dx² on a Cartesian cell)
struct AcousticCo{V} <: CourantCriterion
    nu_eff::V
end

function courant_rate!(rate, c::AcousticCo, model, config)
    mesh = model.domain
    (; U, p) = model.flow
    rho, nu_eff, gamma = model.material.rho, c.nu_eff, model.material.gamma.values
    A, n, V = mesh.faces.area, mesh.faces.normal, mesh.cells.volume
    surface_sum!(rate, mesh) do f, s, i, j
        a = sound_speed(oftype(V[i], gamma), p[i], rho[i])
        (abs(U[i] ⋅ n[f]) + a)*A[f]/(2*V[i]) + nu_eff[i]*A[f]*A[f]/(V[i]*V[i])
    end
end

# NEW SECTION: Setup and main solver loop

"""
    Godunov(; flux=Rusanov(), reconstruction=Upwind(), time_stepping=FEuler())

The explicit density-based algorithm of a `Compressible()` flow with `TotalEnergy()`, for supersonic flows with
shocks: advances [ρ, ρU, ρE] with the Riemann solver `flux` (`Rusanov()`, `HLLC()`), the face reconstruction
`reconstruction` (`Upwind()`, or `MUSCL{L}()` with the slope limiter `L` `VanLeer`, `MinMod` or `Superbee`) and the
explicit integration `time_stepping` (`FEuler()`, `RK2()`, or the steady multistage `RK3()`, `RK4()`, `RK5()`).
`Runtime(dt=LocalTimeStepping(...))` steps each cell with its own time step (steady problems).
"""
@kwdef struct Godunov{F,R,T} <: AbstractAlgorithm
    flux::F = Rusanov()
    reconstruction::R = Upwind()
    time_stepping::T = FEuler()
end

built_on(::Type{<:Godunov}) = :flow
accepts(::Type{<:Godunov}, flow) = flow isa Compressible
writes(::Type{<:Godunov}) = (:rho, :rhoE, :T)
slots(::Type{<:Godunov}) = (AfterFlow(),)
sets_time(::Bound{<:Godunov}) = true
# each pass is a full explicit update that advances the clock
max_outer_loops(::Type{<:Godunov}) = 1
distributed_ready(::Type{<:Godunov}) = true
courant_criteria(s::Bound{<:Godunov}) = (AcousticCo(s.nu_eff),)
explicit(::Type{<:Godunov}) = true
# TotalEnergy is solved by this algorithm only, and its energy model stores T without an equation
distributed_ready(::Type{<:Godunov}, ::Union{Compressible,IdealGas}) = true
distributed_ready(::Type{<:Godunov}, ::TotalEnergy) = true
distributed_ready(::Type{<:Godunov}, ::WALE) = false
residuals(solver::Bound{<:Godunov}) = (; rho=solver.norms[1], rhoU=solver.norms[2], rhoE=solver.norms[3])

# the MUSCL face states read the gradients of ρ and p
recon_gradients!(::Upwind, gradRho, gradP) = nothing
recon_gradients!(recon, gradRho, gradP) = (grad!(gradRho); grad!(gradP))

function update_thermo_coeffs!(mueff, kappa_eff, rhof, nueff, cp_val, Pr_val)
    @. mueff.values     = rhof.values * nueff.values
    @. kappa_eff.values = mueff.values * cp_val / Pr_val
end

# Robin and InletOutlet have no ghost-state/heat-flux method here; the generic fallbacks would silently treat them as zero-gradient
function _check_godunov_bcs(boundaries)
    for name ∈ (:U, :p, :T)
        haskey(boundaries, name) || continue
        for bc ∈ boundaries[name]
            bc isa Union{Robin,InletOutlet} && throw(ArgumentError(
                "$(nameof(typeof(bc))) boundary conditions on `$name` are not supported by the density-based (Godunov) solver"))
        end
    end
end

function setup(algorithm::Godunov, state)
    (; model, config) = state
    (; schemes, boundaries) = config
    _check_godunov_bcs(boundaries)
    (; U, p, pf) = model.flow
    (; rho, nu, cp) = model.material
    cp isa ConstantScalar || throw(ArgumentError("Godunov() takes a calorically perfect gas: give `IdealGas` a constant cp"))
    nu isa ConstantScalar || throw(ArgumentError("Godunov() takes a constant viscosity: " *
        "give `IdealGas(; nu=...)` a number"))
    mesh = model.domain
    TF = value_type(mesh)

    rhoU = VectorField(mesh)
    rhoE = model.energy.rhoE
    state3() = (ScalarField(mesh), VectorField(mesh), ScalarField(mesh))
    workspace = (; W=(rho, rhoU, rhoE), W0=state3(), R=state3(),
        F=(FaceScalarField(mesh), FaceVectorField(mesh), FaceScalarField(mesh)))

    gradU  = bind!(state.region, grad(U)) # the turbulence model's ∇U
    S      = StrainRate(gradU, transpose(gradU), U)

    T_field = model.energy.T
    gradT   = Grad(T_field, schemes.T; region=state.region, bcs=boundaries.T, buffer=model.energy.Tf)

    # MUSCL reconstruction gradients (gradU reused from StrainRate); ρ has no schemes and takes p's
    gradRho = Grad(rho, schemes.p; region=state.region, bcs=Prefilled(), buffer=model.material.rhof) # rhof set by the caller
    gradP   = Grad(p, schemes.p; region=state.region, bcs=boundaries.p, buffer=pf)

    nueff     = FaceScalarField(mesh)
    mueff     = FaceScalarField(mesh)
    kappa_eff = FaceScalarField(mesh)
    mdotf     = model.flow.mdotf

    @. rho = gas_density(p, T_field, model.material.R)

    nu_eff = cell_nueff(ConstantScalar(TF(model.material.nu.values)), model.turbulence) # cell ν + ν_t, read lazily
    # the conserved state the stages advance; the primitives are derived from it (rebuilt from them, not bitwise)
    restart_data!(state.region, :rhoU, rhoU)
    # the end of a step computes them for the next
    foreach(((n, f),) -> restart_data!(state.region, n, f),
        (:gradU => gradU.result, :gradT => gradT.result, :gradRho => gradRho.result, :gradP => gradP.result,
        :mueff => mueff,
        :kappa_eff => kappa_eff))
    (; model, config, workspace, S, gradU, gradT, gradRho, gradP, nueff, mueff,
        kappa_eff, mdotf, nu_eff, flux_scheme=algorithm.flux, time_scheme=algorithm.time_stepping,
        recon_scheme=algorithm.reconstruction, gamma=TF(model.material.gamma.values), R_gas=TF(model.material.R.values),
        cp_val=TF(model.material.cp.values), Pr_val=TF(model.material.Pr.values),
        n_global=global_sum(n_owned_cells(mesh), mesh), norms=zeros(TF, 3))
end

# effective viscosity and thermal conductivity
function derived!(solver::Bound{<:Godunov})
    (; model, nueff, mueff, kappa_eff, cp_val, Pr_val) = solver
    update_nueff!(nueff, model.material.nu, model.turbulence)
    update_thermo_coeffs!(mueff, kappa_eff, model.material.rhof, nueff, cp_val, Pr_val)
end

# conserved state, face fields, gradients and viscous coefficients from the primitive fields
function start!(solver::Bound{<:Godunov})
    (; model, workspace, gradU, gradT, gradRho, gradP, recon_scheme, gamma) = solver
    (; U, p) = model.flow
    (; rho, R) = model.material
    (; T) = model.energy
    mesh = model.domain
    _, rhoU, rhoE = workspace.W

    # prime ghosts with the owners' initial state (no-op serial)
    exchange!(mesh, (p, U)); exchange!(mesh, T)
    @. rho = gas_density(p, T, R)
    foreach_cell(rho) do i
        rhoU[i] = rho[i] * U[i]
        rhoE[i] = total_energy(rho[i], U[i], p[i], gamma)
    end

    face_values!(solver, solver.region.clock.time)
    prime_face_nut!(model, solver.config.boundaries, solver.region.clock.time, solver.config)
    derived!(solver)
    grad!(gradU)
    grad!(gradT)
    recon_gradients!(recon_scheme, gradRho, gradP)
    nothing
end

function iterate!(solver::Bound{<:Godunov})
    (; model, workspace, gradU, gradT, gradRho, gradP, dt_control, time_scheme, recon_scheme, n_global, norms) = solver
    mesh = model.domain
    clock = solver.region.clock

    # 1. Compute R(W^n)
    residual!(solver, clock.time)

    # 2. L2 residuals (before conservative update); the driver stops on a non-finite one
    norms .= _residual_norms(workspace.R, mesh, n_global)
    all(isfinite, norms) || return nothing

    # 3. Time step (adaptive CFL or fixed); local time stepping: time follows the smallest cell step
    update_time_step!(dt_control, model, solver.config, clock.step)
    dt = landed_step(dt_control, clock, cell_time_step(dt_control))
    terms = landed_step(dt_control, clock, terms_dt(dt_control, mesh))
    clock.dt_prev = clock.taken == 1 ? terms : clock.dt
    clock.dt = terms
    clock.time += landed_step(dt_control, clock)
    time = clock.time

    # 4. Advance W^n → W^{n+1} by the stages of the time scheme
    (; W, W0, R) = workspace
    stages(time_scheme) > 1 && foreach(copyto!, W0, W)
    for k ∈ 1:stages(time_scheme)
        k > 1 && (stage_state!(solver, time); residual!(solver, time))
        stage!(time_scheme, k, W, W0, R, dt, mesh.cells.volume)
    end

    # 5. Primitives, face values and mass flux of W^{n+1}, and their gradients read by the turbulence update
    primitive!(solver)
    face_values!(solver, time)
    grad!(gradU)
    grad!(gradT)
    recon_gradients!(recon_scheme, gradRho, gradP)

    # 6. Turbulence update
    update_models!(solver, AfterFlow())

    # 7. Effective viscosity and thermal conductivity
    derived!(solver)
    nothing
end

# R_i = Σ_f s_f F_f: the numerical fluxes of the faces summed over the faces of each cell
function residual!(solver, time)
    (; model, workspace, gradU, gradT, gradRho, gradP, mueff, kappa_eff, flux_scheme, recon_scheme, gamma, R_gas) = solver
    (; U, p, Uf) = model.flow
    bcs = solver.config.boundaries
    mesh = model.domain
    (; R, F) = workspace
    patches = map((U, p, T) -> (; U, p, T), bcs.U, bcs.p, bcs.T)
    g = (; flux=flux_scheme, recon=recon_scheme, rho=model.material.rho, U, p, T=model.energy.T, gradRho, gradU, gradP,
        gradT, Uf, mueff, kappa_eff, gamma, R=R_gas, time, patches)
    face_term!(mesh, F, numerical_flux, bcs.U, g)
    surface_sum!((f, s, i, j) -> map(x -> s*x[f], F), R, mesh)
end

# U, p and T of the conserved state; ghost cells take the owners' conserved state first
function primitive!(solver)
    (; model, workspace, gamma, R_gas) = solver
    (; U, p) = model.flow
    T = model.energy.T
    ρ, ρU, ρE = workspace.W
    exchange!(model.domain, (ρ, ρU))
    exchange!(model.domain, ρE)
    foreach_cell(ρ) do i
        U[i], p[i], T[i] = primitive(ρ[i], ρU[i], ρE[i], gamma, R_gas)
    end
end

# face values of U, p, T and ρ, and the mass flux
function face_values!(solver, time)
    (; model, mdotf) = solver
    (; U, p, Uf, pf) = model.flow
    (; rho, rhof) = model.material
    (; T, Tf) = model.energy
    bcs = solver.config.boundaries
    mesh = model.domain
    interpolate!(mesh, Uf, U)
    correct_boundaries!(mesh, Uf, U, bcs.U, time)
    interpolate!(mesh, pf, p)
    correct_boundaries!(mesh, pf, p, bcs.p, time)
    interpolate!(mesh, Tf, T)
    correct_boundaries!(mesh, Tf, T, bcs.T, time)
    interpolate!(mesh, rhof, rho)
    flux!(mesh, mdotf, Uf)
    @. mdotf.values *= rhof.values
end

# the primitives, face values, gradients and thermal coefficients of an intermediate stage
function stage_state!(solver, time)
    (; model, gradU, gradRho, gradP, gradT, nueff, mueff, kappa_eff, recon_scheme, cp_val, Pr_val) = solver
    primitive!(solver)
    face_values!(solver, time)
    grad!(gradT)
    grad!(gradU)
    recon_gradients!(recon_scheme, gradRho, gradP)
    update_thermo_coeffs!(mueff, kappa_eff, model.material.rhof, nueff, cp_val, Pr_val)
end

# RMS of the cell residuals over the owned cells of every rank, one reduction for all three
function _residual_norms(R, mesh, n_global)
    Rρ, RρU, RρE = R
    sq(f) = sum(abs2, owned(mesh, f))
    s = global_sum([sq(Rρ), sq(RρU.x) + sq(RρU.y) + sq(RρU.z), sq(RρE)], mesh)
    TF = eltype(s)
    return sqrt(s[1] / TF(n_global)), sqrt(s[2] / TF(n_global)), sqrt(s[3] / TF(n_global))
end

# the time-step control
checkpoint_state(s::Bound{<:Godunov}) = (; dt_control=checkpoint_state(s.dt_control))
restore_state!(s::Bound{<:Godunov}, data::NamedTuple) = (restore_state!(s.dt_control, data.dt_control); nothing)
