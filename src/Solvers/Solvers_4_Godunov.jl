export Godunov, Rusanov, HLLC, FEuler, RK2, RK3, RK4, RK5, MUSCL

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
@inline scaled(a, F) = map(f -> a*f, F)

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

# NEW SECTION: The numerical flux of a face: inviscid minus viscous

# F_f of face f between cells L and R at distance δ (L == R: a boundary face, by the conditions of its patch);
# `g` holds the gas state, its gradients and the conditions of each patch
@inline function numerical_flux(f, L, R, δ, faces, g)
    L == R || return interior_flux(g, faces[f], f, L, R, δ)
    F = on_patch(g.patches, f) do c, i
        face = BoundaryFace(faces, f, L, i)
        map(-, inviscid_flux(g.flux, c.U, c.p, c.T, g, face, L, i), viscous_flux(c.U, c.T, g, face, f, L, i))
    end
    something(F, _no_flux(faces.area[f]))
end

@inline interior_flux(g, face, f, L, R, δ) = map(-, inviscid_flux(g, face, L, R, δ), viscous_flux(g, face, f, L, R, δ))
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
        wall_heat_flux(bc_T, kf, g.T, face, g.time), face.area)
end

# no-slip wall: two-point gradient (U_wall-U_cell)/δ⊗n, orthogonal, avoids thin-cell amplification
@inline function viscous_flux(bc_U::Wall, bc_T, g, face, f, c, i)
    (; area, normal, delta) = face
    TF = typeof(area)
    U_wall = SVector{3,TF}(bc_U.value)
    τn = shear_stress(g.mueff[f], (U_wall - g.U[c]) / delta * normal', normal)
    viscous_flux(τn, U_wall, wall_heat_flux(bc_T, g.kappa_eff[f], g.T, face, g.time), area)
end

# Slip/Symmetry: zero shear + adiabatic → no viscous flux
@inline viscous_flux(bc_U::Union{Slip,Symmetry}, bc_T, g, face, f, c, i) = _no_flux(face.area)

# NEW SECTION: Wall heat flux, by the energy condition

# κ ∂T/∂n (positive into the domain) that the law of the energy condition gives at boundary face `face`; none on a
# periodic face, whose flux is the pair's
@inline wall_heat_flux(bc_T, kf, T, face, time) =
    heat_flux(bc_T, boundary_law(bc_T, face, patch_data(bc_T), (; time)), kf, T[face.cell], face)
@inline heat_flux(bc, r::DiffusiveFlux, kf, TP, face) = oftype(kf, r.q)
@inline heat_flux(bc, r, kf, TP, face) = kf*oftype(kf, something(normal_gradient(bc, r, TP, face), zero(kf)))
@inline heat_flux(bc, ::Nothing, kf, TP, face) = zero(kf)

# NEW SECTION: acoustic Courant number

# spectral radius of the cell: convective (|U·n| + a) face sum and diffusive ν_eff Σ A²/V²
# (= 2 d ν/dx² on a Cartesian cell)
struct AcousticCo{V} <: CourantCriterion
    nu_eff::V
end

function courant_rate!(rate, c::AcousticCo, model)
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

    @. rho = gas_density(p, T_field, TF(model.material.R.values))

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
    prime_face_nut!(model, solver.config.boundaries, solver.region.clock.time)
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
    update_time_step!(dt_control, model, clock.step)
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
    interpolate!(mesh, rhof, rho, Linear(), nothing, bcs.U) # across the periodic pairs of the flow
    flux!(mesh, mdotf, Uf, rhof)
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
