export Godunov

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
courant_criteria(s::Bound{<:Godunov}) = (AcousticCo(s.nu_eff),)
explicit(::Type{<:Godunov}) = true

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
    (; U, p, Uf, pf) = model.flow
    (; rho, nu, cp) = model.material
    cp isa ConstantScalar || throw(ArgumentError("Godunov() takes a calorically perfect gas: give `IdealGas` a constant cp"))
    nu isa ConstantScalar || throw(ArgumentError("Godunov() takes a constant viscosity: " *
        "give `IdealGas(; nu=...)` a number"))
    mesh = model.domain
    TF = value_type(mesh)

    rhoU = VectorField(mesh)
    rhoE = model.energy.rhoE
    W    = StateField((; rho, rhoU, rhoE))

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
    gas = (; rho, U, p, T=T_field, gradRho, gradU, gradP, gradT, Uf, gamma=TF(model.material.gamma.values), R=TF(model.material.R.values))
    W_eqn = Equation(Time(W) + Flux(algorithm.flux, algorithm.reconstruction, W, gas) - ViscousFlux(mueff, kappa_eff, W, gas) == 0;
        name=:W, state.region, bcs=NamedTuple{(:U, :p, :T)}(boundaries), schemes=nothing, integrator=algorithm.time_stepping,
        limit=(; rho=(positive(zero(TF)), typemax(TF))))
    (; model, config, W, W_eqn, S, gradU, gradT, gradRho, gradP, nueff, mueff,
        kappa_eff, mdotf, nu_eff, recon_scheme=algorithm.reconstruction, gas.gamma, R_gas=gas.R,
        cp_val=TF(model.material.cp.values), Pr_val=TF(model.material.Pr.values))
end

# effective viscosity and thermal conductivity
function derived!(solver::Bound{<:Godunov})
    (; model, nueff, mueff, kappa_eff, cp_val, Pr_val) = solver
    update_nueff!(nueff, model.material.nu, model.turbulence)
    update_thermo_coeffs!(mueff, kappa_eff, model.material.rhof, nueff, cp_val, Pr_val)
end

# conserved state, face fields, gradients and viscous coefficients from the primitive fields
function start!(solver::Bound{<:Godunov})
    (; model, W, gradU, gradT, gradRho, gradP, recon_scheme, gamma) = solver
    (; U, p) = model.flow
    (; rho, R) = model.material
    (; T) = model.energy
    mesh = model.domain
    (; rhoU, rhoE) = W.fields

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
    (; model, W_eqn, gradU, gradT, gradRho, gradP, dt_control, recon_scheme) = solver
    mesh = model.domain
    clock = solver.region.clock

    # 1. Time step (adaptive CFL or fixed); local time stepping: time follows the smallest cell step
    update_time_step!(dt_control, model, clock.step)
    dt = landed_step(dt_control, clock, cell_time_step(dt_control))
    terms = landed_step(dt_control, clock, terms_dt(dt_control, mesh))
    clock.dt_prev = clock.taken == 1 ? terms : clock.dt
    clock.dt = terms
    clock.time += landed_step(dt_control, clock)
    time = clock.time

    # 2. Advance W^n → W^{n+1} by the stages of the integrator; the driver stops on a non-finite residual
    stats = advance!(() -> stage_state!(solver, clock.time), W_eqn; dt)
    all(r -> isfinite(r.initial_residual), stats) || return nothing

    # 3. Primitives, face values and mass flux of W^{n+1}, and their gradients read by the turbulence update
    primitive!(solver)
    face_values!(solver, time)
    grad!(gradU)
    grad!(gradT)
    recon_gradients!(recon_scheme, gradRho, gradP)

    # 4. Turbulence update
    update_models!(solver, AfterFlow())

    # 5. Effective viscosity and thermal conductivity
    derived!(solver)
    nothing
end

# U, p and T of the conserved state
function primitive!(solver)
    (; model, W, gamma, R_gas) = solver
    (; U, p) = model.flow
    T = model.energy.T
    foreach_cell(W) do i
        U[i], p[i], T[i] = primitive(W[i]..., gamma, R_gas)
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

# the time-step control
checkpoint_state(s::Bound{<:Godunov}) = (; dt_control=checkpoint_state(s.dt_control))
restore_state!(s::Bound{<:Godunov}, data::NamedTuple) = (restore_state!(s.dt_control, data.dt_control); nothing)
