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

The density-based algorithm of a `Compressible()` flow with `TotalEnergy()`, for supersonic flows with
shocks: advances [ρ, ρU, ρE] with the Riemann solver `flux` (`Rusanov()`, `HLLC()`), the face reconstruction
`reconstruction` (a convection scheme: `Upwind()`, or `MUSCL(limiter)` with `VanLeer()`, `MinMod()` or `Superbee()`) and the
explicit integration `time_stepping` (`FEuler()`, `RK2()`, `SSPRK3()`, or the steady multistage `RK3()`, `RK4()`, `RK5()`).
`Runtime(dt=LocalTimeStepping(...))` steps each cell with its own time step (steady problems).

`time_stepping=Implicit()` solves the state at the new time instead, under the time scheme of the case (`Configuration(time=...)`:
`Euler()`, `BDF2()`, `TRBDF2()`, `ESDIRK3()`, `ESDIRK4()`), so the step is not bound by the acoustic Courant number. Each outer
pass is a linearised solve of [ρ, ρU, ρE] with the settings `solvers.W` (a Krylov solver with `Jacobi()`);
`Runtime(outer_loops=n)` sets how many a step (or stage) takes.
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
const ImplicitGodunov = Godunov{<:Any,<:Any,Implicit}
sets_time(::Bound{<:Godunov}) = true
sets_time(::Bound{<:ImplicitGodunov}) = false
# each explicit pass is a full update that advances the clock
max_outer_loops(::Type{<:Godunov}) = 1
max_outer_loops(::Type{<:ImplicitGodunov}) = typemax(Int)
supports(::Type{<:ImplicitGodunov}, ::Union{BDF2,MultistageScheme}) = true
courant_criteria(s::Bound{<:Godunov}) = (AcousticCo(s.nu_eff),)
explicit(::Type{<:Godunov}) = true
explicit(::Type{<:ImplicitGodunov}) = false

function setup(algorithm::Godunov, state)
    (; model, config) = state
    (; schemes, boundaries) = config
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

    # gradients of the reconstruction (gradU reused from StrainRate); ρ has no schemes and takes p's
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
    W_eqn = Equation(Time(W) + InviscidFlux(algorithm.flux, algorithm.reconstruction, W, gas) - ViscousFlux(mueff, kappa_eff, W, gas) == 0;
        name=:W, state.region, bcs=NamedTuple{(:U, :p, :T)}(boundaries), schemes=nothing,
        _state_settings(algorithm.time_stepping, W, config.solvers)...,
        limit=(; rho=(positive(zero(TF)), typemax(TF))))
    (; model, config, W, W_eqn, S, gradU, gradT, gradRho, gradP, nueff, mueff,
        kappa_eff, mdotf, nu_eff, algorithm.reconstruction, gas.gamma, R_gas=gas.R,
        cp_val=TF(model.material.cp.values), Pr_val=TF(model.material.Pr.values))
end

# the convergence of each quantity, for a state without a matrix
_state_settings(integrator, W, solvers) = (; solver=NamedTuple{filter(∈(keys(W.fields)), keys(solvers))}(solvers), integrator)
_state_settings(::Implicit, W, solvers) = (; solver=get(solvers, :W, nothing))

# effective viscosity and thermal conductivity
function derived!(solver::Bound{<:Godunov})
    (; nu, rhof) = solver.model.material
    update_nueff!(solver.nueff, nu, solver.model.turbulence)
    diffusivities!(solver, rhof)
end
# at the density `rhof` and the viscosity ν + ν_t of the step
function diffusivities!((; mueff, kappa_eff, nueff, cp_val, Pr_val), rhof)
    @. mueff = rhof*nueff
    @. kappa_eff = mueff*cp_val/Pr_val
    nothing
end

# conserved state, face fields, gradients and viscous coefficients from the primitive fields
function start!(solver::Bound{<:Godunov})
    (; model, W, gamma, R_gas) = solver
    (; U, p) = model.flow
    (; rho) = model.material
    (; T) = model.energy
    mesh = model.domain
    (; rhoU, rhoE) = W.fields

    @. rho = gas_density(p, T, R_gas)
    foreach_cell(rho) do i
        rhoU[i] = rho[i] * U[i]
        rhoE[i] = total_energy(rho[i], U[i], p[i], gamma)
    end

    face_values!(solver, solver.region.clock.time)
    prime_face_nut!(model, solver.config.boundaries, solver.region.clock.time)
    derived!(solver)
    gradients!(solver)
    nothing
end

function iterate!(solver::Bound{<:Godunov})
    (; model, W_eqn, dt_control) = solver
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
    update_gas!(solver, time)
end

# a linearised solve of W at the time of the step or stage
function iterate!(solver::Bound{<:ImplicitGodunov})
    time = solver.region.clock.time
    if first_pass(solver) # the conditions are of another time than the last solve's, the state of another try of the step
        gas_state!(solver, time)
        foreach(derived!, solver.models)
        derived!(solver)
    end
    stats = solve!(solver.W_eqn)
    all(r -> isfinite(r.initial_residual), stats) || return nothing
    update_gas!(solver, time)
end

# what follows from a new state
function update_gas!(solver, time)
    # 3. Primitives, face values and mass flux of W^{n+1}, and their gradients read by the turbulence update
    gas_state!(solver, time)

    # 4. Turbulence update
    update_models!(solver, AfterFlow())

    # 5. Effective viscosity and thermal conductivity
    derived!(solver)
    nothing
end

# the primitives, face values and gradients of the conserved state
gas_state!(solver, time) = (primitive!(solver); face_values!(solver, time); gradients!(solver))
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

# the gradients of the viscous flux, and those the reconstruction reads
function gradients!(solver)
    (; gradU, gradT, gradRho, gradP, reconstruction) = solver
    grad!(gradU)
    grad!(gradT)
    isempty(requires(reconstruction)) || (grad!(gradRho); grad!(gradP))
    nothing
end

# the same and the thermal coefficients of an intermediate stage
stage_state!(solver, time) = (gas_state!(solver, time); diffusivities!(solver, solver.model.material.rhof))

# the time-step control
checkpoint_state(s::Bound{<:Godunov}) = (; dt_control=checkpoint_state(s.dt_control))
restore_state!(s::Bound{<:Godunov}, data::NamedTuple) = (restore_state!(s.dt_control, data.dt_control); nothing)
