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
    Godunov(; flux=Rusanov(), reconstruction=Upwind(), pseudo_time=LocalTimeStepping())

The density-based algorithm of a `Compressible()` flow with `TotalEnergy()`, for supersonic flows with
shocks: advances [ρ, ρU, ρE] with the Riemann solver `flux` (`Rusanov()`, `HLLC()`), the face reconstruction
`reconstruction`: a convection scheme, `Upwind()`, or `MUSCL(limiter)` with `VanLeer()`, `MinMod()` or `Superbee()`. The `time` of
the case sets how the state advances:

- `Transient(RK2(); dt)`, also `FEuler()` and `SSPRK3()`: explicitly, the step bound by the acoustic Courant number.
- `Transient(BDF2(); dt)`, also `Euler()`, `TRBDF2()`, `ESDIRK3()` and `ESDIRK4()`: solved at the new time, for longer steps. Each
  of the `outer_loops` is a linearised solve of [ρ, ρU, ρE] with the settings `solvers.W` (a Krylov solver with `Jacobi()`).
- `Steady(iterations=n)`: marched to the steady state with `pseudo_time`, each cell with its own step ([`LocalTimeStepping`](@ref)).
"""
@kwdef struct Godunov{F,R,T} <: AbstractAlgorithm
    flux::F = Rusanov()
    reconstruction::R = Upwind()
    pseudo_time::T = LocalTimeStepping()
end

built_on(::Type{<:Godunov}) = :flow
accepts(::Type{<:Godunov}, flow) = flow isa Compressible
writes(::Type{<:Godunov}) = (:rho, :rhoE, :T)
closes_pass(::Type{<:Godunov}) = true
supports(::Type{<:Godunov}, ::Union{BDF2,MultistageScheme}) = true
supports(::Type{<:Godunov}, s::AbstractIntegrator) = time_accurate(s)
pseudo_time(a::Godunov) = a.pseudo_time
courant_criteria(s::Bound{<:Godunov}) = (AcousticCo(s.nu_eff),)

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

    gradU  = kept!(bind!(state.region, grad(U))) # the turbulence model's ∇U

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
        _advancing(state.region.scheme, config.solvers)...,
        bounds=(; rho=(positive(zero(TF)), typemax(TF))))
    (; model, config, W, W_eqn, gradU, gradT, gradRho, gradP, nueff, mueff,
        kappa_eff, mdotf, nu_eff, algorithm.reconstruction, gas.gamma, R_gas=gas.R,
        cp_val=TF(model.material.cp.values), Pr_val=TF(model.material.Pr.values))
end

# how the state advances: explicitly, or by a solve at the new time
_advancing(integrator::AbstractIntegrator, solvers) = (; integrator)
_advancing(::TimeScheme, solvers) = (; solver=solvers.W)

# effective viscosity and thermal conductivity
function derived!(solver::Bound{<:Godunov})
    update_nueff!(solver.nueff, solver.model.material.nuf, solver.model.turbulence)
    diffusivities!(solver, solver.model.material.rhof)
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

iterate!(solver::Bound{<:Godunov}) = advance_state!(solver, solver.region.scheme)
function advance_state!(solver, ::AbstractIntegrator)
    clock = solver.region.clock
    advance!(() -> stage_state!(solver, clock.time), solver.W_eqn; dt=cell_time_step(solver.dt_control, clock))
    gas_state!(solver, clock.time)
end

# a linearised solve of W at the time of the step or stage
function advance_state!(solver, ::TimeScheme)
    time = solver.region.clock.time
    if first_pass(solver) # the conditions are of another time than the last solve's, the state of another try of the step
        gas_state!(solver, time)
        foreach(derived!, solver.models)
        derived!(solver)
    end
    solve!(solver.W_eqn)
    gas_state!(solver, time)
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
