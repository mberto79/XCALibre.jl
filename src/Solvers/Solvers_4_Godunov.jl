export Godunov

# NEW SECTION: acoustic Courant number

# spectral radius of the cell: the convective face sum (|U⋅n| + a)A/2V and the diffusive ΓA/δV (2dΓ/dx² on a Cartesian cell),
# Γ the larger diffusivity of momentum and heat
struct AcousticCo{D} <: CourantCriterion
    diffusivity::D
end

function courant_rate!(rate, c::AcousticCo, model)
    mesh = model.domain
    (; U, p) = model.flow
    rho, Γ, gamma = model.material.rho, c.diffusivity, model.material.gamma.values
    A, n, V, δ = mesh.faces.area, mesh.faces.normal, mesh.cells.volume, mesh.faces.delta
    surface_sum!(rate, mesh) do f, s, i, j
        a = sound_speed(oftype(V[i], gamma), p[i], rho[i])
        (abs(U[i] ⋅ n[f]) + a)*A[f]/(2*V[i]) + Γ[i]*A[f]/(δ[f]*V[i])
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
@kwdef struct Godunov{F,R,T<:LocalTimeStepping} <: AbstractAlgorithm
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
courant_criteria(s::Bound{<:Godunov}) = (AcousticCo(s.diffusivity),)

function setup(algorithm::Godunov, state)
    (; model, config) = state
    (; schemes, boundaries) = config
    (; U, p, Uf, pf) = model.flow
    (; rho, nu, cp) = model.material
    cp isa ConstantScalar || throw(ArgumentError("Godunov() takes a calorically perfect gas: give `IdealGas` a constant cp"))
    nu isa ConstantScalar || throw(ArgumentError("Godunov() takes a constant viscosity: " *
        "give `IdealGas(; nu=...)` a number"))
    isnothing(ModelPhysics.gravity(params(model.flow))) || throw(ArgumentError("Godunov() takes no gravity: use CSIMPLE() or CPISO()"))
    mesh = model.domain
    TF = value_type(mesh)

    rhoU = VectorField(mesh)
    rhoE = model.energy.rhoE
    W    = StateField((; rho, rhoU, rhoE))

    gradU  = velocity_gradient(state.region, model.flow) # the turbulence model's ∇U

    T_field = model.energy.T
    gradT   = Grad(T_field, schemes.T; region=state.region, bcs=boundaries.T, buffer=model.energy.Tf)

    # gradients of the reconstruction (gradU reused from StrainRate); ρ has no schemes and takes p's
    gradRho = Grad(rho, schemes.p; region=state.region, bcs=(), buffer=model.material.rhof)
    gradP   = Grad(p, schemes.p; region=state.region, bcs=boundaries.p, buffer=pf)
    pface   = FaceView(p; state.region, bcs=boundaries.p, buffer=pf)

    nueff     = FaceScalarField(mesh)
    mueff     = FaceScalarField(mesh)
    kappa_eff = model.energy.kappaf
    mdotf     = model.flow.mdotf

    R = TF(model.material.R.values)
    @. rho = gas_density(p, T_field, R)

    # the conserved state the stages advance; the primitives are derived from it (rebuilt from them, not bitwise)
    restart_data!(state.region, :rhoU, rhoU)
    # the end of a step computes them for the next
    foreach(((n, f),) -> restart_data!(state.region, n, f),
        (:gradU => gradU.result, :gradT => gradT.result, :gradRho => gradRho.result, :gradP => gradP.result,
        :mueff => mueff,
        :kappa_eff => kappa_eff))
    gas = (; rho, U, p, T=T_field, gradU, gamma=TF(model.material.gamma.values), R)
    W_eqn = Equation(Time(W) + InviscidFlux(algorithm.flux, algorithm.reconstruction, W, (; gas..., gradRho, gradP))
        - ViscousFlux(mueff, kappa_eff, W, (; gas..., gradT, Uf)) == 0;
        name=:W, state.region, bcs=NamedTuple{(:U, :p, :T)}(boundaries), schemes=nothing,
        _advancing(state.region.scheme, config.solvers)...,
        bounds=(; rho=(positive(zero(TF)), typemax(TF))))
    ν, γ, Pr, Pr_t = TF(nu[1]), gas.gamma, TF(model.material.Pr[1]), TF(params(model.energy).Pr_t)
    alphat = eddy_diffusivity(state.region, model.turbulence.nutf, model.material.Pr, Pr_t)
    diffusivity = Pointwise(νt -> max(ν + νt, γ*(ν/Pr + νt/Pr_t)), model.turbulence.nut)
    (; model, config, W, W_eqn, gradU, gradT, gradRho, gradP, pface, nueff, mueff, alphat,
        kappa_eff, mdotf, diffusivity, algorithm.reconstruction, gas.gamma, R_gas=R,
        cp_val=TF(model.material.cp.values), Pr_val=Pr)
end

# how the state advances: explicitly, or by a solve at the new time
_advancing(integrator::AbstractIntegrator, solvers) = (; integrator)
_advancing(::TimeScheme, solvers) = (; solver=solvers.W)

# effective viscosity and thermal conductivity
function derived!(solver::Bound{<:Godunov})
    update_nueff!(solver.nueff, solver.model.material.nuf, solver.model.turbulence)
    eddy_diffusivity!(solver.alphat)
    diffusivities!(solver, solver.model.material.rhof)
end
# at the density `rhof` and the viscosity ν + ν_t of the step
function diffusivities!((; model, mueff, kappa_eff, nueff, alphat, cp_val, Pr_val), rhof)
    @. mueff = rhof*nueff
    @. kappa_eff = rhof*cp_val*(model.material.nuf/Pr_val + alphat.result)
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

    interpolate!(mesh, model.material.rhof, rho)
    derived!(solver) # the temperature of a wall that takes a heat flux reads the conductivity
    gradients!(solver)
end

iterate!(solver::Bound{<:Godunov}) = advance_state!(solver, solver.region.scheme)
function advance_state!(solver, ::AbstractIntegrator)
    advance!(() -> stage_state!(solver), solver.W_eqn; dt=cell_time_step(solver.dt_control, solver.region.clock))
    gas_state!(solver)
end

# a linearised solve of W at the time of the step or stage
function advance_state!(solver, ::TimeScheme)
    if first_pass(solver) # the conditions are of another time than the last solve's, the state of another try of the step
        gas_state!(solver)
        foreach(derived!, solver.models)
        derived!(solver)
    end
    solve!(solver.W_eqn)
    gas_state!(solver)
end

# the primitives, face values and gradients of the conserved state
gas_state!(solver) = (primitive!(solver); gradients!(solver))
# U, p and T of the conserved state
function primitive!(solver)
    (; model, W, gamma, R_gas) = solver
    (; U, p) = model.flow
    T = model.energy.T
    foreach_cell(W) do i
        U[i], p[i], T[i] = primitive(W[i]..., gamma, R_gas)
    end
end

# the face values and gradients of the primitives, those the reconstruction reads among them, and the mass flux
function gradients!((; model, mdotf, gradU, gradT, gradRho, gradP, pface, reconstruction))
    (; rho, rhof) = model.material
    if isempty(requires(reconstruction))
        interpolate!(model.domain, rhof, rho)
        grad!((gradU, gradT))
        interpolate!(pface) # a total pressure reads Uf
    else
        grad!((gradRho, gradU, gradP, gradT)) # rhof first: the condition of a mass flow reads it
    end
    flux!(model.domain, mdotf, model.flow.Uf, rhof)
end

# the same and the thermal coefficients of an intermediate stage
stage_state!(solver) = (gas_state!(solver); diffusivities!(solver, solver.model.material.rhof))

