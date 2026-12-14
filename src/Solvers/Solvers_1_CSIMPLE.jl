export csimple!, CSIMPLE, CSIMPLEC

"""
    csimple!(
        model_in, config; 
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true,
        transpose_stress=true, consistent=false
    )

Compressible variant of the SIMPLE algorithm with a sensible enthalpy transport equation for the energy. 

# Input arguments

- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `inner_loops` not used by this solver (default = `0`)
- `transpose_stress` include the explicit viscous stress ∇·(μ_eff dev2((∇U)ᵀ)) in the momentum equation (default = `true`)
- `consistent` use the consistent (SIMPLEC) pressure–velocity coupling (default = `false`). The pressure equation and the velocity and face-flux corrections then use rDt = V/(a_P + Σ a_N), the inverse row sum of the under-relaxed momentum matrix (a_N ≤ 0 are its off-diagonal coefficients), instead of rD = V/a_P. Unlike rD, rDt does not shrink with the velocity relaxation factor, so the pressure Laplacian keeps its weight against the compressibility term ∇·(ψ_f ((H/a_P)·S) p) of `Compressible` fluids, which can keep steady transonic runs stable where the default coupling amplifies round-off until the run diverges. The converged solution is unchanged; only the path to it differs. Rows with Σ_N a_N + a_P ≤ 10⁻³ a_P keep rD

# Output

- `Ux` Vector of x-velocity residuals for each iteration.
- `Uy` Vector of y-velocity residuals for each iteration.
- `Uz` Vector of y-velocity residuals for each iteration.
- `p` Vector of pressure residuals for each iteration.
- `e` Vector of energy residuals for each iteration.

"""
csimple!(model, config; consistent=false, ncorrectors=0, pref=nothing, inner_loops=0, kwargs...) =
    run!(model, config; algorithm=(consistent ? CSIMPLEC : CSIMPLE)(; ncorrectors, pref), kwargs...)

"""
    CSIMPLE(; ncorrectors=0, pref=nothing)
    CSIMPLEC(; ncorrectors=0, pref=nothing)

Steady pressure-based coupling for `WeaklyCompressible` and `Compressible` fluids with a sensible
enthalpy equation, solved after the momentum predictor. `CSIMPLEC` uses the consistent coefficient
rDt (see `csimple!`, `consistent=true`).
"""
@kwdef struct CSIMPLE{P} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
end

@kwdef struct CSIMPLEC{P} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
end

"""
    CPISO(; ncorrectors=0, pref=nothing, inner_loops=2)

Transient pressure-based coupling for `WeaklyCompressible` and `Compressible` fluids with a
sensible enthalpy equation; `outer_loops` of `Runtime` repeats momentum, energy and pressure within
a time step.
"""
@kwdef struct CPISO{P} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
    inner_loops::Int = 2
end

const SteadyCompressible = Union{CSIMPLE,CSIMPLEC}
const CompressibleFamily = Union{SteadyCompressible,CPISO}
const PressureBased = Union{WeaklyCompressible,Compressible}

built_on(::Type{<:CompressibleFamily}) = :flow
slots(::Type{<:CompressibleFamily}) = (BeforeFlow(), AfterMomentum(), AfterFlow())
default_algorithm(::PressureBased, ::Steady) = CSIMPLE()
default_algorithm(::PressureBased, ::Transient) = CPISO()
update_models!(solver::Bound{<:CompressibleFamily}, ::AfterFlow) = _update_turbulence!(solver)

# fields, equations, energy and turbulence models shared by CSIMPLE and CPISO
function compressible_setup(algorithm, state; psi=nothing)
    (; model, config) = state
    transpose_stress = get(state, :transpose_stress, true)
    (; solvers, schemes, runtime, boundaries) = config
    (; U, p, Uf, pf) = model.momentum
    (; rho) = model.fluid
    mesh = model.domain

    bindings = Bindings(; region=state.region, schemes, boundaries, fields=(; U, p))
    ∇p = bind!(bindings, grad(p; buffer=pf))
    mdotf = FaceScalarField(mesh)
    rhorDf = FaceScalarField(mesh)
    initialise!(rhorDf, 1.0)
    mueff = FaceScalarField(mesh)
    divHv = ScalarField(mesh)
    gradU = bind!(bindings, grad(U; buffer=Uf)) # also feeds the LinearUpwind face reconstruction

    U_eqn = Equation(
        Time(rho, U) + Divergence(mdotf, U) - viscous_stress(state.region, mueff, U, cell_mueff(rho, model.fluid.nu, model.turbulence), transpose_stress) == 0;
        name=:U, region=state.region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, runtime,
        bindings)

    pconv = model.fluid isa Compressible ? FaceScalarField(mesh) : nothing
    pterms = _compressible_pressure_terms(model.fluid, rhorDf, pconv, p)
    # correction(fvm::ddt(p)) means d(p)/d(t) - d(pold)/d(t)
    p_eqn = Equation(
        (isnothing(psi) ? pterms : Time(psi, p) + pterms) == -Source(divHv);
        name=:p, region=state.region, bcs=boundaries.p, schemes=schemes.p, solver=solvers.p, runtime,
        relaxation=Explicit(), correctors=algorithm.ncorrectors, grad=∇p, bindings,
        limit=solvers.p.limit)

    energyModel = initialise(model.energy, model, mdotf, rho, p_eqn.eqn, config; region=state.region)
    turbulenceModel, config = initialise(model.turbulence, model, mdotf, p_eqn.eqn, config; region=state.region)
    nueff = FaceScalarField(mesh)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    Psif = FaceScalarField(mesh)
    (; model, config, transpose_stress, U, p, mdotf, rhorDf, mueff, nueff, divHv, pconv,
        ∇p, gradU, U_eqn, p_eqn, energyModel, turbulenceModel, Hv, rD, Psif)
end

_compressible_pressure_terms(::WeaklyCompressible, rhorDf, pconv, p) = -Laplacian(rhorDf, p)
_compressible_pressure_terms(::Compressible, rhorDf, pconv, p) = -Laplacian(rhorDf, p) + Divergence(pconv, p)

# old values of the energy source terms, once per step
function store_energy_levels!(solver)
    (; model, U) = solver
    rho = model.fluid.rho
    @. model.energy.prevRhoK = rho.values*0.5*(U.x.values^2 + U.y.values^2 + U.z.values^2)
    @. model.energy.prevP = solver.p.values
end

# the energy model of today's Physics and the compressibility it sets, after the momentum predictor
function update_models!(solver::Bound{<:CompressibleFamily}, ::AfterMomentum)
    (; energyModel, model, mdotf, ∇p, gradU, mueff, Psi, Psif, config) = solver
    (; time, dt) = solver.region.clock
    energy!(energyModel, model, mdotf, ∇p, gradU, mueff, time, dt, config)
    thermo_Psi!(model, Psi)
    thermo_Psi!(model, Psif, time, config)
end

function setup(algorithm::SteadyCompressible, state)
    (; model, config) = state
    check_distributed_support(:CSIMPLE, model)
    reject_crank_nicolson(config.schemes, "csimple!",
        "a steady solver has no time levels; use SteadyState")
    check_steady_runtime(model, config.runtime)
    base = compressible_setup(algorithm, state)
    mesh = model.domain
    (; U, p, mdotf, divHv, gradU, rD) = base
    (; boundaries) = base.config
    (; Uf, pf) = model.momentum
    S = StrainRate(gradU, T(gradU), U, Uf)
    rDt = algorithm isa CSIMPLEC ? ScalarField(mesh) : rD # consistent coupling coefficient
    Psi = ScalarField(mesh)
    Uface = FaceView(U; region=state.region, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(base.Hv; region=state.region, bcs=boundaries.U, buffer=Uf) # reuses Uf
    div_Hv = Div(mdotf; mesh, result=divHv)
    pface = FaceView(p; region=state.region, bcs=boundaries.p, buffer=pf)
    (; base..., Uf, pf, S, rDt, Psi, Uface, Hvface, div_Hv, pface)
end

# density and face mass flux from the state equation, then what the first iteration reads
function compressible_start!(solver)
    (; model, config, mdotf, ∇p, gradU, nueff, mueff, Psi, Psif, Uf, transpose_stress) = solver
    mesh = model.domain
    (; rho, rhof, nuf) = model.fluid
    clock = solver.region.clock
    grad!(∇p)
    thermo_Psi!(model, Psi); thermo_Psi!(model, Psif, clock.time, config)
    @. rho.values = Psi.values * solver.p.values
    @. rhof.values = Psif.values * solver.pf.values
    first_flux!(mdotf, clock, model.momentum, mesh, Uf, rhof)
    update_viscosity!(model.fluid, model.energy, config)
    transpose_stress && prime_face_nut!(model, config.boundaries, config)
    update_nueff!(nueff, nuf, model.turbulence)
    @. mueff.values = nueff.values * rhof.values
    grad!(gradU) # for the stress term of the first iteration
    nothing
end

function start!(solver::Bound{<:SteadyCompressible})
    interpolate!(solver.Uface)
    compressible_start!(solver)
end

function iterate!(solver::Bound{<:SteadyCompressible})
    (; model, config, U, p, U_eqn, p_eqn, ∇p, Hv, rD, rDt, rhorDf, mdotf, pconv, Psif, Uf, pf,
        Hvface, pface, div_Hv) = solver
    (; pref, ncorrectors) = solver.params
    (; rhof) = model.fluid
    (; schemes, boundaries) = config

    update_models!(solver, BeforeFlow())
    first_pass(solver) && store_energy_levels!(solver)
    solve!(U_eqn, -∇p)
    update_models!(solver, AfterMomentum())

    inverse_diagonal!(rD, U_eqn.eqn)
    consistent_diagonal!(solver.params, solver)
    interpolate_periodic!(rhorDf, rDt, boundaries.U, config)
    @. rhorDf.values *= rhof.values

    H!(Hv, U_eqn.eqn)
    interpolate!(Hvface)

    if model.fluid isa Compressible
        flux!(pconv, Uf)
        @. pconv.values *= Psif.values
        flux!(mdotf, Uf)
        @. mdotf.values *= rhof.values
        interpolate!(pface)
        @. mdotf.values -= mdotf.values*Psif.values*pf.values/rhof.values
    else
        flux!(mdotf, Uf)
        @. mdotf.values *= rhof.values
    end
    consistent_faces!(solver.params, solver)
    div!(div_Hv)
    consistent_cells!(solver.params, solver)

    # the uncorrected solve takes no reference, as before
    solve!(p_eqn; reference=ncorrectors > 0 ? pref : nothing)

    # Correct pressure-dependent fluxes before under-relaxing cell pressure.
    grad!(∇p)
    model.fluid isa Compressible &&
        add_pressure_convection_flux!(mdotf, pconv, p, pf, schemes.p.divergence, config)
    correct_mass_flux!(
        mdotf, p_eqn.eqn, config;
        previous=boundary_reference(p_eqn), time=solver.region.clock.time,
        nonorthogonal=p_eqn.correction)

    relax!(p_eqn)
    grad!(∇p)
    correct_velocity!(U, Hv, ∇p, rDt)

    last_pass(solver) || return nothing
    update_models!(solver, AfterFlow())
    update_viscosity!(model.fluid, model.energy, config)
    update_nueff!(solver.nueff, model.fluid.nuf, model.turbulence)
    update_density!(solver)
    dynamic_viscosity!(model, solver.nueff, solver.mueff)
end

# the consistent (SIMPLEC) coupling: coefficient, face part, then cell part after the face fluxes
# were built from H/a_P
consistent_diagonal!(::CSIMPLE, solver) = nothing
consistent_faces!(::CSIMPLE, solver) = nothing
consistent_cells!(::CSIMPLE, solver) = nothing
consistent_diagonal!(::CSIMPLEC, s) = consistent_inverse_diagonal!(s.rDt, s.rD, s.U_eqn.eqn, s.config)
function consistent_faces!(::CSIMPLEC, s)
    (; model, mdotf, rDt, rD, p, pf, pface, config) = s
    model.fluid isa Compressible || interpolate!(pface) # the compressible flux already did
    consistent_flux!(mdotf, model.fluid.rhof, rDt, rD, p, pf, config)
end
consistent_cells!(::CSIMPLEC, s) = consistent_H!(s.Hv, s.rDt, s.rD, s.∇p, s.config)

function update_density!(solver::Bound{<:SteadyCompressible})
    (; model, Psi, Psif, p, pf) = solver
    (; rho, rhof) = model.fluid
    if model.fluid isa WeaklyCompressible
        rhorelax = solver.config.solvers.p.relax
        @. rho.values = rho.values * (1-rhorelax) + Psi.values * p.values * rhorelax
        @. rhof.values = rhof.values * (1-rhorelax) + Psif.values * pf.values * rhorelax
    else
        @. rho.values = Psi.values * p.values
        @. rhof.values = Psif.values * pf.values
    end
end

# face and cell dynamic viscosities from the current density and kinematic viscosities
function dynamic_viscosity!(model, nueff, mueff)
    (; rho, rhof, nu) = model.fluid
    @. mueff.values = rhof.values*nueff.values
    if model.turbulence isa Laminar
        @. model.energy.mueff_cell.values = rho.values*nu.values
    else
        @. model.energy.mueff_cell.values = rho.values*(nu.values + model.turbulence.nut.values)
    end
end
