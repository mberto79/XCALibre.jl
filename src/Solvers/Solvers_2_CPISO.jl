export cpiso!, CPISO

"""
    cpiso!(model, config;
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true)

Compressible and transient variant of the PISO algorithm with a sensible enthalpy transport equation for the energy.

# Input arguments

- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `inner_loops` number to inner loops used in transient solver based on PISO algorithm (default = `0`)
- `outer_loops` passes over momentum, energy and pressure per time step, so that the density of
  the time terms matches the state equation at the new time level (default = `1`)
- `transpose_stress` include the explicit viscous stress ∇·(μ_eff dev2((∇U)ᵀ)) in the momentum equation (default = `true`)

# Output

- `Ux` Vector of x-velocity residuals for each iteration.
- `Uy` Vector of y-velocity residuals for each iteration.
- `Uz` Vector of y-velocity residuals for each iteration.
- `p` Vector of pressure residuals for each iteration.
"""
cpiso!(model, config; ncorrectors=0, pref=nothing, inner_loops=2, kwargs...) =
    run!(model, config; algorithm=CPISO(; ncorrectors, pref, inner_loops), kwargs...)

function setup(algorithm::CPISO, state)
    (; model, config) = state
    check_distributed_support(:CPISO, model)
    check_time_schemes(config.schemes)
    Psi = ScalarField(model.domain)
    base = compressible_setup(algorithm, state; psi=Psi)
    mesh = model.domain
    (; U, p, mdotf, mueff, nueff, divHv, gradU, U_eqn, p_eqn, turbulenceModel) = base
    config = base.config
    (; boundaries) = config
    (; pf) = model.momentum
    Uf = FaceVectorField(mesh)
    S = StrainRate(gradU, T(gradU), U, Uf)
    Uface = FaceView(U; region=state.region, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(base.Hv; region=state.region, bcs=boundaries.U, buffer=Uf) # reuses Uf
    div_Hv = Div(mdotf; mesh, result=divHv)
    pface = FaceView(p; region=state.region, bcs=boundaries.p, buffer=pf)
    tflux = TimeFlux(U_eqn.eqn, mesh, boundaries.U)
    clock = state.region.clock
    lagged = LaggedTerms(U_eqn.eqn, (mdotf, mueff, nueff, gradU.result,
        explicit_fields(turbulenceModel, model)...); levels=((p_eqn.eqn, p, Psi),),
        evaluate=() -> (eddy_viscosity!(turbulenceModel, model, S, clock.time, config);
            update_effective_viscosity!(model, nueff, mueff, config)))
    dt_control = TimeStepControl((ConvectiveCo(),), model, config)
    (; base..., Uf, pf, S, Psi, Uface, Hvface, div_Hv, pface, tflux, lagged, dt_control)
end

step_dt(solver::Bound{<:CPISO}) = time_step(solver.dt_control)

function start!(solver::Bound{<:CPISO})
    flux!(solver.mdotf, solver.Uface)
    compressible_start!(solver)
end

function iterate!(solver::Bound{<:CPISO})
    (; model, config, U, p, U_eqn, p_eqn, ∇p, Hv, rD, rhorDf, mdotf, pconv, Psi, Psif, Uf, pf,
        Hvface, pface, div_Hv, tflux) = solver
    (; pref, ncorrectors, inner_loops) = solver.params
    (; rho, rhof) = model.fluid
    (; schemes, solvers, boundaries) = config
    clock = solver.region.clock
    time, dt = clock.time, clock.dt

    if first_pass(solver)
        begin_time_flux!(tflux, mdotf, U, rho, nothing, dt; pressure=(p, ∇p))
        extrapolate_lagged!(solver.lagged, time, dt, config) # explicit terms at the time level of the scheme
        store_energy_levels!(solver)
    end
    update_models!(solver, BeforeFlow())

    solve!(U_eqn, -∇p)
    # energy after the predictor so dp/dt = (p_corrected - prevP)/dt ≠ 0
    update_models!(solver, AfterMomentum())

    # Pressure correction setup (outside corrector loop)
    inverse_diagonal!(rD, U_eqn.eqn)
    interpolate_periodic!(rhorDf, rD, boundaries.U, config)
    @. rhorDf.values *= rhof.values

    for i ∈ 1:inner_loops
        H!(Hv, U_eqn.eqn)
        interpolate!(Hvface)

        if model.fluid isa Compressible
            flux!(pconv, Uf)
            time_flux!(tflux, pconv, rD, boundaries.U, time, config; rhof=rhof)
            @. pconv.values *= Psif.values
            flux!(mdotf, Uf)
            time_flux!(tflux, mdotf, rD, boundaries.U, time, config; rhof=rhof)
            @. mdotf.values *= rhof.values
            interpolate!(pface)
            @. mdotf.values -= mdotf.values*Psif.values*pf.values/rhof.values
        else
            flux!(mdotf, Uf)
            time_flux!(tflux, mdotf, rD, boundaries.U, time, config; rhof=rhof)
            @. mdotf.values *= rhof.values
        end
        div!(div_Hv)

        # the uncorrected solve takes no reference, as before
        solve!(p_eqn; reference=ncorrectors > 0 ? pref : nothing)

        # All pressure-dependent fluxes use the unrelaxed pressure solution.
        grad!(∇p)
        model.fluid isa Compressible &&
            add_pressure_convection_flux!(mdotf, pconv, p, pf, schemes.p.divergence, config)
        correct_mass_flux!(
            mdotf, p_eqn.eqn, config;
            previous=boundary_reference(p_eqn), time=time,
            nonorthogonal=p_eqn.correction)

        relax!(p_eqn; factor=i == inner_loops ? one(solvers.p.relax) : solvers.p.relax)
        grad!(∇p)

        # TO-DO: this needs to be exposed to users eventually
        @. rho.values = max.(Psi.values * p.values, 0.001)
        @. rhof.values = max.(Psif.values * pf.values, 0.001)

        correct_velocity!(U, Hv, ∇p, rD)
    end

    last_pass(solver) || return nothing
    update_models!(solver, AfterFlow())
    update_effective_viscosity!(model, solver.nueff, solver.mueff, config)
    update_time_step!(solver.dt_control, model, config, clock.step + 1) # dt of the next step
end

# molecular, effective and dynamic viscosities from the current fields
function update_effective_viscosity!(model, nueff, mueff, config)
    update_viscosity!(model.fluid, model.energy, config)
    update_nueff!(nueff, model.fluid.nuf, model.turbulence)
    dynamic_viscosity!(model, nueff, mueff)
end
