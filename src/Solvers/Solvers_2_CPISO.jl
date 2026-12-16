export cpiso!, CPISO

"""
    cpiso!(model, config;
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true)

Compressible and transient variant of the PISO algorithm with a sensible enthalpy transport equation for the energy.

# Input arguments

- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC (default = `nothing`)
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
    Psi = ScalarField(model.domain)
    base = compressible_setup(algorithm, state; psi=Psi)
    mesh = model.domain
    (; U, p, ∇p, mdotf, mueff, nueff, divHv, gradU, U_eqn, p_eqn, turbulenceModel) = base
    config = base.config
    (; boundaries) = config
    (; Uf, pf) = model.momentum
    S = StrainRate(gradU, T(gradU), U)
    Uface = FaceView(U; region=state.region, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(base.Hv; region=state.region, bcs=boundaries.U)
    div_Hv = Div(mdotf; mesh, result=divHv)
    pface = FaceView(p; region=state.region, bcs=boundaries.p, buffer=pf)
    tflux = TimeFlux(U_eqn, mesh, boundaries.U)
    (; region) = state
    clock = region.clock
    rho = model.fluid.rho
    on_step_start!(region, () -> begin_time_flux!(tflux, mdotf, U, rho, nothing, clock.dt; pressure=(p, ∇p)))
    # the old level of the pressure equation before anything changes rho or Psi
    on_step_start!(region, () -> time_level!(p_eqn.time_term, p, Psi, clock.time, config))
    predict!(region, mdotf, mueff, nueff, gradU.result, explicit_fields(turbulenceModel, model)...;
        initial=() -> (eddy_viscosity!(turbulenceModel, model, S, clock.time, config);
            update_effective_viscosity!(model, nueff, mueff, config)))
    dt_control = TimeStepControl((ConvectiveCo(),), model, config)
    (; base..., pf, S, Psi, Uface, Hvface, div_Hv, pface, tflux, dt_control)
end

supports(::Type{<:CPISO}, ::CrankNicolson) = true
step_dt(solver::Bound{<:CPISO}) = time_step(solver.dt_control)

start!(solver::Bound{<:CPISO}) = compressible_start!(solver)

function iterate!(solver::Bound{<:CPISO})
    (; model, config, U, p, U_eqn, p_eqn, ∇p, gradU, Hv, rD, rhorDf, mdotf, pconv, Psi, Psif, pf,
        Hvface, pface, div_Hv, tflux) = solver
    (; pref, inner_loops) = solver.params
    (; rho, rhof) = model.fluid
    (; schemes, boundaries) = config
    clock = solver.region.clock

    first_pass(solver) && store_energy_levels!(solver)
    update_models!(solver, BeforeFlow())

    solve!(U_eqn, -∇p)
    grad!(gradU) # read by the energy model
    # energy after the predictor so dp/dt = (p_corrected - prevP)/dt ≠ 0
    update_models!(solver, AfterMomentum())

    # Pressure correction setup (outside corrector loop)
    face_coefficient!(rhorDf, rD, U_eqn, boundaries.U, tflux)
    @. rhorDf.values *= rhof.values

    for i ∈ 1:inner_loops
        H!(Hv, U_eqn)
        interpolate!(Hvface)
        Hvf = Hvface.result

        if model.fluid isa Compressible
            flux!(pconv, Hvf)
            time_flux!(tflux, pconv; rhof)
            copyto!(mdotf.values, pconv.values) # one volume flux, then its two density factors
            @. pconv.values *= Psif.values
            @. mdotf.values *= rhof.values
            interpolate!(pface)
            @. mdotf.values -= mdotf.values*Psif.values*pf.values/rhof.values
        else
            flux!(mdotf, Hvf)
            time_flux!(tflux, mdotf; rhof)
            @. mdotf.values *= rhof.values
        end
        div!(div_Hv)

        solve!(p_eqn; reference=pref)

        # pressure-dependent fluxes from the unrelaxed pressure; they read its boundary values in pf
        model.fluid isa Compressible && (interpolate!(pface);
            add_pressure_convection_flux!(mdotf, pconv, p, pf, schemes.p.divergence, config))
        pressure_correction!(U, mdotf, Hv, rD, p_eqn, ∇p, config; final=i == inner_loops)

        # density floor 0.001 (not a user setting): a corrector can make ψp non-positive
        @. rho.values = max.(Psi.values * p.values, 0.001)
        @. rhof.values = max.(Psif.values * pf.values, 0.001)
    end
    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf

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
