export CPISO

function setup(algorithm::CPISO, state)
    (; model, config) = state
    Psi = ScalarField(model.domain)
    base = compressible_setup(algorithm, state; psi=Psi)
    restart_data!(state.region, :Psi, Psi) # the old level of the pressure Time term reads it at the step start
    mesh = model.domain
    (; U, p, ∇p, mdotf, mueff, nueff, divHv, gradU, U_eqn, p_eqn) = base
    config = base.config
    (; boundaries) = config
    (; Uf, pf) = model.flow
    S = StrainRate(gradU, transpose(gradU), U)
    Uface = FaceView(U; region=state.region, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(base.Hv; region=state.region, bcs=boundaries.U)
    div_Hv = Div(mdotf; mesh, result=divHv)
    pface = FaceView(p; region=state.region, bcs=boundaries.p, buffer=pf)
    rDf = FaceScalarField(mesh)
    (; base..., pf, S, Psi, Uface, Hvface, div_Hv, pface, rDf)
end

predicted(solver::Bound{<:CPISO}) = (solver.mdotf => (-Inf, Inf), solver.mueff => (0, Inf), solver.nueff => (0, Inf),
    solver.gradU.result => nothing)
# the properties of the state: ψ from T, the viscosities (ρ is a state: continuity carries it)
function derived!(solver::Bound{<:CPISO})
    compressibility!(solver)
    update_effective_viscosity!(solver.model, solver.nueff, solver.mueff)
end

# density floor 0.001 (not a user setting): a corrector can make ψp non-positive
function density!(solver)
    (; model, Psi, Psif, p, pf) = solver
    @. model.material.rho.values = max.(Psi.values * p.values, 0.001)
    @. model.material.rhof.values = max.(Psif.values * pf.values, 0.001)
end

supports(::Type{<:CPISO}, ::Union{CrankNicolson,GeneralizedAlpha,BDF2}) = true

start!(solver::Bound{<:CPISO}) = compressible_start!(solver)

function iterate!(solver::Bound{<:CPISO})
    (; model, config, U, p, U_eqn, p_eqn, ∇p, gradU, Hv, rD, rhorDf, mdotf, pconv, Psi, Psif, pf,
        Hvface, pface, div_Hv, rDf) = solver
    (; pref, inner_loops) = solver.params
    (; rho, rhof) = model.material
    (; schemes, boundaries) = config
    clock = solver.region.clock

    update_models!(solver, BeforeFlow())

    solve!(U_eqn, -∇p)
    grad!(gradU) # read by the energy model
    # energy after the predictor: d(ρK)/dt reads the predicted U
    update_models!(solver, AfterMomentum())
    compressibility!(solver)

    # Pressure correction setup (outside corrector loop)
    face_coefficient!(rDf, rD, U_eqn, boundaries.U)
    @. rhorDf.values = rDf.values*rhof.values

    for i ∈ 1:inner_loops
        H!(Hv, U_eqn)
        interpolate!(Hvface)
        Hvf = Hvface.result

        if params(model.flow) isa Compressible
            flux!(Hvface.mesh, pconv, Hvf)
            ddt_correction!(pconv, rD, rDf, U_eqn)
            copyto!(mdotf.values, pconv.values) # one volume flux, then its two density factors
            @. pconv.values *= Psif.values
            @. mdotf.values *= rhof.values
            interpolate!(pface)
            @. mdotf.values -= mdotf.values*Psif.values*pf.values/rhof.values
        else
            flux!(Hvface.mesh, mdotf, Hvf)
            ddt_correction!(mdotf, rD, rDf, U_eqn)
            @. mdotf.values *= rhof.values
        end
        div!(div_Hv)

        solve!(p_eqn; reference=pref)

        # pressure-dependent fluxes from the unrelaxed pressure; they read its boundary values in pf
        params(model.flow) isa Compressible && (interpolate!(pface);
            add_pressure_convection_flux!(p_eqn.mesh, mdotf, pconv, p, pf, schemes.p.divergence))
        pressure_correction!(U, mdotf, Hv, rD, p_eqn, ∇p, config; final=i == inner_loops)
        density!(solver)
    end
    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf

    last_pass(solver) || return nothing
    update_models!(solver, AfterFlow())
    update_effective_viscosity!(model, solver.nueff, solver.mueff)
end

# molecular, effective and dynamic viscosities from the current fields
function update_effective_viscosity!(model, nueff, mueff)
    update_nueff!(nueff, model.material.nuf, model.turbulence)
    dynamic_viscosity!(model, nueff, mueff)
end
