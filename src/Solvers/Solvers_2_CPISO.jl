export CPISO

function setup(algorithm::CPISO, state)
    (; model, config) = state
    mesh = model.domain
    config.time isa SteadyState && throw(ArgumentError("CPISO is transient: give `time=Transient()`, or CSIMPLE for a steady run"))
    Psi = ScalarField(mesh)
    ddt = (chi=ScalarField(mesh), chif=FaceScalarField(mesh), p0=ScalarField(mesh),
        drho_dt=rate(model.material.rho; region=state.region, result=ScalarField(mesh)))
    base = compressible_setup(algorithm, state; ddt)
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
    (; base..., pf, S, Psi, Uface, Hvface, div_Hv, pface, rDf, ddt...)
end

predicted(solver::Bound{<:CPISO}) = (solver.mdotf => (-Inf, Inf), solver.mueff => (0, Inf), solver.nueff => (0, Inf),
    solver.gradU.result => nothing)
# the properties of the state (ρ, ρU, ρhe): ψ, the pressure of the state equation, the face density and the viscosities
function derived!(solver::Bound{<:CPISO})
    compressibility!(solver)
    @. solver.p.values = solver.model.material.rho.values/solver.Psi.values
    face_density!(solver)
    update_effective_viscosity!(solver.model, solver.nueff, solver.mueff)
end

# floor 0.001 (not a user setting): a corrector can make ψp non-positive
_density(ρ) = max(ρ, oftype(ρ, 0.001))
# ρ_f = ψ_f p_f, with p_f of the current p
function face_density!(solver)
    interpolate!(solver.pface)
    @. solver.model.material.rhof.values = _density(solver.Psif.values*solver.pf.values)
end

supports(::Type{<:CPISO}, ::Union{CrankNicolson,GeneralizedAlpha,BDF2}) = true

start!(solver::Bound{<:CPISO}) = compressible_start!(solver)

function iterate!(solver::Bound{<:CPISO})
    (; model, config, U, p, U_eqn, p_eqn, ∇p, gradU, Hv, rD, rhorDf, mdotf, pconv, Psi, Psif, pf,
        Hvface, pface, div_Hv, rDf) = solver
    (; pref, inner_loops) = solver.params
    (; rho, rhof) = model.material
    (; schemes, boundaries) = config

    update_models!(solver, BeforeFlow())

    # ρ of the momentum time term from continuity with the step's first flux, dρ/dt = -∇·ṁ (OpenFOAM's rhoEqn)
    first_pass(solver) && (div!(div_Hv); integrate!(solver.drho_dt, Base.broadcasted(-, div_Hv.result.values)))
    solve!(U_eqn, -∇p)
    # the pass linearises ρ about the state equation's ρ⁰ = ψp⁰ with the energy model's χ = ∂ρ/∂p, in cells and faces
    (; chi, chif, p0, drho_dt) = solver
    compressibility!(solver)
    chi.values .= pressure_compressibility.(Ref(model.energy.params), Psi.values, model.material.gamma.values)
    chif.values .= pressure_compressibility.(Ref(model.energy.params), Psif.values, model.material.gamma.values)
    copyto!(p0.values, p.values)
    @. rho.values = _density(Psi.values*p0.values)
    face_density!(solver)
    ddt!(drho_dt)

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
            copyto!(mdotf.values, pconv.values) # one volume flux ϕ, then its two density factors
            @. pconv.values *= chif.values
            @. mdotf.values *= rhof.values - chif.values*pf.values # χ_f p_f ϕ is implicit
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
        @. rho.values = _density(Psi.values*p0.values + chi.values*(p.values - p0.values)) # continuity's
        face_density!(solver)
    end
    ddt!(drho_dt) # of continuity's density: the rate a midpoint scheme keeps
    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf
    # energy after pressure, with continuity's density and mass flux
    update_models!(solver, AfterMomentum())

    last_pass(solver) || return nothing
    update_models!(solver, AfterFlow())
    update_effective_viscosity!(model, solver.nueff, solver.mueff)
end

# molecular, effective and dynamic viscosities from the current fields
