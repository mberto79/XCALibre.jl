export CPISO

# a corrector keeps the absolute pressure above a tenth of the one it linearises about, so ρ = ψp⁰ + χ(p - p⁰) stays
# positive, and within the limits of the user
_positive_pressure(::Nothing, p0) = _positive_pressure((false, typemax(eltype(p0.values))), p0)
_positive_pressure((lo, hi), p0) = (@field(max(lo, p0/10)), hi)

function setup(algorithm::CPISO, state)
    (; model, config, region) = state
    mesh = model.domain
    density = (chi=ScalarField(mesh), p0=ScalarField(mesh), p0f=FaceScalarField(mesh), drho_dt=rate(model.material.rho; region, result=ScalarField(mesh)))
    parts = compressible_setup(state; algorithm.ncorrectors, algorithm.p_limits, memory=face_memory(algorithm, model), density)
    (; parts..., chif=FaceScalarField(mesh), density...)
end

derived!(solver::Bound{<:CPISO}) = update_effective_viscosity!(solver.model, solver.nueff, solver.mueff)

# after a midpoint advance of ρ, ρU, ρhe: ψ, the pressure of the state equation, the face density and the viscosities
function advanced!(solver::Bound{<:CPISO})
    compressibility!(solver.ψ)
    @. solver.p = solver.model.material.rho/solver.Psi
    face_density!(solver)
    grad!(solver.∇p)
    derived!(solver)
end

supports(::Type{<:CPISO}, ::PredictedScheme) = true
supports(::Type{<:CPISO}, ::SteadyState) = false

function iterate!(solver::Bound{<:CPISO})
    (; model, p, U_eqn, ∇p, m, rhorf, Psi, Psif, pf, chi, chif, p0, p0f, drho_dt) = solver
    (; inner_loops) = solver.params
    (; rho, rhof) = model.material

    first_pass(solver) && continuity_density!(solver)
    drive!(solver)
    solve!(U_eqn, -∇p)
    linearise_density!(solver)
    weigh!(solver.buoyancy)
    ddt!(drho_dt)

    eliminate!(m)
    @. rhorf = m.rf*rhof
    for i ∈ 1:inner_loops
        correct_pressure!(solver; final=last_pass(solver) && i == inner_loops, first=i == 1)
        # continuity's, at the corrected p
        @. rho = Psi*p0 + chi*(p - p0)
        @. rhof = Psif*p0f + chif*(pf - p0f)
        weigh!(solver.buoyancy)
    end
    ddt!(drho_dt) # of continuity's density: the rate a midpoint scheme keeps
    corrected_gradients!(solver)
end

# ρ of the momentum time term from continuity with the step's first flux, dρ/dt = -∇⋅ṁ
function continuity_density!(solver)
    (; div_flux, drho_dt) = solver
    div!(div_flux)
    integrate!(drho_dt, @field -div_flux)
end

# the pass linearises ρ about the state equation's ρ⁰ = ψp⁰ with the energy model's χ = ∂ρ/∂p, in cells and faces
function linearise_density!(solver)
    (; model, p, pf, p0, p0f, Psi, Psif, chi, chif) = solver
    (; gamma, gammaf) = model.material
    energy = Ref(model.energy.params)
    state_density!(solver)
    @. chi = pressure_compressibility(energy, Psi, gamma)
    @. chif = pressure_compressibility(energy, Psif, gammaf)
    @. p0 = p
    @. p0f = pf
end
