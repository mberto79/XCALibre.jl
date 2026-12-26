export CSIMPLE, CSIMPLEC

"""
    CSIMPLE(; ncorrectors=0, pref=nothing)
    CSIMPLEC(; ncorrectors=0, pref=nothing)

Steady pressure-based coupling for `WeaklyCompressible` and `Compressible` fluids with a sensible
enthalpy equation, solved after the momentum predictor. `CSIMPLEC` uses the consistent coefficient
rDt = V/(a_P + Σ a_N) in place of rD = V/a_P: it does not shrink with the velocity relaxation, so the pressure
Laplacian keeps its weight against the compressibility term and steady transonic runs stay stable; the
converged solution is unchanged.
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
    CPISO(; ncorrectors=0, pref=nothing, inner_loops=2, flux_memory=nothing)

Transient pressure-based coupling for `WeaklyCompressible` and `Compressible` fluids with a
sensible enthalpy equation; `outer_loops` of `Runtime` repeats momentum, pressure and energy within
a time step. `flux_memory`: how much of
its old flux a face keeps, a [`FluxMemory`](@ref) (default: none for an LES model, full otherwise).
"""
@kwdef struct CPISO{P,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
    inner_loops::Int = 2
    flux_memory::Y = nothing
end

const SteadyCompressible = Union{CSIMPLE,CSIMPLEC}
const CompressibleFamily = Union{SteadyCompressible,CPISO}
const PressureBased = Union{WeaklyCompressible,Compressible}

built_on(::Type{<:CompressibleFamily}) = :flow
accepts(::Type{<:CompressibleFamily}, fluid) = fluid isa Union{WeaklyCompressible,Compressible}
writes(::Type{<:CompressibleFamily}) = (:rho, :rhof) # ρ from the equation of state
restart_flux(solver::Bound{<:CompressibleFamily}) = solver.mdotf
distributed_ready(::Type{<:CompressibleFamily}) = true
slots(::Type{<:CompressibleFamily}) = (BeforeFlow(), AfterMomentum(), AfterFlow())
default_algorithm(::PressureBased, ::Steady) = CSIMPLE()
default_algorithm(::PressureBased, ::Transient) = CPISO()

# shared by CSIMPLE and CPISO; `ddt`: a transient pressure equation's ρ = ρ⁰ + χ(p - p⁰), χ(p - p⁰) implicit
function compressible_setup(algorithm, state; ddt=nothing)
    (; model, config) = state
    (; solvers, schemes, boundaries) = config
    (; U, p, pf) = model.flow
    (; rho) = model.material
    mesh = model.domain

    bindings, ∇p, gradU = flow_bindings(state, (; U, p); pf)
    mdotf = model.flow.mdotf
    rhorDf = FaceScalarField(mesh)
    initialise!(rhorDf, 1.0)
    mueff = share!(state.region, :mueff, FaceScalarField(mesh)) # read by the energy model
    divHv = ScalarField(mesh)

    U_eqn = Equation(
        Time(rho, U) + Divergence(mdotf, U) - viscous_stress(state, mueff, U, cell_mueff(rho, model.material.nu, model.turbulence)) == 0;
        name=:U, region=state.region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U,
        bindings)

    pconv = params(model.flow) isa Compressible ? FaceScalarField(mesh) : nothing
    pterms = _compressible_pressure_terms(params(model.flow), rhorDf, pconv, p)
    p_eqn = Equation(
        (isnothing(ddt) ? pterms == -Source(divHv) :
            Time{Increment(config.time)}(ddt.chi, p) + pterms == -Source(divHv) - Source(ddt.drho_dt.result));
        name=:p, region=state.region, bcs=boundaries.p, schemes=schemes.p, solver=solvers.p,
        relaxation=Explicit(), correctors=algorithm.ncorrectors, grad=∇p, bindings,
        limit=solvers.p.limit, (isnothing(ddt) ? (;) : (; old=ddt.p0, rho_old=ddt.chi))...)

    nueff = FaceScalarField(mesh)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    Psif = FaceScalarField(mesh)
    flow_restart_data!(state.region, mdotf, ∇p, gradU)
    (; model, config, U, p, mdotf, rhorDf, mueff, nueff, divHv, pconv,
        ∇p, gradU, U_eqn, p_eqn, Hv, rD, Psif)
end

_compressible_pressure_terms(::WeaklyCompressible, rhorDf, pconv, p) = -Laplacian(rhorDf, p)
_compressible_pressure_terms(::Compressible, rhorDf, pconv, p) = -Laplacian(rhorDf, p) + Divergence(pconv, p)

# the compressibility ψ = ρ/p of the energy model's state, cells and faces
function compressibility!(solver)
    (; model, Psi, Psif, config) = solver
    thermo_Psi!(model, Psi)
    thermo_Psi!(model, Psif, solver.region.clock.time, config.boundaries)
end

function setup(algorithm::SteadyCompressible, state)
    (; model, config) = state
    base = compressible_setup(algorithm, state)
    mesh = model.domain
    (; U, p, mdotf, divHv, gradU, rD) = base
    (; boundaries) = base.config
    (; Uf, pf) = model.flow
    S = StrainRate(gradU, transpose(gradU), U)
    rDt = algorithm isa CSIMPLEC ? ScalarField(mesh) : rD # consistent coupling coefficient
    Psi = ScalarField(mesh)
    Uface = FaceView(U; region=state.region, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(base.Hv; region=state.region, bcs=boundaries.U)
    div_Hv = Div(mdotf; mesh, result=divHv)
    pface = FaceView(p; region=state.region, bcs=boundaries.p, buffer=pf)
    consistent = algorithm isa CSIMPLEC ? (ΔrDf=FaceView(Pointwise(-, rDt, rD); region=state.region), ∇ₙp=NormalGradient(pface)) : (;)
    (; base..., pf, S, rDt, Psi, Uface, Hvface, div_Hv, pface, consistent...)
end

# density and face mass flux from the state equation, then what the first iteration reads
function compressible_start!(solver)
    (; model, config, mdotf, ∇p, gradU, Psi, Psif, Uface) = solver
    (; rho, rhof) = model.material
    clock = solver.region.clock
    foreach(φ -> exchange!(model.domain, φ), (solver.U, solver.p, model.energy.he, model.energy.T)) # prime ghosts
    grad!(∇p)
    compressibility!(solver)
    @. rho.values = Psi.values * solver.p.values
    @. rhof.values = Psif.values * solver.pf.values
    flux!(mdotf, Uface, rhof)
    derived!(ModelPhysics.material(solver))
    prime_face_nut!(model, config.boundaries, clock.time)
    derived!(solver)
    grad!(gradU) # for the stress term of the first iteration
    nothing
end

start!(solver::Bound{<:SteadyCompressible}) = compressible_start!(solver)

function iterate!(solver::Bound{<:SteadyCompressible})
    (; model, config, U, p, U_eqn, p_eqn, ∇p, gradU, Hv, rD, rDt, rhorDf, mdotf, pconv, Psif, pf,
        Hvface, pface, div_Hv) = solver
    (; pref) = solver.params
    (; rhof) = model.material
    (; schemes, boundaries) = config

    update_models!(solver, BeforeFlow())
    solve!(U_eqn, -∇p)
    grad!(gradU) # read by the energy model
    update_models!(solver, AfterMomentum())
    compressibility!(solver)

    inverse_diagonal!(rD, U_eqn)
    consistent_diagonal!(solver.params, solver)
    interpolate!(U_eqn.mesh, rhorDf, rDt, Linear(), nothing, boundaries.U)
    @. rhorDf.values *= rhof.values

    H!(Hv, U_eqn)

    if params(model.flow) isa Compressible
        flux!(pconv, Hvface)
        copyto!(mdotf.values, pconv.values) # one volume flux, then its two density factors
        @. pconv.values *= Psif.values
        @. mdotf.values *= rhof.values
        interpolate!(pface)
        @. mdotf.values -= mdotf.values*Psif.values*pf.values/rhof.values
    else
        flux!(mdotf, Hvface)
        @. mdotf.values *= rhof.values
    end
    consistent_faces!(solver.params, solver)
    div!(div_Hv)
    consistent_cells!(solver.params, solver)

    solve!(p_eqn; reference=pref)

    # pressure-dependent fluxes from the unrelaxed pressure; they read its boundary values in pf
    params(model.flow) isa Compressible && (interpolate!(pface); add_flux!(mdotf, find_term(Divergence, p_eqn), pface))
    pressure_correction!(U, mdotf, Hv, rDt, p_eqn, ∇p, boundaries.U)
    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf

    last_pass(solver) || return nothing
    update_models!(solver, AfterFlow())
    update_density!(solver)
    update_effective_viscosity!(model, solver.nueff, solver.mueff)
end

# the consistent (SIMPLEC) coupling: coefficient, face part, then cell part after the face fluxes
# were built from H/a_P
consistent_diagonal!(::CSIMPLE, solver) = nothing
consistent_faces!(::CSIMPLE, solver) = nothing
consistent_cells!(::CSIMPLE, solver) = nothing
consistent_diagonal!(::CSIMPLEC, s) = consistent_inverse_diagonal!(s.rDt, s.rD, s.U_eqn)
function consistent_faces!(::CSIMPLEC, s)
    (; model, mdotf, pface, ΔrDf, ∇ₙp) = s
    params(model.flow) isa Compressible || interpolate!(pface) # the compressible flux already did
    consistent_flux!(mdotf, model.material.rhof, ΔrDf, ∇ₙp)
end
consistent_cells!(::CSIMPLEC, s) = consistent_H!(s.Hv, s.rDt, s.rD, s.∇p)

function update_density!(solver::Bound{<:SteadyCompressible})
    (; model, Psi, Psif, p, pf) = solver
    (; rho, rhof) = model.material
    if params(model.flow) isa WeaklyCompressible
        rhorelax = solver.config.solvers.p.relax
        @. rho.values = rho.values * (1-rhorelax) + Psi.values * p.values * rhorelax
        @. rhof.values = rhof.values * (1-rhorelax) + Psif.values * pf.values * rhorelax
    else
        @. rho.values = Psi.values * p.values
        @. rhof.values = Psif.values * pf.values
    end
end

# the face dynamic viscosity from the current density and kinematic viscosity
dynamic_viscosity!(model, nueff, mueff) = (@. mueff.values = model.material.rhof.values*nueff.values; nothing)
function update_effective_viscosity!(model, nueff, mueff)
    update_nueff!(nueff, model.material.nuf, model.turbulence)
    dynamic_viscosity!(model, nueff, mueff)
end
