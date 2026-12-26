export CSIMPLE, CSIMPLEC

"""
    CSIMPLE(; ncorrectors=0, pref=nothing, p_limits=nothing)
    CSIMPLEC(; ncorrectors=0, pref=nothing, p_limits=nothing)

Steady pressure-based coupling for `WeaklyCompressible` and `Compressible` fluids with an energy equation, solved after
the pressure with the mass flux that satisfies continuity. `CSIMPLEC` uses the consistent coefficient
rDt = V/(a_P + Σ a_N) in place of rD = V/a_P: it does not shrink with the velocity relaxation, so the pressure
Laplacian keeps its weight against the compressibility term and steady transonic runs stay stable; the
converged solution is unchanged. `p_limits = (min, max)` keeps the pressure of every pass within them.
"""
@kwdef struct CSIMPLE{P,L} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
    p_limits::L = nothing
end

@kwdef struct CSIMPLEC{P,L} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
    p_limits::L = nothing
end

"""
    CPISO(; ncorrectors=0, pref=nothing, inner_loops=2, flux_memory=nothing, p_limits=nothing)

Transient pressure-based coupling for `WeaklyCompressible` and `Compressible` fluids with a
sensible enthalpy equation; `outer_loops` of `Transient` repeats momentum, pressure and energy within
a time step. `flux_memory`: how much of
its old flux a face keeps, a [`FluxMemory`](@ref) (default: none for an LES model, full otherwise); `p_limits`: as in
[`CSIMPLE`](@ref).
"""
@kwdef struct CPISO{P,Y<:Union{Nothing,FluxMemory},L} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
    inner_loops::Int = 2
    flux_memory::Y = nothing
    p_limits::L = nothing
end

const SteadyCompressible = Union{CSIMPLE,CSIMPLEC}
const CompressibleFamily = Union{SteadyCompressible,CPISO}
const PressureBased = Union{WeaklyCompressible,Compressible}

built_on(::Type{<:CompressibleFamily}) = :flow
accepts(::Type{<:CompressibleFamily}, fluid) = fluid isa PressureBased
writes(::Type{<:CompressibleFamily}) = (:rho, :rhof) # ρ from the equation of state
restart_flux(solver::Bound{<:CompressibleFamily}) = solver.mdotf
default_algorithm(::PressureBased, ::Steady) = CSIMPLE()
default_algorithm(::PressureBased, ::Transient) = CPISO()
supports(::Type{<:SteadyCompressible}, ::Euler) = false

# shared by CSIMPLE and CPISO; `density`: ρ = ρ⁰ + χ(p - p⁰) of a transient pressure equation, χ(p - p⁰) implicit
function compressible_setup(state; ncorrectors, p_limits, memory=NoFluxMemory(), consistent=false, density=nothing)
    (; model, config, region) = state
    (; solvers, schemes, boundaries) = config
    (; U, p, Uf, pf, mdotf) = model.flow
    (; rho, rhof, nu) = model.material
    mesh = model.domain

    bindings, ∇p, gradU = flow_bindings(state, (; U, p); pf)
    mueff = share!(region, :mueff, FaceScalarField(mesh)) # read by the energy model
    U_eqn = Equation(
        Time(rho, U) + Divergence(mdotf, U) - viscous_stress(state, mueff, U, cell_mueff(rho, nu, model.turbulence)) == 0;
        name=:U, region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, bindings)
    pface = FaceView(p; region, bcs=boundaries.p, buffer=pf)
    m = Elimination(U_eqn; region, memory, rhof, consistent=consistent ? (pface, ∇p) : nothing)

    rhorf = FaceScalarField(mesh) # ρ_f r_f
    initialise!(rhorf, 1.0)
    p_flux = params(model.flow) isa Compressible ? FaceScalarField(mesh) : nothing
    div_ṁ = Div(mdotf; mesh)
    terms = convected(-Laplacian(rhorf, p), p_flux, p)
    p_eqn = Equation((isnothing(density) ? terms == -Source(div_ṁ.result) :
            Time{Increment(region.scheme)}(density.chi, p) + terms == -Source(div_ṁ.result) - Source(density.drho_dt.result));
        name=:p, region, bcs=boundaries.p, schemes=schemes.p, solver=solvers.p,
        relaxation=FieldRelaxation(), correctors=ncorrectors, grad=∇p, bindings,
        (isnothing(density) ? (; bounds=p_limits) :
            (; bounds=_positive_pressure(p_limits, density.p0), old=density.p0, rho_old=density.chi))...)

    flow_restart_data!(region, mdotf, ∇p, gradU)
    Uface = FaceView(U; region, bcs=boundaries.U, buffer=Uf)
    (; model, config, U, p, pf, mdotf, mueff, nueff=FaceScalarField(mesh), m, rhorf, p_flux, div_ṁ,
        ∇p, gradU, U_eqn, p_eqn, Uface, pface, Psi=ScalarField(mesh), Psif=FaceScalarField(mesh))
end
convected(terms, F, φ) = terms + Divergence(F, φ)
convected(terms, ::Nothing, φ) = terms

function setup(algorithm::SteadyCompressible, state)
    parts = compressible_setup(state; algorithm.ncorrectors, algorithm.p_limits, consistent=algorithm isa CSIMPLEC)
    restart_data!(state.region, :compressibility, parts.Psif) # the end of a pass makes it for the next
    (; parts..., chif=parts.Psif)
end

# NEW SECTION: density and face fluxes

# ψ = ρ/p of the energy model's state, in cells and faces
function compressibility!(solver)
    (; model, Psi, Psif, config) = solver
    thermo_Psi!(model, Psi)
    thermo_Psi!(model, Psif, solver.region.clock.time, config.boundaries)
end
# ρ = ψp of the state equation
function state_density!(solver)
    compressibility!(solver)
    @. solver.model.material.rho = solver.Psi*solver.p
    face_density!(solver)
end
# ρ_f = ψ_f p_f, with p_f of the current p
function face_density!(solver)
    interpolate!(solver.pface)
    @. solver.model.material.rhof = solver.Psif*solver.pf
end

function predicted_flux!(solver::Bound{<:CompressibleFamily})
    (; model, mdotf, m, p_flux, chif, pf) = solver
    (; rhof) = model.material
    flux!(mdotf, m)
    linearised_flux!(p_flux, mdotf, rhof, chif, pf)
    add_consistent!(mdotf, m, rhof)
end
# the mass flux of the volume flux F: all of it explicit, or with ρ_f + χ_f(p_f' - p_f), whose part χ_f ϕ p_f' is the
# convection of the pressure equation
linearised_flux!(::Nothing, F, ρf, χf, pf) = @. F = F*ρf
function linearised_flux!(p_flux, F, ρf, χf, pf)
    @. p_flux = F*χf
    @. F = F*(ρf - χf*pf)
end

# NEW SECTION: start and pass

function start!(solver::Bound{<:CompressibleFamily})
    (; model, config, mdotf, ∇p, Uface) = solver
    grad!(∇p)
    state_density!(solver)
    flux!(mdotf, Uface, model.material.rhof)
    derived!(ModelPhysics.material(solver))
    prime_face_nut!(model, config.boundaries, solver.region.clock.time)
    derived!(solver)
    foreach(ModelPhysics.diffusivity!, solver.models)
    corrected_gradients!(solver) # for the stress term of the first iteration
end

function derived!(solver::Bound{<:SteadyCompressible})
    state_density!(solver)
    update_effective_viscosity!(solver.model, solver.nueff, solver.mueff)
end

function iterate!(solver::Bound{<:SteadyCompressible})
    (; model, U_eqn, ∇p, m, rhorf, pface) = solver
    solve!(U_eqn, -∇p)
    eliminate!(m)
    @. rhorf = m.rf*model.material.rhof
    interpolate!(pface)
    correct_pressure!(solver)
    corrected_gradients!(solver)
end
