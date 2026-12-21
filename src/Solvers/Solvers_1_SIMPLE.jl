export SIMPLE, SIMPLEC

"""
    SIMPLE(; ncorrectors=0, pref=nothing)
    SIMPLEC(; ncorrectors=0, pref=nothing)

Steady pressure–velocity coupling for incompressible flow: momentum predictor, pressure equation
from the predicted flux H/a_P, flux and velocity corrections. `ncorrectors`: non-orthogonal
correction passes of the pressure equation; `pref`: pressure reference value for cases with no
fixed-pressure boundary.

SIMPLEC (consistent coupling) uses rDt = V/(a_P + Σ a_N), the inverse row sum of the under-relaxed
momentum matrix, in place of rD = V/a_P in the pressure equation and the corrections, with the
terms (rDt - rD)∇p added to the predicted velocity and face fluxes. rDt does not shrink with the
velocity relaxation factor, so pressure needs little or no under-relaxation; the converged
solution is unchanged. Rows with Σ_N a_N + a_P ≤ 10⁻³ a_P keep rD.
"""
@kwdef struct SIMPLE{P} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
end

@kwdef struct SIMPLEC{P} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
end

const SIMPLEFamily = Union{SIMPLE,SIMPLEC}

built_on(::Type{<:SIMPLEFamily}) = :flow
accepts(::Type{<:SIMPLEFamily}, fluid) = fluid isa Incompressible
slots(::Type{<:SIMPLEFamily}) = (BeforeFlow(), AfterFlow())
default_algorithm(::Incompressible, ::Steady) = SIMPLE()
distributed_ready(::Type{<:SIMPLEFamily}) = true
restart_flux(solver::Bound{<:SIMPLEFamily}) = solver.mdotf

# fields, equations and the turbulence model shared by SIMPLE and PISO
function incompressible_setup(algorithm, state)
    (; model, config) = state
    petsc_options = get(state, :petsc_options, nothing)
    (; solvers, schemes, runtime, boundaries) = config
    (; U, p, pf) = model.flow
    mesh = model.domain

    bindings, ∇p, gradU = flow_bindings(state, (; U, p); pf)
    mdotf = model.flow.mdotf
    rDf = FaceScalarField(mesh)
    initialise!(rDf, 1.0)
    nueff = FaceScalarField(mesh)
    divHv = ScalarField(mesh)

    U_terms = Time(U) + Divergence(mdotf, U) -
        viscous_stress(state, nueff, U, cell_nueff(model.material.nu, model.turbulence))
    U_eqn = Equation(U_terms == 0;
        name=:U, region=state.region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, runtime,
        bindings, petsc_options)
    p_eqn = Equation(
        -Laplacian(rDf, p) == -Source(divHv);
        name=:p, region=state.region, bcs=boundaries.p, schemes=schemes.p, solver=solvers.p, runtime,
        relaxation=Explicit(), correctors=algorithm.ncorrectors, grad=∇p, petsc_options)

    flow_restart_data!(state.region, mdotf, ∇p, gradU)
    (; model, config, U, p, mdotf, nueff, rDf, divHv,
        ∇p, gradU, U_eqn, p_eqn)
end

# what the first iteration reads
function incompressible_start!(solver, Uface)
    (; model, config, U, p, mdotf, ∇p, gradU) = solver
    mesh = model.domain
    exchange!(mesh, U); exchange!(mesh, p) # prime ghosts
    flux!(mdotf, Uface)
    grad!(∇p)
    grad!(gradU) # for the stress term of the first iteration
    prime_face_nut!(model, config.boundaries, solver.region.clock.time, config)
    derived!(solver)
    nothing
end

function setup(algorithm::SIMPLEFamily, state)
    (; model, config) = state
    check_steady_runtime(model, config.runtime)
    base = incompressible_setup(algorithm, state)
    mesh = model.domain
    (; U, p, mdotf, divHv, gradU) = base
    (; boundaries) = base.config
    (; Uf, pf) = model.flow
    S = StrainRate(gradU, transpose(gradU), U)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    rDt = algorithm isa SIMPLEC ? ScalarField(mesh) : rD # consistent coupling coefficient
    Uface = FaceView(U; region=state.region, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(Hv; region=state.region, bcs=boundaries.U)
    pface = FaceView(p; region=state.region, bcs=boundaries.p, buffer=pf)
    div_Hv = Div(mdotf; mesh, result=divHv)
    consistent = algorithm isa SIMPLEC ? (ΔrDf=FaceView(Pointwise(-, rDt, rD); region=state.region), ∇ₙp=NormalGradient(pface)) : (;)
    (; base..., S, Hv, rD, rDt, Uface, Hvface, pface, div_Hv, consistent...)
end

start!(solver::Bound{<:SIMPLEFamily}) = incompressible_start!(solver, solver.Uface)

function iterate!(solver::Bound{<:SIMPLEFamily})
    (; config, U, p_eqn, U_eqn, ∇p, gradU, Hv, rDt, div_Hv, mdotf) = solver
    (; pref) = solver.params

    update_models!(solver, BeforeFlow())
    solve!(U_eqn, -∇p)

    predicted_flux!(solver)
    div!(div_Hv)

    solve!(p_eqn; reference=pref)
    pressure_correction!(U, mdotf, Hv, rDt, p_eqn, ∇p, config.boundaries.U)
    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf

    if last_pass(solver)
        update_models!(solver, AfterFlow())
        update_nueff!(solver.nueff, solver.model.material.nu, solver.model.turbulence)
    end
end

function predicted_flux!(solver::Bound{<:SIMPLE})
    (; U_eqn, Hv, rD, rDf, mdotf, Hvface, config) = solver
    H!(Hv, rD, U_eqn)
    interpolate!(U_eqn.mesh, rDf, rD, Linear(), nothing, config.boundaries.U)
    flux!(mdotf, Hvface)
end

function predicted_flux!(solver::Bound{<:SIMPLEC})
    (; U_eqn, Hv, rD, rDt, rDf, mdotf, Hvface, pface, ∇p, ΔrDf, ∇ₙp, config) = solver
    H!(Hv, rD, U_eqn)
    consistent_inverse_diagonal!(rDt, rD, U_eqn)
    interpolate!(U_eqn.mesh, rDf, rDt, Linear(), nothing, config.boundaries.U)
    flux!(mdotf, Hvface)
    # face and cell parts, after the fluxes were built from H/a_P
    interpolate!(pface)
    consistent_flux!(mdotf, nothing, ΔrDf, ∇ₙp)
    consistent_H!(Hv, rDt, rD, ∇p)
end

# the turbulence model, after the velocity correction

# NEW SECTION: face flux corrections

# the face flux of the pressure Laplacian after its solve: interior faces with the non-orthogonal correction,
# connections and boundary laws; the compressible solvers add the pressure-convection flux themselves
correct_mass_flux!(mdotf, p_eqn::Equation, Ubcs) = add_flux!(mdotf, find_term(Laplacian, p_eqn), p_eqn; fixed=Ubcs)
