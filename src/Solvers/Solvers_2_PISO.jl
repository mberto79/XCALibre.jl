export piso!, PISO

"""
    piso!(model, config; output=VTK(), pref=nothing, ncorrectors=0, inner_loops=2, progress=true,
        transpose_stress=true)

Runs the transient incompressible case `model` with the PISO algorithm, as `run!(model, config)`
does. Returns a `NamedTuple` with the residuals `Ux`, `Uy`, `Uz` and `p` of each time step.
"""
piso!(model, config; ncorrectors=0, pref=nothing, inner_loops=2, kwargs...) =
    run!(model, config; algorithm=PISO(; ncorrectors, pref, inner_loops), kwargs...)

"""
    PISO(; ncorrectors=0, pref=nothing, inner_loops=2)

Transient pressure–velocity coupling for incompressible flow: one momentum predictor per step and
`inner_loops` pressure correctors. `ncorrectors`: non-orthogonal correction passes of the pressure
equation; `pref`: pressure reference value for cases with no fixed-pressure boundary.
"""
@kwdef struct PISO{P} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
    inner_loops::Int = 2
end

built_on(::Type{<:PISO}) = :flow
slots(::Type{<:PISO}) = (BeforeFlow(), AfterFlow())
default_algorithm(::Incompressible, ::Transient) = PISO()
supports(::Type{<:PISO}, ::Union{CrankNicolson,BDF2}) = true
distributed_ready(::Type{<:PISO}) = true
step_dt(solver::Bound{<:PISO}) = landed_step(solver.dt_control, solver.region.clock)
update_models!(solver::Bound{<:PISO}, ::AfterFlow) = _update_turbulence!(solver)

function setup(algorithm::PISO, state)
    (; model, config) = state
    base = incompressible_setup(algorithm, state)
    mesh = model.domain
    (; U, p, ∇p, mdotf, nueff, divHv, gradU, U_eqn, turbulenceModel) = base
    config = base.config
    (; boundaries) = config
    (; region) = state
    S = StrainRate(gradU, transpose(gradU), U)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    Uface = FaceView(U; region, bcs=boundaries.U, buffer=model.momentum.Uf)
    Hvface = FaceView(Hv; region, bcs=boundaries.U)
    div_Hv = Div(mdotf; mesh, result=divHv)
    clock = region.clock
    predict!(region, mdotf, nueff, gradU.result, explicit_fields(turbulenceModel, model)...;
        initial=explicit_terms(turbulenceModel, model, S, nueff, model.fluid.nu, clock.time, config))
    dt_control = TimeStepControl((ConvectiveCo(),), model, config; dt=clock.dt)
    (; base..., S, Hv, rD, Uface, Hvface, div_Hv, dt_control)
end

start!(solver::Bound{<:PISO}) = incompressible_start!(solver, solver.Uface)

function iterate!(solver::Bound{<:PISO})
    (; config, model, U, p_eqn, U_eqn, ∇p, gradU, Hv, rD, rDf, div_Hv, mdotf, Hvface) = solver
    (; pref, inner_loops) = solver.params
    clock = solver.region.clock
    (; boundaries) = config

    update_models!(solver, BeforeFlow())

    solve!(U_eqn, -∇p)

    face_coefficient!(rDf, rD, U_eqn, boundaries.U)

    for i ∈ 1:inner_loops
        H!(Hv, U_eqn)
        flux!(mdotf, Hvface)
        ddt_correction!(mdotf, rD, rDf, U_eqn)
        div!(div_Hv)

        solve!(p_eqn; reference=pref)
        pressure_correction!(U, mdotf, Hv, rD, p_eqn, ∇p, config; final=i == inner_loops)
    end
    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf

    if last_pass(solver)
        update_models!(solver, AfterFlow())
        update_nueff!(solver.nueff, model.fluid.nu, model.turbulence)
        update_time_step!(solver.dt_control, model, config, clock.step + 1) # dt of the next step
    end
end
