export PISO

"""
    PISO(; ncorrectors=0, pref=nothing, inner_loops=2, flux_memory=nothing)

Transient pressure–velocity coupling for incompressible flow: one momentum predictor per step and
`inner_loops` pressure correctors. `ncorrectors`: non-orthogonal correction passes of the pressure
equation; `pref`: pressure reference value for cases with no fixed-pressure boundary; `flux_memory`: how much of
its old flux a face keeps, a [`FluxMemory`](@ref) (default: none for an LES model, full otherwise).
"""
@kwdef struct PISO{P,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
    inner_loops::Int = 2
    flux_memory::Y = nothing
end

built_on(::Type{<:PISO}) = :flow
accepts(::Type{<:PISO}, fluid) = fluid isa Incompressible
slots(::Type{<:PISO}) = (BeforeFlow(), AfterFlow())
default_algorithm(::Incompressible, ::Transient) = PISO()
supports(::Type{<:PISO}, ::PredictedScheme) = true
restart_flux(solver::Bound{<:PISO}) = solver.mdotf

function setup(algorithm::PISO, state)
    (; model, config) = state
    base = incompressible_setup(state; algorithm.ncorrectors)
    mesh = model.domain
    (; U, p, ∇p, mdotf, nueff, divHv, gradU, U_eqn) = base
    config = base.config
    (; boundaries) = config
    (; region) = state
    S = StrainRate(gradU, transpose(gradU), U)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    Uface = FaceView(U; region, bcs=boundaries.U, buffer=model.flow.Uf)
    Hvface = FaceView(Hv; region, bcs=boundaries.U, buffer=face_work(region, Hv))
    div_Hv = Div(mdotf; mesh, result=divHv)
    (; base..., S, Hv, rD, Uface, Hvface, div_Hv)
end

constraints(solver::Bound{<:Union{PISO,Coupled}}) = (solver.p,)
predicted(solver::Bound{<:Union{PISO,Coupled}}) = (solver.mdotf => (-Inf, Inf), solver.nueff => (0, Inf), solver.gradU.result => nothing)
derived!(solver::Bound{<:Union{SIMPLEFamily,Coupled,PISO}}) = update_nueff!(solver.nueff, solver.model.material.nu, solver.model.turbulence)

start!(solver::Bound{<:Union{PISO,Coupled}}) = incompressible_start!(solver, solver.Uface)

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
        pressure_correction!(U, mdotf, Hv, rD, p_eqn, ∇p, boundaries.U; final=i == inner_loops)
    end
    corrected_gradients!(solver)

    if last_pass(solver)
        update_models!(solver, AfterFlow())
        update_nueff!(solver.nueff, model.material.nu, model.turbulence)
    end
end
