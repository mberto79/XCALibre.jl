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
default_algorithm(::Incompressible, ::Transient) = PISO()
supports(::Type{<:PISO}, ::PredictedScheme) = true
supports(::Type{<:PISO}, ::SteadyState) = false
restart_flux(solver::Bound{<:PISO}) = solver.flux

setup(algorithm::PISO, state) = incompressible_setup(state; algorithm.ncorrectors, memory=face_memory(algorithm, state.model))

function iterate!(solver::Bound{<:PISO})
    (; U_eqn, ∇p, m) = solver
    (; inner_loops) = solver.params
    drive!(solver)
    solve!(U_eqn, -∇p)
    eliminate!(m)
    for i ∈ 1:inner_loops
        correct_pressure!(solver; final=last_pass(solver) && i == inner_loops, first=i == 1)
    end
    corrected_gradients!(solver)
end
