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
restart_flux(solver::Bound{<:PISO}) = solver.phif

@maths function iterate!((; U, p, phif, nu, nut, inner_loops, self)::PISO)
    U_eqn = Time(U) + Divergence(phif, U) - ViscousStress(nu + nut, U) == 0
    b = weight(self)
    solve!(U_eqn; force=-grad(p; beside=b))
    for i ∈ 1:inner_loops
        correct_pressure!(self, U_eqn, b, p; memory=face_memory(self), final=last_pass(self) && i == inner_loops)
    end
end
