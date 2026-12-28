export CSIMPLE, CSIMPLEC, CPISO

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
restart_flux(solver::Bound{<:CompressibleFamily}) = solver.flux
default_algorithm(::PressureBased, ::Steady) = CSIMPLE()
default_algorithm(::PressureBased, ::Transient) = CPISO()
supports(::Type{<:SteadyCompressible}, ::Euler) = false

