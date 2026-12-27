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
default_algorithm(::Incompressible, ::Steady) = SIMPLE()
supports(::Type{<:SIMPLEFamily}, ::Euler) = false
restart_flux(solver::Bound{<:SIMPLEFamily}) = solver.flux

setup(algorithm::SIMPLEFamily, state) =
    incompressible_setup(state; algorithm.ncorrectors, consistent=algorithm isa SIMPLEC)

function iterate!(solver::Bound{<:SIMPLEFamily})
    (; U_eqn, ∇p, m) = solver
    drive!(solver)
    solve!(U_eqn, -∇p)
    eliminate!(m)
    correct_pressure!(solver)
    corrected_gradients!(solver)
end
