export AbstractIntegrator, FEuler, RK2, SSPRK3, RK3, RK4, RK5, stages

# NEW SECTION: explicit integrators

"""
    AbstractIntegrator

An explicit time integration of `∂(ρφ)/∂t V + R(φ) = 0`, given to an `Equation` (`integrator=`) and run by
`advance!`. A new one is a subtype with `stages(integrator)`, the tuple of its stages, each a `ConvexStage` or
a `ScaledStage`.
"""
abstract type AbstractIntegrator end
contract(::Type{<:AbstractIntegrator}) = (required=(stages,), optional=())

"""
    FEuler()

Forward Euler: first order, one stage.
"""
struct FEuler <: AbstractIntegrator end

"""
    RK2()

Heun's method, the strong-stability-preserving scheme of two stages: second order.
"""
struct RK2 <: AbstractIntegrator end

"""
    SSPRK3()

The strong-stability-preserving scheme of Shu and Osher with three stages: third order, stable for central schemes
up to a Courant number of about 1.7.
"""
struct SSPRK3 <: AbstractIntegrator end

"""
    RK3()
    RK4()
    RK5()

Multistage schemes of Jameson, `φᵏ = φⁿ - α_k Δt/V R(φᵏ⁻¹)`, with α = (0.1481, 0.4, 1), (1/4, 1/3, 1/2, 1) and
(1/4, 1/6, 3/8, 1/2, 1): low storage and stable up to a Courant number of about the number of stages less one, for
steady problems with `LocalTimeStepping`. They are not time accurate: `SSPRK3()` is the third-order scheme.
"""
struct RKJST{N} <: AbstractIntegrator end
const RK3 = RKJST{3}
const RK4 = RKJST{4}
const RK5 = RKJST{5}

# NEW SECTION: stages

# φ after a stage is a φⁿ + (1 - a)(φ - Δt/V R(φ)): the last stage at the fraction `from` of the step, the new one at `to`
struct ConvexStage{T}
    a::T
    from::T
    to::T
end
# φ after a stage is φⁿ - α Δt/V R(φ)
struct ScaledStage{T}
    α::T
    from::T
    to::T
end

"""
    stages(integrator)

The stages of an explicit integrator in order, each with the fractions of the step it starts `from` and leads `to`.
"""
stages(::FEuler) = (ConvexStage(0.0, 0.0, 1.0),)
stages(::RK2) = (ConvexStage(0.0, 0.0, 1.0), ConvexStage(1/2, 1.0, 1.0))
stages(::SSPRK3) = (ConvexStage(0.0, 0.0, 1.0), ConvexStage(3/4, 1.0, 1/2), ConvexStage(1/3, 1/2, 1.0))
stages(::RK3) = scaled_stages(0.1481, 0.4, 1.0)
stages(::RK4) = scaled_stages(1/4, 1/3, 1/2, 1.0)
stages(::RK5) = scaled_stages(1/4, 1/6, 3/8, 1/2, 1.0)
scaled_stages(α...) = map((a, b) -> ScaledStage(b, a, b), (0.0, Base.front(α)...), α)

# in the precision of the fields a kernel updates
in_precision(T, s::ConvexStage) = ConvexStage{T}(s.a, s.from, s.to)
in_precision(T, s::ScaledStage) = ScaledStage{T}(s.α, s.from, s.to)

# the new value of a cell from φⁿ (w0), φ of the last stage (w) and its residual r; ρ0, ρ and ρ1 the density at the
# start of the step, of the last stage and of the new one. A state of several quantities takes each
@inline stage_value(s, w0, w, r, ρ, dt, V) = _stage_value(s, w0, w, r, ρ..., dt, V)
@inline stage_value(s, w0::Tuple, w::Tuple, r::Tuple, ρ, dt, V) = map((x0, x, y) -> _stage_value(s, x0, x, y, ρ..., dt, V), w0, w, r)
@inline _stage_value(s::ConvexStage, w0, w, r, ρ0, ρ, ρ1, dt, V) = (s.a*(ρ0*w0) + (one(s.a) - s.a)*(ρ*w - dt/V*r))/ρ1
@inline _stage_value(s::ScaledStage, w0, w, r, ρ0, ρ, ρ1, dt, V) = (ρ0*w0 - s.α*dt/V*r)/ρ1

# the density at the start of a step, of the stage and of the new stage: linear over the step from ρⁿ to ρⁿ⁺¹, the
# field holding ρ at the fraction αf
@inline stage_densities(s, ρ0, ρ, αf) = (Δ = (ρ - ρ0)/αf; (ρ0, ρ0 + s.from*Δ, ρ0 + s.to*Δ))

# time step of cell i: a number (one for the mesh) or an array (local time stepping)
@inline cell_dt(dt::Number, i) = dt
@inline cell_dt(dt::AbstractArray, i) = @inbounds dt[i]
