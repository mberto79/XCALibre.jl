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
restart_flux(solver::Bound{<:CompressibleFamily}) = solver.mdotf
default_algorithm(::PressureBased, ::Steady) = CSIMPLE()
default_algorithm(::PressureBased, ::Transient) = CPISO()
supports(::Type{<:SteadyCompressible}, ::Euler) = false

# NEW SECTION: the density

# ψ = ρ/p of the gas, at the faces of the energy there
@maths compressibility((; he, T, energy, material)::CompressibleFamily) = ModelPhysics.compressibility.(energy, material, he, T)
@maths function state_density!((; p, rho, rhof, self)::CompressibleFamily)
    ψ = compressibility(self)
    rho .= ψ*p
    rhof .= ψ*p
end

@maths function start!((; U, p, rho, rhof, mdotf, self)::CompressibleFamily)
    rho .= compressibility(self)*p
    rhof .= mean(rho) # the conditions of an inlet may read the density they set
    state_density!(self)
    mdotf .= rho*flux(U)
end
derived!(self::Bound{<:SteadyCompressible}) = state_density!(self)

# NEW SECTION: the pass

@maths function iterate!((; U, p, rho, mdotf, nu, nut, p_limits, self)::SteadyCompressible)
    U_eqn = Time(rho, U) + Divergence(mdotf, U) - ViscousStress(rho*(nu + nut), U) == 0
    b = weight(self)
    solve!(U_eqn; force=-grad(p; beside=b))
    χ = pressure_convected(self) ? compressibility(self) : false
    correct_pressure!(self, U_eqn, b, χ; bounds=p_limits, memory=NoFluxMemory(), consistent=consistent(self.params, p))
end
consistent(::CSIMPLE, p) = nothing
consistent(::CSIMPLEC, p) = p
pressure_convected(self) = ModelPhysics.pressure_convected(ModelFramework.params(self.region.models.flow))

# the pressure whose mass flux satisfies continuity, ∇⋅(ρ_f(H - r∇p)) = -∂ρ/∂t, then the flux and the velocity of it. Where the density follows the pressure,
# ρ_f = ρ_f⁰ + χ(p - p⁰), the part χ p of it that the present flux carries is solved with p, at the faces by the convection scheme of p. `mdotf` is that flux until the new one is known: conditions read its sign
@maths function correct_pressure!((; U, p, rho, mdotf, pref, ncorrectors)::CompressibleFamily, U_eqn, b, χ, rate...; bounds=nothing, final=false, coupling...)
    H, r = split_pressure(U_eqn, mdotf; coupling...)
    ϕ, ṁ = χ === false ? false : χ*mdotf/rho, similar(mdotf)
    ṁ .= rho*(flux(H) + flux(r*b)) - ϕ*convected(p, ϕ)
    p_eqn = pressure_equation(self, (ϕ === false ? false : Divergence(ϕ, p)) - Laplacian(rho*r, p), ṁ, rate...)
    solve!(p_eqn; reference=pref, correctors=ncorrectors, bounds, relaxation=FieldRelaxation())
    ṁ .= ṁ + flux(p_eqn)
    mdotf .= ṁ
    relax!(p_eqn; final)
    U .= H - r*grad(p; beside=b)
end
@maths pressure_equation((; self)::CompressibleFamily, terms, ṁ) = terms == -div(ṁ)
@maths pressure_equation((; self)::CompressibleFamily, terms, ṁ, stored, rate) = stored + terms == -div(ṁ) - rate
