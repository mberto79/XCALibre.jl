export HeatConduction

"""
    HeatConduction()

Algorithm for heat conduction, `ρ cₚ ∂T/∂t = ∇·(k∇T)`, built on `energy = Conduction()`: one solve
of `T` per iteration; a `ConductingSolid` whose `cp` or `kappa` is a law of `T` updates them after it. A solid
moving with a `PrescribedMotion` convects `T` by its face flux ϕ: `ρ cₚ ∂T/∂t + ∇·(ρ cₚ ϕ T) = ∇·(k∇T)`.
"""
struct HeatConduction <: AbstractAlgorithm end

built_on(::Type{<:HeatConduction}) = :energy
accepts(::Type{<:HeatConduction}, energy) = energy isa Conduction
default_algorithm(::Conduction, time) = HeatConduction()
supports(::Type{HeatConduction}, ::PredictedScheme) = true
closes_pass(::Type{HeatConduction}) = true
restart_flux(::Bound{<:HeatConduction}) = nothing

@maths function iterate!((; T, rhocp, kappa, self)::HeatConduction)
    # ρcₚ ∂T/∂t: a ρcₚ that varies adds no T ∂(ρcₚ)/∂t
    storage = rhocp isa ConstantScalar ? Time(rhocp, T) : Time(rhocp, T) - Si(ddt(rhocp), T)
    if moves(self)
        ϕ = convection(self)
        solve!(storage + Divergence(ϕ, T) - Si(div(ϕ), T) - Laplacian(kappa, T) == 0; relaxation=nothing)
    else
        solve!(storage - Laplacian(kappa, T) == 0; relaxation=nothing)
    end
end
moves(self) = !isnothing(lookup(self.region, :phif))
# ρcₚ u⋅∇T = ∇⋅(ρcₚ ϕ T) - T ∇⋅(ρcₚ ϕ): a ρcₚ that varies adds no T u⋅∇(ρcₚ)
@maths convection((; rhocp, phif)::HeatConduction) = rhocp*phif
