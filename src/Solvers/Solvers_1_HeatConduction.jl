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

@maths function iterate!((; T, rhocp, self)::HeatConduction)
    κ = conductivity(self)
    if moves(self)
        ϕ = convection(self)
        solve!(Time(rhocp, T) + Divergence(ϕ, T) - Si(div(ϕ), T) - Laplacian(κ, T) == 0; relaxation=nothing)
    else
        solve!(Time(rhocp, T) - Laplacian(κ, T) == 0; relaxation=nothing)
    end
end
moves(self) = !isnothing(lookup(self.region, :phif))
# ρcₚ u⋅∇T = ∇⋅(ρcₚ ϕ T) - T ∇⋅(ρcₚ ϕ): a ρcₚ that varies adds no T u⋅∇(ρcₚ)
@maths convection((; rhocp, phif)::HeatConduction) = rhocp*phif
conductivity(self) = conductivity(self, ModelFramework.params(self.region.models.material).kappa)
@maths conductivity((; kappa)::HeatConduction, law) = kappa
conductivity(self, k::Orthotropic) = FaceTensor(k, mesh(self.region).faces)


