export AbstractFilmClosure, FilmTurbulence

# NEW SECTION: the profile of a film across its depth, which its mean velocity and temperature leave open

"""
    AbstractFilmClosure

Supertype of the closures of a thin film, `turbulence` of a `Physics` with an `EFM` flow. A closure of your own implements
(import it from `XCALibre.ModelPhysics` to add the method) `wall_friction(c, u, h, ν)`, the `K` of the friction `τ_w/ρ = K u` of the
wall for the speed `u` of the film over it, its height `h` and viscosity `ν`, no less than the `3ν/h` of `Laminar()`. How far it is above
that sets the profile, between the parabola and `y^(1/7)`, and the heat transfer, by the Chilton-Colburn analogy unless
`heat_conductance(c, u, h, ν, k, ρcp)` (W/m²/K), between the mean of the film and either of its surfaces, has a method too.
"""
abstract type AbstractFilmClosure <: AbstractDummyTurbulenceModel end
fields(::AbstractFilmClosure) = fields(Laminar())
update!(::Bound{<:AbstractFilmClosure}) = nothing

"""
    FilmTurbulence()

The turbulence of a thin film (`EFM`), which is averaged over its depth: `Physics(flow=EFM(...), turbulence=FilmTurbulence(), ...)`.
Beyond the Reynolds number `U h/ν` (about 500) at which the friction of a turbulent layer on a smooth wall, `τ_w = 0.0396 (4Re)^(-1/4) ρU²`, exceeds
that of the parabolic profile of `Laminar()`, `3μU/h`, the film takes it, with the flatter profile `u ~ y^(1/7)` and the heat transfer of the
Chilton-Colburn analogy; the change from one to the other is continuous. It is that of the liquid: the gas over it has a turbulence model of its own.
"""
struct FilmTurbulence <: AbstractFilmClosure end

# K of the friction τ_w/ρ = K U of the wall
@inline wall_friction(::Laminar, u, h, ν) = 3ν/h
@inline wall_friction(::FilmTurbulence, u::T, h, ν) where T = max(3ν/h, T(0.0396)*(4u*h/ν + eps(T))^T(-0.25)*u)
# how far the profile is from parabolic, 0 to 1
@inline mixed(::Laminar, u, h, ν) = zero(u)
@inline mixed(c, u, h, ν) = 1 - 3ν/h/wall_friction(c, u, h, ν)

# the share of the shear on the surface that the wall feels beside K U: the parabola that shear bends has τ_w/ρ = 3νU/h - τ/2ρ
@inline wall_share(c, u, h, ν) = (1 - mixed(c, u, h, ν))/2
# ∫u² dy/(h U²): 6/5 of a parabola, 64/63 of y^(1/7)
@inline profile_factor(c, u::T, h, ν) where T = (s = mixed(c, u, h, ν); T(6//5)*(1 - s) + T(64//63)*s)
# the same over a wall that moves with Uw, for the convection of U by the flux of the film
@inline function momentum_factor(c, U, Uw, h, ν)
    v, UU = U - Uw, U ⋅ U
    β = profile_factor(c, norm(v), h, ν)
    1 + (β - 1)*(iszero(UU) ? one(UU) : min(v ⋅ v/UU, one(UU)))
end
# the velocity of the surface under the shear τ (over ρ): 3U/2 + τh/4ν of the parabola, 8U/7 of y^(1/7)
@inline surface_velocity(c, U, Uw, τ, h, ν) = (v = U - Uw; T = eltype(U); s = mixed(c, norm(v), h, ν);
    Uw + (1 - s)*(T(1.5)*v + h/(4ν)*τ) + s*T(8//7)*v)
# the conductance (W/m²/K) between the mean of the film and either of its surfaces: k over half the depth, or that of turbulence
@inline heat_conductance(::Laminar, u, h, ν, k, ρcp) = 2k/h
@inline heat_conductance(c, u::T, h, ν, k, ρcp) where T = max(2k/h, mixed(c, u, h, ν)*ρcp*wall_friction(c, u, h, ν)*(k/(ρcp*ν))^T(2//3))
