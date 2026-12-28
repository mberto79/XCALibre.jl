# NEW SECTION: the eddy diffusivity of heat

# α_t = ν_t/Pr_t at the faces; at the walls whose ν_t is from the log law, that of the thermal log law
struct EddyDiffusivity{A,N,T,W<:Tuple,R}
    result::A
    nutf::N
    Pr_t::T
    walls::W
    region::R
end

"""
    eddy_diffusivity(region, nutf, Pr, Pr_t; buffer=FaceScalarField(mesh(region)))

The eddy diffusivity of heat at the faces, `α_t = ν_t/Pr_t` in `result`, updated with `eddy_diffusivity!`; zero without a
turbulence model. Where the condition of `nut` is a wall function, the wall takes `α_t` from the thermal log law
`T⁺ = Pr_t (u⁺ + P)`, with the Prandtl number `Pr` of the cells. `buffer` may be the conductivity made from it.
"""
eddy_diffusivity(region, nutf::ConstantScalar, Pr, Pr_t; buffer=nothing) = EddyDiffusivity(nutf, nutf, Pr_t, (), region)
function eddy_diffusivity(region, nutf, Pr, Pr_t; buffer=FaceScalarField(mesh(region)))
    T = value_type(mesh(region))
    walls = map(bc -> HeatWallFunction(bc, Pr, T(Pr_t)), filter(bc -> bc isa LogLayerNut, region.numerics.boundaries.nut))
    EddyDiffusivity(buffer, nutf, T(Pr_t), walls, region)
end

eddy_diffusivity!(a::EddyDiffusivity{<:ConstantScalar}) = nothing
function eddy_diffusivity!((; result, nutf, Pr_t, walls, region)::EddyDiffusivity)
    @. result = nutf/Pr_t
    patch_face_values!(mesh(region), result, nutf, walls, region.clock.time)
end

struct HeatWallFunction{P,V,N,T} <: AbstractWallFunction
    patch::P
    value::V # the log law
    nut::N   # the condition of ν_t, which gives y⁺
    Pr_t::T
end
HeatWallFunction(nut, Pr, Pr_t) = (p = nut.patch;
    HeatWallFunction(BoundPatch(p.index, p.faces, (; p.data..., Pr), p.cells), nut.value, (@set nut.patch = nothing), Pr_t))
@inline boundary_law(bc::HeatWallFunction, face, data, step) =
    Value(alphat_wall(bc.value, y_plus(bc.nut, face, data), data.nu[face.cell], data.Pr[face.cell], bc.Pr_t))

# α_t of the log profile T⁺ = Pr_t(u⁺ + P), beyond the last y⁺ where it crosses T⁺ = Pr y⁺ of the sublayer
@inline function alphat_wall((; kappa, E)::LogLaw, yplus, nu, Pr, Pr_t)
    Tplus = Pr_t*(log(max(E*yplus, one(yplus)))/kappa + sublayer_resistance(Pr/Pr_t))
    kappa*Pr*yplus > Pr_t && zero(nu) < Tplus < Pr*yplus ? nu*(yplus/Tplus - 1/Pr) : zero(nu)
end
# C. L. V. Jayatilleke, Progress in Heat and Mass Transfer 1 (1969) 193
@inline sublayer_resistance(r::T) where T = T(9.24)*(r^T(0.75) - 1)*(1 + T(0.28)*exp(-T(0.007)*r))
