# NEW SECTION: the eddy diffusivity of heat

"""
    eddy_diffusivity(nut, Pr; Pr_t)

The eddy diffusivity of heat at the faces, `α_t = ν_t/Pr_t`. Where the condition of `nut` is a wall function, the wall takes that of the thermal log law
`T⁺ = Pr_t (u⁺ + P)`, with the Prandtl number `Pr` of the cells.
"""
function eddy_diffusivity end
Maths.apply(self, ::typeof(eddy_diffusivity), nut::ConstantScalar, Pr; Pr_t) = nut
function Maths.apply(self, ::typeof(eddy_diffusivity), nut, Pr; Pr_t)
    region = self.region
    T = value_type(mesh(region))
    α, Pr = @field(nut/$(T(Pr_t))), Maths._done(Pr)
    walls = filter(bc -> bc isa LogLayerNut, region.numerics.boundaries.nut)
    isempty(walls) && return α
    Maths.with_boundary_values(region, α, (Pr, walls)) do αb, time
        patch_face_values!(mesh(region), αb, nut, map(bc -> HeatWallFunction(bc, Pr, T(Pr_t)), walls), time)
    end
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
