export KEquation

"""
    KEquation(; ck=0.094, ce=1.048)

One-equation LES model: a transport equation for the subgrid kinetic energy `k`, `nut = ck Δ √k`. Owns `k`
(solved), `nut` and `nutf`.
"""
@kwdef struct KEquation{T} <: AbstractLESModel
    ck::T = 0.094
    ce::T = 1.048
end

fields(::KEquation) = (
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false),
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
)

dependencies(::Type{<:KEquation}) = (:U, :nuf, :rho, :rhof, :mdotf)

function setup(model::KEquation, state)
    (; k, nut, nutf, nuf, U, rho, rhof, mdotf, region) = state
    m = mesh(region)
    (; ce) = model
    Δ = ScalarField(m)
    G = bind!(region, grad(U))
    twoThirds = eltype(Δ.values)(2/3)
    Pk = Pointwise((νt, ρ, g) -> νt*ρ*_devS2(g), nut, rho, G.result)
    Dk = Pointwise((ρ, k, d) -> ce*ρ*sqrt(k)/d, rho, k, Δ)
    divU = Pointwise((ρ, g) -> twoThirds*ρ*tr(g), rho, G.result)
    μk = Pointwise((ρ, ν, νt) -> ρ*(ν + νt), rhof, nuf, nutf)
    on_geometry!(region, () -> delta!(Δ, m, first(region.numerics.boundaries)))
    k_eqn = Equation(Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) + Si(divU, k) == Source(Pk); region)
    (; k_eqn, Δ, ∇U=G, nutface=bind!(region, face(nut; bcs=nut, buffer=nutf)))
end

function update!(model::Bound{<:KEquation})
    refresh!(model.∇U)
    solve!(model.k_eqn)
    derived!(model)
end

function derived!(model::Bound{<:KEquation})
    (; k, nut, nutf, Δ, region) = model
    (; ck) = model.params
    foreach_cell(nut) do i
        nut[i] = ck*Δ[i]*sqrt(max(k[i], zero(eltype(nut.values))))
    end
    face_viscosity!(model.nutface)
end
