export KEquation

"""
    KEquation(; ck=0.094, ce=1.048)

One-equation LES model: a transport equation for the subgrid kinetic energy `k`, `nut = ck Δ √k`. Owns `k`
(solved), `kf`, `nut` and `nutf`. Until 0.8.0 a case gives it as `LES{KEquation}(ck=0.094, ce=1.048)`.
"""
@kwdef struct KEquation{T} <: AbstractLESModel
    ck::T = 0.094
    ce::T = 1.048
end

LES{KEquation}(; ck=0.094, ce=1.048) = LES{KEquation}(KEquation(promote(ck, ce)...))

fields(::KEquation) = (
    nut = FieldSpec(ScalarField; solved=false),
    nutf = FieldSpec(FaceScalarField; solved=false),
    k = FieldSpec(ScalarField; bounds=NeighbourAverage()),
    kf = FieldSpec(FaceScalarField; solved=false),
)

dependencies(::Type{<:KEquation}) = (:U, :rho, :rhof, :nuf, :mdotf)

function setup(model::KEquation, state)
    (; k, rho, mdotf, U, region) = state
    m = mesh(region)
    Δ, Pk, Dk, divU = ntuple(_ -> ScalarField(m), 4)
    μk = FaceScalarField(m)
    delta!(Δ, m, region.numerics)
    on_geometry!(region, () -> delta!(Δ, m, region.numerics))
    k_eqn = Equation(Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) + Si(divU, k) == Source(Pk); region)
    (; k_eqn, Δ, Pk, Dk, divU, μk, ∇U=bind!(region, grad(U)))
end

function update!(model::Bound{<:KEquation})
    (; k, nut, rho, rhof, nuf, nutf, k_eqn, Δ, Pk, Dk, divU, μk, ∇U) = model
    (; ce) = model.params
    foreach_face(μk) do i
        μk[i] = rhof[i]*(nuf[i] + nutf[i])
    end
    twoThirds = eltype(Δ.values)(2/3)
    ∇Ur = ∇U.result
    foreach_cell(Pk) do i
        G = ∇Ur[i]
        ρ = rho[i]
        Pk[i] = 2*nut[i]*ρ*(G⋅dev(symm(G)))
        Dk[i] = ce*ρ*sqrt(k[i])/Δ[i]
        divU[i] = twoThirds*ρ*tr(G)
    end
    solve!(k_eqn)
    derived!(model)
end

function derived!(model::Bound{<:KEquation})
    (; k, nut, nutf, Δ, region) = model
    (; ck) = model.params
    foreach_cell(nut) do i
        nut[i] = ck*Δ[i]*sqrt(max(k[i], zero(eltype(nut.values))))
    end
    interpolate!(nutf, nut, region)
end
