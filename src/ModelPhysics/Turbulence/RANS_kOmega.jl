export KOmega

# Wilcox, D. C., Turbulence Modeling for CFD, 2nd edition, DCW Industries, Inc., La Canada CA, 1998

"""
    KOmega(; beta_plus=0.09, alpha1=0.52, beta1=0.072, sigma_k=0.5, sigma_omega=0.5)

Wilcox's k-ω model. Owns `k`, `omega` (solved), `nut` and its face values `nutf` (derived).
Until 0.8.0 a case gives it as `RANS{KOmega}(β⁺=0.09, α1=0.52, β1=0.072, σk=0.5, σω=0.5)`.
"""
@kwdef struct KOmega{T} <: AbstractRANSModel
    beta_plus::T = 0.09
    alpha1::T = 0.52
    beta1::T = 0.072
    sigma_k::T = 0.5
    sigma_omega::T = 0.5
end

RANS{KOmega}(; β⁺=0.09, α1=0.52, β1=0.072, σk=0.5, σω=0.5) = RANS{KOmega}(KOmega(promote(β⁺, α1, β1, σk, σω)...))

fields(::KOmega) = (
    k = FieldSpec(ScalarField; bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; solved=false),
    nutf = FieldSpec(FaceScalarField; solved=false),
)

dependencies(::Type{<:KOmega}) = (:U, :rho, :rhof, :nuf, :mdotf)

function setup(model::KOmega, state)
    (; k, omega, nut, nutf, rho, mdotf, U, region) = state
    Pk, Pω, Dk, Dω = ntuple(_ -> ScalarField(mesh(region)), 4)
    μk, μω = FaceScalarField(mesh(region)), FaceScalarField(mesh(region))
    k_eqn = Equation(Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Production(Pk); region)
    ω_eqn = Equation(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(μω, omega) + Si(Dω, omega) == Source(Pω); region)
    (; k_eqn, ω_eqn, Pk, Pω, Dk, Dω, μk, μω, ∇U=bind!(region, grad(U)), nutface=bind!(region, face(nut; bcs=nut, buffer=nutf)))
end

function update!(model::Bound{<:KOmega})
    (; omega, nut, rho, rhof, nuf, nutf, k_eqn, ω_eqn, ∇U, Pk, Pω, Dk, Dω, μk, μω) = model
    (; beta_plus, alpha1, beta1, sigma_k, sigma_omega) = model.params
    ∇Ur = ∇U.result
    # the strain-rate magnitude feeds both productions: one pass over the cells
    foreach_cell(Pk) do i
        @inbounds begin
            S2 = 2*magsqr(symm(∇Ur[i]))
            Pω[i] = rho[i]*alpha1*S2
            Pk[i] = rho[i]*nut[i]*S2
            Dω[i] = rho[i]*beta1*omega[i]
            Dk[i] = rho[i]*beta_plus*omega[i]
        end
    end
    foreach_face(μk) do i
        @inbounds begin
            μω[i] = rhof[i]*(nuf[i] + sigma_omega*nutf[i])
            μk[i] = rhof[i]*(nuf[i] + sigma_k*nutf[i])
        end
    end
    solve!(ω_eqn)
    solve!(k_eqn)
    derived!(model)
end

function derived!(model::Bound{<:KOmega})
    (; k, omega, nut, nutface) = model
    foreach_cell(nut) do i
        @inbounds nut[i] = k[i]/omega[i]
    end
    interpolate!(nutface)
end
