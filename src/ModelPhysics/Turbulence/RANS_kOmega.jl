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
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; units=SI.frequency, bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false),
)

dependencies(::Type{<:KOmega}) = (:U, :rho, :rhof, :nuf, :mdotf)

function setup(model::KOmega, state)
    (; k, omega, nut, nutf, rho, mdotf, U, region) = state
    (; beta1, alpha1, sigma_k, sigma_omega) = model
    (; rhof, nuf) = state
    Pk, Dk = ScalarField(mesh(region)), ScalarField(mesh(region)) # stored: wall functions set Pk; Dk reads ω before its solve
    ∇U = bind!(region, grad(U))
    Pω = Pointwise((ρ, G) -> ρ*alpha1*_S2(G), rho, ∇U.result)
    Dω = Pointwise((ρ, ω) -> ρ*beta1*ω, rho, omega)
    μk = Pointwise((ρ, ν, νt) -> ρ*(ν + sigma_k*νt), rhof, nuf, nutf)
    μω = Pointwise((ρ, ν, νt) -> ρ*(ν + sigma_omega*νt), rhof, nuf, nutf)
    k_eqn = Equation(Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Production(Pk); region)
    ω_eqn = Equation(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(μω, omega) + Si(Dω, omega) == Source(Pω); region)
    (; k_eqn, ω_eqn, Pk, Dk, ∇U, nutface=bind!(region, face(nut; bcs=nut, buffer=nutf)))
end

# 2S:S, the square of the strain-rate magnitude S of the velocity gradient G
@inline _S2(G) = 2*magsqr(symm(G))

function update!(model::Bound{<:KOmega})
    (; omega, nut, rho, k_eqn, ω_eqn, ∇U, Pk, Dk) = model
    (; beta_plus) = model.params
    ∇Ur = ∇U.result
    foreach_cell(Pk) do i
        @inbounds begin
            Pk[i] = rho[i]*nut[i]*_S2(∇Ur[i])
            Dk[i] = rho[i]*beta_plus*omega[i]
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
