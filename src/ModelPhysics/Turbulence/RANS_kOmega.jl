export KOmega

# Wilcox, D. C., Turbulence Modeling for CFD, 2nd edition, DCW Industries, Inc., La Canada CA, 1998

"""
    KOmega(; beta_plus=0.09, alpha1=0.52, beta1=0.072, sigma_k=0.5, sigma_omega=0.5)

Wilcox's k-ω model. Owns `k`, `omega` (solved), `nut` and its face values `nutf` (derived).
"""
@kwdef struct KOmega{T} <: AbstractRANSModel
    beta_plus::T = 0.09
    alpha1::T = 0.52
    beta1::T = 0.072
    sigma_k::T = 0.5
    sigma_omega::T = 0.5
end

fields(::KOmega) = (
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; units=SI.frequency, bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    nutf = FieldSpec(FaceScalarField; units=SI.kinematic_viscosity, solved=false),
)

dependencies(::Type{<:KOmega}) = (:U, :nuf, :rho, :rhof, :mdotf)

function setup(model::KOmega, state)
    (; k, omega, nut, nutf, nuf, U, rho, rhof, mdotf, region) = state
    (; beta1, alpha1, sigma_k, sigma_omega) = model
    Pk, Dk = ScalarField(mesh(region)), ScalarField(mesh(region)) # stored: wall functions set Pk; Dk reads ω before its solve
    ∇U = bind!(region, grad(U))
    S2 = @field _S2(∇U.result)
    Pω, Dω = @field(rho*alpha1*S2), @field(rho*beta1*omega)
    μk, μω = @field(rhof*(nuf + sigma_k*nutf)), @field(rhof*(nuf + sigma_omega*nutf))
    k_eqn = Equation(Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Production(rho, Pk); region)
    ω_eqn = Equation(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(μω, omega) + Si(Dω, omega) == Source(Pω); region)
    (; k_eqn, ω_eqn, Pk, Dk, S2, ∇U, nutface=bind!(region, face(nut; buffer=nutf)))
end

function update!(model::Bound{<:KOmega})
    (; omega, nut, rho, k_eqn, ω_eqn, ∇U, S2, Pk, Dk) = model
    (; beta_plus) = model.params
    refresh!(∇U)
    @. Pk = nut*S2
    @. Dk = rho*beta_plus*omega
    solve!(ω_eqn)
    solve!(k_eqn)
    derived!(model)
end

function derived!(model::Bound{<:KOmega})
    (; k, omega, nut, nutface) = model
    @. nut = k/omega
    face_viscosity!(nutface)
end
