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
    nutf = face_values(FaceScalarField, :nut; units=SI.kinematic_viscosity),
)

@maths function update!((; k, omega, nut, U, rho, nu, mdotf, beta_plus, alpha1, beta1, sigma_k, sigma_omega)::KOmega)
    S2 = 2*magsqr(symm(grad(U)))
    solve!(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(rho*(nu + sigma_omega*nut), omega) + Si(rho*beta1*omega, omega) == rho*alpha1*S2)
    solve!(Time(rho, k) + Divergence(mdotf, k) - Laplacian(rho*(nu + sigma_k*nut), k) + Si(rho*beta_plus*omega, k) == Production(rho, nut*S2))
end

@maths derived!((; k, omega, nut)::KOmega) = nut .= k/omega
