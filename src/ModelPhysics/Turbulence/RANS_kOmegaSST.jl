export KOmegaSST

# Menter, F. R., Kuntz, M. and Langtry, R., Ten years of industrial experience with the SST turbulence model, 2003

"""
    KOmegaSST(; beta_plus=0.09, alpha1=0.31, sigma_k1=0.85, sigma_k2=1.0, sigma_omega1=0.5, sigma_omega2=0.856,
        beta1=0.075, beta2=0.0828, gamma1=5/9, gamma2=0.44, wall_distance=MeshWave())

Menter's k-ω SST model. Owns `k`, `omega` (solved), `nut`, `nutf` and the wall distance `y` to the wall patches of `U`
(`wall_distance`: `MeshWave()` or `Poisson()`).
"""
@kwdef struct KOmegaSST{T,D} <: AbstractRANSModel
    beta_plus::T = 0.09
    alpha1::T = 0.31
    sigma_k1::T = 0.85
    sigma_k2::T = 1.0
    sigma_omega1::T = 0.5
    sigma_omega2::T = 0.856
    beta1::T = 0.075
    beta2::T = 0.0828
    gamma1::T = 5/9 # Menter (2003), not derived from the others
    gamma2::T = 0.44
    wall_distance::D = MeshWave()
end

fields(::KOmegaSST) = (
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; units=SI.frequency, bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    nutf = face_values(FaceScalarField, :nut; units=SI.kinematic_viscosity),
    y = FieldSpec(ScalarField; units=SI.distance, solved=false, predicted=false),
)

@maths start!((; y, U, wall_distance)::KOmegaSST) = y .= distance_to_walls(U; method=wall_distance)

@maths function update!((; k, omega, nut, y, U, rho, nu, mdotf, beta_plus, alpha1, sigma_k1, sigma_k2, sigma_omega1, sigma_omega2, beta1, beta2, gamma1, gamma2)::KOmegaSST)
    S2 = 2*magsqr(symm(grad(U)))
    ∇k∇ω = grad(k; limited=false) ⋅ grad(omega; limited=false)
    F1 = similar(k)
    F1 .= inner_layer.(∇k∇ω, k, omega, y, nu, beta_plus, sigma_omega2) # both equations take the blending of the pass before
    P = min(nut*S2, 10*beta_plus*k*omega)
    Pω = blended.(F1, gamma1, gamma2)*min(S2, 10/alpha1*beta_plus*omega*max(alpha1*omega, strain_limiter.(S2, k, omega, y, nu, beta_plus)))
    CDω = 2*(1 - F1)*sigma_omega2*∇k∇ω/omega # the cross-diffusion, solved with ω
    solve!(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(rho*(nu + blended.(F1, sigma_omega1, sigma_omega2)*nut), omega) +
        Si(rho*blended.(F1, beta1, beta2)*omega, omega) - Si(rho*CDω/omega, omega) == rho*Pω)
    solve!(Time(rho, k) + Divergence(mdotf, k) - Laplacian(rho*(nu + blended.(F1, sigma_k1, sigma_k2)*nut), k) + Si(rho*beta_plus*omega, k) == Production(rho, P))
end

# νt = a₁k/max(a₁ω, F₂S)
@maths function derived!((; k, omega, nut, y, U, nu, alpha1, beta_plus)::KOmegaSST)
    S2 = 2*magsqr(symm(grad(U)))
    nut .= alpha1*k/max(alpha1*omega, strain_limiter.(S2, k, omega, y, nu, beta_plus))
end

# a in the boundary layer, where F is one, b in the free stream
@inline blended(F, a, b) = a*F + (1 - F)*b
# F₂S of the limiter of the eddy viscosity
@inline function strain_limiter(S2, k, ω, y, ν, β⁺)
    TF = typeof(k)
    arg2 = min(max(2*sqrt(max(k, eps(TF)))/(β⁺*ω*y), 500*ν/(y^2*ω)), TF(100))
    tanh(arg2^2)*sqrt(S2)
end
# F₁, one in the boundary layer
@inline function inner_layer(∇k∇ω, k, ω, y, ν, β⁺, σω2)
    TF = typeof(k)
    CDkω = max(2*σω2*∇k∇ω/ω, TF(1e-10))
    arg1 = min(max(sqrt(max(k, eps(TF)))/(β⁺*ω*y), 500*ν/(ω*y^2)), 4*σω2*k/(CDkω*y^2), TF(10))
    tanh(arg1^4)
end
