export KOmegaLKE

# Medina, H., Beechook, A., Saul, J., Porter, S., Aleksandrova, S. and Benjamin, S., Open source computational fluid
# dynamics using OpenFOAM, Royal Aeronautical Society, General Aviation Conference, 2015 (and Medina et al. 2018)

"""
    KOmegaLKE(; Tu, wall_distance=MeshWave(), C1=0.02974, C2=59.79, C3=1.191, C4=1.65e-13, Cmu=0.09,
        Comega1=0.52, Comega2=0.0708, Ccrit=76500, CSS=1.45, Cv=0.43, sigma_k=0.5, sigma_d=0.125, sigma_kl=0.0125,
        sigma_omega=0.5)

k-ω laminar kinetic energy transition model for the free-stream turbulence intensity `Tu`. Owns `k`, `omega`, `kl`
(solved), `nut`, `nutf` and the wall distance `y` to the wall patches of `U`.
"""
@kwdef struct KOmegaLKE{T,D} <: AbstractRANSModel
    Tu::T
    wall_distance::D = MeshWave()
    C1::T = 0.02974
    C2::T = 59.79
    C3::T = 1.191
    C4::T = 1.65e-13
    Cmu::T = 0.09
    Comega1::T = 0.52
    Comega2::T = 0.0708
    Ccrit::T = 76500.0
    CSS::T = 1.45
    Cv::T = 0.43
    sigma_k::T = 0.5
    sigma_d::T = 0.125
    sigma_kl::T = 0.0125
    sigma_omega::T = 0.5
end

fields(::KOmegaLKE) = (
    k = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; units=SI.frequency, bounds=NeighbourAverage()),
    kl = FieldSpec(ScalarField; units=SI.specific_energy, bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; units=SI.kinematic_viscosity, solved=false),
    nutf = face_values(FaceScalarField, :nut; units=SI.kinematic_viscosity),
    y = FieldSpec(ScalarField; units=SI.distance, solved=false, predicted=false),
)

@maths start!((; y, U, wall_distance)::KOmegaLKE) = y .= distance_to_walls(U; method=wall_distance)

# what the velocity gives in the cells: S², the vorticity Ω and the speed; then the laminar production per kl and ν_L
@maths function laminar_scales((; kl, y, U, nu, Tu, C1, C2, C3, C4)::KOmegaLKE)
    G = grad(U)
    S2, Ω, speed = 2*magsqr(dev(symm(G))), sqrt(2*magsqr(skew(G))), norm(U)
    η = C1*tanh(C2*Tu^C3 + C4)
    PL = laminar_production.(S2, η, nu, kl, y, max(speed, eps(value_type(U)))*y/nu)
    stored(S2), stored(Ω), stored(PL), laminar_viscosity.(PL, S2, speed, y)
end

@maths function update!((; k, omega, kl, y, U, rho, nu, mdotf, Cmu, Comega1, Comega2, Ccrit, Cv, sigma_k, sigma_d, sigma_kl, sigma_omega, self)::KOmegaLKE)
    S2, Ω, PL, νL = laminar_scales(self)
    divU = tr(grad(U))
    ϵ = 1e-15
    γ = similar(k)
    γ .= intermittency.(nu, kl, νL, Ω, Ccrit)
    solve!(Time(rho, kl) + Divergence(mdotf, kl) - Laplacian(rho*(nu + sigma_kl*sqrt(max(kl, 0))*y), kl) + Si(rho*2*nu/y^2, kl) == rho*PL;
        relaxation=MatrixRelaxation())
    νt = stored(γ*max(k, 0)/max(omega, ϵ))
    CD = sigma_d/max(omega, ϵ)*max(grad(k; limited=false) ⋅ grad(omega; limited=false), 0) # a source, so it stays off the diagonal
    solve!(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(rho*(nu + sigma_omega*νt), omega) + Si(rho*Comega2*omega, omega) ==
        rho*(Comega1*(S2 - 2/3*divU*omega) + CD); relaxation=MatrixRelaxation())
    P = damped_production.(k, omega, nu, γ, S2, Cmu, Cv) - 2/3*divU*k
    solve!(Time(rho, k) + Divergence(mdotf, k) - Laplacian(rho*(nu + sigma_k*νt), k) + Si(rho*Cmu*γ*omega, k) == Production(rho, P); relaxation=MatrixRelaxation())
end

@maths function derived!((; k, omega, nut, nu, CSS, self)::KOmegaLKE)
    _, Ω, _, νL = laminar_scales(self)
    ϵ = 1e-15
    nut .= exp(-(CSS*nu*Ω/max(k, ϵ))^2)*max(k, ϵ)/max(omega, ϵ) + νL
end

# laminar kinetic energy production (Medina et al. 2018); its limit 0 at kl = 0 (a laminar start)
@inline function laminar_production(S2, η, ν, kl, y, ReΛ)
    TF = typeof(kl)
    kl > 0 || return zero(kl)
    ReΥ = sqrt(sqrt(2*ν^2*kl/(y^2)))*y/ν
    sqrt(S2)*η*kl*ReΥ^TF(-1.3)*ReΛ^TF(0.5)
end
# none in a field at rest
@inline laminar_viscosity(PL, S2, speed, y) = (d = max(S2, (speed/y)^2); d > 0 ? PL/d : zero(d))
@inline function intermittency(ν, kl, νL, Ω, Ccrit)
    TF = typeof(kl)
    ϵ = TF(1e-15)
    ReL = min(kl/max(min(ν, νL), ϵ)/max(Ω, ϵ), TF(5000))
    min(ReL^2, Ccrit)/Ccrit
end
# turbulent kinetic energy production, damped near walls and limited
@inline function damped_production(k, ω, ν, γ, S2, Cmu, Cv)
    ϵ = oftype(k, 1e-15)
    ω⁺, k⁺ = max(ω, ϵ), max(k, ϵ)
    fv = 1 - exp(-sqrt(k⁺/(max(ν, ϵ)*ω⁺))/Cv)
    min(fv*(k⁺/ω⁺)*S2*γ, 20*Cmu*k⁺*ω)
end
