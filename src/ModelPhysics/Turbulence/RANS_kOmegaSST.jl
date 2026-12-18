export KOmegaSST

# Menter, F. R., Kuntz, M. and Langtry, R., Ten years of industrial experience with the SST turbulence model, 2003

"""
    KOmegaSST(; beta_plus=0.09, alpha1=0.31, sigma_k1=0.85, sigma_k2=1.0, sigma_omega1=0.5, sigma_omega2=0.856,
        beta1=0.075, beta2=0.0828, kappa=0.41, walls, wall_distance=MeshWave())

Menter's k-ω SST model. Owns `k`, `omega` (solved), `nut`, `nutf` and the wall distance `y` to the patches `walls`
(`wall_distance`: `MeshWave()` or `Poisson()`). Until 0.8.0 a case gives it as
`RANS{KOmegaSST}(β⁺, α1, σk1, σk2, σω1, σω2, β1, β2, κ, walls, wall_distance)` with those keywords.
"""
@kwdef struct KOmegaSST{T,W,D} <: AbstractRANSModel
    beta_plus::T = 0.09
    alpha1::T = 0.31
    sigma_k1::T = 0.85
    sigma_k2::T = 1.0
    sigma_omega1::T = 0.5
    sigma_omega2::T = 0.856
    beta1::T = 0.075
    beta2::T = 0.0828
    kappa::T = 0.41
    walls::W
    wall_distance::D = MeshWave()
end

RANS{KOmegaSST}(; β⁺=0.09, α1=0.31, σk1=0.85, σk2=1.0, σω1=0.5, σω2=0.856, β1=0.075, β2=0.0828, κ=0.41, walls,
    wall_distance::AbstractWallDistance=MeshWave()) =
    RANS{KOmegaSST}(KOmegaSST(promote(β⁺, α1, σk1, σk2, σω1, σω2, β1, β2, κ)..., walls, wall_distance))

fields(::KOmegaSST) = (
    k = FieldSpec(ScalarField; bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; solved=false),
    kf = FieldSpec(FaceScalarField; solved=false, output=false, predicted=false),
    omegaf = FieldSpec(FaceScalarField; solved=false, output=false, predicted=false),
    nutf = FieldSpec(FaceScalarField; solved=false, output=false),
    y = FieldSpec(ScalarField; solved=false, predicted=false),
)

dependencies(::Type{<:KOmegaSST}) = (:U, :rho, :rhof, :nu, :nuf, :mdotf)

function setup(model::KOmegaSST, state)
    (; k, omega, kf, omegaf, nut, nutf, y, rho, mdotf, U, region) = state
    Pk, Pω, Dk, Dω, CD, F1, F2, Ω = ntuple(_ -> ScalarField(mesh(region)), 8)
    μk, μω, F1f = ntuple(_ -> FaceScalarField(mesh(region)), 3)
    # raw gradients for the cross-diffusion, bound first: the convection's limited copies read them
    ∇k = bind!(region, grad(k; limited=false, buffer=kf))
    ∇ω = bind!(region, grad(omega; limited=false, buffer=omegaf))
    k_eqn = Equation(Time(rho, k) + Divergence(mdotf, k) - Laplacian(μk, k) + Si(Dk, k) == Production(Pk); region)
    ω_eqn = Equation(Time(rho, omega) + Divergence(mdotf, omega) - Laplacian(μω, omega) + Si(Dω, omega) + Si(CD, omega)
        == Source(Pω); region)
    on_geometry!(region, () -> wall_distance!(model.wall_distance, y, mesh(region), model.walls, region.numerics))
    (; k_eqn, ω_eqn, Pk, Pω, Dk, Dω, CD, F1, F2, Ω, μk, μω, F1f, ∇k, ∇ω, ∇U=bind!(region, grad(U)),
        nutface=bind!(region, face(nut; bcs=nut, buffer=nutf)))
end

function update!(model::Bound{<:KOmegaSST})
    (; k, omega, nut, y, rho, rhof, nu, nuf, nutf, k_eqn, ω_eqn, ∇U, ∇k, ∇ω) = model
    (; Pk, Pω, Dk, Dω, CD, F1, F2, Ω, μk, μω, F1f) = model
    (; beta_plus, alpha1, sigma_k1, sigma_k2, sigma_omega1, sigma_omega2, beta1, beta2) = model.params
    grad!(∇ω)
    grad!(∇k)
    ∇Ur, ∇kr, ∇ωr = ∇U.result, ∇k.result, ∇ω.result
    TF = eltype(k.values)
    foreach_cell(k) do i
        @inbounds begin
            S2 = 2*magsqr(symm(∇Ur[i]))
            Ω[i] = sqrt(S2) # not the vorticity: compares better with OpenFOAM
            dkdω = ∇kr[i]⋅∇ωr[i]
            CDkω = max(2*sigma_omega2*dkdω/omega[i], TF(1e-10))
            arg1 = min(min(max(sqrt(max(k[i], TF(eps())))/(beta_plus*omega[i]*y[i]), 500*nu[i]/(omega[i]*y[i]^2)),
                4*sigma_omega2*k[i]/(CDkω*y[i]^2)), TF(10))
            arg2 = min(max(2*sqrt(max(k[i], TF(eps())))/(beta_plus*omega[i]*y[i]), 500*nu[i]/(y[i]^2*omega[i])),
                TF(100))
            F2[i] = tanh(arg2^2)
            F1[i] = tanh(arg1^4)
            β = beta1*F1[i] + (1 - F1[i])*beta2
            # Menter's (2003) γ1 = 5/9, γ2 = 0.44, not derived from β, β⁺, σω and κ
            γ = TF(5/9)*F1[i] + (1 - F1[i])*TF(0.44)
            Dω[i] = rho[i]*β*omega[i]
            Dk[i] = rho[i]*beta_plus*omega[i]
            Pω[i] = rho[i]*γ*min(S2, (10/alpha1)*beta_plus*omega[i]*max(alpha1*omega[i], F2[i]*Ω[i])) # production limiter
            Pk[i] = rho[i]*min(S2*nut[i], 10*beta_plus*k[i]*omega[i])
            CD[i] = 2*(F1[i] - 1)*rho[i]*sigma_omega2*dkdω/omega[i]/omega[i]
        end
    end
    interpolate!(F1f, F1)
    foreach_face(μk) do i
        @inbounds begin
            σkf = sigma_k1*F1f[i] + (1 - F1f[i])*sigma_k2
            σωf = sigma_omega1*F1f[i] + (1 - F1f[i])*sigma_omega2
            μω[i] = rhof[i]*(nuf[i] + σωf*nutf[i])
            μk[i] = rhof[i]*(nuf[i] + σkf*nutf[i])
        end
    end
    solve!(ω_eqn)
    solve!(k_eqn)
    eddy_viscosity!(model)
end

# at start-up the blending F2 and Ω from the initial fields
function derived!(model::Bound{<:KOmegaSST})
    (; k, omega, y, nu, ∇U, F2, Ω) = model
    (; beta_plus) = model.params
    ∇Ur = ∇U.result
    TF = eltype(k.values)
    foreach_cell(k) do i
        @inbounds begin
            Ω[i] = sqrt(2*magsqr(symm(∇Ur[i])))
            arg2 = min(max(2*sqrt(max(k[i], TF(eps())))/(beta_plus*omega[i]*y[i]), 500*nu[i]/(y[i]^2*omega[i])),
                TF(100))
            F2[i] = tanh(arg2^2)
        end
    end
    eddy_viscosity!(model)
end

function eddy_viscosity!(model::Bound{<:KOmegaSST})
    (; k, omega, nut, nutface, F2, Ω) = model
    (; alpha1) = model.params
    foreach_cell(nut) do i
        @inbounds nut[i] = alpha1*k[i]/max(alpha1*omega[i], F2[i]*Ω[i])
    end
    interpolate!(nutface)
end
