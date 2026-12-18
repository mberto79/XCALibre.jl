export KOmegaLKE

# Medina, H., Beechook, A., Saul, J., Porter, S., Aleksandrova, S. and Benjamin, S., Open source computational fluid
# dynamics using OpenFOAM, Royal Aeronautical Society, General Aviation Conference, 2015 (and Medina et al. 2018)

"""
    KOmegaLKE(; Tu, walls, wall_distance=MeshWave(), C1=0.02974, C2=59.79, C3=1.191, C4=1.65e-13, Cmu=0.09,
        Comega1=0.52, Comega2=0.0708, Ccrit=76500, CSS=1.45, Cv=0.43, sigma_k=0.5, sigma_d=0.125, sigma_kl=0.0125,
        sigma_omega=0.5)

k-ω laminar kinetic energy transition model for the free-stream turbulence intensity `Tu`. Owns `k`, `omega`, `kl`
(solved), `nut`, `nutf` and the wall distance `y` to the patches `walls`. Until 0.8.0 a case gives it as
`RANS{KOmegaLKE}(Tu=0.01, walls=(:wall,))`.
"""
@kwdef struct KOmegaLKE{T,W,D} <: AbstractRANSModel
    Tu::T
    walls::W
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

RANS{KOmegaLKE}(; Tu, walls, wall_distance::AbstractWallDistance=MeshWave()) =
    RANS{KOmegaLKE}(KOmegaLKE(; Tu=float(Tu), walls, wall_distance))

fields(::KOmegaLKE) = (
    k = FieldSpec(ScalarField; bounds=NeighbourAverage()),
    omega = FieldSpec(ScalarField; bounds=NeighbourAverage()),
    kl = FieldSpec(ScalarField; bounds=NeighbourAverage()),
    nut = FieldSpec(ScalarField; solved=false),
    kf = FieldSpec(FaceScalarField; solved=false, output=false, predicted=false),
    omegaf = FieldSpec(FaceScalarField; solved=false, output=false, predicted=false),
    klf = FieldSpec(FaceScalarField; solved=false, output=false, predicted=false),
    nutf = FieldSpec(FaceScalarField; solved=false, output=false),
    y = FieldSpec(ScalarField; solved=false, predicted=false),
)

dependencies(::Type{<:KOmegaLKE}) = (:U, :nu, :nuf, :mdotf)

function setup(model::KOmegaLKE, state)
    (; k, omega, kl, kf, omegaf, nut, nutf, y, mdotf, U, region) = state
    @info "Initialising k-ω LKE model..."
    m = mesh(region)
    Pk, Pω, PkL, Dk, Dω, DkL, CD, νkS, νωS, νkLS = ntuple(_ -> ScalarField(m), 10)
    Ω, γ, normU, divU, S2, ReLambda = ntuple(_ -> ScalarField(m), 6)
    νk, νω, νkL = ntuple(_ -> FaceScalarField(m), 3)
    # raw gradients for the cross-diffusion, bound first: the convection's limited copies read them
    ∇k = bind!(region, grad(k; limited=false, buffer=kf))
    ∇ω = bind!(region, grad(omega; limited=false, buffer=omegaf))
    kl_eqn = Equation(Time(kl) + Divergence(mdotf, kl) - Laplacian(νkL, kl) + Si(DkL, kl) == Source(PkL);
        region, relaxation=Implicit())
    k_eqn = Equation(Time(k) + Divergence(mdotf, k) - Laplacian(νk, k) + Si(Dk, k) == Production(Pk);
        region, relaxation=Implicit())
    ω_eqn = Equation(Time(omega) + Divergence(mdotf, omega) - Laplacian(νω, omega) + Si(Dω, omega) - Si(CD, omega)
        == Source(Pω); region, relaxation=Implicit())
    on_geometry!(region, () -> wall_distance!(model.wall_distance, y, m, model.walls, region.numerics))
    η = model.C1*tanh(model.C2*model.Tu^model.C3 + model.C4)
    (; kl_eqn, k_eqn, ω_eqn, Pk, Pω, PkL, Dk, Dω, DkL, CD, νkS, νωS, νkLS, νk, νω, νkL, Ω, γ, normU, divU, S2,
        ReLambda, η, ∇k, ∇ω, ∇U=bind!(region, grad(U)), nutface=bind!(region, face(nut; bcs=nut, buffer=nutf)))
end

function update!(model::Bound{<:KOmegaLKE})
    (; k, omega, kl, y, kf, omegaf, klf, nu, nuf, region, kl_eqn, k_eqn, ω_eqn, ∇k, ∇ω) = model
    (; Pk, Pω, PkL, Dk, Dω, DkL, CD, νkS, νωS, νkLS, νk, νω, νkL, Ω, γ, normU, divU, S2, ReLambda, η) = model
    (; Ccrit, Comega1, Comega2, Cmu, Cv, sigma_k, sigma_d, sigma_kl, sigma_omega) = model.params
    (; boundary_cellsID) = mesh(region)
    flow_state!(model)

    # intermittency γ and the kl equation
    foreach_cell(γ) do i
        nu_i = nu[i]
        y_i = y[i]
        kl_i = kl[i]
        S2_val = S2[i]
        ReLambda_val = ReLambda[i]
        ReUpsilon = sqrt(sqrt(2.0 * nu_i^2 * kl_i / (y_i^2))) * y_i / nu_i
        nutL1 = η * kl_i * sqrt(S2_val) * ReUpsilon^(-1.30) * ReLambda_val^0.5 / max(S2_val, (normU[i]/y_i)^2)
        ReL = min(kl_i / max(min(nu_i, nutL1), 1e-15) / max(Ω[i], 1e-15), 5000.0)
        γ[i] = min(ReL^2, Ccrit) / Ccrit
        PkL[i] = sqrt(S2_val) * η * kl_i * ReUpsilon^(-1.30) * ReLambda_val^0.5
        DkL[i] = 2.0 * nu_i / (y_i^2)
        νkLS[i] = nu_i + sigma_kl * sqrt(kl_i) * y_i
    end
    interpolate!(νkL, νkLS)
    # boundary faces take the boundary values of kl, k and omega (γ from the owner cell), not the nut boundary
    # conditions: a low-Re wall has nut = 0, which would remove the viscous wall flux
    correct_boundaries!(klf, kl, region)
    foreach_face(boundary_cellsID) do fID
        νkL[fID] = nuf[fID] + sigma_kl * sqrt(max(klf[fID], 0.0)) * y[boundary_cellsID[fID]]
    end
    solve!(kl_eqn)

    grad!(∇ω)
    grad!(∇k)
    ∇kr, ∇ωr = ∇k.result, ∇ω.result
    foreach_cell(omega) do i
        omega_i = omega[i]
        safe_omega = max(omega_i, 1e-15)
        Pω[i] = Comega1 * Pk[i] # production
        Pω[i] -= (2.0/3.0) * Comega1 * divU[i] * omega_i # destruction
        Dω[i] = Comega2 * omega_i
        νωS[i] = nu[i] + sigma_omega * γ[i] * (k[i] / safe_omega) # Medina et al. 2018, Eq. 23
        CD[i] = max((sigma_d / (safe_omega^2)) * (∇kr[i]⋅∇ωr[i]), 0.0) # cross-diffusion
    end
    interpolate!(νω, νωS)
    correct_boundaries!(kf, k, region)
    correct_boundaries!(omegaf, omega, region)
    foreach_face(boundary_cellsID) do fID
        νω[fID] = nuf[fID] + sigma_omega * γ[boundary_cellsID[fID]] * max(kf[fID], 0.0) / max(omegaf[fID], 1e-15)
    end
    solve!(ω_eqn)

    foreach_cell(k) do i
        omega_i = omega[i]
        gamma_val = γ[i]
        safe_omega = max(omega_i, 1e-15)
        safe_k = max(k[i], 1e-15)
        fv = 1.0 - exp(-sqrt(safe_k / (max(nu[i], 1e-15) * safe_omega)) / Cv)
        Pk_unlimited = fv * (safe_k / safe_omega) * Pk[i] * gamma_val
        Pk[i] = min(Pk_unlimited, 20.0 * Cmu * safe_k * omega_i) - (2.0/3.0) * divU[i] * k[i]
        Dk[i] = Cmu * gamma_val * omega_i
        νkS[i] = nu[i] + sigma_k * gamma_val * (safe_k / safe_omega) # Medina et al. 2018, Eq. 22
    end
    interpolate!(νk, νkS)
    correct_boundaries!(omegaf, omega, region) # omega was just solved
    foreach_face(boundary_cellsID) do fID
        νk[fID] = nuf[fID] + sigma_k * γ[boundary_cellsID[fID]] * max(kf[fID], 0.0) / max(omegaf[fID], 1e-15)
    end
    solve!(k_eqn)
    eddy_viscosity!(model)
end

derived!(model::Bound{<:KOmegaLKE}) = (flow_state!(model); eddy_viscosity!(model))

# strain rate, vorticity, production and velocity magnitude of the current velocity
function flow_state!(model::Bound{<:KOmegaLKE})
    (; U, y, nu, ∇U, Ω, normU, divU, S2, ReLambda, Pk) = model
    ∇Ur = ∇U.result
    kMin = eps()
    foreach_cell(Ω) do i
        g = ∇Ur[i]
        divU_val = tr(g)
        divU[i] = divU_val
        S_dev = 0.5*(g + g') - divU_val/3*I # dev(symm(∇U))
        S2[i] = 2.0 * sum(S_dev.^2)
        Ω[i] = sqrt(2.0 * sum((0.5*(g - g')).^2)) # √2 |skew(∇U)|
        # g .* 2*S_dev parses as (g .* 2)*S_dev, a matrix product; the double contraction needs the brackets
        Pk[i] = 2.0*sum(g .* S_dev)
        u = U[i]
        normU[i] = sqrt(u[1]^2 + u[2]^2 + u[3]^2)
        ReLambda[i] = max(normU[i], sqrt(kMin)) * y[i] / nu[i]
    end
end

# laminar plus turbulent eddy viscosity from k, omega and kl
function eddy_viscosity!(model::Bound{<:KOmegaLKE})
    (; k, omega, kl, nut, nutf, y, nu, Ω, normU, S2, ReLambda, η, region) = model
    (; CSS) = model.params
    foreach_cell(nut) do i
        kl_i = kl[i]
        nu_i = nu[i]
        y_i = y[i]
        S2_val = S2[i]
        ReUpsilon = sqrt(sqrt(2.0 * nu_i^2 * kl_i / (y_i^2))) * y_i / nu_i
        PkL_val = sqrt(S2_val) * η * kl_i * ReUpsilon^(-1.30) * ReLambda[i]^0.5
        nuL = PkL_val / max(S2_val, (normU[i]/y_i)^2)
        fSS = exp(-(CSS * nu_i * Ω[i] / max(k[i], 1e-15))^2)
        nut[i] = fSS * (max(k[i], 1e-15) / max(omega[i], 1e-15)) + nuL
    end
    interpolate!(model.nutface)
end
