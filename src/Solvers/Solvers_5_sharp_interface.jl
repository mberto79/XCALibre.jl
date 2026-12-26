# NEW SECTION: the interface of a VOF flow

# the interface of a VOF flow: compressed as it moves, with surface tension σκ∇α and the sources `interface_pressure` (Pa), a
# pressure p_s on the first phase at its surface. Both act on the faces with the pressure: a cell force would drive the
# light phase
struct SharpInterface{C,S,G,F,N,K,KF,W,P} <: RelativeMotion
    compression::C # Cα
    sigma::S
    ∇alpha::G
    ∇alphaf::F
    normal::N      # n̂_f⋅S_f sits in kappa's face field
    kappa::K
    kappaf::KF
    weight::W      # |∇α|
    pressure::P    # `nothing` without sources
end
function relative_motion(::VOF, algorithm, state, ∇U, ∇alpha)
    (; model, region) = state
    mesh = model.domain
    normal = FaceVectorField(mesh)
    sources = field_sources(region, :interface_pressure, model.flow.alpha)
    pressure = isnothing(sources) ? nothing : (; sources, face=FaceScalarField(mesh))
    SharpInterface(value_type(mesh)(algorithm.cAlpha), params(model.material).sigma, ∇alpha, FaceVectorField(mesh), normal,
        Div(normal; mesh), FaceScalarField(mesh), ScalarField(mesh), pressure)
end

# local extrema, so no isolated α = 1 cell appears
alpha_bounds(::SharpInterface) = LocalExtrema(0, 1)
force_jump(I::SharpInterface, Δα) = _sum_jumps(I.sigma*(I.kappaf*Δα), _pressure_jump(I.pressure, Δα))
_pressure_jump(::Nothing, Δα) = nothing
_pressure_jump(p, Δα) = (-1)*(p.face*Δα)

update_motion!(I::SharpInterface, solver) = interpolate!(solver.model.domain, I.∇alphaf, I.∇alpha.result)

# the compression ϕ_c α(1 - α) along the normal of the interface
function relative_flux!(ϕ_r, I::SharpInterface, solver)
    (; model, config, mdotf, region) = solver
    (; alpha, alphaf) = model.flow
    interpolate!(model.domain, alphaf, alpha, TVD(VanLeer()), mdotf, config.boundaries.alpha, region.clock.time; grad=I.∇alpha)
    compression_flux!(model.domain, ϕ_r, I.∇alphaf, mdotf, I.compression)
    @. ϕ_r = ϕ_r*alphaf*(1 - alphaf)
end

# ρ₁ αϕ + ρ₂ (1 - α)ϕ, of the fluxes that moved α
function mass_flux!(F, ::SharpInterface, solver)
    ρ1, ρ2 = map(phase -> phase.rho, values(params(solver.model.material).phases))
    αϕ = solver.α_eqn.method.fluxes
    @. F = αϕ*(ρ1 - ρ2) + solver.mdotf*ρ2
end

# κ = ∇⋅n̂ and the interface pressure on the faces, weighted by |∇α|
function phase_forces!(I::SharpInterface, solver)
    (; ∇alpha, ∇alphaf, normal, kappa, kappaf, weight) = I
    mesh = solver.model.domain
    interpolate!(mesh, ∇alphaf, ∇alpha.result)
    interface_normal!(mesh, normal, ∇alphaf)
    div!(kappa)
    G = ∇alpha.result
    foreach_cell(i -> weight[i] = norm(G[i]), weight)
    interpolate_weighted!(mesh, kappaf, kappa, weight)
    interface_pressure!(I.pressure, weight, solver.region.clock, mesh)
end
interface_pressure!(::Nothing, weight, clock, mesh) = nothing
function interface_pressure!((; sources, face), weight, clock, mesh)
    coefficients!(sources, clock)
    exchange!(mesh, sources.Su)
    interpolate_weighted!(mesh, face, sources.Su, weight)
end

"""
    compression_flux!(mesh, phirf, ∇alphaf, mdotf, C_alpha)

Anti-diffusive compression face flux:

    phir_f · Sf = min(Cα · |phi_f|/|Sf|, Phi_max) · (nnhatf · Sf)
"""
function compression_flux!(mesh, phirf, ∇alphaf, mdotf, C_alpha)
    area = mesh.faces.area
    TF = value_type(area)
    # Phi max limits the compression flux for numerical stability; a lazy reduction, nothing allocated
    phimax = global_max(maximum(Broadcast.instantiate(Broadcast.broadcasted(_phi_over_S, mdotf.values, area)); init=zero(TF)), mesh)
    face_term!(mesh, phirf, _compression_flux, ∇alphaf, mdotf, TF(C_alpha), TF(phimax))
end

@inline _phi_over_S(phi, area) = abs(phi) / (area + eps(typeof(phi)))

@inline function _compression_flux(face, ∇alphaf, mdotf, C_alpha, phimax)
    area, normal, f = face.area, face.normal, face.id
    compr_speed = min(C_alpha * _phi_over_S(mdotf[f], area), phimax)
    compr_speed * (interface_normal(∇alphaf[f], face.delta) ⋅ (area * normal))
end

# the interface unit normal ∇α/|∇α|, zero below a noise floor of 1e-8 per cell distance
@inline interface_normal(g, delta) = (m = norm(g); m > typeof(m)(1.0e-8) / delta ? g / m : zero(g))

"""
    interpolate_weighted!(mesh, phif, phi, weight_field)

Weighted face interpolation: `phif[f] = (phi_c1·w_c1 + phi_c2·w_c2) /
(w_c1 + w_c2)`. With `w = |∇alpha|` it preserves kappa_f at interfaces and zeros
it in bulk where kappa is noisy.
"""
function interpolate_weighted!(mesh, phif::FaceScalarField, phi, weight_field::ScalarField)
    face_term!(mesh, phif, _weighted_value, phi, weight_field; partner=identity)
end

@inline function _weighted_value(face, phi, w)
    c1, c2 = face.P, face.N
    w1, w2 = w[c1], w[c2]
    (phi[c1] * w1 + phi[c2] * w2) / (w1 + w2 + eps(typeof(w1)))
end

"""
    interface_normal!(mesh, nhatf_prep, ∇alphaf)

Builds a face-normal unit vector field from the face-interpolated alpha grad.
"""
interface_normal!(mesh, nhatf_prep, ∇alphaf) = face_term!(mesh, nhatf_prep, _nhat, ∇alphaf; partner=identity)

# zero on a boundary face (one cell), as on a face of negligible alpha gradient
@inline _nhat(face, ∇alphaf) = joins_cells(face) ? interface_normal(∇alphaf[face.id], face.delta) : zero(∇alphaf[face.id])
