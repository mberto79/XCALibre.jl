export VOFPISO

"""
    VOFPISO(; ncorrectors=0, pref=nothing, inner_loops=3, cAlpha=1.0, max_interface_courant=0.5, flux_memory=nothing)

Transient flow of two immiscible phases (`VOF`): the volume fraction as a bounded explicit transport that keeps the interface
sharp, then a PISO step for `U` and `p_rgh` with surface tension. `cAlpha`: compression of the interface;
`max_interface_courant`: the Courant number an `Adaptive` step aims at in the cells of the interface;
`ncorrectors`, `pref`, `inner_loops`, `flux_memory`: as in [`PISO`](@ref).
"""
@kwdef struct VOFPISO{P,T,C,Y<:Union{Nothing,FluxMemory}} <: AbstractAlgorithm
    pref::P = nothing
    inner_loops::Int = 3
    ncorrectors::Int = 0
    cAlpha::T = 1.0
    max_interface_courant::C = 0.5
    flux_memory::Y = nothing
end

accepts(::Type{<:VOFPISO}, flow) = flow isa VOF
default_algorithm(::VOF, ::Transient) = VOFPISO()

# surface tension σκ∇α and the sources `interface_pressure` (Pa) act on the faces, as the pressure does: a cell force
# would drive the light phase
function setup(algorithm::VOFPISO, state)
    (; model, region) = state
    (; alpha, alphaf, phif) = model.flow
    mesh = model.domain
    face() = FaceScalarField(mesh)
    ∇alpha = kept!(bind!(region, grad(alpha; buffer=alphaf)))
    normal = FaceVectorField(mesh) # n̂_f⋅S_f sits in its divergence's face field
    kappaf, ϕ_c = face(), face()
    sources = field_sources(region, :interface_pressure, alpha)
    pressure = isnothing(sources) ? nothing : (; sources, face=face())
    α_eqn = Equation(Time(alpha) + Divergence(phif, alpha; scheme=Bounded(TVD(VanLeer()))) + FaceFlux(ϕ_c, alpha) == 0;
        region, integrator=FEuler(), bounds=FluxCorrected(LocalExtrema(0, 1))) # local extrema, so no isolated α = 1 cell appears
    Δα = FaceJump(alpha, alphaf)
    surface_force = _sum_jumps(params(model.material).sigma*(kappaf*Δα), _pressure_jump(pressure, Δα))
    (; mixture_setup(algorithm, state, α_eqn, ∇alpha; surface_force)..., ϕ_c, ∇alphaf=FaceVectorField(mesh), normal,
        kappa=Div(normal; mesh), kappaf, weight=ScalarField(mesh), pressure)
end
_pressure_jump(::Nothing, Δα) = nothing
_pressure_jump(p, Δα) = (-1)*(p.face*Δα)

courant_criteria(s::Bound{<:VOFPISO}) = (ConvectiveCo(), InterfaceCo(s.model.flow.alpha, s.phif, s.params.max_interface_courant))

function iterate!(solver::Bound{<:VOFPISO})
    (; model, phif, mdotf, ∇alpha, α_eqn) = solver
    grad!(∇alpha)
    compress!(solver)
    advance_alpha!(solver)
    update_models!(solver, AfterPhase()) # the material's mixture of the new alpha first
    derived!(solver)
    ρ1, ρ2 = phase_densities(model.material)
    αϕ = α_eqn.method.fluxes
    @. mdotf = αϕ*(ρ1 - ρ2) + phif*ρ2 # ρ₁ αϕ + ρ₂ (1 - α)ϕ, of the fluxes that moved α
    interface_forces!(solver)
    piso_step!(solver)
end

# NEW SECTION: the interface

# the compression ϕ_c α(1 - α) along the normal of the interface
function compress!((; model, region, params, phif, ∇alpha, ∇alphaf, ϕ_c))
    (; alpha, alphaf) = model.flow
    interpolate!(region, ∇alphaf, ∇alpha.result)
    interpolate!(region, alphaf, alpha, TVD(VanLeer()), phif; grad=∇alpha)
    compression_flux!(model.domain, ϕ_c, ∇alphaf, phif, params.cAlpha)
    @. ϕ_c = ϕ_c*alphaf*(1 - alphaf)
end

# κ = ∇⋅n̂ and the interface pressure on the faces, weighted by |∇α|
function interface_forces!((; model, region, ∇alpha, ∇alphaf, normal, kappa, kappaf, weight, pressure))
    interpolate!(region, ∇alphaf, ∇alpha.result)
    interface_normal!(model.domain, normal, ∇alphaf)
    div!(kappa)
    @. weight = norm(∇alpha)
    interpolate!(region, kappaf, kappa, Weighted(weight))
    interface_pressure!(pressure, region, weight)
end
interface_pressure!(::Nothing, region, weight) = nothing
function interface_pressure!((; sources, face), region, weight)
    coefficients!(sources, region.clock)
    exchange!(region, sources.Su)
    interpolate!(region, face, sources.Su, Weighted(weight))
end

"""
    compression_flux!(mesh, phirf, ∇alphaf, phif, C_alpha)

Anti-diffusive compression face flux:

    phir_f · Sf = min(Cα · |phi_f|/|Sf|, Phi_max) · (nnhatf · Sf)
"""
function compression_flux!(mesh, phirf, ∇alphaf, phif, C_alpha)
    area = mesh.faces.area
    TF = value_type(area)
    phimax = largest(_phi_over_S, mesh, phif.values, area) # limits the compression flux, for stability
    face_term!(mesh, phirf, _compression_flux, ∇alphaf, phif, TF(C_alpha), TF(phimax))
end

@inline _phi_over_S(phi, area) = abs(phi) / (area + eps(typeof(phi)))

@inline function _compression_flux(face, ∇alphaf, phif, C_alpha, phimax)
    area, normal, f = face.area, face.normal, face.id
    compr_speed = min(C_alpha * _phi_over_S(phif[f], area), phimax)
    compr_speed * (interface_normal(∇alphaf[f], face.delta) ⋅ (area * normal))
end

# the interface unit normal ∇α/|∇α|, zero below a noise floor of 1e-8 per cell distance
@inline interface_normal(g, delta) = (m = norm(g); m > typeof(m)(1.0e-8) / delta ? g / m : zero(g))

"""
    interface_normal!(mesh, nhatf_prep, ∇alphaf)

Builds a face-normal unit vector field from the face-interpolated alpha grad.
"""
interface_normal!(mesh, nhatf_prep, ∇alphaf) = face_term!(mesh, nhatf_prep, _nhat, ∇alphaf; partner=identity)

# zero on a boundary face (one cell), as on a face of negligible alpha gradient
@inline _nhat(face, ∇alphaf) = joins_cells(face) ? interface_normal(∇alphaf[face.id], face.delta) : zero(∇alphaf[face.id])

# NEW SECTION: interface Courant number ½Σ|ṁf|/V in cells near the interface, held to max_interface_courant

struct InterfaceCo{A,F,T} <: FluxCourant
    alpha::A
    phif::F
    target::T
end
Adapt.@adapt_structure InterfaceCo

target_courant(c::InterfaceCo, mode) = c.target
@inline face_flux(c::InterfaceCo, fID) = abs(c.phif[fID])
@inline cell_weight(c::InterfaceCo, cID) = nearInterface(c.alpha[cID])

@inline nearInterface(alpha) = ifelse((alpha > 0.01) & (alpha < 0.99), one(alpha), zero(alpha))
