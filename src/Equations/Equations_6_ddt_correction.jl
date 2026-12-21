# NEW SECTION: old levels and work arrays of ddt_correction!

# what ddt_correction! of a momentum equation reads, made at bind: old levels of its unknown, of its Time-term
# coefficient and of its mass flux (`previous_levels` of the scheme), work arrays and the faces it corrects
struct DdtCorrection{T,U,R,M,C,V,W,S,K,P,F}
    scheme::T
    U0::U       # (old(U, 1), ...)
    rho0::R     # old levels of the Time coefficient
    m0::M       # old fluxes: of the mass flux, or of the volume flux
    coefficients::C # (rD·ρ, old(ρ, k)..., face rD·ρᵏ, old face densities of a mass flux); `nothing`: unit density
    w::V        # rD·Σₖ aₖρᵏUᵏ/Δt
    wf::W
    phiw::S     # flux of the face-interpolated w
    phi::S
    mask::K     # faces corrected: interior and the owning faces of connections
    pairs::P    # (owning, partner) face IDs of the connections; the partner takes -correction
    frame::F    # the frame flux the old fluxes are relative to (rotating zones), else nothing
end

_transient(::Nothing) = false
_transient(t) = !(Discretise.ddt_scheme(t.type) isa SteadyState)

_ddt_correction(::Nothing, args...) = nothing
function _ddt_correction(asked::NamedTuple, name, time_term, terms, region, mesh, bcs)
    _transient(time_term) || return nothing
    isnothing(region) && throw(ArgumentError("equation $name: ddt_correction needs `region=`, whose driver keeps the old levels"))
    s = Discretise.ddt_scheme(time_term.type)
    levels(φ) = ntuple(k -> old(region, φ, k), previous_levels(s))
    volume_flux, face_density = get(asked, :volume_flux, nothing), get(asked, :face_density, nothing)
    m0 = levels(isnothing(volume_flux) ? find_term(Divergence, terms).flux : volume_flux)
    # volume fluxes take the face value of rD·ρᵏ, as H/a_P holds it: rD_f·ρ_f differs (density jumps, compressible flow)
    rhos = levels(time_term.flux)
    coefficients = isnothing(volume_flux) && isnothing(face_density) ? nothing :
        (ScalarField(mesh), rhos, map(_ -> FaceScalarField(mesh), rhos), isnothing(face_density) ? nothing : levels(face_density))
    nb = length(mesh.boundary_cellsID)
    mask = zeros(Bool, length(mesh.faces))
    mask[nb+1:end] .= true
    parents, partners = _get_int(mesh)[], _get_int(mesh)[]
    for BC ∈ bcs
        c = connection(BC)
        isnothing(c) && continue
        IDs_range, face_map, _ = c
        mask[IDs_range] .= true
        append!(parents, IDs_range); append!(partners, Array(face_map))
    end
    backend = _get_backend(mesh)
    U = time_term.phi
    # wf and phi live inside one call (ddt_coefficients!, ddt_correction!); phiw is read by every corrector
    DdtCorrection(s, levels(U), rhos, m0, coefficients, VectorField(mesh),
        Calculate.face_work(region, U, mesh), FaceScalarField(mesh), Calculate.face_work(region, U.x, mesh), adapt(backend, mask),
        (adapt(backend, parents), adapt(backend, partners)), frame_flux(region))
end
