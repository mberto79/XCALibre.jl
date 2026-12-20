# NEW SECTION: old levels and work arrays of ddt_correction!

# what ddt_correction! of a momentum equation reads, made at bind: old levels of its unknown, of its Time-term
# coefficient and of its mass flux (`previous_levels` of the scheme), work arrays and the faces it corrects
struct DdtCorrection{T,U,R,M,F,C,V,W,S,K,P,O}
    scheme::T
    U0::U       # (old(U, 1), ...)
    rho0::R     # old levels of the Time coefficient
    m0::M       # old fluxes: of the mass flux, or of the volume flux
    rhof::F     # mass flux: face density of θ_f (`nothing`: unit density)
    coefficients::C # volume flux: (rD·ρ, (old(ρ, k)...), the face values of rD·ρᵏ); `nothing` for a mass flux
    w::V        # scratch: rD·Σₖ aₖρᵏUᵏ/Δt
    wf::W
    phiw::S     # flux of the face-interpolated w
    phi::S
    mask::K     # faces corrected: interior and the owning faces of connections
    pairs::P    # (owning, partner) face IDs of the connections; the partner takes -correction
    pold::O     # Crank-Nicolson: change of the old pressure over the step before (`nothing` for other schemes)
end

_transient(::Nothing) = false
_transient(t) = !(Discretise.ddt_scheme(t.type) isa SteadyState)

_ddt_correction(::Nothing, args...) = nothing
function _ddt_correction(asked::NamedTuple, name, time_term, terms, region, mesh, bcs)
    _transient(time_term) || return nothing
    isnothing(region) && throw(ArgumentError("equation $name: ddt_correction needs `region=`, whose driver keeps the old levels"))
    s = Discretise.ddt_scheme(time_term.type)
    levels(φ) = ntuple(k -> old(region, φ, k), previous_levels(s))
    volume_flux = get(asked, :volume_flux, nothing)
    m0 = levels(isnothing(volume_flux) ? find_term(Divergence, terms).flux : volume_flux)
    # a volume flux takes the face value of rD·ρ, as H/a_P holds it: rD_f·ρ_f differs across a density jump
    rhos = levels(time_term.flux)
    coefficients = isnothing(volume_flux) ? nothing : (ScalarField(mesh), rhos, map(_ -> FaceScalarField(mesh), rhos))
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
    DdtCorrection(s, levels(time_term.phi), levels(time_term.flux), m0, get(asked, :face_density, nothing), coefficients, VectorField(mesh),
        FaceVectorField(mesh), FaceScalarField(mesh), FaceScalarField(mesh), adapt(backend, mask),
        (adapt(backend, parents), adapt(backend, partners)),
        _old_pressure(s, get(asked, :pressure, nothing), region, mesh, name))
end

_old_pressure(scheme, pressure, region, mesh, name) = nothing
function _old_pressure(::CrankNicolson, pressure, region, mesh, name)
    isnothing(pressure) && throw(ArgumentError(
        "equation $name: under Crank-Nicolson ddt_correction needs the pressure, `pressure = (p, ∇p, laplacian)`"))
    p, ∇p, laplacian = pressure
    g = ∇p.result
    p0, g0 = old(region, p), old(region, g)
    # c of the step from the clock's history; dp = pⁿ - pⁿ⁻¹ and dgradp of the cell gradient (as held in ddtⁿ)
    op = (; region.clock, dp=ScalarField(mesh), dgradp=VectorField(mesh), phi=FaceScalarField(mesh), laplacian)
    # before the shift, while the old levels hold pⁿ⁻¹ and ∇pⁿ⁻¹
    on_step_start!(region, () -> _pressure_change!(op, p, p0, g, g0))
    op
end

function _pressure_change!(op, p, p0, g, g0)
    dg = op.dgradp
    @. op.dp.values = p.values - p0.values
    @. dg.x.values = g.x.values - g0.x.values
    @. dg.y.values = g.y.values - g0.y.values
    @. dg.z.values = g.z.values - g0.z.values
    nothing
end
