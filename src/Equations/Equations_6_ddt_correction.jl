# NEW SECTION: old levels and work arrays of ddt_correction!

# what ddt_correction! of a momentum equation reads, made when the equation is bound: the old levels of its
# unknown, of the coefficient of its Time term and of its mass flux (`previous_levels` of the time scheme), work
# arrays and the faces it corrects
struct DdtCorrection{T,U,R,M,F,V,W,S,K,P,O}
    scheme::T
    U0::U       # (old(U, 1), ...)
    rho0::R     # old levels of the Time coefficient
    m0::M       # old mass fluxes: old(flux, k), or (old(face density, k), old(volume flux, k))
    rhof::F     # face density of the corrected volume flux (`nothing`: a mass flux at unit density)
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
    rhof = get(asked, :face_density, nothing)
    volume_flux = get(asked, :volume_flux, nothing)
    m0 = isnothing(volume_flux) ? levels(find_term(Divergence, terms).flux) : tuple.(levels(rhof), levels(volume_flux))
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
    DdtCorrection(s, levels(time_term.phi), levels(time_term.flux), m0, rhof, VectorField(mesh),
        FaceVectorField(mesh), FaceScalarField(mesh), FaceScalarField(mesh), adapt(backend, mask),
        (adapt(backend, parents), adapt(backend, partners)),
        _old_pressure(time_term.type, get(asked, :pressure, nothing), region, mesh, name))
end

_old_pressure(term, pressure, region, mesh, name) = nothing
function _old_pressure(term::Time{CrankNicolson,<:Discretise.CNState}, pressure, region, mesh, name)
    isnothing(pressure) && throw(ArgumentError(
        "equation $name: under Crank-Nicolson ddt_correction needs the pressure, `pressure = (p, ∇p, laplacian)`"))
    p, ∇p, laplacian = pressure
    g = ∇p.result
    p0, g0 = old(region, p), old(region, g)
    # c of the step from the Time operator's levels; dp = pⁿ - pⁿ⁻¹ and dgradp of the cell gradient (as held in ddtⁿ)
    op = (; state=term.state, dp=ScalarField(mesh), dgradp=VectorField(mesh), phi=FaceScalarField(mesh), laplacian)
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
