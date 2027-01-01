export FluxMemory, FullFluxMemory, LimitedFluxMemory, NoFluxMemory

# NEW SECTION: how much of its old flux a face keeps

"""
    FluxMemory

How much of its own old flux each face keeps from one time step to the next, `flux_memory` of `PISO`, `CPISO`, `VOFPISO`
and `Coupled` in a transient run (a steady algorithm keeps none):

- `FullFluxMemory()`: all of it. The steady state a transient run reaches does not depend on the time step, and the
  pressure stays smooth at small steps. In an under-resolved turbulent flow the face flux departs from the cell velocity
  and the large scales lose energy.
- `LimitedFluxMemory()`: less where the old flux and the old cell velocity disagree, by `1 - min(|ṁ - ρU⋅S|/|ṁ|, 1)`.
- `NoFluxMemory()`: none, the old flux is interpolated from the cells. Least dissipative in LES; the result depends on
  the time step, and the pressure may alternate from cell to cell when the step is very small.

By default an LES model takes `NoFluxMemory()` and every other flow `FullFluxMemory()`.
"""
abstract type FluxMemory end
struct FullFluxMemory <: FluxMemory end
struct LimitedFluxMemory <: FluxMemory end
struct NoFluxMemory <: FluxMemory end
Base.broadcastable(m::FluxMemory) = Ref(m)

# θ(a - b), a the face's old flux and b that of the old cell values
@inline flux_correction(::FullFluxMemory, θ, a, b) = θ*(a - b)
@inline flux_correction(::LimitedFluxMemory, θ, a, b) = abs(a - b) < abs(a) ? θ*(1 - abs(a - b)/abs(a))*(a - b) : zero(θ*a)

# NEW SECTION: old levels and work arrays of ddt_correction!

# what ddt_correction! of a momentum equation reads, made at bind: old levels of its unknown, of its Time-term
# coefficient and of its mass flux (`previous_levels` of the scheme), work arrays and the faces it corrects
struct DdtCorrection{T,Y,U,R,M,C,V,W,S,K,P,F,Q}
    scheme::T
    memory::Y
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
    sources::Q  # of a multi-stage scheme: the source arrays of ρU and of the flux at the stage, else nothing
end

_transient(::Nothing) = false
_transient(t) = !(Discretise.ddt_scheme(t.type) isa SteadyState)

_ddt_correction(::Nothing, args...) = nothing
function _ddt_correction(asked::NamedTuple, name, time_term, terms, region, mesh)
    memory = get(asked, :memory, FullFluxMemory())::FluxMemory
    _transient(time_term) && !(memory isa NoFluxMemory) || return nothing
    isnothing(region) && throw(ArgumentError("equation $name: ddt_correction needs `region=`, whose driver keeps the old levels"))
    s = Discretise.ddt_scheme(time_term.type)
    levels(φ) = ntuple(k -> old(region, φ, k), previous_levels(s))
    volume_flux, face_density = get(asked, :volume_flux, nothing), get(asked, :face_density, nothing)
    flux = isnothing(volume_flux) ? find_term(Divergence, terms).flux : volume_flux
    m0 = levels(flux)
    # volume fluxes take the face value of rD·ρᵏ, as H/a_P holds it: rD_f·ρ_f differs (density jumps, compressible flow)
    rhos = levels(time_term.flux)
    coefficients = isnothing(volume_flux) && isnothing(face_density) ? nothing :
        (ScalarField(mesh), rhos, map(_ -> FaceScalarField(mesh), rhos), isnothing(face_density) ? nothing : levels(face_density))
    nb = length(mesh.boundary_cellsID)
    mask = zeros(Bool, length(mesh.faces))
    mask[nb+1:end] .= true
    c = mesh.connections
    mask[Array(c.face)] .= true
    backend = _get_backend(mesh)
    U = time_term.phi
    # wf and phi live inside one call (ddt_coefficients!, ddt_correction!); phiw is read by every corrector
    DdtCorrection(s, memory, levels(U), rhos, m0, coefficients, VectorField(mesh),
        Calculate.face_work(region, U, mesh), FaceScalarField(mesh), Calculate.face_work(region, U.x, mesh), adapt(backend, mask),
        (c.face, c.partner), frame_flux(region), _stage_sources(s, region, name, U, flux, face_density))
end

# the flux as a quantity with a rate of its own beside that of ρU
_stage_sources(s, region, name, U, flux, face_density) = nothing
function _stage_sources(s::MultistageScheme, region, name, U, flux, face_density)
    isnothing(face_density) || isnothing(frame_flux(region)) || throw(ArgumentError("$(nameof(typeof(s))) keeps the rate of the mass " *
        "flux, which in a compressible flow with a rotating zone is relative to a moving density: use BDF2() or GeneralizedAlpha()"))
    source = zero(flux)
    keep_rate!(region, Symbol(name, :_flux_ddt0), flux, ConstantScalar(one(eltype(flux.values))), zero(flux), source; oriented=true)
    (; momentum=only(r.source for r ∈ region.rates if hasproperty(r, :phi) && r.phi === U), flux=source)
end
