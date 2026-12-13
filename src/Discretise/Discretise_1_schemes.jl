export scheme!, scheme_source!, scheme_face_source!, is_second_order
export face_weights, face_correction, has_correction, requires, reconstruct, CellGradient, face_value

#= NOTE:
In source scheme the following indices are used and should be used with care:
cID - Index of the cell outer loop. Use to index "b" 
cIndex - Index of the cell based on sparse matrix. Use to index "nzval_array"
=#

# TIME 

# SteadyState
@inline function scheme!(
    term::Operator{F,P,I,<:Time{SteadyState}}, 
    nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)  where {F,P,I}
    # nothing
    z = zero(eltype(nzval_array))
    z, z
end
@inline scheme_source!(
    term::Operator{F,P,I,<:Time{SteadyState}}, cells, cID, cIndex, prev, runtime, rho_prev)  where {F,P,I} = begin
    z = zero(eltype(cells.volume))
    z, z
end

## Euler
@inline function scheme!(
    term::Operator{F,P,I,<:Time{Euler}}, 
    nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)  where {F,P,I}
    0.0, 0.0 # add types if this approach works
end

@inline scheme_source!(
    term::Operator{F,P,I,<:Time{Euler}}, cells, cID, cIndex, prev, runtime, rho_prev)  where {F,P<:ScalarField,I} = begin
        volume = cells.volume[cID]
        vol_rdt = volume/runtime.dt[1]
        rho = term.flux[cID]
        
        ac = rho * vol_rdt
        b = rho_prev[cID]*prev[cID]*vol_rdt
        return ac, b
end
@inline scheme_source!(
    term::Operator{F,P,I,<:Time{Euler}}, cells, cID, cIndex, prev, runtime, rho_prev)  where {F,P<:VectorField,I} = begin # Special case for U_eqn (rho)
        volume = cells.volume[cID]
        vol_rdt = volume/runtime.dt[1]
        rho = term.flux[cID]
        
        # Increment sparse and b arrays 
        ac = rho * vol_rdt
        b = rho_prev[cID]*prev[cID]*vol_rdt
        return ac, b
end

## Crank-Nicolson: the matrix carries (1 + c)ρV/Δt and the source V·S, with S = (1 + c)ρxⁿ/Δt +
## c ddtⁿ set by `time_level!` (c = ψ, or 0 on the backward-Euler first step); in a kernel the
## operator's state is the 1-element array holding 1 + c
@inline function scheme!(
    term::Operator{F,P,I,<:Time{CrankNicolson}}, 
    nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)  where {F,P,I}
    z = zero(eltype(nzval_array))
    z, z
end
@inline scheme_source!(
    term::Operator{F,P,I,<:Time{CrankNicolson}}, cells, cID, cIndex, prev, runtime, rho_prev
    )  where {F,P,I} = begin
        volume = cells.volume[cID]
        ac = term.type.state[1]*term.flux[cID]*volume/runtime.dt[1]
        b = prev[cID]*volume
        return ac, b
end

# LAPLACIAN

@inline function scheme!(
    term::Operator{F,P,I,Laplacian{Linear}}, 
    nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime
    )  where {F,P,I}

    (; face_gDiff) = term.phi.mesh
    ap = term.sign*term.flux[fID]*face_gDiff[fID]

    # Increment sparse array
    ac = -ap
    an = ap
    return ac, an
end
@inline scheme_source!(
    term::Operator{F,P,I,Laplacian{Linear}}, cells, cID, cIndex, prev, runtime, rho_prev)  where {F,P,I} = begin
    0.0, 0.0
end

# DIVERGENCE

# NEW SECTION: convection scheme contract

"""
    CellGradient()

What a convection scheme `requires` when its face correction reads the cell gradient of the
transported field (`c.∇φ_owner`, `c.∇φ_neighbour`).
"""
struct CellGradient end

@doc raw"""
    face_weights(scheme::ConvectionScheme, face, flux) -> (wP, wN)

Required for every convection scheme. The implicit weights of the cell `P` and its neighbour `N`
in the face value, ``\phi_f = w_P \phi_P + w_N \phi_N``, for the flux `flux` leaving `P`. The matrix
row of `P` gets ``\dot{m} w_P`` on the diagonal and ``\dot{m} w_N`` in column `N`. `face` is seen from
`P`: `face.weight` (linear weight of `P`), `face.dP`, `face.dN` (face centre minus cell centre),
`face.dPN` (``\mathbf{x}_N - \mathbf{x}_P``), `face.normal` (out of `P`), `face.area`.
"""
function face_weights end

@doc raw"""
    face_correction(scheme::ConvectionScheme, face, flux, c)

Explicit (deferred) part of the face value, added to the right-hand side as ``-\dot{m}\,\delta_f``.
Called only when `has_correction(scheme)` is true. `c` gives the cell data on use:
`c.φ_owner`, `c.φ_neighbour`, `c.∇φ_owner`, `c.∇φ_neighbour` (owner is `P`, the cell of the row;
the gradients only if the scheme `requires` a `CellGradient()`).
"""
function face_correction end

"""
    has_correction(scheme::ConvectionScheme)

`true` when the scheme adds `face_correction` to its face value (default `false`).
"""
has_correction(::ConvectionScheme) = false

"""
    requires(scheme::ConvectionScheme)

Tuple of the data the scheme reads beyond the cell values, e.g. `(CellGradient(),)` (default `()`).
"""
requires(::ConvectionScheme) = ()

"""
    reconstruct(∇φ, d)

The change of `φ` over the vector `d` from the gradient `∇φ`: `∇φ⋅d` for a scalar, `∇φ*d` for a vector.
"""
@inline reconstruct(grad::SVector, d) = grad⋅d
@inline reconstruct(grad::SMatrix, d) = grad*d

# face geometry seen from cell P, the cell of the matrix row (ns = +1 when P owns the face); read on use
struct OrientedFace{FS,CS,I,S}
    faces::FS
    cells::CS
    fID::I
    ns::S
end
@inline Base.getproperty(f::OrientedFace, s::Symbol) = _face_property(f, Val(s))
@inline _field(f, s) = getfield(f, s)
@inline _owner(f) = (c = _field(f, :faces).ownerCells[_field(f, :fID)]; signbit(_field(f, :ns)) ? c[2] : c[1])
@inline _other(f) = (c = _field(f, :faces).ownerCells[_field(f, :fID)]; signbit(_field(f, :ns)) ? c[1] : c[2])
@inline _face_property(f, ::Val{:weight}) =
    (w = _field(f, :faces).weight[_field(f, :fID)]; signbit(_field(f, :ns)) ? one(w) - w : w)
@inline _face_property(f, ::Val{:dP}) = _field(f, :faces).centre[_field(f, :fID)] - _field(f, :cells).centre[_owner(f)]
@inline _face_property(f, ::Val{:dN}) = _field(f, :faces).centre[_field(f, :fID)] - _field(f, :cells).centre[_other(f)]
@inline _face_property(f, ::Val{:dPN}) = _field(f, :cells).centre[_other(f)] - _field(f, :cells).centre[_owner(f)]
@inline _face_property(f, ::Val{:normal}) = _field(f, :ns)*_field(f, :faces).normal[_field(f, :fID)]
@inline _face_property(f, ::Val{:area}) = _field(f, :faces).area[_field(f, :fID)]

# cell values of P (owner) and N (neighbour), loaded when read
struct CellPair{PH,G,IP,IN}
    φ::PH
    ∇φ::G
    P::IP
    N::IN
end
@inline Base.getproperty(c::CellPair, s::Symbol) = _cell_property(c, Val(s))
@inline _cell_property(c, ::Val{:φ_owner}) = getfield(c, :φ)[getfield(c, :P)]
@inline _cell_property(c, ::Val{:φ_neighbour}) = getfield(c, :φ)[getfield(c, :N)]
@inline _cell_property(c, ::Val{:∇φ_owner}) = getfield(c, :∇φ)[getfield(c, :P)]
@inline _cell_property(c, ::Val{:∇φ_neighbour}) = getfield(c, :∇φ)[getfield(c, :N)]

# the correction runs only when the gradient it requires was given (otherwise the scheme reduces to its weights)
# (convection schemes are singletons, so the type gives the scheme)
_corrects(s, ::Type{G}) where G = has_correction(s) && (isempty(requires(s)) || G <: AbstractField)

@inline function scheme!(
    term::Operator{F,P,I,Divergence{S}},
    nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime
    ) where {F,P,I,S<:ConvectionScheme}
    s = term.type.scheme
    flux = term.flux[fID]*ns
    ϕ = term.sign*flux
    wP, wN = face_weights(s, OrientedFace(faces, cells, fID, ns), flux)
    return ϕ*wP - (bounded(s) ? ϕ : zero(ϕ)), ϕ*wN
end

@inline scheme_source!(
    term::Operator{F,P,I,Divergence{S}}, cells, cID, cIndex, prev, runtime, rho_prev
    ) where {F,P,I,S<:ConvectionScheme} = (0.0, 0.0)

# explicit contribution of an internal face (fID) of cell cID to the right-hand side; only operators
# for which `has_face_source` holds are visited, all others compile to the original code
has_face_source(::Type{<:Operator}) = false
has_face_source(::Type{<:Operator{F,P,I,Divergence{S},G}}) where {F,P,I,S<:ConvectionScheme,G} =
    _corrects(S.instance, G)

@inline function scheme_face_source!(
    term::Operator{F,P,I,Divergence{S}}, cells, faces, cID, nID, ns, fID
    ) where {F,P,I,S<:ConvectionScheme}
    s = term.type.scheme
    flux = term.flux[fID]*ns
    ϕ = term.sign*flux
    c = CellPair(term.phi, term.grad, cID, nID)
    return -ϕ*face_correction(s, OrientedFace(faces, cells, fID, ns), flux, c)
end

"""
    face_value(scheme::ConvectionScheme, face, flux, c)

The face value of `scheme` for explicit use: ``w_P \\phi_P + w_N \\phi_N`` plus the correction. The
`Bounded` diagonal term is not part of it.
"""
@inline function face_value(s::ConvectionScheme, face, flux, c)
    wP, wN = face_weights(s, face, flux)
    v = wP*c.φ_owner + wN*c.φ_neighbour
    has_correction(s) ? v + face_correction(s, face, flux, c) : v
end

Divergence(s::ConvectionScheme, flux, phi, grad) =
    isempty(requires(s)) ? Divergence(s, flux, phi) : Operator(flux, phi, 1, Divergence(s), grad)

function Divergence(s::ConvectionScheme, flux, phi)
    isempty(requires(s)) ||
        @warn "Divergence{$(typeof(s))} built without the gradient it requires: its face correction is dropped" maxlog=1
    Operator(flux, phi, 1, Divergence(s))
end

# the orthogonal part for both schemes: the correction passes are set by `ncorrectors` in `run!`, and the
# boundary conditions dispatch on `Laplacian{Linear}`
Laplacian(::DiffusionScheme, flux, phi) = Laplacian{Linear}(flux, phi)

# boundary faces of the deferred-correction schemes take these schemes' coefficients
@inline _upwind(term::Operator) = Operator(term.flux, term.phi, term.sign, Divergence{Upwind}())
@inline _lust(term::Operator) = Operator(term.flux, term.phi, term.sign, Divergence{LUST}())
const SecondOrderUpwind = Union{LinearUpwind,LimitedLinearUpwind}

# true for schemes whose face values need the gradient of the transported field
is_second_order(s::ConvectionScheme) = !isempty(requires(s))
is_second_order(::Type{S}) where S<:ConvectionScheme = is_second_order(S())

# keep the correction within the TVD region, 0 ≤ δ/Δ ≤ min(r, 1), r = 2g/Δ - 1, so that the
# face value lies between the upwind and downwind values and local extrema fall back to upwind
@inline function _limit_tvd(δ, g, Δ)
    z = zero(δ)
    iszero(Δ) && return z
    r = 2*g/Δ - one(δ)
    r > z ? Δ*clamp(δ/Δ, z, min(r, one(δ))) : z
end

# Upwind
@inline face_weights(::Upwind, face, flux) =
    ifelse(flux >= zero(flux), (one(flux), zero(flux)), (zero(flux), one(flux)))

# Linear
@inline face_weights(::Linear, face, flux) = (w = face.weight; (w, one(w) - w))

# LinearUpwind: upwind matrix, the upwind-cell reconstruction as the correction
@inline face_weights(::LinearUpwind, face, flux) = face_weights(Upwind(), face, flux)
requires(::LinearUpwind) = (CellGradient(),)
has_correction(::LinearUpwind) = true
@inline face_correction(::LinearUpwind, face, flux, c) =
    flux >= zero(flux) ? reconstruct(c.∇φ_owner, face.dP) : reconstruct(c.∇φ_neighbour, face.dN)

# LimitedLinearUpwind: the LinearUpwind correction kept in the TVD region
@inline face_weights(::LimitedLinearUpwind, face, flux) = face_weights(Upwind(), face, flux)
requires(::LimitedLinearUpwind) = (CellGradient(),)
has_correction(::LimitedLinearUpwind) = true
@inline function face_correction(::LimitedLinearUpwind, face, flux, c)
    if flux >= zero(flux)
        g = c.∇φ_owner
        _limit_tvd.(reconstruct(g, face.dP), reconstruct(g, face.dPN), c.φ_neighbour - c.φ_owner)
    else
        g = c.∇φ_neighbour
        _limit_tvd.(reconstruct(g, face.dN), reconstruct(g, -face.dPN), c.φ_owner - c.φ_neighbour)
    end
end

# Bounded: the wrapped scheme; the diagonal term is added by scheme!
requires(b::Bounded) = requires(b.scheme)
has_correction(b::Bounded) = has_correction(b.scheme)
@inline face_weights(b::Bounded, face, flux) = face_weights(b.scheme, face, flux)
@inline face_correction(b::Bounded, face, flux, c) = face_correction(b.scheme, face, flux, c)

# LUST
@inline function scheme!(
    term::Operator{F,P,I,Divergence{LUST}}, 
    nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime
    )  where {F,P,I}
    
    w = faces.weight[fID]
    signbit(ns) ? w = one(w) - w : w

    # Calculate link coefficients
    ap = term.sign*(term.flux[fID]*ns)
    acLinear = ap*w 
    anLinear = ap*(one(w) - w)
    z = zero(ap)
    acUpwind = max(ap, z)
    anUpwind = -max(-ap, z)
    three_quarters = typeof(ap)(0.75)
    quarter = typeof(ap)(0.25)
    ac = three_quarters*acLinear + quarter*acUpwind
    an = three_quarters*anLinear + quarter*anUpwind
    return ac, an
end
@inline scheme_source!(
    term::Operator{F,P,I,Divergence{LUST}}, cells, cID, cIndex, prev, runtime, rho_prev) where {F,P,I} = begin
    0.0, 0.0
end

# LUSTDC: upwind matrix, 3/4 (linear - upwind) face value as an explicit source (see LUSTDC)
@inline scheme!(
    term::Operator{F,P,I,Divergence{LUSTDC}},
    nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime
    ) where {F,P,I} = scheme!(
        _upwind(term), nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)

@inline scheme_source!(
    term::Operator{F,P,I,Divergence{LUSTDC}}, cells, cID, cIndex, prev, runtime, rho_prev
    ) where {F,P,I} = begin
    0.0, 0.0
end

@inline function scheme_face_source!(
    term::Operator{F,P,I,Divergence{LUSTDC}}, cells, faces, cID, nID, ns, fID
    ) where {F,P,I}
    flux = term.sign*term.flux[fID]*ns
    w = faces.weight[fID]
    signbit(ns) ? w = one(w) - w : w
    phiP, phiN = term.phi[cID], term.phi[nID]
    phiU = flux > zero(flux) ? phiP : phiN
    return -flux*typeof(w)(0.75)*(w*phiP + (one(w) - w)*phiN - phiU)
end

@inline scheme!(
    term::Operator{F,P,I,Divergence{LUSTLU}},
    nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime
    ) where {F,P,I} = scheme!(
        _lust(term), nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)

@inline scheme_source!(
    term::Operator{F,P,I,Divergence{LUSTLU}}, cells, cID, cIndex, prev, runtime, rho_prev
    ) where {F,P,I} = scheme_source!(_lust(term), cells, cID, cIndex, prev, runtime, rho_prev)

@inline function scheme_face_source!(
    term::Operator{F,P,I,Divergence{LUSTLU}}, cells, faces, cID, nID, ns, fID
    ) where {F,P,I}
    flux = term.sign*term.flux[fID]*ns
    uID = flux > zero(flux) ? cID : nID
    d = faces.centre[fID] - cells.centre[uID]
    return -flux*typeof(flux)(0.25)*reconstruct(term.grad[uID], d)
end

has_face_source(::Type{<:Operator{F,P,I,Divergence{LUSTDC}}}) where {F,P,I} = true
has_face_source(::Type{<:Operator{F,P,I,Divergence{LUSTLU},G}}) where {F,P,I,G<:AbstractField} = true
has_face_source(::Type{<:Operator{F,P,I,Divergence{LUSTLU},Nothing}}) where {F,P,I} = false
Divergence(s::LUSTLU, flux, phi, grad) = Operator(flux, phi, 1, Divergence(s), grad)
Divergence(s::LUSTLU, flux, phi) = begin
    @warn "Divergence{LUSTLU} built without a gradient: this term reduces to LUST" maxlog=1
    Operator(flux, phi, 1, Divergence(s))
end

# Face value of a divergence scheme for an explicitly convected field: flux*value is the face flux the
# scheme's coefficients give (w: owner weight). BoundedUpwind interpolates as Upwind; its extra
# -phi_P*sum(flux) part is a diagonal term, not a face value.
@inline convected_face_value(::Divergence{Linear}, phiP, phiN, w, flux) = w*phiP + (one(w) - w)*phiN

@inline convected_face_value(::Divergence{<:Union{Upwind,BoundedUpwind}}, phiP, phiN, w, flux) =
    flux >= zero(flux) ? phiP : phiN

@inline function convected_face_value(::Divergence{<:Union{LUST,LUSTDC}}, phiP, phiN, w, flux)
    phiUpwind = flux >= zero(flux) ? phiP : phiN
    three_quarters = typeof(w)(0.75)
    quarter = typeof(w)(0.25)
    three_quarters*(w*phiP + (one(w) - w)*phiN) + quarter*phiUpwind
end

# IMPLICIT SOURCE
@inline function scheme!(
    term::Operator{F,P,I,Si}, 
    nzval_array, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime
    )  where {F,P,I}
    z = zero(eltype(nzval_array))
    z, z
end
@inline scheme_source!(
    term::Operator{F,P,I,Si}, cells, cID, cIndex, prev, runtime, rho_prev)  where {F,P,I} = begin
    
    # Retrieve and calculate flux for cell 
    flux = term.sign*term.flux[cID]*cells.volume[cID] # indexed with cID
    ac = flux # indexed with cIndex
    ac, zero(ac)
end
