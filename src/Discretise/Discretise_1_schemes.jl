export face_coeffs, cell_coeffs, nonorthogonal_flux
export ddt_diagonal, ddt_source, keeps_rate, new_volume, old_volume
export face_weights, face_correction, has_correction, requires, reconstruct, CellGradient, face_value, check_scheme

# NEW SECTION: what a term gives the row of a cell
# face_coeffs(term, face, P, N, gDiff) -> (a_P, a_N, b): the flux of the term out of cell P through an interior `face`
# (an `OrientedFace` from P) is a_P φ_P + a_N φ_N - b, b `nothing` without an explicit part
# cell_coeffs(term, cells, P, prev, step, rho_prev) -> (a, b): the term's part of the cell itself is a φ_P - b
# face_flux(term, face, gDiff): the flux through `face` out of its cell P at the current φ, the explicit form of the first

# NEW SECTION: time scheme contract

@doc raw"""
    ddt_diagonal(scheme::TimeScheme, ρ, vol, step::StepData)

Required for every time scheme. The diagonal coefficient of the `Time` term in the row of a
cell, from its `ρ` at the new level, its volume levels `vol` (read with `new_volume(vol)` and
`old_volume(vol, k)`; one value on a fixed mesh) and the step data `step` (`dt`, `dt_prev`, `history`).
"""
function ddt_diagonal end

@doc raw"""
    ddt_source(scheme::TimeScheme, ρφ_olds, rate_old, vol, step::StepData)

Required for every time scheme. The right-hand side of the `Time` term in the row of a cell, from
the tuple of its previous levels `ρφ_olds = (ρⁿφⁿ, ρⁿ⁻¹φⁿ⁻¹, ...)`, `previous_levels(scheme)` long,
and the rate of the step before (`rate_old`, read only by a scheme that `keeps_rate`). Values are
numbers for a scalar unknown and `SVector`s for a vector one.
"""
function ddt_source end

"""
    keeps_rate(scheme::TimeScheme)

`true` when the scheme keeps the rate of the step before: its source is filled once per step and
the assembly reads it (default `false`).
"""
keeps_rate(scheme) = false

contract(::Type{<:TimeScheme}) = (required=(ddt_diagonal, ddt_source), optional=(keeps_rate, previous_levels))

# the cell volume at the new level and k levels back; a fixed mesh keeps one
@inline new_volume(vol::Number) = vol
@inline old_volume(vol::Number, k) = vol

@inline ddt_diagonal(::SteadyState, ρ, vol, step) = zero(new_volume(vol))
@inline ddt_source(::SteadyState, ρφ_olds, rate_old, vol, step) = zero(new_volume(vol))

@inline ddt_diagonal(::Euler, ρ, vol, step) = ρ*(new_volume(vol)/step.dt)
@inline ddt_source(::Euler, ρφ_olds, rate_old, vol, step) = ρφ_olds[1]*(old_volume(vol, 1)/step.dt)

# ∂ρφ/∂t = (a₀ρφⁿ⁺¹ - Σₖ aₖρφₖ)/Δt for a scheme without a rate: the rates (ddt!) combine old levels with these weights
@inline ddt_weights(::Euler, step) = (1, (1,))
@inline function ddt_weights(::BDF2, step)
    T = typeof(step.dt)
    step.history < 2 && return (one(T), (one(T), zero(T))) # first step of a run: backward Euler
    r = step.dt/step.dt_prev
    ((1 + 2r)/(1 + r), (1 + r, -r^2/(1 + r)))
end

# Σₖ aₖxₖ, and its elementwise form over arrays of the levels
@inline old_sum(a::Tuple{Any}, x::Tuple{Any}) = a[1]*x[1]
@inline old_sum(a::Tuple, x::Tuple) = a[1]*x[1] + old_sum(Base.tail(a), Base.tail(x))
struct OldSum{A}
    a::A
end
@inline (s::OldSum)(x...) = old_sum(s.a, x)

# the schemes with weights; grouped as Euler's, so the backward-Euler first step is Euler's to the bit
@inline ddt_diagonal(s::Union{BDF2,CrankNicolson,GeneralizedAlpha,Increment}, ρ, vol, step) = first(ddt_weights(s, step))*ρ*(new_volume(vol)/step.dt)
@inline ddt_source(s::BDF2, ρφ_olds, rate_old, vol, step) = old_sum(last(ddt_weights(s, step)),
    (ρφ_olds[1]*(old_volume(vol, 1)/step.dt), ρφ_olds[2]*(old_volume(vol, 2)/step.dt)))

# TIME: one operator for every scheme; `prev` is the source array of a scheme that keeps a rate
@inline face_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Union{Time,Si}}, face, P, N, gDiff) = (z = zero(eltype(gDiff)); (z, z, nothing))
@inline function cell_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Time}, cells, cID, prev, step, rho_prev)
    s = ddt_scheme(term.type)
    vol = cells.volume[cID]
    ac = ddt_diagonal(s, term.flux[cID], vol, step)
    b = keeps_rate(s) ? prev[cID]*vol : ddt_source(s, _ρφ_olds(prev, rho_prev, cID), nothing, vol, step)
    ac, b
end

@inline ddt_scheme(::Time{T}) where T = ModelFramework._scheme_instance(T)

# the old levels (ρφ)ⁿ, (ρφ)ⁿ⁻¹, ... of a cell from the tuples of old levels of φ and ρ
@inline _ρφ_olds(prev::Tuple, rho_prev::Tuple, cID) = map((ρ, φ) -> ρ[cID]*φ[cID], rho_prev, prev)

# LAPLACIAN

# the explicit flux is evaluated in the owner's orientation, so the two cells of a face add exactly opposite values
@inline function face_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Laplacian}, face, P, N, gDiff)
    fID, ns = getfield(face, :fID), getfield(face, :ns)
    a = term.sign*term.flux[fID]*gDiff[fID]
    -a, a, scaled(-term.sign, scaled(ns, _explicit_sum(term.grad, term, getfield(face, :cells), getfield(face, :faces), fID, ns)))
end
@inline cell_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Union{Laplacian,Divergence}}, cells, cID, prev, step, rho_prev) =
    (z = zero(step.dt); (z, z))

# NEW SECTION: explicit face fluxes of a Laplacian
# `grad` of a bound Laplacian: explicit parts whose face fluxes go to the right-hand side (assembly loop, boundary laws)

# floor on dPN⋅n/|dPN|: past it the correction is clamped, a bounded explicit source in place of the exact gradient
const MIN_PROJECTED_DELTA_RATIO = 0.05

"""
    nonorthogonal_flux(face, cells, grad, coefficient)

Explicit non-orthogonal part of the Laplacian flux of an interior face out of its owner cell,
`coefficient·A·(∇φ)_f⋅(n - d/(n⋅d))`, with `(∇φ)_f` the linear interpolation of the cell gradient `grad`.
"""
@inline function nonorthogonal_flux(face, cells, grad, coefficient)
    (; ownerCells, area, normal, weight) = face
    cID1, cID2 = ownerCells
    gradi = weight*grad[cID1] + (one(weight) - weight)*grad[cID2]
    dPN = cells[cID2].centre - cells[cID1].centre
    projected_delta = max(dPN⋅normal, oftype(area, MIN_PROJECTED_DELTA_RATIO)*norm(dPN))
    coefficient*area*reconstruct(gradi, normal - dPN/projected_delta)
end

# the non-orthogonal correction of a Corrected() Laplacian from the cell gradient `grad` of the unknown; `store`
# (a face field or nothing) keeps it per face for the flux correction of a pressure equation
struct NonOrthogonal{G,S}
    grad::G
    store::S
end
Adapt.@adapt_structure NonOrthogonal

# ∇·(μ dev2((∇U)ᵀ)), the explicit rest of a ViscousStress term; `cell` the cell view of μ (nothing: face values)
struct TransposeStress{G,C}
    grad::G
    cell::C
end
Adapt.@adapt_structure TransposeStress


@inline function explicit_flux(p::NonOrthogonal, t, cells, faces, fID, ns)
    v = nonorthogonal_flux(faces[fID], cells, p.grad, t.flux[fID])
    ns > 0 && store_face_correction!(p.store, fID, v)
    v
end

# the interpolated product of the cell view and the tensor: a large neighbour viscosity must not multiply the
# steep gradient of a thin near-wall cell
@inline function explicit_flux(p::TransposeStress, t, cells, faces, fID, ns)
    o, n = faces.ownerCells[fID]
    w = faces.weight[fID]
    μT = _stress_product(p.cell, t.flux, fID, o, n, w, dev2(p.grad[o]'), dev2(p.grad[n]'))
    (μT*faces.normal[fID])*faces.area[fID]
end
@inline _stress_product(::Nothing, μf, fID, o, n, w, To, Tn) = μf[fID]*(w*To + (one(w) - w)*Tn)
@inline _stress_product(μc, μf, fID, o, n, w, To, Tn) = w*oftype(w, μc[o])*To + (one(w) - w)*oftype(w, μc[n])*Tn

# NEW SECTION: tensor diffusivity
# ∇·(K∇φ), K a symmetric face tensor: the matrix takes the normal diffusivity n·K·n as a scalar Laplacian, the
# cross diffusion (K n - (n·K·n) n)·(∇φ)_f A goes to the right-hand side

"""
    NormalDiffusivity(K, normals)

`n·K·n` of the face tensor `K` at each face, the scalar coefficient a tensor Laplacian puts in the matrix.
"""
struct NormalDiffusivity{K,N} <: AbstractScalarField
    K::K
    normals::N
end
Adapt.@adapt_structure NormalDiffusivity
Base.@propagate_inbounds Base.getindex(d::NormalDiffusivity, i::Integer) = (n = d.normals[i]; n⋅(d.K[i]*n))
Base.length(d::NormalDiffusivity) = length(d.normals)

# the explicit cross diffusion of a tensor Laplacian, from the cell gradient `grad` of the unknown
struct CrossDiffusion{K,G}
    K::K
    grad::G
end
Adapt.@adapt_structure CrossDiffusion
@inline cross_diffusion(K, n, ∇φ, area) = (Kn = K*n; reconstruct(∇φ, Kn - (n⋅Kn)*n)*area)

@inline function explicit_flux(p::CrossDiffusion, t, cells, faces, fID, ns)
    o, n = faces.ownerCells[fID]
    w = faces.weight[fID]
    cross_diffusion(p.K[fID], faces.normal[fID], w*p.grad[o] + (one(w) - w)*p.grad[n], faces.area[fID])
end

@inline store_face_correction!(::Nothing, fID, value) = nothing
@inline store_face_correction!(store, fID, value) = (@inbounds store[fID] = value; nothing)

# the explicit flux of a Laplacian's parts at a face (`nothing`: none); interior and boundary faces by arity
@inline _explicit_sum(::Union{Nothing,Tuple{}}, args...) = nothing
@inline _explicit_sum(parts::Tuple, args...) =
    _add_flux(explicit_flux(first(parts), args...), _explicit_sum(Base.tail(parts), args...))
# the explicit flux of a Laplacian's parts as its last assembly gave it (a stored non-orthogonal correction is read
# back: recomputed in another kernel it may round differently), for the face flux of the solved equation
@inline assembled_flux(p::NonOrthogonal{G,Nothing}, t, cells, faces, fID) where G = explicit_flux(p, t, cells, faces, fID, 0)
@inline assembled_flux(p::NonOrthogonal, t, cells, faces, fID) = @inbounds p.store[fID]
@inline assembled_flux(p, t, cells, faces, fID) = explicit_flux(p, t, cells, faces, fID, 0)
@inline _assembled_sum(::Union{Nothing,Tuple{}}, args...) = nothing
@inline _assembled_sum(parts::Tuple, args...) =
    _add_flux(assembled_flux(first(parts), args...), _assembled_sum(Base.tail(parts), args...))
@inline _add_flux(a, b) = a + b
@inline _add_flux(a, ::Nothing) = a
@inline _add_flux(::Nothing, b) = b
@inline _add_flux(::Nothing, ::Nothing) = nothing
@inline _add_flux(a::Tuple, b::Tuple) = map(_add_flux, a, b) # of a state, quantity by quantity
@inline scaled(a, ::Nothing) = nothing
@inline scaled(a, v) = a*v
@inline scaled(a, F::Tuple) = map(f -> a*f, F)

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

contract(::Type{<:ConvectionScheme}) = (required=(face_weights,), optional=(face_correction, has_correction, requires))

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
@inline _face_property(f, ::Val{:id}) = _field(f, :fID)
@inline _face_property(f, ::Val{:P}) = _owner(f)
@inline _face_property(f, ::Val{:N}) = _other(f)
@inline _face_property(f, ::Val{:delta}) = _field(f, :faces).delta[_field(f, :fID)]
@inline _face_property(f, ::Val{:e}) = _field(f, :ns)*_field(f, :faces).e[_field(f, :fID)]

# a face pair seen from the owning face's cell P (face fID) as an interior face to the cell across N, moved back by
# `transform`: the properties of `OrientedFace`, with the weight defined as for an interior face
struct ConnectionFace{FS,CS,I,C,T}
    faces::FS
    cells::CS
    fID::I
    partner::I
    P::C
    N::C
    transform::T
end
@inline Base.getproperty(f::ConnectionFace, s::Symbol) = _pair_property(f, Val(s))
@inline _centre_N(f) = getfield(f, :cells).centre[getfield(f, :N)] - getfield(f, :transform).distance
@inline _face_centre(f) = getfield(f, :faces).centre[getfield(f, :fID)]
@inline _centre_P(f) = getfield(f, :cells).centre[getfield(f, :P)]
@inline _normal(f) = getfield(f, :faces).normal[getfield(f, :fID)]
@inline _pair_property(f, ::Val{:dP}) = _face_centre(f) - _centre_P(f)
@inline _pair_property(f, ::Val{:dN}) = _face_centre(f) - _centre_N(f)
@inline _pair_property(f, ::Val{:dPN}) = _centre_N(f) - _centre_P(f)
@inline _pair_property(f, ::Val{:normal}) = _normal(f)
@inline _pair_property(f, ::Val{:area}) = getfield(f, :faces).area[getfield(f, :fID)]
# no getproperty inside: nested getproperty calls defeat GPU inference
@inline _pair_property(f, ::Val{:weight}) =
    weight_delta_e(_face_centre(f) - _centre_P(f), _face_centre(f) - _centre_N(f), _centre_N(f) - _centre_P(f), _normal(f))[1]
@inline _pair_property(f, ::Val{:shift}) = getfield(f, :transform).distance
@inline _pair_property(f, ::Val{:id}) = getfield(f, :fID)
@inline _pair_property(f, ::Val{:partner}) = getfield(f, :partner)
@inline _pair_property(f, ::Val{:P}) = getfield(f, :P)
@inline _pair_property(f, ::Val{:N}) = getfield(f, :N)
@inline _pair_property(f, ::Val{:delta}) = norm(_centre_N(f) - _centre_P(f))
# as the coefficients of a pair take it (`connection_distance`), so that a face jump balances the pressure term
@inline _pair_property(f, ::Val{:e}) = getfield(f, :faces).e[getfield(f, :fID)]

# false on a boundary face; the two cells of a pair may be one cell (a mesh one cell wide)
@inline joins_cells(face::OrientedFace) = face.P != face.N
@inline joins_cells(::ConnectionFace) = true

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


@inline function face_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Divergence}, face, P, N, gDiff)
    s = term.type.scheme
    flux = term.flux[getfield(face, :fID)]*getfield(face, :ns)
    ϕ = term.sign*flux
    wP, wN = face_weights(s, face, flux)
    b = has_correction(s) ? -ϕ*face_correction(s, face, flux, CellPair(term.phi, term.grad, P, N)) : nothing
    ϕ*wP - (bounded(s) ? ϕ : zero(ϕ)), ϕ*wN, b
end

# Γ_f A_f ∂φ/∂n out of the owner of an interior face, the difference of the two cells and the explicit parts
@inline function face_flux(term::Operator{<:Any,<:Any,<:Any,<:Laplacian}, face::OrientedFace, gDiff)
    fID, cells, faces = getfield(face, :fID), getfield(face, :cells), getfield(face, :faces)
    o, n = faces.ownerCells[fID]
    term.sign*_add_flux(term.flux[fID]*gDiff[fID]*(term.phi[n] - term.phi[o]), _explicit_sum(term.grad, term, cells, faces, fID, 0))
end
@inline face_flux(term::Operator{<:Any,<:Any,<:Any,<:Union{Time,Si}}, face, gDiff) = nothing

# the face flux times the scheme's face value, out of the cell P that owns the face (or the owning side of a pair);
# the diagonal part of a bounded scheme belongs to a cell, not to its faces
@inline function face_flux(term::Operator{<:Any,<:Any,<:Any,<:Divergence}, face, gDiff)
    s = matrix_scheme(term.type.scheme, face)
    flux = term.flux[face.id]
    ϕ = term.sign*flux
    wP, wN = face_weights(s, face, flux)
    c = CellPair(term.phi, term.grad, face.P, face.N)
    _add_flux((ϕ*wP)*c.φ_owner + (ϕ*wN)*c.φ_neighbour, has_correction(s) ? ϕ*face_correction(s, face, flux, c) : nothing)
end

# a deferred term gives its flux and cell part at the current values, a φ - b evaluated, to the right-hand side
@inline function face_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Deferred}, face, P, N, gDiff)
    aP, aN, b = face_coeffs(unmarked(term), face, P, N, gDiff)
    zero(aP), zero(aN), _add_flux(-(aP*term.phi[P] + aN*term.phi[N]), b)
end
@inline function cell_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Deferred}, cells, cID, prev, step, rho_prev)
    a, b = cell_coeffs(unmarked(term), cells, cID, prev, step, rho_prev)
    zero(a), b .- a*term.phi[cID]
end

"""
    check_scheme(scheme::ConvectionScheme)

Throws an `ArgumentError` naming the method a convection scheme is missing. Run when a
`Divergence` term is built, so a missing method is reported before any kernel runs.
"""
function check_scheme(s::ConvectionScheme)
    S = typeof(s)
    hasmethod(face_weights, Tuple{S,Any,Any}) || throw(ArgumentError(
        "$S has no `face_weights(::$S, face, flux) -> (wP, wN)`: every convection scheme defines it"))
    has_correction(s) && !hasmethod(face_correction, Tuple{S,Any,Any,Any}) && throw(ArgumentError(
        "$S has `has_correction(::$S) = true` but no `face_correction(::$S, face, flux, c)`"))
    all(r -> r isa CellGradient, requires(s)) || throw(ArgumentError(
        "$S: `requires` returns $(requires(s)); the supported requirement is `CellGradient()`"))
    nothing
end

"""
    face_value(scheme::ConvectionScheme, face, flux, c)

The face value of `scheme` for explicit use: ``w_P \\phi_P + w_N \\phi_N`` plus the correction. The
`Bounded` diagonal term is not part of it. With no flux through the face it is the mean of the
values for a vanishing flux out of and into `P`, so it does not depend on the face orientation.
"""
@inline face_value(s::ConvectionScheme, face, flux, c) = iszero(flux) ?
    (_face_value(s, face, floatmin(flux), c) + _face_value(s, face, -floatmin(flux), c))/2 : _face_value(s, face, flux, c)
@inline face_value(s::ConvectionScheme, face, flux::Nothing, c) = _face_value(s, face, flux, c)

@inline function _face_value(s, face, flux, c)
    wP, wN = face_weights(s, face, flux)
    v = wP*c.φ_owner + wN*c.φ_neighbour
    has_correction(s) ? v + face_correction(s, face, flux, c) : v
end

Divergence(s::ConvectionScheme, flux, phi, grad::AbstractField) = (check_scheme(s);
    isempty(requires(s)) ? Divergence(s, flux, phi) : Operator(flux, phi, 1, Divergence(s), grad))

function Divergence(s::ConvectionScheme, flux, phi)
    check_scheme(s)
    isempty(requires(s)) || throw(ArgumentError("$(typeof(s)) requires the cell gradient of the convected " *
        "field: write the term as Divergence(flux, φ) in an Equation, which binds it, or pass the gradient"))
    Operator(flux, phi, 1, Divergence(s))
end

# the orthogonal part for both schemes: the equation adds the correction of `Corrected()`
Laplacian(::DiffusionScheme, flux, phi) = Laplacian{Linear}(flux, phi)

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

# upwind and downwind values and the change of φ over dPN from the upwind cell towards the downwind one
@inline _upwind_downwind(face, flux, c) = flux >= zero(flux) ?
    (c.φ_owner, c.φ_neighbour, reconstruct(c.∇φ_owner, face.dPN)) :
    (c.φ_neighbour, c.φ_owner, reconstruct(c.∇φ_neighbour, -face.dPN))

@doc raw"""
    limiter_value(limiter::FluxLimiter, r)

The limiter function ``\psi(r)`` of `limiter`.
"""
@inline limiter_value(::VanLeer, r) = (r + abs(r))/(one(r) + abs(r))
@inline limiter_value(::MinMod, r) = max(zero(r), min(one(r), r))
@inline limiter_value(::Superbee, r) = max(zero(r), min(2*r, one(r)), min(r, 2*one(r)))

# TVD: upwind matrix, the limited share ψ(r)/2 of φD - φU as the correction
@inline face_weights(::TVD, face, flux) = face_weights(Upwind(), face, flux)
requires(::TVD) = (CellGradient(),)
has_correction(::TVD) = true
@inline face_correction(s::TVD, face, flux, c) = ((φU, φD, g) = _upwind_downwind(face, flux, c); _tvd(s.limiter, φD - φU, g))
# upwind where Δ vanishes: a uniform region skips the divisions, a tiny Δ gives a non-finite ratio
@inline function _tvd(l, Δ::Number, g)
    iszero(Δ) && return zero(Δ)
    r = 2*g/Δ - one(Δ)
    isfinite(r) ? limiter_value(l, r)*Δ/2 : zero(Δ)
end
@inline _tvd(l, Δ::SVector, g::SVector) = map((Δi, gi) -> _tvd(l, Δi, gi), Δ, g)

# Limited: the face value of the wrapped scheme kept in the TVD region of the upwind cell
requires(l::Limited) = (r = requires(l.scheme); CellGradient() in r ? r : (r..., CellGradient()))
has_correction(::Limited) = true
@inline face_weights(l::Limited, face, flux) = face_weights(l.scheme, face, flux)
@inline function face_correction(l::Limited, face, flux, c)
    s = l.scheme
    wP, wN = face_weights(s, face, flux)
    δ = has_correction(s) ? face_correction(s, face, flux, c) : zero(c.φ_owner)
    φU, φD, g = _upwind_downwind(face, flux, c)
    offset = wP*c.φ_owner + wN*c.φ_neighbour - φU # exactly zero for upwind weights
    _limit_tvd.(offset + δ, g, φD - φU) - offset
end

# LUST: 75 % linear, 25 % upwind
@inline function face_weights(::LUST, face, flux)
    lP, lN = face_weights(Linear(), face, flux)
    uP, uN = face_weights(Upwind(), face, flux)
    a, b = typeof(flux)(0.75), typeof(flux)(0.25)
    (a*lP + b*uP, a*lN + b*uN)
end

# LUSTDC: upwind matrix, 3/4 (linear - upwind) as the correction (see LUSTDC)
@inline face_weights(::LUSTDC, face, flux) = face_weights(Upwind(), face, flux)
has_correction(::LUSTDC) = true
@inline function face_correction(::LUSTDC, face, flux, c)
    φP, φN = c.φ_owner, c.φ_neighbour
    w = face.weight
    typeof(w)(0.75)*(w*φP + (one(w) - w)*φN - (flux >= zero(flux) ? φP : φN))
end

# LUSTLU: LUST matrix, 1/4 of the LinearUpwind reconstruction as the correction (see LUSTLU)
@inline face_weights(::LUSTLU, face, flux) = face_weights(LUST(), face, flux)
requires(::LUSTLU) = (CellGradient(),)
has_correction(::LUSTLU) = true
@inline face_correction(::LUSTLU, face, flux, c) =
    typeof(flux)(0.25)*face_correction(LinearUpwind(), face, flux, c)

# Bounded: the wrapped scheme; `face_coeffs` adds the diagonal term
requires(b::Bounded) = requires(b.scheme)
has_correction(b::Bounded) = has_correction(b.scheme)
@inline face_weights(b::Bounded, face, flux) = face_weights(b.scheme, face, flux)
@inline face_correction(b::Bounded, face, flux, c) = face_correction(b.scheme, face, flux, c)

# IMPLICIT SOURCE
@inline cell_coeffs(term::Operator{<:Any,<:Any,<:Any,Si}, cells, cID, prev, step, rho_prev) =
    implicit_source(term.sign*term.flux[cID]*cells.volume[cID], term.phi, cID)

# D·V of a cell: a number is implicit; on a vector unknown, a vector (per component) or a matrix shares one diagonal
# c = max(0, max diag) and the rest, (cI - D)φ at the current iterate, is explicit: every component's outer iteration
# contracts, exact at convergence (OpenFOAM's porous resistance tensor takes its trace)
@inline implicit_source(d::Number, phi, cID) = (d, zero(d))
@inline implicit_source(d::SVector{3}, phi, cID) = implicit_source(SMatrix{3,3}(Diagonal(d)), phi, cID)
@inline function implicit_source(D::SMatrix{3,3}, phi, cID)
    c = max(zero(eltype(D)), maximum(diag(D)))
    c, (c*I - D)*phi[cID]
end
