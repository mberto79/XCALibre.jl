export face_coeffs, cell_coeffs, nonorthogonal_flux
export face_weights, face_correction, has_correction, requires, reconstruct, CellGradient, face_value, check_scheme

# face_coeffs -> (a_P, a_N, b), the flux out of P through an interior face being a_P φ_P + a_N φ_N - b (b may be `nothing`): the part of the row
# (row_coeffs) and the explicit flux of the face (face_source), one value for the two cells, which the assembly may keep per face
@inline function face_coeffs(term, face, P, N, gDiff)
    aP, aN, b = row_coeffs(term, face, P, N, gDiff)
    aP, aN, _add_flux(b, scaled(orientation(face), face_source(term, from_owner(face))))
end
@inline face_source(term, face) = nothing
# cell_coeffs -> (a, b), the term's part of the cell itself being a φ_P - b
# TIME: one operator for every scheme; `prev` is the source array of a scheme that keeps a rate
@inline row_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Union{Time,Si}}, face, P, N, gDiff) = (z = zero(eltype(gDiff)); (z, z, nothing))
@inline function cell_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Time}, cells, cID, prev, step, rho_prev)
    s = ddt_scheme(term.type)
    vol = cells.volume[cID]
    ac = ddt_diagonal(s, term.flux[cID], vol, step)
    b = keeps_rate(s) ? prev[cID]*vol : ddt_source(s, _ρφ_olds(prev, rho_prev, cID), nothing, vol, step)
    ac, b
end
# of f(φ), linear about the current φ*: f(φ) = f(φ*) + f'(φ*)(φ - φ*)
@inline function cell_coeffs(term::Operator{<:Stored,<:Any,<:Any,<:Time}, cells, cID, prev, step, rho_prev)
    s, f, φ, vol = ddt_scheme(term.type), term.flux.f, term.phi[cID], cells.volume[cID]
    s isa SteadyState && return zero(φ), zero(φ)
    ac = ddt_diagonal(s, slope(f, φ), vol, step)
    ac, ac*φ - ddt_diagonal(s, f(φ), vol, step) + ddt_source(s, _ρφ_olds(prev, rho_prev, cID), nothing, vol, step)
end
# f'(φ) by a difference: it leads to the solution but is not part of it. Forward, as many f end at zero
@inline slope(f, φ) = (h = sqrt(eps(typeof(φ)))*max(abs(φ), one(φ)); (f(φ + h) - f(φ))/h)

@inline ddt_scheme(::Time{T}) where T = ModelFramework._scheme_instance(T)

function check_clock(term, clock)
    isnothing(term) || ddt_scheme(term.type) isa SteadyState || !iszero(clock.dt) || throw(ArgumentError(
        "a $(nameof(typeof(ddt_scheme(term.type)))) Time term needs the clock of the step (its dt is zero): bind the " *
        "equation with `region=` or `clock=`"))
    nothing
end

# the old levels (ρφ)ⁿ, (ρφ)ⁿ⁻¹, ... of a cell from the tuples of old levels of φ and ρ
@inline _ρφ_olds(prev::Tuple, rho_prev::Tuple, cID) = map((ρ, φ) -> _stored(ρ, φ, cID), rho_prev, prev)
@inline _stored(ρ, φ, i) = ρ[i]*φ[i]
@inline _stored(s::Stored, φ, i) = s.f(φ[i])

# LAPLACIAN

@inline function row_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Laplacian}, face, P, N, gDiff)
    a = term.sign*term.flux[getfield(face, :fID)]*conductance(face, gDiff)
    -a, a, nothing
end
@inline face_source(term::Operator{<:Any,<:Any,<:Any,<:Laplacian}, face) = scaled(-term.sign, _explicit_sum(term.grad, term, face, true))
@inline cell_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Union{Laplacian,Divergence,FaceFlux}}, cells, cID, prev, step, rho_prev) =
    (z = zero(step.dt); (z, z))

# NEW SECTION: explicit face fluxes of a Laplacian
# `grad` of a bound Laplacian: explicit parts whose face fluxes go to the right-hand side (assembly loop, boundary laws)

# floor on e⋅n, e = d/|d|: past it the correction is clamped, a bounded explicit source in place of the exact gradient
const MIN_PROJECTED_DELTA_RATIO = 0.05

"""
    nonorthogonal_flux(face, grad, coefficient)

Explicit non-orthogonal part of the Laplacian flux of a face between two cells out of its cell `P`,
`coefficient·A·(∇φ)_f⋅(n - d/(n⋅d))`, with `(∇φ)_f` the linear interpolation of the cell gradient `grad`.
"""
@inline function nonorthogonal_flux(face, grad, coefficient)
    (; area, normal, weight, e) = face
    gradi = mean_gradient(grad, face, weight)
    coefficient*area*reconstruct(gradi, normal - e*inv(max(e⋅normal, oftype(area, MIN_PROJECTED_DELTA_RATIO))))
end
@inline mean_gradient(grad, face, w) = w*grad[face.P] + (one(w) - w)*grad[face.N]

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

# σ⋅n - (2μ + λ)∂u/∂n of a linear elastic solid, μ(∇u + ∇uᵀ) + λ(∇·u)I less the implicit Laplacian of its ElasticStress term
struct ElasticRest{G,L,M}
    grad::G
    λ::L
    μ::M
end
Adapt.@adapt_structure ElasticRest
@inline elastic_rest(G, λ, μ, n) = μ*(G'*n) + λ*tr(G)*n - (μ + λ)*(G*n)

# explicit_flux(part, term, face, assembling): out of `face.P`, `face` seen from its owner
@inline function explicit_flux(p::NonOrthogonal, t, face, assembling)
    v = nonorthogonal_flux(face, p.grad, t.flux[face.id])
    assembling && store_face_correction!(p.store, face, v)
    v
end

# the interpolated product of the cell view and the tensor: a large neighbour viscosity must not multiply the
# steep gradient of a thin near-wall cell
@inline function explicit_flux(p::TransposeStress, t, face, assembling)
    (; id, P, N, normal, area, weight) = face
    μT = _stress_product(p.cell, t.flux, id, P, N, weight, dev2(p.grad[P]'), dev2(p.grad[N]'))
    (μT*normal)*area
end
@inline explicit_flux(p::ElasticRest, t, face, assembling) =
    elastic_rest(mean_gradient(p.grad, face, face.weight), p.λ[face.id], p.μ[face.id], face.normal)*face.area
@inline _stress_product(::Nothing, μf, fID, o, n, w, To, Tn) = μf[fID]*(w*To + (one(w) - w)*Tn)
@inline _stress_product(μc, μf, fID, o, n, w, To, Tn) = (T = eltype(To); w*T(μc[local_index(o)])*To + (one(w) - w)*T(μc[local_index(n)])*Tn)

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

@inline explicit_flux(p::CrossDiffusion, t, face, assembling) =
    cross_diffusion(p.K[face.id], face.normal, mean_gradient(p.grad, face, face.weight), face.area)

@inline store_face_correction!(::Nothing, face, value) = nothing
@inline store_face_correction!(store, face, value) = (@inbounds store[face.id] = value; _store_beyond!(store, face, -value))
@inline _store_beyond!(store, face, value) = nothing

# the explicit flux of a Laplacian's parts at a face (`nothing`: none); interior and boundary faces by arity
@inline _explicit_sum(::Union{Nothing,Tuple{}}, args...) = nothing
@inline _explicit_sum(parts::Tuple, args...) =
    _add_flux(explicit_flux(first(parts), args...), _explicit_sum(Base.tail(parts), args...))
# the explicit flux of a Laplacian's parts as its last assembly gave it (a stored non-orthogonal correction is read
# back: recomputed in another kernel it may round differently), for the face flux of the solved equation
@inline assembled_flux(p::NonOrthogonal{G,Nothing}, t, face) where G = explicit_flux(p, t, face, false)
@inline assembled_flux(p::NonOrthogonal, t, face) = @inbounds p.store[face.id]
@inline assembled_flux(p, t, face) = explicit_flux(p, t, face, false)
@inline _assembled_sum(::Union{Nothing,Tuple{}}, args...) = nothing
@inline _assembled_sum(parts::Tuple, args...) =
    _add_flux(assembled_flux(first(parts), args...), _assembled_sum(Base.tail(parts), args...))
@inline _add_flux(a, b) = a + b
@inline _add_flux(a, ::Nothing) = a
@inline _add_flux(::Nothing, b) = b
@inline _add_flux(::Nothing, ::Nothing) = nothing
@inline _add_flux(a::Tuple, b::Tuple) = map(_add_flux, a, b) # of a state, quantity by quantity

# `acc` taken through `op(acc, term, args...)` of each term; a closure in `foldl` would copy all it captures per face
@inline fold_terms(op, acc, ::Tuple{}, args...) = acc
@inline fold_terms(op, acc, terms::Tuple, args...) =
    fold_terms(op, op(acc, first(terms), args...), Base.tail(terms), args...)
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

The implicit weights of the cell `P` and its neighbour `N` in the face value, required for every
convection scheme: ``\phi_f = w_P \phi_P + w_N \phi_N``, for the flux `flux` leaving `P`. The matrix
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

contract(::Type{<:ConvectionScheme}) = (required=(face_weights,), optional=(face_correction, has_correction, requires, upwind_biased))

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
# from the cell that owns it, so that its two cells take exactly opposite explicit fluxes
@inline from_owner(f::OrientedFace) = OrientedFace(_field(f, :faces), _field(f, :cells), _field(f, :fID), one(_field(f, :ns)))
@inline orientation(f::OrientedFace) = _field(f, :ns)
@inline conductance(f::OrientedFace, gDiff) = gDiff[_field(f, :fID)] # |S_f|/(n⋅d)
@inline conductance(f::NamedTuple, gDiff) = gDiff[f.id]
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
# `transform`: the properties of `OrientedFace`; `N` and `partner` index values in the axes of P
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
@inline from_owner(f::ConnectionFace) = f
@inline orientation(f::ConnectionFace) = Int8(1)
@inline orientation(f::NamedTuple) = f.side
@inline conductance(face) = orthogonal_coefficient(face.normal, face.e, face.area, face.delta)
@inline _store_beyond!(store, face::ConnectionFace, value) = (@inbounds store[face.partner] = value; nothing)
@inline conductance(f::ConnectionFace, gDiff) = conductance(f)
@inline conductance(f::ConnectionFace) = ((_, δ, e) = _weight_delta_e(f); orthogonal_coefficient(_normal(f), e, _area(f), δ))
@inline _centre_N(f) = to_owner(getfield(f, :transform), getfield(f, :cells).centre[getfield(f, :N)])
@inline _face_centre(f) = getfield(f, :faces).centre[getfield(f, :fID)]
@inline _centre_P(f) = getfield(f, :cells).centre[getfield(f, :P)]
@inline _normal(f) = getfield(f, :faces).normal[getfield(f, :fID)]
@inline _area(f) = getfield(f, :faces).area[getfield(f, :fID)]
@inline _across(f, id) = across(id, getfield(f, :transform).rotation')
# no getproperty inside: nested getproperty calls defeat GPU inference
@inline _weight_delta_e(f) =
    weight_delta_e(_face_centre(f) - _centre_P(f), _face_centre(f) - _centre_N(f), _centre_N(f) - _centre_P(f), _normal(f))
@inline _pair_property(f, ::Val{:dP}) = _face_centre(f) - _centre_P(f)
@inline _pair_property(f, ::Val{:dN}) = _face_centre(f) - _centre_N(f)
@inline _pair_property(f, ::Val{:dPN}) = _centre_N(f) - _centre_P(f)
@inline _pair_property(f, ::Val{:normal}) = _normal(f)
@inline _pair_property(f, ::Val{:area}) = _area(f)
@inline _pair_property(f, ::Val{:weight}) = _weight_delta_e(f)[1]
@inline _pair_property(f, ::Val{:delta}) = _weight_delta_e(f)[2]
@inline _pair_property(f, ::Val{:e}) = _weight_delta_e(f)[3]
@inline _pair_property(f, ::Val{:shift}) = displacement(getfield(f, :transform), getfield(f, :cells).centre[getfield(f, :N)])
@inline _pair_property(f, ::Val{:id}) = getfield(f, :fID)
@inline _pair_property(f, ::Val{:partner}) = _across(f, getfield(f, :partner))
@inline _pair_property(f, ::Val{:P}) = getfield(f, :P)
@inline _pair_property(f, ::Val{:N}) = _across(f, getfield(f, :N))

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


@inline function row_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Divergence}, face, P, N, gDiff)
    s = term.type.scheme
    flux = term.flux[getfield(face, :fID)]*orientation(face)
    ϕ = term.sign*flux
    wP, wN = face_weights(s, face, flux)
    ϕ*wP - (bounded(s) ? ϕ : zero(ϕ)), ϕ*wN, nothing
end
@inline function face_source(term::Operator{<:Any,<:Any,<:Any,<:Divergence}, face)
    s, flux = term.type.scheme, term.flux[face.id]
    has_correction(s) ? -(term.sign*flux)*face_correction(s, face, flux, CellPair(term.phi, term.grad, face.P, face.N)) : nothing
end

# Γ_f A_f ∂φ/∂n out of the owner of an interior face, the difference of the two cells and the explicit parts
# face_flux: the flux through a face out of its cell P at the current φ, the explicit form of the first
@inline face_flux(term::Operator{<:Any,<:Any,<:Any,<:Laplacian}, face, gDiff) = term.sign*_add_flux(
    term.flux[face.id]*conductance(face, gDiff)*(term.phi[face.N] - term.phi[face.P]), _explicit_sum(term.grad, term, face, false))
@inline face_flux(term::Operator{<:Any,<:Any,<:Any,<:Union{Time,Si}}, face, gDiff) = nothing

# the face flux times the scheme's face value, out of the cell P that owns the face (or the owning side of a pair);
# the diagonal part of a bounded scheme belongs to a cell, not to its faces
@inline function face_flux(term::Operator{<:Any,<:Any,<:Any,<:Divergence}, face, gDiff)
    s = term.type.scheme
    flux = term.flux[face.id]
    ϕ = term.sign*flux
    wP, wN = face_weights(s, face, flux)
    c = CellPair(term.phi, term.grad, face.P, face.N)
    _add_flux((ϕ*wP)*c.φ_owner + (ϕ*wN)*c.φ_neighbour, has_correction(s) ? ϕ*face_correction(s, face, flux, c) : nothing)
end

# a given face flux
@inline face_flux(t::Operator{<:Any,<:Any,<:Any,FaceFlux}, face, gDiff) = t.sign*t.flux[face.id]
@inline row_coeffs(t::Operator{<:Any,<:Any,<:Any,FaceFlux}, face, P, N, gDiff) = (z = zero(eltype(gDiff)); (z, z, nothing))
@inline face_source(t::Operator{<:Any,<:Any,<:Any,FaceFlux}, face) = -t.sign*t.flux[face.id]

# a deferred term gives its flux and cell part at the current values, a φ - b evaluated, to the right-hand side
@inline function row_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Deferred}, face, P, N, gDiff)
    aP, aN, _ = row_coeffs(unmarked(term), face, P, N, gDiff)
    zero(aP), zero(aN), -(aP*term.phi[P] + aN*term.phi[N])
end
@inline face_source(term::Operator{<:Any,<:Any,<:Any,<:Deferred}, face) = face_source(unmarked(term), face)
@inline function cell_coeffs(term::Operator{<:Any,<:Any,<:Any,<:Deferred}, cells, cID, prev, step, rho_prev)
    a, b = cell_coeffs(unmarked(term), cells, cID, prev, step, rho_prev)
    zero(a), b .- a*term.phi[cID]
end

# the explicit fluxes of `terms` through the interior faces, out of the owner: evaluated where they are read, or the values kept of them
struct FaceSource{T,FS,CS}
    terms::T
    faces::FS
    cells::CS
end
Adapt.@adapt_structure FaceSource
Base.@propagate_inbounds Base.getindex(s::FaceSource, f) = _face_source(s.terms, OrientedFace(s.faces, s.cells, f, Int8(1)))
@inline _face_source(::Tuple{}, face) = nothing
@inline _face_source(terms::Tuple, face) = _add_flux(face_source(first(terms), face), _face_source(Base.tail(terms), face))
# whether a term makes one from its unknown, worth the loop that keeps it
makes_face_source(t) = false
makes_face_source(t::Operator{<:Any,<:Any,<:Any,<:Laplacian}) = !(t.grad isa Union{Nothing,Tuple{}})
makes_face_source(t::Operator{<:Any,<:Any,<:Any,<:Divergence}) = has_correction(t.type.scheme)
makes_face_source(t::Operator{<:Any,<:Any,<:Any,<:Deferred}) = makes_face_source(unmarked(t))
kept(s::FaceSource, ::Nothing, nb) = s
function kept(s::FaceSource, values, nb)
    foreach_face(view(s.faces.area, nb+1:length(s.faces.area))) do i
        @inbounds values[nb+i] = s[nb+i]
        nothing
    end
    values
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

# SkewCorrected: the linear matrix, the step from the line between the centres to the centre of the face as the correction
@inline face_weights(::SkewCorrected, face, flux) = face_weights(Linear(), face, flux)
requires(::SkewCorrected) = (CellGradient(),)
has_correction(::SkewCorrected) = true
@inline face_correction(::SkewCorrected, face, flux, c) = (w = face.weight; v = one(w) - w; reconstruct(w*c.∇φ_owner + v*c.∇φ_neighbour, w*face.dP + v*face.dN))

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
# ψ(a/Δ)Δ/2 of the changes `a` and `Δ` on the two sides of the upwind cell; those of the package need no ratio, whose division
# is slow on a GPU
@inline limited_change(l::FluxLimiter, a, Δ) = (r = a/Δ; isfinite(r) ? limiter_value(l, r)*Δ/2 : zero(Δ))
@inline limited_change(::VanLeer, a, Δ) = a*Δ > zero(Δ) ? a*Δ/(a + Δ) : zero(Δ)
@inline limited_change(::MinMod, a, Δ) = a*Δ > zero(Δ) ? ifelse(abs(a) < abs(Δ), a, Δ)/2 : zero(Δ)

# TVD: upwind matrix, the limited share ψ(r)/2 of φD - φU as the correction
@inline face_weights(::TVD, face, flux) = face_weights(Upwind(), face, flux)
requires(::TVD) = (CellGradient(),)
has_correction(::TVD) = true
@inline face_correction(s::TVD, face, flux, c) = ((φU, φD, g) = _upwind_downwind(face, flux, c); Δ = φD - φU; _limited_change(s.limiter, 2g - Δ, Δ))
@inline _limited_change(l, a::Number, Δ) = limited_change(l, a, Δ)
@inline _limited_change(l, a::SVector, Δ) = map((aᵢ, Δᵢ) -> limited_change(l, aᵢ, Δᵢ), a, Δ)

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
# contracts, exact at convergence
@inline implicit_source(d::Number, phi, cID) = (d, zero(d))
@inline implicit_source(d::SVector{3}, phi, cID) = implicit_source(SMatrix{3,3}(Diagonal(d)), phi, cID)
@inline function implicit_source(D::SMatrix{3,3}, phi, cID)
    c = max(zero(eltype(D)), maximum(diag(D)))
    c, (c*I - D)*phi[cID]
end
