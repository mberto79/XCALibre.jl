export Div
export div!

"""
    Div(flux; mesh, result)

The divergence of the face field `flux` (a face flux, or face vectors dotted with the face area),
bound to its result: `div!(d)` computes `d.result` = Σ_f flux_f / V (or Σ_f flux_f⋅S_f / V). A formula ([`@field`](@ref)) states the flux
through the face itself, `@field(ϕ*Uf)` of a vector too, whose divergence is a vector field.
`result` may be an existing cell field the caller reads.
"""
struct Div{F,R,M} <: AbstractField
    flux::F
    result::R
    mesh::M
end
Div(flux; mesh, result=_div_result(flux, mesh)) = Div(flux, result, mesh)
_div_result(flux, mesh) = ScalarField(mesh)
_div_result(flux::Pointwise, mesh) = value_like(flux) isa Number ? ScalarField(mesh) : VectorField(mesh)
Adapt.adapt_structure(a::KernelView, d::Div) = Adapt.adapt(a, d.result)
its_values(d::Div) = d.result
value_type(d::Div) = value_type(d.result)
Base.length(d::Div) = length(d.result)
Base.@propagate_inbounds Base.getindex(d::Div, i::Integer) = d.result[i]

"""
    div!(d::Div)

Computes the bound divergence `d` from its face field. There is no halo exchange.
"""
div!(d::Div) = (_div!(d.result, d.flux, d.mesh); made!(d.result; ghosts=false))

# a face operation reading a divergence first gives its ghost cells their owners' values (div! fills owned cells only)
read_ghosts!(mesh, d::Div) = read_ghosts!(mesh, d.result)
read_ghosts!(mesh, φ::AbstractField) = ghosts_current(φ) || exchange!(mesh, φ)
read_ghosts!(mesh, p::Pointwise) = foreach(a -> read_ghosts!(mesh, a), p.fields)
read_ghosts!(mesh, xs::Tuple) = foreach(x -> read_ghosts!(mesh, x), xs)
read_ghosts!(mesh, x) = nothing

# Σ_f s ψ_f / V over the faces of each cell (ψ_f⋅S_f for face vectors)
function _div!(φ, ψf, mesh)
    (; face_area, face_normal) = mesh
    V = mesh.cells.volume
    surface_sum!((f, s, i, j) -> s*surface_flux(ψf, f, face_area, face_normal)*inv(V[i]), φ, mesh)
end
@inline surface_flux(ψf::AbstractScalarField, f, area, normal) = ψf[f]
@inline surface_flux(ψf::AbstractVectorField, f, area, normal) = ψf[f]⋅(area[f]*normal[f])
