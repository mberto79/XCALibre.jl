# NEW SECTION: what an equation of an algorithm asks of the time scheme beyond its Time term

# The terms name what they read explicitly: a second-order scheme starts the convecting flux, the diffusivity and the
# gradient of the explicit parts of each step on the line through their last values. Without a Time term the unknown
# is no state but a constraint (incompressible pressure), which holds where the scheme solves. (A model declares its
# fields: FieldSpec.)
function step_quantities!(h::TimeHistory, e::Equation)
    t = e.levels.term
    isnothing(t) && return e.unknown isa AbstractScalarField ? held!(h, e.unknown) : nothing
    ddt_scheme(t.type) isa Increment && return nothing # recomputed within the pass
    foreach(t -> _explicit_reads!(h, t), e.eqn.model.terms)
end
_explicit_reads!(h, t) = nothing
_explicit_reads!(h, t::Operator{<:FaceScalarField,<:Any,<:Any,<:Divergence}) = (extrapolated!(h, t.flux, (-Inf, Inf)); _gradients_read!(h, t.grad))
_explicit_reads!(h, t::Operator{<:Any,<:Any,<:Any,<:Laplacian}) = (_diffusivity_read!(h, t.flux); _gradients_read!(h, t.grad))
_diffusivity_read!(h, Γ) = nothing
_diffusivity_read!(h, Γ::FaceScalarField) = extrapolated!(h, Γ, (0, Inf))
_gradients_read!(h, g) = nothing
_gradients_read!(h, g::Grad) = extrapolated!(h, g.result)
_gradients_read!(h, parts::Tuple) = foreach(p -> _gradients_read!(h, p), parts)
_gradients_read!(h, p::Union{NonOrthogonal,TransposeStress,CrossDiffusion}) = _gradients_read!(h, p.grad)

# φⁿ⁺¹ = 2φⁿ⁺¹ᐟ² - φⁿ carries oscillations a midpoint scheme does not damp, and the explicit parts of a solve would feed
# them: its unknown too starts from the values of the last solves
starts_from_solves!(h::TimeHistory, e) = nothing
starts_from_solves!(h::TimeHistory, e::Equation) =
    _has_matrix(e) && !isnothing(e.levels.term) && extrapolated!(h, e.unknown, _solved_range(ddt_scheme(e.levels.term.type)))
_solved_range(scheme) = (-Inf, Inf)
_solved_range(::Increment) = (0, Inf) # the pressure of a compressible flow
