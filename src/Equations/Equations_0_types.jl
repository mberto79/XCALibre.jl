export DiagonalDominance, MatrixRelaxation, FieldRelaxation, Implicit, Explicit, NeighbourAverage, FluxCorrected, LocalExtrema, Own, SolveStats

"""
    DiagonalDominance()

Matrix relaxation that raises each diagonal to `max(|a_P|, Σ|a_N|)/α` and moves the difference
to the right-hand side with the current value, `α` being `relax` of the solver settings. The
default relaxation of an `Equation`.
"""
struct DiagonalDominance end

"""
    MatrixRelaxation()

Matrix relaxation `a_P ← a_P/α`, `b ← b + (1 - α) a_P φ`, `α` being `relax` of the solver settings.
"""
struct MatrixRelaxation end

"""
    FieldRelaxation()

No matrix relaxation: `solve!` keeps a copy of the unknown before the solve, and `relax!(eqn)`
blends the solution towards it, `φ ← φ₀ + α(φ - φ₀)`. Used by pressure equations.
"""
mutable struct FieldRelaxation{X}
    const start::X # φ₀, `nothing` until bound to an equation
    solved::Bool   # a solve since the last `relax!`
end
FieldRelaxation() = FieldRelaxation(nothing, false)

const RelaxationMode = Union{DiagonalDominance,MatrixRelaxation,FieldRelaxation,Nothing}

# NEW SECTION: marks of a term

"""
    Implicit(term)

Marks a term of an equation that acts on another unknown, `Implicit(Divergence(Sf, p))` in the equation of `u`: an
off-diagonal block when both equations are solved in one `System`, else evaluated at the current values.
"""
struct Implicit
    Implicit(term::Union{Operator,TermSum}) = _mark(Coupled, term)
end

"""
    Explicit(term)

Marks a term evaluated at the current values, on the right-hand side of the solve: of the unknown itself (an explicit
convection beside an implicit diffusion) or of another one.
"""
struct Explicit
    Explicit(term::Union{Operator,TermSum}) = _mark(Deferred, term)
end

_mark(M, s::TermSum) = TermSum(map(t -> _mark(M, t), s.terms))
_mark(M, t::Operator{<:Any,<:Any,<:Any,<:Union{Coupled,Deferred}}) = throw(ArgumentError("a term takes one mark, `Implicit` or `Explicit`"))
_mark(M, t::Operator{<:Any,<:Any,<:Any,<:Union{Time,Unbound{Time}}}) =
    throw(ArgumentError("a Time term takes no mark: `integrator=` advances the equation explicitly"))
_mark(M, t::Operator) = @set t.type = M(t.type)

# NEW SECTION: bounds of an unknown

"""
    NeighbourAverage()

Bounds of a non-negative unknown applied after its solve: a negative cell value is replaced by
the average of the positive values of its neighbours.
"""
struct NeighbourAverage end
ModelFramework.admissible(::NeighbourAverage) = (0, Inf)

"""
    LocalExtrema(lo, hi)

Bounds of a [`FluxCorrected`](@ref) transport: the extrema of the old values over each cell and its neighbours, within
`[lo, hi]`, so no new extremum appears.
"""
struct LocalExtrema{T}
    lo::T
    hi::T
end
LocalExtrema(lo::Real, hi::Real) = LocalExtrema{promote_type(typeof(lo), typeof(hi))}(lo, hi)

"""
    FluxCorrected(bounds)

Bounds an equation advanced by `FEuler()` keeps by limiting its face fluxes (Zalesak's limiter): the upwind flux of
the old level plus the largest part `λ ∈ [0, 1]` of what the schemes of its terms add to it, face by face, that leaves
the unknown within `bounds`, `(lo, hi)` or [`LocalExtrema`](@ref). Faces of the boundary carry the upwind flux. The transport stays conservative.
"""
struct FluxCorrected{B}
    bounds::B
end

"""
    Own()

Storage keyword of an `Equation`: its matrix and right-hand side are its own, not shared with
the other equations of the same kind.
"""
struct Own end

"""
    SolveStats

Statistics of one linear solve (one component of a vector unknown):

- `initial_residual`: the scaled residual `Σ|b - Ax₀| / Σ|a_P x₀|` before the solve;
- `final_residual`: the same residual of the solution, evaluated once after the solve so the two compare (not the
  linear solver's stopping norm);
- `iterations`: iterations of the linear solver (0 when `x₀` already met the tolerances);
- `converged`: whether the linear solver met its tolerances (`atol`, `rtol` of the solver settings);
- `seconds`: host time of the solve (of the whole `solve!` call for a vector unknown, the same for each
  component); the device may still be working when it returns.
"""
struct SolveStats{F<:Real}
    initial_residual::F
    final_residual::F
    iterations::Int
    converged::Bool
    seconds::Float64
end
SolveStats{F}() where F = SolveStats{F}(F(NaN), F(NaN), 0, false, 0.0)

# run-time state of a bound equation; the only mutable part
mutable struct EquationState{N,F}
    stats::NTuple{N,SolveStats{F}}
    logged::Bool # bound inside a Simulation: every solve is kept in `history` until the log reads it
    history::Vector{NTuple{N,SolveStats{F}}}
    prepared::Float64 # time at which its preconditioner was last made
    const track::Track # its writes count the solves, each with a matrix of its own
    solved_at::Int # the writes of the unknown when it was solved
    prepare::Any # makes what its terms, sources and conditions read current, before each assembly
end

# what a formula of names holds beside a field
struct GradDescription{F}
    field::F
    limited::Bool
end
Fields._named(::GradDescription{Symbol}) = true
Fields.field_names(d::GradDescription{Symbol}) = (d.field,)
struct TractionDescription
    velocity::Symbol
end
Fields._named(::TractionDescription) = true
Fields.field_names(d::TractionDescription) = (d.velocity,)

"""
    Bindings(region)
    Bindings(; mesh, schemes, boundaries, fields, clock=Clock(F))

The gradients of the cell fields `fields`, `(; U, p)`, each made once (`bind!`) and shared by the equations that read it, with the schemes and conditions of its name. Two are the
same when they have the field, gradient scheme and limiter in common. A limited gradient made after the raw gradient of its field gives that its values too.
"""
struct Bindings{K,S,N}
    common::K # (; region, mesh, clock), given to every bound object
    schemes::S
    boundaries # untyped, as Configuration.boundaries
    fields::N
    cache::IdDict{Any,Any} # keyed by `_key(b, description)`
end
Bindings(; region=nothing, mesh=region_mesh(region), schemes, boundaries, fields::NamedTuple,
    clock=region_clock(region, mesh)) =
    Bindings((; region, mesh, clock), schemes, boundaries, fields, IdDict{Any,Any}())
# the bindings of a region: its fields, schemes and boundary conditions, one store shared by its algorithm and models
Bindings(r::Region, fields=r.fields) = Bindings((; region=r, mesh=region_mesh(r), clock=r.clock), r.numerics.schemes,
    r.numerics.boundaries, fields, r.cache)
