export DiagonalDominance, Implicit, Explicit, NeighbourAverage, Own, SolveStats

"""
    DiagonalDominance()

Matrix relaxation that raises each diagonal to `max(|a_P|, Σ|a_N|)/α` and moves the difference
to the right-hand side with the current value, `α` being `relax` of the solver settings. The
default relaxation of an `Equation`.
"""
struct DiagonalDominance end

"""
    Implicit()

Matrix relaxation `a_P ← a_P/α`, `b ← b + (1 - α) a_P φ`, `α` being `relax` of the solver settings.

    Implicit(term)

Marks a term of an equation that acts on another unknown, `Implicit(Divergence(Sf, p))` in the equation of `u`: an
off-diagonal block when both equations are solved in one `System`, else evaluated at the current values.
"""
struct Implicit end
Implicit(term::Union{Operator,TermSum}) = _mark(Coupled, term)

"""
    Explicit()

No matrix relaxation: `solve!` keeps a copy of the unknown before the solve, and `relax!(eqn)`
blends the solution towards it, `φ ← φ₀ + α(φ - φ₀)`. Used by pressure equations.

    Explicit(term)

Marks a term evaluated at the current values, on the right-hand side of the solve: of the unknown itself (an explicit
convection beside an implicit diffusion) or of another one.
"""
struct Explicit end
Explicit(term::Union{Operator,TermSum}) = _mark(Deferred, term)

_mark(M, s::TermSum) = TermSum(map(t -> _mark(M, t), s.terms))
_mark(M, t::Operator{<:Any,<:Any,<:Any,<:Union{Coupled,Deferred}}) = throw(ArgumentError("a term takes one mark, `Implicit` or `Explicit`"))
_mark(M, t::Operator{<:Any,<:Any,<:Any,<:Union{Time,Unbound{Time}}}) =
    throw(ArgumentError("a Time term takes no mark: `integrator=` advances the equation explicitly"))
_mark(M, t::Operator) = @set t.type = M(t.type)

const RelaxationMode = Union{DiagonalDominance,Implicit,Explicit,Nothing}

"""
    NeighbourAverage()

Bounds of a non-negative unknown applied after its solve: a negative cell value is replaced by
the average of the positive values of its neighbours.
"""
struct NeighbourAverage end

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
    relaxable::Bool
    logged::Bool # bound inside a Simulation: every solve is kept in `history` until the log reads it
    history::Vector{NTuple{N,SolveStats{F}}}
end

# descriptions record a field and options and allocate nothing; bind! makes the bound object
struct GradDescription{F,B}
    field::F
    limited::Bool
    buffer::B
end
struct FaceDescription{F,B,FB}
    field::F
    bcs::B
    buffer::FB
end
struct DivDescription{F,R}
    flux::F
    result::R
end
struct NodeDescription{F,B}
    field::F
    buffer::B
end

"""
    Bindings(; region, schemes, boundaries, fields)
    Bindings(; mesh, schemes, boundaries, fields, clock=Clock(F))

Binds the `grad`, `face`, `node` and `div` descriptions of a solver and its models with `bind!`. `fields`
names the cell fields (`(; U, p)`); a field takes the schemes and boundary conditions of the same
name in `schemes` and `boundaries`. Identical requests bind to one object: two gradients are
identical when they name the same field, gradient scheme and limiter (`NoLimiter()` for a raw
gradient). A limited gradient bound after the raw gradient of its field limits a copy of it, which
its `grad!` takes without computing the raw one. An
`Equation` bound with `bindings=b` reads from `b` the gradients its convection scheme and its
`ViscousStress` term use. Objects bound with `region=` take its mesh and clock and register their
geometry refresh with it.
"""
struct Bindings{K,S,N}
    common::K # (; region, mesh, clock), given to every bound object
    schemes::S
    boundaries # untyped, as Configuration.boundaries
    fields::N
    bound::IdDict{Tuple,AbstractField} # keyed by `_key(b, description)`
end
Bindings(; region=nothing, mesh=region_mesh(region), schemes, boundaries, fields::NamedTuple,
    clock=region_clock(region, mesh)) =
    Bindings((; region, mesh, clock), schemes, boundaries, fields, IdDict{Tuple,AbstractField}())
# the bindings of a region: its fields, schemes and boundary conditions, one store shared by its algorithm and models
Bindings(r::Region, fields=r.fields) = Bindings((; region=r, mesh=region_mesh(r), clock=r.clock), r.numerics.schemes,
    r.numerics.boundaries, fields, r.bound)
