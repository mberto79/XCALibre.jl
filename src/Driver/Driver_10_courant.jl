# NEW SECTION: Courant criteria

# courant_rate!(rate, criterion, model) fills the cell rates λ (1/s): the cell Courant number is λ·dt. Criteria of one
# solver live with that solver.
abstract type CourantCriterion end

# the Courant number a criterion is held to under Adaptive
target_courant(::CourantCriterion, mode) = mode.max_courant

contract(::Type{<:CourantCriterion}) = (required=(courant_rate!,), optional=(target_courant,))

# NEW SECTION: convective Courant number |U|/Δx, Δx the length of the cell

struct ConvectiveCo{L} <: CourantCriterion
    length::L # in the cells
end
ConvectiveCo(r::Region) = ConvectiveCo(Maths.geometry(r, Val(:cell_length)))
Maths.apply(self, ::Type{ConvectiveCo}) = ConvectiveCo(self.region)

function courant_rate!(rate, c::ConvectiveCo, model)
    (; U) = model.flow
    @. rate = norm(U)/c.length
end

# NEW SECTION: face-flux Courant number ½ w Σ|F_f|/V, |U|/Δx for a uniform flow through a uniform cell

"""
    FluxCo(name, flux; weight=true, target=nothing)

A Courant number of the rate `½ weight Σ|flux|/V` of each cell, for `courant_criteria` of an algorithm. `flux` ≥ 0 on the faces and
`weight` in the cells are fields or formulas (`@field`); an `Adaptive` step holds it to `target`, by default its `max_courant`.
`name`: of its columns in the log and in [`Courant`](@ref).
"""
struct FluxCo{F,W,T} <: CourantCriterion
    name::Symbol
    flux::F
    weight::W
    target::T
end
FluxCo(name::Symbol, flux; weight=true, target=nothing) = FluxCo(name, flux, weight, target)
Maths.apply(self, ::Type{FluxCo}, name, flux; weight=true, target=nothing) = FluxCo(name, Maths.at_faces(self.region, Maths._done(flux)), Maths._done(weight), target)
target_courant(c::FluxCo, mode) = something(c.target, mode.max_courant)

function courant_rate!(rate, (; flux, weight)::FluxCo, model)
    mesh = model.domain
    surface_sum!((f, s, i, j) -> flux[f], rate, mesh)
    V = mesh.cells.volume
    @. rate = weight*rate/(2*V)
end

# NEW SECTION: the Courant numbers of a region

# the largest rate of each criterion over the cells of every rank and, for a monitor (`read`), their volume mean, at the step `dt`
mutable struct CourantNumbers{C<:Tuple,V<:AbstractVector,TF<:Real,N}
    const criteria::C
    const prepare::Any # makes current what they read
    const rate::V # of the cells, for the last criterion computed; their time steps under LocalTimeStepping
    read::Bool
    dt::TF
    max_rate::NTuple{N,TF}
    mean_rate::NTuple{N,TF}
end
CourantNumbers(criteria::Tuple, rate, dt; prepare=() -> nothing) = (zs = map(_ -> zero(dt), criteria); CourantNumbers(criteria, prepare, rate, false, dt, zs, zs))
courant_numbers(c::CourantNumbers) = map(λ -> λ*c.dt, c.max_rate)
mean_courant_numbers(c::CourantNumbers) = map(λ -> λ*c.dt, c.mean_rate)

function update!(c::CourantNumbers, model, dt)
    c.prepare()
    rates = map(x -> _rates!(c.rate, x, model, c.read), c.criteria)
    c.dt, c.max_rate, c.mean_rate = dt, map(first, rates), map(last, rates)
    c
end

# the largest cell rate and, if `mean`, the volume mean of the rates, over the owned cells of every rank
function _rates!(rate, criterion, model, mean)
    courant_rate!(rate, criterion, model)
    mesh = model.domain
    r, V = owned(mesh, rate), owned(mesh, mesh.cells.volume)
    λ = plain(maximum(r; init=zero(eltype(r))))
    global_max(λ, mesh), mean ? global_sum(plain(dot(r, V)), mesh)/global_sum(plain(sum(V)), mesh) : zero(λ)
end

checkpoint_state(c::CourantNumbers) = (; c.dt, c.max_rate, c.mean_rate)
restore_state!(c::CourantNumbers, s::NamedTuple) = ((c.dt, c.max_rate, c.mean_rate) = (s.dt, s.max_rate, s.mean_rate); nothing)

# NEW SECTION: the Courant monitor

export Courant

"""
    Courant(; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the maximum and volume-mean cell Courant numbers of the algorithm's Courant criteria, as its time-step
control computes them (`|U| Δt / Δx` for the convective one, `Δx = V^(1/d)`, the length in the plane between `Empty` patches). Columns `max` and `mean`, then
`<kind>_max` and `<kind>_mean` for each further criterion (`interface_max` of a `VOF` flow, `phase_max` of a `DriftFlux` one); series
`postProcessing/courant.csv`. On by default in a transient run that writes output (`output` not `nothing`) of an
algorithm with Courant criteria.
"""
struct Courant <: AbstractMonitor end
watches(::Courant, r) = has_courant(r.algorithm.dt_control)
function define!(m::Bound{Courant})
    numbers = get(m.region.cache, (CourantNumbers,), nothing)
    (isnothing(numbers) || isempty(numbers.criteria)) && throw(ArgumentError(
        "Courant(): this run has no Courant numbers: they are those of a transient algorithm with Courant criteria"))
    numbers.read = true
    m
end
function measure(m::Bound{Courant})
    c = m.region.cache[(CourantNumbers,)]
    names = map((k, x) -> k == 1 ? (:max, :mean) : (Symbol(courant_kind(x), :_max), Symbol(courant_kind(x), :_mean)),
        ntuple(identity, length(c.criteria)), c.criteria)
    NamedTuple{_flat(names)}(_flat(map(tuple, courant_numbers(c), mean_courant_numbers(c))))
end
measure_units(m::Bound{Courant}) = map(_ -> SI.dimensionless, measure(m))
checkpoint_state(::Bound{Courant}) = nothing # that of the time-step control

courant_kind(c::FluxCo) = c.name
courant_kind(c::CourantCriterion) = Symbol(lowercase(replace(string(nameof(typeof(c))), r"Co$" => "")))

has_courant(::Nothing) = false
has_courant(ctrl) = !isempty(ctrl.courant.criteria)
# on by default where the control computes them for the step anyway, or for little beside implicit solves
monitors_courant(ctrl) = has_courant(ctrl) && !(ctrl.explicit && isnothing(ctrl.mode))
