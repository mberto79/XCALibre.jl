# NEW SECTION: Courant criteria

# courant_rate!(rate, criterion, model) fills the cell rates λ (1/s): the cell Courant number is λ·dt. Criteria of one
# solver live with that solver.
abstract type CourantCriterion end

# the Courant number a criterion is held to under Adaptive
target_courant(::CourantCriterion, mode) = mode.max_courant

contract(::Type{<:CourantCriterion}) = (required=(courant_rate!,), optional=(target_courant,))

# NEW SECTION: convective Courant number |U|/Δx, Δx = V^(1/d)

struct ConvectiveCo <: CourantCriterion end

function courant_rate!(rate, ::ConvectiveCo, model)
    mesh, U = model.domain, model.flow.U
    V, dim = mesh.cells.volume, Val(_mesh_dim(mesh))
    foreach_cell(i -> rate[i] = norm(U[i])/_cell_length(V[i], dim), rate)
end

@inline _cell_length(volume, ::Val{2}) = sqrt(volume)
@inline _cell_length(volume, ::Val{3}) = volume^(one(volume)/typeof(volume)(3))

# NEW SECTION: face-flux Courant number ½ w Σ|F_f|/V, |U|/Δx for a uniform flow through a uniform cell

# a criterion over face fluxes gives face_flux(c, fID) ≥ 0 and may weight cells by cell_weight(c, cID)
abstract type FluxCourant <: CourantCriterion end
function face_flux end
@inline cell_weight(::FluxCourant, cID) = true

function courant_rate!(rate, c::FluxCourant, model)
    mesh = model.domain
    surface_sum!((f, s, i, j) -> face_flux(c, f), rate, mesh)
    V = mesh.cells.volume
    foreach_cell(i -> rate[i] = cell_weight(c, i)*rate[i]/(2*V[i]), rate)
end

# NEW SECTION: the Courant numbers of a region

# the largest rate of each criterion over the cells of every rank and, for a monitor (`read`), their volume mean, at the step `dt`
mutable struct CourantNumbers{C<:Tuple,V<:AbstractVector,TF<:Real,N}
    const criteria::C
    const rate::V # of the cells, for the last criterion computed; their time steps under LocalTimeStepping
    const volume::TF # of the owned cells of every rank
    read::Bool
    dt::TF
    max_rate::NTuple{N,TF}
    mean_rate::NTuple{N,TF}
end
function CourantNumbers(criteria::Tuple, mesh, rate, dt)
    zs = map(_ -> zero(dt), criteria)
    CourantNumbers(criteria, rate, global_sum(plain(sum(owned(mesh, mesh.cells.volume))), mesh), false, dt, zs, zs)
end
courant_numbers(c::CourantNumbers) = map(λ -> λ*c.dt, c.max_rate)
mean_courant_numbers(c::CourantNumbers) = map(λ -> λ*c.dt, c.mean_rate)

function update!(c::CourantNumbers, model, dt)
    rates = map(x -> _rates!(c.rate, x, model, c.read), c.criteria)
    c.dt, c.max_rate, c.mean_rate = dt, map(first, rates), map(r -> last(r)/c.volume, rates)
    c
end

# the largest cell rate and, if `mean`, the volume integral of the rates, over the owned cells of every rank
function _rates!(rate, criterion, model, mean)
    courant_rate!(rate, criterion, model)
    mesh = model.domain
    r = owned(mesh, rate)
    λ = plain(maximum(r; init=zero(eltype(r))))
    global_max(λ, mesh), mean ? global_sum(plain(dot(r, owned(mesh, mesh.cells.volume))), mesh) : zero(λ)
end

checkpoint_state(c::CourantNumbers) = (; c.dt, c.max_rate, c.mean_rate)
restore_state!(c::CourantNumbers, s::NamedTuple) = ((c.dt, c.max_rate, c.mean_rate) = (s.dt, s.max_rate, s.mean_rate); nothing)

# NEW SECTION: the Courant monitor

export Courant

"""
    Courant(; every=Iterations(1), start=nothing, stop=nothing, name=nothing, format=CSV())

Monitor of the maximum and volume-mean cell Courant numbers of the algorithm's Courant criteria, as its time-step
control computes them (`|U| Δt / Δx` with `Δx = V^(1/d)` for the convective one). Columns `max` and `mean`, then
`<kind>_max` and `<kind>_mean` for each further criterion (`interface_max` of a `VOF` flow, `phase_max` of a `DriftFlux` one); series
`postProcessing/courant.csv`. On by default in a transient run that writes output (`output` not `nothing`) of an
algorithm with Courant criteria.
"""
struct Courant <: AbstractMonitor end
watches(::Courant, r) = has_courant(r.algorithm.dt_control)
function setup(::Courant, (; region))
    numbers = get(region.cache, (CourantNumbers,), nothing)
    (isnothing(numbers) || isempty(numbers.criteria)) && throw(ArgumentError(
        "Courant(): this run has no Courant numbers: they are those of a transient algorithm with Courant criteria"))
    numbers.read = true
    (; numbers)
end
function row(m::Bound{Courant})
    c = m.numbers
    names = map((k, x) -> k == 1 ? (:max, :mean) : (Symbol(courant_kind(x), :_max), Symbol(courant_kind(x), :_mean)),
        ntuple(identity, length(c.criteria)), c.criteria)
    NamedTuple{_flat(names)}(_flat(map(tuple, courant_numbers(c), mean_courant_numbers(c))))
end
row_units(m::Bound{Courant}) = map(_ -> SI.dimensionless, row(m))
checkpoint_state(::Bound{Courant}) = nothing # that of the time-step control

# `InterfaceCo` gives `interface`
courant_kind(c::CourantCriterion) = Symbol(lowercase(replace(string(nameof(typeof(c))), r"Co$" => "")))

has_courant(::Nothing) = false
has_courant(ctrl) = !isempty(ctrl.courant.criteria)
# on by default where the control computes them for the step anyway, or for little beside implicit solves
monitors_courant(ctrl) = has_courant(ctrl) && !(ctrl.explicit && isnothing(ctrl.mode))
