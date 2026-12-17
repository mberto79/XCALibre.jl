export describe

# NEW SECTION. A simulation as data

"""
    describe(sim::Simulation)

`sim` as plain data (a `NamedTuple` of numbers, strings, tuples and vectors): package version and
commit, Julia version, backend, threads and ranks; the mesh; the models, algorithm, schemes, solvers
and boundary conditions with their parameters; each cell field with its type, whether it is written,
and its smallest and largest value now; the bound equations, the monitors and the run settings
(runtime, stops, output, checkpoints, restart, directory). Works before `run!`. A run with output on
writes it at its start as `case.json` in the case directory. Collective on a distributed mesh: call
it on every rank.

    describe(T::Type)

An extension point (`describe(AbstractMonitor)`) or one of its kinds (`describe(Probe)`): its fields
with their types and defaults, constructor keywords and the contract functions, required and
optional, with those the kind defines itself. `XCALibre.components()` lists the kinds.
"""
function describe(sim::Simulation)
    r = sim.region
    m = _mesh(sim)
    n = r.numerics
    written = Set(first.(r.output))
    (; xcalibre=(version=_version(), commit=is_report_rank(m) ? _commit() : nothing), julia=string(VERSION),
        backend=sim.hardware === nothing ? "CPU" : string(nameof(typeof(sim.hardware.backend))),
        threads=Threads.nthreads(), ranks=n_ranks(m),
        mesh=(dimensions=_dims(m), cells=global_sum(n_owned_cells(m), m), patches=[b.name for b ∈ _boundaries(m)]),
        models=_data(r.models), algorithm=_data(sim.algorithm.params), transient=sim.transient,
        outer_loops=sim.outer_loops,
        (k => _data(getproperty(n, k)) for k ∈ (:schemes, :solvers, :boundaries) if hasproperty(n, k))...,
        fields=[_describe_field(name, f, name ∈ written, m) for (name, f) ∈ pairs(r.fields)],
        equations=[e.name for e ∈ r.equations], monitors=[_data(s.monitor) for s ∈ sim.monitors],
        run=(runtime=_data(sim.runtime), stop_when=_data(sim.stop_when), output=_data(sim.output),
            checkpoint=_data(sim.checkpoint), restart=_data(sim.restart), directory=sim.directory,
            step=sim.clock.step, time=sim.clock.time))
end

function _describe_field(name, f, written, m)
    cs = _cell_arrays(f)
    own = n_owned_cells(m)
    lo = [global_min(Float64(minimum(view(c, 1:own))), m) for c ∈ cs]
    hi = [-global_min(-Float64(maximum(view(c, 1:own))), m) for c ∈ cs]
    single(x) = isempty(x) ? nothing : length(x) == 1 ? only(x) : x
    (; name, type=string(nameof(typeof(f))), written, min=single(lo), max=single(hi))
end
_describe_field(name, f::ConstantScalar, written, m) = (; name, type="ConstantScalar", written, min=f.values, max=f.values)
_cell_arrays(f::ScalarField) = (f.values,)
_cell_arrays(f::VectorField) = (f.x.values, f.y.values, f.z.values)
_cell_arrays(f) = ()

# the git commit of the package source, `nothing` outside a git checkout
function _commit()
    dir = pkgdir(parentmodule(@__MODULE__))
    ispath(joinpath(dir, ".git")) || return nothing
    try readchomp(pipeline(`git -C $dir rev-parse HEAD`; stderr=devnull)) catch; nothing end
end

# NEW SECTION. Plain data of an object: its type name and fields, arrays and fields summarised

_data(x) = _data(x, 0)
_data(x::Union{Number,AbstractString,Symbol,Nothing}, d) = x
_data(x::Union{Function,Module}, d) = string(nameof(x))
_data(x::Union{Type,IO,Ptr,AbstractField,AbstractDomain}, d) = x isa Type ? string(x) : string(nameof(typeof(x)))
_data(x::Union{Tuple,NamedTuple}, d) = map(v -> _data(v, d + 1), x)
_data(x::ConstantScalar, d) = x.values
_data(x::AbstractRange, d) = string(x)
_data(o::Output, d) = (type="Output", format=_data(o.format, d + 1), fields=_data(o.fields, d + 1), every=_data(o.every, d + 1),
    directory=o.directory)
_data(x::AbstractDict, d) = Dict(string(k) => _data(v, d + 1) for (k, v) ∈ x)
_data(x::Pair, d) = (_data(x.first, d + 1), _data(x.second, d + 1))
_data(x::AbstractArray, d) = length(x) <= 8 ? [_data(v, d + 1) for v ∈ Array(x)] : summary(x)
function _data(x::T, d) where T
    name = string(nameof(T))
    (nfields(x) == 0 || d >= 4) && return name
    merge((; type=name), NamedTuple(f => isdefined(x, f) ? _data(getfield(x, f), d + 1) : nothing for f ∈ fieldnames(T)))
end

# NEW SECTION. case.json

# written at the start of the first run when output is on (every rank builds it: reductions)
function _write_case!(sim)
    _output_on(sim) || return
    data = describe(sim)
    _report_rank(sim) && open(io -> write_json(io, data), joinpath(sim.directory, "case.json"), "w")
end

# a fresh binding over the files of another run (0.7.x: a warning; 0.8.0: an error unless overwrite=true)
function _warn_overwrite(region, output, directory, restart, overwrite)
    (output === nothing || restart !== nothing || overwrite || !is_report_rank(mesh(region))) && return
    found = filter(f -> isfile(joinpath(directory, f)), ["log.txt", "case.json"])
    isempty(found) || @warn "$(abspath(directory)) holds the files of another run ($(join(found, ", "))): " *
        "this run overwrites them. From 0.8.0 this is an error unless overwrite=true or the run restarts from them."
end
