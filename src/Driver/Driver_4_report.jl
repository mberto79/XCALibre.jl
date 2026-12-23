# NEW SECTION. Log files and progress report

"""
    n_ranks(mesh)

Number of MPI ranks the mesh is split over (1 on a serial mesh).
"""
n_ranks(mesh) = 1

_version() = string(something(pkgversion(parentmodule(@__MODULE__)), "dev"))

function _header(sim)
    m = _mesh(sim)
    backend = string(nameof(typeof(_get_backend(_mesh(sim)))), ", ")
    """
    XCALibre $(_version()) · Julia $(VERSION) · $(backend)$(Threads.nthreads()) threads · $(n_ranks(m)) rank(s)
    """ * join(_region_header(sim, r) for r ∈ sim.runs)
end
function _region_header(sim, r)
    m = mesh(r.region)
    ncells = global_sum(n_owned_cells(m), m)
    patches = join(map(b -> b.name, _boundaries(m)), ", ")
    (length(sim.runs) == 1 ? "" : "region $(r.region.name)
") * """
    mesh   $(_dims(m))D, $ncells cells, $(length(_boundaries(m))) patches: $patches
    model  $(sim.transient ? "transient" : "steady") · $(nameof(typeof(r.algorithm.params)))
    """
end
_boundaries(m) = get_boundaries(m.boundaries) # host copy on a GPU mesh
_dims(m) = m isa Mesh3 ? 3 : 2

function _open_files!(sim)
    st = sim.state
    foreach(r -> empty!(r.csv_names), sim.runs)
    header = _header(sim) # collective on a distributed mesh
    _report_rank(sim) || return
    if _output_on(sim)
        mode = sim.clock.step > 0 ? "a" : "w"
        st.logio = open(joinpath(sim.directory, "log.txt"), mode)
        foreach(r -> r.csvio = open(_residuals_file(sim, r), mode), sim.runs)
        print(st.logio, header)
        foreach(n -> println(st.logio, n), st.notes)
        flush(st.logio)
    end
    show_bar = sim.progress && n_ranks(_mesh(sim)) == 1
    st.bar = show_bar ? ProgressMeter.Progress(sim.clock.step + min(_steps_left(sim), 10^9); dt=1.0, showspeed=true) : nothing
    show_bar || (print(header); foreach(println, st.notes))
    empty!(st.notes)
end

function _close_files!(sim)
    st = sim.state
    if st.bar !== nothing
        st.bar.n = sim.clock.step
        ProgressMeter.finish!(st.bar)
        st.bar = nothing
    end
    _report_rank(sim) || return
    footer = _footer(sim)
    _is_quiet(sim) || print(footer)
    if st.logio !== nothing
        print(st.logio, footer)
        close(st.logio)
        st.logio = nothing
    end
    foreach(r -> r.csvio === nothing || (close(r.csvio); r.csvio = nothing), sim.runs)
end
# residuals.csv of one region, in the folder of each of several
_residuals_file(sim, r) = length(sim.runs) == 1 ? joinpath(sim.directory, "residuals.csv") :
    joinpath(mkpath(joinpath(sim.directory, "postProcessing", _folder(sim, r))), "residuals.csv")
# a logged quantity as the report names it
_logged(sim, r, n) = length(sim.runs) == 1 ? n : Symbol(r.region.name, '.', n)
_is_quiet(sim) = sim.state.bar !== nothing || sim.progress

function _footer(sim)
    c = sim.clock
    wall = time() - sim.state.wall0
    io = IOBuffer()
    println(io, "status ", sim.status, " at iteration ", c.step, " · time ", c.time,
        " · wall time ", round(wall; digits=2), " s")
    nf = _non_finite(sim)
    nf === nothing || println(io, "non-finite residual of ", nf.name, " at iteration ", nf.step,
        " (field min ", nf.min, ", max ", nf.max, "); last regular write at iteration ",
        sim.state.last_write_step < 0 ? "none" : sim.state.last_write_step)
    eq = sum(r -> r.log.seconds, sim.runs)
    wall > 0 && println(io, "time   equations ", round(Int, 100min(eq/wall, 1)), "% · other ",
        round(Int, 100max(1 - eq/wall, 0)), "%")
    e = error_control(sim)
    isnothing(e) || println(io, "steps  ", e.rejected, " taken again with a smaller Δt for the error tolerance")
    _output_on(sim) && println(io, "files  log.txt · residuals.csv · case.json")
    String(take!(io))
end
# the first non-finite residual, `nothing` for none
function _non_finite(sim)
    logged = (sim.runs..., sim.components...)
    i = findfirst(r -> r.log.non_finite !== nothing, logged)
    i === nothing && return nothing
    r = logged[i]
    (; r.log.non_finite..., name=_logged(sim, r, r.log.non_finite.name))
end

function _report!(sim)
    st = sim.state
    c = sim.clock
    _report_rank(sim) || return
    vals = Tuple{Symbol,Float64}[]
    for r ∈ sim.runs
        now = _residuals_now(r.log, c.step)
        _csv!(r, c, now)
        append!(vals, ((_logged(sim, r, n), v) for (n, v) ∈ now))
    end
    append!(vals, ((i.name, i.imbalance) for i ∈ sim.interfaces))
    append!(vals, ((_logged(sim, x, n), v) for x ∈ sim.components for (n, v) ∈ _residuals_now(x.log, c.step)))
    if st.bar !== nothing
        sv = [(:iter, string(c.step))]
        sim.transient && append!(sv, ((:dt, string(c.dt)), (:time, string(c.time))))
        append!(sv, ((n, string(v)) for (n, v) ∈ vals))
        ProgressMeter.next!(st.bar; showvalues=sv)
    end
    (c.step == 1) | due!(sim.due.report, c) || return
    line = _report_line(sim, vals)
    st.logio === nothing || (println(st.logio, line); flush(st.logio))
    st.bar === nothing && println(line)
end

# the steps to the last iteration or to the end time, whichever comes first
_steps_left(sim) = min(_iterations(sim) - sim.clock.step, _steps_to(_end_time(sim.runtime), sim.clock))
_end_time(r) = hasproperty(r, :control) && r.control !== nothing ? r.control.end_time : nothing
_steps_to(::Nothing, c) = typemax(Int)
_steps_to(t, c) = (n = max(t - c.time, 0)/c.dt; c.dt > 0 && n < typemax(Int)/2 ? ceil(Int, n) : typemax(Int) ÷ 2)

function _report_line(sim, vals)
    c = sim.clock
    io = IOBuffer()
    print(io, lpad(c.step, 7))
    sim.transient && print(io, "  t=", @sprintf("%.4e", c.time), " dt=", @sprintf("%.3e", c.dt))
    for (n, v) ∈ vals
        print(io, "  ", n, " ", @sprintf("%.3e", v))
    end
    left = min(_steps_left(sim), 10^9)
    print(io, "  ", @sprintf("%.3f", sim.state.step_wall), " s/it  ETA ", round(Int, left*sim.state.step_wall), " s")
    String(take!(io))
end

_residuals_now(log, step) = [(n, log.series[n].initial_residual[end]) for n ∈ log.names if log.series[n].step[end] == step]

function _csv!(r::RegionRun, c, vals)
    io = r.csvio
    io === nothing && return
    names = r.csv_names
    if isempty(names)
        append!(names, first.(vals))
        position(io) == 0 && println(io, join(["iteration"; "time"; String.(names)], ","))
    end
    cell(n) = (i = findfirst(v -> first(v) === n, vals); i === nothing ? "" : string(last(vals[i])))
    println(io, c.step, ",", c.time, ",", join(map(cell, names), ","))
    flush(io)
end

"""
    run_summary(sim)

The outcome of a run as a `NamedTuple`: `status`, `iterations` (last step), `time`, `wall_time`,
`residuals` (the latest of each logged quantity) and `non_finite` (where the first non-finite
residual appeared, or `nothing`). With several regions or components `residuals` holds those of each under its name.
"""
run_summary(sim::Simulation) = (; status=sim.status, iterations=sim.clock.step, time=sim.clock.time,
    wall_time=time() - sim.state.wall0, residuals=length(sim.runs) == 1 && isempty(sim.components) ? latest(only(sim.runs).log) :
        NamedTuple(r.name => latest(r.log) for r ∈ (sim.runs..., sim.components...)), non_finite=_non_finite(sim))
