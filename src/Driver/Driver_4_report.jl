# NEW SECTION. Log files and progress report

"""
    n_ranks(mesh)

Number of MPI ranks the mesh is split over (1 on a serial mesh).
"""
n_ranks(mesh) = 1

_version() = string(something(pkgversion(parentmodule(@__MODULE__)), "dev"))

function _header(sim)
    m = _mesh(sim)
    ncells = global_sum(n_owned_cells(m), m)
    patches = join(map(b -> b.name, _boundaries(m)), ", ")
    backend = string(nameof(typeof(_get_backend(_mesh(sim)))), ", ")
    algo = nameof(typeof(sim.algorithm.params))
    """
    XCALibre $(_version()) · Julia $(VERSION) · $(backend)$(Threads.nthreads()) threads · $(n_ranks(m)) rank(s)
    mesh   $(_dims(m))D, $ncells cells, $(length(_boundaries(m))) patches: $patches
    model  $(sim.transient ? "transient" : "steady") · $algo
    """
end
_boundaries(m) = get_boundaries(m.boundaries) # host copy on a GPU mesh
_dims(m) = m isa Mesh3 ? 3 : 2

function _open_files!(sim)
    st = sim.state
    empty!(st.csv_names)
    header = _header(sim) # collective on a distributed mesh
    _report_rank(sim) || return
    if _output_on(sim)
        mode = sim.clock.step > 0 ? "a" : "w"
        st.logio = open(joinpath(sim.directory, "log.txt"), mode)
        st.csvio = open(joinpath(sim.directory, "residuals.csv"), mode)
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
    st.csvio === nothing || (close(st.csvio); st.csvio = nothing)
end
_is_quiet(sim) = sim.state.bar !== nothing || sim.progress

function _footer(sim)
    c = sim.clock
    wall = time() - sim.state.wall0
    io = IOBuffer()
    println(io, "status ", sim.status, " at iteration ", c.step, " · time ", c.time,
        " · wall time ", round(wall; digits=2), " s")
    nf = sim.log.non_finite
    nf === nothing || println(io, "non-finite residual of ", nf.name, " at iteration ", nf.step,
        " (field min ", nf.min, ", max ", nf.max, "); last regular write at iteration ",
        sim.state.last_write_step < 0 ? "none" : sim.state.last_write_step)
    eq = sim.log.seconds
    wall > 0 && println(io, "time   equations ", round(Int, 100min(eq/wall, 1)), "% · other ",
        round(Int, 100max(1 - eq/wall, 0)), "%")
    e = isnothing(sim.algorithm.dt_control) ? nothing : sim.algorithm.dt_control.error
    isnothing(e) || println(io, "steps  ", e.rejected, " taken again with a smaller Δt for the error tolerance")
    _output_on(sim) && println(io, "files  log.txt · residuals.csv · case.json")
    String(take!(io))
end

function _report!(sim)
    st = sim.state
    c = sim.clock
    log = sim.log
    _report_rank(sim) || return
    vals = [(n, log.series[n].initial_residual[end]) for n ∈ log.names if log.series[n].step[end] == c.step]
    _csv!(sim, vals)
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

function _csv!(sim, vals)
    io = sim.state.csvio
    io === nothing && return
    names = sim.state.csv_names
    if isempty(names)
        append!(names, first.(vals))
        position(io) == 0 && println(io, join(["iteration"; "time"; String.(names)], ","))
    end
    cell(n) = (i = findfirst(v -> first(v) === n, vals); i === nothing ? "" : string(last(vals[i])))
    println(io, sim.clock.step, ",", sim.clock.time, ",", join(map(cell, names), ","))
    flush(io)
end

"""
    run_summary(sim)

The outcome of a run as a `NamedTuple`: `status`, `iterations` (last step), `time`, `wall_time`,
`residuals` (the latest of each logged quantity) and `non_finite` (where the first non-finite
residual appeared, or `nothing`).
"""
run_summary(sim::Simulation) = (; status=sim.status, iterations=sim.clock.step, time=sim.clock.time,
    wall_time=time() - sim.state.wall0, residuals=isempty(sim.log.names) ? (;) : latest(sim.log),
    non_finite=sim.log.non_finite)
