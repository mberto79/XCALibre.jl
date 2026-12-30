# Restart: snapshot, 10 steps, restore!, the same 10 steps repeat fields, residuals and monitor state bitwise for one
# cell per algorithm and model kind and the kinds the cells miss; the rows split by a checkpoint into two runs end as the
# straight run; restart from decomposed OpenFOAM output (MPI). XCAL_CELLS=a,b runs those rows.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Driver as DR
import XCALibre.Simulate as SI
import XCALibre.Distribute as D
using SparseArrays

# name => (cell, k, monitors)
const K0 = 3
const EXTRA = [
    "piso_cn_k1" => (cell(incompressible, 0, (transient=true, time_scheme=CrankNicolson())), 1, nothing),
    "piso_bdf2" => (cell(incompressible, 0, (transient=true, time_scheme=BDF2())), K0, nothing),
    "piso_komega_cn" => (cell(incompressible, 0, (turbulence=KOmega(), transient=true, time_scheme=CrankNicolson())), K0, nothing),
    "piso_adaptive" => (cell(incompressible, 0, (transient=true, dt=Adaptive(initial=2e-4, max_courant=0.3))), K0, nothing),
    "piso_komega_trbdf2_adaptive" => (cell(incompressible, 0, (turbulence=KOmega(), transient=true, time_scheme=TRBDF2(),
        dt=Adaptive(initial=2e-4, max_courant=Inf, max_grow=5.0, tolerance=1e-4))), K0, nothing),
    "coupled_komega_bdf2" => (cell(incompressible, 0, (turbulence=KOmega(), transient=true, time_scheme=BDF2(), algorithm=Coupled())),
        K0, nothing),
    "cpiso_bdf2" => (cell(compressible, 0, (time_scheme=BDF2(),)), K0, nothing),
    "godunov_sst_trbdf2" => (cell(godunov, 0, (turbulence=KOmegaSST(), time_scheme=TRBDF2(), dt=1e-5, outer_loops=2)), K0, nothing),
    "godunov_lts" => (cell(godunov, 0, (dt=nothing, pseudo_time=LocalTimeStepping(max_courant=0.5, start_courant=0.1, ramp=6))), K0, nothing),
    "godunov_forces" => (cell(godunov, 0), K0, (Forces(:bottom; every=Iterations(2)),)),
    "film_front" => (cell(film, 0, (ridge=x -> x[1] > 0.02 ? -1.0 : 0.0,)), K0, nothing), # a front that wets dry cells
    "piso_amg" => (cell(incompressible, 0, (transient=true, p_preconditioner=AMG())), K0, nothing),
    # a pressure with convection
    "csimplec_amg" => (cell(compressible, 0, (flow=Compressible(), transient=false, algorithm=CSIMPLEC(),
        p_solver=tight(Bicgstab(), 0.3; preconditioner=AMG(coarsest=8)))), K0, nothing),
    "piso_monitors" => (cell(incompressible, 0, (transient=true,)), K0, pp_2d),
    "simple_hex_monitors" => (cell(channel_3d, 0), K0, pp_3d),
]
# one cell per algorithm and model kind: restart is a property of the state a kind carries, and each kind costs its
# own compile (cpu) or device and halo work (cuda, mpi)
const KIND_CELLS = ("heat_steady", "simple_laminar", "simple_komega_variant", "simplec_sst_wallfn", "simple_hex", "piso_komega",
    "piso_cn", "les_wale", "csimple_he_variant", "cpiso_he", "mrf", "godunov_laminar", "film", "vof", "mixture", "vof_melting")
const CPU_KIND_CELLS = ("simple_lke_variant",)
# off the cpu the arrays of each kind of state go to the host and back: wall functions, old levels, energy, a phase change
const DEVICE_KIND_CELLS = ("simplec_sst_wallfn", "piso_cn", "cpiso_he", "vof_melting")
# restart-only variants compile solvers nothing else uses: the device runs those with state of their own
const DEVICE_EXTRA = ("piso_adaptive", "godunov_lts", "godunov_sst_trbdf2", "piso_amg", "csimplec_amg", "piso_monitors")
const ROWS = [[name => (c, K0, nothing) for (name, c) ∈ CELLS if name ∈ (TB.name === :cpu ? (KIND_CELLS..., CPU_KIND_CELLS...) : DEVICE_KIND_CELLS)];
    [r for r ∈ EXTRA if TB.name === :cpu || first(r) ∈ DEVICE_EXTRA]]
const ONLY = split(get(ENV, "XCAL_CELLS", ""), ',', keepempty=false) # row names, for a partial run

_host(x::AbstractArray) = Array(x)
_host(x) = x
# what the 10 steps after the snapshot produce
function after(sim, K)
    fields = Dict(n => map(Array, XCALibre.Fields.arrays(f)) for (n, f) ∈ SI.state_fields(sim.region))
    series = Dict(n => (s.step[s.step .> K], s.initial_residual[s.step .> K], s.iterations[s.step .> K])
        for (n, s) ∈ sim.log.series)
    monitors = map(m -> map(_host, something(DR.checkpoint_state(m.monitor), (;))), sim.monitors)
    (; fields, series, monitors, clock=(sim.clock.step, sim.clock.time))
end
steps!(sim, n, K) = (for _ ∈ 1:n; step!(sim); end; after(sim, K))
# this rank's part of checkpoint `p`
part(p) = is_distributed(TB) ? joinpath("checkpoints", "processor$(D.MPI.Comm_rank(TB.comm))", p) : joinpath("checkpoints", p)
region_fields(sim) = (ns = keys(sim.region.fields); NamedTuple{ns}(map(n -> XCALibre.Testing._arrays(sim[n]), ns)))

@testset "snapshot, 10 steps, restore!, the same 10 steps: bitwise" begin
    for (name, (c, K, pp)) ∈ ROWS
        !isempty(ONLY) && name ∉ ONLY && continue
        model, config, simkw = c.case(TB; iterations=K + 10, c.kw...)
        F1, F2 = cd(shared_dir(TB)) do
            sim = start_run!(Simulation(model, config; simkw..., monitors=something(pp, ())))
            for _ ∈ 1:K; step!(sim); end
            s = snapshot(sim)
            F1 = steps!(sim, 10, K)
            restore!(sim, s)
            F1, steps!(sim, 10, K)
        end
        @testset "$name" begin
            @test isequal(F1, F2)
        end
    end
end

# NEW SECTION: checkpoints on disk

# structural equality, bitwise for numbers: snapshots hold copies (histories, an AMG hierarchy)
same(a::Number, b::Number) = isequal(a, b) && typeof(a) == typeof(b)
const Plain = Union{Symbol,AbstractString,Nothing,Function,Type,Module}
same(a::Plain, b::Plain) = isequal(a, b)
same(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && typeof(a) == typeof(b) && all(same.(a, b))
same(a::AbstractDict, b::AbstractDict) = keys(a) == keys(b) && all(k -> same(a[k], b[k]), keys(a))
same(a::Union{Tuple,NamedTuple}, b::Union{Tuple,NamedTuple}) = typeof(a) == typeof(b) && all(same.(values(a), values(b)))
same(a::XCALibre.ModelFramework.History, b::XCALibre.ModelFramework.History) = same(a[], b[]) # held by length
same(a::Pair, b::Pair) = same(a.first, b.first) && same(a.second, b.second)
# a factorization is its matrix: a restart factorizes again (UMFPACK objects are not written)
same(a::SparseArrays.UMFPACK.UmfpackLU, b::SparseArrays.UMFPACK.UmfpackLU) = all(f -> same(getfield(a, f), getfield(b, f)), (:colptr, :rowval, :nzval))
same(a::T, b::T) where T = all(i -> isdefined(a, i) == isdefined(b, i) && (!isdefined(a, i) || same(getfield(a, i), getfield(b, i))), 1:nfields(a))
same(a, b) = false

# today's case with output on (log.txt, residuals.csv, the final fields) and its monitors, bound
function case_on(c, K, pp; iterations=K + 10, kw...)
    model, config, simkw = c.case(TB; iterations, c.kw...)
    Simulation(model, config; simkw..., output=Output(), monitors=something(pp, ()), kw...)
end
state_arrays(sim) = Dict(n => map(Array, XCALibre.Fields.arrays(f)) for (n, f) ∈ SI.state_fields(sim.region))
series_files(dir) = Dict(f => read(joinpath(dir, f)) for f ∈ ["residuals.csv"; joinpath.("postProcessing",
    isdir(joinpath(dir, "postProcessing")) ? readdir(joinpath(dir, "postProcessing")) : String[])] if isfile(joinpath(dir, f)))
report_lines(dir) = [replace(l, r"\s+[\d.]+ s/it\s+ETA -?\d+ s$" => "") for l ∈ eachline(joinpath(dir, "log.txt")) if occursin(r"^\s*\d+\s", l)]

@testset "checkpoint at k, 2 steps more, a new Simulation restarts at k: its snapshot is the old one; it ends as the straight run" begin
    for (name, (c, K, pp)) ∈ ROWS
        !isempty(ONLY) && name ∉ ONLY && continue
        straight = shared_dir(TB)
        F0 = cd(straight) do
            state_arrays(run!(case_on(c, K, pp)))
        end
        split = shared_dir(TB)
        r = cd(split) do
            sim = start_run!(case_on(c, K, pp; checkpoint=Checkpoint(every=Iterations(K))))
            for _ ∈ 1:K; step!(sim); end
            s1 = snapshot(sim)
            for _ ∈ 1:2; step!(sim); end
            finish!(sim)
            latest = finish!(start_run!(case_on(c, K, pp; restart=LatestCheckpoint()))).clock.step
            sim2 = start_run!(case_on(c, K, pp; checkpoint=Checkpoint(every=Iterations(K)), restart="checkpoints/$K"))
            s2 = snapshot(sim2)
            while sim2.status === :running; step!(sim2); end
            finish!(sim2)
            (; s1, s2, F=state_arrays(sim2), latest)
        end
        @testset "$name" begin
            @test same(r.s1.fields, r.s2.fields)
            @test same(Base.structdiff(r.s1.state, (; files=0)), Base.structdiff(r.s2.state, (; files=0))) # run 2 logs its header
            # a frozen PETSc GAMG preconditioner rebuilt in a new solver: up to 1e-8 of the field (solve tolerance)
            @test is_distributed(TB) && endswith(name, "_amg") ?
                all(k -> all(map((a, b) -> isapprox(a, b; rtol=1e-6, nans=true), r.F[k], F0[k])), keys(F0)) : isequal(r.F, F0)
            @test r.latest == K + 2
            is_distributed(TB) && (D.MPI.Barrier(TB.comm); endswith(name, "_amg")) && continue # rank 0 closed its files; residuals as the fields
            @test series_files(split) == series_files(straight)
            @test report_lines(split) == report_lines(straight)
        end
    end
end

# fields gathered by global cell and face number: the run continues as the straight serial run to round-off
is_distributed(TB) && @testset "a checkpoint restarts on another rank count: 2 -> 1 and 1 -> 2" begin
    c, K = first(Dict(EXTRA)["piso_komega_cn"]), K0
    rank = D.MPI.Comm_rank(TB.comm)
    case(tb; kw...) = (cs = c.case(tb; iterations=K + 4, c.kw...); Simulation(cs[1], cs[2]; cs[3]..., kw...))
    upto(sim, n) = (start_run!(sim); for _ ∈ 1:n; step!(sim); end; finish!(sim))
    cells(sim, tb) = Dict(n => host_cells(tb, sim.region.domain, sim[n]) for n ∈ (:U, :p, :k, :omega))
    near(a, b) = all(n -> maxdiff(a[n], b[n]) <= 1e-9*scale(a[n]), keys(a))
    on2, on1 = shared_dir(TB), shared_dir(TB)
    cd(() -> upto(case(TB; checkpoint=Checkpoint(every=Iterations(K))), K), on2)
    if rank == 0
        F0 = cd(() -> cells(run!(case(SERIAL)), SERIAL), mktempdir())
        from2 = cd(() -> run!(case(SERIAL; restart=joinpath(on2, "checkpoints", "$K"))), mktempdir())
        @test from2.clock.step == K + 4 && near(cells(from2, SERIAL), F0)
        cd(() -> upto(case(SERIAL; checkpoint=Checkpoint(every=Iterations(K))), K), on1)
    end
    F0 = D.MPI.bcast(rank == 0 ? F0 : nothing, TB.comm; root=0)
    from1 = cd(() -> run!(case(TB; restart=joinpath(on1, "checkpoints", "$K"))), shared_dir(TB))
    @test from1.clock.step == K + 4 && near(cells(from1, TB), F0)
end

@testset "restart checks the manifest: another mesh or a missing field is an error naming it; changed numerics are logged; the flux is oriented" begin
    cells = Dict(CELLS)
    write1(name) = finish!(step!(start_run!(case_on(cells[name], 1, nothing; checkpoint=Checkpoint(every=Iterations(1)),
        overwrite=true))))
    restart(name) = finish!(start_run!(case_on(cells[name], 1, nothing; restart=LatestCheckpoint())))
    msg(f) = try f(); "" catch e; sprint(showerror, e) end
    cd(shared_dir(TB)) do
        write1("heat_steady")
        @test occursin(is_distributed(TB) ? "another mesh (" : "another mesh (cells: 72 there, 144 here)",
            msg(() -> restart("heat_transient_tri")))
        oriented(f) = occursin("oriented", read(part(joinpath("1", f)), String)) # as OpenFOAM reads a flux
        write1("film")
        @test oriented("film_flux") && oriented("phif_U") && !oriented("h")
        write1("simple_laminar")
        @test oriented("phi") && !oriented("U")
        @test occursin(r"lacks the field\(s\) .*\bk\b", msg(() -> restart("simple_komega_variant")))
        @test restart("simple_orthogonal").clock.step == 1
        is_distributed(TB) && D.MPI.Comm_rank(TB.comm) != 0 ||
            @test any(contains("restart: changed numerical settings: schemes.U, schemes.p"), eachline("log.txt"))
        # binary state (the log) of another Julia version
        latest = joinpath(part(read("checkpoints/latest", String)), "uniform", "xcalibre", "manifest.toml")
        write(latest, replace(read(latest, String), r"julia = \"[^\"]*\"" => "julia = \"1.0.0\""))
        @test occursin("binary state written by Julia 1.0.0", msg(() -> restart("simple_orthogonal")))
    end
    cd(shared_dir(TB)) do # the solver state of an equation is that of its solver: with another one it starts afresh
        plain, amg = (cell(incompressible, 0, (transient=true, p_preconditioner=pc)) for pc ∈ (Jacobi(), AMG()))
        run(c; kw...) = finish!(step!(start_run!(case_on(c, 1, nothing; kw..., overwrite=true)))).clock.step
        @test run(amg; checkpoint=Checkpoint(every=Iterations(1))) == 1 && run(plain; restart=LatestCheckpoint()) == 2
        @test run(plain; checkpoint=Checkpoint(every=Iterations(1))) == 1 && run(amg; restart=LatestCheckpoint()) == 2
    end
    cd(shared_dir(TB)) do # killed while writing: a directory left behind that `latest` does not name is ignored
        write1("heat_steady")
        mkpath(part(".2.tmp/uniform/xcalibre"))
        write(part(".2.tmp/T"), "partial")
        @test read("checkpoints/latest", String) == "1" && restart("heat_steady").clock.step == 1
    end
    cd(mktempdir()) do # the log is held by length: a snapshot after one restored since cannot serve
        sim = start_run!(case_on(cells["heat_steady"], 1, nothing))
        s1 = snapshot(step!(sim))
        s2 = snapshot(step!(step!(sim)))
        restore!(sim, s1)
        @test occursin("cut back to an earlier snapshot", msg(() -> restore!(sim, s2)))
        step!(step!(step!(sim))) # ran on past s2's length: its entries are another run's
        @test occursin("cut back to an earlier snapshot", msg(() -> restore!(sim, s2)))
        finish!(sim)
    end
    cd(shared_dir(TB)) do # a wall-time schedule polled at each step; keep=1 leaves the newest
        sim = start_run!(case_on(cells["heat_steady"], 1, nothing; checkpoint=Checkpoint(every=WallTime(seconds=0), keep=1)))
        finish!(step!(step!(sim)))
        @test filter(d -> !isnothing(tryparse(Int, d)), readdir(part(""))) == ["2"]
        @test read("checkpoints/latest", String) == "2"
    end
end

@testset "checkpoint state through TOML comes back in its types" begin
    x = (a=Int32(3), b=0.1f0, c=:running, d=nothing, e=(1.5, Inf, NaN), f=[(1, 2), (3, 4)], g=typemax(Int), h=(),
        i=(j=Float16(2), k=[:p, :U]), l=XCALibre.ModelFramework.BinaryState(Dict(:x => [1.0f0])), m=-Inf32, n=true)
    dir = mktempdir()
    io = IOBuffer()
    DR.TOML.print(io, DR._toml(x, (; dir, n=Ref(0))))
    y = DR._from(x, DR.TOML.parse(String(take!(io))), dir)
    @test same(Base.structdiff(y, (; l=0)), Base.structdiff(x, (; l=0))) && same(y.l[], x.l[])
end

@testset "restore! in a run cuts the series files back: they end as the straight run's" begin
    is_distributed(TB) && return # rank 0 alone writes and cuts the files, as a serial run
    for (name, (c, K, pp)) ∈ ROWS
        name ∈ ("piso_monitors", "simple_hex_monitors") || continue
        straight, again = mktempdir(), mktempdir()
        cd(() -> run!(case_on(c, K, pp)), straight)
        cd(again) do
            sim = start_run!(case_on(c, K, pp))
            for _ ∈ 1:K; step!(sim); end
            s = snapshot(sim)
            for _ ∈ 1:3; step!(sim); end
            restore!(sim, s)
            while sim.status === :running; step!(sim); end
            finish!(sim)
        end
        @testset "$name" begin
            @test series_files(again) == series_files(straight)
            @test report_lines(again) == report_lines(straight)
        end
    end
end

# NEW SECTION: restart from OpenFOAM output (serial or decomposed), no time history: one Euler step, logged
# resumed at K, the run retraces the straight run's last K steps: the time path (PISO) and turbulence fields (SST);
# the resumed run never ran steps 1:K
const BOX = test_mesh_3d(6, 3, 3; lengths=(0.06, 0.02, 0.02), jitter=0.1)
const BOX_WALLS = (:bottom, :top, :back, :front)

function restart_case(; transient, sst, iterations, every)
    model = Physics(flow=Incompressible(), material=Newtonian(nu=1e-5),
        turbulence=sst ? KOmegaSST() : nothing, domain=backend_mesh(TB, BOX))
    walls(v) = [Dirichlet(w, v) for w ∈ BOX_WALLS]
    boundaries = (U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Extrapolated(:right), [Wall(w, [0.0, 0.0, 0.0]) for w ∈ BOX_WALLS]...],
        p=[Extrapolated(:left), Dirichlet(:right, 0.0), [Wall(w) for w ∈ BOX_WALLS]...])
    r = transient ? 1.0 : 0.7
    solvers, schemes = (U=tight(Bicgstab(), r), p=tight(Cg(), transient ? 1.0 : 0.3)), (U=Schemes(divergence=Upwind()), p=Schemes())
    initial = (U=[U_IN, 0.0, 0.0], p=0.0)
    if sst
        boundaries = (; boundaries..., k=[Dirichlet(:left, K_IN), Zerogradient(:right), walls(1e-12)...],
            omega=[Dirichlet(:left, W_IN), Zerogradient(:right), walls(W_IN)...],
            nut=[Dirichlet(:left, K_IN/W_IN), Extrapolated(:right), walls(0.0)...])
        solvers = (; solvers..., k=tight(Bicgstab(), 0.6), omega=tight(Bicgstab(), 0.6))
        schemes = (; schemes..., k=Schemes(divergence=Upwind()), omega=Schemes(divergence=Upwind()))
        initial = (; initial..., k=K_IN, omega=W_IN, nut=K_IN/W_IN)
    end
    config = Configuration(; solvers, schemes, boundaries, initial)
    model, config, (; time=run_time(; dt=transient ? 2e-4 : nothing, iterations, stop_when=nothing), output=Output(; format=OpenFOAM(), every))
end

# on the GPU one row per reader (cell and face fields): its sums run in another order, so the rows agree to round-off
@testset "restart from OpenFOAM output retraces the straight run, FromFile starts from it: $name" for (name, transient, sst) ∈
        (TB.name === :cuda ? (("PISO", true, false),) : (("PISO", true, false), ("SIMPLE k-omega SST", false, true)))
    K, N = 4, 8
    cd(shared_dir(TB)) do
        straight = run!(bound(restart_case(; transient, sst, iterations=N, every=Iterations(K))))
        resumed = run!(bound(restart_case(; transient, sst, iterations=N, every=nothing);
            restart=transient ? round(K*2e-4; digits=8) : K)) # restart=<time> of OpenFOAM output
        @test resumed.clock.step == N && resumed.log.p.step == K+1:N
        m = straight.region.domain
        cells(sim, n) = host_cells(TB, m, sim[n])
        same(a, b) = TB.name === :cuda ? isapprox(a, b; rtol=1e-8) : a == b
        if TB.name === :cuda
            @test all(n -> same(cells(resumed, n), cells(straight, n)), (:U, :p))
        else
            @test resumed.log.p.initial_residual == straight.log.p.initial_residual[K+1:N]
            # the flow's face flux is filled by the restart only; the algorithm's is compared below
            solution(sim) = Base.structdiff(region_fields(sim), NamedTuple{(:phif,)})
            @test isequal(solution(resumed), solution(straight))
            @test flux_of(resumed).values == flux_of(straight).values
        end
        rank = is_distributed(TB) ? D.MPI.Comm_rank(TB.comm) : 0
        rank == 0 && @test any(contains("(OpenFOAM output): iteration $K"), eachline("log.txt"))
        # FromFile in 3D: the fields of the last output
        part = is_distributed(TB) ? joinpath("results", "processor$rank") : "results"
        last_time = argmax(d -> something(tryparse(Float64, d), -Inf), readdir(part))
        model, config, kw = restart_case(; transient, sst, iterations=N, every=nothing)
        from = FromFile(abspath(joinpath("results", last_time)))
        started = cd(() -> Simulation(model, Configuration(; config.solvers, config.schemes, config.boundaries,
            initial=from); kw...), shared_dir(TB)) # a new run, in its own directory
        @test all(n -> same(cells(started, n), cells(straight, n)), (:U, :p))
    end
end

