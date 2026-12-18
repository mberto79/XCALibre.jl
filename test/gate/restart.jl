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
    "heat_cn" => (cell(conduction, 0, (transient=true, time_scheme=CrankNicolson)), K0, nothing),
    "heat_bdf2" => (cell(conduction, 0, (transient=true, time_scheme=BDF2)), K0, nothing),
    "piso_cn_k1" => (cell(incompressible, 0, (transient=true, time_scheme=CrankNicolson)), 1, nothing),
    "piso_bdf2" => (cell(incompressible, 0, (transient=true, time_scheme=BDF2)), K0, nothing),
    "piso_komega_cn" => (cell(incompressible, 0, (turbulence=RANS{KOmega}(), transient=true, time_scheme=CrankNicolson)), K0, nothing),
    "piso_sst_bdf2" => (cell(incompressible, 0, (turbulence=RANS{KOmegaSST}(walls=(:bottom,)), transient=true,
        time_scheme=BDF2)), K0, nothing),
    "piso_adaptive" => (cell(incompressible, 0, (transient=true, dt=AdaptiveTimeStepping(dt=2e-4, maxCo=0.3))), K0, nothing),
    "cpiso_cn" => (cell(compressible, 0, (time_scheme=CrankNicolson,); distributed=false), K0, nothing),
    "cpiso_bdf2" => (cell(compressible, 0, (time_scheme=BDF2,); distributed=false), K0, nothing),
    "godunov_lts" => (cell(godunov, 0, (time_step=LocalTimeStepping(maxCo=0.5, startCo=0.1, ramp=6),)), K0, nothing),
    "godunov_forces" => (cell(godunov, 0, (forces=(patches=[:bottom], interval=2),)), K0, nothing),
    "simple_amg" => (cell(incompressible, 0, (p_preconditioner=AMG(),)), K0, nothing),
    "piso_monitors" => (cell(incompressible, 0, (transient=true,); distributed=false), K0, pp_2d),
    "simple_hex_monitors" => (cell(channel_3d, 0), K0, pp_3d),
]
# one cell per algorithm and model kind: restart is a property of the state a kind carries, and each kind costs its
# own compile (cpu) or device and halo work (cuda, mpi); the cpu adds the state and mesh kinds the device rows leave out
const KIND_CELLS = ("heat_steady", "simple_laminar", "simple_komega_variant", "simplec_sst_wallfn", "simple_hex", "piso_komega",
    "piso_cn", "les_wale", "csimple_he_variant", "cpiso_he", "mrf", "godunov_laminar", "film", "vof", "mixture")
const CPU_KIND_CELLS = ("simple_lke_variant", "les_kequation_variant", "godunov_sst", "simple_tet", "simple_periodic")
const ROWS = [[name => (c, K0, nothing) for (name, c) ∈ CELLS if name ∈ KIND_CELLS || TB.name === :cpu && name ∈ CPU_KIND_CELLS];
    EXTRA]
const ONLY = split(get(ENV, "XCAL_CELLS", ""), ',', keepempty=false) # row names, for a partial run

_host(x::AbstractArray) = Array(x)
_host(x) = x
# what the 10 steps after the snapshot produce
function after(sim, K)
    fields = Dict(n => map(Array, DR._components(f)) for (n, f) ∈ SI.state_fields(sim.region))
    series = Dict(n => (s.step[s.step .> K], s.initial_residual[s.step .> K], s.iterations[s.step .> K])
        for (n, s) ∈ sim.log.series)
    monitors = map(m -> map(_host, something(DR.checkpoint_state(m.monitor), (;))), sim.monitors)
    (; fields, series, monitors, clock=(sim.clock.step, sim.clock.time))
end
steps!(sim, n, K) = (for _ ∈ 1:n; step!(sim); end; after(sim, K))
shared_dir() = is_distributed(TB) ? D.MPI.bcast(D.MPI.Comm_rank(TB.comm) == 0 ? mktempdir() : "", TB.comm; root=0) :
    mktempdir()
# this rank's part of checkpoint `p`
part(p) = is_distributed(TB) ? joinpath("checkpoints", "processor$(D.MPI.Comm_rank(TB.comm))", p) : joinpath("checkpoints", p)
region_fields(sim) = map(XCALibre.Testing._arrays, sim.region.fields)

@testset "snapshot, 10 steps, restore!, the same 10 steps: bitwise" begin
    for (name, (c, K, pp)) ∈ ROWS
        (is_distributed(TB) && !c.distributed || !isempty(ONLY) && name ∉ ONLY) && continue
        model, config, simkw = c.case(TB; iterations=K + 10, c.kw...)
        pp === nothing || (config = Configuration(config.schemes, config.solvers, config.runtime, config.hardware,
            config.boundaries, pp(TB, model)))
        F1, F2 = cd(shared_dir()) do
            sim = start_run!(Simulation(model, config; simkw...))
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

# today's case with output on (log.txt, residuals.csv, the final fields) and its monitors
function case_on(c, K, pp)
    model, config, simkw = c.case(TB; iterations=K + 10, c.kw...)
    r = config.runtime
    config = Configuration(config.schemes, config.solvers, Runtime(r.iterations, copy(r.dt), 0, r.mode, r.control),
        config.hardware, config.boundaries, pp === nothing ? config.postprocess : pp(TB, model))
    model, config, simkw
end
state_arrays(sim) = Dict(n => map(Array, DR._components(f)) for (n, f) ∈ SI.state_fields(sim.region))
series_files(dir) = Dict(f => read(joinpath(dir, f)) for f ∈ ["residuals.csv"; joinpath.("postProcessing",
    isdir(joinpath(dir, "postProcessing")) ? readdir(joinpath(dir, "postProcessing")) : String[])] if isfile(joinpath(dir, f)))
report_lines(dir) = [replace(l, r"\s+[\d.]+ s/it\s+ETA -?\d+ s$" => "") for l ∈ eachline(joinpath(dir, "log.txt")) if occursin(r"^\s*\d+\s", l)]

@testset "checkpoint at k, 2 steps more, a new Simulation restarts at k: its snapshot is the old one; it ends as the straight run" begin
    for (name, (c, K, pp)) ∈ ROWS
        (is_distributed(TB) && !c.distributed || !isempty(ONLY) && name ∉ ONLY) && continue
        straight = shared_dir()
        F0 = cd(straight) do
            model, config, simkw = case_on(c, K, pp)
            sim = run!(Simulation(model, config; simkw...))
            state_arrays(sim)
        end
        split = shared_dir()
        r = cd(split) do
            model, config, simkw = case_on(c, K, pp)
            sim = start_run!(Simulation(model, config; simkw..., checkpoint=Checkpoint(every=Iterations(K))))
            for _ ∈ 1:K; step!(sim); end
            s1 = snapshot(sim)
            for _ ∈ 1:2; step!(sim); end
            finish!(sim)
            model, config, simkw = case_on(c, K, pp)
            latest = finish!(start_run!(Simulation(model, config; simkw..., restart=LatestCheckpoint()))).clock.step
            model, config, simkw = case_on(c, K, pp)
            sim2 = start_run!(Simulation(model, config; simkw..., checkpoint=Checkpoint(every=Iterations(K)),
                restart="checkpoints/$K"))
            s2 = snapshot(sim2)
            while sim2.status === :running; step!(sim2); end
            finish!(sim2)
            (; s1, s2, F=state_arrays(sim2), latest)
        end
        @testset "$name" begin
            @test same(r.s1.fields, r.s2.fields)
            @test same(Base.structdiff(r.s1.state, (; files=0)), Base.structdiff(r.s2.state, (; files=0))) # run 2 logs its header
            # a frozen PETSc GAMG preconditioner rebuilt in a new solver: up to 1e-8 of the field (solve tolerance)
            @test is_distributed(TB) && name == "simple_amg" ?
                all(k -> all(map((a, b) -> isapprox(a, b; rtol=1e-6, nans=true), r.F[k], F0[k])), keys(F0)) : isequal(r.F, F0)
            @test r.latest == K + 2
            is_distributed(TB) && (D.MPI.Barrier(TB.comm); name == "simple_amg") && continue # rank 0 closed its files; residuals as the fields
            @test series_files(split) == series_files(straight)
            @test report_lines(split) == report_lines(straight)
        end
    end
end

@testset "restart checks the manifest: another mesh or a missing field is an error naming it; changed numerics are logged" begin
    cells = Dict(CELLS)
    write1(name) = (c = cells[name]; (m, cf, kw) = case_on(c, 1, nothing);
        finish!(step!(start_run!(Simulation(m, cf; kw..., checkpoint=Checkpoint(every=Iterations(1)))))))
    restart(name) = (c = cells[name]; (m, cf, kw) = case_on(c, 1, nothing);
        finish!(start_run!(Simulation(m, cf; kw..., restart=LatestCheckpoint()))))
    msg(f) = try f(); "" catch e; sprint(showerror, e) end
    cd(shared_dir()) do
        write1("heat_steady")
        @test occursin(is_distributed(TB) ? "another mesh (cells:" : "another mesh (cells: 72 there, 144 here)",
            msg(() -> restart("heat_transient_tri")))
        write1("simple_laminar")
        @test occursin(r"lacks the field\(s\) .*\bk\b", msg(() -> restart("simple_komega_variant")))
        @test restart("simple_orthogonal").clock.step == 1
        is_distributed(TB) && D.MPI.Comm_rank(TB.comm) != 0 ||
            @test any(contains("restart: changed numerical settings: schemes.U, schemes.p"), eachline("log.txt"))
        # binary state (the log) of another Julia version
        latest = joinpath(part(read("checkpoints/latest", String)), "uniform", "xcalibre", "manifest.toml")
        write(latest, replace(read(latest, String), r"julia = \"[^\"]*\"" => "julia = \"1.0.0\""))
        @test occursin("binary state written by Julia 1.0.0", msg(() -> restart("simple_orthogonal")))
    end
    cd(shared_dir()) do # killed while writing: a directory left behind that `latest` does not name is ignored
        write1("heat_steady")
        mkpath(part(".2.tmp/uniform/xcalibre"))
        write(part(".2.tmp/T"), "partial")
        @test read("checkpoints/latest", String) == "1" && restart("heat_steady").clock.step == 1
    end
    cd(mktempdir()) do # the log is held by length: a snapshot after one restored since cannot serve
        m, cf, kw = case_on(cells["heat_steady"], 1, nothing)
        sim = start_run!(Simulation(m, cf; kw...))
        s1 = snapshot(step!(sim))
        s2 = snapshot(step!(step!(sim)))
        restore!(sim, s1)
        @test occursin("cut back to an earlier snapshot", msg(() -> restore!(sim, s2)))
        step!(step!(step!(sim))) # ran on past s2's length: its entries are another run's
        @test occursin("cut back to an earlier snapshot", msg(() -> restore!(sim, s2)))
        finish!(sim)
    end
    cd(shared_dir()) do # a wall-time schedule polled at each step; keep=1 leaves the newest
        m, cf, kw = case_on(cells["heat_steady"], 1, nothing)
        sim = start_run!(Simulation(m, cf; kw..., checkpoint=Checkpoint(every=WallTime(seconds=0), keep=1)))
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
    for (name, (c, K, pp)) ∈ EXTRA
        name ∈ ("piso_monitors", "simple_hex_monitors") || continue
        straight, again = mktempdir(), mktempdir()
        cd(() -> run!(Simulation(case_on(c, K, pp)[1:2]...)), straight)
        cd(again) do
            sim = start_run!(Simulation(case_on(c, K, pp)[1:2]...))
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

# NEW SECTION: restart from decomposed OpenFOAM output (distributed, 3D only), no time history: one Euler step, logged
# resumed at K, the run retraces the straight run's last K steps: the time path (PISO) and turbulence fields (SST);
# the resumed run never ran steps 1:K
const BOX = test_mesh_3d(6, 3, 3; lengths=(0.06, 0.02, 0.02), jitter=0.1)
const BOX_WALLS = (:bottom, :top, :back, :front)

function restart_case(; transient, sst, iterations, write_interval)
    m = backend_mesh(TB, BOX)
    model = Physics(time=transient ? Transient() : Steady(), fluid=Fluid{Incompressible}(nu=1e-5),
        turbulence=sst ? RANS{KOmegaSST}(walls=BOX_WALLS) : RANS{Laminar}(), energy=Energy{Isothermal}(), domain=m)
    walls(v) = [Dirichlet(w, v) for w ∈ BOX_WALLS]
    bcs = (U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Extrapolated(:right), [Wall(w, [0.0, 0.0, 0.0]) for w ∈ BOX_WALLS]...],
        p=[Extrapolated(:left), Dirichlet(:right, 0.0), [Wall(w) for w ∈ BOX_WALLS]...])
    r, ts = transient ? (1.0, Euler) : (0.7, SteadyState)
    solvers, schemes = (U=tight(Bicgstab(), r), p=tight(Cg(), transient ? 1.0 : 0.3)), (U=Schemes(time=ts, divergence=Upwind), p=Schemes())
    if sst
        bcs = (; bcs..., k=[Dirichlet(:left, K_IN), Zerogradient(:right), walls(1e-12)...],
            omega=[Dirichlet(:left, W_IN), Zerogradient(:right), walls(W_IN)...],
            nut=[Dirichlet(:left, K_IN/W_IN), Extrapolated(:right), walls(0.0)...])
        solvers = (; solvers..., k=tight(Bicgstab(), 0.6), omega=tight(Bicgstab(), 0.6), y=tight(Cg(), 1.0))
        schemes = (; schemes..., k=Schemes(divergence=Upwind), omega=Schemes(divergence=Upwind), y=Schemes())
    end
    config = Configuration(; solvers, schemes, hardware=backend_hardware(TB), boundaries=assign(region=m, bcs),
        runtime=Runtime(; iterations, write_interval, time_step=transient ? 2e-4 : 1))
    initialise!(model.momentum.U, [U_IN, 0.0, 0.0])
    initialise!(model.momentum.p, 0.0)
    if sst
        initialise!(model.turbulence.k, K_IN)
        initialise!(model.turbulence.omega, W_IN)
        initialise!(model.turbulence.nut, K_IN/W_IN)
    end
    model, config
end

if is_distributed(TB)
    @testset "restart retraces the straight run: $name" for (name, transient, sst) ∈ (("PISO", true, false),
            ("SIMPLE k-omega SST", false, true))
        K, N = 4, 8
        cd(shared_dir()) do
            straight = run!(Simulation(restart_case(; transient, sst, iterations=N, write_interval=K)...; output=OpenFOAM()))
            resumed = run!(Simulation(restart_case(; transient, sst, iterations=N, write_interval=0)...;
                output=OpenFOAM(), restart=transient ? round(K*2e-4; digits=8) : K)) # today's restart=<time>
            @test resumed.clock.step == N && resumed.log.p.step == K+1:N
            @test resumed.log.p.initial_residual == straight.log.p.initial_residual[K+1:N]
            # the stored previous-run flux (mdotf, Umdot, pmdot) is a reuse cache, filled by the restart only
            solution(sim) = Base.structdiff(region_fields(sim), NamedTuple{(:mdotf, :Umdot, :pmdot)})
            @test isequal(solution(resumed), solution(straight))
            @test resumed.algorithm.mdotf.values == straight.algorithm.mdotf.values
            D.MPI.Comm_rank(TB.comm) == 0 && @test any(contains("(OpenFOAM output): iteration $K"), eachline("log.txt"))
        end
    end
end

