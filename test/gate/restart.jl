# Restart: after k steps snapshot(sim), 10 steps, restore!(sim, s), the same 10 steps: fields (old levels and face flux
# included), residual series and monitor state repeat bitwise, for every fingerprint cell and the schemes, time-step
# modes, solvers and monitors the cells do not reach. XCAL_CELLS=a,b runs those rows.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Driver as DR
import XCALibre.Simulate as SI
import XCALibre.Distribute as D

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
const ROWS = [[name => (c, K0, nothing) for (name, c) ∈ CELLS]; EXTRA]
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
