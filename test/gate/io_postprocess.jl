# IO and post-processing: patch integrals, forces, monitors against hand values, stop_when, the monitor contract,
# case.json and the overwrite refusal on every backend; exact checks, test_monitor, binary VTK, collections and
# landing steps on the CPU; the OpenFOAM writer, gather, read-back and VTK pieces + .pvtu on MPI.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Distribute as D
import XCALibre.Driver: update!, row, checkpoint_state, restore_state!, accumulates, setup, _bind_monitor as bind
const CL = Base.CoreLogging

quietly(f) = CL.with_logger(f, CL.NullLogger())
rank() = is_distributed(TB) ? D.MPI.Comm_rank(TB.comm) : 0
barrier() = is_distributed(TB) && D.MPI.Barrier(TB.comm)
shared_dir(tb) = is_distributed(tb) ? D.MPI.bcast(D.MPI.Comm_rank(tb.comm) == 0 ? mktempdir() : "", tb.comm; root=0) :
    mktempdir()
close_to(a, b; rtol) = maxdiff(a, b) <= rtol*scale(b)
mean_of(xs) = sum(xs)/length(xs)
const SIDES = (:left, :right, :bottom, :top)
with_monitors(config, ms) = (c = config; Configuration(; schemes=c.schemes, solvers=c.solvers, runtime=c.runtime, hardware=c.hardware, boundaries=c.boundaries, postprocess=ms))
read_series(dir, file, delim; header=true) =
    [parse.(Float64, split(l, delim; keepempty=false)) for l ∈ readlines(joinpath(dir, file))[1+header:end]]

# NEW SECTION: patch integrals on every backend
# graded towards the bottom wall: a face-count mean of the left patch differs from the area-weighted one
const G = let m = test_mesh_2d(12, 6; lengths=(0.06, 0.02))
    m.node_coords .= [SVector(c[1], 0.02*(c[2]/0.02)^2, 0.0) for c ∈ m.node_coords]
    compute_geometry!(m)
end
const UW, ROT_C, ROT_A, RPM = SVector(0.3, -0.05, 0.0), SVector(0.0, -0.01, 0.0), SVector(0.0, 0.0, 1.0), 300.0
const GAMMA, BETA = 150.0, 80.0
u_field(x, y, z) = SVector(0.4 + 30x + 200y, -0.1 + 5e4x*y, 0.0)
p_field(x, y, z) = 1.0 + 3x - 2y
u_lin(x, y, z) = SVector(GAMMA*y, BETA*x, 0.0)
lin_bc(c, t, i) = u_lin(c...)
wall_t(c, t, i) = t*UW
wall_rot(c, t, i) = -(2π*RPM/60)*(c - ROT_C) × ROT_A
u_left(c, t, i) = SVector(c[2], 2c[2], 0.0)
p_left(c, t, i) = c[2]

function force_case(tb)
    m = backend_mesh(tb, G)
    model = Physics(time=Transient(), fluid=Fluid{Incompressible}(nu=1e-3), turbulence=RANS{Laminar}(),
        energy=Energy{Isothermal}(), domain=m)
    initialise!(model.momentum.U, u_field)
    initialise!(model.momentum.p, p_field)
    cfg(bottom; left=DirichletFunction(:left, u_left), right=Zerogradient(:right), top=Zerogradient(:top)) =
        Configuration(solvers=(;), schemes=(;), runtime=Runtime(iterations=1, time_step=1, write_interval=-1),
            hardware=backend_hardware(tb), postprocess=nothing, boundaries=assign(region=m, (U=[left, right, bottom, top],
            p=[DirichletFunction(:left, p_left), Dirichlet(:right, 0.0), Zerogradient(:bottom), Zerogradient(:top)])))
    m, model, cfg
end

# viscous force on the bottom by condition, ∫ρτw dA, pressure force per patch, exact linear shear
function patch_forces(tb)
    m, model, cfg = force_case(tb)
    (; U, p) = model.momentum
    wall, wall2, fun = cfg(Wall(:bottom, collect(UW))), cfg(Wall(:bottom, collect(2UW))), cfg(DirichletFunction(:bottom, wall_t))
    rot = cfg(RotatingWall(:bottom; centre=collect(ROT_C), axis=collect(ROT_A), rpm=RPM))
    rotf, slip = cfg(DirichletFunction(:bottom, wall_rot)), cfg(Wall(:bottom, collect(UW)); top=Slip(:top))
    r = get_boundaries(m.boundaries)[boundary_index(model.boundary_info, :bottom)].IDs_range
    A, ρ = Array(m.faces.area[r]), model.fluid.rho[1]
    sv(v) = SVector{3}(v...)
    vf(patch, c; kw...) = sv(viscous_force(patch, model, c; kw...))
    shear(c; kw...) = (τ = first(wall_shear_stress(:bottom, model, c; kw...));
        ρ*sv(global_sum([sum(Array(getfield(τ, k).values) .* A) for k ∈ (:x, :y, :z)], m)))
    quietly() do
        out = [vf(:bottom, wall), vf(:bottom, wall2), vf(:bottom, fun; time=1.0), vf(:bottom, fun; time=2.0),
            vf(:bottom, rot), vf(:bottom, rotf), vf(:top, wall), vf(:top, slip), shear(wall), shear(fun; time=2.0),
            shear(rot), (sv(pressure_force(n, model, wall)) for n ∈ SIDES)...]
        initialise!(U, u_lin)
        lin = cfg(DirichletFunction(:bottom, lin_bc); left=DirichletFunction(:left, lin_bc),
            right=DirichletFunction(:right, lin_bc), top=DirichletFunction(:top, lin_bc))
        vcat(out, [vf(:bottom, lin), SVector(global_sum(sum(A), m), 0.0, 0.0)])
    end
end

@testset "patch integrals: wall conditions, shear stress, pressure force, area-weighted average" begin
    F = on_backend(patch_forces; rtol=1e-10)
    ≅(a, b) = norm(a - b) <= 1e-12*norm(b)
    @test norm(F[1]) > 0 && norm(F[5] - F[1]) > 0
    # the function is evaluated at the time given; RotatingWall equals its rotation velocity as a function
    @test F[3] ≅ F[1] && F[4] ≅ F[2] && F[6] ≅ F[5]
    @test iszero(F[8]) # a mirror patch carries no shear
    @test F[9] ≅ F[1] && F[10] ≅ F[2] && F[11] ≅ F[5] # wall_shear_stress integrates to viscous_force
    # pure shear γy is seen directly, βx only through the transposed term: ρν(γ+β)A
    @test F[16] ≈ [1e-3*(GAMMA + BETA)*F[17][1], 0.0, 0.0] rtol=1e-10 atol=1e-14
end

# NEW SECTION: patch reductions, Forces and SurfaceAverage on every backend
# p_ref, several patches, the moment point; :left lies on one rank of two, so the other adds zero
function reductions(tb)
    m, model, cfg = force_case(tb)
    wall = cfg(Wall(:bottom, collect(UW)))
    r = Region(:main, m, Clock(Float64), XCALibre.ModelPhysics.physics_fields(model), wall, model)
    x0 = SVector(0.01, 0.005, 0.0)
    F, Fx0 = forces(r, :bottom), forces(r, :bottom; point=x0)
    closed, closed7 = forces(r, SIDES), forces(r, SIDES; p_ref=7.0)
    open7 = forces(r, :left; p_ref=7.0).pressure - forces(r, :left).pressure
    A_left = surface_integral(r, :left, (f, d) -> 1.0)
    pf = PatchField(r, :left, (f, d) -> d.faces.centre[f][2])
    [F.pressure, F.viscous, F.moment, Fx0.moment - (F.moment - x0 × (F.pressure + F.viscous)),
        closed7.pressure - closed.pressure, open7 - SVector(7.0*1.0*A_left, 0.0, 0.0), SVector(A_left, 0.0, 0.0),
        surface_integral(r, :left, (f, d) -> d.faces.normal[f]), SVector(surface_integral(r, :right, (f, d) -> 2.0), 0.0, 0.0),
        surface_average(r, :U, :left), SVector(surface_average(r, :p, :left), sum(pf), surface_integral(pf)),
        SVector(surface_average(pf), volume_average(r, :p), 0.0), SVector{3}(volume_average(r, :U))]
end
function left_faces_min(tb)
    m, model, cfg = force_case(tb)
    r = Region(:main, m, Clock(Float64), (;), cfg(Wall(:bottom)), model)
    allreduce(r, min, length(patch_faces(r, :left)))
end

@testset "surface_integral, Forces (p_ref, several patches, moment), SurfaceAverage, PatchField" begin
    R = on_backend(reductions; rtol=1e-10)
    @test norm(R[1]) > 0 && norm(R[2]) > 0 && norm(R[3]) > 0
    @test norm(R[4]) <= 1e-12*norm(R[3]) # moment about x0 = moment about 0 - x0 × F
    @test norm(R[5]) <= 1e-12*norm(R[5] .+ 1) # uniform p_ref: no force on the closed boundary
    @test norm(R[6]) <= 1e-12*7*R[7][1] # open patch: ρ p_ref A along +x (outward normal -x)
    @test R[8] ≈ SVector(-R[7][1], 0.0, 0.0) rtol=1e-12
    @test R[11][1] ≈ R[12][1] rtol=1e-12 # p = y on :left: its mean is that of the face centres' y
    @test R[11][3] ≈ R[12][1]*R[7][1] rtol=1e-12 # area integral = mean × area
    is_distributed(TB) && @test left_faces_min(TB) == 0 # a rank owns no face of :left, yet joins every reduction
    # monitors write what the queries give at the end of a run; a tuple of patches names the series
    model, config = incompressible(TB; iterations=6)
    ms = [Forces(:bottom; p_ref=0.5), Forces((:bottom, :top)), SurfaceAverage(:p, :left), SurfaceAverage(:U, :right; weight=MassFlux())]
    dir = shared_dir(TB)
    sim = cd(() -> Simulation(model, with_monitors(config, ms)), dir)
    cd(() -> quietly(() -> run!(sim)), dir)
    F = forces(sim, :bottom; p_ref=0.5)
    Ft = forces(sim, (:bottom, :top))
    pl, Ur = surface_average(sim, :p, :left), surface_average(sim, :U, :right; weight=MassFlux())
    barrier()
    if rank() == 0
        last_row(f) = last(read_series(dir, "postProcessing/" * f, ','))
        @test last_row("forces_bottom.csv")[2:end] ≈ vcat(F.pressure, F.viscous, F.moment) rtol=1e-12
        @test last_row("forces_bottom_top.csv")[2:7] ≈ vcat(Ft.pressure, Ft.viscous) rtol=1e-12
        @test last_row("surfaceaverage_p_left.csv")[2] ≈ pl rtol=1e-12
        @test last_row("surfaceaverage_U_right.csv")[2:4] ≈ Ur rtol=1e-12
        @test length(read_series(dir, "postProcessing/forces_bottom.csv", ',')) == 6
    end
    # mass-weighted: Σ U ṁ / Σ ṁ by hand on the host
    if TB.name === :cpu
        r = get_boundaries(model.domain.boundaries)[boundary_index(model.boundary_info, :right)].IDs_range
        phi = only(last(p) for p ∈ sim.region.restart if first(p) === :phi).values
        Uf = XCALibre.Postprocess._boundary_values(sim.region, :U)
        XCALibre.Postprocess._surface_average(Uf, sim.region, :right, Area())
        @test Ur ≈ sum(Uf.φf[f]*phi[f] for f ∈ r)/sum(phi[f] for f ∈ r) rtol=1e-12
    end
end

# NEW SECTION: monitors by name and stop_when on every backend
host_faces(tb, m, patch) = get_boundaries(m.boundaries)[findfirst(b -> b.name === patch, get_boundaries(m.boundaries))].IDs_range
@testset "FlowRate, MassBalance, MomentumFlux, YPlus, Courant, FieldMinMax, VolumeAverage, ForceCoefficients" begin
    model, config = incompressible(TB; iterations=5, transient=true)
    ms = [FlowRate(:left), MassBalance(), MomentumFlux(:left; p_ref=0.1), YPlus(:bottom), Courant(),
        FieldMinMax(:p, :U), VolumeAverage(:p, :U), ForceCoefficients(:bottom; Uref=U_IN, Aref=0.06, lref=0.02),
        Forces(:bottom)]
    dir = shared_dir(TB)
    sim = cd(() -> Simulation(model, with_monitors(config, ms)), dir)
    cd(() -> quietly(() -> run!(sim)), dir)
    r = sim.region
    last_row(f) = last(read_series(dir, "postProcessing/" * f, ','))[2:end]
    # inflow U_in ⋅ ΣS on the Dirichlet inlet (a straight, tilted line); walls and symmetry carry none
    A_left = surface_integral(r, :left, (f, d) -> 1.0)
    n_left = surface_integral(r, :left, (f, d) -> d.faces.normal[f])/A_left
    Q = U_IN*n_left[1]*A_left
    pl = surface_average(sim, :p, :left)
    U, p = model.momentum.U, model.momentum.p
    Uc, pc = host_cells(TB, model.domain, U), host_cells(TB, model.domain, p)
    hm = TB.name === :cpu ? model.domain : channel_mesh()
    V = [c.volume for c ∈ hm.cells]
    ρ = model.fluid.rho[1]
    F = forces(sim, :bottom)
    if rank() == 0
        @test last_row("flowrate_left.csv")[1] ≈ Q rtol=1e-12
        mb = last_row("massbalance.csv")
        @test readlines(joinpath(dir, "postProcessing/massbalance.csv"))[1] == "time,left,right,bottom,top,total"
        @test mb[1] ≈ Q rtol=1e-12
        @test mb[3] == 0 && mb[4] == 0
        @test mb[5] ≈ sum(mb[1:4]) rtol=1e-12
        # stream thrust through the inlet: ρ(Q U_in x̂ + (p̄ - p_ref) n A), n uniform on the straight inlet
        @test last_row("momentumflux_left.csv") ≈ ρ*(Q*SVector(U_IN, 0.0, 0.0) + (pl - 0.1)*A_left*n_left) rtol=1e-10
        @test last_row("courant.csv") ≈ [maximum(norm.(Uc)*sim.clock.dt ./ sqrt.(V)),
            sum(norm.(Uc)*sim.clock.dt ./ sqrt.(V) .* V)/sum(V)] rtol=1e-12
        @test last_row("fieldminmax_p_U.csv") ≈ [minimum(pc), maximum(pc), minimum(norm.(Uc)), maximum(norm.(Uc))] rtol=1e-12
        @test last_row("volumeaverage_p_U.csv") ≈ vcat(sum(pc .* V), sum(Uc .* V))/sum(V) rtol=1e-12
        Fb = F.pressure + F.viscous
        q = ρ*U_IN^2*0.06/2
        @test last_row("coefficients_bottom.csv") ≈ [Fb[1]/q, Fb[2]/q, F.moment[3]/(q*0.02)] rtol=1e-12
    end
    # y⁺ by hand from the wall shear stress of today's function
    if TB.name === :cpu
        m = model.domain
        τ, _ = quietly(() -> wall_shear_stress(:bottom, model, config; time=sim.clock.time))
        rb = host_faces(TB, m, :bottom)
        yp = [(t = SVector(τ.x[k], τ.y[k], τ.z[k]); n = m.faces.normal[f]; m.faces.delta[f]*sqrt(norm(t - (t ⋅ n)*n))/1e-5)
            for (k, f) ∈ enumerate(rb)]
        A = m.faces.area[rb]
        @test last_row("yplus_bottom.csv") ≈ [minimum(yp), sum(yp .* A)/sum(A), maximum(yp)] rtol=1e-10
    end
end

# a settled inflow stops the run when its window is full; Below tests the size, so a stalled value never stops it
function stop_run(tb, stop; iterations=10, every=Iterations(1), checkpoint=nothing, restart=nothing, dir=shared_dir(tb))
    model, config = incompressible(tb; iterations)
    rt = Runtime(iterations=iterations, time_step=1, write_interval=-1, stop_when=stop)
    c = config
    cfg = Configuration(; schemes=c.schemes, solvers=c.solvers, runtime=rt, hardware=c.hardware, boundaries=c.boundaries, postprocess=[FlowRate(:left; every), MassBalance()])
    sim = cd(() -> Simulation(model, cfg; checkpoint, restart), dir)
    cd(() -> quietly(() -> run!(sim)), dir)
    sim
end

@testset "stop_when: Converged and Below on a monitor's series, combined, restart-safe" begin
    settled = Converged(:flowrate_left, :flow; window=3, rtol=1e-12)
    s = stop_run(TB, settled)
    @test s.status === :converged && s.clock.step == 3
    @test stop_run(TB, Converged(:flowrate_left, :flow; window=3, rtol=1e-12); every=Iterations(2)).clock.step == 6
    s = stop_run(TB, Below(:flowrate_left, :flow; tol=1e-20)) # settled but not small
    @test s.status === :max_iterations && s.clock.step == 10
    @test stop_run(TB, Below(:flowrate_left, :flow; tol=1.0)).clock.step == 1
    s = stop_run(TB, (Converged(), settled)) # every criterion met: residuals are not converged in 10
    @test s.status === :max_iterations
    @test stop_run(TB, (settled, Below(:flowrate_left, :flow; tol=1.0))).clock.step == 3
    @test_throws "no monitor named nope" stop_run(TB, Below(:nope, :flow; tol=1.0))
    @test_throws "no column" stop_run(TB, Below(:massbalance, :flow; tol=1.0))
    # the window continues from the checkpointed series: a restart after 2 steps stops at 3, as the straight run
    dir = shared_dir(TB)
    stop_run(TB, settled; iterations=2, checkpoint=Checkpoint(every=Iterations(2)), dir)
    s = stop_run(TB, settled; restart=LatestCheckpoint(), dir)
    @test s.status === :converged && s.clock.step == 3
end

# NEW SECTION: post-processing objects in one transient run, off cuda (theme time; the old suite ran them on the CPU only)
const PP_MESH = channel_mesh()
const NSTEP, DT = 12, 1/1024
const WINDOW = (start=3DT, stop=10DT, update_interval=2DT)
const W_ITERS = 3:2:9 # rows of Qcriterion and Probe; the accumulators take every step of the window
const A_ITERS = 3:10
const PROBE_AT = [0.0231, 0.0123, 0.0]
pp_inlet(c, t, i) = SVector(U_IN*(1 + 0.5cospi(2t/(NSTEP*DT))), 0.1U_IN*sinpi(2t/(NSTEP*DT)), 0.0)

# host samples of U, p and Q after every step, for exact references; Q is the bound Qcriterion's, set once the simulation is built
struct Recorder{B,M,V,S} <: AbstractMonitor
    tb::B
    mesh::M
    U::V
    p::S
    Q::Base.RefValue{Any}
    samples::Vector{Any}
end
update!(r::Recorder, region) = (push!(r.samples,
    (host_cells(r.tb, r.mesh, r.U), gather_cells(r.tb, r.mesh, r.p), gather_cells(r.tb, r.mesh, r.Q[]))); nothing)

function pp_run(tb)
    m = backend_mesh(tb, PP_MESH)
    model = Physics(time=Transient(), fluid=Fluid{Incompressible}(nu=1e-5), turbulence=RANS{Laminar}(),
        energy=Energy{Isothermal}(), domain=m)
    (; U, p) = model.momentum
    host = tb.name === :cuda ? PP_MESH : m
    rec = Recorder(tb, m, U, p, Ref{Any}(), Any[])
    pp = [FieldAverage(U; name="U_mean"), FieldAverage(p; name="p_mean", WINDOW...),
        FieldRMS(U; name="U_rms", WINDOW...), ReynoldsStress(U; WINDOW...), Qcriterion(U; location=AtCell(), WINDOW...),
        Probe(U, host; location=PROBE_AT, name="probe_U"), Probe(:p; location=PROBE_AT, name="probe_p", output=TXT(), WINDOW...),
        rec]
    bcs = (U=[DirichletFunction(:left, pp_inlet), Extrapolated(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)],
        p=[Extrapolated(:left), Dirichlet(:right, 0.0), Wall(:bottom), Symmetry(:top)])
    config = Configuration(solvers=(U=tight(Bicgstab(), 1.0), p=tight(Cg(), 1.0)),
        schemes=(U=Schemes(time=Euler, divergence=Upwind), p=Schemes(time=Euler)),
        runtime=Runtime(iterations=NSTEP, time_step=DT, write_interval=-1), hardware=backend_hardware(tb),
        boundaries=assign(region=m, bcs), postprocess=pp)
    initialise!(U, [U_IN, 0.0, 0.0])
    initialise!(p, 0.0)
    dir = shared_dir(tb)
    sim = cd(() -> quietly(() -> Simulation(model, config)), dir)
    bound = [s.monitor for s ∈ sim.monitors]
    rec.Q[] = bound[5].Q
    cd(() -> quietly(() -> run!(sim)), dir)
    m, bound, dir
end

# accumulated fields, each scaled by its own size so the small ones are compared too
function accumulated(tb, m, pp)
    f = (pp[1].mean.x, pp[1].mean.y, pp[2].mean, pp[3].rms.x, pp[3].rms.y, pp[4].rs.xx, pp[4].rs.xy, pp[4].rs.yy, pp[5].Q)
    [(v = gather_cells(tb, m, a.values); v ./ maximum(abs, v)) for a ∈ f]
end

TB.name === :cuda || @testset "FieldAverage, FieldRMS, ReynoldsStress, Qcriterion and Probe in one run" begin
    m, pp, dir = pp_run(TB)
    on_backend(tb -> tb === TB ? accumulated(TB, m, pp) : accumulated(tb, pp_run(tb)[1:2]...); rtol=1e-6)
    S = pp[end].samples
    @test length(S) == NSTEP
    Us, ps, Qs = first.(S), getindex.(S, 2), last.(S)
    comp(k, it) = [getindex.(Us[i], k) for i ∈ it]
    cov(j, k) = mean_of([a .* b for (a, b) ∈ zip(comp(j, A_ITERS), comp(k, A_ITERS))]) .-
        mean_of(comp(j, A_ITERS)) .* mean_of(comp(k, A_ITERS))
    @test close_to(host_cells(TB, m, pp[1].mean), mean_of(Us); rtol=1e-12)
    @test close_to(gather_cells(TB, m, pp[2].mean), mean_of(ps[A_ITERS]); rtol=1e-12)
    g(f) = gather_cells(TB, m, f)
    @test all(maximum(cov(k, k)) > 1e-6U_IN^2 for k ∈ 1:2) # the inlet oscillates
    @test close_to(g(pp[3].rms.x).^2, cov(1, 1); rtol=1e-8) && close_to(g(pp[3].rms.y).^2, cov(2, 2); rtol=1e-8)
    @test close_to(g(pp[4].rs.xx), cov(1, 1); rtol=1e-8) && close_to(g(pp[4].rs.xy), cov(1, 2); rtol=1e-8) &&
        close_to(g(pp[4].rs.yy), cov(2, 2); rtol=1e-8)
    # Q is computed on the window only and keeps its last value outside it
    @test all(iszero, Qs[1]) && [k for k ∈ 2:NSTEP if Qs[k] != Qs[k-1]] == collect(W_ITERS)
    barrier()
    if rank() == 0 # one row per sample, written once
        nearest = argmin(i -> norm(PP_MESH.cells[i].centre - PROBE_AT), eachindex(PP_MESH.cells))
        rowsU = split.(readlines(joinpath(dir, "postProcessing", "probe_U.csv"))[2:end], ',')
        rowsp = split.(readlines(joinpath(dir, "postProcessing", "probe_p.txt")), ' ')
        @test length(rowsU) == NSTEP && length(rowsp) == length(W_ITERS)
        @test parse.(Float64, rowsU[end][2:4]) == Us[end][nearest]
        @test parse(Float64, rowsp[end][2]) == ps[last(W_ITERS)][nearest] && parse(Float64, rowsp[1][1]) ≈ 3DT
    end
end

# NEW SECTION: accumulators weighted by the time step
# a mean of 10 with fluctuations of 0.01: mean_sq - mean^2 loses most digits in Float32
const ACC_DT = (0.5, 0.25, 1.0, 0.125, 0.75, 0.375)
acc_x(id, k) = 10 + 0.01sinpi(0.3k + 0.1id)
acc_U(id, k) = SVector(acc_x(id, k), -2 + 0.02cospi(0.7k + 0.05id), 0.005sinpi(0.9k + 0.2id))
cell_ids(tb, m) = is_distributed(tb) ? Array(m.orig_cells) : collect(eachindex(m.cells))
set_cells!(f::ScalarField, v) = copyto!(f.values, v)
set_cells!(f::VectorField, v) = foreach((c, k) -> copyto!(c.values, getindex.(v, k)), (f.x, f.y, f.z), 1:3)
weighted(w, xs) = sum(w .* xs)/sum(w)

@testset "FieldAverage, FieldRMS, ReynoldsStress weight samples by their step: Float64 and Float32" begin
    for (F, rtol) ∈ ((Float64, 1e-12), (Float32, 1e-3))
        m = backend_mesh(TB, convert_mesh_float(PP_MESH, F))
        U, p, ids = VectorField(m), ScalarField(m), cell_ids(TB, m)
        region = Region(:main, m, Clock(F), (; U, p), (hardware=backend_hardware(TB),))
        a, r, rs = bind.((FieldAverage(:U; name="a"), FieldRMS(:p; name="r"), ReynoldsStress(:U)), Ref(region))
        for (k, dt) ∈ enumerate(ACC_DT)
            region.clock.dt = dt
            set_cells!(p, F[acc_x(i, k) for i ∈ ids])
            set_cells!(U, [F.(acc_U(i, k)) for i ∈ ids])
            update!.((a, r, rs), Ref(region))
        end
        @test checkpoint_state(a).weight == sum(Float64.(F.(ACC_DT)))
        w = Float64.(F.(ACC_DT))
        n = length(PP_MESH.cells)
        xs = [Float64.(F.(acc_x.(1:n, k))) for k ∈ eachindex(ACC_DT)]
        Us = [[Float64.(F.(acc_U(i, k))) for i ∈ 1:n] for k ∈ eachindex(ACC_DT)]
        Um, xm = weighted(w, Us), weighted(w, xs)
        @test close_to(host_cells(TB, m, a.mean), Um; rtol=rtol/10)
        @test close_to(gather_cells(TB, m, r.rms), sqrt.(weighted(w, [(x .- xm).^2 for x ∈ xs])); rtol)
        @test close_to(host_cells(TB, m, rs.rs), weighted(w, [[(u - um)*(u - um)' for (u, um) ∈ zip(v, Um)] for v ∈ Us]); rtol)
    end
end

# p after every step, with the step it closes
struct Sampler{B,M,S} <: AbstractMonitor
    tb::B
    mesh::M
    p::S
    samples::Vector{Any}
end
update!(r::Sampler, region) = (push!(r.samples, (region.clock.time, region.clock.dt, gather_cells(r.tb, r.mesh, r.p))); nothing)

@testset "accumulators over uneven steps: a window in flow time, the first sample weighted by its whole step" begin
    model, config = incompressible(TB; iterations=8, transient=true)
    dts = 2e-4 .* (1, 0.5, 2, 0.25, 1.5, 3, 0.75, 1)
    rec = Sampler(TB, model.domain, model.momentum.p, Any[])
    (; p) = model.momentum
    window = (start=4e-4, stop=1.7e-3) # opens in the third step, closes after the sixth
    ms = [FieldAverage(p; name="p_mean", window...), # today's bare flow times and the schedules they become
        FieldRMS(p; name="p_rms", start=AtTime(window.start), stop=AtTime(window.stop), update_interval=TimeInterval(6e-4)), rec]
    dir = shared_dir(TB)
    sim = cd(() -> quietly(() -> Simulation(model, with_monitors(config, ms))), dir)
    cd(() -> quietly(() -> (start_run!(sim); foreach(dt -> step!(sim; dt), dts); finish!(sim))), dir)
    a, r = sim.monitors[1].monitor, sim.monitors[2].monitor
    S = filter(s -> s[1] + 1e-6s[2] >= window.start && s[1] - 1e-6s[2] <= window.stop, rec.samples)
    @test length(S) == 4 && S[1][2] == 4e-4
    w, xs = [s[2] for s ∈ S], [s[3] for s ∈ S]
    xm = weighted(w, xs)
    @test checkpoint_state(a).weight ≈ sum(w) && checkpoint_state(r).weight ≈ sum(w)
    @test close_to(gather_cells(TB, model.domain, a.mean), xm; rtol=1e-12)
    @test close_to(gather_cells(TB, model.domain, r.rms), sqrt.(weighted(w, [(x .- xm).^2 for x ∈ xs])); rtol=1e-8)
end

# NEW SECTION: the monitor contract on every backend
# samples taken (state) and the sum of p over the cells; A: updated every step of the window
struct PSum{A,E,S1,S2,F} <: AbstractMonitor
    name::String
    every::E
    start::S1
    stop::S2
    format::F
    n::Base.RefValue{Int}
end
PSum(name; accumulate=false, every=Iterations(1), start=nothing, stop=nothing, format=CSV()) =
    PSum{accumulate,typeof(every),typeof(start),typeof(stop),typeof(format)}(name, every, start, stop, format, Ref(0))
accumulates(::Type{<:PSum{true}}) = true
setup(m::PSum, region) = (m.n[] = 0; m)
update!(m::PSum, region) = (m.n[] += 1; nothing)
row(m::PSum, region) = (n=m.n[], total=allreduce(region, +, sum(Array(region.fields.p.values)[1:n_owned_cells(region.domain)])))
checkpoint_state(m::PSum) = (n=m.n[],)
restore_state!(m::PSum, data) = (m.n[] = data.n; nothing)
struct Bare <: AbstractMonitor end
struct HalfState <: AbstractMonitor end
checkpoint_state(::HalfState) = (n=1,)

@testset "monitor contract: schedules, windows, series files, state" begin
    model, config = incompressible(TB; iterations=10)
    sampled = PSum("sampled"; every=Iterations(2), start=AtIteration(3), stop=AtIteration(9))
    summed = PSum("summed"; accumulate=true, every=Iterations(3), start=AtIteration(2), stop=AtIteration(8), format=TextTable())
    plain = PSum("plain"; format=TXT())
    probe = quietly(() -> Probe(model.momentum.p, TB.name === :cuda ? channel_mesh() : model.domain; location=PROBE_AT, name="probe"))
    dir = shared_dir(TB)
    sim = cd(() -> Simulation(model, with_monitors(config, [sampled, summed, plain, probe])), dir)
    # 4 steps, then a second run of the same simulation: series continue, each row on disk when written
    cd(() -> quietly(() -> (start_run!(sim); foreach(_ -> step!(sim), 1:4))), dir)
    rank() == 0 && @test length(readlines(joinpath(dir, "postProcessing", "plain.txt"))) == 4
    cd(() -> quietly(() -> (finish!(sim); run!(sim))), dir)
    @test sim.clock.step == 10
    # one entry per due step, with the samples taken so far; restored state replaces an update's
    @test checkpoint_state(sampled) == (n=4,) && checkpoint_state(summed) == (n=7,) && checkpoint_state(plain) == (n=10,)
    update!(sampled, sim.region)
    restore_state!(sampled, (n=4,))
    @test checkpoint_state(sampled) == (n=4,)
    p_total = sum(gather_cells(TB, model.domain, model.momentum.p))
    barrier()
    if rank() == 0
        @test readlines(joinpath(dir, "postProcessing", "sampled.csv"))[1] == "time,n,total"
        @test split(readlines(joinpath(dir, "postProcessing", "summed.dat"))[1]) == ["time", "n", "total"]
        a, b = read_series(dir, "postProcessing/sampled.csv", ','), read_series(dir, "postProcessing/summed.dat", ' ')
        c = read_series(dir, "postProcessing/plain.txt", ' '; header=false)
        @test first.(a) == [3, 5, 7, 9] && getindex.(a, 2) == [1, 2, 3, 4] # every 2 from the start, to the stop
        @test first.(b) == [2, 5, 8] && getindex.(b, 2) == [1, 4, 7] # updated every step, written every 3
        @test first.(c) == 1:10 && getindex.(c, 2) == 1:10
        @test first.(read_series(dir, "postProcessing/probe.csv", ',')) == 1:10 # appended, one header
        @test isapprox(c[end][3], p_total; rtol=1e-12) # reduced over the ranks
        @test !isfile(joinpath(dir, "residuals.csv")) # no output: only the series
    end
    # the root's value on every rank
    @test broadcast(sim.region, 10rank() + 1) == 1 && broadcast(sim.region, 10rank() + 1; root=is_distributed(TB) ? 2 : 1) ==
        (is_distributed(TB) ? 11 : 1)
    @test broadcast(sim.region, (rank(), [1.0])) == (0, [1.0])
    @test is_root(sim.region) == (rank() == 0)
    # named errors when the simulation is built: a required method missing, a bare number for a schedule; a state
    # without restore
    m2, c2 = incompressible(TB; iterations=1)
    err = try Simulation(m2, with_monitors(c2, [Bare()])); nothing catch e e end
    @test err isa XCALibre.Driver.MissingMethodError && err.f === :update!
    @test_throws "Iterations(n) or TimeInterval" Simulation(m2, with_monitors(c2, [PSum("x"; every=2)]))
    @test_throws XCALibre.Driver.MissingMethodError restore_state!(HalfState(), (n=1,))
end

@testset "monitor contract: a time schedule fires on flow time" begin
    model, config = incompressible(TB; iterations=10, transient=true) # dt 2e-4
    timed = PSum("timed"; every=TimeInterval(4e-4), start=AtTime(6e-4), stop=AtTime(1.6e-3))
    dir = shared_dir(TB)
    cd(() -> quietly(() -> run!(Simulation(model, with_monitors(config, [timed])))), dir)
    barrier()
    if rank() == 0
        a = read_series(dir, "postProcessing/timed.csv", ',')
        @test isapprox(first.(a), [6e-4, 1e-3, 1.4e-3]; rtol=1e-9) && getindex.(a, 2) == [1, 2, 3]
    end
end

# NEW SECTION: host-only rows
if TB.name === :cpu
    @testset "today's windows: flow time when transient, iterations when steady" begin
        U = VectorField(PP_MESH)
        window(o) = (o.start, o.stop, o.every)
        conv(o, transient) = XCALibre._legacy_monitor(o, transient, 20, (; U))
        for make ∈ (kw -> FieldAverage(U; name="a", kw...), kw -> FieldRMS(U; name="r", kw...), kw -> ReynoldsStress(U; kw...),
                kw -> Qcriterion(U; kw...), kw -> quietly(() -> Probe(U, PP_MESH; location=PROBE_AT, name="p", kw...)))
            @test window(conv(make((;)), true)) == (nothing, nothing, Iterations(1))
            @test window(conv(make(WINDOW), true)) == (AtTime(3DT), AtTime(10DT), TimeInterval(2DT))
            @test_throws "must be ≥ start" conv(make((start=2DT, stop=DT)), true)
            @test window(conv(make((start=2, stop=8, update_interval=3)), false)) == (AtIteration(2), AtIteration(8), Iterations(3))
            @test_throws ArgumentError conv(make((start=2.5,)), false)
            @test window(conv(make((start=AtTime(0.5), update_interval=Iterations(2))), true)) == (AtTime(0.5), nothing, Iterations(2))
        end
    end

    @testset "Qcriterion of solid-body rotation is 1" begin
        U = VectorField(PP_MESH)
        gradU = Grad(U; mesh=PP_MESH, bcs=Prefilled())
        @test transpose(gradU)[1] == XCALibre.T(gradU)[1] # T(gradU) kept until 0.8.0 (B11)
        gradU.result.xy.values .= 1.0 # zero strain, |Ω|² = 2
        gradU.result.yx.values .= -1.0
        region = Region(:main, PP_MESH, Clock(Float64), (; U), (hardware=backend_hardware(TB),))
        @test_throws "flow case" setup(Qcriterion(:U), region)
        XCALibre.Simulate.restart_data!(region, :gradU, gradU.result) # as a flow algorithm marks it
        q = bind(Qcriterion(:U), region)
        update!(q, region)
        @test all(≈(1.0), q.Q.values)
    end

    @testset "today's monitors allocate in setup: the constructor records names and options" begin
        U = VectorField(PP_MESH)
        for m ∈ (FieldAverage(:U; name="a"), FieldRMS(:U; name="r"), ReynoldsStress(:U), Qcriterion(:U),
                Probe(:U; location=PROBE_AT, name="p"))
            @test !any(f -> getfield(m, f) isa Union{AbstractField,DenseArray,Base.RefValue}, fieldnames(typeof(m)))
        end
        # today's field-object form holds the caller's field and becomes its name when bound by run!(model, config)
        a = FieldAverage(U; name="a")
        @test a.field === U && a.mean === nothing
        b = XCALibre._legacy_monitor(a, false, 4, (; p=ScalarField(PP_MESH), U))
        @test b.field === :U && b.start == AtIteration(1) && b.every == Iterations(1)
        @test_throws "not a field of the model" XCALibre._legacy_monitor(a, false, 4, (; p=ScalarField(PP_MESH)))
        @test_throws "by name" setup(a, Region(:main, PP_MESH, Clock(Float64), (; U), (;)))
        @test_throws "vector field" setup(ReynoldsStress(:p), Region(:main, PP_MESH, Clock(Float64), (; p=ScalarField(PP_MESH)), (;)))
        # 0.8 forms: default names, the probe point positional; a constant has no cell values to average
        @test FieldAverage(:U).name == "U_mean" && FieldRMS(:p).name == "p_rms" && collect(Probe(:p, PROBE_AT).point) == PROBE_AT
        @test XCALibre.Driver.series_file(Probe(:p, PROBE_AT; every=Iterations(2))) == joinpath("postProcessing", "probe_p.csv")
        # a monitor reads cell values: a constant or node field is refused by name, also by a probe
        r = Region(:main, PP_MESH, Clock(Float64), (; nu=ConstantScalar(1.0), Q=NodeScalarField(PP_MESH)), (;))
        @test_throws "cell scalar or vector" bind(FieldAverage(:nu), r)
        @test_throws "cell values of `Q`" bind(Probe(:Q, (0.5, 0.5, 0.0)), r)
        # two monitors of one name would share a file
        @test_throws "two monitors are named probe_p" XCALibre.Driver._bind_monitors((Probe(:p, PROBE_AT), Probe(:p, 2PROBE_AT)), r)
        # transient files by time in the time's own precision
        @test XCALibre.IOFormats._vtk_name(4, 4*2f-4) == "time_0.0008" && XCALibre.IOFormats._vtk_name(3, 0.1 + 0.2) == "time_0.3"
    end

    @testset "today's monitors pass test_monitor" begin
        U, p, every2 = m -> m.momentum.U, m -> m.momentum.p, (update_interval=0.02,)
        for make ∈ (m -> FieldAverage(U(m); name="U_mean"), m -> FieldRMS(p(m); name="p_rms", every2...),
                m -> ReynoldsStress(U(m); start=0.02), m -> Qcriterion(U(m); location=AtCell(), every2...), m -> Qcriterion(:U),
                m -> Probe(U(m), m.domain; location=[0.5, 0.5, 0.0], name="probe_U", every2...))
            quietly(() -> test_monitor(make, () -> cavity_case(transient=true, iterations=6)))
        end
        for m ∈ (Forces((:top, :bottom); p_ref=1.0, every=Iterations(2)), SurfaceAverage(:U, :top),
                ForceCoefficients(:top; Uref=1.0, Aref=1.0), YPlus(:top), Courant(every=Iterations(3)), FlowRate(:left),
                MassBalance(), FieldMinMax(:p, :U), VolumeAverage(:U), MomentumFlux(:top; p_ref=1.0))
            quietly(() -> test_monitor(m, () -> cavity_case(transient=true, iterations=6)))
        end
    end

    # the fields the removed save_output methods wrote (recorded at d354fa40), by model and fluid: incompressible,
    # weakly compressible, compressible, supersonic; the fingerprint files check the rest byte for byte
    @testset "fields of today's cases written, in order" begin
        written = (RANS{Laminar}() => ("U p", "U p rho T", "U p rho T", "U p rho T"),
            RANS{KOmega}() => ("U p k omega nut", ("U p rho T k omega nut" for _ ∈ 1:3)...),
            RANS{KOmegaSST}(walls=(:bottom,)) => ("U p k omega nut y", ("U p rho T k omega nut y" for _ ∈ 1:3)...),
            RANS{KOmegaLKE}(Tu=0.01, walls=(:bottom,)) => Tuple("U p k omega kl nut y" for _ ∈ 1:4),
            LES{Smagorinsky}() => ("U p nut", "U p nut he rho", "U p nut he rho", "U p nut T rho"),
            LES{WALE}() => ("U p nut", "U p nut he rho", "U p nut he rho", "U p nut T rho"),
            LES{KEquation}() => ("U p k nut", ("U p k nut T" for _ ∈ 1:3)...))
        part = Dict("U" => :momentum, "p" => :momentum, "rho" => :fluid, "T" => :energy, "he" => :energy)
        mesh = test_mesh_3d(3, 3, 3)
        fluid(F) = F === Incompressible ? Fluid{F}(nu=1e-5) : Fluid{F}(nu=1e-5, cp=1005.0, gamma=1.4, Pr=0.7)
        energy(F) = F === Incompressible ? Energy{Isothermal}() : Energy{SensibleEnthalpy}(Tref=288.15)
        for (turbulence, names) ∈ written, (F, expected) ∈ zip((Incompressible, WeaklyCompressible, Compressible, SupersonicFlow), names)
            model = quietly(() -> Physics(; time=Transient(), fluid=fluid(F), turbulence, energy=energy(F), domain=mesh))
            out = XCALibre._legacy_output(model)
            @test join(String.(first.(out)), " ") == expected
            # `he` is the temperature, as today
            source(n) = getproperty(getproperty(model, get(part, n, :turbulence)), n == "he" ? :T : Symbol(n))
            @test all(last(o) === source(String(first(o))) for o ∈ out)
        end
    end

    @testset "viscous force by hand; stress_tensor and wall_shear_stress positions" begin
        m, model, cfg = force_case(TB)
        (; U) = model.momentum
        wall, fun, wall2 = cfg(Wall(:bottom, collect(UW))), cfg(DirichletFunction(:bottom, wall_t)), cfg(Wall(:bottom, collect(2UW)))
        # -ρνA(∇U_b + ∇U_bᵀ - ⅔tr(∇U_b)I)⋅n with the normal part of the Gauss cell gradient from the condition
        function by_hand(patch, Ub, config)
            gradU = Grad(U; mesh=m, bcs=config.boundaries.U); grad!(gradU)
            (; faces, boundary_cellsID) = m
            sum(m.boundaries[boundary_index(m.boundaries, patch)].IDs_range) do f
                c, n = boundary_cellsID[f], faces.normal[f]
                M = gradU[c] + ((Ub === nothing ? zero(U[c]) : (Ub - U[c])/faces.delta[f]) - gradU[c]*n)*n'
                -1e-3*faces.area[f]*((M + M' - (2/3)*tr(M)*I)*n)
            end
        end
        quietly() do
            @test viscous_force(:bottom, model, wall) ≈ by_hand(:bottom, UW, wall) rtol=1e-12
            @test viscous_force(:bottom, model, cfg(Dirichlet(:bottom, collect(UW)))) == viscous_force(:bottom, model, wall)
            @test viscous_force(:top, model, wall) ≈ by_hand(:top, nothing, wall) rtol=1e-12 # zero gradient: transposed term
            r = m.boundaries[boundary_index(m.boundaries, :bottom)].IDs_range
            @test last(wall_shear_stress(:bottom, model, wall)) == m.faces.centre[r]
            R(c; kw...) = stress_tensor(U, 1e-3, ScalarField(m), c; kw...).xy.values
            @test isapprox(R(fun; time=1.0), R(wall); rtol=1e-12) && isapprox(R(fun; time=2.0), R(wall2); rtol=1e-12)
            @test !(R(wall2) ≈ R(wall))
        end
    end
end

# a binary .vtu read back: its DataArrays by name (points under "points"), flat
function read_vtu(file)
    s = read(file)
    i = findfirst(b"<AppendedData encoding=\"raw\">", s).stop
    base = findnext(==(UInt8('_')), s, i) + 1
    T = Dict("Float64" => Float64, "Float32" => Float32, "Int64" => Int64, "Int32" => Int32, "UInt8" => UInt8)
    tags = eachmatch(r"<DataArray type=\"(\w+)\"(?: Name=\"(\w+)\")? NumberOfComponents=\"\d+\" format=\"appended\" offset=\"(\d+)\"/>",
        String(s[1:i]))
    Dict(something(t[2], "points") => (o = base + parse(Int, t[3]); n = Int(reinterpret(UInt64, s[o:o+7])[1]);
        collect(reinterpret(T[t[1]], s[o+8:o+7+n]))) for t ∈ tags)
end

# NEW SECTION: OpenFOAM writer on CPU and MPI; decomposed reader and migration on MPI
const BOX = test_mesh_3d(6, 3, 3; lengths=(0.06, 0.02, 0.02), jitter=0.1)
const BOX_WALLS = (:bottom, :top, :back, :front)
box_bcs(m) = assign(region=m, (U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Extrapolated(:right), [Wall(w, [0.0, 0.0, 0.0]) for w ∈ BOX_WALLS]...],
    p=[Extrapolated(:left), Dirichlet(:right, 0.0), [Wall(w) for w ∈ BOX_WALLS]...]))
box_u(x, y, z) = SVector(x, y, z)

if TB.name !== :cuda
    @testset "OpenFOAM writer: fields without conditions zero-gradient, post-processed fields" begin
        m = backend_mesh(TB, BOX)
        bcs = box_bcs(m)
        U, p, rho = VectorField(m), ScalarField(m), ScalarField(m)
        initialise!(m, U, box_u)
        initialise!(rho, 1.2)
        dir = shared_dir(TB)
        cd(dir) do
            w = quietly(() -> initialise_writer(OpenFOAM(), m))
            quietly(() -> write_results(5, 5, m, w, bcs, ("U", U, SI.velocity), ("p", p, SI.pressure), ("rho", rho, SI.density)))
            quietly(() -> save_postprocessing(5, 5, m, w, bcs, ("U_mean", VectorField(m)), ("Q_nodes", NodeScalarField(m))))
            t = is_distributed(TB) ? "processor$(rank())/5" : "5"
            @test all(f -> isfile(joinpath(t, f)), ("U", "p", "rho", "U_mean", "Q_nodes"))
            q = read(joinpath(t, "Q_nodes"), String)
            @test occursin("pointScalarField", q) && occursin("type processor", q) == (is_distributed(TB) && !isempty(m.procs))
            txt = read(joinpath(t, "rho"), String)
            bf = txt[findfirst("boundaryField", txt).stop:end]
            @test all(occursin(String(n), bf) for n ∈ (:left, :right, BOX_WALLS...)) && count("zeroGradient", bf) == 6
            @test occursin("type processor", bf) == (is_distributed(TB) && !isempty(m.procs))
            TB.name === :cpu && @test occursin("[1 -3 0 0 0 0 0]", txt)
            if is_distributed(TB)
                n = m.partition.n_owned
                @test length(D._read_foam_lists(joinpath(t, "U_mean"), SVector{3,Float64})[1]) == n
                npts = parse(Int, match(r"nPoints: (\d+)", read(joinpath("processor$(rank())", "constant", "polyMesh", "owner"), String))[1])
                @test length(D._read_foam_lists(joinpath(t, "Q_nodes"), Float64)[1]) == npts
                @test D._read_foam_lists(joinpath(t, "U"), SVector{3,Float64})[1] ≈ [c.centre for c ∈ m.cells[1:n]] rtol=1e-14
            end
        end
        if TB.name === :mpi
            barrier()
            gU, ux, uz = gather(U, m), gather_cells(TB, m, U.x.values), gather_cells(TB, m, U.z.values) # collective
            rank() == 0 && @test gU.x == ux && gU.z == uz
            # the written case reads back per rank with no global mesh
            dm2 = quietly(() -> distribute(FOAMCase(dir); comm=TB.comm))
            p1, p2 = m.partition, dm2.partition
            @test (p2.n_owned, p2.n_ghost, p2.row_start, p2.row_end) == (p1.n_owned, p1.n_ghost, p1.row_start, p1.row_end)
            @test p2.local_to_global == p1.local_to_global && p2.owner == p1.owner && dm2.orig_cells == m.orig_cells
            procs(d) = [(q.neighbour, q.send_cells, q.recv_ghosts) for q ∈ d.procs]
            @test procs(dm2) == procs(m) && [b.name for b ∈ dm2.boundaries] == [b.name for b ∈ m.boundaries]
            @test maximum(i -> norm(dm2.cells[i].centre - m.cells[i].centre), eachindex(m.cells)) < 1e-12
            @test maximum(i -> abs(dm2.cells[i].volume/m.cells[i].volume - 1), eachindex(m.cells)) < 1e-10
            # migrating a FOAMCase part (each side oriented its interface faces itself) must not double any face
            order = sortperm([c.centre[1] for c ∈ BOX.cells])
            slabs = zeros(Int, length(order))
            foreach(((i, c),) -> slabs[c] = (i - 1)*D.MPI.Comm_size(TB.comm) ÷ length(order), enumerate(order))
            dm3 = quietly(() -> D._migrate(dm2, slabs[dm2.orig_cells[1:dm2.partition.n_owned]]))
            @test length(dm3.faces) == length(extract_subdomain(BOX, slabs .+ 1, rank() + 1; comm=TB.comm).faces)
            q = ScalarField(dm3)
            initialise!(dm3, q, p_field)
            @test check_ghosts(dm3, q) == 0
            # VTK pieces of the owned cells and a .pvtu: every cell once (a field holding the global cell id)
            id = ScalarField(m)
            id.values .= dm2.orig_cells
            cd(dir) do
                write_results(1, 1, m, initialise_writer(VTK(), m), bcs, ("id", id))
                barrier()
                if rank() == 0
                    pieces = [read_vtu(joinpath("iteration_1", "iteration_1_$r.vtu")) for r ∈ 0:D.MPI.Comm_size(TB.comm)-1]
                    @test sort!(reduce(vcat, [pc["id"] for pc ∈ pieces])) == 1:length(BOX.cells)
                    @test count("<Piece Source", read("iteration_1.pvtu", String)) == length(pieces)
                end
            end
            # some rank holds no face of a patch: the integrals above summed an empty range
            empties = [Int(isempty(b.IDs_range)) for b ∈ get_boundaries(backend_mesh(TB, G).boundaries)]
            @test any(>(0), D.MPI.Allreduce(empties, +, TB.comm))
        end
    end
end

# NEW SECTION: area-weighted boundary_average
function patch_means(tb)
    m, model, cfg = force_case(tb)
    c = cfg(Wall(:bottom, collect(UW)))
    quietly(() -> [boundary_average(:left, model.momentum.U, c.boundaries.U, c),
        SVector(boundary_average(:left, model.momentum.p, c.boundaries.p, c), 0.0, 0.0)])
end

@testset "boundary_average is area weighted" begin
    # exact for a linear profile on a graded patch, where the face-count mean is not
    ly = [G.faces[f].centre[2] for f ∈ G.boundaries[boundary_index(G.boundaries, :left)].IDs_range]
    @test abs(mean_of(ly) - 0.01) > 1e-3
    Ubar, pbar = on_backend(patch_means; rtol=1e-12)
    @test norm(Ubar - SVector(0.01, 0.02, 0.0)) <= 1e-12*0.02 && isapprox(pbar[1], 0.01; rtol=1e-12)
end

# NEW SECTION: output files: binary VTK, the collection of written steps, adaptive steps landing on write times
ascii_array(txt, name) = parse.(Float64, split(match(Regex("Name=\"$name\"[^>]*>([^<]*)<"), txt)[1]))
interleaved(fs...) = vec(permutedims(reduce(hcat, (Array(f.values) for f ∈ fs))))
collection(file) = XCALibre.IOFormats._read_collection(file)
channel_output(; iterations, output, kw...) = (c = incompressible(TB; iterations, transient=true, kw...);
    Simulation(c[1], c[2]; output))

TB.name === :cpu && @testset "binary vtu equals the ASCII values; .pvd/.vtk.series list the written steps; adaptive steps land" begin
    for mesh ∈ (test_mesh_3d(3, 2, 2; jitter=0.1), test_mesh_2d(4, 3; cells=:tri), test_mesh_2d(3, 2; float_type=Float32, integer_type=Int64))
        U, p = VectorField(mesh), ScalarField(mesh)
        initialise!(mesh, U, box_u)
        initialise!(mesh, p, p_field)
        cd(mktempdir()) do
            write_results(2, 2, mesh, quietly(() -> initialise_writer(VTK(binary=true), mesh)), nothing, ("U", U), ("p", p))
            b = read_vtu("iteration_2.vtu")
            @test b["p"] == Array(p.values) && b["U"] == interleaved(U.x, U.y, U.z)
            @test eltype(b["points"]) == eltype(p.values) && eltype(b["connectivity"]) == eltype(mesh.cell_nodes)
            if mesh isa Mesh3
                write_results(3, 3, mesh, quietly(() -> initialise_writer(VTK(binary=false), mesh)), nothing, ("U", U), ("p", p))
                txt = read("iteration_3.vtu", String)
                @test all(n -> b[n] == ascii_array(txt, n), ("connectivity", "offsets", "faces", "faceoffsets", "U", "p"))
            else
                @test b["types"] == UInt8[length(c.nodes_range) == 3 ? 5 : 9 for c ∈ mesh.cells]
            end
        end
    end
    # every 2 steps and the final state, named by the time the summed steps land on; ASCII 2D files are legacy .vtk,
    # which a .pvd cannot list
    dt = 2e-4
    for (format, file, ext) ∈ ((VTK(), "results/results.pvd", "vtu"), (VTK(binary=false), "results/results.vtk.series", "vtk"))
        cd(mktempdir()) do
            quietly(() -> run!(channel_output(; iterations=5, dt, output=XCALibre.Driver.Output(; format, every=Iterations(2)))))
            @test [f for (_, f) ∈ collection(file)] == ["time_$t.$ext" for t ∈ ("0.0004", "0.0008", "0.001")]
            @test first.(collection(file)) ≈ [2dt, 4dt, 5dt] rtol=1e-12
        end
    end
    # the controller's step except the step or two before a write time, which land on it
    cd(mktempdir()) do
        w = 1e-3
        sim = channel_output(; iterations=14, dt=AdaptiveTimeStepping(dt=2e-4, maxCo=0.3),
            output=XCALibre.Driver.Output(; format=VTK(binary=true), every=TimeInterval(w)))
        quietly() do
            start_run!(sim)
            steps = map(1:14) do _
                proposed = sim.algorithm.dt_control.dt
                step!(sim)
                (proposed, sim.clock.dt, sim.clock.time)
            end
            finish!(sim)
            k = findall(s -> abs(s[3]/w - round(s[3]/w)) < 1e-9, steps)
            @test length(k) >= 2 && all(t -> isapprox(t, w*round(t/w); rtol=1e-12), first.(collection("results/results.pvd"))[1:end-1])
            shortened = findall(s -> s[2] != s[1], steps)
            @test !isempty(shortened) && all(i -> i ∈ k || i + 1 ∈ k, shortened)
        end
    end
end

# NEW SECTION: Qcriterion at the nodes: periodic seams and point data in each format
# Q of a velocity gradient marked as a flow algorithm marks it; cell and node values
function q_of(m, bcs, U0, scheme=Gauss())
    U = VectorField(m)
    initialise!(m, U, U0)
    g = Grad(U; mesh=m, bcs, scheme)
    grad!(g)
    map((AtCell(), AtNode())) do location
        r = Region(:main, m, Clock(Float64), (; U), (hardware=backend_hardware(TB), boundaries=(; U=bcs)))
        XCALibre.Simulate.restart_data!(r, :gradU, g.result)
        q = bind(Qcriterion(:U; location), r)
        update!(q, r)
        q.Q
    end
end
u_seam(x, y, z) = SVector(cospi(2x)*y, sinpi(2x) + y^2, 0.0)

TB.name === :cpu && @testset "Qcriterion across a periodic seam: cells and nodes as on the doubled domain, every gradient scheme" begin
    P, W = test_mesh_2d(6, 4), test_mesh_2d(12, 4; lengths=(2.0, 1.0))
    pb = assign(region=P, (U=[construct_periodic(P, CPU(), :left, :right)..., Zerogradient(:bottom), Zerogradient(:top)],)).U
    wb = assign(region=W, (U=[Zerogradient(s) for s ∈ SIDES],)).U
    near(pts, x) = argmin(i -> norm(pts[i] - x), eachindex(pts))
    shift(x) = x[1] < 0.5 ? x + SVector(1.0, 0.0, 0.0) : x # the seam is the middle of the doubled domain
    for scheme ∈ (Gauss(), Midpoint(), LeastSquares())
        (cp, np), (cw, nw) = quietly(() -> q_of(P, pb, u_seam, scheme)), q_of(W, wb, u_seam, scheme)
        seam = [i for (i, x) ∈ enumerate(P.cell_centre) if !(1/6 < x[1] < 5/6)]
        @test maximum(i -> abs(cp[i] - cw[near(W.cell_centre, shift(P.cell_centre[i]))]), seam) < 1e-12*maximum(abs, cw.values)
        ends = [SVector(a, y, 0.0) for a ∈ (0.0, 1.0) for y ∈ (0.25, 0.5, 0.75)]
        @test maximum(x -> abs(np[near(P.node_coords, x)] - nw[near(W.node_coords, SVector(1.0, x[2], 0.0))]), ends) <
            1e-12*maximum(abs, nw.values)
    end
end

TB.name === :cpu && @testset "Qcriterion at the nodes: point data in VTK (ASCII, binary, legacy 2D) and OpenFOAM point fields" begin
    for mesh ∈ (BOX, test_mesh_2d(4, 3; cells=:tri))
        bcs = assign(region=mesh, (U=[Zerogradient(b.name) for b ∈ mesh.boundaries],)).U
        Qc, Qn = q_of(mesh, bcs, box_u)
        @test length(Qn) == length(mesh.node_coords)
        cd(mktempdir()) do
            quietly(() -> save_postprocessing(1, 1, mesh, initialise_writer(VTK(binary=true), mesh), nothing, ("Qc", Qc), ("Qn", Qn)))
            b = read_vtu("iteration_1_postprocessed.vtu")
            @test b["Qn"] == Qn.values && b["Qc"] == Qc.values
            txt = read("iteration_1_postprocessed.vtu", String)
            @test findfirst("Name=\"Qn\"", txt).start > findfirst("<PointData>", txt).start > findfirst("Name=\"Qc\"", txt).start
            quietly(() -> save_postprocessing(2, 2, mesh, initialise_writer(VTK(binary=false), mesh), nothing, ("Qc", Qc), ("Qn", Qn)))
            if mesh isa Mesh3
                txt = read("iteration_2_postprocessed.vtu", String)
                @test ascii_array(txt, "Qn") == Qn.values && occursin("<PointData>", txt)
                w = quietly(() -> initialise_writer(OpenFOAM(), mesh))
                quietly(() -> save_postprocessing(3, 3, mesh, w, (; U=bcs), ("Qn", Qn)))
                f = read(joinpath("3", "Qn"), String)
                @test occursin("class       pointScalarField", f) && count("type calculated", f) == length(mesh.boundaries)
                list = split(f[findfirst("List<scalar>", f).stop+1:end], '(')[2]
                @test parse.(Float64, split(split(list, ')')[1])) == Qn.values
            else
                txt = read("iteration_2_postprocessed.vtk", String)
                tail = txt[findfirst("POINT_DATA $(length(mesh.node_coords))", txt).stop:end]
                @test parse.(Float64, split(tail, '\n')[4:end-1]) == Qn.values
            end
        end
    end
end

# NEW SECTION: case.json, the warning before the files of another run are overwritten
# a strict JSON reader: the test environment has no JSON package
function read_json(s)
    c, i = collect(s), Ref(1)
    next() = (while c[i[]] ∈ " \n\t\r"; i[] += 1 end; c[i[]])
    eat(x) = next() == x && (i[] += 1; true)
    items(f, close) = eat(close) || while true
        f()
        eat(close) && break
        eat(',') || error("JSON: , or $close expected at $(i[])")
    end
    function str()
        eat('"') || error("JSON: string expected at $(i[])")
        b = IOBuffer()
        while (ch = c[i[]]; i[] += 1; ch != '"')
            ch < ' ' && error("JSON: control character in a string")
            ch == '\\' || (print(b, ch); continue)
            e = c[i[]]
            i[] += 1
            e == 'u' ? (print(b, Char(parse(UInt16, String(c[i[]:i[]+3]); base=16))); i[] += 4) :
                print(b, Dict('n' => '\n', 't' => '\t', '"' => '"', '\\' => '\\', '/' => '/')[e])
        end
        String(take!(b))
    end
    function value()
        ch = next()
        ch == '{' && (i[] += 1; d = Dict{String,Any}(); items(() -> (k = str(); eat(':') || error("JSON: : expected"); d[k] = value()), '}'); return d)
        ch == '[' && (i[] += 1; v = Any[]; items(() -> push!(v, value()), ']'); return v)
        ch == '"' && return str()
        for (w, x) ∈ ("true" => true, "false" => false, "null" => nothing)
            String(c[i[]:min(end, i[]+length(w)-1)]) == w && (i[] += length(w); return x)
        end
        m = match(r"^-?(0|[1-9]\d*)(\.\d+)?([eE][-+]?\d+)?", String(c[i[]:min(end, i[]+40)]))
        m === nothing && error("JSON: value expected at $(i[])")
        i[] += length(m.match)
        m[2] === nothing && m[3] === nothing ? parse(Int, m.match) : parse(Float64, m.match)
    end
    x = value()
    all(isspace, c[i[]:end]) || error("JSON: text after the value")
    x
end
refused(f) = try f(); 0 catch e; e isa ArgumentError && occursin("files of another run", e.msg) ? 1 : rethrow() end
with_output(c) = (r = c.runtime; Configuration(; schemes=c.schemes, solvers=c.solvers, runtime=Runtime(r.iterations, copy(r.dt), 0, r.mode, r.control), hardware=c.hardware, boundaries=c.boundaries, postprocess=c.postprocess))

TB.name === :cpu && @testset "JSON writer: escapes, non-finite numbers as null, Float32, keys in order" begin
    s = sprint(XCALibre.IOFormats.write_json, (b="q\"\\\n\t\u01é", a=(1.5f-5, NaN, Inf, nothing, true, -3), d=Dict(:z => 1, :y => [])))
    @test read_json(s) == Dict("b" => "q\"\\\n\t\u01é", "a" => Any[1.5e-5, nothing, nothing, nothing, true, -3], "d" => Dict("z" => 1, "y" => Any[]))
    @test findfirst("\"b\"", s) < findfirst("\"a\"", s) && findfirst("\"y\"", s) < findfirst("\"z\"", s)
end

@testset "case.json is describe(sim); a fresh run over another run's files is refused, a continued or restarted run is not" begin
    case(; kw...) = (c = incompressible(TB; iterations=2); Simulation(c[1], with_output(c[2]); progress=false, kw...))
    n = cd(shared_dir(TB)) do
        fresh = refused(() -> run!(case()))
        again = refused(() -> case(; checkpoint=Checkpoint(every=Iterations(1))))
        rank() == 0 && (mv("log.txt", "log.old"); mv("case.json", "case.old")) # a results/ directory alone is another run's
        barrier()
        again += refused(() -> case(; restart=LatestCheckpoint())) # no checkpoint yet: a new run
        barrier()
        rank() == 0 && (mv("log.old", "log.txt"); mv("case.old", "case.json"))
        sim = case(; checkpoint=Checkpoint(every=Iterations(1)), overwrite=true)
        run!(sim)
        continued = refused(() -> run!(sim))
        restarted = refused(() -> run!(case(; restart=LatestCheckpoint())))
        legacy = cd(mkpath("legacy")) do
            m, c = incompressible(TB; iterations=2)
            l = [refused(() -> run!(m, with_output(c); progress=false)) for _ ∈ 1:2] # the second continues the first
            initialise!(m.momentum.U, [0.0, 0.0, 0.0])
            initialise!(m.momentum.p, 0.0)
            push!(l, refused(() -> run!(m, with_output(c); progress=false))) # changed fields: a new run
            m, c = incompressible(TB; iterations=2)
            initialise!(m.momentum.U, [0.0, 0.0, 0.0])
            push!(l, refused(() -> run!(m, with_output(c); progress=false))) # at rest: no stored flux to continue
        end
        desc = describe(sim) # collective
        shown = sprint(show, MIME"text/plain"(), desc)
        barrier()
        if rank() == 0
            @test occursin(r"U +cell +U +- +yes", shown) && desc.run.directory == "."
            d = read_json(read("case.json", String))
            @test d["xcalibre"]["version"] == string(pkgversion(XCALibre)) && d["julia"] == string(VERSION)
            @test d["ranks"] == (is_distributed(TB) ? D.MPI.Comm_size(TB.comm) : 1) && d["mesh"]["cells"] == length(channel_mesh().cells)
            @test d["models"]["type"] == "Physics" && d["algorithm"]["type"] == "SIMPLE" && d["models"]["material"]["nu"] == 1e-5
            @test all(k -> haskey(d["schemes"], k) && haskey(d["solvers"], k) && haskey(d["boundaries"], k), ("U", "p"))
            f = Dict(x["name"] => x for x ∈ d["fields"])
            @test (f["U"]["location"], f["U"]["solved"], f["p"]["solved"], d["run"]["directory"]) == ("cell", "U", "p", ".")
            @test all(x -> x["solved"] === nothing, (x for x ∈ d["fields"] if x["name"] ∉ ("U", "p")))
            @test f["U"]["written"] && length(f["U"]["min"]) == 3 && f["U"]["min"][1] <= f["U"]["max"][1] && f["p"]["min"] <= f["p"]["max"]
            @test d["run"]["runtime"]["iterations"] == 2 && d["run"]["output"]["type"] == "Output" && d["equations"] == ["U", "p"]
        end
        (fresh, again, continued, restarted, legacy)
    end
    @test n == (0, 2, 0, 0, [0, 0, 1, 1])
end
