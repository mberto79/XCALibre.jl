# IO and post-processing: patch integrals, forces, monitors against hand values, stop_when, the monitor contract,
# case.json and the overwrite refusal on every backend; exact checks, test_monitor, binary VTK, collections and
# landing steps on the CPU; the OpenFOAM writer, gather, read-back and VTK pieces + .pvtu on MPI.
include(joinpath(@__DIR__, "common.jl"))
using XCALibre.Distribute: extract_subdomain, check_ghosts
using XCALibre.Mesh: convert_mesh_float
using XCALibre.Solve: is_report_rank
using XCALibre.IOFormats: save_postprocessing, attach_state!
include(joinpath(@__DIR__, "cases.jl"))
import XCALibre.Distribute as D
import XCALibre.Driver: update!, row, checkpoint_state, restore_state!, accumulates, setup, fields, dependencies, monitor_name
using XCALibre.Driver: bind_monitor, recorded
using XCALibre.ModelFramework: Bound, ScalarSpec, FieldSpec, set!
bind(m, region) = bind_monitor(recorded(m).monitor, region)
const CL = Base.CoreLogging

quietly(f) = CL.with_logger(f, CL.NullLogger())
rank() = is_distributed(TB) ? D.MPI.Comm_rank(TB.comm) : 0
barrier() = is_distributed(TB) && D.MPI.Barrier(TB.comm)
close_to(a, b; rtol) = maxdiff(a, b) <= rtol*scale(b)
mean_of(xs) = sum(xs)/length(xs)
const SIDES = (:left, :right, :bottom, :top)
patch_range(m, name) = (b = get_boundaries(m.boundaries); b[findfirst(p -> p.name === name, b)].IDs_range)
# the internal values (or those of `patch`) of an OpenFOAM field file, `m` elements of type `E`
foam_values(path, E, m; patch=nothing) = (IO = XCALibre.IOFormats; f = IO.foam_file(path);
    IO._entry_values(f, isnothing(patch) ? f.d["internalField"] : IO._patch_entry(f.d["boundaryField"], patch)["value"], E, m))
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

# a simulation of the fields u_field and p_field (U, if given) under the velocity condition `bottom` on the bottom wall
function force_case(tb)
    m = backend_mesh(tb, G)
    model = Physics(flow=Incompressible(), material=Newtonian(nu=1e-3), domain=m)
    function sim(bottom; left=DirichletFunction(:left, u_left), right=Zerogradient(:right), top=Zerogradient(:top), U=u_field)
        config = Configuration(solvers=(U=tight(Bicgstab(), 1.0), p=tight(Cg(), 1.0)), schemes=(U=Schemes(), p=Schemes()),
            boundaries=(U=[left, right, bottom, top],
                p=[DirichletFunction(:left, p_left), Dirichlet(:right, 0.0), Zerogradient(:bottom), Zerogradient(:top)]),
            initial=(U=x -> U(x...), p=x -> p_field(x...)))
        Simulation(model, config; time=Transient(dt=1e-3, iterations=1), output=nothing)
    end
    m, sim
end
at(sim, t) = (sim.region.clock.time = t; sim)

# viscous force on the bottom by condition, ∫ρτw dA, pressure force per patch, exact linear shear
function patch_forces(tb)
    m, sim = force_case(tb)
    wall, wall2, fun = sim(Wall(:bottom, collect(UW))), sim(Wall(:bottom, collect(2UW))), sim(DirichletFunction(:bottom, wall_t))
    rot = sim(RotatingWall(:bottom; origin=collect(ROT_C), axis=collect(ROT_A), rpm=RPM))
    rotf, slip = sim(DirichletFunction(:bottom, wall_rot)), sim(Wall(:bottom, collect(UW)); top=Slip(:top))
    A = Array(m.faces.area[patch_range(m, :bottom)])
    vf(patch, s) = SVector{3}(forces(s, patch).viscous...)
    shear(s) = XCALibre.Calculate._global_sum(sum(wall_shear_stress(s, :bottom).values .* m.faces.area[patch_range(m, :bottom)]), m) # ρ = 1
    out = [vf(:bottom, wall), vf(:bottom, wall2), vf(:bottom, at(fun, 1.0)), vf(:bottom, at(fun, 2.0)), vf(:bottom, rot),
        vf(:bottom, rotf), vf(:top, wall), vf(:top, slip), shear(wall), shear(fun), shear(rot),
        (SVector{3}(forces(wall, n).pressure...) for n ∈ SIDES)...]
    lin = sim(DirichletFunction(:bottom, lin_bc); left=DirichletFunction(:left, lin_bc), right=DirichletFunction(:right, lin_bc),
        top=DirichletFunction(:top, lin_bc), U=u_lin)
    vcat(out, [vf(:bottom, lin), SVector(global_sum(sum(A), m), 0.0, 0.0)])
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
    _, sim = force_case(tb)
    r = sim(Wall(:bottom, collect(UW))).region
    x0 = SVector(0.01, 0.005, 0.0)
    F, Fx0 = forces(r, :bottom), forces(r, :bottom; point=x0)
    closed, closed7 = forces(r, SIDES), forces(r, SIDES; p_ref=7.0)
    open7 = forces(r, :left; p_ref=7.0).pressure - forces(r, :left).pressure
    (; normal, centre) = r.domain.faces
    A_left = surface_integral(r, 1.0, :left)
    y = @field centre ⋅ $(SVector(0.0, 1.0, 0.0))
    [F.pressure, F.viscous, F.moment, Fx0.moment - (F.moment - x0 × (F.pressure + F.viscous)),
        closed7.pressure - closed.pressure, open7 - SVector(7.0*1.0*A_left, 0.0, 0.0), SVector(A_left, 0.0, 0.0),
        surface_integral(r, @field(1.0*normal), :left), SVector(surface_integral(r, 2.0, :right), 0.0, 0.0),
        surface_average(r, :U, :left), SVector(surface_average(r, :p, :left), XCALibre.Calculate._global_sum(sum(PatchField(r, :left, y).values), r.domain), surface_integral(r, y, :left)),
        SVector(surface_average(r, y, :left), volume_average(r, :p), 0.0), SVector{3}(volume_average(r, :U))]
end
function left_faces_min(tb)
    _, sim = force_case(tb)
    r = sim(Wall(:bottom)).region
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
    c = incompressible(TB; iterations=6)
    ms = [Forces(:bottom; p_ref=0.5), Forces((:bottom, :top)), SurfaceAverage(:p, :left), SurfaceAverage(:U, :right; weight=MassFlux())]
    dir = shared_dir(TB)
    sim = cd(() -> bound(c; monitors=ms), dir)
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
        r = patch_range(sim.region.domain, :right)
        phi = XCALibre.Simulate.restart_field(sim.region, :phi).values
        Uf = PatchField(sim.region, :right, :U).values
        @test Ur ≈ sum(Uf .* phi[r])/sum(phi[r]) rtol=1e-12
    end
end

# NEW SECTION: monitors of formulas
# monitors of a user, as the guide writes them
struct TotalPressureLoss <: AbstractMonitor
    inlet::Symbol
    outlet::Symbol
end
dependencies(::TotalPressureLoss) = (p₀=face(@field(:p + (:U ⋅ :U)/2)),)
row((; region, params, p₀)::Bound{TotalPressureLoss}) =
    (loss=surface_average(region, p₀, params.inlet; weight=MassFlux()) - surface_average(region, p₀, params.outlet; weight=MassFlux()),)
struct Flatness <: AbstractAccumulator
    field::Symbol
end
fields(::Flatness) = (m4=FieldSpec(ScalarField), m2=FieldSpec(ScalarField))
XCALibre.add_sample!((; m4, m2, source)::Bound{Flatness}, α) = (@. m4 += α*(source^4 - m4); @. m2 += α*(source^2 - m2))

TB.name === :cpu && @testset "HeatFlow: κ ∂T/∂n of the patch, and what enters a solid leaves it" begin
    mesh, dir = test_mesh_2d(8, 8), mktempdir()
    model, config, kw = conduction_case(; transient=false, mesh, iterations=400)
    sim = cd(() -> quietly(() -> (s = Simulation(model, config; kw..., monitors=[HeatFlow(:left), HeatFlow(:bottom)]); run!(s); s)), dir)
    Q(p) = last(read_series(dir, "postProcessing/heatflow_$p.csv", ','))[2]
    T = sim[:T].values
    @test Q(:left) ≈ sum(10.0*mesh.faces.area[f]*(T[mesh.boundary_cellsID[f]] - 10.0)/mesh.faces.delta[f] for f ∈ patch_range(mesh, :left)) rtol=1e-6
    @test abs(Q(:left) + Q(:bottom)) < 1e-3*Q(:left)
end

# a user's quantity written as the maths, over a patch, the cells or in time, against the fields at the end of the run
@testset "monitors of a formula of names" begin
    c = incompressible(TB; iterations=3, transient=true)
    ptot, Φ, UdU = @field(:p + (:U ⋅ :U)/2), @field(2*:nu*magsqr(symm(grad(:U)))), @field(:U ⋅ :U)
    ms = [SurfaceAverage(ptot, :right; weight=MassFlux(), name="ptot"), SurfaceIntegral(@field(:U ⋅ :U), :right; name="UU"), VolumeIntegral(Φ; name="phi"),
        VolumeAverage(UdU; name="uu"), FieldMinMax(@field(norm(:U)); name="speed"), FieldAverage(UdU; name="UU_mean")]
    dir = shared_dir(TB)
    sim = cd(() -> bound(c; monitors=ms), dir)
    cd(() -> quietly(() -> run!(sim)), dir)
    r = sim.region
    last_row(f) = last(read_series(dir, "postProcessing/" * f, ','))[2:end]
    patch(φ) = PatchField(r, :right, φ).values
    host = [surface_average(sim, ptot, :right; weight=MassFlux()), volume_integral(sim, Φ), volume_average(sim, UdU)]
    U = host_cells(TB, r.domain, sim[:U])
    if rank() == 0
        @test [last_row(f)[1] for f ∈ ("ptot.csv", "phi.csv", "uu.csv")] ≈ host rtol=1e-12
        @test host[2] > 0
        @test last_row("speed.csv") ≈ collect(extrema(norm.(U))) rtol=1e-12
    end
    if TB.name === :cpu
        ṁ = XCALibre.Simulate.restart_field(r, :phi).values[patch_range(r.domain, :right)]
        Ub, A = patch(:U), r.domain.faces.area[patch_range(r.domain, :right)]
        @test host[1] ≈ sum((patch(:p) .+ dot.(Ub, Ub)/2) .* ṁ)/sum(ṁ) rtol=1e-12
        @test last_row("UU.csv")[1] ≈ sum(dot.(Ub, Ub) .* A) rtol=1e-12
        G = sim[:gradU]
        @test host[2] ≈ sum(i -> 2sim[:nu][i]*sum(abs2, (G[i] + G[i]')/2)*r.domain.cells.volume[i], eachindex(U)) rtol=1e-10
    end
end

# NEW SECTION: monitors by name and stop_when on every backend
host_faces(tb, m, patch) = get_boundaries(m.boundaries)[findfirst(b -> b.name === patch, get_boundaries(m.boundaries))].IDs_range
@testset "FlowRate, MassBalance, MomentumFlux, YPlus, Courant, FieldMinMax, VolumeAverage, ForceCoefficients" begin
    c = incompressible(TB; iterations=5, transient=true)
    ms = [FlowRate(:left), MassBalance(), MomentumFlux(:left; p_ref=0.1), YPlus(:bottom), Courant(),
        FieldMinMax(:p, :U, :rho), VolumeAverage(:p, :U), ForceCoefficients(:bottom; Uref=U_IN, Aref=0.06, lref=0.02),
        Forces(:bottom)]
    dir = shared_dir(TB)
    sim = cd(() -> bound(c; monitors=ms), dir)
    cd(() -> quietly(() -> run!(sim)), dir)
    r = sim.region
    last_row(f) = last(read_series(dir, "postProcessing/" * f, ','))[2:end]
    # inflow U_in ⋅ ΣS on the Dirichlet inlet (a straight, tilted line); walls and symmetry carry none
    normal = r.domain.faces.normal
    A_left = surface_integral(r, 1.0, :left)
    n_left = surface_integral(r, @field(1.0*normal), :left)/A_left
    Q = U_IN*n_left[1]*A_left
    pl = surface_average(sim, :p, :left)
    Uc, pc = host_cells(TB, r.domain, sim[:U]), host_cells(TB, r.domain, sim[:p])
    hm = TB.name === :cpu ? r.domain : channel_mesh()
    V = [c.volume for c ∈ hm.cells]
    ρ = sim[:rho][1]
    F = forces(sim, :bottom)
    if rank() == 0
        @test last_row("flowrate_left.csv")[1] ≈ Q rtol=1e-12
        mb = last_row("massbalance.csv")
        @test readlines(joinpath(dir, "postProcessing/massbalance.csv"))[1] == "time [s],left [m^3/s],right [m^3/s],bottom [m^3/s],top [m^3/s],total [m^3/s]"
        @test mb[1] ≈ Q rtol=1e-12
        @test mb[3] == 0 && mb[4] == 0
        @test mb[5] ≈ sum(mb[1:4]) rtol=1e-12
        # stream thrust through the inlet: ρ(Q U_in x̂ + (p̄ - p_ref) n A), n uniform on the straight inlet
        @test last_row("momentumflux_left.csv") ≈ ρ*(Q*SVector(U_IN, 0.0, 0.0) + (pl - 0.1)*A_left*n_left) rtol=1e-10
        @test last_row("courant.csv") ≈ [maximum(norm.(Uc)*sim.clock.dt ./ sqrt.(V)),
            sum(norm.(Uc)*sim.clock.dt ./ sqrt.(V) .* V)/sum(V)] rtol=1e-12
        @test last_row("fieldminmax_p_U_rho.csv") ≈ [minimum(pc), maximum(pc), minimum(norm.(Uc)), maximum(norm.(Uc)), ρ, ρ] rtol=1e-12
        @test last_row("volumeaverage_p_U.csv") ≈ vcat(sum(pc .* V), sum(Uc .* V))/sum(V) rtol=1e-12
        Fb = F.pressure + F.viscous
        q = ρ*U_IN^2*0.06/2
        @test last_row("coefficients_bottom.csv") ≈ [Fb[1]/q, Fb[2]/q, F.moment[3]/(q*0.02)] rtol=1e-12
    end
    # y⁺ by hand from the wall shear stress of today's function
    if TB.name === :cpu
        m = r.domain
        τ = wall_shear_stress(sim, :bottom).values
        rb = host_faces(TB, m, :bottom)
        yp = [(t = τ[k]; n = m.faces.normal[f]; m.faces.delta[f]*sqrt(norm(t - (t ⋅ n)*n))/1e-5) for (k, f) ∈ enumerate(rb)]
        A = m.faces.area[rb]
        @test last_row("yplus_bottom.csv") ≈ [minimum(yp), sum(yp .* A)/sum(A), maximum(yp)] rtol=1e-10
        # the wall field: OpenFOAM patch values of `yplus` (zero in the cells), a VTK surface of the patch
        name, pf = only(XCALibre.Driver.outputs(only(s.monitor for s ∈ sim.monitors if s.monitor.params isa YPlus)))
        @test name === :yplus && isapprox(Array(pf.values), yp; rtol=1e-12)
        cd(mktempdir()) do
            for w ∈ quietly(() -> (initialise_writer(OpenFOAM(), m), initialise_writer(VTK(), m)))
                save_postprocessing(5, nothing, m, w, nothing, ("yplus", pf))
            end
            S1 = SVector{1,Float64}
            @test only.(foam_values(joinpath("5", "yplus"), S1, length(m.cells))) == zeros(length(m.cells))
            @test only.(foam_values(joinpath("5", "yplus"), S1, length(rb); patch="bottom")) == pf.values
            vtp = read("iteration_5_yplus_bottom.vtp", String)
            @test occursin("Number$(m isa Mesh2 ? "OfLines" : "OfPolys")=\"$(length(rb))\"", vtp) && occursin("Name=\"yplus\"", vtp)
            @test !isfile("iteration_5_postprocessed.vtu") && !isfile("iteration_5_postprocessed.vtk") # no cell data to write
        end
    end
end

# a settled inflow stops the run when its window is full; Below tests the size, so a stalled value never stops it
function stop_run(tb, stop; iterations=10, every=Iterations(1), checkpoint=nothing, restart=nothing, dir=shared_dir(tb))
    c = incompressible(tb; iterations)
    sim = cd(() -> bound(c; time=Steady(; iterations, stop_when=stop), monitors=[FlowRate(:left; every), MassBalance()],
        checkpoint, restart), dir)
    cd(() -> quietly(() -> run!(sim)), dir)
    sim
end

@testset "stop_when: Settled and Below on a monitor's series, combined, restart-safe" begin
    settled = Settled(:flowrate_left, :flow; window=3, rtol=1e-12)
    s = stop_run(TB, settled)
    @test s.status === :converged && s.clock.step == 3
    @test stop_run(TB, Settled(:flowrate_left, :flow; window=3, rtol=1e-12); every=Iterations(2)).clock.step == 6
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
struct Recorder{B} <: AbstractMonitor
    tb::B
    Q::Base.RefValue{Any}
    samples::Vector{Any}
end
dependencies(::Recorder) = (:U, :p)
update!((; params, region, U, p)::Bound{<:Recorder}) = ((; tb, Q, samples) = params; m = region.domain; push!(samples,
    (host_cells(tb, m, U), gather_cells(tb, m, p), gather_cells(tb, m, Q[]))))

function pp_run(tb)
    m = backend_mesh(tb, PP_MESH)
    model = Physics(flow=Incompressible(), material=Newtonian(nu=1e-5), domain=m)
    rec = Recorder(tb, Ref{Any}(), Any[])
    window = (start=AtTime(WINDOW.start), stop=AtTime(WINDOW.stop), every=TimeInterval(WINDOW.update_interval))
    pp = [FieldAverage(:U; name="U_mean"), FieldAverage(:p; name="p_mean", window...),
        FieldRMS(:U; name="U_rms", window...), ReynoldsStress(:U; window...), Qcriterion(:U; location=AtCell(), window...),
        Probe(:U, PROBE_AT; name="probe_U"), Probe(:p, PROBE_AT; name="probe_p", format=TXT(), window...), rec]
    boundaries = (U=[DirichletFunction(:left, pp_inlet), Extrapolated(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)],
        p=[Extrapolated(:left), Dirichlet(:right, 0.0), Wall(:bottom), Symmetry(:top)])
    config = Configuration(; solvers=(U=tight(Bicgstab(), 1.0), p=tight(Cg(), 1.0)),
        schemes=(U=Schemes(divergence=Upwind()), p=Schemes()), boundaries, initial=(U=[U_IN, 0.0, 0.0], p=0.0))
    dir = shared_dir(tb)
    sim = cd(() -> quietly(() -> Simulation(model, config; time=Transient(dt=DT, iterations=NSTEP), output=nothing,
        monitors=pp)), dir)
    bms = [s.monitor for s ∈ sim.monitors if !(s.monitor.params isa Courant)]
    rec.Q[] = bms[5].Q
    cd(() -> quietly(() -> run!(sim)), dir)
    m, bms, dir, sim
end

# accumulated fields, each scaled by its own size so the small ones are compared too
function accumulated(tb, m, pp)
    f = (pp[1].mean.x, pp[1].mean.y, pp[2].mean, pp[3].rms.x, pp[3].rms.y, pp[4].stress.xx, pp[4].stress.xy, pp[4].stress.yy, pp[5].Q)
    [(v = gather_cells(tb, m, a.values); v ./ maximum(abs, v)) for a ∈ f]
end

TB.name === :cuda || @testset "FieldAverage, FieldRMS, ReynoldsStress, Qcriterion and Probe in one run" begin
    m, pp, dir, sim = pp_run(TB)
    @test sim[:U_mean] === pp[1].mean # monitor fields are read like the flow's
    on_backend(tb -> tb === TB ? accumulated(TB, m, pp) : accumulated(tb, pp_run(tb)[1:2]...); rtol=1e-6)
    S = pp[end].params.samples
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
    @test close_to(g(pp[4].stress.xx), cov(1, 1); rtol=1e-8) && close_to(g(pp[4].stress.xy), cov(1, 2); rtol=1e-8) &&
        close_to(g(pp[4].stress.yy), cov(2, 2); rtol=1e-8)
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
        region = Region(:main, m, Clock(F), (; U, p), (;))
        a, r, rs = bind.((FieldAverage(:U; name="a"), FieldRMS(:p; name="r"), ReynoldsStress(:U)), Ref(region))
        for (k, dt) ∈ enumerate(ACC_DT)
            region.clock.dt = dt
            set_cells!(p, F[acc_x(i, k) for i ∈ ids])
            set_cells!(U, [F.(acc_U(i, k)) for i ∈ ids])
            update!.((a, r, rs))
        end
        @test a.weight[] == sum(Float64.(F.(ACC_DT)))
        w = Float64.(F.(ACC_DT))
        n = length(PP_MESH.cells)
        xs = [Float64.(F.(acc_x.(1:n, k))) for k ∈ eachindex(ACC_DT)]
        Us = [[Float64.(F.(acc_U(i, k))) for i ∈ 1:n] for k ∈ eachindex(ACC_DT)]
        Um, xm = weighted(w, Us), weighted(w, xs)
        @test close_to(host_cells(TB, m, a.mean), Um; rtol=rtol/10)
        @test close_to(gather_cells(TB, m, r.rms), sqrt.(weighted(w, [(x .- xm).^2 for x ∈ xs])); rtol)
        @test close_to(host_cells(TB, m, rs.stress), weighted(w, [[(u - um)*(u - um)' for (u, um) ∈ zip(v, Um)] for v ∈ Us]); rtol)
    end
end

# p after every step, with the step it closes
struct Sampler{B} <: AbstractMonitor
    tb::B
    samples::Vector{Any}
end
update!((; params, region)::Bound{<:Sampler}) = push!(params.samples, (region.clock.time, region.clock.dt,
    gather_cells(params.tb, region.domain, region.fields.p)))

@testset "accumulators over uneven steps: a window in flow time, the first sample weighted by its whole step" begin
    c = incompressible(TB; iterations=8, transient=true)
    dts = 2e-4 .* (1, 0.5, 2, 0.25, 1.5, 3, 0.75, 1)
    rec = Sampler(TB, Any[])
    window = (start=4e-4, stop=1.7e-3) # opens in the third step, closes after the sixth
    ms = [FieldAverage(:p; name="p_mean", start=AtTime(window.start), stop=AtTime(window.stop)),
        FieldRMS(:p; name="p_rms", start=AtTime(window.start), stop=AtTime(window.stop), every=TimeInterval(6e-4)), rec]
    dir = shared_dir(TB)
    sim = cd(() -> quietly(() -> bound(c; monitors=ms)), dir)
    cd(() -> quietly(() -> (start_run!(sim); foreach(dt -> step!(sim; dt), dts); finish!(sim))), dir)
    a, r = sim.monitors[1].monitor, sim.monitors[2].monitor
    S = filter(s -> s[1] + 1e-6s[2] >= window.start && s[1] - 1e-6s[2] <= window.stop, rec.samples)
    @test length(S) == 4 && S[1][2] == 4e-4
    w, xs = [s[2] for s ∈ S], [s[3] for s ∈ S]
    xm = weighted(w, xs)
    @test a.weight[] ≈ sum(w) && r.weight[] ≈ sum(w)
    @test close_to(gather_cells(TB, sim.region.domain, a.mean), xm; rtol=1e-12)
    @test close_to(gather_cells(TB, sim.region.domain, r.rms), sqrt.(weighted(w, [(x .- xm).^2 for x ∈ xs])); rtol=1e-8)
end

# NEW SECTION: the monitor contract on every backend
# samples taken (state) and the sum of p over the cells; A: updated every step of the window
struct PSum{A} <: AbstractMonitor
    name::String
end
PSum(name; accumulate=false, schedule...) = Recorded(PSum{accumulate}(name); schedule...)
accumulates(::Type{<:PSum{true}}) = true
fields(::PSum) = (n=ScalarSpec(Int),) # a number kept from step to step is checkpointed
dependencies(::PSum) = (:p,)
update!((; n)::Bound{<:PSum}) = set!(n, n[] + 1)
row((; region, n, p)::Bound{<:PSum}) = (n=n[], total=allreduce(region, +, sum(Array(p.values)[1:n_owned_cells(region.domain)])))
struct Bare <: AbstractMonitor end
struct HalfState <: AbstractMonitor end
update!(::Bound{HalfState}) = nothing
checkpoint_state(::Bound{HalfState}) = (n=1,)

@testset "monitor contract: schedules, windows, series files, state" begin
    c = incompressible(TB; iterations=10)
    sampled = PSum("sampled"; every=Iterations(2), start=AtIteration(3), stop=AtIteration(9))
    summed = PSum("summed"; accumulate=true, every=Iterations(3), start=AtIteration(2), stop=AtIteration(8), format=TextTable())
    plain = PSum("plain"; format=TXT())
    probe = Probe(:p, PROBE_AT; name="probe")
    dir = shared_dir(TB)
    sim = cd(() -> bound(c; monitors=[sampled, summed, plain, probe]), dir)
    # 4 steps, then a second run of the same simulation: series continue, each row on disk when written
    cd(() -> quietly(() -> (start_run!(sim); foreach(_ -> step!(sim), 1:4))), dir)
    rank() == 0 && @test length(readlines(joinpath(dir, "postProcessing", "plain.txt"))) == 4
    cd(() -> quietly(() -> (finish!(sim); run!(sim))), dir)
    @test sim.clock.step == 10
    # one entry per due step, with the samples taken so far; restored state replaces an update's
    s, others... = [s.monitor for s ∈ sim.monitors]
    @test s.n[] == 4 && [m.n[] for m ∈ others[1:2]] == [7, 10]
    state = checkpoint_state(s)
    update!(s)
    restore_state!(s, state)
    @test s.n[] == 4
    p_total = sum(gather_cells(TB, sim.region.domain, sim[:p]))
    barrier()
    if rank() == 0
        @test readlines(joinpath(dir, "postProcessing", "sampled.csv"))[1] == "time,n,total" # steady: iterations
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
    c2 = incompressible(TB; iterations=1)
    err = try bound(c2; monitors=[Bare()]); nothing catch e e end
    @test err isa XCALibre.Driver.MissingMethodError && err.f === :update!
    @test_throws "Iterations(n) or TimeInterval" PSum("x"; every=2)
    @test_throws XCALibre.Driver.MissingMethodError restore_state!(bind(HalfState(), sim.region), (n=1,))
end

# training data: the features and targets of a due step on rank 0, one line per cell in the serial order
function sampled(tb)
    dir = shared_dir(tb)
    sim = cd(() -> quietly(() -> run!(bound(incompressible(tb; iterations=4);
        monitors=[Sample((:U, :wall_distance); targets=(:p,), every=Iterations(2))]))), dir)
    files, lines = is_report_rank(sim.region.domain) ? (readdir(joinpath(dir, "postProcessing", "sample")),
        readlines(joinpath(dir, "postProcessing", "sample", "4.csv"))) : (String[], String[])
    sim, broadcast(sim.region, files), broadcast(sim.region, lines)
end
@testset "Sample: features and targets of each due step, a line per cell in the serial order" begin
    sim, files, lines = sampled(TB)
    @test files == ["2.csv", "4.csv"] && lines[1] == "Ux,Uy,Uz,wall_distance,p"
    @test [parse(Float64, split(l, ',')[5]) for l ∈ lines[2:end]] == gather_cells(TB, sim.region.domain, sim[:p])
    parsed(ls) = [SVector{5}(parse.(Float64, split(l, ','))) for l ∈ ls[2:end]]
    on_backend(tb -> parsed(tb === TB ? lines : sampled(tb)[3]); rtol=1e-12)
end

@testset "monitor contract: a time schedule fires on flow time" begin
    c = incompressible(TB; iterations=10, transient=true) # dt 2e-4
    timed = PSum("timed"; every=TimeInterval(4e-4), start=AtTime(6e-4), stop=AtTime(1.6e-3))
    dir = shared_dir(TB)
    cd(() -> quietly(() -> run!(bound(c; monitors=[timed]))), dir)
    barrier()
    if rank() == 0
        a = read_series(dir, "postProcessing/timed.csv", ',')
        @test isapprox(first.(a), [6e-4, 1e-3, 1.4e-3]; rtol=1e-9) && getindex.(a, 2) == [1, 2, 3]
    end
end

# NEW SECTION: host-only rows
if TB.name === :cpu
    @testset "Qcriterion of solid-body rotation is 1" begin
        U, spin = VectorField(PP_MESH), (x, y, z) -> SVector(y, -x, 0.0) # zero strain, |Ω|² = 2
        initialise!(PP_MESH, U, spin)
        bcs = bind_patches((U=[DirichletFunction(s, (x, t, i) -> spin(x...)) for s ∈ SIDES],), PP_MESH)
        q = bind(Qcriterion(:U), Region(:main, PP_MESH, Clock(Float64), (; U), (; schemes=(U=Schemes(gradient=LeastSquares()),), boundaries=bcs)))
        update!(q)
        @test all(≈(1.0), q.Q.values)
    end

    @testset "CylindricalVelocity of solid-body rotation with an axial stream is (0, ωr, w)" begin
        a, x0, ω, w = normalize(SVector(1.0, 2.0, 2.0)), SVector(0.3, 0.4, 0.0), 2.0, 0.5
        U = VectorField(PP_MESH)
        foreach(i -> U[i] = ω*a × (PP_MESH.cell_centre[i] - x0) + w*a, eachindex(U.x.values))
        region = Region(:main, PP_MESH, Clock(Float64), (; U), (;))
        m = bind(CylindricalVelocity(:U; axis=2a, origin=x0), region)
        update!(m)
        r(i) = (d = PP_MESH.cell_centre[i] - x0; norm(d - (d ⋅ a)*a))
        @test all(i -> m.Up[i] ≈ SVector(0, ω*r(i), w), eachindex(U.x.values))
    end

    @testset "monitors allocate in setup: the constructor records names and options" begin
        for m ∈ (FieldAverage(:U; name="a"), FieldRMS(:U; name="r"), ReynoldsStress(:U), Qcriterion(:U),
                Probe(:U, PROBE_AT; name="p"), CylindricalVelocity(:U; axis=(0, 0, 1)), Sample((:U, :p); targets=(:p,)))
            @test !any(f -> getfield(recorded(m).monitor, f) isa Union{AbstractField,DenseArray,Base.RefValue}, fieldnames(typeof(recorded(m).monitor)))
        end
        @test_throws "vector field" bind(ReynoldsStress(:p), Region(:main, PP_MESH, Clock(Float64), (; p=ScalarField(PP_MESH)), (;)))
        # 0.8 forms: default names, the probe point positional; a constant has no cell values to average
        @test monitor_name(FieldAverage(:U)) == "U_mean" && monitor_name(FieldRMS(:p)) == "p_rms" && collect(Probe(:p, PROBE_AT).point) == PROBE_AT
        @test XCALibre.Driver.series_file(Probe(:p, PROBE_AT; every=Iterations(2))) == joinpath("postProcessing", "probe_p.csv")
        # a monitor reads cell values: a constant or node field is refused by name, also by a probe
        r = Region(:main, PP_MESH, Clock(Float64), (; nu=ConstantScalar(1.0), Q=NodeScalarField(PP_MESH)), (;))
        @test_throws "cell scalar or vector" bind(FieldAverage(:nu), r)
        @test_throws "cell values of `Q`" bind(Probe(:Q, (0.5, 0.5, 0.0)), r)
        # two monitors of one name would share a file
        model, config, kw = cavity_case()
        @test_throws "two monitors are named probe_p" Simulation(model, config; kw..., monitors=(Probe(:p, PROBE_AT), Probe(:p, 2PROBE_AT)))
        # transient files by time in the time's own precision, even a time equal to the iteration; steady by iteration
        @test XCALibre.IOFormats._vtk_name(4, 4*2f-4) == "time_0.0008" && XCALibre.IOFormats._vtk_name(3, 0.1 + 0.2) == "time_0.3"
        @test startswith(XCALibre.IOFormats._vtk_name(1, 1.0), "time_") && XCALibre.IOFormats._vtk_name(1, nothing) == "iteration_1"
    end

    @testset "every monitor passes test_monitor" begin
        every2 = TimeInterval(0.02)
        for m ∈ (FieldAverage(:U; name="U_mean"), FieldRMS(:p; name="p_rms", every=every2), ReynoldsStress(:U; start=AtTime(0.02)),
                Qcriterion(:U; location=AtCell(), every=every2), Qcriterion(:U), Probe(:U, [0.5, 0.5, 0.0]; name="probe_U", every=every2),
                Forces((:top, :bottom); p_ref=1.0, every=Iterations(2)), SurfaceAverage(:U, :top),
                ForceCoefficients(:top; Uref=1.0, Aref=1.0), YPlus(:top), Courant(every=Iterations(3)), FlowRate(:left),
                MassBalance(), FieldMinMax(:p, :U), VolumeAverage(:U), MomentumFlux(:top; p_ref=1.0),
                CylindricalVelocity(:U; axis=(0, 0, 1), origin=(0.5, 0.5, 0)), TotalPressureLoss(:left, :right), Flatness(:p), VolumeIntegral(@field(:U ⋅ :U); name="UU"), FieldAverage(@field(:p*:U); name="pU"), Sample((:U, invariants(:gradU)); targets=(:p,), every=Iterations(2)))
            quietly(() -> test_monitor(m, () -> cavity_case(transient=true, iterations=6)))
        end
    end

    @testset "viscous force by hand; the wall shear stress on the patch faces" begin
        m, sim = force_case(TB)
        wall = sim(Wall(:bottom, collect(UW)))
        U = wall[:U]
        # -ρνA(∇U_b + ∇U_bᵀ - ⅔tr(∇U_b)I)⋅n with the normal part of the Gauss cell gradient from the condition
        function by_hand(patch, Ub, s)
            gradU = Grad(U; mesh=m, bcs=s.region.numerics.boundaries.U); grad!(gradU)
            (; faces, boundary_cellsID) = m
            sum(patch_range(m, patch)) do f
                c, n = boundary_cellsID[f], faces.normal[f]
                M = gradU[c] + ((Ub === nothing ? zero(U[c]) : (Ub - U[c])/faces.delta[f]) - gradU[c]*n)*n'
                -1e-3*faces.area[f]*((M + M' - (2/3)*tr(M)*I)*n)
            end
        end
        @test forces(wall, :bottom).viscous ≈ by_hand(:bottom, UW, wall) rtol=1e-12
        @test forces(sim(Dirichlet(:bottom, collect(UW))), :bottom).viscous == forces(wall, :bottom).viscous
        @test forces(wall, :top).viscous ≈ by_hand(:top, nothing, wall) rtol=1e-12 # zero gradient: transposed term
        # by names: the stress, the normal, and the power the wall gives the fluid
        power(s) = surface_integral(s, @field(ViscousTraction(:U) ⋅ :U), :bottom)
        @test -surface_integral(wall, @field(ViscousTraction(:U)), :bottom) ≈ forces(wall, :bottom).viscous rtol=1e-12
        @test power(wall) ≈ -forces(wall, :bottom).viscous ⋅ UW rtol=1e-12
        @test surface_integral(wall, @field(:p*:normal*:rho), :bottom) ≈ forces(wall, :bottom).pressure rtol=1e-12
        @test volume_average(wall, @field(1.0*:centre)) ≈ sum(m.cells.centre .* m.cells.volume)/sum(m.cells.volume)
        @test wall_shear_stress(wall, :bottom).faces == patch_range(m, :bottom)
        @test_throws "carries no wall shear" wall_shear_stress(bound(periodic_channel(TB; iterations=1)), :top)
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
box_bcs(m) = bind_patches((U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Extrapolated(:right), [Wall(w, [0.0, 0.0, 0.0]) for w ∈ BOX_WALLS]...],
    p=[Extrapolated(:left), Dirichlet(:right, 0.0), [Wall(w) for w ∈ BOX_WALLS]...]), m)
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
            quietly(() -> write_results(5, nothing, m, w, bcs, ("U", U, SI.velocity), ("p", p, SI.pressure), ("rho", rho, SI.density)))
            quietly(() -> save_postprocessing(5, nothing, m, w, bcs, ("U_mean", VectorField(m)), ("Q_nodes", NodeScalarField(m))))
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
                @test length(foam_values(joinpath(t, "U_mean"), SVector{3,Float64}, n)) == n
                npts = parse(Int, match(r"nPoints: (\d+)", read(joinpath("processor$(rank())", "constant", "polyMesh", "owner"), String))[1])
                @test length(foam_values(joinpath(t, "Q_nodes"), SVector{1,Float64}, npts)) == npts
                @test foam_values(joinpath(t, "U"), SVector{3,Float64}, n) ≈ [c.centre for c ∈ m.cells[1:n]] rtol=1e-14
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
                write_results(1, nothing, m, initialise_writer(VTK(), m), bcs, ("id", id))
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

TB.name !== :cuda && @testset "OpenFOAM files round trip: scalar, vector, tensor, symmetric tensor and flux, 2D and 3D" begin
    for mesh ∈ (BOX, test_mesh_2d(4, 3; jitter=0.15))
        m = backend_mesh(TB, mesh)
        U, p, G, S, phi = VectorField(m), ScalarField(m), TensorField(m), SymmetricTensorField(m), FaceScalarField(m)
        initialise!(m, U, box_u)
        for (k, c) ∈ enumerate((p, Fields.parts(G)..., Fields.parts(S)...))
            c.values .= k .+ (1:length(c.values)) ./ 7
        end
        phi.values .= sin.(1:length(phi.values))
        cd(shared_dir(TB)) do
            w = quietly(() -> initialise_writer(OpenFOAM(), m))
            attach_state!(w, phi, (; dt=0.1))
            quietly(() -> write_results(2, nothing, m, w, (;), ("U", U), ("p", p), ("G", G), ("S", S)))
            t, l = joinpath(w.dir, "2"), w.layout
            back(name, f; cell=true) = XCALibre.IOFormats.read_foam_field(joinpath(t, name), Float64, length(Fields.parts(f)), l;
                cell, oriented=!cell)
            n = l.n_cells
            @test all(((name, f),) -> back(name, f) == [c.values[1:n] for c ∈ Fields.parts(f)], (("U", U), ("p", p), ("G", G), ("S", S)))
            @test back("phi", phi; cell=false)[1] == phi.values
            @test occursin("class       volSymmTensorField", read(joinpath(t, "S"), String)) && isfile(joinpath(t, "uniform", "time"))
        end
    end
end

# NEW SECTION: area-weighted surface_average
function patch_means(tb)
    _, sim = force_case(tb)
    s = sim(Wall(:bottom, collect(UW)))
    [surface_average(s, :U, :left), SVector(surface_average(s, :p, :left), 0.0, 0.0)]
end

@testset "surface_average is area weighted" begin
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
channel_output(; iterations, output, kw...) = bound(incompressible(TB; iterations, transient=true, kw...); output)

TB.name === :cpu && @testset "binary vtu equals the ASCII values; .pvd/.vtk.series list the written steps; adaptive steps land" begin
    for mesh ∈ (test_mesh_3d(3, 2, 2; jitter=0.1), test_mesh_2d(4, 3; cells=:tri), test_mesh_2d(3, 2; float_type=Float32, integer_type=Int64))
        U, p = VectorField(mesh), ScalarField(mesh)
        initialise!(mesh, U, box_u)
        initialise!(mesh, p, p_field)
        cd(mktempdir()) do
            write_results(2, nothing, mesh, quietly(() -> initialise_writer(VTK(binary=true), mesh)), nothing, ("U", U), ("p", p))
            b = read_vtu("iteration_2.vtu")
            @test b["p"] == Array(p.values) && b["U"] == interleaved(U.x, U.y, U.z)
            @test eltype(b["points"]) == eltype(p.values) && eltype(b["connectivity"]) == eltype(mesh.cell_nodes)
            if mesh isa Mesh3
                write_results(3, nothing, mesh, quietly(() -> initialise_writer(VTK(binary=false), mesh)), nothing, ("U", U), ("p", p))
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
            quietly(() -> run!(channel_output(; iterations=5, dt, output=Output(; format, every=Iterations(2)))))
            @test [f for (_, f) ∈ collection(file)] == ["time_$t.$ext" for t ∈ ("0.0004", "0.0008", "0.001")]
            @test first.(collection(file)) ≈ [2dt, 4dt, 5dt] rtol=1e-12
        end
    end
    # the controller's step except the step or two before a write time, which land on it
    cd(mktempdir()) do
        w = 1e-3
        sim = channel_output(; iterations=14, dt=Adaptive(initial=2e-4, max_courant=0.3),
            output=Output(; format=VTK(binary=true), every=TimeInterval(w)))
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
# cell and node values
function q_of(m, bcs, U0, scheme=Gauss())
    U = VectorField(m)
    initialise!(m, U, U0)
    map((AtCell(), AtNode())) do location
        r = Region(:main, m, Clock(Float64), (; U), (; schemes=(U=Schemes(gradient=scheme),), boundaries=(; U=bcs)))
        q = bind(Qcriterion(:U; location), r)
        update!(q)
        q.Q
    end
end
u_seam(x, y, z) = SVector(cospi(2x)*y, sinpi(2x) + y^2, 0.0)

TB.name === :cpu && @testset "Qcriterion across a periodic seam: cells and nodes as on the doubled domain, every gradient scheme" begin
    P, W = connect(test_mesh_2d(6, 4), [(:left, :right)]), test_mesh_2d(12, 4; lengths=(2.0, 1.0))
    pb = bind_patches((U=[Periodic(:left, :right), Zerogradient(:bottom), Zerogradient(:top)],), P).U
    wb = bind_patches((U=[Zerogradient(s) for s ∈ SIDES],), W).U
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
        bcs = bind_patches((U=[Zerogradient(b.name) for b ∈ mesh.boundaries],), mesh).U
        Qc, Qn = q_of(mesh, bcs, box_u)
        @test length(Qn) == length(mesh.node_coords)
        cd(mktempdir()) do
            quietly(() -> save_postprocessing(1, nothing, mesh, initialise_writer(VTK(binary=true), mesh), nothing, ("Qc", Qc), ("Qn", Qn)))
            b = read_vtu("iteration_1_postprocessed.vtu")
            @test b["Qn"] == Qn.values && b["Qc"] == Qc.values
            txt = read("iteration_1_postprocessed.vtu", String)
            @test findfirst("Name=\"Qn\"", txt).start > findfirst("<PointData>", txt).start > findfirst("Name=\"Qc\"", txt).start
            quietly(() -> save_postprocessing(2, nothing, mesh, initialise_writer(VTK(binary=false), mesh), nothing, ("Qc", Qc), ("Qn", Qn)))
            if mesh isa Mesh3
                txt = read("iteration_2_postprocessed.vtu", String)
                @test ascii_array(txt, "Qn") == Qn.values && occursin("<PointData>", txt)
                w = quietly(() -> initialise_writer(OpenFOAM(), mesh))
                quietly(() -> save_postprocessing(3, nothing, mesh, w, (; U=bcs), ("Qn", Qn)))
                f = read(joinpath("3", "Qn"), String)
                @test occursin("class       pointScalarField", f) && count("type calculated", f) == length(mesh.boundaries)
                @test only.(foam_values(joinpath("3", "Qn"), SVector{1,Float64}, length(Qn.values))) == Qn.values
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

TB.name === :cpu && @testset "JSON writer: escapes, non-finite numbers as null, Float32, keys in order" begin
    s = sprint(XCALibre.IOFormats.write_json, (b="q\"\\\n\t\u01é", a=(1.5f-5, NaN, Inf, nothing, true, -3), d=Dict(:z => 1, :y => [])))
    @test read_json(s) == Dict("b" => "q\"\\\n\t\u01é", "a" => Any[1.5e-5, nothing, nothing, nothing, true, -3], "d" => Dict("z" => 1, "y" => Any[]))
    @test findfirst("\"b\"", s) < findfirst("\"a\"", s) && findfirst("\"y\"", s) < findfirst("\"z\"", s)
end

@testset "case.json is describe(sim); a fresh run over another run's files is refused, a continued or restarted run is not" begin
    case(; kw...) = bound(incompressible(TB; iterations=2); output=Output(), monitors=(Forces(:bottom),), kw...)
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
        desc = describe(sim) # collective
        shown = sprint(show, MIME"text/plain"(), desc)
        barrier()
        if rank() == 0
            @test occursin(r"U +m/s +cell +U +- +yes", shown) && desc.run.directory == "."
            d = read_json(read("case.json", String))
            @test d["xcalibre"]["version"] == string(pkgversion(XCALibre)) && d["julia"] == string(VERSION)
            @test d["ranks"] == (is_distributed(TB) ? D.MPI.Comm_size(TB.comm) : 1) && d["mesh"]["cells"] == length(channel_mesh().cells)
            @test d["models"]["type"] == "Physics" && d["algorithm"]["type"] == "SIMPLE" && d["models"]["material"]["nu"] == 1e-5
            @test all(k -> haskey(d["schemes"], k) && haskey(d["solvers"], k) && haskey(d["boundaries"], k), ("U", "p"))
            f = Dict(x["name"] => x for x ∈ d["fields"])
            @test (f["U"]["location"], f["U"]["solved"], f["p"]["solved"], d["run"]["directory"]) == ("cell", "U", "p", ".")
            @test all(x -> x["solved"] === nothing, (x for x ∈ d["fields"] if x["name"] ∉ ("U", "p")))
            @test (f["U"]["units"], f["p"]["units"], d["monitors"][1]["row_units"]["Fpx"], d["monitors"][1]["row_units"]["Mz"]) ==
                ("m/s", "m^2/s^2", "N", "N*m")
            @test f["U"]["written"] && length(f["U"]["min"]) == 3 && f["U"]["min"][1] <= f["U"]["max"][1] && f["p"]["min"] <= f["p"]["max"]
            @test d["run"]["time"]["iterations"] == 2 && d["run"]["output"]["type"] == "Output" && d["equations"] == ["U", "p"]
        end
        (fresh, again, continued, restarted)
    end
    @test n == (0, 2, 0, 0)
end
