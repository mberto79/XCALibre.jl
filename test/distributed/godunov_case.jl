# shared density-based (godunov!) case for the distributed tests: Mach 1.2 flow past a 2D
# cylinder, laminar or KOmegaSST with Dirichlet walls (no wall functions) so the serial and
# distributed runs match to round-off.

using XCALibre.Testing: bound

cylinder_mesh() = UNV2D_mesh(
    joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "cylinder_d10mm_5mm.unv"), scale=0.001)

const g_gamma = 1.4
const g_cp = 1005.0
const g_T = 300.0
const g_p = 101325.0
const g_U = 1.2 * sqrt(g_gamma * g_cp * (1.0 - 1.0/g_gamma) * g_T)
const g_k = 1.5 * (0.01 * g_U)^2
const g_w = 1e5

function godunov_bcs(sst)
    U = [Dirichlet(:inlet, [g_U, 0.0, 0.0]), Zerogradient(:outlet),
         Wall(:cylinder, [0.0, 0.0, 0.0]), Slip(:top), Slip(:bottom)]
    p = [Dirichlet(:inlet, g_p), Zerogradient(:outlet), Zerogradient(:cylinder),
         Zerogradient(:top), Zerogradient(:bottom)]
    T = [Dirichlet(:inlet, g_T), Zerogradient(:outlet), Zerogradient(:cylinder),
         Zerogradient(:top), Zerogradient(:bottom)]
    sst || return (; U, p, T)
    k = [Dirichlet(:inlet, g_k), Zerogradient(:outlet), Dirichlet(:cylinder, 0.0),
         Zerogradient(:top), Zerogradient(:bottom)]
    omega = [Dirichlet(:inlet, g_w), Zerogradient(:outlet), Dirichlet(:cylinder, 1e6),
         Zerogradient(:top), Zerogradient(:bottom)]
    nut = [Dirichlet(:inlet, g_k/g_w), Zerogradient(:outlet), Dirichlet(:cylinder, 0.0),
         Zerogradient(:top), Zerogradient(:bottom)]
    (; U, p, T, k, omega, nut)
end

gas() = IdealGas(nu=1e-5, cp=g_cp, gamma=g_gamma, kappa=PrandtlNumber(0.7))
tight() = SolverSetup(solver=Bicgstab(), rtol=1e-13, atol=1e-16,
    itmax=2000)
initial(sst) = (U=[g_U, 0.0, 0.0], p=g_p, T=g_T, (sst ? (k=g_k, omega=g_w, nut=g_k/g_w) : (;))...)

# (model, config, keywords of Simulation), marched to a steady state with `pseudo_time`; the force on the cylinder every 5 iterations
function godunov_case(mesh; sst=false, iterations=30, flux=HLLC(), reconstruction=MUSCL(VanLeer()),
        scheme=RK2(), dt=1e-7, gradient=Gauss(), pseudo_time=nothing)
    model = Physics(flow=Compressible(), material=gas(), turbulence=sst ? KOmegaSST() : nothing,
        energy=TotalEnergy(), domain=mesh)
    solvers = sst ? (k=tight(), omega=tight()) : (;)
    schemes = (U=Schemes(; gradient), p=Schemes(; gradient), T=Schemes(; gradient), (sst ? (k=Schemes(), omega=Schemes()) : (;))...)
    config = Configuration(; algorithm=Godunov(; flux, reconstruction, pseudo_time=something(pseudo_time, LocalTimeStepping())), solvers, schemes,
        boundaries=godunov_bcs(sst), initial=initial(sst))
    model, config, (; time=isnothing(pseudo_time) ? Transient(scheme; dt, iterations) : Steady(; iterations, stop_when=nothing), output=nothing, workgroup=64, progress=false,
        monitors=(Forces(:cylinder; every=Iterations(5)),))
end

# cell fields compared between the serial and distributed runs
godunov_fields(sim) = [sim[:U].x, sim[:U].y, sim[:p], sim[:T], sim[:rho],
    (haskey(sim.region.fields, :k) ? [sim[:k], sim[:omega], sim[:nut]] : [])...]
# residual histories
godunov_residuals(sim) = map(k -> sim.log.series[k].initial_residual, (rho=:rho, rhoU=:rhoU, rhoE=:rhoE))
# the force series a run wrote in `dir` (rank 0): times and pressure force
function force_series(dir)
    lines = readlines(joinpath(dir, "postProcessing", "forces_cylinder.csv"))
    head = [first(split(h, " [")) for h ∈ split(lines[1], ',')] # names without their units
    rows = [parse.(Float64, split(l, ',')) for l ∈ lines[2:end]]
    col(n) = [r[findfirst(==(n), head)] for r ∈ rows]
    (; time=col("time"), pressure=[[a, b, c] for (a, b, c) ∈ zip(col("Fpx"), col("Fpy"), col("Fpz"))])
end

# 3D: Mach 1.2 stream through a box, no-slip floor (wall distance, SST), slip elsewhere
box_mesh() = UNV3D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "3d_box_1000x1000x1000mm_5.unv"), scale=0.001)

function box_bcs()
    slip = (:y_max, :z_min, :z_max)
    zg(names...) = [Zerogradient(s) for s ∈ names]
    (U = [Dirichlet(:x_min, [g_U, 0.0, 0.0]), Zerogradient(:x_max), Wall(:y_min, [0.0, 0.0, 0.0]), [Slip(s) for s ∈ slip]...],
        p = [Dirichlet(:x_min, g_p), zg(:x_max, :y_min, slip...)...],
        T = [Dirichlet(:x_min, g_T), zg(:x_max, :y_min, slip...)...],
        k = [Dirichlet(:x_min, g_k), Zerogradient(:x_max), Dirichlet(:y_min, 0.0), zg(slip...)...],
        omega = [Dirichlet(:x_min, g_w), Zerogradient(:x_max), Dirichlet(:y_min, 1e6), zg(slip...)...],
        nut = [Dirichlet(:x_min, g_k/g_w), Zerogradient(:x_max), Dirichlet(:y_min, 0.0), zg(slip...)...])
end

function box_case(mesh; iterations=10, output=nothing)
    model = Physics(flow=Compressible(), material=gas(), turbulence=KOmegaSST(), energy=TotalEnergy(),
        domain=mesh)
    config = Configuration(algorithm=Godunov(flux=Rusanov(), reconstruction=MUSCL(MinMod()), pseudo_time=LocalTimeStepping(RK2(); max_courant=0.5)),
        solvers=(k=tight(), omega=tight()),
        schemes=(U=Schemes(), p=Schemes(), T=Schemes(), k=Schemes(), omega=Schemes()), boundaries=box_bcs(), initial=initial(true))
    model, config, (; time=Steady(; iterations, stop_when=nothing), output, workgroup=64, progress=false)
end

# difference relative to the largest value of the whole serial field (or history)
relerr(a, b, ref=b) = maximum(abs.(a .- b); init=0.0) / max(maximum(abs, ref; init=0.0), eps())

# run `godunov_case(; kw...)` serially on rank 0 (global mesh `gmesh`) and on the distributed
# mesh `dm`, and test owned/ghost fields, residual and force histories against each other
function compare_godunov(name, kw, gmesh, dm, comm; tol=get(kw, :sst, false) ? 1e-7 : 1e-9, device=identity)
    rank = MPI.Comm_rank(comm)
    n = dm.partition.n_owned
    nloc = n + dm.partition.n_ghost
    orig = dm.orig_cells
    ref = if rank == 0
        cd(mktempdir()) do
            sim = run!(bound(godunov_case(gmesh; kw...)))
            (map(f -> collect(f.values), godunov_fields(sim)), godunov_residuals(sim), force_series(pwd()))
        end
    else
        nothing
    end
    fields_s, res_s, F_s = MPI.bcast(ref, comm; root=0)

    dir = MPI.bcast(rank == 0 ? mktempdir() : nothing, comm; root=0)
    sim = cd(() -> run!(bound(godunov_case(device(dm); kw...))), dir)
    fields_d, res = map(f -> Array(f.values), godunov_fields(sim)), godunov_residuals(sim)
    F_d = MPI.bcast(rank == 0 ? force_series(dir) : nothing, comm; root=0)

    owned = [relerr(fd[1:n], fs[orig[1:n]], fs) for (fd, fs) ∈ zip(fields_d, fields_s)]
    ghost = [relerr(fd[n+1:nloc], fs[orig[n+1:nloc]], fs) for (fd, fs) ∈ zip(fields_d, fields_s)]
    dF = maximum(relerr(F_d.pressure[i], F_s.pressure[i]) for i ∈ eachindex(F_s.pressure))

    @testset "$name (rank $rank)" begin
        @test all(isfinite, res.rho)
        @test maximum(owned) < tol
        @test maximum(ghost) < tol
        @test relerr(res.rho, res_s.rho) < tol
        @test relerr(res.rhoU, res_s.rhoU) < tol
        @test relerr(res.rhoE, res_s.rhoE) < tol
        @test length(F_d.time) == length(F_s.time) && relerr(F_d.time, F_s.time) < tol
        @test dF < tol
    end
    rank == 0 && println("godunov $name n=$(MPI.Comm_size(comm)): owned=$(maximum(owned)) ",
        "ghost=$(maximum(ghost)) rho_res=$(relerr(res.rho, res_s.rho)) force=$dF")
    sim
end
