# Fingerprint cases: case(tb; iterations) -> (model, config, keywords of Simulation). Tiny in-memory
# meshes, tight inner solves (rtol 1e-8) so the trajectory does not depend on solver noise.

using XCALibre.Testing

tight(solver, relax; preconditioner=Jacobi(), kw...) = SolverSetup(; solver, preconditioner, convergence=1e-15, relax,
    rtol=1e-8, atol=1e-12, itmax=2000, kw...)

const U_IN, K_IN, W_IN = 0.5, 0.01, 100.0
const CHANNEL = (nx=12, ny=6, lengths=(0.06, 0.02), skew=0.1, jitter=0.15)

channel_mesh(; cells=:quad, kw...) = test_mesh_2d(CHANNEL.nx, CHANNEL.ny; CHANNEL.lengths, CHANNEL.skew,
    CHANNEL.jitter, cells, kw...)

zg(names...) = [Zerogradient(s) for s ∈ names]

# inlet left, outlet right, wall bottom (wall functions with `wallfn`), symmetry top
function channel_bcs(turbulence; wallfn=false)
    U = [Dirichlet(:left, [U_IN, 0.0, 0.0]), Extrapolated(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)]
    p = [Extrapolated(:left), Dirichlet(:right, 0.0), Wall(:bottom), Symmetry(:top)]
    turbulence === nothing && return (; U, p)
    k = [Dirichlet(:left, K_IN), Zerogradient(:right), wallfn ? KWallFunction(:bottom) : Dirichlet(:bottom, 1e-12), Symmetry(:top)]
    omega = [Dirichlet(:left, W_IN), Zerogradient(:right), wallfn ? OmegaWallFunction(:bottom) : Dirichlet(:bottom, W_IN), Symmetry(:top)]
    nut = [Dirichlet(:left, K_IN/W_IN), Extrapolated(:right), wallfn ? NutWallFunction(:bottom) : Dirichlet(:bottom, 0.0), Symmetry(:top)]
    turbulence isa KOmegaLKE && return (; U, p, k, omega, nut,
        kl=[Dirichlet(:left, 0.01K_IN), Zerogradient(:right), Dirichlet(:bottom, 0.0), Symmetry(:top)])
    (; U, p, k, omega, nut)
end

# the keywords of Simulation of every case: the run length, no files
simulation(; dt=nothing, iterations, outer_loops=1, kw...) =
    (; runtime=Runtime(; iterations, dt, outer_loops), output=nothing, kw...)

"""
Incompressible channel on `tb`; `variant=true` selects second-order convection with one limiter
per field.
"""
function incompressible(tb; iterations, turbulence=nothing, transient=false, dt=2e-4, time_scheme=nothing,
        mesh=channel_mesh(), dmesh=backend_mesh(tb, mesh), variant=false, laplacian=Corrected(), wallfn=false,
        relax=nothing, p_preconditioner=Jacobi(), models=(), algorithm=nothing, outer_loops=1, kw...)
    model = Physics(time=transient ? Transient() : Steady(), flow=Incompressible(), material=Newtonian(nu=1e-5),
        turbulence=turbulence, domain=dmesh, models=models)
    rans = turbulence !== nothing
    rU, rp, rt = something(relax, transient ? (1.0, 1.0, 1.0) : (0.7, 0.3, 0.6))
    div(n) = !variant ? Upwind() : n === :U ? (transient ? LUSTLU() : LinearUpwind()) : LinearUpwind()
    lim = (U=MFaceBased(), p=CellBased(), k=Venkatakrishnan(5.0), omega=FaceBased())
    sch(n; d=true) = variant ? Schemes(divergence=d ? div(n) : Linear(), laplacian=laplacian, limiter=get(lim, n, NoLimiter())) :
        Schemes(divergence=d ? Upwind() : Linear(), laplacian=laplacian)
    solvers = (U=tight(Bicgstab(), rU), p=tight(Cg(), rp; preconditioner=p_preconditioner))
    schemes = (U=sch(:U), p=sch(:p; d=false))
    initial = (U=[U_IN, 0.0, 0.0], p=0.0)
    if rans
        solvers = (; solvers..., k=tight(Bicgstab(), rt), omega=tight(Bicgstab(), rt))
        schemes = (; schemes..., k=sch(:k), omega=sch(:omega))
        turbulence isa Union{KOmegaSST,KOmegaLKE} && (solvers = (; solvers..., y=tight(Cg(), 1.0));
            schemes = (; schemes..., y=Schemes()))
        turbulence isa KOmegaLKE && (solvers = (; solvers..., kl=tight(Bicgstab(), rt)); schemes = (; schemes..., kl=sch(:k)))
        initial = (; initial..., k=K_IN, omega=W_IN, nut=K_IN/W_IN, (turbulence isa KOmegaLKE ? (; kl=0.01K_IN) : (;))...)
    end
    config = Configuration(; algorithm, solvers, schemes, time=time_scheme, boundaries=channel_bcs(turbulence; wallfn),
        initial)
    model, config, simulation(; iterations, dt=transient ? dt : nothing, outer_loops, kw...)
end

# LES of a 3D channel: walls bottom and top, symmetry back and front
function les(tb; iterations, turbulence=Smagorinsky(), variant=false, flux_memory=variant ? LimitedFluxMemory() : nothing, kw...)
    dmesh = backend_mesh(tb, test_mesh_3d(6, 4, 4; lengths=(0.06, 0.02, 0.02), jitter=0.1))
    model = Physics(time=Transient(), flow=Incompressible(), material=Newtonian(nu=1e-5), turbulence=turbulence,
        domain=dmesh)
    w, s = (:bottom, :top), (Symmetry(:back), Symmetry(:front))
    bcs = (U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Zerogradient(:right), Wall.(w, Ref([0.0, 0.0, 0.0]))..., s...],
        p=[Zerogradient(:left), Dirichlet(:right, 0.0), Wall.(w)..., s...],
        nut=[Extrapolated(:left), Extrapolated(:right), Dirichlet.(w, 0.0)..., s...])
    keq = turbulence isa KEquation
    keq && (bcs = (; bcs..., k=[Dirichlet(:left, 2e-5), Zerogradient(:right), Dirichlet.(w, 0.0)..., s...]))
    sch = Schemes(divergence=Upwind())
    ksch = variant ? Schemes(divergence=LinearUpwind(), limiter=Venkatakrishnan(5.0)) : sch
    initial = (U=[U_IN, 0.0, 0.0], p=0.0, nut=0.0, (keq ? (; k=2e-5) : (;))...)
    config = Configuration(algorithm=PISO(; flux_memory), solvers=(U=tight(Bicgstab(), 1.0), p=tight(Cg(), 1.0), k=tight(Bicgstab(), 1.0)),
        schemes=(U=sch, p=sch, k=ksch), boundaries=bcs, initial=initial)
    model, config, simulation(; iterations, dt=1e-4, kw...)
end

# weakly compressible or compressible channel with a heated wall
function compressible(tb; iterations, flow=WeaklyCompressible(), transient=true, dt=1e-4,
        energy=SensibleEnthalpy, turbulence=nothing, mesh=channel_mesh(), variant=false, relax=nothing,
        time_scheme=nothing, algorithm=nothing, outer_loops=1,
        material=IdealGas(cp=1005.0, gamma=1.4, nu=1e-4, kappa=PrandtlNumber(0.7)), kw...)
    Tref, p0, T0 = 288.15, 100000.0, 300.0
    dmesh = backend_mesh(tb, mesh)
    model = Physics(time=transient ? Transient() : Steady(), flow=flow, material=material, turbulence=turbulence,
        energy=energy(Tref=Tref), domain=dmesh)
    bcs = (
        U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Extrapolated(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)],
        p=[Extrapolated(:left), Dirichlet(:right, p0), Wall(:bottom), Symmetry(:top)],
        he=[FixedTemperature(:left, T0), Extrapolated(:right), FixedTemperature(:bottom, 330.0), Symmetry(:top)])
    r = something(relax, transient ? 1.0 : 0.7)
    solvers = (U=tight(Bicgstab(), r), p=tight(Cg(), transient ? 1.0 : 0.3), he=tight(Bicgstab(), r))
    d2(lim) = variant ? Schemes(divergence=LinearUpwind(), limiter=lim) : Schemes(divergence=Upwind())
    schemes = (rho=Schemes(), U=d2(MFaceBased()), p=Schemes(limiter=variant ? CellBased() : NoLimiter()), he=d2(CellBased()))
    initial = (U=[U_IN, 0.0, 0.0], p=p0, T=T0, rho=p0/(287.0*T0))
    if turbulence !== nothing
        (; k, omega, nut) = channel_bcs(turbulence)
        bcs = (; bcs..., k, omega, nut)
        solvers = (; solvers..., k=tight(Bicgstab(), r), omega=tight(Bicgstab(), r))
        schemes = (; schemes..., k=Schemes(divergence=Upwind()), omega=Schemes(divergence=Upwind()))
        initial = (; initial..., k=K_IN, omega=W_IN, nut=K_IN/W_IN)
    end
    config = Configuration(; algorithm, solvers, schemes, time=time_scheme, boundaries=bcs, initial)
    model, config, simulation(; iterations, dt=transient ? dt : nothing, outer_loops, kw...)
end

# heat conduction in a solid, `T` fixed on left and bottom
function conduction(tb; iterations, transient=false, mesh=channel_mesh(), laplacian=Corrected(), time_scheme=nothing, kw...)
    dmesh = backend_mesh(tb, mesh)
    model = Physics(time=transient ? Transient() : Steady(), material=ConductingSolid(kappa=10.0, cp=500.0, rho=8000.0),
        energy=Conduction(), domain=dmesh)
    names = boundary_names(mesh)
    T = [n === :left ? Dirichlet(n, 10.0) : n === :bottom ? Dirichlet(n, 20.0) : Zerogradient(n) for n ∈ names]
    config = Configuration(solvers=(T=tight(Cg(), 1.0),), schemes=(T=Schemes(laplacian=laplacian),), time=time_scheme,
        boundaries=(; T), initial=(T=15.0,))
    model, config, simulation(; iterations, dt=transient ? 0.1 : nothing, kw...)
end

boundary_names(mesh) = Tuple(b.name for b ∈ mesh.boundaries)

# laminar channel in 3D: inlet left, outlet right, walls bottom and top, symmetry back and front
function channel_3d(tb; iterations, cells=:hex, kw...)
    mesh = test_mesh_3d(6, 3, 3; lengths=(0.06, 0.02, 0.02), skew=0.1, jitter=0.1, cells)
    dmesh = backend_mesh(tb, mesh)
    model = Physics(time=Steady(), flow=Incompressible(), material=Newtonian(nu=1e-5), domain=dmesh)
    bcs = (U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Extrapolated(:right), Wall(:bottom, [0.0, 0.0, 0.0]),
            Wall(:top, [0.0, 0.0, 0.0]), Symmetry(:back), Symmetry(:front)],
        p=[Extrapolated(:left), Dirichlet(:right, 0.0), Wall(:bottom), Wall(:top), Symmetry(:back), Symmetry(:front)])
    config = Configuration(solvers=(U=tight(Bicgstab(), 0.7), p=tight(Cg(), 0.3)),
        schemes=(U=Schemes(divergence=LinearUpwind(), limiter=MFaceBased()), p=Schemes(limiter=CellBased())),
        boundaries=bcs, initial=(U=[U_IN, 0.0, 0.0], p=0.0))
    model, config, simulation(; iterations, kw...)
end

# channel periodic between bottom and top
function periodic_channel(tb; iterations, kw...)
    dmesh = backend_mesh(tb, channel_mesh(); periodic_patches=[(:bottom, :top)])
    model = Physics(time=Steady(), flow=Incompressible(), material=Newtonian(nu=1e-5), domain=dmesh)
    bcs = (U=[Dirichlet(:left, [U_IN, 0.1, 0.0]), Extrapolated(:right), Periodic(:bottom, :top)],
        p=[Extrapolated(:left), Dirichlet(:right, 0.0), Periodic(:bottom, :top)])
    config = Configuration(solvers=(U=tight(Bicgstab(), 0.7), p=tight(Cg(), 0.3)),
        schemes=(U=Schemes(divergence=Upwind()), p=Schemes()), boundaries=bcs, initial=(U=[U_IN, 0.0, 0.0], p=0.0))
    model, config, simulation(; iterations, kw...)
end

# walled box with a rotating zone in its centre (SIMPLE)
function mrf(tb; iterations, kw...)
    mesh = add_cellgroup!(test_mesh_2d(8, 8; lengths=(0.2, 0.2), jitter=0.1), :zone, Circle([0.1, 0.1], 0.06))
    dmesh = backend_mesh(tb, mesh)
    zone = RotatingZone(:zone; omega=10, axis=(0, 0, 1), origin=(0.1, 0.1, 0.0))
    model = Physics(time=Steady(), flow=Incompressible(), material=Newtonian(nu=1e-3), sources=(U=(zone,),), domain=dmesh)
    bcs = (U=[Wall(n, [0.0, 0.0, 0.0]) for n ∈ (:left, :right, :bottom, :top)], p=[Wall(n) for n ∈ (:left, :right, :bottom, :top)])
    config = Configuration(algorithm=SIMPLE(pref=0.0), solvers=(U=tight(Bicgstab(), 0.5), p=tight(Cg(), 0.3)),
        schemes=(U=Schemes(divergence=Upwind()), p=Schemes()), boundaries=bcs, initial=(U=[0.0, 0.0, 0.0], p=0.0))
    model, config, simulation(; iterations, kw...)
end

# supersonic channel, density based; `turbulence` a RANS model with wall functions on the bottom wall
function godunov(tb; iterations, turbulence=nothing, energy=TotalEnergy(), dt=1e-6, plimiter=NoLimiter(),
        time_scheme=nothing, kw...) # `time_scheme`: that of the implicit solver
    gamma, cp, T0, p0 = 1.4, 1005.0, 300.0, 101325.0
    Uinf = 1.2*sqrt(gamma*cp*(1 - 1/gamma)*T0)
    dmesh = backend_mesh(tb, channel_mesh())
    model = Physics(time=Transient(), flow=Compressible(), material=IdealGas(cp=cp, gamma=gamma, nu=1e-5,
        kappa=PrandtlNumber(0.7)), turbulence=turbulence, energy=energy, domain=dmesh)
    bcs = (U=[Dirichlet(:left, [Uinf, 0.0, 0.0]), Zerogradient(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Slip(:top)],
        p=[Dirichlet(:left, p0), zg(:right, :bottom, :top)...], T=[Dirichlet(:left, T0), zg(:right, :bottom, :top)...])
    rans = turbulence !== nothing
    k_in, w_in = 1.5*(0.01Uinf)^2, 1000.0
    rans && (bcs = (; bcs..., k=[Dirichlet(:left, k_in), Zerogradient(:right), Dirichlet(:bottom, 0.0), Zerogradient(:top)],
        omega=[Dirichlet(:left, w_in), Zerogradient(:right), OmegaWallFunction(:bottom), Zerogradient(:top)],
        nut=[Extrapolated(:left), Extrapolated(:right), NutWallFunction(:bottom), Zerogradient(:top)]))
    solvers = (rho=(convergence=1e-15,),)
    schemes = (U=Schemes(), p=Schemes(limiter=plimiter), T=Schemes())
    initial = (U=[Uinf, 0.0, 0.0], p=p0, T=T0)
    rans && (solvers = (; solvers..., k=tight(Bicgstab(), 1.0), omega=tight(Bicgstab(), 1.0));
        schemes = (; schemes..., k=Schemes(), omega=Schemes()); initial = (; initial..., k=k_in, omega=w_in, nut=k_in/w_in))
    implicit = !isnothing(time_scheme)
    implicit && (solvers = (; solvers..., W=tight(Bicgstab(), 1.0)))
    algorithm = Godunov(flux=HLLC(), reconstruction=rans ? Upwind() : MUSCL(VanLeer()), time_stepping=implicit ? Implicit() : rans ? FEuler() : RK2())
    config = Configuration(; algorithm, solvers, schemes, boundaries=bcs, initial, time=time_scheme)
    model, config, simulation(; iterations, dt, kw...)
end

# liquid film on an inclined plate: inlet left, outlet right
function film(tb; iterations, periodic=false, energy=Isothermal(), mesh=test_mesh_2d(12, 4; lengths=(0.05, 0.004), jitter=0.1),
        ridge=x -> 0.0, kw...)
    dmesh = backend_mesh(tb, mesh;
        periodic_patches=periodic ? [(:bottom, :top)] : ())
    nu, rho, g, ϕ = 0.001003/998.2, 998.2, 9.81, 30
    hN = (3*nu*(25.53e-5/0.51)/(g*sind(ϕ)))^(1/3)
    UN = 25.53e-5/0.51/hN
    model = Physics(time=Transient(), flow=EFM(sigma=0.07, beta=1, theta_m=75, gravity=(g*sind(ϕ), 0.0, -g*cosd(ϕ))),
        material=Newtonian(nu=nu, rho=rho), energy=energy, domain=dmesh)
    sides = periodic ? (Periodic(:bottom, :top),) : (Extrapolated(:bottom), Extrapolated(:top))
    bcs = (U=[Dirichlet(:left, [UN/1.5, 0.0, 0.0]), Extrapolated(:right), sides...],
        h=[Dirichlet(:left, 1.5hN), Extrapolated(:right), sides...])
    config = Configuration(solvers=(U=tight(Bicgstab(), 1.0), h=tight(Bicgstab(), 1.0)),
        schemes=(U=Schemes(divergence=Upwind()), h=Schemes(divergence=LUST())), boundaries=bcs,
        initial=(U=[UN, 0.0, 0.0], h=x -> hN*(1 + ridge(x))))
    model, config, simulation(; iterations, dt=1e-4, kw...)
end

# water column collapsing in a closed box open at the top; a VOF or, with `mixture`, a drift-flux flow
# `periodic`: left and right periodic; `variant`: second-order momentum convection
function multiphase(tb; iterations, mixture=false, periodic=false, closed=false, variant=false, gravity=[0.0, -9.81, 0.0], sigma=0.072,
        laplacian=Corrected(), mesh=test_mesh_2d(8, 8; lengths=(0.1, 0.1), jitter=0.1),
        alpha=(x, y, z) -> x < 0.05 && y < 0.06 ? 1.0 : 0.0, initial=(;), algorithm=(;), kw...)
    dmesh = backend_mesh(tb, mesh; periodic_patches=periodic ? [(:left, :right)] : ())
    material = TwoPhaseMixture(sigma=mixture ? 0.0 : sigma, phase1=Newtonian(mu=1.0e-3, rho=1000.0),
        phase2=mixture ? Newtonian(mu=1.8e-5, rho=2500.0) : Newtonian(mu=1.8e-5, rho=1.2))
    flow = mixture ? DriftFlux(diameter=2.0e-4, gravity=gravity) : VOF(gravity=gravity)
    model = Physics(time=Transient(), flow=flow, material=material, domain=dmesh)
    w = [0.0, 0.0, 0.0]
    lr = periodic ? (Periodic(:left, :right),) : nothing
    bcs = (U=[(periodic ? lr : (Wall(:left, w), Wall(:right, w)))..., Wall(:bottom, w), closed ? Wall(:top, w) : Zerogradient(:top)],
        p_rgh=[(periodic ? lr : zg(:left, :right))..., Zerogradient(:bottom), closed ? Zerogradient(:top) : Dirichlet(:top, 0.0)],
        alpha=[(periodic ? lr : zg(:left, :right))..., zg(:bottom, :top)...])
    Usch = variant ? Schemes(divergence=LinearUpwind(), limiter=MFaceBased(), laplacian=laplacian) :
        Schemes(divergence=Upwind(), laplacian=laplacian)
    schemes = (U=Usch, p=Schemes(laplacian=laplacian), p_rgh=Schemes(laplacian=laplacian), alpha=Schemes(divergence=Upwind()))
    config = Configuration(algorithm=VOFPISO(; cAlpha=mixture ? 0.0 : 1.0, algorithm...),
        solvers=(U=tight(Bicgstab(), 1.0), p_rgh=tight(Cg(), 1.0), alpha=tight(Bicgstab(), 1.0)), schemes=schemes,
        boundaries=bcs, initial=(p=0.0, U=w, alpha=x -> alpha(x...), initial...))
    model, config, simulation(; iterations, dt=1e-4, kw...)
end

# metal and gas in a box, at rest or falling, with their energy; `walls`: conditions of T by patch, else insulated; `open`:
# patches at p_rgh = 0; `flip`: the gas is the first phase
const METAL = (rho=7000.0, mu=5e-3, cp=700.0, kappa=30.0)
const LAWS = (; METAL..., cp=Polynomial(:T, (500.0, 0.2)), kappa=Tabulated(:T, [300.0, 1700.0], [15.0, 35.0]),
    mu=Tabulated(:T, [1700.0, 2500.0], [6e-3, 2e-3]))
const GAS = (rho=1.0, mu=2e-5, cp=1500.0, kappa=0.03)
const STEEL = Melting(T_solidus=1650.0, T_liquidus=1700.0, L=2.7e5)
function metal_box(tb; iterations, mesh=test_mesh_2d(8, 8; lengths=(0.1, 0.1), jitter=0.1), metal=METAL, gas=GAS, melting=nothing,
        Tref=300.0, alpha=x -> x[1] < 0.05 && x[2] < 0.06, T=350.0, walls=(;), gravity=(0.0, -9.81, 0.0), flow=VOF(; gravity),
        sources=(;), models=(), open=(), flip=false, dt=1e-3, kw...)
    phases = (metal=Newtonian(; metal..., melting), gas=Newtonian(; gas...))
    closed(bc) = [bc(b.name) for b ∈ mesh.boundaries]
    model = Physics(; time=Transient(), flow, energy=SensibleEnthalpy(; Tref), domain=backend_mesh(tb, mesh), sources, models,
        material=TwoPhaseMixture(; (flip ? reverse(phases) : phases)...))
    linear(solver) = SolverSetup(; solver, preconditioner=Jacobi(), rtol=0.0, atol=1e-12, itmax=1000, convergence=1e-12, relax=1.0)
    upwind = Schemes(divergence=Upwind())
    config = Configuration(; algorithm=VOFPISO(pref=isempty(open) ? 0.0 : nothing), schemes=(U=upwind, p=Schemes(), p_rgh=Schemes(), alpha=upwind, T=upwind),
        solvers=(U=linear(Bicgstab()), p_rgh=linear(Cg()), alpha=linear(Bicgstab()), T=linear(Bicgstab())),
        boundaries=(U=closed(p -> p ∈ open ? Zerogradient(p) : Wall(p, [0.0, 0.0, 0.0])),
            p_rgh=closed(p -> p ∈ open ? Dirichlet(p, 0.0) : Zerogradient(p)), alpha=closed(Zerogradient),
            T=closed(p -> haskey(walls, p) ? Dirichlet(p, walls[p]) : Zerogradient(p))),
        initial=(p=0.0, U=[0.0, 0.0, 0.0], alpha=x -> flip ? 1.0 - alpha(x) : Float64(alpha(x)), T=T isa Real ? T : x -> T(x)))
    model, config, simulation(; iterations, dt, kw...)
end

# NEW SECTION: the fingerprint cells

# name => (case, iterations, keywords)
cell(case, n, kw=(;)) = (; case, n, kw)
const CELLS = [
    "heat_steady" => cell(conduction, 6),
    "heat_transient_tri" => cell(conduction, 6, (transient=true, mesh=channel_mesh(cells=:tri))),
    "heat_tet_orthogonal" => cell(conduction, 4, (mesh=test_mesh_3d(4, 3, 3; jitter=0.15, cells=:tet), laplacian=Orthogonal())),
    "heat_corrected" => cell(conduction, 4, (laplacian=Corrected(),)),
    "simple_laminar" => cell(incompressible, 8),
    "simple_laminar_tri" => cell(incompressible, 8, (mesh=channel_mesh(cells=:tri),)),
    "simple_orthogonal" => cell(incompressible, 8, (laplacian=Orthogonal(),)),
        "simple_komega_variant" => cell(incompressible, 8, (turbulence=KOmega(), variant=true)),
    "simplec_sst_wallfn" => cell(incompressible, 8, (turbulence=KOmegaSST(), wallfn=true, algorithm=SIMPLEC())),
    "coupled_sst_wallfn" => cell(incompressible, 8, (turbulence=KOmegaSST(), wallfn=true, algorithm=Coupled(), relax=(0.95, 1.0, 0.6))),
    "simple_lke_variant" => cell(incompressible, 8, (turbulence=KOmegaLKE(Tu=0.01), variant=true)),
    "simple_periodic" => cell(periodic_channel, 8),
    "simple_hex" => cell(channel_3d, 6),
    "simple_tet" => cell(channel_3d, 6, (cells=:tet,)),
    "piso_laminar_variant" => cell(incompressible, 6, (transient=true, variant=true)),
    "piso_komega" => cell(incompressible, 6, (turbulence=KOmega(), transient=true)),
    "piso_outer2_relax" => cell(incompressible, 6, (transient=true, outer_loops=2, relax=(0.7, 0.9, 0.8))),
    "piso_cn" => cell(incompressible, 6, (transient=true, time_scheme=CrankNicolson())),
    "les_smagorinsky_nc0" => cell(les, 4),
    "les_wale" => cell(les, 4, (turbulence=WALE(),)),
    "les_kequation_variant" => cell(les, 4, (turbulence=KEquation(), variant=true)),
    "csimple_he_variant" => cell(compressible, 8, (flow=Compressible(), transient=false, variant=true)),
    "csimple_internal_nc0_pref" => cell(compressible, 8, (flow=Compressible(), transient=false, energy=InternalEnergy,
        algorithm=CSIMPLE(pref=100000.0))),
    "csimplec_komega" => cell(compressible, 8, (transient=false, turbulence=KOmega(), algorithm=CSIMPLEC())),
    "cpiso_he" => cell(compressible, 6),
    "cpiso_outer2_relax" => cell(compressible, 6, (outer_loops=2, algorithm=CPISO(ncorrectors=1), relax=0.8)),
    "cpiso_nc0_pref" => cell(compressible, 6, (algorithm=CPISO(pref=100000.0),)),
    "mrf" => cell(mrf, 8),
    "godunov_laminar" => cell(godunov, 10),
    "godunov_sst" => cell(godunov, 10, (turbulence=KOmegaSST(),)),
    "film" => cell(film, 6),
    "film_periodic" => cell(film, 6, (periodic=true,)),
    "vof" => cell(multiphase, 6),
    "vof_periodic_variant" => cell(multiphase, 6, (periodic=true, variant=true)),
    "mixture" => cell(multiphase, 6, (mixture=true,)),
    "vof_melting" => cell(metal_box, 6, (metal=LAWS, melting=STEEL, T=x -> x[2] < 0.03 ? 1900.0 : 1640.0, outer_loops=2)),
]

# run-time post-processing of the fingerprint cells
pp_2d = (FieldAverage(:U; name="U_mean"), FieldRMS(:p; name="p_rms", start=AtTime(2e-4)), ReynoldsStress(:U), Qcriterion(:U),
    Probe(:U, [0.03, 0.01, 0.0]; name="probe_U"))
pp_3d = (FieldAverage(:U; name="U_mean"), FieldRMS(:p; name="p_rms", start=AtIteration(2)))
