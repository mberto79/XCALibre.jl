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
    turbulence isa RANS{Laminar} && return (; U, p)
    k = [Dirichlet(:left, K_IN), Zerogradient(:right), wallfn ? KWallFunction(:bottom) : Dirichlet(:bottom, 1e-12), Symmetry(:top)]
    omega = [Dirichlet(:left, W_IN), Zerogradient(:right), wallfn ? OmegaWallFunction(:bottom) : Dirichlet(:bottom, W_IN), Symmetry(:top)]
    nut = [Dirichlet(:left, K_IN/W_IN), Extrapolated(:right), wallfn ? NutWallFunction(:bottom) : Dirichlet(:bottom, 0.0), Symmetry(:top)]
    turbulence isa RANS{KOmegaLKE} && return (; U, p, k, omega, nut,
        kl=[Dirichlet(:left, 0.01K_IN), Zerogradient(:right), Dirichlet(:bottom, 0.0), Symmetry(:top)])
    (; U, p, k, omega, nut)
end

"""
Incompressible channel on `tb`; `variant=true` selects second-order convection with one limiter
per field.
"""
function incompressible(tb; iterations, turbulence=RANS{Laminar}(), transient=false, dt=2e-4,
        time_scheme=transient ? Euler : SteadyState, mesh=channel_mesh(), dmesh=backend_mesh(tb, mesh), variant=false,
        laplacian=Linear, wallfn=false, relax=nothing, p_preconditioner=Jacobi(), models=(), kw...)
    model = Physics(time=transient ? Transient() : Steady(), fluid=Fluid{Incompressible}(nu=1e-5),
        turbulence=turbulence, energy=Energy{Isothermal}(), domain=dmesh, models=models)
    rans = turbulence isa RANS && !(turbulence isa RANS{Laminar})
    ts = time_scheme
    rU, rp, rt = something(relax, transient ? (1.0, 1.0, 1.0) : (0.7, 0.3, 0.6))
    div(n) = !variant ? Upwind : n === :U ? (transient ? LUSTLU() : LinearUpwind()) : LinearUpwind()
    lim = (U=MFaceBased(), p=CellBased(), k=Venkatakrishnan(5.0), omega=FaceBased())
    sch(n; d=true) = variant ? Schemes(time=ts, divergence=d ? div(n) : Linear, laplacian=laplacian, limiter=get(lim, n, nothing)) :
        Schemes(time=ts, divergence=d ? Upwind : Linear, laplacian=laplacian)
    solvers = (U=tight(Bicgstab(), rU), p=tight(Cg(), rp; preconditioner=p_preconditioner))
    schemes = (U=sch(:U), p=sch(:p; d=false))
    if rans
        solvers = (; solvers..., k=tight(Bicgstab(), rt), omega=tight(Bicgstab(), rt))
        schemes = (; schemes..., k=sch(:k), omega=sch(:omega))
        turbulence isa Union{RANS{KOmegaSST},RANS{KOmegaLKE}} && (solvers = (; solvers..., y=tight(Cg(), 1.0));
            schemes = (; schemes..., y=Schemes()))
        turbulence isa RANS{KOmegaLKE} && (solvers = (; solvers..., kl=tight(Bicgstab(), rt)); schemes = (; schemes..., kl=sch(:k)))
    end
    runtime = Runtime(iterations=iterations, time_step=transient ? dt : 1, write_interval=-1)
    config = Configuration(solvers=solvers, schemes=schemes, runtime=runtime, hardware=backend_hardware(tb),
        boundaries=assign(region=dmesh, channel_bcs(turbulence; wallfn)))
    initialise!(model.momentum.U, [U_IN, 0.0, 0.0])
    initialise!(model.momentum.p, 0.0)
    if rans
        initialise!(model.turbulence.k, K_IN)
        initialise!(model.turbulence.omega, W_IN)
        initialise!(model.turbulence.nut, K_IN/W_IN)
        turbulence isa RANS{KOmegaLKE} && initialise!(model.turbulence.kl, 0.01K_IN)
    end
    model, config, (; kw...)
end

# LES of a 3D channel: walls bottom and top, symmetry back and front
function les(tb; iterations, turbulence=LES{Smagorinsky}(), variant=false, kw...)
    dmesh = backend_mesh(tb, test_mesh_3d(6, 4, 4; lengths=(0.06, 0.02, 0.02), jitter=0.1))
    model = Physics(time=Transient(), fluid=Fluid{Incompressible}(nu=1e-5), turbulence=turbulence,
        energy=Energy{Isothermal}(), domain=dmesh)
    w, s = (:bottom, :top), (Symmetry(:back), Symmetry(:front))
    bcs = (U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Zerogradient(:right), Wall.(w, Ref([0.0, 0.0, 0.0]))..., s...],
        p=[Zerogradient(:left), Dirichlet(:right, 0.0), Wall.(w)..., s...],
        nut=[Extrapolated(:left), Extrapolated(:right), Dirichlet.(w, 0.0)..., s...])
    keq = turbulence isa LES{KEquation}
    keq && (bcs = (; bcs..., k=[Dirichlet(:left, 2e-5), Zerogradient(:right), Dirichlet.(w, 0.0)..., s...]))
    sch = Schemes(time=Euler, divergence=Upwind)
    ksch = variant ? Schemes(time=Euler, divergence=LinearUpwind(), limiter=Venkatakrishnan(5.0)) : sch
    config = Configuration(solvers=(U=tight(Bicgstab(), 1.0), p=tight(Cg(), 1.0), k=tight(Bicgstab(), 1.0)),
        schemes=(U=sch, p=sch, k=ksch), runtime=Runtime(iterations=iterations, time_step=1e-4, write_interval=-1),
        hardware=backend_hardware(tb), boundaries=assign(region=dmesh, bcs))
    initialise!(model.momentum.U, [U_IN, 0.0, 0.0])
    initialise!(model.momentum.p, 0.0)
    initialise!(model.turbulence.nut, 0.0)
    keq && initialise!(model.turbulence.k, 2e-5)
    model, config, (; inner_loops=2, ncorrectors=0, kw...)
end

# weakly compressible or compressible channel with a heated wall
function compressible(tb; iterations, fluid=WeaklyCompressible, transient=true, dt=1e-4,
        energy=SensibleEnthalpy, turbulence=RANS{Laminar}(), mesh=channel_mesh(), variant=false, relax=nothing,
        time_scheme=transient ? Euler : SteadyState, kw...)
    cp, Tref, p0, T0 = 1005.0, 288.15, 100000.0, 300.0
    dmesh = backend_mesh(tb, mesh)
    model = Physics(time=transient ? Transient() : Steady(), fluid=Fluid{fluid}(nu=1e-4, cp=cp, gamma=1.4, Pr=0.7),
        turbulence=turbulence, energy=Energy{energy}(Tref=Tref), domain=dmesh)
    bcs = (
        U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Extrapolated(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)],
        p=[Extrapolated(:left), Dirichlet(:right, p0), Wall(:bottom), Symmetry(:top)],
        he=[FixedTemperature(:left, T=T0, Enthalpy(cp=cp, Tref=Tref)), Extrapolated(:right),
            FixedTemperature(:bottom, T=330.0, Enthalpy(cp=cp, Tref=Tref)), Symmetry(:top)])
    ts = time_scheme
    r = something(relax, transient ? 1.0 : 0.7)
    solvers = (U=tight(Bicgstab(), r), p=tight(Cg(), transient ? 1.0 : 0.3), he=tight(Bicgstab(), r))
    d2(lim) = variant ? Schemes(divergence=LinearUpwind(), limiter=lim, time=ts) : Schemes(divergence=Upwind, time=ts)
    schemes = (rho=Schemes(time=ts), U=d2(MFaceBased()), p=Schemes(time=ts, limiter=variant ? CellBased() : NoLimiter()),
        he=d2(CellBased()))
    rans = !(turbulence isa RANS{Laminar})
    if rans
        (; k, omega, nut) = channel_bcs(turbulence)
        bcs = (; bcs..., k, omega, nut)
        solvers = (; solvers..., k=tight(Bicgstab(), r), omega=tight(Bicgstab(), r))
        schemes = (; schemes..., k=Schemes(divergence=Upwind, time=ts), omega=Schemes(divergence=Upwind, time=ts))
    end
    runtime = Runtime(iterations=iterations, write_interval=-1, time_step=transient ? dt : 1)
    config = Configuration(solvers=solvers, schemes=schemes, runtime=runtime, hardware=backend_hardware(tb),
        boundaries=assign(region=dmesh, bcs))
    initialise!(model.momentum.U, [U_IN, 0.0, 0.0])
    initialise!(model.momentum.p, p0)
    initialise!(model.energy.T, T0)
    initialise!(model.fluid.rho, p0/(287.0*T0))
    if rans
        initialise!(model.turbulence.k, K_IN)
        initialise!(model.turbulence.omega, W_IN)
        initialise!(model.turbulence.nut, K_IN/W_IN)
    end
    model, config, (; kw...)
end

# heat conduction in a solid, `T` fixed on left and bottom
function conduction(tb; iterations, transient=false, mesh=channel_mesh(), laplacian=Linear,
        time_scheme=transient ? Euler : SteadyState, kw...)
    dmesh = backend_mesh(tb, mesh)
    model = Physics(time=transient ? Transient() : Steady(), solid=Solid{Uniform}(k=10.0, cp=500.0, rho=8000.0),
        energy=Energy{Conduction}(), domain=dmesh)
    names = boundary_names(mesh)
    T = [n === :left ? Dirichlet(n, 10.0) : n === :bottom ? Dirichlet(n, 20.0) : Zerogradient(n) for n ∈ names]
    runtime = Runtime(iterations=iterations, write_interval=-1, time_step=transient ? 0.1 : 1)
    config = Configuration(solvers=tight(Cg(), 1.0), schemes=Schemes(time=time_scheme, laplacian=laplacian),
        runtime=runtime, hardware=backend_hardware(tb), boundaries=assign(region=dmesh, (; T)))
    initialise!(model.energy.T, 15.0)
    model, config, (; kw...)
end

boundary_names(mesh) = Tuple(b.name for b ∈ mesh.boundaries)

# laminar channel in 3D: inlet left, outlet right, walls bottom and top, symmetry back and front
function channel_3d(tb; iterations, cells=:hex, kw...)
    mesh = test_mesh_3d(6, 3, 3; lengths=(0.06, 0.02, 0.02), skew=0.1, jitter=0.1, cells)
    dmesh = backend_mesh(tb, mesh)
    model = Physics(time=Steady(), fluid=Fluid{Incompressible}(nu=1e-5), turbulence=RANS{Laminar}(),
        energy=Energy{Isothermal}(), domain=dmesh)
    bcs = (U=[Dirichlet(:left, [U_IN, 0.0, 0.0]), Extrapolated(:right), Wall(:bottom, [0.0, 0.0, 0.0]),
            Wall(:top, [0.0, 0.0, 0.0]), Symmetry(:back), Symmetry(:front)],
        p=[Extrapolated(:left), Dirichlet(:right, 0.0), Wall(:bottom), Wall(:top), Symmetry(:back), Symmetry(:front)])
    config = Configuration(solvers=(U=tight(Bicgstab(), 0.7), p=tight(Cg(), 0.3)),
        schemes=(U=Schemes(divergence=LinearUpwind(), limiter=MFaceBased()), p=Schemes(limiter=CellBased())),
        runtime=Runtime(iterations=iterations, time_step=1, write_interval=-1), hardware=backend_hardware(tb),
        boundaries=assign(region=dmesh, bcs))
    initialise!(model.momentum.U, [U_IN, 0.0, 0.0])
    initialise!(model.momentum.p, 0.0)
    model, config, (; kw...)
end

# channel periodic between bottom and top
function periodic_channel(tb; iterations, kw...)
    mesh = channel_mesh()
    dmesh = backend_mesh(tb, mesh; periodic_patches=[(:bottom, :top)])
    model = Physics(time=Steady(), fluid=Fluid{Incompressible}(nu=1e-5), turbulence=RANS{Laminar}(),
        energy=Energy{Isothermal}(), domain=dmesh)
    periodic = construct_periodic(is_distributed(tb) ? dmesh : mesh, tb.hardware.backend, :bottom, :top) # host mesh on a GPU
    bcs = (U=[Dirichlet(:left, [U_IN, 0.1, 0.0]), Extrapolated(:right), periodic...],
        p=[Extrapolated(:left), Dirichlet(:right, 0.0), periodic...])
    config = Configuration(solvers=(U=tight(Bicgstab(), 0.7), p=tight(Cg(), 0.3)),
        schemes=(U=Schemes(divergence=Upwind), p=Schemes()),
        runtime=Runtime(iterations=iterations, time_step=1, write_interval=-1), hardware=backend_hardware(tb),
        boundaries=assign(region=dmesh, bcs))
    initialise!(model.momentum.U, [U_IN, 0.0, 0.0])
    initialise!(model.momentum.p, 0.0)
    model, config, (; kw...)
end

# walled box with a rotating zone in its centre (SIMPLE_MRF)
function mrf(tb; iterations, kw...)
    mesh = test_mesh_2d(8, 8; lengths=(0.2, 0.2), jitter=0.1)
    dmesh = backend_mesh(tb, mesh)
    hardware = backend_hardware(tb)
    frames = RotatingFrames2D(hardware=hardware, mesh=dmesh, polar=true, frames=[RotatingFrame(omega=10,
        x1=[0.1, 0.1, 1.0], x0=[0.1, 0.1, 0.0], radius_inner=0.0, radius_outer=0.06, hardware=hardware, mesh=dmesh)])
    model = Physics(time=Steady(), fluid=Fluid{Incompressible_MRF}(nu=1e-3, refFrames=frames),
        turbulence=RANS{Laminar}(), energy=Energy{Isothermal}(), domain=dmesh)
    bcs = (U=[Wall(n, [0.0, 0.0, 0.0]) for n ∈ (:left, :right, :bottom, :top)], p=[Wall(n) for n ∈ (:left, :right, :bottom, :top)])
    config = Configuration(solvers=(U=tight(Bicgstab(), 0.5), p=tight(Cg(), 0.3)),
        schemes=(U=Schemes(divergence=Upwind), p=Schemes()),
        runtime=Runtime(iterations=iterations, time_step=1, write_interval=-1), hardware=hardware,
        boundaries=assign(region=dmesh, bcs))
    initialise!(model.momentum.U, [0.0, 0.0, 0.0])
    initialise!(model.momentum.p, 0.0)
    model, config, (; pref=0.0, kw...)
end

# supersonic channel, density based; `turbulence` a RANS model with wall functions on the bottom wall
function godunov(tb; iterations, turbulence=RANS{Laminar}(), energy=Energy{SensibleEnthalpy}(Tref=0.0), time_step=1e-6,
        plimiter=NoLimiter(), kw...)
    gamma, cp, T0, p0 = 1.4, 1005.0, 300.0, 101325.0
    Uinf = 1.2*sqrt(gamma*cp*(1 - 1/gamma)*T0)
    dmesh = backend_mesh(tb, channel_mesh())
    model = Physics(time=Transient(), fluid=Fluid{SupersonicFlow}(nu=1e-5, cp=cp, gamma=gamma, Pr=0.7),
        turbulence=turbulence, energy=energy, domain=dmesh)
    bcs = (U=[Dirichlet(:left, [Uinf, 0.0, 0.0]), Zerogradient(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Slip(:top)],
        p=[Dirichlet(:left, p0), zg(:right, :bottom, :top)...], T=[Dirichlet(:left, T0), zg(:right, :bottom, :top)...])
    rans = !(turbulence isa RANS{Laminar})
    k_in, w_in = 1.5*(0.01Uinf)^2, 1000.0
    rans && (bcs = (; bcs..., k=[Dirichlet(:left, k_in), Zerogradient(:right), Dirichlet(:bottom, 0.0), Zerogradient(:top)],
        omega=[Dirichlet(:left, w_in), Zerogradient(:right), OmegaWallFunction(:bottom), Zerogradient(:top)],
        nut=[Extrapolated(:left), Extrapolated(:right), NutWallFunction(:bottom), Zerogradient(:top)]))
    solvers = (rho=(convergence=1e-15,),)
    schemes = (U=Schemes(), p=Schemes(limiter=plimiter), T=Schemes(), flux=HLLC(),
        reconstruction=rans ? nothing : MUSCL{VanLeer}(), time_stepping=rans ? FEuler() : RK2())
    rans && (solvers = (; solvers..., k=tight(Bicgstab(), 1.0), omega=tight(Bicgstab(), 1.0));
        schemes = (; schemes..., k=Schemes(), omega=Schemes()))
    schemes = NamedTuple(k => v for (k, v) ∈ pairs(schemes) if v !== nothing)
    config = Configuration(solvers=solvers, schemes=schemes, hardware=backend_hardware(tb),
        runtime=Runtime(iterations=iterations, write_interval=-1, time_step=time_step), boundaries=assign(region=dmesh, bcs))
    initialise!(model.momentum.U, [Uinf, 0.0, 0.0])
    initialise!(model.momentum.p, p0)
    initialise!(model.energy.T, T0)
    if rans
        initialise!(model.turbulence.k, k_in)
        initialise!(model.turbulence.omega, w_in)
        initialise!(model.turbulence.nut, k_in/w_in)
    end
    model, config, (; kw...)
end

# liquid film on an inclined plate: inlet left, outlet right
function film(tb; iterations, periodic=false, energy=Energy{Isothermal}(), kw...)
    mesh = test_mesh_2d(12, 4; lengths=(0.05, 0.004), jitter=0.1)
    dmesh = backend_mesh(tb, mesh)
    nu, rho, g, ϕ = 0.001003/998.2, 998.2, 9.81, 30
    hN = (3*nu*(25.53e-5/0.51)/(g*sind(ϕ)))^(1/3)
    UN = 25.53e-5/0.51/hN
    model = Physics(momentum=Momentum{EFM}(; σ=0.07, β=1, θm=75, gravity=(g*sind(ϕ), 0.0, -g*cosd(ϕ))),
        time=Transient(), fluid=Fluid{Incompressible}(; nu=nu, rho=rho), turbulence=RANS{Laminar}(),
        energy=energy, domain=dmesh)
    sides = periodic ? construct_periodic(mesh, tb.hardware.backend, :bottom, :top) : (Extrapolated(:bottom), Extrapolated(:top))
    bcs = (U=[Dirichlet(:left, [UN/1.5, 0.0, 0.0]), Extrapolated(:right), sides...],
        h=[Dirichlet(:left, 1.5hN), Extrapolated(:right), sides...])
    config = Configuration(solvers=(U=tight(Bicgstab(), 1.0), h=tight(Bicgstab(), 1.0)),
        schemes=(U=Schemes(time=Euler, divergence=Upwind), h=Schemes(time=Euler, divergence=LUST)),
        runtime=Runtime(iterations=iterations, time_step=1e-4, write_interval=-1), hardware=backend_hardware(tb),
        boundaries=assign(region=dmesh, bcs))
    initialise!(model.momentum.U, [UN, 0.0, 0.0])
    initialise!(model.momentum.h, hN)
    model, config, (; inner_loops=2, kw...)
end

# water column collapsing in a closed box open at the top; `model` VOF or Mixture
# `periodic`: left and right periodic; `variant`: second-order momentum convection
function multiphase(tb; iterations, mixture=false, periodic=false, variant=false, gravity=[0.0, -9.81, 0.0], sigma=0.072,
        laplacian=Corrected(),
        mesh=test_mesh_2d(8, 8; lengths=(0.1, 0.1), jitter=0.1), alpha=(x, y, z) -> x < 0.05 && y < 0.06 ? 1.0 : 0.0, kw...)
    dmesh = backend_mesh(tb, mesh)
    phases = mixture ? (Phase(rho=1000.0, mu=1.0e-3), Phase(rho=2500.0, mu=1.8e-5)) :
        (Phase(rho=1000.0, mu=1.0e-3), Phase(rho=1.2, mu=1.8e-5))
    model = Physics(time=Transient(), fluid=Fluid{Multiphase}(model=mixture ? Mixture(diameter=2.0e-4) :
        VOF(; sigma, cAlpha=1.0), phases=phases, gravity=Gravity(gravity)),
        turbulence=RANS{Laminar}(), energy=Energy{Isothermal}(), domain=dmesh)
    w = [0.0, 0.0, 0.0]
    lr = periodic ? construct_periodic(mesh, tb.hardware.backend, :left, :right) : nothing
    bcs = (U=[(periodic ? lr : (Wall(:left, w), Wall(:right, w)))..., Wall(:bottom, w), Zerogradient(:top)],
        p_rgh=[(periodic ? lr : zg(:left, :right))..., Zerogradient(:bottom), Dirichlet(:top, 0.0)],
        alpha=[(periodic ? lr : zg(:left, :right))..., zg(:bottom, :top)...])
    Usch = variant ? Schemes(time=Euler, divergence=LinearUpwind(), limiter=MFaceBased(), laplacian=laplacian) :
        Schemes(time=Euler, divergence=Upwind, laplacian=laplacian)
    schemes = (U=Usch, p=Schemes(time=Euler, laplacian=laplacian), p_rgh=Schemes(time=Euler, laplacian=laplacian),
        alpha=Schemes(time=Euler, divergence=Upwind))
    config = Configuration(solvers=(U=tight(Bicgstab(), 1.0), p_rgh=tight(Cg(), 1.0), alpha=tight(Bicgstab(), 1.0)),
        schemes=schemes, runtime=Runtime(iterations=iterations, time_step=1e-4, write_interval=-1),
        hardware=backend_hardware(tb), boundaries=assign(region=dmesh, bcs))
    initialise!(model.momentum.p, 0.0)
    initialise!(model.momentum.U, w)
    initialise!(model.fluid.alpha, alpha)
    model, config, (; kw...)
end

# NEW SECTION: the fingerprint cells

# name => (case, iterations, keywords, distributed); a cell without a distributed path must refuse a
# distributed mesh with an error
cell(case, n, kw=(;); distributed=true) = (; case, n, kw, distributed)
const CELLS = [
    "heat_steady" => cell(conduction, 6),
    "heat_transient_tri" => cell(conduction, 6, (transient=true, mesh=channel_mesh(cells=:tri))),
    "heat_tet_orthogonal" => cell(conduction, 4, (mesh=test_mesh_3d(4, 3, 3; jitter=0.15, cells=:tet), laplacian=Orthogonal)),
    "heat_corrected" => cell(conduction, 4, (laplacian=Corrected,)),
    "simple_laminar" => cell(incompressible, 8),
    "simple_laminar_tri" => cell(incompressible, 8, (mesh=channel_mesh(cells=:tri),)),
    "simple_orthogonal" => cell(incompressible, 8, (laplacian=Orthogonal,)),
    "simple_corrected" => cell(incompressible, 8, (laplacian=Corrected,)),
    "simple_komega_variant" => cell(incompressible, 8, (turbulence=RANS{KOmega}(), variant=true)),
    "simple_komega_ts0" => cell(incompressible, 8, (turbulence=RANS{KOmega}(), transpose_stress=false)),
    "simplec_sst_wallfn" => cell(incompressible, 8, (turbulence=RANS{KOmegaSST}(walls=(:bottom,)), wallfn=true, consistent=true)),
    "simple_lke_variant" => cell(incompressible, 8, (turbulence=RANS{KOmegaLKE}(Tu=0.01, walls=(:bottom,)), variant=true)),
    "simple_periodic" => cell(periodic_channel, 8),
    "simple_hex" => cell(channel_3d, 6),
    "simple_tet" => cell(channel_3d, 6, (cells=:tet,)),
    "piso_laminar_variant" => cell(incompressible, 6, (transient=true, variant=true)),
    "piso_komega" => cell(incompressible, 6, (turbulence=RANS{KOmega}(), transient=true)),
    "piso_outer2_relax" => cell(incompressible, 6, (transient=true, outer_loops=2, relax=(0.7, 0.9, 0.8))),
    "piso_cn" => cell(incompressible, 6, (transient=true, time_scheme=CrankNicolson)),
    "les_smagorinsky_nc0" => cell(les, 4; distributed=false),
    "les_wale" => cell(les, 4, (turbulence=LES{WALE}(),)),
    "les_kequation_variant" => cell(les, 4, (turbulence=LES{KEquation}(), variant=true); distributed=false),
    "csimple_he_variant" => cell(compressible, 8, (fluid=Compressible, transient=false, variant=true); distributed=false),
    "csimple_internal_nc0_pref" => cell(compressible, 8, (fluid=Compressible, transient=false, energy=InternalEnergy,
        ncorrectors=0, pref=100000.0); distributed=false),
    "csimplec_komega" => cell(compressible, 8, (transient=false, turbulence=RANS{KOmega}(), consistent=true); distributed=false),
    "cpiso_he" => cell(compressible, 6; distributed=false),
    "cpiso_outer2_relax" => cell(compressible, 6, (outer_loops=2, ncorrectors=1, relax=0.8); distributed=false),
    "cpiso_nc0_pref" => cell(compressible, 6, (pref=100000.0,); distributed=false),
    "mrf" => cell(mrf, 8; distributed=false),
    "godunov_laminar" => cell(godunov, 10),
    "godunov_sst" => cell(godunov, 10, (turbulence=RANS{KOmegaSST}(walls=(:bottom,)),)),
    "film" => cell(film, 6; distributed=false),
    "film_periodic" => cell(film, 6, (periodic=true,); distributed=false),
    "vof" => cell(multiphase, 6; distributed=false),
    "vof_periodic_variant" => cell(multiphase, 6, (periodic=true, variant=true); distributed=false),
    "mixture" => cell(multiphase, 6, (mixture=true,); distributed=false),
]

# run-time post-processing of the fingerprint cells
function pp_2d(tb, model)
    (; U, p) = model.momentum
    host = tb.name === :cuda ? channel_mesh() : model.domain
    [FieldAverage(U; name="U_mean"), FieldRMS(p; name="p_rms", start=2e-4), ReynoldsStress(U), Qcriterion(U),
        Probe(U, host; location=[0.03, 0.01, 0.0], name="probe_U")]
end
pp_3d(tb, model) = [FieldAverage(model.momentum.U; name="U_mean"), FieldRMS(model.momentum.p; name="p_rms", start=2)]
