# Tests for the FixedHeatFluxFunction boundary condition.
#
# This is `FixedHeatFlux` with the flux supplied by `f(coords, time, index)`. The
# discretisation is identical, so the tests here target the three things that are
# NOT shared and that a constant-flux BC cannot check:
#
#   1. a constant function must reproduce `FixedHeatFlux` bit-for-bit;
#   2. `time` must actually ADVANCE inside the boundary kernel - a BC frozen at
#      t = 0 is the obvious failure mode, and a flux ramp starting from zero
#      makes it unmissable (frozen => zero energy delivered, ever);
#   3. `coords` must be the FACE centre and `index` must run 1..N over the patch.
#
# As in the constant case, gravity is off so there is no flow and a sealed box
# heated on one wall must gain energy at exactly the applied rate.

using XCALibre
using Test

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh = UNV2D_mesh(joinpath(grids_dir, "quad40.unv"), scale=0.001)

backend = CPU(); workgroup = AutoTune()
hardware = Hardware(backend=backend, workgroup=workgroup)
mesh_dev = adapt(backend, mesh)

noSlip = [0.0, 0.0, 0.0]
LIQUID = (rho=70.8, mu=13.2e-6, k=0.100, cp=9660.0)
T0 = 20.43
NO_GRAVITY = Gravity([0.0, 0.0, 0.0])

function patch_faces(m, name::Symbol)
    b = only(bb for bb in m.boundaries if bb.name === name)
    collect(b.IDs_range)
end
patch_area(m, name::Symbol) = sum(m.faces[f].area for f in patch_faces(m, name))

function total_energy(model)
    cells = model.domain.cells
    rho_cp = model.energy.rho_cp.values
    T = model.energy.T.values
    sum(rho_cp[i]*T[i]*cells[i].volume for i in eachindex(cells))
end

function build(; heated_bc, iterations, dt)
    model = Physics(
        time = Transient(),
        fluid = Fluid{Multiphase}(
            model = VOF(cAlpha=1.0, sigma=0.0),
            phases = (Phase(; LIQUID...), Phase(; LIQUID...)),
            gravity = NO_GRAVITY
        ),
        turbulence = RANS{Laminar}(),
        energy = Energy{TwoPhaseTemperature}(Tref=T0),
        domain = mesh_dev
    )

    BCs = assign(
        region = mesh_dev,
        (
            U = [Wall(:inlet, noSlip), Wall(:outlet, noSlip),
                 Wall(:bottom, noSlip), Wall(:top, noSlip)],
            p_rgh = [Zerogradient(:inlet), Zerogradient(:outlet),
                     Zerogradient(:bottom), Dirichlet(:top, 0.0)],
            alpha = [Zerogradient(:inlet), Zerogradient(:outlet),
                     Zerogradient(:bottom), Zerogradient(:top)],
            T = [Zerogradient(:inlet), Zerogradient(:outlet),
                 heated_bc, Zerogradient(:top)],
        )
    )

    schemes = (
        U     = Schemes(time=Euler, divergence=Upwind, laplacian=Linear),
        p     = Schemes(time=Euler, gradient=Gauss,    laplacian=Linear),
        p_rgh = Schemes(time=Euler, gradient=Gauss,    laplacian=Linear),
        alpha = Schemes(time=Euler, divergence=Upwind, laplacian=Linear),
        T     = Schemes(time=Euler, divergence=Upwind, laplacian=Linear),
    )
    solvers = (
        U = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(),
                        convergence=1e-9, relax=1.0, rtol=0.0, atol=1e-12),
        p_rgh = SolverSetup(solver=Cg(), preconditioner=Jacobi(),
                            convergence=1e-9, relax=1.0, rtol=0.0, atol=1e-12),
        alpha = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(),
                            convergence=1e-9, relax=1.0, rtol=0.0, atol=1e-12),
        T = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(),
                        convergence=1e-12, relax=1.0, rtol=0.0, atol=1e-14),
    )

    runtime = Runtime(iterations=iterations, time_step=dt, write_interval=-1)
    config = Configuration(solvers=solvers, schemes=schemes,
                           runtime=runtime, hardware=hardware, boundaries=BCs)

    initialise!(model.momentum.U, noSlip)
    initialise!(model.fluid.p_rgh, 0.0)
    initialise!(model.fluid.alpha, 1.0)
    initialise!(model.energy.T, T0)
    return model, config
end

"""Energy delivered over `n` steps, measured from the end of the first step."""
function delivered(bc, n, dt)
    model, cfgN = build(heated_bc=bc, iterations=n, dt=dt)
    _, cfg1 = build(heated_bc=bc, iterations=1, dt=dt)
    run!(model, cfg1)
    E0 = total_energy(model)
    run!(model, cfgN)
    return total_energy(model) - E0, model
end

A_WALL = patch_area(mesh_dev, :bottom)
FACES  = patch_faces(mesh_dev, :bottom)
DT = 0.01
NSTEPS = 100

@testset "FixedHeatFluxFunction: construction" begin
    f = (xyz, t, i) -> 3.5
    bc = FixedHeatFluxFunction(:tankWall, f)
    @test bc.ID === :tankWall
    @test bc.value === f
    @test bc isa XCALibre.Discretise.AbstractNeumann
    @test bc.value(nothing, 0.0, 1) == 3.5
end

@testset "FixedHeatFluxFunction: constant function reproduces FixedHeatFlux" begin
    # The strongest equivalence available: same discretisation, same answer, to
    # the last bit. Anything that differs here is a defect in the new kernel.
    q = 1000.0
    _, m_fun = delivered(FixedHeatFluxFunction(:bottom, (xyz, t, i) -> q), NSTEPS, DT)
    _, m_con = delivered(FixedHeatFlux(:bottom, q), NSTEPS, DT)
    @test m_fun.energy.T.values == m_con.energy.T.values
end

@testset "FixedHeatFluxFunction: q = 0 reduces to Zerogradient" begin
    _, m_q = delivered(FixedHeatFluxFunction(:bottom, (xyz, t, i) -> 0.0), NSTEPS, DT)
    _, m_z = delivered(Zerogradient(:bottom), NSTEPS, DT)
    @test m_q.energy.T.values == m_z.energy.T.values
    @test maximum(abs, m_q.energy.T.values .- T0) < 1e-9
end

@testset "FixedHeatFluxFunction: time advances inside the kernel" begin
    # A ramp THROUGH ZERO at t = 0. If the kernel ever saw a frozen t = 0 the
    # delivered energy would be identically zero, so this separates "time works"
    # from "time is stuck" by the whole signal, not by a tolerance.
    a = 1.0e5                                   # [W/m^2/s]
    E, _ = delivered(FixedHeatFluxFunction(:bottom, (xyz, t, i) -> a*t), NSTEPS, DT)

    # The solver advances `time` before solving energy, so step n is evaluated at
    # t = n*dt and the delivered energy is the discrete sum, not the integral:
    #     A*dt * sum_{n=1}^{N} a*n*dt = a*A*dt^2*N*(N+1)/2
    expected = a*A_WALL*DT^2*NSTEPS*(NSTEPS + 1)/2
    @info "FixedHeatFluxFunction ramp" expected measured=E ratio=E/expected
    @test E > 0
    @test isapprox(E, expected; rtol=1e-6)

    # and it must NOT match the frozen-time answer (which is exactly zero)
    @test !isapprox(E, 0.0; atol=1e-9)
end

@testset "FixedHeatFluxFunction: coords is the face centre, index runs 1..N" begin
    # A flux that varies over the patch. Expected power is summed face by face
    # from the mesh, so this fails if `coords` is anything but the face centre.
    qf = (xyz, t, i) -> 1000.0*(1.0 + 0.5*sin(1.0e3*xyz[1]))
    E, _ = delivered(FixedHeatFluxFunction(:bottom, qf), NSTEPS, DT)
    expected = NSTEPS*DT*sum(qf(mesh_dev.faces[f].centre, 0.0, 1)*mesh_dev.faces[f].area
                             for f in FACES)
    @test isapprox(E, expected; rtol=1e-6)

    # `index` must cover 1..N exactly once: a flux proportional to the index
    # integrates to sum(i)*q0*area only if that holds (uniform face areas on this
    # structured patch, so the area factors out).
    seen = Int[]
    qi = (xyz, t, i) -> (push!(seen, i); 0.0)
    delivered(FixedHeatFluxFunction(:bottom, qi), 1, DT)
    @test !isempty(seen)
    @test sort(unique(seen)) == collect(1:length(FACES))
end
