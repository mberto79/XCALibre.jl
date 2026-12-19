# Algorithms: face-flux reconstruction (boundary faces, 2D and 3D) and potential flow (continuity, exact solution, pref
# on the same global cell) on every backend; periodic face-flux conservation off MPI; Δt-independent steady state
# (coarse run off the CPU equal to serial), non-orthogonal flux balance and graded-mesh stability on the CPU.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
import Accessors

tight12(solver) = SolverSetup(solver=solver, preconditioner=Jacobi(), convergence=1e-12, relax=1.0, rtol=1e-12, atol=1e-15)
patch(mesh, name) = mesh.boundaries[findfirst(b -> b.name === name, mesh.boundaries)].IDs_range
host_faces(f) = [SVector(c...) for c ∈ zip(Array(f.x.values), Array(f.y.values), Array(f.z.values))]

# largest net cell outflow of a face mass flux relative to the largest face flux; host mesh, face normals out of owner
function imbalance(mesh, mdot)
    mdot = Array(mdot)
    net = zeros(length(mesh.cell_volume))
    for (fID, (c1, c2)) ∈ enumerate(mesh.face_ownerCells)
        net[c1] += mdot[fID]
        c1 == c2 || (net[c2] -= mdot[fID])
    end
    maximum(abs, net)/maximum(abs, mdot)
end

# NEW SECTION: reconstruction of a uniform velocity from its face flux
# a one-cell-thick 3D mesh has no internal face along z: m33 is zero without the boundary faces; 2D takes its own branch
@testset "reconstruction from the face flux, boundary faces included: $name" for (name, mesh, E) ∈ (
        ("2D", test_mesh_2d(6, 4; jitter=0.15), SVector(2.0, -1.0, 0.0)),
        ("3D one cell thick", test_mesh_3d(6, 4, 1; jitter=0.15), SVector(2.0, -1.0, 0.5)))
    m = backend_mesh(TB, mesh)
    Uf, phif, U = FaceVectorField(m), FaceScalarField(m), VectorField(m)
    initialise!(Uf, E)
    flux!(m, phif, Uf)
    moments = KernelAbstractions.allocate(TB.hardware.backend, Float64, length(m.cell_volume), 9)
    XCALibre.Solvers.reconstruct!(m, U, phif, moments)
    @test maxdiff(host_cells(TB, m, U), Iterators.repeated(E)) < 1e-12
end

# NEW SECTION: potential flow
# jittered 3D channel, inflow and outflow fixed at [1, 0, 0], periodic bottom-top, slip back-front: U ≡ [1, 0, 0] is exact;
# the potential is fixed nowhere, so pref pins a reference cell, the same global cell on every rank
const PF = test_mesh_3d(6, 4, 3; jitter=0.15)
const PF_U = [1.0, 0.0, 0.0]

function pflow(tb; U0=PF_U, kw...)
    m = backend_mesh(tb, PF; periodic_patches=[(:bottom, :top)])
    per = construct_periodic(is_distributed(tb) ? m : PF, tb.hardware.backend, :bottom, :top)
    model = Physics(time=Steady(), fluid=Fluid{Incompressible}(nu=1e-3), turbulence=RANS{Laminar}(),
        energy=Energy{Isothermal}(), domain=m)
    sides = (Slip(:back), Slip(:front))
    bcs = (U=[Dirichlet(:left, PF_U), Dirichlet(:right, PF_U), per..., sides...],
        p=[Zerogradient(:left), Zerogradient(:right), per..., sides...])
    p = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-8, relax=1.0, rtol=1e-10, atol=1e-14)
    config = Configuration(solvers=(U=p, p=p), schemes=(U=Schemes(), p=Schemes(gradient=Gauss)), hardware=backend_hardware(tb),
        boundaries=assign(region=m, bcs), runtime=Runtime(iterations=1, time_step=1, write_interval=-1))
    initialise!(model.momentum.U, U0)
    r = potential_flow!(model, config; ncorrectors=10, pref=0.0, kw...)
    m, model, r, host_cells(tb, m, model.momentum.U)
end

# U and the potential, which depends on the pinned cell
pflow_state(tb) = ((m, _, r, U) = pflow(tb); [SVector(u..., ϕ) for (u, ϕ) ∈ zip(U, gather_cells(tb, m, r.potential))])

# the 0.8 form of a case builds the same simulation as the 0.7 form
@testset "Simulation(physics, Configuration(...); runtime) is the 0.7 case, bitwise" begin
    hw = backend_hardware(TB)
    for (transient, turbulence, rans) ∈ ((false, KOmega(), RANS{KOmega}()), (true, nothing, RANS{Laminar}()))
        model, config, _ = incompressible(TB; iterations=3, transient, turbulence=rans)
        old = cd(() -> run!(Simulation(model, config; output=nothing)), mktempdir())
        bcs = channel_bcs(rans)
        initial = (U = x -> SVector(U_IN, 0.0, 0.0), p = 0.0,
            (turbulence === nothing ? (;) : (k = K_IN, omega = W_IN, nut = K_IN/W_IN))...)
        physics = Physics(time=transient ? Transient() : Steady(), flow=Incompressible(), material=Newtonian(nu=1e-5),
            turbulence=turbulence, domain=model.domain)
        schemes = map(s -> Schemes(SteadyState(), s.divergence, s.laplacian, s.gradient, s.limiter), config.schemes)
        new = Configuration(; schemes, config.solvers, boundaries=bcs, initial)
        sim = Simulation(physics, new; runtime=Runtime(iterations=3, dt=transient ? 2e-4 : nothing), output=nothing,
            backend=hw.backend, workgroup=hw.workgroup)
        cd(() -> run!(sim), mktempdir())
        @test all(n -> host_cells(TB, model.domain, sim[n]) == host_cells(TB, model.domain, old[n]), keys(bcs))
        @test sim.log.series[:p].initial_residual == old.log.series[:p].initial_residual
    end
end

@testset "potential flow from rest: continuity, boundary values, pref" begin
    U = [SVector(s[1], s[2], s[3]) for s ∈ on_backend(pflow_state; rtol=1e-8)]
    m, model, r, _ = pflow(TB; U0=[-3.0, 2.0, 5.0])
    @test r.residual < 1e-5 # before the last corrector's solve
    @test maxdiff(host_cells(TB, m, model.momentum.U), U) < 1e-8 # from rest: the initial field does not matter
    # reconstruct! zeroes a cell it finds rank deficient, which the face values and flux cannot show
    @test all(u -> u[1] != 0, U)
    @test sum(u -> u[1], U)/length(U) ≈ 1 atol=1e-2
    if !is_distributed(TB)
        @test imbalance(PF, r.flux.values) < 1e-9
        Uf = host_faces(model.momentum.Uf)
        @test all(≈(SVector(PF_U...)), Uf[patch(PF, :left)])
        @test all(f -> abs(Uf[f]⋅PF.face_normal[f]) < 1e-12, [patch(PF, :back); patch(PF, :front)])
    end
end

@testset "potential flow preserves the exact solution" begin
    m, model, r, U = pflow(TB; from_rest=false)
    @test r.residual < 1e-8
    @test maxdiff(U, Iterators.repeated(SVector(PF_U...))) < 1e-10
end

# NEW SECTION: periodic face flux (no distributed path: every cell of the strip is in a periodic pair)
# two cells across: each cell's periodic partner is also its interior neighbour, so the matrix entry of the pair holds
# both faces; the periodic face correction must use its own face coefficient (the matrix entry missed continuity by 13%)
if !is_distributed(TB)
    @testset "periodic face flux, two cells across" begin
        mesh = test_mesh_2d(2, 16)
        m = backend_mesh(TB, mesh)
        per = construct_periodic(mesh, TB.hardware.backend, :left, :right)
        model = Physics(time=Transient(), fluid=Fluid{Incompressible}(nu=0.05), turbulence=RANS{Laminar}(),
            energy=Energy{Isothermal}(), domain=m)
        w = [0.0, 0.0, 0.0]
        config = Configuration(solvers=(U=tight12(Bicgstab()), p=tight12(Cg())), schemes=(U=Schemes(time=Euler), p=Schemes()),
            hardware=backend_hardware(TB), runtime=Runtime(iterations=1, write_interval=-1, time_step=0.01),
            boundaries=assign(region=m, (U=[per..., Wall(:bottom, w), Wall(:top, w)], p=[per..., Wall(:bottom), Wall(:top)])))
        initialise!(model.momentum.p, 0.0)
        initialise!(model.momentum.U, (x, y, z) -> SVector(0.0, x < 0.5 ? 0.1 : -0.1, 0.0)) # needs ∂p/∂x
        sim = Simulation(model, config; pref=0.0)
        run!(sim)
        @test maximum(abs, Array(model.momentum.p.values)) > 1 # the case does exercise the pressure
        @test imbalance(mesh, sim.algorithm.mdotf.values) < 1e-10
    end
end

# multiphase and film properties are maths: cpu only (the vof, mixture and film fingerprints show the device matches)
if TB.name === :cpu
    # the pressure equation's face coefficient of a periodic pair is one value, as its face flux is
    @testset "face rD shared on periodic pairs: $name" for (name, case) ∈ (("VOF", multiphase), ("film", film))
        model, config, kw = case(TB; iterations=1, periodic=true)
        rDf = Array(cd(() -> run!(Simulation(model, config; kw...)), mktempdir()).algorithm.rDf.values)
        bc = first(b for b ∈ config.boundaries.U if b isa PeriodicParent)
        @test rDf[collect(patch_faces(bc))] == rDf[Array(bc.value.face_map)]
    end

    # p_rgh's correction acts on the joint face jump of p_rgh, gh ρ and σκ α, zero in hydrostatic balance
    @testset "flat interface at rest on a sheared mesh with ncorrectors" begin
        mesh = test_mesh_2d(8, 8; lengths=(0.1, 0.1), skew=0.5)
        model, config, kw = multiphase(TB; iterations=5, mesh, sigma=0.0, alpha=(x, y, z) -> y < 0.05 ? 1.0 : 0.0)
        initialise!(model.fluid.p_rgh, (x, y, z) -> y < 0.05 ? 9.81*0.05*(1000 - 1.2) : 0.0)
        cd(() -> run!(Simulation(model, config; ncorrectors=2)), mktempdir())
        @test maximum(norm, host_cells(TB, model.domain, model.momentum.U)) < 1e-12
    end

    # both faces of a periodic pair take the parent's g·h, exact for g ⊥ shift
    @testset "multiphase refuses gravity along a periodic shift" begin
        model, config, kw = multiphase(TB; iterations=1, periodic=true, gravity=[1.0, -9.81, 0.0])
        @test_throws ArgumentError Simulation(model, config; kw...)
    end

    # the low-order alpha flux of a periodic pair is upwind: water leaving through the seam into air stays ≤ 1
    @testset "VOF alpha bounded across a periodic seam" begin
        model, config, kw = multiphase(TB; iterations=5, periodic=true)
        cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
        @test all(a -> -1e-12 ≤ a ≤ 1 + 1e-12, Array(model.fluid.alpha.values))
    end

    # the MULES predictor α* takes the low-order flux of every face: water at the open top crosses it (α* missed the boundary
    # faces: off by 8.5e-7 under the top at step 5)
    @testset "MULES predictor takes the boundary low-order flux" begin
        mesh = test_mesh_2d(8, 8; lengths=(0.1, 0.1), jitter=0.1)
        model, config, kw = multiphase(TB; iterations=2, mesh, alpha=(x, y, z) -> y > 0.08 ? 1.0 : 0.0)
        (; alpha0, alpha_star, phiLf) = cd(() -> run!(Simulation(model, config; kw...)), mktempdir()).algorithm.mules
        phiL, out = Array(phiLf.values), zeros(length(mesh.cells))
        for (f, (c1, c2)) ∈ enumerate(mesh.faces.ownerCells)
            out[c1] += phiL[f]
            c1 == c2 || (out[c2] -= phiL[f])
        end
        predictor = Array(alpha0.values) .- 1e-4 .* out ./ [c.volume for c ∈ mesh.cells]
        @test maxdiff(Array(alpha_star.values), predictor) < 1e-14
    end

    # every pass of a step starts MULES from the step's old(alpha) and U from old(U): passes do not compound (one pass: fingerprints)
    @testset "multiphase outer passes start MULES from old(alpha) ($name)" for (name, mixture) ∈ (("VOF", false), ("mixture", true))
        model, config, kw = multiphase(TB; iterations=2, mixture)
        sim = Simulation(model, config; kw..., outer_loops=2)
        alpha = model.fluid.alpha
        cd(mktempdir()) do
            start_run!(sim)
            step!(sim)
            a1 = copy(alpha.values)
            step!(sim)
            finish!(sim)
            (; alpha0, div_alpha, div_mdotf) = sim.algorithm.mules
            @test alpha0.values == a1 && alpha.values != a1
            @test maxdiff(Array(alpha.values), Array(@. a1 - 1e-4*(div_alpha.values - a1*div_mdotf.values))) < 1e-15
            @test all(a -> -1e-12 ≤ a ≤ 1 + 1e-12, Array(alpha.values))
        end
        # U's Time term reads old(U): one step of two passes stays near one step, not two (VOF 0.22, mixture 4e-6)
        U(n, passes) = (c = multiphase(TB; iterations=n, mixture);
            cd(() -> run!(Simulation(c[1], c[2]; c[3]..., outer_loops=passes)), mktempdir());
            host_cells(TB, c[1].domain, c[1].momentum.U))
        U1 = U(1, 1)
        @test maxdiff(U(1, 2), U1) < 0.5*maxdiff(U(2, 1), U1)
    end

    # the drift flux takes α upwind by its own sign, not the mass flux's (as OpenFOAM's driftFlux)
    @testset "mixture drift flux upwinds alpha by the drift flux" begin
        mesh = test_mesh_2d(4, 4; lengths=(0.1, 0.1))
        model, config, kw = multiphase(TB; iterations=1, mesh, mixture=true)
        (; mixture) = Simulation(model, config; kw...).algorithm
        αh = [0.1 + 0.8i/length(mesh.cells) for i ∈ eachindex(mesh.cells)]
        copyto!(model.fluid.alpha.values, αh)
        mdotf, zf, phiAf = (FaceScalarField(model.domain) for _ ∈ 1:3)
        fill!(mixture.Urdotf.values, 1.0)
        fill!(mdotf.values, -1.0)
        XCALibre.Solvers.antidiffusive_alpha_flux!(model.domain, XCALibre.params(model.flow), phiAf, zf, mdotf, zf, zf, model.fluid.alpha,
            mixture, config.boundaries.alpha, 0.0)
        inner = [c1 != c2 for (c1, c2) ∈ mesh.faces.ownerCells]
        αo = [αh[c1] for (c1, _) ∈ mesh.faces.ownerCells[inner]]
        @test Array(phiAf.values)[inner] ≈ -αo .* (1 .- αo)
    end

    # gravity, surface tension, alpha transport and mixture drift act across a periodic pair as across an interior
    # face: on a uniform mesh a water column cut by the seam moves as the same column two cells away
    @testset "$name column across a periodic seam moves as away from it" for (name, mixture) ∈ (("VOF", false), ("mixture", true))
        mesh = test_mesh_2d(8, 8; lengths=(0.1, 0.1))
        function solution(x0)
            model, config, kw = multiphase(TB; iterations=5, periodic=true, mesh, mixture,
                alpha=(x, y, z) -> x0 < x < x0 + 0.05 && y < 0.06 ? 1.0 : 0.0)
            cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
            host_cells(TB, model.domain, model.momentum.U), host_cells(TB, model.domain, model.fluid.alpha)
        end
        key(c) = round.(Int, (mod(c[1], 0.1), c[2])./0.00625)
        cell = Dict(key(c.centre) => i for (i, c) ∈ enumerate(mesh.cells))
        shifted = [cell[key(c.centre - SVector(0.025, 0.0, 0.0))] for c ∈ mesh.cells]
        (Useam, aseam), (Umid, amid) = solution(0.0), solution(0.025)
        @test maxdiff(Umid, Useam[shifted]) < 1e-12*scale(Umid)
        @test maxdiff(amid, aseam[shifted]) < 1e-12
    end
end

# NEW SECTION: shared gradients refreshed by the code that changes their field
@testset "shared gradients" begin
    # SST reads raw ∇k, ∇ω for cross-diffusion and limited copies of them for convection
    @testset "SST convection limits copies of the raw k and ω gradients" begin
        model, config, kw = incompressible(TB; iterations=3, turbulence=RANS{KOmegaSST}(walls=(:bottom,)), variant=true)
        rans = first(cd(() -> run!(Simulation(model, config; kw...)), mktempdir()).algorithm.models)
        gk, gω = only(rans.k_eqn.gradients), only(rans.ω_eqn.gradients) # the model refreshes the raw ones
        @test gk !== rans.∇k && gk.raw === rans.∇k && gω.raw === rans.∇ω
    end

    # momentum.Uf holds the face velocity of the step's final U: the solver refreshes ∇U after the velocity correction
    @testset "Uf of the step's velocity: $name" for (name, case, kw0) ∈ (("PISO", incompressible, (transient=true,)),
            (is_distributed(TB) ? () : (("VOF", multiphase, (;)),))...)
        model, config, kw = case(TB; iterations=2, kw0...)
        cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
        U = model.momentum.U
        fresh = Grad(U; mesh=model.domain, bcs=config.boundaries.U)
        grad!(fresh)
        @test all(c -> Array(getfield(fresh.buffer, c).values) == Array(getfield(model.momentum.Uf, c).values), (:x, :y, :z))
    end
end

# NEW SECTION: steady state independent of Δt (face flux with the weighted old-time correction)
# lid-driven cavity steady by t = 8, Δt 100 times apart (cpiso!: isothermal closed box, Mach 0.003). Euler's weighted
# face correction leaves 2.8e-2 of the lid speed (p 0.18); BDF2 carries both old fluxes (θ_f < 1 where a_P < 0): 2.6e-3
const CAV = test_mesh_2d(16, 16)

function cavity(tb, dt, scheme, alg; tend=8.0)
    m = backend_mesh(tb, CAV)
    cpiso = alg === :cpiso
    model = Physics(time=Transient(), fluid=cpiso ? Fluid{Compressible}(nu=0.05, cp=1005.0, gamma=1.4, Pr=0.7) :
        Fluid{Incompressible}(nu=0.05), turbulence=RANS{Laminar}(),
        energy=cpiso ? Energy{SensibleEnthalpy}(Tref=288.15) : Energy{Isothermal}(), domain=m)
    w = [0.0, 0.0, 0.0]
    walls = (:left, :right, :bottom, :top)
    bcs = (U=[Wall(:left, w), Wall(:right, w), Wall(:bottom, w), Dirichlet(:top, [1.0, 0.0, 0.0])], p=[Wall(n) for n ∈ walls])
    s = Schemes(time=scheme)
    solvers, schemes = (U=tight12(Bicgstab()), p=tight12(cpiso ? Bicgstab() : Cg())), (U=s, p=s)
    if cpiso
        bcs = (; bcs..., he=[FixedTemperature(n, T=300.0, Enthalpy(cp=1005.0, Tref=288.15)) for n ∈ walls])
        solvers, schemes = (; solvers..., he=tight12(Bicgstab())), (; schemes..., rho=s, he=s)
    end
    config = Configuration(; solvers, schemes, hardware=backend_hardware(tb), boundaries=assign(region=m, bcs),
        runtime=Runtime(iterations=round(Int, tend/dt), write_interval=-1, time_step=dt))
    initialise!(model.momentum.U, w)
    initialise!(model.momentum.p, cpiso ? 1e5 : 0.0)
    cpiso && (initialise!(model.energy.T, 300.0); initialise!(model.fluid.rho, 1e5/(287.0*300.0)))
    run!(Simulation(model, config; (cpiso ? (;) : (; pref=0.0))...))
    p = gather_cells(tb, m, model.momentum.p.values)
    [SVector(u, p) for (u, p) ∈ zip(gather_cells(tb, m, model.momentum.U.x.values), cpiso ? p .- sum(p)/length(p) : p)]
end

const CAV_ROWS = [(alg, s) for alg ∈ (:piso, :cpiso) for s ∈ (Euler, BDF2) if alg === :piso || TB.name !== :mpi]
@testset "$alg cavity steady state independent of Δt, $scheme" for (alg, scheme) ∈ CAV_ROWS
    coarse = on_backend(tb -> cavity(tb, 0.2, scheme, alg); rtol=alg === :piso ? 1e-8 : 1e-6)
    if TB.name === :cpu
        fine = cavity(TB, 0.002, scheme, alg)
        @test maximum(abs(a[1] - b[1]) for (a, b) ∈ zip(coarse, fine)) < 3.5e-2
        @test maximum(abs(a[2] - b[2]) for (a, b) ∈ zip(coarse, fine)) < 0.25
    end
end

if TB.name === :cpu
    # cells shrink fivefold along the flow, Linear convection, Courant number 1.2 in the smallest cells where a_P < V/Δt:
    # the face's old flux carried in full grew the face/cell mismatch by ≈ 1.3 per step (max|Ux| 1.3e8 after 500 steps);
    # BDF2 at θ_f = 1 or min(1, Δt/(ρ_f·rD_f)) too (max|Ux| 1e7, 2e6 after 500 steps)
    @testset "Δt-consistent face flux stable on a graded mesh, $scheme" for scheme ∈ (Euler, BDF2)
        mesh = FOAM3D_mesh(pkgdir(XCALibre, "test/grids/OF_graded_channel/polyMesh"), scale=1)
        model = Physics(time=Transient(), fluid=Fluid{Incompressible}(nu=1e-5), turbulence=RANS{Laminar}(),
            energy=Energy{Isothermal}(), domain=mesh)
        bcs = (U=[Dirichlet(:inlet, [1.0, 0.0, 0.0]), Zerogradient(:outlet), Wall(:wall, [0.0, 0.0, 0.0]), Zerogradient(:top),
                Empty(:frontAndBack)],
            p=[Zerogradient(:inlet), Dirichlet(:outlet, 0.0), Wall(:wall), Dirichlet(:top, 0.0), Empty(:frontAndBack)])
        s(solver) = SolverSetup(solver=solver, preconditioner=Jacobi(), convergence=1e-8, atol=1e-10, relax=1.0)
        config = Configuration(solvers=(U=s(Bicgstab()), p=s(Cg())),
            schemes=(U=Schemes(time=scheme, divergence=Linear), p=Schemes(time=scheme)), hardware=backend_hardware(TB),
            boundaries=assign(region=mesh, bcs), runtime=Runtime(iterations=500, write_interval=-1, time_step=0.003))
        initialise!(model.momentum.U, [1.0, 0.0, 0.0])
        initialise!(model.momentum.p, 0.0)
        run!(Simulation(model, config))
        @test maximum(abs, model.momentum.U.x.values) < 1.1
        @test maximum(abs, model.momentum.U.y.values) < 1e-2
    end

    # NEW SECTION: non-orthogonal correctors
    # the converged face mass flux balances to round-off, not to the pressure rtol times the non-orthogonal source (an
    # uncorrected first pressure solve left that: 3e-6 to 4e-6 at rtol 1e-2); ncorrectors=2 runs the first corrector too
    @testset "non-orthogonal correctors: SIMPLE flux balance with a loose pressure solve" begin
        model, config, _ = incompressible(TB; iterations=100, laplacian=Corrected)
        loose = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-15, relax=config.solvers.p.relax,
            rtol=1e-2, atol=1e-20, itmax=2000)
        config = Accessors.@set config.solvers = (; config.solvers..., p=loose)
        sim = Simulation(model, config; ncorrectors=2)
        run!(sim)
        @test imbalance(model.domain, sim.algorithm.mdotf.values) < 1e-8
    end
end

# NEW SECTION: a standalone PDE on ModelLoop (no flow, no material)
struct DiffusionDecay{T} <: AbstractModel
    D::T
    k::T
end
XCALibre.ModelFramework.fields(::DiffusionDecay) = (phi=FieldSpec(ScalarField),)
XCALibre.ModelFramework.setup(m::DiffusionDecay, state) =
    (; eqn=Equation(Time(state.phi) - Laplacian(ConstantScalar(m.D), state.phi) + Si(ConstantScalar(m.k), state.phi)
        == Source(ConstantScalar(0.0)); state.region))
XCALibre.ModelFramework.update!(m::Bound{<:DiffusionDecay}) = solve!(m.eqn)

@testset "steady diffusion with decay on ModelLoop against cosh(m(L-x))/cosh(mL)" begin
    host = test_mesh_2d(40, 1; lengths=(1.0, 0.1))
    mesh = backend_mesh(TB, host)
    model = Physics(time=Steady(), domain=mesh, models=(DiffusionDecay(1.0, 100.0),))
    bcs = assign(region=mesh, (phi=[Dirichlet(:left, 1.0), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)],))
    config = Configuration(solvers=(phi=tight12(Cg()),), schemes=(phi=Schemes(time=SteadyState),), boundaries=bcs,
        runtime=Runtime(iterations=2, write_interval=-1, time_step=1), hardware=backend_hardware(TB))
    sim = cd(() -> run!(Simulation(model, config)), mktempdir())
    @test sim.algorithm.params isa ModelLoop
    x = [c.centre[1] for c ∈ host.cells]
    φ = gather_cells(TB, mesh, sim[:phi])
    @test maximum(abs, φ .- cosh.(10 .* (1 .- x)) ./ cosh(10)) < 2e-2
end

# a Gaussian of width² 4D t0 at x0 spreads and decays: φ = √(t0/(t0 + t)) exp(-(x - x0)²/(4D(t0 + t)) - kt)
@testset "transient diffusion with decay on ModelLoop against a spreading Gaussian" begin
    host = test_mesh_2d(100, 1; lengths=(1.0, 0.01))
    mesh = backend_mesh(TB, host)
    D, k, t0, t, x0 = 1.0, 10.0, 2e-3, 2e-3, 0.5
    gauss(x, τ) = sqrt(t0/(t0 + τ))*exp(-(x - x0)^2/(4D*(t0 + τ)) - k*τ)
    model = Physics(time=Transient(), domain=mesh, models=(DiffusionDecay(D, k),))
    bcs = assign(region=mesh, (phi=[Zerogradient(s) for s ∈ (:left, :right, :bottom, :top)],))
    config = Configuration(solvers=(phi=tight12(Cg()),), schemes=(phi=Schemes(time=CrankNicolson),), boundaries=bcs,
        runtime=Runtime(iterations=20, write_interval=-1, time_step=t/20), hardware=backend_hardware(TB))
    sim = Simulation(model, config)
    copyto!(sim[:phi].values, [gauss(c[1], 0.0) for c ∈ Array(mesh.cell_centre)])
    cd(() -> run!(sim), mktempdir())
    @test sim.clock.time ≈ t
    φ = gather_cells(TB, mesh, sim[:phi])
    @test maximum(abs, φ .- [gauss(c.centre[1], t) for c ∈ host.cells]) < 1e-2
end

# reads `src` (`:phi`, or `lagged(:phi)`) as the source of its own diffusion equation
struct Follower{R} <: AbstractModel
    reads::R
end
XCALibre.ModelFramework.fields(::Follower) = (psi=FieldSpec(ScalarField),)
XCALibre.ModelFramework.dependencies(f::Follower) = (src=f.reads,)
XCALibre.ModelFramework.setup(::Follower, state) =
    (; eqn=Equation(Time(state.psi) - Laplacian(ConstantScalar(1.0), state.psi) == Source(state.src); state.region))
XCALibre.ModelFramework.update!(m::Bound{<:Follower}) = solve!(m.eqn)
struct Counter <: AbstractModel end
XCALibre.ModelFramework.fields(::Counter) = (count=FieldSpec(ScalarField; solved=false),)
XCALibre.ModelFramework.update!(m::Bound{Counter}) = (m.count.values .+= 1; nothing)
struct Capped <: AbstractModel
    dt::Float64
end
# adds the number of its updates to phi: state outside the fields, which a restart must carry
struct Ramp <: AbstractModel end
XCALibre.ModelFramework.fields(::Ramp) = (phi=FieldSpec(ScalarField; solved=false), n=ScalarSpec())
XCALibre.ModelFramework.update!(m::Bound{Ramp}) = (m.n.value += 1; m.phi.values .+= m.n.value; nothing)
XCALibre.ModelFramework.update!(::Bound{Capped}) = nothing
XCALibre.ModelFramework.max_dt(m::Bound{Capped}) = m.params.dt

if TB.name === :cpu
    @testset "update order: lag warning, lagged, describe, Every" begin
        mesh = test_mesh_2d(4, 1)
        bc(n) = [Dirichlet(:left, 1.0), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)]
        case(models) = (Physics(; time=Steady(), domain=mesh, models), Configuration(solvers=(phi=tight12(Cg()), psi=tight12(Cg())),
            schemes=(phi=Schemes(time=SteadyState), psi=Schemes(time=SteadyState)), boundaries=assign(region=mesh, (phi=bc(:phi), psi=bc(:psi))),
            runtime=Runtime(iterations=6, write_interval=-1, time_step=1), hardware=backend_hardware(TB)))
        wrong = case((Follower(:phi), DiffusionDecay(1.0, 1.0), Every(3, Counter())))
        sim = @test_logs (:warn, r"Follower reads `phi`, which DiffusionDecay solves later") match_mode=:any Simulation(wrong...)
        @test describe(sim).update_order[1].reads[1].pass == "previous pass"
        @test describe(sim).update_order[2].model == "DiffusionDecay"
        cd(() -> run!(sim), mktempdir())
        @test sim.clock.step ≥ 3 && all(==(sim.clock.step ÷ 3), sim.region.models.models[3].count.values)
        sim = @test_logs min_level=Base.CoreLogging.Warn Simulation(case((Follower(lagged(:phi)), DiffusionDecay(1.0, 1.0)))...)
        @test describe(sim).update_order[1].reads[1].pass == "previous pass"
        sim = @test_logs min_level=Base.CoreLogging.Warn Simulation(case((DiffusionDecay(1.0, 1.0), Follower(:phi)))...)
        @test describe(sim).update_order[2].reads[1].pass == "this pass"
        model, config = case((DiffusionDecay(1.0, 1.0), Every(2, Follower(:phi))))
        euler = Accessors.@set config.schemes = map(_ -> Schemes(time=Euler()), config.schemes)
        @test_throws r"Every\(2, Follower\): its equations have a time derivative" Simulation(Accessors.@set(model.time = Transient()), euler)
    end

    @testset "At moves a model to a slot; Scoped renames what it owns and the reads it is given" begin
        mesh = test_mesh_2d(4, 1)
        bc = [Dirichlet(:left, 1.0), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)]
        per(names, v) = NamedTuple{names}(map(_ -> v, names))
        case(models, names) = (Physics(; time=Steady(), domain=mesh, models), Configuration(solvers=per(names, tight12(Cg())),
            schemes=per(names, Schemes(time=SteadyState)), boundaries=assign(region=mesh, per(names, bc)),
            runtime=Runtime(iterations=3, write_interval=-1, time_step=1), hardware=backend_hardware(TB)))
        run(models, names) = cd(() -> run!(Simulation(case(models, names)...)), mktempdir())
        plain = run((DiffusionDecay(1.0, 1.0), Follower(:phi)), (:phi, :psi))
        scoped = run((Scoped(:a, DiffusionDecay(1.0, 1.0)), Scoped(:a, Follower(:phi); reads=(:phi,))), (:phi_a, :psi_a))
        @test plain.region.fields[:psi].values == scoped.region.fields[:psi_a].values
        nested = run((Scoped(:b, Scoped(:a, DiffusionDecay(1.0, 1.0))),), (:phi_a_b,))
        @test plain.region.fields[:phi].values == nested.region.fields[:phi_a_b].values
        sim = Simulation(case((At(BeforeFlow(), Counter()),), (:phi,))...)
        @test describe(sim).update_order[1].slot == "BeforeFlow"
        model, config, _ = incompressible(TB; iterations=1, models=(At(AfterMomentum(), Counter()),))
        @test_throws r"SIMPLE does not call.*BeforeFlow\(\), AfterFlow\(\)" Simulation(model, config)
    end

    @testset "test_model: a model's state outside its fields is restored after a rebuilt setup (G1)" begin
        test_model(Ramp())
    end

    @testset "a model's max_dt limits the step of a transient algorithm" begin
        model, config, _ = incompressible(TB; iterations=2, transient=true, dt=2e-4, models=(Capped(5e-5),))
        sim = cd(() -> run!(Simulation(model, config)), mktempdir())
        @test sim.clock.dt == 5e-5 && sim.clock.time ≈ 1e-4
    end

    @testset "Physics bind checks name the valid choices" begin
        refusal(f) = try f(); "" catch e; e isa ArgumentError ? e.msg : "" end
        mesh = test_mesh_2d(4, 1)
        model, config, _ = incompressible(TB; iterations=1)
        @test occursin(r"use PISO\(\) or SIMPLE\(\)", refusal(() -> Simulation(model, config; algorithm=CSIMPLE())))
        bind(; kw...) = refusal(() -> Simulation(Physics(; time=Steady(), domain=mesh, kw...), config))
        @test occursin("needs a flow", bind(turbulence=RANS{KOmega}()))
        @test occursin("SensibleEnthalpy()", bind(fluid=Fluid{WeaklyCompressible}(nu=1e-4, cp=1005.0, gamma=1.4, Pr=0.7)))
        @test occursin("ConductingSolid", bind(energy=Energy{Conduction}()))
        m, c, kw = film(TB; iterations=1, energy=Energy{SensibleEnthalpy}(Tref=288.15))
        @test occursin("energy = Isothermal()", refusal(() -> Simulation(m, c; kw...)))
        air = Fluid{Compressible}(nu=1e-5, cp=1005.0, gamma=1.4, Pr=0.7)
        @test occursin("use Godunov()", bind(fluid=air, energy=Energy{TotalEnergy}()))
        m, c, kw = godunov(TB; iterations=1, energy=Energy{InternalEnergy}(Tref=0.0))
        @test occursin("energy = TotalEnergy()", refusal(() -> Simulation(m, c; kw...)))
    end

    # the cell names give the solver each case ran before the parts proposed their algorithm
    @testset "default_algorithm picks today's solver for every fingerprint case" begin
        today = ("csimplec" => CSIMPLEC, "csimple" => CSIMPLE, "cpiso" => CPISO, "simplec" => SIMPLEC, "simple" => SIMPLE,
            "piso" => PISO, "les" => PISO, "heat" => HeatConduction, "mrf" => XCALibre.Solvers.SIMPLE_MRF, "godunov" => Godunov,
            "film" => FilmPISO, "vof" => VOFPISO, "mixture" => VOFPISO)
        for (name, c) ∈ CELLS
            model, _, kw = c.case(TB; iterations=1, c.kw...)
            @test (name => nameof(typeof(XCALibre._legacy_algorithm(model; kw...)))) ==
                (name => nameof(last(first(filter(p -> startswith(name, first(p)), today)))))
        end
    end
end
