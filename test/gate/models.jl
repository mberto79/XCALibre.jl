# Models: wall-function production, mixing-length nut ghosts and bound! on every backend; face compressibility and
# Sutherland viscosity off MPI; schedule independence, KOmegaLKE, ∇ω scheme, viscous work, kinetic-energy flux, film Δt,
# mixture slip, NIST equations of state and the LES/float-type contracts over every registered model on the CPU.
include(joinpath(@__DIR__, "common.jl"))
include(joinpath(@__DIR__, "cases.jl"))
using XCALibre: limit! # CUDA also exports limit!
using DelimitedFiles, InteractiveUtils
const MP = XCALibre.ModelPhysics
const D = XCALibre.Discretise

cfg(tb) = Configuration(solvers=(;), schemes=(U=Schemes(),), boundaries=nothing, hardware=backend_hardware(tb),
    runtime=Runtime(iterations=1, write_interval=-1, time_step=1))
patch(mesh, name) = mesh.boundaries[findfirst(b -> b.name === name, mesh.boundaries)].IDs_range
const SIDES = (:left, :right, :bottom, :top)

# every registered turbulence model (contract loops below check the table is complete)
const MODELS = (RANS{KOmega}(), RANS{KOmegaSST}(walls=(:bottom,)), RANS{KOmegaLKE}(Tu=0.01, walls=(:bottom,)),
    LES{Smagorinsky}(), LES{WALE}(), LES{KEquation}())

# NEW SECTION: wall-function production on every backend
# :bottom and :right share the corner cell; k sized for y+ = 50 at the closest face (log branch, else Pk = 0)
const WF = test_mesh_2d(12, 6; lengths=(0.06, 0.02), jitter=0.1)
const WF_U = [10.0, 0.0, 0.0]
const WF_K = (50*1e-5/(KWallFunction(:bottom).value.cmu^0.25*
    minimum(WF.faces[f].delta for n ∈ (:bottom, :right) for f ∈ patch(WF, n))))^2
emptied(bc) = typeof(bc).name.wrapper(XCALibre.Discretise.BoundPatch(patch_index(bc), typeof(patch_faces(bc))(1, 0)), bc.value)
empty_on(bcs, names) = map(bc -> any(n -> patch_index(bc) == boundary_index(WF.boundaries, n), names) ? emptied(bc) : bc, bcs)

function wf_model(tb; rho=1.0)
    m = backend_mesh(tb, WF)
    model = Physics(time=Steady(), fluid=Fluid{Incompressible}(nu=1e-5, rho=rho), turbulence=RANS{KOmega}(),
        energy=Energy{Isothermal}(), domain=m)
    initialise!(model.momentum.U, WF_U)
    initialise!(model.turbulence.k, WF_K)
    initialise!(model.turbulence.nut, WF_K/1000)
    m, model
end

wf_data(m, model, bcs; Uf=FaceVectorField(m)) = D.bind_data(bcs, (; model.fluid.rho, model.fluid.nu,
    model.momentum.U, Uf, model.turbulence.k), m)

# the wall velocity is read from the face values of U
function wall_production(tb; walls=(:bottom,), empty=(), Uwall=nothing, kw...)
    m, model = wf_model(tb; kw...)
    bcs = assign(region=m, (k=[n ∈ walls ? KWallFunction(n) : Zerogradient(n) for n ∈ SIDES],)).k
    Uf = FaceVectorField(m)
    isnothing(Uwall) || initialise!(Uf, Uwall)
    P = ScalarField(m)
    D.cell_sources!((Production(P),), wf_data(m, model, (k=empty_on(bcs, empty),); Uf).k, m)
    gather_cells(tb, m, P.values)
end

@testset "KWallFunction production: density, moving wall, junction average, empty patch" begin
    both = on_backend(tb -> wall_production(tb; walls=(:bottom, :right)); rtol=1e-12)
    wall = wall_production(TB)
    out = wall_production(TB; walls=(:right,))
    cells(n) = Set(WF.boundary_cellsID[patch(WF, n)])
    shared, wall_only = collect(cells(:bottom) ∩ cells(:right)), collect(setdiff(cells(:bottom), cells(:right)))
    @test !isempty(shared) && all(>(0), wall[collect(cells(:bottom))])
    @test both[shared] ≈ (wall[shared] .+ out[shared])./2 rtol=1e-12
    @test both[wall_only] == wall[wall_only]
    # a rank can hold no face of a wall-function patch: the empty range must be skipped
    @test wall_production(TB; walls=(:bottom, :right), empty=(:right,)) ≈ wall rtol=1e-12
    bottom = collect(cells(:bottom))
    @test wall_production(TB; rho=1000.0)[bottom] ≈ 1000wall[bottom] rtol=1e-12
    @test all(iszero, wall_production(TB; Uwall=WF_U)[bottom]) # wall moving with the fluid: no shear

    m, model = wf_model(TB)
    nut = model.turbulence.nut
    bottom_nut(bcs) = (nutf = FaceScalarField(m);
        correct_boundaries!(m, nutf, nut, wf_data(m, model, (nut=bcs,)).nut, 0.0, cfg(TB));
        Array(nutf.values)[patch_faces(bcs[boundary_index(WF.boundaries, :bottom)])])
    nbcs = assign(region=m, (nut=[n === :bottom ? NutWallFunction(n) : Zerogradient(n) for n ∈ SIDES],)).nut
    @test isempty(bottom_nut(empty_on(nbcs, (:bottom,))))
    @test any(>(0), bottom_nut(nbcs)) || isempty(patch_faces(nbcs[boundary_index(WF.boundaries, :bottom)]))
    # the mixing-length condition sets wall-cell nut, and exchanges it
    mbcs = assign(region=m, (nut=[n === :bottom ? NutMixingLengthWallFunction(n) : Zerogradient(n) for n ∈ SIDES],)).nut
    bottom_nut(mbcs)
    is_distributed(TB) && @test check_ghosts(m, nut) == 0
end

# NEW SECTION: bound! on every backend
# negative in bands with adjacent negative cells: an in-place sweep differs from the Jacobi update
const BND = test_mesh_2d(14, 10; jitter=0.2, cells=:tri)
wavy(x, y, z) = sin(23x)*cos(17y) + 0.2
const BND_PHI = [wavy(c...) for c ∈ BND.cells.centre]
nbrs(mesh, i) = (mesh.cell_neighbours[fi] for fi ∈ mesh.cells[i].faces_range)
bound_cell(v, i) = (a = sum(max(v[j], eps()) for j ∈ nbrs(BND, i))/length(BND.cells[i].faces_range);
    signbit(v[i]) ? max(a, eps()) : max(v[i], eps()))
const BND_REF = [bound_cell(BND_PHI, i) for i ∈ eachindex(BND_PHI)]

function bounded(tb)
    m = backend_mesh(tb, BND)
    phi = ScalarField(m)
    initialise!(m, phi, wavy)
    config = cfg(tb)
    MP.bound!(m, phi)
    m, phi, config
end

@testset "bound! is a Jacobi update; ghosts take their owners' value" begin
    r = on_backend(tb -> gather_cells(tb, bounded(tb)[1:2]...); rtol=1e-14)
    @test maxdiff(r, BND_REF) <= 1e-14*scale(r)
    if is_distributed(TB)
        m, phi, config = bounded(TB)
        @test check_ghosts(m, phi) == 0
    end
end

# NEW SECTION: face compressibility and viscosity models off MPI (no distributed compressible path)
const TINY = test_mesh_2d(3, 3)
if !is_distributed(TB)
    @testset "face compressibility evaluates energy boundary values at the solver time" begin
        m = backend_mesh(TB, TINY)
        cp, gamma = 1005.0, 1.4
        R = cp*(1 - 1/gamma)
        Tw(t) = 300.0 + 10.0t
        for energy ∈ (Energy{SensibleEnthalpy}(Tref=0.0), Energy{InternalEnergy}(Tref=0.0))
            model = Physics(time=Steady(), fluid=Fluid{Compressible}(nu=1e-5, cp=cp, gamma=gamma, Pr=0.7),
                turbulence=RANS{Laminar}(), energy=energy, domain=m)
            w = [0.0, 0.0, 0.0]
            bcs = assign(region=m, (U=[Wall(n, w) for n ∈ SIDES], p=[Zerogradient(n) for n ∈ SIDES],
                he=[DirichletFunction(:left, (x, t, i) -> cp*(300.0 + 10.0t)), Zerogradient(:right), Zerogradient(:bottom),
                    Zerogradient(:top)]))
            config = Configuration(solvers=(;), schemes=(;), boundaries=bcs, hardware=backend_hardware(TB),
                runtime=Runtime(iterations=1, write_interval=-1, time_step=1))
            initialise!(model.energy.T, 300.0)
            (; he, T) = model.energy
            he.values .= MP.energy.(Ref(model.energy.params), T.values, model.fluid.cp.values, model.fluid.gamma.values)
            Psif = FaceScalarField(m)
            MP.thermo_Psi!(model, Psif, 5.0, config)
            # internal energy reads the same functor value as cv*T
            T = energy isa Energy{SensibleEnthalpy} ? Tw(5.0) : gamma*Tw(5.0)
            @test all(isapprox.(Array(Psif.values)[patch(TINY, :left)], 1/(R*T); rtol=1e-12))
        end
    end

    @testset "Sutherland viscosity; test_material" begin
        m = backend_mesh(TB, TINY)
        mu, Tr, S = 1.8e-5, 288.15, 110.4
        model = Physics(time=Steady(), fluid=Fluid{WeaklyCompressible}(nu=Viscosity{SutherlandViscosity}(mu_ref=mu,
            T_ref=Tr, S=S), cp=1000.0, gamma=1.4, Pr=0.7), turbulence=RANS{Laminar}(),
            energy=Energy{SensibleEnthalpy}(Tref=Tr), domain=m)
        initialise!(model.fluid.rho, 2.0)
        (; nu, nuf, rho) = model.fluid
        gas = XCALibre.ModelFramework.Bound(XCALibre.params(model.material), (; nu, nuf, rho, model.energy.T), m)
        for T ∈ (300.0, 150.0)
            initialise!(model.energy.T, T)
            XCALibre.ModelFramework.update!(gas)
            @test all(Array(model.fluid.nu.values) .≈ mu*(T/Tr)^1.5*(Tr + S)/(T + S)/2)
        end
        TB.name === :cpu && foreach(XCALibre.Testing.test_material, (XCALibre.params(model.material),
            MP.Newtonian(nu=1e-3), MP.ConductingSolid(8000.0, 500.0, 16.0)))
    end
end

# NEW SECTION: KOmegaLKE on every backend: the device and the 2-rank runs give the serial fields
function lke_fields(tb)
    model, config, kw = incompressible(tb; iterations=4, turbulence=RANS{KOmegaLKE}(Tu=0.01, walls=(:bottom,)), variant=true)
    cd(() -> run!(Simulation(model, config; kw...)), mktempdir())
    m, t = model.domain, model.turbulence
    [SVector(k, ω, kl, νt) for (k, ω, kl, νt) ∈ zip((gather_cells(tb, m, f.values) for f ∈ (t.k, t.omega, t.kl, t.nut))...)]
end
@testset "KOmegaLKE matches the serial run" begin
    on_backend(lke_fields; rtol=1e-8)
end

# NEW SECTION: host rows
if TB.name === :cpu
    # G1: after a rebuilt setup, a restored snapshot repeats the steps that followed it, bitwise
    @testset "every built-in model passes test_model" begin
        for t ∈ MODELS
            test_model(t, () -> (t isa LES ? les : incompressible)(TB; iterations=4, turbulence=t)[1:2])
        end
        for e ∈ (SensibleEnthalpy, InternalEnergy)
            test_model(Energy{e}(Tref=288.15), () -> compressible(TB; iterations=4, energy=e)[1:2])
        end
        test_model(Energy{Conduction}(), () -> conduction(TB; iterations=4, transient=true)[1:2])
        test_model(Energy{TotalEnergy}(), () -> godunov(TB; iterations=4, energy=Energy{TotalEnergy}())[1:2])
    end

    @testset "Godunov with energy = TotalEnergy() is today's supersonic case" begin
        run(energy) = (c = godunov(TB; iterations=3, energy); cd(() -> run!(Simulation(c[1], c[2]; c[3]...)), mktempdir()))
        a, b = run(Energy{SensibleEnthalpy}(Tref=0.0)), run(Energy{TotalEnergy}())
        @test all(n -> a[n].values == b[n].values, (:p, :T, :rhoE)) && a[:U].x.values == b[:U].x.values
    end

    @testset "schedule independence: bound! and the MFaceBased limiter" begin
        n = length(BND_PHI)
        @test any(BND_PHI[i] < 0 && any(j -> BND_PHI[j] < 0, nbrs(BND, i)) for i ∈ 1:n)
        inplace = copy(BND_PHI)
        foreach(i -> inplace[i] = bound_cell(inplace, i), 1:n)
        @test inplace != BND_REF
        phi = ScalarField(BND)
        @test all(w -> (phi.values .= BND_PHI; with_launch(() -> MP.bound!(BND, phi), Hardware(backend=CPU(),
            workgroup=w)); phi.values == BND_REF), (1, 3, 16, n))

        (; cells, faces, cell_faces, cell_neighbours) = BND
        g0 = [SVector(20sin(7c[1]), 15cos(9c[2]), 0.0) for c ∈ cells.centre]
        ref = copy(g0)
        for i ∈ 1:n, fi ∈ cells[i].faces_range
            FP, FN = BND_PHI[i], BND_PHI[cell_neighbours[fi]]
            d = faces[cell_faces[fi]].centre - cells[i].centre
            v = ref[i]⋅d
            ext = v > max(FP, FN) - FP ? max(FP, FN) - FP : v < min(FP, FN) - FP ? min(FP, FN) - FP : v
            ref[i] += d*(ext - v)/(d⋅d)
        end
        @test count(ref .!= g0) > n ÷ 10
        phi.values .= BND_PHI
        g = Grad(phi; mesh=BND, limiter=MFaceBased(), bcs=Prefilled())
        function limited(w)
            foreach(((k, c),) -> getfield(g.result, c).values .= getindex.(g0, k), enumerate((:x, :y, :z)))
            with_launch(() -> limit!(g), Hardware(backend=CPU(), workgroup=w))
            [g[i] for i ∈ 1:n]
        end
        serial = limited(n)
        @test maxdiff(serial, ref) <= 1e-12*maximum(norm, g0)
        @test all(w -> limited(w) == serial, (1, 3, 16))
    end

    # NEW SECTION: KOmegaLKE and the ω gradient scheme
    # U = (5.4 + a x + b y, -a y, 0): dU/dx and dU/dy both non-zero separate the double contraction gradU ⊡ dev(twoSymm(gradU))
    # from the matrix product sum((2g) dev(symm(g))) by ab/(2a² + b²/2) = 50%; the shear sets γ < 1
    const LKEM = test_mesh_2d(16, 8; lengths=(0.06, 0.02))
    const LKE = (nu=1.48e-5, U=5.4, k=0.0575, kl=0.0115, ω=275.0, a=20.0, b=40.0)
    function lke_setup(turbulence)
        model = Physics(time=Steady(), fluid=Fluid{Incompressible}(nu=LKE.nu), turbulence=turbulence,
            energy=Energy{Isothermal}(), domain=LKEM)
        (; k, kl, ω) = LKE
        bcs = assign(region=LKEM, (
            U=[Dirichlet(:left, [LKE.U, 0.0, 0.0]), Zerogradient(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Extrapolated(:top)],
            p=[Zerogradient(:left), Dirichlet(:right, 0.0), Wall(:bottom), Extrapolated(:top)],
            k=[Dirichlet(:left, k), Zerogradient(:right), Dirichlet(:bottom, 0.0), Extrapolated(:top)],
            kl=[Dirichlet(:left, kl), Zerogradient(:right), Dirichlet(:bottom, 0.0), Extrapolated(:top)],
            omega=[Dirichlet(:left, ω), Zerogradient(:right), OmegaWallFunction(:bottom), Extrapolated(:top)],
            nut=[Dirichlet(:left, k/ω), Extrapolated(:right), Dirichlet(:bottom, 0.0), Extrapolated(:top)]))
        schemes = (U=Schemes(divergence=LUST), p=Schemes(gradient=Gauss), k=Schemes(divergence=LUST), y=Schemes(),
            kl=Schemes(divergence=LUST), omega=Schemes(divergence=LUST, gradient=LeastSquares))
        s(relax) = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-8, relax=relax, rtol=1e-2)
        solvers = (U=s(0.7), p=s(0.2), kl=s(0.3), k=s(0.3), omega=s(0.3),
            y=SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-7, rtol=1e-3, relax=0.9))
        config = Configuration(solvers=solvers, schemes=schemes, hardware=backend_hardware(SERIAL), boundaries=bcs,
            runtime=Runtime(iterations=1, write_interval=-1, time_step=1))
        (; U, p) = model.momentum
        initialise!(U, (x, y, z) -> SVector(LKE.U + LKE.a*x + LKE.b*y, -LKE.a*y, 0.0))
        initialise!(p, 0.0)
        initialise!(model.turbulence.k, k)
        initialise!(model.turbulence.omega, ω)
        initialise!(model.turbulence.nut, k/ω)
        turbulence isa RANS{KOmegaLKE} && initialise!(model.turbulence.kl, kl)
        fill!(model.momentum.mdotf.values, 0)
        # the region binds the wall functions' fields by name
        region = Region(:main, LKEM, Clock(), XCALibre.ModelPhysics.physics_fields(model), config)
        model, first(XCALibre.Driver.bind_model(model.turbulence.params, region))
    end

    @testset "∇ω uses the omega gradient scheme: KOmegaSST" begin
        _, rans = lke_setup(RANS{KOmegaSST}(walls=(:bottom,)))
        @test rans.∇ω isa Grad{LeastSquares} && rans.∇k isa Grad{Gauss}
    end

    @testset "KOmegaLKE: diffusivities, production double contraction, ∇ω scheme" begin
        model, rans = lke_setup(RANS{KOmegaLKE}(Tu=0.01, walls=(:bottom,)))
        @test rans.∇ω isa Grad{LeastSquares} && rans.∇k isa Grad{Gauss}
        gradU = rans.∇U
        grad!(gradU) # the solver's refresh, which models read
        XCALibre.ModelFramework.update!(rans)
        (; nu, k, kl, ω) = LKE
        (σk, σω, σkL) = (rans.params.sigma_k, rans.params.sigma_omega, rans.params.sigma_kl)
        γ, y, kn, ωn = rans.γ.values, rans.y.values, rans.k.values, rans.omega.values
        @test count(<(0.99), γ) > length(γ) ÷ 50
        cellvalues(p) = [p[i] for i ∈ eachindex(γ)]
        @test cellvalues(rans.νω.field) ≈ nu .+ σω .* γ .* kn ./ ωn rtol=1e-12
        @test cellvalues(rans.νk.field) ≈ nu .+ σk .* γ .* kn ./ ωn rtol=1e-12
        (nueffkL, nueffk, nueffω) = (rans.νkL.result, rans.νk.result, rans.νω.result)
        wall, inlet = patch(LKEM, :bottom), patch(LKEM, :left)
        @test all(f -> nueffkL.values[f] ≈ nu && nueffk.values[f] ≈ nu && nueffω.values[f] ≈ nu, wall) # k = kl = 0
        c = LKEM.boundary_cellsID[inlet]
        @test nueffk.values[inlet] ≈ nu .+ σk .* γ[c] .* k ./ ω rtol=1e-12
        @test nueffω.values[inlet] ≈ nu .+ σω .* γ[c] .* k ./ ω rtol=1e-12
        @test nueffkL.values[inlet] ≈ nu .+ σkL .* sqrt(kl) .* y[c] rtol=1e-12
        # the production per unit νt S² = 2 dev(S):dev(S) is the double contraction 2∇U:dev(S), not a matrix product
        Pk = cellvalues(rans.S2)
        Sd(g) = 0.5*(g + g') - tr(g)/3*I
        contraction = [2*sum(gradU[i] .* Sd(gradU[i])) for i ∈ eachindex(Pk)]
        product = [sum((2*gradU[i])*Sd(gradU[i])) for i ∈ eachindex(Pk)]
        @test count(abs.(product .- contraction) .> 0.1abs.(contraction)) > length(Pk) ÷ 2
        @test Pk ≈ contraction rtol=1e-10
    end

    # NEW SECTION: viscous work
    # U = (γ y, 0, 0): ∇·(τ·U) = Σ_f U_f·F_f integrates to the boundary work (zero between walls at rest, μγ U_w A with
    # a moving top wall), while the dissipation τ:∇U = μγ² integrates to μγ²V; interior cells give μγ² either flux way
    const VWM = test_mesh_2d(10, 8; lengths=(0.01, 0.01))
    function viscous_work(γ, μ; moving=false, slip=false, updown=1)
        Uw = moving ? γ*0.01 : 0.0
        walls = slip ? [Slip(:bottom), Slip(:top)] : [Wall(:bottom, [0.0, 0.0, 0.0]), Wall(:top, [Uw, 0.0, 0.0])]
        bcs = assign(region=VWM, (U=[Zerogradient(:left), Zerogradient(:right), walls...],)).U
        config = cfg(SERIAL)
        U = VectorField(VWM); initialise!(VWM, U, (x, y, z) -> SVector(γ*y, 0.0, 0.0))
        gradU = Grad(U; mesh=VWM, bcs=Prefilled())
        foreach(i -> gradU.result[i] = SMatrix{3,3}(0, 0, 0, γ, 0, 0, 0, 0, 0), eachindex(VWM.cells))
        Uf = FaceVectorField(VWM)
        interpolate!(VWM, Uf, U)
        correct_boundaries!(VWM, Uf, U, bcs, 0.0, config)
        muf = FaceScalarField(VWM); muf.values .= μ
        muc = ScalarField(VWM); muc.values .= μ
        mdotf = FaceScalarField(VWM); mdotf.values .= updown .* sign.(getindex.(VWM.face_normal, 2))
        work, diss = ScalarField(VWM), ScalarField(VWM)
        XCALibre.Calculate.viscous_work!(VWM, work, muf, muc, U, Uf, gradU, mdotf, bcs, 0.0)
        MP.viscous_dissipation!(diss, muc.values, gradU, bcs, VWM)
        work.values, diss.values, Uw
    end

    @testset "viscous work ∇·(τ·U) of the enthalpy equation" begin
        γ, μ = 50.0, 1.8e-5
        V = VWM.cell_volume
        Φ = μ*γ^2*sum(V)
        w, d, _ = viscous_work(γ, μ)
        @test sum(d .* V) ≈ Φ rtol=1e-8
        @test abs(sum(w .* V)) < 1e-10Φ
        w, _, Uw = viscous_work(γ, μ; moving=true)
        @test sum(w .* V) ≈ μ*γ*Uw*sum(VWM.face_area[patch(VWM, :top)]) rtol=1e-8
        interior = setdiff(eachindex(VWM.cells), VWM.boundary_cellsID)
        for updown ∈ (1, -1)
            w, _, _ = viscous_work(γ, μ; moving=true, updown)
            @test maximum(abs.(w[interior] .- μ*γ^2)) < 1e-3*μ*γ^2
        end
        @test abs(sum(viscous_work(γ, μ; slip=true)[1] .* V)) < 1e-10Φ
    end

    # NEW SECTION: kinetic-energy flux of the enthalpy equation (∇·(ṁ K) with the he convection scheme's face value)
    @testset "face value of a divergence scheme equals the implicit operator's face flux" begin
        mesh = test_mesh_2d(12, 10; jitter=0.15)
        (; cells, faces) = mesh
        config = cfg(SERIAL)
        phi = ScalarField(mesh); phi.values .= 0.5 .+ 0.4sin.(1:length(cells))
        mdotf = FaceScalarField(mesh); mdotf.values .= cos.(3.0 .* (1:length(faces)))
        nb = length(mesh.boundary_cellsID)
        internal = nb+1:length(faces)
        upwind(f) = phi.values[faces[f].ownerCells[mdotf.values[f] >= 0 ? 1 : 2]]
        linear(f) = faces[f].weight*phi.values[faces[f].ownerCells[1]] + (1 - faces[f].weight)*phi.values[faces[f].ownerCells[2]]
        for (S, val) ∈ ((Upwind, upwind), (BoundedUpwind, upwind), (Linear, linear), (LUST, f -> 0.75linear(f) + 0.25upwind(f)))
            phif = FaceScalarField(mesh); phif.values .= -1
            MP.kinetic_face!(mesh, phif, phi, phi, nothing, mdotf, S())
            @test all(==(-1), phif.values[1:nb]) # boundary faces untouched
            @test all(f -> phif.values[f] ≈ val(f), internal)
            S === BoundedUpwind && continue
            term = Divergence{S}(mdotf, phi)
            @test all(internal) do f
                o, n = faces[f].ownerCells
                ac, an = scheme!(term, nothing, cells, faces, nothing, n, 1, 0, 0, f, nothing, nothing)
                mdotf.values[f]*phif.values[f] ≈ ac*phi.values[o] + an*phi.values[n]
            end
        end
        phif, phiu = FaceScalarField(mesh), FaceScalarField(mesh)
        MP.kinetic_face!(mesh, phif, phi, phi, nothing, mdotf, Upwind())
        interpolate!(mesh, phiu, phi, Upwind(), mdotf, ())
        @test phif.values[internal] == phiu.values[internal]
    end

    # uniform quads: the face value of a linear K is exact where the upwind cell is interior; with h + K uniform the
    # assembled h face value and K add up to it, with a gradient limiter too
    @testset "second-order kinetic-energy face value" begin
        mesh = test_mesh_2d(12, 10)
        (; cells, faces, boundary_cellsID) = mesh
        bcs = assign(region=mesh, (he=[Zerogradient(n) for n ∈ SIDES],))
        a, x0 = SVector(3.0, -7.0, 0.0), SVector(0.4, 0.6, 0.0)
        mdotf = FaceScalarField(mesh); mdotf.values .= cos.(5.0 .* (1:length(faces)))
        nb = length(boundary_cellsID)
        interior = setdiff(eachindex(cells), boundary_cellsID)
        upwind(f) = mdotf.values[f] > 0 ? faces[f].ownerCells : reverse(faces[f].ownerCells)
        inner = filter(f -> first(upwind(f)) ∈ interior, nb+1:length(faces))
        hface(s, h, g, f) = face_value(s, XCALibre.Discretise.OrientedFace(faces, cells, f, Int8(1)), mdotf.values[f],
            XCALibre.Discretise.CellPair(h.values, g.h.result, faces[f].ownerCells...))
        function kface(s, lim, Kfun)
            K = ScalarField(mesh); K.values .= Kfun.(cells.centre)
            he = ScalarField(mesh); he.values .= 5 .- K.values
            Kf = FaceScalarField(mesh); Kf.values .= -1
            g = MP.total_enthalpy_grad(Schemes(divergence=s, limiter=lim), he, K, mesh, nothing, bcs.he)
            MP.kinetic_face!(mesh, Kf, K, he, g, mdotf, s)
            Kf, he, g
        end
        for s ∈ (LinearUpwind(), LimitedLinearUpwind(), Upwind())
            Kf, _, _ = kface(s, NoLimiter(), c -> a⋅c + 2)
            @test all(==(-1), Kf.values[1:nb])
            @test isapprox(Kf.values[inner], [a⋅faces[f].centre + 2 for f ∈ inner]; rtol=sqrt(eps())) == (s !== Upwind())
        end
        for s ∈ (LinearUpwind(), LimitedLinearUpwind(), LUSTLU(), Limited(LUST())), lim ∈ (NoLimiter(), CellBased())
            Kf, he, g = kface(s, lim, c -> 2 + 100sum(abs2, c - x0))
            @test maximum(f -> abs(hface(s, he, g, f) + Kf.values[f] - 5), inner) < 100eps()
        end
    end

    # K crosses a periodic seam as h does: with h + K uniform, ∇h + ∇K = 0 in every cell (K was zero-gradient there)
    @testset "kinetic-energy gradient across a periodic seam" begin
        mesh = test_mesh_2d(12, 10)
        lr = construct_periodic(mesh, SERIAL.hardware.backend, :left, :right)
        bcs = assign(region=mesh, (he=[lr..., Zerogradient(:bottom), Zerogradient(:top)],))
        K = ScalarField(mesh); K.values .= [2 + 100sum(abs2, c - SVector(0.05, 0.6, 0.0)) for c ∈ mesh.cells.centre]
        he = ScalarField(mesh); he.values .= 5 .- K.values
        g = MP.total_enthalpy_grad(Schemes(divergence=LinearUpwind()), he, K, mesh, nothing, bcs.he)
        MP.grad!(g)
        @test maximum(i -> norm(g.h[i] + g.K[i]), eachindex(mesh.cells)) < 1e-10
    end

    # steady inviscid adiabatic flow keeps T0 = T + |U|²/(2cp) through the oblique shock of a Mach 2 corner
    @testset "total temperature through a compression corner" begin
        mesh = UNV2D_mesh(pkgdir(XCALibre, "examples/0_GRIDS/compression_corner_2d_32_64_SF4.unv"), scale=0.001)
        gamma, cp, T, p = 1.4, 1005.0, 1000.0, 1e5
        Umag = 2sqrt(gamma*cp*(1 - 1/gamma)*T)
        U = [Umag, 0.0, 0.0]
        model = Physics(time=Steady(), fluid=Fluid{Compressible}(nu=0.0, cp=cp, gamma=gamma, Pr=0.7),
            turbulence=RANS{Laminar}(), energy=Energy{SensibleEnthalpy}(Tref=0.0), domain=mesh)
        bcs = assign(region=mesh, (U=[Dirichlet(:inlet, U), Zerogradient(:outlet), Zerogradient(:top), Slip(:wall)],
            p=[Dirichlet(:inlet, p), Zerogradient(:outlet), Zerogradient(:top), Zerogradient(:wall)],
            he=[FixedTemperature(:inlet, T=T, Enthalpy(cp=cp, Tref=0.0)), Zerogradient(:outlet), Zerogradient(:top),
                Zerogradient(:wall)]))
        s(relax; kw...) = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-10, relax=relax, rtol=0.0,
            atol=1e-2; kw...)
        solvers = (U=s(0.7), p=s(0.3; limit=(0.5p, 5p)), he=s(0.3; limit=(800.0, 3000.0)))
        schemes = (U=Schemes(divergence=Upwind), p=Schemes(divergence=Upwind), he=Schemes(divergence=LinearUpwind, limiter=CellBased()))
        hw = backend_hardware(SERIAL)
        config = Configuration(; solvers, schemes, boundaries=bcs, hardware=hw, runtime=Runtime(iterations=700, write_interval=-1, time_step=1))
        initialise!(model.momentum.U, U)
        initialise!(model.momentum.p, p)
        initialise!(model.energy.T, T)
        r = run!(model, config; progress=false)
        Uc = model.momentum.U
        T0 = @. model.energy.T.values + (Uc.x.values^2 + Uc.y.values^2)/(2cp)
        @test last(r.p) < 1e-6
        @test maximum(model.energy.T.values) > 1.25T # the shock is there
        @test maximum(abs, T0 ./ (T + Umag^2/(2cp)) .- 1) < 1e-4 # upwind K: 3e-2 to 5e-2; h and K limited apart: 5e-3
    end

    # NEW SECTION: film
    # inclined plate, h and U fixed at the inlet, σ = 0: main fef95b73 gave max|Δh|/h_N = 1.06e-3, max|ΔUx|/U_N = 5.5e-4
    # between Δt = 5e-5 and 6e-4
    function film_run(dt; tend=0.5, σ=0.0, nx=50)
        mesh = test_mesh_2d(nx, 4; lengths=(0.05, 0.004))
        nu, rho, g, ϕ = 0.001003/998.2, 998.2, 9.81, 30
        hN = (3nu*(25.53e-5/0.51)/(g*sind(ϕ)))^(1/3)
        UN = 25.53e-5/0.51/hN
        model = Physics(momentum=Momentum{EFM}(; σ=σ, β=1, θm=75, gravity=(g*sind(ϕ), 0.0, -g*cosd(ϕ))), time=Transient(),
            fluid=Fluid{Incompressible}(; nu=nu, rho=rho), turbulence=RANS{Laminar}(), energy=Energy{Isothermal}(), domain=mesh)
        ex = (Extrapolated(:right), Extrapolated(:bottom), Extrapolated(:top))
        bcs = assign(region=mesh, (U=[Dirichlet(:left, [UN/1.5, 0.0, 0.0]), ex...], h=[Dirichlet(:left, 1.5hN), ex...]))
        s() = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-11, relax=1.0, rtol=0.0, atol=1e-12)
        config = Configuration(solvers=(U=s(), h=s()), schemes=(U=Schemes(time=Euler, divergence=Upwind),
            h=Schemes(time=Euler, divergence=LUST)), runtime=Runtime(iterations=round(Int, tend/dt), time_step=dt,
            write_interval=-1), hardware=backend_hardware(SERIAL), boundaries=bcs)
        initialise!(model.momentum.U, [UN, 0.0, 0.0])
        initialise!(model.momentum.h, hN)
        run!(model, config, inner_loops=2, progress=false)
        model.momentum.h.values./hN, model.momentum.U.x.values./UN
    end

    @testset "film steady state independent of Δt; σ = 0 survives a localised initial residual" begin
        (h1, u1), (h2, u2) = film_run(1e-4), film_run(6e-4)
        @test all(isfinite, h1) && all(isfinite, h2)
        @test maximum(abs.(h1 .- h2)) < 2e-4 && maximum(abs.(u1 .- u2)) < 1e-5
        # the uniform start is a discrete steady state away from the inlet: BiCGStab broke down (NaN)
        (h0, u0), (h3, u3) = film_run(2.5e-5; tend=5e-5, nx=100), film_run(2.5e-5; tend=5e-5, nx=100, σ=1e-12)
        @test all(isfinite, h0) && all(isfinite, u0)
        @test maximum(abs.(h0 .- h3)) < 1e-9 && maximum(abs.(u0 .- u3)) < 1e-9
    end

    # NEW SECTION: mixture slip velocity
    @testset "mixture: property blend, DUm/Dt, Schiller-Naumann terminal slip" begin
        mesh = test_mesh_2d(4, 4)
        config = (hardware=backend_hardware(SERIAL),)
        alpha, prop = ScalarField(mesh), ScalarField(mesh)
        for a ∈ (0.0, 0.5, 1.0)
            initialise!(alpha, a)
            XCALibre.Solvers.blend_properties!(prop, alpha, 1000.0, 1.225)
            @test all(prop.values .≈ a*1000.0 + (1 - a)*1.225)
        end
        U, U0, DUmDt = VectorField(mesh), VectorField(mesh), VectorField(mesh)
        initialise!(U, [0.0, 0.2, 0.0]); initialise!(U0, [0.0, 0.1, 0.0])
        XCALibre.Solvers.compute_DUmDt!(DUmDt, U, U0, Grad(U; mesh, bcs=Prefilled()), 0.01, config)
        @test all(isapprox.(DUmDt.y.values, 10; rtol=1e-10))

        rho_d, rho_c, mu_c, d, g = 2500.0, 1000.0, 1e-3, 2e-4, 9.81
        tau = rho_d*d^2/(18mu_c)
        u = tau*(rho_d - rho_c)/rho_d*g # dilute limit: rho_m = rho_c; fixed point of the Schiller-Naumann drag
        for _ ∈ 1:500
            Re = rho_c*u*d/mu_c
            u = tau/max(Re < 1000 ? 1 + 0.15Re^0.687 : 0.0183Re, 1.0)*(rho_d - rho_c)/rho_d*g
        end
        rho, Ur = ScalarField(mesh), VectorField(mesh)
        initialise!(alpha, 1 - 1e-3)
        XCALibre.Solvers.blend_properties!(rho, alpha, rho_c, rho_d)
        initialise!(DUmDt, [0.0, 0.0, 0.0])
        c(x) = ConstantScalar(x)
        for _ ∈ 1:200 # Picard
            XCALibre.Solvers.compute_Ur!(Ur, alpha, rho, SVector(0.0, -g, 0.0), DUmDt, c(rho_c), c(rho_d), c(mu_c), d, c(tau), config)
        end
        @test maximum(abs, Ur.x.values) < 1e-10 && maximum(abs, Ur.z.values) < 1e-10
        @test all(isapprox.(Ur.y.values, -u; rtol=5e-2))
    end

    # NEW SECTION: equations of state against NIST data
    # worst relative error over each isobar; conductivity loosens at the critical pressure
    @testset "Helmholtz EOS within NIST limits: $name" for (name, eos, Tc, file, pressures) ∈ (
            ("para-H2", H2_para(), 32.938, "NIST_H2", [1.0, 3.0, 10.0, 12.858]),
            ("normal H2", H2(), 33.145, "NIST_H2_NORMAL", [1.0, 3.0, 10.0, 12.964]),
            ("N2", N2(), 126.192, "NIST_N2", [1.0, 5.0, 15.0, 33.958]))
        model = HelmholtzEnergy(name=eos)
        for p ∈ pressures
            tag = isinteger(p) ? string(Int(p)) : replace(string(p), "." => "-")
            data, header = readdlm(pkgdir(XCALibre, "test", "Fluids_NIST_Data", "$(file)_Results_P$(tag)_bar.csv"), ',', header=true)
            col(n) = data[:, findfirst(==(n), vec(header))]
            err = zeros(3)
            for (T, ρ, μ, k) ∈ zip(col("Temperature_K"), col("Density_kg_m3"), col("Viscosity_uPa_s"), col("ThermalConductivity_W_mK"))
                any(isnan, (ρ, μ, k)) && continue # NIST gives no value there
                r = model(T, p*1e5)
                i = T <= Tc && T >= r.T_sat ? 2 : 1 # vapour branch, else liquid or supercritical (T_sat NaN)
                err .= max.(err, abs.((r.rho[i], r.mu[i], r.k[i]) .- (ρ, 1e-6μ, k)) ./ (ρ, 1e-6μ, k))
            end
            @test err[1] <= 1e-3 && err[2] <= 0.02 && err[3] <= (p == 33.958 ? 0.4 : 0.15)
        end
    end

    # NEW SECTION: contracts over every registered turbulence model
    model_name(m) = nameof(typeof(m).parameters[1])
    @testset "the model table covers every registered RANS and LES model" begin
        @test Set(nameof.([subtypes(AbstractRANSModel); subtypes(AbstractLESModel)])) == Set(model_name.(MODELS))
    end

    @testset "LES models refuse a steady time model" begin
        mesh = test_mesh_2d(3, 3)
        physics(time, turbulence) = Physics(time=time, fluid=Fluid{Incompressible}(nu=1e-3), turbulence=turbulence,
            energy=Energy{Isothermal}(), domain=mesh)
        for les ∈ filter(m -> m isa LES, MODELS)
            @test_throws ArgumentError physics(Steady(), les)
            @test physics(Transient(), les) isa Physics
        end
        @test physics(Steady(), RANS{Laminar}()) isa Physics
    end

    # Float64 literals or coefficients would promote Float32 arithmetic
    @testset "turbulence keeps the mesh float type" begin
        mesh32 = test_mesh_2d(10, 8; jitter=0.15, float_type=Float32)
        for m ∈ MODELS
            @testset "$(model_name(m)) coefficients" begin
                p = XCALibre.ModelFramework.Declared(m.args, mesh32).params
                @test all(f -> !(getfield(p, f) isa AbstractFloat) || getfield(p, f) isa Float32, fieldnames(typeof(p)))
            end
        end

        # negative cells without a negative neighbour: the result does not depend on the update order
        (; cells, cell_neighbours) = mesh32
        nb(i) = (cell_neighbours[fi] for fi ∈ cells[i].faces_range)
        v0 = Float32[1 + sin(7.3f0*i)^2*1000 for i ∈ eachindex(cells)]
        neg = falses(length(cells))
        foreach(i -> any(neg[j] for j ∈ nb(i)) || (neg[i] = true; v0[i] = -1), eachindex(cells))
        ref(T) = [v0[i] > 0 ? v0[i] : Float32(sum(max(T(v0[j]), T(eps(Float32))) for j ∈ nb(i))/length(collect(nb(i))))
            for i ∈ eachindex(v0)]
        @test count(neg) > 0 && ref(Float32) != ref(Float64)
        phi = ScalarField(mesh32); phi.values .= v0
        MP.bound!(mesh32, phi)
        @test eltype(phi.values) === Float32 && phi.values == ref(Float32)

        k, nu, y, cmu, kappa, E = 1f-2, 1f-5, 1f-3, 9f-2, 41f-2, 98f-1
        @test (@inferred D.y_plus(k, nu, y, cmu)) isa Float32
        @test (@inferred D.ω_log(k, y, cmu, kappa)) isa Float32
        @test (@inferred D.nut_wall(nu, 30f0, kappa, E)) isa Float32
        @test D.y_plus(1e-2, 1e-5, 1e-3, 0.09) == 0.09^0.25*1e-3*sqrt(1e-2)/1e-5

        gradU = [SMatrix{3,3,Float32}(1:9)]
        S = StrainRate(gradU, nothing, nothing)
        @test eltype(S[1]) === Float32 && eltype(Vorticity(nothing, gradU)[1]) === Float32 && eltype(Dev(S)[1]) === Float32
    end
end

