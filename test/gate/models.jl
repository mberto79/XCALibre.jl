# Models: wall-function production, mixing-length nut ghosts and bound! on every backend; face compressibility and
# Sutherland viscosity off MPI; schedule independence, KOmegaLKE, ∇ω scheme, viscous work, kinetic-energy flux, film Δt,
# mixture slip, NIST equations of state and the LES/float-type contracts over every registered model on the CPU.
include(joinpath(@__DIR__, "common.jl"))
using XCALibre.Distribute: check_ghosts
include(joinpath(@__DIR__, "cases.jl"))
using XCALibre: limit! # CUDA also exports limit!
using DelimitedFiles, InteractiveUtils
const MP = XCALibre.ModelPhysics
const D = XCALibre.Discretise

patch(mesh, name) = mesh.boundaries[findfirst(b -> b.name === name, mesh.boundaries)].IDs_range
const SIDES = (:left, :right, :bottom, :top)

# every registered turbulence model (contract loops below check the table is complete)
const MODELS = (KOmega(), KOmegaSST(), KOmegaLKE(Tu=0.01), Smagorinsky(), WALE(), KEquation())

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
    model = declare(Physics(flow=Incompressible(), material=Newtonian(nu=1e-5, rho=rho), turbulence=KOmega(),
        domain=m))
    initialise!(model.flow.U, WF_U)
    initialise!(model.turbulence.k, WF_K)
    initialise!(model.turbulence.nut, WF_K/1000)
    m, model
end

wf_data(m, model, bcs; Uf=FaceVectorField(m)) = D.bind_data(bcs, (; model.material.rho, model.material.nu,
    model.flow.U, Uf, model.turbulence.k), m)

# the wall velocity is read from the face values of U
function wall_production(tb; walls=(:bottom,), empty=(), Uwall=nothing, kw...)
    m, model = wf_model(tb; kw...)
    bcs = bind_patches((k=[n ∈ walls ? KWallFunction(n) : Zerogradient(n) for n ∈ SIDES],), m).k
    Uf = FaceVectorField(m)
    isnothing(Uwall) || initialise!(Uf, Uwall)
    s, ρP = Production(model.material.rho, ScalarField(m)), ScalarField(m)
    D.cell_sources!((s,), wf_data(m, model, (k=empty_on(bcs, empty),); Uf).k, m)
    ρP .= source_field(s)
    gather_cells(tb, m, ρP.values)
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
        correct_boundaries!(m, nutf, nut, wf_data(m, model, (nut=bcs,)).nut, 0.0);
        Array(nutf.values)[patch_faces(bcs[boundary_index(WF.boundaries, :bottom)])])
    nbcs = bind_patches((nut=[n === :bottom ? NutWallFunction(n) : Zerogradient(n) for n ∈ SIDES],), m).nut
    @test isempty(bottom_nut(empty_on(nbcs, (:bottom,))))
    @test any(>(0), bottom_nut(nbcs)) || isempty(patch_faces(nbcs[boundary_index(WF.boundaries, :bottom)]))
    # the mixing-length condition sets wall-cell nut, and exchanges it
    mbcs = bind_patches((nut=[n === :bottom ? NutMixingLengthWallFunction(n) : Zerogradient(n) for n ∈ SIDES],), m).nut
    cell_values!(m, nut, wf_data(m, model, (nut=mbcs,)).nut)
    is_distributed(TB) && @test check_ghosts(m, nut) == 0
end

# NEW SECTION: the eddy diffusivity of heat on every backend

if !is_distributed(TB)
    law = NutWallFunction(:bottom).value
    @testset "thermal log law: α_t = ν_t/Pr_t at Pr = Pr_t, no jump where it meets the sublayer (Pr = $Pr)" for Pr ∈ (0.02, 0.7, 7.0)
        α(y, Pr) = MP.alphat_wall(law, y, 1.0, Pr, 0.85)
        @test α(100.0, 0.85) ≈ MP.nut_wall(1.0, 100.0, law.kappa, law.E)/0.85 rtol=1e-12
        y = findfirst(y -> α(Float64(y), Pr) > 0, 1:5000)
        @test all(iszero, α.(range(0.0, y - 1.0; length=50), Pr)) && α(Float64(y), Pr) < 0.1/Pr
        @test α(100f0, Float32(Pr)) isa Float64 # of the law, set in the precision of the field at bind
    end
    @testset "the heat flux of a turbulent flow: ρ(ν/Pr + α_t), the wall by the thermal log law ($name)" for (name, case, coefficient, cp, wall) ∈ on_device((
            ("enthalpy", tb -> compressible(tb; iterations=3, turbulence=KOmega(), wallfn=true, material=IdealGas(cp=1005.0, gamma=1.4, nu=1e-6)), s -> s[:keff], 1, true),
            ("internal energy", tb -> compressible(tb; iterations=3, energy=InternalEnergy, turbulence=KOmega(), material=IdealGas(cp=1005.0, gamma=1.4, nu=1e-6)), s -> s[:keff], 1.4, false),
            ("total energy", tb -> godunov(tb; iterations=3, turbulence=KOmegaSST()), s -> s.algorithm.kappa_eff, 1005.0, true)), (1, 3))
        model, config, kw = case(TB)
        sim = run!(Simulation(model, config; kw...))
        host(f) = Array(f.values)
        XCALibre.ModelFramework.derived!(sim.algorithm)
        foreach(MP.diffusivity!, sim.algorithm.models)
        m = channel_mesh()
        k, nut, nu, ν = host(sim[:k]), host(sim[:nutf]), sim[:nuf].values, sim[:nuf].values
        αt = nut./0.85
        if wall
            f = patch(m, :bottom)
            y = [law.cmu^0.25*m.faces[f].delta*sqrt(k[m.boundary_cellsID[f]])/ν for f ∈ f]
            αt[f] = MP.alphat_wall.(Ref(law), y, ν, 0.7, 0.85)
            @test any(>(0), αt[f])
        end
        @test host(coefficient(sim)) ≈ cp.*host(sim[:rhof]).*(ν/0.7 .+ αt) rtol=1e-10
    end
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
    MP.bound!(m, phi)
    m, phi
end

@testset "bound! is a Jacobi update; ghosts take their owners' value" begin
    r = on_backend(tb -> gather_cells(tb, bounded(tb)...); rtol=1e-14)
    @test maxdiff(r, BND_REF) <= 1e-14*scale(r)
    if is_distributed(TB)
        m, phi = bounded(TB)
        @test check_ghosts(m, phi) == 0
    end
end

# NEW SECTION: face compressibility and viscosity models, serial (the acoustic rows of time.jl cover CPISO on MPI)
const TINY = test_mesh_2d(3, 3)
if !is_distributed(TB)
    @testset "face compressibility evaluates energy boundary values at the solver time" begin
        m = backend_mesh(TB, TINY)
        cp, gamma = 1005.0, 1.4
        R = cp*(1 - 1/gamma)
        Tw(t) = 300.0 + 10.0t
        for energy ∈ (SensibleEnthalpy(Tref=0.0), InternalEnergy(Tref=0.0))
            model = declare(Physics(flow=Compressible(), material=IdealGas(nu=1e-5, cp=cp, gamma=gamma),
                energy=energy, domain=m))
            w = [0.0, 0.0, 0.0]
            bcs = bind_patches((U=[Wall(n, w) for n ∈ SIDES], p=[Zerogradient(n) for n ∈ SIDES],
                he=[DirichletFunction(:left, (x, t, i) -> cp*(300.0 + 10.0t)), Zerogradient(:right), Zerogradient(:bottom),
                    Zerogradient(:top)]), m)
            initialise!(model.energy.T, 300.0)
            (; he, T) = model.energy
            he.values .= MP.energy.(Ref(model.energy.params), Ref(XCALibre.params(model.material)), T.values)
            Psif = FaceScalarField(m)
            MP.thermo_Psi!(model, Psif, 5.0, bcs)
            # internal energy reads the same functor value as cv*T
            T = energy isa SensibleEnthalpy ? Tw(5.0) : gamma*Tw(5.0)
            @test all(isapprox.(Array(Psif.values)[patch(TINY, :left)], 1/(R*T); rtol=1e-12))
        end
    end

    @testset "conditions of the temperature on the energy solved" begin
        energy(m) = MP.EnergyOf(m, IdealGas(nu=1e-5, cp=1000.0, gamma=1.25)) # cv = 800
        for (m, c) ∈ ((SensibleEnthalpy(Tref=300.0), 1000.0), (InternalEnergy(Tref=300.0), 800.0))
            on(bc) = MP.energy_condition(bc, energy(m)).value
            @test on(Dirichlet(:a, 310.0)) ≈ on(InletOutlet(:a, 310.0)) ≈ 10c
            @test on(DirichletFunction(:a, (x, t, i) -> 300.0 + t))(0, 4.0, 1) ≈ 4c
            @test on(Neumann(:a, 2.0)) ≈ 2c
            @test MP.energy_condition(FixedHeatFlux(:a, 5.0), energy(m)) == FixedHeatFlux(:a, 5.0)
            @test on(NeumannFunction(:a, (x, t, i) -> t))(0, 4.0, 1) ≈ 4c
            # 2T + 3∂T/∂n = 650 with T = 310, ∂T/∂n = 10
            r = on(Robin(:a; a=2.0, b=3.0, value=650.0))
            @test r.a*10c + r.b*10c ≈ r.value
            @test MP.energy_condition(Wall(:a), energy(m)) == Wall(:a) # adiabatic
        end
    end

    TB.name === :cpu && @testset "laws: values in the precision of their input, cryogenic fits" begin
        p = Polynomial(:T, (1, 2, 3))
        @test p(2.0) == 17.0 && p(2.0f0) isa Float32 && XCALibre.dependencies(p) == (:T,)
        t = Tabulated(:x, (0, 1, 3), (1, 2, 0))
        @test t.((-1.0, 0.5, 2.0, 4.0)) == (1.0, 1.5, 1.0, 0.0) && XCALibre.dependencies(t) == (:x,)
        @test_throws ArgumentError Tabulated(:T, (1, 0), (0, 1))
        c = MP.CRYOGENIC.steel.kappa
        @test cryogenic_properties(:steel).kappa(77.0) ≈ 10^sum(c[i]*log10(77.0)^(i - 1) for i ∈ eachindex(c)) rtol=1e-13
        @test_throws ArgumentError Newtonian(nu=p)
        @test_throws ArgumentError IdealGas(cp=p, gamma=1.4, nu=1e-5)
        gas = XCALibre.params(IdealGas(cp=Polynomial(:T, (950.0, 0.2)), R=287.0, nu=1e-5))
        for e ∈ (SensibleEnthalpy(Tref=288.15), InternalEnergy(Tref=288.15)), T ∈ (250.0, 600.0)
            he = MP.energy(e, gas, T)
            @test MP.temperature(e, gas, he, 300.0) ≈ T rtol=1e-14
            @test MP.compressibility(e, gas, he, 300.0) ≈ 1/(287.0T) rtol=1e-14
        end
        XCALibre.Testing.test_material(gas)
        XCALibre.Testing.test_material(ConductingSolid(; rho=2700.0, cryogenic_properties(:aluminium)...); T=(50.0, 250.0))
    end

    @testset "a constant cp given as a law: the law path of he, ψ, its Dirichlet values and the midpoint advance" begin
        gas = IdealGas(cp=Polynomial(:T, (1005.0,)), R=1005.0*(1 - 1/1.4), nu=1e-4)
        function fields(mat, energy, time_scheme)
            model, config, kw = compressible(TB; iterations=3, material=mat, energy, time_scheme)
            sim = run!(Simulation(model, config; kw...))
            [Array(sim[n].values) for n ∈ (:T, :p, :rho)]
        end
        for (e, ts) ∈ on_device(((SensibleEnthalpy, nothing), (SensibleEnthalpy, CrankNicolson()), (InternalEnergy, nothing)), 2)
            @test all(map((a, b) -> isapprox(a, b; rtol=1e-10), fields(gas, e, ts), fields(IdealGas(cp=1005.0, gamma=1.4,
                nu=1e-4), e, ts)))
        end
    end

    @testset "Sutherland viscosity; test_material" begin
        m = backend_mesh(TB, TINY)
        mu, Tr, S = 1.8e-5, 288.15, 110.4
        model = declare(Physics(flow=WeaklyCompressible(), material=IdealGas(mu=Sutherland(mu_ref=mu,
            T_ref=Tr, S=S), cp=1000.0, gamma=1.4), energy=SensibleEnthalpy(Tref=Tr), domain=m))
        initialise!(model.material.rho, 2.0)
        (; nu, nuf, rho) = model.material
        gas = XCALibre.ModelFramework.Bound(XCALibre.params(model.material), (; nu, nuf, rho, model.energy.T), m)
        for T ∈ (300.0, 150.0)
            initialise!(model.energy.T, T)
            XCALibre.ModelFramework.update!(gas)
            @test all(Array(model.material.nu.values) .≈ mu*(T/Tr)^1.5*(Tr + S)/(T + S)/2)
        end
        TB.name === :cpu && foreach(XCALibre.Testing.test_material, (XCALibre.params(model.material),
            MP.Newtonian(nu=1e-3), ConductingSolid(rho=8000.0, cp=500.0, kappa=16.0),
            ConductingSolid(rho=Polynomial(:T, (8000.0, -0.1)), cp=Tabulated(:T, (100, 400, 700), (400, 500, 550)),
                kappa=Polynomial(:T, (10.0, 0.02))), IdealGas(cp=1000.0, gamma=1.4, mu=1.8e-5), IdealGas(cp=1000.0, gamma=1.4, nu=Polynomial(:T, (1e-5, 1e-8)))))
        TB.name === :cpu && XCALibre.Testing.test_material(TwoPhaseMixture(tracked=:water, water=MP.Newtonian(mu=1e-3, rho=1000.0),
            air=MP.Newtonian(nu=1.5e-5, rho=1.2)); T=(0.0, 0.5, 1.0))
    end
end

# NEW SECTION: a law of T on every backend: steady slab, κ = 1 + T/2 between T = 1 and 2, whose Kirchhoff
# transform Θ = T + T²/4 is linear in x; the table through two points of the same line gives the same run
const SLAB = test_mesh_2d(16, 1; lengths=(1.0, 0.1))
slab_exact(x) = -2 + 2sqrt(1 + 1.25 + 1.75x)

function slab(tb, kappa)
    m = backend_mesh(tb, SLAB)
    model = Physics(material=ConductingSolid(; rho=1.0, cp=1.0, kappa), energy=Conduction(), domain=m)
    T = [n === :left ? Dirichlet(n, 1.0) : n === :right ? Dirichlet(n, 2.0) : Zerogradient(n) for n ∈ boundary_names(SLAB)]
    config = Configuration(solvers=(T=SolverSetup(solver=Cg(), preconditioner=Jacobi(),
            rtol=1e-12, atol=1e-15),),
        schemes=(T=Schemes(),), boundaries=(; T), initial=(T=1.5,))
    gather_cells(tb, m, run!(Simulation(model, config; time=run_time(iterations=30, tolerance=1e-12), output=nothing))[:T])
end

@testset "κ(T) slab: Kirchhoff solution, polynomial and table" begin
    T = on_backend(tb -> slab(tb, Polynomial(:T, (1.0, 0.5))); rtol=1e-10)
    @test maximum(abs, T .- slab_exact.(first.(SLAB.cells.centre))) < 3e-4 # second order: 2.1e-4, 5.4e-5 on 32 cells
    TB.name === :cpu && @test slab(TB, Tabulated(:T, (0.0, 4.0), (1.0, 3.0))) ≈ T rtol=1e-12
end

# an orthotropic κ on axes turned by 30°: T = 1 + x + 2y, linear, is the discrete solution on a uniform mesh with its
# values on every patch, the cross diffusion at interior and boundary faces included
const ORTHO = test_mesh_2d(6, 4; lengths=(1.0, 0.5))
function ortho_slab(tb)
    m = backend_mesh(tb, ORTHO)
    kappa = Orthotropic(5.0, 0.5, 1.0; axes=Cartesian((cos(π/6), sin(π/6), 0.0), (-sin(π/6), cos(π/6), 0.0)))
    model = Physics(material=ConductingSolid(; rho=1.0, cp=1.0, kappa), energy=Conduction(), domain=m)
    config = Configuration(solvers=(T=SolverSetup(solver=Cg(), preconditioner=Jacobi(),
            rtol=1e-12, atol=1e-15),), schemes=(T=Schemes(laplacian=Corrected()),),
        boundaries=(T=[DirichletFunction(n, (x, t, i) -> 1 + x[1] + 2x[2]) for n ∈ boundary_names(ORTHO)],), initial=(T=1.0,))
    gather_cells(tb, m, run!(Simulation(model, config; time=run_time(iterations=40, tolerance=1e-12), output=nothing))[:T])
end

@testset "orthotropic slab: a linear T is exact" begin
    T = on_backend(ortho_slab; rtol=1e-10)
    @test T ≈ [1 + c[1] + 2c[2] for c ∈ ORTHO.cells.centre] rtol=1e-10
end

TB.name === :cpu && @testset "orthotropic axes: the cylindrical tensor is symmetric with its values, on the axis too; evaluated in the input precision" begin
    o = Orthotropic(1.0, 2.0, 3.0; axes=Cylindrical((0, 0, 2), (1, 1, 0)))
    for x ∈ (SVector(2.0, 1.0, 0.5), SVector(1.0, 1.0, 0.0))
        K = o(x)
        @test K ≈ K' && sort(eigvals(Symmetric(K))) ≈ [1, 2, 3]
    end
    @test o(SVector(2.0, 1.0, 0.0))*SVector(1.0, 0, 0) ≈ SVector(1.0, 0, 0) # radial
    o2 = Orthotropic(1.0, 2.0, 3.0; axes=Cartesian((1, 1, 0), (-1, 1, 0)))
    @test o2(SVector{3,Float32}(1, 2, 3)) isa SMatrix{3,3,Float32} && o2.axes.e1 ≈ SVector(1, 1, 0)/sqrt(2)
    @test_throws r"orthogonal" Cartesian((1, 0, 0), (1, 1, 0))
end

# NEW SECTION: a rotating solid
# T = 1 + x + 2y with the heat source U⋅∇T = ω(2r_x - r_y) of the rotation about the axis: on a uniform mesh the
# discrete convection of this T is exact
const SPIN = test_mesh_2d(8, 8; lengths=(1.0, 1.0))
spin_exact(x) = 1 + x[1] + 2x[2]
function spinning(tb; omega=10.0)
    m = backend_mesh(tb, SPIN)
    q(x, t) = omega*(2(x[1] - 0.5) - (x[2] - 0.5))
    model = Physics(flow=PrescribedMotion(RigidRotation(omega, (0, 0, 1); origin=(0.5, 0.5, 0))),
        material=ConductingSolid(; rho=1.0, cp=1.0, kappa=1.0), energy=Conduction(), sources=(T=(q,),), domain=m)
    config = Configuration(solvers=(T=SolverSetup(solver=Bicgstab(),
            rtol=1e-12, atol=1e-15),), schemes=(T=Schemes(divergence=Linear()),),
        boundaries=(T=[DirichletFunction(n, (x, t, i) -> spin_exact(x)) for n ∈ boundary_names(SPIN)],), initial=(T=1.0,))
    gather_cells(tb, m, run!(Simulation(model, config; time=run_time(iterations=2, tolerance=1e-12), output=nothing))[:T])
end

@testset "rotating solid: a linear T convected by the prescribed flux is exact" begin
    T = on_backend(spinning; rtol=1e-10)
    @test T ≈ [spin_exact(c) for c ∈ SPIN.cells.centre] rtol=1e-10
end

# NEW SECTION: the feature layer on every backend
# every kind of feature against what it reads; pack! on the owned cells equals the serial matrix
const FEATURES = (:p, :U, :gradU, :nu, :wall_distance, :cell_volume, invariants(:gradU))
function packed(tb; location=AtCell())
    sim = run!(bound(incompressible(tb; iterations=2)))
    X = pack!(FeatureBuffer(sim.region, FEATURES; location))
    H = Array(X.data)
    sim, X, [gather_cells(tb, sim.region.domain, H[i, :]) for i ∈ axes(H, 1)]
end

@testset "FeatureBuffer: every feature kind, owned columns, the serial matrix" begin
    on_backend(tb -> last(packed(tb)); rtol=1e-12)
    sim, X, _ = packed(TB)
    r, m = sim.region, sim.region.domain
    @test size(X.data) == (length(X.labels), n_owned_cells(m)) && eltype(X.data) == value_type(m)
    @test X.labels == ["p", "Ux", "Uy", "Uz", ("gradU$c" for c ∈ fieldnames(TensorField))..., "nu", "wall_distance",
        "cell_volume", "S:S(gradU)", "W:W(gradU)"]
    U, G = sim[:U], XCALibre.Simulate.lookup(r, :gradU)
    own(v) = Array(owned(m, v))
    H = Array(X.data)
    @test H[1, :] == own(sim[:p].values) && H[2, :] == own(U.x.values) && H[6, :] == own(G.xy.values)
    @test all(==(value_type(m)(1e-5)), H[14, :]) && all(>(0), H[15, :]) && H[16, :] == own(m.cell_volume)
    g = [SMatrix{3,3}(map(k -> own(getfield(G, k).values)[i], (:xx, :yx, :zx, :xy, :yy, :zy, :xz, :yz, :zz))) for i ∈ axes(H, 2)]
    @test H[17, :] ≈ magsqr.(symm.(g)) && H[18, :] ≈ magsqr.(skew.(g))
    P = pack!(FeatureBuffer(r, (:p,); location=AtPatch(:right)))
    @test vec(Array(P.data)) == Array(sim[:p].values)[Array(m.boundary_cellsID)[D.patch_faces(r, :right)]]
    @test_throws "wall_distance" FeatureBuffer(r, (:nosuch,))
    @test_throws "not a tensor field" FeatureBuffer(r, (invariants(:p),))
    @test_throws "a name or invariants" FeatureBuffer(r, ("p",))
end

# the learned-model template on this backend: its own test_model (CPU cavity) at include, then on this backend's channel
const learned = Module(:learned_model_template)
learned_model() = learned.LearnedViscosity(learned.MixingLength(0.41), learned.FEATURES)
function learned_nut(tb)
    sim = run!(bound(incompressible(tb; iterations=2, models=(learned_model(),))))
    m, nut = sim.region.domain, sim[:nut_ml]
    is_distributed(tb) && @test check_ghosts(m, nut) == 0
    gather_cells(tb, m, nut.values)
end

@testset "learned model template: test_model and its inference on owned cells" begin
    Base.include(learned, pkgdir(XCALibre, "docs", "templates", "learned_model_template.jl"))
    test_model(learned_model(), () -> incompressible(TB; iterations=4, transient=true, models=(learned_model(),)))
    nut = on_backend(learned_nut; rtol=1e-12)
    @test all(isfinite, nut) && any(>(0), nut)
end

# NEW SECTION: host rows
if TB.name === :cpu
    # G1: after a rebuilt setup, a restored snapshot repeats the steps that followed it, bitwise
    @testset "every built-in model passes test_model" begin
        for t ∈ MODELS
            test_model(t, () -> (t isa AbstractLESModel ? les : incompressible)(TB; iterations=4, turbulence=t))
        end
        for e ∈ (SensibleEnthalpy, InternalEnergy)
            test_model(e(Tref=288.15), () -> compressible(TB; iterations=4, energy=e))
        end
        test_model(Conduction(), () -> conduction(TB; iterations=4, transient=true))
        test_model(TotalEnergy(), () -> godunov(TB; iterations=4))
    end

    @testset "every built-in source passes test_source" begin
        RF = XCALibre.ReferenceFrames
        frame = XCALibre.ModelPhysics.Frame(XCALibre.ModelPhysics.RigidRotation(2.0, (0, 0, 1), (0, 0, 0)), Float64)
        for (src, field, case) ∈ ((RF.Coriolis(nothing, frame.Ω, nothing), :U, nothing),
                (RF.RothalpyWork(nothing, frame), :T, () -> compressible(TB; iterations=4)))
            test_source(src; field, case)
        end
    end

    @testset "schedule independence: bound! and the MFaceBased limiter" begin
        n = length(BND_PHI)
        @test any(BND_PHI[i] < 0 && any(j -> BND_PHI[j] < 0, nbrs(BND, i)) for i ∈ 1:n)
        inplace = copy(BND_PHI)
        foreach(i -> inplace[i] = bound_cell(inplace, i), 1:n)
        @test inplace != BND_REF
        phi = ScalarField(BND)
        @test all(w -> (phi.values .= BND_PHI; with_launch(() -> MP.bound!(BND, phi), CPU(), w);
            phi.values == BND_REF), (1, 3, 16, n))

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
            with_launch(() -> limit!(g), CPU(), w)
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
        model = Physics(flow=Incompressible(), material=Newtonian(nu=LKE.nu), turbulence=turbulence,
            domain=LKEM)
        (; k, kl, ω) = LKE
        lke = turbulence isa KOmegaLKE
        boundaries = (
            U=[Dirichlet(:left, [LKE.U, 0.0, 0.0]), Zerogradient(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Extrapolated(:top)],
            p=[Zerogradient(:left), Dirichlet(:right, 0.0), Wall(:bottom), Extrapolated(:top)],
            k=[Dirichlet(:left, k), Zerogradient(:right), Dirichlet(:bottom, 0.0), Extrapolated(:top)],
            omega=[Dirichlet(:left, ω), Zerogradient(:right), OmegaWallFunction(:bottom), Extrapolated(:top)],
            nut=[Dirichlet(:left, k/ω), Extrapolated(:right), Dirichlet(:bottom, 0.0), Extrapolated(:top)],
            (lke ? (; kl=[Dirichlet(:left, kl), Zerogradient(:right), Dirichlet(:bottom, 0.0), Extrapolated(:top)]) : (;))...)
        schemes = (U=Schemes(divergence=LUST()), p=Schemes(gradient=Gauss()), k=Schemes(divergence=LUST()),
            omega=Schemes(divergence=LUST(), gradient=LeastSquares()), (lke ? (; kl=Schemes(divergence=LUST())) : (;))...)
        s(relax) = SolverSetup(solver=Bicgstab(), relax=relax, rtol=1e-2)
        solvers = (U=s(0.7), p=s(0.2), k=s(0.3), omega=s(0.3),
            (lke ? (; kl=s(0.3)) : (;))...)
        initial = (U=x -> SVector(LKE.U + LKE.a*x[1] + LKE.b*x[2], -LKE.a*x[2], 0.0), p=0.0, k, omega=ω, nut=k/ω,
            (lke ? (; kl) : (;))...)
        sim = Simulation(model, Configuration(; solvers, schemes, boundaries, initial); time=Steady(iterations=1),
            output=nothing)
        sim, only(m for m ∈ sim.algorithm.models if m.params isa typeof(turbulence))
    end

    @testset "∇ω uses the omega gradient scheme: KOmegaSST" begin
        _, rans = lke_setup(KOmegaSST())
        @test rans.∇ω isa Grad{LeastSquares} && rans.∇k isa Grad{Gauss}
    end

    @testset "KOmegaLKE: diffusivities, production double contraction, ∇ω scheme" begin
        _, rans = lke_setup(KOmegaLKE(Tu=0.01))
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
        wall, inlet = patch(LKEM, :bottom), patch(LKEM, :left)
        c = LKEM.boundary_cellsID[inlet]
        # the three diffusivities share one face buffer: each is checked right after its interpolation
        for (ν, boundary) ∈ ((rans.νk, nu .+ σk .* γ[c] .* k ./ ω), (rans.νω, nu .+ σω .* γ[c] .* k ./ ω),
                (rans.νkL, nu .+ σkL .* sqrt(kl) .* y[c]))
            interpolate!(ν)
            @test all(f -> ν.result.values[f] ≈ nu, wall) # k = kl = 0
            @test ν.result.values[inlet] ≈ boundary rtol=1e-12
        end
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
        U = VectorField(VWM); initialise!(VWM, U, (x, y, z) -> SVector(γ*y, 0.0, 0.0))
        bcs = XCALibre.Discretise.specialise(bind_patches((U=[Zerogradient(:left), Zerogradient(:right), walls...],), VWM).U, U, VWM)
        gradU = Grad(U; mesh=VWM, bcs=Prefilled())
        foreach(i -> gradU.result[i] = SMatrix{3,3}(0, 0, 0, γ, 0, 0, 0, 0, 0), eachindex(VWM.cells))
        Uf = FaceVectorField(VWM)
        interpolate!(VWM, Uf, U)
        correct_boundaries!(VWM, Uf, U, bcs, 0.0)
        muf = FaceScalarField(VWM); muf.values .= μ
        muc = ScalarField(VWM); muc.values .= μ
        mdotf = FaceScalarField(VWM); mdotf.values .= updown .* sign.(getindex.(VWM.face_normal, 2))
        work, diss = ScalarField(VWM), ScalarField(VWM)
        stress = Operator(muf, U, -1, Laplacian{Linear}(), (XCALibre.Discretise.TransposeStress(gradU, muc.values),))
        MP.viscous_work!(VWM, work, stress, gradU, Uf, mdotf, bcs, 0.0)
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
        phi = ScalarField(mesh); phi.values .= 0.5 .+ 0.4sin.(1:length(cells))
        mdotf = FaceScalarField(mesh); mdotf.values .= cos.(3.0 .* (1:length(faces)))
        nb = length(mesh.boundary_cellsID)
        internal = nb+1:length(faces)
        upwind(f) = phi.values[faces[f].ownerCells[mdotf.values[f] >= 0 ? 1 : 2]]
        linear(f) = faces[f].weight*phi.values[faces[f].ownerCells[1]] + (1 - faces[f].weight)*phi.values[faces[f].ownerCells[2]]
        for (S, val) ∈ ((Upwind(), upwind), (Bounded(Upwind()), upwind), (Linear(), linear), (LUST(), f -> 0.75linear(f) + 0.25upwind(f)))
            phif = FaceScalarField(mesh); phif.values .= -1
            MP.kinetic_face!(mesh, phif, phi, phi, nothing, mdotf, S)
            @test all(==(-1), phif.values[1:nb]) # boundary faces untouched
            @test all(f -> phif.values[f] ≈ val(f), internal)
            S isa Bounded && continue
            term = Divergence(S, mdotf, phi)
            @test all(internal) do f
                o, n = faces[f].ownerCells
                ac, an, _ = XCALibre.Discretise.face_coeffs(term, XCALibre.Discretise.OrientedFace(faces, cells, f, Int8(1)), o, n, mesh.face_gDiff)
                mdotf.values[f]*phif.values[f] ≈ ac*phi.values[o] + an*phi.values[n]
            end
        end
        phif, phiu = FaceScalarField(mesh), FaceScalarField(mesh)
        MP.kinetic_face!(mesh, phif, phi, phi, nothing, mdotf, Upwind())
        interpolate!(mesh, phiu, phi, Upwind(), mdotf)
        @test phif.values[internal] == phiu.values[internal]
    end

    # uniform quads: the face value of a linear K is exact where the upwind cell is interior; with h + K uniform the
    # assembled h face value and K add up to it, with a gradient limiter too
    @testset "second-order kinetic-energy face value" begin
        mesh = test_mesh_2d(12, 10)
        (; cells, faces, boundary_cellsID) = mesh
        bcs = bind_patches((T=[Zerogradient(n) for n ∈ SIDES],), mesh)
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
            g = MP.total_enthalpy_grad(Schemes(divergence=s, limiter=lim), he, K, mesh, nothing, bcs.T)
            MP.kinetic_face!(mesh, Kf, K, he, g, mdotf, s)
            Kf, he, g
        end
        for s ∈ (LinearUpwind(), Limited(LinearUpwind()), Upwind())
            Kf, _, _ = kface(s, NoLimiter(), c -> a⋅c + 2)
            @test all(==(-1), Kf.values[1:nb])
            @test isapprox(Kf.values[inner], [a⋅faces[f].centre + 2 for f ∈ inner]; rtol=sqrt(eps())) == (s !== Upwind())
        end
        for s ∈ (LinearUpwind(), Limited(LinearUpwind()), LUSTLU(), Limited(LUST())), lim ∈ (NoLimiter(), CellBased())
            Kf, he, g = kface(s, lim, c -> 2 + 100sum(abs2, c - x0))
            @test maximum(f -> abs(hface(s, he, g, f) + Kf.values[f] - 5), inner) < 100eps()
        end
    end

    # K crosses a periodic seam as h does: with h + K uniform, ∇h + ∇K = 0 in every cell (K was zero-gradient there)
    @testset "kinetic-energy gradient across a periodic seam" begin
        mesh = connect(test_mesh_2d(12, 10), [(:left, :right)])
        bcs = bind_patches((T=[Periodic(:left, :right), Zerogradient(:bottom), Zerogradient(:top)],), mesh)
        K = ScalarField(mesh); K.values .= [2 + 100sum(abs2, c - SVector(0.05, 0.6, 0.0)) for c ∈ mesh.cells.centre]
        he = ScalarField(mesh); he.values .= 5 .- K.values
        g = MP.total_enthalpy_grad(Schemes(divergence=LinearUpwind()), he, K, mesh, nothing, bcs.T)
        MP.grad!(g)
        @test maximum(i -> norm(g.h[i] + g.K[i]), eachindex(mesh.cells)) < 1e-10
    end

    # steady inviscid adiabatic flow keeps T0 = T + |U|²/(2cp) through the oblique shock of a Mach 2 corner
    @testset "total temperature through a compression corner" begin
        mesh = UNV2D_mesh(pkgdir(XCALibre, "examples/0_GRIDS/compression_corner_2d_32_64_SF4.unv"), scale=0.001)
        gamma, cp, T, p = 1.4, 1005.0, 1000.0, 1e5
        Umag = 2sqrt(gamma*cp*(1 - 1/gamma)*T)
        U = [Umag, 0.0, 0.0]
        model = Physics(flow=Compressible(), material=IdealGas(nu=0.0, cp=cp, gamma=gamma),
            energy=SensibleEnthalpy(Tref=0.0, T_limits=(800.0, 3000.0)), domain=mesh)
        boundaries = (U=[Dirichlet(:inlet, U), Zerogradient(:outlet), Zerogradient(:top), Slip(:wall)],
            p=[Dirichlet(:inlet, p), Zerogradient(:outlet), Zerogradient(:top), Zerogradient(:wall)],
            T=[Dirichlet(:inlet, T), Zerogradient(:outlet), Zerogradient(:top), Zerogradient(:wall)])
        s(relax) = SolverSetup(; solver=Bicgstab(), relax, rtol=0.0, atol=1e-2)
        solvers = (U=s(0.7), p=s(0.3), T=s(0.3))
        schemes = (U=Schemes(divergence=Upwind()), p=Schemes(divergence=Upwind()),
            T=Schemes(divergence=LinearUpwind(), limiter=CellBased()))
        config = Configuration(; algorithm=CSIMPLE(p_limits=(0.5p, 5p)), solvers, schemes, boundaries, initial=(U=U, p=p, T=T))
        sim = run!(Simulation(model, config; time=run_time(iterations=700, tolerance=1e-10), output=nothing))
        Uc, Tc = sim[:U], sim[:T]
        T0 = @. Tc.values + (Uc.x.values^2 + Uc.y.values^2)/(2cp)
        @test last(sim.log.p.initial_residual) < 1e-6
        @test maximum(Tc.values) > 1.25T # the shock is there
        @test maximum(abs, T0 ./ (T + Umag^2/(2cp)) .- 1) < 1e-4 # upwind K: 3e-2 to 5e-2; h and K limited apart: 5e-3
    end

    # NEW SECTION: film
    # inclined plate, h and U fixed at the inlet, σ = 0: main fef95b73 gave max|Δh|/h_N = 1.06e-3, max|ΔUx|/U_N = 5.5e-4
    # between Δt = 5e-5 and 6e-4; 2e-4 and 6e-4 differ by 3.9e-5 in h
    function film_run(dt; tend=0.5, σ=0.0, nx=50)
        mesh = test_mesh_2d(nx, 4; lengths=(0.05, 0.004))
        nu, rho, g, ϕ = 0.001003/998.2, 998.2, 9.81, 30
        hN = (3nu*(25.53e-5/0.51)/(g*sind(ϕ)))^(1/3)
        UN = 25.53e-5/0.51/hN
        model = Physics(flow=EFM(sigma=σ, beta=1, theta_m=75, gravity=(g*sind(ϕ), 0.0, -g*cosd(ϕ))),
            material=Newtonian(nu=nu, rho=rho), domain=mesh)
        ex = (Extrapolated(:right), Extrapolated(:bottom), Extrapolated(:top))
        s() = SolverSetup(solver=Bicgstab(), rtol=0.0, atol=1e-12)
        config = Configuration(solvers=(U=s(), h=s()), schemes=(U=Schemes(divergence=Upwind()), h=Schemes(divergence=LUST())),
            boundaries=(U=[Dirichlet(:left, [UN/1.5, 0.0, 0.0]), ex...], h=[Dirichlet(:left, 1.5hN), ex...]),
            initial=(U=[UN, 0.0, 0.0], h=hN))
        sim = run!(Simulation(model, config; time=Transient(; dt, iterations=round(Int, tend/dt)), output=nothing))
        sim[:h].values./hN, sim[:U].x.values./UN
    end

    @testset "film steady state independent of Δt; σ = 0 survives a localised initial residual" begin
        (h1, u1), (h2, u2) = film_run(2e-4), film_run(6e-4)
        @test all(isfinite, h1) && all(isfinite, h2)
        @test maximum(abs.(h1 .- h2)) < 2e-4 && maximum(abs.(u1 .- u2)) < 1e-5
        # the uniform start is a discrete steady state away from the inlet: BiCGStab broke down (NaN)
        (h0, u0), (h3, u3) = film_run(2.5e-5; tend=5e-5, nx=100), film_run(2.5e-5; tend=5e-5, nx=100, σ=1e-12)
        @test all(isfinite, h0) && all(isfinite, u0)
        @test maximum(abs.(h0 .- h3)) < 1e-9 && maximum(abs.(u0 .- u3)) < 1e-9
    end

    # NEW SECTION: mixture slip velocity
    @testset "mixture: TwoPhaseMixture ρ and μ-weighted ν, Schiller-Naumann terminal slip" begin
        mesh = test_mesh_2d(4, 4)
        MF = XCALibre.ModelFramework
        mix = TwoPhaseMixture(tracked=:water, water=Newtonian(mu=1e-3, rho=1000.0), air=Newtonian(nu=1.5e-5, rho=1.2))
        alpha, alphaf = ScalarField(mesh), FaceScalarField(mesh)
        m = MF.Bound(mix, merge(getfield(MF.Declared(mix, mesh), :fields), (; alpha, alphaf)), mesh)
        for a ∈ (0.0, 0.25, 1.0)
            alpha.values .= a; alphaf.values .= 1 - a
            MF.update!(m)
            ρ(a) = 1000a + 1.2(1 - a)
            @test all(m.rho.values .≈ ρ(a)) && all(m.rhof.values .≈ ρ(1 - a))
            @test all(m.nu.values .≈ (1e-3a + 1.8e-5(1 - a))/ρ(a))
        end
        DUmDt = VectorField(mesh)
        rho_d, rho_c, mu_c, d, g = 2500.0, 1000.0, 1e-3, 2e-4, 9.81
        tau = rho_d*d^2/(18mu_c)
        u = tau*(rho_d - rho_c)/rho_d*g # dilute limit: rho_m = rho_c; fixed point of the Schiller-Naumann drag
        for _ ∈ 1:500
            Re = rho_c*u*d/mu_c
            u = tau/max(Re < 1000 ? 1 + 0.15Re^0.687 : 0.0183Re, 1.0)*(rho_d - rho_c)/rho_d*g
        end
        rho, Ur = ScalarField(mesh), VectorField(mesh)
        initialise!(alpha, 1 - 1e-3)
        rho.values .= (1 - 1e-3)*rho_c + 1e-3*rho_d
        c(x) = ConstantScalar(x)
        for _ ∈ 1:200 # Picard
            XCALibre.Solvers.drift_velocity!(Ur, alpha, rho, SVector(0.0, -g, 0.0), DUmDt, c(rho_c), c(rho_d), c(mu_c), d, c(tau))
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

    # published saturation values of nitrogen at 1 bar (Span et al. 2000)
    @testset "TwoPhaseMixture of a real fluid at saturation" begin
        r = HelmholtzEnergy(name=N2())(77.244, 1e5)
        near(x, y; rtol=1e-2) = all(isapprox.(x, y; rtol))
        @test near(r.T_sat, 77.244; rtol=1e-4) && near(r.L_vap, 199.3e3)
        @test near(r.cp, (2041.5, 1122.0)) && near(r.cv, (1084.0, 770.0)) && near(r.beta[1], 5.63e-3)
        m = TwoPhaseMixture(N2(); p=1e5)
        @test near((m.phases.liquid.rho, m.phases.vapour.rho, m.sigma), (806.6, 4.556, 8.9e-3)) && isapprox(m.phases.liquid.cp, r.cp[1]; rtol=1e-4)
        @test_throws "no saturation" TwoPhaseMixture(N2(); p=4e6)
    end

    # NEW SECTION: contracts over every registered turbulence model
    model_name(m) = nameof(typeof(m))
    @testset "the model table covers every registered RANS and LES model" begin
        @test Set(nameof.([subtypes(AbstractRANSModel); subtypes(AbstractLESModel)])) == Set(model_name.(MODELS))
    end

    @testset "LES models refuse a steady run" begin
        mesh = test_mesh_2d(3, 3)
        checked(time, turbulence) = XCALibre.check_physics(Physics(; flow=Incompressible(),
            material=Newtonian(nu=1e-3), turbulence, domain=mesh), time)
        for les ∈ filter(m -> m isa AbstractLESModel, MODELS)
            @test_throws ArgumentError checked(Steady(iterations=1), les)
            @test checked(Transient(dt=1.0, iterations=1), les) === nothing
        end
        @test checked(Steady(iterations=1), Laminar()) === nothing
    end

    # Float64 literals or coefficients would promote Float32 arithmetic
    @testset "turbulence keeps the mesh float type" begin
        mesh32 = test_mesh_2d(10, 8; jitter=0.15, float_type=Float32)
        for m ∈ MODELS
            @testset "$(model_name(m)) coefficients" begin
                p = XCALibre.ModelFramework.Declared(m, mesh32).params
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
        @test (@inferred MP.y_plus(k, nu, y, cmu)) isa Float32
        @test (@inferred MP.ω_log(k, y, cmu, kappa)) isa Float32
        @test (@inferred MP.nut_wall(nu, 30f0, kappa, E)) isa Float32
        @test MP.y_plus(1e-2, 1e-5, 1e-3, 0.09) == 0.09^0.25*1e-3*sqrt(1e-2)/1e-5
    end
end

