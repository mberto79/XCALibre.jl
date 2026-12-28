# Operators and equations: convection sources, viscous stress and node values on every backend (equal to serial at
# round-off); matrices against hand values, scheme identities, stress exactness, boundary gradients, Equation and
# Bindings checks, exact and periodic node values on the CPU.
include(joinpath(@__DIR__, "common.jl"))
using XCALibre.ModelFramework: ModelEquation, ScalarEquation, VectorEquation, XDir, YDir, ZDir, get_sparse_fields
using XCALibre.Discretise: discretise!, apply_boundary_conditions!
using Base.CoreLogging: with_logger, NullLogger
const D = XCALibre.Discretise
const TI = XCALibre.TimeIntegration
const EQ = XCALibre.Equations
const MP = XCALibre.ModelPhysics


# face flux u(x_f)⋅n A on a host, GPU or distributed mesh
face_flux!(mdotf, m, u) = copyto!(mdotf.values,
    [u(c)⋅n*a for (c, n, a) ∈ zip(Array(m.face_centre), Array(m.face_normal), Array(m.face_area))])
face_flux(m, u) = (f = FaceScalarField(m); face_flux!(f, m, u); f)

# row-wise A x - b over the assembled sparse matrix, on the host
function residual(A, x, b)
    nz, col, rp = map(Array, get_sparse_fields(A))
    x, b = Array(x), Array(b)
    [sum(nz[k]*x[col[k]] for k ∈ rp[i]:rp[i+1]-1) - b[i] for i ∈ 1:length(rp)-1]
end
function dense(A)
    nz, col, rp = get_sparse_fields(A)
    M = zeros(length(rp) - 1, length(rp) - 1)
    for i ∈ axes(M, 1), k ∈ rp[i]:rp[i+1]-1
        M[i, col[k]] += nz[k]
    end
    M
end
interior(mesh) = setdiff(eachindex(mesh.cells), mesh.boundary_cellsID)
cells(v) = [v[i] for i ∈ 1:length(v)] # values of a lazy field

const SECOND = (LinearUpwind(), Limited(LinearUpwind()), LUSTDC(), LUSTLU())
const TRI = test_mesh_2d(10, 8; jitter=0.2, cells=:tri)
const QUAD = test_mesh_2d(12, 10; jitter=0.15) # face weights ≠ 1/2
const QUADP = connect(QUAD, [(:bottom, :top)]) # QUAD periodic bottom-top
uflow(c) = SVector(0.4 + sin(3c[1])*cos(5c[2]), 0.6, 0.0) # both flux signs: upwind cell on either side of a processor face
φwave(x, y, z) = cos(3.5x)*sin(5.5y)
Uwave(x, y, z) = SVector(sin(4x)*cos(6y) + 3y, x*y, 0.0)
νwave(x, y, z) = 1 + 3x + 5y^2

# NEW SECTION: convection sources on every backend
# limited gradients of non-linear fields: ghost-cell gradients are wrong until discretise! exchanges them
function convection(tb, scheme, vector)
    m = backend_mesh(tb, TRI)
    mdotf = face_flux(m, uflow)
    if vector
        U = VectorField(m); initialise!(m, U, Uwave)
        bcs = bind_patches((U=[Dirichlet(:left, [1.0, 0.0, 0.0]), Zerogradient(:right), Wall(:bottom, [0.0, 0.0, 0.0]),
            Symmetry(:top)],), m).U
        g = Grad(U; mesh=m, limiter=CellBased(), bcs); grad!(g)
        eqn = ModelEquation(Divergence(scheme, mdotf, U, g.result) == Source(VectorField(m)), VectorEquation(m))
        discretise!(m, eqn, (U,))
        [SVector(x, y) for (x, y) ∈ zip(gather_cells(tb, m, eqn.equation.bx), gather_cells(tb, m, eqn.equation.by))]
    else
        φ = ScalarField(m); initialise!(m, φ, φwave)
        bcs = bind_patches((phi=[Dirichlet(:left, 1.0), Zerogradient(:right), Zerogradient(:bottom), Neumann(:top, 0.5)],), m).phi
        g = Grad(φ; mesh=m, limiter=CellBased(), bcs); grad!(g)
        eqn = ModelEquation(Divergence(scheme, mdotf, φ, g.result) - Laplacian{Linear}(ConstantScalar(0.01), φ) == Source(ScalarField(m)), ScalarEquation(m))
        discretise!(m, eqn, (φ,))
        apply_boundary_conditions!(m, eqn, bcs, nothing, 0.0)
        r = residual(eqn.equation.A, φ.values, eqn.equation.b)
        [SVector(b, r) for (b, r) ∈ zip(gather_cells(tb, m, eqn.equation.b), gather_cells(tb, m, r))]
    end
end

@testset "convection sources: $scheme" for scheme ∈ SECOND
    for vector ∈ (false, true)
        r = on_backend(tb -> convection(tb, scheme, vector); rtol=1e-12)
        @test all(v -> all(isfinite, v), r) && scale(r) > 0
    end
end

# NEW SECTION: the residual of an equation without its matrix
# every scheme with every kind of law, periodic pairs, corrected diffusion, implicit and explicit sources
const RESIDUAL_ROWS = [("scalar, $s", s, false, false) for s ∈ (Bounded(LinearUpwind()), Upwind(), Linear(), LUST(), SECOND..., Bounded(Linear()), Bounded(LUSTDC()))]
push!(RESIDUAL_ROWS, ("scalar, every term explicit", Bounded(LinearUpwind()), false, true),
    ("vector with the viscous stress, every term explicit", Bounded(LUST()), true, true),
    ("vector with the viscous stress, Linear", Linear(), true, false), ("vector with the viscous stress, bounded",
    Bounded(LinearUpwind()), true, false))

# (residual!, A φ - b of the assembled and boundary rows) per cell and component
function residual_and_rows(tb, scheme, vector, explicit)
    m = backend_mesh(tb, QUAD; periodic_patches=vector ? () : [(:bottom, :top)])
    ϕ = face_flux(m, uflow)
    Γ = FaceScalarField(m); face_flux!(Γ, m, c -> SVector(0.0, 0.0, 0.0)); Γ.values .+= 0.3
    laws = vector ? [Dirichlet(:left, [1.0, 0.5, 0.0]), Outlet(:right), Symmetry(:top), Wall(:bottom, [0.2, 0.0, 0.0])] :
        [Robin(:left; a=1.0, b=0.3, value=1.5), Neumann(:right, 0.7), Periodic(:bottom, :top)]
    bcs = bind_patches((φ=laws,), m).φ
    φ = vector ? VectorField(m) : ScalarField(m)
    initialise!(m, φ, vector ? Uwave : φwave)
    D, S = ScalarField(m), zero(φ)
    initialise!(m, D, νwave); initialise!(m, S, vector ? Uwave : φwave)
    diffusion = vector ? ViscousStress(Γ, φ) : Laplacian(Γ, φ)
    space = Divergence(ϕ, φ) - diffusion + Si(D, φ)
    e = Equation(Time(φ) + (explicit ? Explicit(space) : space) == Source(S); name=:φ, mesh=m, bcs, relaxation=nothing,
        schemes=Schemes(divergence=scheme, laplacian=Corrected(), gradient=Gauss()), time=SteadyState(),
        solver=SolverSetup(solver=Bicgstab()))
    exchange!(m, φ)
    R = residual!(zero(φ), e)
    function rows(x, dir)
        assemble!(e)
        apply_boundary_conditions!(m, e.eqn, e.bcs, dir, 0.0)
        r, a, aN, b = ScalarField(m), diagonal(e), neighbour_sum(e, x), vector ? getfield(e.eqn.equation, (:bx, :by)[dir.value]) : rhs(e)
        foreach_cell(i -> (@inbounds r[i] = a[i]*x[i] + aN[i] - b[i]; nothing), r)
        gather_cells(tb, m, r.values)
    end
    vector ? (map(x -> gather_cells(tb, m, x.values), (R.x, R.y)), (rows(φ.x, XDir()), rows(φ.y, YDir()))) :
        ((gather_cells(tb, m, R.values),), (rows(φ, nothing),))
end

@testset "residual! is A φ - b of the assembled rows: $name" for (name, row...) ∈ on_device(RESIDUAL_ROWS, (1, lastindex(RESIDUAL_ROWS)))
    R, rows = residual_and_rows(TB, row...)
    foreach((r, a) -> (@test r ≈ a rtol=1e-12), R, rows)
    on_backend(tb -> residual_and_rows(tb, row...)[1][1]; rtol=1e-12)
end

# NEW SECTION: a system of two unknowns
# -ν∇²u + ∂p/∂x = fu, ∂u/∂x - ε∇²p + p = fp: the pressure-velocity saddle point with its stabilisation
const uex, pex = (x, y, z) -> 1 + 2x - y, (x, y, z) -> 2 - 3x + 0.5y
function saddle(tb, mesh; solver=Gmres(), viscosity=0.05, itmax=1000)
    m = backend_mesh(tb, mesh)
    u, p, fu, fp = ntuple(_ -> ScalarField(m), 4)
    fill!(fu.values, -3.0); initialise!(m, fp, (x...) -> 2 + pex(x...))
    ν, ε, Sx = FaceScalarField(m), FaceScalarField(m), face_flux(m, c -> SVector(1.0, 0.0, 0.0))
    fill!(ν.values, viscosity); fill!(ε.values, 0.02)
    at(f) = (x, t, i) -> f(x...)
    boundaries = bind_patches((u=patch_bcs(mesh, n -> DirichletFunction(n, at(uex))),
        p=[Neumann(:left, 3.0), Neumann(:right, -3.0), DirichletFunction(:bottom, at(pex)), DirichletFunction(:top, at(pex))]), m)
    schemes = (u=Schemes(divergence=Linear()), p=Schemes(divergence=Linear()))
    bindings = Bindings(; mesh=m, schemes, boundaries, fields=(; u, p))
    setup = SolverSetup(; preconditioner=Jacobi(), solver, rtol=1e-13, atol=1e-13, itmax)
    eqkw(name) = (; name, mesh=m, bcs=boundaries[name], schemes=schemes[name], solver=setup, bindings, relaxation=nothing)
    u_eqn = Equation(-Laplacian(ν, u) + Implicit(Divergence(Sx, p)) == Source(fu); eqkw(:u)...)
    p_eqn = Equation(-Laplacian(ε, p) + Si(ConstantScalar(1.0), p) + Implicit(Divergence(Sx, u)) == Source(fp); eqkw(:p)..., storage=u_eqn)
    (; m, u, p, ν, u_eqn, p_eqn, setup)
end

@testset "System: $name" for (name, mesh, solver) ∈ on_device((("linear u and p exactly in one solve", test_mesh_2d(12, 10), Gmres()),
        ("distorted cells, both residuals vanish", QUAD, Bicgstab()), ("triangles, both residuals vanish", TRI, Gmres())), (1,))
    function solved(tb)
        (; m, u, p, u_eqn, p_eqn, setup) = saddle(tb, mesh; solver)
        system = System(u_eqn, p_eqn; solver=setup)
        foreach(_ -> solve!(system), 1:(name[1] == 'l' ? 1 : 40)) # the corrections of distorted cells are explicit
        R = map(e -> gather_cells(tb, m, residual!(ScalarField(m), e).values), (u_eqn, p_eqn))
        gather_cells(tb, m, u.values), gather_cells(tb, m, p.values), R, solve!(system)
    end
    u, p, R, stats = solved(TB)
    @test maximum(maximum.(abs, R)) < 1e-11
    name[1] == 'l' && @test maximum(abs, u .- [uex(c.centre...) for c ∈ mesh.cells]) + maximum(abs, p .- [pex(c.centre...) for c ∈ mesh.cells]) < 1e-9
    @test stats.p.converged && stats.p.final_residual < 1e-9
    on_backend(tb -> solved(tb)[1:2]; rtol=1e-9)
end

# three iterations from zero, so the iterate still carries the preconditioner
@testset "System: a new matrix reaches its preconditioner" begin
    bound(; kw...) = (c = saddle(TB, test_mesh_2d(12, 10); itmax=3, kw...); (; c..., system=System(c.u_eqn, c.p_eqn; solver=c.setup)))
    three((; m, u, p, system)) = (foreach(φ -> fill!(φ.values, 0), (u, p)); solve!(system); map(φ -> gather_cells(TB, m, φ.values), (u, p)))
    with_logger(NullLogger()) do
        used = bound()
        three(used)
        fill!(used.ν.values, 5.0)
        x = three(used)
        @test isequal(x, three(bound(viscosity=5.0)))
    end
end

# NEW SECTION: explicit viscous stress and viscous work on every backend
inflow(x, t, i) = SVector{3}((1 + t)*4x[2]*(1 - x[2]), 0.1*t*x[2], 0.0)
zero_wall(x, t, i) = SVector{3}(0.0, 0.0, 0.0)

# ∇·(μ dev2((∇U)ᵀ)) per cell from the explicit face fluxes of a ViscousStress term: the right-hand side of the bound
# -Laplacian(μ, U) with and without its TransposeStress part, boundary conditions applied, over the cell volume
function stress_source(mu, gradU, BCs, t; cell=nothing)
    U = gradU.field
    m = gradU.mesh
    rhs(parts) = begin
        eqn = ModelEquation(Operator(mu, U, -1, Laplacian{Linear}(), parts) == Source(VectorField(m)), VectorEquation(m))
        discretise!(m, eqn, (U,))
        map(((XDir(), :bx), (YDir(), :by), (ZDir(), :bz))) do (dir, b)
            XCALibre.Multithread.unstash!(eqn.equation.assembled, XCALibre.ModelFramework._nzval(eqn.equation.A))
            apply_boundary_conditions!(m, eqn, BCs, dir, t)
            copy(getproperty(eqn.equation, b))
        end
    end
    with, without = rhs((D.TransposeStress(gradU, cell),)), rhs(())
    s = VectorField(m)
    foreach((c, a, b) -> (c.values .= (a .- b)./m.cells.volume), (s.x, s.y, s.z), with, without)
    s
end

# the momentum stress term on face viscosity μf, transpose stress on the cell viscosity μc, as viscous work reads it
# the work of the bound stress, the velocity upwind of mdotf
function viscous_work!(w, stress, ∇U, mdotf)
    Uf = FaceView(∇U.field, Upwind(); ∇U.mesh, ∇U.clock, ∇U.bcs, flux=mdotf)
    Φ = XCALibre.ModelPhysics.viscous_work(Uf, stress, ∇U)
    interpolate!(Uf); div!(Φ)
    copyto!(w, Φ.result)
end
work_stress(μf, μc, gradU) = Operator(μf, gradU.field, -1, Laplacian{Linear}(), (D.TransposeStress(gradU, μc.values),))

# ∇·(ν dev2((∇U)ᵀ)) with face and cell viscosity, and the viscous work; ∇U from grad! (ghost gradients exchanged)
function stress(tb, mesh, sides; t=0.5, inlet=DirichletFunction(:left, inflow), outlet=Outlet(:right), periodic=false)
    m = backend_mesh(tb, mesh; periodic_patches=periodic ? [(:bottom, :top)] : ())
    sides = periodic ? (Periodic(:bottom, :top),) : sides
    BCs = bind_patches((U=[inlet, outlet, sides...],), m).U
    U, nuc = VectorField(m), ScalarField(m)
    initialise!(m, U, Uwave); initialise!(m, nuc, νwave)
    nuf = FaceScalarField(m); copyto!(nuf.values, [νwave(c...) for c ∈ Array(m.face_centre)])
    mdotf = face_flux(m, c -> SVector(1.0, 1.0, 0.0))
    Uf = FaceVectorField(m)
    gradU = Grad(U; mesh=m, bcs=BCs, buffer=Uf, clock=Clock(Float64; time=t)); grad!(gradU)
    s = stress_source(nuf, gradU, BCs, t)
    sc = stress_source(nuf, gradU, BCs, t; cell=XCALibre.ModelPhysics.cell_nueff(nuc, nothing))
    w = ScalarField(m)
    viscous_work!(w, work_stress(nuf, nuc, gradU), gradU, mdotf)
    host_cells(tb, m, s), host_cells(tb, m, sc), host_cells(tb, m, w)
end
const ROTATING = (DirichletFunction(:bottom, zero_wall), RotatingWall(:top; origin=[0.5, 0.5, 0.0], axis=[0.0, 0.0, 1.0], rpm=30.0))

@testset "viscous stress and work: DirichletFunction, Outlet, RotatingWall; periodic" begin
    for periodic ∈ (false, true)
        r = on_backend(tb -> stress(tb, QUAD, ROTATING; periodic); rtol=1e-12)
        @test all(x -> all(v -> all(isfinite, v), x), r) && all(x -> scale(x) > 0, r)
    end
end

# NEW SECTION: node values on every backend
# on 2 ranks the top-left quadrant is rank 0's: its inner corner node touches a cell of rank 1 that is no ghost of rank 0
const NODES = test_mesh_2d(8, 6; jitter=0.15)
function node_values(tb; periodic_patches=())
    m = if is_distributed(tb) && isempty(periodic_patches)
        n = XCALibre.Distribute.MPI.Comm_size(tb.comm) # four ranks take a quadrant each
        parts = [min(n, 1 + (c[1] > 0.5) + 2(c[2] < 0.5)) for c ∈ NODES.cell_centre]
        XCALibre.Distribute.extract_subdomain(NODES, parts, XCALibre.Distribute.MPI.Comm_rank(tb.comm) + 1; comm=tb.comm)
    else
        backend_mesh(tb, NODES; periodic_patches)
    end
    U = VectorField(m)
    copyto!(U.x.values, [φwave(c...) for c ∈ Array(m.cell_centre)])
    copyto!(U.y.values, [νwave(c...) for c ∈ Array(m.cell_centre)])
    v = NodeView(U; mesh=m)
    interpolate!(v)
    # (coordinates, value) of each node of an owned cell, over the ranks; every rank holding a node gives one value
    nodes = unique(Array(m.cell_nodes)[j] for c ∈ Array(m.cell_nodes_range)[1:n_owned_cells(m)] for j ∈ c)
    x, vx, vy = Array(m.node_coords), Array(v.result.x.values), Array(v.result.y.values)
    mine = [(x[n], SVector(vx[n], vy[n])) for n ∈ nodes]
    MPI = XCALibre.Distribute.MPI
    got = is_distributed(tb) ? reduce(vcat, MPI.bcast(MPI.gather(mine, tb.comm; root=0), tb.comm; root=0)) : mine
    seen = Dict{SVector{3,Float64},SVector{2,Float64}}()
    @test all(((k, a),) -> get!(seen, k, a) == a, got)
    [seen[k] for k ∈ sort!(collect(keys(seen)))]
end

@testset "node values: one per node across ranks, equal to serial ($periodic_patches connected)" for
        periodic_patches ∈ ((), [(:bottom, :top)], [(:bottom, :top), (:left, :right)])
    r = on_backend(tb -> node_values(tb; periodic_patches); rtol=1e-13)
    @test length(r) == length(NODES.node_coords)
end

# NEW SECTION: a part of a periodic domain against the whole, where the faces of the pairs are inside

deformed(mesh, f) = (mesh.node_coords .= f.(mesh.node_coords); XCALibre.Mesh.compute_geometry!(mesh)) # no face orthogonal, no weight 1/2
about_z(θ) = ((s, c) = sincos(θ); SMatrix{3,3}(c, s, 0, -s, c, 0, 0, 0, 1))
twist(x) = about_z(0.4*(x[1]^2 + x[2]^2))*x + SVector(0, 0, 0.05*(x[1]^4 - 6x[1]^2*x[2]^2 + x[2]^4)) # repeats every quarter turn
flat(f) = x -> (y = f(x); SVector(y[1], y[2], 0.0))
ripple(x) = x + 0.04*SVector(sinpi(2x[1] + x[2]), sinpi(2x[1] + 3x[2]), 0) # and with the period 1 of x
const TURN = Periodic(:bottom, :left; axis=(0, 0, 1))
const QUARTERS, SHIFTS = [about_z(k*π/2) for k ∈ 0:3], [zero(SVector{3,Float64}), SVector(1.0, 0.0, 0.0)]
# a field of each kind that repeats as the domain does
quartic(x) = x[1]^4 - 6x[1]^2*x[2]^2 + x[2]^4
const TURNED = (φ=x -> 1 + x[1]^2 + x[2]^2 + quartic(x) + 0.3x[3], U=x -> (1 + quartic(x))*SVector(x[1], x[2], 0) + (2 - x[1]^2)*(2 - x[2]^2)*SVector(-x[2], x[1], 0))
const SHIFTED = (φ=x -> 2 + sinpi(2x[1])*(1 + x[2]) + x[2]^2, U=x -> SVector(1 + x[2] + cospi(2x[1])*x[2], sinpi(2x[1] + x[2]), 0))
const PARTS = (
    quarter=(part=deformed(test_mesh_2d(5, 5), flat(twist)), joins=[TURN], whole=deformed(test_mesh_2d(10, 10; lengths=(2.0, 2.0), origin=(-1.0, -1.0)), flat(twist)),
        motions=[(R, zero(SVector{3,Float64})) for R ∈ QUARTERS], fields=TURNED),
    quarter_3d=(part=deformed(test_mesh_3d(3, 3, 3), twist), joins=[TURN], whole=deformed(test_mesh_3d(6, 6, 3; lengths=(2.0, 2.0, 1.0), origin=(-1.0, -1.0, 0.0)), twist),
        motions=[(R, zero(SVector{3,Float64})) for R ∈ QUARTERS], fields=TURNED),
    shift=(part=deformed(test_mesh_2d(6, 5), ripple), joins=[(:left, :right)], whole=deformed(test_mesh_2d(12, 5; lengths=(2.0, 1.0)), ripple),
        motions=[(one(SMatrix{3,3,Float64}), s) for s ∈ SHIFTS], fields=SHIFTED))

# the discrete operations on the cells of `m`, the outer patches as they repeat
function operations(tb, m, fields, motions)
    φ, U = ScalarField(m), VectorField(m)
    initialise!(m, φ, (x...) -> fields.φ(SVector(x))); initialise!(m, U, (x...) -> fields.U(SVector(x)))
    joined = Tuple(Iterators.flatten(XCALibre.Mesh.connected_patches(m)))
    pairs = [Periodic(p...) for p ∈ XCALibre.Mesh.connected_patches(m)]
    walls = [b.name for b ∈ Array(m.boundaries) if b.name ∉ joined]
    outward = (right=SVector(0.2, 1.0, 0.0), top=SVector(-1.0, 0.2, 0.0), left=SVector(-0.2, -1.0, 0.0), bottom=SVector(1.0, -0.2, 0.0))
    moving(w) = w ∈ (:back, :front) ? Zerogradient(w) : length(motions) == 2 ? Dirichlet(w, [w === :top, 0.0, 0.0]) : Dirichlet(w, outward[w])
    bcs = bind_patches((φ=[pairs; [w ∈ (:back, :front) ? Zerogradient(w) : Dirichlet(w, 1.0) for w ∈ walls]], U=[pairs; moving.(walls)]), m)
    phif, one_f = face_flux(m, fields.U), ConstantScalar(0.3)
    results = Any[]
    keep(f) = push!(results, host_cells(tb, m, f))
    for scheme ∈ (Gauss(), LeastSquares()), limiter ∈ (NoLimiter(), CellBased()), (ψ, bc) ∈ ((φ, bcs.φ), (U, bcs.U))
        g = Grad(ψ; mesh=m, scheme, limiter, bcs=bc); grad!(g); keep(g.result)
    end
    tight = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), rtol=1e-13, atol=1e-15)
    schemes = Schemes(divergence=LinearUpwind(), limiter=CellBased())
    kw = (; mesh=m, solver=tight, relaxation=nothing)
    solve!(Equation(Divergence(phif, φ) - Laplacian(0.3, φ) == Source(1); name=:φ, bcs=bcs.φ, schemes, kw...)); keep(φ)
    u_eqn = Equation(Divergence(phif, U) - ViscousStress(one_f, U) + Si(5, U) == Source((0, 0, 0)); name=:U, bcs=bcs.U, schemes, kw...)
    A, AU, H = XCALibre.Equations.AssembledSystem(u_eqn), VectorField(m), VectorField(m)
    XCALibre.Equations.assemble!(A); XCALibre.Equations.product!(AU, A, U); keep(AU)
    H!(H, u_eqn); keep(H)
    foreach(_ -> solve!(u_eqn), 1:40); keep(U) # the part of a turn the matrix does not hold, and the deferred terms, converge
    ∇U = Grad(U; mesh=m, bcs=bcs.U, buffer=FaceVectorField(m)); grad!(∇U)
    w, μ = ScalarField(m), ScalarField(m)
    initialise!(m, μ, (x...) -> 1 + x[1]^2 + x[2]^2)
    length(motions) == 2 && fill!(μ.values, 2.0)
    viscous_work!(w, work_stress(ConstantScalar(2.0), μ, ∇U), ∇U, phif); keep(w)
    y = ScalarField(m)
    wall_distance!(MeshWave(), y, m, Tuple(filter(∉((:back, :front)), walls)), Configuration(solvers=(y=tight,), schemes=(y=Schemes(),), boundaries=(;))); keep(y)
    nodes, ranges = Array(m.cell_nodes), Array(m.cell_nodes_range)
    for (ψ, mean) ∈ ((φ, ScalarField(m)), (U, VectorField(m)), (∇U.result, TensorField(m))) # over the nodes of each cell
        v = NodeView(ψ; mesh=m); interpolate!(v)
        foreach((c, n) -> (n = Array(n); copyto!(c, [sum(n[j] for j ∈ @view nodes[r])/length(r) for r ∈ ranges])), XCALibre.Fields.arrays(mean), XCALibre.Fields.arrays(v.result))
        keep(mean)
    end
    results
end

@testset "periodic pairs are faces of the whole domain: $name" for (name, (; part, joins, whole, motions, fields)) ∈ pairs(PARTS)
    ours = on_backend(tb -> operations(tb, backend_mesh(tb, part; periodic_patches=joins), fields, motions); rtol=1e-9)
    TB.name === :cpu || continue
    all_of_it = operations(SERIAL, name === :shift ? connect(whole, joins) : whole, fields, motions)
    copies = [[argmin(j -> norm(whole.cell_centre[j] - (R*x + s)), eachindex(whole.cells)) for x ∈ part.cell_centre] for (R, s) ∈ motions]
    for (a, b) ∈ zip(ours, all_of_it), (cells, (R, _)) ∈ zip(copies, motions)
        @test maxdiff(XCALibre.Mesh.rotate.(Ref(R), a), b[cells]) < 1e-10*scale(a)
    end
end

# A and b of Divergence(scheme, ...) on a uniform-flux quad mesh with a gradient of φ (host)
const STEP = test_mesh_2d(16, 16)
function steady_matrix(scheme, bcs, φ=ScalarField(STEP); limiter=NoLimiter())
    BCs = bind_patches((phi=bcs,), STEP).phi
    g = Grad(φ; mesh=STEP, limiter, bcs=BCs); grad!(g)
    eqn = ModelEquation(Divergence(scheme, face_flux(STEP, _ -> SVector(1.0, 0.6, 0.0)), φ, g.result) == Source(ConstantScalar(0.0)), ScalarEquation(STEP))
    discretise!(STEP, eqn, (φ,))
    apply_boundary_conditions!(STEP, eqn, BCs, nothing, 0.0)
    eqn.equation.A, eqn.equation.b
end

# NEW SECTION: host matrices, scheme identities, stress exactness, equations
# a time scheme as a contributor writes one: a type and the two contract functions
struct ToyTime <: TI.TimeScheme end
TI.ddt_diagonal(::ToyTime, ρ, vol, step) = 3ρ*TI.new_volume(vol)/step.dt
TI.ddt_source(::ToyTime, ρφ_olds, rate_old, vol, step) = 2ρφ_olds[1]*TI.old_volume(vol, 1)/step.dt

# sources as a contributor writes them: pointwise with a gradient dependency, a vector Sp, a field source
struct HeatSink{T} <: AbstractSource
    c::T
end
XCALibre.ModelFramework.dependencies(::Type{<:HeatSink}) = (rho=:rho, gT=grad(:T))
@inline XCALibre.ModelFramework.source(s::HeatSink, cell, data, step) = (s.c*data.gT[cell][1], -s.c*data.rho[cell])
struct Drag{T} <: AbstractSource
    c::T
end
@inline XCALibre.ModelFramework.source(s::Drag, cell, data, step) = (SVector(s.c, 0.0, 0.0), SVector(-s.c, -2s.c, -5s.c))
struct Uniform <: AbstractFieldSource end
XCALibre.ModelFramework.update!(::Uniform, S, data, clock) = (S.values .= 3.0; nothing)
heater(x, t) = x[1] < 0.5 ? 500.0 : 0.0
struct GroupSink{G} <: AbstractSource
    group::G
end
@inline XCALibre.ModelFramework.source(s::GroupSink, cell, data, step) = (0.0, -1.0)
struct GroupFill{G} <: AbstractFieldSource
    group::G
end
XCALibre.ModelFramework.update!(::GroupFill, S, data, clock) = (S.values .= 3.0; nothing)
struct GradReader <: AbstractModel end
XCALibre.ModelFramework.dependencies(::Type{GradReader}) = (gT=grad(:T),)
XCALibre.ModelFramework.update!(::XCALibre.ModelFramework.Bound{GradReader}) = nothing
with_sources(m, s) = Physics(; m.flow, m.material, m.turbulence, m.energy, sources=s, m.models, m.domain)
with_models(m, models) = Physics(m.flow, m.material, m.turbulence, m.energy, m.sources, models, m.domain)


# NEW SECTION: two cells that share two faces
# three unit cells in a row, the edge between the first two cut at mid height: the solution is that of the uncut row
if TB.name === :cpu
    @testset "two faces between the same cells both count in the matrix: $(nameof(typeof(φ)))" for φ ∈ (1.0, SVector(1.0, 2.0, 0.0))
        U2 = XCALibre.UNV2
        points = [U2.Point(SVector(x, y, 0.0)) for (x, y) ∈ ((0, 0), (1, 0), (2, 0), (3, 0), (0, 1), (1, 1), (2, 1), (3, 1), (1, 0.5))]
        nodes = [[5, 1], [4, 8], [1, 2], [2, 3], [3, 4], [6, 5], [7, 6], [8, 7], [1, 2, 9, 6, 5], [2, 3, 7, 6, 9], [3, 4, 8, 7]]
        elements = [U2.Element(Int32(k), Int32(length(n)), Int32.(n)) for (k, n) ∈ enumerate(nodes)]
        patches = [U2.BoundaryLoader(n, Int32(g), Int32.(ids)) for (g, (n, ids)) ∈ enumerate(("left" => [1], "right" => [2], "sides" => 3:8))]
        mesh = U2.build_mesh(points, elements, patches, Int32, Float64)
        @test length(mesh.faces) == 11
        T = φ isa Number ? ScalarField(mesh) : VectorField(mesh)
        bcs = bind_patches((T=[Dirichlet(:left, zero(φ)), Dirichlet(:right, 3φ), Zerogradient(:sides)],), mesh).T
        eqn = Equation(-Laplacian(1.0, T) == 0; name=:T, mesh, bcs, schemes=Schemes(), solver=SolverSetup(solver=Bicgstab(), rtol=1e-12))
        solve!(eqn)
        @test all(i -> T[i] ≈ (i - 0.5)*φ, 1:3)
    end
end

# NEW SECTION: reconstruction of a cell vector from its face flux
# a one-cell-thick 3D mesh has no internal face along z: m33 is zero without the boundary faces; 2D takes its own branch
@testset "reconstruction from the face flux, boundary faces included: $name" for (name, mesh, E) ∈ (
        ("2D", test_mesh_2d(6, 4; jitter=0.15), SVector(2.0, -1.0, 0.0)),
        ("3D one cell thick", test_mesh_3d(6, 4, 1; jitter=0.15), SVector(2.0, -1.0, 0.5)))
    m = backend_mesh(TB, mesh)
    Uf, phif, U = FaceVectorField(m), FaceScalarField(m), VectorField(m)
    initialise!(Uf, E)
    XCALibre.Solvers.flux!(m, phif, Uf)
    reconstruct!(Reconstruction(m), U, phif)
    @test maxdiff(host_cells(TB, m, U), Iterators.repeated(E)) < 1e-12
end

if TB.name === :cpu
    @testset "time scheme contract: a type with ddt_diagonal and ddt_source assembles (scalar, vector)" begin
        mesh = test_mesh_2d(4, 3)
        n, dt = length(mesh.cells), 0.5
        V = [c.volume for c ∈ mesh.cells]
        rho, rho0 = ScalarField(mesh), ScalarField(mesh)
        rho.values .= 1.5 .+ (1:n) ./ 10
        rho0.values .= 0.5 .+ (1:n) ./ 7
        zg = [Zerogradient(s) for s ∈ (:left, :right, :bottom, :top)]
        clock = Clock(Float64; dt)
        φ0 = ScalarField(mesh); φ0.values .= sin.(1:n)
        eqn = ModelEquation(Time{ToyTime}(rho, ScalarField(mesh)) == Source(ConstantScalar(0.0)), ScalarEquation(mesh))
        discretise!(mesh, eqn, (φ0,); rho_prev=(rho0,), clock)
        @test diag(dense(eqn.equation.A)) ≈ 3rho.values .* V ./ dt
        @test eqn.equation.b ≈ 2rho0.values .* φ0.values .* V ./ dt
        U0 = VectorField(mesh); U0.x.values .= cos.(1:n); U0.y.values .= sin.(1:n)
        U = VectorField(mesh)
        veqn = ModelEquation(Time{ToyTime}(rho, U) == Source(VectorField(mesh)), VectorEquation(mesh))
        discretise!(mesh, veqn, (U0,); rho_prev=(rho0,), clock)
        @test diag(dense(XCALibre.ModelFramework._A(veqn))) ≈ 3rho.values .* V ./ dt
        @test veqn.equation.bx ≈ 2rho0.values .* U0.x.values .* V ./ dt && veqn.equation.by ≈ 2rho0.values .* U0.y.values .* V ./ dt
        @test all(iszero, veqn.equation.bz)
    end

    @testset "BDF2: exact for quadratics in time under unequal steps (scalar, vector); first step backward Euler" begin
        mesh = test_mesh_2d(4, 3)
        n = length(mesh.cells)
        V = [c.volume for c ∈ mesh.cells]
        a, c = sin.(1:n), cos.(1:n)
        φ(t) = a .* t^2 .+ c .* t
        t0, t1, t2 = 0.4, 0.6, 0.9 # Δtⁿ⁻¹ = 0.2, Δtⁿ = 0.3
        clock = Clock(Float64; time=t2, dt=t2 - t1)
        clock.dt_prev = t1 - t0
        level(t) = (s = ScalarField(mesh); s.values .= φ(t); s)
        vlevel(t) = (v = VectorField(mesh); v.y.values .= φ(t); v)
        one_ = ConstantScalar(1.0)
        zg = [Zerogradient(s) for s ∈ (:left, :right, :bottom, :top)]
        eqn = ModelEquation(Time{BDF2}(one_, ScalarField(mesh)) == Source(ConstantScalar(0.0)), ScalarEquation(mesh))
        U = VectorField(mesh)
        veqn = ModelEquation(Time{BDF2()}(one_, U) == Source(VectorField(mesh)), VectorEquation(mesh))
        for (history, rate) ∈ ((2, 2a .* t2 .+ c), (1, (φ(t2) .- φ(t1)) ./ (t2 - t1)))
            clock.history = history
            discretise!(mesh, eqn, (level(t1), level(t0)); rho_prev=(one_, one_), clock)
            @test dense(eqn.equation.A)*φ(t2) .- eqn.equation.b ≈ V .* rate
            discretise!(mesh, veqn, (vlevel(t1), vlevel(t0)); rho_prev=(one_, one_), clock)
            @test dense(XCALibre.ModelFramework._A(veqn))*φ(t2) .- veqn.equation.by ≈ V .* rate && all(iszero, veqn.equation.bx)
        end
    end

    @testset "Laplacian: assembled A and b against hand values; +Laplacian negates them" begin
        mesh = test_mesh_2d(3, 3) # unit square: internal Γ A/δ = 1, boundary δ = 1/6 gives 2
        bcs = bind_patches((T=[Dirichlet(:left, 50.0), Neumann(:right, 2.0), Dirichlet(:bottom, 10.0), Zerogradient(:top)],), mesh).T
        function system(sign)
            T = ScalarField(mesh)
            lap = Laplacian{Linear}(ConstantScalar(1.0), T)
            eqn = ModelEquation((sign > 0 ? lap : -lap) == Source(ConstantScalar(0.0)), ScalarEquation(mesh))
            discretise!(mesh, eqn, (T,))
            apply_boundary_conditions!(mesh, eqn, bcs, nothing, 0.0)
            dense(eqn.equation.A), copy(eqn.equation.b)
        end
        ij = [ceil.(Int, 3c[1:2]) for c ∈ mesh.cells.centre]
        A = [p == q ? count(r -> sum(abs, r - p) == 1, ij) + 2(p[1] == 1) + 2(p[2] == 1) : -1.0(sum(abs, p - q) == 1) for p ∈ ij, q ∈ ij]
        b = [100.0(p[1] == 1) + 20.0(p[2] == 1) + (p[1] == 3)*2/3 for p ∈ ij] # Neumann: Γ g A = 2/3
        Am, bm = system(-1)
        Ap, bp = system(1)
        @test maximum(abs, Am - A) < 1e-12 && maximum(abs, bm - b) < 1e-12
        @test Ap == -Am && bp == -bm
    end

    function outward_sums(mesh, F) # cell_faces lists interior faces only
        S = [sum(mesh.cell_nsign[k]*F[mesh.cell_faces[k]] for k ∈ mesh.cell_faces_range[i]; init=0.0) for i ∈ eachindex(mesh.cells)]
        foreach(f -> S[mesh.boundary_cellsID[f]] += F[f], eachindex(mesh.boundary_cellsID))
        S
    end
    @testset "matrix views and term face fluxes: per cell Σ ns F_f = A φ - b (σ = ±1, corrected, every law kind)" begin
        mesh = test_mesh_2d(6, 5; skew=0.4)
        bcs = bind_patches((φ=[Dirichlet(:left, 2.0), Neumann(:right, 0.7), Robin(:bottom; a=1.0, b=0.3, value=1.5),
            FixedHeatFlux(:top, 0.4)],), mesh).φ
        sums(F) = outward_sums(mesh, F)
        for σ ∈ (1, -1)
            φ = ScalarField(mesh); initialise!(mesh, φ, φwave)
            Γ = FaceScalarField(mesh); Γ.values .= 1 .+ 0.5rand(length(Γ))
            solver = SolverSetup(solver=Cg(), preconditioner=Jacobi())
            lap = Laplacian(Γ, φ)
            e = Equation((σ > 0 ? lap : -lap) == 0; name=:φ, mesh, bcs, solver, schemes=Schemes(laplacian=Corrected()),
                grad=Grad(φ; mesh, bcs), relaxation=nothing)
            EQ._assemble!(e, ())
            apply_boundary_conditions!(mesh, e.eqn, bcs, nothing, 0.0)
            A, b = dense(e.eqn.equation.A), e.eqn.equation.b
            @test cells(diagonal(e)) == [A[i, i] for i ∈ axes(A, 1)] && cells(row_sum(e)) ≈ vec(sum(A; dims=2)) && rhs(e) === b
            @test cells(neighbour_sum(e, φ)) ≈ (A - Diagonal(A))*φ.values
            F = FaceScalarField(mesh)
            add_flux!(F, e)
            @test sums(F) ≈ A*φ.values - b
        end
    end

    @testset "convective face flux: per cell Σ ns F_f = A φ - b across a periodic pair ($scheme, σ = $σ)" for
            scheme ∈ (Linear(), Upwind(), LUST(), Bounded(Linear())), σ ∈ (1, -1)
        mesh = connect(test_mesh_2d(6, 5; skew=0.4), [(:left, :right)])
        bcs = bind_patches((φ=[Periodic(:left, :right), Dirichlet(:bottom, 1.0), Zerogradient(:top)],), mesh).φ
        φ = ScalarField(mesh); initialise!(mesh, φ, φwave)
        F = FaceScalarField(mesh); F.values .= rand(length(F)) .- 0.5
        F.values[mesh.connections.partner] .= .-F.values[mesh.connections.face]
        div = Divergence(F, φ)
        e = Equation((σ > 0 ? div : -div) == 0; name=:φ, mesh, bcs, schemes=Schemes(divergence=scheme),
            solver=SolverSetup(solver=Bicgstab()),
            relaxation=nothing)
        EQ._assemble!(e, ())
        apply_boundary_conditions!(mesh, e.eqn, bcs, nothing, 0.0)
        A, b = dense(e.eqn.equation.A), e.eqn.equation.b
        G = FaceScalarField(mesh)
        add_flux!(G, e)
        D = bounded(scheme) ? σ*outward_sums(mesh, F) : zero(b) # the bounded diagonal is no face flux
        @test outward_sums(mesh, G) - D .* φ.values ≈ A*φ.values - b
    end

    @testset "surface sums: Σ_f s S_f = 0 and the face count per closed cell; neighbour extrema with op and init" begin
        mesh = test_mesh_2d(5, 4; jitter=0.15)
        A, n = mesh.faces.area, mesh.faces.normal
        S, N = VectorField(mesh), ScalarField(mesh)
        surface_sum!((f, s, i, j) -> (s*A[f]*n[f], 1.0), (S, N), mesh)
        @test maximum(i -> norm(S[i]), eachindex(N.values)) < 1e-14 && N.values == [length(c.faces_range) + count(==(i), mesh.boundary_cellsID) for (i, c) ∈ enumerate(mesh.cells)]
        φ = ScalarField(mesh); φ.values .= rand(length(φ.values))
        hi, lo = ScalarField(mesh), ScalarField(mesh); hi.values .= φ.values; lo.values .= φ.values
        surface_sum!((f, s, i, j) -> (φ[j], φ[j]), (hi, lo), mesh; op=(max, min), init=identity)
        around(i) = [φ.values[i]; [φ.values[c == i ? d : c] for k ∈ mesh.cells[i].faces_range for (c, d) ∈ (mesh.faces[mesh.cell_faces[k]].ownerCells,)]]
        @test hi.values == maximum.(around.(eachindex(φ.values))) && lo.values == minimum.(around.(eachindex(φ.values)))
        nb = [count(==(i), mesh.boundary_cellsID) for i ∈ eachindex(N.values)]
        surface_sum!((f, s, i, j) -> 1.0, N, mesh; boundary=nothing) # interior faces only
        @test N.values == [length(c.faces_range) for c ∈ mesh.cells]
        surface_sum!((f, s, i, j) -> 1.0, N, mesh; boundary=(f, s, i, j) -> 10.0)
        @test N.values == [length(c.faces_range) for c ∈ mesh.cells] .+ 10nb
    end

    @testset "by_condition: each boundary face by the condition of its patch, one value inside" begin
        mesh = test_mesh_2d(5, 4)
        bcs = bind_patches((φ=[Dirichlet(:left, 1.0), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)],), mesh).φ
        φf = FaceScalarField(mesh); φf.values .= 2.0
        kind = by_condition(bc -> bc isa Dirichlet ? 1.5 : -1, bcs; mesh, inside=1.0)
        @. φf = φf*kind
        left = mesh.boundaries[findfirst(b -> b.name == :left, mesh.boundaries)].IDs_range
        nbf = length(mesh.boundary_cellsID)
        @test all(==(3.0), φf.values[left]) && all(==(-2.0), φf.values[setdiff(1:nbf, left)]) && all(==(2.0), φf.values[nbf+1:end])
    end

    @testset "normal gradient of a linear field: (a⋅n)|S| on every face of an orthogonal mesh" begin
        mesh = test_mesh_2d(5, 4)
        a = SVector(0.3, -1.2, 0.0)
        φ = ScalarField(mesh); φ.values .= [a⋅c for c ∈ mesh.cells.centre]
        v = FaceView(φ; mesh)
        v.result.values .= [a⋅c for c ∈ mesh.faces.centre]
        @test cells(NormalGradient(v)) ≈ [a⋅n*A for (n, A) ∈ zip(mesh.faces.normal, mesh.faces.area)]
    end

    # φ = sin πx' sin πy, x' = x - s y, vanishes on the sheared square: its tangential gradient there is zero
    @testset "Laplacian on a sheared mesh: Corrected() second order, Orthogonal() inconsistent" begin
        s = 0.5
        φe(c) = sin(π*(c[1] - s*c[2]))*sin(π*c[2])
        ∇²φ(c) = -π^2*((2 + s^2)*φe(c) + 2s*cos(π*(c[1] - s*c[2]))*cos(π*c[2]))
        function err(L, n)
            mesh = test_mesh_2d(n, n; skew=s)
            bcs = bind_patches((φ=[Dirichlet(b, 0.0) for b ∈ (:left, :right, :bottom, :top)],), mesh).φ
            φ, q = ScalarField(mesh), ScalarField(mesh)
            q.values .= ∇²φ.(mesh.cells.centre)
            solver = SolverSetup(solver=Cg(), preconditioner=Jacobi(), rtol=0.0, atol=1e-14)
            e = Equation(-Laplacian(ConstantScalar(1.0), φ) == -Source(q); name=:φ, mesh, bcs, solver, schemes=Schemes(laplacian=L),
                grad=Grad(φ; mesh, bcs))
            foreach(_ -> solve!(e), 1:30)
            maximum(abs, φ.values .- φe.(mesh.cells.centre))
        end
        order(L) = log2(err(L, 8)/err(L, 16)), log2(err(L, 16)/err(L, 32))
        @test all(>(1.9), order(Corrected())) # 2.03, 2.01
        @test all(<(0.2), order(Orthogonal())) # 0.14, 0.02
    end

    # the same φ under ∇·(K∇φ), K orthotropic on axes turned by 30°: the cross diffusion keeps the second order
    @testset "tensor Laplacian: second order on a sheared mesh; an isotropic tensor is the scalar Laplacian" begin
        s, θ = 0.5, π/6
        K = Orthotropic(2.0, 0.5, 1.0; axes=Cartesian((cos(θ), sin(θ), 0.0), (-sin(θ), cos(θ), 0.0)))
        Kxx, Kxy, Kyy = K(SVector(0.0, 0.0, 0.0))[[1, 2, 5]]
        φe(c) = sin(π*(c[1] - s*c[2]))*sin(π*c[2])
        cc(c) = cos(π*(c[1] - s*c[2]))*cos(π*c[2])
        divK∇φ(c) = -π^2*(Kxx*φe(c) - 2Kxy*(s*φe(c) + cc(c)) + Kyy*((1 + s^2)*φe(c) + 2s*cc(c)))
        function solve(Γ, n)
            mesh = test_mesh_2d(n, n; skew=s)
            bcs = bind_patches((φ=[Dirichlet(b, 0.0) for b ∈ (:left, :right, :bottom, :top)],), mesh).φ
            φ, q = ScalarField(mesh), ScalarField(mesh)
            q.values .= divK∇φ.(mesh.cells.centre)
            solver = SolverSetup(solver=Cg(), preconditioner=Jacobi(), rtol=0.0, atol=1e-14)
            e = Equation(-Laplacian(Γ(mesh), φ) == -Source(q); name=:φ, mesh, bcs, solver,
                schemes=Schemes(laplacian=Corrected()), grad=Grad(φ; mesh, bcs))
            foreach(_ -> solve!(e), 1:40)
            φ.values, mesh
        end
        err(n) = ((φ, mesh) = solve(m -> FaceTensor(K, m.faces), n); maximum(abs, φ .- φe.(mesh.cells.centre)))
        @test log2(err(16)/err(32)) > 1.9 # 1.89, 1.96, 1.99 from 8 to 64 cells
        iso = Orthotropic(3.0, 3.0, 3.0)
        @test first(solve(m -> FaceTensor(iso, m.faces), 8)) ≈ first(solve(m -> ConstantScalar(3.0), 8)) rtol=1e-10
    end

    @testset "residual kernel: b - Ax and |a_P x|, one pass for the outer residual and the Krylov stop norm" begin
        R, Dx = zeros(2), zeros(2)
        csr = ([1, 3, 5], [1, 2, 1, 2], [4.0, -1.0, 2.0, 3.0])
        x, b = [1.0, 2.0], [3.0, 7.0]
        XCALibre.Solve._scaled_residual!(CPU(), 2)(R, Dx, csr..., [1, 4], x, b; ndrange=2)
        KernelAbstractions.synchronize(CPU())
        @test R == [1.0, -1.0] && Dx == [4.0, 6.0]
    end

    # NEW SECTION: second-order convection on the host
    const U0 = SVector(1.0, 0.6, 0.0)
    const SLOPE = SVector(0.3, -0.7, 0.0)
    const G = @SMatrix [0.2 -0.5 0.0; 0.4 0.1 0.0; 0.0 0.0 0.0] # G[i,j] = ∂Uᵢ/∂xⱼ
    const UTRI = test_mesh_2d(10, 10; jitter=0.2, cells=:tri) # upwind face values not exact for a linear field
    const UQUAD = test_mesh_2d(10, 10) # face centres midway: Linear exact for a linear field

    # A x - b of Divergence(scheme, ...), no boundary conditions, for a linear field and its exact gradient
    function linear_residual(mesh, scheme; vector=false)
        mdotf = face_flux(mesh, _ -> U0)
        if vector
            U, gU = VectorField(mesh), TensorField(mesh)
            initialise!(mesh, U, (x, y, z) -> G*SVector(x, y, z) + SVector(1.0, 2.0, 0.0))
            foreach(i -> gU[i] = G, eachindex(mesh.cells))
            eqn = ModelEquation(Divergence(scheme, mdotf, U, gU) == Source(VectorField(mesh)), VectorEquation(mesh))
            discretise!(mesh, eqn, (U,))
            (; A, bx, by) = eqn.equation
            residual(A, U.x.values, bx), residual(A, U.y.values, by), copy(get_sparse_fields(A)[1])
        else
            φ, gφ = ScalarField(mesh), VectorField(mesh)
            initialise!(mesh, φ, (x, y, z) -> SLOPE⋅SVector(x, y, z) + 2.0); initialise!(gφ, [SLOPE...])
            eqn = ModelEquation(Divergence(scheme, mdotf, φ, gφ) == Source(ConstantScalar(0.0)), ScalarEquation(mesh))
            discretise!(mesh, eqn, (φ,))
            residual(eqn.equation.A, φ.values, eqn.equation.b), copy(eqn.equation.b), copy(get_sparse_fields(eqn.equation.A)[1])
        end
    end
    exact_in(mesh, r, e) = isapprox(r[interior(mesh)], e[interior(mesh)]; rtol=1e-10)

    @testset "linear field: second-order schemes exact where the face value is" begin
        exact = (U0⋅SLOPE) .* UTRI.cells.volume
        lu, up, lustlu, lust = (linear_residual(UTRI, s)[1] for s ∈ (LinearUpwind(), Upwind(), LUSTLU(), LUST()))
        @test exact_in(UTRI, lu, exact) && !exact_in(UTRI, up, exact)
        @test maximum(abs, lustlu - lust) > 0 && lustlu - lust ≈ 0.25(lu - up) # LUSTLU corrects LUST's upwind quarter
        rx, ry = linear_residual(UTRI, LinearUpwind(); vector=true)
        @test exact_in(UTRI, rx, (G*U0)[1] .* UTRI.cells.volume) && exact_in(UTRI, ry, (G*U0)[2] .* UTRI.cells.volume)
        qexact = (U0⋅SLOPE) .* UQUAD.cells.volume
        (lin, _, _), (upq, _, nz_up), (dc, _, nz_dc), (lul, _, _) = (linear_residual(UQUAD, s) for s ∈ (Linear(), Upwind(), LUSTDC(), LUSTLU()))
        @test exact_in(UQUAD, lin, qexact) && exact_in(UQUAD, lul, qexact)
        @test exact_in(UQUAD, dc, 0.75lin + 0.25upq) && nz_dc == nz_up # LUSTDC: upwind matrix, 3/4 (linear - upwind) as a source
        rx, ry = linear_residual(UQUAD, LUSTLU(); vector=true)
        @test exact_in(UQUAD, rx, (G*U0)[1] .* UQUAD.cells.volume) && exact_in(UQUAD, ry, (G*U0)[2] .* UQUAD.cells.volume)
        b = [linear_residual(UQUAD, s)[2] for s ∈ (LinearUpwind(), Limited(LinearUpwind()))] # limiter inactive on a linear field
        @test maximum(abs, b[1]) > 0 && b[2] ≈ b[1]
    end

    # per direction: (nzval, b, A x - b) of Divergence(scheme, ...) with boundary conditions and a zero gradient
    function bc_rows(mesh, scheme, bcs, vector)
        BCs = bind_patches((phi=bcs,), mesh).phi
        mdotf = face_flux(mesh, _ -> U0)
        rows(A, x, b) = (copy(get_sparse_fields(A)[1]), copy(b), residual(A, x, b))
        if vector
            U = VectorField(mesh); initialise!(mesh, U, (x, y, z) -> SVector(1 + 0.2sin(3x), 0.1cos(2y), 0.0))
            eqn = ModelEquation(Divergence(scheme, mdotf, U, TensorField(mesh)) == Source(VectorField(mesh)), VectorEquation(mesh))
            discretise!(mesh, eqn, (U,))
            map(((XDir(), U.x.values, :bx), (YDir(), U.y.values, :by))) do (dir, x, b)
                XCALibre.Multithread.unstash!(eqn.equation.assembled, XCALibre.ModelFramework._nzval(eqn.equation.A))
                apply_boundary_conditions!(mesh, eqn, BCs, dir, 0.0)
                rows(eqn.equation.A, x, getfield(eqn.equation, b))
            end
        else
            φ = ScalarField(mesh); initialise!(mesh, φ, (x, y, z) -> 0.3 + sin(3x)*cos(2y) + 0.01sin(40x*y))
            eqn = ModelEquation(Divergence(scheme, mdotf, φ, VectorField(mesh)) == Source(ScalarField(mesh)), ScalarEquation(mesh))
            discretise!(mesh, eqn, (φ,))
            apply_boundary_conditions!(mesh, eqn, BCs, nothing, 0.0)
            (rows(eqn.equation.A, φ.values, eqn.equation.b),)
        end
    end

    @testset "every boundary condition: second-order schemes reuse the Upwind/LUST rows, LUSTDC has LUST's residual" begin
        sets = ((false, [Dirichlet(:left, 1.0), Dirichlet(:bottom, 0.5), Zerogradient(:right), Zerogradient(:top)]),
            (false, [Neumann(:left, 0.1), Extrapolated(:bottom), Robin(:right; a=1.0, b=0.5, value=0.2), Wall(:top, 0.0)]),
            (false, [Slip(:left), Symmetry(:bottom), Outlet(:right), Symmetry(:top)]),
            (true, [Dirichlet(:left, [1.0, 0.0, 0.0]), Wall(:bottom, [0.0, 0.0, 0.0]), Outlet(:right), Slip(:top)]))
        for (vector, bcs) ∈ sets
            up, lu, llu, lust, lustlu, lustdc = (bc_rows(UTRI, s, bcs, vector) for s ∈ (Upwind(), LinearUpwind(),
                Limited(LinearUpwind()), LUST(), LUSTLU(), LUSTDC()))
            for d ∈ eachindex(up)
                @test lu[d][1:2] == up[d][1:2] && llu[d][1:2] == up[d][1:2] # zero gradient: no face correction
                @test lustlu[d][1] ≈ lust[d][1] && lustlu[d][2] ≈ lust[d][2]
                @test maximum(abs, lustdc[d][3] - lust[d][3]) <= 1e-10*maximum(abs, lust[d][3]) # same fixed point
            end
        end
    end

    @testset "advected step: deferred correction bounded with Limited(LinearUpwind()), LUSTDC converges to LUST" begin
        bcs = [Dirichlet(:left, 1.0), Dirichlet(:bottom, 0.0), Zerogradient(:right), Zerogradient(:top)]
        function steady(scheme)
            φ = ScalarField(STEP)
            change = Inf
            for _ ∈ 1:200
                A, b = steady_matrix(scheme, bcs, φ)
                new = dense(A)\b
                change = maximum(abs, new - φ.values)
                φ.values .= new
                change < 1e-12 && break
            end
            change, φ.values
        end
        overshoot(v) = max(maximum(v) - 1, -minimum(v))
        _, lu = steady(LinearUpwind())
        c, llu = steady(Limited(LinearUpwind()))
        @test overshoot(lu) > 1e-2 && c < 1e-10 && overshoot(llu) < 1e-6
        ref = (A = steady_matrix(LUST(), bcs); dense(A[1])\A[2])
        c, dc = steady(LUSTDC())
        @test c < 1e-10 && maximum(abs, dc - ref) < 1e-8 && maximum(ref) > 1 # same overshoot as LUST, no extra bounding
    end

    @testset "LUSTDC keeps an M-matrix where LUST does not (pure convection)" begin
        bcs = [Dirichlet(:left, 1.0), Dirichlet(:bottom, 0.5), Zerogradient(:right), Zerogradient(:top)]
        offdiag(s) = (M = dense(first(steady_matrix(s, bcs))); maximum(M[i, j] for i ∈ axes(M, 1), j ∈ axes(M, 2) if i != j && M[i, j] != 0))
        @test offdiag(LUST()) > 0 && offdiag(LUSTDC()) <= 0
    end

    @testset "Limited keeps face values between the cell values; scheme traits" begin
        (; cells, faces, boundary_cellsID) = UQUAD
        φ = [sin(7i) for i ∈ eachindex(cells)]
        ∇φ = [SVector(9cos(3i), 9sin(5i), 0.0) for i ∈ eachindex(cells)]
        for s ∈ (LUSTLU(), LUSTDC(), LUST(), Linear(), LinearUpwind()), flux ∈ (1.0, -1.0)
            @test all(length(boundary_cellsID)+1:length(faces)) do fID
                P, N = faces.ownerCells[fID]
                v = face_value(Limited(s), D.OrientedFace(faces, cells, fID, 1), flux, D.CellPair(φ, ∇φ, P, N))
                min(φ[P], φ[N]) - 1e-12 <= v <= max(φ[P], φ[N]) + 1e-12
            end
        end
        @test Limited(Bounded(LUST())) === Bounded(Limited(LUST()))
        @test requires(Limited(LUSTDC())) == (CellGradient(),)
        mdotf, φf = face_flux(UQUAD, _ -> U0), ScalarField(UQUAD)
        f = length(faces)
        corrected(t) = !isnothing(last(D.face_coeffs(t, D.OrientedFace(faces, cells, f, Int8(1)), faces.ownerCells[f]..., UQUAD.face_gDiff)))
        for s ∈ (Upwind(), Linear(), LUST(), Bounded(Upwind()), LUSTDC())
            term = Divergence(s, mdotf, φf)
            @test corrected(term) == (s === LUSTDC())
        end
        @test corrected(Divergence(LinearUpwind(), mdotf, φf, VectorField(UQUAD)))
        @test corrected(Divergence(LUSTLU(), mdotf, φf, VectorField(UQUAD)))
        @test Divergence(LUSTDC(), mdotf, φf).grad === nothing
        @test_throws ArgumentError Divergence(LinearUpwind(), mdotf, φf) # missing gradient: an error, not first order
        @test_throws XCALibre.Removed08 Divergence{Upwind}(mdotf, φf)
        @test_throws XCALibre.Removed08 Schemes(divergence=Upwind)
        c = D.CellPair([1.0, 3.0], nothing, 1, 2)
        @test face_value(LUST(), (weight=0.5,), 1.0, c) == 1.75 && face_value(LUSTDC(), (weight=0.5,), 1.0, c) ≈ 1.75
    end

    # NEW SECTION: explicit viscous stress on the host
    # U = G x with tr(G) = 0, ν = 1 + c x: ∇·(ν dev2((∇U)ᵀ)) = c (G_xx, G_xy, 0), exact on any mesh with ∇U = G
    const GS = SMatrix{3,3}(0.3, -0.9, 0, 1.7, -0.3, 0, 0, 0, 0)
    const WALLS = [Dirichlet(:left, [1.0, 0.0, 0.0]), Zerogradient(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Wall(:top, [0.0, 0.0, 0.0])]
    function linear_stress(mesh, c; bcs=WALLS)
        TF = eltype(mesh.face_area)
        U = VectorField(mesh)
        initialise!(mesh, U, (x, y, z) -> GS*SVector(x, y, z))
        gradU = Grad(U; mesh, bcs=Prefilled())
        foreach(i -> gradU.result[i] = GS, eachindex(mesh.cells))
        nu = FaceScalarField(mesh); nu.values .= [1 + c*f[1] for f ∈ mesh.face_centre]
        BCs = bind_patches((U=bcs,), mesh).U
        s = stress_source(nu, gradU, BCs, zero(TF))
        s, U, gradU, nu, BCs
    end
    # boundary cells take the law's normal gradient, not G
    inner(mesh) = setdiff(eachindex(mesh.cells), mesh.boundary_cellsID)

    @testset "transpose stress exact for a linear field away from the boundary (Float64, Float32), zero for constant ν" begin
        for (mesh, tol) ∈ ((QUAD, 1e-9), (test_mesh_2d(12, 10; jitter=0.15, float_type=Float32), 2e-3))
            s = linear_stress(mesh, 2.5)[1]
            i = inner(mesh)
            @test eltype(s.x.values) === eltype(mesh.face_area)
            @test maximum(abs, s.x.values[i] .- 2.5GS[1, 1]) < tol && maximum(abs, s.y.values[i] .- 2.5GS[1, 2]) < tol &&
                maximum(abs, s.z.values) < tol
        end
        s = linear_stress(QUAD, 0.0)[1]
        @test maximum(abs, s.x.values[inner(QUAD)]) < 1e-9 && maximum(abs, s.y.values[inner(QUAD)]) < 1e-9
    end

    @testset "transpose stress: face and cell coefficient against direct face sums" begin
        nb = length(QUAD.boundary_cellsID)
        @test maximum(abs(f.weight - 0.5) for f ∈ QUAD.faces[nb+1:end]) > 0.01
        ncells = length(QUAD.cells)
        Γc = ScalarField(QUAD); Γc.values .= [isodd(i) ? 1.0 : 50.0 for i ∈ 1:ncells]
        Γf = FaceScalarField(QUAD); Γf.values .= [νwave(f.centre...) for f ∈ QUAD.faces]
        U = VectorField(QUAD)
        gradU = Grad(U; mesh=QUAD, bcs=Prefilled())
        foreach(i -> ((x, y, _) = QUAD.cells[i].centre; gradU.result[i] = @SMatrix [1+x 2y 0; -y 0.5+x*y 0; 0 0 0]), 1:ncells)
        T(i) = dev2(gradU.result[i]')
        # the face product interpolated with the mesh weights: w Γ[P] T[P] + (1 - w) Γ[N] T[N], or Γf (w T[P] + (1 - w) T[N])
        for (cell, flux) ∈ ((Γc.values, (f, fID, P, N) -> f.weight*Γc[P]*T(P) + (1 - f.weight)*Γc[N]*T(N)),
                (nothing, (f, fID, P, N) -> Γf[fID]*(f.weight*T(P) + (1 - f.weight)*T(N))))
            s = host_cells(SERIAL, QUAD, stress_source(Γf, gradU, (), 0.0; cell))
            expected = zeros(SVector{3,Float64}, ncells)
            for fID ∈ nb+1:length(QUAD.faces)
                f = QUAD.faces[fID]; P, N = f.ownerCells
                F = flux(f, fID, P, N)*f.normal*f.area
                expected[P] += F/QUAD.cells[P].volume; expected[N] -= F/QUAD.cells[N].volume
            end
            @test maximum(norm(s[i] - expected[i]) for i ∈ 1:ncells) < 1e-12*maximum(norm, expected)
        end
    end

    @testset "cell viscosity helpers" begin
        nuc = ScalarField(QUAD); initialise!(QUAD, nuc, νwave)
        @test XCALibre.ModelPhysics.cell_nueff(nuc, nothing)[7] == nuc.values[7] # laminar: ν alone
        rho = ScalarField(QUAD); rho.values .= 2.0
        nut = ScalarField(QUAD); nut.values .= 0.25
        @test XCALibre.ModelPhysics.cell_mueff(rho, ConstantScalar(0.5), (; nut))[3] == 2.0*(0.5 + 0.25) # ρ(ν + ν_t)
        @test XCALibre.ModelPhysics.cell_mueff(rho, FaceScalarField(QUAD), (; nut)) === nothing
    end

    @testset "boundary-face gradient: DirichletFunction, RotatingWall and Outlet reproduce Dirichlet, Wall and Zerogradient" begin
        # before the fix the stress kept the owner-cell gradient at these faces and differed by O(1)
        reference = stress(TB, QUAD, (Wall(:bottom, [0.0, 0.0, 0.0]), Wall(:top, [0.0, 0.0, 0.0]));
            inlet=Dirichlet(:left, [1.0, 0.0, 0.0]), outlet=Zerogradient(:right))
        functions = stress(TB, QUAD, (DirichletFunction(:bottom, zero_wall),
            RotatingWall(:top; origin=[0.0, 0.0, 0.0], axis=[0.0, 0.0, 1.0], rpm=0.0));
            inlet=DirichletFunction(:left, (x, t, i) -> SVector{3}(1.0, 0.0, 0.0)))
        @test functions == reference
    end

    @testset "sheared time-dependent inlet against the hand face flux" begin
        # uniform ∇U = G: only inlet faces differ between two inlet conditions, by ν_f (M_b' - ⅔ tr(M_b) I) n A/V,
        # M_b = G + ((U_b - U_c)/δ - G n) n'
        t = 0.75
        sheared = linear_stress(QUAD, 2.5; bcs=[DirichletFunction(:left, inflow), WALLS[2:end]...])
        _, U, gradU, nu, fixed = linear_stress(QUAD, 2.5; bcs=[Dirichlet(:left, [0.0, 0.0, 0.0]), WALLS[2:end]...])
        nuc = ScalarField(QUAD); nuc.values .= 1
        s1 = stress_source(nu, gradU, sheared[5], t; cell=XCALibre.ModelPhysics.cell_nueff(nuc, nothing))
        s0 = stress_source(nu, gradU, fixed, t; cell=XCALibre.ModelPhysics.cell_nueff(nuc, nothing))
        expected = zeros(SVector{3,Float64}, length(QUAD.cells))
        for (k, fID) ∈ enumerate(QUAD.boundaries[1].IDs_range)
            f = QUAD.faces[fID]; cID = f.ownerCells[1]
            for (sign, Ub) ∈ ((1, inflow(f.centre, t, k)), (-1, zero(SVector{3,Float64})))
                Mb = GS + ((Ub - U[cID])/f.delta - GS*f.normal)*f.normal'
                expected[cID] += sign*nu[fID]*((Mb' - 2/3*tr(Mb)*I)*f.normal)*f.area/QUAD.cells[cID].volume
            end
        end
        @test scale(expected) > 0
        @test maximum(norm(s1[i] - s0[i] - expected[i]) for i ∈ eachindex(QUAD.cells)) < 1e-9*scale(expected)
    end

    @testset "periodic faces: transpose stress and viscous work conservative" begin
        # the two faces of a pair take the internal-face flux, so they cancel in the domain integral
        pair = Tuple(bind_patches((U=[Zerogradient(:left), Zerogradient(:right), Periodic(:bottom, :top)],), QUADP).U[3:4])
        U = VectorField(QUAD); initialise!(QUAD, U, Uwave)
        grads = map((QUADP, QUAD)) do m # with the pairs and without
            g = Grad(U; mesh=m, bcs=m === QUADP ? pair : (), buffer=FaceVectorField(m))
            foreach(i -> ((x, y, _) = m.cells[i].centre; g.result[i] = SMatrix{3,3}(1, y, 0, 6cos(6y), x, 0, 0, 0, 0)), eachindex(m.cells))
            g
        end
        nuc = ScalarField(QUAD); initialise!(QUAD, nuc, νwave)
        nuf = FaceScalarField(QUAD); nuf.values .= [νwave(c...) for c ∈ QUAD.face_centre]
        mdotf = face_flux(QUAD, _ -> SVector(0.0, 1.0, 0.0))
        V = QUAD.cells.volume
        conservative(d) = maximum(norm, d) > 0.1 && norm(sum(d .* V)) < 1e-10*maximum(norm, d)*sum(V)
        st(g, bcs) = host_cells(SERIAL, QUAD, stress_source(nuf, g, bcs, 0.0; cell=XCALibre.ModelPhysics.cell_nueff(nuc, nothing)))
        wk(g) = (w = ScalarField(QUAD); viscous_work!(w, work_stress(nuf, nuc, g), g, mdotf); w.values)
        paired, inside = grads
        @test conservative(st(paired, pair) - st(inside, ()))
        @test conservative(wk(paired) - wk(inside))
        # each interior face force is evaluated once, in its owner's orientation: the two cells see exactly opposite forces
        @test abs(sum(wk(inside) .* V)) < 1e-14*sum(abs.(wk(inside) .* V))
    end

    # shifting the fields one column across a periodic seam moves the pair's face values onto an interior face; with no
    # flux the pair's parent cell lies across the face from the interior face's owner (φP as upwind: Upwind 1.0 off, TVD 0.10)
    @testset "periodic pair face value is that of an interior face: $(nameof(typeof(s))), U = $U0" for
            s ∈ (Linear(), Upwind(), TVD(VanLeer())), U0 ∈ (SVector(1.0, 0.3, 0.0), zero(SVector{3,Float64}))
        mesh = test_mesh_2d(6, 4)
        mesh = connect(mesh, [(:left, :right)])
        bcs = bind_patches((φ=[Periodic(:left, :right), Zerogradient(:bottom), Zerogradient(:top)],), mesh).φ
        c, n = mesh.cell_centre, length(mesh.cells)
        xs = sort(unique(round.(first.(c); digits=10))); dx = xs[2] - xs[1]
        column(x) = round(Int, (x - xs[1])/dx)
        moved(i) = argmin(j -> norm(c[j] - SVector(xs[1] + mod(column(c[i][1]) + 1, length(xs))*dx, c[i][2], 0.0)), 1:n)
        to = moved.(1:n)
        φ, φs, g, gs = ScalarField(mesh), ScalarField(mesh), VectorField(mesh), VectorField(mesh)
        k = 2π/(length(xs)*dx) # a smooth periodic field, so that the TVD correction acts at the pairs
        φ.values .= [sin(k*x[1]) + 0.3x[2] for x ∈ c]; φs.values[to] .= φ.values
        g.x.values .= [k*cos(k*x[1]) for x ∈ c]; gs.x.values[to] .= g.x.values
        g.y.values .= 0.3; gs.y.values .= 0.3
        mdotf = face_flux(mesh, _ -> U0)
        φf, φsf = FaceView(φ, s; mesh, flux=mdotf, grad=g), FaceView(φs, s; mesh, flux=mdotf, grad=gs)
        foreach(interpolate!, (φf, φsf))
        @test all(zip(mesh.connections.face, mesh.connections.partner)) do (fID, pfID)
            P, N = mesh.faces[fID].ownerCells[1], mesh.faces[pfID].ownerCells[1]
            f = findfirst(f -> Set(f.ownerCells) == Set((to[P], to[N])), mesh.faces)
            φf[fID] ≈ φsf[f] && φf[pfID] == φf[fID]
        end
        ∇φ, ∇φs = map(ψ -> (∇ψ = Grad(ψ; mesh, scheme=LeastSquares(), bcs); grad!(∇ψ); host_cells(SERIAL, mesh, ∇ψ.result)), (φ, φs))
        @test maxdiff(∇φ, ∇φs[to]) < 1e-12*scale(∇φ)
    end

    # on a jittered seam a pair's linear value takes the interior-face weight, from the normal distances to both centres
    @testset "periodic pair linear weight on a jittered seam" begin
        (; faces, cells) = QUAD
        bcs = bind_patches((φ=[Zerogradient(:left), Zerogradient(:right), Periodic(:bottom, :top)],), QUADP).φ
        φ = ScalarField(QUAD)
        φ.values .= sin.(1:length(cells))
        φf = FaceView(φ; mesh=QUADP) # a view without conditions takes the pairs too
        interpolate!(φf)
        c = QUADP.connections
        pairs = collect(zip(c.face, c.partner))
        cellsof(fID, pfID) = (faces[fID].ownerCells[1], faces[pfID].ownerCells[1])
        function normal_weight(fID, pfID)
            P, N = cellsof(fID, pfID)
            n, xP, xN = faces[fID].normal, cells[P].centre, cells[N].centre - only(unique(c.transform)).distance
            ((faces[fID].centre - xP)⋅n)/((xN - xP)⋅n)
        end
        linear(fID, pfID, wN) = ((P, N) = cellsof(fID, pfID); (1 - wN)*φ[P] + wN*φ[N])
        @test all(((f, pf),) -> φf[f] ≈ linear(f, pf, normal_weight(f, pf)) && φf[pf] == φf[f], pairs)

        # the values between two cells take the cell across: harmonic, normal gradient, kinetic energy with the he scheme
        k = ScalarField(QUAD)
        k.values .= 2 .+ φ.values
        kf, Kf = FaceView(k, Harmonic(); mesh=QUADP), FaceView(φ, Weighted(k); mesh=QUADP)
        foreach(interpolate!, (kf, Kf))
        @test all(((f, pf),) -> ((P, N) = cellsof(f, pf); wN = normal_weight(f, pf); kf[f] ≈ kf[pf] ≈ 1/(wN/k[P] + (1 - wN)/k[N])), pairs) # in series
        @test all(((f, pf),) -> ((P, N) = cellsof(f, pf); Kf[f] == Kf[pf] ≈ (k[P]*φ[P] + k[N]*φ[N])/(k[P] + k[N])), pairs)
        ∇ₙ = NormalGradient(φf)
        @test all(pairs) do (f, pf)
            P, N = cellsof(f, pf)
            d = cells[N].centre - only(unique(c.transform)).distance - cells[P].centre
            ∇ₙ[f] == -∇ₙ[pf] ≈ (φ[N] - φ[P])*faces[f].area/(faces[f].normal⋅d)
        end
        up = face_flux(QUADP, _ -> SVector(0.0, 1.0, 0.0))
        ku = FaceView(k, Upwind(); mesh=QUADP, flux=up)
        interpolate!(ku)
        @test all(((f, pf),) -> ku[f] == ku[pf] == k[cellsof(f, pf)[up[f] >= 0 ? 1 : 2]], pairs)
    end

    # NEW SECTION: Equation and Bindings
    @testset "System: the segregated solve reaches the same values; checks and show" begin
        mesh = test_mesh_2d(12, 10)
        (; u, p, u_eqn, p_eqn, setup) = saddle(TB, mesh; viscosity=1.0) # contracts: k²/(ν k²(1 + ε k²)) < 1
        foreach(_ -> (solve!(u_eqn); solve!(p_eqn)), 1:60)
        lagged = map(copy, (u.values, p.values))
        block = System(u_eqn, p_eqn; solver=setup)
        solve!(block)
        @test maxdiff((u.values, p.values), lagged) < 1e-9
        @test_throws "Jacobi()" System(u_eqn, p_eqn; solver=SolverSetup(solver=Gmres(), preconditioner=DILU()))
        @test_throws "two or more" System(u_eqn; solver=setup)
        @test occursin("System of u, p", sprint(show, MIME"text/plain"(), block))
        one = ConstantScalar(1.0)
        @test_throws "mark it" Equation(-Laplacian(one, u) - Laplacian(one, p) == 0; name=:u, mesh, bcs=u_eqn.bcs, schemes=Schemes(), solver=setup)
        @test_throws "bindings" Equation(-Laplacian(one, u) - Implicit(Laplacian(one, p)) == 0; name=:u, mesh, bcs=u_eqn.bcs, schemes=Schemes(), solver=setup)
        @test_throws "no mark" Explicit(Time(u))
        @test_throws "every term is marked" Equation(-Implicit(Laplacian(one, p)) + Explicit(Laplacian(one, u)) == 0; name=:u, mesh, bcs=u_eqn.bcs, schemes=Schemes(), solver=setup)
        @test occursin("of another unknown", sprint(show, MIME"text/plain"(), u_eqn))
    end
    @testset "Equation: bind checks, solve!, relax! and show" begin
        mesh = test_mesh_2d(8, 4)
        p, q, s = ScalarField(mesh), ScalarField(mesh), ScalarField(mesh)
        bcs = bind_patches((p = [Dirichlet(:left, 0.0), Dirichlet(:right, 1.0), Zerogradient(:bottom), Zerogradient(:top)],), mesh).p
        solver = SolverSetup(solver=Cg(), preconditioner=Jacobi(), relax=0.5, rtol=0.0, atol=1e-14)
        one = ConstantScalar(1.0)
        kw = (; name=:p, mesh, bcs, schemes=Schemes(), solver)
        p_eqn = Equation(-Laplacian(one, p) == -Source(s); kw..., relaxation=FieldRelaxation())
        @test_throws ArgumentError relax!(p_eqn)
        stats = solve!(p_eqn)
        @test stats isa SolveStats && stats.initial_residual > 0
        x = [c.centre[1] for c ∈ mesh.cells] # p = 0 and 1 at the ends: linear in x
        @test maximum(abs, p.values .- x) < 1e-8
        relax!(p_eqn) # from the zero field before the solve, factor 0.5
        @test maximum(abs, p.values .- 0.5 .* x) < 1e-8
        solve!(p_eqn)
        solved = copy(p.values)
        relax!(p_eqn; final=true) # the solution as solved
        @test p.values == solved
        @test_throws ArgumentError relax!(p_eqn)
        # a reference anchors cell 1 at its value and keeps that cell's balance: closed domain, zero-sum source
        zg = bind_patches((q = [Zerogradient(n) for n ∈ (:left, :right, :bottom, :top)],), mesh).q
        s.values .= x .- sum(x)/length(x)
        solve!(Equation(-Laplacian(one, q) == -Source(s); kw..., name=:q, bcs=zg, relaxation=nothing); reference=0.25)
        @test abs(q.values[1] - 0.25) < 1e-8
        shown =sprint(show, MIME"text/plain"(), p_eqn)
        @test occursin("Equation for p (scalar)", shown) && occursin("Laplacian", shown) && occursin("FieldRelaxation()", shown)
        @test sprint(show, p_eqn) == "Equation(p)"
        @test_throws ArgumentError relax!(Equation(-Laplacian(one, p) == 0; kw...))
        @test_throws ArgumentError Equation(Time(p) + Time(p) - Laplacian(one, p) == 0; kw...)
        @test_throws ArgumentError Equation(-Laplacian(one, p) - Laplacian(one, q) == 0; kw...)
        ∇p = Grad(p; mesh, bcs)
        @test_throws ArgumentError Equation(-Laplacian(one, p) == 0; kw..., correctors=1)
        @test_throws ArgumentError Equation(-Laplacian(one, p) == 0; kw..., schemes=Schemes(laplacian=Orthogonal()),
            correctors=1, grad=∇p)
        @test Equation(-Laplacian(one, p) == 0; kw..., relaxation=FieldRelaxation(), correctors=1, grad=∇p).method.correctors == 1
        # Corrected() corrects at correctors = 0 from the gradient of the iterate (it once gave Orthogonal()'s matrix)
        jm = test_mesh_2d(8, 4; jitter=0.2)
        jbcs = bind_patches((p = [Dirichlet(:left, 0.0), Dirichlet(:right, 1.0), Zerogradient(:bottom), Zerogradient(:top)],), jm).p
        function lagged(L)
            φ = ScalarField(jm)
            e = Equation(-Laplacian(one, φ) == 0; kw..., mesh=jm, bcs=jbcs, schemes=Schemes(laplacian=L), grad=Grad(φ; mesh=jm, bcs=jbcs))
            foreach(_ -> solve!(e), 1:2)
            isnothing(e.method.correction), φ.values
        end
        (oc, o), (cc, c) = lagged(Orthogonal()), lagged(Corrected())
        @test oc && !cc && maximum(abs, c .- o) > 1e-6
        # a convection scheme that needs a gradient gets one; its face correction is never dropped
        c_eqn = Equation(Divergence(FaceScalarField(mesh), p) - Laplacian(one, p) == 0; kw..., schemes=Schemes(divergence=LinearUpwind()))
        @test c_eqn.eqn.model.terms[1].grad isa Grad
        # an explicit equation: its Time term is integrated, it has no matrix, and each kind names the call of the other
        ek = (; kw..., solver=nothing, time=Euler(), clock=Clock(Float64; dt=1e-4))
        explicit = Equation(Time(p) - Laplacian(one, p) == 0; ek..., integrator=RK4())
        @test occursin("RK4()", sprint(show, MIME"text/plain"(), explicit)) && advance!(explicit) isa SolveStats
        foreach(f -> (@test_throws "advance!" f(explicit)), (solve!, linsolve!, relax!))
        @test_throws "solve!" advance!(p_eqn)
        @test_throws "Time term" Equation(-Laplacian(one, p) == 0; ek..., integrator=RK2())
        @test_throws "solver settings" Equation(Time(p) - Laplacian(one, p) == 0; ek...)
        @test_throws "relaxation" Equation(Time(p) - Laplacian(one, p) == 0; ek..., integrator=RK2(), relaxation=FieldRelaxation())
        @test_throws "FluxCorrected" Equation(Time(p) - Laplacian(one, p) == 0; ek..., integrator=RK2(), bounds=FluxCorrected((0, 1)))
        walls = bind_patches((p = [OmegaWallFunction(:left), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)],), mesh).p
        @test_throws "OmegaWallFunction" Equation(Time(p) - Laplacian(one, p) == 0; ek..., bcs=walls, integrator=RK2())
    end

    # upwind of φⁿ where the bounds allow no more, the scheme and the face flux of the terms where they do; conservative,
    # with the flux through boundary faces and a source, on a flux that is not divergence-free
    is_distributed(TB) || @testset "FluxCorrected transport: bounded, conservative, its own schemes where the bounds are wide" begin
        host = test_mesh_2d(8, 8; jitter=0.2)
        m = backend_mesh(TB, host)
        bcs = bind_patches((φ = [Zerogradient(n) for n ∈ (:left, :right, :bottom, :top)],), m).φ
        dt, start = 2e-3, [c.centre[1] < 0.5 ? 1.0 : 0.0 for c ∈ host.cells]
        ϕ, F, Su = FaceScalarField(m), FaceScalarField(m), ScalarField(m)
        copyto!(ϕ.values, [f.area*(SVector(1.0 + f.centre[2], 0.5f.centre[1], 0.0) ⋅ f.normal) for f ∈ host.faces])
        copyto!(F.values, [c[1] == c[2] ? 0.0 : -0.3f.area*f.normal[1] for (f, c) ∈ zip(host.faces, host.faces.ownerCells)])
        Su.values .= 0.5
        function advanced(; scheme=TVD(VanLeer()), kw...)
            φ = ScalarField(m)
            copyto!(φ.values, start)
            e = Equation(Time(φ) + Divergence(ϕ, φ; scheme) + FaceFlux(F, φ) == Source(Su); name=:φ, mesh=m, bcs, schemes=Schemes(),
                integrator=FEuler(), time=Euler(), clock=Clock(Float64; dt), kw...)
            advance!(e)
            Array(φ.values), e
        end
        free, _ = advanced()
        wide, _ = advanced(; bounds=FluxCorrected((-100.0, 100.0)))
        @test maxdiff(free, wide) < 1e-13
        bounded, e = advanced(; bounds=FluxCorrected(LocalExtrema(0, 1)))
        out = zeros(length(host.cells))
        foreach(((f, (a, b)),) -> (x = Array(e.method.fluxes.values)[f]; out[a] += x; a == b || (out[b] -= x)), enumerate(host.faces.ownerCells))
        V = [c.volume for c ∈ host.cells]
        @test maxdiff(bounded, start .- dt .* out ./ V .+ 0.5dt) < 1e-13
        @test minimum(free) < -1e-4 && minimum(bounded) > -1e-14 && maxdiff(bounded, free) > 1e-3
        # the diagonal of a bounded scheme is no part of the flux through a boundary face
        _, e = advanced(; scheme=Bounded(TVD(VanLeer())), bounds=FluxCorrected(LocalExtrema(0, 1)))
        b = eachindex(host.boundary_cellsID)
        @test Array(e.method.fluxes.values)[b] ≈ Array(ϕ.values)[b] .* start[host.boundary_cellsID] atol=1e-14
    end

    @testset "Si on a vector unknown: a vector or matrix coefficient converges to D U = b; refused on a scalar" begin
        mesh = test_mesh_2d(3, 2)
        zg = bind_patches((U = [Zerogradient(n) for n ∈ (:left, :right, :bottom, :top)],), mesh).U
        solver = SolverSetup(solver=Bicgstab(), rtol=0.0, atol=1e-15)
        kw = (; name=:U, mesh, bcs=zg, schemes=Schemes(), solver)
        b = VectorField(mesh)
        foreach(((c, v),) -> getproperty(b, c).values .= v, ((:x, 1.0), (:y, 2.0), (:z, 3.0)))
        D = TensorField(mesh)
        foreach(((c, v),) -> getproperty(D, c).values .= v, ((:xx, 2.0), (:xy, 0.5), (:yx, -0.5), (:yy, 4.0), (:zz, 3.0)))
        # the shared diagonal is max(diag D) = 4: each pass contracts the error by at most 1/2; z is not solved in 2D
        for (d, exact) ∈ ((ConstantVector(2.0, 4.0, 3.0), [0.5, 0.5]), (D, (D[1] \ [1.0, 2.0, 3.0])[1:2]))
            U = VectorField(mesh)
            eqn = Equation(Si(d, U) == Source(b); kw...)
            foreach(_ -> solve!(eqn), 1:50)
            @test all(i -> U[i][1:2] ≈ exact, eachindex(mesh.cells))
        end
        @test_throws ArgumentError Equation(Si(ConstantVector(1.0, 1.0, 1.0), ScalarField(mesh)) == 0; kw...)
    end

    @testset "user sources: Su V on the right, -Sp V on the diagonal; a 2D vector Sp shares the x, y diagonal; a group restricts; unknown field refused" begin
        test_source(Drag(1.0); field=:U) # same specialisation as the rows below
        function rows(case, name, srcs)
            model, config, kw = case()
            sim = Simulation(with_sources(model, NamedTuple{(name,)}((srcs,))), config; kw...)
            e = only(filter(e -> e.name === name, sim.region.equations))
            name === :U && (sim[:phif].values .= 0) # primed with NaN until start-up
            assemble!(e)
            m = e.mesh
            b = name === :U ? (Array(e.eqn.equation.bx), Array(e.eqn.equation.by)) : (Array(e.eqn.equation.b),)
            diag(dense(e.eqn.equation.A)), b, m, sim
        end
        a0, b0, m, _ = rows(conduction_case, :T, ())
        hot = Box([0, 0, -1], [0.5, 0.5, 1])
        a1, b1, _, sim = rows(() -> (c = conduction_case(); add_cellgroup!(c[1].domain, :hot, hot);
            (with_models(c[1], (GradReader(),)), c[2:3]...)), :T, (HeatSink(2.0), Uniform(), heater, GroupSink(:hot), GroupFill(:hot)))
        V, x = m.cells.volume, m.cells.centre
        gT = first(filter(s -> s isa D.PointSource, only(sim.region.equations).eqn.model.sources)).data.gT
        # no owner binds ∇T here: the readers share one gradient, each refreshing it
        @test gT isa Grad && only(filter(b -> b.params isa GradReader, sim.algorithm.models)).gT === gT
        in_hot = x .∈ Ref(hot) # GroupSink adds V to the diagonal there, GroupFill 3V to the right
        @test a1 - a0 ≈ (2*8000 .+ in_hot) .* V
        @test b1[1] - b0[1] ≈ [(2gT[i][1] + 3 + heater(x[i], 0.0) + 3in_hot[i])*V[i] for i ∈ eachindex(V)]
        # Sp = -(1, 2, 5): z is not solved on a 2D mesh, so the shared diagonal is 2V and (2 - 1)V U_x is explicit
        a0, b0, m, sim = rows(cavity_case, :U, ())
        a1, b1, _, _ = rows(cavity_case, :U, (Drag(1.0),))
        U = sim[:U]
        @test a1 - a0 ≈ 2 .* V
        @test b1[1] - b0[1] ≈ V .* (1 .+ U.x.values) && b1[2] ≈ b0[2]
        # a number and a vector are the same in every cell, in the precision of the mesh
        _, b2, _, sim = rows(cavity_case, :U, (1, 0, 0))
        @test b2[1] - b0[1] ≈ V && b2[2] ≈ b0[2]
        @test value_type(only(filter(e -> e.name === :U, sim.region.equations)).eqn.model.sources[1].field) === eltype(V)
        _, bT, _, _ = rows(conduction_case, :T, ())
        @test rows(conduction_case, :T, 2.0)[2][1] - bT[1] ≈ 2 .* Array(conduction_case()[1].domain.cell_volume)
        model, config, kw = conduction_case()
        @test_throws "a source of a scalar is a number" Simulation(with_sources(model, (T = (1.0, 0.0, 0.0),)), config; kw...)
        @test_throws "a number or a vector of three" Laplacian((1.0, 2.0), ScalarField(m))
        @test_throws "the solved fields are T" Simulation(with_sources(model, (k = (heater,),)), config; kw...)
        @test_throws "a source is a number or a vector, a formula" Simulation(with_sources(model, (T = ("1",),)), config; kw...)
    end

    @testset "node values: constant everywhere, linear at interior nodes, periodic pairs and corners" begin
        φ = ScalarField(QUAD)
        φ.values .= 2.5
        v = NodeView(φ; mesh=QUAD)
        interpolate!(v)
        @test all(==(2.5), v.result.values)
        # the equal-weight cell mean is exact for a linear field where the cells around a node are symmetric
        m = test_mesh_2d(6, 4)
        lin(x) = 2x[1] - 3x[2] + 0.5
        φ = ScalarField(m)
        φ.values .= lin.(m.cell_centre)
        v = NodeView(φ; mesh=m)
        interpolate!(v)
        inner = [n for n ∈ eachindex(m.node_coords) if length(m.node_cells_range[n]) == 4]
        @test length(inner) == 15 && all(n -> isapprox(v.result[n], lin(m.node_coords[n]); atol=1e-14), inner)
        # a symmetric tensor: each of its six components as a scalar, its node value symmetric
        S = SymmetricTensorField(m)
        foreach((c, k) -> c.values .= k .* φ.values, XCALibre.Fields.parts(S), 1:6)
        vs = NodeView(S; mesh=m)
        interpolate!(vs)
        @test all(n -> vs[n] == vs[n]' && isapprox(vs[n][3, 3], 6v.result[n]; atol=1e-12) && isapprox(vs[n][2, 1], 2v.result[n]; atol=1e-12), eachindex(m.node_coords))
        # periodic in x and z: a node takes the cells of every copy (8 around an edge of the box, as inside); a field
        # periodic by construction gives the node values of the doubled domain
        per(x) = sinpi(2x[1])*cospi(2x[3]) + x[2]^2
        node_at(m, x) = argmin(n -> norm(m.node_coords[n] - x), eachindex(m.node_coords))
        box, big = connect(test_mesh_3d(4, 3, 4), [(:left, :right), (:back, :front)]), test_mesh_3d(8, 3, 8; lengths=(2.0, 1.0, 2.0))
        bcs = bind_patches((φ=[Periodic(:left, :right), Periodic(:back, :front), Zerogradient(:bottom), Zerogradient(:top)],), box).φ
        φ, ψ = ScalarField(box), ScalarField(big)
        φ.values .= per.(box.cell_centre); ψ.values .= per.(big.cell_centre)
        vb = bind!(Bindings(; mesh=box, schemes=(φ=Schemes(),), boundaries=(; φ=bcs), fields=(; φ)), node(φ))
        vg = NodeView(ψ; mesh=big)
        interpolate!(vb); interpolate!(vg)
        corners = [SVector(a, y, b) for a ∈ (0.0, 1.0) for b ∈ (0.0, 1.0) for y ∈ (1/3, 2/3)]
        @test all(x -> vb.weights.inv[node_at(box, x)] == 1/8, corners)
        @test all(x -> isapprox(vb.result[node_at(box, x)], vg.result[node_at(big, SVector(1.0, x[2], 1.0))]; atol=1e-14), corners)
        @test all(x -> isapprox(vb.result[node_at(box, x)], vg.result[node_at(big, x + SVector(1.0, 0, 0))]; atol=1e-14),
            [SVector(0.0, y, z) for y ∈ (1/3, 2/3) for z ∈ (0.25, 0.5, 0.75)])
    end

    @testset "Bindings: identical requests bind to one object" begin
        mesh = test_mesh_2d(6, 6)
        U, p, Hv = VectorField(mesh), ScalarField(mesh), VectorField(mesh)
        boundaries = bind_patches((
            U = [Dirichlet(:left, [1.0, 0.0, 0.0]), Zerogradient(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Wall(:top, [0.0, 0.0, 0.0])],
            p = [Zerogradient(:left), Dirichlet(:right, 0.0), Wall(:bottom), Wall(:top)]), mesh)
        schemes = (U = Schemes(divergence=LinearUpwind(), limiter=MFaceBased()), p = Schemes())
        b = Bindings(; mesh, schemes, boundaries, fields=(; U, p))
        ∇U = bind!(b, grad(U))
        @test ∇U isa Grad && ∇U.bcs === specialise(boundaries.U, U, mesh) && ∇U.limiter === schemes.U.limiter
        @test bind!(b, grad(U)) === ∇U && bind!(b, grad(U; limited=false)) !== ∇U && bind!(b, grad(p)) !== ∇U
        @test bind!(b, grad(U; limited=false)) === bind!(b, grad(U; limited=false)) && ∇U.raw === nothing
        # a limited gradient bound after the raw one limits a copy of it
        b3 = Bindings(; mesh, schemes, boundaries, fields=(; U, p))
        r = bind!(b3, grad(U; limited=false))
        @test r.limiter isa NoLimiter && bind!(b3, grad(U)).raw === r && bind!(b3, grad(p)).raw === nothing
        # a second solver setup with another limiter for U binds its own gradient
        b2 = Bindings(; mesh, schemes=(; schemes..., U = Schemes(divergence=LinearUpwind())), boundaries, fields=(; U, p))
        @test bind!(b2, grad(U)).limiter !== ∇U.limiter
        Hvf = bind!(b, face(Hv; bcs=U))
        @test Hvf isa FaceView && Hvf.bcs === specialise(boundaries.U, Hv, mesh) && bind!(b, face(Hv; bcs=U)) === Hvf
        @test bind!(b, face(Hv)) !== Hvf && bind!(b, face(Hv)).bcs === nothing
        mdotf = FaceScalarField(mesh)
        d = bind!(b, div(mdotf))
        @test d isa Div && bind!(b, div(mdotf)) === d && bind!(b, div(mdotf; result=p)).result === p
        @test_throws ArgumentError bind!(b, grad(Hv))
        # an equation reads the declared gradient; its ViscousStress term binds one when none is declared
        nu = FaceScalarField(mesh)
        stress_part(e) = only(p for p ∈ e.eqn.model.terms[2].grad if p isa D.TransposeStress)
        eq(bindings; region=nothing) = Equation(Divergence(mdotf, U) - ViscousStress(nu, U) == 0; name=:U, region, mesh,
            bcs=boundaries.U, schemes=schemes.U, solver=SolverSetup(solver=Bicgstab(), relax=0.8), bindings)
        U_eqn = eq(b)
        @test stress_part(U_eqn).grad === ∇U && U_eqn.eqn.model.terms[1].grad === ∇U && U_eqn.gradients === (∇U,)
        @test stress_part(U_eqn).cell === nothing
        # a limited copy of a declared raw gradient, bound by the equation; a gradient its owner keeps is not computed by readers
        b4 = Bindings(; mesh, schemes, boundaries, fields=(; U, p))
        r4 = bind!(b4, grad(U; limited=false))
        @test eq(b4).gradients === (bind!(b4, grad(U)),) && bind!(b4, grad(U)).raw === r4
        explicit = Equation(Time(U) + Divergence(mdotf, U) == 0; name=:U, mesh, bcs=boundaries.U, schemes=schemes.U, bindings=b4,
            integrator=RK2(), time=Euler())
        @test explicit.gradients === (bind!(b4, grad(U)),)
        fill!(kept!(r4).result.xx.values, 7.0)
        refresh!(r4)
        @test all(==(7.0), r4.result.xx.values) && (grad!(r4); !any(==(7.0), r4.result.xx.values))
        @test occursin("ViscousStress", sprint(show, MIME"text/plain"(), U_eqn))
        own = eq(nothing)
        @test stress_part(own).grad === only(own.gradients) === own.eqn.model.terms[1].grad
        # without a declared gradient the equation binds its own and refreshes it
        c_eqn = Equation(Divergence(mdotf, U) == 0; name=:U, mesh, bcs=boundaries.U, schemes=schemes.U,
            solver=SolverSetup(solver=Bicgstab(), relax=0.8))
        @test only(c_eqn.gradients) === c_eqn.eqn.model.terms[1].grad
        # bound in a region, the term reads the cell view declared there for its face viscosity
        region = Region(:main, mesh, Clock(), (;), nothing)
        nuc = ConstantScalar(1e-3)
        cell_view!(region, nu, nuc)
        U_eqn = eq(b; region)
        @test stress_part(U_eqn).cell === nuc && region.equations == [U_eqn]
    end
end

# NEW SECTION: the facets of an interface and sums by cell

@testset "interface facets: the area, place and normal of a plane, also across periodic patches, gathered on every rank" begin
    host = test_mesh_2d(7, 6; jitter=0.15)
    mesh = backend_mesh(TB, host; periodic_patches=((:bottom, :top),))
    y = [x[2] for x ∈ host.cell_centre]
    φ, ∇φ, X = ScalarField(mesh), VectorField(mesh), mesh.cell_centre
    foreach_cell(i -> φ[i] = 0.5 - (X[i][2] - 0.45), φ) # a plane at 0.45 and the jump of the seam
    foreach_cell(i -> ∇φ[i] = SVector(0.0, X[i][2] < 0.9 && X[i][2] > 0.1 ? -1.0 : 1.0, 0.0), φ)
    facets = interface_facets(mesh)
    @test length(gather!(mesh, interface_facets!(mesh, facets, ∇φ.x, ∇φ))) == 0 # no surface
    interface_facets!(mesh, facets, φ, ∇φ)
    mine = length(facets)
    @test all(>(0), Array(facets.cell))
    gather!(mesh, facets)
    centre, normal, area = map(Array, (facets.centre, facets.normal, facets.area))
    plane = findall(n -> n[2] > 0, normal)
    @test count(>(0), Array(facets.cell)) == mine && length(facets) == length(area)
    @test sum(area[plane]) ≈ 1 && all(k -> centre[k][2] ≈ 0.45, plane)
    @test sum(area) ≈ 2 && all(k -> k ∈ plane || abs(centre[k][2]) < 0.1, eachindex(area)) # the cells at the bottom see the top's below
end

@testset "sum_by_cell! adds in the order of the entries, whatever the backend; cell 0 is left out" begin
    mesh = is_distributed(TB) ? test_mesh_2d(5, 5) : backend_mesh(TB, test_mesh_2d(5, 5))
    q, U = ScalarField(mesh), VectorField(mesh)
    cell = Int32[(7k^2) % 26 for k ∈ 1:4000]
    value = [sin(k)*10.0^(k % 9) for k ∈ 1:4000]
    on(x) = copyto!(similar(mesh.cell_volume, eltype(x), length(x)), x)
    sum_by_cell!(q, on(cell), on(value))
    sum_by_cell!(U, on(cell), on([SVector(v, -v, 0.0) for v ∈ value]))
    expected = [foldl(+, value[cell .== c]; init=0.0) for c ∈ 1:25]
    @test Array(q.values) == expected && Array(U.y.values) == -expected
end
