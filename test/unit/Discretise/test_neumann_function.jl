using XCALibre
using StaticArrays
using LinearAlgebra
using Test

# NeumannFunction prescribes the outward face-normal gradient g = ∇φ⋅n from a user function
# g(coords, time, index): face value φ_P + g δ, diffusive flux Γ g A, convective flux with φ_f

function nf_square_mesh(n; L=1.0)
    P, line = XCALibre.Point, XCALibre.line!
    pts = [P(0.0,0.0,0.0), P(L,0.0,0.0), P(0.0,L,0.0), P(L,L,0.0)]
    edges = [line(pts,1,2,n), line(pts,3,4,n), line(pts,1,3,n), line(pts,2,4,n)]
    patches = [XCALibre.Patch(:left,[3]), XCALibre.Patch(:right,[4]),
        XCALibre.Patch(:bottom,[1]), XCALibre.Patch(:top,[2])]
    XCALibre.UNV2.update_mesh_format(XCALibre.generate!(XCALibre.MeshBuilder2D(pts, edges,
        patches, [XCALibre.quad(edges,[1,2,3,4])])), Int64, Float64)
end

nf_patch(mesh, name) = mesh.boundaries[findfirst(b -> b.name == name, mesh.boundaries)].IDs_range

# gradient stored per local face index, to check the `index` argument
struct NFTable{V} <: XCALibreUserFunctor
    g::V
end
(f::NFTable)(x, t, i) = f.g[i]

const NF_HW = (hardware=Hardware(backend=CPU(), workgroup=1024),)

# harmonic field φ = eˣ sin y and its outward normal derivatives on the four sides
nf_exact(x) = exp(x[1])*sin(x[2])
nf_dx(x) = exp(x[1])*sin(x[2])
nf_dy(x) = exp(x[1])*cos(x[2])

# assemble -∇·∇φ = 0 with the given boundary conditions and solve it directly
function nf_laplace(mesh, BCs; sign=-1, time=0.0)
    config = Configuration(solvers=(T=SolverSetup(solver=Cg(), preconditioner=Jacobi(),
        convergence=1e-8, relax=1.0),), schemes=(T=Schemes(laplacian=Linear),),
        runtime=Runtime(iterations=1, write_interval=-1, time_step=1),
        hardware=NF_HW.hardware, boundaries=(T=BCs,))
    T = ScalarField(mesh)
    lap = Laplacian{Linear}(ConstantScalar(1.0), T)
    eqn = (sign > 0 ? lap : -lap) == Source(ConstantScalar(0.0))
    model = eqn → ScalarEquation(T, BCs)
    discretise!(model, T, config)
    apply_boundary_conditions!(model, BCs, nothing, time, config)
    A = Matrix(model.equation.A.parent); b = copy(model.equation.b)
    A, b, A \ b
end

function nf_laplace_error(n; time=2.0)
    mesh = nf_square_mesh(n)
    (; faces) = mesh
    right = nf_patch(mesh, :right)
    # right: table indexed by the local face index; top: depends on time (t = 2 gives g)
    gright = NFTable([nf_dx(faces.centre[fID]) for fID ∈ right])
    BCs = assign(region=mesh, (T=[
        DirichletFunction(:left, (x, t, i) -> nf_exact(x)),
        NeumannFunction(:right, gright),
        NeumannFunction(:bottom, (x, t, i) -> -nf_dy(x)),
        NeumannFunction(:top, (x, t, i) -> 0.5*t*nf_dy(x))],)).T
    _, _, x = nf_laplace(mesh, BCs; time)
    maximum(abs.(x .- nf_exact.(mesh.cells.centre)))
end

@testset "NeumannFunction manufactured Laplace solution" begin
    e1, e2, e3 = nf_laplace_error(8), nf_laplace_error(16), nf_laplace_error(32)
    order = log2(e2/e3)
    @info "NeumannFunction Laplace errors" e1 e2 e3 order
    @test e3 < e2 < e1
    @test order > 1.8
    # a wrong sign or time convention must not converge
    @test nf_laplace_error(16; time=-2.0) > 100*e2
end

@testset "NeumannFunction face values (scalar and vector)" begin
    mesh = nf_square_mesh(6)
    (; faces, boundary_cellsID) = mesh
    top = nf_patch(mesh, :top)
    gs(x, t, i) = t*x[1] + i
    gv(x, t, i) = SVector(t*x[1], -i, 2.0)
    T, U = ScalarField(mesh), VectorField(mesh)
    T.values .= 1:length(T); U.x.values .= 1:length(U); U.y.values .= -2.0; U.z.values .= 0.5
    for (gsx, gvx) ∈ ((gs, gv), (NFTable([gs(faces.centre[f], 3.0, i) for (i, f) ∈ enumerate(top)]),
            NFTable([gv(faces.centre[f], 3.0, i) for (i, f) ∈ enumerate(top)])))
        BCs = assign(region=mesh, (
            T=[Zerogradient(:left), Zerogradient(:right), Zerogradient(:bottom), NeumannFunction(:top, gsx)],
            U=[Zerogradient(:left), Zerogradient(:right), Zerogradient(:bottom), NeumannFunction(:top, gvx)]))
        Tf, Uf = FaceScalarField(mesh), FaceVectorField(mesh)
        Tf.values .= NaN; Uf.x.values .= NaN; Uf.y.values .= NaN; Uf.z.values .= NaN
        correct_boundaries!(Tf, T, BCs.T, 3.0, NF_HW)
        correct_boundaries!(Uf, U, BCs.U, 3.0, NF_HW)
        for (i, fID) ∈ enumerate(top)
            cID, δ = boundary_cellsID[fID], faces.delta[fID]
            @test Tf[fID] ≈ T[cID] + δ*gs(faces.centre[fID], 3.0, i)
            @test Uf[fID] ≈ U[cID] + δ*gv(faces.centre[fID], 3.0, i)
        end
    end
end

# each assembled term equals the constant-gradient Neumann for a scalar, and Neumann per
# component for a vector; g = 0 equals Zerogradient
@testset "NeumannFunction assembled boundary terms" begin
    mesh = nf_square_mesh(4)
    (; faces, cells, boundary_cellsID) = mesh
    right = nf_patch(mesh, :right)
    mdotf = FaceScalarField(mesh); mdotf.values .= 0.3
    phi, U = ScalarField(mesh), VectorField(mesh)
    g, gv = 1.7, SVector(0.4, -1.1, 2.5)
    nf = NeumannFunction(2, (x, t, i) -> g, right)
    nfv = NeumannFunction(2, (x, t, i) -> gv, right)
    nf0 = NeumannFunction(2, (x, t, i) -> 0.0, right)
    zg = Zerogradient(2, 0, right)
    for sgn ∈ (1, -1)
        sterms = (Laplacian{Linear}(ConstantScalar(0.8), phi), Divergence{Linear}(mdotf, phi),
            Divergence{Upwind}(mdotf, phi), Divergence{LUST}(mdotf, phi),
            Divergence{BoundedUpwind}(mdotf, phi))
        vterms = (Laplacian{Linear}(ConstantScalar(0.8), U), Divergence{Linear}(mdotf, U),
            Divergence{Upwind}(mdotf, U), Divergence{LUST}(mdotf, U),
            Divergence{BoundedUpwind}(mdotf, U))
        for (st0, vt0) ∈ zip(sterms, vterms)
            st = sgn > 0 ? st0 : only(-st0)
            vt = sgn > 0 ? vt0 : only(-vt0)
            for (i, fID) ∈ enumerate(right)
                cID = boundary_cellsID[fID]
                args(term, comp) = (term, Int[], Int[], Float64[], cID, cID, cells, faces, fID, i, comp, 0.0)
                @test nf(args(st, nothing)...) == Neumann(2, g, right)(args(st, nothing)...)
                @test all(nf0(args(st, nothing)...) .== zg(args(st, nothing)...))
                for comp ∈ (XDir(), YDir(), ZDir())
                    @test nfv(args(vt, comp)...) ==
                        Neumann(2, gv[comp.value], right)(args(st, nothing)...)
                end
            end
        end
    end
end

# wall-normal velocity gradient used by the viscous stress and force post-processing
@testset "NeumannFunction boundary normal gradient" begin
    mesh = nf_square_mesh(4)
    (; faces) = mesh
    top = nf_patch(mesh, :top)
    gv(x, t, i) = SVector(t*x[1], i, 0.0)
    bc = NeumannFunction(4, gv, top)
    for (i, fID) ∈ enumerate(top)
        @test XCALibre.Calculate._boundary_sngrad(bc, SVector(1.0, 2.0, 3.0), faces.delta[fID],
            faces.normal[fID], faces, fID, 2.0) == gv(faces.centre[fID], 2.0, i)
    end
end

# full pressure-velocity runs: a zero gradient function reproduces Zerogradient exactly, and a
# prescribed shear at the top of a channel gives the linear profile U = (g y, 0, 0)
function nf_channel_run(mesh, Uout, pin, Utop; iterations=40, Uin=(x, t, i) -> SVector(0.0, 0.0, 0.0))
    model = Physics(time=Steady(), fluid=Fluid{Incompressible}(nu=0.1), turbulence=RANS{Laminar}(),
        energy=Energy{Isothermal}(), domain=mesh)
    BCs = assign(region=mesh, (
        U=[DirichletFunction(:left, Uin), Uout, Wall(:bottom, [0.0,0,0]), Utop],
        p=[pin, Dirichlet(:right, 0.0), Wall(:bottom), Zerogradient(:top)]))
    s(relax) = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-12,
        relax=relax, rtol=1e-12, atol=1e-15)
    config = Configuration(solvers=(U=s(0.8), p=s(0.3)),
        schemes=(U=Schemes(divergence=Upwind), p=Schemes()),
        hardware=Hardware(backend=CPU(), workgroup=1024), boundaries=BCs,
        runtime=Runtime(iterations=iterations, write_interval=-1, time_step=1))
    initialise!(model.momentum.U, [0.0,0,0]); initialise!(model.momentum.p, 0.0)
    run!(model, config; progress=false)
    model
end

@testset "NeumannFunction in the SIMPLE solver" begin
    mesh = nf_square_mesh(8)
    inflow(x, t, i) = SVector(4*x[2]*(1 - x[2]), 0.0, 0.0)
    z3(x, t, i) = SVector(0.0, 0.0, 0.0)
    a = nf_channel_run(mesh, Zerogradient(:right), Zerogradient(:left), Wall(:top, [0.0,0,0]); Uin=inflow)
    b = nf_channel_run(mesh, NeumannFunction(:right, z3), NeumannFunction(:left, (x, t, i) -> 0.0),
        Wall(:top, [0.0,0,0]); Uin=inflow)
    @test a.momentum.U.x.values == b.momentum.U.x.values
    @test a.momentum.U.y.values == b.momentum.U.y.values
    @test a.momentum.p.values == b.momentum.p.values

    # shear-driven layer: inlet and outlet carry the exact profile, top prescribes ∂U/∂n = (g,0,0)
    g = 0.5
    couette(x, t, i) = SVector(g*x[2], 0.0, 0.0)
    m = nf_channel_run(mesh, DirichletFunction(:right, couette), Zerogradient(:left),
        NeumannFunction(:top, (x, t, i) -> SVector(g, 0.0, 0.0)); Uin=couette, iterations=300)
    Uexact = [g*c[2] for c ∈ mesh.cells.centre]
    @test maximum(abs.(m.momentum.U.x.values .- Uexact)) < 1e-6
    @test maximum(abs.(m.momentum.U.y.values)) < 1e-6
end

# density-based solver: ghost states mirror the face value φ_P + g δ (the temperature ghost is the
# face value) and the boundary heat flux is κ g; g = 0 reproduces the zero-gradient states
@testset "NeumannFunction ghost states and wall heat flux" begin
    S = XCALibre.Solvers
    mesh = nf_square_mesh(4)
    (; faces, boundary_cellsID) = mesh
    top = nf_patch(mesh, :top)
    gs(x, t, i) = t*x[1] + i
    gv(x, t, i) = SVector(t*x[1], -i, 0.5)
    bs, bv = NeumannFunction(4, gs, top), NeumannFunction(4, gv, top)
    b0, b0v = NeumannFunction(4, (x, t, i) -> 0.0, top), NeumannFunction(4, (x, t, i) -> SVector(0.0, 0.0, 0.0), top)
    zg = Zerogradient(4, 0, top)
    T = ScalarField(mesh); T.values .= 300.0
    UL, pL, TL, n = SVector(1.0, 2.0, 0.0), 1.0e5, 300.0, SVector(0.0, 1.0, 0.0)
    for (i, fID) ∈ enumerate(top)
        face, δ, c = faces[fID], faces.delta[fID], faces.centre[fID]
        @test S.ghost_velocity(bv, face, UL, n, 2.0, i) ≈ UL + 2δ*gv(c, 2.0, i)
        @test S.ghost_pressure(bs, face, pL, n, 2.0, i) ≈ pL + 2δ*gs(c, 2.0, i)
        @test S.ghost_temperature(bs, face, TL, 2.0, i) ≈ TL + δ*gs(c, 2.0, i)
        @test S.ghost_velocity(b0v, face, UL, n, 2.0, i) == S.ghost_velocity(zg, face, UL, n, 2.0, i)
        @test S.ghost_pressure(b0, face, pL, n, 2.0, i) == S.ghost_pressure(zg, face, pL, n, 2.0, i)
        @test S.ghost_temperature(b0, face, TL, 2.0, i) == S.ghost_temperature(zg, face, TL, 2.0, i)
        cID = boundary_cellsID[fID]
        @test S.wall_heat_flux(bs, 0.03, nothing, T, faces, n, δ, cID, fID, 2.0) ≈ 0.03*gs(c, 2.0, i)
        @test S.wall_heat_flux(b0, 0.03, nothing, T, faces, n, δ, cID, fID, 2.0) == 0.0
    end
end
