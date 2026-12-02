using XCALibre
using StaticArrays
using LinearAlgebra
using Test

# A DirichletFunction must set its boundary face values (and hence the boundary mass flux) on
# every call of the face interpolation, whatever the functor's `steady` field holds: the face
# interpolation of the cell field overwrites boundary faces before the boundary values are applied

function dff_channel_mesh(nx=12, ny=8)
    P, line = XCALibre.Point, XCALibre.line!
    pts = [P(0.0,0.0,0.0), P(2.0,0.0,0.0), P(0.0,1.0,0.0), P(2.0,1.0,0.0)]
    edges = [line(pts,1,2,nx), line(pts,3,4,nx), line(pts,1,3,ny), line(pts,2,4,ny)]
    patches = [XCALibre.Patch(:inlet,[3]), XCALibre.Patch(:outlet,[4]),
        XCALibre.Patch(:bottom,[1]), XCALibre.Patch(:top,[2])]
    XCALibre.UNV2.update_mesh_format(XCALibre.generate!(XCALibre.MeshBuilder2D(pts, edges,
        patches, [XCALibre.quad(edges,[1,2,3,4])])), Int64, Float64)
end

struct DFFInflow{T,S} <: XCALibreUserFunctor
    U::T
    steady::S
end
(f::DFFInflow)(x, t, i) = SVector(f.U*(1 + x[2]), 0.1*sin(pi*x[2]), 0.0)

struct DFFOutletPressure{T,S} <: XCALibreUserFunctor
    p::T
    steady::S
end
(f::DFFOutletPressure)(x, t, i) = f.p*x[2]

dff_inflow(x, t, i) = SVector(1 + x[2], 0.1*sin(pi*x[2]), 0.0)

function dff_run(mesh, Uin, pout; transient)
    model = Physics(time=transient ? Transient() : Steady(),
        fluid=Fluid{Incompressible}(nu=0.05), turbulence=RANS{Laminar}(),
        energy=Energy{Isothermal}(), domain=mesh)
    BCs = assign(region=mesh, (
        U=[DirichletFunction(:inlet, Uin), Zerogradient(:outlet), Wall(:bottom,[0.0,0,0]),
            Wall(:top,[0.0,0,0])],
        p=[Zerogradient(:inlet), DirichletFunction(:outlet, pout), Wall(:bottom), Wall(:top)]))
    s(relax) = SolverSetup(solver=Bicgstab(), preconditioner=Jacobi(), convergence=1e-12,
        relax=relax, rtol=1e-10, atol=1e-14)
    time = transient ? Euler : SteadyState
    config = Configuration(
        solvers=(U=s(transient ? 1.0 : 0.7), p=s(transient ? 1.0 : 0.3)),
        schemes=(U=Schemes(time=time), p=Schemes(time=time)),
        hardware=Hardware(backend=CPU(), workgroup=1024), boundaries=BCs,
        runtime=Runtime(iterations=transient ? 5 : 20, write_interval=-1,
            time_step=transient ? 0.01 : 1))
    initialise!(model.momentum.U, [0.0,0,0]); initialise!(model.momentum.p, 0.0)
    run!(model, config; progress=false)
    model
end

# boundary mass flux of the last run against the prescribed velocity
function dff_mdot_error(mesh, model, Uin)
    (; faces, boundaries) = mesh
    mdotf = model.momentum.mdotf
    inlet = boundaries[findfirst(b -> b.name == :inlet, boundaries)].IDs_range
    maximum(inlet) do fID
        abs(mdotf[fID] - Uin(faces.centre[fID], 0.0, 0)⋅(faces.area[fID]*faces.normal[fID]))
    end
end

@testset "DirichletFunction boundary face values (steady = $steady)" for steady ∈ (true, false)
    mesh = dff_channel_mesh()
    (; faces, boundaries) = mesh
    Uin, pout = DFFInflow(1.0, steady), DFFOutletPressure(0.05, steady)
    BCs = assign(region=mesh, (
        U=[DirichletFunction(:inlet, Uin), Zerogradient(:outlet), Wall(:bottom,[0.0,0,0]),
            Wall(:top,[0.0,0,0])],
        p=[Zerogradient(:inlet), DirichletFunction(:outlet, pout), Wall(:bottom), Wall(:top)]))
    config = (hardware=Hardware(backend=CPU(), workgroup=1024),)
    U, p = VectorField(mesh), ScalarField(mesh)
    Uf, pf = FaceVectorField(mesh), FaceScalarField(mesh)
    inlet = boundaries[findfirst(b -> b.name == :inlet, boundaries)].IDs_range
    outlet = boundaries[findfirst(b -> b.name == :outlet, boundaries)].IDs_range
    # two different cell fields: each face interpolation is followed by the boundary values
    for (Ux, pc) ∈ ((0.0, 0.0), (3.0, -2.0))
        U.x.values .= Ux; p.values .= pc
        interpolate!(Uf, U, config); correct_boundaries!(Uf, U, BCs.U, 0.0, config)
        interpolate!(pf, p, config); correct_boundaries!(pf, p, BCs.p, 0.0, config)
        @test maximum(fID -> norm(Uf[fID] - Uin(faces.centre[fID], 0.0, 0)), inlet) < 1e-14
        @test maximum(fID -> abs(pf[fID] - pout(faces.centre[fID], 0.0, 0)), outlet) < 1e-14
    end
end

@testset "DirichletFunction boundary mass flux ($(transient ? "PISO" : "SIMPLE"))" for transient ∈ (true, false)
    mesh = dff_channel_mesh()
    for steady ∈ (true, false)
        Uin = DFFInflow(1.0, steady)
        model = dff_run(mesh, Uin, DFFOutletPressure(0.05, steady); transient)
        @test dff_mdot_error(mesh, model, Uin) < 1e-12
    end
    model = dff_run(mesh, dff_inflow, (x, t, i) -> 0.05*x[2]; transient)
    @test dff_mdot_error(mesh, model, dff_inflow) < 1e-12
end

# NeumannFunction (zero gradient at present) writes the owner-cell value to its faces
@testset "NeumannFunction boundary face values" begin
    mesh = dff_channel_mesh()
    (; boundaries, boundary_cellsID) = mesh
    for value ∈ (DFFOutletPressure(0.0, false), (x, t, i) -> 0.0)
        BCs = assign(region=mesh, (U=[Zerogradient(:inlet), NeumannFunction(:outlet, value),
            Wall(:bottom,[0.0,0,0]), Wall(:top,[0.0,0,0])],
            p=[Zerogradient(:inlet), NeumannFunction(:outlet, value), Wall(:bottom), Wall(:top)]))
        config = (hardware=Hardware(backend=CPU(), workgroup=1024),)
        U, p = VectorField(mesh), ScalarField(mesh)
        U.x.values .= 1:length(U); U.y.values .= -2; p.values .= 1:length(p)
        Uf, pf = FaceVectorField(mesh), FaceScalarField(mesh)
        Uf.x.values .= NaN; Uf.y.values .= NaN; Uf.z.values .= NaN; pf.values .= NaN
        correct_boundaries!(Uf, U, BCs.U, 0.0, config)
        correct_boundaries!(pf, p, BCs.p, 0.0, config)
        outlet = boundaries[findfirst(b -> b.name == :outlet, boundaries)].IDs_range
        @test all(fID -> Uf[fID] == U[boundary_cellsID[fID]], outlet)
        @test all(fID -> pf[fID] == p[boundary_cellsID[fID]], outlet)
    end
end
