# Boundary conditions: the contract (test_bc over every kind), physical constraints, NeumannFunction, Robin,
# InletOutlet, a BC with host data, DirichletFunction face values and flux, boundary accumulation, periodic patches. Rows on src internals or host matrices run on the CPU only.
include(joinpath(@__DIR__, "common.jl"))
using XCALibre.ModelFramework: ModelEquation, ScalarEquation, VectorEquation, XDir, YDir, ZDir
using XCALibre.Discretise: discretise!, apply_boundary_conditions!
using InteractiveUtils

tight(solver, relax; kw...) = SolverSetup(; solver, relax,
    rtol=1e-8, atol=1e-12, itmax=2000, kw...)

const BP = XCALibre.Discretise.BoundPatch

# face IDs of patch `name` on a host, GPU or distributed mesh
mesh_patch_faces(mesh, name) = (b = get_boundaries(mesh.boundaries); b[findfirst(p -> p.name === name, b)].IDs_range)

# NEW SECTION: the contract of a boundary condition (CPU only)
const CT_MESH = test_mesh_2d(4, 4)
struct DummyBC <: AbstractBoundary end
struct NoLawBC{P,V} <: AbstractBoundary
    patch::P
    value::V
end
cf_scalar(x, t, i) = 0.2*x[2] + t
cf_vector(x, t, i) = SVector(0.3 + x[2], -0.2*x[1], 0.1)

# as a solid region binds it, and the fields it reads there
const OUTER_WALL = (bc = ExternalWall(:left; h=5.0, T_inf=290.0, emissivity=0.8, T_rad=280.0);
    ExternalWall(bc.patch, bc.value, bc.extra_flux, XCALibre.ModelPhysics.ConductionSide(nothing)))
solid_fields(m) = (T=(T = ScalarField(m); T.values .= 300; T), kappaf=(k = FaceScalarField(m); k.values .= 2; k))
read_by(bc::MassFlowInlet) = (; rhof=ConstantScalar(1.2))
read_by(bc) = hasproperty(bc, :own) && !isnothing(bc.own) ? solid_fields(CT_MESH) : (;)

const GAS = XCALibre.ModelPhysics.EnergyOf(SensibleEnthalpy(Tref=300.0), IdealGas(cp=1005.0, gamma=1.4, nu=1e-5))

# every built-in kind but the periodic pair, on the patch test_bc puts it on
const BC_KINDS = (Dirichlet(:left, 1.0), DirichletFunction(:left, cf_scalar), DirichletFunction(:left, cf_vector),
    Dirichlet(:left, 300.0), Extrapolated(:left), FixedHeatFlux(:left, 50.0),
    FixedHeatFlux(:left, 50.0, XCALibre.ModelPhysics.ConductionSide(nothing)),
    Neumann(:left, 0.1), NeumannFunction(:left, cf_scalar), Outlet(:left), Zerogradient(:left), Empty(:left),
    RotatingWall(:left; origin=[0.1, 0.2, 0.0], axis=[0.0, 0.0, 1.0], rpm=60.0), Slip(:left), Symmetry(:left),
    Wall(:left, [0.4, 0.0, 0.0]), Wall(:left), KWallFunction(:left), OmegaWallFunction(:left), NutWallFunction(:left),
    NutMixingLengthWallFunction(:left), InletOutlet(:left, [1.0, 0.0, 0.0]), InletOutlet(:left, 2.0),
    Robin(:left; a=2.0, b=0.5, value=1.5), OUTER_WALL, TotalPressure(:left, 2.0), TotalTemperature(:left, 400.0, GAS),
    TotalPressure(:left, 2e5, GAS, TotalTemperature(:left, 400.0, GAS)), FlowDirection(:left), FlowDirection(:left, [1.0, 0.2, 0.0]),
    Traction(:left, [1.0, 0.2, 0.0]), MassFlowInlet(:left, 0.1, nothing, 2.0), MassFlowInlet(:left, t -> 0.1, SVector(1.0, 0.1, 0.0), 2.0))
const VECTOR_KINDS = (DirichletFunction, RotatingWall, Slip, Symmetry, FlowDirection, MassFlowInlet)
_vector_kind(bc) = any(T -> bc isa T, VECTOR_KINDS) && !(bc isa DirichletFunction && bc.value === cf_scalar) ||
    (hasproperty(bc, :value) && bc.value isa AbstractVector)
bc_leaves(T) = isabstracttype(T) ? reduce(vcat, bc_leaves.(InteractiveUtils.subtypes(T)); init=Any[]) : Any[T]

TB.name === :cpu && @testset "boundary condition contract" begin
    @test_throws "has no field `patch`" check_bc(DummyBC())
    @test_throws XCALibre.ModelFramework.MissingMethodError check_bc(NoLawBC(:left, 0.0))
    @test_throws XCALibre.ModelFramework.MissingMethodError bind_patches((p=[NoLawBC(:left, 0.0),
        Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)],), CT_MESH)
    @test Set(nameof(typeof(bc)) for bc ∈ BC_KINDS) == Set(nameof(T) for T ∈ bc_leaves(AbstractBoundary)
        if Base.moduleroot(parentmodule(T)) === XCALibre && T ∉ (Periodic, XCALibre.Simulate.InterfaceCondition, XCALibre.ModelPhysics.HeatWallFunction)) # test_interface; the eddy diffusivity rows of models.jl
    for bc ∈ BC_KINDS
        test_bc(bc; vector=_vector_kind(bc), fields=read_by(bc), float_types=(Float64,))
    end
    test_bc(Symmetry(:left); vector=false, float_types=(Float32,))
    test_bc(InletOutlet(:left, [1.0, 0.0, 0.0]); float_types=(Float32,))
    # a BC that reads fields, used outside a Region without bind_data; a cell source without a Production source
    bcs = bind_patches((U=[InletOutlet(:left, [1.0, 0.0, 0.0]), Zerogradient(:right), Zerogradient(:bottom),
        Zerogradient(:top)], k=[KWallFunction(:left), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)]), CT_MESH)
    @test_throws "bind_data" Grad(VectorField(CT_MESH); mesh=CT_MESH, bcs=bcs.U)
    @test_throws "Production(S)" XCALibre.Discretise.check_cell_sources(bcs.k, (Source(ScalarField(CT_MESH)),), CT_MESH, :k)
    @test isempty(filter(a -> first(a).name ∈ (:lower, :lower_bounded), Test.detect_ambiguities(XCALibre.Discretise)))
    # conditions bind in patch order, so those of several fields pair patch by patch
    @test map(patch_index, bind_patches((p=[Zerogradient(:top), Zerogradient(:left), Zerogradient(:bottom),
        Zerogradient(:right)],), CT_MESH).p) == map(patch_index, bcs.U)
end

# the boundary rows of a face: inferred and allocation-free, through the shared and a dependent launch
all_patch_rows!(bcs, args, fIDs) = foreach(fID -> XCALibre.Discretise._patch_rows!(bcs, args..., fID), fIDs)
all_face_rows!(bc, args, fIDs, start) = foreach(fID -> XCALibre.Discretise._face_rows!(bc, args..., fID, start), fIDs)
TB.name === :cpu && @testset "boundary kernel body: @inferred, no allocations" begin
    m = CT_MESH
    U = VectorField(m); U.x.values .= 0.7
    mdotf = FaceScalarField(m)
    bcs = specialise(bind_data(bind_patches((U=[InletOutlet(:left, [1.0, 0.0, 0.0]), Wall(:right, [0.0, 0.0, 0.0]),
        Symmetry(:bottom), Zerogradient(:top)],), m), (; U, phif=mdotf), m).U, U, m, :U)
    eqn = ModelEquation(Divergence(Upwind(), mdotf, U) - Laplacian{Linear}(ConstantScalar(0.1), U) == Source(VectorField(m)), VectorEquation(m))
    A = XCALibre.ModelFramework._A(eqn)
    args = (eqn.model.terms, m.faces, m.boundary_cellsID, XCALibre.ModelFramework._nzval(A), eqn.equation.diag_nz,
        eqn.equation.bx, XDir(), 0.0)
    D = XCALibre.Discretise
    shared, io = D.shared(bcs), only(D.dependent(bcs))
    nb = length(m.boundary_cellsID)
    @inferred D._patch_rows!(shared, args..., nb)
    @test XCALibre.Testing._allocations(all_patch_rows!, shared, args, 1:nb) == 0
    start = first(patch_faces(io))
    @inferred D._face_rows!(io, args..., start, start)
    @test XCALibre.Testing._allocations(all_face_rows!, io, args, patch_faces(io), start) == 0
end

# f(fID) at the owner cell of each face of patch `name`, zero elsewhere; host, original cell order
function patch_cells(f, tb, m, name, T)
    out = zeros(T, length(m.cell_volume))
    owner = Array(m.boundary_cellsID)
    for fID ∈ mesh_patch_faces(m, name)
        out[owner[fID]] = f(fID)
    end
    gather_cells(tb, m, out)
end

flow_cells(tb, sim) = [SVector(u..., p) for (u, p) ∈
    zip(host_cells(tb, sim.region.domain, sim[:U]), host_cells(tb, sim.region.domain, sim[:p]))]

bc_args(term, cID, cells, faces, fID, i, comp) = (; term, face=XCALibre.Discretise.BoundaryFace(faces, fID, cID, i), comp)
# (diagonal, right-hand side) of condition `bc` for one term at one face, from its law
coef(bc, a) = XCALibre.Discretise.lower(a.term, bc, XCALibre.Discretise.respond(bc, a.face, 0.0), a.face, a.comp)

# NEW SECTION: physical constraints (functor internals, CPU only)
if TB.name === :cpu
    @testset "physical vector boundary diffusion coefficients" begin
        mesh = test_mesh_3d(5, 5, 5; lengths=(1e-4, 1e-4, 1e-4), integer_type=Int64) # old cavity scale: atol 10eps is absolute
        U = VectorField(mesh)
        initialise!(U, [2.0, 3.0, 4.0])
        term = Laplacian{Linear}(ConstantScalar(2.0), U)
        fID = first(mesh.boundaries[1].IDs_range)
        cID = mesh.boundary_cellsID[fID]
        original = mesh.faces[fID]
        normal = SVector(1.0, 1.0, 0.0)*inv(sqrt(2.0))
        face = Face3D(original.nodes_range, original.ownerCells, original.centre, normal, original.e,
            original.area, original.delta, original.weight)
        faces = copy(mesh.faces)
        faces[fID] = face
        wall_value = SVector(0.5, -0.5, 1.0)
        wall, fixed = Wall(BP(1, fID:fID), wall_value), Dirichlet(BP(1, fID:fID), wall_value)
        rotating = RotatingWall(BP(1, fID:fID), XCALibre.Discretise.RotatingWallValue(origin=SVector(0.0, 0.0, 0.0),
            axis=SVector(0.0, 0.0, 1.0), omega=2π))
        slip, symmetry, extrapolated = Slip(BP(1, fID:fID), 0.0), Symmetry(BP(1, fID:fID), 0.0), Extrapolated(BP(1, fID:fID), 0.0)
        laplacian_ap = -term.sign[1]*term.flux[fID]*face.area/face.delta
        vn = dot(U[cID], normal)*normal
        for component ∈ (XDir(), YDir(), ZDir())
            args = bc_args(term, cID, mesh.cells, faces, fID, 1, component)
            @test coef(wall, args) == coef(fixed, args)
            @test coef(slip, args) == coef(symmetry, args)
            ac, su = coef(slip, args)
            @test ac*U[cID][component.value] - su ≈ laplacian_ap*vn[component.value] atol=10eps(Float64)
        end

        Uf = FaceVectorField(mesh)
        n = original.normal
        for bc ∈ (slip, symmetry)
            XCALibre.Discretise.boundary_interpolation!(bc, Uf, U, XCALibre.Discretise.NeighbourCells(mesh), 0.0, fID)
            @test Uf[fID] ≈ U[cID] - dot(U[cID], n)*n
            @test dot(Uf[fID], n) ≈ 0.0 atol=10eps(Float64)
        end

        phi = ScalarField(mesh)
        initialise!(phi, 7.0)
        phif = FaceScalarField(mesh)
        XCALibre.Discretise.boundary_interpolation!(symmetry, phif, phi, XCALibre.Discretise.NeighbourCells(mesh), 0.0, fID)
        @test phif[fID] == phi[cID]

        ex_ap, ex_su = coef(extrapolated, bc_args(Laplacian{Linear}(ConstantScalar(2.0), phi), cID, mesh.cells, faces, fID, 1, nothing))
        @test ex_ap != 0.0
        @test ex_ap*phi[cID] - ex_su == 0.0

        previous = copy(phi.values)
        phi[cID] = 9.0
        pressure_flux = FaceScalarField(mesh)
        initialise!(pressure_flux, 2.0)
        corrected_flux = FaceScalarField(mesh)
        expected_correction = (-pressure_flux[fID]*original.area/original.delta)*(phi[cID] - previous[cID])
        for (velocity, expected) ∈ ((Zerogradient(BP(1, fID:fID), 0.0), expected_correction), (Dirichlet(BP(1, fID:fID), wall_value), 0.0))
            p_eqn = Equation(Laplacian(pressure_flux, phi) == 0; name=:p, mesh, bcs=(extrapolated,), schemes=Schemes(),
                solver=SolverSetup(solver=Cg(), preconditioner=Jacobi()), relaxation=FieldRelaxation(), velocity=(velocity,))
            copyto!(p_eqn.method.reference, previous)
            initialise!(corrected_flux, 0.0)
            add_flux!(corrected_flux, p_eqn)
            @test corrected_flux[fID] ≈ expected
        end

        mdot = FaceScalarField(mesh)
        for scheme ∈ (Linear(), Upwind(), LUST(), Bounded(Upwind())), flux ∈ (-3.0, 3.0)
            mdot[fID] = flux
            vector_term, scalar_term = Divergence(scheme, mdot, U), Divergence(scheme, mdot, phi)
            for component ∈ (XDir(), YDir(), ZDir())
                args = bc_args(vector_term, cID, mesh.cells, faces, fID, 1, component)
                k = component.value
                coefficients = coef(symmetry, args)
                @test coefficients == coef(slip, args)
                if scheme isa Bounded
                    @test coef(wall, args) == coef(fixed, args)
                    wall_ac, wall_su = coef(wall, args)
                    @test wall_ac*U[cID][k] - wall_su ≈ flux*(wall_value[k] - U[cID][k])
                    rot_ac, rot_su = coef(rotating, args)
                    @test rot_ac*U[cID][k] - rot_su ≈ flux*(rotating.value(face.centre)[k] - U[cID][k])
                end
                ac, su = coefficients
                vc = U[cID]
                vp = vc - dot(vc, normal)*normal
                @test ac*vc[k] - su ≈ (scheme isa Bounded ? flux*(vp[k] - vc[k]) : flux*vp[k])
            end
            args = bc_args(scalar_term, cID, mesh.cells, faces, fID, 1, nothing)
            coefficients = coef(symmetry, args)
            @test coefficients == coef(slip, args)
            ac, su = coefficients
            @test ac*phi[cID] - su ≈ (scheme isa Bounded ? 0.0 : flux*phi[cID])
        end
    end
end

# NEW SECTION: bind, the boundary value in the element type of its field
const A_FACE = (m = test_mesh_2d(2, 2); XCALibre.Discretise.Here(XCALibre.Discretise.BoundaryFace(m.faces, 1, m.boundary_cellsID[1], 1), nothing, 0.0))
if TB.name === :cpu
    @testset "specialise to the field element type" begin
        m = test_mesh_2d(2, 2)
        U, p = VectorField(m), ScalarField(m)
        patches(bcs) = Tuple(XCALibre.Discretise.bind_patches(bcs, m))
        su = specialise(patches([Wall(:left), Wall(:right, (1, 0, 0)), Dirichlet(:bottom, 0), Zerogradient(:top)]), U, m, :U)
        @test su[1].value === SVector(0.0, 0.0, 0.0) && su[2].value === SVector(1.0, 0.0, 0.0) && su[3].value === SVector(0.0, 0.0, 0.0)
        @test boundary_law(su[1], A_FACE) isa Value
        @test specialise(su, U, m, :U) === su
        sp = specialise(patches([Wall(:left), Dirichlet(:bottom, 1)]), p, m, :p)
        @test sp[1].value === 0.0 && sp[2].value === 1.0 && boundary_law(sp[1], A_FACE) isa Gradient
        message(bcs, φ, name) = try specialise(patches(bcs), φ, m, name); "" catch e; e isa ArgumentError ? e.msg : "" end
        @test occursin("Dirichlet(:bottom) on field `U`", message([Dirichlet(:bottom, 5.0)], U, :U))
        @test occursin("Dirichlet(:left) on field `p`", message([Dirichlet(:left, [1, 0, 0])], p, :p))
        @test occursin("Wall(:top) on field `p`", message([Wall(:top, 1.0)], p, :p))
    end
end

# NEW SECTION: NeumannFunction, g = ∇φ⋅n from g(coords, time, index)
nf_exact(x) = exp(x[1])*sin(x[2]) # harmonic
nf_dx(x) = exp(x[1])*sin(x[2])
nf_dy(x) = exp(x[1])*cos(x[2])
nf_left(x, t, i) = nf_exact(x)
nf_bottom(x, t, i) = -nf_dy(x)
nf_top(x, t, i) = 0.5*t*nf_dy(x) # t = 2 gives g
nf_gs(x, t, i) = t*x[1] + i
nf_gv(x, t, i) = SVector(t*x[1], -i, 2.0)
nf_gv_ghost(x, t, i) = SVector(t*x[1], -i, 0.5)
nf_gv_sn(x, t, i) = SVector(t*x[1], i, 0.0)
const NF_G, NF_GV = 1.7, SVector(0.4, -1.1, 2.5)
nf_g(x, t, i) = NF_G
nf_gvec(x, t, i) = NF_GV
nf_zero(x, t, i) = 0.0
nf_zero3(x, t, i) = SVector(0.0, 0.0, 0.0)
nf_inflow(x, t, i) = SVector(4*x[2]*(1 - x[2]), 0.0, 0.0)
const NF_SHEAR = 0.5
nf_couette(x, t, i) = SVector(NF_SHEAR*x[2], 0.0, 0.0)
nf_shear(x, t, i) = SVector(NF_SHEAR, 0.0, 0.0)

# gradient stored per local face index, to check the `index` argument
struct NFTable{V} <: XCALibreUserFunctor
    g::V
end
(f::NFTable)(x, t, i) = f.g[i]

# -∇·∇φ = 0 assembled with BCs and solved directly
function nf_laplace(mesh, BCs; time)
    T = ScalarField(mesh)
    model = ModelEquation(-Laplacian{Linear}(ConstantScalar(1.0), T) == Source(ConstantScalar(0.0)), ScalarEquation(mesh))
    discretise!(mesh, model, (T,))
    apply_boundary_conditions!(mesh, model, BCs, nothing, time)
    Matrix(model.equation.A.parent) \ copy(model.equation.b)
end

function nf_laplace_error(n; time=2.0)
    mesh = test_mesh_2d(n, n; integer_type=Int64)
    gright = NFTable([nf_dx(mesh.face_centre[f]) for f ∈ mesh_patch_faces(mesh, :right)])
    BCs = bind_patches((T=[DirichletFunction(:left, nf_left), NeumannFunction(:right, gright),
        NeumannFunction(:bottom, nf_bottom), NeumannFunction(:top, nf_top)],), mesh).T
    maximum(abs.(nf_laplace(mesh, BCs; time) .- nf_exact.(mesh.cells.centre)))
end

const NF_MESH = test_mesh_2d(8, 8)

# steady channel on the unit square: inlet Uin, wall bottom; flow cells (U, p)
function nf_channel(tb, Uin, Uout, pin, Utop; iterations=40)
    m = backend_mesh(tb, NF_MESH)
    model = Physics(flow=Incompressible(), material=Newtonian(nu=0.1), domain=m)
    s(relax) = SolverSetup(solver=Bicgstab(), relax=relax, rtol=1e-12, atol=1e-15)
    boundaries = (U=[Uin isa AbstractBoundary ? Uin : DirichletFunction(:left, Uin), Uout, Wall(:bottom, [0.0, 0.0, 0.0]), Utop],
        p=[pin, Dirichlet(:right, 0.0), Wall(:bottom), Zerogradient(:top)])
    config = Configuration(; solvers=(U=s(0.8), p=s(0.3)), schemes=(U=Schemes(divergence=Upwind()), p=Schemes()), boundaries)
    flow_cells(tb, run!(Simulation(model, config; time=Steady(; iterations, stop_when=Converged(1e-15)), output=nothing)))
end

@testset "NeumannFunction" begin
    if TB.name === :cpu
        @testset "manufactured Laplace solution" begin
            e1, e2, e3 = nf_laplace_error(8), nf_laplace_error(16), nf_laplace_error(32)
            @test e3 < e2 < e1
            @test log2(e2/e3) > 1.8
            @test nf_laplace_error(16; time=-2.0) > 100*e2 # a wrong sign or time convention must not converge
        end

        @testset "face values (scalar and vector)" begin
            mesh = test_mesh_2d(6, 6; integer_type=Int64)
            (; faces, boundary_cellsID) = mesh
            top = mesh_patch_faces(mesh, :top)
            T, U = ScalarField(mesh), VectorField(mesh)
            T.values .= 1:length(T); U.x.values .= 1:length(U); U.y.values .= -2.0; U.z.values .= 0.5
            for (gs, gv) ∈ ((nf_gs, nf_gv), (NFTable([nf_gs(faces.centre[f], 3.0, i) for (i, f) ∈ enumerate(top)]),
                    NFTable([nf_gv(faces.centre[f], 3.0, i) for (i, f) ∈ enumerate(top)])))
                BCs = bind_patches((
                    T=[Zerogradient(:left), Zerogradient(:right), Zerogradient(:bottom), NeumannFunction(:top, gs)],
                    U=[Zerogradient(:left), Zerogradient(:right), Zerogradient(:bottom), NeumannFunction(:top, gv)]), mesh)
                Tf, Uf = FaceScalarField(mesh), FaceVectorField(mesh)
                Tf.values .= NaN; Uf.x.values .= NaN; Uf.y.values .= NaN; Uf.z.values .= NaN
                correct_boundaries!(mesh, Tf, T, BCs.T, 3.0)
                correct_boundaries!(mesh, Uf, U, BCs.U, 3.0)
                for (i, fID) ∈ enumerate(top)
                    cID, δ = boundary_cellsID[fID], faces.delta[fID]
                    @test Tf[fID] ≈ T[cID] + δ*nf_gs(faces.centre[fID], 3.0, i)
                    @test Uf[fID] ≈ U[cID] + δ*nf_gv(faces.centre[fID], 3.0, i)
                end
            end
        end

        # scalar terms equal Neumann with the constant g, vector terms Neumann per component; g = 0 equals Zerogradient
        @testset "assembled boundary terms" begin
            mesh = test_mesh_2d(4, 4; integer_type=Int64)
            (; faces, cells, boundary_cellsID) = mesh
            right = mesh_patch_faces(mesh, :right)
            mdotf = FaceScalarField(mesh); mdotf.values .= 0.3
            phi, U = ScalarField(mesh), VectorField(mesh)
            nf, nfv, nf0 = NeumannFunction(BP(2, right), nf_g), NeumannFunction(BP(2, right), nf_gvec), NeumannFunction(BP(2, right), nf_zero)
            zg = Zerogradient(BP(2, right), 0)
            for sgn ∈ (1, -1)
                sterms = (Laplacian{Linear}(ConstantScalar(0.8), phi), Divergence(Linear(), mdotf, phi),
                    Divergence(Upwind(), mdotf, phi), Divergence(LUST(), mdotf, phi), Divergence(Bounded(Upwind()), mdotf, phi))
                vterms = (Laplacian{Linear}(ConstantScalar(0.8), U), Divergence(Linear(), mdotf, U),
                    Divergence(Upwind(), mdotf, U), Divergence(LUST(), mdotf, U), Divergence(Bounded(Upwind()), mdotf, U))
                for (st0, vt0) ∈ zip(sterms, vterms)
                    st, vt = sgn > 0 ? (st0, vt0) : (-st0, -vt0)
                    for (i, fID) ∈ enumerate(right)
                        cID = boundary_cellsID[fID]
                        sargs = bc_args(st, cID, cells, faces, fID, i, nothing)
                        @test coef(nf, sargs) == coef(Neumann(BP(2, right), NF_G), sargs)
                        @test all(coef(nf0, sargs) .== coef(zg, sargs))
                        for comp ∈ (XDir(), YDir(), ZDir())
                            @test coef(nfv, bc_args(vt, cID, cells, faces, fID, i, comp)) == coef(Neumann(BP(2, right), NF_GV[comp.value]), sargs)
                        end
                    end
                end
            end
        end

        # wall-normal velocity gradient of the viscous stress and force post-processing
        @testset "boundary normal gradient" begin
            mesh = test_mesh_2d(4, 4; integer_type=Int64)
            (; faces, boundary_cellsID) = mesh
            top = mesh_patch_faces(mesh, :top)
            bc = NeumannFunction(BP(4, top), nf_gv_sn)
            for (i, fID) ∈ enumerate(top)
                face = XCALibre.Discretise.BoundaryFace(faces, fID, boundary_cellsID[fID], i)
                @test normal_gradient(bc, XCALibre.Discretise.respond(bc, face, 2.0), SVector(1.0, 2.0, 3.0), face) ==
                    nf_gv_sn(faces.centre[fID], 2.0, i)
            end
        end

        # the terms of a gas state: every condition gives its ghost state and heat flow by its law
        @testset "boundary fluxes of a gas state" begin
            D = XCALibre.Discretise
            mesh = test_mesh_2d(4, 4; integer_type=Int64)
            (; faces, boundary_cellsID) = mesh
            top = mesh_patch_faces(mesh, :top)
            U, T, p, rho = VectorField(mesh), ScalarField(mesh), ScalarField(mesh), ScalarField(mesh)
            initialise!(U, [1.0, 2.0, 0.0]); T.values .= 300.0; p.values .= 1.0e5; rho.values .= ρP = 1.0e5/(287.0*300.0)
            gradU, gradT = TensorField(mesh), VectorField(mesh)
            Uf = FaceVectorField(mesh); initialise!(Uf, [1.0, 2.0, 0.0])
            κ = fill(0.03, length(faces))
            law = XCALibre.ModelPhysics.PerfectGas(Float64, IdealGas(nu=1e-5, cp=1004.5, gamma=1.4))
            g = (; U, T, p, rho, gradU, gradT, Uf, law, gravity=nothing)
            step = (; time=2.0)
            W = StateField((; rho, rhoU=U, rhoE=p))
            inviscid, viscous = map(F -> Operator(F, W, 1, Divergence(Upwind())), (InviscidFlux(Rusanov(), g), ViscousFlux(zero(κ), κ, g)))
            flux(t, face, bcs...) = D.patch_flux(t, NamedTuple{(:U, :p, :T)}(bcs), face, step)
            P = BP(4, top)
            zg, wall = Zerogradient(P, 0), Wall(P, SVector(0.0, 0.0, 0.0))
            bv, bs = NeumannFunction(P, nf_gv_ghost), NeumannFunction(P, nf_gs)
            UP, pP, TP = U[1], 1.0e5, 300.0
            state(ρ, U, p) = XCALibre.ModelPhysics.gas_state(law, ρ, U, p)
            for (i, fID) ∈ enumerate(top)
                face = D.BoundaryFace(faces, fID, boundary_cellsID[fID], i)
                (; delta, centre, area, normal) = face
                gs = nf_gs(centre, 2.0, i)
                # velocity and pressure mirrored about the face value, the temperature the face value itself
                pR = pP + 2delta*gs
                ghost = XCALibre.ModelPhysics.riemann_flux(Rusanov(), law, state(ρP, UP, pP),
                    state(pR/(287.0*(TP + delta*gs)), UP + 2delta*nf_gv_ghost(centre, 2.0, i), pR), normal, area)
                @test all(flux(inviscid, face, bv, bs, bs) .≈ ghost)
                @test flux(inviscid, face, wall, bs, bs) == (0.0, pP*area*normal, 0.0)
                @test flux(inviscid, face, Slip(P, 0), bs, bs) == (0.0, pP*area*normal, 0.0)
                @test flux(inviscid, face, Empty(P, 0), Empty(P, 0), Empty(P, 0)) == (0.0, zero(normal), 0.0)
                @test flux(inviscid, face, zg, Robin(P, (; a=1.0, b=0.0, value=2.0e5)), zg) == flux(inviscid, face, zg, Dirichlet(P, 2.0e5), zg)
                for (bc, q) ∈ ((bs, 0.03*gs), (NeumannFunction(P, nf_zero), 0.0), (FixedHeatFlux(P, 50.0), 50.0),
                        (Empty(P, 0), 0.0), (Dirichlet(P, 310.0), 0.03*10/delta), (Robin(P, (; a=1.0, b=0.0, value=310.0)), 0.03*10/delta))
                    @test last(flux(viscous, face, zg, zg, bc)) ≈ q*area
                end
            end
        end
    end

    # zero gradient function reproduces Zerogradient exactly; a top shear gives U = (g y, 0, 0)
    @testset "SIMPLE: zero function equals Zerogradient, Wall(:top) on U is no-slip, shear-driven layer" begin
        a = on_backend(tb -> nf_channel(tb, nf_inflow, Zerogradient(:right), Zerogradient(:left),
            Wall(:top, [0.0, 0.0, 0.0])); rtol=1e-6)
        b = on_backend(tb -> nf_channel(tb, nf_inflow, NeumannFunction(:right, nf_zero3), NeumannFunction(:left, nf_zero),
            Wall(:top, [0.0, 0.0, 0.0])); rtol=1e-6)
        @test a == b
        if TB.name === :cpu # the device shows the function conditions match with a and b
            @test on_backend(tb -> nf_channel(tb, nf_inflow, Zerogradient(:right), Zerogradient(:left), Wall(:top)); rtol=1e-6) == a
            c = on_backend(tb -> nf_channel(tb, nf_couette, DirichletFunction(:right, nf_couette), Zerogradient(:left),
                NeumannFunction(:top, nf_shear); iterations=300); rtol=1e-6)
            @test maximum(abs(v[1] - NF_SHEAR*x[2]) for (v, x) ∈ zip(c, NF_MESH.cells.centre)) < 1e-6
            @test maximum(v -> abs(v[2]), c) < 1e-6
        end
    end
end

# NEW SECTION: a BC with host data: setup, prepare! and kernel_view (the neural-network inlet)
struct NNInlet{P,N,T} <: AbstractBoundary
    patch::P
    network::N
    Umax::T
    H::T
end
struct Parabola # host-only parameters, as a network's
    w::Vector{Float64}
end
(n::Parabola)(h) = n.w[1] .* h .* (1 .- h)
XCALibre.Discretise.fields(bc::NNInlet, patch) = (height=face_array(patch, 1), Ux=face_array(patch))
@maths function XCALibre.Discretise.prepare!((; height, Ux, network, Umax, H, centre)::NNInlet)
    map!(c -> c[2]/H, vec(height), centre)
    Ux .= Umax .* vec(network(height))
end
XCALibre.Discretise.kernel_view(bc::NNInlet) = NNInlet(bc.patch, nothing, bc.Umax, bc.H)
@maths XCALibre.boundary_law((; Ux)::NNInlet) = Value(SVector(Ux, 0, 0))

@testset "a BC with setup, prepare! and a host network equals the same profile as a DirichletFunction" begin
    a = on_backend(tb -> nf_channel(tb, nf_inflow, Zerogradient(:right), Zerogradient(:left), Wall(:top)); rtol=1e-6)
    # the inlet's own launch sums a corner cell's boundary rows in another order (zero-gradient faces carry the stress)
    @test maxdiff(on_backend(tb -> nf_channel(tb, NNInlet(:left, Parabola([4.0]), 1.0, 1.0), Zerogradient(:right),
        Zerogradient(:left), Wall(:top)); rtol=1e-6), a) < 1e-12*maximum(norm, a)
end

# a BC whose input is a flow quantity: the pressure and velocity of its patch cells, packed in prepare!
struct PressureLift{P,T} <: AbstractBoundary
    patch::P
    c::T
end
XCALibre.Discretise.fields(bc::PressureLift, patch) = (X=FeatureBuffer(patch, (:p, :U, :cell_volume)), Ux=face_array(patch))
@maths XCALibre.Discretise.prepare!((; X, Ux, c)::PressureLift) = (pack!(X); Ux .= c .* view(X.data, 1, :))
@maths XCALibre.boundary_law((; Ux)::PressureLift) = Value(SVector(Ux, 0, 0))

@testset "a BC's features on its patch: the values of its cells, packed by prepare!" begin
    m = backend_mesh(TB, NF_MESH)
    p, U = ScalarField(m), VectorField(m)
    initialise!(m, p, (x, y, z) -> 1 + x + 2y)
    initialise!(U, [0.5, -0.25, 0.0])
    bcs = XCALibre.Discretise.bind_data(bind_patches((U=[PressureLift(:top, 2.0), (Zerogradient(n) for n ∈ (:left, :right, :bottom))...],), m), (; p, U), m)
    XCALibre.Discretise.prepare_boundaries!(bcs, m, Clock(Float64))
    lift = only(b for b ∈ bcs.U if b isa PressureLift)
    data = XCALibre.Discretise.patch_data(lift)
    cells = Array(m.boundary_cellsID)[patch_faces(lift)]
    @test data.X.labels == ["p", "Ux", "Uy", "Uz", "cell_volume"] && size(data.X.data) == (5, length(cells))
    @test Array(data.X.data[1, :]) == Array(p.values)[cells] && all(==(0.5), Array(data.X.data[2, :]))
    @test Array(data.X.data[5, :]) == Array(m.cell_volume)[cells]
    @test Array(data.Ux) == 2 .* Array(p.values)[cells]
    @test_throws "not a field of the region" XCALibre.Discretise.bind_data(bind_patches((U=[PressureLift(:top, 2.0),
        (Zerogradient(n) for n ∈ (:left, :right, :bottom))...],), m), (; U), m)
    # in a run, the kernels read its data without the buffer's fields: with c = 0 it is a no-slip wall
    a = nf_channel(TB, nf_inflow, Zerogradient(:right), Zerogradient(:left), Dirichlet(:top, [0.0, 0.0, 0.0]))
    @test maxdiff(nf_channel(TB, nf_inflow, Zerogradient(:right), Zerogradient(:left), PressureLift(:top, 0.0)), a) <
        1e-10*maximum(norm, a)
end

# NEW SECTION: Robin a φ + b ∇φ⋅n = value
const ROBIN_LIMITS = (
    ("Dirichlet, Zerogradient",
        [Robin(:left, a=1.0, b=0.0, value=50.0), Robin(:right, a=0.0, b=1.0, value=0.0),
            Robin(:bottom, a=1.0, b=0.0, value=10.0), Robin(:top, a=0.0, b=1.0, value=0.0)],
        [Dirichlet(:left, 50.0), Zerogradient(:right), Dirichlet(:bottom, 10.0), Zerogradient(:top)]),
    ("Dirichlet, Neumann, Zerogradient",
        [Robin(:left, a=1.0, b=0.0, value=50.0), Robin(:right, a=0.0, b=1.0, value=2.0),
            Robin(:bottom, a=1.0, b=0.0, value=10.0), Robin(:top, a=0.0, b=1.0, value=0.0)],
        [Dirichlet(:left, 50.0), Neumann(:right, 2.0), Dirichlet(:bottom, 10.0), Zerogradient(:top)]))

# assembled `terms(T) == 0` with boundary conditions `bcs`
function robin_equation(mesh, bcs, terms; fields=(;))
    bcs = XCALibre.Discretise.bind_data(bind_patches((T=bcs,), mesh), fields, mesh).T
    T = ScalarField(mesh)
    eqn = ModelEquation(terms(T) == Source(ConstantScalar(0.0)), ScalarEquation(mesh))
    discretise!(mesh, eqn, (T,); clock=Clock(Float64; dt=1.0))
    apply_boundary_conditions!(mesh, eqn, bcs, nothing, 0.0)
    eqn.equation
end

const ROBIN_MESH = test_mesh_2d(8, 8) # orthogonal, as the assembled-matrix rows

# steady conduction with T boundary conditions `bcs`
function robin_conduction(tb, bcs)
    m = backend_mesh(tb, ROBIN_MESH)
    model = Physics(material=ConductingSolid(kappa=10.0, cp=500.0, rho=8000.0), energy=Conduction(), domain=m)
    config = Configuration(solvers=(T=tight(Cg(), 1.0),), schemes=(T=Schemes(),), boundaries=(T=bcs,), initial=(T=15.0,))
    host_cells(tb, m, run!(Simulation(model, config; time=Steady(iterations=2, stop_when=Converged(1e-15)), output=nothing))[:T])
end

@testset "Robin" begin
    if TB.name === :cpu
        @testset "assembled matrices" begin
            mesh = test_mesh_2d(3, 3; integer_type=Int64) # unit square: cell width 1/3, boundary δ = 1/6
            lap = T -> -Laplacian{Linear}(ConstantScalar(1.0), T)
            (_, robin, reference), (_, robin_div, reference_div) = ROBIN_LIMITS
            r, d = (robin_equation(mesh, bcs, lap) for bcs ∈ (robin, reference))
            @test r.A.parent ≈ d.A.parent
            @test r.b ≈ d.b

            # a = b = 1 on the left: ap = Γ A a/(a δ + b); cell 1 (left-bottom) adds right and top faces, Γ A/δ = 1
            mixed = [Robin(:left, a=1.0, b=1.0, value=100.0), Zerogradient(:right), Zerogradient(:bottom), Zerogradient(:top)]
            m = robin_equation(mesh, mixed, lap)
            @test m.A.parent[1, 1] ≈ 1.0 + 1.0 + (1/3)/(1/6 + 1.0)

            mdotf = FaceScalarField(mesh)
            mdotf.values .= [(-1)^i*0.1*i for i ∈ eachindex(mdotf.values)]
            for scheme ∈ (Linear(), Upwind(), LUST(), Bounded(Upwind()))
                r, d = (robin_equation(mesh, bcs,
                    T -> Divergence(scheme, mdotf, T) - Laplacian{Linear}(ConstantScalar(1.0), T)) for bcs ∈ (robin_div, reference_div))
                @test r.A.parent ≈ d.A.parent
                @test r.b ≈ d.b
            end
            for scheme ∈ (SteadyState, Euler)
                r, d = (robin_equation(mesh, bcs,
                    T -> Time{scheme}(T) - Laplacian{Linear}(ConstantScalar(1.0), T)) for bcs ∈ (robin, reference))
                @test r.A.parent ≈ d.A.parent
                @test r.b ≈ d.b
            end
            @test_throws ArgumentError Robin(:left, a=0.0, b=0.0, value=1.0)
        end

        @testset "InletOutlet equals Dirichlet on inflow and Outlet on outflow" begin
            mesh = test_mesh_2d(3, 3; integer_type=Int64)
            mdotf = FaceScalarField(mesh)
            U = VectorField(mesh)
            io = [InletOutlet(n, 5.0) for n ∈ (:left, :right, :bottom, :top)]
            # U along x enters at the left; tangential faces count as outflow
            for (Ux, inlet) ∈ ((1.0, :left), (-1.0, :right))
                initialise!(U, [Ux, 0.0, 0.0])
                mdotf.values .= [Ux*n[1]*a for (n, a) ∈ zip(mesh.faces.normal, mesh.faces.area)]
                ref = [n === inlet ? Dirichlet(n, 5.0) : Outlet(n) for n ∈ (:left, :right, :bottom, :top)]
                for scheme ∈ (Linear(), Upwind())
                    r, d = (robin_equation(mesh, bcs,
                        T -> Divergence(scheme, mdotf, T) - Laplacian{Linear}(ConstantScalar(1.0), T); fields=(; U, phif=mdotf))
                        for bcs ∈ (io, ref))
                    @test r.A.parent ≈ d.A.parent
                    @test r.b ≈ d.b
                end
            end
        end
    end

    @testset "conduction with Robin limits equals $name" for (name, robin, reference) ∈ ROBIN_LIMITS
        r = on_backend(tb -> robin_conduction(tb, robin); rtol=1e-6)
        d = on_backend(tb -> robin_conduction(tb, reference); rtol=1e-6)
        @test maxdiff(r, d) <= 1e-6*scale(d)
    end
end

# NEW SECTION: DirichletFunction sets its boundary faces on every interpolation, whatever its `steady` field holds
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
dff_outlet(x, t, i) = 0.05*x[2]

const DFF_MESH = test_mesh_2d(12, 8; lengths=(2.0, 1.0))

dff_bcs(Uin, pout) = (
    U=[DirichletFunction(:left, Uin), Zerogradient(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Wall(:top, [0.0, 0.0, 0.0])],
    p=[Zerogradient(:left), DirichletFunction(:right, pout), Wall(:bottom), Wall(:top)])

# for two cell states in turn: (U_f, Uin) at the inlet cells and (p_f, pout) at the outlet cells
function dff_faces(tb, Uin, pout)
    m = backend_mesh(tb, DFF_MESH)
    U, p = VectorField(m), ScalarField(m)
    bcs = bind_patches(dff_bcs(Uin, pout), m)
    Uf, pf = FaceView(U; mesh=m, bcs=bcs.U), FaceView(p; mesh=m, bcs=bcs.p)
    fc = Array(m.face_centre)
    states = map(((0.0, 0.0), (3.0, -2.0))) do (Ux, pc)
        initialise!(U, [Ux, 0.0, 0.0]); initialise!(p, pc)
        interpolate!(Uf); interpolate!(pf)
        ux, uy, uz, pv = Array(Uf.result.x.values), Array(Uf.result.y.values), Array(Uf.result.z.values), Array(pf.result.values)
        inlet = patch_cells(f -> SVector(ux[f], uy[f], uz[f], Uin(fc[f], 0.0, 0)...), tb, m, :left, SVector{6,Float64})
        outlet = patch_cells(f -> SVector(pv[f], pout(fc[f], 0.0, 0)), tb, m, :right, SVector{2,Float64})
        (inlet, outlet)
    end
    (states[1]..., states[2]...)
end
dff_uerr(v) = norm(SVector(v[1] - v[4], v[2] - v[5], v[3] - v[6]))

# channel run (PISO or SIMPLE): (mass flux, Uin⋅S) at the inlet cells
function dff_flux(tb, Uin, pout; transient)
    m = backend_mesh(tb, DFF_MESH)
    model = Physics(flow=Incompressible(), material=Newtonian(nu=0.05), domain=m)
    s(relax) = SolverSetup(solver=Bicgstab(), relax=relax, rtol=1e-10, atol=1e-14)
    config = Configuration(solvers=(U=s(transient ? 1.0 : 0.7), p=s(transient ? 1.0 : 0.3)),
        schemes=(U=Schemes(), p=Schemes()), boundaries=dff_bcs(Uin, pout))
    time = transient ? Transient(dt=0.01, iterations=5) : Steady(iterations=20, stop_when=Converged(1e-15))
    sim = run!(Simulation(model, config; time, output=nothing))
    mdot, fc = Array(flux_of(sim).values), Array(m.face_centre)
    area, normal = Array(m.face_area), Array(m.face_normal)
    patch_cells(f -> SVector(mdot[f], Uin(fc[f], 0.0, 0)⋅(area[f]*normal[f])), tb, m, :left, SVector{2,Float64})
end

@testset "DirichletFunction" begin
    @testset "boundary face values (steady = $steady)" for steady ∈ (true, false)
        r = on_backend(tb -> dff_faces(tb, DFFInflow(1.0, steady), DFFOutletPressure(0.05, steady)); rtol=1e-12)
        for (inlet, outlet) ∈ (r[1:2], r[3:4])
            @test count(v -> v[4] != 0, inlet) == count(v -> v[2] != 0, outlet) == 8 # every patch face read
            @test maximum(dff_uerr, inlet) < 1e-14
            @test maximum(v -> abs(v[1] - v[2]), outlet) < 1e-14
        end
    end

    @testset "boundary mass flux ($(transient ? "PISO" : "SIMPLE"))" for transient ∈ (true, false)
        for (Uin, pout) ∈ on_device(((DFFInflow(1.0, true), DFFOutletPressure(0.05, true)),
                (DFFInflow(1.0, false), DFFOutletPressure(0.05, false)), (dff_inflow, dff_outlet)), 1)
            r = on_backend(tb -> dff_flux(tb, Uin, pout; transient); rtol=1e-10)
            @test count(v -> v[2] != 0, r) == 8 # every inlet face read
            @test maximum(v -> abs(v[1] - v[2]), r) < 1e-12
        end
    end
end

# NEW SECTION: a face whose centre is beside the normal through the centre of its cell
@testset "a face takes the value beside the centre of its cell" begin
    slanted = test_mesh_2d(8, 8; skew=0.4, jitter=0.2)
    right = mesh_patch_faces(slanted, :right)
    n = slanted.faces.normal[first(right)]
    t = SVector(-n[2], n[1], 0.0)
    along(x) = (1 + 0.8(t ⋅ x))*t # no flow through the wall and no shear
    values = on_backend(rtol=1e-12) do tb
        m = backend_mesh(tb, slanted)
        U, Uf = VectorField(m), FaceVectorField(m)
        initialise!(m, U, (x, y, z) -> along(SVector(x, y, z)))
        correct_boundaries!(m, Uf, U, bind_patches((U=patch_bcs(slanted, Slip),), m).U, 0.0)
        F = map(φ -> Array(φ.values), (Uf.x, Uf.y))
        patch_cells(f -> SVector(F[1][f], F[2][f]), tb, m, :right, SVector{2,Float64})
    end
    @test values[slanted.boundary_cellsID[right]] ≈ [along(x)[SVector(1, 2)] for x ∈ slanted.faces.centre[right]]
    # what a field declares of its values holds at the faces
    if TB.name === :cpu
        k, kf = ScalarField(slanted), FaceScalarField(slanted)
        initialise!(slanted, k, (x, y, z) -> 1e-9 + max(0.0, x - 0.4y - 0.5)^2)
        bcs = XCALibre.Discretise.bind_data(bind_patches((; k=patch_bcs(slanted, Zerogradient)), slanted), (; k), slanted, Physics(flow=Incompressible(), material=Newtonian(nu=1e-5), turbulence=KOmega(), domain=slanted)).k
        correct_boundaries!(slanted, kf, k, bcs, 0.0)
        @test all(f -> kf[f] > 0, 1:length(slanted.boundary_cellsID))
    end
end

# NEW SECTION: boundary accumulation per owner cell in face order (no atomics): bitwise for any schedule (CPU only)
ba_noise(n, s) = [rem(sin(12.9898i + 78.233s)*43758.5453, 1.0) for i ∈ 1:n] # deterministic values in (-1, 1)
ba_quads() = test_mesh_2d(30, 12; skew=0.2, jitter=0.2)
const BA_WORKGROUPS = (1, 3, 16, AutoTune())

function ba_steady(workgroup, iterations)
    mesh = test_mesh_2d(24, 8; lengths=(0.06, 0.02), jitter=0.1)
    model = Physics(flow=Incompressible(), material=Newtonian(nu=1e-3), domain=mesh)
    boundaries = (
        U=[Dirichlet(:left, [0.5, 0.0, 0.0]), Extrapolated(:right), Wall(:bottom, [0.0, 0.0, 0.0]), Symmetry(:top)],
        p=[Extrapolated(:left), Dirichlet(:right, 0.0), Extrapolated(:bottom), Symmetry(:top)])
    solvers = (U=SolverSetup(solver=Bicgstab(), relax=0.8, rtol=1e-1),
        p=SolverSetup(solver=Cg(), preconditioner=Jacobi(), relax=0.2, rtol=1e-2))
    config = Configuration(; algorithm=SIMPLE(ncorrectors=1), solvers, boundaries, initial=(U=[0.5, 0.0, 0.0], p=0.0),
        schemes=(U=Schemes(divergence=Linear()), p=Schemes(gradient=LeastSquares())))
    sim = run!(Simulation(model, config; time=Steady(; iterations, stop_when=Converged(1e-15)), output=nothing, workgroup))
    (copy(sim[:U].x.values), copy(sim[:U].y.values), copy(sim[:p].values)),
        [copy(getproperty(sim.log, k).initial_residual) for k ∈ (:Ux, :Uy, :p)]
end

if TB.name === :cpu
    @testset "boundary accumulation" begin
        @testset "boundary faces grouped by owner cell" begin
            mesh = ba_quads()
            (; boundary_cellsID, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
            nb = length(boundary_cellsID)
            @test sort(boundary_cell_faces) == 1:nb # every boundary face once
            @test issorted(boundary_cells) && allunique(boundary_cells)
            @test Set(boundary_cells) == Set(boundary_cellsID)
            @test first(first(boundary_cell_faces_range)) == 1 && last(last(boundary_cell_faces_range)) == nb
            @test all(zip(boundary_cells, boundary_cell_faces_range)) do (c, r)
                fs = boundary_cell_faces[r]
                issorted(fs) && all(boundary_cellsID[f] == c for f ∈ fs)
            end
            @test any(length(r) > 1 for r ∈ boundary_cell_faces_range) # corner cells exist (non-vacuous)
            reorder_mesh!(mesh) # renumbers cells and boundary faces: the grouping follows
            @test (mesh.boundary_cells, mesh.boundary_cell_faces_range, mesh.boundary_cell_faces) ==
                XCALibre.Mesh.boundary_cell_faces(mesh.boundary_cellsID)
            @test all(enumerate(XCALibre.Mesh.faces_around(mesh).ranges)) do (i, side) # and the list of each cell holds them last
                fs, k = mesh.cell_faces[side], length(mesh.cell_faces_range[i])
                issorted(fs[1:k]) && fs[k+1:end] == findall(==(i), mesh.boundary_cellsID) && all(==(1), mesh.cell_nsign[side][k+1:end])
            end
        end

        @testset "equals a serial face loop: $name" for (name, mesh) ∈ (("skewed quads", ba_quads()),
                ("triangles", test_mesh_2d(16, 16; jitter=0.2, cells=:tri)))
            (; cells, faces, cell_faces, cell_nsign, boundary_cellsID) = mesh
            ncells, nfaces, nb = length(cells), length(faces), length(boundary_cellsID)
            repeats = 20
            phif = FaceScalarField(mesh); phif.values .= ba_noise(nfaces, 1)
            psif = FaceScalarField(mesh); psif.values .= ba_noise(nfaces, 2)

            # kernels' arithmetic: internal faces per cell, then each boundary face added to its owner in face order
            gx, gy, dv = zeros(ncells), zeros(ncells), zeros(ncells)
            for i ∈ 1:ncells
                g = zero(SVector{3,Float64})
                s = 0.0
                for k ∈ cells.faces_range[i]
                    f = cell_faces[k]
                    g += phif.values[f]*(faces.area[f]*faces.normal[f]*cell_nsign[k])
                    s += psif[f]*cell_nsign[k]
                end
                g /= cells.volume[i]
                gx[i], gy[i], dv[i] = g[1], g[2], s/cells.volume[i]
            end
            for f ∈ 1:nb
                c = boundary_cellsID[f]
                res = phif.values[f]*(faces.area[f]*faces.normal[f])/cells.volume[c]
                gx[c] += res[1]; gy[c] += res[2]
                dv[c] += psif[f]/cells.volume[c]
            end

            # bitwise for every schedule; the hand loop may contract the dot product differently (Julia 1.13): round-off
            grad = Grad(ScalarField(mesh); mesh, bcs=Prefilled(), buffer=phif)
            divergence = ScalarField(mesh)
            with_launch(() -> (grad!(grad); div!(divergence, psif, mesh)), CPU(), 1)
            rx, ry, rd = copy(grad.result.x.values), copy(grad.result.y.values), copy(divergence.values)
            @test rx ≈ gx rtol=1e-12
            @test ry ≈ gy rtol=1e-12
            @test rd ≈ dv rtol=1e-12
            @test all(1:repeats) do _
                all(BA_WORKGROUPS) do workgroup
                    with_launch(() -> (grad!(grad); div!(divergence, psif, mesh)), CPU(), workgroup)
                    grad.result.x.values == rx && grad.result.y.values == ry && divergence.values == rd
                end
            end

            phi = ScalarField(mesh); phi.values .= ba_noise(ncells, 4)
            lsq = Grad(phi; mesh, scheme=LeastSquares(), bcs=Prefilled(), buffer=phif)
            with_launch(() -> grad!(lsq), CPU(), ncells)
            lx = copy(lsq.result.x.values)
            @test all(1:repeats) do _
                all(BA_WORKGROUPS) do workgroup
                    with_launch(() -> grad!(lsq), CPU(), workgroup)
                    lsq.result.x.values == lx
                end
            end
        end

        # so also run to run, and for any thread count that does not split the Krylov reductions (small meshes)
        @testset "steady run independent of the schedule" begin
            fields, residuals = ba_steady(AutoTune(), 80)
            for workgroup ∈ (AutoTune(), 7, 64)
                f, r = ba_steady(workgroup, 80)
                @test f == fields
                @test r == residuals
            end
        end
    end
end

# NEW SECTION: periodic patches
# Couette channel: lid top, wall bottom, left and right periodic (a pair stays on one rank)
function periodic_couette(tb)
    mesh = test_mesh_2d(16, 16)
    m = backend_mesh(tb, mesh; periodic_patches=[(:left, :right)])
    model = Physics(flow=Incompressible(), material=Newtonian(nu=1e-3), domain=m)
    boundaries = (U=[Periodic(:left, :right), Wall(:bottom, [0.0, 0.0, 0.0]), Dirichlet(:top, [1.0, 0.0, 0.0])],
        p=[Periodic(:left, :right), Zerogradient(:bottom), Zerogradient(:top)])
    config = Configuration(; algorithm=SIMPLE(pref=0.0), solvers=(U=tight(Bicgstab(), 0.8), p=tight(Cg(), 0.2)),
        schemes=(U=Schemes(divergence=Linear()), p=Schemes()), boundaries)
    flow_cells(tb, run!(Simulation(model, config; time=Steady(iterations=300, stop_when=Converged(1e-15)), output=nothing)))
end

# the serial run is the reference: nothing to compare on the CPU
if TB.name !== :cpu
    @testset "periodic Couette channel equals serial" begin
        on_backend(periodic_couette; rtol=1e-6)
    end
end
