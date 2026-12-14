using XCALibre
using XCALibre.Testing
using Test
using LinearAlgebra

# each template runs as a user would run it, in a module of its own (its test_scheme calls run here)
scheme_template = Module(:scheme_template)
Base.include(scheme_template, joinpath(@__DIR__, "..", "..", "docs", "templates", "scheme_template.jl"))

@testset "scheme template" begin
    QUICK = scheme_template.QUICK
    # boundary faces of a scheme with no boundary code take upwind values: with upwind weights,
    # QUICK's matrix, boundary rows included, is that of Upwind (whose boundary code is its own)
    mesh = test_mesh_2d(6, 5; skew=0.2)
    config = Configuration(solvers=nothing, schemes=nothing, boundaries=nothing,
        hardware=Hardware(backend=CPU(), workgroup=4),
        runtime=Runtime(iterations=1, write_interval=-1, time_step=1))
    BCs = assign(region=mesh, (U = [Dirichlet(:left, [1.0, 0.0, 0.0]), Wall(:bottom, [0.0, 0.0, 0.0]),
        Zerogradient(:right), Symmetry(:top)],))
    mdotf = FaceScalarField(mesh)
    mdotf.values .= dot.(Ref([1.0, 0.3, 0.0]), mesh.face_normal) .* mesh.face_area
    U, gradU = VectorField(mesh), TensorField(mesh)
    U.x.values .= [sin(3c[1]) for c ∈ mesh.cell_centre]
    matrix(s) = begin
        eqn = (Divergence(s, mdotf, U, gradU) == Source(VectorField(mesh))) → VectorEquation(U, BCs.U)
        discretise!(eqn, U, config)
        update_equation!(eqn, config)
        apply_boundary_conditions!(eqn, BCs.U, XDir(), 0.0, config)
        copy(get_sparse_fields(eqn.equation.A)[1])
    end
    @test matrix(QUICK()) == matrix(LinearUpwind()) == matrix(Upwind())
    @test matrix(Bounded(QUICK())) == matrix(Bounded(LinearUpwind())) == matrix(BoundedUpwind())
end

algorithm_template = Module(:algorithm_template)
Base.include(algorithm_template, joinpath(@__DIR__, "..", "..", "docs", "templates", "algorithm_template.jl"))

@testset "algorithm template" begin
    # three solves per pass are logged as one entry per step, with the iterations of all three
    model, config = conduction_case(iterations=2)
    sim = run!(Simulation(model, config; algorithm=algorithm_template.SweptConduction(sweeps=3)))
    @test length(sim.log.T.solves) == 6 && sim.log.T.step == [1, 2]
end

# the built-in algorithms on the small cases
test_algorithm(HeatConduction(), () -> conduction_case(transient=false))
test_algorithm(SIMPLE(pref=0.0), () -> cavity_case())
test_algorithm(SIMPLEC(pref=0.0), () -> cavity_case())
test_algorithm(PISO(pref=0.0), () -> cavity_case(transient=true); outer_loops=(1, 2))
