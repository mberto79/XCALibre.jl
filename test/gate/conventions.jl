# Conventions: coding rules on src/ within their budgets (nested @index also on ext/), each rule caught on a bad file;
# in-memory test meshes; test_scheme passes every built-in scheme and catches broken ones; the docs templates run as a
# user runs them; components() against subtypes and describe(T) on every built-in kind. Host checks: CPU only. Built-in algorithms' step!/run! equality is the fingerprints' continuation.
include(joinpath(@__DIR__, "common.jl"))
using XCALibre.ModelFramework: ModelEquation, VectorEquation, XDir, get_sparse_fields
using XCALibre.Discretise: discretise!, apply_boundary_conditions!
import XCALibre.Discretise: ConvectionScheme, face_weights, face_correction, has_correction
import XCALibre.Driver: ConvectiveCo
import InteractiveUtils

const CPU_RUN = TB.name === :cpu
const TEMPLATES = pkgdir(XCALibre, "docs", "templates")

# NEW SECTION: coding rules
# old call forms and today's user API, kept on purpose until 0.8.0
const OLD_FORMS = ("deprecations.jl",)
# each count may only go down: lower a budget when a change removes hits
const CONVENTION_BUDGET = (
    abstractfloat_bound = 19, # the XVector Krylov methods keep theirs: Real is ambiguous with Krylov.jl
    generated = 0,
    hardware_argument = 58,
    mesh_read = 27,
    hardware_unpack = 0,
    untyped_lookup = 10,
    nested_index = 0,
    periodic = 0,
    solver_kernel = 0, # solvers and models as maths
    loop_formula = 0,
    mesh_traversal = 0,
    unbound_interpolation = 0,
    case_name = 47, # all of src/; the rest name boundary conditions, mesh readers and the launch layer
    matrix_leak = 10, # concern leaks and duplicates: one home per concern
    io_leak = 14,
    geometry_leak = 0,
    duplicate_definition = 0,
    detached_docstring = 0,
)

@testset "no exported name hides one of Base, which a user would then have to qualify" begin
    @test filter(n -> !isdefined(XCALibre, n), names(XCALibre)) == []
end

CPU_RUN && @testset "coding rules" begin
    hits = check_conventions(pkgdir(XCALibre, "src"); exclude=OLD_FORMS)
    @test keys(CONVENTION_BUDGET) == keys(CONVENTION_RULES)
    for (rule, budget) ∈ pairs(CONVENTION_BUDGET)
        n = length(hits[rule])
        n > budget && @error "$rule: $n hits, budget $budget. $(CONVENTION_RULES[rule])" hits[rule]
        n < budget && @info "$rule: $n hits, lower the budget from $budget to $n"
        @test n <= budget
    end
    @test isempty(check_conventions(pkgdir(XCALibre, "ext"))[:nested_index])
    @testset "a clean file passes, each rule is caught" begin
        dir = mktempdir()
        clean = joinpath(dir, "clean.jl")
        write(clean, """
            struct Coeffs{T<:Real}
                a::T
            end
            update!(nut, k, omega) = foreach_cell(nut) do i
                nut[i] = k[i]/omega[i]
            end
            @kernel function k!(x)
                i = @index(Global)
                j, l = @index(Global, NTuple) # trailing comment
                x[i] = j + l
            end
            """)
        @test all(isempty, values(check_conventions(clean)))
        bad = joinpath(mkpath(joinpath(dir, "Solvers")), "bad.jl") # periodic: solver and model files only
        write(bad, """
            struct C{T<:AbstractFloat}
                a::T
            end
            @generated g(x) = :(x)
            f(phi, config) = phi
            function h(phi)
                (; backend, workgroup) = phi
                Dict{Symbol,Any}()
                phi.mesh
            end
            m!(x) = x[@index(Global)]
            p(bc::Periodic) = bc
            @kernel function q!(x)
                i = @index(Global)
            end
            r(faces, f) = faces.ownerCells[f]
            s_internal!(x) = x
            t(A) = A.nzval
            u(f) = isfile(f)
            v(a, b) = cross(a, b)
            x!(mesh, φf, φ) = interpolate!(mesh, φf, φ)
            w1(a, b) = a*b + a/b - b
            w2(a, b) = a*b + a/b - b
            "doc"
            # c
            y(a) = a
            z(φ) = foreach_cell(φ, φ)
            # loop: two results of one pass
            @cells i (a[i] = b[i])
            """)
        hits = check_conventions(bad)
        @test all(r -> length(hits[r]) == 1, keys(CONVENTION_RULES))
        @test hits[:hardware_argument] == [(bad, 5)] && hits[:nested_index] == [(bad, 11)]
    end
end

# NEW SECTION: in-memory test meshes
# Σ n·A over the faces of each cell, internal faces signed from the cell, boundary faces outward
function closure(mesh)
    s = zeros(eltype(mesh.face_normal), length(mesh.cell_volume))
    for c ∈ eachindex(s), k ∈ mesh.cell_faces_range[c]
        f = mesh.cell_faces[k]
        s[c] += mesh.cell_nsign[k]*mesh.face_normal[f]*mesh.face_area[f]
    end
    for (f, c) ∈ enumerate(mesh.boundary_cellsID)
        s[c] += mesh.face_normal[f]*mesh.face_area[f]
    end
    maximum(norm, s)
end

CPU_RUN && @testset "in-memory test meshes" begin
    for mesh ∈ (test_mesh_2d(5, 4; lengths=(2.0, 1.0), skew=0.2, jitter=0.15), test_mesh_3d(4, 3, 2; skew=0.1, jitter=0.15))
        @test sum(mesh.cell_volume) ≈ (mesh isa Mesh2 ? 2.0 : 1.0) && closure(mesh) < 1e-12
        @test Set(b.name for b ∈ mesh.boundaries) ⊇ Set((:left, :right, :bottom, :top))
    end
    @test sum(b -> length(b.IDs_range), test_mesh_3d(2, 2, 2).boundaries) == 24
    m32 = test_mesh_2d(4, 4; float_type=Float32, integer_type=Int64)
    @test eltype(m32.face_area) == Float32 && eltype(m32.cell_faces) == Int64
end

# NEW SECTION: test_scheme contract
# each wrapper once on a corrected and once on a nested scheme; Bounded(QUICK) of the template is a third
CPU_RUN && @testset "built-in schemes pass test_scheme" begin
    for s ∈ (Upwind(), Linear(), SkewCorrected(), LUST(), LUSTDC(), LUSTLU(), LinearUpwind(), Limited(LinearUpwind()),
             Bounded(LinearUpwind()), Limited(LUSTDC()), Bounded(Limited(LUST())),
             TVD(VanLeer()), TVD(MinMod()), TVD(Superbee()))
        test_scheme(s)
    end
end

# records results without printing or throwing, so failing schemes can be tested
struct Quiet <: Test.AbstractTestSet
    results::Vector{Any}
    Quiet(desc; kw...) = new(Any[])
end
Test.record(ts::Quiet, r) = push!(ts.results, r)
Test.finish(ts::Quiet) = (Test.get_testset_depth() > 0 && Test.record(Test.get_testset(), ts); ts) # nested sets report up
failures(ts::Quiet) = sum(failures, ts.results; init=0)
failures(r::Union{Test.Fail,Test.Error}) = 1
failures(r) = 0
# Float32 exposes every fault below, Float64Weights only there
failing(s) = failures(@testset Quiet "bad" begin test_scheme(s; float_types=(Float32,)) end)

struct WeightsOff <: ConvectionScheme end
face_weights(::WeightsOff, face, flux) = (0.6one(flux), 0.6one(flux))
struct ConstantOff <: ConvectionScheme end
face_weights(::ConstantOff, face, flux) = face_weights(Upwind(), face, flux)
has_correction(::ConstantOff) = true
face_correction(::ConstantOff, face, flux, c) = one(flux)/100*c.φ_owner
struct Float64Weights <: ConvectionScheme end
face_weights(::Float64Weights, face, flux) = (1.0, 0.0)
struct UndeclaredGradient <: ConvectionScheme end # reads ∇φ without `requires`
face_weights(::UndeclaredGradient, face, flux) = face_weights(Upwind(), face, flux)
has_correction(::UndeclaredGradient) = true
face_correction(::UndeclaredGradient, face, flux, c) = c.∇φ_owner[1]*zero(flux)
struct NoWeights <: ConvectionScheme end
unstable_weight = 0.5 # a non-constant global: not inferred, allocates
struct NotInferred <: ConvectionScheme end
face_weights(::NotInferred, face, flux) = (unstable_weight*one(flux), (1 - unstable_weight)*one(flux))

CPU_RUN && @testset "test_scheme catches $(nameof(typeof(s)))" for s ∈ (WeightsOff(), ConstantOff(), Float64Weights(),
        UndeclaredGradient(), NoWeights(), NotInferred())
    @test failing(s) > 0
end

# NEW SECTION: docs templates, each in a module of its own as a user runs it (their test_* functions run here)
# the learned-model template runs in models.jl, on every backend (test_model on 2 ranks)
scheme_template, algorithm_template, monitor_template, bc_template, model_template, pde_template, coupled_pde_template, source_template, component_template =
    Module(:scheme_template), Module(:algorithm_template), Module(:monitor_template), Module(:bc_template),
    Module(:model_template), Module(:pde_template), Module(:coupled_pde_template), Module(:source_template), Module(:component_template)
CPU_RUN && @testset "scheme template runs" begin
    Base.include(scheme_template, joinpath(TEMPLATES, "scheme_template.jl"))
end

# boundary faces of a scheme with no boundary code take upwind values: with upwind weights, QUICK's matrix, boundary
# rows included, is that of Upwind (whose boundary code is its own)
CPU_RUN && @testset "scheme template: boundary rows are upwind" begin
    QUICK = scheme_template.QUICK
    mesh = test_mesh_2d(6, 5; skew=0.2)
    U, gradU = VectorField(mesh), TensorField(mesh)
    BCs = XCALibre.Discretise.specialise(bind_patches((U = [Dirichlet(:left, [1.0, 0.0, 0.0]), Wall(:bottom, [0.0, 0.0, 0.0]),
        Zerogradient(:right), Symmetry(:top)],), mesh), (; U), mesh)
    mdotf = FaceScalarField(mesh)
    mdotf.values .= dot.(Ref([1.0, 0.3, 0.0]), mesh.face_normal) .* mesh.face_area
    U.x.values .= [sin(3c[1]) for c ∈ mesh.cell_centre]
    function matrix(s)
        eqn = ModelEquation(Divergence(s, mdotf, U, gradU) == Source(VectorField(mesh)), VectorEquation(mesh))
        discretise!(mesh, eqn, (U,))
        apply_boundary_conditions!(mesh, eqn, BCs.U, XDir(), 0.0)
        copy(get_sparse_fields(eqn.equation.A)[1])
    end
    @test matrix(QUICK()) == matrix(Upwind())
    @test matrix(Bounded(QUICK())) == matrix(Bounded(Upwind()))
end

CPU_RUN && @testset "algorithm template runs" begin
    Base.include(algorithm_template, joinpath(TEMPLATES, "algorithm_template.jl"))
end

CPU_RUN && @testset "monitor template runs" begin
    Base.include(monitor_template, joinpath(TEMPLATES, "monitor_template.jl"))
end

CPU_RUN && @testset "boundary condition template runs" begin
    Base.include(bc_template, joinpath(TEMPLATES, "bc_template.jl"))
end

CPU_RUN && @testset "model template runs" begin
    Base.include(model_template, joinpath(TEMPLATES, "model_template.jl"))
end

CPU_RUN && @testset "PDE template runs" begin
    Base.include(pde_template, joinpath(TEMPLATES, "pde_template.jl"))
end

CPU_RUN && @testset "coupled PDE template runs" begin
    Base.include(coupled_pde_template, joinpath(TEMPLATES, "coupled_pde_template.jl"))
end
CPU_RUN && @testset "source template runs" begin
    Base.include(source_template, joinpath(TEMPLATES, "source_template.jl"))
end
CPU_RUN && @testset "component template runs" begin
    Base.include(component_template, joinpath(TEMPLATES, "component_template.jl"))
end

# three solves per pass are logged as one entry per step, with the iterations of all three; the step reports the
# initial residual of its first solve and the final residual of its last
CPU_RUN && @testset "algorithm template logs one entry per step" begin
    model, config, kw = conduction_case(iterations=2)
    sim = run!(Simulation(model, Configuration(; algorithm=algorithm_template.SweptConduction(sweeps=3), config.schemes,
        config.solvers, config.boundaries); kw...))
    T = sim.log.T
    @test length(T.solves) == 6 && T.step == [1, 2]
    @test T.initial_residual == [last(T.solves[k]).initial_residual for k ∈ (1, 4)] &&
        T.final_residual == [last(T.solves[k]).final_residual for k ∈ (3, 6)] && T.initial_residual[1] > T.final_residual[1]
end

# NEW SECTION: components() and describe(T)
# subtypes walks the loaded modules too: it is the oracle for the leaves of each extension point
leaves(T) = isabstracttype(Base.unwrap_unionall(T)) ? reduce(vcat, leaves.(InteractiveUtils.subtypes(T)); init=Any[]) : Any[T]
own(T) = Base.moduleroot(parentmodule(T)) === XCALibre
struct BareMonitor <: AbstractMonitor end

CPU_RUN && @testset "components() lists the kinds of every extension point; every built-in kind defines its required contract" begin
    c = XCALibre.components()
    points = merge(XCALibre.EXTENSION_POINTS, XCALibre.PHYSICS_KEYWORDS)
    for (name, root) ∈ pairs(points)
        kinds = name ∈ keys(XCALibre.PHYSICS_KEYWORDS) ? c.physics[name] : c[name]
        @test Set(leaves(root)) ⊆ Set(kinds) && all(T -> T <: root && !isabstracttype(Base.unwrap_unionall(T)), kinds)
        @test !isempty(kinds)
        for T ∈ filter(own, kinds)
            d = describe(T)
            @test d.extension_point === name || points[d.extension_point] <: root
            @test first.(d.fields) == collect(fieldnames(Base.unwrap_unionall(T)))
            # CrankNicolson assembles through CNStep, the coefficients of its step
            d.contract === nothing || T === CrankNicolson || @test all(r -> r.defined, d.contract.required)
        end
    end
    @test describe(AbstractAlgorithm).contract.required == [:iterate!, :built_on]
    @test SIMPLE ∈ describe(AbstractAlgorithm).kinds && describe(SIMPLE).defaults.ncorrectors == SIMPLE().ncorrectors
    @test [r.name for r ∈ describe(ConvectiveCo).contract.required if r.defined] == [:courant_rate!]
    d = describe(algorithm_template.SweptConduction) # a kind outside the package
    @test all(r -> r.defined, d.contract.required) && :sweeps ∈ d.keywords
    defined(T, f) = only(r.defined for r ∈ Iterators.flatten(describe(T).contract) if r.name === f)
    @test !defined(BareMonitor, :update!) && !defined(Upwind, :has_correction) && defined(LinearUpwind, :has_correction)
    @test nameof(parentmodule(describe)) === :DataAPI && !hasmethod(describe, Tuple{Type{Int}}) # DataFrames' describe, no piracy
end
