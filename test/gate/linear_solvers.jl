# Linear solvers: stopping rule, outer-residual parity, warnings and breakdowns as one contract over every solver,
# preconditioner and precision on every backend; smoothers change only the initial guess; native AMG on CPU and GPU;
# CPU path rules, AMG settings and internals, DILU, XVector; PETSc mappings on MPI.
include(joinpath(@__DIR__, "common.jl"))
using XCALibre.Multithread: LAUNCH, SparseXCSR
using XCALibre.Discretise: apply_boundary_conditions!
using XCALibre.Solve: Preconditioner, AMGWorkspace, _workspace
using XCALibre.ModelFramework: _colval, _nzval, _rowptr
using SparseArrays, Adapt
using SparseMatricesCSR: sparsecsr
using Base.CoreLogging: Warn, with_logger, NullLogger
import XCALibre.ModelFramework: _A, _b
const SV = XCALibre.Solve
const Krylov = XCALibre.Solve.Krylov

struct FakeSmoother <: SV.AbstractAMGSmoother end
struct FakeGPU <: KernelAbstractions.GPU end

# NEW SECTION: one Laplace system on every backend
const LS_HOST = test_mesh_2d(20, 20; jitter=0.15)
const LS_N = length(LS_HOST.cells)
const LS_MESH = backend_mesh(TB, LS_HOST)
const RANK = TB.name === :mpi ? Main.RANK : 0
const LS_D = [10.0^(2sin(i)) for i ∈ 1:LS_N] # row and column scaling over four orders of magnitude
const WARM = [20 + 10cos(3i) for i ∈ 1:LS_N]

ls_mesh(tb) = tb.name === TB.name ? LS_MESH : backend_mesh(tb, LS_HOST)
orig_ids(m) = m isa XCALibre.Distribute.DistributedMesh ? Array(m.orig_cells) : collect(1:LS_N)
ls_bcs(m) = bind_patches((T=[Dirichlet(:left, 50.0), Zerogradient(:right), Dirichlet(:bottom, 10.0), Zerogradient(:top)],), m).T
setup(s, pc, pr=FullPrecision(); rtol=1e-8, atol=0.0, itmax=1000, kw...) =
    SolverSetup(; solver=s, preconditioner=pc, precision=pr, rtol, atol, itmax, kw...)

# edits keyed on the original cell id, so the system is the same on every backend. :scaled rows and columns by LS_D;
# :lower/:warm unit lower triangular, b - Ax₀ = e₁ from x₀ = 0/1: BiCGStab and CGS break down after one step
function edit!(eqn, ids, kind)
    A, b = _A(eqn), _b(eqn)
    rp, cv, nz, bh = Array(_rowptr(A)), Array(_colval(A)), Array(_nzval(A)), Array(b)
    for i ∈ eachindex(bh)
        for k ∈ rp[i]:rp[i+1]-1
            gi, gj = ids[i], ids[cv[k]]
            nz[k] = kind === :scaled ? nz[k]*LS_D[gi]*LS_D[gj] : gi == gj ? 1.0 : gj < gi ? -0.25 : 0.0
        end
        bh[i] = kind === :scaled ? bh[i]*LS_D[ids[i]] : (kind === :warm ? sum(nz[rp[i]:rp[i+1]-1]) : 0.0) + (ids[i] == 1)
    end
    copyto!(_nzval(A), nz)
    copyto!(b, bh)
end

function ls_system(m, s; kind=:scaled, petsc_options="")
    T = ScalarField(m)
    e = Equation(-Laplacian(ConstantScalar(1.0), T) == -Source(ScalarField(m)); name=:T, mesh=m, bcs=ls_bcs(m),
        schemes=Schemes(), solver=s, petsc_options)
    assemble!(e)
    apply_boundary_conditions!(e.mesh, e.eqn, e.bcs, 0.0)
    kind === :plain || edit!(e.eqn, orig_ids(m), kind)
    e
end

# outer residual linsolve! returns, solution in the original numbering, "did not converge" warnings of this rank,
# the equation and its SolveStats
function ls_solve(s; kind=:scaled, x0=WARM, tb=TB, petsc_options="")
    m = ls_mesh(tb)
    e = ls_system(m, s; kind, petsc_options)
    copyto!(e.unknown.values, x0[orig_ids(m)])
    logger = Test.TestLogger(min_level=Warn)
    st = with_logger(() -> linsolve!(e), logger)
    st.initial_residual, gather_cells(tb, m, e.unknown.values),
        [string(l.message) for l ∈ logger.logs if occursin("did not converge", string(l.message))], e, st
end

# the host matrix of each system, for ‖D⁻¹(b - Ax)‖₂ of a gathered solution
function host_system(kind)
    e = ls_system(LS_HOST, setup(Cg(), Jacobi()); kind)
    A = _A(e.eqn)
    sparse(transpose(SparseMatrixCSC(LS_N, LS_N, Int.(_rowptr(A)), Int.(_colval(A)), copy(_nzval(A))))), copy(_b(e.eqn))
end
const HOST = Dict(k => host_system(k) for k ∈ (:plain, :scaled, :lower, :warm))
jacobi_res(kind, x) = ((A, b) = HOST[kind]; norm((b - A*x) ./ abs.(diag(A))))
const LS_R0 = Dict(k => jacobi_res(k, WARM) for k ∈ (:plain, :scaled))

# NEW SECTION: stopping rule, parity and warnings of every solve path
const AMG_SA = AMG(SmoothedAggregation(); coarsest=50)
const EVERY, HOSTS = (:cpu, :cuda, :mpi), (:cpu, :mpi)
const HYPRE = TB.name === :mpi && let ext = Base.get_extension(XCALibre, :XCALibrePETScExt), lib = ext._petsclib(Float64, 0)
    Main.PETSc.initialize(lib)
    ext._petsc_has_pkg(lib, "hypre")
end

# solver, preconditioner, precision, system, backends; PETSc substitutes NormDiagonal and DILU (one warning)
const PATHS = [
    (Cg(), Jacobi(), FullPrecision(), :scaled, EVERY),
    (Bicgstab(), Jacobi(), FullPrecision(), :scaled, EVERY),
    (Cgs(), Jacobi(), FullPrecision(), :scaled, EVERY),
    (Gmres(), Jacobi(), FullPrecision(), :scaled, EVERY),
    (Cg(), NormDiagonal(), FullPrecision(), :scaled, HOSTS),
    (Bicgstab(), DILU(), FullPrecision(), :scaled, HOSTS),
    (Cg(), IC0GPU(), FullPrecision(), :scaled, (:cuda,)),
    (Bicgstab(), ILU0GPU(), FullPrecision(), :scaled, (:cuda,)),
    (Cg(), AMG_SA, FullPrecision(), :scaled, EVERY),
    # the scaling removes the constant near-null vectors aggregation assumes; Bicgstab diverged on it, Cg did not
    (Bicgstab(), AMG_SA, FullPrecision(), :plain, EVERY),
    (Richardson(), AMG_SA, FullPrecision(), :plain, EVERY),
    (Cg(), BoomerAMG(threshold=0.7), FullPrecision(), :scaled, HYPRE ? (:mpi,) : ()),
    (Cg(), Jacobi(), MixedF32(), :scaled, EVERY),
    (Bicgstab(), DILU(), MixedF32(), :scaled, HOSTS),
    (Bicgstab(), Jacobi(), MixedF32(), :scaled, (:cuda,)),
    (Cg(), AMG_SA, MixedF32(), :scaled, EVERY)]

slack(pr) = pr isa FullPrecision ? 1.0 : 1.05 # Float32 corrections meet the target of their own residual
pname(s, pr) = string(nameof(typeof(s)), pr isa FullPrecision ? "" : " \\($(nameof(typeof(pr)))\\)")
const RES = Dict{Symbol,Float64}()

@testset "stop rule: $(nameof(typeof(s))) $(nameof(typeof(pc))) $(nameof(typeof(pr)))" for (s, pc, pr, kind, _) ∈
        filter(r -> TB.name ∈ r[5], PATHS)
    ρ, R0 = 1e-3, LS_R0[kind]
    res, x, w, e, st = ls_solve(setup(s, pc, pr; rtol=2ρ); kind)
    r = jacobi_res(kind, x)
    # stops at rtol of ‖D⁻¹(b - Ax₀)‖₂, not on a preconditioned norm far below it
    @test 1e-3*2ρ*R0 ≤ r ≤ slack(pr)*2ρ*R0
    # the outer residual is taken on x₀ before the solve: the same on every path
    ref = get!(RES, kind, res)
    @test res ≈ ref rtol=1e-10
    # atol and rtol add: the target of rtol = 2ρ alone (a max of the two would stop at half of it); GPU AMG sums in no fixed order
    _, xs, ws = ls_solve(setup(s, pc, pr; rtol=ρ, atol=ρ*R0); kind)
    (TB.name !== :cuda || !(pc isa AMG)) && @test jacobi_res(kind, xs) ≈ r rtol=1e-6
    @test jacobi_res(kind, xs) ≤ slack(pr)*2ρ*R0
    _, x0, w0, _, st0 = ls_solve(setup(s, pc, pr; rtol=0.0, atol=10R0); kind)
    @test x0 == WARM
    @test isempty(w) && isempty(ws) && isempty(w0)
    # SolveStats from the solve itself: x₀ meeting the target takes no iteration
    @test st.converged && st.iterations > 0 && st0.converged && st0.iterations == 0
    # final_residual: the outer residual of the solution, as `residual` evaluates it, to the round-off of the recurrence
    @test st.final_residual ≈ SV.residual(e.method.seam, nothing) rtol=1e-8
    @test isfinite(st.final_residual) && st.final_residual < st.initial_residual && st0.final_residual == st0.initial_residual
    # one warning, from the reporting rank, with the Jacobi-scaled residual
    _, _, wu, _, stu = ls_solve(setup(s, pc, pr; rtol=0.0, atol=1e-14*R0, itmax=2); kind)
    @test !stu.converged && stu.iterations > 0
    @test length(wu) == (RANK == 0) && all(m -> occursin(Regex("^$(pname(s, pr)) solve.* did not converge in \\d+ " *
        "iterations .*‖D⁻¹\\(b - Ax\\)‖₂ = "), m), wu)
    if !(pr isa FullPrecision) # below Float32's attainable rtol: refined in one solve
        _, xt = ls_solve(setup(s, pc, pr; rtol=1e-8); kind)
        @test jacobi_res(kind, xt) ≤ 1.1e-8*R0
    end
    if TB.name === :cpu && pc isa AMG # AMG owns its preconditioner: the equation's is inert
        @test e.eqn.preconditioner isa Preconditioner{SV.InertPreconditioner} && e.eqn.solver isa AMGWorkspace
    end
end

@testset "outer residual (Float64 and MixedF32) and solution equal serial" begin
    on_backend(rtol=1e-10) do tb
        [ls_solve(setup(Cg(), Jacobi()); tb)[1], ls_solve(setup(Cg(), Jacobi(), MixedF32()); tb)[1]]
    end
    on_backend(rtol=1e-8) do tb
        ls_solve(setup(Cg(), Jacobi(); rtol=1e-12); kind=:plain, tb)[2]
    end
end

# NEW SECTION: shadow-vector breakdowns
# Cgs on PETSc does not reach the solution after this breakdown (open finding): cpu and cuda only
const BREAKDOWN = [(Bicgstab(), FullPrecision(), :lower, 1e-10, EVERY), (Bicgstab(), FullPrecision(), :warm, 1e-10, EVERY),
    (Cgs(), FullPrecision(), :lower, 1e-10, (:cpu, :cuda)), (Bicgstab(), MixedF32(), :lower, 1e-5, EVERY),
    (Cgs(), MixedF32(), :lower, 1e-5, (:cpu,)), (Bicgstab(), MixedF16(), :lower, 1e-2, (:cpu,))]

@testset "$(nameof(typeof(s))) $(nameof(typeof(pr))) $kind survives a shadow-vector breakdown" for (s, pr, kind, tol, _) ∈
        filter(r -> TB.name ∈ r[5], BREAKDOWN)
    _, x = ls_solve(setup(s, Jacobi(), pr; rtol=0.0, atol=1e-12); kind, x0=kind === :warm ? ones(LS_N) : zeros(LS_N))
    A, b = HOST[kind]
    xs = A \ b
    @test all(isfinite, x) && norm(x - xs)/norm(xs) < tol
end

@testset "a system without a residual is not converged, and its solution is left alone" begin
    e = ls_system(ls_mesh(TB), setup(Cg(), Jacobi()); kind=:plain)
    fill!(e.unknown.values, 3)
    fill!(XCALibre.Solve.rhs(e), NaN)
    st = with_logger(() -> linsolve!(e), Test.TestLogger())
    @test !st.converged && st.iterations == 0 && all(==(3), Array(e.unknown.values))
end

TB.name === :mpi && @testset "a solve from a start whose ghosts are not current" begin
    m = ls_mesh(TB)
    e = ls_system(m, setup(Cg(), Jacobi(); rtol=0.0, atol=1e-12); kind=:plain)
    φ = e.unknown
    fill!(φ.values, 1e3)
    XCALibre.Solve.owned(m, φ) .= 1
    XCALibre.Fields.wrote!(φ; ghosts=false)
    linsolve!(e)
    @test gather_cells(TB, m, φ.values) ≈ \(HOST[:plain]...) rtol=1e-8
end

# the components of a vector: a breakdown, a restart or the end of one leaves the others as they are solved alone
TB.name === :cpu && @testset "$(nameof(typeof(s))) of a vector: every component as solved alone" for s ∈ (Cg(), Bicgstab())
    kind = s isa Cg ? :plain : :lower
    e = ls_system(LS_HOST, setup(s, Jacobi()); kind)
    (; A, b, diag_nz) = e.eqn.equation
    x0 = (zeros(LS_N), ones(LS_N), \(HOST[kind]...))
    solve(x, b, E) = SV.solve_rows!(SV.Iteration(s, Jacobi(), e.eqn.equation.R, E, LS_HOST), A, diag_nz, x, b, nothing, (atol=1e-10, rtol=0.0, itmax=1000))
    alone = map(x -> (x = copy(x); (solve(x, b, Float64)..., x)), x0)
    x = [SVector(v) for v ∈ zip(x0...)]
    _, _, iterations, converged, _ = solve(x, [SVector(v, v, v) for v ∈ b], SVector{3,Float64})
    @test all(converged) && iterations[3] ≤ 1 && all(k -> abs(iterations[k] - alone[k][3]) ≤ 1 && getindex.(x, k) ≈ alone[k][6], 1:3)
    x = [SVector(v) for v ∈ zip(x0...)]
    solve(x, [SVector(v, NaN, v) for v ∈ b], SVector{3,Float64})
    @test getindex.(x, 1) ≈ alone[1][6] && getindex.(x, 2) == x0[2]
end

if !is_distributed(TB)
    # coarsest-level Krylov solve of the AMG cycle (GPU backends), unit lower-bidiagonal
    @testset "AMG coarse $(nameof(typeof(s))) survives a shadow-vector breakdown" for s ∈ (Bicgstab(), Cgs())
        bk, n = TB.backend, 10
        mv(x) = adapt(bk, x)
        nz = mv([1.0; repeat([-0.5, 1.0], n - 1)])
        op = SV._AMGCoarseOp(mv(Int32[1; 2:2:2n]), mv(Int32[1; reduce(vcat, ([i - 1, i] for i ∈ 2:n))]), nz, n, n)
        b = mv([1.0; zeros(n - 1)])
        ws = SV._workspace(s, b)
        kb = SV.AMGKrylovCoarse(ws, op, Diagonal(mv(ones(n))), 0.0, 1e-12, 1000, nz, 0, 0,
            ws isa SV._ShadowWorkspace ? similar(b) : nothing)
        x = similar(b)
        SV._apply_coarse_direct!(x, kb, b)
        xs = [0.5^(i - 1) for i ∈ 1:n]
        @test all(isfinite, Array(x)) && norm(Array(x) - xs)/norm(xs) < 1e-10
    end

    @testset "a smoother changes only the initial guess: $(nameof(typeof(pc))) $(nameof(typeof(pr)))" for (pc, pr) ∈
            ((Jacobi(), FullPrecision()), (AMG_SA, FullPrecision()), (Jacobi(), MixedF32()))
        r1, x1 = ls_solve(setup(Cg(), pc, pr; rtol=1e-10); kind=:plain)
        r2, x2 = ls_solve(setup(Cg(), pc, pr; rtol=1e-10, smoother=JacobiSmoother(domain=LS_MESH, loops=5)); kind=:plain)
        @test r2 ≈ r1 rtol=1e-12
        @test norm(x2 - x1) ≤ 1e-6*norm(x1)
    end
end

# NEW SECTION: native AMG on the CPU and the GPU
const BK = TB.backend
device_matrix(A::SparseMatrixCSC) = XCALibre.ModelFramework._build_A(BK, findnz(A)..., size(A, 1))
xcsr(A::SparseMatrixCSC) = SparseXCSR(sparsecsr(findnz(A)..., size(A)...))

function poisson2d(m)
    id(r, c) = (r - 1)*m + c
    I, J, V = Int[], Int[], Float64[]
    for r ∈ 1:m, c ∈ 1:m
        push!(I, id(r, c)); push!(J, id(r, c)); push!(V, 4.0)
        for (dr, dc) ∈ ((0, -1), (0, 1), (-1, 0), (1, 0))
            1 ≤ r + dr ≤ m && 1 ≤ c + dc ≤ m && (push!(I, id(r, c)); push!(J, id(r + dr, c + dc)); push!(V, -1.0))
        end
    end
    sparse(I, J, V, m^2, m^2), ones(m^2)
end
# upwind convection-diffusion: non-symmetric
function convection2d(m)
    id(r, c) = (r - 1)*m + c
    I, J, V = Int[], Int[], Float64[]
    for r ∈ 1:m, c ∈ 1:m
        push!(I, id(r, c)); push!(J, id(r, c)); push!(V, 6.0)
        for (dr, dc, v) ∈ ((0, -1, -2.0), (0, 1, -1.0), (-1, 0, -2.0), (1, 0, -1.0))
            1 ≤ r + dr ≤ m && 1 ≤ c + dc ≤ m && (push!(I, id(r, c)); push!(J, id(r + dr, c + dc)); push!(V, v))
        end
    end
    sparse(I, J, V, m^2, m^2), ones(m^2)
end

# upwind convection whose flux along x falls from 100 to 1 half way, with diffusion: the solution of Au = 0 jumps there
function compression2d(m)
    id(r, c) = (r - 1)*m + c
    I, J, V = Int[], Int[], Float64[]
    add(i, j, v) = (push!(I, i); push!(J, j); push!(V, v))
    between(i, j, F) = (add(i, i, 1.0 + F); add(j, j, 1.0); add(i, j, -1.0); add(j, i, -1.0 - F))
    for r ∈ 1:m, c ∈ 1:m
        i, F = id(r, c), c < m ÷ 2 ? 100.0 : 1.0
        r < m && between(i, id(r + 1, c), 0.0)
        c < m ? between(i, id(r, c + 1), F) : add(i, i, F)
    end
    sparse(I, J, V, m^2, m^2), ones(m^2)
end
# the settings an equation with convection gives an AMG
convected(a) = SV._for_matrix(a, Bicgstab(), false)

function amg_run(A, b, s, outer; itmax=200)
    Ad, bd = device_matrix(A), adapt(BK, b)
    ws = SV.update!(_workspace(s, bd; solver=outer), Ad, s)
    x = adapt(BK, zero(b))
    SV._amg_solve_mode!(ws, ws.hierarchy, s, outer, Ad, bd, x; itmax, atol=0.0, rtol=1e-8)
    ws, Array(x), norm(b - A*Array(x))/norm(b)
end

const P10, P24, P48 = poisson2d(10), poisson2d(24), poisson2d(48)
mfh(ws) = ws.hierarchy isa SV.MatrixFreeHierarchy && ws.hierarchy.coarse_n < 80^2 # coarsens below the 4096 default once
# name, system, AMG, outer iteration, backends, extra check; every coarsening, smoother and outer iteration appears
const AMG_ROWS = [
    ("SmoothedAggregation Jacobi Cg", P10, AMG(SmoothedAggregation(); coarsest=8), Cg(), EVERY, ws -> ws.iterations ≤ 36), # observed 8
    ("RugeStuben Chebyshev Richardson", P10, AMG(RugeStuben(); smoother=Chebyshev(), coarsest=8), Richardson(), (:cpu,), _ -> true),
    ("Pairwise SymGaussSeidel Cg", P10, AMG(Pairwise(); smoother=SymGaussSeidel(), coarsest=8), Cg(), (:cpu,), _ -> true),
    ("SmoothedAggregation SSOR Richardson", P10, AMG(SmoothedAggregation(); smoother=SSOR(1.0), coarsest=8), Richardson(), (:cpu,), _ -> true),
    ("RugeStuben GaussSeidel Bicgstab", P10, AMG(RugeStuben(); smoother=GaussSeidel(), coarsest=8), Bicgstab(), (:cpu,), _ -> true),
    ("Pairwise SOR Richardson", P10, AMG(Pairwise(); smoother=SOR(1.2), coarsest=8), Richardson(), (:cpu,), _ -> true),
    ("Sweeps(0, 2) Cg", P24, AMG(; sweeps=Sweeps(0, 2), coarsest=8), Cg(), EVERY, ws -> length(ws.hierarchy.levels) > 2),
    ("Sweeps(1, 1; grow=1) Richardson", P24, AMG(; sweeps=Sweeps(1, 1; grow=1), coarsest=8), Richardson(), EVERY,
        ws -> length(ws.hierarchy.levels) > 2),
    ("default AMG() Cg", poisson2d(80), AMG(), Cg(), EVERY, mfh),
    ("default AMG() Bicgstab, non-symmetric", convection2d(80), AMG(), Bicgstab(), EVERY, ws -> mfh(ws) && !ws.hierarchy.is_symmetric),
    ("Pairwise Bicgstab, compressed flow", compression2d(40), convected(AMG(coarsest=8)), Bicgstab(), EVERY, ws -> ws.iterations ≤ 40), # 27; diverges on constants
    ("SmoothedAggregation Bicgstab, compressed flow", compression2d(40), convected(AMG(SmoothedAggregation(); coarsest=8)), Bicgstab(), EVERY, ws -> ws.iterations ≤ 50), # 36
    ("host LU coarse solve", P10, AMG(SmoothedAggregation(); coarsest=2, native=NativeAMG(coarse=Direct(max_rows=0))), Cg(), EVERY, _ -> true),
    ("Smoothed(Chebyshev) coarse solve", P48, AMG(Pairwise(1); coarsest=128, native=NativeAMG(coarse=Smoothed(Chebyshev(degree=8)))),
        Cg(), EVERY, _ -> true),
    ("Iterative(Cg) coarse solve", P48, AMG(Pairwise(1); coarsest=128, native=NativeAMG(coarse=Iterative(Cg()))), Richardson(), EVERY, _ -> true),
    ("two fused levels, Chebyshev", P48, AMG(Pairwise(1); smoother=Chebyshev(), coarsest=128, native=NativeAMG(fuse=2)), Cg(), EVERY,
        ws -> ws.hierarchy.fused_top == 2)]

if !is_distributed(TB)
    @testset "AMG solves: $name" for (name, (A, b), s, outer, _, check) ∈ filter(r -> TB.name ∈ r[5], AMG_ROWS)
        ws, _, rel = amg_run(A, b, s, outer)
        @test ws.converged && rel < 1e-7 && check(ws)
        # the size of the entries changes nothing but round-off, in the factors of UMFPACK and the sums of a GPU
        small = 2.0^-60
        @test abs(amg_run(small*A, small*b, s, outer)[1].iterations - ws.iterations) ≤ 1
    end

    @testset "a V-cycle keeps its right-hand side: from the second level, the rhs of the level is as any other" begin
        A, b = P24
        s = AMG(SmoothedAggregation(); coarsest=8)
        h = SV.update!(_workspace(s, adapt(BK, b)), device_matrix(A), s).hierarchy
        r = h.levels[2].rhs
        r .= adapt(BK, sin.(1:length(r)))
        x = Array(SV._cycle!(h, s, 2, copy(r)))
        @test length(h.levels) > 2
        @test Array(SV._cycle!(h, s, 2, r)) ≈ x rtol=1e-12
    end

    # every row sums to zero, as the pressure of a closed domain with no reference: the mean of the solution stays that of round-off
    @testset "AMG on a singular matrix, $(nameof(typeof(c))), $T storage" for c ∈ (SmoothedAggregation(), Pairwise()), T ∈ (Float64, Float32)
        A = copy(P24[1]); A -= Diagonal(vec(sum(A; dims=2)))
        b = sin.(1.0:size(A, 1)); b .-= sum(b)/length(b)
        ws, x, rel = amg_run(A, b, SV._with_storage(AMG(c; coarsest=16), T), Cg())
        @test ws.converged && rel < 1e-7 && abs(sum(x)/length(x)) < maximum(abs, x)
    end

    @testset "fused levels apply the same operator" begin
        run(fuse) = amg_run(P48..., AMG(Pairwise(1); coarsest=128, native=NativeAMG(; fuse)), Cg())
        (w0, x0), (w1, x1) = run(0), run(1)
        @test w1.hierarchy.fused_top == 1 && abs(w1.iterations - w0.iterations) ≤ 1 && norm(x1 - x0) ≤ 1e-8*norm(x0)
    end

    @testset "Float32 coarse levels below a Float64 solve: $(nameof(typeof(outer)))" for outer ∈ (Cg(), Richardson())
        s = AMG(SmoothedAggregation(); coarsest=8)
        w64 = amg_run(P10..., s, outer)[1]
        w32, _, rel = amg_run(P10..., SV._with_storage(s, Float32), outer)
        @test SV._amg_mixed_precision(w32.hierarchy) && eltype(SV._nzval(w32.hierarchy.levels[1].A)) === Float32 && rel < 1e-7
        @test abs(w32.iterations - w64.iterations) ≤ max(1, w64.iterations ÷ 5)
        small = 2.0^-30 # below eps(Float32)
        @test abs(amg_run(small*P10[1], small*P10[2], SV._with_storage(s, Float32), outer)[1].iterations - w32.iterations) ≤ 1
        wp = amg_run(P10..., SV._with_storage(AMG(Pairwise(); coarsest=2), Float32), outer)[1]
        @test eltype(wp.hierarchy.coarse_x) === Float32 && wp.converged
    end

    @testset "AMG refresh: new values of the same pattern reach every level in place ($T storage)" for T ∈ (Float64, Float32)
        (A, b), A2 = P10, P10[1]*1.07 + 0.3I
        s = SV._with_storage(AMG(SmoothedAggregation(); coarsest=8, refresh=1), T)
        ws = SV.update!(_workspace(s, adapt(BK, b)), device_matrix(A), s)
        h = ws.hierarchy
        c0 = Array(SV._nzval(h.levels[2].A))
        A2d = device_matrix(A2)
        ws = SV.update!(ws, A2d, s)
        @test ws.hierarchy === h && ws.refresh_count == 1 && Array(SV._nzval(h.levels[2].A)) != c0
        x = adapt(BK, zero(b))
        SV._amg_solve_mode!(ws, h, s, Cg(), A2d, adapt(BK, b), x; itmax=200, atol=0.0, rtol=1e-8)
        @test norm(b - A2*Array(x))/norm(b) < 1e-7
    end

    @testset "split-precision refresh matches the Float64 build" begin
        A1 = P24[1]
        A2 = 0.85A1 + 0.4Diagonal(diag(A1))
        @test SV.validate_refresh(xcsr(A1), xcsr(A2), 2, BK; max_coarse=64, coarse_storage=Float32).relerr < 1e-5
        c64, c32 = (SV.validate_refresh_convergence(xcsr(A1), xcsr(A2), 2, BK; max_coarse=64, coarse_storage=T) for T ∈ (Float64, Float32))
        @test c32.converged && c32.iters ≤ c64.iters + 1
    end
end

if TB.name === :cuda
    @testset "device AMG hierarchy and the sequential-smoother refusal" begin
        s = AMG(SmoothedAggregation(); coarsest=8)
        ws = SV.update!(_workspace(s, adapt(BK, P10[2])), device_matrix(P10[1]), s)
        @test !(SV._nzval(ws.hierarchy.levels[1].A) isa Array) && ws.hierarchy.coarse_cpu.rhs isa Vector
        @test_throws "sequential CPU smoother" SV.setup_hierarchy(device_matrix(P10[1]), AMG(SmoothedAggregation(); smoother=GaussSeidel()), BK;
            log_diagnostics=false)
        # the coarsest solve of a non-symmetric matrix; a refresh without device plans brings the new values to every level
        A = convection2d(10)[1]
        dense(A) = Matrix(SparseMatrixCSC(A))
        for plans ∈ (:device, :host)
            h = SV.update!(_workspace(s, adapt(BK, P10[2]); solver=Bicgstab()), device_matrix(P10[1]), s)
            plans === :host && (h.hierarchy.transfer_csc[1] = h.hierarchy.transfer_csc[1].cpu_plan)
            foreach(_ -> SV.update!(h, device_matrix(A), s), 1:s.refresh)
            fine, coarse = h.hierarchy.levels[1:2]
            @test dense(coarse.A) ≈ dense(fine.R)*A*dense(fine.P) rtol=1e-12
            last_level = h.hierarchy.levels[end]
            b = sin.(1:size(last_level.A, 1))
            @test dense(last_level.A)*Array(SV._coarse_solve!(h.hierarchy, s, last_level, adapt(BK, b))) ≈ b rtol=1e-10
        end
    end
end

# NEW SECTION: host checks
if TB.name === :cpu
    mksetup(s, pc, pr=FullPrecision(); kw...) = SolverSetup(; solver=s, preconditioner=pc, precision=pr, kw...)
    amg5(T=Float64, TI=Int) = (SparseXCSR(sparsecsr(TI[1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5], TI[1, 2, 1, 2, 3, 2, 3, 4, 3, 4, 5, 4, 5],
        T[300, -100, -100, 200, -100, -100, 200, -100, -100, 200, -100, -100, 300], TI(5), TI(5))), T[200*500, 0, 0, 0, 200*100])
    amg_ws(s, A, b; solver=Cg()) = SV.update!(_workspace(s, b; solver), A, s)
    nzv(A) = SV._nzval(A)
    dense(A) = Array(parent(A))

    @testset "the stop-rule table covers every registered preconditioner and solver" begin
        @test all(k -> any(r -> nameof(typeof(r[2])) === k, PATHS), keys(SV.PRECONDITIONER_PATHS))
        @test all(S -> any(r -> r[1] isa S, PATHS), union(values(SV.SOLVER_PATHS)...))
    end

    @testset "preconditioner and solver rules of each path" begin
        kind(r) = r === :same ? :same : r isa SV.Substitute ? :sub : :err
        for (pc, cols) ∈ ((Jacobi(), (:same, :same, :same, :same)), (NormDiagonal(), (:same, :same, :err, :sub)),
                (DILU(), (:same, :same, :err, :sub)), (ILU0GPU(), (:same, :same, :err, :sub)), (IC0GPU(), (:same, :same, :err, :sub)),
                (AMG(), (:same, :same, :err, :same)), (AMG(SmoothedAggregation()), (:same, :same, :err, :same)),
                (AMG(RugeStuben()), (:same, :same, :err, :err)), (BoomerAMG(), (:err, :err, :err, :same)))
            @test map(c -> kind(SV._pc_rule(pc, c)), (:full, :f32, :f16, :petsc)) == cols
        end
        @test SV._pc_rule(SV.InertPreconditioner(), :full) === :same && SV._pc_rule(SV.InertPreconditioner(), :petsc) isa SV.Unsupported
        for (s, k, a, m) ∈ ((Cg(), true, true, true), (Bicgstab(), true, true, true), (Cgs(), true, false, true),
                (Gmres(), true, false, true), (Richardson(), false, true, false))
            @test map(c -> SV._solver_rule(s, c) === :same, (:krylov, :amg, :mixed, :petsc)) == (k, a, m, true)
        end
        @test SV._solver_column(MixedF32(), AMG()) === :amg
        @test_throws r"MixedF16 supports the Jacobi" mksetup(Cg(), DILU(), MixedF16())
        @test_throws r"MixedF16 does not apply to AMG" mksetup(Cg(), AMG(), MixedF16())
        @test_throws r"needs solver=Richardson" mksetup(Cg(), AMG(native=NativeAMG(coarse=Iterative())))
        @test_throws r"use solver=Bicgstab" mksetup(Cg(), AMG(native=NativeAMG(near_null=5)))
        @test_throws r"needs solver=Richardson" _workspace(AMG(native=NativeAMG(coarse=Iterative())), zeros(4))
        for s ∈ (mksetup(Gmres(), AMG()), mksetup(Cg(), BoomerAMG()), mksetup(Richardson(), Jacobi()))
            @test_throws ArgumentError SV._check_serial(s) # runs distributed only
        end
        @test_throws r"distribute\(mesh\)" SV._check_serial(mksetup(Cg(), BoomerAMG()))
        @test all(mksetup(s, pc).itmax == 1000 for (s, pc) ∈ ((Cg(), AMG()), (Cg(), BoomerAMG()), (Cg(), Jacobi())))
        @test mksetup(Cg(), Jacobi()).precision isa FullPrecision
        # equations share a workspace only where it keeps nothing between solves (no AMG hierarchy, no mixed precision)
        @test map(SV.shares_workspace, (mksetup(Cg(), Jacobi()), mksetup(Bicgstab(), DILU()), mksetup(Cg(), AMG()),
            mksetup(Cg(), Jacobi(), MixedF32()), mksetup(Richardson(), AMG()))) == (true, true, false, false, false)
    end

    @testset "AMG settings: defaults, checks, storage" begin
        a = AMG()
        @test a.coarsening isa Pairwise && a.coarsening.merges == 2 && a.smoother isa Jacobi && a.smoother.weight == 4/3
        @test a.sweeps == Sweeps(2, 2) && a.coarsest == 4096 && a.refresh == 5 && a.native.coarse == Direct(max_rows=512)
        @test SV.scales_correction(a.native) && a.native.fuse == 0 && SV._amg_storage(a) === Float64
        @test SV._amg_storage(mksetup(Cg(), AMG(), MixedF32()).preconditioner) === Float32
        @test AMG(SmoothedAggregation()).coarsening.threshold == 0.0 && SV.smoothing_weight(SmoothedAggregation()) == 4/3
        @test AMG(RugeStuben()).coarsening.threshold == 0.25
        c = AMG(SmoothedAggregation(threshold=0.12); smoother=Chebyshev(), sweeps=(1, 2))
        @test c.coarsening.threshold == 0.12 && c.smoother.degree == 3 && c.smoother.eig_ratio == 10.0 && c.sweeps == Sweeps(1, 2)
        @test AMG(smoother=Chebyshev()).sweeps == Sweeps(1, 1) && AMG(smoother=GaussSeidel()).sweeps == Sweeps(1, 1)
        @test AMG(sweeps=4).sweeps == Sweeps(4, 4) && AMG(sweeps=(0, 2)).sweeps == Sweeps(0, 2)
        @test SV._pre_sweeps(Sweeps(0, 2; grow=1, max=3), 5) == 3 && SV._post_sweeps(Sweeps(0, 2; grow=1, max=3), 2) == 3
        @test SV._pre_sweeps(Sweeps(1, 1; grow=1), 3) == 3
        @test BoomerAMG(refresh=7).refresh == 7 && AMG(SmoothedAggregation(); refresh=7).refresh == 7
        @test BoomerAMG().refresh == 10 && AMG(SmoothedAggregation()).refresh == 5
        @test GaussSeidel() isa SV.SweepSmoother && !(Chebyshev() isa SV.SweepSmoother)
        @test SV._check_smoother_backend(FakeGPU(), Jacobi()) isa Jacobi
        @test_throws r"Jacobi\(\)" SV._check_smoother_backend(FakeGPU(), GaussSeidel())
        for f ∈ (() -> SOR(0.0), () -> SOR(2.0), () -> Pairwise(0), () -> Chebyshev(degree=0), () -> Sweeps(0, 0),
                () -> Smoothed(GaussSeidel()), () -> Iterative(Richardson()), () -> AMG(coarsest=0), () -> AMG(refresh=0),
                () -> AMG(smoother=DILU()), () -> AMG(smoother=FakeSmoother()), () -> AMG(native=Direct()),
                () -> AMG(SmoothedAggregation(); native=NativeAMG(fuse=1)), () -> AMG(smoother=GaussSeidel(), native=NativeAMG(fuse=1)))
            @test_throws ArgumentError f()
        end
        @test_throws r"Smoothed coarse solve takes" NativeAMG(coarse=Smoothed(SymGaussSeidel()))
        @test_throws MethodError SmoothedAggregation(aggressive_levels=1)
        @test SV._amg_storage(SV._with_storage(a, Float32)) === Float32
        @test SV._amg_index_type(typemax(Int32)) == Int32 && SV._amg_index_type(Int64(typemax(Int32)) + 1) == Int64
        Ap, map_ = SV.permute_operator(SV._amg_matrix(P10[1]), 1:100, 1:100, Int64) # the positions of the entries as wide as the row pointers
        @test eltype(map_) == eltype(_rowptr(Ap)) == Int64
    end

    @testset "AMG settings PETSc's GAMG and hypre take" begin
        refused(a, s=Cg()) = last(SV._lower_gamg(a, s))
        options(a, s=Cg()) = first(SV._lower_gamg(a, s))
        for a ∈ (AMG(), AMG(SmoothedAggregation(threshold=0.05f0)), AMG(smoother=Chebyshev(), sweeps=1), AMG(smoother=GaussSeidel()),
                AMG(sweeps=(1, 2)), AMG(Pairwise(3)))
            @test isempty(refused(a))
        end
        for a ∈ (AMG(RugeStuben()), AMG(SmoothedAggregation(weight=1.0)), AMG(smoother=Chebyshev(), sweeps=2), AMG(smoother=SSOR(1.2)),
                AMG(sweeps=Sweeps(1, 1; grow=1)))
            @test length(refused(a)) == 1
        end
        # aggressive coarsening off mirrors the native levels; non-symmetric systems symmetrise the graph
        @test options(AMG()).pc_gamg_aggressive_coarsening == 0 && options(AMG()).pc_gamg_agg_nsmooths == 0
        @test !haskey(options(AMG()), :pc_gamg_graph_symmetrize) && options(AMG(), Bicgstab()).pc_gamg_graph_symmetrize
        @test options(AMG(coarsest=100)).pc_gamg_coarse_eq_limit == 100
        o = options(AMG(sweeps=(1, 3)))
        @test o.pc_mg_distinct_smoothup && o.mg_levels_ksp_max_it == 1 && o.mg_levels_up_ksp_max_it == 3
        @test options(AMG(smoother=SymGaussSeidel())).mg_levels_pc_sor_local_symmetric
        @test mksetup(Cg(), AMG(RugeStuben())) isa SolverSetup && occursin("use BoomerAMG()", SV._pc_rule(AMG(RugeStuben()), :petsc).msg)
        @test SV._native_only(AMG()) == "" && occursin("fuse", SV._native_only(AMG(native=NativeAMG(fuse=1))))
        @test SV._native_only(AMG(Pairwise(2))) == "" && SV._native_only(AMG(Pairwise(3))) == "Pairwise(merges=3)"
        @test SV._native_only(AMG(Pairwise(1); native=NativeAMG(fuse=1))) == "NativeAMG(fuse=1) or Pairwise(merges=1)"
        h = SV._lower_hypre(BoomerAMG(coarsen=PMIS(), sweeps=(1, 2), smoother=GaussSeidel()))
        @test h.pc_hypre_boomeramg_coarsen_type == "PMIS" && h.pc_hypre_boomeramg_relax_type_all == "SOR/Jacobi"
        @test h.pc_hypre_boomeramg_grid_sweeps_down == 1 && h.pc_hypre_boomeramg_grid_sweeps_up == 2
        @test_throws r"petsc_options" BoomerAMG(strong_threshold=0.5)
        @test_throws ArgumentError BoomerAMG(smoother=Jacobi())
    end

    @testset "deprecated AMG spellings" begin
        g = @test_logs (:warn, r"GAMG\(\) is deprecated; use AMG\(...\). This GAMG\(\) is AMG\(Pairwise\(\)") GAMG(agg_nsmooths=0, freeze=7)
        @test g isa AMG && g.coarsening isa Pairwise && g.refresh == 7
        old = with_logger(() -> GAMG(), NullLogger())
        @test old.coarsening isa SmoothedAggregation && old.smoother.degree == 2 && old.coarsest == 50 && old.refresh == 25
        @test_throws r"petsc_options" GAMG(square_graph=1)
        @test_throws r"reuse_interpolation" GAMG(reuse_interpolation=false)
        s = @test_logs (:warn, r"use SolverSetup\(solver=Bicgstab\(\), preconditioner=AMG\(...\)\)") match_mode=:any mksetup(
            AMG(coarsening=Pairwise(), mode=Bicgstab()), Jacobi())
        @test s.solver isa Bicgstab && s.preconditioner isa AMG && AMGSolver === Richardson
        @test (@test_logs (:warn, r"AMG\(mode=Bicgstab\(\)\) is deprecated and ignored") match_mode=:any mksetup(
            Cg(), AMG(mode=Bicgstab()))).preconditioner isa AMG
        with_logger(NullLogger()) do
            @test mksetup(AMG(), Jacobi()).solver isa Cg && mksetup(AMG(mode=Richardson()), Jacobi()).solver isa Richardson
            a = AMG(coarsening=Pairwise(), pre_sweeps=1, coarse_refresh_interval=3, max_coarse_rows=100, fuse_levels=1, coarse_solve=CPU())
            @test a.sweeps == Sweeps(1, 2) && a.refresh == 3 && a.coarsest == 100 && a.native.coarse == Direct(max_rows=0)
            @test Geometric(merge_levels=2) == Pairwise(2) && SmoothAggregation(strength_threshold=0.05).threshold == 0.05
            @test AMGJacobi(omega=1.0) == Jacobi(weight=1.0) && AMGSOR(omega=1.2) == SSOR(1.2) && AMGGaussSeidel() isa SymGaussSeidel
            @test AMGSOR(1.1, AMGForwardSweep()) == SOR(1.1) && OnDeviceJacobi(iterations=4) == Smoothed(Jacobi(); sweeps=4)
            @test_throws ArgumentError AMGSOR(1.0, AMGBackwardSweep())
            @test_throws r"precision=MixedF32" AMG(coarse_storage=Float32)
        end
        # deprecation warnings print on the logging rank only (SolverSetup is built on every rank)
        try
            SV._LOG_RANK[] = () -> false
            @test_logs mksetup(AMG(mode=Bicgstab()), Jacobi())
        finally
            SV._LOG_RANK[] = () -> true
        end
    end

    @testset "AMG hierarchy: refresh in place, schedule, rebuild on a new pattern, index types" begin
        A, b = amg5()
        A2 = deepcopy(A); nzv(A2) .*= 1.1
        s = AMG(SmoothedAggregation(); refresh=1, coarsest=2)
        ws = amg_ws(s, A, b; solver=Richardson())
        h = ws.hierarchy
        @test h isa SV.AMGHierarchy && length(h.levels) > 1 && ws.refresh_count == 0
        @test all(isconcretetype, fieldtypes(typeof(ws))) && all(isconcretetype, fieldtypes(typeof(h)))
        f0, C, c0, acsc = copy(nzv(h.levels[1].A)), h.levels[2].A, copy(nzv(h.levels[2].A)), h.coarse_cpu.Acsc
        ws = SV.update!(ws, A2, s)
        @test ws.hierarchy === h && ws.refresh_count == 1 && nzv(h.levels[1].A) != f0
        @test h.levels[2].A === C && nzv(h.levels[2].A) != c0 && h.coarse_cpu.Acsc === acsc
        @test Matrix(h.coarse_cpu.Acsc) ≈ Matrix(h.coarse_cpu.A)
        # refresh > 1: the coarse operators refresh on every refresh-th update only
        s2 = AMG(SmoothedAggregation(); refresh=2, coarsest=2)
        w = amg_ws(s2, A, b)
        c0 = copy(nzv(w.hierarchy.levels[2].A))
        w = SV.update!(w, A2, s2)
        @test w.refresh_count == 1 && nzv(w.hierarchy.levels[2].A) == c0
        w = SV.update!(w, A2, s2)
        @test w.refresh_count == 2 && nzv(w.hierarchy.levels[2].A) != c0
        Ap = SparseXCSR(sparsecsr([1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5], [1, 3, 1, 2, 3, 1, 3, 4, 3, 4, 5, 4, 5],
            [300.0, -100, -100, 200, -100, -100, 200, -100, -100, 200, -100, -100, 300], 5, 5))
        ws = SV.update!(ws, Ap, s)
        @test ws.hierarchy !== h && ws.hierarchy.rowptr_pattern == Int.(_rowptr(Ap))
        A32, _ = amg5(Float64, Int32)
        lv = SV.update!(_workspace(s, b, SV._index_type(A32)), A32, s).hierarchy.host_levels[1]
        @test eltype(lv.A.colval) == eltype(lv.P.rowptr) == eltype(lv.diagonal_index) == eltype(lv.aggregate_ids) == Int32
        # Jacobi weight is scaled by λmax per level and clamped below 2/λmax
        l = amg_ws(s, A, b).hierarchy.levels[1]
        l.lambda_max = 4.0
        @test SV._level_jacobi_omega(Jacobi(weight=2/3), l) ≈ (2/3)/4
        l.lambda_max = 1.0
        @test SV._level_jacobi_omega(Jacobi(weight=5.0), l) < 2.0
        # isolated rows stay one aggregate each; RugeStuben interpolation rows sum to one; the solution of a singular coarsest level is bounded
        Ai = SparseXCSR(sparsecsr(collect(1:12), collect(1:12), ones(12), 12, 12))
        for c ∈ (SmoothedAggregation(), RugeStuben())
            @test size(SV.build_prolongation(Ai, c)[2], 2) == 12
            @test SV._is_diagonal_matrix(amg_ws(AMG(c; coarsest=4), Ai, ones(12); solver=Richardson()).hierarchy.levels[end].A)
        end
        P = Matrix(amg_ws(AMG(RugeStuben(threshold=0.2); coarsest=2), A, b; solver=Richardson()).hierarchy.levels[1].P)
        @test maximum(abs.(vec(sum(P, dims=2)) .- 1)) < 1e-8
        Asing = sparse([1, 1, 2, 2], [1, 2, 1, 2], [1.0, 1.0, 2.0, 2.0], 2, 2)
        cs = SV._empty_cpu_coarse_level(Float64)
        SV._refresh_coarse_cpu!(cs, SV._amg_matrix(Asing))
        x = SV._coarse_solve!(cs, [2.0, 4.0])
        @test cs.shift > 0 && isapprox(Asing*x, [2.0, 4.0]; rtol=1e-6) && maximum(abs, x) < 2
    end

    @testset "AMG outer iterations on a non-symmetric matrix and odd diagonals" begin
        Ab, bb = SparseXCSR(sparsecsr([1, 1, 2], [1, 2, 2], [2.0, 1.0, 3.0], 2, 2)), [1.0, 1.0]
        s = AMG(SmoothedAggregation(); coarsest=2)
        wc = amg_ws(AMG(SmoothedAggregation()), Ab, bb)
        @test !wc.hierarchy.is_symmetric
        @test_throws ArgumentError SV.amg_cg_solve!(wc, wc.hierarchy, AMG(SmoothedAggregation()), wc.hierarchy.levels[1].A, bb, zeros(2);
            itmax=10, atol=1e-8, rtol=1e-8)
        # BiCGStab's extra vectors alias nothing; Cg allocates none
        w = amg_ws(s, Ab, bb; solver=Bicgstab())
        @test w.shadow !== w.residual && w.t !== w.q && length(w.svec) == length(w.shadow) == length(w.t) == 2
        wcg = _workspace(AMG(SmoothedAggregation()), bb; solver=Cg())
        @test length(wcg.shadow) == length(wcg.t) == length(wcg.svec) == 0 && typeof(wcg.shadow) === typeof(wcg.residual)
        x = zeros(2)
        SV.amg_bicgstab_solve!(w, w.hierarchy, s, w.hierarchy.levels[1].A, bb, x; itmax=50, atol=1e-10, rtol=1e-10)
        @test w.converged && isapprox(x, dense(Ab) \ bb; rtol=1e-6)
        # a zero diagonal row is skipped, not divided by
        Az = SparseXCSR(sparsecsr([1, 1, 2, 2], [1, 2, 1, 2], [0.0, 1.0, 1.0, 2.0], 2, 2))
        sz = AMG(SmoothedAggregation(); smoother=GaussSeidel(), coarsest=2)
        wz = amg_ws(sz, Az, [1.0, 1.0]; solver=Bicgstab())
        xz = zeros(2)
        SV.amg_bicgstab_solve!(wz, wz.hierarchy, sz, wz.hierarchy.levels[1].A, [1.0, 1.0], xz; itmax=20, atol=1e-8, rtol=1e-8)
        @test all(isfinite, xz)
        # a row with no stored diagonal gets a substituted one; the gap is on row 2, as only a later row can misread the CSR arrays
        Am = SparseXCSR(sparsecsr([1, 1, 2, 2, 3, 3, 3, 4, 4], [1, 2, 1, 3, 2, 3, 4, 3, 4], [4.0, -1, -1, -1, -1, 4, -1, -1, 4], 4, 4))
        bm = [1.0, 2.0, 3.0, 4.0]
        for (sm, orders) ∈ ((GaussSeidel(), (1:4,)), (SymGaussSeidel(), (1:4, 4:-1:1)))
            lv = amg_ws(AMG(SmoothedAggregation(); smoother=sm, coarsest=10), Am, bm; solver=Richardson()).hierarchy
            l = lv.levels[1]
            @test SV._diag_index(l.A)[2] == 0
            fill!(l.x, 0.0)
            SV._apply_level_smoother_impl!(lv, sm, l, bm, 1)
            d, x = Array(l.diagonal), zeros(4)
            for o ∈ orders, i ∈ o
                σ = sum(dense(Am)[i, j]*x[j] for j ∈ 1:4 if j != i)
                iszero(d[i]) || (x[i] = (bm[i] - σ)/d[i])
            end
            @test Array(l.x) ≈ x rtol=1e-12
        end
    end

    @testset "AMG BiCGStab reports the true residual; a warm start under a large ‖b‖ still iterates" begin
        n = 60
        Acd = spdiagm(-1 => fill(-2.0, n - 1), 0 => fill(3.0, n), 1 => fill(-1.0, n - 1))
        A, b = xcsr(Acd), collect(range(1.0, 2.0, length=n))
        for sc ∈ (false, true)
            s = AMG(SmoothedAggregation(); coarsest=4, native=NativeAMG(scale_correction=sc))
            w = amg_ws(s, A, b; solver=Bicgstab())
            x = zeros(n)
            SV.amg_bicgstab_solve!(w, w.hierarchy, s, w.hierarchy.levels[1].A, b, x; itmax=200, atol=1e-10, rtol=1e-10)
            rel = norm(b - Acd*x)/norm(b)
            @test length(w.hierarchy.levels) > 1 && (sc || w.converged && rel < 1e-8) # scaled corrections, off by default here, may stall it
            @test abs(w.last_relative_residual - rel) ≤ 1e-3*rel + 1e-14
        end
        # a floor scaled by ‖b‖ used to declare breakdown: r₀² < eps‖b‖ (the old floor tripped) and r₀ > atol
        s, bw = convected(AMG(SmoothedAggregation())), b .* 1e5
        w = amg_ws(s, A, bw; solver=Bicgstab())
        x = Acd \ bw .+ 1e-5 .* sin.(range(0, 3π, length=n))
        r0 = norm(bw - Acd*x)
        @test r0 > 2e-6 && r0^2 < eps()*norm(bw)
        SV.amg_bicgstab_solve!(w, w.hierarchy, s, A, bw, x; itmax=200, atol=2e-6, rtol=0.0)
        @test w.iterations ≥ 1 && norm(bw - Acd*x) ≤ 2e-6 && w.converged
    end

    # SuiteSparse factorises Float64 only: the host coarse solve runs in Float64 below a Float32 hierarchy
    @testset "Float32 matrices: $TI indices, $S storage, $(nameof(typeof(outer)))" for (TI, S, outer) ∈ ((Int, Float32, Cg()), (Int32, Float64, Richardson()))
        A, b = amg5(Float32, TI)
        s = SV._with_storage(AMG(SmoothedAggregation()), S)
        w = amg_ws(s, A, b; solver=outer)
        @test eltype(nzv(w.hierarchy.levels[1].A)) === Float32 && !SV._amg_mixed_precision(w.hierarchy)
        @test eltype(w.hierarchy.coarse_cpu.Acsc) === Float64
        x = zeros(Float32, 5)
        SV._amg_solve_mode!(w, w.hierarchy, s, outer, w.hierarchy.levels[1].A, b, x; itmax=200, atol=1f-6, rtol=1f-6)
        @test norm(b - dense(A)*x)/norm(b) < 1e-4
    end

    @testset "matrix-free hierarchy against its host oracles" begin
        A = xcsr(P24[1])
        @test SV.validate_matrix_free_cycle(A, 2, CPU(); pre=0, post=2).relerr < 1e-12
        @test SV.validate_matrix_free_cycle(A, 3, CPU(); scale_correction=true).relerr < 1e-12
        @test SV.validate_fused_operator(A, 3, CPU(), 2).relerr < 1e-12
        A2 = xcsr(0.85P24[1] + 0.4Diagonal(diag(P24[1])))
        for k ∈ (0, 1)
            r = SV.validate_refresh(A, A2, 2, CPU(); fused_top=k)
            @test r.relerr < 1e-12 && r.omega_relerr < 1e-10
        end
        # scale_correction converges where plain additive correction stalls
        Ac = xcsr(poisson2d(40)[1])
        on, off = (SV.validate_matrix_free_convergence(Ac, 2, CPU(); scale_correction=sc, itmax=80) for sc ∈ (true, false))
        @test on.converged && on.iters ≤ off.iters
        # the coarse handoff allocates nothing that scales with the coarse size, both branches
        for cmr ∈ (512, 0)
            al = SV.measure_cycle_allocations(A, 2, CPU(); coarse_max_rows=cmr)
            @test al.constant && al.branch == (cmr == 0 ? :host_lu : :gemv)
        end
        # one work item per coarse row: a refresh is bitwise repeatable over many workgroups
        B1 = xcsr(poisson2d(96)[1])
        B2 = deepcopy(B1); nzv(B2) .*= 0.9
        h = SV.build_matrix_free_hierarchy(B1, 2, CPU(); max_coarse=64, fused_top=1)
        plan = SV.build_refresh_plan(h)
        coarse() = ([(copy(nzv(l.A)), copy(l.invdiag)) for l ∈ h.st.levels], copy(nzv(plan.coarsest_csr)))
        SV.refresh_matrix_free_hierarchy!(h.st, plan, B2)
        c1 = coarse()
        @test all(_ -> (SV.refresh_matrix_free_hierarchy!(h.st, plan, B2); coarse() == c1), 1:5)
        # Smoothed/Iterative coarse solves on a GPU skip the host factorisation at build
        A12, b12 = poisson2d(12)
        for cs ∈ (Smoothed(), Iterative())
            h0 = SV.build_matrix_free_hierarchy(xcsr(A12), 2, CPU(); max_coarse=8)
            st = SV.build_matrix_free_hierarchy(xcsr(A12), 2, CPU(); max_coarse=8, coarse_direct=false)
            @test typeof(st.st) == typeof(h0.st) && size(st.st.coarse_fac[]) == (1, 1) && isempty(st.st.coarse_rhs_h)
            st.st.refresh_plan[] = SV.build_refresh_plan(st)
            st.st.coarse_inv[] = SV._mf_device_coarse(cs, st.st, st.st.refresh_plan[].coarsest_csr, CPU())
            SV.refresh_matrix_free_hierarchy!(st.st, st.st.refresh_plan[], SV._amg_matrix(xcsr(A12)); coarse=true)
            @test all(isfinite, SV.matrix_free_cycle!(st.st, b12[st.st.cell_perm]))
        end
        @test SV._mf_coarse_direct(Smoothed(), CPU()) && SV._mf_coarse_direct(Direct(), CPU())
    end

    # equal couplings pair across the faces the bias favours, whatever the cell numbering: 2×2 boxes in 2D, 2×2×2 in 3D
    @testset "Pairwise face-normal bias builds box-shaped aggregates ($(length(n)) dims)" for n ∈ ((16, 16), (8, 8, 8))
        N, d = prod(n), length(n)
        for perm ∈ (identity, reverse)
            ids = LinearIndices(perm(n))
            cid(c) = ids[perm(Tuple(c))...]
            xyz = Vector{NTuple{d,Int}}(undef, N)
            foreach(c -> xyz[cid(c)] = Tuple(c), CartesianIndices(n))
            nbrs, fids, normals = [Int[] for _ ∈ 1:N], [Int[] for _ ∈ 1:N], NTuple{3,Float64}[]
            for c ∈ CartesianIndices(n), k ∈ 1:d
                e = Tuple(c) .+ ntuple(j -> j == k, d)
                any(e .> n) && continue
                push!(normals, ntuple(j -> Float64(j == k), 3))
                a, b = cid(c), cid(e)
                push!(nbrs[a], b); push!(fids[a], length(normals)); push!(nbrs[b], a); push!(fids[b], length(normals))
            end
            I1 = reduce(vcat, [fill(a, 1 + length(nbrs[a])) for a ∈ 1:N])
            J1 = reduce(vcat, [[a; nbrs[a]] for a ∈ 1:N])
            V1 = reduce(vcat, [[2.0d; -ones(length(nbrs[a]))] for a ∈ 1:N])
            A = SV._amg_matrix(sparsecsr(I1, J1, V1, N, N))
            lens = cumsum(vcat(0, length.(nbrs)))
            bias = SV._pairwise_bias(A, [(lens[a] + 1):lens[a + 1] for a ∈ 1:N], reduce(vcat, fids), reduce(vcat, nbrs), normals)
            extent(c) = ntuple(k -> -(reverse(extrema(getindex.(xyz[c], k)))...), d)
            boxes(agg, nc, sz) = all(g -> (c = findall(==(g), agg); length(c) == sz && all(==(1), extent(c)[end-1:end])), 1:nc)
            agg, nc = SV._pairwise_aggregates(A, d, bias)
            @test nc == N ÷ 2^d && all(g -> (c = findall(==(g), agg); length(c) == 2^d && all(==(1), extent(c))), 1:nc)
            if d == 3 # the next level pairs the 2×2 slabs through the coarse bias
                ops, _, aggs = SV.build_galerkin_operators(A, 2, 1, bias)
                @test boxes(aggs[1], maximum(aggs[1]), 4)
                p2, np2 = SV._pairwise_aggregates(ops[2], 1, SV._coarse_pairwise_bias(A, bias, aggs[1], ops[2]))
                @test np2 == N ÷ 8 && all(g -> all(==(1), extent(findall(==(g), p2[aggs[1]]))), 1:np2)
            end
        end
        @test SV._pairwise_bias(SV._amg_matrix(sparsecsr([1], [1], [1.0], 1, 1)), ()) === nothing
    end

    # all-Float32 Cg + Pairwise + Float32 coarse storage: the residual-form Jacobi keeps the cycle stable at 512²
    @testset "Float32 512² Pairwise regression" begin
        A = poisson2d(512)[1]
        Af = SparseXCSR(sparsecsr(findnz(A)[1], findnz(A)[2], Float32.(findnz(A)[3]), size(A)...))
        bf = ones(Float32, size(A, 1))
        s = SV._with_storage(AMG(Pairwise(2); coarsest=1024), Float32)
        ws = SV.update!(_workspace(s, bf), Af, s)
        x = zeros(Float32, length(bf))
        SV._amg_solve_mode!(ws, ws.hierarchy, s, Cg(), Af, bf, x; itmax=100, atol=0f0, rtol=1f-5)
        @test ws.converged && ws.iterations ≤ 40 && ws.last_relative_residual ≤ 1e-5
    end

    @testset "a Chebyshev smoothing of degree $degree reduces the residual by the Chebyshev polynomial of D⁻¹A" for degree ∈ (2, 3)
        n = 12
        A, b = SymTridiagonal(ones(n), fill(-0.45, n - 1)), sin.(1.0:n)
        s = AMG(SmoothedAggregation(); smoother=Chebyshev(; degree), coarsest=4)
        h = amg_ws(s, xcsr(sparse(A)), b).hierarchy
        l = h.levels[1]
        x = SV._apply_level_smoother_impl!(h, s.smoother, l, b, 1, b)
        θ, δ = SV._chebyshev_bounds(s.smoother, l)
        T(X) = degree == 2 ? 2X^2 - I : 4X^3 - 3X
        @test b - A*x ≈ T((θ*I - Matrix(A))/δ)*b/T(θ/δ*I(1))[1] rtol=1e-12
    end

    @testset "AMG on a vector equation, per component" begin
        function U(pc)
            V = VectorField(LS_HOST)
            bcs = bind_patches((U=[Dirichlet(:left, [1.0, 0.5, 0.0]), Zerogradient(:right), Dirichlet(:bottom, [0.0, 0.0, 0.0]),
                Zerogradient(:top)],), LS_HOST).U
            e = Equation(-Laplacian(ConstantScalar(1.0), V) == -Source(VectorField(LS_HOST)); name=:U, mesh=LS_HOST, bcs,
                schemes=Schemes(), solver=setup(Bicgstab(), pc; rtol=1e-10))
            solve!(e)
            host_cells(SERIAL, LS_HOST, V)
        end
        uj = U(Jacobi())
        @test maxdiff(U(AMG_SA), uj) ≤ 1e-6*scale(uj)
    end

    @testset "DILU factors and the Jacobi diagonal" begin
        n = 20
        Acsc = sprand(n, n, 0.1) + 0.75I
        P = SV.Preconditioner{DILU}(SparseXCSR(sparsecsr(findnz(Acsc)..., n, n)))
        SV.update_preconditioner!(P, nothing)
        D = inv(Diagonal(P.storage.dinv))
        PL, PU = (D + UnitLowerTriangular(Acsc) - I)*inv(D), D + UnitUpperTriangular(Acsc) - I
        @test diag(PL*PU) ≈ diag(Acsc)
        b = PL*PU*ones(n)
        y = PL \ b
        yd, xd, xl = zeros(n), zeros(n), zeros(n)
        SV.forward_substitution!(yd, P.storage, b)
        SV.backward_substitution!(xd, P.storage, yd)
        SV.ldiv!(xl, P.storage, b)
        @test yd ≈ y && xd ≈ PU \ y && xl ≈ PU \ y
        A32 = sparsecsr([1, 2], [1, 2], Float32[2, 3], 2, 2)
        @test eltype(SV.Preconditioner{Jacobi}(A32).storage.dinv) === Float32 && eltype(SV.Preconditioner{NormDiagonal}(A32).storage) === Float32
        # Jacobi finds each diagonal entry once, at construction; updates read it back
        Aj = sparsecsr([1, 1, 2, 2, 3, 3], [1, 2, 1, 2, 2, 3], [4.0, -1.0, -1.0, -5.0, 2.0, 3.0], 3, 3)
        Pj = SV.Preconditioner{Jacobi}(Aj)
        @test Pj.storage.diag_nz == [XCALibre.spindex(Aj.rowptr, Aj.colval, i, i) for i ∈ 1:3]
        SV.update_preconditioner!(Pj, nothing)
        @test Pj.storage.dinv ≈ [1/4, 1/5, 1/3]
        # rebuilt before each solve, the vector of every diagonal preconditioner of one size can be one
        pool, A3 = IdDict(), SparseXCSR(Aj)
        work(make, key) = get!(make, pool, key)
        Ps = (SV.Preconditioner{Jacobi}(A3; work), SV.Preconditioner{NormDiagonal}(A3; work), SV.Preconditioner{DILU}(A3; work))
        @test Ps[1].storage.dinv === Ps[2].storage === Ps[3].storage.dinv && length(pool) == 1
    end

    @testset "JacobiSmoother" begin
        s = JacobiSmoother(LS_HOST)
        @test s.loops == 5 && s.omega == 1 && length(s.x_temp) == LS_N
        s = JacobiSmoother(domain=LS_HOST, loops=3)
        @test s.loops == 3 && s.omega ≈ 2/3
        A, b = amg5()
        x = zeros(5)
        SV.apply_smoother!(JacobiSmoother(50, 1, zeros(5)), x, parent(A), b, SV.diagonal_nz(parent(A)))
        @test x ≈ dense(A) \ b atol=1e-1
    end

    @testset "flexible GCR: the true residual across restarts, a direction that depends on the last ones ends it" for T ∈ (Float64, Float32)
        K = T[i == j ? 4 : exp(-abs(i - j))*(1 + (i > j)/2) for i ∈ 1:40, j ∈ 1:40]
        b, tol = ones(T, 40), T(1e-4)
        gcr(direction, memory) = (ws = SV.FlexibleGCR(b, 40, memory); ws.r .= b;
            (ws.x, SV.flexible_solve!((z, q, r, ρ) -> mul!(q, K, z .= direction(r)), ws, LS_HOST; rtol=tol, itmax=60)...))
        x, _, reduction = gcr(r -> r ./ 4, 3)
        @test reduction ≤ tol
        @test norm(b - K*x)/norm(b) ≈ reduction rtol=1e-2
        x, iterations, _ = gcr(r -> b, 5) # the same direction again
        @test iterations == 1 && norm(b - K*x) ≤ norm(b)
        @test_throws ArgumentError SV.FlexibleGCR(b, 40, 0)
    end

    # serial Jacobi BiCGStab uses the shadow c = M⁻¹(b - Ax₀), as PETSc bcgs, not Krylov.jl's default c = b
    @testset "warm-started Jacobi Bicgstab takes the shadow M⁻¹(b - Ax₀)" begin
        A, b = HOST[:plain]
        x0 = A \ b .+ 1e-3 .* sin.(5 .* (1:LS_N) ./ LS_N)
        e = ls_system(LS_HOST, setup(Bicgstab(), Jacobi(); rtol=1e-2, atol=1e-15, itmax=3); kind=:plain)
        copyto!(e.unknown.values, x0)
        with_logger(() -> linsolve!(e), NullLogger())
        M = Diagonal(copy(e.eqn.solver.vectors.dinv))
        ref(c) = Krylov.bicgstab(A, b, x0; c, M, rtol=1e-2, atol=1e-15, itmax=3)[1]
        xs = ref(M*(b - A*x0))
        @test norm(e.unknown.values - xs) ≤ 1e-10*norm(xs - x0) && norm(ref(b) - xs) > 1e-6*norm(xs - x0)
    end

    @testset "MixedF16 Jacobi: stop rule, refinement in one solve, unconverged warning" begin
        R0 = LS_R0[:scaled]
        # Float32 corrections of the unit-diagonal system reach ~3e-3 of R0 here
        _, x, w = ls_solve(setup(Cg(), Jacobi(), MixedF16(); rtol=1e-2))
        @test jacobi_res(:scaled, x) ≤ 1.05e-2*R0 && isempty(w)
        _, x = ls_solve(setup(Cg(), Jacobi(), MixedF16(); rtol=0.0, atol=1e-2*R0))
        @test jacobi_res(:scaled, x) ≤ 1e-2*R0
        _, x = ls_solve(setup(Cg(), Jacobi(), MixedF16(); rtol=1e-8); kind=:plain)
        @test jacobi_res(:plain, x) ≤ 1.1e-8*LS_R0[:plain]
        _, _, w = ls_solve(setup(Cg(), Jacobi(), MixedF16(); rtol=1e-12, itmax=2))
        @test length(w) == 1 && occursin(r"^Cg \(MixedF16\) solve did not converge in \d+ iterations \(iterative refinement stopped after 20 corrections\)", w[1])
        # beyond the 2048 at which a Float16 sum stalls: XVector dots accumulate in Float32
        x16 = XCALibre.Multithread.XVector(ones(Float16, 50_000))
        @test Float64(Krylov.kdot(50_000, x16, x16)) ≈ 50_000 rtol=1e-2
    end

    @testset "unconverged-solve warnings are rate limited per equation" begin
        e1, e2 = (ls_system(LS_HOST, setup(Cg(), Jacobi(); rtol=0.0, atol=1e-14, itmax=2); kind=:plain) for _ ∈ 1:2)
        logger = Test.TestLogger(min_level=Warn)
        with_logger(logger) do
            foreach(_ -> (fill!(e1.unknown.values, 0.0); linsolve!(e1)), 1:SV.UNCONVERGED_MAXLOG + 5)
            fill!(e2.unknown.values, 0.0); linsolve!(e2)
        end
        @test count(l -> occursin("did not converge", string(l.message)), logger.logs) == SV.UNCONVERGED_MAXLOG + 1
    end

    @testset "XVector primitives, threads and first touch" begin
        MT = XCALibre.Multithread
        XV = MT.XVector
        for T ∈ (Float64, Float32), n ∈ (1, 100_003)
            a, b = rand(T, n), rand(T, n)
            x, y = XV(copy(a)), XV(copy(b))
            s, t, tol = T(0.7), T(-1.3), 10eps(T)*n
            @test similar(x) isa XV{T} && length(similar(x, 0)) == 0 && x == a && pointer(x) == pointer(parent(x))
            @test isapprox(Krylov.kdot(n, x, y), dot(a, b); rtol=tol) && Krylov.kdot(n, x, y) == Krylov.kdot(n, x, y)
            @test isapprox(Krylov.knorm(n, x), norm(a); rtol=tol)
            @test Krylov.kaxpy!(n, s, x, copy(y)) ≈ b .+ s .* a && Krylov.kaxpby!(n, s, x, t, XV(copy(b))) ≈ s .* a .+ t .* b
            @test Krylov.kscal!(n, s, XV(copy(a))) ≈ s .* a && Krylov.kscalcopy!(n, similar(x), s, x) ≈ s .* a
            @test Krylov.kdivcopy!(n, similar(x), x, s) ≈ a ./ s && Krylov.kcopy!(n, similar(x), x) == a
            @test all(==(s), Krylov.kfill!(similar(x), s))
        end
        n = 200_000
        A = SymTridiagonal(fill(4.0, n), fill(-1.0, n - 1))
        a, b = rand(n), rand(n)
        x, y = XV(copy(a)), XV(copy(b))
        d = Krylov.kdot(n, x, y)
        nested = zeros(4)
        Threads.@threads for i ∈ 1:4
            nested[i] = Krylov.kdot(n, x, y)
        end
        @test all(==(d), nested) && all(==(d), fetch.([Threads.@spawn Krylov.kdot(n, x, y) for _ ∈ 1:4]))
        # a Krylov workspace on XVector storage, solving inside another threaded region
        sols = Vector{Any}(undef, 2)
        Threads.@threads for i ∈ 1:2
            ws = Krylov.CgWorkspace(Krylov.KrylovConstructor(XV(copy(b))))
            Krylov.krylov_solve!(ws, A, XV(copy(b)); rtol=1e-10, atol=0.0)
            sols[i] = Krylov.solution(ws)
        end
        @test sols[1] isa XV{Float64} && sols[1] == sols[2] && isapprox(A*sols[1], b; rtol=1e-8)
        D = SparseXCSR(sparsecsr(collect(1:n), collect(1:n), fill(2.0, n), n, n))
        @test D*a == 2 .* a && D*XV(copy(a)) == 2 .* a
        # chunk c runs on Base's static thread c, so loops reuse the pages first touch placed
        k = Threads.threadpoolsize()
        owner, static = zeros(Int, k), zeros(Int, k)
        MT._each_chunk_task(c -> (owner[c] = Threads.threadid()), k)
        Threads.@threads :static for c ∈ 1:k
            static[c] = Threads.threadid()
        end
        @test owner == static
        @test_throws Exception MT._each_chunk_task(c -> c == k && error("chunk"), k)
        @test MT._cpu_workgroup(LaunchSettings(cpu=0), 0) ≥ 1
        hits = Int[]
        MT.with(() -> foreach_cell(i -> push!(hits, i), Int[]), LAUNCH => LaunchSettings(cpu=0))
        @test isempty(hits)
        # first touch changes where pages live, never values; a run's static backend builds the fields
        @test first_touch(a) == a && first_touch(a) !== a
        B = SparseXCSR(sparsecsr([1:n; 1:n-1], [1:n; 2:n], rand(2n - 1), n, n))
        Bt = first_touch(B)
        @test typeof(Bt) == typeof(B) && Bt*a == B*a
        m3 = test_mesh_3d(4, 4, 4)
        m = first_touch(m3)
        @test typeof(m) == typeof(m3) && all(getfield(m, f) == getfield(m3, f) for f ∈ fieldnames(typeof(m3)))
        with_launch(CPU(static=true), AutoTune()) do
            @test XCALibre._get_backend(m3) === CPU(static=true) && ScalarField(m3).values == zeros(length(m3.cells))
        end
        @test XCALibre._get_backend(m3) === CPU()
        # foreach_cell on CPU(static=true): the result of CPU(), every chunk on one thread
        each(f, y, backend) = with_launch(() -> foreach_cell(f, y), backend, AutoTune())
        n = 300_001
        xf = rand(n)
        ys, yd, tid = zeros(n), zeros(n), zeros(Int, n)
        each(i -> (ys[i] = 2xf[i] + i), ys, CPU(static=true))
        each(i -> (yd[i] = 2xf[i] + i), yd, CPU())
        each(i -> (tid[i] = Threads.threadid()), tid, CPU(static=true))
        @test ys == yd == 2 .* xf .+ (1:n)
        owners = [unique(tid[MT._chunk(n, Threads.nthreads(), c)]) for c ∈ 1:Threads.nthreads()]
        @test all(length(o) == 1 for o ∈ owners) && length(unique(first.(owners))) == Threads.nthreads()
    end
end

# NEW SECTION: PETSc mappings
if TB.name === :mpi
    ext = Base.get_extension(XCALibre, :XCALibrePETScExt)
    lib = ext._petsclib(Float64, 0)

    # GAMG rounds global row ids held in PetscReal: Float32 builds before 3.26.99 refuse above 2^24 + 1 rows at setup
    @testset "GAMG global-id limit" begin
        gamg = merge((; ksp_type="cg", pc_type=ext._pc_type(AMG_SA)), ext._pc_options(AMG_SA, Cg()))
        lim = Int(maxintfloat(Float32)) + 1
        @test ext._uses_gamg(gamg) && ext._uses_gamg((pc_type="jacobi", sub_pc_type="gamg")) && !ext._uses_gamg((pc_type="jacobi",))
        @test ext._gamg_ids_exact(v"3.22.0", Float32, lim) && !ext._gamg_ids_exact(v"3.22.0", Float32, lim + 1)
        @test !ext._gamg_ids_exact(v"3.26.0", Float32, 33_402_240) && ext._gamg_ids_exact(v"3.26.99", Float32, 33_402_240)
        @test ext._gamg_ids_exact(v"3.22.0", Float64, 33_402_240)
        @test isnothing(ext._check_gamg_ids(v"3.22.0", Float32, (pc_type="jacobi",), 33_402_240))
        @test isnothing(ext._check_gamg_ids(v"3.22.0", Float32, gamg, lim))
        @test_throws "FullPrecision()" ext._check_gamg_ids(v"3.22.0", Float32, gamg, lim + 1)
        @test_throws ErrorException ext._check_gamg_ids(v"3.22.0", Float16, gamg, 4096)
        @test ext._petsc_version(lib) >= v"3.0"
    end

    @testset "PETSc guards: hypre, private symbols, per-equation petsc_options" begin
        @test ext._hypre_on_device(lib) isa Bool && !BoomerAMG().device && BoomerAMG(device=true).device
        @test ext._petsc_global(lib, :use_gpu_aware_mpi) != C_NULL
        @test_throws "-use_gpu_aware_mpi 0" ext._petsc_global(lib, :xcalibre_no_such_symbol)
        o = (all="-log_view", U="-pc_type asm")
        @test ext._options_for("-ksp_monitor", "p") == "-ksp_monitor" && ext._options_for(o, "U") == "-log_view -pc_type asm"
        @test ext._options_for(o, "p") == "-log_view" && ext._options_for((p="-pc_type sor",), "p") == "-pc_type sor"
        # without hypre BoomerAMG fails at solver construction, not mid-run
        HYPRE || @test_throws ErrorException linsolve!(ls_system(LS_MESH, setup(Cg(), BoomerAMG())))
        @test_throws r"use BoomerAMG\(\)" linsolve!(ls_system(LS_MESH, setup(Cg(), AMG(RugeStuben()))))
        @test_throws ArgumentError linsolve!(ls_system(LS_MESH, setup(Cg(), Jacobi(), MixedF16())))
    end

    # three Cg iterations from x₀: the iterate still carries every preconditioner setting
    amg3(pc; o="") = ls_solve(setup(Cg(), pc; rtol=0.0, itmax=3); kind=:plain, petsc_options=o)[2]
    gap(a, b) = maximum(abs, a - b)/maximum(abs, b)
    const GAMG_COMMON = "-pc_type gamg -pc_gamg_reuse_interpolation true -pc_mg_cycle_type v -pc_gamg_coarse_eq_limit 50 " *
        "-pc_gamg_aggressive_coarsening 0"
    @testset "AMG($(nameof(typeof(c))); smoother=$(nameof(typeof(s)))) runs as the GAMG options it names" for (c, s, sweeps, opts) ∈ (
            (SmoothedAggregation(), Jacobi(), 2, "-pc_gamg_agg_nsmooths 1 -pc_gamg_threshold 0.0 -mg_levels_ksp_type richardson " *
                "-mg_levels_pc_type jacobi -mg_levels_ksp_richardson_scale 0.6666666666666666 -mg_levels_ksp_max_it 2"),
            (Pairwise(), Chebyshev(), 1, "-pc_gamg_agg_nsmooths 0 -mg_levels_ksp_type chebyshev -mg_levels_pc_type jacobi " *
                "-mg_levels_ksp_max_it 3 -mg_levels_ksp_chebyshev_esteig 0,0.11000000000000001,0,1.1"),
            (Pairwise(), SymGaussSeidel(), (0, 2), "-pc_gamg_agg_nsmooths 0 -mg_levels_ksp_type richardson -mg_levels_pc_type sor " *
                "-mg_levels_pc_sor_its 1 -mg_levels_pc_sor_local_symmetric true -pc_mg_distinct_smoothup true " *
                "-mg_levels_ksp_max_it 0 -mg_levels_up_ksp_max_it 2"))
        @test gap(amg3(AMG(c; smoother=s, sweeps, coarsest=50)), amg3(Jacobi(); o="$GAMG_COMMON $opts")) ≤ 1e-12
    end

    @testset "AMG settings take effect on a distributed mesh; passthrough KSPs keep the serial stop rule" begin
        base = amg3(AMG_SA)
        for a ∈ (AMG(SmoothedAggregation(); smoother=Chebyshev(), coarsest=50), AMG(; coarsest=50),
                AMG(SmoothedAggregation(); sweeps=(2, 3), coarsest=50))
            @test gap(base, amg3(a)) > 1e-12
        end
        # KSPs outside the curated four keep PETSc's side and norm: no Jacobi side options forced on them
        R0 = LS_R0[:scaled]
        _, x, w = ls_solve(setup(Gmres(), Jacobi(); rtol=1e-3); petsc_options="-ksp_type fgmres")
        @test 1e-6R0 ≤ jacobi_res(:scaled, x) ≤ 1e-3R0 && isempty(w)
    end

    @testset "a new matrix reaches a used preconditioner: $o" for o ∈ ("-pc_type jacobi", "-pc_type sor", "-pc_type bjacobi -sub_pc_type ilu")
        few = setup(Bicgstab(), Jacobi(); rtol=0.0, itmax=3)
        x = with_logger(NullLogger()) do
            e = ls_system(LS_MESH, few; kind=:plain, petsc_options=o)
            linsolve!(e)
            edit!(e.eqn, orig_ids(LS_MESH), :scaled)
            copyto!(e.unknown.values, WARM[orig_ids(LS_MESH)])
            linsolve!(e)
            gather_cells(TB, LS_MESH, e.unknown.values)
        end
        @test isequal(x, ls_solve(few; petsc_options=o)[2])
    end

    @testset "transpose solve of the symmetric system" begin
        e = ls_system(LS_MESH, setup(Cg(), Jacobi(); rtol=1e-12); kind=:plain)
        linsolve!(e)
        y = ScalarField(LS_MESH)
        fill!(y.values, 15)
        @test linsolve_transpose!(y, e, copy(XCALibre.Solve.rhs(e))).converged
        @test maxdiff(y.values, e.unknown.values) ≤ 1e-8*scale(e.unknown.values)
    end
end
