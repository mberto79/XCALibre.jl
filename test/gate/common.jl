# Helpers shared by the theme files: TB is the backend of this run (test/gate/run.jl).
using XCALibre, XCALibre.Testing, Test, StaticArrays, LinearAlgebra, Serialization
using XCALibre.Discretise: bind_patches

const SERIAL = TestBackend(:cpu)

# host values of a field in the original cell order, on every rank
host_cells(tb, mesh, s::AbstractScalarField) = gather_cells(tb, mesh, s.values)
host_cells(tb, mesh, v::AbstractVectorField) =
    [SVector(c...) for c ∈ zip((gather_cells(tb, mesh, getfield(v, k).values) for k ∈ (:x, :y, :z))...)]
host_cells(tb, mesh, t::AbstractTensorField) = [SMatrix{3,3}(c...) for c ∈ zip((gather_cells(tb, mesh,
    getfield(t, k).values) for k ∈ (:xx, :yx, :zx, :xy, :yy, :zy, :xz, :yz, :zz))...)]

maxdiff(a, b) = maximum(norm(x - y) for (x, y) ∈ zip(a, b))
scale(a) = max(maximum(norm, a), eps())

# serial results by theme, test set and call within it: the cpu run writes them, later backends of the same
# gate read them; rows a backend skips do not shift the others
const SERIAL_DIR = get(ENV, "XCAL_GATE_SERIAL", "")
const CALLS = Dict{String,Int}()
function serial_path()
    isempty(SERIAL_DIR) && return ""
    set = Test.get_testset().description
    n = CALLS[set] = get(CALLS, set, 0) + 1
    joinpath(SERIAL_DIR, "$(nameof(@__MODULE__))_$(hash((set, n))).jls")
end

# f(tb) on this backend; off the CPU, also equal to the serial host result within rtol (relative to its size)
function on_backend(f; rtol)
    r = f(TB)
    path = serial_path()
    if TB.name === :cpu
        isempty(path) || serialize(path, r)
    else
        @test maxdiff(r, isfile(path) ? deserialize(path) : f(SERIAL)) <= rtol*scale(r)
    end
    r
end

# the rows a test runs on this backend: all on the cpu (it proves the maths), those at `keep` elsewhere (one per kernel
# family shows the device or distributed path matches)
on_device(rows, keep) = TB.name === :cpu ? rows : [rows[i] for i ∈ keep]

# the `time` of a run: steady without `dt`
run_time(; iterations, dt=nothing, scheme=Euler(), outer_loops=1, tolerance=4e-10, stop_when=Converged(tolerance)) =
    isnothing(dt) ? Steady(; iterations, stop_when) : Transient(scheme; dt, iterations, outer_loops)

# one boundary condition per patch of the host mesh, made by bc(patch name)
patch_bcs(mesh, bc) = [bc(b.name) for b ∈ mesh.boundaries]

# the bound equation of an unknown of the first region
solved(sim, name) = XCALibre.Driver.solved_equation(sim.runs[1], name)
# the flux of the flow
flux_of(sim) = sim[haskey(sim.region.fields, :mdotf) ? :mdotf : :phif]
# a case with other conditions for some of its fields
with_boundaries(c; extra...) = Configuration(; c.algorithm, c.schemes, c.solvers, boundaries=(; c.boundaries..., extra...), c.initial)

# the flux of the terms of equation `e` through every face at the present values, out of the owner
function own_fluxes!(F, e, terms=filter(!XCALibre.Equations._is_time, e.eqn.model.terms))
    foreach(XCALibre.Calculate.refresh!, e.gradients)
    XCALibre.Equations.face_fluxes!(F, e.unknown, map(XCALibre.Equations.unmarked, terms), e.bcs, e.mesh, XCALibre.Equations.StepData(e.clock))
    F
end
