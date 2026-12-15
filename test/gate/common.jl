# Helpers shared by the theme files: TB is the backend of this run (test/gate/run.jl).
using XCALibre, XCALibre.Testing, Test, StaticArrays, LinearAlgebra

const SERIAL = TestBackend(:cpu)

# host values of a field in the original cell order, on every rank
host_cells(tb, mesh, s::AbstractScalarField) = gather_cells(tb, mesh, s.values)
host_cells(tb, mesh, v::AbstractVectorField) =
    [SVector(c...) for c ∈ zip((gather_cells(tb, mesh, getfield(v, k).values) for k ∈ (:x, :y, :z))...)]
host_cells(tb, mesh, t::AbstractTensorField) = [SMatrix{3,3}(c...) for c ∈ zip((gather_cells(tb, mesh,
    getfield(t, k).values) for k ∈ (:xx, :yx, :zx, :xy, :yy, :zy, :xz, :yz, :zz))...)]

maxdiff(a, b) = maximum(norm(x - y) for (x, y) ∈ zip(a, b))
scale(a) = max(maximum(norm, a), eps())

# f(tb) on this backend; off the CPU, also equal to the serial host result within rtol (relative to its size)
function on_backend(f; rtol)
    r = f(TB)
    TB.name === :cpu || @test maxdiff(r, f(SERIAL)) <= rtol*scale(r)
    r
end

# one boundary condition per patch of the host mesh, made by bc(patch name)
patch_bcs(mesh, bc) = [bc(b.name) for b ∈ mesh.boundaries]
