# Backend context of the fast gate: one test, written once, runs on CPU, a GPU or 2-rank MPI.

"""
    TestBackend(name::Symbol, backend=CPU(); comm=nothing)

The backend a test runs on: `:cpu`, a GPU (`:cuda` with `CUDABackend()`) or `:mpi` (CPU ranks of `comm`).
[`backend_mesh`](@ref) moves an in-memory test mesh onto it and [`gather_cells`](@ref) returns cell values on the
host in the original cell order, on every rank.
"""
struct TestBackend{B,C}
    name::Symbol
    backend::B
    comm::C
end
TestBackend(name::Symbol, backend=CPU(); comm=nothing) = TestBackend(name, backend, comm)

Base.show(io::IO, tb::TestBackend) = print(io, "TestBackend(:", tb.name, ")")

is_distributed(tb::TestBackend) = tb.comm !== nothing

# a new temporary directory, the same on every rank
shared_dir(tb::TestBackend) = is_distributed(tb) ?
    (MPI = Distribute.MPI; MPI.bcast(MPI.Comm_rank(tb.comm) == 0 ? mktempdir() : "", tb.comm; root=0)) : mktempdir()

"""
    backend_mesh(tb::TestBackend, mesh; periodic_patches=())

`mesh` on the backend of `tb`: itself on the CPU, adapted to a GPU, distributed over the ranks of
`tb.comm`, with the patch pairs `periodic_patches` connected (on one rank each).
"""
backend_mesh(tb::TestBackend, mesh; periodic_patches=()) = is_distributed(tb) ?
    Distribute.distribute(Distribute.MPI.Comm_rank(tb.comm) == 0 ? mesh : nothing; comm=tb.comm, periodic_patches) :
    adapt(tb.backend, isempty(periodic_patches) ? mesh : connect(mesh, collect(periodic_patches)))

"""
    gather_cells(tb::TestBackend, mesh, values)

Cell values (an array or a scalar field) on the host in the original cell order, on every rank;
`mesh` is the mesh the values live on.
"""
gather_cells(tb::TestBackend, mesh, f::AbstractScalarField) = gather_cells(tb, mesh, f.values)
function gather_cells(tb::TestBackend, mesh, values::AbstractArray)
    is_distributed(tb) || return Array(values)
    n = mesh.partition.n_owned
    MPI = Distribute.MPI
    parts = MPI.bcast(MPI.gather((Array(mesh.orig_cells[1:n]), Array(values[1:n])), tb.comm), tb.comm)
    out = Vector{eltype(values)}(undef, sum(p -> length(p[1]), parts))
    for (ids, v) ∈ parts
        out[ids] .= v
    end
    out
end
