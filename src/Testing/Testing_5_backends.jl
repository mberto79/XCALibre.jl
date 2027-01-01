# Backend context of the fast gate: one test, written once, runs on CPU, a GPU or 2-rank MPI.

"""
    TestBackend(name::Symbol, hardware=Hardware(backend=CPU(), workgroup=name === :cpu ? 8 : 32); comm=nothing)

The backend a test runs on: `:cpu`, a GPU (`:cuda` with `Hardware(backend=CUDABackend(), workgroup=32)`)
or `:mpi` (CPU ranks of `comm`). [`backend_mesh`](@ref) moves an in-memory test mesh onto it, [`backend_hardware`](@ref)
gives the `Hardware` of its configuration and [`gather_cells`](@ref) returns cell values on the
host in the original cell order, on every rank. The workgroup is fixed so results do not depend on
the thread count.
"""
struct TestBackend{H,C}
    name::Symbol
    hardware::H
    comm::C
end
TestBackend(name::Symbol, hardware=Hardware(backend=CPU(), workgroup=name === :cpu ? 8 : 32); comm=nothing) =
    TestBackend(name, hardware, comm)

Base.show(io::IO, tb::TestBackend) = print(io, "TestBackend(:", tb.name, ")")

is_distributed(tb::TestBackend) = tb.comm !== nothing

"""
    backend_mesh(tb::TestBackend, mesh; periodic_patches=())

`mesh` on the backend of `tb`: itself on the CPU, adapted to a GPU, distributed over the ranks of
`tb.comm` (pairs in `periodic_patches` stay on one rank).
"""
backend_mesh(tb::TestBackend, mesh; periodic_patches=()) = is_distributed(tb) ?
    Distribute.distribute(Distribute.MPI.Comm_rank(tb.comm) == 0 ? mesh : nothing; comm=tb.comm, periodic_patches) :
    adapt(tb.hardware.backend, mesh)

"""
    backend_hardware(tb::TestBackend)

The `Hardware` of a configuration on `tb`.
"""
backend_hardware(tb::TestBackend) = tb.hardware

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
