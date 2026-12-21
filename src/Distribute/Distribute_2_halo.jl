export HaloExchange, halo_exchange!

# halo schedule with one buffer pair per neighbour (width 1 scalar, 3 vector, 4 both, 9 tensor) and
# persistent MPI requests bound to them, so repeat exchanges only start and wait
struct HaloExchange{TF,VI,VB}
    comm::MPI.Comm
    neighbours::Vector{Int}
    send_idx::Vector{VI}          # owned cell ids to pack, per neighbour (backend arrays)
    recv_idx::Vector{VI}          # ghost cell ids to fill, per neighbour
    send_bufs::Vector{VB}
    recv_bufs::Vector{VB}
    host_send::Vector{Vector{TF}} # staging mirrors; empty when cuda_aware
    host_recv::Vector{Vector{TF}}
    send_reqs::MPI.MultiRequest   # persistent, bound to the MPI-facing buffers
    recv_reqs::MPI.MultiRequest
    width::Int
    cuda_aware::Bool              # true = MPI reads device buffers directly (CPU or CUDA-aware MPI)
end

# index and buffer arrays follow the mesh's own arrays, so a mesh fixes its halo type before any exchange
_halo_index(mesh, n) = similar(mesh.cell_nodes, n)
_halo_buffer(mesh, n) = similar(mesh.cell_volume, n)
_halo_type(mesh) = HaloExchange{value_type(mesh), typeof(_halo_index(mesh, 0)), typeof(_halo_buffer(mesh, 0))}

# cuda_aware=false forces host staging on a GPU mesh (path comparison / non-aware MPI); the
# CUDA-awareness query is answered only after MPI.Init, so it is made in the body
function HaloExchange(dmesh::DistributedMesh, width::Integer; comm=getfield(dmesh, :comm),
        cuda_aware::Union{Nothing,Bool}=nothing)
    MPI.Initialized() || MPI.Init()
    cuda_aware = something(cuda_aware, _get_backend(dmesh) isa KernelAbstractions.CPU || MPI.has_cuda())
    TF = value_type(dmesh)
    procs = getfield(dmesh, :procs)
    on_mesh(v) = copyto!(_halo_index(dmesh, length(v)), v)
    send_idx = [on_mesh(pp.send_cells) for pp ∈ procs]
    recv_idx = [on_mesh(pp.recv_ghosts) for pp ∈ procs]
    send_bufs = [_halo_buffer(dmesh, width*length(pp.send_cells)) for pp ∈ procs]
    recv_bufs = [_halo_buffer(dmesh, width*length(pp.recv_ghosts)) for pp ∈ procs]
    host_send = Vector{TF}[Vector{TF}(undef, cuda_aware ? 0 : width*length(pp.send_cells)) for pp ∈ procs]
    host_recv = Vector{TF}[Vector{TF}(undef, cuda_aware ? 0 : width*length(pp.recv_ghosts)) for pp ∈ procs]
    send_reqs, recv_reqs = MPI.MultiRequest(length(procs)), MPI.MultiRequest(length(procs))
    for (k, pp) ∈ enumerate(procs)
        MPI.Send_init(cuda_aware ? send_bufs[k] : host_send[k], pp.neighbour, _tag(width), comm, send_reqs[k])
        MPI.Recv_init(cuda_aware ? recv_bufs[k] : host_recv[k], pp.neighbour, _tag(width), comm, recv_reqs[k])
    end
    MPI.add_finalize_hook!(() -> (MPI.free(send_reqs); MPI.free(recv_reqs))) # MPI warns on unfreed persistent requests
    H = _halo_type(dmesh)
    H(comm, Int[pp.neighbour for pp ∈ procs], fieldtype(H, :send_idx)(send_idx), fieldtype(H, :recv_idx)(recv_idx),
        fieldtype(H, :send_bufs)(send_bufs), fieldtype(H, :recv_bufs)(recv_bufs), host_send, host_recv,
        send_reqs, recv_reqs, Int(width), cuda_aware)
end

# NEW SECTION: pack/unpack kernels

# a cell's entries as numbers: a scalar, the components of a vector or tensor, those of each field of a tuple in order
@inline _entries(x, c) = _numbers(x[c])
@inline _entries(t::Tuple, c) = _cat(map(f -> _entries(f, c), t)...)
@inline _numbers(v::Number) = (v,)
@inline _numbers(v::StaticArray) = Tuple(v)
@inline _cat(a, b...) = (a..., _cat(b...)...)
@inline _cat() = ()

# writes a cell's entries from buf after offset o; returns the offset past them
@inline _store!(φ::AbstractScalarField, c, buf, o) = (φ[c] = buf[o + 1]; o + 1)
@inline _store!(U::AbstractVectorField, c, buf, o) = (U[c] = SVector{3}(buf[o + 1], buf[o + 2], buf[o + 3]); o + 3)
@inline _store!(t::TensorField, c, buf, o) = (t[c] = SMatrix{3,3}(ntuple(k -> buf[o + k], Val(9))); o + 9)
@inline _store!(t::Tuple, c, buf, o) = _store!(Base.tail(t), c, buf, _store!(first(t), c, buf, o))
@inline _store!(::Tuple{}, c, buf, o) = o

@kernel function _pack!(buf, x, idx)
    i = @index(Global)
    @inbounds begin
        e = _entries(x, idx[i])
        w = length(e)
        for k ∈ 1:w
            buf[w*(i - 1) + k] = e[k]
        end
    end
end

@kernel function _unpack!(x, buf, idx)
    i = @index(Global)
    @inbounds _store!(x, idx[i], buf, (i - 1)*_width(x))
end

# adjoint scatter: same owned cell may receive from several neighbours concurrently
@kernel function _unpack_add!(phi::AbstractScalarField, buf, idx)
    i = @index(Global)
    @inbounds begin
        c = idx[i]
        Atomix.@atomic phi.values[c] += buf[i]
    end
end

@kernel function _unpack_add!(U::AbstractVectorField, buf, idx)
    i = @index(Global)
    @inbounds begin
        c = idx[i]
        Atomix.@atomic U.x.values[c] += buf[3i-2]
        Atomix.@atomic U.y.values[c] += buf[3i-1]
        Atomix.@atomic U.z.values[c] += buf[3i]
    end
end

@kernel function _zero!(phi::AbstractScalarField, idx)
    i = @index(Global)
    @inbounds phi[idx[i]] = zero(value_type(phi))
end

@kernel function _zero!(U::AbstractVectorField, idx)
    i = @index(Global)
    @inbounds U[idx[i]] = zero(SVector{3,value_type(U)})
end

# NEW SECTION: exchange

# exchange rounds since load; test/gate/distributed.jl budgets them per iteration, so a new round is a regression
const HALO_COUNT = Ref(0)

# one tag base per width (adjoint uses base+1) so schedules sharing a neighbour never match each other
_tag(width::Integer) = 10width

_mpi_send_buf(H, k) = H.cuda_aware ? H.send_bufs[k] : H.host_send[k]
_mpi_recv_buf(H, k) = H.cuda_aware ? H.recv_bufs[k] : H.host_recv[k]

# fills ghosts of phi with the owners' values; receives are started before packing
function halo_exchange!(phi, H::HaloExchange)
    HALO_COUNT[] += 1
    # MPI uses device buffers outside stream order: kernels still reading recv_bufs end first
    H.cuda_aware && wait_device(phi)
    MPI.Startall(H.recv_reqs)
    for k ∈ eachindex(H.neighbours)
        idx = H.send_idx[k]
        launch!(_pack!, length(idx), H.send_bufs[k], phi, idx)
    end
    H.cuda_aware && wait_device(phi) # a staged copy to the host waits for the packs itself
    H.cuda_aware || foreach(copyto!, H.host_send, H.send_bufs)
    MPI.Startall(H.send_reqs)
    MPI.Waitall(H.recv_reqs)
    for k ∈ eachindex(H.neighbours)
        H.cuda_aware || copyto!(H.recv_bufs[k], H.host_recv[k])
        idx = H.recv_idx[k]
        launch!(_unpack!, length(idx), phi, H.recv_bufs[k], idx)
    end
    MPI.Waitall(H.send_reqs)
    phi
end

# transpose of halo_exchange!: ghost cotangents accumulate into their owners, ghosts are zeroed
function halo_exchange_adjoint!(phi, H::HaloExchange)
    # message direction reverses, so buffer roles swap (recv_bufs sized for ghosts); the persistent
    # requests are bound to the forward direction, so this path takes its own
    rreqs, sreqs = MPI.MultiRequest(length(H.neighbours)), MPI.MultiRequest(length(H.neighbours))
    H.cuda_aware && wait_device(phi)
    for k ∈ eachindex(H.neighbours)
        MPI.Irecv!(_mpi_send_buf(H, k), H.comm, rreqs[k]; source=H.neighbours[k], tag=_tag(H.width) + 1)
    end
    for k ∈ eachindex(H.neighbours)
        idx = H.recv_idx[k]
        launch!(_pack!, length(idx), H.recv_bufs[k], phi, idx)
        launch!(_zero!, length(idx), phi, idx)
    end
    H.cuda_aware && wait_device(phi)
    for k ∈ eachindex(H.neighbours)
        H.cuda_aware || copyto!(H.host_recv[k], H.recv_bufs[k])
        MPI.Isend(_mpi_recv_buf(H, k), H.comm, sreqs[k]; dest=H.neighbours[k], tag=_tag(H.width) + 1)
    end
    MPI.Waitall(rreqs)
    for k ∈ eachindex(H.neighbours)
        H.cuda_aware || copyto!(H.send_bufs[k], H.host_send[k])
        idx = H.send_idx[k]
        launch!(_unpack_add!, length(idx), phi, H.send_bufs[k], idx)
    end
    MPI.Waitall(sreqs)
    phi
end
