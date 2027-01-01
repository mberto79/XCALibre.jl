export HaloExchange, halo_exchange!

# halo schedule with one buffer pair per neighbour (width: the numbers an entry of a message holds) and
# persistent MPI requests bound to them, so repeat exchanges only start and wait
struct HaloExchange{TF,VI,VB}
    comm::MPI.Comm
    neighbours::Vector{Int}
    send_idx::Vector{VI}          # entries to pack, per neighbour (backend arrays): owned cells
    recv_idx::Vector{VI}          # entries to fill, per neighbour: ghost cells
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
_halo_index(mesh, n) = similar(mesh.boundary_cellsID, n)
_halo_buffer(mesh, n) = similar(mesh.faces.area, value_type(mesh), n)
_halo_type(mesh) = HaloExchange{value_type(mesh), typeof(_halo_index(mesh, 0)), typeof(_halo_buffer(mesh, 0))}

# cuda_aware=false forces host staging on a GPU mesh (path comparison / non-aware MPI); the
# CUDA-awareness query is answered only after MPI.Init, so it is made in the body
function HaloExchange(dmesh::DistributedMesh, width::Integer; kw...)
    procs = getfield(dmesh, :procs)
    HaloExchange(dmesh, width, [pp.neighbour for pp ∈ procs], [pp.send_cells for pp ∈ procs], [pp.recv_ghosts for pp ∈ procs]; kw...)
end
# the entries `sends[k]` go to rank `neighbours[k]` and `recvs[k]` come from it
function HaloExchange(dmesh::DistributedMesh, width::Integer, neighbours, sends, recvs; comm=getfield(dmesh, :comm),
        cuda_aware::Union{Nothing,Bool}=nothing)
    MPI.Initialized() || MPI.Init()
    cuda_aware = something(cuda_aware, _get_backend(dmesh) isa KernelAbstractions.CPU || MPI.has_cuda())
    TF = value_type(dmesh)
    on_mesh(v) = copyto!(_halo_index(dmesh, length(v)), v)
    buffer(v) = _halo_buffer(dmesh, width*length(v))
    staging(v) = Vector{TF}(undef, cuda_aware ? 0 : width*length(v))
    send_idx, recv_idx = map(on_mesh, sends), map(on_mesh, recvs)
    send_bufs, recv_bufs = map(buffer, sends), map(buffer, recvs)
    host_send, host_recv = Vector{TF}[staging(v) for v ∈ sends], Vector{TF}[staging(v) for v ∈ recvs]
    send_reqs, recv_reqs = MPI.MultiRequest(length(neighbours)), MPI.MultiRequest(length(neighbours))
    for (k, rank) ∈ enumerate(neighbours)
        MPI.Send_init(cuda_aware ? send_bufs[k] : host_send[k], rank, _tag(width), comm, send_reqs[k])
        MPI.Recv_init(cuda_aware ? recv_bufs[k] : host_recv[k], rank, _tag(width), comm, recv_reqs[k])
    end
    MPI.add_finalize_hook!(() -> (MPI.free(send_reqs); MPI.free(recv_reqs))) # MPI warns on unfreed persistent requests
    H = _halo_type(dmesh)
    H(comm, Vector{Int}(neighbours), fieldtype(H, :send_idx)(send_idx), fieldtype(H, :recv_idx)(recv_idx),
        fieldtype(H, :send_bufs)(send_bufs), fieldtype(H, :recv_bufs)(recv_bufs), host_send, host_recv,
        send_reqs, recv_reqs, Int(width), cuda_aware)
end

# NEW SECTION: pack/unpack kernels

# numbers an entry of the arrays of a message holds: an array may be of static vectors
_width(x) = _numbers(arrays(x))
_numbers(a::Tuple) = _numbers(eltype(first(a))) + _numbers(Base.tail(a))
_numbers(::Tuple{}) = 0
_numbers(::Type{<:Number}) = 1
_numbers(::Type{E}) where E<:SVector = length(E)

Base.@propagate_inbounds function _load!(buf, a::Tuple, c, o)
    v = first(a)[c]
    for k ∈ 1:length(v)
        buf[o + k] = v[k]
    end
    _load!(buf, Base.tail(a), c, o + length(v))
end
_load!(buf, ::Tuple{}, c, o) = nothing
Base.@propagate_inbounds function _store!(a::Tuple, buf, c, o)
    E = eltype(first(a))
    first(a)[c] = _entry(E, buf, o)
    _store!(Base.tail(a), buf, c, o + _numbers(E))
end
_store!(::Tuple{}, buf, c, o) = nothing
Base.@propagate_inbounds _entry(::Type{<:Number}, buf, o) = buf[o + 1]
Base.@propagate_inbounds _entry(::Type{E}, buf, o) where E<:SVector = E(ntuple(k -> buf[o + k], Val(length(E))))

@kernel function _pack!(buf, arrays, idx)
    i = @index(Global)
    @inbounds _load!(buf, arrays, idx[i], _numbers(arrays)*(i - 1))
end

@kernel function _unpack!(arrays, buf, idx)
    i = @index(Global)
    @inbounds _store!(arrays, buf, idx[i], _numbers(arrays)*(i - 1))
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

# fills ghosts of phi with the owners' values
halo_exchange!(phi, H::HaloExchange) = halo_exchange!(phi, phi, H)
# the entries H names of `to` from those of `from` on their ranks; receives are started before packing
function halo_exchange!(to, from, H::HaloExchange)
    HALO_COUNT[] += 1
    # MPI uses device buffers outside stream order: kernels still reading recv_bufs end first
    H.cuda_aware && wait_device(from)
    MPI.Startall(H.recv_reqs)
    for k ∈ eachindex(H.neighbours)
        idx = H.send_idx[k]
        launch!(_pack!, length(idx), H.send_bufs[k], arrays(from), idx)
    end
    H.cuda_aware && wait_device(from) # a staged copy to the host waits for the packs itself
    H.cuda_aware || foreach(copyto!, H.host_send, H.send_bufs)
    MPI.Startall(H.send_reqs)
    MPI.Waitall(H.recv_reqs)
    for k ∈ eachindex(H.neighbours)
        H.cuda_aware || copyto!(H.recv_bufs[k], H.host_recv[k])
        idx = H.recv_idx[k]
        launch!(_unpack!, length(idx), arrays(to), H.recv_bufs[k], idx)
    end
    MPI.Waitall(H.send_reqs)
    to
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
        launch!(_pack!, length(idx), H.recv_bufs[k], arrays(phi), idx)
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
