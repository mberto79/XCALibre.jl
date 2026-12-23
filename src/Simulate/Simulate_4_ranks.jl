export allreduce, allgather, is_root, surface_integral, Area, MassFlux

# NEW SECTION. Reductions over ranks, public to monitors, models, sources and boundary conditions

"""
    allreduce(region, op, x)

`x` combined over the ranks of `region` with `op` (`+`, `max`, `min`, ...): a number or an array,
the same on every rank. On one rank it returns `x`. Every rank must call it, also a rank that
owns no cell or face of what is reduced: it contributes its neutral value (zero for a sum).
"""
allreduce(r::Region, op, x) = allreduce(domain(r), op, x)
allreduce(domain, op, x) = x

"""
    broadcast(region, x; root=1)

`x` of rank `root` (counted from 1) on every rank of `region`: for a host computation that runs on
one rank (an external code, a file read). On one rank it returns `x`. Every rank must call it.
"""
Base.broadcast(r::Region, x; root::Integer=1) = rank_broadcast(domain(r), x, root)
# Base has methods for numbers and tuples: these keep the call unambiguous
Base.broadcast(r::Region, x::Number; root::Integer=1) = rank_broadcast(domain(r), x, root)
Base.broadcast(r::Region, x::NTuple{N,Any}; root::Integer=1) where N = rank_broadcast(domain(r), x, root)
rank_broadcast(domain, x, root) = x

"""
    allgather(region, xs) -> (all, mine)

The vectors `xs` of the ranks of `region` joined in rank order, the same on every rank, and the range of those of this
rank in it. Every rank must call it.
"""
allgather(r::Region, xs) = allgather(domain(r), xs)
allgather(domain, xs) = xs, eachindex(xs)

"""
    is_root(region)

Whether this is the first rank of `region` (always on one rank): where host-only work, such as
writing a file, is done once.
"""
is_root(r::Region) = is_report_rank(domain(r))

# NEW SECTION. Patch reductions

"""
    Area()

Weight of [`surface_integral`](@ref): the face area, `Σ f A_f`.
"""
struct Area end

"""
    MassFlux()

Weight of [`surface_integral`](@ref): the face flux of the flow algorithm, `Σ f ṁ_f` (the volume flux in
an incompressible run); for mass-weighted averages.
"""
struct MassFlux end

"""
    patch_faces(region, patch)

The faces of `patch` in the mesh of `region`, a range of face indices (empty on a rank that owns no face of it).
"""
patch_faces(r::Region, patch::Symbol) = patch_ids(mesh(r), patch)

"""
    surface_integral(region, patch, f; weight=Area())

`Σ f(face, data) w_f` over the faces of `patch`, summed on the device and over the ranks: a number or an
`SVector`, the same on every rank. `face` is the index of a face in the mesh and `data` holds the mesh
geometry as kernels see it: `data.faces` (`area`, `normal`, `centre` of each face) and `data.owner`
(the cell of each boundary face). Fields reach `f` captured, as in `foreach_face`; `f` returns the same
type on every face. `weight` is [`Area`](@ref) or [`MassFlux`](@ref). Every rank calls it, also a rank
that owns no face of `patch` (it adds zero). Public to monitors, models, sources and boundary conditions.
"""
function surface_integral(r::Region, patch::Symbol, f::F; weight=Area()) where F
    m = mesh(r)
    faces = patch_faces(r, patch)
    data = (; faces=m.faces, owner=m.boundary_cellsID)
    w = _weights(weight, r)
    allreduce_sum(r, patch_sum(fID -> w[fID]*f(fID, data), faces, w))
end

_weights(::Area, r) = mesh(r).faces.area
function _weights(::MassFlux, r)
    phi = restart_field(r, :phi)
    phi === nothing && throw(ArgumentError("weight=MassFlux(): the algorithm of this region has no face flux"))
    phi.values
end

# g(face) for each of `faces`, by kernel on the backend of `like`
function patch_values(g::G, faces, like) where G
    gk = Adapt.adapt(KernelView(), g)
    T = Base.promote_op(gk, Int)
    isconcretetype(T) || throw(ArgumentError("f must return one concrete type on every face, got $T"))
    vals = KernelAbstractions.allocate(KernelAbstractions.get_backend(like), T, length(faces))
    i0 = first(faces) - 1
    length(faces) > 0 && foreach_face(k -> (@inbounds vals[k] = gk(k + i0)), vals)
    vals
end

# Σ g(face) over `faces`, summed on the device; zero of its type when empty
patch_sum(g::G, faces, like) where G = (v = patch_values(g, faces, like); isempty(v) ? zero(eltype(v)) : sum(v))

# a sum over ranks of a number or a static vector (MPI reduces mutable buffers)
allreduce_sum(r, x::Number) = allreduce(r, +, x)
allreduce_sum(r, x::SVector{N,T}) where {N,T} = SVector{N,T}(allreduce(r, +, Vector(x)))
