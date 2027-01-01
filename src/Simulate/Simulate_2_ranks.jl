export allreduce, allgather, is_root, Area, MassFlux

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

Weight of `surface_integral`: the face area, `Σ f A_f`.
"""
struct Area end

"""
    MassFlux()

Weight of `surface_integral`: the face flux of mass, `Σ f ṁ_f` (of volume in a flow of constant density); for mass-weighted averages.
"""
struct MassFlux end

"""
    patch_faces(region, patch)

The faces of `patch` in the mesh of `region`, a range of face indices (empty on a rank that owns no face of it).
"""
patch_faces(r::Region, patch::Symbol) = patch_ids(mesh(r), patch)

_weights(::Area, r) = mesh(r).faces.area
_weights(::MassFlux, r) = mass_flux(r.models, r)
# the face flux `MassFlux()` weighs with, by the flow of the models
mass_flux(models, r) = throw(ArgumentError("weight=MassFlux(): this region has no flow, and no face flux"))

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
