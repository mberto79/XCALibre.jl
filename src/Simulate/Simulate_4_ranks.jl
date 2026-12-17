export allreduce, is_root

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
    is_root(region)

Whether this is the first rank of `region` (always on one rank): where host-only work, such as
writing a file, is done once.
"""
is_root(r::Region) = is_report_rank(domain(r))
