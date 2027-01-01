export wrote!

# NEW SECTION: the writes of a field

# what the framework knows of the values of a field: how often they were written, whether those of the ghost cells follow, and what makes
# them (`nothing` where their owner writes them)
mutable struct Track
    writes::Int
    ghosts::Bool
    maker::Any
end
Track() = Track(0, true, nothing)
Base.show(io::IO, t::Track) = print(io, "Track(", t.writes, ")")

# the track of an adapted field: that of the field where the array is the same, one of its own on another device
adapted_track(::KernelView, v, φ) = nothing
adapted_track(to, v, φ) = isbits(v) ? nothing : v === φ.values ? φ.track : Track()

# components that count as written together
as_one(cs::Tuple) = (t = first(cs).track; map(c -> typeof(c).name.wrapper(c.values, t), cs))

track(φ) = nothing
_wrote!(::Nothing, ghosts) = nothing
_wrote!(t::Track, ghosts) = (t.writes += 1; t.ghosts = ghosts; nothing)
"""
    wrote!(φ; ghosts=true)

Counts a write of the field `φ` made outside a broadcast (a kernel, a copy into its arrays), so that what is made from `φ` is made again
before it is read. `ghosts=false`: the values of the ghost cells are not those of their owners yet.
"""
wrote!(φ; ghosts=true) = _wrote!(track(φ), ghosts)
# its ghost cells took the values of their owners
exchanged!(φ) = (t = track(φ); isnothing(t) || (t.ghosts = true); nothing)
maker(φ) = (t = track(φ); isnothing(t) ? nothing : t.maker)
