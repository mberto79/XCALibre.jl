export AbstractShape, Box, Rectangle, Sphere, Circle, Cylinder, Cone, inside
export add_cellgroup!, cellgroups, cellgroup, cellgroup_index, in_cellgroup

# NEW SECTION: analytic shapes

"""
    AbstractShape

A region of space, `x ∈ shape` (or `inside(shape, x)`) for a point `x`: `Box`, `Cylinder`, `Sphere`, `Cone`; in 2D
`Rectangle` and `Circle`; their unions (`a ∪ b`), intersections (`a ∩ b`) and differences (`setdiff(a, b)`).
A function `x -> Bool` serves wherever a shape does. A cell belongs to a shape when its centre is inside
(bounds included).
"""
abstract type AbstractShape end

"""
    Box(lo, hi)

The axis-aligned box from corner `lo` to corner `hi`. `Box(lo, hi; inside, outside=0)` is an initial value.
"""
struct Box{V} <: AbstractShape
    lo::V
    hi::V
end

"""
    Rectangle(lo, hi)

The axis-aligned rectangle of the x-y plane from corner `lo` to corner `hi` (two coordinates each).
"""
struct Rectangle{V} <: AbstractShape
    lo::V
    hi::V
end

"""
    Sphere(centre, radius)

The ball of `radius` around `centre`; a centre of two coordinates gives a disc of the x-y plane.
`Sphere(centre, radius; inside, outside=0)` is an initial value.
"""
struct Sphere{V,R} <: AbstractShape
    centre::V
    radius::R
    Sphere{V,R}(centre, radius) where {V,R} = new{V,R}(centre, radius) # leaves Sphere(centre, radius) to the keyword form
end

"""
    Circle(centre, radius; inner=0)

The disc of the x-y plane of `radius` around `centre` (two coordinates), an annulus with an `inner` radius.
"""
struct Circle{V,R} <: AbstractShape
    centre::V
    radius::R
    inner::R
end

"""
    Cylinder(p1, p2, radius; inner=0)

The cylinder of `radius` around the axis from `p1` to `p2`, ended by the planes through them; an annular
cylinder with an `inner` radius.
"""
struct Cylinder{V,R} <: AbstractShape
    p1::V
    p2::V
    radius::R
    inner::R
end

"""
    Cone(p1, p2, r1, r2)

The cone frustum around the axis from `p1` (radius `r1`) to `p2` (radius `r2`), ended by the planes through them.
"""
struct Cone{V,R} <: AbstractShape
    p1::V
    p2::V
    r1::R
    r2::R
end

_point(x) = SVector{3}(float.(x))
_planar(x) = SVector{2}(float.(x))
Box(lo, hi; kw...) = _shape(Box(promote(_point(lo), _point(hi))...); kw...)
Rectangle(lo, hi; kw...) = _shape(Rectangle(promote(_planar(lo), _planar(hi))...); kw...)
function Sphere(centre, radius; kw...)
    c, r = SVector{length(centre)}(float.(centre)), float(radius)
    _shape(Sphere{typeof(c),typeof(r)}(c, r); kw...)
end
Circle(centre, radius; inner=zero(radius), kw...) = _shape(Circle(_planar(centre), promote(float(radius), float(inner))...); kw...)
Cylinder(p1, p2, radius; inner=zero(radius), kw...) =
    _shape(Cylinder(promote(_point(p1), _point(p2))..., promote(float(radius), float(inner))...); kw...)
Cone(p1, p2, r1, r2; kw...) = _shape(Cone(promote(_point(p1), _point(p2))..., promote(float(r1), float(r2))...); kw...)

# a shape given with values is an initial value (Preprocess)
_shape(s; kw...) = isempty(kw) ? s : shape_value(s; kw...)
function shape_value end

# the shapes combined
struct Combined{O,A,B} <: AbstractShape
    op::O
    a::A
    b::B
end
Base.union(a::AbstractShape, b::AbstractShape) = Combined(union, a, b)
Base.intersect(a::AbstractShape, b::AbstractShape) = Combined(intersect, a, b)
Base.setdiff(a::AbstractShape, b::AbstractShape) = Combined(setdiff, a, b)

"""
    inside(shape, x)

Whether the point `x` lies in `shape` (a shape or a function `x -> Bool`), bounds included.
"""
inside(f, x) = f(x)::Bool
inside(b::Union{Box,Rectangle}, x) = all(b.lo .<= x[SOneTo(length(b.lo))] .<= b.hi)
inside(s::Sphere, x) = norm(x[SOneTo(length(s.centre))] - s.centre) <= s.radius
inside(c::Circle, x) = c.inner <= norm(x[SOneTo(2)] - c.centre) <= c.radius
inside(c::Cylinder, x) = _on_axis(c.p1, c.p2, x, (t, r) -> c.inner <= r <= c.radius)
inside(c::Cone, x) = _on_axis(c.p1, c.p2, x, (t, r) -> r <= c.r1 + t*(c.r2 - c.r1))
inside(c::Combined{typeof(union)}, x) = inside(c.a, x) || inside(c.b, x)
inside(c::Combined{typeof(intersect)}, x) = inside(c.a, x) && inside(c.b, x)
inside(c::Combined{typeof(setdiff)}, x) = inside(c.a, x) && !inside(c.b, x)
Base.in(x, s::AbstractShape) = inside(s, x)

# the axial fraction t of x between p1 and p2 and its distance r to the axis
function _on_axis(p1, p2, x, within)
    a = p2 - p1
    t = dot(x - p1, a)/dot(a, a)
    0 <= t <= 1 && within(t, norm(x - p1 - t*a))
end

# NEW SECTION: cell groups

"""
    add_cellgroup!(mesh, name, shape)
    add_cellgroup!(mesh, name, cells)

Names the cells of `mesh` whose centre lies in `shape` (an `AbstractShape` or a function `x -> Bool`), or the cells
of the index list `cells`, as the cell group `name`, which sources and rotating zones act on (`group=:name`). A cell
belongs to one group at most: a cell of another group is an error. Returns the mesh.
"""
function add_cellgroup!(mesh, name::Symbol, shape)
    members = [inside(shape, c) for c ∈ Array(mesh.cell_centre)]
    any(members) || throw(ArgumentError("cell group :$name: no cell centre lies in $(nameof(typeof(shape)))"))
    _add_group!(mesh, name, members)
end
function add_cellgroup!(mesh, name::Symbol, cells::AbstractVector{<:Integer})
    members = falses(length(mesh.cell_group))
    members[cells] .= true
    _add_group!(mesh, name, members)
end

# a mesh is named on the host before it is distributed: the partitioner gives each rank, ghosts included, its part
_on_serial_mesh(mesh, what) = nothing

function _add_group!(mesh, name, members)
    _on_serial_mesh(mesh, "cell group :$name")
    groups, names = mesh.cell_group, mesh.groups
    name ∈ names && throw(ArgumentError("cell group :$name exists already"))
    g = Array(groups)
    taken = members .& (g .!= 0)
    any(taken) && throw(ArgumentError("cell group :$name: $(count(taken)) of its cells belong to " *
        join(unique(":" .* string.(names[g[taken]])), ", ") * " already; a cell belongs to one group at most"))
    push!(names, name)
    g[members] .= length(names)
    copyto!(groups, g)
    mesh
end

"""
    cellgroups(mesh)

The cell groups of `mesh`: `name => (; cells, volume)` with the cell count and the total volume of each (the cells
this rank owns on a distributed mesh).
"""
function cellgroups(mesh)
    n = n_owned_cells(mesh)
    g, V = Array(mesh.cell_group)[1:n], Array(mesh.cell_volume)[1:n]
    [name => (cells=count(==(k), g), volume=sum(V[g .== k]; init=zero(eltype(V)))) for (k, name) ∈ enumerate(mesh.groups)]
end

# whether cell i, or a face by its pair of cells, is in group k: a face is when either cell is
@inline in_cellgroup(groups, i::Integer, k) = groups[i] == k
@inline in_cellgroup(groups, c::SVector{2}, k) = in_cellgroup(groups, c[1], k) || in_cellgroup(groups, c[2], k)

# the index of group `name` in the cell-to-group array; a missing name is an error listing the groups
function cellgroup_index(mesh, name::Symbol)
    k = findfirst(==(name), mesh.groups)
    isnothing(k) && throw(ArgumentError("no cell group :$name; the mesh has " * (isempty(mesh.groups) ?
        "none (add one with add_cellgroup!(mesh, :$name, shape))" : join(":" .* string.(mesh.groups), ", "))))
    k
end

"""
    cellgroup(mesh, name)

The cells of the cell group `name` (indices into the mesh's cells, on the host).
"""
cellgroup(mesh, name::Symbol) = findall(==(cellgroup_index(mesh, name)), Array(mesh.cell_group))
