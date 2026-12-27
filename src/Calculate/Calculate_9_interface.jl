export InterfaceFacets, interface_facets, interface_facets!, gather!, sum_by_cell!

# NEW SECTION: the facets of an interface

# a list of facets, one entry each in centre, normal, area and cell, and the work arrays that fill it
struct InterfaceFacets{V,S,I,T,W}
    centre::V
    normal::V
    area::S
    cell::I
    level::T
    work::W
end

"""
    interface_facets(region; level=0.5)

Storage for the surface `φ = level` of a cell field, filled by [`interface_facets!`](@ref): one facet per cell of the side
`φ ≥ level` beside a cell below it, as the vectors `centre`, `normal` (unit, out of that side), `area` and `cell`, of
`length(facets)` elements on the backend of the mesh.
"""
function interface_facets(mesh; level=0.5)
    T, backend = value_type(mesh), get_backend(mesh.cell_volume)
    list(E) = KernelAbstractions.zeros(backend, E, 0)
    work = (S=VectorField(mesh), x=VectorField(mesh), cuts=ScalarField(mesh),
        place=KernelAbstractions.zeros(backend, Int32, n_owned_cells(mesh)))
    InterfaceFacets(list(SVector{3,T}), list(SVector{3,T}), list(T), list(Int32), T(level), work)
end
interface_facets(r::Region; kwargs...) = interface_facets(region_mesh(r); kwargs...)
Base.length(facets::InterfaceFacets) = length(facets.cell)
_lists(f::InterfaceFacets) = (f.centre, f.normal, f.area, f.cell)

"""
    interface_facets!(region, facets, φ, ∇φ)

The facets of `φ = level` in the owned cells of this rank, in cell order. The centre of a facet is the mean of the points
where `φ`, linear between two cells, takes the level; its normal is `-∇φ/|∇φ|`; its area is that of the faces between the
two sides projected on the normal, so the areas of a plane add up to the plane's. On ranks `φ` needs its ghost cells: a
solved field has them, one written in a loop takes `exchange!(region, φ)` first.
"""
interface_facets!(r::Region, facets, φ, ∇φ) = interface_facets!(region_mesh(r), facets, φ, ∇φ)
function interface_facets!(mesh::AbstractMesh, facets, φ, ∇φ)
    level = facets.level
    (; S, x, cuts, place) = facets.work
    X, A, n = mesh.cell_centre, mesh.faces.area, mesh.faces.normal
    cut(i, j, xⱼ, Sf) = _crossing(φ[i], φ[j], X[i], xⱼ, Sf, level)
    pair(side) = (f = _own_face(side); j = other_cell(side); cut(own_cell(side), j, from_across(side, X[local_index(j)]), A[f]*n[f]))
    surface_sum!((f, s, i, j) -> cut(i, j, X[j], s*A[f]*n[f]), (S, x, cuts), mesh; boundary=nothing, pair)
    N = _places!(place, cuts)
    foreach(list -> resize!(list, N), _lists(facets))
    (; centre, normal, area, cell) = facets
    N == 0 || foreach_cell(place) do i
        if cuts[i] > 0
            k, g = place[i], -∇φ[i]
            n̂ = g/max(norm(g), floatmin(eltype(g)))
            centre[k], normal[k], area[k], cell[k] = x[i]/cuts[i], n̂, max(S[i]⋅n̂, zero(eltype(g))), i
        end
    end
    facets
end

# the vector area of a face between the two sides, the point of the level on the line between the cells, and 1; else zeros
@inline function _crossing(φP, φN, xP, xN, S, level)
    φP >= level > φN || return (zero(S), zero(xP), zero(φP))
    (S, xP + (φP - level)/(φP - φN)*(xN - xP), one(φP))
end

# the place of each cell with keep > 0 in a dense list, and the length of the list
function _places!(place, keep)
    isempty(place) && return 0
    foreach_cell(i -> place[i] = keep[i] > 0, place)
    N = Int(sum(place))
    N == 0 && return 0
    AK.accumulate!(+, place; init=zero(eltype(place)))
    N
end

"""
    gather!(region, facets)

Gives every rank the facets of all ranks, in rank order, for work on the whole surface on every rank (ray tracing).
`facets.cell` is 0 on those of the other ranks. In a serial run nothing changes.
"""
gather!(mesh::AbstractMesh, facets::InterfaceFacets) = facets
gather!(r::Region, facets) = gather!(region_mesh(r), facets)

# NEW SECTION: sums by cell

"""
    sum_by_cell!(q, cell, value)

`q[c] = Σ value[k]` over the `k` with `cell[k] == c`, zero in the other cells; entries with `cell[k] == 0` are left out. The
values of a cell are added in the order of `k`, so the result does not depend on the threads, the backend or, where `k` is
the same on every rank (a ray), the ranks.
"""
function sum_by_cell!(q, cell, value)
    foreach_cell(c -> q[c] = zero(q[c]), q)
    isempty(cell) && return q
    key = similar(cell, UInt64, length(cell)) # sorted by cell, then k
    foreach_cell(k -> key[k] = UInt64(cell[k]) << 32 | UInt64(k), key)
    AK.sort!(key)
    foreach_cell(key) do a
        c = _cell_of(key[a])
        if c != 0 && (a == 1 || _cell_of(key[a-1]) != c)
            total = zero(eltype(value))
            while a <= length(key) && _cell_of(key[a]) == c
                total += value[key[a] % UInt32]
                a += 1
            end
            q[c] = total
        end
    end
    q
end
@inline _cell_of(key) = Int(key >> 32)
