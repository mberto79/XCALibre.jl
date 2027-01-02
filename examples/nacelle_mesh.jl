# A structured mesh around a hub: a nacelle, a fan of thin blades and the space an engine core takes out of it
using XCALibre, StaticArrays
import XCALibre.UNV3

# n cells from a to b, each `ratio` times the one before
function stretched(a, b, n, ratio=1.0)
    s = cumsum([0.0; ratio.^(0:n-1)])
    a .+ (b - a).*s./s[end]
end
# the stations of several segments, one after the other
joined(segments...) = reduce((a, b) -> [a; b[2:end]], segments)

"""
    nacelle_mesh(; refine=1, blades=8, stagger=-1.2)

The annulus between a hub (r = 0.3 m) and the far field (r = 3 m), x along the engine: the nacelle at r = 1 m from x = 0 to 1.2 m
and the fan, `blades` helical surfaces of `stagger` rad/m, are baffles; the core, r < 0.6 m from x = 0.5 to 1.2 m, is left out. The
cells the fan sweeps are the group `:fan`. Patches `inlet`, `outlet`, `farfield`, `hub`, `nacelle`, `blades`, `casing` (of the core),
`compressor_face` and `nozzle`.
"""
function nacelle_mesh(; refine=1, blades=8, stagger=-1.2)
    n(k) = k*refine
    x = joined(stretched(-2.0, 0.0, n(12), 0.8), stretched(0.0, 0.15, n(2)), stretched(0.15, 0.35, n(4)), stretched(0.35, 0.5, n(2)),
        stretched(0.5, 1.2, n(7)), stretched(1.2, 4.0, n(14), 1.1))
    r = joined(stretched(0.3, 0.6, n(4)), stretched(0.6, 1.0, n(5)), stretched(1.0, 3.0, n(8), 1.3))
    nx, nr, nθ = length(x) - 1, length(r) - 1, n(4)*blades
    station(values, v) = findmin(y -> abs(y - v), values)[2]
    (le, te), (core, tail) = station.(Ref(x), (0.15, 0.35)), station.(Ref(x), (0.5, 1.2))
    lip, shroud, casing = station(x, 0.0), station(r, 1.0), station(r, 0.6)

    # nodes, turned with the blades from the leading edge on
    node(i, j, k) = ((mod(k - 1, nθ)*(nr + 1) + j - 1)*(nx + 1) + i)
    points = [UNV3.Point((θ = 2π*(k - 1)/nθ + stagger*clamp(x[i] - 0.15, 0.0, 0.2); SVector(x[i], r[j]*cos(θ), r[j]*sin(θ))))
        for k ∈ 1:nθ for j ∈ 1:nr+1 for i ∈ 1:nx+1]
    in_core(i, j) = core <= i < tail && j < casing
    cells = [[node(i, j, k), node(i + 1, j, k), node(i + 1, j + 1, k), node(i, j + 1, k),
        node(i, j, k + 1), node(i + 1, j, k + 1), node(i + 1, j + 1, k + 1), node(i, j + 1, k + 1)]
        for k ∈ 1:nθ for j ∈ 1:nr for i ∈ 1:nx if !in_core(i, j)]

    # faces normal to x, to r and to θ
    across(i, js) = [[node(i, j, k), node(i, j + 1, k), node(i, j + 1, k + 1), node(i, j, k + 1)] for k ∈ 1:nθ for j ∈ js]
    around(j, is) = [[node(i, j, k), node(i + 1, j, k), node(i + 1, j, k + 1), node(i, j, k + 1)] for k ∈ 1:nθ for i ∈ is]
    along(k, is, js) = [[node(i, j, k), node(i + 1, j, k), node(i + 1, j + 1, k), node(i, j + 1, k)] for j ∈ js for i ∈ is]
    patches = (inlet=across(1, 1:nr), outlet=across(nx + 1, 1:nr), farfield=around(nr + 1, 1:nx), hub=around(1, [1:core-1; tail:nx]),
        nacelle=around(shroud, lip:tail-1), blades=reduce(vcat, along(k, le:te-1, 1:shroud-1) for k ∈ 1:n(4):nθ),
        casing=around(casing, core:tail-1), compressor_face=across(core, 1:casing-1), nozzle=across(tail, 1:casing-1))

    faces = UNV3.Face{Int,Vector{Int}}[]
    groups = map(enumerate(pairs(patches))) do (g, (name, quads))
        ids = length(faces) .+ (1:length(quads))
        append!(faces, (UNV3.Face(i, 4, q) for (i, q) ∈ zip(ids, quads)))
        UNV3.BoundaryElement(String(name), g, collect(ids))
    end
    mesh = UNV3.build_mesh(points, faces, [UNV3.Cell_UNV(i, 8, c) for (i, c) ∈ enumerate(cells)], groups, Int, Float64)
    mesh = add_baffle(add_baffle(mesh, :nacelle), :blades)
    add_cellgroup!(mesh, :fan, c -> x[le] < c[1] < x[te] && hypot(c[2], c[3]) < 1.0)
end
