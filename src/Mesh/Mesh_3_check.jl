export check_mesh

"""
    report = check_mesh(mesh; io=stdout, verbose=true)

Check the geometry of `mesh` and print a summary: counts, bounding box, patches and quality.
Returns the figures as a `NamedTuple` with fields `dim`, `cells`, `faces`, `nodes`,
`bounding_box`, `patches` (name => face count), `min_volume`, `max_volume`,
`max_nonorthogonality`, `mean_nonorthogonality` (degrees, area-weighted over internal faces),
`max_skewness` and `max_aspect_ratio`. Set `verbose=false` to print nothing.

Definitions, for an internal face with unit normal `n`, centre `f` and owner centres `c₁`, `c₂`:

- non-orthogonality: the angle between `n` and `d = c₂ - c₁`;
- skewness: `|f - x|/|d|`, where `x` is the point where the line `c₁ + t d` crosses the face plane;
- aspect ratio: with `s = Σ_f |S_f|` summed component by component over
  the faces of a cell, `max(s)/min(s)` over the solved directions; in 3D at least `Σs / (6 V^(2/3))`.
  It is 1 for a cube or a square and 38 for a 38 × 1 × 1 box.

A cell with a non-positive volume is an error. Non-orthogonality above 70° and a bounding box
larger than 100 m give warnings with a hint. The mesh is checked on the host. On a distributed mesh
the figures are reduced over ranks (owned cells), `nodes` is `missing`, and rank 0 prints.
"""
function check_mesh(mesh::AbstractMesh; io::IO=stdout, verbose::Bool=true)
    report, prints = _checked_report(mesh)
    _check_mesh_warnings(report)
    verbose && prints && _print_mesh_report(io, report)
    return report
end

# the figures and whether this process prints them; Distribute reduces them over ranks
_checked_report(mesh) = (m = _host_mesh(mesh); (_mesh_report(m, _mesh_quality(m)), true))

_host_mesh(mesh) = mesh.cell_volume isa Array ? mesh : adapt(CPU(), mesh)

# sums and extremes over the local mesh; a distributed method reduces these over ranks
function _mesh_quality(mesh; ncells=length(mesh.cell_volume), owned=c -> true)
    (; face_ownerCells, face_normal, face_centre, face_area, cell_centre, cell_volume) = mesh
    nbfaces = total_boundary_faces(mesh)
    dim = _mesh_dim(mesh)
    surface = zeros(SVector{3,Float64}, length(cell_volume))
    max_angle, sum_angle, sum_area, max_skew = 0.0, 0.0, 0.0, 0.0
    for fID ∈ eachindex(face_area)
        c1, c2 = face_ownerCells[fID]
        a = Float64(face_area[fID])
        Sf = abs.(SVector{3,Float64}(face_normal[fID]))*a
        surface[c1] += Sf
        fID <= nbfaces && continue
        surface[c2] += Sf
        # a face to a ghost cell is seen by both ranks: half weight on each
        w = (owned(c1) + owned(c2))/2
        w == 0 && continue
        n = face_normal[fID]
        d = cell_centre[c2] - cell_centre[c1]
        dn = abs(d ⋅ n)/norm(d)
        angle = acosd(clamp(Float64(dn), 0.0, 1.0))
        max_angle = max(max_angle, angle)
        sum_angle += w*a*angle
        sum_area += w*a
        t = ((face_centre[fID] - cell_centre[c1]) ⋅ n)/(d ⋅ n)
        x = cell_centre[c1] + t*d
        max_skew = max(max_skew, Float64(norm(face_centre[fID] - x)/norm(d)))
    end
    min_vol, max_vol, max_ar = Inf, -Inf, 0.0
    for c ∈ 1:ncells
        V = Float64(cell_volume[c])
        min_vol, max_vol = min(min_vol, V), max(max_vol, V)
        V > 0 || continue
        s = surface[c]
        ar = dim == 3 ? max(maximum(s)/max(minimum(s), floatmin()), sum(s)/(6V^(2/3))) :
            (extents = sort(s); extents[3]/max(extents[2], floatmin())) # none along the normal of a 2D mesh
        max_ar = max(max_ar, ar)
    end
    (; min_vol, max_vol, max_angle, sum_angle, sum_area, max_skew, max_ar)
end

function _mesh_report(mesh, q; cells=length(mesh.cell_volume), faces=length(mesh.face_area),
        nodes=length(mesh.node_coords), bbox=bounding_box(mesh),
        patches=[b.name => length(b.IDs_range) for b ∈ get_boundaries(mesh.boundaries)])
    (; dim=_mesh_dim(mesh), cells, faces, nodes, bounding_box=bbox, patches,
        min_volume=q.min_vol, max_volume=q.max_vol, max_nonorthogonality=q.max_angle,
        mean_nonorthogonality=q.sum_area > 0 ? q.sum_angle/q.sum_area : 0.0,
        max_skewness=q.max_skew, max_aspect_ratio=q.max_ar)
end

function _check_mesh_warnings(r)
    r.min_volume > 0 || throw(ArgumentError("check_mesh: smallest cell volume is $(r.min_volume); " *
        "a mesh with zero or negative volumes cannot be solved. Check the mesh in its generator."))
    r.max_nonorthogonality > 70 && @warn "check_mesh: non-orthogonality up to " *
        "$(round(r.max_nonorthogonality, digits=1))°. Use a corrected Laplacian and " *
        "non-orthogonal correctors (e.g. `SIMPLE(ncorrectors=2)`)."
    pmin, pmax = r.bounding_box
    maximum(pmax - pmin) > 100 && @warn "check_mesh: the mesh is $(round(maximum(pmax - pmin), sigdigits=3)) m " *
        "across. If the model is smaller, the mesh units may be wrong: pass `scale` to the mesh reader " *
        "(e.g. `scale=0.001` for millimetres)."
    nothing
end

_fmt(x) = string(round(x, sigdigits=3))

function _print_mesh_report(io, r)
    pmin, pmax = r.bounding_box
    nodes = ismissing(r.nodes) ? "" : ", $(r.nodes) nodes"
    println(io, "$(r.dim)D mesh: $(r.cells) cells, $(r.faces) faces$nodes")
    println(io, "bounding box  ", join(("$c [$(_fmt(pmin[i])), $(_fmt(pmax[i]))]"
        for (i, c) ∈ enumerate(("x", "y", "z"))), "  "), "  (m)")
    println(io, "patches       ", join(("$n $c" for (n, c) ∈ r.patches), " · "), " faces")
    println(io, "quality       volume min $(_fmt(r.min_volume)) max $(_fmt(r.max_volume)) · ",
        "non-orthogonality max $(round(Int, r.max_nonorthogonality))° mean $(round(Int, r.mean_nonorthogonality))°")
    println(io, "              skewness max $(_fmt(r.max_skewness)) · aspect ratio max $(_fmt(r.max_aspect_ratio))")
    nothing
end
