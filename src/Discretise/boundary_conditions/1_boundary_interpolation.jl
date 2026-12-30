export correct_boundaries!, cell_values!

# face values of every patch and pair
function correct_boundaries!(mesh, phif, phi, BCs, time; carried=false)
    read_ghosts!(mesh, phi)
    launch!(_correct_boundaries!, length(mesh.boundary_cellsID), shared(BCs), phif, phi, NeighbourCells(mesh; carried), time)
    patch_face_values!(mesh, phif, phi, dependent(BCs), time; carried)
end

"""
    cell_values!(φf::FaceView)
    cell_values!(mesh, φ, bcs, time)

Sets `φ` in the cells of the conditions that fix it there (`cell_value`), averaged over their faces, then its ghost cells.
A model calls it for a field it computes, such as an eddy viscosity, before the face values.
"""
cell_values!(mesh, φ, bcs, time) = cell_average!(φ.values, ValueHook(), bcs, mesh, time) && exchange!(mesh, φ)

@kernel function _correct_boundaries!(BCs, phif, phi, around, time)
    fID = @index(Global)
    @inbounds if is_paired(around.connections.pair, fID)
        pair_value!(phif, phi, pair_side(around.connections, around.faces, around.cells, around.boundary_cells, fID))
    else
        adjust_boundaries!(BCs, phif, phi, around, time, fID)
    end
end

@inline adjust_boundaries!(::Tuple{}, args...) = nothing
@inline function adjust_boundaries!(BCs::Tuple, phif, phi, around, time, fID)
    BC = first(BCs)
    (; start, stop) = patch_faces(BC)
    start <= fID <= stop && return boundary_interpolation!(BC, phif, phi, around, time, fID)
    adjust_boundaries!(Base.tail(BCs), phif, phi, around, time, fID)
end

# face values of the patches of `BCs` alone, each in a launch of its own
patch_face_values!(mesh, phif, phi, ::Tuple{}, time; carried=false) = nothing
function patch_face_values!(mesh, phif, phi, BCs::Tuple, time; carried=false)
    BC = first(BCs)
    r = patch_faces(BC)
    read_ghosts!(mesh, phi)
    isempty(r) || launch!(_patch_face_values!, length(r), BC, phif, phi, NeighbourCells(mesh; carried), time, first(r))
    patch_face_values!(mesh, phif, phi, Base.tail(BCs), time; carried)
end

@kernel function _patch_face_values!(BC, phif, phi, around, time, start)
    i = @index(Global)
    @inbounds boundary_interpolation!(BC, phif, phi, around, time, i + start - 1)
end

# NEW SECTION: the value of a cell beside the centre of its boundary face

# the cells around each cell, those across a connection too, and the faces between them, for a fit in the cell of a boundary face; `carried`: none, the values are
# those the flow carries
struct NeighbourCells{F,C,R,I,S,P}
    faces::F
    cells::C
    sides::R
    neighbours::I
    between::I
    signs::S
    boundary_cells::I
    connections::P
    carried::Bool
end
Adapt.@adapt_structure NeighbourCells
NeighbourCells(mesh; carried=false) = NeighbourCells(mesh.faces, mesh.cells, mesh.cell_sides, mesh.cell_neighbours, mesh.cell_faces, mesh.cell_nsign,
    mesh.boundary_cellsID, mesh.connections, carried)

# ∇φ⋅c, c the offset of the boundary face: ∇φ of the plane that fits the steps `to(face)` to the cells around and the one `J` that the condition
# gives over δn + (1-α)c, so exact for a linear field and made of the present values alone. No larger than the largest step to a cell around
@inline function offset_step(to::S, J, α, face, around) where S
    (; faces, cells, sides, neighbours, between, signs, boundary_cells, connections) = around
    P, c = face.cell, face.offset
    h = face.delta*face.normal + (one(α) - α)*c
    M, r, largest = lsq_square(h), lsq_term(J, h), J ⋅ J
    @inbounds begin
        xP, interior = cells.centre[P], cells.faces_range[P]
        for k ∈ interior
            N = neighbours[k]
            d, Δ = cells.centre[N] - xP, to((; id=between[k], P, N, side=signs[k]))
            M, r, largest = M + lsq_square(d), r + lsq_term(Δ, d), max(largest, Δ ⋅ Δ)
        end
        for k ∈ last(interior)+1:last(sides[P])
            is_paired(connections.pair, between[k]) || continue
            pair = seen_from_here(pair_side(connections, faces, cells, boundary_cells, between[k]))
            d, Δ = pair.dPN, to(pair)
            M, r, largest = M + lsq_square(d), r + lsq_term(Δ, d), max(largest, Δ ⋅ Δ)
        end
    end
    s = reconstruct(lsq_solve(lsq_inverse(M), r), c)
    s ⋅ s > largest ? s*sqrt(largest/(s ⋅ s)) : s
end
