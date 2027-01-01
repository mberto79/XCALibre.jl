export Around, fold_neighbours

# NEW SECTION: a function of one cell and those around it

# the cells around each cell of a mesh of `D` dimensions, those across a connection too
struct Around{D,F,C,R,I,P}
    faces::F
    cells::C
    sides::R
    neighbours::I
    between::I
    boundary_cells::I
    connections::P
    Around{D}(faces::F, cells::C, sides::R, neighbours::I, between::I, boundary_cells::I, connections::P) where {D,F,C,R,I,P} =
        new{D,F,C,R,I,P}(faces, cells, sides, neighbours, between, boundary_cells, connections)
end
Adapt.adapt_structure(to, a::Around{D}) where D = Around{D}(ntuple(k -> adapt(to, getfield(a, k)), Val(7))...)
@inline dimensions(::Around{D}) where D = Val(D)
Around(mesh) = Around{_mesh_dim(mesh)}(mesh.faces, mesh.cells, mesh.cell_sides, mesh.cell_neighbours, mesh.cell_faces, mesh.boundary_cellsID,
    isempty(mesh.connections) ? nothing : mesh.connections)

"""
    fold_neighbours(op, x, i, around)

`x = op(x, d, j)` over the cells `j` around cell `i`, with `d` from the centre of `i` to that of their face.
"""
@inline function fold_neighbours(op::O, x, i, around) where O
    (; faces, cells, neighbours, between) = around
    @inbounds for k ∈ cells.faces_range[i]
        x = @inline op(x, faces.centre[between[k]] - cells.centre[i], neighbours[k])
    end
    _fold_pairs(op, x, i, around, around.connections)
end
@inline _fold_pairs(op::O, x, i, around, ::Nothing) where O = x
@inline function _fold_pairs(op::O, x, i, around, connections) where O
    (; faces, cells, sides, between, boundary_cells) = around
    @inbounds for k ∈ Base.last(cells.faces_range[i])+1:Base.last(sides[i])
        f = between[k]
        is_paired(connections.pair, f) && (x = @inline op(x, faces.centre[f] - cells.centre[i], other_cell(pair_side(connections, faces, cells, boundary_cells, f))))
    end
    x
end
