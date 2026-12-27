export NormalGradient

# NEW SECTION: normal gradient

"""
    NormalGradient(φf::FaceView)

`(φ_N - φ_P) gDiff`, `|S_f|` times the normal derivative of `φ` at each face along the cell centres: faces between two
cells (the pairs of connections too) from their cells, boundary faces from the face values of `φf` (filled by
`interpolate!(φf)`). Lazy.
"""
struct NormalGradient{F,FF,C,FS,CS,G,B} <: AbstractScalarField
    field::F
    face_values::FF
    connections::C
    faces::FS
    cells::CS
    gDiff::G
    boundary_cellsID::B
end
NormalGradient(v::FaceView) = (m = v.mesh;
    NormalGradient(v.field, v.result, m.connections, m.faces, m.cells, m.face_gDiff, m.boundary_cellsID))
Adapt.@adapt_structure NormalGradient
Base.@propagate_inbounds function Base.getindex(g::NormalGradient, f::Integer)
    (; field, connections, faces, cells) = g
    if is_paired(connections.pair, f)
        s = pair_side(connections, faces, cells, g.boundary_cellsID, f)
        return (field[other_cell(s)] - field[own_cell(s)])*conductance(s.face, g.gDiff)
    end
    P, N = faces.ownerCells[f]
    ((f <= length(g.boundary_cellsID) ? g.face_values[f] : field[N]) - field[P])*g.gDiff[f]
end
Base.length(g::NormalGradient) = length(g.gDiff)

# NEW SECTION: the condition of a boundary face

# g(bc, i) for the condition in `bcs` whose patch holds boundary face f, i the face's index in the patch
@inline with_condition(g, ::Tuple{}, f) = nothing
@inline function with_condition(g, bcs::Tuple, f)
    (; start, stop) = patch_faces(first(bcs))
    start <= f <= stop ? g(first(bcs), f - start + 1) : with_condition(g, Base.tail(bcs), f)
end

# fixes_value of the condition in `bcs` on face f; true where there is none
@inline _fixes_value(bcs, f) = something(with_condition((bc, _) -> fixes_value(bc), bcs, f), true)
