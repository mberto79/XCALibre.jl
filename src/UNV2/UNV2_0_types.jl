struct Point{TF<:AbstractFloat}
    xyz::SVector{3, TF}
end

mutable struct Element{TI<:Integer} # <: AbstractArray{Int, 1}
    index::TI
    vertexCount::TI
    vertices::Vector{TI}
end

mutable struct BoundaryLoader{TI<:Integer}
    name::String
    groupNumber::TI
    elements::Vector{TI}
end
BoundaryLoader(z::TI) where TI<:Integer = BoundaryLoader("default", zero(TI), TI[])

struct Node{TI, TF}
    coords::SVector{3, TF}
    neighbourCells::Vector{TI}
end

struct Boundary{I}
    name::Symbol
    # nodesID::Vector{I}
    nodesID::Vector{Vector{I}}
    facesID::Vector{I}
    cellsID::Vector{I}
    # normal::SVector{3, F}
end

struct Cell{I,F}
    nodesID::Vector{I}
    facesID::Vector{I}
    neighbours::Vector{I}
    nsign::Vector{I}
    centre::SVector{3, F}
    volume::F
end
Cell(I,F) = begin
    zf = zero(F)
    vec3F = SVector{3,F}(zf,zf,zf)
    Cell(I[], I[], I[], I[], vec3F, zf)
end

struct Face2D{I,F}
    nodesID::SVector{2,I}
    ownerCells::SVector{2,I}
    centre::SVector{3, F}
    normal::SVector{3, F}
    e::SVector{3, F}
    area::F
    delta::F
    weight::F
end
Face2D(I,F) = begin
    zi = zero(I); zf = zero(F)
    vec_2I = SVector{2,I}(zi,zi)
    vec_3F = SVector{3,F}(zf,zf,zf)
    Face2D(vec_2I, vec_2I, vec_3F, vec_3F, vec_3F, zf, zf, zf)
end

struct Mesh2{I,F}
    cells::Vector{Cell{I,F}}
    faces::Vector{Face2D{I,F}}
    boundaries::Vector{Boundary{I}}
    nodes::Vector{Node{I,F}}
end
