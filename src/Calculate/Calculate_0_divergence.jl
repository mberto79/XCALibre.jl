export div!

"""
    div!(divF, F, mesh)

`divF = Σ_f s F_f / V` in the cells, the divergence of what crosses each face: `F` a number, or a vector (a force), on every face, out of the cell that owns it.
There is no halo exchange.
"""
function div!(divF, F, mesh)
    around, V = faces_around(mesh), mesh.cells.volume
    foreach_cell(divF) do i
        outflow = @inbounds zero(divF[i])
        @inbounds for (f, s) ∈ around[i]
            outflow += s*F[f]
        end
        @inbounds divF[i] = outflow*inv(V[i])
    end
    made!(divF; ghosts=false)
end
