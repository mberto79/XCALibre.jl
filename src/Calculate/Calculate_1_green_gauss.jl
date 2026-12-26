export green_gauss!

"""
    green_gauss!(∇φ::Grad, φf)

`∇φ = Σ_f φ_f S_f / V` from the face values `φf` of a scalar or a vector.
"""
function green_gauss!(grad::Grad, φf)
    (; mesh, result) = grad
    (; face_area, face_normal) = mesh
    V = mesh.cell_volume
    surface_sum!((f, s, i, j) -> along(φf[f], (s*face_area[f]/V[i])*face_normal[f]), result, mesh)
end
