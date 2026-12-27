export green_gauss!

"""
    green_gauss!(∇φ::Grad, φf)

`∇φ = Σ_f φ_f S_f / V` from the face values `φf` of a scalar or a vector; a tuple of gradients takes one of face values.
"""
green_gauss!(∇φ::Grad, φf) = green_gauss!((∇φ,), (φf,))
function green_gauss!(∇s::Tuple, φf::Tuple)
    (; mesh) = first(∇s)
    (; face_area, face_normal) = mesh
    V = mesh.cell_volume
    surface_sum!(map(∇ -> ∇.result, ∇s), mesh) do f, s, i, j
        S = (s*face_area[f]*inv(V[i]))*face_normal[f]
        map(φf -> along(φf[f], S), φf)
    end
end
