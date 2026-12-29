export green_gauss!

"""
    green_gauss!(∇φ::Grad, φf)

`∇φ = Σ_f φ_f S_f / V` from the face values `φf` of a scalar or a vector, limited by its limiter; a tuple of gradients takes one of face values.
"""
green_gauss!(∇φ::Grad, φf) = green_gauss!((∇φ,), (φf,))
green_gauss!(∇s::Tuple, φf::Tuple) = green_gauss!(map(destination, ∇s), φf, first(∇s).mesh)
function green_gauss!(∇φs::Tuple, φf::Tuple, mesh)
    around, V, A, n = faces_around(mesh), mesh.cells.volume, mesh.faces.area, mesh.faces.normal
    foreach_cell(_first(first(∇φs))) do i
        @inbounds begin
            sums = _each(zero, _value(∇φs, i))
            for (f, s) ∈ around[i]
                sums = _each(+, sums, _along(φf, f, (s*A[f])*n[f]))
            end
            v = inv(V[i])
            _store!(∇φs, i, _each(sum -> sum*v, sums))
        end
    end
end
@inline _along(φf::Tuple{}, f, S) = ()
@inline _along(φf::Tuple, f, S) = (@inbounds(along(first(φf)[f], S)), _along(Base.tail(φf), f, S)...)
