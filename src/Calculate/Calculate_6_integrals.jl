export volume_integral, weighted_volume_integral, volume_average, total_volume, largest

"""
    total_volume(region) → Tf

Sum of all cell volumes of `region` (or of a mesh).  Runs on the mesh backend. On a distributed mesh the
call is collective and every rank returns the volume of the whole domain.
"""
function total_volume(r)
    m    = mesh(r)
    n    = n_owned_cells(m)
    vols = KA.zeros(KA.get_backend(m.cells), value_type(m), n)
    launch!(_cell_volumes!, n, vols, m.cells)
    return global_sum(sum(vols), m)
end

@kernel function _cell_volumes!(vols, cells)
    i = @index(Global)
    @inbounds vols[i] = cells[i].volume
end

_unit_weight(x, y, z) = one(x)

"""
    volume_integral(region, phi::ScalarField) → Tf
    volume_integral(region, phi::VectorField) → Vector{3}

Volume integral of a field of `region` (or of a mesh): `∫ phi dV` (component-wise for vector fields).
Runs on the field's backend (CPU or GPU). On a distributed mesh the call is collective and every
rank returns the integral over the whole domain.
"""
volume_integral(r, phi::AbstractField) = weighted_volume_integral(r, phi, _unit_weight)

"""
    weighted_volume_integral(region, phi::ScalarField, weight_func) → Tf
    weighted_volume_integral(region, phi::VectorField, weight_func) → Vector{3}

`∫ phi(x) * w(x, y, z) dV` over `region` (or a mesh), where `w = weight_func(x, y, z)` is evaluated
at each cell centroid (component-wise for vector fields).  Runs on the field's backend.
On GPU backends `weight_func` is compiled into the kernel, so it must not allocate, and it must
not read non-`const` globals or capture arrays. Capture parameters with `let`
(e.g. `w = let x0 = 0.5; (x, y, z) -> x - x0 end`) or use `const` globals; a named function
needs no `@inline`.
"""
weighted_volume_integral(r, phi::ScalarField, weight_func::Func) where Func<:Function =
    _weighted_sum(mesh(r), phi, weight_func, value_type(phi))
weighted_volume_integral(r, phi::VectorField, weight_func::Func) where Func<:Function =
    Vector(_weighted_sum(mesh(r), phi, weight_func, SVector{3,value_type(phi)}))

function _weighted_sum(mesh, phi, weight_func::Func, T) where Func
    n        = n_owned_cells(mesh)
    products = KA.zeros(KA.get_backend(phi), T, n)
    launch!(_weighted_products!, n, products, phi, mesh.cells, weight_func)
    return _reduce_sum(sum(products), mesh)
end

# MPI reduces arrays of plain numbers, not SVectors
_reduce_sum(x::Number, mesh) = global_sum(x, mesh)
_reduce_sum(x::SVector, mesh) = typeof(x)(global_sum(Vector(x), mesh))

@kernel function _weighted_products!(products, phi, cells, weight_func::Func) where Func
    i = @index(Global)
    @inbounds begin
        (; centre, volume) = cells[i]
        products[i] = phi[i] * weight_func(centre[1], centre[2], centre[3]) * volume
    end
end

"""
    volume_average(region, phi::ScalarField) → Tf
    volume_average(region, phi::VectorField) → Vector{3}

Volume-averaged mean over `region` (or a mesh): `(∫ phi dV) / (∫ dV)`. On a distributed mesh the
call is collective and every rank returns the mean over the whole domain.
"""
volume_average(r, phi::ScalarField) = _volume_average(mesh(r), phi, value_type(phi))
volume_average(r, phi::VectorField) = Vector(_volume_average(mesh(r), phi, SVector{3,value_type(phi)}))

function _volume_average(mesh, phi, T)
    n        = n_owned_cells(mesh)
    products = KA.zeros(KA.get_backend(phi), T, n)
    vols     = KA.zeros(KA.get_backend(phi), eltype(T), n)
    launch!(_volume_products!, n, products, vols, phi, mesh.cells)
    sums = global_sum([sum(products)..., sum(vols)], mesh) # one reduction for both sums
    return T(sums[1:end-1]...)/sums[end]
end
@kernel function _volume_products!(products, vols, phi, cells)
    i = @index(Global)
    @inbounds begin
        (; volume) = cells[i]
        products[i] = phi[i]*volume
        vols[i] = volume
    end
end

"""
    largest(f, region, xs...)

The largest `f(x...)` over the elements of the arrays `xs` on every rank of `region` (or a mesh), at least zero.
"""
function largest(f::F, r, xs...) where F
    values = Broadcast.instantiate(Broadcast.broadcasted(f, xs...)) # lazy, nothing allocated
    global_max(maximum(values; init=zero(eltype(first(xs)))), mesh(r))
end
