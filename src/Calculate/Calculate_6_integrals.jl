export volume_integral, weighted_volume_integral, volume_average, total_volume

"""
    total_volume(mesh, config) → Tf

Sum of all cell volumes in the mesh domain.  Runs on the mesh backend. On a distributed mesh the
call is collective and every rank returns the volume of the whole domain.
"""
function total_volume(mesh, config)
    (; hardware) = config
    (; backend, workgroup) = hardware
    F       = _get_float(mesh)
    cells   = mesh.cells
    n       = n_owned_cells(mesh)
    vols    = KA.zeros(backend, F, n)
    kernel! = _sized(_cell_volumes!, backend, workgroup, n)
    kernel!(vols, cells)
    KA.synchronize(backend)
    return global_sum(sum(vols), mesh)
end

@kernel function _cell_volumes!(vols, cells)
    i = @index(Global)
    @inbounds vols[i] = cells[i].volume
end

_unit_weight(x, y, z) = one(x)

"""
    volume_integral(phi::ScalarField, config) → Tf
    volume_integral(phi::VectorField, config) → Vector{3}

Volume integral of a field: `∫ phi dV` (component-wise for vector fields).
Runs on the field's backend (CPU or GPU). On a distributed mesh the call is collective and every
rank returns the integral over the whole domain.
"""
volume_integral(phi, config) = weighted_volume_integral(phi, _unit_weight, config)

"""
    weighted_volume_integral(phi::ScalarField, weight_func, config) → Tf
    weighted_volume_integral(phi::VectorField, weight_func, config) → Vector{3}

`∫ phi(x) * w(x, y, z) dV` where `w = weight_func(x, y, z)` is evaluated at each
cell centroid (component-wise for vector fields).  Runs on the field's backend.
On GPU backends `weight_func` is compiled into the kernel, so it must not allocate, and it must
not read non-`const` globals or capture arrays. Capture parameters with `let`
(e.g. `w = let x0 = 0.5; (x, y, z) -> x - x0 end`) or use `const` globals; a named function
needs no `@inline`.
"""
function weighted_volume_integral(phi::ScalarField, weight_func::Func, config) where Func<:Function
    _weighted_sum(phi, weight_func, eltype(phi), config)
end

function weighted_volume_integral(phi::VectorField, weight_func::Func, config) where Func<:Function
    Vector(_weighted_sum(phi, weight_func, SVector{3,eltype(phi.x)}, config))
end

function _weighted_sum(phi, weight_func::Func, T, config) where Func
    (; hardware) = config
    (; backend, workgroup) = hardware
    mesh     = phi.mesh
    n        = n_owned_cells(mesh)
    products = KA.zeros(backend, T, n)
    kernel!  = _sized(_weighted_products!, backend, workgroup, n)
    kernel!(products, phi, mesh.cells, weight_func)
    KA.synchronize(backend)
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
    volume_average(phi::ScalarField, config) → Tf
    volume_average(phi::VectorField, config) → Vector{3}

Volume-averaged mean: `(∫ phi dV) / (∫ dV)`. On a distributed mesh the call is collective and
every rank returns the mean over the whole domain.
"""
volume_average(phi::ScalarField, config) = _volume_average(phi, eltype(phi), config)
volume_average(phi::VectorField, config) = Vector(_volume_average(phi, SVector{3,eltype(phi.x)}, config))

function _volume_average(phi, T, config)
    (; backend, workgroup) = config.hardware
    mesh     = phi.mesh
    n        = n_owned_cells(mesh)
    products = KA.zeros(backend, T, n)
    vols     = KA.zeros(backend, eltype(T), n)
    kernel!  = _sized(_volume_products!, backend, workgroup, n)
    kernel!(products, vols, phi, mesh.cells)
    KA.synchronize(backend)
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
