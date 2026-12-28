# (CΔ)², refreshed when the geometry changes
function _filter_width2(region, C)
    Δ = ScalarField(mesh(region))
    on_geometry!(region, () -> (delta!(Δ, mesh(region), first(region.numerics.boundaries)); @. Δ.values = (Δ.values*C)^2))
    Δ
end

# Δ = V^(1/3), or (V/h)^(1/2) between the Empty patches (distance h) of a one-cell-thick mesh; any field's conditions
# name the Empty patches
function delta!(Δ, mesh, bcs)
    distance, power = delta_scaling(mesh, bcs)
    V = mesh.cell_volume
    foreach_cell(i -> Δ[i] = (V[i]/distance)^power, Δ)
end

# by the dimension, so a distributed mesh keeps its global reductions
delta_scaling(mesh, bcs) = delta_scaling(Val(_mesh_dim(mesh)), mesh, bcs)
delta_scaling(::Val{2}, mesh, bcs) = (F = value_type(mesh); (one(F), F(0.5))) # XCALibre's 2D "flat" mesh

# every cell of a one-cell-thick mesh touches both Empty planes, so a rank's extent along their normal is the thickness
function delta_scaling(::Val{3}, mesh, bcs)
    F = value_type(mesh)
    i = findfirst(bc -> out_of_plane(bc), bcs)
    isnothing(i) && return one(F), F(1/3)
    faces = patch_faces(bcs[i])
    # a rank may hold none of the patch's faces; the planes are the same on every rank
    n = isempty(faces) ? nothing : only(Array(mesh.face_normal[first(faces):first(faces)]))
    distance = global_max(isnothing(n) ? zero(F) : extent_along(mesh, n), mesh)
    is_report_rank(mesh) && @info "LES Delta: Empty patches (ID $(patch_index(bcs[i]))), treated as 2D at distance $distance"
    distance, F(0.5)
end
