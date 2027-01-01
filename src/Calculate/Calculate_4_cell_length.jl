export cell_length!

# NEW SECTION: the length of a cell

# Δ = V^(1/3), or (V/h)^(1/2) between the Empty patches (distance h) of a one-cell-thick mesh: the filter width of an LES model and the length of
# the Courant number; the conditions `bcs` of any field name the Empty patches
function cell_length!(Δ, mesh, bcs)
    (; volume) = mesh.cells
    distance, power = length_scaling(mesh, bcs)
    @. Δ = (volume/distance)^power
end

# by the dimension, so a distributed mesh keeps its global reductions
length_scaling(mesh, bcs) = length_scaling(Val(_mesh_dim(mesh)), mesh, bcs)
length_scaling(::Val{2}, mesh, bcs) = (F = value_type(mesh); (one(F), F(0.5))) # XCALibre's 2D "flat" mesh

# every cell of a one-cell-thick mesh touches both Empty planes, so a rank's extent along their normal is the thickness
function length_scaling(::Val{3}, mesh, bcs)
    F = value_type(mesh)
    i = findfirst(bc -> out_of_plane(bc), bcs)
    isnothing(i) && return one(F), F(1/3)
    faces = patch_faces(bcs[i])
    # a rank may hold none of the patch's faces; the planes are the same on every rank
    n = isempty(faces) ? nothing : only(Array(mesh.face_normal[first(faces):first(faces)]))
    distance = global_max(isnothing(n) ? zero(F) : extent_along(mesh, n), mesh)
    is_report_rank(mesh) && @info "Length of the cells: Empty patches (ID $(patch_index(bcs[i]))), treated as 2D at distance $distance"
    distance, F(0.5)
end
