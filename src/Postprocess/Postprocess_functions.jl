export wall_shear_stress

"""
    wall_shear_stress(sim, patch)

The kinematic viscous traction `-ν_eff (∇U_b + ∇U_bᵀ - ⅔ tr(∇U_b) I)⋅n` on each face of `patch` now: the face
values of the viscous force of [`forces`](@ref) per unit area and density (zero on `Slip` and `Symmetry`
patches), a [`PatchField`](@ref) whose `values` are on the device of the simulation. Collective on a
distributed mesh.
"""
function wall_shear_stress(sim, name)
    region, patch = of_region(has_patch, sim, name)
    k = boundary_index(mesh(region).boundaries, patch)
    bc = only(bc for bc ∈ region_boundaries(region).U if patch_index(bc) == k)
    connects(bc) || out_of_plane(bc) ? throw(ArgumentError(
        "patch $patch has a $(nameof(typeof(bc))) velocity condition, which carries no wall shear")) : nothing
    PatchField(region, patch, wall_shear(bound_to(region, WallShear())))
end
struct WallShear end
@maths wall_shear((; U, nu, nut)::WallShear) = -traction(ViscousStress(nu + nut, U))
