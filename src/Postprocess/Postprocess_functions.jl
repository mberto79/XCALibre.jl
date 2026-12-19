export boundary_average
export stress_tensor, wall_shear_stress

# Kinematic force per area on face fID, -ν_eff (∇U_b + ∇U_bᵀ - ⅔ tr(∇U_b) I)⋅n: the momentum boundary
# stress (Laplacian plus the boundary `explicit_flux` of `TransposeStress`), ∇U_b being the cell gradient Mc with
# the normal gradient of the velocity condition (`boundary_gradient` at `time`) as normal component
@inline function _wall_traction(BC, Uc, Mc, nueff, faces, fID, time)
    normal = faces.normal[fID]
    Mb = boundary_gradient(BC, Uc, Mc, faces, fID, time)
    TF = typeof(nueff)
    return -nueff*((Mb + Mb' - (TF(2)/3)*tr(Mb)*I)*normal)
end

# Host-side lookup of the velocity condition of a boundary ID (BCs is a heterogeneous tuple);
# periodic and empty patches have no wall, so no wall shear
_patch_bc(BCs, ID) = begin
    for bc ∈ BCs
        patch_index(bc) == ID && return bc
    end
    error("No boundary condition found for boundary index $ID")
end
_shear_patch_bc(BCs, ID, patch) = _check_shear_patch(_patch_bc(BCs, ID), patch)
_check_shear_patch(BC, patch) = BC
_check_shear_patch(BC::Union{Periodic,PeriodicParent,Empty}, patch) = throw(ArgumentError(
    "patch $patch has a $(nameof(typeof(BC))) velocity condition, which carries no wall shear"))

"""
    boundary_average(patch::Symbol, field, fieldBCs, config; time=0)

Area-weighted mean of a `ScalarField` or `VectorField` over a boundary patch,
`Σ_f φ_f |S_f| / Σ_f |S_f|`, with `φ_f` the boundary face values given by `fieldBCs`.
Returns a scalar, or an `SVector` of 3 components for a vector field.

# Input arguments

- `patch::Symbol` name of the boundary of interest
- `field` the cell field to average
- `fieldBCs` boundary conditions of `field` (e.g. `config.boundaries.U`)
- `config` `Configuration` object

# Optional arguments

- `time` the time at which the boundary conditions are evaluated (default `0`)

On a distributed mesh the call is collective and every rank returns the mean over the whole patch.
"""
function boundary_average end

"""
    wall_shear_stress(sim, patch)

The kinematic viscous traction `-ν_eff (∇U_b + ∇U_bᵀ - ⅔ tr(∇U_b) I)⋅n` on each face of `patch` now: the face
values of the viscous force of [`forces`](@ref) per unit area and density (zero on `Slip` and `Symmetry`
patches), a [`PatchField`](@ref) whose `values` are on the device of the simulation. Collective on a
distributed mesh.
"""
function wall_shear_stress(sim, patch::Symbol)
    region = _region(sim)
    s = _force_inputs(region, nothing)
    _traction(s, region, patch, _shear_patch_bc(s.bcs, boundary_index(s.boundary_info, patch), patch))
end

# the viscous traction on the faces of `patch` under its velocity condition `bc`, from the inputs of a force
function _traction(s, region, patch, bc)
    grad!(s.gradU)
    (; U, nu, nut) = s
    gradU = s.gradU.result
    t = value_type(mesh(region))(region.clock.time)
    PatchField(region, patch, (fID, d) -> (c = d.owner[fID];
        _viscous_traction(bc, U[c], gradU[c], nu[c] + nut[fID], d.faces, fID, t)))
end
"""
    stress_tensor(U::VectorField, ν, νt, config; time=0)

Function to calculate the stress tensor.

# Input arguments

- `U::VectorField` velocity field
- `ν` laminar viscosity of the fluid
- `νt` eddy viscosity from turbulence models. Pass ConstantScalar(0) for laminar flows
- `config` need to pass `Configuration` object as this contains the boundary conditions

# Optional arguments

- `time` the time at which the velocity boundary conditions are evaluated (default `0`), as in
  [`viscous_force`](@ref)
"""
function stress_tensor end
