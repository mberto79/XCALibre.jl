export boundary_average
export pressure_force, viscous_force
export stress_tensor, wall_shear_stress

"""
    pressure_force(patch::Symbol, model, config)

Calculate the pressure force vector `[Fx, Fy, Fz]` acting on a given patch/boundary.

# Input arguments

- `patch::Symbol` name of the boundary of interest (as a `Symbol`)
- `model` `Physics` object defining the simulation
- `config` `Configuration` object (provides the hardware backend)

On a distributed mesh the call is collective: every rank must make it, and all ranks return the
force on the whole patch.
"""
function pressure_force(patch::Symbol, model, config)
    Fp = forces(Region(:main, model.domain, Clock(value_type(model.domain)), ModelPhysics.physics_fields(model), config, model), patch).pressure
    @info "Pressure force on $patch: ($(Fp[1]), $(Fp[2]), $(Fp[3]))"
    return Vector(Fp)
end

"""
    viscous_force(patch::Symbol, model, config; time=0)

Calculate the viscous force vector `[Fx, Fy, Fz]` acting on a given patch/boundary.

# Input arguments

- `patch::Symbol` name of the boundary of interest (as a `Symbol`)
- `model` `Physics` object defining the simulation
- `config` `Configuration` object (provides boundary conditions and hardware backend)

# Optional arguments

- `time` the time at which the velocity condition of the patch is evaluated (default `0`). It
  matters only for a `DirichletFunction` whose function depends on time: pass the solution time
  (the iteration number for steady runs), as the solvers do when they evaluate the condition.

The force of each face is the viscous stress the momentum equation applies there,
`-ρ ν_eff (∇U_b + ∇U_bᵀ - ⅔ tr(∇U_b) I)⋅n A`. `ν_eff = ν + ν_t` uses the wall-function value of
`ν_t` on the face, and `∇U_b` is the owner-cell gradient (the gradient scheme of `U` in
`config.schemes`, `Gauss` if none) with its normal component replaced by the normal gradient of
the velocity condition, `(U_b - U_c)/δ`. This includes the transposed (explicit) stress term of the
momentum equation, so the result is the force the solver applies. `U_b` is the face value of the
velocity boundary condition: the fixed vector of `Wall` and `Dirichlet`, the function of
`DirichletFunction` evaluated at the face centre and `time`, or the rotation velocity of
`RotatingWall`. `NeumannFunction` uses its prescribed normal gradient at the face centre and
`time`; zero-gradient conditions have a zero normal gradient, so only the tangential derivatives
of the cell gradient act there. Patches with a `Slip` or `Symmetry` velocity boundary
condition exert no shear, so their viscous force is zero.

On a distributed mesh the call is collective: every rank must make it, and all ranks return the
force on the whole patch.
"""
function viscous_force(patch::Symbol, model, config; time=0)
    _shear_patch_bc(config.boundaries.U, boundary_index(model.boundary_info, patch), patch)
    Fv = forces(Region(:main, model.domain, Clock(value_type(model.domain); time), ModelPhysics.physics_fields(model), config, model), patch).viscous
    @info "Viscous force on $patch: ($(Fv[1]), $(Fv[2]), $(Fv[3]))"
    return Vector(Fv)
end

# Kinematic force per area on face fID, -ν_eff (∇U_b + ∇U_bᵀ - ⅔ tr(∇U_b) I)⋅n: the momentum boundary
# stress (Laplacian plus the boundary `explicit_flux` of `TransposeStress`), ∇U_b being the cell gradient Mc with
# the normal gradient of the velocity condition (`boundary_gradient` at `time`) as normal component
@inline function _wall_traction(BC, Uc, Mc, nueff, faces, fID, time)
    normal = faces.normal[fID]
    Mb = boundary_gradient(BC, Uc, Mc, faces, fID, time)
    TF = typeof(nueff)
    return -nueff*((Mb + Mb' - (TF(2)/3)*tr(Mb)*I)*normal)
end

# Cell gradient of U as the solvers compute it (gradient scheme and limiter of U in
# `config.schemes`, Gauss without a limiter if the configuration has no U schemes); returns
# the gradient tensor field
function _velocity_gradient(U, time, config)
    schemes = config.schemes
    hasU = schemes isa NamedTuple && haskey(schemes, :U)
    mesh = U.mesh
    clock = Clock(value_type(mesh); time)
    gradU = hasU ? Grad(U, schemes.U; mesh, bcs=config.boundaries.U, clock) :
        Grad(U; mesh, bcs=config.boundaries.U, clock)
    grad!(gradU)
    return gradU.result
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
function boundary_average(patch::Symbol, field, fieldBCs, config; time=0)
    mesh = field.mesh
    faceField = field isa VectorField ? FaceVectorField(mesh) : FaceScalarField(mesh)
    region = Region(:main, mesh, Clock(value_type(mesh); time), (;), config, nothing)
    _surface_average((; φ=field, φf=faceField, bcs=fieldBCs), region, patch, Area())
end

"""
    wall_shear_stress(patch::Symbol, model, config; time=0)

Function to calculate the wall shear stress acting on a given patch/boundary. Returns the
kinematic viscous stress acting on each face of the patch, `-ν_eff (∇U_b + ∇U_bᵀ - ⅔ tr(∇U_b) I)⋅n`
(the face values of [`viscous_force`](@ref) per unit area and density; zero on `Slip` and
`Symmetry` patches), as a `FaceVectorField` of the patch length, and the face centres as a
vector.

# Input arguments

- `patch::Symbol` name of the boundary of interest (as a `Symbol`)
- `model` instance of `Physics` object needs to be passed 
- `config` need to pass `Configuration` object as this contains the boundary conditions

# Optional arguments

- `time` the time at which the velocity condition of the patch is evaluated (default `0`), as
  in [`viscous_force`](@ref), which uses the same face values.
"""
wall_shear_stress(patch::Symbol, model, config; time=0) = begin
    mesh = model.domain
    TF = value_type(mesh)
    nut = hasproperty(model.turbulence, :nutf) ? model.turbulence.nutf : ConstantScalar(zero(TF)) # wall-face νtf
    (; nu) = model.fluid
    (; U) = model.momentum
    (; backend) = config.hardware
    (; boundary_cellsID, faces) = mesh
    ID = boundary_index(model.boundary_info, patch)
    IDs_range = get_boundaries(mesh.boundaries)[ID].IDs_range
    @info "calculating wall shear stress on patch: $patch at index $ID"
    bcs = bind_data((; config.boundaries.U), ModelPhysics.physics_fields(model), mesh).U
    BC = _shear_patch_bc(specialise(bcs, U, mesh, :U), ID, patch)

    n = length(IDs_range)
    x = FaceScalarField(KernelAbstractions.zeros(backend, TF, n), mesh)
    y = FaceScalarField(KernelAbstractions.zeros(backend, TF, n), mesh)
    z = FaceScalarField(KernelAbstractions.zeros(backend, TF, n), mesh)
    tauw = FaceVectorField(x, y, z, mesh)

    if carries_shear(BC)
        gradU = _velocity_gradient(U, TF(time), config)
        launch!(_wall_shear_stress!, n, tauw, U, gradU, BC, nu, nut, faces, boundary_cellsID, IDs_range, TF(time))
    end

    pos = Array(faces.centre[IDs_range])
    return tauw, pos
end

@kernel function _wall_shear_stress!(
    tauw, U, gradU, BC, nu, nut, faces, boundary_cellsID, IDs_range, time)
    i = @index(Global)
    @inbounds begin
        fID = IDs_range[i]
        cID = boundary_cellsID[fID]
        nueff = nu[cID] + nut[fID] # nut is wall-face value νtf (wall funcs)
        tauw[i] = _wall_traction(BC, U[cID], gradU[cID], nueff, faces, fID, time)
    end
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
stress_tensor(U, ν, νt, config; time=0) = begin
    mesh = U.mesh
    TF = value_type(mesh)
    gradU = Grad(U; mesh, scheme=Midpoint(), bcs=config.boundaries.U, clock=Clock(TF; time))
    gradUT = transpose(gradU)
    grad!(gradU)
    nueff = ScalarField(U.mesh) # temp variable
    nueff.values .= ν .+ νt.values
    Reff = TensorField(U.mesh)
    for i ∈ eachindex(Reff)
        Reff[i] = -nueff[i].*(gradU[i] .+ gradUT[i])
        # Reff[i] = -nueff[i].*(gradU[i])# .+ gradUT[i])
    end
    return Reff
end
