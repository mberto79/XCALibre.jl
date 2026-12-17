export simple_MRF!

"""
    simple_MRF!(model, config; output=VTK(), pref=nothing, ncorrectors=0, progress=true)

SIMPLE algorithm for incompressible flow with multiple reference frames (`Incompressible_MRF` fluid).

# Input arguments

- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `transpose_stress` include the explicit viscous stress ∇·(ν_eff dev2((∇U)ᵀ)) in the momentum equation (default = `true`)

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`) with the following entries:

- `Ux` Vector of x-velocity residuals for each iteration.
- `Uy` Vector of y-velocity residuals for each iteration.
- `Uz` Vector of z-velocity residuals for each iteration.
- `p` Vector of pressure residuals for each iteration.

"""
simple_MRF!(model, config; ncorrectors=0, pref=nothing, inner_loops=0, kwargs...) =
    run!(model, config; algorithm=SIMPLE_MRF(; ncorrectors, pref), kwargs...)

# SIMPLE with the rotating-frame source and flux of today's Incompressible_MRF fluid
@kwdef struct SIMPLE_MRF{P} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
end

built_on(::Type{<:SIMPLE_MRF}) = :flow
slots(::Type{<:SIMPLE_MRF}) = (BeforeFlow(), AfterFlow())
default_algorithm(::Incompressible_MRF, ::Steady) = SIMPLE_MRF()
update_models!(solver::Bound{<:SIMPLE_MRF}, ::AfterFlow) = _update_turbulence!(solver)

function setup(algorithm::SIMPLE_MRF, state)
    (; model, config) = state
    check_steady_runtime(model, config.runtime)
    mesh = model.domain
    on_geometry!(state.region, () -> zone_masks!(model.fluid.refFrames, mesh, config.hardware))
    omegaU = VectorField(mesh)
    base = incompressible_setup(algorithm, state; source=omegaU)
    (; U, gradU) = base
    (; boundaries) = base.config
    (; Uf) = model.momentum
    S = StrainRate(gradU, T(gradU), U)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    Uface = FaceView(U; region=state.region, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(Hv; region=state.region, bcs=boundaries.U)
    div_Hv = Div(base.mdotf; mesh, result=base.divHv)
    (; base..., omegaU, S, Hv, rD, Uface, Hvface, div_Hv)
end

start!(solver::Bound{<:SIMPLE_MRF}) = incompressible_start!(solver, solver.Uface)

function iterate!(solver::Bound{<:SIMPLE_MRF})
    (; model, config, U, p_eqn, U_eqn, ∇p, gradU, Hv, rD, rDf, div_Hv, mdotf, omegaU, Hvface) = solver
    (; refFrames) = model.fluid

    update_models!(solver, BeforeFlow())
    update_mrf_sources!(omegaU, U, refFrames, config)
    solve!(U_eqn, -∇p)

    face_coefficient!(rDf, rD, U_eqn, config.boundaries.U)
    H!(Hv, U_eqn)
    interpolate!(Hvface)
    flux_mrf!(mdotf, Hvface.result, config, refFrames)
    div!(div_Hv)

    solve!(p_eqn; reference=solver.params.pref)
    pressure_correction!(U, mdotf, Hv, rD, p_eqn, ∇p, config)
    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf

    last_pass(solver) || return nothing
    update_models!(solver, AfterFlow())
    update_nueff!(solver.nueff, model.fluid.nu, model.turbulence)
end

# polar output: the velocity in the cylindrical frame of the first zone after U, the zone mask last
function output_fields(solver::Bound{<:SIMPLE_MRF}, fields)
    (; refFrames) = solver.model.fluid
    refFrames.polar || return fields
    (; x0, rotaxis) = refFrames.zones[1]
    U = solver.model.momentum.U
    mesh = solver.model.domain
    Up = VectorField(mesh)
    launch!(_polar_velocity!, length(mesh.cells), Up, U, mesh.cells, x0, rotaxis)
    out = Pair{Symbol,Any}[]
    for f ∈ fields
        push!(out, f)
        first(f) === :U && push!(out, :Up => Up)
    end
    isnothing(refFrames.global_mask) || push!(out, :mask => refFrames.global_mask)
    out
end

@kernel function _polar_velocity!(Up, U, cells, x0, rotaxis)
    i = @index(Global)
    r = cells[i].centre - x0
    r_norm = r ./ norm(r)
    tang = r_norm × rotaxis
    Up.x[i] = U[i] ⋅ r_norm
    Up.y[i] = -(U[i] ⋅ tang)
    Up.z[i] = U.z[i]
end

# MRF functions

function update_mrf_sources!(omegaU, U, reference_frames, config)
    mesh = U.mesh
    cells = mesh.cells 

    launch!(_update_mrf_sources!, length(cells), omegaU, U, reference_frames)
end

@kernel function _update_mrf_sources!(omegaU, U, reference_frames)
    cID = @index(Global)

    (; frames, global_mask) = reference_frames
    (; omega, rotaxis) = frames

    if global_mask[cID] != 0
        frameID = Int(global_mask[cID])
        Omega = omega[frameID]*rotaxis[frameID]
        omegaU[cID] = Omega × U[cID]
    end
end

function flux_mrf!(phif::FS, psif::FV, config, reference_frames) where {FS<:FaceScalarField,FV<:FaceVectorField}
    launch!(_flux_mrf!, length(phif), phif, psif, reference_frames, phif.mesh.faces)
end

@kernel function _flux_mrf!(phif, psif, reference_frames, faces)
    i = @index(Global)

    @uniform begin
        (; values) = phif
        (; frames, global_mask) = reference_frames
        (; omega, rotaxis, x0) = frames
    end

    @inbounds begin
        (; area, normal, ownerCells) = faces[i]
        Sf = area * normal
        if global_mask[ownerCells[1]] != 0
            frameID = Int(global_mask[ownerCells[1]])
            Omega = omega[frameID]*rotaxis[frameID]
            r = faces[i].centre - x0[frameID]
            values[i] = (psif[i] ⋅ Sf) - ((Omega × r ⋅ Sf))
        elseif global_mask[ownerCells[2]] != 0
            frameID = Int(global_mask[ownerCells[2]])
            Omega = omega[frameID]*rotaxis[frameID]
            r = faces[i].centre - x0[frameID]
            values[i] = (psif[i] ⋅ Sf) - ((Omega × r ⋅ Sf))
        else
            values[i] = (psif[i] ⋅ Sf)
        end
    end
end
