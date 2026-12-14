export simple_MRF!

"""
    simple!(model_in, config; 
        output=VTK(), pref=nothing, ncorrectors=0, inner_loops=0, progress=true)

Incompressible variant of the SIMPLE algorithm to solving coupled momentum and mass conservation equations.

# Input arguments

- `model` reference to a `Physics` model defined by the user.
- `config` Configuration structure defined by the user with solvers, schemes, runtime and hardware structures configuration details.
- `output` select the format used for simulation results from `VTK()` or `OpenFOAM` (default = `VTK()`)
- `pref` Reference pressure value for cases that do not have a pressure defining BC. Incompressible solvers only (default = `nothing`)
- `ncorrectors` number of non-orthogonality correction loops (default = `0`)
- `inner_loops` number to inner loops used in transient solver based on PISO algorithm (default = `0`)
- `transpose_stress` include the explicit viscous stress ∇·(ν_eff dev2((∇U)ᵀ)) in the momentum equation (default = `true`)

# Output

This function returns a `NamedTuple` for accessing the residuals (e.g. `residuals.Ux`) with the following entries:

- `Ux` Vector of x-velocity residuals for each iteration.
- `Uy` Vector of y-velocity residuals for each iteration.
- `Uz` Vector of y-velocity residuals for each iteration.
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
    check_distributed_support(:SIMPLE_MRF, model)
    reject_crank_nicolson(config.schemes, "simple_MRF!",
        "a steady solver has no time levels; use SteadyState")
    check_steady_runtime(model, config.runtime)
    mesh = model.domain
    on_geometry!(state.region, () -> zone_masks!(model.fluid.refFrames, mesh, config.hardware))
    omegaU = VectorField(mesh)
    base = incompressible_setup(algorithm, state; source=omegaU)
    (; U, gradU) = base
    (; boundaries) = base.config
    (; Uf) = model.momentum
    S = StrainRate(gradU, T(gradU), U, Uf)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    Uface = FaceView(U; region=state.region, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(Hv; region=state.region, bcs=boundaries.U, buffer=Uf) # reuses Uf
    div_Hv = Div(base.mdotf; mesh, result=base.divHv)
    (; base..., Uf, omegaU, S, Hv, rD, Uface, Hvface, div_Hv)
end

start!(solver::Bound{<:SIMPLE_MRF}) = incompressible_start!(solver, solver.Uface)

function iterate!(solver::Bound{<:SIMPLE_MRF})
    (; model, config, U, Uf, p_eqn, U_eqn, ∇p, Hv, rD, rDf, div_Hv, mdotf, omegaU, Hvface) = solver
    (; refFrames) = model.fluid

    update_models!(solver, BeforeFlow())
    update_mrf_sources!(omegaU, U, refFrames, config)
    solve!(U_eqn, -∇p)

    inverse_diagonal!(rD, U_eqn.eqn)
    interpolate_periodic!(rDf, rD, config.boundaries.U, config)
    H!(Hv, U_eqn.eqn)
    interpolate!(Hvface)
    flux_mrf!(mdotf, Uf, config, refFrames)
    div!(div_Hv)

    solve!(p_eqn; reference=solver.params.pref)

    # Preserve the full pressure correction in the face flux; pressure
    # relaxation applies only to the cell velocity correction.
    correct_mass_flux!(
        mdotf, p_eqn.eqn, config;
        previous=boundary_reference(p_eqn), time=solver.region.clock.time,
        nonorthogonal=p_eqn.correction)

    relax!(p_eqn)
    grad!(∇p)
    correct_velocity!(U, Hv, ∇p, rD)

    last_pass(solver) || return nothing
    update_models!(solver, AfterFlow())
    update_nueff!(solver.nueff, model.fluid.nu, model.turbulence)
end

# fields in the rotating frame when the case asks for polar output
function save_fields(solver::Bound{<:SIMPLE_MRF}, writer, step, time)
    (; model, config) = solver
    (; refFrames) = model.fluid
    refFrames.polar || return save_output(model, writer, step, time, config)
    save_output_polar(model, writer, step, time, config, refFrames.frames.x0[1],
        refFrames.frames.rotaxis[1], mask=refFrames.global_mask)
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
