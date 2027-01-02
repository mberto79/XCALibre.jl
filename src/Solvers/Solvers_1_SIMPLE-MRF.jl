export SIMPLE_MRF

"""
    SIMPLE_MRF(; ncorrectors=0, pref=nothing)

SIMPLE for incompressible flow with multiple reference frames: the `RotatingZone` sources of `U` add the
rotating-frame source and flux. `ncorrectors` non-orthogonal corrections; `pref` fixes the pressure level.
"""
@kwdef struct SIMPLE_MRF{P} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
end

built_on(::Type{<:SIMPLE_MRF}) = :flow
accepts(::Type{<:SIMPLE_MRF}, flow) = flow isa Incompressible
slots(::Type{<:SIMPLE_MRF}) = (BeforeFlow(), AfterFlow())
default_algorithm(::Tuple{RotatingZone,Vararg{RotatingZone}}, ::Steady) = SIMPLE_MRF()

function setup(algorithm::SIMPLE_MRF, state)
    (; model, config) = state
    check_steady_runtime(model, config.runtime)
    isempty(get(model.sources, :U, ())) && throw(ArgumentError(
        "SIMPLE_MRF() solves a case with rotating zones: give them as `sources = (U = RotatingZone(:zone; ...),)`"))
    mesh = model.domain
    on_geometry!(state.region, () -> zone_masks!(model.sources.U[1], mesh, config.hardware))
    omegaU = VectorField(mesh)
    base = incompressible_setup(algorithm, state; source=omegaU)
    (; U, gradU) = base
    (; boundaries) = base.config
    (; Uf) = model.flow
    S = StrainRate(gradU, transpose(gradU), U)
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
    refFrames = model.sources.U[1]

    update_models!(solver, BeforeFlow())
    update_mrf_sources!(omegaU, U, refFrames)
    solve!(U_eqn, -∇p)

    face_coefficient!(rDf, rD, U_eqn, config.boundaries.U)
    H!(Hv, U_eqn)
    interpolate!(Hvface)
    flux_mrf!(Hvface.mesh, mdotf, Hvface.result, refFrames)
    div!(div_Hv)

    solve!(p_eqn; reference=solver.params.pref)
    pressure_correction!(U, mdotf, Hv, rD, p_eqn, ∇p, config)
    grad!(gradU) # read by the models and the next momentum solve; its face values are momentum.Uf

    last_pass(solver) || return nothing
    update_models!(solver, AfterFlow())
    update_nueff!(solver.nueff, model.material.nu, model.turbulence)
end

# polar output replaces the fields: U, the velocity in the cylindrical frame of the first zone, p and the zone mask
function output_fields(solver::Bound{<:SIMPLE_MRF}, fields)
    refFrames = solver.model.sources.U[1]
    refFrames.polar || return fields
    (; x0, rotaxis) = refFrames.zones[1]
    (; U, p) = solver.model.flow
    mesh = solver.model.domain
    Up = VectorField(mesh)
    launch!(_polar_velocity!, length(mesh.cells), Up, U, mesh.cells, x0, rotaxis)
    mask = refFrames.global_mask
    Pair{Symbol,Any}[:U => U, :Up => Up, :p => p, (isnothing(mask) ? () : (:mask => mask,))...]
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

function update_mrf_sources!(omegaU, U, reference_frames)
    launch!(_update_mrf_sources!, length(U), omegaU, U, reference_frames)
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

function flux_mrf!(mesh, phif::FS, psif::FV, reference_frames) where {FS<:FaceScalarField,FV<:FaceVectorField}
    launch!(_flux_mrf!, length(phif), phif, psif, reference_frames, mesh.faces)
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
