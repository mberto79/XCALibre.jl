export simple!, SIMPLE, SIMPLEC

"""
    simple!(model, config; output=VTK(), pref=nothing, ncorrectors=0, progress=true,
        transpose_stress=true, consistent=false)

Runs the steady incompressible case `model` with the SIMPLE algorithm (`consistent=true`: SIMPLEC),
as `run!(model, config)` does. Returns a `NamedTuple` with the residuals `Ux`, `Uy`, `Uz` and `p` of
each iteration.
"""
simple!(model, config; consistent=false, ncorrectors=0, pref=nothing, kwargs...) =
    run!(model, config; algorithm=(consistent ? SIMPLEC : SIMPLE)(; ncorrectors, pref), kwargs...)

"""
    SIMPLE(; ncorrectors=0, pref=nothing)
    SIMPLEC(; ncorrectors=0, pref=nothing)

Steady pressure–velocity coupling for incompressible flow: momentum predictor, pressure equation
from the predicted flux H/a_P, flux and velocity corrections. `ncorrectors`: non-orthogonal
correction passes of the pressure equation; `pref`: pressure reference value for cases with no
fixed-pressure boundary.

SIMPLEC (consistent coupling) uses rDt = V/(a_P + Σ a_N), the inverse row sum of the under-relaxed
momentum matrix, in place of rD = V/a_P in the pressure equation and the corrections, with the
terms (rDt - rD)∇p added to the predicted velocity and face fluxes. rDt does not shrink with the
velocity relaxation factor, so pressure needs little or no under-relaxation; the converged
solution is unchanged. Rows with Σ_N a_N + a_P ≤ 10⁻³ a_P keep rD.
"""
@kwdef struct SIMPLE{P} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
end

@kwdef struct SIMPLEC{P} <: AbstractAlgorithm
    ncorrectors::Int = 0
    pref::P = nothing
end

const SIMPLEFamily = Union{SIMPLE,SIMPLEC}

built_on(::Type{<:SIMPLEFamily}) = :flow
slots(::Type{<:SIMPLEFamily}) = (BeforeFlow(), AfterFlow())
default_algorithm(::Incompressible, ::Steady) = SIMPLE()

# fields, equations and the turbulence model shared by SIMPLE, PISO and SIMPLE_MRF; `source` is an
# explicit momentum source (the rotating-frame term)
function incompressible_setup(algorithm, state; source=nothing)
    (; model, config) = state
    petsc_options = get(state, :petsc_options, nothing)
    transpose_stress = get(state, :transpose_stress, true)
    (; solvers, schemes, runtime, boundaries) = config
    (; U, p, Uf, pf) = model.momentum
    mesh = model.domain

    bindings = Bindings(; region=state.region, schemes, boundaries, fields=(; U, p))
    ∇p = bind!(bindings, grad(p; buffer=pf))
    mdotf = FaceScalarField(mesh)
    rDf = FaceScalarField(mesh)
    initialise!(rDf, 1.0)
    nueff = FaceScalarField(mesh)
    divHv = ScalarField(mesh)
    gradU = bind!(bindings, grad(U; buffer=Uf)) # also feeds the LinearUpwind face reconstruction

    U_terms = Time(U) + Divergence(mdotf, U) -
        viscous_stress(state.region, nueff, U, cell_nueff(model.fluid.nu, model.turbulence), transpose_stress)
    U_eqn = Equation(source === nothing ? U_terms == 0 : U_terms == -Source(source);
        name=:U, region=state.region, bcs=boundaries.U, schemes=schemes.U, solver=solvers.U, runtime,
        bindings, petsc_options)
    p_eqn = Equation(
        -Laplacian(rDf, p) == -Source(divHv);
        name=:p, region=state.region, bcs=boundaries.p, schemes=schemes.p, solver=solvers.p, runtime,
        relaxation=Explicit(), correctors=algorithm.ncorrectors, grad=∇p, petsc_options)

    turbulenceModel, config = initialise(model.turbulence, model, mdotf, p_eqn.eqn, config; region=state.region)
    (; model, config, transpose_stress, U, p, mdotf, nueff, rDf, divHv,
        ∇p, gradU, U_eqn, p_eqn, turbulenceModel)
end

# what the first iteration reads
function incompressible_start!(solver, Uface)
    (; model, config, U, p, mdotf, nueff, ∇p, gradU, transpose_stress) = solver
    mesh = model.domain
    sync!(U, mesh, config); sync!(p, mesh, config) # prime ghosts (no-op serial)
    first_flux!(mdotf, solver.region.clock, model.momentum, mesh, Uface)
    grad!(∇p)
    grad!(gradU) # for the stress term of the first iteration
    transpose_stress && prime_face_nut!(model, config.boundaries, config)
    update_nueff!(nueff, model.fluid.nu, model.turbulence)
    nothing
end

function setup(algorithm::SIMPLEFamily, state)
    (; model, config) = state
    check_distributed_support(:SIMPLE, model)
    reject_crank_nicolson(config.schemes, "simple!",
        "a steady solver has no time levels; use SteadyState")
    check_steady_runtime(model, config.runtime)
    base = incompressible_setup(algorithm, state)
    mesh = model.domain
    (; U, p, mdotf, divHv, gradU) = base
    (; boundaries) = base.config
    (; Uf, pf) = model.momentum
    S = StrainRate(gradU, T(gradU), U, Uf)
    Hv = VectorField(mesh)
    rD = ScalarField(mesh)
    rDt = algorithm isa SIMPLEC ? ScalarField(mesh) : rD # consistent coupling coefficient
    Uface = FaceView(U; region=state.region, bcs=boundaries.U, buffer=Uf)
    Hvface = FaceView(Hv; region=state.region, bcs=boundaries.U, buffer=Uf) # reuses Uf
    pface = FaceView(p; region=state.region, bcs=boundaries.p, buffer=pf)
    div_Hv = Div(mdotf; mesh, result=divHv)
    (; base..., S, Hv, rD, rDt, Uface, Hvface, pface, div_Hv)
end

start!(solver::Bound{<:SIMPLEFamily}) = incompressible_start!(solver, solver.Uface)

function iterate!(solver::Bound{<:SIMPLEFamily})
    (; config, U, p_eqn, U_eqn, ∇p, Hv, rDt, div_Hv, mdotf) = solver
    (; pref) = solver.params

    update_models!(solver, BeforeFlow())
    solve!(U_eqn, -∇p)

    predicted_flux!(solver)
    div!(div_Hv)

    solve!(p_eqn; reference=pref)

    # Flux correction must use the unrelaxed pressure solution so that the
    # pressure equation removes the full predicted continuity error. Pressure
    # relaxation applies only to the momentum/velocity correction.
    correct_mass_flux!(
        mdotf, p_eqn.eqn, config;
        previous=boundary_reference(p_eqn), time=solver.region.clock.time,
        nonorthogonal=p_eqn.correction)

    relax!(p_eqn)
    grad!(∇p)
    correct_velocity!(U, Hv, ∇p, rDt)

    if last_pass(solver)
        update_models!(solver, AfterFlow())
        update_nueff!(solver.nueff, solver.model.fluid.nu, solver.model.turbulence)
    end
end

function predicted_flux!(solver::Bound{<:SIMPLE})
    (; U_eqn, Hv, rD, rDf, mdotf, Hvface, config) = solver
    H!(Hv, rD, U_eqn.eqn)
    interpolate_periodic!(rDf, rD, config.boundaries.U, config)
    flux!(mdotf, Hvface)
end

function predicted_flux!(solver::Bound{<:SIMPLEC})
    (; U_eqn, Hv, rD, rDt, rDf, mdotf, Hvface, pface, p, ∇p, config) = solver
    H!(Hv, rD, U_eqn.eqn)
    consistent_inverse_diagonal!(rDt, rD, U_eqn.eqn, config)
    interpolate_periodic!(rDf, rDt, config.boundaries.U, config)
    flux!(mdotf, Hvface)
    # face and cell parts, after the fluxes were built from H/a_P
    interpolate!(pface)
    consistent_flux!(mdotf, nothing, rDt, rD, p, pface.result, config)
    consistent_H!(Hv, rDt, rD, ∇p, config)
end

# today's output of the solver's fields
save_fields(solver::Bound, writer, step, time) =
    save_output(solver.model, writer, step, time, solver.config)

# the turbulence model of today's Physics, after the velocity correction
update_models!(solver::Bound{<:SIMPLEFamily}, ::AfterFlow) = _update_turbulence!(solver)
_update_turbulence!(solver) = turbulence!(solver.turbulenceModel, solver.model, solver.S,
    solver.p_eqn.presolve, solver.region.clock.time, solver.config) # pre-solve copy: scratch after relax!

### TEMP LOCATION FOR PROTOTYPING

function correct_mass_flux!(
    mdotf, p_eqn, config; previous, time=nothing, nonorthogonal=nothing)
    # sngrad = FaceScalarField(mesh)
    (; backend, workgroup) = config.hardware

    p = p_eqn.model.terms[1].phi
    (; faces, cells, boundary_cellsID) = p.mesh

    n_faces = length(faces)
    n_bfaces = length(boundary_cellsID)
    n_ifaces = n_faces - n_bfaces

    # The face flux of the Laplacian term only: in the compressible solvers the matrix also
    # holds the pressure-convection coefficients, which the solvers add to mdotf themselves
    pterm = laplacian_term(p_eqn.model.terms)
    launch!(_correct_mass_flux!, n_ifaces,
        mdotf, p, pterm.flux, pterm.sign, p.mesh.face_gDiff, faces, n_bfaces)

    correct_nonorthogonal_mass_flux!(mdotf, nonorthogonal, config)

    p_BCs = config.boundaries.p
    for BC ∈ p_BCs
        correct_mass_periodic(BC, mdotf, p, pterm, cells, faces, backend, workgroup)
        KernelAbstractions.synchronize(backend)
    end

    correct_boundary_mass_flux!(
        mdotf, p_eqn, p_BCs, config.boundaries.U, previous, time, config)
end

correct_nonorthogonal_mass_flux!(mdotf, ::Nothing, config) = nothing

function correct_nonorthogonal_mass_flux!(mdotf, correction, config)
    n_bfaces = length(correction.mesh.boundary_cellsID)
    launch!(_correct_nonorthogonal_mass_flux!, length(correction.mesh.faces) - n_bfaces,
        mdotf, correction, n_bfaces)
end

@kernel function _correct_nonorthogonal_mass_flux!(mdotf, correction, n_bfaces)
    i = @index(Global)
    fID = i + n_bfaces
    @inbounds mdotf[fID] -= correction[fID]
end

@kernel function _correct_mass_flux!(mdotf, p, rhorDf, psign, face_gDiff, faces, n_bfaces)
    i = @index(Global)
    fID = i + n_bfaces

    @inbounds begin
        cID1, cID2 = faces.ownerCells[fID]
        # Laplacian face coefficient, as assembled by the Laplacian{Linear} scheme
        aN = psign*rhorDf[fID]*face_gDiff[fID]
        mdotf[fID] += aN*(p[cID2] - p[cID1]) # positive because pressure eqn has negative sign
    end
end

### Correct mass flux at periodic boundaries

correct_mass_periodic(arg...) = nothing

# The face coefficient of the PeriodicParent Laplacian, not the matrix entry: the entry also sums an
# interior face to the same partner cell and, when compressible, the pressure-convection coefficients
# backend and workgroup unused: the multiphase solver still passes them
function correct_mass_periodic(
    BC::PeriodicParent, mdotf, p, pterm, cells, faces, backend, workgroup)
    (; IDs_range, value) = BC
    (; face_map, transform) = value
    launch!(_correct_mass_periodic, length(IDs_range),
        mdotf, p, pterm.flux, pterm.sign, cells, faces, IDs_range, face_map, transform.distance)
end

@kernel function _correct_mass_periodic(
    mdotf, p, rhorDf, psign, cells, faces, IDs_range, face_map, distance)
    i = @index(Global)
    fID = IDs_range[i]
    pfID = face_map[i]

    cID1 = faces.ownerCells[fID][1]
    cID2 = faces.ownerCells[pfID][1]
    Ef_mag, Δ = periodic_face_distance(faces, cells, fID, cID1, cID2, distance)
    aN = psign*(rhorDf[fID]*Ef_mag)/Δ
    mdotf[fID] += aN*(p[cID2] - p[cID1])
    mdotf[pfID] = -mdotf[fID]
end

# |E_f| and the cell distance Δ of a periodic face pair, as in the PeriodicParent Laplacian
@inline function periodic_face_distance(faces, cells, fID, cID, pcID, distance)
    Sf = faces.area[fID]*faces.normal[fID]
    e = faces.e[fID]
    Ef = ((Sf⋅Sf)/(Sf⋅e))*e
    norm(Ef), norm((cells.centre[pcID] - distance) - cells.centre[cID])
end

### Correct interpolation at periodic boundaries

# face interpolation with the shared value on periodic pairs
interpolate_periodic!(phif, phi, BCs, config) =
    (interpolate!(phif, phi); correct_interpolation_periodic(phif, phi, BCs, config))

function correct_interpolation_periodic(phif, phi, BCs, config)
    (; backend) = config.hardware

    for BC ∈ BCs
        _correct_interpolation_periodic_dispatch(BC, phif, phi)
        KernelAbstractions.synchronize(backend)
    end

end

_correct_interpolation_periodic_dispatch(arg...) = nothing

function _correct_interpolation_periodic_dispatch(BC::PeriodicParent, phif, phi)
    (; cells, faces) = phi.mesh
    (; IDs_range, value) = BC
    (; face_map, transform) = value
    launch!(_correct_interpolation_periodic, length(IDs_range),
        phif, phi, cells, faces, IDs_range, face_map, transform)
end

@kernel function _correct_interpolation_periodic(phif, phi, cells, faces, IDs_range, face_map, transform)
    i = @index(Global)
    fID = IDs_range[i]
    pfID = face_map[i]

    face = faces[fID]
    pface = faces[pfID]
    cID = face.ownerCells[1]
    pcID = pface.ownerCells[1]

    phi1 = phi[cID]
    phi2 = phi[pcID]

    w = pface.delta/(face.delta + pface.delta)
    one_w = one(w) - w

    phifi =  w*phi1 + one_w*phi2
    phif[fID] = phifi
    phif[pfID] = phifi
end

### Correct mass flux at pressure boundaries

# the Laplacian term by type (its face flux rhorDf is needed), whatever the term order
laplacian_term(terms::Tuple) = _laplacian_term(terms...)
_laplacian_term(t::Operator{<:Any,<:Any,<:Any,<:Laplacian}, rest...) = t
_laplacian_term(t, rest...) = _laplacian_term(rest...)
_laplacian_term() = error("correct_mass_flux!: no Laplacian term found in the pressure equation")

function correct_boundary_mass_flux!(
    mdotf, p_eqn, p_BCs, U_BCs, previous, time, config)
    pterm = laplacian_term(p_eqn.model.terms)
    p = pterm.phi
    pflux = pterm.flux
    psign = pterm.sign

    (; faces, boundary_cellsID) = p.mesh
    launch!(_correct_boundary_mass_flux!, length(boundary_cellsID),
        p_BCs, U_BCs, mdotf, p, previous, pflux, psign,
        faces, boundary_cellsID, time)
end

@kernel function _correct_boundary_mass_flux!(
    p_BCs, U_BCs, mdotf, p, previous, pflux, psign,
    faces, boundary_cellsID, time)
    fID = @index(Global)

    @inbounds begin
        correct_boundary_mass_flux_dispatch!(
            p_BCs, U_BCs, mdotf, p, previous, pflux, psign,
            faces, boundary_cellsID, time, fID)
    end
end

@generated function correct_boundary_mass_flux_dispatch!(
    p_BCs, U_BCs, mdotf, p, previous, pflux, psign,
    faces, boundary_cellsID, time, fID)

    calls = Expr(:block)
    for bci ∈ 1:length(p_BCs.parameters)
        push!(calls.args, quote
            BC = p_BCs[$bci]
            (; start, stop) = BC.IDs_range
            if start <= fID <= stop
                i = fID - start + 1
                correct_boundary_mass_flux_bc!(
                    BC, U_BCs, mdotf, p, previous, pflux, psign, faces,
                    boundary_cellsID, time, i, fID)
                return nothing
            end
        end)
    end

    return calls
end

@inline correct_boundary_mass_flux_bc!(
    BC, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID) = nothing

@inline function correct_boundary_mass_flux_bc!(
    BC::Dirichlet, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID)
    @inbounds begin
        face = faces[fID]
        cID = boundary_cellsID[fID]
        (; area, delta) = face
        flux = pflux[fID] * area / delta
        ap = psign * (-flux)
        mdotf[fID] += ap * (p[cID] - BC.value)
    end
    nothing
end

@inline function correct_boundary_mass_flux_bc!(
    BC::DirichletFunction, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID)
    @inbounds begin
        face = faces[fID]
        cID = boundary_cellsID[fID]
        (; area, delta, centre) = face
        flux = pflux[fID] * area / delta
        ap = psign * (-flux)
        value = BC.value(centre, time, i)
        mdotf[fID] += ap * (p[cID] - value)
    end
    nothing
end

@inline function correct_boundary_mass_flux_bc!(
    BC::Neumann, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID)
    @inbounds begin
        face = faces[fID]
        mdotf[fID] -= pflux[fID] * face.area * BC.value
    end
    nothing
end

@inline function correct_boundary_mass_flux_bc!(
    BC::NeumannFunction, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID)
    @inbounds begin
        face = faces[fID]
        mdotf[fID] -= pflux[fID] * face.area * BC.value(face.centre, time, i)
    end
    nothing
end

@inline function correct_boundary_mass_flux_bc!(
    BC::Extrapolated, U_BCs, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, time, i, fID)
    correct_extrapolated_mass_flux_dispatch!(
        U_BCs, BC.ID, mdotf, p, previous, pflux, psign, faces,
        boundary_cellsID, fID)
end

# Only pressure-adjustable velocity patches receive the deferred flux correction.
@generated function correct_extrapolated_mass_flux_dispatch!(
    U_BCs, patch_ID, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, fID)

    calls = Expr(:block)
    for bci ∈ 1:length(U_BCs.parameters)
        push!(calls.args, quote
            U_BC = U_BCs[$bci]
            if U_BC.ID == patch_ID
                correct_extrapolated_mass_flux_bc!(
                    U_BC, mdotf, p, previous, pflux, psign,
                    faces, boundary_cellsID, fID)
                return nothing
            end
        end)
    end
    push!(calls.args, :(return nothing))
    return calls
end

@inline correct_extrapolated_mass_flux_bc!(
    U_BC, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, fID) = nothing

@inline function correct_extrapolated_mass_flux_bc!(
    U_BC::AbstractNeumann, mdotf, p, previous, pflux, psign, faces,
    boundary_cellsID, fID)
    @inbounds begin
        face = faces[fID]
        cID = boundary_cellsID[fID]
        flux = pflux[fID] * face.area / face.delta
        ap = psign * (-flux)
        mdotf[fID] += ap * (p[cID] - previous[cID])
    end
    nothing
end
